"""A stand-in for catan.dcog.com that runs in this process and never opens a connection: the guest
game protocol as jvstokes/catan's client (catan/dcog.py) and its tests read it, over our own engine.
tools/ladder.py rehearses against it and train/tests/test_ladder.py tests against it.

FakeSite.request is a DcogClient transport. The site numbers tiles, nodes and edges its own way, may
turn or mirror the board, and shows the player at `human` what the real site is understood to show:
no opponent cards, no deck. FakeSite.g is the truth. Faults wraps a transport and breaks it on cue.
SignedInSite puts sessions in front of it, for the client's account mode, at the level of https requests.
Nothing here has been compared with the real site: what is assumed is in notes/ladder.md and README.md.
"""
from __future__ import annotations

import email.message
import io
import json
import math
import re
import urllib.request
import urllib.response
from collections.abc import Callable

import numpy as np

PHASES = {"ROLL": "pre_roll", "MAIN": "main", "DISCARD": "discard", "MOVE_ROBBER": "robber",
          "ROAD_BUILDING": "free_road", "TERMINAL": "game_over"}
RULES = {"victory_points": 15, "discard_limit": 9, "friendly_robber": True,
         "friendly_robber_min_public_vp": 3}


class FakeClock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float):
        self.t += max(0.0, seconds)


def whole_move(ce, g, choose: Callable) -> list[tuple[int, int]]:
    """The steps of the decider's next site move (a trade's give and receive, a whole discard, ...),
    each from choose(game, step number). g is not changed."""
    P, c, seat, steps = ce.Phase, g.copy(), g.decider, []
    inside = (P.YOP_PICK, P.MONOPOLY_PICK, P.EXCHANGE_RECV)
    discard = g.phase == P.DISCARD
    while True:
        steps.append(choose(c, len(steps)))
        c.step(*steps[-1])
        if c.kind != ce.DecisionKind.PLAYER or c.decider != seat:
            return steps
        if c.phase not in inside and not (discard and c.phase == P.DISCARD):
            return steps


def greedy(g, step: int) -> tuple[int, int]:
    return g.greedy_action()


class FakeSite:
    """One guest's site. private: which of the opponent's moves hide their cards ("discard",
    "steal", "yop"); omit_own: responses leave out the caller's own move; log_window: how many log
    entries a view keeps; think: the opponent plays this many moves per poll instead of answering
    within our request; seeds: the boards of successive games."""

    def __init__(self, ce, ours, topo, seeds, *, human: int = 0, flip: int = 0, rot: int = 0,
                 reflect: bool = False, opponent: Callable = greedy, private=(), omit_own=False,
                 log_window: int | None = None, think: int | None = None, clock=None,
                 idle: float = 1800.0):
        self.ce, self.ours, self.topo, self.seeds = ce, ours, topo, list(seeds)
        self.human, self.flip, self.rot, self.reflect = human, flip, rot, reflect
        self.opponent, self.private, self.omit_own = opponent, frozenset(private), omit_own
        self.log_window, self.think, self.clock, self.idle = log_window, think, clock, idle
        self.g = None
        self.finished: list = []        # (seed, final game, status) of every game that ended
        self.calls: list[tuple] = []
        self.responses: dict[str, tuple] = {}
        self.applied = 0                # moves of the player the site accepted
        self.user = self.owner = None   # who asks now, and whose game it is: None is a guest
        self.ranked = {"rankedEligible": True, "ratingDelta": 12}   # of a signed-in user's result

    # ---- a game ----

    def start(self):
        ce, T = self.ce, self.ce.topology()
        self.seed = self.seeds.pop(0)
        self.g = g = ce.Game(self.seed, variant="dcog1v1")
        self.owner = self.user
        self.id, self.status, self.revision, self.last_roll = f"sim-{self.seed}", "active", 0, 0
        self.events, self.log, self.touched = [], [], self.clock() if self.clock else 0.0
        rng = np.random.default_rng(self.seed * 7919 + 17)
        # site id -> our id, and back
        self.tile, self.node, self.edge = (rng.permutation(n) for n in (19, 54, 72))
        self.to_tile, self.to_node, self.to_edge = (np.argsort(x) for x in
                                                    (self.tile, self.node, self.edge))
        a = math.radians(60 * self.rot)
        turn = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        if self.reflect:
            turn = turn @ np.diag([1.0, -1.0])
        self.turn_matrix = turn

        def place(xy):  # the positions are lattice units, not a regular hexagon's
            return [round(float(v), 6) for v in (turn @ xy) * [2 / math.sqrt(3), 2.0]]

        rings = []
        for h in self.tile:
            ring = [int(self.to_node[v]) for v in T["hex_vertices"][h]]
            k = int(rng.integers(6))
            ring = ring[k:] + ring[:k]
            rings.append(ring[::-1] if rng.random() < 0.5 else ring)
        b = g.board()
        self.static = {
            "hex_nodes": rings,
            "hex_positions": [place(self.topo.tile_xy[h]) for h in self.tile],
            "node_positions": [place(self.topo.node_xy[self.ours.v2n[v]]) for v in self.node],
            "edge_nodes": [[int(self.to_node[v]) for v in T["edge_vertices"][e]] for e in self.edge],
            "resources": [None if b["hex_type"][h] == 5 else b["hex_type"][h] for h in self.tile],
            "numbers": [b["token"][h] or None for h in self.tile],
            "ports": [{"nodes": [int(self.to_node[v0]), int(self.to_node[v1])],
                       "resource": None if t == 5 else t, "ratio": 3 if t == 5 else 2}
                      for (_, v0, v1, _), t in zip(b["ports"], b["port_type"])],
        }

    def spell(self, steps: list[tuple[int, int]]) -> dict:
        """Our steps of one move as the site's action."""
        A, (t, a), rest = self.ce.ActionType, steps[0], [x for _, x in steps[1:]]
        if t == A.DISCARD:
            picks = [x for _, x in steps]
            return {"kind": "discard", "args": [picks.count(r) for r in range(5)]}
        if t == A.PLAY_DEV:
            kind = {0: "play_knight", 2: "play_road_building", 3: "play_year_of_plenty",
                    4: "play_monopoly"}[a]
            return {"kind": kind, "args": sorted(rest)}
        kind, args = {
            A.BUILD_SETTLEMENT: ("build_settlement", [self.to_node[a % 54]]),
            A.BUILD_CITY: ("build_city", [self.to_node[a % 54]]),
            A.BUILD_ROAD: ("build_road", [self.to_edge[a]]),
            A.MOVE_ROBBER: ("move_robber", [self.to_tile[a % 19]]),
            A.BUY_DEV: ("buy_dev", []), A.BANK_EXCHANGE: ("bank_trade", [a, *rest]),
            A.ROLL: ("roll", []), A.END_TURN: ("end_turn", [])}[A(t)]
        return {"kind": kind, "args": [int(x) for x in args]}

    def play(self, steps: list[tuple[int, int]]):
        """One move of the decider, and the event the site publishes for it."""
        g, P = self.g, self.ce.Phase
        seat, action, before = g.decider, self.spell(steps), [g.hand(p) for p in (0, 1)]
        for t, a in steps:
            if not g.done:      # the action limit may fall inside a discard
                g.step(t, a)
        while g.kind == self.ce.DecisionKind.PLAYER and g.phase == P.STEAL:
            g.step(*g.legal_actions()[0])
        kind, args = action["kind"], action["args"]
        if kind == "roll":
            self.last_roll = g.state_dict()["dice"]
        deltas = [[y - x for x, y in zip(before[p], g.hand(p))] for p in (0, 1)]
        opp = 1 - self.human
        if (seat == opp and kind == "discard" and "discard" in self.private
                or seat == opp and kind == "play_year_of_plenty" and "yop" in self.private):
            deltas[opp], args = None, None
        if kind == "move_robber" and "steal" in self.private:
            deltas[opp] = None
        self.revision += 1
        by_site = [deltas[self.flip], deltas[1 - self.flip]]
        base = {"revision": self.revision, "seat": seat ^ self.flip, "kind": kind, "deltas": by_site}
        self.events.append({"event": "move", **base, "args": args, "last_roll": self.last_roll or None})
        text = f"rolled {self.last_roll}" if kind == "roll" else kind.replace("_", " ")
        self.log.append({**base, "text": text, "actor": "You" if seat == self.human else "VINCO"})
        if self.clock:
            self.touched = self.clock()

    def run_opponent(self, limit: float = math.inf):
        while not self.g.done and self.g.decider != self.human and limit > 0:
            self.play(whole_move(self.ce, self.g, self.opponent))
            limit -= 1

    # ---- what the site shows ----

    def options(self) -> dict[str, list]:
        """The moves the site offers the player now, as JSON -> our steps."""
        g = self.g
        if g.done or g.decider != self.human or g.phase == self.ce.Phase.DISCARD:
            return {}
        return {json.dumps(self.spell(s)): s for s in self.ours.composites(g).values()}

    def view(self) -> dict:
        g, hum, s = self.g, self.human, self.g.state_dict()
        setup = s["phase"] == self.ce.Phase.SETUP
        phase = ("setup_road" if s["setup_step"] % 2 else "setup_settlement") if setup \
            else PHASES[s["phase"].name]
        decider = s["current_player"] if g.done else g.decider
        owner = [-1 if x is None else x[0] ^ self.flip for x in s["vertex"]]
        level = [0 if x is None else 1 + x[1] for x in s["vertex"]]
        road = [-1] * 72
        for p in (0, 1):
            for e in s["roads"][p]:
                road[e] = p ^ self.flip
        new = s["dev_bought_this_turn"] if s["current_player"] == hum else [0] * 5
        players = [None, None]
        for p in (0, 1):
            players[p ^ self.flip] = {
                "vp": g.vp[p] if p == hum else g.public_vp[p], "resources": s["hand_size"][p],
                "dev_cards": s["dev_count"][p], "road_length": s["road_len"][p],
                "knights": s["knights_played"][p], "longest_road": s["longest_road_holder"] == p,
                "largest_army": s["largest_army_holder"] == p}
        ratio = [4] * 5
        for v, t in enumerate(g.board()["vertex_port"]):
            if t is not None and s["vertex"][v] is not None and s["vertex"][v][0] == hum:
                ratio = [min(r, 3) for r in ratio] if t == 5 else \
                    [2 if i == t else r for i, r in enumerate(ratio)]
        return {
            "id": self.id, "revision": self.revision, "human": hum ^ self.flip, "turn": s["turn"],
            "phase": phase, "decision_player": decider ^ self.flip,
            "discard_required": s["pending_discard"][hum] if decider == hum else 0,
            "last_roll": self.last_roll, "truncated": bool(g.capped),
            "winner": None if g.winner is None else g.winner ^ self.flip,
            "thinking": bool(self.think) and not g.done and decider != hum,
            "hand": g.hand(hum), "dev_new": new,
            "dev_old": [a - b for a, b in zip(g.dev_cards(hum), new)], "trade_ratios": ratio,
            "actions": [json.loads(x) for x in self.options()],
            "log": self.log[-self.log_window:] if self.log_window else list(self.log),
            "rules": RULES, "players": players,
            "board": {**self.static, "roads": [road[e] for e in self.edge],
                      "buildings": [owner[v] for v in self.node],
                      "levels": [level[v] for v in self.node], "robber": int(self.to_tile[s["robber"]])},
        }

    def match(self, events: list[dict]) -> dict:
        m = {"id": self.id, "status": self.status, "view": self.view(), "events": events}
        if self.status != "active":
            g = self.g
            m["result"] = {"id": self.id, "won": g.winner == self.human,
                           "reason": "action_limit" if g.capped else
                           "victory" if g.done else self.status,
                           "humanScore": g.vp[self.human], "aiScore": g.vp[1 - self.human]}
            if self.owner:
                m["result"].update({"username": self.owner["username"], "claimed": True, **self.ranked})
        if self.owner:
            m["user"] = self.owner
        return json.loads(json.dumps(m))

    # ---- the protocol ----

    def settle(self):
        """Ends the game if it is won, or nobody moved for the idle timeout."""
        if self.g is None or self.status != "active":
            return
        if self.g.done:
            self.end("completed")
        elif self.clock and self.clock() - self.touched > self.idle:
            self.end("expired")

    def end(self, status: str):
        self.status = status
        self.finished.append((self.seed, self.g, status))

    def request(self, method, path, body, headers, timeout):
        self.calls.append((method, path, json.loads(json.dumps(body)), dict(headers),
                           self.clock() if self.clock else 0.0))
        self.settle()
        mine = self.g is not None and self.owner == self.user
        active = mine and self.status == "active"
        if (method, path) == ("GET", "/api/session"):
            return 200, {"user": self.user, "xEnabled": False, "idleTimeoutMs": int(1000 * self.idle),
                         "activeMatchId": self.id if active else None}, {}
        command = (body or {}).get("commandId")
        if command in self.responses:
            return self.responses[command]
        if (method, path) == ("POST", "/api/games"):
            if not active:
                self.start()
                self.run_opponent(self.think or math.inf)
            return self.answer(command, 0)
        m = re.fullmatch(r"/api/games/([^/]+)(/actions)?", path)
        if not m or not mine or m.group(1) != self.id:
            return 404, {"error": "not found", "code": "not_found"}, {}
        if method == "GET":
            start = self.revision
            if active and self.think:
                self.run_opponent(self.think)
                self.settle()
            return 200, self.match(self.events[start:]), {}
        if not active:
            return 410, {"error": "game over", "code": "gone"}, {}
        if body["revision"] != self.revision:
            return 409, {"error": "stale revision", "code": "stale_revision"}, {}
        steps = self.steps(body["action"])
        if steps is None:
            return 400, {"error": "illegal action", "code": "illegal"}, {}
        start = self.revision
        self.play(steps)
        self.applied += 1
        if not self.think:
            self.run_opponent()
        self.settle()
        return self.answer(command, start)

    def steps(self, action: dict) -> list | None:
        """An action as our steps, or None if it is not one the site offers."""
        g = self.g
        if g.done or g.decider != self.human:
            return None
        if g.phase == self.ce.Phase.DISCARD:
            args, hand = action["args"], g.hand(self.human)
            owed = g.state_dict()["pending_discard"][self.human]
            if action["kind"] != "discard" or len(args) != 5 or sum(args) != owed or \
                    any(not 0 <= n <= h for n, h in zip(args, hand)):
                return None
            return [(int(self.ce.ActionType.DISCARD), r) for r in range(5) for _ in range(args[r])]
        return self.options().get(json.dumps({"kind": action["kind"], "args": action["args"]}))

    def answer(self, command, start: int):
        events = [e for e in self.events[start:]
                  if not (self.omit_own and e["seat"] == self.human ^ self.flip)]
        out = 200, self.match(events), {}
        self.responses[command] = out
        return out


class SignedInSite(urllib.request.HTTPSHandler):
    """A site with sessions, as the https handler of ladder_account's opener: no socket is opened.
    sessions: secret -> user; the secret comes in the cookie or header `name`. `at` maps the n-th
    posted move to what happens then:

    expire: the session ends, and requests without one get a 401; vanish: it ends, and the site sees
    a guest; clear: it ends with a Set-Cookie; renew: the answer renews the cookie to `renewed`;
    away: a redirect to another host; home: one within the site; quote: a 400 whose text repeats the
    request's secret; burst: an exception that does."""

    def __init__(self, inner, site: FakeSite, sessions: dict[str, dict], *, name: str = "sid",
                 at: dict[int, str] | None = None, renewed: str = ""):
        super().__init__()
        self.inner, self.site, self.sessions, self.name = inner, site, dict(sessions), name
        self.at, self.renewed, self.moves, self.strict = dict(at or {}), renewed, 0, False
        self.seen: list[tuple[str, str, dict]] = []     # method, whole URL, headers of every request

    def https_open(self, req):
        headers = {k.lower(): v for k, v in req.header_items()}
        self.seen.append((req.get_method(), req.full_url, headers))
        cookies = dict(c.split("=", 1) for c in headers.get("cookie", "").split("; ") if "=" in c)
        secret = cookies.get(self.name) or headers.get(self.name.lower())
        path, event, extra = req.selector, None, []
        if path.endswith("/actions"):
            event = self.at.pop(self.moves, None)
            self.moves += 1
        if event in ("expire", "vanish", "clear"):
            user = self.sessions.pop(secret)
            self.strict = event == "expire"
            if event == "clear":
                self.sessions["-"], extra = user, [("Set-Cookie", f"{self.name}=; Max-Age=0; Path=/")]
                secret = "-"        # this one answer still counts
        if event == "renew":
            self.sessions[self.renewed] = self.sessions.pop(secret)
            extra, secret = [("Set-Cookie", f"{self.name}={self.renewed}; HttpOnly; Path=/")], self.renewed
        if event == "burst":
            raise ValueError(f"Invalid header value {secret!r}")
        if event in ("away", "home"):
            to = "https://evil.example/login" if event == "away" else "/login"
            return self.reply(req, 302, None, [("Location", to)])
        if event == "quote":
            return self.reply(req, 400, {"error": f"bad cookie {secret} of a@b.example", "code": secret}, [])
        self.site.user = self.sessions.get(secret)
        if self.strict and self.site.user is None:
            return self.reply(req, 401, {"error": "signed out", "code": "unauthorized"}, [])
        status, data, got = self.inner.request(req.get_method(), path, json.loads(req.data) if req.data
                                               else None, headers, req.timeout)
        return self.reply(req, status, data, [*got.items(), *extra])

    @staticmethod
    def reply(req, status, data, headers):
        h = email.message.Message()
        for k, v in headers:
            h[k] = v
        r = urllib.response.addinfourl(io.BytesIO(json.dumps(data).encode()), h, req.full_url, status)
        r.msg = "simulated"
        return r


class Crash(BaseException):
    """The client's process dies here."""


class Faults:
    """Breaks a transport: `at` maps the n-th posted move (0, 1, ...) to a fault, and a share `rate`
    of the other requests meet a short random one.

    drop: lost on the way there; lost: applied, but the answer is lost; busy: 503 with Retry-After;
    limit: 429 with Retry-After (`after`); broken: 200 with no JSON; conflict: a 409; refuse: a 400
    for a legal move; outage: the next 25 requests fail; sleep: 2 hours pass, then the request fails;
    crash, crash-late: the process dies before or after the move is applied; end: the site abandons
    the game; forbid: a 403."""

    SHORT = ("drop", "lost", "busy", "limit", "broken")

    def __init__(self, inner, clock, error, at: dict[int, str] | None = None, rate: float = 0.0,
                 after: str = "7", seed: int = 0):
        self.inner, self.clock, self.error = inner, clock, error
        self.at, self.rate, self.after = dict(at or {}), rate, after
        self.rng, self.moves, self.down = np.random.default_rng(seed), 0, 0
        self.met: list[str] = []

    def request(self, method, path, body, headers, timeout):
        def send():
            return self.inner.request(method, path, body, headers, timeout)

        if self.down > 0:
            self.down -= 1
            raise self.error("simulated: no connection")
        fault = None
        if path.endswith("/actions"):
            fault = self.at.pop(self.moves, None)
            self.moves += fault is None     # the retry counts, not the failure
        if fault is None and self.rng.random() < self.rate:
            fault = self.SHORT[self.rng.integers(len(self.SHORT))]
        if fault is None:
            return send()
        self.met.append(fault)
        if fault == "outage":
            self.down = 24
        if fault == "sleep":
            self.clock.t += 7200
        if fault == "crash":
            raise Crash()
        if fault == "end":
            self.inner.end("abandoned")
            return send()
        if fault == "busy":
            return 503, {"error": "busy", "code": "unavailable"}, {"Retry-After": "3"}
        if fault == "limit":
            return 429, {"error": "slow down", "code": "rate_limited"}, {"retry-after": self.after}
        if fault == "broken":
            return 200, None, {}
        if fault == "conflict":
            return 409, {"error": "stale revision", "code": "stale_revision"}, {}
        if fault == "refuse":
            return 400, {"error": "illegal action", "code": "illegal"}, {}
        if fault == "forbid":
            return 403, None, {}
        if fault in ("lost", "crash-late"):
            send()
        if fault == "crash-late":
            raise Crash()
        raise self.error(f"simulated: {fault}")
