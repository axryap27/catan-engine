#!/usr/bin/env python3
"""Play the 1v1 game against our bot in a browser, watch it play, and step through saved games.

    .venv/bin/python tools/web.py [--net FILE] [--port N] [--games DIR] [--threads N] [--open]

One process on the standard library's HTTP server, for this computer only: it listens on
127.0.0.1 and serves tools/web/ (one page, plain JavaScript, no build step, nothing from the
network) and a small JSON interface. There is one game at a time (Session); every open tab shows
it. The engine decides everything: a move is accepted only if it is in Game.legal_actions().

Threads. HTTP threads read the session or play the person's move under its lock. One worker
thread runs every search (GraphPlayer keeps scratch, so it stays on one thread) on a copy of the
game with the lock released, so the page answers while the bot thinks. A result whose game has
been replaced in the meantime is dropped.

Hidden cards. In 1v1 only development cards are hidden: which ones the bot holds, and the order
of the deck. (Every resource that moves is seen by both players.)
- The bot's choices go through GraphPlayer, which reads only what its seat may know; so does a
  hint, which asks it for the person's seat.
- The page is sent a view of the person's seat (position, public_event, public_insight): no
  hidden card of the bot, no seed, and no list of the bot's legal moves. The bot's thoughts name
  no development card it has not played and carry none of its own values, which depend on its
  hand; the win chance during a game is the network's value of what the person sees.
- When the game is over, or no person plays (watch, replay), everything is shown.

Requests from other websites. The Host header must be this server's own address (DNS
rebinding), an Origin, if sent, must be too, and every /api request needs the token that only
the served page contains, in a header that a page of another origin cannot send.

Interface (JSON; errors are {"error": text} with a 4xx status):
  GET  /api/meta      the board's geometry, the rules, the strengths
  GET  /api/state     ?rev=N waits until the session differs from N (at most POLL_SECONDS);
                      insight=1 adds the bot's thoughts, count=1 the resources counted from
                      public events, game=ID&log=K leaves out the first K log entries
  POST /api/new       {mode: play|watch, strength, seat: 0|1|null, seed: int|null, opponent}
  POST /api/act       {game, ply, moves: [[type, arg], ...]}: one move, with its sub-steps
  POST /api/hint      {game, ply}
  POST /api/watch     {game, paused?, step?, delay?}
  GET  /api/games     the saved games
  GET  /api/replay    ?id=NAME: every position of one
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import secrets
import sys
import threading
import time
import traceback
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).resolve().parent / "web"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h2h  # noqa: E402

DEFAULT_NET = REPO / "runs" / "h2h" / "distill2_v2.bin"
STRENGTHS = {
    "quick": "sims=64&stop=1",
    "strong": "sims=256&check=1",
    "full": "sims=2048&stop=1&cap=4096&setup=8192&check=1",  # beat theirs:full, 223-177
}
VARIANT = "dcog1v1"
FORMAT = 1                  # of the saved games
POLL_SECONDS = 20.0
MAX_BODY = 1 << 16
MAX_FILE = 1 << 21
MAX_SEED = 1 << 53          # what a JavaScript number holds exactly
MAX_DELAY = 10.0
TOP_MOVES = 5
STREAM_BOT, STREAM_HINT = 70, 72
NAME = re.compile(r"[A-Za-z0-9-]{1,80}\Z")


class Refused(Exception):
    """A request that cannot be served; the text is shown to the person."""

    def __init__(self, status: int, text: str):
        super().__init__(text)
        self.status = status


def import_engine():
    """The first catan_engine build recent enough for the move check: PYTHONPATH, build/python,
    build/h2h-python."""
    env = [Path(x).absolute() for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x]
    for d in (*env, REPO / "build" / "python" / "bind", REPO / "build" / "h2h-python" / "bind"):
        stub = d / "catan_engine.pyi"
        if stub.exists() and "check_local" in stub.read_text():
            sys.path.insert(0, str(d))
            import catan_engine
            return catan_engine
    raise SystemExit("No build of the Python module with the move check. Build it first:\n"
                     "  cmake --preset python && cmake --build --preset python")


# ---- the players ------------------------------------------------------------------------------

class Bots:
    """The players by name ("quick", "strong", "full", "greedy"), made when first used. choose()
    is for the worker thread only; win_chance() may be called from any."""

    def __init__(self, ce, net_path, threads: int):
        self.ce, self.path, self.threads = ce, Path(net_path).resolve(), threads
        if "?" in str(self.path):
            raise ValueError("the network's path must not contain '?'")
        self.pool = ThreadPoolExecutor(threads, thread_name_prefix="net")
        self.players: dict[str, h2h.OurGraph] = {}
        self.net = ce.GraphNet(self.path.read_bytes())
        if self.net.feature_version != ce.GRAPH_FEATURE_VERSION:
            raise ValueError(f"{self.path.name} reads version {self.net.feature_version} of the "
                             f"graph features, this build writes {ce.GRAPH_FEATURE_VERSION}")
        self.backend = "blas" if ce.GraphNet.blas_available() else "portable"
        if self.backend == "blas":
            ce.GraphNet.blas_single_threaded()
        self.net.set_backend(self.backend)

    def forward(self, net):
        """The move check's positions, each batch split over the CPU threads."""
        def part(x):
            logits, value = net.forward(x)
            return logits, 1 / (1 + np.exp(-value))

        def run(x):
            x = np.asarray(x, np.float32)
            parts = np.array_split(x, min(self.threads, max(1, len(x) // 4)))
            out = list(self.pool.map(part, parts))
            return tuple(np.concatenate(p) for p in zip(*out))
        return run

    def player(self, name: str) -> h2h.OurGraph:
        if name not in self.players:
            spec = f"{self.path}?{STRENGTHS[name]}&backend={self.backend}"
            self.players[name] = h2h.OurGraph(self.ce, spec, self.forward)
        return self.players[name]

    def choose(self, name: str, game, rng: int) -> tuple[tuple[int, int], dict | None]:
        """The move of game's decider, and what the search thought (None: nothing searched)."""
        if name == "greedy":
            return game.greedy_action(), None
        bot = self.player(name)
        p = bot.setup if game.phase == self.ce.Phase.SETUP else bot.player
        before, t0 = p.stats()["searched"], time.perf_counter()
        move = tuple(int(x) for x in p.choose(game, rng))
        if p.stats()["searched"] == before:
            return move, None
        return move, self.thoughts(game, move, p.last_search(), time.perf_counter() - t0)

    def thoughts(self, game, move, search: dict, seconds: float) -> dict:
        root = search["root"]
        total = sum(m["visits"] for m in root) or 1
        rows = sorted(root, key=lambda m: (-m["visits"], -m["prior"]))
        by_visits = tuple(int(x) for x in rows[0]["action"])
        kept = [m for m in rows if m["visits"]][:TOP_MOVES + 4]
        kept += [m for m in rows if tuple(m["action"]) == move and m not in kept]
        q = next(m["q"] for m in root if tuple(m["action"]) == move)
        out = {"phase": int(game.phase), "move": list(move), "win": round(float(q), 4),
               "options": len(root), "sims": int(search["simulations"]),
               "seconds": round(seconds, 3),
               "top": [[*(int(x) for x in m["action"]), round(m["visits"] / total, 4),
                        round(float(m["q"]), 4)] for m in kept]}
        check = search.get("check")
        if check:
            out["check"] = {"changed": bool(check["overridden"]), "from": list(by_visits),
                            "gain": round(float(check["gain"]), 4)}
        return out

    def win_chance(self, game) -> float:
        """The network's P(win) of game's decider, from what that seat may know."""
        _, value = self.net.forward(game.graph_observation()[None])
        return 1 / (1 + math.exp(-float(value[0])))


# ---- what is shown ----------------------------------------------------------------------------

def geometry(ce) -> dict:
    """Hexes and corners as plane points (hex size 1), edges as corner pairs."""
    t = ce.topology()
    s = math.sqrt(3) / 2
    hexes = [((2 * q + r) * s, r * 1.5) for q, r in t["hex_coord"]]
    corner = [(0, -1), (s, -.5), (s, .5), (0, 1), (-s, .5), (-s, -.5)]
    vertices = [None] * len(t["vertex_hexes"])
    for (x, y), vs in zip(hexes, t["hex_vertices"]):
        for (dx, dy), v in zip(corner, vs):
            vertices[v] = (round(x + dx, 4), round(y + dy, 4))
    return {"hexes": [(round(x, 4), y) for x, y in hexes], "vertices": vertices,
            "edges": t["edge_vertices"], "hex_vertices": t["hex_vertices"],
            "vertex_hexes": t["vertex_hexes"]}


def board_view(g) -> dict:
    b = g.board()
    return {"hex": b["hex_type"], "token": b["token"],
            "ports": [[int(k), *p[1:]] for k, p in zip(b["port_type"], b["ports"])],
            "vertex_port": b["vertex_port"]}


def position(ce, g, viewer: int | None) -> dict:
    """The position as seat `viewer` sees it; None: with everything open."""
    s = g.state_dict()
    players = []
    for p in range(2):
        d = {"vp": s["public_vp"][p], "cards": s["hand_size"][p], "dev": s["dev_count"][p],
             "knights": s["knights_played"][p], "road": s["road_len"][p],
             "left": s["pieces_left"][p], "discard": s["pending_discard"][p]}
        if viewer is None or viewer == p:
            # dev_bought_this_turn is per card, and always the current player's.
            fresh = s["dev_bought_this_turn"] if p == g.current_player else [0] * 5
            d.update(hand=s["hands"][p], devs=s["dev_held"][p], fresh=fresh, total_vp=g.vp[p])
        players.append(d)
    return {"players": players, "robber": s["robber"], "bank": s["bank"],
            "pieces": [[v, *map(int, x)] for v, x in enumerate(s["vertex"]) if x],
            "roads": s["roads"][:2], "deck": s["dev_deck_remaining"], "dice": s["dice"],
            "phase": int(g.phase), "turn": g.turn, "current": g.current_player,
            "decider": g.decider, "longest": s["longest_road_holder"],
            "army": s["largest_army_holder"], "over": g.done, "winner": g.winner}


def public_event(ce, e, viewer: int | None) -> list:
    """[type, player, target, a, b], with a None where `viewer` does not see the card."""
    hidden = viewer is not None and (
        (e.type == ce.EventType.DEV_BOUGHT and e.player != viewer)
        or (e.type == ce.EventType.STEAL and viewer not in (e.player, e.target)))
    return [int(e.type), e.player, e.target, None if hidden else e.a, e.b]


def public_insight(ce, t: dict, viewer: int | None) -> dict | None:
    """A thought as `viewer` may see it. Of the other seat's: no development card that it did
    not play, no value (they depend on its hand), and nothing at all where leaving the cards out
    leaves no choice, since the thought itself would then show that it holds one."""
    if viewer is None or t["seat"] == viewer:
        return {**t, "top": t["top"][:TOP_MOVES]}
    P = ce.Phase
    inside = t["phase"] in (P.YOP_PICK, P.MONOPOLY_PICK)

    def shown(m):
        return inside or m[0] != ce.ActionType.PLAY_DEV or list(m[:2]) == t["move"]
    if not inside and t["open_options"] < 2:
        return None
    top = [m for m in t["top"] if shown(m)]
    total = sum(m[2] for m in top) or 1
    out = {k: t[k] for k in ("ply", "seat", "turn", "phase", "move", "sims", "seconds")}
    out["top"] = [[m[0], m[1], round(m[2] / total, 4), None] for m in top[:TOP_MOVES]]
    if "check" in t:
        out["check"] = {"changed": t["check"]["changed"]}
    return out


class Counter:
    """Both hands of resources, counted from public events alone."""

    def __init__(self):
        self.hands = [[0] * 5, [0] * 5]

    def see(self, ce, e):
        E, h = ce.EventType, self.hands
        if e.type == E.GAIN:
            h[e.player][e.a] += e.b
        elif e.type in (E.SPEND, E.DISCARD):
            h[e.player][e.a] -= e.b
        elif e.type in (E.STEAL, E.MONOPOLY):
            n = 1 if e.type == E.STEAL else e.b
            h[e.player][e.a] += n
            h[e.target][e.a] -= n


def whole(x, lo: int, hi: int, what: str) -> int:
    if type(x) is not int or not lo <= x < hi:
        raise Refused(400, f"{what} must be a whole number from {lo} to {hi - 1}")
    return x


# ---- saved games ------------------------------------------------------------------------------

class Library:
    """Finished games as JSON files: the seed, the moves and the bot's thoughts."""

    def __init__(self, ce, folder: Path):
        self.ce, self.folder = ce, Path(folder)

    def save(self, record: dict) -> str:
        self.folder.mkdir(parents=True, exist_ok=True)
        now = time.time()       # to the millisecond, so that the names sort by time
        name = (time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
                + f"-{int(now * 1000) % 1000:03d}-{secrets.token_hex(3)}")
        tmp = self.folder / (name + ".tmp")
        tmp.write_text(json.dumps(record, separators=(",", ":")))
        tmp.replace(self.folder / (name + ".json"))
        return name

    def read(self, name: str) -> dict:
        if not NAME.match(name):
            raise Refused(400, "not the name of a saved game")
        path = self.folder / (name + ".json")
        try:
            if path.stat().st_size > MAX_FILE:
                raise Refused(422, "that file is too large for a saved game")
            r = json.loads(path.read_text())
        except (FileNotFoundError, NotADirectoryError):
            raise Refused(404, "there is no saved game of that name") from None
        except (OSError, ValueError, RecursionError):
            raise Refused(422, "that saved game cannot be read") from None
        try:
            ok = (r["format"] == FORMAT and r["variant"] == VARIANT and type(r["seed"]) is int
                  and 0 <= r["seed"] < MAX_SEED and r["mode"] in ("play", "watch")
                  and r["me"] in (0, 1, None) and len(r["players"]) == 2
                  and all(type(p) is str and len(p) < 20 for p in r["players"])
                  and type(r["saved"]) is str and len(r["vp"]) == 2
                  and all(type(v) is int for v in r["vp"]) and r["winner"] in (0, 1, None)
                  and type(r["moves"]) is list and type(r["turns"]) is int
                  and all(type(x) is dict and type(x["ply"]) is int for x in r["insight"])
                  and all(len(p) == 3 for p in r["chance"]))
        except (KeyError, TypeError):
            ok = False
        if not ok:
            raise Refused(422, "that file is not a saved game of this version")
        return r

    def list(self) -> list[dict]:
        out = []
        for path in sorted(self.folder.glob("*.json"), reverse=True)[:200]:
            try:
                r = self.read(path.stem)
            except Refused:
                continue
            out.append({"id": path.stem, **{k: r[k] for k in (
                "saved", "mode", "me", "players", "winner", "vp", "turns", "seed")}})
        return out

    def replay(self, name: str) -> dict:
        r, ce = self.read(name), self.ce
        g = ce.Game(r["seed"], variant=VARIANT)
        frames = [{"at": position(ce, g, None), "move": None, "events": []}]
        for m in r["moves"]:
            if not (type(m) is list and len(m) == 2 and all(type(x) is int for x in m)
                    and not g.done and tuple(m) in g.legal_actions()):
                raise Refused(422, f"move {len(frames)} of that saved game is not legal")
            seat = g.decider
            events = [public_event(ce, e, None) for e in g.step(*m)]
            frames.append({"at": position(ce, g, None), "seat": seat, "move": m, "events": events})
        return {"id": name, "board": board_view(g), "frames": frames,
                **{k: r[k] for k in ("mode", "me", "players", "winner", "vp", "seed", "saved",
                                     "insight", "chance")}}


# ---- the game being played --------------------------------------------------------------------

class Session:
    def __init__(self, ce, bots: Bots, library: Library, pace: float = 0.5):
        self.ce, self.bots, self.library, self.pace = ce, bots, library, pace
        self.lock = threading.Condition()
        self.rev = 0
        self.id = None          # the game's; None before the first
        self.closed = False
        self.worker = threading.Thread(target=self._work, name="bot", daemon=True)
        self.worker.start()

    def _changed(self):
        self.rev += 1
        self.lock.notify_all()

    def close(self):
        with self.lock:
            self.closed = True
            self._changed()
        self.worker.join(30)
        self.bots.pool.shutdown(wait=False, cancel_futures=True)

    # -- requests

    def new(self, body: dict):
        mode, strength = body.get("mode"), body.get("strength")
        if mode not in ("play", "watch"):
            raise Refused(400, "mode must be play or watch")
        if strength not in list(STRENGTHS):     # it may be of any type
            raise Refused(400, "strength must be one of " + ", ".join(STRENGTHS))
        seat, seed = body.get("seat"), body.get("seed")
        seat = secrets.randbelow(2) if seat is None else whole(seat, 0, 2, "seat")
        seed = secrets.randbelow(10**9) if seed is None else whole(seed, 0, MAX_SEED, "the seed")
        rival = "you"
        if mode == "watch":
            rival = body.get("opponent", strength)
            if rival not in (*STRENGTHS, "greedy"):
                raise Refused(400, "opponent must be greedy or one of " + ", ".join(STRENGTHS))
        game = self.ce.Game(seed, variant=VARIANT)
        with self.lock:
            self.id, self.mode, self.seed, self.g = secrets.token_hex(6), mode, seed, game
            self.me = seat if mode == "play" else None
            # In watch `seat` is the chosen strength's, in play the person's.
            self.players = [strength, strength]
            self.players[seat if mode == "play" else 1 - seat] = rival
            self.moves, self.log, self.insight, self.chance = [], [], [], []
            self.counter, self.board = Counter(), board_view(game)
            self.thinking = self.hint = self.error = self.saved = None
            self.hint_wanted, self.paused, self.steps = False, False, 0
            self.delay, self.moved_at = self.pace, 0.0
            self._see_chance()
            self._changed()

    def _current(self, body: dict):
        if self.id is None or body.get("game") != self.id:
            raise Refused(409, "that game has been replaced by another one")

    def _my_turn(self, body: dict):
        self._current(body)
        if self.me is None or self.g.decider != self.me:
            raise Refused(409, "it is not your move")
        if whole(body.get("ply"), 0, 1 << 20, "ply") != len(self.moves):
            raise Refused(409, "the game has moved on since then")

    def act(self, body: dict):
        moves = body.get("moves")
        if type(moves) is not list or not 1 <= len(moves) <= 64 or not all(
                type(m) is list and len(m) == 2 and all(type(x) is int for x in m) for m in moves):
            raise Refused(400, "moves must be a list of [type, arg]")
        P = self.ce.Phase
        with self.lock:
            self._my_turn(body)
            # All of them or none: tried on a copy first. Later moves may only be the steps of
            # the first, so a refusal says nothing about dice or cards not yet drawn.
            trial = self.g.copy()
            steps = ((P.DISCARD,) if trial.phase == P.DISCARD
                     else (P.EXCHANGE_RECV, P.YOP_PICK, P.MONOPOLY_PICK))
            for i, m in enumerate(moves):
                if i and trial.phase not in steps:
                    raise Refused(400, "only the steps of one move can be sent together")
                if trial.done or trial.decider != self.me or tuple(m) not in trial.legal_actions():
                    raise Refused(400, "the rules do not allow that move here")
                trial.step(*m)
            for m in moves:
                self._step(m)
            while self.g.phase == P.STEAL and self.g.decider == self.me:  # one possible victim
                self._step(self.g.legal_actions()[0])
            self._changed()

    def ask_hint(self, body: dict):
        with self.lock:
            self._my_turn(body)
            self.error = None
            if not self.hint:
                self.hint_wanted = True
            self._changed()

    def watch(self, body: dict):
        with self.lock:
            self._current(body)
            if self.mode != "watch":
                raise Refused(409, "only a game between bots can be paused")
            paused, delay = body.get("paused", self.paused), body.get("delay", self.delay)
            step = body.get("step", False)
            if type(paused) is not bool or type(step) is not bool:
                raise Refused(400, "paused and step must be true or false")
            if type(delay) not in (int, float) or not 0 <= delay <= MAX_DELAY:
                raise Refused(400, f"delay must be from 0 to {MAX_DELAY:g} seconds")
            self.paused, self.delay = paused or step, float(delay)
            self.steps = min(self.steps + 1, 20) if step else 0
            self.error = None
            self._changed()

    def state(self, rev: int | None, insight: bool, count: bool, game: str | None, log: int) -> dict:
        with self.lock:
            if rev is not None:
                self.lock.wait_for(lambda: self.rev != rev or self.closed, POLL_SECONDS)
            if self.id is None:
                return {"rev": self.rev, "game": None}
            g, ce = self.g, self.ce
            viewer = None if g.done else self.me
            first = log if game == self.id and 0 <= log <= len(self.log) else 0
            out = {
                "rev": self.rev, "game": self.id, "mode": self.mode, "me": self.me,
                "players": self.players, "ply": len(self.moves), "board": self.board,
                "at": position(ce, g, viewer), "legal": [], "thinking": self.thinking,
                "error": self.error, "paused": self.paused, "delay": self.delay,
                "saved": self.saved, "log_from": first,
                "log": [[n, public_event(ce, e, viewer)] for n, e in self.log[first:]]}
            if viewer is None:
                out["seed"] = self.seed
            if not g.done and self.me is not None and g.decider == self.me:
                out["legal"] = g.legal_actions()
                out["rates"] = self.rates()
            if count and self.me is not None:
                out["counted"] = self.counter.hands[1 - self.me]
            if insight:
                seen = [public_insight(ce, t, viewer) for t in self.insight[-12:]]
                out["insight"] = {
                    "chance": [c for c in self.chance if viewer is None or c[2] == viewer],
                    "last": next((t for t in reversed(seen) if t), None),
                    "hint": self.hint, "hint_wanted": self.hint_wanted}
            return out

    def rates(self) -> list[int]:
        """Cards the person gives the bank for one, per resource."""
        ports = {self.board["vertex_port"][v] for v, x in enumerate(self.g.state_dict()["vertex"])
                 if x and x[0] == self.me}
        return [2 if r in ports else 3 if 5 in ports else 4 for r in range(5)]

    # -- the game (with the lock held)

    def _step(self, move):
        for e in self.g.step(*move):
            self.log.append((self.g.turn, e))
            self.counter.see(self.ce, e)
        self.moves.append([int(x) for x in move])
        self.hint, self.hint_wanted, self.moved_at = None, False, time.monotonic()
        if self.g.done:
            self._save()
        else:
            self._see_chance()

    def _see_chance(self):
        """One point of the win-chance graph: [ply, P(seat 0 wins), whose view]."""
        if len(self.g.legal_actions()) > 1:
            seat, p = self.g.decider, self.bots.win_chance(self.g)
            self.chance.append([len(self.moves), round(p if seat == 0 else 1 - p, 4), seat])

    def _save(self):
        g = self.g
        self.chance.append([len(self.moves), 0.5 if g.winner is None else 1.0 - g.winner, None])
        try:
            self.saved = self.library.save({
                "format": FORMAT, "variant": VARIANT, "seed": self.seed, "mode": self.mode,
                "me": self.me, "players": self.players, "saved": time.strftime("%Y-%m-%d %H:%M"),
                "winner": g.winner, "vp": g.vp[:2], "turns": g.turn, "moves": self.moves,
                "insight": self.insight, "chance": self.chance})
        except OSError as e:
            self.error = f"The game could not be saved: {e.strerror}"

    # -- the worker

    def _job(self) -> str | None:
        if self.closed:
            return "stop"
        if self.id is None or self.g.done or self.error:
            return None
        if self.mode == "watch":
            return "move" if not self.paused or self.steps else None
        if self.g.decider != self.me:
            return "move"
        return "hint" if self.hint_wanted else None

    def _work(self):
        while True:
            with self.lock:
                self.lock.wait_for(self._job)
                job = self._job()
                if job == "stop":
                    return
                game, ply, g = self.id, len(self.moves), self.g.copy()
                seat = g.decider
                name = self.players[1 - seat if job == "hint" else seat]
                stream = STREAM_HINT if job == "hint" else STREAM_BOT
                rng = h2h.mix(self.seed, stream + seat, ply)
                self.thinking = {"seat": seat, "job": job}
                self._changed()
            error = move = thought = None
            try:
                move, thought = self.bots.choose(name, g, rng)
                if thought:
                    kinds = sum(t != self.ce.ActionType.PLAY_DEV for t, _ in g.legal_actions())
                    thought.update(ply=ply, seat=seat, turn=g.turn, open_options=kinds)
            except Exception as e:  # shown in the page; the server and the game stay up
                traceback.print_exc()
                error = f"The bot stopped with an error ({type(e).__name__}). Start a new game."
            with self.lock:
                here = lambda: self.id == game and len(self.moves) == ply  # noqa: E731
                if job == "move" and not error:
                    # Not faster than one can follow; a step asked for comes at once.
                    while here() and not self.closed and not self.steps:
                        left = self.moved_at + self.delay - time.monotonic()
                        if left <= 0 and not self.paused:
                            break
                        self.lock.wait(None if self.paused else left)
                if self.closed or not here():
                    if self.id == game:
                        self.thinking = None
                        self._changed()
                    continue
                self.thinking, self.error = None, error
                if error:
                    pass
                elif job == "hint":
                    self.hint_wanted = False
                    self.hint = {"move": list(move), "top": []}
                    if thought:
                        self.hint = {**thought, "top": thought["top"][:TOP_MOVES]}
                else:
                    self.steps = max(0, self.steps - 1)
                    if thought:
                        self.insight.append(thought)
                    try:
                        self._step(move)
                    except Exception as e:
                        traceback.print_exc()
                        self.error = f"The bot's move failed ({type(e).__name__}). Start a new game."
                self._changed()


# ---- HTTP -------------------------------------------------------------------------------------

FILES = {"/": ("index.html", "text/html; charset=utf-8"),
         "/app.js": ("app.js", "text/javascript; charset=utf-8"),
         "/style.css": ("style.css", "text/css; charset=utf-8")}
HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
                               "connect-src 'self'; img-src 'self' data:; base-uri 'none'; "
                               "form-action 'none'; frame-ancestors 'none'",
    "Cross-Origin-Resource-Policy": "same-origin", "Cross-Origin-Opener-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60
    server_version, sys_version = "web", ""

    def log_message(self, *_):
        pass

    def reply(self, status: int, body: bytes, kind: str):
        self.send_response(status)
        for k, v in HEADERS.items():
            self.send_header(k, v)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        if status >= 400:       # the body may not have been read
            self.close_connection = True
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, status: int, value):
        self.reply(status, json.dumps(value, separators=(",", ":")).encode(), "application/json")

    def guard(self, api: bool):
        hosts = self.server.hosts
        if self.headers.get_all("Host", []) not in [[h] for h in hosts]:
            raise Refused(403, "unknown host")
        origin = self.headers.get("Origin")
        if origin is not None and origin not in ["http://" + h for h in hosts]:
            raise Refused(403, "requests from other websites are not accepted")
        if api and not secrets.compare_digest(
                self.headers.get("X-Token", "").encode("utf-8", "replace"),
                self.server.token.encode()):
            raise Refused(403, "the server was restarted: reload the page")

    def body(self) -> dict:
        if self.headers.get("Content-Type", "").partition(";")[0].strip() != "application/json":
            raise Refused(415, "send JSON")
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[0-9]{1,9}", length):
            raise Refused(411, "send a Content-Length")
        if int(length) > MAX_BODY:
            raise Refused(413, "too much data")
        try:
            value = json.loads(self.rfile.read(int(length)))
        except (ValueError, RecursionError):
            raise Refused(400, "that is not JSON") from None
        if type(value) is not dict:
            raise Refused(400, "send a JSON object")
        return value

    def route(self, method: str):
        try:
            url = urlsplit(self.path)
            api = url.path.startswith("/api/")
            self.guard(api)
            if api:
                self.send_json(200, self.api(method, url))
            elif method == "GET" and url.path in FILES:
                name, kind = FILES[url.path]
                data = (PAGE / name).read_bytes()
                self.reply(200, data.replace(b"{{token}}", self.server.token.encode()), kind)
            else:
                raise Refused(404, "nothing here")
        except Refused as e:
            self.send_json(e.status, {"error": str(e)})
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception:
            traceback.print_exc()
            self.send_json(500, {"error": "the server failed on that request"})

    def do_GET(self):
        self.route("GET")

    def do_POST(self):
        self.route("POST")

    def api(self, method: str, url):
        s, name = self.server.session, url.path[len("/api/"):]
        if method == "POST":
            call = {"new": s.new, "act": s.act, "hint": s.ask_hint, "watch": s.watch}.get(name)
            if not call:
                raise Refused(404, "nothing here")
            call(self.body())
            return {"ok": True}
        try:
            q = {k: v[-1] for k, v in parse_qs(url.query, max_num_fields=10).items()}
        except ValueError:
            raise Refused(400, "too many parameters") from None

        def number(key):
            if key in q and not re.fullmatch(r"[0-9]{1,15}", q[key], re.ASCII):
                raise Refused(400, f"{key} must be a whole number")
            return int(q[key]) if key in q else None
        if name == "meta":
            return self.server.meta
        if name == "state":
            return s.state(number("rev"), q.get("insight") == "1", q.get("count") == "1",
                           q.get("game"), number("log") or 0)
        if name == "games":
            return s.library.list()
        if name == "replay":
            return s.library.replay(q.get("id", ""))
        raise Refused(404, "nothing here")


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, ce, session: Session, port: int):
        super().__init__(("127.0.0.1", port), Handler)
        port = self.server_address[1]
        self.hosts = [f"127.0.0.1:{port}", f"localhost:{port}"]
        self.token = secrets.token_urlsafe(24)
        self.session = session
        self.url = f"http://127.0.0.1:{port}/"
        self.meta = {"geometry": geometry(ce), "rules": ce.rules(VARIANT),
                     "strengths": list(STRENGTHS), "net": session.bots.path.name}

    def handle_error(self, request, client_address):
        if not isinstance(sys.exception(), (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


def main():
    ap = argparse.ArgumentParser(description="Play the 1v1 game against our bot in a browser.")
    ap.add_argument("--net", type=Path, default=DEFAULT_NET, help="GraphNet weights (.bin)")
    ap.add_argument("--port", type=int, default=8015, help="0: any free one (default 8015)")
    ap.add_argument("--games", type=Path, default=REPO / "runs" / "web" / "games",
                    help="folder of the saved games")
    ap.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 1),
                    help="CPU threads of the move check (default 6)")
    ap.add_argument("--pace", type=float, default=0.5,
                    help="shortest time between the bot's moves, in seconds (default 0.5)")
    ap.add_argument("--open", action="store_true", help="open the page in the browser")
    args = ap.parse_args()
    if args.threads < 1 or not 0 <= args.pace <= MAX_DELAY:
        ap.error(f"--threads must be at least 1 and --pace from 0 to {MAX_DELAY:g}")
    if not args.net.is_file():
        ap.error(f"no network at {args.net}: give one with --net FILE")
    ce = import_engine()
    try:
        bots = Bots(ce, args.net, args.threads)
    except ValueError as e:
        ap.error(str(e))
    session = Session(ce, bots, Library(ce, args.games), args.pace)
    try:
        server = Server(ce, session, args.port)
    except OSError as e:
        ap.error(f"port {args.port}: {e.strerror} (choose another with --port)")
    print(f"Open {server.url}   (Ctrl-C stops)", flush=True)
    if args.open:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
        session.close()


if __name__ == "__main__":
    main()
