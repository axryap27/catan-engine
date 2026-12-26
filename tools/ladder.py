#!/usr/bin/env python3
"""Plays our 1v1 player on catan.dcog.com, one game at a time, as a guest or (--account) for the
user's own signed-in account. OFFLINE unless the site has said yes: `play` opens a connection only with
--live AND a permission file the user wrote after the approval (Permission); without both it refuses
before anything is loaded. `rehearse` plays the same client against a stand-in site in this process
(ladder_sim.py) and needs no permission.

The site client is jvstokes/catan's (catan/dcog.py, MIT, imported from CATAN_THEIRS, not copied): the
board map, the public-move tracker, the HTTP client. What is ours:
- Follower: their tracker's state -> our Game (Game.from_position) at every decision -> our player ->
  one of the moves the site offers. The player's Game holds only what the site showed us; the
  opponent's development cards and the deck in it are placeholders no player reads.
- Ladder: the game loop: refusals, conflicts, outages, resuming, stopping, records. It never resigns.
- Polite: Retry-After on any answer holds back every later request; the resign path is blocked.
- Record / summary: every response, decision (with our evaluation) and result, for later analysis.
- Account play (ladder_account.py): the user signs in themself and puts the session in a private file.
  Before every game the site must name exactly that account; there is no way back to guest play.

Usage:
  .venv/bin/python tools/ladder.py rehearse --games 2 [--opponent ours:greedy] [--faults 0.05]
  caffeinate -i .venv/bin/python tools/ladder.py play --live --games 1
  caffeinate -i .venv/bin/python tools/ladder.py play --live --account NAME --games 1
  .venv/bin/python tools/ladder.py summary
Stop after the current game: Ctrl-C once, or `touch runs/ladder/STOP` (remove it to play again).
If the client dies in mid-game, run the same command: it takes up the running game.
"""
from __future__ import annotations

import argparse
import email.utils
import fcntl
import gzip
import itertools
import json
import os
import re
import signal
import sys
import time
import traceback
import zlib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h2h as H  # noqa: E402
from dcog_bridge import (  # noqa: E402
    P_DISCARD, P_FREE_ROAD, P_MAIN, P_PRE_ROLL, P_ROBBER, P_SETUP_ROAD, P_SETUP_SETTLE, Ours,
    Reference)
from ladder_account import (  # noqa: E402
    HOST, SESSION_FILE, SITE, AccountTransport, Refused, SessionFile, SignedOut, Stuck, check_account,
    ranking)
from ladder_sim import whole_move  # noqa: E402

RUNS = H.REPO / "runs" / "ladder"
PLAYER = ("ours:runs/h2h/distill2_v2.bin?sims=2048&stop=1&cap=4096&setup=8192&backend=blas"
          "&check=1&threads=4")
BOT = "catan-engine-bot/1.0"
MAX_REFUSED = 5         # refused moves or conflicts at one revision before the client gives up
POLL = (2.0, 20.0)      # seconds between looks at a game in which it is not our turn: first, most
RETRY = (30.0, 300.0)   # seconds between tries when the site cannot be reached: first, most
FULL_DECK = [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1]


# ---- permission -------------------------------------------------------------------------------

@dataclass(frozen=True)
class Permission:
    """The site's yes, as the user wrote it down. All limits are enforced; unknown keys are refused,
    so a limit this client does not know cannot be ignored silently."""
    site: str               # catan.dcog.com
    approved_by: str        # who said yes
    approved_on: str        # when, YYYY-MM-DD
    how: str                # where the yes can be found, e.g. "reply to my email of 2026-12-20"
    max_games: int          # in all
    max_games_per_day: int
    min_seconds_between_requests: float     # at least 1
    ranked_account: str | None = None       # the account the site lets this client play ranked games for


def read_permission(path: Path) -> Permission:
    try:
        d = json.loads(Path(path).read_text())
        p = Permission(**d)
        day = datetime.strptime(p.approved_on, "%Y-%m-%d")
    except FileNotFoundError:
        raise Refused(f"no permission file at {path}") from None
    except (OSError, ValueError, TypeError) as e:
        raise Refused(f"the permission file {path} is not valid: {e}") from None
    if p.site != HOST:
        raise Refused(f"the permission is for {p.site!r}, not {SITE}")
    for key in ("approved_by", "how"):
        text = getattr(p, key)
        if not isinstance(text, str) or len(text.strip()) < 3 or "<" in text or "..." in text:
            raise Refused(f"the permission file must say {key!r}")
    if "ranked_account" in d:
        check_account(p.ranked_account)
    if day > datetime.now():
        raise Refused("the permission is dated in the future")
    for key, least, kinds in (("max_games", 1, int), ("max_games_per_day", 1, int),
                              ("min_seconds_between_requests", 1, (int, float))):
        v = getattr(p, key)
        if isinstance(v, bool) or not isinstance(v, kinds) or not least <= v < float("inf"):
            raise Refused(f"{key} must be a number, at least {least}")
    return p


def live_transport(live: bool, permission: Path, cookies: Path, account: str | None = None,
                   session: Path | None = None, log=print):
    """(transport, Permission): the only place that builds a transport able to reach the site. For an
    account the permission must name it, and the session comes from the user's file."""
    if live is not True:
        raise Refused("live play needs --live")
    p = read_permission(permission)
    if account is not None:
        check_account(account)
        if p.ranked_account is None:
            raise Refused('the permission covers guest games only: it has no "ranked_account"')
        if p.ranked_account != account:
            raise Refused(f"the permission is for ranked games of {p.ranked_account!r}, not {account!r}")
        file = SessionFile(session or SESSION_FILE, account)
        return AccountTransport(file, import_dcog().TransportError, log), p
    D = import_dcog()
    cookies.parent.mkdir(parents=True, exist_ok=True)
    cookies.touch(mode=0o600)       # the guest session: what lets a crashed game be resumed
    cookies.chmod(0o600)
    if not cookies.stat().st_size:
        cookies.write_text("# Netscape HTTP Cookie File\n")
    return D.UrllibTransport(SITE, permission=True, cookie_file=str(cookies)), p


# ---- the site client --------------------------------------------------------------------------

def import_dcog():
    H.import_theirs()
    from catan import dcog
    return dcog


def user_agent(contact: str | None = None) -> str:
    return f"{BOT} (automated client; bot{f'; contact: {contact}' if contact else ''})"


def boot_clock() -> float:
    """Seconds that also pass while the laptop sleeps (time.monotonic stops on macOS)."""
    return time.clock_gettime(getattr(time, "CLOCK_BOOTTIME", time.CLOCK_MONOTONIC))


class Polite:
    """A transport that lets nothing through before the time the site last asked us to wait for,
    and never a resignation."""

    def __init__(self, inner, clock, sleep, log):
        self.inner, self.clock, self.sleep, self.log = inner, clock, sleep, log
        self.not_before = -float("inf")

    @staticmethod
    def retry_after(headers) -> float | None:
        """Retry-After in seconds, from its two forms (seconds, an HTTP date)."""
        text = next((v for k, v in (headers or {}).items() if k.lower() == "retry-after"), None)
        if text is None:
            return None
        try:
            return max(0.0, float(text))
        except ValueError:
            pass
        try:
            return max(0.0, email.utils.parsedate_to_datetime(text).timestamp() - time.time())
        except (ValueError, TypeError):
            return None

    def request(self, method, path, body, headers, timeout):
        if path.endswith("/resign"):
            raise PermissionError("this client never resigns")
        wait = self.not_before - self.clock()
        if wait > 0:
            if wait > 60:
                self.log(f"the site asked us to wait: {wait:.0f} s left")
            self.sleep(wait)
        status, data, headers = self.inner.request(method, path, body, headers, timeout)
        after = self.retry_after(headers)
        if after is not None:
            self.not_before = self.clock() + after
            headers = {**headers, "Retry-After": str(after)}
        return status, data, headers


def account_client(D, account: str):
    """Their client, which plays for one signed-in account instead of refusing it."""
    class AccountClient(D.DcogClient):
        def session(self) -> dict:
            s = self.request("GET", "/api/session")
            if s.get("idleTimeoutMs"):
                self.idle_timeout_s = float(s["idleTimeoutMs"]) / 1000.0
            user = s.get("user")
            if user is None:
                raise SignedOut(f"the site says nobody is signed in: the session of account {account!r} "
                                "has expired, was signed out or is wrong")
            name = user.get("username") if isinstance(user, dict) else None
            if not isinstance(name, str):
                raise SignedOut("the site's answer does not name the account in user.username")
            if name != account:
                raise SignedOut(f"the session belongs to another account, not to {account!r}")
            return s
    return AccountClient


def make_client(transport, *, min_interval: float = 1.0, contact: str | None = None,
                clock=boot_clock, sleep=time.sleep, log=print, account: str | None = None):
    D = import_dcog()
    kind = D.DcogClient if account is None else account_client(D, account)
    client = kind(Polite(transport, clock, sleep, log), clock=clock, sleep=sleep, log=log,
                  min_interval=max(1.0, min_interval))
    client.user_agent = user_agent(contact)
    return client


# ---- our player on the site's game --------------------------------------------------------------

class Engines:
    """Both engines and the index maps between them (dcog_bridge.py)."""

    def __init__(self):
        self.ce = H.import_ce()
        self.E = H.import_theirs()
        self.D = import_dcog()
        self.ours = Ours(self.ce, Reference(os.path.abspath(self.E._LIB_PATH)))
        if not hasattr(self.ce.Game, "from_position"):
            raise RuntimeError("this catan_engine has no Game.from_position: rebuild build/python")


class Follower:
    """Follows one game through the site's responses and decides our moves in it."""

    def __init__(self, engines: Engines, player, log=print):
        self.x, self.player, self.log = engines, player, log
        self.ad = engines.D.Adapter()       # their greedy bot is the policy: the fallback
        self.ended_with = [0, 0]            # public VP of each seat when it last ended a turn
        self._last = None                   # (turn, public VP) of the latest view
        self.told: set[str] = set()

    @property
    def tracker(self):
        return self.ad.tracker

    def observe(self, match: dict):
        self.ad.observe(match)
        tr, v = self.tracker, self.ad.view
        if v is None:
            return
        if v.get("phase") in ("main", "discard"):
            tr.rolled = True                # the tracker cannot know it if it joined in mid-turn
        now = (tr.turn, self.public_vp(v))
        if self._last:
            for turn in range(max(self._last[0], now[0] - 2), now[0]):
                # Turn t is seat t % 2's. We saw the view in which we ended ours; the opponent's end
                # is followed at once by a view of our turn, before anyone gains or loses a point.
                seat = turn % 2
                self.ended_with[seat] = (self._last if seat == tr.human else now)[1][seat]
        elif tr.turn > 0 and tr.cur == tr.human:
            # Joined in mid-game: during our turn the opponent's points can only have dropped.
            self.ended_with[tr.vinco_seat] = now[1][tr.vinco_seat]
        self._last = now
        for note in tr.notes:
            if note.split(" (x")[0] not in self.told:
                self.told.add(note.split(" (x")[0])
                self.log(f"tracker: {note}")

    def public_vp(self, view: dict) -> list[int]:
        """Points on the board, by engine seat (the site's own number may count our VP cards)."""
        tr = self.tracker
        owner, level, _ = tr.bmap.pieces(view["board"], tr.eseat)
        out = []
        for p in (0, 1):
            pl = view["players"][tr.dseat(p)]
            out.append(int(level[owner == p].sum()) + 2 * bool(pl.get("longest_road"))
                       + 2 * bool(pl.get("largest_army")))
        return out

    def position(self):
        """Our Game at the current view."""
        ce, tr, st, o = self.x.ce, self.tracker, self.ad.state(), self.x.ours
        P, ph, me, cur = ce.Phase, st["phase"], int(tr.human), int(st["cur"])
        setup = ph in (P_SETUP_SETTLE, P_SETUP_ROAD)
        rolled = ph in (P_MAIN, P_DISCARD) or \
            ph in (P_ROBBER, P_FREE_ROAD) and (tr.rolled or st["ret_phase"] == P_MAIN)
        owner, level = st["node_owner"], st["node_level"]
        owed = [int(n) for n in st["discard_left"]] if ph == P_DISCARD else [0, 0]
        if ph == P_DISCARD and st["decision"] == me != cur and owed[cur]:
            owed[cur] = 0       # our rules let the roller discard first; the site asked us first
            tr.note("the site asked us to discard before the roller")
        T = ce.topology()
        edge_at = {frozenset(t[1:3]): t for t in T["coast"]}
        harbors = [(edge_at[frozenset((o.n2v[a], o.n2v[b]))], kind)
                   for a, b, kind in self.x.D.ports_from_node_port(st["node_port"])]
        board = {"hex_type": st["tile_res"].tolist(), "token": st["tile_num"].tolist(),
                 "ports": [t for t, _ in harbors], "port_type": [k for _, k in harbors]}
        state = {
            "vertex": [None if owner[n] < 0 else (int(owner[n]), bool(level[n] == 2)) for n in o.v2n],
            "roads": [[e for e in range(72) if st["edge_owner"][o.e2e[e]] == p] for p in (0, 1)],
            "road_len": [int(st[f"p{p}_road_len"]) for p in (0, 1)],
            "hands": [st[f"p{p}_res"].tolist() for p in (0, 1)],
            "dev_held": [(st[f"p{p}_dev"] + st[f"p{p}_dev_new"]).tolist() for p in (0, 1)],
            "dev_bought_this_turn": st[f"p{cur}_dev_new"].tolist(),
            "dev_played_by": [st[f"p{p}_played"].tolist() for p in (0, 1)],
            "vp_at_turn_end": self.ended_with,
            "longest_road_holder": None if st["lr_holder"] < 0 else int(st["lr_holder"]),
            "largest_army_holder": None if st["la_holder"] < 0 else int(st["la_holder"]),
            "current_player": cur, "turn": int(st["turn"]), "actions": int(st["nactions"]),
            "phase": P.SETUP if setup else {
                P_PRE_ROLL: P.ROLL, P_MAIN: P.MAIN, P_DISCARD: P.DISCARD,
                P_ROBBER: P.MOVE_ROBBER, P_FREE_ROAD: P.ROAD_BUILDING}[ph],
            "setup_step": 2 * int(st["setup_step"]) + (ph == P_SETUP_ROAD) if setup else 8,
            "dice": int(st["last_roll"]) if rolled else 0, "robber": int(st["robber"]),
            "played_dev_this_turn": int(st["dev_played"]), "pending_discard": owed,
            "free_roads": min(int(st["free_roads"]), int(st[f"p{cur}_roads_left"]))
            if ph == P_FREE_ROAD else 0,
            "traded_for": sum(int(x) << r for r, x in enumerate(st[f"p{cur}_traded_for"])),
        }
        g = ce.Game.from_position(board, state, self.dice(st))
        shown = [_int(self.ad.view["players"][tr.dseat(p)].get("vp"), -1) for p in (0, 1)]
        if any(shown[p] not in (g.public_vp[p], g.vp[p] if p == me else g.public_vp[p], -1)
               for p in (0, 1)):
            tr.note("players[].vp differs from the points we count")
        return g

    def dice(self, st: dict) -> dict:
        tr = self.tracker
        rolled = [p for p in (0, 1) if st["dice_rolled"][p]]
        if not tr.dice_reliable or tr.impossible_rolls:
            # The history is incomplete or not balanced dice: a fresh deck rolls as 2d6 next.
            return {"left": FULL_DECK, "recent": [], "sevens": [0, 0], "streak_seat": None,
                    "streak": 0, "rolled": rolled}
        streak = int(st["dice_streak_player"])
        return {"left": st["dice_pairs_left"].tolist(),
                "recent": st["dice_recent"][:st["dice_nrecent"]].tolist(),
                "sevens": st["dice_sevens"].tolist(), "streak_seat": None if streak < 0 else streak,
                "streak": int(st["dice_streak_count"]) if streak >= 0 else 0, "rolled": rolled}

    def decide(self, refused: list[dict]) -> tuple[dict, dict]:
        """(the action to send, what to record about it). refused: actions the site turned down here."""
        t0, info = time.perf_counter(), {}
        try:
            action = self._decide(refused, info)
        except Exception as e:
            info.update(fallback=f"{type(e).__name__}: {e}", trace=traceback.format_exc())
            action = self._fallback(refused)
        info["seconds"] = round(time.perf_counter() - t0, 3)
        return action, info

    def _decide(self, refused: list[dict], info: dict) -> dict:
        ce, o, view, codec = self.x.ce, self.x.ours, self.ad.view, self.ad.codec
        g = self.position()
        if g.decider != self.tracker.human:
            raise RuntimeError("the rebuilt game does not wait for us")
        info["turn"] = g.turn
        if not self.tracker.vinco.is_exact:
            info["guessed_hand"] = True
        rng = H.mix(zlib.crc32(str(view.get("id")).encode()), int(view["revision"]))
        P = ce.Phase

        def choose(game, k: int):
            move = self.player.choose(game, H.mix(rng, k))
            if k == 0:
                info.update(self.evaluation(game))
            return move

        if g.phase == P.DISCARD:
            owed, hand = _int(view.get("discard_required")), g.hand(g.decider)
            if owed != g.state_dict()["pending_discard"][g.decider]:
                raise RuntimeError(f"the site wants {owed} cards discarded, we count otherwise")
            picks = [r for _, r in whole_move(ce, g, choose)]
            while len(picks) < owed:    # the action limit falls inside this discard: send it whole
                picks.append(max(range(5), key=lambda r: hand[r] - picks.count(r)))
            action = codec.discard_action([picks.count(r) for r in range(5)])
            return action if action not in refused else next(
                codec.discard_action(c) for c in itertools.product(*(range(n + 1) for n in hand))
                if sum(c) == owed and codec.discard_action(c) not in refused)

        offered = {}
        for a in view.get("actions") or []:
            action = {"kind": a.get("kind"), "args": [int(x) for x in a.get("args") or []]}
            try:
                offered[codec.decode(action)] = action
            except (ValueError, IndexError, TypeError):
                info.setdefault("unknown_offers", []).append(action)
        moves = o.composites(g)
        if differ := set(moves) ^ set(offered):
            info["legal_differs"] = [[self.x.E.action_name(a), "site" if a in offered else "ours"]
                                     for a in sorted(differ)]
        both = {a: s for a, s in moves.items() if a in offered}
        allowed = {a: s for a, s in both.items() if offered[a] not in refused} or both
        if not allowed:
            raise RuntimeError("the site offers none of the moves we count as legal")
        if len(allowed) == 1:
            return offered[next(iter(allowed))]
        pick = o.their_action(whole_move(ce, g, choose))
        if pick not in allowed:
            info["not_allowed"] = self.x.E.action_name(pick)
            visits = {tuple(m["move"]): m["visits"] for m in info.get("root", ())}
            pick = max(allowed, key=lambda a: visits.get(tuple(allowed[a][0]), -1))
        return offered[pick]

    def evaluation(self, g) -> dict:
        """What the search just thought: our P(win), its best moves, the move check."""
        gp = getattr(self.player, "player", None)
        if g.phase == self.x.ce.Phase.SETUP:
            gp = getattr(self.player, "setup", gp)
        if len(g.legal_actions()) < 2 or not hasattr(gp, "last_search") or not gp.stats()["searched"]:
            return {}
        s = gp.last_search()
        root = sorted(s["root"], key=lambda m: -m["visits"])
        out = {"value": round(root[0]["q"], 4), "net_value": round(s["root_value"], 4),
               "evaluations": s["evaluations"],
               "root": [{"move": list(m["action"]), "text": g.describe(*m["action"]),
                         "visits": m["visits"], "prior": round(m["prior"], 4), "q": round(m["q"], 4)}
                        for m in root[:8]]}
        if s["check"]:
            c = s["check"]
            out["check"] = {k: c[k] for k in ("overridden", "gain", "std_error", "evaluations")}
            out["check"]["challenger"] = g.describe(*c["challenger"])
        return out

    def _fallback(self, refused: list[dict]) -> dict:
        """Any move rather than none: their greedy bot on their engine, else the plainest offer."""
        try:
            action = self.ad.decide(exclude=refused, record=False)
            if action is not None:
                return action
        except Exception as e:
            self.log(f"their bot failed too: {type(e).__name__}: {e}")
        view = self.ad.view
        if view.get("phase") == "discard":
            left, out = list(view["hand"]), [0] * 5
            for _ in range(_int(view.get("discard_required"))):
                r = left.index(max(left))
                left[r] -= 1
                out[r] += 1
            return {"kind": "discard", "args": out}
        offers = [{"kind": a["kind"], "args": list(a.get("args") or [])} for a in view.get("actions") or []]
        offers = [a for a in offers if a not in refused] or offers
        if not offers:
            raise Stuck("it is our move, but the site offers none")
        return min(offers, key=lambda a: ("roll", "end_turn").index(a["kind"])
                   if a["kind"] in ("roll", "end_turn") else 2)


def _int(x, default: int = 0) -> int:
    return default if x is None else int(x)


# ---- records ----------------------------------------------------------------------------------

class Record:
    """One game's folder: matches.jsonl.gz (every response that brought news; catan/dcog.py's
    load_matches reads its lines), decisions.jsonl (our moves and evaluations) and, once the game
    has ended, result.json. Nothing in it identifies the session. account: whose game it is; None
    is a guest."""

    def __init__(self, root: Path, match_id: str, account: str | None = None):
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", str(match_id)):
            raise Stuck(f"unexpected match id {match_id!r}")
        self.dir = Path(root) / "games" / match_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._seen = None
        info = self.dir / "game.json"
        self.new = not info.exists()
        if self.new:
            info.write_text(json.dumps({"id": match_id, "started": time.time(), "account": account}))
        saved = json.loads(info.read_text())
        self.started = saved["started"]
        if saved.get("account") != account:
            raise Stuck(f"game {match_id} was begun by {saved.get('account') or 'a guest'}, "
                        f"not by {account or 'a guest'}")

    def save_match(self, match: dict):
        view = match.get("view") or {}
        seen = (view.get("revision"), match.get("status"), bool(match.get("result")),
                view.get("decision_player"), view.get("thinking"))
        if seen != self._seen:
            self._seen = seen
            with open(self.dir / "matches.jsonl.gz", "ab") as f:    # one gzip member a line
                f.write(gzip.compress(json.dumps(match, separators=(",", ":")).encode() + b"\n"))

    def matches(self) -> list[dict]:
        """The saved responses; a line cut short by a crash ends the list."""
        out = []
        try:
            with gzip.open(self.dir / "matches.jsonl.gz", "rt") as f:
                for line in f:
                    out.append(json.loads(line))
        except (OSError, EOFError, ValueError, zlib.error):
            pass
        return out

    def save_decision(self, d: dict):
        with open(self.dir / "decisions.jsonl", "a") as f:
            f.write(json.dumps(d) + "\n")

    def decisions(self) -> list[dict]:
        path, out = self.dir / "decisions.jsonl", []
        for line in path.read_text().splitlines() if path.exists() else ():
            try:
                out.append(json.loads(line))
            except ValueError:      # cut short by a crash
                pass
        return out

    def finish(self, result: dict):
        tmp = self.dir / "result.tmp"
        tmp.write_text(json.dumps(result, indent=1))
        tmp.replace(self.dir / "result.json")


def games_started(root: Path) -> list[float]:
    return [json.loads(p.read_text())["started"] for p in Path(root).glob("games/*/game.json")]


UNKNOWN = "unknown-"    # + time: a game that was asked for, whose answer never arrived


def unfinished_games(root: Path) -> list[dict]:
    """Our games without a result: id, account, seconds since the site last told us something new."""
    out = []
    for p in Path(root).glob("games/*/game.json"):
        if not p.parent.name.startswith(UNKNOWN) and not (p.parent / "result.json").exists():
            d = json.loads(p.read_text())
            out.append({"id": d["id"], "account": d.get("account"),
                        "age": time.time() - max(f.stat().st_mtime for f in p.parent.iterdir())})
    return out


# ---- the loop ---------------------------------------------------------------------------------

class Stop:
    """Stop after the current game: a stop file, or the first Ctrl-C / SIGTERM. A second Ctrl-C
    ends the client at once; the site's game then waits to be resumed."""

    def __init__(self, path: Path | None = None):
        self.path, self.asked = path, False

    def __call__(self) -> bool:
        return self.asked or bool(self.path and self.path.exists())

    def install(self, log):
        def ask(signum, frame):
            if self.asked and signum == signal.SIGINT:
                raise KeyboardInterrupt
            self.asked = True
            log("stopping after this game (Ctrl-C again: leave now, with the game unfinished)")
        signal.signal(signal.SIGINT, ask)
        signal.signal(signal.SIGTERM, ask)


class Ladder:
    def __init__(self, client, engines: Engines, player, root: Path, *, stop=lambda: False, log=print,
                 permission: Permission | None = None, label: str = "", account: str | None = None):
        self.client, self.x, self.player, self.root = client, engines, player, Path(root)
        self.stop, self.log, self.permission, self.label = stop, log, permission, label
        self.account, self.asked = account, self.root / "starting.json"
        self.follower: Follower | None = None
        self.record: Record | None = None
        self.troubles: Counter = Counter()

    # ---- requests ----

    def patiently(self, what: str, ask):
        """ask(), again and again while the site cannot be reached: until 10 minutes after the game
        must have timed out, and at least 10 times (the laptop may have slept through that). Without
        a game, 10 times."""
        wait, tries = RETRY[0], 0
        while True:
            try:
                return ask()
            except self.x.D.TransportError as e:
                tries += 1
                self.troubles["outages"] += 1
                left = self.client.idle_remaining()
                if tries >= 10 and (left < -600 or self.record is None):
                    raise Stuck(f"no connection to {what}: {e}") from e
                self.log(f"cannot reach the site to {what} ({e}); trying again in {wait:.0f} s, "
                         f"{left:.0f} s before the idle timeout")
                self.client.sleep(wait)
                wait = min(2 * wait, RETRY[1])

    def reload(self, match_id: str) -> dict:
        try:
            return self.patiently("reload the game", lambda: self.client.get_game(match_id))
        except self.x.D.HttpError as e:
            if e.status not in (404, 410):
                raise self.refused("to show the game", e) from e
            self.check_signed_in()
            return {"id": match_id, "status": "gone", "view": None}

    def refused(self, what: str, e) -> Stuck:
        """The site's HttpError as the reason to stop; for an account, a session that is over."""
        text = f"the site refused {what}: {e}"
        if 300 <= e.status < 400:
            text += " (a redirect, which is never followed)"
        if self.account and (e.status in (401, 403) or 300 <= e.status < 400):
            text += f"; the session of account {self.account!r} may have expired, or the site refuses us"
            if e.status != 403:
                return SignedOut(text)
        return Stuck(text)

    def check_signed_in(self):
        """For an account: raises SignedOut unless the session still is that account's. An expired
        session may be told that its game does not exist."""
        if self.account:
            try:
                self.patiently("check the session", self.client.session)
            except self.x.D.HttpError as e:
                raise self.refused("to say who is signed in", e) from e

    def open_game(self) -> dict | None:
        """The running game of this session, else a new one; None if the permission allows no more."""
        active = self.client.session().get("activeMatchId")
        asked = json.loads(self.asked.read_text()) if self.asked.exists() else None
        if active:
            ours = (self.root / "games" / str(active) / "game.json").exists() or \
                asked is not None and asked["account"] == self.account
            if self.account and not ours:
                raise Stuck(f"account {self.account!r} has a running game that this client did not "
                            f"start ({active}); finish it yourself first")
            self.log(f"game {active} is already running: resuming it")
            return self.begun(self.client.get_game(active))
        idle = self.client.idle_timeout_s
        if asked is not None:
            if asked["account"] != self.account or time.time() - asked["time"] > idle:
                # It may have run and expired unseen: it counts as a game without a result.
                Record(self.root, f"{UNKNOWN}{int(asked['time'])}", asked["account"])
                self.log("an earlier request for a game was never answered: counted as a game started")
            self.asked.unlink()     # else the site would still name it: it never began
        for g in unfinished_games(self.root):
            if g["account"] != self.account and g["age"] < idle:
                raise Stuck(f"game {g['id']} of {g['account'] or 'a guest'} may still be running: finish "
                            f"it, or wait {idle - g['age']:.0f} s until it has timed out")
        if (why := self.quota()) is not None:
            self.log(why)
            return None
        self.asked.write_text(json.dumps({"time": time.time(), "account": self.account}))
        try:
            match = self.begun(self.client.create_game())
        except self.x.D.HttpError:
            self.asked.unlink()     # refused: no game
            raise
        if self.account and self.client.session().get("activeMatchId") != match["id"]:
            raise Stuck(f"the site does not show the new game {match['id']} as one of account "
                        f"{self.account!r}")
        return match

    def begun(self, match: dict) -> dict:
        """The game exists, so it counts, whatever happens next."""
        self.record = Record(self.root, match["id"], self.account)
        self.asked.unlink(missing_ok=True)
        return match

    def quota(self) -> str | None:
        p, started = self.permission, games_started(self.root)
        if p is None:
            return None
        if len(started) >= p.max_games:
            return f"the permission's {p.max_games} games are used up"
        today = datetime.now().date()
        if sum(datetime.fromtimestamp(t).date() == today for t in started) >= p.max_games_per_day:
            return f"the permission's {p.max_games_per_day} games a day are used up"
        return None

    # ---- a game ----

    def observe(self, match: dict):
        try:
            self.follower.observe(match)
        except Exception as e:
            self.troubles["rejoined"] += 1
            self.log(f"ERROR following the game ({type(e).__name__}: {e}); joining it afresh")
            self.follower = Follower(self.x, self.player, self.log)
            try:
                self.follower.observe(match)
            except Exception as again:
                raise Stuck(f"cannot read the site's game: {type(again).__name__}: {again}") from again

    def play_game(self) -> dict | None:
        """Plays the running or a new game to its end and returns its result."""
        try:
            match = self.patiently("open a game", self.open_game)
        except self.x.D.HttpError as e:
            raise self.refused("a game", e) from e
        if match is None:
            return None
        self.troubles = Counter()
        record = self.record
        self.follower = Follower(self.x, self.player, self.log)
        if saved := record.matches():
            self.log(f"replaying {len(saved)} saved responses")
            for m in saved:
                self.observe(m)
        for d in record.decisions():
            self.follower.tracker.submitted[d["revision"] + 1] = d["action"]
        self.log(f"playing {match['id']}")
        poll, refused, conflicts, over = POLL[0], {}, Counter(), 0
        while True:
            if match.get("view"):
                self.observe(match)
                record.save_match(match)
            view = self.follower.ad.view
            if view and not self.troubles["rules"] and (
                    differ := {k: v for k, v in self.x.D.DEFAULT_RULES.items()
                               if self.follower.tracker.rules.get(k) != v}):
                self.troubles["rules"] = 1
                self.log(f"ERROR: the site plays by other rules than our engine: ours {differ}, "
                         f"the site's {self.follower.tracker.rules}")
            if self.x.D.is_terminal(match) or match.get("status") == "gone":
                return self.finish(match)
            if view and (view.get("winner") is not None or view.get("truncated")):
                over += 1       # over on the board: give the site a moment to publish the result
                if over > 3:
                    return self.finish(match)
            if not self.follower.ad.is_my_decision():
                if self.client.idle_remaining() < -600:
                    raise Stuck("the site has not moved the game for longer than its idle timeout")
                self.client.sleep(poll)
                poll = min(1.5 * poll, POLL[1])
                match = self.reload(match["id"])
                continue
            poll, revision = POLL[0], int(view["revision"])
            action, info = self.follower.decide(refused.get(revision, []))
            if "fallback" in info:
                self.troubles["fallbacks"] += 1
                self.log(f"ERROR: our player failed at revision {revision}; their bot plays "
                         f"{action}\n{info['trace']}")
            if "legal_differs" in info:
                self.troubles["legal_differs"] += 1
                self.log(f"legal moves differ from the site's: {info['legal_differs']}")
            record.save_decision({"revision": revision, "action": action, **info})
            self.follower.tracker.submitted[revision + 1] = action
            if (left := self.client.idle_remaining()) < 300:
                self.log(f"warning: {left:.0f} s before the idle timeout")
            try:
                match = self.client.act(match["id"], revision, action)
            except self.x.D.TransportError as e:
                self.log(f"no answer to our move ({e}); reloading the game")
                match = self.reload(match["id"])
            except self.x.D.HttpError as e:
                self.log(f"{action} at revision {revision}: {e}; reloading the game")
                self.follower.tracker.submitted.pop(revision + 1, None)
                if e.status == 409:
                    conflicts[revision] += 1
                    self.troubles["conflicts"] += 1
                    self.client.sleep(2.0 * conflicts[revision])
                elif e.status in (400, 422):
                    refused.setdefault(revision, []).append(action)
                    self.troubles["refused"] += 1
                elif e.status in (404, 410):
                    self.check_signed_in()
                    conflicts[revision] += 1    # the game is shown but takes no moves: not for ever
                else:
                    raise self.refused("our request", e) from e
                if max(conflicts[revision], len(refused.get(revision, ()))) > MAX_REFUSED:
                    raise Stuck(f"the site turned down {MAX_REFUSED + 1} moves at revision "
                                f"{revision}") from e
                match = self.reload(match["id"])

    def finish(self, match: dict) -> dict:
        res, f, made = match.get("result") or {}, self.follower, self.record.decisions()
        view, tr = f.ad.view or {}, f.tracker
        won = res.get("won")
        if won is None and (view.get("winner") is not None or view.get("truncated")):
            won = view.get("winner") == view.get("human")
        searched = [d["seconds"] for d in made if "value" in d]
        out = {
            "id": match["id"], "player": self.label, "account": self.account, "won": won,
            "status": match.get("status"), "reason": res.get("reason"), **ranking(match), "our_score": res.get("humanScore"),
            "their_score": res.get("aiScore"), "seat": tr.human, "revisions": tr.rev, "turns": tr.turn,
            "decisions": len(made), "searched": len(searched),
            "seconds_per_search": round(sum(searched) / max(1, len(searched)), 3),
            "longest_search": max(searched, default=0),
            "guessed_hands": sum("guessed_hand" in d for d in made), "troubles": {k: n for k, n in self.troubles.items() if n},
            "tracker": tr.summary() if tr.bmap is not None else None, "started": self.record.started,
            "ended": time.time(),
        }
        self.record.finish(out)
        said = {True: "WON", False: "LOST", None: "ENDED WITHOUT A RESULT"}[won]
        self.log(f"game {match['id']}: {said} {out['our_score']}-{out['their_score']} "
                 f"({out['reason'] or out['status']}), {out['turns']} turns, "
                 f"{out['seconds_per_search']} s a search, troubles: {out['troubles'] or 'none'}")
        if match.get("status") != "completed":
            self.log(f"NOTE: the site ended this game as {match.get('status')!r}, not by its rules")
        if self.account:
            change = out["rating_change"]
            self.log(f"account {self.account!r}: ranked: {out['ranked']}, rating change: "
                     f"{'not given' if change is None else f'{change:+g}'}")
        return out

    def not_ranked(self, result: dict) -> str | None:
        """Why this result is not what an account's ranked game should look like."""
        if not self.account:
            return None
        if result["credited_to"] not in (None, self.account):
            return "the site credits this game to another name than the account's"
        if result["ranked"] is not True:
            return "the site does not mark this game as ranked" + (
                "" if result["ranked"] is False else " (its result says nothing about it)")
        return None

    def sign_in_check(self) -> int:
        """Asks the site who we are, and starts nothing."""
        try:
            self.check_signed_in()
        except Stuck as e:
            self.unfinished(str(e))
            return 1
        self.log(f"signed in as {self.account!r}; no game started")
        return 0

    def run(self, games: int) -> int:
        """Up to `games` games; the exit code: 0, or 1 if something needs a look."""
        if self.account and games == 0:
            return self.sign_in_check()
        for i in range(games):
            if self.stop():
                self.log("stopped")
                return 0
            self.record = None
            try:
                result = self.play_game()
            except KeyboardInterrupt:
                self.unfinished("interrupted")
                return 1
            except Exception as e:
                self.unfinished(f"{type(e).__name__}: {e}")
                if not isinstance(e, Stuck):
                    self.log(traceback.format_exc())
                return 1
            if result is None:
                return 0
            if bad := {k for k in ("fallbacks", "rejoined", "legal_differs", "rules") if self.troubles[k]}:
                self.log(f"not starting another game: {', '.join(sorted(bad))} in this one. "
                         f"See {self.record.dir}")
                return 1
            if why := self.not_ranked(result):
                self.log(f"not starting another game: {why}. See {self.record.dir / 'result.json'}")
                return 1
        return 0

    def unfinished(self, why: str):
        self.log("=" * 78)
        self.log(f"THE CLIENT STOPPED: {why}")
        if self.record:
            self.log(f"Game {self.record.dir.name} was NOT resigned and may still be running: about "
                     f"{max(0, self.client.idle_remaining()):.0f} s are left before it times out.")
            self.log("To go on with it, run the same command again. "
                     f"Its record: {self.record.dir}")
        elif self.account:
            for g in unfinished_games(self.root):
                if (left := self.client.idle_timeout_s - g["age"]) > 0:
                    self.log(f"Game {g['id']} of {g['account'] or 'a guest'} may still be running: about "
                             f"{left:.0f} s are left before it times out.")
        if self.account and isinstance(sys.exception(), SignedOut):
            self.log("Sign in again in your browser, renew the session file, and run the same command. "
                     "No other game was started, and none will be as a guest.")
        self.log("=" * 78)


# ---- summary ----------------------------------------------------------------------------------

def account_lines(account: str, started: int, rows: list[dict]) -> list[str]:
    """An account's record: every game begun counts, one without a result as not won."""
    wins, lost = sum(r["won"] is True for r in rows), sum(r["won"] is False for r in rows)
    lo, hi = H.wilson(wins, started)
    changes = [r["rating_change"] for r in rows if r.get("rating_change") is not None]
    marked = [r.get("ranked") for r in rows]
    return [f"account {account}: {started} games started, {wins} won, {lost} lost, "
            f"{started - wins - lost} without a result",
            f"  won {100 * wins / started:.1f}% of all started, Wilson 95% [{100 * lo:.1f}, {100 * hi:.1f}]",
            f"  marked ranked by the site: {marked.count(True)}, not ranked: {marked.count(False)}, "
            f"not said: {started - marked.count(True) - marked.count(False)}",
            f"  rating change {sum(changes):+g} over {len(changes)} games"
            + (f"; not given for {started - len(changes)}" if len(changes) < started else "")]


def summarize(root: Path) -> str:
    done = [json.loads(p.read_text()) for p in sorted(Path(root).glob("games/*/result.json"))]
    begun = [json.loads(p.read_text()).get("account") for p in Path(root).glob("games/*/game.json")]
    open_ = len(games_started(root)) - len(done)
    lines = []
    for account in sorted({a for a in begun if a}):
        lines += account_lines(account, begun.count(account),
                               [r for r in done if r.get("account") == account])
    for account, label in sorted({(r.get("account") or "", r["player"]) for r in done}):
        rows = [r for r in done if (r.get("account") or "", r["player"]) == (account, label)]
        judged = [r for r in rows if r["won"] is not None]
        wins, n = sum(r["won"] for r in judged), len(judged)
        lo, hi = H.wilson(wins, n)
        lines.append(label + (f"  [account {account}]" if account else ""))
        if n:
            lines.append(f"  {n} games, {wins} won: {100 * wins / n:.1f}%, Wilson 95% "
                         f"[{100 * lo:.1f}, {100 * hi:.1f}]")
        if len(rows) > n:
            lo, hi = H.wilson(wins, len(rows))
            lines.append(f"  {len(rows) - n} more ended without a result; counted as lost: "
                         f"{100 * wins / len(rows):.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]")
        for seat in (0, 1):
            of = [r["won"] for r in judged if r["seat"] == seat]
            if of:
                lines.append(f"  {'first' if seat == 0 else 'second'} to place: {sum(of)}/{len(of)}")
        lines.append("  ended by: " + ", ".join(f"{k} {c}" for k, c in Counter(
            r["reason"] or r["status"] for r in rows).most_common()))
        searched = sum(r["searched"] for r in rows)
        lines.append(f"  {sum(r['seconds_per_search'] * r['searched'] for r in rows) / max(1, searched):.2f}"
                     f" s a search, longest {max(r['longest_search'] for r in rows):.1f} s; guessed "
                     f"hands {sum(r['guessed_hands'] for r in rows)}; troubles "
                     f"{dict(sum((Counter(r['troubles']) for r in rows), Counter())) or 'none'}")
    if open_:
        lines.append(f"{open_} started without a result yet")
    return "\n".join(lines) or f"no games in {root}"


# ---- commands ---------------------------------------------------------------------------------

def logger(root: Path):
    def log(message: str):
        root.mkdir(parents=True, exist_ok=True)
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
        print(line, flush=True)
        with open(root / "ladder.log", "a") as f:
            f.write(line + "\n")
    return log


def load_player(spec: str, engines: Engines):
    if not spec.startswith("ours:"):
        raise ValueError("the player must be one of ours (ours:...)")
    return H.make_player(spec, engines.ce)


def play_main(args) -> int:
    root = Path(args.dir) / "live"
    log = logger(root)
    try:        # before the engines, the player or anything else
        if args.session and args.account is None:
            raise Refused("--session needs --account")
        transport, permission = live_transport(args.live, Path(args.permission), root / "cookies.txt",
                                               args.account, args.session and Path(args.session), log)
    except Refused as e:
        print(f"Refusing to go online: {e}.\nLive play needs both --live and {args.permission}, "
              "written after the site has said yes (README.md, 'Playing on catan.dcog.com: ladder.py').",
              file=sys.stderr)
        return 2
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print("another client is already playing", file=sys.stderr)
            return 2
        engines = Engines()
        stop = Stop(Path(args.dir) / "STOP")
        stop.install(log)
        log(f"permission from {permission.approved_by} on {permission.approved_on}; {user_agent(args.contact)}")
        if args.account:
            log(f"playing for account {args.account!r}. REMINDER: the account's name or profile on the site "
                "should say that a bot plays on it")
        client = make_client(transport, account=args.account, contact=args.contact, log=log,
                             min_interval=permission.min_seconds_between_requests)
        return Ladder(client, engines, load_player(args.player, engines), root, stop=stop, log=log,
                      permission=permission, label=args.player, account=args.account).run(args.games)


def rehearse_main(args) -> int:
    import ladder_sim as S
    root = Path(args.dir) / "rehearsal"
    log, engines, code = logger(root), Engines(), 0
    player, opponent = (load_player(s, engines) for s in (args.player, args.opponent))
    stop = Stop(Path(args.dir) / "STOP")
    stop.install(log)
    for seed in range(args.first_board, args.first_board + args.games):
        clock = S.FakeClock()
        site = S.FakeSite(engines.ce, engines.ours, engines.D.engine_topology(), [seed],
                          human=seed % 2, flip=seed // 2 % 2, rot=seed % 6, reflect=seed % 4 > 1,
                          opponent=lambda g, k: opponent.choose(g, H.mix(site.seed, g.ply, k)),
                          clock=clock)
        faults = S.Faults(site, clock, engines.D.TransportError, rate=args.faults, seed=seed)
        client = make_client(faults, clock=clock, sleep=clock.sleep, log=lambda m: None)
        code |= Ladder(client, engines, player, root, stop=stop, log=log, label=args.player).run(1)
        if stop():
            break
    print(summarize(root))
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play", help="play on the site (needs --live and the permission file)")
    p.add_argument("--live", action="store_true", help="really go online")
    p.add_argument("--permission", default=str(RUNS / "permission.json"))
    p.add_argument("--contact", help="put this address in the User-Agent (default: none)")
    p.add_argument("--account", metavar="NAME", help="play ranked games for this account of yours, by its "
                   "username; --games 0 only checks the sign-in (default: play as a guest)")
    p.add_argument("--session", metavar="FILE", help="the private file with the account's session, never "
                   f"the session itself (default: {SESSION_FILE})")
    r = sub.add_parser("rehearse", help="play against a stand-in site in this process")
    r.add_argument("--opponent", default="ours:greedy")
    r.add_argument("--first-board", type=int, default=1)
    r.add_argument("--faults", type=float, default=0.0, help="share of requests that go wrong")
    for q in (p, r):
        q.add_argument("--games", type=int, default=1)
        q.add_argument("--player", default=PLAYER, help="as tools/h2h.py; threads=N for the move check")
    s = sub.add_parser("summary", help="games, wins and a Wilson interval")
    s.add_argument("--rehearsal", action="store_true")
    for q in (p, r, s):
        q.add_argument("--dir", default=str(RUNS))
    args = ap.parse_args(argv)
    if args.cmd == "summary":
        print(summarize(Path(args.dir) / ("rehearsal" if args.rehearsal else "live")))
        return 0
    return play_main(args) if args.cmd == "play" else rehearse_main(args)


if __name__ == "__main__":
    sys.exit(main())
