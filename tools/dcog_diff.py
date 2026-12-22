#!/usr/bin/env python3
"""Differential test: our dcog1v1 rules variant against the jvstokes/catan engine.

The reference is the C++ engine of https://github.com/jvstokes/catan (engine/catan.cpp, MIT),
built as a shared library and driven through its ctypes C API (game_new, game_get_state,
game_set_state, game_legal, game_apply, game_chance_outcomes, game_apply_outcome, ...). Its
code is not part of this repository: point this script at a built library (--lib, or
CATAN_DCOG_LIB) or at its source file (--src, or CATAN_DCOG_SRC; compiled once into
--build-dir). Without either, it reports SKIPPED and exits 0.

Both engines start from the same position: the board of our random_board(seed, DCOG_1V1)
(hexes, tokens, harbors, robber) is written into the reference's state. Then, game by game:

- At every decision we compare the legal moves. Our multi-step moves (bank trade = give then
  receive, Year of Plenty = two picks, Monopoly = card then resource, robber then steal) are
  expanded into the reference's single actions; our discards (one card at a time, in
  non-decreasing resource order) must be the reference's discards restricted to that order.
- A move is drawn from our legal moves (seeded, biased toward building so games progress) and
  applied to both. Chance (dice, dev card draws, steals) is resolved by drawing from OUR
  distribution and forcing the same outcome in the reference; before that the two
  distributions are compared (dice probabilities to 1e-9: this checks balanced dice exactly).
- After every move the full states are compared: phase, current player and decider, hands,
  bank, dev cards (held, bought this turn, knights played, deck size), buildings, roads,
  robber, public and total VP, road lengths, longest road and largest army, pieces left,
  pending discards, free roads, the dev-played flag, traded_for, the balanced dice state
  (cards left per total, recent rolls, 7s per seat, streak, who has rolled), both seats'
  next-roll distributions, action count, truncation, winner and turn.

Usage:
  PYTHONPATH=build/python/bind python tools/dcog_diff.py --src <catan>/engine/catan.cpp \\
      [--games 2000] [--first-seed 1] [--workers N] [--verbose]

Exit status 0 when every compared step agrees (or when skipped), 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

# ---- the reference engine -------------------------------------------------------------------

# Their action layout (engine/catan.cpp).
A_SETTLE, A_CITY, A_ROAD, A_ROBBER, A_BUYDEV, A_TRADE = 0, 54, 108, 180, 199, 200
A_KNIGHT, A_ROADB, A_YOP, A_MONO, A_ROLL, A_END, A_DISCARD = 220, 221, 222, 237, 242, 243, 244
NUM_ACTIONS = 249
P_SETUP_SETTLE, P_SETUP_ROAD, P_PRE_ROLL, P_MAIN, P_DISCARD, P_ROBBER, P_FREE_ROAD, P_OVER = range(8)
# Config: vp_to_win, discard_limit, friendly_robber, friendly_min_vp, dice_mode (1 balanced),
# max_actions, port_offset_random, auto_forced. auto_forced only affects their own drivers.
DCOG_CONFIG = (15, 9, 1, 3, 1, 3000, 1, 0)
YOP_PAIRS = [(a, b) for a in range(5) for b in range(a, 5)]


def trade_index(give: int, get: int) -> int:
    return give * 4 + (get if get < give else get - 1)


def build_reference(src: Path, build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    lib = build_dir / "libcatan_dcog_ref.so"
    if lib.exists() and lib.stat().st_mtime >= src.stat().st_mtime:
        return lib
    cxx = os.environ.get("CXX", "c++")
    cmd = [cxx, "-O2", "-std=c++17", "-shared", "-fPIC", "-fvisibility=hidden", "-o", str(lib),
           str(src), "-lpthread"]
    subprocess.run(cmd, check=True)
    return lib


class Reference:
    """One reference game through the C API."""

    def __init__(self, lib_path: str):
        L = ctypes.CDLL(lib_path)
        vp, i32p, u8p, f64p = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
                               ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double))
        sig = {
            "game_new": (vp, [ctypes.c_uint64, i32p]),
            "game_free": (None, [vp]),
            "game_get_state": (None, [vp, i32p]),
            "game_set_state": (None, [vp, i32p]),
            "game_legal": (ctypes.c_int, [vp, u8p]),
            "game_apply": (None, [vp, ctypes.c_int]),
            "game_apply_outcome": (ctypes.c_int, [vp, ctypes.c_int, ctypes.c_int]),
            "game_chance_outcomes": (ctypes.c_int, [vp, ctypes.c_int, i32p, f64p]),
            "game_next_roll_dist": (None, [vp, ctypes.c_int, f64p]),
            "game_public_vp": (ctypes.c_int, [vp, ctypes.c_int]),
            "game_total_vp": (ctypes.c_int, [vp, ctypes.c_int]),
            "game_winner": (ctypes.c_int, [vp]),
            "game_phase": (ctypes.c_int, [vp]),
            "game_decision": (ctypes.c_int, [vp]),
            "catan_state_size": (ctypes.c_int, []),
            "catan_state_layout": (ctypes.c_char_p, []),
            "catan_topology": (None, [i32p, i32p, f64p, f64p, i32p]),
        }
        for name, (res, args) in sig.items():
            fn = getattr(L, name)
            fn.restype, fn.argtypes = res, args
        self.L = L
        self.size = L.catan_state_size()
        self.layout: dict[str, slice] = {}
        off = 0
        for item in L.catan_state_layout().decode().split(","):
            name, n = item.split(":")
            self.layout[name] = slice(off, off + int(n))
            off += int(n)
        assert off == self.size, "state layout does not cover the state"
        self.cfg = (ctypes.c_int32 * 8)(*DCOG_CONFIG)
        self.g = None
        self.buf = np.zeros(self.size, dtype=np.int32)
        self.mask = np.zeros(NUM_ACTIONS, dtype=np.uint8)
        self.codes = np.zeros(11, dtype=np.int32)
        self.probs = np.zeros(11, dtype=np.float64)
        self.dist = np.zeros(11, dtype=np.float64)

    @staticmethod
    def _p(a: np.ndarray, t):
        return a.ctypes.data_as(ctypes.POINTER(t))

    def topology(self):
        tn = np.zeros(19 * 6, np.int32)
        en = np.zeros(72 * 2, np.int32)
        nxy = np.zeros(54 * 2, np.float64)
        txy = np.zeros(19 * 2, np.float64)
        coast = np.zeros(30, np.int32)
        i32, f64 = ctypes.c_int32, ctypes.c_double
        self.L.catan_topology(self._p(tn, i32), self._p(en, i32), self._p(nxy, f64),
                              self._p(txy, f64), self._p(coast, i32))
        return tn.reshape(19, 6), en.reshape(72, 2), nxy.reshape(54, 2), txy.reshape(19, 2), coast

    def new(self, seed: int):
        if self.g:
            self.L.game_free(self.g)
        self.g = self.L.game_new(seed, self.cfg)

    def state(self) -> dict[str, np.ndarray]:
        self.L.game_get_state(self.g, self._p(self.buf, ctypes.c_int32))
        return {k: self.buf[s].copy() for k, s in self.layout.items()}

    def set_fields(self, fields: dict[str, list[int]]):
        self.L.game_get_state(self.g, self._p(self.buf, ctypes.c_int32))
        for k, v in fields.items():
            self.buf[self.layout[k]] = v
        self.L.game_set_state(self.g, self._p(self.buf, ctypes.c_int32))

    def legal(self) -> set[int]:
        self.L.game_legal(self.g, self._p(self.mask, ctypes.c_uint8))
        return set(np.flatnonzero(self.mask).tolist())

    def chance(self, a: int) -> dict[int, float]:
        n = self.L.game_chance_outcomes(self.g, a, self._p(self.codes, ctypes.c_int32),
                                        self._p(self.probs, ctypes.c_double))
        return {int(self.codes[k]): float(self.probs[k]) for k in range(n)}

    def apply(self, a: int, outcome: int | None):
        if outcome is None:
            self.L.game_apply(self.g, a)
        elif self.L.game_apply_outcome(self.g, a, outcome) != 0:
            raise RuntimeError(f"reference refused outcome {outcome} of action {a}")

    def next_roll(self, roller: int) -> list[float]:
        self.L.game_next_roll_dist(self.g, roller, self._p(self.dist, ctypes.c_double))
        return self.dist.tolist()


# ---- our engine -----------------------------------------------------------------------------

class Ours:
    """Index maps between the engines, from the two topologies."""

    def __init__(self, ce, ref: Reference):
        self.ce = ce
        T = ce.topology()
        tn, en, nxy, txy, _ = ref.topology()
        # Hexes: both number axial coordinates row-major; check through the centres.
        for h, (q, r) in enumerate(T["hex_coord"]):
            x, y = math.sqrt(3) * (q + r / 2), 1.5 * r
            if abs(x - txy[h][0]) > 1e-9 or abs(y - txy[h][1]) > 1e-9:
                raise RuntimeError(f"hex {h} is not at the reference's tile {h}")
        # Vertices: corner k of hex h is the same corner in both (clockwise from the top);
        # checked by geometry and for consistency across the hexes sharing a vertex.
        v2n = [-1] * 54
        for h in range(19):
            q, r = T["hex_coord"][h]
            cx, cy = math.sqrt(3) * (q + r / 2), 1.5 * r
            for k, v in enumerate(T["hex_vertices"][h]):
                n = int(tn[h][k])
                a = math.radians(60 * k - 90)
                if abs(nxy[n][0] - (cx + math.cos(a))) > 1e-9 or \
                        abs(nxy[n][1] - (cy + math.sin(a))) > 1e-9:
                    raise RuntimeError("corner conventions differ")
                if v2n[v] not in (-1, n):
                    raise RuntimeError(f"vertex {v} maps to two nodes")
                v2n[v] = n
        assert sorted(v2n) == list(range(54))
        node_pair = {tuple(sorted(map(int, en[e]))): e for e in range(72)}
        e2e = [node_pair[tuple(sorted((v2n[a], v2n[b])))] for a, b in T["edge_vertices"]]
        assert sorted(e2e) == list(range(72))
        self.v2n, self.e2e = v2n, e2e
        self.n2v = [0] * 54
        for v, n in enumerate(v2n):
            self.n2v[n] = v
        self.ee2e = [0] * 72
        for e, x in enumerate(e2e):
            self.ee2e[x] = e
        A = ce.ActionType
        self.ROLL, self.ROAD, self.SETTLE, self.CITY = int(A.ROLL), int(A.BUILD_ROAD), \
            int(A.BUILD_SETTLEMENT), int(A.BUILD_CITY)
        self.BUY, self.PLAY, self.TRADE, self.ROBBER = int(A.BUY_DEV), int(A.PLAY_DEV), \
            int(A.BANK_EXCHANGE), int(A.MOVE_ROBBER)
        self.STEAL, self.DISCARD, self.END = int(A.STEAL), int(A.DISCARD), int(A.END_TURN)

    def composites(self, g) -> dict[int, list[tuple[int, int]]]:
        """Our legal moves at a top-level decision as reference action -> our steps."""
        ce, P = self.ce, self.ce.Phase
        out: dict[int, list[tuple[int, int]]] = {}
        phase = g.phase
        for t, a in g.legal_actions():
            if t == self.SETTLE:
                out[A_SETTLE + self.v2n[a]] = [(t, a)]
            elif t == self.CITY:
                out[A_CITY + self.v2n[a]] = [(t, a)]
            elif t == self.ROAD:
                out[A_ROAD + self.e2e[a]] = [(t, a)]
            elif t == self.ROLL:
                out[A_ROLL] = [(t, a)]
            elif t == self.END:
                out[A_END] = [(t, a)]
            elif t == self.BUY:
                out[A_BUYDEV] = [(t, a)]
            elif t == self.ROBBER:
                out[A_ROBBER + a] = [(t, a)]
            elif t == self.DISCARD:
                out[A_DISCARD + a] = [(t, a)]
            elif t == self.TRADE:
                c = g.copy()
                c.step(t, a)
                assert c.phase == P.EXCHANGE_RECV
                for t2, s in c.legal_actions():
                    out[A_TRADE + trade_index(a, s)] = [(t, a), (t2, s)]
            elif t == self.PLAY:
                if a == 0:
                    out[A_KNIGHT] = [(t, a)]
                elif a == 2:
                    out[A_ROADB] = [(t, a)]
                elif a == 4:
                    c = g.copy()
                    c.step(t, a)
                    for t2, r in c.legal_actions():
                        out[A_MONO + r] = [(t, a), (t2, r)]
                elif a == 3:
                    c = g.copy()
                    c.step(t, a)
                    for t2, r1 in c.legal_actions():
                        c2 = c.copy()
                        c2.step(t2, r1)
                        if c2.phase != P.YOP_PICK:
                            out.setdefault(A_YOP + YOP_PAIRS.index((r1, r1)), [(t, a), (t2, r1)])
                            continue
                        for t3, r2 in c2.legal_actions():
                            pair = (min(r1, r2), max(r1, r2))
                            out.setdefault(A_YOP + YOP_PAIRS.index(pair),
                                           [(t, a), (t2, r1), (t3, r2)])
                else:
                    raise RuntimeError(f"unexpected dev card {a}")
            else:
                raise RuntimeError(f"unexpected top-level action {t} in phase {phase}")
        return out


def harbor_frames_agree(ce, ref: Reference, ours: Ours) -> bool:
    """Board generation, not play: the reference rotates its 9 harbors along the 30-edge coast
    with gaps 3,3,4,3,3,4,3,3,4 from a uniform offset (gen_board); our dcog boards rotate the
    printed frame (positions topology().port_slot_coast) by a uniform offset. Same set of
    possible harbor positions, each equally likely, iff the two sets of frames agree."""
    _, _, _, _, coast = ref.topology()
    T = ce.topology()
    mine_ring = [c[0] for c in T["coast"]]
    their_ring = [ours.ee2e[int(e)] for e in coast]
    gaps = [3, 3, 4, 3, 3, 4, 3, 3, 4]
    their_pos = [sum(gaps[:i]) for i in range(9)]

    def frames(ring, positions):
        return {frozenset(ring[(p + off) % 30] for p in positions) for off in range(30)}

    return frames(their_ring, their_pos) == frames(mine_ring, T["port_slot_coast"])


# ---- comparison -----------------------------------------------------------------------------

PHASE_MAP = None  # filled per process: their phase -> our Phase


def their_view(ref: Reference, s: dict[str, np.ndarray], ours: Ours) -> dict:
    v = {}
    ph = int(s["phase"][0])
    v["phase"] = ph
    v["cur"] = int(s["cur"][0])
    v["decider"] = int(s["decision"][0]) if ph != P_OVER else None
    v["hands"] = [s[f"p{p}_res"].tolist() for p in range(2)]
    v["bank"] = s["bank"].tolist()
    v["dev_held"] = [(s[f"p{p}_dev"] + s[f"p{p}_dev_new"]).tolist() for p in range(2)]
    v["dev_new"] = [s[f"p{p}_dev_new"].tolist() for p in range(2)]
    v["knights"] = [int(s[f"p{p}_played"][0]) for p in range(2)]
    v["deck"] = int(s["deck_n"][0])
    owner, level = s["node_owner"], s["node_level"]
    v["vertex"] = [None if owner[ours.v2n[x]] < 0 else (int(owner[ours.v2n[x]]),
                                                         int(level[ours.v2n[x]]) == 2)
                   for x in range(54)]
    eo = s["edge_owner"]
    v["roads"] = [sorted(e for e in range(72) if eo[ours.e2e[e]] == p) for p in range(2)]
    v["robber"] = int(s["robber"][0])
    v["public_vp"] = [ref.L.game_public_vp(ref.g, p) for p in range(2)]
    v["total_vp"] = [ref.L.game_total_vp(ref.g, p) for p in range(2)]
    v["road_len"] = [int(s[f"p{p}_road_len"][0]) for p in range(2)]
    v["lr"] = None if s["lr_holder"][0] < 0 else int(s["lr_holder"][0])
    v["la"] = None if s["la_holder"][0] < 0 else int(s["la_holder"][0])
    v["pieces"] = [[int(s[f"p{p}_roads_left"][0]), int(s[f"p{p}_settlements_left"][0]),
                    int(s[f"p{p}_cities_left"][0])] for p in range(2)]
    v["discard_left"] = s["discard_left"].tolist() if ph == P_DISCARD else [0, 0]
    # Theirs keeps 2 and stops when the pieces run out; ours starts at min(2, roads left).
    cur_roads = int(s[f"p{int(s['cur'][0])}_roads_left"][0])
    v["free_roads"] = min(int(s["free_roads"][0]), cur_roads) if ph == P_FREE_ROAD else 0
    v["dev_played"] = int(s["dev_played"][0])
    v["traded_for"] = [sum(int(s[f"p{p}_traded_for"][r]) << r for r in range(5)) for p in range(2)]
    v["winner"] = None if s["winner"][0] < 0 else int(s["winner"][0])
    v["truncated"] = int(s["truncated"][0])
    v["actions"] = int(s["nactions"][0])
    v["turn"] = int(s["turn"][0])
    v["dice_left"] = s["dice_pairs_left"].tolist()
    v["dice_cards"] = int(s["dice_cards_left"][0])
    v["dice_recent"] = s["dice_recent"][: int(s["dice_nrecent"][0])].tolist()
    v["dice_recent_count"] = s["dice_recent_count"].tolist()
    v["sevens"] = s["dice_sevens"].tolist()
    sp = int(s["dice_streak_player"][0])
    v["streak"] = (None if sp < 0 else sp, int(s["dice_streak_count"][0]) if sp >= 0 else 0)
    v["rolled"] = [p for p in range(2) if s["dice_rolled"][p]]
    return v


def our_view(g, ours: Ours) -> dict:
    ce = ours.ce
    P = ce.Phase
    d = g.state_dict()
    ds = g.dice_state()
    v = {}
    phase = d["phase"]
    if phase == P.SETUP:
        v["phase"] = P_SETUP_SETTLE if d["setup_step"] % 2 == 0 else P_SETUP_ROAD
    else:
        v["phase"] = {P.ROLL: P_PRE_ROLL, P.MAIN: P_MAIN, P.DISCARD: P_DISCARD,
                      P.MOVE_ROBBER: P_ROBBER, P.ROAD_BUILDING: P_FREE_ROAD,
                      P.TERMINAL: P_OVER}.get(phase, -1)
    v["cur"] = d["current_player"]
    v["decider"] = g.decider if phase != P.TERMINAL else None
    v["hands"] = d["hands"][:2]
    v["bank"] = d["bank"]
    v["dev_held"] = d["dev_held"][:2]
    cur = d["current_player"]
    v["dev_new"] = [d["dev_bought_this_turn"] if p == cur else [0] * 5 for p in range(2)]
    v["knights"] = d["knights_played"][:2]
    v["deck"] = d["dev_deck_remaining"]
    v["vertex"] = [None if x is None else (x[0], x[1]) for x in d["vertex"]]
    v["roads"] = [sorted(r) for r in d["roads"][:2]]
    v["robber"] = d["robber"]
    v["public_vp"] = d["public_vp"][:2]
    v["total_vp"] = g.vp[:2]
    v["road_len"] = d["road_len"][:2]
    v["lr"] = d["longest_road_holder"]
    v["la"] = d["largest_army_holder"]
    v["pieces"] = d["pieces_left"][:2]
    v["discard_left"] = d["pending_discard"][:2]
    v["free_roads"] = d["free_roads"]
    v["dev_played"] = d["played_dev_this_turn"]
    v["traded_for"] = [d["traded_for"] if p == cur else 0 for p in range(2)]
    v["winner"] = g.winner
    v["truncated"] = d["action_capped"]
    v["actions"] = d["actions"]
    v["turn"] = d["turn"]
    v["dice_left"] = ds["left"]
    v["dice_cards"] = sum(ds["left"])
    v["dice_recent"] = ds["recent"]
    v["dice_recent_count"] = [ds["recent"].count(i) for i in range(11)]
    v["sevens"] = ds["sevens"][:2]
    v["streak"] = (ds["streak_seat"], ds["streak"] if ds["streak_seat"] is not None else 0)
    v["rolled"] = ds["rolled"]
    return v


def compare_views(a: dict, b: dict) -> list[str]:
    return [k for k in a if a[k] != b[k]]


def normalized(weights) -> list[float]:
    t = float(sum(weights))
    return [w / t for w in weights]


# ---- one game -------------------------------------------------------------------------------

def play_one(seed: int, ce, ref: Reference, ours: Ours, max_steps: int, verbose: bool) -> dict:
    P = ce.Phase
    g = ce.Game(seed, variant="dcog1v1", auto_chance=False)
    ref.new(seed)
    board = g.board()
    node_port = [-1] * 54
    for v, t in enumerate(board["vertex_port"]):
        if t is not None:
            node_port[ours.v2n[v]] = t
    ref.set_fields({"tile_res": board["hex_type"], "tile_num": board["token"],
                    "node_port": node_port, "robber": [board["robber"]]})
    rng = random.Random(seed * 7919 + 17)
    bias, avoid = (0.0, 0.97) if seed % 3 == 0 else (0.6, 0.0)
    stats = Counter()
    mismatch = None

    def fail(what: str, a, b):
        nonlocal mismatch
        mismatch = {"seed": seed, "step": stats["steps"], "what": what, "ours": a, "theirs": b,
                    "phase": str(g.phase)}

    def check_state() -> bool:
        st = ref.state()
        tv, ov = their_view(ref, st, ours), our_view(g, ours)
        diff = compare_views(ov, tv)
        stats["state_checks"] += 1
        if diff:
            fail("state: " + ",".join(diff), {k: ov[k] for k in diff}, {k: tv[k] for k in diff})
            return False
        if ov["phase"] != P_OVER:
            for roller in (0, 1):
                mine = normalized(g.next_roll_weights(roller))
                theirs = ref.next_roll(roller)
                if max(abs(x - y) for x, y in zip(mine, theirs)) > 1e-9:
                    fail(f"next-roll distribution of seat {roller}", mine, theirs)
                    return False
            stats["roll_dists"] += 2
        return True

    if not check_state():
        return {"seed": seed, "stats": stats, "mismatch": mismatch}

    while not g.done and stats["steps"] < max_steps:
        assert g.kind == ce.DecisionKind.PLAYER, "a top-level decision must be a player's"
        comp = ours.composites(g)
        legal = ref.legal()
        stats["legal_checks"] += 1
        stats["legal_moves"] += len(legal)
        if g.phase == P.DISCARD:
            # Theirs: any held card. Ours: one card at a time in non-decreasing resource order
            # (the same multisets): a type at or above the floor, with enough cards of that
            # type or higher left to finish the discard.
            d = g.state_dict()
            hand, floor = g.hand(g.decider), d["discard_floor"]
            owed = d["pending_discard"][g.decider]
            held = {A_DISCARD + r for r in range(5) if hand[r] > 0}
            canonical = {A_DISCARD + r for r in range(floor, 5)
                         if hand[r] > 0 and sum(hand[r:]) >= owed}
            if legal != held or set(comp) != canonical:
                fail("discard legality", sorted(comp), sorted(legal))
                break
        elif set(comp) != legal:
            fail("legal moves", sorted(set(comp) - legal), sorted(legal - set(comp)))
            break

        # The move: in two games of three biased toward building and buying so games get
        # somewhere; in the third mostly anything but building (long games that reach the
        # action cap, trade a lot and run the bank short).
        keys = sorted(comp)
        build = [a for a in keys if A_CITY <= a < A_ROBBER or a == A_BUYDEV or
                 (a < A_CITY and g.phase != P.SETUP)]
        rest = [a for a in keys if a not in build]
        if build and rng.random() < bias:
            a = rng.choice(build)
        elif rest and rng.random() < avoid:
            a = rng.choice(rest)
        else:
            a = rng.choice(keys)
        theirs = ref.chance(a)
        for t, arg in comp[a]:
            g.step(t, arg)
        while g.kind == ce.DecisionKind.PLAYER and g.phase == P.STEAL:
            (t, arg), = g.legal_actions()
            g.step(t, arg)
        outcome = None
        if g.kind == ce.DecisionKind.CHANCE:
            w = g.chance_weights()
            mine = {i: x / sum(w) for i, x in enumerate(w) if x > 0}
            if a == A_ROLL:
                mine = {i + 2: p for i, p in mine.items()}  # their dice code is the total
            stats["chance_checks"] += 1
            if set(mine) != set(theirs) or any(abs(mine[k] - theirs[k]) > 1e-9 for k in mine):
                fail(f"chance distribution of action {a}", mine, theirs)
                break
            pick = rng.choices(range(len(w)), weights=w)[0]
            g.apply_chance(pick)
            outcome = pick + 2 if a == A_ROLL else pick
        elif theirs:
            fail(f"chance after action {a}", {}, theirs)
            break
        ref.apply(a, outcome)
        stats["steps"] += 1
        if not check_state():
            break
    stats["games"] += 1
    if g.done and mismatch is None:
        stats["won" if g.winner is not None else "capped"] += 1
        stats["actions"] += g.actions
    if verbose and mismatch:
        print(mismatch, file=sys.stderr)
    return {"seed": seed, "stats": stats, "mismatch": mismatch}


# ---- driver ---------------------------------------------------------------------------------

_W = {}


def _init(lib: str, module_dir: str | None):
    if module_dir:
        sys.path.insert(0, module_dir)
    import catan_engine as ce
    ref = Reference(lib)
    _W.update(ce=ce, ref=ref, ours=Ours(ce, ref))


def _run(args):
    seed, max_steps, verbose = args
    return play_one(seed, _W["ce"], _W["ref"], _W["ours"], max_steps, verbose)


def find_library(lib: str | None, src: str | None, build_dir: str) -> str | None:
    lib = lib or os.environ.get("CATAN_DCOG_LIB")
    if lib:
        return lib if Path(lib).exists() else None
    src = src or os.environ.get("CATAN_DCOG_SRC")
    if src and Path(src).exists():
        return str(build_reference(Path(src), Path(build_dir)))
    return None


def run(lib: str, games: int, first_seed: int, workers: int, module_dir: str | None = None,
        max_steps: int = 100000, verbose: bool = False) -> dict:
    if module_dir:
        sys.path.insert(0, module_dir)
    import catan_engine as ce
    ref = Reference(lib)
    frames_ok = harbor_frames_agree(ce, ref, Ours(ce, ref))
    jobs = [(first_seed + i, max_steps, verbose) for i in range(games)]
    total = Counter()
    mismatches = []
    if workers <= 1:
        _init(lib, module_dir)
        results = map(_run, jobs)
    else:
        pool = mp.get_context("spawn").Pool(workers, initializer=_init,
                                            initargs=(lib, module_dir))
        results = pool.imap_unordered(_run, jobs, chunksize=4)
    for r in results:
        total.update(r["stats"])
        if r["mismatch"]:
            mismatches.append(r["mismatch"])
    if workers > 1:
        pool.close()
        pool.join()
    if not frames_ok:
        mismatches.append({"seed": 0, "step": 0, "what": "harbor frames", "ours": "",
                           "theirs": "", "phase": "board generation"})
    return {"stats": total, "mismatches": sorted(mismatches, key=lambda m: m["seed"]),
            "harbor_frames_agree": frames_ok}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lib", help="built reference library (or CATAN_DCOG_LIB)")
    ap.add_argument("--src", help="reference engine/catan.cpp to build (or CATAN_DCOG_SRC)")
    ap.add_argument("--build-dir", default=str(Path(__file__).resolve().parents[1] /
                                               "build" / "dcog-ref"))
    ap.add_argument("--module-dir", help="directory holding the catan_engine module")
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    lib = find_library(args.lib, args.src, args.build_dir)
    if lib is None:
        print("SKIPPED: no reference engine (pass --lib or --src, or set CATAN_DCOG_LIB or "
              "CATAN_DCOG_SRC)")
        return 0
    t0 = time.time()
    out = run(lib, args.games, args.first_seed, args.workers, args.module_dir,
              verbose=args.verbose)
    s, mm = out["stats"], out["mismatches"]
    print(f"games {s['games']} ({s['won']} won, {s['capped']} hit the action cap), "
          f"{time.time() - t0:.1f} s")
    print(f"steps {s['steps']}, state comparisons {s['state_checks']}, legal-set comparisons "
          f"{s['legal_checks']} ({s['legal_moves']} moves), chance distributions "
          f"{s['chance_checks']}, next-roll distributions {s['roll_dists']}")
    print(f"harbor frames (board generation) agree: {out['harbor_frames_agree']}")
    print(f"mismatching games {len(mm)}")
    for m in mm[:10]:
        print(f"  seed {m['seed']} step {m['step']} ({m['phase']}): {m['what']}\n"
              f"    ours   {m['ours']}\n    theirs {m['theirs']}")
    return 1 if mm else 0


if __name__ == "__main__":
    sys.exit(main())
