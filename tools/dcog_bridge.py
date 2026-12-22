"""Bridge between our engine (catan_engine, rules variant dcog1v1) and the jvstokes/catan
reference engine (https://github.com/jvstokes/catan, engine/catan.cpp, MIT), shared by
tools/dcog_diff.py (the differential test) and tools/h2h.py (head-to-head matches).

- Reference: one reference game through its ctypes C API (game_new, game_get_state,
  game_set_state, game_legal, game_apply, game_chance_outcomes, game_apply_outcome, ...).
- Ours: index maps between the two engines from their topologies (hexes by centre, corners by
  geometry, edges by their corners), our legal moves as reference actions (composites: our
  multi-step bank trade, Year of Plenty, Monopoly expand into the reference's single actions),
  the reverse (their_action: our steps -> the reference action), and our board as reference
  state fields (board_fields).
- build_reference / find_library: compile engine/catan.cpp once, or use a built library.
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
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


# ---- our engine (index maps) -----------------------------------------------------------------------------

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

    def their_action(self, steps: list[tuple[int, int]]) -> int:
        """Our steps of one top-level move (as composites lists them; a Year of Plenty's picks
        in any order) -> the reference action."""
        (t, a), rest = steps[0], steps[1:]
        if t == self.SETTLE:
            return A_SETTLE + self.v2n[a]
        if t == self.CITY:
            return A_CITY + self.v2n[a]
        if t == self.ROAD:
            return A_ROAD + self.e2e[a]
        if t == self.ROLL:
            return A_ROLL
        if t == self.END:
            return A_END
        if t == self.BUY:
            return A_BUYDEV
        if t == self.ROBBER:
            return A_ROBBER + a
        if t == self.DISCARD:
            return A_DISCARD + a
        if t == self.TRADE:
            return A_TRADE + trade_index(a, rest[0][1])
        if t == self.PLAY:
            if a == 0:
                return A_KNIGHT
            if a == 2:
                return A_ROADB
            if a == 4:
                return A_MONO + rest[0][1]
            if a == 3:
                picks = sorted(s for _, s in rest)
                pair = (picks[0], picks[-1])
                return A_YOP + YOP_PAIRS.index(pair)
        raise ValueError(f"no reference action for our steps {steps}")

    def board_fields(self, g) -> dict[str, list[int]]:
        """Our game's board (hexes, tokens, harbors, robber) as reference state fields, to
        write with set_fields / set_state: both engines then play the same board."""
        board = g.board()
        node_port = [-1] * 54
        for v, t in enumerate(board["vertex_port"]):
            if t is not None:
                node_port[self.v2n[v]] = t
        return {"tile_res": board["hex_type"], "tile_num": board["token"],
                "node_port": node_port, "robber": [board["robber"]]}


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


def find_library(lib: str | None, src: str | None, build_dir: str) -> str | None:
    lib = lib or os.environ.get("CATAN_DCOG_LIB")
    if lib:
        return lib if Path(lib).exists() else None
    src = src or os.environ.get("CATAN_DCOG_SRC")
    if src and Path(src).exists():
        return str(build_reference(Path(src), Path(build_dir)))
    return None
