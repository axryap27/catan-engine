"""The C++ rollout source for MLX PPO: dcog1v1 self-play of the exported GraphNet in C++
(ce.graph_rollout, selfplay/batch_rollout.h), returned in rollout.py's raw-batch contract.

    source = CppSource()                       # or CppRolloutSource(play=CppSource())
    raw = source(weights_path, opponents, n_games, seed)
    rollout = adapt(raw, draw_value)

The learner (weights_path, a graphnet_export file) plays every game; `opponents` (rollout.py's
list of {"kind": "mirror" | "snapshot", "games": k, ...}) is played in order:
  mirror     the learner in both seats; both seats are recorded.
  snapshot   the learner against the net at "path"; the learner takes seat 0 in the entry's
             even games and seat 1 in its odd ones; only the learner's seat is recorded.
Game ids follow that order (the "opponent" array holds each game's entry index).

The net must read the C++ encoder's features: GraphConfig(**ce.GRAPH_SIZES, ...) (sizes,
encode/graph_encode.h); its mask sections may be the engine's (225 entries, the default) or
ce.GRAPH_MASK_SECTIONS (223: one steal target). Export with feature_version=
ce.GRAPH_FEATURE_VERSION (0, unset, is accepted too).

Per decision the batch has rollout.py's x (float16 if half, else float32), mask (uint8, the
learner net's layout), phase, type, arg, logp (two-part, masked, as actions.py), value (P(win)),
game, seat, step, and turn; "reward" (if shaping) is the change in the decider's VP margin
(own true VP - the opponent's public VP) / 15 from this decision to the seat's next one (to the
game's end, true VP on both sides, for the last). Forced decisions (one legal move) are played
but not recorded. Per game: winner (-1: the action cap ended it), capped, opponent, n_seats,
vp [G, 2] (true final VP), turns, actions. With aux, rollout.AUX_KEYS as graphnet.aux_loss's
class ids, from each decision's seat's view: vp_margin (final margin, vp_margin_class),
turns_left (turns from the decision to the end, turns_left_class), own_corner [N, 54] (0 empty,
1 my settlement, 2 my city, 3 op settlement, 4 op city), own_edge [N, 72] (0 empty, 1 mine,
2 op's), for every game (capped ones included: their final board is still a target).

Determinism: a pure function of (weights, opponents' weights, opponents, n_games, seed) and the
source's batch / group / backend, for any thread count (batch_rollout.h).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from catan_rl.engine import ce

TURN_BINS = (0, 2, 4, 6, 9, 12, 16, 21, 28, 37, 50, 70)  # graphnet.GraphConfig.turn_bins


def board_seed(seed: int) -> int:
    """First board seed of a rollout: game g plays board first + g."""
    return int(np.random.SeedSequence([int(seed), 0xB0A2D]).generate_state(1, np.uint64)[0] >> 2) + 1


def lineup(opponents: list[dict], n_games: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """-> (lineup (G, 2) of net indices: 0 learner, k snapshot paths[k - 1]; opponent (G,);
    snapshot paths)."""
    if sum(int(o["games"]) for o in opponents) != n_games:
        raise ValueError(f"opponents' games sum to {sum(int(o['games']) for o in opponents)}, "
                         f"not n_games = {n_games}")
    rows, opp, paths = [], [], []
    for j, o in enumerate(opponents):
        k = int(o["games"])
        if o["kind"] == "mirror":
            rows += [(0, 0)] * k
        elif o["kind"] == "snapshot":
            paths.append(str(o["path"]))
            idx = len(paths)
            rows += [(0, idx) if i % 2 == 0 else (idx, 0) for i in range(k)]
        else:
            raise ValueError(f"unknown opponent kind {o['kind']!r}")
        opp += [j] * k
    return np.array(rows, np.int64).reshape(-1, 2), np.array(opp, np.int64), paths


def vp_shaping(raw: dict) -> np.ndarray:
    """(N,) float32: the change in the decider's VP margin / 15 until the seat's next decision
    (the final true margin after the last), read from the encoder's global "vp" group."""
    off, width = {n: (o, w) for n, o, w in ce.GRAPH_FEATURE_GROUPS["global"]}["vp"]
    assert width == 4  # my true VP, my public VP, op public VP, VP needed; all / 15
    at = ce.GRAPH_INPUT_SIZE - ce.GRAPH_GLOBAL_FEATURES + off
    x = raw["x"]
    me = np.rint(x[:, at].astype(np.float32) * 15)
    op = np.rint(x[:, at + 2].astype(np.float32) * 15)
    margin = me - op
    game, seat, step = raw["game"].astype(np.int64), raw["seat"].astype(np.int64), raw["step"]
    vp = raw["vp"].astype(np.float32)
    final = vp[game, seat] - vp[game, 1 - seat]
    order = np.lexsort((step, seat, game))
    nxt = np.empty_like(margin)
    m, g, s = margin[order], game[order], seat[order]
    same = (g[1:] == g[:-1]) & (s[1:] == s[:-1])
    after = np.append(np.where(same, m[1:], final[order][:-1]), final[order][-1:])
    nxt[order] = after
    return ((nxt - margin) / 15.0).astype(np.float32)


def aux_targets(raw: dict, vp_margin_max: int = 15, turn_bins=TURN_BINS) -> dict:
    game, seat = raw["game"].astype(np.int64), raw["seat"].astype(np.int64)
    vp = raw["vp"].astype(np.int64)
    margin = vp[game, seat] - vp[game, 1 - seat]
    left = np.maximum(raw["turns"][game].astype(np.int64) - raw["turn"].astype(np.int64), 0)
    fc = raw["final_corner"][game].astype(np.int64)            # 0, else 1 + 2 * owner + city
    owner, city = (fc - 1) // 2, (fc - 1) % 2
    corner = np.where(fc == 0, 0, 1 + city + 2 * (owner != seat[:, None]))
    fe = raw["final_edge"][game].astype(np.int64)              # 0, else 1 + owner
    edge = np.where(fe == 0, 0, 1 + ((fe - 1) != seat[:, None]))
    return {"vp_margin": (np.clip(margin, -vp_margin_max, vp_margin_max) + vp_margin_max).astype(np.int32),
            "turns_left": (np.searchsorted(np.asarray(turn_bins), left, side="right") - 1).astype(np.int32),
            "own_corner": corner.astype(np.uint8), "own_edge": edge.astype(np.uint8)}


class CppSource:
    """rollout.RolloutSource over ce.graph_rollout (see the module docstring).

    threads   worker threads (default: all cores); results do not depend on it
    batch     games each thread steps in lockstep (one forward pass for up to `batch` positions)
    group     games dealt to a thread at a time (0: 2 x batch, so that a few hundred games still
              keep every core busy); results depend on batch and group, never on threads
    half      x as float16 (half the memory; the nets ran on the float32 features)
    backend   "blas" (Accelerate, if built; fastest) or "portable"
    shaping   emit "reward" (vp_shaping); aux: emit rollout.AUX_KEYS
    """

    def __init__(self, threads: int | None = None, batch: int = 8, group: int = 0,
                 half: bool = False, backend: str = "blas", shaping: bool = True,
                 aux: bool = True, vp_margin_max: int = 15, turn_bins=TURN_BINS,
                 variant: str = "dcog1v1"):
        self.threads = threads or os.cpu_count() or 1
        self.batch, self.group, self.half = batch, group or 2 * batch, half
        self.backend = backend if backend != "blas" or ce.GraphNet.blas_available() else "portable"
        self.shaping, self.aux = shaping, aux
        self.vp_margin_max, self.turn_bins = vp_margin_max, tuple(turn_bins)
        self.variant = variant
        self._cache: dict[str, tuple[float, int, ce.GraphNet]] = {}
        self.last_stats: dict = {}
        if self.backend == "blas":
            ce.GraphNet.blas_single_threaded()

    def net(self, path: str) -> "ce.GraphNet":
        p = Path(path)
        st = p.stat()
        hit = self._cache.get(str(p))
        if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
            return hit[2]
        net = ce.GraphNet(p.read_bytes())
        net.set_backend(self.backend)
        self._cache[str(p)] = (st.st_mtime, st.st_size, net)
        return net

    def __call__(self, weights_path: str, opponents: list, n_games: int, seed: int) -> dict:
        rows, opp, paths = lineup(opponents, n_games)
        learner = ce.GraphNet(Path(weights_path).read_bytes())  # changes every update
        learner.set_backend(self.backend)
        nets = [learner] + [self.net(p) for p in paths]
        raw = ce.graph_rollout(nets, rows, first_seed=board_seed(seed), seed=int(seed),
                               threads=self.threads, batch=self.batch, group=self.group,
                               half=self.half, variant=self.variant)
        self.last_stats = raw.pop("stats")
        raw["opponent"] = opp
        if self.shaping and len(raw["type"]):
            raw["reward"] = vp_shaping(raw)
        if self.aux:
            raw.update(aux_targets(raw, self.vp_margin_max, self.turn_bins))
        return raw
