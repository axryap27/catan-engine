#!/usr/bin/env python3
"""Distillation labeller: positions of our engine (dcog1v1) labelled by the jvstokes/catan net.

    PYTHONPATH=build/ds-python/bind .venv/bin/python tools/distill_label.py label \
        --out data/distill/d1 --chunks 16 --chunk-rows 500000 --games 256 --workers 3
    ... label --bench 60          # throughput only: label for 60 s, write nothing

Each row is one decision of OUR engine with >= 2 legal moves:
  x        fp16 (GRAPH_INPUT_SIZE,)  encode_graph of the decider (ce.GRAPH_FEATURE_VERSION, also in
                                     every shard's meta.json)
  mask     u8   (MASK_SIZE,)         our engine mask (encode.h layout, 225)
  target   f32  (MASK_SIZE,)         the teacher's policy at this decision in our two-part layout:
                                     pi(t) in the 13 type columns, pi(a | t) in t's argument
                                     section (train.policy_cross_entropy's format)
  tvalue   f32                       the teacher's P(win) for the decider, sigmoid(value_logit)
  outcome  i8                        1 the decider won, 0 lost, -1 the game hit the action cap
  phase, seat, kind (0 top-level, 1 sub-step, 2 discard), turn, game, chooser (0 teacher,
  1 student, 2 epsilon-random, 3 off-path sub-node row of --subrows all), dropped (teacher
  mass our layout could not represent; discards)
  replay   i32  (5,)                 (event index, t1, a1, t2, a2): the position is the game's
                                     replay log (games.npz) applied up to the index, then the
                                     extra steps (t, a) with t >= 0 (off-path sub-step rows of
                                     --subrows all; -1 = none)
Per shard also games.npz: board seed of every game in the shard plus its event log (our steps and
chance picks), so all positions can be replayed and re-encoded under another feature version
(tools/reencode_shards.py).

The mapping, their 249 actions -> our multi-step moves (dcog_bridge.Ours: our engine has one
decision per step):
  * Single-step moves (settle, city, road, robber, buy dev, knight, road building, roll, end):
    one-to-one, the probability is copied.
  * Bank trade = two decisions here: give (BANK_EXCHANGE, give) then (EXCHANGE_RECV, receive).
    Top-level row: P(BANK_EXCHANGE) = sum of all trade probabilities, P(give = g | trade) =
    marginal of g; the receive row: P(r | g) = p(trade g->r) / sum_r' p(trade g->r').
  * Monopoly: (PLAY_DEV, 4) then the resource: P(r | monopoly) = p(mono r) / sum.
  * Year of Plenty: theirs picks an unordered pair {a, b}, ours picks a then b. Each pair's
    probability is split evenly over its orderings (a != b: half to (a, b), half to (b, a);
    a == b or a lone pick when the bank holds one card: one ordering), so a student that samples
    pick 1 then pick 2 reproduces the teacher's distribution over pairs exactly.
  * Generically: every complete step sequence of ours maps to one of their actions
    (Ours.their_action); an action's probability is split evenly over its sequences, and a
    node's target is its children's mass, normalised. The leaves' actions must be exactly their
    legal set (checked every decision, else the engines have diverged).
  * Discards: theirs discards one card at a time in any order, ours in non-decreasing resource
    order. Both engines are kept in lockstep card by card (our order is legal in theirs), the
    teacher is evaluated after each card, and the row's target is the teacher's distribution
    restricted to our legal cards (r >= the last card) and renormalised; the mass it puts on
    smaller cards is recorded as `dropped`. This is exact as a per-step label but the induced
    distribution over discarded multisets is not the teacher's (which needs sum over orders).
  * Steal is forced in 1v1 and gives no row.

Hidden information: the teacher sees only a copy of their game with the opponent's hidden dev
cards and the deck redealt from what the decider has not seen (their game_determinize, as
h2h.their_view), so its labels are a function of the decider's information.

Move choosers (pluggable: Chooser.choose(nodes) -> indices): teacher self-play (sample the target
at temperature T, 0 = argmax), epsilon-random (setup_eps in the setup phase, eps elsewhere),
DAgger (a --dagger fraction of games have their moves chosen by a student .bin export, still
labelled by the teacher). --search-sims N labels setup decisions (or all with --search-phases
all) with their Gumbel search's improved policy instead of the raw net.

Output layout (resumable): out/c<chunk>_s<shard>/{x,mask,target,...}.npy + games.npz + meta.json;
out/c<chunk>.done marks a finished chunk. A restart skips done chunks and redoes partial ones
(chunks are deterministic in --seed and the chunk index).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h2h  # noqa: E402
from dcog_bridge import (  # noqa: E402
    A_BUYDEV, A_DISCARD, A_ROLL, NUM_ACTIONS, P_OVER, Ours, Reference)

STREAM_CHANCE = 40
STREAM_VIEW = 60
STREAM_MOVE = 70

ROW_KEYS = ("x", "mask", "target", "tvalue", "outcome", "phase", "seat", "kind", "turn", "game",
            "chooser", "dropped", "replay")
TEACHER_DEFAULT = str(h2h.THEIRS_ROOT / "weights" / "catan.safetensors")


@dataclass
class LabelConfig:
    games: int = 256                 # games stepped in lockstep (teacher batch size)
    seed: int = 0
    temperature: float = 1.0         # teacher self-play: sample target ** (1/T); 0 = argmax
    eps: float = 0.0                 # P(uniform random step) outside the setup
    setup_eps: float = 0.0           # P(uniform random step) in the setup phase
    dagger: float = 0.0              # fraction of games whose moves the student picks
    student: str = ""                # .bin export (GraphNet) for DAgger
    student_temperature: float = 1.0
    subrows: str = "path"            # path: sub-step rows on the played path; all: every sub-node
    search_sims: int = 0             # their search labels these decisions instead of the raw net
    search_phases: str = "setup"     # setup | all
    teacher: str = TEACHER_DEFAULT
    store_teacher: bool = False      # also store the teacher's 249 probabilities (teacher.npy)
    chunk_rows: int = 500_000
    shard_rows: int = 32_768


# ---- our mask layout ------------------------------------------------------------------------

class Layout:
    """(phase, type, arg) -> column of the argument in our engine mask (None: no argument)."""

    def __init__(self, ce):
        A, P = ce.ActionType, ce.Phase
        sec = ce.MASK_SECTIONS
        self.size = ce.MASK_SIZE
        self.num_types = ce.NUM_ACTION_TYPES
        self.section_of = {int(A.BUILD_SETTLEMENT): "settlement", int(A.BUILD_CITY): "city",
                           int(A.BUILD_ROAD): "edge", int(A.MOVE_ROBBER): "tile",
                           int(A.PLAY_DEV): "devcard", int(A.STEAL): "player",
                           int(A.BANK_EXCHANGE): "resource", int(A.DISCARD): "resource"}
        self.start = {k: v[0] for k, v in sec.items()}
        self.play = int(A.PLAY_DEV)
        self.pick = (int(P.YOP_PICK), int(P.MONOPOLY_PICK))

    def arg_col(self, phase: int, t: int, a: int):
        name = self.section_of.get(t)
        if name is None:
            return None
        if t == self.play and phase in self.pick:
            name = "resource"
        return self.start[name] + a

    def target(self, phase: int, legal, probs) -> np.ndarray:
        """Two-part target row from a distribution over legal (t, a) steps."""
        out = np.zeros(self.size, np.float64)
        tm = np.zeros(self.num_types, np.float64)
        for (t, a), p in zip(legal, probs):
            tm[t] += p
        out[:self.num_types] = tm
        for (t, a), p in zip(legal, probs):
            c = self.arg_col(phase, t, a)
            if c is not None and tm[t] > 0:
                out[c] += p / tm[t]
        return out.astype(np.float32)

    def step_probs(self, phase: int, legal, logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """P(t, a) of every legal step under a two-part policy's logits (B = 1, our layout)."""
        lg = np.where(mask > 0, logits.astype(np.float64), -np.inf)
        nt = self.num_types
        tl = lg[:nt] - np.logaddexp.reduce(lg[:nt])
        out = np.zeros(len(legal))
        cache = {}
        for i, (t, a) in enumerate(legal):
            c = self.arg_col(phase, t, a)
            if c is None:
                out[i] = np.exp(tl[t])
                continue
            name = self.section_of[t] if not (t == self.play and phase in self.pick) else "resource"
            if name not in cache:
                s = self.start[name]
                n = {"settlement": 54, "city": 54, "edge": 72, "tile": 19, "devcard": 5,
                     "player": 3, "resource": 5}[name]
                cache[name] = np.logaddexp.reduce(lg[s:s + n])
            out[i] = np.exp(tl[t] + lg[c] - cache[name])
        return out


# ---- the move tree ---------------------------------------------------------------------------

class Node:
    """A decision of ours inside one top-level move: legal steps, the teacher's mass on each,
    the sub-node each leads to (None: the step completes the move) and the move's action of
    theirs at completing steps."""
    __slots__ = ("legal", "mass", "child", "their", "state", "steps")

    def __init__(self, legal, steps, state=None):
        self.legal = legal
        self.steps = steps            # our steps before this node within the move
        self.state = state            # a copy of the game at this node (sub-nodes only)
        self.mass = np.zeros(len(legal))
        self.child: list = [None] * len(legal)
        self.their: list = [None] * len(legal)

    def probs(self) -> np.ndarray:
        s = self.mass.sum()
        return self.mass / s if s > 0 else np.full(len(self.legal), 1.0 / len(self.legal))


def build_tree(ce, ours: Ours, g, p: np.ndarray, sub_phases, their_legal: np.ndarray) -> Node:
    """The move tree at top-level decision g, with mass from their distribution p (249).
    their_legal (249 mask) is checked against the tree's actions unless None."""
    A = ce.ActionType
    trade, play = int(A.BANK_EXCHANGE), int(A.PLAY_DEV)
    yop = ce.Phase.YOP_PICK
    leaves = []

    def expand(node: Node):
        for i, (t, a) in enumerate(node.legal):
            steps = node.steps + [(t, a)]
            if (node.state is None and (t == trade or (t == play and a in (3, 4)))) or \
                    (node.state is not None and node.state.phase == yop):
                base = node.state if node.state is not None else g
                c = base.copy()
                c.step(t, a)
                if c.kind == ce.DecisionKind.PLAYER and c.phase in sub_phases:
                    child = Node(c.legal_actions(), steps, c)
                    node.child[i] = child
                    expand(child)
                    continue
            node.their[i] = ours.their_action(steps)
            leaves.append((node, i))

    root = Node(g.legal_actions(), [])
    expand(root)
    count = np.zeros(NUM_ACTIONS, np.int64)
    for node, i in leaves:
        count[node.their[i]] += 1
    got = set(np.flatnonzero(count).tolist())
    want = got if their_legal is None else set(np.flatnonzero(their_legal).tolist())
    if got != want:
        raise RuntimeError(f"move tree actions {sorted(got ^ want)} differ from their legal set")
    for node, i in leaves:
        node.mass[i] = p[node.their[i]] / count[node.their[i]]

    def total(node: Node) -> float:
        for i, ch in enumerate(node.child):
            if ch is not None:
                node.mass[i] = total(ch)
        return float(node.mass.sum())

    total(root)
    return root


# ---- choosers --------------------------------------------------------------------------------

@dataclass
class Choice:
    """One pending choice: the slot's game at a node with >= 2 legal steps."""
    slot: "Slot"
    legal: list
    probs: np.ndarray        # the teacher's target over legal
    x: np.ndarray            # our encoded input (float32)
    mask: np.ndarray
    phase: int


class Chooser:
    code = 0

    def choose(self, items: list[Choice]) -> list[int]:
        raise NotImplementedError


class TeacherChooser(Chooser):
    code = 0

    def __init__(self, temperature: float):
        self.t = temperature

    def choose(self, items):
        out = []
        for c in items:
            p = c.probs
            if self.t <= 0:
                out.append(int(np.argmax(p)))
                continue
            q = np.power(np.maximum(p, 0), 1.0 / self.t) if self.t != 1 else p
            q = q / q.sum() if q.sum() > 0 else np.full(len(p), 1 / len(p))
            out.append(int(c.slot.rng.choice(len(q), p=q)))
        return out


class StudentChooser(Chooser):
    """A GraphNet export (C++ forward, batched) picks the step: DAgger."""
    code = 1

    def __init__(self, ce, path: str, layout: Layout, temperature: float):
        self.net = ce.GraphNet(Path(path).read_bytes())
        if self.net.feature_version not in (0, ce.GRAPH_FEATURE_VERSION):
            raise ValueError(f"{path} reads graph features version {self.net.feature_version}, this "
                             f"engine writes {ce.GRAPH_FEATURE_VERSION} (tools/convert_graph_v1.py)")
        if ce.GraphNet.blas_available():
            self.net.set_backend("blas")
        self.remap = self.net.mask_size != layout.size
        self.layout, self.t = layout, temperature

    def choose(self, items):
        if not items:
            return []
        x = np.stack([c.x for c in items]).astype(np.float32)
        m = np.stack([c.mask for c in items])
        nm = self.net.mask_from_engine(m)
        logits, _ = self.net.forward(x, nm)
        if self.remap:  # back to the engine layout by section names
            full = np.full((len(items), self.layout.size), -1e9, np.float32)
            eng = dict(ce_sections(self.layout))
            for name, s, k in self.net.mask_sections:
                es, ek = eng[name]
                full[:, es:es + k] = logits[:, s:s + k]
            logits = full
        out = []
        for c, lg in zip(items, logits):
            p = self.layout.step_probs(c.phase, c.legal, lg, c.mask)
            if self.t <= 0:
                out.append(int(np.argmax(p)))
                continue
            q = np.power(p, 1.0 / self.t) if self.t != 1 else p
            q = q / q.sum()
            out.append(int(c.slot.rng.choice(len(q), p=q)))
        return out


def ce_sections(layout: Layout):
    sizes = {"type": 13, "settlement": 54, "city": 54, "edge": 72, "tile": 19, "devcard": 5,
             "player": 3, "resource": 5}
    return [(n, (layout.start[n], sizes[n])) for n in layout.start]


# ---- the teacher -----------------------------------------------------------------------------

class Teacher:
    """Their raw net (MLX, compiled, fp16 inputs, power-of-two batches) and optionally their
    search, on their game copies determinized for the decider."""

    def __init__(self, cfg: LabelConfig, n: int):
        from catan import search as S
        from catan import engine as E
        self.S, self.E = S, E
        self.ev = S.load_evaluator(cfg.teacher, min_batch=64)
        self.obs = np.zeros((S.bucket(n, 64), self.ev.obs_dim), np.float32)
        self.scratch = E.Game(seed=0, config=E.Config(auto_forced=0))
        self.pool = None
        if cfg.search_sims:
            sc = S.SearchConfig(sims=cfg.search_sims, seed=cfg.seed & 0x7FFFFFFF)
            self.pool = S.SearchPool(n, sc)
        self.calls = self.positions = self.searched = 0
        self._f32p = ctypes.POINTER(ctypes.c_float)

    def view(self, tg, seat: int, seed: int):
        L = self.E.lib
        L.game_copy(self.scratch._h, tg._h)
        L.game_determinize(self.scratch._h, seat, seed)
        L.game_seed(self.scratch._h, h2h.mix(seed, 1))
        return self.scratch

    def __call__(self, games, seats, seeds):
        """-> (probs (n, 249) float64 over their legal moves, P(win) (n,))."""
        L = self.E.lib
        n = len(games)
        masks = np.zeros((n, NUM_ACTIONS), np.uint8)
        for i, (tg, seat, sd) in enumerate(zip(games, seats, seeds)):
            v = self.view(tg, seat, sd)
            L.game_obs(v._h, seat, self.obs[i].ctypes.data_as(self._f32p))
            L.game_legal(tg._h, masks[i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        logits, value = self.ev(self.obs, None, n)
        lg = np.where(masks > 0, logits.astype(np.float64), -np.inf)
        lg -= lg.max(1, keepdims=True)
        p = np.exp(lg)
        p /= p.sum(1, keepdims=True)
        self.calls += 1
        self.positions += n
        return p, (np.asarray(value, np.float64) + 1) / 2, masks

    def search(self, games, seats, seeds) -> np.ndarray:
        """Their search's improved policy (n, 249) at these positions."""
        pool = self.pool
        views = []
        for j, (tg, seat, sd) in enumerate(zip(games, seats, seeds)):
            v = tg.clone()
            v.determinize(seat, sd)
            v.seed(h2h.mix(sd, 1))
            views.append(v)
            pool.set_root(j, v)
        for j in range(len(games), pool.n):
            pool.deactivate(j)
        pool.run(self.ev)
        out = np.stack([pool.result(j)["policy"].astype(np.float64) for j in range(len(games))])
        out /= out.sum(1, keepdims=True)
        self.searched += len(games)
        return out


# ---- games -----------------------------------------------------------------------------------

class Slot:
    def __init__(self):
        self.g = self.tg = None
        self.rows: dict[str, list] = {}
        self.log: list = []          # replay: (0, t, a) our step, (1, pick, 0) chance pick
        self.board = 0
        self.game = -1
        self.chooser: Chooser | None = None
        self.draws = [0, 0, 0]
        self.rng = None
        self.node: Node | None = None   # inside a move: the current node
        self.value = 0.5
        self.discard = False
        self.dropped = 0.0
        self.tp = None                  # teacher's 249 probabilities of the current move


class Labeller:
    """Plays cfg.games games in lockstep in both engines; labels every decision of ours with
    >= 2 legal moves. label(rows, sink) runs until `rows` rows of finished games are delivered
    (in-flight games then finish too) and calls sink(rows_dict, games_list) per finished game."""

    def __init__(self, cfg: LabelConfig, chunk: int = 0):
        self.cfg = cfg
        self.ce = ce = h2h.import_ce()
        self.E = E = h2h.import_theirs()
        self.ref = Reference(os.path.abspath(E._LIB_PATH))
        self.ours = Ours(ce, self.ref)
        self.layout = Layout(ce)
        self.P = ce.Phase
        self.sub = (int(self.P.YOP_PICK), int(self.P.MONOPOLY_PICK), int(self.P.EXCHANGE_RECV))
        self.sub_phases = (self.P.YOP_PICK, self.P.MONOPOLY_PICK, self.P.EXCHANGE_RECV)
        self.econfig = E.Config(auto_forced=0)
        self.teacher = Teacher(cfg, cfg.games)
        self.teacher_chooser = TeacherChooser(cfg.temperature)
        self.student = (StudentChooser(ce, cfg.student, self.layout, cfg.student_temperature)
                        if cfg.dagger > 0 else None)
        if cfg.dagger > 0 and not cfg.student:
            raise ValueError("--dagger needs --student <export.bin>")
        self.chunk = chunk
        self.started = 0
        self.stats = {"rows": 0, "games": 0, "teacher_positions": 0, "searched": 0,
                      "dropped_sum": 0.0, "discard_rows": 0, "kind": [0, 0, 0]}
        from catan import search as S
        self.S = S

    # -- game setup / end
    def _start(self, s: Slot):
        ce, E = self.ce, self.E
        k = self.started
        self.started += 1
        s.board = h2h.mix(self.cfg.seed, self.chunk, k) % (1 << 62) + 1
        s.game = k
        s.g = ce.Game(s.board, variant="dcog1v1", auto_chance=False)
        s.tg = E.Game(seed=s.board & 0x7FFFFFFF, config=self.econfig)
        st = s.tg.state()
        st.update({kk: (v[0] if kk == "robber" else v) for kk, v in self.ours.board_fields(s.g).items()})
        s.tg.set_state(st)
        s.rows = {k_: [] for k_ in ROW_KEYS}
        if self.cfg.store_teacher:
            s.rows["teacher"] = []
        s.log = []
        s.draws = [0, 0, 0]
        s.rng = np.random.default_rng([self.cfg.seed, self.chunk, k, STREAM_MOVE])
        use_student = self.student is not None and s.rng.random() < self.cfg.dagger
        s.chooser = self.student if use_student else self.teacher_chooser
        s.node = None

    def _finish(self, s: Slot, sink):
        g = s.g
        w = g.winner
        rows = s.rows
        seat = np.asarray(rows["seat"], np.int64)
        if g.capped or w is None:
            out = np.full(len(seat), -1, np.int8)
        else:
            out = (seat == w).astype(np.int8)
        rows["outcome"] = list(out)
        arrays = {k: np.asarray(v) for k, v in rows.items()}
        n = len(seat)
        if n:
            arrays["x"] = np.stack(rows["x"]).astype(np.float16)
            arrays["mask"] = np.stack(rows["mask"]).astype(np.uint8)
            arrays["target"] = np.stack(rows["target"]).astype(np.float32)
            arrays["replay"] = np.asarray(rows["replay"], np.int32).reshape(n, 5)
            if "teacher" in rows:
                arrays["teacher"] = np.stack(rows["teacher"]).astype(np.float32)
        log = np.asarray(s.log, np.int32).reshape(-1, 3)
        game = {"board": s.board, "game": s.game, "log": log, "winner": -1 if w is None else w,
                "capped": bool(g.capped), "turns": g.turn}
        self.stats["games"] += 1
        self.stats["rows"] += n
        sink(arrays if n else None, game)

    # -- rows
    def _row(self, s: Slot, g, legal, probs, kind: int, chooser_code: int, extra=()):
        x = g.graph_observation()
        mask = g.mask()
        phase = int(g.phase)
        r = s.rows
        r["x"].append(x.astype(np.float16))
        r["mask"].append(mask)
        r["target"].append(self.layout.target(phase, legal, probs))
        r["tvalue"].append(np.float32(s.value))
        r["phase"].append(np.uint8(phase))
        r["seat"].append(np.uint8(g.decider))
        r["kind"].append(np.uint8(kind))
        r["turn"].append(np.int16(g.turn))
        r["game"].append(np.int64(s.game))
        r["chooser"].append(np.uint8(chooser_code))
        r["dropped"].append(np.float16(s.dropped if kind == 2 else 0.0))
        ex = list(extra) + [(-1, -1)] * (2 - len(extra))
        r["replay"].append((len(s.log), ex[0][0], ex[0][1], ex[1][0], ex[1][1]))
        if "teacher" in r:
            r["teacher"].append(s.tp.astype(np.float32))
        self.stats["kind"][kind] += 1
        return x, mask, phase

    # -- stepping
    def _step_ours(self, s: Slot, t: int, a: int):
        s.g.step(t, a)
        s.log.append((0, t, a))

    def _complete(self, s: Slot, a: int):
        """Their action a: our steps are already applied to s.g; resolve the steal, the chance
        event in both engines and apply a to theirs (as h2h.play_game)."""
        ce, g, tg = self.ce, s.g, s.tg
        codes, _ = self.S.chance_outcomes(tg, a)
        while g.kind == ce.DecisionKind.PLAYER and g.phase == self.P.STEAL:
            (t, arg), = g.legal_actions()
            self._step_ours(s, t, arg)
        outcome = None
        if g.kind == ce.DecisionKind.CHANCE:
            w = g.chance_weights()
            k = 0 if a == A_ROLL else 1 if a == A_BUYDEV else 2
            r = ce.random_below(s.board, STREAM_CHANCE + k, s.draws[k], sum(w))
            s.draws[k] += 1
            pick = 0
            while r >= w[pick]:
                r -= w[pick]
                pick += 1
            g.apply_chance(pick)
            s.log.append((1, pick, 0))
            outcome = pick + 2 if a == A_ROLL else pick
        elif len(codes):
            raise RuntimeError(f"board {s.board}: their action {a} has chance, ours none")
        if outcome is None:
            tg.apply(a)
        elif not self.S.apply_outcome(tg, a, outcome):
            raise RuntimeError(f"board {s.board}: their engine refused outcome {outcome}")
        if (tg.phase == P_OVER) != g.done or (not g.done and tg.decision != g.decider):
            raise RuntimeError(f"board {s.board} ply {g.ply}: the engines diverged")

    def _advance(self, s: Slot) -> bool:
        """Plays forced moves; True when s waits for a teacher label, False when the game ended."""
        ce, g = self.ce, s.g
        while not g.done:
            if g.kind != ce.DecisionKind.PLAYER:
                raise RuntimeError(f"board {s.board}: expected a player decision")
            legal = g.legal_actions()
            if g.phase == self.P.DISCARD:
                if len(legal) >= 2:
                    s.discard = True
                    return True
                (t, a), = legal
                self._step_ours(s, t, a)
                self._complete(s, A_DISCARD + a)
                continue
            if int(np.count_nonzero(s.tg.legal())) >= 2:
                s.discard = False
                return True
            steps = []
            while True:   # forced in theirs: every node of ours has one step
                (t, a), = g.legal_actions()
                steps.append((t, a))
                self._step_ours(s, t, a)
                if not (g.kind == ce.DecisionKind.PLAYER and g.phase in self.sub_phases):
                    break
            self._complete(s, self.ours.their_action(steps))
        return False

    def _searching(self, s: Slot) -> bool:
        c = self.cfg
        return c.search_sims > 0 and (c.search_phases == "all" or s.g.phase == self.P.SETUP)

    def _eps(self, s: Slot) -> float:
        return self.cfg.setup_eps if s.g.phase == self.P.SETUP else self.cfg.eps

    def label(self, rows: int, sink, deadline: float | None = None) -> None:
        cfg = self.cfg
        slots = [Slot() for _ in range(cfg.games)]
        for s in slots:
            self._start(s)
        live = list(slots)
        delivered = 0

        def stop() -> bool:
            return delivered >= rows or (deadline is not None and time.time() > deadline)

        def sink_count(arrays, game):
            nonlocal delivered
            delivered += 0 if arrays is None else len(arrays["seat"])
            sink(arrays, game)

        while live:
            # 1. forced moves / game ends
            waiting = []
            for s in live:
                while not self._advance(s):
                    self._finish(s, sink_count)
                    if stop():
                        s.g = None
                        break
                    self._start(s)
                if s.g is not None:
                    waiting.append(s)
            live = waiting
            if not live:
                break
            # 2. the teacher, batched over the waiting games
            seeds = [h2h.mix(s.board, STREAM_VIEW, s.g.ply) for s in live]
            seats = [int(s.g.decider) for s in live]
            p, v, masks = self.teacher([s.tg for s in live], seats, seeds)
            srch = [i for i, s in enumerate(live) if self._searching(s) and not s.discard]
            if srch:
                sp = self.teacher.search([live[i].tg for i in srch], [seats[i] for i in srch],
                                         [seeds[i] for i in srch])
                for j, i in enumerate(srch):
                    p[i] = sp[j]
            for i, s in enumerate(live):
                s.value = float(v[i])
                s.tp = p[i]
                if s.discard:
                    legal = s.g.legal_actions()
                    node = Node(legal, [])
                    node.mass = np.array([p[i][A_DISCARD + a] for _, a in legal])
                    node.their = [A_DISCARD + a for _, a in legal]
                    s.dropped = float(max(0.0, 1.0 - node.mass.sum()))
                    self.stats["dropped_sum"] += s.dropped
                    self.stats["discard_rows"] += 1
                else:
                    node = build_tree(self.ce, self.ours, s.g, p[i], self.sub_phases, masks[i])
                    if cfg.subrows == "all":
                        self._side_rows(s, node)
                s.node = node
            # 3. walk the move trees: rows on the path, choices batched per chooser
            moving = list(live)
            while moving:
                pending: dict[Chooser, list] = {}
                forced = []
                for s in moving:
                    node = s.node
                    if len(node.legal) == 1:
                        forced.append(s)
                        continue
                    kind = 2 if s.discard else (1 if node.steps else 0)
                    if kind == 1 and cfg.subrows == "all":
                        # already a row (_side_rows); choose without a second copy of it
                        x = s.g.graph_observation()
                        item = Choice(s, node.legal, node.probs(), x, s.g.mask(), int(s.g.phase))
                        pending.setdefault(s.chooser, []).append(item)
                        continue
                    probs = node.probs()
                    ch = s.chooser
                    code = ch.code
                    if s.rng.random() < self._eps(s):
                        code = 2
                    x, mask, phase = self._row(s, s.g, node.legal, probs, kind, code)
                    item = Choice(s, node.legal, probs, x, mask, phase)
                    if code == 2:
                        pending.setdefault("eps", []).append(item)
                    else:
                        pending.setdefault(ch, []).append(item)
                picks: dict[int, int] = {id(s): 0 for s in forced}
                for ch, items in pending.items():
                    if ch == "eps":
                        idx = [int(c.slot.rng.integers(len(c.legal))) for c in items]
                    else:
                        idx = ch.choose(items)
                    for c, i in zip(items, idx):
                        picks[id(c.slot)] = i
                nxt = []
                for s in moving:
                    node, i = s.node, picks[id(s)]
                    t, a = node.legal[i]
                    self._step_ours(s, t, a)
                    if node.child[i] is not None:
                        s.node = node.child[i]
                        nxt.append(s)
                    else:
                        self._complete(s, node.their[i])
                        s.node = None
                moving = nxt
        self.stats["teacher_positions"] = self.teacher.positions
        self.stats["searched"] = self.teacher.searched

    def _side_rows(self, s: Slot, root: Node):
        """subrows=all: rows at every sub-node with >= 2 legal steps off the root (labelled from
        the sub-node's game copy; replayable as root position + one extra step)."""
        for i, ch in enumerate(root.child):
            if ch is None or len(ch.legal) < 2:
                continue
            t, a = root.legal[i]
            self._row(s, ch.state, ch.legal, ch.probs(), 1, 3, extra=[(t, a)])
            for j, ch2 in enumerate(ch.child):   # YOP second picks
                if ch2 is not None and len(ch2.legal) >= 2:
                    self._row(s, ch2.state, ch2.legal, ch2.probs(), 1, 3, extra=[(t, a), ch.legal[j]])


# ---- shards ----------------------------------------------------------------------------------

class ShardWriter:
    """Buffers finished games; writes out/<prefix>_s<k>/ once shard_rows rows are buffered."""

    def __init__(self, out: Path, prefix: str, shard_rows: int, meta: dict):
        self.out, self.prefix, self.shard_rows, self.meta = Path(out), prefix, shard_rows, meta
        self.parts: list[dict] = []
        self.games: list[dict] = []
        self.rows = 0
        self.index = 0
        self.written = 0

    def __call__(self, arrays, game):
        game = dict(game)
        game["rows"] = 0 if arrays is None else len(arrays["seat"])
        self.games.append(game)
        if arrays is not None:
            self.parts.append(arrays)
            self.rows += game["rows"]
        if self.rows >= self.shard_rows:
            self.flush()

    def flush(self):
        if not self.games:
            return
        name = f"{self.prefix}_s{self.index:04d}"
        tmp = self.out / (name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        if self.parts:
            for k in self.parts[0]:
                np.save(tmp / f"{k}.npy", np.concatenate([p[k] for p in self.parts]))
        logs = [g["log"] for g in self.games]
        off = np.cumsum([0] + [len(x) for x in logs]).astype(np.int64)
        np.savez(tmp / "games.npz", board=np.array([g["board"] for g in self.games], np.uint64),
                 game=np.array([g["game"] for g in self.games], np.int64),
                 winner=np.array([g["winner"] for g in self.games], np.int8),
                 capped=np.array([g["capped"] for g in self.games], np.bool_),
                 turns=np.array([g["turns"] for g in self.games], np.int32),
                 rows=np.array([g["rows"] for g in self.games], np.int64),
                 log=np.concatenate(logs) if logs else np.zeros((0, 3), np.int32), log_offset=off)
        meta = dict(self.meta, rows=self.rows, games=len(self.games))
        (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
        dst = self.out / name
        shutil.rmtree(dst, ignore_errors=True)
        os.replace(tmp, dst)
        self.written += self.rows
        self.index += 1
        self.parts, self.games, self.rows = [], [], 0


def replay(ce, board: int, log: np.ndarray, row_replay):
    """Our game at a row's position: row_replay = the row's replay entry (index, t1, a1, t2, a2):
    the event log applied up to the index, then the extra steps."""
    upto = int(row_replay[0])
    g = ce.Game(int(board), variant="dcog1v1", auto_chance=False)
    for kind, a, b in log[:upto]:
        if kind == 0:
            g.step(int(a), int(b))
        else:
            g.apply_chance(int(a))
    for k in (1, 3):
        if row_replay[k] >= 0:
            g.step(int(row_replay[k]), int(row_replay[k + 1]))
    return g


def label_chunk(cfg: LabelConfig, out: Path, chunk: int, log=print) -> dict:
    lab = Labeller(cfg, chunk)
    ce = lab.ce
    meta = {"feature_version": int(ce.GRAPH_FEATURE_VERSION), "encode_input": int(ce.GRAPH_INPUT_SIZE),
            "mask_size": int(ce.MASK_SIZE), "mask_sections": {k: list(v) for k, v in ce.MASK_SECTIONS.items()},
            "chunk": chunk, "config": asdict(cfg)}
    for p in out.glob(f"c{chunk:04d}_s*"):
        shutil.rmtree(p, ignore_errors=True)
    w = ShardWriter(out, f"c{chunk:04d}", cfg.shard_rows, meta)
    t0 = time.time()
    lab.label(cfg.chunk_rows, w)
    w.flush()
    dt = time.time() - t0
    st = dict(lab.stats, seconds=dt, rows_per_s=lab.stats["rows"] / max(dt, 1e-9), chunk=chunk)
    (out / f"c{chunk:04d}.done").write_text(json.dumps(st))
    log(f"chunk {chunk}: {st['rows']} rows, {st['games']} games, {dt:.0f}s, {st['rows_per_s']:.0f} rows/s")
    return st


def _worker(args):
    cfg, out, chunks, device = args
    if device == "cpu":
        import mlx.core as mx
        mx.set_default_device(mx.cpu)
    return [label_chunk(cfg, Path(out), c) for c in chunks]


def bench(cfg: LabelConfig, seconds: float) -> dict:
    lab = Labeller(cfg, 0)
    count = {"rows": 0}

    def sink(arrays, game):
        if arrays is not None:
            count["rows"] += len(arrays["seat"])

    # warm-up (compile the teacher's buckets)
    t0 = time.time()
    lab.label(10 ** 12, sink, deadline=t0 + seconds)
    dt = time.time() - t0
    return dict(lab.stats, seconds=dt, rows_per_s=count["rows"] / dt,
                teacher_per_s=lab.teacher.positions / dt)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("label")
    for f in LabelConfig.__dataclass_fields__.values():
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            typ = {"int": int, "float": float, "str": str}.get(str(f.type), type(f.default))
            p.add_argument(flag, type=typ, default=f.default)
    p.add_argument("--out", default="")
    p.add_argument("--chunks", type=int, default=1)
    p.add_argument("--first-chunk", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    p.add_argument("--bench", type=float, default=0, help="seconds: measure throughput only")
    a = ap.parse_args()
    cfg = LabelConfig(**{k: getattr(a, k) for k in LabelConfig.__dataclass_fields__})
    if a.bench:
        st = bench(cfg, a.bench)
        print(json.dumps(st))
        return 0
    if not a.out:
        ap.error("--out is required")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in range(a.first_chunk, a.first_chunk + a.chunks)
            if not (out / f"c{c:04d}.done").exists()]
    print(f"{len(todo)} chunks to label into {out} ({a.chunks - len(todo)} done)")
    if a.workers <= 1:
        _worker((cfg, str(out), todo, a.device))
    else:
        jobs = [(cfg, str(out), todo[w::a.workers], a.device) for w in range(a.workers)]
        with mp.get_context("spawn").Pool(a.workers) as pool:
            pool.map(_worker, jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
