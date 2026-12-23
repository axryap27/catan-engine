"""AlphaZero-style expert iteration for the MLX GraphNet: C++ search self-play -> replay buffer ->
distil the search into the net -> export -> repeat.

    cfg = AZConfig(...)
    trainer = AZTrainer(cfg, run_dir, source=CppAZSource(threads=12),
                        init="runs/1v1/ppo1/checkpoint.safetensors")
    trainer.run()                    # until cfg.iterations iterations are done; resumable

One iteration:
  1. export/current.bin <- the net; `source` plays cfg.games games of search self-play with it
     in C++ (ce.graph_az_selfplay, selfplay/az.h): every decision with a choice is searched with
     cfg.sims simulations (setup decisions cfg.setup_multiplier times as many). The default root
     is Gumbel with sequential halving (search/search.h): its draws (cfg.gumbel_scale) are the
     exploration. With root="puct" it is Dirichlet noise (cfg.root_noise) and moves drawn from
     visits ** (1 / cfg.temperature) below turn cfg.temperature_turns. cfg.fast_sims > 0 turns on
     playout cap randomization: a full search with probability cfg.full_fraction, else a fast
     one, which gives no policy target.
  2. The rows become a shard (data/shard_<it>.npz) with their targets (below), in a replay buffer
     of the most recent shards holding at most cfg.buffer_rows rows (the newest kept whole).
  3. steps = ceil(cfg.sample_reuse * new rows / cfg.minibatch) Adam steps on minibatches drawn
     uniformly from the buffer (so each row is used about sample_reuse times over its life):
        loss   = policy_coef * policy + value_coef * value + anchor_coef * kl_gen
        policy = the two-part cross-entropy to the policy target (train.policy_cross_entropy:
                 -sum_t pi(t) log P(t) - sum_t pi(t) sum_a pi(a|t) log P(a|t), which is the joint
                 cross-entropy over moves), averaged over the full-search rows
        value  = BCE(value_logit, value target), averaged over every row (only full-search ones
                 without cfg.fast_value)
        kl_gen = KL(net that generated the row || net), over every row that has its logits
  4. metrics.jsonl gets one line (self-play stats; the fresh shard's losses BEFORE training on
     it, an honest held-out measure; the training means); checkpoint.safetensors (net + Adam +
     meta: config, graph config, iteration, the buffer's shard ids) every cfg.checkpoint_every
     iterations, with export/iter_<it>.bin. A restarted run resumes from the checkpoint and its
     shards; iteration k's self-play seed and minibatch draws are functions of (cfg.seed, k).

Targets (the maths of jvstokes/catan's azero.py, checked against it in tests/test_mlx_az.py).
Values here are P(win) in [0, 1]; theirs are v = 2 P - 1 in [-1, 1].
  policy (policy_target="q"): pi(move) proportional to P_gen(move) exp(Q(move) / tau) over the
     legal moves, P_gen the generating net's probabilities and Q the search's completed Q. A Q
     difference on this scale is half theirs, so tau = 0.02 here is their 0.04. ("improved": the
     search's own softmax(log P + sigma(Q)); "visits": the root visit shares.)
  value: the lambda-return G_t = (1 - lambda) Q_t(move played) + lambda G_{t+1}, from the
     decider's side: G_{t+1} becomes 1 - G_{t+1} when the next recorded decision is the other
     player's. It ends with the game's outcome for the row's seat (1 won, 0 lost, draw_value if a
     cap ended the game: then both seats', as in theirs, not one minus the other). A step is a
     recorded decision, so a bank trade's give and receive are two where theirs has one.
     value_lambda = 1 is the outcome alone, whose noise (one coin flip per game of about 190 rows)
     the value head memorizes when an iteration has few games. value_mix then mixes in the
     visit-weighted root value.

Hidden information: the searches are SO-ISMCTS over the decider's own belief (search.h), so the
policy target and root value use only what the decider knew; the outcome is the true result.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from catan_rl import graphnet as G
from catan_rl.mlx_net import convert, model as M
from catan_rl.mlx_net.train import PolicyTables, policy_cross_entropy


@dataclass(frozen=True)
class AZConfig:
    seed: int = 0
    iterations: int = 100
    games: int = 512                 # self-play games per iteration
    # search (selfplay/az.h)
    sims: int = 256                  # full searches
    fast_sims: int = 0               # fast searches (0: every search full)
    full_fraction: float = 0.25      # P(full search) when fast_sims > 0
    setup_multiplier: int = 4        # setup decisions: always full, this many times the sims
    dets: int = 8                    # determinizations
    c_puct: float = 0.05
    root: str = "gumbel"             # gumbel (sequential halving) or puct
    gumbel_m: int = 16               # root moves considered
    gumbel_scale: float = 1.0        # Gumbel noise (the exploration; 0: none)
    c_visit: float = 50.0            # sigma's constants (scale-free: search.h)
    c_scale: float = 0.1
    root_noise: float = 0.0          # puct: Dirichlet share at the root of full searches
    root_alpha: float = 0.3
    temperature: float = 1.0
    temperature_turns: int = 0       # puct: moves drawn from the visits while turn < this
    opponents: str = "network"       # search's opponent model: network (max^n) or policy
    values: str = "auto"             # leaf values: zerosum, perseat, auto (zerosum in 1v1)
    chance: str = "auto"             # chance outcomes: exact, sampled, auto (exact in 1v1)
    # targets
    policy_target: str = "q"         # q, improved or visits
    tau: float = 0.02                # policy_target q: temperature on the P(win) scale
    value_lambda: float = 0.97       # 1: the outcome
    value_mix: float = 0.0           # weight of the root search value in the value target
    draw_value: float = 0.0          # outcome of a capped game
    # replay buffer and optimisation
    buffer_rows: int = 250_000       # ~2.1 GB
    sample_reuse: float = 2.0        # expected uses of a row over its life in the buffer
    minibatch: int = 1024
    lr: float = 3e-5
    policy_coef: float = 1.0
    value_coef: float = 1.0
    anchor_coef: float = 0.0         # KL(generating net || net)
    fast_value: bool = True          # fast-search rows train the value head too
    max_grad_norm: float = 1.0       # 0: no clipping
    # run
    checkpoint_every: int = 1
    keep_shards: bool = False        # keep shards that fell out of the buffer on disk
    feature_version: int = 0         # graphnet_export feature_version (0: the engine's)
    compile: bool = True

    def __post_init__(self):
        if self.policy_target not in ("q", "improved", "visits"):
            raise ValueError(f"policy_target must be q, improved or visits, got {self.policy_target}")
        if not self.tau > 0:
            raise ValueError("tau must be > 0")
        if not 0 <= self.value_lambda <= 1:
            raise ValueError("value_lambda must be in [0, 1]")

    def steps_for(self, new_rows: int) -> int:
        return max(1, math.ceil(self.sample_reuse * new_rows / self.minibatch))


_RESUME_FREE = {"iterations", "checkpoint_every", "compile", "keep_shards"}


# ---- self-play source ----------------------------------------------------------------------------

def board_seed(seed: int) -> int:
    return int(np.random.SeedSequence([int(seed), 0xA2E0]).generate_state(1, np.uint64)[0] >> 2) + 1


def selfplay_seed(seed: int, iteration: int) -> int:
    return (seed * 1_000_003 + iteration * 7919 + 17) % (2 ** 31)


class MLXForward:
    """forward(x) for graph_az_selfplay: the net on MLX's default device (the GPU), in float16 or
    (half=False) float32. Batches are padded to a power of two, so few shapes are compiled. Results differ from the
    float32 net's by half-precision rounding (tools/az_bench.py --error measures it), and a row's may depend on its batch's size."""

    def __init__(self, net: M.GraphNet, min_batch: int = 64, half: bool = True):
        self.net = M.GraphNet(net.cfg)
        dtype = mx.float16 if half else mx.float32
        M.load_state_dict(self.net, {k: v.astype(dtype) if v.dtype == mx.float32 else v
                                     for k, v in M.state_dict(net).items()})
        self.min_batch = min_batch

        def f(x):
            out = self.net.outputs(x.astype(dtype), aux=False)
            return out["logits"].astype(mx.float32), mx.sigmoid(out["value_logit"].astype(mx.float32))
        self._f = mx.compile(f)

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(x)
        size = max(self.min_batch, 1 << (n - 1).bit_length())
        if size > n:
            x = np.concatenate([x, np.zeros((size - n, x.shape[1]), x.dtype)])
        logits, win = self._f(mx.array(x))
        mx.eval(logits, win)
        return np.array(logits)[:n], np.array(win)[:n]


class CppAZSource:
    """source(weights_path, n_games, seed, cfg) -> ce.graph_az_selfplay's dict (x as fp16).

    backend: "blas" or "portable" (the C++ net on the CPU, one forward pass per thread and round)
    or "mlx" (MLXForward on this thread, all threads' positions merged up to max_batch; needs
    self.net, which AZTrainer sets to the net it exported); local_threads more threads then run
    the C++ net on the CPU beside it, local_batch games each (hybrid). threads x batch games are searched at
    once: with mlx some hundreds, or the GPU's batches are small."""

    def __init__(self, threads: int | None = None, batch: int = 16, backend: str = "blas",
                 variant: str = "dcog1v1", max_batch: int = 1024,
                 local_threads: int = 0, local_batch: int = 16, served_min: int = 32):
        from catan_rl.engine import ce
        self.ce = ce
        self.threads = threads or os.cpu_count() or 1
        self.batch = batch
        self.backend = backend if backend != "blas" or ce.GraphNet.blas_available() else "portable"
        self.variant = variant
        self.max_batch, self.local_threads, self.local_batch = max_batch, local_threads, local_batch
        self.served_min = served_min
        self.net: M.GraphNet | None = None
        self.last_stats: dict = {}
        if self.backend != "portable" and ce.GraphNet.blas_available():
            ce.GraphNet.blas_single_threaded()

    def __call__(self, weights_path: str, n_games: int, seed: int, cfg: AZConfig) -> dict:
        ce = self.ce
        net = ce.GraphNet(Path(weights_path).read_bytes())
        forward = None
        if self.backend == "mlx":
            if self.net is None:
                raise ValueError("CppAZSource: backend mlx needs source.net")
            forward = MLXForward(self.net)
            if ce.GraphNet.blas_available():     # the local threads' forward passes
                net.set_backend("blas")
        else:
            net.set_backend(self.backend)
        raw = ce.graph_az_selfplay(
            net, int(n_games), first_seed=board_seed(seed), seed=int(seed), threads=self.threads,
            batch=self.batch, simulations=cfg.sims, fast_simulations=cfg.fast_sims,
            full_fraction=cfg.full_fraction, determinizations=cfg.dets, c_puct=cfg.c_puct,
            root_noise=cfg.root_noise, root_alpha=cfg.root_alpha, temperature=cfg.temperature,
            temperature_turns=cfg.temperature_turns, opponents=cfg.opponents, half=True,
            variant=self.variant, values=cfg.values, chance=cfg.chance, root=cfg.root,
            gumbel_m=cfg.gumbel_m, gumbel_scale=cfg.gumbel_scale, c_visit=cfg.c_visit,
            c_scale=cfg.c_scale, setup_multiplier=cfg.setup_multiplier, forward=forward,
            max_batch=self.max_batch, local_threads=self.local_threads, local_batch=self.local_batch,
            served_min=self.served_min)
        self.last_stats = raw.pop("stats")
        return raw


# ---- targets and the replay buffer ---------------------------------------------------------------

SHARD_KEYS = ("x", "mask", "target", "phase", "full", "outcome", "root_value", "seat", "turn",
              "ret", "logits", "q")


def outcomes(raw: dict, draw_value: float) -> np.ndarray:
    """(N,) float32: 1 if the row's seat won its game, 0 if it lost, draw_value if a cap ended it."""
    game = raw["game"].astype(np.int64)
    winner = np.asarray(raw["winner"]).astype(np.int64)[game]
    seat = raw["seat"].astype(np.int64)
    out = (winner == seat).astype(np.float32)
    out[winner < 0] = draw_value
    return out


def _log_softmax(z: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(log softmax of z over the entries of m along the last axis, -inf outside; its logsumexp)."""
    z = np.where(m, z, -np.inf)
    top = z.max(-1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(divide="ignore"):
        lse = top + np.log(np.exp(z - top).sum(-1, keepdims=True))
    return z - np.where(np.isfinite(lse), lse, 0.0), lse[..., 0]


def improved_policy(logits: np.ndarray, q: np.ndarray, mask: np.ndarray, phase: np.ndarray,
                    tau: float, tables: PolicyTables) -> np.ndarray:
    """pi(t, a) proportional to P(t) P(a | t) exp(q(t, a) / tau) over the legal moves, in the
    two-part layout: (B, mask_size) float32 with pi(t) in the type columns, pi(a | t) in t's
    section. logits: the generating net's (any normalization); q: graph_az_selfplay's layout."""
    b, nt = len(mask), tables.num_types
    m = np.concatenate([np.asarray(mask) != 0, np.zeros((b, 1), bool)], 1)
    lg = np.concatenate([np.asarray(logits, np.float64), np.zeros((b, 1))], 1)
    qq = np.concatenate([np.asarray(q, np.float64), np.zeros((b, 1))], 1) / tau
    out = np.zeros((b, m.shape[1]), np.float64)
    type_logp, _ = _log_softmax(lg[:, :nt], m[:, :nt])
    n_sec = len(tables.section_columns)
    gain = np.zeros((b, n_sec))              # log sum_a P(a | t) exp(q / tau), per section
    for s in range(1, n_sec):
        cols = tables.section_columns[s]
        logp, _ = _log_softmax(lg[:, cols], m[:, cols])
        post, gain[:, s] = _log_softmax(logp + qq[:, cols], m[:, cols])
        rows = m[:, cols].any(1)
        real = cols < m.shape[1] - 1
        out[np.ix_(rows, cols[real])] = np.exp(post[rows][:, real])
    section = np.broadcast_to(tables.type_section, (b, nt)).copy()
    picking = np.isin(np.asarray(phase), tables.pick_phases)
    section[picking, tables.play_dev] = tables.resource_section
    own = np.where(section == 0, qq[:, :nt], np.take_along_axis(gain, section, 1))
    post, _ = _log_softmax(type_logp + own, m[:, :nt])
    out[:, :nt] = np.exp(post)
    # A section none of whose types is legal has no legal entries; the padding column goes.
    return out[:, :-1].astype(np.float32)


def lambda_returns(played_q: np.ndarray, outcome: np.ndarray, seat: np.ndarray, game: np.ndarray,
                   lam: float) -> np.ndarray:
    """(N,) float32 in [0, 1]: each row's lambda-return for its own seat (the module docstring).
    Rows are game by game in play order; outcome is the row's seat's."""
    b = 2.0 * np.asarray(played_q, np.float64) - 1.0
    z = 2.0 * np.asarray(outcome, np.float64) - 1.0
    seat, game = np.asarray(seat), np.asarray(game)
    out = np.empty(len(b))
    h, w = 0.0, 1.0   # the bootstrapped part, from row i's side; the outcome's weight
    for i in range(len(b) - 1, -1, -1):
        if i == len(b) - 1 or game[i] != game[i + 1]:
            h, w = 0.0, 1.0
        elif seat[i] != seat[i + 1]:
            h = -h
        h = (1.0 - lam) * b[i] + lam * h
        w *= lam
        out[i] = h + w * z[i]
    return (0.5 * (out + 1.0)).astype(np.float32)


def policy_targets(raw: dict, cfg: AZConfig, tables: PolicyTables | None) -> np.ndarray:
    if cfg.policy_target == "visits":
        return np.asarray(raw["target"])
    if cfg.policy_target == "improved":
        return np.asarray(raw["improved"])
    if tables is None:
        raise ValueError("policy_target q needs the policy tables")
    parts = [improved_policy(raw["logits"][lo:lo + 16384], raw["q"][lo:lo + 16384],
                             raw["mask"][lo:lo + 16384], raw["phase"][lo:lo + 16384], cfg.tau, tables)
             for lo in range(0, len(raw["phase"]), 16384)]
    return np.concatenate(parts) if parts else np.asarray(raw["target"])


def make_shard(raw: dict, cfg: AZConfig, tables: PolicyTables | None = None) -> dict:
    """The rows of one self-play batch as the buffer stores them, targets included."""
    outcome = outcomes(raw, cfg.draw_value)
    ret = outcome
    if cfg.value_lambda < 1:
        ret = lambda_returns(raw["played_q"], outcome, raw["seat"], raw["game"], cfg.value_lambda)
    return {"ret": ret, "logits": np.asarray(raw["logits"]).astype(np.float16),
            "q": np.asarray(raw["q"]).astype(np.float16),
            "x": np.asarray(raw["x"]).astype(np.float16, copy=False),
            "mask": np.asarray(raw["mask"]).astype(np.uint8, copy=False),
            "target": policy_targets(raw, cfg, tables).astype(np.float16),
            "phase": np.asarray(raw["phase"]).astype(np.uint8),
            "full": np.asarray(raw["full"]).astype(np.uint8),
            "outcome": outcome,
            "root_value": np.nan_to_num(np.asarray(raw["root_value"], np.float32), nan=0.5),
            "seat": np.asarray(raw["seat"]).astype(np.uint8),
            "turn": np.asarray(raw["turn"]).astype(np.int32)}


def value_targets(rows: dict, value_mix: float) -> np.ndarray:
    return ((1 - value_mix) * rows["ret"] + value_mix * rows["root_value"]).astype(np.float32)


class ReplayBuffer:
    """The most recent shards with at most `capacity` rows in all (the newest is kept whole)."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.shards: list[tuple[int, dict]] = []   # (iteration, shard), oldest first
        self._cat: dict | None = None

    @property
    def rows(self) -> int:
        return sum(len(s["phase"]) for _, s in self.shards)

    @property
    def ids(self) -> list[int]:
        return [i for i, _ in self.shards]

    def add(self, iteration: int, shard: dict) -> list[int]:
        """Adds a shard; returns the ids of the shards evicted."""
        self.shards.append((iteration, shard))
        evicted = []
        while len(self.shards) > 1 and self.rows > self.capacity:
            evicted.append(self.shards.pop(0)[0])
        self._cat = None
        return evicted

    def arrays(self) -> dict:
        if self._cat is None:
            self._cat = {k: np.concatenate([s[k] for _, s in self.shards]) for k in SHARD_KEYS}
        return self._cat

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, self.rows, n)


def save_shard(path: Path, shard: dict) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **shard)
    os.replace(tmp, path)


def load_shard(path: Path) -> dict:
    """A saved shard. One from before the lambda-returns trained on the outcome and has no
    generator logits (all 0: no anchor for its rows) or Q."""
    with np.load(path) as f:
        out = {k: f[k] for k in SHARD_KEYS if k in f}
    out.setdefault("ret", out["outcome"])
    for k in ("logits", "q"):
        out.setdefault(k, np.zeros(out["mask"].shape, np.float16))
    return out


# ---- loss and the compiled step ------------------------------------------------------------------

def az_loss(net, batch: dict, tables: PolicyTables, cfg: AZConfig):
    """(total, metrics). batch: x, mask, phase (int), target (float), vtarget, pw (policy row
    weights: the full-search rows), vw (value row weights), gen (the generating net's two-part
    policy), aw (anchor row weights: the rows that have it), outcome."""
    out = net.outputs(batch["x"], aux=False)
    ce, ent = policy_cross_entropy(out["logits"], batch["mask"], batch["phase"], batch["target"], tables)
    pw, vw = batch["pw"], batch["vw"]
    pden, vden = mx.maximum(pw.sum(), 1.0), mx.maximum(vw.sum(), 1.0)
    policy = (pw * ce).sum() / pden
    vt = batch["vtarget"]
    bce = nn.losses.binary_cross_entropy(out["value_logit"], vt, with_logits=True, reduction="none")
    value = (vw * bce).sum() / vden
    gen_ce, gen_h = policy_cross_entropy(out["logits"], batch["mask"], batch["phase"], batch["gen"], tables)
    aw = batch["aw"]
    kl_gen = (aw * (gen_ce - gen_h)).sum() / mx.maximum(aw.sum(), 1.0)
    total = cfg.policy_coef * policy + cfg.value_coef * value
    if cfg.anchor_coef:
        total = total + cfg.anchor_coef * kl_gen
    outcome_bce = nn.losses.binary_cross_entropy(out["value_logit"], batch["outcome"], with_logits=True,
                                                 reduction="none")
    p = mx.sigmoid(out["value_logit"])
    metrics = {"policy": policy, "kl": (pw * (ce - ent)).sum() / pden, "value": value,
               "value_mse": (vw * (p - vt) ** 2).sum() / vden,
               "outcome_bce": (vw * outcome_bce).sum() / vden,
               "target_entropy": (pw * ent).sum() / pden, "kl_gen": kl_gen, "loss": total}
    return total, metrics


def make_step(net, optimizer, tables: PolicyTables, cfg: AZConfig):
    grad_fn = nn.value_and_grad(net, lambda m, b: az_loss(m, b, tables, cfg))

    def step(batch):
        (_, metrics), grads = grad_fn(net, batch)
        if cfg.max_grad_norm:
            grads, norm = optim.clip_grad_norm(grads, cfg.max_grad_norm)
            metrics["grad_norm"] = norm
        optimizer.update(net, grads)
        return metrics

    if cfg.compile:
        state = [net.state, optimizer.state]
        step = partial(mx.compile, inputs=state, outputs=state)(step)
    return step


def to_batch(arrays: dict, idx: np.ndarray, cfg: AZConfig) -> dict:
    full = arrays["full"][idx].astype(np.float32)
    rows = {k: arrays[k][idx] for k in ("ret", "root_value")}
    logits = arrays["logits"][idx].astype(np.float32)
    gen = np.where(arrays["mask"][idx] != 0, np.exp(logits), 0.0).astype(np.float32)
    return {"x": mx.array(arrays["x"][idx]).astype(mx.float32), "mask": mx.array(arrays["mask"][idx]),
            "phase": mx.array(arrays["phase"][idx].astype(np.int32)),
            "target": mx.array(arrays["target"][idx]).astype(mx.float32),
            "vtarget": mx.array(value_targets(rows, cfg.value_mix)),
            "gen": mx.array(gen), "aw": mx.array((logits != 0).any(1).astype(np.float32)),
            "outcome": mx.array(arrays["outcome"][idx].astype(np.float32)),
            "pw": mx.array(full), "vw": mx.array(np.ones_like(full) if cfg.fast_value else full)}


# ---- warm start ----------------------------------------------------------------------------------

def _graph_cfg_from_json(d: dict) -> G.GraphConfig:
    d = dict(d)
    d["turn_bins"] = tuple(d["turn_bins"])
    d["mask_sections"] = tuple(tuple(s) for s in d["mask_sections"])
    return G.GraphConfig(**d)


def load_init(path: str | Path) -> M.GraphNet:
    """A net from a PPO / AZ trainer checkpoint (net/ keys, meta graph_config) or a model.save
    file (e.g. a PPO pool/snap_*.safetensors)."""
    path = Path(path)
    if Path(str(path) + ".json").exists():
        return M.load(path)[0]
    arrays, md = mx.load(str(path), return_metadata=True)
    meta = json.loads(md["meta"])
    net = M.GraphNet(_graph_cfg_from_json(meta["graph_config"]))
    M.load_state_dict(net, {k[4:]: v for k, v in arrays.items() if k.startswith("net/")})
    return net


# ---- the trainer ---------------------------------------------------------------------------------

class AZTrainer:
    """Expert iteration with checkpoints, exports, shards and metrics.jsonl. Run directory:

        checkpoint.safetensors   net + Adam state + json meta (config, graph config, iteration,
                                 the buffer's shard ids); written atomically
        metrics.jsonl            one line per iteration
        data/shard_<it>.npz      the self-play rows of iteration it (deleted once out of the
                                 buffer unless keep_shards)
        export/current.bin       C++ weights the latest self-play used
        export/iter_<it>.bin     C++ weights after iteration it (at checkpoints)
    """

    def __init__(self, config: AZConfig, run_dir, source, init=None,
                 graph_cfg: G.GraphConfig | None = None, tables: PolicyTables | None = None,
                 log=print):
        self.config, self.source, self.log = config, source, log
        self.run_dir = Path(run_dir)
        for sub in ("", "export", "data"):
            (self.run_dir / sub).mkdir(parents=True, exist_ok=True)
        saved = self._read_checkpoint()
        if saved is not None:
            _check_resume(config, saved[1]["config"])
            self.net = M.GraphNet(_graph_cfg_from_json(saved[1]["graph_config"]))
        elif init is not None:
            self.net = load_init(init)
        elif graph_cfg is not None:
            self.net = M.GraphNet(graph_cfg, seed=config.seed)
        else:
            raise ValueError("a new run needs init (a checkpoint to warm-start from) or graph_cfg")
        self.graph_cfg = self.net.cfg
        self.tables = tables or PolicyTables.from_engine(self.graph_cfg)
        self.optimizer = optim.Adam(learning_rate=config.lr, bias_correction=True)
        self.optimizer.init(self.net.trainable_parameters())
        self.iteration = 0
        self.buffer = ReplayBuffer(config.buffer_rows)
        if saved is not None:
            self._load(*saved)
        self._truncate_metrics(self.iteration)
        self._step = make_step(self.net, self.optimizer, self.tables, config)

    @property
    def checkpoint_path(self) -> Path:
        return self.run_dir / "checkpoint.safetensors"

    @property
    def metrics_path(self) -> Path:
        return self.run_dir / "metrics.jsonl"

    def shard_path(self, it: int) -> Path:
        return self.run_dir / "data" / f"shard_{it:06d}.npz"

    def feature_version(self) -> int:
        if self.config.feature_version:
            return self.config.feature_version
        from catan_rl.engine import ce
        return ce.GRAPH_FEATURE_VERSION

    def export(self, path: Path) -> str:
        from catan_rl import graphnet_export
        tmp = path.with_name(path.name + ".tmp")
        graphnet_export.write(convert.mlx_to_torch(self.net), tmp, self.feature_version())
        os.replace(tmp, path)
        return str(path)

    def evaluate(self, arrays: dict, max_rows: int = 8192) -> dict:
        """The loss terms of the current net on (up to max_rows of) the given rows, no update."""
        n = len(arrays["phase"])
        idx = np.arange(n) if n <= max_rows else np.sort(
            np.random.default_rng(0).choice(n, max_rows, replace=False))
        nfull = max(float(arrays["full"][idx].sum()), 1.0)
        nval = float(len(idx)) if self.config.fast_value else nfull
        sums: dict[str, float] = {}
        value_keys = ("value", "value_mse", "outcome_bce")
        nanchor = 0.0
        for lo in range(0, len(idx), 2048):
            part = idx[lo:lo + 2048]
            b = to_batch(arrays, part, self.config)
            _, m = az_loss(self.net, b, self.tables, self.config)
            pw, vw, aw = (float(b[k].sum()) for k in ("pw", "vw", "aw"))
            nanchor += aw
            for k, v in m.items():   # undo the per-chunk means, re-weight by the chunk's rows
                w = vw if k in value_keys else aw if k == "kl_gen" else pw
                sums[k] = sums.get(k, 0.0) + float(v) * max(w, 0.0)
        out = {k: v / (nval if k in value_keys else max(nanchor, 1.0) if k == "kl_gen" else nfull)
               for k, v in sums.items()}
        c = self.config
        out["loss"] = (c.policy_coef * out["policy"] + c.value_coef * out["value"]
                       + c.anchor_coef * out["kl_gen"])
        return out

    def train(self, steps: int) -> dict:
        c = self.config
        arrays = self.buffer.arrays()
        rng = np.random.default_rng([c.seed, self.iteration, 0xAB])
        self.optimizer.learning_rate = mx.array(c.lr, mx.float32)
        sums: dict[str, float] = {}
        t0 = time.time()
        for _ in range(steps):
            m = self._step(to_batch(arrays, self.buffer.sample(c.minibatch, rng), c))
            mx.eval(m, self.net.parameters(), self.optimizer.state)
            for k, v in m.items():
                sums[k] = sums.get(k, 0.0) + float(v)
        out = {f"train_{k}": v / steps for k, v in sums.items()}
        out.update(steps=steps, train_seconds=time.time() - t0)
        return out

    def step(self) -> dict:
        c = self.config
        it = self.iteration
        t0 = time.time()
        weights = self.export(self.run_dir / "export" / "current.bin")
        if getattr(self.source, "backend", None) == "mlx":
            self.source.net = self.net
        raw = self.source(weights, c.games, selfplay_seed(c.seed, it), c)
        t1 = time.time()
        shard = make_shard(raw, c, self.tables)
        if len(shard["phase"]) == 0:
            raise RuntimeError("self-play recorded no rows")
        save_shard(self.shard_path(it), shard)
        fresh = {f"fresh_{k}": v for k, v in self.evaluate(shard).items()}
        for old in self.buffer.add(it, shard):
            if not c.keep_shards:
                self.shard_path(old).unlink(missing_ok=True)
        n, nfull = len(shard["phase"]), int(shard["full"].sum())
        trained = self.train(c.steps_for(n))
        self.iteration += 1
        winners = np.asarray(raw["winner"])
        sp = getattr(self.source, "last_stats", {}) or {}
        dt = max(t1 - t0, 1e-9)
        stats = {"iteration": self.iteration, "games": int(len(winners)), "rows": n, "full_rows": nfull,
                 "buffer_rows": self.buffer.rows, "buffer_shards": len(self.buffer.shards),
                 "seat0_win": float(np.mean(winners == 0)), "capped": float(np.mean(raw["capped"])),
                 "turns_mean": float(np.mean(raw["turns"])), "rows_per_game": n / max(len(winners), 1),
                 "root_value_mean": float(np.mean(shard["root_value"])),
                 "selfplay_seconds": t1 - t0, "searches_per_second": n / dt,
                 "evals_per_second": float(sp.get("positions", 0)) / dt,
                 "batch_mean": float(sp.get("positions", 0)) / max(float(sp.get("forwards", 0)), 1.0),
                 **fresh, **trained, "seconds": time.time() - t0}
        self._append_metrics(stats)
        if c.checkpoint_every and self.iteration % c.checkpoint_every == 0:
            self.save()
        return stats

    def run(self) -> None:
        while self.iteration < self.config.iterations:
            s = self.step()
            if self.log:
                self.log(f"iter {s['iteration']:4d}  rows {s['rows']:6d} ({s['full_rows']} full)  "
                         f"fresh pol {s['fresh_policy']:.4f} kl {s['fresh_kl']:.4f} v {s['fresh_value']:.4f}  "
                         f"train pol {s['train_policy']:.4f} v {s['train_value']:.4f}  "
                         f"{s['searches_per_second']:.1f} searches/s  {s['seconds']:.0f}s")
        if self.config.checkpoint_every and self.iteration % self.config.checkpoint_every:
            self.save()

    # -- checkpoints
    def save(self) -> None:
        arrays = {f"net/{k}": v for k, v in M.state_dict(self.net).items()}
        arrays.update({f"opt/{k}": v for k, v in tree_flatten(self.optimizer.state)})
        meta = {"config": dataclasses.asdict(self.config), "graph_config": M._config_json(self.graph_cfg),
                "iteration": self.iteration, "shards": self.buffer.ids}
        mx.eval(list(arrays.values()))
        tmp = self.run_dir / "checkpoint.tmp.safetensors"
        mx.save_safetensors(str(tmp), arrays, {"meta": json.dumps(meta)})
        os.replace(tmp, self.checkpoint_path)
        self.export(self.run_dir / "export" / f"iter_{self.iteration:06d}.bin")

    def _read_checkpoint(self):
        if not self.checkpoint_path.exists():
            return None
        arrays, md = mx.load(str(self.checkpoint_path), return_metadata=True)
        return arrays, json.loads(md["meta"])

    def _load(self, arrays: dict, meta: dict) -> None:
        M.load_state_dict(self.net, {k[4:]: v for k, v in arrays.items() if k.startswith("net/")})
        self.optimizer.state = tree_unflatten([(k[4:], v) for k, v in arrays.items() if k.startswith("opt/")])
        self.iteration = int(meta["iteration"])
        for it in meta["shards"]:
            p = self.shard_path(it)
            if not p.exists():
                raise FileNotFoundError(f"resume: the buffer's shard {p} is missing")
            self.buffer.add(it, load_shard(p))
        mx.eval(self.net.parameters(), self.optimizer.state)

    # -- metrics
    def _append_metrics(self, stats: dict) -> None:
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps({k: (float(v) if isinstance(v, (np.floating, float)) else v)
                                for k, v in stats.items()}) + "\n")

    def _truncate_metrics(self, keep: int) -> None:
        if not self.metrics_path.exists():
            return
        lines = [ln for ln in self.metrics_path.read_text().splitlines() if ln.strip()]
        kept = [ln for ln in lines if json.loads(ln)["iteration"] <= keep]
        if len(kept) != len(lines):
            self.metrics_path.write_text("".join(ln + "\n" for ln in kept))


# What a checkpoint saved before a key existed ran with: resuming it needs these settings.
# (The Gumbel constants, tau and the like did not exist and do nothing under these.)
_LEGACY = {"values": "perseat", "chance": "sampled", "root": "puct", "setup_multiplier": 1,
           "policy_target": "visits", "value_lambda": 1.0, "anchor_coef": 0.0}
_LEGACY_UNUSED = ("gumbel_m", "gumbel_scale", "c_visit", "c_scale", "tau")


def _check_resume(config: AZConfig, saved: dict) -> None:
    now = dataclasses.asdict(config)
    saved = {**_LEGACY, **{k: now[k] for k in _LEGACY_UNUSED}, **saved}
    diff = {k: (saved.get(k), now[k]) for k in now if k not in _RESUME_FREE and saved.get(k) != now[k]}
    if diff:
        raise ValueError(f"config differs from the checkpoint's (saved, now): {diff}")
