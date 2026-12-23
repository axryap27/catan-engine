"""AlphaZero-style expert iteration for the MLX GraphNet: C++ search self-play -> replay buffer ->
distil the search into the net -> export -> repeat.

    cfg = AZConfig(...)
    trainer = AZTrainer(cfg, run_dir, source=CppAZSource(threads=12),
                        init="runs/1v1/ppo1/checkpoint.safetensors")
    trainer.run()                    # until cfg.iterations iterations are done; resumable

One iteration:
  1. export/current.bin <- the net; `source` plays cfg.games games of search self-play with it
     in C++ (ce.graph_az_selfplay, selfplay/az.h): every decision with a choice is searched,
     a FULL search (cfg.sims simulations, root Dirichlet noise) with probability
     cfg.full_fraction, else a FAST one (cfg.fast_sims, no noise): playout cap randomization.
     Moves are drawn from visits ** (1 / cfg.temperature) while the turn is below
     cfg.temperature_turns (the setup is turn 0), then the most visited.
  2. The rows become a shard (data/shard_<it>.npz) in a replay buffer of the most recent shards
     holding at most cfg.buffer_rows rows (the newest shard always kept whole).
  3. steps = ceil(cfg.sample_reuse * new rows / cfg.minibatch) Adam steps on minibatches drawn
     uniformly from the buffer (so each row is used about sample_reuse times over its life):
        policy = sum_i f_i CE_i / sum_i f_i,   f_i = 1 for full-search rows (fast rows give no
                 policy target), CE = the two-part cross-entropy to the visit distribution
                 (train.policy_cross_entropy: -sum_t pi(t) log P(t) - sum_t pi(t) sum_a
                 pi(a|t) log P(a|t), the same factorisation as the policy)
        value  = sum_i u_i BCE(value_logit_i, z_i) / sum_i u_i, u_i = 1 for every row (only full
                 rows without cfg.fast_value), z_i = (1 - value_mix) * outcome_i + value_mix *
                 root_value_i, outcome = 1 if the row's seat won, 0 if it lost, cfg.draw_value
                 if a cap ended the game
        loss   = policy_coef * policy + value_coef * value
  4. metrics.jsonl gets one line (self-play stats; the fresh shard's losses BEFORE training on
     it, an honest held-out measure; the training means); checkpoint.safetensors (net + Adam +
     meta: config, graph config, iteration, the buffer's shard ids) every cfg.checkpoint_every
     iterations, with export/iter_<it>.bin. A restarted run resumes from the checkpoint and its
     shards; iteration k's self-play seed and minibatch draws are functions of (cfg.seed, k).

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
    games: int = 256                 # self-play games per iteration
    # search (selfplay/az.h)
    sims: int = 200                  # full searches
    fast_sims: int = 32              # fast searches (0: every search full)
    full_fraction: float = 0.25      # P(full search)
    dets: int = 8                    # determinizations
    c_puct: float = 0.05
    root_noise: float = 0.25         # Dirichlet share at the root of full searches
    root_alpha: float = 0.3
    temperature: float = 1.0
    temperature_turns: int = 8       # moves drawn from the visits while turn < this (setup = 0)
    opponents: str = "network"       # search's opponent model: network (max^n) or policy
    values: str = "auto"             # leaf values: zerosum, perseat, auto (zerosum in 1v1)
    chance: str = "auto"             # chance outcomes: exact, sampled, auto (exact in 1v1)
    # replay buffer and optimisation
    buffer_rows: int = 250_000       # ~1.8 GB at fp16 inputs
    sample_reuse: float = 3.0        # expected uses of a row over its life in the buffer
    minibatch: int = 1024
    lr: float = 1e-4
    policy_coef: float = 1.0
    value_coef: float = 1.0
    fast_value: bool = True          # fast-search rows train the value head too
    value_mix: float = 0.0           # weight of the root search value in the value target
    draw_value: float = 0.0          # outcome of a capped game
    max_grad_norm: float = 1.0       # 0: no clipping
    # run
    checkpoint_every: int = 1
    keep_shards: bool = False        # keep shards that fell out of the buffer on disk
    feature_version: int = 0         # graphnet_export feature_version (0: the engine's)
    compile: bool = True

    def steps_for(self, new_rows: int) -> int:
        return max(1, math.ceil(self.sample_reuse * new_rows / self.minibatch))


_RESUME_FREE = {"iterations", "checkpoint_every", "compile", "keep_shards"}


# ---- self-play source ----------------------------------------------------------------------------

def board_seed(seed: int) -> int:
    return int(np.random.SeedSequence([int(seed), 0xA2E0]).generate_state(1, np.uint64)[0] >> 2) + 1


def selfplay_seed(seed: int, iteration: int) -> int:
    return (seed * 1_000_003 + iteration * 7919 + 17) % (2 ** 31)


class CppAZSource:
    """source(weights_path, n_games, seed, cfg) -> ce.graph_az_selfplay's dict (x as fp16)."""

    def __init__(self, threads: int | None = None, batch: int = 16, backend: str = "blas",
                 variant: str = "dcog1v1"):
        from catan_rl.engine import ce
        self.ce = ce
        self.threads = threads or os.cpu_count() or 1
        self.batch = batch
        self.backend = backend if backend != "blas" or ce.GraphNet.blas_available() else "portable"
        self.variant = variant
        self.last_stats: dict = {}
        if self.backend == "blas":
            ce.GraphNet.blas_single_threaded()

    def __call__(self, weights_path: str, n_games: int, seed: int, cfg: AZConfig) -> dict:
        ce = self.ce
        net = ce.GraphNet(Path(weights_path).read_bytes())
        net.set_backend(self.backend)
        raw = ce.graph_az_selfplay(
            net, int(n_games), first_seed=board_seed(seed), seed=int(seed), threads=self.threads,
            batch=self.batch, simulations=cfg.sims, fast_simulations=cfg.fast_sims,
            full_fraction=cfg.full_fraction, determinizations=cfg.dets, c_puct=cfg.c_puct,
            root_noise=cfg.root_noise, root_alpha=cfg.root_alpha, temperature=cfg.temperature,
            temperature_turns=cfg.temperature_turns, opponents=cfg.opponents, half=True,
            variant=self.variant, values=cfg.values, chance=cfg.chance)
        self.last_stats = raw.pop("stats")
        return raw


# ---- targets and the replay buffer ---------------------------------------------------------------

SHARD_KEYS = ("x", "mask", "target", "phase", "full", "outcome", "root_value", "seat", "turn")


def outcomes(raw: dict, draw_value: float) -> np.ndarray:
    """(N,) float32: 1 if the row's seat won its game, 0 if it lost, draw_value if a cap ended it."""
    game = raw["game"].astype(np.int64)
    winner = np.asarray(raw["winner"]).astype(np.int64)[game]
    seat = raw["seat"].astype(np.int64)
    out = (winner == seat).astype(np.float32)
    out[winner < 0] = draw_value
    return out


def make_shard(raw: dict, draw_value: float) -> dict:
    """The rows of one self-play batch as the buffer stores them."""
    return {"x": np.asarray(raw["x"]).astype(np.float16, copy=False),
            "mask": np.asarray(raw["mask"]).astype(np.uint8, copy=False),
            "target": np.asarray(raw["target"]).astype(np.float16),
            "phase": np.asarray(raw["phase"]).astype(np.uint8),
            "full": np.asarray(raw["full"]).astype(np.uint8),
            "outcome": outcomes(raw, draw_value),
            "root_value": np.nan_to_num(np.asarray(raw["root_value"], np.float32), nan=0.5),
            "seat": np.asarray(raw["seat"]).astype(np.uint8),
            "turn": np.asarray(raw["turn"]).astype(np.int32)}


def value_targets(rows: dict, value_mix: float) -> np.ndarray:
    return ((1 - value_mix) * rows["outcome"] + value_mix * rows["root_value"]).astype(np.float32)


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
    with np.load(path) as f:
        return {k: f[k] for k in SHARD_KEYS}


# ---- loss and the compiled step ------------------------------------------------------------------

def az_loss(net, batch: dict, tables: PolicyTables, cfg: AZConfig):
    """(total, metrics). batch: x, mask, phase (int), target (float), vtarget, pw (policy row
    weights: the full-search rows), vw (value row weights)."""
    out = net.outputs(batch["x"], aux=False)
    ce, ent = policy_cross_entropy(out["logits"], batch["mask"], batch["phase"], batch["target"], tables)
    pw, vw = batch["pw"], batch["vw"]
    pden, vden = mx.maximum(pw.sum(), 1.0), mx.maximum(vw.sum(), 1.0)
    policy = (pw * ce).sum() / pden
    vt = batch["vtarget"]
    bce = nn.losses.binary_cross_entropy(out["value_logit"], vt, with_logits=True, reduction="none")
    value = (vw * bce).sum() / vden
    total = cfg.policy_coef * policy + cfg.value_coef * value
    p = mx.sigmoid(out["value_logit"])
    metrics = {"policy": policy, "kl": (pw * (ce - ent)).sum() / pden, "value": value,
               "value_mse": (vw * (p - vt) ** 2).sum() / vden,
               "target_entropy": (pw * ent).sum() / pden, "loss": total}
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
    rows = {k: arrays[k][idx] for k in ("outcome", "root_value")}
    return {"x": mx.array(arrays["x"][idx]).astype(mx.float32), "mask": mx.array(arrays["mask"][idx]),
            "phase": mx.array(arrays["phase"][idx].astype(np.int32)),
            "target": mx.array(arrays["target"][idx]).astype(mx.float32),
            "vtarget": mx.array(value_targets(rows, cfg.value_mix)),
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
        for lo in range(0, len(idx), 2048):
            part = idx[lo:lo + 2048]
            b = to_batch(arrays, part, self.config)
            _, m = az_loss(self.net, b, self.tables, self.config)
            pw, vw = float(b["pw"].sum()), float(b["vw"].sum())
            for k, v in m.items():   # undo the per-chunk means, re-weight by the chunk's rows
                w = vw if k in ("value", "value_mse") else pw
                sums[k] = sums.get(k, 0.0) + float(v) * max(w, 0.0)
        out = {k: v / (nval if k in ("value", "value_mse") else nfull) for k, v in sums.items()}
        out["loss"] = self.config.policy_coef * out["policy"] + self.config.value_coef * out["value"]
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
        raw = self.source(weights, c.games, selfplay_seed(c.seed, it), c)
        t1 = time.time()
        shard = make_shard(raw, c.draw_value)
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
_LEGACY = {"values": "perseat", "chance": "sampled"}


def _check_resume(config: AZConfig, saved: dict) -> None:
    now = dataclasses.asdict(config)
    saved = {**_LEGACY, **saved}
    diff = {k: (saved.get(k), now[k]) for k in now if k not in _RESUME_FREE and saved.get(k) != now[k]}
    if diff:
        raise ValueError(f"config differs from the checkpoint's (saved, now): {diff}")
