"""PPO for the MLX GraphNet: loss, compiled update step, and a Trainer with exact resume.

    cfg = PPOConfig(...);  graph = GraphConfig(**PROPOSED_SIZES)
    trainer = PPOTrainer(cfg, run_dir, graph, source)     # resumes run_dir/checkpoint.safetensors
    trainer.run()                                         # until cfg.updates updates are done

source: callable(weights_path, opponents, n_games, seed) -> raw batch (rollout.py documents the
contract; rollout.adapt is the one place that reads it).

The update, per rollout of N decisions:
  1. GAE (rollout.gae) over each (game, seat) sequence in P(win) space: values are the behaviour
     net's P(win), the last reward of a sequence is its outcome (win 1 / loss 0 / draw
     cfg.draw_value) plus optional shaping rewards, gamma 1, lambda 0.95. Advantages are
     normalised over the whole rollout (cfg.normalize_adv).
  2. `epochs` passes, each a fresh permutation (stateless: seeded by (seed, update, epoch)) cut
     into minibatches of EXACTLY cfg.minibatch rows (the last one padded with copies of row 0 at
     weight 0, so the compiled step never retraces). One Adam step per minibatch.
  3. Loss per minibatch (weights w, W = sum w; all means are w-weighted over real rows):
        policy  = -mean min(r A, clip(r, 1-eps, 1+eps) A),  r = exp(logp - logp_behaviour)
        value   = mean BCE(value_logit, clip(R, 0, 1)),     R = A_unnormalised + V_behaviour
        loss    = policy + value_coef * value - ent_coef * mean entropy  [+ aux_coef * aux]
     The BCE target is the lambda-RETURN R = GAE advantage (before normalisation) + behaviour
     value, clipped to [0, 1]: it is a probability in P(win) space, so with lambda = 1, gamma = 1
     and no shaping it is exactly the game outcome (the Monte-Carlo target jvstokes uses).
     The value head is a logit; value_loss is BCE-with-logits.
     The entropy is the exact entropy of the two-part masked move distribution.
  4. The epoch loop stops early if an epoch's mean approx-KL exceeds cfg.target_kl (0 = off).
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
from catan_rl.mlx_net import convert, model as M, policy as P, rollout as R
from catan_rl.mlx_net.train import PolicyTables, aux_loss, guarded_update, set_compute_dtype


@dataclass(frozen=True)
class PPOConfig:
    seed: int = 0
    updates: int = 1000
    games_per_update: int = 2048     # rollout size; jvstokes: 4096 envs x 64 steps = 262,144 decisions
    # optimisation (jvstokes defaults)
    lr: float = 3e-4
    lr_final: float = 3e-5           # cosine target, used only if lr_decay_updates > 0
    lr_decay_updates: int = 0        # 0: constant lr
    epochs: int = 2
    minibatch: int = 16384
    clip: float = 0.2
    value_coef: float = 1.0
    ent_start: float = 0.01
    ent_end: float = 0.003
    ent_decay_updates: int = 3000
    max_grad_norm: float | None = 1.0
    target_kl: float = 0.03          # stop epochs once an epoch's mean approx-KL exceeds; 0: off
    aux_coef: float = 0.0            # aux losses off by default (need the aux targets in the batch)
    # advantage estimation
    gamma: float = 1.0
    lam: float = 0.95
    normalize_adv: bool = True
    draw_value: float = 0.0          # outcome of an action-capped draw (0 loss, 0.5 draw)
    shaping_coef: float = 0.25       # scales the batch's "reward"; annealed linearly to 0
    shaping_anneal_updates: int = 600
    # league
    pool_frac: float = 0.25          # share of games against pool snapshots (rest: mirror)
    pool_every: int = 20             # add a snapshot every k updates
    pool_max: int = 64
    pool_active: int = 4
    pool_refresh: int = 10
    # run
    checkpoint_every: int = 10
    feature_version: int = 0         # graphnet_export.write feature_version
    compile: bool = True
    compute_dtype: str = "float32"   # float16: half-precision network, float32 weights and loss

    def lr_at(self, update: int) -> float:
        if not self.lr_decay_updates:
            return self.lr
        f = min(update / self.lr_decay_updates, 1.0)
        return self.lr_final + 0.5 * (self.lr - self.lr_final) * (1 + math.cos(math.pi * f))

    def ent_at(self, update: int) -> float:
        f = min(update / self.ent_decay_updates, 1.0) if self.ent_decay_updates else 1.0
        return self.ent_start + (self.ent_end - self.ent_start) * f

    def shaping_at(self, update: int) -> float:
        if not self.shaping_anneal_updates:
            return 0.0
        return self.shaping_coef * max(0.0, 1.0 - update / self.shaping_anneal_updates)


# ---- loss and compiled step ----------------------------------------------------------------------

AUX_KEYS = R.AUX_KEYS


def ppo_loss(net, batch: dict, tables: PolicyTables, cfg: PPOConfig, aux: bool = False):
    """(total, metrics). batch (mx arrays, B rows): x, mask, phase, type, arg, logp (behaviour),
    adv (already normalised if wanted), vtarget (in [0, 1]), w (weights, 0 for padding rows),
    ent_coef (scalar), plus the aux targets if aux."""
    out = net.outputs(batch["x"], aux=aux)
    logp, ent = P.log_prob_entropy(out["logits"], batch["mask"], batch["phase"], batch["type"],
                                   batch["arg"], tables)
    w = batch["w"]
    denom = mx.maximum(w.sum(), 1.0)
    mean = lambda v: (w * v).sum() / denom  # noqa: E731
    log_ratio = logp - batch["logp"]
    ratio = mx.exp(log_ratio)
    adv = batch["adv"]
    surrogate = mx.minimum(ratio * adv, mx.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv)
    policy = -mean(surrogate)
    vt = mx.clip(batch["vtarget"], 0, 1).astype(out["value_logit"].dtype)
    value = mean(nn.losses.binary_cross_entropy(out["value_logit"], vt, with_logits=True,
                                                reduction="none"))
    entropy = mean(ent)
    total = policy + cfg.value_coef * value - batch["ent_coef"] * entropy
    metrics = {"policy": policy, "value": value, "entropy": entropy,
               "approx_kl": mean((ratio - 1) - log_ratio),
               "clip_frac": mean((mx.abs(ratio - 1) > cfg.clip).astype(mx.float32)),
               "ratio_mean": mean(ratio), "value_mean": mean(mx.sigmoid(out["value_logit"]))}
    if aux:
        a, parts = aux_loss(out, batch, w, {k: v for k, v in G.AUX_WEIGHTS.items()})
        total = total + cfg.aux_coef * a
        metrics["aux"] = a
    metrics["loss"] = total
    return total, metrics


def make_update(net, optimizer, tables: PolicyTables, cfg: PPOConfig, aux: bool = False):
    """update(batch) -> metrics (mx arrays, unevaluated). Compiled (if cfg.compile) with the
    net's and optimizer's state as implicit inputs and outputs. optimizer.state must exist
    (optimizer.init) and must not be REPLACED afterwards (mutate or load it first)."""
    half = net.compute_dtype is not None
    grad_fn = nn.value_and_grad(net, lambda m, b: ppo_loss(m, b, tables, cfg, aux))

    def update(batch):
        (_, metrics), grads = grad_fn(net, batch)
        if cfg.max_grad_norm is not None:
            grads, norm = optim.clip_grad_norm(grads, cfg.max_grad_norm)
            metrics["grad_norm"] = norm
        if half:
            metrics["skipped"] = guarded_update(net, optimizer, grads)
        else:
            optimizer.update(net, grads)
        return metrics

    if cfg.compile:
        state = [net.state, optimizer.state]
        update = partial(mx.compile, inputs=state, outputs=state)(update)
    return update


# ---- trainer -------------------------------------------------------------------------------------

_RESUME_FREE = {"updates", "checkpoint_every", "compile",   # may differ when resuming
                "games_per_update", "minibatch",         # throughput knobs, same objective
                "compute_dtype"}


class PPOTrainer:
    """Epoch/minibatch PPO over a rollout source, with checkpoints, C++ export, metrics.jsonl and
    a league snapshot pool. Run directory layout:

        checkpoint.safetensors   net + Adam state (+ json meta: config, graph config, update,
                                 numpy rng state, pool manifest); written atomically
        metrics.jsonl            one line per update
        export/current.bin       C++ weights of the net the NEXT rollout is played with
        export/ckpt_<u>.bin      C++ weights at each checkpoint update u
        pool/snap_<u>.bin|.safetensors   league snapshots (C++ and MLX formats)
    """

    def __init__(self, config: PPOConfig, run_dir, graph_cfg: G.GraphConfig | None, source,
                 net: M.GraphNet | None = None, tables: PolicyTables | None = None,
                 resume: bool = True, log=print):
        self.config, self.source, self.log = config, source, log
        self.run_dir = Path(run_dir)
        for sub in ("", "export", "pool"):
            (self.run_dir / sub).mkdir(parents=True, exist_ok=True)
        saved = self._read_checkpoint() if resume else None
        if saved is not None:
            meta = saved[1]
            graph_cfg = _graph_cfg_from_json(meta["graph_config"])
            _check_resume(config, meta["config"])
        if graph_cfg is None and net is None:
            raise ValueError("graph_cfg is required for a new run")
        self.net = net or M.GraphNet(graph_cfg, seed=config.seed)
        set_compute_dtype(self.net, config.compute_dtype)
        self.graph_cfg = self.net.cfg
        self.tables = tables or PolicyTables.from_engine(self.graph_cfg)
        self.aux = config.aux_coef > 0 and self.graph_cfg.aux_heads
        self.optimizer = optim.Adam(learning_rate=config.lr, bias_correction=True)
        self.optimizer.init(self.net.trainable_parameters())
        self.update_count = 0
        self.rng = np.random.default_rng([config.seed, 0xC0FFEE])
        self.pool: list[dict] = []
        self.active: list[int] = []
        if saved is not None:
            self._load(*saved)
        self._truncate_metrics(self.update_count)
        self._update_fn = make_update(self.net, self.optimizer, self.tables, config, self.aux)

    # -- paths
    @property
    def checkpoint_path(self) -> Path:
        return self.run_dir / "checkpoint.safetensors"

    @property
    def metrics_path(self) -> Path:
        return self.run_dir / "metrics.jsonl"

    # -- export
    def export(self, path: Path) -> str:
        """Writes the net in the C++ format (atomically); returns the path."""
        from catan_rl import graphnet_export
        tmp = path.with_name(path.name + ".tmp")
        graphnet_export.write(convert.mlx_to_torch(self.net), tmp, self.config.feature_version)
        os.replace(tmp, path)
        return str(path)

    # -- league
    def _winrate(self, e: dict) -> float:
        return (e["wins"] + 1.0) / (e["games"] + 2.0)           # learner win-rate, Laplace prior

    def _refresh_active(self) -> None:
        c = self.config
        if not self.pool:
            self.active = []
            return
        k = min(c.pool_active, len(self.pool))
        wts = np.array([(1 - self._winrate(e)) ** 2 + 1e-3 for e in self.pool])
        self.active = sorted(int(i) for i in self.rng.choice(len(self.pool), k, replace=False,
                                                             p=wts / wts.sum()))

    def _opponents(self, n_games: int) -> list[dict]:
        c = self.config
        if self.pool and (not self.active or self.update_count % c.pool_refresh == 0):
            self._refresh_active()
        if not self.active:
            return [{"kind": "mirror", "games": n_games}]
        n_pool = int(round(c.pool_frac * n_games))
        wts = np.array([(1 - self._winrate(self.pool[i])) ** 2 + 1e-3 for i in self.active])
        counts = self.rng.multinomial(n_pool, wts / wts.sum())
        opps = [{"kind": "mirror", "games": n_games - n_pool}]
        opps += [{"kind": "snapshot", "id": self.pool[i]["id"], "path": str(self.run_dir / self.pool[i]["bin"]),
                  "games": int(k)} for i, k in zip(self.active, counts) if k]
        return opps

    def _record_pool_results(self, opponents: list[dict], r: R.Rollout) -> None:
        by_id = {e["id"]: e for e in self.pool}
        for j, o in enumerate(opponents):
            if o["kind"] != "snapshot" or o["id"] not in by_id:
                continue
            g = np.flatnonzero(r.opponent == j)
            if len(g):
                perf = np.nanmean(np.where(np.isnan(r.outcomes[g]), np.nan, r.outcomes[g]), axis=1)
                by_id[o["id"]]["games"] += len(g)
                by_id[o["id"]]["wins"] += float(np.nansum(perf))

    def _add_snapshot(self) -> None:
        c, u = self.config, self.update_count
        stem = self.run_dir / "pool" / f"snap_{u:06d}"
        M.save(self.net, stem, {"update": u})
        self.export(stem.with_suffix(".bin"))
        self.pool.append({"id": u, "bin": f"pool/{stem.name}.bin", "games": 0, "wins": 0.0})  # relative to run_dir
        while len(self.pool) > c.pool_max:   # evict the snapshot the learner beats most (not the newest)
            old = max(self.pool[:-1], key=self._winrate)
            self.pool.remove(old)
            for ext in (".bin", ".safetensors", ".safetensors.json"):
                (self.run_dir / "pool" / f"snap_{old['id']:06d}{ext}").unlink(missing_ok=True)
            self.active = []

    # -- one update
    def step(self) -> dict:
        c = self.config
        t0 = time.time()
        weights = self.export(self.run_dir / "export" / "current.bin")
        opponents = self._opponents(c.games_per_update)
        raw = self.source(weights, opponents, c.games_per_update, rollout_seed(c.seed, self.update_count))
        t1 = time.time()
        rollout = R.adapt(raw, c.draw_value)
        self._record_pool_results(opponents, rollout)
        stats = self.optimize(rollout)
        self.update_count += 1
        if c.pool_every and self.update_count % c.pool_every == 0:
            self._add_snapshot()
        stats.update(update=self.update_count, rollout_seconds=t1 - t0, seconds=time.time() - t0,
                     samples_per_second=stats["n"] * stats["epochs_run"] / max(stats["optimize_seconds"], 1e-9))
        self._append_metrics(stats)
        if c.checkpoint_every and self.update_count % c.checkpoint_every == 0:
            self.save()
        return stats

    def prepare(self, r: R.Rollout) -> dict:
        """Rollout -> device arrays: adv (normalised if cfg says), vtarget, plus stats."""
        c = self.config
        seq, _ = R.sequence_ids(r.game, r.seat)
        shaping = r.reward * np.float32(c.shaping_at(self.update_count)) if r.has_reward else r.reward
        adv, ret = R.gae(r.value, shaping, r.terminal(), seq, r.step, c.gamma, c.lam)
        stats = {"n": r.n, "games": r.n_games,
                 "outcome_mean": float(np.nanmean(r.outcomes)),
                 "adv_std": float(adv.std()), "return_mean": float(ret.mean()),
                 "explained_variance": _explained_variance(ret, r.value)}
        return {"adv": R.normalise(adv) if c.normalize_adv else adv, "vtarget": np.clip(ret, 0, 1), "stats": stats}

    def optimize(self, r: R.Rollout) -> dict:
        c = self.config
        t0 = time.time()
        prep = self.prepare(r)
        n, bsz = r.n, c.minibatch
        if n == 0:
            raise ValueError("empty rollout")
        data = {"x": mx.array(r.x), "mask": mx.array(r.mask), "phase": mx.array(r.phase.astype(np.int32)),
                "type": mx.array(r.type.astype(np.int32)), "arg": mx.array(r.arg.astype(np.int32)),
                "logp": mx.array(r.logp), "adv": mx.array(prep["adv"]), "vtarget": mx.array(prep["vtarget"])}
        if self.net.compute_dtype is not None:       # what the net casts it to anyway, at half the size
            data["x"] = data["x"].astype(self.net.compute_dtype)
            mx.eval(data["x"])
        for k in AUX_KEYS if self.aux else ():
            data[k] = mx.array(r.extra[k])
        nb = -(-n // bsz)
        total = nb * bsz
        w_full = np.zeros(total, np.float32)
        w_full[:n] = 1.0
        self.optimizer.learning_rate = mx.array(c.lr_at(self.update_count), mx.float32)
        ent_coef = mx.array(c.ent_at(self.update_count), mx.float32)
        sums: dict[str, float] = {}
        epochs_run, epoch_kl = 0, 0.0
        for epoch in range(c.epochs):
            order = np.random.default_rng([c.seed, self.update_count, epoch]).permutation(n)
            order = np.concatenate([order, np.zeros(total - n, order.dtype)])   # padding: row 0
            acc: list[tuple[int, dict]] = []
            for i in range(nb):
                sl = slice(i * bsz, (i + 1) * bsz)
                idx = mx.array(order[sl].astype(np.int32))
                batch = {k: mx.take(v, idx, axis=0) for k, v in data.items()}
                batch["w"] = mx.array(w_full[sl])
                batch["ent_coef"] = ent_coef
                m = self._update_fn(batch)
                mx.eval(m, self.net.parameters(), self.optimizer.state)
                acc.append((int(w_full[sl].sum()), m))
            epochs_run += 1
            keys = acc[0][1].keys()
            epoch_means = {k: sum(float(m[k]) * cnt for cnt, m in acc) / n for k in keys}
            epoch_kl = epoch_means["approx_kl"]
            for k, v in epoch_means.items():
                sums[k] = sums.get(k, 0.0) + v
            if c.target_kl and epoch_kl > c.target_kl:
                break
        out = {k: v / epochs_run for k, v in sums.items()}
        out.update(prep["stats"], epochs_run=epochs_run, epoch_kl=epoch_kl, minibatches=nb,
                   lr=c.lr_at(self.update_count), ent_coef=c.ent_at(self.update_count),
                   shaping_coef=c.shaping_at(self.update_count),
                   optimize_seconds=time.time() - t0)
        return out

    def run(self) -> None:
        c = self.config
        while self.update_count < c.updates:
            s = self.step()
            if self.log:
                self.log(f"update {s['update']:5d}  outcome {s['outcome_mean']:.3f}  loss {s['loss']:.4f}  "
                         f"kl {s['approx_kl']:.4f}  clip {s['clip_frac']:.3f}  ent {s['entropy']:.3f}  "
                         f"v {s['value']:.4f}  {s['samples_per_second']:.0f} samples/s")
        self.save()

    # -- checkpoints
    def save(self) -> None:
        """checkpoint.safetensors (atomic), plus export/ckpt_<u>.bin for the C++ side."""
        arrays = {f"net/{k}": v for k, v in M.state_dict(self.net).items()}
        arrays.update({f"opt/{k}": v for k, v in tree_flatten(self.optimizer.state)})
        meta = {"config": dataclasses.asdict(self.config), "graph_config": M._config_json(self.graph_cfg),
                "update": self.update_count, "rng": self.rng.bit_generator.state, "pool": self.pool,
                "active": self.active}
        mx.eval(list(arrays.values()))
        tmp = self.run_dir / "checkpoint.tmp.safetensors"
        mx.save_safetensors(str(tmp), arrays, {"meta": json.dumps(meta)})
        os.replace(tmp, self.checkpoint_path)
        self.export(self.run_dir / "export" / f"ckpt_{self.update_count:06d}.bin")

    def _read_checkpoint(self):
        if not self.checkpoint_path.exists():
            return None
        arrays, md = mx.load(str(self.checkpoint_path), return_metadata=True)
        return arrays, json.loads(md["meta"])

    def _load(self, arrays: dict, meta: dict) -> None:
        M.load_state_dict(self.net, {k[4:]: v for k, v in arrays.items() if k.startswith("net/")})
        opt = tree_unflatten([(k[4:], v) for k, v in arrays.items() if k.startswith("opt/")])
        # keep the state dict object (the compiled step captures it): copy leaves in
        self.optimizer.state = opt
        self.update_count = int(meta["update"])
        self.rng.bit_generator.state = meta["rng"]
        self.pool, self.active = meta["pool"], meta["active"]
        mx.eval(self.net.parameters(), self.optimizer.state)

    # -- metrics
    def _append_metrics(self, stats: dict) -> None:
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps({k: (float(v) if isinstance(v, (np.floating, float)) else v)
                                for k, v in stats.items()}) + "\n")

    def _truncate_metrics(self, keep: int) -> None:
        """Drop lines of updates a crashed run logged after its last checkpoint."""
        if not self.metrics_path.exists():
            return
        lines = [ln for ln in self.metrics_path.read_text().splitlines() if ln.strip()]
        kept = [ln for ln in lines if json.loads(ln)["update"] <= keep]
        if len(kept) != len(lines):
            self.metrics_path.write_text("".join(ln + "\n" for ln in kept))


def rollout_seed(seed: int, update: int) -> int:
    return (seed * 1_000_003 + update) % (2 ** 31)


def _explained_variance(ret: np.ndarray, value: np.ndarray) -> float:
    var = float(np.var(ret))
    return float("nan") if var < 1e-12 else float(1 - np.var(ret - value) / var)


def _graph_cfg_from_json(d: dict) -> G.GraphConfig:
    d = dict(d)
    d["turn_bins"] = tuple(d["turn_bins"])
    d["mask_sections"] = tuple(tuple(s) for s in d["mask_sections"])
    return G.GraphConfig(**d)


def _check_resume(config: PPOConfig, saved: dict) -> None:
    now = dataclasses.asdict(config)
    diff = {k: (saved.get(k), now[k]) for k in now if k not in _RESUME_FREE and saved.get(k) != now[k]}
    if diff:
        raise ValueError(f"config differs from the checkpoint's (saved, now): {diff}")
