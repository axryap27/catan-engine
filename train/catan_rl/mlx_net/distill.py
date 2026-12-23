"""Distillation of a teacher (the jvstokes/catan net, labelled by tools/distill_label.py) into the
MLX GraphNet.

    cfg = DistillConfig(...)
    t = DistillTrainer(cfg, run_dir, data_dir, init="runs/1v1/ppo2/checkpoint.safetensors")
    t.run()                                  # resumable: run_dir/checkpoint.safetensors

Data: data_dir/<shard>/ with x.npy (fp16 encode_graph), mask.npy (engine layout), target.npy
(two-part teacher policy), tvalue.npy, outcome.npy, game.npy, meta.json (feature_version, chunk)
... as tools/distill_label.py writes them. Shards are memory-mapped; training reads groups of
cfg.shards_in_memory shards at a time into RAM, shuffled, so memory is bounded whatever the
dataset size.

Split: a row is held out iff hash(chunk, game) % cfg.holdout == 0 (whole games, never a game in
both). Validation = up to cfg.val_rows held-out rows (a fixed random subset), evaluated every
cfg.eval_every steps.

Loss per row:
    policy = KL(teacher || student) on the two-part distribution
             (train.policy_cross_entropy: CE - target entropy, i.e. KL over types plus the
             type-weighted KL of the argument)
    value  = BCE(value_logit, (1 - value_mix) * z + value_mix * teacher P(win)),
             z = 1 won / 0 lost / draw_value for capped games
    loss   = policy_coef * policy + value_coef * value
Adam, linear warmup then cosine decay to lr * lr_min_frac over epochs * steps_per_epoch steps,
grad-norm clip. Deterministic: the shard order of epoch e and the rows' order in a group are
functions of (seed, e, group); a resumed run skips exactly the steps already taken.

Run dir: checkpoint.safetensors (net + Adam + meta: config, graph config, step), metrics.jsonl
(a line every cfg.log_every steps plus val lines), export/step_<n>.bin and export/latest.bin
(C++ GraphNet, graphnet_export) at checkpoints.

Feature versions: the shards record feature_version and the encoder's input width. A net
initialised from a checkpoint with fewer input columns is widened (widen_inputs): new columns
get zero weights (appended at the end of each block, or placed by an explicit column map), so the
widened net computes exactly the old function before training. A version 1 net on version 2 data
gets version 1 -> 2's map (convert_v1; graph_versions.py).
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

from catan_rl import graph_versions, graphnet as G
from catan_rl.mlx_net import convert, model as M
from catan_rl.mlx_net.train import PolicyTables, policy_cross_entropy


@dataclass(frozen=True)
class DistillConfig:
    seed: int = 0
    epochs: float = 2.0
    minibatch: int = 1024
    lr: float = 3e-4
    lr_min_frac: float = 0.05
    warmup: int = 200
    policy_coef: float = 1.0
    value_coef: float = 1.0
    value_mix: float = 0.5           # weight of the teacher's value in the value target
    draw_value: float = 0.0          # z of a capped game
    max_grad_norm: float = 1.0
    holdout: int = 50                # 1 game in `holdout` is held out
    val_rows: int = 16384
    eval_every: int = 500
    log_every: int = 50
    checkpoint_every: int = 1000
    shards_in_memory: int = 8
    feature_version: int = 0         # export's feature_version (0: the shards')
    compile: bool = True


_RESUME_FREE = {"epochs", "eval_every", "log_every", "checkpoint_every", "compile", "val_rows"}


# ---- data ------------------------------------------------------------------------------------

def held_out(chunk: int, game: np.ndarray, holdout: int) -> np.ndarray:
    if holdout <= 0:
        return np.zeros(len(game), bool)
    salt = np.uint64((int(chunk) * 0xBF58476D1CE4E5B9 + 0x632BE59BD9B4E019) & (2 ** 64 - 1))
    with np.errstate(over="ignore"):
        key = np.asarray(game, np.uint64) * np.uint64(0x9E3779B97F4A7C15) + salt
        key ^= key >> np.uint64(29)
        key *= np.uint64(0x94D049BB133111EB)
        key ^= key >> np.uint64(32)
    return (key % np.uint64(holdout)) == 0


class Shards:
    """The shard directories of a dataset (memory-mapped), with the train / held-out split."""

    KEYS = ("x", "mask", "target", "tvalue", "outcome", "phase")

    def __init__(self, data_dir, holdout: int):
        self.dirs = sorted(p for p in Path(data_dir).iterdir()
                           if p.is_dir() and not p.name.endswith(".tmp") and (p / "meta.json").exists()
                           and (p / "x.npy").exists())
        if not self.dirs:
            raise FileNotFoundError(f"no shards in {data_dir}")
        self.meta = [json.loads((p / "meta.json").read_text()) for p in self.dirs]
        fv = {m["feature_version"] for m in self.meta}
        widths = {m["encode_input"] for m in self.meta}
        if len(fv) != 1 or len(widths) != 1:
            raise ValueError(f"shards mix feature versions {fv} / input widths {widths}")
        self.feature_version, self.input_width = fv.pop(), widths.pop()
        self.mask_sections = self.meta[0]["mask_sections"]
        self.val_masks = []
        for p, m in zip(self.dirs, self.meta):
            game = np.load(p / "game.npy")
            self.val_masks.append(held_out(int(m.get("chunk", 0)), game, holdout))
        self.train_rows = [int((~v).sum()) for v in self.val_masks]

    def load(self, i: int, rows: np.ndarray | None = None) -> dict:
        p = self.dirs[i]
        out = {}
        for k in self.KEYS:
            a = np.load(p / f"{k}.npy", mmap_mode="r")
            out[k] = np.ascontiguousarray(a if rows is None else a[rows])
        return out

    def train_part(self, i: int) -> dict:
        return self.load(i, np.flatnonzero(~self.val_masks[i]))

    def validation(self, n: int, seed: int) -> dict:
        idx = [(i, np.flatnonzero(v)) for i, v in enumerate(self.val_masks)]
        total = sum(len(r) for _, r in idx)
        if total == 0:
            return {}
        rng = np.random.default_rng([seed, 0x7A1])
        take = min(n, total)
        flat = np.sort(rng.choice(total, take, replace=False))
        parts, at = [], 0
        for i, r in idx:
            sel = flat[(flat >= at) & (flat < at + len(r))] - at
            if len(sel):
                parts.append(self.load(i, r[sel]))
            at += len(r)
        return {k: np.concatenate([p[k] for p in parts]) for k in self.KEYS}


def column_map(engine_sections: dict, net_sections) -> np.ndarray:
    """(engine mask size,) column of each engine mask entry in the net's layout, -1 = none."""
    size = sum(v[1] for v in engine_sections.values())
    out = np.full(size, -1, np.int64)
    net = {n: (s, k) for n, s, k in net_sections}
    for name, (s, k) in engine_sections.items():
        if name in net:
            ns, nk = net[name]
            m = min(k, nk)
            out[s:s + m] = np.arange(ns, ns + m)
    return out


# ---- widening --------------------------------------------------------------------------------

_EMB = {"corner_features": "emb_c", "edge_features": "emb_e", "tile_features": "emb_t",
        "global_features": "emb_g.0"}


def widen_inputs(net: M.GraphNet, sizes: dict, maps: dict | None = None) -> M.GraphNet:
    """A copy of `net` whose input blocks have `sizes` (GraphConfig keywords) features: the
    first-layer weights of an added column are zero, so the output is unchanged on the old
    columns. maps[name] (optional): for each new column the old column it takes (-1: new);
    default old columns first, new ones appended."""
    maps = maps or {}
    cfg = dataclasses.replace(net.cfg, **{k: int(v) for k, v in sizes.items()})
    wide = M.GraphNet(cfg)
    sd = M.state_dict(net)
    for key, layer in _EMB.items():
        old, new = getattr(net.cfg, key), getattr(cfg, key)
        if new == old and key not in maps:
            continue
        if new < old and key not in maps:
            raise ValueError(f"{key}: cannot narrow {old} -> {new} without a column map")
        m = np.asarray(maps.get(key, list(range(old)) + [-1] * (new - old)), np.int64)
        if len(m) != new:
            raise ValueError(f"{key}: column map has {len(m)} entries, want {new}")
        w = np.array(sd[layer + ".weight"], np.float32)        # (out, old)
        nw = np.zeros((w.shape[0], new), np.float32)
        nw[:, m >= 0] = w[:, m[m >= 0]]
        sd[layer + ".weight"] = mx.array(nw)
    M.load_state_dict(wide, sd)
    return wide


def convert_v1(net: M.GraphNet) -> M.GraphNet:
    """A net of version 1 graph features as one of version 2 (graph_versions.py), with the same
    outputs on every position."""
    if not graph_versions.is_v1(net.cfg):
        raise ValueError(f"not a version 1 net: {net.cfg.global_features} global features")
    wide = widen_inputs(net, graph_versions.V2_SIZES,
                        {"global_features": graph_versions.v1_global_columns()})
    w = np.array(wide.emb_g[0].weight, np.float32)
    graph_versions.fix_setup_roller(w)
    wide.emb_g[0].weight = mx.array(w)
    return wide


# ---- loss ------------------------------------------------------------------------------------

def distill_loss(net, batch: dict, tables: PolicyTables, cfg: DistillConfig):
    out = net.outputs(batch["x"], aux=False)
    ce, ent = policy_cross_entropy(out["logits"], batch["mask"], batch["phase"], batch["target"], tables)
    kl = (ce - ent).mean()
    vt = batch["vtarget"]
    value = nn.losses.binary_cross_entropy(out["value_logit"], vt, with_logits=True, reduction="mean")
    total = cfg.policy_coef * kl + cfg.value_coef * value
    p = mx.sigmoid(out["value_logit"])
    return total, {"kl": kl, "value": value, "value_mse": ((p - vt) ** 2).mean(),
                   "value_mse_z": ((p - batch["z"]) ** 2).mean(), "loss": total}


def make_step(net, optimizer, tables, cfg: DistillConfig):
    grad_fn = nn.value_and_grad(net, lambda m, b: distill_loss(m, b, tables, cfg))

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


def z_of(outcome: np.ndarray, draw_value: float) -> np.ndarray:
    z = outcome.astype(np.float32)
    z[outcome < 0] = draw_value
    return z


def to_batch(rows: dict, idx, cfg: DistillConfig, cols: np.ndarray | None, mask_size: int) -> dict:
    mask, target = rows["mask"][idx], rows["target"][idx]
    if cols is not None:
        b = len(mask)
        m2 = np.zeros((b, mask_size), np.uint8)
        t2 = np.zeros((b, mask_size), np.float32)
        ok = cols >= 0
        m2[:, cols[ok]] = mask[:, ok]
        t2[:, cols[ok]] = target[:, ok]
        mask, target = m2, t2
    z = z_of(rows["outcome"][idx], cfg.draw_value)
    tv = rows["tvalue"][idx].astype(np.float32)
    return {"x": mx.array(rows["x"][idx]).astype(mx.float32), "mask": mx.array(mask),
            "phase": mx.array(rows["phase"][idx].astype(np.int32)),
            "target": mx.array(target.astype(np.float32)),
            "vtarget": mx.array(((1 - cfg.value_mix) * z + cfg.value_mix * tv).astype(np.float32)),
            "z": mx.array(z)}


# ---- trainer ---------------------------------------------------------------------------------

def _graph_cfg_from_json(d: dict) -> G.GraphConfig:
    d = dict(d)
    d["turn_bins"] = tuple(d["turn_bins"])
    d["mask_sections"] = tuple(tuple(s) for s in d["mask_sections"])
    return G.GraphConfig(**d)


class DistillTrainer:
    def __init__(self, config: DistillConfig, run_dir, data_dir, init=None,
                 graph_cfg: G.GraphConfig | None = None, column_maps: dict | None = None,
                 tables: PolicyTables | None = None, log=print):
        from catan_rl.mlx_net.az import load_init
        self.config, self.log = config, log
        self.run_dir = Path(run_dir)
        (self.run_dir / "export").mkdir(parents=True, exist_ok=True)
        self.data = Shards(data_dir, config.holdout)
        saved = self._read_checkpoint()
        if saved is not None:
            _check_resume(config, saved[1]["config"])
            self.net = M.GraphNet(_graph_cfg_from_json(saved[1]["graph_config"]))
        elif init is not None:
            self.net = load_init(init)
        elif graph_cfg is not None:
            self.net = M.GraphNet(graph_cfg, seed=config.seed)
        else:
            raise ValueError("a new run needs init (a checkpoint) or graph_cfg")
        if self.net.cfg.flat_size != self.data.input_width:
            if saved is not None:
                raise ValueError("checkpoint input width differs from the data's")
            from catan_rl.engine import ce
            sizes = dict(ce.GRAPH_SIZES)
            flat = (54 * sizes["corner_features"] + 72 * sizes["edge_features"]
                    + 19 * sizes["tile_features"] + sizes["global_features"])
            if flat != self.data.input_width:
                raise ValueError(f"data input width {self.data.input_width} matches neither the net "
                                 f"({self.net.cfg.flat_size}) nor this engine's encoder ({flat})")
            if (column_maps is None and graph_versions.is_v1(self.net.cfg)
                    and sizes == graph_versions.V2_SIZES):
                log("converting the net from version 1 graph features to version 2")
                self.net = convert_v1(self.net)
            else:
                log(f"widening the net's inputs to {sizes}")
                self.net = widen_inputs(self.net, sizes, column_maps)
        self.graph_cfg = self.net.cfg
        self.tables = tables or PolicyTables.from_engine(self.graph_cfg)
        eng = {k: tuple(v) for k, v in self.data.mask_sections.items()}
        same = [(n, s, k) for n, (s, k) in eng.items()] == list(self.graph_cfg.mask_sections)
        self.cols = None if same else column_map(eng, self.graph_cfg.mask_sections)
        self.optimizer = optim.Adam(learning_rate=config.lr, bias_correction=True)
        self.optimizer.init(self.net.trainable_parameters())
        self.step_count = 0
        if saved is not None:
            self._load(*saved)
        self._truncate_metrics(self.step_count)
        self._step = make_step(self.net, self.optimizer, self.tables, config)
        self.val = self.data.validation(config.val_rows, config.seed)
        self.steps_per_epoch = sum(self.data.train_rows) // config.minibatch
        self.total_steps = max(1, int(math.ceil(config.epochs * self.steps_per_epoch)))

    # -- paths
    @property
    def checkpoint_path(self) -> Path:
        return self.run_dir / "checkpoint.safetensors"

    @property
    def metrics_path(self) -> Path:
        return self.run_dir / "metrics.jsonl"

    def lr_at(self, step: int) -> float:
        c = self.config
        if step < c.warmup:
            return c.lr * (step + 1) / c.warmup
        frac = min(1.0, (step - c.warmup) / max(1, self.total_steps - c.warmup))
        return c.lr * (c.lr_min_frac + (1 - c.lr_min_frac) * 0.5 * (1 + math.cos(math.pi * frac)))

    def feature_version(self) -> int:
        return self.config.feature_version or int(self.data.feature_version)

    def export(self, path: Path) -> str:
        from catan_rl import graphnet_export
        tmp = path.with_name(path.name + ".tmp")
        graphnet_export.write(convert.mlx_to_torch(self.net), tmp, self.feature_version())
        os.replace(tmp, path)
        return str(path)

    # -- the schedule: (epoch, group) -> minibatches
    def _groups(self, epoch: int):
        c = self.config
        order = np.random.default_rng([c.seed, epoch, 0x5D]).permutation(len(self.data.dirs))
        k = max(1, c.shards_in_memory)
        return [order[i:i + k] for i in range(0, len(order), k)]

    def _batches(self):
        """Yields (step, rows, idx) from the run's current step on."""
        c = self.config
        step = 0
        epoch = 0
        while True:
            for gi, group in enumerate(self._groups(epoch)):
                n = sum(self.data.train_rows[i] for i in group)
                nb = n // c.minibatch
                if step + nb <= self.step_count:
                    step += nb
                    continue
                rows = [self.data.train_part(int(i)) for i in group]
                rows = {k: np.concatenate([r[k] for r in rows]) for k in Shards.KEYS}
                perm = np.random.default_rng([c.seed, epoch, gi, 0x51]).permutation(n)
                for b in range(nb):
                    if step >= self.step_count:
                        yield step, rows, np.sort(perm[b * c.minibatch:(b + 1) * c.minibatch])
                    step += 1
                del rows
            epoch += 1

    def evaluate(self, rows: dict | None = None, chunk: int = 2048) -> dict:
        rows = self.val if rows is None else rows
        n = len(rows.get("phase", []))
        if not n:
            return {}
        sums: dict[str, float] = {}
        agree = 0.0
        for lo in range(0, n, chunk):
            idx = np.arange(lo, min(n, lo + chunk))
            b = to_batch(rows, idx, self.config, self.cols, self.graph_cfg.mask_size)
            _, m = distill_loss(self.net, b, self.tables, self.config)
            for k, v in m.items():
                sums[k] = sums.get(k, 0.0) + float(v) * len(idx)
            # top-1 agreement of the type choice (cheap diagnostic)
            lg = self.net.outputs(b["x"], aux=False)["logits"]
            nt = self.tables.num_types
            masked = mx.where(b["mask"][:, :nt].astype(mx.bool_), lg[:, :nt], -1e9)
            agree += float((mx.argmax(masked, 1) == mx.argmax(b["target"][:, :nt], 1)).sum())
        out = {k: v / n for k, v in sums.items()}
        out["type_top1"] = agree / n
        return out

    def run(self, max_steps: int | None = None) -> dict:
        c = self.config
        end = self.total_steps if max_steps is None else min(self.total_steps, self.step_count + max_steps)
        sums: dict[str, float] = {}
        cnt = 0
        t0 = time.time()
        last = {}
        if self.step_count == 0 and self.val:
            last = {"step": 0, **{f"val_{k}": v for k, v in self.evaluate().items()}}
            self._append_metrics(last)
            self.log(f"step 0  val kl {last['val_kl']:.4f} value {last['val_value']:.4f}")
        if self.step_count >= end:
            return last
        for step, rows, idx in self._batches():
            self.optimizer.learning_rate = mx.array(self.lr_at(step), mx.float32)
            m = self._step(to_batch(rows, idx, c, self.cols, self.graph_cfg.mask_size))
            mx.eval(m, self.net.parameters(), self.optimizer.state)
            for k, v in m.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            cnt += 1
            self.step_count = step + 1
            s = self.step_count
            if s % c.log_every == 0 or s == end:
                dt = time.time() - t0
                line = {"step": s, "epoch": s / max(1, self.steps_per_epoch), "lr": self.lr_at(step),
                        **{f"train_{k}": v / cnt for k, v in sums.items()},
                        "rows_per_s": cnt * c.minibatch / max(dt, 1e-9)}
                if s % c.eval_every == 0 or s == end:
                    line.update({f"val_{k}": v for k, v in self.evaluate().items()})
                self._append_metrics(line)
                last = line
                self.log(f"step {s}/{end}  kl {line['train_kl']:.4f} v {line['train_value']:.4f}"
                         + (f"  val kl {line['val_kl']:.4f} v {line['val_value']:.4f}"
                            if "val_kl" in line else "")
                         + f"  {line['rows_per_s']:.0f} rows/s")
                sums, cnt, t0 = {}, 0, time.time()
            if c.checkpoint_every and s % c.checkpoint_every == 0:
                self.save()
            if s >= end:
                break
        self.save()
        return last

    # -- checkpoints
    def save(self) -> None:
        arrays = {f"net/{k}": v for k, v in M.state_dict(self.net).items()}
        arrays.update({f"opt/{k}": v for k, v in tree_flatten(self.optimizer.state)})
        meta = {"config": dataclasses.asdict(self.config), "graph_config": M._config_json(self.graph_cfg),
                "step": self.step_count, "feature_version": self.feature_version()}
        mx.eval(list(arrays.values()))
        tmp = self.run_dir / "checkpoint.tmp.safetensors"
        mx.save_safetensors(str(tmp), arrays, {"meta": json.dumps(meta)})
        os.replace(tmp, self.checkpoint_path)
        self.export(self.run_dir / "export" / f"step_{self.step_count:07d}.bin")
        self.export(self.run_dir / "export" / "latest.bin")

    def _read_checkpoint(self):
        if not self.checkpoint_path.exists():
            return None
        arrays, md = mx.load(str(self.checkpoint_path), return_metadata=True)
        return arrays, json.loads(md["meta"])

    def _load(self, arrays: dict, meta: dict) -> None:
        M.load_state_dict(self.net, {k[4:]: v for k, v in arrays.items() if k.startswith("net/")})
        self.optimizer.state = tree_unflatten([(k[4:], v) for k, v in arrays.items() if k.startswith("opt/")])
        self.step_count = int(meta["step"])
        mx.eval(self.net.parameters(), self.optimizer.state)

    def _append_metrics(self, stats: dict) -> None:
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps({k: (float(v) if isinstance(v, (np.floating, float)) else v)
                                for k, v in stats.items()}) + "\n")

    def _truncate_metrics(self, keep: int) -> None:
        if not self.metrics_path.exists():
            return
        lines = [ln for ln in self.metrics_path.read_text().splitlines() if ln.strip()]
        kept = [ln for ln in lines if json.loads(ln)["step"] <= keep]
        if len(kept) != len(lines):
            self.metrics_path.write_text("".join(ln + "\n" for ln in kept))


def _check_resume(config: DistillConfig, saved: dict) -> None:
    now = dataclasses.asdict(config)
    diff = {k: (saved.get(k), now[k]) for k in now if k not in _RESUME_FREE and saved.get(k) != now[k]}
    if diff:
        raise ValueError(f"config differs from the checkpoint's (saved, now): {diff}")
