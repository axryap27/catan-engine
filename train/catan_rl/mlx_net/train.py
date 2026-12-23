"""A minimal MLX training step for the MLX GraphNet: losses and an mx.compile'd update.

Interface (what a trainer calls):

    tables = PolicyTables.from_engine(net.cfg)        # once; needs the built engine (ce)
    step = make_train_step(net, optimizer, tables, LossConfig(...), aux=True)
    metrics = step(batch)                             # one optimizer update, returns floats

`batch` is a dict of mx.arrays (numpy arrays are converted), B rows:

    x             GraphInputs / 4-tuple, or a flat (B, flat_size) array    the net's input
    mask          (B, mask_size) bool/uint8, nonzero = legal
    phases        (B,) int Phase values (actions.phase_of)
    target        (B, mask_size) float: the policy target in ce.expert_games' layout, pi(t) in
                  the 13 type columns and pi(a | t) in t's argument section. A sampled /
                  imitated move (t, a) is a one-hot pair (1 at column t, 1 at its argument):
                  the loss is then -log P(t, a). (one_hot_target() builds that row.)
    value_target  (B,) float in [0, 1]: P(win) target for the value logit (BCE)
    with aux=True also:
    aux_weight    (B,) float, 1 for samples whose game ended (the aux heads train only there)
    vp_margin (B,), turns_left (B,), own_corner (B, 54), own_edge (B, 72): int class ids
                  (graphnet.vp_margin_class / turns_left_class)

Loss = policy_coef * mean two-part cross-entropy (as catan_rl.expert.policy_cross_entropy;
       minus the target entropy that is KL(pi || P), reported as "kl")
     + value_coef * BCE(value_logit, value_target)
     + aux_coef * sum_k AUX_WEIGHTS[k] * (weighted mean CE of aux head k)   (graphnet.aux_loss)

The step is mx.compile'd with the model's and optimizer's state as implicit inputs/outputs, so
repeated calls with the same shapes reuse one compiled graph (a new batch size or a new set of
keys recompiles once). Shapes must be fixed per compiled function; pad the last minibatch or call
with compile=False.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map

from catan_rl.graphnet import AUX_WEIGHTS, GraphConfig, GraphInputs

NEG = -1e9
_AUX_KEYS = ("vp_margin", "turns_left", "own_corner", "own_edge")


@dataclass(frozen=True)
class PolicyTables:
    """What the two-part loss needs to know about the action space (from catan_rl.actions):
    type_section (13,) section id of each type's argument (0 = none); section_columns (S, W) the
    logits column of argument j of section s (S includes section 0 "none"), padding entries =
    mask_size; the phase/type/section ids for the YOP/monopoly resource pick."""
    type_section: np.ndarray
    section_columns: np.ndarray
    num_types: int
    play_dev: int
    resource_section: int
    pick_phases: tuple[int, int]

    @staticmethod
    def from_engine(cfg: GraphConfig) -> "PolicyTables":
        """Built from catan_rl.actions (needs the compiled engine), with the columns laid out
        for cfg.mask_sections (so a 1v1 layout with fewer player slots works)."""
        from catan_rl import actions as A
        sec = {n: (s, k) for n, s, k in cfg.mask_sections}
        cols = np.full((len(A.SECTIONS), A.MAX_SECTION), cfg.mask_size, np.int32)
        for s, name in enumerate(A.SECTIONS):
            if name != "none" and name in sec:
                start, size = sec[name]
                cols[s, :size] = np.arange(start, start + size)
        return PolicyTables(type_section=A.TYPE_SECTION.numpy().astype(np.int32),
                            section_columns=cols, num_types=A.NUM_TYPES, play_dev=A._PLAY_DEV,
                            resource_section=A._RESOURCE,
                            pick_phases=(A._YOP_PICK, A._MONOPOLY_PICK))


@dataclass(frozen=True)
class LossConfig:
    policy_coef: float = 1.0
    value_coef: float = 1.0
    aux_coef: float = 0.25
    aux_weights: dict = field(default_factory=lambda: dict(AUX_WEIGHTS))


def _log_softmax(x, axis=-1):
    return x - mx.logsumexp(x, axis=axis, keepdims=True)


def _plogp(p):
    return mx.where(p > 0, p * mx.log(mx.maximum(p, 1e-30)), 0.0)


def policy_cross_entropy(logits, mask, phases, target, tables: PolicyTables):
    """(cross-entropy (B,), target entropy (B,)): expert.policy_cross_entropy in MLX."""
    nt = tables.num_types
    b = logits.shape[0]
    target = target.astype(mx.float32)
    masked = mx.where(mask.astype(mx.bool_), logits.astype(mx.float32), NEG)
    type_logp = _log_softmax(masked[:, :nt])
    type_t = target[:, :nt]
    type_ce = -mx.where(type_t > 0, type_t * type_logp, 0.0).sum(-1)

    cols = mx.array(tables.section_columns[1:])  # (S - 1, W)
    padded = mx.concatenate([masked, mx.full((b, 1), NEG)], 1)
    padded_t = mx.concatenate([target, mx.zeros((b, 1))], 1)
    section_logp = _log_softmax(padded[:, cols])     # (B, S - 1, W)
    section_t = padded_t[:, cols]
    section_ce = -mx.where(section_t > 0, section_t * section_logp, 0.0).sum(-1)
    section_ce = mx.concatenate([mx.zeros((b, 1)), section_ce], 1)  # section 0: no argument
    picking = (phases[:, None] == tables.pick_phases[0]) | (phases[:, None] == tables.pick_phases[1])
    types = mx.arange(nt)[None]
    type_sections = mx.where(picking & (types == tables.play_dev), tables.resource_section,
                             mx.array(tables.type_section)[None])     # (B, 13)
    arg_ce = (type_t * mx.take_along_axis(section_ce, type_sections, 1)).sum(-1)
    section_h = mx.concatenate([mx.zeros((b, 1)), -_plogp(section_t).sum(-1)], 1)
    entropy = -_plogp(type_t).sum(-1) + (type_t * mx.take_along_axis(section_h, type_sections, 1)).sum(-1)
    return type_ce + arg_ce, entropy


def value_loss(value_logit, target):
    return nn.losses.binary_cross_entropy(value_logit, mx.clip(target, 0, 1).astype(value_logit.dtype),
                                          with_logits=True, reduction="mean")


def aux_loss(out, targets, weight, weights):
    """graphnet.aux_loss in MLX: (total, {name: loss})."""
    w = weight.astype(mx.float32)
    denom = mx.maximum(w.sum(), 1.0)
    total = mx.array(0.0)
    parts = {}
    for name, coef in weights.items():
        if name not in targets or name not in out or coef == 0:
            continue
        ce = nn.losses.cross_entropy(out[name], targets[name].astype(mx.int32), axis=-1, reduction="none")
        if ce.ndim > 1:
            ce = ce.mean(axis=tuple(range(1, ce.ndim)))
        parts[name] = (ce * w).sum() / denom
        total = total + coef * parts[name]
    return total, parts


def loss_fn(net, batch: dict, tables: PolicyTables, cfg: LossConfig, aux: bool):
    """-> (total, metrics dict of scalars). See the module docstring for `batch`."""
    out = net.outputs(batch["x"], aux=aux)
    ce, ent = policy_cross_entropy(out["logits"], batch["mask"], batch["phases"], batch["target"], tables)
    policy = ce.mean()
    value = value_loss(out["value_logit"], batch["value_target"])
    total = cfg.policy_coef * policy + cfg.value_coef * value
    metrics = {"policy": policy, "kl": (ce - ent).mean(), "value": value}
    if aux:
        a, parts = aux_loss(out, batch, batch["aux_weight"], cfg.aux_weights)
        total = total + cfg.aux_coef * a
        metrics["aux"] = a
        metrics.update({f"aux_{k}": v for k, v in parts.items()})
    metrics["loss"] = total
    return total, metrics


def _as_batch(batch: dict) -> dict:
    out = {}
    for k, v in batch.items():
        if k == "x" and isinstance(v, (tuple, list)):
            out[k] = GraphInputs(*(mx.array(t) for t in v))
        else:
            out[k] = mx.array(v) if not isinstance(v, mx.array) else v
    return out


def set_compute_dtype(net, name: str) -> None:
    """Runs net's forward and backward in `name` ("float32" or "float16"); its parameters, outputs
    and gradients stay float32 (GraphNet.outputs)."""
    if name not in ("float32", "float16"):
        raise ValueError(f"compute_dtype {name!r}: want float32 or float16")
    net.compute_dtype = mx.float16 if name == "float16" else None


def guarded_update(net, optimizer, grads) -> mx.array:
    """optimizer.update(net, grads) unless a gradient is not finite (a float16 overflow): then
    the weights and the optimizer's state stay as they are. Returns 1.0 if skipped, else 0.0."""
    ok = mx.all(mx.stack([mx.isfinite(g).all() for _, g in tree_flatten(grads)]))
    params, state = net.trainable_parameters(), tree_map(lambda v: v, optimizer.state)
    optimizer.update(net, grads)
    net.update(tree_map(lambda new, old: mx.where(ok, new, old), net.trainable_parameters(), params))

    # In place: a compiled step has captured the state's own dicts. Over old's entries: the first
    # update after loading a state appends empty ones for layers without parameters.
    def restore(live, old):
        for k in old if isinstance(old, dict) else range(len(old)):
            if isinstance(live[k], mx.array):
                live[k] = mx.where(ok, live[k], old[k])
            else:
                restore(live[k], old[k])
    restore(optimizer.state, state)
    return 1.0 - ok.astype(mx.float32)


def make_train_step(net, optimizer, tables: PolicyTables, cfg: LossConfig | None = None,
                    aux: bool = True, compile: bool = True, max_grad_norm: float | None = 1.0):
    """Returns step(batch) -> dict[str, float]: one update of `net` with `optimizer` (an
    mlx.optimizers.Optimizer; its state is initialised here). Gradients are clipped to
    max_grad_norm (None: no clipping). With compile=True the update is mx.compile'd with the
    model, optimizer and RNG state captured."""
    import mlx.optimizers as optim

    cfg = cfg or LossConfig()
    aux = aux and net.cfg.aux_heads
    optimizer.init(net.trainable_parameters())

    def _loss(model, batch):
        return loss_fn(model, batch, tables, cfg, aux)

    grad_fn = nn.value_and_grad(net, _loss)

    def update(batch):
        (_, metrics), grads = grad_fn(net, batch)
        if max_grad_norm is not None:
            grads, norm = optim.clip_grad_norm(grads, max_grad_norm)
            metrics["grad_norm"] = norm
        if net.compute_dtype is not None:
            metrics["skipped"] = guarded_update(net, optimizer, grads)
        else:
            optimizer.update(net, grads)
        return metrics

    if compile:
        state = [net.state, optimizer.state, mx.random.state]
        update = partial(mx.compile, inputs=state, outputs=state)(update)

    def step(batch: dict) -> dict[str, float]:
        metrics = update(_as_batch(batch))
        mx.eval(metrics, net.parameters(), optimizer.state)
        return {k: float(v) for k, v in metrics.items()}

    step.update = update  # the compiled function itself (returns arrays; no host sync)
    return step


def one_hot_target(types: np.ndarray, args: np.ndarray, phases: np.ndarray,
                   tables: PolicyTables, mask_size: int) -> np.ndarray:
    """(B, mask_size) float32 target for sampled moves (type, arg): 1 at the type column and 1 at
    the argument's column in the type's section (no argument: the type alone)."""
    b = len(types)
    out = np.zeros((b, mask_size), np.float32)
    out[np.arange(b), types] = 1
    sec = tables.type_section[types].copy()
    pick = np.isin(phases, tables.pick_phases) & (types == tables.play_dev)
    sec[pick] = tables.resource_section
    has = sec > 0
    out[np.arange(b)[has], tables.section_columns[sec[has], args[has]]] = 1
    return out
