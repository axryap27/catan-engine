"""The two-part masked move distribution (catan_rl.actions) in MLX: log-prob and exact entropy of
a recorded (type, arg) move, and sampling. Same maths, tables and NEG as actions.py (tested equal
to it); differentiable in the logits; illegal entries get exactly zero gradient."""

from __future__ import annotations

import mlx.core as mx

from catan_rl.mlx_net.train import NEG, PolicyTables, _log_softmax


def _type_sections(phases, tables: PolicyTables):
    """(B, 13): the argument section of each type in each row's phase."""
    nt = tables.num_types
    pick = (phases[:, None] == tables.pick_phases[0]) | (phases[:, None] == tables.pick_phases[1])
    types = mx.arange(nt)[None]
    return mx.where(pick & (types == tables.play_dev), tables.resource_section,
                    mx.array(tables.type_section)[None])


def _masked(logits, mask):
    return mx.where(mask.astype(mx.bool_), logits.astype(mx.float32), NEG)


def _section_logp(masked, tables: PolicyTables):
    """(B, S, W) log-softmax of each real section (rows 1..S-1) with a zero row 0 in front;
    padding columns sit at NEG."""
    b = masked.shape[0]
    cols = mx.array(tables.section_columns[1:])
    padded = mx.concatenate([masked, mx.full((b, 1), NEG)], 1)
    lp = _log_softmax(padded[:, cols])
    return mx.concatenate([mx.zeros((b, 1, lp.shape[-1])), lp], 1)


def log_prob_entropy(logits, mask, phases, types, args, tables: PolicyTables):
    """(log P(type, arg), exact entropy of the whole move distribution), both (B,)."""
    nt = tables.num_types
    masked = _masked(logits, mask)
    type_logp = _log_softmax(masked[:, :nt])
    type_sec = _type_sections(phases, tables)                               # (B, 13)
    sec = mx.take_along_axis(type_sec, types[:, None].astype(mx.int32), 1)[:, 0]
    slp = _section_logp(masked, tables)                                     # (B, S, W)
    b, s, w = slp.shape
    flat = slp.reshape(b, s * w)
    idx = (sec * w + args).astype(mx.int32)[:, None]
    arg_part = mx.take_along_axis(flat, idx, 1)[:, 0]                       # 0 for section 0
    type_part = mx.take_along_axis(type_logp, types[:, None].astype(mx.int32), 1)[:, 0]
    logp = type_part + mx.where(sec == 0, 0.0, arg_part)
    type_p = mx.exp(type_logp)
    type_ent = -(type_p * type_logp).sum(-1)
    sec_ent = -(mx.exp(slp) * slp).sum(-1)                                  # (B, S); row 0 is 0
    sec_ent = mx.concatenate([mx.zeros((b, 1)), sec_ent[:, 1:]], 1)
    arg_ent = mx.take_along_axis(sec_ent, type_sec, 1)
    return logp, type_ent + (type_p * arg_ent).sum(-1)


def sample(logits, mask, phases, tables: PolicyTables, key):
    """(types, args) int32 drawn type-then-arg from the masked distribution."""
    nt = tables.num_types
    masked = _masked(logits, mask)
    k1, k2 = mx.random.split(key)
    types = mx.random.categorical(masked[:, :nt], key=k1)
    type_sec = _type_sections(phases, tables)
    sec = mx.take_along_axis(type_sec, types[:, None].astype(mx.int32), 1)[:, 0]
    b = masked.shape[0]
    cols = mx.array(tables.section_columns)                                 # (S, W)
    padded = mx.concatenate([masked, mx.full((b, 1), NEG)], 1)
    arg_logits = mx.take_along_axis(padded, cols[sec], 1)                   # (B, W)
    args = mx.random.categorical(arg_logits, key=k2)
    return types, mx.where(sec == 0, 0, args)
