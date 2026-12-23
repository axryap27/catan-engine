"""Versions of the graph encoder's features (encode/include/catan/graph_encode.h), and what moves
networks and data between them. numpy only.

Version 1 -> 2 changed the global row and nothing else:
  * setup_step grew from 4 columns to 8. In version 1, setup steps 4..7 were written into the
    next block, exchange_give[0..3];
  * i_roll_next during the setup: version 1 set it for the player placing, version 2 for seat 0;
  * new at the end: vp_gain_me, vp_gain_op (1 each), played_me, played_op (3 each).

v2_to_v1(x)            the exact version 1 features of version 2 rows (as graph_features_v1 in C++)
v1_global_columns()    for each version 2 global column, the version 1 column it continues (or
                       -1: new): mlx_net/distill.py's widen_inputs map
fix_setup_roller(w)    then moves the weight version 1 put on seat 1's wrong i_roll_next onto seat
                       1's setup steps, so a converted network computes exactly what it did
convert_bin(data)      a version 1 GraphNet .bin (graphnet_export.py) as a version 2 one
"""

from __future__ import annotations

import struct

import numpy as np

ENTITY = 54 * 38 + 72 * 8 + 19 * 28     # corners, edges, tiles: the same in both versions
V1_SIZES = dict(corner_features=38, edge_features=8, tile_features=28, global_features=242)
V2_SIZES = dict(V1_SIZES, global_features=254)
V1_WIDTH = ENTITY + V1_SIZES["global_features"]
V2_WIDTH = ENTITY + V2_SIZES["global_features"]

# Offsets in the version 2 global row (tests check them against ce.GRAPH_FEATURE_GROUPS).
PHASE_SETUP = 0
MY_TURN = 83
I_ROLL_NEXT = 86
SETUP_STEP = 122
EXCHANGE_GIVE = SETUP_STEP + 8
ADDED = 246                             # vp_gain_me, the first added column


def v1_global_columns() -> np.ndarray:
    m = np.full(V2_SIZES["global_features"], -1, np.int64)
    m[:EXCHANGE_GIVE] = np.arange(EXCHANGE_GIVE)          # setup steps 4..7: old exchange_give[0..3]
    m[EXCHANGE_GIVE:ADDED] = np.arange(EXCHANGE_GIVE - 4, ADDED - 4)
    return m


def fix_setup_roller(w: np.ndarray) -> None:
    """In place, on the mapped global weights (out, version 2 columns). In the setup version 1 said
    "I roll next" to whoever was placing; version 2 says it to seat 0 only. Seat 1 places in
    setup steps 2..5 (order 0-1-1-0, a settlement and a road each) and nobody else does, so those
    columns take over what the flag gave it."""
    w[:, SETUP_STEP + 2:SETUP_STEP + 6] += w[:, [I_ROLL_NEXT]]


def v2_to_v1(x: np.ndarray) -> np.ndarray:
    """Rows (n, V2_WIDTH) of any float dtype -> (n, V1_WIDTH)."""
    if x.ndim != 2 or x.shape[1] != V2_WIDTH:
        raise ValueError(f"expected version 2 rows of width {V2_WIDTH}, got {x.shape}")
    head = ENTITY + SETUP_STEP + 4
    out = np.empty((len(x), V1_WIDTH), x.dtype)
    out[:, :head] = x[:, :head]
    out[:, head:] = x[:, ENTITY + EXCHANGE_GIVE:ENTITY + ADDED]
    s = np.flatnonzero(x[:, ENTITY + PHASE_SETUP])
    out[s, head:head + 4] = x[s, head:head + 4]
    out[s, ENTITY + I_ROLL_NEXT] = x[s, ENTITY + MY_TURN]
    return out


def is_v1(cfg) -> bool:
    """Whether a GraphConfig has version 1's input sizes."""
    return all(getattr(cfg, k) == v for k, v in V1_SIZES.items())


def convert_bin(data: bytes) -> bytes:
    """A version 1 weights file (feature_version 1, or 0 = unset, with version 1's sizes) with its
    global embedding's columns moved to version 2's layout. ValueError for any other file."""
    head = struct.Struct("<8s13If4I")   # graphnet_export.HEADER
    if len(data) < head.size or data[:8] != b"CATANGRF":
        raise ValueError("not a GraphNet weights file")
    f = list(head.unpack_from(data))
    version, feature_version, fc, fe, ft, fg, d, h, dg = f[1:10]
    sections = f[-1]
    if version != 1:
        raise ValueError(f"unknown GraphNet file version {version}")
    if feature_version not in (0, 1) or [fc, fe, ft, fg] != list(V1_SIZES.values()):
        raise ValueError(f"not a version 1 net: feature_version {feature_version}, "
                         f"features {fc}/{fe}/{ft}/{fg}")
    # emb_c, emb_t, emb_e (weight and bias) precede emb_g.0's weight (dg, fg).
    at = head.size + 16 * sections + 4 * (d * (fc + 1) + d * (ft + 1) + h * (fe + 1))
    w = np.frombuffer(data, "<f4", dg * fg, at).reshape(dg, fg)
    m = v1_global_columns()
    new = np.where(m >= 0, w[:, m], 0.0).astype("<f4")
    fix_setup_roller(new)
    f[2], f[6] = 2, V2_SIZES["global_features"]
    return head.pack(*f) + data[head.size:at] + new.tobytes() + data[at + w.nbytes:]
