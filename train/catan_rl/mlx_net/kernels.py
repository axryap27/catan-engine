"""Custom Metal kernels for the MLX GraphNet, with hand-written backward kernels.

Adapted from jvstokes/catan, catan/kernels.py (MIT License, Copyright (c) 2026 Jackson Stokes;
see THIRD_PARTY_NOTICES.md at the repository root). The Metal sources of the LayerNorm, block
update, gradient and readout kernels are theirs, unchanged except for formatting. What is ours:

  * an RMSNorm kernel pair (forward, backward) in the same one-thread-per-vector style, with the
    same "shift" input, so GraphConfig(norm="rms") gets the fused path too;
  * the index tables are built from catan_rl.topology_tensors (our corner / edge / tile ids, which
    are topology.h's) instead of their engine's topology;
  * `available()` takes an explicit flag (the model's use_kernels) instead of an env variable;
    CATAN_MLX_KERNELS=0 still turns every kernel off globally.

Our HexBlock has exactly their block structure (self/msg/corner->tile Linears on the normed
corner state, self/tile->corner Linears on the normed tile state, one global term, GELU, output
Linear, residual), so the block and readout kernels apply without changes; see model.py.

Kernels (all fp32 arithmetic whatever the storage dtype; float32 and float16 supported):

  norm (layer / rms)  one thread per vector: y = Norm(x + s) where s is a per-feature shift
                      (the residual biases carried instead of added); backward kernel writes dx
                      and the per-element weight-gradient term. Used only with
                      GraphNet(norm_kernels=True): on an M3 Pro / mlx 0.33, mx.fast's norms plus
                      one add are as fast forward and faster backward (bench.py --micro).
  block               node_update: u_v = GELU(self + mean_u GELU(msg_u + z_uv) + mean_t tile_t
                      + bias + g); tile_update: u_t = GELU(self + mean_v corner_v + bias + g).
                      One thread per output element, no 2E-row message tensor is written.
                      Backward: 5 kernels (two pre-activation grads, grads of the merged
                      multiplies' outputs, grad of the edge embedding).
  readout(s)          corner / edge / tile heads: logits[b, k, j] = sum_h W[j, h] GELU(p + bh + c)
                      + b[j], batch-major, the hidden tensor never written; backward kernels.
"""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np

from catan_rl import topology_tensors as topo

ENABLED = os.environ.get("CATAN_MLX_KERNELS", "1") != "0"

# ---- Metal sources: from jvstokes/catan catan/kernels.py (MIT) ---------------------------------

_HEADER = """
inline float erf_approx(float x) {
    float a = metal::fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * metal::exp(-a * a);
    return x < 0.0f ? -y : y;
}
inline float gelu(float x) { return 0.5f * x * (1.0f + erf_approx(x * 0.70710678f)); }
inline float dgelu(float x) { return 0.5f * (1.0f + erf_approx(x * 0.70710678f)) + x * 0.3989422804f * metal::exp(-0.5f * x * x); }
"""

_NODE_PRE = """
    uint idx = thread_position_in_grid.x;
    uint B = y_shape[1];
    uint H = gb_shape[1];
    uint YW = y_shape[2];
    uint TW = t_shape[2];
    uint row = idx / H;
    uint h = idx - row * H;
    uint v = row / B;
    uint b = row - v * B;
    float acc = (float)y[row * YW + h] + (float)bias[h] + (float)gb[b * H + h];
    for (uint k = 0; k < 3; k++) {
        float w = nbw[v * 3 + k];
        if (w > 0.0f) {
            float x = (float)y[((uint)nbn[v * 3 + k] * B + b) * YW + H + h] + (float)ze[((uint)nbe[v * 3 + k] * B + b) * H + h];
            acc += w * gelu(x);
        }
        float u = ntw[v * 3 + k];
        if (u > 0.0f) acc += u * (float)t[((uint)nti[v * 3 + k] * B + b) * TW + H + h];
    }
"""
_TILE_PRE = """
    uint idx = thread_position_in_grid.x;
    uint B = y_shape[1];
    uint H = gb_shape[1];
    uint YW = y_shape[2];
    uint TW = t_shape[2];
    uint row = idx / H;
    uint h = idx - row * H;
    uint q = row / B;
    uint b = row - q * B;
    float s = 0.0f;
    for (uint k = 0; k < 6; k++) s += (float)y[((uint)tn[q * 6 + k] * B + b) * YW + 2 * H + h];
    float acc = (float)t[row * TW + h] + (float)bias[h] + (float)gb[b * H + h] + s / 6.0f;
"""
_GRAD_Y = """
    uint idx = thread_position_in_grid.x;
    uint B = du_shape[1];
    uint H = du_shape[2];
    uint YW = y_shape[2];
    uint row = idx / YW;
    uint j = idx - row * YW;
    uint v = row / B;
    uint b = row - v * B;
    float acc = 0.0f;
    if (j < H) {
        acc = (float)du[row * H + j];
    } else if (j < 2 * H) {
        uint h = j - H;
        float pv = (float)y[idx];
        for (uint k = 0; k < 3; k++) {
            float r = nbr[v * 3 + k];
            if (r > 0.0f) acc += r * dgelu(pv + (float)ze[((uint)nbe[v * 3 + k] * B + b) * H + h]) * (float)du[((uint)nbn[v * 3 + k] * B + b) * H + h];
        }
    } else {
        uint h = j - 2 * H;
        for (uint k = 0; k < 3; k++)
            if (ntm[v * 3 + k] > 0.0f) acc += (float)dt[((uint)nti[v * 3 + k] * B + b) * H + h];
        acc /= 6.0f;
    }
    out[idx] = (T)acc;
"""
_GRAD_T = """
    uint idx = thread_position_in_grid.x;
    uint B = du_shape[1];
    uint H = du_shape[2];
    uint row = idx / (2 * H);
    uint j = idx - row * 2 * H;
    uint q = row / B;
    uint b = row - q * B;
    float acc = 0.0f;
    if (j < H) {
        acc = (float)dt[row * H + j];
    } else {
        uint h = j - H;
        for (uint k = 0; k < 6; k++) acc += tnw[q * 6 + k] * (float)du[((uint)tn[q * 6 + k] * B + b) * H + h];
    }
    out[idx] = (T)acc;
"""
_GRAD_ZE = """
    uint idx = thread_position_in_grid.x;
    uint B = du_shape[1];
    uint H = du_shape[2];
    uint YW = y_shape[2];
    uint row = idx / H;
    uint h = idx - row * H;
    uint e = row / B;
    uint b = row - e * B;
    uint na = (uint)ends[e * 2];
    uint nc = (uint)ends[e * 2 + 1];
    float z = (float)ze[idx];
    float pa = (float)y[(na * B + b) * YW + H + h];
    float pc = (float)y[(nc * B + b) * YW + H + h];
    out[idx] = (T)(ew[e * 2] * dgelu(pc + z) * (float)du[(na * B + b) * H + h] + ew[e * 2 + 1] * dgelu(pa + z) * (float)du[(nc * B + b) * H + h]);
"""
_READ = """
    uint idx = thread_position_in_grid.x;
    uint J = wo_shape[0];
    uint H = wo_shape[1];
    uint B = cg_shape[0];
    uint K = p_shape[0];
    uint PW = p_shape[2];
    uint j = idx % J;
    uint r = idx / J;
    uint v = r % K;
    uint b = r / K;
    float acc = (float)bo[j];
    for (uint h = 0; h < H; h++)
        acc += (float)wo[j * H + h] * gelu((float)p[(v * B + b) * PW + h] + (float)bh[h] + (float)cg[b * H + h]);
    out[idx] = (T)acc;
"""
_READ_EDGE = """
    uint idx = thread_position_in_grid.x;
    uint J = wo_shape[0];
    uint H = wo_shape[1];
    uint B = cg_shape[0];
    uint K = f_shape[0];
    uint PW = p_shape[2];
    uint j = idx % J;
    uint r = idx / J;
    uint e = r % K;
    uint b = r / K;
    uint pa = ((uint)ends[e * 2] * B + b) * PW + H;
    uint pc = ((uint)ends[e * 2 + 1] * B + b) * PW + H;
    uint fo = (e * B + b) * H;
    float acc = (float)bo[j];
    for (uint h = 0; h < H; h++)
        acc += (float)wo[j * H + h] * gelu((float)p[pa + h] + (float)p[pc + h] + (float)f[fo + h] + (float)bh[h] + (float)cg[b * H + h]);
    out[idx] = (T)acc;
"""
_READ_BACK = """
    uint idx = thread_position_in_grid.x;
    uint J = wo_shape[0];
    uint H = wo_shape[1];
    uint B = cg_shape[0];
    uint K = p_shape[0];
    uint PW = p_shape[2];
    uint row = idx / H;
    uint h = idx - row * H;
    uint v = row / B;
    uint b = row - v * B;
    float u = (float)p[row * PW + h] + (float)bh[h] + (float)cg[b * H + h];
    float s = 0.0f;
    for (uint j = 0; j < J; j++) s += (float)wo[j * H + h] * (float)cot[(b * K + v) * J + j];
    du[idx] = (T)(dgelu(u) * s);
    act[idx] = (T)gelu(u);
"""
_READ_EDGE_BACK = """
    uint idx = thread_position_in_grid.x;
    uint J = wo_shape[0];
    uint H = wo_shape[1];
    uint B = cg_shape[0];
    uint K = f_shape[0];
    uint PW = p_shape[2];
    uint row = idx / H;
    uint h = idx - row * H;
    uint e = row / B;
    uint b = row - e * B;
    float u = (float)p[((uint)ends[e * 2] * B + b) * PW + H + h] + (float)p[((uint)ends[e * 2 + 1] * B + b) * PW + H + h]
        + (float)f[idx] + (float)bh[h] + (float)cg[b * H + h];
    float s = 0.0f;
    for (uint j = 0; j < J; j++) s += (float)wo[j * H + h] * (float)cot[(b * K + e) * J + j];
    du[idx] = (T)(dgelu(u) * s);
    act[idx] = (T)gelu(u);
"""
_GRAD_P = """
    uint idx = thread_position_in_grid.x;
    uint B = dn_shape[1];
    uint H = dn_shape[2];
    uint row = idx / (2 * H);
    uint j = idx - row * 2 * H;
    uint v = row / B;
    uint b = row - v * B;
    float acc = 0.0f;
    if (j < H) {
        acc = (float)dn[row * H + j];
    } else {
        uint h = j - H;
        for (uint k = 0; k < 3; k++)
            if (nbm[v * 3 + k] > 0.0f) acc += (float)de[((uint)nbe[v * 3 + k] * B + b) * H + h];
    }
    out[idx] = (T)acc;
"""
_LN_STATS = """
    uint row = thread_position_in_grid.x;
    uint d = w_shape[0];
    uint o = row * d;
    float m = 0.0f;
    for (uint i = 0; i < d; i++) m += X(i);
    m /= (float)d;
    float v = 0.0f;
    for (uint i = 0; i < d; i++) { float c = X(i) - m; v += c * c; }
    float r = metal::rsqrt(v / (float)d + EPS);
"""
_LN_FWD = _LN_STATS + """
    for (uint i = 0; i < d; i++) out[o + i] = (T)((X(i) - m) * r * (float)w[i] + (float)b[i]);
"""
_LN_BACK = _LN_STATS + """
    float gm = 0.0f;
    float gx = 0.0f;
    for (uint i = 0; i < d; i++) { float g = (float)cot[o + i] * (float)w[i]; gm += g; gx += g * (X(i) - m) * r; }
    gm /= (float)d;
    gx /= (float)d;
    for (uint i = 0; i < d; i++) {
        float xh = (X(i) - m) * r;
        dx[o + i] = (T)(r * ((float)cot[o + i] * (float)w[i] - gm - xh * gx));
        cx[o + i] = (T)((float)cot[o + i] * xh);
    }
"""

# ---- RMSNorm kernels (ours, same pattern as the LayerNorm pair above) --------------------------

_RMS_STATS = """
    uint row = thread_position_in_grid.x;
    uint d = w_shape[0];
    uint o = row * d;
    float q = 0.0f;
    for (uint i = 0; i < d; i++) { float c = X(i); q += c * c; }
    float r = metal::rsqrt(q / (float)d + EPS);
"""
_RMS_FWD = _RMS_STATS + """
    for (uint i = 0; i < d; i++) out[o + i] = (T)(X(i) * r * (float)w[i]);
"""
_RMS_BACK = _RMS_STATS + """
    float gx = 0.0f;
    for (uint i = 0; i < d; i++) gx += (float)cot[o + i] * (float)w[i] * X(i) * r;
    gx /= (float)d;
    for (uint i = 0; i < d; i++) {
        float xh = X(i) * r;
        dx[o + i] = (T)(r * ((float)cot[o + i] * (float)w[i] - xh * gx));
        cx[o + i] = (T)((float)cot[o + i] * xh);
    }
"""


def _kernel(name, inputs, outputs, source, header=_HEADER):
    k = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs, source=source,
                             header=header)

    def run(arrays, shapes, grid):
        dt = arrays[0].dtype
        return k(inputs=arrays, template=[("T", dt)], grid=(grid, 1, 1), threadgroup=(256, 1, 1),
                 output_shapes=shapes, output_dtypes=[dt] * len(shapes))

    return run


def available(x: mx.array, use_kernels: bool = True) -> bool:
    """Whether the fused path can run on x: kernels on, float32/float16, GPU, non-empty batch."""
    return (use_kernels and ENABLED and x.dtype in (mx.float32, mx.float16)
            and mx.default_device() == mx.gpu and x.size > 0)


# ---- norms -------------------------------------------------------------------------------------

_NORMS: dict = {}


def norm(kind: str, eps: float):
    """A custom_function f(x, w, b, s) = Norm(x + s) over the last axis, kind "layer" (weight w,
    bias b) or "rms" (weight w; b is ignored and gets a zero gradient). s is a (d,) shift."""
    key = (kind, eps)
    if key not in _NORMS:
        head = "#define X(i) ((float)x[o + i] + (float)s[i])\n"
        e = f"{eps:.9g}f"
        if kind == "layer":
            fwd = _kernel("layer_norm_rows", ["x", "w", "b", "s"], ["out"],
                          _LN_FWD.replace("EPS", e), head)
            back = _kernel("layer_norm_back", ["x", "w", "s", "cot"], ["dx", "cx"],
                           _LN_BACK.replace("EPS", e), head)
        else:
            fwd = _kernel("rms_norm_rows", ["x", "w", "b", "s"], ["out"],
                          _RMS_FWD.replace("EPS", e), head)
            back = _kernel("rms_norm_back", ["x", "w", "s", "cot"], ["dx", "cx"],
                           _RMS_BACK.replace("EPS", e), head)

        @mx.custom_function
        def forward(x, w, b, s):
            return fwd([x, w, b, s], [x.shape], x.size // x.shape[-1])[0]

        @forward.vjp
        def forward_vjp(primals, cotangent, output):
            x, w, b, s = primals
            dx, cx = back([x, w, s, cotangent], [x.shape, x.shape], x.size // x.shape[-1])
            axes = tuple(range(x.ndim - 1))
            db = cotangent.sum(axes) if kind == "layer" else mx.zeros_like(b)
            return dx, cx.sum(axes), db, dx.sum(axes)

        _NORMS[key] = forward
    return _NORMS[key]


# ---- topology tables ----------------------------------------------------------------------------

def tables() -> dict[str, np.ndarray]:
    """Neighbour tables in jvstokes' layout, from our topology (topology.h ids):

    nb_node, nb_edge (C, 3) a corner's neighbours and the edges to them, nb_mask (C, 3) 1 where
    real (corners of degree 2 have one padding slot), nb_deg (C, 1); nt_idx, nt_mask (C, 3) its
    1 to 3 land tiles, nt_deg (C, 1); tile_nodes (T, 6) a tile's corners; edge_nodes (E, 2)."""
    t = topo.topology()
    C = topo.NUM_CORNERS
    nbr = t.corner_neighbors
    nb_node = np.zeros((C, 3), np.int32)
    nb_edge = np.zeros((C, 3), np.int32)
    nb_mask = np.zeros((C, 3), np.float32)
    nt_idx = np.zeros((C, 3), np.int32)
    nt_mask = np.zeros((C, 3), np.float32)
    edge_of = {tuple(sorted(map(int, p))): e for e, p in enumerate(t.edge_corners)}
    for v in range(C):
        for k, u in enumerate(nbr[v]):
            nb_node[v, k], nb_edge[v, k], nb_mask[v, k] = u, edge_of[tuple(sorted((v, u)))], 1
        for k, tile in enumerate(t.corner_tiles[v]):
            nt_idx[v, k], nt_mask[v, k] = tile, 1
    return dict(nb_node=nb_node, nb_edge=nb_edge, nb_mask=nb_mask, nb_deg=nb_mask.sum(1)[:, None],
                nt_idx=nt_idx, nt_mask=nt_mask, nt_deg=nt_mask.sum(1)[:, None],
                tile_nodes=t.hex_corners.astype(np.int32), edge_nodes=t.edge_corners.astype(np.int32))


class Fused:
    """The block and readout kernels with their VJPs, bound to the board's tables.

    block(y, t, ze, gb, bc, bt) -> (u_c (C, B, h), u_t (T, B, h)), both GELU'd, where
        y (C, B, 3h) = a_c @ [W_self_c; W_msg_c; W_corner_t]^T,  t (T, B, 2h) = a_t @ [W_self_t;
        W_tile_c]^T, ze (E, B, h) edge embeddings, gb (B, h) global term, bc, bt (h,) biases.
    readouts(p, f, cg, bh_c, wo_c, bo_c, bh_e, wo_e, bo_e) -> corner (B, C, Jc), edge (B, E, Je)
        p (C, B, 2d) = a_c @ [W_h_corner; W_h_edge]^T, f (E, B, d) = ze @ W_h_edgef^T, cg (B, d).
    readout(p, cg, bh, wo, bo) -> (B, K, J): one head on p (K, B, d).

    (Adapted from jvstokes/catan catan/kernels.py Fused, MIT.)"""

    def __init__(self, tabs: dict | None = None):
        t = tables() if tabs is None else tabs
        f32 = lambda a: mx.array(np.ascontiguousarray(a, np.float32).reshape(-1))  # noqa: E731
        i32 = lambda a: mx.array(np.ascontiguousarray(a, np.int32).reshape(-1))    # noqa: E731
        deg, tdeg = t["nb_deg"][:, 0], t["nt_deg"][:, 0]
        nbn, nbe, nti = i32(t["nb_node"]), i32(t["nb_edge"]), i32(t["nt_idx"])
        nbm, ntm = f32(t["nb_mask"]), f32(t["nt_mask"])
        nbw, ntw = f32(t["nb_mask"] / t["nb_deg"]), f32(t["nt_mask"] / t["nt_deg"])
        nbr = f32(t["nb_mask"] / deg[t["nb_node"]])
        tn, tnw = i32(t["tile_nodes"]), f32(1.0 / tdeg[t["tile_nodes"]])
        ends, ew = i32(t["edge_nodes"]), f32(1.0 / deg[t["edge_nodes"]])
        node_in = ["y", "t", "ze", "gb", "bias", "nbn", "nbe", "nbw", "nti", "ntw"]
        tile_in = ["y", "t", "gb", "bias", "tn"]
        k_node = _kernel("node_update", node_in, ["out"], _NODE_PRE + "    out[idx] = (T)gelu(acc);\n")
        k_tile = _kernel("tile_update", tile_in, ["out"], _TILE_PRE + "    out[idx] = (T)gelu(acc);\n")
        k_node_b = _kernel("node_update_back", node_in + ["cot"], ["out"],
                           _NODE_PRE + "    out[idx] = (T)((float)cot[idx] * dgelu(acc));\n")
        k_tile_b = _kernel("tile_update_back", tile_in + ["cot"], ["out"],
                           _TILE_PRE + "    out[idx] = (T)((float)cot[idx] * dgelu(acc));\n")
        k_gy = _kernel("grad_y", ["y", "ze", "du", "dt", "nbn", "nbe", "nbr", "nti", "ntm"], ["out"], _GRAD_Y)
        k_gt = _kernel("grad_t", ["du", "dt", "tn", "tnw"], ["out"], _GRAD_T)
        k_gze = _kernel("grad_ze", ["y", "ze", "du", "ends", "ew"], ["out"], _GRAD_ZE)
        k_read = _kernel("readout", ["p", "cg", "bh", "wo", "bo"], ["out"], _READ)
        k_edge = _kernel("readout_edge", ["p", "f", "cg", "bh", "wo", "bo", "ends"], ["out"], _READ_EDGE)
        k_read_b = _kernel("readout_back", ["p", "cg", "bh", "wo", "cot"], ["du", "act"], _READ_BACK)
        k_edge_b = _kernel("readout_edge_back", ["p", "f", "cg", "bh", "wo", "cot", "ends"],
                           ["du", "act"], _READ_EDGE_BACK)
        k_gp = _kernel("grad_p", ["dn", "de", "nbe", "nbm"], ["out"], _GRAD_P)

        @mx.custom_function
        def block(y, t, ze, gb, bn, bt):
            h = gb.shape[1]
            sn, st = (y.shape[0], y.shape[1], h), (t.shape[0], t.shape[1], h)
            return (k_node([y, t, ze, gb, bn, nbn, nbe, nbw, nti, ntw], [sn], y.size // 3)[0],
                    k_tile([y, t, gb, bt, tn], [st], t.size // 2)[0])

        @block.vjp
        def block_vjp(primals, cotangents, outputs):
            y, t, ze, gb, bn, bt = primals
            cn, ct = cotangents
            du = k_node_b([y, t, ze, gb, bn, nbn, nbe, nbw, nti, ntw, cn], [cn.shape], cn.size)[0]
            dt = k_tile_b([y, t, gb, bt, tn, ct], [ct.shape], ct.size)[0]
            gy = k_gy([y, ze, du, dt, nbn, nbe, nbr, nti, ntm], [y.shape], y.size)[0]
            gt = k_gt([du, dt, tn, tnw], [t.shape], t.size)[0]
            gze = k_gze([y, ze, du, ends, ew], [ze.shape], ze.size)[0]
            return gy, gt, gze, du.sum(0) + dt.sum(0), du.sum((0, 1)), dt.sum((0, 1))

        def out_shape(n, cg, wo):
            return (cg.shape[0], n, wo.shape[0])

        def weight_grad(cot, act):
            k, b, h = act.shape
            return cot.swapaxes(0, 1).reshape(k * b, -1).T @ act.reshape(k * b, h)

        @mx.custom_function
        def readout(p, cg, bh, wo, bo):
            shape = out_shape(p.shape[0], cg, wo)
            return k_read([p, cg, bh, wo, bo], [shape], shape[0] * shape[1] * shape[2])[0]

        @readout.vjp
        def readout_vjp(primals, cotangent, output):
            p, cg, bh, wo, bo = primals
            shape = (p.shape[0], p.shape[1], wo.shape[1])
            du, act = k_read_b([p, cg, bh, wo, cotangent], [shape, shape],
                               p.shape[0] * p.shape[1] * wo.shape[1])
            return du, du.sum(0), du.sum((0, 1)), weight_grad(cotangent, act), cotangent.sum((0, 1))

        @mx.custom_function
        def readouts(p, f, cg, bhn, won, bon, bhe, woe, boe):
            sn, se = out_shape(p.shape[0], cg, won), out_shape(f.shape[0], cg, woe)
            return (k_read([p, cg, bhn, won, bon], [sn], sn[0] * sn[1] * sn[2])[0],
                    k_edge([p, f, cg, bhe, woe, boe, ends], [se], se[0] * se[1] * se[2])[0])

        @readouts.vjp
        def readouts_vjp(primals, cotangents, outputs):
            p, f, cg, bhn, won, bon, bhe, woe, boe = primals
            cn, ce = cotangents
            h = won.shape[1]
            sn = (p.shape[0], p.shape[1], h)
            dn, an = k_read_b([p, cg, bhn, won, cn], [sn, sn], sn[0] * sn[1] * h)
            de, ae = k_edge_b([p, f, cg, bhe, woe, ce, ends], [f.shape, f.shape], f.size)
            gp = k_gp([dn, de, nbe, nbm], [p.shape], p.size)[0]
            return (gp, de, dn.sum(0) + de.sum(0), dn.sum((0, 1)), weight_grad(cn, an),
                    cn.sum((0, 1)), de.sum((0, 1)), weight_grad(ce, ae), ce.sum((0, 1)))

        self.block, self.readout, self.readouts = block, readout, readouts


_FUSED: Fused | None = None


def fused() -> Fused:
    """The process-wide Fused instance (kernels compile once)."""
    global _FUSED
    if _FUSED is None:
        _FUSED = Fused()
    return _FUSED
