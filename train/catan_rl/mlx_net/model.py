"""GraphNet in MLX: the same network as catan_rl.graphnet.GraphNet (PyTorch), for Apple silicon.

Same GraphConfig, same inputs (GraphInputs / 4-tuple / flat (B, flat_size) array), same outputs
(`outputs(x)` -> logits in mask-section order, value_logit, value, aux heads) and the same
parameter names and shapes as the PyTorch state_dict, so convert.py moves weights both ways by
name with no reshaping. The architecture is documented in graphnet.py's module docstring.

Two execution paths, numerically equivalent (tests/test_mlx_net.py checks forward and gradients):

  use_kernels=False  plain MLX: every topology op is one matmul with a fixed dense matrix, as in
                     the PyTorch net; norms are mx.fast.layer_norm / rms_norm with torch's
                     eps (1e-5 for LayerNorm; float32 eps for RMSNorm, torch's eps=None).
  use_kernels=True   (default; used only on the GPU for float32/float16 and a non-empty batch)
                     the fused path of jvstokes/catan's HexNet (MIT, Copyright (c) 2026 Jackson
                     Stokes; HexBlock.fused and the fused head in HexNet.__call__ of their
                     catan/model.py, adapted here): merged input multiplies, fused node/tile
                     update kernels, residual folded into mx.addmm with its bias carried as a
                     per-feature "shift" into the next norm, and fused readout kernels for the
                     corner, edge and tile heads. In float16 the corner and tile norms use the
                     kernels of kernels.norm, which add the shift while reading; in float32
                     mx.fast's after an explicit add, which are as fast (norm_kernels).

compute_dtype = mx.float16 (train.set_compute_dtype) runs forward and backward in half precision
under float32 weights, losses and gradients; see GraphNet.outputs. It applies to any trainer that
differentiates outputs(). Off by default.

Block structure. Our HexBlock is theirs one-for-one (self_c/msg_c/tile_c/self_t/corner_t/glob ~
their self_n/msg_n/tile_n/self_t/node_t/glob), so no change to the block was needed for the
kernels. Differences from their HexNet that the kernels do not touch: an RMSNorm option (a kernel
of ours in kernels.py), optional attention blocks (run with plain ops after the shift has been
folded back in), the trunk's order (Linear, Norm, GELU, Linear, GELU; theirs is Linear, GELU,
Norm, Linear, GELU), a configurable mask layout, no private critic, orthogonal small init instead
of zeros.

Topology matrices / kernel tables are held on a plain object (not mx.array attributes), so they
are not parameters and are not saved, like the PyTorch net's non-persistent buffers.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from catan_rl import topology_tensors as topo
from catan_rl.graphnet import (BOARD_SECTIONS, OWN_CORNER_CLASSES, OWN_EDGE_CLASSES, GraphConfig,
                               GraphInputs)
from catan_rl.mlx_net import kernels as K

C, E, T = topo.NUM_CORNERS, topo.NUM_EDGES, topo.NUM_TILES
F32_EPS = float(np.finfo(np.float32).eps)  # torch.nn.RMSNorm(eps=None)'s eps for float32
LN_EPS = 1e-5                               # torch.nn.LayerNorm's default

__all__ = ["GraphConfig", "GraphInputs", "GraphNet", "Norm", "save", "load", "num_params"]


# ---- building blocks -----------------------------------------------------------------------------

class Norm(nn.Module):
    """LayerNorm (weight, bias, eps 1e-5) or RMSNorm (weight, eps = float32 eps), matching torch's
    defaults. __call__(x, shift=None, fused=False): Norm(x + shift); fused uses the kernel."""

    def __init__(self, kind: str, dims: int):
        super().__init__()
        self.kind = kind
        self.weight = mx.ones((dims,))
        if kind == "layer":
            self.bias = mx.zeros((dims,))
        self.eps = LN_EPS if kind == "layer" else F32_EPS

    def __call__(self, x, shift=None, fused: bool = False):
        if fused and x.ndim == 3 and x.shape[-1] % 4 == 0 and x.shape[-1] >= 8:
            b = self.bias if self.kind == "layer" else mx.zeros_like(self.weight)
            s = mx.zeros_like(self.weight) if shift is None else shift
            return K.norm(self.kind, self.eps)(x, self.weight, b, s)
        if shift is not None:
            x = x + shift
        if self.kind == "layer":
            return mx.fast.layer_norm(x, self.weight, self.bias, self.eps)
        return mx.fast.rms_norm(x, self.weight, self.eps)


def _to_compute(p: mx.array, dtype, scale: float) -> mx.array:
    """p cast to dtype; its gradient comes back as float32, divided by scale."""
    @mx.custom_function
    def cast(p):
        return p.astype(dtype)

    @cast.vjp
    def cast_vjp(p, cotangent, output):
        return cotangent.astype(p.dtype) / scale
    return cast(p)


def _from_compute(y: mx.array, scale: float) -> mx.array:
    """y cast to float32; its gradient is multiplied by scale, then cast to y's dtype."""
    @mx.custom_function
    def cast(y):
        return y.astype(mx.float32)

    @cast.vjp
    def cast_vjp(y, cotangent, output):
        return (cotangent * scale).astype(y.dtype)
    return cast(y)


def _orthogonal(layer: nn.Linear, gain: float, rng: np.random.Generator) -> nn.Linear:
    """torch.nn.init.orthogonal_ (QR of a Gaussian, sign-fixed) times gain; zero bias."""
    rows, cols = layer.weight.shape
    a = rng.standard_normal((max(rows, cols), min(rows, cols)))
    q, r = np.linalg.qr(a)
    q *= np.sign(np.diag(r))
    if rows < cols:
        q = q.T
    layer.weight = mx.array((gain * q[:rows, :cols]).astype(np.float32))
    if "bias" in layer:
        layer.bias = mx.zeros_like(layer.bias)
    return layer


def _mix(a: mx.array, x: mx.array) -> mx.array:
    """a (M, N) fixed matrix, x (N, B, d) entity-major -> (M, B, d): one GEMM."""
    n, b, d = x.shape
    return (a.astype(x.dtype) @ x.reshape(n, b * d)).reshape(a.shape[0], b, d)


class _Topology:
    """Plain holder (not a Module attribute that MLX would treat as a parameter)."""

    def __init__(self):
        self.m = {k: mx.array(v) for k, v in topo.dense().items()}


_TOPO: _Topology | None = None


def _topology() -> _Topology:
    global _TOPO
    if _TOPO is None:
        _TOPO = _Topology()
    return _TOPO


class HexBlock(nn.Module):
    def __init__(self, cfg: GraphConfig, update_global: bool, rng: np.random.Generator):
        super().__init__()
        d, h, dg = cfg.width, cfg.hidden, cfg.global_width
        self.norm_c, self.norm_t, self.norm_g = Norm(cfg.norm, d), Norm(cfg.norm, d), Norm(cfg.norm, dg)
        self.self_c = nn.Linear(d, h)
        self.msg_c = nn.Linear(d, h, bias=False)
        self.tile_c = nn.Linear(d, h, bias=False)
        self.self_t = nn.Linear(d, h)
        self.corner_t = nn.Linear(d, h, bias=False)
        self.glob = nn.Linear(dg, h, bias=False)
        self.out_c = _orthogonal(nn.Linear(h, d), 0.1, rng)
        self.out_t = _orthogonal(nn.Linear(h, d), 0.1, rng)
        self.update_global = update_global
        if update_global:
            self.norm_pool = Norm(cfg.norm, 4 * d)
            self.up_g = _orthogonal(nn.Linear(4 * d, dg), 0.1, rng)

    def __call__(self, hc, ht, g, zm, m):
        """Plain path. hc (C, B, d), ht (T, B, d), g (B, dg), zm (2E, B, h)."""
        ac, at = self.norm_c(hc), self.norm_t(ht)
        gb = self.glob(self.norm_g(g))[None]
        msgs = _mix(m["dir_scatter"], nn.gelu(_mix(m["dir_gather"], self.msg_c(ac)) + zm))
        uc = self.self_c(ac) + msgs + _mix(m["corner_tile"], self.tile_c(at)) + gb
        ut = self.self_t(at) + _mix(m["tile_corner"], self.corner_t(ac)) + gb
        hc = hc + self.out_c(nn.gelu(uc))
        ht = ht + self.out_t(nn.gelu(ut))
        if self.update_global:
            pool = mx.concatenate([hc.mean(0), hc.max(0), ht.mean(0), ht.max(0)], -1)
            g = g + self.up_g(nn.gelu(self.norm_pool(pool)))
        return hc, ht, g

    def fused(self, hc, ht, g, sc, st, ze, k: K.Fused, nk: bool = False):
        """Kernel path (after jvstokes HexBlock.fused, MIT). The true states are hc + sc and
        ht + st: the output Linears' biases are carried as per-feature shifts sc, st (d,) that
        the next norm adds while reading (inside the kernel with nk, else as one add before
        mx.fast's norm). ze (E, B, h): undirected edge embeddings."""
        n, b, d = hc.shape
        ac, at = self.norm_c(hc, sc, nk), self.norm_t(ht, st, nk)
        gb = self.glob(self.norm_g(g, None, nk))
        wc = mx.concatenate([self.self_c.weight, self.msg_c.weight, self.corner_t.weight], 0).T
        wt = mx.concatenate([self.self_t.weight, self.tile_c.weight], 0).T
        y = (ac.reshape(n * b, d) @ wc).reshape(n, b, -1)
        t = (at.reshape(-1, d) @ wt).reshape(ht.shape[0], b, -1)
        uc, ut = k.block(y, t, ze, gb, self.self_c.bias, self.self_t.bias)
        hc = mx.addmm(hc, uc, self.out_c.weight.T)
        ht = mx.addmm(ht, ut, self.out_t.weight.T)
        sc, st = sc + self.out_c.bias, st + self.out_t.bias
        if self.update_global:
            pool = mx.concatenate([hc.mean(0) + sc, hc.max(0) + sc, ht.mean(0) + st, ht.max(0) + st], -1)
            g = g + self.up_g(nn.gelu(self.norm_pool(pool, None, nk)))
        return hc, ht, g, sc, st


class AttentionBlock(nn.Module):
    """Pre-norm transformer block over a token set (no positions), as graphnet.AttentionBlock."""

    def __init__(self, cfg: GraphConfig, rng: np.random.Generator):
        super().__init__()
        d = cfg.width
        self.heads = cfg.attention_heads
        self.norm1, self.norm2 = Norm(cfg.norm, d), Norm(cfg.norm, d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = _orthogonal(nn.Linear(d, d), 0.1, rng)
        self.ff_in = nn.Linear(d, 2 * d)
        self.ff_out = _orthogonal(nn.Linear(2 * d, d), 0.1, rng)

    def __call__(self, x, fused: bool = False):
        n, b, d = x.shape
        dh = d // self.heads
        qkv = self.qkv(self.norm1(x, None, fused)).reshape(n, b, 3, self.heads, dh)
        qkv = qkv.transpose(2, 1, 3, 0, 4)  # (3, B, heads, N, dh)
        att = mx.fast.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], scale=dh ** -0.5)
        x = x + self.out(att.transpose(2, 0, 1, 3).reshape(n, b, d))
        return x + self.ff_out(nn.gelu(self.ff_in(self.norm2(x, None, fused))))


# ---- the network -------------------------------------------------------------------------------

class GraphNet(nn.Module):
    """MLX twin of catan_rl.graphnet.GraphNet. forward(x) -> logits (B, mask_size);
    outputs(x, aux=True) -> dict (logits, value_logit, value, and the aux heads if configured);
    logits_and_value(x) -> (logits, P(win)). x: GraphInputs, a 4-tuple or a flat (B, flat_size)
    array (numpy arrays are accepted and converted).

    use_kernels: True runs the fused Metal path where available (GPU, float32/float16, B > 0);
    False forces plain MLX. Can be changed at any time (net.use_kernels = False).
    norm_kernels: in the fused path, use kernels.norm for the corner and tile norms instead of
    mx.fast.layer_norm / rms_norm after an explicit shift add. None: in float16 only, where training
    steps are 4 to 8% faster with them; in float32 they are not (M3 Pro, mlx 0.33)."""

    def __init__(self, cfg: GraphConfig, use_kernels: bool = True, seed: int = 0,
                 norm_kernels: bool | None = None):
        super().__init__()
        self.cfg = cfg
        self.use_kernels = use_kernels
        self.norm_kernels = norm_kernels
        self.compute_dtype = None
        self.grad_scale = 1.0
        rng = np.random.default_rng(seed)
        mx.random.seed(seed)
        d, h, dg = cfg.width, cfg.hidden, cfg.global_width
        self.emb_c = nn.Linear(cfg.corner_features, d)
        self.emb_t = nn.Linear(cfg.tile_features, d)
        self.emb_e = nn.Linear(cfg.edge_features, h)
        # Indices 0..3 as torch's nn.Sequential(Linear, GELU, Norm, Linear): the same param names.
        self.emb_g = [nn.Linear(cfg.global_features, dg), nn.GELU(), Norm(cfg.norm, dg),
                      nn.Linear(dg, dg)]
        self.blocks = [HexBlock(cfg, (i + 1) % cfg.global_every == 0, rng) for i in range(cfg.depth)]
        self.attention = [AttentionBlock(cfg, rng) for _ in range(cfg.attention_layers)]
        if cfg.attention_layers:
            self.token_type = mx.array(rng.standard_normal((2, d)).astype(np.float32) * 0.02)
        self.norm_c, self.norm_t, self.norm_g = Norm(cfg.norm, d), Norm(cfg.norm, d), Norm(cfg.norm, dg)
        self.ctx = nn.Linear(dg, d, bias=False)
        n_corner = 2 + (OWN_CORNER_CLASSES if cfg.aux_heads else 0)
        n_edge = 1 + (OWN_EDGE_CLASSES if cfg.aux_heads else 0)
        self.h_corner, self.o_corner = nn.Linear(d, d), _orthogonal(nn.Linear(d, n_corner), 0.01, rng)
        self.h_edge, self.h_edgef = nn.Linear(d, d), nn.Linear(h, d, bias=False)
        self.o_edge = _orthogonal(nn.Linear(d, n_edge), 0.01, rng)
        self.h_tile, self.o_tile = nn.Linear(d, d), _orthogonal(nn.Linear(d, 1), 0.01, rng)
        self.norm_pool = Norm(cfg.norm, 4 * d)
        # Indices as torch's nn.Sequential(Linear, Norm, GELU, Linear, GELU).
        self.trunk = [nn.Linear(dg + 4 * d, cfg.head), Norm(cfg.norm, cfg.head), nn.GELU(),
                      nn.Linear(cfg.head, cfg.head), nn.GELU()]
        self._global_sections = cfg.global_sections
        self.o_glob = _orthogonal(nn.Linear(cfg.head, sum(k for _, k in self._global_sections)), 0.01, rng)
        self.o_value = _orthogonal(nn.Linear(cfg.head, 1), 0.01, rng)
        if cfg.aux_heads:
            self._aux_sizes = [("vp_margin", 2 * cfg.vp_margin_max + 1), ("turns_left", len(cfg.turn_bins))]
            self.o_aux = _orthogonal(nn.Linear(cfg.head, sum(k for _, k in self._aux_sizes)), 0.01, rng)
        self._topo = _topology()

    # ---- inputs ---------------------------------------------------------------------------------

    def split_flat(self, x: mx.array) -> GraphInputs:
        c = self.cfg
        if x.shape[-1] != c.flat_size:
            raise ValueError(f"flat input has {x.shape[-1]} features, the net {c.flat_size}")
        b = x.shape[0]
        i0 = C * c.corner_features
        i1 = i0 + E * c.edge_features
        i2 = i1 + T * c.tile_features
        return GraphInputs(x[:, :i0].reshape(b, C, -1), x[:, i0:i1].reshape(b, E, -1),
                           x[:, i1:i2].reshape(b, T, -1), x[:, i2:])

    def _inputs(self, x) -> GraphInputs:
        if isinstance(x, (mx.array, np.ndarray)):
            x = self.split_flat(mx.array(x))
        x = GraphInputs(*(mx.array(t) if not isinstance(t, mx.array) else t for t in x))
        dtype = self.compute_dtype or self.emb_c.weight.dtype
        if self.cfg.input_transform == "log1p":
            return GraphInputs(*(mx.log1p(t.astype(mx.float32)).astype(dtype) for t in x))
        return GraphInputs(*(t.astype(dtype) for t in x))

    # ---- body -----------------------------------------------------------------------------------

    def _emb_g(self, xg, fused):
        l0, _, norm, l3 = self.emb_g
        return l3(norm(nn.gelu(l0(xg)), None, fused))

    def _trunk(self, x, fused):
        l0, norm, _, l3, _ = self.trunk
        return nn.gelu(l3(nn.gelu(norm(l0(x), None, fused))))

    def _attend(self, hc, ht, fused):
        tokens = mx.concatenate([hc + self.token_type[0], ht + self.token_type[1]], 0)
        for block in self.attention:
            tokens = block(tokens, fused)
        return tokens[:C], tokens[C:]

    def kernels_active(self, x: GraphInputs) -> bool:
        return K.available(x.corners, self.use_kernels)

    def _body(self, x: GraphInputs):
        """-> (ac, at, ag, ze, z, fused?) as graphnet.GraphNet._body plus the path flag."""
        fused = self.kernels_active(x)
        nk = self.norm_kernels if self.norm_kernels is not None else x.corners.dtype == mx.float16
        nk = fused and nk
        hc = self.emb_c(x.corners.swapaxes(0, 1))  # (C, B, d)
        ht = self.emb_t(x.tiles.swapaxes(0, 1))
        ze = self.emb_e(x.edges.swapaxes(0, 1))    # (E, B, h)
        g = self._emb_g(x.glob, nk)
        if fused:
            k = K.fused()
            sc = st = mx.zeros((self.cfg.width,), hc.dtype)
            for block in self.blocks:
                hc, ht, g, sc, st = block.fused(hc, ht, g, sc, st, ze, k, nk)
            if self.attention:
                hc, ht = self._attend(hc + sc, ht + st, nk)
                sc = st = None
            ac, at, ag = self.norm_c(hc, sc, nk), self.norm_t(ht, st, nk), self.norm_g(g, None, nk)
        else:
            m = self._topo.m
            zm = mx.concatenate([ze, ze], 0)
            for block in self.blocks:
                hc, ht, g = block(hc, ht, g, zm, m)
            if self.attention:
                hc, ht = self._attend(hc, ht, False)
            ac, at, ag = self.norm_c(hc), self.norm_t(ht), self.norm_g(g)
        pool = self.norm_pool(mx.concatenate([ac.mean(0), ac.max(0), at.mean(0), at.max(0)], -1),
                              None, nk)
        z = self._trunk(mx.concatenate([ag, pool], -1), nk)
        return ac, at, ag, ze, z, fused

    def features(self, x) -> mx.array:
        return self._body(self._inputs(x))[4]

    def _board_heads(self, ac, at, ag, ze, fused):
        """-> corner (B, C, n_corner), edge (B, E, n_edge), tile (B, T, 1)."""
        c = self.ctx(ag)
        if fused:
            k = K.fused()
            n, b, d = ac.shape
            w = mx.concatenate([self.h_corner.weight, self.h_edge.weight], 0).T
            p = (ac.reshape(n * b, d) @ w).reshape(n, b, -1)
            corner, edge = k.readouts(p, ze @ self.h_edgef.weight.T, c, self.h_corner.bias,
                                      self.o_corner.weight, self.o_corner.bias, self.h_edge.bias,
                                      self.o_edge.weight, self.o_edge.bias)
            tile = k.readout(at @ self.h_tile.weight.T, c, self.h_tile.bias, self.o_tile.weight,
                             self.o_tile.bias)
            return corner, edge, tile
        m = self._topo.m
        c = c[None]
        corner = self.o_corner(nn.gelu(self.h_corner(ac) + c)).swapaxes(0, 1)
        ends = _mix(m["edge_corner_sum"], ac)
        edge = self.o_edge(nn.gelu(self.h_edge(ends) + self.h_edgef(ze) + c)).swapaxes(0, 1)
        tile = self.o_tile(nn.gelu(self.h_tile(at) + c)).swapaxes(0, 1)
        return corner, edge, tile

    def outputs(self, x, aux: bool = True) -> dict[str, mx.array]:
        """logits, value_logit, value (and the aux heads). With compute_dtype set, the network
        runs in that dtype on casts of its parameters; outputs and gradients are float32."""
        dt = self.compute_dtype
        if dt is None or dt == self.emb_c.weight.dtype:
            return self._outputs(x, aux)
        # Backward, the network sees the gradient of `scale` times the loss: at a batch mean the
        # gradient of one row is 1/B of its own size, below float16's range for a large B.
        scale = float((x[0] if isinstance(x, (tuple, list)) else x).shape[0]) * self.grad_scale
        master = self.parameters()
        self.update(tree_map(lambda p: _to_compute(p, dt, scale), master))
        try:
            out = self._outputs(x, aux)
        finally:
            self.update(master)
        out = {k: _from_compute(v, scale) for k, v in out.items() if k != "value"}
        out["value"] = mx.sigmoid(out["value_logit"])
        return out

    def _outputs(self, x, aux: bool) -> dict[str, mx.array]:
        ac, at, ag, ze, z, fused = self._body(self._inputs(x))
        corner, edge, tile = self._board_heads(ac, at, ag, ze, fused)
        glob = self.o_glob(z)
        parts, at_ = {}, 0
        for name, k in self._global_sections:
            parts[name] = glob[:, at_:at_ + k]
            at_ += k
        parts.update(settlement=corner[..., 0], city=corner[..., 1], edge=edge[..., 0], tile=tile[..., 0])
        value_logit = self.o_value(z)[:, 0]
        out = {"logits": mx.concatenate([parts[n] for n, _, _ in self.cfg.mask_sections], -1),
               "value_logit": value_logit, "value": mx.sigmoid(value_logit)}
        if self.cfg.aux_heads and aux:
            a, at_ = self.o_aux(z), 0
            for name, k in self._aux_sizes:
                out[name] = a[:, at_:at_ + k]
                at_ += k
            out["own_corner"] = corner[..., 2:]
            out["own_edge"] = edge[..., 1:]
        return out

    def __call__(self, x) -> mx.array:
        return self.outputs(x, aux=False)["logits"]

    def logits_and_value(self, x) -> tuple[mx.array, mx.array]:
        out = self.outputs(x, aux=False)
        return out["logits"], out["value"]


# ---- helpers, save / load ------------------------------------------------------------------------

def num_params(net: nn.Module) -> int:
    return sum(v.size for _, v in tree_flatten(net.parameters()))


def state_dict(net: GraphNet) -> dict[str, mx.array]:
    """Flat name -> array, the same names as the PyTorch GraphNet's state_dict."""
    return dict(tree_flatten(net.parameters()))


def load_state_dict(net: GraphNet, sd: dict[str, mx.array], strict: bool = True) -> None:
    """Loads a flat name -> array dict; strict: names and shapes must match exactly."""
    own = state_dict(net)
    if strict:
        missing, extra = sorted(set(own) - set(sd)), sorted(set(sd) - set(own))
        if missing or extra:
            raise KeyError(f"state dict mismatch: missing {missing}, unexpected {extra}")
        bad = [k for k in own if tuple(own[k].shape) != tuple(sd[k].shape)]
        if bad:
            raise ValueError(f"shape mismatch: {[(k, own[k].shape, sd[k].shape) for k in bad]}")
    net.update(tree_unflatten([(k, mx.array(v).astype(own[k].dtype)) for k, v in sd.items() if k in own]))
    mx.eval(net.parameters())


FORMAT = "graphnet-mlx"
FORMAT_VERSION = 1


def _config_json(cfg: GraphConfig) -> dict:
    from dataclasses import asdict
    d = asdict(cfg)
    d["turn_bins"] = list(d["turn_bins"])
    d["mask_sections"] = [list(s) for s in d["mask_sections"]]
    return d


def save(net: GraphNet, path: str | Path, meta: dict | None = None) -> None:
    """path.safetensors (weights, torch names) + path.safetensors.json (format, config, meta)."""
    path = Path(path)
    if path.suffix != ".safetensors":
        path = path.with_name(path.name + ".safetensors")
    mx.save_safetensors(str(path), state_dict(net))
    with open(str(path) + ".json", "w") as f:
        json.dump({"format": FORMAT, "version": FORMAT_VERSION, "config": _config_json(net.cfg),
                   "meta": meta or {}}, f, indent=1)


def load(path: str | Path, use_kernels: bool = True) -> tuple[GraphNet, dict]:
    path = Path(path)
    if path.suffix != ".safetensors":
        path = path.with_name(path.name + ".safetensors")
    with open(str(path) + ".json") as f:
        info = json.load(f)
    if info.get("format") != FORMAT or info.get("version") != FORMAT_VERSION:
        raise ValueError(f"{path} is not a {FORMAT} v{FORMAT_VERSION} file")
    cfg = info["config"]
    cfg["turn_bins"] = tuple(cfg["turn_bins"])
    cfg["mask_sections"] = tuple(tuple(s) for s in cfg["mask_sections"])
    net = GraphNet(GraphConfig(**cfg), use_kernels=use_kernels)
    load_state_dict(net, mx.load(str(path)))
    return net, info["meta"]


def random_inputs(cfg: GraphConfig, batch: int, seed: int = 0) -> GraphInputs:
    rng = np.random.default_rng(seed)
    r = lambda *s: mx.array(rng.random(s, dtype=np.float32))  # noqa: E731
    return GraphInputs(r(batch, C, cfg.corner_features), r(batch, E, cfg.edge_features),
                       r(batch, T, cfg.tile_features), r(batch, cfg.global_features))


assert set(BOARD_SECTIONS) == {"settlement", "city", "edge", "tile"}
