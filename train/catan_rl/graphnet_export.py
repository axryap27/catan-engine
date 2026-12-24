"""Exporting a GraphNet (graphnet.py) for the C++ inference code (infer/: catan::GraphNet).

The format is infer/include/catan/graphnet.h's (little-endian, version 1):

    b"CATANGRF"                                   magic, 8 bytes
    version, feature_version,
    corner_features, edge_features, tile_features, global_features,
    width, hidden, global_width, depth, global_every, head,
    norm (0 LayerNorm, 1 RMSNorm)                 13 x uint32
    norm_eps                                      float32
    attention_layers, attention_heads,
    input_transform (0 none, 1 log1p), sections   4 x uint32
    per mask section, in mask order: name (12 bytes, NUL-padded), size (uint32)
    float32 tensors in torch's layout (a Linear weight is (out, in), row-major), in the order of
    the module's parameters() (graphnet.h lists them), except: o_corner keeps only its first 2
    rows (settlement, city), o_edge only its first row (the road), and the aux heads (o_aux, the
    own_corner / own_edge rows) are left out: the C++ forward pass computes only what play needs,
    the policy logits and the value logit.

The C++ reader checks the magic, version, every size against the file's length, the board
sections' sizes, and that every weight is finite. to_bytes refuses a net the C++ forward pass
would compute differently (another norm or eps somewhere, a module that is not the one
graphnet.py builds). It needs no compiled engine; export.to_bytes / export.write dispatch here for
a GraphNet.
"""

from __future__ import annotations

import struct
from pathlib import Path

import torch
from torch import nn

from catan_rl import graphnet as G

MAGIC = b"CATANGRF"
VERSION = 1
HEADER = struct.Struct("<8s13If4I")  # magic, 13 uint32 (version .. norm), eps, 4 uint32
SECTION = struct.Struct("<12sI")
FIELDS = ("magic", "version", "feature_version", "corner_features", "edge_features",
          "tile_features", "global_features", "width", "hidden", "global_width", "depth",
          "global_every", "head", "norm", "norm_eps", "attention_layers", "attention_heads",
          "input_transform", "sections")


def _norm_eps(m: nn.Module) -> float:
    if isinstance(m, nn.LayerNorm):
        return float(m.eps)
    # RMSNorm(eps=None) uses the input dtype's epsilon; GraphNet runs float32.
    return float(m.eps) if m.eps is not None else float(torch.finfo(torch.float32).eps)


class _Writer:
    def __init__(self, cfg: G.GraphConfig):
        self.cfg = cfg
        self.tensors: list[torch.Tensor] = []
        self.eps: float | None = None
        self.layer = cfg.norm == "layer"

    def norm(self, m: nn.Module, dim: int, name: str) -> None:
        if self.layer:
            ok = (type(m) is nn.LayerNorm and tuple(m.normalized_shape) == (dim,)
                  and m.elementwise_affine and m.bias is not None)
        else:
            ok = (type(m) is nn.RMSNorm and tuple(m.normalized_shape) == (dim,)
                  and m.elementwise_affine)
        if not ok:
            raise ValueError(f"{name} is not a {self.cfg.norm} norm of width {dim} with affine "
                             f"weights")
        eps = _norm_eps(m)
        if self.eps is None:
            self.eps = eps
        elif eps != self.eps:
            raise ValueError(f"{name} has eps {eps}, other norms {self.eps}: the C++ forward pass "
                             f"uses one eps")
        self.tensors.append(m.weight)
        if self.layer:
            self.tensors.append(m.bias)

    def linear(self, m: nn.Module, n_in: int, n_out: int, bias: bool, name: str,
               rows: int | None = None) -> None:
        """A Linear(n_in, n_out); rows: keep only the first `rows` outputs."""
        if not (type(m) is nn.Linear and m.in_features == n_in and m.out_features == n_out
                and (m.bias is not None) == bias):
            raise ValueError(f"{name} is not Linear({n_in}, {n_out}, bias={bias})")
        k = n_out if rows is None else rows
        self.tensors.append(m.weight[:k])
        if bias:
            self.tensors.append(m.bias[:k])


def _check_gelu(m: nn.Module, name: str) -> None:
    if type(m) is not nn.GELU or m.approximate != "none":
        raise ValueError(f"{name} is not an exact nn.GELU()")


def tensors(net: G.GraphNet) -> tuple[float, list[torch.Tensor]]:
    """(norm eps, the tensors in file order) of a GraphNet. ValueError if the C++ forward pass
    would compute it differently."""
    if not isinstance(net, G.GraphNet):
        raise ValueError(f"not a graphnet.GraphNet: {type(net).__name__}")
    cfg = net.cfg
    d, h, dg, hd = cfg.width, cfg.hidden, cfg.global_width, cfg.head
    w = _Writer(cfg)
    w.linear(net.emb_c, cfg.corner_features, d, True, "emb_c")
    w.linear(net.emb_t, cfg.tile_features, d, True, "emb_t")
    w.linear(net.emb_e, cfg.edge_features, h, True, "emb_e")
    if len(net.emb_g) != 4:
        raise ValueError("emb_g is not Linear, GELU, Norm, Linear")
    w.linear(net.emb_g[0], cfg.global_features, dg, True, "emb_g.0")
    _check_gelu(net.emb_g[1], "emb_g.1")
    w.norm(net.emb_g[2], dg, "emb_g.2")
    w.linear(net.emb_g[3], dg, dg, True, "emb_g.3")
    if len(net.blocks) != cfg.depth:
        raise ValueError(f"net has {len(net.blocks)} blocks, its config {cfg.depth}")
    for i, b in enumerate(net.blocks):
        n = f"blocks.{i}"
        if type(b) is not G.HexBlock:
            raise ValueError(f"{n} is not a graphnet.HexBlock")
        if b.update_global != ((i + 1) % cfg.global_every == 0):
            raise ValueError(f"{n}.update_global disagrees with global_every")
        w.norm(b.norm_c, d, f"{n}.norm_c")
        w.norm(b.norm_t, d, f"{n}.norm_t")
        w.norm(b.norm_g, dg, f"{n}.norm_g")
        w.linear(b.self_c, d, h, True, f"{n}.self_c")
        w.linear(b.msg_c, d, h, False, f"{n}.msg_c")
        w.linear(b.tile_c, d, h, False, f"{n}.tile_c")
        w.linear(b.self_t, d, h, True, f"{n}.self_t")
        w.linear(b.corner_t, d, h, False, f"{n}.corner_t")
        w.linear(b.glob, dg, h, False, f"{n}.glob")
        w.linear(b.out_c, h, d, True, f"{n}.out_c")
        w.linear(b.out_t, h, d, True, f"{n}.out_t")
        if b.update_global:
            w.norm(b.norm_pool, 4 * d, f"{n}.norm_pool")
            w.linear(b.up_g, 4 * d, dg, True, f"{n}.up_g")
    if len(net.attention) != cfg.attention_layers:
        raise ValueError(f"net has {len(net.attention)} attention layers, its config "
                         f"{cfg.attention_layers}")
    for i, a in enumerate(net.attention):
        n = f"attention.{i}"
        if type(a) is not G.AttentionBlock or a.heads != cfg.attention_heads:
            raise ValueError(f"{n} is not a graphnet.AttentionBlock of {cfg.attention_heads} heads")
        w.norm(a.norm1, d, f"{n}.norm1")
        w.norm(a.norm2, d, f"{n}.norm2")
        w.linear(a.qkv, d, 3 * d, True, f"{n}.qkv")
        w.linear(a.out, d, d, True, f"{n}.out")
        w.linear(a.ff_in, d, 2 * d, True, f"{n}.ff_in")
        w.linear(a.ff_out, 2 * d, d, True, f"{n}.ff_out")
    if cfg.attention_layers:
        if tuple(net.token_type.shape) != (2, d):
            raise ValueError(f"token_type is not (2, {d})")
        w.tensors.append(net.token_type)
    w.norm(net.norm_c, d, "norm_c")
    w.norm(net.norm_t, d, "norm_t")
    w.norm(net.norm_g, dg, "norm_g")
    w.linear(net.ctx, dg, d, False, "ctx")
    n_corner = 2 + (G.OWN_CORNER_CLASSES if cfg.aux_heads else 0)
    n_edge = 1 + (G.OWN_EDGE_CLASSES if cfg.aux_heads else 0)
    w.linear(net.h_corner, d, d, True, "h_corner")
    w.linear(net.o_corner, d, n_corner, True, "o_corner", rows=2)
    w.linear(net.h_edge, d, d, True, "h_edge")
    w.linear(net.h_edgef, h, d, False, "h_edgef")
    w.linear(net.o_edge, d, n_edge, True, "o_edge", rows=1)
    w.linear(net.h_tile, d, d, True, "h_tile")
    w.linear(net.o_tile, d, 1, True, "o_tile")
    w.norm(net.norm_pool, 4 * d, "norm_pool")
    t = net.trunk
    if len(t) != 5:
        raise ValueError("trunk is not Linear, Norm, GELU, Linear, GELU")
    w.linear(t[0], dg + 4 * d, hd, True, "trunk.0")
    w.norm(t[1], hd, "trunk.1")
    _check_gelu(t[2], "trunk.2")
    w.linear(t[3], hd, hd, True, "trunk.3")
    _check_gelu(t[4], "trunk.4")
    n_glob = sum(k for _, k in cfg.global_sections)
    w.linear(net.o_glob, hd, n_glob, True, "o_glob")
    w.linear(net.o_value, hd, 1, True, "o_value")
    # The C++ code builds the topology from its own tables; a net whose buffers say otherwise
    # would compute something else there.
    for name, matrix in G.topo.dense().items():
        if not torch.equal(getattr(net, name).detach().cpu(), torch.from_numpy(matrix)):
            raise ValueError(f"net.{name} is not topology_tensors.dense()[{name!r}]")
    eps = w.eps if w.eps is not None else 1e-5
    return eps, w.tensors


def to_bytes(net: G.GraphNet, feature_version: int = 0) -> bytes:
    """The weights file of `net` (on any device), as bytes. feature_version: the graph encoder's
    version the net was trained on (0: unset), stored for the caller to check."""
    eps, ts = tensors(net)
    cfg = net.cfg
    if len(cfg.mask_sections) == 0:
        raise ValueError("no mask sections")
    head = HEADER.pack(MAGIC, VERSION, feature_version, cfg.corner_features, cfg.edge_features,
                       cfg.tile_features, cfg.global_features, cfg.width, cfg.hidden,
                       cfg.global_width, cfg.depth, cfg.global_every, cfg.head,
                       0 if cfg.norm == "layer" else 1, eps, cfg.attention_layers,
                       cfg.attention_heads, 0 if cfg.input_transform == "none" else 1,
                       len(cfg.mask_sections))
    sections = b""
    for name, _, size in cfg.mask_sections:
        raw = name.encode()
        if len(raw) > 12:
            raise ValueError(f"section name {name!r} is longer than 12 bytes")
        sections += SECTION.pack(raw, size)
    with torch.no_grad():
        floats = b"".join(t.detach().to("cpu", torch.float32).contiguous().numpy()
                          .astype("<f4", copy=False).ravel().tobytes() for t in ts)
    return head + sections + floats


def write(net: G.GraphNet, path: str | Path, feature_version: int = 0) -> None:
    Path(path).write_bytes(to_bytes(net, feature_version))


def header(data: bytes) -> dict:
    """The fixed header fields and the section table of a GraphNet weights file."""
    out = dict(zip(FIELDS, HEADER.unpack_from(data)))
    at = HEADER.size
    out["mask_sections"] = []
    for _ in range(out["sections"]):
        name, size = SECTION.unpack_from(data, at)
        out["mask_sections"].append((name.rstrip(b"\0").decode(), size))
        at += SECTION.size
    return out


def from_bytes(data: bytes) -> G.GraphNet:
    """The net of a weights file (to_bytes' inverse). The file has no aux heads, so neither does it."""
    h = header(data)
    if h["magic"] != MAGIC or h["version"] != VERSION:
        raise ValueError("not a GraphNet weights file of this version")
    at, sections = 0, []
    for name, size in h["mask_sections"]:
        sections.append((name, at, size))
        at += size
    net = G.GraphNet(G.GraphConfig(
        corner_features=h["corner_features"], edge_features=h["edge_features"],
        tile_features=h["tile_features"], global_features=h["global_features"], width=h["width"],
        hidden=h["hidden"], global_width=h["global_width"], depth=h["depth"],
        global_every=h["global_every"], head=h["head"], norm="layer" if h["norm"] == 0 else "rms",
        attention_layers=h["attention_layers"], attention_heads=h["attention_heads"],
        mask_sections=tuple(sections), aux_heads=False))
    at = HEADER.size + SECTION.size * h["sections"]
    with torch.no_grad():
        for t in tensors(net)[1]:       # the net's own tensors, in file order
            t.copy_(torch.frombuffer(bytearray(data[at:at + 4 * t.numel()]), dtype=torch.float32)
                    .view(t.shape))
            at += 4 * t.numel()
    if to_bytes(net, h["feature_version"]) != data:     # config fields this function does not know
        raise ValueError("this weights file does not survive a round trip")
    return net


__all__ = ["MAGIC", "VERSION", "HEADER", "to_bytes", "from_bytes", "write", "header", "tensors"]
