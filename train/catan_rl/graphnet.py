"""GraphNet: a board-graph policy/value network (message passing over corners, edges and tiles).

The MLP (policy.PolicyNet) and TileNet (tiles.py) read encode.h's flat observation. GraphNet
reads the board as a graph, with one state per corner and per tile, updated by messages along
the board's fixed adjacency, after jvstokes/catan's HexNet (an MLX net for 1v1 Catan; this is a
PyTorch rewrite for our action layout, not a port of its weights).

Inputs: four structured float tensors, from an encoder still to be written (GraphConfig gives
their widths; the comment above PROPOSED_SIZES lists the proposed 1v1 features)

    corners (B, 54, Fc)     edges (B, 72, Fe)     tiles (B, 19, Ft)     glob (B, Fg)

or one flat (B, 54 Fc + 72 Fe + 19 Ft + Fg) tensor in that order (split_flat), so an Agent
can call net(obs) as it calls a PolicyNet. Entity ids are topology.h's (topology_tensors).

Architecture (width d, message width h, global width dg):

    embed        corner, tile: Linear -> d.  edge: Linear -> h (z_e, fixed through the net).
                 glob: Linear -> GELU -> Norm -> Linear, width dg.
    HexBlock x depth, pre-norm residual (Norm = LayerNorm, or RMSNorm with norm="rms"):
        a_v = Norm(h_v), a_t = Norm(h_t), g' = W_g Norm(g)
        u_v = W_s a_v + mean_{u ~ v} GELU(W_m a_u + z_uv) + mean_{t ∋ v} W_t a_t + g'
        u_t = W_s' a_t + mean_{v ∈ t} W_c a_v + g'
        h_v += W_o GELU(u_v),   h_t += W_o' GELU(u_t)
        every `global_every`-th block: g += W GELU(Norm([mean, max of h_v; mean, max of h_t]))
    attention    optional (attention_layers > 0): pre-norm transformer blocks over all 73
                 corner and tile tokens (plus a learned corner/tile type embedding)
    trunk        z = GELU(Linear(GELU(Norm(Linear([Norm(g); Norm(pools)])))))   width `head`

Every topology op is one matmul with a fixed dense matrix (topology_tensors.dense(), buffers
that are not saved), entity-major: (N, B, d) states, (A @ x.view(N, B * d)). There are no
position embeddings, so the whole net is equivariant under the board's 12 symmetries: permute
the inputs' corners, edges and tiles and the board logits permute the same way, the rest is
unchanged (tests/test_graphnet.py checks a rotation and a reflection).

Outputs, in our engine's mask layout (encode.h: ce.MASK_SECTIONS), so actions.py's two-part
masked distribution consumes `logits` unchanged:

    settlement[v], city[v]   corner head: Linear(GELU(W a_v + c)) -> 2 channels, c = W_c Norm(g)
    edge[e]                  edge head: Linear(GELU(W (a_u + a_w) + W' z_e + c)), u, w = e's ends
    tile[t]                  tile head: Linear(GELU(W a_t + c))
    type (13), devcard (5), player, resource (5)
                             one Linear from the trunk z, split in mask order. These are the
                             "global" actions: a type logit, then (actions.py) the argument
                             logits of the type's section. Every section's logit sits at
                             MASK_SECTIONS[name][0] + arg, whatever the section sizes (the
                             player section shrinks if the 1v1 encoder declares fewer seats).

    value_logit (B,)         win logit for the side to move: P(win) = sigmoid(value_logit).
                             A logit rather than tanh: our reward "win" is 0/1, BCE on a logit is
                             the calibrated loss for it, its gradient never vanishes at
                             confident wrong predictions (tanh + MSE's does), and search reads
                             a probability. logits_and_value gives P(win) in [0, 1], the "win"
                             return scale, for the existing actor-critic losses.
    aux (aux_heads=True)     vp_margin (B, 2M + 1) logits over final margin -M..M (me - op);
                             turns_left (B, len(turn_bins)) logits over bins of remaining turns;
                             own_corner (B, 54, 5) final owner per corner (empty, my settlement,
                             my city, op settlement, op city), own_edge (B, 72, 3) (empty, mine,
                             op's). aux_loss() weights them; all are trained only on samples
                             whose game has ended (a per-sample weight).

The policy and value outputs start tiny (orthogonal init, gain 0.01, zero bias), as PolicyNet's:
an untrained net plays like the random bot and says P(win) = 0.5. Residual outputs start small
(gain 0.1), so each block starts near the identity but gradients reach every weight at once.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from catan_rl import topology_tensors as topo

C, E, T = topo.NUM_CORNERS, topo.NUM_EDGES, topo.NUM_TILES

# encode.h's current mask layout (name, start, size): ce.MASK_SECTIONS. Used when the engine
# is not importable; tests check it against ce.
DEFAULT_MASK_SECTIONS: tuple[tuple[str, int, int], ...] = (
    ("type", 0, 13), ("settlement", 13, 54), ("city", 67, 54), ("edge", 121, 72),
    ("tile", 193, 19), ("devcard", 212, 5), ("player", 217, 3), ("resource", 220, 5))
BOARD_SECTIONS = {"settlement": C, "city": C, "edge": E, "tile": T}
OWN_CORNER_CLASSES = 5   # empty, my settlement, my city, op settlement, op city
OWN_EDGE_CLASSES = 3     # empty, my road, op road


def engine_mask_sections() -> tuple[tuple[str, int, int], ...]:
    """ce.MASK_SECTIONS as (name, start, size) in mask order, or DEFAULT_MASK_SECTIONS if the
    engine is not built."""
    try:
        from catan_rl.engine import ce
    except ImportError:
        return DEFAULT_MASK_SECTIONS
    return tuple(sorted(((n, int(s), int(k)) for n, (s, k) in ce.MASK_SECTIONS.items()),
                        key=lambda x: x[1]))


@dataclass
class GraphConfig:
    corner_features: int
    edge_features: int
    tile_features: int
    global_features: int
    width: int = 64              # d: corner and tile state width
    hidden: int = 64             # h: message / block inner width, and the edge embedding
    global_width: int = 128      # dg
    depth: int = 6               # HexBlocks
    global_every: int = 2        # the global stream is updated after every n-th block
    head: int = 144              # trunk width (global actions, value, aux)
    norm: str = "layer"          # "layer" or "rms"
    attention_layers: int = 0    # transformer blocks over all corner + tile tokens at the end
    attention_heads: int = 4
    input_transform: str = "none"  # "none" (encoder emits scaled floats) or "log1p" (counts)
    aux_heads: bool = True
    vp_margin_max: int = 15      # vp_margin classes: -M..M
    turn_bins: tuple[int, ...] = (0, 2, 4, 6, 9, 12, 16, 21, 28, 37, 50, 70)  # left edges
    mask_sections: tuple[tuple[str, int, int], ...] = field(default_factory=engine_mask_sections)

    def __post_init__(self):
        self.turn_bins = tuple(int(x) for x in self.turn_bins)
        self.mask_sections = tuple((str(n), int(s), int(k)) for n, s, k in self.mask_sections)
        if self.norm not in ("layer", "rms"):
            raise ValueError(f"norm must be 'layer' or 'rms', not {self.norm!r}")
        if self.input_transform not in ("none", "log1p"):
            raise ValueError(f"input_transform must be 'none' or 'log1p'")
        if self.attention_layers and self.width % self.attention_heads:
            raise ValueError("width must be a multiple of attention_heads")
        at = 0
        for name, start, size in self.mask_sections:
            if start != at:
                raise ValueError(f"mask sections must be contiguous: {self.mask_sections}")
            if name in BOARD_SECTIONS and size != BOARD_SECTIONS[name]:
                raise ValueError(f"section {name} has {size} entries, the board {BOARD_SECTIONS[name]}")
            at += size
        missing = set(BOARD_SECTIONS) - {n for n, _, _ in self.mask_sections}
        if missing:
            raise ValueError(f"mask sections lack {sorted(missing)}")

    @property
    def mask_size(self) -> int:
        return sum(size for _, _, size in self.mask_sections)

    @property
    def global_sections(self) -> list[tuple[str, int]]:
        """(name, size) of the sections the trunk's global Linear produces, in mask order."""
        return [(n, k) for n, _, k in self.mask_sections if n not in BOARD_SECTIONS]

    @property
    def flat_size(self) -> int:
        return (C * self.corner_features + E * self.edge_features + T * self.tile_features
                + self.global_features)


def _norm(kind: str, dim: int) -> nn.Module:
    return nn.LayerNorm(dim) if kind == "layer" else nn.RMSNorm(dim)


def _init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def mix(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """a (M, N) fixed matrix, x (N, B, d) entity-major states -> (M, B, d): one GEMM."""
    n, b, d = x.shape
    return (a @ x.reshape(n, b * d)).view(a.shape[0], b, d)


class HexBlock(nn.Module):
    def __init__(self, cfg: GraphConfig, update_global: bool):
        super().__init__()
        d, h, dg = cfg.width, cfg.hidden, cfg.global_width
        self.norm_c, self.norm_t, self.norm_g = (_norm(cfg.norm, d), _norm(cfg.norm, d),
                                                 _norm(cfg.norm, dg))
        self.self_c = nn.Linear(d, h)
        self.msg_c = nn.Linear(d, h, bias=False)
        self.tile_c = nn.Linear(d, h, bias=False)
        self.self_t = nn.Linear(d, h)
        self.corner_t = nn.Linear(d, h, bias=False)
        self.glob = nn.Linear(dg, h, bias=False)
        self.out_c = _init(nn.Linear(h, d), 0.1)
        self.out_t = _init(nn.Linear(h, d), 0.1)
        self.update_global = update_global
        if update_global:
            self.norm_pool = _norm(cfg.norm, 4 * d)
            self.up_g = _init(nn.Linear(4 * d, dg), 0.1)

    def forward(self, hc, ht, g, zm, m: dict[str, torch.Tensor]):
        """hc (C, B, d), ht (T, B, d), g (B, dg), zm (2E, B, h) directed edge embeddings."""
        ac, at = self.norm_c(hc), self.norm_t(ht)
        gb = self.glob(self.norm_g(g))[None]
        msgs = mix(m["dir_scatter"], F.gelu(mix(m["dir_gather"], self.msg_c(ac)) + zm))
        uc = self.self_c(ac) + msgs + mix(m["corner_tile"], self.tile_c(at)) + gb
        ut = self.self_t(at) + mix(m["tile_corner"], self.corner_t(ac)) + gb
        hc = hc + self.out_c(F.gelu(uc))
        ht = ht + self.out_t(F.gelu(ut))
        if self.update_global:
            pool = torch.cat([hc.mean(0), hc.amax(0), ht.mean(0), ht.amax(0)], -1)
            g = g + self.up_g(F.gelu(self.norm_pool(pool)))
        return hc, ht, g


class AttentionBlock(nn.Module):
    """Pre-norm transformer block over a token set (no positions: permutation-equivariant)."""

    def __init__(self, cfg: GraphConfig):
        super().__init__()
        d = cfg.width
        self.heads = cfg.attention_heads
        self.norm1, self.norm2 = _norm(cfg.norm, d), _norm(cfg.norm, d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = _init(nn.Linear(d, d), 0.1)
        self.ff_in = nn.Linear(d, 2 * d)
        self.ff_out = _init(nn.Linear(2 * d, d), 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (N, B, d) entity-major."""
        n, b, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, b, 3, self.heads, d // self.heads).permute(
            2, 1, 3, 0, 4)  # each (B, heads, N, d / heads)
        att = F.scaled_dot_product_attention(q, k, v)  # (B, heads, N, dh)
        x = x + self.out(att.permute(2, 0, 1, 3).reshape(n, b, d))
        return x + self.ff_out(F.gelu(self.ff_in(self.norm2(x))))


class GraphInputs(NamedTuple):
    corners: torch.Tensor  # (B, 54, Fc)
    edges: torch.Tensor    # (B, 72, Fe)
    tiles: torch.Tensor    # (B, 19, Ft)
    glob: torch.Tensor     # (B, Fg)


class GraphNet(nn.Module):
    """See the module docstring. forward(x) -> logits (B, mask_size), like PolicyNet;
    outputs(x) -> dict with logits, value_logit, value and (aux=True) the aux heads;
    logits_and_value(x) -> (logits, P(win)). x is a GraphInputs, a 4-tuple, or a flat tensor."""

    def __init__(self, cfg: GraphConfig):
        super().__init__()
        self.cfg = cfg
        d, h, dg = cfg.width, cfg.hidden, cfg.global_width
        self.emb_c = nn.Linear(cfg.corner_features, d)
        self.emb_t = nn.Linear(cfg.tile_features, d)
        self.emb_e = nn.Linear(cfg.edge_features, h)
        self.emb_g = nn.Sequential(nn.Linear(cfg.global_features, dg), nn.GELU(),
                                   _norm(cfg.norm, dg), nn.Linear(dg, dg))
        self.blocks = nn.ModuleList(HexBlock(cfg, (i + 1) % cfg.global_every == 0)
                                    for i in range(cfg.depth))
        self.attention = nn.ModuleList(AttentionBlock(cfg) for _ in range(cfg.attention_layers))
        if cfg.attention_layers:
            self.token_type = nn.Parameter(torch.randn(2, d) * 0.02)  # corner, tile
        self.norm_c, self.norm_t, self.norm_g = (_norm(cfg.norm, d), _norm(cfg.norm, d),
                                                 _norm(cfg.norm, dg))
        # Board heads.
        self.ctx = nn.Linear(dg, d, bias=False)
        n_corner = 2 + (OWN_CORNER_CLASSES if cfg.aux_heads else 0)
        n_edge = 1 + (OWN_EDGE_CLASSES if cfg.aux_heads else 0)
        self.h_corner, self.o_corner = nn.Linear(d, d), _init(nn.Linear(d, n_corner), 0.01)
        self.h_edge, self.h_edgef = nn.Linear(d, d), nn.Linear(h, d, bias=False)
        self.o_edge = _init(nn.Linear(d, n_edge), 0.01)
        self.h_tile, self.o_tile = nn.Linear(d, d), _init(nn.Linear(d, 1), 0.01)
        # Trunk and global heads.
        self.norm_pool = _norm(cfg.norm, 4 * d)
        self.trunk = nn.Sequential(nn.Linear(dg + 4 * d, cfg.head), _norm(cfg.norm, cfg.head),
                                   nn.GELU(), nn.Linear(cfg.head, cfg.head), nn.GELU())
        self._global_sections = cfg.global_sections
        self.o_glob = _init(nn.Linear(cfg.head, sum(k for _, k in self._global_sections)), 0.01)
        self.o_value = _init(nn.Linear(cfg.head, 1), 0.01)
        if cfg.aux_heads:
            self._aux_sizes = [("vp_margin", 2 * cfg.vp_margin_max + 1),
                               ("turns_left", len(cfg.turn_bins))]
            self.o_aux = _init(nn.Linear(cfg.head, sum(k for _, k in self._aux_sizes)), 0.01)
        self._matrix_names = tuple(topo.dense())
        for name, matrix in topo.dense().items():
            self.register_buffer(name, torch.from_numpy(matrix.copy()), persistent=False)

    # ---- inputs ---------------------------------------------------------------------------

    def split_flat(self, x: torch.Tensor) -> GraphInputs:
        """(B, flat_size) -> GraphInputs (views)."""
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
        if isinstance(x, torch.Tensor):
            x = self.split_flat(x)
        x = GraphInputs(*x)
        dtype = self.emb_c.weight.dtype
        if self.cfg.input_transform == "log1p":
            return GraphInputs(*(torch.log1p(t.to(dtype)) for t in x))
        return GraphInputs(*(t.to(dtype) for t in x))

    # ---- body -----------------------------------------------------------------------------

    def _matrices(self) -> dict[str, torch.Tensor]:
        return {n: getattr(self, n) for n in self._matrix_names}

    def _body(self, x: GraphInputs):
        m = self._matrices()
        hc = self.emb_c(x.corners.transpose(0, 1))  # (C, B, d), entity-major
        ht = self.emb_t(x.tiles.transpose(0, 1))
        ze = self.emb_e(x.edges.transpose(0, 1))    # (E, B, h)
        zm = torch.cat([ze, ze], 0)                 # (2E, B, h): both directions
        g = self.emb_g(x.glob)
        for block in self.blocks:
            hc, ht, g = block(hc, ht, g, zm, m)
        if self.attention:
            tokens = torch.cat([hc + self.token_type[0], ht + self.token_type[1]], 0)
            for block in self.attention:
                tokens = block(tokens)
            hc, ht = tokens[:C], tokens[C:]
        ac, at, ag = self.norm_c(hc), self.norm_t(ht), self.norm_g(g)
        pool = self.norm_pool(torch.cat([ac.mean(0), ac.amax(0), at.mean(0), at.amax(0)], -1))
        z = self.trunk(torch.cat([ag, pool], -1))
        return ac, at, ag, ze, z

    def features(self, x) -> torch.Tensor:
        """The trunk's output z (B, head): what the global, value and aux heads read."""
        return self._body(self._inputs(x))[-1]

    def outputs(self, x, aux: bool = True) -> dict[str, torch.Tensor]:
        ac, at, ag, ze, z = self._body(self._inputs(x))
        m = self._matrices()
        c = self.ctx(ag)[None]
        corner = self.o_corner(F.gelu(self.h_corner(ac) + c)).transpose(0, 1)   # (B, C, n)
        ends = mix(m["edge_corner_sum"], ac)
        edge = self.o_edge(F.gelu(self.h_edge(ends) + self.h_edgef(ze) + c)).transpose(0, 1)
        tile = self.o_tile(F.gelu(self.h_tile(at) + c)).transpose(0, 1)
        parts = dict(zip((n for n, _ in self._global_sections),
                         self.o_glob(z).split([k for _, k in self._global_sections], -1)))
        parts.update(settlement=corner[..., 0], city=corner[..., 1], edge=edge[..., 0],
                     tile=tile[..., 0])
        value_logit = self.o_value(z).squeeze(-1)
        out = {"logits": torch.cat([parts[n] for n, _, _ in self.cfg.mask_sections], -1),
               "value_logit": value_logit, "value": torch.sigmoid(value_logit)}
        if self.cfg.aux_heads and aux:
            out.update(zip((n for n, _ in self._aux_sizes),
                           self.o_aux(z).split([k for _, k in self._aux_sizes], -1)))
            out["own_corner"] = corner[..., 2:]
            out["own_edge"] = edge[..., 1:]
        return out

    def forward(self, x) -> torch.Tensor:
        return self.outputs(x, aux=False)["logits"]

    def logits_and_value(self, x) -> tuple[torch.Tensor, torch.Tensor]:
        """(logits (B, mask_size), P(win) (B,) in [0, 1])."""
        out = self.outputs(x, aux=False)
        return out["logits"], out["value"]


# ---- losses ---------------------------------------------------------------------------------

def value_loss(value_logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE between P(win) = sigmoid(value_logit) and a target in [0, 1] (a 0/1 result or a
    lambda-return of reward "win", clipped to [0, 1])."""
    return F.binary_cross_entropy_with_logits(value_logit, target.clamp(0, 1).to(value_logit.dtype))


def vp_margin_class(margin: torch.Tensor, vp_margin_max: int) -> torch.Tensor:
    return margin.long().clamp(-vp_margin_max, vp_margin_max) + vp_margin_max


def turns_left_class(turns_left: torch.Tensor, turn_bins: tuple[int, ...]) -> torch.Tensor:
    edges = torch.tensor(turn_bins, device=turns_left.device)
    return torch.bucketize(turns_left.long().clamp(min=0), edges, right=True) - 1


AUX_WEIGHTS = {"vp_margin": 1.0, "turns_left": 0.5, "own_corner": 1.0, "own_edge": 0.5}


def aux_loss(out: dict[str, torch.Tensor], targets: dict[str, torch.Tensor],
             weight: torch.Tensor, weights: dict[str, float] | None = None
             ) -> tuple[torch.Tensor, dict[str, float]]:
    """Weighted sum of the aux heads' cross-entropies, each a mean over samples with weight > 0
    (weight (B,): 1 for samples whose game ended, 0 for the rest). targets hold class ids:
    vp_margin (B,) (vp_margin_class), turns_left (B,) (turns_left_class), own_corner (B, 54),
    own_edge (B, 72); a missing target is skipped. Returns (loss, per-head values)."""
    weights = AUX_WEIGHTS if weights is None else weights
    w = weight.to(out["value_logit"].dtype)
    denom = w.sum().clamp(min=1)
    total = out["value_logit"].new_zeros(())
    parts: dict[str, float] = {}
    for name, coef in weights.items():
        if name not in targets or name not in out or coef == 0:
            continue
        logits, target = out[name], targets[name].long()
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                             reduction="none").view(target.shape)
        if ce.dim() > 1:
            ce = ce.mean(dim=tuple(range(1, ce.dim())))
        loss = (ce * w).sum() / denom
        parts[name] = float(loss.detach())
        total = total + coef * loss
    return total, parts


# ---- save / load ----------------------------------------------------------------------------

FORMAT = "graphnet"
FORMAT_VERSION = 1


def num_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def param_breakdown(net: GraphNet) -> dict[str, int]:
    out: dict[str, int] = {}
    for name, p in net.named_parameters():
        parts = name.split(".")
        key = ".".join(parts[:2]) if parts[0] in ("blocks", "attention") else parts[0]
        out[key] = out.get(key, 0) + p.numel()
    return out


def save(net: GraphNet, path: str | Path, meta: dict | None = None) -> None:
    """One torch.save file: format, version, config, CPU state_dict, meta."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"format": FORMAT, "version": FORMAT_VERSION, "config": asdict(net.cfg),
                "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "meta": meta or {}}, tmp)
    tmp.replace(path)


def load(path: str | Path, device: str | torch.device = "cpu") -> tuple[GraphNet, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("format") != FORMAT or blob.get("version") != FORMAT_VERSION:
        raise ValueError(f"{path} is not a {FORMAT} v{FORMAT_VERSION} file")
    net = GraphNet(GraphConfig(**blob["config"]))
    net.load_state_dict(blob["state_dict"])
    return net.to(device), blob["meta"]


# ---- encoder proposal and benchmark ---------------------------------------------------------

# Proposed 1v1 encoder (all from the decider's view, "me" / "op"; floats scaled to about [0, 2]):
#   corner (38): occupancy me/op x settlement/city 4; open (distance rule) 1; touches my / op road
#     2; port one-hot (5 x 2:1, 3:1) 6; adjacent pips per resource /10 5; total pips /15 1;
#     robber adjacent 1; settle_ok me/op (legal now, cost aside) 2; roads-to-reach me/op one-hot
#     (0, 1, 2, 3, 4+/blocked) 10; live pips (robber tile excluded) 1; land tiles /3 1; distinct
#     resources /3 1; P(next roll pays here) 1; longest-road cut if settled here, op's / mine 2.
#   edge (8): road me/op 2; buildable now me/op 2; longest-road gain me/op /5 2; coastal 1; port 1.
#   tile (26): resource one-hot incl. desert 6; pips /5 1; number one-hot 10; robber 1; building
#     levels me/op /4 2; production lost if robbed me/op 2; robber may move here 1; robbing here
#     steals from op 1; robbing here hurts me 1; P(number on next roll) 1.
#   global (140): phase one-hot 11; my hand by resource 5, size 1; op hand by resource 5 (exact:
#     in 1v1 without player trades every transfer is public or involves me), size 1; my dev cards
#     playable 5 / bought this turn 5; op hidden dev count 1, bought this turn 1; played devs by
#     type me 5 / op 5; deck size 1; bank by resource 5; VP: my true, my public, op public, to win
#     4; LR / LA holder me/op 4; road length me/op 2; pieces left me/op 6; trade ratios me/op 10;
#     turn /100 1; dev played this turn 1; free roads 1; pending discards me/op 2; my turn 1; I
#     moved first 1; has rolled 1; last roll one-hot 11; next-roll distribution 11 (balanced dice;
#     uniform 2d6 otherwise); friendly-robber protection me/op 2; production per resource me/op
#     (robber excluded) 10; belief: E[op hidden devs by type] 5 (uniform over unseen cards, given
#     op has not already won), P(op hidden VP >= 1, >= vp_to_win - public) 2, E[op true VP] 1;
#     cards missing for road/settlement/city/dev me/op 8. Hidden-info-safe: nothing from op's
#     hidden dev cards or the deck order; those go to an optional critic-only block.
# The benchmark and the default param count use these sizes.
PROPOSED_SIZES = dict(corner_features=38, edge_features=8, tile_features=26, global_features=140)


def random_inputs(cfg: GraphConfig, batch: int, device="cpu", generator=None) -> GraphInputs:
    def r(*shape):
        return torch.rand(*shape, generator=generator).to(device)
    return GraphInputs(r(batch, C, cfg.corner_features), r(batch, E, cfg.edge_features),
                       r(batch, T, cfg.tile_features), r(batch, cfg.global_features))


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def benchmark(net: GraphNet, device: str, batches=(256, 1024, 4096), iters: int = 20,
              backward: bool = True, dtype=torch.float32) -> list[dict]:
    """Forward (inference_mode) and forward+backward samples/s per batch size."""
    dev = torch.device(device)
    net = net.to(dev)
    rows = []
    for b in batches:
        x = GraphInputs(*(t.to(dtype) for t in random_inputs(net.cfg, b, dev)))
        with torch.inference_mode():
            for _ in range(3):
                net(x)
            _sync(dev)
            t0 = time.perf_counter()
            for _ in range(iters):
                net(x)
            _sync(dev)
            fwd = b * iters / (time.perf_counter() - t0)
        row = {"batch": b, "forward_sps": fwd}
        if backward:
            def step():
                out = net.outputs(x)
                (out["logits"].float().logsumexp(-1).mean() + out["value_logit"].float().mean()
                 ).backward()
            for _ in range(2):
                step()
            _sync(dev)
            t0 = time.perf_counter()
            for _ in range(max(iters // 2, 3)):
                step()
            _sync(dev)
            row["train_sps"] = b * max(iters // 2, 3) / (time.perf_counter() - t0)
            net.zero_grad(set_to_none=True)
        rows.append(row)
    return rows


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="GraphNet param count and throughput")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--attention-layers", type=int, default=0)
    parser.add_argument("--norm", default="layer")
    args = parser.parse_args()
    net = GraphNet(GraphConfig(**PROPOSED_SIZES, attention_layers=args.attention_layers,
                               norm=args.norm))
    print(f"params {num_params(net):,}")
    for k, v in param_breakdown(net).items():
        print(f"  {k:14s} {v:8,}")
    if args.compile:
        net = torch.compile(net)
    for row in benchmark(net, args.device):
        print(row)
