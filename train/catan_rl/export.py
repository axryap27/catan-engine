"""Exporting a policy network for the C++ inference code (infer/: catan::Mlp and catan::TileNet,
ce.MlpNet and ce.TileNet).

C++ cannot read a torch checkpoint, so the weights go into a simple binary file of their own,
one format per architecture, told apart by the magic at the start. Little-endian:

The MLP (policy.PolicyNet, or actor_critic.ActorCriticNet: a PolicyNet with a value head), the
format of infer/include/catan/mlp.h:

    b"CATANMLP"                                  magic, 8 bytes
    version, encode_version, obs_size, mask_size, hidden, layers, has_value   7 x uint32
    float32 tensors, each in torch's own layout (a Linear weight is (out, in), row-major):
      per layer: Linear weight (hidden, in), Linear bias (hidden),
                 LayerNorm weight (hidden), LayerNorm bias (hidden)
      head weight (MASK_SIZE, hidden), head bias (MASK_SIZE)
      if has_value: value_head weight (1, hidden), value_head bias (1)

The tiles network (tiles.TileNet, or tiles.TileActorCriticNet with a value head), the format of
infer/include/catan/tilenet.h:

    b"CATANTIL"                                  magic, 8 bytes
    version, encode_version, obs_size, mask_size, hidden, layers, has_value,
    dim, heads, blocks, ff                       11 x uint32
    float32 tensors in torch's layout, in the order of net.parameters():
      position (TILES, dim) (the net's own parameter comes before its layers')
      tile_embed weight (dim, TILE_FEATURES), bias; tile_norm weight, bias
      per block: attn_norm weight, bias; qkv weight (3 dim, dim), bias; attn_out weight
                 (dim, dim), bias; mlp_norm weight, bias; mlp_in weight (ff, dim), bias;
                 mlp_out weight (dim, ff), bias
      final_norm weight, bias
      per trunk layer: Linear weight (hidden, in), bias, LayerNorm weight, bias
                 (in = 2 dim + the observation after the tile block, then hidden)
      head weight (MASK_SIZE, hidden), bias; board_head weight (BOARD_SCORES, dim), bias
      if has_value: value_head weight (1, hidden), bias (1)

The board map (tiles.board_map(), which board logit each tile score feeds) is not in the file:
it is a constant of the topology, and the C++ code builds the same matrix from its own
topology (ce.TileNet.board_map() returns it).

The board-graph network (graphnet.GraphNet) has a format of its own (magic b"CATANGRF", the
format of infer/include/catan/graphnet.h), written by graphnet_export.py: to_bytes and write
dispatch there for a GraphNet, and header() reads it. It is not loadable from Python yet (the
module does not expose catan::GraphNet); infer/'s graphnet_eval tool runs it.

The header says which network the numbers belong to, and the C++ reader checks it against its
own build (format version, the observation encoding's version, OBS_SIZE and MASK_SIZE) and the
file's length against the shape, so a file from another build or a truncated file is refused
with a message rather than misread. Either exporter refuses a network the C++ forward pass
would compute differently (another LayerNorm eps, another layer in the body, ...).
"""

import struct
from pathlib import Path

import torch
from torch import nn

from catan_rl import graphnet_export, tiles
from catan_rl.engine import ce
from catan_rl.graphnet import GraphNet
from catan_rl.policy import PolicyNet
from catan_rl.tiles import TileNet

MAGIC = b"CATANMLP"
VERSION = 1
HEADER = struct.Struct("<8s7I")  # magic, then the seven uint32 fields above
LAYER_NORM_EPS = 1e-5            # the only eps the C++ forward pass uses (torch's default)

TILES_MAGIC = b"CATANTIL"
TILES_VERSION = 1
TILES_HEADER = struct.Struct("<8s11I")  # magic, then the eleven uint32 fields above

_FIELDS = ("magic", "version", "encode_version", "obs_size", "mask_size", "hidden", "layers",
           "has_value")
_TILES_FIELDS = _FIELDS + ("dim", "heads", "blocks", "ff")


def _is_linear(m: nn.Module, n_in: int, n_out: int) -> bool:
    return (isinstance(m, nn.Linear) and m.bias is not None and m.in_features == n_in
            and m.out_features == n_out)


def _is_norm(m: nn.Module, n: int) -> bool:
    return (isinstance(m, nn.LayerNorm) and tuple(m.normalized_shape) == (n,)
            and m.elementwise_affine and m.bias is not None and m.eps == LAYER_NORM_EPS)


def _body(body: nn.Sequential, width: int, owner: str) -> list[tuple[nn.Linear, nn.LayerNorm]]:
    """The (Linear, LayerNorm) pairs of a body of layers x [Linear, LayerNorm, ReLU] whose first
    Linear reads `width` inputs. ValueError if it is anything else."""
    blocks = list(body)
    if len(blocks) == 0 or len(blocks) % 3:
        raise ValueError(f"{owner}.body must be layers x [Linear, LayerNorm, ReLU]")
    hidden = blocks[0].out_features if isinstance(blocks[0], nn.Linear) else None
    layers = []
    for i in range(0, len(blocks), 3):
        linear, norm, relu = blocks[i:i + 3]
        if not (_is_linear(linear, width, hidden) and _is_norm(norm, hidden)
                and type(relu) is nn.ReLU):
            raise ValueError(f"block {i // 3} of {owner}.body is not Linear({width}, {hidden}), "
                             f"LayerNorm({hidden}, eps={LAYER_NORM_EPS}), ReLU")
        layers.append((linear, norm))
        width = hidden
    return layers


def _value_head(net: nn.Module, hidden: int) -> nn.Linear | None:
    value = getattr(net, "value_head", None)
    if value is not None and not _is_linear(value, hidden, 1):
        raise ValueError(f"net.value_head must be Linear({hidden}, 1)")
    return value


def _check(net: nn.Module) -> tuple[list[tuple[nn.Linear, nn.LayerNorm]], nn.Linear | None]:
    """The (Linear, LayerNorm) pairs of an MLP's body and its value head (None if it has none).
    ValueError if net is not an MLP the C++ forward pass computes exactly."""
    if not isinstance(net, PolicyNet):
        raise ValueError(f"only the MLP (policy.PolicyNet, arch 'mlp') or the tiles network "
                         f"(tiles.TileNet, arch 'tiles') can be exported for C++, not a "
                         f"{type(net).__name__}")
    layers = _body(net.body, ce.OBS_SIZE, "net")
    hidden = layers[0][0].out_features
    if not _is_linear(net.head, hidden, ce.MASK_SIZE):
        raise ValueError(f"net.head must be Linear({hidden}, {ce.MASK_SIZE})")
    return layers, _value_head(net, hidden)


def _tiles_tensors(net: TileNet) -> tuple[dict[str, int], list[torch.Tensor]]:
    """The header fields (hidden, layers, has_value, dim, heads, blocks, ff) and the tensors in
    file order of a tiles network. ValueError if the C++ forward pass would compute it
    differently."""
    dim = net.tile_embed.out_features
    if not (_is_linear(net.tile_embed, tiles.TILE_FEATURES, dim) and _is_norm(net.tile_norm, dim)
            and tuple(net.position.shape) == (tiles.TILES, dim)):
        raise ValueError(f"the tile embedding must be Linear({tiles.TILE_FEATURES}, dim), "
                         f"LayerNorm(dim, eps={LAYER_NORM_EPS}) and a ({tiles.TILES}, dim) "
                         f"position embedding")
    tensors = [net.position, net.tile_embed.weight, net.tile_embed.bias, net.tile_norm.weight,
               net.tile_norm.bias]
    blocks = list(net.blocks)
    heads = blocks[0].heads if blocks else 1
    ff = blocks[0].mlp_in.out_features if blocks else 1
    for i, b in enumerate(blocks):
        ok = (type(b) is tiles.Block and b.heads == heads and dim % heads == 0
              and _is_norm(b.attn_norm, dim) and _is_linear(b.qkv, dim, 3 * dim)
              and _is_linear(b.attn_out, dim, dim) and _is_norm(b.mlp_norm, dim)
              and _is_linear(b.mlp_in, dim, ff) and _is_linear(b.mlp_out, ff, dim))
        if not ok:
            raise ValueError(f"net.blocks[{i}] is not a tiles.Block of dim {dim}, {heads} heads "
                             f"and ff {ff} like the first, with LayerNorm eps {LAYER_NORM_EPS}")
        tensors += [b.attn_norm.weight, b.attn_norm.bias, b.qkv.weight, b.qkv.bias,
                    b.attn_out.weight, b.attn_out.bias, b.mlp_norm.weight, b.mlp_norm.bias,
                    b.mlp_in.weight, b.mlp_in.bias, b.mlp_out.weight, b.mlp_out.bias]
    if not _is_norm(net.final_norm, dim):
        raise ValueError(f"net.final_norm must be LayerNorm({dim}, eps={LAYER_NORM_EPS})")
    tensors += [net.final_norm.weight, net.final_norm.bias]
    layers = _body(net.body, 2 * dim + ce.OBS_SIZE - tiles.REST_AT, "net")
    hidden = layers[0][0].out_features
    for linear, norm in layers:
        tensors += [linear.weight, linear.bias, norm.weight, norm.bias]
    if not _is_linear(net.head, hidden, ce.MASK_SIZE):
        raise ValueError(f"net.head must be Linear({hidden}, {ce.MASK_SIZE})")
    if not _is_linear(net.board_head, dim, tiles.BOARD_SCORES):
        raise ValueError(f"net.board_head must be Linear({dim}, {tiles.BOARD_SCORES})")
    tensors += [net.head.weight, net.head.bias, net.board_head.weight, net.board_head.bias]
    # The C++ code builds the map from the topology; a net whose buffer says otherwise would
    # play differently there.
    if not torch.equal(net.board_map.detach().cpu(), tiles.board_map()):
        raise ValueError("net.board_map is not tiles.board_map()")
    value = _value_head(net, hidden)
    if value is not None:
        tensors += [value.weight, value.bias]
    fields = {"hidden": hidden, "layers": len(layers), "has_value": int(value is not None),
              "dim": dim, "heads": heads, "blocks": len(blocks), "ff": ff}
    return fields, tensors


def _floats(tensors: list[torch.Tensor]) -> bytes:
    with torch.no_grad():
        # '<f4': little-endian float32 whatever the machine; ravel() of a contiguous tensor is
        # its row-major order, torch's own layout.
        return b"".join(t.detach().to("cpu", torch.float32).contiguous().numpy()
                        .astype("<f4", copy=False).ravel().tobytes() for t in tensors)


def to_bytes(net: nn.Module) -> bytes:
    """The weights file of `net` (a PolicyNet or ActorCriticNet: the MLP format; a TileNet or
    TileActorCriticNet: the tiles format; a GraphNet: graphnet_export's format; on any device),
    as bytes. ValueError for any other network."""
    if isinstance(net, GraphNet):
        return graphnet_export.to_bytes(net)
    if isinstance(net, TileNet):
        fields, tensors = _tiles_tensors(net)
        header = TILES_HEADER.pack(TILES_MAGIC, TILES_VERSION, ce.ENCODE_VERSION, ce.OBS_SIZE,
                                   ce.MASK_SIZE, *(fields[k] for k in _TILES_FIELDS[5:]))
        return header + _floats(tensors)
    layers, value = _check(net)
    hidden = layers[0][0].out_features
    tensors: list[torch.Tensor] = []
    for linear, norm in layers:
        tensors += [linear.weight, linear.bias, norm.weight, norm.bias]
    tensors += [net.head.weight, net.head.bias]
    if value is not None:
        tensors += [value.weight, value.bias]
    header = HEADER.pack(MAGIC, VERSION, ce.ENCODE_VERSION, ce.OBS_SIZE, ce.MASK_SIZE, hidden,
                         len(layers), int(value is not None))
    return header + _floats(tensors)


def write(net: nn.Module, path: str | Path) -> None:
    """Writes to_bytes(net) to `path`."""
    Path(path).write_bytes(to_bytes(net))


def from_bytes(data: bytes) -> "ce.Network":
    """The C++ network of a weights file's bytes: a ce.TileNet for the tiles format, else a
    ce.MlpNet (which refuses anything that is not an MLP file, saying why). ValueError for a
    GraphNet file, which the Python module cannot load yet."""
    if bytes(data[:len(graphnet_export.MAGIC)]) == graphnet_export.MAGIC:
        raise ValueError("GraphNet weights cannot be loaded into Python yet (no ce.GraphNet); "
                         "infer/'s graphnet_eval tool runs them")
    if bytes(data[:len(TILES_MAGIC)]) == TILES_MAGIC:
        return ce.TileNet(data)
    return ce.MlpNet(data)


def to_cpp(net: nn.Module) -> "ce.Network":
    """`net` loaded into the C++ inference code: a ce.MlpNet (an MLP) or a ce.TileNet (a tiles
    network) holding a copy of its current weights (later training does not change it)."""
    return from_bytes(to_bytes(net))


def header(data: bytes) -> dict[str, int | bytes]:
    """The header fields of a weights file (for inspection; the C++ reader does the checks):
    the tiles format's if it starts with TILES_MAGIC, a GraphNet's (with its mask sections) if it
    starts with graphnet_export.MAGIC, else the MLP format's."""
    if bytes(data[:len(graphnet_export.MAGIC)]) == graphnet_export.MAGIC:
        return graphnet_export.header(data)
    if bytes(data[:len(TILES_MAGIC)]) == TILES_MAGIC:
        return dict(zip(_TILES_FIELDS, TILES_HEADER.unpack_from(data)))
    return dict(zip(_FIELDS, HEADER.unpack_from(data)))


__all__ = ["MAGIC", "VERSION", "HEADER", "TILES_MAGIC", "TILES_VERSION", "TILES_HEADER",
           "to_bytes", "write", "from_bytes", "to_cpp", "header"]
