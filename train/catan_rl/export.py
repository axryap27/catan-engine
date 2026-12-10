"""Exporting a policy network for the C++ inference code (infer/: catan::Mlp, ce.MlpNet).

C++ cannot read a torch checkpoint, so the weights go into a simple binary file of their own
(the format is defined in infer/include/catan/mlp.h). Little-endian:

    b"CATANMLP"                                  magic, 8 bytes
    version, encode_version, obs_size, mask_size, hidden, layers, has_value   7 x uint32
    float32 tensors, each in torch's own layout (a Linear weight is (out, in), row-major):
      per layer: Linear weight (hidden, in), Linear bias (hidden),
                 LayerNorm weight (hidden), LayerNorm bias (hidden)
      head weight (MASK_SIZE, hidden), head bias (MASK_SIZE)
      if has_value: value_head weight (1, hidden), value_head bias (1)

The header says which network the numbers belong to, and the C++ reader checks it against its
own build (format version, the observation encoding's version, OBS_SIZE and MASK_SIZE) and the
file's length against the shape, so a file from another build or a truncated file is refused
with a message rather than misread.

Only the MLP is exported: policy.PolicyNet, or actor_critic.ActorCriticNet (a PolicyNet with a
value head). The attention-over-tiles network (tiles.py, --arch tiles) has no C++ version.
"""

import struct
from pathlib import Path

import torch
from torch import nn

from catan_rl.engine import ce
from catan_rl.policy import PolicyNet

MAGIC = b"CATANMLP"
VERSION = 1
HEADER = struct.Struct("<8s7I")  # magic, then the seven uint32 fields above
LAYER_NORM_EPS = 1e-5            # the only eps the C++ forward pass uses (torch's default)


def _check(net: nn.Module) -> tuple[list[tuple[nn.Linear, nn.LayerNorm]], nn.Linear | None]:
    """The (Linear, LayerNorm) pairs of net's body and its value head (None if it has none).
    ValueError if net is not an MLP the C++ forward pass computes exactly."""
    if not isinstance(net, PolicyNet):
        raise ValueError(f"only the MLP (policy.PolicyNet, arch 'mlp') can be exported for C++, "
                         f"not a {type(net).__name__}")
    blocks = list(net.body)
    if len(blocks) == 0 or len(blocks) % 3:
        raise ValueError("net.body must be layers x [Linear, LayerNorm, ReLU]")
    layers = []
    width = ce.OBS_SIZE
    hidden = blocks[0].out_features if isinstance(blocks[0], nn.Linear) else None
    for i in range(0, len(blocks), 3):
        linear, norm, relu = blocks[i:i + 3]
        ok = (isinstance(linear, nn.Linear) and linear.bias is not None
              and linear.in_features == width and linear.out_features == hidden
              and isinstance(norm, nn.LayerNorm) and tuple(norm.normalized_shape) == (hidden,)
              and norm.elementwise_affine and norm.bias is not None
              and norm.eps == LAYER_NORM_EPS and type(relu) is nn.ReLU)
        if not ok:
            raise ValueError(f"block {i // 3} of net.body is not Linear({width}, {hidden}), "
                             f"LayerNorm({hidden}, eps={LAYER_NORM_EPS}), ReLU")
        layers.append((linear, norm))
        width = hidden
    head = net.head
    if not (isinstance(head, nn.Linear) and head.in_features == hidden
            and head.out_features == ce.MASK_SIZE and head.bias is not None):
        raise ValueError(f"net.head must be Linear({hidden}, {ce.MASK_SIZE})")
    value = getattr(net, "value_head", None)
    if value is not None and not (isinstance(value, nn.Linear) and value.in_features == hidden
                                  and value.out_features == 1 and value.bias is not None):
        raise ValueError(f"net.value_head must be Linear({hidden}, 1)")
    return layers, value


def to_bytes(net: nn.Module) -> bytes:
    """The weights file of `net` (a PolicyNet or ActorCriticNet, on any device), as bytes.
    ValueError for any other network."""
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
    with torch.no_grad():
        # '<f4': little-endian float32 whatever the machine; ravel() of a contiguous tensor is
        # its row-major order, torch's own layout.
        body = b"".join(t.detach().to("cpu", torch.float32).contiguous().numpy()
                        .astype("<f4", copy=False).ravel().tobytes() for t in tensors)
    return header + body


def write(net: nn.Module, path: str | Path) -> None:
    """Writes to_bytes(net) to `path`."""
    Path(path).write_bytes(to_bytes(net))


def to_cpp(net: nn.Module) -> "ce.MlpNet":
    """`net` loaded into the C++ inference code: a ce.MlpNet holding a copy of its current
    weights (later training does not change it)."""
    return ce.MlpNet(to_bytes(net))


def header(data: bytes) -> dict[str, int | bytes]:
    """The header fields of a weights file (for inspection; the C++ reader does the checks)."""
    names = ("magic", "version", "encode_version", "obs_size", "mask_size", "hidden", "layers",
             "has_value")
    return dict(zip(names, HEADER.unpack_from(data)))


__all__ = ["MAGIC", "VERSION", "HEADER", "to_bytes", "write", "to_cpp", "header"]
