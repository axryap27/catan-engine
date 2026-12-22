"""Weight conversion between the PyTorch GraphNet (catan_rl.graphnet) and the MLX GraphNet.

The MLX net uses the PyTorch state_dict's names and shapes (Linear weights are (out, in) in both
stacks; nn.Sequential indices are mirrored by lists), so a conversion is an exact, name-by-name
copy. Every function checks the full key set and every shape and raises on any mismatch, so an
architecture change on one side that is not made on the other fails loudly rather than silently
loading a partial net.

    torch_to_mlx(torch_net, use_kernels=True) -> mlx GraphNet (same cfg, same weights)
    mlx_to_torch(mlx_net) -> torch GraphNet
    torch_state_to_mlx(sd) / mlx_state_to_torch(sd): the state dicts alone
    load_torch_checkpoint(path) -> (mlx net, meta)    reads graphnet.save files
    save_torch_checkpoint(mlx_net, path, meta)        writes graphnet.save files
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

from catan_rl import graphnet as G
from catan_rl.mlx_net import model as M


def torch_state_to_mlx(sd: dict[str, torch.Tensor]) -> dict[str, mx.array]:
    return {k: mx.array(v.detach().cpu().to(torch.float32).numpy()) for k, v in sd.items()}


def mlx_state_to_torch(sd: dict[str, mx.array]) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.array(v.astype(mx.float32))) for k, v in sd.items()}


def _check(a: dict, b: dict, what: str) -> None:
    missing, extra = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if missing or extra:
        raise KeyError(f"{what}: parameter names differ; only in target {missing}, only in source {extra}")
    bad = [(k, tuple(a[k].shape), tuple(b[k].shape)) for k in a if tuple(a[k].shape) != tuple(b[k].shape)]
    if bad:
        raise ValueError(f"{what}: shapes differ (name, target, source): {bad}")


def torch_to_mlx(net: G.GraphNet, use_kernels: bool = True) -> M.GraphNet:
    out = M.GraphNet(net.cfg, use_kernels=use_kernels)
    sd = torch_state_to_mlx(net.state_dict())
    _check(M.state_dict(out), sd, "torch -> mlx")
    M.load_state_dict(out, sd)
    return out


def mlx_to_torch(net: M.GraphNet) -> G.GraphNet:
    out = G.GraphNet(net.cfg)
    sd = mlx_state_to_torch(M.state_dict(net))
    _check(out.state_dict(), sd, "mlx -> torch")
    out.load_state_dict(sd, strict=True)
    return out


def load_torch_checkpoint(path: str | Path, use_kernels: bool = True) -> tuple[M.GraphNet, dict]:
    net, meta = G.load(path)
    return torch_to_mlx(net, use_kernels), meta


def save_torch_checkpoint(net: M.GraphNet, path: str | Path, meta: dict | None = None) -> None:
    G.save(mlx_to_torch(net), path, meta)
