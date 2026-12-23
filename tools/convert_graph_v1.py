#!/usr/bin/env python3
"""Converts a GraphNet trained on version 1 graph features to version 2 (graph_encode.h
GRAPH_FEATURE_VERSION; train/catan_rl/graph_versions.py says what changed).

    .venv/bin/python tools/convert_graph_v1.py runs/1v1/ppo2/checkpoint.safetensors out/ppo2_v2.safetensors
    .venv/bin/python tools/convert_graph_v1.py runs/h2h/distill1.bin out/distill1_v2.bin

A trainer checkpoint.safetensors (PPO, AZ, distill) or a pool snapshot becomes a snapshot
(OUT.safetensors + OUT.safetensors.json), which `train_mlx.py az|distill --init` reads; the
optimizer state is not carried over, so it starts new runs and does not resume old ones. A .bin
export becomes a .bin. The converted net computes what the old one did on every position; the added
features start with zero weights. The input is never modified.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    a = ap.parse_args()
    if a.src.suffix != a.dst.suffix or a.src.suffix not in (".bin", ".safetensors"):
        ap.error("src and dst must both be .bin or both be .safetensors")
    if a.dst.exists():
        ap.error(f"{a.dst} exists")
    a.dst.parent.mkdir(parents=True, exist_ok=True)
    if a.src.suffix == ".bin":
        from catan_rl.graph_versions import convert_bin
        a.dst.write_bytes(convert_bin(a.src.read_bytes()))
    else:
        from catan_rl.mlx_net import model
        from catan_rl.mlx_net.az import load_init
        from catan_rl.mlx_net.distill import convert_v1
        net = convert_v1(load_init(a.src))
        model.save(net, a.dst, {"feature_version": 2, "converted_from": str(a.src)})
    print(f"wrote {a.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
