"""MLX port of catan_rl.graphnet.GraphNet for Apple silicon.

    model     GraphNet (same GraphConfig, inputs, outputs and parameter names as the PyTorch
              net), plain-MLX path and fused Metal-kernel path (use_kernels), save / load
    kernels   Metal kernels with hand-written VJPs, adapted from jvstokes/catan (MIT, Copyright
              (c) 2026 Jackson Stokes; see THIRD_PARTY_NOTICES.md), plus an RMSNorm kernel
    convert   torch <-> MLX weights and checkpoints
    train     losses (two-part masked policy CE, value BCE, aux CE) and a compiled train step
    bench     PyTorch MPS vs MLX throughput benchmark

Install: pip install -r train/requirements-mlx.txt (mlx; Apple silicon, macOS).
"""
