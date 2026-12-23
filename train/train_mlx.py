"""MLX PPO CLI.

    python train_mlx.py train --run-dir runs/mlx1 [--updates N --games-per-update G ...] [--source fake|cpp]
    python train_mlx.py bench [--n 262144] [--minibatch 16384] [--epochs 1] [--compute-dtype float16]
    python train_mlx.py az --run-dir runs/1v1/az1 --init runs/1v1/distill2_v2.safetensors [--sims 256 ...]

`train` resumes run-dir/checkpoint.safetensors if present (config must match, except updates /
checkpoint_every). Every PPOConfig field is a flag (--lr, --clip, --lam, --pool-frac, ...).
--source cpp plays dcog1v1 games in C++ (cpp_source.CppSource, GraphNet on BLAS, all cores);
--source fake plays the in-memory SyntheticSource (smoke tests; random outcomes).
`az` is search-guided expert iteration (catan_rl/mlx_net/az.py): C++ search self-play
(selfplay/az.h) -> replay buffer -> distil -> export -> repeat. Every AZConfig field is a flag;
--init warm-starts a new run (a PPO/AZ checkpoint.safetensors or a pool/snap_*.safetensors);
an existing run-dir resumes. --threads / --batch set the self-play's threads and games per thread.
`distill` trains on tools/distill_label.py shards (catan_rl/mlx_net/distill.py): KL(teacher ||
student) on the two-part policy + BCE value; every DistillConfig field is a flag; --data is the
shard directory; --init warm-starts a new run (an existing run-dir resumes); --steps N stops after
N more steps (smoke runs); --column-maps JSON widens a checkpoint to new input columns.

    python train_mlx.py distill --run-dir ../runs/1v1/distill1 --data ../data/distill/d1 \
        --init ../runs/1v1/ppo2/checkpoint.safetensors
"""

import argparse
import dataclasses
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402


def add_config_flags(p: argparse.ArgumentParser, config=None) -> None:
    from catan_rl.mlx_net.ppo import PPOConfig
    for f in dataclasses.fields(config or PPOConfig):
        flag = "--" + f.name.replace("_", "-")
        d = f.default
        if isinstance(d, bool):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=d)
        elif f.name == "max_grad_norm":
            p.add_argument(flag, type=float, default=d)
        else:
            p.add_argument(flag, type=type(d), default=d)


def graph_config(args):
    from catan_rl import graphnet as G
    from catan_rl.engine import ce
    return G.GraphConfig(**ce.GRAPH_SIZES, width=args.width, hidden=args.hidden, depth=args.depth,
                         aux_heads=args.aux_heads)


def cmd_train(args) -> None:
    from catan_rl.mlx_net import ppo as PPO, rollout as R
    from catan_rl.mlx_net.train import PolicyTables
    from catan_rl.engine import ce
    fields = {f.name: getattr(args, f.name) for f in dataclasses.fields(PPO.PPOConfig)}
    if args.source == "cpp" and not fields["feature_version"]:
        fields["feature_version"] = ce.GRAPH_FEATURE_VERSION  # C++ refuses nets for other encoders
    cfg = PPO.PPOConfig(**fields)
    holder = {}
    if args.source == "cpp":
        from catan_rl.mlx_net.cpp_source import CppSource
        source = CppSource(half=args.half, shaping=cfg.shaping_coef > 0, aux=args.aux_heads)
    else:
        gc = graph_config(args)
        source = R.SyntheticSource(lambda: holder["t"].net, PolicyTables.from_engine(gc))
    trainer = PPO.PPOTrainer(cfg, args.run_dir, graph_config(args), source)
    holder["t"] = trainer
    print(f"run {args.run_dir}: update {trainer.update_count}/{cfg.updates}")
    trainer.run()


def cmd_az(args) -> None:
    from catan_rl.mlx_net import az as AZ
    fields = {f.name: getattr(args, f.name) for f in dataclasses.fields(AZ.AZConfig)}
    cfg = AZ.AZConfig(**fields)
    source = AZ.CppAZSource(threads=args.threads, batch=args.batch, backend=args.backend,
                            max_batch=args.max_batch, local_threads=args.local_threads)
    graph = None if args.init else graph_config(args)
    trainer = AZ.AZTrainer(cfg, args.run_dir, source, init=args.init, graph_cfg=graph)
    print(f"run {args.run_dir}: iteration {trainer.iteration}/{cfg.iterations}, "
          f"buffer {trainer.buffer.rows} rows")
    trainer.run()


def cmd_distill(args) -> None:
    import json
    from catan_rl.mlx_net import distill as D
    fields = {f.name: getattr(args, f.name) for f in dataclasses.fields(D.DistillConfig)}
    cfg = D.DistillConfig(**fields)
    maps = json.loads(Path(args.column_maps).read_text()) if args.column_maps else None
    graph = None if args.init else graph_config(args)
    t = D.DistillTrainer(cfg, args.run_dir, args.data, init=args.init, graph_cfg=graph,
                         column_maps=maps)
    print(f"run {args.run_dir}: step {t.step_count}/{t.total_steps} ({t.steps_per_epoch} per epoch), "
          f"{sum(t.data.train_rows)} train rows in {len(t.data.dirs)} shards, "
          f"{len(t.val.get('phase', []))} validation rows")
    t.run(max_steps=args.steps)


def cmd_bench(args) -> None:
    """Update throughput on a synthetic rollout of --n decisions with the engine-sized net."""
    import mlx.core as mx
    import tempfile
    from catan_rl.mlx_net import ppo as PPO, rollout as R
    from catan_rl.mlx_net.train import PolicyTables

    gc = graph_config(args)
    tables = PolicyTables.from_engine(gc)
    cfg = PPO.PPOConfig(minibatch=args.minibatch, epochs=args.epochs, target_kl=0.0,
                        compute_dtype=args.compute_dtype)
    rng = np.random.default_rng(0)
    n = args.n
    with tempfile.TemporaryDirectory() as d:
        t = PPO.PPOTrainer(cfg, d, gc, source=None, tables=tables, log=None)
        c = 4096
        x = rng.random((n, gc.flat_size), dtype=np.float32)
        mask = np.zeros((n, gc.mask_size), np.uint8)
        mask[:, [0, 1, 4, 10]] = 1
        mask[:, 121:193] = rng.random((n, 72)) < 0.3
        mask[np.arange(n), 121] = 1
        phase = np.full(n, 5)
        types = rng.choice([0, 1, 4, 10], n)
        args_ = np.where(types == 1, 121, 0)
        raw = dict(x=x, mask=mask, phase=phase, type=types, arg=args_, logp=np.full(n, -1.0, np.float32),
                   value=rng.random(n).astype(np.float32), game=np.arange(n) // 64,
                   seat=(np.arange(n) // 32) % 2, step=np.arange(n) % 32,
                   winner=rng.integers(0, 2, n // 64 + 1))
        r = R.adapt(raw)
        from catan_rl.mlx_net.model import num_params
        print(f"net {num_params(t.net):,} params; decisions {n}, minibatch {args.minibatch}, "
              f"epochs {args.epochs}, device {mx.default_device()}")
        t.optimize(r)   # warmup / compile
        for i in range(args.reps):
            s = t.optimize(r)
            print(f"rep {i}: optimize {s['optimize_seconds']:.2f}s  {n * s['epochs_run'] / s['optimize_seconds']:,.0f} samples/s "
                  f"({s['minibatches'] * s['epochs_run']} steps)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("train", "bench", "az", "distill"):
        q = sub.add_parser(name)
        q.add_argument("--width", type=int, default=64)
        q.add_argument("--hidden", type=int, default=64)
        q.add_argument("--depth", type=int, default=6)
        q.add_argument("--aux-heads", action="store_true")
    t = sub.choices["train"]
    t.add_argument("--run-dir", required=True)
    t.add_argument("--source", choices=("fake", "cpp"), default="cpp")
    t.add_argument("--half", action="store_true", help="record fp16 inputs (halves rollout memory)")
    add_config_flags(t)
    b = sub.choices["bench"]
    b.add_argument("--n", type=int, default=262144)
    b.add_argument("--minibatch", type=int, default=16384)
    b.add_argument("--compute-dtype", default="float32", choices=("float32", "float16"))
    b.add_argument("--epochs", type=int, default=1)
    b.add_argument("--reps", type=int, default=2)
    a = sub.choices["az"]
    a.add_argument("--run-dir", required=True)
    a.add_argument("--init", default=None, help="warm start for a new run")
    a.add_argument("--threads", type=int, default=0, help="self-play threads (0: all cores)")
    a.add_argument("--batch", type=int, default=16, help="games each thread searches together")
    a.add_argument("--backend", choices=("blas", "portable", "mlx"), default="blas",
                   help="self-play's forward pass: C++ on the CPU, or mlx on the GPU (use --batch 128 or more)")
    a.add_argument("--max-batch", type=int, default=1024, help="mlx: most positions per GPU batch")
    a.add_argument("--local-threads", type=int, default=0,
                   help="mlx: more self-play threads that run the net on the CPU (hybrid)")
    from catan_rl.mlx_net.az import AZConfig
    add_config_flags(a, AZConfig)
    d = sub.choices["distill"]
    d.add_argument("--run-dir", required=True)
    d.add_argument("--data", required=True, help="shard directory (tools/distill_label.py)")
    d.add_argument("--init", default=None, help="warm start for a new run (checkpoint.safetensors)")
    d.add_argument("--steps", type=int, default=None, help="stop after this many more steps")
    d.add_argument("--column-maps", default=None,
                   help="JSON {corner_features|...|global_features: [old column or -1] * new}")
    from catan_rl.mlx_net.distill import DistillConfig
    add_config_flags(d, DistillConfig)
    args = p.parse_args()
    {"train": cmd_train, "bench": cmd_bench, "az": cmd_az, "distill": cmd_distill}[args.cmd](args)


if __name__ == "__main__":
    main()
