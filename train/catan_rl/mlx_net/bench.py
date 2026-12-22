"""GPU throughput benchmark: PyTorch MPS vs MLX GraphNet, plus jvstokes' HexNet for reference.

Each configuration runs in its own process (so the stacks never share the GPU allocator) and
prints one JSON line per measurement: samples/s for every repetition. The driver (--all) runs
every configuration, then prints median and spread (min-max across reps) per cell.

    forward    logits + value_logit (aux heads off), batches 256 / 1024 / 4096
    train      forward with every head + loss + backward + Adam step, batches 1024 / 4096.
               Loss (same in every stack): mean logsumexp(logits) - mean logits[:, 0]
               + BCE(value) + CE of each aux head (vp_margin, turns_left, own_corner, own_edge).

Configurations: torch-eager, torch-compile (torch.compile, inductor on MPS), mlx-plain,
mlx-plain-compile (mx.compile), mlx-kernels-compile, mlx-kernels (no compile),
mlx-kernels-normk-compile (also jvstokes' norm kernels instead of mx.fast norms),
mlx-trainstep (catan_rl.mlx_net.train.make_train_step: kernels + compile, the real two-part
masked policy loss), mlx-kernels-compile-fp16 (forward only, weights and activations float16),
and jvstokes-{plain,kernels}-compile[-fp16] (their HexNet with their released config, blocks 6,
plus aux heads; needs their venv: --jv-python). --micro times each kernel against the plain ops
it replaces.

Usage (from train/):
    ../.venv/bin/python -m catan_rl.mlx_net.bench --all --reps 5
    ../.venv/bin/python -m catan_rl.mlx_net.bench --config mlx-kernels-compile
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

TRAIN_DIR = Path(__file__).resolve().parents[2]
JV_REPO = Path(os.environ.get("JV_CATAN", "/Users/aarya/Downloads/projects/jvstokes-catan"))
FWD_BATCHES = (256, 1024, 4096)
TRAIN_BATCHES = (1024, 4096)
CONFIGS = ("torch-eager", "torch-compile", "mlx-plain", "mlx-plain-compile", "mlx-kernels",
           "mlx-kernels-compile", "mlx-kernels-normk-compile", "mlx-trainstep", "mlx-kernels-compile-fp16",
           "jvstokes-plain-compile", "jvstokes-kernels-compile", "jvstokes-kernels-compile-fp16")


def _rate(fn, sync, batch, secs):
    """samples/s of fn over about `secs` seconds (after 3 warm-up calls)."""
    for _ in range(3):
        fn()
    sync()
    n, t0 = 0, time.perf_counter()
    while True:
        fn()
        n += 1
        if n % 2 == 0:
            sync()
            dt = time.perf_counter() - t0
            if dt >= secs:
                return batch * n / dt


def _emit(config, kind, batch, rates):
    print(json.dumps({"config": config, "kind": kind, "batch": batch, "rates": rates}), flush=True)


# ---- torch ---------------------------------------------------------------------------------------

def run_torch(config, reps, secs, fwd_batches, train_batches):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(TRAIN_DIR))
    from catan_rl import graphnet as G

    dev = torch.device("mps")
    torch.manual_seed(0)
    net = G.GraphNet(G.GraphConfig(**G.PROPOSED_SIZES)).to(dev)
    compiled = config == "torch-compile"
    fwd = (lambda x: net.outputs(x, aux=False))
    fwd = torch.compile(fwd) if compiled else fwd
    sync = torch.mps.synchronize

    def inputs(b):
        return G.GraphInputs(*(t.to(dev) for t in G.random_inputs(net.cfg, b)))

    for b in fwd_batches:
        x = inputs(b)

        def f():
            with torch.inference_mode():
                out = fwd(x)
            return out
        _emit(config, "forward", b, [_rate(f, sync, b, secs) for _ in range(reps)])

    opt = torch.optim.Adam(net.parameters(), lr=1e-4)

    def loss_fn(x, vt, vp, tl, oc, oe):
        out = net.outputs(x)
        lg = out["logits"]
        loss = lg.logsumexp(-1).mean() - lg[:, 0].mean()
        loss = loss + F.binary_cross_entropy_with_logits(out["value_logit"], vt)
        loss = loss + F.cross_entropy(out["vp_margin"], vp) + F.cross_entropy(out["turns_left"], tl)
        loss = loss + F.cross_entropy(out["own_corner"].reshape(-1, 5), oc.reshape(-1))
        return loss + F.cross_entropy(out["own_edge"].reshape(-1, 3), oe.reshape(-1))
    loss_c = torch.compile(loss_fn) if compiled else loss_fn

    for b in train_batches:
        x = inputs(b)
        g = torch.Generator().manual_seed(0)
        tg = (torch.rand(b, generator=g).to(dev), torch.randint(0, 31, (b,), generator=g).to(dev),
              torch.randint(0, 12, (b,), generator=g).to(dev),
              torch.randint(0, 5, (b, 54), generator=g).to(dev),
              torch.randint(0, 3, (b, 72), generator=g).to(dev))

        def step():
            opt.zero_grad(set_to_none=True)
            loss_c(x, *tg).backward()
            opt.step()
        _emit(config, "train", b, [_rate(step, sync, b, secs) for _ in range(reps)])


# ---- MLX (ours) ------------------------------------------------------------------------------------

def _mlx_common_loss(out, vt, vp, tl, oc, oe):
    import mlx.core as mx
    import mlx.nn as nn
    ce = nn.losses.cross_entropy
    lg = out["logits"]
    loss = mx.logsumexp(lg, -1).mean() - lg[:, 0].mean()
    loss = loss + nn.losses.binary_cross_entropy(out["value_logit"], vt, with_logits=True, reduction="mean")
    loss = loss + ce(out["vp_margin"], vp, reduction="mean") + ce(out["turns_left"], tl, reduction="mean")
    return loss + ce(out["own_corner"], oc, reduction="mean") + ce(out["own_edge"], oe, reduction="mean")


def _mlx_targets(b, n_vp=31, n_tl=12, n_oc=5, n_oe=3):
    import mlx.core as mx
    import numpy as np
    rng = np.random.default_rng(0)
    return (mx.array(rng.random(b, dtype=np.float32)), mx.array(rng.integers(0, n_vp, b)),
            mx.array(rng.integers(0, n_tl, b)), mx.array(rng.integers(0, n_oc, (b, 54))),
            mx.array(rng.integers(0, n_oe, (b, 72))))


def run_mlx(config, reps, secs, fwd_batches, train_batches):
    from functools import partial

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import numpy as np
    sys.path.insert(0, str(TRAIN_DIR))
    from catan_rl import graphnet as G
    from catan_rl.mlx_net import model as M
    from catan_rl.mlx_net import train as TR

    kernels = "kernels" in config or config == "mlx-trainstep"
    compiled = "compile" in config or config == "mlx-trainstep"
    net = M.GraphNet(G.GraphConfig(**G.PROPOSED_SIZES), use_kernels=kernels,
                     norm_kernels="normk" in config)
    fp16 = config.endswith("fp16")
    if fp16:  # inference only: weights and activations in float16 (kernels run fp32 math)
        net.set_dtype(mx.float16)
    mx.eval(net.parameters())

    def sync():
        mx.synchronize()

    def fwd(a, b, c, d):
        out = net.outputs(M.GraphInputs(a, b, c, d), aux=False)
        return out["logits"], out["value_logit"]
    fwd_c = mx.compile(fwd) if compiled else fwd

    if config != "mlx-trainstep":
        for b in fwd_batches:
            x = M.random_inputs(net.cfg, b)
            if fp16:
                x = M.GraphInputs(*(t.astype(mx.float16) for t in x))
            mx.eval(*x)
            _emit(config, "forward", b, [_rate(lambda: mx.eval(*fwd_c(*x)), sync, b, secs)
                                         for _ in range(reps)])

    if fp16:
        return
    opt = optim.Adam(learning_rate=1e-4)
    if config == "mlx-trainstep":
        tables = TR.PolicyTables.from_engine(net.cfg)
        step = TR.make_train_step(net, opt, tables, aux=True, max_grad_norm=None)
        for b in train_batches:
            rng = np.random.default_rng(0)
            size = net.cfg.mask_size
            mask = (rng.random((b, size)) < 0.3)
            mask[:, :13] = False
            mask[:, [0, 2, 10]] = True
            mask[:, 13] = True
            phases = np.full(b, 5)
            types = rng.choice([0, 2, 10], size=b)
            args = np.where(types == 2, 0, 0)
            vt, vp, tl, oc, oe = _mlx_targets(b)
            batch = TR._as_batch({
                "x": tuple(M.random_inputs(net.cfg, b)), "mask": mask, "phases": phases,
                "target": TR.one_hot_target(types, args, phases, tables, size),
                "value_target": vt, "aux_weight": mx.ones((b,)), "vp_margin": vp,
                "turns_left": tl, "own_corner": oc, "own_edge": oe})
            mx.eval(batch)
            upd = step.update
            _emit(config, "train", b, [_rate(lambda: mx.eval(upd(batch), net.parameters(), opt.state),
                                             sync, b, secs) for _ in range(reps)])
        return

    opt.init(net.trainable_parameters())

    def loss(model, x, *tg):
        return _mlx_common_loss(model.outputs(x), *tg)
    grad_fn = nn.value_and_grad(net, loss)

    def update(a, b, c, d, *tg):
        lv, g = grad_fn(net, M.GraphInputs(a, b, c, d), *tg)
        opt.update(net, g)
        return lv
    if compiled:
        state = [net.state, opt.state]
        update = partial(mx.compile, inputs=state, outputs=state)(update)
    for b in train_batches:
        x = M.random_inputs(net.cfg, b)
        tg = _mlx_targets(b)
        mx.eval(*x, *tg)
        _emit(config, "train", b, [_rate(lambda: mx.eval(update(*x, *tg), net.parameters(), opt.state),
                                         sync, b, secs) for _ in range(reps)])


# ---- jvstokes' HexNet --------------------------------------------------------------------------------

def run_jvstokes(config, reps, secs, fwd_batches, train_batches):
    """Their model (their venv: mlx 0.32.4), their released config (blocks 6) with aux heads,
    priv critic off; flat observation input of their size. Same timing and loss as ours."""
    from functools import partial
    sys.path.insert(0, str(JV_REPO))
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import numpy as np
    from catan import kernels as JK
    from catan import model as JM
    JK.ENABLED = "kernels" in config
    net = JM.HexNet(JM.HexConfig(blocks=6, aux_heads=True, priv_critic=False))
    fp16 = config.endswith("fp16")
    if fp16:
        net.set_dtype(mx.float16)
    mx.eval(net.parameters())
    obs_dim = JM.D.obs_dim

    def sync():
        mx.synchronize()

    def obs(b):
        o = mx.array(np.random.default_rng(0).random((b, obs_dim), dtype=np.float32))
        return o.astype(mx.float16) if fp16 else o

    fwd = mx.compile(lambda o: net(o, None, aux=False)[:2])
    for b in fwd_batches:
        o = obs(b)
        mx.eval(o)
        _emit(config, "forward", b, [_rate(lambda: mx.eval(*fwd(o)), sync, b, secs) for _ in range(reps)])
    if fp16:
        return

    opt = optim.Adam(learning_rate=1e-4)
    opt.init(net.trainable_parameters())

    def loss(model, o, vt, vp, tl, oc, oe):
        lg, v, out = model(o, None, aux=True)
        out = {"logits": lg, "value_logit": v, "vp_margin": out["vp_margin"],
               "turns_left": out["turns_left"], "own_corner": out["own_node"], "own_edge": out["own_edge"]}
        return _mlx_common_loss(out, vt, vp, tl, oc, oe)
    grad_fn = nn.value_and_grad(net, loss)
    state = [net.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def update(o, *tg):
        lv, g = grad_fn(net, o, *tg)
        opt.update(net, g)
        return lv
    for b in train_batches:
        o = obs(b)
        tg = _mlx_targets(b)
        mx.eval(o, *tg)
        _emit(config, "train", b, [_rate(lambda: mx.eval(update(o, *tg), net.parameters(), opt.state),
                                         sync, b, secs) for _ in range(reps)])


# ---- per-kernel micro-benchmark -----------------------------------------------------------------------

def run_micro(reps, secs, batch=4096):
    """Each fused kernel against the plain-MLX ops it replaces, both mx.compile'd, at `batch`:
    ms per call, forward and forward+backward (VJP w.r.t. every input). Prints JSON rows."""
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    sys.path.insert(0, str(TRAIN_DIR))
    from catan_rl.mlx_net import kernels as K
    from catan_rl.mlx_net import model as M

    rng = np.random.default_rng(0)
    r = lambda *s: mx.array(rng.standard_normal(s).astype(np.float32))  # noqa: E731
    C, E, T, d, h, b = 54, 72, 19, 64, 64, batch
    m = M._topology().m
    k = K.fused()

    def ms(fn, args):
        f = mx.compile(fn)
        g = mx.compile(lambda *a: mx.grad(lambda *a: sum((o * o).sum() for o in _tuple(fn(*a))),
                                          argnums=tuple(range(len(a))))(*a))
        out = {}
        for name, h_ in (("fwd", f), ("fwd+bwd", g)):
            rates = [_rate(lambda: mx.eval(h_(*args)), mx.synchronize, 1, secs) for _ in range(reps)]
            out[name] = sorted(1e3 / x for x in rates)
        return out

    def _tuple(o):
        return o if isinstance(o, tuple) else (o,)

    x, w, bb, s = r(C, b, d), r(d), r(d), r(d)
    cases = {
        "layer_norm+shift (54,B,64)": (lambda x, w, bb, s: K.norm("layer", 1e-5)(x, w, bb, s),
                                       lambda x, w, bb, s: mx.fast.layer_norm(x + s, w, bb, 1e-5),
                                       (x, w, bb, s)),
        "rms_norm+shift (54,B,64)": (lambda x, w, bb, s: K.norm("rms", 1e-7)(x, w, bb, s),
                                     lambda x, w, bb, s: mx.fast.rms_norm(x + s, w, 1e-7),
                                     (x, w, bb, s)),
    }
    y, t, ze, gb, bc, bt = r(C, b, 3 * h), r(T, b, 2 * h), r(E, b, h), r(b, h), r(h), r(h)

    def block_plain(y, t, ze, gb, bc, bt):
        zm = mx.concatenate([ze, ze], 0)
        msgs = M._mix(m["dir_scatter"], nn.gelu(M._mix(m["dir_gather"], y[..., h:2 * h]) + zm))
        uc = y[..., :h] + bc + msgs + M._mix(m["corner_tile"], t[..., h:]) + gb[None]
        ut = t[..., :h] + bt + M._mix(m["tile_corner"], y[..., 2 * h:]) + gb[None]
        return nn.gelu(uc), nn.gelu(ut)
    cases["block update (node+tile)"] = (lambda *a: k.block(*a), block_plain, (y, t, ze, gb, bc, bt))

    p, f, cg = r(C, b, 2 * d), r(E, b, d), r(b, d)
    bhn, won, bon, bhe, woe, boe = r(d), r(7, d), r(7), r(d), r(4, d), r(4)

    def readouts_plain(p, f, cg, bhn, won, bon, bhe, woe, boe):
        corner = (nn.gelu(p[..., :d] + bhn + cg[None]) @ won.T + bon).swapaxes(0, 1)
        ends = M._mix(m["edge_corner_sum"], p[..., d:])
        edge = (nn.gelu(ends + f + bhe + cg[None]) @ woe.T + boe).swapaxes(0, 1)
        return corner, edge
    cases["corner+edge readouts"] = (lambda *a: k.readouts(*a), readouts_plain,
                                     (p, f, cg, bhn, won, bon, bhe, woe, boe))
    for name, (fk, fp, args) in cases.items():
        mx.eval(*args)
        a, bq = ms(fk, args), ms(fp, args)
        for phase in ("fwd", "fwd+bwd"):
            print(json.dumps({"kernel": name, "phase": phase, "batch": b,
                              "kernel_ms": a[phase], "plain_ms": bq[phase]}), flush=True)


# ---- driver ------------------------------------------------------------------------------------------

def run_one(config, reps, secs, fwd_batches, train_batches):
    if config.startswith("torch"):
        run_torch(config, reps, secs, fwd_batches, train_batches)
    elif config.startswith("mlx"):
        run_mlx(config, reps, secs, fwd_batches, train_batches)
    else:
        run_jvstokes(config, reps, secs, fwd_batches, train_batches)


def run_all(args) -> list[dict]:
    rows = []
    for config in args.configs.split(","):
        py = args.jv_python if config.startswith("jvstokes") else sys.executable
        cmd = [py, "-m", "catan_rl.mlx_net.bench", "--config", config, "--reps", str(args.reps),
               "--secs", str(args.secs), "--fwd", args.fwd, "--train", args.train]
        print(f"# {config}", file=sys.stderr, flush=True)
        env = {**os.environ, "PYTHONPATH": str(TRAIN_DIR)}
        res = subprocess.run(cmd, cwd=TRAIN_DIR, capture_output=True, text=True, env=env)
        if res.returncode:
            print(f"# {config} failed:\n{res.stderr[-3000:]}", file=sys.stderr)
            rows.append({"config": config, "error": res.stderr.strip().splitlines()[-1:]})
            continue
        rows += [json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")]
    return rows


def table(rows: list[dict]) -> str:
    import statistics
    cells: dict = {}
    for r in rows:
        if "error" in r:
            cells.setdefault(r["config"], {})["error"] = r["error"]
            continue
        v = r["rates"]
        cells.setdefault(r["config"], {})[(r["kind"], r["batch"])] = (
            statistics.median(v), min(v), max(v))
    cols = sorted({k for c in cells.values() for k in c if k != "error"}, key=lambda k: (k[0] != "forward", k[1]))
    out = ["| config | " + " | ".join(f"{k} {b}" for k, b in cols) + " |",
           "|---|" + "---|" * len(cols)]
    for config, c in cells.items():
        if "error" in c:
            out.append(f"| {config} | error: {c['error']} |")
            continue
        out.append(f"| {config} | " + " | ".join(
            f"{c[k][0] / 1e3:.1f}k ({c[k][1] / 1e3:.1f}-{c[k][2] / 1e3:.1f})" if k in c else "-"
            for k in cols) + " |")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", choices=CONFIGS)
    p.add_argument("--all", action="store_true")
    p.add_argument("--micro", action="store_true", help="per-kernel micro-benchmark")
    p.add_argument("--configs", default=",".join(CONFIGS))
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--secs", type=float, default=1.0)
    p.add_argument("--fwd", default=",".join(map(str, FWD_BATCHES)))
    p.add_argument("--train", default=",".join(map(str, TRAIN_BATCHES)))
    p.add_argument("--jv-python", default=str(JV_REPO / ".venv/bin/python"))
    p.add_argument("--out", help="also write the raw JSON rows here")
    args = p.parse_args()
    fwd = tuple(int(s) for s in args.fwd.split(",") if s)
    trn = tuple(int(s) for s in args.train.split(",") if s)
    if args.micro:
        run_micro(args.reps, args.secs)
    elif args.all:
        rows = run_all(args)
        if args.out:
            Path(args.out).write_text(json.dumps(rows, indent=1))
        print(table(rows))
    else:
        run_one(args.config, args.reps, args.secs, fwd, trn)


if __name__ == "__main__":
    main()
