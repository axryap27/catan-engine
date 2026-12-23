"""Where the time of one MLX training step goes (GraphNet, kernels path), on real rows.

    stages   nested compiled functions, each a prefix of the training step: forward; + loss;
             + backward; + gradient clipping; + Adam. Stage cost = difference between neighbours,
             so the parts add up to the step by construction.
    host     what surrounds the step in a trainer: row gather + casts in numpy, copy to MLX arrays,
             reading the metrics back.
    ops      every operation of the fused forward pass and its VJP alone, on the activations of a
             real batch (mx.eval after each; cotangents are random), times its number of uses.
             Isolated ops do not overlap and cannot be fused by mx.compile, so the sum is compared
             with the stages (the "coverage" line), not assumed to be equal.

Everything is a median over --reps, with min-max. Rows are tools/distill_label.py shards.

    ../.venv/bin/python -m catan_rl.mlx_net.profile_step --data ../data/distill/d1 \
        --init ../runs/1v1/distill1/checkpoint.safetensors --batches 1024,4096,8192 [--compute-dtype float16]

Batches must fit: a float32 step peaks at about 1 GB per 1024 rows, and the op table keeps every
activation alive besides; once the machine swaps, the numbers mean nothing.
"""

from __future__ import annotations

import argparse
import statistics
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from catan_rl.mlx_net import kernels as K
from catan_rl.mlx_net import model as M
from catan_rl.mlx_net import train as TR


def load_rows(data_dir, n: int) -> dict:
    """The first n rows of a shard set, as numpy (x stays float16)."""
    keys, parts, have = ("x", "mask", "target", "tvalue", "outcome", "phase"), [], 0
    for d in sorted(p for p in Path(data_dir).iterdir() if (p / "x.npy").exists()):
        part = {k: np.load(d / f"{k}.npy", mmap_mode="r")[:n - have] for k in keys}
        parts.append(part)
        have += len(part["phase"])
        if have >= n:
            break
    if have < n:
        raise ValueError(f"{data_dir} has {have} rows, want {n}")
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def load_net(path) -> M.GraphNet:
    from catan_rl.mlx_net.az import load_init
    return load_init(path)


def to_batch(rows: dict, idx) -> dict:
    """A train.loss_fn batch (policy target = teacher, value target = teacher/outcome mix)."""
    z = np.maximum(rows["outcome"][idx].astype(np.float32), 0)
    return {"x": mx.array(rows["x"][idx]).astype(mx.float32), "mask": mx.array(rows["mask"][idx]),
            "phases": mx.array(rows["phase"][idx].astype(np.int32)),
            "target": mx.array(rows["target"][idx].astype(np.float32)),
            "value_target": mx.array(0.5 * z + 0.5 * rows["tvalue"][idx].astype(np.float32))}


def timed(fn, reps: int, warmup: int = 2) -> list[float]:
    """Milliseconds of fn() (which must evaluate its work), reps times after warm-up."""
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        out.append(1e3 * (time.perf_counter() - t0))
    return out


def fmt(ms: list[float]) -> str:
    return f"{statistics.median(ms):8.2f}  ({min(ms):.2f}-{max(ms):.2f})"


# ---- stages ------------------------------------------------------------------------------------

def stages(net, tables, batch: dict, reps: int) -> dict[str, list[float]]:
    cfg = TR.LossConfig()
    opt = optim.Adam(learning_rate=0.0, bias_correction=True)     # lr 0: the weights stay put
    opt.init(net.trainable_parameters())
    mx.eval(opt.state)
    grad_fn = nn.value_and_grad(net, lambda m, b: TR.loss_fn(m, b, tables, cfg, False))
    state = [net.state, opt.state]

    def forward(b):
        o = net.outputs(b["x"], aux=False)
        return o["logits"], o["value_logit"]

    def loss(b):
        return TR.loss_fn(net, b, tables, cfg, False)

    def backward(b):
        return grad_fn(net, b)

    def clip(b):
        (_, m), g = grad_fn(net, b)
        g, norm = optim.clip_grad_norm(g, 1.0)
        return m, g, norm

    def step(b):
        (_, m), g = grad_fn(net, b)
        g, norm = optim.clip_grad_norm(g, 1.0)
        if net.compute_dtype is not None:
            return m, norm, TR.guarded_update(net, opt, g)
        opt.update(net, g)
        return m, norm

    fns = {"forward": mx.compile(forward, inputs=state), "+loss": mx.compile(loss, inputs=state),
           "+backward": mx.compile(backward, inputs=state, outputs=state),
           "+clip": mx.compile(clip, inputs=state, outputs=state)}
    step_c = partial(mx.compile, inputs=state, outputs=state)(step)
    runs = {k: (lambda f=f: mx.eval(f(batch))) for k, f in fns.items()}
    runs["+adam (step)"] = lambda: mx.eval(step_c(batch), net.parameters(), opt.state)
    for f in runs.values():
        f(), f()
    out = {k: [] for k in runs}
    for _ in range(reps):                       # interleaved, so drift hits every stage alike
        for k, f in runs.items():
            out[k] += timed(f, 1, 0)
    return out


def host(rows: dict, b: int, net, tables, reps: int) -> dict[str, list[float]]:
    rng = np.random.default_rng(0)
    n = len(rows["phase"])
    idx = [np.sort(rng.permutation(n)[:b]) for _ in range(reps + 2)]
    it = iter(idx)
    gather = timed(lambda: {k: v[next_] for next_ in [next(it)] for k, v in rows.items()}, reps)
    it2 = iter(idx)
    whole = timed(lambda: mx.eval(to_batch(rows, next(it2))), reps)
    return {"numpy gather": gather, "to_batch (gather + casts + copy)": whole}


# ---- ops ------------------------------------------------------------------------------------------

def _tuple(o):
    return tuple(o) if isinstance(o, (tuple, list)) else (o,)


def ops(net, batch: dict, reps: int) -> list[tuple[str, str, int, list[float], list[float]]]:
    """[(layer type, op, uses per step, forward ms, vjp ms)]."""
    c = net.cfg
    if c.norm != "layer" or c.attention_layers:
        raise ValueError("the op profile covers the LayerNorm net without attention")
    k, rows = K.fused(), []

    def add(kind, name, uses, fn, *args):
        """Times fn(*args) and its VJP; returns fn's outputs (evaluated)."""
        args = tuple(args)
        out = fn(*args)
        mx.eval(args, out)
        cots = [mx.random.normal(o.shape).astype(o.dtype) * 1e-3 for o in _tuple(out)]
        mx.eval(cots)
        f = mx.compile(fn)
        g = mx.compile(lambda a, ct: mx.vjp(lambda *z: _tuple(fn(*z)), list(a), list(ct))[1])
        fw = timed(lambda: mx.eval(f(*args)), reps)
        bw = timed(lambda: mx.eval(g(args, cots)), reps)
        rows.append((kind, name, uses, fw, bw))
        return out

    x = net._inputs(batch["x"])
    lin = lambda x, w, b: x @ w.T + b  # noqa: E731
    ln = lambda x, w, b: mx.fast.layer_norm(x, w, b, M.LN_EPS)  # noqa: E731
    half16 = net.emb_c.weight.dtype == mx.float16
    lns = ((lambda x, s, w, b: K.norm("layer", M.LN_EPS)(x, w, b, s)) if half16 else
           (lambda x, s, w, b: mx.fast.layer_norm(x + s, w, b, M.LN_EPS)))
    D, half = c.depth, c.depth // c.global_every
    xc, xt, xe = (mx.contiguous(t.swapaxes(0, 1)) for t in (x.corners, x.tiles, x.edges))
    mx.eval(xc, xt, xe)
    # the input's gradient is not needed: differentiate the weights only
    emb = lambda x: (lambda w, b: x @ w.T + b)  # noqa: E731
    hc = add("embed", "corner embed", 1, emb(xc), net.emb_c.weight, net.emb_c.bias)
    ht = add("embed", "tile embed", 1, emb(xt), net.emb_t.weight, net.emb_t.bias)
    ze = add("embed", "edge embed", 1, emb(xe), net.emb_e.weight, net.emb_e.bias)
    g = add("global", "global embed", 1, lambda x: net._emb_g(x, False), x.glob)
    bl = net.blocks[1]
    s = mx.zeros((c.width,), hc.dtype) + 0.01
    ac = add("norm", "corner norm (+shift)", D + 1, lns, hc, s, bl.norm_c.weight, bl.norm_c.bias)
    at = add("norm", "tile norm (+shift)", D + 1, lns, ht, s, bl.norm_t.weight, bl.norm_t.bias)
    gn = add("global", "global norm", D + 1, ln, g, bl.norm_g.weight, bl.norm_g.bias)
    gb = add("global", "global -> block", D, lambda x, w: x @ w.T, gn, bl.glob.weight)
    wc = mx.concatenate([bl.self_c.weight, bl.msg_c.weight, bl.corner_t.weight], 0)
    wt = mx.concatenate([bl.self_t.weight, bl.tile_c.weight], 0)
    flat = lambda a, w: (a.reshape(-1, a.shape[-1]) @ w.T).reshape(*a.shape[:2], -1)  # noqa: E731
    y = add("matmul", "corner in-multiply 64->192", D, flat, ac, wc)
    t = add("matmul", "tile in-multiply 64->128", D, flat, at, wt)
    uc, ut = add("update", "node + tile update (messages)", D, lambda *a: k.block(*a), y, t, ze, gb,
                 bl.self_c.bias, bl.self_t.bias)
    addmm = lambda h, u, w: mx.addmm(h, u, w.T)  # noqa: E731
    hc = add("matmul", "corner out addmm", D, addmm, hc, uc, bl.out_c.weight)
    ht = add("matmul", "tile out addmm", D, addmm, ht, ut, bl.out_t.weight)
    pool = lambda a, b: mx.concatenate([a.mean(0), a.max(0), b.mean(0), b.max(0)], -1)  # noqa: E731
    p = add("pool", "mean/max pool", half + 1, pool, hc, ht)
    add("global", "global update", half, lambda p, w, b: lin(nn.gelu(bl.norm_pool(p)), w, b), p,
        bl.up_g.weight, bl.up_g.bias)
    ag = g
    cg = net.ctx(ag)
    wh = mx.concatenate([net.h_corner.weight, net.h_edge.weight], 0)
    ph = add("heads", "head in-multiply 64->128", 1, flat, ac, wh)
    fe = add("heads", "edge head multiply", 1, lambda z, w: z @ w.T, ze, net.h_edgef.weight)
    add("heads", "corner + edge readout", 1, lambda *a: k.readouts(*a), ph, fe, cg, net.h_corner.bias,
        net.o_corner.weight, net.o_corner.bias, net.h_edge.bias, net.o_edge.weight, net.o_edge.bias)
    pt = add("heads", "tile head multiply", 1, lambda z, w: z @ w.T, at, net.h_tile.weight)
    add("heads", "tile readout", 1, lambda *a: k.readout(*a), pt, cg, net.h_tile.bias,
        net.o_tile.weight, net.o_tile.bias)
    add("global", "trunk + value + global logits", 1,
        lambda a, b: (lambda z: (net.o_glob(z), net.o_value(z)))(net._trunk(mx.concatenate([a, b], -1), False)),
        ag, net.norm_pool(p))
    return rows


# ---- report ------------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--init", required=True)
    p.add_argument("--batches", default="1024,4096,8192")
    p.add_argument("--ops-batches", default="1024")
    p.add_argument("--compute-dtype", default="float32", choices=("float32", "float16"))
    p.add_argument("--reps", type=int, default=7)
    a = p.parse_args()
    batches = [int(b) for b in a.batches.split(",") if b]
    op_batches = [int(b) for b in a.ops_batches.split(",") if b]
    med = statistics.median
    net, op_net = load_net(a.init), load_net(a.init)
    TR.set_compute_dtype(net, a.compute_dtype)
    if a.compute_dtype == "float16":
        op_net.set_dtype(mx.float16)
    tables = TR.PolicyTables.from_engine(net.cfg)
    rows = load_rows(a.data, max(batches + op_batches))
    whole = {}
    for b in sorted(set(batches + op_batches)):
        batch = to_batch(rows, slice(0, b))
        mx.eval(batch)
        mx.clear_cache()
        mx.reset_peak_memory()
        base = mx.get_active_memory()
        st = stages(net, tables, batch, a.reps)
        peak, prev = mx.get_peak_memory(), 0.0
        whole[b] = {k: med(v) for k, v in st.items()}
        print(f"\n== batch {b}: {1e3 * b / med(st['+adam (step)']):.0f} samples/s, peak "
              f"{peak / 2**30:.2f} GB (inputs and weights {base / 2**30:.2f})")
        for k, v in st.items():
            print(f"  {k:14s} cumulative {fmt(v)} ms   stage {med(v) - prev:8.2f} ms")
            prev = med(v)
        for k, v in host(rows, b, net, tables, a.reps).items():
            print(f"  host: {k:36s} {fmt(v)} ms")
        if b in op_batches:
            table = ops(op_net, batch, a.reps)
            f_sum = sum(u * med(f) for _, _, u, f, _ in table)
            b_sum = sum(u * med(v) for _, _, u, _, v in table)
            total, kinds = f_sum + b_sum, {}
            print(f"  {'op':34s} uses  fwd ms/use  vjp ms/use  fwd total  vjp total  share")
            for kind, name, u, f, v in table:
                ft, vt = u * med(f), u * med(v)
                kinds.setdefault(kind, [0.0, 0.0])
                kinds[kind][0] += ft
                kinds[kind][1] += vt
                print(f"  {name:34s} {u:4d}  {med(f):10.2f}  {med(v):10.2f}  {ft:9.1f}  {vt:9.1f}  "
                      f"{100 * (ft + vt) / total:4.1f}%")
            for kind, (ft, vt) in kinds.items():
                print(f"  = {kind:32s}                                {ft:9.1f}  {vt:9.1f}  "
                      f"{100 * (ft + vt) / total:4.1f}%")
            fw, bk = whole[b]["forward"], whole[b]["+backward"] - whole[b]["+loss"]
            print(f"  coverage: ops forward {f_sum:.1f} of {fw:.1f} ms ({100 * f_sum / fw:.0f}%), "
                  f"ops vjp {b_sum:.1f} of {bk:.1f} ms ({100 * b_sum / bk:.0f}%)")
        del batch
        mx.clear_cache()


if __name__ == "__main__":
    main()
