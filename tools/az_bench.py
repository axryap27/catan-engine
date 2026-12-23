#!/usr/bin/env python3
"""Self-play throughput of search self-play (ce.graph_az_selfplay) with the forward pass on the
CPU, on the GPU (MLX) and on both, plus the GPU's half-precision error.

  PYTHONPATH=build/python/bind .venv/bin/python tools/az_bench.py --init <checkpoint.safetensors>

Every arm searches with zero-sum leaves, a Gumbel root and --sims simulations per decision, every
decision a full search, for --seconds (games are abandoned at the end, so the batches stay full;
nothing is recorded). decisions/s = simulations/s / sims; with every search full that is also the
policy targets/s. Each arm prints one JSON line. An arm is
  cpu:THREADSxBATCH                      C++ BLAS, one forward pass per thread and round
  gpu16:THREADSxBATCH[:MAX]              MLX float16 (gpu32: float32), at most MAX per batch
  gpu16:THREADSxBATCH:MAX+LOCALxBATCH    hybrid: LOCAL more threads on the CPU

--quiet starts an arm only when no train_mlx.py, h2h.py or distill_label.py process runs, waiting
up to --wait minutes for them to end; --lock DIR also takes a lock shared with other benchmarks
(mkdir DIR, removed after each arm); --idle C waits until all other processes together use at most
C cores for 10 seconds. Every arm prints what the others used while it ran (other_cores): a CPU arm
loses far more to them than a GPU arm, so compare arms only where that is small. --repeat N runs
the list of arms N times over (A B A B ...) and ends with each arm's mean and spread; trust a
comparison only where an arm's repeats agree."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "train"))
ARMS = ("cpu:12x16", "cpu:12x32", "gpu16:4x128:1024", "gpu16:4x256:1024", "gpu32:4x256:1024",
        "gpu16:3x256:1024+6x16", "gpu16:3x256:1024+9x16", "gpu16:3x256:1024+11x16")


def busy() -> list[str]:
    """Commands of running python processes that train or play matches."""
    ps = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    return [ln.strip()[:120] for ln in ps.splitlines()
            if re.search(r"ython\S*\s.*(train_mlx|h2h|distill_label)\.py", ln) and "az_bench" not in ln]


def cpu_ticks() -> tuple[int, int]:
    """(busy, total) ticks of all cores since boot (macOS)."""
    libc = ctypes.CDLL(None)
    t, n = (ctypes.c_uint32 * 4)(), ctypes.c_uint32(4)
    libc.mach_host_self.restype = ctypes.c_uint32
    if libc.host_statistics(ctypes.c_uint32(libc.mach_host_self()), 3, t, ctypes.byref(n)):
        raise OSError("host_statistics failed")
    return t[0] + t[1] + t[3], sum(t)     # user, system, idle, nice


def cores_used(a: tuple[int, int], b: tuple[int, int]) -> float:
    return (os.cpu_count() or 1) * ((b[0] - a[0]) % 2**32) / max(1, (b[1] - a[1]) % 2**32)


@contextlib.contextmanager
def turn(args):
    """Holds the machine for one arm: quiet (--quiet) and with the lock (--lock), or exits."""
    end = time.time() + 60 * args.wait
    while True:
        blockers = busy() if args.quiet else []
        if not blockers and args.idle is not None:
            a = cpu_ticks()
            time.sleep(10)
            used = cores_used(a, cpu_ticks())
            if used > args.idle:
                blockers = [f"other processes use {used:.1f} cores"]
        if not blockers:
            if not args.lock:
                break
            try:
                os.mkdir(args.lock)
            except FileExistsError:
                blockers = [f"lock {args.lock}"]
            else:
                if not (args.quiet and busy()):   # nothing started meanwhile
                    break
                os.rmdir(args.lock)
        if time.time() > end:
            sys.exit("not quiet:\n  " + "\n  ".join(blockers))
        time.sleep(5)
    try:
        yield
    finally:
        if args.lock:
            os.rmdir(args.lock)


def run_arm(arm: str, ce, weights: bytes, net, args) -> dict:
    from catan_rl.mlx_net.az import MLXForward
    m = re.fullmatch(r"(cpu|gpu16|gpu32):(\d+)x(\d+)(?::(\d+))?(?:\+(\d+)x(\d+))?", arm)
    if not m:
        sys.exit(f"bad arm {arm}")
    kind, threads, batch = m[1], int(m[2]), int(m[3])
    kw = {}
    if kind != "cpu":
        fwd = MLXForward(net, half=kind == "gpu16")
        size = 64
        while size <= int(m[4] or 1024):          # compile outside the clock
            fwd(np.zeros((size, ce.GRAPH_INPUT_SIZE), np.float16))
            size *= 2
        kw = dict(forward=fwd, max_batch=int(m[4] or 1024), local_threads=int(m[5] or 0),
                  local_batch=int(m[6] or 16), served_min=args.served_min)
    cpp = ce.GraphNet(weights)
    if ce.GraphNet.blas_available():
        cpp.set_backend("blas")
    load, others = os.getloadavg()[0], len(busy())
    cpu0, t0, ticks = time.process_time(), time.perf_counter(), cpu_ticks()
    raw = ce.graph_az_selfplay(cpp, args.games, first_seed=1,
                               threads=threads, batch=batch, simulations=args.sims, record=False,
                               root="gumbel", stop_after=args.seconds, **kw)
    dt = time.perf_counter() - t0
    own = (time.process_time() - cpu0) / dt
    others_used = max(0.0, cores_used(ticks, cpu_ticks()) - own)
    st = raw["stats"]
    # Finished searches' simulations plus what the unfinished ones evaluated.
    evals = st["positions"] / dt
    per_sim = raw["evaluations"].sum() / max(1, raw["simulations"].sum())
    out = {"arm": arm, "seconds": round(dt, 1), "load": round(load, 1), "others": others,
           "evals_per_s": round(evals), "decisions_per_s": round(evals / per_sim / args.sims, 1),
           "cpu_cores": round(own, 1), "other_cores": round(others_used, 1)}
    if kind == "cpu":
        out["mean_batch"] = round(st["positions"] / max(1, st["forwards"]), 1)
        out["forward_share"] = round(st["forward_seconds"] / st["total_seconds"], 3)
        out["encode_share"] = round(st["encode_seconds"] / st["total_seconds"], 3)
    else:
        out["gpu_evals_per_s"] = round(st["served_positions"] / dt)
        out["gpu_mean_batch"] = round(st["served_positions"] / max(1, st["served_forwards"]), 1)
        out["gpu_busy"] = round(st["served_seconds"] / dt, 3)
        out["gpu_waiting"] = round(st["served_idle_seconds"] / dt, 3)
    return out


def precision_error(ce, weights: bytes, net, games: int = 6) -> dict:
    """fp16 and fp32 on the GPU against the C++ float32 net, on self-play positions."""
    from catan_rl.mlx_net.az import MLXForward
    cpp = ce.GraphNet(weights)
    if ce.GraphNet.blas_available():
        cpp.set_backend("blas")
    raw = ce.graph_az_selfplay(cpp, games, first_seed=9_000, threads=4, batch=2, simulations=4, half=True)
    x, mask = raw["x"], raw["mask"][:, :13] != 0
    l0, v0 = cpp.forward(x.astype(np.float32))
    win0 = 1 / (1 + np.exp(-v0.astype(np.float64)))

    def types(l):
        z = np.where(mask, l[:, :13], -np.inf)
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    legal = raw["mask"] != 0
    p0, out = types(l0), {"positions": len(x)}
    for name, half in (("fp16", True), ("fp32", False)):
        f = MLXForward(net, half=half)
        parts = [f(x[i:i + 1024]) for i in range(0, len(x), 1024)]
        l1, w1 = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        dl, dv, p1 = np.abs(l1 - l0)[legal], np.abs(w1 - win0), types(l1)
        kl = (p0 * np.log(np.maximum(p0, 1e-30) / np.maximum(p1, 1e-30))).sum(1)
        out[name] = {"logit_mean": float(dl.mean()), "logit_max": float(dl.max()),
                     "win_prob_mean": float(dv.mean()), "win_prob_max": float(dv.max()),
                     "type_kl_mean": float(kl.mean()), "type_kl_max": float(kl.max()),
                     "top_type_agrees": float((p0.argmax(1) == p1.argmax(1)).mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="a trainer checkpoint or model.save file")
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--sims", type=int, default=256)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--served-min", type=int, default=32, help="az.h's served_min")
    ap.add_argument("--games", type=int, default=20_000, help="upper bound; --seconds ends an arm first")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--wait", type=float, default=0, help="minutes to wait for quiet")
    ap.add_argument("--error", action="store_true", help="print the precision errors first")
    ap.add_argument("--idle", type=float, default=None, metavar="CORES")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--lock", default=None, metavar="DIR")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # so the lock is removed
    from catan_rl import graphnet_export
    from catan_rl.engine import ce
    from catan_rl.mlx_net import az, convert
    net = az.load_init(args.init)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "net.bin"
        graphnet_export.write(convert.mlx_to_torch(net), path, ce.GRAPH_FEATURE_VERSION)
        weights = path.read_bytes()
    ce.GraphNet.blas_single_threaded()
    if args.error:
        print(json.dumps({"precision": precision_error(ce, weights, net)}), flush=True)
    rates: dict[str, list[float]] = {}
    for arm in args.arms * args.repeat:
        with turn(args):
            r = run_arm(arm, ce, weights, net, args)
        rates.setdefault(arm, []).append(r["decisions_per_s"])
        print(json.dumps(r), flush=True)
    if args.repeat > 1:
        for arm, v in rates.items():
            print(f"{arm:28s} decisions/s {np.mean(v):7.1f}  spread {100 * (max(v) - min(v)) / np.mean(v):.1f}%  {v}")


if __name__ == "__main__":
    main()
