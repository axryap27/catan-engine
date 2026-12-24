"""One GPU process that evaluates nets for every h2h worker, with continuous batching: theirs, and
ours for the playouts of the move check (selfplay/move_check.h).

Their search asks for about 14 positions at a time and pads them to 64, so workers that each own
the GPU spend most of it on padding and on waiting for one another. Here a worker writes its
positions to shared memory and tells the server, which, whenever the GPU is free, takes whatever
is waiting (oldest first, whole requests) as the next forward pass. Nothing waits for a batch to
fill: while one pass runs, the next one collects.

Same games: a pass is padded to one of BUCKETS and never exceeds MAX_ROWS. Their net's outputs
are bit-identical in passes of 64 (what their search pads to) and 128 rows; from 256 on some
differ by about 1e-5, which can flip a near-tie. So a match plays the same games with and without
the server (train/tests/test_h2h.py). The luck reference otherwise pads to 16 rows, so a game's
luck may differ in the sixth decimal. Our net runs in half precision here, in a worker in single: a match
with the move check can differ between the two in near-ties.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import tempfile
from collections import deque
from multiprocessing import connection, shared_memory

import numpy as np

MAX_ROWS = 128
BUCKETS = (64, 128)
DEPTH = 2      # passes given to the GPU at once, so it does not idle between them


class RemoteEvaluator:
    """Stands in for their MLXEvaluator in a worker: (obs, mask, n) -> logits, values."""
    obs_version = 2

    def __init__(self, address: str, ckpt: str, obs_dim: int, actions: int):
        self.obs_dim, self.rows, self.batches = obs_dim, 0, 0
        size = MAX_ROWS * (2 * obs_dim + 4 * actions + 4)
        self.shm = shared_memory.SharedMemory(create=True, size=size, track=False)
        try:
            self.x, self.logits, self.values = _views(self.shm, obs_dim, actions)
            self.conn = connection.Client(address)
            self.conn.send((self.shm.name, ckpt, obs_dim, actions))
            self.conn.recv()      # attached: the name is no longer needed
        finally:
            self.shm.unlink()

    def __call__(self, obs, mask, n):
        out = []
        for lo in range(0, n, MAX_ROWS):
            k = min(MAX_ROWS, n - lo)
            self.x[:k] = obs[lo:lo + k]
            self.conn.send_bytes(k.to_bytes(4, "little"))
            error = self.conn.recv_bytes()
            if error:
                raise RuntimeError("evaluation server: " + error.decode())
            out.append((self.logits[:k].copy(), self.values[:k].copy()))
        self.rows += n
        self.batches += len(out)
        return out[0] if len(out) == 1 else tuple(np.concatenate(p) for p in zip(*out))


def _views(shm, obs_dim: int, actions: int):
    x = np.ndarray((MAX_ROWS, obs_dim), np.float16, shm.buf)
    logits = np.ndarray((MAX_ROWS, actions), np.float32, shm.buf, x.nbytes)
    return x, logits, np.ndarray((MAX_ROWS,), np.float32, shm.buf, x.nbytes + logits.nbytes)


def take_batch(waiting: deque) -> list:
    """The next pass from (client, rows) in order of arrival: whole requests of the oldest one's
    net, at most MAX_ROWS rows. The rest keep their order."""
    ckpt, batch, rows, rest = waiting[0][0].ckpt, [], 0, []
    while waiting:
        c, n = waiting.popleft()
        if c.ckpt == ckpt and rows + n <= MAX_ROWS:
            batch.append((c, n))
            rows += n
        else:
            rest.append((c, n))
    waiting.extend(rest)
    return batch


class OurNet:
    """A GraphNet weights file (.bin) on the GPU in half precision: _forward(x) -> logits, P(win)."""

    def __init__(self, path: str):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
        from catan_rl import graphnet_export
        from catan_rl.mlx_net import az, convert
        net = graphnet_export.from_bytes(Path(path).read_bytes())
        self._forward = az.MLXForward(convert.torch_to_mlx(net))._f


class _Client:
    def __init__(self, conn):
        self.conn = conn
        name, self.ckpt, obs_dim, actions = conn.recv()
        self.shm = shared_memory.SharedMemory(name, track=False)
        self.x, self.logits, self.values = _views(self.shm, obs_dim, actions)
        conn.send(True)


def _serve(address: str, theirs_root: str, ready, stats) -> None:
    import sys
    sys.path.insert(0, theirs_root)
    from catan.search import load_evaluator

    import mlx.core as mx

    parent, nets, clients, waiting = os.getppid(), {}, {}, deque()
    running: deque = deque()               # passes the GPU has: (batch, outputs or an error)

    def start(batch):
        try:
            ckpt = batch[0][0].ckpt
            if ckpt not in nets:
                nets[ckpt] = OurNet(ckpt) if ckpt.endswith(".bin") else load_evaluator(ckpt)
            n = sum(k for _, k in batch)
            rows = next(b for b in BUCKETS if n <= b)
            x = np.zeros((rows, batch[0][0].x.shape[1]), np.float16)
            at = 0
            for c, k in batch:
                x[at:at + k] = c.x[:k]
                at += k
            out = [o.astype(mx.float32) for o in nets[ckpt]._forward(mx.array(x))]
            mx.async_eval(*out)
            for i, v in enumerate((1, len(batch), n, rows)):
                stats[i] += v
            running.append((batch, out))
        except Exception as e:
            running.append((batch, e))

    def finish(batch, out):
        error, at = b"", 0
        try:
            if isinstance(out, Exception):
                raise out
            logits, values = (np.array(o) for o in out)
            for c, k in batch:
                c.logits[:k], c.values[:k] = logits[at:at + k], values[at:at + k]
                at += k
        except Exception as e:
            error = f"{type(e).__name__}: {e}".encode()
        for c, _ in batch:
            try:
                c.conn.send_bytes(error)
            except OSError:
                clients.pop(c.conn, None)

    with connection.Listener(address, backlog=128) as listener:
        ready.set()
        door = listener._listener._socket
        while os.getppid() == parent:      # do not outlive the match
            for c in connection.wait([door, *clients], timeout=0 if waiting or running else 2.0):
                try:
                    if c is door:
                        conn = listener.accept()
                        clients[conn] = _Client(conn)
                    else:
                        waiting.append((clients[c], int.from_bytes(c.recv_bytes(), "little")))
                except (EOFError, OSError):      # that worker is gone
                    clients.pop(c, None)
            # An idle GPU gets what there is; a busy one gets a next pass once that is nearly full.
            if waiting and (not running or len(running) < DEPTH
                            and sum(n for _, n in waiting) >= MAX_ROWS - 16):
                start(take_batch(waiting))
            elif running:
                finish(*running.popleft())


class EvalServer:
    """`with EvalServer(theirs_root) as s:` runs the server; workers connect to s.address."""

    def __init__(self, theirs_root):
        self.root = str(theirs_root)

    def __enter__(self):
        ctx = mp.get_context("spawn")
        self.dir = tempfile.TemporaryDirectory(prefix="h2h-")
        self.address = os.path.join(self.dir.name, "s")
        ready = ctx.Event()
        self.stats = ctx.Array("q", 4, lock=False)
        self.proc = ctx.Process(target=_serve, args=(self.address, self.root, ready, self.stats),
                                daemon=True)
        self.proc.start()
        if not ready.wait(60):
            self.__exit__()
            raise RuntimeError("the evaluation server did not start")
        return self

    def __exit__(self, *_):
        self.proc.terminate()
        self.proc.join()
        self.dir.cleanup()

    def summary(self) -> str:
        passes, requests, rows, padded = self.stats
        if not passes:
            return "evaluation server: unused"
        return (f"evaluation server: {rows} positions in {passes} passes, {rows / passes:.1f} rows "
                f"and {requests / passes:.1f} requests a pass, {100 * rows / padded:.0f}% full")
