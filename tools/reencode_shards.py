#!/usr/bin/env python3
"""Re-encodes distillation shards (tools/distill_label.py) with this engine's graph encoder, from
their replay logs, without the teacher.

    PYTHONPATH=build/python/bind .venv/bin/python tools/reencode_shards.py \
        data/distill/d1 data/distill/d1_v2 --workers 4 [--shards 2]

Every shard SRC/<name>/ (symlinks are followed) becomes DST/<name>/: a new x.npy and meta.json
(feature_version, encode_input, reencoded_from); the other files are copied (copy-on-write clones
where the file system has them, so they take no space). SRC is never written. Each game is
replayed once, in order, encoding its rows on the way.

Each row is checked: the decider, phase and mask of the replayed position must equal the stored
ones, and the new features, taken back to the stored version (graph_versions.v2_to_v1), must
equal the stored x bit for bit. A shard that fails stops the run and is not written. Finished
shards are skipped, so an interrupted run can be repeated.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from catan_rl import graph_versions as V  # noqa: E402

BLOCK = 1024                            # rows checked and written at a time


def shard_dirs(src: Path) -> list[Path]:
    return sorted(p for p in src.iterdir() if p.is_dir() and not p.name.endswith(".tmp")
                  and (p / "meta.json").exists() and (p / "x.npy").exists())


def positions(ce, games, replay: np.ndarray):
    """Yields the Game at each of the shard's rows, in order (valid until the next one)."""
    log = games["log"].tolist()
    offset = games["log_offset"].tolist()
    row = 0
    for board, n, lo, hi in zip(games["board"].tolist(), games["rows"].tolist(), offset, offset[1:]):
        g = ce.Game(int(board), variant="dcog1v1", auto_chance=False)
        step, chance = g.step, g.apply_chance
        at = 0
        for upto, t1, a1, t2, a2 in replay[row:row + n].tolist():
            if not at <= upto <= hi - lo:
                raise RuntimeError(f"row {row}: replay index {upto} after {at} (log of {hi - lo})")
            for kind, a, b in log[lo + at:lo + upto]:
                if kind == 0:
                    step(a, b)
                else:
                    chance(a)
            at = upto
            here = g
            if t1 >= 0:                 # an off-path sub-step row
                here = g.copy()
                here.step(t1, a1)
                if t2 >= 0:
                    here.step(t2, a2)
            yield here
        row += n
    if row != len(replay):
        raise RuntimeError(f"games.npz counts {row} rows, the shard has {len(replay)}")


def clone(src: Path, dst: Path) -> None:
    """Copies a file, as a copy-on-write clone where possible (macOS cp -c)."""
    if sys.platform == "darwin" and subprocess.run(
            ["cp", "-cL", str(src), str(dst)], stderr=subprocess.DEVNULL).returncode == 0:
        return
    shutil.copyfile(src, dst)


def reencode(ce, src: Path, dst: Path) -> int:
    """Writes dst, the shard src under this engine's encoder; returns its rows."""
    meta = json.loads((src / "meta.json").read_text())
    old_version, version = int(meta["feature_version"]), int(ce.GRAPH_FEATURE_VERSION)
    if version != 2 or old_version not in (1, 2):
        raise RuntimeError(f"{src}: cannot check version {old_version} shards against version {version}")
    back = V.v2_to_v1 if old_version == 1 else lambda x: x
    games = np.load(src / "games.npz")
    load = {k: np.load(src / f"{k}.npy", mmap_mode="r") for k in ("x", "mask", "phase", "seat", "replay")}
    n, width = len(load["x"]), int(ce.GRAPH_INPUT_SIZE)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    out = np.lib.format.open_memmap(tmp / "x.npy", "w+", np.float16, (n, width))
    x = np.empty((BLOCK, width), np.float32)
    mask = np.empty((BLOCK, load["mask"].shape[1]), np.uint8)
    who = np.empty((BLOCK, 2), np.uint8)

    def flush(lo: int, k: int) -> None:
        half = x[:k].astype(np.float16)
        s = slice(lo, lo + k)
        same = ((who[:k, 0] == load["seat"][s]) & (who[:k, 1] == load["phase"][s])
                & (mask[:k] == load["mask"][s]).all(1))
        if not same.all():
            raise RuntimeError(f"{src} row {lo + int(np.argmin(same))}: the replay does not reach "
                               f"the stored decision")
        differ = back(half).view(np.uint16) != load["x"][s].view(np.uint16)
        if differ.any():
            i, j = np.argwhere(differ)[0]
            raise RuntimeError(f"{src} row {lo + i}: column {j} differs from the stored features "
                               f"({int(differ.any(1).sum())} of {k} rows)")
        out[s] = half

    k = lo = 0
    for g in positions(ce, games, np.asarray(load["replay"])):
        x[k] = g.graph_observation()
        mask[k] = g.mask()
        who[k] = g.decider, int(g.phase)
        k += 1
        if k == BLOCK:
            flush(lo, k)
            lo, k = lo + k, 0
    flush(lo, k)
    out.flush()
    del out
    for f in sorted(src.iterdir()):
        if f.name not in ("x.npy", "meta.json") and f.is_file():
            clone(f, tmp / f.name)
    meta.update(feature_version=version, encode_input=width,
                reencoded_from={"shard": str(src.resolve()), "feature_version": old_version})
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    os.replace(tmp, dst)
    return n


def _job(args):
    from catan_rl.engine import ce
    src, dst = args
    t0 = time.time()
    return src.name, reencode(ce, src, dst), time.time() - t0


def run(src: Path, dst: Path, workers: int = 1, shards: int = 0, log=print) -> int:
    """Re-encodes the first `shards` shards (0: all) of src into dst; returns the rows written."""
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("SRC and DST must differ")
    dirs = shard_dirs(src)[:shards or None]
    if not dirs:
        raise FileNotFoundError(f"no shards in {src}")
    dst.mkdir(parents=True, exist_ok=True)
    jobs = [(d, dst / d.name) for d in dirs if not (dst / d.name).exists()]
    log(f"{len(jobs)} shards to re-encode into {dst} ({len(dirs) - len(jobs)} done)")
    t0, rows = time.time(), 0

    def finished(results):
        nonlocal rows
        for i, (name, n, dt) in enumerate(results, 1):
            rows += n
            log(f"{i}/{len(jobs)} {name}: {n} rows, {n / dt:.0f} rows/s in its process; "
                f"{rows / (time.time() - t0):.0f} rows/s overall")

    if workers <= 1:
        finished(map(_job, jobs))
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            finished(pool.imap_unordered(_job, jobs))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--shards", type=int, default=0, help="only the first N shards (0: all)")
    a = ap.parse_args()
    run(a.src, a.dst, a.workers, a.shards)
    return 0


if __name__ == "__main__":
    sys.exit(main())
