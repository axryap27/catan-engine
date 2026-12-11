"""Paired comparison of two catan_match --csv files (slot 0's wins, "1 a vs 3 b" lineups).

    .venv/bin/python train/paired_match.py old.csv new.csv

Each file holds one line per game: lineup, seed, rotation, the winning slot (-1: none), the
slots' VP. Games are matched by (seed, rotation); slot 0's win rate in each file is printed with
a Wilson 95% interval, and the difference new - old with a 95% interval clustered by board (the
per-seed mean differences over its rotations, so the 4 games of one board count as one draw).
"""

import argparse
import csv
import math
import sys
from collections import defaultdict

Z = 1.96


def read(path: str) -> dict[tuple[int, int], int]:
    out = {}
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            out[(int(row[1]), int(row[2]))] = int(row[3] == "0")
    return out


def wilson(wins: int, n: int) -> tuple[float, float]:
    p = wins / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return c - h, c + h


def compare(old: dict, new: dict) -> dict:
    keys = sorted(set(old) & set(new))
    if len(keys) < 2:
        raise ValueError("fewer than 2 games in common")
    by_seed = defaultdict(list)
    for k in keys:
        by_seed[k[0]].append(new[k] - old[k])
    means = [sum(v) / len(v) for v in by_seed.values()]
    n = len(means)
    mean = sum(new[k] - old[k] for k in keys) / len(keys)
    var = sum((m - sum(means) / n) ** 2 for m in means) / (n - 1)
    se = math.sqrt(var / n)
    return {"games": len(keys), "boards": n,
            "old": sum(old[k] for k in keys) / len(keys),
            "new": sum(new[k] for k in keys) / len(keys),
            "diff": mean, "ci": Z * se}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("old")
    p.add_argument("new")
    args = p.parse_args(argv)
    old, new = read(args.old), read(args.new)
    r = compare(old, new)
    for name, key in (("old", "old"), ("new", "new")):
        wins = round(r[key] * r["games"])
        lo, hi = wilson(wins, r["games"])
        print(f"{name}: {100 * r[key]:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]  ({r['games']} games)")
    print(f"new - old: {100 * r['diff']:+.1f} +- {100 * r['ci']:.1f} points "
          f"(clustered by board, {r['boards']} boards)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
