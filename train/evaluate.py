"""Evaluate trained networks properly: many games, sampling and top-move play, paired.

    .venv/bin/python train/evaluate.py runs/ppo__seed0 runs/clones/tiles_online.pt --games 2000
    .venv/bin/python train/evaluate.py runs/ppo/checkpoint.pt --opponent random --mode deterministic

A source is a trainer run directory (its checkpoint.pt), a checkpoint.pt file, or a weights file
from imitate.py fit. Each plays --games games against three bots of one kind (--opponent greedy
or random), in seat i % 4 of game i on board seed first_seed + i (default 1..: the evaluation
boards, disjoint from training's 1,000,000+), so every seat is played equally often. 25% is
parity in a 4-player game.

--mode: "sampling" draws each move from the policy, "deterministic" always plays the top move
(actions.mode), "both" (default) does each. For every source and mode it prints wins/games, the
win rate with a Wilson 95% interval, the mean VP and the games the turn cap ended.

The trainer's own 200-400 game evaluations are too noisy to see a few points of edge (+-4
points); 2000 games give about +-2. With two or more sources, all play the same boards and seats
(and the bot draws the same moves), and each is also compared with the first source by its
per-board win indicators: the mean difference with a 95% interval from the per-board differences
(paired_difference), which is tighter than comparing two separate intervals. --json PATH writes
everything, including each source's per-board wins.

Games are played in the Python loop (rollout.play) in both modes: the C++ rollout draws every
move from its own counter-based generator and has no top-move mode. --threads sets torch's CPU
threads.
"""

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from catan_rl import actor_critic, imitation
from catan_rl.evaluate import wilson
from catan_rl.policy import Agent, PolicyNet
from catan_rl.rollout import Episodes, play
from catan_rl.tiles import TileNet

MODES = ("sampling", "deterministic")
OPPONENTS = ("greedy", "random")
Z = 1.96  # 95%
AGENT_SEED = 0   # the sampling generator of every source's agent
BOT_SEED = 1     # the random bot's generator (the same draws for every source)


def load_source(path: str | Path) -> tuple[str, torch.nn.Module, dict]:
    """(name, net in eval mode, info) of a weight source: a run directory (its checkpoint.pt), a
    checkpoint.pt path, or a weights file from imitate.py fit. info says what was loaded (kind,
    arch, hidden, layers, and for checkpoints the algorithm and update). ValueError if it is
    none of these."""
    path = Path(path)
    if path.is_dir():
        path = path / "checkpoint.pt"
        if not path.exists():
            raise ValueError(f"{path.parent} has no checkpoint.pt")
    if not path.exists():
        raise ValueError(f"no such file: {path}")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(blob, dict) and {"config", "net", "update"} <= set(blob):
        config = blob["config"]
        config = config if isinstance(config, dict) else dataclasses.asdict(config)
        arch, hidden, layers = config.get("arch", "mlp"), config["hidden"], config["layers"]
        algorithm = blob.get("algorithm", "reinforce")
        if algorithm == "reinforce":  # a policy without a critic
            net = TileNet(hidden, layers) if arch == "tiles" else PolicyNet(hidden, layers)
        else:
            net = actor_critic.make_net(arch, hidden, layers)
        net.load_state_dict(blob["net"])
        name = f"{path.parent.name} u{blob['update']}"
        info = {"kind": "checkpoint", "path": str(path), "algorithm": algorithm,
                "update": int(blob["update"])}
    elif isinstance(blob, dict) and {"header", "state_dict"} <= set(blob):
        header = blob["header"]
        arch, hidden, layers = header["arch"], header["hidden"], header["layers"]
        net = actor_critic.make_net(arch, hidden, layers)
        imitation.load_weights(net, path, arch, hidden, layers)
        name = path.name
        info = {"kind": "clone", "path": str(path)}
    else:
        raise ValueError(f"{path} is neither a trainer checkpoint nor a weights file")
    info.update(arch=arch, hidden=hidden, layers=layers)
    net.eval()
    return name, net, info


def play_source(net: torch.nn.Module, deterministic: bool, opponent: str, games: int,
                first_seed: int) -> Episodes:
    """The net in seat i % 4 of game i against three `opponent` bots (rollout.play); sampling
    draws from fixed generators, so the same net and arguments give the same games."""
    agent = Agent(net, generator=torch.Generator().manual_seed(AGENT_SEED),
                  deterministic=deterministic)
    return play(agent, opponent, games, first_seed,
                generator=torch.Generator().manual_seed(BOT_SEED))


def paired_difference(wins: np.ndarray, base: np.ndarray) -> dict:
    """Per-board win indicators `wins` against `base` (same boards and seats, 0/1 arrays of one
    length n >= 2): the mean difference (wins - base), its standard error from the per-board
    differences (sample std, ddof=1, over sqrt(n)) and the 95% interval mean +- 1.96 se."""
    wins, base = np.asarray(wins, dtype=np.float64), np.asarray(base, dtype=np.float64)
    if wins.ndim != 1 or wins.shape != base.shape or len(wins) < 2:
        raise ValueError("paired_difference needs two equal-length arrays of at least 2 games")
    d = wins - base
    mean = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(len(d)))
    return {"mean": mean, "se": se, "ci_low": mean - Z * se, "ci_high": mean + Z * se,
            "games": len(d)}


def evaluate_sources(paths: list[str], opponent: str = "greedy", games: int = 2000,
                     mode: str = "both", first_seed: int = 1, log=None) -> list[dict]:
    """One result per (source, mode): name, mode, wins, games, win_rate, ci_low, ci_high,
    mean_vp, capped, seconds, won (the per-board 0/1 list), and for every source after the first
    (per mode) vs_first, a paired_difference. `log` gets each result line as it finishes."""
    if opponent not in OPPONENTS or mode not in (*MODES, "both"):
        raise ValueError(f"opponent must be one of {OPPONENTS}, mode one of {(*MODES, 'both')}")
    modes = MODES if mode == "both" else (mode,)
    results: list[dict] = []
    first: dict[str, tuple[str, np.ndarray]] = {}  # per mode: the first source's name and wins
    for path in paths:
        name, net, info = load_source(path)
        for m in modes:
            ep = play_source(net, m == "deterministic", opponent, games, first_seed)
            won = ep.won.astype(np.int64)
            wins = int(won.sum())
            lo, hi = wilson(wins, games)
            r = {"source": str(path), "name": name, "info": info, "mode": m,
                 "opponent": opponent, "first_seed": first_seed, "wins": wins, "games": games,
                 "win_rate": wins / games, "ci_low": lo, "ci_high": hi,
                 "mean_vp": float(ep.vp.mean()), "capped": int(ep.capped.sum()),
                 "seconds": ep.seconds, "won": won.tolist()}
            if m not in first:
                first[m] = (name, won)
            elif games >= 2:
                r["vs_first"] = {"first": first[m][0], **paired_difference(won, first[m][1])}
            results.append(r)
            if log:
                log(format_result(r))
    return results


def format_result(r: dict) -> str:
    line = (f"{r['name']:<36} {r['mode']:<13} {r['wins']}/{r['games']} = "
            f"{100 * r['win_rate']:.1f}% [{100 * r['ci_low']:.1f}, {100 * r['ci_high']:.1f}]  "
            f"vp {r['mean_vp']:.2f}  capped {r['capped']}")
    d = r.get("vs_first")
    if d:
        line += (f"  | vs first {100 * d['mean']:+.1f} pts "
                 f"[{100 * d['ci_low']:+.1f}, {100 * d['ci_high']:+.1f}]")
    return line


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="+", metavar="SOURCE",
                   help="a run directory, a checkpoint.pt, or a weights file from imitate.py fit; "
                        "with several, all play the same boards and seats")
    p.add_argument("--opponent", choices=OPPONENTS, default="greedy", help="(%(default)s)")
    p.add_argument("--games", type=int, default=2000,
                   help="games per source and mode (%(default)s)")
    p.add_argument("--mode", choices=(*MODES, "both"), default="both", help="(%(default)s)")
    p.add_argument("--first-seed", type=int, default=1,
                   help="board seeds from here up (default %(default)s: the evaluation boards)")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    p.add_argument("--json", default=None, metavar="PATH", help="write the results here")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.games < 1:
        print("error: --games must be at least 1", file=sys.stderr)
        return 2
    if args.threads is not None:
        if args.threads < 1:
            print("error: --threads must be at least 1", file=sys.stderr)
            return 2
        torch.set_num_threads(args.threads)
    try:
        results = evaluate_sources(args.sources, args.opponent, args.games, args.mode,
                                   args.first_seed, log=lambda s: print(s, flush=True))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.json:
        Path(args.json).write_text(json.dumps(results))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
