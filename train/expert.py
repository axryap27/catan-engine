"""Expert iteration: search guided by the net plays greedy bots, the net learns search's moves.

    .venv/bin/python train/expert.py --run runs/expert --init-from runs/clones/ppo512_s1_u600 \\
        --iterations 3 --games 3000 --simulations 128 --gen-threads 10 --learn-device mps

Each iteration generates --games games in C++ (search with the current net in one seat, greedy
bots in the others, on training boards 40,000,000+), then trains the net on the newest --buffer
iterations' data: the policy toward search's root visit distributions, the value head toward
the outcome. Rerunning the same command resumes after the last finished iteration (raise
--iterations to go further). See train/catan_rl/expert.py for the details and the run
directory's layout; evaluate the iterations' checkpoints with train/evaluate.py and their
weights.bin with catan_match.
"""

import argparse
import dataclasses
import sys

import torch

from catan_rl import expert


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run directory (resumed if it exists)")
    p.add_argument("--learn-device", default="cpu", help="torch device for training (%(default)s)")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    for f in dataclasses.fields(expert.Config):
        flag = "--" + f.name.replace("_", "-")
        p.add_argument(flag, type=type(f.default), default=f.default,
                       help=f"(default {f.default!r})")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    config = expert.Config(**{f.name: getattr(args, f.name)
                              for f in dataclasses.fields(expert.Config)})
    try:
        expert.run(args.run, config, device=args.learn_device,
                   log=lambda s: print(s, flush=True))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
