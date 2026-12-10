"""Clone the greedy bot (behavior cloning, catan_rl/imitation.py), to warm-start RL.

    .venv/bin/python train/imitate.py collect --games 2000 --out data.npz
    .venv/bin/python train/imitate.py fit --data data.npz --out clone.pt --arch mlp
    .venv/bin/python train/imitate.py eval --weights clone.pt            # vs greedy and random
    .venv/bin/python train/train.py ppo --run runs/ft --opponent greedy --reward win \\
        --init-from clone.pt

collect plays games with four greedy bots and records every decision; fit trains a network
(arch, hidden and layers as train.py's flags) to predict the greedy move and the game's return,
holding out whole boards, and saves the best epoch's weights; eval plays the cloned policy (both
sampling and deterministic) against three greedy and three random bots.
"""

import argparse
import sys

import torch

from catan_rl import actor_critic, imitation, trainer
from catan_rl.evaluate import wilson
from catan_rl.policy import Agent
from catan_rl.rollout import play


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--threads", type=int, default=None, help="torch CPU threads")

    c = sub.add_parser("collect", help="record greedy-vs-greedy games")
    c.add_argument("--games", type=int, default=2000, help="games to record (%(default)s)")
    c.add_argument("--first-seed", type=int, default=imitation.DATA_FIRST_SEED,
                   help="boards use seeds from here up (default %(default)s: clear of "
                        "evaluation and training boards)")
    c.add_argument("--slots", type=int, default=64, help="games played at once (%(default)s)")
    c.add_argument("--agent", default=None, metavar="WEIGHTS",
                   help="DAgger: this clone plays all four seats (sampling) and greedy only "
                        "labels the positions it reaches; use a first seed not used before")
    c.add_argument("--seed", type=int, default=0, help="the agent's sampling generator")
    c.add_argument("--out", required=True, help="dataset file (.npz)")
    common(c)

    f = sub.add_parser("fit", help="train a network on a dataset")
    f.add_argument("--data", required=True, nargs="+",
                   help="dataset file(s) from collect (several are merged)")
    f.add_argument("--out", required=True, help="weights file to write")
    f.add_argument("--arch", default="mlp", choices=trainer.ARCHS, help="(%(default)s)")
    f.add_argument("--hidden", type=int, default=256, help="network width (%(default)s)")
    f.add_argument("--layers", type=int, default=2, help="network depth (%(default)s)")
    f.add_argument("--epochs", type=int, default=20, help="most epochs (%(default)s)")
    f.add_argument("--batch", type=int, default=512, help="rows per step (%(default)s)")
    f.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate (%(default)s)")
    f.add_argument("--value-coef", type=float, default=0.5, help="critic loss weight (%(default)s)")
    f.add_argument("--gamma", type=float, default=0.99, help="return discount (%(default)s)")
    f.add_argument("--holdout", type=float, default=0.1,
                   help="share of boards held out (%(default)s)")
    f.add_argument("--patience", type=int, default=2,
                   help="stop after this many epochs without a better held-out loss (%(default)s)")
    f.add_argument("--steps-per-epoch", type=int, default=0,
                   help="cap an epoch's steps (0: one pass over the training rows)")
    f.add_argument("--seed", type=int, default=0, help="init, split and shuffling (%(default)s)")
    common(f)

    e = sub.add_parser("eval", help="play a cloned policy against greedy and random bots")
    e.add_argument("--weights", required=True)
    e.add_argument("--games", type=int, default=400, help="games per opponent (%(default)s)")
    e.add_argument("--seed", type=int, default=0, help="sampling generator (%(default)s)")
    common(e)
    return parser


def evaluate(weights: str, games: int, seed: int) -> list[dict]:
    """The cloned policy against 3 greedy and 3 random bots, sampling and deterministic."""
    header = imitation.read_weights(weights)["header"]
    net = actor_critic.make_net(header["arch"], header["hidden"], header["layers"])
    imitation.load_weights(net, weights, header["arch"], header["hidden"], header["layers"])
    results = []
    for opponent in ("greedy", "random"):
        for deterministic in (False, True):
            agent = Agent(net, generator=torch.Generator().manual_seed(seed),
                          deterministic=deterministic)
            ep = play(agent, opponent, games, generator=torch.Generator().manual_seed(seed + 1))
            low, high = wilson(int(ep.won.sum()), games)
            results.append({"opponent": opponent, "deterministic": deterministic,
                            "win_rate": float(ep.won.mean()), "ci": (low, high),
                            "mean_vp": float(ep.vp.mean()), "capped": int(ep.capped.sum())})
    return results


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.threads is not None:
        if args.threads < 1:
            print(f"error: --threads must be at least 1, got {args.threads}", file=sys.stderr)
            return 2
        torch.set_num_threads(args.threads)
    try:
        if args.command == "collect":
            agent = None
            if args.agent:
                header = imitation.read_weights(args.agent)["header"]
                net = actor_critic.make_net(header["arch"], header["hidden"], header["layers"])
                imitation.load_weights(net, args.agent, header["arch"], header["hidden"],
                                       header["layers"])
                agent = Agent(net, generator=torch.Generator().manual_seed(args.seed))
            data = imitation.collect(args.games, args.first_seed, args.slots, agent=agent,
                                     progress=lambda s: print(s, flush=True))
            imitation.save_dataset(args.out, data)
            print(f"wrote {args.out}: {len(data['types']):,d} decisions in {args.games} games")
        elif args.command == "fit":
            data = imitation.load_dataset(*args.data)
            result = imitation.fit(
                data, args.arch, args.hidden, args.layers, args.epochs, args.batch, args.lr,
                args.value_coef, args.gamma, args.holdout, args.patience, args.steps_per_epoch,
                args.seed, log=lambda s: print(s, flush=True))
            imitation.save_weights(args.out, result.net, result.header)
            print(f"wrote {args.out} (epoch {result.best_epoch})")
        else:
            for r in evaluate(args.weights, args.games, args.seed):
                mode = "deterministic" if r["deterministic"] else "sampling"
                print(f"vs {r['opponent']:6s} {mode:13s} won {100 * r['win_rate']:.1f}% "
                      f"[{100 * r['ci'][0]:.1f}%, {100 * r['ci'][1]:.1f}%]  "
                      f"mean VP {r['mean_vp']:.2f}  {r['capped']} capped", flush=True)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
