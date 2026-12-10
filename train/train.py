"""Train the policy against bots, or against a league of bots and its own past versions.

    .venv/bin/python train/train.py reinforce --run runs/reinforce               # stage 2
    .venv/bin/python train/train.py actor-critic --run runs/ac                   # stage 3
    .venv/bin/python train/train.py actor-critic --run runs/ac --updates 400     # resume, go on
    .venv/bin/python train/train.py gae --run runs/gae                           # stage 4
    .venv/bin/python train/train.py ppo --run runs/ppo                           # stage 5
    .venv/bin/python train/train.py ppo --run runs/league --opponent league      # stage 6

--opponent league (any algorithm; catan_rl/league.py) trains by self-play: the net plays
--learner-seats seats of each game, every other seat is the greedy bot, a past snapshot of the
net or the random bot (--league-greedy, --league-past, --league-random), and every
--snapshot-every updates the weights join the pool (run_dir/pool/). It is evaluated against the
greedy bot, and also against random bots and its own snapshot from --eval-past-offset updates
earlier.

--rollout cpp plays the games in C++ (catan_rl/cpp_rollout.py: the engine, the network, either
arch, and the bots on --rollout-threads threads, several times faster), instead of the Python
loop.

Rerunning with the same --run resumes from its checkpoint, with the run's own settings: flags
you leave out keep them, and a flag that changes one (other than --updates) is an error. Every
Config field has a flag (--games-per-update, --lr, --reward win|vp, --entropy-coef, ...; a
true/false setting takes true or false, 1 or 0, yes or no); see
`train/train.py ALGORITHM --help` and catan_rl/trainer.py. --device, --learn-device, --threads
(torch's CPU threads) and --rollout-threads (the C++ rollout's) are not settings of the run: they
are not saved, and may differ on every resume.

--device is where the games are played and --learn-device where the net learns from them (by
default --device). Playing runs the net on a few rows at a time, which the CPU does fastest
(keep --device cpu); learning runs it on thousands of moves at once, which a GPU does several
times faster. On an Apple silicon Mac:

    .venv/bin/python train/train.py ppo --run runs/ppo --threads 1 --learn-device mps

Learning on the CPU is bit-for-bit reproducible, and so is resuming. mps rounds differently from
the CPU, so a run learning there drifts away from the CPU's run like another seed of it, and
learns as well; resuming on another --learn-device than the run stopped on does the same
(catan_rl/trainer.py's Trainer). --rollout-threads changes only the speed: the C++ rollout plays
the same games on any number of threads.
"""

import argparse
import dataclasses
import sys

import torch

from catan_rl import actor_critic, gae, ppo, reinforce, trainer

ALGORITHMS: dict[str, type[trainer.Trainer]] = {
    "reinforce": reinforce.Trainer,
    "actor-critic": actor_critic.Trainer,
    "gae": gae.Trainer,
    "ppo": ppo.Trainer,
}
CHOICES = {"reward": trainer.REWARDS, "baseline": reinforce.BASELINES,
           "opponent": trainer.OPPONENTS, "arch": trainer.ARCHS, "rollout": trainer.ROLLOUTS}
HELP = {
    "updates": "total updates to train for (raise it and rerun to go on)",
    "games_per_update": "games played (and learned from) per update",
    "lr": "Adam learning rate",
    "reward": "what each game is worth: 1 for a win, or final VP / 10 capped at 1",
    "entropy_coef": "weight of the entropy bonus subtracted from the loss",
    "max_grad_norm": "clip the gradient's total norm to this before each step",
    "minibatch": "moves per forward/backward chunk (memory, not learning)",
    "hidden": "network width",
    "layers": "network depth",
    "arch": "network architecture: a plain MLP, or attention over the board's 19 tiles "
            "followed by an MLP (hidden and layers size that MLP)",
    "opponent": "who the agent trains and is evaluated against: three random or greedy bots, "
                "or a league (self-play; evaluated against greedy bots)",
    "rollout": "where the games are played: the Python loop, or C++ (the same games with "
               "other random draws, on --rollout-threads threads)",
    "eval_every": "updates between evaluations",
    "eval_games": "games per evaluation",
    "eval_deterministic": "also evaluate playing the top move on the same boards (logs "
                          "eval_det_win_rate and its interval); training is unaffected",
    "seed": "network init and every random generator",
    "train_first_seed": "training games use board seeds from here up",
    "learner_seats": "league: seats per game played by the current net, every one learned from",
    "league_greedy": "league: weight of the greedy bot in each other seat",
    "league_past": "league: weight of a past snapshot of the net in each other seat",
    "league_random": "league: weight of the random bot in each other seat",
    "snapshot_every": "league: updates between snapshots of the net joining the pool",
    "pool_window": "league: past seats play snapshots from the newest this many",
    "max_past": "league: at most this many distinct snapshots play in one batch",
    "eval_past_offset": "league: also evaluate against the snapshot this many updates old",
    "init_from": "start a fresh run (update 0) from these weights: an imitate.py fit file, a "
                 "trainer checkpoint.pt, or a run directory (weights only: no optimizer, "
                 "generators or pool); its arch, hidden and layers must match; a REINFORCE "
                 "checkpoint cannot start a critic run; ignored on resume",
    "baseline": "subtract the batch's mean reward from every move's reward, or nothing",
    "gamma": "discount per agent move (1: every move's return is its game's reward)",
    "value_coef": "weight of the critic's loss",
    "gae_lambda": "GAE's lambda: 1 scores a move by the rest of its game, 0 by its TD error",
    "clip": "PPO's clip: a move stops pulling once its probability ratio leaves "
            "[1 - clip, 1 + clip] in the direction its advantage favours",
    "epochs": "passes over each batch of games",
    "sgd_minibatches": "minibatches (optimizer steps) per pass; --minibatch still caps the "
                       "moves per forward/backward chunk",
    "normalize_advantages": "rescale each minibatch's advantages to mean 0 and std 1",
    "target_kl": "stop a batch's passes once one's approximate KL exceeds this (0: never)",
    "recompute_advantages": "recompute the critic's values, the advantages and the targets "
                            "every pass (false: once per batch)",
}


def parse_bool(text: str) -> bool:
    """A true/false flag's value: true, 1 or yes; false, 0 or no (any case). bool() would not
    do: bool("false") is True."""
    value = text.strip().lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false (or 1/0, yes/no), got {text!r}")


def device_problem(device: str | None) -> str | None:
    """Why torch can't put a tensor on `device` (an unknown name, or a device this machine
    lacks), in one line; None if it can, or if device is None."""
    if device is None:
        return None
    try:
        torch.empty(0, device=device)
    except (RuntimeError, AssertionError) as e:  # AssertionError: torch built without CUDA
        return str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    algorithms = parser.add_subparsers(dest="algorithm", required=True, metavar="ALGORITHM",
                                       help=", ".join(ALGORITHMS))
    for name, trainer_type in ALGORITHMS.items():
        about = sys.modules[trainer_type.__module__].__doc__  # "Stage N: ...", then the details
        sub = algorithms.add_parser(name, help=about.splitlines()[0], description=about,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
        sub.add_argument("--run", required=True, help="run directory (checkpoint.pt, "
                         "metrics.jsonl); if it holds a checkpoint, training resumes from it")
        sub.add_argument("--device", default="cpu", help="torch device that plays the games "
                         "(default %(default)s)")
        sub.add_argument("--learn-device", default=None, help="torch device that learns from "
                         "them (default: --device), e.g. mps or cuda")
        sub.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: "
                         "torch's own); like --device and --learn-device, not a setting of the "
                         "run")
        sub.add_argument("--rollout-threads", type=int,
                         default=trainer.DEFAULT_ROLLOUT_THREADS,
                         help="threads the C++ rollout (--rollout cpp) plays on (default "
                              "%(default)s); the games are the same on any number, so like "
                              "--threads not a setting of the run")
        # One flag per Config field, typed from the dataclass (a bool through parse_bool).
        # SUPPRESS leaves a flag that wasn't given out of the parsed args, so main() can tell
        # "not given" from "given the default".
        for field in dataclasses.fields(trainer_type.config_type):
            sub.add_argument(
                "--" + field.name.replace("_", "-"), dest=field.name,
                type=parse_bool if field.type is bool else field.type,
                default=argparse.SUPPRESS, choices=CHOICES.get(field.name),
                help=f"{HELP[field.name]} (default {field.default})")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    trainer_type = ALGORITHMS[args.algorithm]
    if args.threads is not None:
        if args.threads < 1:
            print(f"error: --threads must be at least 1, got {args.threads}", file=sys.stderr)
            return 2
        torch.set_num_threads(args.threads)
    for name in ("device", "learn_device"):
        problem = device_problem(getattr(args, name))
        if problem is not None:
            print(f"error: --{name.replace('_', '-')} {getattr(args, name)}: {problem}",
                  file=sys.stderr)
            return 2
    if args.rollout_threads < 1:
        print(f"error: --rollout-threads must be at least 1, got {args.rollout_threads}",
              file=sys.stderr)
        return 2
    fields = dataclasses.fields(trainer_type.config_type)
    given = {f.name: getattr(args, f.name) for f in fields if hasattr(args, f.name)}
    try:
        # Resuming starts from the run's own settings, so only the flags given here can differ
        # (and the Trainer rejects any difference but --updates). A new run starts from defaults.
        saved = trainer_type.saved_config(args.run)
        config = dataclasses.replace(saved or trainer_type.config_type(), **given)
        run = trainer_type(config, args.run, args.device, args.learn_device,
                           rollout_threads=args.rollout_threads)
    except ValueError as e:  # a bad setting, or a run directory these settings don't fit
        print(f"error: {e}", file=sys.stderr)
        return 2
    run.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
