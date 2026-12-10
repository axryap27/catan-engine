"""Stage 6: self-play, a league of opponents.

Against three greedy bots an untrained net loses essentially every game. With reward "win"
every game then scores 0, every move's advantage is 0, and there is nothing to learn. Reward
"vp" gives a signal (PPO climbs to about 4.3 VP in 150 updates), but it teaches the agent to
score points, not to win, and it still wins only 0-3% of its games. An agent learns most from
opponents it beats about half the time, and it keeps learning only if they get better as it
does. Its own past versions are exactly such opponents: that is self-play.

opponent "league" plays each update's games against a mix, drawn afresh for every batch:

    learner seats   config.learner_seats seats of each game, played by the current net. Every
                    one is recorded and learned from, as a trajectory of its own rewarded by its
                    own seat's result (rollout.Episodes): 4 learner seats are 4 times the data
                    per game. The first is seat i % 4 of game i, so every seat is played; the
                    others are drawn at random from the rest.
    the other seats each drawn at random, in proportion to config.league_greedy, league_past
                    and league_random: the greedy bot, a past version of the net (a snapshot
                    from the pool), or the random bot.

Why not just the current net in every seat? A policy that only ever meets itself can learn to
exploit its own current habits, forget how to beat what it beat before, and go round in
circles; its older versions keep those old opponents in the mix. And the greedy bot stays in
it because beating the greedy bot is the goal (it is what the headline evaluation measures),
and because it is a fixed opponent that does not drift with the agent.

The pool: every config.snapshot_every updates the current weights are saved as
run_dir/pool/update_NNNNNN.pt (NNNNNN: the updates done), and that file never changes again. A
batch's past seats are played by at most config.max_past distinct snapshots, drawn from the
newest config.pool_window: every distinct network in a batch costs one forward pass per game
step (OVERVIEW.MD: keep it to about 4). Each past seat plays one of the batch's snapshots, at
random. Until the first snapshot the past seats play a frozen copy of the current net: plain
self-play, but only the learner seats are recorded.

Resuming exactly (OVERVIEW.MD, "Lessons from Settlers-RL's crash"): the checkpoint lists the
pool's snapshots (the manifest), and everything random here is drawn from generators seeded by
plain arithmetic from (seed, update), as the evaluation's are: the lineups by lineup_seed, each
past network's sampling by past_agent_seed. So a resumed run needs nothing saved but the list,
and plays exactly the games an uninterrupted run would have.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from catan_rl.engine import ce
from catan_rl.rollout import GREEDY, RANDOM

MAX_PAST = 16  # max_past is at most this, so each (update, network) gets its own seed
# Seeds start here: far from the training generators' (seed and seed + 1), the evaluation's
# (trainer._EVAL_*) and PPO's shuffles (ppo._SHUFFLE_OFFSET), for every seed and update.
_LINEUP_OFFSET = 4_000_000_007
_PAST_AGENT_OFFSET = 5_000_000_009


def lineup_seed(seed: int, update: int) -> int:
    """The seed of the generator that draws the lineups of update `update` (the updates
    completed before it)."""
    return seed * 1_000_003 + update + _LINEUP_OFFSET


def past_agent_seed(seed: int, update: int, k: int) -> int:
    """The seed of the generator past network k (0-based, < MAX_PAST) samples with in update
    `update`."""
    return (seed * 1_000_003 + update) * MAX_PAST + k + _PAST_AGENT_OFFSET


@dataclass(frozen=True)
class Lineups:
    """Who plays each seat of one batch's games."""

    lineup: np.ndarray                 # (games, 4) int64 controller ids (rollout.play_lineup): 0
                                       # the learner, k >= 1 the past network snapshots[k - 1],
                                       # GREEDY or RANDOM
    snapshots: tuple[int | None, ...]  # the past networks' snapshots (their updates), oldest
                                       # first, each playing at least one seat; None: the frozen
                                       # copy of the current net (the pool is empty)


def draw_lineups(config, update: int, pool: Sequence[int]) -> Lineups:
    """The lineups of update `update` (the updates completed before it) of a run with `config`
    (a trainer.Config) whose pool holds the snapshots `pool` (their updates, oldest first),
    drawn from a generator seeded with lineup_seed(config.seed, update): the same arguments
    always give the same lineups.

    config.games_per_update games. Game i's learner seats: seat i % 4, then
    config.learner_seats - 1 more drawn at random from the other three. Each other seat is the
    greedy bot, a past network or the random bot with probabilities proportional to
    config.league_greedy, league_past and league_random. The batch's past networks: min(max_past,
    window) distinct snapshots drawn uniformly from the newest config.pool_window of `pool`
    (window: how many there are), or the frozen current net if the pool is empty; each past seat
    plays one of them, uniformly. A drawn snapshot that no seat plays is left out."""
    rng = np.random.default_rng(lineup_seed(config.seed, update))
    games = config.games_per_update
    slots = np.arange(games)

    # Learner seats: seat i % 4 (every seat played equally often), then the others in a random
    # order, of which the first learner_seats - 1 are taken.
    others = (slots[:, None] + 1 + np.argsort(rng.random((games, ce.NUM_PLAYERS - 1)), axis=1)
              ) % ce.NUM_PLAYERS
    learner_seats = np.concatenate([slots[:, None] % ce.NUM_PLAYERS,
                                    others[:, :config.learner_seats - 1]], axis=1)
    learner = np.zeros((games, ce.NUM_PLAYERS), dtype=bool)
    learner[slots[:, None], learner_seats] = True

    # Each seat's kind (drawn for every seat, so the draws don't depend on which seats learn).
    weights = np.array([config.league_greedy, config.league_past, config.league_random],
                       dtype=np.float64)
    kind = rng.choice(3, size=(games, ce.NUM_PLAYERS), p=weights / weights.sum())
    window = list(pool)[-config.pool_window:]
    if window:
        chosen = sorted(rng.choice(np.asarray(window, dtype=np.int64),
                                   size=min(config.max_past, len(window)),
                                   replace=False).tolist())
    else:
        chosen = [None]  # no snapshots yet: the frozen current net
    which = rng.integers(len(chosen), size=(games, ce.NUM_PLAYERS))  # each past seat's network

    lineup = np.where(kind == 0, GREEDY, np.where(kind == 1, 1 + which, RANDOM)).astype(np.int64)
    lineup[learner] = 0
    # Renumber the past networks that play: one that plays no seat would cost nothing in the
    # game loop, but loading it would.
    used = np.unique(lineup[lineup >= 1])
    renumber = np.zeros(len(chosen) + 1, dtype=np.int64)
    renumber[used] = np.arange(1, len(used) + 1)
    lineup = np.where(lineup >= 1, renumber[np.maximum(lineup, 0)], lineup)
    return Lineups(lineup=lineup, snapshots=tuple(chosen[k - 1] for k in used.tolist()))


def snapshot_path(pool_dir: str | Path, update: int) -> Path:
    """Where the snapshot of the weights after `update` updates lives."""
    return Path(pool_dir) / f"update_{update:06d}.pt"


def save_snapshot(pool_dir: str | Path, update: int, net: torch.nn.Module) -> None:
    """Writes net's weights (its state_dict, on the CPU) as snapshot `update`, atomically (to a
    temporary file, then renamed): a crash leaves either no snapshot or the whole one."""
    path = snapshot_path(pool_dir, update)
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(weights, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_snapshot(pool_dir: str | Path, update: int) -> dict[str, torch.Tensor]:
    """Snapshot `update`'s weights (a state_dict, on the CPU). FileNotFoundError if missing."""
    # weights_only=True: the file holds only tensors, and loading it cannot run code.
    return torch.load(snapshot_path(pool_dir, update), map_location="cpu", weights_only=True)


def snapshot_updates(pool_dir: str | Path) -> list[int]:
    """The updates of every snapshot file in pool_dir, in increasing order ([] if there is no
    such directory)."""
    pool_dir = Path(pool_dir)
    if not pool_dir.is_dir():
        return []
    found = []
    for path in pool_dir.glob("update_*.pt"):
        digits = path.stem[len("update_"):]
        if digits.isdigit():
            found.append(int(digits))
    return sorted(found)
