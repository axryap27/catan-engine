"""The training loop every algorithm shares: play games, learn from them, evaluate, checkpoint.

An algorithm is a Trainer subclass: a Config subclass with its own settings, make_net() (the
untrained network) and learn() (the gradient of its loss on a batch of freshly played games).
The base class does everything else, the same way for every algorithm:

    step()      play config.games_per_update recorded games against config.opponent (bots,
                or with "league" a mix of bots and past versions of the net: league.py), then
                optimize() on them; with config.rollout "cpp" the games are played in C++
                (cpp_rollout.py), many at once on rollout_threads threads
    optimize()  turn those games into weight updates: by default learn(), clip the gradient,
                take one Adam step; an algorithm that takes several steps per batch (PPO)
                overrides it
    run()       step until config.updates, evaluating every config.eval_every updates and saving
                a checkpoint after each evaluation; a run directory resumes exactly where it
                stopped

Two devices, neither a setting of the run (a run may resume on another machine): `device`, where
the games are played (the agents, evaluation and the league's past networks), and
`learn_device`, where optimize() runs (by default the same). Playing feeds the net a few rows
per call, which the CPU does fastest; learning runs it forward and backward over thousands of
moves at once, which a GPU (Apple's mps) does several times faster. With two devices the trainer
keeps two copies of the net: self.net, which learns (with the optimizer, on learn_device), and
self.acting_net, which plays (on device), refreshed from self.net after every optimize(). With
one device they are the same net. A learn_device other than the CPU rounds differently, so its
run is not the CPU's bit for bit (see Trainer).
"""

import abc
import copy
import dataclasses
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, ClassVar, Iterator

import numpy as np
import torch

from catan_rl import actions, cpp_rollout, export, league
from catan_rl.engine import ce
from catan_rl.evaluate import MatchResult, play_match
from catan_rl.policy import Agent, PolicyNet
from catan_rl.rollout import GREEDY, RANDOM, Episodes, opponent_lineup, play, play_lineup

REWARDS = ("win", "vp")
OPPONENTS = ("random", "greedy", "league")  # "league": self-play (league.py)
ARCHS = ("mlp", "tiles")  # policy.PolicyNet, or tiles.TileNet (attention over the board's tiles)
# Where the games are played: the Python loop (rollout.py), or C++ (cpp_rollout.py: either arch).
ROLLOUTS = ("python", "cpp")
# Threads the C++ rollout plays on, unless the Trainer is given another number. Not a setting of
# the run: the games come out the same on any number of threads.
DEFAULT_ROLLOUT_THREADS = 6

# Evaluation seeds: far from the training generators' (seed and seed + 1) and from each other.
_EVAL_AGENT_OFFSET = 1_000_000_007
_EVAL_BOT_OFFSET = 2_000_000_011
_EVAL_PAST_OFFSET = 6_000_000_013  # the past snapshot's sampling, in a league's evaluation
_CPP_ROLLOUT_OFFSET = 7_000_000_019  # the C++ rollout's sampling seed of each update


def cpp_rollout_seed(seed: int, update: int) -> int:
    """The seed every sampled move of update `update` (the updates completed before it) is drawn
    from, with config.rollout "cpp": plain arithmetic on (seed, update), so a resumed run needs
    nothing saved to play the same games."""
    return seed * 1_000_003 + update + _CPP_ROLLOUT_OFFSET


@dataclass(frozen=True)
class Config:
    """The settings every algorithm has; each algorithm's Config adds its own after these."""

    updates: int = 200             # total updates to train for (raise it and resume to go on)
    games_per_update: int = 64
    lr: float = 1e-3               # Adam (3e-3 learns faster at first, then collapses)
    reward: str = "win"            # REWARDS
    entropy_coef: float = 0.0      # subtract entropy_coef * mean entropy from the loss
    max_grad_norm: float = 1.0     # clip the gradient's total norm before each step
    minibatch: int = 4096          # moves per forward/backward chunk (memory, not learning)
    hidden: int = 256              # network size
    layers: int = 2
    arch: str = "mlp"              # ARCHS: the network's architecture (see make_net)
    rollout: str = "python"        # ROLLOUTS: play the games in Python (rollout.py) or in C++
                                   # (cpp_rollout.py; same games, other draws)
    opponent: str = "random"       # OPPONENTS: who it trains and is scored against
    eval_every: int = 10           # updates between evaluations
    eval_games: int = 200          # games per evaluation
    eval_deterministic: bool = False  # also evaluate playing the top move (eval_det_* metrics)
    seed: int = 0                  # network init and every random generator
    train_first_seed: int = 1_000_000  # training games use board seeds from here up; evaluation
                                       # uses play_match's seeds 1.., so the two never overlap
    # The league (opponent "league", league.py); every algorithm has these, other opponents
    # ignore them. In PPO pilots (64 games per update, reward win, 300 updates) these defaults
    # took the win rate against random bots from 25% to 80-91% and against greedy bots to
    # 0-3.5% (training against greedy bots with reward vp: 79% and 0-1.5%). Weights 0.25 / 0.75
    # (more games with no greedy bot) and 2 learner seats were within noise of these against
    # greedy bots (one seed each; 0.25 / 0.75 slightly ahead late), at 15-25% more time per
    # update.
    learner_seats: int = 1        # seats per game the current net plays, every one learned from
    league_greedy: float = 0.5     # each other seat is the greedy bot, a past net or the random
    league_past: float = 0.5       # bot, with probabilities proportional to these weights
    league_random: float = 0.0
    snapshot_every: int = 10       # updates between snapshots of the net joining the pool
    pool_window: int = 10          # past seats play snapshots from the newest this many
    max_past: int = 3              # distinct snapshots per batch (each: a forward pass per step)
    eval_past_offset: int = 50     # also evaluate against the snapshot this many updates old
    # A fresh run starts from these weights (a file from train/imitate.py fit: behavior cloning
    # of the greedy bot, imitation.py) instead of the random init; "" starts from scratch. The
    # file's arch, hidden and layers must match this config's. A resumed run ignores the file's
    # contents (its checkpoint has the weights) and only checks the setting is unchanged.
    init_from: str = ""

    def check(self) -> None:
        """ValueError for settings no run could use. A subclass with fields of its own extends
        this (calling super().check() first)."""
        for name in ("updates", "games_per_update", "minibatch", "hidden", "layers",
                     "eval_every", "eval_games"):
            check_int(self, name, low=1)
        # Seeds stay far below the integer limits of the generators (int64) and of the
        # engine's board seeds (uint64), which the evaluation offsets and next_seed add to.
        check_int(self, "seed", low=0, high=2**32 - 1)
        check_int(self, "train_first_seed", low=0, high=2**62)
        check_number(self, "lr", low=0, low_ok=False)
        check_number(self, "max_grad_norm", low=0, low_ok=False)
        check_number(self, "entropy_coef", low=0)
        check_bool(self, "eval_deterministic")
        check_choice(self, "reward", REWARDS)
        check_choice(self, "arch", ARCHS)
        check_choice(self, "rollout", ROLLOUTS)
        check_choice(self, "opponent", OPPONENTS)
        check_int(self, "learner_seats", low=1, high=ce.NUM_PLAYERS)
        weights = ("league_greedy", "league_past", "league_random")
        for name in weights:
            check_number(self, name, low=0)
        if sum(getattr(self, name) for name in weights) <= 0:
            raise ValueError(f"{', '.join(weights)} must not all be 0")
        for name in ("snapshot_every", "pool_window", "eval_past_offset"):
            check_int(self, name, low=1)
        check_int(self, "max_past", low=1, high=league.MAX_PAST)
        if not isinstance(self.init_from, str):
            raise ValueError(f"init_from must be a path (a string), got {self.init_from!r}")


def check_int(config: Config, name: str, low: int | None = None,
              high: int | None = None) -> None:
    """ValueError unless config.<name> is an int (not a bool) in [low, high] (either bound may
    be None: no bound)."""
    value = getattr(config, name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if low is not None and value < low:
        raise ValueError(f"{name} must be at least {low}, got {value!r}")
    if high is not None and value > high:
        raise ValueError(f"{name} must be at most {high}, got {value!r}")


def check_number(config: Config, name: str, low: float, high: float = math.inf,
                 low_ok: bool = True) -> None:
    """ValueError unless config.<name> is a finite int or float in [low, high] (or (low, high]
    with low_ok=False)."""
    value = getattr(config, name)
    ok = (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
          and (value >= low if low_ok else value > low) and value <= high)
    if not ok:
        bounds = f"{'>=' if low_ok else '>'} {low}" + (f" and <= {high}" if high < math.inf else "")
        raise ValueError(f"{name} must be a finite number {bounds}, got {value!r}")


def check_choice(config: Config, name: str, choices: tuple[str, ...]) -> None:
    """ValueError unless config.<name> is one of `choices`."""
    if getattr(config, name) not in choices:
        raise ValueError(f"unknown {name} {getattr(config, name)!r}: use one of {choices}")


def check_bool(config: Config, name: str) -> None:
    """ValueError unless config.<name> is True or False (not 0, 1 or a string)."""
    value = getattr(config, name)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be True or False, got {value!r}")


def game_rewards(episodes: Episodes, reward: str) -> np.ndarray:
    """(T,) float32 reward of each trajectory (Episodes; with one learner seat per game, each
    game's): 1 if its seat won, else 0 (reward="win"); or its seat's final VP / 10, capped at 1
    (reward="vp"). ValueError for an unknown reward."""
    if reward == "win":
        return episodes.trajectory_won.astype(np.float32)
    if reward == "vp":
        # Victory points are a denser signal than win/lose: a game lost 9 to 10 still scores
        # 0.9. Dividing by 10 and capping at 1 puts it on the same 0..1 scale as "win".
        return np.minimum(episodes.trajectory_vp / 10, 1.0).astype(np.float32)
    raise ValueError(f"unknown reward {reward!r}: use one of {REWARDS}")


def on_cpu(state):
    """`state` (a state_dict: dicts, lists and tuples of tensors and plain values, nested) with
    every tensor on the CPU. A tensor already there is kept, not copied; so are a dict's type
    and a module state_dict's _metadata."""
    if isinstance(state, torch.Tensor):
        return state.cpu()
    if isinstance(state, dict):
        out = type(state)((k, on_cpu(v)) for k, v in state.items())
        if hasattr(state, "_metadata"):  # Module.state_dict's versions, for load_state_dict
            out._metadata = state._metadata
        return out
    if isinstance(state, (list, tuple)):
        return type(state)(on_cpu(v) for v in state)
    return state


@dataclass(frozen=True)
class Minibatch:
    """Moves `rows` of an Episodes, as tensors on one device."""

    rows: slice
    obs: torch.Tensor     # (B, OBS_SIZE) uint8
    mask: torch.Tensor    # (B, MASK_SIZE) uint8
    types: torch.Tensor   # (B,) int64
    args: torch.Tensor    # (B,) int64
    phases: torch.Tensor  # (B,) int64, read from obs

    def __len__(self) -> int:
        return len(self.types)

    def log_prob_entropy(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """actions.log_prob_entropy of these moves under `logits` (B, MASK_SIZE)."""
        return actions.log_prob_entropy(logits, self.mask, self.phases, self.types, self.args)


def minibatches(episodes: Episodes, size: int, device: torch.device) -> Iterator[Minibatch]:
    """The episodes' moves in order, at most `size` at a time (made one minibatch at a time, as
    they are iterated). ValueError if size < 1, raised by this call."""
    if size < 1:
        raise ValueError(f"minibatch must be at least 1, got {size}")
    return _minibatches(episodes, size, device)


def _minibatches(episodes: Episodes, size: int, device: torch.device) -> Iterator[Minibatch]:
    for start in range(0, episodes.moves, size):
        rows = slice(start, start + size)
        obs = torch.as_tensor(episodes.obs[rows], device=device)
        yield Minibatch(rows=rows, obs=obs,
                        mask=torch.as_tensor(episodes.mask[rows], device=device),
                        types=torch.as_tensor(episodes.types[rows], device=device),
                        args=torch.as_tensor(episodes.args[rows], device=device),
                        phases=actions.phase_of(obs))


class Trainer(abc.ABC):
    """Trains one algorithm, saving everything needed to resume exactly.

    run_dir holds checkpoint.pt (the algorithm's name, its config, the net and optimizer state,
    completed updates, the next training seed, the state of every random generator, and the
    league's pool manifest: the updates of its snapshots), metrics.jsonl (one JSON object per
    line: update 0 is the evaluation before training, then one line per update; see step() and
    run(); a statistic that is undefined for a batch, NaN in memory, is null there) and, with
    opponent "league", pool/ (the snapshots, league.py). `config` must be exactly the
    algorithm's config_type (TypeError otherwise). If checkpoint.pt exists, the Trainer resumes
    from it: a checkpoint of another algorithm, or a `config` that differs in anything but
    `updates`, raises ValueError, and so does a snapshot in its manifest that is missing. Lines
    of metrics.jsonl and snapshots past the checkpoint's update (from a run that died after its
    last save) are dropped. Stopping after k updates and resuming gives the same weights as
    never stopping.

    `device` plays the games and `learn_device` (None: `device`) learns (module docstring). The
    checkpoint holds CPU tensors only, so a run may resume with any devices. Exactness: on the
    CPU, as above, bit for bit. On mps the kernels round differently from the CPU's (an update's
    weights differ by about 1e-6; Adam turns a gradient that nearly cancels into a step of +-lr
    on the sign of that noise, so a few weights differ by up to lr), and the differences grow
    from update to update: a run that learns on mps, or resumes on another learn_device than it
    stopped on, drifts away from the CPU's run like another seed of it, and learns as well. The
    mps kernels themselves were deterministic where measured (M3 Pro, torch 2.15: reruns and
    resumes on mps repeated the run bit for bit), but nothing guarantees that.

    rollout_threads is how many threads the C++ rollout (config.rollout "cpp") plays on; like
    `device`, it changes the speed, not the results, and is not saved (ValueError unless it is
    an int >= 1). The C++ rollout always plays the acting net's weights (exported from the CPU
    copy)."""

    algorithm: ClassVar[str]            # its name, saved in (and checked against) checkpoints
    config_type: ClassVar[type[Config]]

    def __init__(self, config: Config, run_dir: str | Path, device: str = "cpu",
                 learn_device: str | None = None,
                 rollout_threads: int = DEFAULT_ROLLOUT_THREADS):
        self.config: Config
        self.run_dir: Path
        self.net: PolicyNet         # the net that learns, on learn_device, with the optimizer
        self.acting_net: PolicyNet  # the net that plays, on device: self.net if the same device
        self.optimizer: torch.optim.Optimizer
        self.update: int  # completed updates
        if type(config) is not self.config_type:
            raise TypeError(f"{type(self).__name__} needs a {self.config_type.__qualname__}, "
                            f"got a {type(config).__qualname__}")
        config.check()
        if (not isinstance(rollout_threads, int) or isinstance(rollout_threads, bool)
                or rollout_threads < 1):
            raise ValueError(f"rollout_threads must be an integer of at least 1, got "
                             f"{rollout_threads!r}")
        self.config = config
        self.rollout_threads = rollout_threads
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)
        self.learn_device = self.device if learn_device is None else torch.device(learn_device)

        checkpoint = self._read_checkpoint(self.checkpoint_path)
        if checkpoint is not None:
            saved = self.config_from_dict(checkpoint["config"])
            changed = [f.name for f in dataclasses.fields(config)
                       if f.name != "updates" and getattr(saved, f.name) != getattr(config, f.name)]
            if changed:
                details = ", ".join(f"{n}: checkpoint {getattr(saved, n)!r}, now "
                                    f"{getattr(config, n)!r}" for n in changed)
                raise ValueError(
                    f"config differs from the checkpoint in {self.run_dir} ({details}); only "
                    "'updates' may change on resume; use a new run directory to train with "
                    "other settings")

        # Seeding right before building the net makes the initial weights a function of
        # config.seed alone. fork_rng puts torch's global generator back afterwards, so making
        # a Trainer doesn't reseed the rest of the program. (Everything random after this draws
        # from the two generators below.)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.net = self.make_net()
        if checkpoint is None and config.init_from:
            # Before the acting copy is made, so both nets start from the clone.
            from catan_rl import imitation  # here, not at the top: imitation imports the trainers
            imitation.load_weights(self.net, config.init_from, config.arch, config.hidden,
                                   config.layers)
        # The acting copy is made before the learner moves (Module.to moves a net in place).
        self.acting_net = (self.net if self.learn_device == self.device
                           else copy.deepcopy(self.net)).to(self.device)
        self.net.to(self.learn_device)
        # After the move: the optimizer's state (made on its first step, or loaded from the
        # checkpoint below) goes to its parameters' device, so it is on learn_device too.
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=config.lr)
        # Two generators, one per job, so neither job's draws depend on the other's. The agent's
        # lives on the acting net's device; the random bot works on the CPU. Learning draws
        # from neither.
        self.agent_gen = torch.Generator(device=self.device).manual_seed(config.seed)
        self.bot_gen = torch.Generator().manual_seed(config.seed + 1)
        self.update = 0
        self.next_seed = config.train_first_seed  # board seed of the next batch's first game
        self.pool: list[int] = []  # the league's snapshots (their updates), oldest first
        self._past_nets: list[PolicyNet] = []  # reused for the past networks' weights
        self._cpp_snapshots: dict[int, ce.Network] = {}  # rollout "cpp": exported snapshots

        if checkpoint is not None:
            # Both hold CPU tensors (save()); loading copies them to the learner's device.
            self.net.load_state_dict(checkpoint["net"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.sync_acting_net()
            self.update = checkpoint["update"]
            self.next_seed = checkpoint["next_seed"]
            self.agent_gen.set_state(checkpoint["agent_gen"])
            self.bot_gen.set_state(checkpoint["bot_gen"])
            self.pool = [int(u) for u in checkpoint.get("pool", [])]  # older runs: no league
        # Metrics and snapshots from after the last save (a crash) or from a run that never
        # saved are stale: the resumed run will write them again.
        self._truncate_metrics(self.update if checkpoint is not None else -1)
        self._clean_pool()

    # ---- what an algorithm defines ----------------------------------------------------------

    @abc.abstractmethod
    def make_net(self) -> PolicyNet:
        """The untrained network for self.config (called once, under a fixed torch seed), of
        architecture config.arch: a PolicyNet for "mlp", a tiles.TileNet for "tiles"."""

    @abc.abstractmethod
    def learn(self, episodes: Episodes) -> dict[str, float]:
        """Adds to the net's (zeroed) .grad the gradient of the algorithm's loss on `episodes`,
        games just played by the current net, and returns that batch's statistics for the
        metrics line: at least "reward" (the mean game reward), "loss" and "entropy". The
        default optimize() calls it once per update. self.net, and so the tensors it runs on,
        are on self.learn_device."""

    def log_line(self, metrics: dict) -> str:
        """The line run() logs after each update. A subclass may append its own statistics."""
        return (f"update {metrics['update']:>{len(str(self.config.updates))}}/"
                f"{self.config.updates}  win {100 * metrics['win_rate']:.0f}% (batch)  "
                f"vp {metrics['mean_vp']:.1f}  entropy {metrics['entropy']:.2f}  "
                f"{metrics['update_seconds']:.1f} s")

    # ---- the loop ---------------------------------------------------------------------------

    @property
    def checkpoint_path(self) -> Path:
        return self.run_dir / "checkpoint.pt"

    @property
    def metrics_path(self) -> Path:
        return self.run_dir / "metrics.jsonl"

    @property
    def pool_dir(self) -> Path:
        return self.run_dir / "pool"

    def step(self) -> dict:
        """One update: play config.games_per_update recorded games against config.opponent on
        the next training seeds, then optimize() on them; with "league", the lineups
        league.draw_lineups gives, and then, every config.snapshot_every updates, a snapshot of
        the new weights joins the pool. Returns the metrics: update (after this step), games,
        moves, win_rate and mean_vp (over the trajectories: every learner seat of every game),
        mean_turns, capped, with "league" trajectories, pool (snapshots before this update),
        snapshots (the past networks' snapshot updates; null for the frozen current net),
        greedy_seats, past_seats and random_seats (in the batch's lineups), optimize()'s
        statistics (by default learn()'s and grad_norm), rollout_seconds, optimize_seconds
        (optimize() and sync_acting_net()), update_seconds."""
        config = self.config
        start = time.perf_counter()

        if config.rollout == "cpp":
            episodes, league_stats = self._play_cpp()
        elif config.opponent == "league":
            episodes, league_stats = self._play_league()
        else:
            # The Agent shares self.acting_net, so it plays with the weights as they are now.
            agent = Agent(self.acting_net, self.device, generator=self.agent_gen)
            episodes = play(agent, config.opponent, config.games_per_update,
                            first_seed=self.next_seed, generator=self.bot_gen, record=True)
            league_stats = {}
        learn_start = time.perf_counter()
        stats = self.optimize(episodes)
        self.sync_acting_net()
        if self.learn_device.type == "mps":
            # Every batch has another number of moves, so its tensors have other shapes, and
            # mps keeps a buffer of every size it has seen: measured on a PPO tiles run, the
            # process grew ~25 MB per update (6 GB by update 280, swapping the machine) while
            # the live tensors stayed at 5 MB. Emptying the cache once per update keeps it flat.
            torch.mps.empty_cache()
        optimize_seconds = time.perf_counter() - learn_start

        self.update += 1
        # Advance by the batch size: this batch's counted games used seeds next_seed ..
        # next_seed + games - 1 (restarts of finished slots use later seeds, but nobody scores
        # those games), so the next batch's counted games are new boards.
        self.next_seed += config.games_per_update
        if config.opponent == "league" and self.update % config.snapshot_every == 0:
            # Written before the checkpoint that lists it: a crash in between leaves a file the
            # resumed run deletes (and writes again, identical), never a listed file missing.
            league.save_snapshot(self.pool_dir, self.update, self.acting_net)
            self.pool.append(self.update)
        return {
            "update": self.update,
            "games": episodes.games,
            "moves": episodes.moves,
            "win_rate": float(episodes.trajectory_won.mean()),
            "mean_vp": float(episodes.trajectory_vp.mean()),
            "mean_turns": float(episodes.turns.mean()),
            "capped": int(episodes.capped.sum()),
            **league_stats,
            **stats,
            "rollout_seconds": episodes.seconds,
            "optimize_seconds": optimize_seconds,
            "update_seconds": time.perf_counter() - start,
        }

    def _play_league(self) -> tuple[Episodes, dict]:
        """This update's league games (league.py), recorded, and their statistics for step()."""
        config = self.config
        lineups = league.draw_lineups(config, self.update, self.pool)
        # The learner samples with the training generator, as against bots; each past network
        # with a generator of its own, seeded from (seed, update, k): nothing to save.
        agents = [Agent(self.acting_net, self.device, generator=self.agent_gen)]
        for k, snapshot in enumerate(lineups.snapshots):
            weights = (self.acting_net.state_dict() if snapshot is None  # frozen: a copy
                       else league.load_snapshot(self.pool_dir, snapshot))
            generator = torch.Generator(device=self.device).manual_seed(
                league.past_agent_seed(config.seed, self.update, k))
            agents.append(Agent(self._past_net(k, weights), self.device, generator=generator))
        episodes = play_lineup(agents, lineups.lineup, first_seed=self.next_seed,
                               generator=self.bot_gen, record=True)
        return episodes, self._league_stats(episodes, lineups)

    def _league_stats(self, episodes: Episodes, lineups: league.Lineups) -> dict:
        """A league batch's statistics for step()."""
        lineup = lineups.lineup
        return {
            "trajectories": episodes.trajectories,
            "pool": len(self.pool),
            "snapshots": list(lineups.snapshots),
            "greedy_seats": int((lineup == GREEDY).sum()),
            "past_seats": int((lineup >= 1).sum()),
            "random_seats": int((lineup == RANDOM).sum()),
        }

    def _play_cpp(self) -> tuple[Episodes, dict]:
        """This update's games in C++ (cpp_rollout.py), recorded, and their statistics for step():
        the same lineups as the Python loop plays (against bots, or the league's), the current
        net exported as the learner. Every sampled move is drawn from cpp_rollout_seed(seed,
        update): nothing is drawn from the training generators."""
        config = self.config
        learner = export.to_cpp(self.acting_net)
        seed = cpp_rollout_seed(config.seed, self.update)
        if config.opponent != "league":
            lineup = opponent_lineup(config.opponent, config.games_per_update)
            episodes = cpp_rollout.play_lineup([learner], lineup, first_seed=self.next_seed,
                                               seed=seed, threads=self.rollout_threads,
                                               record=True)
            return episodes, {}
        lineups = league.draw_lineups(config, self.update, self.pool)
        # The frozen copy of the current net (no snapshots yet) has the learner's weights, and
        # the exported learner is a copy already: it serves as both.
        nets = [learner] + [learner if snapshot is None else self._cpp_snapshot(snapshot)
                            for snapshot in lineups.snapshots]
        episodes = cpp_rollout.play_lineup(nets, lineups.lineup, first_seed=self.next_seed,
                                           seed=seed, threads=self.rollout_threads, record=True)
        return episodes, self._league_stats(episodes, lineups)

    def _cpp_snapshot(self, update: int) -> "ce.Network":
        """Snapshot `update` of the pool, exported for C++. Snapshots never change, so each is
        exported once and kept while it is in the pool's window (or is the one asked for)."""
        if update not in self._cpp_snapshots:
            net = self._past_net(0, league.load_snapshot(self.pool_dir, update))
            self._cpp_snapshots[update] = export.to_cpp(net)
        window = set(self.pool[-self.config.pool_window:]) | {update}
        for old in [u for u in self._cpp_snapshots if u not in window]:
            del self._cpp_snapshots[old]
        return self._cpp_snapshots[update]

    def _past_net(self, k: int, weights: dict[str, torch.Tensor]) -> PolicyNet:
        """Network k of the ones kept for past (and frozen) weights, holding `weights` (copied
        in). They are built once, by make_net() under a fixed torch seed (their initial weights
        are overwritten anyway; fork_rng keeps the global generator where it was)."""
        while len(self._past_nets) <= k:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                self._past_nets.append(self.make_net().to(self.device))
        net = self._past_nets[k]
        net.load_state_dict(weights)
        return net

    def optimize(self, episodes: Episodes) -> dict[str, float]:
        """Updates the weights from `episodes`, games just played by the current net (self.update
        is still the number of updates completed before them), and returns the statistics for
        the metrics line. By default: zero the gradients, learn(), clip the gradient's norm to
        config.max_grad_norm, take one optimizer step; the statistics are learn()'s plus
        grad_norm (the norm before clipping). An algorithm that updates differently (PPO: many
        steps per batch) overrides this; it must draw nothing from the training generators, so
        that resuming stays exact. It updates self.net, on self.learn_device; step() then
        copies the weights to the acting net (sync_acting_net)."""
        # One gradient step per batch. The moves were sampled from the policy as it was; after
        # this step it is a different policy, so the same moves would give a biased gradient.
        self.optimizer.zero_grad()
        stats = self.learn(episodes)
        # Clipping caps how far one noisy batch can move the weights. It returns the norm from
        # before clipping, which is the useful number to watch.
        grad_norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(),
                                                   self.config.max_grad_norm)
        self.optimizer.step()
        return {**stats, "grad_norm": float(grad_norm)}

    def sync_acting_net(self) -> None:
        """Copies the learner's weights (self.net) into the acting net, if they are two nets (a
        learn_device other than device). step() does it after every optimize(); code that
        changes self.net's weights some other way must call it before playing."""
        if self.acting_net is not self.net:
            # One copy of every weight (about 0.7M floats): negligible next to an update.
            self.acting_net.load_state_dict(self.net.state_dict())

    def evaluate(self, opponent: str | None = None, deterministic: bool = False) -> MatchResult:
        """play_match against `opponent` (by default config.opponent; for "league", "greedy":
        beating the greedy bot is the goal) with config.eval_games games on its default seeds,
        sampling from the current net with a generator seeded from (config.seed, self.update),
        so evaluation never disturbs the training generators. With config.rollout "cpp" the
        same games are played in C++, every draw from that seed.

        deterministic=True plays the top move instead of sampling (always in the Python loop:
        the C++ rollout only samples), on the same boards and seats with the same random-bot
        generator seed; it draws nothing from any generator but its own fresh bot generator."""
        if opponent is None:
            opponent = "greedy" if self.config.opponent == "league" else self.config.opponent
        # Own generators, seeded by plain arithmetic from (seed, update): evaluation draws
        # nothing from the training generators, so evaluating or not leaves training unchanged
        # (which is what lets a resumed run match an uninterrupted one), and the same net at
        # the same update always evaluates the same way. The offsets keep these seeds away from
        # the training generators' (seed and seed + 1) and from each other's.
        # The default first_seed: the same evaluation boards every time, so differences between
        # evaluations come from the net, not from easier or harder boards.
        if deterministic:
            agent = Agent(self.acting_net, self.device, deterministic=True)
            bot_gen = torch.Generator().manual_seed(self._eval_seed(_EVAL_BOT_OFFSET))
            return play_match(agent, opponent, games=self.config.eval_games, generator=bot_gen)
        if self.config.rollout == "cpp":  # one seed for all the draws, from (seed, update) too
            episodes = cpp_rollout.play(export.to_cpp(self.acting_net), opponent,
                                        self.config.eval_games,
                                        seed=self._eval_seed(_EVAL_AGENT_OFFSET),
                                        threads=self.rollout_threads)
            return MatchResult.of(opponent, episodes)
        agent = self._eval_agent(self.acting_net, _EVAL_AGENT_OFFSET)
        bot_gen = torch.Generator().manual_seed(self._eval_seed(_EVAL_BOT_OFFSET))
        return play_match(agent, opponent, games=self.config.eval_games, generator=bot_gen)

    def evaluate_past(self) -> tuple[MatchResult, int] | None:
        """The current net against three copies of the newest snapshot in the pool that is at
        least config.eval_past_offset updates old, on evaluate()'s boards and seats (seat i % 4
        of game i) with evaluate()'s generators' seeds (the snapshot samples with its own; in
        C++, evaluate()'s one seed drives both): (the result, the snapshot's update), or None if
        the pool has no snapshot that old."""
        old = [u for u in self.pool if u <= self.update - self.config.eval_past_offset]
        if not old:
            return None
        snapshot = old[-1]
        games = self.config.eval_games
        lineup = np.ones((games, ce.NUM_PLAYERS), dtype=np.int64)  # the snapshot (agent 1) ...
        lineup[np.arange(games), np.arange(games) % ce.NUM_PLAYERS] = 0  # ... but seat i % 4
        if self.config.rollout == "cpp":
            nets = [export.to_cpp(self.acting_net), self._cpp_snapshot(snapshot)]
            episodes = cpp_rollout.play_lineup(nets, lineup,
                                               seed=self._eval_seed(_EVAL_AGENT_OFFSET),
                                               threads=self.rollout_threads)
            return MatchResult.of(f"update {snapshot}", episodes), snapshot
        past = self._past_net(0, league.load_snapshot(self.pool_dir, snapshot))
        agents = [self._eval_agent(self.acting_net, _EVAL_AGENT_OFFSET),
                  self._eval_agent(past, _EVAL_PAST_OFFSET)]
        bot_gen = torch.Generator().manual_seed(self._eval_seed(_EVAL_BOT_OFFSET))
        episodes = play_lineup(agents, lineup, generator=bot_gen)
        return MatchResult.of(f"update {snapshot}", episodes), snapshot

    def _eval_seed(self, offset: int) -> int:
        """An evaluation generator's seed: plain arithmetic on (config.seed, self.update), plus
        `offset` (one per generator)."""
        return self.config.seed * 1_000_003 + self.update + offset

    def _eval_agent(self, net: PolicyNet, offset: int) -> Agent:
        """`net` sampling with a fresh generator seeded with _eval_seed(offset)."""
        return Agent(net, self.device, generator=torch.Generator(device=self.device).manual_seed(
            self._eval_seed(offset)))

    def save(self) -> None:
        """Writes checkpoint.pt atomically (to a temporary file, then renamed)."""
        # The generators' states are saved too: the next batch of games depends on where each
        # random stream stopped, and a resumed run that restarted the streams would play
        # different games and end up with different weights.
        state = {
            "algorithm": self.algorithm,
            "config": dataclasses.asdict(self.config),
            # On the CPU whatever the learner's device, so any machine can resume the run.
            "net": on_cpu(self.net.state_dict()),
            "optimizer": on_cpu(self.optimizer.state_dict()),
            "update": self.update,
            "next_seed": self.next_seed,
            "agent_gen": self.agent_gen.get_state(),
            "bot_gen": self.bot_gen.get_state(),
            # The league's manifest. The snapshots themselves are files that never change, so
            # the list is all a resumed run needs to draw the same opponents (league.py).
            "pool": list(self.pool),
        }
        # Write the whole file under another name, then rename it over the checkpoint (atomic):
        # a crash while writing leaves the previous checkpoint intact, never half a file.
        tmp = self.checkpoint_path.with_name(self.checkpoint_path.name + ".tmp")
        with open(tmp, "wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.checkpoint_path)

    def run(self, log: Callable[[str], None] | None = print) -> None:
        """Trains until config.updates updates are done. Evaluates before the first update (on
        a fresh run), every config.eval_every updates and after the last, adding eval_win_rate,
        eval_ci_low, eval_ci_high and eval_games (evaluate()'s) to that update's metrics line,
        and with config.eval_deterministic also eval_det_win_rate, eval_det_ci_low and
        eval_det_ci_high (evaluate(deterministic=True): the top move, on the same boards);
        with opponent "league" also eval_random_win_rate (evaluate("random")),
        eval_past_win_rate and eval_past_update (evaluate_past(); null while there is no
        snapshot that old). Appends every metrics line to metrics.jsonl and saves a checkpoint
        after each evaluation. `log` gets one human-readable line per update and per evaluation
        (None: silent)."""
        config = self.config
        say = log if log is not None else (lambda line: None)

        def evaluate_now() -> dict:
            result = self.evaluate()
            at = f"eval   update {self.update:>{len(str(config.updates))}}: "
            say(at + str(result))
            low, high = result.ci
            metrics = {"eval_win_rate": result.win_rate, "eval_ci_low": low,
                       "eval_ci_high": high, "eval_games": result.games}
            if config.eval_deterministic:
                det = self.evaluate(deterministic=True)
                say(at + "top move " + str(det))
                det_low, det_high = det.ci
                metrics.update(eval_det_win_rate=det.win_rate, eval_det_ci_low=det_low,
                               eval_det_ci_high=det_high)
            if config.opponent == "league":
                # Greedy wins come late; these show progress before then. Against the past:
                # above 25% means the net beats who it was eval_past_offset updates ago.
                vs_random = self.evaluate("random")
                say(at + str(vs_random))
                metrics["eval_random_win_rate"] = vs_random.win_rate
                past = self.evaluate_past()
                if past is not None:
                    say(at + str(past[0]))
                metrics["eval_past_win_rate"] = math.nan if past is None else past[0].win_rate
                metrics["eval_past_update"] = None if past is None else past[1]
            return metrics

        if not self.checkpoint_path.exists():  # a fresh run: how good is the untrained net?
            self._append_metrics({"update": self.update, **evaluate_now()})
            self.save()

        while self.update < config.updates:
            metrics = self.step()
            say(self.log_line(metrics))
            due = self.update % config.eval_every == 0 or self.update == config.updates
            if due:
                metrics.update(evaluate_now())
            # The metrics line goes to disk before the checkpoint: a crash in between leaves a
            # line past the checkpoint (dropped on resume), never a checkpoint with a missing line.
            self._append_metrics(metrics)
            if due:
                self.save()

    # ---- checkpoints and metrics files ------------------------------------------------------

    @classmethod
    def config_from_dict(cls, d: dict) -> Config:
        """Inverse of dataclasses.asdict(config) for this algorithm's Config; ValueError for
        unknown keys."""
        unknown = sorted(set(d) - {f.name for f in dataclasses.fields(cls.config_type)})
        if unknown:
            raise ValueError(f"unknown config field(s): {', '.join(unknown)}")
        return cls.config_type(**d)

    @classmethod
    def saved_config(cls, run_dir: str | Path) -> Config | None:
        """The config in run_dir's checkpoint, or None if there is no checkpoint. ValueError if
        the checkpoint is another algorithm's."""
        checkpoint = cls._read_checkpoint(Path(run_dir) / "checkpoint.pt")
        return None if checkpoint is None else cls.config_from_dict(checkpoint["config"])

    @classmethod
    def _read_checkpoint(cls, path: Path) -> dict | None:
        """The checkpoint at `path`, or None if there is none. ValueError if it is another
        algorithm's."""
        if not path.exists():
            return None
        # weights_only=True: the file holds only tensors and plain Python values, and loading it
        # then cannot run code from a file someone else sent you.
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        # Checkpoints from before there was more than one algorithm are all REINFORCE runs.
        algorithm = checkpoint.get("algorithm", "reinforce")
        if algorithm != cls.algorithm:
            raise ValueError(f"{path.parent} holds a {algorithm} run, not {cls.algorithm}; use "
                             "a new run directory")
        return checkpoint

    def _clean_pool(self) -> None:
        """Deletes the snapshots past self.update that the manifest doesn't list (written by a
        run that died before its next save: the resumed run writes them again, identical).
        ValueError if a snapshot the manifest lists is missing."""
        for update in league.snapshot_updates(self.pool_dir):
            if update > self.update and update not in self.pool:
                league.snapshot_path(self.pool_dir, update).unlink()
        missing = [u for u in self.pool if not league.snapshot_path(self.pool_dir, u).exists()]
        if missing:
            raise ValueError(f"the checkpoint in {self.run_dir} lists snapshot(s) {missing}, "
                             f"missing from {self.pool_dir}")

    def _truncate_metrics(self, keep_through: int) -> None:
        """Drops the lines of metrics.jsonl whose update is past keep_through, and any line that
        is not a complete JSON object with an update (a write cut short by a crash)."""
        if not self.metrics_path.exists():
            return
        lines = self.metrics_path.read_text().splitlines()
        kept = []
        for line in lines:
            try:
                if json.loads(line)["update"] <= keep_through:
                    kept.append(line)
            except (ValueError, KeyError, TypeError):
                pass
        if len(kept) != len(lines):
            tmp = self.metrics_path.with_name(self.metrics_path.name + ".tmp")
            tmp.write_text("".join(line + "\n" for line in kept))
            os.replace(tmp, self.metrics_path)

    def _append_metrics(self, metrics: dict) -> None:
        # NaN (say, the explained variance of a batch whose returns were all equal) isn't JSON:
        # json.dumps would write a bare NaN, which strict parsers reject. It goes in as null.
        line = {k: None if isinstance(v, float) and not math.isfinite(v) else v
                for k, v in metrics.items()}
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(line, allow_nan=False) + "\n")
