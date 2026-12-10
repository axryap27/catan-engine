"""Playing batches of games against bots and other networks, optionally recording every move the
learner makes.

play_lineup() is the Python game loop: play_match (evaluate.py) measures with it and training
learns from what it records. (cpp_rollout.py plays the same lineups in C++, for the MLP, and
gives the same Episodes; the trainer uses it with config.rollout "cpp". check_lineup and
lineup_trajectories are shared by both.) A lineup says who plays each seat of each game: a
(games, 4) int64 array of controller ids, RANDOM (random_actions), GREEDY (the C++ greedy bot,
VecGames.greedy_actions) or k >= 0: agents[k]. agents[0] is the learner, the network being
measured or trained: its seats are the ones scored (and recorded, with record=True); every game
has at least one. play() is the common lineup: the learner in seat i % 4 of slot i, so every
seat is played equally often, and one opponent in the other three.

Slot i of a VecGames(games, first_seed, standard_board) is game i. Only each slot's first game
counts: counting games as they finish would over-count short ones (and, in training, bias the
gradient toward whatever makes games short). The loop steps every slot until all first games
have ended; a slot whose first game is over keeps playing (random_actions for every seat) and
is ignored. Each step runs each controller once, on just the rows it decides: one
random_actions call, one greedy_actions call and one act call per agent, whatever the lineup.
"""

import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from catan_rl import actions
from catan_rl.engine import ce
from catan_rl.policy import Agent

OPPONENTS = ("random", "greedy", "self")
# The bots' controller ids in a lineup. Agents are 0, 1, 2, ...: agents[0] is the learner.
RANDOM = -1
GREEDY = -2


def random_actions(obs: np.ndarray, mask: np.ndarray,
                   generator: torch.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The random bot: a uniformly random legal type, then a uniformly random legal argument
    (actions.sample with all-zero logits, done in numpy). Arrays as for Agent.act; returns
    (types, args) int64.

    The C++ random policy (eval/) is uniform over all legal moves instead, so it ends its turn
    far less often; the two are different baselines."""
    # All-zero logits give every legal type the same probability, and then every legal argument
    # the same probability: exactly the random bot, with no network (and no logits) needed.
    # One torch.rand call on `generator` supplies every draw; the rest is numpy.
    return actions.uniform_legal_np(mask, actions.phase_of_np(obs), generator)


@dataclass(frozen=True)
class Episodes:
    """What happened in one batch of games: every move the learner made (M rows), how each game
    ended (G = games rows, by slot), and its trajectories (T rows). All numpy arrays.

    Move order: each trajectory's moves are in the order they were played. How the games are
    interleaved is up to whoever played them: play_lineup lists the moves step by step (moves
    made in the same step: by slot), the C++ rollout (cpp_rollout.py) game by game. Nothing that
    learns from Episodes depends on the interleaving: returns and advantages run along each
    trajectory, and minibatches are shuffled.

    A trajectory is one learner seat in one game: that seat's moves, rewarded by that seat's own
    result. Game i's trajectories are its learner seats in turn order from seat i % 4, numbered
    game by game; the per-game seat, won and vp are its first trajectory's. With one learner
    seat per game (as in play()) trajectory i is game i, and the trajectory fields may be left
    out (None): they then default to exactly that (trajectory = game, trajectory_game = 0 ..
    G - 1, and the per-game seat, won and vp).

    Without record=True the move arrays have 0 rows; `decisions` still counts the moves."""

    obs: np.ndarray        # (M, OBS_SIZE) uint8: what the learner saw
    mask: np.ndarray       # (M, MASK_SIZE) uint8: its legal moves
    types: np.ndarray      # (M,) int64: the move it chose
    args: np.ndarray       # (M,) int64
    log_prob: np.ndarray   # (M,) float32: log-probability of that move when it was played
    game: np.ndarray       # (M,) int64: the slot the move was made in
    seat: np.ndarray       # (G,) int64: the learner's (first) seat in each game
    won: np.ndarray        # (G,) bool: that seat won
    capped: np.ndarray     # (G,) bool: the turn cap ended the game with no winner
    vp: np.ndarray         # (G,) int64: that seat's true final victory points
    turns: np.ndarray      # (G,) int64: the game's length in turns
    decisions: int         # moves the learner made in counted games (in "self": every seat's)
    seconds: float         # wall time
    trajectory: np.ndarray | None = None       # (M,) int64: the trajectory the move belongs to
    trajectory_game: np.ndarray | None = None  # (T,) int64: each trajectory's slot
    trajectory_seat: np.ndarray | None = None  # (T,) int64: its seat
    trajectory_won: np.ndarray | None = None   # (T,) bool: that seat won
    trajectory_vp: np.ndarray | None = None    # (T,) int64: that seat's true final VP

    def __post_init__(self):
        # One trajectory per game unless given: Episodes built by hand need not spell it out.
        defaults = {"trajectory": self.game,
                    "trajectory_game": np.arange(len(self.seat), dtype=np.int64),
                    "trajectory_seat": self.seat, "trajectory_won": self.won,
                    "trajectory_vp": self.vp}
        for name, default in defaults.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, default)  # the class is frozen

    @property
    def games(self) -> int:
        return len(self.seat)

    @property
    def moves(self) -> int:
        return len(self.types)

    @property
    def trajectories(self) -> int:
        return len(self.trajectory_seat)


def opponent_lineup(opponent: str, games: int) -> np.ndarray:
    """(games, 4) int64: play()'s lineup. The learner (0) is in seat i % 4 of slot i and
    `opponent` in the other three: RANDOM for "random", GREEDY for "greedy", and the learner for
    "self" (which then plays every seat, each its own trajectory; seat i % 4 is the first).
    ValueError for an unknown opponent."""
    if opponent not in OPPONENTS:
        raise ValueError(f"unknown opponent {opponent!r}: use 'random', 'greedy' or 'self'")
    other = {"random": RANDOM, "greedy": GREEDY, "self": 0}[opponent]
    lineup = np.full((games, ce.NUM_PLAYERS), other, dtype=np.int64)
    lineup[np.arange(games), np.arange(games) % ce.NUM_PLAYERS] = 0
    return lineup


def check_lineup(lineup: np.ndarray, agents: int) -> np.ndarray:
    """`lineup` as a new (games, 4) int64 array, checked for play_lineup with `agents` agents.
    ValueError for no agents, a lineup that is not a (games >= 1, 4) integer array of controller
    ids (RANDOM, GREEDY or 0 .. agents - 1), or a game with no learner seat (id 0)."""
    lineup = np.asarray(lineup)
    if agents == 0:
        raise ValueError("need at least one agent (agents[0] is the learner)")
    if (lineup.ndim != 2 or lineup.shape[0] < 1 or lineup.shape[1] != ce.NUM_PLAYERS
            or not np.issubdtype(lineup.dtype, np.integer)):
        raise ValueError(f"lineup must be a (games >= 1, {ce.NUM_PLAYERS}) integer array, got "
                         f"shape {lineup.shape}, dtype {lineup.dtype}")
    if lineup.min() < GREEDY or lineup.max() >= agents:
        raise ValueError(f"lineup ids must be RANDOM ({RANDOM}), GREEDY ({GREEDY}) or an agent, "
                         f"0 .. {agents - 1}; got {lineup.min()} .. {lineup.max()}")
    learner = lineup == 0
    if not learner.any(axis=1).all():
        raise ValueError("every game needs a learner seat (id 0); slot(s) "
                         f"{np.flatnonzero(~learner.any(axis=1)).tolist()} have none")
    return lineup.astype(np.int64)


@dataclass(frozen=True)
class LineupTrajectories:
    """How a lineup's learner seats are numbered as trajectories (Episodes): each game's
    learner seats in turn order from seat i % 4, game by game."""

    seat: np.ndarray   # (T,) int64: trajectory t's seat
    game: np.ndarray   # (T,) int64: its game
    index: np.ndarray  # (games, 4) int64: the trajectory of seat s in game i (-1: not the learner)
    first: np.ndarray  # (games,) int64: each game's first trajectory


def lineup_trajectories(lineup: np.ndarray) -> LineupTrajectories:
    """The trajectories of a checked lineup (check_lineup): every game has a learner seat."""
    games = len(lineup)
    slots = np.arange(games, dtype=np.int64)
    learner = lineup == 0
    in_turn_order = (slots[:, None] + np.arange(ce.NUM_PLAYERS)) % ce.NUM_PLAYERS  # (G, 4)
    learner_in_order = np.take_along_axis(learner, in_turn_order, axis=1)
    seat = in_turn_order[learner_in_order]  # row by row: game by game
    game = np.repeat(slots, learner_in_order.sum(axis=1))
    index = np.full((games, ce.NUM_PLAYERS), -1, dtype=np.int64)
    index[game, seat] = np.arange(len(seat))
    first = np.flatnonzero(np.r_[True, game[1:] != game[:-1]])
    return LineupTrajectories(seat=seat, game=game, index=index, first=first)


def play(agent: Agent, opponent: str = "random", games: int = 64, first_seed: int = 1,
         standard_board: bool = False, generator: torch.Generator | None = None,
         record: bool = False) -> Episodes:
    """Plays `games` complete games, the agent in one seat and `opponent` in the other three:
    "random" (random_actions), "greedy" (the C++ greedy bot, VecGames.greedy_actions) or "self"
    (the agent in every seat). That is play_lineup([agent], opponent_lineup(opponent, games),
    ...): see the module docstring for slots, seats and counting.

    record=True keeps every move the agent made in counted games. `generator` drives the random
    bot (the agent has its own). The same arguments, agent and generator seeds give the same
    result. ValueError for an unknown opponent, games < 1, or record=True with "self" (to learn
    from self-play, play a league's lineups: league.py)."""
    if opponent not in OPPONENTS:
        raise ValueError(f"unknown opponent {opponent!r}: use 'random', 'greedy' or 'self'")
    if games < 1:
        raise ValueError(f"games must be at least 1, got {games}")
    if record and opponent == "self":
        raise ValueError("record=True is not supported with opponent 'self' (to learn from "
                         "self-play, play a league's lineups: see league.py)")
    return play_lineup([agent], opponent_lineup(opponent, games), first_seed, standard_board,
                       generator, record)


def play_lineup(agents: Sequence[Agent], lineup: np.ndarray, first_seed: int = 1,
                standard_board: bool = False, generator: torch.Generator | None = None,
                record: bool = False) -> Episodes:
    """Plays len(lineup) complete games, seat s of slot i played by controller lineup[i, s]
    (see the module docstring): RANDOM, GREEDY or agents[k]. agents[0] is the learner: each of
    its seats is scored, as a trajectory of its own (Episodes).

    record=True keeps every move the learner made in counted games, in the order they were
    played (moves made in the same step: by slot). `generator` drives the random bot; each agent
    samples with its own generator. In each step the random bot draws first, then the agents in
    order. The same arguments, agents and generator seeds give the same result. ValueError for
    no agents, a lineup that is not a (games >= 1, 4) integer array of controller ids, or a game
    with no learner seat."""
    lineup = check_lineup(lineup, len(agents))  # a copy: the caller's array is never touched
    start = time.perf_counter()
    games = len(lineup)
    slots = np.arange(games, dtype=np.int64)
    trajectories = lineup_trajectories(lineup)
    trajectory_seat, trajectory_game = trajectories.seat, trajectories.game
    traj, first = trajectories.index, trajectories.first
    seat = trajectory_seat[first]  # each game's first learner seat

    env = ce.VecGames(games, first_seed, standard_board)
    finished = np.zeros(games, dtype=bool)  # has the slot's first game ended?
    capped = np.zeros(games, dtype=bool)
    turns = np.zeros(games, dtype=np.int64)
    trajectory_won = np.zeros(len(trajectory_seat), dtype=bool)
    trajectory_vp = np.zeros(len(trajectory_seat), dtype=np.int64)
    decisions = 0
    uses_greedy = bool((lineup == GREEDY).any())
    # One small chunk per step; they are joined once at the end. Growing one big array move by
    # move would copy it again and again.
    chunks: dict[str, list[np.ndarray]] = {
        "obs": [], "mask": [], "types": [], "args": [], "log_prob": [], "game": [],
        "trajectory": []}

    while not finished.all():
        obs, mask, decider = env.observe()
        types = np.zeros(games, dtype=np.int64)
        args = np.zeros(games, dtype=np.int64)

        # Who moves in each slot: the controller of the seat to act. A finished slot restarts as
        # a fresh game that nobody scores; random play is the cheapest way to keep it running,
        # since the loop steps all slots together.
        controller = lineup[slots, decider]
        controller[finished] = RANDOM
        if uses_greedy:
            greedy_idx = np.flatnonzero(controller == GREEDY)
            if len(greedy_idx):
                greedy_types, greedy_args = env.greedy_actions()  # every slot's; keep its rows
                types[greedy_idx] = greedy_types[greedy_idx]
                args[greedy_idx] = greedy_args[greedy_idx]

        # The random bot draws before the agents do, step by step: when they share one
        # generator (or torch's global one) this order fixes who gets which random numbers.
        random_idx = np.flatnonzero(controller == RANDOM)
        if len(random_idx):
            types[random_idx], args[random_idx] = random_actions(
                obs[random_idx], mask[random_idx], generator)
        for k, agent in enumerate(agents):
            # Index arrays, built once, instead of re-scanning a boolean mask for every array.
            idx = np.flatnonzero(controller == k)
            if not len(idx):
                continue
            agent_obs, agent_mask = obs[idx], mask[idx]
            agent_types, agent_args, agent_log_prob = agent.act(agent_obs, agent_mask)
            types[idx], args[idx] = agent_types, agent_args
            if k == 0:  # the learner
                decisions += len(idx)
                if record:
                    chunks["obs"].append(agent_obs)
                    chunks["mask"].append(agent_mask)
                    chunks["types"].append(agent_types)
                    chunks["args"].append(agent_args)
                    chunks["log_prob"].append(agent_log_prob)
                    chunks["game"].append(idx)
                    chunks["trajectory"].append(traj[idx, decider[idx]])

        done, winner, final_vp, final_turns = env.step(types, args)

        # Only a slot's FIRST game counts. If every finished game counted, slots whose games
        # happen to be short would finish (and restart, and finish again) more often and so
        # be over-represented, which biases both the win rate and the game length.
        newly = done & ~finished
        if newly.any():
            capped[newly] = winner[newly] == -1  # the turn cap ended it: nobody won
            turns[newly] = final_turns[newly]
            ended = newly[trajectory_game]  # the trajectories of the games that just ended
            ended_game, ended_seat = trajectory_game[ended], trajectory_seat[ended]
            trajectory_won[ended] = winner[ended_game] == ended_seat
            # step reports every seat's VP: each trajectory takes its own seat's
            trajectory_vp[ended] = final_vp[ended_game, ended_seat]
            finished |= newly

    if record and chunks["types"]:
        moves = {k: np.concatenate(v) for k, v in chunks.items()}
        moves["types"] = moves["types"].astype(np.int64, copy=False)
        moves["args"] = moves["args"].astype(np.int64, copy=False)
        moves["log_prob"] = moves["log_prob"].astype(np.float32, copy=False)
        moves["game"] = moves["game"].astype(np.int64, copy=False)
    else:
        moves = {
            "obs": np.empty((0, ce.OBS_SIZE), np.uint8),
            "mask": np.empty((0, ce.MASK_SIZE), np.uint8),
            "types": np.empty(0, np.int64), "args": np.empty(0, np.int64),
            "log_prob": np.empty(0, np.float32), "game": np.empty(0, np.int64),
            "trajectory": np.empty(0, np.int64)}

    return Episodes(**moves, seat=seat, won=trajectory_won[first], capped=capped,
                    vp=trajectory_vp[first], turns=turns, decisions=decisions,
                    seconds=time.perf_counter() - start, trajectory_game=trajectory_game,
                    trajectory_seat=trajectory_seat, trajectory_won=trajectory_won,
                    trajectory_vp=trajectory_vp)
