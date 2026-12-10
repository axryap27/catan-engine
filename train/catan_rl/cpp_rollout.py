"""Playing a batch of games in C++: the whole game loop (engine, belief tracking, encoding, the
network, sampling, the bots) runs in ce.rollout, on several threads, and comes back as the same
Episodes that rollout.play_lineup gives.

Why: in the Python loop (rollout.py) the engine is a small part of the time; the rest is Python
and torch overhead around the network call and the per-step numpy, paid at every step of every
game. In C++ each worker thread plays whole games, one after another, with nothing in between.
config.rollout = "cpp" (trainer.py, `--rollout cpp`) trains this way.

The same games, played differently:

    who plays       the same lineups (rollout.py's controller ids: 0 the learner, k >= 1 another
                    network, GREEDY, RANDOM), the same boards (game i on board seed
                    first_seed + i), the same chance, the same greedy bot, the same random bot
                    (a uniformly random legal type, then argument), and the same move
                    distribution (actions.py's) for the networks
    the network     the MLP (policy.PolicyNet, actor_critic.ActorCriticNet) or the tiles network
                    (tiles.TileNet, TileActorCriticNet), exported with export.to_cpp: a copy of
                    the weights at that moment (ce.MlpNet or ce.TileNet; one rollout may mix
                    them)
    randomness      the networks' sampling and the random bot draw from the engine's counter-
                    based generator keyed by (seed, game, decision number), not from torch
                    generators: one `seed` per batch, nothing to save for an exact resume, and
                    the result is the same for any number of threads. (So the moves differ from
                    the Python loop's, game for game: the same distribution, other draws.)
    games           each game is played from its first move to its last: no slots to keep
                    running, no restarts
    move order      game by game, each game's moves in play order (Episodes: only each
                    trajectory's own order matters)

The recorded log-probabilities are computed in C++ from the C++ forward pass; they agree with
actions.log_prob_entropy under the same weights in torch to about 1e-6, so PPO's first ratio
is 1 to that precision. (For either network: infer/'s forward passes match torch's to float
rounding.)
"""

import time
from typing import Sequence

import numpy as np

from catan_rl import rollout
from catan_rl.engine import ce
from catan_rl.rollout import Episodes


def play_lineup(nets: Sequence["ce.Network"], lineup: np.ndarray, first_seed: int = 1,
                standard_board: bool = False, seed: int = 0, threads: int = 1,
                record: bool = False) -> Episodes:
    """rollout.play_lineup in C++: plays len(lineup) complete games, seat s of game i played by
    controller lineup[i, s]: RANDOM, GREEDY or nets[k] (a ce.MlpNet or ce.TileNet, e.g.
    export.to_cpp(net)).
    nets[0] is the learner: each of its seats is scored, as a trajectory of its own.

    record=True keeps every move the learner made, game by game, each game's in play order.
    `seed` drives every sampled move (see the module docstring); the result does not depend on
    `threads`. The same arguments give the same result. ValueError as rollout.play_lineup (no
    nets, a bad lineup, a game without a learner seat), or for threads < 1."""
    lineup = rollout.check_lineup(lineup, len(nets))
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise ValueError(f"threads must be an integer of at least 1, got {threads!r}")
    start = time.perf_counter()
    trajectories = rollout.lineup_trajectories(lineup)
    out = ce.rollout(list(nets), lineup, first_seed=first_seed, standard_board=standard_board,
                     seed=seed, threads=threads, record=record)
    winner = out["winner"].astype(np.int64)  # -1: the turn cap ended the game
    vp = out["vp"]
    traj_game, traj_seat, first = trajectories.game, trajectories.seat, trajectories.first
    trajectory_won = winner[traj_game] == traj_seat
    trajectory_vp = vp[traj_game, traj_seat]
    return Episodes(
        obs=out["obs"], mask=out["mask"], types=out["types"], args=out["args"],
        log_prob=out["log_prob"], game=out["game"],
        seat=traj_seat[first], won=trajectory_won[first], capped=winner == -1,
        vp=trajectory_vp[first], turns=out["turns"], decisions=int(out["decisions"]),
        seconds=time.perf_counter() - start,
        trajectory=trajectories.index[out["game"], out["seat"]],
        trajectory_game=traj_game, trajectory_seat=traj_seat, trajectory_won=trajectory_won,
        trajectory_vp=trajectory_vp)


def play(net: "ce.Network", opponent: str = "random", games: int = 64, first_seed: int = 1,
         standard_board: bool = False, seed: int = 0, threads: int = 1,
         record: bool = False) -> Episodes:
    """rollout.play in C++: the net in seat i % 4 of game i, `opponent` ("random", "greedy" or
    "self") in the other three; play_lineup([net], rollout.opponent_lineup(opponent, games),
    ...). ValueError for an unknown opponent or games < 1."""
    if games < 1:
        raise ValueError(f"games must be at least 1, got {games}")
    return play_lineup([net], rollout.opponent_lineup(opponent, games), first_seed,
                       standard_board, seed, threads, record)
