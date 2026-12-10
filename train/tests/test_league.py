"""Tests for the league (stage 6): league.py, rollout.play_lineup and Episodes' trajectories, the
algorithms' grouping by trajectory, and the Trainer and CLI with opponent "league", written from
the contracts. Tiny nets and few games, so it stays fast.

The Trainer tests run REINFORCE (no lab steps needed), except the ones that compare every
algorithm, which need every lab step through stage 4 (STAGE4.all_steps).
"""

import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ac_helpers import assert_same_optimizer, assert_same_weights, read_metrics, untimed
from catan_rl import actor_critic, gae, league, ppo, reinforce
from catan_rl import trainer as base
from catan_rl.actor_critic import final_move_rewards
from catan_rl.engine import ce
from catan_rl.evaluate import MatchResult
from catan_rl.policy import Agent, PolicyNet
from catan_rl.rollout import GREEDY, RANDOM, Episodes, opponent_lineup, play, play_lineup
from catan_rl.trainer import game_rewards
from lab_steps import STAGE4
from test_rollout import StandIn, assert_same_episodes, stand_in_move

needs_stage4 = STAGE4.all_steps
CLI = Path(__file__).resolve().parents[1] / "train.py"
LEAGUE_KEYS = {"trajectories", "pool", "snapshots", "greedy_seats", "past_seats", "random_seats"}
LEAGUE_EVAL_KEYS = {"eval_random_win_rate", "eval_past_win_rate", "eval_past_update"}


def gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def make_net(seed: int = 0, **kwargs) -> PolicyNet:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return PolicyNet(**kwargs)


def league_config(**changes) -> base.Config:
    return base.Config(opponent="league", **changes)


def new_dir(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    assert not path.exists()
    return path


# ---- Config ------------------------------------------------------------------------------------

@pytest.mark.parametrize("name,value", [
    ("learner_seats", 0), ("learner_seats", 5), ("learner_seats", 2.0), ("learner_seats", True),
    ("max_past", 0), ("max_past", league.MAX_PAST + 1), ("max_past", 1.5)])
def test_check_rejects_out_of_range_league_ints(name, value):
    with pytest.raises(ValueError) as exc:
        base.Config(**{name: value}).check()
    assert name in str(exc.value)


@pytest.mark.parametrize("name,value", [
    ("learner_seats", 1), ("learner_seats", 4), ("max_past", 1), ("max_past", league.MAX_PAST)])
def test_check_accepts_league_ints_in_range(name, value):
    base.Config(**{name: value}).check()


def test_check_rejects_all_zero_league_weights():
    with pytest.raises(ValueError) as exc:
        base.Config(league_greedy=0, league_past=0.0, league_random=0).check()
    assert "league_greedy" in str(exc.value)
    for name in ("league_greedy", "league_past", "league_random"):
        base.Config(**{"league_greedy": 0, "league_past": 0, "league_random": 0,
                       name: 1e-6}).check()


@pytest.mark.parametrize("config_type", [reinforce.Config, actor_critic.Config, gae.Config,
                                         ppo.Config])
def test_every_algorithm_has_the_league(config_type):
    config = config_type(opponent="league")
    config.check()
    assert "league" in base.OPPONENTS
    assert (config.learner_seats, config.league_greedy, config.league_past,
            config.league_random, config.snapshot_every, config.max_past) == (1, 0.5, 0.5, 0.0,
                                                                              10, 3)


# ---- draw_lineups --------------------------------------------------------------------------------

POOL = [10, 20, 30, 40, 50, 60]


def test_lineups_are_a_function_of_seed_update_and_pool():
    config = league_config(games_per_update=32)
    a = league.draw_lineups(config, 7, POOL)
    b = league.draw_lineups(config, 7, list(POOL))
    assert np.array_equal(a.lineup, b.lineup) and a.snapshots == b.snapshots
    assert not np.array_equal(a.lineup, league.draw_lineups(config, 8, POOL).lineup)
    other_seed = dataclasses.replace(config, seed=1)
    assert not np.array_equal(a.lineup, league.draw_lineups(other_seed, 7, POOL).lineup)


def test_lineups_draw_nothing_from_global_generators():
    torch_state = torch.random.get_rng_state()
    np_state = np.random.get_state()
    league.draw_lineups(league_config(games_per_update=16), 3, POOL)
    assert torch.equal(torch_state, torch.random.get_rng_state())
    after = np.random.get_state()
    assert np_state[0] == after[0] and np.array_equal(np_state[1], after[1])


def test_seeds_are_distinct():
    seeds = {league.lineup_seed(s, u) for s in range(3) for u in range(100)}
    seeds |= {league.past_agent_seed(s, u, k) for s in range(3) for u in range(100)
              for k in range(league.MAX_PAST)}
    assert len(seeds) == 3 * 100 * (1 + league.MAX_PAST)


@pytest.mark.parametrize("learner_seats", [1, 2, 3, 4])
def test_lineup_shape_ids_and_learner_seats(learner_seats):
    config = league_config(games_per_update=40, learner_seats=learner_seats,
                           league_random=0.3)
    lineups = league.draw_lineups(config, 5, POOL)
    lineup = lineups.lineup
    assert lineup.shape == (40, 4) and lineup.dtype == np.int64
    ids = {GREEDY, RANDOM, *range(len(lineups.snapshots) + 1)}
    assert set(np.unique(lineup).tolist()) <= ids
    assert np.all((lineup == 0).sum(axis=1) == learner_seats)
    assert np.all(lineup[np.arange(40), np.arange(40) % 4] == 0), "seat i % 4 is a learner seat"
    # Every past network in the batch plays at least one seat, and they are numbered 1.. .
    assert set(lineup[lineup >= 1].tolist()) == set(range(1, len(lineups.snapshots) + 1))


@pytest.mark.parametrize("learner_seats", [1, 2, 3])
def test_learner_seats_rotate_over_every_seat(learner_seats):
    games = 4000
    lineup = league.draw_lineups(league_config(games_per_update=games,
                                               learner_seats=learner_seats), 0, []).lineup
    share = (lineup == 0).mean(axis=0)  # how often each seat is a learner seat
    np.testing.assert_allclose(share, learner_seats / 4, atol=0.03)
    if learner_seats == 2:
        # The second learner seat is any of the other three, about equally often.
        offset = [(int(np.flatnonzero(row == 0)[np.flatnonzero(row == 0) != i % 4][0]) - i) % 4
                  for i, row in enumerate(lineup)]
        np.testing.assert_allclose(np.bincount(offset, minlength=4)[1:] / games, 1 / 3, atol=0.03)


def test_other_seats_follow_the_weights():
    lineup = league.draw_lineups(league_config(games_per_update=4000, league_greedy=0.6,
                                               league_past=0.3, league_random=0.1),
                                 3, POOL).lineup
    others = lineup[lineup != 0]
    shares = [(others == GREEDY).mean(), (others >= 1).mean(), (others == RANDOM).mean()]
    np.testing.assert_allclose(shares, [0.6, 0.3, 0.1], atol=0.02)
    only_greedy = league.draw_lineups(league_config(games_per_update=200, league_greedy=1,
                                                    league_past=0), 3, POOL)
    assert set(only_greedy.lineup[only_greedy.lineup != 0].tolist()) == {GREEDY}
    assert only_greedy.snapshots == ()  # no past seat: no past network to load


def test_snapshots_come_from_the_newest_window_and_at_most_max_past():
    pool = list(range(10, 210, 10))  # 20 snapshots
    config = league_config(games_per_update=64, pool_window=5, max_past=3)
    seen = set()
    for update in range(200, 260):
        lineups = league.draw_lineups(config, update, pool)
        snapshots = lineups.snapshots
        assert 1 <= len(snapshots) <= 3
        assert list(snapshots) == sorted(set(snapshots)), "distinct, oldest first"
        assert set(snapshots) <= set(pool[-5:])
        seen |= set(snapshots)
    assert seen == set(pool[-5:]), "every snapshot in the window gets drawn"
    # Fewer snapshots than max_past: all of them play.
    assert league.draw_lineups(config, 0, [10, 20]).snapshots == (10, 20)


def test_each_past_seat_plays_a_batch_snapshot_uniformly():
    config = league_config(games_per_update=4000, league_greedy=0, league_past=1, max_past=3,
                           pool_window=3)
    lineups = league.draw_lineups(config, 5, [1, 2, 3, 4])
    assert lineups.snapshots == (2, 3, 4)
    counts = np.bincount(lineups.lineup[lineups.lineup >= 1], minlength=4)[1:]
    np.testing.assert_allclose(counts / counts.sum(), 1 / 3, atol=0.02)


def test_empty_pool_plays_the_frozen_current_net():
    lineups = league.draw_lineups(league_config(games_per_update=16), 0, [])
    assert lineups.snapshots == (None,)
    assert set(lineups.lineup[lineups.lineup >= 1].tolist()) == {1}


# ---- play_lineup ---------------------------------------------------------------------------------

def test_opponent_lineup():
    for opponent, other in (("random", RANDOM), ("greedy", GREEDY), ("self", 0)):
        lineup = opponent_lineup(opponent, 6)
        assert lineup.dtype == np.int64 and lineup.shape == (6, 4)
        for i in range(6):
            assert lineup[i, i % 4] == 0
            assert all(lineup[i, s] == other for s in range(4) if s != i % 4)
    with pytest.raises(ValueError):
        opponent_lineup("league", 4)


@pytest.mark.parametrize("agents,lineup", [
    (0, np.zeros((2, 4), np.int64)),            # no agents
    (1, np.zeros(4, np.int64)),                 # not 2-D
    (1, np.zeros((2, 3), np.int64)),            # not 4 seats
    (1, np.zeros((0, 4), np.int64)),            # no games
    (1, np.zeros((2, 4), np.float64)),          # not integers
    (1, np.array([[0, 1, -1, -2]] * 2)),        # agent 1 doesn't exist
    (2, np.array([[0, 1, -3, -2]] * 2)),        # no such bot
    (2, np.array([[0, 1, 1, -2], [1, 1, -1, -2]])),  # slot 1 has no learner seat
])
def test_play_lineup_rejects_bad_lineups(agents, lineup):
    with pytest.raises(ValueError):
        play_lineup([StandIn() for _ in range(agents)], lineup, generator=gen(0))


@pytest.mark.parametrize("opponent,games,record", [("greedy", 6, True), ("random", 3, True),
                                                   ("self", 3, False)])
def test_play_is_play_lineup_with_opponent_lineup(opponent, games, record):
    a = play(StandIn(), opponent, games, first_seed=55, generator=gen(1), record=record)
    b = play_lineup([StandIn()], opponent_lineup(opponent, games), first_seed=55,
                    generator=gen(1), record=record)
    assert_same_episodes(a, b)


def test_one_learner_seat_trajectories_are_the_games():
    ep = play(StandIn(), "greedy", 6, first_seed=3, generator=gen(0), record=True)
    assert ep.trajectories == ep.games == 6
    assert np.array_equal(ep.trajectory, ep.game)
    assert np.array_equal(ep.trajectory_game, np.arange(6))
    for name in ("seat", "won", "vp"):
        x, y = getattr(ep, f"trajectory_{name}"), getattr(ep, name)
        assert x.dtype == y.dtype and np.array_equal(x, y), name


def test_hand_built_episodes_default_to_one_trajectory_per_game():
    game = np.array([0, 1, 1, 0], np.int64)
    ep = Episodes(obs=np.zeros((4, ce.OBS_SIZE), np.uint8),
                  mask=np.zeros((4, ce.MASK_SIZE), np.uint8), types=np.zeros(4, np.int64),
                  args=np.zeros(4, np.int64), log_prob=np.zeros(4, np.float32), game=game,
                  seat=np.array([0, 1]), won=np.array([True, False]),
                  capped=np.zeros(2, bool), vp=np.array([10, 3]), turns=np.array([80, 80]),
                  decisions=4, seconds=0.1)
    assert ep.trajectories == 2 and np.array_equal(ep.trajectory, game)
    assert np.array_equal(ep.trajectory_game, [0, 1]) and ep.trajectory_game.dtype == np.int64
    assert np.array_equal(ep.trajectory_won, [True, False])
    assert np.array_equal(ep.trajectory_vp, [10, 3])
    assert np.array_equal(ep.trajectory_seat, [0, 1])


class WatchedVecGames:
    """A VecGames that remembers, for the step in progress, what every controller of `lineup`
    should be shown: the rows whose seat to act it plays, in slots still being counted."""

    def __init__(self, real, lineup, *args):
        self.env = real(*args)
        self.lineup = lineup
        self.finished = np.zeros(len(lineup), bool)
        self.steps = 0
        self.greedy_steps: list[int] = []

    def observe(self):
        obs, mask, decider = self.env.observe()
        self.steps += 1
        self.obs, self.controller = obs.copy(), self.lineup[np.arange(len(obs)), decider]
        self.controller[self.finished] = RANDOM
        return obs, mask, decider

    def rows(self, k: int) -> np.ndarray:
        return np.flatnonzero(self.controller == k)

    def greedy_actions(self):
        self.greedy_steps.append(self.steps)
        return self.env.greedy_actions()

    def step(self, types, args):
        out = self.env.step(types, args)
        self.finished |= out[0]
        return out


class Watcher(StandIn):
    """A StandIn that checks it is called at most once per step, on exactly its rows."""

    def __init__(self, k: int, envs: list):
        super().__init__()
        self.k, self.envs, self.steps = k, envs, []

    def act(self, obs, mask):
        env = self.envs[-1]
        assert env.steps not in self.steps, f"agent {self.k} called twice in one step"
        self.steps.append(env.steps)
        assert np.array_equal(obs, env.obs[env.rows(self.k)]), f"agent {self.k}: wrong rows"
        return super().act(obs, mask)


def test_each_controller_runs_once_per_step_on_just_its_rows(monkeypatch):
    lineup = np.array([[0, 1, GREEDY, 2], [RANDOM, 0, 0, 1], [2, GREEDY, 0, RANDOM],
                       [1, 2, GREEDY, 0], [0, 0, 0, 0]], np.int64)
    envs: list = []
    real = ce.VecGames

    def make(*args):
        envs.append(WatchedVecGames(real, lineup, *args))
        return envs[-1]

    monkeypatch.setattr(ce, "VecGames", make)
    agents = [Watcher(k, envs) for k in range(3)]
    ep = play_lineup(agents, lineup, first_seed=21, generator=gen(2), record=True)
    env = envs[-1]
    assert all(agent.steps for agent in agents)
    assert len(env.greedy_steps) == len(set(env.greedy_steps)), "greedy twice in one step"
    # Only the learner's moves are recorded, all of them, in the order played.
    learner = agents[0].stacked()
    assert ep.moves == ep.decisions == len(learner["types"])
    for name in ("obs", "mask", "types", "args"):
        assert np.array_equal(getattr(ep, name), learner[name]), name


def replay(ep: Episodes, lineup: np.ndarray, first_seed: int) -> None:
    """Replays every slot through ce.Game: the learner's seats from its recorded moves, each by
    its own trajectory (which must show exactly the observations met), agent k >= 1 as
    stand_in_move and GREEDY as greedy_action. Checks every trajectory's and game's result."""
    for i in range(len(lineup)):
        mine = np.flatnonzero(ep.trajectory_game == i)
        seats = ep.trajectory_seat[mine]
        assert sorted(seats.tolist()) == np.flatnonzero(lineup[i] == 0).tolist()
        in_order = [(i + j) % 4 for j in range(4) if lineup[i, (i + j) % 4] == 0]
        assert seats.tolist() == in_order, "a game's trajectories: turn order from seat i % 4"
        moves = {int(s): iter(np.flatnonzero(ep.trajectory == t)) for t, s in zip(mine, seats)}
        g = ce.Game(first_seed + i)
        while not g.done:
            seat = g.decider
            who = lineup[i, seat]
            if who == 0:
                m = next(moves[seat], None)
                assert m is not None, f"slot {i} seat {seat}: fewer moves recorded than made"
                assert ep.game[m] == i
                assert np.array_equal(ep.obs[m], g.observation()), f"slot {i} seat {seat}"
                g.step(int(ep.types[m]), int(ep.args[m]))
            elif who == GREEDY:
                g.step(*g.greedy_action())
            else:
                t, a, _ = stand_in_move(g.observation(), g.mask())
                g.step(t, a)
        for seat in moves:
            assert next(moves[seat], None) is None, f"slot {i} seat {seat}: extra moves"
        for t, s in zip(mine, seats.tolist()):
            assert ep.trajectory_won[t] == (g.winner == s)
            assert ep.trajectory_vp[t] == g.vp[s]
        assert ep.capped[i] == (g.winner is None) and ep.turns[i] == g.turn
        assert ep.seat[i] == seats[0] and ep.won[i] == ep.trajectory_won[mine[0]]
        assert ep.vp[i] == ep.trajectory_vp[mine[0]]


def test_trajectories_replay_with_several_learner_seats():
    lineup = np.array([[0, GREEDY, 0, 1], [1, 0, GREEDY, 0], [0, 1, GREEDY, 0],
                       [GREEDY, 0, 1, 0]], np.int64)
    learner = Agent(make_net(4, hidden=16, layers=1), generator=gen(7))
    ep = play_lineup([learner, StandIn()], lineup, first_seed=900, generator=gen(3),
                     record=True)
    assert ep.trajectories == 8 and ep.moves == ep.decisions
    replay(ep, lineup, 900)


@pytest.fixture(scope="module")
def four_seats():
    """Two games with the learner (a sampling network) in every seat, recorded."""
    lineup = np.zeros((2, 4), np.int64)
    learner = Agent(make_net(5, hidden=16, layers=1), generator=gen(8))
    return play_lineup([learner], lineup, first_seed=40, generator=gen(4), record=True), lineup


def test_four_learner_seats_record_four_trajectories_per_game(four_seats):
    ep, lineup = four_seats
    assert ep.games == 2 and ep.trajectories == 8
    assert np.array_equal(ep.trajectory_game, [0, 0, 0, 0, 1, 1, 1, 1])
    assert np.array_equal(ep.trajectory_seat, [0, 1, 2, 3, 1, 2, 3, 0])
    for i in range(2):  # one winner per game, unless the turn cap ended it
        assert ep.trajectory_won[ep.trajectory_game == i].sum() == (0 if ep.capped[i] else 1)
    replay(ep, lineup, 40)


def test_each_trajectory_is_rewarded_by_its_own_seat(four_seats):
    ep, _ = four_seats
    np.testing.assert_array_equal(game_rewards(ep, "win"), ep.trajectory_won.astype(np.float32))
    np.testing.assert_allclose(game_rewards(ep, "vp"), np.minimum(ep.trajectory_vp / 10, 1))
    rewards = np.arange(1, 9, dtype=np.float32)
    final = final_move_rewards(ep, rewards)
    for t in range(8):
        rows = np.flatnonzero(ep.trajectory == t)
        assert final[rows[-1]] == rewards[t] and not final[rows[:-1]].any()
    adv = reinforce.move_advantages(ep, rewards, "none")
    np.testing.assert_array_equal(adv, rewards[ep.trajectory])


# ---- the algorithms group by trajectory ----------------------------------------------------------

@pytest.fixture(scope="module")
def two_seat_episodes(positions):
    """Hand-made Episodes: 2 games, 2 trajectories each, their moves interleaved, at real
    positions (a random legal move each)."""
    rng = np.random.default_rng(1)
    trajectory = np.array([0, 1, 2, 0, 3, 2, 1, 3, 0, 2, 1, 3, 3, 0], np.int64)
    M = len(trajectory)
    idx = rng.choice(len(positions), M, replace=False)
    moves = [positions.legal[i][rng.integers(len(positions.legal[i]))] for i in idx]
    trajectory_game = np.array([0, 0, 1, 1], np.int64)
    return Episodes(
        obs=positions.obs[idx], mask=positions.mask[idx],
        types=np.array([m[0] for m in moves], np.int64),
        args=np.array([m[1] for m in moves], np.int64),
        log_prob=np.full(M, -1.0, np.float32), game=trajectory_game[trajectory],
        seat=np.array([0, 1], np.int64), won=np.array([True, False]),
        capped=np.zeros(2, bool), vp=np.array([10, 7], np.int64),
        turns=np.array([80, 90], np.int64), decisions=M, seconds=0.1,
        trajectory=trajectory, trajectory_game=trajectory_game,
        trajectory_seat=np.array([0, 2, 1, 3], np.int64),
        trajectory_won=np.array([True, False, False, False]),
        trajectory_vp=np.array([10, 4, 7, 9], np.int64))


@pytest.fixture
def grouping_spy(monkeypatch):
    """Records the grouping (game, games) every call to discounted_returns and gae_advantages
    gets."""
    calls = []
    for module, name in ((actor_critic, "discounted_returns"), (gae, "gae_advantages")):
        real = getattr(module, name)

        def spy(rewards, *rest, _real=real, _name=name):
            game, games = rest[-4:-2] if _name == "gae_advantages" else rest[:2]
            calls.append((_name, np.array(game), games))
            return _real(rewards, *rest)

        monkeypatch.setattr(module, name, spy)
    return calls


@needs_stage4
@pytest.mark.parametrize("algorithm", [actor_critic, gae, ppo])
def test_algorithms_group_by_trajectory(tmp_path, two_seat_episodes, grouping_spy, algorithm):
    ep = two_seat_episodes
    trainer = algorithm.Trainer(algorithm.Config(hidden=16, layers=1, reward="vp", gamma=0.9),
                                tmp_path)
    stats = trainer.optimize(ep)
    assert grouping_spy, "no returns or advantages computed"
    for name, game, games in grouping_spy:
        assert np.array_equal(game, ep.trajectory) and games == 4, name
    assert stats["reward"] == pytest.approx(np.mean(np.minimum(ep.trajectory_vp / 10, 1)))


@needs_stage4
def test_returns_are_per_trajectory(two_seat_episodes):
    """Each trajectory's moves get its own return, as if it were a game of its own."""
    ep = two_seat_episodes
    rewards = final_move_rewards(ep, game_rewards(ep, "win"))
    returns = actor_critic.discounted_returns(rewards, ep.trajectory, ep.trajectories, 0.5)
    for t in range(4):
        rows = np.flatnonzero(ep.trajectory == t)
        alone = actor_critic.discounted_returns(rewards[rows], np.zeros(len(rows), np.int64), 1,
                                                0.5)
        np.testing.assert_array_equal(returns[rows], alone)
    assert returns[ep.trajectory == 0].max() > 0 and not returns[ep.trajectory != 0].any()


# ---- the Trainer: one learner seat is exactly the bots it plays ---------------------------------

def bot_league(config: base.Config, bot: str) -> base.Config:
    """config, but a league whose every other seat is `bot` and one learner seat."""
    weights = {"greedy": (1, 0, 0), "random": (0, 0, 1)}[bot]
    return dataclasses.replace(config, opponent="league", learner_seats=1,
                               league_greedy=weights[0], league_past=weights[1],
                               league_random=weights[2], snapshot_every=1)


def assert_league_equals_bots(algorithm, config, bot, tmp_path):
    plain = algorithm.Trainer(dataclasses.replace(config, opponent=bot), tmp_path / "plain")
    leagued = algorithm.Trainer(bot_league(config, bot), tmp_path / "league")
    for _ in range(2):
        a, b = plain.step(), leagued.step()
        assert b[f"{bot}_seats"] == 3 * config.games_per_update
        assert untimed(a) == {k: v for k, v in untimed(b).items() if k not in LEAGUE_KEYS}
    assert_same_weights(plain.net, leagued.net)
    assert_same_optimizer(plain.optimizer, leagued.optimizer)
    assert torch.equal(plain.agent_gen.get_state(), leagued.agent_gen.get_state())
    assert torch.equal(plain.bot_gen.get_state(), leagued.bot_gen.get_state())


@pytest.mark.parametrize("bot", ["greedy", "random"])
def test_reinforce_league_of_one_bot_is_that_opponent(tmp_path, bot):
    """A league with one learner seat and the other seats all `bot` plays exactly play()'s
    games against `bot`, and so trains bit for bit the same."""
    games = 4 if bot == "greedy" else 2
    config = reinforce.Config(games_per_update=games, hidden=16, layers=1, reward="vp", seed=3,
                              lr=1e-2)
    assert_league_equals_bots(reinforce, config, bot, tmp_path)


@needs_stage4
@pytest.mark.parametrize("algorithm", [actor_critic, gae, ppo])
def test_every_algorithm_league_of_greedy_bots_is_opponent_greedy(tmp_path, algorithm):
    config = algorithm.Config(games_per_update=4, hidden=16, layers=1, reward="vp", seed=4,
                              lr=3e-3)
    assert_league_equals_bots(algorithm, config, "greedy", tmp_path)


# ---- the Trainer: self-play, the pool and resuming -----------------------------------------------

# Mostly greedy bots (short games); a snapshot every update, so the pool fills at once.
TINY = reinforce.Config(updates=4, games_per_update=4, eval_games=4, eval_every=2, hidden=16,
                        layers=1, opponent="league", reward="vp", seed=11, lr=1e-2,
                        minibatch=512, learner_seats=2, league_greedy=0.6, league_past=0.4,
                        snapshot_every=1, pool_window=3, max_past=2, eval_past_offset=2)


@pytest.fixture(scope="module")
def straight(tmp_path_factory):
    """TINY run in one go: its directory, its metrics lines and its trainer."""
    run_dir = tmp_path_factory.mktemp("league") / "straight"
    trainer = reinforce.Trainer(TINY, run_dir)
    trainer.run(log=None)
    return run_dir, read_metrics(run_dir), trainer


def snapshot_bytes(run_dir: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted((run_dir / "pool").glob("*.pt"))}


def test_run_writes_the_pool_and_its_manifest(straight):
    run_dir, _, trainer = straight
    assert trainer.pool == [1, 2, 3, 4]
    names = sorted(p.name for p in (run_dir / "pool").iterdir())
    assert names == [f"update_{u:06d}.pt" for u in (1, 2, 3, 4)]
    checkpoint = torch.load(run_dir / "checkpoint.pt", weights_only=True)
    assert checkpoint["pool"] == [1, 2, 3, 4]
    final = league.load_snapshot(run_dir / "pool", 4)
    assert final.keys() == trainer.net.state_dict().keys()
    for k, v in trainer.net.state_dict().items():
        assert torch.equal(final[k], v), k


def test_snapshots_hold_the_weights_after_their_update(tmp_path):
    config = dataclasses.replace(TINY, snapshot_every=2)
    trainer = reinforce.Trainer(config, tmp_path)
    for update in range(1, 5):
        trainer.step()
        if update % 2:
            assert not league.snapshot_path(tmp_path / "pool", update).exists()
            continue
        saved = torch.load(league.snapshot_path(tmp_path / "pool", update), weights_only=True)
        for k, v in trainer.net.state_dict().items():
            assert torch.equal(saved[k], v), (update, k)
    assert trainer.pool == [2, 4]


def test_league_metrics_lines(straight):
    _, lines, _ = straight
    assert [x["update"] for x in lines] == [0, 1, 2, 3, 4]
    for x in lines[1:]:
        assert LEAGUE_KEYS <= set(x)
        assert x["trajectories"] == 2 * TINY.games_per_update
        assert x["greedy_seats"] + x["past_seats"] + x["random_seats"] == 2 * TINY.games_per_update
        assert x["random_seats"] == 0
        assert len(x["snapshots"]) <= TINY.max_past
    assert [x["pool"] for x in lines[1:]] == [0, 1, 2, 3]
    assert lines[1]["snapshots"] == [None]  # an empty pool: the frozen current net
    assert all(set(x["snapshots"]) <= {1, 2, 3} for x in lines[2:])


def test_league_eval_metrics(straight):
    _, lines, _ = straight
    evals = [x for x in lines if "eval_win_rate" in x]
    assert [x["update"] for x in evals] == [0, 2, 4]
    for x in evals:
        assert LEAGUE_EVAL_KEYS <= set(x)
        assert 0 <= x["eval_random_win_rate"] <= 1
    # The snapshot eval_past_offset (2) updates old exists only at update 4.
    assert [x["eval_past_update"] for x in evals] == [None, None, 2]
    assert evals[0]["eval_past_win_rate"] is None and evals[1]["eval_past_win_rate"] is None
    assert 0 <= evals[2]["eval_past_win_rate"] <= 1


def test_non_league_runs_have_no_league_metrics(tmp_path):
    config = dataclasses.replace(TINY, opponent="greedy", updates=1)
    reinforce.Trainer(config, tmp_path).run(log=None)
    for x in read_metrics(tmp_path):
        assert not (set(x) & (LEAGUE_KEYS | LEAGUE_EVAL_KEYS))
    assert not (tmp_path / "pool").exists()
    assert torch.load(tmp_path / "checkpoint.pt", weights_only=True)["pool"] == []


def test_league_evaluates_against_greedy_random_and_the_past(tmp_path, monkeypatch):
    calls = []
    real = base.play_match

    def spy(agent, opponent, **kwargs):
        calls.append((opponent, kwargs))
        return real(agent, opponent, **kwargs)

    monkeypatch.setattr(base, "play_match", spy)
    trainer = reinforce.Trainer(dataclasses.replace(TINY, eval_past_offset=1), tmp_path)
    assert trainer.evaluate_past() is None  # no snapshots yet
    trainer.step()
    assert trainer.evaluate_past() is None  # snapshot 1 is not 1 update old yet
    trainer.step()
    result = trainer.evaluate()
    assert result.opponent == "greedy" and result.games == TINY.eval_games
    assert trainer.evaluate("random").opponent == "random"
    assert [c[0] for c in calls] == ["greedy", "random"]
    assert all(c[1]["games"] == TINY.eval_games for c in calls)
    past, snapshot = trainer.evaluate_past()
    assert snapshot == 1 and isinstance(past, MatchResult)
    assert past.games == TINY.eval_games and past.opponent == "update 1"
    again, _ = trainer.evaluate_past()
    assert dataclasses.replace(past, seconds=0) == dataclasses.replace(again, seconds=0)


def test_evaluating_does_not_change_training(tmp_path):
    config = dataclasses.replace(TINY, eval_past_offset=1)
    a = reinforce.Trainer(config, tmp_path / "a")
    b = reinforce.Trainer(config, tmp_path / "b")
    a.step(), b.step()
    a.evaluate(), a.evaluate("random"), a.evaluate_past()
    assert untimed(a.step()) == untimed(b.step())
    assert_same_weights(a.net, b.net)


@pytest.mark.parametrize("stop", [1, 2, 3])
def test_stop_and_resume_equals_never_stopping(straight, tmp_path, stop):
    run_dir, lines, trainer = straight
    resumed = new_dir(tmp_path, "resumed")
    reinforce.Trainer(dataclasses.replace(TINY, updates=stop), resumed).run(log=None)
    more = reinforce.Trainer(TINY, resumed)
    assert more.pool == list(range(1, stop + 1))
    more.run(log=None)
    assert_same_weights(trainer.net, more.net)
    assert_same_optimizer(trainer.optimizer, more.optimizer)
    got = [untimed(x) for x in read_metrics(resumed)]
    assert [x["update"] for x in got] == [x["update"] for x in lines]
    for g, w in zip(got, lines):
        if g["update"] == stop and stop % TINY.eval_every:
            # The stopped run evaluated after its last update; the straight one didn't.
            g = {k: v for k, v in g.items() if not k.startswith("eval_")}
        assert g == untimed(w), f"update {g['update']}"
    assert snapshot_bytes(resumed).keys() == snapshot_bytes(run_dir).keys()
    for name, data in snapshot_bytes(run_dir).items():
        saved, again = (torch.load(league.snapshot_path(d / "pool", int(name[7:13])),
                                   weights_only=True) for d in (run_dir, resumed))
        for k in saved:
            assert torch.equal(saved[k], again[k]), (name, k)


def test_a_crash_between_snapshot_and_checkpoint_is_harmless(straight, tmp_path):
    """Snapshots written after the last checkpoint are dropped on resume, and the resumed run
    equals one that never stopped."""
    _, lines, trainer = straight
    crashed = new_dir(tmp_path, "crashed")
    reinforce.Trainer(dataclasses.replace(TINY, updates=2), crashed).run(log=None)
    dying = reinforce.Trainer(TINY, crashed)
    dying.step()  # writes snapshot 3 (and no checkpoint): then the run "dies"
    assert league.snapshot_path(crashed / "pool", 3).exists()
    resumed = reinforce.Trainer(TINY, crashed)
    assert resumed.pool == [1, 2] and resumed.update == 2
    assert not league.snapshot_path(crashed / "pool", 3).exists()
    resumed.run(log=None)
    assert_same_weights(trainer.net, resumed.net)
    assert [untimed(x) for x in read_metrics(crashed)] == [untimed(x) for x in lines]


def test_a_missing_snapshot_is_an_error(tmp_path):
    reinforce.Trainer(dataclasses.replace(TINY, updates=2), tmp_path).run(log=None)
    league.snapshot_path(tmp_path / "pool", 1).unlink()
    with pytest.raises(ValueError, match="missing"):
        reinforce.Trainer(TINY, tmp_path)


def test_past_networks_are_loaded_from_the_pool_and_at_most_max_past(tmp_path, monkeypatch):
    seen = []
    real = base.play_lineup

    def spy(agents, lineup, **kwargs):
        seen.append(([copy_weights(a.net) for a in agents], lineup.copy()))
        return real(agents, lineup, **kwargs)

    monkeypatch.setattr(base, "play_lineup", spy)
    config = dataclasses.replace(TINY, league_past=1, league_greedy=0.3, max_past=2,
                                 games_per_update=6)
    trainer = reinforce.Trainer(config, tmp_path)
    for _ in range(4):
        before = copy_weights(trainer.net)
        snapshots = trainer.step()["snapshots"]
        nets, lineup = seen[-1]
        assert len(nets) == 1 + len(snapshots) <= 1 + config.max_past
        assert_same_state(nets[0], before)  # the learner: the current weights
        for net, snapshot in zip(nets[1:], snapshots):
            want = before if snapshot is None else league.load_snapshot(tmp_path / "pool",
                                                                         snapshot)
            assert_same_state(net, want)


def copy_weights(net: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def assert_same_state(a: dict, b: dict):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_empty_pool_self_play_wins_about_a_quarter(tmp_path):
    """Every other seat a frozen copy of the current net (the pool is still empty): the learner
    is no better than its opponents and wins about a quarter of the games. The frozen copy is a
    copy: the update moves the learner, not it."""
    config = dataclasses.replace(TINY, games_per_update=64, learner_seats=1, league_greedy=0,
                                 league_past=1, snapshot_every=5)
    trainer = reinforce.Trainer(config, tmp_path)
    before = copy_weights(trainer.net)
    metrics = trainer.step()
    assert metrics["snapshots"] == [None] and metrics["past_seats"] == 3 * 64
    assert metrics["trajectories"] == 64 and metrics["moves"] > 0
    uncapped = 64 - metrics["capped"]
    assert 0.15 < metrics["win_rate"] * 64 / uncapped < 0.35
    assert_same_state(copy_weights(trainer._past_nets[0]), before)
    assert any(not torch.equal(v, before[k]) for k, v in trainer.net.state_dict().items())


# ---- CLI -----------------------------------------------------------------------------------------

CLI_ARGS = ["--opponent", "league", "--updates", "2", "--games-per-update", "4",
            "--eval-games", "4", "--eval-every", "1", "--hidden", "16", "--layers", "1",
            "--learner-seats", "2", "--league-greedy", "0.75", "--league-past", "0.25",
            "--league-random", "0", "--snapshot-every", "1", "--pool-window", "3",
            "--max-past", "2", "--eval-past-offset", "1"]
CLI_CONFIG = reinforce.Config(opponent="league", updates=2, games_per_update=4, eval_games=4,
                              eval_every=1, hidden=16, layers=1, learner_seats=2,
                              league_greedy=0.75, league_past=0.25, league_random=0.0,
                              snapshot_every=1, pool_window=3, max_past=2, eval_past_offset=1)


def cli(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, str(CLI), *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=300)


def test_cli_help_lists_the_league():
    r = cli("ppo", "--help", cwd=Path.cwd())
    assert r.returncode == 0, r.stderr
    for flag in ("--learner-seats", "--league-greedy", "--league-past", "--league-random",
                 "--snapshot-every", "--pool-window", "--max-past", "--eval-past-offset",
                 "league"):
        assert flag in r.stdout, flag
    assert "league" in cli("--help", cwd=Path.cwd()).stdout


def test_cli_league_round_trip(tmp_path):
    run_dir = tmp_path / "run"
    r = cli("reinforce", "--run", str(run_dir), *CLI_ARGS, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert reinforce.Trainer.saved_config(run_dir) == CLI_CONFIG
    lines = read_metrics(run_dir)
    assert [x["update"] for x in lines] == [0, 1, 2]
    assert lines[-1]["eval_past_update"] == 1 and lines[-1]["trajectories"] == 8
    assert sorted(p.name for p in (run_dir / "pool").iterdir()) == ["update_000001.pt",
                                                                    "update_000002.pt"]
    # Resume for one more update: the run's own settings, nothing else given.
    r = cli("reinforce", "--run", str(run_dir), "--updates", "3", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert reinforce.Trainer.saved_config(run_dir) == dataclasses.replace(CLI_CONFIG, updates=3)
    assert [x["update"] for x in read_metrics(run_dir)] == [0, 1, 2, 3]
    # A league setting can't change on resume.
    r = cli("reinforce", "--run", str(run_dir), "--learner-seats", "3", cwd=tmp_path)
    assert r.returncode == 2 and "learner_seats" in r.stderr and "Traceback" not in r.stderr


@pytest.mark.parametrize("args", [["--learner-seats", "5"], ["--max-past", "0"],
                                  ["--league-greedy", "0", "--league-past", "0"]])
def test_cli_rejects_bad_league_settings(tmp_path, args):
    r = cli("reinforce", "--run", str(tmp_path / "run"), "--opponent", "league", *args,
            cwd=tmp_path)
    assert r.returncode == 2 and "Traceback" not in r.stderr, r.stderr
    assert not (tmp_path / "run" / "checkpoint.pt").exists()
