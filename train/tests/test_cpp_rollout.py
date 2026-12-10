"""Tests for the C++ rollout, written from the contracts: the exporter (export.py), the C++
network (ce.MlpNet), ce.rollout and cpp_rollout.py, and the trainer's rollout "cpp".

The C++ forward pass and log-probabilities are checked against torch itself; every game is
replayed through ce.Game and VecGames (observations byte for byte, the greedy bot's moves, the
results); the Episodes that come back are checked against the lineup's trajectories; and every
algorithm trains, and resumes exactly, with rollout "cpp".
"""

import dataclasses
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ac_helpers import assert_same_optimizer, assert_same_weights, read_metrics, untimed
from catan_rl import actions, actor_critic, cpp_rollout, export, gae, league, ppo, reinforce
from catan_rl import rollout
from catan_rl import trainer as base
from catan_rl.actor_critic import ActorCriticNet
from catan_rl.engine import ce
from catan_rl.evaluate import MatchResult
from catan_rl.policy import Agent, PolicyNet
from catan_rl.rollout import GREEDY, RANDOM, Episodes
from catan_rl.tiles import TileNet

CLI_DIR = Path(__file__).resolve().parents[1]


def make(cls=PolicyNet, seed: int = 0, sharpen: float = 0.0, **kwargs) -> PolicyNet:
    """A net built under a fixed torch seed (the global generator is left alone). sharpen > 0
    redraws the head (and the LayerNorm gains and biases) with that scale: a policy far from
    uniform, as after training, instead of the near-uniform untrained one."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = cls(**kwargs)
        if sharpen:
            with torch.no_grad():
                net.head.weight.normal_(0, sharpen)
                net.head.bias.normal_(0, sharpen)
                for m in net.body:
                    if isinstance(m, nn.LayerNorm):
                        m.weight.uniform_(0.5, 1.5)
                        m.bias.normal_(0, 0.3)
    return net


def torch_log_prob(net: nn.Module, obs: np.ndarray, mask: np.ndarray, types: np.ndarray,
                   args: np.ndarray) -> np.ndarray:
    """actions.log_prob_entropy's log_prob of the moves under `net`, in torch."""
    with torch.no_grad():
        obs_t = torch.as_tensor(obs)
        lp, _ = actions.log_prob_entropy(net(obs_t), torch.as_tensor(mask), actions.phase_of(obs_t),
                                         torch.as_tensor(types), torch.as_tensor(args))
    return lp.numpy()


def assert_same_episodes(a: Episodes, b: Episodes):
    for f in dataclasses.fields(Episodes):
        if f.name == "seconds":
            continue
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            assert x.dtype == y.dtype and np.array_equal(x, y), f.name
        else:
            assert x == y, f.name


# ---- export.py and ce.MlpNet -------------------------------------------------------------------

SHAPES = [(PolicyNet, 16, 1), (PolicyNet, 40, 2), (PolicyNet, 256, 2), (ActorCriticNet, 24, 3),
          (ActorCriticNet, 64, 1)]


@pytest.mark.parametrize("cls,hidden,layers", SHAPES)
def test_the_file_is_the_header_then_every_weight_in_order(cls, hidden, layers):
    net = make(cls, 1, hidden=hidden, layers=layers)
    data = export.to_bytes(net)
    head = export.header(data)
    assert head == {"magic": b"CATANMLP", "version": 1, "encode_version": ce.ENCODE_VERSION,
                    "obs_size": ce.OBS_SIZE, "mask_size": ce.MASK_SIZE, "hidden": hidden,
                    "layers": layers, "has_value": int(cls is ActorCriticNet)}
    # Every parameter, nothing else: the body's Linear and LayerNorm pairs, the head, the value
    # head, in torch's own layout.
    order = []
    for m in net.body:
        if isinstance(m, (nn.Linear, nn.LayerNorm)):
            order += [m.weight, m.bias]
    order += [net.head.weight, net.head.bias]
    if cls is ActorCriticNet:
        order += [net.value_head.weight, net.value_head.bias]
    assert sum(p.numel() for p in order) == sum(p.numel() for p in net.parameters())
    want = np.concatenate([p.detach().numpy().ravel() for p in order]).astype("<f4")
    got = np.frombuffer(data[export.HEADER.size:], dtype="<f4")
    assert np.array_equal(got, want)
    loaded = ce.MlpNet(data)
    assert (loaded.hidden, loaded.layers, loaded.has_value) == (hidden, layers,
                                                                cls is ActorCriticNet)


def test_write_writes_the_bytes(tmp_path):
    net = make(hidden=8, layers=1)
    export.write(net, tmp_path / "net.bin")
    assert (tmp_path / "net.bin").read_bytes() == export.to_bytes(net)


@pytest.mark.parametrize("net", [
    TileNet(16, 1), nn.Linear(4, 4), nn.Sequential(nn.Linear(ce.OBS_SIZE, ce.MASK_SIZE))],
    ids=["tiles", "linear", "sequential"])
def test_only_the_mlp_exports(net):
    with pytest.raises(ValueError, match="MLP"):
        export.to_bytes(net)


def test_an_mlp_the_cpp_code_would_compute_differently_is_refused():
    net = make(hidden=8, layers=2)
    net.body[1].eps = 1e-6
    with pytest.raises(ValueError, match="eps"):
        export.to_bytes(net)
    net = make(hidden=8, layers=2)
    net.body = nn.Sequential(*net.body, nn.Dropout())
    with pytest.raises(ValueError):
        export.to_bytes(net)
    net = make(hidden=8, layers=1)
    net.body[2] = nn.Tanh()
    with pytest.raises(ValueError):
        export.to_bytes(net)


def corrupt(data: bytes, at: int, fmt: str, value) -> bytes:
    b = bytearray(data)
    struct.pack_into(fmt, b, at, value)
    return bytes(b)


@pytest.mark.parametrize("change,words", [
    (lambda d: b"XATANMLP" + d[8:], "CATANMLP"),
    (lambda d: corrupt(d, 8, "<I", 2), "format version 2"),
    (lambda d: corrupt(d, 12, "<I", ce.ENCODE_VERSION + 1), "encode version"),
    (lambda d: corrupt(d, 16, "<I", ce.OBS_SIZE - 1), "OBS_SIZE"),
    (lambda d: corrupt(d, 20, "<I", ce.MASK_SIZE + 1), "MASK_SIZE"),
    (lambda d: corrupt(d, 24, "<I", 0), "hidden must be"),
    (lambda d: corrupt(d, 24, "<I", 9), "bytes"),
    (lambda d: corrupt(d, 28, "<I", 3), "bytes"),
    (lambda d: corrupt(d, 32, "<I", 0), "bytes"),
    (lambda d: corrupt(d, 32, "<I", 7), "has_value"),
    (lambda d: d[:-4], "bytes"),
    (lambda d: d + b"\0", "bytes"),
    (lambda d: d[:30], "too short"),
    (lambda d: corrupt(d, export.HEADER.size + 400, "<f", math.nan), "not finite"),
    (lambda d: corrupt(d, len(d) - 4, "<f", math.inf), "not finite"),
], ids=["magic", "version", "encode", "obs", "mask", "hidden0", "hidden", "layers", "value",
        "has_value", "short", "long", "header", "nan", "inf"])
def test_a_file_that_does_not_fit_is_refused_saying_why(change, words):
    data = export.to_bytes(make(ActorCriticNet, hidden=8, layers=2))
    ce.MlpNet(data)  # the unchanged file loads
    with pytest.raises(ValueError, match=words):
        ce.MlpNet(change(data))


@pytest.mark.parametrize("cls,hidden,layers", SHAPES)
@pytest.mark.parametrize("sharpen", [0.0, 0.5])
def test_forward_equals_torch(positions, cls, hidden, layers, sharpen):
    net = make(cls, 2, sharpen, hidden=hidden, layers=layers)
    obs = np.concatenate([positions.obs, np.zeros((1, ce.OBS_SIZE), np.uint8)])
    logits, value = export.to_cpp(net).forward(obs)
    assert logits.dtype == np.float32 and logits.shape == (len(obs), ce.MASK_SIZE)
    with torch.no_grad():
        if cls is ActorCriticNet:
            want, want_value = (t.numpy() for t in net.logits_and_value(torch.as_tensor(obs)))
        else:
            want, want_value = net(torch.as_tensor(obs)).numpy(), None
    # float32 sums in another order than torch's: within 1e-5 relative (about 1e-6 in fact).
    assert np.max(np.abs(logits - want) / (1 + np.abs(want))) < 1e-5
    if cls is ActorCriticNet:
        assert value.dtype == np.float32 and value.shape == (len(obs),)
        assert np.max(np.abs(value - want_value)) < 1e-5
    else:
        assert value is None


def test_forward_checks_its_input():
    net = export.to_cpp(make(hidden=8, layers=1))
    logits, _ = net.forward(np.zeros((0, ce.OBS_SIZE), np.uint8))
    assert logits.shape == (0, ce.MASK_SIZE)
    for bad in (np.zeros(ce.OBS_SIZE, np.uint8), np.zeros((2, ce.OBS_SIZE + 1), np.uint8),
                np.zeros((2, ce.OBS_SIZE), np.float32), np.zeros((2, ce.OBS_SIZE), np.int64)):
        with pytest.raises(ValueError, match="obs"):
            net.forward(bad)


def test_an_exported_net_is_a_copy(positions):
    net = make(hidden=16, layers=1)
    cpp = export.to_cpp(net)
    before, _ = cpp.forward(positions.obs[:5])
    with torch.no_grad():
        net.head.bias.add_(1.0)
    after, _ = cpp.forward(positions.obs[:5])
    assert np.array_equal(before, after)


# ---- ce.rollout: the games ---------------------------------------------------------------------

# Every kind of seat: the learner alone, in several seats or all four; each bot; another net.
MIXED = np.array([[0, RANDOM, RANDOM, RANDOM], [GREEDY, 0, GREEDY, GREEDY], [1, GREEDY, 0, RANDOM],
                  [0, 0, 1, GREEDY], [0, 0, 0, 0], [RANDOM, 1, 0, 1], [GREEDY, GREEDY, GREEDY, 0],
                  [1, 1, 0, 1], [0, GREEDY, 1, GREEDY], [RANDOM, 0, GREEDY, 1]], np.int64)
FIRST_SEED = 500


@pytest.fixture(scope="module")
def mixed():
    """The MIXED lineup played once, recorded and traced: (torch nets, the C++ result)."""
    nets = [make(PolicyNet, 3, 0.4, hidden=32, layers=2),
            make(ActorCriticNet, 4, 0.4, hidden=24, layers=1)]
    out = ce.rollout([export.to_cpp(n) for n in nets], MIXED, first_seed=FIRST_SEED, seed=7,
                     threads=3, record=True, trace=True)
    return nets, out


def test_the_recorded_log_probs_are_torchs(mixed):
    """PPO divides by these: under the same weights, torch must give the same log-probability,
    so the first ratio is 1."""
    nets, out = mixed
    want = torch_log_prob(nets[0], out["obs"], out["mask"], out["types"], out["args"])
    assert out["log_prob"].dtype == np.float32
    assert np.max(np.abs(out["log_prob"] - want)) < 1e-5
    assert np.max(np.abs(np.exp(want - out["log_prob"]) - 1)) < 1e-5
    assert (out["log_prob"] <= 0).all()


def test_only_the_learners_seats_are_recorded_game_by_game(mixed):
    _, out = mixed
    game, seat = out["game"], out["seat"]
    assert (MIXED[game, seat] == 0).all()
    assert (np.diff(game) >= 0).all()  # game by game
    learner = out["trace_controller"] == 0
    assert out["decisions"] == learner.sum() == len(game)
    # The recorded moves are the learner's traced moves, in the same (play) order.
    assert np.array_equal(out["trace_game"][learner], game)
    assert np.array_equal(out["trace_seat"][learner], seat)
    assert np.array_equal(out["trace_type"][learner], out["types"])
    assert np.array_equal(out["trace_arg"][learner], out["args"])
    assert np.array_equal(out["trace_log_prob"][learner], out["log_prob"])
    # Each traced move was made by the seat's controller; bots' moves have no log-probability.
    assert np.array_equal(out["trace_controller"],
                          MIXED[out["trace_game"], out["trace_seat"]])
    bots = out["trace_controller"] < 0
    assert np.isnan(out["trace_log_prob"][bots]).all()
    assert not np.isnan(out["trace_log_prob"][~bots]).any()


def replay_game(i: int, out: dict, nets: list, check_nets: bool = True) -> None:
    """Replays game i of a traced rollout through ce.Game and checks it move by move."""
    rows = np.flatnonzero(out["trace_game"] == i)
    recorded = iter(np.flatnonzero(out["game"] == i))
    g = ce.Game(FIRST_SEED + i)
    for n in rows:
        seat, who = int(out["trace_seat"][n]), int(out["trace_controller"][n])
        move = (int(out["trace_type"][n]), int(out["trace_arg"][n]))
        assert g.decider == seat, f"game {i} decision {n}"
        assert g.is_legal(*move)
        if who == GREEDY:
            assert g.greedy_action() == move
        elif who >= 0:
            obs, mask = g.observation(), g.mask()
            if who == 0:
                m = next(recorded)
                assert np.array_equal(out["obs"][m], obs), f"game {i}: observation differs"
                assert np.array_equal(out["mask"][m], mask), f"game {i}: mask differs"
            if check_nets:  # the move's log-probability is its own net's, as torch has it
                want = torch_log_prob(nets[who], obs[None], mask[None], np.array([move[0]]),
                                      np.array([move[1]]))[0]
                assert abs(out["trace_log_prob"][n] - want) < 1e-5
        g.step(*move)
    assert g.done and next(recorded, None) is None
    winner = -1 if g.winner is None else g.winner
    assert out["winner"][i] == winner
    assert out["vp"][i].tolist() == g.vp
    assert out["turns"][i] == g.turn


def test_every_game_replays_through_game(mixed):
    nets, out = mixed
    for i in range(len(MIXED)):
        replay_game(i, out, nets)


def test_the_other_net_plays_its_own_policy(mixed):
    """Net 1's moves have net 1's log-probabilities (replay_game checks that); here, that they
    are not the learner's, so it really was the other net that played."""
    nets, out = mixed
    differ = 0
    for i in np.unique(out["trace_game"][out["trace_controller"] == 1])[:3]:
        g = ce.Game(FIRST_SEED + int(i))
        for n in np.flatnonzero(out["trace_game"] == i):
            move = (int(out["trace_type"][n]), int(out["trace_arg"][n]))
            if out["trace_controller"][n] == 1:
                as_learner = torch_log_prob(nets[0], g.observation()[None], g.mask()[None],
                                            np.array([move[0]]), np.array([move[1]]))[0]
                differ += abs(as_learner - out["trace_log_prob"][n]) > 1e-3
            g.step(*move)
    assert differ > 10


def test_observations_are_byte_identical_to_vecgames(mixed):
    _, out = mixed
    for i in (0, 3, 4, 9):
        env = ce.VecGames(1, FIRST_SEED + i)
        recorded = iter(np.flatnonzero(out["game"] == i))
        rows = np.flatnonzero(out["trace_game"] == i)
        for k, n in enumerate(rows):
            obs, mask, decider = env.observe()
            assert decider[0] == out["trace_seat"][n]
            if out["trace_controller"][n] == 0:
                m = next(recorded)
                assert np.array_equal(obs[0], out["obs"][m])
                assert np.array_equal(mask[0], out["mask"][m])
            done, winner, vp, turns = env.step([out["trace_type"][n]], [out["trace_arg"][n]])
            assert done[0] == (k == len(rows) - 1)
        assert winner[0] == out["winner"][i] and np.array_equal(vp[0], out["vp"][i])
        assert turns[0] == out["turns"][i]


def test_the_standard_board_is_the_standard_board():
    net = export.to_cpp(make(hidden=8, layers=1))
    lineup = np.array([[0, GREEDY, GREEDY, GREEDY]] * 2)
    out = ce.rollout([net], lineup, first_seed=3, standard_board=True, seed=1, trace=True)
    for i in range(2):
        g = ce.Game(3 + i, standard_board=True)
        for n in np.flatnonzero(out["trace_game"] == i):
            g.step(int(out["trace_type"][n]), int(out["trace_arg"][n]))
        assert g.done and out["turns"][i] == g.turn


# ---- cpp_rollout.play_lineup: Episodes ----------------------------------------------------------

@pytest.fixture(scope="module")
def handles(mixed):
    nets, _ = mixed
    return [export.to_cpp(n) for n in nets]


def test_episodes_are_the_rollout_with_the_lineups_trajectories(mixed, handles):
    _, out = mixed
    ep = cpp_rollout.play_lineup(handles, MIXED, first_seed=FIRST_SEED, seed=7, threads=2,
                                 record=True)
    for name in ("obs", "mask", "types", "args", "log_prob", "game"):
        assert np.array_equal(getattr(ep, name), out[name]), name
    traj = rollout.lineup_trajectories(MIXED)
    assert np.array_equal(ep.trajectory_game, traj.game)
    assert np.array_equal(ep.trajectory_seat, traj.seat)
    assert np.array_equal(ep.trajectory, traj.index[out["game"], out["seat"]])
    assert (ep.trajectory >= 0).all()
    assert np.array_equal(ep.trajectory_game[ep.trajectory], ep.game)
    assert np.array_equal(ep.trajectory_seat[ep.trajectory], out["seat"])
    assert np.array_equal(ep.trajectory_won, out["winner"][traj.game] == traj.seat)
    assert np.array_equal(ep.trajectory_vp, out["vp"][traj.game, traj.seat])
    assert np.array_equal(ep.seat, traj.seat[traj.first])
    assert np.array_equal(ep.won, ep.trajectory_won[traj.first])
    assert np.array_equal(ep.vp, ep.trajectory_vp[traj.first])
    assert np.array_equal(ep.capped, out["winner"] == -1)
    assert np.array_equal(ep.turns, out["turns"])
    assert ep.decisions == ep.moves == out["decisions"]
    assert ep.games == len(MIXED) and ep.trajectories == (MIXED == 0).sum()
    # A trajectory's moves are in play order, so its last move is its largest row.
    for t in range(ep.trajectories):
        rows = np.flatnonzero(ep.trajectory == t)
        assert len(rows) > 0 and (np.diff(rows) > 0).all()


def test_episodes_have_the_python_loops_dtypes_and_shapes(handles):
    lineup = np.array([[0, GREEDY, 0, RANDOM], [GREEDY, 0, GREEDY, GREEDY]], np.int64)
    cpp = cpp_rollout.play_lineup(handles[:1], lineup, first_seed=9, seed=1, record=True)
    py = rollout.play_lineup([Agent(make(hidden=8, layers=1),
                                    generator=torch.Generator().manual_seed(0))],
                             lineup, first_seed=9, generator=torch.Generator().manual_seed(1),
                             record=True)
    for f in dataclasses.fields(Episodes):
        x, y = getattr(cpp, f.name), getattr(py, f.name)
        if isinstance(y, np.ndarray):
            assert x.dtype == y.dtype and x.shape[1:] == y.shape[1:], f.name
            if f.name.startswith("trajectory_") or f.name in ("seat",):
                assert x.shape == y.shape, f.name
        else:
            assert type(x) is type(y), f.name
    assert np.array_equal(cpp.trajectory_game, py.trajectory_game)
    assert np.array_equal(cpp.trajectory_seat, py.trajectory_seat)


def test_without_record_nothing_is_kept_but_the_games_are_the_same(handles):
    a = cpp_rollout.play_lineup(handles, MIXED, first_seed=FIRST_SEED, seed=7, record=True)
    b = cpp_rollout.play_lineup(handles, MIXED, first_seed=FIRST_SEED, seed=7, record=False)
    assert b.moves == 0 and b.obs.shape == (0, ce.OBS_SIZE) and b.mask.shape == (0, ce.MASK_SIZE)
    for name in ("types", "args", "log_prob", "game", "trajectory"):
        assert getattr(b, name).shape == (0,) and getattr(b, name).dtype == getattr(a, name).dtype
    assert b.decisions == a.decisions
    for name in ("seat", "won", "capped", "vp", "turns", "trajectory_won", "trajectory_vp"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name


def test_the_thread_count_does_not_matter(handles):
    runs = [cpp_rollout.play_lineup(handles, MIXED, first_seed=FIRST_SEED, seed=11,
                                    threads=threads, record=True) for threads in (1, 4, 32)]
    for other in runs[1:]:
        assert_same_episodes(runs[0], other)


def test_the_seed_decides_the_draws(handles):
    a = cpp_rollout.play_lineup(handles, MIXED, first_seed=FIRST_SEED, seed=11, record=True)
    again = cpp_rollout.play_lineup(handles, MIXED, first_seed=FIRST_SEED, seed=11, record=True)
    other = cpp_rollout.play_lineup(handles, MIXED, first_seed=FIRST_SEED, seed=12, record=True)
    assert_same_episodes(a, again)
    assert a.moves != other.moves or not np.array_equal(a.types, other.types)


def test_play_is_play_lineup_with_opponent_lineup(handles):
    for opponent in ("random", "greedy", "self"):
        a = cpp_rollout.play(handles[0], opponent, 5, first_seed=40, seed=3, record=True)
        b = cpp_rollout.play_lineup(handles[:1], rollout.opponent_lineup(opponent, 5),
                                    first_seed=40, seed=3, record=True)
        assert_same_episodes(a, b)
    with pytest.raises(ValueError):
        cpp_rollout.play(handles[0], "league", 4)
    with pytest.raises(ValueError):
        cpp_rollout.play(handles[0], "random", 0)


@pytest.mark.parametrize("nets,lineup", [
    (0, np.zeros((2, 4), np.int64)),            # no nets
    (1, np.zeros(4, np.int64)),                 # not 2-D
    (1, np.zeros((2, 3), np.int64)),            # not 4 seats
    (1, np.zeros((0, 4), np.int64)),            # no games
    (1, np.zeros((2, 4), np.float64)),          # not integers
    (1, np.array([[0, 1, -1, -2]] * 2)),        # net 1 doesn't exist
    (2, np.array([[0, 1, -3, -2]] * 2)),        # no such bot
    (2, np.array([[0, 1, 1, -2], [1, 1, -1, -2]])),  # game 1 has no learner seat
])
def test_play_lineup_rejects_what_the_python_loop_rejects(handles, nets, lineup):
    with pytest.raises(ValueError):
        cpp_rollout.play_lineup((handles * 2)[:nets], lineup)


@pytest.mark.parametrize("threads", [0, -1, True, 2.0])
def test_threads_must_be_a_positive_int(handles, threads):
    with pytest.raises(ValueError, match="threads"):
        cpp_rollout.play_lineup(handles[:1], rollout.opponent_lineup("random", 2),
                                threads=threads)


def test_ce_rollout_checks_its_arguments(handles):
    lineup = rollout.opponent_lineup("greedy", 2)
    with pytest.raises(ValueError):
        ce.rollout([], lineup)
    with pytest.raises(ValueError):
        ce.rollout(handles[:1], np.zeros((2, 3), np.int64))
    with pytest.raises(ValueError):
        ce.rollout(handles[:1], lineup.astype(np.float64))
    with pytest.raises(ValueError):
        ce.rollout(handles[:1], np.full((2, 4), 1))
    with pytest.raises(ValueError):
        ce.rollout(handles[:1], lineup, threads=0)


# ---- the same games as the Python loop ----------------------------------------------------------

def test_a_near_deterministic_learner_plays_the_python_loops_games():
    """Head weights times 1000: almost every move has probability ~1, so the different random
    draws of the two loops rarely matter and the games must come out the same, move for move.
    (A game can still part where two moves are a near coin flip; that is rare.)"""
    net = make(hidden=32, layers=1)
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        net.head.weight.normal_(0, 1000.0)
        net.head.bias.normal_(0, 1000.0)
    games = 40
    cpp = cpp_rollout.play(export.to_cpp(net), "greedy", games, first_seed=70_000, seed=1,
                           threads=2, record=True)
    py = rollout.play(Agent(net, generator=torch.Generator().manual_seed(2)), "greedy", games,
                      first_seed=70_000, generator=torch.Generator().manual_seed(3), record=True)
    same = 0
    for i in range(games):
        a, b = cpp.game == i, py.game == i
        if (np.array_equal(cpp.types[a], py.types[b]) and np.array_equal(cpp.args[a], py.args[b])
                and np.array_equal(cpp.obs[a], py.obs[b])):
            assert cpp.turns[i] == py.turns[i] and cpp.vp[i] == py.vp[i]
            np.testing.assert_allclose(cpp.log_prob[a], py.log_prob[b], atol=1e-5)
            same += 1
    assert same >= 0.9 * games


# ---- win rates: the bots are the bots -----------------------------------------------------------

def test_an_untrained_net_wins_a_quarter_against_random_bots():
    """The untrained net plays almost uniformly, like the random bot it sits with: by symmetry
    it wins about 25% (800 games: a standard error of 1.5 points)."""
    ep = cpp_rollout.play(export.to_cpp(make(hidden=64, layers=2)), "random", 800,
                          first_seed=10_000, seed=5, threads=4)
    assert 0.19 < ep.won.mean() < 0.31
    assert ep.capped.sum() < 8


def test_an_untrained_net_almost_never_beats_greedy_bots():
    ep = cpp_rollout.play(export.to_cpp(make(hidden=64, layers=2)), "greedy", 200,
                          first_seed=20_000, seed=5, threads=4)
    assert ep.won.mean() < 0.03
    assert 60 < ep.turns.mean() < 90  # greedy games are short (about 75 turns)


# ---- the trainer: rollout "cpp" -----------------------------------------------------------------

def test_tiles_with_cpp_is_refused(tmp_path):
    with pytest.raises(ValueError, match="rollout"):
        base.Config(arch="tiles", rollout="cpp").check()
    with pytest.raises(ValueError, match="rollout"):
        ppo.Trainer(ppo.Config(arch="tiles", rollout="cpp"), tmp_path)
    base.Config(arch="tiles", rollout="python").check()
    base.Config(arch="mlp", rollout="cpp").check()


@pytest.mark.parametrize("threads", [0, -2, True, 1.5, "4"])
def test_rollout_threads_must_be_a_positive_int(tmp_path, threads):
    with pytest.raises(ValueError, match="rollout_threads"):
        reinforce.Trainer(reinforce.Config(rollout="cpp"), tmp_path, rollout_threads=threads)


TRAINERS = [(reinforce.Trainer, reinforce.Config), (actor_critic.Trainer, actor_critic.Config),
            (gae.Trainer, gae.Config), (ppo.Trainer, ppo.Config)]


def tiny(config_type, **changes):
    settings = dict(updates=3, games_per_update=6, eval_games=8, eval_every=2, hidden=32,
                    layers=1, rollout="cpp", seed=3)
    return config_type(**{**settings, **changes})


@pytest.mark.parametrize("trainer_type,config_type", TRAINERS,
                         ids=[t.algorithm for t, _ in TRAINERS])
@pytest.mark.parametrize("opponent", ["random", "greedy"])
def test_every_algorithm_trains_a_step_in_cpp(tmp_path, trainer_type, config_type, opponent):
    # Reward vp: against greedy bots every game is lost, and with reward win REINFORCE would
    # then have nothing to learn (every advantage 0) and leave the weights as they are.
    config = tiny(config_type, opponent=opponent, reward="vp")
    trainer = trainer_type(config, tmp_path, rollout_threads=2)
    before = {k: v.clone() for k, v in trainer.net.state_dict().items()}
    metrics = trainer.step()
    assert metrics["update"] == 1 and metrics["games"] == 6 and metrics["moves"] > 0
    assert math.isfinite(metrics["loss"]) and metrics["rollout_seconds"] > 0
    after = trainer.net.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)
    assert trainer.next_seed == trainer.config.train_first_seed + 6


def test_the_cpp_rollout_is_used_and_plays_the_current_net(tmp_path, monkeypatch):
    """step() plays through cpp_rollout with the bot lineup, the training seeds, the C++ seed of
    (seed, update), and the net's weights as they are; the moves' log-probabilities are the
    net's own in torch."""
    calls = []
    real = cpp_rollout.play_lineup

    def spy(nets, lineup, **kwargs):
        calls.append((lineup.copy(), kwargs))
        ep = real(nets, lineup, **kwargs)
        calls[-1] += (ep,)
        return ep

    monkeypatch.setattr(cpp_rollout, "play_lineup", spy)
    monkeypatch.setattr(base, "play_lineup", lambda *a, **k: pytest.fail("Python loop used"))
    trainer = ppo.Trainer(tiny(ppo.Config, opponent="greedy"), tmp_path, rollout_threads=3)
    net = ActorCriticNet(32, 1)
    net.load_state_dict(trainer.net.state_dict())
    trainer.step()
    lineup, kwargs, ep = calls[-1]
    assert np.array_equal(lineup, rollout.opponent_lineup("greedy", 6))
    assert kwargs["first_seed"] == trainer.config.train_first_seed
    assert kwargs["seed"] == base.cpp_rollout_seed(3, 0) and kwargs["threads"] == 3
    assert kwargs["record"] is True
    want = torch_log_prob(net, ep.obs, ep.mask, ep.types, ep.args)
    assert np.max(np.abs(want - ep.log_prob)) < 1e-5  # PPO's first ratio is 1


def test_the_thread_count_does_not_change_training(tmp_path):
    a = ppo.Trainer(tiny(ppo.Config), tmp_path / "a", rollout_threads=1)
    b = ppo.Trainer(tiny(ppo.Config), tmp_path / "b", rollout_threads=5)
    for _ in range(2):
        assert untimed(a.step()) == untimed(b.step())
    assert_same_weights(a.net, b.net)


def test_evaluation_in_cpp(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "play_match", lambda *a, **k: pytest.fail("Python loop used"))
    trainer = reinforce.Trainer(tiny(reinforce.Config, opponent="greedy"), tmp_path)
    result = trainer.evaluate()
    assert isinstance(result, MatchResult)
    assert result.opponent == "greedy" and result.games == 8 and result.agent_decisions > 0
    again = trainer.evaluate()
    assert dataclasses.replace(result, seconds=0) == dataclasses.replace(again, seconds=0)
    assert trainer.evaluate("random").opponent == "random"


def test_evaluating_does_not_change_cpp_training(tmp_path):
    a = reinforce.Trainer(tiny(reinforce.Config), tmp_path / "a")
    b = reinforce.Trainer(tiny(reinforce.Config), tmp_path / "b")
    a.step(), b.step()
    a.evaluate(), a.evaluate("greedy")
    assert untimed(a.step()) == untimed(b.step())
    assert_same_weights(a.net, b.net)


LEAGUE = reinforce.Config(updates=4, games_per_update=4, eval_games=4, eval_every=2, hidden=16,
                          layers=1, opponent="league", reward="vp", seed=11, lr=1e-2,
                          learner_seats=2, league_greedy=0.6, league_past=0.4, snapshot_every=1,
                          pool_window=3, max_past=2, eval_past_offset=2, rollout="cpp")


def test_a_cpp_league_plays_the_leagues_lineups_with_its_snapshots(tmp_path, monkeypatch):
    seen = []
    real = cpp_rollout.play_lineup

    def spy(nets, lineup, **kwargs):
        seen.append((list(nets), lineup.copy()))
        return real(nets, lineup, **kwargs)

    monkeypatch.setattr(cpp_rollout, "play_lineup", spy)
    trainer = reinforce.Trainer(LEAGUE, tmp_path)
    for update in range(4):
        pool = list(trainer.pool)
        metrics = trainer.step()
        nets, lineup = seen[-1]
        want = league.draw_lineups(LEAGUE, update, pool)
        assert np.array_equal(lineup, want.lineup)
        assert metrics["snapshots"] == list(want.snapshots)
        assert len(nets) == 1 + len(want.snapshots)
        # Each past net is its snapshot's weights (checked by their outputs on one position).
        obs = ce.Game(1).observation()[None]
        for net, snapshot in zip(nets[1:], want.snapshots):
            if snapshot is None:
                assert net is nets[0]
                continue
            weights = league.load_snapshot(tmp_path / "pool", snapshot)
            torch_net = PolicyNet(16, 1)
            torch_net.load_state_dict(weights)
            with torch.no_grad():
                expected = torch_net(torch.as_tensor(obs)).numpy()
            assert np.max(np.abs(net.forward(obs)[0] - expected)) < 1e-5
    past, snapshot = trainer.evaluate_past()
    assert snapshot == 2 and past.games == 4 and past.opponent == "update 2"


@pytest.mark.parametrize("config,trainer_type", [(tiny(ppo.Config, updates=4), ppo.Trainer),
                                                 (LEAGUE, reinforce.Trainer)],
                         ids=["ppo", "league"])
def test_stop_and_resume_equals_never_stopping(tmp_path, config, trainer_type):
    straight = trainer_type(config, tmp_path / "straight", rollout_threads=3)
    straight.run(log=None)
    resumed_dir = tmp_path / "resumed"
    trainer_type(dataclasses.replace(config, updates=1), resumed_dir, rollout_threads=1).run(
        log=None)
    resumed = trainer_type(config, resumed_dir, rollout_threads=4)
    resumed.run(log=None)
    assert_same_weights(straight.net, resumed.net)
    assert_same_optimizer(straight.optimizer, resumed.optimizer)
    got = [untimed(x) for x in read_metrics(resumed_dir)]
    want = [untimed(x) for x in read_metrics(tmp_path / "straight")]
    assert [x["update"] for x in got] == [x["update"] for x in want]
    for g, w in zip(got, want):
        if g["update"] == 1:  # the stopped run evaluated after its last update
            g = {k: v for k, v in g.items() if not k.startswith("eval_")}
            w = {k: v for k, v in w.items() if not k.startswith("eval_")}
        assert g == w, f"update {g['update']}"


def test_switching_rollout_on_resume_is_refused(tmp_path):
    reinforce.Trainer(tiny(reinforce.Config, updates=1), tmp_path).run(log=None)
    with pytest.raises(ValueError, match="rollout"):
        reinforce.Trainer(tiny(reinforce.Config, updates=2, rollout="python"), tmp_path)


# ---- the CLI and sweeps -------------------------------------------------------------------------

def import_cli():
    sys.path.insert(0, str(CLI_DIR))
    try:
        import sweep
        import train as train_cli
    finally:
        sys.path.remove(str(CLI_DIR))
    return train_cli, sweep


def test_the_cli_trains_in_cpp_and_rollout_threads_is_not_a_setting(tmp_path, capsys):
    train_cli, _ = import_cli()
    run_dir = tmp_path / "run"
    args = ["ppo", "--run", str(run_dir), "--updates", "1", "--games-per-update", "4",
            "--eval-games", "4", "--hidden", "16", "--layers", "1", "--rollout", "cpp"]
    assert train_cli.main([*args, "--rollout-threads", "3"]) == 0
    saved = ppo.Trainer.saved_config(run_dir)
    assert saved.rollout == "cpp"
    assert "rollout_threads" not in {f.name for f in dataclasses.fields(ppo.Config)}
    # Resuming on another thread count is fine (and plays the same games).
    assert train_cli.main(["ppo", "--run", str(run_dir), "--updates", "2",
                           "--rollout-threads", "1"]) == 0
    assert ppo.Trainer.saved_config(run_dir) == dataclasses.replace(saved, updates=2)
    capsys.readouterr()
    assert train_cli.main([*args[:3], "--rollout-threads", "0"]) == 2
    assert "rollout-threads" in capsys.readouterr().err
    assert train_cli.main(["ppo", "--run", str(tmp_path / "t"), "--arch", "tiles",
                           "--rollout", "cpp"]) == 2
    assert "rollout" in capsys.readouterr().err
    assert not (tmp_path / "t" / "checkpoint.pt").exists()


def test_a_sweep_gives_each_run_its_threads_for_the_cpp_rollout(tmp_path):
    train_cli, sweep = import_cli()
    (plan,) = sweep.plan_runs({"name": "s", "algorithm": "ppo", "base": {"rollout": "cpp"}})
    argv = plan.command(tmp_path / plan.dir_name, threads=2)
    args = train_cli.build_parser().parse_args(argv[argv.index("ppo"):])
    assert args.rollout == "cpp" and args.rollout_threads == 2 and args.threads == 2
