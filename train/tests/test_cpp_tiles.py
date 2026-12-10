"""Tests for the tiles network in C++ (--arch tiles --rollout cpp), written from the contracts:
the exporter's tiles format (export.py), the C++ network (ce.TileNet), ce.rollout and
cpp_rollout.py with tile nets, and the trainer's rollout "cpp" with arch "tiles".

The C++ forward pass and log-probabilities are checked against torch itself, on random nets
(untrained, sharpened, of odd sizes) and on a net trained a little by behavior cloning (and the
real greedy clone, if its file is around); games are replayed through ce.Game; PPO with tiles
trains and resumes exactly in C++, a league's snapshots play as tile nets, a clone exported from
an init_from file plays. The MLP's format is unchanged: a file written by hand to its version-1
layout still loads.
"""

import copy
import dataclasses
import functools
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ac_helpers import assert_same_optimizer, assert_same_weights, read_metrics, untimed
from catan_rl import actor_critic, cpp_rollout, export, imitation, league, ppo, reinforce
from catan_rl import rollout, tiles
from catan_rl import trainer as base
from catan_rl.actor_critic import ActorCriticNet
from catan_rl.engine import ce
from catan_rl.policy import PolicyNet
from catan_rl.rollout import GREEDY, RANDOM
from catan_rl.tiles import TileActorCriticNet, TileNet
from test_cpp_rollout import FIRST_SEED, MIXED, assert_same_episodes, replay_game, torch_log_prob

CLI_DIR = Path(__file__).resolve().parents[1]
SMALL = {"dim": 8, "heads": 2, "ff": 16}
# The greedy bot's clone (train/imitate.py fit, arch tiles, hidden 256, layers 2): checked if
# present (runs/ is not in the repository).
CLONE = Path(os.environ.get("CATAN_TILES_CLONE",
                            Path(__file__).resolve().parents[2] / "runs" / "clones" / "tiles.pt"))


def build(cls=TileNet, seed: int = 0, sharpen: float = 0.0, hidden: int = 32, layers: int = 1,
          **sizes) -> TileNet:
    """A tile net built under a fixed torch seed (the global generator is left alone).
    sharpen > 0 redraws every weight with that scale around its init (LayerNorm gains around 1,
    the output layers large): a policy far from uniform, with sharp attention, as after
    training."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = cls(hidden, layers, **sizes)
        if sharpen:
            with torch.no_grad():
                for name, p in net.named_parameters():
                    if "norm" in name or (name.startswith("body.") and p.dim() == 1
                                          and "weight" in name):
                        p.uniform_(0.5, 1.5) if name.endswith("weight") else p.normal_(0, 0.3)
                    elif name.startswith(("head.", "board_head.")):
                        p.normal_(0, sharpen)
                    else:
                        p.normal_(0, 1.5 / math.sqrt(p.shape[-1]) if p.dim() > 1 else 0.3)
    return net


def relative_error(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.max(np.abs(got - want) / (1 + np.abs(want))))


def torch_outputs(net: nn.Module, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    with torch.no_grad():
        o = torch.as_tensor(obs)
        if hasattr(net, "value_head"):
            logits, value = net.logits_and_value(o)
            return logits.numpy(), value.numpy()
        return net(o).numpy(), None


def exact_logits(net: TileNet, obs: np.ndarray) -> np.ndarray:
    """tiles.py's forward pass in float64 (from the log1p of the observation on): the exact
    logits, to float64 rounding."""
    with torch.no_grad():
        d = copy.deepcopy(net).double()
        x = torch.log1p(torch.as_tensor(obs).double())
        tokens = d._tokens(x)
        trunk_in = torch.cat([tokens.mean(dim=1), tokens.amax(dim=1), x[:, tiles.REST_AT:]], 1)
        return d._logits(tokens, d.body(trunk_in)).numpy()


def assert_forward_equals_torch(net: nn.Module, obs: np.ndarray) -> None:
    logits, value = export.to_cpp(net).forward(obs)
    want, want_value = torch_outputs(net, obs)
    assert logits.dtype == np.float32 and logits.shape == (len(obs), ce.MASK_SIZE)
    # float32 sums in other orders than torch's: within 1e-5 (relative for logits beyond 1).
    assert relative_error(logits, want) < 1e-5
    big = np.abs(want) > 1
    if big.any():
        assert np.max(np.abs(logits - want)[big] / np.abs(want)[big]) < 1e-5
    # What difference there is, is float32 rounding on both sides: the C++ logits are about as
    # close to the exact ones as torch's own.
    exact = exact_logits(net, obs)
    assert relative_error(logits, exact) <= 1.5 * relative_error(want, exact) + 1e-6
    if want_value is None:
        assert value is None
    else:
        assert value.dtype == np.float32 and value.shape == (len(obs),)
        assert relative_error(value, want_value) < 1e-5


# ---- export.py's tiles format and ce.TileNet ----------------------------------------------------

SHAPES = [(TileNet, 32, 1, SMALL), (TileActorCriticNet, 256, 2, {}),
          (TileActorCriticNet, 40, 3, {"dim": 20, "heads": 4, "ff": 24, "blocks": 1}),
          (TileNet, 16, 2, {"dim": 6, "heads": 3, "ff": 5, "blocks": 0})]


@pytest.mark.parametrize("cls,hidden,layers,sizes", SHAPES)
def test_the_file_is_the_header_then_every_parameter_in_order(cls, hidden, layers, sizes):
    net = build(cls, 1, hidden=hidden, layers=layers, **sizes)
    data = export.to_bytes(net)
    dim = sizes.get("dim", tiles.DIM)
    blocks = sizes.get("blocks", tiles.BLOCKS)
    assert export.header(data) == {
        "magic": b"CATANTIL", "version": 1, "encode_version": ce.ENCODE_VERSION,
        "obs_size": ce.OBS_SIZE, "mask_size": ce.MASK_SIZE, "hidden": hidden, "layers": layers,
        "has_value": int(cls is TileActorCriticNet), "dim": dim,
        "heads": sizes.get("heads", tiles.HEADS) if blocks else 1, "blocks": blocks,
        "ff": sizes.get("ff", tiles.FF) if blocks else 1}
    assert export.TILES_HEADER.size == 8 + 11 * 4
    # Every parameter, nothing else (the board map is a buffer), in parameters() order.
    want = np.concatenate([p.detach().numpy().ravel() for p in net.parameters()]).astype("<f4")
    got = np.frombuffer(data[export.TILES_HEADER.size:], dtype="<f4")
    assert np.array_equal(got, want)
    loaded = ce.TileNet(data)
    assert isinstance(loaded, ce.Network)
    assert (loaded.hidden, loaded.layers, loaded.dim, loaded.blocks, loaded.has_value) == (
        hidden, layers, dim, blocks, cls is TileActorCriticNet)
    if blocks:
        assert (loaded.heads, loaded.ff) == (sizes.get("heads", tiles.HEADS),
                                             sizes.get("ff", tiles.FF))


def test_the_named_order_is_the_documented_one():
    """parameters() order, spelled out: what tilenet.h documents."""
    net = build(TileActorCriticNet, hidden=8, layers=2, blocks=2, **SMALL)
    names = [n for n, _ in net.named_parameters()]
    block = ["attn_norm.weight", "attn_norm.bias", "qkv.weight", "qkv.bias", "attn_out.weight",
             "attn_out.bias", "mlp_norm.weight", "mlp_norm.bias", "mlp_in.weight", "mlp_in.bias",
             "mlp_out.weight", "mlp_out.bias"]
    assert names == (["position", "tile_embed.weight", "tile_embed.bias", "tile_norm.weight",
                      "tile_norm.bias"]
                     + [f"blocks.{b}.{n}" for b in range(2) for n in block]
                     + ["final_norm.weight", "final_norm.bias"]
                     + [f"body.{i}.{n}" for i in (0, 1, 3, 4) for n in ("weight", "bias")]
                     + ["head.weight", "head.bias", "board_head.weight", "board_head.bias",
                        "value_head.weight", "value_head.bias"])


def test_the_board_map_is_built_in_cpp_exactly_as_in_python():
    got = ce.TileNet.board_map()
    want = tiles.board_map().numpy()
    assert got.dtype == np.float32 and got.shape == want.shape
    assert np.array_equal(got, want)


def test_write_from_bytes_and_to_cpp(tmp_path):
    net = build(**SMALL)
    export.write(net, tmp_path / "net.bin")
    data = (tmp_path / "net.bin").read_bytes()
    assert data == export.to_bytes(net)
    assert isinstance(export.from_bytes(data), ce.TileNet)
    assert isinstance(export.to_cpp(net), ce.TileNet)
    assert isinstance(export.to_cpp(PolicyNet(8, 1)), ce.MlpNet)


def test_a_tile_net_the_cpp_code_would_compute_differently_is_refused():
    def refused(change, words):
        net = build(**SMALL)
        change(net)
        with pytest.raises(ValueError, match=words):
            export.to_bytes(net)

    refused(lambda n: setattr(n.blocks[0].mlp_norm, "eps", 1e-6), "eps")
    refused(lambda n: setattr(n.tile_norm, "eps", 1e-6), "eps")
    refused(lambda n: setattr(n.final_norm, "eps", 1e-6), "final_norm")
    refused(lambda n: setattr(n.body[1], "eps", 1e-6), "eps")
    refused(lambda n: setattr(n, "body", nn.Sequential(*n.body, nn.Dropout())), "body")
    refused(lambda n: n.body.__setitem__(2, nn.Tanh()), "body")
    refused(lambda n: n.blocks.append(tiles.Block(8, 4, 16)), "blocks")
    refused(lambda n: n.board_map.mul_(2), "board_map")
    refused(lambda n: setattr(n, "board_head", nn.Linear(8, 18)), "board_head")
    refused(lambda n: setattr(n, "value_head", nn.Linear(32, 2)), "value_head")


def corrupt(data: bytes, at: int, fmt: str, value) -> bytes:
    b = bytearray(data)
    struct.pack_into(fmt, b, at, value)
    return bytes(b)


@pytest.mark.parametrize("change,words", [
    (lambda d: b"CATANTIX" + d[8:], "CATANMLP"),   # not a tiles file: read as an MLP file
    (lambda d: corrupt(d, 8, "<I", 2), "format version 2"),
    (lambda d: corrupt(d, 12, "<I", ce.ENCODE_VERSION + 1), "encode version"),
    (lambda d: corrupt(d, 16, "<I", ce.OBS_SIZE - 1), "OBS_SIZE"),
    (lambda d: corrupt(d, 20, "<I", ce.MASK_SIZE + 1), "MASK_SIZE"),
    (lambda d: corrupt(d, 24, "<I", 0), "hidden must be"),
    (lambda d: corrupt(d, 24, "<I", 9), "bytes"),
    (lambda d: corrupt(d, 32, "<I", 0), "bytes"),
    (lambda d: corrupt(d, 36, "<I", 0), "dim must be"),
    (lambda d: corrupt(d, 40, "<I", 3), "heads must divide"),
    (lambda d: corrupt(d, 44, "<I", 1000), "blocks must be"),
    (lambda d: corrupt(d, 48, "<I", 15), "bytes"),
    (lambda d: d[:-4], "bytes"),
    (lambda d: d + b"\0", "bytes"),
    (lambda d: d[:40], "too short"),
    (lambda d: corrupt(d, export.TILES_HEADER.size + 400, "<f", math.nan), "not finite"),
    (lambda d: corrupt(d, len(d) - 4, "<f", math.inf), "not finite"),
], ids=["magic", "version", "encode", "obs", "mask", "hidden0", "hidden", "value", "dim0",
        "heads", "blocks", "ff", "short", "long", "header", "nan", "inf"])
def test_a_tiles_file_that_does_not_fit_is_refused_saying_why(change, words):
    data = export.to_bytes(build(TileActorCriticNet, hidden=8, layers=2, **SMALL))
    ce.TileNet(data)  # the unchanged file loads
    with pytest.raises(ValueError, match=words):
        export.from_bytes(change(data))
    with pytest.raises(ValueError):
        ce.MlpNet(data)  # never as an MLP


def test_the_mlp_format_is_unchanged_and_an_old_file_still_loads(positions):
    """A version-1 MLP file written by hand to mlp.h's layout (what export.py wrote before the
    tiles format existed) loads, computes torch's logits, and is byte for byte what export.py
    writes today."""
    net = ActorCriticNet(24, 2)
    tensors = [m for layer in net.body if isinstance(layer, (nn.Linear, nn.LayerNorm))
               for m in (layer.weight, layer.bias)]
    tensors += [net.head.weight, net.head.bias, net.value_head.weight, net.value_head.bias]
    old = struct.pack("<8s7I", b"CATANMLP", 1, ce.ENCODE_VERSION, ce.OBS_SIZE, ce.MASK_SIZE,
                      24, 2, 1)
    old += b"".join(t.detach().numpy().astype("<f4").tobytes() for t in tensors)
    assert export.to_bytes(net) == old
    loaded = ce.MlpNet(old)
    assert isinstance(loaded, ce.Network) and isinstance(export.from_bytes(old), ce.MlpNet)
    assert ce.MLP_FORMAT_VERSION == 1 and ce.TILES_FORMAT_VERSION == 1
    logits, value = loaded.forward(positions.obs)
    want, want_value = torch_outputs(net, positions.obs)
    assert relative_error(logits, want) < 1e-5 and relative_error(value, want_value) < 1e-5
    with pytest.raises(ValueError, match="CATANTIL"):
        ce.TileNet(old)


@pytest.mark.parametrize("cls,hidden,layers,sizes", SHAPES)
@pytest.mark.parametrize("sharpen", [0.0, 0.5])
def test_forward_equals_torch(positions, cls, hidden, layers, sizes, sharpen):
    """Untrained (logits about 0), and sharpened: logits up to about 25, like a trained net's
    (the greedy clone's reach about 40 at hidden 256)."""
    net = build(cls, 2, sharpen, hidden=hidden, layers=layers, **sizes)
    obs = np.concatenate([positions.obs, np.zeros((1, ce.OBS_SIZE), np.uint8)])
    assert_forward_equals_torch(net, obs)


def test_forward_checks_its_input_and_the_export_is_a_copy(positions):
    net = build(**SMALL)
    cpp = export.to_cpp(net)
    logits, value = cpp.forward(np.zeros((0, ce.OBS_SIZE), np.uint8))
    assert logits.shape == (0, ce.MASK_SIZE) and value is None
    for bad in (np.zeros(ce.OBS_SIZE, np.uint8), np.zeros((2, ce.OBS_SIZE), np.float32)):
        with pytest.raises(ValueError, match="obs"):
            cpp.forward(bad)
    before, _ = cpp.forward(positions.obs[:5])
    with torch.no_grad():
        net.board_head.bias.add_(1.0)
    after, _ = cpp.forward(positions.obs[:5])
    assert np.array_equal(before, after)


# ---- a net trained a little: behavior cloning of the greedy bot ----------------------------------

@pytest.fixture(scope="module")
def cloned() -> TileActorCriticNet:
    """A tiles actor-critic fit for a few hundred steps on the greedy bot's decisions: weights
    shaped by training (sharp policy, peaked attention), unlike a random init."""
    data = imitation.collect(6, slots=6)
    with torch.random.fork_rng(devices=[]):
        result = imitation.fit(data, arch="tiles", hidden=64, layers=2, epochs=2, batch=128,
                               steps_per_epoch=120, lr=3e-3, patience=5, log=None)
    return result.net.eval()


def test_a_trained_nets_forward_and_log_probs_equal_torchs(cloned, positions):
    assert_forward_equals_torch(cloned, positions.obs)
    out = ce.rollout([export.to_cpp(cloned)], rollout.opponent_lineup("greedy", 8),
                     first_seed=FIRST_SEED, seed=3, threads=2)
    want = torch_log_prob(cloned, out["obs"], out["mask"], out["types"], out["args"])
    assert np.max(np.abs(out["log_prob"] - want)) < 1e-5
    assert np.max(np.abs(np.exp(want - out["log_prob"]) - 1)) < 1e-5
    # Training made it sharp: many moves are near-certain (the untrained net's are not).
    assert np.mean(out["log_prob"] > -0.1) > 0.3


@pytest.mark.skipif(not CLONE.exists(), reason=f"no greedy clone at {CLONE}")
def test_the_greedy_clone_exports_and_plays_as_in_torch(positions):
    net = TileActorCriticNet(256, 2)
    imitation.load_weights(net, CLONE, "tiles", 256, 2)
    net.eval()
    assert_forward_equals_torch(net, positions.obs)
    ep = cpp_rollout.play(export.to_cpp(net), "greedy", 24, first_seed=FIRST_SEED, seed=1,
                          threads=4, record=True)
    want = torch_log_prob(net, ep.obs, ep.mask, ep.types, ep.args)
    assert np.max(np.abs(ep.log_prob - want)) < 1e-5


# ---- ce.rollout and cpp_rollout with tile nets -------------------------------------------------

@pytest.fixture(scope="module")
def mixed_tiles():
    """rollout's MIXED lineup played by two sharpened tile nets, recorded and traced."""
    nets = [build(TileNet, 3, 1.0, hidden=32, layers=2, **SMALL),
            build(TileActorCriticNet, 4, 1.0, hidden=24, layers=1, dim=12, heads=3, ff=8)]
    out = ce.rollout([export.to_cpp(n) for n in nets], MIXED, first_seed=FIRST_SEED, seed=7,
                     threads=3, record=True, trace=True)
    return nets, out


def test_the_recorded_log_probs_are_torchs(mixed_tiles):
    """PPO divides by these: under the same weights, torch must give the same log-probability,
    so the first ratio is 1."""
    nets, out = mixed_tiles
    want = torch_log_prob(nets[0], out["obs"], out["mask"], out["types"], out["args"])
    assert np.max(np.abs(out["log_prob"] - want)) < 1e-5
    assert np.max(np.abs(np.exp(want - out["log_prob"]) - 1)) < 1e-5
    assert (out["log_prob"] <= 0).all()


def test_every_tiles_game_replays_through_game(mixed_tiles):
    """Observations byte for byte, the greedy bot's moves, each net's moves with its own
    log-probability under torch, the results."""
    nets, out = mixed_tiles
    for i in range(len(MIXED)):
        replay_game(i, out, nets)


def test_tiles_episodes_do_not_depend_on_the_thread_count(mixed_tiles):
    nets, _ = mixed_tiles
    handles = [export.to_cpp(n) for n in nets]
    runs = [cpp_rollout.play_lineup(handles, MIXED, first_seed=FIRST_SEED, seed=11,
                                    threads=threads, record=True) for threads in (1, 4, 32)]
    for other in runs[1:]:
        assert_same_episodes(runs[0], other)


def test_a_rollout_may_mix_an_mlp_and_a_tile_net(mixed_tiles):
    nets, _ = mixed_tiles
    mlp = ActorCriticNet(16, 1)
    lineup = np.array([[0, 1, GREEDY, RANDOM], [1, 0, 1, GREEDY]] * 2)
    out = ce.rollout([export.to_cpp(nets[0]), export.to_cpp(mlp)], lineup, first_seed=FIRST_SEED,
                     seed=2, threads=2, trace=True)
    replay_game(0, out, [nets[0], mlp])
    replay_game(1, out, [nets[0], mlp])


# ---- the trainer: arch "tiles" with rollout "cpp" ----------------------------------------------

@pytest.fixture
def small_tiles(monkeypatch):
    """make_net builds tile nets with SMALL tokens."""
    monkeypatch.setattr(reinforce, "TileNet", functools.partial(TileNet, **SMALL))
    monkeypatch.setattr(actor_critic, "TileActorCriticNet",
                        functools.partial(TileActorCriticNet, **SMALL))


def tiny(config_type, **changes):
    settings = dict(updates=3, games_per_update=6, eval_games=8, eval_every=2, hidden=32,
                    layers=1, rollout="cpp", arch="tiles", seed=3)
    return config_type(**{**settings, **changes})


def test_tiles_with_cpp_is_accepted():
    base.Config(arch="tiles", rollout="cpp").check()
    ppo.Config(arch="tiles", rollout="cpp", opponent="league").check()


def test_ppo_with_tiles_trains_in_cpp_from_torchs_log_probs(tmp_path, monkeypatch, small_tiles):
    """step() plays the current tile net in C++ (never the Python loop), the recorded
    log-probabilities are the net's own in torch (PPO's first ratio is 1), and every part of the
    net learns."""
    calls = []
    real = cpp_rollout.play_lineup

    def spy(nets, lineup, *args, **kwargs):
        ep = real(nets, lineup, *args, **kwargs)
        calls.append((list(nets), ep))
        return ep

    monkeypatch.setattr(cpp_rollout, "play_lineup", spy)
    monkeypatch.setattr(base, "play_lineup", lambda *a, **k: pytest.fail("Python loop used"))
    monkeypatch.setattr(base, "play", lambda *a, **k: pytest.fail("Python loop used"))
    trainer = ppo.Trainer(tiny(ppo.Config, opponent="greedy", reward="vp"), tmp_path,
                          rollout_threads=3)
    before = TileActorCriticNet(32, 1, **SMALL)
    before.load_state_dict(trainer.net.state_dict())
    old = {k: v.clone() for k, v in trainer.net.state_dict().items()}
    metrics = trainer.step()
    nets, ep = calls[-1]
    assert isinstance(nets[0], ce.TileNet)
    want = torch_log_prob(before, ep.obs, ep.mask, ep.types, ep.args)
    assert np.max(np.abs(want - ep.log_prob)) < 1e-5
    assert metrics["update"] == 1 and metrics["moves"] > 0 and math.isfinite(metrics["loss"])
    new = trainer.net.state_dict()
    for k in ("tile_embed.weight", "position", "blocks.0.qkv.weight", "board_head.weight",
              "head.weight", "value_head.weight"):
        assert not torch.equal(new[k], old[k]), f"{k} did not change"


def test_ppo_with_tiles_in_cpp_resumes_exactly(tmp_path, small_tiles):
    config = tiny(ppo.Config, updates=3, epochs=2, sgd_minibatches=2)
    straight = ppo.Trainer(config, tmp_path / "straight", rollout_threads=3)
    straight.run(log=None)
    ppo.Trainer(dataclasses.replace(config, updates=1), tmp_path / "resumed",
                rollout_threads=1).run(log=None)
    resumed = ppo.Trainer(config, tmp_path / "resumed", rollout_threads=4)
    assert resumed.update == 1
    resumed.run(log=None)
    assert_same_weights(resumed.net, straight.net)
    assert_same_optimizer(resumed.optimizer, straight.optimizer)
    got = [untimed(x) for x in read_metrics(tmp_path / "resumed")]
    want = [untimed(x) for x in read_metrics(tmp_path / "straight")]
    assert [x["update"] for x in got] == [x["update"] for x in want]
    for g, w in zip(got, want):
        if g["update"] == 1:  # the stopped run evaluated after its last update
            g = {k: v for k, v in g.items() if not k.startswith("eval_")}
            w = {k: v for k, v in w.items() if not k.startswith("eval_")}
        assert g == w, f"update {g['update']}"


LEAGUE = ppo.Config(updates=4, games_per_update=4, eval_games=4, eval_every=2, hidden=16,
                    layers=1, opponent="league", reward="vp", seed=11, learner_seats=2,
                    league_greedy=0.4, league_past=0.6, snapshot_every=1, pool_window=3,
                    max_past=2, eval_past_offset=2, rollout="cpp", arch="tiles", epochs=1,
                    sgd_minibatches=1)


def test_a_cpp_league_of_tile_nets_plays_its_snapshots(tmp_path, monkeypatch, small_tiles):
    seen = []
    real = cpp_rollout.play_lineup

    def spy(nets, lineup, *args, **kwargs):
        seen.append((list(nets), lineup.copy()))
        return real(nets, lineup, *args, **kwargs)

    monkeypatch.setattr(cpp_rollout, "play_lineup", spy)
    trainer = ppo.Trainer(LEAGUE, tmp_path)
    obs = ce.Game(1).observation()[None]
    past_seats = 0
    for update in range(4):
        pool = list(trainer.pool)
        metrics = trainer.step()
        nets, lineup = seen[-1]
        want = league.draw_lineups(LEAGUE, update, pool)
        assert np.array_equal(lineup, want.lineup)
        assert metrics["snapshots"] == list(want.snapshots)
        assert all(isinstance(n, ce.TileNet) for n in nets)
        past_seats += metrics["past_seats"]
        # Each past net is its snapshot's weights (checked by their outputs on one position).
        for net, snapshot in zip(nets[1:], want.snapshots):
            if snapshot is None:
                assert net is nets[0]
                continue
            torch_net = TileActorCriticNet(16, 1, **SMALL)
            torch_net.load_state_dict(league.load_snapshot(tmp_path / "pool", snapshot))
            expected, _ = torch_outputs(torch_net, obs)
            assert relative_error(net.forward(obs)[0], expected) < 1e-5
    assert past_seats > 0
    past, snapshot = trainer.evaluate_past()
    assert snapshot == 2 and past.games == 4 and past.opponent == "update 2"
    result = trainer.evaluate()
    assert result.opponent == "greedy" and result.games == 4


def test_init_from_a_tiles_clone_exports_and_plays(tmp_path, small_tiles):
    """A fresh run from an imitate.py weights file: the net it exports for C++ is the file's
    net, and evaluation plays it in C++."""
    clone = build(TileActorCriticNet, 9, 1.0, hidden=32, layers=1, **SMALL)
    path = tmp_path / "clone.pt"
    imitation.save_weights(path, clone, {"arch": "tiles", "hidden": 32, "layers": 1})
    trainer = ppo.Trainer(tiny(ppo.Config, init_from=str(path), opponent="greedy"),
                          tmp_path / "run")
    assert_same_weights(trainer.net, clone)
    obs = np.stack([ce.Game(s).observation() for s in range(1, 4)])
    logits, value = export.to_cpp(trainer.acting_net).forward(obs)
    want, want_value = torch_outputs(clone, obs)
    assert relative_error(logits, want) < 1e-5 and relative_error(value, want_value) < 1e-5
    result = trainer.evaluate()
    assert result.games == 8 and result.agent_decisions > 0


def test_the_cli_trains_tiles_in_cpp(tmp_path):
    sys.path.insert(0, str(CLI_DIR))
    try:
        import train as train_cli
    finally:
        sys.path.remove(str(CLI_DIR))
    run_dir = tmp_path / "run"
    args = ["ppo", "--run", str(run_dir), "--arch", "tiles", "--rollout", "cpp", "--updates", "1",
            "--games-per-update", "2", "--eval-games", "2", "--hidden", "16", "--layers", "1",
            "--opponent", "greedy", "--epochs", "1", "--sgd-minibatches", "1",
            "--rollout-threads", "2"]
    assert train_cli.main(args) == 0
    saved = ppo.Trainer.saved_config(run_dir)
    assert saved.arch == "tiles" and saved.rollout == "cpp"
    assert [x["update"] for x in read_metrics(run_dir)] == [0, 1]
