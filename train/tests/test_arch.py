"""Tests for the network architecture option (Config.arch, --arch) and catan_rl.tiles.

The tile nets first, on their own: shapes, a near-uniform start, determinism, which parts of the
observation each part reads, the shared tile encoder (permuting two tiles and their positions
permutes their tokens) and the board logits' wiring. Then the plumbing: every algorithm's
make_net builds the chosen architecture (the MLP exactly as before), trains a step with it, and
resumes exactly; a checkpoint records the architecture and resuming with another is refused;
the CLI. Most nets here use tiny tokens (SMALL) to stay fast.
"""

import dataclasses
import functools
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ac_helpers import assert_same_optimizer, assert_same_weights, read_metrics, untimed
from catan_rl import actions, actor_critic, gae, ppo, reinforce, tiles
from catan_rl.engine import ce
from catan_rl.policy import Agent, PolicyNet
from catan_rl.tiles import TileActorCriticNet, TileNet
from lab_steps import STAGE3, STAGE4

SMALL = {"dim": 8, "heads": 2, "ff": 16}


def build(cls=TileNet, seed: int = 0, hidden: int = 32, layers: int = 1, **sizes):
    """A tile net with SMALL tokens (unless `sizes` says otherwise), built under a fixed torch
    seed without touching the global RNG state."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return cls(hidden, layers, **{**SMALL, **sizes})


def no_grad(fn, *args):
    with torch.no_grad():
        return fn(*args)


@pytest.fixture(scope="module")
def net() -> TileNet:
    return build()


# ---- the tile nets ------------------------------------------------------------------------------

def test_shapes_and_dtypes(net, positions):
    obs = torch.from_numpy(positions.obs)
    n = len(positions)
    logits = no_grad(net, obs)
    assert logits.shape == (n, ce.MASK_SIZE) and logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert no_grad(net.features, obs).shape == (n, 32)
    assert no_grad(net.tile_tokens, obs).shape == (n, 19, SMALL["dim"])
    assert no_grad(net, obs[:1]).shape == (1, ce.MASK_SIZE)
    assert no_grad(net, obs[:0]).shape == (0, ce.MASK_SIZE)


def test_uint8_and_float_obs_give_the_same_logits(net, positions):
    u8 = no_grad(net, torch.from_numpy(positions.obs))
    f32 = no_grad(net, torch.from_numpy(positions.obs).float())
    torch.testing.assert_close(u8, f32, rtol=1e-6, atol=1e-6)


def test_logits_and_value_share_one_pass(positions):
    ac = build(TileActorCriticNet)
    obs = torch.from_numpy(positions.obs)
    logits, value = no_grad(ac.logits_and_value, obs)
    assert torch.equal(logits, no_grad(ac, obs))
    assert value.shape == (len(positions),) and value.dtype == torch.float32
    torch.testing.assert_close(value, no_grad(lambda o: ac.value_head(ac.features(o)), obs)[:, 0])


def test_the_default_sizes():
    """hidden and layers size the trunk; DIM, HEADS, BLOCKS and FF the tokens. Far fewer weights
    than the MLP."""
    with torch.random.fork_rng(devices=[]):
        net, mlp = TileNet(), PolicyNet()
    assert net.tile_embed.in_features == 102 == ce.OBS_SECTIONS["tiles"][2]
    assert net.tile_embed.out_features == tiles.DIM and net.position.shape == (19, tiles.DIM)
    assert len(net.blocks) == tiles.BLOCKS
    assert all(b.heads == tiles.HEADS and b.mlp_in.out_features == tiles.FF for b in net.blocks)
    trunk = [m for m in net.body if isinstance(m, torch.nn.Linear)]
    assert [m.out_features for m in trunk] == [256, 256] and net.head.in_features == 256
    assert trunk[0].in_features == 2 * tiles.DIM + ce.OBS_SIZE - ce.OBS_SECTIONS["self"][0]
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert count(net) < count(mlp) / 2


@pytest.mark.parametrize("hidden,layers", [(16, 1), (48, 3)])
def test_hidden_and_layers_size_the_trunk(hidden, layers):
    net = build(hidden=hidden, layers=layers)
    trunk = [m for m in net.body if isinstance(m, torch.nn.Linear)]
    assert len(trunk) == layers and all(m.out_features == hidden for m in trunk)
    norms = [m for m in net.body if isinstance(m, torch.nn.LayerNorm)]
    assert len(norms) == layers
    assert net.head.in_features == hidden and net.head.out_features == ce.MASK_SIZE


def test_heads_must_divide_dim():
    with pytest.raises(ValueError):
        build(dim=10, heads=4)


def test_output_layers_start_small():
    """Both output layers (and the critic's): orthogonal with gain 0.01, zero bias."""
    ac = build(TileActorCriticNet, seed=4)
    for layer in (ac.head, ac.board_head, ac.value_head):
        w = layer.weight.detach().double()
        small = min(w.shape)
        gram = w @ w.T if w.shape[0] == small else w.T @ w
        torch.testing.assert_close(gram, 1e-4 * torch.eye(small, dtype=torch.float64),
                                   rtol=0, atol=1e-9)
        assert torch.count_nonzero(layer.bias) == 0


def test_untrained_net_plays_like_zero_logits(positions):
    """As for PolicyNet (test_policy.py), with the default sizes: logits about 0, each legal
    move's log-probability and each row's entropy close to the random bot's; values about 0."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        ac = TileActorCriticNet()
    logits, value = no_grad(ac.logits_and_value, torch.from_numpy(positions.obs))
    assert logits.abs().max().item() < 0.1
    assert value.abs().max().item() < 0.1
    mask = torch.from_numpy(positions.mask)
    phases = torch.from_numpy(positions.phases)
    rows = torch.tensor([i for i, moves in enumerate(positions.legal) for _ in moves])
    types = torch.tensor([t for moves in positions.legal for t, _ in moves])
    args = torch.tensor([a for moves in positions.legal for _, a in moves])
    lp_net, h_net = actions.log_prob_entropy(logits[rows], mask[rows], phases[rows], types, args)
    lp_zero, h_zero = actions.log_prob_entropy(
        torch.zeros(len(rows), ce.MASK_SIZE), mask[rows], phases[rows], types, args)
    assert (lp_net - lp_zero).abs().max().item() < 0.4
    assert (h_net - h_zero).abs().max().item() < 0.2


def test_a_seed_fixes_the_weights_and_the_outputs(positions):
    a, b, c = build(seed=5), build(seed=5), build(seed=6)
    assert_same_weights(a, b)
    assert any(not torch.equal(x, y) for x, y in zip(a.state_dict().values(),
                                                    c.state_dict().values()))
    obs = torch.from_numpy(positions.obs)
    assert torch.equal(no_grad(a, obs), no_grad(b, obs))
    assert torch.equal(no_grad(a, obs), no_grad(a, obs))


def test_the_critic_adds_a_value_head_to_the_same_actor():
    """Like ActorCriticNet: built under one seed, its actor is exactly that seed's TileNet."""
    policy, ac = build(seed=7), build(TileActorCriticNet, seed=7)
    sd = ac.state_dict()
    assert set(sd) == set(policy.state_dict()) | {"value_head.weight", "value_head.bias"}
    for k, v in policy.state_dict().items():
        assert torch.equal(sd[k], v), k


def test_the_board_map_is_a_constant_not_a_weight(net):
    assert "board_map" not in net.state_dict()
    assert all(p is not net.board_map for p in net.parameters())


# ---- what each part reads ------------------------------------------------------------------------

TILE_BYTES = ce.OBS_SECTIONS["self"][0]  # the tile block is bytes 0 .. TILE_BYTES - 1


def test_tokens_read_only_the_tile_block(net, positions):
    obs = torch.from_numpy(positions.obs[:32]).clone()
    tokens = no_grad(net.tile_tokens, obs)
    features = no_grad(net.features, obs)
    rest = obs.clone()
    rest[:, TILE_BYTES:] = torch.randint(0, 4, rest[:, TILE_BYTES:].shape, dtype=torch.uint8)
    assert torch.equal(no_grad(net.tile_tokens, rest), tokens)
    assert not torch.allclose(no_grad(net.features, rest), features)  # the trunk reads the rest
    board = obs.clone()
    board[:, 5 * 102 + 17] ^= 1  # tile 5's robber flag
    changed = no_grad(net.tile_tokens, board)
    # Attention mixes the tiles: every token sees the change, not just tile 5's.
    assert all(not torch.allclose(changed[:, h], tokens[:, h]) for h in range(19))


@pytest.mark.parametrize("i,j", [(0, 1), (3, 18), (9, 12)])
def test_the_tile_encoder_is_shared(positions, i, j):
    """Swap two tiles' feature rows AND their position embeddings: their final tokens swap and
    every other token stays, so every tile goes through the same weights. The pooled features
    don't change."""
    net = build(seed=2)
    obs = torch.from_numpy(positions.obs[:64])
    tokens = no_grad(net.tile_tokens, obs)
    features = no_grad(net.features, obs)

    swapped = obs.clone()
    rows = swapped[:, :TILE_BYTES].view(-1, 19, 102)
    rows[:, [i, j]] = rows[:, [j, i]]
    with torch.no_grad():
        net.position[[i, j]] = net.position[[j, i]].clone()
    got = no_grad(net.tile_tokens, swapped)
    perm = list(range(19))
    perm[i], perm[j] = j, i
    torch.testing.assert_close(got, tokens[:, perm], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(no_grad(net.features, swapped), features, rtol=1e-4, atol=1e-5)


def test_the_board_map_follows_the_topology():
    """Settlement and city vertex v: mean over the (tile, corner) pairs at v; road edge e: mean
    over the (tile, side) pairs on e; robber tile h: tile h's own score; nothing else."""
    topo = ce.topology()
    sec = ce.MASK_SECTIONS
    m = tiles.board_map().view(19, tiles.BOARD_SCORES, ce.MASK_SIZE)
    want = torch.zeros_like(m)
    for name, offset, parts in (("settlement", 0, topo["hex_vertices"]),
                                ("city", 6, topo["hex_vertices"]),
                                ("edge", 12, topo["hex_edges"])):
        at, size = sec[name]
        for target in range(size):
            pairs = [(h, k) for h in range(19) for k, x in enumerate(parts[h]) if x == target]
            assert 1 <= len(pairs) <= (3 if name != "edge" else 2), (name, target)
            for h, k in pairs:
                want[h, offset + k, at + target] = 1 / len(pairs)
    for h in range(19):
        want[h, 18, sec["tile"][0] + h] = 1
    torch.testing.assert_close(m, want, rtol=0, atol=1e-7)


def test_the_logits_are_the_head_plus_the_board_logits(positions):
    """Each settlement entry gets the mean of its tiles' corner scores, each road entry the mean
    of its tiles' side scores, each tile entry its own robber score; the other sections only
    the head's."""
    net = build(seed=3)
    with torch.no_grad():  # make the board scores large enough to see
        net.board_head.weight.normal_()
        net.board_head.bias.normal_()
    obs = torch.from_numpy(positions.obs[:8])
    logits = no_grad(net, obs)
    base_logits = no_grad(lambda o: net.head(net.features(o)), obs)
    scores = no_grad(lambda o: net.board_head(net.tile_tokens(o)), obs)  # (8, 19, 19)
    topo = ce.topology()
    want = base_logits.clone()
    sec = {name: at for name, (at, _) in ce.MASK_SECTIONS.items()}
    for v in range(54):
        pairs = [(h, c) for h in range(19) for c, x in enumerate(topo["hex_vertices"][h]) if x == v]
        want[:, sec["settlement"] + v] += sum(scores[:, h, c] for h, c in pairs) / len(pairs)
        want[:, sec["city"] + v] += sum(scores[:, h, 6 + c] for h, c in pairs) / len(pairs)
    for e in range(72):
        pairs = [(h, s) for h in range(19) for s, x in enumerate(topo["hex_edges"][h]) if x == e]
        want[:, sec["edge"] + e] += sum(scores[:, h, 12 + s] for h, s in pairs) / len(pairs)
    want[:, sec["tile"]:sec["tile"] + 19] += scores[:, :, 18]
    torch.testing.assert_close(logits, want, rtol=1e-5, atol=1e-5)


# ---- playing ------------------------------------------------------------------------------------

@pytest.mark.parametrize("deterministic", [False, True])
def test_an_agent_plays_legal_moves_with_a_tile_net(net, positions, deterministic):
    agent = Agent(net, generator=torch.Generator().manual_seed(1), deterministic=deterministic)
    types, args, log_prob = agent.act(positions.obs, positions.mask)
    assert types.dtype == np.int64 and args.dtype == np.int64 and log_prob.dtype == np.float32
    for i, move in enumerate(zip(types.tolist(), args.tolist())):
        assert move in positions.legal[i], (i, move)
    obs = torch.from_numpy(positions.obs)
    want, _ = actions.log_prob_entropy(no_grad(net, obs), torch.from_numpy(positions.mask),
                                       torch.from_numpy(positions.phases),
                                       torch.from_numpy(types), torch.from_numpy(args))
    np.testing.assert_allclose(log_prob, want.numpy(), rtol=1e-4, atol=1e-4)


# ---- every algorithm builds, trains and resumes the chosen architecture -------------------------

ALGORITHMS = {
    "reinforce": (reinforce, PolicyNet, TileNet, []),
    "actor-critic": (actor_critic, actor_critic.ActorCriticNet, TileActorCriticNet,
                     [STAGE3.all_steps]),
    "gae": (gae, actor_critic.ActorCriticNet, TileActorCriticNet, [STAGE4.all_steps]),
    "ppo": (ppo, actor_critic.ActorCriticNet, TileActorCriticNet, [STAGE4.all_steps]),
}


def each_algorithm():
    return [pytest.param(name, marks=marks, id=name)
            for name, (_, _, _, marks) in ALGORITHMS.items()]


def tiny(module, **changes):
    settings = dict(updates=2, games_per_update=2, eval_games=2, eval_every=1, hidden=16,
                    layers=1, opponent="greedy", reward="vp", seed=3, minibatch=128)
    return module.Config(**{**settings, **changes})


@pytest.fixture
def small_tiles(monkeypatch):
    """make_net builds tile nets with SMALL tokens."""
    monkeypatch.setattr(reinforce, "TileNet", functools.partial(TileNet, **SMALL))
    monkeypatch.setattr(actor_critic, "TileActorCriticNet",
                        functools.partial(TileActorCriticNet, **SMALL))


def built_under_seed(cls, seed, *args):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return cls(*args)


@pytest.mark.parametrize("algorithm", each_algorithm())
def test_arch_defaults_to_the_mlp_built_exactly_as_before(tmp_path, algorithm):
    module, mlp_type, _, _ = ALGORITHMS[algorithm]
    config = tiny(module)
    assert config.arch == "mlp"
    trainer = module.Trainer(config, tmp_path)
    assert type(trainer.net) is mlp_type
    assert_same_weights(trainer.net, built_under_seed(mlp_type, 3, 16, 1))


@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
def test_arch_tiles_builds_a_tile_net(tmp_path, algorithm):
    """With the default token sizes; the critic algorithms get the one with a value head."""
    module, _, tile_type, _ = ALGORITHMS[algorithm]
    trainer = module.Trainer(tiny(module, arch="tiles"), tmp_path)
    assert type(trainer.net) is tile_type
    assert trainer.net.tile_embed.out_features == tiles.DIM
    assert_same_weights(trainer.net, built_under_seed(tile_type, 3, 16, 1))


@pytest.mark.parametrize("algorithm", each_algorithm())
def test_every_algorithm_trains_a_step_with_tiles(tmp_path, small_tiles, algorithm):
    module = ALGORITHMS[algorithm][0]
    # 4 games: with 2, both can end on the same VP, and REINFORCE's advantages are all 0.
    trainer = module.Trainer(tiny(module, arch="tiles", games_per_update=4), tmp_path)
    before = {k: v.clone() for k, v in trainer.net.state_dict().items()}
    metrics = trainer.step()
    assert metrics["update"] == 1 and metrics["moves"] > 0
    for key in ("loss", "entropy", "grad_norm"):
        assert np.isfinite(metrics[key]), key
    assert metrics["grad_norm"] > 0
    after = trainer.net.state_dict()
    for k in ("tile_embed.weight", "position", "blocks.0.qkv.weight", "board_head.weight",
              "head.weight"):
        assert not torch.equal(after[k], before[k]), f"{k} did not change"


@STAGE4.all_steps
def test_a_tiles_run_resumes_exactly(tmp_path, small_tiles):
    """PPO with tiles: stopping after one update and resuming gives the same weights, optimizer
    state and metrics as never stopping."""
    stop = 1
    config = tiny(ppo, arch="tiles", updates=2, epochs=2, sgd_minibatches=2)
    straight = ppo.Trainer(config, tmp_path / "straight")
    straight.run(log=None)
    ppo.Trainer(dataclasses.replace(config, updates=stop), tmp_path / "resumed").run(log=None)
    resumed = ppo.Trainer(config, tmp_path / "resumed")
    assert resumed.update == stop
    resumed.run(log=None)
    assert_same_weights(resumed.net, straight.net)
    assert_same_optimizer(resumed.optimizer, straight.optimizer)
    got = [untimed(x) for x in read_metrics(tmp_path / "resumed")]
    want = [untimed(x) for x in read_metrics(tmp_path / "straight")]
    assert got == want  # eval_every 1: the stopped run evaluated where the straight one did


@pytest.mark.parametrize("first,then", [("tiles", "mlp"), ("mlp", "tiles")])
def test_resuming_with_another_arch_is_refused(tmp_path, small_tiles, first, then):
    reinforce.Trainer(tiny(reinforce, arch=first), tmp_path).save()
    assert reinforce.Trainer.saved_config(tmp_path).arch == first
    with pytest.raises(ValueError) as exc:
        reinforce.Trainer(tiny(reinforce, arch=then), tmp_path)
    assert "arch" in str(exc.value)
    resumed = reinforce.Trainer(tiny(reinforce, arch=first), tmp_path)
    assert type(resumed.net) is (TileNet if first == "tiles" else PolicyNet)


def test_a_checkpoint_from_before_arch_resumes_as_an_mlp(tmp_path):
    """Checkpoints written before Config had `arch` hold no such key: they are MLP runs."""
    config = tiny(reinforce)
    reinforce.Trainer(config, tmp_path).save()
    path = tmp_path / "checkpoint.pt"
    checkpoint = torch.load(path, weights_only=True)
    del checkpoint["config"]["arch"]
    torch.save(checkpoint, path)
    assert reinforce.Trainer.saved_config(tmp_path) == config
    assert type(reinforce.Trainer(config, tmp_path).net) is PolicyNet


# ---- the CLI ------------------------------------------------------------------------------------

CLI = Path(__file__).resolve().parents[1] / "train.py"


def cli(*args, cwd: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, str(CLI), *map(str, args)], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=300)


@pytest.fixture(scope="module")
def parser():
    """train.py's argument parser, loaded in this process."""
    spec = importlib.util.spec_from_file_location("train_cli_for_arch_tests", CLI)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_parser()


@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
def test_every_algorithm_has_an_arch_flag(parser, capsys, algorithm):
    assert parser.parse_args([algorithm, "--run", "r", "--arch", "tiles"]).arch == "tiles"
    assert not hasattr(parser.parse_args([algorithm, "--run", "r"]), "arch")  # not given
    with pytest.raises(SystemExit):
        parser.parse_args([algorithm, "--help"])
    assert "--arch {mlp,tiles}" in capsys.readouterr().out


def test_an_unknown_arch_is_a_usage_error(tmp_path):
    r = cli("ppo", "--run", tmp_path / "run", "--arch", "transformer", cwd=tmp_path)
    assert r.returncode == 2 and "--arch" in r.stderr and "Traceback" not in r.stderr
    assert not (tmp_path / "run").exists()


@STAGE4.all_steps
def test_the_cli_trains_resumes_and_keeps_the_arch(tmp_path):
    run_dir = tmp_path / "run"
    r = cli("ppo", "--run", run_dir, "--arch", "tiles", "--updates", "1",
            "--games-per-update", "2", "--eval-games", "2", "--hidden", "16", "--layers", "1",
            "--opponent", "greedy", "--epochs", "1", "--sgd-minibatches", "1", "--threads", "1",
            cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert ppo.Trainer.saved_config(run_dir).arch == "tiles"
    r = cli("ppo", "--run", run_dir, "--updates", "2", "--threads", "1", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert ppo.Trainer.saved_config(run_dir).arch == "tiles"
    assert [x["update"] for x in read_metrics(run_dir)] == [0, 1, 2]
    before = (run_dir / "checkpoint.pt").read_bytes()
    r = cli("ppo", "--run", run_dir, "--arch", "mlp", cwd=tmp_path)
    assert r.returncode == 2 and "arch" in r.stderr and "Traceback" not in r.stderr
    assert (run_dir / "checkpoint.pt").read_bytes() == before
