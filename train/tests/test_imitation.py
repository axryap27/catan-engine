"""Tests for catan_rl.imitation and train/imitate.py (stage 7): collecting greedy games, fitting,
weights files, and Trainer's init_from."""

import dataclasses
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from catan_rl import actions, actor_critic, imitation, ppo, reinforce
from catan_rl.engine import ce

CLI = Path(__file__).resolve().parents[1] / "imitate.py"
TRAIN_CLI = Path(__file__).resolve().parents[1] / "train.py"


@pytest.fixture(scope="module")
def data():
    return imitation.collect(6, first_seed=imitation.DATA_FIRST_SEED, slots=3)


# ---- collect ----------------------------------------------------------------------------------

def test_shapes_and_dtypes(data):
    n = len(data["types"])
    assert data["obs"].shape == (n, ce.OBS_SIZE) and data["obs"].dtype == np.uint8
    assert data["mask"].shape == (n, ce.MASK_SIZE) and data["mask"].dtype == np.uint8
    for k in ("args", "phases", "game", "seat"):
        assert len(data[k]) == n
    assert data["won"].shape == (6, 4) and data["vp"].shape == (6, 4)
    assert len(set(data["game_seed"])) == 6
    assert data["game_seed"].min() >= imitation.DATA_FIRST_SEED
    assert data["seat"].min() >= 0 and data["seat"].max() <= 3


def test_every_move_is_legal_and_phases_match_obs(data):
    assert data["mask"][np.arange(len(data["mask"])), data["types"]].all()
    assert np.array_equal(data["phases"], actions.phase_of_np(data["obs"]))


def test_replaying_the_moves_reproduces_each_game(data):
    for g, seed in enumerate(data["game_seed"]):
        game = ce.Game(int(seed))
        for r in np.flatnonzero(data["game"] == g):
            assert game.decider == data["seat"][r]
            assert np.array_equal(game.observation(), data["obs"][r])
            assert np.array_equal(game.mask(), data["mask"][r])
            assert game.greedy_action() == (data["types"][r], data["args"][r])
            game.step(int(data["types"][r]), int(data["args"][r]))
        assert game.done
        assert game.vp == data["vp"][g].tolist()
        assert [game.winner == s for s in range(4)] == data["won"][g].tolist()


def test_outcomes_and_grouping(data):
    assert (data["won"].sum(1) <= 1).all()
    assert (data["vp"][data["won"]] >= ce.VICTORY_POINTS_TO_WIN).all()
    assert (np.diff(data["game"]) >= 0).all()
    assert (np.bincount(data["game"]) > 0).all()


def test_collect_is_deterministic():
    a = imitation.collect(3, slots=3)
    b = imitation.collect(3, slots=3)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_collect_rejects_bad_sizes():
    with pytest.raises(ValueError):
        imitation.collect(0)
    with pytest.raises(ValueError):
        imitation.collect(1, slots=0)


def test_dataset_round_trip_and_version(data, tmp_path):
    imitation.save_dataset(tmp_path / "d.npz", data)
    back = imitation.load_dataset(tmp_path / "d.npz")
    assert set(back) == set(data) and all(np.array_equal(back[k], data[k]) for k in data)
    np.savez(tmp_path / "old.npz", format_version=np.int64(0), x=np.zeros(1))
    with pytest.raises(ValueError, match="version"):
        imitation.load_dataset(tmp_path / "old.npz")


def test_returns_are_discounted_final_rewards(data):
    gamma = 0.9
    g = imitation.returns_of(data, gamma)
    for game in range(len(data["game_seed"])):
        for seat in range(4):
            rows = np.flatnonzero((data["game"] == game) & (data["seat"] == seat))
            want = float(data["won"][game, seat]) * gamma ** np.arange(len(rows))[::-1]
            assert np.allclose(g[rows], want, atol=1e-6)


def test_dagger_collect_labels_with_greedy_but_plays_the_agent(data):
    net = actor_critic.make_net("mlp", 16, 1)
    agent = imitation.Agent(net, generator=torch.Generator().manual_seed(0))
    d = imitation.collect(2, first_seed=imitation.DATA_FIRST_SEED + 100, slots=2, agent=agent)
    assert d["mask"][np.arange(len(d["types"])), d["types"]].all()  # greedy's label is legal
    game = ce.Game(int(d["game_seed"][0]))
    agent = imitation.Agent(net, generator=torch.Generator().manual_seed(0))
    # Greedy's label at the first row matches a fresh game's greedy action; the agent plays on.
    assert game.greedy_action() == (d["types"][0], d["args"][0])
    mismatches = 0
    for r in np.flatnonzero(d["game"] == 0)[:50]:
        mismatches += game.greedy_action() != (d["types"][r], d["args"][r])
    assert mismatches > 0  # a random-init agent leaves the greedy trajectory at once


def test_merge_renumbers_games(data, tmp_path):
    other = imitation.collect(2, first_seed=imitation.DATA_FIRST_SEED + 50, slots=2)
    imitation.save_dataset(tmp_path / "a.npz", data)
    imitation.save_dataset(tmp_path / "b.npz", other)
    both = imitation.load_dataset(tmp_path / "a.npz", tmp_path / "b.npz")
    assert len(both["game_seed"]) == 8 and both["game"].max() == 7
    assert len(both["types"]) == len(data["types"]) + len(other["types"])
    assert np.array_equal(both["game"][len(data["types"]):], other["game"] + 6)


# ---- fit --------------------------------------------------------------------------------------

def test_fit_reduces_loss_and_scores_by_section(data):
    result = imitation.fit(data, hidden=32, layers=1, epochs=4, batch=128, patience=10,
                           holdout=0.34, log=None)
    h = result.history
    assert len(h) == 4
    assert h[-1]["train_policy_loss"] < h[0]["train_policy_loss"]
    assert result.best_epoch == 1 + int(np.argmin([r["heldout_policy_loss"] for r in h]))
    assert 0 <= h[-1]["heldout_match"] <= 1 and "heldout_match_edge" in h[-1]
    assert result.header["arch"] == "mlp" and result.header["has_value"]
    assert "epoch" in imitation.format_epoch(h[-1])


def test_fit_overfits_a_tiny_dataset(data):
    keep = np.flatnonzero(data["game"] < 2)[:300]
    tiny = {k: data[k][keep] if k in ("obs", "mask", "types", "args", "phases", "game", "seat")
            else data[k] for k in data}
    tiny["game_seed"], tiny["won"], tiny["vp"], tiny["turns"] = (
        data["game_seed"][:2], data["won"][:2], data["vp"][:2], data["turns"][:2])
    result = imitation.fit(tiny, hidden=128, layers=1, epochs=60, batch=32, lr=3e-3,
                           patience=1000, holdout=0.5, seed=1, log=None)
    last = result.history[-1]
    assert last["train_match"] > 0.9
    assert last["train_policy_loss"] < 0.3


def test_fit_stops_early_and_keeps_the_best_epoch(data):
    result = imitation.fit(data, hidden=16, layers=1, epochs=30, batch=64, lr=1e-2, patience=1,
                           holdout=0.34, log=None)
    assert len(result.history) < 30
    assert result.best_epoch <= len(result.history)


def test_fit_splits_by_board(data, monkeypatch):
    seen = []
    real = imitation._split

    def spy(d, rows, returns):
        seen.append(set(d["game"][rows].tolist()))
        return real(d, rows, returns)
    monkeypatch.setattr(imitation, "_split", spy)
    imitation.fit(data, hidden=8, layers=1, epochs=1, holdout=0.34, log=None)
    held, train = seen[0], seen[1]
    assert len(held) == 2 and train <= set(range(6)) - held  # train sample: no held-out board


def test_fit_needs_two_games():
    with pytest.raises(ValueError):
        imitation.fit(imitation.collect(1), epochs=1, log=None)


def test_fit_is_deterministic(data):
    a = imitation.fit(data, hidden=8, layers=1, epochs=1, log=None)
    b = imitation.fit(data, hidden=8, layers=1, epochs=1, log=None)
    for k, v in a.net.state_dict().items():
        assert torch.equal(v, b.net.state_dict()[k])


@pytest.mark.parametrize("arch", ["mlp", "tiles"])
def test_fit_trains_both_architectures(data, arch):
    result = imitation.fit(data, arch=arch, hidden=16, layers=1, epochs=1, batch=64,
                           steps_per_epoch=2, log=None)
    assert result.header["arch"] == arch and result.net.value_head is not None


# ---- weights files and init_from --------------------------------------------------------------

def tiny_weights(tmp_path, arch="mlp", hidden=16, layers=1, name="w.pt", value=True):
    torch.manual_seed(5)
    net = actor_critic.make_net(arch, hidden, layers) if value else reinforce.PolicyNet(
        hidden, layers)
    with torch.no_grad():
        for p in net.parameters():  # every weight distinct from the (near-zero) init
            p.copy_(torch.randn_like(p) * 0.1)
    path = tmp_path / name
    imitation.save_weights(path, net, {"arch": arch, "hidden": hidden, "layers": layers})
    return path, net


def test_save_load_round_trip(tmp_path):
    path, net = tiny_weights(tmp_path)
    fresh = actor_critic.make_net("mlp", 16, 1)
    header = imitation.load_weights(fresh, path, "mlp", 16, 1)
    assert header["has_value"] and header["hidden"] == 16
    for k, v in net.state_dict().items():
        assert torch.equal(v, fresh.state_dict()[k])


def test_policy_only_net_ignores_the_value_head(tmp_path):
    path, net = tiny_weights(tmp_path)
    policy = reinforce.PolicyNet(16, 1)
    imitation.load_weights(policy, path, "mlp", 16, 1)
    for k, v in policy.state_dict().items():
        assert torch.equal(v, net.state_dict()[k])


def test_critic_needs_a_value_head_in_the_file(tmp_path):
    path, _ = tiny_weights(tmp_path, value=False)
    with pytest.raises(ValueError, match="value head"):
        imitation.load_weights(actor_critic.make_net("mlp", 16, 1), path, "mlp", 16, 1)


@pytest.mark.parametrize("arch,hidden,layers,named", [
    ("tiles", 16, 1, "arch"), ("mlp", 32, 1, "hidden"), ("mlp", 16, 2, "layers")])
def test_mismatch_names_the_setting(tmp_path, arch, hidden, layers, named):
    path, _ = tiny_weights(tmp_path)
    with pytest.raises(ValueError, match=named):
        imitation.load_weights(actor_critic.make_net(arch, hidden, layers), path, arch, hidden,
                               layers)


def test_bad_files_are_value_errors(tmp_path):
    with pytest.raises(ValueError, match="no weights file"):
        imitation.read_weights(tmp_path / "missing.pt")
    (tmp_path / "junk.pt").write_text("junk")
    with pytest.raises(ValueError, match="not a weights file"):
        imitation.read_weights(tmp_path / "junk.pt")
    torch.save({"x": 1}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="not a weights file"):
        imitation.read_weights(tmp_path / "other.pt")


def small(config_type, **kw):
    return config_type(updates=1, games_per_update=2, eval_games=2, eval_every=1, hidden=16,
                       layers=1, opponent="greedy", **kw)


def test_fresh_run_loads_init_from_exactly(tmp_path):
    path, net = tiny_weights(tmp_path)
    t = ppo.Trainer(small(ppo.Config, init_from=str(path)), tmp_path / "run")
    for k, v in net.state_dict().items():
        assert torch.equal(v, t.net.state_dict()[k])


def test_init_from_reaches_the_acting_net_and_the_cpp_rollout(tmp_path):
    """With a learner on another device (cpu:0: two nets on the same CPU) the clone is loaded
    before the acting copy is made, so the games are played by the clone too; and a cpp-rollout
    run starts from it the same way."""
    path, net = tiny_weights(tmp_path)
    for i, extra in enumerate([{}, {"rollout": "cpp"}]):
        t = ppo.Trainer(small(ppo.Config, init_from=str(path), **extra), tmp_path / f"run{i}",
                        "cpu", "cpu:0")
        assert t.acting_net is not t.net
        for k, v in net.state_dict().items():
            assert torch.equal(v, t.net.state_dict()[k].cpu())
            assert torch.equal(v, t.acting_net.state_dict()[k])
        t.run(log=None)  # plays (in C++ for "cpp") and learns from the clone


def test_reinforce_loads_the_policy_part(tmp_path):
    path, net = tiny_weights(tmp_path)
    t = reinforce.Trainer(small(reinforce.Config, init_from=str(path)), tmp_path / "run")
    assert torch.equal(t.net.head.weight, net.head.weight)


def test_trainer_rejects_a_mismatched_or_missing_file(tmp_path):
    path, _ = tiny_weights(tmp_path)
    with pytest.raises(ValueError, match="hidden"):
        ppo.Trainer(dataclasses.replace(small(ppo.Config, init_from=str(path)), hidden=32),
                    tmp_path / "run")
    with pytest.raises(ValueError, match="no weights file"):
        ppo.Trainer(small(ppo.Config, init_from=str(tmp_path / "nope.pt")), tmp_path / "run2")


def test_resume_takes_the_checkpoint_not_the_file(tmp_path):
    path, _ = tiny_weights(tmp_path)
    config = small(ppo.Config, init_from=str(path))
    t = ppo.Trainer(config, tmp_path / "run")
    t.run(log=None)
    trained = {k: v.clone() for k, v in t.net.state_dict().items()}
    torch.save({"header": {}, "state_dict": {}}, path)  # the file is now garbage: not read
    again = ppo.Trainer(dataclasses.replace(config, updates=2), tmp_path / "run")
    for k, v in trained.items():
        assert torch.equal(v, again.net.state_dict()[k])
    with pytest.raises(ValueError, match="init_from"):  # but the setting must be unchanged
        ppo.Trainer(dataclasses.replace(config, init_from="elsewhere.pt"), tmp_path / "run")


def test_init_from_leaves_the_seeded_generators_alone(tmp_path):
    path, _ = tiny_weights(tmp_path)
    a = ppo.Trainer(small(ppo.Config, init_from=str(path)), tmp_path / "a")
    b = ppo.Trainer(small(ppo.Config), tmp_path / "b")
    assert torch.equal(a.agent_gen.get_state(), b.agent_gen.get_state())


def trained_run(tmp_path, config_type=ppo.Config, name="src", **kw):
    t = (ppo.Trainer if config_type is ppo.Config else reinforce.Trainer)(
        small(config_type, **kw), tmp_path / name)
    t.run(log=None)
    return t, tmp_path / name


@pytest.mark.parametrize("as_dir", [True, False])
def test_init_from_a_run_directory_or_checkpoint(tmp_path, as_dir):
    src, run = trained_run(tmp_path)
    source = run if as_dir else run / "checkpoint.pt"
    t = ppo.Trainer(small(ppo.Config, init_from=str(source), seed=7), tmp_path / "new")
    assert t.update == 0 and t.pool == [] and not (tmp_path / "new" / "checkpoint.pt").exists()
    for k, v in src.net.state_dict().items():
        assert torch.equal(v, t.net.state_dict()[k])


def test_init_from_a_clone_file_still_works(tmp_path):
    path, net = tiny_weights(tmp_path)
    header = imitation.read_weights(path)["header"]
    assert header["hidden"] == 16 and "kind" not in header


def test_init_from_a_checkpoint_refuses_other_arch_or_size(tmp_path):
    _, run = trained_run(tmp_path)
    with pytest.raises(ValueError, match=r"hidden: file 16, run 32"):
        ppo.Trainer(dataclasses.replace(small(ppo.Config, init_from=str(run)), hidden=32),
                    tmp_path / "a")
    with pytest.raises(ValueError, match=r"arch: file 'mlp', run 'tiles'"):
        ppo.Trainer(small(ppo.Config, init_from=str(run), arch="tiles"), tmp_path / "b")
    with pytest.raises(ValueError, match=r"layers: file 1, run 2"):
        ppo.Trainer(dataclasses.replace(small(ppo.Config, init_from=str(run)), layers=2),
                    tmp_path / "c")


def test_init_from_a_bad_directory_or_file(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no checkpoint.pt"):
        imitation.read_weights(tmp_path / "empty")
    torch.save({"x": 1}, tmp_path / "o.pt")
    with pytest.raises(ValueError, match="checkpoint"):
        imitation.read_weights(tmp_path / "o.pt")


def test_reinforce_checkpoint_starts_reinforce_but_not_a_critic_run(tmp_path):
    src, run = trained_run(tmp_path, reinforce.Config, "rf")
    t = reinforce.Trainer(small(reinforce.Config, init_from=str(run), seed=3), tmp_path / "rf2")
    for k, v in src.net.state_dict().items():
        assert torch.equal(v, t.net.state_dict()[k])
    with pytest.raises(ValueError, match="no value head"):
        ppo.Trainer(small(ppo.Config, init_from=str(run)), tmp_path / "p")


def test_actor_critic_checkpoint_starts_a_reinforce_run_with_its_policy(tmp_path):
    src, run = trained_run(tmp_path)
    t = reinforce.Trainer(small(reinforce.Config, init_from=str(run)), tmp_path / "rf")
    assert torch.equal(t.net.head.weight, src.net.head.weight)


def test_resume_of_a_checkpoint_started_run_does_not_reload(tmp_path):
    _, src = trained_run(tmp_path)
    config = small(ppo.Config, init_from=str(src), seed=9)
    t = ppo.Trainer(config, tmp_path / "run")
    t.run(log=None)
    trained = {k: v.clone() for k, v in t.net.state_dict().items()}
    shutil.rmtree(src)  # the source is gone: resume must not read it
    again = ppo.Trainer(dataclasses.replace(config, updates=2), tmp_path / "run")
    assert again.update == 1
    for k, v in trained.items():
        assert torch.equal(v, again.net.state_dict()[k])


def test_league_run_starts_from_the_checkpoints_weights(tmp_path):
    src, run = trained_run(tmp_path)
    config = dataclasses.replace(small(ppo.Config, init_from=str(run), snapshot_every=1, seed=4),
                                 opponent="league")
    t = ppo.Trainer(config, tmp_path / "lg", "cpu", "cpu:0")
    for k, v in src.net.state_dict().items():
        assert torch.equal(v, t.net.state_dict()[k].cpu())
        assert torch.equal(v, t.acting_net.state_dict()[k])
    t.run(log=None)
    assert t.pool and t.update == 1


def test_cli_init_from_a_run_directory(tmp_path):
    args = ["ppo", "--updates", "1", "--games-per-update", "2", "--eval-games", "2", "--hidden",
            "16", "--layers", "1", "--opponent", "greedy"]
    r = run_cli(TRAIN_CLI, *args, "--run", "src", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    r = run_cli(TRAIN_CLI, *args, "--run", "new", "--init-from", "src", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    r = run_cli(TRAIN_CLI, *args, "--run", "bad", "--init-from", "src", "--hidden", "32",
                cwd=tmp_path)
    assert r.returncode != 0 and "hidden" in r.stderr


# ---- CLI --------------------------------------------------------------------------------------

def run_cli(script, *args, cwd):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, str(script), *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=300)


def test_cli_collect_fit_eval_and_train(tmp_path):
    r = run_cli(CLI, "collect", "--games", "4", "--slots", "2", "--out", "d.npz", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    r = run_cli(CLI, "fit", "--data", "d.npz", "--out", "w.pt", "--hidden", "16", "--layers", "1",
                "--epochs", "1", "--threads", "1", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "held-out" in r.stdout and (tmp_path / "w.pt").exists()
    r = run_cli(CLI, "eval", "--weights", "w.pt", "--games", "4", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("won") == 4 and "deterministic" in r.stdout
    r = run_cli(TRAIN_CLI, "ppo", "--run", "run", "--updates", "1", "--games-per-update", "2",
                "--eval-games", "2", "--hidden", "16", "--layers", "1", "--opponent", "greedy",
                "--init-from", "w.pt", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    r = run_cli(TRAIN_CLI, "ppo", "--run", "run2", "--hidden", "32", "--init-from", "w.pt",
                cwd=tmp_path)
    assert r.returncode == 2 and "hidden" in r.stderr and "Traceback" not in r.stderr


def test_cli_errors_are_clean(tmp_path):
    r = run_cli(CLI, "eval", "--weights", "missing.pt", cwd=tmp_path)
    assert r.returncode == 2 and "Traceback" not in r.stderr
    assert run_cli(CLI, cwd=tmp_path).returncode == 2


# ---- online fitting ---------------------------------------------------------------------------

def tiny_online(**kw):
    args = dict(arch="mlp", hidden=16, layers=1, steps=6, batch=64, eval_every=3,
                games_per_cycle=2, steps_per_cycle=2, buffer_rows=3000, heldout_games=3,
                slots=3, log=None)
    args.update(kw)
    return imitation.fit_online(**args)


def test_seed_ranges_are_disjoint_and_documented():
    assert 1_000_000 + 64 * 100_000 < imitation.DATA_FIRST_SEED < imitation.ONLINE_FIRST_SEED
    assert imitation.ONLINE_FIRST_SEED < imitation.HELDOUT_FIRST_SEED
    for name in ("DATA_FIRST_SEED", "ONLINE_FIRST_SEED", "HELDOUT_FIRST_SEED"):
        assert name in imitation.__doc__


def test_game_stream_batches_are_legal_and_consistent():
    stream = imitation.GameStream(imitation.ONLINE_FIRST_SEED, slots=3)
    a, b = stream.next(2), stream.next(3)
    assert len(a["game_seed"]) == 2 and len(b["game_seed"]) == 3
    assert not set(a["game_seed"].tolist()) & set(b["game_seed"].tolist())
    for d in (a, b):
        assert d["game_seed"].min() >= imitation.ONLINE_FIRST_SEED
        assert d["mask"][np.arange(len(d["types"])), d["types"]].all()
        assert np.array_equal(d["phases"], actions.phase_of_np(d["obs"]))
        assert (np.bincount(d["game"]) > 0).all() and (d["won"].sum(1) <= 1).all()
    game = ce.Game(int(b["game_seed"][0]))  # replaying the greedy moves reproduces the game
    for r in np.flatnonzero(b["game"] == 0):
        assert game.greedy_action() == (b["types"][r], b["args"][r])
        game.step(int(b["types"][r]), int(b["args"][r]))
    assert game.done and game.vp == b["vp"][0].tolist()


def test_game_stream_equals_collect():
    a = imitation.collect(4, first_seed=imitation.ONLINE_FIRST_SEED, slots=3)
    b = imitation.GameStream(imitation.ONLINE_FIRST_SEED, slots=3).next(4)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_game_stream_dagger_share_of_seats():
    net = actor_critic.make_net("mlp", 16, 1)
    agent = imitation.Agent(net, generator=torch.Generator().manual_seed(0))
    stream = imitation.GameStream(imitation.ONLINE_FIRST_SEED, slots=2, agent=agent, dagger=0.5)
    d = stream.next(2)
    assert d["mask"][np.arange(len(d["types"])), d["types"]].all()  # still legal greedy labels
    none = imitation.GameStream(imitation.ONLINE_FIRST_SEED, slots=2, agent=agent, dagger=0.0)
    ref = imitation.collect(2, first_seed=imitation.ONLINE_FIRST_SEED, slots=2)
    assert np.array_equal(none.next(2)["types"], ref["types"])  # dagger 0: all greedy
    assert len(d["types"]) != len(ref["types"]) or not np.array_equal(d["types"], ref["types"])


def test_replay_buffer_keeps_the_newest_rows():
    buf = imitation.ReplayBuffer(5)
    for start in (0, 3, 6):
        n = 3
        data = {"obs": np.full((n, ce.OBS_SIZE), start, np.uint8),
                "mask": np.zeros((n, ce.MASK_SIZE), np.uint8),
                "types": np.arange(start, start + n, dtype=np.uint8),
                "args": np.zeros(n, np.uint8), "phases": np.zeros(n, np.uint8)}
        buf.add(data, np.arange(start, start + n, dtype=np.float32))
    assert buf.size == 5
    assert sorted(buf.store["types"].tolist()) == [4, 5, 6, 7, 8]
    s = buf.sample(np.random.default_rng(0), 50)
    assert set(s["types"].tolist()) <= {4, 5, 6, 7, 8} and len(s["obs"]) == 50
    buf.add({k: np.zeros((9,) + v.shape[1:], v.dtype) for k, v in buf.store.items()
             if k != "returns"}, np.zeros(9, np.float32))  # bigger than the capacity
    assert buf.size == 5


def test_online_heldout_set_is_fixed_and_disjoint_from_training(monkeypatch):
    held_seen, train_seen = [], []
    real = imitation._split

    def spy(d, rows, returns):
        held_seen.append(d["game_seed"].copy())
        return real(d, rows, returns)
    monkeypatch.setattr(imitation, "_split", spy)
    real_next = imitation.GameStream.next

    def spy_next(self, games, progress=None):
        d = real_next(self, games, progress)
        train_seen.extend(s for s in d["game_seed"].tolist() if s < imitation.HELDOUT_FIRST_SEED)
        return d
    monkeypatch.setattr(imitation.GameStream, "next", spy_next)
    a = tiny_online(seed=0)
    b = tiny_online(seed=1)
    assert np.array_equal(held_seen[0], held_seen[1])  # independent of the run's seed
    assert held_seen[0].min() >= imitation.HELDOUT_FIRST_SEED and len(held_seen[0]) == 3
    assert train_seen and max(train_seen) < imitation.HELDOUT_FIRST_SEED
    assert not set(train_seen) & set(held_seen[0].tolist())
    assert a.history[0]["heldout_policy_loss"] != b.history[0]["heldout_policy_loss"]


def test_online_rejects_a_training_board_in_the_heldout_set():
    with pytest.raises(RuntimeError, match="held-out"):
        tiny_online(first_seed=imitation.HELDOUT_FIRST_SEED)


def test_online_loss_decreases_and_scores_are_reported():
    result = tiny_online(steps=60, eval_every=20, batch=128, lr=3e-3, patience=100)
    h = result.history
    assert [r["step"] for r in h] == [20, 40, 60]
    assert h[-1]["train_policy_loss"] < h[0]["train_policy_loss"]
    assert h[-1]["heldout_policy_loss"] < h[0]["heldout_policy_loss"]
    assert "heldout_match_edge" in h[-1] and "heldout_explained_variance" in h[-1]
    assert result.best_epoch == h[int(np.argmin([r["heldout_policy_loss"] for r in h]))]["step"]
    assert result.header["online"] and result.header["best_step"] == result.best_epoch
    assert "step" in imitation.format_step(h[-1])


def test_online_is_deterministic_on_cpu():
    a, b = tiny_online(), tiny_online()
    for k, v in a.net.state_dict().items():
        assert torch.equal(v, b.net.state_dict()[k])
    assert [r["heldout_policy_loss"] for r in a.history] == \
           [r["heldout_policy_loss"] for r in b.history]


def test_online_stops_early_and_calls_on_best():
    saved = []
    result = tiny_online(steps=200, eval_every=2, lr=0.05, patience=1,
                         on_best=lambda net, header: saved.append(header["best_step"]))
    assert len(result.history) < 100 and saved and saved[-1] == result.best_epoch
    assert next(result.net.parameters()).device.type == "cpu"


def test_online_dagger_runs_and_trains_a_tiles_net():
    result = tiny_online(arch="tiles", dagger=0.5, dagger_start=2, agent_sync=1, steps=6)
    assert result.header["dagger"] == 0.5 and len(result.history) == 2


def test_online_device_option_cpu_and_bad_arguments():
    assert tiny_online(device="cpu", steps=2, eval_every=2).history
    with pytest.raises(ValueError):
        tiny_online(steps=0)
    with pytest.raises(ValueError):
        tiny_online(dagger=1.5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no mps")
def test_online_trains_on_mps():
    result = tiny_online(device="mps", steps=6)
    assert next(result.net.parameters()).device.type == "cpu"
    assert result.history[-1]["heldout_policy_loss"] < 10


def test_cli_fit_online(tmp_path):
    out = tmp_path / "o.pt"
    r = subprocess.run(
        [sys.executable, str(CLI), "fit", "--online", "--arch", "mlp", "--hidden", "16",
         "--layers", "1", "--steps", "4", "--eval-every", "2", "--batch", "64",
         "--buffer-rows", "2000", "--heldout-games", "2", "--games-per-cycle", "2",
         "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "step" in r.stdout and out.exists()
    header = imitation.read_weights(out)["header"]
    assert header["online"] and header["arch"] == "mlp"
    bad = subprocess.run([sys.executable, str(CLI), "fit", "--out", str(out)],
                         capture_output=True, text=True)
    assert bad.returncode == 2 and "--data" in bad.stderr
