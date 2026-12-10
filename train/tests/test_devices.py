"""Tests for playing and learning on two devices: trainer.Trainer's device and learn_device,
train.py's --device and --learn-device.

With two devices the trainer keeps two nets: self.net learns (with the optimizer) on
learn_device, and self.acting_net plays on device, refreshed from self.net after every
optimize(). Two kinds of tests:

- On the CPU, always. learn_device "cpu:0" is another torch.device than "cpu" (on the same
  CPU), so the trainer keeps two nets there too, and the run must be the one-net run bit for
  bit: the same games, metrics, weights, Adam state and checkpoints, resumed or not.
- On mps, skipped where torch.backends.mps.is_available() is False. Learning on mps gives the
  CPU's update up to float rounding; the acting net holds the learner's weights after every
  step; checkpoints hold CPU tensors and resume on either learn device.
"""

import collections
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ac_helpers import assert_same_optimizer, assert_same_weights, read_metrics, untimed
from catan_rl import actor_critic, gae, league, ppo, reinforce
from catan_rl import trainer as base
from catan_rl.policy import Agent
from catan_rl.rollout import Episodes, play
from catan_rl.trainer import on_cpu
from lab_steps import STAGE3, STAGE4

CLI = Path(__file__).resolve().parents[1] / "train.py"
TWO_NETS = "cpu:0"  # another torch.device than "cpu", on the same CPU: two nets, exact
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(),
                               reason="needs an Apple GPU (torch.backends.mps)")
# Adam's eps for comparing an update on mps with one on the CPU, as test_ppo.py's ADAM_EPS: a
# weight whose gradient nearly cancels moves +-lr on the sign of rounding noise with the default
# eps (1e-8), and mps rounds differently from the CPU.
ADAM_EPS = 1e-3

# Small and fast; every algorithm's Config takes these.
SMALL = dict(updates=3, games_per_update=4, eval_games=4, eval_every=2, hidden=32, layers=1,
             opponent="greedy", reward="vp", seed=5, minibatch=100, lr=3e-3)
ALGORITHMS = {  # name: (module, extra settings, mark)
    "reinforce": (reinforce, {}, None),
    "actor-critic": (actor_critic, {}, STAGE3.all_steps),
    "gae": (gae, {"gamma": 0.97, "gae_lambda": 0.9}, STAGE4.all_steps),
    "ppo": (ppo, {"gamma": 0.97, "epochs": 2, "sgd_minibatches": 3}, STAGE4.all_steps),
    "ppo-league": (ppo, {"opponent": "league", "snapshot_every": 1, "learner_seats": 2,
                         "epochs": 2}, STAGE4.all_steps),
    "ppo-tiles": (ppo, {"arch": "tiles", "epochs": 2}, STAGE4.all_steps),
}


def algorithms(*names: str) -> list:
    """pytest params for the named ALGORITHMS, each with its mark (lab steps it needs)."""
    return [pytest.param(name, marks=[m] if (m := ALGORITHMS[name][2]) else [], id=name)
            for name in names]


def make(name: str, run_dir, device: str = "cpu", learn_device: str | None = None,
         **changes) -> base.Trainer:
    module, extra, _ = ALGORITHMS[name]
    config = module.Config(**{**SMALL, **extra, **changes})
    return module.Trainer(config, run_dir, device, learn_device)


def cpu_weights(net: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def assert_equal_state(a: dict, b: dict):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k].cpu(), b[k].cpu()), k


def assert_acting_net_is_the_learners(trainer: base.Trainer):
    """Two nets, the acting one on trainer.device holding exactly the learner's weights."""
    assert trainer.acting_net is not trainer.net
    for p in trainer.acting_net.parameters():
        assert p.device == torch.device(trainer.device.type)
    assert_equal_state(trainer.acting_net.state_dict(), trainer.net.state_dict())


def assert_same_optimizer_state(a: dict, b: dict):
    """Two optimizer state_dicts are equal: hyperparameters, and every state tensor bit for
    bit (compared on the CPU)."""
    assert a["param_groups"] == b["param_groups"]
    assert a["state"].keys() == b["state"].keys()
    for i in a["state"]:
        assert_equal_state(a["state"][i], b["state"][i])


def checkpoint_tensors(path: Path) -> list[torch.Tensor]:
    """Every tensor in a checkpoint, loaded without moving it (map_location None)."""
    found = []

    def walk(x):
        if torch.is_tensor(x):
            found.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    walk(torch.load(path, weights_only=True))
    return found


@needs_mps
def test_learning_on_mps_empties_its_cache_every_update(tmp_path, monkeypatch):
    """Batches of different sizes would otherwise grow mps's cache (and the process) by tens of
    MB per update."""
    calls = []
    real = torch.mps.empty_cache
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: (calls.append(1), real())[1])
    trainer = make("ppo", tmp_path, "cpu", "mps")
    trainer.step()
    trainer.step()
    assert len(calls) == 2


def test_learning_on_the_cpu_leaves_mps_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: pytest.fail("emptied mps's cache"))
    make("ppo", tmp_path / "one").step()
    make("ppo", tmp_path / "two", "cpu", TWO_NETS).step()


# ---- the C++ rollout with a learner of its own ------------------------------------------------------

@pytest.mark.parametrize("name", algorithms("ppo", "ppo-league"))
def test_cpp_rollout_with_two_nets_is_the_one_net_run(tmp_path, name):
    """rollout "cpp" plays (and evaluates) the acting net, exported each update: with a learner
    on another device the whole run is still the one-net run, bit for bit."""
    one = make(name, tmp_path / "one", rollout="cpp")
    two = make(name, tmp_path / "two", "cpu", TWO_NETS, rollout="cpp")
    one.run(log=None)
    two.run(log=None)
    assert [untimed(m) for m in read_metrics(two.run_dir)] == [
        untimed(m) for m in read_metrics(one.run_dir)]
    assert_same_weights(two.net, one.net)
    assert_same_weights(two.acting_net, one.net)


@needs_mps
@pytest.mark.parametrize("name", algorithms("ppo", "ppo-league"))
def test_cpp_rollout_learning_on_mps_trains_and_keeps_the_nets_in_step(tmp_path, name):
    trainer = make(name, tmp_path, "cpu", "mps", rollout="cpp")
    trainer.run(log=None)
    assert trainer.update == SMALL["updates"]
    assert_acting_net_is_the_learners(trainer)


# ---- one device: one net -------------------------------------------------------------------------

def test_by_default_one_device_plays_and_learns_with_one_net(tmp_path):
    for trainer in (make("reinforce", tmp_path / "a"),
                    make("reinforce", tmp_path / "b", "cpu", "cpu")):
        assert trainer.device == trainer.learn_device == torch.device("cpu")
        assert trainer.acting_net is trainer.net
        trainer.sync_acting_net()  # nothing to copy
        assert trainer.acting_net is trainer.net


def test_a_learn_device_of_its_own_keeps_a_second_net(tmp_path):
    """The learner and the optimizer on learn_device; the acting net, a copy, on device, and
    the agent's generator with it. Built once (make_net is called once), with equal weights."""
    trainer = make("reinforce", tmp_path, "cpu", TWO_NETS)
    assert trainer.device == torch.device("cpu") and trainer.learn_device == torch.device(TWO_NETS)
    assert_acting_net_is_the_learners(trainer)
    shared = {id(p) for p in trainer.net.parameters()} & {
        id(p) for p in trainer.acting_net.parameters()}
    assert not shared
    params = [p for group in trainer.optimizer.param_groups for p in group["params"]]
    assert [id(p) for p in params] == [id(p) for p in trainer.net.parameters()]
    assert trainer.agent_gen.device == torch.device("cpu")
    one = make("reinforce", tmp_path / "one")
    assert_same_weights(trainer.acting_net, one.net)


# ---- two nets on the CPU: exactly the one-net run ------------------------------------------------

# Not tiles: the tile net's forward on the CPU is not bitwise repeatable across buffers (the same
# weights on equal observations in another tensor can differ by 1e-7 at a row or two, with
# several threads), so two copies of it, or one run twice, may play different games.
@pytest.mark.parametrize("name", algorithms("reinforce", "actor-critic", "gae", "ppo",
                                            "ppo-league"))
def test_two_nets_train_exactly_as_one(tmp_path, name):
    """A whole run (evaluations, checkpoints, the league's snapshots) with a learner and an
    acting copy is the one-net run, bit for bit."""
    one, two = make(name, tmp_path / "one"), make(name, tmp_path / "two", "cpu", TWO_NETS)
    one.run(log=None)
    two.run(log=None)
    assert [untimed(m) for m in read_metrics(two.run_dir)] == [
        untimed(m) for m in read_metrics(one.run_dir)]
    assert_same_weights(two.net, one.net)
    assert_same_weights(two.acting_net, one.net)
    assert_same_optimizer(two.optimizer, one.optimizer)
    a, b = (torch.load(t.checkpoint_path, weights_only=True) for t in (one, two))
    assert a.keys() == b.keys()
    assert_equal_state(a.pop("net"), b.pop("net"))
    assert_same_optimizer_state(a.pop("optimizer"), b.pop("optimizer"))
    for k in a:
        assert (torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k]), k
    assert league.snapshot_updates(two.pool_dir) == league.snapshot_updates(one.pool_dir)
    for u in league.snapshot_updates(one.pool_dir):
        assert_equal_state(league.load_snapshot(two.pool_dir, u),
                           league.load_snapshot(one.pool_dir, u))


@pytest.mark.parametrize("name", algorithms("reinforce", "ppo", "ppo-league"))
@pytest.mark.parametrize("first,then", [("cpu", TWO_NETS), (TWO_NETS, "cpu")])
def test_resuming_with_another_learn_device_is_exact_on_the_cpu(tmp_path, name, first, then):
    """Stop after one update with one learn device, resume with the other: the same run as
    never stopping (the checkpoint holds the learner's weights and Adam state; the acting net
    is refreshed from them on load)."""
    straight = make(name, tmp_path / "straight", updates=2)
    straight.step()
    want = straight.step()
    stopped = make(name, tmp_path / "run", "cpu", first, updates=2)
    stopped.step()
    stopped.save()
    resumed = make(name, tmp_path / "run", "cpu", then, updates=2)
    assert resumed.update == 1
    assert_same_weights(resumed.acting_net, stopped.net)
    got = resumed.step()
    assert untimed(got) == untimed(want)
    assert_same_weights(resumed.net, straight.net)
    assert_same_weights(resumed.acting_net, straight.net)
    assert_same_optimizer(resumed.optimizer, straight.optimizer)


def test_every_step_plays_with_the_weights_of_the_one_before(tmp_path, monkeypatch):
    """The acting net plays the games (and is the one evaluated); after each step it holds the
    learner's new weights."""
    played = []
    real = base.play

    def spy(agent, *args, **kwargs):
        played.append((agent.net, cpu_weights(agent.net)))
        return real(agent, *args, **kwargs)

    monkeypatch.setattr(base, "play", spy)
    trainer = make("reinforce", tmp_path, "cpu", TWO_NETS)
    for _ in range(3):
        before = cpu_weights(trainer.net)
        trainer.step()
        net, weights = played[-1]
        assert net is trainer.acting_net
        assert_equal_state(weights, before)
        assert_acting_net_is_the_learners(trainer)
        assert not all(torch.equal(v, before[n]) for n, v in cpu_weights(trainer.net).items())
    seen = []
    monkeypatch.setattr(base, "play_match", lambda agent, *a, **kw: seen.append(agent.net))
    trainer.evaluate()
    assert seen == [trainer.acting_net]


def test_league_agents_play_on_the_acting_device(tmp_path, monkeypatch):
    """In a league the learner's agent is the acting net, the frozen copy and the past networks
    hold its weights (or a snapshot's) on the acting device, and snapshots are its weights."""
    seen = []
    real = base.play_lineup

    def spy(agents, lineup, **kwargs):
        seen.append([(a.net, a.device, cpu_weights(a.net)) for a in agents])
        return real(agents, lineup, **kwargs)

    monkeypatch.setattr(base, "play_lineup", spy)
    trainer = make("reinforce", tmp_path, "cpu", TWO_NETS, opponent="league", league_past=1,
                   league_greedy=0, snapshot_every=1, games_per_update=8)
    before = cpu_weights(trainer.net)
    assert trainer.step()["snapshots"] == [None]
    (learner, *past), = seen
    assert learner[0] is trainer.acting_net and learner[1] == torch.device("cpu")
    for net, device, weights in past:
        assert net is not trainer.acting_net and net is not trainer.net
        assert device == torch.device("cpu") and next(net.parameters()).device.type == "cpu"
        assert_equal_state(weights, before)
    assert_equal_state(league.load_snapshot(trainer.pool_dir, 1), cpu_weights(trainer.net))


def test_sync_acting_net_copies_weights_changed_by_hand(tmp_path):
    trainer = make("reinforce", tmp_path, "cpu", TWO_NETS)
    with torch.no_grad():
        for p in trainer.net.parameters():
            p.add_(1.0)
    assert not all(torch.equal(a, b) for a, b in zip(trainer.acting_net.parameters(),
                                                     trainer.net.parameters()))
    trainer.sync_acting_net()
    assert_acting_net_is_the_learners(trainer)


# ---- on_cpu --------------------------------------------------------------------------------------

def test_on_cpu_keeps_cpu_tensors_and_the_state_dicts_shape(tmp_path):
    """CPU tensors are kept (the same objects: saving a CPU run's checkpoint copies nothing);
    dicts keep their type and a module state_dict its _metadata; lists, tuples and plain values
    come through; the result loads into a module and an optimizer."""
    trainer = make("ppo", tmp_path, games_per_update=2)
    trainer.step()
    net_state, opt_state = trainer.net.state_dict(), trainer.optimizer.state_dict()
    got = on_cpu(net_state)
    assert type(got) is collections.OrderedDict and got._metadata == net_state._metadata
    assert all(got[k] is net_state[k] for k in net_state)
    got_opt = on_cpu(opt_state)
    assert got_opt["param_groups"] == opt_state["param_groups"]
    for i, state in opt_state["state"].items():
        assert all(got_opt["state"][i][k] is v for k, v in state.items())
    nested = {"a": [torch.ones(2), (torch.zeros(1), 3)], "b": None, "c": "x"}
    out = on_cpu(nested)
    assert out["a"][0] is nested["a"][0] and type(out["a"][1]) is tuple
    assert out["a"][1][1] == 3 and out["b"] is None and out["c"] == "x"
    copy.deepcopy(trainer.net).load_state_dict(got)
    trainer.optimizer.load_state_dict(got_opt)


# ---- mps -----------------------------------------------------------------------------------------

def played_episodes(name: str, run_dir) -> Episodes:
    """A batch of 6 games against greedy bots, played on the CPU by the untrained net of
    `name`'s config."""
    trainer = make(name, run_dir)
    return play(Agent(trainer.net, generator=torch.Generator().manual_seed(1)), "greedy",
                games=6, first_seed=123, generator=torch.Generator().manual_seed(2),
                record=True)


@needs_mps
@pytest.mark.parametrize("name", algorithms("reinforce", "actor-critic", "gae", "ppo",
                                            "ppo-tiles"))
def test_an_update_on_mps_is_the_cpus_up_to_rounding(tmp_path, name):
    """The same games, one optimize() learning on the CPU and one on mps (from the same
    weights): the same weights and statistics up to float32 rounding, the step itself far
    larger than the difference. The learner and its Adam state are on mps, the acting net on
    the CPU."""
    episodes = played_episodes(name, tmp_path / "play")
    results = {}
    for learn in ("cpu", "mps"):
        trainer = make(name, tmp_path / learn, "cpu", learn)
        for group in trainer.optimizer.param_groups:
            group["eps"] = ADAM_EPS
        start = cpu_weights(trainer.net)
        stats = trainer.optimize(episodes)
        results[learn] = (cpu_weights(trainer.net), stats)
        if learn == "mps":
            assert all(p.device.type == "mps" for p in trainer.net.parameters())
            assert all(v.device.type == "mps" for s in trainer.optimizer.state.values()
                       for v in s.values() if v.dim() > 0)
            assert all(p.device.type == "cpu" for p in trainer.acting_net.parameters())
    (cpu, cpu_stats), (mps, mps_stats) = results["cpu"], results["mps"]
    step = max(float((cpu[k] - start[k]).abs().max()) for k in start)
    assert step > 100 * 1e-5  # so the tolerance below is small next to the update
    for k in cpu:
        torch.testing.assert_close(mps[k], cpu[k], rtol=1e-4, atol=1e-5, msg=k)
    assert mps_stats.keys() == cpu_stats.keys()
    for k, v in cpu_stats.items():
        if isinstance(v, float) and np.isnan(v):
            assert np.isnan(mps_stats[k]), k
        else:
            assert mps_stats[k] == pytest.approx(v, rel=1e-3, abs=1e-5), k


@needs_mps
@pytest.mark.parametrize("name", algorithms("reinforce", "ppo", "ppo-league"))
def test_on_mps_the_acting_net_is_the_learners_after_every_step(tmp_path, name):
    """From the start, after every step and after a resume: the acting net, on the CPU, holds
    exactly the learner's (mps) weights; a league's snapshots are those weights."""
    trainer = make(name, tmp_path, "cpu", "mps")
    assert_acting_net_is_the_learners(trainer)
    for _ in range(2):
        trainer.step()
        assert_acting_net_is_the_learners(trainer)
        assert all(p.device.type == "mps" for p in trainer.net.parameters())
        for u in league.snapshot_updates(trainer.pool_dir):
            if u == trainer.update:
                assert_equal_state(league.load_snapshot(trainer.pool_dir, u),
                                   cpu_weights(trainer.net))
    result = trainer.evaluate()
    assert result.games == trainer.config.eval_games
    trainer.save()
    resumed = make(name, tmp_path, "cpu", "mps")
    assert_acting_net_is_the_learners(resumed)
    assert_equal_state(resumed.net.state_dict(), trainer.net.state_dict())


@needs_mps
@pytest.mark.parametrize("name", algorithms("reinforce", "ppo"))
@pytest.mark.parametrize("first,then", [("mps", "cpu"), ("cpu", "mps")])
def test_a_checkpoint_resumes_on_the_other_learn_device(tmp_path, name, first, then):
    """A checkpoint holds CPU tensors only, whatever the learn device. Resumed on the other
    learn device: the learner's weights and Adam state are the saved ones bit for bit, on the
    new learner's device, so the next batch of games is exactly the one an uninterrupted run
    plays, and the update after it differs only by rounding."""
    stopped = make(name, tmp_path / "run", "cpu", first)
    for group in stopped.optimizer.param_groups:
        group["eps"] = ADAM_EPS  # saved with the optimizer: the resumed run uses it too
    stopped.step()
    stopped.save()
    assert all(t.device.type == "cpu" for t in checkpoint_tensors(stopped.checkpoint_path))

    resumed = make(name, tmp_path / "run", "cpu", then)
    assert resumed.update == 1 and resumed.learn_device == torch.device(then)
    assert_equal_state(resumed.net.state_dict(), stopped.net.state_dict())
    assert_equal_state(resumed.acting_net.state_dict(), stopped.net.state_dict())
    assert_same_optimizer_state(stopped.optimizer.state_dict(), resumed.optimizer.state_dict())
    assert all(v.device.type == torch.device(then).type
               for s in resumed.optimizer.state.values() for v in s.values() if v.dim() > 0)

    want = stopped.step()  # the uninterrupted run, on its own learn device
    got = resumed.step()
    for k in ("games", "moves", "win_rate", "mean_vp", "mean_turns", "capped", "reward"):
        assert got[k] == want[k], k
    a, b = cpu_weights(resumed.net), cpu_weights(stopped.net)
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=1e-4, atol=1e-5, msg=k)


# ---- train.py ------------------------------------------------------------------------------------

def import_cli():
    sys.path.insert(0, str(CLI.parent))
    try:
        import train as train_cli
    finally:
        sys.path.remove(str(CLI.parent))
    return train_cli


CLI_ARGS = ["--updates", "1", "--games-per-update", "2", "--eval-games", "2", "--hidden", "16",
            "--opponent", "greedy"]


def spy_on_trainers(monkeypatch, train_cli) -> list[base.Trainer]:
    made = []

    class Spy(reinforce.Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setitem(train_cli.ALGORITHMS, "reinforce", Spy)
    return made


def test_learn_device_is_passed_on_and_not_a_setting_of_the_run(tmp_path, monkeypatch):
    """--learn-device reaches the Trainer (default: --device), and the run's saved config has
    no trace of it: a resume may learn elsewhere."""
    train_cli = import_cli()
    made = spy_on_trainers(monkeypatch, train_cli)
    run_dir = tmp_path / "run"
    assert train_cli.main(["reinforce", "--run", str(run_dir), *CLI_ARGS,
                           "--learn-device", TWO_NETS]) == 0
    assert made[-1].device == torch.device("cpu")
    assert made[-1].learn_device == torch.device(TWO_NETS)
    assert made[-1].acting_net is not made[-1].net
    saved = torch.load(run_dir / "checkpoint.pt", weights_only=True)["config"]
    assert not {"device", "learn_device"} & set(saved)
    assert train_cli.main(["reinforce", "--run", str(run_dir), "--updates", "2"]) == 0
    assert made[-1].learn_device == made[-1].device == torch.device("cpu")
    assert made[-1].acting_net is made[-1].net
    assert [m["update"] for m in read_metrics(run_dir)] == [0, 1, 2]


@pytest.mark.parametrize("algorithm", ["reinforce", "actor-critic", "gae", "ppo"])
def test_every_algorithm_has_a_learn_device_flag(algorithm):
    parser = import_cli().build_parser()
    args = parser.parse_args([algorithm, "--run", "x"])
    assert args.device == "cpu" and args.learn_device is None
    args = parser.parse_args([algorithm, "--run", "x", "--learn-device", "mps"])
    assert args.learn_device == "mps"


@pytest.mark.parametrize("flag", ["--device", "--learn-device"])
def test_a_device_torch_cannot_use_is_one_line_and_status_2(tmp_path, flag, capsys):
    run_dir = tmp_path / "run"
    assert import_cli().main(["reinforce", "--run", str(run_dir), *CLI_ARGS,
                              flag, "bogus"]) == 2
    err = capsys.readouterr().err.strip()
    assert err.startswith(f"error: {flag} bogus:") and "\n" not in err
    assert not run_dir.exists()


@needs_mps
def test_learning_on_mps_from_the_cli_resumes_on_the_cpu(tmp_path, monkeypatch):
    train_cli = import_cli()
    made = spy_on_trainers(monkeypatch, train_cli)
    run_dir = tmp_path / "run"
    assert train_cli.main(["reinforce", "--run", str(run_dir), *CLI_ARGS,
                           "--learn-device", "mps"]) == 0
    assert made[-1].learn_device == torch.device("mps")
    assert train_cli.main(["reinforce", "--run", str(run_dir), "--updates", "2"]) == 0
    assert made[-1].learn_device == torch.device("cpu")
    assert [m["update"] for m in read_metrics(run_dir)] == [0, 1, 2]
