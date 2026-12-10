"""Tests for train/evaluate.py (the evaluation CLI), the trainer's eval_deterministic flag and the
sweep summary's top-move columns. Tiny networks and a handful of games throughout."""

import dataclasses
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import evaluate
import sweep
from catan_rl import actor_critic, imitation, ppo, reinforce
from catan_rl.policy import Agent
from catan_rl.rollout import play
from catan_rl.trainer import _EVAL_BOT_OFFSET

CLI = Path(evaluate.__file__).resolve()
TINY = ppo.Config(updates=2, games_per_update=2, eval_every=1, eval_games=4, hidden=16, layers=1,
                  opponent="greedy", epochs=1, sgd_minibatches=1)


def read_metrics(run_dir) -> list[dict]:
    return [json.loads(x) for x in (Path(run_dir) / "metrics.jsonl").read_text().splitlines()]


def untimed(row: dict) -> dict:
    return {k: v for k, v in row.items() if not k.endswith("seconds")}


def without_det(row: dict) -> dict:
    return {k: v for k, v in untimed(row).items() if not k.startswith("eval_det_")}


def state(trainer: ppo.Trainer) -> dict:
    """Everything that decides the future of a run."""
    return {"net": {k: v.clone() for k, v in trainer.net.state_dict().items()},
            "agent_gen": trainer.agent_gen.get_state(), "bot_gen": trainer.bot_gen.get_state(),
            "next_seed": trainer.next_seed, "update": trainer.update,
            "optimizer": trainer.optimizer.state_dict()}


def assert_same_state(a: dict, b: dict) -> None:
    assert a["next_seed"] == b["next_seed"] and a["update"] == b["update"]
    assert torch.equal(a["agent_gen"], b["agent_gen"])
    assert torch.equal(a["bot_gen"], b["bot_gen"])
    assert a["net"].keys() == b["net"].keys()
    for k in a["net"]:
        assert torch.equal(a["net"][k], b["net"][k]), k
    for sa, sb in zip(a["optimizer"]["state"].values(), b["optimizer"]["state"].values()):
        for k in sa:
            assert torch.equal(torch.as_tensor(sa[k]), torch.as_tensor(sb[k])), k


# ---- the CLI: one tiny net per kind of source -----------------------------------------------------

@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("sources")
    run = root / "run"
    ppo.Trainer(dataclasses.replace(TINY, updates=1), run).run(log=None)
    torch.manual_seed(5)
    net = actor_critic.make_net("mlp", 16, 1)
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    clone = root / "clone.pt"
    imitation.save_weights(clone, net, {"arch": "mlp", "hidden": 16, "layers": 1})
    return {"run": str(run), "checkpoint": str(run / "checkpoint.pt"), "clone": str(clone),
            "clone_net": net}


@pytest.mark.parametrize("kind", ["run", "checkpoint", "clone"])
def test_cli_on_each_source_type(kind, sources, tmp_path, capsys):
    out = tmp_path / "r.json"
    code = evaluate.main([sources[kind], "--games", "4", "--json", str(out), "--threads", "1"])
    assert code == 0
    text = capsys.readouterr().out
    assert "sampling" in text and "deterministic" in text
    results = json.loads(out.read_text())
    assert [r["mode"] for r in results] == ["sampling", "deterministic"]
    for r in results:
        assert r["games"] == 4 and len(r["won"]) == 4 and sum(r["won"]) == r["wins"]
        assert 0 <= r["ci_low"] <= r["win_rate"] <= r["ci_high"] <= 1
        assert "vs_first" not in r and r["opponent"] == "greedy"


def test_run_dir_and_its_checkpoint_are_the_same_net(sources):
    a = evaluate.load_source(sources["run"])
    b = evaluate.load_source(sources["checkpoint"])
    assert a[0] == b[0] and a[2]["update"] == 1
    for x, y in zip(a[1].state_dict().values(), b[1].state_dict().values()):
        assert torch.equal(x, y)


def test_reinforce_checkpoint_loads_a_policy_without_a_critic(tmp_path):
    config = reinforce.Config(updates=1, games_per_update=2, eval_games=2, hidden=16, layers=1)
    reinforce.Trainer(config, tmp_path).run(log=None)
    _, net, info = evaluate.load_source(tmp_path)
    assert info["algorithm"] == "reinforce" and not hasattr(net, "value_head")


def test_bad_sources_and_arguments_are_clean_errors(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    torch.save({"x": 1}, tmp_path / "junk.pt")
    for bad in (tmp_path / "empty", tmp_path / "nope.pt", tmp_path / "junk.pt"):
        assert evaluate.main([str(bad), "--games", "2"]) == 2
        assert capsys.readouterr().err.startswith("error:")
    assert evaluate.main(["x", "--games", "0"]) == 2


def test_the_command_line_runs_as_a_script(sources, tmp_path):
    r = subprocess.run([sys.executable, str(CLI), sources["clone"], "--games", "2",
                        "--mode", "deterministic", "--opponent", "random"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "deterministic" in r.stdout and "sampling" not in r.stdout


def test_deterministic_results_equal_agent_play(sources):
    _, net, _ = evaluate.load_source(sources["clone"])
    [r] = evaluate.evaluate_sources([sources["clone"]], "greedy", 6, "deterministic",
                                    first_seed=3)
    ep = play(Agent(net, deterministic=True), "greedy", 6, first_seed=3,
              generator=torch.Generator().manual_seed(evaluate.BOT_SEED))
    assert r["won"] == ep.won.astype(int).tolist()
    assert r["mean_vp"] == pytest.approx(float(ep.vp.mean())) and r["capped"] == ep.capped.sum()
    # and it is reproducible (nothing sampled)
    [again] = evaluate.evaluate_sources([sources["clone"]], "greedy", 6, "deterministic",
                                        first_seed=3)
    assert again["won"] == r["won"]


def test_paired_comparison_of_two_sources(sources):
    results = evaluate.evaluate_sources([sources["clone"], sources["run"]], "random", 6, "both")
    assert [(r["name"], r["mode"]) for r in results][:2] == [("clone.pt", "sampling"),
                                                             ("clone.pt", "deterministic")]
    assert "vs_first" not in results[0] and "vs_first" not in results[1]
    for r in results[2:]:
        d = r["vs_first"]
        first = next(x for x in results if x["mode"] == r["mode"])
        assert d["first"] == "clone.pt"
        assert d["mean"] == pytest.approx(r["win_rate"] - first["win_rate"])
    # the same source twice plays identical games: a difference of exactly zero
    [a, b] = evaluate.evaluate_sources([sources["clone"]] * 2, "random", 6, "deterministic")
    assert a["won"] == b["won"] and b["vs_first"]["mean"] == 0 == b["vs_first"]["se"]


def test_paired_difference_on_a_hand_made_case():
    d = evaluate.paired_difference(np.array([1, 0, 0, 1]), np.array([0, 0, 0, 1]))
    # per-board differences 1, 0, 0, 0: mean .25, sample variance (.5625 + 3 * .0625) / 3 = .25
    assert d["mean"] == pytest.approx(0.25) and d["se"] == pytest.approx(0.25)
    assert d["ci_low"] == pytest.approx(0.25 - 1.96 * 0.25)
    assert d["ci_high"] == pytest.approx(0.25 + 1.96 * 0.25) and d["games"] == 4
    # losses count too: b wins boards a loses
    d = evaluate.paired_difference(np.array([0, 1, 1, 0]), np.array([1, 1, 0, 0]))
    # differences -1, 0, 1, 0: mean 0, sample variance 2 / 3
    assert d["mean"] == 0 and d["se"] == pytest.approx(math.sqrt(2 / 3) / 2)
    with pytest.raises(ValueError):
        evaluate.paired_difference(np.array([1]), np.array([0]))
    with pytest.raises(ValueError):
        evaluate.paired_difference(np.array([1, 0]), np.array([0, 1, 0]))


# ---- the trainer's eval_deterministic -------------------------------------------------------------

@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """TINY trained with the flag off and on (2 updates, an evaluation after each)."""
    root = tmp_path_factory.mktemp("runs")
    out = {}
    for flag in (False, True):
        config = dataclasses.replace(TINY, eval_deterministic=flag)
        trainer = ppo.Trainer(config, root / str(flag))
        log: list[str] = []
        trainer.run(log=log.append)
        out[flag] = (trainer, read_metrics(root / str(flag)), log)
    return out


def test_flag_off_has_no_deterministic_metrics(runs):
    trainer, rows, log = runs[False]
    assert len(rows) == 3  # update 0 and each update
    assert all(not any(k.startswith("eval_det_") for k in row) for row in rows)
    assert not any("top move" in line for line in log)


def test_flag_on_adds_the_deterministic_metrics_and_log_lines(runs):
    trainer, rows, log = runs[True]
    for row in rows:
        assert 0 <= row["eval_det_ci_low"] <= row["eval_det_win_rate"] <= row["eval_det_ci_high"] <= 1
        assert row["eval_det_win_rate"] * row["eval_games"] == pytest.approx(
            round(row["eval_det_win_rate"] * row["eval_games"]))
    assert sum("top move" in line for line in log) == 3


def test_flag_on_leaves_training_and_the_other_metrics_identical(runs):
    off, on = runs[False], runs[True]
    assert_same_state(state(off[0]), state(on[0]))
    assert [without_det(r) for r in off[1]] == [without_det(r) for r in on[1]]


def test_flag_on_matches_the_standalone_evaluation_and_draws_nothing(tmp_path):
    trainer = ppo.Trainer(dataclasses.replace(TINY, eval_deterministic=True), tmp_path)
    before = state(trainer)
    result = trainer.evaluate(deterministic=True)
    assert_same_state(before, state(trainer))
    agent = Agent(trainer.acting_net, deterministic=True)
    ep = play(agent, "greedy", TINY.eval_games,
              generator=torch.Generator().manual_seed(trainer._eval_seed(_EVAL_BOT_OFFSET)))
    assert result.wins == int(ep.won.sum())


def test_resume_is_exact_with_the_flag_on(runs, tmp_path):
    straight, rows, _ = runs[True]
    config = dataclasses.replace(TINY, eval_deterministic=True)
    ppo.Trainer(dataclasses.replace(config, updates=1), tmp_path).run(log=None)
    resumed = ppo.Trainer(config, tmp_path)
    assert resumed.update == 1
    resumed.run(log=None)
    assert_same_state(state(resumed), state(straight))
    assert [untimed(r) for r in read_metrics(tmp_path)] == [untimed(r) for r in rows]


def test_the_flag_is_a_train_cli_option_with_help():
    import train
    assert "eval_deterministic" in train.HELP
    args = train.build_parser().parse_args(["ppo", "--run", "x", "--eval-deterministic", "true"])
    assert args.eval_deterministic is True


# ---- sweep summary --------------------------------------------------------------------------------

def make_run(sweep_dir: Path, name: str, rows: list[dict]) -> None:
    run_dir = sweep_dir / name
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def eval_row(update, win, det=None):
    row = {"update": update, "update_seconds": 1.0, "eval_win_rate": win,
           "eval_ci_low": win - 0.05, "eval_ci_high": win + 0.05, "eval_games": 100}
    if det is not None:
        row.update(eval_det_win_rate=det, eval_det_ci_low=det - 0.04, eval_det_ci_high=det + 0.04)
    return row


def sweep_dir_with(tmp_path, with_det: bool) -> Path:
    spec = {"name": "d", "algorithm": "ppo", "base": {"updates": 2}, "seeds": [0, 1]}
    plans = sweep.plan_runs(spec)
    d = tmp_path / ("det" if with_det else "nodet")
    d.mkdir()
    sweep.write_spec_record(d, spec, plans, force=False)
    make_run(d, plans[0].dir_name, [eval_row(0, 0.2, 0.2 if with_det else None),
                                    eval_row(2, 0.25, 0.28 if with_det else None)])
    make_run(d, plans[1].dir_name, [eval_row(0, 0.2), eval_row(2, 0.3)])  # a run without them
    return d


def test_summary_shows_the_deterministic_columns_when_a_run_has_them(tmp_path):
    d = sweep_dir_with(tmp_path, True)
    runs = sweep.load_sweep(d)
    s = [sweep.summarize_run(r, 2) for r in runs]
    assert s[0]["final_det_eval"] == 0.28 and s[0]["final_det_ci_low"] == pytest.approx(0.24)
    assert s[0]["last_k_det_eval"] == pytest.approx(0.24) and s[1]["final_det_eval"] is None
    csv_path = tmp_path / "s.csv"
    r = subprocess.run([sys.executable, str(Path(sweep.__file__)), "summary", str(d), "--csv",
                        str(csv_path)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "final top move (95% CI)" in r.stdout and "28.0% [24%, 32%]" in r.stdout
    header = csv_path.read_text().splitlines()[0].split(",")
    assert "final_det_eval" in header and "last_k_det_eval" in header


def test_summary_without_deterministic_data_is_unchanged(tmp_path):
    d = sweep_dir_with(tmp_path, False)
    csv_path = tmp_path / "s.csv"
    r = subprocess.run([sys.executable, str(Path(sweep.__file__)), "summary", str(d), "--csv",
                        str(csv_path)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "top move" not in r.stdout
    assert "det" not in csv_path.read_text().splitlines()[0]
