"""Tests for train/sweep.py: spec expansion and validation, skipping finished runs, the summary
and curves on made-up metrics, and one real (tiny) sweep through the command line."""

import csv
import dataclasses
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

import sweep
from catan_rl import reinforce

SWEEP_CLI = Path(sweep.__file__).resolve()
TINY = {"updates": 1, "games_per_update": 4, "eval_games": 4, "eval_every": 1, "hidden": 16,
        "layers": 1}


def sweep_cli(*args, cwd, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SWEEP_CLI), *map(str, args)], cwd=cwd,
                          capture_output=True, text=True, timeout=300, **kwargs)


# ---- spec parsing and validation -----------------------------------------------------------------

def test_grid_expands_to_the_product_times_seeds_with_only_varying_keys_in_names():
    plans = sweep.plan_runs({"name": "s", "algorithm": "gae", "base": {"updates": 5},
                             "grid": {"lr": [3e-4, 1e-3], "gae_lambda": [0.9, 0.95]},
                             "seeds": [0, 1, 2]})
    assert len(plans) == 2 * 2 * 3
    names = [p.dir_name for p in plans]
    assert len(set(names)) == len(names)
    assert names[0] == "gae__gae_lambda=0.9,lr=0.0003__seed0"
    assert all("updates" not in n for n in names)
    assert plans[0].flags == {"updates": 5, "lr": 3e-4, "gae_lambda": 0.9, "seed": 0}
    assert plans[0].varying == {"lr": 3e-4, "gae_lambda": 0.9}


def test_names_are_deterministic_and_independent_of_key_order():
    a = sweep.plan_runs({"name": "s", "algorithm": "gae", "grid": {"lr": [1e-3], "gamma": [0.9]}})
    b = sweep.plan_runs({"name": "s", "algorithm": "gae", "grid": {"gamma": [0.9], "lr": [1e-3]}})
    assert [p.dir_name for p in a] == [p.dir_name for p in b] == ["gae__gamma=0.9,lr=0.001__seed0"]


def test_explicit_runs_merge_over_base_and_may_change_the_algorithm():
    plans = sweep.plan_runs({
        "name": "s", "algorithm": "gae", "base": {"updates": 5, "lr": 1e-3},
        "runs": [{"algorithm": "reinforce", "lr": 2e-3}, {"hidden": 32}], "seeds": [7]})
    assert [p.dir_name for p in plans] == ["reinforce__lr=0.002__seed7", "gae__hidden=32__seed7"]
    assert plans[0].algorithm == "reinforce"
    assert plans[0].flags == {"updates": 5, "lr": 2e-3, "seed": 7}
    assert plans[1].flags == {"updates": 5, "lr": 1e-3, "hidden": 32, "seed": 7}


def test_grid_and_runs_both_count_and_base_alone_is_one_run():
    plans = sweep.plan_runs({"name": "s", "algorithm": "reinforce", "grid": {"lr": [1e-3, 2e-3]},
                             "runs": [{"baseline": "none"}]})
    assert len(plans) == 3
    alone = sweep.plan_runs({"name": "s", "algorithm": "reinforce", "base": {"updates": 3}})
    assert [p.dir_name for p in alone] == ["reinforce__seed0"]


def test_names_use_only_safe_characters():
    name = sweep.run_dir_name("gae", {"opponent": "a/b c*", "lr": 1e-5}, 3)
    assert name == "gae__lr=1e-05,opponent=a_b_c___seed3"
    assert not set(name) & set("/ *\\:")


@pytest.mark.parametrize("spec,words", [
    ({"name": "s", "algorithm": "gae", "base": {"lrr": 1}}, ["lrr", "gae"]),
    ({"name": "s", "algorithm": "reinforce", "grid": {"gae_lambda": [0.9]}}, ["gae_lambda"]),
    ({"name": "s", "algorithm": "dqn"}, ["dqn"]),
    ({"name": "s", "algorithm": "ppo", "base": {"normalize_advantages": 1}},
     ["normalize_advantages", "bool"]),
    ({"name": "s", "runs": [{"lr": 1e-3}]}, ["runs[0]", "algorithm"]),
    ({"name": "s", "algorithm": "gae", "runs": [{"algorithm": "x"}]}, ["x"]),
    ({"name": "s", "algorithm": "gae", "grid": {"lr": 1e-3}}, ["grid"]),
    ({"name": "s", "algorithm": "gae", "grid": {"lr": []}}, ["grid"]),
    ({"name": "s", "algorithm": "gae", "base": {"lr": "fast"}}, ["lr", "float"]),
    ({"name": "s", "algorithm": "gae", "base": {"updates": 2.5}}, ["updates", "int"]),
    ({"name": "s", "algorithm": "gae", "base": {"hidden": True}}, ["hidden"]),
    ({"name": "s", "algorithm": "gae", "base": {"lr": -1.0}}, ["lr"]),
    ({"name": "s", "algorithm": "gae", "base": {"opponent": "nobody"}}, ["opponent"]),
    ({"name": "s", "algorithm": "gae", "base": {"gae_lambda": 1.5}}, ["gae_lambda"]),
    ({"name": "s", "algorithm": "gae", "base": {"seed": 1}}, ["seeds"]),
    ({"name": "s", "algorithm": "gae", "seeds": []}, ["seeds"]),
    ({"name": "s", "algorithm": "gae", "seeds": [0, 0]}, ["seeds"]),
    ({"name": "s", "algorithm": "gae", "seeds": ["a"]}, ["seeds"]),
    ({"name": "s", "algorithm": "gae", "typo": 1}, ["typo"]),
    ({"algorithm": "gae"}, ["name"]),
    ({"name": "a/b", "algorithm": "gae"}, ["name"]),
    ({"name": "s", "algorithm": "gae", "grid": {"lr": [1e-3, 1e-3]}}, ["share"]),
    ([], ["object"]),
])
def test_bad_specs_fail_with_a_clear_message(spec, words):
    with pytest.raises(sweep.SpecError) as e:
        sweep.plan_runs(spec)
    for word in words:
        assert word in str(e.value), (word, str(e.value))


def test_bool_settings_sweep_and_reach_train_py_parsed(tmp_path):
    plans = sweep.plan_runs({"name": "s", "algorithm": "ppo",
                             "grid": {"normalize_advantages": [True, False]}})
    assert sorted(p.dir_name for p in plans) == [
        "ppo__normalize_advantages=False__seed0", "ppo__normalize_advantages=True__seed0"]
    for plan in plans:
        argv = plan.command(tmp_path / plan.dir_name, threads=1)
        args = sweep.train.build_parser().parse_args(argv[argv.index("ppo"):])
        assert args.normalize_advantages is plan.flags["normalize_advantages"]


def test_learn_device_is_passed_through_and_parses(tmp_path):
    (plan,) = sweep.plan_runs({"name": "s", "algorithm": "ppo"})
    assert "--learn-device" not in plan.command(tmp_path, threads=1)
    argv = plan.command(tmp_path, threads=1, learn_device="cpu:0")
    args = sweep.train.build_parser().parse_args(argv[argv.index("ppo"):])
    assert args.learn_device == "cpu:0"


def test_int_values_for_float_settings_become_floats():
    (plan,) = sweep.plan_runs({"name": "s", "algorithm": "reinforce", "grid": {"lr": [1]}})
    assert plan.flags["lr"] == 1.0 and isinstance(plan.flags["lr"], float)
    assert plan.dir_name == "reinforce__lr=1.0__seed0"


def test_invalid_spec_launches_nothing(tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"name": "s", "algorithm": "gae", "base": {"nope": 1}}))
    r = sweep_cli("run", spec, "--root", tmp_path / "runs", cwd=tmp_path)
    assert r.returncode == 2 and "nope" in r.stderr and "Traceback" not in r.stderr
    assert not (tmp_path / "runs").exists()
    spec.write_text("{not json")
    r = sweep_cli("run", spec, "--root", tmp_path / "runs", cwd=tmp_path)
    assert r.returncode == 2 and "Traceback" not in r.stderr


# ---- skipping complete runs ----------------------------------------------------------------------

def test_is_complete_reads_the_checkpoints_update(tmp_path):
    (plan,) = sweep.plan_runs({"name": "s", "algorithm": "reinforce", "base": {"updates": 5}})
    run_dir = tmp_path / plan.dir_name
    assert not sweep.is_complete(plan, run_dir)
    run_dir.mkdir()
    assert not sweep.is_complete(plan, run_dir)
    for update, complete in [(0, False), (4, False), (5, True), (6, True)]:
        torch.save({"update": update}, run_dir / "checkpoint.pt")
        assert sweep.is_complete(plan, run_dir) is complete
    (run_dir / "checkpoint.pt").write_bytes(b"garbage")
    assert not sweep.is_complete(plan, run_dir)


def test_is_complete_with_a_real_checkpoint_and_default_updates(tmp_path):
    (plan,) = sweep.plan_runs({"name": "s", "algorithm": "reinforce", "base": {"hidden": 16}})
    trainer = reinforce.Trainer(reinforce.Config(updates=1, hidden=16), tmp_path)
    trainer.save()
    assert plan.updates == reinforce.Config().updates
    assert not sweep.is_complete(plan, tmp_path)  # 0 of the default 200 updates


def test_different_spec_in_the_same_sweep_is_refused_unless_forced(tmp_path):
    spec = {"name": "s", "algorithm": "reinforce", "base": {"updates": 1}}
    sweep.write_spec_record(tmp_path, spec, sweep.plan_runs(spec), force=False)
    sweep.write_spec_record(tmp_path, spec, sweep.plan_runs(spec), force=False)  # same: fine
    longer = {**spec, "base": {"updates": 2}}
    with pytest.raises(sweep.SpecError, match="--force"):
        sweep.write_spec_record(tmp_path, longer, sweep.plan_runs(longer), force=False)
    sweep.write_spec_record(tmp_path, longer, sweep.plan_runs(longer), force=True)
    assert json.loads((tmp_path / "spec.json").read_text())["spec"] == longer


# ---- summary and curves on made-up metrics -------------------------------------------------------

def line(update, win=None, eval_win=None, entropy=0.5, seconds=2.0, **extra):
    row = {"update": update, "win_rate": win, "entropy": entropy, "update_seconds": seconds,
           **extra}
    if eval_win is not None:
        row.update(eval_win_rate=eval_win, eval_ci_low=eval_win - 0.1, eval_ci_high=eval_win + 0.1,
                   eval_games=100)
    return row


def make_run(sweep_dir: Path, name: str, rows: list[dict], log: str | None = None):
    run_dir = sweep_dir / name
    run_dir.mkdir(parents=True)
    with open(run_dir / "metrics.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
        f.write('{"update": 99, "win')  # a write cut short
    if log is not None:
        (run_dir / "log.txt").write_text(log)


@pytest.fixture
def fake_sweep(tmp_path):
    spec = {"name": "fake", "algorithm": "reinforce", "base": {"updates": 4},
            "grid": {"lr": [0.001, 0.002]}, "seeds": [0, 1]}
    plans = sweep.plan_runs(spec)
    sweep_dir = tmp_path / "fake"
    sweep_dir.mkdir()
    sweep.write_spec_record(sweep_dir, spec, plans, force=False)
    by = {p.dir_name: p for p in plans}
    n = lambda lr, seed: f"reinforce__lr={lr}__seed{seed}"
    # lr 0.001: seeds finish with final evals 0.5 and 0.7; the evals are 0.1, .., so last-3 means
    make_run(sweep_dir, n(0.001, 0), [
        line(0, eval_win=0.1, entropy=None, seconds=0.0), line(1, win=0.2), line(2, win=0.4, eval_win=0.3),
        line(3, win=None, eval_win=0.9, loss=1.5), line(4, win=0.6, eval_win=0.5, entropy=0.25)])
    make_run(sweep_dir, n(0.001, 1), [
        line(0, eval_win=0.2), line(2, win=0.5, eval_win=0.4), line(4, win=0.9, eval_win=0.7)])
    # lr 0.002: one partial run (2 of 4, killed), one that crashed with a traceback
    make_run(sweep_dir, n(0.002, 0), [line(0, eval_win=0.2), line(1, win=0.1), line(2, win=0.3, eval_win=0.6)])
    make_run(sweep_dir, n(0.002, 1), [line(0, eval_win=0.3), line(1, win=0.2)],
             log="=== launched\nTraceback (most recent call last):\nValueError: boom\n")
    return sweep_dir, by


def test_summarize_run_numbers(fake_sweep):
    sweep_dir, _ = fake_sweep
    runs = {r.dir_name: r for r in sweep.load_sweep(sweep_dir)}
    s = sweep.summarize_run(runs["reinforce__lr=0.001__seed0"], last_k=3)
    assert s["updates_done"] == 4 and s["updates_planned"] == 4 and s["status"] == "done"
    assert s["final_eval"] == 0.5 and s["final_ci_low"] == pytest.approx(0.4)
    assert s["final_ci_high"] == pytest.approx(0.6)
    assert (s["best_eval"], s["best_eval_update"]) == (0.9, 3)
    assert s["last_k_eval"] == pytest.approx((0.3 + 0.9 + 0.5) / 3)
    # the batch win rate skips update 0 and the null: updates 1, 2, 4
    assert s["batch_win_rate_last10"] == pytest.approx((0.2 + 0.4 + 0.6) / 3)
    assert s["final_entropy"] == 0.25
    assert s["wall_seconds"] == pytest.approx(8.0)  # the update-0 line has 0.0
    assert sweep.summarize_run(runs["reinforce__lr=0.001__seed0"], last_k=1)["last_k_eval"] == 0.5


def test_summary_statuses_and_a_run_that_was_never_started(fake_sweep):
    sweep_dir, _ = fake_sweep
    runs = {r.dir_name: r for r in sweep.load_sweep(sweep_dir)}
    status = {n: sweep.summarize_run(r, 3)["status"] for n, r in runs.items()}
    assert status == {"reinforce__lr=0.001__seed0": "done", "reinforce__lr=0.001__seed1": "done",
                      "reinforce__lr=0.002__seed0": "partial",
                      "reinforce__lr=0.002__seed1": "failed"}
    # a run in the spec with no directory at all
    (sweep_dir / "reinforce__lr=0.002__seed1" / "log.txt").unlink()
    (sweep_dir / "reinforce__lr=0.002__seed1" / "metrics.jsonl").unlink()
    runs = {r.dir_name: r for r in sweep.load_sweep(sweep_dir)}
    s = sweep.summarize_run(runs["reinforce__lr=0.002__seed1"], 3)
    assert s["status"] == "partial" and s["updates_done"] == 0 and s["final_eval"] is None


def test_a_run_with_no_eval_has_empty_statistics(tmp_path):
    run = sweep.RunData("r", "reinforce", {}, 0, 3, [line(1, win=0.5), line(2, win=0.25)], False)
    s = sweep.summarize_run(run, 3)
    assert s["final_eval"] is None and s["best_eval"] is None and s["last_k_eval"] is None
    assert s["batch_win_rate_last10"] == pytest.approx(0.375) and s["status"] == "partial"


def test_groups_pool_seeds_and_sort_best_first(fake_sweep):
    sweep_dir, _ = fake_sweep
    runs = sweep.load_sweep(sweep_dir)
    groups = sweep.group_runs(runs, [sweep.summarize_run(r, 3) for r in runs])
    by_lr = {g["config"]["lr"]: g for g in groups}
    g1, g2 = by_lr["0.001"], by_lr["0.002"]
    # lr 0.001: final evals 0.5 and 0.7
    assert g1["n_final"] == 2 and g1["final_mean"] == pytest.approx(0.6)
    assert g1["final_std"] == pytest.approx(0.1414213562)  # ddof=1
    assert g1["last_mean"] == pytest.approx(((0.3 + 0.9 + 0.5) / 3 + (0.2 + 0.4 + 0.7) / 3) / 2)
    assert g1["done"] == 2 and g1["runs"] == 2
    # lr 0.002: finals 0.6 (seed 0, update 2) and 0.3 (seed 1, update 0)
    assert g2["final_mean"] == pytest.approx(0.45) and g2["done"] == 0
    assert groups[0] is g1  # 0.60 beats 0.45


def test_summary_command_prints_tables_and_writes_csv(fake_sweep, tmp_path):
    sweep_dir, _ = fake_sweep
    out = tmp_path / "summary.csv"
    r = sweep_cli("summary", sweep_dir, "--csv", out, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "lr=0.001" in r.stdout and "50.0% [40%, 60%]" in r.stdout and "failed" in r.stdout
    assert "60.0% ± 14.1%" in r.stdout  # the lr=0.001 group's final eval
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 4
    first = next(x for x in rows if x["run"] == "reinforce__lr=0.001__seed0")
    assert first["cfg_lr"] == "0.001" and first["seed"] == "0" and first["status"] == "done"
    assert float(first["final_eval"]) == 0.5 and first["best_eval_update"] == "3"
    # the crashed run never evaluated after update 0, so its first eval is its final one
    crashed = next(x for x in rows if x["run"] == "reinforce__lr=0.002__seed1")
    assert crashed["status"] == "failed" and float(crashed["final_eval"]) == 0.3


def test_summary_of_a_missing_or_empty_directory_is_a_clean_error(tmp_path):
    for target in (tmp_path / "nope", tmp_path):
        r = sweep_cli("summary", target, cwd=tmp_path)
        assert r.returncode == 2 and "Traceback" not in r.stderr and r.stderr.startswith("error:")


def test_summary_without_a_spec_record_reads_names_from_the_directories(tmp_path):
    make_run(tmp_path, "gae__gae_lambda=0.9,lr=0.001__seed3", [line(0, eval_win=0.4)])
    (run,) = sweep.load_sweep(tmp_path)
    assert run.algorithm == "gae" and run.seed == 3 and run.planned is None
    assert run.varying == {"gae_lambda": "0.9", "lr": "0.001"}
    assert sweep.summarize_run(run, 3)["status"] == "partial"


def test_curves_is_one_row_per_metrics_line_with_blank_nulls(fake_sweep, tmp_path):
    sweep_dir, _ = fake_sweep
    out = tmp_path / "curves.csv"
    r = sweep_cli("curves", sweep_dir, "--csv", out, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 5 + 3 + 3 + 2  # the cut-off last line of each file is ignored
    header = list(rows[0])
    assert header[:2] == ["run", "algorithm"] and header[3] == "seed"
    assert header[4:10] == ["update", "win_rate", "eval_win_rate", "eval_ci_low", "eval_ci_high",
                            "entropy"]
    assert "cfg_lr" in header and "loss" in header and "update_seconds" in header
    row = next(x for x in rows if x["run"] == "reinforce__lr=0.001__seed0" and x["update"] == "3")
    assert row["win_rate"] == "" and float(row["eval_win_rate"]) == 0.9 and row["loss"] == "1.5"
    row0 = next(x for x in rows if x["run"] == "reinforce__lr=0.001__seed0" and x["update"] == "0")
    assert row0["entropy"] == "" and row0["cfg_lr"] == "0.001"


# ---- a real sweep --------------------------------------------------------------------------------

def test_a_real_tiny_sweep_runs_skips_and_summarizes(tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"name": "tiny", "algorithm": "reinforce", "base": TINY,
                                "runs": [{"lr": 1e-3}, {"baseline": "none"}], "seeds": [0]}))
    root = tmp_path / "runs"
    dry = sweep_cli("run", spec, "--root", root, "--dry-run", cwd=tmp_path)
    assert dry.returncode == 0, dry.stderr
    assert "reinforce__lr=0.001__seed0" in dry.stdout and "--threads 1" in dry.stdout
    assert not root.exists()

    r = sweep_cli("run", spec, "--root", root, "--parallel", 2, "--threads", 1, cwd=tmp_path)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert r.stdout.count("start ") == 2 and r.stdout.count("exit 0") == 2
    assert "2 ran ok, 0 failed, 0 skipped" in r.stdout
    sweep_dir = root / "tiny"
    for name in ("reinforce__lr=0.001__seed0", "reinforce__baseline=none__seed0"):
        assert (sweep_dir / name / "checkpoint.pt").is_file()
        assert "update" in (sweep_dir / name / "log.txt").read_text()
        saved = reinforce.Trainer.saved_config(sweep_dir / name)
        assert saved.updates == 1 and saved.hidden == 16 and saved.seed == 0
    assert (sweep_dir / "spec.json").is_file()

    again = sweep_cli("run", spec, "--root", root, cwd=tmp_path)
    assert again.returncode == 0 and "0 ran ok, 0 failed, 2 skipped" in again.stdout
    assert "start " not in again.stdout

    s = sweep_cli("summary", sweep_dir, "--csv", tmp_path / "s.csv", cwd=tmp_path)
    assert s.returncode == 0, s.stderr
    assert s.stdout.count(" done\n") == 2  # the two runs' status; the groups follow
    assert "By configuration" in s.stdout
    assert len(list(csv.DictReader((tmp_path / "s.csv").open()))) == 2

    # raising updates changes the spec: refused; --force goes on from the checkpoints
    longer = json.loads(spec.read_text())
    longer["base"]["updates"] = 2
    spec.write_text(json.dumps(longer))
    refused = sweep_cli("run", spec, "--root", root, cwd=tmp_path)
    assert refused.returncode == 2 and "--force" in refused.stderr
    go = sweep_cli("run", spec, "--root", root, "--force", cwd=tmp_path)
    assert go.returncode == 0 and "2 ran ok" in go.stdout, (go.stdout, go.stderr)
    assert reinforce.Trainer.saved_config(sweep_dir / "reinforce__lr=0.001__seed0").updates == 2


def test_a_failing_run_does_not_stop_the_others_and_exits_nonzero(tmp_path):
    spec = tmp_path / "spec.json"
    # A reinforce run that resumes a gae checkpoint fails inside train.py; the other is fine.
    bad = tmp_path / "runs" / "mixed" / "reinforce__lr=0.001__seed0"
    bad.mkdir(parents=True)
    torch.save({"algorithm": "gae", "config": {}, "update": 0}, bad / "checkpoint.pt")
    spec.write_text(json.dumps({"name": "mixed", "algorithm": "reinforce", "base": TINY,
                                "grid": {"lr": [1e-3, 2e-3]}}))
    r = sweep_cli("run", spec, "--root", tmp_path / "runs", "--parallel", 2, cwd=tmp_path)
    assert r.returncode == 1, (r.stdout, r.stderr)
    assert "1 ran ok, 1 failed" in r.stdout and "FAILED reinforce__lr=0.001__seed0" in r.stdout
    assert (tmp_path / "runs/mixed/reinforce__lr=0.002__seed0/checkpoint.pt").is_file()
    s = sweep_cli("summary", tmp_path / "runs" / "mixed", cwd=tmp_path)
    assert "failed" in s.stdout


def test_sigint_stops_the_children_and_a_rerun_resumes(tmp_path):
    spec = tmp_path / "spec.json"
    slow = {**TINY, "updates": 400, "games_per_update": 8, "eval_every": 1}
    spec.write_text(json.dumps({"name": "slow", "algorithm": "reinforce", "base": slow,
                                "grid": {"lr": [1e-3, 2e-3]}}))
    proc = subprocess.Popen([sys.executable, str(SWEEP_CLI), "run", str(spec), "--root",
                             str(tmp_path / "runs"), "--parallel", "2"], cwd=tmp_path,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    sweep_dir = tmp_path / "runs" / "slow"
    deadline = time.time() + 120
    while time.time() < deadline:  # wait until both runs have saved a checkpoint past update 0
        done = [p for p in sweep_dir.glob("*/metrics.jsonl") if len(p.read_text().splitlines()) > 2]
        if len(done) == 2:
            break
        time.sleep(0.2)
    proc.send_signal(signal.SIGINT)
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 130, out
    assert "interrupted" in out
    assert "Traceback" not in "".join(p.read_text() for p in sweep_dir.glob("*/log.txt"))
    # the children are gone, and the runs are partial, not failed
    ps = subprocess.run(["ps", "-ax", "-o", "command"], capture_output=True, text=True).stdout
    assert str(sweep_dir) not in ps
    s = sweep_cli("summary", sweep_dir, cwd=tmp_path)
    assert "partial" in s.stdout and "failed" not in s.stdout
