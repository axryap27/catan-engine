"""Run many training runs at once on one machine, and compare them.

    .venv/bin/python train/sweep.py run SPEC.json --parallel 6 --threads 1    # launch (or resume)
    .venv/bin/python train/sweep.py run SPEC.json --dry-run                   # just show the plan
    .venv/bin/python train/sweep.py summary runs/gae-lr --csv summary.csv    # one row per run, then per config
    .venv/bin/python train/sweep.py curves runs/gae-lr --csv curves.csv      # every metrics line, for plotting

A SPEC is a JSON file:

    {
      "name": "gae-lr",                 # sweep name: runs go to <root>/<name>/
      "algorithm": "gae",               # default algorithm for every run
      "base": {"updates": 100, "opponent": "random"},   # Config fields set for every run
      "grid": {"lr": [3e-4, 1e-3], "gae_lambda": [0.9, 0.95]},  # cartesian product
      "runs": [{"algorithm": "reinforce", "lr": 1e-3}],  # explicit runs, merged over base
      "seeds": [0, 1, 2]                # every configuration runs once per seed
    }

Only "name" is required, and an algorithm for every run (the default one, or the run's own).
Keys in base, grid and runs are Config field names (as in catan_rl/trainer.py: lr, gae_lambda,
...), checked against the run's algorithm before anything launches; "seed" is not allowed there,
use "seeds" (default [0]). Every grid cell and every explicit run is one configuration.

Each run is `train.py ALGORITHM --run <root>/<name>/DIR --threads T --rollout-threads T
--flags...` as its own process, at most --parallel at a time, with OMP_NUM_THREADS and
MKL_NUM_THREADS set to T so a child never uses more cores than it was given (--rollout-threads:
the C++ rollout's, with "rollout": "cpp"). DIR is `<algorithm>__<key>=<value>,...__seed<s>`,
naming only the keys that vary (the grid's keys, or an explicit run's own). A child's output
goes to DIR/log.txt. Rerunning a sweep skips the finished runs and resumes the partial ones
(train.py resumes from checkpoint.pt); Ctrl-C or SIGTERM stops the children, which resume the
same way. <root>/<name>/spec.json records the resolved spec; a later `run` with a different spec
in the same sweep is refused unless --force (raising "updates" to train longer needs it).
"""

import argparse
import csv
import dataclasses
import itertools
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import train  # train/train.py: the algorithms and the CLI the children run

TRAIN_SCRIPT = Path(train.__file__).resolve()
SAFE = re.compile(r"[^A-Za-z0-9._+=,-]")
TOP_LEVEL_KEYS = {"name", "algorithm", "base", "grid", "runs", "seeds"}


class SpecError(ValueError):
    """A spec that can't be run; the message says what to fix."""


@dataclasses.dataclass(frozen=True)
class Plan:
    """One run: what to launch and where."""

    dir_name: str
    algorithm: str
    flags: dict       # every Config field it sets (base, grid or run, and seed), normalized
    varying: dict     # the part of `flags` that names it (without the seed)

    @property
    def seed(self) -> int:
        return self.flags["seed"]

    @property
    def updates(self) -> int:
        return self.flags.get("updates", train.ALGORITHMS[self.algorithm].config_type().updates)

    def command(self, run_dir: Path, threads: int, learn_device: str | None = None) -> list[str]:
        """The argv that trains this run (sys.executable, so the same venv). learn_device, like
        threads, is how the run is computed, not a setting of it (train.py --learn-device)."""
        argv = [sys.executable, str(TRAIN_SCRIPT), self.algorithm, "--run", str(run_dir),
                "--threads", str(threads), "--rollout-threads", str(threads)]
        if learn_device:
            argv += ["--learn-device", learn_device]
        for key, value in self.flags.items():
            argv += ["--" + key.replace("_", "-"), str(value)]
        return argv

    def to_json(self) -> dict:
        return {"dir": self.dir_name, "algorithm": self.algorithm, "flags": self.flags,
                "varying": self.varying}


# ---- spec -> plans -------------------------------------------------------------------------------

def _fields(algorithm: str) -> dict[str, dataclasses.Field]:
    return {f.name: f for f in dataclasses.fields(train.ALGORITHMS[algorithm].config_type)}


def _normalize(algorithm: str, where: str, settings: dict) -> dict:
    """`settings` with every value checked against its Config field's type (floats from ints
    become floats, so 1 and 1.0 are one value). SpecError for an unknown key or a wrong type."""
    fields = _fields(algorithm)
    out = {}
    for key, value in settings.items():
        if key == "seed":
            raise SpecError(f"{where}: put seeds in \"seeds\", not \"seed\"")
        if key not in fields:
            raise SpecError(f"{where}: {key!r} is not a {algorithm} setting; known: "
                            f"{', '.join(n for n in fields if n != 'seed')}")
        kind = fields[key].type
        is_int = isinstance(value, int) and not isinstance(value, bool)
        ok = {int: is_int, float: is_int or isinstance(value, float),
              str: isinstance(value, str), bool: isinstance(value, bool)}[kind]
        if not ok:
            raise SpecError(f"{where}: {key} must be a {kind.__name__}, got {value!r}")
        out[key] = float(value) if kind is float else value
    return out


def _format(value) -> str:
    return SAFE.sub("_", str(value))


def run_dir_name(algorithm: str, varying: dict, seed: int) -> str:
    """`algorithm__k1=v1,k2=v2__seedS`: the varying keys sorted by name, characters outside
    letters, digits and ._+-=, replaced by _; with nothing varying, `algorithm__seedS`."""
    middle = ",".join(f"{k}={_format(v)}" for k, v in sorted(varying.items()))
    return "__".join([algorithm] + ([middle] if middle else []) + [f"seed{seed}"])


def plan_runs(spec: dict) -> list[Plan]:
    """Every run of `spec`, in order (grid cells, then explicit runs; each for every seed).
    SpecError, before anything is created, for a malformed spec, an unknown or mistyped key,
    an invalid setting, or two runs with one directory."""
    if not isinstance(spec, dict):
        raise SpecError("the spec must be a JSON object")
    unknown = sorted(set(spec) - TOP_LEVEL_KEYS)
    if unknown:
        raise SpecError(f"unknown spec key(s): {', '.join(unknown)}; "
                        f"known: {', '.join(sorted(TOP_LEVEL_KEYS))}")
    name = spec.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", name) or name in (".", ".."):
        raise SpecError(f"\"name\" must be a string of letters, digits and ._-, got {name!r}")
    default_algorithm = spec.get("algorithm")
    if default_algorithm is not None and default_algorithm not in train.ALGORITHMS:
        raise SpecError(f"unknown algorithm {default_algorithm!r}; use one of "
                        f"{', '.join(train.ALGORITHMS)}")
    base, grid = spec.get("base", {}), spec.get("grid", {})
    runs, seeds = spec.get("runs", []), spec.get("seeds", [0])
    if not isinstance(base, dict):
        raise SpecError("\"base\" must be an object")
    if not isinstance(grid, dict) or not all(isinstance(v, list) and v for v in grid.values()):
        raise SpecError("\"grid\" must be an object mapping each setting to a non-empty list")
    if not isinstance(runs, list) or not all(isinstance(r, dict) for r in runs):
        raise SpecError("\"runs\" must be a list of objects")
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
            or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds)):
        raise SpecError("\"seeds\" must be a non-empty list of distinct integers")

    # (algorithm, settings, the keys that name the run, where, for error messages)
    configs = []
    if grid or not runs:  # no grid and no runs: the base alone is the one configuration
        keys = list(grid)
        for cell in itertools.product(*grid.values()):
            configs.append((default_algorithm, {**base, **dict(zip(keys, cell))}, set(keys),
                            "grid" if keys else "base"))
    for i, run in enumerate(runs):
        own = {k: v for k, v in run.items() if k != "algorithm"}
        configs.append((run.get("algorithm", default_algorithm), {**base, **own}, set(own),
                        f"runs[{i}]"))

    plans: dict[str, Plan] = {}
    for algorithm, settings, naming, where in configs:
        if algorithm not in train.ALGORITHMS:
            raise SpecError(f"{where}: needs an algorithm (\"algorithm\": one of "
                            f"{', '.join(train.ALGORITHMS)}), got {algorithm!r}")
        settings = _normalize(algorithm, where, settings)
        for seed in seeds:
            flags = {**settings, "seed": seed}
            try:
                dataclasses.replace(train.ALGORITHMS[algorithm].config_type(), **flags).check()
            except ValueError as e:
                raise SpecError(f"{where} ({algorithm}): {e}") from None
            varying = {k: v for k, v in settings.items() if k in naming}
            dir_name = run_dir_name(algorithm, varying, seed)
            if dir_name in plans:
                raise SpecError(f"{where}: two runs would share the directory {dir_name}")
            plans[dir_name] = Plan(dir_name, algorithm, flags, varying)
    return list(plans.values())


# ---- run -----------------------------------------------------------------------------------------

def is_complete(plan: Plan, run_dir: Path) -> bool:
    """True if run_dir's checkpoint has finished plan.updates updates. An unreadable checkpoint
    counts as not complete (relaunching then reports the problem in the run's log)."""
    path = run_dir / "checkpoint.pt"
    if not path.exists():
        return False
    try:
        return torch.load(path, map_location="cpu", weights_only=True)["update"] >= plan.updates
    except Exception:
        return False


def write_spec_record(sweep_dir: Path, spec: dict, plans: list[Plan], force: bool) -> None:
    """Writes sweep_dir/spec.json (the spec as given plus every resolved run). SpecError if a
    different one is already there, unless force."""
    record = {"spec": spec, "runs": [p.to_json() for p in plans]}
    path = sweep_dir / "spec.json"
    if path.exists() and not force:
        try:
            same = json.loads(path.read_text()) == record
        except ValueError:
            same = False
        if not same:
            raise SpecError(f"{path} holds a different spec; use another \"name\", or --force "
                            "to replace it (finished runs are still skipped, partial ones "
                            "resume, and a changed setting other than updates is an error "
                            "from that run)")
    sweep_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")


class _Stop(Exception):
    """SIGINT or SIGTERM arrived."""


def launch(plans: list[Plan], sweep_dir: Path, parallel: int, threads: int,
           learn_device: str | None = None) -> tuple[list, bool]:
    """Runs the plans, at most `parallel` at a time; returns (failed plans, interrupted). A
    child that fails doesn't stop the others. On SIGINT or SIGTERM the children get SIGTERM
    (they resume from their last checkpoint) and the rest don't start."""
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               PYTHONUNBUFFERED="1")
    pending = list(plans)
    running: list[tuple[Plan, subprocess.Popen, float, int]] = []
    failed: list[Plan] = []
    started = 0

    def stop(signum, frame):
        raise _Stop

    old = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        while pending or running:
            while pending and len(running) < parallel:
                plan = pending.pop(0)
                started += 1
                run_dir = sweep_dir / plan.dir_name
                run_dir.mkdir(parents=True, exist_ok=True)
                argv = plan.command(run_dir, threads, learn_device)
                with open(run_dir / "log.txt", "a") as log:
                    log.write(f"=== launched {time.strftime('%Y-%m-%d %H:%M:%S')}: "
                              f"{' '.join(argv)}\n")
                    log.flush()
                    # Own session: a terminal's Ctrl-C then reaches only this process, which
                    # stops the children cleanly (SIGTERM) instead of every one of them dying
                    # with a traceback in its log.
                    child = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT,
                                             env=env, start_new_session=True)
                running.append((plan, child, time.monotonic(), started))
                print(f"start  [{started}/{len(plans)}] {plan.dir_name}", flush=True)
            time.sleep(0.2)
            for entry in list(running):
                plan, child, began, number = entry
                code = child.poll()
                if code is None:
                    continue
                running.remove(entry)
                print(f"finish [{number}/{len(plans)}] {plan.dir_name}  exit {code}  "
                      f"{time.monotonic() - began:.1f} s", flush=True)
                if code != 0:
                    failed.append(plan)
        return failed, False
    except _Stop:
        print(f"\ninterrupted: stopping {len(running)} run(s); rerun the sweep to resume them",
              flush=True)
        for _, child, _, _ in running:
            child.terminate()
        for _, child, _, _ in running:
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        return failed, True
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)


def cmd_run(args) -> int:
    try:
        spec = json.loads(Path(args.spec).read_text())
        plans = plan_runs(spec)
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (ValueError, SpecError) as e:  # JSONDecodeError is a ValueError
        print(f"error: {args.spec}: {e}", file=sys.stderr)
        return 2
    if args.parallel < 1 or args.threads < 1:
        print("error: --parallel and --threads must be at least 1", file=sys.stderr)
        return 2
    sweep_dir = Path(args.root) / spec["name"]
    todo = [p for p in plans if not is_complete(p, sweep_dir / p.dir_name)]
    skipped = len(plans) - len(todo)

    if args.dry_run:
        print(f"{sweep_dir}: {len(plans)} run(s), {skipped} already complete, "
              f"{len(todo)} to launch (--parallel {args.parallel}, --threads {args.threads})")
        todo_names = {p.dir_name for p in todo}
        for p in plans:
            run_dir = sweep_dir / p.dir_name
            state = ("complete (skipped)" if p.dir_name not in todo_names else
                     "resume" if (run_dir / "checkpoint.pt").exists() else "new")
            print(f"  [{state}] {p.dir_name}")
            if p.dir_name in todo_names:
                print("      " + " ".join(p.command(run_dir, args.threads, args.learn_device)))
        return 0

    try:
        write_spec_record(sweep_dir, spec, plans, args.force)
    except SpecError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"{sweep_dir}: {len(plans)} run(s), {skipped} already complete, {len(todo)} to launch "
          f"(--parallel {args.parallel}, --threads {args.threads})", flush=True)
    failed, interrupted = launch(todo, sweep_dir, args.parallel, args.threads, args.learn_device)
    ran = len(todo) - len(failed)
    if interrupted:
        print(f"interrupted after {len(failed)} failure(s); rerun to resume")
        return 130
    print(f"done: {ran} ran ok, {len(failed)} failed, {skipped} skipped (already complete)")
    for p in failed:
        print(f"  FAILED {p.dir_name}  (see {sweep_dir / p.dir_name / 'log.txt'})")
    return 1 if failed else 0


# ---- reading results -----------------------------------------------------------------------------

@dataclasses.dataclass
class RunData:
    """A run directory as found on disk."""

    dir_name: str
    algorithm: str
    varying: dict
    seed: int | None
    planned: int | None
    metrics: list[dict]
    failed_log: bool    # the log shows a traceback or a train.py error


def read_metrics(run_dir: Path) -> list[dict]:
    """The complete JSON lines of run_dir/metrics.jsonl (none if the file is missing)."""
    path = run_dir / "metrics.jsonl"
    lines = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and "update" in row:
                lines.append(row)
    return lines


def _log_failed(run_dir: Path) -> bool:
    path = run_dir / "log.txt"
    if not path.exists():
        return False
    text = path.read_text(errors="replace")
    return "Traceback (most recent call last)" in text or bool(
        re.search(r"^error: ", text, re.MULTILINE))


def _parse_dir_name(name: str) -> tuple[str, dict, int | None]:
    """algorithm, varying settings (values as strings) and seed from a run directory's name
    (for sweeps with no spec.json)."""
    parts = name.split("__")
    seed = None
    if parts and parts[-1].startswith("seed") and parts[-1][4:].isdigit():
        seed = int(parts.pop()[4:])
    varying = dict(kv.split("=", 1) for kv in parts[1].split(",") if "=" in kv) if len(parts) > 1 else {}
    return parts[0], varying, seed


def load_sweep(sweep_dir: Path) -> list[RunData]:
    """Every run of a sweep: those in spec.json (even if not started), plus any other
    subdirectory that holds run files. SpecError if sweep_dir is not a directory."""
    if not sweep_dir.is_dir():
        raise SpecError(f"{sweep_dir} is not a directory")
    known: dict[str, dict] = {}
    spec_path = sweep_dir / "spec.json"
    if spec_path.exists():
        try:
            for r in json.loads(spec_path.read_text())["runs"]:
                known[r["dir"]] = r
        except (ValueError, KeyError, TypeError):
            raise SpecError(f"{spec_path} is not a sweep spec record") from None
    names = set(known)
    for d in sweep_dir.iterdir():
        if d.is_dir() and any((d / f).exists() for f in ("log.txt", "metrics.jsonl", "checkpoint.pt")):
            names.add(d.name)
    runs = []
    for name in sorted(names):
        run_dir = sweep_dir / name
        if name in known:
            r = known[name]
            algorithm, varying, seed = r["algorithm"], r["varying"], r["flags"]["seed"]
            planned = r["flags"].get("updates",
                                     train.ALGORITHMS[algorithm].config_type().updates)
        else:
            algorithm, varying, seed = _parse_dir_name(name)
            planned = None
            if (run_dir / "checkpoint.pt").exists() and algorithm in train.ALGORITHMS:
                try:
                    saved = train.ALGORITHMS[algorithm].saved_config(run_dir)
                    planned = saved.updates if saved else None
                except Exception:
                    pass
        runs.append(RunData(name, algorithm, varying, seed, planned, read_metrics(run_dir),
                            _log_failed(run_dir)))
    return runs


def _num(row: dict, key: str) -> float | None:
    v = row.get(key)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def summarize_run(run: RunData, last_k: int) -> dict:
    """One summary row (see SUMMARY_COLUMNS) for a run; a statistic with no data is None.
    status: done (updates done reach the planned), failed (not done, and the log shows a
    traceback or a train.py error), partial (anything else, including not started)."""
    rows = run.metrics
    done = max((r["update"] for r in rows), default=0)
    evals = [r for r in rows if _num(r, "eval_win_rate") is not None]
    final = evals[-1] if evals else None
    best = max(evals, key=lambda r: r["eval_win_rate"], default=None)  # first of any ties
    dets = [r for r in rows if _num(r, "eval_det_win_rate") is not None]  # eval_deterministic
    final_det = dets[-1] if dets else None
    batch = [w for r in rows if r["update"] >= 1 and (w := _num(r, "win_rate")) is not None]
    entropy = [e for r in rows if (e := _num(r, "entropy")) is not None]
    finished = run.planned is not None and done >= run.planned
    return {
        "run": run.dir_name, "algorithm": run.algorithm, "seed": run.seed,
        "updates_done": done, "updates_planned": run.planned,
        "final_eval": final["eval_win_rate"] if final else None,
        "final_ci_low": _num(final, "eval_ci_low") if final else None,
        "final_ci_high": _num(final, "eval_ci_high") if final else None,
        "best_eval": best["eval_win_rate"] if best else None,
        "best_eval_update": best["update"] if best else None,
        "last_k_eval": _mean([r["eval_win_rate"] for r in evals[-last_k:]]),
        "final_det_eval": final_det["eval_det_win_rate"] if final_det else None,
        "final_det_ci_low": _num(final_det, "eval_det_ci_low") if final_det else None,
        "final_det_ci_high": _num(final_det, "eval_det_ci_high") if final_det else None,
        "last_k_det_eval": _mean([r["eval_det_win_rate"] for r in dets[-last_k:]]),
        "batch_win_rate_last10": _mean(batch[-10:]),
        "final_entropy": entropy[-1] if entropy else None,
        "wall_seconds": sum(s for r in rows if (s := _num(r, "update_seconds")) is not None),
        "status": "done" if finished else "failed" if run.failed_log else "partial",
    }


def _varying_text(varying: dict) -> str:
    return ",".join(f"{k}={_format(v)}" for k, v in sorted(varying.items())) or "-"


def _pct(x: float | None, digits: int = 1) -> str:
    return "-" if x is None else f"{100 * x:.{digits}f}%"


def _table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip()
                     for r in [header] + rows)


def group_runs(runs: list[RunData], summaries: list[dict]) -> list[dict]:
    """Runs of one algorithm and one varying config (any seeds) as groups, best first by the mean
    final evaluation win rate (groups with none last). A group: algorithm, config (varying),
    runs, done, n_final, final_mean/std, n_last, last_k_mean/std (std over seeds: ddof=1, None
    for one seed)."""
    groups: dict[tuple, list[dict]] = {}
    for run, s in zip(runs, summaries):
        key = (run.algorithm, tuple(sorted((k, str(v)) for k, v in run.varying.items())))
        groups.setdefault(key, []).append(s)
    out = []
    for (algorithm, config), members in groups.items():
        g = {"algorithm": algorithm, "config": dict(config), "runs": len(members),
             "done": sum(m["status"] == "done" for m in members)}
        for tag, field in (("final", "final_eval"), ("last", "last_k_eval")):
            values = [m[field] for m in members if m[field] is not None]
            g[f"n_{tag}"] = len(values)
            g[f"{tag}_mean"] = _mean(values)
            g[f"{tag}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        out.append(g)
    out.sort(key=lambda g: -math.inf if g["final_mean"] is None else g["final_mean"], reverse=True)
    return out


def _mean_std(mean, std) -> str:
    return "-" if mean is None else _pct(mean) if std is None else f"{_pct(mean)} ± {_pct(std)}"


SUMMARY_COLUMNS = ["run", "algorithm", "seed", "updates_done", "updates_planned", "final_eval",
                   "final_ci_low", "final_ci_high", "best_eval", "best_eval_update",
                   "last_k_eval", "batch_win_rate_last10", "final_entropy", "wall_seconds",
                   "status"]
# Runs with config eval_deterministic (the top move's evaluation): shown only if any run has them.
DET_COLUMNS = ["final_det_eval", "final_det_ci_low", "final_det_ci_high", "last_k_det_eval"]


def cmd_summary(args) -> int:
    if args.last < 1:
        print("error: --last must be at least 1", file=sys.stderr)
        return 2
    try:
        runs = load_sweep(Path(args.sweep_dir))
    except SpecError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not runs:
        print(f"error: no runs in {args.sweep_dir}", file=sys.stderr)
        return 2
    summaries = [summarize_run(r, args.last) for r in runs]

    has_det = any(s["final_det_eval"] is not None for s in summaries)
    rows = []
    for run, s in zip(runs, summaries):
        ci = ("" if s["final_ci_low"] is None
              else f" [{_pct(s['final_ci_low'], 0)}, {_pct(s['final_ci_high'], 0)}]")
        rows.append([
            s["algorithm"], _varying_text(run.varying), str(s["seed"]),
            f"{s['updates_done']}/{'?' if s['updates_planned'] is None else s['updates_planned']}",
            _pct(s["final_eval"]) + ci if s["final_eval"] is not None else "-",
            "-" if s["best_eval"] is None else f"{_pct(s['best_eval'])} @{s['best_eval_update']}",
            _pct(s["last_k_eval"]), _pct(s["batch_win_rate_last10"]),
            "-" if s["final_entropy"] is None else f"{s['final_entropy']:.2f}",
            f"{s['wall_seconds']:.0f} s", s["status"]])
    header = ["algorithm", "config", "seed", "updates", "final eval (95% CI)", "best eval",
              f"last-{args.last} eval", "batch win (last 10)", "entropy", "time", "status"]
    if has_det:  # two columns for the top move's evaluation, before time and status
        header[7:7] = ["final top move (95% CI)", f"last-{args.last} top move"]
        for row, s in zip(rows, summaries):
            dci = ("" if s["final_det_ci_low"] is None else
                   f" [{_pct(s['final_det_ci_low'], 0)}, {_pct(s['final_det_ci_high'], 0)}]")
            row[7:7] = [_pct(s["final_det_eval"]) + dci if s["final_det_eval"] is not None
                        else "-", _pct(s["last_k_det_eval"])]
    print(_table(header, rows))

    groups = group_runs(runs, summaries)
    print("\nBy configuration (seeds grouped; mean ± std over seeds, best first):")
    print(_table(["algorithm", "config", "seeds", "done", "final eval", f"last-{args.last} eval"],
                 [[g["algorithm"], _varying_text(g["config"]), str(g["n_final"]),
                   f"{g['done']}/{g['runs']}", _mean_std(g["final_mean"], g["final_std"]),
                   _mean_std(g["last_mean"], g["last_std"])] for g in groups]))

    if args.csv:
        vary_keys = sorted({k for r in runs for k in r.varying})
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            columns = SUMMARY_COLUMNS + (DET_COLUMNS if has_det else [])
            w.writerow(columns[:3] + [f"cfg_{k}" for k in vary_keys] + columns[3:])
            for run, s in zip(runs, summaries):
                w.writerow([_cell(s[c]) for c in columns[:3]]
                           + [_cell(run.varying.get(k)) for k in vary_keys]
                           + [_cell(s[c]) for c in columns[3:]])
        print(f"\nwrote {args.csv}")
    return 0


def _cell(v) -> str:
    return "" if v is None else repr(v) if isinstance(v, float) else str(v)


# The columns curves puts first (the rest of the numeric metrics follow, sorted).
CURVE_FIRST = ["update", "win_rate", "eval_win_rate", "eval_ci_low", "eval_ci_high", "entropy"]


def cmd_curves(args) -> int:
    try:
        runs = load_sweep(Path(args.sweep_dir))
    except SpecError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    vary_keys = sorted({k for r in runs for k in r.varying})
    metric_keys = sorted({k for r in runs for row in r.metrics for k in row
                          if _num(row, k) is not None} - set(CURVE_FIRST))
    count = 0
    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "algorithm"] + [f"cfg_{k}" for k in vary_keys] + ["seed"]
                   + CURVE_FIRST + metric_keys)
        for run in runs:
            for row in run.metrics:
                w.writerow([run.dir_name, run.algorithm]
                           + [_cell(run.varying.get(k)) for k in vary_keys] + [_cell(run.seed)]
                           + [_cell(_num(row, k)) if k != "update" else row["update"]
                              for k in CURVE_FIRST + metric_keys])
                count += 1
    print(f"wrote {count} metrics line(s) of {len(runs)} run(s) to {args.csv}")
    return 0


# ---- command line --------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    run = sub.add_parser("run", help="launch (or resume) the runs of a spec")
    run.add_argument("spec", help="the sweep's JSON spec")
    run.add_argument("--parallel", type=int, default=6,
                     help="runs at once (default %(default)s, the best measured on a 6P+6E Mac "
                          "with --threads 1)")
    run.add_argument("--threads", type=int, default=1,
                     help="torch/OpenMP threads, and C++ rollout threads, per run (default "
                          "%(default)s); parallel x threads is the number of cores used")
    run.add_argument("--learn-device", default=None,
                     help="passed to every run's train.py --learn-device (e.g. mps: learn on the "
                          "Mac's GPU, play on the CPU); default: train.py's own")
    run.add_argument("--root", default="runs", help="sweeps go to ROOT/NAME (default %(default)s)")
    run.add_argument("--dry-run", action="store_true", help="show the plan, launch nothing")
    run.add_argument("--force", action="store_true",
                     help="replace a different spec.json already in the sweep directory")
    run.set_defaults(func=cmd_run)

    summary = sub.add_parser("summary", help="compare the runs of a sweep")
    summary.add_argument("sweep_dir")
    summary.add_argument("--csv", help="also write the per-run rows here")
    summary.add_argument("--last", type=int, default=3, metavar="K",
                         help="the 'last K evals' mean averages this many (default %(default)s)")
    summary.set_defaults(func=cmd_summary)

    curves = sub.add_parser("curves", help="every metrics line of every run, as one CSV")
    curves.add_argument("sweep_dir")
    curves.add_argument("--csv", required=True, help="output file")
    curves.set_defaults(func=cmd_curves)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
