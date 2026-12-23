"""Tests for catan_rl.mlx_net.az (expert iteration): value targets, the replay buffer, the AZ loss
(policy only on full-search rows, two-part cross-entropy), learning on a fixed buffer, the
iteration loop with checkpoints / metrics / exact resume, and the real C++ search self-play
(ce.graph_az_selfplay) on a tiny net."""

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from catan_rl import graphnet as G  # noqa: E402
from catan_rl.engine import ce  # noqa: E402
from catan_rl.mlx_net import az as AZ  # noqa: E402
from catan_rl.mlx_net import model as M  # noqa: E402
from catan_rl.mlx_net.train import PolicyTables, policy_cross_entropy  # noqa: E402

TRAIN = Path(__file__).resolve().parents[1]
needs_az = pytest.mark.skipif(not hasattr(ce, "graph_az_selfplay"),
                              reason="this catan_engine build has no graph_az_selfplay")


def tiny_graph(**kw):
    return G.GraphConfig(**ce.GRAPH_SIZES, width=8, hidden=8, global_width=16, head=16, depth=2,
                         aux_heads=False, **kw)


def small_cfg(**kw):
    base = dict(games=4, sims=4, fast_sims=2, full_fraction=0.5, dets=2, buffer_rows=300,
                sample_reuse=1.0, minibatch=32, lr=1e-3, iterations=3, temperature_turns=2)
    return AZ.AZConfig(**{**base, **kw})


# ---- a synthetic self-play source ----------------------------------------------------------------

class FakeSource:
    """Rows in graph_az_selfplay's contract: MAIN-phase decisions whose legal types are the
    argument-free ones plus BUILD_ROAD (edges), targets a fixed function of the input, outcomes
    a function of one input feature (so both heads can learn)."""

    def __init__(self, cfg: G.GraphConfig, rows_per_game: int = 20):
        self.gc, self.k = cfg, rows_per_game
        self.tables = PolicyTables.from_engine(cfg)
        self.calls = []

    def __call__(self, weights_path, n_games, seed, az_cfg):
        self.calls.append((Path(weights_path).read_bytes()[:64], n_games, seed))
        rng = np.random.default_rng(seed)
        t = self.tables
        n = n_games * self.k
        gc = self.gc
        x = rng.random((n, gc.flat_size), dtype=np.float32)
        types = [i for i in range(t.num_types) if t.type_section[i] == 0][:3] + [1]
        edge_cols = t.section_columns[t.type_section[1]]
        edge_cols = edge_cols[edge_cols < gc.mask_size]
        mask = np.zeros((n, gc.mask_size), np.uint8)
        mask[:, types] = 1
        mask[:, edge_cols[:6]] = 1
        target = np.zeros((n, gc.mask_size), np.float32)
        # type shares from feature 0 (deterministic in x), edges from feature 1
        a = x[:, 0]
        target[:, types[0]] = a
        target[:, 1] = 1 - a
        e = (x[:, 1] * 6).astype(int).clip(0, 5)
        target[np.arange(n), edge_cols[e]] = 1.0
        game = np.repeat(np.arange(n_games), self.k).astype(np.int32)
        seat = (np.arange(n) % 2).astype(np.uint8)
        # seat 0 wins game g iff the mean of feature 2 over its rows is high
        winner = (x[:, 2].reshape(n_games, self.k).mean(1) < 0.5).astype(np.int32)
        winner[::7] = -1
        return {"x": x.astype(np.float16), "mask": mask, "target": target,
                "phase": np.full(n, 5, np.uint8), "type": np.ones(n, np.uint8),
                "arg": np.zeros(n, np.uint8), "seat": seat,
                "full": (rng.random(n) < 0.5).astype(np.uint8),
                "root_value": rng.random(n).astype(np.float32), "game": game,
                "step": (np.arange(n) % self.k // 2).astype(np.int32),
                "turn": np.zeros(n, np.int32), "winner": winner, "capped": winner < 0,
                "turns": np.full(n_games, 50, np.int32)}


# ---- targets and the buffer ----------------------------------------------------------------------

def test_outcomes_and_value_targets():
    raw = {"game": np.array([0, 0, 1, 1, 2]), "seat": np.array([0, 1, 0, 1, 0]),
           "winner": np.array([1, 0, -1])}
    np.testing.assert_array_equal(AZ.outcomes(raw, 0.0), [0, 1, 1, 0, 0])
    np.testing.assert_array_equal(AZ.outcomes(raw, 0.5), [0, 1, 1, 0, 0.5])
    rows = {"outcome": np.array([1.0, 0.0], np.float32), "root_value": np.array([0.6, 0.2], np.float32)}
    np.testing.assert_allclose(AZ.value_targets(rows, 0.0), [1, 0])
    np.testing.assert_allclose(AZ.value_targets(rows, 0.25), [0.9, 0.05])


def test_replay_buffer_keeps_the_newest_rows():
    shard = lambda n, v: {k: np.full((n,) if k != "x" else (n, 3), v) for k in AZ.SHARD_KEYS}  # noqa: E731
    b = AZ.ReplayBuffer(100)
    assert b.add(0, shard(60, 0)) == []
    assert b.add(1, shard(30, 1)) == []
    assert b.rows == 90
    assert b.add(2, shard(30, 2)) == [0]        # 120 > 100: the oldest goes
    assert b.ids == [1, 2] and b.rows == 60
    np.testing.assert_array_equal(np.unique(b.arrays()["phase"]), [1, 2])
    assert b.add(3, shard(500, 3)) == [1, 2]    # a shard larger than the buffer is kept whole
    assert b.ids == [3] and b.rows == 500
    idx = b.sample(1000, np.random.default_rng(0))
    assert idx.min() >= 0 and idx.max() < 500


def test_shard_round_trip(tmp_path):
    gc = tiny_graph()
    raw = FakeSource(gc)(_dummy_weights(tmp_path), 3, 5, small_cfg())
    shard = AZ.make_shard(raw, 0.0)
    assert shard["x"].dtype == np.float16 and shard["target"].dtype == np.float16
    AZ.save_shard(tmp_path / "s.npz", shard)
    back = AZ.load_shard(tmp_path / "s.npz")
    for k in AZ.SHARD_KEYS:
        np.testing.assert_array_equal(back[k], shard[k])


def _dummy_weights(tmp_path):
    p = tmp_path / "w.bin"
    p.write_bytes(b"\0" * 64)
    return str(p)


# ---- the loss -------------------------------------------------------------------------------------

def _batch(gc, cfg, n=64, seed=0, tmp=None):
    raw = FakeSource(gc, rows_per_game=n // 4)(tmp, 4, seed, cfg)
    shard = AZ.make_shard(raw, cfg.draw_value)
    return shard, AZ.to_batch(shard, np.arange(len(shard["phase"])), cfg)


def test_loss_policy_only_on_full_rows_and_matches_cross_entropy(tmp_path):
    gc = tiny_graph()
    cfg = small_cfg()
    tables = PolicyTables.from_engine(gc)
    net = M.GraphNet(gc, seed=1)
    shard, b = _batch(gc, cfg, tmp=_dummy_weights(tmp_path))
    _, m = AZ.az_loss(net, b, tables, cfg)
    full = shard["full"].astype(bool)
    assert 0 < full.sum() < len(full)
    out = net.outputs(b["x"], aux=False)
    ce_, ent = policy_cross_entropy(out["logits"], b["mask"], b["phase"], b["target"], tables)
    ce_, ent = np.array(ce_), np.array(ent)
    np.testing.assert_allclose(float(m["policy"]), ce_[full].mean(), rtol=1e-5)
    np.testing.assert_allclose(float(m["kl"]), (ce_ - ent)[full].mean(), rtol=1e-4, atol=1e-6)
    assert float(m["kl"]) >= 0
    # changing the targets of fast rows changes nothing
    t2 = np.array(b["target"])
    t2[~full] = np.flip(t2[~full], axis=0)
    _, m2 = AZ.az_loss(net, {**b, "target": mx.array(t2)}, tables, cfg)
    assert float(m2["policy"]) == pytest.approx(float(m["policy"]), rel=1e-6)
    # value: BCE over every row (fast_value), or the full rows only
    p = 1 / (1 + np.exp(-np.array(out["value_logit"], np.float64)))
    z = shard["outcome"].astype(np.float64)
    bce = -(z * np.log(p) + (1 - z) * np.log(1 - p))
    np.testing.assert_allclose(float(m["value"]), bce.mean(), rtol=1e-4)
    cfg_full = small_cfg(fast_value=False)
    b_full = AZ.to_batch(shard, np.arange(len(full)), cfg_full)
    _, m3 = AZ.az_loss(net, b_full, tables, cfg_full)
    np.testing.assert_allclose(float(m3["value"]), bce[full].mean(), rtol=1e-4)
    # total
    assert float(m["loss"]) == pytest.approx(float(m["policy"]) + float(m["value"]), rel=1e-5)


def test_training_on_a_fixed_buffer_lowers_both_losses(tmp_path):
    gc = tiny_graph()
    cfg = small_cfg(lr=3e-3, minibatch=64)
    src = FakeSource(gc, rows_per_game=64)
    t = AZ.AZTrainer(cfg, tmp_path / "run", src, graph_cfg=gc, log=None)
    shard = AZ.make_shard(src(_dummy_weights(tmp_path), 16, 1, cfg), 0.0)
    t.buffer.add(0, shard)
    before = t.evaluate(shard)
    t.train(300)
    after = t.evaluate(shard)
    assert after["policy"] < before["policy"] - 0.2
    assert after["kl"] < before["kl"]
    assert after["value"] < before["value"]


# ---- the loop --------------------------------------------------------------------------------------

def _state(t):
    return {k: np.array(v) for k, v in M.state_dict(t.net).items()}


def test_loop_checkpoints_metrics_and_exact_resume(tmp_path):
    gc = tiny_graph()
    cfg = small_cfg(iterations=3)
    straight = AZ.AZTrainer(cfg, tmp_path / "a", FakeSource(gc), graph_cfg=gc, log=None)
    straight.run()
    assert straight.iteration == 3
    lines = [json.loads(ln) for ln in (tmp_path / "a" / "metrics.jsonl").read_text().splitlines()]
    assert [ln["iteration"] for ln in lines] == [1, 2, 3]
    for ln in lines:
        assert ln["rows"] == 80 and 0 < ln["full_rows"] < 80
        assert ln["steps"] == cfg.steps_for(80)
        for k in ("fresh_policy", "fresh_kl", "fresh_value", "train_policy", "train_value", "train_grad_norm"):
            assert np.isfinite(ln[k]), k
    # buffer of 300 rows: 3 shards of 80 fit
    assert straight.buffer.ids == [0, 1, 2]
    assert (tmp_path / "a" / "export" / "iter_000003.bin").exists()
    assert (tmp_path / "a" / "export" / "current.bin").exists()

    first = AZ.AZTrainer(small_cfg(iterations=2), tmp_path / "b", FakeSource(gc), graph_cfg=gc, log=None)
    first.run()
    second = AZ.AZTrainer(cfg, tmp_path / "b", FakeSource(gc), log=None)   # resumes at 2
    assert second.iteration == 2 and second.buffer.ids == [0, 1]
    second.run()
    sa, sb = _state(straight), _state(second)
    for k in sa:
        assert np.array_equal(sa[k], sb[k]), k
    skip = {"seconds", "selfplay_seconds", "train_seconds", "searches_per_second", "evals_per_second"}
    read = lambda p: [{k: v for k, v in json.loads(ln).items() if k not in skip}  # noqa: E731
                      for ln in (p / "metrics.jsonl").read_text().splitlines()]
    assert read(tmp_path / "a") == read(tmp_path / "b")
    with pytest.raises(ValueError, match="differs"):
        AZ.AZTrainer(small_cfg(iterations=3, lr=5e-4), tmp_path / "b", FakeSource(gc), log=None)


def test_buffer_eviction_deletes_old_shards(tmp_path):
    gc = tiny_graph()
    t = AZ.AZTrainer(small_cfg(iterations=4, buffer_rows=170), tmp_path, FakeSource(gc), graph_cfg=gc, log=None)
    t.run()
    assert t.buffer.ids == [2, 3]
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == ["shard_000002.npz", "shard_000003.npz"]


def test_warm_start_from_a_trainer_checkpoint_and_a_model_file(tmp_path):
    gc = tiny_graph()
    t = AZ.AZTrainer(small_cfg(iterations=1), tmp_path / "a", FakeSource(gc), graph_cfg=gc, log=None)
    t.run()
    warm = AZ.load_init(tmp_path / "a" / "checkpoint.safetensors")
    for k, v in _state(t).items():
        assert np.array_equal(np.array(M.state_dict(warm)[k]), v)
    M.save(t.net, tmp_path / "snap")
    warm2 = AZ.load_init(tmp_path / "snap.safetensors")
    for k, v in _state(t).items():
        assert np.array_equal(np.array(M.state_dict(warm2)[k]), v)
    # a new run from it starts at iteration 0 with those weights
    t2 = AZ.AZTrainer(small_cfg(iterations=1), tmp_path / "b", FakeSource(gc),
                      init=tmp_path / "a" / "checkpoint.safetensors", log=None)
    assert t2.iteration == 0
    for k, v in _state(t).items():
        assert np.array_equal(_state(t2)[k], v)


# ---- the real C++ self-play ------------------------------------------------------------------------

@needs_az
def test_cpp_selfplay_rows_are_consistent(tmp_path):
    gc = tiny_graph(mask_sections=tuple(tuple(s) for s in ce.GRAPH_MASK_SECTIONS))
    net = M.GraphNet(gc, seed=3)
    from catan_rl import graphnet_export
    from catan_rl.mlx_net import convert
    path = tmp_path / "net.bin"
    graphnet_export.write(convert.mlx_to_torch(net), path, ce.GRAPH_FEATURE_VERSION)
    cfg = small_cfg(games=3)
    src = AZ.CppAZSource(threads=2, batch=2, backend="portable")
    raw = src(str(path), 3, 11, cfg)
    n = len(raw["type"])
    assert n > 0 and raw["mask"].shape == (n, ce.GRAPH_MASK_SIZE)
    assert raw["target"].shape == (n, ce.GRAPH_MASK_SIZE) and raw["x"].dtype == np.float16
    assert np.all(raw["target"][raw["mask"] == 0] == 0)                  # mass on legal entries only
    np.testing.assert_allclose(raw["target"][:, :13].sum(1), 1, atol=1e-5)
    assert set(np.unique(raw["full"])) <= {0, 1}
    assert raw["full"].sum() == raw["full_searches"].sum()
    assert len(raw["type"]) == raw["searches"].sum()
    assert src.last_stats["positions"] == raw["evaluations"].sum()
    # same seed, same games (portable backend: bit-exact), whatever the threads
    raw2 = AZ.CppAZSource(threads=1, batch=3, backend="portable")(str(path), 3, 11, cfg)
    for k in ("x", "mask", "target", "type", "arg", "full", "winner"):
        np.testing.assert_array_equal(raw[k], raw2[k])
    # the loss on real rows is finite, and the policy targets fit the net's factorisation
    tables = PolicyTables.from_engine(gc)
    shard = AZ.make_shard(raw, 0.0)
    _, m = AZ.az_loss(net, AZ.to_batch(shard, np.arange(n), cfg), tables, cfg)
    assert np.isfinite(float(m["loss"])) and float(m["kl"]) >= -1e-4
    with pytest.raises(ValueError):
        ce.graph_az_selfplay(ce.GraphNet(path.read_bytes()), 1, simulations=1)
    with pytest.raises(ValueError):
        ce.graph_az_selfplay(ce.GraphNet(path.read_bytes()), 1, simulations=4, values="both")
    with pytest.raises(ValueError):
        ce.graph_az_selfplay(ce.GraphNet(path.read_bytes()), 1, simulations=4, chance="nope")
    # the old search settings, spelled out, give other games than the 1v1 defaults
    old = AZ.CppAZSource(threads=1, batch=3, backend="portable")(
        str(path), 3, 11, dataclasses.replace(cfg, values="perseat", chance="sampled"))
    per_search = lambda r: r["evaluations"].sum() / r["searches"].sum()  # noqa: E731
    assert per_search(old) > 1.5 * per_search(raw)  # two forward passes per leaf, not one


@needs_az
def test_cli_az_smoke(tmp_path):
    run = tmp_path / "run"
    cmd = [sys.executable, str(TRAIN / "train_mlx.py"), "az", "--run-dir", str(run), "--width", "8",
           "--hidden", "8", "--depth", "1", "--iterations", "1", "--games", "2", "--sims", "3",
           "--fast-sims", "0", "--minibatch", "16", "--threads", "2", "--backend", "portable"]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "iter    1" in out.stdout
    assert (run / "checkpoint.safetensors").exists() and (run / "export" / "iter_000001.bin").exists()


def test_resume_of_a_checkpoint_from_before_the_search_modes():
    """A saved config without values / chance ran per-seat values and sampled chance."""
    saved = dataclasses.asdict(AZ.AZConfig())
    del saved["values"], saved["chance"]
    with pytest.raises(ValueError, match="values"):
        AZ._check_resume(AZ.AZConfig(), saved)
    AZ._check_resume(AZ.AZConfig(values="perseat", chance="sampled"), saved)
