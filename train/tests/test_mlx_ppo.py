"""Tests for catan_rl.mlx_net.ppo / rollout / policy: GAE, the PPO loss against a torch reference,
clipping, masking, padding, exact resume, and a toy learning problem."""

import json
import dataclasses

import numpy as np
import pytest
import torch
import torch.nn.functional as F

mx = pytest.importorskip("mlx.core")
from mlx.utils import tree_flatten  # noqa: E402

from catan_rl import actions, gae as torch_gae  # noqa: E402
from catan_rl import graphnet as G  # noqa: E402
from catan_rl import graphnet_export  # noqa: E402
from catan_rl.mlx_net import convert as CV  # noqa: E402
from catan_rl.mlx_net import model as M  # noqa: E402
from catan_rl.mlx_net import policy as P  # noqa: E402
from catan_rl.mlx_net import ppo as PPO  # noqa: E402
from catan_rl.mlx_net import rollout as R  # noqa: E402
from catan_rl.mlx_net.train import PolicyTables  # noqa: E402

SIZES = dict(corner_features=7, edge_features=3, tile_features=5, global_features=11)


def gcfg(**kw):
    return G.GraphConfig(**{**SIZES, "width": 32, "hidden": 32, "global_width": 48, "head": 48,
                            "depth": 2, "aux_heads": False, **kw})


def randomized_torch_net(seed=0, **kw):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = G.GraphNet(gcfg(**kw))
    g = torch.Generator().manual_seed(seed + 3)
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    return net


# ---- GAE -----------------------------------------------------------------------------------------

def test_gae_hand_computed():
    # one sequence, values .5 .6 .7, no shaping, outcome 1, gamma 1, lambda .5:
    # deltas .1 .1 .3 -> A = .225 .25 .3, returns = A + V = .725 .85 1.0
    adv, ret = R.gae(np.array([.5, .6, .7], np.float32), np.zeros(3, np.float32),
                     np.ones(3, np.float32), np.zeros(3, np.int64), np.arange(3), 1.0, 0.5)
    np.testing.assert_allclose(adv, [.225, .25, .3], atol=1e-6)
    np.testing.assert_allclose(ret, [.725, .85, 1.0], atol=1e-6)
    # lambda 1, gamma 1: the return is exactly the outcome at every decision
    _, ret = R.gae(np.array([.5, .6, .7], np.float32), np.zeros(3, np.float32),
                   np.zeros(3, np.float32), np.zeros(3, np.int64), np.arange(3), 1.0, 1.0)
    np.testing.assert_allclose(ret, 0.0, atol=1e-6)
    # shaping reward r_t enters delta_t
    adv, _ = R.gae(np.array([.5], np.float32), np.array([.1], np.float32), np.array([0.], np.float32),
                   np.zeros(1, np.int64), np.zeros(1), 1.0, 0.95)
    np.testing.assert_allclose(adv, [.1 + 0 - .5], atol=1e-6)


def test_gae_matches_torch_gae_and_row_order():
    rng = np.random.default_rng(0)
    seqs, n = 7, 0
    lens = rng.integers(1, 9, seqs)
    # rows interleaved at random, each sequence's own rows in step order
    rows = np.concatenate([np.full(l, s) for s, l in enumerate(lens)])
    rng.shuffle(rows)
    step = np.zeros(len(rows), np.int64)
    for s in range(seqs):
        step[rows == s] = np.arange(lens[s])
    n = len(rows)
    values = rng.random(n).astype(np.float32)
    shaping = (rng.random(n).astype(np.float32) - .5) * .1
    outcome = rng.integers(0, 2, seqs).astype(np.float32)
    terminal = outcome[rows]
    for gamma, lam in [(1.0, 0.95), (0.97, 0.9), (1.0, 1.0), (1.0, 0.0)]:
        adv, ret = R.gae(values, shaping, terminal, rows, step, gamma, lam)
        last = np.zeros(n, bool)
        for s in range(seqs):
            last[np.flatnonzero(rows == s)[-1]] = True
        rewards = shaping + np.where(last, terminal, 0.0).astype(np.float32)
        ref = torch_gae.gae_advantages(rewards, values, rows, seqs, gamma, lam)
        np.testing.assert_allclose(adv, ref, atol=1e-5)
        np.testing.assert_allclose(ret, ref + values, atol=1e-5)
    # shuffling the rows (step carries the order) changes nothing
    perm = rng.permutation(n)
    a2, _ = R.gae(values[perm], shaping[perm], terminal[perm], rows[perm], step[perm], 1.0, 0.95)
    a1, _ = R.gae(values, shaping, terminal, rows, step, 1.0, 0.95)
    np.testing.assert_allclose(a2, a1[perm], atol=1e-6)


def test_adapter_outcomes():
    n = 6
    raw = dict(x=np.zeros((n, 3), np.float32), mask=np.ones((n, 4), np.uint8), phase=np.full(n, 5),
               action_type=np.zeros(n), action_arg=np.zeros(n), logp=np.zeros(n), value=np.full(n, .5),
               game=np.array([0, 0, 1, 1, 2, 2]), seat=np.array([0, 1, 0, 1, 0, 1]), step=np.zeros(n),
               winner=np.array([1, 0, -1]))
    out = R.adapt(raw, draw_value=0.5).outcomes
    np.testing.assert_array_equal(out, [[0, 1], [1, 0], [.5, .5]])
    raw["capped"] = np.array([True, False, False])
    out = R.adapt(raw, draw_value=0.0).outcomes
    np.testing.assert_array_equal(out, [[0, 0], [1, 0], [0, 0]])
    del raw["winner"], raw["capped"]
    raw["outcomes"] = np.array([[1, np.nan], [0, 1], [.5, .5]])
    with pytest.raises(ValueError, match="no outcome"):
        R.adapt(raw)


# ---- policy --------------------------------------------------------------------------------------

def test_policy_matches_actions_and_masks_get_no_gradient(positions):
    net = M.GraphNet(gcfg())
    tables = PolicyTables.from_engine(net.cfg)
    rng = np.random.default_rng(1)
    logits = rng.normal(size=positions.mask.shape).astype(np.float32) * 2
    t = torch.from_numpy
    types, args, _ = actions.sample(t(logits), t(positions.mask), t(positions.phases), torch.Generator().manual_seed(2))
    lp_t, h_t = actions.log_prob_entropy(t(logits), t(positions.mask), t(positions.phases), types, args)
    mask, ph = mx.array(positions.mask), mx.array(positions.phases.astype(np.int32))
    ty, ar = mx.array(types.numpy().astype(np.int32)), mx.array(args.numpy().astype(np.int32))
    lp, h = P.log_prob_entropy(mx.array(logits), mask, ph, ty, ar, tables)
    np.testing.assert_allclose(np.array(lp), lp_t.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(h), h_t.numpy(), rtol=1e-5, atol=1e-5)
    g = mx.grad(lambda l: sum(v.sum() for v in P.log_prob_entropy(l, mask, ph, ty, ar, tables)))(mx.array(logits))
    assert (np.array(g)[positions.mask == 0] == 0).all()
    # sampled moves are legal
    ty2, ar2 = P.sample(mx.array(logits), mask, ph, tables, mx.random.key(0))
    lp2, _ = P.log_prob_entropy(mx.array(logits), mask, ph, ty2, ar2, tables)
    assert np.isfinite(np.array(lp2)).all() and (np.array(lp2) > -30).all()


# ---- loss ----------------------------------------------------------------------------------------

def torch_ppo_loss(tnet, flat, mask, phase, types, args, old_logp, adv, vtarget, clip, vcoef, ent_coef):
    inp = G.GraphInputs(*split_flat_torch(flat, tnet.cfg))
    out = tnet.outputs(inp, aux=False)
    logp, ent = actions.log_prob_entropy(out["logits"], mask, phase, types, args)
    ratio = torch.exp(logp - old_logp)
    pol = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
    val = F.binary_cross_entropy_with_logits(out["value_logit"], vtarget.clamp(0, 1))
    total = pol + vcoef * val - ent_coef * ent.mean()
    return total, dict(policy=pol, value=val, entropy=ent.mean(),
                       approx_kl=((ratio - 1) - torch.log(ratio)).mean(),
                       clip_frac=((ratio - 1).abs() > clip).float().mean())


def split_flat_torch(x, c):
    b = x.shape[0]
    i0 = G.C * c.corner_features
    i1 = i0 + G.E * c.edge_features
    i2 = i1 + G.T * c.tile_features
    return (x[:, :i0].reshape(b, G.C, -1), x[:, i0:i1].reshape(b, G.E, -1),
            x[:, i1:i2].reshape(b, G.T, -1), x[:, i2:])


def make_batch(net, tables, positions, n=48, seed=0, noise=0.4):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(positions.mask), n)
    mask, phase = positions.mask[idx], positions.phases[idx].astype(np.int64)
    x = rng.random((n, net.cfg.flat_size), dtype=np.float32)
    logits = np.array(net.outputs(mx.array(x), aux=False)["logits"])
    types, args, logp = actions.sample(torch.from_numpy(logits), torch.from_numpy(mask), torch.from_numpy(phase),
                                       torch.Generator().manual_seed(seed))
    old = logp.numpy() + rng.normal(size=n).astype(np.float32) * noise     # ratios away from 1
    return dict(x=x, mask=mask, phase=phase, type=types.numpy(), arg=args.numpy(), logp=old,
                adv=rng.normal(size=n).astype(np.float32), vtarget=rng.random(n).astype(np.float32))


def to_mx(batch, ent_coef=0.01, w=None):
    d = {k: mx.array(v.astype(np.int32) if v.dtype == np.int64 else v) for k, v in batch.items()}
    d["w"] = mx.array(np.ones(len(batch["x"]), np.float32) if w is None else w)
    d["ent_coef"] = mx.array(ent_coef, mx.float32)
    return d


def test_ppo_loss_matches_torch(positions):
    tnet = randomized_torch_net()
    net = CV.torch_to_mlx(tnet)
    tables = PolicyTables.from_engine(net.cfg)
    cfg = PPO.PPOConfig(clip=0.2, value_coef=0.7)
    b = make_batch(net, tables, positions)
    total, m = PPO.ppo_loss(net, to_mx(b, 0.01), tables, cfg)
    t = {k: torch.from_numpy(v) for k, v in b.items()}
    ref, rm = torch_ppo_loss(tnet, t["x"], t["mask"], t["phase"], t["type"], t["arg"], t["logp"], t["adv"],
                             t["vtarget"], 0.2, 0.7, 0.01)
    np.testing.assert_allclose(float(total), ref.item(), rtol=1e-5, atol=1e-5)
    for k in rm:
        np.testing.assert_allclose(float(m[k]), rm[k].item(), rtol=1e-4, atol=1e-5, err_msg=k)
    assert 0 < float(m["clip_frac"]) < 1
    # gradients agree with torch's
    from mlx import nn
    _, grads = nn.value_and_grad(net, lambda n_: PPO.ppo_loss(n_, to_mx(b, 0.01), tables, cfg))(net)
    ref.backward()
    mg = dict(tree_flatten(grads))
    scale = max(np.abs(p.grad.numpy()).max() for p in tnet.parameters())
    for name, p in tnet.named_parameters():
        a, r_ = np.array(mg[name]), p.grad.numpy()
        np.testing.assert_allclose(a, r_, rtol=1e-3, atol=max(1e-4 * np.abs(r_).max(), 1e-6 * scale), err_msg=name)


def test_ratio_is_one_before_the_first_step():
    net = M.GraphNet(gcfg(), seed=1)
    tables = PolicyTables.from_engine(net.cfg)
    src = R.SyntheticSource(lambda: net, tables, steps=3)
    r = R.adapt(src("", [], 40, seed=5))
    batch = dict(x=r.x, mask=r.mask, phase=r.phase, type=r.type, arg=r.arg, logp=r.logp,
                 adv=np.random.default_rng(0).normal(size=r.n).astype(np.float32),
                 vtarget=r.value)
    _, m = PPO.ppo_loss(net, to_mx(batch), tables, PPO.PPOConfig())
    assert abs(float(m["ratio_mean"]) - 1) < 1e-4
    assert float(m["approx_kl"]) < 1e-7 and float(m["clip_frac"]) == 0


def test_clipping_zeroes_the_gradient_on_the_favoured_side():
    net = M.GraphNet(gcfg(), seed=2)
    tables = PolicyTables.from_engine(net.cfg)
    cfg = PPO.PPOConfig(clip=0.2, value_coef=0.0)   # policy term only
    src = R.SyntheticSource(lambda: net, tables, steps=1, seats=1)
    r = R.adapt(src("", [], 1, seed=3))
    from mlx import nn

    def grad_norm(ratio, adv):
        b = dict(x=r.x, mask=r.mask, phase=r.phase, type=r.type, arg=r.arg,
                 logp=r.logp - np.log(ratio).astype(np.float32), adv=np.array([adv], np.float32),
                 vtarget=r.value)
        _, g = nn.value_and_grad(net, lambda n_: PPO.ppo_loss(n_, to_mx(b, 0.0), tables, cfg))(net)
        return sum(float((v ** 2).sum()) for _, v in tree_flatten(g)) ** .5

    assert grad_norm(1.5, +1.0) == 0.0       # A > 0, ratio above the band: clipped
    assert grad_norm(0.5, -1.0) == 0.0       # A < 0, ratio below the band: clipped
    assert grad_norm(0.5, +1.0) > 0          # A > 0, ratio below: pulls back up
    assert grad_norm(1.5, -1.0) > 0          # A < 0, ratio above: pulls back down
    assert grad_norm(1.05, +1.0) > 0         # inside the band


def test_padding_rows_have_no_effect(positions):
    net = M.GraphNet(gcfg(), seed=3)
    tables = PolicyTables.from_engine(net.cfg)
    cfg = PPO.PPOConfig()
    from mlx import nn
    b = make_batch(net, tables, positions, n=32, seed=1)
    junk = make_batch(net, tables, positions, n=16, seed=9)
    junk["adv"] *= 1e6
    junk["logp"] += 30
    junk["vtarget"] = np.full(16, 7.0, np.float32)
    padded = {k: np.concatenate([b[k], junk[k]]) for k in b}
    w = np.r_[np.ones(32), np.zeros(16)].astype(np.float32)
    f = lambda batch, ww: nn.value_and_grad(net, lambda n_: PPO.ppo_loss(n_, to_mx(batch, 0.01, ww), tables, cfg))(net)  # noqa: E731
    (l1, m1), g1 = f(b, None)
    (l2, m2), g2 = f(padded, w)
    assert abs(float(l1) - float(l2)) < 1e-6
    for k in m1:
        assert abs(float(m1[k]) - float(m2[k])) < 1e-6, k
    d1, d2 = dict(tree_flatten(g1)), dict(tree_flatten(g2))
    for k in d1:
        np.testing.assert_allclose(np.array(d1[k]), np.array(d2[k]), rtol=1e-4, atol=1e-6, err_msg=k)


# ---- trainer -------------------------------------------------------------------------------------

def make_trainer(run_dir, updates, seed=0, **kw):
    holder = {}
    cfg = PPO.PPOConfig(seed=seed, updates=updates, games_per_update=24, minibatch=32, epochs=2,
                        checkpoint_every=2, pool_every=2, pool_refresh=2, pool_frac=0.5, target_kl=0.0,
                        lr_decay_updates=10, ent_decay_updates=10, **kw)
    tables = PolicyTables.from_engine(gcfg())
    src = R.SyntheticSource(lambda: holder["t"].net, tables, steps=3, shaping_fn=lambda a: np.full(len(a["game"]), .05))
    t = PPO.PPOTrainer(cfg, run_dir, gcfg(), src, tables=tables, log=None)
    holder["t"] = t
    return t


def state_arrays(t):
    d = {f"net/{k}": np.array(v) for k, v in M.state_dict(t.net).items()}
    d.update({f"opt/{k}": np.array(v) for k, v in tree_flatten(t.optimizer.state)})
    return d


def test_resume_is_bit_exact(tmp_path):
    straight = make_trainer(tmp_path / "a", 4)
    straight.run()
    first = make_trainer(tmp_path / "b", 2)
    first.run()
    second = make_trainer(tmp_path / "b", 4)       # resumes from the checkpoint at update 2
    assert second.update_count == 2
    second.run()
    sa, sb = state_arrays(straight), state_arrays(second)
    assert sa.keys() == sb.keys()
    for k in sa:
        assert np.array_equal(sa[k], sb[k]), k
    assert straight.pool == second.pool and len(second.pool) == 2
    skip = {"seconds", "rollout_seconds", "optimize_seconds", "samples_per_second"}
    lines = lambda p: [{k: v for k, v in json.loads(ln).items() if k not in skip}  # noqa: E731
                       for ln in (p / "metrics.jsonl").read_text().splitlines()]
    assert lines(tmp_path / "a") == lines(tmp_path / "b")
    # exports exist and are valid C++ GraphNet files for this config
    data = (tmp_path / "b" / "export" / "ckpt_000004.bin").read_bytes()
    assert graphnet_export.header(data)["width"] == 32
    assert (tmp_path / "b" / "pool" / "snap_000002.bin").exists()
    with pytest.raises(ValueError, match="differs"):
        make_trainer(tmp_path / "b", 4, seed=1)


def test_half_precision_trainer(tmp_path):
    """compute_dtype float16: float32 weights, Adam state and export; no skipped steps; exact
    resume; and a float32 run (or one saved before the setting existed) can be continued in it."""
    straight = make_trainer(tmp_path / "a", 4, compute_dtype="float16")
    straight.run()
    make_trainer(tmp_path / "b", 2, compute_dtype="float16").run()
    second = make_trainer(tmp_path / "b", 4, compute_dtype="float16")
    second.run()
    sa, sb = state_arrays(straight), state_arrays(second)
    for k in sa:
        assert sa[k].dtype != np.float16 and np.array_equal(sa[k], sb[k]), k
    rows = [json.loads(ln) for ln in (tmp_path / "a" / "metrics.jsonl").read_text().splitlines()]
    assert all(r["skipped"] == 0 and np.isfinite(r["loss"]) for r in rows)
    full = make_trainer(tmp_path / "c", 2)
    assert full.net.compute_dtype is None
    full.run()
    saved = dataclasses.asdict(full.config)
    del saved["compute_dtype"]
    PPO._check_resume(full.config, saved)
    cont = make_trainer(tmp_path / "c", 3, compute_dtype="float16")
    assert cont.update_count == 2 and cont.net.compute_dtype == mx.float16
    cont.run()


def test_lr_schedule_and_entropy_schedule():
    c = PPO.PPOConfig(lr=1e-3, lr_final=1e-4, lr_decay_updates=10, ent_start=.01, ent_end=.003, ent_decay_updates=10)
    assert c.lr_at(0) == pytest.approx(1e-3) and c.lr_at(10) == pytest.approx(1e-4)
    assert c.ent_at(5) == pytest.approx(.0065) and c.ent_at(99) == pytest.approx(.003)
    assert c.shaping_at(0) == .25 and c.shaping_at(600) == 0


def test_toy_bandit_learns_the_rewarded_action(tmp_path):
    """One decision per game from a fixed input; winning iff the move is type 0 (ROLL). PPO must
    learn to pick ROLL whenever it is legal: outcome ~0.7 (ROLL is legal in 70% of rows) from
    ~0.2 at the start."""
    holder = {}
    tables = PolicyTables.from_engine(gcfg())
    cfg = PPO.PPOConfig(seed=0, updates=40, games_per_update=256, minibatch=128, epochs=2, lr=3e-3,
                        checkpoint_every=0, pool_every=0, target_kl=0.0, ent_start=0.0, ent_end=0.0)
    src = R.SyntheticSource(lambda: holder["t"].net, tables, steps=1, seats=1, fixed_x=True,
                            outcome_fn=lambda a, g, s: (a["type"] == 0).astype(np.float32).reshape(g, s))
    t = PPO.PPOTrainer(cfg, tmp_path, gcfg(), src, tables=tables, log=None)
    holder["t"] = t
    first = t.step()["outcome_mean"]
    t.run()
    last = np.mean([json.loads(ln)["outcome_mean"] for ln in (tmp_path / "metrics.jsonl").read_text().splitlines()[-5:]])
    assert first < 0.35
    assert last > 0.6, (first, last)


def test_target_kl_stops_epochs(tmp_path):
    t = make_trainer(tmp_path, 1)
    t.config = dataclasses.replace(t.config, epochs=5, target_kl=1e-12)
    assert t.step()["epochs_run"] == 1
