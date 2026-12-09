"""Tests for catan_rl.ppo (stage 5), written from the contracts.

The clipped loss on hand-made tensors, epoch_order and Config first. Then the Trainer: an update
is the documented loop of clipped steps (reproduced here independently); with one epoch, one
minibatch, no normalization and a clip too wide to matter it is stage 4's update; the first
minibatch starts at ratio 1; target_kl stops the epochs; the advantages are recomputed every
epoch, or not; `minibatch` still caps each forward/backward chunk; optimize() draws nothing from
the training generators, and a resumed run equals one that never stopped. Then the CLI.

PPO builds on stages 3 and 4: the tests that build a Trainer need every lab step through stage 4
(STAGE4.all_steps), and are skipped until those are written.
"""

import copy
import dataclasses
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ac_helpers import (assert_same_optimizer, assert_same_step, assert_same_weights,
                        eval_updates, fresh_copy, gen, outputs, play_calls, read_metrics,
                        untimed)
from catan_rl import actions, actor_critic, gae, ppo, reinforce
from catan_rl.actor_critic import final_move_rewards
from catan_rl.policy import Agent
from catan_rl.ppo import Config, Trainer, epoch_order, policy_loss, ppo_loss
from catan_rl.rollout import play
from catan_rl.trainer import game_rewards
from lab_steps import STAGE4

needs_stage4 = STAGE4.all_steps

PPO_FIELDS = ["clip", "epochs", "sgd_minibatches", "normalize_advantages", "target_kl",
              "recompute_advantages"]
PPO_KEYS = {"reward", "return", "target", "advantage_std", "loss", "policy_loss", "value_loss",
            "entropy", "log_prob", "value", "explained_variance", "approx_kl", "clip_fraction",
            "epochs_run", "optimizer_steps", "grad_norm"}
STEP_KEYS = {"update", "games", "moves", "win_rate", "mean_vp", "mean_turns", "capped",
             "rollout_seconds", "update_seconds"}
EVAL_KEYS = {"eval_win_rate", "eval_ci_low", "eval_ci_high", "eval_games"}

# Small and fast. lr is large so a few steps move the policy far enough to see; gamma < 1 makes
# the returns differ within each game.
TINY = Config(updates=3, games_per_update=4, eval_games=4, eval_every=2, hidden=32, layers=1,
              opponent="greedy", reward="vp", seed=6, minibatch=128, gamma=0.97,
              gae_lambda=0.9, value_coef=0.5, entropy_coef=0.01, lr=3e-3, max_grad_norm=0.5,
              clip=0.2, epochs=3, sgd_minibatches=3)


# ---- the loss on hand-made tensors ---------------------------------------------------------------

CLIP = 0.2
# (ratio, advantage, d loss / d log_prob times B): the policy term's gradient for each case.
SURROGATE_CASES = [
    (1.5, 1.0, 0.0),           # A > 0, ratio above 1 + clip: clipped, no gradient
    (1.25, 3.0, 0.0),
    (0.5, -1.0, 0.0),          # A < 0, ratio below 1 - clip: clipped, no gradient
    (0.7, -2.0, 0.0),
    (1.1, 2.0, -2.0 * 1.1),    # inside the band: -A * ratio (d ratio / d log_prob = ratio)
    (0.9, -0.5, 0.5 * 0.9),
    (1.0, 0.75, -0.75),
    (0.5, 1.0, -1.0 * 0.5),    # A > 0 but the ratio fell: never clipped, still pulls it back up
    (1.5, -1.0, 1.0 * 1.5),    # A < 0 but the ratio rose: never clipped
    (1.7, 0.0, 0.0),           # A = 0: nothing either way
]


def surrogate(ratios, advantages, clip=CLIP, old=None):
    """policy_loss at the given ratios (log_prob = old + log ratio), and the gradient of the
    loss with respect to log_prob and to the ratio."""
    ratios = torch.tensor(ratios, dtype=torch.float64)
    old = torch.zeros_like(ratios) if old is None else torch.tensor(old, dtype=torch.float64)
    log_ratio = torch.log(ratios).requires_grad_()
    log_prob = old + log_ratio
    log_prob.retain_grad()
    loss = policy_loss(log_prob, old, torch.tensor(advantages, dtype=torch.float64), clip)
    loss.backward()
    return loss.detach(), log_prob.grad, log_ratio.grad / ratios  # d / d ratio: chain rule


def test_policy_loss_by_hand():
    ratios = [r for r, _, _ in SURROGATE_CASES]
    advantages = [a for _, a, _ in SURROGATE_CASES]
    loss, _, _ = surrogate(ratios, advantages)
    want = -np.mean([min(r * a, min(max(r, 1 - CLIP), 1 + CLIP) * a)
                     for r, a in zip(ratios, advantages)])
    assert float(loss) == pytest.approx(want, rel=1e-12)


def test_policy_loss_gradient_is_zero_where_clipped_and_minus_a_times_ratio_inside():
    """A > 0 with the ratio past 1 + clip, or A < 0 with it below 1 - clip: no gradient.
    Otherwise the gradient is -A * (the ratio's gradient) / B: with respect to log_prob,
    -A * ratio / B."""
    ratios = [r for r, _, _ in SURROGATE_CASES]
    advantages = [a for _, a, _ in SURROGATE_CASES]
    B = len(ratios)
    _, d_log_prob, d_ratio = surrogate(ratios, advantages)
    want = torch.tensor([g for _, _, g in SURROGATE_CASES], dtype=torch.float64) / B
    torch.testing.assert_close(d_log_prob, want, rtol=1e-12, atol=1e-15)
    for (r, a, _), g in zip(SURROGATE_CASES, d_ratio):
        clipped = (a > 0 and r > 1 + CLIP) or (a < 0 and r < 1 - CLIP)
        assert float(g) == pytest.approx(0.0 if clipped else -a / B, abs=1e-12), (r, a)


@pytest.mark.parametrize("ratio,advantage", [(1.5, 1.0), (0.5, -1.0)])
def test_policy_loss_is_flat_past_the_band(ratio, advantage):
    """Past the band on the advantage's side, the loss no longer changes with the ratio."""
    loss_a, _, _ = surrogate([ratio], [advantage])
    loss_b, _, _ = surrogate([ratio * (1.3 if advantage > 0 else 0.7)], [advantage])
    assert float(loss_a) == float(loss_b) == pytest.approx(
        -advantage * (1 + CLIP if advantage > 0 else 1 - CLIP))


def test_at_ratio_one_the_gradient_is_the_policy_gradients():
    """ratio 1 (log_prob == old_log_prob): the gradient is that of -mean(A * log_prob)."""
    g = gen(0)
    log_prob = torch.randn(9, generator=g, dtype=torch.float64).requires_grad_()
    advantages = torch.randn(9, generator=g, dtype=torch.float64)
    policy_loss(log_prob, log_prob.detach().clone(), advantages, 0.2).backward()
    torch.testing.assert_close(log_prob.grad, -advantages / 9)


def test_old_log_prob_and_advantages_get_no_gradient():
    g = gen(1)
    log_prob = torch.randn(5, generator=g).requires_grad_()
    old = torch.randn(5, generator=g).requires_grad_()
    advantages = torch.randn(5, generator=g).requires_grad_()
    policy_loss(log_prob, old, advantages, 0.2).backward()
    assert old.grad is None and advantages.grad is None and log_prob.grad is not None


def test_ppo_loss_by_hand():
    """policy is policy_loss, value the mean squared error against the targets, entropy the
    mean entropy, total their documented sum; ratio is exp(log_prob - old_log_prob),
    detached; only log_prob, entropy and value get gradient."""
    g = gen(2)
    B = 7
    log_prob = (torch.randn(B, generator=g) - 1).requires_grad_()
    old = (log_prob.detach() + 0.3 * torch.randn(B, generator=g)).requires_grad_()
    entropy = torch.rand(B, generator=g).requires_grad_()
    value = torch.randn(B, generator=g).requires_grad_()
    advantages = torch.randn(B, generator=g).requires_grad_()
    targets = torch.randn(B, generator=g).requires_grad_()
    losses = ppo_loss(log_prob, old, entropy, value, advantages, targets, 0.1, 0.7, 0.05)
    assert isinstance(losses, actor_critic.Losses)
    torch.testing.assert_close(losses.policy, policy_loss(log_prob, old, advantages, 0.1))
    torch.testing.assert_close(losses.value, ((value - targets) ** 2).mean())
    torch.testing.assert_close(losses.entropy, entropy.mean())
    torch.testing.assert_close(losses.total,
                               losses.policy + 0.7 * losses.value - 0.05 * losses.entropy)
    torch.testing.assert_close(losses.ratio, torch.exp(log_prob - old).detach())
    assert not losses.ratio.requires_grad
    losses.total.backward()
    for name, t in (("old_log_prob", old), ("advantages", advantages), ("targets", targets)):
        assert t.grad is None, f"{name} got a gradient"
    torch.testing.assert_close(value.grad, 0.7 * 2 * (value - targets).detach() / B)
    torch.testing.assert_close(entropy.grad, torch.full((B,), -0.05 / B))


# ---- epoch_order ---------------------------------------------------------------------------------

@pytest.mark.parametrize("moves", [0, 1, 2, 37, 1000])
def test_epoch_order_is_a_permutation(moves):
    order = epoch_order(3, 5, 1, moves)
    assert type(order) is np.ndarray and order.dtype == np.int64 and order.shape == (moves,)
    assert np.array_equal(np.sort(order), np.arange(moves))


def test_epoch_order_depends_on_seed_update_and_epoch_alone():
    """The same (seed, update, epoch) always gives the same order, without touching torch's
    global generator; changing any one of them gives another."""
    state = torch.get_rng_state()
    a = epoch_order(3, 5, 1, 500)
    assert torch.equal(torch.get_rng_state(), state)
    assert np.array_equal(a, epoch_order(3, 5, 1, 500))
    for other in (epoch_order(4, 5, 1, 500), epoch_order(3, 6, 1, 500),
                  epoch_order(3, 5, 2, 500), epoch_order(3, 5, 0, 500)):
        assert not np.array_equal(a, other)
    # Every epoch of many updates of one run is shuffled differently.
    orders = {epoch_order(0, u, e, 50).tobytes() for u in range(20) for e in range(4)}
    assert len(orders) == 80


def test_epoch_order_takes_the_largest_seed_and_epoch():
    epoch_order(2**32 - 1, 10**6, ppo.MAX_EPOCHS - 1, 10)


# ---- Config --------------------------------------------------------------------------------------

def test_config_fields_and_defaults():
    """PPO's fields come after gae's; gamma, lr and max_grad_norm have PPO's defaults, the rest
    of gae's are unchanged."""
    c = Config()
    c.check()
    gae_fields = [f.name for f in dataclasses.fields(gae.Config)]
    assert [f.name for f in dataclasses.fields(Config)] == gae_fields + PPO_FIELDS
    assert (c.clip, c.epochs, c.sgd_minibatches, c.normalize_advantages, c.target_kl,
            c.recompute_advantages) == (0.2, 4, 4, True, 0.0, True)
    assert c.gamma == 0.99 and c.gae_lambda == 0.95
    overridden = {"gamma": 0.99, "lr": 3e-4, "max_grad_norm": 0.5}
    for name, value in overridden.items():
        assert getattr(c, name) == value, name
    for name in gae_fields:
        if name not in overridden:
            assert getattr(c, name) == getattr(gae.Config(), name), name


GOOD = ([("clip", v) for v in [1e-6, 0.1, 0.2, 1, 1e6]]
        + [("epochs", v) for v in [1, 4, ppo.MAX_EPOCHS]]
        + [("sgd_minibatches", v) for v in [1, 4, 64, 10_000]]
        + [(name, v) for name in ("normalize_advantages", "recompute_advantages")
           for v in [True, False]]
        + [("target_kl", v) for v in [0, 0.0, 1e-9, 0.01, 5]])
BAD = ([("clip", v) for v in [0, 0.0, -0.1, math.nan, math.inf, True, "0.2", None]]
       + [("epochs", v) for v in [0, -1, ppo.MAX_EPOCHS + 1, 2.0, True, "4", None]]
       + [("sgd_minibatches", v) for v in [0, -3, 4.0, False, "4", None]]
       + [(name, v) for name in ("normalize_advantages", "recompute_advantages")
          for v in [0, 1, 1.0, "True", "false", None, np.bool_(True)]]
       + [("target_kl", v) for v in [-1e-9, -1, math.nan, math.inf, True, "0.01", None]])


@pytest.mark.parametrize("name,value", GOOD, ids=[f"{n}={v!r}" for n, v in GOOD])
def test_config_accepts(name, value):
    Config(**{name: value}).check()


@pytest.mark.parametrize("name,value", BAD, ids=[f"{n}={v!r}" for n, v in BAD])
def test_config_rejects(name, value):
    with pytest.raises(ValueError) as exc:
        Config(**{name: value}).check()
    assert name in str(exc.value)


@pytest.mark.parametrize("changes,name", [
    ({"gae_lambda": 1.5}, "gae_lambda"), ({"gamma": 1.5}, "gamma"),
    ({"value_coef": -1}, "value_coef"), ({"lr": 0}, "lr"), ({"minibatch": 0}, "minibatch"),
    ({"opponent": "self"}, "opponent")])
def test_config_still_checks_the_inherited_fields(changes, name):
    with pytest.raises(ValueError) as exc:
        Config(**changes).check()
    assert name in str(exc.value)


def test_config_from_dict_round_trips():
    for c in (Config(), Config(clip=0.1, epochs=10, sgd_minibatches=64, normalize_advantages=False,
                               target_kl=0.02, recompute_advantages=False, gamma=0.999, lr=1e-4)):
        assert Trainer.config_from_dict(dataclasses.asdict(c)) == c
        assert Trainer.config_from_dict(json.loads(json.dumps(dataclasses.asdict(c)))) == c


@pytest.mark.parametrize("config", [gae.Config(), actor_critic.Config(), reinforce.Config()],
                         ids=["gae", "actor-critic", "reinforce"])
def test_trainer_needs_a_ppo_config(tmp_path, config):
    with pytest.raises(TypeError):
        Trainer(config, tmp_path)


# ---- one update ----------------------------------------------------------------------------------

def spy_on_ppo_loss(monkeypatch) -> list[SimpleNamespace]:
    """Records every ppo_loss call the Trainer makes (its inputs, as numpy, and the ratios)."""
    calls = []
    real = ppo.ppo_loss

    def spy(log_prob, old_log_prob, entropy, value, advantages, targets, *rest):
        losses = real(log_prob, old_log_prob, entropy, value, advantages, targets, *rest)
        calls.append(SimpleNamespace(**{
            name: t.detach().numpy().copy() for name, t in (
                ("log_prob", log_prob), ("old_log_prob", old_log_prob), ("value", value),
                ("advantages", advantages), ("targets", targets), ("ratio", losses.ratio))}))
        return losses

    monkeypatch.setattr(ppo, "ppo_loss", spy)
    return calls


def perturb(net: torch.nn.Module, seed: int) -> None:
    """Noise on every weight, so the critic's values are far from 0 and differ by position."""
    g = gen(seed)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=g))


# Adam's eps for the step-by-step comparisons. Adam scales each step to about lr whatever the
# gradient's size, so a weight whose gradient nearly cancels to 0 moves +-lr on the SIGN of
# rounding noise: values differing by 1e-7 (the trainer computes the critic in chunks, the
# reference all at once, and BLAS may round those differently, as on CI's macOS VMs) then move a
# few of 75k weights by 1e-5. With eps 1e-3, near-zero gradients take near-zero steps and the
# comparison stays tight everywhere else.
ADAM_EPS = 1e-3


def reference_update(net, ep, cfg: Config, update: int = 0, eps: float = ADAM_EPS):
    """The module docstring's update, written out with none of ppo.py but epoch_order: per
    epoch, the critic's values (fresh each epoch, or once), GAE's advantages and the targets
    A + V; per minibatch of the epoch's order, the clipped loss on the whole minibatch at once,
    the gradient's norm clipped, one Adam step. Returns the net and the norms."""
    net = fresh_copy(net)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=eps)
    rewards = final_move_rewards(ep, game_rewards(ep, cfg.reward))
    obs, mask = torch.as_tensor(ep.obs), torch.as_tensor(ep.mask)
    types, args = torch.as_tensor(ep.types), torch.as_tensor(ep.args)
    phases, old = actions.phase_of(obs), torch.as_tensor(ep.log_prob)
    norms = []
    for epoch in range(cfg.epochs):
        if epoch == 0 or cfg.recompute_advantages:
            with torch.no_grad():
                V = net.logits_and_value(obs)[1].numpy()
            A = gae.gae_advantages(rewards, V, ep.game, ep.games, cfg.gamma, cfg.gae_lambda)
            T = torch.as_tensor(A + V)
        for rows in np.array_split(epoch_order(cfg.seed, update, epoch, ep.moves),
                                   cfg.sgd_minibatches):
            a = A[rows].astype(np.float64)
            if cfg.normalize_advantages:
                a = (a - a.mean()) / (a.std() + 1e-8)
            a = torch.as_tensor(a, dtype=torch.float32)
            logits, value = net.logits_and_value(obs[rows])
            log_prob, entropy = actions.log_prob_entropy(logits, mask[rows], phases[rows],
                                                         types[rows], args[rows])
            ratio = torch.exp(log_prob - old[rows])
            policy = -torch.min(ratio * a,
                                ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
            loss = (policy + cfg.value_coef * ((value - T[rows]) ** 2).mean()
                    - cfg.entropy_coef * entropy.mean())
            opt.zero_grad()
            loss.backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_(net.parameters(),
                                                              cfg.max_grad_norm)))
            opt.step()
    return net, norms


@needs_stage4
@pytest.mark.parametrize("changes", [
    {},
    {"recompute_advantages": False, "normalize_advantages": False, "clip": 0.05},
    {"epochs": 2, "sgd_minibatches": 5, "minibatch": 37, "max_grad_norm": 1e-3},
], ids=["defaults", "once-unnormalized-tight-clip", "chunked-and-clipped"])
def test_an_update_is_the_documented_loop(tmp_path, play_calls, changes):
    """step() plays the games, then takes exactly the steps reference_update takes on them:
    the same weights (to float tolerance) and gradient norms. The chunked case splits each
    minibatch into forward/backward chunks of at most `minibatch` moves: the same steps."""
    cfg = dataclasses.replace(TINY, **changes)
    trainer = Trainer(cfg, tmp_path)
    for group in trainer.optimizer.param_groups:
        group["eps"] = ADAM_EPS  # as reference_update's (see ADAM_EPS)
    perturb(trainer.net, 3)
    before = copy.deepcopy(trainer.net)
    norms = []
    real_clip = torch.nn.utils.clip_grad_norm_

    def clip_spy(*args, **kwargs):
        norms.append(float(real_clip(*args, **kwargs)))
        return torch.tensor(norms[-1])

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.nn.utils, "clip_grad_norm_", clip_spy)
        metrics = trainer.step()
    (_, ep), = play_calls
    want, want_norms = reference_update(before, ep, cfg)
    assert len(norms) == len(want_norms) == cfg.epochs * cfg.sgd_minibatches
    np.testing.assert_allclose(norms, want_norms, rtol=1e-4)
    if "max_grad_norm" in changes:
        assert min(norms) > 10 * cfg.max_grad_norm  # so the clipping mattered
    for k, v in want.state_dict().items():
        torch.testing.assert_close(trainer.net.state_dict()[k], v, rtol=1e-4, atol=1e-6, msg=k)
    assert metrics["optimizer_steps"] == len(norms) and metrics["epochs_run"] == cfg.epochs
    assert metrics["grad_norm"] == pytest.approx(np.mean(want_norms), rel=1e-4)
    # Adam stepped once per minibatch.
    assert all(s["step"] == len(norms) for s in trainer.optimizer.state_dict()["state"].values())


@needs_stage4
def test_the_metrics(tmp_path, play_calls, monkeypatch):
    """Every documented statistic, from the games played, the critic before the update and the
    ppo_loss calls: the last epoch's approximate KL and clip fraction, the means of the losses
    over every move of every epoch. A tight clip and a large lr make some ratios leave the
    band."""
    calls = spy_on_ppo_loss(monkeypatch)
    cfg = dataclasses.replace(TINY, clip=0.02, lr=1e-2, minibatch=10_000)
    trainer = Trainer(cfg, tmp_path)
    perturb(trainer.net, 4)
    before = copy.deepcopy(trainer.net)
    metrics = trainer.step()
    (_, ep), = play_calls
    assert STEP_KEYS | PPO_KEYS <= set(metrics), f"missing {STEP_KEYS | PPO_KEYS - set(metrics)}"
    assert json.loads(json.dumps(metrics, allow_nan=False)) == metrics

    game_reward = game_rewards(ep, cfg.reward)
    rewards = final_move_rewards(ep, game_reward)
    returns = actor_critic.discounted_returns(rewards, ep.game, ep.games, cfg.gamma)
    with torch.no_grad():
        values = outputs(before, ep)[0].numpy()
    advantages = gae.gae_advantages(rewards, values, ep.game, ep.games, cfg.gamma, cfg.gae_lambda)
    assert metrics["reward"] == pytest.approx(game_reward.mean(), rel=1e-6)
    assert metrics["return"] == pytest.approx(returns.mean(), rel=1e-5)
    assert metrics["value"] == pytest.approx(values.astype(np.float64).mean(), rel=1e-4, abs=1e-6)
    assert metrics["target"] == pytest.approx((advantages + values).astype(np.float64).mean(),
                                              rel=1e-4, abs=1e-6)
    assert metrics["advantage_std"] == pytest.approx(advantages.astype(np.float64).std(),
                                                     rel=1e-4)
    assert metrics["explained_variance"] == pytest.approx(
        actor_critic.explained_variance(returns, values), rel=1e-4, abs=1e-5)

    assert metrics["epochs_run"] == cfg.epochs
    assert metrics["optimizer_steps"] == cfg.epochs * cfg.sgd_minibatches == len(calls)
    last = calls[-cfg.sgd_minibatches:]  # one chunk per minibatch
    ratio = np.concatenate([c.ratio for c in last]).astype(np.float64)
    log_ratio = np.concatenate([c.log_prob - c.old_log_prob for c in last]).astype(np.float64)
    assert len(ratio) == ep.moves
    assert metrics["approx_kl"] == pytest.approx(np.mean((ratio - 1) - log_ratio), rel=1e-3,
                                                 abs=1e-9)
    clip_fraction = np.mean(np.abs(ratio - 1) > cfg.clip)
    assert 0 < clip_fraction < 1
    assert metrics["clip_fraction"] == pytest.approx(clip_fraction, abs=2 / ep.moves)
    assert metrics["approx_kl"] > 0

    # The losses: the means over every chunk of every epoch, by the chunks' sizes.
    sizes = np.array([len(c.ratio) for c in calls])
    assert sizes.sum() == cfg.epochs * ep.moves
    log_prob = np.concatenate([c.log_prob for c in calls]).astype(np.float64)
    assert metrics["log_prob"] == pytest.approx(log_prob.mean(), rel=1e-5)
    value_loss = np.concatenate([(c.value - c.targets) ** 2 for c in calls]).astype(np.float64)
    assert metrics["value_loss"] == pytest.approx(value_loss.mean(), rel=1e-4)
    for k in ("loss", "policy_loss", "entropy"):
        assert math.isfinite(metrics[k]), k
    assert metrics["entropy"] > 0


@needs_stage4
def test_the_first_minibatch_starts_at_ratio_one(tmp_path, play_calls, monkeypatch):
    """The first minibatch of the first epoch scores its moves under the net that played them:
    its log-probs are the recorded ones (to float tolerance) and every ratio is 1. Its old
    log-probs are exactly the recorded ones, in epoch_order's order."""
    calls = spy_on_ppo_loss(monkeypatch)
    cfg = dataclasses.replace(TINY, minibatch=10_000)
    trainer = Trainer(cfg, tmp_path)
    perturb(trainer.net, 5)
    trainer.step()
    (_, ep), = play_calls
    rows = np.array_split(epoch_order(cfg.seed, 0, 0, ep.moves), cfg.sgd_minibatches)[0]
    first = calls[0]
    assert np.array_equal(first.old_log_prob, ep.log_prob[rows])
    np.testing.assert_allclose(first.log_prob, ep.log_prob[rows], rtol=0, atol=1e-5)
    np.testing.assert_allclose(first.ratio, 1, rtol=0, atol=1e-5)
    # Later minibatches see a net that has taken steps already.
    assert np.abs(calls[-1].ratio - 1).max() > 1e-3


@needs_stage4
def test_one_unclipped_unnormalized_step_is_stage_4s_update(tmp_path, play_calls):
    """epochs 1, sgd_minibatches 1, normalize_advantages False and a huge clip: at ratio 1 the
    gradient of ratio * A is A times that of log_prob, so one PPO update is one GAE update.
    Under the same settings a gae Trainer starts from the same net and plays the same games.
    max_grad_norm is small enough that the clipping matters."""
    common = dict(updates=1, games_per_update=5, eval_games=4, hidden=32, layers=1,
                  opponent="greedy", seed=12, lr=3e-3, max_grad_norm=0.01, minibatch=100,
                  reward="vp", entropy_coef=0.01, gamma=0.95, value_coef=0.7, gae_lambda=0.8)
    ours = Trainer(Config(**common, epochs=1, sgd_minibatches=1, normalize_advantages=False,
                          clip=1e6), tmp_path / "ppo")
    theirs = gae.Trainer(gae.Config(**common), tmp_path / "gae")
    assert_same_weights(ours.net, theirs.net)
    before = copy.deepcopy(theirs.net)
    got, want = ours.step(), theirs.step()
    (_, ep), (_, ep_gae) = play_calls
    assert np.array_equal(ep.types, ep_gae.types) and np.array_equal(ep.args, ep_gae.args)
    assert np.array_equal(ep.game, ep_gae.game) and np.array_equal(ep.vp, ep_gae.vp)
    assert want["grad_norm"] > 2 * common["max_grad_norm"]  # so the clipping mattered
    assert_same_step(ours.net, theirs.net, before, common["lr"])
    for k, v in theirs.net.state_dict().items():
        torch.testing.assert_close(ours.net.state_dict()[k], v, rtol=0, atol=1e-6, msg=k)
    for k in ("reward", "return", "target", "advantage_std", "value", "explained_variance",
              "value_loss", "entropy", "log_prob", "grad_norm"):
        assert got[k] == pytest.approx(want[k], rel=1e-4, abs=1e-6), k
    assert got["epochs_run"] == 1 and got["optimizer_steps"] == 1
    assert got["clip_fraction"] == 0 and got["approx_kl"] == pytest.approx(0, abs=1e-8)


@needs_stage4
def test_target_kl_stops_the_epochs(tmp_path):
    """A tiny target_kl: the first epoch's KL (its later minibatches see a net that has
    stepped) exceeds it, so only one epoch runs, and the log line says so. 0: every epoch."""
    cfg = dataclasses.replace(TINY, epochs=4, sgd_minibatches=2)
    stopped = Trainer(dataclasses.replace(cfg, target_kl=1e-9), tmp_path / "a")
    m = stopped.step()
    assert m["approx_kl"] > 1e-9
    assert m["epochs_run"] == 1 < cfg.epochs and m["optimizer_steps"] == 2
    assert "epochs 1/4" in stopped.log_line(m)
    full = Trainer(cfg, tmp_path / "b")
    m = full.step()
    assert m["epochs_run"] == 4 and m["optimizer_steps"] == 8
    assert "epochs" not in full.log_line(m)
    # A target no epoch reaches stops nothing.
    loose = Trainer(dataclasses.replace(cfg, target_kl=10.0), tmp_path / "c")
    assert loose.step()["epochs_run"] == 4


@needs_stage4
def test_recompute_advantages(tmp_path, monkeypatch):
    """True: the critic's values, the advantages and the targets are recomputed at the start of
    every epoch, from the critic as it is then; False: once. Both train, to different nets."""
    calls = []
    real = gae.gae_advantages

    def spy(rewards, values, *rest):
        out = real(rewards, values, *rest)
        calls.append((values.copy(), out.copy()))
        return out

    monkeypatch.setattr(gae, "gae_advantages", spy)
    nets = {}
    for recompute in (True, False):
        calls.clear()
        cfg = dataclasses.replace(TINY, epochs=3, recompute_advantages=recompute)
        trainer = Trainer(cfg, tmp_path / str(recompute))
        m = trainer.step()
        assert m["epochs_run"] == 3
        assert all(math.isfinite(v) for v in m.values()), m
        assert len(calls) == (3 if recompute else 1)
        nets[recompute] = trainer.net
        if recompute:
            (v0, a0), (v1, a1), (v2, a2) = calls
            assert np.abs(v1 - v0).max() > 1e-4 and np.abs(a1 - a0).max() > 1e-4
            assert np.abs(v2 - v1).max() > 1e-4
    sa, sb = nets[True].state_dict(), nets[False].state_dict()
    assert not all(torch.equal(sa[k], sb[k]) for k in sa)


@needs_stage4
@pytest.mark.parametrize("normalize", [True, False])
def test_normalize_advantages_per_minibatch(tmp_path, play_calls, monkeypatch, normalize):
    """Each ppo_loss call sees one whole minibatch (one chunk per minibatch). True: its
    advantages are GAE's for those moves (from the critic before the update) rescaled to mean
    0 and std 1; False: GAE's, unchanged."""
    calls = spy_on_ppo_loss(monkeypatch)
    cfg = dataclasses.replace(TINY, epochs=1, minibatch=10_000, normalize_advantages=normalize)
    trainer = Trainer(cfg, tmp_path)
    perturb(trainer.net, 6)
    before = copy.deepcopy(trainer.net)
    trainer.step()
    (_, ep), = play_calls
    rewards = final_move_rewards(ep, game_rewards(ep, cfg.reward))
    with torch.no_grad():
        values = outputs(before, ep)[0].numpy()
    A = gae.gae_advantages(rewards, values, ep.game, ep.games, cfg.gamma, cfg.gae_lambda)
    order = np.array_split(epoch_order(cfg.seed, 0, 0, ep.moves), cfg.sgd_minibatches)
    assert len(calls) == cfg.sgd_minibatches
    for c, rows in zip(calls, order):
        a = c.advantages.astype(np.float64)
        want = A[rows].astype(np.float64)
        if normalize:
            assert a.mean() == pytest.approx(0, abs=1e-5) and a.std() == pytest.approx(1, rel=1e-4)
            want = (want - want.mean()) / want.std()
        np.testing.assert_allclose(a, want, rtol=1e-4, atol=1e-5)


@needs_stage4
def test_minibatch_still_caps_every_forward_pass(tmp_path):
    """Minibatches of about 130 moves, `minibatch` 40: the net never runs on more than 40 moves
    at once, and a minibatch is split into several chunks."""
    cfg = dataclasses.replace(TINY, sgd_minibatches=2, minibatch=40)
    trainer = Trainer(cfg, tmp_path)
    sizes = []
    logits_and_value = trainer.net.logits_and_value

    def spy(obs):
        sizes.append((len(obs), torch.is_grad_enabled()))
        return logits_and_value(obs)

    trainer.net.logits_and_value = spy
    m = trainer.step()
    assert m["moves"] > 2 * 2 * 40  # several chunks per minibatch
    assert max(n for n, _ in sizes) <= 40
    with_grad = [n for n, grad in sizes if grad]
    assert sum(with_grad) == cfg.epochs * m["moves"]
    assert len(with_grad) > cfg.epochs * cfg.sgd_minibatches


@needs_stage4
def test_optimize_draws_nothing_from_any_generator(tmp_path):
    """Neither training generator nor torch's global one moves during optimize(): shuffling
    has generators of its own."""
    trainer = Trainer(TINY, tmp_path)
    ep = play(Agent(trainer.net, generator=gen(1)), "greedy", games=3, first_seed=77,
              generator=gen(2), record=True)
    agent, bot, glob = (trainer.agent_gen.get_state(), trainer.bot_gen.get_state(),
                        torch.get_rng_state())
    trainer.optimize(ep)
    assert torch.equal(trainer.agent_gen.get_state(), agent)
    assert torch.equal(trainer.bot_gen.get_state(), bot)
    assert torch.equal(torch.get_rng_state(), glob)


@needs_stage4
def test_optimize_rejects_episodes_without_moves(tmp_path):
    trainer = Trainer(TINY, tmp_path)
    ep = play(Agent(trainer.net, generator=gen(1)), "greedy", games=2, generator=gen(2))
    with pytest.raises(ValueError):
        trainer.optimize(ep)


# ---- runs ----------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def straight(tmp_path_factory):
    """A complete fresh run of TINY, shared by the tests (all marked needs_stage4, so it is
    only made once the lab steps are written)."""
    run_dir = tmp_path_factory.mktemp("straight")
    trainer = Trainer(TINY, run_dir)
    log: list[str] = []
    trainer.run(log=log.append)
    return SimpleNamespace(trainer=trainer, dir=run_dir, log=log, metrics=read_metrics(run_dir))


@needs_stage4
def test_run_writes_the_metrics_lines_a_checkpoint_and_the_log(straight):
    lines = straight.metrics
    assert [line["update"] for line in lines] == list(range(TINY.updates + 1))
    evals = eval_updates(TINY)
    for line in lines[1:]:
        u = line["update"]
        assert STEP_KEYS | PPO_KEYS <= set(line), f"update {u} misses some keys"
        assert (EVAL_KEYS <= set(line)) == (u in evals), f"update {u}"
        assert line["epochs_run"] == TINY.epochs
        assert line["optimizer_steps"] == TINY.epochs * TINY.sgd_minibatches
        for k, v in line.items():
            assert isinstance(v, (int, float)) and math.isfinite(v), (u, k, v)
    checkpoint = torch.load(straight.dir / "checkpoint.pt", weights_only=True)
    assert checkpoint["algorithm"] == "ppo" and checkpoint["update"] == TINY.updates
    assert Trainer.saved_config(straight.dir) == TINY
    update_lines = [straight.trainer.log_line(m) for m in lines[1:]]
    assert [s for s in straight.log if s in update_lines] == update_lines
    for s in update_lines:
        assert "kl " in s and "clipped" in s and "value loss" in s and "\n" not in s


@needs_stage4
def test_two_fresh_runs_are_identical(straight, tmp_path):
    trainer = Trainer(TINY, tmp_path)
    trainer.run(log=None)
    assert_same_weights(trainer.net, straight.trainer.net)
    assert_same_optimizer(trainer.optimizer, straight.trainer.optimizer)
    assert [untimed(x) for x in read_metrics(tmp_path)] == [untimed(x) for x in straight.metrics]


@needs_stage4
@pytest.mark.parametrize("stop", [1, 2])
def test_stop_and_resume_equals_never_stopping(straight, tmp_path, stop):
    """Run `stop` updates, then resume to the end: the same weights, optimizer state and
    metrics lines (but timing, and the extra evaluation the stopped run made after its last
    update) as the run that never stopped."""
    Trainer(dataclasses.replace(TINY, updates=stop), tmp_path).run(log=None)
    resumed = Trainer(TINY, tmp_path)
    assert resumed.update == stop and resumed.config == TINY
    resumed.run(log=None)
    assert_same_weights(resumed.net, straight.trainer.net)
    assert_same_optimizer(resumed.optimizer, straight.trainer.optimizer)
    got = [untimed(x) for x in read_metrics(tmp_path)]
    want = [untimed(x) for x in straight.metrics]
    assert [x["update"] for x in got] == [x["update"] for x in want]
    for g, w in zip(got, want):
        if g["update"] == stop and stop not in eval_updates(TINY):
            assert EVAL_KEYS <= set(g)
            g = {k: v for k, v in g.items() if k not in EVAL_KEYS}
        assert g == w, f"update {g['update']}"


@needs_stage4
@pytest.mark.parametrize("changes", [{"clip": 0.3}, {"epochs": 2}, {"sgd_minibatches": 8},
                                     {"normalize_advantages": False}, {"target_kl": 0.01},
                                     {"recompute_advantages": False}, {"gamma": 1.0}])
def test_resume_rejects_a_different_ppo_setting(tmp_path, changes):
    Trainer(TINY, tmp_path).save()
    with pytest.raises(ValueError) as exc:
        Trainer(dataclasses.replace(TINY, **changes), tmp_path)
    for name in changes:
        assert name in str(exc.value)


@needs_stage4
def test_ppo_and_gae_refuse_each_others_run_directories(tmp_path):
    gae.Trainer(gae.Config(hidden=16, layers=1), tmp_path / "gae").save()
    Trainer(Config(hidden=16, layers=1), tmp_path / "ppo").save()
    for call, other in ((lambda: Trainer(Config(hidden=16, layers=1), tmp_path / "gae"), "gae"),
                        (lambda: Trainer.saved_config(tmp_path / "gae"), "gae"),
                        (lambda: gae.Trainer(gae.Config(hidden=16, layers=1), tmp_path / "ppo"),
                         "ppo"),
                        (lambda: gae.Trainer.saved_config(tmp_path / "ppo"), "ppo")):
        with pytest.raises(ValueError) as exc:
            call()
        assert other in str(exc.value)


# ---- the CLI -------------------------------------------------------------------------------------

CLI = Path(__file__).resolve().parents[1] / "train.py"


def cli(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, str(CLI), *map(str, args)], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=300)


def assert_one_line_error(r: subprocess.CompletedProcess, *words: str):
    assert r.returncode == 2, (r.stdout, r.stderr)
    err = r.stderr.strip()
    assert err and "\n" not in err and "Traceback" not in r.stderr, r.stderr
    for word in words:
        assert word in err, (word, err)


@pytest.fixture(scope="module")
def parser():
    """train.py's argument parser, loaded in this process."""
    spec = importlib.util.spec_from_file_location("train_cli_for_ppo_tests", CLI)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_parser()


BOOL_SPELLINGS = [("true", True), ("True", True), ("TRUE", True), ("1", True), ("yes", True),
                  ("Yes", True), ("false", False), ("False", False), ("0", False), ("no", False),
                  ("NO", False)]


@pytest.mark.parametrize("flag", ["--normalize-advantages", "--recompute-advantages"])
@pytest.mark.parametrize("text,value", BOOL_SPELLINGS)
def test_bool_flags_parse(parser, flag, text, value):
    args = parser.parse_args(["ppo", "--run", "r", flag, text])
    assert getattr(args, flag[2:].replace("-", "_")) is value


@pytest.mark.parametrize("text", ["maybe", "", "2", "tru", "on", "-1", "none"])
def test_bool_flags_reject_anything_else(parser, capsys, text):
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["ppo", "--run", "r", "--normalize-advantages", text])
    assert exc.value.code == 2
    assert "--normalize-advantages" in capsys.readouterr().err


def test_ppo_flags_are_typed(parser):
    args = parser.parse_args(["ppo", "--run", "r", "--clip", "0.1", "--epochs", "3",
                              "--sgd-minibatches", "8", "--target-kl", "0.02"])
    assert (args.clip, args.epochs, args.sgd_minibatches, args.target_kl) == (0.1, 3, 8, 0.02)
    assert type(args.epochs) is int and type(args.clip) is float
    for flag in ("--epochs", "--sgd-minibatches"):
        with pytest.raises(SystemExit):
            parser.parse_args(["ppo", "--run", "r", flag, "2.5"])


def test_ppo_help_lists_every_flag(tmp_path):
    r = cli("ppo", "--help", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    for f in dataclasses.fields(Config):
        assert "--" + f.name.replace("_", "-") in r.stdout, f.name
    assert "Stage 5" in r.stdout
    assert "ppo" in cli("--help", cwd=tmp_path).stdout


@needs_stage4
def test_ppo_trains_resumes_and_keeps_its_settings(tmp_path):
    """A tiny run with both bools false; resuming with only --updates keeps every setting; a
    changed PPO setting (a number or a bool) is a one-line error that leaves the run alone."""
    run_dir = tmp_path / "runs" / "ppo"
    first = ["--updates", "1", "--games-per-update", "3", "--eval-games", "2", "--hidden", "16",
             "--layers", "1", "--opponent", "greedy", "--reward", "vp", "--epochs", "2",
             "--sgd-minibatches", "2", "--clip", "0.1", "--normalize-advantages", "false",
             "--recompute-advantages", "No", "--threads", "1"]
    r = cli("ppo", "--run", run_dir, *first, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "kl " in r.stdout and "clipped" in r.stdout
    want = Config(updates=1, games_per_update=3, eval_games=2, hidden=16, layers=1,
                  opponent="greedy", reward="vp", epochs=2, sgd_minibatches=2, clip=0.1,
                  normalize_advantages=False, recompute_advantages=False)
    assert Trainer.saved_config(run_dir) == want
    lines = read_metrics(run_dir)
    assert [x["update"] for x in lines] == [0, 1]
    assert PPO_KEYS <= set(lines[1]) and lines[1]["optimizer_steps"] == 4

    r = cli("ppo", "--run", run_dir, "--updates", "2", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert Trainer.saved_config(run_dir) == dataclasses.replace(want, updates=2)
    assert [x["update"] for x in read_metrics(run_dir)] == [0, 1, 2]

    before = (run_dir / "checkpoint.pt").read_bytes()
    for args, name in ((["--clip", "0.3"], "clip"),
                       (["--normalize-advantages", "true"], "normalize_advantages")):
        r = cli("ppo", "--run", run_dir, *args, cwd=tmp_path)
        assert_one_line_error(r, name)
    assert (run_dir / "checkpoint.pt").read_bytes() == before


def test_an_invalid_bool_or_ppo_setting_is_an_error_and_makes_no_run(tmp_path):
    r = cli("ppo", "--run", tmp_path / "run", "--recompute-advantages", "maybe", cwd=tmp_path)
    assert r.returncode == 2 and "--recompute-advantages" in r.stderr
    assert "Traceback" not in r.stderr
    r = cli("ppo", "--run", tmp_path / "run", "--epochs", "0", cwd=tmp_path)
    assert_one_line_error(r, "epochs")
    assert not (tmp_path / "run").exists()
