"""Tests for catan_rl/expert.py: the two-part cross-entropy and value targets on hand-made cases,
the generated data (valid targets, determinism, training boards only), and resuming a run."""

import dataclasses
import json

import numpy as np
import pytest
import torch

from catan_rl import actions, actor_critic, expert, export
from catan_rl.engine import ce

ROAD = int(ce.ActionType.BUILD_ROAD)
SETTLE = int(ce.ActionType.BUILD_SETTLEMENT)
END = int(ce.ActionType.END_TURN)
PLAY_DEV = int(ce.ActionType.PLAY_DEV)
MAIN = int(ce.Phase.MAIN)
YOP = int(ce.Phase.YOP_PICK)
EDGE0 = ce.MASK_SECTIONS["edge"][0]
SETTLE0 = ce.MASK_SECTIONS["settlement"][0]
RES0 = ce.MASK_SECTIONS["resource"][0]


def _row(entries: dict[int, float]) -> torch.Tensor:
    t = torch.zeros(ce.MASK_SIZE)
    for k, v in entries.items():
        t[k] = v
    return t


def _case():
    """Two decisions: a MAIN one (roads 3 and 10, settlement 7, end turn legal) and a YOP_PICK
    one (resources 1 and 4); random logits; visit targets over some of the legal moves."""
    mask = torch.zeros(2, ce.MASK_SIZE, dtype=torch.uint8)
    for k in (ROAD, SETTLE, END, EDGE0 + 3, EDGE0 + 10, SETTLE0 + 7):
        mask[0, k] = 1
    for k in (PLAY_DEV, RES0 + 1, RES0 + 4):
        mask[1, k] = 1
    target = torch.stack([
        _row({ROAD: 0.5, END: 0.5, EDGE0 + 3: 0.25, EDGE0 + 10: 0.75}),
        _row({PLAY_DEV: 1.0, RES0 + 1: 0.2, RES0 + 4: 0.8})])
    moves = [[(ROAD, 3, 0.125), (ROAD, 10, 0.375), (END, 0, 0.5)],
             [(PLAY_DEV, 1, 0.2), (PLAY_DEV, 4, 0.8)]]
    phases = torch.tensor([MAIN, YOP])
    logits = torch.randn(2, ce.MASK_SIZE, generator=torch.Generator().manual_seed(3))
    return logits, mask, phases, target, moves


def test_cross_entropy_equals_the_joint_moves_cross_entropy():
    logits, mask, phases, target, moves = _case()
    got, entropy = expert.policy_cross_entropy(logits, mask, phases, target)
    for b in range(2):
        types = torch.tensor([t for t, _, _ in moves[b]])
        args = torch.tensor([a for _, a, _ in moves[b]])
        n = len(types)
        lp, _ = actions.log_prob_entropy(logits[b:b + 1].expand(n, -1),
                                         mask[b:b + 1].expand(n, -1), phases[b:b + 1].expand(n),
                                         types, args)
        p = torch.tensor([q for _, _, q in moves[b]])
        assert got[b].item() == pytest.approx(-(p * lp).sum().item(), rel=1e-5)
        assert entropy[b].item() == pytest.approx(-(p * p.log()).sum().item(), rel=1e-5)


def test_cross_entropy_is_the_entropy_at_the_target():
    _, mask, phases, target, _ = _case()
    # Logits that give exactly the target: log of each part's probabilities (others very low).
    logits = torch.where(target > 0, target.clamp_min(1e-30).log(), torch.tensor(-30.0))
    logits[1, RES0:RES0 + 5] = torch.where(target[1, RES0:RES0 + 5] > 0,
                                           target[1, RES0:RES0 + 5].clamp_min(1e-30).log(),
                                           torch.tensor(-30.0))
    got, entropy = expert.policy_cross_entropy(logits, mask, phases, target)
    torch.testing.assert_close(got, entropy, atol=1e-5, rtol=1e-5)
    losses = expert.expert_loss(logits, torch.zeros(2), mask, phases, target, torch.zeros(2), 0.5)
    assert abs(losses.kl.item()) < 1e-5


def test_cross_entropy_one_hot_is_minus_log_prob_and_gradient_is_finite():
    logits, mask, phases, _, _ = _case()
    logits.requires_grad_(True)
    target = torch.stack([_row({SETTLE: 1.0, SETTLE0 + 7: 1.0}),
                          _row({PLAY_DEV: 1.0, RES0 + 4: 1.0})])
    got, entropy = expert.policy_cross_entropy(logits, mask, phases, target)
    lp, _ = actions.log_prob_entropy(logits, mask, phases, torch.tensor([SETTLE, PLAY_DEV]),
                                     torch.tensor([7, 4]))
    torch.testing.assert_close(got, -lp)
    torch.testing.assert_close(entropy, torch.zeros(2))
    got.sum().backward()
    assert torch.isfinite(logits.grad).all()
    illegal = mask == 0
    assert (logits.grad[illegal] == 0).all()


def test_expert_loss_combines_policy_and_value():
    logits, mask, phases, target, _ = _case()
    value = torch.tensor([0.2, 0.9])
    vt = torch.tensor([0.0, 1.0])
    losses = expert.expert_loss(logits, value, mask, phases, target, vt, value_coef=0.5)
    assert losses.value.item() == pytest.approx((0.04 + 0.01) / 2)
    assert losses.total.item() == pytest.approx(losses.policy.item() + 0.5 * losses.value.item())


def test_value_targets_discount_the_win_over_the_remaining_moves():
    data = {"game": np.array([0, 0, 1, 2]), "index": np.array([0, 3, 2, 0]),
            "winner": np.array([1, 2, -1], dtype=np.int8), "seat": np.array([1, 3, 0]),
            "decisions": np.array([5, 4, 3])}
    got = expert.value_targets(data, gamma=0.5)
    np.testing.assert_allclose(got, [0.5 ** 4, 0.5 ** 1, 0.0, 0.0])


def test_training_value_targets_mix_in_the_root_value():
    data = {"game": np.array([0, 0]), "index": np.array([0, 1]),
            "winner": np.array([1], dtype=np.int8), "seat": np.array([1]),
            "decisions": np.array([2]), "root_value": np.array([0.2, 0.6], dtype=np.float32)}
    cfg = expert.Config(init_from="x", gamma=0.5)
    np.testing.assert_allclose(expert.training_value_targets(data, cfg), [0.5, 1.0])
    mixed = dataclasses.replace(cfg, value_mix=0.25)
    np.testing.assert_allclose(expert.training_value_targets(data, mixed),
                               [0.75 * 0.5 + 0.25 * 0.2, 0.75 * 1.0 + 0.25 * 0.6], rtol=1e-6)


# ---- generated data ---------------------------------------------------------------------------


def _small_net(seed: int = 0) -> actor_critic.ActorCriticNet:
    torch.manual_seed(seed)
    net = actor_critic.make_net("mlp", 32, 1)
    with torch.no_grad():  # a policy and values clearly different from uniform and from 0
        net.head.weight.mul_(100)
        net.value_head.weight.mul_(30)
        net.value_head.bias.fill_(0.3)
    return net


GEN = dict(simulations=8, determinizations=2)


@pytest.fixture(scope="module")
def data():
    return expert.generate(_small_net(), 4, 1_000_000, seed=5, threads=2, **GEN)


def test_targets_are_distributions_over_legal_moves(data):
    target, mask, phases = data["target"], data["mask"], data["phases"]
    assert len(target) > 20
    assert np.all(target >= 0)
    np.testing.assert_allclose(target[:, :actions.NUM_TYPES].sum(axis=1), 1, atol=1e-5)
    assert np.all(mask[target > 0] > 0)  # no mass on an illegal entry
    cols = actions._SECTION_COLUMNS_NP
    for t in range(actions.NUM_TYPES):
        has = target[:, t] > 0
        if not has.any():
            continue
        sec = actions._arg_sections_np(np.full(has.sum(), t), phases[has])
        padded = np.concatenate([target[has], np.zeros((has.sum(), 1), np.float32)], axis=1)
        sums = padded[np.arange(has.sum())[:, None], cols[sec]].sum(axis=1)
        np.testing.assert_allclose(sums[sec > 0], 1, atol=1e-5)
    # The move search played is legal; its type had visits (the most visited move).
    rows = np.arange(len(target))
    assert np.all(mask[rows, data["types"]] > 0)
    assert np.all(target[rows, data["types"]] > 0)
    # Forced moves are not recorded: every row has at least two legal moves.
    legal_types = mask[:, :actions.NUM_TYPES].sum(axis=1)
    single = legal_types == 1
    sec = actions._arg_sections_np(data["types"][single], phases[single])
    padded = np.concatenate([mask[single], np.zeros((single.sum(), 1), np.uint8)], axis=1)
    legal_args = padded[np.arange(single.sum())[:, None], cols[sec]].sum(axis=1)
    assert np.all(legal_args[sec > 0] >= 2) and np.all(sec > 0)


def test_generation_is_deterministic_and_independent_of_threads(data):
    again = expert.generate(_small_net(), 4, 1_000_000, seed=5, threads=1, **GEN)
    for k in ("obs", "mask", "target", "types", "args", "game", "index", "root_value", "winner",
              "vp", "turns", "decisions", "seat"):
        np.testing.assert_array_equal(again[k], data[k], err_msg=k)
    other = expert.generate(_small_net(), 4, 1_000_004, seed=5, threads=3, **GEN)
    assert not np.array_equal(other["obs"][:5], data["obs"][:5])


def test_searcher_seats_and_boards(data):
    np.testing.assert_array_equal(data["seat"], [0, 1, 2, 3])
    # Game i is on board first_seed + i: the first recorded observation of game 0 is the
    # searcher's view of that board's first decision (seat 0 places first and has a choice).
    g = ce.Game(seed=1_000_000)
    np.testing.assert_array_equal(data["obs"][0], g.observation())


def test_generation_never_uses_evaluation_boards():
    with pytest.raises(ValueError, match="evaluation boards"):
        expert.generate(_small_net(), 2, 1, **GEN)
    with pytest.raises(ValueError, match="evaluation boards"):
        expert.generate(_small_net(), 2, 999_999, **GEN)
    for k in range(0, 50):
        assert expert.data_seed(k) >= expert.MIN_TRAIN_SEED


# ---- runs -------------------------------------------------------------------------------------


def _init(tmp_path):
    path = tmp_path / "init.pt"
    net = _small_net()
    torch.save({"algorithm": "ppo", "config": {"arch": "mlp", "hidden": 32, "layers": 1},
                "net": net.state_dict(), "update": 0}, path)
    return path


def _config(init, **kw) -> expert.Config:
    base = dict(init_from=str(init), iterations=2, games=6, simulations=4, determinizations=1,
                gen_threads=2, buffer=2, epochs=1.0, batch=32, heldout_games=2)
    return expert.Config(**{**base, **kw})


def _weights(run_dir):
    return torch.load(run_dir / "checkpoint.pt", weights_only=True)["net"]


def test_run_trains_and_resume_repeats_it(tmp_path):
    init = _init(tmp_path)
    straight = tmp_path / "straight"
    history = expert.run(straight, _config(init), log=None)
    assert [h["iteration"] for h in history] == [1, 2]
    assert all(h["steps"] >= 1 for h in history)
    for k in (1, 2):
        d = straight / f"iter{k:02d}"
        assert (d / "data.npz").exists() and (d / "weights.bin").exists()
        assert json.loads((d / "metrics.json").read_text())["iteration"] == k
    # The exported weights are the checkpoint's net.
    ck = torch.load(straight / "iter02" / "checkpoint.pt", weights_only=True)
    assert ck["algorithm"] == "expert" and ck["update"] == 2
    net = actor_critic.make_net("mlp", 32, 1)
    net.load_state_dict(ck["net"])
    assert export.to_bytes(net) == (straight / "iter02" / "weights.bin").read_bytes()
    # Training changed the net.
    start = torch.load(init, weights_only=True)["net"]
    assert any(not torch.equal(start[k], ck["net"][k]) for k in start)

    # One iteration, then resume for the second: the same weights.
    resumed = tmp_path / "resumed"
    expert.run(resumed, dataclasses.replace(_config(init), iterations=1), log=None)
    one = _weights(resumed)
    expert.run(resumed, _config(init), log=None)
    two = _weights(resumed)
    for k, v in _weights(straight).items():
        torch.testing.assert_close(two[k], v, rtol=0, atol=0)
    assert any(not torch.equal(one[k], two[k]) for k in one)

    # Interrupted after generating iteration 2's data but before training on it: the data is
    # reused, and the result is the same again.
    partial = tmp_path / "partial"
    expert.run(partial, dataclasses.replace(_config(init), iterations=1), log=None)
    (partial / "iter02").mkdir()
    (partial / "iter02" / "data.npz").write_bytes((straight / "iter02" / "data.npz").read_bytes())
    expert.run(partial, _config(init), log=None)
    for k, v in _weights(straight).items():
        torch.testing.assert_close(_weights(partial)[k], v, rtol=0, atol=0)


def test_run_refuses_other_settings(tmp_path):
    init = _init(tmp_path)
    run_dir = tmp_path / "r"
    expert.run(run_dir, dataclasses.replace(_config(init), iterations=1), log=None)
    with pytest.raises(ValueError, match="other settings"):
        expert.run(run_dir, _config(init, lr=1e-3), log=None)
    expert.run(run_dir, _config(init, iterations=1, gen_threads=3), log=None)  # allowed


def test_config_checks(tmp_path):
    with pytest.raises(ValueError):
        expert.Config().check()
    with pytest.raises(ValueError):
        _config(_init(tmp_path), opponents="bogus").check()
    with pytest.raises(ValueError):
        _config(_init(tmp_path), heldout_games=6).check()
