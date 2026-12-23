"""ce.GraphNet, ce.graph_rollout and mlx_net.cpp_source.CppSource: the C++ dcog1v1 self-play
of a GraphNet, against torch and MLX.

The nets are torch GraphNets of the C++ encoder's sizes (ce.GRAPH_SIZES) with random weights,
exported with graphnet_export.to_bytes; the MLX net is convert.torch_to_mlx of the same net, so
the recorded behaviour log-probs and values must match what the trainer recomputes."""

import numpy as np
import pytest
import torch

from catan_rl import graphnet as G
from catan_rl import graphnet_export as GX
from catan_rl.engine import ce

if not hasattr(ce, "graph_rollout"):
    pytest.skip("catan_engine was built without graph_rollout", allow_module_level=True)

SMALL = dict(width=32, hidden=24, global_width=48, head=40, depth=2)


def make(seed=0, two_player_mask=False) -> G.GraphNet:
    kw = dict(ce.GRAPH_SIZES, **SMALL)
    if two_player_mask:
        kw["mask_sections"] = tuple(tuple(s) for s in ce.GRAPH_MASK_SECTIONS)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = G.GraphNet(G.GraphConfig(**kw))
    g = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():  # every parameter random, so the heads matter
        for p in net.parameters():
            r = torch.randn(p.shape, generator=g)
            p.copy_(r / p.shape[-1] ** 0.5 if p.dim() >= 2 else 0.1 * r)
    return net.eval()


def write(net, path) -> str:
    path.write_bytes(GX.to_bytes(net, ce.GRAPH_FEATURE_VERSION))
    return str(path)


def positions(n=40, seed=3):
    """(x (n, GRAPH_INPUT_SIZE), engine masks (n, MASK_SIZE), phases) from greedy dcog games."""
    xs, ms, ph = [], [], []
    g = ce.Game(seed, variant="dcog1v1")
    while len(xs) < n:
        if g.done:
            seed += 1
            g = ce.Game(seed, variant="dcog1v1")
            continue
        if len(g.legal_actions()) > 1:
            xs.append(g.graph_observation())
            ms.append(g.mask())
            ph.append(int(g.phase))
        g.step(*g.greedy_action())
    return np.stack(xs), np.stack(ms), np.array(ph)


def test_constants():
    assert ce.GRAPH_INPUT_SIZE == (54 * ce.GRAPH_CORNER_FEATURES + 72 * ce.GRAPH_EDGE_FEATURES
                                   + 19 * ce.GRAPH_TILE_FEATURES + ce.GRAPH_GLOBAL_FEATURES)
    cfg = G.GraphConfig(**ce.GRAPH_SIZES)
    assert cfg.flat_size == ce.GRAPH_INPUT_SIZE
    for part, width in [("corner", ce.GRAPH_CORNER_FEATURES), ("edge", ce.GRAPH_EDGE_FEATURES),
                        ("tile", ce.GRAPH_TILE_FEATURES), ("global", ce.GRAPH_GLOBAL_FEATURES)]:
        at = 0
        for _, off, w in ce.GRAPH_FEATURE_GROUPS[part]:
            assert off == at
            at += w
        assert at == width
    assert sum(s for _, _, s in ce.GRAPH_MASK_SECTIONS) == ce.GRAPH_MASK_SIZE == ce.MASK_SIZE - 2


def test_graph_observation_only_for_two_players():
    x = ce.Game(1, variant="dcog1v1").graph_observation()
    assert x.dtype == np.float32 and x.shape == (ce.GRAPH_INPUT_SIZE,)
    assert np.isfinite(x).all()
    with pytest.raises(ValueError):
        ce.Game(1).graph_observation()


@pytest.mark.parametrize("two_player_mask", [False, True])
def test_graphnet_matches_torch(two_player_mask):
    net = make(1, two_player_mask)
    cpp = ce.GraphNet(GX.to_bytes(net, ce.GRAPH_FEATURE_VERSION))
    assert cpp.input_size == ce.GRAPH_INPUT_SIZE
    assert cpp.mask_size == net.cfg.mask_size
    assert cpp.feature_version == ce.GRAPH_FEATURE_VERSION
    x, engine_masks, _ = positions()
    with torch.no_grad():
        logits, value = net.logits_and_value(torch.from_numpy(x))
    for backend in ["portable"] + (["blas"] if ce.GraphNet.blas_available() else []):
        cpp.set_backend(backend)
        lc, vc = cpp.forward(x)
        tol = 1e-4 * (1 + np.abs(logits.numpy()))
        assert (np.abs(lc - logits.numpy()) <= tol).all(), backend
        # torch's logits_and_value gives P(win) = sigmoid(value_logit)
        assert np.allclose(1 / (1 + np.exp(-vc)), value.numpy(), atol=1e-5)
        mask = cpp.mask_from_engine(engine_masks)
        lm, _ = cpp.forward(x, mask)
        legal = mask.astype(bool)
        assert np.allclose(lm[legal], lc[legal], atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError):
        cpp.forward(x[:, 1:])
    with pytest.raises(ValueError):
        ce.GraphNet(b"nope")


def test_rollout_matches_the_trainer(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from catan_rl.mlx_net import convert, policy as P, rollout as R
    from catan_rl.mlx_net.cpp_source import CppSource
    from catan_rl.mlx_net.train import PolicyTables

    learner, snap = make(2), make(3, two_player_mask=True)
    wl, ws = write(learner, tmp_path / "l.bin"), write(snap, tmp_path / "s.bin")
    opponents = [{"kind": "mirror", "games": 3},
                 {"kind": "snapshot", "id": 7, "path": ws, "games": 4}]
    src = CppSource(threads=3, batch=4, backend="portable")
    raw = src(wl, opponents, 7, seed=11)
    r = R.adapt(raw, 0.0)
    G_, N = 7, r.n
    assert N > 300 and r.n_games == G_
    assert raw["x"].dtype == np.float32 and raw["x"].shape == (N, ce.GRAPH_INPUT_SIZE)
    assert raw["mask"].shape == (N, ce.MASK_SIZE)
    assert list(raw["opponent"]) == [0, 0, 0, 1, 1, 1, 1]
    # mirror games record both seats; snapshot games only the learner's (seat 0, 1, 0, 1)
    for g in range(G_):
        seats = set(raw["seat"][raw["game"] == g].tolist())
        assert seats == ({0, 1} if g < 3 else {(g - 3) % 2})
        for s in seats:
            steps = raw["step"][(raw["game"] == g) & (raw["seat"] == s)]
            assert (steps == np.arange(len(steps))).all()
    assert (raw["mask"].sum(1) >= 2).all()  # forced decisions are not recorded
    assert ((raw["winner"] >= 0) | raw["capped"]).all()

    # the trainer's maths on the recorded rows give the recorded logp and value
    m = convert.torch_to_mlx(learner, use_kernels=False)
    tables = PolicyTables.from_engine(learner.cfg)
    idx = np.arange(0, N, max(1, N // 512))
    out = m.outputs(mx.array(raw["x"][idx]), aux=False)
    logp, _ = P.log_prob_entropy(out["logits"], mx.array(raw["mask"][idx]),
                                 mx.array(raw["phase"][idx].astype(np.int32)),
                                 mx.array(raw["type"][idx].astype(np.int32)),
                                 mx.array(raw["arg"][idx].astype(np.int32)), tables)
    assert np.allclose(np.array(logp), raw["logp"][idx], atol=2e-3)
    value = 1 / (1 + np.exp(-np.array(out["value_logit"]).reshape(-1)))
    assert np.allclose(value, raw["value"][idx], atol=1e-3)

    # aux targets and shaping
    for k, classes in [("vp_margin", 31), ("turns_left", 12), ("own_corner", 5), ("own_edge", 3)]:
        assert k in r.extra and r.extra[k].min() >= 0 and r.extra[k].max() < classes
    assert r.extra["own_corner"].shape == (N, 54) and r.extra["own_edge"].shape == (N, 72)
    assert r.has_reward
    off = {n: o for n, o, _ in ce.GRAPH_FEATURE_GROUPS["global"]}["vp"]
    at = ce.GRAPH_INPUT_SIZE - ce.GRAPH_GLOBAL_FEATURES + off
    for g in range(G_):  # the shaping telescopes: final true margin - the first decision's
        for s in (0, 1):
            rows = np.flatnonzero((raw["game"] == g) & (raw["seat"] == s))
            if len(rows):
                vp, x0 = raw["vp"][g], raw["x"][rows[0]]
                first = round(x0[at] * 15) - round(x0[at + 2] * 15)
                assert abs(raw["reward"][rows].sum() * 15 - (vp[s] - vp[1 - s] - first)) < 1e-3

    # deterministic for any thread count; half = float32 rounded
    again = CppSource(threads=1, batch=4, backend="portable", half=True)(wl, opponents, 7, seed=11)
    assert again["x"].dtype == np.float16
    assert np.array_equal(again["x"], raw["x"].astype(np.float16))
    for k in ("type", "arg", "logp", "value", "winner", "game", "seat"):
        assert np.array_equal(again[k], raw[k]), k
    other = src(wl, opponents, 7, seed=12)
    assert not np.array_equal(other["type"][:50], raw["type"][:50])


def test_rollout_blas_deterministic_across_threads(tmp_path):
    if not ce.GraphNet.blas_available():
        pytest.skip("no BLAS")
    from catan_rl.mlx_net.cpp_source import CppSource
    wl = write(make(4), tmp_path / "l.bin")
    opps = [{"kind": "mirror", "games": 6}]
    a = CppSource(threads=1, batch=4, aux=False, shaping=False)(wl, opps, 6, 5)
    b = CppSource(threads=6, batch=4, aux=False, shaping=False)(wl, opps, 6, 5)
    for k in ("type", "arg", "logp", "value"):
        assert np.array_equal(a[k], b[k]), k


def test_bad_arguments(tmp_path):
    from catan_rl.mlx_net.cpp_source import CppSource
    net = ce.GraphNet(GX.to_bytes(make(5), ce.GRAPH_FEATURE_VERSION))
    with pytest.raises(ValueError):
        ce.graph_rollout([net], np.zeros((2, 3), np.int64))
    with pytest.raises(ValueError):
        ce.graph_rollout([net], np.array([[0, 1]]))
    with pytest.raises(ValueError):
        ce.graph_rollout([], np.array([[0, 0]]))
    wrong = G.GraphNet(G.GraphConfig(**G.PROPOSED_SIZES, **SMALL))
    with pytest.raises(ValueError, match="features"):
        ce.graph_rollout([ce.GraphNet(GX.to_bytes(wrong))], np.array([[0, 0]]))
    wl = write(make(5), tmp_path / "l.bin")
    with pytest.raises(ValueError):
        CppSource(threads=1)(wl, [{"kind": "mirror", "games": 2}], 3, 0)
    # bots: -2 greedy, -1 random
    out = ce.graph_rollout([net], np.array([[0, -2], [-1, 0]]), threads=2)
    assert set(out["seat"][out["game"] == 0].tolist()) == {0}
    assert set(out["seat"][out["game"] == 1].tolist()) == {1}


@pytest.mark.parametrize("half", [False, True])
def test_ppo_trainer_runs_on_the_cpp_source(tmp_path, half):
    pytest.importorskip("mlx.core")
    from catan_rl.mlx_net import ppo as PPO
    from catan_rl.mlx_net.cpp_source import CppSource
    gcfg = G.GraphConfig(**ce.GRAPH_SIZES, **SMALL)
    cfg = PPO.PPOConfig(seed=0, updates=2, games_per_update=4, minibatch=256, epochs=1,
                        aux_coef=0.1, pool_every=1, feature_version=ce.GRAPH_FEATURE_VERSION)
    t = PPO.PPOTrainer(cfg, tmp_path, gcfg, CppSource(batch=4, half=half), log=None)
    for _ in range(3):  # the third update plays snapshots from the pool
        stats = t.step()
        assert np.isfinite(stats["loss"]) and stats["n"] > 100


# ---- ce.GraphPlayer (bind/python/module.cpp): the net, raw or with search, on one Game ------

def _graph_player_or_skip():
    if not hasattr(ce, "GraphPlayer"):
        pytest.skip("catan_engine was built without GraphPlayer")


@pytest.mark.parametrize("kw", [{}, {"sample": True}, {"simulations": 16, "determinizations": 2},
                                {"simulations": 8, "opponents": "policy", "c_puct": 0.5},
                                {"simulations": 8, "values": "perseat", "chance": "sampled"},
                                {"simulations": 8, "values": "zerosum", "chance": "exact"},
                                {"simulations": 20, "root": "gumbel"},
                                {"simulations": 9, "root": "gumbel", "gumbel_scale": 1.0, "gumbel_m": 4}])
def test_graph_player_plays_legal_deterministic_games(kw):
    _graph_player_or_skip()
    net = ce.GraphNet(GX.to_bytes(make(2), ce.GRAPH_FEATURE_VERSION))
    runs = []
    for _ in range(2):
        p = ce.GraphPlayer(net, **kw)
        g = ce.Game(4, variant="dcog1v1")
        moves = []
        while not g.done and len(moves) < 300:
            m = p.choose(g, len(moves))
            assert g.is_legal(*m)
            g.step(*m)
            moves.append(m)
        runs.append(moves)
        s = p.stats()
        assert s["decisions"] == len(moves) and s["searched"] > 0
        assert (s["simulations"] > 0) == (kw.get("simulations", 0) >= 2)
    assert runs[0] == runs[1]


def test_graph_player_refusals():
    _graph_player_or_skip()
    net = ce.GraphNet(GX.to_bytes(make(2), ce.GRAPH_FEATURE_VERSION))
    with pytest.raises(ValueError):
        ce.GraphPlayer(net, simulations=8, opponents="nobody")
    with pytest.raises(ValueError):
        ce.GraphPlayer(net, simulations=-1)
    with pytest.raises(ValueError):
        ce.GraphPlayer(net, simulations=8, values="both")
    with pytest.raises(ValueError):
        ce.GraphPlayer(net, simulations=8, chance="stratified")
    with pytest.raises(ValueError):
        ce.GraphPlayer(net, simulations=8, root="ucb")
    with pytest.raises(ValueError):
        ce.GraphPlayer(net, simulations=8, root="gumbel", temperature=1.0)
    with pytest.raises(ValueError):
        ce.GraphPlayer(net).last_search()
    with pytest.raises(ValueError):
        ce.GraphPlayer(net).choose(ce.Game(1), 0)  # a 4-player game
    g = ce.Game(1, variant="dcog1v1", auto_chance=False)
    g.step(*g.legal_actions()[0])
    while g.kind != ce.DecisionKind.CHANCE:
        g.step(*g.legal_actions()[0])
    with pytest.raises(ValueError):
        ce.GraphPlayer(net).choose(g, 0)


def test_graph_player_last_search_with_a_gumbel_root():
    """GraphPlayer.last_search: the root's visits spend the budget, the improved policy is a
    distribution, and without noise the move is its best among the most visited."""
    _graph_player_or_skip()
    net = ce.GraphNet(GX.to_bytes(make(2), ce.GRAPH_FEATURE_VERSION))
    p = ce.GraphPlayer(net, simulations=48, root="gumbel")
    g = ce.Game(4, variant="dcog1v1")
    searched = 0
    while not g.done and searched < 25:
        legal = g.legal_actions()
        m = p.choose(g, g.ply)
        if len(legal) > 1:
            r = p.last_search()
            root = r["root"]
            assert r["action"] == m and [x["action"] for x in root] == [tuple(a) for a in legal]
            assert sum(x["visits"] for x in root) == r["simulations"] == 48
            assert r["evaluations"] <= 49 and 0 <= r["root_value"] <= 1
            assert abs(sum(x["policy"] for x in root) - 1) < 1e-9
            top = max(x["visits"] for x in root)
            best = max((x for x in root if x["visits"] == top), key=lambda x: x["policy"])
            assert best["action"] == m
            searched += 1
        g.step(*m)
    assert searched == 25
