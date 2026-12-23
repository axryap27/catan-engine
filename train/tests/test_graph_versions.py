"""Graph feature version 1 -> 2: the layout constants and projection of catan_rl/graph_versions.py,
the network converter (mlx_net/distill.py convert_v1, convert_bin), what refuses version 1 nets,
and tools/reencode_shards.py.

The shard re-encoder also runs on a real version 1 shard if there is one: CATAN_DISTILL_V1, default
data/distill/d1 of this checkout."""

import dataclasses
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from catan_rl import graph_versions as V, graphnet as G, graphnet_export as GX
from catan_rl.engine import ce

ROOT = Path(__file__).resolve().parents[2]
SMALL = dict(width=16, hidden=16, global_width=16, head=16, depth=2, aux_heads=False)


def load_tool():
    spec = importlib.util.spec_from_file_location("reencode_shards", ROOT / "tools" / "reencode_shards.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def advance(g, rng, log=None):
    """One event: a random or greedy step, or a chance outcome; appends it to a replay log."""
    if g.kind == ce.DecisionKind.CHANCE:
        w = np.array(g.chance_weights(), float)
        pick = int(rng.choice(len(w), p=w / w.sum()))
        g.apply_chance(pick)
        event = (1, pick, 0)
    else:
        legal = g.legal_actions()
        t, a = legal[rng.integers(len(legal))] if rng.random() < 0.3 else g.greedy_action()
        g.step(t, a)
        event = (0, t, a)
    if log is not None:
        log.append(event)


def play(seed):
    """The (game copy) decisions of one game."""
    g = ce.Game(seed, variant="dcog1v1", auto_chance=False)
    rng = np.random.default_rng(seed)
    while not g.done:
        if g.kind == ce.DecisionKind.PLAYER:
            yield g
        advance(g, rng)


@pytest.fixture(scope="module")
def points():
    """(x version 2 (n, 3414), engine masks, deciders, setup flags, games) of three games."""
    gs = [g.copy() for seed in (1, 2, 3) for g in play(seed)]
    return (np.stack([g.graph_observation() for g in gs]), np.stack([g.mask() for g in gs]),
            np.array([g.decider for g in gs]), np.array([g.phase == ce.Phase.SETUP for g in gs]), gs)


def v1_net(seed=0, **kw):
    import torch
    torch.manual_seed(seed)
    net = G.GraphNet(G.GraphConfig(**{**V.V1_SIZES, **SMALL, **kw})).eval()
    with torch.no_grad():
        for p in net.parameters():   # every input column matters
            p.add_(0.05 * torch.randn(p.shape))
    return net


def test_constants_are_the_engines():
    assert ce.GRAPH_FEATURE_VERSION == 2
    assert V.V2_SIZES == ce.GRAPH_SIZES and V.V2_WIDTH == ce.GRAPH_INPUT_SIZE
    at = {n: (o, w) for n, o, w in ce.GRAPH_FEATURE_GROUPS["global"]}
    assert at["my_turn"][0] == V.MY_TURN and at["i_roll_next"][0] == V.I_ROLL_NEXT
    assert at["setup_step"] == (V.SETUP_STEP, 8) and at["exchange_give"] == (V.EXCHANGE_GIVE, 5)
    assert at["vp_gain_me"] == (V.ADDED, 1) and at["vp_gain_op"] == (V.ADDED + 1, 1)
    assert at["played_me"] == (V.ADDED + 2, 3) and at["played_op"] == (V.ADDED + 5, 3)
    assert int(ce.Phase.SETUP) == V.PHASE_SETUP


def test_column_map():
    m = V.v1_global_columns()
    assert len(m) == V.V2_SIZES["global_features"]
    old_exchange = V.SETUP_STEP + 4
    assert m[V.SETUP_STEP:V.SETUP_STEP + 8].tolist() == list(range(V.SETUP_STEP, V.SETUP_STEP + 8))
    assert m[V.EXCHANGE_GIVE:V.EXCHANGE_GIVE + 5].tolist() == list(range(old_exchange, old_exchange + 5))
    assert (m[V.ADDED:] == -1).all()
    # Every old column is used; only exchange_give[0..3] twice.
    used = np.bincount(m[m >= 0], minlength=242)
    assert (np.flatnonzero(used != 1) == np.arange(old_exchange, old_exchange + 4)).all()


def test_projection_on_real_positions(points):
    x, _, seat, setup, gs = points
    v1 = V.v2_to_v1(x)
    assert v1.shape == (len(x), 3402)
    glob = v1[:, V.ENTITY:]
    old_exchange = V.SETUP_STEP + 4
    step = np.array([g.state_dict()["setup_step"] for g in gs])
    # Version 1's quirks: steps 4..7 in exchange_give, the placer "rolls next".
    assert (glob[setup, V.SETUP_STEP + step[setup]] == 1).all()
    assert (glob[setup][:, V.SETUP_STEP:V.SETUP_STEP + 9].sum(1) == 1).all()
    assert (glob[setup, V.I_ROLL_NEXT] == 1).all()
    assert (x[setup, V.ENTITY + V.I_ROLL_NEXT] == (seat[setup] == 0)).all()
    ex = np.array([g.phase == ce.Phase.EXCHANGE_RECV for g in gs])
    assert ex.any() and (glob[ex][:, old_exchange:old_exchange + 5].sum(1) == 1).all()
    np.testing.assert_array_equal(v1[~setup][:, V.ENTITY + V.I_ROLL_NEXT], x[~setup][:, V.ENTITY + V.I_ROLL_NEXT])


def test_converted_net_computes_what_it_did(points):
    x, _, seat, setup, _ = points
    old_bytes = GX.to_bytes(v1_net(), 1)
    old, new = ce.GraphNet(old_bytes), ce.GraphNet(V.convert_bin(old_bytes))
    assert new.feature_version == 2 and new.input_size == ce.GRAPH_INPUT_SIZE
    lo, vo = old.forward(V.v2_to_v1(x))
    ln, vn = new.forward(x)
    assert (setup & (seat == 1)).any() and (setup & (seat == 0)).any()   # i_roll_next changed for seat 1
    np.testing.assert_allclose(ln, lo, atol=2e-5)
    np.testing.assert_allclose(vn, vo, atol=2e-5)


def test_the_mlx_converter_agrees_with_convert_bin():
    pytest.importorskip("mlx.core")
    from catan_rl.mlx_net import convert, distill as D
    net = v1_net(seed=4)
    wide = D.convert_v1(convert.torch_to_mlx(net))
    assert GX.to_bytes(convert.mlx_to_torch(wide), 2) == V.convert_bin(GX.to_bytes(net, 1))
    with pytest.raises(ValueError, match="not a version 1 net"):
        D.convert_v1(wide)


def test_version_1_nets_are_refused_or_played_with_their_features(points):
    x, masks, _, _, gs = points
    data = GX.to_bytes(v1_net(seed=2), 1)
    net = ce.GraphNet(data)
    with pytest.raises(ValueError, match="features version 1"):
        ce.GraphPlayer(net)
    with pytest.raises(ValueError, match="features version 1"):
        ce.graph_rollout([net], np.array([[0, 0]]))
    with pytest.raises(ValueError, match="242"):    # version unset: the sizes tell
        ce.GraphPlayer(ce.GraphNet(GX.to_bytes(v1_net(seed=2), 0)))
    with pytest.raises(ValueError):
        net.forward(x)
    with pytest.raises(ValueError, match="not a version 1 net"):
        V.convert_bin(V.convert_bin(data))
    # legacy_features: the moves of the net on its own features.
    player = ce.GraphPlayer(net, legacy_features=True)
    logits, _ = net.forward(V.v2_to_v1(x))
    many = np.flatnonzero(masks[:, :ce.NUM_ACTION_TYPES].sum(1) >= 2)[::5]
    assert len(many) > 50
    types = np.where(masks[:, :ce.NUM_ACTION_TYPES] > 0, logits[:, :ce.NUM_ACTION_TYPES], -np.inf).argmax(1)
    for i in many:
        assert player.choose(gs[i])[0] == types[i]
    search = ce.GraphPlayer(net, simulations=8, determinizations=2, legacy_features=True)
    assert search.choose(gs[many[0]], 1) in gs[many[0]].legal_actions()


# ---- re-encoding shards ----------------------------------------------------------------------

def write_v1_shard(d: Path, seeds=(5, 6)):
    """A version 1 shard in distill_label's format; the last row of each decision that opens a
    bank trade is followed by an off-path sub-step row. Returns the expected version 2 x."""
    rows = {k: [] for k in ("x", "mask", "phase", "seat", "game", "replay")}
    logs, counts, boards = [], [], []

    def add(g, gid, replay):
        for k, v in (("x", g.graph_observation()), ("mask", g.mask()), ("phase", int(g.phase)),
                     ("seat", g.decider), ("game", gid), ("replay", replay)):
            rows[k].append(v)

    for gid, seed in enumerate(seeds):
        g, rng, log = ce.Game(seed, variant="dcog1v1", auto_chance=False), np.random.default_rng(seed), []
        before = len(rows["x"])
        while not g.done:
            if g.kind == ce.DecisionKind.PLAYER and len(g.legal_actions()) > 1:
                add(g, gid, (len(log), -1, -1, -1, -1))
                trades = [s for s in g.legal_actions() if s[0] == int(ce.ActionType.BANK_EXCHANGE)]
                if trades:
                    sub = g.copy()
                    sub.step(*trades[0])
                    add(sub, gid, (len(log), *trades[0], -1, -1))
            advance(g, rng, log)
        logs.append(np.array(log, np.int32))
        counts.append(len(rows["x"]) - before)
        boards.append(seed)
    d.mkdir(parents=True)
    x = np.stack(rows["x"]).astype(np.float16)
    np.save(d / "x.npy", V.v2_to_v1(x))
    np.save(d / "mask.npy", np.stack(rows["mask"]).astype(np.uint8))
    for k, t in (("phase", np.uint8), ("seat", np.uint8), ("game", np.int64), ("replay", np.int32)):
        np.save(d / f"{k}.npy", np.array(rows[k], t))
    np.savez(d / "games.npz", board=np.array(boards, np.uint64), game=np.arange(len(seeds)),
             rows=np.array(counts, np.int64), log=np.concatenate(logs),
             log_offset=np.cumsum([0] + [len(x) for x in logs]))
    (d / "meta.json").write_text(json.dumps({"feature_version": 1, "encode_input": 3402, "chunk": 7,
                                             "rows": len(x)}))
    return x


def contents(d: Path):
    return {p.relative_to(d): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def test_reencode(tmp_path):
    T = load_tool()
    want = write_v1_shard(tmp_path / "real" / "c0000_s0000")
    write_v1_shard(tmp_path / "real" / "c0000_s0001", seeds=(8,))
    (tmp_path / "src").mkdir()          # shards are often collected as symlinks
    for d in (tmp_path / "real").iterdir():
        (tmp_path / "src" / d.name).symlink_to(d)
    before = contents(tmp_path / "real")
    quiet = dict(log=lambda *_: None)
    assert T.run(tmp_path / "src", tmp_path / "out", shards=1, **quiet) == len(want)
    assert (np.load(tmp_path / "out" / "c0000_s0000" / "replay.npy")[:, 1] >= 0).any()
    assert T.run(tmp_path / "src", tmp_path / "out", **quiet) > 0           # the other shard only
    assert T.run(tmp_path / "src", tmp_path / "out", **quiet) == 0
    out = tmp_path / "out" / "c0000_s0000"
    x = np.load(out / "x.npy")
    assert x.dtype == np.float16
    np.testing.assert_array_equal(x, want)
    meta = json.loads((out / "meta.json").read_text())
    assert (meta["feature_version"], meta["encode_input"], meta["chunk"]) == (2, 3414, 7)
    for k in ("mask", "replay", "game"):
        assert (out / f"{k}.npy").read_bytes() == before[Path("c0000_s0000") / f"{k}.npy"]
        assert not (out / f"{k}.npy").is_symlink()
    assert contents(tmp_path / "real") == before
    # Version 2 shards re-encode to themselves.
    T.run(tmp_path / "out", tmp_path / "again", shards=1, **quiet)
    np.testing.assert_array_equal(np.load(tmp_path / "again" / "c0000_s0000" / "x.npy"), want)


@pytest.mark.parametrize("what", ["x", "mask"])
def test_reencode_refuses_rows_that_do_not_match(tmp_path, what):
    T = load_tool()
    d = tmp_path / "src" / "c0000_s0000"
    write_v1_shard(d, seeds=(5,))
    a = np.load(d / f"{what}.npy")
    a[17, 30] = 3 - a[17, 30]
    np.save(d / f"{what}.npy", a)
    with pytest.raises(RuntimeError, match="row 17"):
        T.run(tmp_path / "src", tmp_path / "out", log=lambda *_: None)
    assert not (tmp_path / "out" / "c0000_s0000").exists()


def test_reencode_a_real_shard(tmp_path):
    src = Path(os.environ.get("CATAN_DISTILL_V1", ROOT / "data" / "distill" / "d1"))
    T = load_tool()
    dirs = T.shard_dirs(src) if src.is_dir() else []
    if not dirs:
        pytest.skip("no version 1 shards (CATAN_DISTILL_V1)")
    n = T.run(src, tmp_path / "out", shards=1, log=lambda *_: None)   # checks every row
    meta = json.loads((tmp_path / "out" / dirs[0].name / "meta.json").read_text())
    assert n == meta["rows"] and meta["feature_version"] == 2
    x = np.load(tmp_path / "out" / dirs[0].name / "x.npy", mmap_mode="r")
    assert np.asarray(x[:, V.ENTITY + V.ADDED:]).any(0).all()          # every new column is used


def test_distill_converts_a_version_1_init(tmp_path, points):
    pytest.importorskip("mlx.core")
    import mlx.core as mx
    from catan_rl.mlx_net import convert, distill as D, model as M
    T = load_tool()
    write_v1_shard(tmp_path / "v1" / "c0000_s0000")
    for d in (tmp_path / "v1").iterdir():
        n = len(np.load(d / "phase.npy"))
        np.save(d / "target.npy", np.zeros((n, ce.MASK_SIZE), np.float32))
        np.save(d / "tvalue.npy", np.full(n, 0.5, np.float32))
        np.save(d / "outcome.npy", np.ones(n, np.int8))
        meta = json.loads((d / "meta.json").read_text())
        meta["mask_sections"] = {k: list(v) for k, v in ce.MASK_SECTIONS.items()}
        (d / "meta.json").write_text(json.dumps(meta))
    T.run(tmp_path / "v1", tmp_path / "v2", log=lambda *_: None)
    old = convert.torch_to_mlx(v1_net(seed=5))
    M.save(old, tmp_path / "old.safetensors")
    t = D.DistillTrainer(D.DistillConfig(minibatch=64, holdout=0), tmp_path / "run", tmp_path / "v2",
                         init=tmp_path / "old.safetensors", log=lambda *_: None)
    assert dataclasses.asdict(t.net.cfg) == dataclasses.asdict(D.convert_v1(old).cfg)
    np.testing.assert_array_equal(np.array(t.net.emb_g[0].weight), np.array(D.convert_v1(old).emb_g[0].weight))
    assert t.feature_version() == 2
    x = points[0]
    a = old.outputs(mx.array(V.v2_to_v1(x)), aux=False)
    b = t.net.outputs(mx.array(x), aux=False)
    np.testing.assert_allclose(np.array(a["logits"]), np.array(b["logits"]), atol=3e-5)
