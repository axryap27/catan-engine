"""Teacher distillation: tools/distill_label.py (the labeller and the 249 -> two-part mapping) and
catan_rl/mlx_net/distill.py (the trainer).

The labeller tests are skipped unless the jvstokes/catan clone is available (CATAN_THEIRS)."""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
THEIRS = Path(os.environ.get("CATAN_THEIRS", "/Users/aarya/Downloads/projects/jvstokes-catan"))
HAVE_THEIRS = (THEIRS / "engine" / "libcatan.so").exists() and (THEIRS / "weights").is_dir()
mx = pytest.importorskip("mlx.core")
needs_theirs = pytest.mark.skipif(not HAVE_THEIRS, reason="jvstokes/catan clone not available")


def load_tool():
    sys.path.insert(0, str(ROOT / "tools"))
    spec = importlib.util.spec_from_file_location("distill_label", ROOT / "tools" / "distill_label.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["distill_label"] = mod
    spec.loader.exec_module(mod)
    return mod


if HAVE_THEIRS:
    DL = load_tool()
    from dcog_bridge import YOP_PAIRS
    ce = DL.h2h.import_ce()
else:
    DL = None
    from catan_rl.engine import ce

from catan_rl import graphnet as G  # noqa: E402
from catan_rl.mlx_net import distill as D, model as M  # noqa: E402


def small_cfg(**kw):
    base = dict(games=8, seed=11, chunk_rows=600, shard_rows=400, temperature=1.0, setup_eps=0.2,
                eps=0.05)
    base.update(kw)
    return DL.LabelConfig(**base)


# ---- mapping ---------------------------------------------------------------------------------

def kind_of(a: int) -> str:
    B = DL
    if a < 54:
        return "settle"
    if a < 108:
        return "city"
    if a < 180:
        return "road"
    if a < B.A_BUYDEV:
        return "robber"
    if a == B.A_BUYDEV:
        return "buydev"
    if a < 220:
        return "trade"
    if a == 220:
        return "knight"
    if a == 221:
        return "roadbuilding"
    if a < 237:
        x, y = YOP_PAIRS[a - 222]
        return "yop_same" if x == y else "yop_diff"
    if a < 242:
        return "monopoly"
    if a == 242:
        return "roll"
    if a == 243:
        return "end"
    return "discard"


def two_part_decode(layout, phase, legal, target):
    """P(t, a) of each legal step from a target row (the inverse of Layout.target)."""
    out = []
    for t, a in legal:
        c = layout.arg_col(phase, t, a)
        out.append(target[t] * (1.0 if c is None else target[c]))
    return np.array(out)


def composite(node, layout, phase_of_node, probs_of_node):
    """their action -> sum over our sequences of the product of the node step probabilities."""
    out = {}

    def walk(n, acc):
        pr = probs_of_node(n)
        for i, ch in enumerate(n.child):
            if ch is None:
                out[n.their[i]] = out.get(n.their[i], 0.0) + acc * pr[i]
            else:
                walk(ch, acc * pr[i])

    walk(node, 1.0)
    return out


@needs_theirs
def test_mapping_every_action_kind(monkeypatch):
    """Every decision of 40 games: the move tree's leaves are exactly their legal actions, the
    product of the node distributions along our step sequences gives back their probability of
    every action (YOP pairs summed over both orders), the stored two-part target rows decode to
    the node distributions, and discards are the restricted renormalised distribution. All of
    their action kinds occur."""
    layout = DL.Layout(ce)
    seen = set()
    checked = {"trees": 0, "discards": 0}
    real = DL.build_tree

    def checking(ce_, ours, g, p, sub, legal):
        root = real(ce_, ours, g, p, sub, legal)
        phase0 = int(g.phase)

        def node_probs(n):
            return n.probs()

        got = composite(root, layout, None, node_probs)
        for a in np.flatnonzero(legal):
            seen.add(kind_of(int(a)))
            assert abs(got[int(a)] - p[a]) < 1e-9, (a, got[int(a)], p[a])
        assert abs(sum(got.values()) - 1) < 1e-9

        def check_rows(n, phase):
            if len(n.legal) >= 2:
                t = layout.target(phase, n.legal, n.probs())
                np.testing.assert_allclose(two_part_decode(layout, phase, n.legal, t), n.probs(),
                                           atol=2e-6)
            for ch in n.child:
                if ch is not None:
                    check_rows(ch, int(ch.state.phase))

        check_rows(root, phase0)
        checked["trees"] += 1
        return root

    monkeypatch.setattr(DL, "build_tree", checking)
    cfg = small_cfg(games=16, chunk_rows=6000, eps=0.15, setup_eps=0.3, store_teacher=True)
    lab = DL.Labeller(cfg)
    rows = []

    def sink(arrays, game):
        if arrays is not None:
            rows.append(arrays)

    lab.label(cfg.chunk_rows, sink)
    r = {k: np.concatenate([a[k] for a in rows]) for k in rows[0]}
    disc = np.flatnonzero(r["kind"] == 2)
    assert len(disc) > 0
    for i in disc:
        legal = [(9, a) for a in range(5) if r["mask"][i][ce.MASK_SECTIONS["resource"][0] + a]]
        tp = r["teacher"][i][DL.A_DISCARD:DL.A_DISCARD + 5]
        want = np.array([tp[a] for _, a in legal], np.float64)
        want = want / want.sum() if want.sum() > 0 else np.full(len(legal), 1 / len(legal))
        got = two_part_decode(layout, int(r["phase"][i]), legal, r["target"][i])
        np.testing.assert_allclose(got, want, atol=1e-5)
        assert abs(float(r["dropped"][i]) - (1 - tp[[a for _, a in legal]].sum())) < 2e-3
    every = {"settle", "city", "road", "robber", "buydev", "trade", "knight", "roadbuilding",
             "yop_diff", "yop_same", "monopoly", "roll", "end", "discard"}
    assert every <= seen | {"discard"}, f"never legal: {every - seen}"
    assert checked["trees"] > 1000
    # targets are distributions: type columns sum to 1, every used section sums to 1
    assert np.allclose(r["target"][:, :13].sum(1), 1, atol=1e-5)
    # rows only where we had a choice
    assert (r["mask"].astype(np.int64)[:, :13].sum(1) >= 1).all()


@needs_theirs
def test_teacher_sees_only_the_deciders_information():
    """Two of their games that differ only in what the decider cannot see (the opponent's hidden
    dev cards / the deck, redealt by determinize from the decider's view) give bit-identical
    teacher inputs."""
    cfg = small_cfg()
    lab = DL.Labeller(cfg)
    E = lab.E
    found = 0
    raw_same = []
    differs = 0
    for board in range(1, 40):
        s = DL.Slot()
        lab._start(s)
        steps = 0
        while lab._advance(s) and steps < 400:
            steps += 1
            tg = s.tg
            seat = tg.decision
            if found < 30 and steps % 7 == 0 and steps > 60:
                other = tg.clone()   # the truth redealt where `seat` cannot see
                other.determinize(seat, 12345 + steps)
                a = lab.teacher.view(tg, seat, 99).obs(seat)
                b = lab.teacher.view(other, seat, 99).obs(seat)
                np.testing.assert_array_equal(a, b)
                raw_same.append(bool((tg.obs(seat) == other.obs(seat)).all()))
                differs += any(not np.array_equal(v, other.state()[k]) for k, v in tg.state().items())
                found += 1
            p, v, masks = lab.teacher([tg], [seat], [steps])
            node = DL.build_tree(ce, lab.ours, s.g, p[0], lab.sub_phases, masks[0]) \
                if not s.discard else None
            # play the teacher's top move
            if node is None:
                t, a = s.g.legal_actions()[0]
                lab._step_ours(s, t, a)
                lab._complete(s, DL.A_DISCARD + a)
                continue
            n = node
            while True:
                i = int(np.argmax(n.mass))
                t, a = n.legal[i]
                lab._step_ours(s, t, a)
                if n.child[i] is None:
                    lab._complete(s, n.their[i])
                    break
                n = n.child[i]
        if found >= 30:
            break
    assert found >= 30 and differs >= 10, differs   # the redeal really changed hidden cards
    print("raw obs unchanged by the redeal in", sum(raw_same), "of", len(raw_same))


@needs_theirs
def test_labeller_is_deterministic_and_replayable(tmp_path):
    cfg = small_cfg(dagger=0.0)
    a = DL.label_chunk(cfg, tmp_path / "a", 0, log=lambda *_: None)
    b = DL.label_chunk(cfg, tmp_path / "b", 0, log=lambda *_: None)
    assert a["rows"] == b["rows"] > 0
    names = sorted(p.name for p in (tmp_path / "a").iterdir() if p.is_dir())
    assert names == sorted(p.name for p in (tmp_path / "b").iterdir() if p.is_dir())
    for n in names:
        for k in DL.ROW_KEYS:
            np.testing.assert_array_equal(np.load(tmp_path / "a" / n / f"{k}.npy"),
                                          np.load(tmp_path / "b" / n / f"{k}.npy"), err_msg=k)
    # replay: every row's position re-encodes to its stored input
    d = tmp_path / "a" / names[0]
    x, rp, game = np.load(d / "x.npy"), np.load(d / "replay.npy"), np.load(d / "game.npy")
    gz = np.load(d / "games.npz")
    by_game = {int(gid): i for i, gid in enumerate(gz["game"])}
    for i in range(0, len(x), max(1, len(x) // 60)):
        j = by_game[int(game[i])]
        lo, hi = gz["log_offset"][j], gz["log_offset"][j + 1]
        g = DL.replay(ce, int(gz["board"][j]), gz["log"][lo:hi], rp[i])
        np.testing.assert_array_equal(g.graph_observation().astype(np.float16), x[i])
    # outcomes: 1 / 0 for both seats of a decided game
    out, seat = np.load(d / "outcome.npy"), np.load(d / "seat.npy")
    for gid in np.unique(game):
        sel = game == gid
        w = gz["winner"][by_game[int(gid)]]
        if w >= 0:
            assert ((out[sel] == 1) == (seat[sel] == w)).all()


@needs_theirs
def test_dagger_and_search_choosers(tmp_path):
    """A student export picks the moves of DAgger games (chooser 1); their search labels setup
    decisions when asked; subrows=all rows replay."""
    import torch
    from catan_rl import graphnet_export as GX
    torch.manual_seed(0)
    net = G.GraphNet(G.GraphConfig(**ce.GRAPH_SIZES, width=16, hidden=16, global_width=16, head=16,
                                   depth=2, aux_heads=False))
    path = tmp_path / "s.bin"
    path.write_bytes(GX.to_bytes(net.eval(), ce.GRAPH_FEATURE_VERSION))
    cfg = small_cfg(dagger=1.0, student=str(path), games=4, chunk_rows=300, search_sims=16,
                    subrows="all")
    st = DL.label_chunk(cfg, tmp_path / "d", 0, log=lambda *_: None)
    assert st["searched"] > 0
    d = sorted(p for p in (tmp_path / "d").iterdir() if p.is_dir())[0]
    ch = np.load(d / "chooser.npy")
    assert (ch == 1).any() and not (ch == 0).any()
    x, rp, game = np.load(d / "x.npy"), np.load(d / "replay.npy"), np.load(d / "game.npy")
    gz = np.load(d / "games.npz")
    by_game = {int(gid): i for i, gid in enumerate(gz["game"])}
    for i in np.flatnonzero(rp[:, 1] >= 0)[:40]:
        j = by_game[int(game[i])]
        lo, hi = gz["log_offset"][j], gz["log_offset"][j + 1]
        g = DL.replay(ce, int(gz["board"][j]), gz["log"][lo:hi], rp[i])
        np.testing.assert_array_equal(g.graph_observation().astype(np.float16), x[i])


# ---- trainer ---------------------------------------------------------------------------------

def fake_shards(root: Path, n_shards=3, rows=300, seed=0, width=None):
    """Synthetic shards in the labeller's format (random inputs, random two-part targets over a
    few legal entries)."""
    rng = np.random.default_rng(seed)
    width = width or ce.GRAPH_INPUT_SIZE
    sec = {k: list(v) for k, v in ce.MASK_SECTIONS.items()}
    for s in range(n_shards):
        d = root / f"c0000_s{s:04d}"
        d.mkdir(parents=True)
        mask = np.zeros((rows, ce.MASK_SIZE), np.uint8)
        target = np.zeros((rows, ce.MASK_SIZE), np.float32)
        es, ek = sec["edge"]
        for i in range(rows):
            mask[i, [0, 1, 10]] = 1
            legal = rng.choice(ek, 5, replace=False)
            mask[i, es + legal] = 1
            tp = rng.dirichlet(np.ones(3))
            target[i, [0, 1, 10]] = tp
            target[i, es + legal] = rng.dirichlet(np.ones(5))
        game = np.repeat(np.arange(s * 100, s * 100 + rows // 10), 10)
        arrays = {"x": rng.random((rows, width)).astype(np.float16), "mask": mask, "target": target,
                  "tvalue": rng.random(rows).astype(np.float32),
                  "outcome": rng.integers(-1, 2, rows).astype(np.int8),
                  "phase": np.full(rows, 5, np.uint8), "game": game}
        for k, v in arrays.items():
            np.save(d / f"{k}.npy", v)
        (d / "meta.json").write_text(__import__("json").dumps(
            {"feature_version": ce.GRAPH_FEATURE_VERSION, "encode_input": width, "chunk": 0,
             "mask_size": ce.MASK_SIZE, "mask_sections": sec}))


def tiny_graph():
    return G.GraphConfig(**ce.GRAPH_SIZES, width=16, hidden=16, global_width=16, head=16, depth=2,
                         aux_heads=False)


def test_resume_matches_an_uninterrupted_run(tmp_path):
    fake_shards(tmp_path / "data")
    cfg = D.DistillConfig(minibatch=64, epochs=2, warmup=2, eval_every=5, log_every=5,
                          checkpoint_every=0, holdout=5, val_rows=50, shards_in_memory=2)
    log = lambda *_: None  # noqa: E731
    a = D.DistillTrainer(cfg, tmp_path / "a", tmp_path / "data", graph_cfg=tiny_graph(), log=log)
    a.run()
    b = D.DistillTrainer(cfg, tmp_path / "b", tmp_path / "data", graph_cfg=tiny_graph(), log=log)
    b.run(max_steps=7)
    b2 = D.DistillTrainer(cfg, tmp_path / "b", tmp_path / "data", log=log)
    assert b2.step_count == 7
    b2.run()
    assert a.step_count == b2.step_count == a.total_steps
    for (k, va), (_, vb) in zip(sorted(M.state_dict(a.net).items()), sorted(M.state_dict(b2.net).items())):
        np.testing.assert_allclose(np.array(va), np.array(vb), atol=1e-5, err_msg=k)
    lines = (tmp_path / "b" / "metrics.jsonl").read_text().splitlines()
    assert any("val_kl" in ln for ln in lines)
    assert (tmp_path / "b" / "export" / "latest.bin").exists()
    ce.GraphNet((tmp_path / "b" / "export" / "latest.bin").read_bytes())


def test_split_is_by_game_and_disjoint(tmp_path):
    fake_shards(tmp_path / "data")
    sh = D.Shards(tmp_path / "data", holdout=4)
    for d, v in zip(sh.dirs, sh.val_masks):
        game = np.load(d / "game.npy")
        for gid in np.unique(game):
            assert len(set(v[game == gid].tolist())) == 1
    frac = np.mean(np.concatenate(sh.val_masks))
    assert 0.1 < frac < 0.45


def test_widen_inputs_keeps_the_function():
    cfg = tiny_graph()
    net = M.GraphNet(cfg, seed=3)
    rng = np.random.default_rng(0)
    x = rng.random((4, cfg.flat_size)).astype(np.float32)
    wider = D.widen_inputs(net, {"global_features": cfg.global_features + 9})
    split = net.split_flat(mx.array(x))
    xg = np.concatenate([np.array(split.glob), rng.random((4, 9)).astype(np.float32)], 1)
    from catan_rl.graphnet import GraphInputs
    xw = GraphInputs(split.corners, split.edges, split.tiles, mx.array(xg))
    a, b = net.outputs(mx.array(x), aux=False), wider.outputs(xw, aux=False)
    np.testing.assert_allclose(np.array(a["logits"]), np.array(b["logits"]), atol=1e-5)
    np.testing.assert_allclose(np.array(a["value_logit"]), np.array(b["value_logit"]), atol=1e-5)
    # an explicit map: new column 0 takes old 1, the rest new
    m = [1] + [-1] * (cfg.global_features + 1)
    w = D.widen_inputs(net, {"global_features": cfg.global_features + 2}, {"global_features": m})
    wg = np.array(w.emb_g[0].weight)
    np.testing.assert_array_equal(wg[:, 0], np.array(net.emb_g[0].weight)[:, 1])
    assert not wg[:, 1:].any()


def test_column_map_for_a_narrower_player_section():
    eng = {k: tuple(v) for k, v in ce.MASK_SECTIONS.items()}
    net_secs = list(ce.GRAPH_MASK_SECTIONS)
    cols = D.column_map(eng, net_secs)
    ps, pk = eng["player"]
    assert cols[ps] >= 0 and (cols[ps + 1:ps + pk] == -1).all()
    assert (cols[:13] == np.arange(13)).all()


@needs_theirs
def test_overfit_recovers_the_teachers_composite_probabilities(tmp_path):
    """Train a student on ~1k labelled positions until it matches the targets; then its
    probability of each of their actions, multiplied along our step sequences (bank trade give x
    receive, YOP both orders, monopoly), is the teacher's within ~1e-3."""
    cfg = small_cfg(games=4, chunk_rows=250, shard_rows=100000, subrows="all", store_teacher=True,
                    setup_eps=0.3, eps=0.1)
    DL.label_chunk(cfg, tmp_path / "data", 0, log=lambda *_: None)
    n = len(np.load(next((tmp_path / "data").glob("c*_s*")) / "phase.npy"))
    assert 800 <= n <= 3000
    # full-batch Adam, cosine to 1% over 2500 steps (~3 min on an M-series GPU)
    dcfg = D.DistillConfig(minibatch=n, epochs=2500, lr=2e-3, lr_min_frac=0.01, warmup=50,
                           holdout=0, val_rows=0, eval_every=10 ** 9, log_every=10 ** 9,
                           checkpoint_every=0, value_coef=0.0, max_grad_norm=0)
    graph = G.GraphConfig(**ce.GRAPH_SIZES, width=64, hidden=64, depth=3, head=256, aux_heads=False)
    t = D.DistillTrainer(dcfg, tmp_path / "run", tmp_path / "data", graph_cfg=graph, log=lambda *_: None)
    t.run()
    d = t.data.dirs[0]
    r = {k: np.load(d / f"{k}.npy") for k in ("x", "mask", "phase", "target", "teacher", "replay",
                                                "game", "kind")}
    logits = np.concatenate([np.array(t.net.outputs(mx.array(r["x"][i:i + 512].astype(np.float32)),
                                                    aux=False)["logits"]) for i in range(0, len(r["x"]), 512)])
    layout = DL.Layout(ce)
    gz = np.load(d / "games.npz")
    by_game = {int(gid): i for i, gid in enumerate(gz["game"])}
    key = {(int(r["game"][i]), *map(int, r["replay"][i])): i for i in range(len(r["x"]))}
    errs = []
    lab = DL.Labeller(cfg)
    for i in np.flatnonzero(r["kind"] == 0):
        gid = int(r["game"][i])
        j = by_game[gid]
        lo, hi = gz["log_offset"][j], gz["log_offset"][j + 1]
        g = DL.replay(ce, int(gz["board"][j]), gz["log"][lo:hi], r["replay"][i])
        tp = r["teacher"][i].astype(np.float64)
        root = DL.build_tree(ce, lab.ours, g, tp, lab.sub_phases, None)
        base = (gid, *map(int, r["replay"][i][:1]))

        def _row(n, _i, _base):
            if not n.steps:
                return _i
            ex = [x for st in n.steps for x in st] + [-1] * (4 - 2 * len(n.steps))
            return key[(_base[0], _base[1], *ex)]

        def probs_of(n, _i=i, _base=base):
            row = _row(n, _i, _base)
            return layout.step_probs(int(r["phase"][row]), n.legal, logits[row], r["mask"][row]) \
                if len(n.legal) >= 2 else np.ones(1)

        got = composite(root, layout, None, probs_of)
        for a, q in got.items():
            errs.append(abs(q - tp[a]))
        # the mapping alone: the stored targets multiplied out give the teacher's exactly
        exact = composite(root, layout, None, lambda n, _i=i, _base=base: (
            two_part_decode(layout, int(r["phase"][_row(n, _i, _base)]), n.legal,
                            r["target"][_row(n, _i, _base)]) if len(n.legal) >= 2 else np.ones(1)))
        for a, q in exact.items():
            assert abs(q - tp[a]) < 1e-5, (a, q, tp[a])
    errs = np.array(errs)
    assert len(errs) > 1000
    # what is left is the fit (Adam plateaus around 1e-3 on a few root rows)
    assert errs.mean() < 2e-4 and np.quantile(errs, 0.99) < 1e-3 and errs.max() < 3e-3, \
        (errs.mean(), np.quantile(errs, 0.99), errs.max())

