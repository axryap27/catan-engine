"""tools/h2h.py: head-to-head matches against the jvstokes/catan players.

Skipped unless their clone is available (CATAN_THEIRS, default
/Users/aarya/Downloads/projects/jvstokes-catan, with engine/libcatan.so and weights/) and the
catan_engine module has GraphPlayer (build/h2h-python or a rebuilt build/python)."""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
THEIRS = Path(os.environ.get("CATAN_THEIRS", "/Users/aarya/Downloads/projects/jvstokes-catan"))
if not (THEIRS / "engine" / "libcatan.so").exists() or not (THEIRS / "weights").is_dir():
    pytest.skip("jvstokes/catan clone not available (CATAN_THEIRS)", allow_module_level=True)
pytest.importorskip("mlx.core")


def load_tool():
    spec = importlib.util.spec_from_file_location("h2h", ROOT / "tools" / "h2h.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["h2h"] = mod
    spec.loader.exec_module(mod)
    return mod


H = load_tool()
ce = H.import_ce()  # before catan_rl.engine, so both see the module with GraphPlayer
if not hasattr(ce, "GraphPlayer"):
    pytest.skip("catan_engine was built without GraphPlayer", allow_module_level=True)
torch = pytest.importorskip("torch")
from catan_rl import graphnet as G  # noqa: E402
from catan_rl import graphnet_export as GX  # noqa: E402



def same_games(one, two):
    """Equal records up to timing; the luck reference may round differently in another batch."""
    key = lambda r: (r["board"], r["side"])  # noqa: E731
    one, two = (sorted(map(strip, x), key=key) for x in (one, two))
    assert len(one) == len(two)
    for a, b in zip(one, two):
        assert a.keys() == b.keys()
        for k in a:
            if k in ("luck_a", "pred_var", "trace"):
                np.testing.assert_allclose(np.array(a[k], float), np.array(b[k], float), atol=1e-4)
            else:
                assert a[k] == b[k], k


TIMING = ("seconds", "think_a", "think_b", "match", "a", "b")


@pytest.fixture(scope="module")
def net_path(tmp_path_factory):
    kw = dict(ce.GRAPH_SIZES, width=32, hidden=24, global_width=48, head=40, depth=2)
    torch.manual_seed(3)
    net = G.GraphNet(G.GraphConfig(**kw))
    g = torch.Generator().manual_seed(103)
    with torch.no_grad():
        for p in net.parameters():
            r = torch.randn(p.shape, generator=g)
            p.copy_(r / p.shape[-1] ** 0.5 if p.dim() >= 2 else 0.1 * r)
    path = tmp_path_factory.mktemp("h2h") / "net.bin"
    path.write_bytes(GX.to_bytes(net.eval(), ce.GRAPH_FEATURE_VERSION))
    return str(path)


def strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in TIMING}


def test_their_action_inverts_composites():
    ctx = H.Context("ours:greedy", "ours:greedy", None)
    seen = set()
    for seed in range(1, 6):
        g = ce.Game(seed, variant="dcog1v1")
        rng = np.random.default_rng(seed)
        while not g.done and g.ply < 3000:
            comp = ctx.ours.composites(g)
            for a, steps in comp.items():
                assert ctx.ours.their_action(steps) == a
                seen.add(steps[0][0])
            keys = sorted(comp)
            steps = comp[keys[rng.integers(len(keys))]] if rng.random() < 0.3 else None
            if steps is None:  # greedy: one whole move, sub-steps included
                steps = [g.greedy_action()]
                c = g.copy()
                c.step(*steps[0])
                while c.kind == ce.DecisionKind.PLAYER and c.phase in (
                        ce.Phase.YOP_PICK, ce.Phase.MONOPOLY_PICK, ce.Phase.EXCHANGE_RECV):
                    steps.append(c.greedy_action())
                    c.step(*steps[-1])
            for t, arg in steps:
                g.step(t, arg)
            while g.kind == ce.DecisionKind.PLAYER and g.phase == ce.Phase.STEAL:
                g.step(*g.legal_actions()[0])
    assert len(seen) >= 8  # settle, city, road, roll, end, buy, trade, robber, ... were covered


@pytest.mark.parametrize("a,b", [("ours:NET", "theirs:checkpoint:weights/catan.safetensors"),
                                 ("theirs:greedy", "ours:NET?sims=8&dets=2"),
                                 ("theirs:greedy",
                                  "ours:NET?sims=8&dets=2&leaf=perseat&chance=sampled&c=0.3")])
def test_engines_stay_in_lockstep(net_path, a, b):
    """Full state comparison after every move (dcog_diff's views), both seat orders."""
    ctx = H.Context(a.replace("NET", net_path), b.replace("NET", net_path), H.LUCK_DEFAULT)
    for side in (0, 1):
        r = H.play_game(ctx, 7, side, check=True)
        assert r["winner_seat"] in (0, 1) or r["capped"]
        assert r["draws"][0] > 20  # dice were forced in both
        turn, kind, mean, drawn, var = np.array(r["trace"]).T
        assert (np.diff(turn) >= 0).all() and set(kind) <= {0, 1, 2}
        assert abs((drawn - mean).sum() - r["luck_a"]) < 1e-4 * len(turn)
        assert abs(var.sum() / 4 - r["pred_var"]) < 1e-6 * len(turn)


def test_our_graph_spec_search_options(net_path):
    """leaf=zerosum|perseat is short for leaf=value&values=...; chance and c pass through."""
    for q in ("leaf=zerosum&chance=exact", "values=perseat&chance=sampled", "c=0.3"):
        H.OurGraph(ce, f"{net_path}?sims=4&{q}")
    for q in ("leaf=both", "values=both", "chance=stratified"):
        with pytest.raises(ValueError):
            H.OurGraph(ce, f"{net_path}?sims=4&{q}")


def test_unknown_options_are_refused(net_path):
    with pytest.raises(ValueError, match="unknown options sim, zz"):
        H.OurGraph(ce, f"{net_path}?sim=8&zz=1&dets=2")


def test_adaptive_and_planner_options(net_path):
    """stop, cap and close (adaptive budgets) and plan, pk, pn, ... (the opening planner) reach
    the search; both are off by default."""
    g = ce.Game(4, variant="dcog1v1")
    plain = H.OurGraph(ce, f"{net_path}?sims=40&dets=2")
    move = plain.choose(g, 3)
    last = plain.player.last_search()
    assert last["simulations"] == 40 and last["plan"] is None

    plan = H.OurGraph(ce, f"{net_path}?sims=40&dets=2&plan=1&pk=3&pn=4&pc=8&pt=1&pz=0&pmin=0")
    first = plan.choose(g, 3)
    last = plan.player.last_search()
    assert last["action"] == move  # the plain search under the review
    p = last["plan"]
    assert p["action"] == first and p["samples"] in (3 * 4, 3 * 4 + 2 * 8)
    assert first == (p["challenger"] if p["overridden"] else move)
    s = plan.player.stats()
    assert s["planned"] == 1 and s["overrides"] == p["overridden"]
    assert s["evaluations"] == last["evaluations"] + p["evaluations"]
    never = H.OurGraph(ce, f"{net_path}?sims=40&dets=2&plan=1&pk=3&pn=4&pc=8&pmin=1")
    assert never.choose(g, 3) == move

    early = H.OurGraph(ce, f"{net_path}?sims=40&dets=2&stop=1")
    wide = H.OurGraph(ce, f"{net_path}?sims=40&dets=2&cap=90&close=0.2")
    spent, longest = [], 0
    while not g.done and g.ply < 400:
        move = plain.choose(g, g.ply)
        if len(g.legal_actions()) > 1:
            assert early.choose(g, g.ply) == move
            spent.append(early.player.last_search()["simulations"])
            wide.choose(g, g.ply)
            longest = max(longest, wide.player.last_search()["simulations"])
        g.step(*move)
    assert max(spent) <= 40 and min(spent) < 40
    assert 40 < longest <= 90

    for q in ("stop=1&root=gumbel", "stop=1&temp=1", "cap=39", "cap=80&close=0", "plan=1&pk=1",
              "plan=1&pc=1", "plan=1&pt=-1"):
        with pytest.raises(ValueError):
            H.OurGraph(ce, f"{net_path}?sims=40&{q}")
    with pytest.raises(ValueError):
        H.OurGraph(ce, f"{net_path}?plan=1")  # the planner reviews a search


def test_setup_simulations(net_path):
    """setup=N searches the setup placements with N simulations and nothing else; both players'
    work is counted."""
    p = H.OurGraph(ce, f"{net_path}?sims=8&dets=2&cap=12&setup=24")
    g = ce.Game(4, variant="dcog1v1")
    setup = 0
    while not g.done and g.turn < 3:
        if len(g.legal_actions()) > 1:
            phase = g.phase
            move = p.choose(g, g.ply)
            if phase == ce.Phase.SETUP:
                setup += 1
                assert p.setup.last_search()["simulations"] == 24
            else:
                assert 8 <= p.player.last_search()["simulations"] <= 12
        else:
            move = g.legal_actions()[0]
        g.step(*move)
    assert setup == 8 and p.setup.stats()["searched"] == 8 and p.player.stats()["searched"] > 0
    total = H._search_stats(p)
    assert total["searched"] == 8 + p.player.stats()["searched"]
    assert H._search_stats(H.OurGraph(ce, f"{net_path}?sims=8"))["searched"] == 0


def test_deterministic_and_worker_independent(net_path, tmp_path):
    a = f"ours:{net_path}?sims=8&dets=2"
    b = "theirs:search:weights/catan.safetensors?sims=8"
    ctx = H.Context(a, b, H.LUCK_DEFAULT)
    first = [strip(H.play_game(ctx, 11, s)) for s in (0, 1)]
    ctx2 = H.Context(a, b, H.LUCK_DEFAULT)
    again = [strip(H.play_game(ctx2, 11, s)) for s in (1, 0)][::-1]  # other order, fresh players
    assert first == again
    one = H.run_match(a, b, [11, 12], str(tmp_path / "w1.jsonl"), workers=1, log=lambda s: None)
    two = H.run_match(a, b, [11, 12], str(tmp_path / "w2.jsonl"), workers=2, log=lambda s: None)
    same_games(one, two)
    same_games([r for r in one if r["board"] == 11], first)
    # Resume: nothing left to play.
    assert H.run_match(a, b, [11, 12], str(tmp_path / "w1.jsonl"), log=lambda s: None) == []


def test_the_evaluation_server_plays_the_same_games(net_path, tmp_path):
    a = f"ours:{net_path}?sims=8&dets=2"
    b = "theirs:search:weights/catan.safetensors?sims=32"
    log = []
    runs = [H.run_match(a, b, [21, 22], str(tmp_path / f"s{s}.jsonl"), workers=4, server=s,
                        log=log.append) for s in (False, True)]
    assert all("error" not in r for r in runs[0] + runs[1])
    same_games(*runs)
    assert sum("evaluation server" in x for x in log) == 1 and "unused" not in log[-1]


def test_evaluation_server_batches():
    from collections import deque
    from types import SimpleNamespace as NS

    import eval_server as V
    x, y = NS(ckpt="x"), NS(ckpt="y")
    q = deque([(x, 100), (y, 5), (x, 40), (x, 28), (x, 1)])
    assert V.take_batch(q) == [(x, 100), (x, 28)]      # whole requests, one net, at most 128
    assert list(q) == [(y, 5), (x, 40), (x, 1)]        # the rest in order of arrival
    assert V.take_batch(q) == [(y, 5)]
    assert V.take_batch(q) == [(x, 40), (x, 1)] and not q


def test_evaluation_server_outputs_and_errors():
    import eval_server as V
    from catan import engine as E
    from catan import search as S
    path = str(THEIRS / "weights" / "catan.safetensors")
    dim = E.OBS_DIMS[2].obs_dim
    x = np.random.default_rng(0).integers(0, 2, (300, dim)).astype(np.float32)
    local = S.load_evaluator(path)
    with V.EvalServer(THEIRS) as srv:
        ev = V.RemoteEvaluator(srv.address, path, dim, E.NUM_ACTIONS)
        logits, values = ev(x, None, 300)              # more than a pass: in parts
        for lo in range(0, 300, 64):
            part = np.zeros((64, dim), np.float32)
            n = min(64, 300 - lo)
            part[:n] = x[lo:lo + n]
            lg, v = local(part, None, n)
            np.testing.assert_array_equal(logits[lo:lo + n], lg)
            np.testing.assert_array_equal(values[lo:lo + n], v)
        bad = V.RemoteEvaluator(srv.address, "/no/such/net.safetensors", dim, E.NUM_ACTIONS)
        with pytest.raises(RuntimeError, match="evaluation server"):
            bad(x, None, 3)
        assert ev(x, None, 3)[0].shape == (3, E.NUM_ACTIONS)      # and it goes on serving
        srv.proc.kill()
        srv.proc.join()
        with pytest.raises((EOFError, OSError)):       # a dead server is an error, not a hang
            ev(x, None, 3)


def test_evaluation_server_runs_our_net(net_path):
    import eval_server as V
    net = ce.GraphNet(Path(net_path).read_bytes())
    g = ce.Game(8, variant="dcog1v1")
    x = []
    while len(x) < 150:
        x.append(g.graph_observation())
        g.step(*g.greedy_action())
    x = np.array(x, np.float32)
    with V.EvalServer(THEIRS) as srv:
        ev = V.RemoteEvaluator(srv.address, str(net_path), ce.GRAPH_INPUT_SIZE, net.mask_size)
        logits, win = ev(x, None, 150)
        np.testing.assert_array_equal(ev(x[128:], None, 22)[1], win[128:])     # the same in any pass
    want, value = net.forward(x)
    np.testing.assert_allclose(logits, want, atol=2e-2)
    np.testing.assert_allclose(win, 1 / (1 + np.exp(-np.asarray(value))), atol=2e-3)


def test_which_matches_use_the_evaluation_server():
    luck = H.LUCK_DEFAULT
    assert H.servable("ours:x.bin", "theirs:search:w?sims=9", luck)
    assert not H.servable("ours:x.bin", "theirs:opening:w?sims=9", luck)
    assert not H.servable("ours:x.bin", "ours:greedy", None)
    assert H.servable("ours:x.bin?sims=9&check=1", "ours:greedy", None)


def test_pairs_share_the_dice():
    """Balanced dice from the shared stream: both games of a pair roll the same totals, roll
    for roll (the n-th roll is turn n's, and its distribution depends only on the history)."""
    ctx = H.Context("ours:greedy", "theirs:greedy", None)
    for board in (21, 22):
        r0, r1 = (H.play_game(ctx, board, side)["rolls"] for side in (0, 1))
        n = min(len(r0), len(r1))
        assert n > 20 and r0[:n] == r1[:n]


def test_their_view_hides_our_dev_cards():
    """Their player at seat 0 gets the same view whichever hidden dev cards seat 1 holds."""
    ctx = H.Context("ours:greedy", "ours:greedy", None)
    E = ctx.E
    tg = E.Game(seed=5, config=ctx.config)
    for _ in range(4000):  # greedy play; seat 1 buys whenever it can
        if tg.over:
            break
        st = tg.state()
        hidden = int(np.sum(st["p1_dev"]))
        if tg.decision == 0 and tg.phase == 3 and hidden > 0:
            held = int(np.flatnonzero(st["p1_dev"])[0])
            deck = st["deck"][: st["deck_n"]]
            others = [i for i, c in enumerate(deck) if c != held and c != 1]
            if others and held != 1:
                break
        legal = tg.legal()
        a = E.A_BUYDEV if tg.decision == 1 and legal[E.A_BUYDEV] else tg.bot_action(E.BOT_GREEDY)
        tg.apply(int(a))
        tg.auto_forced()
    else:
        pytest.fail("no position with a hidden card of seat 1")
    assert not tg.over
    st = tg.state()
    j = others[0]
    swapped = dict(st)
    swapped["p1_dev"] = st["p1_dev"].copy()
    swapped["deck"] = st["deck"].copy()
    new = int(st["deck"][j])
    swapped["p1_dev"][held] -= 1
    swapped["p1_dev"][new] += 1
    swapped["deck"][j] = held
    tg2 = tg.clone()
    tg2.set_state(swapped)
    assert not np.array_equal(tg2.state()["p1_dev"], st["p1_dev"])
    for seed in (1, 2, 3):
        v1 = H.their_view(ctx, tg, 0, seed, [("buy", 0)]).state()
        v2 = H.their_view(ctx, tg2, 0, seed, [("buy", 0)]).state()
        for k in v1:
            assert np.array_equal(v1[k], v2[k]), k
        assert np.array_equal(v1["p0_dev"], st["p0_dev"])  # its own cards are untouched


def test_our_players_ignore_the_opponents_dev_card(net_path):
    """Two games that differ only in the dev card seat 1 drew: seat 0's players choose the
    same moves (graph observation equal, search and greedy equal)."""
    g = ce.Game(9, variant="dcog1v1", auto_chance=False)
    BUY, END = int(ce.ActionType.BUY_DEV), int(ce.ActionType.END_TURN)
    pair, pending_buy = None, False
    while not g.done and g.ply < 6000:
        if g.kind == ce.DecisionKind.CHANCE:
            w = g.chance_weights()
            live = [i for i, x in enumerate(w) if x > 0]
            if pending_buy and len(live) >= 2 and g.current_player == 1:
                g2 = g.copy()
                g.apply_chance(live[0])
                g2.apply_chance(live[1])
                pair = (g, g2)
                break
            g.apply_chance(max(range(len(w)), key=lambda i: w[i]))
            continue
        pending_buy = False
        if g.decider == 1 and g.is_legal(BUY):
            g.step(BUY)
            pending_buy = True
            continue
        g.step(*g.greedy_action())
    assert pair is not None
    g1, g2 = pair
    assert g1.dev_cards(1) != g2.dev_cards(1)
    for gg in pair:  # seat 1 ends its turn; seat 0 rolls (same total in both)
        while gg.kind == ce.DecisionKind.PLAYER and gg.decider == 1 and not gg.is_legal(END):
            gg.step(*gg.legal_actions()[0])
        if gg.decider == 1:
            gg.step(END)
    net = ce.GraphNet(Path(net_path).read_bytes())
    search = ce.GraphPlayer(net, simulations=32, determinizations=4)
    gumbel = ce.GraphPlayer(net, simulations=32, determinizations=4, root="gumbel", gumbel_scale=1.0)
    raw = ce.GraphPlayer(net)
    checked = 0
    for _ in range(40):
        if g1.done or g2.done:
            break
        if g1.kind == ce.DecisionKind.CHANCE:
            w1, w2 = g1.chance_weights(), g2.chance_weights()
            assert w1 == w2
            k = max(range(len(w1)), key=lambda i: w1[i])
            g1.apply_chance(k)
            g2.apply_chance(k)
            continue
        if g1.decider != 0:
            break
        assert np.array_equal(g1.graph_observation(0), g2.graph_observation(0))
        m1, m2 = search.choose(g1, 77), search.choose(g2, 77)
        assert m1 == m2
        assert gumbel.choose(g1, 77) == gumbel.choose(g2, 77)
        assert raw.choose(g1, 5) == raw.choose(g2, 5)
        assert g1.greedy_action() == g2.greedy_action()
        g1.step(*m1)
        g2.step(*m2)
        checked += 1
    assert checked >= 2


def test_the_move_check_ignores_the_opponents_dev_card(net_path):
    """As above for the move check, at every choice of seat 0 while seat 1 holds an unplayed card
    that differs between the two games: same move and the same playout statistics to the bit."""
    net = ce.GraphNet(Path(net_path).read_bytes())
    check = ce.GraphPlayer(net, simulations=16, check=True)
    BUY, PLAY = int(ce.ActionType.BUY_DEV), int(ce.ActionType.PLAY_DEV)
    reviews = 0
    for board in range(9, 60):
        g1, g2, bought = ce.Game(board, variant="dcog1v1", auto_chance=False), None, False
        while not g1.done and (g2 is None or not g2.done):
            if g1.kind == ce.DecisionKind.CHANCE:
                w = g1.chance_weights()
                live = [i for i, x in enumerate(w) if x > 0]
                if bought and g2 is None and len(live) >= 2:
                    g2 = g1.copy()
                    g1.apply_chance(live[0])
                    g2.apply_chance(live[-1])
                    continue
                k = max(live, key=lambda i: w[i])
                if g2 is not None:
                    if bought or g2.chance_weights() != w:
                        break
                    g2.apply_chance(k)
                g1.apply_chance(k)
                continue
            legal = g1.legal_actions()
            bought = g1.decider == 1 and g1.is_legal(BUY) and g2 is None
            move = (BUY, 0) if bought else g1.greedy_action()
            if g1.decider == 1 and g2 is not None:      # its hidden card must not show
                move = next(((t, a) for t, a in [move, *legal] if t not in (PLAY, BUY)), None)
                if move is None or not g2.is_legal(*move):
                    break
            if g2 is not None and g1.decider == 0:
                assert g1.dev_cards(1) != g2.dev_cards(1)
                assert legal == g2.legal_actions()
                m1 = check.choose(g1, 77 + g1.ply)
                if len(legal) > 1:
                    r1 = check.last_search()["check"]
                    assert check.choose(g2, 77 + g1.ply) == m1 and check.last_search()["check"] == r1
                    reviews += r1 is not None
                if reviews >= 12:
                    return
                if move[0] == BUY:
                    break
            g1.step(*move)
            if g2 is not None:
                g2.step(*move)
    pytest.fail(f"only {reviews} reviewed decisions")


def test_move_check_option(net_path):
    """check=1 reviews moves after the setup, by the rule written out with graph_playouts, and is
    off by default; the counts reach the game's record."""
    net = ce.GraphNet(Path(net_path).read_bytes())
    p = H.OurGraph(ce, f"{net_path}?sims=8&stop=1&check=1")
    plain = H.OurGraph(ce, f"{net_path}?sims=8&stop=1")
    g = ce.Game(3, variant="dcog1v1")
    inside = (ce.Phase.SETUP, ce.Phase.YOP_PICK, ce.Phase.MONOPOLY_PICK, ce.Phase.EXCHANGE_RECV)
    reviewed = 0
    while not g.done and reviewed < 12:
        move, base = p.choose(g, g.ply), plain.choose(g, g.ply)
        if len(g.legal_actions()) > 1:
            s = p.player.last_search()
            assert s["action"] == base and plain.player.last_search()["check"] is None
            r = s["check"]
            assert (r is not None) == (g.phase not in inside)
            if r:
                rest = sorted((m for m in s["root"] if m["action"] != base),
                              key=lambda m: (-m["visits"], -m["prior"]))[:3]
                moves = [base] + [m["action"] for m in rest]
                kw = dict(seed=g.ply, horizons=[8], to_end=False)
                v = ce.graph_playouts(net, [g] * len(moves), [[m] for m in moves], [0] * len(moves),
                                      samples=32, **kw)["result"].astype(float).mean(1)
                best, want = 1 + int(v[1:].argmax()), base
                if v[best] - v[0] >= 0.005:
                    x = ce.graph_playouts(net, [g] * 2, [[base], [moves[best]]], [0, 0], samples=96,
                                          first_sample=32, **kw)["result"].astype(float)
                    d = x[1] - x[0]
                    assert abs(d.mean() - r["gain"]) < 1e-6
                    if d.mean() > max(0.005, d.std(ddof=1) / 96 ** 0.5):
                        want = moves[best]
                assert move == want == r["action"] and r["overridden"] == (want != base)
                reviewed += 1
        g.step(*move)
    assert reviewed == 12
    with pytest.raises(ValueError, match="move check"):
        H.OurGraph(ce, f"{net_path}?check=1")


def test_move_checks_on_the_evaluation_server(net_path, tmp_path):
    a = f"ours:{net_path}?sims=8&dets=2&check=1"
    log = []
    rows = H.run_match(a, "ours:greedy", [31], str(tmp_path / "c.jsonl"), workers=2, luck=None, log=log.append)
    assert all("error" not in r for r in rows) and "unused" not in log[-1]
    assert all(r["reviewed_a"] > 0 and r["evals_a"] > 100 * r["reviewed_a"] for r in rows)
    assert all(0 < r["review_rows_a"] < r["evals_a"] for r in rows)
    rows = H.run_match(f"{a}&stop=1&cap=16&setup=16", "ours:greedy", [31], str(tmp_path / "d.jsonl"), workers=2,
                       luck=None, log=log.append)      # a second player for the setup, on the same server
    assert len(rows) == 2 and all("error" not in r and r["reviewed_a"] > 0 for r in rows)


def test_a_version_1_net_plays_a_version_2_net(net_path, tmp_path):
    """A net of graph feature version 1 meets its version 2 conversion: both get their own
    features, and they play the same moves outside seat 1's setup, so from equal positions."""
    from catan_rl import graph_versions as V
    torch.manual_seed(4)
    net = G.GraphNet(G.GraphConfig(**V.V1_SIZES, width=16, hidden=16, global_width=16, head=16, depth=2))
    old, new = tmp_path / "v1.bin", tmp_path / "v2.bin"
    old.write_bytes(GX.to_bytes(net.eval(), 1))
    new.write_bytes(V.convert_bin(old.read_bytes()))
    ctx = H.Context(f"ours:{old}", f"ours:{new}", None)
    a, b = ctx.players["A"], ctx.players["B"]
    g = ce.Game(3, variant="dcog1v1")
    same = 0
    while not g.done and g.ply < 1500:
        move = a.choose(g, 0)
        if not (g.phase == ce.Phase.SETUP and g.decider == 1):
            assert b.choose(g, 0) == move
            same += 1
        g.step(*(move if g.ply % 3 else g.greedy_action()))
    assert same > 100
    r = H.play_game(ctx, 1, 0)
    assert r["winner_seat"] in (0, 1, None) and r["decisions_a"] > 0 and r["decisions_b"] > 0
