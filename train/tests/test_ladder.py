"""tools/ladder.py: the client for catan.dcog.com, against the stand-in site of tools/ladder_sim.py.

No test may reach a network: every socket call is replaced, and a test that makes one fails even if
the code under test swallows the error. Skipped without the jvstokes/catan clone (CATAN_THEIRS).
CATAN_LADDER_GAMES sets the number of games compared with the truth (default 24)."""

import copy
import importlib.util
import json
import os
import socket
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
THEIRS = Path(os.environ.get("CATAN_THEIRS", "/Users/aarya/Downloads/projects/jvstokes-catan"))
if not (THEIRS / "engine" / "libcatan.so").exists():
    pytest.skip("jvstokes/catan clone not available (CATAN_THEIRS)", allow_module_level=True)
sys.path.insert(0, str(ROOT / "tools"))
import h2h as H  # noqa: E402

ce = H.import_ce()
if not hasattr(ce.Game, "from_position"):
    pytest.skip("catan_engine was built without Game.from_position", allow_module_level=True)
import ladder as L  # noqa: E402
import ladder_sim as S  # noqa: E402

X = L.Engines()
D, TOPO = X.D, X.D.engine_topology()
P = ce.Phase


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    tried = []

    def refuse(*args, **kwargs):
        tried.append(args)
        raise RuntimeError("a test tried to use the network")

    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, refuse)
    for name in ("create_connection", "getaddrinfo", "gethostbyname"):
        monkeypatch.setattr(socket, name, refuse)
    yield tried
    assert not tried, "a test tried to use the network"


# ---- players and a client on a stand-in site ---------------------------------------------------

def random_steps(seed: int, greedy: float = 0.5, hoard: float = 0.0):
    """A chooser for the site's opponent: part greedy, part random; hoard: how often it ends its
    turn at once, which fills hands (discards) and lengthens games (the action limit)."""
    rng, end = np.random.default_rng(seed), (int(ce.ActionType.END_TURN), 0)

    def choose(g, step):
        legal = g.legal_actions()
        if hoard and end in legal and rng.random() < hoard:
            return end
        return g.greedy_action() if rng.random() < greedy else legal[rng.integers(len(legal))]
    return choose


class Mixed:
    """Our seat's fast player."""

    def __init__(self, seed: int, greedy: float = 0.5, hoard: float = 0.0):
        self._choose = random_steps(seed, greedy, hoard)

    def choose(self, g, rng):
        return self._choose(g, 0)


class Setting:
    def __init__(self, tmp_path, seeds, *, at=None, rate=0.0, after="7", player=None, permission=None,
                 stop=lambda: False, seed=0, **site):
        self.clock = S.FakeClock(1000.0)
        self.site = S.FakeSite(ce, X.ours, TOPO, seeds, clock=self.clock, **site)
        self.faults = S.Faults(self.site, self.clock, D.TransportError, at=at, rate=rate,
                               after=after, seed=seed)
        self.dir, self.lines = tmp_path, []
        self.args = dict(player=player or H.OurGreedy(), permission=permission, stop=stop)
        self.start()

    def start(self):
        """A new process: only the folder and the site survive."""
        client = L.make_client(self.faults, clock=self.clock, sleep=self.clock.sleep,
                               log=self.lines.append)
        a = self.args
        self.ladder = L.Ladder(client, X, a["player"], self.dir, stop=a["stop"], label="test",
                               log=self.lines.append, permission=a["permission"])
        return self.ladder

    def result(self, seed):
        return json.loads((self.dir / "games" / f"sim-{seed}" / "result.json").read_text())

    @property
    def text(self):
        return "\n".join(self.lines)


# ---- the truth ----------------------------------------------------------------------------------

def symmetry(site, follower):
    """Our true ids -> the rebuilt game's ids: the client may see the board turned or mirrored."""
    b, o = follower.tracker.bmap, X.ours
    tile = [int(b.tile[site.to_tile[h]]) for h in range(19)]
    node = [int(o.n2v[b.node[site.to_node[v]]]) for v in range(54)]
    edge = [int(o.ee2e[b.edge[site.to_edge[e]]]) for e in range(72)]
    return tile, node, edge


def moved(values, ids):
    out = list(values)
    for i, x in zip(ids, values):
        out[i] = x
    return out


def compare(site, follower, g, count):
    """The rebuilt game against the site's: every public fact, our cards, legal moves, features."""
    t, me, opp = site.g, site.human, 1 - site.human
    tile, node, edge = symmetry(site, follower)
    same = tile == list(range(19))
    want, got = t.state_dict(), g.state_dict()
    exact = follower.tracker.vinco.is_exact
    want["vertex"] = moved(want["vertex"], node)
    want["roads"] = [sorted(edge[e] for e in r) for r in want["roads"]]
    want["robber"] = tile[want["robber"]]
    want["hands"][opp] = want["hands"][opp] if exact else got["hands"][opp]
    if not exact:
        assert sum(got["hands"][opp]) == want["hand_size"][opp]
        assert follower.tracker.vinco.contains(t.hand(opp))
        want["bank"] = [19 - a - b for a, b in zip(*got["hands"][:2])]
    # What we cannot see: the type of the opponent's cards, and so the deck's.
    for d in (want, got):
        assert sum(d["dev_held"][opp]) == d["dev_count"][opp]
        d["dev_held"][opp] = d["dev_deck"] = None
        if d["current_player"] == opp:
            d["dev_bought_this_turn"] = sum(d["dev_bought_this_turn"])
        del d["ply"]
    differ = [k for k in want if want[k] != got[k]]
    assert not differ, {k: (want[k], got[k]) for k in differ}
    assert g.dice_state() == t.dice_state()
    b0, b1 = t.board(), g.board()
    for k, ids in (("hex_type", tile), ("token", tile), ("vertex_port", node)):
        assert moved(b0[k], ids) == b1[k]
    assert (g.decider, g.phase, g.kind) == (t.decider, t.phase, t.kind)

    A = ce.ActionType
    place = {A.BUILD_SETTLEMENT: node, A.BUILD_CITY: node, A.BUILD_ROAD: edge, A.MOVE_ROBBER: tile}
    legal = {(a, place[A(a)][x] if A(a) in place else x) for a, x in t.legal_actions()}
    assert legal == set(g.legal_actions())
    if exact:
        sizes = [(54, ce.GRAPH_CORNER_FEATURES, node), (72, ce.GRAPH_EDGE_FEATURES, edge),
                 (19, ce.GRAPH_TILE_FEATURES, tile)]
        x, y, at = t.graph_observation(me), g.graph_observation(me), 0
        for n, width, ids in sizes:
            a, b = (v[at:at + n * width].reshape(n, width) for v in (x, y))
            np.testing.assert_allclose(b[ids], a, atol=1e-6)
            at += n * width
        np.testing.assert_allclose(y[at:], x[at:], atol=1e-6)
        if same:
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(t.observation(me), g.observation(me))
            np.testing.assert_array_equal(t.rules_observation(me), g.rules_observation(me))
            count["identical"] += 1
    count["positions"] += 1
    count["guessed"] += not exact
    count[f"phase {g.phase.name}"] += 1


@pytest.fixture
def checked(monkeypatch):
    """Every position the client rebuilds is compared with the site's own game."""
    from collections import Counter
    count, sites = Counter(), []
    build = L.Follower.position

    def position(self):
        g = build(self)
        compare(sites[-1], self, g, count)
        return g

    monkeypatch.setattr(L.Follower, "position", position)
    return count, sites


def only_expected(result, *allowed):
    notes = [n for n in result["tracker"]["notes"] if not any(a in n for a in allowed)]
    assert not notes and not set(result["troubles"]) & {"fallbacks", "legal_differs", "rejoined"}, \
        (notes, result["troubles"])


def test_rebuilt_games_match_the_truth(tmp_path, checked):
    """Whole games in both seats, all board turns, several ways the site may answer: no mismatch."""
    count, sites = checked
    n = int(os.environ.get("CATAN_LADDER_GAMES", "24"))
    ends = []
    for seed in range(1, n + 1):
        hoard = 0.97 if seed % 12 == 5 else (0, 0.6)[seed % 4 == 2]
        kw = dict(human=seed % 2, flip=seed // 2 % 2, rot=(seed // 4) % 6 if seed % 4 < 2 else 0,
                  reflect=seed % 8 == 1, omit_own=seed % 5 == 2, think=(None, 1, 3)[seed % 3],
                  opponent=random_steps(seed, (0.4, 0.8, 1.0)[seed % 3], hoard))
        s = Setting(tmp_path, [seed], player=Mixed(seed + 1, (1.0, 0.5, 0.8)[seed % 3], hoard), **kw)
        sites.append(s.site)
        assert s.ladder.run(1) == 0, s.text
        r = s.result(seed)
        only_expected(r, "log")
        assert r["guessed_hands"] == 0 and s.site.g.done
        assert r["won"] == (s.site.g.winner == s.site.human)
        assert r["reason"] == ("action_limit" if s.site.g.capped else "victory")
        assert s.site.applied == r["decisions"]
        ends.append(r["reason"])
    print(dict(count), {e: ends.count(e) for e in set(ends)})
    assert count["positions"] > 60 * n and count["identical"] > 10 * n and not count["guessed"]
    assert {f"phase {p.name}" for p in (P.SETUP, P.ROLL, P.DISCARD, P.MOVE_ROBBER, P.MAIN,
                                       P.ROAD_BUILDING)} <= set(count)
    assert set(ends) == {"victory", "action_limit"}


def test_a_discard_across_the_action_limit_is_sent_whole():
    for seed in range(1, 40):
        site = S.FakeSite(ce, X.ours, TOPO, [seed], human=0, opponent=random_steps(seed, 1.0, 0.7))
        site.request("POST", "/api/games", {"commandId": "x"}, {}, 1)
        mine = random_steps(seed, 1.0, 0.8)
        while not site.g.done and not (site.g.phase == P.DISCARD and site.g.decider == 0):
            site.play(S.whole_move(ce, site.g, mine))
            site.run_opponent()
        if not site.g.done:
            break
    site.g = ce.Game.from_position(site.g.board(), {**site.g.state_dict(), "actions": 2998},
                                   site.g.dice_state())
    f = L.Follower(X, H.OurGreedy())
    f.observe(site.match(list(site.events)))
    f.tracker.nactions = 2998
    action, info = f.decide([])
    assert "fallback" not in info and sum(action["args"]) == site.view()["discard_required"] > 2
    status, match, _ = site.request("POST", f"/api/games/{site.id}/actions", {
        "commandId": "y", "revision": site.revision, "action": action}, {}, 1)
    assert status == 200 and match["result"]["reason"] == "action_limit"


def test_hidden_cards_make_the_hand_a_guess_that_fits(tmp_path, checked):
    """If the site hides what the opponent discards or takes, the hand we use is one of those possible."""
    count, sites = checked
    for seed in range(1, 9):
        s = Setting(tmp_path, [seed], human=seed % 2, private=("discard", "steal", "yop"),
                    opponent=random_steps(seed, 0.3), player=Mixed(seed, 0.6))
        sites.append(s.site)
        assert s.ladder.run(1) == 0, s.text
        only_expected(s.result(seed))
    print(dict(count))
    assert count["guessed"] > 20


# ---- their code agrees with the stand-in ---------------------------------------------------------

def test_their_client_plays_the_stand_in_site():
    """catan/dcog.py's own play_game and adapter, unchanged, find nothing odd in what FakeSite says."""
    for seed in range(50, 56):
        clock = S.FakeClock()
        site = S.FakeSite(ce, X.ours, TOPO, [seed], human=seed % 2, flip=seed // 2 % 2, rot=seed % 6,
                          opponent=random_steps(seed), clock=clock, think=seed % 3 or None)
        client = D.DcogClient(site, clock=clock, sleep=clock.sleep)
        ad = D.Adapter(D.bot_policy(seed=seed), seed=seed)
        final = D.play_game(client, ad, log=lambda m: None)
        assert D.is_terminal(final) and site.g.done
        assert ad.tracker.notes == [] and ad.reports == []
        assert ad.tracker.rev == site.revision


def test_our_client_plays_their_test_server(tmp_path):
    """The server jvstokes/catan tests its client with (their engine), with its odd answers."""
    guards = {k: getattr(socket.socket, k) for k in ("connect", "connect_ex")}, \
        {k: getattr(socket, k) for k in ("create_connection", "getaddrinfo")}
    spec = importlib.util.spec_from_file_location("their_test_dcog", THEIRS / "tests/test_dcog.py")
    T = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(T)      # it replaces the socket functions itself
    finally:
        for where, saved in zip((socket.socket, socket), guards):
            for k, v in saved.items():
                setattr(where, k, v)
    T.D.BOT_NAME, name = L.BOT.split("/")[0], T.D.BOT_NAME      # the User-Agent it asserts
    try:
        for seed in range(100, 112):
            kw = {k: v for k, v in T.observer_config(seed).items()
                  if k not in ("superset", "drop_monopoly", "dice_mode")}
            server, clock = T.FakeServer(seed, **kw), S.FakeClock()
            client = L.make_client(server, clock=clock, sleep=clock.sleep, log=lambda m: None)
            lines = []
            ladder = L.Ladder(client, X, H.OurGreedy(), tmp_path, log=lines.append)
            assert ladder.run(1) == 0, lines
            r = json.loads((tmp_path / f"games/synthetic-{seed}/result.json").read_text())
            only_expected(r, "log")
            assert r["won"] == (server.syn.g.winner == server.syn.human)
    finally:
        T.D.BOT_NAME = name


# ---- nothing hidden reaches the player -----------------------------------------------------------

@pytest.fixture(scope="module")
def net_path(tmp_path_factory):
    torch = pytest.importorskip("torch")
    from catan_rl import graphnet as G
    from catan_rl import graphnet_export as GX
    torch.manual_seed(3)
    net = G.GraphNet(G.GraphConfig(**dict(ce.GRAPH_SIZES, width=16, hidden=16, global_width=24,
                                          head=16, depth=1)))
    path = tmp_path_factory.mktemp("ladder") / "net.bin"
    path.write_bytes(GX.to_bytes(net.eval(), ce.GRAPH_FEATURE_VERSION))
    return str(path)


def test_the_player_decides_as_on_the_true_game(net_path):
    """The search and the move check choose the same on the rebuilt game as on the true one, whose
    opponent holds other development cards: they use nothing the rebuilt game had to make up."""
    player = H.OurGraph(ce, f"{net_path}?sims=24&check=1&setup=24&stop=1&cap=48")
    searched = different = 0
    for seed in (3, 4):
        site = S.FakeSite(ce, X.ours, TOPO, [seed], human=seed % 2, opponent=random_steps(seed, 0.9))
        site.request("POST", "/api/games", {"commandId": "x"}, {}, 1)
        f, rng = L.Follower(X, player), np.random.default_rng(seed)
        f.observe(site.match(list(site.events)))
        while not site.g.done and site.revision < 500:
            g, t = f.position(), site.g
            if len(t.legal_actions()) > 1 and rng.random() < 0.4:
                assert player.choose(g, site.revision) == player.choose(t, site.revision)
                searched += 1
                different += g.dev_cards(1 - site.human) != t.dev_cards(1 - site.human)
            start = site.revision
            site.play(S.whole_move(ce, t, S.greedy))
            site.run_opponent()
            f.observe(site.match(site.events[start:]))
    assert searched > 40 and different > 10


def test_the_requests_do_not_depend_on_hidden_cards(tmp_path, net_path):
    """Two sites that differ only in the opponent's hidden development card get the same moves
    from the client for as long as they answer the same."""
    player = H.OurGraph(ce, f"{net_path}?sims=8&dets=2")
    pairs = 0
    for seed in range(1, 12):
        site = S.FakeSite(ce, X.ours, TOPO, [seed], human=0, opponent=S.greedy)
        site.request("POST", "/api/games", {"commandId": "x"}, {}, 1)
        while not site.g.done and not (site.g.phase == P.MAIN and sum(site.g.dev_cards(1))):
            site.play(S.whole_move(ce, site.g, S.greedy))
            site.run_opponent()
        if site.g.done:
            continue
        d = site.g.state_dict()
        a = next(c for c in range(5) if d["dev_held"][1][c])
        b = next(c for c in (0, 2, 3, 4) if c != a and d["dev_deck"][c])
        other = copy.copy(site)
        swapped = copy.deepcopy(d)
        swapped["dev_held"][1][a] -= 1
        swapped["dev_held"][1][b] += 1
        other.g = ce.Game.from_position(site.g.board(), swapped, site.g.dice_state())
        views = [json.dumps(s.match(list(s.events)), sort_keys=True) for s in (site, other)]
        assert views[0] == views[1]     # and so the client, which sees nothing else, does the same
        assert other.g.dev_cards(1) != site.g.dev_cards(1)
        moves = []
        for v in views:
            f = L.Follower(X, player)
            f.observe(json.loads(v))
            action, info = f.decide([])
            assert "fallback" not in info
            moves.append(action)
        assert moves[0] == moves[1]
        pairs += 1
    assert pairs >= 5


def test_the_view_shows_no_opponent_cards():
    site = S.FakeSite(ce, X.ours, TOPO, [2], human=0)
    site.request("POST", "/api/games", {"commandId": "x"}, {}, 1)
    v = site.view()
    assert set(v["players"][1]) == {"vp", "resources", "dev_cards", "road_length", "knights",
                                    "longest_road", "largest_army"}
    assert not {"deck", "seed", "bank"} & set(v)


# ---- failures ------------------------------------------------------------------------------------

def test_random_faults_change_nothing(tmp_path, checked):
    """Lost requests and answers, 503, 429 and garbage: every move is applied once, no state is lost."""
    count, sites = checked
    met = set()
    for seed in range(1, 7):
        s = Setting(tmp_path, [seed], rate=0.15, seed=seed, human=seed % 2, flip=1,
                    think=(None, 2)[seed % 2], player=Mixed(seed, 0.9),
                    after=("7", "0.5")[seed % 2])
        sites.append(s.site)
        assert s.ladder.run(1) == 0, s.text
        r = s.result(seed)
        only_expected(r, "log")
        assert s.site.applied == r["decisions"] and s.site.g.done
        met |= set(s.faults.met)
    assert met == set(S.Faults.SHORT)


def test_conflicts_refusals_and_outages(tmp_path, checked):
    count, sites = checked
    s = Setting(tmp_path, [5], at={0: "conflict", 6: "refuse", 12: "outage", 20: "lost", 25: "conflict"})
    sites.append(s.site)
    assert s.ladder.run(1) == 0, s.text
    r = s.result(5)
    assert s.faults.met == ["conflict", "refuse", "outage", "lost", "conflict"]
    assert r["troubles"]["conflicts"] == 2 and r["troubles"]["refused"] == 1
    assert r["troubles"]["outages"] >= 1
    only_expected(r, "log")
    d = [json.loads(x) for x in (tmp_path / "games/sim-5/decisions.jsonl").read_text().splitlines()]
    at = [x["action"] for x in d if x["revision"] == d[7]["revision"]]
    assert len(at) == 2 and at[0] != at[1] or len(site_options(d, s)) == 1


def site_options(d, s):
    """The moves offered where the refusal fell (one: it was forced, and is tried again)."""
    for m in L.Record(s.dir, "sim-5").matches():
        if m["view"]["revision"] == d[7]["revision"]:
            return m["view"]["actions"]
    return []


def test_a_site_that_refuses_everything_stops_the_client(tmp_path):
    s = Setting(tmp_path, [6], at={4: "refuse"})
    refuse = s.faults.request

    def always(method, path, body, headers, timeout):
        if path.endswith("/actions") and s.faults.moves == 4:
            s.faults.at[4] = "refuse"
        return refuse(method, path, body, headers, timeout)
    s.faults.request = always
    s.start()
    assert s.ladder.run(3) == 1
    assert s.faults.met.count("refuse") == L.MAX_REFUSED + 1
    assert "THE CLIENT STOPPED" in s.text and "NOT resigned" in s.text and "sim-6" in s.text
    assert not (tmp_path / "games/sim-6/result.json").exists() and s.site.status == "active"
    s.faults.request = refuse       # the site is repaired: the same command goes on with the game
    s.faults.at.clear()
    assert s.start().run(1) == 0 and s.result(6)["decisions"] > s.faults.moves


def test_a_403_stops_the_client_at_once(tmp_path):
    s = Setting(tmp_path, [6], at={3: "forbid"})
    assert s.ladder.run(3) == 1
    assert "403" in s.text and "THE CLIENT STOPPED" in s.text
    assert s.faults.met == ["forbid"] and s.site.calls[-1][1].endswith("/actions")


@pytest.mark.parametrize("window", [None, 4])
@pytest.mark.parametrize("fault", ["crash", "crash-late"])
def test_a_crashed_client_resumes_with_its_history(tmp_path, checked, fault, window):
    """A new process rebuilds the same position from the saved responses, dice history included,
    even if the site only keeps a short log."""
    count, sites = checked
    s = Setting(tmp_path, [7], at={n: fault for n in (0, 3, 30, 31, 60)}, human=1, log_window=window)
    sites.append(s.site)
    crashes = 0
    while True:
        try:
            assert s.start().run(1) == 0, s.text
            break
        except S.Crash:
            crashes += 1
    r = s.result(7)
    assert crashes == 5 and len(s.site.finished) == 1 and s.text.count("already running") == 5
    assert s.text.count("replaying") == 5
    if window is None or fault == "crash":
        only_expected(r, "log")
        assert r["tracker"]["history_complete"]


def test_a_game_resumed_without_records_is_still_played(tmp_path):
    """Another machine, or a deleted folder: a mid-game join, from the site's log or without one."""
    import shutil
    for window in (None, 3):
        s = Setting(tmp_path, [8], at={40: "crash"}, log_window=window, human=1)
        with pytest.raises(S.Crash):
            s.ladder.run(1)
        shutil.rmtree(tmp_path / "games")
        assert s.start().run(1) in (0, 1), s.text
        r = s.result(8)
        assert s.site.g.done and "fallbacks" not in r["troubles"], s.text
        assert r["tracker"]["history_complete"] == (window is None)
        shutil.rmtree(tmp_path / "games")


def test_a_long_sleep_ends_in_an_expired_game(tmp_path):
    s = Setting(tmp_path, [9], at={10: "sleep"})
    assert s.ladder.run(1) == 0
    r = s.result(9)
    assert (r["status"], r["won"]) == ("expired", False)
    assert "NOTE: the site ended this game as 'expired'" in s.text


def test_a_game_ended_by_the_other_side(tmp_path):
    s = Setting(tmp_path, [9, 10], at={10: "end"})
    assert s.ladder.run(2) == 0         # and the next game is played
    assert s.result(9)["status"] == "abandoned" and s.result(10)["status"] == "completed"


def test_no_connection_for_hours_gives_up_loudly(tmp_path):
    s = Setting(tmp_path, [9], at={10: "outage"})
    ask = s.faults.request

    def dead(*args):
        if s.faults.down:
            s.faults.down = 99
        return ask(*args)
    s.faults.request = dead
    s.start()
    before = s.clock()
    assert s.ladder.run(1) == 1
    assert "no connection" in s.text and "THE CLIENT STOPPED" in s.text
    assert 2400 < s.clock() - before < 6 * 3600


def test_a_failing_player_does_not_lose_the_game_silently(tmp_path):
    class Broken(Mixed):
        calls = 0

        def choose(self, g, rng):
            self.calls += 1
            if self.calls == 30:
                raise RuntimeError("our bug")
            return super().choose(g, rng)

    s = Setting(tmp_path, [11, 12], player=Broken(1, 1.0))
    assert s.ladder.run(2) == 1         # the game is finished, the next one not begun
    assert s.result(11)["troubles"]["fallbacks"] == 1 and s.site.seeds == [12]
    assert "our bug" in s.text and "not starting another game" in s.text


def test_a_move_the_site_does_not_offer_is_not_sent(tmp_path):
    """The site offers less than our rules allow: we take the best offered move, and say so."""
    class Narrow(S.FakeSite):
        def options(self):
            out = super().options()
            if len(out) > 1 and self.revision > 20:
                out = dict(sorted(out.items())[: max(1, len(out) // 2)])
            return out

    s = Setting(tmp_path, [13])
    s.site.__class__ = Narrow
    assert s.ladder.run(1) == 1
    r = s.result(13)
    assert r["troubles"]["legal_differs"] > 5
    assert not {"refused", "fallbacks"} & set(r["troubles"]) and s.site.g.done


def test_other_rules_are_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "RULES", {**S.RULES, "victory_points": 12})
    s = Setting(tmp_path, [13, 14])
    assert s.ladder.run(2) == 1
    assert "other rules" in s.text and s.site.seeds == [14]


# ---- politeness ----------------------------------------------------------------------------------

def test_requests_are_spaced_labelled_and_never_resign(tmp_path):
    s = Setting(tmp_path, [14])
    assert s.ladder.run(1) == 0
    times = [c[4] for c in s.site.calls]
    assert min(np.diff(times)) >= 1.0
    agents = {c[3]["User-Agent"] for c in s.site.calls}
    assert agents == {"catan-engine-bot/1.0 (automated client; bot)"}
    assert {c[1].split("/")[-1] for c in s.site.calls} <= {"session", "games", "sim-14", "actions"}
    with pytest.raises(PermissionError):
        s.ladder.client.resign("sim-14", 1)
    assert L.user_agent("a@example.org").endswith("; contact: a@example.org)")
    fast = L.make_client(s.site, min_interval=0.0, clock=s.clock, sleep=s.clock.sleep)
    assert fast.min_interval == 1.0


def test_retry_after_holds_back_every_later_request():
    clock, sent = S.FakeClock(), []

    class Site:
        def request(self, method, path, body, headers, timeout):
            sent.append(clock())
            if len(sent) == 1:
                return 429, {"error": "slow down"}, {"retry-after": "3600"}
            return 200, {"user": None, "activeMatchId": None}, {}

    client = L.make_client(Site(), clock=clock, sleep=clock.sleep, log=lambda m: None)
    with pytest.raises(D.TransportError):
        client.session()
    client.session()
    assert len(sent) == 2 and sent[1] - sent[0] >= 3600
    from email.utils import format_datetime
    from datetime import datetime, timedelta, timezone
    date = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=90), usegmt=True)
    assert 85 < L.Polite.retry_after({"Retry-After": date}) <= 90
    assert L.Polite.retry_after({"Retry-After": "soon"}) is None


def test_stopping(tmp_path):
    flag = tmp_path / "STOP"
    stop = L.Stop(flag)
    s = Setting(tmp_path, [15, 16, 17], stop=stop)
    play = s.site.play

    def ask_in_mid_game(steps):
        play(steps)
        if s.site.revision == 50:
            flag.touch()
    s.site.play = ask_in_mid_game
    assert s.ladder.run(3) == 0
    assert len(s.site.finished) == 1 and s.result(15)["status"] == "completed"

    import signal
    old = [signal.getsignal(x) for x in (signal.SIGINT, signal.SIGTERM)]
    try:
        stop = L.Stop()
        stop.install(lambda m: None)
        assert not stop()
        os.kill(os.getpid(), signal.SIGINT)
        assert stop()
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGINT)
            for _ in range(1000):
                pass
    finally:
        for x, h in zip((signal.SIGINT, signal.SIGTERM), old):
            signal.signal(x, h)


def test_an_interrupt_leaves_the_game_to_be_resumed(tmp_path):
    s = Setting(tmp_path, [18], at={9: "drop"})
    ask = s.faults.request

    def second_ctrl_c(*args):
        if s.faults.met:
            s.faults.request, s.faults.met = ask, []
            raise KeyboardInterrupt
        return ask(*args)
    s.faults.request = second_ctrl_c
    s.start()
    assert s.ladder.run(1) == 1 and "NOT resigned" in s.text
    assert s.start().run(1) == 0 and s.result(18)["status"] == "completed"


# ---- permission ----------------------------------------------------------------------------------

YES = dict(site="catan.dcog.com", approved_by="A. Person, Distributed", approved_on="2026-12-24",
           how="reply to an email", max_games=3, max_games_per_day=2, min_seconds_between_requests=1.5)


def test_nothing_goes_online_without_the_flag_and_the_file(tmp_path, monkeypatch, capsys):
    built = []
    monkeypatch.setattr(D, "UrllibTransport", lambda *a, **k: built.append((a, k)))
    monkeypatch.setattr(L, "Engines", lambda: pytest.fail("loaded the engines first"))
    path = tmp_path / "permission.json"
    play = ["play", "--permission", str(path), "--dir", str(tmp_path / "runs")]
    assert L.main(play) == 2 and L.main([*play, "--live"]) == 2
    bad = [{}, {**YES, "site": "elsewhere.org"}, {**YES, "approved_by": ""}, {**YES, "how": "<where>"},
           {**YES, "approved_on": "2999-01-01"}, {**YES, "approved_on": "soon"}, {**YES, "max_games": 0},
           {**YES, "max_games": True}, {**YES, "min_seconds_between_requests": 0.2},
           {**YES, "max_games_per_day": "2"}, {**YES, "only_on_sundays": True},
           {k: v for k, v in YES.items() if k != "max_games"}]
    for d in bad:
        path.write_text(json.dumps(d))
        assert L.main([*play, "--live"]) == 2, d
    path.write_text("not json")
    assert L.main([*play, "--live"]) == 2
    path.write_text(json.dumps(YES))
    assert L.main(play) == 2            # a valid file, but no --live
    for live in (False, None, 1, "yes"):
        with pytest.raises(L.Refused):
            L.live_transport(live, path, tmp_path / "c")
    assert built == [] and not (tmp_path / "runs").exists()
    assert "Refusing to go online" in capsys.readouterr().err


def test_live_play_with_both_is_wired_to_the_limits(tmp_path, monkeypatch):
    """--live and the file: the real transport's place is taken by the stand-in site."""
    clock = S.FakeClock()
    site = S.FakeSite(ce, X.ours, TOPO, range(20, 30), clock=clock)
    monkeypatch.setattr(D, "UrllibTransport", lambda url, permission, cookie_file: site
                        if (url, permission) == (L.SITE, True) else pytest.fail(url))
    make = L.make_client
    monkeypatch.setattr(L, "make_client", lambda t, **k: make(
        t, **{**k, "clock": clock, "sleep": clock.sleep}))
    monkeypatch.setattr(L.Stop, "install", lambda self, log: None)
    path = tmp_path / "permission.json"
    path.write_text(json.dumps(YES))
    play = ["play", "--live", "--permission", str(path), "--dir", str(tmp_path), "--games", "9",
            "--player", "ours:greedy"]
    assert L.main(play) == 0
    assert len(site.finished) == 2                          # the day's cap
    assert min(np.diff([c[4] for c in site.calls])) >= 1.5  # the permission's spacing
    assert (tmp_path / "live/cookies.txt").stat().st_mode & 0o777 == 0o600
    path.write_text(json.dumps({**YES, "max_games_per_day": 9}))
    assert L.main(play) == 0 and len(site.finished) == 3    # the total cap
    assert "3 games" in L.summarize(tmp_path / "live")


def test_the_real_transport_is_caught_by_the_guard(tmp_path, no_network):
    """The guard works: their transport, let loose, meets the replaced sockets, not the network."""
    t = D.UrllibTransport("http://127.0.0.1:9", permission=True)
    with pytest.raises((RuntimeError, D.TransportError)):
        t.request("GET", "/api/session", None, {}, 1)
    assert no_network
    no_network.clear()


# ---- records -------------------------------------------------------------------------------------

def test_records_and_summary(tmp_path, net_path):
    s = Setting(tmp_path, [19, 20], player=H.OurGraph(ce, f"{net_path}?sims=8&dets=2&check=1&threads=2"))
    s.site.g = None
    assert s.ladder.run(1) == 0, s.text
    rec = L.Record(tmp_path, "sim-19")
    d = rec.decisions()
    thought = [x for x in d if "value" in x]
    assert len(thought) > 20 and all(0 <= x["value"] <= 1 and x["root"][0]["visits"] for x in thought)
    assert any("check" in x for x in thought)
    saved = rec.matches()
    assert saved[-1]["result"]["won"] == s.result(19)["won"]
    seen = {e["revision"] for m in saved for e in m["events"]}
    assert seen == set(range(1, s.site.revision + 1))       # every move of the game
    # Their replay reads our records.
    ad = D.Adapter()
    assert len(D.replay_matches(saved, ad)) == len(d) and ad.tracker.rev == s.site.revision
    with open(rec.dir / "matches.jsonl.gz", "ab") as f:     # a crash in mid-write
        f.write(b"\x1f\x8b\x08\x00cut")
    assert len(rec.matches()) == len(saved)

    base = s.result(19)
    for i, won in enumerate([True, True, False, None]):
        r = L.Record(tmp_path / "sum", f"g{i}")
        r.finish({**base, "won": won, "seat": i % 2, "reason": None if won is None else "victory",
                  "status": "expired" if won is None else "completed"})
    L.Record(tmp_path / "sum", "open")
    text = L.summarize(tmp_path / "sum")
    lo, hi = H.wilson(2, 3)
    assert f"3 games, 2 won: 66.7%, Wilson 95% [{100 * lo:.1f}, {100 * hi:.1f}]" in text
    assert "1 more ended without a result; counted as lost: 50.0%" in text and "1 started" in text
    assert "no games" in L.summarize(tmp_path / "none")
