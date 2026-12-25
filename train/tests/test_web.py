"""tools/web.py: the browser interface, driven through its HTTP interface with a small network.

Needs a catan_engine build with the move check (a current build/python)."""

import http.client
import importlib.util
import json
import random
import sys
import threading
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]


def load_tool():
    sys.path.insert(0, str(ROOT / "tools"))
    spec = importlib.util.spec_from_file_location("web", ROOT / "tools" / "web.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


W = load_tool()
try:
    ce = W.import_engine()
except SystemExit as e:
    pytest.skip(str(e), allow_module_level=True)
from catan_rl import graphnet as G  # noqa: E402
from catan_rl import graphnet_export as GX  # noqa: E402

T, P = ce.ActionType, ce.Phase
SECRET = {"hand", "devs", "fresh", "total_vp"}


class Client:
    def __init__(self, server):
        self.server, self.port = server, server.server_address[1]

    def raw(self, method, path, body=None, headers=None, drop=()):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        h = {"X-Token": self.server.token, "Content-Type": "application/json", **(headers or {})}
        h = {k: v for k, v in h.items() if k not in drop}
        try:
            c.putrequest(method, path, skip_host="Host" in h)
            data = body if isinstance(body, bytes) else None if body is None else json.dumps(body).encode()
            if data is not None and "Content-Length" not in h:
                h["Content-Length"] = str(len(data))
            for k, v in h.items():
                c.putheader(k, v)
            c.endheaders(data)
            r = c.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        finally:
            c.close()

    def get(self, path, want=200):
        status, _, data = self.raw("GET", "/api/" + path)
        assert status == want, data
        return json.loads(data)

    def post(self, path, body, want=200):
        status, _, data = self.raw("POST", "/api/" + path, body)
        assert status == want, data
        return json.loads(data)

    def wait(self, ready, query=""):
        """The first state for which ready(state), by long polls."""
        s, end = self.get("state?x=1" + query), time.monotonic() + 60
        while not ready(s):
            assert time.monotonic() < end, "no such state in time"
            s = self.get(f"state?rev={s['rev']}{query}")
        return s

    def new(self, **kw):
        self.post("new", {"mode": "play", "strength": "quick", "seat": 0, "seed": 5, **kw})
        return self.get("state")

    def act(self, s, *moves, want=200):
        return self.post("act", {"game": s["game"], "ply": s["ply"], "moves": moves}, want)


@pytest.fixture(scope="module")
def net_path(tmp_path_factory):
    torch.manual_seed(3)
    net = G.GraphNet(G.GraphConfig(**dict(ce.GRAPH_SIZES, width=16, hidden=16, global_width=16,
                                          head=16, depth=1)))
    path = tmp_path_factory.mktemp("web") / "net.bin"
    path.write_bytes(GX.to_bytes(net.eval(), ce.GRAPH_FEATURE_VERSION))
    return path


@pytest.fixture
def client(net_path, tmp_path, monkeypatch):
    monkeypatch.setattr(W, "STRENGTHS", {"quick": "sims=4&dets=2", "strong": "sims=8&dets=2&check=1",
                                         "full": "sims=8&setup=16&stop=1&cap=16&check=1"})
    session = W.Session(ce, W.Bots(ce, net_path, 2), W.Library(ce, tmp_path / "games"), pace=0)
    server = W.Server(ce, session, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield Client(server)
    server.shutdown()
    server.server_close()
    session.close()
    assert not session.worker.is_alive()


def mine(s):
    return bool(s["legal"]) or s["at"]["over"] or s["error"]


def assert_nothing_hidden(s, session):
    """A state sent during a game of a person's: none of the bot's cards, no seed."""
    me, bot = s["me"], s["at"]["players"][1 - s["me"]]
    assert not SECRET & bot.keys()
    assert "seed" not in s and "seed" not in json.dumps(s)
    assert SECRET <= s["at"]["players"][me].keys()
    for _, (kind, player, _, a, _) in s["log"]:
        if kind == ce.EventType.DEV_BOUGHT:
            assert (a is None) == (player != me)
    i = s["insight"]
    assert all(seat == me for _, _, seat in i["chance"])
    t = i["last"]
    if t:
        assert t["seat"] != me and not {"win", "options", "open_options"} & t.keys()
        assert all(m[3] is None for m in t["top"]) and set(t.get("check", {})) <= {"changed"}
        if t["phase"] not in (P.YOP_PICK, P.MONOPOLY_PICK):
            assert all(m[0] != T.PLAY_DEV or m[:2] == t["move"] for m in t["top"])


def play(client, rng, **new):
    """One whole game over HTTP, the person half random and half greedy. Returns the final
    state and the (type, phase) of every move the person made."""
    s = client.new(**new)
    session, reached = client.server.session, set()
    query = "&insight=1&count=1"
    while True:
        s = client.wait(mine, query)
        assert not s["error"]
        if s["at"]["over"]:
            return s, reached
        assert_nothing_hidden(s, session)
        g = session.g
        assert s["counted"] == g.hand(1 - s["me"])          # counted, never read
        assert s["at"]["players"][s["me"]]["hand"] == g.hand(s["me"])
        legal = [tuple(m) for m in s["legal"]]
        assert legal == g.legal_actions()
        move = rng.choice(legal) if rng.random() < .5 else g.greedy_action()
        reached.add((move[0], s["at"]["phase"]))
        client.act(s, list(move))


def test_whole_games_reach_every_move(client):
    rng, reached, stolen = random.Random(4), set(), False
    for k in range(12):
        s, more = play(client, rng, seat=k % 2, seed=100 + k, strength=["quick", "strong"][k == 1])
        reached |= more
        stolen |= any(e[0] == ce.EventType.STEAL and e[1] == s["me"] for _, e in s["log"])
        # Over: everything open, saved, and the replay ends in the same position.
        assert s["seed"] == 100 + k and SECRET <= s["at"]["players"][1 - s["me"]].keys()
        r = client.get("replay?id=" + s["saved"])
        assert r["frames"][-1]["at"] == s["at"] and len(r["frames"]) == s["ply"] + 1
        assert r["seed"] == 100 + k and r["me"] == s["me"] and r["insight"]
        assert all(t["move"] == r["frames"][t["ply"] + 1]["move"] for t in r["insight"])
        types = {t for t, _ in reached}
        if types >= set(range(11)) - {T.STEAL} and stolen and {
                p for _, p in reached} >= {P.YOP_PICK, P.MONOPOLY_PICK, P.ROAD_BUILDING}:
            break
    # The single possible victim is robbed by the server, so STEAL is never asked for.
    assert {t for t, _ in reached} == set(range(11)) - {T.STEAL} and stolen
    assert {p for _, p in reached} >= {P.YOP_PICK, P.MONOPOLY_PICK, P.ROAD_BUILDING, P.EXCHANGE_RECV}
    games = client.get("games")
    assert len(games) == k + 1 and games[0]["vp"] == [p["total_vp"] for p in s["at"]["players"]]


def test_a_hidden_card_changes_nothing_that_is_sent():
    """The bot buys a card; whichever it is, the other seat's view is the same."""
    g = ce.Game(3, variant="dcog1v1", auto_chance=False)
    forks = 0
    while not g.done and forks < 3:
        if g.kind == ce.DecisionKind.CHANCE:
            w = g.chance_weights()
            g.apply_chance(max(range(len(w)), key=lambda i: (w[i], -i)) if forks else
                           next(i for i in (5, 3, 4, 2, 1, 6, 0) if i < len(w) and w[i]))
            continue
        if (T.BUY_DEV, 0) in g.legal_actions():
            seat, views, own = g.decider, set(), set()
            for card in range(5):
                c = g.copy()
                events = c.step(T.BUY_DEV)
                if not c.chance_weights()[card]:
                    continue
                events += c.apply_chance(card)
                if c.done:
                    continue
                for viewer, out in ((1 - seat, views), (seat, own)):
                    out.add(json.dumps([W.position(ce, c, viewer),
                                        [W.public_event(ce, e, viewer) for e in events]]))
            assert len(views) == 1 and len(own) >= 3
            forks += 1
            g.step(T.BUY_DEV)
            continue
        g.step(*g.greedy_action())
    assert forks


def test_thoughts_name_no_unplayed_card():
    t = {"seat": 1, "turn": 9, "ply": 40, "phase": int(P.MAIN), "move": [10, 0], "win": .7, "sims": 64,
         "options": 3, "open_options": 2, "seconds": .1,
         "top": [[10, 0, .5, .7], [5, 0, .3, .69], [4, 0, .2, .6]],
         "check": {"changed": True, "from": [5, 0], "gain": .02}}
    sent = W.public_insight(ce, t, 0)
    assert sent["top"] == [[10, 0, .7143, None], [4, 0, .2857, None]]
    assert sent["check"] == {"changed": True} and "win" not in sent and "options" not in sent
    # Without its cards this was no choice, so that it thought at all would give them away.
    assert W.public_insight(ce, {**t, "open_options": 1}, 0) is None
    # A card it has played is public.
    assert [5, 0] in [m[:2] for m in W.public_insight(ce, {**t, "move": [5, 0]}, 0)["top"]]
    for viewer in (1, None):
        assert W.public_insight(ce, t, viewer)["win"] == .7


def test_insight_and_counts_are_sent_only_when_asked_for(client):
    client.new()
    s = client.wait(mine)
    assert not {"insight", "counted", "seed"} & s.keys()
    assert {"insight", "counted"} <= client.get("state?insight=1&count=1").keys()


def test_hint(client):
    s = client.new(strength="strong")
    s = client.wait(mine)
    client.post("hint", {"game": s["game"], "ply": s["ply"]})
    s = client.wait(lambda s: s["insight"]["hint"], "&insight=1")
    hint = s["insight"]["hint"]
    assert hint["seat"] == s["me"] and hint["move"] in s["legal"] and hint["top"]
    client.act(s, hint["move"])
    assert client.get("state?insight=1")["insight"]["hint"] is None
    client.post("hint", {"game": s["game"], "ply": s["ply"]}, want=409)


def to_phase(client, phase, **new):
    """Plays greedily to the person's first decision in `phase` for which more is legal."""
    client.new(**new)
    while True:
        s = client.wait(mine)
        if s["at"]["over"]:
            return None
        if s["at"]["phase"] == phase:
            return s
        client.act(s, list(client.server.session.g.greedy_action()))


def test_moves_sent_together(client):
    # A bank trade: both halves or neither.
    seeds = iter(range(200, 230))
    while True:
        s = to_phase(client, P.MAIN, seed=next(seeds))
        while s and not s["at"]["over"] and not any(m[0] == T.BANK_EXCHANGE for m in s["legal"]):
            client.act(s, [int(T.END_TURN), 0] if s["at"]["phase"] == P.MAIN
                       else list(client.server.session.g.greedy_action()))
            s = client.wait(mine)
        if s and not s["at"]["over"]:
            break
    give = next(m[1] for m in s["legal"] if m[0] == T.BANK_EXCHANGE)
    before = client.get("state")
    client.act(s, [6, give], [6, give], want=400)
    assert client.get("state") == before
    client.act(s, [6, give], [6, (give + 1) % 5])
    after = client.get("state")
    hand = after["at"]["players"][s["me"]]["hand"]
    assert hand[give] == s["at"]["players"][s["me"]]["hand"][give] - s["rates"][give]
    # A second move of its own is refused before anything is drawn.
    client.act(after, [int(T.END_TURN), 0], [int(T.ROLL), 0], want=400)
    assert client.get("state")["ply"] == after["ply"]


def test_roll_cannot_be_probed(client):
    s = to_phase(client, P.ROLL)
    replies = {client.act(s, [0, 0], [t, a], want=400)["error"] for t, a in ((9, 0), (7, 3), (10, 0))}
    assert replies == {"only the steps of one move can be sent together"}
    assert client.get("state")["ply"] == s["ply"]


BAD_ACTS = [None, [], "x", [[2]], [[2, 1, 1]], [["2", 1]], [[2, 1.0]], [[True, 0]], [[2, None]], [[2, -1]],
            [[2, 54]], [[2, 10**30]], [[99, 0]], [[0, 0]], [[11, 0]], [[2, 0]] * 65, {"a": 1}]


def test_bad_requests_are_refused(client):
    client.post("act", {"game": None, "ply": 0, "moves": [[2, 0]]}, want=409)   # no game yet
    assert client.get("state")["game"] is None
    s = client.new()
    before = client.get("state")
    for moves in BAD_ACTS:
        assert client.post("act", {"game": s["game"], "ply": s["ply"], "moves": moves}, want=400)["error"]
    for ply in (None, "0", -1, True, 1.5):
        client.post("act", {"game": s["game"], "ply": ply, "moves": [[2, 0]]}, want=400)
    client.act({**s, "ply": 7}, [2, 0], want=409)
    client.act({**s, "game": "other"}, [2, 0], want=409)
    good = {"mode": "play", "strength": "quick", "seat": 0, "seed": 1}
    for bad in ({"mode": "x"}, {"mode": []}, {"strength": "best"}, {"strength": ["quick"]}, {"seat": 2},
                {"seat": "0"}, {"seed": -1}, {"seed": 1 << 64}, {"seed": 1.5}, {"seed": "1"},
                {"mode": "watch", "opponent": "you"}, {"mode": "watch", "opponent": {}}):
        client.post("new", {**good, **bad}, want=400)
    client.post("watch", {"game": s["game"], "paused": True}, want=409)
    for body, want in ((b"{", 400), (b"[]", 400), (b"\xff\xfe", 400), (b"[" * 60000, 400), (b"", 400),
                       (b" " * (W.MAX_BODY + 1), 413)):
        assert client.raw("POST", "/api/act", body)[0] == want
    for length in ("-1", "x", "1e3", "9" * 12):
        assert client.raw("POST", "/api/act", b"", {"Content-Length": length})[0] == 411
    assert client.raw("POST", "/api/act", {}, {"Content-Type": "text/plain"})[0] == 415
    for path in ("state?rev=x", "state?rev=-1", "state?log=1e9", "state?" + "&".join(["a=1"] * 30)):
        client.get(path, want=400)
    for path in ("nothing", "", "new", "act"):
        client.get(path, want=404)
    for path in ("/../tools/web.py", "/web.py", "/app.js/", "//etc/passwd", "/%2e%2e/web.py"):
        assert client.raw("GET", path)[0] == 404
    assert client.raw("DELETE", "/api/state")[0] == 501
    assert client.get("state") == before                      # nothing above changed the game


def test_other_websites_are_refused(client):
    port = client.port
    assert client.raw("GET", "/")[0] == 200
    assert client.raw("GET", "/", headers={"Host": f"localhost:{port}"})[0] == 200
    for host in ("evil.example", f"evil.example:{port}", "127.0.0.1", f"127.0.0.1:{port + 1}", ""):
        for path in ("/", "/api/state"):
            assert client.raw("GET", path, headers={"Host": host})[0] == 403
    for origin in ("http://evil.example", "null", f"http://127.0.0.1:{port + 1}", f"https://127.0.0.1:{port}"):
        assert client.raw("POST", "/api/new", {}, {"Origin": origin})[0] == 403
    assert client.raw("GET", "/api/meta", headers={"Origin": f"http://127.0.0.1:{port}"})[0] == 200
    for token in ("", "x", client.server.token[:-1], "é"):
        assert client.raw("GET", "/api/state", headers={"X-Token": token.encode("utf-8")})[0] == 403
    assert client.raw("GET", "/api/state", drop=("X-Token",))[0] == 403
    assert client.server.session.id is None


def test_the_page_is_self_contained(client):
    status, headers, html = client.raw("GET", "/")
    assert client.server.token.encode() in html and b"{{" not in html
    assert "default-src 'none'" in headers["Content-Security-Policy"]
    assert not any(k.lower().startswith("access-control") for k in headers)
    for path in ("/", "/app.js", "/style.css"):
        status, _, data = client.raw("GET", path)
        text = data.decode().replace("http://www.w3.org/2000/svg", "")
        assert status == 200 and "http:" not in text and "https:" not in text and "@import" not in text
        assert path == "/" or client.server.token not in text


def test_two_tabs_and_a_reload(client):
    s = client.new()
    waiting = []
    tab = threading.Thread(target=lambda: waiting.append(client.get(f"state?rev={s['rev']}")))
    tab.start()
    time.sleep(.2)
    assert tab.is_alive()                                      # a long poll, until something happens
    move = s["legal"][0]
    client.act(s, move)
    tab.join(10)
    assert waiting[0]["ply"] == s["ply"] + 1                   # the other tab sees the move
    client.act(s, move, want=409)                              # a click there on the old board
    now = client.wait(mine)
    fresh = client.get("state")                                # a reload: all from the server
    assert fresh == now and fresh["log_from"] == 0 and len(fresh["log"]) > 0
    part = client.get(f"state?game={s['game']}&log=1")
    assert part["log_from"] == 1 and fresh["log"][:1] + part["log"] == fresh["log"]
    client.new(seed=6)                                         # one tab starts another game
    client.act(now, now["legal"][0], want=409)


def test_two_clicks_at_once_play_one_move(client):
    s, status = client.new(), []
    body = {"game": s["game"], "ply": s["ply"], "moves": [s["legal"][0]]}
    tabs = [threading.Thread(target=lambda: status.append(client.raw("POST", "/api/act", body)[0]))
            for _ in range(6)]
    for t in tabs:
        t.start()
    for t in tabs:
        t.join()
    assert sorted(status) == [200] + [409] * 5


def test_a_slow_bot_blocks_nothing_and_can_be_abandoned(client, monkeypatch):
    bots, go, asked = client.server.session.bots, threading.Event(), threading.Event()
    choose = bots.choose

    def slow(name, game, rng):
        asked.set()
        go.wait(30)
        return choose(name, game, rng)
    monkeypatch.setattr(bots, "choose", slow)
    client.new(seat=1)
    assert asked.wait(10)
    t0 = time.monotonic()
    s = client.get("state")
    assert s["thinking"] and not s["legal"] and time.monotonic() - t0 < 2
    client.act(s, [2, 0], want=409)
    new = client.new(seat=0, seed=8)                           # replaces the game it thinks about
    go.set()
    time.sleep(.3)
    s = client.get("state")
    assert s["game"] == new["game"] and s["ply"] == 0 and s["legal"] and not s["error"]


def test_a_failing_bot_is_reported(client, monkeypatch):
    def fail(*_):
        raise RuntimeError("secret detail")
    with monkeypatch.context() as m:
        m.setattr(client.server.session.bots, "choose", fail)
        client.new(seat=1)
        s = client.wait(lambda s: s["error"])
        assert "RuntimeError" in s["error"] and "secret" not in s["error"]
    client.new(seat=1)
    assert client.wait(mine)["legal"]                          # and the next game works


def test_watch(client):
    client.post("new", {"mode": "watch", "strength": "quick", "opponent": "greedy", "seat": 0, "seed": 9})
    s = client.get("state")
    assert s["players"] == ["quick", "greedy"] and s["me"] is None and s["seed"] == 9
    assert SECRET <= s["at"]["players"][0].keys() and SECRET <= s["at"]["players"][1].keys()
    client.act(s, [2, 0], want=409)
    client.post("hint", {"game": s["game"], "ply": s["ply"]}, want=409)
    for bad in ({"delay": -1}, {"delay": 1e9}, {"delay": "1"}, {"delay": float("nan")}, {"paused": 1}, {"step": "x"}):
        client.post("watch", {"game": s["game"], **bad}, want=400)
    client.post("watch", {"game": s["game"], "paused": True})
    time.sleep(.3)
    held = client.get("state")
    time.sleep(.3)
    assert client.get("state")["ply"] == held["ply"] and held["paused"]
    client.post("watch", {"game": s["game"], "step": True})
    one = client.wait(lambda s: s["ply"] > held["ply"])
    time.sleep(.3)
    assert client.get("state")["ply"] == one["ply"] == held["ply"] + 1
    client.post("watch", {"game": s["game"], "paused": False, "delay": 0})
    end = client.wait(lambda s: s["at"]["over"], "&insight=1")
    assert end["saved"] and end["insight"]["chance"][-1][1] == 1 - end["at"]["winner"]
    assert {seat for _, _, seat in end["insight"]["chance"]} == {0, 1, None}


def test_bad_saved_games(client):
    client.post("new", {"mode": "watch", "strength": "quick", "opponent": "greedy", "seat": 0, "seed": 9})
    s = client.wait(lambda s: s["at"]["over"])
    folder = client.server.session.library.folder
    path = folder / (s["saved"] + ".json")
    good = json.loads(path.read_text())
    assert path.stat().st_size < 200_000 and "http" not in path.read_text()
    bad = {"empty": "", "text": "hello", "list": "[]", "deep": "[" * 100000,
           "format": {**good, "format": 2}, "seed": {**good, "seed": "1"}, "moves": {**good, "moves": 3},
           "vp": {**good, "vp": None}, "missing": {k: v for k, v in good.items() if k != "me"},
           "illegal": {**good, "moves": [[2, 99]]}, "types": {**good, "moves": [["a", {}]]},
           "more": {**good, "moves": good["moves"] + [[0, 0]]}, "other": {**good, "seed": 10}}
    for name, value in bad.items():
        (folder / f"bad-{name}.json").write_text(value if isinstance(value, str) else json.dumps(value))
        assert client.get("replay?id=bad-" + name, want=422)["error"], name
    listed = {g["id"] for g in client.get("games")}
    assert s["saved"] in listed and "bad-empty" not in listed and "bad-format" not in listed
    client.get("replay?id=none", want=404)
    for name in ("", "../x", "..%2Fx", "a/b", "%00", "a.json", "x" * 81):
        client.get("replay?id=" + name, want=400)
