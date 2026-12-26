"""tools/ladder.py --account: play for a signed-in account, against the stand-in site with sessions
(ladder_sim.SignedInSite). Everything of the client is real down to the https handler, which the
stand-in replaces; as in test_ladder.py, a test that opens a socket fails."""

import gzip
import json
import os
import subprocess
import traceback
import urllib.parse

import pytest

from test_ladder import (  # noqa: F401  (no_network is a fixture used by every test here)
    TOPO, X, YES, D, H, L, S, ce, no_network)
import ladder_account as A

SECRET, RENEWED = "s3cr3t%2BPLANTED/value=9f8e7d", "r3n3w3d-PLANTED-0a1b2c3d"
MAIL = "planted.person@mail.example"
USER = {"id": "planted-user-id", "username": "aarya", "email": MAIL, "displayName": "Planted Name",
        "rating": 3000, "provider": {"accessToken": "planted-token"}}
PLANTED = [SECRET, urllib.parse.unquote(SECRET), RENEWED, MAIL, "planted-user-id", "Planted Name",
           "planted-token"]
RANKED = {**YES, "ranked_account": "aarya", "max_games": 9, "max_games_per_day": 9}


def session(path, **change):
    d = {"site": "catan.dcog.com", "account": "aarya", "method": "cookie", "cookies": {"sid": SECRET}}
    path.write_text(json.dumps({**d, **change}))
    path.chmod(0o600)
    return path


class Account:
    """`play --live --account`, from the command line down to the https handler."""

    def __init__(self, tmp_path, monkeypatch, capfd, seeds=(20, 21, 22, 23), *, at=None, faults=None,
                 sessions=None, name="sid", permission=RANKED, **site):
        self.dir, self.capfd, self.said = tmp_path, capfd, ""
        self.clock = S.FakeClock(1000.0)
        self.site = S.FakeSite(ce, X.ours, TOPO, seeds, clock=self.clock, **site)
        self.faults = S.Faults(self.site, self.clock, D.TransportError, at=faults)
        self.web = S.SignedInSite(self.faults, self.site, sessions or {SECRET: USER}, name=name, at=at,
                                  renewed=RENEWED)
        make, build = L.make_client, A.make_opener
        monkeypatch.setattr(A, "make_opener", lambda: build(self.web))
        monkeypatch.setattr(L, "make_client", lambda t, **k: make(
            t, **{**k, "clock": self.clock, "sleep": self.clock.sleep}))
        monkeypatch.setattr(L.Stop, "install", lambda self, log: None)
        monkeypatch.setattr(L, "Engines", lambda: X)
        self.permission = tmp_path / "permission.json"
        self.permission.write_text(json.dumps(permission))
        self.file = session(tmp_path / "session.json")

    def play(self, games=1, account="aarya", *more):
        code = L.main(["play", "--live", "--permission", str(self.permission), "--dir", str(self.dir),
                       "--session", str(self.file), "--games", str(games), "--player", "ours:greedy",
                       "--account", account, *more])
        out = self.capfd.readouterr()
        self.said += out.out + out.err
        return code

    def result(self, seed):
        return json.loads((self.live / f"games/sim-{seed}/result.json").read_text())

    @property
    def live(self):
        return self.dir / "live"

    def posts(self):
        return sum(m == "POST" and url.endswith("/api/games") for m, url, _ in self.web.seen)

    def nothing_leaked(self):
        """No planted text in any output or file but the session file; nothing sent elsewhere."""
        texts = {"output": self.said}
        for p in self.dir.rglob("*"):
            if p.is_file() and p != self.file:
                raw = p.read_bytes()
                texts[str(p)] = (gzip.decompress(raw) if p.suffix == ".gz" else raw).decode()
        for where, text in texts.items():
            for x in PLANTED:
                assert x not in text and json.dumps(x)[1:-1] not in text, (where, x)
        assert len(texts) > 1
        for _, url, headers in self.web.seen:
            assert url.startswith("https://catan.dcog.com/api/")
            assert SECRET not in url and RENEWED not in url
        return True


@pytest.fixture
def account(tmp_path, monkeypatch, capfd):
    return lambda *a, **k: Account(tmp_path, monkeypatch, capfd, *a, **k)


# ---- a good run ----------------------------------------------------------------------------------

def test_ranked_games_are_played_and_counted(account):
    s = account()
    assert s.play(2) == 0, s.said
    r = s.result(20)
    assert (r["account"], r["ranked"], r["rating_change"]) == ("aarya", True, 12)
    assert r["ranking_fields"] == {"claimed": True, "rankedEligible": True, "ratingDelta": 12}
    assert "REMINDER" in s.said and "bot plays on it" in s.said
    assert {h["cookie"] for _, _, h in s.web.seen} == {f"sid={SECRET}"}
    assert {h["user-agent"] for _, _, h in s.web.seen} == {"catan-engine-bot/1.0 (automated client; bot)"}
    # Before each game, and after its start, the site is asked who we are.
    paths = [(m, url.rsplit("/", 1)[1]) for m, url, _ in s.web.seen]
    starts = [i for i, p in enumerate(paths) if p == ("POST", "games")]
    assert len(starts) == 2 and all(paths[i - 1] == paths[i + 1] == ("GET", "session") for i in starts)
    # The answers are saved, without the person.
    m = L.Record(s.live, "sim-20", "aarya").matches()[-1]
    assert m["user"] == {"username": "aarya", "rating": 3000} and m["result"]["ratingDelta"] == 12
    assert not (s.live / "starting.json").exists() and not (s.live / "cookies.txt").exists()
    assert s.nothing_leaked()


def test_checking_the_sign_in_starts_nothing(account):
    s = account()
    assert s.play(0) == 0 and "signed in as 'aarya'" in s.said
    assert [url for _, url, _ in s.web.seen] == ["https://catan.dcog.com/api/session"]
    s.web.sessions.clear()
    assert s.play(0) == 1 and "nobody is signed in" in s.said and s.nothing_leaked()


def test_a_token_in_a_header_works_too(account):
    token = "Bearer PLANTED-tok-123456"
    s = account(sessions={token: USER}, name="X-Site-Token", at={3: "quote"})
    session(s.file, method="header", header="X-Site-Token", value=token)
    d = json.loads(s.file.read_text())
    del d["cookies"]
    s.file.write_text(json.dumps(d))
    assert s.play() == 0, s.said
    assert all(h["x-site-token"] == token and "cookie" not in h for _, _, h in s.web.seen)
    assert "PLANTED-tok" not in s.said and s.nothing_leaked()


# ---- refusals before anything is sent -------------------------------------------------------------

def test_the_permission_must_cover_the_account(account):
    s = account(permission=YES)
    assert s.play() == 2 and "guest games only" in s.said
    for name in ("someone", "", True, None, "a@b.example", "<name>"):
        s.permission.write_text(json.dumps({**YES, "ranked_account": name}))
        assert s.play() == 2, name
    s.permission.write_text(json.dumps(RANKED))
    assert s.play(1, "Aarya") == 2 and s.play(1, "") == 2 and s.play(1, "a@b.example") == 2
    s.permission.unlink()
    assert s.play() == 2
    s.permission.write_text(json.dumps(RANKED))
    with pytest.raises(L.Refused, match="--live"):
        L.live_transport(False, s.permission, s.dir / "c", "aarya", s.file)
    assert L.main(["play", "--account", "aarya", "--dir", str(s.dir)]) == 2
    assert L.main(["play", "--live", "--permission", str(s.permission), "--dir", str(s.dir),
                   "--session", str(s.file)]) == 2      # a session, but no account
    assert s.web.seen == [] and not s.live.exists()


def test_a_guest_permission_still_works_for_guests(tmp_path, monkeypatch):
    path = tmp_path / "p.json"
    monkeypatch.setattr(D, "UrllibTransport", lambda *a, **k: "guest")
    for d in (YES, RANKED):
        path.write_text(json.dumps(d))
        assert L.live_transport(True, path, tmp_path / "c")[0] == "guest"


@pytest.mark.parametrize("change, why", [
    ({"site": "elsewhere.example"}, "site"), ({"account": "other"}, "not for account"),
    ({"method": "password"}, "method"), ({"method": ["cookie"]}, "method"), ({"password": SECRET}, "exactly"),
    ({"cookies": {}}, "cookies"), ({"cookies": SECRET}, "cookies"), ({"cookies": {"sid": "<value>"}}, "placeholder"),
    ({"cookies": {"sid": SECRET + "\r\nX: y"}}, "characters"), ({"cookies": {"sid": "short"}}, "too short"),
    ({"cookies": {"sid; x": SECRET}}, "cookies")])
def test_a_bad_session_file_is_refused_without_quoting_it(account, change, why):
    s = account()
    session(s.file, **change)
    assert s.play() == 2 and why in s.said
    assert SECRET not in s.said and "short\"" not in s.said and s.web.seen == []


def test_a_session_file_that_is_no_json_or_no_private_file(account):
    s = account()
    for text in (SECRET, f'{{"cookies": "{SECRET}', "[]", "\xff"):
        s.file.write_text(text, encoding="latin-1")
        assert s.play() == 2
    session(s.file)
    for mode in (0o644, 0o640, 0o604, 0o620, 0o660):
        s.file.chmod(mode)
        assert s.play() == 2 and "mode 600" in s.said
    session(s.file)
    link = s.dir / "link.json"
    link.symlink_to(s.file)
    real, s.file = s.file, link
    assert s.play() == 2 and "link" in s.said
    s.file = s.dir / "missing.json"
    assert s.play() == 2 and "no session file" in s.said
    s.file = s.dir
    assert s.play() == 2
    s.file = real
    assert SECRET not in s.said and s.web.seen == []


def test_a_session_file_in_a_repository_must_be_ignored(tmp_path):
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    git("init")
    f = session(repo / "sub" / "session.json")
    with pytest.raises(L.Refused, match="does not ignore"):
        A.SessionFile(f, "aarya")
    (repo / ".gitignore").write_text("sub/session.json\n")      # but not the file it is rewritten through
    with pytest.raises(L.Refused, match="does not ignore"):
        A.SessionFile(f, "aarya")
    (repo / ".gitignore").write_text("sub/\n")
    assert A.SessionFile(f, "aarya").credential.headers() == {"Cookie": f"sid={SECRET}"}
    git("add", "-f", "sub/session.json")                        # ignored, but tracked
    with pytest.raises(L.Refused, match="does not ignore"):
        A.SessionFile(f, "aarya")
    # In this repository: runs/ is ignored, tools/ is not.
    A.check_place(H.REPO / "runs" / "session.json")
    with pytest.raises(L.Refused):
        A.check_place(H.REPO / "tools" / "session.json")


# ---- who is signed in ----------------------------------------------------------------------------

@pytest.mark.parametrize("user, why", [
    (None, "nobody is signed in"), ({**USER, "username": "other"}, "another account"),
    ({**USER, "username": "Aarya"}, "another account"), ({"id": "planted-user-id"}, "does not name"),
    ("aarya", "does not name"), ({}, "does not name")])
def test_any_other_session_is_refused_before_a_game(account, user, why):
    s = account(sessions={SECRET: user})
    assert s.play(3) == 1 and why in s.said
    assert s.posts() == 0 and s.site.g is None and len(s.web.seen) == 1
    s.nothing_leaked()


def test_guest_mode_still_refuses_a_signed_in_session(tmp_path):
    site = S.FakeSite(ce, X.ours, TOPO, [20])
    site.user, clock, lines = USER, S.FakeClock(), []
    client = L.make_client(site, clock=clock, sleep=clock.sleep, log=lines.append)
    assert L.Ladder(client, X, H.OurGreedy(), tmp_path, log=lines.append).run(1) == 1
    assert "plays as a guest only" in "\n".join(lines) and site.g is None


# ---- the session ends ----------------------------------------------------------------------------

@pytest.mark.parametrize("event", ["expire", "vanish", "clear"])
def test_a_session_that_ends_in_mid_game_stops_the_client(account, event):
    s = account(at={8: event})
    assert s.play(3) == 1
    assert "THE CLIENT STOPPED" in s.said and "NOT resigned" in s.said and "s are left" in s.said
    assert "Sign in again" in s.said
    assert ("expired" in s.said or "ended the session" in s.said) and s.posts() == 1
    assert not (s.live / "games/sim-20/result.json").exists() and s.site.status == "active"
    # Again without a new session: nothing is started, neither for the account nor as a guest.
    s.said = ""
    assert s.play(3) == 1 and s.posts() == 1
    assert "sim-20" in s.said and "s are left" in s.said and "Sign in again" in s.said
    guest = L.make_client(s.site, clock=s.clock, sleep=s.clock.sleep, log=lambda m: None)
    s.site.user, lines = None, []
    assert L.Ladder(guest, X, H.OurGreedy(), s.live, log=lines.append).run(1) == 1
    assert "of aarya may still be running" in "\n".join(lines) and s.site.g.decider == s.site.human
    # The user signs in again: the same game goes on.
    s.web.sessions, s.web.strict = {RENEWED: USER}, False
    session(s.file, cookies={"sid": RENEWED})
    assert s.play(1) == 0, s.said
    assert s.result(20)["status"] == "completed" and s.posts() == 1 and s.nothing_leaked()


def test_a_session_that_ends_between_the_check_and_the_start(account):
    """The site would then begin a guest's game: it is counted, and not played."""
    s = account()
    send = s.web.https_open

    def late(req):
        if req.get_method() == "POST":
            s.web.sessions.clear()
        return send(req)
    s.web.https_open = late
    assert s.play(2) == 1 and s.posts() == 1 and s.site.applied == 0
    assert "nobody is signed in" in s.said and len(L.games_started(s.live)) == 1
    assert "1 games started, 0 won, 0 lost, 1 without a result" in L.summarize(s.live)


def test_a_renewed_session_is_kept_for_the_next_start(account):
    s = account(at={5: "renew"}, faults={12: "crash"})
    with pytest.raises(S.Crash):
        s.play()
    s.said += s.capfd.readouterr().out
    assert json.loads(s.file.read_text())["cookies"] == {"sid": RENEWED}
    assert s.file.stat().st_mode & 0o777 == 0o600 and list(s.dir.glob("*.tmp")) == []
    assert s.play() == 0 and s.posts() == 1 and s.nothing_leaked()
    assert {h["cookie"] for _, _, h in s.web.seen} == {f"sid={SECRET}", f"sid={RENEWED}"}


def test_a_session_file_removed_by_the_user_is_not_written_again(account):
    s = account(at={5: "renew"})
    send = s.web.https_open

    def remove(req):
        if s.web.moves == 5:
            s.file.unlink(missing_ok=True)
        return send(req)
    s.web.https_open = remove
    assert s.play() == 0 and "session file was not updated" in s.said
    assert not s.file.exists() and s.nothing_leaked()


def test_set_cookie_forms():
    c = A.CookieCredential({"cookies": {"sid": SECRET}})
    assert not c.answered(["other=abcdefghij; Path=/", "gone=x; Max-Age=0", "", "=;"]) and not c.ended
    assert c.headers()["Cookie"] == f"other=abcdefghij; sid={SECRET}" and "abcdefghij" not in c.scrub("abcdefghij")
    assert c.fields() == {"cookies": {"sid": SECRET}}
    assert c.answered(["sid=; Max-Age=0", f"sid={RENEWED}; Expires=Wed, 01 Jan 2098 00:00:00 GMT"])
    assert not c.ended and c.fields() == {"cookies": {"sid": RENEWED}}
    c.answered(["sid=deleted12345; Expires=Thu, 01 Jan 1970 00:00:00 GMT"])
    assert c.ended and SECRET not in repr(c) + str(c)


def test_a_game_that_is_shown_but_takes_no_moves_is_given_up(account):
    """A 404 for every move while the session is good and the game can still be read: not for ever."""
    s = account()
    send = s.web.https_open
    s.web.https_open = lambda req: s.web.reply(req, 404, None, []) \
        if req.selector.endswith("/actions") else send(req)
    assert s.play(2) == 1 and "turned down" in s.said and "Sign in again" not in s.said


# ---- the secret ----------------------------------------------------------------------------------

@pytest.mark.parametrize("event", ["away", "home"])
def test_no_redirect_is_followed(account, event):
    s = account(at={4: event})
    assert s.play(2) == 1 and "redirect, which is never followed" in s.said
    assert "/login" not in str([url for _, url, _ in s.web.seen]) and s.nothing_leaked()
    assert s.posts() == 1 and "evil" not in s.said


def test_errors_that_quote_the_secret_do_not_show_it(account):
    s = account(at={2: "quote", 6: "burst", 9: "quote"})
    assert s.play() == 0, s.said
    assert s.said.count("[removed]") >= 3 and s.nothing_leaked()


def test_the_transport_only_knows_one_host(account):
    s = account()
    t, _ = L.live_transport(True, s.permission, s.dir / "c", "aarya", s.file)
    for path in ("@evil.example/api", ".evil.example/", ":444/api/session"):
        with pytest.raises(PermissionError):
            t.request("GET", path, None, {}, 1)
    assert s.web.seen == []
    s.web.at = {0: "burst"}
    try:
        t.request("POST", "/api/games/x/actions", {}, {}, 1)
        pytest.fail("no error")
    except D.TransportError as e:
        text = "".join(traceback.format_exception(e)) + repr(e)
        assert e.__context__ is None and SECRET not in text and "[removed]" in text
    assert SECRET not in repr(vars(t)) and "ProxyHandler" not in str(
        [h for h in t.opener.handlers if getattr(h, "proxies", None)])


def test_the_real_https_handler_is_caught_by_the_guard(tmp_path, no_network):
    """Without the stand-in the same transport would go to a socket, which the tests refuse."""
    path = tmp_path / "p.json"
    path.write_text(json.dumps(RANKED))
    t, _ = L.live_transport(True, path, tmp_path / "c", "aarya", session(tmp_path / "s.json"))
    with pytest.raises(D.TransportError, match="tried to use the network"):
        t.request("GET", "/api/session", None, {}, 1)
    assert no_network
    no_network.clear()


def test_what_is_cleaned():
    got = A.clean({"user": {**USER, "ranked_games": 3}, "ownerId": 5, "Contact-Email": "x", "phone": 12,
                   "note": f"mail {MAIL}!", "view": {"last_roll": 6, "owner": 1, "log": [{"actor": "You"}],
                   "board": {"token": [5, 2], "ports": [{"ratio": 3}]}}, "sessionId": "q", "account": "me"})
    assert got == {"user": {"username": "aarya", "rating": 3000, "ranked_games": 3}, "ownerId": A.GONE,
                   "Contact-Email": A.GONE, "phone": A.GONE, "note": "mail [removed]!", "sessionId": A.GONE,
                   "account": A.GONE, "view": {"last_roll": 6, "owner": 1, "log": [{"actor": "You"}],
                                               "board": {"token": [5, 2], "ports": [{"ratio": 3}]}}}
    site = S.FakeSite(ce, X.ours, TOPO, [2], human=0)
    site.request("POST", "/api/games", {"commandId": "x"}, {}, 1)
    assert A.clean(site.match(site.events)) == site.match(site.events)      # a game is left as it is


# ---- the ranking, and honest records ---------------------------------------------------------------

@pytest.mark.parametrize("fields, ranked, change, why", [
    ({"rankedEligible": False, "ratingDelta": None}, False, None, "does not mark this game as ranked"),
    ({}, None, None, "says nothing about it"),
    ({"rankedEligible": "yes", "ratingDelta": "+3"}, None, None, "says nothing about it"),
    ({"rankedEligible": True, "ratingDelta": 1, "username": "other"}, True, 1, "another name")])
def test_a_game_that_is_not_ranked_is_the_last(account, fields, ranked, change, why):
    s = account()
    s.site.ranked = fields
    assert s.play(3) == 1 and why in s.said and s.posts() == 1
    r = s.result(20)
    assert (r["ranked"], r["rating_change"]) == (ranked, change)


def test_a_missing_rating_change_is_tolerated(account):
    s = account()
    s.site.ranked = {"rankedEligible": True}
    assert s.play(2) == 0 and s.posts() == 2 and "rating change: not given" in s.said
    assert "rating change +0 over 0 games; not given for 2" in L.summarize(s.live)


def test_a_game_the_client_did_not_start_is_left_alone(account):
    s = account()
    s.site.user = USER
    s.site.request("POST", "/api/games", {"commandId": "by hand"}, {}, 1)
    assert s.play() == 1 and "did not start" in s.said and s.site.applied == 0 and s.posts() == 0
    assert not (s.live / "games").exists()


@pytest.mark.parametrize("answered", [True, False])
def test_a_start_without_an_answer_is_not_forgotten(account, answered):
    """The process dies while it asks for a game: a game that began is resumed, or counted if it
    expired; one that never began is not."""
    s = account()
    send = s.web.https_open

    def die(req):
        if req.get_method() == "POST" and s.web.seen and s.posts() == 0:
            if answered:
                send(req)
            raise S.Crash
        return send(req)
    s.web.https_open = die
    with pytest.raises(S.Crash):
        s.play()
    asked = s.live / "starting.json"
    assert asked.exists()
    s.web.https_open = send
    if answered:
        assert s.play() == 0 and s.posts() == 1 and "already running" in s.said
        assert len(L.games_started(s.live)) == 1
        return
    kept = asked.read_text()
    assert s.play() == 0 and len(L.games_started(s.live)) == 1 and not asked.exists()
    asked.write_text(json.dumps({**json.loads(kept), "time": 1000}))        # long ago
    assert s.play() == 0 and "never answered" in s.said
    assert "3 games started" in L.summarize(s.live)


def test_the_summary_counts_every_game(tmp_path):
    def game(i, account, **result):
        r = L.Record(tmp_path, f"g{i}", account)
        if result:
            r.finish({"player": "p", "account": account, "seat": 0, "status": "completed", "reason": "victory",
                      "searched": 0, "seconds_per_search": 0, "longest_search": 0, "guessed_hands": 0,
                      "troubles": {}, **result})
    game(0, "aarya", won=True, ranked=True, rating_change=10)
    game(1, "aarya", won=False, ranked=True, rating_change=-14.5)
    game(2, "aarya", won=False, ranked=False, rating_change=None)
    game(3, "aarya", won=None, ranked=None, rating_change=None)
    game(4, "aarya")                    # begun, no result
    game(5, None, won=True)             # a guest's, saved before there were accounts
    game(6, "zoe", won=True, ranked=True, rating_change=3)
    text = L.summarize(tmp_path)
    lo, hi = H.wilson(1, 5)
    assert "account aarya: 5 games started, 1 won, 2 lost, 2 without a result" in text
    assert f"won 20.0% of all started, Wilson 95% [{100 * lo:.1f}, {100 * hi:.1f}]" in text
    assert "marked ranked by the site: 2, not ranked: 1, not said: 2" in text
    assert "rating change -4.5 over 2 games; not given for 3" in text
    assert "account zoe: 1 games started, 1 won" in text and "\np\n  1 games, 1 won" in text
    assert "p  [account aarya]" in text and "1 started without a result yet" in text
    with pytest.raises(L.Stuck):        # one record is one player's
        L.Record(tmp_path, "g5", "aarya")


def test_guest_and_account_games_share_the_permission(account):
    s = account(permission={**RANKED, "max_games": 2})
    r = L.Record(s.live, "guest-game")
    os.utime(r.dir / "game.json", (1, 1))       # long over
    assert s.play(5) == 0 and s.posts() == 1 and "2 games are used up" in s.said
