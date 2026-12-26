"""The signed-in session of tools/ladder.py --account: where it comes from, where it may go, and what
is taken out of the site's answers before anything else sees them.

The user signs in themself, in their own browser, and puts the session in a private file. Nothing here
asks for a password, opens a sign-in page, creates an account or looks into a browser.
- SessionFile: the file -> a Credential. Refuses a file others can use, or one that git would add.
- Credential: the request headers that carry the session. METHODS maps the file's "method" to one; a
  way to authenticate that the site prescribes goes there.
- AccountTransport: https to the one host, no redirect ever followed; its answers carry neither the
  session nor personal fields (clean), and its errors neither.
"""
from __future__ import annotations

import email.utils
import json
import math
import os
import re
import stat
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SITE = "https://catan.dcog.com"
HOST = SITE.removeprefix("https://")
SESSION_FILE = Path.home() / ".catan-ladder" / "session.json"      # outside the repository
GONE = "[removed]"
SHORTEST = 8            # a shorter secret could not be told from ordinary text when it is removed


class Refused(PermissionError):
    """Live play is not allowed."""


class Stuck(RuntimeError):
    """The client cannot go on; the game may still be running on the site."""


class SignedOut(Stuck):
    """The session is not, or no longer, that of the account."""


# ---- what is taken out of the site's answers ----------------------------------------------------

EMAIL = re.compile(r"[^\s@\"'<>(),;:]+@[^\s@\"'<>(),;:]+\.[A-Za-z]{2,}")
PRIVATE = frozenset("""email mail phone name address avatar picture photo image token secret session cookie
csrf xsrf password auth oauth jwt provider birthday birthdate dob ip handle twitter bio locale location
country customer billing payment credential credentials""".split())
PEOPLE = frozenset("user account profile viewer owner member".split())
RATING = frozenset("ranked rank rating elo provisional".split())


def words(key: str) -> list[str]:
    """ratingDelta, rating_delta -> [rating, delta]"""
    key = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(key))
    return re.sub(r"[_\-]", " ", key).lower().split()


def clean(x, scrub=lambda s: s):
    """x without personal fields: of a user only the username and rating fields stay; any other
    field with a private name goes, and so does every e-mail address. scrub is applied to all text."""
    if isinstance(x, str):
        return EMAIL.sub(GONE, scrub(x))
    if isinstance(x, list):
        return [clean(v, scrub) for v in x]
    if not isinstance(x, dict):
        return x
    out = {}
    for k, v in x.items():
        w = words(k)
        if v is None or isinstance(v, bool):
            pass
        elif w and w[-1] in PEOPLE:
            if isinstance(v, dict):
                v = {a: clean(b, scrub) for a, b in v.items()
                     if a == "username" or RATING & set(words(a))}
            elif not isinstance(v, int):        # a number is a seat
                v = GONE
        elif k == "board" and isinstance(v, dict):      # tiles and pieces: "token" may be a number tile
            v = {a: clean(b, scrub) for a, b in v.items()}
        elif PRIVATE & set(w) or w[-1:] == ["id"] and PEOPLE & set(w):
            v = GONE
        else:
            v = clean(v, scrub)
        out[clean(k, scrub)] = v
    return out


# ---- the session --------------------------------------------------------------------------------

NAME = re.compile(r"[A-Za-z0-9!#$%&'*+.^_`|~\-]+")
COOKIE_VALUE = re.compile(r"[\x21\x23-\x2b\x2d-\x3a\x3c-\x5b\x5d-\x7e]+")
RESERVED = frozenset("""host user-agent accept content-type content-length connection transfer-encoding
x-catan-visit cookie""".split())


def _secret(text, form: re.Pattern, what: str) -> str:
    """text, checked without ever repeating it."""
    if not isinstance(text, str) or "<" in text or not form.fullmatch(text):
        raise Refused(f"the session file's {what} is missing, still a placeholder, or has characters "
                      "that cannot be sent")
    if len(text) < SHORTEST:
        raise Refused(f"the session file's {what} is too short for a session: put in only what "
                      "signs you in")
    return text


class Credential:
    """What proves to the site who we are. Its text is known here only; repr and str do not show it."""

    keys: frozenset = frozenset()       # of the session file, besides site, account and method

    def __init__(self):
        self._secrets: set[str] = set()
        self.ended = False              # the site has ended the session

    def __repr__(self):
        return f"<{type(self).__name__}>"

    def hide(self, text: str):
        for form in (text, urllib.parse.unquote(text), urllib.parse.quote(text, safe="")):
            if len(form) >= SHORTEST:
                self._secrets.add(form)

    def scrub(self, text: str) -> str:
        for s in sorted(self._secrets, key=len, reverse=True):
            text = text.replace(s, GONE)
        return text

    def headers(self) -> dict[str, str]:
        raise NotImplementedError

    def answered(self, set_cookies: list[str]) -> bool:
        """Takes in the answer's Set-Cookie lines; True if the session file is out of date."""
        return False

    def fields(self) -> dict:
        """The session file's fields of this method, as they are now."""
        raise NotImplementedError


class CookieCredential(Credential):
    """{"method": "cookie", "cookies": {"<name>": "<value>"}}: the browser's session cookie. The site
    may renew it with Set-Cookie; the file is kept up to date, or a later start would be signed out."""

    keys = frozenset({"cookies"})

    def __init__(self, d: dict):
        super().__init__()
        cookies = d.get("cookies")
        if not isinstance(cookies, dict) or not cookies or not all(NAME.fullmatch(k) for k in cookies):
            raise Refused('the session file needs "cookies": {"<name>": "<value>"}')
        self._mine = {k: _secret(v, COOKIE_VALUE, "cookie value") for k, v in cookies.items()}
        self._others: dict[str, str] = {}       # set by the site meanwhile: sent back, not stored
        for v in cookies.values():
            self.hide(v)

    def headers(self):
        return {"Cookie": "; ".join(f"{k}={v}" for k, v in {**self._others, **self._mine}.items())}

    def answered(self, set_cookies):
        before = dict(self._mine)
        now = {**self._others, **before}
        for line in set_cookies:
            first, *rest = line.split(";")
            name, _, value = (x.strip() for x in first.partition("="))
            at = {k.strip().lower(): v.strip() for k, _, v in (r.partition("=") for r in rest)}
            if self._over(at) or not COOKIE_VALUE.fullmatch(value):
                now.pop(name, None)
            elif NAME.fullmatch(name):
                now[name] = value
                self.hide(value)
        self.ended = not before.keys() <= now.keys()
        if not self.ended:
            self._mine = {k: now[k] for k in before}
        self._others = {k: v for k, v in now.items() if k not in before}
        return self._mine != before

    @staticmethod
    def _over(at: dict) -> bool:
        try:
            if "max-age" in at:
                return int(at["max-age"]) <= 0
            return "expires" in at and \
                email.utils.parsedate_to_datetime(at["expires"]).timestamp() <= time.time()
        except (ValueError, TypeError):
            return False

    def fields(self):
        return {"cookies": self._mine}


class HeaderCredential(Credential):
    """{"method": "header", "header": "<name>", "value": "<all of it>"}: for a token, if the site
    gives one out. The header's name and form are the site's to say; none is known today."""

    keys = frozenset({"header", "value"})

    def __init__(self, d: dict):
        super().__init__()
        name = d.get("header")
        if not isinstance(name, str) or not NAME.fullmatch(name) or name.lower() in RESERVED:
            raise Refused('the session file\'s "header" is not a header name it may set')
        self._name = name
        self._value = _secret(d.get("value"), re.compile(r"[\x20-\x7e]+"), "header value")
        for part in (self._value, *self._value.split()):
            self.hide(part)

    def headers(self):
        return {self._name: self._value}

    def fields(self):
        return {"header": self._name, "value": self._value}


METHODS = {"cookie": CookieCredential, "header": HeaderCredential}


def check_account(name: str) -> str:
    if not isinstance(name, str) or not name.isprintable() or name != name.strip() or \
            not 1 <= len(name) <= 64 or "@" in name or "<" in name:
        raise Refused("the account must be given by its username on the site (not an e-mail address)")
    return name


def check_place(path: Path):
    """Refuses a path in a git working tree unless git ignores it (a tracked file is not ignored)."""
    path = path.parent.resolve() / path.name
    if not any((d / ".git").exists() for d in path.parents):
        return
    here = next(d for d in path.parents if d.is_dir())
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    for p in (path, path.with_name(path.name + ".tmp")):
        try:
            code = subprocess.run(["git", "-C", str(here), "check-ignore", "-q", "--", str(p)],
                                  env=env, capture_output=True).returncode
        except OSError:
            code = -1
        if code != 0:
            raise Refused(f"the session file {path} is inside a git repository that does not ignore "
                          f"it; keep it outside, e.g. {SESSION_FILE}")


class SessionFile:
    """The private file with the session: read once, and rewritten only when the site renews it."""

    def __init__(self, path: Path, account: str):
        self.path, self.account = Path(path), check_account(account)
        check_place(self.path)
        self._text = self._read()
        try:
            d = json.loads(self._text)
        except ValueError:
            d = None        # the error would hold the text
        if not isinstance(d, dict):
            raise Refused(f"the session file {self.path} is not a JSON object")
        if d.get("site") != HOST:
            raise Refused(f'the session file must say "site": "{HOST}"')
        if d.get("account") != account:
            raise Refused(f"the session file is not for account {account!r}")
        method = METHODS.get(d["method"]) if isinstance(d.get("method"), str) else None
        if method is None:
            raise Refused(f'the session file\'s "method" must be one of {", ".join(METHODS)}')
        if d.keys() != {"site", "account", "method"} | method.keys:
            raise Refused("the session file must have exactly the keys site, account, method, "
                          f"{', '.join(sorted(method.keys))}")
        self._method, self.credential = d["method"], method(d)

    def _read(self) -> bytes:
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            raise Refused(f"no session file at {self.path}") from None
        except OSError as e:
            raise Refused(f"cannot open the session file {self.path} (a link is refused): "
                          f"{e.strerror}") from None
        try:
            s = os.fstat(fd)
            if not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid():
                raise Refused(f"the session file {self.path} is not a regular file of yours")
            if s.st_mode & 0o177:
                raise Refused(f"the session file {self.path} must have mode 600. If someone else could "
                              "have read it, sign out on the site and sign in again first")
            return os.read(fd, 1 << 16)
        finally:
            os.close(fd)

    def save(self) -> bool:
        """Stores the renewed session, unless the user has changed or removed the file meanwhile."""
        try:
            if self._read() != self._text:
                return False
            text = json.dumps({"site": HOST, "account": self.account, "method": self._method,
                               **self.credential.fields()}, indent=1).encode()
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.unlink(missing_ok=True)
            with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                f.write(text)
            tmp.replace(self.path)
        except OSError:     # Refused is one
            return False
        self._text = text
        return True


# ---- the connection -----------------------------------------------------------------------------

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None         # the 3xx itself is the answer


def make_opener(https: urllib.request.HTTPSHandler | None = None):
    """No redirects, and no proxy from the environment. Tests give their own https handler."""
    return urllib.request.build_opener(NoRedirect, urllib.request.ProxyHandler({}),
                                       https or urllib.request.HTTPSHandler())


class AccountTransport:
    """A DcogClient transport for a signed-in session. Built by ladder.live_transport only."""

    def __init__(self, session: SessionFile, error: type[Exception], log=print):
        self.session, self.error, self.log = session, error, log
        self.credential = session.credential
        self.opener = make_opener()

    def request(self, method, path, body, headers, timeout):
        cred, url = self.credential, SITE + path
        to = urllib.parse.urlsplit(url)
        if (to.scheme, to.netloc) != ("https", HOST):
            raise PermissionError("the session is only ever sent to " + SITE)
        if cred.ended:
            raise SignedOut(f"the site has ended the session of account {self.session.account!r}")
        req = urllib.request.Request(url, None if body is None else json.dumps(body).encode(),
                                     headers, method=method)
        for k, v in cred.headers().items():
            req.add_unredirected_header(k, v)
        failed = None
        try:
            try:
                with self.opener.open(req, timeout=timeout) as r:
                    status, raw, got = r.status, r.read(), r.headers
            except urllib.error.HTTPError as r:
                with r:
                    status, raw, got = r.code, r.read(), r.headers
        except Exception as e:      # http.client's errors may quote what was sent
            failed = clean(f"{type(e).__name__}: {e}", cred.scrub)
        if failed is not None:      # raised here so that it does not carry the original along
            raise self.error(failed)
        if cred.answered(got.get_all("Set-Cookie") or []) and not self.session.save():
            self.log("WARNING: the site renewed the session, but the session file was not updated (it "
                     "was changed or removed, or cannot be written). The next start may be signed out.")
        try:
            data = json.loads(raw) if raw else None
        except ValueError:
            data = None
        wait = got.get("Retry-After")
        return status, clean(data, cred.scrub), {} if wait is None else {"Retry-After": wait}


# ---- what the site says about the ranking ---------------------------------------------------------

def ranking(match: dict) -> dict:
    """ranked: the result's rankedEligible (None if absent); rating_change: its ratingDelta (None if
    absent or not a number); credited_to: its username; ranking_fields: every field about it."""
    res = match.get("result")
    res = res if isinstance(res, dict) else {}
    ranked, delta, name = (res.get(k) for k in ("rankedEligible", "ratingDelta", "username"))
    number = isinstance(delta, (int, float)) and not isinstance(delta, bool) and math.isfinite(delta)
    return {"ranked": ranked if isinstance(ranked, bool) else None,
            "rating_change": delta if number else None,
            "credited_to": name if isinstance(name, str) else None,
            "ranking_fields": {k: v for d in (match, res) for k, v in d.items()
                               if k == "claimed" or RATING & set(words(k))}}
