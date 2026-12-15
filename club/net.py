"""Small HTTP client for the pollers (stdlib only). Errors never include headers or keys."""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.parse
import urllib.request


class NetError(Exception):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


_SAFE_ON_REDIRECT = {"user-agent", "accept"}


class _SameHostRedirect(urllib.request.HTTPRedirectHandler):
    """urllib copies every request header to the redirect target, API keys included.
    Keep the keys only when the redirect stays on the same scheme, host and port."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is None:
            return None
        old_u, new_u = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(new.full_url)
        if (old_u.scheme, old_u.netloc) != (new_u.scheme, new_u.netloc):
            for k in list(new.headers):
                if k.lower() not in _SAFE_ON_REDIRECT:
                    del new.headers[k]
        return new


_opener = urllib.request.build_opener(_SameHostRedirect)


def get(url: str, headers: dict | None = None, timeout: float = 8) -> tuple[int, bytes, float]:
    """Returns (status, body, milliseconds). Raises NetError only when the server can't be reached."""
    req = urllib.request.Request(url, headers={"User-Agent": "agent-club/0.1", **(headers or {})})
    t0 = time.monotonic()
    try:
        with _opener.open(req, timeout=timeout) as resp:
            return resp.status, resp.read(5_000_000), (time.monotonic() - t0) * 1000
    except urllib.error.HTTPError as e:
        body = e.read(100_000) if e.fp else b""
        return e.code, body, (time.monotonic() - t0) * 1000
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        reason = getattr(e, "reason", e)
        text = str(reason)
        if isinstance(reason, ConnectionRefusedError) or "10061" in text or "refused" in text.lower():
            text = "nothing is listening there; is it running?"
        elif "timed out" in text.lower():
            text = "timed out"
        raise NetError(f"can't reach {_host(url)}: {text[:80]}") from None


def get_json(url: str, headers: dict | None = None, timeout: float = 8):
    status, body, _ = get(url, headers, timeout)
    if status == 401 or status == 403:
        raise NetError(f"{_host(url)} rejected the key (HTTP {status})", status)
    if status >= 400:
        raise NetError(f"{_host(url)} answered HTTP {status}", status)
    try:
        return json.loads(body or b"null")
    except ValueError:
        raise NetError(f"{_host(url)} didn't return JSON", status) from None


def basic_auth(user: str, password: str) -> str:
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


def _host(url: str) -> str:
    return urllib.parse.urlparse(url).netloc or url
