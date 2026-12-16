"""Polite requests to the free public sites the engine reads (decided 2026-12-16).

Wikisource (archive.py) and Wikimedia Commons (commons.py) are run by volunteers and
ask programs to go slowly. Both read the web through one Polite, so both behave the
same way:

- each request names the program in a plain client name, and nothing about the user;
- requests to the real web are at least PAUSE_SECONDS apart;
- when a site says it is busy (web error 429 or 503, or a "too busy" answer inside
  its reply), wait as it asks (or SLOW_DOWN_WAITS) and try again, then give up with
  a plain "slow down" sentence.

- Polite(name, unavailable, fetch=None, wait=None): `name` is the site's name for
  messages, and `unavailable` the error each site's own file raises. `fetch` gets a
  web address's bytes and `wait` sleeps; tests pass their own, so no test touches the
  network or waits.
- get(url): the bytes at `url`. get_json(url): the reply read as JSON.
"""

import json
import time
from collections.abc import Callable
from urllib.error import HTTPError
from urllib.request import Request, urlopen

USER_AGENT = "practice-engine/0.1 (educational project)"
TIMEOUT_SECONDS = 20
# Wikisource said "Too Many Requests" after a quick burst (real run, 2026-12-15). Wait
# this long between requests, and when told to slow down, wait as asked (or these many
# seconds) and try again.
PAUSE_SECONDS = 1.0
SLOW_DOWN_WAITS = (5, 15, 30)
LONGEST_WAIT = 60  # a longer wait asked for is cut to this
# Answers that mean "busy, try later" though the web request itself worked. Commons'
# search often says "too busy" (real runs, 2026-12-16).
BUSY_CODES = ("cirrussearch-too-busy-error", "ratelimited", "maxlag")


def web_fetch(url: str) -> bytes:
    """The bytes at `url`, asked for under the program's plain client name."""
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310 (a fixed https address)
        return response.read()


class _Busy(Exception):
    """The site answered, but said it is too busy (see BUSY_CODES)."""


class Polite:
    """One site's requests: paced, and retried when the site is busy."""

    def __init__(
        self,
        name: str,
        unavailable: type[Exception],
        fetch: Callable[[str], bytes] | None = None,
        wait: Callable[[float], None] | None = None,
    ) -> None:
        self.name = name
        self.unavailable = unavailable
        self.fetch = fetch or web_fetch
        self.wait = wait or time.sleep
        # Only the real web is paced; a test's fetch answers at once.
        self.pause = PAUSE_SECONDS if fetch is None else 0.0
        self._last = 0.0

    def get(self, url: str) -> bytes:
        """The bytes at `url`."""
        return self._polite(url, lambda data: data)

    def get_json(self, url: str) -> dict:
        """The reply at `url` read as JSON. A "too busy" answer is waited out like a
        slow-down; any other error in the reply goes back to the caller to explain."""
        return self._polite(url, self._read_json)

    def _read_json(self, data: bytes) -> dict:
        try:
            reply = json.loads(data)
        except ValueError as error:
            raise self.unavailable(f"{self.name} did not answer: {error}") from error
        if not isinstance(reply, dict):
            raise self.unavailable(f"{self.name} did not answer in the expected shape.")
        error = reply.get("error")
        if isinstance(error, dict) and error.get("code") in BUSY_CODES:
            raise _Busy(str(error.get("info", "")))
        return reply

    def _polite(self, url: str, read: Callable[[bytes], object]):
        for slow_down in (*SLOW_DOWN_WAITS, None):  # None: the last try, with no retry after it
            gap = self.pause - (time.monotonic() - self._last)
            if gap > 0:
                self.wait(gap)
            self._last = time.monotonic()
            try:
                return read(self.fetch(url))
            except HTTPError as error:
                if error.code not in (429, 503):
                    raise self.unavailable(f"{self.name} did not answer: {error}") from error
                asked = str((error.headers or {}).get("Retry-After") or "")
                problem: Exception = error
            except _Busy as error:
                asked, problem = "", error
            except OSError as error:
                raise self.unavailable(f"{self.name} did not answer: {error}") from error
            if slow_down is None:
                raise self.unavailable(
                    f"{self.name} asked us to slow down; try again in a few minutes."
                ) from problem
            self.wait(min(float(asked), LONGEST_WAIT) if asked.isdigit() else slow_down)
        raise AssertionError("unreachable")
