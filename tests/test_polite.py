"""Tests for the polite web requests shared by the archive and Wikimedia Commons
(T7h6). Each test gives its own `fetch` and `wait`, so none touches the network or
sleeps."""

import json
from urllib.error import HTTPError

import pytest

from practice_engine import polite
from practice_engine.polite import USER_AGENT, Polite


class Down(Exception):
    """Stands in for a site's own "did not answer" error."""


def busy(url: str, code: int = 429, retry_after: str | None = None) -> HTTPError:
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    return HTTPError(url, code, "Busy", headers, None)


def replies(*outcomes):
    """A fetch that gives each outcome in turn: bytes are returned, errors raised."""
    left = list(outcomes)
    asked: list[str] = []

    def fetch(url: str) -> bytes:
        asked.append(url)
        outcome = left.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    fetch.asked = asked
    return fetch


def test_the_real_web_is_paced_between_requests(monkeypatch) -> None:
    waits: list[float] = []
    web = Polite("Test site", Down, wait=waits.append)
    monkeypatch.setattr(web, "fetch", replies(b"a", b"b"))

    assert web.get("https://example.org/1") == b"a"
    assert web.get("https://example.org/2") == b"b"
    assert len(waits) == 1 and 0 < waits[0] <= polite.PAUSE_SECONDS


def test_a_test_fetch_is_not_paced() -> None:
    waits: list[float] = []
    web = Polite("Test site", Down, fetch=replies(b"a", b"b"), wait=waits.append)

    web.get("https://example.org/1")
    web.get("https://example.org/2")
    assert waits == []


def test_slow_down_waits_as_asked_and_tries_again() -> None:
    waits: list[float] = []
    fetch = replies(busy("u", 429, "2"), b"ok")

    assert Polite("Test site", Down, fetch=fetch, wait=waits.append).get("u") == b"ok"
    assert waits == [2.0] and len(fetch.asked) == 2


def test_a_very_long_wait_asked_for_is_cut_short() -> None:
    waits: list[float] = []
    fetch = replies(busy("u", 429, "3600"), b"ok")

    Polite("Test site", Down, fetch=fetch, wait=waits.append).get("u")
    assert waits == [polite.LONGEST_WAIT]


def test_a_site_that_is_down_for_a_moment_is_tried_again() -> None:
    waits: list[float] = []
    fetch = replies(busy("u", 503), b"ok")

    assert Polite("Test site", Down, fetch=fetch, wait=waits.append).get("u") == b"ok"
    assert waits == [polite.SLOW_DOWN_WAITS[0]]


def test_always_busy_ends_in_a_plain_slow_down_error() -> None:
    fetch = replies(*[busy("u") for _ in range(len(polite.SLOW_DOWN_WAITS) + 1)])

    with pytest.raises(Down, match="Test site asked us to slow down"):
        Polite("Test site", Down, fetch=fetch, wait=lambda s: None).get("u")


def test_other_web_errors_are_a_plain_error_at_once() -> None:
    fetch = replies(busy("u", 404))

    with pytest.raises(Down, match="Test site did not answer"):
        Polite("Test site", Down, fetch=fetch, wait=lambda s: None).get("u")
    assert len(fetch.asked) == 1


def test_a_busy_reply_inside_the_json_is_waited_out_like_a_slow_down() -> None:
    too_busy = json.dumps(
        {"error": {"code": "cirrussearch-too-busy-error", "info": "Search is too busy."}}
    ).encode()
    waits: list[float] = []
    fetch = replies(too_busy, b'{"query": {}}')

    reply = Polite("Test site", Down, fetch=fetch, wait=waits.append).get_json("u")
    assert reply == {"query": {}}
    assert waits == [polite.SLOW_DOWN_WAITS[0]]

    always = replies(*[too_busy] * (len(polite.SLOW_DOWN_WAITS) + 1))
    with pytest.raises(Down, match="slow down"):
        Polite("Test site", Down, fetch=always, wait=lambda s: None).get_json("u")


def test_any_other_error_in_the_json_goes_back_to_the_caller() -> None:
    missing = {"error": {"code": "missingtitle", "info": "No such page."}}
    fetch = replies(json.dumps(missing).encode())

    assert Polite("Test site", Down, fetch=fetch).get_json("u") == missing


def test_a_reply_that_is_not_json_is_a_plain_error() -> None:
    with pytest.raises(Down, match="Test site did not answer"):
        Polite("Test site", Down, fetch=replies(b"<html>oops</html>")).get_json("u")


def test_requests_name_the_program_and_never_a_person(monkeypatch) -> None:
    sent = {}

    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *rest):
            return False

        def read(self):
            return b"ok"

    def fake_urlopen(request, timeout):
        sent["agent"] = request.get_header("User-agent")
        return Answer()

    monkeypatch.setattr(polite, "urlopen", fake_urlopen)
    assert polite.web_fetch("https://example.org") == b"ok"
    assert sent["agent"] == USER_AGENT
    assert "@" not in USER_AGENT
