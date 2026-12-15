"""Checks for reading the Wikisource archive (archive.py). No test touches the network:
each gives the reader a stand-in `fetch` that answers from canned replies."""

import json
from urllib.parse import parse_qs, urlparse

import pytest

from practice_engine.archive import ArchiveUnavailable, Wikisource, page_from_parse

# A page shaped like a real Wikisource page (2026-12-15): a header with title, year and
# author, a hidden notes block, the text in paragraphs, and a footnote mark.
PAGE_HTML = (
    '<div class="mw-parser-output"><div class="ws-noexport"><style>.x{}</style></div>'
    '<div class="wst-header"><span class="wst-header-title-text">A Letter on Liberty</span>'
    ' (<span class="wst-header-year-text">1791</span>)'
    '<span class="contributor-text">by&#160;<span class="fn">'
    '<a href="/wiki/Author:Jane_Doe" title="Author:Jane Doe">Jane Doe</a></span></span>'
    '<div class="wst-header-notes">Notes about the edition.</div></div>'
    "<p>February 15, 1791.</p>"
    '<p>Liberty is the first object of a free people.<sup class="reference">[1]</sup> It is'
    " kept by law,"
    " and lost by neglect.</p>"
    "<p>Every citizen owes a share of watchfulness; no officer can owe it for him.</p>"
    '<div class="references">1. A footnote.</div></div>'
)


def parse_reply(html: str = PAGE_HTML, categories=("PD-old", "1791_works")) -> dict:
    return {
        "parse": {
            "title": "A Letter on Liberty",
            "text": html,
            "categories": [{"category": c} for c in categories],
        }
    }


def test_a_page_gives_its_paragraphs_author_year_and_licence() -> None:
    page = page_from_parse(parse_reply())

    assert page.title == "A Letter on Liberty"
    assert page.author == "Jane Doe"
    assert page.year == 1791
    assert page.public_domain is True
    assert page.url == "https://en.wikisource.org/wiki/A_Letter_on_Liberty"
    # The header, notes and footnotes are not part of the text; the footnote mark goes.
    assert page.paragraphs == [
        "February 15, 1791.",
        "Liberty is the first object of a free people. It is kept by law, and lost by neglect.",
        "Every citizen owes a share of watchfulness; no officer can owe it for him.",
    ]


def test_a_page_without_a_public_domain_licence_says_so() -> None:
    page = page_from_parse(parse_reply(categories=("1991_works",)))
    assert page.public_domain is False


def test_the_year_falls_back_to_the_works_category() -> None:
    html = PAGE_HTML.replace('<span class="wst-header-year-text">1791</span>', "")
    assert page_from_parse(parse_reply(html)).year == 1791


def fake_fetch(replies: dict):
    """A fetch that answers by the request's `action`, and records each request."""
    asked = []

    def fetch(url: str) -> bytes:
        query = {key: values[0] for key, values in parse_qs(urlparse(url).query).items()}
        asked.append(query)
        return json.dumps(replies[query["action"]]).encode()

    fetch.asked = asked
    return fetch


def test_search_gives_page_titles_and_read_gives_the_page() -> None:
    fetch = fake_fetch(
        {
            "query": {"query": {"search": [{"title": "A Letter on Liberty"}, {"title": "B"}]}},
            "parse": parse_reply(),
        }
    )
    archive = Wikisource(fetch=fetch)

    assert archive.search("letter liberty 1791", limit=2) == ["A Letter on Liberty", "B"]
    assert archive.read("A Letter on Liberty").author == "Jane Doe"
    assert fetch.asked[0]["srsearch"] == "letter liberty 1791"
    assert fetch.asked[0]["srlimit"] == "2"
    assert fetch.asked[1]["page"] == "A Letter on Liberty"


def test_an_archive_that_does_not_answer_is_a_plain_error() -> None:
    def down(url: str) -> bytes:
        raise OSError("no network")

    with pytest.raises(ArchiveUnavailable, match="Wikisource"):
        Wikisource(fetch=down).search("anything")


def test_a_missing_page_is_a_plain_error() -> None:
    fetch = fake_fetch({"parse": {"error": {"code": "missingtitle", "info": "No such page."}}})
    with pytest.raises(ArchiveUnavailable, match="No such page"):
        Wikisource(fetch=fetch).read("Nothing here")


def test_a_chapter_takes_its_books_licence_year_and_author() -> None:
    # Wikisource files the licence on a book's main page, not on each chapter.
    chapter_html = "<p>" + "The mill bell rang at five. " * 5 + "</p>"
    replies = {
        "Big Book/Chapter 1": parse_reply(chapter_html, categories=()),
        "Big Book": parse_reply(categories=("PD-old", "1892_works")),
    }

    def fetch(url: str) -> bytes:
        query = {key: values[0] for key, values in parse_qs(urlparse(url).query).items()}
        reply = replies[query["page"]]
        return json.dumps(reply | {"parse": reply["parse"] | {"title": query["page"]}}).encode()

    page = Wikisource(fetch=fetch, wait=lambda seconds: None).read("Big Book/Chapter 1")

    assert page.public_domain is True and page.year == 1791 and page.author == "Jane Doe"
    assert page.paragraphs[0].startswith("The mill bell rang")


def test_when_asked_to_slow_down_it_waits_and_tries_again() -> None:
    from urllib.error import HTTPError

    waits, calls = [], []

    def fetch(url: str) -> bytes:
        calls.append(url)
        if len(calls) < 3:
            raise HTTPError(url, 429, "Too Many Requests", {"Retry-After": "2"}, None)
        return json.dumps({"query": {"search": [{"title": "A"}]}}).encode()

    archive = Wikisource(fetch=fetch, wait=waits.append)
    assert archive.search("anything") == ["A"]
    assert len(calls) == 3 and 2.0 in waits

    def always_busy(url: str) -> bytes:
        raise HTTPError(url, 429, "Too Many Requests", {}, None)

    with pytest.raises(ArchiveUnavailable, match="slow down"):
        Wikisource(fetch=always_busy, wait=lambda s: None).search("anything")


def test_a_poems_line_numbers_are_not_part_of_its_words() -> None:
    html = (
        "<p>New laws to hang the rogues that roared for bread;"
        '<span class="wst-pline wst-pline-r">161</span><br />'
        "New coins to follow those that fled;</p>"
    )
    assert page_from_parse(parse_reply(html)).paragraphs == [
        "New laws to hang the rogues that roared for bread;",
        "New coins to follow those that fled;",
    ]


# Found in review, 2026-12-15: the words must stay exactly as printed.


def test_old_abbreviations_keep_their_raised_letters() -> None:
    html = "<p>I rec<sup>d</sup> y<sup>r</sup> letter of the 4<sup>th</sup>.</p>"
    assert page_from_parse(parse_reply(html)).paragraphs == ["I recd yr letter of the 4th."]


def test_a_line_break_in_the_page_source_does_not_split_a_paragraph() -> None:
    html = "<p>We the People of the United States,\nin Order to form a more perfect Union.</p>"
    assert page_from_parse(parse_reply(html)).paragraphs == [
        "We the People of the United States, in Order to form a more perfect Union."
    ]


def test_spaced_punctuation_is_kept_as_printed() -> None:
    html = "<p>He wrote . . . and stopped ; then went on.</p>"
    assert page_from_parse(parse_reply(html)).paragraphs == [
        "He wrote . . . and stopped ; then went on."
    ]


def test_only_a_public_domain_category_counts() -> None:
    assert page_from_parse(parse_reply(categories=("PDF_scans",))).public_domain is False
    assert page_from_parse(parse_reply(categories=("PD-US",))).public_domain is True


def test_a_chapter_with_its_own_licence_does_not_take_the_books() -> None:
    # A modern introduction inside an old book can be under a licence of its own.
    replies = {
        "Big Book/Introduction": parse_reply(categories=("CC-BY-SA-4.0",)),
        "Big Book": parse_reply(categories=("PD-old", "1892_works")),
    }

    def fetch(url: str) -> bytes:
        query = {key: values[0] for key, values in parse_qs(urlparse(url).query).items()}
        return json.dumps(replies[query["page"]]).encode()

    page = Wikisource(fetch=fetch, wait=lambda s: None).read("Big Book/Introduction")
    assert page.public_domain is False


def test_a_very_long_wait_asked_for_is_cut_short() -> None:
    from urllib.error import HTTPError

    waits, calls = [], []

    def fetch(url: str) -> bytes:
        calls.append(url)
        if len(calls) == 1:
            raise HTTPError(url, 429, "Too Many Requests", {"Retry-After": "3600"}, None)
        return json.dumps({"query": {"search": []}}).encode()

    Wikisource(fetch=fetch, wait=waits.append).search("anything")
    assert max(waits) <= 60
