"""Read real documents from Wikisource, a free public-domain library (decided 2026-12-15).

Problems in a subject like history are built around real sources (PRD decision 18).
The engine finds them itself for any lesson (find_sources.py): the AI names documents
that fit, and this file searches the archive and reads the pages, so a source's words
always come from the archive, never from the AI.

- Wikisource(fetch=None, wait=None): the archive. `search(query, limit)` gives page
  titles; `read(title)` gives an ArchivePage. `fetch` gets a web address's bytes and
  `wait` sleeps; tests pass their own, so no test touches the network or waits.
- page_from_parse(reply): an ArchivePage from the archive's answer for one page.

The licence is read from the page itself: Wikisource files every page under its
copyright status, and only a page filed as public domain ("PD-...") counts. A chapter
("Book/Chapter 1") is filed under its book, so it takes the book's licence, and its
year and author if it names none. The year and author come from the page's header,
never from the AI.

Requests are paced and retried the polite way, shared with Wikimedia Commons
(polite.py), and send a plain client name and nothing about the user.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser
from urllib.parse import quote, urlencode

# Kept importable from here too: they now live in polite.py, shared with Commons.
from practice_engine.polite import (  # noqa: F401
    LONGEST_WAIT,
    PAUSE_SECONDS,
    SLOW_DOWN_WAITS,
    TIMEOUT_SECONDS,
    USER_AGENT,
    Polite,
)

API = "https://en.wikisource.org/w/api.php"
PAGE_URL = "https://en.wikisource.org/wiki/"

# Parts of a page that are not the document's own words: the header (title, author,
# notes), edit links, page numbers, footnotes and their marks, section headings, the
# licence box, and hidden blocks.
_SKIP_CLASSES = (
    "ws-noexport",
    "wst-header",
    "mw-editsection",
    "pagenum",
    "reference",
    "references",
    "mw-references",
    "ws-pagenum",
    "licenseContainer",  # the licence box at the end of the page
    "mw-heading",  # section headings such as "Notes"
    "ws-data",
    "wst-pline",  # a poem's line numbers
    "wst-linenum",
)
# Not "sup": old letters raise letters in abbreviations ("recd", "4th"); footnote marks
# are skipped by their class, "reference" (found in review, 2026-12-15).
_SKIP_TAGS = ("style", "script", "table")
# A category saying how a page may be used: public domain, or a licence of its own.
_PUBLIC_DOMAIN = re.compile(r"PD-")
_ANY_LICENCE = re.compile(r"(PD-|CC-|GFDL|Copyright|Non-free)", re.IGNORECASE)
_BLOCK_TAGS = ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "dd", "dt", "blockquote")
_EMPTY_TAGS = ("br", "img", "hr", "wbr", "input", "meta", "link", "source")


class ArchiveUnavailable(Exception):
    """The archive did not answer, or had no such page. The message says so plainly."""


@dataclass
class ArchivePage:
    title: str
    author: str  # "" when the page names none
    year: int | None
    public_domain: bool
    url: str
    paragraphs: list[str] = field(default_factory=list)
    licensed: bool = False  # the page itself is filed under some licence

    @property
    def words(self) -> int:
        return sum(len(paragraph.split()) for paragraph in self.paragraphs)


class _Text(HTMLParser):
    """The page's own words, one paragraph per block, skipping the parts above."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skipping = 0  # how deep inside a skipped part we are

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in _EMPTY_TAGS:
            if tag == "br" and not self.skipping:
                self.parts.append("\n")
            return
        classes = (dict(attrs).get("class") or "").split()
        if self.skipping or tag in _SKIP_TAGS or any(c in _SKIP_CLASSES for c in classes):
            self.skipping += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _EMPTY_TAGS:
            return
        if self.skipping:
            self.skipping -= 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        # A line break in the page's source is only a space: a new paragraph comes
        # from a block tag or <br>, never from how the source was typed.
        if not self.skipping:
            self.parts.append(data.replace("\n", " "))


def _paragraphs(html: str) -> list[str]:
    reader = _Text()
    reader.feed(html)
    text = "".join(reader.parts)
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.split("\n"))
    return [line for line in lines if line]


def _first(pattern: str, html: str) -> str:
    match = re.search(pattern, html)
    return unescape(match.group(1)).strip() if match else ""


def page_from_parse(reply: dict) -> ArchivePage:
    """An ArchivePage from the archive's answer to action=parse for one page."""
    if "error" in reply:
        raise ArchiveUnavailable(f"Wikisource: {reply['error'].get('info', 'no such page')}")
    parsed = reply["parse"]
    html = parsed.get("text", "")
    categories = [item.get("category", "") for item in parsed.get("categories", [])]
    year_text = _first(r'class="wst-header-year-text">\s*(\d{3,4})', html)
    if not year_text:
        works = [c for c in categories if re.fullmatch(r"\d{3,4}_works", c)]
        year_text = works[0].split("_")[0] if works else ""
    author = _first(r'class="fn"><a [^>]*>([^<]+)</a>', html)
    title = parsed["title"]
    return ArchivePage(
        title=title,
        author=author,
        year=int(year_text) if year_text else None,
        public_domain=any(_PUBLIC_DOMAIN.match(c) for c in categories),
        licensed=any(_ANY_LICENCE.match(c) for c in categories),
        url=PAGE_URL + quote(title.replace(" ", "_")),
        paragraphs=_paragraphs(html),
    )


class Wikisource:
    """The English Wikisource library, read through its public web API."""

    def __init__(
        self,
        fetch: Callable[[str], bytes] | None = None,
        wait: Callable[[float], None] | None = None,
    ) -> None:
        # Paced, and retried when the archive is busy (polite.py).
        self.web = Polite("Wikisource", ArchiveUnavailable, fetch, wait)

    def _ask(self, **params: str) -> dict:
        url = API + "?" + urlencode({**params, "format": "json", "formatversion": "2"})
        return self.web.get_json(url)

    def search(self, query: str, limit: int = 3) -> list[str]:
        """The titles of the pages that best match `query`, best first."""
        reply = self._ask(
            action="query", list="search", srsearch=query, srlimit=str(limit), srnamespace="0"
        )
        return [item["title"] for item in reply.get("query", {}).get("search", [])]

    def read(self, title: str) -> ArchivePage:
        """The page called `title`, with its words, author, year and licence."""
        page = self._read(title)
        if "/" in title and not (page.public_domain and page.year and page.author):
            book = self._read(title.split("/")[0])
            if not page.licensed:  # a part under a licence of its own keeps it
                page.public_domain = book.public_domain
            page.year = page.year or book.year
            page.author = page.author or book.author
        return page

    def _read(self, title: str) -> ArchivePage:
        reply = self._ask(
            action="parse",
            page=title,
            prop="text|categories",
            redirects="1",
            disablelimitreport="1",
            disableeditsection="1",
        )
        return page_from_parse(reply)
