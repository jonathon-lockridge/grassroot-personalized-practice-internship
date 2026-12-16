"""Find real pictures on Wikimedia Commons, a free public library of pictures (decided
2026-12-16).

A lesson in any subject may be easier to learn with a picture beside the words, such
as a map, a diagram, a chart, a painting, a political cartoon or a photo. The engine
finds them itself (find_pictures.py): the AI says what to search for and then looks at
each picture, and this file searches Commons and saves a small copy, so a picture's
credit and licence always come from Commons, never from the AI.

- Commons(fetch=None, wait=None): the library. `search(query, limit)` gives
  CommonsFiles, best first; `download(file)` gives a small copy's bytes. `fetch` gets
  a web address's bytes and `wait` sleeps; tests pass their own, so no test touches
  the network or waits.
- file_from_page(page): a CommonsFile from Commons' answer for one file.
- licence_of(meta): the licence's name and link, or why it is refused.
- plain(html): the words of a piece of HTML, without tags or hidden text.
- image_kind(data): "jpg", "png", "gif" or "webp" from a file's first bytes, or None.
- is_animated(data): True for a GIF with more than one frame (a moving picture).

Only free licences pass: public domain, CC0, CC BY and CC BY-SA. The licence is read
by code from the file's own page; anything else (non-commercial, no changes allowed,
fair use, GFDL alone, or unknown) is refused. A file that is not a picture, such as a
PDF, a video or a sound, is refused too.

Requests are paced and retried the polite way, shared with Wikisource (polite.py),
and send a plain client name and nothing about the user.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urlencode, urlsplit

from practice_engine.models import ALLOWED_LICENCE
from practice_engine.polite import Polite

API = "https://commons.wikimedia.org/w/api.php"
PAGE_URL = "https://commons.wikimedia.org/wiki/"
CREDIT = "Wikimedia Commons"
# Commons makes small copies at standard widths only: 640 was refused (real run,
# 2026-12-16), so step down through these.
WIDTHS = (960, 500, 330)
MAX_BYTES = 200_000  # a saved copy must be smaller than this, so the page loads fast
MIN_WIDTH = 300  # a narrower picture is too small to read (a drawing can be any size)
LONGEST_SIDE_RATIO = 3  # a picture longer and thinner than this is hard to read on a phone
LONGEST_AUTHOR = 150  # a longer credit is too long to show under a picture
LONGEST_DATE = 60  # a longer "date" is a note, not a date
LONGEST_DESCRIPTION = 300
# The kinds of file that are pictures. A drawing (SVG) and a TIFF scan are saved as
# the PNG or JPEG copy Commons makes of them.
IMAGE_MIMES = ("image/jpeg", "image/png", "image/gif", "image/webp", "image/svg+xml", "image/tiff")
# The only places a copy is downloaded from, over https.
DOWNLOAD_HOSTS = ("upload.wikimedia.org", "thumb.wikimedia.org")
# What the file's page says about it, asked for by name.
_META = (
    "ObjectName|ImageDescription|DateTimeOriginal|Artist|Attribution|LicenseShortName|License|"
    "LicenseUrl|UsageTerms|AttributionRequired|Copyrighted|NonFree|Restrictions"
)
# Commons' licence codes that are free: "pd", "cc0", "cc-by-4.0", "cc-by-sa-3.0-de".
_FREE_CODE = re.compile(r"pd|cc0|cc-by(-sa)?-(\d+(\.\d+)?)(-[a-z]+)*")
# A second lock, in case a code is wrong: words that mean the file is not free.
_NOT_FREE_WORDS = re.compile(
    r"\bnc\b|\bnd\b|non-?commercial|no-?deriv|fair use|non-?free", re.IGNORECASE
)
_NO_AUTHOR = ("", "see below", "unknown", "unknown author")
_BLOCK_TAGS = ("p", "div", "br", "li", "ul", "ol", "dd", "dt", "tr", "h1", "h2", "h3", "h4")
_EMPTY_TAGS = (
    "br", "img", "hr", "wbr", "input", "meta", "link", "source",
    "area", "base", "col", "embed", "param", "track",
)  # fmt: skip
# The kinds of file a browser shows as they are; others are saved as a copy Commons makes.
_SHOWN_AS_IS = ("image/jpeg", "image/png", "image/gif", "image/webp")


class CommonsUnavailable(Exception):
    """Commons did not answer, or a picture could not be saved. The message says so plainly."""


@dataclass
class CommonsFile:
    title: str  # like "Benjamin Franklin - Join or Die"
    page_url: str  # the file's page on Commons, the link a credit points to
    url: str  # the original file
    mime: str
    width: int
    height: int
    thumb_url: str  # Commons' copy at the first of WIDTHS (or the original, if narrower)
    author: str  # "Unknown" for a public-domain file that names nobody
    date: str  # "" when the page gives none
    description: str  # the page's own words about it, which may be wrong
    licence: str  # like "CC BY-SA 4.0", named by code from Commons' licence code
    licence_url: str
    refused: str = ""  # why it cannot be used, in plain words; "" when it can
    size: int = 0  # the original file's size in bytes; 0 when not given


class _Words(HTMLParser):
    """The words of a piece of HTML, one line per block, without hidden parts."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        # The tag that started a hidden part, and how many of that same tag are open
        # inside it. Only that tag is counted, so an inner tag left unclosed (a <p>
        # with no </p>) cannot hide everything after the hidden part (review, 2026-12-16).
        self.hidden_tag = ""
        self.depth = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if self.depth:
            self.depth += tag == self.hidden_tag
            return
        if tag in _EMPTY_TAGS:
            if tag == "br":
                self.parts.append("\n")
            return
        style = (dict(attrs).get("style") or "").replace(" ", "").lower()
        if tag in ("script", "style") or "display:none" in style:
            self.hidden_tag, self.depth = tag, 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.depth:
            self.depth -= tag == self.hidden_tag
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.depth:
            self.parts.append(data.replace("\n", " "))


def plain(html: str, between: str = " ") -> str:
    """The words of `html`: tags and hidden text dropped, spaces tidied, and blocks
    (paragraphs, lines) joined by `between`."""
    reader = _Words()
    reader.feed(html or "")
    reader.close()
    lines = (re.sub(r"\s+", " ", line).strip() for line in "".join(reader.parts).split("\n"))
    return between.join(line for line in lines if line)


def image_kind(data: bytes) -> str | None:
    """What kind of picture `data` is, read from its first bytes: "jpg", "png", "gif"
    or "webp". None for anything else, such as an HTML error page."""
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def is_animated(data: bytes) -> bool:
    """True for a GIF with more than one frame: a moving picture, which the AI cannot
    look at and which distracts on a practice page (review, 2026-12-16). The file's
    parts are walked one by one; a broken file counts as moving, so it is not saved."""
    if image_kind(data) != "gif":
        return False
    try:
        at = 13  # after the header and the screen's size
        if data[10] & 0x80:  # a colour table follows
            at += 3 * 2 ** ((data[10] & 0x07) + 1)
        frames = 0
        while data[at] != 0x3B:  # the end of the file
            if data[at] == 0x21:  # an extension: its label, then its blocks
                at += 2
            elif data[at] == 0x2C:  # a frame: where it goes, its colours, then its pixels
                frames += 1
                if frames > 1:
                    return True
                flags = data[at + 9]
                at += 10 + (3 * 2 ** ((flags & 0x07) + 1) if flags & 0x80 else 0) + 1
            else:
                return True
            while data[at]:  # blocks, each led by its length, ended by a zero
                at += data[at] + 1
            at += 1
        return False
    except IndexError:
        return True


def _value(meta: dict, name: str) -> str:
    item = meta.get(name)
    return str(item.get("value", "")) if isinstance(item, dict) else ""


def licence_of(meta: dict) -> tuple[str, str] | str:
    """The licence of a file from its page's details (`extmetadata`): its name and a
    link to it, or a plain reason it is refused. The name is made by code from
    Commons' licence code, never copied from the page."""
    if plain(_value(meta, "NonFree")).lower() in ("true", "1", "yes"):
        return "it is not free to use."
    code = plain(_value(meta, "License")).lower()
    if not code:
        return "its licence is unknown."
    match = _FREE_CODE.fullmatch(code)
    if not match or {"nc", "nd"} & set(code.split("-")):
        return f"its licence ({code}) is not one we may use."
    for name in ("LicenseShortName", "UsageTerms"):
        if _NOT_FREE_WORDS.search(plain(_value(meta, name))):
            return f"its licence ({plain(_value(meta, name))}) is not one we may use."
    given = plain(_value(meta, "LicenseUrl"))
    if given.startswith("http://"):
        given = "https://" + given.removeprefix("http://")
    if code == "pd":
        return "Public domain", "https://creativecommons.org/publicdomain/mark/1.0/"
    if code == "cc0":
        zero = "https://creativecommons.org/publicdomain/zero/"
        return "CC0", given if given.startswith(zero) else zero + "1.0/"
    kind = "by-sa" if match.group(1) else "by"
    version = match.group(2)
    # The page's own link is used only when it is the very licence named, so the link
    # never points at another one (review, 2026-12-16).
    if not given.startswith(f"https://creativecommons.org/licenses/{kind}/{version}/"):
        given = ""
    place = code.split(version, 1)[1].strip("-")
    name = " ".join(["CC", kind.upper(), version, *place.upper().split("-")]).strip()
    built = f"https://creativecommons.org/licenses/{kind}/{version}/" + (
        f"{place}/" if place else ""
    )
    return name, given or built


def _refused_kind(mime: str) -> str:
    """Why a file of this kind is not a picture, or "" when it is one."""
    if mime in IMAGE_MIMES:
        return ""
    if mime == "application/pdf":
        return "it is a PDF, not a picture."
    if "djvu" in mime:
        return "it is a scanned book, not a picture."
    if mime.startswith("video/"):
        return "it is a video, not a picture."
    if mime.startswith("audio/") or mime in ("application/ogg", "audio/midi"):
        return "it is a sound file, not a picture."
    return f"it is a {mime or 'unknown'} file, not a picture."


def file_from_page(page: dict) -> CommonsFile:
    """A CommonsFile from Commons' answer for one file (one of `query.pages`). Code
    fills in `refused` when the file cannot be used: its licence, its kind or its size."""
    raw_title = str(page.get("title", "")).removeprefix("File:")
    infos = page.get("imageinfo") or [{}]
    info = infos[0]
    meta = info.get("extmetadata") or {}
    title = plain(_value(meta, "ObjectName")) or raw_title.rsplit(".", 1)[0]
    page_url = str(info.get("descriptionurl", ""))
    if not page_url.startswith("https://"):
        page_url = PAGE_URL + raw_title.replace(" ", "_")
    width, height = int(info.get("width") or 0), int(info.get("height") or 0)
    mime = str(info.get("mime", ""))
    # The licence's own "attribution=" text, when the maker asked to be credited a
    # certain way, comes before the artist's name (review, 2026-12-16).
    author = plain(_value(meta, "Attribution"), between="; ") or plain(
        _value(meta, "Artist"), between="; "
    )
    date = plain(_value(meta, "DateTimeOriginal"))
    licence = licence_of(meta)
    name, link = licence if isinstance(licence, tuple) else ("", "")

    refused = ""
    if not info:
        refused = "Commons gave no details for it."
    elif isinstance(licence, str):
        refused = licence
    elif not ALLOWED_LICENCE.fullmatch(name):  # a second lock on the name code made
        refused = f"its licence ({name}) is not one we may use."
    elif _refused_kind(mime):
        refused = _refused_kind(mime)
    elif not info.get("thumburl"):
        refused = "Commons gave no small copy of it."
    elif width < MIN_WIDTH and mime != "image/svg+xml":
        refused = "it is too small to read."
    elif width <= 0 or height <= 0 or max(width / height, height / width) > LONGEST_SIDE_RATIO:
        refused = "it is too long and thin to read on a phone."
    elif author.lower().strip(" .") in _NO_AUTHOR and name != "Public domain":
        refused = "it names no author to credit."
    elif len(author) > LONGEST_AUTHOR:
        refused = "its credit is too long to show."
    if name == "Public domain" and author.lower().strip(" .") in _NO_AUTHOR:
        author = "Unknown"

    return CommonsFile(
        title=title,
        page_url=page_url,
        url=str(info.get("url", "")),
        mime=mime,
        width=width,
        height=height,
        thumb_url=str(info.get("thumburl", "")),
        author=author,
        date=date if len(date) <= LONGEST_DATE else "",
        description=plain(_value(meta, "ImageDescription"))[:LONGEST_DESCRIPTION],
        licence=name,
        licence_url=link,
        refused=refused,
        size=int(info.get("size") or 0),
    )


def _without_query(url: str) -> str:
    return url.split("?", 1)[0].split("#", 1)[0]


def _copies(file: CommonsFile) -> list[tuple[str, int, int]]:
    """The copies to try, largest first, each with its width and height: Commons' copy
    at each standard width, or, when the original is narrower than the first width,
    the original (if a browser shows it as it is and it is not too heavy) and then
    copies made from it at the smaller widths. A TIFF scan's copies are named
    "lossy-page1-960px-NAME.tiff.jpg" and a drawing's "960px-NAME.svg.png"; both
    keep that shape at every width (real request, 2026-12-16)."""

    def tall(width: int) -> int:
        return round(file.height * width / file.width)

    thumb = _without_query(file.thumb_url)
    first = re.search(rf"/((?:lossy|lossless)-page\d+-)?{WIDTHS[0]}px-", thumb)
    if first:
        start, end = first.span()
        page = first.group(1) or ""
        return [
            (f"{thumb[:start]}/{page}{width}px-{thumb[end:]}", width, tall(width))
            for width in WIDTHS
        ]
    copies = []
    if file.mime in _SHOWN_AS_IS and file.size <= MAX_BYTES:
        copies.append((thumb, file.width, file.height))
    original = re.fullmatch(
        r"(https://upload\.wikimedia\.org/wikipedia/commons/)([0-9a-f]/[0-9a-f]{2}/)([^/]+)",
        _without_query(file.url),
    )
    if original:
        start, folder, name = original.groups()
        page, ending = {"image/tiff": ("lossy-page1-", ".jpg"), "image/svg+xml": ("", ".png")}.get(
            file.mime, ("", "")
        )
        for width in WIDTHS[1:]:
            if width < file.width:
                made = f"{start}thumb/{folder}{name}/{page}{width}px-{name}{ending}"
                copies.append((made, width, tall(width)))
    return copies


class Commons:
    """Wikimedia Commons, read through its public web API."""

    def __init__(
        self,
        fetch: Callable[[str], bytes] | None = None,
        wait: Callable[[float], None] | None = None,
    ) -> None:
        # Paced, and retried when Commons is busy (polite.py).
        self.web = Polite(CREDIT, CommonsUnavailable, fetch, wait)

    def search(self, query: str, limit: int = 10) -> list[CommonsFile]:
        """The files that best match `query`, best first, each with its licence,
        author and size read in the same request. Refused files are kept, with the
        reason, so the caller can say why each was passed over."""
        params = {
            "action": "query",
            "generator": "search",
            # Pictures and drawings only: without this, scanned books (PDF) filled
            # most of the results in a real run (decided 2026-12-16).
            "gsrsearch": f"{query} filetype:bitmap|drawing",
            "gsrnamespace": "6",  # files only
            "gsrlimit": str(limit),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": str(WIDTHS[0]),
            "iiextmetadatafilter": _META,
            "iiextmetadatalanguage": "en",
            "format": "json",
            "formatversion": "2",
        }
        reply = self.web.get_json(API + "?" + urlencode(params))
        if "error" in reply:
            error = reply["error"] if isinstance(reply["error"], dict) else {}
            raise CommonsUnavailable(f"Wikimedia Commons: {error.get('info', 'search failed')}")
        pages = reply.get("query", {}).get("pages", [])
        # The list is not in rank order (real run, 2026-12-16); "index" is the rank.
        ranked = sorted(pages, key=lambda page: page.get("index", len(pages) + 1))
        return [file_from_page(page) for page in ranked]

    def download(self, file: CommonsFile) -> tuple[bytes, str, int, int]:
        """A small copy of `file` (under MAX_BYTES): its bytes, its kind ("jpg",
        "png", "gif" or "webp"), and its width and height. Steps down through the
        standard widths until a copy is small enough."""
        for url, width, height in _copies(file):
            parts = urlsplit(url)
            if parts.scheme != "https" or parts.hostname not in DOWNLOAD_HOSTS:
                raise CommonsUnavailable(
                    f"'{file.title}' is not stored on Wikimedia's own servers, so it was not "
                    "downloaded."
                )
            data = self.web.get(url)
            kind = image_kind(data)
            if kind is None:
                raise CommonsUnavailable(
                    f"Commons sent something that is not a picture for '{file.title}'."
                )
            if is_animated(data):
                raise CommonsUnavailable(
                    f"'{file.title}' is a moving picture, so it was not saved."
                )
            if len(data) <= MAX_BYTES:
                return data, kind, width, height
        raise CommonsUnavailable(f"'{file.title}' is too big to save small.")
