"""Tests for the Wikimedia Commons client (T7h6). The replies are trimmed copies of
real ones (2026-12-16); each test gives the client a stand-in `fetch`, so none
touches the network or waits."""

import copy
import json
from urllib.parse import parse_qs, urlparse

import pytest

from practice_engine import commons
from practice_engine.commons import (
    Commons,
    CommonsUnavailable,
    file_from_page,
    image_kind,
    licence_of,
    plain,
)
from practice_engine.polite import USER_AGENT

FLAG_MAP = {
    "pageid": 20256028,
    "ns": 6,
    "index": 2,
    "title": "File:Flag Map of the Thirteen Colonies (1775).png",
    "imageinfo": [
        {
            "size": 18138,
            "width": 946,
            "height": 1736,
            "mime": "image/png",
            "thumburl": "https://upload.wikimedia.org/wikipedia/commons/e/e7/Flag_Map_of_the_Thirteen_Colonies_%281775%29.png?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail_unscaled",
            "thumbwidth": 960,
            "thumbheight": 1762,
            "url": "https://upload.wikimedia.org/wikipedia/commons/e/e7/Flag_Map_of_the_Thirteen_Colonies_%281775%29.png",
            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Flag_Map_of_the_Thirteen_Colonies_(1775).png",
            "extmetadata": {
                "ObjectName": {"value": "Flag Map of the Thirteen Colonies (1775)"},
                "ImageDescription": {
                    "value": "Flag map of the Original 13 Colonies using Britain's flag."
                },
                "DateTimeOriginal": {"value": "2012-07-13"},
                "Artist": {
                    "value": "<p>Thirteen Colonies Map - Adapted from National Atlas of the "
                    "United States\n</p>\nGreat Britain Union Flag - Hoshie"
                },
                "LicenseShortName": {"value": "CC BY 3.0 us"},
                "UsageTerms": {"value": "Creative Commons Attribution 3.0 us"},
                "AttributionRequired": {"value": "true"},
                "Copyrighted": {"value": "True"},
                "LicenseUrl": {"value": "http://creativecommons.org/licenses/by/3.0/us/deed.en"},
                "License": {"value": "cc-by-3.0-us"},
            },
        }
    ],
}
JOIN_OR_DIE = {
    "pageid": 1,
    "ns": 6,
    "index": 1,
    "title": "File:Benjamin Franklin - Join or Die.jpg",
    "imageinfo": [
        {
            "size": 3584698,
            "width": 3740,
            "height": 2696,
            "mime": "image/jpeg",
            "thumburl": "https://thumb.wikimedia.org/wikipedia/commons/thumb/9/9c/Benjamin_Franklin_-_Join_or_Die.jpg/960px-Benjamin_Franklin_-_Join_or_Die.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
            "thumbwidth": 960,
            "thumbheight": 692,
            "url": "https://upload.wikimedia.org/wikipedia/commons/9/9c/Benjamin_Franklin_-_Join_or_Die.jpg",
            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Benjamin_Franklin_-_Join_or_Die.jpg",
            "extmetadata": {
                "ObjectName": {"value": "Benjamin Franklin - Join or Die"},
                "DateTimeOriginal": {
                    "value": '1754-05-09<div style="display: none;">date QS:P571,+1754-05-09</div>'
                },
                "Artist": {
                    "value": '<bdi><a href="https://en.wikipedia.org/wiki/en:Benjamin_Franklin" '
                    'class="extiw"><span title="American polymath and statesman (1706-1790)">'
                    "Benjamin Franklin</span></a></bdi>"
                },
                "LicenseShortName": {"value": "Public domain"},
                "UsageTerms": {"value": "Public domain"},
                "AttributionRequired": {"value": "false"},
                "Copyrighted": {"value": "False"},
                "License": {"value": "pd"},
            },
        }
    ],
}
REPLY = {"batchcomplete": True, "query": {"pages": [FLAG_MAP, JOIN_OR_DIE]}}
TOO_BUSY = {
    "error": {
        "code": "cirrussearch-too-busy-error",
        "info": "Search is currently too busy. Please try again later.",
    }
}
JPEG = b"\xff\xd8\xff\xe0" + b"0" * 100
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 100


def page(base: dict = JOIN_OR_DIE, **meta) -> dict:
    """A copy of a page with some extmetadata values changed (None removes one)."""
    changed = copy.deepcopy(base)
    info = changed["imageinfo"][0]
    for name, value in meta.items():
        if value is None:
            info["extmetadata"].pop(name, None)
        else:
            info["extmetadata"][name] = {"value": value}
    return changed


def with_info(base: dict = JOIN_OR_DIE, **fields) -> dict:
    changed = copy.deepcopy(base)
    changed["imageinfo"][0].update(fields)
    return changed


def answers(replies: dict):
    """A fetch that answers by address, and records each address asked."""
    asked: list[str] = []

    def fetch(url: str) -> bytes:
        asked.append(url)
        for start, reply in replies.items():
            if url.startswith(start):
                return reply if isinstance(reply, bytes) else json.dumps(reply).encode()
        raise AssertionError(f"nothing set up for {url}")

    fetch.asked = asked
    return fetch


# Reading a file's page: licence, author, date and what kind of file it is.


def test_a_file_gives_its_licence_author_and_date_in_plain_words() -> None:
    file = file_from_page(JOIN_OR_DIE)

    assert file.refused == ""
    assert file.title == "Benjamin Franklin - Join or Die"
    assert file.author == "Benjamin Franklin"
    assert file.date == "1754-05-09"  # the hidden machine text is gone
    assert file.licence == "Public domain"
    assert file.licence_url == "https://creativecommons.org/publicdomain/mark/1.0/"
    assert file.page_url == JOIN_OR_DIE["imageinfo"][0]["descriptionurl"]
    assert (file.width, file.height, file.mime) == (3740, 2696, "image/jpeg")


def test_cc_licences_are_named_by_code_with_https_links() -> None:
    file = file_from_page(FLAG_MAP)

    assert file.refused == ""
    assert file.licence == "CC BY 3.0 US"
    assert file.licence_url == "https://creativecommons.org/licenses/by/3.0/us/deed.en"
    assert file.author.startswith("Thirteen Colonies Map") and file.author.endswith("Hoshie")


@pytest.mark.parametrize(
    ("code", "name"),
    [
        ("pd", "Public domain"),
        ("cc0", "CC0"),
        ("cc-by-4.0", "CC BY 4.0"),
        ("cc-by-sa-3.0-de", "CC BY-SA 3.0 DE"),
    ],
)
def test_free_licences_pass(code: str, name: str) -> None:
    meta = page(License=code, LicenseShortName=name, UsageTerms=name, LicenseUrl=None)
    found = licence_of(meta["imageinfo"][0]["extmetadata"])

    assert isinstance(found, tuple)
    assert found[0] == name
    assert found[1].startswith("https://creativecommons.org/")


@pytest.mark.parametrize(
    "code",
    ["gfdl", "cc-by-nc-4.0", "cc-by-nd-2.0", "cc-by-nc-sa-3.0", "fair use", "attribution", ""],
)
def test_other_licences_are_refused(code: str) -> None:
    file = file_from_page(page(License=code, LicenseShortName="Something"))

    assert file.refused
    assert isinstance(licence_of(page(License=code)["imageinfo"][0]["extmetadata"]), str)


def test_a_file_with_no_licence_at_all_is_refused() -> None:
    assert "licence is unknown" in file_from_page(page(License=None)).refused


def test_non_free_is_refused_even_with_a_free_code() -> None:
    assert "not free" in file_from_page(page(NonFree="true")).refused


def test_a_short_name_saying_non_commercial_is_refused() -> None:
    file = file_from_page(page(License="cc-by-4.0", LicenseShortName="CC BY-NC 4.0"))
    assert file.refused


def test_a_cc_file_without_an_author_is_refused() -> None:
    for artist in (None, "", "See below", "<i>unknown</i>"):
        file = file_from_page(
            page(License="cc-by-4.0", LicenseShortName="CC BY 4.0", Artist=artist)
        )
        assert "no author" in file.refused


def test_a_public_domain_file_without_an_author_says_unknown() -> None:
    file = file_from_page(page(Artist=None))
    assert file.refused == "" and file.author == "Unknown"


def test_a_credit_too_long_to_show_is_refused() -> None:
    assert "too long" in file_from_page(page(Artist="word " * 60)).refused


@pytest.mark.parametrize(
    ("mime", "said"),
    [
        ("application/pdf", "PDF"),
        ("image/vnd.djvu", "scanned"),
        ("video/webm", "video"),
        ("audio/ogg", "sound"),
        ("application/ogg", "sound"),
    ],
)
def test_pdfs_videos_and_sound_are_not_pictures(mime: str, said: str) -> None:
    refused = file_from_page(with_info(mime=mime)).refused
    assert said in refused and "not a picture" in refused


def test_a_drawing_saved_as_svg_is_a_picture() -> None:
    assert file_from_page(with_info(mime="image/svg+xml", width=200, height=200)).refused == ""


def test_tiny_and_very_thin_pictures_are_refused() -> None:
    assert "too small" in file_from_page(with_info(width=120, height=90)).refused
    assert "thin" in file_from_page(with_info(width=4000, height=900)).refused


def test_a_page_with_no_file_details_is_refused() -> None:
    assert file_from_page({"title": "File:Gone.jpg", "missing": True}).refused


def test_plain_drops_tags_and_hidden_text() -> None:
    html = '<p>A &amp; B</p><div style="display:none">hidden</div><script>x()</script>  C'
    assert plain(html) == "A & B C"


def test_the_kind_of_picture_is_read_from_its_first_bytes() -> None:
    assert image_kind(JPEG) == "jpg"
    assert image_kind(PNG) == "png"
    assert image_kind(b"GIF89a" + b"0" * 10) == "gif"
    assert image_kind(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "webp"
    assert image_kind(b"<!DOCTYPE html><html>") is None
    assert image_kind(b"") is None


# Searching.


def test_search_sends_one_request_and_gives_files_best_first() -> None:
    fetch = answers({commons.API: REPLY})

    found = Commons(fetch=fetch).search("thirteen colonies map", limit=10)

    assert [f.title for f in found] == [
        "Benjamin Franklin - Join or Die",
        "Flag Map of the Thirteen Colonies (1775)",
    ]
    (url,) = fetch.asked
    asked = {name: values[0] for name, values in parse_qs(urlparse(url).query).items()}
    assert asked["generator"] == "search"
    # Pictures and drawings only: without this, scanned books (PDF) filled most of
    # the results in a real run (2026-12-16).
    assert asked["gsrsearch"] == "thirteen colonies map filetype:bitmap|drawing"
    assert asked["gsrnamespace"] == "6"
    assert asked["gsrlimit"] == "10"
    assert asked["prop"] == "imageinfo"
    assert asked["iiurlwidth"] == "960"
    assert "extmetadata" in asked["iiprop"]


def test_a_search_that_finds_nothing_gives_no_files() -> None:
    assert Commons(fetch=answers({commons.API: {"batchcomplete": True}})).search("zzz") == []


def test_a_busy_search_waits_and_tries_again() -> None:
    replies = [TOO_BUSY, REPLY]
    waits: list[float] = []

    def fetch(url: str) -> bytes:
        return json.dumps(replies.pop(0)).encode()

    assert len(Commons(fetch=fetch, wait=waits.append).search("map")) == 2
    assert waits and replies == []


def test_another_error_from_commons_is_a_plain_error() -> None:
    fetch = answers({commons.API: {"error": {"code": "badvalue", "info": "Bad value."}}})
    with pytest.raises(CommonsUnavailable, match="Bad value"):
        Commons(fetch=fetch).search("map")


# Saving a small copy.


def test_download_takes_the_standard_width_copy_when_it_is_small() -> None:
    file = file_from_page(JOIN_OR_DIE)
    fetch = answers({"https://thumb.wikimedia.org/": JPEG})

    data, ext, width, height = Commons(fetch=fetch).download(file)

    assert (data, ext) == (JPEG, "jpg")
    assert (width, height) == (960, round(2696 * 960 / 3740))
    assert "/960px-" in fetch.asked[0] and "utm_" not in fetch.asked[0]


def test_download_steps_down_to_a_smaller_standard_width() -> None:
    file = file_from_page(JOIN_OR_DIE)
    big = JPEG + b"0" * commons.MAX_BYTES
    asked: list[str] = []

    def fetch(url: str) -> bytes:
        asked.append(url)
        return big if "/960px-" in url else JPEG

    data, ext, width, _ = Commons(fetch=fetch).download(file)

    assert data == JPEG and width == 500
    assert "/500px-" in asked[1]


def test_a_picture_too_big_at_every_width_is_not_saved() -> None:
    big = JPEG + b"0" * commons.MAX_BYTES
    with pytest.raises(CommonsUnavailable, match="too big"):
        Commons(fetch=lambda url: big).download(file_from_page(JOIN_OR_DIE))


def test_a_small_original_is_used_as_it_is() -> None:
    file = file_from_page(FLAG_MAP)
    fetch = answers({"https://upload.wikimedia.org/": PNG})

    data, ext, width, height = Commons(fetch=fetch).download(file)

    assert (data, ext, width, height) == (PNG, "png", 946, 1736)
    assert fetch.asked[0].endswith("Flag_Map_of_the_Thirteen_Colonies_%281775%29.png")


def test_a_small_original_that_is_too_heavy_steps_down_to_a_made_copy() -> None:
    file = file_from_page(FLAG_MAP)
    big = PNG + b"0" * commons.MAX_BYTES
    asked: list[str] = []

    def fetch(url: str) -> bytes:
        asked.append(url)
        return big if len(asked) == 1 else PNG

    _, _, width, height = Commons(fetch=fetch).download(file)

    assert width == 500 and height == round(1736 * 500 / 946)
    assert asked[1] == (
        "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e7/"
        "Flag_Map_of_the_Thirteen_Colonies_%281775%29.png/"
        "500px-Flag_Map_of_the_Thirteen_Colonies_%281775%29.png"
    )


def test_an_html_error_page_is_not_saved_as_a_picture() -> None:
    fetch = answers({"https://thumb.wikimedia.org/": b"<!DOCTYPE html><p>Error</p>"})
    with pytest.raises(CommonsUnavailable, match="not a picture"):
        Commons(fetch=fetch).download(file_from_page(JOIN_OR_DIE))


def test_only_wikimedia_hosts_are_downloaded_from() -> None:
    for elsewhere in (
        "https://example.org/thumb/960px-x.jpg",
        "http://upload.wikimedia.org/wikipedia/commons/9/9c/x.jpg",
        "https://upload.wikimedia.org.example.org/x.jpg",
    ):
        file = file_from_page(with_info(thumburl=elsewhere, size=1000))
        fetch = answers({})  # fails the test if anything is asked
        with pytest.raises(CommonsUnavailable, match="Wikimedia"):
            Commons(fetch=fetch).download(file)
        assert fetch.asked == []


def test_no_request_names_a_person() -> None:
    assert USER_AGENT == "practice-engine/0.1 (educational project)"
    assert Commons().web.fetch.__module__ == "practice_engine.polite"


# Found in review (2026-12-16).

TIFF_MAP = {
    "pageid": 114475311,
    "ns": 6,
    "index": 1,
    "title": "File:Fort Lauderdale South USGS Map 1983.tiff",
    "imageinfo": [
        {
            "size": 13695083,
            "width": 6900,
            "height": 8021,
            "mime": "image/tiff",
            # The real shape of a TIFF scan's copy (real request, 2026-12-16).
            "thumburl": "https://thumb.wikimedia.org/wikipedia/commons/thumb/7/77/Fort_Lauderdale_South_USGS_Map_1983.tiff/lossy-page1-960px-Fort_Lauderdale_South_USGS_Map_1983.tiff.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
            "thumbwidth": 960,
            "thumbheight": 1116,
            "url": "https://upload.wikimedia.org/wikipedia/commons/7/77/Fort_Lauderdale_South_USGS_Map_1983.tiff",
            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Fort_Lauderdale_South_USGS_Map_1983.tiff",
            "extmetadata": JOIN_OR_DIE["imageinfo"][0]["extmetadata"],
        }
    ],
}


def test_a_tiff_scan_steps_down_through_its_own_page_copies() -> None:
    file = file_from_page(TIFF_MAP)
    big = JPEG + b"0" * commons.MAX_BYTES
    asked: list[str] = []

    def fetch(url: str) -> bytes:
        asked.append(url)
        return big if "960px" in url else JPEG

    data, ext, width, height = Commons(fetch=fetch).download(file)

    assert (data, ext) == (JPEG, "jpg")
    assert (width, height) == (500, round(8021 * 500 / 6900))
    assert asked[1] == (
        "https://thumb.wikimedia.org/wikipedia/commons/thumb/7/77/"
        "Fort_Lauderdale_South_USGS_Map_1983.tiff/"
        "lossy-page1-500px-Fort_Lauderdale_South_USGS_Map_1983.tiff.jpg"
    )


def test_a_tiff_scans_first_copy_has_the_copys_size_not_the_originals() -> None:
    _, _, width, height = Commons(fetch=lambda url: JPEG).download(file_from_page(TIFF_MAP))
    assert (width, height) == (960, round(8021 * 960 / 6900))


def test_a_narrow_tiff_original_is_never_saved_as_it_is() -> None:
    tiff_url = TIFF_MAP["imageinfo"][0]["url"]
    file = file_from_page(with_info(TIFF_MAP, width=800, height=900, thumburl=tiff_url))
    fetch = answers({"https://upload.wikimedia.org/": JPEG})

    _, _, width, _ = Commons(fetch=fetch).download(file)

    assert width == 500
    assert fetch.asked[0] == (
        "https://upload.wikimedia.org/wikipedia/commons/thumb/7/77/"
        "Fort_Lauderdale_South_USGS_Map_1983.tiff/"
        "lossy-page1-500px-Fort_Lauderdale_South_USGS_Map_1983.tiff.jpg"
    )


def test_a_heavy_original_is_not_downloaded_at_all() -> None:
    # A narrow original that weighs far more than a saved copy may: go straight to a
    # copy Commons makes, instead of fetching megabytes only to throw them away.
    file = file_from_page(with_info(FLAG_MAP, size=25_000_000))
    fetch = answers({"https://upload.wikimedia.org/": PNG})

    _, _, width, _ = Commons(fetch=fetch).download(file)

    assert width == 500 and "/500px-" in fetch.asked[0] and len(fetch.asked) == 1


def gif(frames: int) -> bytes:
    """A tiny GIF with this many frames."""
    head = b"GIF89a" + b"\x01\x00\x01\x00" + b"\x00\x00\x00"  # 1x1, no colour table
    frame = (
        b"\x21\xf9\x04\x00\x0a\x00\x00\x00"  # how long to show the frame
        + b"\x2c\x00\x00\x00\x00\x01\x00\x01\x00\x00"  # where the frame goes
        + b"\x02\x02\x4c\x01\x00"  # its pixels
    )
    return head + b"\x21\xfe\x03abc\x00" + frame * frames + b"\x3b"


def test_a_moving_gif_is_not_saved() -> None:
    assert commons.is_animated(gif(2)) is True
    assert commons.is_animated(gif(1)) is False
    assert commons.is_animated(JPEG) is False
    file = file_from_page(with_info(mime="image/gif"))
    with pytest.raises(CommonsUnavailable, match="moving picture"):
        Commons(fetch=lambda url: gif(3)).download(file)
    data, ext, _, _ = Commons(fetch=lambda url: gif(1)).download(file)
    assert ext == "gif"


def test_the_attribution_the_licence_asks_for_is_the_credit() -> None:
    meta = dict(License="cc-by-sa-4.0", LicenseShortName="CC BY-SA 4.0", Artist="JaneD")
    asked_for = page(**meta, Attribution="Photo: Jane Doe / Example Museum")
    assert file_from_page(asked_for).author == "Photo: Jane Doe / Example Museum"
    assert file_from_page(page(**meta)).author == "JaneD"
    assert "Attribution" in commons._META.split("|")
    # A file that names nobody as its artist but says how to credit it is fine.
    named = page(**(meta | {"Artist": None}), Attribution="Jane Doe")
    assert file_from_page(named).refused == "" and file_from_page(named).author == "Jane Doe"


@pytest.mark.parametrize(
    ("code", "given", "link"),
    [
        (
            "cc-by-sa-4.0",
            "https://creativecommons.org/licenses/by-nc-sa/4.0/",
            "https://creativecommons.org/licenses/by-sa/4.0/",
        ),
        (
            "cc-by-4.0",
            "https://creativecommons.org/licenses/by/2.0/",
            "https://creativecommons.org/licenses/by/4.0/",
        ),
        (
            "cc0",
            "https://creativecommons.org/licenses/by-nc/4.0/",
            "https://creativecommons.org/publicdomain/zero/1.0/",
        ),
        (
            "cc-by-4.0",
            "https://creativecommons.org/licenses/by/4.0/deed.en",
            "https://creativecommons.org/licenses/by/4.0/deed.en",
        ),
    ],
)
def test_a_licence_link_is_used_only_when_it_is_the_same_licence(
    code: str, given: str, link: str
) -> None:
    meta = page(License=code, LicenseShortName="x", UsageTerms="x", LicenseUrl=given)
    found = licence_of(meta["imageinfo"][0]["extmetadata"])
    assert isinstance(found, tuple) and found[1] == link


def test_an_unclosed_tag_inside_hidden_text_does_not_hide_the_rest() -> None:
    assert plain('<span style="display:none">a<p>b</span>c') == "c"
    assert plain('<div style="display:none"><div>x</div>y</div>z') == "z"
    assert plain('<span style="display:none">a<area>b</span>c') == "c"
    assert plain("<script>x<p>y</script>z") == "z"
