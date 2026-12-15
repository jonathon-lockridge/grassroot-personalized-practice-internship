"""Find real sources for any lesson, from a public-domain archive (decided 2026-12-15).

In a subject whose problems are built around sources (history, literature, law), each
lesson needs sources that fit it: real runs showed that without one, the AI leans on
facts the student cannot see. So the engine finds them itself, for any subject:

1. The AI names real documents from the lesson's time and topic (SOURCES_SYSTEM).
2. Code searches the archive (archive.py, Wikisource) and reads each page. A page not
   filed as public domain, or from another year than the one named (so another
   document), is passed over without spending anything on it.
3. The AI picks a 40 to 150 word passage by paragraph number, and may start or end it
   inside a paragraph by quoting the exact words (EXCERPT_SYSTEM).
4. Code builds the passage from the page's own paragraphs and checks every quoted word
   is on the page. The AI never writes a source's words; the title, author and year
   come from the page (the AI's author only when the page names none).

A source found for a lesson is tagged with it, and problems for that lesson are built
around its own sources (plus any source tagged for no lesson, which may serve any).

Run it with: python -m practice_engine.find_sources <course folder> [--lesson ID]
It finds sources for every lesson that has none of its own (or for the one lesson),
and saves them in the course's course.json and sources.json.
"""

import argparse
import json
import os
import re
from collections.abc import Sequence
from pathlib import Path

from practice_engine import prompts
from practice_engine.ai import (
    AIClient,
    AIConfigError,
    AIUnavailable,
    BudgetExceeded,
    client_from_env,
    read_env_file,
)
from practice_engine.archive import ArchivePage, ArchiveUnavailable, Wikisource
from practice_engine.generate import _lesson_text, lesson_of
from practice_engine.models import Course, Lesson, Source, load_course, validate_course

REPO = Path(__file__).resolve().parents[2]
CREDIT = "Wikisource"
# How many documents the AI names, and how many search results are read for each.
MAX_SUGGESTIONS = 4
SEARCH_RESULTS = 3
# The most passages asked for per lesson, so a lesson with no good page stays cheap.
MAX_EXCERPT_TRIES = 6
# A passage's length in words: long enough to reason from, short enough to read in a
# practice session (the same rule as the hand-picked sources).
MIN_WORDS, MAX_WORDS = 40, 150
# Pages shorter than this are not documents (a stub, a list of versions).
MIN_PAGE_WORDS = 60
# How much of a page the AI sees, in words, so a long book stays cheap.
MAX_SHOWN_WORDS = 4000
# A page from more than this many years before the year the AI named is another
# document. A later page may be a later edition or a translation (real run,
# 2026-12-15: an 1845 book is on Wikisource as its 1892 English edition).
YEAR_SLACK = 2
# A sentence ends with one of these (a passage must start and end at a sentence).
_SENTENCE_END = (".", "?", "!", ";", ":", '."', '?"', '!"', ".”", "?”", "!”")
# Closing marks that stay with the sentence they end.
_CLOSERS = "\"”’')]"
# A full stop after these ends a short form, not a sentence ("Mr. Smith").
_SHORT_FORM = re.compile(
    r"\b(Mr|Mrs|Messrs|Dr|St|No|Esq|Gen|Col|Capt|Lieut|Rev|Hon|Gov|Jr|Sr|viz|vs|etc|"
    r"Jan|Feb|Mar|Apr|Aug|Sept|Oct|Nov|Dec|[A-Z])\.$"
)


def lesson_has_own_source(course: Course, lesson: Lesson) -> bool:
    """True if some source was found for this lesson."""
    return any(lesson.id in source.lessons for source in course.sources)


def find_sources(
    ai: AIClient, course: Course, lesson: Lesson, archive, want: int = 2
) -> tuple[list[Source], list[str]]:
    """Up to `want` new sources for `lesson`, and plain notes on every page passed over.
    `archive` has search(query, limit) and read(title), as archive.Wikisource does.
    When the money runs out or the AI stops answering, it gives back what it found so
    far, with a note starting "Stopped:"."""
    known = "\n".join(f"- {s.title} ({s.author}, {s.date})" for s in course.sources)
    user = (
        _lesson_text(course, lesson)
        + f"\n\nName up to {MAX_SUGGESTIONS} documents for this lesson, best first."
    )
    if known:
        user += "\nThe course already has these, so name others:\n" + known
    reply = ai.ask("sources", prompts.SOURCES_SYSTEM, user, prompts.sources_schema())
    documents = reply.get("documents") if isinstance(reply, dict) else None
    found: list[Source] = []
    notes: list[str] = []
    try:
        _search(ai, course, lesson, archive, want, documents, found, notes)
    except (BudgetExceeded, AIUnavailable) as error:
        # Keep what was found (and paid for) before the stop.
        notes.append(f"Stopped: {error}")
    return found, notes


def _search(
    ai: AIClient,
    course: Course,
    lesson: Lesson,
    archive,
    want: int,
    documents: object,
    found: list[Source],
    notes: list[str],
) -> None:
    """Read the pages for each document named, adding to `found` and `notes`, until
    `want` sources are found."""
    used_urls = {source.url for source in course.sources}
    taken_ids = {source.id for source in course.sources}
    tried_titles: set[str] = set()
    tries = 0
    for document in (documents if isinstance(documents, list) else [])[:MAX_SUGGESTIONS]:
        if len(found) >= want or tries >= MAX_EXCERPT_TRIES:
            break
        if not isinstance(document, dict):
            continue
        query = str(document.get("search") or document.get("title") or "").strip()
        if not query:
            continue
        try:
            titles = archive.search(query, SEARCH_RESULTS)
        except ArchiveUnavailable as error:
            notes.append(str(error))
            continue
        for title in titles:
            if title in tried_titles or tries >= MAX_EXCERPT_TRIES:
                continue
            tried_titles.add(title)
            try:
                page = archive.read(title)
            except ArchiveUnavailable as error:
                notes.append(str(error))
                continue
            why_not = _why_not_page(page, document, used_urls)
            if why_not:
                notes.append(f"'{title}': {why_not}")
                continue
            tries += 1
            source, why = _excerpt(ai, course, lesson, page, document, taken_ids)
            if source is None:
                notes.append(f"'{title}': {why}")
                continue
            found.append(source)
            taken_ids.add(source.id)
            used_urls.add(page.url)
            break  # one source per document named


def _why_not_page(page: ArchivePage, document: dict, used_urls: set[str]) -> str:
    """Why this page cannot be used, before anything is spent on it, or ""."""
    if page.url in used_urls:
        return "it is already a source in the course."
    if not page.public_domain:
        return "it is not marked as public domain in the archive."
    named = document.get("year")
    if isinstance(named, int) and page.year and page.year < named - YEAR_SLACK:
        return f"it is from {page.year}, before {named}, so it is another document."
    if page.words < MIN_PAGE_WORDS:
        return "it is too short to be the document."
    return ""


def _shown(page: ArchivePage) -> list[str]:
    """The paragraphs the AI sees: from the start, up to MAX_SHOWN_WORDS words."""
    shown, words = [], 0
    for paragraph in page.paragraphs:
        words += len(paragraph.split())
        if shown and words > MAX_SHOWN_WORDS:
            break
        shown.append(paragraph)
    return shown


def _excerpt(
    ai: AIClient, course: Course, lesson: Lesson, page: ArchivePage, document: dict, taken: set
) -> tuple[Source | None, str]:
    """Ask the AI for a passage of `page`, and build it from the page's own words.
    Gives back the source, or None and why not."""
    paragraphs = _shown(page)
    author = page.author or str(document.get("author") or "").strip()
    numbered = "\n\n".join(f"[{n}] {text}" for n, text in enumerate(paragraphs, start=1))
    user = (
        _lesson_text(course, lesson)
        + f"\n\nAsked for: {document.get('title')}, by {document.get('author')}"
        + f" ({document.get('year')})"
        + f"\nPage found: {page.title}, by {author or 'an unnamed author'}"
        + (f" ({page.year})" if page.year else "")
        + f"\n\nIts paragraphs:\n\n{numbered}"
    )
    reply = ai.ask("excerpt", prompts.EXCERPT_SYSTEM, user, prompts.excerpt_schema())
    if not isinstance(reply, dict) or not reply.get("fits"):
        return None, "no passage on it fits the lesson."
    first, last = reply.get("first"), reply.get("last")
    if not (isinstance(first, int) and isinstance(last, int) and 1 <= first <= last):
        return None, "the passage's paragraph numbers make no sense."
    if last > len(paragraphs):
        return None, "the passage's paragraph numbers are past the end of the page."
    chosen = paragraphs[first - 1 : last]
    start_at = str(reply.get("start_at") or "").strip()
    end_at = str(reply.get("end_at") or "").strip()
    if start_at:
        at = chosen[0].find(start_at)
        if at < 0:
            return None, f'the words "{start_at}" are not on the page there.'
        if at > 0 and not chosen[0][:at].rstrip().endswith(_SENTENCE_END):
            return None, "the passage does not start at a sentence."
        chosen[0] = chosen[0][at:]
    if end_at:
        at = chosen[-1].find(end_at)
        if at < 0:
            return None, f'the words "{end_at}" are not on the page there.'
        end = _sentence_end(chosen[-1], at + len(end_at))
        if end is None:
            return None, "the passage does not end at a sentence."
        chosen[-1] = chosen[-1][:end]
    text = "\n\n".join(chosen)
    words = len(text.split())
    if not MIN_WORDS <= words <= MAX_WORDS:
        return None, f"the passage has {words} words; a source has {MIN_WORDS} to {MAX_WORDS}."
    named = document.get("year") if isinstance(document.get("year"), int) else None
    if page.year and named and page.year > named + YEAR_SLACK:
        date = f"{named} (this edition {page.year})"
    else:
        date = str(page.year or named or "")
    title = _short_title(page.title)
    source = Source(
        id=_free_id(title, taken),
        title=title,
        author=author,
        date=date,
        text=text,
        credit=CREDIT,
        url=page.url,
        lessons=[lesson.id],
    )
    return source, ""


def _sentence_end(paragraph: str, end: int) -> int | None:
    """Where a passage cut at `end` really ends (after any closing quote mark), or
    None when `end` is not the end of a sentence (found in review, 2026-12-15)."""
    while end < len(paragraph) and paragraph[end] in _CLOSERS:
        end += 1
    if end < len(paragraph) and not paragraph[end].isspace():
        return None
    kept = paragraph[:end].rstrip(_CLOSERS)
    if not kept.endswith((".", "?", "!", ";", ":")) or _SHORT_FORM.search(kept):
        return None
    return end


def _short_title(title: str) -> str:
    """A chapter's own name ("Works/Volume 1/The Waltz" -> "The Waltz"), or the whole
    title when the last part is only a number."""
    last = title.split("/")[-1].strip()
    return last if re.search(r"[A-Za-z]", last) else title.replace("/", ", ")


def _free_id(title: str, taken: set[str]) -> str:
    """An id made from the title (its first six words), not already taken."""
    words = re.findall(r"[a-z0-9]+", title.lower())[:6] or ["source"]
    base = "_".join(words)
    candidate, number = base, 2
    while candidate in taken:
        candidate, number = f"{base}_{number}", number + 1
    return candidate


def _save(folder: Path, course: Course) -> None:
    """Write course.json and sources.json: both new versions are written in full first,
    then both swapped in, so a failure never leaves the two telling different stories."""
    sources = [source.model_dump(mode="json") for source in course.sources]
    files = {"course.json": course.model_dump(mode="json"), "sources.json": sources}
    for name, data in files.items():
        text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        (folder / (name + ".tmp")).write_text(text, encoding="utf-8")
    for name in files:
        (folder / (name + ".tmp")).replace(folder / name)


def main(
    argv: Sequence[str] | None = None,
    ai: AIClient | None = None,
    archive=None,
    data: Path | None = None,
) -> int:
    """The command. Gives back 0 when it ran (the summary says what was found), and 2
    when it could not start (no such course or lesson, a setting missing)."""
    parser = argparse.ArgumentParser(description="Find real sources for a course's lessons.")
    parser.add_argument("course", help="the course's folder in data/")
    parser.add_argument("--lesson", help="only this lesson (even if it has sources)")
    parser.add_argument("--per-lesson", type=int, default=2, help="sources to find per lesson")
    parser.add_argument("--budget", type=float, default=0.25, help="the most to spend, in dollars")
    args = parser.parse_args(argv)
    folder = (data or REPO / "data") / args.course
    try:
        course = load_course(folder / "course.json")
    except (OSError, ValueError) as error:
        print(f"The course could not be read: {error}")
        return 2
    if not course.source_based:
        print(f"{course.title} is not built around sources; nothing to find.")
        return 0
    try:
        lessons = (
            [lesson_of(course, args.lesson)]
            if args.lesson
            else [
                lesson
                for unit in course.units
                for lesson in unit.lessons
                if not lesson_has_own_source(course, lesson)
            ]
        )
    except ValueError as error:
        print(error)
        return 2
    if not lessons:
        print("Every lesson has sources of its own.")
        return 0
    try:
        if ai is None:
            settings = {**read_env_file(REPO / ".env"), **os.environ}
            settings["GENERATE_BUDGET_USD"] = str(args.budget)
            ai = client_from_env(settings)
    except AIConfigError as error:
        print(error)
        return 2
    archive = archive or Wikisource()
    for lesson in lessons:
        try:
            found, notes = find_sources(ai, course, lesson, archive, want=args.per_lesson)
        except (BudgetExceeded, AIUnavailable) as error:
            print(f"Stopped: {error}")
            break
        stopped = next((note for note in notes if note.startswith("Stopped:")), "")
        if found:
            course.sources = [*course.sources, *found]
            faults = validate_course(course, growing=True)
            if faults:  # never save a course that fails its own check
                print("Not saved, the sources have faults:\n" + "\n".join(faults))
                return 2
            _save(folder, course)
        plural = "" if len(found) == 1 else "s"
        print(f"{lesson.id}: {len(found)} source{plural}")
        for source in found:
            print(f"  {source.title}, {source.author} ({source.date})")
        if not found:
            for note in [n for n in notes if n != stopped][:4]:
                print(f"  passed over {note}")
        if stopped:
            print(stopped)
            break
    spent = getattr(ai, "spent_usd", None)
    if spent is not None:
        print(f"Spent ${spent:.2f}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
