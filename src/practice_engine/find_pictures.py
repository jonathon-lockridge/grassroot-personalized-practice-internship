"""Find real pictures for any lesson, from Wikimedia Commons (decided 2026-12-16).

Some lessons are learned better with a picture beside the words (dual coding): a map,
a diagram, a chart, a painting, a political cartoon or a photo. Not every lesson needs
one, so the engine decides per lesson, for any subject:

1. The AI says whether a picture would help a student learn the lesson, and why, and
   if so what it must show and what to search for (PICTURE_PLAN_SYSTEM). The answer
   is saved on the lesson, so a lesson that needs no picture is not asked again.
2. Code searches Commons (commons.py) and reads each file's licence, author and date
   from its own page. A file that is not free to use (only public domain, CC0, CC BY
   and CC BY-SA are), is not a picture, or is too small to read is passed over
   without spending anything on it.
3. Code saves a small copy, and the AI looks at that copy itself, because file names
   and descriptions can be wrong (PICTURE_LOOK_SYSTEM). It says whether the picture
   fits, what it shows (every readable label and number), which of the lesson's
   skills it suits, and writes alt text for a student who cannot see it.
4. Code checks the reply and builds the record. The AI never writes a picture's
   title, author or licence: those come from Commons.

A picture found for a lesson is tagged with it, and the copy is kept in the course's
pictures folder, so the practice page never loads it from Commons.

Run it with: python -m practice_engine.find_pictures <course folder> [--lesson ID]
It asks about every lesson that has no picture of its own and was not judged to need
none (or about the one lesson, asked again), and saves what it finds in the course's
course.json and pictures.json, with the copies in its pictures folder.
"""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from practice_engine import prompts
from practice_engine.ai import (
    AIClient,
    AIConfigError,
    AIRefused,
    AIUnavailable,
    BudgetExceeded,
    client_from_env,
    read_env_file,
)
from practice_engine.commons import CREDIT, Commons, CommonsFile, CommonsUnavailable
from practice_engine.find_sources import _free_id
from practice_engine.generate import _lesson_text, lesson_of
from practice_engine.models import (
    PICTURE_MIMES,
    Course,
    Lesson,
    Picture,
    PicturePlan,
    load_course,
    save_course,
    validate_course,
)

REPO = Path(__file__).resolve().parents[2]
# How many of the AI's search phrases are tried, and how many files each one gives.
MAX_SEARCHES = 3
SEARCH_RESULTS = 10
# The most pictures the AI looks at per lesson. Each look sends a picture, the costly
# part, so a lesson with no good picture stays cheap.
MAX_LOOKS = 3
# The most small copies downloaded per lesson, so a lesson whose files are all too big
# never asks Commons for more than this.
MAX_DOWNLOADS = 6
# Alt text is read aloud to a student who cannot see the picture: keep it short. The
# AI is asked for under 250 characters; a longer one is cut at its last full sentence
# that fits, so a fitting picture is not lost over a few words (review, 2026-12-16).
MAX_ALT = 300

Found = tuple[Picture, bytes]  # a new picture and its small copy's bytes


def lesson_has_own_picture(course: Course, lesson: Lesson) -> bool:
    """True if some picture was found for this lesson."""
    return any(lesson.id in picture.lessons for picture in course.pictures)


def plan_picture(ai: AIClient, course: Course, lesson: Lesson) -> tuple[PicturePlan, dict]:
    """The AI's call on whether a picture helps `lesson`, to save on the lesson, and its
    full reply (what the picture needs to show, its kind, and the search phrases)."""
    user = _lesson_text(course, lesson)
    known = "\n".join(f"- {picture.title}" for picture in course.pictures)
    if known:
        user += "\n\nThe course already has these pictures, so find others:\n" + known
    reply = ai.ask("picture_plan", prompts.PICTURE_PLAN_SYSTEM, user, prompts.picture_plan_schema())
    reply = reply if isinstance(reply, dict) else {}
    plan = PicturePlan(wanted=reply.get("helps") is True, why=str(reply.get("why") or "").strip())
    return plan, reply


def find_pictures(
    ai: AIClient, course: Course, lesson: Lesson, commons, want: int = 1
) -> tuple[list[Found], list[str], PicturePlan]:
    """Up to `want` new pictures for `lesson` (each with its copy's bytes), plain notes
    on every file passed over, and the AI's call on whether the lesson needs a picture.
    `commons` has search(query, limit) and download(file), as commons.Commons does.
    When the money runs out or the AI stops answering after the call, it gives back
    what it found so far, with a note starting "Stopped:"."""
    plan, reply = plan_picture(ai, course, lesson)
    found: list[Found] = []
    notes: list[str] = []
    if not plan.wanted:
        return found, notes, plan
    searches = reply.get("searches") if isinstance(reply.get("searches"), list) else []
    phrases = [str(s).strip() for s in searches if str(s).strip()][:MAX_SEARCHES]
    if not phrases:
        notes.append("the AI gave no search phrases.")
    needs = str(reply.get("needs") or "").strip()
    try:
        _search(ai, course, lesson, commons, want, phrases, needs, found, notes)
    except (BudgetExceeded, AIUnavailable) as error:
        # Keep what was found (and paid for) before the stop.
        notes.append(f"Stopped: {error}")
    return found, notes, plan


def _search(
    ai: AIClient,
    course: Course,
    lesson: Lesson,
    commons,
    want: int,
    phrases: list[str],
    needs: str,
    found: list[Found],
    notes: list[str],
) -> None:
    """Search Commons with each phrase and look at the files it gives, adding to
    `found` and `notes`, until `want` pictures are found or the looks run out."""
    used_urls = {picture.url for picture in course.pictures}
    # A problem names a source or a picture by id, so a picture's id avoids both.
    taken_ids = {picture.id for picture in course.pictures} | {s.id for s in course.sources}
    looks = downloads = 0
    for phrase in phrases:
        if len(found) >= want or looks >= MAX_LOOKS:
            break
        try:
            files = commons.search(phrase, SEARCH_RESULTS)
        except CommonsUnavailable as error:
            notes.append(str(error))
            continue
        for file in files:
            if looks >= MAX_LOOKS or downloads >= MAX_DOWNLOADS:
                break
            if file.page_url in used_urls:
                continue
            used_urls.add(file.page_url)  # tried once per lesson, whatever happens
            if file.refused:
                notes.append(f"'{file.title}': {file.refused}")
                continue
            downloads += 1
            try:
                data, ext, width, height = commons.download(file)
            except CommonsUnavailable as error:
                notes.append(str(error))
                continue
            looks += 1
            copy = (data, ext, width, height)
            try:
                picture, why = _look(ai, course, lesson, file, copy, needs, found, taken_ids)
            except AIRefused:
                # The service would not read this one picture: try the next.
                notes.append(f"'{file.title}': the AI could not look at it.")
                continue
            if picture is None:
                notes.append(f"'{file.title}': {why}")
                continue
            found.append((picture, data))
            taken_ids.add(picture.id)
            break  # one picture per search phrase, so several are not alike


def _look(
    ai: AIClient,
    course: Course,
    lesson: Lesson,
    file: CommonsFile,
    copy: tuple[bytes, str, int, int],
    needs: str,
    found: list[Found],
    taken: set[str],
) -> tuple[Picture | None, str]:
    """Show the AI the picture itself (`copy`: the small copy's bytes, kind, width
    and height), and build the record from Commons' page and what the AI saw. Gives
    back the picture, or None and why not."""
    data, ext, width, height = copy
    names = {skill.id: skill.name for skill in course.skills}
    mine = [p for p in course.pictures if not p.lessons or lesson.id in p.lessons]
    covered = {s for picture in [*mine, *(p for p, _ in found)] for s in picture.skills}
    uncovered = [names.get(s, s) for s in lesson.skills if s not in covered]
    user = (
        _lesson_text(course, lesson)
        + (f"\n\nWhat the picture must show: {needs}" if needs else "")
        + (f"\nNo picture yet for: {', '.join(uncovered)}" if uncovered else "")
        + "\n\nFrom the file's page, which may be wrong:"
        + f"\nTitle: {file.title}"
        + (f"\nDescription: {file.description}" if file.description else "")
    )
    schema = prompts.picture_look_schema(list(lesson.skills))
    reply = ai.ask(
        "picture_look",
        prompts.PICTURE_LOOK_SYSTEM,
        user,
        schema,
        images=[(data, PICTURE_MIMES[ext])],
    )
    if not isinstance(reply, dict) or reply.get("fits") is not True:
        why = str(reply.get("why") or "").strip() if isinstance(reply, dict) else ""
        return None, "it does not show what the lesson needs" + (f": {why}" if why else ".")
    suits = reply.get("skills") if isinstance(reply.get("skills"), list) else []
    suits = [s for s in lesson.skills if s in suits]
    if not suits:
        return None, "it suits none of the lesson's own skills."
    alt = _short_alt(str(reply.get("alt") or "").strip())
    shows = str(reply.get("shows") or "").strip()
    if not alt:
        return None, "the AI gave it no alt text."
    if len(alt) > MAX_ALT:
        return None, f"its alt text is over {MAX_ALT} characters."
    if not shows:
        return None, "the AI did not say what it shows."
    picture_id = _free_id(file.title, taken, fallback="picture")
    picture = Picture(
        id=picture_id,
        title=file.title,
        author=file.author,
        date=file.date,
        licence=file.licence,
        licence_url=file.licence_url,
        url=file.page_url,
        file=f"{picture_id}.{ext}",
        alt=alt,
        shows=shows,
        width=width,
        height=height,
        credit=CREDIT,
        lessons=[lesson.id],
        skills=suits,
    )
    return picture, ""


def _short_alt(alt: str) -> str:
    """Alt text cut, if it is over MAX_ALT, at the end of its last full sentence that
    fits. Alt text with no sentence end that fits is given back whole."""
    if len(alt) <= MAX_ALT:
        return alt
    end = max(alt.rfind(mark, 0, MAX_ALT) for mark in (". ", "! ", "? "))
    if end <= 0 and alt[MAX_ALT - 1 : MAX_ALT] in (".", "!", "?"):
        end = MAX_ALT - 1
    return alt[: end + 1] if end > 0 else alt


def _lessons_to_ask(course: Course, lesson_id: str | None) -> list[Lesson]:
    """The one lesson named (asked again, whatever it said before), or every lesson
    with no picture of its own that was not judged to need none."""
    if lesson_id:
        return [lesson_of(course, lesson_id)]
    return [
        lesson
        for unit in course.units
        for lesson in unit.lessons
        if not lesson_has_own_picture(course, lesson)
        and (lesson.picture_plan is None or lesson.picture_plan.wanted)
    ]


def main(
    argv: Sequence[str] | None = None,
    ai: AIClient | None = None,
    commons=None,
    data: Path | None = None,
) -> int:
    """The command. Gives back 0 when it ran (the summary says what was found), and 2
    when it could not start (no such course or lesson, a setting missing) or what it
    found fails the course's check (then nothing is saved)."""
    parser = argparse.ArgumentParser(description="Find real pictures for a course's lessons.")
    parser.add_argument("course", help="the course's folder in data/, or its full path")
    parser.add_argument("--lesson", help="only this lesson (asked again, even if it said no)")
    parser.add_argument("--per-lesson", type=int, default=1, help="pictures to find per lesson")
    parser.add_argument("--budget", type=float, default=0.25, help="the most to spend, in dollars")
    args = parser.parse_args(argv)
    folder = (data or REPO / "data") / args.course  # a full path stays as it is
    try:
        course = load_course(folder / "course.json")
    except (OSError, ValueError) as error:
        print(f"The course could not be read: {error}")
        return 2
    try:
        lessons = _lessons_to_ask(course, args.lesson)
    except ValueError as error:
        print(error)
        return 2
    if not lessons:
        print("Every lesson has a picture of its own, or was judged to need none.")
        return 0
    try:
        if ai is None:
            settings = {**read_env_file(REPO / ".env"), **os.environ}
            settings["GENERATE_BUDGET_USD"] = str(args.budget)
            ai = client_from_env(settings)
    except AIConfigError as error:
        print(error)
        return 2
    commons = commons or Commons()
    for lesson in lessons:
        try:
            found, notes, plan = find_pictures(ai, course, lesson, commons, want=args.per_lesson)
        except (BudgetExceeded, AIUnavailable) as error:
            print(f"Stopped: {error}")
            break
        lesson.picture_plan = plan  # saved either way, so a lesson that said no is not asked again
        course.pictures = [*course.pictures, *(picture for picture, _ in found)]
        faults = validate_course(course, growing=True)
        if faults:  # never save a course that fails its own check
            print("Not saved, the pictures have faults:\n" + "\n".join(faults))
            return 2
        save_course(folder, course, found)
        _report(lesson, plan, found, notes)
        if any(note.startswith("Stopped:") for note in notes):
            break
    spent = getattr(ai, "spent_usd", None)
    if spent is not None:
        print(f"Spent ${spent:.2f}.")
    return 0


def _report(lesson: Lesson, plan: PicturePlan, found: list[Found], notes: list[str]) -> None:
    """Print what was found for one lesson, or why nothing was."""
    stopped = next((note for note in notes if note.startswith("Stopped:")), "")
    if not plan.wanted:
        print(f"{lesson.id}: no picture ({plan.why or 'the AI gave no reason'})")
        return
    plural = "" if len(found) == 1 else "s"
    print(f"{lesson.id}: {len(found)} picture{plural}")
    for picture, _ in found:
        print(f"  {picture.title}, {picture.author} ({picture.licence})")
    if not found:
        for note in [n for n in notes if n != stopped][:4]:
            print(f"  passed over {note}")
    if stopped:
        print(stopped)


if __name__ == "__main__":
    raise SystemExit(main())
