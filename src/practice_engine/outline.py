"""A minimal outline for a new subject, drafted by the AI and checked by code (T7h).

For a subject a student wants to learn ("AP US History, Period 3"), one AI call drafts
the course's units, lessons and skills (with the subject's general skills, practiced
across lessons), the kinds of step that suit it, and whether each problem is built
around a source. There are no problems yet: those are written afterwards, lesson by
lesson (generate.py). When the subject cannot be practiced with the kinds of step the
engine can check (an instrument, pronunciation), the answer is a plain "this subject
needs an answer type the practice engine doesn't have yet" (decided 2026-11-29).

An outline is checked like a course, except that it has no problems yet, plus a few
rules of its own that keep it minimal: lesson material is Grassroot's job, so an
outline only says what a student practices. A faulty outline is sent back once with
its faults as notes, then refused.

Run it with: python -m practice_engine.outline "AP US History, Period 3"
It saves data/<course id>/course.json and never overwrites a course that exists. With
--folder, the course goes in that folder of data/ and takes its name as its id. Real
sources checked by hand (sources.json in that folder: the AI never writes one) become
the course's sources.

How to read this file: see models.py.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from practice_engine import prompts
from practice_engine.ai import AIClient, AIConfigError, AIUnavailable, BudgetExceeded
from practice_engine.generate import GenerationFault
from practice_engine.models import Course, Source, validate_course

# Limits that keep an outline minimal (decided 2026-12-14): a lesson's skills fit in one
# practice session, its notes are a reminder, not the lesson, and a request names a
# part of a subject (a period, a unit), not a whole year of it.
MAX_LESSONS = 12
MAX_SKILLS_PER_LESSON = 4
MIN_NOTES, MAX_NOTES = 2, 4
REPO = Path(__file__).resolve().parents[2]


class UnsupportedSubject(Exception):
    """The subject cannot be practiced with the kinds of step the engine can check.
    The message says why, in one plain sentence."""


def outline_faults(course: Course) -> list[str]:
    """The course checker's complaints about an outline, a course with no problems
    yet, plus the rules that keep it minimal."""
    faults = validate_course(course, growing=True)
    if not course.units:
        faults.append("The outline has no units.")
    lessons = [lesson for unit in course.units for lesson in unit.lessons]
    if len(lessons) > MAX_LESSONS:
        faults.append(
            f"The outline has {len(lessons)} lessons; keep to at most {MAX_LESSONS} lessons, "
            "the part of the subject the request names."
        )
    for lesson in lessons:
        where = f"Lesson '{lesson.id}'"
        if len(lesson.skills) > MAX_SKILLS_PER_LESSON:
            faults.append(
                f"{where} teaches {len(lesson.skills)} skills; a lesson has at most "
                f"{MAX_SKILLS_PER_LESSON} skills."
            )
        if not MIN_NOTES <= len(lesson.notes) <= MAX_NOTES:
            faults.append(
                f"{where} has {len(lesson.notes)} notes; a lesson needs {MIN_NOTES} to "
                f"{MAX_NOTES} notes on what it teaches."
            )
    return faults


def draft_outline(ai: AIClient, topic: str) -> Course:
    """One AI call drafts the outline for `topic`; a faulty one gets one rewrite with
    its faults as notes. Raises UnsupportedSubject when the subject does not fit the
    engine, and GenerationFault when the rewrite is faulty too."""
    notes: list[str] = []
    previous: dict | None = None
    for _ in range(2):
        parts = [f"The subject: {topic}"]
        if notes:
            parts += ["", "Your last outline failed these checks. Fix every one:"]
            parts += [f"- {note}" for note in notes]
        if previous is not None:
            parts += ["", "Your last outline:", json.dumps(previous, ensure_ascii=False, indent=1)]
        reply = ai.ask(
            "outline", prompts.OUTLINE_SYSTEM, "\n".join(parts), prompts.outline_schema()
        )
        if isinstance(reply, dict) and reply.get("fits") is False:
            why = str(reply.get("why_not") or "").strip() or "no reason was given."
            raise UnsupportedSubject(why)
        try:
            course = _course_from_reply(reply)
        except GenerationFault as fault:
            notes, previous = fault.faults, _course_part(reply)
            continue
        notes = outline_faults(course)
        if not notes:
            return course
        previous = _course_part(reply)
    raise GenerationFault(notes)


def _course_part(reply: object) -> dict | None:
    course = reply.get("course") if isinstance(reply, dict) else None
    return course if isinstance(course, dict) else None


def _course_from_reply(reply: object) -> Course:
    """The reply as a Course with no problems. Raises GenerationFault, in plain words, if it does
    not have the outline's shape."""
    course = _course_part(reply)
    if course is None or not isinstance(reply, dict):
        raise GenerationFault(["outline: the reply has no course."])
    data = {
        **course,
        "problems": [],
        "step_kinds": list(reply.get("step_kinds") or []),
        "source_based": bool(reply.get("source_based")),
        "left_out": str(reply.get("left_out") or "").strip(),
    }
    try:
        return Course.model_validate(data)
    except ValidationError as error:
        raise GenerationFault(
            [
                f"outline: {' '.join(str(part) for part in fault['loc'])} {fault['msg']}."
                for fault in error.errors()
            ]
        ) from None


def describe(course: Course) -> str:
    """The outline in a few plain lines, for the person who asked for it."""
    names = {skill.id: skill.name for skill in course.skills}
    lines = [course.title]
    kinds = ", ".join(course.step_kinds) or "any"
    lines.append(
        f"Kinds of step: {kinds}. Built around sources: {'yes' if course.source_based else 'no'}."
    )
    general = [skill.name for skill in course.skills if skill.general]
    if general:
        lines.append("General skills: " + "; ".join(general) + ".")
    for unit in course.units:
        lines.append(f"\n{unit.title}")
        for lesson in unit.lessons:
            lines.append(f"  {lesson.title}")
            lines += [f"    - {names.get(skill, skill)}" for skill in lesson.skills]
    if course.left_out:
        lines.append(f"\nLeft out: {course.left_out}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, ai: AIClient | None = None) -> int:
    """The command. Gives back 0 when the outline is saved, 2 when it was not (a
    course already there, a setting missing, the service down, a faulty outline), and
    3 when the subject needs an answer type the engine does not have."""
    parser = argparse.ArgumentParser(description="Draft a minimal outline for a new subject.")
    parser.add_argument("topic", help='the subject, such as "AP US History, Period 3"')
    parser.add_argument("--out", default=str(REPO / "data"), help="the folder of courses")
    parser.add_argument("--folder", help="the course's folder in --out, and so its id")
    args = parser.parse_args(argv)
    if args.folder is not None and validate_course(
        Course(id=args.folder, title="x", skills=[], problems=[]), growing=True
    ) != ["The course has no skills."]:
        print(f"'{args.folder}' cannot be a course folder: use lowercase words and hyphens.")
        return 2
    folder = Path(args.out) / args.folder if args.folder else None
    if folder is not None and (folder / "course.json").exists():
        print(f"{folder} already has a course; nothing was saved. Move it away to start again.")
        return 2
    sources: list[Source] = []
    if folder is not None:  # checked before paying for an outline (review 2026-12-14)
        sources, problem = _read_sources(folder / "sources.json")
        if problem:
            print(problem)
            return 2
    try:
        if ai is None:
            from practice_engine.ai import client_from_env, read_env_file

            ai = client_from_env(read_env_file(REPO / ".env"))
        course = draft_outline(ai, args.topic)
    except UnsupportedSubject as why:
        print(f"This subject needs an answer type the practice engine doesn't have yet: {why}")
        return 3
    except GenerationFault as fault:
        print("The outline still had faults after a rewrite:")
        print("\n".join(f"- {line}" for line in fault.faults))
        return 2
    except (AIConfigError, AIUnavailable, BudgetExceeded) as error:
        print(error)
        return 2
    if folder is None:
        folder = Path(args.out) / course.id
    else:
        course.id = folder.name
    if (folder / "course.json").exists():
        print(f"{folder} already has a course; nothing was saved. Move it away to start again.")
        return 2
    sources_file = folder / "sources.json"
    if not sources:
        sources, problem = _read_sources(sources_file)
        if problem:
            print(problem)
            return 2
    course.sources = sources
    faults = validate_course(course, growing=True)
    if faults:
        print("The outline and its sources have faults; nothing was saved:")
        print("\n".join(f"- {line}" for line in faults))
        return 2
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "course.json"
    data = course.model_dump(mode="json")
    saved.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(describe(course))
    if course.source_based and not course.sources:
        print(
            "\nEvery problem in this subject is built around a source, and there are none "
            f"yet: put real ones, copied word for word, in {sources_file}."
        )
    print(f"\nSaved to {saved} (spent ${ai.spent_usd:.2f}).")
    return 0


def _read_sources(path: Path) -> tuple[list[Source], str]:
    """The sources in `path` (none if there is no such file), and what is wrong with
    them, or "" when nothing is."""
    if not path.is_file():
        return [], ""
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
        sources = [Source.model_validate(item) for item in items]
    except (ValueError, TypeError) as error:
        return [], f"{path} could not be read: {error}"
    shell = Course(id="sources", title="x", skills=[], problems=[], sources=sources)
    faults = [f for f in validate_course(shell, growing=True) if f != "The course has no skills."]
    if faults:
        return [], f"{path} has faults; nothing was spent:\n" + "\n".join(f"- {f}" for f in faults)
    return sources, ""


if __name__ == "__main__":
    raise SystemExit(main())
