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
the course's sources. --budget sets the most it may spend (25 cents unless set), and
the key may come from the shell as well as the .env file (decided 2026-12-21).

python -m practice_engine.outline --rename-skills <folder> asks the AI to rename a
course's skills as topics, keeping their ids, so problems already written still fit.

How to read this file: see models.py.
"""

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from practice_engine import prompts
from practice_engine.ai import (
    AIClient,
    AIConfigError,
    AIUnavailable,
    BudgetExceeded,
    dollars,
    spent_text,
)
from practice_engine.generate import GenerationFault
from practice_engine.models import Course, Source, load_course, validate_course

# Limits that keep an outline minimal (decided 2026-12-14): a lesson's skills fit in one
# practice session, its notes are a reminder, not the lesson, and a request names a
# part of a subject (a period, a unit), not a whole year of it.
MAX_LESSONS = 12
MAX_SKILLS_PER_LESSON = 4
MIN_NOTES, MAX_NOTES = 2, 4
# The page puts a skill's name in sentences like "you mastered ___", so a name is a
# topic, not an instruction (decided 2026-12-14). These first words mark one.
INSTRUCTION_WORDS = (
    "analyze", "apply", "calculate", "choose", "compare", "connect", "describe",
    "determine", "evaluate", "explain", "find", "identify", "interpret", "solve",
    "trace", "use",
)  # fmt: skip
MAX_NAME_LENGTH = 100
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
    return faults + name_faults({skill.id: skill.name for skill in course.skills})


def name_faults(names: dict[str, str]) -> list[str]:
    """Skill names that would not read well in "you mastered ___": an instruction
    ("Explain why...") instead of a topic, an empty name, or a very long one."""
    faults = []
    for skill_id, name in names.items():
        words = name.split()
        if not words:
            faults.append(f"Skill '{skill_id}' has no name.")
        elif words[0].casefold().strip(",:") in INSTRUCTION_WORDS:
            faults.append(
                f"Skill '{skill_id}' is named as an instruction (\"{name}\"); name it as a "
                f'topic that reads in "you mastered ___", without "{words[0]}".'
            )
        elif len(name) > MAX_NAME_LENGTH:
            faults.append(
                f"Skill '{skill_id}' has a {len(name)}-character name; keep it under "
                f"{MAX_NAME_LENGTH}."
            )
    return faults


def rename_skills(ai: AIClient, course: Course) -> dict[str, str]:
    """New names for the course's skills, as topics, from one AI call (one rewrite if
    a name is faulty). Ids stay the same, so problems already written still fit.
    Raises GenerationFault when the rewrite is faulty too."""
    old = {skill.id: skill.name for skill in course.skills}
    notes: list[str] = []
    for _ in range(2):
        parts = [
            f"The course: {course.title}",
            "Its skills, by id, with their current names:",
            json.dumps(old, ensure_ascii=False, indent=1),
        ]
        if notes:
            parts += ["", "Your last names failed these checks. Fix every one:"]
            parts += [f"- {note}" for note in notes]
        reply = ai.ask(
            "outline", prompts.RENAME_SYSTEM, "\n".join(parts), prompts.rename_schema(list(old))
        )
        given = reply.get("names") if isinstance(reply, dict) else None
        names = {
            skill_id: " ".join(str(given.get(skill_id, "")).split())
            for skill_id in old
            if isinstance(given, dict)
        }
        notes = name_faults(names) if names else ["The reply had no names."]
        if not notes:
            return names
    raise GenerationFault(notes)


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
    parser.add_argument("topic", nargs="?", help='the subject, such as "AP US History, Period 3"')
    parser.add_argument("--out", default=str(REPO / "data"), help="the folder of courses")
    parser.add_argument("--folder", help="the course's folder in --out, and so its id")
    parser.add_argument(
        "--rename-skills", metavar="FOLDER", help="rename the skills of the course in FOLDER"
    )
    parser.add_argument(
        "--budget", type=dollars, default=0.25, help="the most to spend, in dollars"
    )
    args = parser.parse_args(argv)
    if args.rename_skills:
        return _rename_command(Path(args.out) / args.rename_skills, ai, args.budget)
    if not args.topic:
        parser.error("say the subject, or use --rename-skills FOLDER")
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
            ai = _client(args.budget)
        course = draft_outline(ai, args.topic)
    except UnsupportedSubject as why:
        print(f"This subject needs an answer type the practice engine doesn't have yet: {why}")
        print(f"Spent {spent_text(ai)}.")
        return 3
    except GenerationFault as fault:
        print("The outline still had faults after a rewrite:")
        print("\n".join(f"- {line}" for line in fault.faults))
        print(f"Spent {spent_text(ai)}.")
        return 2
    except (AIConfigError, AIUnavailable, BudgetExceeded) as error:
        print(error)
        if ai is not None:
            print(f"Spent {spent_text(ai)}.")
        return 2
    if folder is None:
        folder = Path(args.out) / course.id
    else:
        course.id = folder.name
    if (folder / "course.json").exists():
        print(f"{folder} already has a course; nothing was saved. Move it away to start again.")
        print(f"Spent {spent_text(ai)}.")
        return 2
    sources_file = folder / "sources.json"
    if not sources:
        sources, problem = _read_sources(sources_file)
        if problem:
            print(problem)
            print(f"Spent {spent_text(ai)}.")
            return 2
    course.sources = sources
    faults = validate_course(course, growing=True)
    if faults:
        print("The outline and its sources have faults; nothing was saved:")
        print("\n".join(f"- {line}" for line in faults))
        print(f"Spent {spent_text(ai)}.")
        return 2
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "course.json"
    data = course.model_dump(mode="json")
    saved.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(describe(course))
    if course.source_based and not course.sources:
        print(
            "\nEvery problem in this subject is built around a source, and there are none "
            "yet. Find real ones for each lesson: python -m practice_engine.find_sources "
            f"{folder.name}"
        )
    print(f"\nSaved to {saved} (spent {spent_text(ai)}).")
    return 0


def _client(budget: float) -> AIClient:
    """The real AI client, with its settings from the .env file or the shell (the shell
    wins) and a spending limit of `budget` dollars, like the other commands (decided
    2026-12-21). Raises AIConfigError when a setting is missing."""
    from practice_engine import ai as ai_module

    settings = {**ai_module.read_env_file(REPO / ".env"), **os.environ}
    settings["GENERATE_BUDGET_USD"] = str(budget)
    return ai_module.client_from_env(settings)


def _rename_command(folder: Path, ai: AIClient | None, budget: float) -> int:
    """Rename a saved course's skills as topics and save it again; ids stay the same.
    Gives back 0 when saved and 2 when nothing was changed."""
    path = folder / "course.json"
    try:
        course = load_course(path)
    except (OSError, ValueError) as error:
        print(f"The course could not be read: {error}")
        return 2
    try:
        if ai is None:
            ai = _client(budget)
        names = rename_skills(ai, course)
    except GenerationFault as fault:
        print("The new names still had faults; nothing was changed:")
        print("\n".join(f"- {line}" for line in fault.faults))
        print(f"Spent {spent_text(ai)}.")
        return 2
    except (AIConfigError, AIUnavailable, BudgetExceeded) as error:
        print(error)
        if ai is not None:
            print(f"Spent {spent_text(ai)}.")
        return 2
    for skill in course.skills:
        if names[skill.id] != skill.name:
            print(f"- {skill.name}\n  -> {names[skill.id]}")
        skill.name = names[skill.id]
    faults = validate_course(course, growing=True)
    if faults:
        print("The renamed course has faults; nothing was changed:\n" + "\n".join(faults))
        print(f"Spent {spent_text(ai)}.")
        return 2
    temporary = path.with_name("course.json.tmp")
    data = json.dumps(course.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
    temporary.write_text(data, encoding="utf-8")
    temporary.replace(path)
    print(f"\nSaved to {path} (spent {spent_text(ai)}).")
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
