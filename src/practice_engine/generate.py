"""An AI writes practice problems for a lesson, and only checked ones are kept (T7f).

The steps, for one lesson (decided 2026-11-29):

1. brainstorm: the AI lists many different problem ideas for the lesson.
2. choose_ideas: the AI picks a varied set; code then makes sure the set practices
   every one of the lesson's skills and spreads from easy to hard.
3. write_problem: the AI writes one idea as a problem in the course format. It
   designs the steps itself, including whether a "which approach?" step belongs.
4. check_problem: the four automatic checks, cheapest first (generation_checks.py).
5. make_problem: write, check, and rewrite with the faults as notes, up to
   MAX_REWRITES times, plus up to MAX_SMALL_FIXES times for faults the code finds by
   itself; a problem that still fails is dropped. Every try's faults go into a
   ProblemReport, so a run can be read afterwards.

The AI's reply comes in a shape the AI service's strict mode accepts (see
prompts.writer_schema); problem_from_reply turns it into a Problem, and
problem_to_reply does the reverse, for the example problem shown to the writer.

Running out of budget, or the service being down, is not a fault of the problem: it
stops the work (BudgetExceeded, AIUnavailable from ai.py) and the caller decides what
to keep. Writing problems live, while a student practices, is step T7g.

A problem may be built around one of the course's sources (T7h2) or pictures (T7h6),
never both. A picture's saved copy is read from the course's folder (`folder`) and
sent to the writer, the solver and the reviewer; with no folder, no picture is offered.

Run it for one lesson with:
    python -m practice_engine.generate ap-us-history-period-3 --lesson <id> --count 3
It writes up to --count problems within --budget dollars, keeps those that pass in
data/generated/<course folder>/problems.json (where the page finds them), and says
what happened to each idea.

How to read this file: see models.py.
"""

import argparse
import json
import math
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from practice_engine import prompts
from practice_engine.abilities import ability_ids
from practice_engine.ai import (
    AIClient,
    AIConfigError,
    AIUnavailable,
    BudgetExceeded,
    Image,
    client_from_env,
    dollars,
    read_env_file,
    spent_text,
)
from practice_engine.checking import ASKS_A_YEAR
from practice_engine.formulas import FormulaError, evaluate, parse
from practice_engine.generation_checks import (
    ability_faults,
    caption_faults,
    hint_pointers,
    hint_word_faults,
    picture_needed_faults,
    quote_faults,
    resolve_faults,
    review_faults,
    rule_faults,
    source_needed_faults,
)
from practice_engine.models import (
    STEP_KINDS,
    TEMPLATE_TOLERANCE,
    Course,
    Lesson,
    Picture,
    Problem,
    Source,
    general_skills,
    generated_file,
    is_template,
    load_course,
    picture_path,
    read_picture,
    validate_course,
)

# How many ideas the AI brainstorms for a lesson, and how many become problems: enough
# that a student meets no exact repeat for a few days (decided 2026-11-29).
IDEAS_PER_LESSON = 12
PROBLEMS_PER_LESSON = 6
# How many ideas are asked for again when a lesson has a picture and no idea uses it.
PICTURE_IDEAS = 4
# A problem that fails its checks is rewritten at most this many times, then dropped.
MAX_REWRITES = 2
# Faults the code finds by itself (a reply in the wrong shape, a right option far longer
# than the others) are fixed first, up to this many times, without using up a rewrite: no
# AI check has seen the problem yet. In the agent test runs of 2026-12-22, 13 of 96 failed
# versions had only such faults, and 3 problems were dropped on one.
MAX_SMALL_FIXES = 2
# The longest problem id made from a title, in characters.
_MAX_ID = 40
REPO = Path(__file__).resolve().parents[2]
# The fault for a problem on a picture whose saved copy is not in the course's folder.
MISSING_PICTURE = "problem: its picture's file is missing from the course folder."


class GenerationFault(Exception):
    """The AI's reply could not be made into a problem. `faults` says why, one plain
    sentence each, so they can go back to the writer as notes."""

    def __init__(self, faults: list[str]) -> None:
        super().__init__("; ".join(faults))
        self.faults = faults


class Idea(BaseModel):
    """One problem idea, before it is written."""

    title: str
    setting: str
    asks: str  # what the problem asks the student to find or decide
    skills: list[str]
    difficulty: int  # 1 easy, 2 medium, 3 hard
    twist: str  # what makes it different: "a graph to read", "find the mistake", ...
    source: str = ""  # the id of the course source it is built around, if any
    picture: str = ""  # the id of the course picture it is built around, if any


class ProblemReport(BaseModel):
    """What happened to one idea: each try's faults (an empty list is the try that
    passed), whether a problem was kept, and for a dropped one its last checked
    version, so a person can see why it failed."""

    id: str
    idea: Idea
    status: Literal["passed", "dropped"]
    tries: list[list[str]]
    last_draft: dict | None = None


def lesson_of(course: Course, lesson_id: str) -> Lesson:
    """The lesson with this id. Stops with a plain message if there is none."""
    for unit in course.units:
        for lesson in unit.lessons:
            if lesson.id == lesson_id:
                return lesson
    raise ValueError(f"The course has no lesson '{lesson_id}'.")


def taught_skills(course: Course, lesson: Lesson) -> set[str]:
    """The skills a problem for this lesson may use: the lesson's own, every earlier
    lesson's (in course order), and the general ones."""
    taught = set(general_skills(course))
    for unit in course.units:
        for each in unit.lessons:
            taught.update(each.skills)
            if each.id == lesson.id:
                return taught
    return taught | set(lesson.skills)


def source_of(course: Course, source_id: str | None) -> Source | None:
    """The course's source with this id, or None."""
    return next((s for s in course.sources if source_id and s.id == source_id), None)


def lesson_sources(course: Course, lesson: Lesson) -> list[Source]:
    """The sources a lesson's problems may be built around: those found for it
    (find_sources.py) and those tagged for no lesson, which may serve any."""
    return [s for s in course.sources if not s.lessons or lesson.id in s.lessons]


def picture_of(course: Course, picture_id: str | None) -> Picture | None:
    """The course's picture with this id, or None."""
    return next((p for p in course.pictures if picture_id and p.id == picture_id), None)


def lesson_pictures(
    course: Course, lesson: Lesson, folder: Path | None = None, *, saved_only: bool = False
) -> list[Picture]:
    """The pictures a lesson's problems may be built around: those found for it
    (find_pictures.py) and those tagged for no lesson. With `saved_only`, only those
    whose saved copy is in the course `folder`, since a problem on a picture nobody can
    see cannot be checked or shown."""
    pictures = [p for p in course.pictures if not p.lessons or lesson.id in p.lessons]
    if saved_only:
        pictures = [p for p in pictures if picture_saved(folder, p)]
    return pictures


def picture_saved(folder: str | Path | None, picture: Picture) -> bool:
    """Whether the picture's saved copy is in the course folder."""
    if folder is None:
        return False
    try:
        return picture_path(Path(folder), picture).is_file()
    except ValueError:
        return False


def _pictures_text(course: Course, pictures: list[Picture]) -> str:
    """Pictures for a brainstorm: id, title, maker, what it shows, the skills it suits."""
    names = {skill.id: skill.name for skill in course.skills}
    lines = ["Pictures to build problems around (id: title, maker, date, then what it shows):"]
    for picture in pictures:
        suits = ", ".join(names.get(s, s) for s in picture.skills)
        line = f"- {picture.id}: {picture.title}, {picture.author}"
        line += f" ({picture.date})" if picture.date else ""
        lines += [line + (f" (suits: {suits})" if suits else ""), picture.shows]
    return "\n".join(lines)


def _caption(picture: Picture) -> str:
    """The caption the page prints under a picture: title, maker (date) and licence."""
    who = f"{picture.author} ({picture.date})" if picture.date else picture.author
    return f"{picture.title} · {who} · {picture.licence}"


def _idea_data(idea: Idea) -> dict:
    """An idea as JSON data for a prompt; an idea with no picture reads as before."""
    return idea.model_dump(exclude=set() if idea.picture else {"picture"})


def _sources_text(course: Course, sources: list[Source]) -> str:
    """Sources for a brainstorm: id, who, when, the lesson skills it suits, and the words."""
    names = {skill.id: skill.name for skill in course.skills}
    lines = ["Sources to build problems around (id: author, title, date, then its text):"]
    for source in sources:
        suits = ", ".join(names.get(s, s) for s in source.skills)
        line = f"- {source.id}: {source.author}, {source.title} ({source.date})"
        lines += [line + (f" (suits: {suits})" if suits else ""), source.text]
    return "\n".join(lines)


def _ordered_skills(course: Course, allowed: set[str]) -> list[str]:
    """The allowed skill ids in course order, so prompts and schemas are stable."""
    return [skill.id for skill in course.skills if skill.id in allowed]


def _lesson_text(course: Course, lesson: Lesson) -> str:
    """The course, the lesson, what it teaches, and the skills a problem may use."""
    lines = [
        f"Course: {course.title}",
        f"Lesson: {lesson.title}",
        "What the lesson teaches:",
        *(f"- {note}" for note in lesson.notes),
        "",
        _skills_text(course, lesson),
    ]
    return "\n".join(lines)


def _skills_text(course: Course, lesson: Lesson) -> str:
    """The skills a problem may use, by id and name, and where each is taught. The
    writer and the reviewer read the same list."""
    taught = taught_skills(course, lesson)
    general = general_skills(course)
    lines = ["Skills (id: name):"]
    for skill in course.skills:
        if skill.id not in taught:
            continue
        if skill.id in lesson.skills:
            where = "this lesson"
        elif skill.id in general:
            where = "general, practiced across lessons"
        else:
            where = "an earlier lesson"
        lines.append(f"- {skill.id}: {skill.name} ({where})")
    return "\n".join(lines)


def brainstorm(
    ai: AIClient,
    course: Course,
    lesson: Lesson,
    count: int = IDEAS_PER_LESSON,
    focus: str | None = None,
    difficulty: int | None = None,
    avoid: Sequence[str] = (),
    *,
    folder: Path | None = None,
    dropped: list[str] | None = None,
) -> list[Idea]:
    """One AI call lists `count` different ideas for the lesson. Ideas that use a skill
    not taught yet, that practice none of the lesson's own skills, or that repeat an
    earlier idea's title are thrown away. With `focus` (a skill id), every idea must
    practice that skill (others are thrown away), and `difficulty` (1 to 3) asks for
    ideas that hard. `avoid` lists titles of problems that already exist. The lesson's
    pictures saved in the course `folder` are offered too; an idea names a source or a
    picture, never both. When no idea on a picture is left, one more call asks for some
    (not with `focus`: live writing needs one idea, on any kind of problem). Why each
    idea was thrown away is added to `dropped`, a plain line each, if it is given."""
    taught = taught_skills(course, lesson)
    user = (
        _lesson_text(course, lesson) + f"\n\nList {count} different problem ideas for this lesson."
    )
    if focus is not None:
        level = f", at difficulty {difficulty}" if difficulty is not None else ""
        user += f"\nEvery idea must practice {focus}{level}."
    if avoid:
        user += "\nProblems that already exist (do not repeat their ideas):\n"
        user += "\n".join(f"- {title}" for title in avoid)
    sources = lesson_sources(course, lesson)
    pictures = lesson_pictures(course, lesson, folder, saved_only=True)
    if focus is not None and focus in lesson.skills and focus not in general_skills(course):
        # Only sources and pictures that suit the skill asked for (review, 2026-12-15:
        # otherwise live writing paid again and again for ideas that could never
        # practice it).
        sources = [s for s in sources if not s.skills or focus in s.skills]
        pictures = [p for p in pictures if not p.skills or focus in p.skills]
    if course.source_based and not sources and not pictures:
        return []
    source_ids = [source.id for source in sources]
    picture_ids = [picture.id for picture in pictures]
    if source_ids:
        user += "\n\n" + _sources_text(course, sources)
        if course.source_based and not picture_ids:
            user += (
                "\nEvery idea is built around one of these sources: name its id. Choose"
                " one from this lesson's time and topic; use one from another lesson"
                " only for an idea that compares it with this lesson's. An idea practices"
                " only the lesson skills its source suits, where the source names them."
            )
        elif course.source_based:
            # The source rules hold whether or not the lesson has pictures too
            # (review, 2026-12-16).
            user += (
                "\nAn idea built around a source names its id. Choose a source from this"
                " lesson's time and topic; use one from another lesson only for an idea"
                " that compares it with this lesson's. An idea practices only the lesson"
                " skills its source suits, where the source names them."
            )
    if picture_ids:
        user += "\n\n" + _pictures_text(course, pictures)
        user += (
            "\nThese pictures were found for this lesson because reading them helps a"
            " student learn it. Build at least a third of the ideas around one of them:"
            ' name its id in "picture". Its steps then ask what can be read only from'
            " the picture (its labels, numbers, places, shapes or message). Reading is"
            " not finding a label: a step asks what the picture shows or implies (a cause,"
            " an effect, a comparison, what would happen in a new case), so the student"
            " reasons from it. Point to a part by its mark or its place (the part marked"
            " 4, the figure on the left), not its name, and ask something whose answer"
            " changes with which part it is. An idea"
            " names a source or a picture, never both, and practices only the lesson"
            " skills its picture suits, where the picture names them. Each picture's title"
            " is printed under it, so every student reads it. It may name the topic, and"
            " ideas on that topic are welcome; only leave out a question that someone who"
            " read the title and never saw the picture could answer."
        )
        if course.source_based:
            user += (
                "\nEvery idea is built around one source or one picture: name its id."
                " Choose one from this lesson's time and topic."
            )
    schema = prompts.ideas_schema(_ordered_skills(course, taught), source_ids, picture_ids)
    kept: list[Idea] = []

    def keep_usable(reply: object) -> None:
        for item in _list_in(reply, "ideas"):
            try:
                idea = _suited(course, lesson, Idea.model_validate(item))
            except ValidationError:
                why, title = "it does not have an idea's shape", str(item)[:80]
            else:
                why, title = _unusable(course, lesson, idea, kept, focus, picture_ids), idea.title
            if not why:
                kept.append(idea)
            elif dropped is not None:
                dropped.append(f"'{title}': {why}.")

    reply = ai.ask("ideas", prompts.IDEAS_SYSTEM, user, schema)
    keep_usable(reply)
    if picture_ids and focus is None and not any(idea.picture for idea in kept):
        # Real run (2026-12-21): the lesson's picture got no idea, with nothing to say why.
        listed = [i for i in _list_in(reply, "ideas") if isinstance(i, dict)]
        titles = "; ".join(str(item.get("title")) for item in listed)
        user += (
            f"\n\nNone of these ideas, listed already, can be used on a picture: {titles}."
            f" This time list only {PICTURE_IDEAS} new ideas, every one built around one of"
            " the pictures above and practicing a skill of this lesson that its picture suits."
        )
        keep_usable(ai.ask("ideas", prompts.IDEAS_SYSTEM, user, schema))
    return kept


def _unusable(
    course: Course,
    lesson: Lesson,
    idea: Idea,
    kept: list[Idea],
    focus: str | None,
    picture_ids: list[str],
) -> str:
    """Why an idea cannot be used for the lesson, or "" when it can. `kept` are the
    ideas before it, and `picture_ids` the pictures it may name."""
    taught = taught_skills(course, lesson)
    skills = set(idea.skills)
    if not skills & set(lesson.skills):
        return "it practices no skill of this lesson that its source or picture suits"
    if not skills <= taught:
        return "it uses a skill not taught yet"
    if idea.title.casefold() in {other.title.casefold() for other in kept}:
        return "an earlier idea has its title"
    if focus is not None and focus not in skills:
        return f"it does not practice {focus}"
    if idea.source and source_of(course, idea.source) is None:
        return "it names no source of the course"
    if idea.picture and idea.source:
        return "it names both a source and a picture"
    if idea.picture and idea.picture not in picture_ids:
        return "it names no picture of this lesson"
    if course.source_based and not idea.source and not idea.picture:
        return "it is built around no source or picture"
    return ""


def _suited(course: Course, lesson: Lesson, idea: Idea) -> Idea:
    """The idea without any of the lesson's own skills its source or picture does not
    suit (real run 2026-12-15: a passage on factory towns cannot practice women's
    factory work)."""
    used = source_of(course, idea.source) or picture_of(course, idea.picture)
    if used is None or not used.skills:
        return idea
    unsuited = set(lesson.skills) - set(used.skills) - general_skills(course)
    return idea.model_copy(update={"skills": [s for s in idea.skills if s not in unsuited]})


def choose_ideas(
    ai: AIClient,
    course: Course,
    lesson: Lesson,
    ideas: list[Idea],
    keep: int = PROBLEMS_PER_LESSON,
) -> list[Idea]:
    """One AI call picks the most varied, most useful `keep` ideas. Code then repairs
    the set: unknown titles are ignored, a short list is topped up, every lesson skill
    some idea practices gets an idea that practices it, and easy, medium and hard are
    all there when the ideas allow. Never more than `keep`. The repair swaps one idea
    at a time, so in rare cases where only swapping two would cover a skill, that
    skill stays uncovered (the lesson's report shows it)."""
    listed = [_idea_data(idea) for idea in ideas]
    user = (
        _lesson_text(course, lesson)
        + f"\n\nChoose the best {keep} of these ideas:\n"
        + json.dumps(listed, ensure_ascii=False, indent=1)
    )
    if any(idea.picture for idea in ideas):
        user += (
            '\n\nAn idea with a "picture" is built around a real picture found for this '
            "lesson because reading it helps a student learn. Choose at least one idea "
            "built on a picture."
        )
    reply = ai.ask("choose", prompts.CHOOSE_SYSTEM, user, prompts.choose_schema())
    by_title = {idea.title.casefold(): idea for idea in ideas}
    chosen: list[Idea] = []
    for title in _list_in(reply, "titles"):
        idea = by_title.get(str(title).casefold())
        if idea is not None and idea not in chosen and len(chosen) < keep:
            chosen.append(idea)

    # Every lesson skill some idea practices gets an idea in the set.
    for skill in lesson.skills:
        if skill in _skills_of(chosen):
            continue
        for idea in ideas:
            if idea not in chosen and skill in idea.skills:
                if _put_in(chosen, idea, keep, _skills_of(chosen) & set(lesson.skills)):
                    break
    # Easy, medium and hard, when the ideas allow, without losing a lesson skill.
    if keep >= 3:
        for level in (1, 2, 3):
            if level in {idea.difficulty for idea in chosen}:
                continue
            for idea in ideas:
                if idea not in chosen and idea.difficulty == level:
                    keeps = _skills_of(chosen) & set(lesson.skills)
                    if _put_in(chosen, idea, keep, keeps, spare_levels=True):
                        break
    # At least one idea on a picture, when there is one: the lesson's picture was
    # found because it helps learning (real run 2026-12-16: none was chosen).
    if not any(idea.picture for idea in chosen):
        keeps = _skills_of(chosen) & set(lesson.skills)
        for idea in ideas:
            if idea.picture and _swap_in(chosen, idea, keep, keeps):
                break
    # Top up a short list with the ideas not chosen, in the brainstorm's order.
    for idea in ideas:
        if len(chosen) >= keep:
            break
        if idea not in chosen:
            chosen.append(idea)
    return chosen


def _list_in(reply: object, name: str) -> list:
    """The list `reply[name]`, or an empty list if the reply has no such list."""
    found = reply.get(name) if isinstance(reply, dict) else None
    return found if isinstance(found, list) else []


def _skills_of(ideas: list[Idea]) -> set[str]:
    return {skill for idea in ideas for skill in idea.skills}


def _put_in(
    chosen: list[Idea], new: Idea, keep: int, keeps: set[str], spare_levels: bool = False
) -> bool:
    """Add `new` to `chosen` if there is room; otherwise put it in place of the last
    chosen idea whose loss leaves every skill in `keeps` practiced (and, with
    `spare_levels`, whose difficulty another chosen idea also has). False if no
    idea can make way."""
    if len(chosen) < keep:
        chosen.append(new)
        return True
    levels = [idea.difficulty for idea in chosen]
    for index in range(len(chosen) - 1, -1, -1):
        if spare_levels and levels.count(chosen[index].difficulty) < 2:
            continue
        if keeps <= _skills_of(chosen[:index] + chosen[index + 1 :] + [new]):
            chosen[index] = new
            return True
    return False


def _swap_in(chosen: list[Idea], new: Idea, keep: int, keeps: set[str]) -> bool:
    """Like _put_in, but first tries to take the place of an idea of the same
    difficulty, so the spread of easy, medium and hard is kept."""
    for index in range(len(chosen) - 1, -1, -1):
        same_level = chosen[index].difficulty == new.difficulty
        if same_level and keeps <= _skills_of(chosen[:index] + chosen[index + 1 :] + [new]):
            chosen[index] = new
            return True
    return _put_in(chosen, new, keep, keeps)


def _free_id(title: str, taken_ids: set[str]) -> str:
    """The title as lowercase words joined by "_", with _2, _3, ... added until it is
    not already taken."""
    base = re.sub(r"[^a-z0-9]+", "_", title.casefold()).strip("_") or "problem"
    if len(base) > _MAX_ID:
        base = base[:_MAX_ID].rsplit("_", 1)[0] or base[:_MAX_ID]
    candidate, number = base, 2
    while candidate in taken_ids:
        candidate, number = f"{base}_{number}", number + 1
    return candidate


def _example(course: Course, lesson: Lesson) -> Problem | None:
    """One of the course's own problems to show the writer the format: a template, if
    there is one, with the most kinds of step. Among equals, the one with the fewest
    hints that point at the right option, since the writer copies what it sees (agent
    test run, 2026-12-22), then one from this lesson."""
    candidates = [p for p in course.problems if is_template(p)] or course.problems
    if not candidates:
        return None

    def score(problem: Problem) -> tuple[int, int, int]:
        kinds = len({step.kind for step in problem.steps})
        mine = any(step.skill in lesson.skills for step in problem.steps)
        return (kinds, -len(hint_pointers(problem)), int(mine))

    return max(candidates, key=score)


def _example_reply(example: Problem) -> dict:
    """The example in the writer's reply shape, leaving out any empty ability: a step
    written before abilities existed must not show the writer an empty one, against
    house rule 12 (found in review, 2026-12-21)."""
    reply = problem_to_reply(example)
    for step in reply["steps"]:
        if not step["ability"]:
            del step["ability"]
    return reply


def write_problem(
    ai: AIClient,
    course: Course,
    lesson: Lesson,
    idea: Idea,
    taken_ids: set[str],
    notes: Sequence[str] = (),
    previous: Problem | None = None,
    earlier: Sequence[str] = (),
    *,
    folder: Path | None = None,
) -> Problem:
    """One AI call writes `idea` as a problem. `notes` are the faults of a failed try
    and `previous` that try, so the writer fixes them; `earlier` are the faults of
    tries before it, so a fix does not bring one back. The problem is marked as
    generated and gets an id made from the idea's title that is not in `taken_ids`.
    An idea built on a picture sends the writer the picture itself, read from the
    course `folder`. A reply that cannot be made into a problem, or a picture whose
    saved copy is missing, raises GenerationFault."""
    taught = taught_skills(course, lesson)
    picture = picture_of(course, idea.picture)
    images: list[Image] = []
    if picture is not None:
        image = read_picture(folder, picture)
        if image is None:
            raise GenerationFault([MISSING_PICTURE])
        images.append(image)
    parts = [
        _lesson_text(course, lesson),
        "",
        "The idea to write:",
        json.dumps(_idea_data(idea), ensure_ascii=False, indent=1),
        "",
        prompts.abilities_text(),
    ]
    source = source_of(course, idea.source)
    if source is not None:
        parts += [
            "",
            "The source this problem is built around. The page shows it above the problem, "
            "with its credit, exactly as given here: never rewrite it, add to it, or put "
            "words in its author's mouth. Quote it only word for word.",
            json.dumps(source.model_dump(exclude={"url"}), ensure_ascii=False, indent=1),
        ]
    if picture is not None:
        parts += [
            "",
            "The picture this problem is built around is attached. The page shows it above "
            "the problem, and its title is shown under it with its credit.",
            f'Under it every student reads: "{_caption(picture)}"',
            # Real run (2026-12-17): "Atherosclerosis diagram" named a disease, and so
            # its cause, which the steps asked for (decided 2026-12-21). Leaving out all
            # that a title implies left nothing to ask (review, 2026-12-22).
            "This caption comes from Commons and can never change. It may name the topic, "
            "but a step that uses the picture may not be one that someone who knows the "
            "lesson and has read the caption, but never saw the picture, could answer (a "
            "disease named in the title tells them its cause). A step on the same topic is "
            "fine when its answer rests on a detail only the picture shows: which part, "
            "where, how many, which is larger, what joins what.",
            "Every step that uses it must need the picture to "
            "answer: ask what it shows. Never say in words what the picture shows (its "
            "labels, numbers, shapes or message) in the problem's text or a step's "
            "question; options and explanations may name it. A student who cannot see the "
            "picture hears its alt text and full description (shows) instead, so ask only "
            "about details those give. Any number a student reads off the picture is fixed: "
            "never make it a changing number, and never state a number that differs from "
            "the picture. Where the "
            "picture has words on it, each step's explanation quotes the ones that show "
            "the answer. Its record, "
            "with what was seen in it:",
            json.dumps(
                picture.model_dump(exclude={"file", "url", "licence_url", "lessons"}),
                ensure_ascii=False,
                indent=1,
            ),
        ]
    example = _example(course, lesson)
    if example is not None:
        parts += [
            "",
            "An example of a finished problem, to show the format (a different idea; do not "
            "copy it, and where it differs from the house rules, follow the rules):",
            json.dumps(_example_reply(example), ensure_ascii=False, indent=1),
        ]
    if notes:
        parts += ["", "Your last version failed these checks. Fix every one:"]
        parts += [f"- {note}" for note in notes]
        # Agent test run, 2026-12-22: a dropped history problem kept the same text for 3
        # tries, so its first step went on asking for a cause the text had given.
        parts += [
            "When a note says a step is recall, plugging in, a repeat, or already said, ask "
            "a different question or take the answer out of the problem's text: new wording "
            "is not enough. When a note only says that a step needs another tag, and names "
            "one on the lists, change the tag and leave that step's words as they are. Then "
            "make your last check again on every step you changed."
        ]
    if earlier:
        # Found in the US History run of 2026-12-14: a giveaway fixed on the second
        # try came back on the third.
        parts += ["", "Earlier versions failed these too. Make sure none comes back:"]
        parts += [f"- {note}" for note in earlier]
    if previous is not None:
        parts += [
            "",
            "Your last version:",
            json.dumps(problem_to_reply(previous), ensure_ascii=False, indent=1),
        ]
    reply = ai.ask(
        "write",
        prompts.WRITER_SYSTEM,
        "\n".join(parts),
        prompts.writer_schema(_ordered_skills(course, taught), course.step_kinds or STEP_KINDS),
        images=images,
    )
    problem = problem_from_reply(reply, _free_id(idea.title, taken_ids))
    problem.generated = True
    problem.source = source.id if source is not None else None
    problem.picture = picture.id if picture is not None else None
    _fair_tolerances(problem)
    return problem


def _fair_tolerances(problem: Problem) -> None:
    """Number steps count within at least TEMPLATE_TOLERANCE (2%) of the answer, so a
    right answer rounded differently (12.3 for 12.25) is not marked wrong.

    A template's own tolerance is dropped: one fixed allowance cannot fit every version
    (real run 2026-12-15: "within 10 N" on answers near 5000 N failed a 3-figure answer),
    and without it each version allows 2% of its own answer. A fixed problem keeps a
    wider allowance the AI chose (a reading from a graph, say), never a narrower one.

    A year must match exactly, and so must a whole number the AI marked exact with a
    tolerance of 0, such as a count: 2% of 1914 is 38 years (review, 2026-12-22)."""
    template = is_template(problem)
    for step in problem.steps:
        if step.kind != "number":
            continue
        if template:
            step.tolerance = None
        elif type(step.answer) in (int, float):
            whole = float(step.answer).is_integer()
            if whole and (step.tolerance == 0 or ASKS_A_YEAR.search(step.prompt)):
                step.tolerance = None  # a fixed step with no tolerance must match
                continue
            share = abs(step.answer) * TEMPLATE_TOLERANCE
            step.tolerance = max(step.tolerance or 0, share) or None


def problem_from_reply(reply: dict, problem_id: str) -> Problem:
    """Turn the writer's reply (prompts.writer_schema) into a Problem with this id.
    The fields a step's kind does not use are left out. Raises GenerationFault, in
    plain words, if the reply does not have the problem's shape."""
    try:
        data = {
            "id": problem_id,
            "title": reply["title"],
            "prompt": reply["prompt"],
            "difficulty": reply["difficulty"],
        }
        numbers = {
            n["name"]: {"start": n["start"], "stop": n["stop"], "step": n["step"]}
            for n in reply.get("numbers") or []
        }
        settings = [
            {word["name"]: word["value"] for word in setting["words"]}
            for setting in reply.get("settings") or []
        ]
        values = {v["name"]: v["formula"] for v in reply.get("values") or []}
        fixed = not (numbers or settings or values)
        data["steps"] = [_step_from_reply(step, fixed) for step in reply["steps"]]
        if numbers:
            data["numbers"] = numbers
        if settings:
            data["settings"] = settings
        if values:
            data["values"] = values
        graph = reply.get("graph")
        if graph:
            data["graph"] = {
                "x_label": graph["x_label"],
                "y_label": graph["y_label"],
                "points": [
                    [_number_or_formula(p["x"], fixed), _number_or_formula(p["y"], fixed)]
                    for p in graph["points"]
                ],
            }
        return Problem.model_validate(data)
    except KeyError as error:
        raise GenerationFault([f"problem: the reply has no '{error.args[0]}'."]) from None
    except (TypeError, AttributeError):
        raise GenerationFault(["problem: the reply does not have the problem's shape."]) from None
    except ValidationError as error:
        raise GenerationFault(
            [f"problem: {fault['loc']} {fault['msg']}." for fault in error.errors()]
        ) from None


def _step_from_reply(step: dict, fixed: bool) -> dict:
    kind = step["kind"]
    data: dict = {
        "prompt": step["prompt"],
        "kind": kind,
        "hint": step["hint"],
        "skill": step["skill"],
    }
    explanation = (step.get("explanation") or "").strip()
    if explanation:
        data["explanation"] = step["explanation"]
    # The ability the step practices (PRD decision 19); "" or missing: none named.
    ability = (step.get("ability") or "").strip()
    if ability:
        data["ability"] = ability
    if kind == "choice":
        data["options"] = step["options"]
        data["answer"] = step["answer"]
        data["feedback"] = {item["option"]: item["why"] for item in step.get("feedback") or []}
    elif kind == "number":
        data["answer"] = _number_or_formula(step["answer"], fixed)
        if step.get("tolerance") is not None:
            data["tolerance"] = step["tolerance"]
    elif kind == "order":
        data["answer"] = step["order"]
    else:  # "expression", or a kind the course checker will refuse
        data["answer"] = step["answer"]
        data["symbols"] = step.get("symbols") or []
    return data


def _number_or_formula(text: object, fixed: bool = False) -> int | float | str:
    """A plain number as a number (30, 5.48, −0.5, 1e3); anything else, a formula,
    stays text. In a `fixed` problem (no changing numbers) a formula of plain
    numbers, like 3/4, is worked out, since there is nothing else it could use."""
    if isinstance(text, int | float) and not isinstance(text, bool):
        return text
    value = str(text).strip().replace("\u2212", "-")
    if re.fullmatch(r"[+-]?\d+", value):
        return int(value)
    if re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", value):
        return float(value)
    if fixed:
        try:
            number = evaluate(parse(value, []), {})
        except (FormulaError, ArithmeticError, ValueError):
            return value  # the course checker reports it
        if math.isfinite(number):
            return round(number, 10)
    return value


def problem_to_reply(problem: Problem) -> dict:
    """A Problem in the writer's reply shape: the reverse of problem_from_reply."""
    steps = []
    for step in problem.steps:
        steps.append(
            {
                "prompt": step.prompt,
                "kind": step.kind,
                "skill": step.skill,
                "ability": step.ability or "",
                "options": list(step.options or []),
                "answer": "" if isinstance(step.answer, list) else str(step.answer),
                "order": list(step.answer) if isinstance(step.answer, list) else [],
                "tolerance": step.tolerance,
                "feedback": [
                    {"option": option, "why": why} for option, why in (step.feedback or {}).items()
                ],
                "symbols": list(step.symbols or []),
                "hint": step.hint,
                "explanation": step.explanation or "",
            }
        )
    graph = None
    if problem.graph is not None:
        graph = {
            "x_label": problem.graph.x_label,
            "y_label": problem.graph.y_label,
            "points": [{"x": str(x), "y": str(y)} for x, y in problem.graph.points],
        }
    return {
        "title": problem.title,
        "prompt": problem.prompt,
        "difficulty": problem.difficulty,
        "numbers": [
            {"name": name, "start": span.start, "stop": span.stop, "step": span.step}
            for name, span in problem.numbers.items()
        ],
        "values": [{"name": name, "formula": text} for name, text in problem.values.items()],
        "settings": [
            {"words": [{"name": name, "value": value} for name, value in setting.items()]}
            for setting in problem.settings
        ],
        "graph": graph,
        "steps": steps,
    }


def lesson_faults(
    course: Course, lesson: Lesson, problem: Problem, focus: str | None = None
) -> list[str]:
    """Check a: the course checker on the problem (never relaxed), plus the rules
    that need the rest of the course: a title of its own, every step uses a skill
    already taught, and at least one step practices a skill of this lesson (and
    `focus`, the skill it was written for, if one is given)."""
    alone = course.model_copy(update={"problems": [problem], "units": []})
    named = f"Problem '{problem.id}'"
    faults = [c for c in validate_course(alone) if c.startswith(named)]
    others = [p for p in course.problems if p.id != problem.id]
    if any(p.title.strip().casefold() == problem.title.strip().casefold() for p in others):
        faults.append(f"problem: the course already has a problem called '{problem.title}'.")
    taught = taught_skills(course, lesson)
    for position, step in enumerate(problem.steps, start=1):
        if step.skill not in taught:
            faults.append(
                f"step {position}: skill '{step.skill}' has not been taught yet in this lesson "
                "or an earlier one."
            )
    if not any(step.skill in lesson.skills for step in problem.steps):
        faults.append(
            "problem: no step practices this lesson's skills; none of this lesson's skills "
            f"({', '.join(lesson.skills)}) is used."
        )
    if focus is not None and not any(step.skill == focus for step in problem.steps):
        faults.append(
            f"problem: it was written to practice {focus}, but no step practices {focus}."
        )
    return faults


def code_faults(
    course: Course, lesson: Lesson, problem: Problem, focus: str | None = None
) -> list[str]:
    """The checks that need no AI: (a) the course checker and lesson rules, then (c) the
    house rules, an ability from the shared list on every step, no hints that point at
    the right options by their words and no step answered by its picture's caption (newly
    written problems only) and, with a source, quotations word for word from it."""
    faults = lesson_faults(course, lesson, problem, focus)
    if faults:
        return faults
    picture = picture_of(course, problem.picture)
    faults = rule_faults(problem, picture) + ability_faults(problem)
    faults += hint_word_faults(problem) + caption_faults(problem, picture)
    return faults + quote_faults(problem, source_of(course, problem.source))


def check_problem(
    ai: AIClient,
    course: Course,
    lesson: Lesson,
    problem: Problem,
    siblings: list[Problem],
    focus: str | None = None,
    *,
    folder: Path | None = None,
) -> list[str]:
    """The four checks, cheapest first, stopping at the first that finds faults: (a) and
    (c), in code (code_faults); then ai_faults: (b) the blind re-solve and (d) the
    quality review. An empty list means it passed every check."""
    return code_faults(course, lesson, problem, focus) or ai_faults(
        ai, course, lesson, problem, siblings, folder=folder
    )


def ai_faults(
    ai: AIClient,
    course: Course,
    lesson: Lesson,
    problem: Problem,
    siblings: list[Problem],
    *,
    folder: Path | None = None,
) -> list[str]:
    """The checks that ask the AI, for a problem code_faults found nothing wrong with:
    (b) the blind re-solve (and, with a source or a picture, a solve without it, which
    must fail on most steps) and (d) the quality review. A problem that does not need its
    source or picture is reviewed all the same, so the writer hears both at once and has
    a rewrite left for the reviewer's notes (review, 2026-12-22). A problem built on a
    picture is checked with the picture itself, read from the course `folder`; if its
    saved copy is missing, that is a fault before any AI call."""
    source = source_of(course, problem.source)
    picture = picture_of(course, problem.picture)
    image = read_picture(folder, picture) if picture is not None else None
    if picture is not None and image is None:
        return [MISSING_PICTURE]
    faults = resolve_faults(ai, problem, source, picture, image)
    if faults:
        return faults
    faults = source_needed_faults(ai, problem, source) + picture_needed_faults(ai, problem, picture)
    return faults + review_faults(
        ai,
        problem,
        lesson,
        siblings,
        course_title=course.title,
        source=source,
        picture=picture,
        image=image,
        skills=_skills_text(course, lesson),
    )


def make_problem(
    ai: AIClient,
    course: Course,
    lesson: Lesson,
    idea: Idea,
    taken_ids: set[str],
    siblings: list[Problem],
    focus: str | None = None,
    *,
    folder: Path | None = None,
    tries: list[list[str]] | None = None,
) -> tuple[Problem | None, ProblemReport]:
    """Write `idea` as a problem and check it; on faults, rewrite it with the faults
    as notes, up to MAX_REWRITES times. A version with only faults the code finds by
    itself, or in the wrong shape, uses up no rewrite, up to MAX_SMALL_FIXES times. Gives
    back the problem that passed, or None if it was dropped, and a report of every try.
    With `focus`, a problem with no step on that skill fails the checks. `folder` is the
    course's folder, where its pictures are saved. BudgetExceeded and AIUnavailable are
    not caught: they stop the work, and the caller keeps what already passed. Each try's
    faults are added to `tries` as they come, if it is given, so the caller still has
    them after a stop."""
    tries = [] if tries is None else tries
    notes: list[str] = []
    checked: list[str] = []  # the faults of `previous`
    previous: Problem | None = None
    problem_id = _free_id(idea.title, taken_ids)
    rewrites_left, small_fixes_left = MAX_REWRITES, MAX_SMALL_FIXES
    while rewrites_left >= 0:
        try:
            earlier = list(dict.fromkeys(f for t in tries[:-1] for f in t if f not in notes))
            problem = write_problem(
                ai, course, lesson, idea, taken_ids, notes, previous, earlier=earlier, folder=folder
            )
        except GenerationFault as fault:
            tries.append(fault.faults)
            # The last version shown keeps its own faults, so the notes match it.
            notes = fault.faults + (checked if previous is not None else [])
            small = True
        else:
            problem_id = problem.id
            faults = code_faults(course, lesson, problem, focus)
            small = bool(faults)
            if not small:
                faults = ai_faults(ai, course, lesson, problem, siblings, folder=folder)
            tries.append(faults)
            if not faults:
                report = ProblemReport(id=problem.id, idea=idea, status="passed", tries=tries)
                return problem, report
            notes, previous, checked = faults, problem, faults
        if small and small_fixes_left > 0:
            small_fixes_left -= 1
        else:
            rewrites_left -= 1
    draft = previous.model_dump(exclude_defaults=True) if previous is not None else None
    return None, ProblemReport(
        id=problem_id, idea=idea, status="dropped", tries=tries, last_draft=draft
    )


def main(
    argv: Sequence[str] | None = None, ai: AIClient | None = None, data: Path | None = None
) -> int:
    """The command: write problems for one lesson. Gives back 0 when it ran (even if
    every problem was dropped or the budget ran out: the summary says so), and 2 when
    it could not start (no such course or lesson, a setting missing, the service down)."""
    from practice_engine.live import load_generated, save_problems, saved_ids

    parser = argparse.ArgumentParser(description="Write practice problems for one lesson.")
    parser.add_argument("course", help="the course's folder in data/, like ap-us-history-period-3")
    parser.add_argument("--lesson", required=True, help="the lesson's id")
    parser.add_argument("--count", type=int, default=3, help="how many problems to try")
    parser.add_argument("--budget", type=dollars, default=1.0, help="the most to spend, in dollars")
    args = parser.parse_args(argv)
    data = data or REPO / "data"
    folder = data / args.course
    path = folder / "course.json"
    try:
        course = load_course(path)
    except (OSError, ValueError) as error:
        print(f"The course could not be read: {error}")
        return 2
    faults = validate_course(course, growing=True)
    if faults:
        print("The course has faults:\n" + "\n".join(f"- {fault}" for fault in faults))
        return 2
    try:
        ability_ids()  # read now, so a broken list is said plainly before any AI call
    except ValueError as error:
        print(f"The list of abilities could not be read: {error}")
        return 2
    try:
        lesson = lesson_of(course, args.lesson)
    except ValueError as error:
        ids = [each.id for unit in course.units for each in unit.lessons]
        print(f"{error} Its lessons are: {', '.join(ids)}.")
        return 2
    pictures = lesson_pictures(course, lesson, folder, saved_only=True)
    if course.source_based and not lesson_sources(course, lesson) and not pictures:
        print(
            f"Lesson {lesson.id} has no source yet, and every problem in this course is "
            "built around one. Find some first: python -m practice_engine.find_sources "
            f"{args.course} --lesson {lesson.id}"
        )
        return 2
    save_to = generated_file(data, args.course)
    report_to = save_to.with_name("report.jsonl")
    written, skipped = load_generated(course, save_to, folder=folder)
    course.problems = [*course.problems, *written]
    for line in skipped:
        print(f"Written earlier: {line}")
    try:
        if ai is None:
            settings = {**read_env_file(REPO / ".env"), **os.environ}
            settings["GENERATE_BUDGET_USD"] = str(args.budget)
            ai = client_from_env(settings)
    except AIConfigError as error:
        print(error)
        return 2

    siblings = [p for p in course.problems if any(s.skill in lesson.skills for s in p.steps)]
    passed = finished = 0
    title, tries = "", []  # the idea being written, and its tries so far
    stopped = "it was cut off"  # until the run ends by itself, or says why it stopped
    try:
        lost: list[str] = []
        titles = [p.title for p in siblings]
        ideas = brainstorm(ai, course, lesson, avoid=titles, folder=folder, dropped=lost)
        chosen = choose_ideas(ai, course, lesson, ideas, keep=args.count) if ideas else []
        _append_line(
            report_to,
            {
                "lesson": lesson.id,
                "ideas": [idea.model_dump() for idea in ideas],
                "dropped_ideas": lost,
                "chosen": [idea.title for idea in chosen],
                "spent_usd": ai.spent_usd,
            },
        )
        print(_ideas_line(ideas, chosen))
        for idea in chosen:
            title, tries = idea.title, []
            taken = {p.id for p in course.problems} | saved_ids(save_to)
            problem, report = make_problem(
                ai, course, lesson, idea, taken, siblings, folder=folder, tries=tries
            )
            # Saved now, not at the end: a run can be cut off (real run, 2026-12-21).
            line = {"lesson": lesson.id, **report.model_dump(), "spent_usd": ai.spent_usd}
            _append_line(report_to, line)
            finished += 1
            print(_report_line(report))
            if problem is not None:
                passed += 1
                course.problems = [*course.problems, problem]
                siblings.append(problem)
                save_problems(save_to, [problem])
            title, tries = "", []
        stopped = ""
    except (BudgetExceeded, AIConfigError, AIUnavailable) as error:
        stopped = str(error)
    finally:
        # Also on Ctrl+C or a crash, which then goes on: the money is spent either way.
        if stopped:
            line = {"lesson": lesson.id, "stopped": stopped, "idea": title, "tries": tries}
            _append_line(report_to, line | {"spent_usd": ai.spent_usd})
            print(f"Stopped: {stopped}")
        print(
            f"{passed} of {finished} problems passed every check, for {spent_text(ai)}. "
            f"Kept in {save_to}."
        )
    return 0


def _report_line(report: ProblemReport) -> str:
    """One plain line about one idea: passed after how many tries, or why it was dropped."""
    tries = len(report.tries)
    if report.status == "passed":
        return f"Passed: {report.idea.title} (try {tries})"
    last = report.tries[-1][0] if report.tries and report.tries[-1] else "no reason kept"
    return f"Dropped: {report.idea.title}, after {tries} tries. Last fault: {last}"


def _ideas_line(ideas: list[Idea], chosen: list[Idea]) -> str:
    """One plain line on the brainstorm, so a run shows what became of the picture ideas."""
    pictured = [sum(bool(idea.picture) for idea in some) for some in (ideas, chosen)]
    return (
        f"{len(ideas)} usable idea{'' if len(ideas) == 1 else 's'}, {pictured[0]} on a picture; "
        f"writing {len(chosen)}, {pictured[1]} on a picture."
    )


def _append_line(path: Path, line: dict) -> None:
    """Add one line to the report file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(line, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
