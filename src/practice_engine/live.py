"""Write practice problems live, one problem ahead of the student (T7g).

My mentor's idea (2026-12-03): instead of writing every possible problem ahead of
time, write the next problem for what a student needs now. I decided (2026-12-13)
that it is written one problem ahead: while the student works on the problem just
picked, a new one is written and checked in the background, so the student never
waits. A problem that passes every check joins the course for every student, and the
engine's own rules decide when it is picked (it prefers problems a student has not
seen), so nothing written is wasted.

How it works, after each pick while practicing a lesson:

1. target_for: the lesson skill the student knows least, and a difficulty from how
   well they know it.
2. If the student has fewer than `fresh_enough` problems on that skill they have not
   seen, a job is started (one at a time per lesson and skill): brainstorm a few ideas
   on that skill, take the one closest to the level, and make_problem (write, check,
   rewrite up to 2 times, plus up to 2 more for small faults the code finds, or drop;
   see generate.py).
3. A problem that passed is added to the course, saved to a file (so it is there
   after a restart), and every try is written to a report next to it.

Running out of budget turns live writing off (practice goes on with the problems
there are); the service being down skips one problem and tries again at the next pick.
No error from writing ever reaches the student.

How to read this file: see models.py.
"""

import json
import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from practice_engine.abilities import ability_ids
from practice_engine.ai import AIClient, AIConfigError, AIUnavailable, BudgetExceeded
from practice_engine.generate import (
    MISSING_PICTURE,
    brainstorm,
    lesson_faults,
    lesson_pictures,
    lesson_sources,
    make_problem,
    picture_of,
    picture_saved,
    source_of,
    taught_skills,
)
from practice_engine.generation_checks import quote_faults, rule_faults
from practice_engine.models import Course, Lesson, MasteryState, Problem

# Write a new problem when a student has fewer than this many problems on the target
# skill that they have not seen yet (decided 2026-12-13; to tune in the agent tests).
FRESH_ENOUGH = 2
# Ideas brainstormed for one live problem: a few, so there is a choice, but cheap.
LIVE_IDEAS = 4
# A skill whose problems keep failing is left alone after this many failed jobs in
# one server run, so a writer that cannot do it never drains the budget (2026-12-14).
MAX_FAILED_JOBS = 3
# Mastery below the first number gets an easy problem, below the second a medium one,
# and above it a hard one.
EASY_BELOW = 0.4
MEDIUM_BELOW = 0.75


def target_for(lesson: Lesson, state: MasteryState) -> tuple[str, int]:
    """The lesson skill the student knows least (the first one in the lesson on a
    tie), and how hard its problem should be: 1, 2 or 3."""
    skill = min(lesson.skills, key=lambda s: state.mastery.get(s, 0.0))
    known = state.mastery.get(skill, 0.0)
    difficulty = 1 if known < EASY_BELOW else 2 if known < MEDIUM_BELOW else 3
    return skill, difficulty


def load_generated(
    course: Course, path: str | Path, folder: str | Path | None = None
) -> tuple[list[Problem], list[str]]:
    """The problems written earlier and saved at `path`, each checked again against
    the course and the house rules (the checks that need no AI call). With the course's
    `folder`, a problem whose picture's saved copy is not there is skipped too. Gives
    back the sound ones, and one plain line per problem skipped. A missing file means
    none yet. Saved problems are not held to the ability rule (ability_faults), so
    problems written before 2026-12-21, which name no ability, keep working; an
    ability no longer on the list is left off, with a plain line, never a reason to
    skip the problem (decided 2026-12-21)."""
    try:
        items = read_generated(path)
    except ValueError as error:
        return [], [f"{error}; no written problems loaded."]
    return check_generated(course, items, folder)


def read_generated(path: str | Path) -> list:
    """What is saved at `path`, not checked yet. A missing file means none yet. Stops
    with a plain ValueError if the file is not a whole JSON list (half-written, say)."""
    path = Path(path)
    if not path.is_file():
        return []
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path.name} could not be read ({error.msg})") from None
    except UnicodeDecodeError:
        raise ValueError(f"{path.name} could not be read (it is not text)") from None
    except RecursionError:
        raise ValueError(f"{path.name} could not be read (lists inside lists, too deep)") from None
    if not isinstance(items, list):
        raise ValueError(f"{path.name} could not be read (it is not a list of problems)")
    return items


def check_generated(
    course: Course,
    items: list,
    folder: str | Path | None = None,
    checked: dict[str, list[str]] | None = None,
) -> tuple[list[Problem], list[str]]:
    """The sound problems among `items`, and one plain line per problem skipped (see
    load_generated). `course` holds its own problems only.

    Checking a template problem is slow, since every variant is checked. A caller that
    looks at the same file again and again keeps `checked`, an empty dict at first, and
    gives it each time: the faults found in each item, so only new or changed items are
    checked again. It is for one course as it is; start a new one if the course changes."""
    checked = {} if checked is None else checked
    kept: list[Problem] = []
    skipped: list[str] = []
    taken = {problem.id for problem in course.problems}
    for item in items:
        try:
            problem = Problem.model_validate(item)
            key = json.dumps(item, sort_keys=True)
        except ValueError:
            skipped.append(f"A saved problem does not have the problem's shape: {str(item)[:80]}")
            continue
        if problem.id in taken:
            skipped.append(f"Saved problem '{problem.id}' has an id the course already uses.")
            continue
        skipped += _drop_old_abilities(problem)
        lesson = _lesson_for(course, problem)
        if lesson is None:
            skipped.append(f"Saved problem '{problem.id}' fits no lesson of the course.")
            continue
        picture = picture_of(course, problem.picture)
        if key not in checked:
            checked[key] = _faults_alone(course, lesson, problem)
        faults = list(checked[key])
        # These two depend on more than the problem, so they are looked at every time.
        if any(_same_title(problem, other) for other in kept):
            faults.append(f"problem: another saved problem is called '{problem.title}'.")
        if folder is not None and picture is not None and not picture_saved(folder, picture):
            faults.append(MISSING_PICTURE)
        if faults:
            skipped.append(f"Saved problem '{problem.id}' was skipped: {faults[0]}")
            continue
        kept.append(problem)
        taken.add(problem.id)
    return kept, skipped


def _faults_alone(course: Course, lesson: Lesson, problem: Problem) -> list[str]:
    """What is wrong with a saved problem next to the course's own problems. A problem
    so odd that a check itself fails has that as its fault, so one saved problem never
    stops the others, a request or the server's start."""
    try:
        return (
            lesson_faults(course, lesson, problem)
            + rule_faults(problem, picture_of(course, problem.picture))
            + quote_faults(problem, source_of(course, problem.source))
        )
    except Exception as error:  # noqa: BLE001 - anything can be in a saved file
        return [f"problem: it could not be checked ({type(error).__name__}: {error})."]


def _same_title(one: Problem, other: Problem) -> bool:
    return one.title.strip().casefold() == other.title.strip().casefold()


def _drop_old_abilities(problem: Problem) -> list[str]:
    """Clear any step's ability that is no longer on the shared list (renamed or
    removed), so the problem loads like one written before abilities existed. Gives
    one plain line per ability left off. A list that can't be read changes nothing:
    the course checker reports it."""
    try:
        known = ability_ids()
    except ValueError:
        return []
    notes = []
    for position, step in enumerate(problem.steps, start=1):
        if step.ability is not None and step.ability not in known:
            notes.append(
                f"Saved problem '{problem.id}', step {position}: ability '{step.ability}' is "
                "no longer on the list, so it was left off."
            )
            step.ability = None
    return notes


def save_problems(save_to: Path, problems: list[Problem]) -> None:
    """Write `problems`, plus those saved in earlier runs, to the file `save_to`: to a
    temporary file first, so a crash never leaves half a file. A problem with the same
    id as an earlier one replaces it. A saved file that cannot be read is kept aside
    as problems.json.bad (or .bad2, ...), never overwritten. Only one program may write
    to the folder at a time."""
    save_to.parent.mkdir(parents=True, exist_ok=True)
    earlier: list | None = []
    if save_to.exists():
        try:
            earlier = json.loads(save_to.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            earlier = None
        if not isinstance(earlier, list):
            save_to.replace(_free_bad_name(save_to))
            earlier = []
    ids = {p.id for p in problems}
    kept = [item for item in earlier if isinstance(item, dict) and item.get("id") not in ids]
    kept += [p.model_dump(exclude_defaults=True) | {"generated": True} for p in problems]
    temporary = save_to.with_name(f"{save_to.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8")
    temporary.replace(save_to)


def saved_ids(save_to: Path) -> set[str]:
    """The ids in the saved file, including problems skipped when it was loaded, so a
    new problem never takes one of their ids and replaces them."""
    try:
        items = json.loads(save_to.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    if not isinstance(items, list):
        return set()
    return {str(item.get("id")) for item in items if isinstance(item, dict)}


def _free_bad_name(save_to: Path) -> Path:
    """problems.json.bad, or .bad2, .bad3 ... if that is taken."""
    candidate, number = save_to.with_name(save_to.name + ".bad"), 2
    while candidate.exists():
        candidate = save_to.with_name(f"{save_to.name}.bad{number}")
        number += 1
    return candidate


def _lesson_for(course: Course, problem: Problem) -> Lesson | None:
    """The first lesson, in course order, by which every skill the problem uses has
    been taught, and that teaches one of them."""
    skills = {step.skill for step in problem.steps}
    for unit in course.units:
        for lesson in unit.lessons:
            if skills <= taught_skills(course, lesson) and skills & set(lesson.skills):
                return lesson
    return None


class LiveWriter:
    """Writes problems one ahead of the students, in the background.

    `course` is the course students practice; new problems are added to it. `save_to`
    is the file the written problems are kept in; the report goes next to it as
    report.jsonl. `run` starts a job (by default on one background thread, so problems
    are written one at a time; tests run each job right away). `on_new` is told about
    each problem added, so the web server can serve it. `folder` is the course's folder,
    where its pictures are saved; without it, no problem is built on a picture.
    """

    def __init__(
        self,
        course: Course,
        ai: AIClient,
        save_to: str | Path,
        run: Callable[[Callable[[], None]], object] | None = None,
        fresh_enough: int = FRESH_ENOUGH,
        on_new: Callable[[Problem], None] | None = None,
        folder: str | Path | None = None,
    ) -> None:
        self.course = course
        self.folder = Path(folder) if folder is not None else None
        self.ai = ai
        self.save_to = Path(save_to)
        self.report_to = self.save_to.with_name("report.jsonl")
        self.fresh_enough = fresh_enough
        self.on_new = on_new
        if run is None:
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-writer")
            run = pool.submit
        self._run = run
        self._lock = threading.Lock()
        self._busy: set[tuple[str, str]] = set()  # (lesson id, skill) being written now
        self._written: list[Problem] = []
        self._dropped = 0
        self._stopped_because: str | None = None
        self._last_problem: str | None = None
        self._failed: dict[tuple[str, str], int] = {}  # (lesson id, skill) -> failed jobs

    def status(self) -> dict:
        """Whether live writing is on, what it has done, and what went wrong last."""
        with self._lock:
            return {
                "on": self._stopped_because is None,
                "written": len(self._written),
                "dropped": self._dropped,
                "writing_now": len(self._busy),
                "spent_usd": round(self.ai.spent_usd, 4),
                "stopped_because": self._stopped_because,
                "last_problem": self._last_problem,
            }

    def after_pick(self, lesson: Lesson, state: MasteryState, seen: set[str]) -> bool:
        """Called after a problem is picked for a student practicing `lesson`, with the
        student's mastery and the ids of the problems they have seen. Starts writing
        one problem ahead if the student is running low on fresh problems. Gives back
        whether a problem for them is being written now (started now, or already).
        A lesson of a source-based course with no source or saved picture yet gets
        nothing written."""
        if (
            self.course.source_based
            and not lesson_sources(self.course, lesson)
            and not lesson_pictures(self.course, lesson, self.folder, saved_only=True)
        ):
            return False
        skill, difficulty = target_for(lesson, state)
        fresh = [
            problem
            for problem in self.course.problems
            if problem.id not in seen and any(step.skill == skill for step in problem.steps)
        ]
        with self._lock:
            if self._stopped_because is not None or len(fresh) >= self.fresh_enough:
                return False
            if (lesson.id, skill) in self._busy:
                return True
            if self._failed.get((lesson.id, skill), 0) >= MAX_FAILED_JOBS:
                return False
            self._busy.add((lesson.id, skill))
        self._run(lambda: self._write_one(lesson, skill, difficulty))
        return True

    def _write_one(self, lesson: Lesson, skill: str, difficulty: int) -> None:
        """The background job: write one problem on `skill`, check it, keep it if it
        passes. Never raises: every failure is noted in status()."""
        try:
            ability_ids()  # a broken list is caught before any paid AI call
        except ValueError as error:
            with self._lock:
                self._stopped_because = f"The list of abilities could not be read: {error}"
                self._busy.discard((lesson.id, skill))
            return
        try:
            course = self.course
            siblings = [
                p for p in course.problems if any(s.skill in lesson.skills for s in p.steps)
            ]
            ideas = brainstorm(
                self.ai,
                course,
                lesson,
                count=LIVE_IDEAS,
                focus=skill,
                difficulty=difficulty,
                avoid=[p.title for p in siblings],
                folder=self.folder,
            )
            if not ideas:
                self._note("The brainstorm gave no usable idea.")
                self._count_failure(lesson.id, skill)
                return
            idea = next((i for i in ideas if i.difficulty == difficulty), ideas[0])
            taken = {p.id for p in course.problems} | self._saved_ids()
            problem, report = make_problem(
                self.ai, course, lesson, idea, taken, siblings, focus=skill, folder=self.folder
            )
            self._append_report(lesson.id, skill, report.model_dump())
            if problem is None:
                with self._lock:
                    self._dropped += 1
                self._count_failure(lesson.id, skill)
                return
            self._add(problem)
        except BudgetExceeded as error:
            with self._lock:
                self._stopped_because = str(error)
        except AIConfigError as error:
            with self._lock:
                self._stopped_because = str(error)
        except AIUnavailable as error:
            # Counted too: the calls before it were paid for (found in review 2026-12-14).
            self._note(str(error))
            self._count_failure(lesson.id, skill)
        except Exception as error:  # noqa: BLE001 - a writing failure must never reach a student
            self._note(f"Writing a problem failed: {error}")
            self._count_failure(lesson.id, skill)
        finally:
            with self._lock:
                self._busy.discard((lesson.id, skill))

    def _count_failure(self, lesson_id: str, skill: str) -> None:
        with self._lock:
            key = (lesson_id, skill)
            self._failed[key] = self._failed.get(key, 0) + 1

    def _note(self, message: str) -> None:
        with self._lock:
            self._last_problem = message

    def _add(self, problem: Problem) -> None:
        """Add a problem that passed. The web server is told first, then it joins the
        course (a new list, so a pick being made at the same moment never sees a
        half-changed one): a pick can only choose it once the server can serve it.
        Saving comes last, and a failed save is noted, never undone."""
        with self._lock:
            if any(p.id == problem.id for p in self.course.problems):
                return  # written twice by a race: keep the first
            if self.on_new is not None:
                self.on_new(problem)
            self.course.problems = [*self.course.problems, problem]
            self._written.append(problem)
            try:
                self._save()
            except OSError as error:
                self._last_problem = f"A new problem could not be saved: {error}"

    def _saved_ids(self) -> set[str]:
        return saved_ids(self.save_to)

    def _save(self) -> None:
        save_problems(self.save_to, self._written)

    def _append_report(self, lesson_id: str, skill: str, report: dict) -> None:
        line = {"lesson": lesson_id, "skill": skill, **report, "spent_usd": self.ai.spent_usd}
        with self._lock:
            try:
                self.report_to.parent.mkdir(parents=True, exist_ok=True)
                with self.report_to.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(line, ensure_ascii=False) + "\n")
            except OSError as error:
                self._last_problem = f"The report could not be saved: {error}"
