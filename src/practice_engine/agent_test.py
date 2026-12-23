"""Agents test the practice engine: they build lessons and play students (T7k).

My mentor made testing the main work (2026-12-03): agents build courses and play
students again and again, and every failure goes back into the prompts and checks. My
mentor also said (2026-12-17) that agents never get bored or give up and students do, so
this can never be the only test. One command does a run:

    python -m practice_engine.agent_test --course ap-physics-c-energy-momentum \\
        --topic "Algebra 1, linear equations" --course ap-us-history-period-3 \\
        --lessons 1 --count 3 --budget 1.00 --run first

For each subject, in turn:

1. The builder writes problems with the engine's own code (generate.py), a lesson at a
   time. Every try and every fault is kept.
2. Each problem that passes gets the free checks by code (agent_probes.py) and is walked
   through at once by AI students, on the real server (agent_student.py).

What the problems a course already had do wrong is a report of its own (--free), so it
never crowds out what is wrong with the new ones.

Then it writes one report (agent_report.py): what failed, sorted by cause over every
subject, and where a fix would go.

Money. No call starts that looks likely to pass --budget, so at worst the last one goes
a little over. Each subject may use only its share (what one leaves over goes to the
next). Every call is written down with its cost as it happens (agent_log.py), and the
report is written again after every problem. After a stop, the same command with the same
--run goes on: calls already paid for are read back for nothing. The course is copied
into the run's folder before the first paid call, so a problem added to the page
meanwhile does not change the run (the report says when the two differ). Only one
program can work on a run at a time.

Cheaper ways to run it:
    --free            only the checks by code, on every problem the course already has;
                      no AI, no key, nothing spent
    --students-only   walk through problems already written, write none
    --build-only      write problems, walk through none
    --calibrate       first test the test: spoil good problems on purpose, and see
                      whether the students notice (agent_calibrate.py)

--free, --students-only and --calibrate each write their own report (report-free.md,
report-students.md, report-calibration.md), so none replaces the report on the writing.
The same run name with another subject, lesson or count keeps the earlier report under a
name with its date.

Everything goes in data/generated/agent_runs/<run>/, which never reaches GitHub. The
problems written are kept there (courses/<folder>/problems.json, or topics/ for a new
subject), not on the page.

How to read this file: see models.py.
"""

import argparse
import hashlib
import json
import math
import os
import re
import traceback
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

from practice_engine.agent_calibrate import calibrate
from practice_engine.agent_log import LoggedAI, RunInUse, only_one
from practice_engine.agent_page import leaves_something_out
from practice_engine.agent_probes import clue_pickers, flip_flops, typing_trouble
from practice_engine.agent_report import Build, Results, SubjectResult, TypingRow, save_report
from practice_engine.agent_student import PROFILES, Walk, walk
from practice_engine.ai import (
    AIClient,
    AIConfigError,
    AIRefused,
    AIUnavailable,
    BudgetExceeded,
    client_from_env,
    read_env_file,
)
from practice_engine.courses import DATA, generated_file
from practice_engine.generate import (
    GenerationFault,
    brainstorm,
    choose_ideas,
    lesson_pictures,
    lesson_sources,
    make_problem,
)
from practice_engine.live import load_generated, save_problems
from practice_engine.models import (
    Course,
    Lesson,
    Problem,
    fill_problem,
    is_template,
    load_course,
    save_course,
    validate_course,
)
from practice_engine.outline import UnsupportedSubject, draft_outline

REPO = Path(__file__).resolve().parents[2]
DEFAULT_BUDGET_USD = 1.0
# The log decides, before each call, whether the budget allows it. The AI client has a
# limit of its own, which throws away a reply that was already paid for when it is
# passed, so it gets this much more room. Its retries inside one call stop there.
CLIENT_ROOM_USD = 0.25
_REPORTS = {
    "free": "report-free",
    "students_only": "report-students",
    "calibrate": "report-calibration",
}
_RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,60}")


class _Stop(Exception):
    """This subject can't go on; the message says why. The next one still runs."""


def spread(items: Sequence, count: int) -> list:
    """`count` of the items, spread evenly from the first to the last."""
    if count >= len(items):
        return list(items)
    if count == 1:
        return [items[0]]
    return [items[round(n * (len(items) - 1) / (count - 1))] for n in range(count)]


class AgentRun:
    """One run: its settings, its log of calls, and the results so far."""

    def __init__(self, args: argparse.Namespace, ai: AIClient | None, data: Path) -> None:
        self.args, self.data = args, data
        self.folder = Path(args.out) / args.run
        self.log = LoggedAI(ai, self.folder / "calls.jsonl", args.budget)
        self.results = Results(run=args.run, budget=args.budget)
        # Each way of running has its own report, so walking students through a run's
        # problems later doesn't replace what was found while writing them.
        self.report = next(
            (name for mode, name in _REPORTS.items() if getattr(args, mode)), "report"
        )
        self.subject: SubjectResult = SubjectResult(name="", title="")
        self.written: list[Problem] = []  # by this run, for this subject
        self.results.asked_for = {
            name: getattr(args, name)
            for name in ("subjects", "lessons", "lesson", "count", "profile", "problem")
        }
        self.results.asked_for["build_only"] = args.build_only
        self._keep_another_commands_report()

    def _keep_another_commands_report(self) -> None:
        """This run's report so far, when it answers another command (another subject or
        lesson), is given a name with its date, so this one does not replace it."""
        old = self.folder / f"{self.report}.json"
        try:
            asked_for = json.loads(old.read_text(encoding="utf-8"))["results"]["asked_for"]
        except (OSError, ValueError, LookupError, TypeError):
            return
        if asked_for == json.loads(json.dumps(self.results.asked_for)):
            return
        when = datetime.fromtimestamp(old.stat().st_mtime).strftime("%Y-%m-%d-%H%M%S")
        kept, number = f"{self.report}-{when}", 2
        while (self.folder / f"{kept}.json").exists():
            kept, number = f"{self.report}-{when}-{number}", number + 1
        for ending in (".md", ".json"):
            each = old.with_suffix(ending)
            if each.exists():
                each.replace(self.folder / f"{kept}{ending}")
        print(f"The earlier report of this run is kept as {kept}.md.")

    def go(self) -> int:
        """Every subject in turn. Gives back 0, 1 when the service or a setting stopped
        the run, or 130 when it was stopped by hand. The report is always saved."""
        subjects = self.args.subjects
        for number, (kind, name) in enumerate(subjects):
            earlier = sum(self.log.spent_on(subject=other) for _, other in subjects[:number])
            self.log.limits[name] = self.args.budget * (number + 1) / len(subjects) - earlier
            self.subject = SubjectResult(name=name, title=name)
            self.results.subjects.append(self.subject)
            self.written = []
            self.log.at(subject=name, stage="build", problem="")
            print(f"\n{name}")
            try:
                self._one_subject(kind, name)
            except (_Stop, BudgetExceeded, AIRefused) as stop:
                self.subject.stopped = str(stop)
            except (AIConfigError, AIUnavailable) as stop:
                self.subject.stopped = str(stop)
                return 1
            except KeyboardInterrupt:
                self.subject.stopped = "stopped by hand."
                return 130
            except Exception as error:  # a fault in the code must not end the other subjects
                self.subject.stopped = f"the code broke: {_what_broke(error)}"
            finally:
                self.save()
                if self.subject.stopped:
                    print(f"  Stopped: {self.subject.stopped}")
        return 0

    def save(self) -> None:
        """Bring the costs up to date and write the report as it stands."""
        name = self.subject.name
        self.subject.walk_cost = self.log.spent_on(subject=name, stage="walk")
        self.subject.build_cost = self.log.spent_on(subject=name) - self.subject.walk_cost
        self.results.spent = self.log.spent_usd
        self.results.cut_off = self.log.cut_off
        save_report(self.results, self.folder, self.report)

    # ---------- one subject ----------

    def _one_subject(self, kind: str, name: str) -> None:
        course, folder = self._course(kind, name)
        self.subject.title = course.title
        written = self._kept_in(kind, name) / "problems.json"
        if self.args.students_only:
            # In a building run these are written again from the log; loaded first, they
            # would change what the writer is told and so be paid for twice.
            self._add_written(course, written, folder)
        if self.args.free:
            self._free_checks(course.problems)
        elif self.args.calibrate:
            self._calibrate(course, folder)
        elif self.args.students_only:
            chosen = self._chosen_problems(course)
            self._free_checks([problem for _, problem in chosen])
            for lesson, problem in chosen:
                self._walk(course, folder, problem, lesson)
        else:
            for lesson in self._chosen_lessons(course, folder):
                self._build(course, folder, lesson, written)

    def _kept_in(self, kind: str, name: str) -> Path:
        """This subject's folder in the run. Courses and new subjects are kept apart: the
        AI picks a new subject's id, and it may be a real course's name."""
        if kind == "course":
            return self.folder / "courses" / name
        plain = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")[:40]
        mark = hashlib.sha256(name.encode("utf-8")).hexdigest()[:6]  # no two topics share one
        return self.folder / "topics" / f"{plain}-{mark}".strip("-")

    def _course(self, kind: str, name: str) -> tuple[Course, Path]:
        """The subject's course and the folder with its pictures. A course is copied into
        the run until the first call is made about it; after that the copy is used, so
        going on asks the same questions."""
        if kind == "topic":
            return self._outlined(name)
        folder, copy = self.data / name, self._kept_in(kind, name)
        started = self.log.has_asked(subject=name) and (copy / "course.json").is_file()
        try:
            if started:
                course = load_course(copy / "course.json")
                self._say_if_changed(course, folder)
                return course, folder
            course = load_course(folder / "course.json")
        except (OSError, ValueError) as error:
            raise _Stop(f"the course could not be read: {error}") from None
        faults = validate_course(course, growing=True)
        if faults:
            raise _Stop(f"the course has faults: {faults[0]}")
        self._add_written(course, generated_file(self.data, name), folder)
        copy.mkdir(parents=True, exist_ok=True)
        save_course(copy, course)
        return course, folder

    def _say_if_changed(self, course: Course, folder: Path) -> None:
        """Note it when the course in data/ is no longer the one this run copied. The
        problems written for the page meanwhile are not looked at."""
        try:
            now = load_course(folder / "course.json")
        except (OSError, ValueError):
            return  # the run has its own copy
        theirs = {problem.id for problem in now.problems}
        mine = [p for p in course.problems if p.id in theirs or not p.generated]
        if now != course.model_copy(update={"problems": mine}):
            self.subject.notes.append(
                "the course in data/ has changed since this run began, and the run keeps the "
                "copy it began with. To test the new one, give a new --run name."
            )

    def _add_written(self, course: Course, path: Path, folder: Path) -> None:
        """Add the AI-written problems saved at `path`, and note any that can't be used."""
        try:
            problems, skipped = load_generated(course, path, folder)
        except (OSError, ValueError) as error:  # such as a file that is not text
            problems, skipped = [], [f"{path.name} could not be read ({error})."]
        course.problems += problems
        self.subject.notes += skipped

    def _outlined(self, topic: str) -> tuple[Course, Path]:
        """A new subject's outline: this run's own, once it has one, or else drafted by
        the engine's own code."""
        folder = self._kept_in("topic", topic)
        try:
            return load_course(folder / "course.json"), folder
        except (OSError, ValueError):
            pass  # none yet, or only half saved
        if self.args.free or self.args.students_only or self.args.calibrate:
            raise _Stop(
                "a new subject has no problems until this run has written some. Run it "
                "without --free, --students-only or --calibrate first."
            )
        try:
            course = draft_outline(self.log, topic)
        except UnsupportedSubject as why:
            raise _Stop(f"it needs an answer type the engine doesn't have yet: {why}") from None
        except GenerationFault as fault:
            raise _Stop(f"its outline still had faults after a rewrite: {fault}") from None
        folder.mkdir(parents=True, exist_ok=True)
        save_course(folder, course)
        return course, folder

    def _free_checks(self, problems: Sequence[Problem]) -> None:
        """The checks by code on this run's `problems`: how answers are typed, and the
        clues in the hints and options."""
        typing = [
            TypingRow(problem=problem.id, **vars(trouble))
            for problem in problems
            for trouble in typing_trouble(problem)
        ]
        clues = clue_pickers(problems)
        self.subject.typing, self.subject.clues = typing, clues

    def _named_lessons(self, course: Course) -> tuple[list[Lesson], bool]:
        """The lessons asked for with --lesson and True, or all of them and False."""
        lessons = [lesson for unit in course.units for lesson in unit.lessons]
        if not self.args.lesson:
            return lessons, False
        named = [lesson for lesson in lessons if lesson.id in self.args.lesson]
        beside_others = len(self.args.subjects) > 1
        if not named and beside_others and ("topic", self.subject.name) in self.args.subjects:
            # Its lesson ids come from the AI, so nobody could name one beforehand.
            self.subject.notes.append("none of its lessons was named, so they were spread out.")
            return lessons, False
        if not named:
            ids = ", ".join(lesson.id for lesson in lessons)
            raise _Stop(f"it has none of the lessons asked for. Its lessons are: {ids}.")
        return named, True

    def _chosen_lessons(self, course: Course, folder: Path) -> list[Lesson]:
        """The lessons to write problems for: those named, or a few spread over the
        course. In a course built on sources, only lessons that have one."""
        lessons, named = self._named_lessons(course)
        if course.source_based:
            lessons = [
                lesson
                for lesson in lessons
                if lesson_sources(course, lesson)
                or lesson_pictures(course, lesson, folder, saved_only=True)
            ]
            if not lessons:
                raise _Stop(
                    "every problem here is built around a source, and the lessons have none "
                    "yet. Save the course in data/ and find some first: "
                    "python -m practice_engine.find_sources <folder>"
                )
        return lessons if named else spread(lessons, self.args.lessons)

    def _chosen_problems(self, course: Course) -> list[tuple[str, Problem]]:
        """(lesson id, problem) for the problems already written to walk through: those
        named, or up to --count for each chosen lesson, the AI-written ones first."""
        if self.args.problem:
            chosen = [("", p) for p in course.problems if p.id in self.args.problem]
            if not chosen:
                raise _Stop(f"it has no problem called {', '.join(self.args.problem)}.")
            return chosen
        by_lesson: list[tuple[str, list[Problem]]] = []
        lessons, named = self._named_lessons(course)
        for lesson in lessons:
            mine = [p for p in course.problems if any(s.skill in lesson.skills for s in p.steps)]
            if mine:
                by_lesson.append((lesson.id, sorted(mine, key=lambda p: not p.generated)))
        if not by_lesson:
            raise _Stop("it has no problems written yet for these lessons.")
        picked = by_lesson if named else spread(by_lesson, self.args.lessons)
        chosen, seen = [], set()
        for lesson_id, problems in picked:
            fresh = [p for p in problems if p.id not in seen][: self.args.count]
            seen |= {p.id for p in fresh}
            chosen += [(lesson_id, p) for p in fresh]
        return chosen

    # ---------- the builder ----------

    def _build(self, course: Course, folder: Path, lesson: Lesson, save_to: Path) -> None:
        """Write --count problems for one lesson, the way generate.py's command does,
        and walk students through each one that passes."""
        print(f"  {lesson.title}")
        self.log.at(stage="build", problem=f"{lesson.id}: ideas")
        siblings = [p for p in course.problems if any(s.skill in lesson.skills for s in p.steps)]
        titles = [p.title for p in siblings]
        ideas = brainstorm(self.log, course, lesson, avoid=titles, folder=folder)
        if not ideas:
            self.subject.notes.append(f"{lesson.title}: no idea could be used.")
            return
        chosen = choose_ideas(self.log, course, lesson, ideas, keep=self.args.count)
        for idea in chosen:
            tag = f"{lesson.id}: {idea.title}"
            self.log.at(stage="build", problem=tag)
            build = Build(
                lesson=lesson.id,
                id=idea.title,
                title=idea.title,
                status="cut off",
                source=idea.source or idea.picture,
            )
            self.subject.builds.append(build)
            taken = {p.id for p in course.problems}
            problem = None
            try:
                problem, report = make_problem(
                    self.log, course, lesson, idea, taken, siblings, folder=folder
                )
                build.id, build.tries, build.status = report.id, report.tries, report.status
                if problem is not None:
                    self._free_checks([*self.written, problem])
                    save_problems(save_to, [problem])
            except AIRefused as refused:
                build.status, build.tries = "dropped", [[f"the AI service refused it: {refused}"]]
            except (BudgetExceeded, AIUnavailable, AIConfigError):
                raise
            except Exception as error:  # one odd reply must not lose the rest of the run
                problem, build.status = None, "dropped"
                build.tries = [*build.tries, [f"the code broke on it: {_what_broke(error)}"]]
            finally:
                drafts = self.log.replies("write", problem=tag)
                build.kinds = [[s.get("kind", "") for s in d.get("steps") or []] for d in drafts]
                build.flips = flip_flops(drafts, build.tries)
                build.cost = self.log.spent_on(subject=self.subject.name, problem=tag)
            print(_build_line(build))
            if problem is not None:
                course.problems = [*course.problems, problem]
                self.written.append(problem)
                siblings.append(problem)
                self.save()
                if not self.args.build_only:
                    self._walk(course, folder, problem, lesson.id)
            self.save()

    # ---------- the students ----------

    def _walk(self, course: Course, folder: Path, problem: Problem, lesson: str) -> None:
        """Walk students through one problem. The kinds of mistake take turns, a
        problem each."""
        turns = self.args.profile or _fitting_profiles(problem)
        profile = turns[len(self.subject.walks) % len(turns)]
        record = Walk.empty(self.subject.name, problem, profile, lesson)
        self.subject.walks.append(record)
        self._walk_into(record, course, folder, problem)

    def _walk_into(self, record: Walk, course: Course, folder: Path, problem: Problem) -> Walk:
        """The walk itself, kept in `record` as it goes. A problem that breaks the code
        is noted there, and the run goes on."""
        self.log.at(stage="walk", problem=problem.id)
        seed = self.args.run
        try:
            walk(
                self.log, course, problem, record.profile,
                subject=self.subject.name, seed=seed, folder=folder, into=record,
            )  # fmt: skip
        except AIRefused as refused:
            record.stopped = str(refused)
        except (BudgetExceeded, AIUnavailable, AIConfigError) as stop:
            record.stopped = str(stop)
            raise
        except Exception as error:  # one odd problem must not lose the rest of the run
            record.stopped = f"the code broke: {_what_broke(error)}"
        ending = f". Stopped: {record.stopped}" if record.stopped else ""
        print(f"    Walked ({record.profile}): {problem.title}{ending}")
        self.save()
        return record

    def _calibrate(self, course: Course, folder: Path) -> None:
        """Test the test. These walks are kept out of the subject's own, since a
        problem spoiled on purpose is not the course's failure."""

        def walk_one(problem: Problem, profile: str) -> Walk:
            record = Walk.empty(self.subject.name, problem, profile)
            return self._walk_into(record, course, folder, problem)

        by_hand = [problem for problem in course.problems if not problem.generated]
        if not by_hand:
            raise _Stop("it has no hand-written problem to spoil. Calibrate on a course that has.")
        for row in calibrate(by_hand, walk_one):
            self.results.calibration.append(row)
            self.save()


def _fitting_profiles(problem: Problem) -> tuple[str, ...]:
    """The kinds of mistake that can happen on this problem: skimming a problem where
    nothing can be skipped is only reading it."""
    prompt = (fill_problem(problem, 1) if is_template(problem) else problem).prompt
    if leaves_something_out(prompt, bool(problem.source)):
        return PROFILES
    return tuple(profile for profile in PROFILES if profile != "impatient")


def _what_broke(error: Exception) -> str:
    """An error in one line, with the place in the code it came from."""
    place = traceback.extract_tb(error.__traceback__)[-1]
    return f"{type(error).__name__}: {str(error)[:200]} ({Path(place.filename).name}, {place.name})"


def _build_line(build: Build) -> str:
    if build.status == "passed":
        return f"    Passed: {build.title} (try {len(build.tries)}, ${build.cost:.2f})"
    last = build.tries[-1][0] if build.tries and build.tries[-1] else "no reason kept"
    return f"    Dropped: {build.title}, after {len(build.tries)} tries. Last fault: {last}"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m practice_engine.agent_test",
        description="AI agents write problems and play students; one report says what failed.",
        epilog="Give --course and --topic as often as you like. Use the same --run to go on.",
    )

    def subject(kind: str) -> Callable[[str], tuple[str, str]]:
        return lambda name: (kind, name)

    add = parser.add_argument
    add("--course", dest="subjects", action="append", type=subject("course"), metavar="FOLDER",
        help="a course's folder in data/")  # fmt: skip
    add("--topic", dest="subjects", action="append", type=subject("topic"), metavar="SUBJECT",
        help='a new subject to outline first, like "Algebra 1, linear equations"')  # fmt: skip
    add("--lessons", type=int, default=1, help="lessons per subject, spread out (default 1)")
    add("--lesson", action="append", metavar="ID", help="only this lesson (can be repeated)")
    add("--count", type=int, default=3, help="problems per lesson (default 3)")
    add("--budget", type=float, default=DEFAULT_BUDGET_USD,
        help="the most the whole run may spend, in dollars (default 1.00)")  # fmt: skip
    add("--run", default=datetime.now().strftime("%Y-%m-%d-%H%M%S"),
        help="the run's name; an earlier run's name goes on with it")  # fmt: skip
    add("--out", help="the folder for runs (default data/generated/agent_runs)")
    add("--profile", action="append", choices=PROFILES,
        help="only this kind of mistake (default: they take turns)")  # fmt: skip
    add("--problem", action="append", metavar="ID",
        help="with --students-only: only this problem (can be repeated)")  # fmt: skip
    mode = parser.add_mutually_exclusive_group()
    for flag, words in (
        ("--free", "only the checks by code: no AI, nothing spent"),
        ("--students-only", "walk through problems already written, write none"),
        ("--build-only", "write problems, walk through none"),
        ("--calibrate", "test the test: spoil good problems and see if students notice"),
    ):
        mode.add_argument(flag, action="store_true", help=words)
    return parser


def main(
    argv: Sequence[str] | None = None, ai: AIClient | None = None, data: Path | None = None
) -> int:
    """The command. Gives back 0 when it ran (the report says what stopped early), 1 when
    the service or a setting stopped it, 2 when it could not start, 130 when stopped by
    hand."""
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.subjects:
        parser.error("say at least one --course FOLDER or --topic SUBJECT")
    if len({name for _, name in args.subjects}) < len(args.subjects):
        parser.error("each subject can be given only once")
    if not _RUN_NAME.fullmatch(args.run):
        parser.error("--run is letters, digits, - and _ only")
    if args.count < 1 or args.lessons < 1:
        parser.error("--count and --lessons are at least 1")
    if not math.isfinite(args.budget) or args.budget < 0:
        parser.error("--budget is a number of dollars, like 1.50")
    if not (args.free or args.build_only):
        try:
            import fastapi.testclient  # noqa: F401  (the students' browser)
        except (ImportError, RuntimeError):
            print('The students need the test tools: pip install -e ".[dev]", then run again.')
            return 2
    data = data or DATA
    args.out = args.out or data / "generated" / "agent_runs"
    try:
        with only_one(Path(args.out) / args.run):
            return _run(args, ai, data)
    except RunInUse as error:
        print(error)
        return 2


def _run(args: argparse.Namespace, ai: AIClient | None, data: Path) -> int:
    """The run itself, once its folder is held."""
    if ai is None and not args.free:
        spent = LoggedAI(None, Path(args.out) / args.run / "calls.jsonl", args.budget).spent_usd
        settings = {**read_env_file(REPO / ".env"), **os.environ}
        settings["GENERATE_BUDGET_USD"] = str(max(args.budget - spent, 0) + CLIENT_ROOM_USD)
        try:
            ai = client_from_env(settings)
        except AIConfigError as error:
            print(error)
            return 2
    run = AgentRun(args, ai, data)
    code = run.go()
    print(f"\nSpent ${run.results.spent:.2f} of ${args.budget:.2f}.")
    print(f"The report: {run.folder / f'{run.report}.md'}")
    if any(subject.stopped for subject in run.results.subjects):
        print(f"To go on from here, run the same command again with --run {args.run}.")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
