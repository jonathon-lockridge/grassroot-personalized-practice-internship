"""Agents test the practice engine: they build lessons and play students (T7k).

My mentor made testing the main work (2026-12-03): agents build courses and play
students again and again, and every failure goes back into the prompts and checks. My
mentor also said (2026-12-17) that agents never get bored or give up and students do, so
this can never be the only test. One command does a run:

    python -m practice_engine.agent_test --course ap-physics-c-energy-momentum \\
        --topic "Algebra 1, linear equations" --course ap-us-history-period-3 \\
        --lessons 1 --count 3 --budget 1.00 --run first

For each subject, in turn:

1. Free checks by code on every problem the course already has (agent_probes.py).
2. The builder writes problems with the engine's own code (generate.py), a lesson at a
   time. Every try and every fault is kept.
3. Each problem that passes is walked through at once by AI students, on the real
   server (agent_student.py).

Then it writes one report (agent_report.py): what failed, sorted by cause over every
subject, and where a fix would go.

Money. No call starts that looks likely to pass --budget, so at worst the last one goes
a little over. Each subject may use only its share (what one leaves over goes to the
next). Every call is written down with its cost as it happens (agent_log.py), and the
report is written again after every problem. After a stop, the same command with the same
--run goes on: calls already paid for are read back for nothing. The course is copied
into the run's folder at the start, so a problem added to the page meanwhile does not
change the run.

Cheaper ways to run it:
    --free            only the checks by code; no AI, no key, nothing spent
    --students-only   walk through problems already written, write none
    --build-only      write problems, walk through none
    --calibrate       first test the test: spoil good problems on purpose, and see
                      whether the students notice (agent_calibrate.py)

--free, --students-only and --calibrate each write their own report (report-free.md,
report-students.md, report-calibration.md), so none replaces the report on the writing.

Everything goes in data/generated/agent_runs/<run>/, which never reaches GitHub. The
problems written are kept there (courses/<subject>/problems.json), not on the page.

How to read this file: see models.py.
"""

import argparse
import math
import os
import re
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

from practice_engine.agent_calibrate import calibrate
from practice_engine.agent_log import LoggedAI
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
    load_course,
    save_course,
    validate_course,
)
from practice_engine.outline import UnsupportedSubject, draft_outline

REPO = Path(__file__).resolve().parents[2]
DEFAULT_BUDGET_USD = 1.0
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

    def go(self) -> int:
        """Every subject in turn. Gives back 0, 1 when the service or a setting stopped
        the run, or 130 when it was stopped by hand. The report is always saved."""
        subjects = self.args.subjects
        for number, (kind, name) in enumerate(subjects):
            earlier = sum(self.log.spent_on(subject=other) for _, other in subjects[:number])
            self.log.limits[name] = self.args.budget * (number + 1) / len(subjects) - earlier
            self.subject = SubjectResult(name=name, title=name)
            self.results.subjects.append(self.subject)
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
        written = self.folder / "courses" / (name if kind == "course" else course.id)
        written = written / "problems.json"
        if self.args.students_only:
            # In a building run these are written again from the log; loaded first, they
            # would change what the writer is told and so be paid for twice.
            course.problems += load_generated(course, written, folder)[0]
        self._free_checks(course, course.problems)
        if self.args.free:
            return
        if self.args.calibrate:
            self._calibrate(course, folder)
        elif self.args.students_only:
            for lesson, problem in self._chosen_problems(course):
                self._walk(course, folder, problem, lesson)
        else:
            for lesson in self._chosen_lessons(course, folder):
                self._build(course, folder, lesson, written)

    def _course(self, kind: str, name: str) -> tuple[Course, Path]:
        """The subject's course and the folder with its pictures. The first time, a new
        subject gets an outline and the course is copied into the run; after that the
        copy is used."""
        if kind == "topic":
            return self._outlined(name)
        folder, copy = self.data / name, self.folder / "courses" / name
        try:
            if (copy / "course.json").is_file():
                return load_course(copy / "course.json"), folder
            course = load_course(folder / "course.json")
        except (OSError, ValueError) as error:
            raise _Stop(f"the course could not be read: {error}") from None
        faults = validate_course(course, growing=True)
        if faults:
            raise _Stop(f"the course has faults: {faults[0]}")
        course.problems += load_generated(course, generated_file(self.data, name), folder)[0]
        copy.mkdir(parents=True, exist_ok=True)
        save_course(copy, course)
        return course, folder

    def _outlined(self, topic: str) -> tuple[Course, Path]:
        """A new subject's outline, drafted by the engine's own code."""
        try:
            course = draft_outline(self.log, topic)
        except UnsupportedSubject as why:
            raise _Stop(f"it needs an answer type the engine doesn't have yet: {why}") from None
        except GenerationFault as fault:
            raise _Stop(f"its outline still had faults after a rewrite: {fault}") from None
        folder = self.folder / "courses" / course.id
        folder.mkdir(parents=True, exist_ok=True)
        save_course(folder, course)
        return course, folder

    def _free_checks(self, course: Course, new: Sequence[Problem]) -> None:
        """The checks by code: how answers are typed, for the `new` problems, and the
        clues in the options, over all of the course's."""
        self.subject.typing += [
            TypingRow(problem=problem.id, **vars(trouble))
            for problem in new
            for trouble in typing_trouble(problem)
        ]
        self.subject.clues = clue_pickers(course.problems)

    def _named_lessons(self, course: Course) -> list[Lesson]:
        """The lessons asked for with --lesson, or all of them."""
        lessons = [lesson for unit in course.units for lesson in unit.lessons]
        if not self.args.lesson:
            return lessons
        named = [lesson for lesson in lessons if lesson.id in self.args.lesson]
        if not named:
            ids = ", ".join(lesson.id for lesson in lessons)
            raise _Stop(f"it has none of the lessons asked for. Its lessons are: {ids}.")
        return named

    def _chosen_lessons(self, course: Course, folder: Path) -> list[Lesson]:
        """The lessons to write problems for: those named, or a few spread over the
        course. In a course built on sources, only lessons that have one."""
        lessons = self._named_lessons(course)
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
        return lessons if self.args.lesson else spread(lessons, self.args.lessons)

    def _chosen_problems(self, course: Course) -> list[tuple[str, Problem]]:
        """(lesson id, problem) for the problems already written to walk through: those
        named, or up to --count for each chosen lesson, the AI-written ones first."""
        if self.args.problem:
            chosen = [("", p) for p in course.problems if p.id in self.args.problem]
            if not chosen:
                raise _Stop(f"it has no problem called {', '.join(self.args.problem)}.")
            return chosen
        by_lesson: list[tuple[str, list[Problem]]] = []
        for lesson in self._named_lessons(course):
            mine = [p for p in course.problems if any(s.skill in lesson.skills for s in p.steps)]
            if mine:
                by_lesson.append((lesson.id, sorted(mine, key=lambda p: not p.generated)))
        if not by_lesson:
            raise _Stop("it has no problems written yet for these lessons.")
        picked = by_lesson if self.args.lesson else spread(by_lesson, self.args.lessons)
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
            except (BudgetExceeded, AIUnavailable, AIConfigError) as stop:
                if not isinstance(stop, AIRefused):
                    raise
                build.status, build.tries = "dropped", [[f"the AI service refused it: {stop}"]]
            finally:
                drafts = self.log.replies("write", problem=tag)
                build.kinds = [[s.get("kind", "") for s in d.get("steps") or []] for d in drafts]
                build.flips = flip_flops(drafts, build.tries)
                build.cost = self.log.spent_on(subject=self.subject.name, problem=tag)
            print(_build_line(build))
            if problem is not None:
                course.problems = [*course.problems, problem]
                siblings.append(problem)
                save_problems(save_to, [problem])
                self._free_checks(course, [problem])
                self.save()
                if not self.args.build_only:
                    self._walk(course, folder, problem, lesson.id)
            self.save()

    # ---------- the students ----------

    def _walk(self, course: Course, folder: Path, problem: Problem, lesson: str) -> None:
        """Walk students through one problem. The kinds of mistake take turns, a
        problem each."""
        turns = self.args.profile or PROFILES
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
            record.stopped = f"{type(error).__name__}: {error}"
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

        for row in calibrate([p for p in course.problems if not p.generated], walk_one):
            self.results.calibration.append(row)
            self.save()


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
    add("--run", default=datetime.now().strftime("%Y-%m-%d-%H%M"),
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
    if len(set(args.subjects)) < len(args.subjects):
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
    if ai is None and not args.free:
        # The client's own limit is what the run has left, so even its retries inside
        # one call can't go past the budget.
        spent = LoggedAI(None, Path(args.out) / args.run / "calls.jsonl", args.budget).spent_usd
        settings = {**read_env_file(REPO / ".env"), **os.environ}
        settings["GENERATE_BUDGET_USD"] = str(max(args.budget - spent, 0))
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
