"""Web layer of the engine (step T4): the practice page and the requests it makes.

Keep this file thin. Every decision about what is right, what the student knows and
what to practice next lives in the core modules (checking, mastery, selection,
storage); this file only passes values between them and the page.

The requests:

- GET /health: answers "ok", to show the server is up.
- GET /: the practice page (files in the `page` folder next to this file).
- GET /api/course: the course title, its skills in course order, its problem ids, and
  its units and lessons (each lesson with its skills and its short notes).
- GET /api/problems/{id}: one problem for the page, without answers or why-wrong
  messages, so the page cannot give them away. A choice step's options and an order
  step's items come shuffled, so the right one is not always in the same place. It
  also gives `started_at`, the time the student opened the problem, which the page
  sends back with each answer. A template problem (numbers that change) is filled in
  with a new variant each time it is opened, and `variant` says which; the page sends
  it back too, so each answer is checked against the numbers the student saw. An
  expression step lists the symbols the student may use, and a problem may carry a
  graph for the page to draw. A problem built on a picture gives the picture's credit,
  licence and alt text, and `src`, where the page loads the saved copy (never what an
  AI saw in it, which could give answers away).
- GET /api/pictures/{name}: a picture saved with the course, from the pictures folder
  next to the course file (T7h6). Only a safe name that one of the course's pictures
  uses is served, so no other file can be reached this way.
- POST /api/start {nickname}: the student's mastery. (No problems are picked here: a
  pick is saved only when it is shown, so the record of picks stays true.)
- POST /api/answer: check one try at one step, save it, and say what the page shows
  next. A wrong first try gets why it is wrong and a hint, and one more try; a wrong
  second try also gets the right answer, and the step ends (decided 2026-11-26).
  A finished step also gets its `explanation`: why the answer is right.
  Text that cannot be read, such as "five", a choice that is not one of the options,
  or an order of other items, is not saved: the student answers again.
  The server works out which try this is from the tries saved since `started_at`,
  instead of trusting the page: a first try, then a second only after a wrong first.
  The same try sent twice (a reply lost on the way) gets the same reply and is saved
  once; anything else on a finished step is refused (409).
- POST /api/next {nickname}: a fresh batch of next problems, each with its reason,
  saved with save_picks so the record shows what the engine decided and why.
- POST /api/lesson/next {nickname, lesson_id}: the one next problem while practicing a
  lesson (selection.next_problem), saved the same way, or null when the lesson has
  nothing fresh left today. With no lesson_id, the whole course is the lesson.
  With an AI set up, it also starts writing a problem one ahead (live.py, T7g).
- GET /api/live: whether problems are being written live, and what it has done.
- POST /api/abilities {nickname}: the abilities the student has practiced, in any
  course (PRD decision 19), in the order of the shared list (data/abilities.json):
  each with its id, name, what it means, its number from 0 to 1, how many first
  tries practiced it, and the titles of the courses it was practiced in. Only
  abilities with at least one first try are listed. The other courses (courses.py)
  are loaded when the server starts, and what is written for them later counts too.
  The list is read once, at the start; if it can't be read, this request is refused
  (503) and no problems are written live until a restart, and practice goes on.
- POST /api/report {nickname, problem_id, reason, note}: a student reports a problem
  (T7i). From then on it is not picked for anyone, and live writing does not count it
  as a fresh problem, until someone checks it and clears the report
  (`python -m practice_engine.reports`). It can still be opened, so a page already
  showing it keeps working, and answers already given to it still count.

Head start (T11f): with HEAD_START=on in the settings, a skill the student has not
tried in this course starts a little higher when the abilities its steps name are
strong in their other courses. It is off unless turned on. The page still shows such
a skill at the usual starting number until the student tries it here.

Students go by nickname only. There is no sign-in: this is a local demo, so someone
writing their own requests could reopen a problem to get fresh first tries. Plugging
into Grassroot would add sign-in and server-side sessions (see PRD.md).
"""

import os
import random
from collections.abc import Callable, Mapping
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AwareDatetime, BaseModel, Field, StringConstraints

from practice_engine import __version__
from practice_engine.abilities import shared_abilities
from practice_engine.ai import AIClient, AIConfigError, client_from_env, read_env_file
from practice_engine.checking import can_read, check_answer, rounding_note, why_unreadable
from practice_engine.courses import DATA, load_every_course
from practice_engine.formulas import pretty, show_number, to_latex
from practice_engine.generate import picture_saved
from practice_engine.live import LiveWriter, load_generated
from practice_engine.mastery import (
    START_MASTERY,
    ability_mastery,
    head_start_for,
    is_mastered,
    step_table,
)
from practice_engine.models import (
    PICTURE_FILE,
    PICTURE_MIMES,
    TEMPLATE_VARIANTS,
    Course,
    Picture,
    Step,
    StepAnswer,
    fill_problem,
    generated_file,
    is_template,
    load_course,
    picture_path,
    validate_course,
)
from practice_engine.selection import Pick, next_problem, next_problems, ready_number
from practice_engine.storage import (
    MAX_NOTE_LENGTH,
    load_every_answer,
    load_history,
    load_mastery,
    load_tries,
    open_storage,
    reported_problems,
    save_answer,
    save_picks,
    save_report,
)

PAGE = Path(__file__).resolve().parent / "page"
REPO = Path(__file__).resolve().parents[2]
DEFAULT_COURSE = REPO / "data" / "ap-physics-c-energy-momentum" / "course.json"
DEFAULT_DB = REPO / "practice.db"  # *.db files are never committed (see .gitignore)

# How many next problems the page shows at once.
BATCH_SIZE = 3
# How long an opened problem stays open for answers. Older, and the page must reopen it.
OPEN_HOURS = 12
# Variants of a template problem are numbered 1 to this; the course check fills in and
# checks every one, so a student never gets a variant that was not checked.
MAX_VARIANT = TEMPLATE_VARIANTS

# A nickname: 1 to 24 letters, digits, spaces, "_" or "-", starting with a letter or
# digit and not ending with a space. Anything else, such as "<script>", is refused.
Nickname = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9](?:[A-Za-z0-9 _-]{0,22}[A-Za-z0-9_-])?$")
]


class StartRequest(BaseModel):
    nickname: Nickname


class LessonRequest(BaseModel):
    nickname: Nickname
    lesson_id: str | None = None  # None: practice the whole course


class ReportRequest(BaseModel):
    nickname: Nickname
    problem_id: str
    reason: Literal["wrong_answer", "confusing", "other"]  # storage.REPORT_REASONS
    note: str = Field(default="", max_length=MAX_NOTE_LENGTH)


class AnswerRequest(BaseModel):
    nickname: Nickname
    problem_id: str
    step_position: int = Field(ge=1)
    # What the student picked or typed: an option's text, typed text, or an order.
    given: str | list[str]
    seconds: float = Field(ge=0, le=24 * 60 * 60, allow_inf_nan=False)
    hints_used: int = Field(ge=0, le=10)
    # Which try the page thinks this is. The server checks it against the saved tries.
    attempt: int = Field(ge=1, le=2)
    started_at: AwareDatetime  # from GET /api/problems; must have a time zone
    # Which variant of a template problem was opened (from GET /api/problems).
    variant: int | None = Field(default=None, ge=1, le=MAX_VARIANT)


def create_app(
    course_path: str | Path = DEFAULT_COURSE,
    db_path: str | Path = DEFAULT_DB,
    clock: Callable[[], datetime] | None = None,
    ai: AIClient | None = None,
    generated_path: str | Path | None = None,
    live_options: dict | None = None,
    live_off_because: str = "No AI is set up (see .env.example).",
    data_folder: str | Path = DATA,
    head_start: bool = False,
) -> FastAPI:
    """Build the web app for one course file and one saved file.

    `clock` gives the current time with a time zone; tests pass their own.
    `generated_path` is the file of problems an AI wrote earlier: they are checked
    again and added to the course. With `ai` too, new problems are written one ahead
    while students practice, and kept in that file (`live_options` go to LiveWriter).
    `data_folder` holds every course (data/<folder>/course.json), so the student's
    abilities count their answers in the other courses too. `head_start` turns on the
    head start from those abilities (T11f); off, mastery is exactly as without it.
    Stops with a ValueError if the course file has faults.
    """
    # The shared list of abilities, read once. If it can't be read, practice goes on,
    # but without the page's abilities and without live writing until a restart.
    try:
        listed = shared_abilities()
    except ValueError as error:
        listed = None
        print(f"The list of abilities could not be read, so none are shown: {error}")
    course = load_course(course_path)
    # The course's folder: its saved pictures are in folder/pictures (decided 2026-12-16).
    folder = Path(course_path).parent
    # Problems may still be on their way: written lesson by lesson, or live.
    faults = validate_course(course, growing=True, check_abilities=listed is not None)
    if faults:
        raise ValueError("The course file has faults:\n" + "\n".join(faults))
    # A course problem on a picture whose saved copy is missing cannot be answered, so
    # it is left out, as load_generated does for written ones (review, 2026-12-16).
    kept = []
    for problem in course.problems:
        picture = next((p for p in course.pictures if p.id == problem.picture), None)
        if picture is not None and not picture_saved(folder, picture):
            print(f"Problem '{problem.id}' was left out: its picture's file is missing.")
        else:
            kept.append(problem)
    course.problems = kept
    if generated_path is not None:
        written, skipped = load_generated(course, generated_path, folder)
        for line in skipped:
            print(f"Written problems: {line}")
        course.problems = [*course.problems, *written]
    now = clock or (lambda: datetime.now(UTC))
    skill_names = {skill.id: skill.name for skill in course.skills}
    sources = {source.id: source for source in course.sources}
    pictures = {picture.id: picture for picture in course.pictures}
    picture_files = {picture.file: picture for picture in course.pictures}
    problems = {problem.id: problem for problem in course.problems}
    live = None
    if ai is not None:
        if generated_path is None:
            raise ValueError("Writing problems live needs a file to keep them in.")
        live = LiveWriter(
            course,
            ai,
            generated_path,
            on_new=lambda problem: problems.__setitem__(problem.id, problem),
            **({"folder": folder} | (live_options or {})),
        )
    # Every other course in the data folder, loaded once here, so a student's answers
    # there count toward their abilities (T11d). A broken one is left out with a line.
    # What is written for them later is picked up as it comes (other_courses).
    others, left_out = load_every_course(
        data_folder, course, course_path, check_abilities=listed is not None
    )
    for line in left_out:
        print(line)
    lessons = {lesson.id: lesson for unit in course.units for lesson in unit.lessons}
    # Lesson id -> the skills taught up to and including it, in curriculum order.
    taught_by: dict[str, set[str]] = {}
    so_far: set[str] = set()
    for lesson in lessons.values():
        so_far = so_far | set(lesson.skills)
        taught_by[lesson.id] = so_far

    app = FastAPI(title="Grassroot Personalized Practice", version=__version__)
    app.state.live = live
    app.mount("/page", StaticFiles(directory=PAGE), name="page")

    @app.middleware("http")
    async def always_fresh_page(request: Request, call_next):
        """Tell the browser to check for a newer copy of the page's files each time, so
        a student never practices on yesterday's page after an update. (The browser
        still reuses its copy when the file has not changed.)"""
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/page/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.exception_handler(RequestValidationError)
    async def refused(request: Request, error: RequestValidationError) -> JSONResponse:
        """A refused request: say where and why, but do not echo the input back, which
        could be a value (such as NaN) that cannot be written as JSON."""
        details = [{"loc": list(item["loc"]), "msg": item["msg"]} for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    def find_step(problem_id: str, position: int, variant: int | None) -> Step:
        """The step as the student saw it: a template's numbers filled in."""
        problem = problems.get(problem_id)
        if problem is None or not 1 <= position <= len(problem.steps):
            raise HTTPException(404, f"No step {position} in problem '{problem_id}'.")
        if is_template(problem):
            if variant is None:
                raise HTTPException(409, "This problem changes its numbers. Open it again.")
            problem = fill_problem(problem, variant)
        return problem.steps[position - 1]

    def student_state(db, fixed: Course, nickname: str):
        """The student's mastery in `fixed` and their answers there, read once so both
        come from the same rows. With head start on, skills begin from the raised
        numbers their abilities in the other courses give (T11f)."""
        history = load_history(db, fixed, nickname)
        if not head_start:
            return load_mastery(db, fixed, nickname), history
        answered = load_every_answer(db, other_courses(), nickname)
        starts = head_start_for(fixed, nickname, answered, history)
        return load_mastery(db, fixed, nickname, starts), history

    def mastery_view(db, nickname: str) -> list[dict]:
        state, history = student_state(db, course, nickname)
        # Skills with at least one first try, so the page can tell "not started" apart.
        tried = {
            problems[answer.problem_id].steps[answer.step_position - 1].skill
            for answer in history
            if answer.attempt == 1
            and answer.problem_id in problems
            and answer.step_position <= len(problems[answer.problem_id].steps)
        }
        # The same number the picks use, so the page never offers a skill they hold back.
        first_tries = [answer for answer in history if answer.attempt == 1]
        ready_at = ready_number(first_tries, step_table(course))
        return [
            {
                "id": skill.id,
                "name": skill.name,
                # A skill not tried here shows the usual start, head start or not:
                # the page never claims what the student has not shown in this course.
                # Once tried, a head-started skill's number moves on from the raised
                # start, and the page does not yet say that part came from another
                # course: add a short note saying so before HEAD_START is turned on
                # for students (review, 2026-12-21).
                "mastery": round(
                    state.mastery[skill.id] if skill.id in tried else START_MASTERY, 4
                ),
                "mastered": is_mastered(state, history, skill.id, course),
                "tried": skill.id in tried,
                # Every skill it builds on is known well enough to start it now.
                "ready": all(state.mastery[p] >= ready_at for p in skill.prerequisites),
            }
            for skill in course.skills
        ]

    def pick_view(pick: Pick, known: dict | None = None) -> dict:
        """The pick for the page. `known` is the problems the pick was made from (the
        request's snapshot), so a problem added meanwhile can't be missing."""
        known = known or problems
        problem = known[pick.problem_id]
        missed = None
        if pick.missed_step is not None:
            missed_problem = known[pick.missed_step.problem_id]
            if is_template(missed_problem):  # show the numbers the student saw
                missed_problem = fill_problem(missed_problem, pick.missed_step.variant or 1)
            position = pick.missed_step.step_position
            missed = {
                "problem_title": missed_problem.title,
                "step_position": position,
                "step_prompt": missed_problem.steps[position - 1].prompt,
            }
        return {
            "problem_id": problem.id,
            "title": problem.title,
            "difficulty": problem.difficulty,
            "reason": pick.reason,
            "rule": pick.rule,
            "challenge": pick.challenge,
            "is_follow_up": pick.is_follow_up,
            "skill_id": pick.target_skill,
            "skill_name": skill_names[pick.target_skill],
            "missed": missed,
            "generated": problem.generated,
        }

    def snapshot():
        """The course as it is now. Live writing adds problems by putting in a new
        list, so one request works on one unchanging list from start to end."""
        return course.model_copy(update={"problems": list(course.problems)})

    def other_courses() -> list[Course]:
        """Every other course in the data folder, with the problems written for it so
        far, by another server or the writing command too. A file is read again only
        when it has changed, and then only the new problems are checked."""
        for known in others:
            for line in known.refresh():
                print(line)
        return [known.course for known in others]

    def next_batch(db, nickname: str) -> list[dict]:
        moment = now()
        fixed = snapshot()
        state, history = student_state(db, fixed, nickname)
        held = reported_problems(db, fixed)
        picks = next_problems(fixed, state, history, moment, count=BATCH_SIZE, held=held)
        save_picks(db, fixed, nickname, picks, moment)
        known = {problem.id: problem for problem in fixed.problems}
        return [pick_view(pick, known) for pick in picks]

    @app.get("/health")
    def health() -> dict[str, str]:
        """Quick check that the server is up."""
        return {"status": "ok", "service": "practice-engine", "version": __version__}

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(PAGE / "index.html")

    @app.get("/api/course")
    def course_view() -> dict:
        return {
            "id": course.id,
            "title": course.title,
            "skills": [{"id": skill.id, "name": skill.name} for skill in course.skills],
            "problem_ids": list(problems),
            "units": [
                {
                    "title": unit.title,
                    "lessons": [
                        {
                            "id": lesson.id,
                            "title": lesson.title,
                            "skills": lesson.skills,
                            "notes": lesson.notes,
                        }
                        for lesson in unit.lessons
                    ],
                }
                for unit in course.units
            ],
        }

    @app.get("/api/problems/{problem_id}")
    def problem_view(problem_id: str) -> dict:
        problem = problems.get(problem_id)
        if problem is None:
            raise HTTPException(404, f"No problem '{problem_id}'.")
        variant = random.randint(1, MAX_VARIANT) if is_template(problem) else None
        problem = fill_problem(problem, variant)
        steps = []
        for position, step in enumerate(problem.steps, start=1):
            sent = {
                "position": position,
                "prompt": step.prompt,
                "kind": step.kind,
                "hint": step.hint,
                "skill_name": skill_names[step.skill],
            }
            if step.kind == "choice":
                sent["options"] = random.sample(step.options, len(step.options))
            if step.kind == "order":
                sent["items"] = _shuffled(step.answer)
            if step.kind == "expression":
                sent["symbols"] = step.symbols
            if step.kind == "number":
                sent["rounding"] = rounding_note(step, problem.prompt)
            steps.append(sent)
        graph = None
        if problem.graph is not None:
            graph = {
                "x_label": problem.graph.x_label,
                "y_label": problem.graph.y_label,
                "points": problem.graph.points,
            }
        source = sources.get(problem.source) if problem.source else None
        picture = pictures.get(problem.picture) if problem.picture else None
        return {
            "id": problem.id,
            "title": problem.title,
            "prompt": problem.prompt,
            "difficulty": problem.difficulty,
            "steps": steps,
            "graph": graph,
            "source": source.model_dump() if source is not None else None,
            "picture": _picture_view(picture) if picture is not None else None,
            "variant": variant,
            "generated": problem.generated,
            "started_at": now().isoformat(),
        }

    @app.get("/api/pictures/{name}")
    def picture_file(name: str) -> FileResponse:
        # The name is checked before anything on disk is touched, and the path is
        # built from the course's own record, never from the request.
        picture = picture_files.get(name) if PICTURE_FILE.fullmatch(name) else None
        if picture is None:
            raise HTTPException(404, "No such picture.")
        path = picture_path(folder, picture)
        if not path.is_file():
            raise HTTPException(404, "No such picture.")
        return FileResponse(
            path,
            media_type=PICTURE_MIMES[path.suffix.lstrip(".")],
            # A saved picture never changes, so the browser may keep it for a day.
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.post("/api/start")
    def start(request: StartRequest) -> dict:
        with closing(open_storage(db_path)) as db:
            return {
                "nickname": request.nickname,
                "mastery": mastery_view(db, request.nickname),
            }

    @app.post("/api/next")
    def next_view(request: StartRequest) -> dict:
        with closing(open_storage(db_path)) as db:
            return {"picks": next_batch(db, request.nickname)}

    @app.post("/api/lesson/next")
    def lesson_next(request: LessonRequest) -> dict:
        taught = None
        if request.lesson_id is None:
            focus = None  # the whole course, with the usual readiness rule
        elif request.lesson_id in lessons:
            focus = set(lessons[request.lesson_id].skills)
            taught = taught_by[request.lesson_id]
        else:
            raise HTTPException(404, f"No lesson '{request.lesson_id}'.")
        moment = now()
        fixed = snapshot()
        with closing(open_storage(db_path)) as db:
            state, history = student_state(db, fixed, request.nickname)
            held = reported_problems(db, fixed)
            pick = next_problem(fixed, state, history, moment, focus, taught, held)
            if pick is not None:
                save_picks(db, fixed, request.nickname, [pick], moment)
        writing = False
        if live is not None and request.lesson_id is not None:
            # Also when nothing is left: that is how a new course gets its first problems.
            # A reported problem is not a fresh one, so it counts as seen.
            seen = {answer.problem_id for answer in history} | held
            if pick is not None:
                seen.add(pick.problem_id)
            writing = live.after_pick(lessons[request.lesson_id], state, seen)
        if pick is None:
            return {"pick": None, "writing": writing}
        return {"pick": pick_view(pick, {p.id: p for p in fixed.problems})}

    @app.post("/api/abilities")
    def abilities_view(request: StartRequest) -> dict:
        if listed is None:  # it could not be read when the server started
            raise HTTPException(503, "The list of abilities can't be read right now.")
        courses = [snapshot(), *other_courses()]
        titles = {known.id: known.title for known in courses}
        with closing(open_storage(db_path)) as db:
            answered = load_every_answer(db, courses, request.nickname)
        numbers = ability_mastery(request.nickname, answered)
        return {
            "abilities": [
                {
                    "id": ability.id,
                    "name": ability.name,
                    "means": ability.means,
                    "mastery": round(numbers[ability.id].mastery, 4),
                    "first_tries": numbers[ability.id].first_tries,
                    "courses": [titles[course_id] for course_id in numbers[ability.id].courses],
                }
                for ability in listed
                if ability.id in numbers
            ]
        }

    @app.post("/api/report")
    def report(request: ReportRequest) -> dict:
        fixed = snapshot()
        if not any(problem.id == request.problem_id for problem in fixed.problems):
            raise HTTPException(404, f"No problem '{request.problem_id}'.")
        with closing(open_storage(db_path)) as db:
            save_report(
                db,
                fixed,
                request.nickname,
                request.problem_id,
                request.reason,
                request.note,
                now(),
            )
        return {"reported": True}

    @app.get("/api/live")
    def live_view() -> dict:
        if live is None:
            return {"on": False, "stopped_because": live_off_because}
        return live.status()

    @app.post("/api/answer")
    def answer(request: AnswerRequest) -> dict:
        step = find_step(request.problem_id, request.step_position, request.variant)
        variant = request.variant if is_template(problems[request.problem_id]) else None
        given = request.given
        if not (can_read(step, given) and _fits(step, given)):
            why = why_unreadable(step, given) if step.kind == "expression" else None
            return {"readable": False, "correct": None, "step_done": False, "why": why}
        moment = now()
        if request.started_at > moment or moment - request.started_at > timedelta(hours=OPEN_HOURS):
            raise HTTPException(409, "This problem was opened too long ago. Open it again.")
        with closing(open_storage(db_path)) as db:
            tries = load_tries(
                db,
                course,
                request.nickname,
                request.problem_id,
                request.step_position,
                since=request.started_at,
            )
            if tries and tries[0][0].variant != variant:
                raise HTTPException(
                    409, "This step was answered with other numbers. Open it again."
                )
            last = tries[-1] if tries else None
            if last and last[0].attempt == request.attempt and last[1] == given:
                # The same try again (its reply was lost): answer it again, save nothing.
                correct = tries[-1][0].correct
            else:
                if not tries:
                    expected = 1
                elif len(tries) == 1 and not tries[0][0].correct:
                    expected = 2
                else:
                    raise HTTPException(409, "This step is already finished.")
                if request.attempt != expected:
                    raise HTTPException(409, f"This should be try {expected} at this step.")
                correct = check_answer(step, given)
                step_answer = StepAnswer(
                    nickname=request.nickname,
                    problem_id=request.problem_id,
                    step_position=request.step_position,
                    correct=correct,
                    seconds=request.seconds,
                    hints_used=request.hints_used,
                    answered_at=moment,
                    attempt=request.attempt,
                    variant=variant,
                )
                save_answer(db, course, step_answer, given)
            mastery = mastery_view(db, request.nickname)
        last_try = request.attempt == 2
        return {
            "readable": True,
            "correct": correct,
            "attempt": request.attempt,
            "step_done": correct or last_try,
            "why": None if correct else _why_wrong(step, given),
            "hint": None if correct else step.hint,
            # Why the answer is right, only once the step is finished, so it never
            # gives the answer away.
            "explanation": step.explanation if (correct or last_try) else None,
            "right_answer": _right_answer(step) if not correct and last_try else None,
            # An expression step's right answer as math, for the page's math view.
            "right_answer_latex": (
                to_latex(step.answer, step.symbols)
                if step.kind == "expression" and not correct and last_try
                else None
            ),
            "mastery": mastery,
        }

    return app


def _picture_view(picture: Picture) -> dict:
    """A picture for the page: what to show, its alt text, its full description (what
    the AI that looked at it saw, every label and what each number points to), read out
    only by screen readers, and its credit. Short alt text cannot carry a labelled
    diagram, so a student who cannot see it needs the description (decided 2026-12-16)."""
    return {
        "title": picture.title,
        "author": picture.author,
        "date": picture.date,
        "licence": picture.licence,
        "licence_url": picture.licence_url,
        "url": picture.url,
        "credit": picture.credit,
        "alt": picture.alt,
        "description": picture.shows,
        "width": picture.width,
        "height": picture.height,
        "src": f"/api/pictures/{picture.file}",
    }


def _shuffled(items: list[str]) -> list[str]:
    """The items in a random order that is never already the right one.

    With only two items that would give the answer away (just swap them), so then
    either order may come.
    """
    shuffled = list(items)
    random.shuffle(shuffled)
    while len(items) > 2 and shuffled == items:
        random.shuffle(shuffled)
    return shuffled


def _same(first: str, second: str) -> bool:
    """Two texts match, ignoring capitals and spaces at the ends."""
    return first.strip().casefold() == second.strip().casefold()


def _fits(step: Step, given: str | list[str]) -> bool:
    """False for an answer that makes no sense for the step, so it is asked again.

    A choice must be one of the options; an order must hold exactly the step's items.
    Such an answer is not a sign of what the student knows, so it is not saved.
    """
    if step.kind == "choice":
        return any(_same(option, given) for option in step.options)
    if step.kind == "order":

        def norm(items: list[str]) -> list[str]:
            return sorted(item.strip().casefold() for item in items)

        return norm(given) == norm(step.answer)
    return True


def _why_wrong(step: Step, given: str | list[str]) -> str | None:
    """The course's message for a wrong option, if the step has one for `given`."""
    if step.kind != "choice" or not step.feedback or not isinstance(given, str):
        return None
    for option, message in step.feedback.items():
        if _same(option, given):
            return message
    return None


def _right_answer(step: Step) -> str | list[str]:
    """The step's answer as the page shows it: text, a number as text, or an order."""
    if step.kind == "number":
        if step.answer == int(step.answer):
            return f"{int(step.answer):,}".replace("-", "−")  # such as 30, 1,400 or −240
        if round(step.answer, 2) == step.answer:
            return f"{step.answer:,}".replace("-", "−")  # such as 5.48
        return show_number(step.answer)  # a template's worked-out answer, like 9.18
    if step.kind == "expression":
        return pretty(step.answer)  # like √(2·g·h), not code
    return step.answer


def live_off_reason(settings: Mapping[str, str]) -> str | None:
    """Why live writing is off with these settings, in one sentence, or None if it is
    meant to be on."""
    if not settings.get("OPENAI_API_KEY"):
        return "No OpenAI key is set up (see .env.example)."
    if settings.get("LIVE_WRITING", "on") == "off":
        return "Live writing is turned off (LIVE_WRITING=off)."
    return None


def head_start_on(settings: Mapping[str, str]) -> bool:
    """Whether the head start (T11f) is on with these settings: only HEAD_START=on
    turns it on. Off when missing or "off"; anything else is said in one line, and
    it stays off, the safer choice. (decided 2026-12-21)"""
    value = settings.get("HEAD_START", "off")
    if value not in ("on", "off"):
        print(f"HEAD_START is '{value}', not on or off, so the head start stays off.")
    return value == "on"


def _app_from_settings() -> FastAPI:
    """The app `uvicorn practice_engine.api:app` serves (see __getattr__ below). Problems
    written earlier are kept in data/generated/<course folder>/problems.json. Live
    writing is on when the .env file has an OpenAI key (see .env.example) and
    LIVE_WRITING is not "off"; a wrong setting is said in one sentence, and practice
    runs without it. The head start is on only with HEAD_START=on."""
    # The .env file's settings, with the shell's winning; os.environ is left as it is.
    settings = {**read_env_file(REPO / ".env"), **os.environ}
    course_path = Path(settings.get("PRACTICE_COURSE") or DEFAULT_COURSE)
    generated = generated_file(REPO / "data", course_path.parent.name)
    ai, off_because = None, live_off_reason(settings)
    if off_because is None:
        try:
            ai = client_from_env(settings)
        except AIConfigError as error:
            off_because = f"Live writing is off: {error}"
            print(off_because)
    return create_app(
        course_path,
        os.environ.get("PRACTICE_DB", DEFAULT_DB),
        None,
        ai,
        generated,
        live_off_because=off_because or "",
        head_start=head_start_on(settings),
    )


def __getattr__(name: str) -> object:
    """Python calls this when this file is asked for a name it does not have. The `app`
    uvicorn serves is built here, the first time it is asked for, so a test or a command
    that only imports this file never loads the real courses or reads the .env file."""
    if name != "app":
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
    app = globals()["app"] = _app_from_settings()
    return app
