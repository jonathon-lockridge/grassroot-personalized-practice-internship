"""Remember students between sessions (step T5), in one local SQLite file.

SQLite is a small database that lives in a single file and comes with Python, so
nothing new needs installing. The file has four tables:

- students: one row per nickname and course.
- answers: every step answer, in the order it arrived. Rows are only ever added
  (and removed when a student is forgotten), never changed. Each row also keeps the
  course and the step's skill at the time it was saved, so a later edit to the
  course file can be noticed. A `given` column holds what the student typed or
  picked, written as JSON text (a standard way to write values as text), so T8 can
  see which wrong option was chosen and read it back exactly: typed text keeps its
  quote marks, a number has none, and an order is a list in square brackets. It may
  be left empty. A `variant` column says which version of a template problem was
  answered (see models.fill_problem), so the answer is checked against its numbers.
- picks: every next problem the engine chose, with its reason (PRD decision 4), the
  rule that made it, and whether it was meant as a "solid" or a "stretch" problem
  (see selection.py).
- reports: every "Report a problem" a student sent (T7i): which problem, why (one of
  REPORT_REASONS), and their note. A problem with a report that is not cleared is
  not picked again for anyone, until someone checks it and clears its reports
  (`python -m practice_engine.reports`). Cleared reports are kept, with the time.

The engine checks each answer itself. An answer comes in marked right or wrong, but
save_answer works it out again from what the student gave, with check_answer, and
refuses the answer if the two disagree, so nothing can claim a wrong answer was
right. When nothing was given, there is nothing to check: an answer marked right is
then refused, and one marked wrong is saved (such as a step the student gave up on;
marking it wrong can only lower their own mastery).

Mastery is not stored. It is worked out again each time by replaying the saved
answers through update_mastery, oldest first. That keeps the answers as the only
record of what happened, so a saved number can never disagree with the history.
The time on each answer decides the order, not the order the answers arrived in.
If the course is edited later, answers to a step that is gone, or that now
practices a different skill, are skipped, as mastery.py and selection.py do.
check_saved_answers lists them so the change can be looked at.

The helpers:

- open_storage(path): open the file, making it and its tables if needed. A file made
  by an older version (an older SCHEMA_VERSION) is refused with a plain message.
- save_answer(db, course, answer, given=None): check and save one step answer.
  True if it was new, False if the same answer was already saved.
- load_history(db, course, nickname): the student's saved answers, oldest first.
- load_tries(db, course, nickname, problem_id, step_position, since): the student's
  saved tries at one step from `since` on, oldest first, each with what was given.
- load_mastery(db, course, nickname): the student's MasteryState, rebuilt.
- load_every_answer(db, courses, nickname): the student's answers in every course,
  each with its step, for working out abilities (PRD decision 19). An answer's
  ability is not saved: it is read from the course as it is now, so if a step's
  ability is changed later, its old answers count toward the new one.
- check_saved_answers(db, course): plain complaints about saved answers that no
  longer match the course file. An empty list means they all match.
- save_picks(db, course, nickname, picks, created_at) and load_picks(db, course,
  nickname): record a batch of next problems, and read them all back.
- save_report(db, course, nickname, problem_id, reason, note, reported_at): save one
  report. reported_problems(db, course): the ids held back by a report.
  load_reports(db, course_id=None, include_cleared=False): the reports, oldest first.
  clear_reports(db, problem_id, cleared_at): put a problem back; gives how many cleared.
- list_students(db, course_id=None): every nickname with saved answers or picks,
  in alphabetical order.
- forget_student(db, nickname): delete every row about a student (their reports
  stay, with the name taken off); gives back how many rows went or changed.

Times are saved as text in UTC (world time), always in the same form, such as
2026-11-20T10:00:00.000000+00:00, so sorting the text sorts the times. They come
back as times with a time zone. A time without a time zone is refused, because we
cannot tell which moment it means.

Loaded times have a time zone, so pass a time with one too, such as
datetime.now(UTC), as `now` when giving a loaded history to next_problems.

Open one connection for each request or session (open_storage), and close it when
done. A connection should not be shared between threads.

Every query passes its values separately from the SQL text (the `?` marks), so a
nickname containing quotes is stored as plain text and cannot change the query.

Nothing here knows about algebra or physics.
"""

import json
import math
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from practice_engine.checking import check_answer
from practice_engine.mastery import find_step, new_mastery_state, step_table, update_mastery
from practice_engine.models import (
    Course,
    MasteryState,
    Step,
    StepAnswer,
    fill_problem,
    is_template,
)
from practice_engine.selection import MissedStep, Pick

# What a student can give as an answer: text, a number, or a list of texts (an order).
Given = str | int | float | list[str] | None

# The tables. `seq` numbers each row in the order it was saved, so answers with the
# same time come back in the order they arrived. UNIQUE says what makes an answer
# "the same answer": the same student, course, problem, step, try and time. A second
# copy of it is not stored.
SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    nickname TEXT NOT NULL,
    course_id TEXT NOT NULL,
    first_seen_at TEXT NOT NULL,  -- time of the first answer or pick saved for them
    PRIMARY KEY (nickname, course_id)
);
CREATE TABLE IF NOT EXISTS answers (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    nickname TEXT NOT NULL,
    course_id TEXT NOT NULL,
    problem_id TEXT NOT NULL,
    step_position INTEGER NOT NULL,
    skill_id TEXT NOT NULL,
    correct INTEGER NOT NULL,
    seconds REAL NOT NULL,
    hints_used INTEGER NOT NULL,
    attempt INTEGER NOT NULL,
    answered_at TEXT NOT NULL,
    given TEXT,
    variant INTEGER,  -- which version of a template problem; empty for other problems
    UNIQUE (nickname, course_id, problem_id, step_position, attempt, answered_at)
);
CREATE TABLE IF NOT EXISTS picks (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    nickname TEXT NOT NULL,
    course_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    position INTEGER NOT NULL,
    problem_id TEXT NOT NULL,
    target_skill TEXT NOT NULL,
    rule TEXT NOT NULL,  -- which rule made the pick, one of selection.PICK_RULES
    challenge TEXT NOT NULL,  -- "solid" or "stretch", one of selection.CHALLENGES
    is_follow_up INTEGER NOT NULL,
    missed_problem_id TEXT,
    missed_step_position INTEGER,
    reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reports (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    nickname TEXT NOT NULL,
    course_id TEXT NOT NULL,
    problem_id TEXT NOT NULL,
    reason TEXT NOT NULL,  -- one of REPORT_REASONS
    note TEXT NOT NULL,  -- what the student wrote; may be empty
    reported_at TEXT NOT NULL,
    cleared_at TEXT  -- when someone checked it and put the problem back; empty until then
);
"""

# The layout of the tables above, as a number SQLite keeps inside the file (its
# "user_version"). Raise it whenever the layout or the meaning of a column changes.
# 1: picks has a rule column, and `given` is JSON text.
# 2: picks has a challenge column.
# 3: answers has a variant column (a layout-2 file gains it when opened).
# 4: a reports table (a layout-2 or 3 file gains it when opened).
SCHEMA_VERSION = 4

# Why a student reports a problem (T7i). The page shows each in plain words.
REPORT_REASONS = ("wrong_answer", "confusing", "other")
# The longest note a report can carry, in characters.
MAX_NOTE_LENGTH = 500

# One delete for every table that holds rows about a student, for forget_student.
FORGET_QUERIES = (
    "DELETE FROM students WHERE nickname = ?",
    "DELETE FROM answers WHERE nickname = ?",
    "DELETE FROM picks WHERE nickname = ?",
    # A report keeps holding its problem back, so it stays, without the name (review
    # 2026-12-15): otherwise forgetting a student would put an unchecked problem back.
    "UPDATE reports SET nickname = '' WHERE nickname = ?",
)

# Adds the student's row the first time an answer or pick is saved for them.
_ADD_STUDENT = (
    "INSERT OR IGNORE INTO students (nickname, course_id, first_seen_at) VALUES (?, ?, ?)"
)


def open_storage(path: str | Path) -> sqlite3.Connection:
    """Open the file at `path`, making it and its tables if they do not exist yet.

    Stops with a ValueError if the file was made by an older version of the engine
    (its tables have a different layout), rather than failing later or mixing old and
    new kinds of rows. Close it when done, for example with `contextlib.closing`.
    """
    db = sqlite3.connect(path)
    version = db.execute("PRAGMA user_version").fetchone()[0]
    has_tables = db.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'").fetchone()[0]
    if has_tables and version in (2, 3):
        # Layout 2 lacks the variant column, so add it; layout 3 lacks only the reports
        # table, which SCHEMA below makes. Nothing else changes. One locked transaction,
        # read again inside it, so two requests opening the file at once add it only
        # once, and a crash part way leaves the file as it was.
        db.isolation_level = None  # this block manages its own transaction
        db.execute("BEGIN IMMEDIATE")
        try:
            columns = {row[1] for row in db.execute("PRAGMA table_info(answers)")}
            if "variant" not in columns:
                db.execute("ALTER TABLE answers ADD COLUMN variant INTEGER")
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
        finally:
            db.isolation_level = ""  # back to Python's usual handling
        version = SCHEMA_VERSION
    if has_tables and version != SCHEMA_VERSION:
        db.close()
        raise ValueError(
            f"The file {path} was made by an older version of the engine (layout "
            f"{version}, not {SCHEMA_VERSION}), so it cannot be read safely. Start a new file."
        )
    with db:
        db.executescript(SCHEMA)
        db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")  # a fixed number, not user text
    return db


def save_answer(
    db: sqlite3.Connection, course: Course, answer: StepAnswer, given: Given = None
) -> bool:
    """Check and save one step answer. True if it was new, False if already saved.

    `given` is what the student typed or picked. Stops with a ValueError if the
    answer's time has no time zone, if the course has no such problem or step, if
    the answer's right/wrong flag disagrees with checking `given` (see the top of
    this file), if it is marked right but nothing was given, or if an answer with
    the same identity (student, course, problem, step, try and time) was already
    saved with different details.
    """
    answered_at = _to_text(answer.answered_at)
    if not math.isfinite(answer.seconds):
        raise ValueError(f"The answer's seconds ({answer.seconds}) is not a usable number.")
    step = find_step(course, answer.problem_id, answer.step_position)
    problem = next(p for p in course.problems if p.id == answer.problem_id)
    if is_template(problem):
        if answer.variant is None:
            raise ValueError(
                f"'{answer.problem_id}' changes its numbers, so an answer to it must say "
                "which variant was answered."
            )
        step = fill_problem(problem, answer.variant).steps[answer.step_position - 1]
    step_right = None if given is None else check_answer(step, given)
    _check_flag(answer, step_right, given)
    row = (
        answer.nickname,
        course.id,
        answer.problem_id,
        answer.step_position,
        step.skill,
        int(answer.correct),
        answer.seconds,
        answer.hints_used,
        answer.attempt,
        answered_at,
        None if given is None else json.dumps(given),
        answer.variant,
    )
    with db:  # one transaction: both rows are saved, or neither
        db.execute(_ADD_STUDENT, (answer.nickname, course.id, answered_at))
        added = db.execute(
            "INSERT INTO answers (nickname, course_id, problem_id, step_position, skill_id,"
            " correct, seconds, hints_used, attempt, answered_at, given, variant)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT DO NOTHING",
            row,
        ).rowcount
    if added:
        return True
    # Already there. If the details differ, one of the two is a mistake: say so.
    saved = db.execute(
        "SELECT nickname, course_id, problem_id, step_position, skill_id, correct, seconds,"
        " hints_used, attempt, answered_at, given, variant FROM answers"
        " WHERE nickname = ? AND course_id = ? AND problem_id = ? AND step_position = ?"
        " AND attempt = ? AND answered_at = ?",
        (
            answer.nickname,
            course.id,
            answer.problem_id,
            answer.step_position,
            answer.attempt,
            answered_at,
        ),
    ).fetchone()
    if saved != row:
        raise ValueError(
            f"An answer by '{answer.nickname}' to step {answer.step_position} of "
            f"'{answer.problem_id}' (try {answer.attempt}, at {answered_at}) is already "
            "saved with different details."
        )
    return False


def _check_flag(answer: StepAnswer, step_right: bool | None, given: Given) -> None:
    """Refuse an answer whose right/wrong flag the engine cannot confirm.

    `step_right` is what check_answer said about `given`, or None if nothing was given.
    """
    where = f"Step {answer.step_position} of '{answer.problem_id}'"
    if step_right is None:
        if answer.correct:
            raise ValueError(
                f"{where} is marked right, but nothing was given, so it cannot be checked."
            )
        return  # marked wrong with nothing given: nothing to check
    if step_right != answer.correct:
        said, really = ("right", "wrong") if answer.correct else ("wrong", "right")
        raise ValueError(f"{where} is marked {said}, but {given!r} is {really}.")


def load_history(db: sqlite3.Connection, course: Course, nickname: str) -> list[StepAnswer]:
    """The student's saved answers in this course, oldest first.

    Answers with the same time come back in the order they were saved. An answer
    whose step is gone from the course, or now practices a different skill than when
    it was saved, is left out, as in load_mastery, so a follow-up never names a skill
    the student did not miss.
    """
    skill_now = {place: step.skill for place, step in step_table(course).items()}
    return [
        step_answer
        for step_answer, saved_skill in _load_answers(db, course, nickname)
        if skill_now.get((step_answer.problem_id, step_answer.step_position)) == saved_skill
    ]


def load_tries(
    db: sqlite3.Connection,
    course: Course,
    nickname: str,
    problem_id: str,
    step_position: int,
    since: datetime,
) -> list[tuple[StepAnswer, Given]]:
    """The student's saved tries at one step, answered at `since` or later, oldest first.

    Each item is (the answer, what the student gave, or None if nothing was saved).
    The server uses this to work out which try comes next, instead of trusting the page.
    """
    rows = db.execute(
        "SELECT correct, seconds, hints_used, answered_at, attempt, given, variant FROM answers"
        " WHERE nickname = ? AND course_id = ? AND problem_id = ? AND step_position = ?"
        " AND answered_at >= ? ORDER BY answered_at, seq",
        (nickname, course.id, problem_id, step_position, _to_text(since)),
    ).fetchall()
    return [
        (
            StepAnswer(
                nickname=nickname,
                problem_id=problem_id,
                step_position=step_position,
                correct=bool(correct),
                seconds=seconds,
                hints_used=hints_used,
                answered_at=_from_text(answered_at),
                attempt=attempt,
                variant=variant,
            ),
            None if given is None else json.loads(given),
        )
        for correct, seconds, hints_used, answered_at, attempt, given, variant in rows
    ]


def load_mastery(
    db: sqlite3.Connection,
    course: Course,
    nickname: str,
    starts: dict[str, float] | None = None,
) -> MasteryState:
    """The student's mastery, rebuilt by replaying their saved answers, oldest first.

    A student with no saved answers gets a new student's state. An answer whose
    step is gone from the course, or now practices a different skill than when it
    was saved, is skipped, so it is never counted toward the wrong skill (see
    check_saved_answers to list them). `starts` is a head start (T11f,
    mastery.head_start_for): skills given there start from that number, not the usual.
    """
    skill_now = {place: step.skill for place, step in step_table(course).items()}
    state = new_mastery_state(course, nickname, starts)
    for step_answer, saved_skill in _load_answers(db, course, nickname):
        if skill_now.get((step_answer.problem_id, step_answer.step_position)) == saved_skill:
            state = update_mastery(state, step_answer, course)
    return state


def load_every_answer(
    db: sqlite3.Connection, courses: list[Course], nickname: str
) -> list[tuple[StepAnswer, Step, str]]:
    """The student's saved answers in every one of `courses`, oldest first.

    Each item is (the answer, the step it answers as the course is now, the course's
    id), for working out abilities (mastery.ability_mastery). The same rule as
    load_mastery applies: an answer whose step is gone, or now practices a different
    skill than when it was saved, is left out. So is an answer in a course not given.
    A template problem's step comes unfilled: its ability, kind and number of options
    are the same in every variant.
    """
    tables = {course.id: step_table(course) for course in courses}
    kept = []
    for answer, saved_skill, course_id in _answer_rows(db, nickname, None):
        step = tables.get(course_id, {}).get((answer.problem_id, answer.step_position))
        if step is not None and step.skill == saved_skill:
            kept.append((answer, step, course_id))
    return kept


def check_saved_answers(
    db: sqlite3.Connection, course: Course, nickname: str | None = None
) -> list[str]:
    """Plain complaints about saved answers that no longer match the course file.

    An answer no longer matches when its problem or step is gone, or when the step
    now practices a different skill than when it was saved. Give `nickname` to
    check one student only. An empty list means every saved answer still matches.
    """
    rows = db.execute(
        "SELECT DISTINCT problem_id, step_position, skill_id FROM answers"
        " WHERE course_id = ? AND (? IS NULL OR nickname = ?)"
        " ORDER BY problem_id, step_position",
        (course.id, nickname, nickname),
    ).fetchall()
    complaints = []
    for problem_id, step_position, saved_skill in rows:
        try:
            skill_now = find_step(course, problem_id, step_position).skill
        except ValueError:
            complaints.append(
                f"Step {step_position} of '{problem_id}' was answered but is no longer "
                "in the course."
            )
            continue
        if skill_now != saved_skill:
            complaints.append(
                f"Step {step_position} of '{problem_id}' practiced '{saved_skill}' when "
                f"answered, but now practices '{skill_now}'."
            )
    return complaints


def save_picks(
    db: sqlite3.Connection,
    course: Course,
    nickname: str,
    picks: list[Pick],
    created_at: datetime,
) -> None:
    """Record one batch of next problems the engine chose, in order, with reasons."""
    created = _to_text(created_at)
    rows = [
        (
            nickname,
            course.id,
            created,
            position,
            pick.problem_id,
            pick.target_skill,
            pick.rule,
            pick.challenge,
            int(pick.is_follow_up),
            pick.missed_step.problem_id if pick.missed_step else None,
            pick.missed_step.step_position if pick.missed_step else None,
            pick.reason,
        )
        for position, pick in enumerate(picks, start=1)
    ]
    with db:
        db.execute(_ADD_STUDENT, (nickname, course.id, created))
        db.executemany(
            "INSERT INTO picks (nickname, course_id, created_at, position, problem_id,"
            " target_skill, rule, challenge, is_follow_up, missed_problem_id,"
            " missed_step_position, reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )


def load_picks(
    db: sqlite3.Connection, course: Course, nickname: str
) -> list[tuple[datetime, Pick]]:
    """Every pick recorded for the student in this course, oldest batch first.

    Each item is (when the batch was made, the pick).
    """
    rows = db.execute(
        "SELECT created_at, problem_id, target_skill, rule, challenge, is_follow_up,"
        " missed_problem_id, missed_step_position, reason FROM picks"
        " WHERE nickname = ? AND course_id = ? ORDER BY created_at, seq",
        (nickname, course.id),
    ).fetchall()
    saved = []
    for (
        created,
        problem_id,
        target_skill,
        rule,
        challenge,
        is_follow_up,
        missed_problem,
        missed_step,
        reason,
    ) in rows:
        missed = None
        if missed_problem is not None:
            missed = MissedStep(problem_id=missed_problem, step_position=missed_step)
        pick = Pick(
            problem_id=problem_id,
            reason=reason,
            is_follow_up=bool(is_follow_up),
            target_skill=target_skill,
            rule=rule,
            challenge=challenge,
            missed_step=missed,
        )
        saved.append((_from_text(created), pick))
    return saved


class Report(NamedTuple):
    """One "Report a problem" from a student, as load_reports gives it back."""

    nickname: str
    course_id: str
    problem_id: str
    reason: str
    note: str
    reported_at: datetime
    cleared_at: datetime | None


def save_report(
    db: sqlite3.Connection,
    course: Course,
    nickname: str,
    problem_id: str,
    reason: str,
    note: str,
    reported_at: datetime,
) -> None:
    """Save one report. From now on the problem is not picked for anyone, until its
    reports are cleared. Stops with a ValueError if the course has no such problem,
    the reason is not one of REPORT_REASONS, or the note is longer than
    MAX_NOTE_LENGTH. Spaces around the note are dropped."""
    if not any(problem.id == problem_id for problem in course.problems):
        raise ValueError(f"The course has no problem '{problem_id}' to report.")
    if reason not in REPORT_REASONS:
        raise ValueError(f"The reason '{reason}' is not one of {', '.join(REPORT_REASONS)}.")
    note = note.strip()
    if len(note) > MAX_NOTE_LENGTH:
        raise ValueError(f"The note is too long: at most {MAX_NOTE_LENGTH} characters.")
    with db:
        db.execute(
            "INSERT INTO reports (nickname, course_id, problem_id, reason, note, reported_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (nickname, course.id, problem_id, reason, note, _to_text(reported_at)),
        )


def reported_problems(db: sqlite3.Connection, course: Course) -> set[str]:
    """The ids of this course's problems held back by a report that is not cleared."""
    rows = db.execute(
        "SELECT DISTINCT problem_id FROM reports WHERE course_id = ? AND cleared_at IS NULL",
        (course.id,),
    ).fetchall()
    return {problem_id for (problem_id,) in rows}


def load_reports(
    db: sqlite3.Connection, course_id: str | None = None, include_cleared: bool = False
) -> list[Report]:
    """The reports, oldest first: those not cleared, or all with `include_cleared`.

    Give `course_id` to list one course only.
    """
    rows = db.execute(
        "SELECT nickname, course_id, problem_id, reason, note, reported_at, cleared_at"
        " FROM reports WHERE (? IS NULL OR course_id = ?) AND (? OR cleared_at IS NULL)"
        " ORDER BY reported_at, seq",
        (course_id, course_id, int(include_cleared)),
    ).fetchall()
    return [
        Report(
            nickname,
            course,
            problem_id,
            reason,
            note,
            _from_text(reported_at),
            None if cleared_at is None else _from_text(cleared_at),
        )
        for nickname, course, problem_id, reason, note, reported_at, cleared_at in rows
    ]


def clear_reports(db: sqlite3.Connection, problem_id: str, cleared_at: datetime) -> int:
    """Put a problem back, in every course, after someone has checked it: its reports
    are marked cleared (and kept). Gives back how many reports were cleared."""
    with db:
        return db.execute(
            "UPDATE reports SET cleared_at = ? WHERE problem_id = ? AND cleared_at IS NULL",
            (_to_text(cleared_at), problem_id),
        ).rowcount


def list_students(db: sqlite3.Connection, course_id: str | None = None) -> list[str]:
    """Every nickname with saved answers or picks, in alphabetical order.

    Give `course_id` to list one course only.
    """
    rows = db.execute(
        "SELECT DISTINCT nickname FROM students WHERE (? IS NULL OR course_id = ?)"
        " ORDER BY nickname",
        (course_id, course_id),
    ).fetchall()
    return [nickname for (nickname,) in rows]


def forget_student(db: sqlite3.Connection, nickname: str) -> int:
    """Delete every row about the student, in every course, and take their name off
    their reports, which stay. Gives back how many rows went or changed.

    It is one transaction, so either every row goes or, if something fails, none do.
    """
    removed = 0
    with db:
        for query in FORGET_QUERIES:
            removed += db.execute(query, (nickname,)).rowcount
    return removed


def _load_answers(
    db: sqlite3.Connection, course: Course, nickname: str
) -> list[tuple[StepAnswer, str]]:
    """The student's saved answers, oldest first, each with the skill saved beside it."""
    return [(answer, skill) for answer, skill, _ in _answer_rows(db, nickname, course.id)]


def _answer_rows(
    db: sqlite3.Connection, nickname: str, course_id: str | None
) -> list[tuple[StepAnswer, str, str]]:
    """The student's saved answers, oldest first, each with the skill saved beside it
    and the course's id. With `course_id` None, the answers in every course."""
    rows = db.execute(
        "SELECT nickname, problem_id, step_position, correct, seconds, hints_used,"
        " answered_at, attempt, skill_id, variant, course_id FROM answers"
        " WHERE nickname = ? AND (? IS NULL OR course_id = ?) ORDER BY answered_at, seq",
        (nickname, course_id, course_id),
    ).fetchall()
    return [
        (
            StepAnswer(
                nickname=row[0],
                problem_id=row[1],
                step_position=row[2],
                correct=bool(row[3]),
                seconds=row[4],
                hints_used=row[5],
                answered_at=_from_text(row[6]),
                attempt=row[7],
                variant=row[9],
            ),
            row[8],
            row[10],
        )
        for row in rows
    ]


def _to_text(moment: datetime) -> str:
    """A time as UTC text in one fixed form. Refuses a time without a time zone."""
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(
            f"The time {moment} has no time zone, so it cannot be saved; "
            "use a time with one, such as datetime.now(UTC)."
        )
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


def _from_text(text: str) -> datetime:
    """A time saved by _to_text, back as a time in UTC."""
    return datetime.fromisoformat(text)
