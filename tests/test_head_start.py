"""Head start (T11f): a student strong at an ability in other courses starts a
little ahead, in a new course, on skills practiced through that ability.

The first tests use a tiny course built in code. The later ones run the web app
on tiny courses in a temporary data folder (ability_courses.py), never the real one.
"""

from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from ability_courses import RIGHT_CHOICE, RIGHT_NUMBER, tiny_course, write_course
from fastapi.testclient import TestClient
from test_api import Clock

from practice_engine.api import create_app, head_start_on
from practice_engine.mastery import (
    HEAD_START_MAX,
    HEAD_START_SHARE,
    MASTERED,
    START_MASTERY,
    head_start,
    head_start_for,
    is_mastered,
    new_mastery_state,
    skill_abilities,
    update_mastery,
    updated_number,
)
from practice_engine.models import Course, Problem, Skill, Step, StepAnswer
from practice_engine.storage import load_mastery, open_storage

NOW = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)

# The number on the page above which a skill shows "Almost there" (page.js, ALMOST).
PAGE_ALMOST = 0.6


def step(skill: str, ability: str | None, kind: str = "number") -> Step:
    """One step on `skill` that names `ability` (None: no ability)."""
    if kind == "choice":
        return Step(
            prompt="Which?",
            kind="choice",
            options=["X", "Y", "Z"],
            answer="X",
            feedback={"Y": "No.", "Z": "No."},
            hint="A hint.",
            skill=skill,
            ability=ability,
        )
    if kind == "order":
        return Step(
            prompt="Put in order.",
            kind="order",
            answer=["first", "second", "third"],
            hint="A hint.",
            skill=skill,
            ability=ability,
        )
    return Step(
        prompt="A step.", kind="number", answer=1, hint="A hint.", skill=skill, ability=ability
    )


def course() -> Course:
    """Skill "s1": 3 steps of work_it_out and 1 of read_a_graph. Skill "s2": steps
    that name no ability. Skill "s3": only work_it_out."""
    steps = {
        "p1": [step("s1", "work_it_out"), step("s1", "work_it_out"), step("s2", None)],
        "p2": [step("s1", "work_it_out"), step("s1", "read_a_graph"), step("s3", "work_it_out")],
        "p3": [step("s3", "work_it_out", "choice"), step("s3", "work_it_out", "order")],
    }
    return Course(
        id="here",
        title="Here",
        skills=[Skill(id=s, name=f"Skill {s}") for s in ("s1", "s2", "s3")],
        problems=[
            Problem(id=pid, title=f"Problem {pid}", prompt="A problem.", difficulty=1, steps=s)
            for pid, s in steps.items()
        ],
    )


def answer(problem_id: str, position: int, correct: bool, when: datetime, **more) -> StepAnswer:
    return StepAnswer(
        nickname="sam",
        problem_id=problem_id,
        step_position=position,
        correct=correct,
        seconds=20,
        hints_used=0,
        answered_at=when,
        **more,
    )


def elsewhere(ability: str, rights: int, start: datetime, course_id: str = "other"):
    """`rights` right first tries on a number step naming `ability`, in another course,
    one minute apart from `start`: items as load_every_answer gives them."""
    practiced = step("x", ability)
    return [
        (answer("q", 1, True, start + timedelta(minutes=n)), practiced, course_id)
        for n in range(rights)
    ]


# ---------- the numbers ----------


def test_without_starts_a_new_state_is_as_before() -> None:
    state = new_mastery_state(course(), "sam")

    assert state.mastery == {"s1": START_MASTERY, "s2": START_MASTERY, "s3": START_MASTERY}
    assert state.starts == {}
    assert state == new_mastery_state(course(), "sam", None)


def test_given_starts_a_new_state_begins_there_and_keeps_them() -> None:
    state = new_mastery_state(course(), "sam", {"s3": 0.15})

    assert state.mastery == {"s1": START_MASTERY, "s2": START_MASTERY, "s3": 0.15}
    assert state.starts == {"s3": 0.15}


def test_the_numbers_are_small() -> None:
    assert 0 < HEAD_START_SHARE <= 0.2
    assert START_MASTERY < HEAD_START_MAX <= 0.2


def test_a_skill_s_abilities_are_counted_by_steps() -> None:
    abilities = skill_abilities(course())

    assert abilities["s1"] == {"work_it_out": 3, "read_a_graph": 1}
    assert abilities["s2"] == {}
    assert abilities["s3"] == {"work_it_out": 3}


def test_a_strong_ability_raises_the_start_but_never_past_the_cap() -> None:
    starts = head_start(course(), {"work_it_out": 0.9})

    # 0.1 + 0.15 x 0.8 = 0.22 is over the cap. s1 is weighted: (3 x 0.9 + 0.1) / 4.
    assert starts["s3"] == HEAD_START_MAX
    mean = (3 * 0.9 + START_MASTERY) / 4
    assert starts["s1"] == pytest.approx(START_MASTERY + HEAD_START_SHARE * (mean - START_MASTERY))
    assert "s2" not in starts  # its steps name no ability


def test_a_middling_ability_raises_the_start_by_its_share() -> None:
    starts = head_start(course(), {"work_it_out": 0.5})

    assert starts["s3"] == pytest.approx(0.16)


def test_a_weak_or_unpracticed_ability_never_lowers_or_raises_a_start() -> None:
    assert head_start(course(), {"work_it_out": 0.02}) == {}
    assert head_start(course(), {}) == {}
    assert head_start(course(), {"compare": 0.99}) == {}  # not used in this course


# ---------- only from other courses, and only before the skill was tried here ----------


def test_answers_in_other_courses_give_a_head_start() -> None:
    starts = head_start_for(course(), "sam", elsewhere("work_it_out", 3, NOW), [])

    # 3 right first tries bring work_it_out to about 0.92: s3 (all work_it_out)
    # reaches the cap; s1 (one step in four on an unpracticed ability) stays under it.
    assert starts["s3"] == HEAD_START_MAX
    assert START_MASTERY < starts["s1"] < HEAD_START_MAX
    assert "s2" not in starts


def test_answers_in_this_course_never_give_a_head_start() -> None:
    here = elsewhere("work_it_out", 6, NOW, course_id="here")

    assert head_start_for(course(), "sam", here, []) == {}


def test_answers_by_someone_else_never_give_a_head_start() -> None:
    theirs = [
        (item[0].model_copy(update={"nickname": "kim"}), item[1], item[2])
        for item in elsewhere("work_it_out", 6, NOW)
    ]

    assert head_start_for(course(), "sam", theirs, []) == {}


def test_a_student_with_no_other_courses_gets_no_head_start() -> None:
    assert head_start_for(course(), "sam", [], [answer("p1", 1, True, NOW)]) == {}


def test_a_tried_skill_keeps_the_start_it_had_when_first_tried() -> None:
    before = elsewhere("work_it_out", 2, NOW - timedelta(days=1))
    after = elsewhere("work_it_out", 6, NOW + timedelta(hours=1))
    tried_s1 = [answer("p1", 1, True, NOW)]  # s1 first tried here at NOW

    only_before = head_start_for(course(), "sam", before, tried_s1)
    both = head_start_for(course(), "sam", before + after, tried_s1)

    # Practice elsewhere after s1 was tried here does not move s1's start ...
    assert both["s1"] == only_before["s1"]
    # ... but an untried skill uses every answer.
    assert both["s3"] > only_before["s3"]


def test_only_a_first_try_marks_a_skill_as_tried() -> None:
    later_try = [answer("p1", 1, False, NOW, attempt=2)]
    every = elsewhere("work_it_out", 6, NOW + timedelta(hours=1))

    assert head_start_for(course(), "sam", every, later_try)["s1"] == pytest.approx(
        head_start_for(course(), "sam", every, [])["s1"]
    )


# ---------- AI-written problems never move a start ----------


def with_written(here: Course, ability: str) -> Course:
    """`here` plus one AI-written problem with 4 steps on s3 that name `ability`."""
    written = Problem(
        id="written",
        title="Written",
        prompt="A problem.",
        difficulty=1,
        steps=[step("s3", ability) for _ in range(4)],
        generated=True,
    )
    return here.model_copy(update={"problems": [*here.problems, written]})


def test_ai_written_problems_never_change_a_skill_s_abilities() -> None:
    # Live writing adds problems while students practice. If they counted, a new
    # problem could lower a skill's start after the student had tried it, and the
    # replay would then take away a "Mastered" with no new answer (review, 2026-12-21).
    plain, grown = course(), with_written(course(), "read_a_graph")

    assert skill_abilities(grown) == skill_abilities(plain)
    assert head_start(grown, {"work_it_out": 0.9}) == head_start(plain, {"work_it_out": 0.9})


def test_a_tried_skill_keeps_its_mastery_when_a_problem_is_written() -> None:
    plain, grown = course(), with_written(course(), "read_a_graph")
    every = elsewhere("work_it_out", 6, NOW - timedelta(days=1))
    history = [
        answer("p2", 3, True, NOW),
        answer("p3", 1, True, NOW + timedelta(minutes=1)),
        answer("p3", 2, True, NOW + timedelta(minutes=2)),
    ]

    def replayed(here: Course):
        state = new_mastery_state(here, "sam", head_start_for(here, "sam", every, history))
        for given in history:
            state = update_mastery(state, given, here)
        return state

    before, after = replayed(plain), replayed(grown)
    assert after.mastery["s3"] == before.mastery["s3"]
    assert is_mastered(after, history, "s3", grown) == is_mastered(before, history, "s3", plain)


def test_a_course_of_only_ai_written_problems_gives_no_head_start() -> None:
    here = course()
    written = [p.model_copy(update={"generated": True}) for p in here.problems]
    only_written = here.model_copy(update={"problems": written})

    assert head_start(only_written, {"work_it_out": 0.9}) == {}


# ---------- after the start, ordinary BKT ----------


def test_from_a_start_the_method_is_ordinary_bkt_and_the_start_is_kept() -> None:
    here = course()
    state = new_mastery_state(here, "sam", {"s1": 0.2})
    first = answer("p1", 1, True, NOW)
    second = answer("p1", 2, False, NOW + timedelta(minutes=1))

    once = update_mastery(state, first, here)
    twice = update_mastery(once, second, here)

    assert once.mastery["s1"] == updated_number(0.2, here.problems[0].steps[0], first)
    assert twice.mastery["s1"] == updated_number(
        once.mastery["s1"], here.problems[0].steps[1], second
    )
    assert once.starts == twice.starts == {"s1": 0.2}
    assert state.mastery["s1"] == 0.2  # the state passed in is not changed


@pytest.mark.parametrize("kind", ["number", "choice", "order"])
def test_one_right_step_from_the_cap_never_shows_almost_there(kind: str) -> None:
    # page.js shows "Almost there" from 0.6 (ALMOST). A head start must never let one
    # step in a new course jump there.
    after = updated_number(
        HEAD_START_MAX, step("s1", "work_it_out", kind), answer("p", 1, True, NOW)
    )

    assert after < PAGE_ALMOST


def test_mastered_still_needs_three_right_first_tries_here() -> None:
    here = course()
    state = new_mastery_state(here, "sam", {"s1": HEAD_START_MAX})
    history = [answer("p1", n, True, NOW + timedelta(minutes=n)) for n in (1, 2)]
    for given in history:
        state = update_mastery(state, given, here)
    assert not is_mastered(state, history, "s1", here)

    third = answer("p2", 1, True, NOW + timedelta(minutes=5))
    state = update_mastery(state, third, here)

    assert state.mastery["s1"] >= MASTERED  # one right first try sooner than without
    assert is_mastered(state, [*history, third], "s1", here)


# ---------- the server: off unless turned on ----------

BIOLOGY = tiny_course("test-biology", "Test biology", "work_it_out")
HISTORY = tiny_course("test-history", "Test history", "work_it_out", skill="s_two")


@pytest.fixture
def data(tmp_path: Path) -> Path:
    folder = tmp_path / "data"
    write_course(folder, "biology", BIOLOGY)
    write_course(folder, "history", HISTORY)
    return folder


def app_for(data: Path, folder: str, clock: Clock, **options) -> TestClient:
    db = data.parent / "practice.db"
    app = create_app(data / folder / "course.json", db, clock=clock, data_folder=data, **options)
    return TestClient(app)


def answer_step(client: TestClient, position: int, given: str, nickname: str = "sam") -> None:
    started = client.get("/api/problems/first").json()["started_at"]
    reply = client.post(
        "/api/answer",
        json={
            "nickname": nickname,
            "problem_id": "first",
            "step_position": position,
            "given": given,
            "seconds": 20,
            "hints_used": 0,
            "attempt": 1,
            "started_at": started,
        },
    )
    assert reply.status_code == 200, reply.text


def strong_in_biology(data: Path, clock: Clock, times: int = 5) -> None:
    """Sam answers biology's ability step right `times` times (work_it_out)."""
    biology = app_for(data, "biology", clock)
    for _ in range(times):
        answer_step(biology, 1, RIGHT_CHOICE)
        answer_step(biology, 2, RIGHT_NUMBER)


def skill_row(client: TestClient, nickname: str = "sam") -> dict:
    reply = client.post("/api/start", json={"nickname": nickname})
    assert reply.status_code == 200, reply.text
    return reply.json()["mastery"][0]


def test_head_start_is_off_unless_asked_for(data: Path) -> None:
    clock = Clock()
    strong_in_biology(data, clock)
    history = app_for(data, "history", clock)

    answer_step(history, 1, RIGHT_CHOICE)
    shown = skill_row(history)
    picked = history.post("/api/lesson/next", json={"nickname": "sam"})

    with closing(open_storage(data.parent / "practice.db")) as db:
        plain = load_mastery(db, HISTORY, "sam")
    assert shown["mastery"] == round(plain.mastery["s_two"], 4)
    assert plain.starts == {}
    assert picked.status_code == 200


def test_with_head_start_an_untried_skill_still_shows_the_usual_start(data: Path) -> None:
    clock = Clock()
    strong_in_biology(data, clock)
    history = app_for(data, "history", clock, head_start=True)

    shown = skill_row(history)

    assert shown["mastery"] == START_MASTERY
    assert shown["tried"] is False
    assert shown["mastered"] is False


def test_with_head_start_the_first_answer_moves_on_from_the_raised_start(data: Path) -> None:
    clock = Clock()
    strong_in_biology(data, clock)
    with_start = app_for(data, "history", clock, head_start=True)
    answer_step(with_start, 1, RIGHT_CHOICE)
    answer_step(with_start, 1, RIGHT_CHOICE, nickname="newcomer")  # no other courses

    shown = skill_row(with_start)["mastery"]
    plain = skill_row(with_start, "newcomer")["mastery"]

    the_step = HISTORY.problems[0].steps[0]
    expected = updated_number(HEAD_START_MAX, the_step, answer("first", 1, True, NOW))
    assert shown == round(expected, 4)
    assert shown > plain
    assert shown < PAGE_ALMOST


def test_with_head_start_the_lesson_pick_still_works(data: Path) -> None:
    clock = Clock()
    strong_in_biology(data, clock)
    history = app_for(data, "history", clock, head_start=True)

    reply = history.post("/api/lesson/next", json={"nickname": "sam", "lesson_id": "1_1_start"})

    assert reply.status_code == 200
    assert reply.json()["pick"]["problem_id"] == "first"


def test_the_head_start_setting_is_on_only_when_it_says_on(capsys) -> None:
    assert head_start_on({"HEAD_START": "on"}) is True
    assert head_start_on({}) is False
    assert head_start_on({"HEAD_START": "off"}) is False
    assert capsys.readouterr().out == ""

    assert head_start_on({"HEAD_START": "yes"}) is False
    printed = capsys.readouterr().out
    assert "HEAD_START" in printed and printed.count("\n") == 1


def test_with_head_start_the_engine_picks_from_the_raised_starts(data: Path, monkeypatch) -> None:
    # The next-problem rules must get the raised starts too, not only the page.
    import practice_engine.api as api

    seen: list[dict] = []
    real_one, real_batch = api.next_problem, api.next_problems

    def one(course, state, *rest, **more):
        seen.append(dict(state.starts))
        return real_one(course, state, *rest, **more)

    def batch(course, state, *rest, **more):
        seen.append(dict(state.starts))
        return real_batch(course, state, *rest, **more)

    monkeypatch.setattr(api, "next_problem", one)
    monkeypatch.setattr(api, "next_problems", batch)
    clock = Clock()
    strong_in_biology(data, clock)

    for setting in (False, True):
        seen.clear()
        history = app_for(data, "history", clock, head_start=setting)
        lesson = history.post("/api/lesson/next", json={"nickname": "sam"})
        batch_reply = history.post("/api/next", json={"nickname": "sam"})
        assert lesson.status_code == batch_reply.status_code == 200
        assert len(seen) == 2
        if setting:
            assert all(starts == {"s_two": HEAD_START_MAX} for starts in seen)
        else:
            assert all(starts == {} for starts in seen)
