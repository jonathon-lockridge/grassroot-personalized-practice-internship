"""Checks for the trial idea notice_fast_learner (step T13): who counts as a fast
learner (mastery.learns_fast), and what it changes (selection.ready_number)."""

from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from test_simulate import COURSE

from practice_engine import api
from practice_engine.engine_ideas import LIVE_IDEAS, EngineIdeas
from practice_engine.mastery import (
    EARLY_TRIES,
    EARLY_TRIES_NEEDED,
    START_MASTERY,
    is_mastered,
    learns_fast,
    new_mastery_state,
    step_table,
    update_mastery,
)
from practice_engine.models import Course, Problem, Skill, Step, StepAnswer
from practice_engine.selection import (
    READY_MASTERY,
    READY_MASTERY_FAST,
    next_problems,
    ready_number,
)

START = datetime(2027, 1, 4, 16, 0)
OFF, ON = EngineIdeas(), EngineIdeas(notice_fast_learner=True)
# Each skill has one early try fewer than its last one, as its very first try is left out.
EARLY_EACH = EARLY_TRIES[1] - EARLY_TRIES[0] + 1
SKILLS_NEEDED = EARLY_TRIES_NEEDED // EARLY_EACH


def step(skill: str, kind: str = "number") -> Step:
    """A step to type a number in, or to choose 1 of 3 options (easier to guess)."""
    if kind == "number":
        return Step(prompt="A step.", kind="number", answer=1, hint="A hint.", skill=skill)
    return Step(
        prompt="A step.",
        kind="choice",
        options=["x", "y", "z"],
        answer="x",
        hint="A hint.",
        skill=skill,
    )


def course(kind: str = "number") -> Course:
    """Skills s0, s1, ... with one one-step problem each, then "base" and "next", which
    builds on it."""
    skills = [Skill(id=f"s{n}", name=f"Skill {n}") for n in range(SKILLS_NEEDED)]
    skills += [
        Skill(id="base", name="The base"),
        Skill(id="next", name="The next", prerequisites=["base"]),
    ]
    problems = [
        Problem(
            id=f"p_{skill.id}",
            title=f"Problem {skill.id}",
            prompt="A problem.",
            difficulty=1,
            steps=[step(skill.id, kind)],
        )
        for skill in skills
    ]
    return Course(id="fast", title="Fast", skills=skills, problems=problems)


def tries(skill: str, marks: str, start: datetime) -> list[StepAnswer]:
    """First tries on one skill, a minute apart: "1" right, "0" wrong, "h" right after a hint."""
    return [
        StepAnswer(
            nickname="sim",
            problem_id=f"p_{skill}",
            step_position=1,
            correct=mark != "0",
            seconds=60,
            hints_used=int(mark == "h"),
            answered_at=start + timedelta(minutes=minute),
        )
        for minute, mark in enumerate(marks)
    ]


def history(marks: str, skills: int = SKILLS_NEEDED) -> list[StepAnswer]:
    """The same marks on each of the first `skills` skills, one skill an hour."""
    return [
        answer
        for n in range(skills)
        for answer in tries(f"s{n}", marks, START + timedelta(hours=n))
    ]


def fast(marks: str, kind: str = "number", skills: int = SKILLS_NEEDED) -> bool:
    return learns_fast(history(marks, skills), step_table(course(kind)))


def test_a_student_right_from_the_second_try_on_is_a_fast_learner():
    # The first try on each skill is left out: missing it is no sign of slow learning.
    assert fast("011111")
    assert fast("111111")


def test_a_student_who_needs_a_few_tries_is_not():
    assert not fast("000111")
    # The line for typed numbers: 4 right of 5 early tries is enough, 3 of 5 is not.
    assert fast("001111")
    assert not fast("001011")


def test_nothing_is_decided_before_enough_early_tries():
    assert not fast("111111", skills=SKILLS_NEEDED - 1)
    # Later tries on the same few skills say nothing about how fast new ones are learned.
    assert not fast("1" * 20, skills=SKILLS_NEEDED - 1)


def test_it_is_decided_once_so_later_answers_never_change_it():
    steps = step_table(course())
    more = tries("base", "000000", START + timedelta(days=1))
    assert learns_fast(history("011111") + more, steps)
    more = tries("base", "111111", START + timedelta(days=1))
    assert not learns_fast(history("000011") + more, steps)


def test_steps_that_are_easy_to_guess_need_more_right_answers():
    # The same answers, 20 of the 30 early tries right: enough for typed numbers, but not
    # when each step is a choice of 3, where luck gives more of them.
    marks = ["001111"] * 2 + ["001011"] * 4
    answered = [
        answer
        for n, on_skill in enumerate(marks)
        for answer in tries(f"s{n}", on_skill, START + timedelta(hours=n))
    ]
    assert learns_fast(answered, step_table(course("number")))
    assert not learns_fast(answered, step_table(course("choice")))


def test_a_right_answer_after_a_hint_is_not_a_sign_of_a_fast_learner():
    assert not fast("01h1h1")


def test_a_fast_learner_starts_the_next_skill_sooner_only_when_the_idea_is_on():
    a_course = course()
    # Two right answers after a miss on "base": above the lower bar, not the usual one.
    answered = history("011111") + tries("base", "011", START + timedelta(days=1))
    state = new_mastery_state(a_course, "sim")
    for answer in answered:
        state = update_mastery(state, answer, a_course)
    assert READY_MASTERY_FAST <= state.mastery["base"] < READY_MASTERY
    now = START + timedelta(days=1, hours=1)

    def started(ideas: EngineIdeas) -> set[str]:
        picks = next_problems(a_course, state, answered, now, 3, ideas=ideas)
        return {pick.target_skill for pick in picks if pick.rule == "new_skill"}

    assert "next" not in started(OFF)
    assert "next" in started(ON)
    # Ready to build on is not "mastered", which asks as much as ever.
    assert not is_mastered(state, answered, "base", a_course)


@pytest.mark.parametrize(
    ("marks", "ideas", "expected"),
    [
        ("011111", OFF, READY_MASTERY),
        ("011111", ON, READY_MASTERY_FAST),
        ("000111", ON, READY_MASTERY),
        ("", ON, READY_MASTERY),
    ],
)
def test_the_ready_number(marks, ideas, expected):
    assert ready_number(history(marks), step_table(course()), ideas) == expected


def test_students_do_not_get_it_yet():
    assert not LIVE_IDEAS.notice_fast_learner


def test_an_answer_to_a_step_no_longer_in_the_course_is_left_out():
    gone = tries("gone", "111111", START - timedelta(days=1))
    steps = step_table(course())
    assert learns_fast(gone + history("011111"), steps)
    assert not learns_fast(gone + history("011111", SKILLS_NEEDED - 1), steps)


def test_the_page_asks_for_the_same_ready_number_as_the_picks(tmp_path, monkeypatch):
    def ready_skills() -> set[str]:
        client = TestClient(
            api.create_app(COURSE, tmp_path / "practice.db", data_folder=tmp_path / "none")
        )
        start = client.post("/api/start", json={"nickname": "sam"}).json()
        return {skill["id"] for skill in start["mastery"] if skill["ready"]}

    usual = ready_skills()
    monkeypatch.setattr(api, "ready_number", lambda *given: START_MASTERY)
    assert usual < ready_skills()
