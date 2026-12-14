"""Shared helpers for the tests of AI-written problems (step T7).

Real problems from the physics course stand in for what an AI writes, and these
helpers play a solver that gets everything right. No test reaches the real service.
"""

import functools
import json

from plain_course import COURSE, REAL_COURSE

from practice_engine.models import (
    TEMPLATE_VARIANTS,
    Course,
    Lesson,
    Problem,
    fill_problem,
    is_template,
    load_course,
)


@functools.cache
def _real_course() -> Course:
    return load_course(REAL_COURSE)


def real_course() -> Course:
    """A fresh copy of the real physics course, safe to change."""
    return _real_course().model_copy(deep=True)


def real_problem(problem_id: str) -> Problem:
    """A fresh copy of one of the real course's problems, safe to change."""
    problem = next(p for p in _real_course().problems if p.id == problem_id)
    return problem.model_copy(deep=True)


def fixed_push_cart() -> Problem:
    """The frozen push_cart (see plain_course.py): a fixed problem whose step 2
    answer is 30 J, in a question that gives 2.0 kg, 10 N and 3.0 m."""
    problem = next(p for p in load_course(COURSE).problems if p.id == "push_cart")
    assert problem.steps[1].answer == 30
    return problem


def work_lesson() -> Lesson:
    """Lesson 3.2 Work of the real course."""
    return next(
        lesson
        for unit in _real_course().units
        for lesson in unit.lessons
        if lesson.id == "3_2_work"
    )


def view_in(user: str) -> dict:
    """The student view a solver was sent: the JSON after the line "Problem:"."""
    return json.loads(user.split("Problem:\n", 1)[1])


def right_answers(problem: Problem, user: str) -> list[dict]:
    """What a solver who gets everything right replies: finds which variant the
    solver was shown, from its question text, and gives that variant's answers."""
    view = view_in(user)
    variants = range(1, TEMPLATE_VARIANTS + 1) if is_template(problem) else [None]
    filled = next(
        f for f in (fill_problem(problem, v) for v in variants) if f.prompt == view["prompt"]
    )
    return [{"work": "", "answer": step.answer} for step in filled.steps]


def assert_strict(schema: dict) -> None:
    """The AI service's strict mode needs every object to list all its fields as
    required and to allow no others; otherwise it refuses the request."""
    if schema.get("type") == "object" or "properties" in schema:
        assert schema.get("additionalProperties") is False, schema
        assert sorted(schema["required"]) == sorted(schema["properties"]), schema
        for inner in schema["properties"].values():
            assert_strict(inner)
    if "items" in schema:
        assert_strict(schema["items"])
    for inner in schema.get("anyOf", []):
        assert_strict(inner)
