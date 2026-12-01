"""Checks for the automatic checks on AI-written problems (step T7).

T7c: the house rules, checked by code. Each test copies a real problem from the
physics course and breaks one rule.
"""

import functools

from plain_course import COURSE, REAL_COURSE

from practice_engine.generation_checks import MAX_STEPS, MIN_STEPS, rule_faults
from practice_engine.models import Course, Problem, load_course


@functools.cache
def _real_course() -> Course:
    return load_course(REAL_COURSE)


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


def test_a_sound_problem_has_no_rule_faults() -> None:
    assert rule_faults(real_problem("drag_crate")) == []
    assert rule_faults(real_problem("push_cart")) == []


def test_a_hint_that_works_out_the_answer_is_a_fault() -> None:
    problem = real_problem("push_cart")
    problem.steps[1].hint = "W = Fd = {F} × {d} = {W} J."

    assert any(f.startswith("step 2: the hint shows the answer") for f in rule_faults(problem))


def test_a_hint_in_a_fixed_problem_is_checked_too() -> None:
    problem = fixed_push_cart()
    assert not any(f.startswith("step 2: the hint") for f in rule_faults(problem))

    problem.steps[1].hint = "W = Fd = 10 × 3.0 = 30 J."

    assert "step 2: the hint shows the answer (30); say how to work it out instead." in (
        rule_faults(problem)
    )


def test_a_number_already_given_in_the_question_is_not_a_giveaway() -> None:
    problem = fixed_push_cart()
    problem.prompt = "A 2.0 kg cart is pushed with 30 N for 1.0 m."
    problem.steps[1].hint = "The push is 30 N and points along the motion."

    assert not any(f.startswith("step 2: the hint") for f in rule_faults(problem))


def test_a_hint_that_names_the_right_option_is_a_fault() -> None:
    problem = real_problem("push_cart")
    problem.steps[0].hint = f"Use the {problem.steps[0].answer}."

    assert any(
        f.startswith("step 1: the hint names the right option") for f in rule_faults(problem)
    )


def test_a_step_without_a_why_is_a_fault() -> None:
    problem = real_problem("push_cart")
    problem.steps[0].explanation = None

    assert "step 1: there is no explanation of why the answer is right." in rule_faults(problem)


def test_too_many_steps_is_a_fault() -> None:
    problem = real_problem("push_cart")
    problem.steps = problem.steps * 3

    assert any(f.startswith("problem: it has 15 steps") for f in rule_faults(problem))
    assert MAX_STEPS == 9


def test_too_few_steps_is_a_fault() -> None:
    problem = real_problem("push_cart")
    problem.steps = problem.steps[:1]

    assert any(f.startswith("problem: it has 1 step") for f in rule_faults(problem))
    assert MIN_STEPS == 2


def test_a_choice_with_only_two_options_is_a_fault() -> None:
    problem = real_problem("push_cart")
    step = problem.steps[0]
    wrong = next(option for option in step.options if option != step.answer)
    step.options = [step.answer, wrong]
    step.feedback = {wrong: step.feedback[wrong]}

    assert "step 1: a choice step needs at least 3 options; it has 2." in rule_faults(problem)
