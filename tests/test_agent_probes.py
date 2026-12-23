"""Checks for the free part of an agent test run (step T7k): code alone looks for
unfair marks, clues that give an answer away, and a reviewer that changes its mind."""

import pytest
from ai_fakes import real_course, real_problem

from practice_engine.agent_probes import (
    clue_pickers,
    flip_flops,
    rounded,
    typed_forms,
    typing_trouble,
)
from practice_engine.models import Problem, Step, fill_problem


def number_step(answer: float, tolerance: float | None = None, prompt="How far, in m?") -> Step:
    return Step(
        prompt=prompt, kind="number", answer=answer, tolerance=tolerance, hint="h", skill="s"
    )


def choice_step(answer: str, *wrong: str, hint="h", prompt="Which one?") -> Step:
    return Step(
        prompt=prompt, kind="choice", options=[*wrong, answer], answer=answer, hint=hint, skill="s"
    )


def problem(*steps: Step, prompt: str = "A 2.0 kg cart is pushed.") -> Problem:
    return Problem(id="p", title="P", prompt=prompt, difficulty=1, steps=list(steps))


@pytest.mark.parametrize(
    ("value", "figures", "text"),
    [
        (5.4772, 3, "5.48"),
        (5.4772, 2, "5.5"),
        (1234, 2, "1200"),
        (0.0486, 2, "0.049"),
        (30, 3, "30"),
    ],
)
def test_a_number_is_rounded_the_way_a_student_writes_it(value, figures, text) -> None:
    assert float(rounded(value, figures)) == float(text) and "e" not in rounded(value, figures)


def test_a_right_answer_is_typed_in_the_ways_students_type_it() -> None:
    forms = dict(typed_forms(number_step(-1234.5, tolerance=25), "A 2.0 kg cart"))
    assert forms["3 figures"] == "-1230"
    assert forms["with commas"] == "-1,234.5"
    assert forms["with the long minus sign"] == "\u22121234.5"
    assert "x 10^3" in forms["as a power of ten"]


def test_two_figures_count_as_sensible_only_when_nothing_says_how_to_round() -> None:
    # Given 2.0 kg, science class teaches 2 figures, and 108 has no note on the page.
    assert "2 figures" in dict(typed_forms(number_step(108), "A 2.0 kg cart"))
    told = number_step(108, prompt="How fast? Give 3 significant figures.")
    assert "2 figures" not in dict(typed_forms(told, "A 2.0 kg cart"))
    assert "2 figures" not in dict(typed_forms(number_step(108), "A 2.05 kg cart"))
    # Here the page says to keep 3 figures, so 2 is not what a student was asked for.
    assert "2 figures" not in dict(typed_forms(number_step(5.48), "A 2.0 kg cart"))


def test_a_right_answer_marked_wrong_is_found() -> None:
    found = typing_trouble(problem(number_step(108)))
    wrong = [t for t in found if t.result == "wrong"]
    assert [(t.step, t.form, t.example) for t in wrong] == [(1, "2 figures", "110")]


def test_an_answer_is_tried_with_as_many_figures_as_the_page_asks_for() -> None:
    step = number_step(1234.5, tolerance=1)
    assert ("4 figures", rounded(1234.5, 4)) in typed_forms(step, "")
    assert typing_trouble(problem(step)) == []


def test_fractions_and_powers_of_ten_are_no_trouble_in_the_real_course() -> None:
    forms = {trouble.form for each in real_course().problems for trouble in typing_trouble(each)}
    assert not forms & {"as a fraction", "as a power of ten", "with commas"}


def test_a_formula_is_tried_as_the_page_and_the_math_box_write_it() -> None:
    step = Step(
        prompt="Speed?",
        kind="expression",
        answer="sqrt(2*g*h)",
        symbols=["g", "h"],
        hint="h",
        skill="s",
    )
    forms = dict(typed_forms(step, ""))
    assert forms["with times signs left out"] == "sqrt(2gh)"
    assert "\\sqrt" in forms["from the math box"]
    assert typing_trouble(problem(step)) == []


def test_every_version_of_a_template_is_tried() -> None:
    cart = real_problem("push_cart")
    last = next(step for step in reversed(cart.steps) if step.kind == "number")
    last.tolerance = 0.001  # too strict for some versions: "3 figures" is then not enough
    last.prompt += " Give 3 significant figures."
    found = typing_trouble(cart)
    assert found and {t.of for t in found} == {200}
    assert all(1 <= t.versions <= 200 for t in found)


def test_the_real_course_has_no_formula_it_marks_wrong() -> None:
    for each in real_course().problems:
        filled = fill_problem(each, 1)
        for trouble in typing_trouble(each):
            if filled.steps[trouble.step - 1].kind == "expression":
                assert trouble.result != "wrong", (each.id, trouble)


def test_a_student_with_only_clues_is_scored_against_chance() -> None:
    steps = [
        choice_step("the friction force on the crate", "gravity", "air", hint="Think of friction."),
        choice_step("red", "a much longer wrong option", "blue"),
    ]
    scores = clue_pickers([problem(*steps)])
    assert scores["the longest option"] == {
        "right": 1.0,
        "steps": 2,
        "chance": 0.33,
        "at": [["p", 1]],
    }
    assert scores["shares most words with the hint"]["right"] == pytest.approx(1 + 1 / 3, abs=0.01)


def test_problems_with_no_choice_step_have_no_clues() -> None:
    assert clue_pickers([problem(number_step(3))]) == {}


# A reviewer that faults what it let pass before.


def draft(step_two: str = "Why?", prompt: str = "Same.") -> dict:
    return {"prompt": prompt, "steps": [{"prompt": "What?"}, {"prompt": step_two}]}


def test_a_fault_on_words_that_passed_before_is_a_changed_mind() -> None:
    tries = [
        ["review, clear (3/5): Step 2 is vague."],
        ["review, hints_help (2/5): Step 1's hint gives the answer away."],
    ]
    found = flip_flops([draft(), draft("Why now?")], tries)
    assert len(found) == 1 and "hints_help" in found[0] and "step 1" in found[0]


def test_a_changed_step_or_a_repeated_fault_is_not_a_changed_mind() -> None:
    clear = ["review, clear (3/5): Step 2 is vague."]
    assert flip_flops([draft(), draft("Why now?")], [clear, clear]) == []
    hints = ["review, hints_help (2/5): Step 2 gives it away."]
    assert flip_flops([draft(), draft("Why now?")], [clear, hints]) == []
    # The first draft never reached the reviewer, so nothing can be compared.
    solver = ["variant 1, step 1: a solver who saw only the question answered '3'."]
    assert flip_flops([draft(), draft()], [solver, hints]) == []
