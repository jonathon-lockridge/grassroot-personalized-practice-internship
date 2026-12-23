"""Checks for saying whether a student's answer to a step is right (step T1c)."""

import pytest

# The course file, found from this test file's own location (see test_models.py).
# The physics course with push_cart's numbers frozen (see plain_course.py).
from plain_course import COURSE

from practice_engine.checking import (
    ASKS_A_YEAR,
    can_read,
    check_answer,
    figures_to_keep,
    rounded,
    rounding_note,
)
from practice_engine.models import (
    TEMPLATE_VARIANTS,
    Step,
    fill_problem,
    is_template,
    load_course,
)


def real_step(problem_id: str, position: int) -> Step:
    """One step from the physics course. `position` counts from 1, like a person."""
    course = load_course(COURSE)
    problem = next(problem for problem in course.problems if problem.id == problem_id)
    return problem.steps[position - 1]


def made_up_step(kind: str, answer: object, **fields: object) -> Step:
    """A small step written here, for cases the course file does not have."""
    return Step(prompt="A question", kind=kind, answer=answer, hint="A hint", skill="s", **fields)


# A right and a wrong answer for each of the first three kinds (the Done-when in TODO.md),
# using real steps from the physics course. Formula steps are tested in test_formulas.py.


def test_choice_right_and_wrong() -> None:
    step = real_step("push_cart", 1)  # answer: "Work-energy theorem (net work ...)"

    assert check_answer(step, "Work-energy theorem (net work equals change in kinetic energy)")
    assert not check_answer(
        step, "Conservation of momentum (total momentum stays constant with no outside force)"
    )


def test_number_right_and_wrong() -> None:
    step = real_step("energy_curve", 3)  # answer: -18, no tolerance

    assert check_answer(step, -18)
    assert not check_answer(step, 18)  # the sign matters


def test_order_right_and_wrong() -> None:
    step = real_step("spring_launch", 2)
    right = list(step.answer)

    assert check_answer(step, right)
    assert not check_answer(step, list(reversed(right)))
    assert not check_answer(step, [right[1], right[0], *right[2:]])  # two items swapped


# Choice steps.


def test_choice_ignores_capitals_and_end_spaces() -> None:
    step = real_step("push_cart", 1)

    assert check_answer(step, "  work-ENERGY theorem (net work equals change in kinetic energy) ")


def test_choice_wrong_sort_of_answer_is_wrong() -> None:
    step = real_step("push_cart", 1)

    assert not check_answer(step, None)
    assert not check_answer(
        step, ["Work-energy theorem (net work equals change in kinetic energy)"]
    )
    assert not check_answer(step, 0)  # a position number, not the option's text
    assert not check_answer(step, True)


# Number steps.


def test_number_typed_as_text_with_spaces() -> None:
    step = real_step("push_cart", 3)  # answer: 5.48, tolerance 0.05

    assert check_answer(step, " 5.48 ")


def test_negative_number_typed_as_text() -> None:
    step = real_step("energy_curve", 3)  # answer: -18

    assert check_answer(step, "-18")
    assert not check_answer(step, "18")


@pytest.mark.parametrize("given", [5.43, 5.53, "5.43", "5.53"])
def test_tolerance_edge_counts_as_right(given: object) -> None:
    # 5.43 is exactly 0.05 below 5.48, but a computer works it out as slightly more.
    step = real_step("push_cart", 3)

    assert check_answer(step, given)


@pytest.mark.parametrize("given", [5.42, 5.54])
def test_just_outside_tolerance_is_wrong(given: float) -> None:
    step = real_step("push_cart", 3)

    assert not check_answer(step, given)


def test_whole_number_and_decimal_are_the_same() -> None:
    step = made_up_step("number", 5)

    assert check_answer(step, 5)
    assert check_answer(step, 5.0)
    assert check_answer(step, "5.0")
    assert not check_answer(step, 5.01)  # no tolerance, so it must match


@pytest.mark.parametrize("given", ["five", "", "   ", "5 m", "nan", "inf", "5,48"])
def test_text_that_is_not_a_number_is_wrong(given: str) -> None:
    step = real_step("push_cart", 3)

    assert not check_answer(step, given)


@pytest.mark.parametrize("given", [True, False, None, [5.48], {"answer": 5.48}, 10**400])
def test_number_wrong_sort_of_answer_is_wrong(given: object) -> None:
    step = made_up_step("number", 1)  # True would pass as 1 if it were not refused

    assert not check_answer(step, given)


def test_typographic_minus_is_a_minus() -> None:
    step = real_step("energy_curve", 3)  # answer: -18

    assert check_answer(step, "\u221218")  # "−18", as phones and pasted text write it
    assert check_answer(step, " \u221218 ")
    assert not check_answer(step, "18")


@pytest.mark.parametrize(
    ("given", "number"),
    [
        ("1,400", 1400),
        ("12,000.5", 12000.5),
        ("-1,400", -1400),
        ("\u22121,400", -1400),  # the typographic minus and a comma together
        ("1,234,567", 1234567),
        (" 1,400 ", 1400),
    ],
)
def test_commas_between_groups_of_three(given: str, number: float) -> None:
    step = made_up_step("number", number)

    assert can_read(step, given)
    assert check_answer(step, given)


@pytest.mark.parametrize(
    "given",
    ["5,48", "1,40", "1,4000", ",400", "1,400,", "1,,400", "1.400,5", "01,400", "0,400", "000,000"],
)
def test_other_commas_cannot_be_read(given: str) -> None:
    step = made_up_step("number", 1400)

    assert not can_read(step, given)
    assert not check_answer(step, given)


# Plain fractions and powers of ten (agent test run, 2026-12-22).


@pytest.mark.parametrize(
    ("given", "number"),
    [
        ("15/2", 7.5),
        (" 15 / 2 ", 7.5),
        ("-49/4", -12.25),
        ("\u221249/4", -12.25),
        ("15\u20442", 7.5),  # the slash some phones put in a fraction
        ("1,400/8", 175),
        ("0/5", 0),
        ("2.74 x 10^3", 2740),
        ("2.74X10^3", 2740),
        ("2.74 \u00d7 10^3", 2740),
        ("2.74*10**3", 2740),
        ("2.74 \u00b7 10\u00b3", 2740),  # a raised 3
        ("-1.5 x 10^-2", -0.015),
        ("\u22121.5 x 10^\u22122", -0.015),
        ("1.5 x 10^(-2)", 0.015),
        ("1.5 \u00d7 10\u207b\u00b2", 0.015),  # a raised -2
        ("10^3", 1000),
        ("1e3", 1000),
        ("-.5", -0.5),
    ],
)
def test_fractions_and_powers_of_ten_are_read(given: str, number: float) -> None:
    step = made_up_step("number", number)

    assert can_read(step, given)
    assert check_answer(step, given)
    assert not check_answer(made_up_step("number", number + 1), given)


@pytest.mark.parametrize(
    "given",
    [
        "1/0",
        "0/0",
        "1/2/3",
        "7/4/1776",
        "/2",
        "15/",
        "/",
        "7 1/2",  # never 71/2
        "71/ 2 3",
        "1_0",
        "1_0/2",
        "1.5/2",
        "15/-2",
        "14,00/2",
        "15/2 m",
        "x 10^3",
        "2.74 x 10",
        "2.74 x 103",  # the raised 3 was lost, so nobody knows what was meant
        "2.74 x 10^",
        "2.74 x 10^1.5",
        "2.74 x 10^3 x 10^2",
        "2.74 x 9^3",
        "1 x 10^999",
        "1 x 10^99999999999",
        "9" * 400 + "/" + "9" * 400,
        "3 + 4",
        "2 * 3",
        "2^3",
        "\u0663/\u0662",
    ],
)
def test_odd_fractions_and_powers_are_asked_again(given: str) -> None:
    step = made_up_step("number", 7.5)

    assert not can_read(step, given)
    assert not check_answer(step, given)


def test_two_years_with_a_slash_are_not_a_fraction_when_a_year_is_asked() -> None:
    step = Step(prompt="In what year did it end?", kind="number", answer=1763, hint="h", skill="s")

    assert not can_read(step, "1763/64")
    assert can_read(step, "1763") and check_answer(step, "1763")


@pytest.mark.parametrize(
    "question",
    [
        "Give the year the treaty was signed.",
        "What was the year of the treaty?",
        "In what calendar year did it end?",
        "When was the treaty signed?",  # no "year" at all: the answer shows it is one
    ],
)
@pytest.mark.parametrize("given", ["1763/64", "1763/1764", "1763 / 64"])
def test_two_years_cost_no_try_however_the_year_is_asked_for(question: str, given: str) -> None:
    step = Step(prompt=question, kind="number", answer=1763, hint="h", skill="s")

    assert not can_read(step, given)


def test_a_fraction_is_still_read_where_the_answer_is_no_year() -> None:
    assert check_answer(made_up_step("number", 87.5), "1750/20")
    assert check_answer(made_up_step("number", 1200), "2400/2")  # a value, not two years
    assert can_read(made_up_step("number", 1500), "15/2")  # wrong, but it can be read


@pytest.mark.parametrize(
    ("question", "asks"),
    [
        ("In what year did it end?", True),
        ("Which year came first?", True),
        ("Give the year the treaty was signed.", True),
        ("What was the year of the treaty?", True),
        ("In what calendar year did it end?", True),
        ("How many people lived there in the year 1790?", False),
        ("What was the year's total rainfall, in mm?", False),
        ("How far does it move in the year after launch?", False),
        ("Work out what a year of rent costs.", False),
    ],
)
def test_a_question_that_asks_for_a_year_is_told_from_one_that_names_one(
    question: str, asks: bool
) -> None:
    # generate.py uses the same pattern to make a year match exactly.
    assert bool(ASKS_A_YEAR.search(question)) is asks


# How precisely to answer, said only where it matters (agent test run, 2026-12-22).


def test_a_worked_out_answer_says_how_to_round_it() -> None:
    note = rounding_note(made_up_step("number", 5.4772, tolerance=0.11), "A 2.0 kg cart.")

    assert note == ("If you round, keep at least 3 significant figures, like 12.3 or 0.0123.")


@pytest.mark.parametrize("answer", [1765, 12, -18, 0])
def test_a_year_or_a_whole_count_that_must_match_says_nothing(answer: int) -> None:
    assert rounding_note(made_up_step("number", answer), "") is None


def test_a_year_is_never_rounded_whatever_the_step_allows() -> None:
    step = Step(prompt="In what year was it signed?", kind="number", answer=1763, tolerance=35.0,
                hint="h", skill="s")  # fmt: skip
    assert rounding_note(step, "") is None


def test_the_other_kinds_of_step_say_nothing() -> None:
    assert rounding_note(real_step("push_cart", 1), "") is None
    assert rounding_note(real_step("spring_launch", 2), "") is None


def test_the_note_never_shows_whether_this_answer_comes_out_even() -> None:
    even = made_up_step("number", 30, tolerance=0.6)
    odd = made_up_step("number", 31.4159, tolerance=0.62)

    assert rounding_note(even, "") == rounding_note(odd, "")


def test_a_step_with_a_small_allowance_asks_for_more_figures() -> None:
    assert figures_to_keep(made_up_step("number", 1234.5, tolerance=1), "") == 4
    assert figures_to_keep(made_up_step("number", 548.75), "") == 5
    assert "12.34 or 0.01234" in rounding_note(made_up_step("number", 1234.5, tolerance=1), "")


@pytest.mark.parametrize(
    "words",
    [
        "Give 2 significant figures.",
        "Round to the nearest whole number.",
        "Give your answer to two decimal places.",
        "Answer to 1 decimal.",
        "Give the exact value.",
        # Wordings the first version missed, so the page gave two opposite instructions.
        "Answer to the nearest degree.",
        "Find the distance to the nearest meter.",
        "Find the distance, to the nearest cm.",
        "Give the cost to the nearest cent.",
        "Give the length to the nearest acre-foot.",
        "Round the final answer to 2 figures.",
        "Round the speed to two figures.",
        "Round answers to one place.",
        "Give 2 s.f.",
        "Give 3 figures.",
        "Give a whole number.",
        "Answer as an integer.",
        "Give the exact fraction.",
        "Give your answer as a fraction.",
    ],
)
def test_a_question_that_says_how_to_round_is_left_alone(words: str) -> None:
    step = Step(prompt=f"How far? {words}", kind="number", answer=5.4772, tolerance=0.1,
                hint="h", skill="s")  # fmt: skip

    assert rounding_note(step, "") is None
    assert rounding_note(made_up_step("number", 5.4772, tolerance=0.1), words) is None


@pytest.mark.parametrize(
    "words",
    [
        "A round track.",
        "The nearest star.",
        "A significant drop.",
        "The distance to the nearest star.",
        "How far is it to the nearest town?",
        "It goes round the bend to the right.",
        "What fraction of the energy is lost?",
        "Give the loss as a fraction of the starting energy.",
        "The two figures show the cart.",
    ],
)
def test_an_ordinary_word_does_not_hide_the_note(words: str) -> None:
    assert rounding_note(made_up_step("number", 5.4772, tolerance=0.1), words) is not None


def test_whoever_follows_the_note_is_marked_right_in_every_version() -> None:
    tried = 0
    for problem in load_course(COURSE).problems:
        for version in range(1, TEMPLATE_VARIANTS + 1) if is_template(problem) else [None]:
            filled = fill_problem(problem, version)
            for step in filled.steps:
                figures = figures_to_keep(step, filled.prompt)
                if figures is not None:
                    tried += 1
                    for more in range(3):
                        assert check_answer(step, rounded(step.answer, figures + more)), problem.id
    assert tried > 1000


# can_read: can the answer be read at all? Readable but wrong still gives True.


def test_can_read_number_step() -> None:
    step = real_step("push_cart", 3)  # answer: 5.48

    assert can_read(step, 5.48)
    assert can_read(step, "5.48")
    assert can_read(step, "999")  # wrong, but it is a number
    assert can_read(step, "\u22125.48")


@pytest.mark.parametrize(
    "given",
    [
        "five",
        "",
        "   ",
        "5.48 m/s",
        "5.48m",
        "nan",
        "inf",
        "1_000",
        "5_48",
        None,
        True,
        [5.48],
        10**400,
    ],
)
def test_can_read_number_step_refuses(given: object) -> None:
    step = real_step("push_cart", 3)

    assert not can_read(step, given)


def test_can_read_choice_step() -> None:
    step = real_step("push_cart", 1)

    assert can_read(step, "Work-energy theorem (net work equals change in kinetic energy)")
    assert can_read(
        step, "Conservation of momentum (total momentum stays constant with no outside force)"
    )  # wrong, but it is a text
    assert not can_read(step, None)
    assert not can_read(step, 0)
    assert not can_read(
        step, ["Conservation of momentum (total momentum stays constant with no outside force)"]
    )


def test_can_read_order_step() -> None:
    step = real_step("spring_launch", 2)
    right = list(step.answer)

    assert can_read(step, right)
    assert can_read(step, list(reversed(right)))  # wrong, but a list of texts
    assert can_read(step, right[:-1])  # too short is wrong, not unreadable
    assert not can_read(step, None)
    assert not can_read(step, right[0])
    assert not can_read(step, tuple(right))
    assert not can_read(step, [right[0], 3])


def test_can_read_unknown_kind() -> None:
    step = made_up_step("drawing", "x")

    assert not can_read(step, "x")


# Order steps.


def test_order_ignores_capitals_and_end_spaces() -> None:
    step = real_step("spring_launch", 2)
    given = [f"  {item.upper()} " for item in step.answer]

    assert check_answer(step, given)


def test_order_wrong_length_is_wrong() -> None:
    step = real_step("spring_launch", 2)
    right = list(step.answer)

    assert not check_answer(step, right[:-1])  # one item missing
    assert not check_answer(step, right + [right[0]])  # one item extra
    assert not check_answer(step, [])


def test_order_wrong_sort_of_answer_is_wrong() -> None:
    step = real_step("spring_launch", 2)
    right = list(step.answer)

    assert not check_answer(step, None)
    assert not check_answer(step, right[0])  # one text, not a list
    assert not check_answer(step, tuple(right))  # a list is expected
    assert not check_answer(step, [right[0], right[1], 3])  # an item that is not text
