"""Checks for the automatic checks on AI-written problems (step T7).

T7c: the house rules, checked by code. Each test copies a real problem from the
physics course and breaks one rule.
T7d: the blind re-solve. A scripted AI plays the second solver, so no test reaches
the real service.
T7e: the quality review against a written rubric, again with a scripted reviewer.
"""

import json

from ai_fakes import (
    assert_strict,
    fixed_push_cart,
    real_problem,
    right_answers,
    view_in,
    work_lesson,
)

from practice_engine.ai import FakeAI
from practice_engine.generation_checks import (
    MAX_STEPS,
    MIN_STEPS,
    PASS_SCORE,
    SOLVE_VARIANTS,
    resolve_faults,
    review_faults,
    rule_faults,
    student_view,
)
from practice_engine.models import fill_problem
from practice_engine.prompts import REVIEW_SYSTEM, RUBRIC, review_schema, solver_schema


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


# T7d: the blind re-solve.


def test_the_student_view_hides_everything_that_gives_the_answer_away() -> None:
    view = student_view(fill_problem(real_problem("drag_crate"), 5))
    text = json.dumps(view)

    for word in ('"answer"', '"hint"', '"explanation"', '"feedback"'):
        assert word not in text
    assert view["steps"][0]["options"] == sorted(view["steps"][0]["options"])
    assert [s["position"] for s in view["steps"]] == list(range(1, 9))


def test_an_order_step_shows_its_items_sorted_not_in_the_right_order() -> None:
    view = student_view(real_problem("spring_launch"))
    order = next(s for s in view["steps"] if s["kind"] == "order")

    assert order["items"] == sorted(order["items"])
    assert "options" not in order


def test_an_expression_step_lists_the_symbols_the_student_may_use() -> None:
    view = student_view(fill_problem(real_problem("push_cart"), 1))

    assert view["steps"][2]["symbols"] == ["F", "d", "m"]


def test_a_solver_that_agrees_gives_no_faults() -> None:
    problem = real_problem("push_cart")
    ai = FakeAI({"solve": lambda user: {"steps": right_answers(problem, user)}})

    assert resolve_faults(ai, problem) == []
    assert len(ai.calls) == len(SOLVE_VARIANTS) == 3
    # Each call shows a different variant, so the solver can't get lucky on one.
    assert len({view_in(user)["prompt"] for _, user in ai.calls}) == 3


def test_the_solver_never_sees_an_answer_hint_or_why() -> None:
    problem = real_problem("push_cart")
    ai = FakeAI({"solve": lambda user: {"steps": right_answers(problem, user)}})
    resolve_faults(ai, problem)
    filled = fill_problem(problem, SOLVE_VARIANTS[0])

    for step in filled.steps:
        assert step.hint not in ai.calls[0][1]
        assert step.explanation not in ai.calls[0][1]


def test_a_fixed_problem_is_solved_three_times_too() -> None:
    problem = fixed_push_cart()
    ai = FakeAI({"solve": lambda user: {"steps": right_answers(problem, user)}})

    assert resolve_faults(ai, problem) == []
    assert len(ai.calls) == 3


def test_a_disagreeing_or_unreadable_solver_is_a_fault_not_a_crash() -> None:
    problem = real_problem("push_cart")
    wrong = ["Conservation of momentum", "about twelve J", "F/d", "0", ["B"]]
    ai = FakeAI({"solve": lambda user: {"steps": [{"work": "", "answer": a} for a in wrong]}})

    faults = resolve_faults(ai, problem)

    assert len(faults) == 15
    assert faults[0].startswith(f"variant {SOLVE_VARIANTS[0]}, step 1: a solver who saw only")
    assert "'about twelve J'" in faults[1]


def test_a_fault_names_the_stored_answer_so_the_writer_can_fix_it() -> None:
    problem = fixed_push_cart()
    wrong = [problem.steps[0].answer, "31", "5.48"]
    ai = FakeAI({"solve": lambda user: {"steps": [{"work": "", "answer": a} for a in wrong]}})

    faults = resolve_faults(ai, problem)

    assert faults[0] == (
        "try 1, step 2: a solver who saw only the question answered '31'; the stored answer is 30."
    )
    assert len(faults) == 3


def test_the_solver_working_goes_into_the_fault() -> None:
    problem = fixed_push_cart()
    steps = [
        {"work": "", "answer": problem.steps[0].answer},
        {"work": "The push is at an angle, so W = Fd cos 30.", "answer": "26"},
        {"work": "", "answer": "5.48"},
    ]
    ai = FakeAI({"solve": [{"steps": steps}] * 3})

    assert "Its working: The push is at an angle" in resolve_faults(ai, problem)[0]


def test_a_missing_answer_is_a_fault() -> None:
    problem = fixed_push_cart()
    ai = FakeAI({"solve": lambda user: {"steps": right_answers(problem, user)[:2]}})

    faults = resolve_faults(ai, problem)

    assert faults == [f"try {n}, step 3: the solver gave no answer." for n in (1, 2, 3)]


def test_the_solver_schema_fits_the_strict_rules_of_the_ai_service() -> None:
    assert_strict(solver_schema())


# T7e: the quality review.


def review(scores: dict | None = None, notes: dict | None = None) -> FakeAI:
    """A scripted reviewer that gives 5 everywhere unless told otherwise."""
    return FakeAI(
        {"review": [{"scores": dict.fromkeys(RUBRIC, 5) | (scores or {}), "notes": notes or {}}]}
    )


def test_the_rubric_asks_eight_strict_questions() -> None:
    assert list(RUBRIC) == [
        "clear",
        "one_right_answer",
        "assumptions_stated",
        "right_level",
        "hints_help",
        "why_explains",
        "different",
        "worth_doing",
    ]
    assert all(question.endswith("?") for question in RUBRIC.values())
    assert PASS_SCORE == 4


def test_a_problem_that_scores_well_everywhere_passes() -> None:
    assert review_faults(review(), real_problem("push_cart"), work_lesson(), []) == []


def test_one_low_score_fails_with_its_note() -> None:
    ai = review({"different": 2}, {"different": "Same idea as 'Pulling at an angle'."})

    assert review_faults(ai, real_problem("push_cart"), work_lesson(), []) == [
        "review, different (2/5): Same idea as 'Pulling at an angle'."
    ]


def test_a_score_of_exactly_the_pass_mark_passes() -> None:
    ai = review({"clear": PASS_SCORE})

    assert review_faults(ai, real_problem("push_cart"), work_lesson(), []) == []


def test_a_missing_score_counts_as_failing() -> None:
    ai = FakeAI({"review": [{"scores": {"clear": 5}, "notes": {}}]})

    faults = review_faults(ai, real_problem("push_cart"), work_lesson(), [])

    assert len(faults) == len(RUBRIC) - 1
    assert "review, worth_doing (1/5): the reviewer gave no score." in faults


def test_the_reviewer_sees_the_whole_problem_and_the_lesson() -> None:
    ai = review()
    problem = real_problem("push_cart")
    review_faults(ai, problem, work_lesson(), [], course_title="AP Physics C")
    user = ai.calls[0][1]
    filled = fill_problem(problem, 1)

    assert filled.steps[1].hint in user and filled.steps[1].explanation in user
    assert "W = ∫F dx" in user and "3.2 Work" in user and "AP Physics C" in user
    # A template's number ranges are shown, so the reviewer judges every version.
    assert '"m"' in user and '"stop": 4' in user


def test_the_reviewer_sees_the_other_problems_in_the_lesson() -> None:
    ai = review()

    review_faults(ai, real_problem("push_cart"), work_lesson(), [real_problem("drag_crate")])

    assert "Pulling at an angle" in ai.calls[0][1]


def test_the_review_schema_fits_the_strict_rules_of_the_ai_service() -> None:
    schema = review_schema()
    assert_strict(schema)
    assert list(schema["properties"]["scores"]["properties"]) == list(RUBRIC)


def test_an_order_step_is_never_shown_already_in_the_right_order() -> None:
    problem = real_problem("spring_launch")
    step = next(s for s in problem.steps if s.kind == "order")
    step.answer = sorted(step.answer)  # the right order happens to be alphabetical
    assert len(step.answer) > 2

    order = next(s for s in student_view(problem)["steps"] if s["kind"] == "order")

    assert sorted(order["items"]) == step.answer and order["items"] != step.answer


# A number that changes between versions but never shows (first real run, 2026-12-13)


def test_a_number_the_student_never_sees_is_a_fault() -> None:
    cart = real_problem("push_cart")
    hidden = cart.model_copy(update={"prompt": cart.prompt.replace("{m} kg", "2.0 kg")})
    unseen = [fault for fault in rule_faults(hidden) if "never shows" in fault]
    assert len(unseen) == 1 and "{m}" in unseen[0]


def test_a_setting_the_student_never_sees_is_a_fault() -> None:
    cart = real_problem("push_cart")
    hidden = cart.model_copy(update={"prompt": cart.prompt.replace("{track}", "track")})
    assert any("{track}" in fault for fault in rule_faults(hidden))


def test_a_number_shown_through_a_worked_out_value_counts() -> None:
    cart = real_problem("push_cart")
    # d no longer shows itself, but {W} (= F*d) does, so the versions still differ.
    shown = cart.model_copy(
        update={"prompt": cart.prompt.replace("moves {d} m", "does {W} J of work")}
    )
    assert rule_faults(shown) == []


def test_a_number_shown_on_the_graph_counts() -> None:
    assert rule_faults(real_problem("force_graph")) == []


# The reviewer thought a template's answers were fixed (first real run, 2026-12-13)


def test_the_reviewer_sees_how_each_answer_follows_the_numbers() -> None:
    ai = review()
    problem = real_problem("push_cart")
    review_faults(ai, problem, work_lesson(), [])
    shown = json.loads(ai.calls[0][1].split("The problem to review:\n", 1)[1])
    versions = shown["versions"]

    assert "every answer" in versions["how_versions_work"]
    assert versions["answers_worked_out_from"] == {"step 2": "W", "step 4": "v"}
    # A second version, with its own numbers and answers, shows they move together.
    other = fill_problem(problem, 67)
    assert versions["another_version"]["prompt"] == other.prompt
    assert versions["another_version"]["answers"]["step 4"] == other.steps[3].answer
    assert versions["another_version"]["explanations"]["step 2"] == other.steps[1].explanation


def test_the_reviewer_is_told_the_two_percent_margin_is_on_purpose() -> None:
    from practice_engine.models import TEMPLATE_TOLERANCE

    assert f"within {TEMPLATE_TOLERANCE:.0%}" in REVIEW_SYSTEM
    assert "do not ask for a tighter" in REVIEW_SYSTEM
