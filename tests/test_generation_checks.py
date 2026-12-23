"""Checks for the automatic checks on AI-written problems (step T7).

T7c: the house rules, checked by code. Each test copies a real problem from the
physics course and breaks one rule.
T7d: the blind re-solve. A scripted AI plays the second solver, so no test reaches
the real service.
T7e: the quality review against a written rubric, again with a scripted reviewer.
"""

import json

import pytest
from ai_fakes import (
    assert_strict,
    fixed_push_cart,
    real_course,
    real_problem,
    right_answers,
    view_in,
    work_lesson,
)

from practice_engine.abilities import shared_abilities
from practice_engine.agent_report import cause_of
from practice_engine.ai import FakeAI
from practice_engine.generation_checks import (
    MAX_STEPS,
    MIN_STEPS,
    PASS_SCORE,
    SOLVE_VARIANTS,
    ability_faults,
    giveaway_faults,
    hint_pointers,
    hint_word_faults,
    resolve_faults,
    review_faults,
    rule_faults,
    student_view,
)
from practice_engine.models import Problem, fill_problem
from practice_engine.prompts import NO_ABILITY, REVIEW_SYSTEM, RUBRIC, review_schema, solver_schema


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
    wrong = [
        "Conservation of momentum (total momentum stays constant with no outside force)",
        "about twelve J",
        "F/d",
        "0",
        ["B"],
    ]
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


def test_the_rubric_asks_nine_strict_questions() -> None:
    assert list(RUBRIC) == [
        "clear",
        "one_right_answer",
        "assumptions_stated",
        "right_level",
        "skill_fit",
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


def test_no_choice_in_the_course_gives_its_answer_away() -> None:
    for problem in real_course().problems:
        assert giveaway_faults(problem) == [], problem.id


def a_choice_problem(
    answer: str, wrong: list[str], hint: str = "Think about the forces."
) -> Problem:
    """A two-step fixed problem whose first step is a choice."""
    return Problem.model_validate(
        {
            "id": "choice_check",
            "title": "Choice check",
            "prompt": "A crate is pushed. Your goal: pick the idea.",
            "difficulty": 1,
            "steps": [
                {
                    "prompt": "Which is right?",
                    "kind": "choice",
                    "options": [answer, *wrong],
                    "answer": answer,
                    "feedback": {option: "Not this one." for option in wrong},
                    "hint": hint,
                    "skill": "choose_principle",
                    "explanation": "It is.",
                },
                {
                    "prompt": "Which is also right?",
                    "kind": "choice",
                    "options": ["Yes", "No", "Maybe"],
                    "answer": "Yes",
                    "feedback": {"No": "Not this one.", "Maybe": "Not this one."},
                    "hint": "Look again at the setting.",
                    "skill": "choose_principle",
                    "explanation": "It is.",
                },
            ],
        }
    )


def test_a_right_option_that_is_longest_by_far_is_a_fault() -> None:
    problem = a_choice_problem(
        "The work-energy theorem, since net work equals the change in kinetic energy",
        ["Momentum", "Impulse", "Newton's law"],
    )
    assert any("longest by far" in fault for fault in giveaway_faults(problem))
    even = a_choice_problem("Work-energy theorem", ["Conservation of momentum", "Impulse"])
    assert giveaway_faults(even) == []


def test_a_right_option_just_one_word_longer_than_a_wrong_one_is_not_a_giveaway() -> None:
    # Real run 2026-12-15: 23 words against 22, 18 and 15 was called "longest by far",
    # because the short option pulled the average down. Side by side they look alike.
    def words(count: int, word: str) -> str:
        return " ".join([word] * count)

    close = a_choice_problem(words(23, "right"), [words(22, "a"), words(18, "b"), words(15, "c")])
    assert not any("longest by far" in fault for fault in giveaway_faults(close))
    far = a_choice_problem(words(23, "right"), [words(20, "a"), words(18, "b"), words(15, "c")])
    assert any("longest by far" in fault for fault in giveaway_faults(far))


def test_cue_words_only_in_wrong_options_are_a_fault() -> None:
    problem = a_choice_problem(
        "Both are conserved", ["Only momentum is conserved", "Energy is never conserved"]
    )
    assert any("never, only" in fault for fault in giveaway_faults(problem))


def test_a_reason_only_on_the_right_option_is_a_fault() -> None:
    problem = a_choice_problem(
        "None, because it is perpendicular", ["Positive work", "Negative work"]
    )
    assert any("because" in fault for fault in giveaway_faults(problem))


def test_two_steps_with_the_same_hint_or_right_option_are_faults() -> None:
    problem = a_choice_problem("Yes", ["No", "Maybe"], hint="Look again at the setting.")
    faults = rule_faults(problem)
    assert any("step 2: the hint is the same as step 1" in fault for fault in faults)
    assert any("step 2: the right option is the same as step 1" in fault for fault in faults)


def test_a_fixed_problem_with_number_steps_must_change_its_numbers() -> None:
    faults = rule_faults(fixed_push_cart())
    assert any("numbers never change" in fault for fault in faults)
    assert not any("numbers never change" in f for f in rule_faults(real_problem("push_cart")))


@pytest.mark.parametrize("hint", ["It comes to -{W} J.", "That is {W}.0 J.", "About {W} joules."])
def test_a_hint_showing_the_answer_in_any_form_is_a_fault(hint) -> None:
    problem = fixed_push_cart()
    problem.steps[1].hint = hint.replace("{W}", "30")
    if hint.startswith("It comes"):
        problem.steps[1].answer = -30
    faults = rule_faults(problem)
    assert any(f.startswith("step 2: the hint shows the answer") for f in faults), faults


def test_a_hint_with_thousands_written_with_a_comma_is_caught() -> None:
    problem = fixed_push_cart()
    problem.steps[1].answer = 1400
    problem.steps[1].hint = "The work is 1,400 J."
    assert any(f.startswith("step 2: the hint shows the answer") for f in rule_faults(problem))


def test_an_expression_hint_that_gives_the_formula_is_a_fault() -> None:
    problem = real_problem("changing_force")
    position, step = next(
        (n, s) for n, s in enumerate(problem.steps, start=1) if s.kind == "expression"
    )
    step.hint = f"Integrate, and you get W = {step.answer}."
    faults = rule_faults(problem)
    assert any(f.startswith(f"step {position}: the hint shows the answer") for f in faults)


def test_a_value_written_without_times_signs_still_shows_its_numbers() -> None:
    cart = real_problem("push_cart")
    cart.values = {**cart.values, "P": "Fd"}
    shown = cart.model_copy(update={"prompt": cart.prompt.replace("moves {d} m", "does {P} J")})
    assert not any("never shows" in fault for fault in rule_faults(shown))


def test_no_hint_in_the_course_shows_its_answer() -> None:
    for problem in real_course().problems:
        leaks = [f for f in rule_faults(problem) if "the hint" in f]
        assert leaks == [], problem.id


def test_a_template_that_changes_only_names_still_has_fixed_numbers() -> None:
    problem = fixed_push_cart()
    problem.settings = [{"who": "Ana"}, {"who": "Ben"}]
    assert any("numbers never change" in fault for fault in rule_faults(problem))


# Abilities (T11c, decided 2026-12-21): a newly written step names one from the list.


def test_a_problem_whose_steps_all_name_an_ability_has_no_ability_faults() -> None:
    assert ability_faults(real_problem("push_cart")) == []


def test_a_step_that_names_no_ability_is_a_fault() -> None:
    problem = real_problem("push_cart")
    problem.steps[2].ability = None

    faults = ability_faults(problem)

    assert len(faults) == 1 and faults[0].startswith("step 3: it names no ability")


def test_an_ability_not_on_the_list_is_left_to_the_course_checker() -> None:
    # validate_course (check a) already refuses it, before this rule runs.
    problem = real_problem("push_cart")
    problem.steps[0].ability = "make_it_up"

    assert ability_faults(problem) == []


def test_the_house_rules_alone_never_need_an_ability() -> None:
    # Problems saved before abilities existed are checked with rule_faults only.
    problem = real_problem("push_cart")
    for step in problem.steps:
        step.ability = None

    assert rule_faults(problem) == []


def test_the_solver_never_sees_a_step_ability() -> None:
    problem = real_problem("push_cart")
    assert all("ability" not in step for step in student_view(problem)["steps"])

    ai = FakeAI({"solve": lambda user: {"steps": right_answers(problem, user)}})
    resolve_faults(ai, problem)

    for _, user in ai.calls:
        assert "ability" not in user
        for step in problem.steps:
            assert step.ability not in user


def test_the_reviewer_sees_each_step_ability_and_judges_its_fit() -> None:
    ai = review()

    review_faults(ai, real_problem("push_cart"), work_lesson(), [])

    assert '"ability": "work_it_out"' in ai.calls[0][1]
    assert "ability" in RUBRIC["skill_fit"] and RUBRIC["skill_fit"].endswith("?")
    assert "ability" in REVIEW_SYSTEM


# The reviewer saw only the ids of a step's skill and ability (agent test runs,
# 2026-12-22): it asked for tags that are on no list, and said a skill did not cover
# what its own name says it covers.


def test_the_reviewer_sees_what_every_ability_and_skill_means() -> None:
    ai = review()

    review_faults(
        ai,
        real_problem("push_cart"),
        work_lesson(),
        [],
        skills="Skills (id: name):\n- power: Power, P = Fv (this lesson)",
    )

    user = ai.calls[0][1]
    tags = user.split("Rubric:")[0]
    assert "- power: Power, P = Fv (this lesson)" in tags
    for ability in shared_abilities():
        assert f"- {ability.id}: {ability.name}. {ability.means}" in tags


def test_the_reviewer_judges_a_tag_by_its_name_and_asks_only_for_tags_on_the_lists() -> None:
    told = " ".join(REVIEW_SYSTEM.split())
    assert "not by the words of its id" in told
    assert "give its id in the note" in told
    assert "only use tags on the lists" in told


def test_a_tag_that_fits_by_name_does_not_excuse_a_shallow_step() -> None:
    # Most history steps that failed on their skill said the text again (2026-12-22), and
    # a broad skill's name fits almost any step on its topic.
    told = " ".join(REVIEW_SYSTEM.split())
    assert "A tag that fits by name is not enough" in told
    assert "the problem's text, the source or an earlier step already says" in told
    assert "whatever its tag" in told


def test_the_reviewer_says_so_when_the_list_has_no_ability_for_a_sound_step() -> None:
    assert NO_ABILITY in " ".join(REVIEW_SYSTEM.split())


def test_the_reviewer_names_every_step_that_needs_a_change_at_once() -> None:
    # Three times a review failed the tags of a step that an earlier review had passed
    # word for word, which cost the writer a rewrite each time (once its last).
    told = " ".join(REVIEW_SYSTEM.split())
    assert "Check every step on every question" in told and "name every step" in told


# Hints that point at the right option by its words (agent test run, 2026-12-22).

LEVER = "The lever turns freely because the bolt was loosened"


def two_hints(first: str, second: str, question: str = "Which is also right?") -> Problem:
    """A problem of two choice steps with these hints. Only the right option of step 1
    says "lever", "turns" or "bolt"; only the right option of step 2 says "debt"."""
    problem = a_choice_problem(LEVER, ["The wheel is rusty", "The rope is wet"], hint=first)
    step = problem.steps[1]
    step.prompt = question
    step.options = ["It paid a debt", "It paid a fine", "It paid a toll"]
    step.answer = "It paid a debt"
    step.feedback = {"It paid a fine": "No.", "It paid a toll": "No."}
    step.hint = second
    return problem


def test_hints_that_use_words_only_the_right_options_have_are_a_fault() -> None:
    faults = hint_word_faults(two_hints("Look at the bolt.", "Who still had debts to settle?"))

    assert len(faults) == 1
    assert faults[0].startswith("problem: in steps 1 and 2 the hint names a word")
    assert "step 1: bolt" in faults[0] and "step 2: debt" in faults[0]


def test_the_fault_does_not_ask_for_the_same_idea_in_another_word() -> None:
    # The check only compares words, so a synonym would pass it and still tell the answer.
    fault = hint_word_faults(two_hints("Look at the bolt.", "Who had debts to settle?"))[0]
    assert "another way" not in fault and "another word for the same idea" in fault


def test_the_steps_whose_hint_points_can_be_counted_one_by_one() -> None:
    one = two_hints("Look at the bolt.", "Ask who gained by it.")
    assert hint_pointers(one) == {1: ["bolt"]} and hint_word_faults(one) == []


def test_one_such_hint_alone_may_be_chance_and_is_no_fault() -> None:
    assert hint_word_faults(two_hints("Look at the bolt.", "Ask who gained by it.")) == []


def test_a_hint_word_from_the_question_or_a_wrong_option_too_points_nowhere() -> None:
    asked = two_hints("Look at the bolt.", "Think of the debt.", "What did it do about the debt?")
    assert hint_word_faults(asked) == []  # the question already said "debt"
    both = two_hints("Look at the bolt.", "Was it a debt or a fine?")
    assert hint_word_faults(both) == []  # it names a wrong option as well
    small = two_hints("Look at the bolt.", "What had it paid, and which would that have been?")
    assert hint_word_faults(small) == []  # "paid" is in every option


def test_the_hint_word_check_is_for_new_problems_only() -> None:
    # Two older problems of the course would fail it; they keep loading.
    leaky = two_hints("Look at the bolt.", "Who still had debts to settle?")
    assert not any("names a word" in fault for fault in rule_faults(leaky))
    for name in ("push_cart", "drag_crate", "force_graph"):
        assert hint_word_faults(real_problem(name)) == []


def test_the_agent_report_files_the_hint_word_fault_under_hints() -> None:
    leaky = two_hints("Look at the bolt.", "Who still had debts to settle?")
    assert cause_of(hint_word_faults(leaky)[0]) == "hint_shows_answer"
