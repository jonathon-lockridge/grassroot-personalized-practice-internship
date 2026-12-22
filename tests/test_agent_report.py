"""Checks for the report of an agent test run (step T7k): failures sorted by cause, the
same cause counted across subjects, and nothing hidden when a cause is not known."""

import json

import pytest
from agent_fakes import HISTORY_SOURCE
from ai_fakes import real_course, real_problem, work_lesson
from test_sources import history_course, letter_problem

from practice_engine.agent_report import (
    CAUSES,
    Build,
    Results,
    SubjectResult,
    cause_of,
    cause_rows,
    everyone,
    findings,
    markdown,
    save_report,
)
from practice_engine.agent_student import CLUE_TRIES, StepWalk, Try, Walk
from practice_engine.ai import FakeAI
from practice_engine.generate import MISSING_PICTURE, lesson_faults
from practice_engine.generation_checks import (
    ability_faults,
    quote_faults,
    resolve_faults,
    review_faults,
    rule_faults,
    source_needed_faults,
)
from practice_engine.models import Problem
from practice_engine.prompts import PICTURE_RUBRIC, RUBRIC


def spoiled() -> Problem:
    """A fixed cart problem that breaks many house rules at once."""
    data = {
        "id": "bad",
        "title": "Bad",
        "prompt": "A 2 kg cart.",
        "difficulty": 1,
        "steps": [
            {
                "prompt": "Which idea?",
                "kind": "choice",
                "options": ["Energy, because the force and the distance are both given", "Time"],
                "answer": "Energy, because the force and the distance are both given",
                "hint": "Energy, because the force and the distance are both given.",
                "skill": "momentum_conservation",
            },
            {
                "prompt": "How much work?",
                "kind": "number",
                "answer": 30,
                "hint": "It is 30.",
                "skill": "momentum_conservation",
            },
        ],
    }
    return Problem.model_validate(data)


def test_every_fault_the_real_checks_give_has_a_cause() -> None:
    """If a check's wording changes, this fails, so the report never sorts it wrongly
    in silence."""
    course, lesson = real_course(), work_lesson()
    bad = spoiled()
    faults = lesson_faults(course, lesson, bad, focus="work_constant_force")
    faults += rule_faults(bad) + ability_faults(bad)
    long = bad.model_copy(update={"steps": bad.steps * 5})
    faults += rule_faults(long)
    faults += lesson_faults(course, lesson, bad.model_copy(update={"title": "Pushing a cart"}))
    unseen = real_problem("push_cart")
    unseen.numbers["zz"] = unseen.numbers["m"]
    faults += rule_faults(unseen)
    history = history_course(sources=[HISTORY_SOURCE], problems=[])
    letter = Problem.model_validate(letter_problem(source="harbor_petition"))
    letter.steps[0].prompt = 'They wrote "we refuse to pay any tax". Why?'
    faults += quote_faults(letter, HISTORY_SOURCE)
    right = {"steps": [{"work": "", "answer": step.answer} for step in letter.steps]}
    faults += source_needed_faults(FakeAI({"solve": lambda u: right}), letter, HISTORY_SOURCE)
    wrong = {"steps": [{"work": "", "answer": "Pay the tax"}]}
    faults += resolve_faults(FakeAI({"solve": lambda u: wrong}), letter, HISTORY_SOURCE)
    low = {"scores": dict.fromkeys(RUBRIC, 2), "notes": {}}
    faults += review_faults(
        FakeAI({"review": [low]}), letter, history.units[0].lessons[0], [], source=HISTORY_SOURCE
    )
    faults += [MISSING_PICTURE, "problem: the reply has no 'steps'."]
    faults += ["problem: ('steps', 0, 'kind') Input should be a valid string."]

    causes = {cause_of(fault) for fault in faults}

    assert "unsorted" not in causes, [f for f in faults if cause_of(f) == "unsorted"]
    assert {
        "shape", "skill", "length", "no_reason", "few_options", "fixed_numbers", "unseen_number",
        "hint_shows_answer", "option_stands_out", "repeats", "no_ability", "misquote",
        "solver_disagrees", "source_not_needed", "picture_file", "same_title",
    } <= causes  # fmt: skip
    assert {f"review_{item}" for item in RUBRIC} <= causes


def test_every_cause_says_what_it_is_and_where_to_fix_it() -> None:
    for cause in CAUSES.values():
        assert cause.label and cause.fix
    for item in (*RUBRIC, *PICTURE_RUBRIC):
        assert f"review_{item}" in CAUSES


def test_a_fault_nobody_has_seen_before_is_unsorted_not_dropped() -> None:
    assert cause_of("step 2: the moon is in the way.") == "unsorted"
    assert cause_of("review, brand_new_item (2/5): Hm.") == "review_brand_new_item"


def step(number: int = 1, **changes) -> StepWalk:
    base = {"step": number, "kind": "choice", "skill_name": "s", "prompt": "Which?", "stored": "x"}
    right = [Try(given="x", correct=True)]
    return StepWalk.model_validate(base | {"careful": right} | changes)


def miss(given: str = "y") -> Try:
    return Try(given=given, correct=False)


def result(name: str = "physics", builds=(), walks=(), **changes) -> SubjectResult:
    return SubjectResult(name=name, title=name, builds=list(builds), walks=list(walks), **changes)


def build(title: str, *tries: list[str], status: str = "dropped", **changes) -> Build:
    kinds = [["choice", "number"]] * len(tries)
    return Build(
        lesson="l", id=title, title=title, status=status, tries=list(tries), kinds=kinds, **changes
    )


def a_walk(name: str, *steps: StepWalk, generated: bool = True, **changes) -> Walk:
    return Walk(
        subject="physics",
        problem=name,
        title=name,
        profile="shaky",
        generated=generated,
        steps=list(steps),
        complete=True,
        **changes,
    )


HINT = "review, hints_help (2/5): Step 1's hint gives the answer away."
SOLVER = (
    "variant 1, step 2: a solver who saw only the question answered '3'; the stored answer is 4."
)


def test_causes_are_counted_by_problem_across_subjects() -> None:
    # The same fault three tries in a row is one problem's trouble, not three.
    results = Results(
        run="r",
        budget=1,
        subjects=[
            result("physics", [build("a", [HINT], [HINT], [HINT]), build("b", [SOLVER], [])]),
            result("history", [build("c", [HINT], [])]),
        ],
    )
    rows = cause_rows(findings(results))
    assert rows[0].cause == "review_hints_help" and rows[0].problems == 2
    assert rows[0].by_subject == {"physics": 1, "history": 1} and rows[0].pattern
    assert "gives the answer away" in rows[0].example
    assert rows[1].cause == "solver_disagrees" and not rows[1].pattern  # one case is a story


def test_a_walk_adds_its_verdicts_as_causes_but_not_the_good_ones() -> None:
    bad = step(careful=[miss()] * 3, same_wrong=True)
    good = step(2, planted=miss(), second=Try(given="x", correct=True), quote_ok=True, twin=miss())
    results = Results(run="r", budget=1, subjects=[result(walks=[a_walk("w", bad, good)])])
    found = findings(results)
    assert [(f.cause, f.step, f.source) for f in found] == [("unfair_or_wrong_key", 1, "student")]
    assert "y" in found[0].evidence and "x" in found[0].evidence


def test_steps_everyone_got_right_or_wrong_are_listed() -> None:
    easy = step(
        planted=miss(),
        second=Try(given="x", correct=True),
        quote_ok=True,
        twin=Try(given="x", correct=True),
        from_options=[True] * CLUE_TRIES,
    )
    hard = step(2, careful=[miss()] * 3, careful_second=miss(), planted=miss(), second=miss())
    walks = [a_walk("w", easy, hard, step(3))]
    assert everyone(walks, right=True) == [("w", 1)]
    assert everyone(walks, right=False) == [("w", 2)]


def full_results() -> Results:
    flagged = step(from_options=[False], from_hint=[True] * CLUE_TRIES, stops=["planted: Too long"])
    return Results(
        run="demo",
        budget=1.0,
        spent=0.42,
        cut_off=1,
        subjects=[
            result(
                "physics",
                [
                    build("a", [HINT], [], status="passed", cost=0.05),
                    build("b", ["step 1: the moon | is in\nthe way."]),
                ],
                [a_walk("a", flagged, words_first=80)],
                build_cost=0.10,
                walk_cost=0.05,
                typing=[
                    {"problem": "a", "step": 2, "form": "2 figures", "result": "wrong",
                     "example": "1.0", "versions": 5, "of": 200},
                ],
                clues={"the longest option": {"right": 9.0, "steps": 30, "chance": 0.3}},
            ),
            result("history", stopped="The budget for history is nearly used up."),
        ],
    )  # fmt: skip


def test_the_report_leads_with_money_and_says_what_was_cut_off() -> None:
    text = markdown(full_results())
    top = text.split("##")[0] + text.split("##")[1]
    assert "$0.42" in top and "$1.00" in top and "1 call" in top
    assert "The budget for history is nearly used up." in text


def test_the_report_gives_pass_rate_and_cost_for_each_subject() -> None:
    text = markdown(full_results())
    row = next(line for line in text.splitlines() if line.startswith("| physics | 2 "))
    # tried 2, passed first try 0, passed 1, cost per passed problem $0.10
    assert "| 0 | 1 |" in row and "$0.10" in row


def test_unsorted_faults_are_printed_whole_and_cannot_break_a_table() -> None:
    text = markdown(full_results())
    assert "the moon | is in the way." in text.split("## Faults with no known cause")[1]
    for line in text.splitlines():
        if line.startswith("|") and "moon" in line:
            assert "\\|" in line


def test_a_problem_that_passed_every_check_but_troubled_a_student_is_named() -> None:
    text = markdown(full_results())
    part = text.split("## Passed every check, but a student found trouble")[1].split("\n## ")[0]
    assert "hint gives the answer away" in part and "step 1" in part


def test_the_report_says_what_ai_students_cannot_tell() -> None:
    text = markdown(full_results())
    last = text.split("## What this can't tell")[1]
    assert "learn" in last and "real students" in last
    assert "not a decision" in " ".join(last.split())
    assert "AI opinion" in text and "Too long" in text


def test_an_empty_run_still_has_a_report() -> None:
    assert "$0.00" in markdown(Results(run="r", budget=0))


def test_both_files_are_saved_and_the_json_reads_back(tmp_path) -> None:
    save_report(full_results(), tmp_path)
    data = json.loads((tmp_path / "report.json").read_text())
    assert Results.model_validate(data["results"]) == full_results()
    assert data["causes"] and data["findings"]
    assert (tmp_path / "report.md").read_text() == markdown(full_results())
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("word", ["Claude", "ChatGPT", "GPT"])
def test_no_ai_product_is_named(word) -> None:
    assert word not in markdown(full_results())


def test_a_suspected_wrong_answer_comes_first_even_when_there_is_only_one() -> None:
    results = full_results()
    bad = step(careful=[miss()] * 3, same_wrong=True)
    results.subjects[0].walks.append(a_walk("wrong key", bad))
    text = markdown(results)
    assert text.index("## Check these by hand first") < text.index("## By subject")
    part = text.split("## Check these by hand first")[1].split("\n## ")[0]
    assert "wrong key" in part and "'y'" in part
    assert "Check these by hand first" not in markdown(full_results())


def test_a_long_question_does_not_crowd_out_what_happened() -> None:
    bad = step(prompt="word " * 200, careful=[miss()] * 3, same_wrong=True)
    results = Results(run="r", budget=1, subjects=[result(walks=[a_walk("w", bad)])])
    assert "the stored answer is 'x'" in markdown(results)


def test_clues_over_a_handful_of_steps_are_not_reported() -> None:
    few = {"the longest option": {"right": 1.0, "steps": 1, "chance": 0.33}}
    results = Results(run="r", budget=1, subjects=[result(clues=few)])
    assert "longest option" not in markdown(results)
    many = {"shares most words with the hint": {"right": 25.0, "steps": 50, "chance": 0.28}}
    text = markdown(Results(run="r", budget=1, subjects=[result(clues=many)]))
    assert "the option that shares most words with the hint is right 50%" in text
    assert "More than luck" in text
