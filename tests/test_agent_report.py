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
    everyone_wrong,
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


def test_steps_everyone_got_wrong_are_listed_and_never_those_they_got_right() -> None:
    easy = step(
        planted=miss(),
        second=Try(given="x", correct=True),
        quote_ok=True,
        twin=Try(given="x", correct=True),
        from_options=[True] * CLUE_TRIES,
    )
    hard = step(2, careful=[miss()] * 3, careful_second=miss(), planted=miss(), second=miss())
    walks = [a_walk("w", easy, hard, step(3))]
    assert everyone_wrong(walks) == [("w", 2)]
    text = markdown(Results(run="r", budget=1, subjects=[result(walks=walks)]))
    assert "Read these first: w step 2." in text and "too easy" not in text


def full_results() -> Results:
    flagged = step(
        from_options=[False],
        from_hint=[True] * CLUE_TRIES,
        options=["x", "y"],
        hint="It is x.",
        stops=["planted: Too long"],
    )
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
    assert "point at the right option" in part and "step 1" in part and 'hint: "It is x."' in part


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


def part_of(text: str, heading: str) -> str:
    return text.split(f"## {heading}\n")[1].split("\n## ")[0]


def report_on(*subjects: SubjectResult) -> str:
    return markdown(Results(run="r", budget=1, subjects=list(subjects)))


def cells(text: str, start: str) -> list[str]:
    """The cells of the first table row that starts with `start`."""
    row = next(line for line in text.splitlines() if line.startswith(f"| {start} "))
    return [cell.strip() for cell in row.strip("|").split("|")]


def test_a_pattern_is_many_problems_not_many_steps_of_one() -> None:
    carried = [SOLVER.replace("step 2", f"step {n}") for n in (3, 4, 5)]
    (row,) = cause_rows(
        findings(Results(run="r", budget=1, subjects=[result("p", [build("a", carried)])]))
    )
    assert (row.problems, row.steps, row.pattern) == (1, 3, False)

    dull = "review, worth_doing (2/5): Dull."  # about the whole problem, no step named
    three = [build(name, [dull]) for name in "abc"]
    for builds, pattern in ((three[:2], False), (three, True)):
        subject = result("physics", builds)
        (row,) = cause_rows(findings(Results(run="r", budget=1, subjects=[subject])))
        assert row.pattern is pattern


def test_fix_next_lists_the_patterns_in_order_with_place_and_example() -> None:
    dull = "review, worth_doing (2/5): Dull."
    text = report_on(
        result(
            "physics", [build("a", [HINT, dull]), build("b", [dull]), build("c", [dull, SOLVER])]
        ),
        result("history", [build("d", [HINT])]),
    )
    fix = part_of(text, "Fix next")
    # In two subjects comes before more problems in one.
    assert fix.index("1. **reviewer: a hint gives the answer away") < fix.index(
        "2. **reviewer: not worth a student's time"
    )
    assert "2 problems, 2 steps (physics 1, history 1)" in fix
    assert "3 problems, 3 steps (physics 3, history 0)" in fix
    assert "Where: HOUSE_RULES in prompts.py, rule 5" in fix and f"Example: a, {HINT}" in fix
    assert "3. **" not in fix and cells(fix, "a second AI reached another answer")[-1] == "not yet"


def test_the_hint_table_puts_each_verdict_in_its_own_column() -> None:
    right = Try(given="x", correct=True)
    tried = {"planted": miss(), "quote_ok": True}
    steps = [
        *[step(n, **tried, second=right, twin=miss()) for n in range(1, 5)],
        *[step(n, **tried, second=right, twin=right) for n in range(5, 8)],
        *[step(n, **tried, second=miss()) for n in range(8, 10)],
        step(10, planted=miss(), second=right),
        *[step(n) for n in range(11, 16)],
    ]
    text = report_on(result(walks=[a_walk("w", *steps)]))
    assert cells(part_of(text, "Did the hints help?"), "physics")[1:] == list("43215")


def test_steps_right_from_the_options_alone_are_no_fault_but_each_is_shown() -> None:
    picked = {"from_options": [True] * CLUE_TRIES, "options": ["x", "y", "z", "w"]}
    knew = [
        step(1, **picked, from_wording=[False], guess_reason="The others are silly."),
        step(2, **picked, from_wording=[True]),  # the money ran out here
        step(3, **picked | {"options": ["x", "4y"]}),
    ]
    gives = step(4, **picked, from_wording=[True] * CLUE_TRIES, wording_reason="The odd one.")
    missed = step(5, from_options=[False], options=["x", "y"])
    subject = result(walks=[a_walk("w", *knew, gives, missed)])

    found = findings(Results(run="r", budget=1, subjects=[subject]))
    assert [(f.cause, f.step) for f in found] == [("answerable_without_question", 4)]
    assert "with the subject's words hidden" in found[0].evidence
    assert "The odd one." in found[0].evidence
    part = part_of(report_on(subject), "Do the options give the answer away?")
    assert cells(part, "physics") == ["physics", "5", "4", "2", "1", "0.5"]
    assert "rule 7" in part and "can't tell" in part
    # Every one of them, with what a person needs to judge it.
    listed = [line for line in part.splitlines() if line.startswith("- ")]
    assert len(listed) == 3 and all("w (physics), step" in line for line in listed)
    assert "right: 'x'" in listed[0] and "wrong: 'y', 'z', 'w'" in listed[0]
    assert "The others are silly." in listed[0] and "it was missed" in listed[0]
    assert "not tried to the end" in listed[1]
    assert "numbers or symbols" in listed[2]


def test_a_hint_that_says_the_answer_is_reported_without_claiming_it_was_tried() -> None:
    told = step(
        from_options=[True] * CLUE_TRIES, from_wording=[False], options=["x", "y"], hint="It is x."
    )
    subject = result(walks=[a_walk("w", told)])
    [found] = findings(Results(run="r", budget=1, subjects=[subject]))
    assert found.cause == "hint_gives_away" and "It is x." in found.evidence
    assert "seeing the options and the hint" not in found.evidence


def test_steps_that_no_ability_fits_are_kept_as_a_question_about_the_list() -> None:
    gap = "review, skill_fit (3/5): No ability on the list fits step 2: it orders claims."
    text = report_on(result("history", [build("a", [gap]), build("b", [HINT])]))
    part = part_of(text, "Is an ability missing from the list?")
    assert "- a (history): No ability on the list fits step 2: it orders claims." in part
    assert "abilities.json" in part
    assert "Is an ability missing" not in report_on(result("history", [build("b", [HINT])]))


def test_kinds_of_step_are_compared_only_on_faults_any_kind_can_have() -> None:
    clue = {"from_options": [True] * CLUE_TRIES, "from_wording": [True] * CLUE_TRIES}
    number = {"kind": "number", "careful": [miss()] * 3, "same_wrong": True}
    steps = [step(n, **clue) for n in range(1, 11)] + [step(n, **number) for n in range(11, 13)]
    longest = "step 1: the right option is the longest by far (9 words against 2), which ..."
    second = "step 2: there is no explanation."
    text = report_on(
        result(
            "physics", [build(t, [longest, second]) for t in "abcdefghij"], [a_walk("w", *steps)]
        )
    )
    table = part_of(text, "Where the faults were, by kind of step")
    assert cells(table, "physics | choice")[2:] == ["0 of 10", "0 of 10", "10 of 10"]
    assert cells(table, "physics | number")[2:] == ["10 of 10", "2 of 2 (too few to compare)", "-"]


def test_a_walk_that_stopped_early_is_said_and_not_counted_as_clean() -> None:
    broken = a_walk("cart")
    broken.complete, broken.stopped = False, "the code broke: KeyError: 'x'"
    text = report_on(result(walks=[broken]))
    assert "- cart (physics): the code broke: KeyError: 'x'" in part_of(
        text, "Walks that stopped early"
    )
    assert "None, over" not in text and cells(text, "physics")[6] == "0"
    both = report_on(result(walks=[broken, a_walk("sled", step())]))
    assert "None, over 1 problem." in both and cells(both, "physics")[6] == "1"


def test_a_hint_that_failed_is_quoted_with_the_feedback() -> None:
    bad = step(
        prompt="word " * 100,
        belief="B " * 200,
        hint="Think of " + "energy " * 5,
        feedback="Force is not work.",
        planted=miss("70"),
        second=miss("71"),
    )
    (found,) = findings(Results(run="r", budget=1, subjects=[result(walks=[a_walk("w", bad)])]))
    assert found.cause == "hint_no_help"
    fix = part_of(report_on(*[result(n, walks=[a_walk("w", bad)]) for n in "pq"]), "Fix next")
    for seen in ("'70'", "'71'", 'The hint: "Think of energy', '"Force is not work."'):
        assert seen in fix, seen
    bad.kept = ["planted"]
    assert (
        "then gave it again"
        in findings(Results(run="r", budget=1, subjects=[result(walks=[a_walk("w", bad)])]))[
            0
        ].evidence
    )


def test_words_two_students_did_not_both_name_stay_an_opinion() -> None:
    said = [{"who": "careful", "words": "glider", "why": "What?"}]
    said += [{"who": "planted", "words": "net work", "why": "Which?"}]
    results = Results(
        run="r", budget=1, subjects=[result(walks=[a_walk("w", step(confusions=said))])]
    )
    assert findings(results) == []
    opinions = part_of(markdown(results), "AI opinion: confusing words and stopping")
    assert '"glider"' in opinions and '"net work"' in opinions


def test_a_mark_that_is_unfair_in_one_version_of_200_is_an_accident() -> None:
    row = {"problem": "a", "step": 2, "form": "2 figures", "result": "wrong", "example": "1.0"}
    for versions, causes in ((1, []), (9, []), (10, ["unfair_mark"]), (99, ["unfair_mark"])):
        subject = result(typing=[row | {"versions": versions, "of": 200}])
        found = findings(Results(run="r", budget=1, subjects=[subject]))
        assert [f.cause for f in found] == causes, versions


def test_a_clue_well_above_chance_is_something_to_fix() -> None:
    at = [[name, 1] for name in "abc"]
    lucky = {
        "shares most words with the hint": {"right": 9.0, "steps": 30, "chance": 0.28, "at": at}
    }
    clear = {
        "shares most words with the hint": {"right": 25.0, "steps": 50, "chance": 0.28, "at": at}
    }
    text = report_on(result(clues=lucky))
    assert "right 30% of the time" in text and "More than luck" not in text
    assert "No cause showed often enough" in text
    fix = part_of(report_on(result(clues=clear)), "Fix next")
    assert "shares most words with the hint" in fix and "3 problems" in fix and "rule 5" in fix


def test_an_answer_no_student_could_type_is_read_by_hand_first() -> None:
    stuck = step(careful=[], stuck=True, unreadable=["30 J", "30 J"])
    text = report_on(result(walks=[a_walk("cart", stuck)]))
    assert "typed 30 J, 30 J" in part_of(text, "Check these by hand first")


def test_an_empty_answer_is_read_by_hand_with_what_was_unclear() -> None:
    said = [{"who": "careful", "words": "some m/s", "why": "No speed is given."}]
    left = step(careful=[], blank=True, confusions=said)
    text = part_of(report_on(result(walks=[a_walk("cart", left)])), "Check these by hand first")
    assert "left the answer empty, twice" in text and "No speed is given." in text


def test_an_empty_answer_of_a_fresh_student_says_what_the_first_one_gave() -> None:
    left = step(careful=[{"given": "99", "correct": False}], slipped=2, empty=2)
    text = part_of(report_on(result(walks=[a_walk("cart", left)])), "Check these by hand first")
    assert "answered '99'" in text and "2 of 2 fresh ones left the answer empty, twice" in text


def test_a_sound_problem_that_was_blamed_shows_what_for() -> None:
    row = {"problem": "p", "spoiled": "nothing", "looked_for": "no fault", "found": False}
    row |= {"said": ["hint_gives_away (step 1)"], "evidence": ["step 1 (Which?): the hint"]}
    text = markdown(Results.model_validate({"run": "r", "budget": 1, "calibration": [row]}))
    assert "- p, step 1 (Which?): the hint" in text and "hint_gives_away (step 1)" in text


def test_money_spent_on_a_subject_that_is_not_in_the_report_is_said() -> None:
    results = Results(run="r", budget=1, spent=0.43, subjects=[result(build_cost=0.18)])
    assert "$0.25 of it went to subjects that are not in this report" in markdown(results)
    results.spent = 0.18
    assert "not in this report" not in markdown(results)


def test_a_calibration_counts_what_was_noticed_apart_from_what_was_left_alone() -> None:
    def row(spoiled: str, found: bool | None) -> dict:
        return {"problem": "p", "spoiled": spoiled, "looked_for": "l", "found": found}

    rows = [row("nothing", True), row("nothing", None), row("a", False), row("b", True)]
    text = markdown(Results.model_validate({"run": "r", "budget": 1, "calibration": rows}))
    assert "noticed 1 of 2" in text and "left 1 of 2" in text
    assert "could not be tested" in text and "| NO |" in text
