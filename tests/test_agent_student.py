"""Checks for one AI student working through one problem (step T7k), against the real
server code: right and wrong are the real answer checker's, and what a step's record
means is decided by code, never by the AI."""

from pathlib import Path

import pytest
from agent_fakes import HISTORY_SOURCE, ScriptedStudent
from ai_fakes import assert_strict, real_course, real_problem
from test_picture_problems import leaf_course, picture_problem, with_file
from test_pictures import PICTURE, PNG
from test_sources import history_course, letter_problem

from practice_engine import agent_prompts
from practice_engine.agent_student import (
    _NOTHING_TYPED,
    _QUOTE_WORDS,
    _READ_AGAIN,
    CLUE_TRIES,
    StepWalk,
    Try,
    Walk,
    _alike,
    _on_page,
    can_hide,
    hide_subject,
    verdicts,
    walk,
)
from practice_engine.ai import BudgetExceeded
from practice_engine.models import Problem, fill_problem


def cart_walk(profile: str = "shaky", problem: Problem | None = None, **behaviour):
    problem = problem or real_problem("push_cart")
    student = ScriptedStudent(problem, **behaviour)
    record = walk(student, real_course(), problem, profile, subject="physics", seed="s")
    return record, student


SKIPPED = "It was painted red last summer."


def wordy_cart() -> Problem:
    """The cart problem with a sentence that a student who skims would skip."""
    problem = real_problem("push_cart")
    problem.prompt = f"{SKIPPED} {problem.prompt}"
    return problem


def test_every_schema_fits_the_strict_rules() -> None:
    assert_strict(agent_prompts.mistakes_schema())
    assert_strict(agent_prompts.clues_schema())


def test_a_sound_problem_raises_nothing_and_its_hints_work() -> None:
    record, _ = cart_walk()
    assert record.complete and record.variant is not None
    assert len(record.steps) == len(real_problem("push_cart").steps)
    for step in record.steps:
        assert verdicts(step) == ["hint_worked"], step
        assert [t.correct for t in step.careful] == [True]
        assert step.planted.correct is False and step.second.correct is True
        assert step.twin.correct is False


def test_the_student_never_sees_what_the_page_has_not_shown() -> None:
    """Every page of every problem of the physics course, with a student who misses
    every first try, so every hint and answer comes up."""
    for problem in real_course().problems:
        record, student = cart_walk(problem=problem, careful=lambda step, number: False)
        filled = fill_problem(problem, record.variant)
        for part, page in student.pages:
            if part == "clues":
                continue
            on = page.rsplit("\nStep ", 1)[-1] if part != "mistakes" else ""
            current = int(on.split(" ")[0]) if on else 0
            missed = "Not quite." in page
            for number, step in enumerate(filled.steps, start=1):
                where = (problem.id, part, current, number)
                if number > current or (number == current and not missed):
                    assert f"Hint: {step.hint}" not in page, where
                    assert step.explanation is None or step.explanation not in page, where
                if part != "mistakes" and number > current:
                    assert step.prompt not in page, where


def test_a_wrong_stored_answer_shows_as_three_careful_students_who_agree() -> None:
    problem = real_problem("push_cart")
    record, _ = cart_walk(problem=problem, careful=lambda step, number: step != 3)
    third = record.steps[2]
    assert [t.correct for t in third.careful] == [False] * 3 and third.same_wrong
    assert "unfair_or_wrong_key" in verdicts(third)
    # The planted student missing it too says nothing about the hint: the step is suspect.
    assert "hint_no_help" not in verdicts(third)
    assert third.stored  # kept for the report, never sent to a student


def test_one_slip_of_a_careful_student_is_not_a_fault() -> None:
    record, _ = cart_walk(careful=lambda step, number: number > 1)
    assert all(len(step.careful) == 3 for step in record.steps)
    assert all(verdicts(step) == ["hint_worked"] for step in record.steps)


def test_a_hint_that_changes_nobodys_mind_did_not_help() -> None:
    record, _ = cart_walk(second=lambda step, hint: False)
    assert all(verdicts(step) == ["hint_no_help"] for step in record.steps)
    assert all(step.twin is None for step in record.steps)  # nothing to compare: not asked


def test_a_student_who_would_get_it_without_the_hint_did_not_need_it() -> None:
    record, _ = cart_walk(second=lambda step, hint: True)
    assert all(verdicts(step) == ["hint_not_needed"] for step in record.steps)


def test_a_right_second_try_with_no_words_from_the_page_does_not_count() -> None:
    made_up = {"changed_by": "words that are nowhere on this page"}
    record, _ = cart_walk(says=lambda part, step: made_up if part == "second" else {})
    assert all(verdicts(step) == ["knew_it_anyway"] for step in record.steps)
    assert all(step.twin is None for step in record.steps)


def test_a_mistake_that_still_gives_the_right_answer_is_kept() -> None:
    record, _ = cart_walk(planted=lambda step: step == 1)
    assert verdicts(record.steps[0]) == ["right_for_the_wrong_reason"]


def test_options_that_give_the_answer_away_are_told_from_hints_that_do() -> None:
    record, student = cart_walk(clue=lambda step, hint: True)
    choices = [s for s in record.steps if s.kind == "choice"]
    assert "answerable_without_question" in verdicts(choices[0])
    assert all("hint_gives_away" not in verdicts(s) for s in choices)
    # One call about all of them, then each on its own.
    assert sum(part == "clues" for part, _ in student.pages) == 1 + CLUE_TRIES * len(choices)

    record, student = cart_walk(clue=lambda step, hint: hint)
    choices = [s for s in record.steps if s.kind == "choice"]
    # These hints name no option, so an AI that picks it right may just know physics.
    assert all("hint_guessed" in verdicts(s) for s in choices)
    assert all("hint_gives_away" not in verdicts(s) for s in choices)
    # One wrong guess from the options settles it, so those are not asked three times.
    assert sum(part == "clues" for part, _ in student.pages) == 2 + CLUE_TRIES * len(choices)


def test_a_guess_from_options_never_sees_the_question() -> None:
    _, student = cart_walk()
    clues = [page for part, page in student.pages if part == "clues"]
    problem = fill_problem(real_problem("push_cart"), 1)
    assert clues and all(step.prompt not in page for page in clues for step in problem.steps)


# Right from the options alone: the wording, or an AI that knows the subject? (2026-12-22)


def test_hidden_options_keep_their_form_and_lose_their_subject() -> None:
    options = [
        "Early support settles it if the king agrees.",
        "Early support does not settle it, because the king never asked.",
        "P = 2mv/3 only",
        "K = ½mv² or 5² or v₀",
    ]
    assert hide_subject(options) == [
        "W1 W2 W3 it if the W4 W5.",
        "W1 W2 does not W6 it, because the W4 never W7.",
        "W8 = 2W9/3 only",
        "W10 = ½W9² or 5² or W11₀",
    ]


def test_options_made_of_numbers_or_symbols_cannot_be_tried_hidden() -> None:
    # Hidden, "4x + 12" is still "4W1 + 12": who knows the algebra still picks it.
    assert can_hide(["The kinetic-energy loss is zero.", "It is elastic."])
    for option in ("4x + 12", "mg/k", "½mv", "x ≤ y", "The factor 4 was added."):
        assert not can_hide([option, "Some words."]), option
    record, student = cart_walk(clue=lambda step, hint: True, wording=lambda step: True)
    last = record.steps[4]
    assert not can_hide(last.options) and last.from_wording == []
    assert "right_from_options" in verdicts(last)
    assert all("Step 5" not in page for part, page in student.pages if part == "wording")


def test_an_ai_that_needs_the_subjects_words_did_not_go_by_the_wording() -> None:
    crate = real_problem("drag_crate")
    record, student = cart_walk(
        problem=crate, clue=lambda step, hint: True, wording=lambda step: False
    )
    choices = [s for s in record.steps if s.kind == "choice"]
    assert choices and all(s.from_wording == [False] for s in choices)
    assert all("right_from_options" in verdicts(s) for s in choices)
    assert all("answerable_without_question" not in verdicts(s) for s in choices)
    # One call about all of them, and no more once each has missed.
    assert sum(part == "wording" for part, _ in student.pages) == 1


def test_a_step_still_right_with_its_subject_hidden_gives_itself_away() -> None:
    crate = real_problem("drag_crate")
    record, student = cart_walk(
        problem=crate, clue=lambda step, hint: True, wording=lambda step: step == 1
    )
    first, last = record.steps[0], record.steps[3]
    assert first.from_wording == [True] * CLUE_TRIES
    assert "answerable_without_question" in verdicts(first)
    assert last.from_wording == [False] and "right_from_options" in verdicts(last)
    pages = [page for part, page in student.pages if part == "wording"]
    assert len(pages) == CLUE_TRIES and "Step 4" in pages[0] and "Step 4" not in pages[1]
    # Never the question, and never the options' own words.
    filled = fill_problem(crate, record.variant)
    for step in filled.steps:
        assert all(step.prompt not in page for page in pages)
        assert all(option not in page for page in pages for option in step.options or [])


def test_a_step_the_guesser_missed_costs_no_call_about_its_wording() -> None:
    record, student = cart_walk()
    assert all(step.from_wording == [] for step in record.steps)
    assert not any(part == "wording" for part, _ in student.pages)


def test_the_wording_is_blamed_only_after_every_try() -> None:
    # A run can stop for money between the tries, and older records have none of them.
    step = {"step": 1, "kind": "choice", "skill_name": "s", "prompt": "p", "stored": "x"}
    for tries in ([], [True], [True] * (CLUE_TRIES - 1), [True, False]):
        record = StepWalk(**step, from_options=[True] * CLUE_TRIES, from_wording=tries)
        assert verdicts(record) == ["right_from_options"], tries
    record.from_wording = [True] * CLUE_TRIES
    assert verdicts(record) == ["answerable_without_question"]


def test_a_budget_stop_between_the_hidden_tries_blames_nothing() -> None:
    problem = real_problem("push_cart")
    student = ScriptedStudent(problem, clue=lambda step, hint: True)
    real_ask, hidden = student.ask, []

    def ask(role, system, user, schema, **kwargs):
        if agent_prompts.HIDDEN_NOTE in user:
            hidden.append(1)
            if len(hidden) > 1:
                raise BudgetExceeded("The budget is used up.")
        return real_ask(role, system, user, schema, **kwargs)

    student.ask = ask
    record = Walk.empty("physics", problem, "shaky")
    with pytest.raises(BudgetExceeded):
        walk(student, real_course(), problem, "shaky", subject="physics", seed="s", into=record)
    first = record.steps[0]
    assert first.from_wording == [True]
    assert "right_from_options" in verdicts(first)
    assert "answerable_without_question" not in verdicts(first)


def test_a_hint_that_says_the_answer_is_seen_even_when_the_options_were_enough() -> None:
    # The guesser is not asked with the hint there, so the hint's words are counted.
    problem = real_problem("push_cart")
    problem.steps[0].hint = f"The right one is: {problem.steps[0].answer}"
    record, _ = cart_walk(problem=problem, clue=lambda step, hint: True, wording=lambda step: False)
    assert record.steps[0].from_hint == []
    assert {"right_from_options", "hint_gives_away"} <= set(verdicts(record.steps[0]))
    assert "hint_gives_away" not in verdicts(record.steps[4])


def test_confusing_words_must_be_on_the_page_and_two_students_must_say_so() -> None:
    def says(part, step):
        if step == 1 and part in ("careful", "second"):
            return {"confusing_words": "Which principle", "confusion": "Which kind?"}
        if step == 2 and part == "careful":
            return {"confusing_words": "not on the page at all", "confusion": "Hm."}
        return {}

    record, _ = cart_walk(says=says)
    assert "confusing_words" in verdicts(record.steps[0])
    assert record.steps[1].confusions == []
    assert "confusing_words" not in verdicts(record.steps[1])


def test_an_answer_that_cannot_be_read_is_asked_again_like_on_the_page() -> None:
    sent = []

    def says(part, step):
        if part == "careful" and step == 4 and len(sent) < 1:
            sent.append(1)
            return {"answer": "30 J"}
        return {}

    record, student = cart_walk(says=says)
    asked_again = [p for part, p in student.pages if "could not be read as a number" in p]
    assert len(asked_again) == 1
    assert record.steps[3].unreadable == ["30 J"] and record.steps[3].careful[0].correct


def test_a_student_stuck_on_typing_ends_the_walk_and_says_so() -> None:
    def says(part, step):
        return {"answer": "30 J"} if part == "careful" and step == 4 else {}

    record, _ = cart_walk(says=says)
    assert not record.complete and "could not be read" in record.stopped
    assert verdicts(record.steps[3]) == ["stuck_typing"]


def test_a_student_who_leaves_the_box_empty_is_not_a_typing_slip() -> None:
    # A real run (2026-12-22): a needed number was missing, the student typed nothing
    # twice, and the report said "what the student typed could not be read, twice (, )".
    def says(part, step):
        empty = {"answer": " ", "confusing_words": "a level track", "confusion": "No speed given."}
        return empty if part == "careful" and step == 4 else {}

    record, student = cart_walk(says=says)
    fourth = record.steps[3]
    assert not record.complete and fourth.blank and not fourth.stuck
    assert "left the answer empty, twice" in record.stopped
    assert "No speed given." in record.stopped and "could not be read" not in record.stopped
    assert verdicts(fourth) == ["no_answer"] and fourth.unreadable == []
    # The page's own words for an empty box, not the ones for a typing slip.
    assert student.pages[-1][1].endswith("Type a number first.")


def test_one_empty_answer_is_asked_again_and_forgotten() -> None:
    sent = []

    def says(part, step):
        if part == "careful" and step == 4 and not sent:
            sent.append(1)
            return {"answer": ""}
        return {}

    record, _ = cart_walk(says=says)
    assert record.complete and record.steps[3].careful[0].correct
    assert "no_answer" not in verdicts(record.steps[3])


def one_by_one(*answers: str):
    """`says` for careful students who type these at step 4, in turn, then answer."""
    left = list(answers)

    def says(part, step):
        return {"answer": left.pop(0)} if part == "careful" and step == 4 and left else {}

    return says


def test_fresh_students_who_leave_the_box_empty_show_that_something_is_missing() -> None:
    # Found in review (2026-12-22): the first careful student guessed at a missing number,
    # both fresh ones typed nothing, and the only thing said was that the hint worked.
    record, _ = cart_walk(says=one_by_one("99", "", "", "", ""))
    fourth = record.steps[3]
    assert record.complete and fourth.empty == 2 and fourth.slipped == 2 and not fourth.blank
    assert verdicts(fourth) == ["no_answer"]  # nothing about the hint of such a step

    record, _ = cart_walk(says=one_by_one("99", "", ""))  # wrong, empty, right
    assert record.steps[3].empty == 1 and verdicts(record.steps[3]) == ["no_answer"]


def test_fresh_students_whose_typing_cannot_be_read_are_not_forgotten() -> None:
    record, _ = cart_walk(says=one_by_one("99", "30 J", "30 J", "30 J", "30 J"))
    assert record.steps[3].empty == 0 and verdicts(record.steps[3]) == ["stuck_typing"]

    record, _ = cart_walk(says=one_by_one("99", "30 J", "30 J"))  # one slip, one right
    assert verdicts(record.steps[3]) == ["hint_worked"]


def test_nothing_typed_and_then_a_unit_is_still_a_typing_slip() -> None:
    given = iter(["", "30 J"])

    def says(part, step):
        return {"answer": next(given)} if part == "careful" and step == 4 else {}

    record, _ = cart_walk(says=says)
    assert verdicts(record.steps[3]) == ["stuck_typing"]
    assert "(30 J, nothing typed)" in record.stopped


def test_the_page_and_the_ai_student_get_the_same_words_about_a_typed_number() -> None:
    page = (Path(agent_prompts.__file__).parent / "page" / "page.js").read_text(encoding="utf-8")
    assert _READ_AGAIN["number"] in page
    assert all(words in page for words in _NOTHING_TYPED.values())


def test_the_guesser_says_why_and_the_reason_changes_no_verdict() -> None:
    record, student = cart_walk()
    asked = agent_prompts.clues_schema()["properties"]["answers"]["items"]["properties"]
    assert list(asked) == ["step", "answer", "why"]  # the pick comes before the reason
    assert all(step.guess_reason == "" for step in record.steps)

    student = ScriptedStudent(real_problem("push_cart"), clue=lambda step, hint: True)
    real_ask = student.ask

    def ask(role, system, user, schema, *, images=()):
        reply = real_ask(role, system, user, schema, images=images)
        for entry in reply.get("answers", []):
            entry["why"] = "I knew it."
        return reply

    student.ask = ask
    record = walk(student, real_course(), real_problem("push_cart"), "shaky", seed="s")
    first = record.steps[0]
    assert first.guess_reason == "I knew it."
    assert "answerable_without_question" in verdicts(first)


def test_the_impatient_student_is_sent_less_not_told_to_be_worse() -> None:
    problem = wordy_cart()
    record, student = cart_walk("impatient", problem, skimming=lambda step: False)
    parts = [part for part, _ in student.pages]
    assert "mistakes" not in parts
    skimmed = [page for part, page in student.pages if part == "careful" and SKIPPED not in page]
    assert len(skimmed) == len(problem.steps)
    assert all(step.planted.correct is False for step in record.steps)
    assert all(verdicts(step) == ["hint_worked"] for step in record.steps)


def test_an_impatient_student_who_is_right_is_no_fault_of_the_problem() -> None:
    record, _ = cart_walk("impatient", wordy_cart())
    assert record.complete
    assert [verdicts(step) for step in record.steps] == [[]] * len(record.steps)
    assert all(step.planted is None and step.belief == "" for step in record.steps)


def test_with_nothing_to_skip_the_impatient_student_is_not_paid_for() -> None:
    problem = real_problem("push_cart")
    problem.prompt = problem.prompt.replace(". ", ", and ")  # one sentence: nothing to skip
    record, student = cart_walk("impatient", problem)
    careful = [page for part, page in student.pages if part == "careful"]
    assert len(careful) == len(record.steps)  # only the careful student's own


def test_a_problem_with_a_source_shows_it_and_never_its_record() -> None:
    course = history_course(sources=[HISTORY_SOURCE], problems=[])
    problem = Problem.model_validate(letter_problem(source="harbor_petition"))
    student = ScriptedStudent(problem)
    record = walk(student, course, problem, "misreader", subject="history", seed="s")
    assert record.complete and [s.kind for s in record.steps] == ["choice", "order"]
    careful = [page for part, page in student.pages if part == "careful"]
    assert all("We do not ask to be free of every tax" in page for page in careful)
    assert all("example.org" not in page for page in careful)


def test_running_out_of_money_keeps_the_steps_already_walked() -> None:
    problem = real_problem("push_cart")
    student = ScriptedStudent(problem)
    real_ask, asked = student.ask, []

    def ask(*args, **kwargs):
        asked.append(1)
        if len(asked) > 2:
            raise BudgetExceeded("The budget is used up.")
        return real_ask(*args, **kwargs)

    student.ask = ask
    record = Walk.empty("physics", problem, "shaky")
    with pytest.raises(BudgetExceeded):
        walk(student, real_course(), problem, "shaky", subject="physics", seed="s", into=record)
    assert not record.complete and [t.correct for t in record.steps[1].careful] == [True]


def test_the_same_seed_opens_the_same_version_and_order() -> None:
    first, one = cart_walk()
    second, two = cart_walk()
    assert first == second and one.pages == two.pages


def test_a_step_nobody_reached_has_no_verdict() -> None:
    step = StepWalk(step=1, kind="choice", skill_name="s", prompt="p", stored="x")
    assert verdicts(step) == []
    step.careful = [Try(given="a", correct=False), Try(given="a", correct=False)]
    assert verdicts(step) == []  # cut off before the third: not enough to say


def test_a_mistake_with_no_belief_is_still_acted_out_not_solved() -> None:
    problem = real_problem("push_cart")
    student = ScriptedStudent(problem)
    real_ask = student.ask

    def ask(role, system, user, schema, *, images=()):
        reply = real_ask(role, system, user, schema, images=images)
        if system == agent_prompts.MISTAKES_SYSTEM:
            for entry in reply["steps"]:
                entry["belief"] = ""
        return reply

    student.ask = ask
    walk(student, real_course(), problem, "shaky", subject="physics", seed="s")
    second = [page for part, page in student.pages if part == "second"]
    assert second and all("The student believed: " in page for page in second)


def test_the_hintless_replay_has_no_say_on_the_page() -> None:
    # It is the planted student again with a line missing, not another student.
    says = {"confusing_words": "Which principle", "confusion": "?", "would_stop": True}
    record, _ = cart_walk(says=lambda part, step: says if part == "second" else {})
    first = record.steps[0]
    assert first.twin is not None
    assert {c.who for c in first.confusions} == {"planted"} and len(first.stops) == 1


@pytest.mark.parametrize("profile", ["shaky", "impatient"])
def test_a_picture_is_seen_with_its_caption_and_never_its_description(tmp_path, profile) -> None:
    course, problem = leaf_course(), picture_problem()
    problem.prompt = "It was cut open. " + problem.prompt  # something to skip
    student = ScriptedStudent(problem)
    real_ask, sent = student.ask, []

    def ask(role, system, user, schema, *, images=()):
        sent.append((system, list(images), user))
        return real_ask(role, system, user, schema, images=images)

    student.ask = ask
    record = walk(student, course, problem, profile, seed="s", folder=with_file(tmp_path))
    assert record.complete
    assert profile == "shaky" or any("It was cut open." not in page for _, _, page in sent)
    for system, images, page in sent:
        if system == agent_prompts.CLUES_SYSTEM:
            assert images == []  # the guesser has only the options
        else:
            assert images == [(PNG, "image/png")] and PICTURE["title"] in page
        assert PICTURE["shows"] not in page and PICTURE["alt"] not in page


def test_a_hint_that_says_the_answer_gives_it_away_and_one_shared_word_does_not() -> None:
    options = ["The bullet's kinetic energy is lost", "Momentum is lost", "Nothing is lost"]
    guessed = {"from_options": [False], "from_hint": [True] * CLUE_TRIES}
    base = {"step": 1, "kind": "choice", "skill_name": "s", "prompt": "p", "options": options}
    base |= {"stored": options[0]} | guessed

    def said(hint: str) -> list[str]:
        return verdicts(StepWalk(**base, hint=hint))

    assert said("It is: the bullet's kinetic energy is lost.") == ["hint_gives_away"]
    assert said("Where does the kinetic part of the bullet go?") == ["hint_gives_away"]
    assert said("Think of its energy.") == ["hint_guessed"]
    # A hint that names every option gives nothing away.
    names_all = StepWalk(
        **base | {"options": ["red", "blue"], "stored": "red"}, hint="Is it red or blue?"
    )
    assert verdicts(names_all) == ["hint_guessed"]


def test_a_guess_that_counts_is_made_with_one_steps_options_and_hint_only() -> None:
    problem = real_problem("push_cart")
    choices = [n for n, s in enumerate(problem.steps, start=1) if s.kind == "choice"]
    assert len(choices) >= 2
    # It is right only when it can see another step's hint: never from its own.
    student = ScriptedStudent(problem, clue=lambda step, hint: True)
    real_ask = student.ask

    def ask(role, system, user, schema, *, images=()):
        reply = real_ask(role, system, user, schema, images=images)
        if system == agent_prompts.CLUES_SYSTEM and user.count("Hint: ") < 2:
            for entry in reply["answers"]:
                entry["answer"] = "nothing"
        return reply

    student.ask = ask
    record = walk(student, real_course(), problem, "shaky", subject="physics", seed="s")
    for number in choices:
        step = record.steps[number - 1]
        assert "hint_guessed" not in verdicts(step) and "hint_gives_away" not in verdicts(step)
        assert step.from_hint == [False]


def test_the_same_answer_again_is_refused_like_on_the_page() -> None:
    def careful(step, number):
        return step != 4

    record, student = cart_walk(careful=careful, says=again_at_4(times=1))
    reminded = [page for _, page in student.pages if "That is your first answer." in page]
    assert len(reminded) == 1 and "Your answer box still holds: 1" in reminded[0]
    assert record.steps[3].careful_second.correct and "careful" not in record.steps[3].kept
    assert not record.steps[3].unreadable

    record, _ = cart_walk(careful=careful, says=again_at_4(times=2))
    fourth = record.steps[3]
    assert record.complete and "careful" in fourth.kept and not fourth.careful_second.correct
    assert "stuck_typing" not in verdicts(fourth)


def again_at_4(times: int):
    """The careful student types 1 at step 4, and 1 again for so many second tries."""
    left = [times]

    def says(part, step):
        return {"answer": "1"} if part == "careful" and step == 4 and next_one() else {}

    def next_one() -> bool:
        asked.append(1)
        if len(asked) <= 3:  # the first tries of the three careful students
            return True
        left[0] -= 1
        return left[0] >= 0

    asked: list[int] = []
    return says


def test_a_student_who_keeps_its_belief_is_not_pressed_to_change_it() -> None:
    record, student = cart_walk(second=lambda step, hint: False)
    assert not [page for _, page in student.pages if "That is your first answer." in page]
    typed = [step for step in record.steps if step.kind == "number"]
    assert typed and all("planted" in step.kept for step in typed)
    assert all(verdicts(step) == ["hint_no_help"] for step in record.steps)


def slips(at: list[int]):
    """The careful tries at step 4, by number, that type a unit (each asked twice)."""
    asked = []

    def says(part, step):
        if part != "careful" or step != 4:
            return {}
        asked.append(1)
        return {"answer": "30 J"} if len(asked) in at else {}

    return says


def test_a_fresh_students_typing_slip_does_not_end_the_walk() -> None:
    record, student = cart_walk(
        careful=lambda step, number: step != 4, says=slips(at=[2, 3])
    )  # call 1: the first student misses; 2 and 3: the second one types a unit, twice
    fourth = record.steps[3]
    assert record.complete and not fourth.stuck and fourth.slipped == 1
    assert fourth.unreadable == ["30 J", "30 J"]
    # Two careful students still missed it, so the step stays suspect.
    assert "stuck_typing" not in verdicts(fourth) and "unclear" in verdicts(fourth)
    assert any("Your answer box still holds: 30 J" in page for _, page in student.pages)


def test_two_students_must_be_unsure_of_the_same_words() -> None:
    def seen(*words: str) -> list[str]:
        said = [{"who": f"careful-{n}", "words": w, "why": ""} for n, w in enumerate(words)]
        base = {"step": 1, "kind": "choice", "skill_name": "s", "prompt": "p", "stored": "x"}
        return verdicts(StepWalk(**base, confusions=said))

    assert seen("glider", "net work") == []
    assert seen("net work", "the net work done") == ["confusing_words"]
    assert seen("find the net work done", "the net work, in joules") == ["confusing_words"]
    assert seen("a big red glider", "one big red balloon") == []  # two words in a row only


def test_the_record_keeps_the_hint_options_and_feedback_as_shown() -> None:
    record, _ = cart_walk()
    problem = fill_problem(real_problem("push_cart"), record.variant)
    for step, real in zip(record.steps, problem.steps, strict=True):
        assert step.hint == real.hint and sorted(step.options) == sorted(real.options or [])
        if real.kind == "choice":
            assert step.feedback == real.feedback[step.planted.given]


@pytest.mark.parametrize(
    ("one", "other", "same"),
    [
        ("100", "100.9", True),
        ("100", "102", False),
        ("-5", "5", False),
        ("1,000", "1005", True),
        ("15/2", "7.5", True),
        ("1.2 x 10^3", "1200", True),
    ],
)
def test_number_answers_within_one_percent_are_the_same(one, other, same) -> None:
    step = real_problem("push_cart").steps[3]
    assert step.kind == "number" and _alike(step, one, other) is same


def test_careful_students_who_miss_it_differently_make_it_unclear() -> None:
    base = {"step": 1, "kind": "number", "skill_name": "s", "prompt": "p", "stored": "x"}
    wrong, right = Try(given="1", correct=False), Try(given="2", correct=True)
    assert verdicts(StepWalk(**base, careful=[wrong] * 3)) == ["unclear"]
    assert verdicts(StepWalk(**base, careful=[wrong] * 3, same_wrong=True)) == [
        "unfair_or_wrong_key"
    ]
    assert verdicts(StepWalk(**base, careful=[wrong, wrong, right])) == ["unclear"]
    assert verdicts(StepWalk(**base, careful=[wrong, right, right])) == []


def test_two_quoted_words_are_too_few_to_have_changed_a_mind() -> None:
    page = "Not quite. Read the hint below."
    assert _on_page("the hint below", page, _QUOTE_WORDS)
    assert not _on_page("hint below", page, _QUOTE_WORDS)
