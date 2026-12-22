"""Checks for one AI student working through one problem (step T7k), against the real
server code: right and wrong are the real answer checker's, and what a step's record
means is decided by code, never by the AI."""

import pytest
from agent_fakes import HISTORY_SOURCE, ScriptedStudent
from ai_fakes import assert_strict, real_course, real_problem
from test_picture_problems import leaf_course, picture_problem, with_file
from test_pictures import PICTURE, PNG
from test_sources import history_course, letter_problem

from practice_engine import agent_prompts
from practice_engine.agent_student import CLUE_TRIES, StepWalk, Try, Walk, verdicts, walk
from practice_engine.ai import BudgetExceeded
from practice_engine.models import Problem, fill_problem


def cart_walk(profile: str = "shaky", problem: Problem | None = None, **behaviour):
    problem = problem or real_problem("push_cart")
    student = ScriptedStudent(problem, **behaviour)
    record = walk(student, real_course(), problem, profile, subject="physics", seed="s")
    return record, student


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
    assert choices and all("answerable_without_question" in verdicts(s) for s in choices)
    assert sum(part == "clues" for part, _ in student.pages) == CLUE_TRIES

    record, student = cart_walk(clue=lambda step, hint: hint)
    choices = [s for s in record.steps if s.kind == "choice"]
    assert all("hint_gives_away" in verdicts(s) for s in choices)
    # One wrong guess from the options settles it, so those are not asked three times.
    assert sum(part == "clues" for part, _ in student.pages) == 1 + CLUE_TRIES


def test_a_guess_from_options_never_sees_the_question() -> None:
    _, student = cart_walk()
    clues = [page for part, page in student.pages if part == "clues"]
    problem = fill_problem(real_problem("push_cart"), 1)
    assert clues and all(step.prompt not in page for page in clues for step in problem.steps)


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


def test_the_impatient_student_is_sent_less_not_told_to_be_worse() -> None:
    record, student = cart_walk("impatient", careful=lambda step, number: number == 1)
    parts = [part for part, _ in student.pages]
    assert "mistakes" not in parts
    assert record.profile == "impatient" and record.steps[0].planted is not None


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


def test_a_picture_is_seen_with_its_caption_and_never_its_description(tmp_path) -> None:
    course, problem = leaf_course(), picture_problem()
    student = ScriptedStudent(problem)
    real_ask, sent = student.ask, []

    def ask(role, system, user, schema, *, images=()):
        sent.append((system, list(images), user))
        return real_ask(role, system, user, schema, images=images)

    student.ask = ask
    record = walk(student, course, problem, "shaky", seed="s", folder=with_file(tmp_path))
    assert record.complete
    for system, images, page in sent:
        if system == agent_prompts.CLUES_SYSTEM:
            assert images == []  # the guesser has only the options
        else:
            assert images == [(PNG, "image/png")] and PICTURE["title"] in page
        assert PICTURE["shows"] not in page and PICTURE["alt"] not in page
