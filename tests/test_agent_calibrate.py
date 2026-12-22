"""Checks for testing the test (step T7k): problems spoiled on purpose must be noticed,
and sound ones left alone."""

import json

import pytest
from agent_fakes import ScriptedStudent
from ai_fakes import real_course, real_problem
from plain_course import REAL_COURSE

from practice_engine import agent_test
from practice_engine.agent_calibrate import (
    SPOILS,
    calibrate,
    empty_hints,
    missing_number,
    telling_hint,
    wrong_key,
)
from practice_engine.agent_student import walk
from practice_engine.ai import BudgetExceeded, FakeAI
from practice_engine.models import fill_problem, validate_course


@pytest.mark.parametrize("spoil", SPOILS, ids=lambda spoil: spoil.make.__name__)
def test_a_spoiled_problem_can_still_be_opened_on_the_page(spoil) -> None:
    course, spoiled = real_course(), 0
    for problem in course.problems:
        broken = spoil.make(problem)
        if broken is None:
            continue
        spoiled += 1
        assert broken != problem
        course.problems = [broken]
        assert validate_course(course, growing=True) == [], problem.id
    assert spoiled >= 3


def test_each_way_of_breaking_a_problem_does_what_it_says() -> None:
    cart = real_problem("push_cart")
    assert wrong_key(cart).steps[0].answer != cart.steps[0].answer
    assert cart.steps[0].answer in telling_hint(cart).steps[0].hint
    assert len({step.hint for step in empty_hints(cart).steps}) == 1
    left_out = missing_number(real_problem("timed_push"))
    assert "some" in fill_problem(left_out, 1).prompt


def honest(problem, sound):
    """A careful student who knows the course: it goes by the sound problem's answers,
    follows a hint only if the hint says something, and misses a step that needs the
    number left out."""
    student = ScriptedStudent(problem)
    changed = [a.answer != b.answer for a, b in zip(problem.steps, sound.steps, strict=True)]
    left_out = problem.prompt != sound.prompt
    empty = problem.steps[-1].hint.startswith("Think about this step again")
    student.careful = lambda step, number: (
        not (changed[step - 1] or (left_out and problem.steps[step - 1].kind == "number"))
    )
    student.second = lambda step, hint: hint and not empty
    student.clue = lambda step, hint: hint and "The right one is" in problem.steps[step - 1].hint
    return student


def rows(play) -> list:
    course = real_course()
    sound = {p.id: p for p in course.problems}

    def walk_one(problem, profile):
        student = play(problem, sound[problem.id.removesuffix("_spoiled")])
        return walk(student, course, problem, profile, seed="s")

    return list(calibrate(course.problems, walk_one))


def test_good_students_notice_every_break_and_blame_no_sound_problem() -> None:
    found = rows(honest)
    assert len(found) == 2 * len(SPOILS)
    assert all(row.found for row in found), [r for r in found if not r.found]


def test_students_who_notice_nothing_fail_the_calibration() -> None:
    found = rows(lambda problem, sound: ScriptedStudent(problem))
    missed = {row.spoiled for row in found if not row.found}
    assert {"a wrong stored answer", "a hint that tells the answer"} <= missed


def test_the_command_puts_it_first_and_keeps_it_out_of_the_failures(tmp_path, monkeypatch) -> None:
    data, out = tmp_path / "data", tmp_path / "out"
    (data / "physics").mkdir(parents=True)
    (data / "physics" / "course.json").write_text(REAL_COURSE.read_text(encoding="utf-8"))
    sound = {p.id: p for p in real_course().problems}

    def play(ai, course, problem, profile, **options):
        student = honest(problem, sound[problem.id.removesuffix("_spoiled")])
        return walk(student, course, problem, profile, **options)

    monkeypatch.setattr(agent_test, "walk", play)
    args = ["--course", "physics", "--calibrate", "--run", "c", "--out", str(out)]
    assert agent_test.main(args, FakeAI({}), data) == 0

    report = json.loads((out / "c" / "report-calibration.json").read_text())
    assert all(row["found"] for row in report["results"]["calibration"])
    assert not [f for f in report["findings"] if f["source"] == "student"]
    text = (out / "c" / "report-calibration.md").read_text()
    assert "Can the test itself be trusted?" in text and "8 of 8" in text


def test_a_calibration_cut_off_keeps_its_rows_and_no_spoiled_problem(tmp_path, monkeypatch) -> None:
    data, out = tmp_path / "data", tmp_path / "out"
    (data / "physics").mkdir(parents=True)
    (data / "physics" / "course.json").write_text(REAL_COURSE.read_text(encoding="utf-8"))
    sound = {p.id: p for p in real_course().problems}
    walked = []

    def play(ai, course, problem, profile, **options):
        walked.append(problem.id)
        if len(walked) > 3:
            raise BudgetExceeded("The budget is used up.")
        student = honest(problem, sound[problem.id.removesuffix("_spoiled")])
        return walk(student, course, problem, profile, **options)

    monkeypatch.setattr(agent_test, "walk", play)
    args = ["--course", "physics", "--calibrate", "--run", "c", "--out", str(out)]
    agent_test.main(args, FakeAI({}), data)

    results = json.loads((out / "c" / "report-calibration.json").read_text())["results"]
    assert len(results["calibration"]) == 2  # the pair that was finished
    assert results["subjects"][0]["walks"] == [] and results["subjects"][0]["stopped"]
