"""Checks for the trial rules on which problem comes next, one at a time (step T14):
selection.next_problem with one of the T14 switches in engine_ideas.py on."""

import hashlib
import random
from datetime import datetime, timedelta

import numpy as np
import pytest
from test_selection import KNOWN, NOW, answer, state, streak, tiny_course

from practice_engine.api import DEFAULT_COURSE
from practice_engine.engine_ideas import LIVE_IDEAS, EngineIdeas
from practice_engine.idea_trials import TRIAL_KINDS, lesson_policy
from practice_engine.mastery import new_mastery_state, update_mastery
from practice_engine.models import Course, load_course
from practice_engine.selection import Pick, next_problem, next_problems
from practice_engine.simulate import _seeds, run_student

OFF = EngineIdeas()
CAP = EngineIdeas(two_follow_ups_in_three=True)
SPREAD = EngineIdeas(no_missed_skill_twice=True)
WEAKEST = EngineIdeas(weakest_and_reviews=True)
TURNS = EngineIdeas(take_turns=True)
RULES = [CAP, SPREAD, WEAKEST, TURNS]

LESSON = {"c", "d"}
TAUGHT = {"a", "b", "c", "d"}


def small_course() -> Course:
    """Two lessons, {a, b} and then {c, d}, and a skill u taught after both. Six one-step
    problems on each skill, so nothing runs out."""
    return tiny_course(
        {skill: [] for skill in "abcdu"},
        [(f"p{skill}{n}", 1, [skill]) for skill in "abcdu" for n in range(1, 7)],
    )


def minutes_ago(minutes: float) -> datetime:
    return NOW - timedelta(minutes=minutes)


def pick_after(done: list[tuple[str, bool]], mastery: dict, ideas, before=(), **rest) -> Pick:
    """The next pick on lesson {c, d} after these one-step problems (id, right?), done a
    minute apart until now. `before` is older answers."""
    history = [
        *before,
        *(
            answer(problem_id, 1, right, minutes_ago(len(done) - n))
            for n, (problem_id, right) in enumerate(done)
        ),
    ]
    rest = {"taught": TAUGHT, **rest}
    pick = next_problem(small_course(), state(mastery), history, NOW, LESSON, ideas=ideas, **rest)
    assert pick is not None
    return pick


LOW = {"a": 0.3, "b": 0.2, "c": 0.4, "d": 0.5, "u": 0.1}

# Off: nothing changes


def test_the_rules_are_off_for_students():
    assert LIVE_IDEAS == OFF


def test_with_every_rule_off_a_lesson_gives_exactly_what_it_gave_before():
    # Written down from a run before the switches were added, on the physics course.
    course = load_course(DEFAULT_COURSE)
    seen = []
    for kind_number, make_student in enumerate(TRIAL_KINDS.values()):
        rng = np.random.default_rng(_seeds(11, kind_number, 0)[0])
        policy = lesson_policy(course, OFF)
        run = run_student(course, make_student(course, rng), policy, 200, NOW)
        seen.append((run.batches, run.steps_to_all_known, run.quit_at_step))
    assert (
        hashlib.sha256(repr(seen).encode()).hexdigest()
        == "fd1e5e1bbc45e87cb2209740aba1dfb92709bce8fc048039e6d6bc9aad892fe6"
    )


@pytest.mark.parametrize("ideas", RULES)
def test_batches_of_three_stay_as_they_are(ideas):
    history = [answer("pa1", 1, False, minutes_ago(9)), answer("pb1", 1, False, minutes_ago(5))]
    batches = [
        next_problems(small_course(), state(LOW), history, NOW, ideas=on) for on in (OFF, ideas)
    ]
    assert batches[0] == batches[1]


# Each rule


def test_after_two_problems_the_third_is_for_the_lesson():
    # a and b were missed, so a follow-up is waiting each time.
    one, two = [("pa1", False)], [("pa1", False), ("pb1", False)]
    three = [*two, ("pc1", True)]
    assert pick_after(one, LOW, CAP).is_follow_up
    third = pick_after(two, LOW, CAP)
    assert not third.is_follow_up and third.target_skill in LESSON
    assert pick_after(two, LOW, OFF).is_follow_up
    assert pick_after(three, LOW, CAP).is_follow_up


def test_the_skill_just_missed_waits_for_one_problem_if_another_missed_skill_is_waiting():
    done = [("pa1", False), ("pb1", False)]
    assert pick_after(done, LOW, OFF).target_skill == "b"  # the newest miss
    assert pick_after(done, LOW, SPREAD).target_skill == "a"
    # With no other missed skill it comes right back.
    assert pick_after([("pb1", False)], LOW, SPREAD).target_skill == "b"


def test_the_weakest_missed_skill_comes_back_first():
    done = [("pb1", False), ("pa1", False)]
    assert pick_after(done, LOW, OFF).target_skill == "a"
    found = pick_after(done, LOW, WEAKEST)
    assert (found.target_skill, found.rule) == ("b", "follow_up")
    assert "you missed step 1 of Problem pb1" in found.reason


@pytest.mark.parametrize("ideas", [WEAKEST, TURNS])
def test_every_fourth_problem_is_a_review_from_an_earlier_lesson(ideas):
    before = streak("pa1", NOW - timedelta(days=7))  # one problem, and a is mastered
    known = {**LOW, "a": KNOWN}
    done = [("pb1", False), ("pc1", False)]
    fourth = pick_after(done, known, ideas, before)
    assert (fourth.target_skill, fourth.rule) == ("a", "review")
    assert "you mastered Skill a 7 days ago" in fourth.reason
    assert pick_after(done, known, OFF, before).is_follow_up
    # One problem earlier or later it is not the turn of a review.
    assert pick_after(done[:1], known, ideas, before).rule != "review"
    assert pick_after([*done, ("pa2", True)], known, ideas, before).rule != "review"


@pytest.mark.parametrize("ideas", [WEAKEST, TURNS])
def test_a_missed_skill_is_a_follow_up_not_a_review(ideas):
    # b is partway and from an earlier lesson, but it waits for a follow-up already.
    done = [("pa1", True), ("pa2", True), ("pb1", False)]
    found = pick_after(done, {**LOW, "a": 0.9}, ideas)
    assert (found.target_skill, found.rule) != ("b", "partway")


def test_taking_turns_every_other_problem_is_not_a_follow_up():
    done = [("pa1", False), ("pb1", False), ("pa2", False), ("pb2", False), ("pa3", False)]
    turns = [pick_after(done[:n], LOW, TURNS) for n in (1, 2, 3, 4, 5)]
    assert [pick.is_follow_up for pick in turns] == [False, True, False, True, False]
    assert turns[0].target_skill in LESSON


# Promises every rule keeps


@pytest.mark.parametrize("ideas", RULES)
def test_a_skill_not_taught_yet_is_never_the_aim(ideas):
    # u came up inside an earlier problem and was missed, but no lesson has taught it.
    for done in ([("pu1", False)], [("pa1", True), ("pa2", True), ("pu1", False)]):
        assert pick_after(done, LOW, OFF).target_skill == "u"
        assert pick_after(done, LOW, ideas).target_skill in TAUGHT


@pytest.mark.parametrize("ideas", RULES)
def test_a_second_try_does_not_count_as_another_problem(ideas):
    first = [answer("pa1", 1, False, minutes_ago(9)), answer("pb1", 1, False, minutes_ago(5))]
    again = [
        first[0],
        answer("pa1", 1, True, minutes_ago(8), attempt=2),
        first[1],
        answer("pb1", 1, True, minutes_ago(4), attempt=2),
    ]
    random.Random(1).shuffle(again)  # the order they are read in does not matter
    picks = [
        next_problem(small_course(), state(LOW), history, NOW, LESSON, TAUGHT, ideas=ideas)
        for history in (first, again)
    ]
    assert picks[0] == picks[1]


@pytest.mark.parametrize("ideas", RULES)
def test_over_many_days_the_promises_hold(ideas):
    """Practice on the physics course with answers right 6 times in 10."""
    course = load_course(DEFAULT_COURSE)
    lessons = [lesson for unit in course.units for lesson in unit.lessons]
    of_skill = {problem.id: {step.skill for step in problem.steps} for problem in course.problems}
    prng = random.Random(3)
    student, history, follow_ups = new_mastery_state(course, "sam"), [], []
    now = NOW
    for number in range(150):
        place = min(number // 14, len(lessons) - 1)
        focus = set(lessons[place].skills)
        taught = {skill for lesson in lessons[: place + 1] for skill in lesson.skills}
        if number % 6 == 0:
            now = NOW + timedelta(days=number // 6)
        asked = (course, student, history, now, focus, taught)
        pick = next_problem(*asked, ideas=ideas)
        assert pick == next_problem(*asked, ideas=ideas)  # no luck in it
        today = {a.problem_id for a in history if a.answered_at > now - timedelta(hours=24)}
        if pick is None:
            # Done for today: no problem on the lesson is fresh.
            assert all(id in today for id, skills in of_skill.items() if skills & focus)
            follow_ups.append(False)
            continue
        assert pick.target_skill in taught
        assert pick.target_skill in of_skill[pick.problem_id]
        follow_ups.append(pick.is_follow_up)
        if pick.is_follow_up:
            missed = pick.missed_step
            assert any(
                (a.problem_id, a.step_position, a.correct)
                == (missed.problem_id, missed.step_position, False)
                for a in history
            )
        problem = next(p for p in course.problems if p.id == pick.problem_id)
        for position in range(1, len(problem.steps) + 1):
            now += timedelta(minutes=2)
            given = answer(pick.problem_id, position, prng.random() < 0.6, now)
            history = [*history, given]
            student = update_mastery(student, given, course)
    assert any(follow_ups)
