"""Checks for taking turns, the trial rule on which problem comes next when practicing one
problem at a time (step T14): selection.next_problem with take_turns on."""

import hashlib
import random
from datetime import datetime, timedelta

import numpy as np
from test_selection import KNOWN, NOW, answer, state, streak, tiny_course

from practice_engine.api import DEFAULT_COURSE
from practice_engine.engine_ideas import LIVE_IDEAS, EngineIdeas
from practice_engine.idea_trials import TRIAL_KINDS, lesson_policy
from practice_engine.mastery import new_mastery_state, update_mastery
from practice_engine.models import Course, load_course
from practice_engine.selection import Pick, _problems_done, next_problem, next_problems
from practice_engine.simulate import _seeds, run_student

OFF = EngineIdeas()
TURNS = EngineIdeas(take_turns=True)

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


def test_taking_turns_is_off_for_students():
    assert not LIVE_IDEAS.take_turns


def test_with_it_off_a_lesson_gives_exactly_what_it_gave_before():
    # Written down from a run with every switch off, on the physics course: before the
    # switches were added, and again on 2026-12-23, when T15 changed how a miss clears.
    course = load_course(DEFAULT_COURSE)
    seen = []
    for kind_number, make_student in enumerate(TRIAL_KINDS.values()):
        rng = np.random.default_rng(_seeds(11, kind_number, 0)[0])
        policy = lesson_policy(course, OFF)
        run = run_student(course, make_student(course, rng), policy, 200, NOW)
        seen.append((run.batches, run.steps_to_all_known, run.quit_at_step))
    assert (
        hashlib.sha256(repr(seen).encode()).hexdigest()
        == "41e0d433a3b931b4b33e92b0ef4b7e2ac4ed13eb4e6d6daebeef5535038fbe39"
    )


def test_batches_of_three_stay_as_they_are():
    history = [answer("pa1", 1, False, minutes_ago(9)), answer("pb1", 1, False, minutes_ago(5))]
    off, on = (
        next_problems(small_course(), state(LOW), history, NOW, ideas=ideas)
        for ideas in (OFF, TURNS)
    )
    assert off == on


# The turns

BOTH_MISSED = [("pa1", False), ("pb1", False), ("pa2", False), ("pb2", False), ("pa3", False)]


def test_missed_skills_and_the_lesson_take_turns():
    # a and b were missed, so a follow-up is waiting each time.
    turns = [pick_after(BOTH_MISSED[:done], LOW, TURNS) for done in (1, 2, 3, 4, 5)]
    assert [pick.is_follow_up for pick in turns] == [False, True, False, True, False]
    assert all(pick.target_skill in LESSON for pick in turns if not pick.is_follow_up)
    today = [pick_after(BOTH_MISSED[:done], LOW, OFF) for done in (1, 2, 3, 4, 5)]
    assert all(pick.is_follow_up for pick in today)


def test_the_weakest_missed_skill_comes_back_first():
    done = [("pb1", False), ("pa1", False)]
    assert pick_after(done, LOW, OFF).target_skill == "a"  # the newest miss
    found = pick_after(done, LOW, TURNS)
    assert (found.target_skill, found.rule) == ("b", "follow_up")
    assert "you missed step 1 of Problem pb1" in found.reason


def test_every_fourth_problem_is_a_review_from_another_lesson():
    before = streak("pa1", NOW - timedelta(days=7))  # one problem, and a is mastered
    known = {**LOW, "a": KNOWN}
    done = [("pb1", False), ("pc1", False)]
    fourth = pick_after(done, known, TURNS, before)
    assert (fourth.target_skill, fourth.rule) == ("a", "review")
    assert "you mastered Skill a 7 days ago" in fourth.reason
    assert pick_after(done, known, OFF, before).is_follow_up
    # One problem earlier or later it is not the turn of a review.
    assert pick_after(done[:1], known, TURNS, before).rule != "review"
    assert pick_after([*done, ("pa2", True)], known, TURNS, before).rule != "review"


def test_a_review_is_never_on_a_skill_no_lesson_has_taught_yet():
    # The student got u right four times inside earlier problems, but no lesson has
    # taught it. Its turn goes to a taught skill, or to the lesson if there is none.
    for number, rule in ((KNOWN, "review"), (0.9, "partway")):
        done = [("pb1", False), ("pc1", False)]
        before = streak("pu1", NOW - timedelta(days=7))
        known = {**LOW, "u": number}
        everything = pick_after(done, known, TURNS, before, taught=TAUGHT | {"u"})
        assert (everything.target_skill, everything.rule) == ("u", rule)
        assert pick_after(done, known, TURNS, before).target_skill in LESSON
        before = [*before, answer("pa1", 1, True, NOW - timedelta(days=2))]
        done = done[1:]  # one problem fewer, since pa1 is one more
        assert pick_after(done, known, TURNS, before).target_skill == "a"


def test_after_a_run_on_the_lesson_the_change_is_not_to_an_untaught_skill_either():
    before = streak("pu1", NOW - timedelta(days=7))
    done = [("pc1", True), ("pd1", True), ("pc2", True)]  # 4 problems with pu1
    known = {**LOW, "u": 0.9}
    assert pick_after(done, known, OFF, before).target_skill == "u"  # as today
    assert pick_after(done, known, TURNS, before).target_skill in LESSON


def test_a_missed_skill_waits_for_a_follow_up_and_is_no_review():
    # b is partway and from another lesson, but it waits for a follow-up already.
    done = [("pa1", True), ("pa2", True), ("pb1", False)]
    found = pick_after(done, {**LOW, "a": 0.9}, TURNS)
    assert (found.target_skill, found.rule) == ("a", "partway")


def test_with_nothing_missed_the_lesson_goes_on_as_before():
    done = [("pc1", True), ("pc2", True)]
    assert pick_after(done, LOW, TURNS) == pick_after(done, LOW, OFF)


def test_a_turn_for_the_lesson_with_nothing_fresh_left_goes_to_a_missed_skill():
    # Lesson {d} has one problem, done minutes ago, so the lesson has nothing to give.
    course = tiny_course(
        {"a": [], "d": []}, [("pa1", 1, ["a"]), ("pa2", 1, ["a"]), ("pd1", 1, ["d"])]
    )
    history = [
        answer("pa1", 1, False, NOW - timedelta(days=2)),
        answer("pd1", 1, True, minutes_ago(9)),
        answer("pa1", 1, False, minutes_ago(5)),
    ]
    pick = next_problem(course, state(LOW), history, NOW, {"d"}, {"a", "d"}, ideas=TURNS)
    assert pick is not None and pick.is_follow_up and pick.problem_id == "pa2"


def test_on_the_lessons_own_turn_a_missed_skill_steps_in_when_nothing_is_fresh():
    # Lesson {d} has one problem, just done, and a was missed in it. After 1 and 5 problems it
    # is the lesson's turn; without the follow-up the page would say "done for today".
    course = tiny_course(
        {"a": [], "d": []},
        [*((f"pa{n}", 1, ["a"]) for n in range(1, 7)), ("pd1", 1, ["a", "d"])],
    )
    last = [answer("pd1", 1, False, minutes_ago(2)), answer("pd1", 2, True, minutes_ago(1))]
    four = [answer(f"pa{n}", 1, True, minutes_ago(9 - n)) for n in range(1, 5)]
    for history in (last, [*four, *last]):
        pick = next_problem(course, state(LOW), history, NOW, {"d"}, {"a", "d"}, ideas=TURNS)
        assert pick is not None and pick.is_follow_up and pick.target_skill == "a"


def test_a_missed_general_skill_waits_until_after_every_other_missed_skill():
    # g ("which idea?") is in every problem. Its follow-up would land on c, the weakest skill,
    # but a was missed itself, so a comes first.
    course = tiny_course(
        {"g": [], "a": [], "c": []},
        [(f"p{skill}{n}", 1, ["g", skill]) for skill in "ac" for n in range(1, 5)],
        general={"g"},
    )
    history = [
        answer("pc1", 2, True, NOW - timedelta(days=3)),
        answer("pa1", 2, False, NOW - timedelta(days=2)),
        answer("pc2", 1, False, minutes_ago(9)),
        answer("pc2", 2, True, minutes_ago(8)),
        answer("pc3", 2, True, minutes_ago(5)),
    ]
    asked = (course, state({"g": 0.3, "a": 0.4, "c": 0.1}), history, NOW, {"c"}, {"a", "c", "g"})
    pick = next_problem(*asked, ideas=TURNS)
    assert pick is not None and (pick.target_skill, pick.is_follow_up) == ("a", True)


# Promises it keeps


def test_a_missed_skill_met_inside_an_earlier_problem_comes_back_before_it_is_taught():
    # No lesson so far teaches u and nothing taught builds on it, but the student missed
    # it inside a problem (the clause that decided the trial).
    done = [("pc1", True), ("pu1", False)]
    pick = pick_after(done, LOW, TURNS)
    assert (pick.target_skill, pick.rule) == ("u", "follow_up")


def test_a_missed_skill_the_student_never_met_waits_until_it_is_taught():
    # "Which idea?" (g) is a general skill: missing it is followed
    # up on another skill, which today can be a brand-new one no lesson has taught.
    course = tiny_course(
        {"g": [], "c": [], "u": []},
        [("pc1", 1, ["g", "c"]), ("pc2", 1, ["g", "c"]), ("pu1", 1, ["g", "u"])],
        general={"g"},
    )
    history = [
        *[answer("pc1", 2, True, NOW - timedelta(days=3, minutes=-n)) for n in range(4)],
        answer("pc2", 1, False, NOW - timedelta(days=2)),
    ]
    asked = (course, state({"g": 0.3, "c": KNOWN, "u": 0.1}), history, NOW, {"c"}, {"c", "g"})
    assert next_problem(*asked, ideas=OFF).target_skill == "u"
    assert next_problem(*asked, ideas=TURNS).target_skill == "c"


def test_a_missed_skill_still_steps_down_to_one_taught_in_a_later_lesson():
    # Lesson {c} comes first, but c builds on e, as center of mass builds on momentum.
    course = tiny_course(
        {"e": [], "c": ["e"]}, [("pc1", 1, ["c"]), ("pc2", 1, ["c"]), ("pe1", 1, ["e"])]
    )
    history = [answer("pc1", 1, False, minutes_ago(9)), answer("pc2", 1, False, minutes_ago(5))]
    asked = (course, state({"c": 0.3, "e": 0.1}), history, NOW, {"c"}, {"c"})
    pick = next_problem(*asked, ideas=TURNS)
    assert pick is not None and pick.target_skill == "e"
    assert "which builds on Skill e" in pick.reason


def test_a_second_try_does_not_count_as_another_problem():
    first = [answer("pa1", 1, False, minutes_ago(9)), answer("pb1", 1, False, minutes_ago(5))]
    again = [
        *first,
        answer("pa1", 1, True, minutes_ago(8), attempt=2),
        answer("pb1", 1, True, minutes_ago(4), attempt=2),
    ]
    random.Random(1).shuffle(again)  # the order they are read in does not matter
    once, twice = (
        next_problem(small_course(), state(LOW), history, NOW, LESSON, TAUGHT, ideas=TURNS)
        for history in (first, again)
    )
    assert once == twice


def test_the_same_problem_with_new_numbers_counts_as_another_problem():
    one = answer("pa1", 1, True, minutes_ago(9)).model_copy(update={"variant": 1})
    same = answer("pa1", 2, True, minutes_ago(8)).model_copy(update={"variant": 1})
    new = answer("pa1", 1, True, minutes_ago(7)).model_copy(update={"variant": 2})
    assert _problems_done([]) == 0
    assert _problems_done([one, same]) == 1
    assert _problems_done([one, same, new]) == 2


def test_over_many_days_the_promises_hold():
    """Practice on the physics course with answers right 6 times in 10."""
    course = load_course(DEFAULT_COURSE)
    lessons = [lesson for unit in course.units for lesson in unit.lessons]
    skills_of = {problem.id: {step.skill for step in problem.steps} for problem in course.problems}
    basics = {skill.id: skill.prerequisites for skill in course.skills}
    draw = random.Random(3)
    student, history, follow_ups = new_mastery_state(course, "sam"), [], []
    now = NOW
    for number in range(150):
        place = min(number // 14, len(lessons) - 1)
        focus = set(lessons[place].skills)
        met = {skill for lesson in lessons[: place + 1] for skill in lesson.skills}
        asked_with = (focus, set(met))
        for _ in basics:  # every skill they build on, however far down
            met |= {below for skill in met for below in basics[skill]}
        met |= {skill for id in {a.problem_id for a in history} for skill in skills_of[id]}
        if number % 6 == 0:
            now = NOW + timedelta(days=number // 6)
        asked = (course, student, history, now, *asked_with)
        pick = next_problem(*asked, ideas=TURNS)
        assert pick == next_problem(*asked, ideas=TURNS)  # no luck in it
        today = {a.problem_id for a in history if a.answered_at > now - timedelta(hours=24)}
        lesson_fresh = any(id not in today for id, skills in skills_of.items() if skills & focus)
        if pick is None:
            assert not lesson_fresh  # done for today
            continue
        assert pick.target_skill in met & skills_of[pick.problem_id]
        # Never 3 follow-ups in a row while the lesson had a fresh problem all along.
        follow_ups.append(pick.is_follow_up and lesson_fresh)
        assert len(follow_ups) < 3 or not all(follow_ups[-3:])
        if pick.is_follow_up:  # the step it names was truly missed
            step = pick.missed_step
            assert any(
                (a.problem_id, a.step_position, a.correct)
                == (step.problem_id, step.step_position, False)
                for a in history
            )
        problem = next(p for p in course.problems if p.id == pick.problem_id)
        for position in range(1, len(problem.steps) + 1):
            now += timedelta(minutes=2)
            given = answer(pick.problem_id, position, draw.random() < 0.6, now)
            history = [*history, given]
            student = update_mastery(student, given, course)
    assert len(follow_ups) > 100 and any(follow_ups)
