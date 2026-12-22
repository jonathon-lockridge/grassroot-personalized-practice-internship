"""Checks for the engine's trial ideas and the test that judges them (step T13).

These tests check the switches' wiring, the fairness of the comparison, and the fixed
verdict rule. They never lean on what an idea does: a stand-in replaces its function
where one is needed. The one idea written so far, easy_wins_first, has a part of its own.
"""

import hashlib
from dataclasses import FrozenInstanceError, fields, replace
from datetime import timedelta
from functools import partial

import numpy as np
import pytest
from test_simulate import COURSE, START, step_on, tiny_course

from practice_engine import idea_trials, mastery, selection
from practice_engine.engine_ideas import EngineIdeas
from practice_engine.idea_trials import (
    IDEAS,
    MAIN_MEASURES,
    MIN_JUDGED,
    OWN_KIND,
    TOLERANCES,
    USUAL_FACTOR,
    USUAL_REALISTIC,
    Outcome,
    arms_for,
    difference,
    format_trial,
    judge,
    run_trials,
)
from practice_engine.mastery import (
    MASTERED,
    MASTERY_STREAK,
    MasteryBar,
    is_mastered,
    new_mastery_state,
    update_mastery,
)
from practice_engine.models import Course, MasteryState, StepAnswer
from practice_engine.selection import next_problem, next_problems
from practice_engine.simulate import (
    ALL_STUDENT_TYPES,
    PROFILES,
    BktStudent,
    _seeds,
    engine_policy,
    main,
    run_student,
)

OFF = EngineIdeas()

# The switches


def test_every_switch_is_off_unless_asked_for_and_cannot_be_changed_in_place():
    assert [field.name for field in fields(EngineIdeas)] == [
        "notice_fast_learner",
        "extra_check_when_guessable",
        "shorter_reviews_when_forgetful",
        "easy_wins_first",
    ]
    assert not any(getattr(OFF, field.name) for field in fields(EngineIdeas))
    with pytest.raises(FrozenInstanceError):
        OFF.easy_wins_first = True


def test_with_every_switch_off_the_engine_picks_exactly_what_it_picked_before():
    # Written down from a run before the switches were added: every problem picked,
    # for two students of every kind, on the tiny course.
    course = tiny_course()
    seen = []
    for kind_number, (name, make_student) in enumerate(ALL_STUDENT_TYPES.items()):
        for number in range(2):
            rng = np.random.default_rng(_seeds(11, kind_number, number)[0])
            policy = partial(engine_policy, ideas=OFF)
            run = run_student(course, make_student(course, rng), policy, 200, START, ideas=OFF)
            seen.append(
                (name, run.batches, run.steps_to_all_known, run.over_practice, run.quit_at_step)
            )
    found = hashlib.sha256(repr(seen).encode()).hexdigest()
    assert found == "4927b3e8b5d666063100d177ccf02a355cab200a699adecfbd930eaf4afe3f4c"


def answers(course, skill_id: str, rights: str, start=START) -> list[StepAnswer]:
    """First tries on the first step that practices `skill_id`, one a minute: "1" is
    right, "0" is wrong."""
    place = next(
        (problem.id, position)
        for problem in course.problems
        for position, step in enumerate(problem.steps, start=1)
        if step.skill == skill_id
    )
    return [
        StepAnswer(
            nickname="sim",
            problem_id=place[0],
            step_position=place[1],
            correct=right == "1",
            seconds=60,
            hints_used=0,
            answered_at=start + timedelta(minutes=minute),
        )
        for minute, right in enumerate(rights)
    ]


def state_after(course, history):
    state = new_mastery_state(course, "sim")
    for answer in history:
        state = update_mastery(state, answer, course, OFF)
    return state


@pytest.mark.parametrize(
    ("idea", "function"),
    [
        ("notice_fast_learner", "_fast_learner_bar"),
        ("extra_check_when_guessable", "_guessable_bar"),
    ],
)
def test_the_mastery_ideas_move_the_mastered_bar_only_when_on(monkeypatch, idea, function):
    course = tiny_course()
    history = answers(course, "c", "11111")
    state = state_after(course, history)
    assert is_mastered(state, history, "c", course, OFF)
    monkeypatch.setattr(
        mastery, function, lambda bar, *rest: MasteryBar(bar.number, bar.streak + 9)
    )
    on = replace(OFF, **{idea: True})
    assert is_mastered(state, history, "c", course, OFF)
    assert not is_mastered(state, history, "c", course, on)
    # The picker agrees: a skill that is not mastered is partway, not due for review.
    later = START + timedelta(days=2)
    assert next_problems(course, state, history, later, ideas=OFF)[0].rule == "review"
    assert next_problems(course, state, history, later, ideas=on)[0].rule == "partway"


def test_a_lower_bar_masters_a_skill_sooner(monkeypatch):
    course = tiny_course()
    history = answers(course, "c", "11")
    state = state_after(course, history)
    monkeypatch.setattr(mastery, "_fast_learner_bar", lambda bar, *rest: MasteryBar(0.5, 2))
    assert not is_mastered(state, history, "c", course, OFF)
    assert is_mastered(state, history, "c", course, EngineIdeas(notice_fast_learner=True))
    later = START + timedelta(days=2)
    on = EngineIdeas(notice_fast_learner=True)
    assert next_problems(course, state, history, later, ideas=OFF)[0].rule == "partway"
    assert next_problems(course, state, history, later, ideas=on)[0].rule == "review"


def test_the_bar_in_the_review_replay_sees_only_the_answers_up_to_then(monkeypatch):
    course = tiny_course()
    history = answers(course, "c", "11111")
    lengths = []

    def note(bar, first_tries, steps):
        lengths.append(len(first_tries))
        return bar

    monkeypatch.setattr(mastery, "_fast_learner_bar", note)
    ideas = EngineIdeas(notice_fast_learner=True)
    next_problems(course, state_after(course, history), history, START, ideas=ideas)
    assert {1, 2, 3} <= set(lengths)


def test_shorter_reviews_bring_a_skill_back_sooner_only_when_on(monkeypatch):
    course = tiny_course()
    history = answers(course, "c", "11111")
    state = state_after(course, history)
    monkeypatch.setattr(selection._Selector, "_forgetful_review_days", lambda self: (0, 0))
    on = EngineIdeas(shorter_reviews_when_forgetful=True)
    now = START + timedelta(hours=1)
    for ideas, expected in ((OFF, False), (on, True)):
        picks = next_problems(course, state, history, now, ideas=ideas)
        assert any(pick.rule == "review" for pick in picks) is expected


def test_easy_wins_lead_later_picks_only_when_on(monkeypatch):
    course = tiny_course()
    monkeypatch.setattr(selection, "_easy_win", lambda s, problem, *rest: float(problem.id == "p5"))
    on = EngineIdeas(easy_wins_first=True)
    history = answers(course, "c", "0")
    state = state_after(course, history)
    later = START + timedelta(days=2)
    assert next_problems(course, state, history, later, ideas=OFF)[0].problem_id != "p5"
    assert next_problems(course, state, history, later, ideas=on)[0].problem_id == "p5"


# The easy win after a run of misses (easy_wins_first)

EASY = EngineIdeas(easy_wins_first=True)


def after_misses(rights: str, hours: float = 1):
    """A student who knows "a" well and has just answered "c" as in `rights`, and the
    time `hours` after the first of those answers."""
    course = tiny_course()
    state = MasteryState(
        nickname="sim", course_id=course.id, mastery={"a": 0.95, "b": 0.05, "c": 0.05}
    )
    return course, state, answers(course, "c", rights), START + timedelta(hours=hours)


def wins(rights: str, hours: float = 1) -> dict[str, float]:
    course, state, history, now = after_misses(rights, hours)
    return {p.id: selection._easy_win(state, p, history, now) for p in course.problems}


def test_no_easy_win_without_three_misses_in_a_row_in_one_sitting():
    for rights in ("", "00", "0001", "0010", "00100"):
        assert set(wins(rights).values()) == {0.0}
    assert set(wins("000", hours=12).values()) == {0.0}  # a later sitting
    assert min(wins("000", hours=11.9).values()) > 0


def test_an_easy_win_is_the_chance_of_a_right_answer_in_the_first_three_steps():
    course, state, history, now = after_misses("1000")
    # Knowing "a" at 0.95: 0.95 x 0.85 + 0.05 x 0.2 = 0.8175. "c" at 0.05: 0.2325.
    chances = {"p1": 1 - 0.1825**2, "p2": 1 - 0.1825 * 0.7675, "p3": 1 - 0.1825 * 0.7675**2}
    for problem in course.problems[:3]:
        win = selection._easy_win(state, problem, history, now)
        assert win == pytest.approx(round(chances[problem.id], 1))
    # A step after the third does not count.
    unknown = step_on(course, "c")
    longer = course.problems[4].model_copy(update={"steps": [unknown] * 3 + [step_on(course, "a")]})
    assert selection._easy_win(state, longer, history, now) == round(1 - 0.7675**3, 1)


def misses_course() -> Course:
    """Two unseen problems on "c": "hard" is all "c", "gentle" has a step on "a" first."""
    course = tiny_course()
    a, c = step_on(course, "a"), step_on(course, "c")
    first = course.problems[1]  # p2, where the answers on "c" are
    hard = first.model_copy(update={"id": "hard", "steps": [c, c, c]})
    gentle = first.model_copy(update={"id": "gentle", "steps": [a, c, c], "difficulty": 3})
    return course.model_copy(update={"problems": [first, hard, gentle, course.problems[2]]})


def test_after_three_misses_the_same_skill_comes_back_in_a_gentler_problem():
    course = misses_course()
    _, state, history, now = after_misses("000")
    # With "a" at 0.5 both problems are below the success floor, so today's rule takes the
    # lower difficulty, which hides that every step of it is on the missed skill.
    state = state.model_copy(update={"mastery": {"a": 0.5, "b": 0.05, "c": 0.05}})
    pick = {
        on: next_problem(course, state, history, now, ideas=ideas)
        for on, ideas in ((False, OFF), (True, EASY))
    }
    assert (pick[False].problem_id, pick[True].problem_id) == ("hard", "gentle")
    # Only the problem changes: the skill, the rule and the reason stay as they were.
    for part in ("target_skill", "rule", "reason", "missed_step", "is_follow_up"):
        assert getattr(pick[True], part) == getattr(pick[False], part)


def test_a_right_answer_ends_the_easy_wins():
    course = misses_course()
    _, state, history, now = after_misses("0001")
    assert next_problem(course, state, history, now, ideas=EASY) == next_problem(
        course, state, history, now, ideas=OFF
    )


def test_an_easy_win_never_repeats_a_problem_from_today_while_another_is_left():
    # p2 was answered minutes ago; "gentle" is as easy a win and was not.
    course = misses_course()
    _, state, history, now = after_misses("000")
    assert next_problems(course, state, history, now, ideas=EASY)[0].problem_id == "gentle"


# The same students, off and on


def test_paired_draws_do_not_depend_on_the_order_of_practice():
    # The third answer on "c" uses the same random number whatever came between.
    course = tiny_course()
    b, c = step_on(course, "b"), step_on(course, "c")
    seen = []
    for steps in ([c, c, c, c, b], [b, c, b, b, c, c, b, c]):
        student = BktStudent(course, np.random.default_rng(4))
        student.pair_draws(4)
        rights = [(step, student.answer(step, START)) for step in steps]
        seen.append([right for step, right in rights if step is c])
    assert seen[0] == seen[1]


def test_paired_draws_keep_the_hidden_numbers():
    course = tiny_course()
    plain = BktStudent(course, np.random.default_rng(4))
    paired = BktStudent(course, np.random.default_rng(4))
    paired.pair_draws(4)
    assert (plain._learn, plain._guess, plain._slip) == (paired._learn, paired._guess, paired._slip)
    assert plain.knowledge() == paired.knowledge()


def test_paired_draws_still_give_the_right_chances():
    # Over many students, a skill never known is guessed right as often as it should be.
    course = tiny_course()
    right, chance = 0, 0.0
    for number in range(3000):
        student = BktStudent(course, np.random.default_rng(number))
        student.pair_draws(number)
        student._known["c"] = False
        right += student.answer(step_on(course, "c"), START)
        chance += student._guess
    assert right / 3000 == pytest.approx(chance / 3000, abs=0.025)


def test_an_idea_that_changes_nothing_gives_no_difference_and_is_dropped(monkeypatch):
    monkeypatch.setattr(selection, "_easy_win", lambda *rest: 0.0)
    arms = arms_for(["easy_wins_first"])
    trials = run_trials(tiny_course(), arms, students=20, seeds=[1], max_steps=120, processes=1)
    assert set(trials) == set(ALL_STUDENT_TYPES)
    for kind, pairs in trials.items():
        assert len(pairs) == (20 * USUAL_FACTOR if kind == USUAL_REALISTIC else 20)
        assert all(pair["off"] == pair["easy_wins_first"] for pair in pairs)


def test_the_trial_uses_the_ideas_in_the_on_runs(monkeypatch):
    monkeypatch.setattr(selection, "_easy_win", lambda s, problem, *rest: float(problem.id == "p5"))
    arms = arms_for(["easy_wins_first"])
    trials = run_trials(tiny_course(), arms, students=3, seeds=[1], max_steps=60, processes=1)
    pairs = [pair for pairs in trials.values() for pair in pairs]
    assert all(pair["easy_wins_first"].changed for pair in pairs)
    assert not any(pair["off"].changed for pair in pairs)


def test_more_processes_give_the_same_results():
    arms = arms_for(["easy_wins_first"])
    one = run_trials(tiny_course(), arms, students=3, seeds=[1, 7], max_steps=60, processes=1)
    two = run_trials(tiny_course(), arms, students=3, seeds=[1, 7], max_steps=60, processes=2)
    assert one == two


def test_stopping_early_changes_nothing_that_is_measured():
    course = tiny_course()
    for make_student in ALL_STUDENT_TYPES.values():
        runs = [
            run_student(
                course,
                make_student(course, np.random.default_rng(2)),
                engine_policy,
                400,
                START,
                stop_when_done=stop,
            )
            for stop in (False, True)
        ]
        assert idea_trials._outcome(runs[0], 400, False) == idea_trials._outcome(
            runs[1], 400, False
        )


# The verdict rule


def outcome(**changed) -> Outcome:
    usual = dict(
        finished=1.0, steps=400.0, known={100: 0.4, 200: 0.6, 300: 0.8}, over=0.2, quit=0.0
    )
    return Outcome(**{**usual, **changed}, rule_breaks=0, changed=False)


def trial(on: dict[str, list[Outcome]], count: int = 300) -> dict:
    """Trial results where `off` is always the usual outcome and `on` is given by kind."""
    return {
        kind: [
            {"off": outcome(), "easy_wins_first": on.get(kind, [outcome()] * count)[number]}
            for number in range(count)
        ]
        for kind in ALL_STUDENT_TYPES
    }


OWN = "Learning-curve, impatient"


def verdict(on, count=300):
    return judge(trial(on, count), "easy_wins_first", ["easy_wins_first"])


def test_the_interval_is_the_average_paired_difference_and_its_spread():
    found = difference([0.0, 0.0, 0.0, 0.0], [1.0, 3.0, 1.0, 3.0])
    half = 1.96 * np.std([1, 3, 1, 3], ddof=1) / 2
    assert found.mean == 2
    assert (found.low, found.high) == pytest.approx((2 - half, 2 + half))


def test_one_pair_says_nothing():
    found = difference([1.0], [2.0])
    assert found.low == -np.inf and found.high == np.inf


def test_fewer_steps_and_fewer_quits_count_as_better():
    better = {OWN: [outcome(steps=390.0)] * 300}
    assert verdict(better).keep
    assert not verdict({OWN: [outcome(steps=410.0)] * 300}).keep


def test_no_help_is_dropped():
    assert not verdict({}).keep


def test_less_over_practice_alone_is_not_enough():
    assert not verdict({OWN: [outcome(over=0.0)] * 300}).keep


def test_help_for_another_kind_is_not_help():
    assert not verdict({"Learning-curve, fast-learning": [outcome(steps=300.0)] * 300}).keep


def test_a_help_that_could_be_chance_is_dropped():
    # Half get much better, half much worse: the average is barely up.
    mixed = [outcome(steps=300.0 if n % 2 else 499.0) for n in range(300)]
    assert not verdict({OWN: mixed}).keep


@pytest.mark.parametrize("measure", ["finished", "steps", "known"])
def test_a_real_cost_to_the_usual_realistic_students_drops_it(measure):
    cost = {
        "finished": outcome(finished=0.0),
        "steps": outcome(steps=410.0),
        "known": outcome(known={100: 0.4, 200: 0.58, 300: 0.8}),
    }[measure]
    found = verdict({OWN: [outcome(steps=300.0)] * 300, USUAL_REALISTIC: [cost] * 300})
    assert not found.keep
    assert "(worse)" in " ".join(found.lines)


def test_a_cost_the_interval_cannot_rule_out_drops_it():
    # The average is level, but the spread is so wide that a real cost could hide in it.
    wide = [outcome(steps=300.0 if n % 2 else 500.0) for n in range(300)]
    found = verdict({OWN: [outcome(steps=300.0)] * 300, USUAL_REALISTIC: wide})
    assert not found.keep
    assert "Steps to finish (could be chance)" in " ".join(found.lines)


def test_a_cost_smaller_than_the_tolerance_is_allowed():
    tiny = outcome(steps=400.0 + TOLERANCES["steps"] / 2)
    assert verdict({OWN: [outcome(steps=300.0)] * 300, USUAL_REALISTIC: [tiny] * 300}).keep


def test_an_idea_that_also_hurts_its_own_kind_is_dropped():
    both = outcome(known={100: 0.5, 200: 0.6, 300: 0.7})
    assert not verdict({OWN: [both] * 300}).keep


def test_a_broken_engine_rule_drops_it():
    broken = replace(outcome(steps=300.0), rule_breaks=1)
    assert not verdict({OWN: [broken] * 300}).keep


def test_too_few_students_get_no_verdict():
    found = verdict({OWN: [outcome(steps=300.0)] * MIN_JUDGED}, count=MIN_JUDGED - 1)
    assert not found.keep
    assert "too few" in " ".join(found.lines).lower()


def test_ideas_tried_together_must_each_help_their_own_kind():
    pairs = trial({OWN: [outcome(steps=300.0)] * 300})
    assert judge(pairs, "easy_wins_first", ["easy_wins_first"]).keep
    assert not judge(pairs, "easy_wins_first", ["easy_wins_first", "notice_fast_learner"]).keep


def test_every_idea_has_its_own_kind_and_every_main_measure_a_tolerance():
    assert set(OWN_KIND) == set(IDEAS)
    assert set(OWN_KIND.values()) <= set(PROFILES)
    assert set(TOLERANCES) == set(MAIN_MEASURES)
    assert "over" not in MAIN_MEASURES


def test_the_report_shows_every_kind_and_measure():
    text = format_trial(trial({OWN: [outcome(steps=390.0)] * 300}), "easy_wins_first")
    for kind in ALL_STUDENT_TYPES:
        assert f"{kind} students (300 of them)" in text
    for words in ("Finished", "Steps to finish", "Known @100", "Over-practice", "Quit", "better"):
        assert words in text


# The command


def test_a_quitter_and_a_student_who_never_finishes_count_as_the_most_steps():
    course = tiny_course()
    student = ALL_STUDENT_TYPES["Learning-curve, impatient"](course, np.random.default_rng(1))
    student.patience = 1
    run = run_student(course, student, engine_policy, 300, START)
    assert run.quit_at_step is not None
    found = idea_trials._outcome(run, 300, False)
    assert (found.finished, found.steps, found.quit) == (0.0, 300.0, 1.0)
    assert set(found.known.values()) == {run.knowledge_at_end}


def test_the_command_runs_the_trial_and_gives_a_verdict(capsys):
    main(
        "--ideas easy_wins_first --students 2 --seeds 1 7 --max-steps 60 --processes 1".split()
        + ["--course", str(COURSE)]
    )
    printed = capsys.readouterr().out
    assert "Verdict for easy_wins_first" in printed
    assert "Learning-curve, impatient students (4 of them)" in printed


def test_several_ideas_are_tried_one_by_one_or_together():
    both = ["easy_wins_first", "notice_fast_learner"]
    assert list(arms_for(both)) == ["off", *both]
    together = arms_for(both, together=True)
    assert list(together) == ["off", " + ".join(both)]
    assert together[" + ".join(both)] == EngineIdeas(easy_wins_first=True, notice_fast_learner=True)


@pytest.mark.parametrize(
    "flags",
    [
        "--ideas no_such_idea",
        "--ideas easy_wins_first --transfer",
        "--ideas easy_wins_first --seeds 101",
        "--ideas easy_wins_first --seed 103",
        "--ideas easy_wins_first --processes 0",
        "--together",
        "--held-out",
    ],
)
def test_the_command_refuses_a_mistaken_trial(flags):
    with pytest.raises(SystemExit):
        main(flags.split())


def test_the_usual_bar_is_today_s_numbers():
    assert mastery.USUAL_BAR == MasteryBar(MASTERED, MASTERY_STREAK)
