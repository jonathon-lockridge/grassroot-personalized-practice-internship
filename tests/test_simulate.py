"""Checks for the simulated students (steps T6 and T10).

Most tests use a tiny course built in code, so a run takes a moment. One test runs
the real physics course with a few students, to make sure the command works on it.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from practice_engine import simulate
from practice_engine.mastery import new_mastery_state, update_mastery
from practice_engine.models import (
    Course,
    MasteryState,
    Problem,
    Skill,
    Step,
    StepAnswer,
    load_course,
)
from practice_engine.selection import Pick
from practice_engine.simulate import (
    ABILITY_STRENGTH,
    ALL_STUDENT_TYPES,
    CHECKPOINTS,
    DEFAULT_PROFILE,
    FAST_LEARNERS,
    GUESSERS,
    IMPATIENT,
    QUICK_FORGETTERS,
    SLOW_LEARNERS,
    STUDENT_TYPES,
    TRUE_TRANSFERS,
    BktStudent,
    CurveStudent,
    RunResult,
    ScriptedStudent,
    StudentProfile,
    _batch_faults,
    _beats,
    _head_to_head,
    _quit_lines,
    _seeds,
    ability_draws,
    compare,
    compare_transfer,
    engine_policy,
    expert_order,
    format_report,
    format_summary,
    format_transfer_report,
    main,
    make_random_policy,
    run_scenario,
    run_student,
    transfer_verdict,
    true_rise,
)

COURSE = (
    Path(__file__).resolve().parents[1] / "data" / "ap-physics-c-energy-momentum" / "course.json"
)
START = datetime(2026, 1, 5, 16, 0, tzinfo=UTC)


def tiny_course() -> Course:
    """Three skills: "a" (general), "b" (needs "a") and "c", and five problems of
    number steps. Every problem starts with a step on "a", like a "which idea?" step."""
    problems = {
        "p1": (1, ["a", "a"]),
        "p2": (1, ["a", "c"]),
        "p3": (2, ["a", "b", "b"]),
        "p4": (2, ["a", "c", "b"]),
        "p5": (3, ["a", "b", "c"]),
    }
    return Course(
        id="tiny",
        title="Tiny course",
        skills=[
            Skill(id="a", name="Skill a", general=True),
            Skill(id="b", name="Skill b", prerequisites=["a"]),
            Skill(id="c", name="Skill c"),
        ],
        problems=[
            Problem(
                id=problem_id,
                title=f"Problem {problem_id}",
                prompt="A problem.",
                difficulty=difficulty,
                steps=[
                    Step(prompt="A step.", kind="number", answer=1, hint="A hint.", skill=skill)
                    for skill in skills
                ],
            )
            for problem_id, (difficulty, skills) in problems.items()
        ],
    )


@pytest.fixture
def tiny_file(tmp_path: Path) -> str:
    """The tiny course as a file, abilities named, for the command's --course."""
    path = tmp_path / "course.json"
    path.write_text(ability_course().model_dump_json(), encoding="utf-8")
    return str(path)


def step_on(course: Course, skill_id: str) -> Step:
    """The first step of the course that practices `skill_id`."""
    return next(
        step for problem in course.problems for step in problem.steps if step.skill == skill_id
    )


# Students


def test_each_student_type_only_improves_the_skill_it_practices():
    course = tiny_course()
    for make_student in ALL_STUDENT_TYPES.values():
        student = make_student(course, np.random.default_rng(3))
        before = student.knowledge()
        for _ in range(100):  # enough for a slow learner, who can need about 40
            student.answer(step_on(course, "c"), START)
        after = student.knowledge()
        assert after["c"] > before["c"]
        # No other skill rose. (A curve student may forget, so they may fall.)
        assert after["a"] <= before["a"]
        assert after["b"] <= before["b"]


def test_a_curve_student_forgets_a_skill_left_alone():
    course = tiny_course()
    student = CurveStudent(course, np.random.default_rng(3))
    for _ in range(10):
        student.answer(step_on(course, "c"), START)
    soon = student.knowledge_at(START)["c"]
    later = student.knowledge_at(START.replace(month=3))["c"]
    assert later < soon


def test_a_curve_student_learns_more_slowly_without_the_prerequisite():
    course = tiny_course()
    ready = CurveStudent(course, np.random.default_rng(3))
    not_ready = CurveStudent(course, np.random.default_rng(3))  # the same student
    for _ in range(40):
        ready.answer(step_on(course, "a"), START)
    assert ready.knows("a", START)
    for student in (ready, not_ready):
        for _ in range(4):
            student.answer(step_on(course, "b"), START)
    assert ready.knowledge()["b"] > not_ready.knowledge()["b"]


def test_a_bkt_student_who_knows_a_skill_is_right_far_more_often():
    course = tiny_course()
    student = BktStudent(course, np.random.default_rng(5))
    student._known = {"a": True, "b": False, "c": False}  # set the hidden truth directly
    right_a = sum(student.answer(step_on(course, "a"), START) for _ in range(200))
    assert right_a > 150  # at most a few slips


# Policies


def test_the_random_order_repeats_with_the_same_seed():
    course = tiny_course()
    state = new_mastery_state(course, "sim")
    policy, same_seed = make_random_policy(7), make_random_policy(7)
    first = [policy(course, state, [], START) for _ in range(5)]
    again = [same_seed(course, state, [], START) for _ in range(5)]
    assert first == again
    assert all(len(batch) == 3 for batch in first)


def test_the_expert_order_puts_prerequisites_first():
    course = tiny_course()
    order = expert_order(course)
    # p1 practices only "a"; p2 adds "c"; p3, p4 and p5 need "b", which builds on "a".
    assert sorted(order) == ["p1", "p2", "p3", "p4", "p5"]
    assert order.index("p1") < order.index("p3")
    assert order.index("p1") < order.index("p4")


def test_the_engine_never_sees_the_students_true_knowledge():
    # The policy is handed only the course, the engine's own mastery numbers, the
    # answers and the time. The mastery numbers are exactly what replaying the
    # answers through update_mastery gives, so nothing else leaks into them.
    course = tiny_course()
    seen: list[tuple] = []

    def spy(course_seen, state, history, now):
        seen.append((course_seen, state, list(history), now))
        return engine_policy(course_seen, state, history, now)

    student = BktStudent(course, np.random.default_rng(1))
    run_student(course, student, spy, max_steps=40, start=START)
    assert seen
    for course_seen, state, history, now in seen:
        assert course_seen is course
        assert type(state) is MasteryState
        assert all(type(answer) is StepAnswer for answer in history)
        assert isinstance(now, datetime)
        replayed = new_mastery_state(course, state.nickname)
        for answer in history:
            replayed = update_mastery(replayed, answer, course)
        assert replayed == state


def test_the_random_order_draws_its_own_numbers_not_the_students(monkeypatch):
    # If the random order and the student started from the same seed, the problems
    # drawn would be tied to the student's hidden numbers and answers.
    order_seeds, student_seeds = [], []
    real_policy = simulate.make_random_policy

    def recording_policy(seed):
        order_seeds.append(seed)
        return real_policy(seed)

    def recording_student(course, rng):
        student_seeds.append(rng.bit_generator.seed_seq.entropy)
        return BktStudent(course, rng)

    monkeypatch.setattr(simulate, "make_random_policy", recording_policy)
    monkeypatch.setattr(simulate, "STUDENT_TYPES", {"BKT-like": recording_student})
    compare(tiny_course(), students=3, seed=1, max_steps=10)
    assert order_seeds and student_seeds
    assert not set(order_seeds) & set(student_seeds)


def pick(problem_id: str, skill: str) -> Pick:
    """A hand-made pick, for checking the batch rules."""
    return Pick(
        problem_id=problem_id,
        target_skill=skill,
        reason="A reason.",
        is_follow_up=False,
        rule="partway",
        challenge="stretch",
    )


def test_the_batch_checks_catch_each_broken_rule():
    course = tiny_course()
    assert _batch_faults(course, [pick("p2", "c"), pick("p3", "b")]) == []
    assert "empty" in _batch_faults(course, [])[0]
    assert "general" in _batch_faults(course, [pick("p1", "a")])[0]
    assert "not in the course" in _batch_faults(course, [pick("nope", "c")])[0]
    many = [pick("p2", "c"), pick("p3", "b"), pick("p4", "x"), pick("p5", "y")]
    assert any("more than" in fault for fault in _batch_faults(course, many))


def test_a_policy_that_gives_an_empty_batch_is_reported_as_a_rule_break():
    course = tiny_course()
    student = ScriptedStudent(course, wrong_skills={"c"})
    result = run_student(course, student, lambda *_: [], max_steps=30, start=START)
    assert result.steps_done == 0
    assert "empty batch" in result.rule_breaks[0]


# Runs


def test_a_run_counts_steps_until_every_skill_is_known():
    course = tiny_course()
    # A scripted student who already knows everything is known from the start.
    student = ScriptedStudent(course, wrong_skills=set())
    result = run_student(course, student, engine_policy, max_steps=30, start=START)
    assert result.steps_to_all_known == 0
    assert result.knowledge_at_end == 1.0


def test_a_student_who_never_learns_never_finishes():
    course = tiny_course()
    student = ScriptedStudent(course, wrong_skills={"c"})
    result = run_student(course, student, engine_policy, max_steps=30, start=START)
    assert result.steps_to_all_known is None
    assert result.steps_done >= 30


def test_the_engine_breaks_none_of_its_batch_rules_on_the_tiny_course():
    course = tiny_course()
    for make_student in ALL_STUDENT_TYPES.values():
        student = make_student(course, np.random.default_rng(2))
        result = run_student(course, student, engine_policy, max_steps=120, start=START)
        assert result.rule_breaks == []


def test_a_run_records_true_knowledge_at_each_checkpoint_and_when_each_skill_was_known():
    course = tiny_course()
    student = CurveStudent(course, np.random.default_rng(4))
    result = run_student(course, student, engine_policy, max_steps=CHECKPOINTS[0], start=START)
    assert set(result.knowledge_at_checkpoint) == {CHECKPOINTS[0]}
    assert 0 <= result.knowledge_at_checkpoint[CHECKPOINTS[0]] <= 1
    assert set(result.steps_to_known) <= {"a", "b", "c"}
    assert all(0 < steps <= result.steps_done for steps in result.steps_to_known.values())


def test_head_to_head_counts_neither_finished_apart_from_ties():
    done = [RunResult(steps_to_all_known=n) for n in (10, 20, None, None, 5)]
    other = [RunResult(steps_to_all_known=n) for n in (20, 20, None, 9, 1)]
    # fewer, the same, more, neither finished
    assert _head_to_head(done, other) == (1, 1, 2, 1)


def test_the_same_seed_gives_the_same_report():
    course = tiny_course()
    first = format_report(course, compare(course, students=3, seed=11, max_steps=80))
    again = format_report(course, compare(course, students=3, seed=11, max_steps=80))
    assert first == again


def test_the_report_names_every_order_and_student_type():
    course = tiny_course()
    report = format_report(course, compare(course, students=2, seed=1, max_steps=60))
    for word in ("Engine", "Random", "Expert", "BKT-like", "Learning-curve"):
        assert word in report


# Scenarios


def test_the_all_correct_scenario_lists_when_each_skill_was_first_targeted():
    course = tiny_course()
    scenario = run_scenario(course, wrong_skills=set(), rounds=10, start=START)
    # "a" is general, so the engine never targets it.
    assert "a" not in scenario.first_targeted
    assert set(scenario.first_targeted) | set(scenario.never_targeted) == {"b", "c"}


def test_the_always_wrong_scenario_reports_the_longest_run_of_one_first_pick():
    course = tiny_course()
    scenario = run_scenario(course, wrong_skills={"c"}, rounds=10, start=START)
    assert 1 <= scenario.longest_same_first_pick <= 10
    assert len(scenario.first_picks) == 10


# The command


def test_the_command_runs_on_the_physics_course(capsys):
    main(["--students", "2", "--seed", "1", "--max-steps", "150", "--course", str(COURSE)])
    printed = capsys.readouterr().out
    assert "Engine" in printed
    assert load_course(COURSE).id in printed


@pytest.mark.parametrize("flag", ["--students", "--max-steps"])
def test_the_command_refuses_a_count_below_one(flag):
    with pytest.raises(SystemExit):
        main([flag, "0", "--course", str(COURSE)])


# Kinds of student (step T10)


def test_the_two_usual_kinds_give_the_same_numbers_as_before_step_t10():
    # Written down from a run before the kinds of student were added, so adding them
    # cannot quietly change the usual report: (steps to know every skill, over-practice).
    results = compare(tiny_course(), students=3, seed=11, max_steps=120)
    found = {
        key: [(run.steps_to_all_known, run.over_practice) for run in runs]
        for key, runs in results.items()
    }
    assert found == {
        ("BKT-like", "Engine"): [(13, 2), (6, 1), (50, 8)],
        ("BKT-like", "Random"): [(14, 3), (19, 3), (53, 8)],
        ("BKT-like", "Expert"): [(13, 1), (7, 1), (44, 5)],
        ("Learning-curve", "Engine"): [(31, 3), (29, 0), (29, 0)],
        ("Learning-curve", "Random"): [(37, 2), (33, 2), (28, 0)],
        ("Learning-curve", "Expert"): [(33, 2), (33, 2), (33, 1)],
    }


def test_the_usual_kinds_come_first_in_the_full_list_with_their_names():
    assert list(STUDENT_TYPES) == ["BKT-like", "Learning-curve"]
    assert list(ALL_STUDENT_TYPES)[:2] == list(STUDENT_TYPES)
    assert len(ALL_STUDENT_TYPES) == 12
    assert "Learning-curve, impatient" in ALL_STUDENT_TYPES


def test_fast_and_slow_learners_draw_twice_and_half_the_usual_learning():
    course = tiny_course()
    for kind in (BktStudent, CurveStudent):
        usual = kind(course, np.random.default_rng(3))._learn
        fast = kind(course, np.random.default_rng(3), FAST_LEARNERS)._learn
        slow = kind(course, np.random.default_rng(3), SLOW_LEARNERS)._learn
        assert fast == pytest.approx(2 * usual)
        assert slow == pytest.approx(usual / 2)


def test_a_fast_curve_student_learns_more_from_the_same_steps_than_a_slow_one():
    course = tiny_course()
    known = {}
    for name, profile in (("fast", FAST_LEARNERS), ("usual", DEFAULT_PROFILE)):
        known[name] = CurveStudent(course, np.random.default_rng(3), profile)
    known["slow"] = CurveStudent(course, np.random.default_rng(3), SLOW_LEARNERS)
    for student in known.values():
        for _ in range(4):
            student.answer(step_on(course, "c"), START)
    assert known["fast"].knowledge()["c"] > known["usual"].knowledge()["c"]
    assert known["usual"].knowledge()["c"] > known["slow"].knowledge()["c"]


def count_right(student: BktStudent, course: Course, knows_a: bool) -> int:
    """Right answers in 200 steps on "a", keeping the student's knowledge of "a" fixed."""
    right = 0
    for _ in range(200):
        student._known["a"] = knows_a  # set the hidden truth directly, every time
        right += student.answer(step_on(course, "a"), START)
    return right


def test_a_guesser_guesses_right_and_slips_more_often():
    course = tiny_course()
    usual = BktStudent(course, np.random.default_rng(5))
    guesser = BktStudent(course, np.random.default_rng(5), GUESSERS)
    assert count_right(guesser, course, knows_a=False) > count_right(usual, course, False)
    assert count_right(guesser, course, knows_a=True) < count_right(usual, course, True)


def test_a_quick_forgetter_curve_student_forgets_faster():
    course = tiny_course()
    usual = CurveStudent(course, np.random.default_rng(3))
    forgetter = CurveStudent(course, np.random.default_rng(3), QUICK_FORGETTERS)
    for student in (usual, forgetter):
        for _ in range(10):
            student.answer(step_on(course, "c"), START)
    later = START + timedelta(days=5)
    assert forgetter.knowledge_at(later)["c"] < usual.knowledge_at(later)["c"]


def test_a_quick_forgetter_bkt_student_forgets_a_skill_left_alone():
    course = tiny_course()
    for profile, still_knows in ((DEFAULT_PROFILE, True), (QUICK_FORGETTERS, False)):
        student = BktStudent(course, np.random.default_rng(5), profile)
        student._known = {"a": True, "b": False, "c": False}
        student.answer(step_on(course, "c"), START)
        student.answer(step_on(course, "c"), START + timedelta(days=60))
        assert student.knows("a", START + timedelta(days=60)) is still_knows


def test_a_profile_whose_guess_and_slip_add_to_one_is_refused():
    with pytest.raises(ValueError):
        StudentProfile(guess=(0.4, 0.6), slip=(0.2, 0.4))
    with pytest.raises(ValueError):
        StudentProfile(patience=0)


# Students who quit (step T10)


def always_p(problem_id: str):
    """A policy that always gives the one problem `problem_id`."""
    return lambda *_: [problem_id]


def test_a_student_who_misses_too_often_in_a_row_quits_and_keeps_what_they_knew():
    course = tiny_course()
    student = ScriptedStudent(course, wrong_skills={"a", "b", "c"}, patience=3)
    result = run_student(course, student, engine_policy, max_steps=400, start=START)
    assert result.quit_at_step == 3
    assert result.steps_done == 3
    assert result.patience == 3
    # Every later checkpoint keeps the knowledge they had when they quit.
    assert result.knowledge_at_checkpoint == {steps: 0.0 for steps in CHECKPOINTS}
    assert result.knowledge_at_end == 0.0
    assert result.steps_to_all_known is None


def test_a_right_answer_resets_the_run_of_misses():
    course = tiny_course()
    student = ScriptedStudent(course, wrong_skills={"c"}, patience=2)
    result = run_student(course, student, always_p("p2"), max_steps=60, start=START)
    assert result.quit_at_step is None  # p2 is "a" (right), then "c" (wrong), over and over
    assert result.steps_done >= 60


def test_a_new_day_resets_the_run_of_misses():
    # p1 has 2 steps and a student does 6 problems a day: 12 misses a day at most.
    course = tiny_course()
    patient = ScriptedStudent(course, wrong_skills={"a", "b", "c"}, patience=13)
    result = run_student(course, patient, always_p("p1"), max_steps=60, start=START)
    assert result.quit_at_step is None
    impatient = ScriptedStudent(course, wrong_skills={"a", "b", "c"}, patience=12)
    result = run_student(course, impatient, always_p("p1"), max_steps=60, start=START)
    assert result.quit_at_step == 12


def test_a_student_with_no_patience_limit_never_quits():
    course = tiny_course()
    student = ScriptedStudent(course, wrong_skills={"a", "b", "c"})
    result = run_student(course, student, engine_policy, max_steps=60, start=START)
    assert result.quit_at_step is None
    assert result.patience is None


def test_impatient_kinds_are_impatient_and_the_others_are_not():
    course = tiny_course()
    for kind, make_student in ALL_STUDENT_TYPES.items():
        student = make_student(course, np.random.default_rng(1))
        expected = IMPATIENT.patience if "impatient" in kind else None
        assert student.patience == expected


# The report for every kind (step T10)


def test_the_full_report_names_every_kind_and_counts_who_quit():
    course = tiny_course()
    results = compare(course, students=2, seed=1, max_steps=60, types=ALL_STUDENT_TYPES)
    assert {kind for kind, _ in results} == set(ALL_STUDENT_TYPES)
    report = format_report(course, results)
    for kind in ALL_STUDENT_TYPES:
        assert kind in report
    assert "Quit:" in report
    summary = format_summary(results)
    for kind in ALL_STUDENT_TYPES:
        assert kind in summary
    assert "Beats Random" in summary and "Beats Expert" in summary


def test_the_usual_report_has_no_new_kinds_and_no_quitting():
    course = tiny_course()
    report = format_report(course, compare(course, students=2, seed=1, max_steps=60))
    assert "Quit" not in report
    assert "fast learners" not in report


def test_the_command_runs_every_kind(capsys, tiny_file):
    main(["--types", "all", "--students", "1", "--max-steps", "50", "--course", tiny_file])
    printed = capsys.readouterr().out
    assert "Learning-curve, impatient" in printed
    assert "Beats Random" in printed


def test_the_command_refuses_an_unknown_set_of_kinds():
    with pytest.raises(SystemExit):
        main(["--types", "nonsense", "--course", str(COURSE)])


# Review fixes for step T10


def test_no_two_students_share_random_numbers_across_nearby_seeds():
    # Before this fix, seed 1's impatient students were seed 2's usual students.
    first_draws = []
    for seed in (1, 2, 3):
        for kind_number in range(len(ALL_STUDENT_TYPES)):
            for number in range(5):
                student_seed, order_seed = _seeds(seed, kind_number, number)
                first_draws.append(np.random.default_rng(student_seed).random())
                first_draws.append(np.random.default_rng(order_seed).random())
    assert len(set(first_draws)) == len(first_draws)


def test_the_usual_kinds_keep_their_old_seeds():
    assert _seeds(1, 0, 3) == (100_003, 1_100_003)
    assert _seeds(7, 1, 0) == (710_000, 1_710_000)


def test_a_quick_forgetter_bkt_student_has_already_forgotten_before_answering():
    # The over-practice check asks knows() before the day's first answer, so the
    # forgetting must already have happened by then.
    course = tiny_course()
    student = BktStudent(course, np.random.default_rng(5), QUICK_FORGETTERS)
    student._known = {"a": True, "b": False, "c": False}
    student.answer(step_on(course, "c"), START)
    assert student.knows("a", START + timedelta(days=60)) is False
    usual = BktStudent(course, np.random.default_rng(5))
    usual._known = {"a": True, "b": False, "c": False}
    usual.answer(step_on(course, "c"), START)
    assert usual.knows("a", START + timedelta(days=60)) is True


def test_beats_says_yes_no_tie_or_nothing_to_compare():
    assert _beats(0.5, 0.4) == "yes"
    assert _beats(0.4, 0.5) == "no"
    assert _beats(0.5, 0.5) == "tie"
    assert _beats(None, 0.5) == "-"
    assert _beats(0.5, None) == "-"


def made_run(finished: int | None, known: float, quit_at: int | None = None) -> RunResult:
    """A hand-made result: steps to know everything, the same knowledge at every
    checkpoint, and when the student quit."""
    return RunResult(
        steps_to_all_known=finished,
        knowledge_at_checkpoint={steps: known for steps in CHECKPOINTS},
        patience=6,
        quit_at_step=quit_at,
    )


def test_the_summary_gives_the_right_verdict_in_the_right_column():
    results = {
        # Engine: 2 finished, knowledge 0.504 (shown as 0.50).
        ("Kind", "Engine"): [made_run(10, 0.504), made_run(20, 0.504), made_run(None, 0.504)],
        # Random: 1 finished, knowledge 0.496 (also 0.50: a tie once rounded).
        ("Kind", "Random"): [made_run(10, 0.496), made_run(None, 0.496), made_run(None, 0.496)],
        # Expert: 3 finished, knowledge 0.70.
        ("Kind", "Expert"): [made_run(10, 0.7), made_run(10, 0.7), made_run(10, 0.7)],
    }
    lines = format_summary(results).splitlines()
    finished = next(line for line in lines if line.strip().startswith("Finished"))
    assert finished.split() == ["Finished", "2", "1", "3", "yes", "no"]
    known = next(line for line in lines if line.strip().startswith("Known @100"))
    assert known.split() == ["Known", "@100", "0.50", "0.50", "0.70", "tie", "no"]


def test_the_quit_lines_count_who_quit_and_how_far_they_got():
    runs = {
        "Engine": [made_run(None, 0, 5), made_run(None, 0, 30), made_run(None, 0)],
        "Random": [made_run(None, 0), made_run(None, 0), made_run(None, 0)],
        "Expert": [made_run(None, 0, 4), made_run(None, 0, 9), made_run(None, 0, 25)],
    }
    assert _quit_lines(runs, 3) == [
        "  Quit: Engine 2 of 3, median steps before quitting 5, 1 within the first 20 steps.",
        "  Quit: Random 0 of 3, median steps before quitting -, 0 within the first 20 steps.",
        "  Quit: Expert 3 of 3, median steps before quitting 9, 2 within the first 20 steps.",
    ]


def test_the_kind_names_read_well_before_the_word_students():
    for kind in ALL_STUDENT_TYPES:
        assert not kind.endswith("s"), kind  # not "fast learners students"


def test_the_note_on_quitting_matches_the_code(capsys, tiny_file):
    main(["--types", "all", "--students", "1", "--max-steps", "20", "--course", tiny_file])
    printed = capsys.readouterr().out
    assert "quits before knowing every skill does not count as finished" in printed


# Head start (T11f): the transfer test.


def ability_course() -> Course:
    """The tiny course, with an ability named on every step: "a" steps pick the idea,
    "b" steps work it out and "c" steps read a graph."""
    abilities = {"a": "pick_the_idea", "b": "work_it_out", "c": "read_a_graph"}
    course = tiny_course()
    for problem in course.problems:
        problem.steps = [
            step.model_copy(update={"ability": abilities[step.skill]}) for step in problem.steps
        ]
    return course


def test_with_no_transfer_and_head_start_off_the_students_are_the_usual_ones():
    course = ability_course()
    usual = compare(course, students=3, seed=11, max_steps=120)
    tested = compare_transfer(course, students=3, seed=11, max_steps=120)

    for model in STUDENT_TYPES:
        expected = [(r.steps_to_all_known, r.over_practice) for r in usual[(model, "Engine")]]
        found = [(r.steps_to_all_known, r.over_practice) for r in tested[(model, 0.0, "off")]]
        assert found == expected
    assert {key[1] for key in tested} == set(TRUE_TRANSFERS)
    assert {key[2] for key in tested} == {"off", "on"}


def test_a_student_with_no_rise_draws_the_same_numbers_as_before():
    course = ability_course()
    for kind in (BktStudent, CurveStudent):
        usual_rng, rise_rng = np.random.default_rng(5), np.random.default_rng(5)
        usual = kind(course, usual_rng)
        no_rise = kind(course, rise_rng, true_rise={"a": 0.0, "b": 0.0, "c": 0.0})
        assert usual.knowledge_at(START) == no_rise.knowledge_at(START)
        assert usual_rng.random() == rise_rng.random()  # the same draws were used up


def test_a_curve_student_s_true_start_rises_by_exactly_the_rise():
    course = ability_course()
    student = CurveStudent(course, np.random.default_rng(5), true_rise={"b": 0.2})

    known = student.knowledge_at(START)

    assert known["b"] == pytest.approx(simulate._logistic(simulate.CURVE_START) + 0.2)
    assert known["c"] == pytest.approx(simulate._logistic(simulate.CURVE_START))


def test_bkt_students_with_a_rise_know_more_skills_at_the_start():
    course = ability_course()
    rise = {"a": 0.3, "b": 0.3, "c": 0.3}
    known_without = known_with = 0
    for seed in range(300):
        known_without += sum(BktStudent(course, np.random.default_rng(seed)).knowledge().values())
        raised = BktStudent(course, np.random.default_rng(seed), true_rise=rise)
        known_with += sum(raised.knowledge().values())

    assert known_with > known_without + 150  # about 0.4 x 900 against 0.1 x 900


def test_a_curve_student_never_forgets_below_where_they_arrived():
    course = ability_course()
    student = CurveStudent(course, np.random.default_rng(5), true_rise={"c": 0.2})
    arrived = student.knowledge_at(START)["c"]
    student.answer(step_on(course, "c"), START)

    long_after = student.knowledge_at(START + timedelta(days=200))["c"]

    assert long_after == pytest.approx(arrived)


def test_the_ability_readings_are_noisy_copies_of_the_hidden_strengths():
    course = ability_course()
    strengths, readings = ability_draws(course, 42)

    assert set(strengths) == set(readings) == {"pick_the_idea", "work_it_out", "read_a_graph"}
    assert all(ABILITY_STRENGTH[0] <= value <= ABILITY_STRENGTH[1] for value in strengths.values())
    assert all(0 <= value <= 1 for value in readings.values())
    assert readings != strengths
    assert ability_draws(course, 42) == (strengths, readings)
    assert ability_draws(course, 43) != (strengths, readings)


def test_the_true_rise_follows_the_strength_of_a_skill_s_abilities():
    course = ability_course()
    strengths = {"pick_the_idea": 0.9, "work_it_out": 0.5, "read_a_graph": 0.1}

    rise = true_rise(course, strengths, 0.25)

    assert rise["a"] == pytest.approx(0.25 * 0.8)
    assert rise["b"] == pytest.approx(0.25 * 0.4)
    assert rise["c"] == pytest.approx(0.0)
    assert true_rise(course, strengths, 0.0) == {"a": 0.0, "b": 0.0, "c": 0.0}


def transfer_runs(off_on: dict[float, tuple[tuple, tuple]]) -> dict:
    """Hand-made transfer results for both models: true transfer -> ((finished,
    known) with head start off, the same with it on), 2 students each."""
    results = {}
    for model in STUDENT_TYPES:
        for transfer, settings in off_on.items():
            for setting, (finished, known) in zip(("off", "on"), settings, strict=True):
                runs = [made_run(10 if n < finished else None, known) for n in range(2)]
                results[(model, transfer, setting)] = runs
    return results


def test_the_verdict_turns_head_start_on_only_if_it_helps_and_costs_nothing():
    helps = transfer_runs({0.0: ((1, 0.50), (1, 0.50)), 0.25: ((1, 0.50), (2, 0.55))})
    no_help = transfer_runs({0.0: ((1, 0.50), (1, 0.50)), 0.25: ((1, 0.50), (1, 0.50))})
    costs = transfer_runs({0.0: ((1, 0.50), (1, 0.48)), 0.25: ((1, 0.50), (2, 0.55))})
    tie = transfer_runs({0.0: ((1, 0.50), (1, 0.49)), 0.25: ((1, 0.50), (2, 0.55))})

    assert transfer_verdict({1: helps, 7: helps})[0] is True
    assert transfer_verdict({1: no_help, 7: no_help})[0] is False
    assert transfer_verdict({1: costs, 7: helps})[0] is False  # a 0.02 drop at transfer 0
    assert transfer_verdict({1: tie, 7: tie})[0] is True  # a 0.01 drop is a tie
    on, lines = transfer_verdict({1: helps, 7: costs})
    assert on is False
    assert any("costs" in line for line in lines)


def test_the_verdict_needs_no_cost_even_where_head_start_helps():
    # With transfer, more finished but a 0.02 drop in knowledge is not help.
    mixed = transfer_runs({0.0: ((1, 0.50), (1, 0.50)), 0.25: ((1, 0.50), (2, 0.48))})

    on, lines = transfer_verdict({1: mixed, 7: mixed})

    assert on is False
    assert any("costs" in line and "gains" in line for line in lines)


def over_practice_runs(over_on: int) -> dict:
    """Hand-made results where only over-practice can differ: 10 counted steps per
    student, 5 of them over-practice with head start off, `over_on` with it on."""
    results = {}
    for model in STUDENT_TYPES:
        for transfer in (0.0, 0.25):
            for setting in ("off", "on"):
                over = over_on if (setting == "on" and transfer > 0) else 5
                run = made_run(10, 0.5)
                run.counted_steps, run.over_practice = 10, over
                results[(model, transfer, setting)] = [run, run]
    return results


def test_less_over_practice_alone_counts_as_help():
    assert transfer_verdict({1: over_practice_runs(3)})[0] is True
    assert transfer_verdict({1: over_practice_runs(5)})[0] is False


def test_every_rule_line_shows_both_costs_and_gains():
    # At transfer 0, on can only beat off by chance: say so instead of hiding it.
    both_ways = transfer_runs({0.0: ((1, 0.50), (2, 0.48)), 0.25: ((1, 0.50), (2, 0.55))})

    on, lines = transfer_verdict({1: both_ways})

    assert on is False
    zero = [line for line in lines if "true transfer 0.0" in line]
    assert zero and all("costs" in line and "gains" in line for line in zero)
    assert any("chance" in line for line in lines)
    assert not any("costs nothing measurable" in line for line in lines)


def test_the_on_runs_use_the_head_start_and_the_off_runs_do_not(monkeypatch):
    course = ability_course()
    given = []
    real = simulate.run_student

    def recording(course, student, policy, max_steps, start, **more):
        given.append(more.get("starts"))
        return real(course, student, policy, max_steps, start, **more)

    monkeypatch.setattr(simulate, "run_student", recording)
    compare_transfer(course, students=1, seed=3, max_steps=10, transfers=(0.0,))

    # One student of each kind: off then on.
    for kind_number in range(len(STUDENT_TYPES)):
        student_seed, _ = simulate._seeds(3, kind_number, 0)
        expected = simulate.head_start(course, ability_draws(course, student_seed)[1])
        assert expected  # the draws do raise some starts
        off, on = given[2 * kind_number], given[2 * kind_number + 1]
        assert off is None
        assert on == expected


def test_seeds_without_transfer_is_refused(capsys):
    with pytest.raises(SystemExit):
        main(["--seeds", "1", "7", "--students", "1", "--course", str(COURSE)])
    assert "--seeds" in capsys.readouterr().err


def test_the_transfer_report_shows_off_and_on_for_each_model_and_transfer():
    course = ability_course()
    results = compare_transfer(course, students=2, seed=3, max_steps=60)

    report = format_transfer_report(results)

    for model in STUDENT_TYPES:
        for transfer in TRUE_TRANSFERS:
            assert f"{model} students, true transfer {transfer}" in report
    assert report.count("  Off ") == report.count("  On ") == 2 * len(TRUE_TRANSFERS)


def test_the_transfer_command_runs_and_gives_a_verdict(capsys, tiny_file):
    main(
        ["--transfer", "--seeds", "1", "2", "--students", "1", "--max-steps", "30"]
        + ["--course", tiny_file]
    )
    printed = capsys.readouterr().out

    assert "Seed 1" in printed and "Seed 2" in printed
    assert "Verdict:" in printed
