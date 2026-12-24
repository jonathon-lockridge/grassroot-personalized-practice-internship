"""Checks for the course shapes, the loader and the course checker (step T1a)."""

import json
import re
from pathlib import Path

import pytest

# The real course file, and a copy with push_cart's numbers frozen, so the rule
# checks below can break an ordinary problem (see plain_course.py).
from plain_course import COURSE, REAL_COURSE

from practice_engine.checking import check_answer
from practice_engine.generation_checks import hint_pointers, rule_faults
from practice_engine.models import (
    Course,
    NumberRange,
    Problem,
    Step,
    fill_problem,
    general_skills,
    generated_file,
    is_template,
    load_course,
    validate_course,
)


def test_physics_course_is_full_size_and_sound() -> None:
    course = load_course(REAL_COURSE)

    assert len(course.skills) >= 8
    assert len(course.problems) >= 10
    kinds_used = {step.kind for problem in course.problems for step in problem.steps}
    assert kinds_used == {"choice", "number", "order", "expression"}
    # Every difficulty is used, so the engine can move a student up or down.
    assert {problem.difficulty for problem in course.problems} == {1, 2, 3}
    assert validate_course(course) == []


def spring_launch(course: Course):
    """Problem spring_launch, whose step 2 puts items in order."""
    return next(problem for problem in course.problems if problem.id == "spring_launch")


# The three broken copies that TODO T1a names.


def test_step_naming_a_missing_skill_is_reported() -> None:
    course = load_course(COURSE)
    course.problems[0].steps[0].skill = "does_not_exist"

    complaints = validate_course(course)

    # At least one complaint should mention the made-up skill id.
    assert any("does_not_exist" in complaint for complaint in complaints)


def test_prerequisite_loop_is_reported() -> None:
    course = load_course(COURSE)
    first, second = course.skills[0], course.skills[1]
    first.prerequisites = [second.id]
    second.prerequisites = [first.id]

    complaints = validate_course(course)

    # At least one complaint should mention the loop.
    assert any("loop" in complaint for complaint in complaints)


def test_choice_answer_must_be_one_of_the_options() -> None:
    course = load_course(COURSE)
    # The first step anywhere in the course whose kind is "choice".
    choice_step = next(
        step for problem in course.problems for step in problem.steps if step.kind == "choice"
    )
    choice_step.answer = "Something not offered"

    complaints = validate_course(course)

    # At least one complaint should say the answer is not among the options.
    assert any("not one of the options" in complaint for complaint in complaints)


# One row per remaining rule: how to break the course, and words the complaint must
# contain. Each row becomes its own test.
OTHER_BREAKAGES = [
    ("empty course", lambda c: (c.skills.clear(), c.problems.clear()), "no skills"),
    ("bad skill id", lambda c: setattr(c.skills[0], "id", "Kinetic Energy"), "lowercase"),
    ("empty problem id", lambda c: setattr(c.problems[0], "id", ""), "lowercase"),
    ("empty skill name", lambda c: setattr(c.skills[0], "name", "   "), "empty name"),
    ("missing prerequisite", lambda c: setattr(c.skills[1], "prerequisites", ["nope"]), "nope"),
    (
        "unused skill",
        lambda c: c.skills.append(c.skills[0].model_copy(update={"id": "spare", "name": "Spare"})),
        "never be practiced",
    ),
    (
        "difficulty 4",
        lambda c: setattr(c.problems[0], "difficulty", 4),
        "difficulty must be 1, 2 or 3",
    ),
    ("no steps", lambda c: c.problems[0].steps.clear(), "no steps"),
    ("blank prompt", lambda c: setattr(c.problems[0].steps[0], "prompt", "  "), "prompt"),
    ("blank hint", lambda c: setattr(c.problems[0].steps[0], "hint", ""), "hint is empty"),
    (
        "unknown kind",
        lambda c: setattr(c.problems[0].steps[0], "kind", "essay"),
        "kind must be one of",
    ),
    (
        "options on a number step",
        lambda c: setattr(c.problems[0].steps[1], "options", ["a", "b"]),
        "only 'choice' steps",
    ),
    (
        "one option",
        lambda c: setattr(c.problems[0].steps[0], "options", ["Mechanical energy is conserved"]),
        "at least 2 options",
    ),
    (
        "repeated option",
        lambda c: setattr(
            c.problems[0].steps[0], "options", ["Momentum is conserved", "momentum is conserved "]
        ),
        "more than once",
    ),
    ("quoted number", lambda c: setattr(c.problems[0].steps[1], "answer", "5"), "without quotes"),
    (
        "true as a number",
        lambda c: setattr(c.problems[0].steps[1], "answer", True),
        "without quotes",
    ),
    (
        "too many decimals",
        lambda c: setattr(c.problems[0].steps[1], "answer", 3.14159),
        "more than two decimals",
    ),
    (
        "tolerance on a choice step",
        lambda c: setattr(c.problems[0].steps[0], "tolerance", 0.1),
        "only 'number' steps may have a tolerance",
    ),
    (
        "zero tolerance",
        lambda c: setattr(c.problems[0].steps[1], "tolerance", 0),
        "tolerance must be a number above 0",
    ),
    (
        "one item to order",
        lambda c: setattr(spring_launch(c).steps[1], "answer", ["only one"]),
        "at least 2 items",
    ),
    (
        "repeated item to order",
        lambda c: setattr(spring_launch(c).steps[1], "answer", ["Same", "same"]),
        "more than once",
    ),
    ("empty problem title", lambda c: setattr(c.problems[0], "title", " "), "empty title"),
    (
        "repeated problem title",
        lambda c: setattr(c.problems[1], "title", c.problems[0].title),
        "share the title",
    ),
    (
        "feedback on a number step",
        lambda c: setattr(c.problems[0].steps[1], "feedback", {"30": "Check the units."}),
        "only 'choice' steps may have feedback",
    ),
    (
        "feedback for an option that is not offered",
        lambda c: c.problems[0].steps[0].feedback.update({"Not offered": "Why not."}),
        "'Not offered', which is not one of the options",
    ),
    (
        "feedback for the correct answer",
        lambda c: (
            c.problems[0]
            .steps[0]
            .feedback.update({c.problems[0].steps[0].answer: "This one is right."})
        ),
        "feedback is given for the correct answer",
    ),
    (
        "missing feedback for a wrong option",
        lambda c: (
            c.problems[0]
            .steps[0]
            .feedback.pop(
                "Conservation of momentum (total momentum stays constant with no outside force)"
            )
        ),
        "wrong option 'Conservation of momentum (total momentum stays constant with no outside "
        "force)' needs a feedback message",
    ),
]


@pytest.mark.parametrize(
    ("name", "break_course", "expected_words"),
    OTHER_BREAKAGES,
    ids=[row[0] for row in OTHER_BREAKAGES],
)
def test_other_rules_are_enforced(name: str, break_course, expected_words: str) -> None:
    course = load_course(COURSE)
    break_course(course)

    complaints = validate_course(course)

    assert any(expected_words in complaint for complaint in complaints), (name, complaints)


# The loader's own messages, for files a person could easily write by hand.


def _write_variant(tmp_path: Path, change) -> Path:
    """Copy the course as plain data, let `change` alter it, and save it to a file."""
    data = json.loads(COURSE.read_text())
    change(data)
    path = tmp_path / "course.json"
    path.write_text(json.dumps(data))
    return path


def test_missing_field_is_reported_counting_from_one(tmp_path: Path) -> None:
    path = _write_variant(tmp_path, lambda d: d["problems"][1]["steps"][2].pop("hint"))

    with pytest.raises(ValueError) as error:
        load_course(path)

    assert "problem 2, step 3, 'hint': is missing" in str(error.value)


def test_missing_problem_title_is_reported(tmp_path: Path) -> None:
    path = _write_variant(tmp_path, lambda d: d["problems"][0].pop("title"))

    with pytest.raises(ValueError) as error:
        load_course(path)

    assert "problem 1, 'title': is missing" in str(error.value)


def test_misspelled_field_name_is_reported(tmp_path: Path) -> None:
    path = _write_variant(
        tmp_path, lambda d: d["skills"][1].update(prerequisite=d["skills"][1].pop("prerequisites"))
    )

    with pytest.raises(ValueError) as error:
        load_course(path)

    assert "skill 2, 'prerequisite': is not a field name we know" in str(error.value)


def test_broken_json_is_reported_with_a_line_number(tmp_path: Path) -> None:
    path = tmp_path / "course.json"
    path.write_text('{\n  "id": "ap-physics-c-energy-momentum",,\n}')

    with pytest.raises(ValueError) as error:
        load_course(path)

    assert "not valid JSON" in str(error.value)
    assert "line 2" in str(error.value)


def test_a_course_can_also_be_built_in_code() -> None:
    # The shapes work without a file too, which later steps will rely on.
    course = Course(id="demo", title="Demo", skills=[], problems=[])

    assert validate_course(course) == ["The course has no skills.", "The course has no problems."]


# Units and lessons (decided 2026-11-26): a course follows its own curriculum.


def test_physics_course_lessons_follow_the_curriculum() -> None:
    course = load_course(REAL_COURSE)
    lesson_of = {
        skill: lesson.title
        for unit in course.units
        for lesson in unit.lessons
        for skill in lesson.skills
    }

    # Every skill but the one used in every problem is taught in exactly one lesson.
    assert set(lesson_of) == {skill.id for skill in course.skills} - {"choose_principle"}
    assert lesson_of["gravitational_energy"].startswith("6.6")
    assert lesson_of["center_of_mass"].startswith("2.1")
    assert all(lesson.notes for unit in course.units for lesson in unit.lessons)


# Where written problems are kept: one place, for the server and the writing command.


def test_written_problems_are_kept_in_the_data_folder_by_course_folder(tmp_path) -> None:
    kept = tmp_path / "generated" / "test-history" / "problems.json"

    assert generated_file(tmp_path, "test-history") == kept


# General skills (decided 2026-11-29): the course file says which skills are
# practiced across lessons, instead of the engine counting which are in every problem.


def test_a_general_skill_needs_no_lesson() -> None:
    course = load_course(REAL_COURSE)

    assert general_skills(course) == {"choose_principle"}
    assert validate_course(course) == []


def test_an_ordinary_skill_outside_every_lesson_is_refused() -> None:
    course = load_course(COURSE)
    next(s for s in course.skills if s.id == "choose_principle").general = False

    assert any("choose_principle" in c for c in validate_course(course))


def test_a_problem_written_by_hand_is_not_marked_generated() -> None:
    course = load_course(REAL_COURSE)

    assert not any(problem.generated for problem in course.problems)


def test_a_course_without_units_is_still_sound() -> None:
    course = load_course(COURSE)
    course.units = []

    assert validate_course(course) == []


@pytest.mark.parametrize(
    ("name", "break_course", "expected_words"),
    [
        ("unknown skill", lambda c: c.units[0].lessons[0].skills.append("nope"), "'nope'"),
        (
            "skill in two lessons",
            lambda c: c.units[1].lessons[0].skills.append(c.units[1].lessons[1].skills[0]),
            "in two lessons",
        ),
        ("no skills", lambda c: c.units[0].lessons[0].skills.clear(), "teaches no skills"),
        ("bad id", lambda c: setattr(c.units[0].lessons[0], "id", "2.1"), "Lesson id '2.1'"),
        (
            "repeated id",
            lambda c: setattr(c.units[0].lessons[1], "id", c.units[0].lessons[0].id),
            "used more than once",
        ),
        ("empty title", lambda c: setattr(c.units[0], "title", " "), "Unit 1 has an empty title"),
        ("no lessons", lambda c: c.units[0].lessons.clear(), "Unit 1 has no lessons"),
        ("empty note", lambda c: c.units[0].lessons[0].notes.append(""), "empty note"),
        (
            "only everywhere skills",
            lambda c: setattr(c.units[0].lessons[0], "skills", ["choose_principle"]),
            "nothing of its own",
        ),
    ],
)
def test_lesson_rules_are_enforced(name: str, break_course, expected_words: str) -> None:
    course = load_course(COURSE)
    break_course(course)

    complaints = validate_course(course)

    assert any(expected_words in complaint for complaint in complaints), (name, complaints)


# Templates (decided 2026-11-27): numbers change from one variant to the next.


def work_problem(course: Course, problem_id: str = "drag_crate"):
    return next(problem for problem in course.problems if problem.id == problem_id)


def test_a_template_is_filled_in_the_same_way_for_the_same_variant() -> None:
    problem = work_problem(load_course(COURSE))

    first, again, other = (
        fill_problem(problem, 7),
        fill_problem(problem, 7),
        fill_problem(problem, 8),
    )

    assert is_template(problem)
    assert first == again
    assert "{" not in first.prompt and "{" not in first.steps[2].prompt
    assert isinstance(first.steps[2].answer, float) and first.steps[2].tolerance > 0
    assert (first.prompt, first.steps[2].answer) != (other.prompt, other.steps[2].answer)


def test_the_work_lesson_problems_are_templates_at_ap_level() -> None:
    course = load_course(REAL_COURSE)
    lesson = next(x for u in course.units for x in u.lessons if x.id == "3_2_work")
    problems = [p for p in course.problems if {s.skill for s in p.steps} & set(lesson.skills)]
    kinds = {s.kind for p in problems if is_template(p) for s in p.steps}

    assert sum(is_template(p) for p in problems) >= 4
    assert "expression" in kinds  # "derive an expression", as AP questions ask
    assert any(p.graph is not None for p in problems)  # reading a graph


def work_lesson_templates() -> list:
    course = load_course(REAL_COURSE)
    lesson = next(x for u in course.units for x in u.lessons if x.id == "3_2_work")
    return [
        p
        for p in course.problems
        if is_template(p) and {s.skill for s in p.steps} & set(lesson.skills)
    ]


def test_every_work_lesson_step_says_why_its_answer_is_right() -> None:
    # Asked for in my 3.2 tryout: explain a right answer, not only a wrong one.
    for problem in work_lesson_templates():
        for position, step in enumerate(problem.steps, start=1):
            assert step.explanation, f"{problem.id} step {position} has no explanation"


def test_a_work_lesson_hint_never_shows_its_own_answer() -> None:
    # From my 3.2 tryout: a hint that works the numbers out gives the answer away.
    # The house rules for AI-written problems (T7c) check this, in every variant.
    for problem in work_lesson_templates():
        assert rule_faults(problem) == [], problem.id


PHYSICS_PROBLEMS = [p.id for p in load_course(REAL_COURSE).problems]


def physics_problem(problem_id: str) -> Problem:
    """A hand-written physics problem as a student sees it, its {blanks} filled in."""
    problem = next(p for p in load_course(REAL_COURSE).problems if p.id == problem_id)
    return fill_problem(problem, 1) if is_template(problem) else problem


def numbers_in(text: str) -> set[float]:
    """The numbers written in a text, leaving out ones that only name a step ("step 2")."""
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", re.sub(r"\bstep \d+", "", text))}


# Every hand-written physics problem (decided 2026-12-23 for six, 2026-12-24 for the rest).
@pytest.mark.parametrize("problem_id", PHYSICS_PROBLEMS)
def test_a_physics_hint_does_not_give_its_answer_away(problem_id: str) -> None:
    problem = physics_problem(problem_id)
    # No word that only the right option has, and no hint that is its answer.
    assert hint_pointers(problem) == {}
    assert [fault for fault in rule_faults(problem) if "hint" in fault] == []
    worked_out = [
        f"step {position}: {step.hint}"
        for position, step in enumerate(problem.steps, start=1)
        # A sum done for the student, like "60 × 0.80 = 40 × v" or "72 + 36", or a
        # number the question didn't give, like "which is 18 at x = 2".
        if re.search(r"[\d.)²]\s*[×+/]\s*[\d(]", step.hint)
        or not numbers_in(step.hint) <= numbers_in(f"{problem.prompt} {step.prompt}")
    ]
    assert worked_out == []


def names_the_answer(problem: Problem, step: Step, message: str) -> bool:
    """Whether a message about a wrong option names the right one: its text, its name
    (such as "work-energy"), "K + U" for energy conservation, or a telling word ("force"
    is in every message about a force, so it tells nothing)."""
    said = message.casefold()
    name = step.answer.split(" (")[0].casefold().removesuffix(" theorem")
    as_hint = problem.model_copy(update={"steps": [step.model_copy(update={"hint": message})]})
    telling = {word for words in hint_pointers(as_hint).values() for word in words} - {"force"}
    return (
        name in said
        or (name == "conservation of mechanical energy" and "k + u" in said)
        or telling != set()
    )


@pytest.mark.parametrize("problem_id", PHYSICS_PROBLEMS)
def test_a_physics_wrong_answer_message_does_not_name_the_right_option(problem_id: str) -> None:
    # The message shows before the second try (decided 2026-12-24).
    problem = physics_problem(problem_id)
    naming = [
        f"step {position}, {option}: {message}"
        for position, step in enumerate(problem.steps, start=1)
        for option, message in (step.feedback or {}).items()
        if names_the_answer(problem, step, message)
    ]
    assert naming == []


def test_the_explosion_energy_can_be_rounded_to_two_figures() -> None:
    # 108 J, or 110 J to the two figures the question's numbers have (decided 2026-12-23).
    problem = next(p for p in load_course(REAL_COURSE).problems if p.id == "explosion")
    right = {typed: check_answer(problem.steps[4], typed) for typed in (108, 110, 105, 72, 111)}

    assert right == {108: True, 110: True, 105: False, 72: False, 111: False}


def test_the_work_lesson_does_not_always_start_from_the_same_principle() -> None:
    # Decided 2026-11-29: mostly work-energy, since this is 3.2, but not always, so the
    # first step asks you to read what is being found instead of being a giveaway.
    answers = [p.steps[0].answer for p in work_lesson_templates()]
    work_energy = "Work-energy theorem (net work equals change in kinetic energy)"

    assert answers.count(work_energy) > len(answers) / 2
    assert len(set(answers)) > 1


def test_an_empty_explanation_is_refused() -> None:
    course = load_course(COURSE)
    course.problems[0].steps[0].explanation = "  "

    assert any("explanation is empty" in c for c in validate_course(course))


def test_a_drag_crate_variant_has_physically_sound_numbers() -> None:
    problem = work_problem(load_course(COURSE))
    for variant in range(1, 200):
        filled = fill_problem(problem, variant)
        rope, friction, speed = (
            filled.steps[2].answer,
            filled.steps[5].answer,
            filled.steps[7].answer,
        )
        assert rope > -friction > 0  # it starts moving, and friction takes away energy
        assert speed > 0


@pytest.mark.parametrize(
    ("name", "change", "expected_words"),
    [
        ("missing number", lambda p: p.values.update({"oops": "nope*2"}), "variant 1"),
        ("bad range", lambda p: setattr(p.numbers["m"], "step", 0), "step above 0"),
        ("unknown blank", lambda p: setattr(p, "prompt", "A {nope} kg box"), "no value"),
        ("bad formula answer", lambda p: setattr(p.steps[1], "answer", "m*g -"), "cannot be read"),
        ("unused symbol", lambda p: p.steps[1].symbols.append("d"), "not in the answer"),
        (
            "symbols on a number step",
            lambda p: setattr(p.steps[2], "symbols", ["m"]),
            "only 'expression'",
        ),
    ],
)
def test_template_rules_are_enforced(name: str, change, expected_words: str) -> None:
    course = load_course(COURSE)
    change(work_problem(course))

    complaints = validate_course(course)

    assert any(expected_words in complaint for complaint in complaints), (name, complaints)


def test_a_blank_in_an_ordinary_problem_is_reported() -> None:
    course = load_course(COURSE)
    course.problems[0].prompt = "A {m} kg cart"

    assert any("{blank}" in complaint for complaint in validate_course(course))


def test_every_variant_a_student_can_get_is_checked() -> None:
    course = load_course(COURSE)
    problem = work_problem(course)
    problem.numbers["zz"] = NumberRange(start=1, stop=2, step=1)
    problem.values["bad"] = "1/(zz - 2)"  # fails in about half the variants, not variant 1

    assert any("variant" in complaint for complaint in validate_course(course))


def test_an_answer_formula_that_cannot_be_worked_out_is_reported() -> None:
    course = load_course(COURSE)
    step = work_problem(course).steps[1]
    step.answer = "sqrt(-m*g - F*sin(theta))"  # never a real number for positive values

    assert any("cannot be worked out" in complaint for complaint in validate_course(course))


def test_a_blank_in_a_fixed_problems_hint_is_refused() -> None:
    # A fixed problem has no numbers to fill a {blank}, so it would show raw.
    course = load_course(COURSE)
    fixed = next(p for p in course.problems if not is_template(p))
    fixed.steps[0].hint = "Use {m} here."

    assert any("no numbers to fill it" in c for c in validate_course(course))


def test_a_template_number_step_with_a_list_answer_is_a_complaint_not_a_crash() -> None:
    course = load_course(COURSE)
    template = next(p for p in course.problems if is_template(p))
    number_step = next(s for s in template.steps if s.kind == "number")
    number_step.answer = ["1", "2"]

    assert any(template.id in c for c in validate_course(course))


@pytest.mark.parametrize(
    ("change", "expected_words"),
    [
        (lambda g: setattr(g, "x_label", " "), "a label on each axis"),
        (lambda g: setattr(g, "points", [[0, 0]]), "at least 2 points"),
    ],
)
def test_a_graph_must_have_labels_and_points(change, expected_words: str) -> None:
    course = load_course(COURSE)
    problem = next(p for p in course.problems if p.graph is not None)
    change(problem.graph)

    assert any(expected_words in c for c in validate_course(course))
