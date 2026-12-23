"""Checks for the AI that writes practice problems (step T7f).

A scripted AI plays every role (brainstorm, choose, write, solve, review), so no test
reaches the real service. Real problems from the physics course stand in for what
the AI writes.
"""

import pytest
from ai_fakes import assert_strict, real_course, real_problem, right_answers, work_lesson

from practice_engine import prompts
from practice_engine.abilities import ability_ids, load_abilities
from practice_engine.ai import BudgetExceeded, FakeAI
from practice_engine.checking import check_answer
from practice_engine.generate import (
    MAX_REWRITES,
    MAX_SMALL_FIXES,
    GenerationFault,
    Idea,
    _example,
    brainstorm,
    check_problem,
    choose_ideas,
    make_problem,
    problem_from_reply,
    problem_to_reply,
    taught_skills,
    write_problem,
)
from practice_engine.generation_checks import hint_pointers, hint_word_faults
from practice_engine.models import fill_problem, is_template, validate_course
from practice_engine.prompts import RUBRIC, ideas_schema, writer_schema

LESSON_SKILLS = {"work_constant_force", "work_variable_force", "work_energy_theorem"}


def idea(title: str, skills: list[str], difficulty: int = 2) -> dict:
    return {
        "title": title,
        "setting": "a warehouse",
        "asks": "how much work is done",
        "skills": skills,
        "difficulty": difficulty,
        "twist": "a graph to read",
    }


def ideas(*items: dict) -> list[Idea]:
    return [Idea.model_validate(item) for item in items]


def cart_reply(title: str = "Shoving a cart") -> dict:
    """The real push_cart problem as the writer would send it back."""
    reply = problem_to_reply(real_problem("push_cart"))
    reply["title"] = title
    return reply


def good_review() -> dict:
    return {"scores": dict.fromkeys(RUBRIC, 5), "notes": dict.fromkeys(RUBRIC, "")}


def bad_review() -> dict:
    return {
        "scores": dict.fromkeys(RUBRIC, 5) | {"worth_doing": 2},
        "notes": dict.fromkeys(RUBRIC, "") | {"worth_doing": "Only plugging in."},
    }


def solver_for(problem_id: str):
    """A solver that gets everything right for the cart problem the writer sends."""
    problem = problem_from_reply(cart_reply(), problem_id)

    def solve(user: str) -> dict:
        return {"steps": right_answers(problem, user)}

    return solve


# What has been taught, and the ideas.


def test_taught_skills_are_this_lesson_earlier_lessons_and_general_skills() -> None:
    taught = taught_skills(real_course(), work_lesson())

    assert LESSON_SKILLS <= taught
    assert {"center_of_mass", "newtons_laws", "kinetic_energy", "choose_principle"} <= taught
    assert "momentum_conservation" not in taught and "potential_energy" not in taught


def test_ideas_outside_what_has_been_taught_are_thrown_away() -> None:
    reply = {
        "ideas": [
            idea("A", ["work_constant_force"]),
            idea("B", ["work_constant_force", "momentum_conservation"]),
            idea("C", ["newtons_laws"]),
            idea("A", ["work_variable_force"]),
        ]
    }
    ai = FakeAI({"ideas": [reply]})

    kept = brainstorm(ai, real_course(), work_lesson())

    # B uses a skill not taught yet; C practices none of this lesson's skills; the
    # second A repeats a title.
    assert [i.title for i in kept] == ["A"]
    assert "3.2 Work" in ai.calls[0][1] and "W = ∫F dx" in ai.calls[0][1]


def test_the_ideas_schema_fits_the_strict_rules_and_names_only_taught_skills() -> None:
    schema = ideas_schema(["work_constant_force", "kinetic_energy"])
    assert_strict(schema)
    skills = schema["properties"]["ideas"]["items"]["properties"]["skills"]["items"]
    assert skills["enum"] == ["work_constant_force", "kinetic_energy"]


def test_the_chosen_set_covers_every_lesson_skill() -> None:
    pool = ideas(
        idea("A", ["work_constant_force"], 1),
        idea("B", ["work_constant_force"], 2),
        idea("C", ["work_variable_force"], 3),
        idea("D", ["work_energy_theorem"], 2),
    )
    ai = FakeAI({"choose": [{"titles": ["A", "B", "nonsense"]}]})

    chosen = choose_ideas(ai, real_course(), work_lesson(), pool, keep=3)

    assert len(chosen) == 3
    assert LESSON_SKILLS <= {s for i in chosen for s in i.skills}
    assert chosen[0].title == "A"


def test_the_chosen_set_spreads_difficulty_when_it_can() -> None:
    pool = ideas(
        idea("A", ["work_constant_force"], 2),
        idea("B", ["work_variable_force"], 2),
        idea("C", ["work_energy_theorem"], 2),
        idea("D", ["work_energy_theorem"], 1),
        idea("E", ["work_variable_force"], 3),
    )
    ai = FakeAI({"choose": [{"titles": ["A", "B", "C"]}]})

    chosen = choose_ideas(ai, real_course(), work_lesson(), pool, keep=3)

    assert {i.difficulty for i in chosen} == {1, 2, 3}
    assert LESSON_SKILLS <= {s for i in chosen for s in i.skills}


def test_never_more_ideas_than_asked_for_and_never_a_repeat() -> None:
    pool = ideas(*(idea(t, ["work_constant_force"]) for t in "ABCDEF"))
    ai = FakeAI({"choose": [{"titles": ["A", "A", "B", "C", "D", "E", "F"]}]})

    chosen = choose_ideas(ai, real_course(), work_lesson(), pool, keep=2)

    assert [i.title for i in chosen] == ["A", "B"]


def test_too_few_choices_are_topped_up_from_the_other_ideas() -> None:
    pool = ideas(*(idea(t, ["work_constant_force"]) for t in "ABCD"))
    ai = FakeAI({"choose": [{"titles": ["C"]}]})

    chosen = choose_ideas(ai, real_course(), work_lesson(), pool, keep=3)

    assert len(chosen) == 3 and chosen[0].title == "C"


# Writing a problem.


@pytest.mark.parametrize("problem", real_course().problems, ids=lambda p: p.id)
def test_every_real_problem_survives_the_trip_through_the_writer_format(problem) -> None:
    back = problem_from_reply(problem_to_reply(problem), problem.id)

    assert back.model_dump(exclude={"generated"}) == problem.model_dump(exclude={"generated"})


@pytest.mark.parametrize(
    ("text", "number"),
    [("30", 30), ("-0.5", -0.5), ("−0.5", -0.5), ("1e3", 1000.0), ("2.5e-3", 0.0025)],
)
def test_a_number_answer_written_as_text_becomes_a_number(text, number) -> None:
    reply = problem_to_reply(real_problem("push_cart"))
    reply["steps"][1]["answer"] = text

    assert problem_from_reply(reply, "x").steps[1].answer == number


def test_a_fixed_problem_works_out_a_formula_of_plain_numbers() -> None:
    reply = problem_to_reply(real_problem("car_hits_truck"))
    position = next(i for i, s in enumerate(reply["steps"]) if s["kind"] == "number")
    reply["steps"][position]["answer"] = "3/4"
    points = [{"x": "0", "y": "1/2"}, {"x": "1e1", "y": "2"}]
    reply["graph"] = {"x_label": "x", "y_label": "y", "points": points}

    problem = problem_from_reply(reply, "x")

    assert problem.steps[position].answer == 0.75
    assert problem.graph.points == [[0, 0.5], [10.0, 2]]


def test_a_written_fixed_problem_gets_a_tolerance_for_rounded_answers() -> None:
    reply = problem_to_reply(real_problem("car_hits_truck"))
    for step in reply["steps"]:
        step["tolerance"] = None
    ai = FakeAI({"write": [reply]})

    problem = write_problem(
        ai, real_course(), work_lesson(), ideas(idea("Z", ["work_constant_force"]))[0], set()
    )

    for step in problem.steps:
        if step.kind == "number":
            assert step.tolerance == pytest.approx(abs(step.answer) * 0.02)


def written(reply: dict):
    ai = FakeAI({"write": [reply]})
    return write_problem(
        ai, real_course(), work_lesson(), ideas(idea("Z", ["work_constant_force"]))[0], set()
    )


def test_a_tight_tolerance_on_a_template_step_is_dropped_for_the_two_percent_rule() -> None:
    # Real run 2026-12-15: the AI gave a template step "within 10 N" for answers near
    # 5000 N, so a solver (and a student) rounding to 3 figures was marked wrong.
    reply = problem_to_reply(real_problem("changing_force"))
    for step in reply["steps"]:
        if step["kind"] == "number":
            step["tolerance"] = 0.001

    problem = written(reply)

    assert all(s.tolerance is None for s in problem.steps if s.kind == "number")
    filled = fill_problem(problem, 7)
    for step in filled.steps:
        if step.kind == "number":
            assert step.tolerance == pytest.approx(abs(step.answer) * 0.02)


def written_number_step(question: str, answer: str, tolerance: float | None):
    """A number step as it is kept after the writer sends it in a problem of fixed numbers."""
    reply = problem_to_reply(real_problem("car_hits_truck"))
    at = next(i for i, s in enumerate(reply["steps"]) if s["kind"] == "number")
    reply["steps"][at] |= {"prompt": question, "answer": answer, "tolerance": tolerance}
    return written(reply).steps[at]


@pytest.mark.parametrize(
    ("question", "tolerance", "exact"),
    [
        ("In which year did the war begin?", None, True),  # caught even if the writer forgets
        ("In what year did the war begin?", 30, True),
        ("Give the year the war began.", None, True),
        ("How many people voted in the year 1790?", None, False),
        ("How many seats does the assembly have?", 0, True),  # the writer says it is exact
        ("How many years did it stand?", None, False),
        ("How far does the cart roll, in m?", None, False),
    ],
)
def test_a_year_or_an_exact_count_must_match_exactly(question, tolerance, exact) -> None:
    # Within 2%, 1880 counted as right for 1914 (review, 2026-12-22).
    step = written_number_step(question, "1914", tolerance)
    assert check_answer(step, "1914")
    assert check_answer(step, "1912") is not exact
    assert (step.tolerance is None) is exact


def test_a_measured_number_is_never_exact_even_if_the_writer_says_so() -> None:
    step = written_number_step("How fast is it, in m/s?", "12.25", 0)
    assert check_answer(step, "12.3")


def test_a_fixed_step_keeps_a_wide_tolerance_but_never_one_under_two_percent() -> None:
    reply = problem_to_reply(real_problem("car_hits_truck"))
    numbers = [i for i, s in enumerate(reply["steps"]) if s["kind"] == "number"]
    reply["steps"][numbers[0]]["tolerance"] = 1e-6
    reply["steps"][numbers[-1]]["tolerance"] = 1e6  # wider than 2%: kept as written

    problem = written(reply)

    tight, wide = problem.steps[numbers[0]], problem.steps[numbers[-1]]
    assert tight.tolerance == pytest.approx(abs(tight.answer) * 0.02)
    assert wide.tolerance == 1e6


@pytest.mark.parametrize("role", ["ideas", "choose"])
def test_an_empty_list_in_the_reply_is_not_a_crash(role) -> None:
    pool = ideas(idea("A", ["work_constant_force"]))
    if role == "ideas":
        assert brainstorm(FakeAI({"ideas": [{"ideas": None}]}), real_course(), work_lesson()) == []
    else:
        ai = FakeAI({"choose": [{"titles": None}]})
        assert choose_ideas(ai, real_course(), work_lesson(), pool, keep=1) == pool


def test_the_writer_schema_fits_the_strict_rules_and_names_only_taught_skills() -> None:
    schema = writer_schema(["work_constant_force", "kinetic_energy"])
    assert_strict(schema)
    step = schema["properties"]["steps"]["items"]["properties"]
    assert step["skill"]["enum"] == ["work_constant_force", "kinetic_energy"]


def test_a_written_problem_is_marked_generated_and_gets_a_free_id() -> None:
    ai = FakeAI({"write": [cart_reply("Pushing a cart!")]})

    problem = write_problem(
        ai,
        real_course(),
        work_lesson(),
        ideas(idea("Pushing a cart", ["work_constant_force"]))[0],
        taken_ids={"pushing_a_cart"},
    )

    assert problem.generated is True
    assert problem.id == "pushing_a_cart_2"
    assert problem.title == "Pushing a cart!"


def test_the_writer_is_told_the_idea_the_lesson_and_the_house_rules() -> None:
    ai = FakeAI({"write": [cart_reply()]})
    the_idea = ideas(idea("Pushing a cart", ["work_constant_force"]))[0]

    write_problem(ai, real_course(), work_lesson(), the_idea, set())
    user = ai.calls[0][1]

    assert "Pushing a cart" in user and "a warehouse" in user and "3.2 Work" in user
    assert prompts.HOUSE_RULES in prompts.WRITER_SYSTEM and "{blanks}" in prompts.WRITER_SYSTEM


def test_the_writer_may_only_use_the_kinds_of_step_the_course_uses() -> None:
    the_idea = ideas(idea("Pushing a cart", ["work_constant_force"]))[0]
    course = real_course()
    course.step_kinds = ["choice", "number"]
    ai = FakeAI({"write": [cart_reply()]})

    write_problem(ai, course, work_lesson(), the_idea, set())

    step = ai.schemas[0]["properties"]["steps"]["items"]["properties"]
    assert step["kind"]["enum"] == ["choice", "number"]


def test_a_reply_that_breaks_the_shape_is_a_fault_not_a_crash() -> None:
    ai = FakeAI({"write": [{"title": "No steps"}]})

    with pytest.raises(GenerationFault) as caught:
        write_problem(
            ai,
            real_course(),
            work_lesson(),
            ideas(idea("No steps", ["work_constant_force"]))[0],
            set(),
        )

    assert caught.value.faults
    assert all(isinstance(f, str) and f for f in caught.value.faults)


def test_rewrite_notes_and_the_last_version_reach_the_writer() -> None:
    ai = FakeAI({"write": [cart_reply()]})
    last = problem_from_reply(cart_reply("The old version"), "x")

    write_problem(
        ai,
        real_course(),
        work_lesson(),
        ideas(idea("X", ["work_constant_force"]))[0],
        set(),
        notes=["step 2: the hint shows the answer"],
        previous=last,
    )

    assert "step 2: the hint shows the answer" in ai.calls[0][1]
    assert "The old version" in ai.calls[0][1]


def test_the_writer_schema_has_the_same_fields_as_the_reply_format() -> None:
    # Found in T11c (2026-12-21): the reply format had "ability" and the schema did not.
    schema = writer_schema(["work_constant_force"])
    reply = problem_to_reply(real_problem("push_cart"))
    step = schema["properties"]["steps"]["items"]["properties"]

    assert list(schema["properties"]) == list(reply)
    assert list(step) == list(reply["steps"][0])


def test_the_writer_schema_names_only_abilities_on_the_list() -> None:
    schema = writer_schema(["work_constant_force"])
    assert_strict(schema)
    ability = schema["properties"]["steps"]["items"]["properties"]["ability"]
    assert ability["enum"] == sorted(ability_ids())
    assert "" not in ability["enum"]

    narrow = writer_schema(["work_constant_force"], abilities=["read_a_graph"])
    assert narrow["properties"]["steps"]["items"]["properties"]["ability"]["enum"] == [
        "read_a_graph"
    ]


def test_the_writer_is_told_every_ability_and_how_to_pick() -> None:
    ai = FakeAI({"write": [cart_reply()]})
    the_idea = ideas(idea("Pushing a cart", ["work_constant_force"]))[0]

    write_problem(ai, real_course(), work_lesson(), the_idea, set())
    user = ai.calls[0][1]

    for ability in load_abilities():
        assert ability.name in user and ability.means in user
    assert "infer_from_text" in user
    assert "ability" in prompts.HOUSE_RULES and "DOING" in prompts.HOUSE_RULES


def test_a_written_step_without_an_ability_is_a_fault_before_any_ai_call() -> None:
    ai = FakeAI({})
    problem = real_problem("push_cart")
    problem.steps[1].ability = None

    faults = check_problem(ai, real_course(), work_lesson(), problem, [])

    assert len(faults) == 1 and faults[0].startswith("step 2: it names no ability")
    assert ai.calls == []


def test_a_written_ability_not_on_the_list_is_a_fault() -> None:
    ai = FakeAI({})
    problem = real_problem("push_cart")
    problem.steps[0].ability = "make_it_up"

    faults = check_problem(ai, real_course(), work_lesson(), problem, [])

    # Check (a), the course checker, refuses it first (decided 2026-12-21).
    assert faults == [
        "Problem 'push_cart', step 1: ability 'make_it_up' is not on the shared list in "
        "data/abilities.json."
    ]
    assert ai.calls == []


def test_an_example_with_no_abilities_never_shows_an_empty_one() -> None:
    # Found in review (2026-12-21): a course whose steps predate abilities showed the
    # writer '"ability": ""', the opposite of house rule 12.
    course = real_course()
    for problem in course.problems:
        for step in problem.steps:
            step.ability = None
    ai = FakeAI({"write": [cart_reply()]})
    the_idea = ideas(idea("Pushing a cart", ["work_constant_force"]))[0]

    write_problem(ai, course, work_lesson(), the_idea, set())

    assert "An example of a finished problem" in ai.calls[0][1]
    assert '"ability": ""' not in ai.calls[0][1]


def test_the_example_shown_does_not_break_the_hint_rule_when_another_can_serve() -> None:
    course = real_course()
    leaky = next(p for p in course.problems if p.id == "probe_launch")
    for step in leaky.steps:  # hints that point at the right option by its words
        if step.kind == "choice":
            step.hint = f"Think about this: {step.answer}"
    sound = real_problem("bead_on_wire")
    course.problems = [leaky, sound]
    for problem in course.problems:  # the same kinds of step, so only the hints decide
        problem.numbers, problem.values, problem.settings = {}, {}, []
    assert hint_word_faults(leaky) and not hint_word_faults(sound)

    assert _example(course, work_lesson()) is sound
    course.problems = [leaky]
    assert _example(course, work_lesson()) is leaky  # better than no example


def test_no_lesson_is_shown_an_example_with_a_pointing_hint_when_an_equal_one_has_none() -> None:
    # Found in review (2026-12-22): push_cart, with one such hint, was the example for
    # almost every physics lesson, though changing_force has as many kinds of step.
    course = real_course()
    for lesson in [lesson for unit in course.units for lesson in unit.lessons]:
        example = _example(course, lesson)
        assert hint_pointers(example) == {} and is_template(example)
        assert len({step.kind for step in example.steps}) == 3


def test_the_only_template_is_shown_even_if_its_hints_point() -> None:
    # Rule 8 asks for templates, so the writer must see one where there is one.
    course = real_course()
    only = real_problem("drag_crate")
    for step in only.steps:
        if step.kind == "choice":
            step.hint = f"Think of this: {step.answer}"
    course.problems = [only, real_problem("energy_curve")]
    assert len(hint_pointers(only)) >= 2 and is_template(only)

    assert _example(course, work_lesson()) is only


def test_the_example_is_for_the_format_and_the_house_rules_win() -> None:
    # The example given most often (push_cart) has a "which principle?" step and steps
    # that only plug in, which the rules warn against (agent test run, 2026-12-22).
    ai = FakeAI({"write": [cart_reply()]})
    write_problem(ai, real_course(), work_lesson(), the_idea(), set())

    assert "where it differs from the house rules, follow the rules" in ai.calls[0][1]


def test_the_list_of_abilities_is_read_once(monkeypatch) -> None:
    reads = []

    def counted():
        reads.append(1)
        return load_abilities()

    prompts.abilities_text.cache_clear()
    monkeypatch.setattr(prompts, "shared_abilities", counted)
    try:
        assert prompts.abilities_text() == prompts.abilities_text()
        assert len(reads) == 1
    finally:
        prompts.abilities_text.cache_clear()


# Checking a written problem.


def test_checks_stop_at_the_first_failing_stage() -> None:
    ai = FakeAI({})  # any AI call would fail the test
    problem = real_problem("push_cart")
    problem.steps[0].explanation = None

    assert check_problem(ai, real_course(), work_lesson(), problem, []) == [
        "step 1: there is no explanation of why the answer is right."
    ]


def test_a_course_rule_is_checked_before_anything_else() -> None:
    ai = FakeAI({})
    problem = real_problem("push_cart")
    problem.steps[1].answer = "W + nonsense_name"

    faults = check_problem(ai, real_course(), work_lesson(), problem, [])

    assert faults and all("push_cart" in f or "step 2" in f for f in faults)


def test_a_problem_off_the_lesson_is_a_fault_without_asking_the_ai() -> None:
    ai = FakeAI({})
    problem = real_problem("car_hits_truck")  # momentum, not work

    faults = check_problem(ai, real_course(), work_lesson(), problem, [])

    assert any("not been taught yet" in f for f in faults)
    assert any("none of this lesson's skills" in f for f in faults)


def test_hints_with_the_right_options_words_are_a_fault_without_asking_the_ai() -> None:
    problem = real_problem("push_cart")
    problem.steps[0].hint = "Which principle is about work?"
    problem.steps[4].hint = "Should something be divided by a root?"
    problem.steps[4].options[0] = problem.steps[4].answer = "Smaller (divided by the root)"
    problem.steps[4].options[1:] = ["Half as large", "The same", "Twice as large"]
    problem.steps[4].feedback = dict.fromkeys(problem.steps[4].options[1:], "No.")

    faults = check_problem(FakeAI({}), real_course(), work_lesson(), problem, [])

    assert len(faults) == 1 and "the hint names a word only the right option has" in faults[0]


def test_a_title_the_course_already_has_is_a_fault() -> None:
    problem = real_problem("push_cart")
    problem.id = "a_new_one"

    faults = check_problem(FakeAI({}), real_course(), work_lesson(), problem, [])

    assert faults == ["problem: the course already has a problem called 'Pushing a cart'."]


def test_a_sound_problem_goes_through_all_four_checks() -> None:
    problem = real_problem("push_cart")
    ai = FakeAI(
        {"solve": lambda user: {"steps": right_answers(problem, user)}, "review": [good_review()]}
    )

    assert check_problem(ai, real_course(), work_lesson(), problem, []) == []
    assert [role for role, _ in ai.calls] == ["solve", "solve", "solve", "review"]


# Write, check, rewrite.


def scripted(writes: list[dict], reviews: list[dict], problem_id="shoving_a_cart") -> FakeAI:
    return FakeAI(
        {
            "write": writes,
            "solve": solver_for(problem_id),
            "review": reviews,
        }
    )


def the_idea() -> Idea:
    return ideas(idea("Shoving a cart", ["work_constant_force"]))[0]


def test_a_problem_that_passes_first_time_is_kept() -> None:
    ai = scripted([cart_reply()], [good_review()])

    problem, report = make_problem(ai, real_course(), work_lesson(), the_idea(), set(), [])

    assert problem is not None and problem.generated
    assert report.status == "passed" and report.tries == [[]]
    assert report.id == problem.id == "shoving_a_cart"
    course = real_course()
    course.problems.append(problem)
    assert validate_course(course) == []


def test_a_failed_review_is_rewritten_with_its_notes() -> None:
    ai = scripted([cart_reply(), cart_reply()], [bad_review(), good_review()])

    problem, report = make_problem(ai, real_course(), work_lesson(), the_idea(), set(), [])

    assert problem is not None and report.status == "passed"
    assert report.tries == [["review, worth_doing (2/5): Only plugging in."], []]
    second_write = [user for role, user in ai.calls if role == "write"][1]
    assert "Only plugging in." in second_write


def test_a_problem_that_keeps_failing_is_dropped_after_two_rewrites() -> None:
    writes = [cart_reply()] * (MAX_REWRITES + 1)
    ai = scripted(writes, [bad_review()] * (MAX_REWRITES + 1))

    problem, report = make_problem(ai, real_course(), work_lesson(), the_idea(), set(), [])

    assert problem is None
    assert report.status == "dropped" and len(report.tries) == MAX_REWRITES + 1 == 3


def test_a_reply_in_the_wrong_shape_is_sent_back_and_kept_in_the_report() -> None:
    ai = scripted([{"title": "broken"}, cart_reply()], [good_review()])

    problem, report = make_problem(ai, real_course(), work_lesson(), the_idea(), set(), [])

    assert problem is not None and report.status == "passed"
    assert len(report.tries) == 2 and report.tries[0]


def no_ability_reply() -> dict:
    """A problem with one small fault, which the code finds without asking the AI."""
    reply = cart_reply()
    reply["steps"][1]["ability"] = ""
    return reply


def test_a_small_fault_does_not_use_up_a_rewrite() -> None:
    # Test runs of 2026-12-22: "the right option is the longest by far" was the only
    # fault of a last version twice, and the problem was dropped for it.
    writes = [cart_reply(), no_ability_reply(), cart_reply(), no_ability_reply(), cart_reply()]
    ai = scripted(writes, [bad_review(), bad_review(), good_review()])

    problem, report = make_problem(ai, real_course(), work_lesson(), the_idea(), set(), [])

    assert problem is not None and report.status == "passed"
    assert len(report.tries) == 5


def test_small_faults_that_keep_coming_still_end() -> None:
    most = MAX_SMALL_FIXES + MAX_REWRITES + 1
    ai = scripted([no_ability_reply()] * (most + 3), [])

    problem, report = make_problem(ai, real_course(), work_lesson(), the_idea(), set(), [])

    assert problem is None and report.status == "dropped" and len(report.tries) == most
    assert [role for role, _ in ai.calls] == ["write"] * most


def test_a_shape_fault_after_a_failed_check_keeps_both_sets_of_notes() -> None:
    ai = scripted([cart_reply(), {"title": "broken"}, cart_reply()], [bad_review(), good_review()])

    problem, report = make_problem(ai, real_course(), work_lesson(), the_idea(), set(), [])

    assert problem is not None and len(report.tries) == 3
    third_write = [user for role, user in ai.calls if role == "write"][2]
    assert "Only plugging in." in third_write and "no 'prompt'" in third_write


def test_faults_fixed_in_an_earlier_try_are_named_so_they_do_not_come_back() -> None:
    ai = scripted([{"title": "broken"}, cart_reply(), cart_reply()], [bad_review(), good_review()])

    make_problem(ai, real_course(), work_lesson(), the_idea(), set(), [])

    third_write = [user for role, user in ai.calls if role == "write"][2]
    earlier = third_write.split("Earlier versions failed these too")[1]
    assert "no 'prompt'" in earlier and "Only plugging in." not in earlier


def test_make_problem_sends_a_missing_ability_back_as_a_note() -> None:
    no_ability = cart_reply()
    no_ability["steps"][1]["ability"] = ""
    ai = scripted([no_ability, cart_reply()], [good_review()])

    problem, report = make_problem(ai, real_course(), work_lesson(), the_idea(), set(), [])

    assert problem is not None and report.status == "passed"
    assert report.tries[0][0].startswith("step 2: it names no ability")
    second_write = [user for role, user in ai.calls if role == "write"][1]
    assert "step 2: it names no ability" in second_write


def test_the_reviewer_is_shown_the_same_skills_as_the_writer() -> None:
    ai = scripted([cart_reply()], [good_review()])

    make_problem(ai, real_course(), work_lesson(), the_idea(), set(), [])

    seen = {role: user for role, user in ai.calls}
    listed = [line for line in seen["write"].splitlines() if line.startswith("- work_")]
    assert len(listed) > 1 and any("(this lesson)" in line for line in listed)
    assert all(line in seen["review"] for line in listed)


def test_a_rewrite_is_told_to_change_the_question_not_only_its_words() -> None:
    # A history problem kept the same text for 3 tries, so its step 1 kept restating it
    # (agent test run, 2026-12-22).
    ai = scripted([cart_reply(), cart_reply()], [bad_review(), good_review()])

    make_problem(ai, real_course(), work_lesson(), the_idea(), set(), [])

    first, second = [user for role, user in ai.calls if role == "write"]
    assert "new wording is not enough" in second and "new wording is not enough" not in first


def test_running_out_of_budget_stops_the_problem_and_is_not_hidden() -> None:
    def broke(user: str) -> dict:
        raise BudgetExceeded("The spending budget of $1.00 is used up.")

    ai = FakeAI({"write": broke})

    with pytest.raises(BudgetExceeded):
        make_problem(ai, real_course(), work_lesson(), the_idea(), set(), [])


# What the prompts say about the two main faults of the first agent test run (2026-12-22).


def test_no_step_may_be_recall_or_plugging_in_at_any_difficulty() -> None:
    # Rule 3 once forbade it only in medium and hard problems, while the reviewer
    # fails it in easy ones too.
    rules = " ".join(prompts.HOUSE_RULES.split())
    assert "At any difficulty" in rules and "a medium or hard problem never" not in rules
    assert "explanation" in rules.split("3. ")[1].split("4. ")[0]  # said there counts too
    for text in (prompts.IDEAS_SYSTEM, prompts.CHOOSE_SYSTEM):
        assert "one formula" in " ".join(text.split())


def test_tags_are_chosen_last_from_the_finished_question() -> None:
    # After runs, 2026-12-22: steps carried the tag of the whole problem ("collision
    # types" on a kinetic energy calculation), or an ability stretched to fit.
    rule = " ".join(prompts.HOUSE_RULES.split("\n12. ")[1].split())
    assert "last, from what the finished question asks" in rule and "not their ids" in rule
    assert "not the topic of the whole problem" in rule
    # Saying what a text says is no step at all (rules 3 and 10), so it has no tag.
    assert "says what a text says" not in rule
    # The list is a draft: a question is changed only when no ability is true of it.
    assert "change the question only when no ability" in rule


def test_a_note_about_a_tag_alone_changes_the_tag_alone() -> None:
    # A problem told to retag one step was rebuilt instead, and lost a sound answer.
    ai = scripted([cart_reply(), cart_reply()], [bad_review(), good_review()])

    make_problem(ai, real_course(), work_lesson(), the_idea(), set(), [])

    first, second = [user for role, user in ai.calls if role == "write"]
    told = "change the tag and leave that step's words as they are"
    assert told in second and told not in first


def test_a_step_on_a_source_asks_more_than_to_find_its_words() -> None:
    # In 5 of 6 history problems of one run a step's right option said a sentence of the
    # source again (2026-12-22). Pictures had a last check of their own; sources had none.
    last_check = " ".join(prompts.WRITER_SYSTEM.split("Before you answer")[1].split())
    assert "Is it built on a source?" in last_check
    assert "by finding the words that say the same" in last_check
    assert "ask what follows from those words instead" in last_check
    # Weighing which line backs a claim is thinking, though the answer is a line.
    assert "best supports or weakens a claim is fine" in last_check
    assert "also true to the source" in last_check
    rule = " ".join(prompts.HOUSE_RULES.split("\n10. ")[1].split("\n11. ")[0].split())
    assert "not in an order the problem's text or the source already tells" in rule


def test_each_half_of_a_two_part_option_is_a_real_mistake() -> None:
    # Pairing the parts all four ways lets one plainly false half rule out two options.
    rule = " ".join(prompts.HOUSE_RULES.split("\n7. ")[1].split("\n8. ")[0].split())
    assert "each wrong part is a mistake a student could really make" in rule
    assert "rules out two options at once" in rule


def test_the_options_alone_may_not_show_which_is_right() -> None:
    rules = " ".join(prompts.HOUSE_RULES.split())
    rule = rules.split("7. ")[1].split("8. A number")[0]
    assert "true or sensible" in rule and "the options without the question" in rule
    assert "in all four ways" in rule  # an answer made of two parts
    # A misconception is untrue to anyone who knows the subject, so the rule says who looks.
    assert "has not learned" in rule and "plainly untrue" not in rule
    last_check = " ".join(prompts.WRITER_SYSTEM.split("Before you answer")[1].split())
    assert "Cover the question" in last_check and "Cover the options" in last_check


def test_the_question_alone_may_not_rule_out_the_wrong_options() -> None:
    # Found in review (2026-12-22): asking for statements that are true of something else
    # invites options a student drops by topic, unless each still answers the question.
    rules = " ".join(prompts.HOUSE_RULES.split())
    rule = rules.split("7. ")[1].split("8. A number")[0]
    assert "Every option answers the question asked" in rule and "off the topic" in rule
    assert "a wrong answer to this question" in rule
    last_check = " ".join(prompts.WRITER_SYSTEM.split("Before you answer")[1].split())
    assert "Put the question back" in last_check
