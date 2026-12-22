"""Checks for problems built on a real picture (T7h6): the brainstorm offers the
lesson's pictures, the writer, the blind solver and the reviewer are sent the picture
itself, and a problem a solver can answer without the picture fails. The AI is
scripted and the picture is a stand-in, so nothing here touches the network."""

import json
from pathlib import Path

import pytest
from ai_fakes import assert_strict, real_course, right_answers, view_in, work_lesson
from test_pictures import PICTURE, PNG, SOURCE

from practice_engine import prompts
from practice_engine.ai import FakeAI
from practice_engine.generate import (
    GenerationFault,
    Idea,
    brainstorm,
    check_problem,
    choose_ideas,
    make_problem,
    problem_from_reply,
    problem_to_reply,
    write_problem,
)
from practice_engine.generation_checks import (
    NO_SOURCE_TRIES,
    SOLVE_VARIANTS,
    picture_needed_faults,
    rule_faults,
    student_view,
)
from practice_engine.models import Course, Problem, save_course, validate_course
from practice_engine.prompts import PICTURE_RUBRIC, RUBRIC

IMAGE = (PNG, "image/png")


def choice(prompt: str, options: list[str], answer: str, hint: str) -> dict:
    return {
        "prompt": prompt,
        "kind": "choice",
        "options": options,
        "answer": answer,
        "feedback": {o: f"The diagram does not label {o} there." for o in options if o != answer},
        "hint": hint,
        "skill": "leaf_parts",
        "ability": "read_a_picture",
        "explanation": f"The label there reads {answer}.",
    }


def leaf_problem(**changes) -> dict:
    problem = {
        "id": "read_the_leaf",
        "title": "Read the leaf",
        "prompt": "Look at the diagram of a leaf cut open. Your goal: name its labelled layers.",
        "difficulty": 1,
        "picture": "leaf_diagram",
        "steps": [
            choice(
                "Which layer is labelled at the top of the diagram?",
                ["Upper skin", "Stoma", "Spongy layer"],
                "Upper skin",
                "Read the label nearest the top edge.",
            ),
            choice(
                "Which part is labelled on the underside of the leaf?",
                ["Stoma", "Upper skin", "Palisade cells"],
                "Stoma",
                "Look along the bottom edge.",
            ),
            choice(
                "Which layer is labelled just below the top layer?",
                ["Palisade cells", "Stoma", "Upper skin"],
                "Palisade cells",
                "Follow the second label down.",
            ),
        ],
    }
    return problem | changes


RIGHT = [{"work": "", "answer": a} for a in ("Upper skin", "Stoma", "Palisade cells")]
WRONG = [{"work": "", "answer": a} for a in ("Stoma", "Upper skin", "Stoma")]


def leaf_course(**changes) -> Course:
    data = {
        "id": "test-biology",
        "title": "Test biology",
        "skills": [{"id": "leaf_parts", "name": "the parts of a leaf"}],
        "units": [
            {
                "title": "Unit 1",
                "lessons": [
                    {
                        "id": "1_1_leaves",
                        "title": "1.1 Leaves",
                        "skills": ["leaf_parts"],
                        "notes": ["Leaves make food.", "A leaf has layers."],
                    }
                ],
            }
        ],
        "pictures": [PICTURE],
        "problems": [],
    }
    return Course.model_validate(data | changes)


def lesson(course: Course):
    return course.units[0].lessons[0]


def with_file(folder: Path) -> Path:
    """The course folder with the picture's saved copy in it."""
    (folder / "pictures").mkdir(exist_ok=True)
    (folder / "pictures" / PICTURE["file"]).write_bytes(PNG)
    return folder


def idea_reply(title: str = "Name the layers", picture: str = "leaf_diagram", **changes) -> dict:
    return {
        "title": title,
        "setting": "a diagram of a leaf",
        "asks": "the names of the labelled layers",
        "skills": ["leaf_parts"],
        "difficulty": 1,
        "twist": "a diagram to read",
        "picture": picture,
    } | changes


def picture_problem(**changes) -> Problem:
    problem = Problem.model_validate(leaf_problem(**changes))
    problem.generated = True
    return problem


def good_review(items=RUBRIC | PICTURE_RUBRIC) -> dict:
    return {"scores": dict.fromkeys(items, 5), "notes": dict.fromkeys(items, "")}


def sees_picture(user: str) -> bool:
    """Whether the solver was shown the picture: a solve without it still has the
    caption a student reads, with a note that the picture is not shown."""
    view = view_in(user)
    return "picture" in view and "not shown" not in view["picture"]["note"]


# The brainstorm.


def test_the_brainstorm_sees_the_lessons_pictures_and_may_name_one(tmp_path) -> None:
    course = leaf_course()
    replies = [
        idea_reply(),
        idea_reply("No picture", picture=""),
        idea_reply("Made up", picture="made_up"),
    ]
    ai = FakeAI({"ideas": [{"ideas": replies}]})

    kept = brainstorm(ai, course, lesson(course), folder=with_file(tmp_path))

    assert [(i.title, i.picture) for i in kept] == [
        ("Name the layers", "leaf_diagram"),
        ("No picture", ""),
    ]
    user = ai.calls[0][1]
    assert "leaf_diagram: Parts of a leaf" in user and "palisade cells" in user
    assert "the parts of a leaf" in user  # the skill the picture suits
    enum = ai.schemas[0]["properties"]["ideas"]["items"]["properties"]["picture"]["enum"]
    assert enum == ["", "leaf_diagram"]
    assert ai.images == [[]]  # the brainstorm reads the record; only later calls look


def test_the_brainstorm_asks_for_some_ideas_on_the_lessons_pictures(tmp_path) -> None:
    # A lesson whose picture was found because it helps learning should get problems
    # on it: in a real run (2026-12-16) the AI built none of its ideas on the picture.
    course = leaf_course()
    ai = FakeAI({"ideas": [{"ideas": [idea_reply()]}]})

    brainstorm(ai, course, lesson(course), folder=with_file(tmp_path))

    assert "at least a third of the ideas" in ai.calls[0][1]


def test_picture_steps_ask_for_reasoning_not_only_reading_a_label(tmp_path) -> None:
    # In a real run (2026-12-17) a biology problem on an artery diagram was dropped:
    # its steps only asked to read the labels, which the reviewer found too easy.
    course = leaf_course()
    ai = FakeAI({"ideas": [{"ideas": [idea_reply()]}]})

    brainstorm(ai, course, lesson(course), folder=with_file(tmp_path))

    assert "Reading is not finding a label" in ai.calls[0][1]
    assert "Reading is not finding a label" in prompts.HOUSE_RULES
    assert "only finding a label" in prompts.PICTURE_RUBRIC["picture_needed"]


def test_the_chosen_set_keeps_an_idea_on_a_picture_when_there_is_one() -> None:
    course = leaf_course()
    pool = [
        Idea.model_validate(idea_reply(title, picture="", difficulty=level))
        for title, level in (("A", 1), ("B", 2), ("C", 3))
    ] + [Idea.model_validate(idea_reply("On the picture", difficulty=2))]
    ai = FakeAI({"choose": [{"titles": ["A", "B", "C"]}]})

    chosen = choose_ideas(ai, course, lesson(course), pool, keep=3)

    assert len(chosen) == 3
    assert [i.title for i in chosen if i.picture] == ["On the picture"]
    assert {1, 3} <= {i.difficulty for i in chosen}  # easy and hard kept


def test_without_a_course_folder_no_picture_is_offered(tmp_path) -> None:
    course = leaf_course()
    for folder in (None, tmp_path):  # no folder, or a folder without the file
        ai = FakeAI({"ideas": [{"ideas": [idea_reply()]}]})
        assert brainstorm(ai, course, lesson(course), folder=folder) == []
        assert "leaf_diagram" not in ai.calls[0][1]
        assert "picture" not in ai.schemas[0]["properties"]["ideas"]["items"]["properties"]


def test_an_idea_naming_both_a_source_and_a_picture_is_dropped(tmp_path) -> None:
    course = leaf_course(sources=[SOURCE])
    replies = [
        idea_reply("Both", source="town_letter"),
        idea_reply("Source only", picture="", source="town_letter"),
        idea_reply("Picture only", source=""),
    ]
    ai = FakeAI({"ideas": [{"ideas": replies}]})

    kept = brainstorm(ai, course, lesson(course), folder=with_file(tmp_path))

    assert [i.title for i in kept] == ["Source only", "Picture only"]


def test_a_source_based_lesson_may_build_on_a_picture_instead(tmp_path) -> None:
    course = leaf_course(source_based=True)
    replies = [idea_reply(), idea_reply("Neither", picture="")]
    ai = FakeAI({"ideas": [{"ideas": replies}]})

    kept = brainstorm(ai, course, lesson(course), folder=with_file(tmp_path))

    assert [i.title for i in kept] == ["Name the layers"]
    assert "one source or one picture" in ai.calls[0][1]
    # With nothing to build on, nothing is asked.
    nothing = FakeAI({})
    assert brainstorm(nothing, course, lesson(course), folder=None) == []
    assert nothing.calls == []


def test_a_focus_offers_only_the_pictures_that_suit_it(tmp_path) -> None:
    course = leaf_course(
        skills=[
            {"id": "leaf_parts", "name": "the parts of a leaf"},
            {"id": "leaf_food", "name": "how a leaf makes food"},
        ]
    )
    lesson(course).skills = ["leaf_parts", "leaf_food"]
    ai = FakeAI({"ideas": [{"ideas": []}]})

    brainstorm(ai, course, lesson(course), focus="leaf_food", folder=with_file(tmp_path))

    assert "picture" not in ai.schemas[0]["properties"]["ideas"]["items"]["properties"]


def test_an_idea_on_a_picture_keeps_only_the_skills_the_picture_suits(tmp_path) -> None:
    course = leaf_course(
        skills=[
            {"id": "leaf_parts", "name": "the parts of a leaf"},
            {"id": "leaf_food", "name": "how a leaf makes food"},
        ]
    )
    lesson(course).skills = ["leaf_parts", "leaf_food"]
    reply = idea_reply(skills=["leaf_parts", "leaf_food"])
    ai = FakeAI({"ideas": [{"ideas": [reply]}]})

    kept = brainstorm(ai, course, lesson(course), folder=with_file(tmp_path))

    assert kept[0].skills == ["leaf_parts"]


# The writer.


def test_the_writer_sees_the_picture_and_code_sets_it_on_the_problem(tmp_path) -> None:
    course = leaf_course()
    reply = problem_to_reply(picture_problem())
    ai = FakeAI({"write": [reply]})
    idea = Idea.model_validate(idea_reply())

    problem = write_problem(ai, course, lesson(course), idea, set(), folder=with_file(tmp_path))

    assert problem.picture == "leaf_diagram" and problem.source is None
    assert ai.images == [[IMAGE]]
    user = ai.calls[0][1]
    assert "Never say in words what the picture shows" in user
    assert PICTURE["shows"] in user and PICTURE["alt"] in user
    assert PICTURE["url"] not in user and PICTURE["file"] not in user


def test_a_picture_whose_file_is_missing_stops_the_writer_before_any_call(tmp_path) -> None:
    course = leaf_course()
    ai = FakeAI({})
    idea = Idea.model_validate(idea_reply())

    with pytest.raises(GenerationFault) as stopped:
        write_problem(ai, course, lesson(course), idea, set(), folder=tmp_path)

    assert "picture's file is missing" in stopped.value.faults[0]
    assert ai.calls == []


def test_the_house_rules_cover_pictures() -> None:
    assert "11. A problem built around a picture" in prompts.HOUSE_RULES


# The checks.


def test_a_student_who_cannot_see_the_picture_hears_its_full_description() -> None:
    # Short alt text cannot carry a labelled diagram (real run, 2026-12-16: the writer
    # refused, since the alt text did not say what each number points to).
    assert "full description" in PICTURE_RUBRIC["picture_alt"]
    assert "full description" in " ".join(prompts.HOUSE_RULES.split())
    assert "what each number or letter points to" in prompts.PICTURE_LOOK_SYSTEM
    # Where each part sits (left, middle, right) is part of the description, and a
    # step the description cannot answer is fixed in the problem, since the writer
    # cannot change the description (real run, 2026-12-16: 3 tries lost to that).
    assert "where each part is" in prompts.PICTURE_LOOK_SYSTEM
    assert "change the step, not the description" in PICTURE_RUBRIC["picture_alt"]


def test_the_student_view_has_the_pictures_title_but_not_its_alt_or_description() -> None:
    course = leaf_course()
    view = student_view(picture_problem(), picture=course.pictures[0])

    assert view["picture"]["title"] == "Parts of a leaf"
    assert view["picture"]["author"] == "A test author"
    text = json.dumps(view)
    assert PICTURE["alt"] not in text and PICTURE["shows"] not in text
    assert PICTURE["url"] not in text and PICTURE["file"] not in text
    assert "picture" not in student_view(picture_problem())  # no picture given: none shown


def test_the_solver_and_reviewer_are_sent_the_picture(tmp_path) -> None:
    course = leaf_course()
    problem = picture_problem()

    def solve(user: str) -> dict:
        return {"steps": RIGHT if sees_picture(user) else WRONG}

    def review(user: str) -> dict:
        assert PICTURE["shows"] in user and PICTURE["alt"] in user
        return good_review()

    ai = FakeAI({"solve": solve, "review": review})
    faults = check_problem(ai, course, lesson(course), problem, [], folder=with_file(tmp_path))

    assert faults == []
    for (role, user), images in zip(ai.calls, ai.images, strict=True):
        shown = role == "review" or sees_picture(user)
        assert images == ([IMAGE] if shown else [])
    roles = [role for role, _ in ai.calls]
    assert roles == ["solve"] * (len(SOLVE_VARIANTS) + NO_SOURCE_TRIES) + ["review"]
    review_schema = ai.schemas[-1]
    assert "picture_needed" in review_schema["properties"]["scores"]["properties"]


def test_a_reviewer_who_finds_the_picture_not_needed_is_a_fault(tmp_path) -> None:
    course = leaf_course()
    problem = picture_problem()
    review = good_review()
    review["scores"]["picture_needed"] = 2
    review["notes"]["picture_needed"] = "Step 1 gives the label away."
    ai = FakeAI(
        {
            "solve": lambda user: {"steps": RIGHT if sees_picture(user) else WRONG},
            "review": [review],
        }
    )

    faults = check_problem(ai, course, lesson(course), problem, [], folder=with_file(tmp_path))

    assert faults == ["review, picture_needed (2/5): Step 1 gives the label away."]


def test_a_problem_answerable_without_its_picture_is_a_fault() -> None:
    course = leaf_course()
    ai = FakeAI({"solve": lambda user: {"steps": RIGHT}})

    faults = picture_needed_faults(ai, picture_problem(), course.pictures[0])

    assert len(faults) == 1 and "never saw the picture" in faults[0]
    assert "steps 1, 2, 3" in faults[0]
    assert len(ai.calls) == NO_SOURCE_TRIES
    assert ai.images == [[]] * NO_SOURCE_TRIES
    for _, user in ai.calls:
        assert "picture is not shown" in user and not sees_picture(user)
        for text in (PICTURE["alt"], PICTURE["shows"]):
            assert text not in user


def explained(problem: Problem, explanation: str) -> Problem:
    steps = [step.model_copy(update={"explanation": explanation}) for step in problem.steps]
    return problem.model_copy(update={"steps": steps})


def test_a_step_that_quotes_words_written_on_the_picture_needs_it() -> None:
    # The solver knows famous cartoons by heart, as it knows famous documents (real
    # run, 2026-12-16), so quoting the words written on the picture counts, as it
    # does for sources.
    course = leaf_course()
    picture = course.pictures[0].model_copy(
        update={"shows": "A cartoon. Speech bubble: “IF YOU STRIKE MY FRIEND I'LL—”."}
    )
    problem = explained(picture_problem(), 'The bubble reads "if you strike my friend".')
    ai = FakeAI({"solve": lambda user: {"steps": RIGHT}})

    assert picture_needed_faults(ai, problem, picture) == []
    assert ai.calls == []  # every step quotes the picture: no solve needed


def test_quoting_the_description_of_the_picture_is_not_quoting_the_picture() -> None:
    course = leaf_course()
    problem = explained(picture_problem(), 'It is "a leaf in cross-section with labels".')
    ai = FakeAI({"solve": lambda user: {"steps": RIGHT}})

    faults = picture_needed_faults(ai, problem, course.pictures[0])

    assert len(faults) == 1 and "never saw the picture" in faults[0]


def test_a_problem_where_most_steps_need_the_picture_passes() -> None:
    course = leaf_course()
    most = [RIGHT[0], WRONG[1], WRONG[2]]
    ai = FakeAI({"solve": lambda user: {"steps": most}})

    assert picture_needed_faults(ai, picture_problem(), course.pictures[0]) == []
    assert picture_needed_faults(FakeAI({}), picture_problem(), None) == []


def test_a_missing_picture_file_is_a_fault_before_any_ai_call(tmp_path) -> None:
    course = leaf_course()
    for folder in (None, tmp_path):
        ai = FakeAI({})
        faults = check_problem(ai, course, lesson(course), picture_problem(), [], folder=folder)
        assert faults == ["problem: its picture's file is missing from the course folder."]
        assert ai.calls == []


def number_step() -> dict:
    return {
        "prompt": "The leaf is drawn {s} times its real size. How many times its real size "
        "would it be if drawn twice as big? Answer as a number.",
        "kind": "number",
        "answer": "2*s",
        "hint": "Doubling a drawing doubles how much it is enlarged.",
        "skill": "leaf_parts",
        "ability": "predict_a_change",
        "explanation": "Twice as big means twice the enlargement.",
    }


def test_a_picture_template_passes_every_variant(tmp_path) -> None:
    course = leaf_course()
    data = leaf_problem(numbers={"s": {"start": 2, "stop": 20, "step": 1}})
    data["prompt"] = "The diagram shows a leaf drawn {s} times its real size. " + data["prompt"]
    data["steps"] = [*data["steps"][:2], number_step()]
    problem = Problem.model_validate(data)
    problem.generated = True
    assert rule_faults(problem) == []

    def solve(user: str) -> dict:
        answers = right_answers(problem, user)
        if not sees_picture(user):
            answers[:2] = WRONG[:2]
        return {"steps": answers}

    ai = FakeAI({"solve": solve, "review": [good_review()]})
    faults = check_problem(ai, course, lesson(course), problem, [], folder=with_file(tmp_path))

    assert faults == []
    seen = [view_in(user)["prompt"] for role, user in ai.calls[: len(SOLVE_VARIANTS)]]
    assert len(set(seen)) == len(SOLVE_VARIANTS)  # three different versions, each solved


def test_a_number_read_off_the_picture_may_stay_fixed() -> None:
    step = number_step() | {
        "prompt": "How many labels does the diagram show? Answer as a number.",
        "answer": 3,
        "hint": "Count the labels.",
    }
    data = leaf_problem()
    data["steps"] = [*data["steps"][:2], step]
    problem = Problem.model_validate(data)
    assert rule_faults(problem) == []
    # Without a picture, a number that never changes can be remembered.
    data["picture"] = None
    assert any("never change" in f for f in rule_faults(Problem.model_validate(data)))


# Writing for a lesson, live, and saved.


def picture_ai() -> FakeAI:
    problem = picture_problem()
    return FakeAI(
        {
            "ideas": [{"ideas": [idea_reply()]}],
            "write": [problem_to_reply(problem)],
            "solve": lambda user: {"steps": RIGHT if sees_picture(user) else WRONG},
            "review": [good_review()],
        }
    )


def test_make_problem_writes_and_checks_a_picture_problem(tmp_path) -> None:
    course = leaf_course()
    ai = picture_ai()
    idea = Idea.model_validate(idea_reply())

    problem, report = make_problem(
        ai, course, lesson(course), idea, set(), [], folder=with_file(tmp_path)
    )

    assert report.status == "passed" and problem is not None
    assert problem.picture == "leaf_diagram"


def test_live_writing_passes_the_course_folder_on(tmp_path) -> None:
    from practice_engine.live import LiveWriter
    from practice_engine.mastery import new_mastery_state

    course = leaf_course()
    ai = picture_ai()
    live = LiveWriter(
        course,
        ai,
        tmp_path / "generated" / "problems.json",
        run=lambda job: job(),
        folder=with_file(tmp_path),
    )

    assert live.after_pick(lesson(course), new_mastery_state(course, "kiwi"), seen=set())

    assert live.status()["written"] == 1, live.status()
    assert course.problems[-1].picture == "leaf_diagram"
    assert ai.images[[role for role, _ in ai.calls].index("write")] == [IMAGE]


def test_a_source_based_lesson_with_only_a_picture_gets_problems(tmp_path) -> None:
    from practice_engine.live import LiveWriter
    from practice_engine.mastery import new_mastery_state

    course = leaf_course(source_based=True)
    ai = picture_ai()
    live = LiveWriter(
        course, ai, tmp_path / "p.json", run=lambda job: job(), folder=with_file(tmp_path)
    )

    assert live.after_pick(lesson(course), new_mastery_state(course, "kiwi"), seen=set())
    assert live.status()["written"] == 1, live.status()


def test_the_generate_command_offers_the_courses_pictures(tmp_path, capsys) -> None:
    from practice_engine.generate import main

    folder = tmp_path / "test-biology"
    folder.mkdir()
    course = leaf_course(source_based=True)
    save_course(folder, course, [(course.pictures[0], PNG)])
    ai = FakeAI({"ideas": lambda user: {"ideas": []}})

    assert main(["test-biology", "--lesson", "1_1_leaves"], ai, tmp_path) == 0

    enum = ai.schemas[0]["properties"]["ideas"]["items"]["properties"]["picture"]["enum"]
    assert enum == ["", "leaf_diagram"]


def test_saved_problems_keep_their_picture(tmp_path) -> None:
    from practice_engine.live import load_generated, save_problems

    course = leaf_course()
    path = tmp_path / "generated" / "problems.json"
    save_problems(path, [picture_problem()])

    loaded, skipped = load_generated(course, path, folder=with_file(tmp_path))
    assert skipped == [] and loaded[0].picture == "leaf_diagram"
    assert validate_course(course.model_copy(update={"problems": loaded})) == []

    (tmp_path / "pictures" / PICTURE["file"]).unlink()
    loaded, skipped = load_generated(course, path, folder=tmp_path)
    assert loaded == [] and "picture's file is missing" in skipped[0]


# Problems without pictures are untouched.


def test_problems_without_pictures_ask_exactly_what_they_asked_before() -> None:
    course = real_course()
    work = work_lesson()
    ai = FakeAI({"ideas": [{"ideas": []}]})
    brainstorm(ai, course, work, folder=Path("no-such-folder"))
    assert ai.schemas[0] == prompts.ideas_schema(
        ai.schemas[0]["properties"]["ideas"]["items"]["properties"]["skills"]["items"]["enum"]
    )

    from test_generate import cart_reply, solver_for, the_idea

    writer = FakeAI(
        {
            "write": [cart_reply()],
            "solve": solver_for("shoving_a_cart"),
            "review": [good_review(RUBRIC)],
        }
    )
    problem, report = make_problem(writer, course, work, the_idea(), set(), [])
    assert report.status == "passed" and problem.picture is None
    assert all(images == [] for images in writer.images)
    assert all('"picture"' not in user for _, user in writer.calls)
    assert writer.schemas[-1] == prompts.review_schema()
    assert set(prompts.review_schema()["properties"]["scores"]["properties"]) == set(RUBRIC)
    assert "picture" not in student_view(problem)
    assert problem_from_reply(cart_reply(), "x").picture is None


# Found in review (2026-12-16).


def test_a_step_answered_from_the_caption_does_not_need_the_picture() -> None:
    # The page shows the picture's title under it, so the solve without the picture
    # sees the title too: a step answered from the title alone does not need the picture.
    course = leaf_course()
    ai = FakeAI({"solve": lambda user: {"steps": RIGHT if PICTURE["title"] in user else WRONG}})

    faults = picture_needed_faults(ai, picture_problem(), course.pictures[0])

    assert len(faults) == 1 and "never saw the picture" in faults[0]
    shown = view_in(ai.calls[0][1])["picture"]
    assert shown["title"] == PICTURE["title"] and shown["author"] == PICTURE["author"]
    assert "not shown" in shown["note"]


def leaf_number_step(prompt: str, answer: int) -> dict:
    return number_step() | {"prompt": prompt, "answer": answer, "hint": "Multiply."}


def test_a_fixed_number_given_in_the_text_must_still_change() -> None:
    course = leaf_course()
    data = leaf_problem()
    step = leaf_number_step("A leaf loses 12 g of water a day. How many grams in 3 days?", 36)
    data["steps"] = [*data["steps"], step]
    problem = Problem.model_validate(data)

    assert any("never change" in f for f in rule_faults(problem, course.pictures[0]))
    assert any("never change" in f for f in rule_faults(problem))


def test_a_number_the_picture_shows_may_be_named_in_the_text() -> None:
    picture = (
        leaf_course()
        .pictures[0]
        .model_copy(update={"shows": "A leaf drawn 200 times real size, with 3 labels."})
    )
    data = leaf_problem()
    step = leaf_number_step("The leaf is drawn 200 times real size. How many labels?", 3)
    data["steps"] = [*data["steps"], step]
    problem = Problem.model_validate(data)

    assert not any("never change" in f for f in rule_faults(problem, picture))
    # Without the picture's record, a number in the text cannot be told from one read off it.
    assert any("never change" in f for f in rule_faults(problem))


def test_alt_text_is_reviewed_against_the_steps_and_the_writer_is_told() -> None:
    assert "alt" in " ".join(PICTURE_RUBRIC.values()).lower()
    assert "picture_alt" in PICTURE_RUBRIC
    assert "alt text" in prompts.HOUSE_RULES and "caption" in prompts.HOUSE_RULES


def test_the_writer_hears_that_the_caption_and_alt_are_read_too(tmp_path) -> None:
    course = leaf_course()
    ai = FakeAI({"write": [problem_to_reply(picture_problem())]})
    idea = Idea.model_validate(idea_reply())

    write_problem(ai, course, lesson(course), idea, set(), folder=with_file(tmp_path))

    user = ai.calls[0][1]
    assert "title is shown under it" in user and "alt text" in user


def test_a_source_based_lesson_with_pictures_keeps_its_source_rules(tmp_path) -> None:
    course = leaf_course(source_based=True, sources=[SOURCE | {"lessons": ["1_1_leaves"]}])
    ai = FakeAI({"ideas": [{"ideas": [idea_reply()]}]})

    brainstorm(ai, course, lesson(course), folder=with_file(tmp_path))

    user = ai.calls[0][1]
    assert "use one from another lesson only for an idea that compares it" in user
    assert "practices only the lesson skills its source suits" in user
    assert "one source or one picture" in user


# The caption under the picture is seen by every student (decided 2026-12-21).


def captioned(title: str, date: str = "2010"):
    """The test picture with another title (and date) on Commons."""
    return leaf_course().pictures[0].model_copy(update={"title": title, "date": date})


def test_a_step_whose_answer_the_caption_names_is_a_fault() -> None:
    from practice_engine.generation_checks import caption_faults

    # Step 2's right answer, "Stoma", is in no wrong option and not in the text.
    faults = caption_faults(picture_problem(), captioned("Stoma diagram"))

    assert len(faults) == 1
    assert faults[0].startswith("step 2: the picture's caption")
    assert "'Stoma diagram'" in faults[0] and "('Stoma')" in faults[0]
    assert "the caption cannot change" in faults[0]


def test_a_plural_in_the_caption_still_names_the_answer() -> None:
    from practice_engine.generation_checks import caption_faults

    assert len(caption_faults(picture_problem(), captioned("Stomas of a leaf"))) == 1


def test_a_caption_that_names_a_wrong_option_too_is_no_fault() -> None:
    from practice_engine.generation_checks import caption_faults

    # The caption names both, so it cannot pick out the right one.
    assert caption_faults(picture_problem(), captioned("Stoma and upper skin")) == []


def test_a_caption_word_the_text_already_says_is_no_fault() -> None:
    from practice_engine.generation_checks import caption_faults

    picture = captioned("Stoma diagram")
    said = "Look at the diagram of a leaf and its stoma. Your goal: name its layers."
    assert caption_faults(picture_problem(prompt=said), picture) == []
    data = leaf_problem()
    data["steps"][1]["prompt"] = "Which part, a stoma or a layer, is on the underside?"
    assert caption_faults(Problem.model_validate(data), picture) == []


def test_generic_caption_words_never_count() -> None:
    from practice_engine.generation_checks import caption_faults

    data = leaf_problem()
    data["steps"][1]["options"] = ["Labelled diagram", "Upper skin", "Palisade cells"]
    data["steps"][1]["answer"] = "Labelled diagram"
    data["steps"][1]["feedback"] = {"Upper skin": "No.", "Palisade cells": "No."}
    problem = Problem.model_validate(data)
    title = "Labelled diagram of the leaf, multilingual version"
    assert caption_faults(problem, captioned(title)) == []


def test_a_number_step_answered_by_the_caption_date_is_a_fault() -> None:
    from practice_engine.generation_checks import caption_faults

    data = leaf_problem()
    step = leaf_number_step("In which year was this diagram drawn? Answer as a number.", 1912)
    data["steps"] = [*data["steps"], step]
    picture = captioned("Parts of a leaf", date="1912-05-09")

    faults = caption_faults(Problem.model_validate(data), picture)
    assert len(faults) == 1 and faults[0].startswith("step 4:") and "'1912'" in faults[0]
    data["prompt"] = "This diagram was drawn in 1912. " + data["prompt"]
    assert caption_faults(Problem.model_validate(data), picture) == []


def test_no_picture_no_caption_faults() -> None:
    from practice_engine.generation_checks import caption_faults

    assert caption_faults(picture_problem(), None) == []


def test_a_caption_giveaway_is_found_before_any_ai_call(tmp_path) -> None:
    course = leaf_course(pictures=[PICTURE | {"title": "Stoma diagram"}])
    ai = FakeAI({})

    faults = check_problem(
        ai, course, lesson(course), picture_problem(), [], folder=with_file(tmp_path)
    )

    assert len(faults) == 1 and "caption" in faults[0]
    assert ai.calls == []


def test_saved_problems_are_not_held_to_the_caption_rule(tmp_path) -> None:
    from practice_engine.live import load_generated, save_problems

    course = leaf_course(pictures=[PICTURE | {"title": "Stoma diagram"}])
    path = tmp_path / "generated" / "problems.json"
    save_problems(path, [picture_problem()])

    loaded, skipped = load_generated(course, path, folder=with_file(tmp_path))
    assert skipped == [] and loaded[0].id == "read_the_leaf"


def test_the_reviewer_asks_for_a_new_step_never_a_new_title() -> None:
    # Real run (2026-12-17): the reviewer asked to rename "Atherosclerosis diagram",
    # which no rewrite can do, so every rewrite was wasted.
    wording = PICTURE_RUBRIC["picture_needed"]
    assert "never ask to change the title" in wording and "change the step" in wording


def test_the_writer_reads_the_caption_exactly_as_the_page_prints_it(tmp_path) -> None:
    course = leaf_course()
    ai = FakeAI({"write": [problem_to_reply(picture_problem())]})
    idea = Idea.model_validate(idea_reply())

    write_problem(ai, course, lesson(course), idea, set(), folder=with_file(tmp_path))

    user = ai.calls[0][1]
    caption = f"{PICTURE['title']} · {PICTURE['author']} ({PICTURE['date']}) · {PICTURE['licence']}"
    assert f'Under it every student reads: "{caption}"' in user
    assert "It may name the topic" in user


def test_the_brainstorm_hears_that_each_pictures_title_is_printed_under_it(tmp_path) -> None:
    course = leaf_course()
    ai = FakeAI({"ideas": [{"ideas": [idea_reply()]}]})

    brainstorm(ai, course, lesson(course), folder=with_file(tmp_path))

    assert "Each picture's title is printed under it" in ai.calls[0][1]


# Found in review (2026-12-22): one shared word refused good steps, and exact titles passed.


def one_step(kind: str, answer, wrong: tuple[str, ...] = (), prompt: str = "What is it?"):
    """A picture problem with one step (enough for the caption check alone)."""
    step = {
        "prompt": prompt,
        "kind": kind,
        "answer": answer,
        "hint": "Look again.",
        "skill": "leaf_parts",
        "explanation": "The picture shows it.",
    }
    if kind == "choice":
        step |= {"options": [answer, *wrong], "feedback": dict.fromkeys(wrong, "No.")}
    prompt = "Look at the picture. Your goal: work out what it shows."
    return Problem.model_validate(leaf_problem(title="Read it", prompt=prompt, steps=[step]))


@pytest.mark.parametrize(
    ("title", "answer", "wrong"),
    [
        (
            "Blood flow into the lungs",
            "Oxygen passes into the capillaries",
            ("Oxygen leaves through the veins", "Oxygen stays where it was"),
        ),
        (
            "Alliances between the powers, 1914",
            "Treaties between states pulled in allies",
            ("Every state wanted colonies", "Trade had stopped"),
        ),
        (
            "Blood circulation",
            "Less blood reaches the leg",
            ("More oxygen reaches the leg", "The leg grows warmer"),
        ),
        ("Figure 40 03 02", "Tube 2", ("Tube 1", "Tube 3")),
        ("Arteries and veins", "Arteries", ("Veins", "Nerves")),
        ("Leaf drawing", "A drawing", ("A photograph", "A map")),  # the picture's kind
        ("Human heart 2", "Tube 2", ("Tube 1", "Tube 3")),
        # A lettered part, or a little word, is not named by "a" or "in" in the title.
        ("Diagram of a leaf", "A", ("B", "C")),
        ("Blood in the heart", "In", ("Out", "Neither")),
    ],
)
def test_a_caption_that_only_shares_a_word_with_the_answer_is_no_fault(
    title: str, answer: str, wrong: tuple[str, ...]
) -> None:
    from practice_engine.generation_checks import caption_faults

    assert caption_faults(one_step("choice", answer, wrong), captioned(title)) == []


@pytest.mark.parametrize(
    ("title", "answer", "wrong"),
    [
        ("Right ventricle", "Right ventricle", ("Left ventricle", "Right atrium")),
        (
            "The Triple Entente, 1914",
            "Triple Entente",
            ("Triple Alliance", "Entente Cordiale", "Entente"),
        ),
        ("Stoma of a leaf", "It is a stoma", ("It is a root", "It is a vein")),
        ("Stoma of a leaf", "The open stoma", ("The open root", "The open vein")),
        ("DNA replication", "DNA", ("RNA", "ATP")),
        ("The Sun and planets", "The Sun", ("The Moon", "Mars")),
        ("Darwin's finches", "Darwin", ("Lamarck", "Mendel")),
        ("Europe in 1914", "1914", ("1871", "1939")),
        ("心脏结构图", "心脏", ("肺", "肝")),
    ],
)
def test_a_caption_that_names_the_whole_answer_is_a_fault(
    title: str, answer: str, wrong: tuple[str, ...]
) -> None:
    from practice_engine.generation_checks import caption_faults

    faults = caption_faults(one_step("choice", answer, wrong), captioned(title))
    assert len(faults) == 1 and f"('{answer}')" in faults[0]


def test_the_captions_year_answers_a_choice_step_too() -> None:
    from practice_engine.generation_checks import caption_faults

    problem = one_step("choice", "In 1912", ("In 1905", "In 1918"))
    assert len(caption_faults(problem, captioned("The boiling point", "1912-10-02"))) == 1
    assert caption_faults(problem, captioned("The boiling point", "1914-10-02")) == []


def test_the_makers_name_counts_only_when_the_answer_is_the_maker() -> None:
    from practice_engine.generation_checks import caption_faults

    def by(author: str):
        return captioned("Diagram 12").model_copy(update={"author": author})

    lungs = one_step("choice", "The lungs", ("The liver", "The brain"))
    assert caption_faults(lungs, by("National Heart, Lung and Blood Institute")) == []
    hill = one_step("choice", "Colonies on a hill", ("Colonies apart", "Colonies at sea"))
    assert caption_faults(hill, by("Leonard Raven-Hill")) == []
    for answer in ("Leonard Raven-Hill", "Raven-Hill"):
        maker = one_step("choice", answer, ("John Tenniel", "Thomas Nast"))
        assert len(caption_faults(maker, by("Leonard Raven-Hill"))) == 1


@pytest.mark.parametrize(
    ("title", "date", "answer", "refused"),
    [
        # Years a little apart are different answers.
        ("The boiling point", "1912-10-02", 1914, False),
        ("Europe 1945", "", 1939, False),
        ("The boiling point", "1912-10-02", 1912, True),
        ("Europe 1945", "", 1945, True),
        # A number that only labels the file or figure says nothing about the picture.
        ("Figure 40 03 02", "", 2, False),
        ("Figure 4", "", 4, False),
        ("Leaf 02 cut open", "", 2, False),
        ("The boiling point", "1912-10-02", 10, False),
        ("Human heart 4", "", 4, False),
        ("Figure_400", "", 400, False),
        ("Map_of_the_13_colonies", "", 13, True),
        ("The 13 colonies", "", 13, True),
    ],
)
def test_a_caption_number_must_be_the_answer_exactly(
    title: str, date: str, answer: int, refused: bool
) -> None:
    from practice_engine.generation_checks import caption_faults

    faults = caption_faults(one_step("number", answer), captioned(title, date))
    assert len(faults) == int(refused)
    assert all(f"('{answer}')" in fault for fault in faults)


def test_a_nearby_year_in_the_text_does_not_hide_a_giveaway() -> None:
    from practice_engine.generation_checks import caption_faults

    problem = one_step("number", 1912, prompt="The war ended in 1918. When was this drawn?")
    assert len(caption_faults(problem, captioned("The boiling point", "1912"))) == 1


def test_every_version_of_a_template_is_checked_against_the_caption() -> None:
    from practice_engine.generation_checks import caption_faults

    for organs in (("heart", "kidney"), ("kidney", "heart")):
        problem = one_step("choice", "The {organ}", ("The liver", "The brain"))
        problem.settings = [{"organ": organ} for organ in organs]
        faults = caption_faults(problem, captioned("Heart diagram"))
        assert len(faults) == 1 and "('The heart')" in faults[0]


def test_a_caption_that_lists_an_order_steps_items_in_order_is_a_fault() -> None:
    from practice_engine.generation_checks import caption_faults

    title = "Mitosis: prophase, metaphase, anaphase"
    ordered = one_step("order", ["Prophase", "Metaphase", "Anaphase"])
    assert len(caption_faults(ordered, captioned(title))) == 1
    other = one_step("order", ["Metaphase", "Prophase", "Anaphase"])
    assert caption_faults(other, captioned(title)) == []


def test_a_caption_that_lists_the_order_the_problem_gives_is_no_fault() -> None:
    from practice_engine.generation_checks import caption_faults

    said = "Is prophase, metaphase, anaphase the right order?"
    ordered = one_step("order", ["Prophase", "Metaphase", "Anaphase"], prompt=said)
    assert caption_faults(ordered, captioned("Mitosis: prophase, metaphase, anaphase")) == []


def test_a_templates_changing_answer_is_never_the_captions() -> None:
    from practice_engine.generation_checks import caption_faults

    problem = one_step("number", "n", prompt="How many cells?")
    data = problem.model_dump() | {"numbers": {"n": {"start": 12, "stop": 14, "step": 1}}}
    problem = Problem.model_validate(data)
    assert caption_faults(problem, captioned("The 13 cells")) == []


# A guess is no proof that a step does not need its picture (review, 2026-12-22).


def on_basis(*bases: str):
    """A solver without the picture that lands on every right answer, saying each time
    how it got there: the first basis on its first try, and so on."""
    left = list(bases)

    def solve(user: str) -> dict:
        basis = left.pop(0)
        return {"steps": [answer | {"basis": basis} for answer in RIGHT]}

    return FakeAI({"solve": solve})


def test_a_lucky_guess_does_not_count_as_not_needing_the_picture() -> None:
    picture = leaf_course().pictures[0]

    ai = on_basis("guessed", "guessed")
    assert picture_needed_faults(ai, picture_problem(), picture) == []

    step = ai.schemas[0]["properties"]["steps"]["items"]
    assert step["properties"]["basis"]["enum"] == ["known", "guessed"]
    assert list(step["properties"]) == ["work", "basis", "answer"]  # said before answering
    assert_strict(ai.schemas[0])
    assert '"basis"' in ai.calls[0][1] and "ruling out" in ai.calls[0][1]


def test_an_answer_known_even_once_does_not_need_the_picture() -> None:
    picture = leaf_course().pictures[0]
    for bases in (("known", "guessed"), ("guessed", "known"), ("known", "known")):
        assert len(picture_needed_faults(on_basis(*bases), picture_problem(), picture)) == 1
    # A solver that does not say how it knew is taken to know: the check stays strict.
    ai = FakeAI({"solve": lambda user: {"steps": RIGHT}})
    assert len(picture_needed_faults(ai, picture_problem(), picture)) == 1


def test_the_solve_with_the_picture_asks_what_it_always_asked(tmp_path) -> None:
    course = leaf_course()
    ai = FakeAI({"solve": lambda user: {"steps": RIGHT}, "review": [good_review()]})
    check_problem(ai, course, lesson(course), picture_problem(), [], folder=with_file(tmp_path))
    assert ai.schemas[0] == prompts.solver_schema() and '"basis"' not in ai.calls[0][1]


def test_the_note_on_a_needless_picture_fits_the_picture() -> None:
    ai = FakeAI({"solve": lambda user: {"steps": RIGHT}})
    diagram = leaf_course().pictures[0]  # one-word labels: nothing long enough to quote
    (fault,) = picture_needed_faults(ai, picture_problem(), diagram)
    assert "its mark or place" in fault and "quote" not in fault

    cartoon = diagram.model_copy(update={"shows": 'A cartoon. "IF YOU STRIKE MY FRIEND".'})
    (fault,) = picture_needed_faults(ai, picture_problem(), cartoon)
    assert "its mark or place" in fault and "quote the ones" in fault


def test_a_wrong_solve_says_the_solver_saw_the_picture(tmp_path) -> None:
    course = leaf_course()
    ai = FakeAI({"solve": lambda user: {"steps": WRONG}})
    faults = check_problem(
        ai, course, lesson(course), picture_problem(), [], folder=with_file(tmp_path)
    )
    assert "a solver who saw only the question and its picture answered" in faults[0]


# One clear rule for picture steps (review, 2026-12-22): the prompts asked for reasoning
# the solver knew from the subject alone, and refused whatever a title "implies".


def picture_prompts(tmp_path) -> dict[str, str]:
    """What the brainstorm and the writer are sent for the leaf lesson's picture."""
    course = leaf_course()
    folder = with_file(tmp_path)
    ai = FakeAI(
        {"ideas": [{"ideas": [idea_reply()]}], "write": [problem_to_reply(picture_problem())]}
    )
    brainstorm(ai, course, lesson(course), folder=folder)
    idea = Idea.model_validate(idea_reply())
    write_problem(ai, course, lesson(course), idea, set(), folder=folder)
    return dict(ai.calls)


def test_a_title_may_name_the_topic_but_not_answer_a_step(tmp_path) -> None:
    asked = picture_prompts(tmp_path) | {"review": PICTURE_RUBRIC["picture_needed"]}
    for text in asked.values():
        assert "may name the topic" in text
        assert "never saw the picture" in text  # the test each step must pass
        for too_wide in ("names or implies", "says or implies", "hints at"):
            assert too_wide not in text


def test_every_picture_prompt_says_how_a_step_can_need_the_picture(tmp_path) -> None:
    for text in (prompts.HOUSE_RULES, picture_prompts(tmp_path)["ideas"]):
        text = " ".join(text.split())
        assert "by its mark or its place" in text
        assert "answer changes with which part it is" in text
    assert "Cover the picture" in prompts.WRITER_SYSTEM  # the writer's own last check


def test_a_step_that_does_not_use_the_picture_may_be_answered_without_it() -> None:
    # Rule 11 asks for most steps, so the reviewer and the last check may not ask for all.
    assert "Most steps can be answered only by looking" in " ".join(prompts.HOUSE_RULES.split())
    assert "could answer a step that uses the picture" in PICTURE_RUBRIC["picture_needed"]
    last_check = " ".join(prompts.WRITER_SYSTEM.split("Cover the picture")[1].split())
    assert "Most steps must need the picture" in last_check
    assert "every step you can answer" not in last_check


def test_the_picture_rules_do_not_contradict_each_other(tmp_path) -> None:
    rules = " ".join(prompts.HOUSE_RULES.split())
    # Options and explanations may name what the picture shows; the questions may not.
    assert "Options and explanations may name it" in rules
    # What the picture shows is given: rule 1 does not ask for it in words.
    assert "What the picture shows counts as given" in rules
    assert "counts as given" in PICTURE_RUBRIC["picture_needed"]
    # The blind solver reads every step at once, so a later step can give one away.
    assert "No step says what another step asks the student to read" in rules


def test_the_description_gives_a_student_something_to_reason_from() -> None:
    look = " ".join(prompts.PICTURE_LOOK_SYSTEM.split())
    assert "larger, thicker, narrower" in look and "what each arrow or line joins" in look


# Picture ideas are not lost without a word (review, 2026-12-22).


def test_a_needless_picture_and_the_reviewers_notes_reach_the_writer_together(tmp_path) -> None:
    # Each check hid the next one's faults, so a picture problem's last try was often
    # the first the reviewer saw.
    course = leaf_course()
    review = good_review()
    review["scores"]["hints_help"] = 3
    review["notes"]["hints_help"] = "Step 2's hint is vague."
    ai = FakeAI({"solve": lambda user: {"steps": RIGHT}, "review": [review]})

    faults = check_problem(
        ai, course, lesson(course), picture_problem(), [], folder=with_file(tmp_path)
    )

    assert len(faults) == 2 and "never saw the picture" in faults[0]
    assert faults[1] == "review, hints_help (3/5): Step 2's hint is vague."


def two_skill_course() -> Course:
    course = leaf_course(
        skills=[
            {"id": "leaf_parts", "name": "the parts of a leaf"},
            {"id": "leaf_food", "name": "how a leaf makes food"},
        ]
    )
    lesson(course).skills = ["leaf_parts", "leaf_food"]
    return course


def test_a_lesson_with_a_picture_and_no_idea_on_it_is_asked_once_more(tmp_path) -> None:
    course = two_skill_course()
    # The first idea on the picture practices only a skill the picture does not suit.
    first = [idea_reply("Unsuited", skills=["leaf_food"]), idea_reply("Plain", picture="")]
    ai = FakeAI({"ideas": [{"ideas": first}, {"ideas": [idea_reply("On the picture")]}]})
    dropped: list[str] = []

    kept = brainstorm(ai, course, lesson(course), folder=with_file(tmp_path), dropped=dropped)

    assert [(i.title, i.picture) for i in kept] == [
        ("Plain", ""),
        ("On the picture", PICTURE["id"]),
    ]
    assert len(ai.calls) == 2 and "None of these ideas" in ai.calls[1][1]
    assert dropped == [
        "'Unsuited': it practices no skill of this lesson that its source or picture suits."
    ]


def test_an_idea_on_the_picture_or_a_focus_means_no_second_ask(tmp_path) -> None:
    course = leaf_course()
    folder = with_file(tmp_path)
    ai = FakeAI({"ideas": [{"ideas": [idea_reply()]}]})
    assert len(brainstorm(ai, course, lesson(course), folder=folder)) == 1
    # Live writing asks for a few ideas on one skill, and takes the first that fits.
    ai = FakeAI({"ideas": [{"ideas": [idea_reply(picture="")]}]})
    assert len(brainstorm(ai, course, lesson(course), focus="leaf_parts", folder=folder)) == 1


def test_each_idea_thrown_away_says_why(tmp_path) -> None:
    course = two_skill_course()
    ideas = [
        idea_reply("Kept", picture="", skills=["leaf_parts"]),
        idea_reply("kept", picture="", skills=["leaf_parts"]),
        idea_reply("Off the skill", picture="", skills=["leaf_food"]),
        {"title": "No shape"},
    ]
    dropped: list[str] = []
    ai = FakeAI({"ideas": [{"ideas": ideas}]})
    kept = brainstorm(ai, course, lesson(course), focus="leaf_parts", dropped=dropped)
    assert [idea.title for idea in kept] == ["Kept"]
    assert dropped[:2] == [
        "'kept': an earlier idea has its title.",
        "'Off the skill': it does not practice leaf_parts.",
    ]
    assert len(dropped) == 3 and "does not have an idea's shape" in dropped[2]


def test_the_chooser_is_told_to_keep_an_idea_on_a_picture() -> None:
    course = leaf_course()
    plain = Idea.model_validate(idea_reply("Plain", picture=""))
    pictured = Idea.model_validate(idea_reply("On the picture"))
    for ideas, told in (([plain, pictured], True), ([plain], False)):
        ai = FakeAI({"choose": [{"titles": ["Plain"]}]})
        choose_ideas(ai, course, lesson(course), ideas, keep=1)
        assert ("at least one idea built on a picture" in ai.calls[0][1]) is told


def test_the_generate_command_says_what_became_of_the_picture_ideas(tmp_path, capsys) -> None:
    from practice_engine.generate import main

    folder = tmp_path / "test-biology"
    folder.mkdir()
    course = leaf_course()
    save_course(folder, course, [(course.pictures[0], PNG)])
    ai = picture_ai()
    ai.replies["ideas"] = [{"ideas": [idea_reply(), idea_reply("Made up", picture="nope")]}]
    ai.replies["choose"] = [{"titles": ["Name the layers"]}]

    assert main(["test-biology", "--lesson", "1_1_leaves", "--count", "1"], ai, tmp_path) == 0

    shown = capsys.readouterr().out
    assert "1 usable idea, 1 on a picture; writing 1, 1 on a picture." in shown
    lines = (tmp_path / "generated" / "test-biology" / "report.jsonl").read_text().splitlines()
    first = json.loads(lines[0])
    assert [i["title"] for i in first["ideas"]] == ["Name the layers"]
    assert first["dropped_ideas"] == ["'Made up': it names no picture of this lesson."]
    assert first["chosen"] == ["Name the layers"]
