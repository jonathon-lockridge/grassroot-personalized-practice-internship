"""Tests for pictures in the course format (T7h6): the Picture record, the course
checker's rules for it, and reading a saved picture from the course folder. The
picture here is a stand-in written for the tests, not a real file from Commons."""

from pathlib import Path

import pytest

from practice_engine.models import (
    Course,
    Picture,
    fill_problem,
    picture_path,
    read_picture,
    validate_course,
)

PICTURE = {
    "id": "leaf_diagram",
    "title": "Parts of a leaf",
    "author": "A test author",
    "date": "2010",
    "licence": "CC BY-SA 4.0",
    "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/",
    "url": "https://commons.wikimedia.org/wiki/File:Leaf.png",
    "file": "leaf_diagram.png",
    "alt": "A leaf cut open, with its layers labelled.",
    "shows": "A leaf in cross-section with labels: upper skin, palisade cells, stoma.",
    "width": 960,
    "height": 640,
    "lessons": ["1_1_leaves"],
    "skills": ["leaf_parts"],
}
SOURCE = {
    "id": "town_letter",
    "title": "Letter",
    "author": "A test author",
    "date": "1770",
    "text": "We will buy no goods.",
    "credit": "A test archive",
    "url": "https://example.org/letter",
}
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 50


def leaf_problem(**changes) -> dict:
    problem = {
        "id": "read_the_leaf",
        "title": "Read the leaf",
        "prompt": "Look at the diagram. Your goal: name the parts of a leaf.",
        "difficulty": 1,
        "picture": "leaf_diagram",
        "steps": [
            {
                "prompt": "Which layer is labelled at the top?",
                "kind": "choice",
                "options": ["Upper skin", "Stoma", "Root"],
                "answer": "Upper skin",
                "feedback": {"Stoma": "The stoma is underneath.", "Root": "Leaves have no root."},
                "hint": "Read the top label.",
                "skill": "leaf_parts",
                "explanation": "The top label reads upper skin.",
            }
        ],
    }
    return problem | changes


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
                        "notes": ["Leaves make food."],
                    }
                ],
            }
        ],
        "pictures": [PICTURE],
        "problems": [leaf_problem()],
    }
    return Course.model_validate(data | changes)


def test_a_problem_built_on_a_picture_is_a_sound_course() -> None:
    course = leaf_course()
    assert validate_course(course) == []
    assert course.pictures[0].credit == "Wikimedia Commons"
    assert course.problems[0].picture == "leaf_diagram"


@pytest.mark.parametrize(
    "field", ["title", "author", "licence", "licence_url", "url", "file", "alt", "shows"]
)
def test_every_field_of_a_picture_is_needed(field: str) -> None:
    course = leaf_course(pictures=[PICTURE | {field: " "}])
    assert any(f"empty {field}" in fault for fault in validate_course(course))


def test_a_picture_may_have_no_date() -> None:
    assert validate_course(leaf_course(pictures=[PICTURE | {"date": ""}])) == []


@pytest.mark.parametrize("name", ["../x.jpg", "a/b.jpg", "X.JPG", "x.svg", "x.jpg.html", ".png"])
def test_unsafe_picture_file_names_are_refused(name: str) -> None:
    course = leaf_course(pictures=[PICTURE | {"file": name}])
    assert any("file name" in fault for fault in validate_course(course))
    with pytest.raises(ValueError):
        picture_path(Path("course"), course.pictures[0])


@pytest.mark.parametrize(
    "licence",
    [
        "CC BY-NC 4.0",
        "GFDL",
        "CC BY-ND 2.0",
        "Fair use",
        "",
        # Found in review (2026-12-16): non-commercial or no-changes words at the end.
        "CC BY 4.0 NC",
        "CC BY-SA 2.0 ND",
        "CC BY 4.0 NC ND",
        "CC BY 4.0 US NC",
        "CC BY 4.0 NONCOMMERCIAL",
    ],
)
def test_only_free_licences_are_allowed(licence: str) -> None:
    course = leaf_course(pictures=[PICTURE | {"licence": licence}])
    assert any("licence" in fault for fault in validate_course(course))


@pytest.mark.parametrize("field", ["url", "licence_url"])
def test_picture_links_must_be_https(field: str) -> None:
    course = leaf_course(pictures=[PICTURE | {field: "http://example.org/x"}])
    assert any("https://" in fault for fault in validate_course(course))


def test_picture_ids_and_files_are_unique_and_sizes_real() -> None:
    twin = PICTURE | {"title": "Another"}
    faults = validate_course(leaf_course(pictures=[PICTURE, twin]))
    assert any("used more than once" in fault for fault in faults)
    assert any("leaf_diagram.png" in fault for fault in faults)
    flat = leaf_course(pictures=[PICTURE | {"width": 0}])
    assert any("size" in fault for fault in validate_course(flat))


def test_a_pictures_lessons_and_skills_must_be_in_the_course() -> None:
    course = leaf_course(pictures=[PICTURE | {"lessons": ["9_9_x"], "skills": ["nope"]}])
    faults = validate_course(course)
    assert any("9_9_x" in fault for fault in faults)
    assert any("nope" in fault for fault in faults)


def test_a_picture_the_course_does_not_have_is_a_fault() -> None:
    course = leaf_course(problems=[leaf_problem(picture="missing_picture")])
    assert any("missing_picture" in fault for fault in validate_course(course))


def test_a_problem_has_a_source_or_a_picture_but_not_both() -> None:
    course = leaf_course(sources=[SOURCE], problems=[leaf_problem(source="town_letter")])
    assert any("both" in fault for fault in validate_course(course))


def test_a_source_based_course_accepts_a_problem_built_on_a_picture() -> None:
    course = leaf_course(source_based=True)
    assert validate_course(course) == []
    bare = leaf_course(source_based=True, problems=[leaf_problem(picture=None)])
    assert any("has no source or picture" in fault for fault in validate_course(bare))


def test_a_template_keeps_its_picture_in_every_version() -> None:
    problem = leaf_course().problems[0]
    problem.settings = [{"plant": "an oak"}, {"plant": "a maple"}]
    problem.prompt = "Look at the diagram of {plant} leaf. Your goal: name its parts."
    assert fill_problem(problem, 3).picture == "leaf_diagram"


def test_a_lessons_picture_plan_loads_and_saves() -> None:
    data = leaf_course().model_dump()
    data["units"][0]["lessons"][0]["picture_plan"] = {"wanted": False, "why": "Words do it."}
    course = Course.model_validate(data)

    plan = course.units[0].lessons[0].picture_plan
    assert plan is not None and plan.wanted is False and plan.why == "Words do it."
    again = Course.model_validate_json(course.model_dump_json())
    assert again.units[0].lessons[0].picture_plan == plan
    assert leaf_course().units[0].lessons[0].picture_plan is None


def test_read_picture_gives_bytes_and_mime_and_none_when_missing(tmp_path) -> None:
    picture = Picture.model_validate(PICTURE)
    assert read_picture(tmp_path, picture) is None
    assert read_picture(None, picture) is None

    (tmp_path / "pictures").mkdir()
    (tmp_path / "pictures" / "leaf_diagram.png").write_bytes(PNG)
    assert picture_path(tmp_path, picture) == tmp_path / "pictures" / "leaf_diagram.png"
    assert read_picture(tmp_path, picture) == (PNG, "image/png")

    unsafe = picture.model_copy(update={"file": "../course.json"})
    (tmp_path / "course.json").write_text("{}")
    assert read_picture(tmp_path, unsafe) is None


@pytest.mark.parametrize(
    "licence", ["Public domain", "CC0", "CC BY 4.0", "CC BY-SA 3.0 DE", "CC BY 3.0 US", "CC BY 2.5"]
)
def test_free_licences_pass_the_course_checker(licence: str) -> None:
    course = leaf_course(pictures=[PICTURE | {"licence": licence}])
    assert not any("licence" in fault for fault in validate_course(course))
