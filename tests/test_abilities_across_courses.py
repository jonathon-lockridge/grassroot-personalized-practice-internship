"""Abilities that go with the student (T11d, T11e): answers in one course show up as
ability numbers when the student opens another course.

Every test uses its own data folder and saved file in a temporary folder (pytest's
`tmp_path`) and tiny courses (ability_courses.py), never the real data folder.
"""

from pathlib import Path

import pytest
from ability_courses import tiny_course, write_course

from practice_engine.courses import load_every_course

BIOLOGY = tiny_course("test-biology", "Test biology", "read_a_graph")
HISTORY = tiny_course("test-history", "Test history", "read_a_graph", skill="s_two")


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """A data folder with the two tiny courses, as data/<folder>/course.json."""
    folder = tmp_path / "data"
    write_course(folder, "biology", BIOLOGY)
    write_course(folder, "history", HISTORY)
    return folder


# ---------- knowing every course ----------


def test_every_course_in_the_data_folder_is_loaded(data: Path) -> None:
    courses, lines = load_every_course(data)

    assert [course.id for course in courses] == ["test-biology", "test-history"]
    assert lines == []


def test_a_broken_course_is_left_out_with_one_line(data: Path) -> None:
    (data / "broken").mkdir()
    (data / "broken" / "course.json").write_text("{ not json", encoding="utf-8")
    write_course(data, "faulty", tiny_course("test-faulty", "Test faulty", "not_an_ability"))

    courses, lines = load_every_course(data)

    assert [course.id for course in courses] == ["test-biology", "test-history"]
    assert len(lines) == 2
    assert "'broken'" in lines[0] and "not valid JSON" in lines[0]
    assert "'faulty'" in lines[1] and "not_an_ability" in lines[1]
    assert all("\n" not in line for line in lines)


def test_a_course_id_used_twice_is_kept_once(data: Path) -> None:
    write_course(data, "zz-copy", tiny_course("test-biology", "Copy", "compare"))

    courses, lines = load_every_course(data)

    assert [course.title for course in courses] == ["Test biology", "Test history"]
    assert len(lines) == 1 and "'zz-copy'" in lines[0]


def test_an_empty_or_missing_data_folder_has_no_courses(tmp_path: Path) -> None:
    assert load_every_course(tmp_path) == ([], [])
    assert load_every_course(tmp_path / "missing") == ([], [])


def test_written_problems_are_part_of_a_course(data: Path) -> None:
    first = HISTORY.problems[0]
    # Two choice steps: a written problem's numbers must change (a house rule).
    again = first.steps[0].model_copy(
        update={
            "prompt": "Is this one wrong?",
            "answer": "No",
            "feedback": {"Yes": "Look again.", "Maybe": "Pick one."},
            "hint": "Look once more.",
        }
    )
    choices = {"steps": [first.steps[0], again], "generated": True}
    written = first.model_copy(update={"id": "written_one", "title": "Written"} | choices)
    copied = first.model_copy(update={"id": "written_two"} | choices)  # same title: skipped
    folder = data / "generated" / "history"
    folder.mkdir(parents=True)
    saved = f"[{written.model_dump_json()}, {copied.model_dump_json()}]"
    (folder / "problems.json").write_text(saved, encoding="utf-8")

    courses, lines = load_every_course(data)

    history = next(course for course in courses if course.id == "test-history")
    assert [problem.id for problem in history.problems] == ["first", "written_one"]
    assert lines == ["Course in 'history': 1 written problem skipped."]
