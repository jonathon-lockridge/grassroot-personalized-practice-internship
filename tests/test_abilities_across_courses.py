"""Abilities that go with the student (T11d, T11e): answers in one course show up as
ability numbers when the student opens another course.

Every test uses its own data folder and saved file in a temporary folder (pytest's
`tmp_path`) and tiny courses (ability_courses.py), never the real data folder.
"""

import errno
import json
import os
import re
import threading
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest
from ability_courses import RIGHT_CHOICE, WRONG_CHOICE, tiny_course, write_course
from fastapi.testclient import TestClient
from test_api import Clock

from practice_engine.abilities import load_abilities, shared_abilities
from practice_engine.api import PAGE, create_app
from practice_engine.courses import load_every_course
from practice_engine.live import check_generated, lesson_faults, read_generated, save_problems
from practice_engine.mastery import START_MASTERY
from practice_engine.models import (
    Course,
    Picture,
    Problem,
    Source,
    StepAnswer,
    generated_file,
    load_course,
    picture_path,
    save_course,
)
from practice_engine.storage import open_storage, save_answer

BIOLOGY = tiny_course("test-biology", "Test biology", "read_a_graph")
HISTORY = tiny_course("test-history", "Test history", "read_a_graph", skill="s_two")


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """A data folder with the two tiny courses, as data/<folder>/course.json."""
    folder = tmp_path / "data"
    write_course(folder, "biology", BIOLOGY)
    write_course(folder, "history", HISTORY)
    return folder


def app_for(data: Path, folder: str, clock: Clock, db: Path | None = None) -> TestClient:
    """The app serving data/<folder>/course.json, with every course in `data` known."""
    db = db or data.parent / "practice.db"
    return TestClient(create_app(data / folder / "course.json", db, clock=clock, data_folder=data))


def answer_first_step(client: TestClient, given: str = RIGHT_CHOICE, nickname: str = "sam"):
    """Open problem "first" and answer its step 1 (the one with an ability)."""
    started = client.get("/api/problems/first").json()["started_at"]
    reply = client.post(
        "/api/answer",
        json={
            "nickname": nickname,
            "problem_id": "first",
            "step_position": 1,
            "given": given,
            "seconds": 20,
            "hints_used": 0,
            "attempt": 1,
            "started_at": started,
        },
    )
    assert reply.status_code == 200, reply.text


def abilities(client: TestClient, nickname: str = "sam") -> list[dict]:
    reply = client.post("/api/abilities", json={"nickname": nickname})
    assert reply.status_code == 200, reply.text
    return reply.json()["abilities"]


def written_problem(problem_id: str, title: str = "Written") -> Problem:
    """A sound problem for test-history, as an AI might write it. Two choice steps: a
    written problem's numbers must change (a house rule)."""
    first = HISTORY.problems[0]
    again = first.steps[0].model_copy(
        update={
            "prompt": "Is this one wrong?",
            "answer": "No",
            "feedback": {"Yes": "Look again.", "Maybe": "Pick one."},
            "hint": "Look once more.",
        }
    )
    steps = [first.steps[0], again]
    changes = {"id": problem_id, "title": title, "steps": steps, "generated": True}
    return first.model_copy(update=changes, deep=True)


# ---------- knowing every course ----------


def test_every_course_in_the_data_folder_is_loaded(data: Path) -> None:
    courses, lines = load_every_course(data)

    assert [known.course.id for known in courses] == ["test-biology", "test-history"]
    assert lines == []


def test_a_broken_course_is_left_out_with_one_line(data: Path) -> None:
    (data / "broken").mkdir()
    (data / "broken" / "course.json").write_text("{ not json", encoding="utf-8")
    write_course(data, "faulty", tiny_course("test-faulty", "Test faulty", "not_an_ability"))

    courses, lines = load_every_course(data)

    assert [known.course.id for known in courses] == ["test-biology", "test-history"]
    assert len(lines) == 2
    assert "'broken'" in lines[0] and "not valid JSON" in lines[0]
    assert "'faulty'" in lines[1] and "not_an_ability" in lines[1]
    assert all("\n" not in line for line in lines)


def test_a_course_id_used_twice_is_kept_once(data: Path) -> None:
    write_course(data, "zz-copy", tiny_course("test-biology", "Copy", "compare"))

    courses, lines = load_every_course(data)

    assert [known.course.title for known in courses] == ["Test biology", "Test history"]
    assert len(lines) == 1 and "'zz-copy'" in lines[0]


def test_the_served_course_is_not_loaded_again(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    read = []

    def counting(path):
        read.append(Path(path).parent.name)
        return load_course(path)

    monkeypatch.setattr("practice_engine.courses.load_course", counting)
    app_for(data, "biology", Clock())

    assert read == ["history"]


def test_another_folder_with_the_served_courses_id_is_left_out_with_a_line(
    data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_course(data, "a-copy", tiny_course("test-biology", "Copy", "read_a_graph"))
    clock = Clock()
    biology = app_for(data, "biology", clock)
    answer_first_step(biology)

    assert [a["courses"] for a in abilities(biology)] == [["Test biology"]]
    printed = capsys.readouterr().out
    assert "'a-copy'" in printed and "'biology'" not in printed


def test_an_empty_or_missing_data_folder_has_no_courses(tmp_path: Path) -> None:
    assert load_every_course(tmp_path) == ([], [])
    assert load_every_course(tmp_path / "missing") == ([], [])


def test_written_problems_are_part_of_a_course(data: Path) -> None:
    first = HISTORY.problems[0]
    copied = written_problem("written_two", first.title)  # same title: skipped
    save_problems(generated_file(data, "history"), [written_problem("written_one"), copied])

    courses, lines = load_every_course(data)

    history = next(k.course for k in courses if k.course.id == "test-history")
    assert [problem.id for problem in history.problems] == ["first", "written_one"]
    assert lines == ["Course in 'history': 1 written problem skipped."]


def test_written_problems_that_cant_be_read_leave_the_course_in(data: Path) -> None:
    folder = data / "generated" / "history"
    folder.mkdir(parents=True)
    (folder / "problems.json").write_bytes(b"\xff\xfe not text")  # not UTF-8

    courses, lines = load_every_course(data)

    history = next(k.course for k in courses if k.course.id == "test-history")
    assert [problem.id for problem in history.problems] == ["first"]
    assert len(lines) == 1 and "'history'" in lines[0] and "\n" not in lines[0]


# ---------- the request: POST /api/abilities ----------


def test_answers_in_one_course_show_up_in_another(data: Path) -> None:
    clock = Clock()
    biology, history = app_for(data, "biology", clock), app_for(data, "history", clock)
    answer_first_step(biology)

    shown = abilities(history)

    graph = next(a for a in load_abilities() if a.id == "read_a_graph")
    assert len(shown) == 1
    assert shown[0]["id"] == "read_a_graph"
    assert shown[0]["name"] == graph.name
    assert shown[0]["means"] == graph.means
    assert shown[0]["mastery"] > START_MASTERY
    assert shown[0]["first_tries"] == 1
    assert shown[0]["courses"] == ["Test biology"]


def test_the_same_ability_in_two_courses_adds_up(data: Path) -> None:
    clock = Clock()
    biology, history = app_for(data, "biology", clock), app_for(data, "history", clock)
    answer_first_step(biology)
    after_one = abilities(history)[0]["mastery"]
    answer_first_step(history)

    shown = abilities(biology)

    assert shown[0]["courses"] == ["Test biology", "Test history"]
    assert shown[0]["first_tries"] == 2
    assert shown[0]["mastery"] > after_one


def test_a_wrong_answer_lowers_an_ability(data: Path) -> None:
    clock = Clock()
    biology, history = app_for(data, "biology", clock), app_for(data, "history", clock)
    answer_first_step(biology)
    after_right = abilities(biology)[0]["mastery"]
    answer_first_step(history, given=WRONG_CHOICE)

    assert abilities(biology)[0]["mastery"] < after_right


def test_a_new_student_has_no_abilities_yet(data: Path) -> None:
    assert abilities(app_for(data, "biology", Clock()), "newcomer") == []


def test_abilities_come_in_the_order_of_the_shared_list(tmp_path: Path) -> None:
    data = tmp_path / "data"
    write_course(data, "biology", tiny_course("test-biology", "Test biology", "infer_from_text"))
    write_course(data, "history", tiny_course("test-history", "Test history", "pick_the_idea"))
    clock = Clock()
    biology, history = app_for(data, "biology", clock), app_for(data, "history", clock)
    answer_first_step(biology)  # infer_from_text first in time
    answer_first_step(history)

    listed = [ability.id for ability in load_abilities()]
    shown = [ability["id"] for ability in abilities(biology)]

    assert shown == ["pick_the_idea", "infer_from_text"]
    assert listed.index(shown[0]) < listed.index(shown[1])


def test_a_bad_nickname_is_refused(data: Path) -> None:
    client = app_for(data, "biology", Clock())
    assert client.post("/api/abilities", json={"nickname": "<script>"}).status_code == 422


def test_an_unreadable_list_of_abilities_is_a_plain_503(data: Path, no_list: None) -> None:
    reply = app_for(data, "biology", Clock()).post("/api/abilities", json={"nickname": "sam"})

    assert reply.status_code == 503
    assert reply.json() == {"detail": "The list of abilities can't be read right now."}


def test_the_list_of_abilities_is_read_once_at_start(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads = []
    read_text = Path.read_text

    def counting(path: Path, *args, **kwargs) -> str:
        if path.name == "abilities.json":
            reads.append(path)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting)
    shared_abilities.cache_clear()
    client = app_for(data, "biology", Clock())
    assert len(reads) == 1  # at start: the page, the course check and the writer share it
    abilities(client)
    abilities(client)

    assert len(reads) == 1


@pytest.fixture(params=["missing", "broken"])
def no_list(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """The shared list can't be read by anyone: its file is missing, or not JSON."""
    path = tmp_path / "abilities.json"
    if request.param == "broken":
        path.write_text("{ not json", encoding="utf-8")
    monkeypatch.setattr(load_abilities, "__defaults__", (path,))
    shared_abilities.cache_clear()
    yield
    shared_abilities.cache_clear()


def test_an_unreadable_list_never_stops_the_page(
    data: Path, no_list: None, capsys: pytest.CaptureFixture[str]
) -> None:
    client = app_for(data, "biology", Clock())  # its first step names an ability
    answer_first_step(client)

    assert client.get("/").status_code == 200
    picked = client.post("/api/lesson/next", json={"nickname": "sam"})
    assert picked.status_code == 200
    assert client.post("/api/abilities", json={"nickname": "sam"}).status_code == 503
    assert "abilities.json" in capsys.readouterr().out  # said once, for whoever runs it


def test_an_unreadable_list_leaves_the_head_start_as_it_was(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    for folder in ("history", "biology"):
        answer_first_step(app_for(data, folder, clock))

    def number() -> float:
        db = data.parent / "practice.db"
        app = create_app(data / "biology/course.json", db, clock, data_folder=data, head_start=True)
        reply = TestClient(app).post("/api/start", json={"nickname": "sam"})
        return reply.json()["mastery"][0]["mastery"]

    with_the_list = number()
    monkeypatch.setattr(load_abilities, "__defaults__", (tmp_path / "gone.json",))
    shared_abilities.cache_clear()
    try:
        assert number() == with_the_list
    finally:
        shared_abilities.cache_clear()


def test_an_unreadable_list_hides_no_other_fault(data: Path, no_list: None) -> None:
    faulty = tiny_course("test-faulty", "Test faulty", "read_a_graph")
    faulty.problems[0].title = " "
    write_course(data, "faulty", faulty)

    with pytest.raises(ValueError, match="title") as stopped:
        app_for(data, "faulty", Clock())
    assert "list of abilities" not in str(stopped.value)


def test_the_other_courses_are_loaded_once_at_start(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def counting(folder, *served, **options):
        calls.append(folder)
        return load_every_course(folder, *served, **options)

    monkeypatch.setattr("practice_engine.api.load_every_course", counting)
    client = app_for(data, "biology", Clock())
    assert calls == [data]  # at start, before any request
    write_course(data, "later", tiny_course("test-later", "Test later", "read_a_graph"))
    abilities(client)
    abilities(client)

    assert calls == [data]
    assert all("Test later" not in a["courses"] for a in abilities(client))


def test_unreadable_written_problems_never_stop_abilities(data: Path) -> None:
    folder = data / "generated" / "history"
    folder.mkdir(parents=True)
    (folder / "problems.json").write_bytes(b"\xff\xfe not text")
    clock = Clock()
    answer_first_step(app_for(data, "history", clock))

    assert [a["courses"] for a in abilities(app_for(data, "biology", clock))] == [["Test history"]]


def test_a_broken_course_never_stops_the_app(
    data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (data / "broken").mkdir()
    (data / "broken" / "course.json").write_text("{ not json", encoding="utf-8")
    clock = Clock()
    biology = app_for(data, "biology", clock)
    answer_first_step(biology)

    assert [a["id"] for a in abilities(app_for(data, "history", clock))] == ["read_a_graph"]
    assert "'broken'" in capsys.readouterr().out


def test_the_served_course_counts_even_from_outside_the_data_folder(
    tmp_path: Path, data: Path
) -> None:
    elsewhere = write_course(
        tmp_path / "elsewhere",
        "chemistry",
        BIOLOGY.model_copy(update={"id": "test-chemistry", "title": "Test chemistry"}),
    )
    clock = Clock()
    chemistry = TestClient(
        create_app(elsewhere, tmp_path / "practice.db", clock=clock, data_folder=data)
    )
    answer_first_step(chemistry)

    assert abilities(chemistry)[0]["courses"] == ["Test chemistry"]
    # The data folder's courses don't know it, so it is not counted from there.
    assert abilities(app_for(data, "history", clock)) == []


# ---------- problems written while the server runs ----------


def answer_written(data: Path, clock: Clock, problem_id: str) -> None:
    """Sam gets step 1 of a written history problem right, on another server."""
    with closing(open_storage(data.parent / "practice.db")) as db:
        history = HISTORY.model_copy(update={"problems": [written_problem(problem_id)]})
        given = StepAnswer(
            nickname="sam",
            problem_id=problem_id,
            step_position=1,
            correct=True,
            seconds=20,
            hints_used=0,
            answered_at=clock(),
        )
        save_answer(db, history, given, RIGHT_CHOICE)


def tries_counted(client: TestClient) -> int:
    return sum(ability["first_tries"] for ability in abilities(client))


def test_a_problem_written_after_the_start_counts_without_a_restart(data: Path) -> None:
    clock = Clock()
    biology = app_for(data, "biology", clock)
    assert tries_counted(biology) == 0

    # Another program writes a problem for history, and Sam answers it there.
    save_problems(generated_file(data, "history"), [written_problem("written_one")])
    answer_written(data, clock, "written_one")
    assert tries_counted(biology) == 1

    save_problems(generated_file(data, "history"), [written_problem("written_two", "Another")])
    answer_written(data, clock, "written_two")
    assert tries_counted(biology) == 2


def test_with_head_start_a_problem_written_after_the_start_counts_too(data: Path) -> None:
    clock = Clock()
    db = data.parent / "practice.db"
    biology = TestClient(
        create_app(data / "biology/course.json", db, clock, data_folder=data, head_start=True)
    )
    plain = app_for(data, "biology", clock)
    save_problems(generated_file(data, "history"), [written_problem("written_one")])
    for _ in range(5):
        answer_written(data, clock, "written_one")
    answer_first_step(biology)

    raised, usual = (
        client.post("/api/start", json={"nickname": "sam"}).json()["mastery"][0]["mastery"]
        for client in (biology, plain)
    )

    assert raised > usual


@pytest.mark.parametrize("broken", [b'[{"id": "written_', b"\xff\xfe not text", b'{"not": 1}'])
def test_a_broken_file_keeps_the_last_good_problems(
    data: Path, broken: bytes, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = Clock()
    file = generated_file(data, "history")
    save_problems(file, [written_problem("written_one")])
    biology = app_for(data, "biology", clock)
    answer_written(data, clock, "written_one")
    whole = file.read_bytes()

    file.write_bytes(broken)
    assert [tries_counted(biology) for _ in range(3)] == [1, 1, 1]
    printed = capsys.readouterr().out
    assert printed.count("'history'") == 1 and "read before" in printed  # said once

    file.write_bytes(whole)  # mended
    save_problems(file, [written_problem("written_two", "Another")])
    answer_written(data, clock, "written_two")
    assert tries_counted(biology) == 2


def test_a_file_broken_at_the_start_counts_once_it_is_mended(data: Path) -> None:
    clock = Clock()
    file = generated_file(data, "history")
    file.parent.mkdir(parents=True)
    file.write_text("[{ not json", encoding="utf-8")
    biology = app_for(data, "biology", clock)
    answer_written(data, clock, "written_one")
    assert tries_counted(biology) == 0

    save_problems(file, [written_problem("written_one")])

    assert tries_counted(biology) == 1


def test_a_written_problem_taken_out_stops_counting(data: Path) -> None:
    clock = Clock()
    file = generated_file(data, "history")
    save_problems(file, [written_problem("written_one"), written_problem("written_two", "Two")])
    biology = app_for(data, "biology", clock)
    answer_written(data, clock, "written_one")
    answer_written(data, clock, "written_two")
    assert tries_counted(biology) == 2

    file.write_text(f"[{written_problem('written_two', 'Two').model_dump_json()}]")
    assert tries_counted(biology) == 1
    file.unlink()
    assert tries_counted(biology) == 0


def test_a_file_that_has_not_changed_is_not_read_again(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = generated_file(data, "history")
    save_problems(file, [written_problem("written_one")])
    reads = []

    def counting(path):
        reads.append(path)
        return read_generated(path)

    monkeypatch.setattr("practice_engine.courses.read_generated", counting)
    biology = app_for(data, "biology", Clock())
    abilities(biology)
    abilities(biology)
    assert reads == [file]  # at the start only

    # The same size, and its time put back: a new file is still noticed.
    before = file.stat()
    save_problems(file, [written_problem("written_one", "Wrixxen")])
    os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert file.stat().st_size == before.st_size
    abilities(biology)
    assert reads == [file, file]


def test_adding_one_problem_checks_only_that_one(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    file = generated_file(data, "history")
    save_problems(file, [written_problem("written_one"), written_problem("written_two", "Two")])
    biology = app_for(data, "biology", clock)
    checked = []

    def counting(course, lesson, problem):
        checked.append(problem.id)
        return lesson_faults(course, lesson, problem)

    monkeypatch.setattr("practice_engine.live.lesson_faults", counting)  # a slow check
    same_title = written_problem("written_four", "Three")
    save_problems(file, [written_problem("written_three", "Three"), same_title])
    for problem_id in ("written_one", "written_three", "written_four"):
        answer_written(data, clock, problem_id)

    assert tries_counted(biology) == 2  # written_four's title is taken by written_three
    assert checked == ["written_three", "written_four"]

    save_problems(file, [written_problem("written_one", "Changed")])
    abilities(biology)
    assert checked[2:] == ["written_one"]


@pytest.mark.parametrize("reader", ["read_generated", "_checked_course"])
def test_a_file_that_fails_to_open_once_is_read_at_the_next_request(
    data: Path, reader: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = Clock()
    biology = app_for(data, "biology", clock)
    save_problems(generated_file(data, "history"), [written_problem("written_one")])
    write_course(data, "history", HISTORY.model_copy(update={"title": "New title"}))
    answer_written(data, clock, "written_one")

    def busy(*_):
        raise OSError(errno.EMFILE, "Too many open files")

    with monkeypatch.context() as patched:
        patched.setattr(f"practice_engine.courses.{reader}", busy)
        for _ in range(3):
            abilities(biology)
    assert capsys.readouterr().out.count("Too many open files") == 1  # said once

    assert abilities(biology)[0]["first_tries"] == 1
    assert abilities(biology)[0]["courses"] == ["New title"]


def test_one_odd_written_problem_never_stops_a_request_or_the_others(
    data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = Clock()
    biology = app_for(data, "biology", clock)
    file = generated_file(data, "history")
    odd = written_problem("odd", "Odd").model_dump()
    odd["numbers"] = {"k": {"start": 1, "stop": float("inf"), "step": 1}}
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps([odd, written_problem("written_one").model_dump()]))
    answer_written(data, clock, "written_one")

    assert tries_counted(biology) == 1
    assert "1 written problem skipped" in capsys.readouterr().out

    file.write_text("[" * 200_000 + "]" * 200_000)  # too deep for the JSON reader
    assert tries_counted(biology) == 1
    assert "read before" in capsys.readouterr().out


LETTER = Source(
    id="a_letter",
    title="A letter",
    author="Someone",
    date="1770",
    text="A short letter.",
    credit="Public domain",
    url="https://example.org/letter",
)
DRAWING = Picture(
    id="a_drawing",
    title="A drawing",
    author="Someone",
    date="1770",
    licence="Public domain",
    licence_url="https://example.org/licence",
    url="https://example.org/drawing",
    file="a_drawing.png",
    width=10,
    height=10,
    alt="A drawing.",
    shows="A drawing.",
)


def test_a_written_problem_on_a_source_added_after_the_start_counts(data: Path) -> None:
    clock = Clock()
    biology = app_for(data, "biology", clock)

    with_source = HISTORY.model_copy(update={"sources": [LETTER]})
    save_course(data / "history", with_source)
    on_it = written_problem("written_one").model_copy(update={"source": LETTER.id})
    save_problems(generated_file(data, "history"), [on_it])
    answer_written(data, clock, "written_one")

    assert tries_counted(biology) == 1


def test_a_written_problem_counts_once_its_picture_arrives(data: Path) -> None:
    clock = Clock()
    save_course(data / "history", HISTORY.model_copy(update={"pictures": [DRAWING]}))
    on_it = written_problem("written_one").model_copy(update={"picture": DRAWING.id})
    save_problems(generated_file(data, "history"), [on_it])
    biology = app_for(data, "biology", clock)
    answer_written(data, clock, "written_one")
    assert tries_counted(biology) == 0  # its picture's file is missing

    file = picture_path(data / "history", DRAWING)
    file.parent.mkdir()
    file.write_bytes(b"a picture")

    assert tries_counted(biology) == 1


@pytest.mark.parametrize("change", ["not JSON", "a fault", "another id", "gone"])
def test_a_course_file_broken_after_the_start_keeps_the_course_read_before(
    data: Path, change: str, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = Clock()
    biology = app_for(data, "biology", clock)
    answer_first_step(app_for(data, "history", clock))
    path = data / "history" / "course.json"
    if change == "not JSON":
        path.write_text('{"id": "test-hi', encoding="utf-8")
    elif change == "a fault":
        write_course(data, "history", HISTORY.model_copy(update={"title": " "}))
    elif change == "another id":
        write_course(data, "history", HISTORY.model_copy(update={"id": "test-other"}))
    else:
        path.unlink()
    # Problems written meanwhile still count.
    save_problems(generated_file(data, "history"), [written_problem("written_one")])
    answer_written(data, clock, "written_one")
    capsys.readouterr()

    assert [tries_counted(biology) for _ in range(3)] == [2, 2, 2]
    assert capsys.readouterr().out.count("'history'") == 1  # said once

    write_course(data, "history", HISTORY.model_copy(update={"title": "Mended"}))
    assert abilities(biology)[0]["courses"] == ["Mended"]


def test_two_requests_at_the_same_time_never_lose_a_new_problem(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first request is held in the middle of checking an older file while a second
    one comes in for a newer file: the first must not put its older problems last."""
    file = generated_file(data, "history")
    [_, history], _ = load_every_course(data)
    checking, go_on = threading.Event(), threading.Event()

    def held_the_first_time(course: Course, items: list, *rest):
        if not checking.is_set():
            checking.set()
            assert go_on.wait(timeout=10)
        return check_generated(course, items, *rest)

    monkeypatch.setattr("practice_engine.courses.check_generated", held_the_first_time)
    save_problems(file, [written_problem("written_one", "One")])
    first = threading.Thread(target=history.refresh)
    first.start()
    assert checking.wait(timeout=10)
    save_problems(file, [written_problem("written_two", "Two")])
    second = threading.Thread(target=history.refresh)
    second.start()
    second.join(timeout=0.3)  # without the lock, it finishes here
    go_on.set()
    first.join(timeout=10)
    second.join(timeout=10)

    ids = [problem.id for problem in history.course.problems]
    assert ids == ["first", "written_one", "written_two"]


# ---------- the page: "Abilities that go with you" on the course home ----------


def page_file(name: str) -> str:
    return (PAGE / name).read_text(encoding="utf-8")


def function_body(source: str, name: str) -> str:
    """The text of one function in page.js, from its name to the next top-level one."""
    start = source.index(f"function {name}(")
    following = re.search(r"\n(async )?function ", source[start + 1 :])
    return source[start : start + 1 + following.start()] if following else source[start:]


def test_the_home_has_a_hidden_place_for_abilities() -> None:
    html = page_file("index.html")
    tag = re.search(r'<section id="home-abilities"[^>]*>', html)

    assert tag is not None and "hidden" in tag.group(0)
    # Between Continue and the lesson units.
    assert html.index('id="continue-card"') < tag.start() < html.index('id="home-units"')


def test_the_page_asks_for_abilities_without_holding_up_the_home() -> None:
    script = page_file("page.js")
    loader = function_body(script, "loadAbilities")
    home = function_body(script, "showHome")

    assert '"/api/abilities"' in loader
    assert "try {" in loader and "catch" in loader
    assert "showError" not in loader  # a failed request is quiet; the home still works
    assert "loadAbilities(" in home and "await" not in home


def test_the_abilities_section_says_what_it_is_in_plain_words() -> None:
    script = page_file("page.js")
    section = function_body(script, "renderAbilities")

    assert "Abilities that go with you" in section
    assert "Practiced in" in section
    assert "innerHTML" not in section  # names and titles are shown as text only


def test_the_empty_abilities_line_stays_true_after_practice() -> None:
    section = function_body(page_file("page.js"), "renderAbilities")

    # A course whose steps name no ability yet must not say "once you practice".
    assert "once you practice" not in section
    assert "as you practice them" in section


def test_two_course_titles_that_shorten_the_same_are_named_once() -> None:
    section = function_body(page_file("page.js"), "renderAbilities")

    assert "new Set(" in section


def test_ability_rows_and_skill_rows_share_one_level_word_rule() -> None:
    script = page_file("page.js")

    assert '? "Almost there"' not in function_body(script, "renderAbilities")
    assert script.count('? "Almost there"') == 1
