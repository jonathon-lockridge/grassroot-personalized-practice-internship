"""Tests for pictures on the practice page (T7h6): a problem built on a picture sends
the picture's credit and where to load it, and the server hands out the saved copy
from the course's pictures folder, and nothing else. The picture is a stand-in."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_api import no_others
from test_pictures import PICTURE, PNG, leaf_course, leaf_problem

from practice_engine.api import PAGE, create_app


def saved_course(folder: Path, course=None, *, with_file: bool = True) -> TestClient:
    """The course saved as folder/course.json, its picture in folder/pictures."""
    path = folder / "course.json"
    path.write_text((course or leaf_course()).model_dump_json(), encoding="utf-8")
    if with_file:
        (folder / "pictures").mkdir(exist_ok=True)
        (folder / "pictures" / PICTURE["file"]).write_bytes(PNG)
    return TestClient(create_app(path, folder / "practice.db", data_folder=no_others(folder)))


def test_the_page_gets_the_picture_with_its_credit(tmp_path: Path) -> None:
    sent = saved_course(tmp_path).get("/api/problems/read_the_leaf").json()["picture"]

    assert sent == {
        "title": PICTURE["title"],
        "author": PICTURE["author"],
        "date": PICTURE["date"],
        "licence": PICTURE["licence"],
        "licence_url": PICTURE["licence_url"],
        "url": PICTURE["url"],
        "credit": "Wikimedia Commons",
        "alt": PICTURE["alt"],
        "description": PICTURE["shows"],
        "width": PICTURE["width"],
        "height": PICTURE["height"],
        "src": "/api/pictures/leaf_diagram.png",
    }
    # The full description is read out by screen readers only (real run, 2026-12-16:
    # short alt text cannot say what each number on a diagram points to). The file
    # name is only in src.
    assert "file" not in sent


def test_a_problem_without_a_picture_sends_none(tmp_path: Path) -> None:
    course = leaf_course(problems=[leaf_problem(picture=None)])
    client = saved_course(tmp_path, course)
    assert client.get("/api/problems/read_the_leaf").json()["picture"] is None


def test_the_saved_picture_is_served_as_it_is(tmp_path: Path) -> None:
    response = saved_course(tmp_path).get("/api/pictures/leaf_diagram.png")

    assert response.status_code == 200
    assert response.content == PNG
    assert response.headers["content-type"] == "image/png"
    # It never changes, so the browser may keep it for a day.
    assert response.headers["cache-control"] == "public, max-age=86400"


@pytest.mark.parametrize(
    "name",
    [
        "..%2fcourse.json",
        "%2e%2e%2fcourse.json",
        "course.json",
        "practice.db",
        "x.svg",
        "LEAF_DIAGRAM.PNG",
        "other.png",  # a safe name, but not a picture of this course
    ],
)
def test_only_the_courses_own_pictures_are_served(tmp_path: Path, name: str) -> None:
    client = saved_course(tmp_path)
    (tmp_path / "pictures" / "other.png").write_bytes(PNG)
    assert client.get(f"/api/pictures/{name}").status_code == 404
    assert client.get("/api/pictures/../course.json").status_code == 404


def test_a_missing_picture_file_is_not_found(tmp_path: Path) -> None:
    client = saved_course(tmp_path, with_file=False)
    assert client.get("/api/pictures/leaf_diagram.png").status_code == 404


def test_the_page_has_a_place_for_the_picture_and_its_credit() -> None:
    html = (PAGE / "index.html").read_text(encoding="utf-8")
    script = (PAGE / "page.js").read_text(encoding="utf-8")
    style = (PAGE / "page.css").read_text(encoding="utf-8")

    for part in ("problem-picture", "picture-img", "picture-open", "picture-credit"):
        assert f'id="{part}"' in html
        assert f'"{part}"' in script
    assert "renderPicture(state.problem.picture)" in script
    # The credit is built from text, never from HTML.
    shown = script.split("function renderPicture(")[1].split("\nfunction ")[0]
    assert "innerHTML" not in shown and "picture.alt" in shown
    # The full description is for screen readers: hidden on screen, tied to the image.
    assert 'id="picture-description" class="visually-hidden"' in html
    assert 'aria-describedby="picture-description"' in html
    assert "picture.description" in shown
    # Fits a phone: never wider than the card, never taller than most of the screen.
    rule = style.split(".picture img {")[1].split("}")[0]
    assert "max-width: 100%" in rule and "height: auto" in rule and "max-height" in rule


def test_a_course_problem_whose_picture_file_is_missing_is_not_served(
    tmp_path: Path, capsys
) -> None:
    # Found in review (2026-12-16): a problem that needs a picture nobody can see
    # cannot be answered, so it is left out, and the server says why.
    client = saved_course(tmp_path, with_file=False)

    assert client.get("/api/problems/read_the_leaf").status_code == 404
    assert "read_the_leaf" in capsys.readouterr().out
