"""Checks for finding real pictures for any lesson (find_pictures.py). Commons is a
stand-in and the AI is scripted, so nothing here touches the network or spends money.
The pictures are a few made-up bytes, not real files."""

import json
from pathlib import Path

from ai_fakes import assert_strict
from test_pictures import PICTURE, SOURCE, leaf_course

from practice_engine import prompts
from practice_engine.ai import BudgetExceeded, FakeAI
from practice_engine.commons import CommonsFile, CommonsUnavailable
from practice_engine.find_pictures import MAX_LOOKS, find_pictures, main
from practice_engine.models import load_course, save_course, validate_course

PNG = b"\x89PNG\r\n\x1a\n" + b"1" * 60
JPEG = b"\xff\xd8\xff\xe0" + b"2" * 60


def commons_file(title: str = "Leaf cross section", **changes) -> CommonsFile:
    name = title.replace(" ", "_")
    fields = {
        "title": title,
        "page_url": f"https://commons.wikimedia.org/wiki/File:{name}.png",
        "url": f"https://upload.wikimedia.org/wikipedia/commons/a/ab/{name}.png",
        "mime": "image/png",
        "width": 1200,
        "height": 800,
        "thumb_url": f"https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/{name}.png/960px-{name}.png",
        "author": "Jane Roe",
        "date": "2011-04-02",
        "description": "A leaf cut across, with its layers labelled.",
        "licence": "CC BY-SA 4.0",
        "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/",
    }
    return CommonsFile(**(fields | changes))


class FakeCommons:
    """Files by search phrase (or `results` for any phrase), and small copies by file
    page. A search phrase in `busy` raises the "slow down" error."""

    def __init__(self, *files: CommonsFile, busy: tuple[str, ...] = ()) -> None:
        self.results = list(files)
        self.busy = busy
        self.searches: list[str] = []
        self.downloads: list[str] = []

    def search(self, query: str, limit: int = 10) -> list[CommonsFile]:
        self.searches.append(query)
        if query in self.busy:
            raise CommonsUnavailable(
                "Wikimedia Commons asked us to slow down; try again in a few minutes."
            )
        return self.results[:limit]

    def download(self, file: CommonsFile) -> tuple[bytes, str, int, int]:
        self.downloads.append(file.page_url)
        if "big" in file.title:
            raise CommonsUnavailable(f"'{file.title}' is too big to save small.")
        return (JPEG, "jpg", 960, 640) if file.mime == "image/jpeg" else (PNG, "png", 960, 640)


def plan(
    helps: bool = True, searches=("leaf cross section",), why="Reading the parts is the skill."
) -> dict:
    return {
        "helps": helps,
        "why": why,
        "kind": "diagram" if helps else "none",
        "needs": "A leaf cut across with its layers labelled." if helps else "",
        "searches": list(searches),
    }


def look(
    fits: bool = True, alt="A leaf cut across, with labelled layers.", skills=("leaf_parts",)
) -> dict:
    return {
        "fits": fits,
        "why": "It shows the layers clearly." if fits else "It shows a whole tree.",
        "shows": "A leaf in cross-section. Labels: upper skin, palisade, stoma.",
        "alt": alt,
        "skills": list(skills),
    }


def empty_course(**changes):
    return leaf_course(**({"pictures": [], "problems": []} | changes))


def lesson(course):
    return course.units[0].lessons[0]


# The prompts.


def test_the_picture_schemas_are_strict() -> None:
    assert_strict(prompts.picture_plan_schema())
    assert_strict(prompts.picture_look_schema(["leaf_parts"]))
    kinds = prompts.picture_plan_schema()["properties"]["kind"]["enum"]
    assert {"map", "diagram", "chart", "painting", "cartoon", "photo", "none"} == set(kinds)


# Finding pictures for one lesson.


def test_a_lesson_where_a_picture_does_not_help_gets_none_and_the_reason_is_saved() -> None:
    course = empty_course()
    commons = FakeCommons(commons_file())
    ai = FakeAI({"picture_plan": [plan(helps=False, why="Words alone teach this.")]})

    found, notes, decided = find_pictures(ai, course, lesson(course), commons)

    assert found == [] and commons.searches == []
    assert decided.wanted is False and decided.why == "Words alone teach this."
    assert [role for role, _ in ai.calls] == ["picture_plan"]
    assert "Leaves make food." in ai.calls[0][1]  # it sees what the lesson teaches


def test_a_fitting_picture_is_saved_with_credit_licence_alt_and_skills() -> None:
    course = empty_course()
    ai = FakeAI({"picture_plan": [plan()], "picture_look": [look()]})

    found, notes, decided = find_pictures(ai, course, lesson(course), FakeCommons(commons_file()))

    assert len(found) == 1, notes
    picture, data = found[0]
    assert data == PNG and decided.wanted is True
    # The credit and licence come from Commons' page, never from the AI.
    assert (picture.title, picture.author, picture.date) == (
        "Leaf cross section",
        "Jane Roe",
        "2011-04-02",
    )
    assert picture.licence == "CC BY-SA 4.0" and picture.credit == "Wikimedia Commons"
    assert picture.url == "https://commons.wikimedia.org/wiki/File:Leaf_cross_section.png"
    assert picture.licence_url == "https://creativecommons.org/licenses/by-sa/4.0/"
    assert (picture.id, picture.file) == ("leaf_cross_section", "leaf_cross_section.png")
    assert (picture.width, picture.height) == (960, 640)
    # What the AI saw: alt text, what it shows, and the lesson skills it suits.
    assert picture.alt == "A leaf cut across, with labelled layers."
    assert "stoma" in picture.shows
    assert picture.skills == ["leaf_parts"] and picture.lessons == ["1_1_leaves"]
    course.pictures = [picture]
    assert validate_course(course, growing=True) == []


def test_the_ai_is_shown_the_picture_itself() -> None:
    course = empty_course()
    ai = FakeAI({"picture_plan": [plan()], "picture_look": [look()]})

    find_pictures(ai, course, lesson(course), FakeCommons(commons_file()))

    roles = [role for role, _ in ai.calls]
    assert ai.images[roles.index("picture_look")] == [(PNG, "image/png")]
    assert ai.images[roles.index("picture_plan")] == []
    asked = ai.calls[roles.index("picture_look")][1]
    # It is told what the lesson needs, and that the file's own words may be wrong.
    assert "A leaf cut across with its layers labelled." in asked
    assert "Leaf cross section" in asked and "may be wrong" in asked


def test_a_refused_licence_is_passed_over_without_spending() -> None:
    course = empty_course()
    refused = commons_file("Leaf NC", refused="its licence (cc-by-nc-4.0) is not one we may use.")
    commons = FakeCommons(refused)
    ai = FakeAI({"picture_plan": [plan()]})

    found, notes, _ = find_pictures(ai, course, lesson(course), commons)

    assert found == [] and commons.downloads == []
    assert "picture_look" not in [role for role, _ in ai.calls]
    assert any("Leaf NC" in note and "cc-by-nc-4.0" in note for note in notes)


def test_a_picture_the_ai_says_does_not_fit_is_passed_over() -> None:
    course = empty_course()
    commons = FakeCommons(commons_file("A tree"), commons_file("A leaf"))
    ai = FakeAI({"picture_plan": [plan()], "picture_look": [look(fits=False), look()]})

    found, notes, _ = find_pictures(ai, course, lesson(course), commons)

    assert [p.title for p, _ in found] == ["A leaf"]
    assert any("A tree" in note and "does not show" in note for note in notes)
    # The AI's own reason is in the note, so a run can be judged (real run, 2026-12-16).
    assert any("A tree" in note and "It shows a whole tree." in note for note in notes)


def test_skills_outside_the_lesson_are_dropped_and_none_left_means_passed_over() -> None:
    course = empty_course()
    commons = FakeCommons(commons_file("A tree"), commons_file("A leaf"))
    replies = [look(skills=["roots"]), look(skills=["roots", "leaf_parts"])]
    ai = FakeAI({"picture_plan": [plan()], "picture_look": replies})

    found, notes, _ = find_pictures(ai, course, lesson(course), commons)

    assert [(p.title, p.skills) for p, _ in found] == [("A leaf", ["leaf_parts"])]
    assert any("A tree" in note and "skills" in note for note in notes)


def test_a_picture_without_alt_text_is_passed_over() -> None:
    course = empty_course()
    commons = FakeCommons(commons_file("A tree"), commons_file("A leaf"), commons_file("A twig"))
    replies = [look(alt="  "), look(alt="x" * 400), look()]
    ai = FakeAI({"picture_plan": [plan()], "picture_look": replies})

    found, notes, _ = find_pictures(ai, course, lesson(course), commons)

    assert [p.title for p, _ in found] == ["A twig"]
    assert any("A tree" in note and "alt" in note for note in notes)
    assert any("A leaf" in note and "alt" in note for note in notes)


def test_it_looks_at_no_more_than_MAX_LOOKS_pictures_per_lesson() -> None:
    course = empty_course()
    files = [commons_file(f"Leaf {n}") for n in range(MAX_LOOKS + 4)]
    ai = FakeAI(
        {
            "picture_plan": [plan(searches=["a", "b", "c"])],
            "picture_look": lambda _: look(fits=False),
        }
    )

    found, _, _ = find_pictures(ai, course, lesson(course), FakeCommons(*files))

    assert found == []
    assert [role for role, _ in ai.calls].count("picture_look") == MAX_LOOKS


def test_a_picture_too_big_to_save_is_a_note_and_the_next_is_tried() -> None:
    course = empty_course()
    commons = FakeCommons(commons_file("Leaf big"), commons_file("Leaf small"))
    ai = FakeAI({"picture_plan": [plan()], "picture_look": [look()]})

    found, notes, _ = find_pictures(ai, course, lesson(course), commons)

    assert [p.title for p, _ in found] == ["Leaf small"]
    assert any("too big" in note for note in notes)


def test_the_same_commons_file_is_not_used_twice_and_ids_never_clash_with_sources() -> None:
    have = PICTURE | {"id": "leaf_cross_section", "file": "leaf_cross_section.png",
                      "url": commons_file().page_url}  # fmt: skip
    source = SOURCE | {"id": "leaf_cross_section_2"}
    course = empty_course(pictures=[have], sources=[source])
    again = commons_file()
    other = commons_file(page_url="https://commons.wikimedia.org/wiki/File:Other.png")
    ai = FakeAI({"picture_plan": [plan()], "picture_look": [look()]})

    found, _, _ = find_pictures(ai, course, lesson(course), FakeCommons(again, other))

    assert len(found) == 1 and found[0][0].url.endswith("Other.png")
    assert found[0][0].id == "leaf_cross_section_3"
    assert found[0][0].file == "leaf_cross_section_3.png"


def test_the_ai_hears_which_pictures_the_course_has_and_which_skills_need_one() -> None:
    course = empty_course(pictures=[PICTURE | {"title": "Old leaf drawing", "skills": []}])
    ai = FakeAI({"picture_plan": [plan()], "picture_look": [look()]})

    find_pictures(ai, course, lesson(course), FakeCommons(commons_file()))

    assert "Old leaf drawing" in ai.calls[0][1]
    look_ask = next(user for role, user in ai.calls if role == "picture_look")
    assert "No picture yet for: the parts of a leaf" in look_ask


def test_pictures_found_before_the_money_ran_out_are_kept() -> None:
    course = empty_course()
    commons = FakeCommons(commons_file("Leaf one"), commons_file("Leaf two"))
    replies = [look()]

    def look_or_stop(user: str) -> dict:
        if replies:
            return replies.pop()
        raise BudgetExceeded("The budget of $0.01 is used up.")

    ai = FakeAI({"picture_plan": [plan(searches=["a", "b"])], "picture_look": look_or_stop})

    found, notes, _ = find_pictures(ai, course, lesson(course), commons, want=2)

    assert [p.title for p, _ in found] == ["Leaf one"]
    assert any(note.startswith("Stopped:") and "budget" in note for note in notes)


def test_a_busy_commons_is_a_note_not_a_crash() -> None:
    course = empty_course()
    commons = FakeCommons(commons_file(), busy=("first phrase",))
    ai = FakeAI(
        {"picture_plan": [plan(searches=["first phrase", "second"])], "picture_look": [look()]}
    )

    found, notes, _ = find_pictures(ai, course, lesson(course), commons)

    assert len(found) == 1 and commons.searches == ["first phrase", "second"]
    assert any("slow down" in note for note in notes)


# Saving a course.


def test_a_course_without_pictures_saves_as_it_did_before(tmp_path) -> None:
    course = empty_course(sources=[SOURCE])

    save_course(tmp_path, course)

    data = json.loads((tmp_path / "course.json").read_text(encoding="utf-8"))
    assert "pictures" not in data
    assert all("picture_plan" not in lesson for unit in data["units"] for lesson in unit["lessons"])
    assert (
        json.loads((tmp_path / "sources.json").read_text(encoding="utf-8"))[0]["id"]
        == "town_letter"
    )
    assert not (tmp_path / "pictures.json").exists()
    assert load_course(tmp_path / "course.json") == course
    assert not list(tmp_path.glob("*.tmp"))


# The command.


def course_folder(tmp_path: Path, **changes) -> Path:
    folder = tmp_path / "test-biology"
    folder.mkdir()
    course = empty_course(**changes)
    (folder / "course.json").write_text(course.model_dump_json(), encoding="utf-8")
    return folder


def test_the_command_saves_the_image_file_and_the_records(tmp_path, capsys) -> None:
    folder = course_folder(tmp_path)
    ai = FakeAI({"picture_plan": [plan()], "picture_look": [look()]})

    code = main(["test-biology"], ai, FakeCommons(commons_file()), tmp_path)

    out = capsys.readouterr().out
    assert code == 0, out
    course = load_course(folder / "course.json")
    assert [p.id for p in course.pictures] == ["leaf_cross_section"]
    assert (folder / "pictures" / "leaf_cross_section.png").read_bytes() == PNG
    assert validate_course(course, growing=True) == []
    saved = json.loads((folder / "pictures.json").read_text(encoding="utf-8"))
    assert saved == [p.model_dump(mode="json") for p in course.pictures]
    assert lesson(course).picture_plan.wanted is True
    assert "1_1_leaves: 1 picture" in out and "Leaf cross section, Jane Roe (CC BY-SA 4.0)" in out
    assert not list(folder.rglob("*.tmp"))

    # Run again: the lesson has its picture now, so nothing is asked.
    quiet = FakeAI({})
    assert main(["test-biology"], quiet, FakeCommons(), tmp_path) == 0
    assert quiet.calls == []


def test_a_lesson_that_said_no_is_not_asked_again_unless_named(tmp_path, capsys) -> None:
    folder = course_folder(tmp_path)
    ai = FakeAI({"picture_plan": [plan(helps=False, why="Words alone teach this.")]})

    assert main(["test-biology"], ai, FakeCommons(), tmp_path) == 0
    assert "1_1_leaves: no picture (Words alone teach this.)" in capsys.readouterr().out
    plan_saved = lesson(load_course(folder / "course.json")).picture_plan
    assert (plan_saved.wanted, plan_saved.why) == (False, "Words alone teach this.")

    quiet = FakeAI({})
    assert main(["test-biology"], quiet, FakeCommons(), tmp_path) == 0
    assert quiet.calls == []

    asked = FakeAI({"picture_plan": [plan()], "picture_look": [look()]})
    assert (
        main(
            ["test-biology", "--lesson", "1_1_leaves"], asked, FakeCommons(commons_file()), tmp_path
        )
        == 0
    )
    assert len(load_course(folder / "course.json").pictures) == 1


def test_the_command_takes_an_absolute_course_folder(tmp_path, capsys) -> None:
    folder = course_folder(tmp_path)
    ai = FakeAI({"picture_plan": [plan()], "picture_look": [look()]})

    assert main([str(folder.resolve())], ai, FakeCommons(commons_file())) == 0
    assert (folder / "pictures" / "leaf_cross_section.png").exists()


def test_the_command_works_for_a_course_built_around_sources_too(tmp_path, capsys) -> None:
    folder = course_folder(tmp_path, source_based=True, sources=[SOURCE])
    ai = FakeAI({"picture_plan": [plan()], "picture_look": [look()]})

    assert main(["test-biology"], ai, FakeCommons(commons_file()), tmp_path) == 0
    course = load_course(folder / "course.json")
    assert len(course.pictures) == 1 and len(course.sources) == 1


def test_the_command_stops_when_the_money_runs_out_and_says_so(tmp_path, capsys) -> None:
    course_folder(tmp_path)

    def stop(user: str) -> dict:
        raise BudgetExceeded("The budget of $0.01 is used up.")

    ai = FakeAI({"picture_plan": stop})
    ai.unanswered = 2
    code = main(["test-biology"], ai, FakeCommons(), tmp_path)

    shown = capsys.readouterr().out
    assert code == 0 and "budget" in shown
    assert "Spent $0.00, plus 2 requests with no reply (cost unknown)." in shown


def test_the_command_says_when_there_is_no_course_or_lesson(tmp_path, capsys) -> None:
    assert main(["no-such-course"], FakeAI({}), FakeCommons(), tmp_path) == 2
    course_folder(tmp_path)
    assert main(["test-biology", "--lesson", "9_9_x"], FakeAI({}), FakeCommons(), tmp_path) == 2


# Found in review (2026-12-16).


def test_a_picture_the_ai_refuses_to_look_at_is_passed_over_not_a_stop() -> None:
    from practice_engine.ai import AIRefused

    course = empty_course()
    commons = FakeCommons(commons_file("A moving leaf"), commons_file("A leaf"))
    looks = iter([AIRefused("OpenAI refused the request (400): Invalid image"), look()])

    def answer(_: str) -> dict:
        reply = next(looks)
        if isinstance(reply, Exception):
            raise reply
        return reply

    ai = FakeAI({"picture_plan": [plan()], "picture_look": answer})

    found, notes, _ = find_pictures(ai, course, lesson(course), commons)

    assert [p.title for p, _ in found] == ["A leaf"]
    assert any("A moving leaf" in note and "could not look" in note for note in notes)
    assert not any(note.startswith("Stopped:") for note in notes)


def test_a_fitting_picture_with_long_alt_text_is_kept_with_it_cut_at_a_sentence() -> None:
    from practice_engine.find_pictures import MAX_ALT

    course = empty_course()
    first = "A leaf cut across, with its five layers labelled from top to bottom."
    alt = first + " " + "It also shows tiny pores on the underside, each one labelled. " * 6
    assert len(alt) > MAX_ALT
    ai = FakeAI({"picture_plan": [plan()], "picture_look": [look(alt=alt)]})

    found, _, _ = find_pictures(ai, course, lesson(course), FakeCommons(commons_file()))

    saved = found[0][0].alt
    assert saved.startswith(first) and saved.endswith(".") and len(saved) <= MAX_ALT


def test_a_picture_whose_words_a_student_cannot_read_does_not_fit() -> None:
    # Real run (2026-12-21): a diagram labelled in Kurdish was kept for a lesson in English.
    assert "the language the lesson is written in" in prompts.PICTURE_LOOK_SYSTEM
