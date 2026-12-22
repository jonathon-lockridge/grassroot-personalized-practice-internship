"""Tests for the command that writes problems for one lesson (step T7h4). The AI is
scripted; nothing reaches the real service."""

import json

from test_sources import RIGHT, SOURCE, history_course, letter_reply

from practice_engine import generate
from practice_engine.ai import BudgetExceeded, FakeAI
from practice_engine.generate import main
from practice_engine.prompts import RUBRIC


def idea(title: str) -> dict:
    return {
        "title": title,
        "setting": "a town meeting",
        "asks": "the writers' purpose",
        "skills": ["protest"],
        "difficulty": 1,
        "twist": "a source's purpose",
        "source": "town_letter",
    }


def course_folder(tmp_path):
    folder = tmp_path / "test-history"
    folder.mkdir()
    course = history_course(problems=[])
    (folder / "course.json").write_text(course.model_dump_json(), encoding="utf-8")
    return folder


def scripted(**overrides) -> FakeAI:
    """One idea, written as the boycott-letter problem; a solver that answers right
    only when it sees the source; a reviewer that passes it."""

    def solve(user: str) -> dict:
        if SOURCE["text"].split("\n")[0] not in user:
            return {"steps": [{"work": "", "answer": "Pay the tax"}, {"work": "", "answer": []}]}
        return {"steps": RIGHT}

    script = {
        "ideas": lambda user: {"ideas": [idea("Who wrote it and why")]},
        "choose": lambda user: {"titles": ["Who wrote it and why"]},
        "write": lambda user: letter_reply(),
        "solve": solve,
        "review": lambda user: {
            "scores": dict.fromkeys(RUBRIC, 5),
            "notes": dict.fromkeys(RUBRIC, ""),
        },
    }
    return FakeAI(script | overrides)


def test_a_problem_that_passes_is_kept_where_the_page_finds_it(tmp_path, capsys) -> None:
    course_folder(tmp_path)
    code = main(["test-history", "--lesson", "1_1_protest", "--count", "1"], scripted(), tmp_path)
    assert code == 0
    saved = json.loads((tmp_path / "generated" / "test-history" / "problems.json").read_text())
    assert [p["source"] for p in saved] == ["town_letter"]
    assert saved[0]["generated"] is True
    shown = capsys.readouterr().out
    assert "Passed: Who wrote it and why" in shown and "1 of 1 problems passed" in shown
    report = (tmp_path / "generated" / "test-history" / "report.jsonl").read_text().splitlines()
    assert json.loads(report[1])["status"] == "passed"


def test_running_out_of_budget_keeps_what_passed_and_says_so(tmp_path, capsys) -> None:
    course_folder(tmp_path)

    def broke(user: str) -> dict:
        raise BudgetExceeded("The spending budget of $1.00 is used up.")

    code = main(["test-history", "--lesson", "1_1_protest"], scripted(ideas=broke), tmp_path)
    assert code == 0
    shown = capsys.readouterr().out
    assert "Stopped: The spending budget" in shown and "0 of 0" in shown


def test_an_unknown_lesson_lists_the_lessons(tmp_path, capsys) -> None:
    course_folder(tmp_path)
    assert main(["test-history", "--lesson", "nope"], scripted(), tmp_path) == 2
    assert "1_1_protest" in capsys.readouterr().out


def test_an_unknown_course_is_said_plainly(tmp_path, capsys) -> None:
    assert main(["no-such-course", "--lesson", "x"], scripted(), tmp_path) == 2
    assert "could not be read" in capsys.readouterr().out


def test_a_dropped_problem_says_its_last_fault(tmp_path, capsys) -> None:
    course_folder(tmp_path)
    bad = {"scores": dict.fromkeys(RUBRIC, 5) | {"clear": 2}, "notes": {"clear": "Vague."}}
    main(["test-history", "--lesson", "1_1_protest"], scripted(review=lambda u: bad), tmp_path)
    shown = capsys.readouterr().out
    assert "Dropped: Who wrote it and why, after 3 tries" in shown and "Vague." in shown
    report = (tmp_path / "generated" / "test-history" / "report.jsonl").read_text()
    assert json.loads(report.splitlines()[1])["last_draft"]["source"] == "town_letter"


def test_an_unreadable_abilities_list_stops_with_a_plain_message(
    tmp_path, capsys, monkeypatch
) -> None:
    course_folder(tmp_path)

    def broken() -> frozenset[str]:
        raise ValueError("abilities.json is not valid JSON: Expecting value at line 1.")

    monkeypatch.setattr(generate, "ability_ids", broken)
    ai = scripted()

    code = main(["test-history", "--lesson", "1_1_protest"], ai, tmp_path)

    assert code == 2
    shown = capsys.readouterr().out
    assert "The list of abilities could not be read" in shown and "not valid JSON" in shown
    assert ai.calls == []
