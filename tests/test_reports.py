"""Checks for the command that lists and clears reported problems (T7i)."""

from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from plain_course import COURSE

from practice_engine.models import load_course
from practice_engine.reports import REASON_WORDS, main
from practice_engine.storage import REPORT_REASONS, open_storage, reported_problems, save_report

AT = datetime(2026, 12, 15, 9, 30, tzinfo=UTC)


def reported_file(tmp_path: Path) -> Path:
    path = tmp_path / "practice.db"
    with closing(open_storage(path)) as db:
        save_report(db, load_course(COURSE), "kiwi", "push_cart", "wrong_answer", "Step 2?", AT)
    return path


def test_the_standing_reports_are_listed_with_the_note(tmp_path: Path, capsys) -> None:
    assert main([], reported_file(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "push_cart" in out and "kiwi" in out and "“Step 2?”" in out
    assert "the answer marked right is wrong" in out


def test_clearing_puts_the_problem_back(tmp_path: Path, capsys) -> None:
    path = reported_file(tmp_path)

    assert main(["--clear", "push_cart"], path) == 0
    assert "can be picked again" in capsys.readouterr().out
    with closing(open_storage(path)) as db:
        assert reported_problems(db, load_course(COURSE)) == set()

    assert main([], path) == 0
    assert "No standing reports." in capsys.readouterr().out
    assert main(["--all"], path) == 0
    assert "(cleared)" in capsys.readouterr().out


def test_clearing_a_problem_with_no_report_changes_nothing(tmp_path: Path, capsys) -> None:
    assert main(["--clear", "no_such_problem"], reported_file(tmp_path)) == 2
    assert "nothing changed" in capsys.readouterr().out


def test_every_reason_has_words() -> None:
    assert set(REASON_WORDS) == set(REPORT_REASONS)
