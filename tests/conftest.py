"""A guard every test runs under: no test loads the courses of the real data folder.

`create_app` finds the student's other courses in the real data/ folder unless it is
given another, and with them the problems written on this computer, which are not in
the repo. A test that forgot `data_folder` would then depend on whose computer it runs
on, so it fails here instead. Tests of the shipped courses load their files by name.
"""

from pathlib import Path

import pytest

from practice_engine import courses


@pytest.fixture(autouse=True)
def no_real_data_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    real = courses._checked_course

    def guarded(path: Path, *options):
        if courses.DATA in Path(path).resolve().parents:
            pytest.fail("This test loads the real data/ folder: give create_app a data_folder.")
        return real(path, *options)

    monkeypatch.setattr(courses, "_checked_course", guarded)
