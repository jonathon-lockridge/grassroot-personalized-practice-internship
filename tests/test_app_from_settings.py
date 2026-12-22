"""The app uvicorn serves (`practice_engine.api:app`): built only when it is asked for,
so a test or a command that imports the module never loads the real data/ folder or the
computer's .env file."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from practice_engine import api
from practice_engine.models import generated_file


def test_importing_the_web_layer_builds_no_app() -> None:
    settings = {**os.environ, "PRACTICE_COURSE": "/no-such-folder/course.json"}
    done = subprocess.run(
        [sys.executable, "-c", "import practice_engine.api"],
        env=settings,
        capture_output=True,
        text=True,
    )

    assert done.returncode == 0, done.stderr


def test_the_app_is_built_once_when_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    built = []

    def pretend(*args, **options):
        built.append((args, options))
        return object()

    for name in ("OPENAI_API_KEY", "PRACTICE_COURSE", "PRACTICE_DB", "HEAD_START"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(api, "read_env_file", lambda path: {})
    monkeypatch.setattr(api, "create_app", pretend)
    try:
        assert api.app is api.app  # what uvicorn asks for
    finally:
        vars(api).pop("app", None)

    assert len(built) == 1
    [(args, options)] = built
    data = Path(api.DEFAULT_COURSE).parents[1]
    assert args[0] == api.DEFAULT_COURSE
    assert args[3] is None  # no key, so no AI
    assert args[4] == generated_file(data, api.DEFAULT_COURSE.parent.name)
    assert options["head_start"] is False


def test_another_missing_name_is_the_usual_error() -> None:
    with pytest.raises(AttributeError, match="no_such_name"):
        api.no_such_name  # noqa: B018
