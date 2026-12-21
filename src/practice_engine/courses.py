"""Every course in the data folder, so abilities can follow a student (T11d).

The server serves one course, but a student's abilities come from their answers in
every course (PRD decision 19). To read those answers, the engine needs each
course's steps, so this loads them all: every data/<folder>/course.json, plus the
problems an AI wrote for it earlier (data/generated/<folder>/problems.json).

Two helpers:

- load_every_course(data_folder): the courses that load and pass the course check,
  and one plain line for each one left out. A broken course never stops the others.
- generated_file(data_folder, folder_name): where a course's written problems are
  kept, so the served course and this file always read the same place.

Nothing here knows about any subject, and nothing here touches the web server or
stored data.
"""

from pathlib import Path

from practice_engine.live import load_generated
from practice_engine.models import Course, load_course, validate_course

DATA = Path(__file__).resolve().parents[2] / "data"


def load_every_course(data_folder: str | Path = DATA) -> tuple[list[Course], list[str]]:
    """Every course in `data_folder`, in folder-name order, and one plain line for each
    course or batch of written problems left out.

    A course that can't be read or has faults is left out, never a crash (decided
    2026-12-21), since a student's answers in the other courses still count. If two
    folders hold courses with the same id, the first is kept. A missing folder means
    no courses.
    """
    data_folder = Path(data_folder)
    courses: list[Course] = []
    lines: list[str] = []
    for path in sorted(data_folder.glob("*/course.json")):
        folder = path.parent
        course, problem = _checked_course(path)
        if problem:
            lines.append(f"Course in '{folder.name}' was left out of abilities: {problem}")
            continue
        if any(known.id == course.id for known in courses):
            lines.append(
                f"Course in '{folder.name}' was left out of abilities: another folder "
                f"already has a course with the id '{course.id}'."
            )
            continue
        generated = generated_file(data_folder, folder.name)
        try:
            written, skipped = load_generated(course, generated, folder)
        except (OSError, ValueError) as error:  # like a file that is not text
            # The course still counts with its own problems (decided 2026-12-21).
            lines.append(
                f"Course in '{folder.name}': its written problems could not be read "
                f"({_one_line(str(error))}), so only its own problems count."
            )
            written, skipped = [], []
        if skipped:
            count = f"{len(skipped)} written problem{'' if len(skipped) == 1 else 's'}"
            lines.append(f"Course in '{folder.name}': {count} skipped.")
        course.problems = [*course.problems, *written]
        courses.append(course)
    return courses, lines


def generated_file(data_folder: str | Path, folder_name: str) -> Path:
    """Where the problems an AI wrote for the course in data/<folder_name> are kept."""
    return Path(data_folder) / "generated" / folder_name / "problems.json"


def _checked_course(path: Path) -> tuple[Course | None, str]:
    """The course at `path`, and "" if it is sound; else None and its first fault."""
    try:
        course = load_course(path)
    except (OSError, ValueError) as error:
        return None, _one_line(str(error))
    faults = validate_course(course, growing=True)
    if faults:
        return None, _one_line(faults[0])
    return course, ""


def _one_line(text: str) -> str:
    """The text on one line, so each course left out is one line of the printout."""
    return " ".join(text.split())
