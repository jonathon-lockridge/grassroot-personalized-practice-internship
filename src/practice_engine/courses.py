"""Every course in the data folder, so abilities can follow a student (T11d).

The server serves one course, but a student's abilities come from their answers in
every course (PRD decision 19). To read those answers, the engine needs each
course's steps, so this loads them all: every data/<folder>/course.json, plus the
problems an AI wrote for it earlier (data/generated/<folder>/problems.json).

load_every_course(data_folder) gives the courses that load and pass the course check,
and one plain line for each one left out. A broken course never stops the others.

Nothing here knows about any subject, and nothing here touches the web server or
stored data.
"""

from pathlib import Path

from practice_engine.live import load_generated
from practice_engine.models import Course, generated_file, load_course, validate_course

DATA = Path(__file__).resolve().parents[2] / "data"


def load_every_course(
    data_folder: str | Path = DATA,
    served: Course | None = None,
    served_path: str | Path | None = None,
) -> tuple[list[Course], list[str]]:
    """Every course in `data_folder`, in folder-name order, and one plain line for each
    course or batch of written problems left out. A server gives the course it serves,
    already loaded from `served_path`, to get only the others, so it is not loaded and
    checked a second time.

    A course that can't be read or has faults is left out, never a crash (decided
    2026-12-21), since a student's answers in the other courses still count. If two
    folders hold courses with the same id, the first is kept. A missing folder means
    no courses.
    """
    data_folder = Path(data_folder)
    courses: list[Course] = []
    lines: list[str] = []
    taken = {served.id} if served is not None else set()
    for path in sorted(data_folder.glob("*/course.json")):
        if served_path is not None and path.exists() and path.samefile(served_path):
            continue
        folder = path.parent
        course, problem = _checked_course(path)
        if problem:
            lines.append(f"Course in '{folder.name}' was left out of abilities: {problem}")
            continue
        if course.id in taken:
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
        taken.add(course.id)
    return courses, lines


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
