"""Every course in the data folder, so abilities can follow a student (T11d).

The server serves one course, but a student's abilities come from their answers in
every course (PRD decision 19). To read those answers, the engine needs each
course's steps, so this loads them all: every data/<folder>/course.json, plus the
problems an AI wrote for it earlier (data/generated/<folder>/problems.json).

- load_every_course(data_folder): the courses that load and pass the course check,
  and one plain line for each one left out. A broken course never stops the others.
- CourseInFolder: one of those courses. Its `refresh` reads the written problems again
  when their file has changed, so a problem written while the server runs counts
  without a restart. The course file itself is read once.

Nothing here knows about any subject, and nothing here touches the web server or
stored data.
"""

import threading
from pathlib import Path

from practice_engine.live import check_generated, read_generated
from practice_engine.models import Course, generated_file, load_course, validate_course

DATA = Path(__file__).resolve().parents[2] / "data"


class CourseInFolder:
    """A course of the data folder. `course` is the course as last read: its own
    problems, then the ones an AI wrote for it, kept in the file `written`."""

    def __init__(self, course: Course, folder: Path, written: Path) -> None:
        self.course = course
        self._own = course  # with its own problems only
        self._folder = folder
        self._written = written
        self._seen: object = None  # the mark of the file last read; None: not read yet
        self._lock = threading.Lock()  # so requests at the same time read it once

    def refresh(self) -> list[str]:
        """Read the written problems again if their file changed since the last look.
        Gives back one plain line for each thing left out, only when it was read. A file
        that can't be read, such as a half-written one, leaves the problems read before
        in place; a file that is gone means no written problems."""
        with self._lock:
            mark = _file_mark(self._written)  # before reading, so no change is missed
            if mark == self._seen:
                return []
            first, self._seen = self._seen is None, mark
            where = f"Course in '{self._folder.name}'"
            try:
                items = read_generated(self._written)
                written, skipped = check_generated(self._own, items, self._folder)
            except (OSError, ValueError) as error:
                # The course still counts with what it has (decided 2026-12-21).
                still = "its own problems" if first else "the problems read before"
                return [f"{where}: {_one_line(str(error))}, so only {still} count."]
            # A new course each time, so a request that holds the old one is not disturbed.
            problems = [*self._own.problems, *written]
            self.course = self._own.model_copy(update={"problems": problems})
            if not skipped:
                return []
            count = f"{len(skipped)} written problem{'' if len(skipped) == 1 else 's'}"
            return [f"{where}: {count} skipped."]


def load_every_course(
    data_folder: str | Path = DATA,
    served: Course | None = None,
    served_path: str | Path | None = None,
) -> tuple[list[CourseInFolder], list[str]]:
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
    courses: list[CourseInFolder] = []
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
        known = CourseInFolder(course, folder, generated_file(data_folder, folder.name))
        lines += known.refresh()
        courses.append(known)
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


def _file_mark(path: Path) -> object:
    """Something that changes whenever the file does, without reading it: its times,
    size and number on the disk (a file swapped in, as save_problems does, has a new
    number), or why it can't be looked at, such as a missing file."""
    try:
        found = path.stat()
    except OSError as error:
        return error.errno or str(error)
    return (found.st_mtime_ns, found.st_ctime_ns, found.st_size, found.st_ino)


def _one_line(text: str) -> str:
    """The text on one line, so each course left out is one line of the printout."""
    return " ".join(text.split())
