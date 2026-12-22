"""Every course in the data folder, so abilities can follow a student (T11d).

The server serves one course, but a student's abilities come from their answers in
every course (PRD decision 19). To read those answers, the engine needs each
course's steps, so this loads them all: every data/<folder>/course.json, plus the
problems an AI wrote for it earlier (data/generated/<folder>/problems.json).

- load_every_course(data_folder): the courses that load and pass the course check,
  and one plain line for each one left out. A broken course never stops the others.
- CourseInFolder: one of those courses. Its `refresh` reads its files again when they
  have changed, so a problem written while the server runs counts without a restart,
  also when it uses a source or picture that was added meanwhile. A course that was
  left out at the start, or a new folder, does need a restart.

Nothing here knows about any subject, and nothing here touches the web server or
stored data.
"""

import threading
from pathlib import Path

from practice_engine.live import check_generated, read_generated
from practice_engine.models import Course, generated_file, load_course, validate_course

DATA = Path(__file__).resolve().parents[2] / "data"


class CourseInFolder:
    """A course of the data folder: the file `path`, plus the problems an AI wrote for
    it, kept in the file `written`. `course` is the course as last put together: its own
    problems, then the written ones. Making one reads the course file; a file that can't
    be read (OSError) or has faults (ValueError) stops here. The written problems come
    with the first `refresh`. `check_abilities` is as in validate_course."""

    def __init__(self, path: Path, written: Path, check_abilities: bool = True) -> None:
        self._path = path
        self._folder = path.parent
        self._written = written
        self._check_abilities = check_abilities
        # Each file's mark when it was last read, taken before reading it, so a change
        # made meanwhile is not missed.
        self._path_mark = _file_mark(path)
        self._written_mark: object = None
        self._pictures_mark: object = None
        self._own = _checked_course(path, check_abilities)  # its own problems only
        self._items: list | None = None  # the written file as last read, unchecked
        self._checked: dict[str, list[str]] = {}  # see check_generated
        self._changed = True  # something was read that `course` does not have yet
        self._said: dict[str, str] = {}  # the last line said about each thing
        self._lock = threading.Lock()  # so an older read never replaces a newer one
        self.course = self._own

    def refresh(self) -> list[str]:
        """Read again whichever of the files has changed since the last look. Gives back
        one plain line for each new thing that is wrong. A file that can't be read, such
        as a half-written one, leaves what was read before in place; when the written
        file is gone, there are no written problems."""
        with self._lock:
            lines = self._read_course() + self._read_written()
            # A picture saved or removed changes which problems can be used.
            pictures = _file_mark(self._folder / "pictures")
            if self._changed or pictures != self._pictures_mark:
                written, skipped = check_generated(
                    self._own, self._items or [], self._folder, self._checked
                )
                # A new course each time, so a request that holds the old one is not
                # disturbed.
                problems = [*self._own.problems, *written]
                self.course = self._own.model_copy(update={"problems": problems})
                self._pictures_mark, self._changed = pictures, False
                count = f"{len(skipped)} written problem{'' if len(skipped) == 1 else 's'}"
                lines += self._say("skipped", f"{count} skipped." if skipped else "")
            return lines

    def _read_course(self) -> list[str]:
        """Read the course file if it changed; a new one that is not sound is not used."""
        mark = _file_mark(self._path)
        if mark == self._path_mark:
            return []
        try:
            course = _checked_course(self._path, self._check_abilities)
            if course.id != self._own.id:
                raise ValueError(f"its id is now '{course.id}'")
        except (OSError, ValueError) as error:
            if not isinstance(error, OSError):  # an OSError may pass: try again next time
                self._path_mark = mark
            return self._say(
                "course", f"{_one_line(str(error))}, so the course read before counts."
            )
        self._path_mark, self._own = mark, course
        self._checked, self._changed = {}, True
        return self._say("course", "")

    def _read_written(self) -> list[str]:
        """Read the written problems if their file changed."""
        mark = _file_mark(self._written)
        if mark == self._written_mark:
            return []
        try:
            items = read_generated(self._written)
        except (OSError, ValueError) as error:
            if not isinstance(error, OSError):  # an OSError may pass: try again next time
                self._written_mark = mark
            # With nothing read before, the course still counts with its own problems
            # (decided 2026-12-21).
            still = "its own problems" if self._items is None else "the problems read before"
            return self._say("written", f"{_one_line(str(error))}, so only {still} count.")
        self._written_mark, self._items, self._changed = mark, items, True
        return self._say("written", "")

    def _say(self, about: str, line: str) -> list[str]:
        """The line to print about one thing, or none if it was the last one said about
        it, so a fault that lasts is not printed at every request. "" means all is well."""
        if line == self._said.get(about, ""):
            return []
        self._said[about] = line
        return [f"Course in '{self._folder.name}': {line}"] if line else []


def load_every_course(
    data_folder: str | Path = DATA,
    served: Course | None = None,
    served_path: str | Path | None = None,
    check_abilities: bool = True,
) -> tuple[list[CourseInFolder], list[str]]:
    """Every course in `data_folder`, in folder-name order, and one plain line for each
    course or batch of written problems left out. A server gives the course it serves,
    already loaded from `served_path`, to get only the others, so it is not loaded and
    checked a second time.

    A course that can't be read or has faults is left out, never a crash (decided
    2026-12-21), since a student's answers in the other courses still count. If two
    folders hold courses with the same id, the first is kept. A missing folder means
    no courses. With `check_abilities` off, courses are not held to the shared
    list of abilities, for a server that has to start while it can't be read: a student's
    numbers must not change because a course went missing.
    """
    data_folder = Path(data_folder)
    courses: list[CourseInFolder] = []
    lines: list[str] = []
    taken = {served.id} if served is not None else set()
    for path in sorted(data_folder.glob("*/course.json")):
        if served_path is not None and path.exists() and path.samefile(served_path):
            continue
        folder = path.parent
        written = generated_file(data_folder, folder.name)
        try:
            known = CourseInFolder(path, written, check_abilities)
        except (OSError, ValueError) as error:
            problem = _one_line(str(error))
            lines.append(f"Course in '{folder.name}' was left out of abilities: {problem}")
            continue
        if known.course.id in taken:
            lines.append(
                f"Course in '{folder.name}' was left out of abilities: another folder "
                f"already has a course with the id '{known.course.id}'."
            )
            continue
        lines += known.refresh()
        courses.append(known)
        taken.add(known.course.id)
    return courses, lines


def _checked_course(path: Path, check_abilities: bool = True) -> Course:
    """The course at `path`. A course with faults is a ValueError with its first one, on
    one line; a file that can't be opened is an OSError."""
    try:
        course = load_course(path)
        faults = validate_course(course, growing=True, check_abilities=check_abilities)
    except OSError:
        raise
    except Exception as error:  # noqa: BLE001 - so odd that reading or checking it fails
        raise ValueError(_one_line(str(error)) or type(error).__name__) from None
    if faults:
        raise ValueError(_one_line(faults[0]))
    return course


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
