"""Tiny courses for the ability tests (T11d, T11e): one skill, one lesson, one problem.

Step 1 of problem "first" is a choice that names an ability; step 2 is a number
with no ability. The right choice is "Yes" and the right number is 4.
"""

from pathlib import Path

from practice_engine.models import Course

RIGHT_CHOICE = "Yes"
WRONG_CHOICE = "No"
RIGHT_NUMBER = "4"


def tiny_course(course_id: str, title: str, ability: str | None, skill: str = "s_one") -> Course:
    """A sound, small course whose first step practices `ability` (None: no ability)."""
    data = {
        "id": course_id,
        "title": title,
        "skills": [{"id": skill, "name": "the one skill"}],
        "units": [
            {
                "title": "Unit 1",
                "lessons": [
                    {
                        "id": "1_1_start",
                        "title": "1.1 Start",
                        "skills": [skill],
                        "notes": ["A short note."],
                    }
                ],
            }
        ],
        "problems": [
            {
                "id": "first",
                "title": "First problem",
                "prompt": "A small problem with two steps.",
                "difficulty": 1,
                "steps": [
                    {
                        "prompt": "Is this right?",
                        "kind": "choice",
                        "options": [RIGHT_CHOICE, WRONG_CHOICE, "Maybe"],
                        "answer": RIGHT_CHOICE,
                        "feedback": {WRONG_CHOICE: "Look again.", "Maybe": "Pick one."},
                        "hint": "Read it slowly.",
                        "skill": skill,
                        "explanation": "It is right.",
                        "ability": ability,
                    },
                    {
                        "prompt": "What is 2 + 2?",
                        "kind": "number",
                        "answer": 4,
                        "hint": "Count on your fingers.",
                        "skill": skill,
                        "explanation": "Two and two make four.",
                    },
                ],
            }
        ],
    }
    return Course.model_validate(data)


def write_course(data_folder: Path, folder_name: str, course: Course) -> Path:
    """Save `course` as data_folder/folder_name/course.json; gives back that path."""
    folder = data_folder / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "course.json"
    path.write_text(course.model_dump_json(), encoding="utf-8")
    return path
