"""Abilities: things a student can do in any course (PRD decision 19).

A course skill is what to know, such as "work by a constant force". An ability is
what the student is doing, such as "read a graph" or "make an inference from a text".
Every course shares one list, `data/abilities.json`, so an ability a student builds
in one course follows them to the next (my mentor, 2026-12-17).

Helpers:

- load_abilities(path): read the list. A file that is not valid JSON, or has a
  missing, misspelled or wrongly typed field, stops here with a plain message.
- check_abilities(abilities): plain-English complaints about the list; empty if sound.
- shared_abilities(): the shared list, read once and used by everyone who needs it.
- ability_ids(): the ids on the shared list.

Nothing here knows about any subject, and nothing here touches the web server or
stored data.
"""

import functools
import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

ABILITIES_FILE = Path(__file__).resolve().parents[2] / "data" / "abilities.json"
# Lowercase words or digits joined by underscores, like read_a_graph.
ABILITY_ID = re.compile(r"[a-z0-9]+(_[a-z0-9]+)*")
# Each ability gives examples from at least this many subjects, so it really is one
# that carries across courses, not a topic in disguise.
MIN_EXAMPLES = 3


class Ability(BaseModel):
    """One ability: its id, a short name the student sees, what it means, and examples."""

    model_config = ConfigDict(extra="forbid")  # a misspelled field is reported

    id: str
    name: str  # like "Read a graph, table or chart"
    means: str  # one sentence a student or a writer AI can follow
    examples: list[str]  # "Subject: example", one per subject


class AbilityList(BaseModel):
    """The whole file: a note on what it is, and the abilities."""

    model_config = ConfigDict(extra="forbid")

    about: str = ""
    abilities: list[Ability]


def load_abilities(path: str | Path = ABILITIES_FILE) -> list[Ability]:
    """Read the abilities file. Stops with a plain ValueError if it can't be read."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as error:  # like a missing file
        raise ValueError(f"{path.name} could not be read: {error.strerror}.") from None
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{path.name} is not valid JSON: {error.msg} at line {error.lineno}."
        ) from None
    try:
        return AbilityList.model_validate(data).abilities
    except ValidationError as error:
        first = error.errors()[0]
        where = " > ".join(str(part) for part in first["loc"])
        raise ValueError(f"{path.name}: {where}: {first['msg']}") from None


def check_abilities(abilities: list[Ability]) -> list[str]:
    """Plain-English complaints about the list: ids well formed and used once, and
    every ability with a name, a meaning and examples from MIN_EXAMPLES subjects."""
    complaints = []
    seen: set[str] = set()
    for ability in abilities:
        where = f"Ability '{ability.id}'"
        if not ABILITY_ID.fullmatch(ability.id):
            complaints.append(
                f"{where}: an id must be lowercase words joined by underscores, "
                "like 'read_a_graph'."
            )
        if ability.id in seen:
            complaints.append(f"{where} is on the list more than once.")
        seen.add(ability.id)
        if not ability.name.strip() or not ability.means.strip():
            complaints.append(f"{where} needs a name and what it means.")
        subjects = {example.split(":")[0].strip() for example in ability.examples}
        if len(subjects) < MIN_EXAMPLES:
            complaints.append(
                f"{where} needs examples from at least {MIN_EXAMPLES} subjects, "
                "written 'Subject: example', to show it carries across courses."
            )
    return complaints


@functools.cache
def shared_abilities() -> tuple[Ability, ...]:
    """The shared list, read once, so the page, the course checker and the writer AI
    never use different ones. A list that can't be read is a ValueError, and is tried
    again the next time someone asks."""
    return tuple(load_abilities())


def ability_ids() -> frozenset[str]:
    """The ids on the shared list."""
    return frozenset(ability.id for ability in shared_abilities())
