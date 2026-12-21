"""Checks for the shared abilities list (T11a, PRD decision 19)."""

import json

import pytest

from practice_engine.abilities import (
    Ability,
    ability_ids,
    check_abilities,
    load_abilities,
)


def test_shared_list_is_sound() -> None:
    abilities = load_abilities()

    assert check_abilities(abilities) == []
    assert 8 <= len(abilities) <= 20
    # My mentor's own example of a real skill is on the list.
    assert "infer_from_text" in ability_ids()


def test_a_topic_in_disguise_is_refused() -> None:
    topic = Ability(
        id="work_constant_force",
        name="Work by a constant force",
        means="W = Fd cos θ.",
        examples=["Physics: a crate", "Physics: a sled"],
    )

    assert any("at least 3 subjects" in c for c in check_abilities([topic]))


def test_bad_ids_and_repeats_are_refused() -> None:
    one = Ability(id="Read Graph", name="x", means="y", examples=["A: 1", "B: 2", "C: 3"])
    complaints = check_abilities([one, one])

    assert any("lowercase" in c for c in complaints)
    assert any("more than once" in c for c in complaints)


def test_a_misspelled_field_stops_with_a_plain_message(tmp_path) -> None:
    path = tmp_path / "abilities.json"
    path.write_text(json.dumps({"abilities": [{"id": "a", "nam": "x"}]}))

    with pytest.raises(ValueError, match="abilities.json"):
        load_abilities(path)
