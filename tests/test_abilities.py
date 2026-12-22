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


def test_a_missing_file_stops_with_a_plain_message(tmp_path) -> None:
    with pytest.raises(ValueError, match="no-such-abilities.json could not be read"):
        load_abilities(tmp_path / "no-such-abilities.json")


def test_every_physics_step_names_an_ability_on_the_list() -> None:
    from plain_course import REAL_COURSE

    from practice_engine.models import load_course

    course = load_course(REAL_COURSE)
    named = [step.ability for problem in course.problems for step in problem.steps]

    assert None not in named
    assert set(named) <= ability_ids()


def test_course_checker_refuses_an_ability_not_on_the_list() -> None:
    from plain_course import COURSE

    from practice_engine.models import load_course, validate_course

    course = load_course(COURSE)
    course.problems[0].steps[0].ability = "juggling"

    assert any("ability 'juggling'" in c for c in validate_course(course))


def test_a_broken_abilities_file_is_a_complaint_not_a_crash(monkeypatch) -> None:
    from plain_course import COURSE

    from practice_engine import models

    def broken() -> frozenset[str]:
        raise ValueError("abilities.json is not valid JSON: Expecting value at line 1.")

    monkeypatch.setattr(models, "ability_ids", broken)
    course = models.load_course(COURSE)

    assert any("can't be read" in c for c in models.validate_course(course))


def test_an_empty_ability_from_the_writer_means_none() -> None:
    from plain_course import REAL_COURSE

    from practice_engine.generate import problem_from_reply, problem_to_reply
    from practice_engine.models import load_course

    reply = problem_to_reply(load_course(REAL_COURSE).problems[0])
    reply["steps"][0]["ability"] = ""

    assert problem_from_reply(reply, "x").steps[0].ability is None
