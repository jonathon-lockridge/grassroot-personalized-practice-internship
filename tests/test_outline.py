"""Tests for the outline of a new subject (step T7h): the AI drafts units, lessons and
skills, code checks them, and a subject the engine cannot check is refused plainly.
No test reaches the real AI service."""

import copy
import json

import pytest
from ai_fakes import assert_strict

from practice_engine import prompts
from practice_engine.ai import AIUnavailable, FakeAI
from practice_engine.generate import GenerationFault
from practice_engine.models import Course, Problem, validate_course
from practice_engine.outline import (
    MAX_LESSONS,
    MAX_SKILLS_PER_LESSON,
    UnsupportedSubject,
    draft_outline,
    main,
    outline_faults,
)


def history_outline() -> dict:
    """A small, sound outline in the reply's shape: one unit, three lessons, and a
    general skill practiced across lessons."""
    return {
        "id": "ap-us-history-period-3",
        "title": "AP US History · Period 3 (1754 to 1800)",
        "skills": [
            {
                "id": "sourcing",
                "name": "Judge a source's purpose from its author and audience",
                "prerequisites": [],
                "general": True,
            },
            {
                "id": "war_causes",
                "name": "causes of the Seven Years' War",
                "prerequisites": [],
                "general": False,
            },
            {
                "id": "taxation_protest",
                "name": "colonial protest against British taxes",
                "prerequisites": ["war_causes"],
                "general": False,
            },
            {
                "id": "articles_weakness",
                "name": "weaknesses of the Articles of Confederation",
                "prerequisites": ["taxation_protest"],
                "general": False,
            },
        ],
        "units": [
            {
                "title": "Period 3 · 1754 to 1800",
                "lessons": [
                    {
                        "id": "3_2_seven_years_war",
                        "title": "3.2 The Seven Years' War",
                        "skills": ["war_causes"],
                        "notes": ["Britain and France fought over the Ohio Valley.", "It won."],
                    },
                    {
                        "id": "3_3_taxation_without_representation",
                        "title": "3.3 Taxation without Representation",
                        "skills": ["taxation_protest"],
                        "notes": ["The Stamp Act taxed printed paper.", "Colonists boycotted."],
                    },
                    {
                        "id": "3_7_articles_of_confederation",
                        "title": "3.7 The Articles of Confederation",
                        "skills": ["articles_weakness"],
                        "notes": ["Congress could not tax.", "Shays' Rebellion showed it."],
                    },
                ],
            }
        ],
    }


def reply(course: dict | None = None, **fields) -> dict:
    base = {
        "fits": True,
        "why_not": "",
        "left_out": "",
        "step_kinds": ["choice", "order"],
        "source_based": True,
        "course": history_outline() if course is None else course,
    }
    return {**base, **fields}


def as_course(outline: dict) -> Course:
    """An outline in the reply's shape as a Course with no problems."""
    return Course.model_validate({**outline, "problems": []})


def looped_outline() -> dict:
    outline = history_outline()
    outline["skills"][1]["prerequisites"] = ["articles_weakness"]  # war -> ... -> war
    return outline


def test_an_outline_is_checked_like_a_course_without_problems() -> None:
    ai = FakeAI({"outline": [reply()]})
    course = draft_outline(ai, "AP US History, Period 3")
    assert outline_faults(course) == []
    assert course.problems == []
    assert course.step_kinds == ["choice", "order"]
    assert course.source_based is True
    assert course.left_out == ""


def test_the_request_names_the_subject_and_the_schema_is_strict() -> None:
    ai = FakeAI({"outline": [reply()]})
    draft_outline(ai, "AP US History, Period 3")
    role, user = ai.calls[0]
    assert role == "outline" and "AP US History, Period 3" in user
    assert_strict(prompts.outline_schema())


def test_a_subject_the_engine_cannot_check_is_refused_plainly() -> None:
    why = "Piano is practiced by playing, which needs listening to notes."
    ai = FakeAI({"outline": [reply(fits=False, why_not=why, course=None)]})
    with pytest.raises(UnsupportedSubject, match="listening to notes"):
        draft_outline(ai, "piano")


def test_what_is_left_out_is_kept_when_only_part_of_a_subject_fits() -> None:
    left = "Speaking and listening, which the engine cannot check."
    ai = FakeAI({"outline": [reply(left_out=left)]})
    assert draft_outline(ai, "Spanish 1").left_out == left


def test_an_outline_with_a_prerequisite_loop_gets_one_rewrite_with_its_faults() -> None:
    ai = FakeAI({"outline": [reply(looped_outline()), reply()]})
    assert outline_faults(draft_outline(ai, "AP US History, Period 3")) == []
    second = ai.calls[1][1]
    assert "loop" in second
    assert "articles_weakness" in second  # the last version is shown


def test_an_outline_that_fails_twice_is_a_generation_fault() -> None:
    ai = FakeAI({"outline": [reply(looped_outline()), reply(looped_outline())]})
    with pytest.raises(GenerationFault, match="loop"):
        draft_outline(ai, "AP US History, Period 3")


def test_a_reply_in_the_wrong_shape_is_a_fault_not_a_crash() -> None:
    broken = history_outline()
    del broken["skills"][0]["name"]
    ai = FakeAI({"outline": [reply(broken), reply(broken)]})
    with pytest.raises(GenerationFault, match="name"):
        draft_outline(ai, "AP US History, Period 3")


def test_outline_faults_ignore_only_the_missing_problems() -> None:
    course = as_course(history_outline())
    assert "The course has no problems." in validate_course(course)
    assert outline_faults(course) == []
    course.skills[1].prerequisites = ["nowhere"]
    assert any("nowhere" in fault for fault in outline_faults(course))


def test_a_lesson_with_too_many_skills_or_no_notes_is_a_fault() -> None:
    outline = history_outline()
    lesson = outline["units"][0]["lessons"][0]
    for number in range(MAX_SKILLS_PER_LESSON):
        skill_id = f"extra_{number}"
        outline["skills"].append(
            {"id": skill_id, "name": f"Extra {number}", "prerequisites": [], "general": False}
        )
        lesson["skills"].append(skill_id)
    lesson["notes"] = []
    faults = outline_faults(as_course(outline))
    assert any("3_2_seven_years_war" in f and "skills" in f for f in faults)
    assert any("3_2_seven_years_war" in f and "notes" in f for f in faults)


def test_an_outline_that_is_too_long_is_a_fault() -> None:
    outline = history_outline()
    lessons = outline["units"][0]["lessons"]
    for number in range(MAX_LESSONS):
        skill_id = f"more_{number}"
        outline["skills"].append(
            {"id": skill_id, "name": f"More {number}", "prerequisites": [], "general": False}
        )
        lessons.append(
            {
                "id": f"more_{number}",
                "title": f"More {number}",
                "skills": [skill_id],
                "notes": ["One.", "Two."],
            }
        )
    faults = outline_faults(as_course(outline))
    assert any(f"at most {MAX_LESSONS} lessons" in fault for fault in faults)


def test_a_course_may_limit_its_kinds_of_step() -> None:
    course = as_course(history_outline())
    course.step_kinds = ["choice", "order"]
    problem = Problem.model_validate(
        {
            "id": "stamp_act",
            "title": "The Stamp Act",
            "prompt": "Read about the Stamp Act.",
            "difficulty": 1,
            "steps": [
                {
                    "prompt": "In what year was it passed?",
                    "kind": "number",
                    "answer": 1765,
                    "hint": "The same year as the Stamp Act Congress.",
                    "skill": "taxation_protest",
                }
            ],
        }
    )
    course.problems = [problem]
    assert any("kind 'number'" in fault for fault in validate_course(course))
    course.step_kinds = ["choice", "typed_word"]
    assert any("'typed_word'" in fault for fault in validate_course(course))


def test_the_writer_may_use_only_the_course_kinds_of_step() -> None:
    schema = prompts.writer_schema(["war_causes"], ["choice", "order"])
    kinds = schema["properties"]["steps"]["items"]["properties"]["kind"]["enum"]
    assert kinds == ["choice", "order"]
    every = prompts.writer_schema(["war_causes"])
    assert every["properties"]["steps"]["items"]["properties"]["kind"]["enum"] == [
        "choice",
        "number",
        "order",
        "expression",
    ]


def test_the_command_saves_the_outline_where_the_course_will_live(tmp_path, capsys) -> None:
    ai = FakeAI({"outline": [reply()]})
    assert main(["AP US History, Period 3", "--out", str(tmp_path)], ai=ai) == 0
    saved = tmp_path / "ap-us-history-period-3" / "course.json"
    data = json.loads(saved.read_text(encoding="utf-8"))
    assert data["source_based"] is True and data["problems"] == []
    assert outline_faults(Course.model_validate(data)) == []
    shown = capsys.readouterr().out
    assert "3.3 Taxation without Representation" in shown and str(saved) in shown


def test_the_command_says_plainly_when_a_subject_does_not_fit(tmp_path, capsys) -> None:
    why = "Piano is practiced by playing, which needs listening to notes."
    ai = FakeAI({"outline": [reply(fits=False, why_not=why, course=None)]})
    assert main(["piano", "--out", str(tmp_path)], ai=ai) == 3
    shown = capsys.readouterr().out
    assert "needs an answer type the practice engine doesn't have yet" in shown
    assert why in shown
    assert list(tmp_path.iterdir()) == []


def test_the_command_never_overwrites_an_existing_course(tmp_path, capsys) -> None:
    folder = tmp_path / "ap-us-history-period-3"
    folder.mkdir()
    (folder / "course.json").write_text("{}", encoding="utf-8")
    ai = FakeAI({"outline": [reply()]})
    assert main(["AP US History, Period 3", "--out", str(tmp_path)], ai=ai) == 2
    assert (folder / "course.json").read_text(encoding="utf-8") == "{}"
    assert "already" in capsys.readouterr().out


def test_the_reply_is_not_changed_by_drafting() -> None:
    sent = reply()
    kept = copy.deepcopy(sent)
    draft_outline(FakeAI({"outline": [sent]}), "AP US History, Period 3")
    assert sent == kept


SOURCE = {
    "id": "stamp_act_resolutions",
    "title": "A stand-in source",
    "author": "A test author",
    "date": "1765",
    "text": "No taxes without consent.",
    "credit": "A test archive",
    "url": "https://example.org/resolutions",
}


def test_the_command_puts_the_course_in_the_named_folder_with_its_sources(tmp_path) -> None:
    folder = tmp_path / "apush-3"
    folder.mkdir()
    (folder / "sources.json").write_text(json.dumps([SOURCE]), encoding="utf-8")
    ai = FakeAI({"outline": [reply()]})
    assert (
        main(["AP US History, Period 3", "--out", str(tmp_path), "--folder", "apush-3"], ai=ai) == 0
    )
    course = Course.model_validate_json((folder / "course.json").read_text(encoding="utf-8"))
    assert course.id == "apush-3"
    assert [source.id for source in course.sources] == ["stamp_act_resolutions"]


def test_a_source_based_outline_without_sources_says_how_to_find_them(tmp_path, capsys) -> None:
    ai = FakeAI({"outline": [reply()]})
    assert main(["AP US History, Period 3", "--out", str(tmp_path)], ai=ai) == 0
    assert "python -m practice_engine.find_sources" in capsys.readouterr().out


def test_a_faulty_sources_file_is_found_before_anything_is_spent(tmp_path, capsys) -> None:
    folder = tmp_path / "apush-3"
    folder.mkdir()
    (folder / "sources.json").write_text(
        json.dumps([SOURCE | {"url": "ftp://x"}]), encoding="utf-8"
    )
    ai = FakeAI({"outline": [reply()]})
    assert (
        main(["AP US History, Period 3", "--out", str(tmp_path), "--folder", "apush-3"], ai=ai) == 2
    )
    assert not (folder / "course.json").exists()
    assert ai.calls == []
    assert "https://" in capsys.readouterr().out


def test_a_bad_folder_name_is_refused_before_anything_is_asked(tmp_path) -> None:
    ai = FakeAI({})
    assert main(["AP US History", "--out", str(tmp_path), "--folder", "Bad Name"], ai=ai) == 2
    assert ai.calls == []


def saved_outline(tmp_path, names: dict[str, str]):
    """An outline saved in tmp_path/apush-3, with its skills named as given."""
    course = as_course(history_outline())
    for skill in course.skills:
        skill.name = names.get(skill.id, skill.name)
    folder = tmp_path / "apush-3"
    folder.mkdir()
    (folder / "course.json").write_text(course.model_dump_json(), encoding="utf-8")
    return folder / "course.json"


def test_a_skill_named_as_an_instruction_is_a_fault() -> None:
    from practice_engine.outline import name_faults

    faults = name_faults({"a": "Explain why colonists protested", "b": "work done by a force"})
    assert len(faults) == 1 and "Skill 'a' is named as an instruction" in faults[0]


def test_renaming_keeps_the_ids_and_saves_the_new_names(tmp_path, capsys) -> None:
    path = saved_outline(tmp_path, {"war_causes": "Explain the causes of the war"})
    ids = [s.id for s in as_course(json.loads(path.read_text())).skills]
    new = {skill_id: f"topic {n}" for n, skill_id in enumerate(ids)}
    ai = FakeAI({"outline": [{"names": new}]})
    assert main(["--out", str(tmp_path), "--rename-skills", "apush-3"], ai=ai) == 0
    saved = json.loads(path.read_text())
    assert {s["id"]: s["name"] for s in saved["skills"]} == new
    assert "-> topic 0" in capsys.readouterr().out
    assert_strict(ai.schemas[0])


def test_instruction_names_get_one_rewrite_then_nothing_changes(tmp_path) -> None:
    path = saved_outline(tmp_path, {})
    before = path.read_text()
    ids = [s.id for s in as_course(json.loads(before)).skills]
    bad = {"names": dict.fromkeys(ids, "Explain it")}
    ai = FakeAI({"outline": [bad, bad]})
    assert main(["--out", str(tmp_path), "--rename-skills", "apush-3"], ai=ai) == 2
    assert len(ai.calls) == 2 and "Fix every one" in ai.calls[1][1]
    assert path.read_text() == before


def _recording_client(monkeypatch) -> list[dict]:
    """Stands in for the real client maker: it records the settings it was given and
    stops as a missing setting would, so nothing is ever sent."""
    from practice_engine import ai as ai_module
    from practice_engine.ai import AIConfigError

    seen: list[dict] = []

    def fake_client_from_env(env):
        seen.append(dict(env))
        raise AIConfigError("stopped by the test")

    # A stand-in for the .env file, never the real one: the shell's key must win, and
    # a setting only the file has must still arrive.
    from_file = {"OPENAI_API_KEY": "file-key", "OPENAI_PRICE_IN_PER_M": "7"}
    monkeypatch.delenv("OPENAI_PRICE_IN_PER_M", raising=False)
    monkeypatch.setattr(ai_module, "read_env_file", lambda path: from_file)
    monkeypatch.setattr(ai_module, "client_from_env", fake_client_from_env)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    return seen


def test_the_outline_command_takes_a_budget_and_the_shell_key(tmp_path, monkeypatch) -> None:
    seen = _recording_client(monkeypatch)
    assert main(["Biology", "--out", str(tmp_path), "--budget", "0.1"]) == 2
    assert seen[0]["GENERATE_BUDGET_USD"] == "0.1"
    assert seen[0]["OPENAI_API_KEY"] == "test-key"
    assert seen[0]["OPENAI_PRICE_IN_PER_M"] == "7"
    assert list(tmp_path.iterdir()) == []


def test_renaming_skills_takes_a_budget_and_the_shell_key(tmp_path, monkeypatch) -> None:
    path = saved_outline(tmp_path, {})
    before = path.read_text()
    seen = _recording_client(monkeypatch)
    args = ["--out", str(tmp_path), "--rename-skills", "apush-3", "--budget", "0.05"]
    assert main(args) == 2
    assert seen[0]["GENERATE_BUDGET_USD"] == "0.05"
    assert seen[0]["OPENAI_API_KEY"] == "test-key"
    assert seen[0]["OPENAI_PRICE_IN_PER_M"] == "7"
    assert path.read_text() == before


def test_an_outline_that_fails_still_says_what_it_spent(tmp_path, capsys) -> None:
    def costly(answer: object):
        def outline(user: str) -> dict:
            ai.spent_usd += 0.01
            if isinstance(answer, Exception):
                raise answer
            return answer

        return outline

    unsupported = {"fits": False, "why_not": "It needs listening.", "left_out": ""}
    unsupported |= {"step_kinds": [], "source_based": False, "course": None}
    for answer, code in ((unsupported, 3), ({}, 2), (AIUnavailable("It is down."), 2)):
        ai = FakeAI({"outline": costly(answer)})
        assert main(["Listening", "--out", str(tmp_path)], ai=ai) == code
        assert f"Spent ${ai.spent_usd:.2f}." in capsys.readouterr().out and ai.spent_usd > 0

    saved_outline(tmp_path, {})
    ai = FakeAI({"outline": costly({"names": {}})})
    assert main(["--out", str(tmp_path), "--rename-skills", "apush-3"], ai=ai) == 2
    assert "Spent $0.02." in capsys.readouterr().out
