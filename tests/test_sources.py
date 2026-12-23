"""Tests for problems built around a real source (step T7h2, PRD decision 18): the
course format, the course checker, what the page is sent, and what each AI call sees.
The source here is a stand-in written for the tests, not a real document."""

import json

import pytest
from ai_fakes import assert_strict
from fastapi.testclient import TestClient
from test_api import no_others

from practice_engine.ai import FakeAI
from practice_engine.api import create_app
from practice_engine.generate import Idea, brainstorm, check_problem, write_problem
from practice_engine.generation_checks import (
    NO_SOURCE_TRIES,
    quote_faults,
    source_needed_faults,
    student_view,
)
from practice_engine.models import Course, fill_problem, validate_course
from practice_engine.prompts import RUBRIC, ideas_schema

SOURCE = {
    "id": "town_letter",
    "title": "Letter to the Town Meeting",
    "author": "A test author",
    "date": "May 1, 1770",
    "text": "We will buy no goods from the ships until the tax is gone.\n\nSo say we all.",
    "credit": "A test archive",
    "url": "https://example.org/town-letter",
}


def letter_problem(**changes) -> dict:
    problem = {
        "id": "the_boycott",
        "title": "The boycott letter",
        "prompt": "Read the letter. Your goal: explain what the writers wanted.",
        "difficulty": 1,
        "source": "town_letter",
        "steps": [
            {
                "prompt": "What did the writers promise to do?",
                "kind": "choice",
                "options": ["Stop buying the goods", "Pay the tax", "Leave the town"],
                "answer": "Stop buying the goods",
                "feedback": {
                    "Pay the tax": "They refuse the tax.",
                    "Leave the town": "They stay and refuse.",
                },
                "hint": "Look at the first sentence.",
                "skill": "protest",
                "ability": "infer_from_text",
                "explanation": "They promise to buy no goods from the ships.",
            },
            {
                "prompt": "Put the events in order.",
                "kind": "order",
                "answer": ["A tax is passed", "The town meets", "The boycott starts"],
                "hint": "A protest answers something that came before it.",
                "skill": "protest",
                "ability": "order_events",
                "explanation": "The tax came first, then the meeting, then the boycott.",
            },
        ],
    }
    return problem | changes


def history_course(**changes) -> Course:
    data = {
        "id": "test-history",
        "title": "Test history",
        "source_based": True,
        "step_kinds": ["choice", "order"],
        "skills": [{"id": "protest", "name": "a colonial protest"}],
        "units": [
            {
                "title": "Unit 1",
                "lessons": [
                    {
                        "id": "1_1_protest",
                        "title": "1.1 Protest",
                        "skills": ["protest"],
                        "notes": ["Towns protested taxes.", "Boycotts were common."],
                    }
                ],
            }
        ],
        "sources": [SOURCE],
        "problems": [letter_problem()],
    }
    return Course.model_validate(data | changes)


def lesson(course: Course):
    return course.units[0].lessons[0]


# The course format and checker.


def test_a_problem_built_around_a_source_is_a_sound_course() -> None:
    assert validate_course(history_course()) == []


def test_a_source_the_course_does_not_have_is_a_fault() -> None:
    course = history_course(problems=[letter_problem(source="missing_letter")])
    assert any("missing_letter" in fault for fault in validate_course(course))


def test_a_source_based_course_needs_a_source_on_every_problem() -> None:
    course = history_course(problems=[letter_problem(source=None)])
    assert any("has no source" in fault for fault in validate_course(course))


@pytest.mark.parametrize("field", ["title", "author", "date", "text", "credit", "url"])
def test_every_field_of_a_source_is_needed(field) -> None:
    course = history_course(sources=[SOURCE | {field: " "}])
    assert any(f"empty {field}" in fault for fault in validate_course(course))


def test_a_source_needs_a_safe_web_address() -> None:
    course = history_course(sources=[SOURCE | {"url": "javascript:alert(1)"}])
    assert any("https://" in fault for fault in validate_course(course))


def test_a_template_keeps_its_source_in_every_version() -> None:
    problem = history_course().problems[0]
    problem.settings = [{"town": "Boston"}, {"town": "Salem"}]
    problem.prompt = "Read the letter from {town}. Your goal: explain what they wanted."
    assert fill_problem(problem, 3).source == "town_letter"


# The page.


def test_the_page_gets_the_source_with_its_credit(tmp_path) -> None:
    path = tmp_path / "course.json"
    path.write_text(history_course().model_dump_json(), encoding="utf-8")
    client = TestClient(create_app(path, tmp_path / "practice.db", data_folder=no_others(tmp_path)))
    sent = client.get("/api/problems/the_boycott").json()
    assert sent["source"]["text"] == SOURCE["text"]
    assert sent["source"]["credit"] == "A test archive"
    assert sent["source"]["url"] == SOURCE["url"]


def test_a_problem_without_a_source_sends_none(tmp_path) -> None:
    course = history_course(source_based=False, problems=[letter_problem(source=None)])
    path = tmp_path / "course.json"
    path.write_text(course.model_dump_json(), encoding="utf-8")
    client = TestClient(create_app(path, tmp_path / "practice.db", data_folder=no_others(tmp_path)))
    assert client.get("/api/problems/the_boycott").json()["source"] is None


# What each AI call sees.


def idea_reply(source: str) -> dict:
    return {
        "title": "Who wrote it and why",
        "setting": "a town meeting",
        "asks": "the writers' purpose",
        "skills": ["protest"],
        "difficulty": 1,
        "twist": "a source's purpose",
        "source": source,
    }


def test_the_brainstorm_sees_the_sources_and_names_one() -> None:
    course = history_course()
    ai = FakeAI(
        {
            "ideas": [
                {
                    "ideas": [
                        idea_reply("town_letter"),
                        idea_reply("") | {"title": "No source"},
                        idea_reply("made_up") | {"title": "Invented source"},
                    ]
                }
            ]
        }
    )
    kept = brainstorm(ai, course, lesson(course))
    assert [idea.title for idea in kept] == ["Who wrote it and why"]
    assert "We will buy no goods" in ai.calls[0][1]
    source = ai.schemas[0]["properties"]["ideas"]["items"]["properties"]["source"]
    assert source["enum"] == ["", "town_letter"]
    assert_strict(ideas_schema(["protest"], ["town_letter"]))


def test_a_course_without_sources_has_no_source_field() -> None:
    schema = ideas_schema(["protest"])
    assert "source" not in schema["properties"]["ideas"]["items"]["properties"]


def letter_reply() -> dict:
    from practice_engine.generate import problem_to_reply

    return problem_to_reply(history_course().problems[0]) | {"title": "Who wrote it and why"}


def test_the_writer_gets_the_source_and_code_sets_it_on_the_problem() -> None:
    course = history_course(problems=[])
    idea = Idea.model_validate(idea_reply("town_letter"))
    ai = FakeAI({"write": [letter_reply()]})
    problem = write_problem(ai, course, lesson(course), idea, set())
    assert problem.source == "town_letter"
    user = ai.calls[0][1]
    assert "We will buy no goods" in user and "never rewrite it" in user
    assert SOURCE["url"] not in user  # the writer needs the words, not the address
    kinds = ai.schemas[0]["properties"]["steps"]["items"]["properties"]["kind"]["enum"]
    assert kinds == ["choice", "order"]


def test_the_solver_and_the_reviewer_read_the_source() -> None:
    course = history_course()
    problem = course.problems[0]
    problem.generated = True
    view = student_view(problem, course.sources[0])
    assert view["source"]["text"] == SOURCE["text"] and "url" not in view["source"]

    def solve(user: str) -> dict:
        if "We will buy no goods" not in user:  # without the source, it guesses wrong
            return {"steps": [{"work": "", "answer": "Pay the tax"}, {"work": "", "answer": []}]}
        return {"steps": RIGHT}

    def review(user: str) -> dict:
        assert "We will buy no goods" in user and "A test archive" in user
        return {"scores": dict.fromkeys(RUBRIC, 5), "notes": dict.fromkeys(RUBRIC, "")}

    others = course.model_copy(update={"problems": []})
    faults = check_problem(
        FakeAI({"solve": solve, "review": review}), others, lesson(course), problem, []
    )
    assert faults == []


RIGHT = [
    {"work": "", "answer": "Stop buying the goods"},
    {"work": "", "answer": ["A tax is passed", "The town meets", "The boycott starts"]},
]


def test_a_quotation_must_be_word_for_word_in_the_source() -> None:
    course = history_course()
    problem = course.problems[0]
    source = course.sources[0]
    problem.steps[0].prompt = 'The writers say "we will buy no goods from the ships". Why?'
    problem.steps[0].hint = 'Think about "So say we all."'
    assert quote_faults(problem, source) == []
    problem.steps[
        0
    ].explanation = 'They wrote "we refuse every tax on tea", so they wanted it gone.'
    faults = quote_faults(problem, source)
    assert len(faults) == 1 and "we refuse every tax on tea" in faults[0]


def test_a_quotation_may_skip_words_with_an_ellipsis() -> None:
    course = history_course()
    problem = course.problems[0]
    problem.prompt = 'They wrote "We will buy no goods ... until the tax is gone." Your goal: why?'
    assert quote_faults(problem, course.sources[0]) == []
    problem.prompt = 'They wrote "We will buy no goods ... until the king is gone." Your goal: why?'
    assert quote_faults(problem, course.sources[0]) != []


def test_a_quote_inside_a_quote_and_the_sources_title_are_fine() -> None:
    course = history_course()
    problem, source = course.problems[0], course.sources[0]
    problem.prompt = f'Read "{source.title}". It says "we ‘will buy no goods’ from the ships".'
    assert quote_faults(problem, source) == []
    problem.prompt = "It says \"we 'will buy no goods' from the ships\"."
    assert quote_faults(problem, source) == []


def test_a_cut_word_a_title_or_single_quotes_cannot_misquote() -> None:
    course = history_course()
    problem, source = course.problems[0], course.sources[0]
    problem.prompt = 'They wrote "we will buy no good" from the ships.'  # "goods" cut short
    assert len(quote_faults(problem, source)) == 1
    problem.prompt = "They wrote 'we will buy no tea at all' and left."
    assert len(quote_faults(problem, source)) == 1
    problem.prompt = "The writers' plan: they wrote ‘we will sell no tea ever’."
    assert len(quote_faults(problem, source)) == 1
    problem.prompt = "The town's letter, and the writers' plan, in their own words."
    problem.title = '"We will never pay any tax"'
    assert len(quote_faults(problem, source)) == 1


def test_short_quotes_and_problems_without_a_source_are_not_checked() -> None:
    course = history_course()
    problem = course.problems[0]
    problem.prompt = 'What is "the tax"? Your goal: say "what they did not want at all".'
    assert quote_faults(problem, None) == []
    assert len(quote_faults(problem, course.sources[0])) == 1  # only the long one


def test_a_problem_answerable_without_its_source_is_a_fault() -> None:
    course = history_course()
    ai = FakeAI({"solve": lambda user: {"steps": RIGHT}})
    faults = source_needed_faults(ai, course.problems[0], course.sources[0])
    assert len(faults) == 1 and "never saw the source" in faults[0]
    assert len(ai.calls) == NO_SOURCE_TRIES
    assert all("We will buy no goods" not in user for _, user in ai.calls)


def test_a_problem_where_half_the_steps_need_the_source_passes() -> None:
    course = history_course()
    half = [RIGHT[0], {"work": "", "answer": []}]
    ai = FakeAI({"solve": lambda user: {"steps": half}})
    assert source_needed_faults(ai, course.problems[0], course.sources[0]) == []


def test_a_lucky_guess_once_is_not_counted() -> None:
    course = history_course()
    replies = [{"steps": RIGHT}, {"steps": [{"work": "", "answer": "Pay the tax"}, RIGHT[1]]}]
    ai = FakeAI({"solve": replies})
    assert source_needed_faults(ai, course.problems[0], course.sources[0]) == []


def test_saved_json_keeps_the_source() -> None:
    data = json.loads(history_course().model_dump_json())
    assert data["problems"][0]["source"] == "town_letter"
    assert data["sources"][0]["credit"] == "A test archive"


def test_the_us_history_sources_are_sound_and_short() -> None:
    from plain_course import REAL_COURSE

    path = REAL_COURSE.parents[1] / "ap-us-history-period-3" / "sources.json"
    items = json.loads(path.read_text(encoding="utf-8"))
    course = history_course(sources=items, problems=[], source_based=False)
    assert validate_course(course, growing=True) == []
    for item in items:
        assert item["url"].startswith("https://avalon.law.yale.edu/"), item["id"]
        assert 40 <= len(item["text"].split()) <= 150, item["id"]


def test_steps_whose_explanations_quote_the_source_need_it_even_if_the_solver_knows_it() -> None:
    course = history_course()
    problem, source = course.problems[0], course.sources[0]
    for step in problem.steps:
        step.explanation = 'The letter says "We will buy no goods from the ships", so: this.'
    ai = FakeAI({"solve": lambda user: {"steps": RIGHT}})  # it knows every answer
    assert source_needed_faults(ai, problem, source) == []
    assert ai.calls == []  # nothing to ask, nothing spent


def test_a_made_up_quote_in_an_explanation_does_not_count() -> None:
    course = history_course()
    problem, source = course.problems[0], course.sources[0]
    for step in problem.steps:
        step.explanation = 'The letter says "we will never pay the tax", so: this.'
    ai = FakeAI({"solve": lambda user: {"steps": RIGHT}})
    faults = source_needed_faults(ai, problem, source)
    assert len(faults) == 1 and "quote the source's words" in faults[0]


def test_the_us_history_course_has_the_same_sources_as_its_sources_file() -> None:
    from plain_course import REAL_COURSE

    folder = REAL_COURSE.parents[1] / "ap-us-history-period-3"
    course = json.loads((folder / "course.json").read_text(encoding="utf-8"))
    assert course["sources"] == json.loads((folder / "sources.json").read_text(encoding="utf-8"))
