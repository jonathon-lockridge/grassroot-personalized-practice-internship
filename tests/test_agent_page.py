"""Checks for what an AI student is shown (step T7k): the page as it is at that moment,
and nothing it has not earned yet (no later step, no hint before a miss, no answer or
reason before a step is finished)."""

from pathlib import Path

import pytest
from ai_fakes import assert_strict

import practice_engine
from practice_engine.agent_page import (
    Done,
    Miss,
    given_from,
    leaves_something_out,
    page_text,
    reply_schema,
    skim_text,
    whole_problem,
    words_before_answering,
)

VIEW = {
    "id": "p",
    "title": "TITLE",
    "prompt": "FIRST SENTENCE. MIDDLE ONE. Your goal: LAST SENTENCE.",
    "difficulty": 3,
    "variant": 7,
    "generated": True,
    "started_at": "2026-12-22T10:00:00+00:00",
    "graph": {"x_label": "x (m)", "y_label": "F (N)", "points": [[0, 0], [2.0, 4.5]]},
    "picture": None,
    "source": {
        "id": "letter",
        "title": "A LETTER",
        "author": "AN AUTHOR",
        "date": "1770",
        "text": "We will buy no goods.",
        "credit": "AN ARCHIVE",
        "url": "https://example.org/letter",
        "skills": ["SECRET-SKILL"],
        "lessons": ["SECRET-LESSON"],
    },
    "steps": [
        {
            "position": 1,
            "prompt": "QUESTION-1",
            "kind": "choice",
            "hint": "HINT-1",
            "skill_name": "SKILL-1",
            "options": ["red", "green", "blue"],
        },
        {
            "position": 2,
            "prompt": "QUESTION-2",
            "kind": "number",
            "hint": "HINT-2",
            "skill_name": "SKILL-2",
            "rounding": "ROUNDING-2",
        },
        {
            "position": 3,
            "prompt": "QUESTION-3",
            "kind": "order",
            "hint": "HINT-3",
            "skill_name": "SKILL-3",
            "items": ["c", "a", "b"],
        },
        {
            "position": 4,
            "prompt": "QUESTION-4",
            "kind": "expression",
            "hint": "HINT-4",
            "skill_name": "SKILL-4",
            "symbols": ["m", "theta"],
        },
    ],
}
FINISHED = [Done("first", "green", "WHY-1"), Done("shown", "42", "WHY-2")]


def test_a_new_step_shows_no_hint_no_later_step_and_no_reason() -> None:
    page = page_text(VIEW, 0, [])
    assert "FIRST SENTENCE" in page and "QUESTION-1" in page and "SKILL-1" in page
    assert "We will buy no goods." in page and "AN AUTHOR, A LETTER (1770)" in page
    assert "straight lines through (0, 0), (2, 4.5)" in page
    for hidden in ("HINT", "QUESTION-2", "QUESTION-3", "SKILL-2", "WHY", "SECRET", "difficulty"):
        assert hidden not in page, hidden
    assert "Step 1 of 4" in page  # the page says how many steps there are


def test_finished_steps_show_their_answer_and_reason_like_the_page() -> None:
    page = page_text(VIEW, 2, FINISHED)
    assert "Right first try" in page and "Answer: green" in page and "Why: WHY-1" in page
    assert "Answer shown" in page and "Answer: 42" in page and "WHY-2" in page
    assert "QUESTION-3" in page and "QUESTION-4" not in page and "HINT" not in page


def test_how_to_round_shows_beside_the_number_box_and_only_there() -> None:
    page = page_text(VIEW, 1, FINISHED[:1])
    assert "[type a number] Just the number, no units. ROUNDING-2" in page
    assert "ROUNDING-2" not in page_text(VIEW, 0, [])
    exact = VIEW | {"steps": [s | {"rounding": None} for s in VIEW["steps"]]}
    assert page_text(exact, 1, FINISHED[:1]).endswith("(a button)")
    assert "None" not in page_text(exact, 1, FINISHED[:1])


def test_only_a_miss_brings_the_feedback_and_this_steps_hint() -> None:
    page = page_text(VIEW, 0, [], Miss("red", "RED IS WRONG BECAUSE"))
    assert "Not quite. RED IS WRONG BECAUSE" in page and "Hint: HINT-1" in page
    assert "red (your first try)" in page and "HINT-2" not in page
    typed = page_text(VIEW, 1, FINISHED[:1], Miss("41", None))
    assert "You typed 41." in typed and "Read the hint below" in typed and "HINT-2" in typed


def test_the_same_moment_without_the_hint_says_nothing_of_a_hint() -> None:
    page = page_text(VIEW, 1, FINISHED[:1], Miss("41", None), hint=False)
    assert "You typed 41." in page and "hint" not in page.casefold()


@pytest.mark.parametrize("index", range(4))
def test_no_page_ever_holds_something_not_earned(index) -> None:
    done = [Done("first", "x", f"WHY-{n}") for n in range(1, index + 1)]
    for page in (page_text(VIEW, index, done), skim_text(VIEW, index, done)):
        assert "HINT" not in page
        for later in range(index + 2, 5):
            assert f"QUESTION-{later}" not in page and f"SKILL-{later}" not in page
        assert f"WHY-{index + 1}" not in page
    with pytest.raises(ValueError):
        page_text(VIEW, index + 1, done)  # a step can't be reached before the ones above it


def test_a_student_who_skims_is_not_sent_what_they_skip() -> None:
    page = skim_text(VIEW, 0, [])
    assert "Your goal: LAST SENTENCE." in page and "QUESTION-1" in page and "red" in page
    assert "FIRST SENTENCE" not in page and "We will buy no goods" not in page


def test_the_tester_sees_every_question_but_no_hint_or_answer() -> None:
    page = whole_problem(VIEW)
    assert all(f"QUESTION-{n}" in page for n in range(1, 5))
    assert "HINT" not in page and "WHY" not in page


def test_words_to_read_before_the_first_answer_are_counted() -> None:
    assert words_before_answering(VIEW) == len(page_text(VIEW, 0, []).split())


# Answers are picked by letter, so a slip in copying a long option is never a wrong answer.


def test_a_letter_is_the_option_and_the_first_pick_is_taken_away() -> None:
    step = VIEW["steps"][0]
    assert given_from(step, "B") == "green"
    assert reply_schema(step)["properties"]["answer"]["enum"] == ["A", "B", "C"]
    second = reply_schema(step, missed="red", second=True)
    assert second["properties"]["answer"]["enum"] == ["B", "C"]
    assert "changed_by" in second["properties"]
    assert given_from(step, "Z") is None


def test_an_order_is_given_as_the_items_letters() -> None:
    step = VIEW["steps"][2]
    assert given_from(step, ["B", "C", "A"]) == ["a", "b", "c"]
    assert given_from(step, ["B", "B", "A"]) is None  # not every item once
    assert given_from(step, "B") is None


def test_typed_answers_are_kept_as_typed() -> None:
    assert given_from(VIEW["steps"][1], " 5.4 J ") == "5.4 J"
    assert given_from(VIEW["steps"][3], "") is None


@pytest.mark.parametrize("index", range(4))
def test_every_reply_shape_fits_the_strict_rules(index) -> None:
    assert_strict(reply_schema(VIEW["steps"][index]))
    assert_strict(reply_schema(VIEW["steps"][index], missed="red", second=True))


def test_a_student_who_skims_still_sees_the_picture_and_the_answers_above() -> None:
    picture = {"title": "A LEAF", "author": "A PAINTER", "date": "", "alt": "SECRET ALT"}
    page = skim_text(VIEW | {"picture": picture}, 2, FINISHED)
    assert "The picture (attached): A LEAF · A PAINTER" in page and "SECRET ALT" not in page
    assert "Step 1. Answer: green" in page and "Step 2. Answer: 42" in page
    assert "WHY-1" not in page and "QUESTION-1" not in page  # skipped


def test_code_can_tell_when_there_is_nothing_to_skim_over() -> None:
    assert not leaves_something_out("A 2 kg cart. Find its speed.", has_source=False)
    assert leaves_something_out("A cart. It weighs 2 kg. Find its speed.", has_source=False)
    assert leaves_something_out("Read it.", has_source=True)


def test_the_page_is_in_the_real_pages_order() -> None:
    """The source and the picture come before the problem's text, then the graph."""
    page_html = Path(practice_engine.__file__).parent / "page" / "index.html"
    html = page_html.read_text(encoding="utf-8")
    ids = ("problem-title", "problem-source", "problem-picture", "problem-prompt", "problem-graph")
    places = [html.index(f'id="{name}"') for name in ids]
    picture = {"title": "A LEAF", "author": "", "date": ""}
    page = page_text(VIEW | {"picture": picture}, 0, [])
    shown = ("TITLE", "We will buy no goods.", "A LEAF", "FIRST SENTENCE", "straight lines")
    assert places == sorted(places)
    assert [page.index(text) for text in shown] == sorted(page.index(text) for text in shown)


def test_the_hint_button_is_there_until_the_hint_is() -> None:
    assert "[Show hint]" in page_text(VIEW, 0, [])
    assert "[Show hint]" not in page_text(VIEW, 0, [], Miss("red", None))
