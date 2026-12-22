"""Checks for finding real sources for any lesson (find_sources.py). The archive is a
stand-in and the AI is scripted, so nothing here touches the network or spends money."""

import json
from pathlib import Path

from test_sources import SOURCE, history_course, lesson

from practice_engine.ai import FakeAI
from practice_engine.archive import ArchivePage
from practice_engine.find_sources import MAX_EXCERPT_TRIES, find_sources, main
from practice_engine.models import load_course, validate_course

WORDS = "The people keep their liberty only while they watch those who govern them."
PARAGRAPHS = [
    "February 15, 1791.",
    WORDS + " " + "A free press is their eye, and a free vote is their hand. " * 3,
    "Every citizen owes a share of watchfulness, and no officer can owe it for him. " * 3,
    "Thus ends the letter.",
]


def page(title: str = "A Letter on Liberty", **changes) -> ArchivePage:
    fields = {
        "title": title,
        "author": "Jane Doe",
        "year": 1791,
        "public_domain": True,
        "url": "https://en.wikisource.org/wiki/" + title.replace(" ", "_"),
        "paragraphs": PARAGRAPHS,
    }
    return ArchivePage(**(fields | changes))


class FakeArchive:
    """Pages by title. A search gives `results`, or else the pages whose title starts
    with the search's first word."""

    def __init__(self, *pages: ArchivePage, results: list[str] | None = None) -> None:
        self.pages = {p.title: p for p in pages}
        self.results = results
        self.searches: list[str] = []

    def search(self, query: str, limit: int = 3) -> list[str]:
        self.searches.append(query)
        first = query.split()[0]
        found = (
            self.results
            if self.results is not None
            else [title for title in self.pages if title.startswith(first)]
        )
        return found[:limit]

    def read(self, title: str) -> ArchivePage:
        return self.pages[title]


def suggest(*titles: str, year: int = 1791) -> dict:
    return {
        "documents": [
            {"title": t, "author": "Jane Doe", "year": year, "search": t + " Jane Doe"}
            for t in titles
        ]
    }


def excerpt(
    fits: bool = True, first: int = 2, last: int = 3, start_at="", end_at="", skills=("protest",)
) -> dict:
    return {
        "fits": fits,
        "first": first,
        "last": last,
        "start_at": start_at,
        "end_at": end_at,
        "skills": list(skills),
    }


def empty_course(**changes):
    return history_course(**({"sources": [], "problems": []} | changes))


def test_a_fitting_passage_becomes_a_source_copied_from_the_page() -> None:
    course = empty_course()
    ai = FakeAI({"sources": [suggest("A Letter on Liberty")], "excerpt": [excerpt()]})

    found, notes = find_sources(ai, course, lesson(course), FakeArchive(page()), want=1)

    assert len(found) == 1, notes
    source = found[0]
    assert source.text == PARAGRAPHS[1] + "\n\n" + PARAGRAPHS[2]
    assert (source.title, source.author, source.date) == ("A Letter on Liberty", "Jane Doe", "1791")
    assert source.credit == "Wikisource" and source.url.endswith("A_Letter_on_Liberty")
    assert source.lessons == ["1_1_protest"] and source.id == "a_letter_on_liberty"
    # The AI sees the page's numbered paragraphs, and the lesson it is for.
    excerpt_ask = next(user for role, user in ai.calls if role == "excerpt")
    assert "[2] " + WORDS in excerpt_ask and "1.1 Protest" in excerpt_ask
    # It is told which document was asked for, so it can turn down a different one
    # (real run 2026-12-15: a search for a Byron speech found a Byron poem).
    assert "Asked for: A Letter on Liberty, by Jane Doe (1791)" in excerpt_ask


def test_a_passage_can_start_and_end_inside_paragraphs() -> None:
    course = empty_course()
    cut = excerpt(first=2, last=3, start_at="A free press", end_at="owe it for him.")
    ai = FakeAI({"sources": [suggest("A Letter on Liberty")], "excerpt": [cut]})

    found, _ = find_sources(ai, course, lesson(course), FakeArchive(page()), want=1)

    assert found[0].text.startswith("A free press is their eye")
    assert found[0].text.endswith("no officer can owe it for him.")
    assert found[0].text.count("owe it for him") == 1  # cut at the first, not the last


def test_words_the_page_does_not_have_are_refused() -> None:
    course = empty_course()
    made_up = excerpt(start_at="A free press is their sword")
    ai = FakeAI({"sources": [suggest("A Letter on Liberty")], "excerpt": [made_up]})

    found, notes = find_sources(ai, course, lesson(course), FakeArchive(page()), want=1)

    assert found == [] and any("not on the page" in note for note in notes)


def test_a_page_that_is_not_public_domain_is_never_used() -> None:
    course = empty_course()
    ai = FakeAI({"sources": [suggest("A Letter on Liberty")]})

    found, notes = find_sources(
        ai, course, lesson(course), FakeArchive(page(public_domain=False)), want=1
    )

    assert found == [] and any("public domain" in note for note in notes)
    assert all(role != "excerpt" for role, _ in ai.calls)  # nothing spent on it


def test_a_page_from_before_the_named_year_is_another_document() -> None:
    course = empty_course()
    ai = FakeAI({"sources": [suggest("A Letter on Liberty", year=1845)]})

    found, notes = find_sources(ai, course, lesson(course), FakeArchive(page(year=1791)), want=1)

    assert found == [] and any("1791" in note for note in notes)


def test_a_later_edition_or_translation_is_the_same_document() -> None:
    # Real run 2026-12-15: an 1845 book is on Wikisource as its 1892 English edition.
    course = empty_course()
    ai = FakeAI({"sources": [suggest("A Letter on Liberty", year=1845)], "excerpt": [excerpt()]})

    found, _ = find_sources(ai, course, lesson(course), FakeArchive(page(year=1892)), want=1)

    assert len(found) == 1 and found[0].date == "1845 (this edition 1892)"


def test_too_long_or_too_short_a_passage_is_refused() -> None:
    course = empty_course()
    ai = FakeAI(
        {
            "sources": [suggest("A Letter on Liberty")],
            "excerpt": [excerpt(first=1, last=1), excerpt(first=1, last=12)],
        }
    )
    archive = FakeArchive(
        page(),
        page("Second Letter", paragraphs=PARAGRAPHS * 3),
        results=["A Letter on Liberty", "Second Letter"],
    )

    found, notes = find_sources(ai, course, lesson(course), archive, want=1)

    assert found == [] and sum("words" in note for note in notes) == 2


def test_a_page_the_ai_says_does_not_fit_is_passed_over() -> None:
    course = empty_course()
    ai = FakeAI(
        {
            "sources": [suggest("A Letter on Liberty")],
            "excerpt": [excerpt(fits=False), excerpt()],
        }
    )
    notes_page = "A Letter on Liberty/Notes"
    archive = FakeArchive(page(notes_page), page(), results=[notes_page, "A Letter on Liberty"])

    found, _ = find_sources(ai, course, lesson(course), archive, want=1)

    assert [s.title for s in found] == ["A Letter on Liberty"]


def test_it_stops_once_it_has_enough_and_never_asks_too_often() -> None:
    course = empty_course()
    ai = FakeAI({"sources": [suggest("A", "B", "C")], "excerpt": lambda user: excerpt()})
    archive = FakeArchive(*(page(t + str(n)) for t in "ABC" for n in (1, 2, 3)))
    found, _ = find_sources(ai, course, lesson(course), archive, want=2)
    assert [s.title for s in found] == ["A1", "B1"]

    never = FakeAI({"sources": [suggest("A", "B", "C")], "excerpt": lambda u: excerpt(False)})
    find_sources(never, course, lesson(course), archive, want=2)
    assert sum(role == "excerpt" for role, _ in never.calls) == MAX_EXCERPT_TRIES


def test_the_same_page_is_not_used_twice_and_ids_never_clash() -> None:
    course = empty_course(sources=[SOURCE | {"id": "a_letter_on_liberty"}])
    ai = FakeAI({"sources": [suggest("A Letter on Liberty")], "excerpt": [excerpt()]})

    found, _ = find_sources(ai, course, lesson(course), FakeArchive(page()), want=1)

    assert found[0].id == "a_letter_on_liberty_2"
    course.sources = [*course.sources, *found]
    again = FakeAI({"sources": [suggest("A Letter on Liberty")]})
    assert find_sources(again, course, lesson(course), FakeArchive(page()), want=1)[0] == []


# The command.


def course_folder(tmp_path: Path, **changes) -> Path:
    folder = tmp_path / "test-history"
    folder.mkdir()
    course = empty_course(**changes)
    (folder / "course.json").write_text(course.model_dump_json(), encoding="utf-8")
    return folder


def test_the_command_saves_sources_for_lessons_that_have_none(tmp_path, capsys) -> None:
    folder = course_folder(tmp_path)
    ai = FakeAI({"sources": [suggest("A Letter on Liberty")], "excerpt": [excerpt()]})
    ai.unanswered = 1

    code = main(["test-history"], ai, FakeArchive(page()), tmp_path)

    assert code == 0, capsys.readouterr().out
    course = load_course(folder / "course.json")
    assert [s.id for s in course.sources] == ["a_letter_on_liberty"]
    assert validate_course(course, growing=True) == []
    saved = json.loads((folder / "sources.json").read_text(encoding="utf-8"))
    assert saved == [s.model_dump(mode="json") for s in course.sources]
    shown = capsys.readouterr().out
    assert "1_1_protest: 1 source" in shown
    assert "Spent $0.00, plus 1 request with no reply (cost unknown)." in shown

    # Run again: the lesson has its source now, so nothing is asked.
    quiet = FakeAI({})
    assert main(["test-history"], quiet, FakeArchive(page()), tmp_path) == 0
    assert quiet.calls == []


def test_the_command_says_a_subject_without_sources_needs_none(tmp_path, capsys) -> None:
    course_folder(tmp_path, source_based=False)
    assert main(["test-history"], FakeAI({}), FakeArchive(), tmp_path) == 0
    assert "not built around sources" in capsys.readouterr().out


# Using a lesson's own sources.


def two_lesson_course(**changes):
    """Lesson 1.1 has the town letter; lesson 1.2 has a source of its own."""
    units = [
        {
            "title": "Unit 1",
            "lessons": [
                {"id": "1_1_protest", "title": "1.1 Protest", "skills": ["protest"],
                 "notes": ["Towns protested taxes.", "Boycotts were common."]},
                {"id": "1_2_war", "title": "1.2 War", "skills": ["war"],
                 "notes": ["War came.", "Armies formed."]},
            ],
        }
    ]  # fmt: skip
    skills = [{"id": "protest", "name": "a colonial protest"}, {"id": "war", "name": "the war"}]
    war_source = SOURCE | {
        "id": "war_letter",
        "url": "https://example.org/war",
        "lessons": ["1_2_war"],
    }
    tagged = [SOURCE | {"lessons": ["1_1_protest"]}, war_source]
    return history_course(**({"units": units, "skills": skills, "sources": tagged} | changes))


def test_a_lesson_is_offered_only_its_own_sources_and_untagged_ones() -> None:
    from practice_engine.generate import lesson_sources

    course = two_lesson_course()
    protest, war = course.units[0].lessons
    assert [s.id for s in lesson_sources(course, protest)] == ["town_letter"]
    assert [s.id for s in lesson_sources(course, war)] == ["war_letter"]
    untagged = two_lesson_course(sources=[SOURCE])  # a hand-picked source serves any lesson
    assert [s.id for s in lesson_sources(untagged, war)] == ["town_letter"]


def test_the_brainstorm_sees_only_the_lessons_sources() -> None:
    from practice_engine.generate import brainstorm

    course = two_lesson_course()
    ai = FakeAI({"ideas": [{"ideas": []}]})
    brainstorm(ai, course, course.units[0].lessons[1])
    asked = ai.calls[0][1]
    assert "war_letter" in asked and "town_letter" not in asked
    assert ai.schemas[0]["properties"]["ideas"]["items"]["properties"]["source"]["enum"] == [
        "",
        "war_letter",
    ]


def test_writing_for_a_lesson_with_no_source_is_refused_until_one_is_found(
    tmp_path, capsys
) -> None:
    from practice_engine.generate import main as generate

    course_folder(tmp_path)  # source-based, with no sources
    ai = FakeAI({})
    assert generate(["test-history", "--lesson", "1_1_protest"], ai, tmp_path) == 2
    out = capsys.readouterr().out
    assert "no source" in out and "practice_engine.find_sources" in out
    assert ai.calls == []


def test_live_writing_skips_a_lesson_with_no_source(tmp_path) -> None:
    from practice_engine.live import LiveWriter
    from practice_engine.mastery import new_mastery_state

    course = empty_course()
    ai = FakeAI({})
    live = LiveWriter(course, ai, tmp_path / "p.json", run=lambda job: job(), fresh_enough=5)
    state = new_mastery_state(course, "kiwi")
    assert live.after_pick(lesson(course), state, seen=set()) is False
    assert ai.calls == []


def test_a_chapter_is_titled_by_its_own_name() -> None:
    course = empty_course()
    chapter = "Collected Works (1898)/Volume 1/A Letter on Liberty"
    ai = FakeAI({"sources": [suggest("Collected")], "excerpt": [excerpt()]})

    found, _ = find_sources(ai, course, lesson(course), FakeArchive(page(chapter)), want=1)

    assert found[0].title == "A Letter on Liberty" and found[0].id == "a_letter_on_liberty"


def test_a_passage_cannot_end_inside_a_sentence() -> None:
    # "Mr." ends with a full stop but not a sentence.
    words = "Liberty is kept by law and lost by neglect, wrote Mr. Smith to the town. " * 5
    course = empty_course()
    ai = FakeAI(
        {
            "sources": [suggest("A Letter")],
            "excerpt": [excerpt(first=1, last=1, end_at="wrote Mr.")],
        }
    )

    found, notes = find_sources(
        ai, course, lesson(course), FakeArchive(page(paragraphs=[words])), want=1
    )

    assert found == [] and any("sentence" in note for note in notes)


def test_a_closing_quote_mark_stays_with_its_sentence() -> None:
    words = 'The crowd cried, "No taxation without our own consent." ' + "They marched on. " * 12
    course = empty_course()
    reply = excerpt(first=1, last=1, end_at="our own consent.")
    ai = FakeAI({"sources": [suggest("A Letter")], "excerpt": [reply]})
    longer = page(paragraphs=["The town met. " * 15 + words])

    found, _ = find_sources(ai, course, lesson(course), FakeArchive(longer), want=1)

    assert found[0].text.endswith('our own consent."')


def test_sources_found_before_the_money_ran_out_are_kept(tmp_path, capsys) -> None:
    from practice_engine.ai import BudgetExceeded

    folder = course_folder(tmp_path)
    archive = FakeArchive(page("A Letter"), page("B Letter", url="https://example.org/b"))
    replies = [excerpt()]

    def excerpt_or_stop(user: str) -> dict:
        if replies:
            return replies.pop()
        raise BudgetExceeded("The budget of $0.01 is used up.")

    ai = FakeAI({"sources": [suggest("A Letter", "B Letter")], "excerpt": excerpt_or_stop})
    assert main(["test-history", "--per-lesson", "2"], ai, archive, tmp_path) == 0

    saved = json.loads((folder / "sources.json").read_text(encoding="utf-8"))
    assert [s["title"] for s in saved] == ["A Letter"]
    assert "budget" in capsys.readouterr().out


# Matching a passage to the lesson's skills (real run 2026-12-15: a passage on factory
# towns, found for a lesson on factory work, gave problems the reviewer turned down).


def test_a_source_records_the_lesson_skills_its_passage_suits() -> None:
    course = empty_course()
    ai = FakeAI({"sources": [suggest("A Letter")], "excerpt": [excerpt()]})

    found, _ = find_sources(ai, course, lesson(course), FakeArchive(page()), want=1)

    assert found[0].skills == ["protest"]
    schema = ai.schemas[1]["properties"]["skills"]["items"]
    assert schema["enum"] == ["protest"]  # only the lesson's own skills


def test_a_passage_that_suits_none_of_the_lessons_skills_is_passed_over() -> None:
    course = empty_course()
    ai = FakeAI({"sources": [suggest("A Letter")], "excerpt": [excerpt(skills=())]})

    found, notes = find_sources(ai, course, lesson(course), FakeArchive(page()), want=1)

    assert found == [] and any("skills" in note for note in notes)


def test_the_picker_hears_which_skills_still_need_a_source() -> None:
    course = two_lesson_course(sources=[SOURCE | {"lessons": ["1_2_war"], "skills": ["war"]}])
    war = course.units[0].lessons[1]
    war.skills = ["war", "protest"]
    ai = FakeAI({"sources": [suggest("A Letter")], "excerpt": [excerpt(skills=("protest",))]})

    find_sources(ai, course, war, FakeArchive(page()), want=1)

    asked = next(user for role, user in ai.calls if role == "excerpt")
    assert "No source yet for: a colonial protest" in asked


def test_an_idea_claims_only_the_lesson_skills_its_source_suits() -> None:
    from practice_engine.generate import brainstorm

    course = two_lesson_course(sources=[SOURCE | {"lessons": ["1_2_war"], "skills": ["war"]}])
    war = course.units[0].lessons[1]
    war.skills = ["war", "protest"]
    idea = {"setting": "s", "asks": "a", "difficulty": 1, "twist": "t", "source": "town_letter"}
    ai = FakeAI(
        {
            "ideas": [
                {
                    "ideas": [
                        idea | {"title": "Both", "skills": ["war", "protest"]},
                        idea | {"title": "Only protest", "skills": ["protest"]},
                    ]
                }
            ]
        }
    )

    kept = brainstorm(ai, course, war)

    assert [(i.title, i.skills) for i in kept] == [("Both", ["war"])]
    assert "suits: the war" in ai.calls[0][1]


def test_a_source_suiting_a_skill_the_course_lacks_is_a_fault() -> None:
    course = empty_course(sources=[SOURCE | {"skills": ["flying"]}])
    assert any("flying" in fault for fault in validate_course(course))


# Telling the document asked for from other pages (real run 2026-12-15, Chartism: the
# searches found a 1918 history, encyclopedia entries and biographies, and missed
# Byron's "Song for the Luddites", which a search by its title finds).


def test_a_later_work_with_another_title_is_not_a_later_edition() -> None:
    course = empty_course()
    history = page("The Chartist Movement/Chapter 4", year=1918, author="Mark Hovell")
    ai = FakeAI({"sources": [suggest("The People's Charter", year=1838)], "excerpt": [excerpt()]})

    archive = FakeArchive(history, results=[history.title])
    found, notes = find_sources(ai, course, lesson(course), archive, want=1)

    assert found == [] and any("later work" in note for note in notes)
    assert [role for role, _ in ai.calls] == ["sources"]  # nothing spent on it


def test_encyclopedias_and_biographies_are_passed_over_unread() -> None:
    course = empty_course()
    titles = [
        "Dictionary of National Biography, 1885-1900/Doe, Jane",
        "1911 Encyclopædia Britannica/Liberty",
        "A Letter on Liberty/Index",
    ]
    ai = FakeAI({"sources": [suggest("A Letter on Liberty")], "excerpt": [excerpt()]})

    archive = FakeArchive(*(page(t) for t in titles), results=titles)
    found, notes = find_sources(ai, course, lesson(course), archive, want=1)

    assert found == [] and sum("reference" in note for note in notes) == 3
    assert [role for role, _ in ai.calls] == ["sources"]


def test_a_page_by_another_author_is_another_document() -> None:
    course = empty_course()
    ai = FakeAI({"sources": [suggest("A Letter on Liberty")], "excerpt": [excerpt()]})

    archive = FakeArchive(page(author="John Roe"))
    found, notes = find_sources(ai, course, lesson(course), archive, want=1)

    assert found == [] and any("John Roe" in note for note in notes)


def test_a_search_by_title_and_author_finds_what_the_phrase_misses() -> None:
    course = empty_course()
    named = {"title": "A Letter on Liberty", "author": "Jane Doe", "year": 1791}
    reply = {"documents": [named | {"search": "Liberty watchfulness citizen"}]}
    ai = FakeAI({"sources": [reply], "excerpt": [excerpt()]})

    archive = FakeArchive(page())  # "Liberty ..." finds nothing; "A Letter ..." finds it
    found, _ = find_sources(ai, course, lesson(course), archive, want=1)

    assert len(found) == 1
    assert archive.searches == ["Liberty watchfulness citizen", "A Letter on Liberty Jane Doe"]


def test_a_page_titled_like_the_document_is_read_first() -> None:
    course = empty_course()
    titles = ["Collected Essays/Preface", "A Letter on Liberty"]
    ai = FakeAI({"sources": [suggest("A Letter on Liberty")], "excerpt": [excerpt()]})

    archive = FakeArchive(*(page(t) for t in titles), results=titles)
    found, _ = find_sources(ai, course, lesson(course), archive, want=1)

    assert found[0].title == "A Letter on Liberty"
    assert sum(role == "excerpt" for role, _ in ai.calls) == 1


def test_a_numbered_chapter_keeps_its_books_name() -> None:
    from practice_engine.find_sources import _short_title

    assert _short_title("Big Book/Volume 4/Chapter 16") == "Big Book, Chapter 16"
    assert _short_title("Big Book/7") == "Big Book, 7"
    assert _short_title("Big Book/Canto XII") == "Big Book, Canto XII"
    assert _short_title("Works/Poetry/Volume 1/The Waltz") == "The Waltz"


# Found in review, 2026-12-15.


def test_writing_for_a_skill_no_source_suits_costs_nothing() -> None:
    from practice_engine.generate import brainstorm

    course = two_lesson_course(sources=[SOURCE | {"lessons": ["1_2_war"], "skills": ["war"]}])
    war = course.units[0].lessons[1]
    war.skills = ["war", "protest"]
    ai = FakeAI({})

    assert brainstorm(ai, course, war, focus="protest") == []
    assert ai.calls == []


def test_a_general_skill_is_never_taken_off_an_idea() -> None:
    from practice_engine.generate import brainstorm

    course = two_lesson_course(sources=[SOURCE | {"lessons": ["1_2_war"], "skills": ["war"]}])
    course.skills.append(course.skills[0].model_copy(update={"id": "evidence", "general": True}))
    war = course.units[0].lessons[1]
    war.skills = ["war", "evidence"]
    idea = {"title": "T", "setting": "s", "asks": "a", "difficulty": 1, "twist": "t"}
    reply = {"ideas": [idea | {"source": "town_letter", "skills": ["war", "evidence"]}]}

    kept = brainstorm(FakeAI({"ideas": [reply]}), course, war)

    assert kept[0].skills == ["war", "evidence"]


def test_real_documents_are_not_taken_for_reference_pages() -> None:
    from practice_engine.find_sources import _REFERENCE

    for title in ("The Autobiography of Benjamin Franklin", "Biographia Literaria", "Cyclops"):
        assert not _REFERENCE.search(title), title
    assert _REFERENCE.search("Dictionary of National Biography, 1885-1900/Peel, Robert")


def test_authors_match_across_accents_bodies_and_unsigned_works() -> None:
    from practice_engine.find_sources import _why_not_page

    def why(named: str, on_page: str) -> str:
        document = {"title": "A Letter on Liberty", "author": named, "year": 1791}
        return _why_not_page(page(author=on_page), document, set())

    assert why("Simon Bolivar", "Simón Bolívar") == ""
    assert why("Seneca Falls Convention", "Elizabeth Cady Stanton") == ""
    assert why("Anonymous", "Thomas Paine") == ""
    assert "John Roe" in why("Jane Doe", "John Roe")


def test_a_letter_printed_later_in_its_authors_collected_works_is_kept() -> None:
    from practice_engine.find_sources import _why_not_page

    document = {
        "title": "Letter to the Danbury Baptists",
        "author": "Thomas Jefferson",
        "year": 1802,
    }
    collected = page(
        "Writings/To the Danbury Baptist Association", author="Thomas Jefferson", year=1896
    )
    assert _why_not_page(collected, document, set()) == ""
    history = page("The Chartist Movement/Chapter 4", author="Mark Hovell", year=1918)
    assert "later work" in _why_not_page(history, document, set())


def test_a_word_that_looks_like_a_roman_numeral_is_a_title() -> None:
    from practice_engine.find_sources import _short_title

    assert _short_title("Essays/Civil") == "Civil"
    assert _short_title("Big Book/VII") == "Big Book, VII"
    assert _short_title("Big Book/chapter ix") == "Big Book, chapter ix"
