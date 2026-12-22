"""Checks for writing problems live, one problem ahead of the student (step T7g).

A scripted AI plays every role, and the writing runs right away instead of in the
background, so each test knows when it is done. No test reaches the real service.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from ai_fakes import real_course, real_problem, right_answers, work_lesson
from fastapi.testclient import TestClient
from plain_course import COURSE
from test_api import no_others

from practice_engine import live as live_module
from practice_engine.ai import AIUnavailable, BudgetExceeded, FakeAI
from practice_engine.api import create_app
from practice_engine.generate import problem_from_reply, problem_to_reply
from practice_engine.live import MAX_FAILED_JOBS, LiveWriter, load_generated, target_for
from practice_engine.mastery import new_mastery_state
from practice_engine.prompts import RUBRIC

NEW_TITLE = "Shoving a crate across a dock"
NEW_ID = "shoving_a_crate_across_a_dock"


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 13, 10, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=30)
        return self.now


def new_reply() -> dict:
    reply = problem_to_reply(real_problem("push_cart"))
    reply["title"] = NEW_TITLE
    return reply


def scripted_ai(**overrides) -> FakeAI:
    """An AI that writes one good problem per request: one idea, the push_cart
    problem under a new title, a solver that agrees, a reviewer that passes it."""
    problem = problem_from_reply(new_reply(), NEW_ID)
    script = {
        "ideas": lambda user: {
            "ideas": [
                {
                    "title": NEW_TITLE,
                    "setting": "a loading dock",
                    "asks": "the crate's final speed",
                    "skills": ["work_constant_force"],
                    "difficulty": 1,
                    "twist": "a real situation",
                }
            ]
        },
        "write": lambda user: new_reply(),
        "solve": lambda user: {"steps": right_answers(problem, user)},
        "review": lambda user: {
            "scores": dict.fromkeys(RUBRIC, 5),
            "notes": dict.fromkeys(RUBRIC, ""),
        },
    }
    script.update(overrides)
    return FakeAI(script)


def writer(tmp_path: Path, ai, fresh_enough: int = 100, run=None, **extra) -> LiveWriter:
    """A writer that runs each job right away. `fresh_enough` is set high, so the
    real course, which has plenty of problems, still gets a new one written."""
    return LiveWriter(
        real_course(),
        ai,
        tmp_path / "generated" / "problems.json",
        run=run or (lambda job: job()),
        fresh_enough=fresh_enough,
        **extra,
    )


def app_client(tmp_path: Path, ai=None) -> TestClient:
    """The web app; with `ai`, it writes problems ahead, each job run right away."""
    return TestClient(
        create_app(
            COURSE,
            tmp_path / "practice.db",
            clock=Clock(),
            ai=ai,
            generated_path=tmp_path / "generated" / "problems.json",
            data_folder=no_others(tmp_path),
            live_options={"run": lambda job: job(), "fresh_enough": 100},
        )
    )


# Choosing what to write.


def test_the_target_is_the_lesson_skill_the_student_knows_least() -> None:
    course = real_course()
    state = new_mastery_state(course, "kiwi")
    state.mastery["work_constant_force"] = 0.9
    state.mastery["work_variable_force"] = 0.2
    state.mastery["work_energy_theorem"] = 0.5

    skill, difficulty = target_for(work_lesson(), state)

    assert skill == "work_variable_force" and difficulty == 1


def test_a_skill_known_well_gets_a_harder_problem() -> None:
    course = real_course()
    state = new_mastery_state(course, "kiwi")
    for skill in work_lesson().skills:
        state.mastery[skill] = 0.8

    assert target_for(work_lesson(), state)[1] == 3


# Writing one problem ahead.


def test_a_problem_written_ahead_joins_the_course_and_is_saved(tmp_path) -> None:
    added = []
    live = writer(tmp_path, scripted_ai(), on_new=added.append)

    live.after_pick(work_lesson(), new_mastery_state(live.course, "kiwi"), seen=set())

    assert [p.id for p in added] == [NEW_ID] and added[0].generated
    assert NEW_ID in {p.id for p in live.course.problems}
    saved = json.loads((tmp_path / "generated" / "problems.json").read_text())
    assert [p["id"] for p in saved] == [NEW_ID]
    report = (tmp_path / "generated" / "report.jsonl").read_text().splitlines()
    assert json.loads(report[0])["status"] == "passed"
    assert live.status()["written"] == 1


def test_the_writer_is_told_the_target_skill_and_the_titles_to_avoid(tmp_path) -> None:
    ai = scripted_ai()
    live = writer(tmp_path, ai)

    live.after_pick(work_lesson(), new_mastery_state(live.course, "kiwi"), seen=set())

    ideas_request = next(user for role, user in ai.calls if role == "ideas")
    assert "work_constant_force" in ideas_request.split("Every idea must practice")[1]
    assert "Pushing a cart" in ideas_request  # an existing title, not to be repeated


def test_nothing_is_written_while_enough_fresh_problems_are_left(tmp_path) -> None:
    ai = scripted_ai()
    live = writer(tmp_path, ai, fresh_enough=2)

    live.after_pick(work_lesson(), new_mastery_state(live.course, "kiwi"), seen=set())

    assert ai.calls == []


def test_a_problem_is_written_once_the_fresh_ones_are_used_up(tmp_path) -> None:
    ai = scripted_ai()
    live = writer(tmp_path, ai, fresh_enough=2)
    on_skill = {
        p.id for p in live.course.problems if any(s.skill == "work_constant_force" for s in p.steps)
    }

    live.after_pick(work_lesson(), new_mastery_state(live.course, "kiwi"), seen=on_skill)

    assert live.status()["written"] == 1


def test_the_same_request_is_not_written_twice_at_once(tmp_path) -> None:
    jobs = []
    ai = scripted_ai()
    live = writer(tmp_path, ai, run=jobs.append)
    state = new_mastery_state(live.course, "kiwi")

    live.after_pick(work_lesson(), state, seen=set())
    live.after_pick(work_lesson(), state, seen=set())

    assert len(jobs) == 1
    jobs[0]()
    live.after_pick(work_lesson(), state, seen=set())
    assert len(jobs) == 2  # once the first is done, a new one may start


def test_a_dropped_problem_is_reported_and_not_added(tmp_path) -> None:
    bad = {"scores": dict.fromkeys(RUBRIC, 5) | {"clear": 1}, "notes": {"clear": "Vague."}}
    live = writer(tmp_path, scripted_ai(review=lambda user: bad))

    live.after_pick(work_lesson(), new_mastery_state(live.course, "kiwi"), seen=set())

    assert NEW_ID not in {p.id for p in live.course.problems}
    assert live.status()["dropped"] == 1
    report = (tmp_path / "generated" / "report.jsonl").read_text().splitlines()
    assert json.loads(report[0])["status"] == "dropped"


def test_running_out_of_budget_stops_writing_but_not_practice(tmp_path) -> None:
    def broke(user: str) -> dict:
        raise BudgetExceeded("The spending budget of $1.00 is used up.")

    ai = scripted_ai(ideas=broke)
    live = writer(tmp_path, ai)
    state = new_mastery_state(live.course, "kiwi")

    live.after_pick(work_lesson(), state, seen=set())
    live.after_pick(work_lesson(), state, seen=set())

    status = live.status()
    assert status["on"] is False and "budget" in status["stopped_because"]
    assert len(ai.calls) == 1  # stopped: no more calls


def test_a_broken_list_of_abilities_stops_writing_before_any_ai_call(tmp_path, monkeypatch) -> None:
    def broken() -> frozenset[str]:
        raise ValueError("abilities.json is not valid JSON: Expecting value at line 1.")

    monkeypatch.setattr(live_module, "ability_ids", broken)
    ai = scripted_ai()
    live = writer(tmp_path, ai)
    state = new_mastery_state(live.course, "kiwi")

    live.after_pick(work_lesson(), state, seen=set())
    live.after_pick(work_lesson(), state, seen=set())

    status = live.status()
    assert status["on"] is False and "abilities" in status["stopped_because"]
    assert status["writing_now"] == 0
    assert ai.calls == []


def test_a_service_outage_skips_one_problem_and_tries_again_later(tmp_path) -> None:
    replies = iter([AIUnavailable("OpenAI could not be reached, 4 times in a row.")])

    def flaky(user: str) -> dict:
        error = next(replies, None)
        if error:
            raise error
        return scripted_ai().replies["ideas"](user)

    live = writer(tmp_path, scripted_ai(ideas=flaky))
    state = new_mastery_state(live.course, "kiwi")

    live.after_pick(work_lesson(), state, seen=set())
    assert live.status()["on"] is True and "reached" in live.status()["last_problem"]
    live.after_pick(work_lesson(), state, seen=set())
    assert live.status()["written"] == 1


def test_an_unexpected_error_never_reaches_the_student(tmp_path) -> None:
    def crash(user: str) -> dict:
        raise RuntimeError("something odd")

    live = writer(tmp_path, scripted_ai(ideas=crash))

    live.after_pick(work_lesson(), new_mastery_state(live.course, "kiwi"), seen=set())

    assert "something odd" in live.status()["last_problem"]


# Saved problems come back after a restart.


def test_saved_problems_load_back_and_broken_ones_are_skipped(tmp_path) -> None:
    good = problem_from_reply(new_reply(), NEW_ID)
    good.generated = True
    broken = problem_from_reply(new_reply(), "broken_one")
    broken.title = "Broken"
    broken.steps[1].answer = "W + nonsense_name"
    path = tmp_path / "problems.json"
    path.write_text(json.dumps([good.model_dump(), broken.model_dump()]))

    loaded, skipped = load_generated(real_course(), path)

    assert [p.id for p in loaded] == [NEW_ID]
    assert skipped and "broken_one" in skipped[0]


def test_a_problem_saved_before_abilities_still_loads(tmp_path) -> None:
    # Problems written before 2026-12-21 name no ability; they keep working, though a
    # newly written one without them is refused (decided 2026-12-21).
    reply = new_reply()
    for step in reply["steps"]:
        step["ability"] = ""
    earlier = problem_from_reply(reply, NEW_ID)
    earlier.generated = True
    assert all(step.ability is None for step in earlier.steps)
    path = tmp_path / "problems.json"
    path.write_text(json.dumps([earlier.model_dump()]))

    loaded, skipped = load_generated(real_course(), path)

    assert [p.id for p in loaded] == [NEW_ID] and skipped == []


def test_a_saved_ability_no_longer_on_the_list_is_left_off(tmp_path) -> None:
    # Found in review (2026-12-21): renaming or removing an ability must not drop
    # every saved problem that named it; it loads like one written before abilities.
    reply = new_reply()
    reply["steps"][1]["ability"] = "an_old_ability"
    saved = problem_from_reply(reply, NEW_ID)
    path = tmp_path / "problems.json"
    path.write_text(json.dumps([saved.model_dump()]))

    loaded, skipped = load_generated(real_course(), path)

    assert [p.id for p in loaded] == [NEW_ID]
    assert loaded[0].steps[1].ability is None
    assert loaded[0].steps[0].ability == reply["steps"][0]["ability"]
    assert skipped == [
        f"Saved problem '{NEW_ID}', step 2: ability 'an_old_ability' is no longer on the "
        "list, so it was left off."
    ]


@pytest.mark.parametrize("broken", [b"[{ not json", b"\xff\xfe not text", b'{"not": "a list"}'])
def test_a_saved_file_that_cannot_be_read_is_one_line_not_a_crash(tmp_path, broken) -> None:
    path = tmp_path / "problems.json"
    path.write_bytes(broken)

    loaded, skipped = load_generated(real_course(), path)

    assert loaded == []
    assert len(skipped) == 1 and "problems.json could not be read" in skipped[0]


def test_a_missing_saved_file_is_no_problems(tmp_path) -> None:
    assert load_generated(real_course(), tmp_path / "none.json") == ([], [])


# On the page's requests.


def test_without_an_ai_practice_works_as_before(tmp_path) -> None:
    client = app_client(tmp_path)

    pick = client.post("/api/lesson/next", json={"nickname": "kiwi", "lesson_id": "3_2_work"})

    assert pick.status_code == 200 and pick.json()["pick"] is not None
    assert client.get("/api/live").json()["on"] is False


def test_a_lesson_pick_starts_writing_one_ahead_and_the_page_can_open_it(tmp_path) -> None:
    client = app_client(tmp_path, scripted_ai())

    first = client.post("/api/lesson/next", json={"nickname": "kiwi", "lesson_id": "3_2_work"})

    assert first.json()["pick"]["generated"] is False
    status = client.get("/api/live").json()
    assert status["on"] is True and status["written"] == 1
    opened = client.get(f"/api/problems/{NEW_ID}")
    assert opened.status_code == 200 and opened.json()["generated"] is True
    assert NEW_ID in client.get("/api/course").json()["problem_ids"]


def test_a_problem_written_ahead_survives_a_restart(tmp_path) -> None:
    client = app_client(tmp_path, scripted_ai())
    client.post("/api/lesson/next", json={"nickname": "kiwi", "lesson_id": "3_2_work"})

    again = TestClient(
        create_app(
            COURSE,
            tmp_path / "practice.db",
            clock=Clock(),
            generated_path=tmp_path / "generated" / "problems.json",
            data_folder=no_others(tmp_path),
        )
    )

    assert again.get(f"/api/problems/{NEW_ID}").status_code == 200


@pytest.mark.parametrize("lesson_id", [None])
def test_whole_course_practice_does_not_write(tmp_path, lesson_id) -> None:
    ai = scripted_ai()
    client = app_client(tmp_path, ai)

    client.post("/api/lesson/next", json={"nickname": "kiwi", "lesson_id": lesson_id})

    assert ai.calls == []


# Saving never breaks practice, and never loses what was saved before.


def test_a_failed_save_still_serves_the_new_problem(tmp_path) -> None:
    added = []
    live = LiveWriter(
        real_course(),
        scripted_ai(),
        tmp_path,  # a folder, not a file: saving fails
        run=lambda job: job(),
        fresh_enough=100,
        on_new=added.append,
    )

    live.after_pick(work_lesson(), new_mastery_state(live.course, "kiwi"), seen=set())

    assert [p.id for p in added] == [NEW_ID]
    assert NEW_ID in {p.id for p in live.course.problems}
    assert "could not be saved" in live.status()["last_problem"]


def test_the_server_knows_a_new_problem_before_any_pick_can_choose_it(tmp_path) -> None:
    order = []
    live = writer(
        tmp_path,
        scripted_ai(),
        on_new=lambda p: order.append(("server", NEW_ID in {q.id for q in live.course.problems})),
    )

    live.after_pick(work_lesson(), new_mastery_state(live.course, "kiwi"), seen=set())

    assert order == [("server", False)]  # told first, then added to the course


def test_an_unreadable_saved_file_is_kept_aside_not_overwritten(tmp_path) -> None:
    path = tmp_path / "generated" / "problems.json"
    path.parent.mkdir()
    path.write_text("[{ not json")
    live = writer(tmp_path, scripted_ai())

    live.after_pick(work_lesson(), new_mastery_state(live.course, "kiwi"), seen=set())

    assert (path.parent / "problems.json.bad").read_text() == "[{ not json"
    assert [p["id"] for p in json.loads(path.read_text())] == [NEW_ID]


def test_problems_saved_in_an_earlier_run_are_kept(tmp_path) -> None:
    path = tmp_path / "generated" / "problems.json"
    path.parent.mkdir()
    earlier = real_problem("drag_crate").model_dump()
    earlier["id"], earlier["title"] = "an_earlier_one", "An earlier one"
    path.write_text(json.dumps([earlier]))
    live = writer(tmp_path, scripted_ai())

    live.after_pick(work_lesson(), new_mastery_state(live.course, "kiwi"), seen=set())

    assert [p["id"] for p in json.loads(path.read_text())] == ["an_earlier_one", NEW_ID]


def test_a_saved_problem_that_breaks_a_house_rule_is_skipped(tmp_path) -> None:
    problem = problem_from_reply(new_reply(), NEW_ID)
    problem.steps[0].explanation = None
    path = tmp_path / "problems.json"
    path.write_text(json.dumps([problem.model_dump()]))

    loaded, skipped = load_generated(real_course(), path)

    assert loaded == [] and "no explanation" in skipped[0]


def test_the_page_says_why_live_writing_is_off() -> None:
    from practice_engine.api import live_off_reason

    assert "No OpenAI key" in live_off_reason({})
    assert "LIVE_WRITING=off" in live_off_reason({"OPENAI_API_KEY": "x", "LIVE_WRITING": "off"})
    assert live_off_reason({"OPENAI_API_KEY": "x"}) is None


def test_a_problem_that_misses_its_target_skill_is_dropped_and_retried_only_a_few_times(
    tmp_path,
) -> None:
    def off_target(user: str) -> dict:
        reply = new_reply()
        for step in reply["steps"]:
            step["skill"] = (
                "kinetic_energy" if step["skill"] != "choose_principle" else "choose_principle"
            )
        return reply

    live = writer(tmp_path, scripted_ai(write=off_target))
    state = new_mastery_state(live.course, "kiwi")
    for _ in range(MAX_FAILED_JOBS + 2):
        live.after_pick(work_lesson(), state, seen=set())

    assert live.status()["dropped"] == MAX_FAILED_JOBS
    report = (tmp_path / "generated" / "report.jsonl").read_text().splitlines()
    assert "no step practices" in report[0]


def test_a_new_problem_never_takes_the_id_of_a_skipped_saved_one(tmp_path) -> None:
    path = tmp_path / "generated" / "problems.json"
    path.parent.mkdir()
    skipped = {"id": NEW_ID, "title": "Old saved crate", "broken": True}
    path.write_text(json.dumps([skipped]))
    renamed = problem_from_reply(new_reply(), f"{NEW_ID}_2")  # its numbers follow its id
    live = writer(tmp_path, scripted_ai(solve=lambda user: {"steps": right_answers(renamed, user)}))

    live.after_pick(work_lesson(), new_mastery_state(live.course, "kiwi"), seen=set())

    saved = json.loads(path.read_text())
    assert saved[0] == skipped
    assert saved[1]["id"] == f"{NEW_ID}_2"


def test_a_second_unreadable_file_does_not_overwrite_the_first(tmp_path) -> None:
    path = tmp_path / "generated" / "problems.json"
    path.parent.mkdir()
    (path.parent / "problems.json.bad").write_text("first")
    path.write_text("second")
    live = writer(tmp_path, scripted_ai())

    live.after_pick(work_lesson(), new_mastery_state(live.course, "kiwi"), seen=set())

    assert (path.parent / "problems.json.bad").read_text() == "first"
    assert (path.parent / "problems.json.bad2").read_text() == "second"


def test_a_lesson_with_nothing_left_starts_writing_and_says_so(tmp_path) -> None:
    from test_generate_command import scripted
    from test_sources import history_course

    course = history_course(problems=[])
    path = tmp_path / "course.json"
    path.write_text(course.model_dump_json(), encoding="utf-8")
    client = TestClient(
        create_app(
            path,
            tmp_path / "practice.db",
            clock=Clock(),
            ai=scripted(),
            generated_path=tmp_path / "generated" / "problems.json",
            data_folder=no_others(tmp_path),
            live_options={"run": lambda job: job(), "fresh_enough": 2},
        )
    )
    client.post("/api/start", json={"nickname": "kiwi"})
    first = client.post("/api/lesson/next", json={"nickname": "kiwi", "lesson_id": "1_1_protest"})
    assert first.json() == {"pick": None, "writing": True}
    second = client.post("/api/lesson/next", json={"nickname": "kiwi", "lesson_id": "1_1_protest"})
    assert second.json()["pick"]["problem_id"] == "who_wrote_it_and_why"


def test_a_service_that_keeps_failing_is_tried_only_a_few_times(tmp_path) -> None:
    def down(user: str) -> dict:
        raise AIUnavailable("The AI service did not answer.")

    ai = scripted_ai(solve=down)
    live = writer(tmp_path, ai)
    state = new_mastery_state(live.course, "kiwi")
    started = [live.after_pick(work_lesson(), state, seen=set()) for _ in range(6)]
    assert started == [True] * MAX_FAILED_JOBS + [False] * (6 - MAX_FAILED_JOBS)
    assert sum(role == "write" for role, _ in ai.calls) == MAX_FAILED_JOBS


def test_a_reported_problem_does_not_count_as_fresh(tmp_path) -> None:
    from test_generate_command import scripted
    from test_sources import history_course, letter_problem

    path = tmp_path / "course.json"
    path.write_text(history_course().model_dump_json(), encoding="utf-8")

    def app(fresh_enough: int) -> TestClient:
        return TestClient(
            create_app(
                path,
                tmp_path / "practice.db",
                clock=Clock(),
                ai=scripted(),
                generated_path=tmp_path / "generated" / "problems.json",
                data_folder=no_others(tmp_path),
                live_options={"run": lambda job: job(), "fresh_enough": fresh_enough},
            )
        )

    client = app(fresh_enough=1)
    reported = letter_problem()["id"]
    sent = {"nickname": "kiwi", "problem_id": reported, "reason": "confusing", "note": ""}
    assert client.post("/api/report", json=sent).status_code == 200

    # The course's one problem is reported, so a new student has nothing to pick, and
    # a new problem is written even though the reported one was never seen.
    reply = client.post("/api/lesson/next", json={"nickname": "lime", "lesson_id": "1_1_protest"})
    assert reply.json() == {"pick": None, "writing": True}
