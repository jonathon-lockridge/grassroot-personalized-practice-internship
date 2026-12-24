"""Checks for the web layer (step T4): the page's requests to the engine.

Every test uses its own new saved file in a temporary folder (pytest's `tmp_path`)
and a clock the test sets, so nothing here touches a real saved file or the real time.
"""

import json
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# The physics course with push_cart's numbers frozen (see plain_course.py).
from plain_course import COURSE

from practice_engine import __version__
from practice_engine.api import MAX_VARIANT, _right_answer, create_app
from practice_engine.models import TEMPLATE_VARIANTS, Step, fill_problem, load_course
from practice_engine.storage import load_picks, open_storage

# Problem push_cart: step 1 is a choice (choose_principle), step 2 the number 30
# (work_constant_force), step 3 the number 5.48 within 0.05 (kinetic_energy).
PRINCIPLE = "Work-energy theorem (net work equals change in kinetic energy)"
WRONG_PRINCIPLE = "Conservation of momentum (total momentum stays constant with no outside force)"


class Clock:
    """A clock the test moves by hand, so answer times are known and never collide."""

    def __init__(self) -> None:
        self.now = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=30)
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def client(tmp_path: Path, clock: Clock) -> TestClient:
    return TestClient(
        create_app(COURSE, tmp_path / "practice.db", clock=clock, data_folder=no_others(tmp_path))
    )


def no_others(tmp_path: Path) -> Path:
    """An empty data folder, so these tests never read the real one (the other courses
    only matter for abilities, tested in test_abilities_across_courses.py)."""
    return tmp_path / "no-other-courses"


def opened(client: TestClient, problem_id: str = "push_cart") -> str:
    """When the student opened the problem, as the page gets it. Opened once per client."""
    times = client.__dict__.setdefault("opened_at", {})
    if problem_id not in times:
        times[problem_id] = client.get(f"/api/problems/{problem_id}").json()["started_at"]
    return times[problem_id]


def body(client: TestClient, given, step: int = 1, attempt: int = 1, hints: int = 0, **extra):
    """An answer request as the page sends it, for push_cart unless `extra` says otherwise."""
    sent = {
        "nickname": "kiwi",
        "problem_id": "push_cart",
        "step_position": step,
        "given": given,
        "seconds": 12.0,
        "hints_used": hints,
        "attempt": attempt,
    }
    sent.update(extra)
    sent.setdefault("started_at", opened(client, sent["problem_id"]))
    return sent


def answer(client: TestClient, given, step: int = 1, attempt: int = 1, hints: int = 0, **extra):
    response = client.post("/api/answer", json=body(client, given, step, attempt, hints, **extra))
    assert response.status_code == 200, response.text
    return response.json()


def test_health_reports_ok(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "practice-engine",
        "version": __version__,
    }


def test_the_browser_is_told_to_check_for_a_newer_page(client: TestClient) -> None:
    for path in ("/", "/page/page.js"):
        assert client.get(path).headers["cache-control"] == "no-cache"
    assert "cache-control" not in client.get("/api/course").headers


def test_the_page_itself_is_served(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert client.get("/page/page.js").status_code == 200
    assert client.get("/page/page.css").status_code == 200


def test_course_lists_skills_with_names_in_course_order(client: TestClient) -> None:
    course = client.get("/api/course").json()

    assert course["title"].startswith("AP Physics C")
    assert len(course["skills"]) == 17
    assert course["skills"][0]["id"] == "choose_principle"
    assert course["skills"][0]["name"]


def test_a_problem_is_sent_without_answers_or_why_wrong_messages(client: TestClient) -> None:
    problem = client.get("/api/problems/push_cart").json()

    assert problem["title"] == "Pushing a cart"
    assert [step["position"] for step in problem["steps"]] == [1, 2, 3]
    assert problem["steps"][0]["options"]
    assert problem["steps"][0]["skill_name"]
    for step in problem["steps"]:
        assert "answer" not in step
        assert "feedback" not in step
        assert "tolerance" not in step
        assert step["hint"]


def test_order_items_are_shuffled_never_already_in_order(client: TestClient) -> None:
    course = load_course(COURSE)
    order_steps = [
        (problem.id, position, step.answer)
        for problem in course.problems
        for position, step in enumerate(problem.steps, start=1)
        if step.kind == "order"
    ]
    assert order_steps, "the course should have at least one order step"
    for problem_id, position, right_order in order_steps:
        for _ in range(5):  # shuffled afresh each time, so try a few
            sent = client.get(f"/api/problems/{problem_id}").json()["steps"][position - 1]
            assert sorted(sent["items"]) == sorted(right_order)  # the same items
            assert sent["items"] != right_order  # but never already in order


def test_an_unknown_problem_is_a_404(client: TestClient) -> None:
    assert client.get("/api/problems/no_such_problem").status_code == 404


def test_start_gives_a_new_student_a_starting_check_and_mastery(client: TestClient) -> None:
    response = client.post("/api/start", json={"nickname": "kiwi"})

    assert response.status_code == 200
    start = response.json()
    picks = client.post("/api/next", json={"nickname": "kiwi"}).json()["picks"]
    assert start["nickname"] == "kiwi"
    assert "picks" not in start  # a pick is saved only when it is shown
    assert len(picks) == 3
    assert all(pick["rule"] == "starting_check" for pick in picks)
    assert all(pick["title"] and pick["skill_name"] for pick in picks)
    assert len(start["mastery"]) == 17
    assert all(0 <= skill["mastery"] <= 1 for skill in start["mastery"])
    assert not any(skill["mastered"] or skill["tried"] for skill in start["mastery"])


@pytest.mark.parametrize("nickname", ["", " ", "a" * 25, "<script>", "kiwi\n"])
def test_a_bad_nickname_is_refused(client: TestClient, nickname: str) -> None:
    assert client.post("/api/start", json={"nickname": nickname}).status_code == 422


def test_a_right_first_try_finishes_the_step_and_raises_mastery(client: TestClient) -> None:
    before = client.post("/api/start", json={"nickname": "kiwi"}).json()["mastery"]

    result = answer(client, PRINCIPLE)

    assert result["readable"] is True
    assert result["correct"] is True
    assert result["step_done"] is True
    after = {skill["id"]: skill["mastery"] for skill in result["mastery"]}
    first = {skill["id"]: skill["mastery"] for skill in before}
    assert after["choose_principle"] > first["choose_principle"]
    tried = {skill["id"] for skill in result["mastery"] if skill["tried"]}
    assert tried == {"choose_principle"}


def test_a_wrong_first_try_says_why_and_gives_a_hint_and_one_more_try(client: TestClient) -> None:
    result = answer(client, WRONG_PRINCIPLE)

    assert result["correct"] is False
    assert result["step_done"] is False
    assert "outside force" in result["why"]
    assert result["hint"]
    assert result["right_answer"] is None  # not shown yet: one more try first


def test_a_wrong_second_try_shows_the_right_answer_and_ends_the_step(client: TestClient) -> None:
    answer(client, WRONG_PRINCIPLE)

    result = answer(
        client,
        "Conservation of mechanical energy (kinetic plus potential energy stays constant)",
        attempt=2,
        hints=1,
    )

    assert result["correct"] is False
    assert result["step_done"] is True
    assert result["right_answer"] == PRINCIPLE


def test_only_the_first_try_changes_mastery(client: TestClient) -> None:
    first = answer(client, WRONG_PRINCIPLE)
    second = answer(client, PRINCIPLE, attempt=2, hints=1)

    assert second["correct"] is True
    assert second["mastery"] == first["mastery"]


def test_a_number_within_the_tolerance_is_right_and_commas_are_read(client: TestClient) -> None:
    assert answer(client, "5.5", step=3)["correct"] is True
    assert answer(client, "30", step=2)["correct"] is True


def test_a_fraction_is_read_and_saved_like_any_number(client: TestClient) -> None:
    result = answer(client, "11/2", step=3)  # 5.5, where 5.48 within 0.05 is right

    assert result["readable"] is True and result["correct"] is True


def test_only_a_number_that_need_not_match_exactly_comes_with_a_rounding_note(
    client: TestClient,
) -> None:
    steps = client.get("/api/problems/push_cart").json()["steps"]
    notes = [step.get("rounding", "not sent") for step in steps[:3]]

    assert notes[0] == "not sent"  # a choice
    assert notes[1] is None  # 30, which must match
    assert "3 significant figures" in notes[2]  # 5.48 within 0.05
    # Read out with the number box, not only shown beside it.
    page = client.get("/page/page.js").text
    assert "step.rounding" in page and '"aria-describedby": `number-note-' in page


def test_unreadable_text_asks_to_retype_and_saves_nothing(client: TestClient) -> None:
    result = answer(client, "five m/s", step=3)

    assert result["readable"] is False
    assert result["correct"] is None
    assert result["step_done"] is False
    # Nothing was saved, so the student is still brand new: a starting check again.
    picks = client.post("/api/next", json={"nickname": "kiwi"}).json()["picks"]
    assert all(pick["rule"] == "starting_check" for pick in picks)


def test_a_miss_makes_a_follow_up_that_names_the_missed_step(client: TestClient) -> None:
    answer(client, PRINCIPLE)
    answer(client, "30", step=2)
    answer(client, "9", step=3)  # wrong: the speed is 5.48 m/s

    picks = client.post("/api/next", json={"nickname": "kiwi"}).json()["picks"]

    follow_ups = [pick for pick in picks if pick["is_follow_up"]]
    assert follow_ups, picks
    missed = follow_ups[0]["missed"]
    assert missed["problem_title"] == "Pushing a cart"
    assert missed["step_position"] == 3
    assert missed["step_prompt"].startswith("What is the cart's final speed")
    assert follow_ups[0]["skill_name"].startswith("Kinetic energy")
    assert follow_ups[0]["problem_id"] != "push_cart"  # a new problem, not the same one


def test_a_returning_student_keeps_their_mastery(tmp_path: Path, clock: Clock) -> None:
    saved = tmp_path / "practice.db"
    first = TestClient(create_app(COURSE, saved, clock=clock, data_folder=no_others(tmp_path)))
    first.post("/api/start", json={"nickname": "kiwi"})
    answer(first, PRINCIPLE)
    known = first.post("/api/start", json={"nickname": "kiwi"}).json()["mastery"]

    reopened = TestClient(create_app(COURSE, saved, clock=clock, data_folder=no_others(tmp_path)))
    again = reopened.post("/api/start", json={"nickname": "kiwi"}).json()

    assert again["mastery"] == known
    picks = reopened.post("/api/next", json={"nickname": "kiwi"}).json()["picks"]
    assert not all(pick["rule"] == "starting_check" for pick in picks)


def test_an_answer_to_a_step_that_does_not_exist_is_a_404(client: TestClient) -> None:
    assert client.post("/api/answer", json=body(client, "1", step=9)).status_code == 404


@pytest.mark.parametrize(
    "change",
    [
        {"seconds": -1},
        {"hints_used": -1},
        {"hints_used": 2**63},
        {"attempt": 3},
        {"attempt": 0},
        {"started_at": "2026-11-26T10:00:00"},  # no time zone
    ],
)
def test_out_of_range_values_are_refused(client: TestClient, change: dict) -> None:
    assert client.post("/api/answer", json=body(client, PRINCIPLE, **change)).status_code == 422


def test_a_time_that_is_not_a_number_is_refused(client: TestClient) -> None:
    text = json.dumps(body(client, PRINCIPLE)).replace('"seconds": 12.0', '"seconds": NaN')
    response = client.post(
        "/api/answer", content=text, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422


def test_choice_options_are_shuffled(client: TestClient) -> None:
    places = {
        client.get("/api/problems/push_cart").json()["steps"][0]["options"].index(PRINCIPLE)
        for _ in range(40)
    }
    assert len(places) > 1  # the right option does not always sit in the same place


def test_a_second_try_with_no_first_try_is_refused(client: TestClient) -> None:
    response = client.post("/api/answer", json=body(client, WRONG_PRINCIPLE, attempt=2))

    assert response.status_code == 409
    assert "right_answer" not in response.text


def test_a_finished_step_cannot_get_another_first_try(client: TestClient) -> None:
    answer(client, WRONG_PRINCIPLE)
    answer(client, PRINCIPLE, attempt=2)

    again = client.post("/api/answer", json=body(client, PRINCIPLE))

    assert again.status_code == 409


def test_a_first_try_cannot_be_sent_again_with_a_new_answer(client: TestClient) -> None:
    answer(client, WRONG_PRINCIPLE)

    again = client.post("/api/answer", json=body(client, PRINCIPLE))  # still says try 1

    assert again.status_code == 409


def test_the_same_try_sent_twice_gets_the_same_reply_and_is_saved_once(
    client: TestClient,
) -> None:
    first = answer(client, WRONG_PRINCIPLE)
    resent = answer(client, WRONG_PRINCIPLE)  # its reply was lost, so the page sends it again

    assert resent == first
    second = answer(client, PRINCIPLE, attempt=2)
    assert second["correct"] is True and second["step_done"] is True


def test_the_same_wrong_number_twice_counts_as_the_second_try(client: TestClient) -> None:
    answer(client, "9", step=3)

    result = answer(client, "9", step=3, attempt=2)

    assert result["step_done"] is True
    assert result["right_answer"] == "5.48"


def test_a_problem_opened_in_the_future_or_long_ago_is_refused(
    client: TestClient, clock: Clock
) -> None:
    future = (clock.now + timedelta(hours=1)).isoformat()
    old = (clock.now - timedelta(hours=13)).isoformat()

    assert (
        client.post("/api/answer", json=body(client, PRINCIPLE, started_at=future)).status_code
        == 409
    )
    assert (
        client.post("/api/answer", json=body(client, PRINCIPLE, started_at=old)).status_code == 409
    )


@pytest.mark.parametrize("given", ["", "zzz"])
def test_a_choice_that_is_not_an_option_is_asked_again(client: TestClient, given: str) -> None:
    result = answer(client, given)

    assert result["readable"] is False
    assert answer(client, PRINCIPLE)["correct"] is True  # nothing was saved before it


def order_step(course) -> tuple[str, int, list[str]]:
    problem = next(p for p in course.problems if any(s.kind == "order" for s in p.steps))
    position = next(i for i, s in enumerate(problem.steps, start=1) if s.kind == "order")
    return problem.id, position, problem.steps[position - 1].answer


def test_order_steps_are_checked_and_nonsense_orders_asked_again(client: TestClient) -> None:
    problem_id, position, right_order = order_step(load_course(COURSE))

    def send(given, attempt=1):
        return answer(client, given, step=position, attempt=attempt, problem_id=problem_id)

    assert send([])["readable"] is False
    assert send(["something else", *right_order[1:]])["readable"] is False
    assert send(list(reversed(right_order)))["correct"] is False
    assert send(right_order, attempt=2)["correct"] is True


# Lessons (decided 2026-11-26): a lesson, then its practice, one problem at a time.


def test_course_lists_its_units_and_lessons_with_notes(client: TestClient) -> None:
    units = client.get("/api/course").json()["units"]

    titles = [lesson["title"] for unit in units for lesson in unit["lessons"]]
    assert "3.2 Work" in titles
    work = next(
        lesson for unit in units for lesson in unit["lessons"] if lesson["id"] == "3_2_work"
    )
    assert "work_energy_theorem" in work["skills"] and work["notes"]


def test_lesson_practice_starts_on_that_lessons_skills(client: TestClient) -> None:
    response = client.post("/api/lesson/next", json={"nickname": "kiwi", "lesson_id": "3_5_power"})

    assert response.status_code == 200
    pick = response.json()["pick"]
    assert pick["skill_name"].startswith("Power")
    assert pick["reason"]


def test_an_unknown_lesson_is_a_404(client: TestClient) -> None:
    response = client.post("/api/lesson/next", json={"nickname": "kiwi", "lesson_id": "nope"})

    assert response.status_code == 404


def test_a_course_with_no_lesson_chosen_practices_the_whole_course(client: TestClient) -> None:
    response = client.post("/api/lesson/next", json={"nickname": "kiwi"})

    assert response.json()["pick"]["rule"] == "starting_check"


def test_any_subject_works_the_same_way(tmp_path: Path, clock: Clock) -> None:
    # A made-up course with nothing to do with physics, to show lessons are data only.
    def problem(problem_id: str, skill: str, answer: int) -> dict:
        return {
            "id": problem_id,
            "title": f"Song {problem_id}",
            "prompt": "Count the beats.",
            "difficulty": 1,
            "steps": [
                {
                    "prompt": "How many?",
                    "kind": "number",
                    "answer": answer,
                    "hint": "Count.",
                    "skill": skill,
                }
            ],
        }

    music = {
        "id": "music-basics",
        "title": "Music basics",
        "skills": [{"id": "beats", "name": "Count beats"}, {"id": "rests", "name": "Count rests"}],
        "problems": [problem("one", "beats", 4), problem("two", "rests", 2)],
        "units": [
            {
                "title": "Unit 1 · Rhythm",
                "lessons": [
                    {"id": "beats_lesson", "title": "1.1 Beats", "skills": ["beats"]},
                    {"id": "rests_lesson", "title": "1.2 Rests", "skills": ["rests"]},
                ],
            }
        ],
    }
    path = tmp_path / "music.json"
    path.write_text(json.dumps(music), encoding="utf-8")
    music_client = TestClient(
        create_app(path, tmp_path / "music.db", clock=clock, data_folder=no_others(tmp_path))
    )

    first = music_client.post(
        "/api/lesson/next", json={"nickname": "kiwi", "lesson_id": "rests_lesson"}
    )
    assert first.json()["pick"]["problem_id"] == "two"
    started = music_client.get("/api/problems/two").json()["started_at"]
    sent = {
        "nickname": "kiwi",
        "problem_id": "two",
        "step_position": 1,
        "given": "2",
        "seconds": 5.0,
        "hints_used": 0,
        "attempt": 1,
        "started_at": started,
    }
    assert music_client.post("/api/answer", json=sent).json()["correct"] is True
    # The lesson's only problem is done for today, and "beats" was never taught.
    again = music_client.post(
        "/api/lesson/next", json={"nickname": "kiwi", "lesson_id": "rests_lesson"}
    )
    assert again.json() == {"pick": None, "writing": False}


# Template problems and formula answers (decided 2026-11-27).


def open_variant(client: TestClient, problem_id: str = "changing_force") -> dict:
    return client.get(f"/api/problems/{problem_id}").json()


def send(client: TestClient, problem: dict, step: int, given, attempt: int = 1, **extra) -> dict:
    sent = {
        "nickname": "kiwi",
        "problem_id": problem["id"],
        "step_position": step,
        "given": given,
        "seconds": 9.0,
        "hints_used": 0,
        "attempt": attempt,
        "started_at": problem["started_at"],
        "variant": problem["variant"],
    }
    sent.update(extra)
    return client.post("/api/answer", json=sent)


def test_a_template_problem_comes_filled_in_with_its_variant(client: TestClient) -> None:
    problem = open_variant(client)

    assert isinstance(problem["variant"], int)
    assert "{" not in problem["prompt"] and "α = " in problem["prompt"]
    assert problem["steps"][2]["kind"] == "expression"
    assert problem["steps"][2]["symbols"] == ["alpha", "D"]


def test_a_number_answer_is_checked_against_the_variant_the_student_saw(client: TestClient) -> None:
    course = load_course(COURSE)
    template = next(p for p in course.problems if p.id == "changing_force")
    problem = open_variant(client)
    work = fill_problem(template, problem["variant"]).steps[3].answer

    assert send(client, problem, 1, PRINCIPLE).json()["correct"] is True
    assert send(client, problem, 4, f"{work:.3g}").json()["correct"] is True


def test_a_template_answer_without_its_variant_is_refused(client: TestClient) -> None:
    problem = open_variant(client)

    assert send(client, problem, 1, PRINCIPLE, variant=None).status_code == 409


def test_a_typed_formula_is_checked_and_an_unreadable_one_asked_again(client: TestClient) -> None:
    problem = open_variant(client)

    unreadable = send(client, problem, 3, "alpha D^3 / (3").json()  # a bracket left open
    right = send(client, problem, 3, "αD³/3").json()

    assert unreadable["readable"] is False and "bracket" in unreadable["why"]
    assert right["correct"] is True


def test_a_wrong_formula_shows_the_right_one_after_the_second_try(client: TestClient) -> None:
    problem = open_variant(client)

    send(client, problem, 3, "alpha*D^2/2")
    second = send(client, problem, 3, "alpha*D^2", attempt=2).json()

    assert second["correct"] is False and second["right_answer"] == "α·D³/3"
    assert second["right_answer_latex"] == r"\frac{\alpha D^{3}}{3}"


def test_the_why_comes_only_once_a_step_is_finished(client: TestClient) -> None:
    problem = open_variant(client)

    wrong = send(client, problem, 1, WRONG_PRINCIPLE).json()
    right = send(client, problem, 1, PRINCIPLE, attempt=2).json()

    assert "explanation" not in problem["steps"][0]  # not sent with the question
    assert wrong["explanation"] is None  # a second try is still to come
    assert "work-energy theorem" in right["explanation"]


def test_a_formula_that_gives_no_ordinary_number_is_wrong_not_a_crash(client: TestClient) -> None:
    problem = open_variant(client)

    # The power of a negative number is not an ordinary number, so sqrt of it fails.
    reply = send(client, problem, 3, "sqrt((alpha-5)^0.5)*D")

    assert reply.status_code == 200 and reply.json()["correct"] is False


def test_opening_the_page_saves_no_picks(tmp_path: Path, clock: Clock) -> None:
    saved = tmp_path / "practice.db"
    client = TestClient(create_app(COURSE, saved, clock=clock, data_folder=no_others(tmp_path)))

    client.post("/api/start", json={"nickname": "kiwi"})
    client.post("/api/start", json={"nickname": "kiwi"})

    with closing(open_storage(saved)) as db:
        assert load_picks(db, load_course(COURSE), "kiwi") == []


def test_a_faulty_course_is_refused_when_the_server_starts(tmp_path: Path) -> None:
    faulty = json.loads(Path(COURSE).read_text())
    faulty["problems"][0]["steps"][0]["skill"] = "no_such_skill"
    path = tmp_path / "course.json"
    path.write_text(json.dumps(faulty))

    with pytest.raises(ValueError, match="no_such_skill"):
        create_app(path, tmp_path / "practice.db", data_folder=no_others(tmp_path))


@pytest.mark.parametrize(
    ("answer", "shown"), [(1400, "1,400"), (-240, "−240"), (5.48, "5.48"), (9.1834, "9.18")]
)
def test_a_number_answer_is_shown_the_way_a_student_writes_it(answer: float, shown: str) -> None:
    step = Step(prompt="?", kind="number", answer=answer, hint="h", skill="s")

    assert _right_answer(step) == shown


def test_a_formula_from_the_math_box_is_checked(client: TestClient) -> None:
    problem = open_variant(client)

    right = send(client, problem, 3, r"\frac{\alpha D^3}{3}").json()

    assert right["correct"] is True


def test_a_second_try_with_other_numbers_is_refused(client: TestClient) -> None:
    problem = open_variant(client)
    other = problem["variant"] % MAX_VARIANT + 1

    send(client, problem, 3, "alpha*D^2")
    refused = send(client, problem, 3, "alpha*D^3/3", attempt=2, variant=other)

    assert refused.status_code == 409 and "other numbers" in refused.json()["detail"]


def test_a_graph_problem_sends_its_points(client: TestClient) -> None:
    problem = open_variant(client, "force_graph")

    assert problem["graph"]["x_label"] == "x (m)"
    assert len(problem["graph"]["points"]) == 5  # the last one below the axis
    assert all(
        isinstance(value, float | int) for point in problem["graph"]["points"] for value in point
    )


def test_only_checked_variants_are_handed_out(client: TestClient) -> None:
    variants = {open_variant(client)["variant"] for _ in range(30)}

    assert all(1 <= v <= TEMPLATE_VARIANTS for v in variants)


# Reporting a problem (T7i).


def report(client: TestClient, problem_id: str, reason: str = "wrong_answer", note: str = ""):
    sent = {"nickname": "kiwi", "problem_id": problem_id, "reason": reason, "note": note}
    return client.post("/api/report", json=sent)


def test_a_reported_problem_is_no_longer_picked_for_anyone(client: TestClient) -> None:
    lesson = {"lesson_id": "3_5_power"}
    first = client.post("/api/lesson/next", json={"nickname": "kiwi", **lesson}).json()["pick"]
    reported = first["problem_id"]

    response = report(client, reported, note="The answer to step 2 looks wrong.")
    assert response.status_code == 200
    assert response.json() == {"reported": True}

    # A new student would have got the same first problem; now it is left out.
    other = client.post("/api/lesson/next", json={"nickname": "lime", **lesson}).json()["pick"]
    assert other is None or other["problem_id"] != reported
    # It can still be opened, so a page already showing it does not break.
    assert client.get(f"/api/problems/{reported}").status_code == 200


def test_answers_to_a_reported_problem_still_count(client: TestClient) -> None:
    before = client.post("/api/start", json={"nickname": "kiwi"}).json()["mastery"]
    answer(client, PRINCIPLE)
    assert report(client, "push_cart").status_code == 200

    after = client.post("/api/start", json={"nickname": "kiwi"}).json()["mastery"]
    skill = next(i for i, s in enumerate(before) if s["id"] == "choose_principle")
    assert after[skill]["mastery"] > before[skill]["mastery"]


@pytest.mark.parametrize(
    ("change", "status"),
    [
        ({"problem_id": "no_such_problem"}, 404),
        ({"reason": "boring"}, 422),
        ({"note": "x" * 501}, 422),
        ({"nickname": "<script>"}, 422),
    ],
)
def test_a_report_that_makes_no_sense_is_refused(client: TestClient, change, status) -> None:
    sent = {"nickname": "kiwi", "problem_id": "push_cart", "reason": "confusing", "note": ""}
    response = client.post("/api/report", json=sent | change)
    assert response.status_code == status


def test_a_reported_problem_leaves_the_batch_of_next_problems(client: TestClient) -> None:
    def batch(nickname: str) -> list[str]:
        picks = client.post("/api/next", json={"nickname": nickname}).json()["picks"]
        return [pick["problem_id"] for pick in picks]

    first = batch("plum")
    assert report(client, first[0]).status_code == 200
    assert first[0] not in batch("pear")


def test_the_page_and_the_saved_file_agree_on_the_reasons() -> None:
    from typing import get_args

    from practice_engine.api import ReportRequest
    from practice_engine.storage import REPORT_REASONS

    assert get_args(ReportRequest.model_fields["reason"].annotation) == REPORT_REASONS


def test_a_miss_on_a_reported_problem_still_gets_its_follow_up(client: TestClient) -> None:
    # Review 2026-12-15: the answers to a reported problem must still shape the picks.
    answer(client, WRONG_PRINCIPLE)
    assert report(client, "push_cart").status_code == 200

    picks = client.post("/api/next", json={"nickname": "kiwi"}).json()["picks"]
    assert picks[0]["rule"] == "follow_up"
    assert all(pick["rule"] != "starting_check" for pick in picks)
    assert "push_cart" not in [pick["problem_id"] for pick in picks]
    lesson = {"nickname": "kiwi", "lesson_id": "3_2_work"}
    pick = client.post("/api/lesson/next", json=lesson).json()["pick"]
    assert pick["rule"] != "starting_check" and pick["problem_id"] != "push_cart"
