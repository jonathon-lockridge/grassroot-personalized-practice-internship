"""Checks for the agent test command (step T7k): it writes problems, walks students
through them, stays inside its budget, saves as it goes and can go on after a stop.
Everything the AI does is scripted; nothing reaches the real service."""

import json
import shutil
import sys
from types import SimpleNamespace

import pytest
from agent_fakes import HISTORY_SOURCE, ScriptedRun
from ai_fakes import real_problem
from plain_course import REAL_COURSE
from test_sources import history_course, letter_problem

from practice_engine import agent_test
from practice_engine.agent_log import FIRST_GUESS_USD, only_one
from practice_engine.agent_probes import Trouble
from practice_engine.agent_test import CLIENT_ROOM_USD, main, spread
from practice_engine.ai import AIUnavailable, OpenAIClient
from practice_engine.generate import _free_id
from practice_engine.models import Problem

PHYSICS = "ap-physics-c-energy-momentum"
WORK = ["--lesson", "3_2_work"]


def cart(title: str = "Shoving a loaded cart") -> Problem:
    """A real physics problem under a new title, as if just written."""
    problem = real_problem("push_cart")
    problem.title, problem.id = title, _free_id(title, set())  # the id picks the numbers
    return problem


def petition(title: str = "The harbor petition") -> Problem:
    return Problem.model_validate(
        letter_problem(id=_free_id(title, set()), title=title, source="harbor_petition")
    )


@pytest.fixture
def data(tmp_path):
    """A data folder with a small copy of the physics course and a small history course."""
    folder = tmp_path / "data"
    (folder / PHYSICS).mkdir(parents=True)
    physics = json.loads(REAL_COURSE.read_text(encoding="utf-8"))
    physics["problems"] = physics["problems"][:4]  # enough, and quicker to check
    (folder / PHYSICS / "course.json").write_text(json.dumps(physics))
    (folder / "test-history").mkdir()
    course = history_course(sources=[HISTORY_SOURCE], problems=[])
    (folder / "test-history" / "course.json").write_text(course.model_dump_json())
    return folder


@pytest.fixture
def unfair_marks(monkeypatch):
    """Every problem has a right answer that is marked wrong. The real course has almost
    none left, now that the page says how to round (agent test run, 2026-12-22)."""
    trouble = Trouble(step=1, form="2 figures", result="wrong", example="110", versions=1, of=1)
    monkeypatch.setattr(agent_test, "typing_trouble", lambda problem: [trouble])


def run(data, ai, *args, budget="5", name="one", file="report.json"):
    out = data.parent / "runs"
    code = main(["--run", name, "--out", str(out), "--budget", budget, *args], ai, data)
    folder = out / name
    report = folder / file
    return code, folder, json.loads(report.read_text()) if report.exists() else None


def subject(report: dict, name: str) -> dict:
    return next(s for s in report["results"]["subjects"] if s["name"] == name)


def test_physics_and_history_are_written_walked_and_reported(data, capsys) -> None:
    ai = ScriptedRun([cart(), petition()])
    code, folder, report = run(
        data, ai, "--course", PHYSICS, "--course", "test-history", "--lesson", "3_2_work",
        "--lesson", "1_1_protest", "--count", "1",
    )  # fmt: skip
    assert code == 0
    for name in (PHYSICS, "test-history"):
        each = subject(report, name)
        assert [b["status"] for b in each["builds"]] == ["passed"]
        assert [w["complete"] for w in each["walks"]] == [True]
        assert each["build_cost"] > 0 and each["walk_cost"] > 0
    assert report["results"]["spent"] == pytest.approx(ai.spent_usd)
    saved = json.loads((folder / "courses" / PHYSICS / "problems.json").read_text())
    assert [p["title"] for p in saved] == ["Shoving a loaded cart"]
    assert not (data / "generated").exists()  # the page's own problems are left alone
    shown = capsys.readouterr().out
    assert str(folder / "report.md") in shown and "Passed: Shoving a loaded cart" in shown


def test_the_same_run_again_costs_nothing_and_says_the_same(data) -> None:
    args = ("--course", PHYSICS, *WORK, "--count", "1")
    _, _, first = run(data, ScriptedRun([cart()]), *args)
    ai = ScriptedRun([cart()])
    _, _, second = run(data, ai, *args)
    assert ai.calls == [] and second == first


@pytest.mark.parametrize("calls", [1, 5, 14])
def test_a_run_cut_off_anywhere_goes_on_without_paying_twice(data, calls) -> None:
    args = ("--course", PHYSICS, *WORK, "--count", "1")
    _, _, whole = run(data, ScriptedRun([cart()]), *args, name="whole")
    price = whole["results"]["spent"]

    cut = ScriptedRun([cart()])
    real_ask = cut.ask

    def ask(*a, **k):
        if len(cut.calls) >= calls:
            raise KeyboardInterrupt
        return real_ask(*a, **k)

    cut.ask = ask
    code, folder, report = run(data, cut, *args, name="cut")
    # The call it was stopped in may be billed too, so a guess is counted for it.
    guessed = cut.spent_usd + FIRST_GUESS_USD
    assert code == 130 and report["results"]["spent"] == pytest.approx(guessed)
    assert report["results"]["cut_off"] == 1
    assert (folder / "report.md").exists()

    again = ScriptedRun([cart()])
    _, _, finished = run(data, again, *args, name="cut")
    assert cut.spent_usd + again.spent_usd == pytest.approx(price)
    assert finished["results"]["spent"] == pytest.approx(price + FIRST_GUESS_USD)
    assert [w["complete"] for w in subject(finished, PHYSICS)["walks"]] == [True]


def test_the_budget_is_never_passed_and_every_subject_gets_a_share(data) -> None:
    ai = ScriptedRun([cart(), petition()], price=0.03)
    code, _, report = run(
        data, ai, "--course", PHYSICS, "--course", "test-history", "--count", "1",
        "--lesson", "3_2_work", "--lesson", "1_1_protest", budget="0.60",
    )  # fmt: skip
    assert code == 0 and ai.spent_usd <= 0.60 + 1e-9
    physics, history = subject(report, PHYSICS), subject(report, "test-history")
    assert "budget" in physics["stopped"]
    assert physics["build_cost"] + physics["walk_cost"] <= 0.30 + 1e-9
    assert history["build_cost"] > 0
    # What was done before the money ran out is in the report.
    assert physics["builds"][0]["status"] == "passed" and physics["walks"][0]["steps"]


def test_new_problems_on_the_page_do_not_change_a_run_already_started(data) -> None:
    args = ("--course", PHYSICS, *WORK, "--count", "1")
    run(data, ScriptedRun([cart()]), *args)
    course = json.loads((data / PHYSICS / "course.json").read_text())
    course["problems"] = course["problems"][:-1]
    (data / PHYSICS / "course.json").write_text(json.dumps(course))
    ai = ScriptedRun([cart()])
    run(data, ai, *args)
    assert ai.calls == []


def test_a_dropped_problem_keeps_every_try_and_its_reasons(data) -> None:
    notes = {"hints_help": "Step 1's hint gives the answer away."}
    ai = ScriptedRun([cart()], review=lambda number: notes)
    _, _, report = run(data, ai, "--course", PHYSICS, *WORK, "--count", "1")
    build = subject(report, PHYSICS)["builds"][0]
    assert build["status"] == "dropped" and len(build["tries"]) == 3
    assert len(build["kinds"]) == 3 and "choice" in build["kinds"][0]
    assert report["causes"][0]["cause"] in ("review_hints_help", "unfair_mark")
    assert subject(report, PHYSICS)["walks"] == []


def test_a_reviewer_that_changes_its_mind_is_reported(data) -> None:
    def review(number):
        item = "clear" if number == 1 else "hints_help"
        return {item: "Step 1 needs a fix."}

    _, folder, report = run(
        data, ScriptedRun([cart()], review=review), "--course", PHYSICS, *WORK, "--count", "1"
    )
    assert subject(report, PHYSICS)["builds"][0]["flips"]
    assert "Checks that may be wrong" in (folder / "report.md").read_text()


def test_students_only_uses_problems_already_written(data) -> None:
    ai = ScriptedRun(saved=[real_problem("push_cart"), real_problem("force_graph")])
    _, _, report = run(
        data, ai, "--course", PHYSICS, "--students-only", "--problem", "push_cart",
        "--problem", "force_graph", file="report-students.json",
    )  # fmt: skip
    each = subject(report, PHYSICS)
    assert set(ai.calls) == {"student"} and each["builds"] == []
    assert [w["problem"] for w in each["walks"]] == ["push_cart", "force_graph"]
    assert len({w["profile"] for w in each["walks"]}) == 2  # each problem, another student


def test_students_only_walks_what_the_run_wrote_before(data) -> None:
    run(data, ScriptedRun([cart()]), "--course", PHYSICS, *WORK, "--count", "1", "--build-only")
    ai = ScriptedRun(saved=[cart()])
    _, folder, report = run(
        data, ai, "--course", PHYSICS, "--students-only", "--problem", "shoving_a_loaded_cart",
        file="report-students.json",
    )  # fmt: skip
    assert [w["generated"] for w in subject(report, PHYSICS)["walks"]] == [True]
    # The report of the writing is still there: it was paid for.
    assert subject(json.loads((folder / "report.json").read_text()), PHYSICS)["builds"]


def test_build_only_asks_no_student(data) -> None:
    ai = ScriptedRun([cart()])
    run(data, ai, "--course", PHYSICS, *WORK, "--count", "1", "--build-only")
    assert "student" not in ai.calls and "write" in ai.calls


def test_the_free_checks_need_no_ai_and_no_settings(data, monkeypatch, unfair_marks) -> None:
    def never(*args, **kwargs):
        raise AssertionError("the settings must not be read")

    monkeypatch.setattr(agent_test, "read_env_file", never)
    code, folder, report = run(data, None, "--course", PHYSICS, "--free", file="report-free.json")
    assert code == 0 and report["results"]["spent"] == 0
    assert subject(report, PHYSICS)["typing"] and subject(report, PHYSICS)["clues"]
    assert "marked WRONG" in (folder / "report-free.md").read_text()


def outlined(course_id: str = "algebra-1") -> dict:
    """An outline as the AI gives it, for a small algebra course."""
    return {
        "fits": True,
        "why_not": "",
        "left_out": "",
        "step_kinds": ["number", "choice"],
        "source_based": False,
        "course": {
            "id": course_id,
            "title": "Algebra 1",
            "skills": [
                {"id": "slope", "name": "slope of a line", "prerequisites": [], "general": False}
            ],
            "units": [
                {
                    "title": "Lines",
                    "lessons": [
                        {
                            "id": "1_1_slope",
                            "title": "1.1 Slope",
                            "skills": ["slope"],
                            "notes": ["Rise over run.", "Steeper lines have larger slopes."],
                        }
                    ],
                }
            ],
        },
    }


def topics(folder) -> list[dict]:
    """The outlines a run has drafted."""
    return [json.loads(p.read_text()) for p in sorted((folder / "topics").glob("*/course.json"))]


def test_a_new_subject_gets_an_outline_first(data) -> None:
    ai = ScriptedRun([])
    ai.outline = outlined()
    code, folder, report = run(data, ai, "--topic", "Algebra 1", "--count", "1")
    assert code == 0 and ai.calls[:2] == ["outline", "ideas"]
    each = subject(report, "Algebra 1")
    assert each["title"] == "Algebra 1" and "no idea" in " ".join(each["notes"])
    assert [course["id"] for course in topics(folder)] == ["algebra-1"]
    again = ScriptedRun([])
    run(data, again, "--topic", "Algebra 1", "--count", "1")
    assert again.calls == []


def test_a_subject_that_needs_sources_first_says_so(data) -> None:
    course = history_course(sources=[], problems=[])
    (data / "test-history" / "course.json").write_text(course.model_dump_json())
    ai = ScriptedRun([])
    _, _, report = run(data, ai, "--course", "test-history")
    assert "find_sources" in subject(report, "test-history")["stopped"] and ai.calls == []


def test_the_service_being_down_stops_the_run_and_keeps_the_report(data) -> None:
    ai = ScriptedRun([cart(), petition()])

    def down(*args):
        raise AIUnavailable("The service is down.")

    ai._solve = down
    code, _, report = run(
        data, ai, "--course", PHYSICS, "--course", "test-history", *WORK, "--count", "1"
    )
    assert code == 1
    assert subject(report, PHYSICS)["stopped"] == "The service is down."
    assert subject(report, PHYSICS)["builds"][0]["status"] == "cut off"
    assert len(report["results"]["subjects"]) == 1  # no money spent on the next one


def test_one_problem_that_breaks_the_code_does_not_end_the_run(data, monkeypatch) -> None:
    def broken(*args, **kwargs):
        raise ValueError("odd problem")

    monkeypatch.setattr(agent_test, "walk", broken)
    code, _, report = run(data, ScriptedRun([cart()]), "--course", PHYSICS, *WORK, "--count", "1")
    assert code == 0
    assert "odd problem" in subject(report, PHYSICS)["walks"][0]["stopped"]


@pytest.mark.parametrize(
    ("args", "says"),
    [
        (["--course", "no-such-course"], "could not be read"),
        (["--course", PHYSICS, "--lesson", "nope"], "3_2_work"),
        (["--course", PHYSICS, "--students-only", "--problem", "nope"], "nope"),
    ],
)
def test_a_wrong_name_is_said_plainly(data, args, says) -> None:
    ai = ScriptedRun([])
    file = "report-students.json" if "--students-only" in args else "report.json"
    _, folder, report = run(data, ai, *args, file=file)
    assert says in report["results"]["subjects"][0]["stopped"] and ai.calls == []


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--course", PHYSICS, "--run", "../out"],
        ["--course", PHYSICS, "--build-only", "--students-only"],
        ["--course", PHYSICS, "--budget", "nan"],
        ["--course", PHYSICS, "--count", "0"],
        ["--course", PHYSICS, "--topic", PHYSICS],
    ],
)
def test_a_command_that_makes_no_sense_is_refused_before_anything(data, args) -> None:
    with pytest.raises(SystemExit):
        main(args, ScriptedRun([]), data)


def test_lessons_are_spread_over_the_course() -> None:
    assert spread(list("abcdefghi"), 1) == ["a"]
    assert spread(list("abcdefghi"), 3) == ["a", "e", "i"]
    assert spread(list("ab"), 5) == ["a", "b"]


def test_missing_test_tools_are_said_before_any_money_is_spent(data, monkeypatch, capsys) -> None:
    monkeypatch.setitem(sys.modules, "fastapi.testclient", None)  # as if not installed
    ai = ScriptedRun([cart()])
    assert main(["--course", PHYSICS], ai, data) == 2
    assert 'pip install -e ".[dev]"' in capsys.readouterr().out and ai.calls == []


# Going on after a stop.


def test_a_course_fixed_after_a_stop_is_read_again_under_the_same_run_name(data) -> None:
    bare = history_course(sources=[], problems=[])
    course = data / "test-history" / "course.json"
    whole = course.read_text()
    course.write_text(bare.model_dump_json())
    args = ("--course", "test-history", "--count", "1", "--lesson", "1_1_protest")
    _, _, report = run(data, ScriptedRun([petition()]), *args)
    assert "find_sources" in subject(report, "test-history")["stopped"]

    course.write_text(whole)  # the sources were found
    _, _, report = run(data, ScriptedRun([petition()]), *args)
    each = subject(report, "test-history")
    assert each["stopped"] == "" and [b["status"] for b in each["builds"]] == ["passed"]
    assert each["notes"] == []

    # From here on the run keeps its copy, and says so when the course changes.
    course.write_text(bare.model_dump_json())
    ai = ScriptedRun([petition()])
    _, _, report = run(data, ai, *args)
    assert ai.calls == [] and "has changed since" in subject(report, "test-history")["notes"][0]


def test_a_second_program_on_the_same_run_is_refused(data, capsys) -> None:
    pytest.importorskip("fcntl")
    ai = ScriptedRun([cart()])
    with only_one(data.parent / "runs" / "one"):
        code, _, _ = run(data, ai, "--course", PHYSICS, *WORK)
    assert code == 2 and ai.calls == [] and "Another program" in capsys.readouterr().out


def test_an_odd_reply_that_breaks_the_code_costs_one_problem_not_the_run(data, monkeypatch) -> None:
    real = agent_test.typing_trouble

    def odd(problem):
        if problem.title == "Shoving a loaded cart":
            raise OverflowError("too big")
        return real(problem)

    monkeypatch.setattr(agent_test, "typing_trouble", odd)
    args = (
        "--course", PHYSICS, "--course", "test-history", "--count", "1",
        "--lesson", "3_2_work", "--lesson", "1_1_protest",
    )  # fmt: skip
    for ai in (ScriptedRun([cart(), petition()]), ScriptedRun([cart(), petition()])):
        code, folder, report = run(data, ai, *args)
        assert code == 0
        (build,) = subject(report, PHYSICS)["builds"]
        assert build["status"] == "dropped"
        assert "OverflowError: too big (test_agent_test.py, odd)" in build["tries"][-1][0]
        assert "code_broke" in {row["cause"] for row in report["causes"]}
        assert not (folder / "courses" / PHYSICS / "problems.json").exists()
        assert [b["status"] for b in subject(report, "test-history")["builds"]] == ["passed"]
    assert ai.calls == []


def test_a_subject_that_breaks_the_code_does_not_stop_the_next_one(data, monkeypatch) -> None:
    real = agent_test.brainstorm

    def broken(ai, course, *args, **kwargs):
        if course.id == json.loads((data / PHYSICS / "course.json").read_text())["id"]:
            raise RecursionError("too deep")
        return real(ai, course, *args, **kwargs)

    monkeypatch.setattr(agent_test, "brainstorm", broken)
    code, _, report = run(
        data, ScriptedRun([petition()]), "--course", PHYSICS, "--course", "test-history",
        "--count", "1", "--lesson", "3_2_work", "--lesson", "1_1_protest",
    )  # fmt: skip
    assert code == 0 and "RecursionError: too deep" in subject(report, PHYSICS)["stopped"]
    assert subject(report, "test-history")["builds"][0]["status"] == "passed"


def test_a_new_subject_named_like_a_course_never_replaces_it(data) -> None:
    for name, order in (("topic-first", 1), ("course-first", -1)):
        ai = ScriptedRun([])
        ai.outline = outlined(PHYSICS)
        args = [("--topic", "Physics C"), ("--course", PHYSICS)][::order]
        _, folder, _ = run(data, ai, *args[0], *args[1], "--count", "1", *WORK, name=name)
        copy = json.loads((folder / "courses" / PHYSICS / "course.json").read_text())
        assert copy["title"] != "Algebra 1" and len(copy["problems"]) == 4
        assert [course["title"] for course in topics(folder)] == ["Algebra 1"]


def test_two_new_subjects_are_kept_apart(data) -> None:
    ai = ScriptedRun([])
    ai.outline = outlined()
    _, folder, _ = run(data, ai, "--topic", "Algebra 1", "--topic", "algebra 1!", "--count", "1")
    assert len(topics(folder)) == 2


@pytest.mark.parametrize("mode", ["--free", "--students-only", "--calibrate"])
def test_a_new_subject_with_nothing_written_costs_nothing(data, mode) -> None:
    ai = ScriptedRun([])
    ai.outline = outlined()
    file = {"--free": "free", "--students-only": "students", "--calibrate": "calibration"}[mode]
    _, _, report = run(data, ai, "--topic", "Algebra 1", mode, file=f"report-{file}.json")
    assert ai.calls == [] and "without --free" in subject(report, "Algebra 1")["stopped"]


def test_the_free_checks_read_back_an_outline_already_paid_for(data) -> None:
    ai = ScriptedRun([])
    ai.outline, ai.model, ai.check_model = outlined(), "a-model", "another-model"
    run(data, ai, "--topic", "Algebra 1", "--count", "1")
    _, _, report = run(data, None, "--topic", "Algebra 1", "--free", file="report-free.json")
    each = subject(report, "Algebra 1")
    assert each["title"] == "Algebra 1" and each["stopped"] == ""


def test_calibrating_with_nothing_to_spoil_says_so(data) -> None:
    ai = ScriptedRun([])
    _, _, report = run(
        data, ai, "--course", "test-history", "--calibrate", file="report-calibration.json"
    )
    assert "no hand-written problem" in subject(report, "test-history")["stopped"]


def test_a_saved_file_that_cannot_be_read_is_noted_and_passed_over(data) -> None:
    (data / "generated" / PHYSICS).mkdir(parents=True)
    (data / "generated" / PHYSICS / "problems.json").write_bytes(b"\xff\xfe\x00[")
    code, _, report = run(
        data, None, "--course", PHYSICS, "--course", "test-history", "--free",
        file="report-free.json",
    )  # fmt: skip
    assert code == 0 and "could not be read" in subject(report, PHYSICS)["notes"][0]
    assert subject(report, PHYSICS)["clues"] and subject(report, "test-history")


def test_another_subject_under_the_same_name_keeps_the_first_report(data, capsys) -> None:
    run(data, ScriptedRun([cart()]), "--course", PHYSICS, *WORK, "--count", "1")
    _, folder, report = run(data, ScriptedRun([]), "--course", "test-history", "--count", "1")
    assert [s["name"] for s in report["results"]["subjects"]] == ["test-history"]
    (kept,) = folder.glob("report-2*.json")
    assert subject(json.loads(kept.read_text()), PHYSICS)["builds"]
    assert kept.with_suffix(".md").exists() and kept.stem in capsys.readouterr().out
    # The same command with more money is the same run going on: nothing to keep.
    run(data, ScriptedRun([]), "--course", "test-history", "--count", "1", budget="9")
    assert len(list(folder.glob("report-2*.json"))) == 1

    # Both together under that name: nothing is paid for twice, and no report is lost.
    ai = ScriptedRun([cart()])
    both = ("--course", PHYSICS, "--course", "test-history", *WORK, "--lesson", "1_1_protest")
    _, _, report = run(data, ai, *both, "--count", "1")
    assert [s["name"] for s in report["results"]["subjects"]] == [PHYSICS, "test-history"]
    assert "write" not in ai.calls and subject(report, PHYSICS)["walks"][0]["complete"]
    assert len(list(folder.glob("report-2*.json"))) == 2


# The money.


def test_a_reply_that_goes_past_the_budget_is_kept_not_paid_for_twice(data, monkeypatch) -> None:
    """With the real client class and a stand-in for the connection: the first call costs
    more than expected and more than is left."""
    sent = []

    def create(**request):
        sent.append(request)
        usage = SimpleNamespace(input_tokens=60_000, output_tokens=0)  # $0.06
        return SimpleNamespace(usage=usage, output_text=json.dumps({"ideas": []}))

    def client(settings):
        budget = float(settings["GENERATE_BUDGET_USD"])
        assert budget == pytest.approx(0.05 + CLIENT_ROOM_USD - paid)
        made = OpenAIClient("k", "m", "m", budget, 1.0, 1.0)
        made._client = SimpleNamespace(responses=SimpleNamespace(create=create))
        return made

    monkeypatch.setattr(agent_test, "client_from_env", client)
    monkeypatch.setattr(agent_test, "read_env_file", lambda path: {})
    args = ("--course", PHYSICS, *WORK, "--count", "1")
    paid = 0
    _, _, report = run(data, None, *args, budget="0.05")
    assert report["results"]["spent"] == pytest.approx(0.06) and len(sent) == 1
    paid = 0.05  # nothing is left
    run(data, None, *args, budget="0.05")
    assert len(sent) == 1  # read back, not sent again


def test_what_one_subject_leaves_over_goes_to_the_next(data) -> None:
    ai = ScriptedRun([petition()], price=0.03)  # no idea fits physics: it spends $0.03
    _, _, report = run(
        data, ai, "--course", PHYSICS, "--course", "test-history", "--count", "1",
        "--lesson", "3_2_work", "--lesson", "1_1_protest", budget="0.90",
    )  # fmt: skip
    physics, history = subject(report, PHYSICS), subject(report, "test-history")
    assert physics["build_cost"] < 0.10
    assert history["build_cost"] + history["walk_cost"] > 0.45  # more than half of it
    assert history["walks"][0]["complete"]


def test_the_second_of_three_subjects_gets_its_third_and_no_more(data) -> None:
    shutil.copytree(data / PHYSICS, data / "more-physics")
    ai = ScriptedRun([cart(), petition()], price=0.03)
    _, _, report = run(
        data, ai, "--course", PHYSICS, "--course", "more-physics", "--course", "test-history",
        "--count", "1", "--lesson", "3_2_work", "--lesson", "1_1_protest", budget="0.90",
    )  # fmt: skip
    spent = [s["build_cost"] + s["walk_cost"] for s in report["results"]["subjects"]]
    assert 0.2 < spent[0] <= 0.30 + 1e-9 and 0.2 < spent[1] <= 0.61 - spent[0]
    assert subject(report, "test-history")["builds"][0]["status"] == "passed"


# What feeds the report.


def test_faults_of_old_problems_stay_out_of_a_report_on_new_ones(data, unfair_marks) -> None:
    args = ("--course", PHYSICS, *WORK, "--count", "1")
    _, _, report = run(data, ScriptedRun([cart()]), *args)
    assert {row["problem"] for row in subject(report, PHYSICS)["typing"]} == {
        "shoving_a_loaded_cart"
    }
    _, _, free = run(data, None, "--course", PHYSICS, "--free", file="report-free.json")
    old = {row["problem"] for row in subject(free, PHYSICS)["typing"]}
    assert len(old) > 1 and "shoving_a_loaded_cart" not in old
    assert "unfair_mark" in {row["cause"] for row in free["causes"]}


def test_problems_the_ai_wrote_are_walked_before_the_hand_written(data) -> None:
    run(data, ScriptedRun([cart()]), "--course", PHYSICS, *WORK, "--count", "1", "--build-only")
    ai = ScriptedRun(saved=[cart()])
    _, _, report = run(
        data, ai, "--course", PHYSICS, "--students-only", *WORK, "--count", "1",
        file="report-students.json",
    )  # fmt: skip
    assert [w["generated"] for w in subject(report, PHYSICS)["walks"]] == [True]


def test_a_problem_with_nothing_to_skip_never_gets_the_impatient_student() -> None:
    short = real_problem("push_cart")
    short.prompt = short.prompt.replace(". ", ", and ")
    assert "impatient" not in agent_test._fitting_profiles(short)
    short.prompt = f"It is red. {short.prompt}"
    assert agent_test._fitting_profiles(short) == agent_test.PROFILES


def test_a_lesson_named_for_a_course_does_not_stop_a_new_subject_beside_it(data) -> None:
    """The lessons of a new subject have no ids to name until its outline is drafted."""
    ai = ScriptedRun([cart()])
    ai.outline = outlined()
    both = ("--course", PHYSICS, "--topic", "Algebra 1", *WORK, "--count", "1")
    _, _, report = run(data, ai, *both)
    algebra = subject(report, "Algebra 1")
    assert algebra["stopped"] == "" and algebra["build_cost"] > 0
    assert any("none of its lessons was named" in note for note in algebra["notes"])
    # On its own, a name that fits nothing is a mistake, and stops before the next call.
    _, _, report = run(data, ScriptedRun([]), "--topic", "Algebra 1", *WORK, "--count", "1")
    assert "1_1_slope" in subject(report, "Algebra 1")["stopped"]
