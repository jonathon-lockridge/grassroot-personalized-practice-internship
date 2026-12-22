"""Checks for the agent test command (step T7k): it writes problems, walks students
through them, stays inside its budget, saves as it goes and can go on after a stop.
Everything the AI does is scripted; nothing reaches the real service."""

import json
import sys

import pytest
from agent_fakes import HISTORY_SOURCE, ScriptedRun
from ai_fakes import real_problem
from plain_course import REAL_COURSE
from test_sources import history_course, letter_problem

from practice_engine import agent_test
from practice_engine.agent_test import main, spread
from practice_engine.ai import AIUnavailable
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
    assert code == 130 and report["results"]["spent"] == pytest.approx(cut.spent_usd)
    assert (folder / "report.md").exists()

    again = ScriptedRun([cart()])
    _, _, finished = run(data, again, *args, name="cut")
    assert cut.spent_usd + again.spent_usd == pytest.approx(price)
    assert finished["results"]["spent"] == pytest.approx(price)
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


def test_the_free_checks_need_no_ai_and_no_settings(data, monkeypatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("the settings must not be read")

    monkeypatch.setattr(agent_test, "read_env_file", never)
    code, folder, report = run(data, None, "--course", PHYSICS, "--free", file="report-free.json")
    assert code == 0 and report["results"]["spent"] == 0
    assert subject(report, PHYSICS)["typing"] and subject(report, PHYSICS)["clues"]
    assert "marked WRONG" in (folder / "report-free.md").read_text()


def test_a_new_subject_gets_an_outline_first(data) -> None:
    ai = ScriptedRun([])
    ai.outline = {
        "fits": True,
        "why_not": "",
        "left_out": "",
        "step_kinds": ["number", "choice"],
        "source_based": False,
        "course": {
            "id": "algebra-1",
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
    code, folder, report = run(data, ai, "--topic", "Algebra 1", "--count", "1")
    assert code == 0 and ai.calls[:2] == ["outline", "ideas"]
    each = subject(report, "Algebra 1")
    assert each["title"] == "Algebra 1" and "no idea" in " ".join(each["notes"])
    assert (folder / "courses" / "algebra-1" / "course.json").exists()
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
