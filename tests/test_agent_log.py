"""Checks for the log every AI call of an agent test run goes through (step T7k):
a run that is cut off keeps its exact cost, and going on never pays twice."""

import json

import pytest

from practice_engine.agent_log import FIRST_GUESS_USD, LoggedAI, RunInUse, only_one
from practice_engine.ai import CHECK_ROLES, ROLES, AIUnavailable, BudgetExceeded, FakeAI

SCHEMA = {"type": "object"}


class PaidFake(FakeAI):
    """A FakeAI whose every call costs `price`, like the real service."""

    def __init__(self, replies, price: float = 0.01) -> None:
        super().__init__(replies)
        self.price = price

    def ask(self, role, system, user, schema, *, images=()):
        self.spent_usd += self.price
        return super().ask(role, system, user, schema, images=images)


def echo(price: float = 0.01) -> PaidFake:
    return PaidFake({"solve": lambda user: {"said": user}, "write": lambda u: {"w": u}}, price)


def test_the_student_is_a_role_checked_by_the_check_model() -> None:
    assert "student" in ROLES and "student" in CHECK_ROLES


def test_every_call_and_its_cost_is_on_disk_before_the_next_one(tmp_path) -> None:
    path = tmp_path / "calls.jsonl"
    ai = LoggedAI(echo(), path, 1.0)
    ai.at(subject="physics", stage="build", problem="cart")

    ai.ask("solve", "s", "one", SCHEMA)

    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["event"] for line in lines] == ["asked", "answered"]
    assert lines[1]["cost"] == pytest.approx(0.01) and lines[1]["reply"] == {"said": "one"}
    assert lines[0]["subject"] == "physics" and lines[0]["problem"] == "cart"
    assert ai.spent_usd == pytest.approx(0.01)


def test_going_on_after_a_cut_off_run_pays_only_for_what_is_new(tmp_path) -> None:
    path = tmp_path / "calls.jsonl"
    first = LoggedAI(echo(), path, 1.0)
    first.ask("solve", "s", "one", SCHEMA)

    service = echo()
    again = LoggedAI(service, path, 1.0)
    assert again.ask("solve", "s", "one", SCHEMA) == {"said": "one"}
    assert service.calls == []  # read from the log
    again.ask("solve", "s", "two", SCHEMA)
    assert [user for _, user in service.calls] == ["two"]
    assert again.spent_usd == pytest.approx(0.02)  # both runs together


def test_the_same_question_asked_three_times_is_three_calls(tmp_path) -> None:
    # A fixed problem is solved three times with the same words on purpose.
    path = tmp_path / "calls.jsonl"
    replies = [{"n": 1}, {"n": 2}, {"n": 3}]
    first = LoggedAI(PaidFake({"solve": replies}), path, 1.0)
    assert [first.ask("solve", "s", "u", SCHEMA)["n"] for _ in range(3)] == [1, 2, 3]

    again = LoggedAI(PaidFake({}), path, 1.0)
    assert [again.ask("solve", "s", "u", SCHEMA)["n"] for _ in range(3)] == [1, 2, 3]


def test_a_changed_prompt_schema_or_picture_is_asked_again(tmp_path) -> None:
    path = tmp_path / "calls.jsonl"
    LoggedAI(echo(), path, 1.0).ask("solve", "s", "u", SCHEMA)
    service = echo()
    ai = LoggedAI(service, path, 1.0)
    ai.ask("solve", "new", "u", SCHEMA)
    ai.ask("solve", "s", "u", {"type": "array"})
    ai.ask("solve", "s", "u", SCHEMA, images=[(b"x", "image/png")])
    assert len(service.calls) == 3


def test_the_budget_counts_earlier_runs_and_stops_before_the_call(tmp_path) -> None:
    path = tmp_path / "calls.jsonl"
    LoggedAI(echo(0.06), path, 0.10).ask("solve", "s", "one", SCHEMA)
    service = echo(0.06)
    again = LoggedAI(service, path, 0.10)
    with pytest.raises(BudgetExceeded, match=r"\$0\.10"):
        again.ask("solve", "s", "two", SCHEMA)  # 0.06 + a call like the last one
    assert service.calls == []
    assert again.ask("solve", "s", "one", SCHEMA) == {"said": "one"}  # the log stays free


def test_no_budget_means_no_call_at_all(tmp_path) -> None:
    service = echo()
    with pytest.raises(BudgetExceeded):
        LoggedAI(service, tmp_path / "calls.jsonl", 0).ask("solve", "s", "u", SCHEMA)
    assert service.calls == []


def test_one_subject_cannot_use_up_the_others_share(tmp_path) -> None:
    ai = LoggedAI(echo(0.05), tmp_path / "calls.jsonl", 0.30)
    ai.at(subject="history")
    ai.limits["history"] = 0.10
    ai.ask("solve", "s", "1", SCHEMA)
    ai.ask("solve", "s", "2", SCHEMA)
    with pytest.raises(BudgetExceeded, match="history"):
        ai.ask("solve", "s", "3", SCHEMA)
    ai.at(subject="physics")
    ai.ask("solve", "s", "3", SCHEMA)
    assert ai.spent_on(subject="history") == pytest.approx(0.10)
    assert ai.spent_on(subject="physics") == pytest.approx(0.05)


def test_a_failed_call_keeps_its_cost_and_is_tried_again_next_time(tmp_path) -> None:
    path = tmp_path / "calls.jsonl"

    def down(user: str) -> dict:
        raise AIUnavailable("The service is down.")

    ai = LoggedAI(PaidFake({"solve": down}, 0.02), path, 1.0)
    with pytest.raises(AIUnavailable):
        ai.ask("solve", "s", "u", SCHEMA)
    assert ai.spent_usd == pytest.approx(0.02)  # it was paid for, reply or not
    again = LoggedAI(echo(0.01), path, 1.0)
    assert again.ask("solve", "s", "u", SCHEMA) == {"said": "u"}
    assert again.spent_usd == pytest.approx(0.03)


def test_a_call_cut_off_in_the_middle_is_counted_not_forgotten(tmp_path) -> None:
    path = tmp_path / "calls.jsonl"
    ai = LoggedAI(echo(0.02), path, 1.0)
    ai.ask("solve", "s", "one", SCHEMA)
    ai.ask("solve", "s", "two", SCHEMA)
    # The computer went off during the second call: "asked", half a line, no reply.
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:3]) + "\n" + lines[3][:20])

    again = LoggedAI(echo(0.02), path, 1.0)
    assert again.cut_off == 1
    assert again.spent_usd == pytest.approx(0.02 + FIRST_GUESS_USD)  # a guess, on the safe side
    again.ask("solve", "s", "two", SCHEMA)
    # The half line did not spoil the ones after it.
    assert LoggedAI(echo(), path, 1.0).spent_usd == pytest.approx(0.04 + FIRST_GUESS_USD)


def test_it_remembers_the_replies_of_this_run_with_their_problem(tmp_path) -> None:
    path = tmp_path / "calls.jsonl"
    LoggedAI(echo(), path, 1.0).ask("write", "s", "draft", SCHEMA)
    ai = LoggedAI(echo(), path, 1.0)
    ai.at(subject="physics", stage="build", problem="cart")
    ai.ask("write", "s", "draft", SCHEMA)  # from the log, and still remembered
    assert ai.replies("write", problem="cart") == [{"w": "draft"}]
    assert ai.replies("write", problem="other") == []


def test_an_odd_line_break_inside_a_reply_does_not_lose_the_call(tmp_path) -> None:
    path = tmp_path / "calls.jsonl"
    odd = "one\u2028two\x85three"  # characters some programs treat as a new line
    LoggedAI(echo(), path, 1.0).ask("solve", "s", odd, SCHEMA)
    assert LoggedAI(PaidFake({}), path, 1.0).ask("solve", "s", odd, SCHEMA) == {"said": odd}


def test_a_call_stopped_by_hand_may_still_be_billed_so_it_is_not_free(tmp_path) -> None:
    path = tmp_path / "calls.jsonl"

    def stopped(user: str) -> dict:
        raise KeyboardInterrupt

    ai = LoggedAI(FakeAI({"solve": stopped}), path, 1.0)
    with pytest.raises(KeyboardInterrupt):
        ai.ask("solve", "s", "u", SCHEMA)
    for each in (ai, LoggedAI(echo(), path, 1.0)):  # now, and read back
        assert each.spent_usd == pytest.approx(FIRST_GUESS_USD) and each.cut_off == 1
    LoggedAI(echo(0.01), path, 1.0).ask("solve", "s", "u", SCHEMA)
    # The guess is not taken for the price of a real call, or this one would not fit.
    again = LoggedAI(echo(0.01), path, FIRST_GUESS_USD + 0.025)
    assert again.ask("solve", "s", "two", SCHEMA) == {"said": "two"}


def test_only_one_program_works_on_a_run_at_a_time(tmp_path) -> None:
    pytest.importorskip("fcntl")
    with only_one(tmp_path / "run"):
        with pytest.raises(RunInUse, match="--run"):
            with only_one(tmp_path / "run"):
                pass
        with only_one(tmp_path / "other"):  # another run is free
            pass
    with only_one(tmp_path / "run"):  # and this one is again, afterwards
        pass


def test_two_logs_on_one_file_never_mix_up_their_calls(tmp_path) -> None:
    path = tmp_path / "calls.jsonl"
    one, two = LoggedAI(echo(), path, 1.0), LoggedAI(echo(), path, 1.0)
    one.ask("solve", "s", "one", SCHEMA)
    two.ask("solve", "s", "two", SCHEMA)
    both = LoggedAI(PaidFake({}), path, 1.0)
    assert both.spent_usd == pytest.approx(0.02)
    assert both.ask("solve", "s", "one", SCHEMA) == {"said": "one"}
    assert both.ask("solve", "s", "two", SCHEMA) == {"said": "two"}
