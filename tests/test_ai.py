"""Checks for the one small interface to the AI service (step T7b).

No test here reaches the real service: the fake AI replays scripted replies, and the
OpenAI client is given a stand-in for the library's own client.
"""

import json
import os
from types import SimpleNamespace

import httpx2 as httpx
import openai
import pytest

from practice_engine.ai import (
    AIConfigError,
    AIUnavailable,
    BudgetExceeded,
    FakeAI,
    OpenAIClient,
    client_from_env,
    load_env_file,
)

SETTINGS = {
    "OPENAI_API_KEY": "k",
    "OPENAI_MODEL": "m",
    "OPENAI_PRICE_IN_PER_M": "1",
    "OPENAI_PRICE_OUT_PER_M": "2",
}
REQUEST = httpx.Request("POST", "https://api.openai.com/v1/responses")


def test_the_fake_ai_replays_its_replies_and_records_calls() -> None:
    ai = FakeAI({"ideas": [{"ideas": []}]})

    assert ai.ask("ideas", "sys", "lesson text", {}) == {"ideas": []}
    assert ai.calls == [("ideas", "lesson text")]
    assert ai.spent_usd == 0.0
    with pytest.raises(AssertionError, match="no reply left for role 'ideas'"):
        ai.ask("ideas", "sys", "again", {})


def test_the_fake_ai_can_work_out_a_reply_from_what_it_is_asked() -> None:
    ai = FakeAI({"solve": lambda user: {"answers": [user.upper()]}})

    assert ai.ask("solve", "sys", "abc", {}) == {"answers": ["ABC"]}
    assert ai.ask("solve", "sys", "de", {}) == {"answers": ["DE"]}


@pytest.mark.parametrize("missing", list(SETTINGS))
def test_a_missing_setting_is_named_in_plain_words(missing: str) -> None:
    env = SETTINGS | {missing: ""}

    with pytest.raises(AIConfigError, match=missing):
        client_from_env(env)


def test_a_price_that_is_not_a_number_is_named() -> None:
    with pytest.raises(AIConfigError, match="OPENAI_PRICE_IN_PER_M"):
        client_from_env(SETTINGS | {"OPENAI_PRICE_IN_PER_M": "two dollars"})


def test_the_optional_settings_have_safe_defaults() -> None:
    ai = client_from_env(SETTINGS)

    assert ai.check_model == "m"  # the checks use the same model unless told otherwise
    assert ai.budget_usd == 10.0
    assert client_from_env(SETTINGS | {"OPENAI_CHECK_MODEL": "c"}).check_model == "c"


def test_spending_is_counted_and_stops_at_the_budget() -> None:
    ai = OpenAIClient("k", "m", "m", budget_usd=0.01, price_in_per_m=1.0, price_out_per_m=2.0)

    ai._charge(1000, 1000)  # $0.001 + $0.002
    assert ai.spent_usd == pytest.approx(0.003)
    with pytest.raises(BudgetExceeded, match="budget"):
        ai._charge(4000, 2000)  # would reach $0.011


def test_the_env_file_is_read_without_overwriting(tmp_path, monkeypatch) -> None:
    (tmp_path / ".env").write_text("# note\nOPENAI_MODEL=from-file\n\nGENERATE_BUDGET_USD=3\n")
    monkeypatch.setenv("OPENAI_MODEL", "already-set")
    # Set, then removed, so the test puts the setting back as it was when it ends.
    monkeypatch.setenv("GENERATE_BUDGET_USD", "")
    monkeypatch.delenv("GENERATE_BUDGET_USD")

    load_env_file(tmp_path / ".env")

    assert os.environ["OPENAI_MODEL"] == "already-set"
    assert os.environ["GENERATE_BUDGET_USD"] == "3"


def test_a_missing_env_file_is_not_an_error(tmp_path) -> None:
    load_env_file(tmp_path / "nothing-here.env")


# The OpenAI client, with a stand-in for the library's own client.


class StandIn:
    """Plays the library's client: each call takes the next item of `outcomes`, which
    is either a reply text (with 1000 tokens in and 500 out) or an error to raise."""

    def __init__(self, outcomes: list) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **arguments):
        self.calls.append(arguments)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        usage = SimpleNamespace(input_tokens=1000, output_tokens=500)
        return SimpleNamespace(output_text=outcome, usage=usage)


# The waits before each retry, recorded instead of slept.
ai_waits: list[float] = []


def stood_in(outcomes: list, budget_usd: float = 1.0) -> tuple[OpenAIClient, StandIn]:
    ai = OpenAIClient("k", "main", "checker", budget_usd, price_in_per_m=1.0, price_out_per_m=2.0)
    stand_in = StandIn(outcomes)
    ai._client = stand_in
    ai._sleep = lambda seconds: ai_waits.append(seconds)
    ai_waits.clear()
    return ai, stand_in


def test_a_reply_is_read_and_paid_for() -> None:
    ai, stand_in = stood_in(['{"ideas": ["a", "b"]}'])

    reply = ai.ask("ideas", "You write problems.", "Lesson 3.2", {"type": "object"})

    assert reply == {"ideas": ["a", "b"]}
    assert ai.spent_usd == pytest.approx(0.002)  # $0.001 in + $0.001 out
    sent = stand_in.calls[0]
    assert sent["model"] == "main"
    assert sent["instructions"] == "You write problems."
    assert sent["input"] == "Lesson 3.2"
    assert sent["text"]["format"]["type"] == "json_schema"
    assert sent["text"]["format"]["strict"] is True


def test_the_checks_use_the_check_model() -> None:
    ai, stand_in = stood_in(["{}", "{}", "{}"])

    for role in ("solve", "review", "write"):
        ai.ask(role, "sys", "user", {"type": "object"})

    assert [call["model"] for call in stand_in.calls] == ["checker", "checker", "main"]


def test_service_errors_are_retried_then_reported_plainly() -> None:
    down = openai.APIConnectionError(request=REQUEST)
    ai, stand_in = stood_in([down, down, down, down])

    with pytest.raises(AIUnavailable, match="OpenAI"):
        ai.ask("ideas", "sys", "user", {"type": "object"})

    assert len(stand_in.calls) == 4  # the first try and 3 retries
    # Real runs on 2026-12-16 lost three runs to short outages, so it waits longer.
    assert ai_waits == [5, 20, 60]


@pytest.mark.parametrize("code", ["credit_balance_exhausted", "insufficient_quota"])
def test_an_account_with_no_credit_stops_at_once_and_says_so(code: str) -> None:
    # Real run, 2026-12-16: OpenAI answers "no credits remaining" with the same code
    # as "too busy", and it was reported as an outage after 85 seconds of retries.
    response = httpx.Response(429, request=REQUEST)
    empty = openai.RateLimitError("No credit.", response=response, body={"code": code})
    ai, stand_in = stood_in([empty, empty, empty, empty])

    with pytest.raises(AIUnavailable, match="no credit left"):
        ai.ask("ideas", "sys", "user", {"type": "object"})

    assert len(stand_in.calls) == 1
    assert ai_waits == []


def test_a_key_at_its_own_spending_limit_stops_at_once_and_says_so() -> None:
    # Real run, 2026-12-22: the key's own limit came back as "could not be reached or was
    # overloaded", after 4 tries, while the service was fine.
    response = httpx.Response(429, request=REQUEST)
    body = {"code": "api_key_spend_limit_exceeded", "type": "insufficient_quota"}
    full = openai.RateLimitError("Limit reached.", response=response, body=body)
    ai, stand_in = stood_in([full, full, full, full])

    with pytest.raises(AIUnavailable, match="spending limit"):
        ai.ask("ideas", "sys", "user", {"type": "object"})

    assert len(stand_in.calls) == 1 and ai_waits == []


def test_any_other_out_of_money_error_stops_at_once_too() -> None:
    response = httpx.Response(429, request=REQUEST)
    body = {"code": "a_new_name", "type": "insufficient_quota"}
    empty = openai.RateLimitError("Out.", response=response, body=body)
    ai, stand_in = stood_in([empty, empty])

    with pytest.raises(AIUnavailable, match="no credit left"):
        ai.ask("ideas", "sys", "user", {"type": "object"})

    assert len(stand_in.calls) == 1


def test_a_service_error_that_clears_up_is_not_noticed() -> None:
    down = openai.APIConnectionError(request=REQUEST)
    ai, _ = stood_in([down, '{"ok": true}'])

    assert ai.ask("ideas", "sys", "user", {"type": "object"}) == {"ok": True}
    assert ai_waits == [5]


def test_an_unreadable_reply_is_paid_for_and_retried() -> None:
    ai, _ = stood_in(["not json", '{"ok": true}'])

    assert ai.ask("ideas", "sys", "user", {"type": "object"}) == {"ok": True}
    assert ai.spent_usd == pytest.approx(0.004)  # both replies cost money


def test_a_refused_key_is_a_settings_problem_and_not_retried() -> None:
    refused = openai.AuthenticationError(
        "Incorrect API key", response=httpx.Response(401, request=REQUEST), body=None
    )
    ai, stand_in = stood_in([refused])

    with pytest.raises(AIConfigError, match="OPENAI_API_KEY"):
        ai.ask("ideas", "sys", "user", {"type": "object"})
    assert len(stand_in.calls) == 1


def test_nothing_is_asked_once_the_budget_is_spent() -> None:
    ai, stand_in = stood_in(['{"ok": true}', '{"ok": true}'], budget_usd=0.002)

    ai.ask("ideas", "sys", "user", {"type": "object"})  # spends exactly $0.002
    with pytest.raises(BudgetExceeded):
        ai.ask("ideas", "sys", "user", {"type": "object"})
    assert len(stand_in.calls) == 1


def test_an_unknown_role_is_refused() -> None:
    ai, stand_in = stood_in([])

    with pytest.raises(ValueError, match="role"):
        ai.ask("dance", "sys", "user", {"type": "object"})
    assert stand_in.calls == []


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_a_budget_or_price_that_is_not_a_real_amount_is_refused(value) -> None:
    for name in ("GENERATE_BUDGET_USD", "OPENAI_PRICE_IN_PER_M", "OPENAI_PRICE_OUT_PER_M"):
        with pytest.raises(AIConfigError, match=name):
            client_from_env(SETTINGS | {name: value})


# Pictures sent with a request (T7h6): the AI looks at the picture itself.

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 20


def test_the_fake_ai_records_the_images_it_was_sent() -> None:
    ai = FakeAI({"picture_look": [{"fits": True}], "ideas": [{"ideas": []}]})

    ai.ask("picture_look", "sys", "look", {}, images=[(PNG, "image/png")])
    ai.ask("ideas", "sys", "lesson", {})

    assert ai.images == [[(PNG, "image/png")], []]
    assert ai.calls == [("picture_look", "look"), ("ideas", "lesson")]


def test_a_picture_is_sent_as_an_image_with_the_text() -> None:
    ai, stand_in = stood_in(['{"fits": true}'])

    ai.ask("picture_look", "sys", "Does it fit?", {"type": "object"}, images=[(PNG, "image/png")])

    (message,) = stand_in.calls[0]["input"]
    assert message["role"] == "user"
    text, image = message["content"]
    assert text == {"type": "input_text", "text": "Does it fit?"}
    assert image["type"] == "input_image"
    assert image["image_url"].startswith("data:image/png;base64,")
    assert image["detail"] == "high"


def test_without_pictures_the_input_stays_plain_text() -> None:
    ai, stand_in = stood_in(['{"ok": true}'])

    ai.ask("solve", "sys", "Lesson 3.2", {"type": "object"}, images=[])

    assert stand_in.calls[0]["input"] == "Lesson 3.2"


def test_an_image_of_an_unknown_kind_is_refused() -> None:
    ai, stand_in = stood_in(['{"ok": true}'])

    with pytest.raises(ValueError, match="picture"):
        ai.ask(
            "picture_look", "sys", "look", {"type": "object"}, images=[(b"%PDF", "application/pdf")]
        )
    assert stand_in.calls == []


def test_the_picture_roles_are_known() -> None:
    ai, _ = stood_in(['{"ok": true}', '{"ok": true}'])

    for role in ("picture_plan", "picture_look"):
        assert ai.ask(role, "sys", "user", {"type": "object"}) == {"ok": True}


def test_a_refused_request_is_its_own_kind_of_unavailable() -> None:
    # Found in review (2026-12-16): the service refuses some pictures (a moving GIF),
    # and the caller may pass over that one picture and go on.
    from practice_engine.ai import AIRefused

    refused = openai.BadRequestError(
        "Invalid image", response=httpx.Response(400, request=REQUEST), body=None
    )
    ai, stand_in = stood_in([refused])

    with pytest.raises(AIRefused, match="400"):
        ai.ask("ideas", "sys", "user", {"type": "object"})
    assert issubclass(AIRefused, AIUnavailable) and len(stand_in.calls) == 1


# Real run (2026-12-21): one request got no reply, and with the library's 10-minute wait
# and 3 retries the run hung for 40 minutes before it stopped.


def test_each_request_waits_a_limited_time_for_its_reply() -> None:
    from practice_engine.ai import REPLY_TIMEOUT

    ai, stand_in = stood_in(["{}"])
    ai.ask("ideas", "sys", "user", {"type": "object"})
    waits = stand_in.calls[0]["timeout"]
    assert waits.read == REPLY_TIMEOUT <= 300
    # A plain 300 would also wait 300 seconds to connect (review, 2026-12-22).
    assert waits.connect <= 10


def test_a_reply_that_never_comes_stops_the_run_after_two_waits() -> None:
    slow = openai.APITimeoutError(request=REQUEST)
    ai, stand_in = stood_in([slow, slow, "{}"])

    with pytest.raises(AIUnavailable, match="too long"):
        ai.ask("ideas", "sys", "user", {"type": "object"})

    assert len(stand_in.calls) == 2


def test_one_slow_reply_is_tried_again() -> None:
    slow = openai.APITimeoutError(request=REQUEST)
    ai, stand_in = stood_in([slow, '{"a": 1}'])

    assert ai.ask("ideas", "sys", "user", {"type": "object"}) == {"a": 1}


# Money and stops (review, 2026-12-22).


def no_connection() -> openai.APITimeoutError:
    """The library's error when it never even connected, as it raises it."""
    error = openai.APITimeoutError(request=REQUEST)
    error.__cause__ = httpx.ConnectTimeout("timed out")
    return error


def test_a_connection_never_made_is_tried_again_like_an_outage() -> None:
    ai, stand_in = stood_in([no_connection()] * 4)

    with pytest.raises(AIUnavailable, match="could not be reached"):
        ai.ask("ideas", "sys", "user", {"type": "object"})

    assert len(stand_in.calls) == 4 and ai_waits == [5, 20, 60]
    assert ai.unanswered == 0  # nothing was sent, so nothing can cost money


def test_mixed_failures_are_reported_as_they_were() -> None:
    down = openai.APIConnectionError(request=REQUEST)
    slow = openai.APITimeoutError(request=REQUEST)
    for outcomes in ([slow, down, slow], [down, down, down, slow]):
        ai, _ = stood_in(outcomes)
        with pytest.raises(AIUnavailable, match="too long") as stopped:
            ai.ask("ideas", "sys", "user", {"type": "object"})
        assert "in a row" not in str(stopped.value)


def test_a_request_with_no_reply_is_counted_and_said_beside_the_cost() -> None:
    from practice_engine.ai import spent_text

    ai, _ = stood_in([openai.APITimeoutError(request=REQUEST), "{}", "{}"])
    ai.ask("ideas", "sys", "user", {"type": "object"})

    assert ai.spent_usd == pytest.approx(0.002) and ai.unanswered == 1
    assert spent_text(ai) == "$0.00, plus 1 request with no reply (cost unknown)"
    assert spent_text(FakeAI({})) == "$0.00"


def test_every_paid_call_is_written_down_at_once(tmp_path) -> None:
    # A run cut off on 2026-12-21 lost its exact cost: a killed program cleans up nothing.
    ai, _ = stood_in(["{}", openai.APITimeoutError(request=REQUEST), "{}"])
    ai.spend_log = tmp_path / "generated" / "spending.jsonl"

    ai.ask("ideas", "sys", "user", {"type": "object"})
    ai.ask("solve", "sys", "user", {"type": "object"})

    lines = [json.loads(line) for line in ai.spend_log.read_text().splitlines()]
    assert [(line["role"], line["model"], line["replied"]) for line in lines] == [
        ("ideas", "main", True),
        ("solve", "checker", False),
        ("solve", "checker", True),
    ]
    assert [line["run_usd"] for line in lines] == pytest.approx([0.002, 0.002, 0.004])
    assert lines[0]["tokens_in"] == 1000 and lines[0]["tokens_out"] == 500
    assert lines[0]["seconds"] >= 0 and lines[0]["at"]
    assert "user" not in ai.spend_log.read_text()  # never what was asked


def test_a_reply_that_goes_over_the_budget_is_written_down_too(tmp_path) -> None:
    ai, _ = stood_in(["{}"], budget_usd=0.001)
    ai.spend_log = tmp_path / "spending.jsonl"
    with pytest.raises(BudgetExceeded):
        ai.ask("ideas", "sys", "user", {"type": "object"})
    (line,) = [json.loads(line) for line in ai.spend_log.read_text().splitlines()]
    assert line["replied"] and line["run_usd"] == pytest.approx(0.002)


def test_a_run_stopped_while_waiting_for_a_reply_says_its_cost_is_unknown(tmp_path) -> None:
    from practice_engine.ai import spent_text

    ai, _ = stood_in([KeyboardInterrupt()])
    ai.spend_log = tmp_path / "spending.jsonl"
    with pytest.raises(KeyboardInterrupt):
        ai.ask("ideas", "sys", "user", {"type": "object"})
    assert "1 request with no reply" in spent_text(ai)
    assert json.loads(ai.spend_log.read_text())["replied"] is False


def test_a_spending_log_that_cannot_be_written_never_stops_a_run(tmp_path) -> None:
    (tmp_path / "file").write_text("")
    ai, _ = stood_in(["{}"])
    ai.spend_log = tmp_path / "file" / "spending.jsonl"
    assert ai.ask("ideas", "sys", "user", {"type": "object"}) == {}


def test_the_real_client_keeps_its_spending_log_out_of_the_repo() -> None:
    log = client_from_env(SETTINGS).spend_log
    assert log.parts[-3:] == ("data", "generated", "spending.jsonl")  # ignored by Git


def test_the_budget_sentence_names_the_option_a_command_takes() -> None:
    ai, _ = stood_in([], budget_usd=0)
    with pytest.raises(BudgetExceeded, match="--budget"):
        ai.ask("ideas", "sys", "user", {"type": "object"})


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "two"])
def test_a_command_refuses_a_budget_that_is_not_an_amount(value: str) -> None:
    import argparse

    from practice_engine.ai import dollars

    assert dollars("0") == 0 and dollars("0.25") == 0.25
    with pytest.raises(argparse.ArgumentTypeError, match="dollars"):
        dollars(value)


@pytest.mark.parametrize("command", ["generate", "find_pictures", "find_sources", "outline"])
def test_every_paid_command_refuses_a_budget_below_zero(command: str, capsys) -> None:
    import importlib

    main = importlib.import_module(f"practice_engine.{command}").main
    lesson = ["--lesson", "1_1_x"] if command == "generate" else []
    with pytest.raises(SystemExit):
        main(["no-such-course", *lesson, "--budget=-1"], ai=FakeAI({}))
    assert "it must be a number of dollars" in capsys.readouterr().err
