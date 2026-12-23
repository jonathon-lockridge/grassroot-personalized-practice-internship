"""The one small interface to the AI service that writes and checks practice problems (T7).

Every AI call in the project goes through `ask(role, system, user, schema)`: `system`
says what the AI is for, `user` is the request, and `schema` describes the shape of
JSON the reply must have. The reply comes back as that JSON. Keeping it this small
means the rest of the code never knows which service is behind it (decided 2026-11-29).
A call may also send pictures (`images=[(bytes, mime)]`), so the AI looks at the
picture itself instead of trusting its file name (decided 2026-12-16).

Two things answer `ask`:

- OpenAIClient: the real service, on my own OpenAI account. It counts what each call
  costs and stops at a spending limit, retries when the service is briefly down, and
  turns every failure into one plain sentence.
- FakeAI: a scripted stand-in for tests. It never touches the network or costs money.

Settings come from the environment (a private `.env` file, read by load_env_file),
never from code, so the key is never saved in the project. `.env.example` lists them.

How to read this file: see models.py. `Protocol` describes what a thing must be able
to do, without saying how; anything with a matching `ask` and `spent_usd` will do.
"""

import argparse
import base64
import json
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

# What each AI call is for. The checks ("solve", "review") may use a different model
# from the writing, so a second model checks the first one's work.
ROLES = (
    "outline",
    "ideas",
    "choose",
    "write",
    "solve",
    "review",
    "sources",
    "excerpt",
    "picture_plan",  # does a picture help this lesson, and what to search for
    "picture_look",  # sees one picture: does it fit, and what does it show
    "student",  # plays a student in the agent test runs (T7k)
)
CHECK_ROLES = ("solve", "review", "student")
# Seconds to wait before each retry when the service is down or overloaded.
# Real runs on 2026-12-16 lost three runs to outages of a few seconds, so the waits
# are longer than they were (2, 4, 8).
RETRY_WAITS = (5, 20, 60)
# The most seconds to wait for one reply, and how many replies that never come, to one
# question, stop a run. Real run (2026-12-21): a request got no reply, and with the
# library's own 10-minute wait and 3 retries the run hung for 40 minutes (decided
# 2026-12-21). Connecting at all is quick or not coming, and is retried as an outage.
REPLY_TIMEOUT = 300
CONNECT_TIMEOUT = 10
MAX_TIMEOUTS = 2
# The network library's names for a request that never reached the service, so it
# cannot have cost anything.
NEVER_SENT = ("ConnectTimeout", "ConnectError", "PoolTimeout")
# Every call's cost, one line each, written the moment it is known (review, 2026-12-22:
# a run cut off on 2026-12-21 lost its cost). In a folder Git ignores.
SPEND_LOG = Path(__file__).resolve().parents[2] / "data" / "generated" / "spending.jsonl"
# What OpenAI calls an account with no credit left.
NO_CREDIT_CODES = ("credit_balance_exhausted", "insufficient_quota")
# What it calls a key that has reached the spending limit set for that key.
KEY_LIMIT_CODE = "api_key_spend_limit_exceeded"
# The spending limit when GENERATE_BUDGET_USD is not set, in US dollars.
DEFAULT_BUDGET_USD = 10.0
# The kinds of picture the service can look at.
IMAGE_MIMES = ("image/jpeg", "image/png", "image/gif", "image/webp")

# A picture sent with a request: its bytes and its kind, like (b"...", "image/png").
Image = tuple[bytes, str]


class AIConfigError(RuntimeError):
    """A setting is missing or wrong, such as the key. Nothing was spent."""


class BudgetExceeded(RuntimeError):
    """The spending limit for this run is reached."""


class AIUnavailable(RuntimeError):
    """The AI service could not be reached or gave no usable reply, even after retries."""


class AIRefused(AIUnavailable):
    """The AI service refused this one request as it was sent (web error 400), such as
    a picture it cannot read. Another request may still work (review, 2026-12-16)."""


class AIClient(Protocol):
    """Anything that answers AI calls: OpenAIClient, or FakeAI in tests."""

    spent_usd: float

    def ask(
        self, role: str, system: str, user: str, schema: dict, *, images: Sequence[Image] = ()
    ) -> dict: ...


class FakeAI:
    """A scripted AI for tests. `replies` gives, for each role, either a list of
    replies (used up one per call) or a function that works out the reply from the
    `user` text. `calls` records each (role, user) asked, in order, `schemas` the
    shape each call asked for, and `images` the pictures each call sent (an empty list
    when none)."""

    def __init__(self, replies: dict[str, list[dict] | Callable[[str], dict]]) -> None:
        self.replies = {role: r if callable(r) else list(r) for role, r in replies.items()}
        self.calls: list[tuple[str, str]] = []
        self.schemas: list[dict] = []
        self.images: list[list[Image]] = []
        self.spent_usd = 0.0

    def ask(
        self, role: str, system: str, user: str, schema: dict, *, images: Sequence[Image] = ()
    ) -> dict:
        self.calls.append((role, user))
        self.schemas.append(schema)
        self.images.append(list(images))
        script = self.replies.get(role)
        if callable(script):
            return script(user)
        if not script:
            raise AssertionError(f"no reply left for role '{role}'")
        return script.pop(0)


class OpenAIClient:
    """The real AI service. Roles in CHECK_ROLES use `check_model`; the rest use
    `model`. Prices are dollars per million tokens (a token is a piece of a word),
    taken from OpenAI's pricing page into `.env`."""

    def __init__(
        self,
        api_key: str,
        model: str,
        check_model: str,
        budget_usd: float,
        price_in_per_m: float,
        price_out_per_m: float,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.check_model = check_model
        self.budget_usd = budget_usd
        self.price_in_per_m = price_in_per_m
        self.price_out_per_m = price_out_per_m
        self.spent_usd = 0.0
        self.unanswered = 0  # requests sent that got no reply, so their cost is unknown
        self.spend_log: Path | None = None  # where each call's cost is written, if anywhere
        self._client: Any = None  # the library's own client, made on the first call
        self._sleep: Callable[[float], None] = time.sleep  # tests replace this

    def ask(
        self, role: str, system: str, user: str, schema: dict, *, images: Sequence[Image] = ()
    ) -> dict:
        if role not in ROLES:
            raise ValueError(f"Unknown AI role '{role}'; the roles are {', '.join(ROLES)}.")
        request = _with_images(user, images)
        if self.spent_usd >= self.budget_usd:
            raise BudgetExceeded(self._budget_sentence())
        import openai  # here, not at the top, so nothing needs the library until a real call

        if self._client is None:
            # The library's own retries are off: this class retries, so it can count them.
            self._client = openai.OpenAI(api_key=self.api_key, max_retries=0)
        model = self.check_model if role in CHECK_ROLES else self.model
        problem = ""
        timeouts = 0
        for wait in (*RETRY_WAITS, None):  # None: the last try, with no retry after it
            started = time.monotonic()
            call = {"role": role, "model": model}
            try:
                response = self._client.responses.create(
                    timeout=openai.Timeout(REPLY_TIMEOUT, connect=CONNECT_TIMEOUT),
                    model=model,
                    instructions=system,
                    input=request,
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": role,
                            "schema": schema,
                            "strict": True,
                        }
                    },
                    store=False,  # OpenAI keeps no copy of the conversation
                )
            except openai.AuthenticationError as error:
                raise AIConfigError(
                    "OpenAI refused the key in OPENAI_API_KEY: check it in the .env file."
                ) from error
            except (openai.NotFoundError, openai.PermissionDeniedError) as error:
                raise AIConfigError(
                    f"OpenAI has no model '{model}' for this key: check OPENAI_MODEL and "
                    "OPENAI_CHECK_MODEL in the .env file."
                ) from error
            except openai.RateLimitError as error:
                # "No credit left" comes with the same code as "too busy"; waiting
                # will not help it (real run, 2026-12-16).
                body = error.body if isinstance(error.body, dict) else {}
                if body.get("code") == KEY_LIMIT_CODE:
                    raise AIUnavailable(
                        "The OpenAI key has reached its own spending limit, which is set on "
                        "OpenAI's API keys page. Nothing more can run until that changes."
                    ) from error
                if body.get("code") in NO_CREDIT_CODES or body.get("type") in NO_CREDIT_CODES:
                    raise AIUnavailable(
                        "The OpenAI account has no credit left: add credit on OpenAI's "
                        "billing page, then run again."
                    ) from error
                problem = "OpenAI could not be reached or was overloaded"
            except openai.APIConnectionError as error:  # a timeout is one kind of these
                problem = "OpenAI could not be reached or was overloaded"
                if type(error.__cause__).__name__ not in NEVER_SENT:
                    self.unanswered += 1
                    self._write_down(call, started, replied=False)
                    if isinstance(error, openai.APITimeoutError):
                        timeouts += 1
                        problem = "OpenAI took too long to reply"
                        if timeouts >= MAX_TIMEOUTS:
                            raise AIUnavailable(
                                f"{problem}, {timeouts} times. Try again later."
                            ) from error
            except KeyboardInterrupt:  # stopped while waiting: it may still be charged
                self.unanswered += 1
                self._write_down(call, started, replied=False)
                raise
            except openai.InternalServerError:
                problem = "OpenAI could not be reached or was overloaded"
            except openai.APIStatusError as error:
                refused = AIRefused if error.status_code == 400 else AIUnavailable
                raise refused(
                    f"OpenAI refused the request ({error.status_code}): {error.message}"
                ) from error
            else:
                tokens = (response.usage.input_tokens, response.usage.output_tokens)
                try:
                    self._charge(*tokens)
                finally:
                    call |= {"tokens_in": tokens[0], "tokens_out": tokens[1]}
                    self._write_down(call, started, replied=True)
                try:
                    reply = json.loads(response.output_text)
                except (json.JSONDecodeError, TypeError):
                    problem = "OpenAI's reply could not be read"
                else:
                    if isinstance(reply, dict):
                        return reply
                    problem = "OpenAI's reply was not in the asked-for shape"
            if wait is not None:
                self._sleep(wait)
        raise AIUnavailable(
            f"{problem}; gave up after {len(RETRY_WAITS) + 1} tries. Try again later."
        )

    def _write_down(self, call: dict, started: float, replied: bool) -> None:
        """Add one call to the spending log: when, what for, how long, and the run's
        spending so far. Never what was asked. A log that cannot be written is let go:
        it must not stop a run."""
        if self.spend_log is None:
            return
        line = {"at": datetime.now().astimezone().isoformat(timespec="seconds"), **call}
        line |= {"replied": replied, "seconds": round(time.monotonic() - started, 1)}
        line["run_usd"] = round(self.spent_usd, 6)
        try:
            self.spend_log.parent.mkdir(parents=True, exist_ok=True)
            with self.spend_log.open("a", encoding="utf-8") as file:
                file.write(json.dumps(line) + "\n")
        except OSError:
            pass

    def _charge(self, tokens_in: int, tokens_out: int) -> None:
        """Add one call's cost to `spent_usd`; past the budget, stop the run."""
        self.spent_usd += (
            tokens_in * self.price_in_per_m + tokens_out * self.price_out_per_m
        ) / 1_000_000
        if self.spent_usd > self.budget_usd:
            raise BudgetExceeded(self._budget_sentence())

    def _budget_sentence(self) -> str:
        return (
            f"The spending budget of ${self.budget_usd:.2f} is used up "
            f"(${self.spent_usd:.2f} spent). To go on, raise --budget, or GENERATE_BUDGET_USD "
            "for the practice page."
        )


def spent_text(ai: AIClient) -> str:
    """What an AI has cost so far, for a command's last line, with a plain word when
    some requests got no reply: OpenAI may still charge for those."""
    text = f"${ai.spent_usd:.2f}"
    unanswered = getattr(ai, "unanswered", 0)
    if unanswered:
        plural = "" if unanswered == 1 else "s"
        text += f", plus {unanswered} request{plural} with no reply (cost unknown)"
    return text


def dollars(text: str) -> float:
    """A command's --budget: 0 or more dollars, or argparse says what is wrong with it."""
    try:
        amount = float(text)
    except ValueError:
        amount = -1.0
    if not math.isfinite(amount) or amount < 0:
        raise argparse.ArgumentTypeError(f"it must be a number of dollars, like 0.5, not '{text}'")
    return amount


def _with_images(user: str, images: Sequence[Image]) -> str | list[dict]:
    """What the service is sent: the text alone, or, with pictures, one message
    holding the text and then each picture (as a data address, looked at in full
    detail). A picture of a kind the service cannot read stops here, before anything
    is spent."""
    if not images:
        return user
    parts: list[dict] = [{"type": "input_text", "text": user}]
    for data, mime in images:
        if mime not in IMAGE_MIMES:
            raise ValueError(
                f"A picture of kind '{mime}' cannot be sent; send JPEG, PNG, GIF or WebP."
            )
        encoded = base64.b64encode(data).decode("ascii")
        parts.append(
            {"type": "input_image", "image_url": f"data:{mime};base64,{encoded}", "detail": "high"}
        )
    return [{"role": "user", "content": parts}]


def client_from_env(env: Mapping[str, str] = os.environ) -> OpenAIClient:
    """An OpenAIClient from the settings in `env` (see .env.example). A missing or
    wrong setting stops here with one plain sentence naming it, before anything is
    spent."""

    def required(name: str) -> str:
        value = env.get(name, "").strip()
        if not value:
            raise AIConfigError(f"{name} is missing: set it in the .env file (see .env.example).")
        return value

    def amount(name: str, value: str) -> float:
        try:
            number = float(value)
        except ValueError:
            number = -1.0
        if not math.isfinite(number) or number < 0:  # "nan" or "inf" would be no limit
            raise AIConfigError(f"{name} must be a number of dollars, like 2.5; it is '{value}'.")
        return number

    api_key = required("OPENAI_API_KEY")
    model = required("OPENAI_MODEL")
    price_in = amount("OPENAI_PRICE_IN_PER_M", required("OPENAI_PRICE_IN_PER_M"))
    price_out = amount("OPENAI_PRICE_OUT_PER_M", required("OPENAI_PRICE_OUT_PER_M"))
    check_model = env.get("OPENAI_CHECK_MODEL", "").strip() or model
    budget_text = env.get("GENERATE_BUDGET_USD", "").strip() or str(DEFAULT_BUDGET_USD)
    budget = amount("GENERATE_BUDGET_USD", budget_text)
    client = OpenAIClient(api_key, model, check_model, budget, price_in, price_out)
    client.spend_log = SPEND_LOG
    return client


def read_env_file(path: str | Path = ".env") -> dict[str, str]:
    """The NAME=value lines of `path`, skipping blank lines and lines starting with #.
    A missing file gives no settings (they may come from the shell instead)."""
    path = Path(path)
    settings: dict[str, str] = {}
    if not path.is_file():
        return settings
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        settings[name.strip()] = value.strip().strip("\"'")
    return settings


def load_env_file(path: str | Path = ".env") -> None:
    """Read NAME=value lines from `path` into the environment. A setting already in
    the environment wins; blank lines and lines starting with # are skipped; a missing
    file does nothing (the settings may come from the shell instead)."""
    for name, value in read_env_file(path).items():
        if name not in os.environ:
            os.environ[name] = value
