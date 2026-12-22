"""Every AI call of an agent test run, written down with its cost as it happens (T7k).

A run that was cut off once lost its exact cost, and running again paid for everything
twice. So the agent test's calls all go through LoggedAI, which stands in front of the
real AI (it has the same `ask`) and keeps a file, calls.jsonl, with two lines per call:
one just before it is sent, and one the moment it comes back, with its cost and reply.

That file does three jobs:

- Going on after a stop. Running the same command again asks the same questions in the
  same order, and each one already answered is read from the file for nothing. A
  changed prompt is a different question, so only what it touches is paid for again.
- A hard budget. What was spent is added up from the file, so earlier tries of the
  same run count, and a call is not sent when it could go past the budget. Each
  subject may also have a limit of its own, so one subject can't use all the money.
- An honest cost. A failed call keeps its cost. A call stopped in the middle (by hand,
  or with no second line at all) may still be billed, and nobody knows for how much, so
  a guess on the safe side is counted.

Only one program may write to a run at a time: `only_one` keeps a second one out.

How to read this file: see models.py.
"""

import hashlib
import json
import uuid
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows has no such lock; there, only_one keeps nobody out
    fcntl = None

from practice_engine.ai import CHECK_ROLES, AIClient, BudgetExceeded, Image

# What a call is expected to cost, in dollars, before any call of its kind has been
# seen. After that, the dearest one so far is expected (a high guess only stops a run
# a little early; a low one would go past the budget).
FIRST_GUESS_USD = 0.03


class RunInUse(RuntimeError):
    """Another program is working in this run's folder."""


@contextmanager
def only_one(folder: Path) -> Iterator[None]:
    """Hold a run's folder, so a second program can't write to the same log: each would
    count only its own calls, and together they could go past the budget. The computer
    lets go of it by itself when the program ends, even when it is killed."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("w") as file:
        try:
            if fcntl is not None:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RunInUse(
                f"Another program is working on the run in {folder}. Wait for it to end, or "
                "give this one another --run name."
            ) from None
        yield


class LoggedAI:
    """An AI client that writes every call to `path` and never pays twice for the same
    one. `budget_usd` is the most the whole run may spend, earlier tries included.
    `limits` may hold a smaller amount for a subject. `ai` may be None: then only the
    calls already in the file can be answered."""

    def __init__(self, ai: AIClient | None, path: str | Path, budget_usd: float) -> None:
        self.ai = ai
        self.path = Path(path)
        self.budget_usd = budget_usd
        self.limits: dict[str, float] = {}
        self.tags: dict[str, str] = {}
        self._calls: list[dict] = _read(self.path)
        self._saved = {(c["key"], c["nth"]): c["reply"] for c in self._calls if "reply" in c}
        self._asked: Counter[str] = Counter()  # how often this run asked each question
        self._heard: list[dict] = []  # this run's replies, paid now or read from the file

    def at(self, **tags: str) -> None:
        """Say what the next calls are for (subject, stage, problem), for the file."""
        self.tags = {**self.tags, **tags}

    @property
    def spent_usd(self) -> float:
        return self.spent_on()

    @property
    def cut_off(self) -> int:
        """How many calls were cut off in the middle, so their cost is a guess."""
        return sum("cost" not in call or "guess" in call for call in self._calls)

    def has_asked(self, **tags: str) -> bool:
        """Whether the file holds any call with these tags, answered or not."""
        return any(all(c.get(k) == v for k, v in tags.items()) for c in self._calls)

    def spent_on(self, **tags: str) -> float:
        """What the calls with these tags cost, in this run and its earlier tries."""
        return sum(
            call.get("cost", FIRST_GUESS_USD)
            for call in self._calls
            if all(call.get(name) == value for name, value in tags.items())
        )

    def replies(self, role: str, **tags: str) -> list[dict]:
        """This run's replies to `role` with these tags, in order."""
        return [
            heard["reply"]
            for heard in self._heard
            if heard["role"] == role and all(heard.get(k) == v for k, v in tags.items())
        ]

    def ask(
        self, role: str, system: str, user: str, schema: dict, *, images: Sequence[Image] = ()
    ) -> dict:
        key = self._key(role, system, user, schema, images)
        nth = self._asked[key]
        self._asked[key] += 1
        if (key, nth) in self._saved:
            reply = self._saved[key, nth]
        else:
            reply = self._pay(key, nth, role, system, user, schema, images)
        self._heard.append({**self.tags, "role": role, "reply": reply})
        # A copy, so code that changes a reply never changes what is remembered.
        return json.loads(json.dumps(reply))

    def _pay(self, key, nth, role, system, user, schema, images) -> dict:
        self._refuse_over_budget(role)
        if self.ai is None:
            raise BudgetExceeded("This run has no AI to ask; it only reads calls already made.")
        call = {"id": uuid.uuid4().hex, **self.tags, "role": role, "key": key, "nth": nth}
        self._calls.append(call)
        self._write({"event": "asked", **call})
        before = self.ai.spent_usd
        try:
            reply = self.ai.ask(role, system, user, schema, images=images)
        except BaseException as error:
            call["cost"] = self.ai.spent_usd - before
            if not isinstance(error, Exception):
                # Ctrl-C: the question was sent, so it may be billed, and no reply came
                # to say how much.
                call["guess"] = FIRST_GUESS_USD
                call["cost"] += FIRST_GUESS_USD
            why = f"{type(error).__name__}: {error}"
            known = {name: call[name] for name in ("id", "cost", "guess") if name in call}
            self._write({"event": "failed", **known, "error": why})
            raise
        call["cost"] = self.ai.spent_usd - before
        call["reply"] = reply
        self._write({"event": "answered", "id": call["id"], "cost": call["cost"], "reply": reply})
        return reply

    def _refuse_over_budget(self, role: str) -> None:
        # A call stopped by hand holds a guess, which must not stand for real calls.
        seen = [
            c["cost"]
            for c in self._calls
            if c["role"] == role and c.get("cost") and "guess" not in c
        ]
        next_call = max(seen, default=FIRST_GUESS_USD)
        subject = self.tags.get("subject", "")
        amounts = [(self.budget_usd, self.spent_usd, "this run")]
        if subject in self.limits:
            amounts.append((self.limits[subject], self.spent_on(subject=subject), subject))
        for limit, spent, whose in amounts:
            if spent + next_call > limit + 1e-9:
                raise BudgetExceeded(
                    f"The budget of ${limit:.2f} for {whose} is nearly used up (${spent:.2f} "
                    f"spent, and the next call may cost ${next_call:.3f}). Run it again with "
                    "a higher --budget and the same --run name to go on."
                )

    def _key(self, role, system, user, schema, images) -> str:
        model = getattr(self.ai, "check_model" if role in CHECK_ROLES else "model", "")
        pictures = [[hashlib.sha256(data).hexdigest(), mime] for data, mime in images]
        asked = json.dumps([model, role, system, user, schema, pictures], sort_keys=True)
        return hashlib.sha256(asked.encode("utf-8")).hexdigest()[:32]

    def _write(self, line: dict) -> None:
        """Add one line and hand it to the disk at once. It starts on a new line even
        after half a line left by a stop."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = self.path.read_bytes()[-1:] if self.path.exists() else b""
        with self.path.open("a", encoding="utf-8") as file:
            file.write("\n" if text not in (b"", b"\n") else "")
            file.write(json.dumps(line, ensure_ascii=False) + "\n")


def _read(path: Path) -> list[dict]:
    """The calls in the file, each with its cost (and reply, if one came); a line that
    is only half there is skipped, so its call counts as cut off."""
    calls: dict[int, dict] = {}
    if not path.is_file():
        return []
    for text in path.read_text(encoding="utf-8", errors="replace").split("\n"):
        try:
            line = json.loads(text)
        except json.JSONDecodeError:
            continue
        event = line.pop("event", None)
        if event == "asked":
            calls[line["id"]] = line
        elif event in ("answered", "failed") and line["id"] in calls:
            calls[line["id"]] |= line
    return list(calls.values())
