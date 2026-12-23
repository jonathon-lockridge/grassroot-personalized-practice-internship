"""An AI student works through one problem, and code decides what that shows (T7k).

An AI asked to be a weak student still knows the subject: it can't forget. So its right
answers are never proof that a problem is easy, or that a hint teaches. This file works
around that in three ways:

- A careful student does its best, one step at a time, seeing only what the page shows
  at that moment (agent_page.py). If it misses a step three times out of three, the
  problem is suspect. Its first miss is followed by two fresh tries, as it may slip.
- Mistakes are planted. A tester plans a believable wrong answer for every step (or, for
  the impatient student, code leaves out what a student who skims would miss). A fresh
  call then sees the page after that wrong answer and may change it only by quoting the
  words on the page that show it is wrong. Code checks that the quote is really there.
  An impatient student who gets a step right shows nothing: no mistake happened there.
- When the second try is right, the same moment is played again with the hint left out.
  Right again: the hint was not what helped.

Every answer goes through the real server (create_app, with an empty saved file), so
right, wrong, "could not be read", the feedback and the hint are what a student gets.
The options alone, and the options with the hint, are also given to a guesser who never
sees the question, one step at a time, to find answers that give themselves away. The
guesser knows the subject too, so a hint counts as giving the answer away only when its
words also point at the right option by a plain count (`_says_the_answer`). In the same
way, options it gets right are given to it again with the words about the subject hidden
(`hide_subject`): right again every time, and the wording gives the answer away. Wrong,
and it was going by what the words mean, which common sense may be enough for: the report
lists those steps for a person to read.

`verdicts` turns a step's record into causes, by rule. What this can't tell is in the
report: how hard a step is, whether a student learns from it, or when one would quit.

How to read this file: see models.py.
"""

import json
import random
import re
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from practice_engine import agent_prompts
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
from practice_engine.ai import AIClient, Image
from practice_engine.checking import can_read, read_number
from practice_engine.formulas import equivalent
from practice_engine.generation_checks import _COMMON_WORDS, CUE_WORDS, _plain, _quoted_in
from practice_engine.models import Course, Problem, Step, fill_problem

# Every problem is also done by a careful student and a guesser; these are the students
# whose mistakes are planted, one per problem in turn.
PROFILES = (*agent_prompts.MISTAKE_KINDS, "impatient")
# A careful student who misses a step is replaced by this many fresh ones, so one slip
# is told apart from a step that is wrong or unclear.
FRESH_TRIES = 2
# The guesser must be right this many times out of as many, with the options shuffled.
CLUE_TRIES = 3
# Two number answers this close (1%) are the same wrong answer.
_SAME_NUMBER = 0.01
# A quote that changed a student's mind has at least this many words.
_QUOTE_WORDS = 3
_SKIMMED = "I read the page quickly, went for the numbers and the goal, and answered."
_NO_BELIEF = "I was sure of my first answer."
_SAME_ANSWER = "That is your first answer. Change it, then check again."  # page.js
# A hint says the answer when it has this many of the words that only the right option
# has, and at least half of them. One shared word ("work") is how a good hint reads.
_TELLING_WORDS = 2
_WORD = re.compile(r"[a-z]{4,}")
# Words that say how an option is put, not what it is about. They stay when the subject's
# words are hidden: a clue in the wording ("only", "may", "not") is made of these.
_FORM_WORDS = (
    _COMMON_WORDS
    | set(CUE_WORDS)
    | set(
        "a all an and any are as at be but by can cannot did do either few for had has he if "
        "in is it its less likely may might must neither no nor not nothing of often on one "
        "or our out per she since so the to too two unless until up us was we who why within "
        "without yes".split()
    )
)
# Raised and lowered numbers and fractions, which Python counts as parts of a word.
_SMALL_NUMBERS = "²³¹⁰⁴-⁹₀-₉¼-¾⅐-⅞"
_ANY_WORD = re.compile(rf"[^\W\d_{_SMALL_NUMBERS}]+(?:['’][^\W\d_{_SMALL_NUMBERS}]+)*")
_MATH = re.compile(rf"[\d{_SMALL_NUMBERS}=+−×÷/^<>≤≥≈√∫∝]")
# What the page says when Check is pressed with nothing typed (page.js). An AI that sees
# a number is missing leaves the box empty, which is not a slip in typing.
_NOTHING_TYPED = {"number": "Type a number first.", "expression": "Type a formula first."}
_READ_AGAIN = {
    "number": "That could not be read as a number. Type just the number, like 5.48, -240 or 15/2.",
    "expression": "That formula could not be read. {why}",
}


class Try(BaseModel):
    """One answer and whether the server marked it right."""

    given: str | list[str]
    correct: bool


class Confusion(BaseModel):
    """Words a student said were unclear; they are on the page, word for word."""

    who: str
    words: str
    why: str


class StepWalk(BaseModel):
    """Everything that happened at one step. `stored` is the course's answer, kept for
    the report; it is never sent to a student."""

    step: int
    kind: str
    skill_name: str
    prompt: str
    stored: str
    options: list[str] = []  # as this student saw them, for a choice step
    hint: str = ""
    feedback: str = ""  # what the page said about the planted mistake
    careful: list[Try] = []  # the first tries of up to three careful students
    slipped: int = 0  # fresh careful students who gave nothing the page could take
    empty: int = 0  # ...of whom this many typed nothing at all, twice
    same_wrong: bool = False  # all three gave the same wrong answer
    careful_second: Try | None = None
    unreadable: list[str] = []  # answers the page asked for again
    stuck: bool = False  # nothing the first careful student typed could be read
    blank: bool = False  # the first careful student typed nothing at all, twice
    kept: list[str] = []  # who gave their first answer again, which the page refuses
    belief: str = ""  # the planted mistake
    planted: Try | None = None
    second: Try | None = None  # after the feedback and the hint
    changed_by: str = ""  # the words said to have changed the student's mind
    quote_ok: bool = False  # ...which are on the page
    twin: Try | None = None  # the same moment without the hint
    from_options: list[bool] = []  # the guesser, seeing only this step's options
    from_hint: list[bool] = []  # the guesser, seeing this step's options and hint
    guess_reason: str = ""  # why the guesser last picked the right option, in its words
    from_wording: list[bool] = []  # the options again, with the subject's words hidden
    wording_reason: str = ""  # why it picked the right one then
    confusions: list[Confusion] = []
    stops: list[str] = []  # why a student said they would close the page here


class Walk(BaseModel):
    """One problem worked through by the careful student, the planted one and the
    guesser. `complete` is False when it stopped early, and `stopped` says why."""

    subject: str
    problem: str
    title: str
    profile: str
    generated: bool
    lesson: str = ""
    variant: int | None = None
    words_first: int = 0  # words on the page before the first answer
    steps: list[StepWalk] = []
    complete: bool = False
    stopped: str = ""

    @classmethod
    def empty(cls, subject: str, problem: Problem, profile: str, lesson: str = "") -> "Walk":
        return cls(
            subject=subject,
            problem=problem.id,
            title=problem.title,
            profile=profile,
            generated=problem.generated,
            lesson=lesson,
        )


def verdicts(step: StepWalk) -> list[str]:
    """What a step's record shows, decided by rule:

    - unfair_or_wrong_key: three careful students gave the same "wrong" answer.
    - unclear: careful students missed it at least twice, with different answers.
    - stuck_typing: nothing the first careful student typed could be read, or nothing
      that either fresh one typed after it.
    - no_answer: the first careful student left the box empty, twice, or a fresh one did
      and at least two of the three had no right answer: the page may not say enough.
    - hint_worked, hint_not_needed, hint_no_help: the planted mistake after the hint. Not
      said of a step that at least two of three careful students did not get.
    - knew_it_anyway: the right second try quoted nothing on the page, so it says
      nothing about the hint.
    - right_for_the_wrong_reason: the planted mistake led to the right answer.
    - answerable_without_question: the guesser was right every time from the options, and
      again with the subject's words hidden: the wording gives the answer away.
    - right_from_options: right every time from the options, but not shown to go by the
      wording: it missed with those words hidden, or that could not be tried to the end.
      Either the AI knows the subject, or common sense is enough and the options are at
      fault. No AI can tell which, so the report lists the step for a person to read.
    - hint_gives_away: the guesser was right every time once it had the hint, or already
      without it, and the hint's own words point at the right option.
    - hint_guessed: the same, but the words do not: the AI may just know the subject,
      so this is not a fault.
    - confusing_words: two students, asked apart, found the same words unclear.
    """
    found = []
    missed = sum(not t.correct for t in step.careful)
    mistyped = step.stuck or step.slipped - step.empty >= FRESH_TRIES
    # At least two of three had no right answer. One typing slip says nothing, and a hint
    # can't be judged on a step that may itself be wrong.
    tried = len(step.careful) + step.slipped > FRESH_TRIES
    suspect = tried and (missed + step.empty >= 2 or mistyped)
    if mistyped:
        found.append("stuck_typing")
    if step.blank or (suspect and step.empty):
        found.append("no_answer")
    if suspect and missed >= 2:
        found.append("unfair_or_wrong_key" if step.same_wrong else "unclear")
    if step.planted is not None and step.planted.correct:
        found.append("right_for_the_wrong_reason")
    if step.second is not None and not suspect:
        if not step.second.correct:
            found.append("hint_no_help")
        elif not step.quote_ok:
            found.append("knew_it_anyway")
        elif step.twin is not None:
            found.append("hint_not_needed" if step.twin.correct else "hint_worked")
    if every_time(step.from_options):
        found.append(
            "answerable_without_question" if every_time(step.from_wording) else "right_from_options"
        )
        # The guesser is not asked with the hint here, but the hint can still be at fault.
        if _says_the_answer(step):
            found.append("hint_gives_away")
    elif every_time(step.from_hint):
        found.append("hint_gives_away" if _says_the_answer(step) else "hint_guessed")
    if any(
        one.who != other.who and _same_words(one.words, other.words)
        for one, other in combinations(step.confusions, 2)
    ):
        found.append("confusing_words")
    return found


def every_time(tries: Sequence[bool]) -> bool:
    """Whether the guesser was asked as often as it should be, and was right each time."""
    return len(tries) == CLUE_TRIES and all(tries)


def can_hide(options: Sequence[str]) -> bool:
    """Whether hiding the words about the subject hides the subject. In options with
    numbers or math signs it does not: "4x + 12" is still "4W1 + 12"."""
    return not any(_MATH.search(option) for option in options)


def hide_subject(options: Sequence[str]) -> list[str]:
    """The options with every word about the subject replaced by a stand-in (W1, W2, ...),
    the same word by the same one. What is left is how the options are put: their length,
    what they share, their numbers, and small words like "not", "may" and "because"."""
    names: dict[str, str] = {}

    def stand_in(found: re.Match) -> str:
        word = found.group().casefold()
        if word in _FORM_WORDS:
            return found.group()
        return names.setdefault(word, f"W{len(names) + 1}")

    return [_ANY_WORD.sub(stand_in, option) for option in options]


def _says_the_answer(step: StepWalk) -> bool:
    """Whether the hint's words alone point at the right option: it has the option word
    for word and no other option, or most of the words that no wrong option has."""
    padded = f" {_plain(step.hint)} "
    named = [option for option in step.options if f" {_plain(option)} " in padded]
    if named == [step.stored]:
        return True
    wrong = " ".join(option for option in step.options if option != step.stored)
    own = set(_WORD.findall(step.stored.casefold())) - set(_WORD.findall(wrong.casefold()))
    said = own & set(_WORD.findall(step.hint.casefold()))
    return len(said) >= _TELLING_WORDS and 2 * len(said) >= len(own)


def _same_words(one: str, other: str) -> bool:
    """Whether two quotes from the page are about the same words: one is inside the
    other, or they share a few words in a row."""
    one, other = f" {_plain(one)} ", f" {_plain(other)} "
    if one in other or other in one:
        return True
    words = one.split()
    runs = (words[n : n + _QUOTE_WORDS] for n in range(len(words) - _QUOTE_WORDS + 1))
    return any(f" {' '.join(run)} " in other for run in runs)


def walk(
    ai: AIClient,
    course: Course,
    problem: Problem,
    profile: str,
    *,
    subject: str = "",
    seed: str = "",
    folder: Path | None = None,
    into: Walk | None = None,
) -> Walk:
    """Work through `problem` as a careful student, then as one with planted mistakes
    (`profile`), then as a guesser. The record is filled in as it goes (`into`, when
    given), so when the money or the service runs out, what was done is kept.
    `folder` is the course's folder, where its pictures are. The same `seed` opens the
    same version of the problem with its options in the same order."""
    record = into if into is not None else Walk.empty(subject, problem, profile)
    with _server(course, problem, folder) as client:
        _Walker(ai, client, problem, record, seed).run()
    return record


@contextmanager
def _server(course: Course, problem: Problem, folder: Path | None) -> Iterator[Any]:
    """The real practice server with only this problem in the course, an empty saved
    file and no AI, in a folder thrown away afterwards."""
    # Imported here: they start a server and need the "dev" tools of pyproject.toml.
    from fastapi.testclient import TestClient

    from practice_engine.api import create_app

    with tempfile.TemporaryDirectory(prefix="agent-walk-") as name:
        home = Path(name) / "course"
        home.mkdir()
        if folder is not None and (Path(folder) / "pictures").is_dir():
            shutil.copytree(Path(folder) / "pictures", home / "pictures")
        alone = course.model_copy(update={"problems": [problem]})
        (home / "course.json").write_text(
            json.dumps(alone.model_dump(mode="json"), ensure_ascii=False), encoding="utf-8"
        )
        app = create_app(
            home / "course.json", Path(name) / "practice.db", data_folder=Path(name) / "none"
        )
        with TestClient(app) as client:
            yield client


class _Stuck(Exception):
    """No answer the page could take, twice: it could not be read, or nothing was typed
    (`empty`)."""

    def __init__(self, message: str, empty: bool = False) -> None:
        super().__init__(message)
        self.empty = empty


class _Walker:
    """One problem open in one browser. Everything it sends the AI comes from the
    server's replies; the problem itself is used only for the report's `stored`."""

    def __init__(self, ai, client, problem: Problem, record: Walk, seed: str) -> None:
        self.ai, self.client, self.record, self.seed = ai, client, record, seed
        self.view = self._open(problem.id)
        self.images = self._images()
        filled = fill_problem(problem, self.view["variant"])
        self.filled: list[Step] = filled.steps
        record.variant = self.view["variant"]
        record.words_first = words_before_answering(self.view)
        record.steps = [
            StepWalk(
                step=shown["position"],
                kind=shown["kind"],
                skill_name=shown["skill_name"],
                prompt=shown["prompt"],
                stored=_text(step.answer),
                options=shown.get("options") or [],
                hint=shown["hint"],
            )
            for shown, step in zip(self.view["steps"], filled.steps, strict=True)
        ]

    def _open(self, problem_id: str) -> dict:
        """Open the problem. The server picks the version and shuffles with Python's
        shared random numbers, so they are seeded for this one request, then put back."""
        before = random.getstate()
        random.seed(f"{self.seed}:{problem_id}")
        try:
            response = self.client.get(f"/api/problems/{problem_id}")
        finally:
            random.setstate(before)
        if response.status_code != 200:
            raise ValueError(f"The page could not open '{problem_id}': {response.text}")
        return response.json()

    def _images(self) -> list[Image]:
        picture = self.view.get("picture")
        if not picture:
            return []
        response = self.client.get(picture["src"])
        return [(response.content, response.headers["content-type"])]

    def run(self) -> None:
        try:
            done = self._careful_student()
            self._planted_student(done)
            self._guesser()
        except _Stuck as stuck:
            self.record.stopped = str(stuck)
            return
        self.record.complete = True

    # ---------- the three students ----------

    def _careful_student(self) -> list[Done]:
        done: list[Done] = []
        for index, step in enumerate(self.record.steps):
            page = page_text(self.view, index, done)
            given, reply = self._answer("careful", index, page)
            first = self._note(step.careful, given, reply)
            if first.correct:
                done.append(Done("first", given, reply["explanation"]))
                continue
            for number in range(2, 2 + FRESH_TRIES):
                try:
                    again, marked = self._answer(f"careful-{number}", index, page)
                except _Stuck as stuck:
                    step.slipped += 1  # one fresh student's slip does not end the walk
                    step.empty += stuck.empty
                    continue
                self._note(step.careful, again, marked)
            answers = [t.given for t in step.careful if not t.correct]
            step.same_wrong = len(answers) > FRESH_TRIES and all(
                _alike(self.filled[index], answers[0], other) for other in answers[1:]
            )
            miss = Miss(given, reply["why"])
            page = page_text(self.view, index, done, miss)
            try:
                second, marked = self._answer("careful", index, page, miss)
            except _Stuck:  # no second answer: the first one again shows the right one
                second, marked = given, self._send("careful", index, given, 2)
            step.careful_second = Try(given=second, correct=marked["correct"])
            done.append(_finished(second, marked))
        return done

    def _planted_student(self, careful: Sequence[Done]) -> None:
        """The student with planted mistakes. Where no mistake could be planted, the
        careful student's finished step stands in, so the page can go on."""
        plan = {} if self.record.profile == "impatient" else self._planned_mistakes()
        done: list[Done] = []
        for index, step in enumerate(self.record.steps):
            belief, given = plan.get(step.step, ("", None))
            if self.record.profile == "impatient":
                belief, given = _SKIMMED, self._skimmed_answer(index, done)
            if given is None or not can_read(self.filled[index], given):
                done.append(careful[index])
                continue
            reply = self._send("planted", index, given, 1)
            if reply["correct"] and self.record.profile == "impatient":
                # Nothing was planted, and an AI that is right shows nothing.
                done.append(Done("first", given, reply["explanation"]))
                continue
            step.belief, step.feedback = belief, reply["why"] or ""
            step.planted = Try(given=given, correct=reply["correct"])
            if reply["correct"]:
                done.append(Done("first", given, reply["explanation"]))
                continue
            miss = Miss(given, reply["why"])
            page = page_text(self.view, index, done, miss)
            try:
                second, marked = self._answer("planted", index, page, miss, belief)
                step.second = Try(given=second, correct=marked["correct"])
                if step.second.correct and step.quote_ok:
                    self._send("no-hint", index, given, 1)
                    bare = page_text(self.view, index, done, miss, hint=False)
                    twin, twin_marked = self._answer("no-hint", index, bare, miss, belief)
                    step.twin = Try(given=twin, correct=twin_marked["correct"])
            except _Stuck:
                # Only the careful student decides that a step can't be typed.
                done.append(careful[index])
                continue
            done.append(_finished(second, marked))

    def _guesser(self) -> None:
        """Right from the options alone, or from the options and the hint? One cheap
        call about every step sorts out those it gets wrong. That call also shows it the
        other steps' options and hints, which no student has yet, so a step it got right
        is asked about again on its own, and only those answers count. The steps it got
        right from the options every time are then tried with their subject hidden."""
        for field, hint in (("from_options", False), ("from_hint", True)):
            asked = [
                index
                for index, step in enumerate(self.record.steps)
                if step.kind == "choice" and not (hint and every_time(step.from_options))
            ]
            if not asked:
                continue
            for index, right in self._guess(asked, field, hint, 0).items():
                tries = getattr(self.record.steps[index], field)
                if not right:
                    tries.append(False)
                while right and len(tries) < CLUE_TRIES and all(tries):
                    alone = self._guess([index], field, hint, len(tries) + 1)
                    tries.append(alone[index])
            if not hint:
                self._try_the_wording()

    def _try_the_wording(self) -> None:
        """The steps the guesser got right from the options alone, again with the words
        about the subject hidden, until it misses. Hidden options say nothing about each
        other's steps, so one call asks about all of them. Options that can't be hidden
        are left out."""
        steps = self.record.steps
        for number in range(1, CLUE_TRIES + 1):
            left = [
                index
                for index, step in enumerate(steps)
                if every_time(step.from_options)
                and all(step.from_wording)
                and can_hide(step.options)
            ]
            if not left:
                return
            found = self._guess(left, "from_wording", False, number, hidden=True)
            for index, right in found.items():
                steps[index].from_wording.append(right)

    def _guess(
        self, asked: list[int], field: str, hint: bool, number: int, hidden: bool = False
    ) -> dict[int, bool]:
        """One call about the steps `asked` for: which of them the guesser got right. With
        `hidden`, the words about the subject are hidden in the options it sees."""
        shuffled, blocks = {}, []
        for index in asked:
            step = self.view["steps"][index]
            mixed = random.Random(f"{self.seed}:{field}:{number}:{index}")
            options = mixed.sample(step["options"], len(step["options"]))
            shuffled[step["position"]] = step | {"options": options}
            lines = [f"Step {step['position']}"]
            shown = hide_subject(options) if hidden else options
            lines += [f"  {chr(65 + n)}. {option}" for n, option in enumerate(shown)]
            blocks.append("\n".join(lines + ([f"Hint: {step['hint']}"] if hint else [])))
        user = "\n\n".join(([agent_prompts.HIDDEN_NOTE] if hidden else []) + blocks)
        schema = agent_prompts.clues_schema()
        reply = self.ai.ask("student", agent_prompts.CLUES_SYSTEM, user, schema)
        picks = {
            entry.get("step"): entry.get("answer")
            for entry in reply.get("answers") or []
            if isinstance(entry, dict)
        }
        reasons = {
            entry.get("step"): str(entry.get("why") or "").strip()
            for entry in reply.get("answers") or []
            if isinstance(entry, dict)
        }
        found = {}
        for index in asked:
            step = self.view["steps"][index]
            given = given_from(shuffled[step["position"]], picks.get(step["position"]))
            right = given is not None and self._send(f"{field}-{number}", index, given, 1)
            found[index] = bool(right and right["correct"])
            if found[index] and number:  # not the first call, about every step at once
                kept = "wording_reason" if hidden else "guess_reason"
                setattr(self.record.steps[index], kept, reasons.get(step["position"], ""))
        return found

    # ---------- asking and answering ----------

    def _planned_mistakes(self) -> dict[int, tuple[str, Any]]:
        """Step -> (belief, wrong answer), planned in one call for the whole problem."""
        kind = agent_prompts.MISTAKE_KINDS[self.record.profile]
        user = f"The student {kind}.\n\nThe problem:\n\n{whole_problem(self.view)}"
        reply = self.ai.ask(
            "student",
            agent_prompts.MISTAKES_SYSTEM,
            user,
            agent_prompts.mistakes_schema(),
            images=self.images,
        )
        plan = {}
        for entry in reply.get("steps") or []:
            position = entry.get("step") if isinstance(entry, dict) else None
            if isinstance(position, int) and 1 <= position <= len(self.record.steps):
                given = given_from(self.view["steps"][position - 1], entry.get("answer"))
                plan[position] = (str(entry.get("belief") or "").strip() or _NO_BELIEF, given)
        return plan

    def _skimmed_answer(self, index: int, done: Sequence[Done]) -> str | list[str] | None:
        """What a student who skims answers, or None when there is nothing to skip."""
        if not leaves_something_out(self.view["prompt"], bool(self.view.get("source"))):
            return None
        shown = self.view["steps"][index]
        page = skim_text(self.view, index, done)
        system, schema = agent_prompts.CAREFUL_SYSTEM, reply_schema(shown)
        reply = self.ai.ask("student", system, page, schema, images=self.images)
        return given_from(shown, reply.get("answer"))

    def _answer(
        self, who: str, index: int, page: str, miss: Miss | None = None, belief: str = ""
    ) -> tuple[str | list[str], dict]:
        """Ask one student for an answer to the step on `page` and send it. One that
        can't be read is asked for once more, with the page's own reminder, like a
        student who typed a unit; twice, and the student is stuck.

        The page also refuses a second try that is the first typed answer again. The
        careful student is reminded once. A student acting out a belief is not: giving
        the same answer is how it says that nothing on the page changed its mind. When
        the answer stays the same it is sent anyway, so the walk can go on (the real
        page would wait), and `kept` says so."""
        shown, step = self.view["steps"][index], self.record.steps[index]
        system = agent_prompts.SECOND_TRY_SYSTEM if belief else agent_prompts.CAREFUL_SYSTEM
        schema = reply_schema(shown, miss.given if miss else None, second=miss is not None)
        # Two steps of work, one try: the page asks again without counting it.
        reminder, blanks = "", 0
        for _ in range(2):
            user = page + reminder
            if belief:
                user = (
                    f"The student believed: {belief}\nThe student answered: "
                    f"{_text(miss.given)}\n\nThe page now:\n\n{user}"
                )
            reply = self.ai.ask("student", system, user, schema, images=self.images)
            if who != "no-hint":  # the planted student again, not another one
                self._listen(who, step, page, reply)
            given = given_from(shown, reply.get("answer"))
            marked = None
            if miss and isinstance(given, str) and given == miss.given:
                if not belief and not reminder:
                    reminder = f"\n\nYour answer box still holds: {given}\n{_SAME_ANSWER}"
                    continue
                step.kept.append(who)
            if given is not None:
                marked = self._send(who, index, given, 2 if miss else 1)
                if marked["readable"]:
                    if belief and who == "planted":
                        step.changed_by = str(reply.get("changed_by") or "").strip()
                        step.quote_ok = _on_page(step.changed_by, page, _QUOTE_WORDS)
                    return given, marked
            if given is None and step.kind in _NOTHING_TYPED:
                blanks += 1
                reminder = f"\n\n{_NOTHING_TYPED[step.kind]}"
                continue
            step.unreadable.append(_text(given) if given is not None else "")
            why = (marked or {}).get("why") or "Check the brackets and symbols."
            again = _READ_AGAIN.get(step.kind, "That answer did not match this step.")
            typed = f"Your answer box still holds: {given}\n" if isinstance(given, str) else ""
            reminder = f"\n\n{typed}{again.format(why=why)}"
        first = who == "careful" and miss is None
        if blanks == 2:
            step.blank = step.blank or first
            said = str(reply.get("confusion") or "").strip()
            raise _Stuck(
                f"step {step.step}: the student left the answer empty, twice"
                + (f', and said: "{said}"' if said else "."),
                empty=True,
            )
        step.stuck = step.stuck or first
        raise _Stuck(
            f"step {step.step}: what the student typed could not be read, twice "
            f"({', '.join([*step.unreadable[blanks - 2 :], *['nothing typed'] * blanks])})."
        )

    def _send(self, who: str, index: int, given: str | list[str], attempt: int) -> dict:
        """Check one answer on the server, as the page does. `who` is the nickname, so
        each student has their own tries."""
        response = self.client.post(
            "/api/answer",
            json={
                "nickname": who,
                "problem_id": self.record.problem,
                "step_position": self.record.steps[index].step,
                "given": given,
                "seconds": 60,
                "hints_used": attempt - 1,
                "attempt": attempt,
                "started_at": self.view["started_at"],
                "variant": self.view["variant"],
            },
        )
        if response.status_code != 200:
            raise ValueError(f"The server refused an answer: {response.text}")
        return response.json()

    def _note(self, tries: list[Try], given: str | list[str], marked: dict) -> Try:
        tries.append(Try(given=given, correct=marked["correct"]))
        return tries[-1]

    def _listen(self, who: str, step: StepWalk, page: str, reply: dict) -> None:
        """Keep what the student said about the page, if the words are on it."""
        words = str(reply.get("confusing_words") or "").strip()
        if _on_page(words, page, 1):
            why = str(reply.get("confusion") or "").strip()
            step.confusions.append(Confusion(who=who, words=words, why=why))
        if reply.get("would_stop") is True:
            why = str(reply.get("why_stop") or "").strip() or "no reason given"
            step.stops.append(f"{who}: {why}")


def _finished(given: str | list[str], marked: dict) -> Done:
    """How a step stands on the page after a second try."""
    if marked["correct"]:
        return Done("second", given, marked["explanation"])
    return Done("shown", marked["right_answer"], marked["explanation"])


def _on_page(words: str, page: str, at_least: int) -> bool:
    """Whether the words are on the page, word for word, whatever the capitals,
    spacing and punctuation."""
    plain = _plain(words)
    return len(plain.split()) >= at_least and _quoted_in(words, f" {_plain(page)} ")


def _alike(step: Step, first: str | list[str], second: str | list[str]) -> bool:
    """Whether two answers are the same answer, however they are written."""
    if step.kind == "expression":
        return equivalent(str(first), str(second), step.symbols or [])
    if step.kind == "number":
        one, two = read_number(first), read_number(second)
        if one is None or two is None:
            return False
        return abs(one - two) <= _SAME_NUMBER * max(abs(one), abs(two))
    return _text(first).strip().casefold() == _text(second).strip().casefold()


def _text(given: object) -> str:
    return " → ".join(map(str, given)) if isinstance(given, list) else str(given)
