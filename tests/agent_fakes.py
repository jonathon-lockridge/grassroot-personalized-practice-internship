"""A scripted student for the tests of agent test runs (step T7k).

It plays every part an AI plays in a walk through one problem. It finds which step it is
on from the page it is sent, as a real one must, and looks the right answer up in the
problem, which a real one never sees. No test reaches the real service.
"""

import functools
import re
from itertools import permutations

from ai_fakes import view_in

from practice_engine import agent_prompts
from practice_engine.agent_page import _skimmed_sentences
from practice_engine.agent_student import hide_subject
from practice_engine.generate import problem_to_reply
from practice_engine.models import TEMPLATE_VARIANTS, Problem, Source, fill_problem, is_template

_ON_STEP = re.compile(r"^Step (\d+) of \d+(?: \(|$)", re.MULTILINE)
QUIET = {"confusing_words": "", "confusion": "", "would_stop": False, "why_stop": ""}


def letter_of(text: str, page: str) -> str:
    """The letter in front of an option or item, reading from the bottom of the page
    (the step being worked is last)."""
    pattern = re.compile(rf"^  ([A-Z])\. {re.escape(text)}(?: \(your first try\))?$", re.MULTILINE)
    return pattern.findall(page)[-1]


@functools.cache
def _versions(problem_json: str) -> list[Problem]:
    """Every version of a problem a student can get, worked out once for all tests."""
    problem = Problem.model_validate_json(problem_json)
    versions = range(1, TEMPLATE_VARIANTS + 1) if is_template(problem) else [None]
    return [fill_problem(problem, v) for v in versions]


def _skimmed(prompt: str) -> str:
    return " ".join(_skimmed_sentences(prompt))


@functools.cache
def _outline_of(options: tuple[str, ...]) -> list[str]:
    """Options with every stand-in written the same, whatever order they are in."""
    return sorted(re.sub(r"W\d+", "W", option) for option in hide_subject(options))


def _as_shown(options, block: str) -> str | None:
    """A block of options whose subject words are hidden, with the words put back, or None
    when it shows other options."""
    shown = re.findall(r"^  [A-Z]\. (.*)$", block, re.MULTILINE)
    if sorted(re.sub(r"W\d+", "W", line) for line in shown) != _outline_of(tuple(options)):
        return None
    order = next((o for o in permutations(options) if hide_subject(o) == shown), None)
    return order and "\n".join(f"  {chr(65 + n)}. {option}" for n, option in enumerate(order))


class ScriptedStudent:
    """`careful(step, try_number)`, `second(step, hint_shown)` and `clue(step, hint_shown)`
    say whether to be right there; `wording(step)` is for the options with the subject's
    words hidden (the same as `clue` without a hint, if not given); `skimming(step)` is
    for the impatient student, who is sent less of the problem. `pages` keeps every page
    sent, by the part played."""

    def __init__(
        self,
        problem: Problem,
        careful=lambda step, number: True,
        second=lambda step, hint: hint,
        clue=lambda step, hint: False,
        planted=lambda step: False,
        says=lambda part, step: {},
        skimming=lambda step: True,
        wording=None,
        cost: float = 0.0,
    ) -> None:
        self.versions = _versions(problem.model_dump_json())
        self.careful, self.second, self.clue = careful, second, clue
        self.planted, self.says, self.cost = planted, says, cost
        self.skimming, self.wording = skimming, wording
        self.spent_usd = 0.0
        self.pages: list[tuple[str, str]] = []
        self._tried: dict[str, int] = {}

    def can_play(self, user: str) -> bool:
        """Whether the page or the options sent belong to this student's problem."""
        return any(
            version.prompt in user
            or any(step.prompt in user for step in version.steps)
            or any(
                step.options and all(f". {option}" in user for option in step.options)
                for step in version.steps
            )
            or any(
                step.options and _as_shown(step.options, block)
                for block in (user.split("\n\n") if agent_prompts.HIDDEN_NOTE in user else ())
                for step in version.steps
            )
            for version in self.versions
        )

    def ask(self, role, system, user, schema, *, images=()):
        assert role == "student"
        self.spent_usd += self.cost
        part = {
            agent_prompts.CAREFUL_SYSTEM: "careful",
            agent_prompts.MISTAKES_SYSTEM: "mistakes",
            agent_prompts.SECOND_TRY_SYSTEM: "second",
            agent_prompts.CLUES_SYSTEM: "clues",
        }[system]
        hidden = agent_prompts.HIDDEN_NOTE in user
        self.pages.append(("wording" if hidden else part, user))
        if part == "clues":
            return self._wording(user) if hidden else self._clues(user)
        whole = [v for v in self.versions if v.prompt in user]
        seen = whole or [v for v in self.versions if _skimmed(v.prompt) in user]
        problem = (seen or self.versions)[0]
        if part == "mistakes":
            return {
                "steps": [
                    {
                        "step": n,
                        "belief": f"BELIEF-{n}",
                        "answer": self._answer(step, user, self.planted(n)),
                    }
                    for n, step in enumerate(problem.steps, start=1)
                ]
            }
        number = int(_ON_STEP.findall(user)[-1])
        step = problem.steps[number - 1]
        hint = "\nHint: " in user
        if "changed_by" in schema["properties"] and part == "careful":
            right, why = True, {"changed_by": step.hint}
        elif part == "careful" and not whole:
            right, why = self.skimming(number), {"thinking": ""}
        elif part == "careful":
            self._tried[user] = self._tried.get(user, 0) + 1
            right, why = self.careful(number, self._tried[user]), {"thinking": ""}
        else:
            right = self.second(number, hint)
            why = {"changed_by": "Not quite" if right else ""}
            why = {"changed_by": step.hint} if right and hint else why
        answer = self._answer(step, user, right)
        return QUIET | why | {"answer": answer} | self.says(part, number)

    def _answer(self, step, page: str, right: bool):
        if step.kind == "choice":
            if right:
                return letter_of(step.answer, page)
            tried = re.findall(r"^  ([A-Z])\. .* \(your first try\)$", page, re.MULTILINE)
            wrong = [letter_of(o, page) for o in step.options if o != step.answer]
            return next(letter for letter in sorted(wrong) if letter not in tried)
        if step.kind == "order":
            letters = [letter_of(item, page) for item in step.answer]
            return letters if right else letters[::-1]
        if step.kind == "number":
            return str(step.answer if right else step.answer * 3 + 7)
        return step.answer if right else f"7*({step.answer})"

    def _clues(self, user: str) -> dict:
        answers = []
        for block in user.split("\n\n"):
            found = re.search(r"^Step (\d+)$", block, re.MULTILINE)
            if not found:
                continue
            number = int(found.group(1))
            step = next(
                v.steps[number - 1]
                for v in self.versions
                if all(f". {o}" in block for o in v.steps[number - 1].options)
            )
            right = self.clue(number, "Hint: " in block)
            answers.append({"step": number, "answer": self._answer(step, block, right)})
        return {"answers": answers}

    def _wording(self, user: str) -> dict:
        """The guesses from options whose subject words are hidden."""
        answers = []
        for block in user.split("\n\n"):
            found = re.search(r"^Step (\d+)$", block, re.MULTILINE)
            if not found:
                continue
            number = int(found.group(1))
            pairs = ((v.steps[number - 1], block) for v in self.versions)
            step, page = next((s, p) for s, b in pairs if (p := _as_shown(s.options, b)))
            right = self.wording(number) if self.wording else self.clue(number, False)
            answers.append({"step": number, "answer": self._answer(step, page, right)})
        return {"answers": answers}


HISTORY_SOURCE = Source(
    id="harbor_petition",
    title="Petition of the Harbor Workers",
    author="A made-up author for this test",
    date="March 3, 1771",
    text=(
        "We ask that the new duty on rope and sailcloth be lifted, for it falls on those "
        "who earn least.\n\nWe do not ask to be free of every tax, but of one we had no "
        "voice in making."
    ),
    credit="A test archive",
    url="https://example.org/harbor-petition",
)


class ScriptedRun:
    """A whole scripted run: writer, checkers and students, for `written` (the problems
    the writer gives back, one per idea, in order) and any `saved` problems students
    also walk through. Each call costs `price`."""

    def __init__(self, written=(), saved=(), price: float = 0.01, review=None, **student) -> None:
        self.written, self.price = list(written), price
        self.review = review or (lambda number: {})
        self.behaviour = student
        self.problems = [*written, *saved]
        self.students = [ScriptedStudent(p, **student) for p in self.problems]
        self.spent_usd = 0.0
        self.calls: list[str] = []
        self.users: list[str] = []

    def add(self, problem: Problem) -> None:
        """Also know this problem's answers, for a student who meets it."""
        self.students.append(ScriptedStudent(problem, **self.behaviour))

    def ask(self, role, system, user, schema, *, images=()):
        self.calls.append(role)
        self.users.append(user)
        self.spent_usd += self.price
        return getattr(self, f"_{role}")(system, user, schema)

    def _student(self, system, user, schema):
        fits = [s for s in self.students if s.can_play(user)]
        return fits[-1].ask("student", system, user, schema)

    def _outline(self, system, user, schema):
        return self.outline

    def _ideas(self, system, user, schema):
        skills = schema["properties"]["ideas"]["items"]["properties"]["skills"]["items"]["enum"]
        ideas = []
        for problem in self.written:
            used = list(dict.fromkeys(s.skill for s in problem.steps))
            if not set(used) <= set(skills):
                continue  # an idea for another subject's lesson
            idea = {
                "title": problem.title,
                "setting": "s",
                "asks": "a",
                "skills": used,
                "difficulty": problem.difficulty,
                "twist": "t",
            }
            ideas.append(idea | ({"source": problem.source} if problem.source else {}))
        return {"ideas": ideas}

    def _choose(self, system, user, schema):
        return {"titles": [p.title for p in self.written]}

    def _write(self, system, user, schema):
        idea = user.split("The idea to write:\n", 1)[1]
        problem = next(p for p in self.written if f'"title": "{p.title}"' in idea.split("}")[0])
        return problem_to_reply(problem)

    def _solve(self, system, user, schema):
        view = view_in(user)
        for student in self.students:
            for filled in student.versions:
                if filled.prompt == view["prompt"]:
                    if student.versions[0].source and "source" not in view:
                        return {"steps": [{"work": "", "answer": ""} for _ in filled.steps]}
                    return {"steps": [{"work": "", "answer": s.answer} for s in filled.steps]}
        raise AssertionError("a problem the solver was not told about")

    def _review(self, system, user, schema):
        notes = self.review(self.calls.count("review"))
        items = schema["properties"]["scores"]["properties"]
        return {
            "scores": {item: 2 if item in notes else 5 for item in items},
            "notes": {item: notes.get(item, "") for item in items},
        }
