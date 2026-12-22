"""A scripted student for the tests of agent test runs (step T7k).

It plays every part an AI plays in a walk through one problem. It finds which step it is
on from the page it is sent, as a real one must, and looks the right answer up in the
problem, which a real one never sees. No test reaches the real service.
"""

import re

from practice_engine import agent_prompts
from practice_engine.models import TEMPLATE_VARIANTS, Problem, Source, fill_problem, is_template

_ON_STEP = re.compile(r"^Step (\d+) of \d+(?: \(|$)", re.MULTILINE)
QUIET = {"confusing_words": "", "confusion": "", "would_stop": False, "why_stop": ""}


def letter_of(text: str, page: str) -> str:
    """The letter in front of an option or item, reading from the bottom of the page
    (the step being worked is last)."""
    pattern = re.compile(rf"^  ([A-Z])\. {re.escape(text)}(?: \(your first try\))?$", re.MULTILINE)
    return pattern.findall(page)[-1]


class ScriptedStudent:
    """`careful(step, try_number)`, `second(step, hint_shown)` and `clue(step, hint_shown)`
    say whether to be right there. `pages` keeps every page sent, by the part played."""

    def __init__(
        self,
        problem: Problem,
        careful=lambda step, number: True,
        second=lambda step, hint: hint,
        clue=lambda step, hint: False,
        planted=lambda step: False,
        says=lambda part, step: {},
        cost: float = 0.0,
    ) -> None:
        versions = range(1, TEMPLATE_VARIANTS + 1) if is_template(problem) else [None]
        self.versions = [fill_problem(problem, v) for v in versions]
        self.careful, self.second, self.clue = careful, second, clue
        self.planted, self.says, self.cost = planted, says, cost
        self.spent_usd = 0.0
        self.pages: list[tuple[str, str]] = []
        self._tried: dict[str, int] = {}

    def ask(self, role, system, user, schema, *, images=()):
        assert role == "student"
        self.spent_usd += self.cost
        part = {
            agent_prompts.CAREFUL_SYSTEM: "careful",
            agent_prompts.MISTAKES_SYSTEM: "mistakes",
            agent_prompts.SECOND_TRY_SYSTEM: "second",
            agent_prompts.CLUES_SYSTEM: "clues",
        }[system]
        self.pages.append((part, user))
        if part == "clues":
            return self._clues(user)
        problem = next((v for v in self.versions if v.prompt in user), self.versions[0])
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
