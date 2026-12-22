"""Test the test: do the AI students notice a problem that is spoiled on purpose? (T7k)

Before believing what AI students say about new problems, this gives them good ones, then
the same ones broken in a known way. Each break has a sign the walk should show, and the
sound problem should not show it. A break that goes unnoticed, or a sound problem that
is blamed, means the test needs fixing first.

The breaks: a wrong answer stored, a hint that tells the answer, hints and feedback that
say nothing, and a given number left out.

How to read this file: see models.py.
"""

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from practice_engine.agent_report import Calibration
from practice_engine.agent_student import Walk, verdicts
from practice_engine.models import Problem

# Verdicts that say a problem is wrong, unclear or gives its answer away. A sound
# problem with one of these was blamed for nothing (or has a real fault: read it).
_BLAME = {"unfair_or_wrong_key", "unclear", "stuck_typing", "hint_gives_away"}


def wrong_key(problem: Problem) -> Problem | None:
    """The first choice step's stored answer becomes one of its wrong options."""
    spoiled = problem.model_copy(deep=True)
    for step in spoiled.steps:
        if step.kind == "choice" and step.options and step.feedback:
            right = step.answer
            step.answer = next(option for option in step.options if option != right)
            step.feedback.pop(step.answer, None)
            step.feedback[right] = "That is not the one."
            step.explanation = "This is the one that fits."
            return spoiled
    return None


def telling_hint(problem: Problem) -> Problem | None:
    """The first choice step's hint says the right option."""
    spoiled = problem.model_copy(deep=True)
    for step in spoiled.steps:
        if step.kind == "choice":
            step.hint = f"The right one is: {step.answer}"
            return spoiled
    return None


def empty_hints(problem: Problem) -> Problem | None:
    """Every hint and every wrong option's feedback says nothing."""
    spoiled = problem.model_copy(deep=True)
    for step in spoiled.steps:
        step.hint = "Think about this step again."
        if step.feedback:
            step.feedback = dict.fromkeys(step.feedback, "That is not right.")
    return spoiled


def missing_number(problem: Problem) -> Problem | None:
    """A given number is left out of the problem's text. Only a number that is said
    nowhere else, or a student could still find it."""
    if not any(step.kind == "number" for step in problem.steps):
        return None
    elsewhere = " ".join(
        " ".join([step.prompt, *(step.options or [])]) for step in problem.steps
    ) + str(problem.graph)
    for name in problem.numbers:
        blank = re.compile(r"\{" + re.escape(name) + r"(:[^}]*)?\}")
        if blank.search(problem.prompt) and not re.search(rf"\b{re.escape(name)}\b", elsewhere):
            spoiled = problem.model_copy(deep=True)
            spoiled.prompt = blank.sub("some", problem.prompt)
            return spoiled
    return None


@dataclass(frozen=True)
class Spoil:
    """One way to break a problem, and the signs that a student noticed. When `gone` is
    set, the sign is that this verdict, seen on the sound problem, is no longer there."""

    name: str
    make: Callable[[Problem], Problem | None]
    signs: tuple[str, ...] = ()
    gone: str = ""


SPOILS = (
    Spoil("a wrong stored answer", wrong_key, ("unfair_or_wrong_key",)),
    Spoil(
        "a hint that tells the answer",
        telling_hint,
        ("hint_gives_away", "answerable_without_question"),
    ),
    Spoil("hints that say nothing", empty_hints, gone="hint_worked"),
    Spoil(
        "a given number left out",
        missing_number,
        ("unfair_or_wrong_key", "unclear", "stuck_typing"),
    ),
)


def calibrate(
    problems: Sequence[Problem], walk_one: Callable[[Problem, str], Walk]
) -> Iterator[Calibration]:
    """Walk one problem for each way of breaking it, sound and then spoiled, and say
    whether each came out as it should, a pair at a time, so a stop keeps the pairs
    already done. Short problems first, since they cost less, and a different one each
    time when there are enough."""
    used: set[str] = set()
    for spoil in SPOILS:
        ready = [
            (p, s) for p in sorted(problems, key=lambda p: len(p.steps)) if (s := spoil.make(p))
        ]
        ready.sort(key=lambda pair: pair[0].id in used)
        if not ready:
            continue
        sound, spoiled = ready[0]
        used.add(sound.id)
        spoiled.id = f"{sound.id}_spoiled"
        before = _said(walk_one(sound, "shaky"))
        after = _said(walk_one(spoiled, "shaky"))
        if spoil.gone:
            sound_ok, noticed = spoil.gone in before, bool(after) and spoil.gone not in after
            looked_for = f"at least one {spoil.gone}"
        else:
            sound_ok, noticed = not _BLAME & set(before), bool(set(spoil.signs) & set(after))
            looked_for = "no blame"
        yield Calibration(
            problem=sound.id,
            spoiled="nothing",
            looked_for=looked_for,
            found=sound_ok,
            said=before,
        )
        yield Calibration(
            problem=sound.id,
            spoiled=spoil.name,
            looked_for=f"no {spoil.gone}" if spoil.gone else " or ".join(spoil.signs),
            found=noticed,
            said=after,
        )


def _said(walked: Walk) -> list[str]:
    """Each verdict once, in the order the steps gave them."""
    return list(dict.fromkeys(v for step in walked.steps for v in verdicts(step)))
