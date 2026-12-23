"""Test the test: do the AI students notice a problem that is spoiled on purpose? (T7k)

Before believing what AI students say about new problems, this gives them good ones, then
the same ones broken in a known way. Each break has a sign the walk should show, and the
sound problem should show no fault at all. A break that goes unnoticed, or a sound
problem that is blamed, means the test needs fixing first. Every kind of planted mistake
that a real run uses gets a turn. A walk that stopped early tested nothing, and says so.

The breaks: a wrong answer stored, a hint that tells the answer, options whose wording
tells the answer, hints and feedback that say nothing, and a given number left out.

How to read this file: see models.py.
"""

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from practice_engine.agent_page import leaves_something_out
from practice_engine.agent_report import FINE, Calibration, _evidence
from practice_engine.agent_student import Walk, can_hide, verdicts
from practice_engine.models import Problem, fill_problem, is_template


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


def telling_options(problem: Problem) -> Problem | None:
    """In the first choice step whose subject can be hidden, only the right option is put
    with a careful word ("may"), so it stands out to a student who knows nothing. The
    checks in code let this clue through, so a real problem could have it."""
    spoiled = problem.model_copy(deep=True)
    for step in spoiled.steps:
        if step.kind == "choice" and can_hide(step.options or []):
            said = {
                option: f"This {'may' if option == step.answer else 'must'} be it: {option}"
                for option in step.options or []
            }
            step.options, step.answer = list(said.values()), said[step.answer]
            step.feedback = {said[option]: why for option, why in (step.feedback or {}).items()}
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
    """One way to break a problem, the kind of student to try it on, and the signs that
    a student noticed. When `gone` is set, the sign is that this verdict, seen on the
    sound problem, is no longer there."""

    name: str
    make: Callable[[Problem], Problem | None]
    profile: str
    signs: tuple[str, ...] = ()
    gone: str = ""


SPOILS = (
    Spoil("a wrong stored answer", wrong_key, "misreader", ("unfair_or_wrong_key",)),
    Spoil(
        "a hint that tells the answer",
        telling_hint,
        "shaky",
        ("hint_gives_away",),
    ),
    Spoil("hints that say nothing", empty_hints, "shaky", gone="hint_worked"),
    Spoil(
        "a given number left out",
        missing_number,
        "impatient",
        ("unfair_or_wrong_key", "unclear", "stuck_typing", "no_answer"),
    ),
    Spoil(
        "options whose wording tells the answer",
        telling_options,
        "misreader",
        ("answerable_without_question",),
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
        if spoil.profile == "impatient":  # one with something to skip, if there is one
            ready.sort(key=lambda pair: not _can_be_skimmed(pair[0]))
        if not ready:
            continue
        sound, spoiled = ready[0]
        used.add(sound.id)
        spoiled.id = f"{sound.id}_spoiled"
        walks = [walk_one(sound, spoil.profile), walk_one(spoiled, spoil.profile)]
        tested = [_was_tested(walked) for walked in walks]
        before, after = (_said(walked) for walked in walks)
        sound_ok = not set(before) - FINE
        noticed = _shows_the_break(spoil, sound, spoiled, *walks)
        if spoil.gone:
            sound_ok = sound_ok and spoil.gone in before
            noticed = spoil.gone in before and spoil.gone not in after
            tested[1] = all(tested)  # nothing to compare with
        yield Calibration(
            problem=sound.id,
            profile=spoil.profile,
            spoiled="nothing",
            looked_for="no fault" + (f", and at least one {spoil.gone}" if spoil.gone else ""),
            found=sound_ok if tested[0] else None,
            said=_said_where(walks[0]) or [walks[0].stopped],
            evidence=[
                _evidence(step, verdict)
                for step in walks[0].steps
                for verdict in verdicts(step)
                if verdict not in FINE
            ],
        )
        yield Calibration(
            problem=sound.id,
            profile=spoil.profile,
            spoiled=spoil.name,
            looked_for=f"no {spoil.gone}" if spoil.gone else " or ".join(spoil.signs),
            found=noticed if tested[1] else None,
            said=_said_where(walks[1]) or [walks[1].stopped],
        )


def _shows_the_break(
    spoil: Spoil, sound: Problem, spoiled: Problem, before: Walk, after: Walk
) -> bool:
    """Whether a sign of the break came up at a step that was changed (any step, when only
    the problem's text was) and that did not show it already in the sound problem."""
    pairs = enumerate(zip(sound.steps, spoiled.steps, strict=True), start=1)
    changed = {position for position, (one, other) in pairs if one != other}
    already = {(step.step, verdict) for step in before.steps for verdict in verdicts(step)}
    return any(
        verdict in spoil.signs and (step.step, verdict) not in already
        for step in after.steps
        if not changed or step.step in changed
        for verdict in verdicts(step)
    )


def _was_tested(walked: Walk) -> bool:
    """Whether the walk says anything: it went to the end, or stopped because the
    careful student could give no answer, which is a finding."""
    return walked.complete or any(step.stuck or step.blank for step in walked.steps)


def _can_be_skimmed(problem: Problem) -> bool:
    filled = fill_problem(problem, 1) if is_template(problem) else problem
    return leaves_something_out(filled.prompt, bool(problem.source))


def _said(walked: Walk) -> list[str]:
    """Each verdict once, in the order the steps gave them."""
    return list(dict.fromkeys(v for step in walked.steps for v in verdicts(step)))


def _said_where(walked: Walk) -> list[str]:
    """Each verdict once, with the steps that gave it, like "hint_worked (step 1, 3)"."""
    at: dict[str, list[str]] = {}
    for step in walked.steps:
        for verdict in verdicts(step):
            at.setdefault(verdict, []).append(str(step.step))
    return [f"{verdict} (step {', '.join(steps)})" for verdict, steps in at.items()]
