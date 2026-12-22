"""The free part of an agent test run: what code alone can find wrong with a problem,
with no AI call and no opinion (T7k).

Three looks:

- typing_trouble: types each right answer the ways students type it (2 figures, with
  commas, a formula with the times signs left out) through the real answer checker. A
  right answer marked wrong is unfair; one asked for again is only friction. A unit is
  not tried: the page says "no units", and it always asks again.
- clue_pickers: a student who knows nothing and picks the longest option, or the one
  that shares most words with the hint. Far above chance, over many steps, means the
  options or hints give answers away. One step on its own says nothing.
- flip_flops: the quality reviewer faults words it let pass one draft earlier. Then
  the check may be what is unsteady, not the problem.

How to read this file: see models.py.
"""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from practice_engine.checking import can_read, check_answer
from practice_engine.formulas import FormulaError, pretty, to_latex
from practice_engine.models import TEMPLATE_VARIANTS, Problem, Step, fill_problem, is_template

# A question that says how to round, so another rounding is not "sensible".
_SAYS_ROUNDING = re.compile(r"significant|decimal|nearest|figures|\bround", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
_WORD = re.compile(r"[a-z]{4,}")  # short words ("the", "and") are no clue
_STEP_NAMED = re.compile(r"\bsteps?\s+(\d+)", re.IGNORECASE)
_REVIEW_ITEM = re.compile(r"^review, (\w+) ")


@dataclass(frozen=True)
class Trouble:
    """One way of typing a right answer that did not count as right."""

    step: int
    form: str  # like "2 figures"
    result: str  # "wrong" (unfair) or "asked again" (friction)
    example: str  # what was typed in the first version where it happened
    versions: int  # in how many of the problem's versions
    of: int  # how many versions were tried


def rounded(value: float, figures: int) -> str:
    """The number to so many significant figures, written out (1200, never 1.2e+03)."""
    if value == 0:
        return "0"
    places = figures - 1 - math.floor(math.log10(abs(value)))
    return f"{round(value, places):.{max(places, 0)}f}"


def typed_forms(step: Step, problem_prompt: str) -> list[tuple[str, str]]:
    """The right answer to a number or formula step, typed the ways a student would:
    (what it is called, what is typed). None for the kinds that are clicked."""
    if step.kind == "expression" and isinstance(step.answer, str):
        return _formula_forms(step)
    if step.kind != "number" or type(step.answer) not in (int, float):
        return []
    value = step.answer
    plain = rounded(value, 5)
    plain = plain.rstrip("0").rstrip(".") if "." in plain else plain
    forms = [("3 figures", rounded(value, 3))]
    text = f"{problem_prompt} {step.prompt}"
    fewest = min((_figures(n) for n in _NUMBER.findall(text)), default=3)
    if fewest <= 2 and not _SAYS_ROUNDING.search(text):
        # Science class teaches: as many figures as the least exact number given.
        forms.append(("2 figures", rounded(value, 2)))
    if abs(value) >= 1000:
        whole, _, rest = plain.partition(".")
        forms.append(("with commas", f"{int(whole):,}" + (f".{rest}" if rest else "")))
    if abs(value) >= 1000 or 0 < abs(value) < 0.01:
        power = math.floor(math.log10(abs(value)))
        forms.append(("as a power of ten", f"{rounded(value / 10**power, 3)} x 10^{power}"))
    if value < 0:
        forms.append(("with the long minus sign", plain.replace("-", "\u2212")))
    if value != int(value):
        fraction = Fraction(value).limit_denominator(12)
        if math.isclose(float(fraction), value, rel_tol=1e-9):
            forms.append(("as a fraction", f"{fraction.numerator}/{fraction.denominator}"))
    return forms


def _formula_forms(step: Step) -> list[tuple[str, str]]:
    symbols = step.symbols or []
    # Between two digits the sign has to stay: 2*3 is not 23.
    short = re.sub(r"(?<!\d)\*|\*(?!\d)", "", step.answer)
    return [
        ("as the page shows it", pretty(step.answer)),
        ("from the math box", to_latex(step.answer, symbols)),
        ("with times signs left out", short),
    ]


def _figures(number: str) -> int:
    """How many significant figures a written number has: 2.0 has 2, 0.05 has 1. The
    zeros at the end of a whole number may or may not count, so they count."""
    return len(number.replace(".", "").lstrip("0")) or 1


def typing_trouble(problem: Problem) -> list[Trouble]:
    """Every sensible way of typing a right answer that is marked wrong or can't be
    read, in every version of the problem a student can get."""
    versions = range(1, TEMPLATE_VARIANTS + 1) if is_template(problem) else [None]
    found: dict[tuple[int, str, str], list] = {}  # -> [first example, how many versions]
    for version in versions:
        try:
            filled = fill_problem(problem, version)
        except FormulaError:
            continue  # the course checker reports it
        for position, step in enumerate(filled.steps, start=1):
            for form, typed in typed_forms(step, filled.prompt):
                if not can_read(step, typed):
                    result = "asked again"
                elif not check_answer(step, typed):
                    result = "wrong"
                else:
                    continue
                found.setdefault((position, form, result), [typed, 0])[1] += 1
    return [
        Trouble(step, form, result, example, count, len(versions))
        for (step, form, result), (example, count) in sorted(found.items())
    ]


def clue_pickers(problems: Sequence[Problem]) -> dict[str, dict]:
    """How often a student who knows nothing would be right by following a clue, over
    every choice step of `problems`: right (a tie counts as a share), steps, the share
    expected by chance, and `at`, the steps ([problem, step]) where the clue points at
    the right option and no other. Empty when there is no choice step."""
    asked = [
        (problem.id, position, step)
        for problem in problems
        for position, step in enumerate(_first_version(problem).steps, start=1)
        if step.kind == "choice" and step.options
    ]
    steps = [step for _, _, step in asked]
    if not steps:
        return {}
    chance = round(sum(1 / len(s.options) for s in steps) / len(steps), 2)
    clues = {
        "the longest option": lambda step, option: len(option.split()),
        "shares most words with the hint": lambda step, option: _shared(option, step.hint),
        "shares most words with the question": lambda step, option: _shared(option, step.prompt),
    }
    scores = {}
    for name, score in clues.items():
        right, at = 0.0, []
        for problem_id, position, step in asked:
            best = max(score(step, option) for option in step.options)
            picked = [option for option in step.options if score(step, option) == best]
            right += (step.answer in picked) / len(picked)
            if picked == [step.answer]:
                at.append([problem_id, position])
        scores[name] = {
            "right": round(right, 2),
            "steps": len(steps),
            "chance": chance,
            "at": at,
        }
    return scores


def _first_version(problem: Problem) -> Problem:
    try:
        return fill_problem(problem, 1)
    except FormulaError:
        return problem.model_copy(update={"steps": []})


def _shared(first: str, second: str) -> int:
    return len(set(_WORD.findall(first.casefold())) & set(_WORD.findall(second.casefold())))


def flip_flops(drafts: Sequence[dict], tries: Sequence[Sequence[str]]) -> list[str]:
    """Faults the reviewer found in a step whose words, and the problem's text, had not
    changed since the draft before, where it raised no such fault. `drafts` are the
    writer's replies and `tries` the faults of each. Only two drafts in a row that both
    reached the reviewer can be compared."""
    found = []
    if len(drafts) != len(tries):
        return found  # a try with no draft: no telling which faults belong to which
    pairs = zip(drafts, drafts[1:], tries, tries[1:], strict=False)
    for number, (old, new, old_faults, new_faults) in enumerate(pairs, start=2):
        before = {m.group(1) for f in old_faults if (m := _REVIEW_ITEM.match(f))}
        if not before or old.get("prompt") != new.get("prompt"):
            continue
        for fault in new_faults:
            item = _REVIEW_ITEM.match(fault)
            if item is None or item.group(1) in before:
                continue
            for position in dict.fromkeys(int(n) for n in _STEP_NAMED.findall(fault)):
                old_step, new_step = (_step(draft, position) for draft in (old, new))
                if old_step is not None and old_step == new_step:
                    found.append(
                        f"draft {number}, step {position}: {item.group(1)} was fine one draft "
                        f"earlier with the same words. Now: {fault}"
                    )
    return found


def _step(draft: dict, position: int) -> dict | None:
    steps = draft.get("steps") or []
    return steps[position - 1] if 1 <= position <= len(steps) else None
