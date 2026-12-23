"""Say whether a student's answer to one step is right or wrong.

The helpers:

- can_read(step, given): `given` is what the student typed or picked. Gives back
  False when it cannot be read at all, such as "five" or "5.48 m/s" typed into a
  number step, so the page can ask the student to type it again instead of marking
  it wrong. The page should call this first, before check_answer.
- check_answer(step, given): gives back True if `given` is right by the rules of the
  step's kind, and False if not. A typed formula (an "expression" step) is right
  when it equals the answer formula for every value of its symbols (formulas.py).
- why_unreadable(step, given): for an expression step, why a typed formula cannot
  be read, or None. An answer of the wrong sort, such as nothing at all
  or a word where a number belongs, is simply wrong; it never stops the program.
- read_number(given): the number that was typed, or None if it is not one.
- rounding_note(step, problem_prompt): what the page says about rounding beside the
  number box, or None where the answer must match exactly or the question already
  says how to round. Whoever does what it says is never marked wrong for rounding.

A number may be typed with the minus sign "−" that some keyboards and pasted text
use, and with commas between groups of three digits, like 1,400 or -12,000.5. Any
other comma, like 5,48 or 01,400, cannot be read, because it might mean 5.48 or 548.
An underscore, like 1_4, cannot be read either, so a slip is not taken as 14.
Python's own other number forms, such as 1e3 for 1000, are also read. So are a plain
fraction of two whole numbers, like 15/2, and a power of ten, like 2.74 x 10^3 (agent
test run, 2026-12-22). Anything else with a slash or a power, like 1/0, 1/2/3 or a
date, is asked again, and so are two years with a slash (1763/64) when the question
asks for a year.

The step is expected to come from a course that passed validate_course in models.py,
so its own answer already has the right sort of value for its kind.

Nothing here knows about algebra or physics, and nothing here touches the web
server or stored data.
"""

import math
import re

from practice_engine.formulas import FormulaError, equivalent, parse
from practice_engine.models import Step

# The minus sign "−" (a different character from the hyphen "-" on most keyboards)
# that phones, word processors and pasted text often use. It is read as a minus.
_TYPOGRAPHIC_MINUS = "\u2212"
# A number with commas between groups of three digits, like 1,400 or -12,000.5:
# an optional sign, one to three digits not starting with 0, then one or more ",ddd"
# groups, then an optional decimal part. Any other use of a comma does not match.
_THOUSANDS_PATTERN = re.compile(r"[+-]?[1-9]\d{0,2}(,\d{3})+(\.\d*)?")

# A fraction of two whole numbers, like 15/2 or -1,400/3. The sign goes in front. Not
# 1.5/2 or 7 1/2: those are asked again, so 7 1/2 is never taken for 71/2.
_WHOLE = r"(?:[1-9][0-9]{0,2}(?:,[0-9]{3})+|[0-9]+)"
_FRACTION = re.compile(rf"([+-]?{_WHOLE})\s*[/\u2044]\s*({_WHOLE})")
# A power of ten, like 2.74 x 10^3, 2.74*10**-3, 2.74 \u00d7 10\u00b3 or 10^3 alone.
_RAISED = str.maketrans(
    "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b", "0123456789-"
)
_POWER_OF_TEN = re.compile(
    r"(?:([+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+))\s*[xX*\u00d7\u00b7]\s*)?10\s*"
    r"(?:(?:\^|\*\*)\s*(?:([+-]?[0-9]{1,3})|\(\s*([+-]?[0-9]{1,3})\s*\))"
    r"|([\u207b]?[\u2070\u00b9\u00b2\u00b3\u2074-\u2079]{1,3}))"
)
# A question whose answer is a year; generate.py makes such an answer match exactly. "In
# the year 1790" and "the year's rainfall" name a year without asking for one.
ASKS_A_YEAR = re.compile(
    r"\b(?:what|which) (?:(?:calendar|exact) )?year\b"
    r"|\b(?:give|name|state|type|enter|write|find|is|was) the (?:(?:calendar|exact) )?year\b"
    r"(?![-'\u2019]| [0-9])",
    re.IGNORECASE,
)
# Two years written together, like 1763/64 or 1763/1764.
_TWO_YEARS = re.compile(r"([0-9]{4})\s*[/\u2044]\s*(?:[0-9]{2}|[0-9]{4})")
_YEARS = range(1000, 2101)

# A question that says how to round. "A round track" or "the distance to the nearest
# star" does not, but "the distance to the nearest meter" does. When in doubt it counts,
# since silence is better than telling a student two opposite things.
_A_FEW = r"(?:[0-9]+|one|two|three|four|five|six)"
_UNITS = (
    r"(?:(?:kilo|centi|milli|micro|nano|mega|giga)?(?:met(?:er|re)|gram|newton|joule|watt|volt"
    r"|amp|ampere|ohm|coulomb|pascal|hertz|second|lit(?:er|re))|degree|radian|kelvin|minute|hour"
    r"|day|week|month|year|decade|century|inch|foot|yard|mile|acre|pound|ounce|ton|tonne|cent"
    r"|penny|dollar|euro|percent|unit|number|mm|cm|km|m|mg|g|kg|n|j|kj|w|kw|s|ms|m/s|km/h)s?"
)
SAYS_ROUNDING = re.compile(
    r"\bsignificant (?:figure|digit)|\bsig\.? figs?\b|\b[0-9]+ ?s\.? ?f\b|\bdecimals?\b"
    r"|\bexact (?:value|answer|number|fraction)|\bas an? (?:\w+ )?fraction\b(?! of)"
    r"|\bwhole[- ]numbers?\b|\bintegers?\b"
    r"|\bnearest (?:whole|one|ten|hundred|thousand|[0-9])"
    rf"|\bnearest {_UNITS}\b|(?<!\bdistance )(?<!\bfar )(?<!\bit )(?<!\bway )\bto the nearest\b"
    rf"|\b(?:to|give|keep) (?:at least )?{_A_FEW} (?:figures?|digits?)\b"
    r"|\bround(?:ed|ing)? (?:your|the answer|it|to|off|up|down)\b"
    rf"|\bround(?:ed|ing)?\b[^.?!]{{0,40}}\bto {_A_FEW}\b",
    re.IGNORECASE,
)
# Three figures is what the blind solver is told too (prompts.py). A step that allows
# less than that asks for more, up to as many as a computer keeps.
_FEWEST_FIGURES, _MOST_FIGURES = 3, 15

# Numbers on a computer are stored in binary, so 5.48 - 5.43 comes out as
# 0.05000000000000071 instead of exactly 0.05. This tiny extra allowance makes an
# answer that sits exactly on the edge of the tolerance count as right.
_ROUNDING_SLACK = 1e-9


def can_read(step: Step, given: object) -> bool:
    """False if `given` cannot be read as an answer to `step` at all, True otherwise.

    A wrong answer that can be read, such as 240 instead of -240, gives True here;
    check_answer then says it is wrong. A typing slip should not cost the student
    their first try (PRD decision 9; research report, change 1).
    """
    if step.kind == "choice":
        return isinstance(given, str)
    if step.kind == "number":
        return _number_for(step, given) is not None
    if step.kind == "order":
        return isinstance(given, list) and all(isinstance(item, str) for item in given)
    if step.kind == "expression":
        return why_unreadable(step, given) is None
    return False  # a kind we do not know; validate_course reports it


def why_unreadable(step: Step, given: object) -> str | None:
    """For an expression step: why the typed formula cannot be read, in plain words,
    or None if it can. A slip like a missing bracket asks again instead of counting
    as wrong."""
    if not isinstance(given, str):
        return "Type a formula."
    try:
        parse(given, step.symbols or [])
    except FormulaError as error:
        return str(error)
    return None


def check_answer(step: Step, given: object) -> bool:
    """True if `given` is a right answer to `step`, False otherwise.

    `object` means `given` may be any sort of value; each kind checks for itself
    that it got the sort it expects.
    """
    if step.kind == "choice":
        return _check_choice(step, given)
    if step.kind == "number":
        return _check_number(step, given)
    if step.kind == "order":
        return _check_order(step, given)
    if step.kind == "expression":
        if why_unreadable(step, given) is not None:
            return False
        return equivalent(given, step.answer, step.symbols or [])
    return False  # a kind we do not know; validate_course reports it


def _same_text(first: str, second: str) -> bool:
    """True if two texts match once capitals and spaces at the ends are ignored.

    The same idea as _repeats in models.py.
    """
    return first.strip().casefold() == second.strip().casefold()


def _check_choice(step: Step, given: object) -> bool:
    # A choice is picked as a text; anything else, such as a list or nothing, is wrong.
    if not isinstance(given, str):
        return False
    return _same_text(given, step.answer)


def _check_number(step: Step, given: object) -> bool:
    number = _number_for(step, given)
    if number is None:
        return False
    if step.tolerance is None:
        # No tolerance: the number must match. 5 and 5.0 count as the same number.
        return number == step.answer
    return abs(number - step.answer) <= step.tolerance + _ROUNDING_SLACK


def _number_for(step: Step, given: object) -> float | None:
    """The number given as an answer to this step. Where the answer is a year, 1763/64
    means two years, so it is asked again, not worked out. The question may not say
    "year" ("When was it signed?"), so an answer that could be one counts too: worked
    out, 1763/64 is far below any year, so nobody loses a right answer."""
    if isinstance(given, str) and re.search(r"[/\u2044]", given):
        two_years = _TWO_YEARS.fullmatch(given.strip())
        if ASKS_A_YEAR.search(step.prompt) or (
            two_years and int(two_years[1]) in _YEARS and step.answer in _YEARS
        ):
            return None
    return read_number(given)


def read_number(given: object) -> float | None:
    """Turn what the student gave into a number, or None if it is not one."""
    # A true/false is not a number here, even though Python treats True as 1.
    if isinstance(given, bool):
        return None
    if isinstance(given, int | float):
        try:
            number = float(given)
        except OverflowError:
            return None  # a whole number far too big to be an answer, such as 10**400
    elif isinstance(given, str):
        text = given.strip().replace(_TYPOGRAPHIC_MINUS, "-")
        if "_" in text:
            return None  # Python would read 1_4 as 14, hiding a typing slip
        if (worked_out := _fraction_or_power(text)) is not None:
            text = worked_out
        if "," in text:
            if not _THOUSANDS_PATTERN.fullmatch(text):
                return None  # a comma that is not between groups of three, like 5,48
            text = text.replace(",", "")
        try:
            number = float(text)
        except ValueError:
            return None  # the text is not a number, such as "five" or ""
    else:
        return None  # nothing, a list, or some other sort of value
    # "nan" and "inf" read as special numbers that are never an ordinary answer.
    if not math.isfinite(number):
        return None
    return number


def _fraction_or_power(text: str) -> str | None:
    """A fraction or a power of ten as an ordinary number, still as text ("7.5" for
    "15/2"), or None if the text is neither. Nothing typed is ever run as code."""
    if match := _FRACTION.fullmatch(text):
        top, bottom = (float(part.replace(",", "")) for part in match.groups())
        # Two numbers too big for a computer give "nan", which is refused later.
        return repr(top / bottom) if bottom else None
    if match := _POWER_OF_TEN.fullmatch(text):
        front, plain, bracketed, raised = match.groups()
        power = plain or bracketed or raised.translate(_RAISED)
        return f"{front or 1}e{power}"
    return None


def rounded(value: float, figures: int) -> str:
    """The number to so many significant figures, written out (1200, never 1.2e+03)."""
    if value == 0:
        return "0"
    places = figures - 1 - math.floor(math.log10(abs(value)))
    return f"{round(value, places):.{max(places, 0)}f}"


def figures_to_keep(step: Step, problem_prompt: str) -> int | None:
    """How many significant figures a rounded answer to this step needs to count as
    right: 3, or more where the step allows less. None when there is nothing to say: not
    a number step, a whole number that must match (a year, a count), or a question that
    says how to round. `step` and the problem's text have their numbers filled in."""
    answer = step.answer
    if step.kind != "number" or type(answer) not in (int, float):
        return None
    if step.tolerance is None and float(answer).is_integer():
        return None
    if ASKS_A_YEAR.search(step.prompt) or SAYS_ROUNDING.search(f"{problem_prompt} {step.prompt}"):
        return None
    for figures in range(_FEWEST_FIGURES, _MOST_FIGURES):
        if check_answer(step, rounded(answer, figures)):
            return figures
    return _MOST_FIGURES


def rounding_note(step: Step, problem_prompt: str) -> str | None:
    """What the page says beside the number box about rounding, or None. It starts with
    "If", and shows whether or not this version's answer comes out even, so it says
    nothing about the answer."""
    figures = figures_to_keep(step, problem_prompt)
    if figures is None:
        return None
    digits = "123456789012345"[:figures]
    return (
        f"If you round, keep at least {figures} significant figures, like "
        f"{digits[:2]}.{digits[2:]} or 0.0{digits}."
    )


def _check_order(step: Step, given: object) -> bool:
    # The order is given as a list of texts, one per item.
    if not isinstance(given, list) or len(given) != len(step.answer):
        return False
    # zip pairs the student's first item with the answer's first item, and so on.
    # strict=True would stop with an error if the lengths differed (ruled out above).
    for item, correct in zip(given, step.answer, strict=True):
        if not isinstance(item, str) or not _same_text(item, correct):
            return False
    return True
