"""The automatic checks an AI-written problem must pass before any student sees it (T7).

A problem is checked in four ways, cheapest first (decided 2026-11-29):
(a) the course checker, validate_course in models.py, never relaxed;
(c) the house rules, checked by code here: rule_faults;
(b) a blind re-solve by a second AI: resolve_faults (T7d);
(d) a quality review against a written rubric (T7e).

Each check gives back a list of faults, one plain sentence each, starting "step N: "
or "problem: ". An empty list means the problem passed. The faults go back to the AI
as notes for a rewrite, so they say exactly what to fix.

The house rules come from my 3.2 tryout (2026-11-29): a hint helps without giving the
answer away, every step says why its answer is right, a problem is neither a single
question nor a marathon, and a choice step is not a coin flip.

How to read this file: see models.py.
"""

import json
import re

from practice_engine import prompts
from practice_engine.ai import AIClient
from practice_engine.checking import can_read, check_answer
from practice_engine.formulas import FormulaError, show_number
from practice_engine.models import TEMPLATE_VARIANTS, Problem, Step, fill_problem, is_template

# A problem has at least 2 steps (one step is a plain question, not step-by-step) and
# at most 9 (more is a marathon: the 3.2 problems I liked have 5 to 8).
MIN_STEPS = 2
MAX_STEPS = 9
# Fewer options make a choice step a guess: with 2, half of all guesses are right.
MIN_OPTIONS = 3
# The variants of a template the blind solver is given: three far apart, so a problem
# that only works for some numbers is caught. A fixed problem is solved three times,
# since the solver may slip once (decided 2026-11-29).
SOLVE_VARIANTS = (1, 67, 133)
# How much of the solver's working goes into a fault, in characters.
_WORK_SHOWN = 300


def rule_faults(problem: Problem) -> list[str]:
    """The house rules a problem breaks, as plain sentences. A template's hints are
    checked in every variant a student can get (1 to TEMPLATE_VARIANTS); a fixed
    problem's once."""
    faults = []
    count = len(problem.steps)
    if not MIN_STEPS <= count <= MAX_STEPS:
        faults.append(
            f"problem: it has {count} step{'s' if count != 1 else ''}; "
            f"a problem needs {MIN_STEPS} to {MAX_STEPS}."
        )
    for position, step in enumerate(problem.steps, start=1):
        if step.explanation is None or not step.explanation.strip():
            faults.append(f"step {position}: there is no explanation of why the answer is right.")
        if step.kind == "choice" and len(step.options or []) < MIN_OPTIONS:
            faults.append(
                f"step {position}: a choice step needs at least {MIN_OPTIONS} options; "
                f"it has {len(step.options or [])}."
            )
    return faults + _hint_faults(problem)


def _hint_faults(problem: Problem) -> list[str]:
    """A hint that shows its own step's answer: a number step's number, or a choice
    step's right option word for word. Reported once per step, at the first variant
    where it happens."""
    variants = range(1, TEMPLATE_VARIANTS + 1) if is_template(problem) else [None]
    found: dict[int, str] = {}  # step position -> its fault
    for variant in variants:
        try:
            filled = fill_problem(problem, variant)
        except FormulaError:
            return [f"problem: variant {variant} cannot be filled in."]
        for position, step in enumerate(filled.steps, start=1):
            if position in found:
                continue
            where = f" in variant {variant}" if variant is not None else ""
            shown = _number_shown(step, filled.prompt)
            if shown is not None:
                found[position] = (
                    f"step {position}: the hint shows the answer ({shown}){where}; "
                    "say how to work it out instead."
                )
            elif _names_right_option(step):
                found[position] = (
                    f"step {position}: the hint names the right option{where}; "
                    "point to the idea instead."
                )
    return [found[position] for position in sorted(found)]


def _number_shown(step: Step, prompt: str) -> str | None:
    """The answer of a number step as it appears in the hint, or None. A number
    already given in the question gives nothing away, so it does not count."""
    if step.kind != "number" or type(step.answer) not in (int, float):
        return None
    for text in {show_number(step.answer), f"{step.answer:g}".replace("-", "−")}:
        if _has_number(step.hint, text) and not _has_number(prompt, text):
            return text
    return None


def _has_number(text: str, number: str) -> bool:
    """Whether `number` appears in `text` as a whole number: "3" is not in "30" or
    "3.5", but is in "3 m"."""
    return re.search(rf"(?<![\d.]){re.escape(number)}(?!\.?\d)", text) is not None


def _names_right_option(step: Step) -> bool:
    """Whether a choice step's hint quotes the right option, and no wrong one (a hint
    that lists every option gives nothing away)."""
    if step.kind != "choice" or not isinstance(step.answer, str):
        return False
    hint = step.hint.casefold()
    wrong = [option for option in step.options or [] if option != step.answer]
    return step.answer.casefold() in hint and not any(o.casefold() in hint for o in wrong)


def student_view(problem: Problem) -> dict:
    """What a student sees of an already filled-in problem, and nothing more: no
    answer, hint, explanation or feedback. Options and order items are sorted, so
    their order gives nothing away."""
    steps = []
    for position, step in enumerate(problem.steps, start=1):
        shown: dict = {"position": position, "prompt": step.prompt, "kind": step.kind}
        if step.kind == "choice":
            shown["options"] = sorted(step.options or [])
        elif step.kind == "order" and isinstance(step.answer, list):
            shown["items"] = sorted(step.answer)
        elif step.kind == "expression":
            shown["symbols"] = list(step.symbols or [])
        steps.append(shown)
    graph = None
    if problem.graph is not None:
        graph = problem.graph.model_dump()
    return {"title": problem.title, "prompt": problem.prompt, "graph": graph, "steps": steps}


def resolve_faults(ai: AIClient, problem: Problem) -> list[str]:
    """Check b: a second AI solves the problem seeing only what a student sees, once
    for each of SOLVE_VARIANTS, and must reach the stored answer of every step. Every
    disagreement is a fault: either the stored answer is wrong, or the question does
    not say enough to reach it. The solver's answers are read by the same rules as a
    student's (checking.py), so an answer in an odd form is a fault, not a crash."""
    template = is_template(problem)
    faults = []
    for number, variant in enumerate(SOLVE_VARIANTS, start=1):
        filled = fill_problem(problem, variant if template else None)
        where = f"variant {variant}" if template else f"try {number}"
        user = (
            "Solve this problem. It is given as JSON, the way a student sees it.\n\n"
            "Problem:\n" + json.dumps(student_view(filled), ensure_ascii=False, indent=1)
        )
        reply = ai.ask("solve", prompts.SOLVER_SYSTEM, user, prompts.solver_schema())
        given = reply.get("steps") if isinstance(reply, dict) else None
        given = given if isinstance(given, list) else []
        for position, step in enumerate(filled.steps, start=1):
            entry = given[position - 1] if position <= len(given) else None
            if not isinstance(entry, dict) or "answer" not in entry:
                faults.append(f"{where}, step {position}: the solver gave no answer.")
                continue
            answer = entry["answer"]
            if can_read(step, answer) and check_answer(step, answer):
                continue
            fault = (
                f"{where}, step {position}: a solver who saw only the question answered "
                f"{_shown(answer)}; the stored answer is {_stored(step)}."
            )
            work = str(entry.get("work") or "").strip()
            if work:
                cut = work if len(work) <= _WORK_SHOWN else work[:_WORK_SHOWN].rstrip() + "..."
                fault += f" Its working: {cut}"
            faults.append(fault)
    return faults


def _shown(answer: object) -> str:
    """The solver's answer, quoted for a fault."""
    if isinstance(answer, list):
        return "'" + " → ".join(str(item) for item in answer) + "'"
    return f"'{answer}'"


def _stored(step: Step) -> str:
    """A step's stored answer as a person reads it."""
    if isinstance(step.answer, list):
        return " → ".join(step.answer)
    if step.kind == "number" and type(step.answer) in (int, float):
        return show_number(step.answer)
    return str(step.answer)
