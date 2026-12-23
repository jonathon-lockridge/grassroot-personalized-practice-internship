"""The report of an agent test run: what failed, why, and what to fix next (T7k).

Every failure becomes a Finding with a cause, whether an automatic check, code alone or
an AI student found it. Causes are counted by how many problems they hit, over every
subject, since a cause that shows up in both physics and history is in the general
prompts or checks, and that is what to fix (never one course by hand). Each cause names
the place in the code where a fix would go. A fault whose cause is not known is printed
whole, so the table can't hide it.

What an AI student only said (confusing words nobody else noticed, "I would stop here")
is kept apart, as an opinion. The report ends with what no AI student can tell.

save_report writes report.md, to read, and report.json, with everything in it.

How to read this file: see models.py.
"""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from practice_engine.agent_student import (
    CLUE_TRIES,
    FRESH_TRIES,
    StepWalk,
    Walk,
    can_hide,
    every_time,
    verdicts,
)
from practice_engine.prompts import NO_ABILITY, PICTURE_RUBRIC, RUBRIC

# A cause is a pattern once it shows in this many different problems, or in this many
# subjects. Below that it is one story, and one story is not a reason to change a prompt.
# Steps don't count: one wrong number at step 2 is carried into every step after it.
PATTERN_PROBLEMS = 3
PATTERN_SUBJECTS = 2
# A clue is scored only over at least this many choice steps: over a few it is luck.
CLUE_STEPS = 10
# Two kinds of step are compared only once each has been tried this many times.
KIND_STEPS = 10
# A right answer marked wrong counts once it happens in this share of a problem's
# versions; in one version of 200 it is a rounding accident.
VERSION_SHARE = 0.05
# Causes serious enough to read by hand even once: a student may be told a right answer
# is wrong. Three careful students, asked apart, is already more than one story.
_SERIOUS = ("unfair_or_wrong_key", "stuck_typing", "no_answer")
# How much of a step's question, hint or feedback goes into the evidence, in characters.
_PROMPT_SHOWN = 90
_HINT_SHOWN = 160
# How many causes "Fix next" lists, and how much of an example it quotes, in characters.
FIX_NEXT = 5
_QUOTED = 520


@dataclass(frozen=True)
class Cause:
    """One reason problems fail: a short name for the report, and where a fix goes."""

    label: str
    fix: str
    says: str = ""  # a pattern that is in the fault's text (for the checks in code)


_RULES = "HOUSE_RULES in prompts.py"
CAUSES: dict[str, Cause] = {
    # Faults of the checks in code and of the blind solver, known by their wording.
    "shape": Cause(
        "the problem breaks the course format",
        "FORMAT_GUIDE in prompts.py",
        r"^Problem '|^problem: the reply |^problem: \(",
    ),
    "same_title": Cause(
        "the title is already taken",
        "IDEAS_SYSTEM in prompts.py",
        r"already has a problem called",
    ),
    "skill": Cause(
        "it practices the wrong skills for the lesson",
        f"{_RULES}, rule 9",
        r"has not been taught yet|no step practices",
    ),
    "length": Cause("too few or too many steps", f"{_RULES}, rule 3", r"a problem needs \d+ to"),
    "no_reason": Cause(
        "a step does not say why its answer is right",
        f"{_RULES}, rule 6",
        r"there is no explanation",
    ),
    "few_options": Cause(
        "too few options", f"{_RULES}, rule 7", r"a choice step needs at least \d+ options"
    ),
    "fixed_numbers": Cause(
        "the numbers never change", f"{_RULES}, rule 8", r"its numbers never change"
    ),
    "unseen_number": Cause(
        "a changing number is not in the text, or can't be worked out",
        "FORMAT_GUIDE in prompts.py",
        r"never shows in the question|cannot be filled in",
    ),
    "hint_shows_answer": Cause(
        "the hint shows the answer", f"{_RULES}, rule 5", r"the hint (shows the answer|names)"
    ),
    "option_stands_out": Cause(
        "the right option stands out without any knowledge",
        f"{_RULES}, rule 7",
        r"the longest by far|only wrong options use|the right option gives a reason",
    ),
    "repeats": Cause(
        "two steps share a hint or an answer",
        f"{_RULES}, rules 5 and 7",
        r"(hint|right option) is the same as",
    ),
    "no_ability": Cause("a step names no ability", f"{_RULES}, rule 12", r"it names no ability"),
    "misquote": Cause(
        "the source is misquoted", f"{_RULES}, rule 10", r"is not word for word in the"
    ),
    "picture_file": Cause(
        "the picture's file is missing", "find_pictures.py", r"picture's file is missing"
    ),
    "source_not_needed": Cause(
        "it can be answered without the source or picture",
        f"{_RULES}, rules 10 and 11",
        r"a solver who never saw the",
    ),
    "solver_disagrees": Cause(
        "a second AI reached another answer (a wrong answer or an unclear question)",
        "WRITER_SYSTEM in prompts.py; resolve_faults in generation_checks.py if it is a slip",
        r"a solver who saw only the question|the solver gave no answer",
    ),
    # Faults of the quality review, known by the name of the rubric question.
    **{
        f"review_{item}": Cause(f"reviewer: {words}", f"{fix} (RUBRIC '{item}' if too strict)")
        for item, words, fix in (
            ("clear", "a question is unclear", f"{_RULES}, rules 1 and 2"),
            ("one_right_answer", "another answer could be defended", f"{_RULES}, rule 7"),
            ("assumptions_stated", "something needed is not stated", f"{_RULES}, rule 1"),
            ("right_level", "too easy or too hard for the lesson", f"{_RULES}, rules 3 and 10"),
            ("skill_fit", "a step does not need its skill", f"{_RULES}, rules 3 and 12"),
            ("hints_help", "a hint gives the answer away or doesn't help", f"{_RULES}, rule 5"),
            ("why_explains", "a reason only repeats the answer", f"{_RULES}, rules 6 and 7"),
            ("different", "too much like another problem", "IDEAS_SYSTEM in prompts.py"),
            ("worth_doing", "not worth a student's time", "IDEAS_SYSTEM in prompts.py"),
            ("picture_needed", "the picture is not needed", f"{_RULES}, rule 11"),
            ("picture_alt", "can't be done without seeing the picture", f"{_RULES}, rule 11"),
        )
    },
    # What the students and the free checks found.
    "unfair_or_wrong_key": Cause(
        "careful students all give the same other answer (a wrong answer key, or unfair)",
        "check the problem by hand; if it passed the checks, resolve_faults missed it",
    ),
    "unclear": Cause(
        "careful students give different answers (an unclear question)", f"{_RULES}, rules 1 and 2"
    ),
    "stuck_typing": Cause(
        "a student could not type an answer the page can read", "checking.py and FORMAT_GUIDE"
    ),
    "no_answer": Cause(
        "a careful student left the answer empty (something needed may not be stated)",
        f"{_RULES}, rule 1; check the problem by hand",
    ),
    "hint_no_help": Cause(
        "the feedback and hint did not change a planted mistake", f"{_RULES}, rule 5"
    ),
    "hint_gives_away": Cause(
        "the hint's own words point at the right option, even without the question",
        f"{_RULES}, rule 5; _hint_faults in generation_checks.py",
    ),
    "answerable_without_question": Cause(
        "the wording of the options gives the answer, without the question",
        f"{_RULES}, rule 7; giveaway_faults in generation_checks.py",
    ),
    "right_for_the_wrong_reason": Cause(
        "a planted mistake still gives the right answer", f"{_RULES}, rule 7"
    ),
    "confusing_words": Cause(
        "two students, asked apart, found the wording unclear", f"{_RULES}, rule 2"
    ),
    "unfair_mark": Cause(
        "a right answer, sensibly rounded or typed, is marked wrong",
        "say how to round in the question, or _fair_tolerances in generate.py; in a problem "
        "written by hand, the step's own tolerance",
    ),
    "clue_in_hint": Cause(
        "the option that shares most words with the hint is right far more often than luck",
        f"{_RULES}, rule 5",
    ),
    "clue_in_options": Cause(
        "the longest option is right far more often than luck", f"{_RULES}, rule 7"
    ),
    "clue_in_question": Cause(
        "the option that shares most words with the question is right far more often than luck",
        f"{_RULES}, rule 7",
    ),
    "code_broke": Cause(
        "the code broke on what the AI wrote", "the place named in the fault", r"^the code broke"
    ),
    "refused": Cause(
        "the AI service refused to write it", "read the fault", r"^the AI service refused"
    ),
    "unsorted": Cause("no known cause", "add it to CAUSES in agent_report.py"),
}
# Verdicts on a step that are not a fault.
FINE = {"hint_worked", "hint_not_needed", "knew_it_anyway", "hint_guessed", "right_from_options"}
# Faults that only a choice step can have, so they can't say which kind of step is better.
_CHOICE_ONLY = {
    "few_options",
    "option_stands_out",
    "answerable_without_question",
    "hint_gives_away",
}
# The clues of agent_probes.clue_pickers, and the cause each one is.
_CLUES = {
    "shares most words with the hint": "clue_in_hint",
    "the longest option": "clue_in_options",
    "shares most words with the question": "clue_in_question",
}
_REVIEW = re.compile(r"^review, (\w+) ")
_STEP = re.compile(r"\bstep (\d+)", re.IGNORECASE)


class Build(BaseModel):
    """What happened to one idea: each try's faults, and the kinds of step it had."""

    lesson: str
    id: str
    title: str
    status: Literal["passed", "dropped", "cut off"]
    tries: list[list[str]] = []
    kinds: list[list[str]] = []  # per draft written, the kind of each step
    flips: list[str] = []  # where the reviewer changed its mind (agent_probes.flip_flops)
    source: str = ""
    cost: float = 0.0


class TypingRow(BaseModel):
    """A right answer the page did not take (agent_probes.Trouble), and whose it was."""

    problem: str
    step: int
    form: str
    result: str
    example: str
    versions: int
    of: int


class SubjectResult(BaseModel):
    """Everything the run did for one subject."""

    name: str
    title: str
    builds: list[Build] = []
    walks: list[Walk] = []
    typing: list[TypingRow] = []
    clues: dict[str, dict] = {}
    build_cost: float = 0.0
    walk_cost: float = 0.0
    stopped: str = ""  # why it ended early, if it did
    notes: list[str] = []


class Calibration(BaseModel):
    """One problem spoiled on purpose (or left sound), and whether the students saw it."""

    problem: str
    spoiled: str  # what was broken, or "nothing"
    looked_for: str
    found: bool | None  # None: the walk stopped early, so it tested nothing
    profile: str = ""
    said: list[str] = []
    evidence: list[str] = []  # what a sound problem was blamed for, to check by hand


class Results(BaseModel):
    """The whole run."""

    run: str
    asked_for: dict = {}  # the command's subjects, lessons and counts
    budget: float
    spent: float = 0.0
    cut_off: int = 0
    subjects: list[SubjectResult] = []
    calibration: list[Calibration] = []


class Finding(BaseModel):
    """One failure with its cause. `source` is who found it: an automatic check, code
    alone, or a student (by rule, from what it answered)."""

    subject: str
    problem: str
    title: str
    step: int | None
    cause: str
    source: Literal["check", "code", "student"]
    evidence: str


@dataclass(frozen=True)
class CauseRow:
    """One cause over the whole run."""

    cause: str
    problems: int
    steps: int
    by_subject: dict[str, int]
    pattern: bool  # seen often enough to act on
    example: str
    source: str


def cause_of(fault: str) -> str:
    """The cause of one fault of an automatic check, or "unsorted"."""
    review = _REVIEW.match(fault)
    if review:
        return f"review_{review.group(1)}"
    for name, cause in CAUSES.items():
        if cause.says and re.search(cause.says, fault):
            return name
    return "unsorted"


def _cause(name: str) -> Cause:
    """The cause's record; a rubric question added later still gets a plain one."""
    item = name.removeprefix("review_")
    question = {**RUBRIC, **PICTURE_RUBRIC}.get(item, "")
    return CAUSES.get(name) or Cause(f"reviewer: {item} {question}".strip(), "prompts.py")


def findings(results: Results) -> list[Finding]:
    """Every failure of the run, from the checks, the free code checks and the students."""
    found = []
    for subject in results.subjects:
        for build in subject.builds:
            for fault in dict.fromkeys(f for each in build.tries for f in each):
                named = _STEP.search(fault)
                found.append(
                    Finding(
                        subject=subject.name,
                        problem=build.id,
                        title=build.title,
                        step=int(named.group(1)) if named else None,
                        cause=cause_of(fault),
                        source="check",
                        evidence=fault,
                    )
                )
        for row in subject.typing:
            if row.result == "wrong" and row.versions >= VERSION_SHARE * row.of:
                found.append(
                    Finding(
                        subject=subject.name,
                        problem=row.problem,
                        title=row.problem,
                        step=row.step,
                        cause="unfair_mark",
                        source="code",
                        evidence=f"step {row.step}: the right answer to {row.form} "
                        f"({row.example}) is marked wrong in {row.versions} of {row.of} versions.",
                    )
                )
        for clue, score in subject.clues.items():
            for problem, step in score.get("at", []) if _more_than_luck(score) else []:
                found.append(
                    Finding(
                        subject=subject.name,
                        problem=problem,
                        title=problem,
                        step=step,
                        cause=_CLUES[clue],
                        source="code",
                        evidence=f"step {step}: picking {_clue(clue)} is right here.",
                    )
                )
        for walked in subject.walks:
            for step in walked.steps:
                for verdict in verdicts(step):
                    if verdict in FINE:
                        continue
                    found.append(
                        Finding(
                            subject=subject.name,
                            problem=walked.problem,
                            title=walked.title,
                            step=step.step,
                            cause=verdict,
                            source="student",
                            evidence=_evidence(step, verdict),
                        )
                    )
    return found


def _more_than_luck(score: dict) -> bool:
    """Whether a clue is right clearly more often than a blind pick (by two standard
    errors), over enough steps to say."""
    if score["steps"] < CLUE_STEPS:
        return False
    share, chance = score["right"] / score["steps"], score["chance"]
    return share > chance + 2 * (chance * (1 - chance) / score["steps"]) ** 0.5


def _evidence(step: StepWalk, verdict: str) -> str:
    """What was seen, in one or two sentences a person can check."""
    hint = f'The hint: "{_cut(step.hint, _HINT_SHOWN)}"'
    where = f"step {step.step} ({_cut(step.prompt, _PROMPT_SHOWN)})"
    shown = _text(step.second.given) if step.second else ""
    if verdict in ("unfair_or_wrong_key", "unclear"):
        gave = ", ".join(f"'{_text(t.given)}'" for t in step.careful)
        return f"{where}: careful students answered {gave}; the stored answer is '{step.stored}'."
    if verdict == "hint_no_help":
        then = "gave it again" if "planted" in step.kept else f"answered '{shown}'"
        said = f' The feedback: "{_cut(step.feedback, _HINT_SHOWN)}"' if step.feedback else ""
        return (
            f'{where}: a student who believed "{_cut(step.belief, _HINT_SHOWN)}" answered '
            f"'{_text(step.planted.given)}', read the hint, then {then}. {hint}{said}"
        )
    if verdict == "right_for_the_wrong_reason":
        return (
            f"{where}: believing \"{step.belief}\" still gives the right answer, '{step.stored}'."
        )
    if verdict == "stuck_typing":
        return f"{where}: typed {', '.join(filter(None, step.unreadable))}; none could be read."
    if verdict == "no_answer":
        said = "; ".join(f'"{c.words}" ({c.why})' for c in step.confusions)
        left = "left the answer empty, twice."
        if not step.blank:
            gave = ", ".join(f"'{_text(t.given)}'" for t in step.careful)
            left = (
                f"careful students answered {gave}; {step.empty} of {FRESH_TRIES} fresh ones {left}"
            )
        return f"{where}: {left}" + (f" Unclear to it: {said}" if said else "")
    if verdict == "confusing_words":
        said = "; ".join(f'"{c.words}" ({c.why})' for c in step.confusions)
        return f"{where}: {said}"
    picked = f"'{step.stored}' was picked {CLUE_TRIES} times out of {CLUE_TRIES}"
    why = f' It said: "{_cut(step.guess_reason, _HINT_SHOWN)}"' if step.guess_reason else ""
    if verdict == "hint_gives_away" and every_time(step.from_options):
        return (
            f"{where}: the hint's own words point at '{step.stored}'. An AI picked it from the "
            f"options alone, so it was not asked again with the hint. {hint}"
        )
    if verdict == "hint_gives_away":
        return (
            f"{where}: seeing the options and the hint, never the question, {picked}. {hint}{why}"
        )
    if every_time(step.from_wording):
        again = "It was picked every time again with the subject's words hidden."
        why = f' It said: "{_cut(step.wording_reason, _HINT_SHOWN)}"' if step.wording_reason else ""
    elif not all(step.from_wording):
        again = "With the subject's words hidden, it was missed."
    elif not can_hide(step.options):
        again = "The options have numbers or symbols, so the subject can't be hidden."
    else:
        again = "Hiding the subject's words was not tried to the end."
    return f"{where}: seeing only the options, never the question, {picked}. {again}{why}"


def cause_rows(found: Sequence[Finding]) -> list[CauseRow]:
    """The causes, the most worth fixing first: those seen often enough to be a
    pattern, then in the most subjects, then in the most problems."""
    grouped: dict[str, list[Finding]] = defaultdict(list)
    for finding in found:
        grouped[finding.cause].append(finding)
    rows = []
    for name, group in grouped.items():
        problems = {(f.subject, f.problem) for f in group}
        steps = {(f.subject, f.problem, f.step) for f in group}
        subjects = Counter(subject for subject, _ in sorted(problems))
        rows.append(
            CauseRow(
                cause=name,
                problems=len(problems),
                steps=len(steps),
                by_subject=dict(subjects),
                pattern=len(problems) >= PATTERN_PROBLEMS or len(subjects) >= PATTERN_SUBJECTS,
                example=f"{group[0].title}, {group[0].evidence}",
                source=group[0].source,
            )
        )
    return sorted(rows, key=lambda r: (-r.pattern, -len(r.by_subject), -r.problems, r.cause))


def everyone_wrong(walks: Sequence[Walk]) -> list[tuple[str, int]]:
    """(problem, step) for each step that every student got wrong, even after the hint.
    There is no such list of steps everyone got right: an AI student that is right shows
    nothing."""
    return [
        (walked.problem, step.step)
        for walked in walks
        for step in walked.steps
        if len(step.careful) > FRESH_TRIES
        and not any(t.correct for t in step.careful)
        and step.second is not None
        and not step.second.correct
    ]


# ---------- the report as text ----------


def markdown(results: Results) -> str:
    """The report to read: what it cost, what to fix next, then the detail."""
    found = findings(results)
    rows = cause_rows(found)
    walks = [walked for subject in results.subjects for walked in subject.walks]
    parts = [
        _money(results),
        _calibration(results.calibration),
        _cut_short(walks),
        _by_hand(found),
        _by_subject(results.subjects),
        _fix_next(rows, [s.name for s in results.subjects]),
        _passed_but_troubled(walks, found),
        _hints(results.subjects),
        _options_alone(results.subjects),
        _missing_abilities(results.subjects),
        _step_kinds(results.subjects, found),
        _free_checks(results.subjects),
        _changed_minds(results.subjects),
        _everyone(walks),
        _opinions(walks),
        _unsorted(found),
        _CANT_TELL,
    ]
    return "\n\n".join(part for part in parts if part) + "\n"


def _money(results: Results) -> str:
    lines = [
        f"# Agent test run: {results.run}",
        "",
        f"Spent ${results.spent:.2f} of the ${results.budget:.2f} budget, counting every "
        "earlier try of this run.",
    ]
    elsewhere = results.spent - sum(s.build_cost + s.walk_cost for s in results.subjects)
    if elsewhere > 0.005:
        lines.append(f"${elsewhere:.2f} of it went to subjects that are not in this report.")
    if results.cut_off:
        calls = f"{results.cut_off} call{'' if results.cut_off == 1 else 's'}"
        lines.append(
            f"{calls} stopped in the middle, so nobody knows what it cost; a guess on the "
            "high side is counted."
        )
    for subject in results.subjects:
        if subject.stopped:
            lines.append(f"- {subject.name} stopped early: {subject.stopped}")
        lines += [f"- {subject.name}: {note}" for note in subject.notes]
    return "\n".join(lines)


def _calibration(rows: Sequence[Calibration]) -> str:
    if not rows:
        return ""
    sound = [row for row in rows if row.spoiled == "nothing"]
    broken = [row for row in rows if row.spoiled != "nothing"]
    lines = [
        "## Can the test itself be trusted?",
        "",
        "Hand-written problems were given to the students as they are, then spoiled on "
        f"purpose. The students noticed {_share(broken)} of the ways they were spoiled, and "
        f"left {_share(sound)} of the sound ones alone. That is one problem for each way, so "
        "it is a first look and not a rate. Fix whatever says NO before believing the rest "
        "(or, for a sound problem, see whether the fault is real).",
        "",
        "| Problem | Student | Spoiled | Looked for | As it should | What came out |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            _row(
                row.problem,
                row.profile,
                row.spoiled,
                row.looked_for,
                {True: "yes", False: "NO", None: "could not be tested"}[row.found],
                "; ".join(row.said) or "nothing",
            )
        )
    blamed = [f"- {row.problem}, {_line(each)}" for row in sound for each in row.evidence]
    if blamed:
        lines += [
            "",
            "What the sound problems were blamed for. Read each one: either the problem has "
            "that fault after all, or the test is too strict.",
            "",
            *blamed,
        ]
    return "\n".join(lines)


def _share(rows: Sequence[Calibration]) -> str:
    return f"{sum(row.found is True for row in rows)} of {len(rows)}"


def _cut_short(walks: Sequence[Walk]) -> str:
    """The walks that did not reach the end, which say little or nothing."""
    lines = [
        f"- {walked.title} ({walked.subject}): {_cut(walked.stopped or 'stopped early')}"
        for walked in walks
        if not walked.complete
    ]
    if not lines:
        return ""
    head = "Finding nothing wrong in one of these means nothing. They are not counted as walked."
    return "\n".join(["## Walks that stopped early", "", head, "", *lines])


def _by_hand(found: Sequence[Finding]) -> str:
    """The failures where a student may be told a right answer is wrong, one by one."""
    serious = [f for f in found if f.cause in _SERIOUS]
    if not serious:
        return ""
    lines = [f"- {f.title} ({f.subject}), {_line(f.evidence)}" for f in serious]
    head = (
        "Here a student may be told that a right answer is wrong, or can't answer at all, so "
        "each one counts."
    )
    return "\n".join(["## Check these by hand first", "", head, "", *lines])


def _by_subject(subjects: Sequence[SubjectResult]) -> str:
    if not subjects:
        return ""
    lines = [
        "## By subject",
        "",
        "| Subject | Tried | Passed first try | Passed | Writing cost | Cost per passed "
        "problem | Problems walked | Walking cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for subject in subjects:
        tried = [b for b in subject.builds if b.status != "cut off"]
        passed = [b for b in tried if b.status == "passed"]
        each = f"${subject.build_cost / len(passed):.2f}" if passed else "-"
        lines.append(
            _row(
                subject.name,
                len(tried),
                sum(len(b.tries) == 1 for b in passed),
                len(passed),
                f"${subject.build_cost:.2f}",
                each,
                sum(walked.complete for walked in subject.walks),
                f"${subject.walk_cost:.2f}",
            )
        )
    return "\n".join(lines)


def _fix_next(rows: Sequence[CauseRow], names: Sequence[str]) -> str:
    lines = ["## Fix next", ""]
    patterns = [row for row in rows if row.pattern and row.cause != "unsorted"]
    if not patterns:
        lines.append("No cause showed often enough to act on.")
    for number, row in enumerate(patterns[:FIX_NEXT], start=1):
        cause = _cause(row.cause)
        counts = ", ".join(f"{name} {row.by_subject.get(name, 0)}" for name in names)
        lines += [
            f"{number}. **{cause.label}**: {_count(row.problems, 'problem')}, "
            f"{_count(row.steps, 'step')} ({counts}).",
            f"   - Where: {cause.fix}.",
            f"   - Example: {_cut(row.example)}",
        ]
    rest = [row for row in rows if row.cause != "unsorted" and row not in patterns[:FIX_NEXT]]
    if rest:
        lines += ["", "Also seen:", "", "| Cause | Problems | Steps | Enough to act on |"]
        lines.append("|---|---|---|---|")
        for row in rest:
            enough = "yes" if row.pattern else "not yet"
            lines.append(_row(_cause(row.cause).label, row.problems, row.steps, enough))
    return "\n".join(lines)


def _passed_but_troubled(walks: Sequence[Walk], found: Sequence[Finding]) -> str:
    written = {(w.subject, w.problem) for w in walks if w.generated}
    troubled = [f for f in found if f.source == "student" and (f.subject, f.problem) in written]
    walked = {(w.subject, w.problem) for w in walks if w.generated and w.complete}
    if not walked and not troubled:
        return ""
    lines = ["## Passed every check, but a student found trouble", ""]
    if not troubled:
        return "\n".join([*lines, f"None, over {_count(len(walked), 'problem')}."])
    lines += ["The most useful list: this is what the four checks miss.", ""]
    for finding in troubled:
        lines.append(
            f"- {finding.title} ({finding.subject}): {_cause(finding.cause).label}. "
            f"{_cut(finding.evidence)}"
        )
    return "\n".join(lines)


def _hints(subjects: Sequence[SubjectResult]) -> str:
    if not any(subject.walks for subject in subjects):
        return ""
    lines = [
        "## Did the hints help?",
        "",
        "Each planted mistake was followed by the page's feedback and hint. It counts as "
        "help only when the student quoted the words that changed the answer, and the same "
        "student without the hint stayed wrong.",
        "",
        "| Subject | Hint helped | Right without the hint too | No help | Can't tell | "
        "No mistake to try it on |",
        "|---|---|---|---|---|---|",
    ]
    names = ("hint_worked", "hint_not_needed", "hint_no_help", "knew_it_anyway")
    guessed = Counter()
    for subject in subjects:
        steps = [step for walked in subject.walks for step in walked.steps]
        counts = Counter(verdict for step in steps for verdict in verdicts(step))
        guessed.update(counts)
        untried = sum(step.second is None for step in steps)
        lines.append(_row(subject.name, *(counts[name] for name in names), untried))
    if guessed["hint_guessed"]:
        lines += [
            "",
            f"At {_count(guessed['hint_guessed'], 'choice step')} the AI also picked the right "
            "option every time from the hint and the options, without the question. The hint's "
            "words don't point at it, so the AI may just know the subject: not counted as a "
            "fault.",
        ]
    return "\n".join(lines)


def _options_alone(subjects: Sequence[SubjectResult]) -> str:
    """How often the guesser was right without the question, and how much of that was the
    wording: the same steps again with the subject's words hidden, beside plain luck. Each
    step where it was not shown to be the wording is written out, to be read by hand."""
    lines, by_hand = [], []
    for subject in subjects:
        steps = [s for walked in subject.walks for s in walked.steps if s.from_options]
        right = [s for s in steps if every_time(s.from_options)]
        tried = [s for s in right if every_time(s.from_wording) or not all(s.from_wording)]
        still = sum(every_time(s.from_wording) for s in tried)
        luck = sum(1 / len(s.options) for s in tried if s.options)
        if right:
            counts = (len(steps), len(right), len(tried), still, f"{luck:.1f}")
            lines.append(_row(subject.name, *counts))
        for walked in subject.walks:
            by_hand += [
                f"- {walked.title} ({subject.name}), "
                f"{_line(_evidence(step, 'right_from_options'))} {_shown_options(step)}"
                for step in walked.steps
                if "right_from_options" in verdicts(step)
            ]
    if not lines:
        return ""
    head = [
        "## Do the options give the answer away?",
        "",
        "An AI picked an option without seeing the question. Where it was right every time, "
        "it tried again with the words about the subject hidden, so only the way the options "
        "are put was left. Still right every time counts as a fault of the wording. The last "
        "column is how many a guesser with one fixed habit would get by luck: near that "
        "number, the wording gives nothing away as a rule. Options with numbers or symbols "
        "are not tried again, since hiding the words does not hide the subject there.",
        "",
        "| Subject | Choice steps tried | Right without the question | Tried again with the "
        "subject hidden | Still right | By luck |",
        "|---|---|---|---|---|---|",
    ]
    if by_hand:
        by_hand = [
            "",
            "Read the options of these steps by hand. Either the AI knows the subject, or "
            "common sense is enough to rule the wrong options out, which breaks house rule 7. "
            "This test can't tell which, so there may be real faults here that are not counted "
            "above.",
            "",
            *by_hand,
        ]
    return "\n".join(head + lines + by_hand)


def _shown_options(step: StepWalk) -> str:
    """A choice step's options, the right one first."""
    wrong = ", ".join(f"'{option}'" for option in step.options if option != step.stored)
    return _line(f"Options: right: '{step.stored}'; wrong: {wrong}.")


def _missing_abilities(subjects: Sequence[SubjectResult]) -> str:
    """The reviewer's notes that no ability on the list fits a step. Such a step is still
    sent back, but the gap may be in the list and not in the step."""
    lines = [
        f"- {build.title} ({subject.name}): {_line(fault.split('): ', 1)[-1])}"
        for subject in subjects
        for build in subject.builds
        for fault in dict.fromkeys(f for each in build.tries for f in each)
        if NO_ABILITY.casefold() in fault.casefold()
    ]
    if not lines:
        return ""
    head = (
        "The reviewer found no ability for these steps. They were sent back like any other "
        "fault, but a sound step here is a question about the list (data/abilities.json): "
        "should it have an ability for this?"
    )
    return "\n".join(["## Is an ability missing from the list?", "", head, "", *lines])


def _step_kinds(subjects: Sequence[SubjectResult], found: Sequence[Finding]) -> str:
    """Where the faults were, by kind of step. Only faults every kind can have are
    compared; those only a choice step can have get a column of their own."""
    lines = []
    for subject in subjects:
        written, faulted = Counter(), Counter()
        for build in subject.builds:
            for kinds, faults in zip(build.kinds, build.tries, strict=False):
                written.update(kinds)
                shared = [fault for fault in faults if cause_of(fault) not in _CHOICE_ONLY]
                hit = {int(n) for fault in shared for n in _STEP.findall(fault)}
                faulted.update(kinds[n - 1] for n in hit if 1 <= n <= len(kinds))
        walked, troubled, clues = Counter(), Counter(), Counter()
        mine = [f for f in found if f.source == "student" and f.subject == subject.name]
        bad = {(f.problem, f.step) for f in mine if f.cause not in _CHOICE_ONLY}
        clued = {(f.problem, f.step) for f in mine if f.cause in _CHOICE_ONLY}
        for each in subject.walks:
            for step in each.steps:
                walked[step.kind] += bool(step.careful)
                troubled[step.kind] += (each.problem, step.step) in bad
                clues[step.kind] += (each.problem, step.step) in clued
        for kind in sorted(set(written) | set(walked)):
            lines.append(
                _row(
                    subject.name,
                    kind,
                    _of(faulted[kind], written[kind]),
                    _of(troubled[kind], walked[kind]),
                    _of(clues[kind], walked[kind]) if kind == "choice" else "-",
                )
            )
    if not lines:
        return ""
    head = [
        "## Where the faults were, by kind of step",
        "",
        "This shows where faults were found, not which kind of step teaches better. The last "
        "column is a fault only a choice step can have, so it is kept out of the comparison.",
        "",
        "| Subject | Kind of step | Faulted by a check (every draft) | Trouble for a student | "
        "Options or hint gave it away |",
        "|---|---|---|---|---|",
    ]
    return "\n".join(head + lines)


def _of(some: int, tried: int) -> str:
    """Like "3 of 12", with a warning when it is too few to compare."""
    if not tried:
        return "-"
    return f"{some} of {tried}" + (" (too few to compare)" if tried < KIND_STEPS else "")


def _free_checks(subjects: Sequence[SubjectResult]) -> str:
    lines = []
    for subject in subjects:
        forms: dict[tuple[str, str], list[TypingRow]] = defaultdict(list)
        for row in subject.typing:
            forms[row.form, row.result].append(row)
        for (form, result), rows in sorted(forms.items(), key=lambda item: item[0][::-1]):
            what = "marked WRONG" if result == "wrong" else "asked again"
            lines.append(
                f"- {subject.name}: a right answer typed {_typed(form)} is {what} at "
                f"{_count(len(rows), 'step')}, such as {rows[0].example} in "
                f"{rows[0].problem}, step {rows[0].step}."
            )
        for clue, score in subject.clues.items():
            if score["steps"] < CLUE_STEPS:
                continue
            share, chance = score["right"] / score["steps"], score["chance"]
            note = " More than luck." if _more_than_luck(score) else ""
            lines.append(
                f"- {subject.name}: picking {_clue(clue)} is right "
                f"{share:.0%} of the time over {_count(score['steps'], 'step')}, against "
                f"{chance:.0%} by chance.{note}"
            )
    if not lines:
        return ""
    return "\n".join(["## Free checks by code", "", *lines])


def _typed(form: str) -> str:
    return f"to {form}" if form.endswith("figures") else form


def _clue(clue: str) -> str:
    return clue if clue.startswith("the ") else f"the option that {clue}"


def _changed_minds(subjects: Sequence[SubjectResult]) -> str:
    flips = [f"- {b.title}, {_cut(f)}" for s in subjects for b in s.builds for f in b.flips]
    if not flips:
        return ""
    head = "The reviewer faulted words it had let pass. Then the check may be what is unsteady."
    return "\n".join(["## Checks that may be wrong", "", head, "", *flips])


def _everyone(walks: Sequence[Walk]) -> str:
    steps = everyone_wrong(walks)
    if not steps:
        return ""
    named = ", ".join(f"{problem} step {step}" for problem, step in steps)
    return f"## Steps everyone got wrong, even after the hint\n\nRead these first: {named}."


def _opinions(walks: Sequence[Walk]) -> str:
    """What one AI student said, with nothing to back it up."""
    lines = []
    for walked in walks:
        for step in walked.steps:
            where = f"- {walked.title}, step {step.step}"
            lines += [f"{where}, would stop here. {_cut(stop)}" for stop in step.stops]
            if "confusing_words" not in verdicts(step):
                lines += [f'{where}, unclear to one: "{c.words}". {c.why}' for c in step.confusions]
    words = [walked.words_first for walked in walks if walked.words_first]
    if words:
        middle = sorted(words)[len(words) // 2]
        lines.append(
            f"- Counted, not an opinion: a student reads {middle} words before the first "
            f"answer in the middle problem, and {max(words)} in the longest."
        )
    if not lines:
        return ""
    head = "One AI student each, so not a count of how often it happens."
    return "\n".join(["## AI opinion: confusing words and stopping", "", head, "", *lines])


def _unsorted(found: Sequence[Finding]) -> str:
    whole = [f"- {f.title} ({f.subject}): {_line(f.evidence)}" for f in found]
    whole = [line for line, f in zip(whole, found, strict=True) if f.cause == "unsorted"]
    if not whole:
        return ""
    return "\n".join(["## Faults with no known cause", "", *whole])


_CANT_TELL = """\
## What this can't tell

The students here know the subject, get no worse with a hard page, and never get tired or
bored. So nothing above shows how hard a problem is, how many students would miss a step,
when one would give up, or whether anyone would learn from it. A step an AI student gets
right is no evidence of anything; only what goes wrong counts. Whether students learn can
only come from real students (step T8).

The careful student is the same AI model as the solver that already passed these problems.
What one of them can't see, the other can't either, so finding no wrong answer here is weak
proof that the answers are right. It also never pressed "Show hint" before answering, read
a graph as points in words, typed formulas as plain text instead of in the math box, and
did not see the lesson notes or the card that says why a problem was picked.

This run checks first that problems are correct and fair. Which one should come first,
that or learning, is an open question for my mentor, so this is a suggestion, not a
decision."""


def _count(number: int, word: str) -> str:
    return f"{number} {word}{'' if number == 1 else 's'}"


def _text(given: str | list[str]) -> str:
    return " → ".join(given) if isinstance(given, list) else given


def _line(text: object) -> str:
    """Any text on one line."""
    return " ".join(str(text).split())


def _cut(text: str, most: int = _QUOTED) -> str:
    text = _line(text)
    return text if len(text) <= most else text[:most].rstrip() + "..."


def _row(*cells: object) -> str:
    """One line of a table; a "|" inside a cell must not start a new one."""
    return "| " + " | ".join(_line(cell).replace("|", "\\|") for cell in cells) + " |"


def save_report(results: Results, folder: Path, name: str = "report") -> None:
    """Write report.md and report.json (or `name`.md and so on), each whole under
    another name first, so a stop never leaves half a report."""
    found = findings(results)
    data = {
        "results": results.model_dump(mode="json"),
        "causes": [
            vars(row) | {"label": _cause(row.cause).label, "fix": _cause(row.cause).fix}
            for row in cause_rows(found)
        ],
        "findings": [finding.model_dump(mode="json") for finding in found],
    }
    folder.mkdir(parents=True, exist_ok=True)
    texts = {
        f"{name}.md": markdown(results),
        f"{name}.json": json.dumps(data, ensure_ascii=False, indent=1) + "\n",
    }
    for file, text in texts.items():
        temporary = folder / f"{file}.tmp"
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(folder / file)
