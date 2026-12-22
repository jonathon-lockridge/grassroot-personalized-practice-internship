"""A fair test of one change to the engine, before students see it (step T13).

    python -m practice_engine.simulate --ideas easy_wins_first --students 200 --seeds 1 7 11

The same simulated students practice twice, with an idea (engine_ideas.py) off and then
on: the usual two kinds and every kind from step T10. Then a rule fixed in advance says
KEEP or DROP. Several ideas are each tried alone against "off"; with --together they are
all turned on at once.

The same students: each student has the same hidden numbers both times (the ones the T10
report gives them) and, as far as possible, the same luck: the 5th answer on a skill uses
the same random number in both runs, whatever was practiced in between (see _PairedDraws
in simulate.py). So a difference comes from the idea much more than from chance. Because
of this the "off" numbers are close to, but not the same as, the T10 report's.

What is compared, for each student, on minus off:

- Finished: did they ever truly know every skill at once?
- Steps to finish. A student who never finishes, or quits, counts as the most steps
  allowed, so every student has a number and an idea cannot look faster by losing the
  slow ones.
- Known @100, @200, @300: average true knowledge after that many steps. Every student
  has all three, so both runs always average the same students: one who finishes early
  keeps practicing (and forgetting) until step 300, and one who quits counts with what
  they knew when they quit, since they practice no more.
- Quit: did they quit for good? Only impatient students can.
- Over-practice: the share of steps, before finishing, on a skill already known. It is
  shown but never decides: spending fewer steps on known skills only matters if students
  then learn more or finish sooner, and the other measures show that.

Each average difference has a 95% interval: the range the true average is likely in,
given how much the students differ (average plus or minus 1.96 standard errors of the
paired differences).

The rule. KEEP only if all of these hold, over the students of every seed together:

1. Helps: for the idea's own kind of student (OWN_KIND), on the BKT-like or the
   learning-curve model, at least one main measure is better with its whole interval on
   the better side of zero.
2. Does not trade one harm for another: no main measure of its own kind, on either
   model, is worse with its whole interval past the tolerance.
3. Costs the realistic students nothing: for the usual learning-curve students, the
   interval of every main measure stays on the right side of the tolerance. The average
   alone is not enough: an interval too wide to rule out a real cost fails.
4. No run broke one of the engine's own promises (simulate.py, RuleBreak).

With fewer than MIN_JUDGED students of a kind there is no verdict at all.

Part 3 needs the narrowest intervals, so USUAL_FACTOR times as many usual learning-curve
students are run as of every other kind. An idea that gives everyone different problems
moves each student a lot by luck alone, even when it moves the average not at all: with
600 of them the interval for finishing was about 2.7 in 100 on each side, wider than the
tolerance, so no such idea could ever have passed.

A caution: part 1 looks at up to 12 numbers (6 measures on 2 models) and needs only one,
so an idea that changes a lot but helps nobody can pass by luck, well over 1 time in 40.
That is why a KEEP on the seeds used for building an idea is only a candidate. It counts
once the same command also says KEEP on seeds nobody has looked at (HELD_OUT_SEEDS).

This file knows the kinds of student; the engine never does.
"""

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from functools import partial
from typing import NamedTuple

import numpy as np

from practice_engine.engine_ideas import EngineIdeas
from practice_engine.models import Course
from practice_engine.simulate import (
    ALL_STUDENT_TYPES,
    CHECKPOINTS,
    DEFAULT_START,
    MAX_STUDENTS,
    STUDENT_TYPES,
    RunResult,
    _median_steps,
    _seeds,
    engine_policy,
    run_student,
)

# The rule's numbers. Set on 2026-12-22, before any idea was written or tried.

# The kind of student (a name in simulate.PROFILES) each idea is meant to help.
OWN_KIND = {
    "notice_fast_learner": "fast-learning",
    "extra_check_when_guessable": "guessing",
    "shorter_reviews_when_forgetful": "quick-forgetting",
    "easy_wins_first": "impatient",
}
IDEAS = tuple(idea.name for idea in fields(EngineIdeas))
# The usual realistic students, who must not pay for an idea.
USUAL_REALISTIC = "Learning-curve"

# The measures that decide, each with the largest loss that still counts as nothing.
KNOWN = tuple(f"known_{steps}" for steps in CHECKPOINTS)
TOLERANCES = {
    # 2 students in 100. T10's 50-student reports could not show a smaller change than 1
    # student, which is this much.
    "finished": 0.02,
    # 5 steps: about one problem, out of the 80 or so a student does before finishing.
    "steps": 5.0,
    # 0.01 of knowledge: the smallest change the reports print, and already a tie in the
    # head start test (simulate.TRANSFER_TIE).
    **{name: 0.01 for name in KNOWN},
    # The same as for finishing.
    "quit": 0.02,
}
MAIN_MEASURES = tuple(TOLERANCES)
# For these, a lower number is better.
LOWER_IS_BETTER = {"steps", "quit", "over"}
# No verdict with fewer students of a kind than this: even when none of 200 students
# changed, up to about 1.5 in 100 students like them still could (the "rule of three", 3
# divided by 200), which is just inside the tolerance of 2 in 100.
MIN_JUDGED = 200
# How many usual learning-curve students to run for each student of another kind. Set
# after trying a stand-in "idea" that only shuffles the first problems (the tolerances
# above were already fixed and did not move), and before any real idea.
USUAL_FACTOR = 4
# How many standard errors on each side make a 95% interval.
INTERVAL_WIDTH = 1.96
# Seeds nobody may look at while building an idea. Only the final check runs them.
HELD_OUT_SEEDS = range(101, 107)
# Processes at once if the command does not say.
PROCESSES = 3

# The arm with no idea on, the engine as it was before T13. It does not follow
# LIVE_IDEAS, so an idea can still be tried again after it was kept.
OFF = "off"


@dataclass(frozen=True)
class Outcome:
    """What one student's run comes down to, for comparing it with their other run."""

    finished: float  # 1 if they ever knew every skill at once, else 0
    steps: float  # steps to finish; the most steps allowed if they never did
    known: dict[int, float]  # steps -> average true knowledge then
    over: float  # the share of steps, before finishing, on a skill already known
    quit: float  # 1 if they quit for good, else 0
    rule_breaks: int
    changed: bool  # True if the problems were not exactly those of the "off" run

    def value(self, measure: str) -> float:
        """The number for a measure name, such as "steps" or "known_100"."""
        if measure in KNOWN:
            return self.known[CHECKPOINTS[KNOWN.index(measure)]]
        return getattr(self, measure)


# One student's outcome in every arm: arm name ("off", then each idea) -> outcome.
Pairing = dict[str, Outcome]


def held_out(seeds: Iterable[int]) -> list[int]:
    """The seeds among these that are kept for the final check."""
    return [seed for seed in seeds if seed in HELD_OUT_SEEDS]


def arms_for(ideas: Sequence[str], together: bool = False) -> dict[str, EngineIdeas]:
    """The runs each student does: "off", then each idea alone, or all of them at once."""
    arms = {OFF: EngineIdeas()}
    if together:
        arms[" + ".join(ideas)] = EngineIdeas(**{idea: True for idea in ideas})
    else:
        arms.update({idea: EngineIdeas(**{idea: True}) for idea in ideas})
    return arms


# Running the students.


def _outcome(run: RunResult, max_steps: int, changed: bool) -> Outcome:
    """The numbers a trial compares, from one run."""
    done = run.steps_to_all_known
    # A run that broke a rule stopped early; it keeps what the student knew then. The
    # same goes for a checkpoint past `max_steps`, in a short run.
    known = {
        steps: run.knowledge_at_checkpoint.get(steps, run.knowledge_at_end) for steps in CHECKPOINTS
    }
    return Outcome(
        finished=float(done is not None),
        # The last problem may end a few steps past the limit; count those as the limit.
        steps=float(max_steps if done is None else min(done, max_steps)),
        known=known,
        over=run.over_practice / run.counted_steps if run.counted_steps else 0.0,
        quit=float(run.quit_at_step is not None),
        rule_breaks=len(run.rule_breaks),
        changed=changed,
    )


def _run_one(
    course: Course, arms: Mapping[str, EngineIdeas], max_steps: int, who: tuple[int, int, int]
) -> Pairing:
    """One student in every arm. `who` is (seed, the kind's number, the student's number)."""
    seed, kind_number, number = who
    make_student = list(ALL_STUDENT_TYPES.values())[kind_number]
    student_seed, _ = _seeds(seed, kind_number, number)
    pairing: Pairing = {}
    batches_off: list[list[str]] | None = None
    for arm, ideas in arms.items():
        student = make_student(course, np.random.default_rng(student_seed))
        student.pair_draws(student_seed)
        policy = partial(engine_policy, ideas=ideas)
        run = run_student(
            course, student, policy, max_steps, DEFAULT_START, ideas=ideas, stop_when_done=True
        )
        if batches_off is None:  # the first arm is "off"
            batches_off = run.batches
        pairing[arm] = _outcome(run, max_steps, run.batches != batches_off)
    return pairing


# In a separate process: what _run_one needs, set once by _start_worker, so the course is
# not sent along with every student.
_worker_job: Callable[[tuple[int, int, int]], Pairing] | None = None


def _start_worker(course: Course, arms: dict[str, EngineIdeas], max_steps: int) -> None:
    global _worker_job
    _worker_job = partial(_run_one, course, arms, max_steps)


def _work(who: tuple[int, int, int]) -> Pairing:
    return _worker_job(who)


def how_many(kind: str, students: int) -> int:
    """How many students of a kind to run for each seed when `students` are asked for."""
    return min(MAX_STUDENTS, students * USUAL_FACTOR) if kind == USUAL_REALISTIC else students


def run_trials(
    course: Course,
    arms: dict[str, EngineIdeas],
    students: int,
    seeds: Sequence[int],
    max_steps: int,
    processes: int = PROCESSES,
) -> dict[str, list[Pairing]]:
    """Kind of student -> one Pairing per student, seed after seed; `students` for each
    seed, and more of the usual learning-curve kind (see how_many). The number of
    processes changes only how long it takes, never the results."""
    everyone = [
        (seed, kind_number, number)
        for kind_number, kind in enumerate(ALL_STUDENT_TYPES)
        for seed in seeds
        for number in range(how_many(kind, students))
    ]
    if processes == 1:
        pairings = [_run_one(course, arms, max_steps, who) for who in everyone]
    else:
        with ProcessPoolExecutor(
            processes, initializer=_start_worker, initargs=(course, arms, max_steps)
        ) as pool:
            # map() gives the results in the order of `everyone`, whoever finishes first.
            pairings = list(pool.map(_work, everyone, chunksize=10))
    kinds = list(ALL_STUDENT_TYPES)
    trials: dict[str, list[Pairing]] = {kind: [] for kind in kinds}
    for (_, kind_number, _), pairing in zip(everyone, pairings, strict=True):
        trials[kinds[kind_number]].append(pairing)
    return trials


# Comparing off with on.


class Difference(NamedTuple):
    """The average of on minus off over the same students, with its 95% interval."""

    mean: float
    low: float
    high: float


def difference(off: Sequence[float], on: Sequence[float]) -> Difference:
    """On minus off, student by student. One student alone says nothing about others,
    so their interval has no ends."""
    gaps = np.asarray(on, dtype=float) - np.asarray(off, dtype=float)
    mean = float(gaps.mean())
    if len(gaps) < 2:
        return Difference(mean, -math.inf, math.inf)
    half = INTERVAL_WIDTH * float(gaps.std(ddof=1)) / math.sqrt(len(gaps))
    return Difference(mean, mean - half, mean + half)


def _raw(pairings: list[Pairing], arm: str, measure: str) -> Difference:
    """On minus off for one measure, as the report prints it."""
    return difference(
        [pairing[OFF].value(measure) for pairing in pairings],
        [pairing[arm].value(measure) for pairing in pairings],
    )


def _gain(pairings: list[Pairing], arm: str, measure: str) -> Difference:
    """The same, turned round where lower is better, so above zero always means better."""
    raw = _raw(pairings, arm, measure)
    if measure in LOWER_IS_BETTER:
        return Difference(-raw.mean, -raw.high, -raw.low)
    return raw


def _models_of(idea: str) -> list[str]:
    """The idea's own kind of student on both models, by the names in ALL_STUDENT_TYPES."""
    return [f"{model}, {OWN_KIND[idea]}" for model in STUDENT_TYPES]


@dataclass(frozen=True)
class Verdict:
    """What the rule says about one arm, and why."""

    keep: bool
    lines: list[str]


def judge(trials: Mapping[str, list[Pairing]], arm: str, ideas: Sequence[str]) -> Verdict:
    """The rule at the top of this file, for the arm where `ideas` are on. Ideas tried
    together must each help their own kind."""
    smallest = min(len(pairings) for pairings in trials.values())
    if smallest < MIN_JUDGED:
        return Verdict(
            False,
            [
                f"Verdict for {arm}: none. Too few students: {smallest} of each kind, and "
                f"the rule needs at least {MIN_JUDGED}."
            ],
        )
    keep = True
    lines = []
    for idea in ideas:
        better, worse = [], []
        for kind in _models_of(idea):
            for measure in MAIN_MEASURES:
                gain = _gain(trials[kind], arm, measure)
                if gain.low > 0:
                    better.append(f"{_name(measure)} ({kind})")
                if gain.high < -TOLERANCES[measure]:
                    worse.append(f"{_name(measure)} ({kind})")
        keep = keep and bool(better) and not worse
        own = OWN_KIND[idea]
        lines.append(f"  1. Helps {own} students: {_listed(better, 'no')}")
        lines.append(f"  2. Hurts {own} students: {_listed(worse, 'no')}")
    costs = []
    for measure in MAIN_MEASURES:
        gain = _gain(trials[USUAL_REALISTIC], arm, measure)
        if gain.low < -TOLERANCES[measure]:
            costs.append(f"{_name(measure)} ({'worse' if gain.high < 0 else 'could be chance'})")
    ruled_out = "ruled out" if not costs else f"NOT ruled out for {', '.join(costs)}"
    lines.append(f"  3. A real cost to the usual learning-curve students: {ruled_out}")
    breaks = sum(pairing[arm].rule_breaks for pairings in trials.values() for pairing in pairings)
    lines.append(f"  4. Engine rule breaks: {breaks}")
    keep = keep and not costs and breaks == 0
    # Not part of the rule, but nobody should have to find it in the tables.
    judged = {USUAL_REALISTIC, *(kind for idea in ideas for kind in _models_of(idea))}
    others = [
        f"{_name(measure)} ({kind})"
        for kind in trials
        if kind not in judged
        for measure in MAIN_MEASURES
        if _gain(trials[kind], arm, measure).high < -TOLERANCES[measure]
    ]
    lines.append(f"  Not in the rule, worse for other kinds: {_listed(others, 'none')}")
    return Verdict(keep, [f"Verdict for {arm}: {'KEEP' if keep else 'DROP'}", *lines])


def _listed(found: list[str], none: str) -> str:
    return "; ".join(found) if found else none


# The report.


def _name(measure: str) -> str:
    """A measure as the report prints it."""
    if measure in KNOWN:
        return f"Known @{CHECKPOINTS[KNOWN.index(measure)]}"
    names = {"finished": "Finished", "steps": "Steps to finish", "quit": "Quit"}
    return names.get(measure, "Over-practice")


def _shown(measure: str, value: float, sign: str = "") -> str:
    """One number in the form that suits its measure. `sign` is "+" to show a plus."""
    if measure == "steps":
        return f"{value:{sign}.1f}"
    if measure in KNOWN:
        return f"{value:{sign}.3f}"
    return f"{value:{sign}.1%}"


def _format_kind(kind: str, pairings: list[Pairing], arm: str) -> list[str]:
    """One kind's table: every measure off and on, and the difference."""
    changed = sum(pairing[arm].changed for pairing in pairings) / len(pairings)
    lines = [
        f"{kind} students ({len(pairings)} of them), {changed:.0%} got different problems",
        f"  {'Measure':<17}{'Off':>9}{'On':>9}{'On - off':>10}   {'95% interval':<22}",
    ]
    for measure in ("finished", "steps", *KNOWN, "quit", "over"):
        off = float(np.mean([pairing[OFF].value(measure) for pairing in pairings]))
        on = float(np.mean([pairing[arm].value(measure) for pairing in pairings]))
        raw, gain = _raw(pairings, arm, measure), _gain(pairings, arm, measure)
        word = "better" if gain.low > 0 else "worse" if gain.high < 0 else ""
        interval = f"{_shown(measure, raw.low, '+')} to {_shown(measure, raw.high, '+')}"
        lines.append(
            f"  {_name(measure):<17}{_shown(measure, off):>9}{_shown(measure, on):>9}"
            f"{_shown(measure, raw.mean, '+'):>10}   {interval:<22}{word}".rstrip()
        )
    middle = [
        _median_steps([p[a].steps if p[a].finished else None for p in pairings]) for a in (OFF, arm)
    ]
    lines.append(f"  Median steps to finish: off {_whole(middle[0])}, on {_whole(middle[1])}")
    return lines


def _whole(steps: str) -> str:
    """A median without the ".0" (the text "not reached" stays as it is)."""
    return steps.removesuffix(".0")


def format_trial(trials: Mapping[str, list[Pairing]], arm: str) -> str:
    """Every kind's table for one arm, as plain text."""
    lines = [f"Idea: {arm}", ""]
    for kind, pairings in trials.items():
        lines.extend([*_format_kind(kind, pairings, arm), ""])
    return "\n".join(lines)


def run_command(
    course: Course,
    ideas: Sequence[str],
    together: bool,
    students: int,
    seeds: Sequence[int],
    max_steps: int,
    processes: int,
) -> None:
    """Run and print the trial of each idea, then every verdict."""
    ideas = list(dict.fromkeys(ideas))  # each idea once
    arms = arms_for(ideas, together)
    print(f"Course {course.id}: {len(course.skills)} skills, {len(course.problems)} problems.")
    print("Trial of engine ideas (T13): the same students with the idea off and on.")
    usual = how_many(USUAL_REALISTIC, students)
    print(f"For each of the seeds {', '.join(map(str, seeds))}: {students} students of each kind,")
    print(f"and {usual} usual learning-curve students, whose intervals must be the narrowest.")
    print(f"Up to {max_steps} steps per student.")
    print("Steps to finish: a student who never finishes or quits counts as the most steps.")
    print("Known @N: a student who quit counts with what they knew when they quit.")
    print("Better, worse: the whole 95% interval is on that side of zero.")
    allowed = ", ".join(f"{_name(m)} {_shown(m, TOLERANCES[m])}" for m in MAIN_MEASURES)
    print(f"Largest loss that counts as nothing: {allowed}.")
    print()
    trials = run_trials(course, arms, students, seeds, max_steps, processes)
    tried = [arm for arm in arms if arm != OFF]
    for arm in tried:
        print(format_trial(trials, arm))
    for arm in tried:
        verdict = judge(trials, arm, ideas if together else [arm])
        print("\n".join(verdict.lines))
