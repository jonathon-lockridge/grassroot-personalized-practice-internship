"""Does the engine's order help students learn faster? (steps T6 and T10)

Simulated students, run by the computer, practice a real course. Each one has a
hidden true knowledge of every skill. The engine never sees it. It sees only the
answers, as it would with a real student. Three orders of problems are compared on
the same students:

- Engine: next_problems picks each batch, and update_mastery follows every answer.
- Random: three problems drawn at random each time.
- Expert: a fixed order a teacher might use: the course's skills with prerequisites
  first, each skill's problems from easy to hard, then round again.

Two kinds of student, because students made to behave exactly like the engine's
own model would flatter it (research report, change 8):

- BKT-like: knows a skill or does not. Each step on a skill has a fixed chance of
  teaching it, and the student can still guess right or slip. This is the model
  the engine assumes.
- Learning-curve: a different model. The chance of a right answer grows a little
  with each step practiced, more slowly when a prerequisite is not known, and fades
  a little every day the skill is left alone.

Step T10 adds kinds of student on top of these two (my mentor, 2026-12-03 and
2026-12-17): fast learners, slow learners, quick forgetters, guessers, and
impatient students who quit for good after a run of wrong first tries. Each kind is
the usual student with a few numbers changed (a "profile"), on both models. They
are printed only when asked for:

    python -m practice_engine.simulate --types all

For each order the report says how many steps it took until every skill was truly
known, when each skill was first known, how much students truly knew after 100,
200 and 300 steps, and how many steps went on skills the student already knew
(over-practice). It also prints a few checks on each order's batches, and two fixed
scenarios: a student who gets everything right, and students who always get one
skill wrong.

Run it from the repo folder:

    python -m practice_engine.simulate --students 50 --seed 1

Step T11f adds a transfer test of the head start (mastery.head_start_for): do
students who arrive strong at some abilities from another course do better when
the engine starts their skills a little higher? It runs the engine with the head
start off and on, on students whose abilities truly carry over and on students
whose abilities do not carry over at all, and gives a verdict:

    python -m practice_engine.simulate --transfer --seeds 1 7

Step T13 adds a fair test of a change to the engine: the same students with one of
the trial ideas (engine_ideas.py) off and on, and a verdict by a fixed rule. The rule
and how the students are kept the same are explained in idea_trials.py:

    python -m practice_engine.simulate --ideas notice_fast_learner --students 200 --seeds 1 7 11

The same seed always prints the same report. The numbers below were set once,
before the first run, and were not changed afterwards to help the engine win.

How to read this file: see the note at the top of models.py. Also, `rng` is a
random number maker from numpy; `rng.random()` gives a number from 0 to 1, so
`rng.random() < 0.3` is true 3 times in 10. A `@dataclass` is a simple record
with named fields. Nothing here knows about physics or math.
"""

import argparse
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

import numpy as np

from practice_engine.engine_ideas import LIVE_IDEAS, EngineIdeas
from practice_engine.mastery import (
    START_MASTERY,
    ability_lift,
    head_start,
    new_mastery_state,
    skill_abilities,
    update_mastery,
)
from practice_engine.models import Course, MasteryState, Step, StepAnswer, load_course
from practice_engine.selection import MAX_BATCH_SKILLS, Pick, next_problems
from practice_engine.selection import _general as general_skills

# A policy is anything that is given (course, mastery state, answers so far, time now)
# and gives back the ids of the next problems to do, in order. It never gets the student.
Policy = Callable[[Course, MasteryState, list[StepAnswer], datetime], list[str]]

# How the simulated practice runs. Set once, not tuned to any result.

# Problems per batch for the random and expert orders, the same as the engine's default.
BATCH_SIZE = 3
# Minutes a simulated student spends on one step.
STEP_MINUTES = 2
# Problems a simulated student does in one day before stopping until the next day.
PROBLEMS_PER_DAY = 6
# Seconds recorded for every step: well above mastery.py's fast-guess cutoff.
STEP_SECONDS = 60
# A skill counts as truly known when the student's hidden knowledge is at least this.
TRULY_KNOWN = 0.9
# The number of first problems in which "new skills started" is counted.
NEW_SKILL_WINDOW = 30
# For impatient students: a quit within this many steps counts as quitting early.
EARLY_QUIT_STEPS = 20
# The most students of each kind, so the usual two kinds' seeds stay apart (see _seeds).
MAX_STUDENTS = 10_000
# Added to a student's seed to seed the random order, so the problems it draws are
# not tied to the student's hidden numbers or answers.
RANDOM_ORDER_SEED_OFFSET = 1_000_000
# Steps after which each student's average true knowledge is written down.
CHECKPOINTS = (100, 200, 300)
# The engine's rule against repeating a problem within this many hours (checked here).
REPEAT_HOURS = 24

# BKT-like students. Each student gets their own numbers, drawn from these ranges.
BKT_LEARN = (0.1, 0.3)  # chance that one step on a skill teaches it
BKT_START_KNOWN = 0.1  # chance that a skill is already known at the start

# Both kinds of student: chances drawn per student from these ranges.
GUESS = (0.1, 0.3)  # right without knowing the skill
SLIP = (0.05, 0.15)  # wrong while knowing it

# Learning-curve students. Their knowledge of a skill is a number from 0 to 1 that
# comes from a "strength" through the S-shaped logistic curve: strength 0 is
# knowledge 0.5, and each 1 added moves it a good way toward 1.
CURVE_START = -3.0  # starting strength: knowledge about 0.05
CURVE_LEARN = (0.5, 1.0)  # strength gained per step practiced, drawn per student
# The share of that gain kept while some prerequisite of the skill is not known.
CURVE_LEARN_WITHOUT_PREREQUISITE = 0.5
# Strength lost per day a skill is left alone (never below the starting strength,
# which is raised for a student who arrives knowing some of it; see TRUE_TRANSFERS).
CURVE_FORGET_PER_DAY = 0.1
# Strength taken off, for one answer, per prerequisite the student does not know:
# a student is less likely to get a step right when the basics under it are shaky.
CURVE_PREREQUISITE_PENALTY = 1.0


# The transfer test (T11f). Each simulated student arrives having practiced the
# course's abilities in another course. These numbers were set once, before the
# first run, and were not changed afterwards to help the head start win.
# (decided 2026-12-21)

# How much of an ability's strength truly carries over into a skill's starting
# knowledge here. The skill's true starting knowledge rises by this share of how far
# the average strength of its abilities (step-weighted, like the engine) is above
# START_MASTERY. 0: abilities don't carry over at all, so a head start can only be a
# wrong guess. 0.25: small but real transfer; a skill whose abilities have strength
# 0.9 starts 0.2 more likely to be known (BKT-like) or 0.2 higher (learning-curve).
TRUE_TRANSFERS = (0.0, 0.25)
# Each ability's hidden strength from the other course, drawn per student and per
# ability the course uses, evenly from this range: from a beginner to a strong student.
ABILITY_STRENGTH = (START_MASTERY, 0.95)
# The engine never sees a strength. It sees the ability number it would have worked
# out from the other course's answers; here that is the strength plus random noise
# with this spread (standard deviation), kept between 0 and 1.
ABILITY_READ_NOISE = 0.1
# Added to the student's seed for these draws, so they never use the student's own
# random numbers or the random order's (that one uses RANDOM_ORDER_SEED_OFFSET).
TRANSFER_SEED_MARK = 2
# The highest true starting knowledge a raised start can give a learning-curve student.
CURVE_MOST_KNOWN_AT_START = 0.99

# Added to the student's seed for paired draws (T13, see _PairedDraws), so they never
# repeat the student's own numbers, the random order's or the transfer test's. The three
# uses below keep the draws for different purposes apart too.
PAIRED_SEED_MARK = 3
ANSWER_DRAW, LEARN_DRAW, FORGET_DRAW = 1, 2, 3


@dataclass(frozen=True)
class StudentProfile:
    """The numbers that make one kind of student, as ranges each student draws from.
    The usual student uses the numbers above. (decided 2026-12-21)"""

    bkt_learn: tuple[float, float] = BKT_LEARN
    curve_learn: tuple[float, float] = CURVE_LEARN
    guess: tuple[float, float] = GUESS
    slip: tuple[float, float] = SLIP
    curve_forget_per_day: float = CURVE_FORGET_PER_DAY
    # The chance, per day, that a BKT-like student forgets each skill they know. The
    # usual BKT-like student never forgets (the engine's own model has no forgetting).
    bkt_forget_per_day: float = 0.0
    # Wrong first tries in a row, in one day, after which the student quits for good.
    # None: the student never quits.
    patience: int | None = None

    def __post_init__(self):
        # A right answer's chance is guess + (1 - guess - slip) * knowledge, which only
        # makes sense while guess and slip add up to less than 1.
        if self.guess[1] + self.slip[1] >= 1:
            raise ValueError("guess and slip must add up to less than 1")
        if self.patience is not None and self.patience < 1:
            raise ValueError("patience must be at least 1 wrong answer")


# The usual student, as in step T6.
DEFAULT_PROFILE = StudentProfile()

# The kinds of student for step T10. Each number was set once, before the first run,
# and was not changed afterwards to help the engine win. (decided 2026-12-21)

# Twice the usual learning per step.
FAST_LEARNERS = StudentProfile(bkt_learn=(0.2, 0.6), curve_learn=(1.0, 2.0))
# Half the usual learning per step.
SLOW_LEARNERS = StudentProfile(bkt_learn=(0.05, 0.15), curve_learn=(0.25, 0.5))
# Three times the usual fading for a learning-curve student: a skill at knowledge
# 0.95 drops below 0.9 after about 3 days alone, instead of about 8. A BKT-like
# student forgets each known skill with a chance of about 1 in 10 a day.
QUICK_FORGETTERS = StudentProfile(curve_forget_per_day=0.3, bkt_forget_per_day=0.1)
# Right without knowing far more often, and wrong while knowing more often. The
# engine assumes a guess of 0.2 to 0.3 and a slip of 0.15 (mastery.py), so these
# students can look "mastered" by luck. That mismatch is the point of this kind.
GUESSERS = StudentProfile(guess=(0.3, 0.5), slip=(0.15, 0.3))
# Usual learning, but they quit for good after 6 wrong first tries in a row in one
# day. A physics problem has about 5 steps (3 to 8), so 6 misses in a row is a whole
# problem wrong and then some. The run of misses starts again at a right answer and
# at each new day: frustration builds within one sitting. They quit for good, not
# for the day, because my mentor's worry is students who stop using the product; and
# the report counts steps, not days, so a student back tomorrow would barely show.
IMPATIENT = StudentProfile(patience=6)


# The students. Each kind has the same four methods:
# answer(step, now) -> right or wrong (and learns from the step), knowledge_at(now)
# -> skill id -> hidden knowledge, knowledge() -> the same at the latest time seen,
# and knows(skill_id, now).


class _PairedDraws:
    """Random numbers tied to what they are for, not to the order they are asked for.

    Normally a student draws every number from one stream, so after the engine picks one
    different problem, every later answer has different luck, and two engines are compared
    through noise. Here each skill has a stream of its own: the 5th answer on a skill
    uses the same number whatever was practiced in between. What a student forgets by a
    given time is tied to that time. The chances are the same as before; only the luck is
    shared between the runs being compared."""

    def __init__(self, seed: int | tuple[int, ...], skills: list[str]):
        self._parts = [*(seed if isinstance(seed, tuple) else (seed,)), PAIRED_SEED_MARK]
        self._number = {skill_id: number for number, skill_id in enumerate(skills)}
        self._streams: dict[tuple[str, int], np.random.Generator] = {}

    def for_skill(self, skill_id: str, use: int) -> float:
        """The next number from 0 to 1 for this skill and use (ANSWER_DRAW or LEARN_DRAW)."""
        if (skill_id, use) not in self._streams:
            parts = [*self._parts, use, self._number[skill_id]]
            self._streams[(skill_id, use)] = np.random.default_rng(parts)
        return self._streams[(skill_id, use)].random()

    def for_time(self, now: datetime) -> np.ndarray:
        """One number per skill, for what is forgotten by `now`."""
        parts = [*self._parts, FORGET_DRAW, int(now.timestamp())]
        return np.random.default_rng(parts).random(len(self._number))


class _Student:
    """What every simulated student shares."""

    _rng: np.random.Generator  # the student's own random numbers
    _paired: _PairedDraws | None = None  # set by pair_draws; None: use _rng for everything

    def __init__(self, course: Course, patience: int | None = None):
        self.patience = patience  # misses in a row before quitting; None: never quits
        self._skills = [skill.id for skill in course.skills]
        self._prerequisites = {skill.id: skill.prerequisites for skill in course.skills}
        self._clock: datetime | None = None  # the latest time the student answered

    def pair_draws(self, seed: int | tuple[int, ...]) -> None:
        """From now on, tie the student's luck to each skill and time (see _PairedDraws).
        The hidden numbers, already drawn, stay as they are."""
        self._paired = _PairedDraws(seed, self._skills)

    def _draw(self, skill_id: str, use: int) -> float:
        """A random number from 0 to 1 for a step on this skill."""
        return self._rng.random() if self._paired is None else self._paired.for_skill(skill_id, use)

    def knowledge_at(self, now: datetime | None) -> dict[str, float]:
        raise NotImplementedError  # each kind of student fills this in

    def knowledge(self) -> dict[str, float]:
        return self.knowledge_at(self._clock)

    def knows(self, skill_id: str, now: datetime | None) -> bool:
        return self.knowledge_at(now)[skill_id] >= TRULY_KNOWN


class BktStudent(_Student):
    """Knows each skill or does not, and may learn it on each step practiced."""

    def __init__(
        self,
        course: Course,
        rng: np.random.Generator,
        profile: StudentProfile = DEFAULT_PROFILE,
        true_rise: Mapping[str, float] | None = None,
    ):
        """`true_rise` (transfer test) is skill id -> how much more likely the skill
        is already known at the start; none for the usual student."""
        super().__init__(course, profile.patience)
        rise = true_rise or {}
        self._rng = rng
        self._forget = profile.bkt_forget_per_day
        # The same draws in the same order for every profile, so the usual student
        # draws exactly the numbers they drew before step T10.
        self._learn = rng.uniform(*profile.bkt_learn)  # `*` passes the two ends of the range
        self._guess = rng.uniform(*profile.guess)
        self._slip = rng.uniform(*profile.slip)
        # One draw per skill, as before; a rise only moves the bar the draw must pass.
        self._known = {
            skill_id: rng.random() < BKT_START_KNOWN + rise.get(skill_id, 0.0)
            for skill_id in self._skills
        }
        self._forgot_until: datetime | None = None  # forgetting is worked out up to here

    def answer(self, step: Step, now: datetime) -> bool:
        self._catch_up(now)
        self._clock = now
        knows = self._known[step.skill]
        right = self._draw(step.skill, ANSWER_DRAW) < (1 - self._slip if knows else self._guess)
        # Doing the step may teach the skill, whether the answer was right or not.
        if not knows and self._draw(step.skill, LEARN_DRAW) < self._learn:
            self._known[step.skill] = True
        return right

    def knowledge_at(self, now: datetime | None) -> dict[str, float]:
        # A student who forgets first forgets whatever they would have by `now`, so
        # asking before the day's first answer already sees last night's forgetting.
        self._catch_up(now)
        return {skill_id: 1.0 if known else 0.0 for skill_id, known in self._known.items()}

    def _catch_up(self, now: datetime | None) -> None:
        """Each known skill may have been forgotten since the time forgetting was last
        worked out: with a chance of 1 - (1 - f) ** days, where f is the chance for one
        day. What is forgotten is drawn once and kept, so time only moves forward.
        Only for a student who forgets, so the usual student draws no extra numbers.
        (decided 2026-12-21)"""
        if self._forget == 0 or now is None:
            return
        if self._forgot_until is None:  # the first time: nothing to forget yet
            self._forgot_until = now
            return
        if now <= self._forgot_until:
            return
        days = (now - self._forgot_until) / timedelta(days=1)
        chance = 1 - (1 - self._forget) ** days
        # One number per skill.
        draws = self._paired.for_time(now) if self._paired else self._rng.random(len(self._skills))
        for skill_id, draw in zip(self._skills, draws, strict=True):
            if self._known[skill_id] and draw < chance:
                self._known[skill_id] = False
        self._forgot_until = now


class CurveStudent(_Student):
    """Gets a little better with each step, slower without the basics, and forgets."""

    def __init__(
        self,
        course: Course,
        rng: np.random.Generator,
        profile: StudentProfile = DEFAULT_PROFILE,
        true_rise: Mapping[str, float] | None = None,
    ):
        """`true_rise` (transfer test) is skill id -> how much higher the skill's
        knowledge is at the start; none for the usual student."""
        super().__init__(course, profile.patience)
        rise = true_rise or {}
        self._rng = rng
        self._forget = profile.curve_forget_per_day
        self._learn = rng.uniform(*profile.curve_learn)
        self._guess = rng.uniform(*profile.guess)
        self._slip = rng.uniform(*profile.slip)
        # Each skill's starting strength, also the lowest it can fade to.
        self._start = {
            skill_id: _raised_strength(rise.get(skill_id, 0.0)) for skill_id in self._skills
        }
        self._strength = dict(self._start)
        self._last_practiced: dict[str, datetime] = {}

    def answer(self, step: Step, now: datetime) -> bool:
        self._clock = now
        skill = step.skill
        missing = [p for p in self._prerequisites[skill] if not self.knows(p, now)]
        strength = self._strength_at(skill, now)
        know = _logistic(strength - CURVE_PREREQUISITE_PENALTY * len(missing))
        # Right if they know it and do not slip, or by a guess.
        chance = self._guess + (1 - self._guess - self._slip) * know
        right = self._draw(skill, ANSWER_DRAW) < chance
        gain = self._learn * (CURVE_LEARN_WITHOUT_PREREQUISITE if missing else 1)
        self._strength[skill] = strength + gain
        self._last_practiced[skill] = now
        return right

    def knowledge_at(self, now: datetime | None) -> dict[str, float]:
        return {skill_id: _logistic(self._strength_at(skill_id, now)) for skill_id in self._skills}

    def _strength_at(self, skill_id: str, now: datetime | None) -> float:
        """The skill's strength at `now`, after forgetting since it was last practiced."""
        strength = self._strength[skill_id]
        last = self._last_practiced.get(skill_id)
        if now is None or last is None:
            return strength
        days = max(0.0, (now - last) / timedelta(days=1))
        return max(self._start[skill_id], strength - self._forget * days)


class ScriptedStudent(_Student):
    """Not random: always right, except always wrong on the skills in `wrong_skills`.
    Used for the fixed scenarios."""

    def __init__(self, course: Course, wrong_skills: set[str], patience: int | None = None):
        super().__init__(course, patience)
        self._wrong = set(wrong_skills)

    def answer(self, step: Step, now: datetime) -> bool:
        self._clock = now
        return step.skill not in self._wrong

    def knowledge_at(self, now: datetime | None) -> dict[str, float]:
        return {skill_id: 0.0 if skill_id in self._wrong else 1.0 for skill_id in self._skills}


# The two random kinds of student, by the name the report shows.
STUDENT_TYPES = {"BKT-like": BktStudent, "Learning-curve": CurveStudent}

# Every kind for step T10: the two usual kinds first (so their seeds stay the same),
# then each profile on both models. The names are drafts for me to review.
# Each name reads well with "students" after it, as the report prints it.
PROFILES = {
    "fast-learning": FAST_LEARNERS,
    "slow-learning": SLOW_LEARNERS,
    "quick-forgetting": QUICK_FORGETTERS,
    "guessing": GUESSERS,
    "impatient": IMPATIENT,
}


def _every_kind() -> dict[str, Callable[..., _Student]]:
    """The kind name -> a maker of that kind of student, given (course, rng)."""
    kinds: dict[str, Callable[..., _Student]] = dict(STUDENT_TYPES)
    for name, profile in PROFILES.items():
        for model, make_student in STUDENT_TYPES.items():
            # `partial` makes a student maker with this profile already filled in.
            kinds[f"{model}, {name}"] = partial(make_student, profile=profile)
    return kinds


ALL_STUDENT_TYPES = _every_kind()


def _logistic(strength: float) -> float:
    """The S-shaped curve: any number in, a number from 0 to 1 out."""
    return 1 / (1 + math.exp(-strength))


def _raised_strength(rise: float) -> float:
    """The starting strength of a learning-curve student whose starting knowledge is
    `rise` above the usual: the strength the S-shaped curve turns into that knowledge.
    No rise gives exactly CURVE_START."""
    if rise <= 0:
        return CURVE_START
    known = min(CURVE_MOST_KNOWN_AT_START, _logistic(CURVE_START) + rise)
    return math.log(known / (1 - known))  # the curve worked backward


# The three orders.


class RuleBreak(Exception):
    """The engine gave a batch that breaks one of its own promises."""


def engine_policy(
    course: Course,
    state: MasteryState,
    history: list[StepAnswer],
    now: datetime,
    ideas: EngineIdeas = LIVE_IDEAS,
) -> list[str]:
    """The engine's next problems. Stops with a RuleBreak if the batch breaks a rule.
    `ideas` is the trial ideas that are on (T13)."""
    picks = next_problems(course, state, history, now, ideas=ideas)
    faults = _batch_faults(course, picks)
    if faults:
        raise RuleBreak("; ".join(faults))
    return [pick.problem_id for pick in picks]


def make_random_policy(seed: int | tuple[int, ...]) -> Policy:
    """A policy that draws BATCH_SIZE different problems at random each time. The same
    seed gives the same draws."""
    rng = np.random.default_rng(seed)

    def random_policy(course, state, history, now):
        size = min(BATCH_SIZE, len(course.problems))
        chosen = rng.choice(len(course.problems), size=size, replace=False)
        return [course.problems[index].id for index in chosen]

    return random_policy


def expert_order(course: Course) -> list[str]:
    """Every problem id once, in a fixed teacher's order: skills in course order with
    each skill's prerequisites first, and each problem placed at the latest skill it
    uses (leaving out a general skill), easy before hard."""
    skill_order: list[str] = []
    prerequisites = {skill.id: skill.prerequisites for skill in course.skills}

    def place(skill_id: str) -> None:
        # Put a skill's prerequisites in the list before the skill itself.
        if skill_id in skill_order or skill_id not in prerequisites:
            return
        for prerequisite in prerequisites[skill_id]:
            place(prerequisite)
        skill_order.append(skill_id)

    for skill in course.skills:
        place(skill.id)
    general = general_skills(course)

    def latest_skill(index: int) -> int:
        skills = {step.skill for step in course.problems[index].steps}
        skills = (skills - general) or skills
        return max(skill_order.index(skill_id) for skill_id in skills)

    indexes = sorted(
        range(len(course.problems)),
        key=lambda i: (latest_skill(i), course.problems[i].difficulty, i),
    )
    return [course.problems[i].id for i in indexes]


def expert_policy(
    course: Course, state: MasteryState, history: list[StepAnswer], now: datetime
) -> list[str]:
    """The next BATCH_SIZE problems of expert_order, going round again at the end."""
    order = expert_order(course)
    done = sum(1 for answer in history if answer.step_position == 1)  # problems started
    return [order[(done + k) % len(order)] for k in range(min(BATCH_SIZE, len(order)))]


def _batch_faults(course: Course, picks: list[Pick]) -> list[str]:
    """Plain complaints about an engine batch that breaks one of its promises."""
    faults = []
    if not picks and any(problem.steps for problem in course.problems):
        faults.append("the batch is empty although the course has problems")
    targets = {pick.target_skill for pick in picks}
    if len(targets) > MAX_BATCH_SKILLS:
        faults.append(f"the batch targets {len(targets)} skills, more than {MAX_BATCH_SKILLS}")
    for skill_id in targets & general_skills(course):
        faults.append(f"a pick targets '{skill_id}', which is a general skill")
    problem_ids = {problem.id for problem in course.problems}
    for pick in picks:
        if pick.problem_id not in problem_ids:
            faults.append(f"a pick names '{pick.problem_id}', which is not in the course")
    return faults


# One student practicing with one order.


@dataclass
class RunResult:
    """What happened when one simulated student practiced with one order."""

    steps_done: int = 0
    # Steps answered before every skill was truly known at once; None if that never
    # happened. 0 means the student knew everything from the start.
    steps_to_all_known: int | None = None
    knowledge_at_end: float = 0.0  # the student's average true knowledge at the end
    # Steps (from CHECKPOINTS) -> the student's average true knowledge right then.
    knowledge_at_checkpoint: dict[int, float] = field(default_factory=dict)
    # Skill id -> steps answered when the student first truly knew it (0: from the start).
    steps_to_known: dict[str, int] = field(default_factory=dict)
    # Of the steps before every skill was known: how many, and how many of those were
    # on a skill the student already truly knew (leaving out a general skill).
    counted_steps: int = 0
    over_practice: int = 0
    batches: list[list[str]] = field(default_factory=list)  # each batch's problem ids
    repeats: int = 0  # picks of a problem done within the last REPEAT_HOURS
    rule_breaks: list[str] = field(default_factory=list)
    # The student's patience (None: never quits), and the steps answered when they
    # quit for good (None: they did not quit).
    patience: int | None = None
    quit_at_step: int | None = None


def run_student(
    course: Course,
    student: _Student,
    policy: Policy,
    max_steps: float,
    start: datetime,
    max_batches: int | None = None,
    starts: Mapping[str, float] | None = None,
    stop_when_done: bool = False,
) -> RunResult:
    """Let `student` practice `course` in the order `policy` gives, until `max_steps`
    steps are answered (a problem already begun is finished) or `max_batches` batches
    are done, or until the student quits. Only first tries, never a hint. `starts` is
    the engine's head start (skill id -> starting number), if it has one.
    `stop_when_done` saves time: it stops once every skill has been known at once and
    the last checkpoint is past, when only quitting could still change what a trial
    compares, so a student who can quit goes on to the end."""
    result = RunResult(patience=student.patience)
    state = new_mastery_state(course, "sim", starts)
    history: list[StepAnswer] = []
    problems = {problem.id: problem for problem in course.problems}
    general = general_skills(course)
    last_done: dict[str, datetime] = {}  # problem id -> when it was last done
    now, problems_today, day = start, 0, 0
    misses_in_a_row = 0  # wrong first tries in a row today

    def all_known() -> bool:
        # Also notes each skill the first time it is known.
        knowledge = student.knowledge_at(now)
        for skill_id, value in knowledge.items():
            if value >= TRULY_KNOWN:
                result.steps_to_known.setdefault(skill_id, result.steps_done)
        return all(value >= TRULY_KNOWN for value in knowledge.values())

    if all_known():
        result.steps_to_all_known = 0
    while result.steps_done < max_steps and result.quit_at_step is None:
        if max_batches is not None and len(result.batches) >= max_batches:
            break
        if (
            stop_when_done
            and student.patience is None
            and result.steps_to_all_known is not None
            and result.steps_done >= CHECKPOINTS[-1]
        ):
            break
        try:
            batch = policy(course, state, history, now)
        except RuleBreak as fault:
            result.rule_breaks.append(f"after {result.steps_done} steps: {fault}")
            break
        if not batch:
            result.rule_breaks.append(f"after {result.steps_done} steps: an empty batch")
            break
        result.batches.append(batch)
        for problem_id in batch:
            if problem_id in last_done and now - last_done[problem_id] < timedelta(
                hours=REPEAT_HOURS
            ):
                result.repeats += 1
        for problem_id in batch:
            problem = problems[problem_id]
            for position, step in enumerate(problem.steps, start=1):
                if result.steps_to_all_known is None:
                    result.counted_steps += 1
                    if step.skill not in general and student.knows(step.skill, now):
                        result.over_practice += 1
                answer = StepAnswer(
                    nickname=state.nickname,
                    problem_id=problem_id,
                    step_position=position,
                    correct=student.answer(step, now),
                    seconds=STEP_SECONDS,
                    hints_used=0,
                    answered_at=now,
                )
                state = update_mastery(state, answer, course)
                history.append(answer)
                result.steps_done += 1
                if not 0 <= state.mastery[step.skill] <= 1:
                    result.rule_breaks.append(f"mastery of '{step.skill}' left 0 to 1")
                now += timedelta(minutes=STEP_MINUTES)
                if all_known() and result.steps_to_all_known is None:
                    result.steps_to_all_known = result.steps_done
                if result.steps_done in CHECKPOINTS:
                    result.knowledge_at_checkpoint[result.steps_done] = _average(student, now)
                misses_in_a_row = 0 if answer.correct else misses_in_a_row + 1
                if student.patience is not None and misses_in_a_row >= student.patience:
                    _quit(result, student, now, max_steps)
                    break  # they leave in the middle of the problem
            if result.quit_at_step is not None:
                break
            last_done[problem_id] = now
            problems_today += 1
            if problems_today == PROBLEMS_PER_DAY:  # done for today: start the next day
                problems_today, day, misses_in_a_row = 0, day + 1, 0
                now = start + timedelta(days=day)
    result.knowledge_at_end = _average(student, now)
    return result


def _average(student: _Student, now: datetime) -> float:
    """The student's average true knowledge over every skill at `now`."""
    knowledge = student.knowledge_at(now)
    return sum(knowledge.values()) / len(knowledge)


def _quit(result: RunResult, student: _Student, now: datetime, max_steps: float) -> None:
    """The student quits for good now. They practice no more, so every checkpoint they
    did not reach keeps the knowledge they have now. Otherwise "Known @N" would average
    only the students who stayed, and flatter an order that drives weak students away.
    (decided 2026-12-21)"""
    result.quit_at_step = result.steps_done
    for steps in CHECKPOINTS:
        if steps <= max_steps:
            result.knowledge_at_checkpoint.setdefault(steps, _average(student, now))


# Comparing the orders over many students.

ORDERS = ("Engine", "Random", "Expert")


def compare(
    course: Course,
    students: int,
    seed: int,
    max_steps: int,
    start: datetime | None = None,
    types: dict[str, Callable[..., _Student]] | None = None,
) -> dict[tuple[str, str], list[RunResult]]:
    """Run `students` students of each kind with each order. The same student (the
    same seed) is used for all three orders. Gives back (student kind, order) ->
    one result per student. `types` is kind name -> student maker; the usual two
    kinds (STUDENT_TYPES) if not given."""
    start = start or DEFAULT_START
    types = STUDENT_TYPES if types is None else types
    results: dict[tuple[str, str], list[RunResult]] = {}
    for kind_number, (kind, make_student) in enumerate(types.items()):
        for number in range(students):
            student_seed, order_seed = _seeds(seed, kind_number, number)
            policies = {
                "Engine": engine_policy,
                "Random": make_random_policy(order_seed),
                "Expert": expert_policy,
            }
            for order in ORDERS:
                student = make_student(course, np.random.default_rng(student_seed))
                run = run_student(course, student, policies[order], max_steps, start)
                results.setdefault((kind, order), []).append(run)
    return results


def _seeds(seed: int, kind_number: int, number: int) -> tuple[int | tuple, int | tuple]:
    """The seed for one student and the seed for their random order. The usual two
    kinds keep the seeds they had in step T6, so their numbers do not move. Every
    other kind is seeded with (seed, kind number, student number) together, so no two
    students share random numbers, even across runs with nearby seeds. With one
    number, a 12th kind would have reached into the next seed's students.
    (decided 2026-12-21)"""
    if kind_number < len(STUDENT_TYPES):
        student_seed = seed * 100_000 + kind_number * 10_000 + number
        return student_seed, student_seed + RANDOM_ORDER_SEED_OFFSET
    # The extra 1 marks the random order's seed, apart from the student's own.
    return (seed, kind_number, number), (seed, kind_number, number, 1)


def format_report(course: Course, results: dict[tuple[str, str], list[RunResult]]) -> str:
    """The comparison as plain text tables."""
    lines: list[str] = []
    kinds = list(dict.fromkeys(kind for kind, _ in results))  # in order, each once
    for kind in kinds:
        runs = {order: results[(kind, order)] for order in ORDERS}
        count = len(runs["Engine"])
        lines.append(f"{kind} students ({count} of them)")
        checkpoint_heads = "".join(f"{f'Known @{steps}':>12}" for steps in CHECKPOINTS)
        lines.append(
            f"  {'Order':<8}{'Finished':>10}{'Median steps':>14}"
            f"{checkpoint_heads}{'Over-practice':>15}"
        )
        for order in ORDERS:
            done = _finished(runs[order])
            median = _median_steps([r.steps_to_all_known for r in runs[order]])
            known = "".join(f"{_checkpoint(runs[order], steps):>12}" for steps in CHECKPOINTS)
            counted = sum(r.counted_steps for r in runs[order])
            over = sum(r.over_practice for r in runs[order]) / counted if counted else 0
            lines.append(f"  {order:<8}{f'{done} of {count}':>10}{median:>14}{known}{over:>15.0%}")
        for other in ("Random", "Expert"):
            fewer, tied, more, neither = _head_to_head(runs["Engine"], runs[other])
            lines.append(
                f"  Engine vs {other}: fewer steps for {fewer} students, the same for "
                f"{tied}, more for {more}, neither finished for {neither}."
            )
        if any(r.patience is not None for order in ORDERS for r in runs[order]):
            lines.extend(_quit_lines(runs, count))
        lines.append("")
        lines.append(f"  Checks on each order's batches ({kind} students)")
        lines.append(
            f"  {'Order':<8}{f'Started in {NEW_SKILL_WINDOW}':>19}{'2+ principles':>15}"
            f"{'Repeats <24h':>14}{'Same first pick':>17}"
        )
        for order in ORDERS:
            new, mixed, repeats, run_length = _batch_checks(course, runs[order])
            lines.append(f"  {order:<8}{new:>19.1f}{mixed:>15.0%}{repeats:>14.0%}{run_length:>17}")
        for order in ORDERS:
            breaks = [fault for r in runs[order] for fault in r.rule_breaks]
            example = f" ({breaks[0]})" if breaks else ""
            lines.append(f"  {order} rule breaks: {len(breaks)}{example}")
        lines.append("")
        lines.append(f"  Median steps until each skill was first truly known ({kind} students)")
        lines.append(f"  {'Skill':<32}" + "".join(f"{order:>13}" for order in ORDERS))
        for skill in course.skills:
            medians = [
                _median_steps([r.steps_to_known.get(skill.id) for r in runs[order]])
                for order in ORDERS
            ]
            lines.append(f"  {skill.name[:31]:<32}" + "".join(f"{m:>13}" for m in medians))
        lines.append("")
    return "\n".join(lines)


def _quit_lines(runs: dict[str, list[RunResult]], count: int) -> list[str]:
    """One line per order: how many students quit, and how far they got first."""
    lines = []
    for order in ORDERS:
        quits = [r.quit_at_step for r in runs[order] if r.quit_at_step is not None]
        early = sum(1 for steps in quits if steps <= EARLY_QUIT_STEPS)
        median = _median_steps(quits) if quits else "-"
        lines.append(
            f"  Quit: {order:<7}{len(quits)} of {count}, median steps before quitting "
            f"{median}, {early} within the first {EARLY_QUIT_STEPS} steps."
        )
    return lines


def format_summary(results: dict[tuple[str, str], list[RunResult]]) -> str:
    """For each kind of student: does the engine beat Random and Expert on how many
    finished and on knowledge at each checkpoint? A tie is not a win. Knowledge is
    compared as printed, to 2 decimals."""
    lines = ["Summary: does the engine beat Random and Expert? (a tie is not a win)"]
    kinds = list(dict.fromkeys(kind for kind, _ in results))
    for kind in kinds:
        lines.append(f"  {kind} students")
        lines.append(
            f"    {'Measure':<12}{'Engine':>8}{'Random':>8}{'Expert':>8}"
            f"{'Beats Random':>14}{'Beats Expert':>14}"
        )
        finished = {order: _finished(results[(kind, order)]) for order in ORDERS}
        lines.append(_summary_line("Finished", finished, "{:.0f}"))
        for steps in CHECKPOINTS:
            known = {order: _mean_checkpoint(results[(kind, order)], steps) for order in ORDERS}
            known = {order: None if v is None else round(v, 2) for order, v in known.items()}
            lines.append(_summary_line(f"Known @{steps}", known, "{:.2f}"))
    return "\n".join(lines)


def _summary_line(measure: str, values: dict[str, float | None], form: str) -> str:
    """One row of the summary: each order's value, then whether the engine beats the
    other two ("yes", "no" or "tie"; "-" when there is nothing to compare)."""
    shown = "".join(f"{'-' if values[o] is None else form.format(values[o]):>8}" for o in ORDERS)
    verdicts = "".join(f"{_beats(values['Engine'], values[other]):>14}" for other in ORDERS[1:])
    return f"    {measure:<12}{shown}{verdicts}"


def _beats(engine: float | None, other: float | None) -> str:
    """Whether the engine's number is higher than the other order's."""
    if engine is None or other is None:
        return "-"
    return "tie" if engine == other else "yes" if engine > other else "no"


def _finished(runs: list[RunResult]) -> int:
    """How many students came to know every skill at once."""
    return sum(1 for r in runs if r.steps_to_all_known is not None)


def _mean_checkpoint(runs: list[RunResult], steps: int) -> float | None:
    """The average true knowledge after `steps` steps, over the runs that got that far
    (a student who quit counts with what they knew when they quit). None if none did."""
    values = [r.knowledge_at_checkpoint[steps] for r in runs if steps in r.knowledge_at_checkpoint]
    return float(np.mean(values)) if values else None


def _checkpoint(runs: list[RunResult], steps: int) -> str:
    """The average true knowledge after `steps` steps, as printed in the report."""
    mean = _mean_checkpoint(runs, steps)
    return "-" if mean is None else f"{mean:.2f}"


def _median_steps(finished: list[int | None]) -> str:
    """The middle number of steps, counting a student who never finished as slowest."""
    ordered = sorted(finished, key=lambda steps: math.inf if steps is None else steps)
    middle = ordered[(len(ordered) - 1) // 2] if ordered else None
    return "not reached" if middle is None else str(middle)


def _head_to_head(engine: list[RunResult], other: list[RunResult]) -> tuple[int, int, int, int]:
    """For the same students: how often the engine needed fewer, the same, or more steps,
    and how often neither order finished. A student who finished with only one order
    counts as fewer steps for that order."""
    fewer = tied = more = neither = 0
    for mine, theirs in zip(engine, other, strict=True):
        a = math.inf if mine.steps_to_all_known is None else mine.steps_to_all_known
        b = math.inf if theirs.steps_to_all_known is None else theirs.steps_to_all_known
        if a == b == math.inf:
            neither += 1
        else:
            fewer, tied, more = fewer + (a < b), tied + (a == b), more + (a > b)
    return fewer, tied, more, neither


def _batch_checks(course: Course, runs: list[RunResult]) -> tuple[float, float, float, int]:
    """Four checks over every batch of `runs`: how many skills were started in the first
    NEW_SKILL_WINDOW problems (not counting a general skill); the share of
    batches whose problems start with 2 or more different first-step answers (different
    principles); the share of picks that
    repeat a problem from the last day; and the longest run of the same first pick.
    The principles check assumes a problem's first step is its "which principle?" step."""
    problems = {problem.id: problem for problem in course.problems}
    general = general_skills(course)
    started_counts, mixed, multi, repeats, picks, longest = [], 0, 0, 0, 0, 0
    for run in runs:
        order = [problem_id for batch in run.batches for problem_id in batch]
        started = {
            step.skill
            for problem_id in order[:NEW_SKILL_WINDOW]
            for step in problems[problem_id].steps
        } - general
        started_counts.append(len(started))
        for batch in run.batches:
            if len(batch) >= 2:
                multi += 1
                firsts = {str(problems[problem_id].steps[0].answer) for problem_id in batch}
                mixed += len(firsts) >= 2
        repeats += run.repeats
        picks += len(order)
        longest = max(longest, _longest_run([batch[0] for batch in run.batches]))
    return (
        float(np.mean(started_counts)) if started_counts else 0.0,
        mixed / multi if multi else 0.0,
        repeats / picks if picks else 0.0,
        longest,
    )


def _longest_run(items: list[str]) -> int:
    """The length of the longest stretch of one item repeated back to back."""
    longest = current = 0
    for index, item in enumerate(items):
        current = current + 1 if index and item == items[index - 1] else 1
        longest = max(longest, current)
    return longest


# The transfer test of the head start (T11f).

HEAD_START_SETTINGS = ("off", "on")


def ability_draws(course: Course, seed: int | tuple) -> tuple[dict[str, float], dict[str, float]]:
    """One student's hidden ability strengths from another course, and the ability
    numbers the engine reads for them (strength plus noise, kept between 0 and 1),
    for every ability the course's steps name. The same seed gives the same draws."""
    parts = seed if isinstance(seed, tuple) else (seed,)
    rng = np.random.default_rng([*parts, TRANSFER_SEED_MARK])
    used = sorted({ability for counts in skill_abilities(course).values() for ability in counts})
    strengths = {ability: float(rng.uniform(*ABILITY_STRENGTH)) for ability in used}
    readings = {
        ability: float(np.clip(strength + rng.normal(0, ABILITY_READ_NOISE), 0, 1))
        for ability, strength in strengths.items()
    }
    return strengths, readings


def true_rise(course: Course, strengths: Mapping[str, float], transfer: float) -> dict[str, float]:
    """Skill id -> how much the student's true starting knowledge rises: `transfer`
    times how far its abilities' average strength is above START_MASTERY, each step
    counted once (mastery.ability_lift, the same weighting as the engine's head start).
    A skill whose steps name no ability does not rise."""
    return {
        skill_id: transfer * ability_lift(counts, strengths)
        for skill_id, counts in skill_abilities(course).items()
    }


def compare_transfer(
    course: Course,
    students: int,
    seed: int,
    max_steps: int,
    start: datetime | None = None,
    transfers: tuple[float, ...] = TRUE_TRANSFERS,
) -> dict[tuple[str, float, str], list[RunResult]]:
    """Run `students` students of each of the usual two kinds with the engine, head
    start off and on, for each true transfer. The same student (the same seed, the
    same strengths) is used every time. Gives back (student kind, true transfer,
    "off" or "on") -> one result per student."""
    start = start or DEFAULT_START
    results: dict[tuple[str, float, str], list[RunResult]] = {}
    for kind_number, (kind, make_student) in enumerate(STUDENT_TYPES.items()):
        for number in range(students):
            student_seed, _ = _seeds(seed, kind_number, number)
            strengths, readings = ability_draws(course, student_seed)
            engine_starts = head_start(course, readings)
            for transfer in transfers:
                rise = true_rise(course, strengths, transfer)
                for setting in HEAD_START_SETTINGS:
                    starts = engine_starts if setting == "on" else None
                    rng = np.random.default_rng(student_seed)
                    student = make_student(course, rng, true_rise=rise)
                    run = run_student(
                        course, student, engine_policy, max_steps, start, starts=starts
                    )
                    results.setdefault((kind, transfer, setting), []).append(run)
    return results


def format_transfer_report(results: dict[tuple[str, float, str], list[RunResult]]) -> str:
    """The transfer test as plain text tables: head start off and on, side by side."""
    lines: list[str] = []
    groups = list(dict.fromkeys((kind, transfer) for kind, transfer, _ in results))
    checkpoint_heads = "".join(f"{f'Known @{steps}':>12}" for steps in CHECKPOINTS)
    for kind, transfer in groups:
        count = len(results[(kind, transfer, "off")])
        lines.append(f"{kind} students, true transfer {transfer} ({count} of them)")
        lines.append(
            f"  {'Head start':<12}{'Finished':>10}{'Median steps':>14}"
            f"{checkpoint_heads}{'Over-practice':>15}"
        )
        for setting in HEAD_START_SETTINGS:
            runs = results[(kind, transfer, setting)]
            median = _median_steps([r.steps_to_all_known for r in runs])
            known = "".join(f"{_checkpoint(runs, steps):>12}" for steps in CHECKPOINTS)
            over = _over_practice_share(runs)
            lines.append(
                f"  {setting.capitalize():<12}{f'{_finished(runs)} of {count}':>10}"
                f"{median:>14}{known}{over:>15.0%}"
            )
        lines.append("")
    return "\n".join(lines)


def _over_practice_share(runs: list[RunResult]) -> float:
    """The share of steps, before finishing, spent on a skill already truly known."""
    counted = sum(r.counted_steps for r in runs)
    return sum(r.over_practice for r in runs) / counted if counted else 0.0


# The decision rule, written before the first run (decided 2026-12-21). Knowledge is
# compared as printed, to 2 decimals, and a drop of up to this much is a tie.
TRANSFER_TIE = 0.01


def _costs(off: list[RunResult], on: list[RunResult]) -> list[str]:
    """How head start on did worse than off: fewer finished, or lower knowledge at a
    checkpoint by more than a tie. Empty if it did no worse."""
    costs = []
    if _finished(on) < _finished(off):
        costs.append(f"fewer finished ({_finished(off)} to {_finished(on)})")
    for steps in CHECKPOINTS:
        before, after = _mean_checkpoint(off, steps), _mean_checkpoint(on, steps)
        if before is None or after is None:
            continue
        if round(round(before, 2) - round(after, 2), 2) > TRANSFER_TIE:
            costs.append(f"lower Known @{steps} ({before:.2f} to {after:.2f})")
    return costs


def _gains(off: list[RunResult], on: list[RunResult]) -> list[str]:
    """How head start on did better than off: more finished, higher knowledge at a
    checkpoint by more than a tie, or less over-practice by more than a tie."""
    gains = []
    if _finished(on) > _finished(off):
        gains.append(f"more finished ({_finished(off)} to {_finished(on)})")
    for steps in CHECKPOINTS:
        before, after = _mean_checkpoint(off, steps), _mean_checkpoint(on, steps)
        if before is None or after is None:
            continue
        if round(round(after, 2) - round(before, 2), 2) > TRANSFER_TIE:
            gains.append(f"higher Known @{steps} ({before:.2f} to {after:.2f})")
    over_off, over_on = _over_practice_share(off), _over_practice_share(on)
    if round(round(over_off, 2) - round(over_on, 2), 2) > TRANSFER_TIE:
        gains.append(f"less over-practice ({over_off:.0%} to {over_on:.0%})")
    return gains


def transfer_verdict(
    results_by_seed: Mapping[int, dict[tuple[str, float, str], list[RunResult]]],
) -> tuple[bool, list[str]]:
    """The decision rule for the head start, over every seed run: (on by default?,
    plain lines saying why).

    On by default only if both hold, for every seed and both kinds of student:
    - harmless: with no true transfer, head start on costs nothing measurable (no
      fewer finished, no lower knowledge at any checkpoint beyond a 0.01 tie);
    - helps: with true transfer, it costs nothing and is better on at least one
      measure (more finished, higher knowledge, or less over-practice).
    Otherwise it stays available but off by default, the safer choice."""
    lines: list[str] = []
    harmless = helps = True
    chance_gains = False  # better with no true transfer: that can only be chance
    for seed, results in results_by_seed.items():
        groups = list(dict.fromkeys((kind, transfer) for kind, transfer, _ in results))
        for kind, transfer in groups:
            off, on = results[(kind, transfer, "off")], results[(kind, transfer, "on")]
            costs, gains = _costs(off, on), _gains(off, on)
            where = f"Seed {seed}, {kind} students, true transfer {transfer}"
            lines.append(f"  {where}: {_both_ways(costs, gains)}")
            if transfer == 0:
                harmless = harmless and not costs
                chance_gains = chance_gains or bool(gains)
            else:
                helps = helps and not costs and bool(gains)
    if harmless and helps:
        lines.append(
            "Verdict: head start helps when abilities carry over and costs nothing when "
            "they don't, so the rule allows it on by default."
        )
        return True, lines
    why = []
    if not helps:
        why.append("it does not clearly help when abilities carry over")
    if not harmless:
        why.append("it does worse on some measure when they don't")
    lines.append(f"Verdict: keep head start available but OFF by default: {' and '.join(why)}.")
    if chance_gains and not harmless:
        # With no true transfer, on and off differ only by chance, and here they
        # differed both ways: differences this size are noise, not an effect.
        lines.append(
            "  With no true transfer, head start on did both better and worse than off, "
            "which can only be chance: at this many students, no effect of head start "
            "can be told apart from chance."
        )
    return False, lines


def _both_ways(costs: list[str], gains: list[str]) -> str:
    """One rule line's finding: every cost and every gain, so neither hides the other."""
    found = []
    if costs:
        found.append(f"costs: {'; '.join(costs)}")
    if gains:
        found.append(f"gains: {'; '.join(gains)}")
    return " | ".join(found) + "." if found else "no measurable difference."


# Fixed scenarios. Printed, not pass/fail, because the next-problem rules are still
# changing; they show what the engine does in two cases reviewers worried about.


@dataclass
class ScenarioResult:
    """What the engine picked for a scripted student over a number of batches."""

    first_picks: list[str]  # the first problem of each batch
    first_targeted: dict[str, int]  # skill id -> the pick number when first targeted
    never_targeted: list[str]  # skills never targeted (not counting an every-problem skill)
    longest_same_first_pick: int


def run_scenario(
    course: Course, wrong_skills: set[str], rounds: int, start: datetime | None = None
) -> ScenarioResult:
    """A scripted student (always right except on `wrong_skills`) does `rounds` engine
    batches. Records which skill each pick targeted."""
    all_picks: list[Pick] = []

    def recording_policy(course_seen, state, history, now):
        picks = next_problems(course_seen, state, history, now)
        all_picks.extend(picks)
        return [pick.problem_id for pick in picks]

    student = ScriptedStudent(course, wrong_skills)
    run = run_student(
        course, student, recording_policy, math.inf, start or DEFAULT_START, max_batches=rounds
    )
    first_targeted: dict[str, int] = {}
    for number, pick in enumerate(all_picks, start=1):
        first_targeted.setdefault(pick.target_skill, number)
    general = general_skills(course)
    never = [s.id for s in course.skills if s.id not in first_targeted and s.id not in general]
    first_picks = [batch[0] for batch in run.batches]
    return ScenarioResult(first_picks, first_targeted, never, _longest_run(first_picks))


def format_scenarios(course: Course, rounds: int) -> str:
    """The two scenarios as plain text."""
    names = {skill.id: skill.name for skill in course.skills}
    lines = [f"Scenario: a student who gets every step right ({rounds} batches)"]
    right = run_scenario(course, set(), rounds)
    for skill_id, number in sorted(right.first_targeted.items(), key=lambda item: item[1]):
        lines.append(f"  pick {number:>3}: first targets {names[skill_id]}")
    if right.never_targeted:
        lines.append("  never targeted: " + ", ".join(names[s] for s in right.never_targeted))
    lines.append("")
    lines.append(f"Scenario: a student who always gets one skill wrong ({rounds} batches)")
    lines.append(f"  {'Skill always wrong':<32}{'Same first pick':>16}{'Never targeted':>16}")
    general = general_skills(course)
    for skill in course.skills:
        if skill.id in general:
            continue
        wrong = run_scenario(course, {skill.id}, rounds)
        lines.append(
            f"  {skill.name[:31]:<32}{wrong.longest_same_first_pick:>16}"
            f"{len(wrong.never_targeted):>16}"
        )
    lines.append("  (Same first pick: the longest run of batches that begin with one problem.)")
    return "\n".join(lines)


# The command.

DEFAULT_START = datetime.fromisoformat("2026-01-05T16:00:00+00:00")
DEFAULT_COURSE = (
    Path(__file__).resolve().parents[2] / "data" / "ap-physics-c-energy-momentum" / "course.json"
)
SCENARIO_ROUNDS = 40


def main(argv: list[str] | None = None) -> None:
    """Print the comparison and the scenarios."""
    parser = argparse.ArgumentParser(description="Compare the engine with simpler orders.")
    parser.add_argument("--students", type=int, default=50, help="students of each kind")
    parser.add_argument("--seed", type=int, default=1, help="the same seed repeats a run")
    parser.add_argument("--max-steps", type=int, default=600, help="steps per student")
    parser.add_argument("--course", default=str(DEFAULT_COURSE), help="a course.json file")
    parser.add_argument(
        "--types",
        choices=["default", "all"],
        default="default",
        help="default: the two usual kinds of student; all: also the step T10 kinds",
    )
    parser.add_argument(
        "--transfer",
        action="store_true",
        help="run the transfer test of the head start (step T11f) instead",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="with --transfer or --ideas: one or more seeds, judged together",
    )
    parser.add_argument(
        "--ideas",
        nargs="+",
        choices=[idea.name for idea in fields(EngineIdeas)],
        metavar="IDEA",
        help="test trial ideas for the engine (step T13) instead, each one off and on for the "
        f"same students of every kind: {', '.join(idea.name for idea in fields(EngineIdeas))}",
    )
    parser.add_argument(
        "--together", action="store_true", help="with --ideas: turn them all on at once"
    )
    parser.add_argument(
        "--lessons",
        action="store_true",
        help="with --ideas: practice one problem at a time, lesson by lesson, as on the page",
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        help="with --ideas: allow the seeds kept for the final check",
    )
    parser.add_argument(
        "--processes",
        type=int,
        help="with --ideas: how many processes to use at once (3 if not given)",
    )
    args = parser.parse_args(argv)
    if args.seeds and not (args.transfer or args.ideas):
        parser.error("--seeds works only with --transfer or --ideas; use --seed otherwise")
    if args.ideas and args.transfer:
        parser.error("--ideas and --transfer are two different tests; run one at a time")
    only_ideas = args.together or args.lessons or args.held_out or args.processes is not None
    if only_ideas and not args.ideas:
        parser.error("--together, --lessons, --held-out and --processes work only with --ideas")
    if args.processes is not None and args.processes < 1:
        parser.error("--processes must be at least 1")
    if args.students < 1 or args.max_steps < 1:
        parser.error("--students and --max-steps must be at least 1")
    if args.students > MAX_STUDENTS:
        parser.error(f"--students must be at most {MAX_STUDENTS:,}")
    if args.ideas:
        # Imported here because idea_trials imports this file.
        from practice_engine import idea_trials

        seeds = list(dict.fromkeys(args.seeds or [args.seed]))  # each seed once
        kept_back = idea_trials.held_out(seeds)
        if kept_back and not args.held_out:
            parser.error(
                f"seeds {kept_back} are kept for the final check of a finished idea; "
                "add --held-out only for that"
            )
        idea_trials.run_command(
            load_course(args.course),
            args.ideas,
            args.together,
            args.students,
            seeds,
            args.max_steps,
            args.processes or idea_trials.PROCESSES,
            idea_trials.LESSONS if args.lessons else idea_trials.BATCHES,
        )
        return
    course = load_course(args.course)
    if args.transfer:
        _main_transfer(course, args.students, args.seeds or [args.seed], args.max_steps)
        return
    print(f"Course {course.id}: {len(course.skills)} skills, {len(course.problems)} problems.")
    print(
        f"Each student answers up to {args.max_steps} steps, first tries only, no hints, "
        f"{PROBLEMS_PER_DAY} problems a day. Seed {args.seed}."
    )
    print("Finished: every skill truly known at the same time. Over-practice: share of")
    print("steps, before finishing, spent on a skill the student already knew.")
    print("Known @N: average true knowledge after N steps (only students who got that far).")
    print(f"Started in {NEW_SKILL_WINDOW}: skills begun in the first {NEW_SKILL_WINDOW} problems,")
    print("out of the skills that are not general.")
    print("Repeats <24h: each simulated day starts at the same clock time, so yesterday's")
    print("problems are just under 24 hours old and the engine's 24-hour rule still blocks them.")
    types = STUDENT_TYPES
    if args.types == "all":
        types = ALL_STUDENT_TYPES
        print(f"Impatient students quit for good after {IMPATIENT.patience} wrong first tries")
        print("in a row in one day. A student who quit counts in Known @N with what they knew")
        print("when they quit.")
        print("A student who quits before knowing every skill does not count as finished.")
    print()
    results = compare(course, args.students, args.seed, args.max_steps, types=types)
    print(format_report(course, results))
    if args.types == "all":
        print(format_summary(results))
        print()
    print(format_scenarios(course, SCENARIO_ROUNDS))


def _main_transfer(course: Course, students: int, seeds: list[int], max_steps: int) -> None:
    """Print the transfer test for each seed, then the verdict over all of them."""
    print(f"Course {course.id}: {len(course.skills)} skills, {len(course.problems)} problems.")
    print(
        f"Transfer test of the head start (T11f): the engine with head start off and on. "
        f"Up to {max_steps} steps per student."
    )
    print(
        f"Each student arrives with ability strengths from {ABILITY_STRENGTH[0]} to "
        f"{ABILITY_STRENGTH[1]}; the engine reads them with noise {ABILITY_READ_NOISE}."
    )
    print(
        "True transfer: how much of that strength truly carries into a skill here (0: none at all)."
    )
    print("Finished, Known @N and Over-practice mean the same as in the usual report.")
    print()
    by_seed = {}
    for seed in seeds:
        print(f"Seed {seed}")
        by_seed[seed] = compare_transfer(course, students, seed, max_steps)
        print(format_transfer_report(by_seed[seed]))
    _, lines = transfer_verdict(by_seed)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
