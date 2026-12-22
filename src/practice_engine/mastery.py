"""Update a student's mastery after each step they answer (PRD decision 3).

The method is Bayesian Knowledge Tracing, a standard one. For each skill the engine
keeps one number from 0 to 1: how likely it thinks the student knows that skill.
After every step it does two things:

1. Ask "given this right or wrong answer, how likely is it now that they know it?"
   A right answer makes knowing more likely, unless it was easy to guess. A wrong
   answer makes it less likely, unless people who know it often slip anyway.
2. Allow for learning: doing the step may itself have taught them the skill.

Only a step's first try counts (research report, change 1): a second try says little
about what the student knew. A right first try made after reading a hint counts as
half a right answer (decided 2026-11-20): the student did some of the work, but not
alone. A wrong first try after a hint is an ordinary wrong answer.

Six main helpers:

- new_mastery_state(course, nickname, starts): a new student's state, every skill at
  the starting value, or at its head start if `starts` gives one.
- update_mastery(state, answer, course): the state after one step answer. It gives
  back a new state and leaves the one passed in as it was.
- is_mastered(state, history, skill_id, course): True when a skill counts as
  mastered: a high number and a short streak of right first tries with no hint.
- chance_correct(state, step): how likely the student is to get a step right on the
  first try, for the next-problem rules.
- ability_mastery(nickname, answered): the student's number for each ability (PRD
  decision 19), from their answers in every course. Abilities use the same method
  and the same fixed numbers as skills (decided 2026-12-21).
- head_start_for(course, nickname, other_answered, history): each skill's raised
  starting number in this course, from the student's abilities in other courses
  (T11f). The server uses it only when its HEAD_START setting is on.

And small shared ones, also used by selection.py and storage.py so the engine has
one version of each:

- updated_number(before, step, answer): one skill's or ability's number after one
  answer; the method itself, shared by update_mastery and ability_mastery.
- has_mastery_streak(first_tries, needed): the streak half of is_mastered, for a list
  of one skill's first tries that the caller already has.
- mastery_bar(skill_tries, steps, ideas): the number and the streak that
  count as mastered, usually MASTERED and MASTERY_STREAK; a trial idea (T13,
  engine_ideas.py) may move them.
- learns_fast(first_tries, steps): True once the student's answers show that they pick
  up new skills quickly (T13; used only when that trial idea is on).
- counts_as_right(answer): right with no hint. right_after_hint(answer): right, but
  after a hint.
- find_step(course, problem_id, step_position): one step, or a plain ValueError.
- step_table(course): a look-up table (problem id, step position) -> step, built once
  so a long history does not search the whole course for every answer.
- skill_abilities(course) and head_start(course, abilities): the abilities each
  skill's steps name, and the head start a set of ability numbers gives (also used
  by simulate.py's transfer test).

Nothing here knows about algebra or physics, or which courses there are, and nothing
here touches the web server or stored data.
"""

import math
from collections import Counter
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import NamedTuple

from practice_engine.engine_ideas import LIVE_IDEAS, EngineIdeas
from practice_engine.models import Course, MasteryState, Step, StepAnswer

# The fixed numbers behind the method. They are set by hand, not learned from data
# (PRD decision 3); T6's simulated students are where we test them. They were chosen
# so that, from the start, 4 to 6 right first tries in a row are needed to reach
# MASTERED, for every kind of step (research report, change 2).

# How likely we think a new student already knows a skill before any answer.
START_MASTERY = 0.1
# The chance that doing one step teaches the skill to a student who did not know it.
# Kept low so a few lucky steps cannot carry a student to "mastered". (At 0.1, the
# report's suggestion, a wrong first answer on a choice step would not lower a new
# student's number at all, so it is 0.05; T6 can tune it.)
LEARN_CHANCE = 0.05
# The chance that a student who knows the skill still answers wrong (a slip, such as
# a typo or a dropped minus sign).
SLIP_CHANCE = 0.15

# The chance that a student who does not know the skill still answers right (a guess).
# It depends on how the step is answered:
# - number or expression: typing the exact number or formula by pure luck is rare, but
#   a student can still get there without the skill (working back from a remembered
#   answer, a half-right method that lands close enough, help from a classmate), so it
#   gets the lowest value allowed.
MIN_GUESS_CHANCE = 0.2
# - choice: 1 divided by the number of options, and
# - order: 1 divided by the number of possible orders (3 items: 1 in 6),
# but never below MIN_GUESS_CHANCE and never above this cap. So a 3-option choice
# (1 in 3) is lowered to 0.3, and a 2-option choice (1 in 2) is too; without the cap,
# a right answer on it would say almost nothing. Guess and
# slip must both stay below 0.5, or the method stops making sense.
MAX_GUESS_CHANCE = 0.3

# A wrong step answered faster than this looks like a guess, not a real attempt
# (PRD "Unusual cases"), so it moves mastery less.
FAST_ANSWER_SECONDS = 3
# The share of the usual change applied for such a fast wrong step: half.
FAST_WRONG_WEIGHT = 0.5

# A right first try made after reading a hint keeps this share of the change a right
# answer with no hint would make: half. So it raises mastery, but less.
HINT_CREDIT = 0.5

# A skill is mastered when its number is at least MASTERED ...
MASTERED = 0.95
# ... and the last MASTERY_STREAK first tries on it were right with no hint, a guard
# in case the numbers above are off (research report, change 2). A right first try
# after a hint is left out of the streak: it neither adds to it nor breaks it.
MASTERY_STREAK = 3

# Noticing a fast learner (T13, trial idea notice_fast_learner, see learns_fast). Set
# before the first trial run and not changed since.
# How fast a student learns shows in a skill's early tries: its 2nd to 6th first tries.
# The 1st shows what they knew before; after the 6th most students know it anyway.
EARLY_TRIES = (2, 6)
# The student's first this many early tries, over all skills, decide it once and for all.
EARLY_TRIES_NEEDED = 30
# A fast learner knew at least this share of them, with what luck gives taken off.
FAST_LEARNER_SHARE = 0.7

# Head start (T11f, PRD decision 19). In a new course, a skill the student has not
# tried yet may start a little above START_MASTERY when the abilities its steps name
# are strong in the student's OTHER courses. Kept small on purpose: studies find that
# skills carry over between subjects much less than people expect, because doing
# them well depends on knowing the subject (near versus far transfer).
# The share of how far the abilities are above START_MASTERY that is added to the
# start: abilities at 0.9 give 0.1 + 0.15 x 0.8 = 0.22, which the cap below lowers.
HEAD_START_SHARE = 0.15
# The highest a head start can go. From 0.2, one right first try gives at most 0.54,
# still under the 0.6 at which the page says "Almost there" (page.js, ALMOST), so a
# student is never told they are almost there after a single step in a new course.
# (0.3 would give 0.66.) From 0.2, a skill reaches MASTERED after 3 right number steps
# instead of 4: about one step saved per skill. "Mastered" still needs the streak of
# MASTERY_STREAK right first tries in this course. (decided 2026-12-21)
HEAD_START_MAX = 0.2


def new_mastery_state(
    course: Course, nickname: str, starts: Mapping[str, float] | None = None
) -> MasteryState:
    """A new student's state: one entry per skill of the course, at START_MASTERY.

    `starts` (head start, T11f) is skill id -> a raised starting number, for some
    skills; those begin there instead, and the state keeps `starts` so a replay of
    the answers (selection.py) begins from the same numbers. None or empty gives
    exactly the usual state.
    """
    starts = dict(starts or {})
    return MasteryState(
        nickname=nickname,
        course_id=course.id,
        mastery={skill.id: starts.get(skill.id, START_MASTERY) for skill in course.skills},
        starts=starts,
    )


def update_mastery(
    state: MasteryState, answer: StepAnswer, course: Course, ideas: EngineIdeas = LIVE_IDEAS
) -> MasteryState:
    """The student's state after one step answer.

    Stops with a plain message (a ValueError) if the state is for a different course,
    the answer names a problem or step the course does not have, belongs to a
    different student than the state, or if the state has no usable number (0 to 1)
    for the step's skill.
    The state passed in is not changed; a new one is given back.

    Only a first try (attempt 1) changes mastery; any later try gives back an equal
    copy. A right first try made after reading a hint keeps only HINT_CREDIT (half)
    of the rise a right answer with no hint would give; a wrong one after a hint is
    an ordinary wrong answer. `ideas` is the trial ideas that are on (T13).
    """
    _check_course(state, course)
    if answer.nickname != state.nickname:
        raise ValueError(
            f"This answer is from '{answer.nickname}', but the mastery state is "
            f"for '{state.nickname}'."
        )
    step = find_step(course, answer.problem_id, answer.step_position)
    before = state.mastery.get(step.skill)
    # A missing skill or an impossible number means the state and the course do not
    # match; say so instead of guessing. (`not 0 <= before <= 1` also catches "nan",
    # a broken number that is neither above nor below anything.)
    if before is None or not 0 <= before <= 1:
        raise ValueError(
            f"The mastery state for '{state.nickname}' has no number from 0 to 1 for "
            f"skill '{step.skill}'."
        )
    if answer.attempt > 1:
        # A second or later try: the student has already seen they were wrong, so
        # this try says little about what they knew. Leave mastery as it was.
        return state.model_copy(deep=True)

    # Copy the table, then change only this skill, so the state passed in stays as it was.
    mastery = dict(state.mastery)
    mastery[step.skill] = updated_number(before, step, answer, ideas)
    return MasteryState(
        nickname=state.nickname,
        course_id=state.course_id,
        mastery=mastery,
        starts=dict(state.starts),  # the head start, if any, goes along unchanged
    )


def updated_number(
    before: float, step: Step, answer: StepAnswer, ideas: EngineIdeas = LIVE_IDEAS
) -> float:
    """One skill's or ability's number (0 to 1) after one answer to `step`.

    This is the method itself, used by update_mastery for skills and by
    ability_mastery for abilities, so both follow the same rules. Only a first try
    (attempt 1) changes the number; a later try gives `before` back unchanged.
    `ideas` is the trial ideas that are on (T13); none of them changes the number yet.
    """
    if answer.attempt > 1:
        return before

    guess = _guess_chance(step)
    right = answer.correct  # a hinted right answer is worked out as right, then halved below

    # Part 1: Bayes' rule. Of all the ways this answer could have happened, which
    # share comes from a student who knows the skill?
    if right:
        # Knows it and did not slip, versus does not know it and guessed.
        knows = before * (1 - SLIP_CHANCE)
        does_not_know = (1 - before) * guess
    else:
        # Knows it but slipped, versus does not know it and did not guess.
        knows = before * SLIP_CHANCE
        does_not_know = (1 - before) * (1 - guess)
    after_answer = knows / (knows + does_not_know)

    # Part 2: learning. A student who did not know it may have learned it on this step.
    after = after_answer + (1 - after_answer) * LEARN_CHANCE

    # A really wrong answer given very fast looks like a guess: keep only part of the
    # change from `before`. A hinted answer is not a fast guess, so it is left out.
    wrong_without_hint = not answer.correct and answer.hints_used == 0
    if wrong_without_hint and answer.seconds < FAST_ANSWER_SECONDS:
        after = before + (after - before) * FAST_WRONG_WEIGHT

    # A right answer after a hint is partial credit: keep only part of the rise.
    if right_after_hint(answer):
        after = before + (after - before) * HINT_CREDIT

    if not right:
        # The learning part (Part 2) can lift a low number above where it started,
        # because different step kinds settle at different lowest values. A wrong
        # answer must never raise mastery, so keep the lower of the two.
        after = min(after, before)

    # Keep the number between 0 and 1, in case rounding in the arithmetic nudged it out.
    return min(1.0, max(0.0, after))


def is_mastered(
    state: MasteryState,
    history: list[StepAnswer],
    skill_id: str,
    course: Course,
    ideas: EngineIdeas = LIVE_IDEAS,
) -> bool:
    """True if the student counts as having mastered `skill_id`.

    Both must hold: the skill's number is at least MASTERED, and the student's last
    MASTERY_STREAK first tries on steps of that skill were right with no hint. A right
    first try after a hint is skipped: it neither counts toward the streak nor breaks
    it (a wrong one after a hint does break it). `history` is the student's step
    answers. Answers by other students, and answers to problems or steps no longer in
    the course (it may have been edited since), are ignored. A skill missing from the
    state counts as new (START_MASTERY). `ideas` is the trial ideas that are on (T13);
    one may ask for a different number or streak (see mastery_bar).
    Stops with a ValueError if the state is for a different course, or if the answer
    times cannot be put in order (some with a time zone and some without).
    """
    _check_course(state, course)
    number = state.mastery.get(skill_id, START_MASTERY)
    # No idea lowers the number asked for, so a low number is answered here, before
    # looking at the history.
    if number < MASTERED:
        return False
    by_time = _oldest_first(history, lambda answer: answer.answered_at)
    steps = step_table(course)
    # The student's first tries on this skill, oldest first. A step no longer in the
    # course gives None, so it is left out.
    skill_tries = [
        answer
        for answer in by_time
        if answer.nickname == state.nickname
        and answer.attempt == 1
        and _skill_in(steps, answer) == skill_id
    ]
    bar = mastery_bar(skill_tries, steps, ideas)
    return number >= bar.number and has_mastery_streak(skill_tries, bar.streak)


class MasteryBar(NamedTuple):
    """What a skill needs before it counts as mastered."""

    number: float  # its number must be at least this
    streak: int  # and this many of its newest first tries right, with no hint


# What every skill needs when no trial idea moves it.
USUAL_BAR = MasteryBar(MASTERED, MASTERY_STREAK)


def mastery_bar(
    skill_tries: list[StepAnswer],
    steps: Mapping[tuple[str, int], Step],
    ideas: EngineIdeas = LIVE_IDEAS,
) -> MasteryBar:
    """What one skill needs to count as mastered, for this student at this moment.

    `skill_tries` is the student's first tries on this skill, oldest first; `steps` is
    step_table(course).
    USUAL_BAR, unless a trial idea (T13) that is on moves it. is_mastered and the rules
    in selection.py both ask here, so the page and the picks always agree.
    """
    bar = USUAL_BAR
    if ideas.extra_check_when_guessable:
        bar = _guessable_bar(bar, skill_tries, steps)
    return bar


# Trial idea notice_fast_learner (T13); selection.py, ready_number, uses it.
def learns_fast(first_tries: list[StepAnswer], steps: Mapping[tuple[str, int], Step]) -> bool:
    """True once the student's answers show that they pick up new skills quickly.

    `first_tries` is their first tries on every skill, oldest first. Only early tries
    count (EARLY_TRIES), and only the first EARLY_TRIES_NEEDED of them: before that many
    it is False, and after that the answer never changes, so the page does not flicker.
    Each right one counts 1 and each other one 0 (a right one after a hint too), on a
    scale where a student who only guesses scores about 0 and one who knows every step,
    but slips now and then, about 1. So on steps that are easier to guess, more of them
    must be right. A step no longer in the course is left out.
    """
    tried: Counter = Counter()  # skill id -> first tries on it so far
    scores = []
    for answer in first_tries:
        step = steps.get((answer.problem_id, answer.step_position))
        if step is None:
            continue
        tried[step.skill] += 1
        if not EARLY_TRIES[0] <= tried[step.skill] <= EARLY_TRIES[1]:
            continue
        luck = _guess_chance(step)
        scores.append((counts_as_right(answer) - luck) / (1 - SLIP_CHANCE - luck))
        if len(scores) == EARLY_TRIES_NEEDED:
            return sum(scores) / len(scores) >= FAST_LEARNER_SHARE
    return False


class AbilityNumber(NamedTuple):
    """One ability's number for a student, as ability_mastery gives it back."""

    mastery: float  # 0 to 1, worked out like a skill's number
    first_tries: int  # how many first tries practiced it
    courses: list[str]  # the ids of the courses it was practiced in, first one first


def ability_mastery(
    nickname: str, answered: list[tuple[StepAnswer, Step, str]]
) -> dict[str, AbilityNumber]:
    """The student's number for each ability they have practiced, in any course.

    `answered` is their answers from every course, each as (the answer, the step it
    answers, the course's id). They are replayed oldest first. Every ability starts
    at START_MASTERY and moves by the same rules as a skill (updated_number): only
    first tries count, a right one after a hint is half credit, and a fast wrong one
    counts for less (decided 2026-12-21). A step that names no ability, and an
    answer by someone else, change nothing. Only abilities with at least one first
    try are given back. Stops with a ValueError if the answer times cannot be put in
    order (some with a time zone and some without).
    """
    numbers: dict[str, AbilityNumber] = {}
    for answer, step, course_id in _oldest_first(answered, lambda item: item[0].answered_at):
        if answer.nickname != nickname or step.ability is None or answer.attempt > 1:
            continue
        mastery, first_tries, courses = numbers.get(step.ability, (START_MASTERY, 0, []))
        if course_id not in courses:
            courses = [*courses, course_id]
        numbers[step.ability] = AbilityNumber(
            updated_number(mastery, step, answer), first_tries + 1, courses
        )
    return numbers


def skill_abilities(course: Course) -> dict[str, Counter]:
    """Skill id -> how many of its steps name each ability (ability id -> count).

    A skill whose steps name no ability gets an empty count. A template problem's
    steps are counted unfilled: their ability is the same in every variant. Only the
    course file's own problems count, not AI-written ones: live writing adds problems
    while students practice, and a new one must never move the start of a skill a
    student already tried (that could take away a "Mastered" with no new answer). So a
    course of only AI-written problems gives no head start. (decided 2026-12-21)
    """
    counts: dict[str, Counter] = {skill.id: Counter() for skill in course.skills}
    for problem in course.problems:
        if problem.generated:
            continue
        for step in problem.steps:
            if step.ability is not None and step.skill in counts:
                counts[step.skill][step.ability] += 1
    return counts


def head_start(course: Course, abilities: Mapping[str, float]) -> dict[str, float]:
    """Skill id -> its raised starting number, from the student's ability numbers.

    `abilities` is ability id -> number (0 to 1), from other courses only. For each
    skill: the average of its steps' ability numbers, each step counted once (an
    ability not in `abilities` counts as START_MASTERY), then
    start = START_MASTERY + HEAD_START_SHARE x (average - START_MASTERY), never above
    HEAD_START_MAX. Only skills that rise are given back: weak abilities never lower
    a start, and a skill whose steps name no ability gets none. (decided 2026-12-21)
    """
    starts = {}
    for skill_id, counts in skill_abilities(course).items():
        rise = HEAD_START_SHARE * ability_lift(counts, abilities)
        if rise > 0:
            starts[skill_id] = min(HEAD_START_MAX, START_MASTERY + rise)
    return starts


def ability_lift(counts: Counter, numbers: Mapping[str, float]) -> float:
    """How far a skill's abilities are above START_MASTERY on average, each step
    counted once (`counts`: ability id -> steps, from skill_abilities). An ability not
    in `numbers` counts as START_MASTERY; the result is never below 0, and is 0 for a
    skill whose steps name no ability. The simulation's true transfer uses this too,
    so the engine and the simulated students weight abilities the same way."""
    steps = sum(counts.values())
    if steps == 0:
        return 0.0
    # The distance above START_MASTERY is added up, so an unpracticed ability adds
    # exactly 0 (no rounding left over from adding up many 0.1s).
    above = sum(n * (numbers.get(a, START_MASTERY) - START_MASTERY) for a, n in counts.items())
    return max(0.0, above / steps)


def head_start_for(
    course: Course,
    nickname: str,
    other_answered: list[tuple[StepAnswer, Step, str]],
    history: list[StepAnswer],
) -> dict[str, float]:
    """Skill id -> its raised starting number in `course`, for this student.

    `other_answered` is their answers in the other courses, as (answer, step, course
    id), the shape ability_mastery takes; anything from `course` itself is left out
    here too, so practice in this course never raises its own starts. `history` is
    their answers in this course. A skill they have not tried here uses every answer
    from the other courses. A skill they have tried uses only the answers from before
    their first try on it here: from then on, ordinary BKT moves it from the start it
    had, and later practice elsewhere does not quietly change it. (decided 2026-12-21)
    """
    elsewhere = [item for item in other_answered if item[2] != course.id]
    steps = step_table(course)
    first_tried: dict[str, datetime] = {}  # skill id -> when it was first tried here
    for answer in _oldest_first(history, lambda answer: answer.answered_at):
        skill_id = _skill_in(steps, answer)
        if answer.nickname == nickname and answer.attempt == 1 and skill_id is not None:
            first_tried.setdefault(skill_id, answer.answered_at)
    # Skills that share a cut-off time share one replay of the abilities.
    by_cutoff: dict[datetime | None, list[str]] = {}
    for skill in course.skills:
        by_cutoff.setdefault(first_tried.get(skill.id), []).append(skill.id)
    starts = {}
    for cutoff, skill_ids in by_cutoff.items():
        used = [item for item in elsewhere if cutoff is None or item[0].answered_at < cutoff]
        numbers = ability_mastery(nickname, used)
        raised = head_start(course, {a: n.mastery for a, n in numbers.items()})
        starts.update({s: raised[s] for s in skill_ids if s in raised})
    return starts


def has_mastery_streak(first_tries: list[StepAnswer], needed: int = MASTERY_STREAK) -> bool:
    """True if the newest `needed` of these first tries were right with no hint.

    `first_tries` is one student's first tries on one skill, oldest first. A right one
    after a hint is skipped: it neither counts toward the streak nor breaks it. This
    is the streak half of is_mastered, for callers that already have the list.
    """
    counted = [answer for answer in first_tries if not right_after_hint(answer)]
    last = counted[-needed:]  # the newest few (all of them if fewer)
    return len(last) == needed and all(counts_as_right(answer) for answer in last)


def chance_correct(state: MasteryState, step: Step, course: Course | None = None) -> float:
    """How likely the student is to get `step` right on the first try, from 0 to 1.

    Either they know the skill and do not slip, or they do not know it and guess:
    mastery x (1 - slip) + (1 - mastery) x guess. A skill missing from the state is
    treated as a new one (START_MASTERY). If `course` is given, it must be the
    state's course, or this stops with a ValueError.
    """
    if course is not None:
        _check_course(state, course)
    mastery = state.mastery.get(step.skill, START_MASTERY)
    return mastery * (1 - SLIP_CHANCE) + (1 - mastery) * _guess_chance(step)


def _oldest_first(items: list, when: Callable) -> list:
    """`items` sorted by the time `when` gives for each, oldest first. Items with the
    same time keep their order. Stops with a plain ValueError if some times have a
    time zone and some do not, since those cannot be put in order."""
    try:
        return sorted(items, key=when)
    except TypeError:
        raise ValueError(
            "The answer times mix ones with a time zone and ones without, so they "
            "cannot be put in order."
        ) from None


def _check_course(state: MasteryState, course: Course) -> None:
    """Stop with a plain message if the state belongs to a different course."""
    if state.course_id != course.id:
        raise ValueError(
            f"The mastery state for '{state.nickname}' is for course '{state.course_id}', "
            f"not '{course.id}'."
        )


def counts_as_right(answer: StepAnswer) -> bool:
    """A step counts as right only if it was answered right without any hint."""
    return answer.correct and answer.hints_used == 0


def right_after_hint(answer: StepAnswer) -> bool:
    """True for a step answered right, but after reading a hint (partial credit)."""
    return answer.correct and answer.hints_used > 0


def find_step(course: Course, problem_id: str, step_position: int) -> Step:
    """The step at `step_position` (counting from 1) of the problem with `problem_id`.

    Stops with a plain message (a ValueError) if the course has no such problem or step.
    """
    for problem in course.problems:
        if problem.id == problem_id:
            if not 1 <= step_position <= len(problem.steps):
                raise ValueError(
                    f"Problem '{problem_id}' has steps 1 to {len(problem.steps)}, "
                    f"so there is no step {step_position}."
                )
            return problem.steps[step_position - 1]  # the list counts from 0
    raise ValueError(f"There is no problem '{problem_id}' in course '{course.id}'.")


def step_table(course: Course) -> dict[tuple[str, int], Step]:
    """Look-up table: (problem id, step position counting from 1) -> that step.

    Build it once and look steps up in it, instead of searching the course each time.
    It is built fresh from the course, so it always matches the course as it is now.
    """
    return {
        (problem.id, position): step
        for problem in course.problems
        for position, step in enumerate(problem.steps, start=1)
    }


def _skill_in(steps: dict[tuple[str, int], Step], answer: StepAnswer) -> str | None:
    """The skill of the step `answer` is for, or None if the table has no such step."""
    step = steps.get((answer.problem_id, answer.step_position))
    return step.skill if step is not None else None


# Trial idea extra_check_when_guessable (T13): its code goes here.
def _guessable_bar(
    bar: MasteryBar, skill_tries: list[StepAnswer], steps: Mapping[tuple[str, int], Step]
) -> MasteryBar:
    """What one skill needs before it counts as mastered, given `bar`, the need so far.
    `skill_tries` is the student's first tries on the skill, oldest first; how easy each
    was to guess is _guess_chance of its step. Not written yet: gives `bar` back."""
    return bar


def _guess_chance(step: Step) -> float:
    """How likely a student who does not know the skill gets this step right by luck."""
    if step.kind == "choice":
        # `or []` treats a missing options line as no options; max(..., 1) avoids
        # dividing by 0 (the course checker rejects such a step anyway).
        options = step.options or []
        chance = 1 / max(len(options), 1)
    elif step.kind == "order":
        # Items can be put in order in 1 x 2 x 3 x ... ways (math.factorial), and
        # only one is right.
        items = step.answer if isinstance(step.answer, list) else []
        chance = 1 / math.factorial(len(items))
    else:
        return MIN_GUESS_CHANCE  # a number or expression step, the kinds left
    # Keep the chance between the lowest and highest values allowed.
    return min(MAX_GUESS_CHANCE, max(MIN_GUESS_CHANCE, chance))
