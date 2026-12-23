"""The switches for ideas that could make the engine better (step T13).

Step T10's simulated student types showed where the engine loses. Each switch below is
one idea for fixing that. An idea is tried in the simulation first:

    python -m practice_engine.simulate --ideas notice_fast_learner --students 200 --seeds 1 7 11

(add --lessons to practice as the page does) and stays off unless it passes the fixed
rule in idea_trials.py both ways, on seeds nobody looked at while building it. With every
switch off the engine picks exactly what it picked before the switches existed.

The engine never knows what kind of student it has. An idea may use only what the
engine already sees: the student's answers and the course.

Where each idea's code is:

- notice_fast_learner: selection.py, ready_number, with mastery.py, learns_fast (the
  numbers are at READY_MASTERY_FAST in selection.py). It passed the rule on new students,
  but it is still off: the gain is about 1 step in batches and next to nothing lesson by
  lesson, as on the page, where only about 3 in 100 fast learners get different problems.
  Turning it on changes PRD decision 4, so that waits for me (2026-12-22).

Being tried for step T14 (2026-12-22): which problem comes next, one at a time. On the
page a follow-up always goes first, newest miss first, and a miss takes days to clear, so
in the simulation about 98 of 100 problems are follow-ups, reviews almost never come, and
students know less after 300 steps than with batches of 3 (0.75 against 0.87). Four
rules, written down here before any of them was run, each with the one line a student
could be told:

1. two_follow_ups_in_three: "After two problems on what you missed, the next one is for
   your lesson."
2. no_missed_skill_twice: "If you missed several skills, you never get the same one twice
   in a row."
3. weakest_and_reviews: "What you missed comes back, your shakiest skill first, and every
   fourth problem is a review."
4. take_turns: "You take turns: something you missed, your lesson, something you missed, a
   review."

All four also leave out a skill that no lesson has taught yet, which today can come back
as a follow-up. The problems are counted from the saved answers, so nothing else is
stored. How the pick is made, also written down first: usual learning-curve students,
lesson by lesson, Known @300, on seeds 1, 7 and 11. The highest wins, if no learning-curve
kind has a main measure worse with its whole interval past the tolerance
(idea_trials.py). Within 0.01 is a tie, and then the one with more students finished wins.

Tried and taken out on 2026-12-22, on seeds 1, 7 and 11, so nobody repeats them without
a new reason:

- One more right answer before "mastered" (a number of 0.98 and 4 in a row) for students
  who guess. Three signs of guessing were tried: a step in the last 3 that is easier to
  guess than a typed answer, right answers on this skill followed by a miss, and the same
  over all skills. None helped guessing students. They also slip a lot, so they already
  spend many steps on skills they know. The simulated students guess equally well on
  every kind of step, so real answers could still say otherwise about the first sign.
- Shorter review gaps for students who forget fast, by the share of later checks missed,
  by the odds that they forget, and by the last 8 checks. None helped quick forgetters.
  More reviews are already due than a batch has room for, so shorter gaps barely add any.
  How much room reviews get in a batch is the thing to try next.
- An easy win for a student about to give up: after 3 wrong first tries in a row, the
  problem most likely to give a right answer in its first 3 steps. It seemed to save
  impatient students 2 steps, but only because it could bring back the very problem they
  had just missed, ahead of a new one, which PRD decision 11 forbids and which simulated
  students, who remember no problems, do not mind. Kept behind that rule, it did nothing
  (0.7 steps, -1.1 to 2.5; quitting 0.5 in 100 lower, -0.4 to 1.4). Making the first 20
  steps easier, in two ways, did not lower quitting either. Most quits come in the
  starting check, before the engine knows anything, so that is the place to look next.

How to read this file: see the note at the top of models.py. `frozen=True` means a
record cannot be changed once it is made, so no part of the engine can flip a switch.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineIdeas:
    """Which trial ideas are on. All off is the engine as it was before step T13."""

    # A student who gets new skills right after a try or two: move on to the skills that
    # build on them a little sooner.
    notice_fast_learner: bool = False

    # Step T14, one at a time (selection.next_problem only). Try one of these alone.
    # At most 2 of every 3 problems are follow-ups; the third is for the lesson.
    two_follow_ups_in_three: bool = False
    # A missed skill that was in the problem just done waits while another one is waiting.
    no_missed_skill_twice: bool = False
    # The weakest missed skill first, and every 4th problem a review from another lesson.
    weakest_and_reviews: bool = False
    # Turns, 4 problems round: missed skill, lesson, missed skill, review. Weakest first.
    take_turns: bool = False


# What the engine uses when nobody says otherwise, so what students get. An idea that
# passes its trial, and that I say yes to, is turned on here, in one place.
LIVE_IDEAS = EngineIdeas()
