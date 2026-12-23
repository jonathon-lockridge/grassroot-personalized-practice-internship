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


# What the engine uses when nobody says otherwise, so what students get. An idea that
# passes its trial, and that I say yes to, is turned on here, in one place.
LIVE_IDEAS = EngineIdeas()
