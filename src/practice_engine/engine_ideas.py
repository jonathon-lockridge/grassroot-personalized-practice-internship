"""The switches for ideas that could make the engine better (step T13).

Step T10's simulated student types showed where the engine loses. Each switch below is
one idea for fixing that. An idea is tried in the simulation first:

    python -m practice_engine.simulate --ideas easy_wins_first --students 200 --seeds 1 7 11

and stays off unless it passes the fixed rule in idea_trials.py. With every switch off
the engine picks exactly what it picked before the switches existed.

The engine never knows what kind of student it has. An idea may use only what the
engine already sees: the student's answers and the course.

Where each idea's code is:

- notice_fast_learner: selection.py, ready_number, with mastery.py, learns_fast
- easy_wins_first: selection.py, _easy_win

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
    # After 3 wrong first tries in a row, a problem likely to give a right answer soon.
    easy_wins_first: bool = False


# What the engine uses when nobody says otherwise, so what students get. An idea that
# passes its trial is turned on here, in one place.
LIVE_IDEAS = EngineIdeas()
