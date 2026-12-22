"""The switches for ideas that could make the engine better (step T13).

Step T10's simulated student types showed where the engine loses. Each switch below is
one idea for fixing that. An idea is tried in the simulation first:

    python -m practice_engine.simulate --ideas easy_wins_first --students 200 --seeds 1 7 11

and stays off unless it passes the fixed rule in idea_trials.py. With every switch off
the engine picks exactly what it picked before the switches existed.

The engine never knows what kind of student it has. An idea may use only what the
engine already sees: the student's answers and the course.

Each idea has one function of its own. One that is not written yet gives today's rule
back:

- notice_fast_learner (written): selection.py, ready_number, with mastery.py, learns_fast
- extra_check_when_guessable: mastery.py, _guessable_bar
- shorter_reviews_when_forgetful: selection.py, _Selector._forgetful_review_days
- easy_wins_first: selection.py, _easy_win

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
    # Ask for more right answers before "mastered" when the steps are easy to guess.
    extra_check_when_guessable: bool = False
    # Shorter review gaps for a student who forgets mastered skills.
    shorter_reviews_when_forgetful: bool = False
    # After 3 wrong first tries in a row, a problem likely to give a right answer soon.
    easy_wins_first: bool = False


# What the engine uses when nobody says otherwise, so what students get. An idea that
# passes its trial is turned on here, in one place.
LIVE_IDEAS = EngineIdeas()
