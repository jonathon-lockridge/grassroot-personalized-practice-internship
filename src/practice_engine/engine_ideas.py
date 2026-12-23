"""The switches for ideas that could make the engine better (step T13).

Step T10's simulated student types showed where the engine loses. Each switch below is
one idea for fixing that. An idea is tried in the simulation first:

    python -m practice_engine.simulate --ideas notice_fast_learner --students 200 --seeds 1 7 11

(add --lessons to practice as the page does) and stays off unless it passes the fixed
rule in idea_trials.py both ways, on seeds nobody looked at while building it (an idea that
changes only one way is judged on that way, and must change nothing in the other). With
every switch off the engine picks exactly what it picked before the switches existed.

The engine never knows what kind of student it has. An idea may use only what the
engine already sees: the student's answers and the course.

Where each idea's code is:

- notice_fast_learner: selection.py, ready_number, with mastery.py, learns_fast (the
  numbers are at READY_MASTERY_FAST in selection.py). It passed the rule on new students,
  but it is still off: the gain is about 1 step in batches and next to nothing lesson by
  lesson, as on the page, where only about 3 in 100 fast learners get different problems.
  Turning it on changes PRD decision 4, so that waits for me (2026-12-22).

- take_turns: selection.py, next_problem (step T14). In every 4 problems: a missed skill,
  the lesson, a missed skill, then a review from an earlier lesson if one is due (if not,
  the lesson again); the weakest missed skill first. For a student: "You take turns:
  something you missed, your lesson, something you missed, then a review or your lesson."
  It passed the rule lesson by lesson, on seeds 1, 7 and 11 and then once on new students
  (201 to 206): usual learning-curve students know 0.849 after 300 steps instead of 0.758
  (better by 0.086 to 0.096). It is off because it changes PRD decisions 11 and 13, so it
  waits for me (2026-12-22).

Tried for T14 and taken out on 2026-12-22. The problem: one at a time, a follow-up always
goes first, newest miss first, so 99 of 100 problems are follow-ups and usual
learning-curve students know 0.757 after 300 steps (0.877 with batches of 3). All of this is
lesson by lesson, seeds 1, 7 and 11, usual learning-curve students, and the measure that
decides, Known @300, was named before the first run:

- take_turns (kept): 0.849. Both halves matter: the same turns with the newest miss first
  reach only 0.754.
- What it gains depends on the pace. After 300 steps the gain holds at 6, 10 and 15 problems a
  day (0.092, 0.085, 0.075). Finishing everything within 600 steps does not: from 0.3 to 50
  in 100 at 6 a day, 28 to 33 at 10, but 35 down to 29 at 15. The trial uses 6 a day.
- What it costs: a student meets a skill they just missed again in the very next problem 21
  times in 100, not 56, and within 3 problems 60 times, not 71. Practice is still not mostly
  on the lesson: 47 in 100 problems aim at it (12 today). About 8 in 100 are reviews from an
  earlier lesson, not the 1 in 4 of PRD decision 13.
- Its reviews could first be on skills no lesson had taught yet, about 1 in 5 of those turns.
  A review of the code found it. Now they never are, and the result is the same (0.850
  before).
- At most 2 follow-ups in every 3 problems, newest miss first: passes too, 0.819, 56 in 100
  finish. Simpler, and the next best.
- Never the same missed skill twice in a row while another is waiting: 0.813, but fast
  learners know less after 100 steps, and students still almost never finish (0.6 in 100).
- Weakest missed skill first and every 4th problem a review: the most known, 0.879, but
  nobody finishes: the last lesson is never reached. Experienced students finish 15 in 100
  less often. An earlier check found 97 in 100 finishing with this rule. That needed a
  missed "choose the principle" step to jump the queue and start a brand-new skill that
  no lesson had taught.
- Which skills a follow-up may aim at matters more than any of the four. Today 53 in 100
  problems aim at a skill the open lesson and those before it have not taught (the
  student met it inside a problem and missed it). With take_turns it is 34, but only because
  there are fewer follow-ups: of the follow-ups alone it is 64 in 100, up from 53. Allowing
  only taught skills made every rule fail (take_turns 0.685). Allowing also what they build
  on (lesson 2.1 needs momentum, taught in 4.1) gave take_turns 0.783, but 0.014 less known
  after 100 steps, just past the tolerance. So a skill already answered may come back too.
  In between, not put through the full trial: taught skills and what they build on first, the
  others only after them. That gave 0.788 (300 students), with 12 in 100 problems on untaught
  skills and 62 in 100 on the lesson. The simulated students learn a skill no lesson has
  taught as easily as any other, so they cannot say what is best for real ones.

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

    # One problem at a time (step T14): take turns between missed skills, the lesson and
    # reviews, instead of always giving a follow-up first. Changes only next_problem.
    take_turns: bool = False


# What the engine uses when nobody says otherwise, so what students get. An idea that
# passes its trial, and that I say yes to, is turned on here, in one place.
LIVE_IDEAS = EngineIdeas()
