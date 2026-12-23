"""Every instruction the AI is given, and the shape of each reply (T7).

Kept in one file so the wording can be improved run after run (my mentor, 2026-12-03:
every failure goes back into the prompts and checks), without touching the code that
uses it. Each AI call has a `..._SYSTEM` text (what the AI is for) and a schema (the
shape of JSON its reply must have).

A schema is written for the AI service's strict mode: every object lists all of its
fields as required and allows no others. Strict mode then makes the reply fit the
shape exactly, so the code never has to guess at a half-formed reply.

How to read this file: see models.py.
"""

import functools
from collections.abc import Mapping, Sequence

from practice_engine.abilities import ability_ids, shared_abilities
from practice_engine.models import STEP_KINDS

# The blind re-solve (check b, T7d). The solver sees only what a student sees.
SOLVER_SYSTEM = """\
You are a strong student taking a test. You see a problem made of steps, exactly as a
student sees it. Solve every step, in order, and give your answer to each.

How to answer each kind of step:
- "choice": copy the text of one option exactly, word for word.
- "number": a bare number, with no unit and no words, such as 12.5 or -3. Round as the
  question asks; otherwise give 3 significant figures.
- "order": every item, each copied exactly, in the right order.
- "expression": a formula using only the listed symbols, written with + - * / ^ and
  brackets, and sqrt( ), sin( ), cos( ), ln( ) and so on, such as sqrt(2*g*h).

For each step, put a line or two of working in "work" first, then the answer. Answer
every step, even one you are unsure of. If a step cannot be answered from what is
given, say so in "work" and give your best answer anyway. A problem with a picture
has it shown with it: look at the picture to answer.
"""


# Added when the solver works without the problem's source or picture. It answers every
# step, so it must say which answers are guesses (review, 2026-12-22).
BASIS_RULE = """\
Before each answer, say in "basis" how you got it: "known" if what is given or what you \
know settles it, even by ruling out the other options; "guessed" only if more than one \
answer could still be right without what is not shown. Guess when you must, but never \
call a guess known, or a known answer a guess."""


def solver_schema(basis: bool = False) -> dict:
    """The solver's reply: one entry per step, in order, each with a little working
    and the answer (a text, or a list of texts for an order step). With `basis`, each
    also says, before the answer, whether it is known or guessed (BASIS_RULE)."""
    how = {"basis": {"type": "string", "enum": ["known", "guessed"]}} if basis else {}
    return _strict_object(
        {
            "steps": {
                "type": "array",
                "items": _strict_object(
                    {
                        "work": {"type": "string"},
                        **how,
                        "answer": {
                            "anyOf": [
                                {"type": "string"},
                                {"type": "array", "items": {"type": "string"}},
                            ]
                        },
                    }
                ),
            }
        }
    )


# The quality review (check d, T7e). Each item is one question a strict teacher could
# answer, scored 1 to 5; every item must reach PASS_SCORE in generation_checks.py.
RUBRIC = {
    "clear": (
        "Is every question clear, so a strong student knows exactly what is asked, in "
        "what unit, and in what form to answer?"
    ),
    "one_right_answer": (
        "Does every step have exactly one right answer, the stored one, with no other "
        "option or value a strong student could defend?"
    ),
    "assumptions_stated": (
        "Does the problem state every given and assumption a student needs (such as "
        "negligible friction in physics, or a source's author and date in history), and "
        "say what the goal is?"
    ),
    "right_level": (
        "Is it at the level of the course and this lesson: more than recall or plugging "
        "in, and nothing beyond what this lesson and earlier ones teach?"
    ),
    "skill_fit": (
        "Does each step need the skill it is tagged with, as the hard part of that step, "
        "so getting it right is real evidence of that skill? Is any step only a "
        "substitution or a repeat of an earlier step? Does the ability each step names "
        "fit what the student is doing in that step?"
    ),
    "hints_help": (
        "Does every hint point to the idea or the next move without giving the answer "
        "away, so a stuck student can go on alone?"
    ),
    "why_explains": (
        "Does every explanation say why the answer is right, not only repeat it, and "
        "does each wrong option's feedback say why that option is wrong?"
    ),
    "different": (
        "Is it a different idea from the lesson's other problems listed, not the same "
        "setting or question in other words?"
    ),
    "worth_doing": (
        "Would a strong teacher be glad to assign this: does it make the student think, "
        "not only recall a fact or plug in numbers?"
    ),
}
# Asked as well about a problem built on a picture (decided 2026-12-16): the reviewer
# sees the picture too, and what was read on it.
PICTURE_RUBRIC = {
    # The reviewer once asked to rename a picture, which no rewrite can do (real run,
    # 2026-12-17), so it asks for a new step instead (decided 2026-12-21).
    "picture_needed": (
        "Does every step that uses the picture need it to answer, and does the text agree "
        "with what the picture shows in every version: no number, label or detail that "
        "differs from it, and nothing the picture shows given away in the text or in a "
        "question? What the picture shows counts as given: never ask, here or under "
        "assumptions_stated, for the text to say it. "
        "Does each such step ask the student to reason from what the picture shows, not "
        "only finding a label? The caption (title, maker, date) is fixed and always shown: "
        "it may name the topic, but if someone who knows the lesson and has read the "
        "caption, but never saw the picture, could answer a step that uses the picture, the "
        "writer must change the step (say which one). Judge a step that does not use the "
        "picture by the other questions, and never ask to change the title, the description "
        "or the alt text."
    ),
    # A student who cannot see the picture hears its alt text and its full description
    # (review and real run, 2026-12-16).
    "picture_alt": (
        "Could a student who cannot see the picture, and hears only its alt text and its "
        "full description (what_it_shows), answer every step that uses the picture? If "
        "not, name the step and what it asks that the description does not give: the "
        "writer must change the step, not the description, which is fixed."
    ),
}

# How a reviewer's note starts when the list of abilities has a gap (REVIEW_SYSTEM);
# agent_report.py collects these notes.
NO_ABILITY = "No ability on the list fits"
# The tags are explained since the agent test runs of 2026-12-22: seeing only ids, the
# reviewer said "force_from_potential" did not cover finding an equilibrium, which its
# name says it does, and asked for tags that are on no list ("source interpretation").
# In history its skill_fit notes were mostly right: the steps said the text again. So a
# fitting name must not excuse a shallow step, now that it can see the names.
REVIEW_SYSTEM = """You are a strict, experienced teacher reviewing one practice problem before any
student sees it. The problem is made of steps; for each you see the question, its
skill and ability, the stored answer, the hint shown after a wrong try, the
explanation shown once the step is done, and, for a choice step, the feedback for
each wrong option. A problem whose numbers change from version to version shows one
version, plus the ranges its numbers come from: judge every version, not only the
one shown. In such a problem, every text (questions, hints, explanations) is filled
in from the same numbers, so its numbers change with the version too.
A number answer is accepted within 2% of the exact value. That is on purpose, so a
rounding difference never marks a right answer wrong: do not ask for a tighter one.
A step's skill and ability are ids. You are given the lists they come from: judge a tag
by the full name and meaning there, not by the words of its id. When another tag on the
lists fits a step better, give its id in the note: the writer can only use tags on the
lists. When a step is sound but no ability on the list is true of it, start the note with
"No ability on the list fits step N:", say what the student does in that step, then what
to change in it.
A tag that fits by name is not enough: a step whose answer the problem's text, the source
or an earlier step already says, in the same or other words, is no evidence of its skill,
whatever its tag. Score skill_fit under 4 for it. Judging which part of a source best
supports or weakens a claim is not such a step when the other options are also true to
the source.

Score the problem on each rubric question from 1 to 5:
5 = excellent, 4 = good enough to give to students as it is, 3 = needs a fix,
2 = a serious problem, 1 = wrong or unusable.
Be strict: a wrong answer, a second defensible answer, or a hint that gives the answer
away is a 1 or 2. For every score under 4, write a note that says exactly what to
change, naming the step. Leave a note empty when the score is 4 or 5.
Check every step on every question before you score, and name every step that needs a
change: the writer has few rewrites, so a fault kept for next time can cost the problem.
A problem built on a picture comes with the picture itself: look at it, and judge the
problem against what it really shows.
"""


def review_schema(items: Mapping[str, str] = RUBRIC) -> dict:
    """The reviewer's reply: a note, then a score, for each rubric item (`items`, the
    rubric by default). The notes come first, so the reviewer thinks before it scores."""
    return _strict_object(
        {
            "notes": _strict_object({item: {"type": "string"} for item in items}),
            "scores": _strict_object(
                {item: {"type": "integer", "enum": [1, 2, 3, 4, 5]} for item in items}
            ),
        }
    )


# Ideas first (T7f): many different ideas, then a varied set is chosen.
IDEAS_SYSTEM = """\
You design practice problems for one lesson of a course. Before anything is written,
list many different problem ideas, each in a line or two: the setting, what is asked,
which skills it practices, how hard it is, and what makes it different.

Make the ideas differ from each other in setting, in what is asked, and in form. Draw
on forms such as: a real situation to model; a graph, table or source to read; find
the mistake in a worked solution; "what if this doubled?"; rank or compare cases;
estimate; work backward from a result; two stages joined together; and, in history,
a source's point of view and purpose, what caused something, what changed and what
stayed the same, or how two sources agree and differ. No two ideas may be
the same idea in other words.

In "asks", name what the student must decide, compare, infer or derive. An easy idea
has an easier decision, not none: leave out any idea a student could finish by recalling
a fact, restating what is given, or putting numbers into one formula.

Every idea must practice at least one of this lesson's own skills, and may use only
skills already taught (this lesson's, earlier lessons', and the general ones). Spread
difficulty: 1 easy, 2 medium (exam level), 3 hard (the hardest exam questions). A
student answers each step by picking an option, typing a number, putting items in
order, or typing a formula: an idea must work with those.
"""


def ideas_schema(
    skills: list[str], sources: Sequence[str] = (), pictures: Sequence[str] = ()
) -> dict:
    """The brainstorm's reply: a list of ideas, each naming skills from `skills`, and,
    when the course has sources or pictures, the id of the one it is built around ("" for
    none)."""
    idea = {
        "title": {"type": "string"},
        "setting": {"type": "string"},
        "asks": {"type": "string"},
        "skills": {"type": "array", "items": {"type": "string", "enum": skills}},
        "difficulty": {"type": "integer", "enum": [1, 2, 3]},
        "twist": {"type": "string"},
    }
    if sources:
        idea["source"] = {"type": "string", "enum": ["", *sources]}
    if pictures:
        idea["picture"] = {"type": "string", "enum": ["", *pictures]}
    return _strict_object({"ideas": {"type": "array", "items": _strict_object(idea)}})


CHOOSE_SYSTEM = """\
You choose which practice problem ideas to write for a lesson. Pick the set that is
most varied (different settings, questions and forms) and most worth a student's time,
that together practices every one of the lesson's own skills, and that spreads from
easy to hard. Even the easy one must make the student think: pass over an idea that is
only recall or numbers put into one formula. Give the chosen ideas' titles exactly as
written, best first.
"""


def choose_schema() -> dict:
    """The choice: the chosen ideas' titles, best first."""
    return _strict_object({"titles": {"type": "array", "items": {"type": "string"}}})


# The house rules every written problem follows. Most come from my 3.2 tryout
# (2026-11-29); generation_checks.py checks the ones code can check. Rules 3 and 7 were
# rewritten after the first agent test run (2026-12-22): most rewrites were for steps
# that did not need their skill, and an AI shown only the options picked the right one.
# Rule 7 draws on Haladyna's guidelines for writing test questions.
HOUSE_RULES = """\
House rules for every problem:
1. The problem states every given and assumption a student needs (in physics, such as
   "friction is negligible" or "it starts at rest"; with a source, who made it, when
   and for whom) and ends its text with the goal: "Your goal: ...". The goal names the
   result to find, not the plan for finding it.
2. Exam-level wording: precise, complete sentences, no trick wording.
3. 2 to 9 steps. Each step is one move a strong student would make, in order, and
   practices exactly one skill, named by its id: the skill that is the hard part of
   that step. Join moves a strong student makes at once. At any difficulty, no step is
   only recall, restating, or plugging into a formula already found: the student has
   something to decide, compare, infer or derive. Nothing read before a step gives its
   answer: not an earlier step's question, options, answer or explanation, and not the
   problem's text, which gives the facts to reason from, never the conclusion.
4. You design the steps. Add a "which approach?" step only where choosing the approach
   is the hard part, never by habit.
5. Every hint points to the idea or the next move for its own step (no two steps share
   a hint). It never shows the step's answer: no worked numbers, never the right
   option's text or a telling word that only the right option has, and never the name
   or definition of the idea the answer turns on.
   It says where to look or what to ask yourself, and the student still does the step.
6. Every step has an explanation of why its answer is right, shown once the step is
   done: the reasoning, not only the answer.
7. A choice step has at least 3 options, exactly one of them right, and feedback on
   each wrong one saying why it is wrong. Every option answers the question asked: none
   can be ruled out as off the topic, so only the skill tells them apart. Someone who has
   not learned the skill and sees the options without the question can't tell which is
   right, so none looks silly or careless to them. Each wrong option is what a student
   with one named misconception would answer, or a true or sensible statement about
   another case, cause, person or quantity that a student could confuse with this one;
   true or not, it is clearly a wrong answer to this question. All options are the same
   kind of claim, fit the problem's own text, and are about the same length, detail and
   caution: a reason ("because ...") or a careful word ("could", "while") in every
   option or in none, and no cue words (always, never, only, alone, regardless, exactly)
   in the wrong options alone. When options join two parts (a rule and a prediction, a
   change and its cause), pair a right and a wrong version of each part in all four
   ways, so the student needs both parts; each wrong part is a mistake a student could
   really make, since one that the text plainly shows to be false rules out two options
   at once; a part that is the same in every option tests nothing. No two steps have the
   same right option.
8. A number step's question says the unit to answer in, if there is one. A problem
   with number steps is a template, so a student who meets it again gets new numbers.
9. Use only skills already taught. Practice this lesson's skills most.
10. A problem built around a source: most steps can be answered only by reading it
   (what it says, who made it, for whom and why, how it fits its time); a solver who
   never sees it must get most of them wrong. Reading is not finding a phrase: a step
   asks what the words show or imply (the author's view or purpose, what they reject,
   what they would say about a new case), so the student reasons from them, and its
   wrong options are readings a student could really make. Quote the source only word
   for word, in double quotation marks. Each explanation quotes, word for word, the
   words the answer rests on. An order step orders causes and effects or stages of a
   change, not dates to remember, and not in an order the problem's text or the source
   already tells.
11. A problem built around a picture (a map, diagram, chart, painting, cartoon or
   photo): the page shows it above the problem. Most steps can be answered only by
   looking at it (its labels, numbers, places, shapes or message), so a solver who never
   sees it must get most of them wrong. Reading is not finding a label: a step asks what
   the picture shows or implies (a cause, an effect, a comparison, what would happen in
   a new case), so the student reasons from it, and its wrong options are readings a
   student could really make. To need both the looking and the thinking, point to a part
   by its mark or its place ("the part marked 4", "the figure on the left", "the shaded
   area"), never by its name, and ask something whose answer changes with which part it
   is, such as what happens first if the part marked 4 is blocked. The right answers for
   other parts make good wrong options. What the picture shows counts as given, so the
   problem's text and the steps' questions never say it in words. Options and
   explanations may name it. No step says what another step asks the student to read:
   write "the part you found in step 1". The title under the picture may name the topic,
   but no step's answer may come from the caption alone. A student who cannot see the
   picture hears its alt text and its full description, so ask only about details those
   give. A number read off the picture stays as it is: it never changes between
   versions, and no text states a number that differs from the picture. Such a number
   step need not be part of a template, since the picture cannot change; a number the
   text gives still changes, as in any problem.
12. Every step also names one ability, by its id, from the list of abilities given:
   what the student is DOING in that step (picking the idea, reading a graph, working
   a calculation through, making an inference from a text), next to its skill, what
   they need to know. Choose both tags last, from what the finished question asks, by
   their full names, not their ids: tag what the student works out or decides in that
   step, not the topic of the whole problem or who wrote the text. Pick the ability
   whose meaning is true of the step; change the question only when no ability on the
   list is true of it.
"""
# Rule 12 (decided 2026-12-21): abilities carry across courses (PRD decision 19). The
# list itself goes in the writer's message (abilities_text), read when a problem is
# written, so a broken abilities file never stops the page from starting. How to choose
# a tag was added after the agent test runs of 2026-12-22: most steps with a wrong tag
# had a right one on the writer's list.


@functools.cache
def abilities_text() -> str:
    """The shared list of abilities for the writer, one line each: id, name, and what
    it means. Examples are left out, to keep the prompt short. Read once, like
    ability_ids, so the list shown and the list allowed never differ."""
    lines = ["Abilities (each step names the one that fits best):"]
    lines += [f"- {a.id}: {a.name}. {a.means}" for a in shared_abilities()]
    return "\n".join(lines)


FORMAT_GUIDE = """\
How to write the problem:
- "prompt" is the problem's text; each step has its own "prompt" (its question).
- "kind" is one of: "choice" (fill "options" and put the right option's exact text in
  "answer"; "feedback" has one entry per wrong option), "number" (put the number, or
  the name or formula of a worked-out value, in "answer"; leave "tolerance" null:
  every number counts within 2% of its answer, in every version; for a year or a count
  that must match exactly, use a "tolerance" of 0 in a problem whose numbers do not
  change), "order" (put every item, in the
  right order, in "order"), "expression" (put a formula in "answer" and the names the
  student may use in "symbols", like ["m", "g", "h"]).
  Leave the fields a kind does not use empty ([] or "", tolerance null).
- Numbers that change: make the problem a template, so every student gets new numbers.
  "numbers" lists each changing number with the range it is picked from (start, stop,
  step). "values" works out other numbers from them, in order, as formulas, such as
  {"name": "W", "formula": "F*d"}. "settings" may change words too, such as the object:
  each setting is a list of {"name", "value"} pairs. Texts use {blanks} for them, like
  "A {m} kg {thing}". Choose ranges so every version makes sense and every answer is
  a sensible number. Leave "numbers", "values" and "settings" empty for a problem
  whose numbers never change; then a number answer has at most two decimals.
- Formulas use + - * / ^ and brackets, sqrt( ), sin( ), cos( ), tan( ), ln( ), exp( ),
  abs( ) and pi. Angles are in radians inside formulas: show degrees in the text
  and work out a value such as {"name": "rad", "formula": "theta*pi/180"}.
- "graph" is a line graph shown above the steps, or null. Each point is {"x", "y"},
  each a number or a formula of the numbers, written as text.
- "difficulty": 1 easy, 2 medium, 3 hard.
"""

WRITER_SYSTEM = (
    """\
You write one step-by-step practice problem for a lesson, from an idea already chosen.
It must be correct, clear, and worth a student's time. A second solver will answer it
seeing only what a student sees, and must reach your answers; a strict reviewer will
then grade it. A problem that fails is sent back to you with notes.

"""
    + HOUSE_RULES
    + "\n"
    + FORMAT_GUIDE
    + """
Before you answer, read the problem as the strict reviewer will, one step at a time,
and fix what fails (most of the problems sent back in real runs failed one of these):
- Cover the options. Has the problem's text or an earlier step already said the answer?
  Then ask what follows from it instead.
- Say in a few words what the student must work out here. If that is recall, plugging
  in, a repeat of an earlier step, or a different skill from the one named, change the
  question.
- Cover the question. Could someone who has not learned the skill still pick the right
  option, since the others are silly, careless, or less like the rest? Then rewrite the
  wrong ones (rule 7).
- Put the question back. Could that student still rule out every wrong option, by its
  topic or by matching words? Then make the wrong ones closer: real mistakes.
- Read the hint beside the options. Does it say the answer's idea, or point at one
  option by a word? Point the way instead.
- Is it built on a source? Could a student answer the step just by finding the words
  that say the same as the right option? Then ask what follows from those words instead,
  such as what they would mean in a new case, what they reject, or why the author put it
  that way. Choosing which part of the source best supports or weakens a claim is fine,
  when the other options are also true to the source, so the student must judge.
- Is it built on a picture? Cover the picture and answer each step from the caption and
  what you know. Change every step that asks about the picture and that you can answer
  that way. Most steps must need the picture.
"""
)


def writer_schema(
    skills: list[str],
    kinds: Sequence[str] = STEP_KINDS,
    abilities: Sequence[str] | None = None,
) -> dict:
    """The written problem, in a shape the AI service's strict mode accepts.
    generate.problem_from_reply turns it into a Problem. Each step's skill must be
    one of `skills` (the skills taught so far), so an unknown skill cannot happen,
    its kind one of `kinds` (the kinds of step the course uses), and its ability one
    of `abilities` (the shared list, by default). Its fields match
    generate.problem_to_reply, field for field."""
    ability_enum = sorted(abilities if abilities is not None else ability_ids())
    text = {"type": "string"}
    texts = {"type": "array", "items": text}
    return _strict_object(
        {
            "title": text,
            "prompt": text,
            "difficulty": {"type": "integer", "enum": [1, 2, 3]},
            "numbers": {
                "type": "array",
                "items": _strict_object(
                    {
                        "name": text,
                        "start": {"type": "number"},
                        "stop": {"type": "number"},
                        "step": {"type": "number"},
                    }
                ),
            },
            "values": {
                "type": "array",
                "items": _strict_object({"name": text, "formula": text}),
            },
            "settings": {
                "type": "array",
                "items": _strict_object(
                    {
                        "words": {
                            "type": "array",
                            "items": _strict_object({"name": text, "value": text}),
                        }
                    }
                ),
            },
            "graph": {
                "anyOf": [
                    {"type": "null"},
                    _strict_object(
                        {
                            "x_label": text,
                            "y_label": text,
                            "points": {
                                "type": "array",
                                "items": _strict_object({"x": text, "y": text}),
                            },
                        }
                    ),
                ]
            },
            "steps": {
                "type": "array",
                "items": _strict_object(
                    {
                        "prompt": text,
                        "kind": {"type": "string", "enum": list(kinds)},
                        "skill": {"type": "string", "enum": skills},
                        "ability": {"type": "string", "enum": ability_enum},
                        "options": texts,
                        "answer": text,
                        "order": texts,
                        "tolerance": {"type": ["number", "null"]},
                        "feedback": {
                            "type": "array",
                            "items": _strict_object({"option": text, "why": text}),
                        },
                        "symbols": texts,
                        "hint": text,
                        "explanation": text,
                    }
                ),
            },
        }
    )


# A minimal outline for a new subject (T7h). Lesson material is taught elsewhere
# (Grassroot's job), so the outline only says what a student practices, and in what
# kinds of step.
OUTLINE_SYSTEM = """\
You plan the practice for a subject a student wants to learn: a minimal outline of
what they will practice. The lessons themselves are taught elsewhere, so keep it short.

- Units in teaching order, each with its lessons in order. When the subject has an
  official curriculum (for an AP course, the College Board's course framework), follow
  its units and topics and their numbering, and keep to the part the request names.
- Each lesson teaches 1 to 4 skills, with 2 to 4 short notes (a line each) on what it
  teaches, so a problem writer knows what the student has learned.
- A skill is one thing a student can get right or wrong in a single step, with the
  skills it builds on as prerequisites. Name it as a topic, not an instruction: the
  page puts the name in sentences like "you mastered ___" and "this problem starts
  you on ___". So "why colonists protested the Stamp Act", "work done by a constant
  force", not "Explain why..." or "Find the work...". A skill practiced across many
  lessons instead of taught in one, like "choosing the principle that applies" in
  physics or "a source's purpose, from its author and audience" in history, is
  general: it belongs to no lesson. Most subjects have 0 to 3.
- The kinds of step that suit the subject, from the four a student can answer:
  "choice" (pick one option), "number" (type a number), "order" (put items in
  order) and "expression" (type a formula). Physics and math use all four; history
  uses choice and order.
- source_based: true when each problem should be built around one real source the
  student reads first (a document, speech, cartoon or table), as history exams ask.

When the subject's main practice cannot be checked with those four kinds of step
(pronunciation needs listening; drawing needs a picture; an instrument needs playing),
give fits: false, why_not in one plain sentence, and course: null. When only part of
it can, outline that part and say in left_out what is left out; otherwise left_out is
"".

Ids are lowercase words or digits joined by underscores, like "taxation_protest" or
"3_3_taxation_without_representation"; the course id may use hyphens, like
"ap-us-history-period-3".
"""


RENAME_SYSTEM = """You rename the skills of a practice course so each name is a
topic a student learns, not an instruction. The practice page puts a name in
sentences like "This problem shows what you already know about ___", "You mastered
___ 3 days ago" and "This problem starts you on ___", so each name must read well
there.

- Keep each skill's meaning and scope exactly; change only the wording.
- Start with a lowercase letter unless the first word is a name ("Shays' Rebellion").
- No instruction words at the start: not "Explain", "Identify", "Compare", "Trace",
  "Analyze", "Evaluate", "Find", "Choose" and the like.
- At most 12 words. Plain words a high-school student knows.
- Examples: "Explain why colonists protested British taxes" becomes "why colonists
  protested British taxes"; "Compare Federalist and Anti-Federalist arguments" becomes
  "Federalist and Anti-Federalist arguments over ratification"; "Find the work done
  by a constant force" becomes "work done by a constant force"."""


def rename_schema(skill_ids: list[str]) -> dict:
    """The reply to RENAME_SYSTEM: a new name for each skill id."""
    text = {"type": "string"}
    return _strict_object({"names": _strict_object(dict.fromkeys(skill_ids, text))})


def outline_schema() -> dict:
    """The outline's reply: whether the subject fits, and if so the course with its
    skills and units, but no problems."""
    text = {"type": "string"}
    texts = {"type": "array", "items": text}
    course = _strict_object(
        {
            "id": text,
            "title": text,
            "skills": {
                "type": "array",
                "items": _strict_object(
                    {
                        "id": text,
                        "name": text,
                        "prerequisites": texts,
                        "general": {"type": "boolean"},
                    }
                ),
            },
            "units": {
                "type": "array",
                "items": _strict_object(
                    {
                        "title": text,
                        "lessons": {
                            "type": "array",
                            "items": _strict_object(
                                {"id": text, "title": text, "skills": texts, "notes": texts}
                            ),
                        },
                    }
                ),
            },
        }
    )
    return _strict_object(
        {
            "fits": {"type": "boolean"},
            "why_not": text,
            "left_out": text,
            "step_kinds": {"type": "array", "items": {"type": "string", "enum": list(STEP_KINDS)}},
            "source_based": {"type": "boolean"},
            "course": {"anyOf": [{"type": "null"}, course]},
        }
    )


# Finding real sources for a lesson (find_sources.py, decided 2026-12-15). The AI only
# names documents and picks a passage by paragraph number; the words always come from
# the archive.
SOURCES_SYSTEM = """\
You find real primary sources for one lesson of a course, so practice problems can be
built around them. Name documents made in the time and place the lesson covers, by
people who took part: speeches, letters, laws, court opinions, essays, treaties,
diaries, poems, scientific papers. Never a textbook, encyclopedia or later history.

Every document must be in the public domain in the United States (published before
1931) and likely to be in Wikisource, the free online library. Name only documents
you are sure exist, with their usual title, their author (a person or a body, such as
"Continental Congress") and the year. Prefer documents that show a point of view or
an argument a student can reason about, and give different voices where the lesson
has a debate. For each, give a search phrase for Wikisource: the author's name and a
few words that appear in the passage you have in mind (a famous phrase, a key term),
so the search finds the part of the document with the passage, not its contents page.
"""


def sources_schema() -> dict:
    """The suggested documents: title, author, year and a search phrase for each."""
    document = {
        "title": {"type": "string"},
        "author": {"type": "string"},
        "year": {"type": "integer"},
        "search": {"type": "string"},
    }
    return _strict_object({"documents": {"type": "array", "items": _strict_object(document)}})


EXCERPT_SYSTEM = """\
You pick one passage from a real document for a lesson's practice problems. You see
the document's paragraphs, numbered. Choose a passage a student can reason from with
the lesson's skills: it shows the author's view, argument, purpose or evidence.

The passage runs from paragraph "first" to paragraph "last" (often the same one) and
has 40 to 150 words. If it starts inside the first paragraph, "start_at" is its exact
first words, copied from the page, at the start of a sentence; otherwise "". If it
ends inside the last paragraph, "end_at" is its exact last words, copied from the page,
ending a sentence; otherwise "". Never change, fix or add a word.

"skills" lists the lesson's own skills (by id) a student practices by reasoning about
this passage: only those the passage itself is about, not ones it merely touches. Where
the lesson says some skills have no source yet, prefer a passage for one of them.

Answer "fits": false, with first and last 0 and no skills, if the page found is not the document
asked for (or a part of it), is not a primary source (an index, a table of contents, a
translator's note, a later history), or has no passage that fits the lesson.
"""


def excerpt_schema(skills: list[str]) -> dict:
    """The chosen passage: whether one fits, its paragraphs, where it starts and ends,
    and which of the lesson's own skills (`skills`) it suits."""
    return _strict_object(
        {
            "fits": {"type": "boolean"},
            "first": {"type": "integer"},
            "last": {"type": "integer"},
            "start_at": {"type": "string"},
            "end_at": {"type": "string"},
            "skills": {"type": "array", "items": {"type": "string", "enum": skills}},
        }
    )


# Finding real pictures for a lesson (find_pictures.py, decided 2026-12-16). The AI says
# whether a picture helps and what to search for, then looks at each picture found; the
# title, author and licence always come from Wikimedia Commons.
PICTURE_KINDS = ("map", "diagram", "chart", "painting", "cartoon", "photo", "none")

PICTURE_PLAN_SYSTEM = """\
You decide whether a real picture would help a student learn one lesson of a course:
a map, a diagram, a chart, a painting, a political cartoon or a photo, shown beside a
practice problem, so the student learns from the words and the picture together.

Say yes only when reading the picture is part of the lesson's skills: finding places
and borders on a map, naming the parts of a diagram, reading a trend on a chart,
explaining a cartoon's message, or describing what a painting or photo of the time
shows. Say no when a picture would only decorate the problem, or when the lesson is
about working with words, numbers or symbols alone. Give your reason in one sentence.

If yes: say the one main thing the picture must show ("needs"), in a few words and
not a list of every detail, since a picture that shows part of the lesson well is
still useful; its kind; and 2 or 3 short search phrases for Wikimedia Commons, the
free picture library. Use plain words a file's name or description would use, such
as "Join or Die cartoon 1754" or "leaf cross section diagram", with no search codes.
If no: kind "none", needs "" and no searches.
If the course already has pictures, find different ones.
"""


def picture_plan_schema() -> dict:
    """Whether a picture helps the lesson and why, and if so its kind, what it must
    show and what to search for."""
    return _strict_object(
        {
            "helps": {"type": "boolean"},
            "why": {"type": "string"},
            "kind": {"type": "string", "enum": list(PICTURE_KINDS)},
            "needs": {"type": "string"},
            "searches": {"type": "array", "items": {"type": "string"}},
        }
    )


# Real run (2026-12-21): a diagram labelled in Kurdish was kept for a lesson written in
# English, so words a student cannot read now make a picture not fit (decided 2026-12-21).
PICTURE_LOOK_SYSTEM = """\
You look at one picture found for a lesson's practice problems. Its file name and
description come from the picture library and can be wrong: judge only what you see.

"fits" is true if the picture clearly shows something a student practices in this
lesson, so questions about it would teach the lesson, and it is clear enough to read
on a phone screen (labels and numbers big enough, not a blur). Any words on it must be
in the language the lesson is written in, so a student can read them. It need not
show every detail named: "skills" says which parts of the lesson it serves. Say why
in one sentence.

"shows": what the picture shows, then every label, number and caption you can read on
it, copied exactly as written, each in double quotes. On a numbered or lettered
diagram, say what each number or letter points to. Say where each part is (left,
middle, right, top, bottom) when there are several. Write "No words on it." if there
are none. Then say what a student could reason from, where you can see it clearly:
which parts are larger, thicker, narrower, higher or darker than others, what each
arrow or line joins and which way it points, and any trend. Questions may use only
details written here. A student who cannot see the picture hears this as its full
description.
"alt": one or two plain sentences for a student who cannot see the picture: what it
is, and the details a question could be about. Under 250 characters.
"skills": the lesson's own skills (by id) a student practices by reading this picture.
Where the lesson says some skills have no picture yet, say whether this one suits them.

Answer "fits": false, with empty "shows" and "alt" and no skills, if it does not fit.
"""


def picture_look_schema(skills: list[str]) -> dict:
    """What the AI saw in one picture: whether it fits and why, what it shows, its alt
    text, and which of the lesson's own skills (`skills`) it suits."""
    return _strict_object(
        {
            "fits": {"type": "boolean"},
            "why": {"type": "string"},
            "shows": {"type": "string"},
            "alt": {"type": "string"},
            "skills": {"type": "array", "items": {"type": "string", "enum": skills}},
        }
    )


def _strict_object(properties: dict) -> dict:
    """An object schema in strict mode: every field required, no others allowed."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
