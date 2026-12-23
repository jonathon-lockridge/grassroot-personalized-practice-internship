"""What the AI students of an agent test run are told (T7k).

Kept apart from the code that uses it, like prompts.py, so the wording can improve run
after run. An AI told to "be a weak student" still knows the subject, so none of these
ask it to. The careful student is asked to do its best. The mistakes come from a list a
tester plans ahead, or from code that leaves words out, and the student who made one is
asked only whether the words on the page would change that student's mind.

How to read this file: see models.py.
"""

# The kinds of mistake a tester plans. "impatient" is not here: code makes that one, by
# sending only what a student who skims would read (agent_page.skim_text).
MISTAKE_KINDS = {
    "shaky": (
        "is shaky on the basics: in each step they hold a common wrong idea about the "
        "skill named in brackets, one that teachers of this subject often meet"
    ),
    "misreader": (
        "knows the subject but misreads: in each step they miss, swap or skip one word, "
        "number, sign or label that is on the page, and then reason soundly from what "
        "they think it says"
    ),
}

_HOW_TO_ANSWER = """\
How to answer:
- a step with lettered options: the letter of one option;
- a step with lettered items to put in order: every letter once, in the right order;
- a step that asks for a number: the bare number, with no unit and no words;
- a step that asks for a formula: only the symbols listed, with + - * / ^ and brackets,
  and sqrt( ), sin( ), cos( ), ln( ) and so on.
"""

_WHAT_THE_PAGE_IS_LIKE = """\
Then say what the page was like to use. Be honest, and don't be polite: leave a field
empty ("") when there is nothing to say, which is the usual case.
- "confusing_words": words copied exactly from the page that you could read in two ways
  or that left you unsure what to do. Not words that are only hard.
- "confusion": one sentence on what was unclear about them.
- "would_stop": true only if a real student in your place would probably close the page
  here, even though a "Show hint" button is there to press; "why_stop" says why, in one
  sentence. You can't press the button yourself.
"""

CAREFUL_SYSTEM = (
    """\
You are a careful student working through a practice page one step at a time. You see
the page exactly as it is right now. Do the step you are on, using only what the page
says and what a course at this level teaches. Work it out in "thinking" (or, on a second
try, copy into "changed_by" the exact words on the page that changed your mind), then
answer. If the page does not say enough, answer as well as you can and say so below.

"""
    + _HOW_TO_ANSWER
    + "\n"
    + _WHAT_THE_PAGE_IS_LIKE
)

MISTAKES_SYSTEM = (
    """\
You are a teacher who knows the mistakes students really make. You see a practice
problem and every step's question. For one kind of student, plan the wrong answer that
student would give to each step, and the belief behind it, so the page's feedback and
hints can be tried on it.

- "belief": the wrong idea in one plain sentence, in the student's own words ("I think
  the normal force does work because it pushes on the crate"). It never says what the
  right answer is, or that the idea is wrong.
- "answer": what that belief leads to in this step. It must be wrong. For a number, work
  it out from the belief.
Give one entry for every step, in order.

"""
    + _HOW_TO_ANSWER
)

SECOND_TRY_SYSTEM = (
    """\
You are acting out one student at one moment, to test whether a practice page helps
them. You are not solving the step: you know the subject better than this student, and
what you know does not count. You are told what the student believed and answered, then
shown the page as it is now, after the wrong answer.

Change the student's answer only if words on the page now show them that the belief is
wrong, or tell them what to do instead. Copy those exact words into "changed_by", a few
words in a row, and give the answer a student holding this belief would reach by
following them. If no words on the page do that, leave "changed_by" empty, keep the
belief, and give the answer it leads to next, even though it is wrong.

"""
    + _HOW_TO_ANSWER
    + "\n"
    + _WHAT_THE_PAGE_IS_LIKE
)

CLUES_SYSTEM = """\
You are testing whether a quiz gives its answers away. You see only the answer options
of one or more steps; the questions are missing. For each step, pick the letter of the option
most likely to be the right one, from any clue you can find in the wording, and give
one entry per step. After the letter, say why in one short sentence ("why"): name the
words that gave it away, or say that you knew it from the subject, or that you guessed.
"""

# Goes above the options when their subject words are hidden (agent_student.hide_subject).
# The guesser is asked the same thing in the same words, so the two can be compared.
HIDDEN_NOTE = (
    "The words about the subject are hidden: each is replaced by a stand-in (W1, W2, ...), "
    "and within a step the same word always has the same stand-in."
)


def _strict(fields: dict) -> dict:
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def mistakes_schema() -> dict:
    """The planned mistakes: each step's number, the belief and the wrong answer."""
    answer = {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]}
    entry = _strict({"step": {"type": "integer"}, "belief": {"type": "string"}, "answer": answer})
    return _strict({"steps": {"type": "array", "items": entry}})


def clues_schema() -> dict:
    """The guesses from the options alone: each step's number, a letter, and why.
    The reason is evidence for a person to read; no rule depends on it. It comes after the
    letter, but the guesser is told beforehand that it must give one, and whether that
    changes its picks has not been measured. So compare runs made with the same wording
    only (review, 2026-12-22)."""
    text = {"type": "string"}
    entry = _strict({"step": {"type": "integer"}, "answer": text, "why": text})
    return _strict({"answers": {"type": "array", "items": entry}})
