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
given, say so in "work" and give your best answer anyway.
"""


def solver_schema() -> dict:
    """The solver's reply: one entry per step, in order, each with a little working
    and the answer (a text, or a list of texts for an order step)."""
    return _strict_object(
        {
            "steps": {
                "type": "array",
                "items": _strict_object(
                    {
                        "work": {"type": "string"},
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
        "negligible friction or starting at rest), and say what the goal is?"
    ),
    "right_level": (
        "Is it at the level of the course and this lesson: more than plugging in, and "
        "nothing beyond what this lesson and earlier ones teach?"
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
        "not only plug in numbers?"
    ),
}

REVIEW_SYSTEM = """You are a strict, experienced teacher reviewing one practice problem before any
student sees it. The problem is made of steps; for each you see the question, the
stored answer, the hint shown after a wrong try, the explanation shown once the step
is done, and, for a choice step, the feedback for each wrong option. A problem whose
numbers change from version to version shows one version, plus the ranges its
numbers come from: judge every version, not only the one shown.

Score the problem on each rubric question from 1 to 5:
5 = excellent, 4 = good enough to give to students as it is, 3 = needs a fix,
2 = a serious problem, 1 = wrong or unusable.
Be strict: a wrong answer, a second defensible answer, or a hint that gives the answer
away is a 1 or 2. For every score under 4, write a note that says exactly what to
change, naming the step. Leave a note empty when the score is 4 or 5.
"""


def review_schema() -> dict:
    """The reviewer's reply: a note, then a score, for each rubric item. The notes
    come first, so the reviewer thinks before it scores."""
    return _strict_object(
        {
            "notes": _strict_object({item: {"type": "string"} for item in RUBRIC}),
            "scores": _strict_object(
                {item: {"type": "integer", "enum": [1, 2, 3, 4, 5]} for item in RUBRIC}
            ),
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
