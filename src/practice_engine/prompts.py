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


def _strict_object(properties: dict) -> dict:
    """An object schema in strict mode: every field required, no others allowed."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
