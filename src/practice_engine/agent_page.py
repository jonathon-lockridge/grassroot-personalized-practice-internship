"""What an AI student is shown, and what it may answer: the practice page as text (T7k).

The real page (page/page.js) gets a whole problem at once, hints and later steps too,
and hides them until the student gets there. An AI given that same data would read
everything. So page_text writes out only what is on the screen at one moment: the
source, the picture's caption, the problem, its graph, the finished steps with their
answer and reason, and the step being worked. Nothing here ever holds a stored answer:
the server doesn't send one until a step is finished.

A hint shows here only after a miss. On the real page a "Show hint" button can open it
before the first try too. The button is on the page as text, but the AI student never
presses it, and the report says so.

Options and items get letters, and the student answers with a letter, the way a real
student clicks: a slip in copying a long option can't count as a wrong answer.

How to read this file: see models.py.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

_MARKS = {
    "first": "Right first try",
    "second": "Right on 2nd try",
    "shown": "Answer shown",
}
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(frozen=True)
class Done:
    """A finished step as the page keeps it: how it went ("first", "second" or
    "shown"), the answer on show, and why it is right (None: the step says nothing)."""

    outcome: str
    shown: str | list[str]
    why: str | None


@dataclass(frozen=True)
class Miss:
    """A wrong first try: what was given and the page's reason it is wrong, if any."""

    given: str | list[str]
    why: str | None


def page_text(
    view: dict, index: int, done: Sequence[Done], miss: Miss | None = None, hint: bool = True
) -> str:
    """The page while step `index` (from 0) is being worked. `view` is the server's
    reply for the problem, `done` the steps finished above it, and `miss` the wrong
    first try, if there was one: then the feedback and this step's hint show too.
    `hint=False` gives the same moment with the hint left out, to see what it adds."""
    if len(done) != index:
        raise ValueError(f"Step {index + 1} shows only once the {index} above it are finished.")
    steps = view["steps"]
    parts = [*_problem_lines(view), ""]
    for step, result in zip(steps, done, strict=False):
        parts += [
            f"Step {step['position']} of {len(steps)}. {_MARKS[result.outcome]}. "
            f"Answer: {_plain(result.shown)}",
            f"  {step['prompt']}",
            *([f"  Why: {result.why}"] if result.why else []),
        ]
    step = steps[index]
    if done:
        parts.append("")
    parts += [
        f"Step {step['position']} of {len(steps)} ({step['skill_name']})"
        + (". One more try." if miss else ""),
        step["prompt"],
        *_answer_lines(step, miss),
    ]
    if miss is None:
        parts.append("  [Show hint] (a button)")
    else:
        typed = f"You typed {miss.given}. " if step["kind"] in ("number", "expression") else ""
        read_on = "Read the hint below, then try once more." if hint else "Try once more."
        parts += ["", f"Not quite. {typed}{miss.why or read_on}"]
        if hint:
            parts.append(f"Hint: {step['hint']}")
    return "\n".join(parts)


def skim_text(view: dict, index: int, done: Sequence[Done]) -> str:
    """What a student who skims takes in: of the problem, only the sentences with a
    number and the last one; of a source, nothing but its title; of the finished steps
    (`done`), only their answers; and the step's question. What they skip is left out
    here, since an AI told to "read fast" still reads every word it is sent."""
    step = view["steps"][index]
    source, picture = view.get("source"), view.get("picture")
    return "\n".join(
        [
            view["title"],
            *([f"(There is a source to read: {source['title']}.)"] if source else []),
            *([_picture_line(picture)] if picture else []),
            " ".join(_skimmed_sentences(view["prompt"])),
            *_graph_lines(view),
            "",
            *(f"Step {n}. Answer: {_plain(result.shown)}" for n, result in enumerate(done, 1)),
            f"Step {step['position']} of {len(view['steps'])}",
            step["prompt"],
            *_answer_lines(step, None),
        ]
    )


def leaves_something_out(prompt: str, has_source: bool) -> bool:
    """Whether a student who skims this problem misses anything at all. In a short
    problem every sentence has a number, so skimming it is the same as reading it."""
    return has_source or _skimmed_sentences(prompt) != _SENTENCE_END.split(prompt.strip())


def _skimmed_sentences(prompt: str) -> list[str]:
    sentences = _SENTENCE_END.split(prompt.strip())
    return [s for s in sentences[:-1] if re.search(r"\d", s)] + sentences[-1:]


def whole_problem(view: dict) -> str:
    """The problem and every step's question, with no hint and no answer. This is for
    the tester that plans mistakes, never for a student working through the page."""
    parts = _problem_lines(view)
    for step in view["steps"]:
        parts += ["", f"Step {step['position']} ({step['skill_name']})", step["prompt"]]
        parts += _answer_lines(step, None)
    return "\n".join(parts)


def words_before_answering(view: dict) -> int:
    """How many words are on the page before the first answer."""
    return len(page_text(view, 0, []).split())


def _problem_lines(view: dict) -> list[str]:
    """The top of the page, in the page's own order: the source or picture comes
    before the problem's text (index.html)."""
    source, picture = view.get("source"), view.get("picture")
    lines = [view["title"], f"{len(view['steps'])} steps", ""]
    if source:
        lines += [
            "The source:",
            source["text"],
            f"{source['author']}, {source['title']} ({source['date']}) · Source: "
            f"{source['credit']}",
            "",
        ]
    if picture:
        lines += [_picture_line(picture), ""]
    return [*lines, view["prompt"], *_graph_lines(view)]


def _picture_line(picture: dict) -> str:
    return "The picture (attached): " + _credit(picture)


def _credit(picture: dict) -> str:
    """The caption under a picture. Never its alt text or description, which only a
    student who can't see it hears."""
    return " · ".join(p for p in (picture[k] for k in ("title", "author", "date")) if p)


def _graph_lines(view: dict) -> list[str]:
    """The graph in words, as the page gives it to a screen reader."""
    graph = view.get("graph")
    if not graph:
        return []
    points = ", ".join(f"({_short(x)}, {_short(y)})" for x, y in graph["points"])
    return [
        "",
        f"The graph: {graph['y_label']} against {graph['x_label']}: straight lines "
        f"through {points}",
    ]


def _short(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _answer_lines(step: dict, miss: Miss | None) -> list[str]:
    """How the step is answered: its options, its items, or a box to type in."""
    kind = step["kind"]
    if kind == "choice":
        first = miss.given if miss else None
        return [
            f"  {letter}. {option}" + (" (your first try)" if option == first else "")
            for letter, option in _lettered(step["options"])
        ]
    if kind == "order":
        lines = [f"  {letter}. {item}" for letter, item in _lettered(step["items"])]
        return lines + ([f"Your first order: {_plain(miss.given)}"] if miss else [])
    if kind == "expression":
        return [f"  [type a formula using {', '.join(step['symbols'])}]"]
    rounding = step.get("rounding")
    return ["  [type a number] Just the number, no units." + (f" {rounding}" if rounding else "")]


def _lettered(texts: Sequence[str]) -> list[tuple[str, str]]:
    return list(zip(_LETTERS, texts, strict=False))


def _plain(given: str | list[str]) -> str:
    return " → ".join(given) if isinstance(given, list) else str(given)


# ---------- the student's reply ----------


def reply_schema(step: dict, missed: str | list[str] | None = None, second: bool = False) -> dict:
    """The shape of the student's reply for this step. On a second try at a choice
    step the first pick (`missed`) is not offered again, as on the page, and
    `changed_by` asks for the words on the page that changed the student's mind."""
    text = {"type": "string"}
    kind = step["kind"]
    if kind == "choice":
        letters = [a for a, option in _lettered(step["options"]) if option != missed]
        answer: dict = {"type": "string", "enum": letters}
    elif kind == "order":
        letters = [a for a, _ in _lettered(step["items"])]
        answer = {"type": "array", "items": {"type": "string", "enum": letters}}
    else:
        answer = text
    fields = {"changed_by": text} if second else {"thinking": text}
    fields |= {
        "answer": answer,
        "confusing_words": text,
        "confusion": text,
        "would_stop": {"type": "boolean"},
        "why_stop": text,
    }
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def given_from(step: dict, answer: object) -> str | list[str] | None:
    """The student's answer as the page would send it: the option's own text for a
    letter, the items in the order given, or what was typed. None when it is not an
    answer the page could send (no such letter, an item left out, nothing typed)."""
    if step["kind"] == "choice":
        return dict(_lettered(step["options"])).get(answer) if isinstance(answer, str) else None
    if step["kind"] == "order":
        items = dict(_lettered(step["items"]))
        if not isinstance(answer, list) or sorted(map(str, answer)) != sorted(items):
            return None
        return [items[letter] for letter in answer]
    typed = str(answer).strip() if isinstance(answer, str | int | float) else ""
    return typed or None
