"""The automatic checks an AI-written problem must pass before any student sees it (T7).

A problem is checked in four ways, cheapest first (decided 2026-11-29):
(a) the course checker, validate_course in models.py, never relaxed;
(c) the house rules, checked by code here: rule_faults, and, for a newly written
    problem, ability_faults (every step names an ability), hint_word_faults (hints do
    not point at the right options by their words) and caption_faults (no step is
    answered by the caption under its picture);
(b) a blind re-solve by a second AI: resolve_faults (T7d);
(d) a quality review by an AI against a written rubric: review_faults (T7e).
A problem built around a source or a picture must also need it: source_needed_faults
and picture_needed_faults solve it again without (T7h2, T7h6). The solver and the
reviewer are sent the picture itself, as a student sees it.

Each check gives back a list of faults, one plain sentence each, starting "step N: "
or "problem: ". An empty list means the problem passed. The faults go back to the AI
as notes for a rewrite, so they say exactly what to fix.

The house rules come from my 3.2 tryout (2026-11-29): a hint helps without giving the
answer away, every step says why its answer is right, a problem is neither a single
question nor a marathon, and a choice step is not a coin flip.

How to read this file: see models.py.
"""

import json
import re
from collections.abc import Set

from practice_engine import prompts
from practice_engine.ai import AIClient, Image
from practice_engine.checking import can_read, check_answer
from practice_engine.formulas import (
    FormulaError,
    blank_names,
    equivalent,
    names_in,
    parse,
    show_number,
)
from practice_engine.models import (
    TEMPLATE_VARIANTS,
    Lesson,
    Picture,
    Problem,
    Source,
    Step,
    fill_problem,
    is_template,
)

# A problem has at least 2 steps (one step is a plain question, not step-by-step) and
# at most 9 (more is a marathon: the 3.2 problems I liked have 5 to 8).
MIN_STEPS = 2
MAX_STEPS = 9
# Fewer options make a choice step a guess: with 2, half of all guesses are right.
MIN_OPTIONS = 3
# The variants of a template the blind solver is given: three far apart, so a problem
# that only works for some numbers is caught. A fixed problem is solved three times,
# since the solver may slip once (decided 2026-11-29).
SOLVE_VARIANTS = (1, 67, 133)
# Every rubric item must score at least this, out of 5, for a problem to pass the
# quality review: 4 means "good enough to give to students as it is" (decided 2026-11-29).
PASS_SCORE = 4
# How much of the solver's working goes into a fault, in characters.
_WORK_SHOWN = 300
# A right option this much longer than the wrong ones, on average, gives itself away:
# test-wise students pick the longest option (Haladyna, Downing and Rodriguez 2002).
LONGEST_SHARE = 1.25
LONGEST_EXTRA_WORDS = 3
# ...and it must stand out from the longest wrong option too: one short wrong option
# pulls the average down, and 23 words beside 22 is no cue (real run, 2026-12-15).
LONGEST_GAP_WORDS = 2
# A quotation this many words or longer must be word for word from the problem's source:
# shorter ones ("the 'firm league'") are too short to be misquoted (decided 2026-12-14).
QUOTE_WORDS = 4
# A problem built around a source is solved again without it, this many times. A step
# answered right every time does not need the source, and more than half of the steps
# must need it, or the problem practices recall instead of reading the source
# (Katz et al. 1990 found reading questions answered well above chance with no passage).
NO_SOURCE_TRIES = 2
# Words that test-wise students learn mark a wrong option (the same review).
CUE_WORDS = ("always", "never", "only", "alone", "regardless", "exactly")
# This many choice steps whose hint uses a word only the right option has are a fault.
# Over 100 choice steps, written by hand and by the AI, the hint did so for the right
# option in 26% and for a given wrong one in 4%, so twice in one problem is hardly ever
# luck, while once may be (agent test run, 2026-12-22).
HINT_WORD_STEPS = 2
# Words too common to point at an option. Those under 4 letters never count.
_COMMON_WORDS = frozenset(
    "about after also another because been before being between both could does each "
    "even from given have into just like made make many more most much only other over "
    "same should some such than that their them then there these they thing this those "
    "through under very were what when where whether which while whose will with would "
    "your".split()
)
# A word may hold an apostrophe ("don't") but not start or end with one, so a closing
# single quote is never part of the word before it.
_WORD = re.compile(r"\w+(?:['’]\w+)*")


def rule_faults(problem: Problem, picture: Picture | None = None) -> list[str]:
    """The house rules a problem breaks, as plain sentences. A template's hints are
    checked in every variant a student can get (1 to TEMPLATE_VARIANTS); a fixed
    problem's once. `picture` is the problem's picture, if any (see _read_off)."""
    faults = []
    count = len(problem.steps)
    if not MIN_STEPS <= count <= MAX_STEPS:
        faults.append(
            f"problem: it has {count} step{'s' if count != 1 else ''}; "
            f"a problem needs {MIN_STEPS} to {MAX_STEPS}."
        )
    for position, step in enumerate(problem.steps, start=1):
        if step.explanation is None or not step.explanation.strip():
            faults.append(f"step {position}: there is no explanation of why the answer is right.")
        if step.kind == "choice" and len(step.options or []) < MIN_OPTIONS:
            faults.append(
                f"step {position}: a choice step needs at least {MIN_OPTIONS} options; "
                f"it has {len(step.options or [])}."
            )
    # A number read off a picture cannot change, since the picture does not (decided
    # 2026-12-16): a problem built on a picture may stay fixed, but only when its text
    # gives no number of its own (review, 2026-12-16).
    numbered = any(step.kind == "number" for step in problem.steps)
    if numbered and not _read_off(problem, picture) and not _numbers_change(problem):
        faults.append(
            "problem: it has number steps but its numbers never change, so a student who "
            'meets it again can remember the answers. Make it a template with "numbers".'
        )
    return (
        faults
        + _unseen_faults(problem)
        + _hint_faults(problem)
        + giveaway_faults(problem)
        + _repeat_faults(problem)
    )


def ability_faults(problem: Problem) -> list[str]:
    """Every step of a newly written problem names an ability (house rule 12, decided
    2026-12-21). An ability not on the shared list is refused earlier, by the course
    checker (check a). Only for new problems: those saved before abilities existed
    name none and keep loading, since live.load_generated does not run this rule."""
    return [
        f"step {position}: it names no ability. Name the one ability from the list "
        "that fits what the student does in this step."
        for position, step in enumerate(problem.steps, start=1)
        if not step.ability
    ]


# Words in a picture's caption that name its kind, not its content, so they never
# give an answer away (decided 2026-12-21).
CAPTION_PLAIN_WORDS = frozenset(
    "diagram picture cartoon photo photograph chart drawing illustration image version "
    "figure multilingual english labelled labeled unlabelled unlabeled svg png jpg jpeg "
    "with from that this showing unknown".split()
)
# Little words an option may have and the caption lack ("It is a stoma" beside "Stoma
# diagram"). Never "no" or "not", which change what an option says.
_SMALL_WORDS = frozenset("a an and at in is it its of on or the to was".split())
# Scripts written without spaces between words (Chinese, Japanese, Thai).
_UNSPACED = re.compile(r"[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff]")


def caption_faults(problem: Problem, picture: Picture | None) -> list[str]:
    """Steps the picture's caption answers. The page prints the picture's title, maker
    and date under it, so every student reads them, and the caption cannot change
    (Commons gives it). Sharing a word with the caption is no fault: the caption must
    name the whole answer, and the problem's own words must not name it already.

    - A choice step fails when the title names its right option and no wrong one: the
      option is in the title as a phrase, or every word that sets it apart from the
      wrong options is in the title (or is the date's year). The maker's name counts
      only when the option is that name.
    - A number step with a fixed answer fails when the title, or the date's year, gives
      exactly that number. Numbers that only label a file or figure do not count.
    - An order step fails when the title lists all its items in the right order.

    A formula, a number written as a word ("four chambers"), another form of a word
    (artery, arteries) and a caption that only implies the answer are left to the
    solve without the picture and the reviewer. A template is checked in every variant.
    For newly written problems only, like ability_faults (decided 2026-12-21, after
    "Atherosclerosis diagram" gave a heart problem away; reworked in review 2026-12-22,
    when one shared word refused good steps and exact titles passed)."""
    if picture is None:
        return []
    title = _words(_spaced(picture.title))
    years = {_words(year)[0] for year in _numbers_in(picture.date) if len(year) >= 3}
    numbers = _caption_numbers(picture)
    found: dict[int, str] = {}  # step position -> the answer the caption names
    for variant in range(1, TEMPLATE_VARIANTS + 1) if is_template(problem) else [None]:
        try:
            filled = fill_problem(problem, variant)
        except FormulaError:
            return []  # the hint check reports a problem that cannot be filled in
        for position, step in enumerate(filled.steps, start=1):
            if position in found:
                continue
            said = f"{filled.title} {filled.prompt} {step.prompt}"
            if step.kind == "choice":
                named = _picks_out(step, title, years) or _is_maker(step, picture.author)
                named = named and not _picks_out(step, _words(said))
            elif step.kind == "number":
                # A template's answer that changes with its numbers is never the caption's.
                fixed = type(problem.steps[position - 1].answer) in (int, float)
                named = fixed and step.answer in numbers
                named = named and step.answer not in _numbers_in(said).values()
            else:
                named = step.kind == "order" and _in_order(step, title)
                named = named and not _in_order(step, _words(said))
            if named:
                found[position] = _stored(step)
    return [
        f"step {position}: the picture's caption, shown under it ('{picture.title}'), "
        f"names the right answer ('{found[position]}'), so a student can answer without "
        "reading the picture. Ask something the caption does not say; the caption cannot "
        "change."
        for position in sorted(found)
    ]


def _spaced(title: str) -> str:
    """A picture's title with spaces for underscores: some are file names."""
    return title.replace("_", " ")


def _words(text: str) -> list[str]:
    """A text's words for comparing with a caption: lowercase, and without one "s" or
    "'s" on the end, so "stomas" and "stoma" match."""
    words = [word.removesuffix("'s") for word in _plain(text).split()]
    return [word[:-1] if len(word) > 4 and word.endswith("s") else word for word in words]


def _core(option: str) -> list[str]:
    """An option's words without the little ones it starts with ("The Sun" -> sun)."""
    words = _words(option)
    while len(words) > 1 and words[0] in _SMALL_WORDS:
        words = words[1:]
    return words


def _telling(word: str) -> bool:
    """Whether a caption word says something about the picture: not its kind, and not
    a short number, which only labels the file or a part."""
    return word not in CAPTION_PLAIN_WORDS and not (word.isdigit() and len(word) < 3)


def _holds(words: list[str], phrase: list[str]) -> bool:
    """Whether `phrase` is in `words`, in a row."""
    text, wanted = " ".join(words), " ".join(phrase)
    return wanted in text if _UNSPACED.search(wanted) else f" {wanted} " in f" {text} "


def _picks_out(step: Step, words: list[str], years: Set[str] = frozenset()) -> bool:
    """Whether a text (its `words`, and a caption's `years`) names a choice step's
    right option and no wrong one. A wrong option that is only part of the right one
    ("ventricle" beside "right ventricle") is not named by it."""
    if not isinstance(step.answer, str):
        return False
    options = step.options or []
    telling = {word for word in words if _telling(word)} | years

    def named(option: str) -> bool:
        phrase = _core(option)
        # A lettered part "A" is not named by the "a" of "Diagram of a leaf".
        says = any(_telling(word) and word not in _SMALL_WORDS for word in phrase)
        if says and _holds(words, phrase):
            return True
        others = {word for other in options if other != option for word in _words(other)}
        apart = set(phrase) - others - _SMALL_WORDS
        return bool(apart) and apart <= telling

    right = _core(step.answer)
    wrong = [o for o in options if o != step.answer and not _holds(right, _core(o))]
    return named(step.answer) and not any(named(option) for option in wrong)


def _is_maker(step: Step, author: str) -> bool:
    """Whether a choice step's right option is the picture's maker: the whole name, or
    the surname that ends it."""
    if not isinstance(step.answer, str):
        return False
    return f" {_plain(author)}".endswith(f" {_plain(step.answer)}")


def _in_order(step: Step, words: list[str]) -> bool:
    """Whether a text lists every item of an order step, in the right order."""
    text, at = f" {' '.join(words)} ", 0
    for item in step.answer if isinstance(step.answer, list) else [""]:
        at = text.find(f" {' '.join(_core(item))} ", at)
        if at < 0:
            return False
        at += 1
    return True


def _caption_numbers(picture: Picture) -> set[float]:
    """The numbers a caption tells a student: the date's year, and the title's numbers,
    but not ones that only label the file or figure (after "Figure", with a zero in
    front, or under 100 with no word after it to count)."""
    numbers = {value for value in _numbers_in(picture.date).values() if value >= 100}
    title = _spaced(picture.title)
    for match in _NUMBER.finditer(title):
        value = float(match.group().replace(",", "").replace("−", "-"))
        label = re.search(r"\bfig(?:ure|\.)?\s*$", title[: match.start()], re.IGNORECASE)
        counts = value >= 100 or re.match(r"\s+[^\W\d]", title[match.end() :])
        if counts and not label and not re.match(r"0\d", match.group()):
            numbers.add(value)
    return numbers


_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def _read_off(problem: Problem, picture: Picture | None) -> bool:
    """Whether a problem's number steps are read off its picture: it is built on that
    picture, and neither its prompt nor any number step's prompt gives a number the
    picture does not show. A number given in the text could change, so the template
    rule holds for it. Without the picture's record, no number in the text counts as
    shown."""
    if problem.picture is None or (picture is not None and problem.picture != picture.id):
        return False
    texts = [problem.prompt, *(step.prompt for step in problem.steps if step.kind == "number")]
    given = {n for text in texts for n in _NUMBER.findall(text)}
    seen = " ".join((picture.shows, picture.title, picture.date)) if picture else ""
    return given <= set(_NUMBER.findall(seen))


def _numbers_change(problem: Problem, tries: int = 5) -> bool:
    """Whether a student meeting the problem again would get different number answers:
    a template whose settings change only names would not (found in review 2026-12-14).
    A template that cannot be filled counts as changing; other checks report it."""
    if not is_template(problem):
        return False
    answers = set()
    for variant in range(1, tries + 1):
        try:
            filled = fill_problem(problem, variant)
        except FormulaError:
            return True
        answers.add(tuple(str(s.answer) for s in filled.steps if s.kind == "number"))
    return len(answers) > 1


def giveaway_faults(problem: Problem) -> list[str]:
    """Choice steps whose options give the right one away without any knowledge: it is
    the longest by far, cue words such as "only" are in the wrong options alone, or it
    is the only option that gives a reason. Checked on the first variant (a variant
    changes numbers, not the shape of an option). Used for the course's own problems
    too (found 2026-12-14: its "which principle?" steps had the longest right option)."""
    try:
        filled = fill_problem(problem, 1) if is_template(problem) else problem
    except FormulaError:
        return []  # the hint check reports a problem that cannot be filled in
    faults = []
    for position, step in enumerate(filled.steps, start=1):
        if step.kind != "choice" or not isinstance(step.answer, str):
            continue
        wrong = [option for option in step.options or [] if option != step.answer]
        if not wrong:
            continue
        right_words = _word_count(step.answer)
        wrong_words = [_word_count(option) for option in wrong]
        average = sum(wrong_words) / len(wrong_words)
        if (
            right_words - max(wrong_words) >= LONGEST_GAP_WORDS
            and right_words >= LONGEST_SHARE * average
            and right_words - average >= LONGEST_EXTRA_WORDS
        ):
            faults.append(
                f"step {position}: the right option is the longest by far ({right_words} words "
                f"against {', '.join(map(str, wrong_words))}), which gives it away. Make the "
                "options about the same length and detail."
            )
        cued = [option for option in wrong if _cue_words(option)]
        if len(cued) >= 2 and not _cue_words(step.answer):
            words = sorted(set().union(*(_cue_words(option) for option in cued)))
            faults.append(
                f"step {position}: only wrong options use {', '.join(words)}, a cue that "
                "marks them wrong without any knowledge. Reword them."
            )
        if _gives_reason(step.answer) and not all(_gives_reason(option) for option in wrong):
            faults.append(
                f'step {position}: the right option gives a reason ("because ...") and not '
                "every wrong option does, which gives it away. Give every option a reason, "
                "or none."
            )
    return faults


def hint_pointers(problem: Problem) -> dict[int, list[str]]:
    """The choice steps whose hint points at the right option by its words, each with
    those words: telling words that the right option has and no wrong one does. A word
    the question already used counts for nothing, nor does a step whose hint also has a
    word of one wrong option alone. Checked on the first variant."""
    try:
        filled = fill_problem(problem, 1) if is_template(problem) else problem
    except FormulaError:
        return {}  # the hint check reports a problem that cannot be filled in
    found: dict[int, list[str]] = {}
    for position, step in enumerate(filled.steps, start=1):
        if step.kind != "choice" or not isinstance(step.answer, str):
            continue
        said = set(_words(f"{filled.prompt} {step.prompt}")) | _COMMON_WORDS
        hint = {word for word in _words(step.hint) if len(word) > 3 and word.isalpha()} - said
        options = {option: set(_words(option)) for option in step.options or []}
        alone = {
            option: hint & words - set().union(*(w for o, w in options.items() if o != option))
            for option, words in options.items()
        }
        if [option for option, words in alone.items() if words] == [step.answer]:
            found[position] = sorted(alone[step.answer])
    return found


def hint_word_faults(problem: Problem) -> list[str]:
    """Hints that point at the right options by their words (hint_pointers) in at least
    HINT_WORD_STEPS steps. A student can then match words instead of thinking (agent
    test run, 2026-12-22: the option sharing most words with the hint was right almost
    twice as often as luck). For newly written problems only, like ability_faults."""
    found = hint_pointers(problem)
    if len(found) < HINT_WORD_STEPS:
        return []
    *first, last = map(str, found)
    listed = "; ".join(f"step {n}: {', '.join(words)}" for n, words in found.items())
    return [
        f"problem: in steps {', '.join(first)} and {last} the hint names a word only the right "
        f"option has ({listed}), so a student can match words instead of thinking. Do not "
        "swap in another word for the same idea: point to what to look at or what to ask."
    ]


def _word_count(text: str) -> int:
    return len(_WORD.findall(text))


def _cue_words(text: str) -> set[str]:
    return {word.casefold() for word in _WORD.findall(text)} & set(CUE_WORDS)


def _gives_reason(text: str) -> bool:
    return re.search(r"\bbecause\b", text, re.IGNORECASE) is not None


def _repeat_faults(problem: Problem) -> list[str]:
    """Two steps with the same hint (a hint helps with its own step), or the same
    right option (a second step answered by matching the first)."""
    faults = []
    hints: dict[str, int] = {}
    answers: dict[str, int] = {}
    for position, step in enumerate(problem.steps, start=1):
        hint = " ".join(step.hint.casefold().split())
        if hint in hints:
            faults.append(
                f"step {position}: the hint is the same as step {hints[hint]}'s; each hint "
                "helps with its own step."
            )
        hints.setdefault(hint, position)
        if step.kind == "choice" and isinstance(step.answer, str):
            answer = " ".join(step.answer.casefold().split())
            if answer in answers:
                faults.append(
                    f"step {position}: the right option is the same as step "
                    f"{answers[answer]}'s, so it can be answered by matching. Ask something new."
                )
            answers.setdefault(answer, position)
    return faults


_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _unseen_faults(problem: Problem) -> list[str]:
    """A template's number or word that changes between versions but never shows
    where a student looks before answering (the title, the question, the steps, the
    options, the items to order, the graph), so every version looks the same while
    the answers may not. A worked-out value that shows counts for the numbers in its
    formula. Found in the first real run (2026-12-13): the blind solver cannot see
    it, since it reads only the question."""
    if not is_template(problem):
        return []
    texts = [problem.title, problem.prompt]
    for step in problem.steps:
        texts += [step.prompt, *(step.options or [])]
        if step.kind == "order" and isinstance(step.answer, list):
            texts += step.answer
    shown = set().union(*(blank_names(text) for text in texts))
    known = [*problem.numbers, *problem.values]
    if problem.graph is not None:
        shown |= blank_names(problem.graph.x_label) | blank_names(problem.graph.y_label)
        for point in problem.graph.points:
            shown |= {
                name for item in point if isinstance(item, str) for name in _uses(item, known)
            }
    growing = True
    while growing:  # a shown value shows what its formula uses, and so on
        before = len(shown)
        for name, formula in problem.values.items():
            if name in shown:
                shown |= _uses(formula, known)
        growing = len(shown) > before
    words = dict.fromkeys(word for setting in problem.settings for word in setting)
    faults = []
    for name, kind in [*((n, "number") for n in problem.numbers), *((w, "word") for w in words)]:
        if name not in shown:
            faults.append(
                f"problem: the {kind} {{{name}}} changes between versions but never shows in "
                "the question, the steps or the options, so every version looks the same "
                f"to a student. Put {{{name}}} in the text where that {kind} belongs."
            )
    return faults


def _uses(formula: str, known: list[str]) -> set[str]:
    """The names a formula uses, read the way the course checker reads it, so "0.5mv^2"
    uses m and v. A formula that cannot be read uses nothing (the checker reports it)."""
    try:
        return names_in(parse(formula, known))
    except FormulaError:
        return set(_NAME.findall(formula)) & set(known)


def _hint_faults(problem: Problem) -> list[str]:
    """A hint that shows its own step's answer: a number step's number, or a choice
    step's right option word for word. Reported once per step, at the first variant
    where it happens."""
    variants = range(1, TEMPLATE_VARIANTS + 1) if is_template(problem) else [None]
    found: dict[int, str] = {}  # step position -> its fault
    for variant in variants:
        try:
            filled = fill_problem(problem, variant)
        except FormulaError:
            return [f"problem: variant {variant} cannot be filled in."]
        for position, step in enumerate(filled.steps, start=1):
            if position in found:
                continue
            where = f" in variant {variant}" if variant is not None else ""
            shown = _number_shown(step, filled.prompt)
            if shown is not None:
                found[position] = (
                    f"step {position}: the hint shows the answer ({shown}){where}; "
                    "say how to work it out instead."
                )
            elif _names_right_option(step):
                found[position] = (
                    f"step {position}: the hint names the right option{where}; "
                    "point to the idea instead."
                )
    return [found[position] for position in sorted(found)]


def _number_shown(step: Step, prompt: str) -> str | None:
    """The answer of a step as it appears in the hint, or None. For a number step, any
    number in the hint within 0.5% of the answer, however it is written (−240, -240,
    240.0, 1,400, 1.4e3); a number already given in the question gives nothing away.
    For an expression step, a formula after "=" in the hint that equals the answer."""
    if step.kind == "expression" and isinstance(step.answer, str):
        return _formula_shown(step)
    if step.kind != "number" or type(step.answer) not in (int, float):
        return None
    given = _numbers_in(prompt)
    for text, value in _numbers_in(step.hint).items():
        if _close(value, step.answer) and not any(_close(value, g) for g in given.values()):
            return text
    return None


_NUMBER = re.compile(
    r"(?<![\w.])[-−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-−]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
)


def _numbers_in(text: str) -> dict[str, float]:
    """Every number written in `text`, as written -> its value."""
    found = {}
    for match in _NUMBER.finditer(text):
        written = match.group()
        found[written] = float(written.replace(",", "").replace("−", "-"))
    return found


def _close(value: float, answer: float) -> bool:
    return abs(value - answer) <= max(abs(answer) * 0.005, 1e-9)


def _formula_shown(step: Step) -> str | None:
    """A formula after "=" in an expression step's hint that equals its answer."""
    symbols = list(step.symbols or [])
    for piece in re.split(r"=", step.hint)[1:]:
        candidate = re.split(r"[;,]|\.(?:\s|$)", piece, maxsplit=1)[0].strip()
        try:
            if candidate and equivalent(candidate, str(step.answer), symbols):
                return candidate
        except (FormulaError, ArithmeticError, ValueError):
            continue
    return None


def _names_right_option(step: Step) -> bool:
    """Whether a choice step's hint quotes the right option, and no wrong one (a hint
    that lists every option gives nothing away)."""
    if step.kind != "choice" or not isinstance(step.answer, str):
        return False
    hint = step.hint.casefold()
    wrong = [option for option in step.options or [] if option != step.answer]
    return step.answer.casefold() in hint and not any(o.casefold() in hint for o in wrong)


_QUOTED = re.compile(r'["“”]([^"“”]+)["“”]')
# Single quotes too: curly ones, and straight ones that are not apostrophes (not inside
# or at the end of a word).
_SINGLE_QUOTED = re.compile(r"‘([^‘’]+)’|(?<![\w'])'([^'\"]+?)'(?![\w'])")
_ELLIPSIS = re.compile(r"\.\.\.|…|\[[^\]]*\]")


def quote_faults(problem: Problem, source: Source | None) -> list[str]:
    """Quotations in a problem built around a source that are not word for word in it:
    an AI can put words in a real person's mouth. Text in double quotes of at least
    QUOTE_WORDS words counts as a quotation; "..." or [...] inside one may skip words,
    and each part must then be in the source. Capitals, spacing, quote marks and the
    punctuation at the ends of a part do not count."""
    if source is None:
        return []
    # A source's own title or author in quotes is not a quotation of its text.
    allowed = [f" {_plain(text)} " for text in (source.text, source.title, source.author)]
    texts: list[tuple[str, str]] = [("problem", problem.title), ("problem", problem.prompt)]
    for position, step in enumerate(problem.steps, start=1):
        where = f"step {position}"
        texts += [(where, step.prompt), (where, step.hint), (where, step.explanation or "")]
        texts += [(where, option) for option in step.options or []]
        texts += [(where, why) for why in (step.feedback or {}).values()]
        if step.kind == "order" and isinstance(step.answer, list):
            texts += [(where, item) for item in step.answer]
    faults: dict[str, None] = {}
    for where, text in texts:
        for quoted in _quotations(text):
            if not any(_quoted_in(quoted, where_ok) for where_ok in allowed):
                faults[
                    f'{where}: the quotation "{quoted.strip()}" is not word for word in the '
                    "source. Quote the source exactly, or say it in your own words without "
                    "quotation marks."
                ] = None
    return list(faults)


def _quotations(text: str) -> list[str]:
    """The quotations in a text: what is in double or single quotes and is at least
    QUOTE_WORDS words long."""
    quotes = _QUOTED.findall(text)
    quotes += [curly or straight for curly, straight in _SINGLE_QUOTED.findall(text)]
    return [quoted for quoted in quotes if len(_WORD.findall(quoted)) >= QUOTE_WORDS]


def _quoted_in(quoted: str, padded: str) -> bool:
    """Whether a quotation is word for word in `padded` (plain words with a space at
    each end), allowing "..." or [...] gaps. Whole words only: "despot" is not a
    quotation of "despotism"."""
    parts = [f" {_plain(part)} " for part in _ELLIPSIS.split(quoted)]
    return all(part in padded for part in parts if part.strip())


def _cites_source(step: Step, source: Source) -> bool:
    """Whether a step's explanation quotes the source's own words, the words that show
    the answer: a question answered from the text (decided 2026-12-14)."""
    padded = f" {_plain(source.text)} "
    return any(_quoted_in(quoted, padded) for quoted in _quotations(step.explanation or ""))


def _plain(text: str) -> str:
    """Text as lowercase words and digits with single spaces, for comparing quotes."""
    return " ".join(word.casefold() for word in _WORD.findall(text.replace("’", "'")))


# A quotation this many words or longer of the words written on a picture shows the
# step was answered from the picture (decided 2026-12-16). Shorter ones, like a single
# label, are left to the solve without the picture.
PICTURE_QUOTE_WORDS = 3


def _cites_picture(step: Step, picture: Picture) -> bool:
    """Whether a step's explanation quotes the words written on the picture (its
    labels, captions and speech bubbles, which the AI that looked at it copied in
    quotes into `shows`), never the AI's own description of it."""
    written = [f" {_plain(words)} " for words in _QUOTED.findall(picture.shows)]
    return any(
        len(_WORD.findall(quoted)) >= PICTURE_QUOTE_WORDS
        and any(_quoted_in(quoted, padded) for padded in written)
        for quoted in _QUOTED.findall(step.explanation or "")
    )


def source_needed_faults(ai: AIClient, problem: Problem, source: Source | None) -> list[str]:
    """Check b for sources: more than half the steps must need the source, or the
    problem practices recall, not reading it. A step needs it when the blind solver,
    trying the problem NO_SOURCE_TRIES times with the source taken away, gets it wrong
    at least once or only ever guesses it, or when its explanation quotes the source's
    words that show the answer. The quote counts too because the solver knows famous
    documents by heart:
    it answered "According to Article II, which powers does each state keep?" with no
    source, which a student cannot (found in the first US History run, 2026-12-14)."""
    if source is None:
        return []
    cites = [_cites_source(step, source) for step in problem.steps]
    if sum(cites) * 2 > len(problem.steps):
        return []  # enough steps are answered from the text: no need to ask
    right_every_time = _right_every_time(
        ai,
        problem,
        "Solve this problem. It is given as JSON, the way a student sees it. Its source "
        "is not shown: answer from what you know.",
    )
    needless = [
        n
        for n, (right, cited) in enumerate(zip(right_every_time, cites, strict=True), start=1)
        if right and not cited
    ]
    if len(needless) * 2 <= len(problem.steps):
        return []
    listed = ", ".join(map(str, needless))
    return [
        f"problem: a solver who never saw the source still got steps {listed} right, and "
        "their explanations quote nothing from it, so they test what a student already "
        "knows, not the source. Ask about what this source says, who made it and why, or "
        "how it fits its time, and in each explanation quote the source's words that "
        "show the answer."
    ]


def picture_needed_faults(ai: AIClient, problem: Problem, picture: Picture | None) -> list[str]:
    """Check b for pictures, like source_needed_faults: the blind solver tries the
    problem NO_SOURCE_TRIES times with the picture taken away (no image, alt text or
    what was seen in it), but with the caption a student reads under it (its title,
    maker and date), so a step answered from the caption alone counts as not needing
    the picture (review, 2026-12-16). A step it gets right every time, and knows at
    least once, does not need the picture. When more than half the steps do not, the
    text gives away what the picture shows, or asks what a student knows anyway
    (decided 2026-12-16). As with sources, a step whose explanation
    quotes the words written on the picture needs it too: the solver knows famous
    cartoons by heart (real run, 2026-12-16)."""
    if picture is None:
        return []
    cites = [_cites_picture(step, picture) for step in problem.steps]
    if sum(cites) * 2 > len(problem.steps):
        return []  # enough steps are answered from the picture: no need to ask
    right_every_time = _right_every_time(
        ai,
        problem,
        "Solve this problem. It is given as JSON, the way a student sees it. Its picture "
        "is not shown: answer from the text, the picture's caption and what you know.",
        picture,
    )
    needless = [
        n
        for n, (right, cited) in enumerate(zip(right_every_time, cites, strict=True), start=1)
        if right and not cited
    ]
    if len(needless) * 2 <= len(problem.steps):
        return []
    listed = ", ".join(map(str, needless))
    # Only words long enough to count can be quoted: a one-word label cannot.
    quotable = any(
        len(_WORD.findall(words)) >= PICTURE_QUOTE_WORDS for words in _QUOTED.findall(picture.shows)
    )
    quote = (
        " Where the picture's words show the answer, quote the ones that do in the step's "
        "explanation."
        if quotable
        else ""
    )
    return [
        f"problem: a solver who never saw the picture still got steps {listed} right, so "
        "they do not need the picture. Make each answer rest on a detail only the picture "
        "shows: point to a part by its mark or place (the part marked 4, the figure on the "
        "left), never by its name, and ask something whose answer changes with which part "
        "it is. Do not give that detail in the text, in another step, or in anything the "
        "picture's title says." + quote
    ]


def _right_every_time(
    ai: AIClient, problem: Problem, ask: str, picture: Picture | None = None
) -> list[bool]:
    """For each step, whether the solver got it right on every one of NO_SOURCE_TRIES
    tries, and knew it at least once, seeing the problem with no source, and with only
    the caption of `picture` (never the picture itself). `ask` opens the request. The
    solver is told to answer even when it cannot tell, so a lucky guess proves nothing
    (review, 2026-12-22); one that does not say it guessed is taken to know."""
    template = is_template(problem)
    right_every_time = [True] * len(problem.steps)
    known = [False] * len(problem.steps)
    for variant in SOLVE_VARIANTS[:NO_SOURCE_TRIES]:
        filled = fill_problem(problem, variant if template else None)
        view = student_view(filled)
        if picture is not None:
            view["picture"] = picture_view(picture) | {"note": "The picture itself is not shown."}
        user = f"{ask} {prompts.BASIS_RULE}\n\nProblem:\n"
        user += json.dumps(view, ensure_ascii=False, indent=1)
        reply = ai.ask("solve", prompts.SOLVER_SYSTEM, user, prompts.solver_schema(basis=True))
        given = reply.get("steps") if isinstance(reply, dict) else None
        given = given if isinstance(given, list) else []
        for index, step in enumerate(filled.steps):
            entry = given[index] if index < len(given) else None
            answer = entry.get("answer") if isinstance(entry, dict) else None
            if answer is None or not (can_read(step, answer) and check_answer(step, answer)):
                right_every_time[index] = False
            elif entry.get("basis") != "guessed":
                known[index] = True
    return [right and knew for right, knew in zip(right_every_time, known, strict=True)]


def source_view(source: Source | None) -> dict | None:
    """A source as the student sees it: who made it, when, and its words."""
    if source is None:
        return None
    return {
        "title": source.title,
        "author": source.author,
        "date": source.date,
        "text": source.text,
    }


def picture_view(picture: Picture | None) -> dict | None:
    """A picture as the student sees it beside the problem: its title and credit. Never
    its alt text or what an AI saw in it, so a solver must look at the picture itself."""
    if picture is None:
        return None
    return {
        "title": picture.title,
        "author": picture.author,
        "date": picture.date,
        "note": "The picture is shown with the problem.",
    }


def student_view(
    problem: Problem, source: Source | None = None, picture: Picture | None = None
) -> dict:
    """What a student sees of an already filled-in problem, and nothing more: no
    answer, hint, explanation or feedback. `source` is the problem's source, if any,
    and `picture` its picture (whose image goes to the AI beside this view).
    Options and order items are sorted, so their order gives nothing away; order items
    that sort into the right order are moved round by one, since the page never shows
    them in the right order."""
    steps = []
    for position, step in enumerate(problem.steps, start=1):
        shown: dict = {"position": position, "prompt": step.prompt, "kind": step.kind}
        if step.kind == "choice":
            shown["options"] = sorted(step.options or [])
        elif step.kind == "order" and isinstance(step.answer, list):
            items = sorted(step.answer)
            if len(items) > 2 and items == step.answer:
                # Never the right order, as on the page (api._shuffled).
                items = items[1:] + items[:1]
            shown["items"] = items
        elif step.kind == "expression":
            shown["symbols"] = list(step.symbols or [])
        steps.append(shown)
    graph = None
    if problem.graph is not None:
        graph = problem.graph.model_dump()
    view = {"title": problem.title, "prompt": problem.prompt, "graph": graph, "steps": steps}
    if source is not None:
        view["source"] = source_view(source)
    if picture is not None:
        view["picture"] = picture_view(picture)
    return view


def resolve_faults(
    ai: AIClient,
    problem: Problem,
    source: Source | None = None,
    picture: Picture | None = None,
    image: Image | None = None,
) -> list[str]:
    """Check b: a second AI solves the problem seeing only what a student sees (with
    the picture's `image`, when the problem is built on one), once
    for each of SOLVE_VARIANTS, and must reach the stored answer of every step. Every
    disagreement is a fault: either the stored answer is wrong, or the question does
    not say enough to reach it. The solver's answers are read by the same rules as a
    student's (checking.py), so an answer in an odd form is a fault, not a crash."""
    template = is_template(problem)
    images = [image] if picture is not None and image is not None else []
    saw = "the question and its picture" if images else "the question"
    faults = []
    for number, variant in enumerate(SOLVE_VARIANTS, start=1):
        filled = fill_problem(problem, variant if template else None)
        where = f"variant {variant}" if template else f"try {number}"
        view = student_view(filled, source, picture if images else None)
        user = (
            "Solve this problem. It is given as JSON, the way a student sees it.\n\n"
            "Problem:\n" + json.dumps(view, ensure_ascii=False, indent=1)
        )
        reply = ai.ask("solve", prompts.SOLVER_SYSTEM, user, prompts.solver_schema(), images=images)
        given = reply.get("steps") if isinstance(reply, dict) else None
        given = given if isinstance(given, list) else []
        for position, step in enumerate(filled.steps, start=1):
            entry = given[position - 1] if position <= len(given) else None
            if not isinstance(entry, dict) or "answer" not in entry:
                faults.append(f"{where}, step {position}: the solver gave no answer.")
                continue
            answer = entry["answer"]
            if can_read(step, answer) and check_answer(step, answer):
                continue
            fault = (
                f"{where}, step {position}: a solver who saw only {saw} answered "
                f"{_shown(answer)}; the stored answer is {_stored(step)}."
            )
            work = str(entry.get("work") or "").strip()
            if work:
                cut = work if len(work) <= _WORK_SHOWN else work[:_WORK_SHOWN].rstrip() + "..."
                fault += f" Its working: {cut}"
            faults.append(fault)
    return faults


def _shown(answer: object) -> str:
    """The solver's answer, quoted for a fault."""
    if isinstance(answer, list):
        return "'" + " → ".join(str(item) for item in answer) + "'"
    return f"'{answer}'"


def _stored(step: Step) -> str:
    """A step's stored answer as a person reads it."""
    if isinstance(step.answer, list):
        return " → ".join(step.answer)
    if step.kind == "number" and type(step.answer) in (int, float):
        return show_number(step.answer)
    return str(step.answer)


def _version_view(problem: Problem, variant: int) -> dict:
    """One version's question, step answers and explanations, for the reviewer to
    compare with version 1."""
    filled = fill_problem(problem, variant)
    steps = list(enumerate(filled.steps, start=1))
    return {
        "version": variant,
        "prompt": filled.prompt,
        "answers": {f"step {n}": step.answer for n, step in steps},
        "explanations": {f"step {n}": step.explanation for n, step in steps},
    }


def review_faults(
    ai: AIClient,
    problem: Problem,
    lesson: Lesson,
    siblings: list[Problem],
    course_title: str = "",
    source: Source | None = None,
    picture: Picture | None = None,
    image: Image | None = None,
    skills: str = "",
) -> list[str]:
    """Check d: one AI call grades the whole problem (answers, hints and explanations
    included) against the rubric in prompts.py, knowing the course, the lesson, and
    the lesson's other problems (`siblings`), so it can judge the level and whether
    this problem is a new idea. It sees the abilities and `skills` (the text the writer
    got) a step may be tagged with, by name, so it can judge the tags. A problem built on
    a picture is sent with the picture's `image` and record, and is also scored on
    prompts.PICTURE_RUBRIC. A fault for every item under PASS_SCORE, with the reviewer's
    note; an item it did not score counts as 1."""
    filled = fill_problem(problem, 1)
    shown: dict = {"problem": filled.model_dump(exclude_none=True, exclude={"id", "generated"})}
    if source is not None:
        shown["source"] = source_view(source) | {"credit": source.credit}
    items = dict(prompts.RUBRIC)
    images = []
    if picture is not None and image is not None:
        shown["picture"] = {
            "title": picture.title,
            "author": picture.author,
            "date": picture.date,
            "licence": picture.licence,
            "what_it_shows": picture.shows,
            "alt": picture.alt,
            "note": "The picture itself is attached. Judge by what you see in it.",
        }
        items |= prompts.PICTURE_RUBRIC
        images = [image]
    if is_template(problem):
        shown["versions"] = {
            "numbers": {name: span.model_dump() for name, span in problem.numbers.items()},
            "settings": problem.settings,
            "worked_out_values": problem.values,
            # Without these, the first real run's reviewer read version 1's answers as
            # fixed numbers and failed a sound problem (2026-12-13).
            "how_versions_work": (
                "The problem above is version 1. Each version picks new numbers and words "
                "from the ranges here, then works out every answer from its formula, so "
                "the answers always fit that version's numbers. Another version is shown "
                "for comparison."
            ),
            "answers_worked_out_from": {
                f"step {position}": step.answer
                for position, step in enumerate(problem.steps, start=1)
                if step.kind == "number" and isinstance(step.answer, str)
            },
            "another_version": _version_view(problem, SOLVE_VARIANTS[1]),
        }
    others = [
        {"title": fill_problem(p, 1).title, "prompt": fill_problem(p, 1).prompt} for p in siblings
    ]
    rubric = "\n".join(f"- {item}: {question}" for item, question in items.items())
    user = (
        f"Course: {course_title or 'not given'}\n"
        f"Lesson: {lesson.title}\n"
        "What the lesson teaches:\n"
        + "\n".join(f"- {note}" for note in lesson.notes)
        + "\n\nWhat a step may be tagged with.\n"
        + (f"{skills}\n" if skills else "")
        + prompts.abilities_text()
        + f"\n\nRubric:\n{rubric}\n\n"
        "The lesson's other problems:\n"
        + (json.dumps(others, ensure_ascii=False, indent=1) if others else "none yet")
        + "\n\nThe problem to review:\n"
        + json.dumps(shown, ensure_ascii=False, indent=1)
    )
    reply = ai.ask(
        "review", prompts.REVIEW_SYSTEM, user, prompts.review_schema(items), images=images
    )
    scores = reply.get("scores") if isinstance(reply, dict) else None
    notes = reply.get("notes") if isinstance(reply, dict) else None
    scores = scores if isinstance(scores, dict) else {}
    notes = notes if isinstance(notes, dict) else {}
    faults = []
    for item in items:
        score = scores.get(item)
        if not isinstance(score, int) or isinstance(score, bool) or not 1 <= score <= 5:
            faults.append(f"review, {item} (1/5): the reviewer gave no score.")
        elif score < PASS_SCORE:
            note = str(notes.get(item) or "").strip() or "no note given."
            faults.append(f"review, {item} ({score}/5): {note}")
    return faults
