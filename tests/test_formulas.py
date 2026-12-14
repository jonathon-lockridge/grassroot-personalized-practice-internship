"""Checks for reading and comparing formulas (formulas.py, decided 2026-11-27)."""

import math

import pytest

from practice_engine.formulas import (
    FormulaError,
    equivalent,
    evaluate,
    fill,
    from_latex,
    parse,
    pretty,
    show_number,
    to_latex,
)

NAMES = ["F", "theta", "mu", "m", "g", "d", "v0", "beta", "alpha", "D", "h"]


@pytest.mark.parametrize(
    "typed",
    [
        "sqrt(2*g*h)",
        "sqrt(2gh)",
        "√(2gh)",
        "(2*g*h)^(1/2)",
        "(2gh)**0.5",
        "sqrt(2) * sqrt(g h)",
    ],
)
def test_the_same_formula_typed_many_ways_is_right(typed: str) -> None:
    assert equivalent(typed, "sqrt(2*g*h)", NAMES)


@pytest.mark.parametrize("typed", ["sqrt(g*h)", "2*g*h", "sqrt(2*g)*h", "-sqrt(2gh)"])
def test_a_different_formula_is_wrong(typed: str) -> None:
    assert not equivalent(typed, "sqrt(2*g*h)", NAMES)


def test_greek_letters_and_side_by_side_names_are_read() -> None:
    answer = "sqrt(2*d*(F*cos(theta) - mu*(m*g - F*sin(theta)))/m)"

    assert equivalent("sqrt(2d(Fcosθ − μ(mg − Fsinθ))/m)", answer, NAMES)
    assert not equivalent("sqrt(2d(Fcosθ − μmg)/m)", answer, NAMES)  # forgot the lift
    assert equivalent("(3mv0²/(2β))^(1/3)", "(3*m*v0^2/(2*beta))^(1/3)", NAMES)


@pytest.mark.parametrize(
    ("typed", "words"),
    [
        ("__import__('os')", "not one of the symbols"),
        ("m; g", "cannot be used"),
        ("import os", "not one of the symbols"),
        ("x + 1", "not one of the symbols"),
        ("(m + g", "bracket is not closed"),
        ("m + g)", "closing bracket"),
        ("m +", "stops too early"),
        ("", "empty"),
        ("m" * 400, "too long"),
    ],
)
def test_anything_that_is_not_arithmetic_is_refused_plainly(typed: str, words: str) -> None:
    with pytest.raises(FormulaError, match=words):
        parse(typed, NAMES)


def test_impossible_values_are_a_formula_error_not_a_crash() -> None:
    with pytest.raises(FormulaError):
        evaluate(parse("sqrt(m - 10)", NAMES), {"m": 1})
    with pytest.raises(FormulaError):
        evaluate(parse("m/(g - g)", NAMES), {"m": 1, "g": 9.8})
    with pytest.raises(FormulaError):
        evaluate(parse("m^9999", NAMES), {"m": 2})


def test_a_name_written_in_front_is_skipped() -> None:
    assert equivalent("v = sqrt(2gh)", "sqrt(2*g*h)", NAMES)
    assert equivalent("v₀=√(2gh)", "sqrt(2*g*h)", NAMES)


def test_pretty_shows_a_formula_as_a_student_reads_it() -> None:
    assert pretty("(3*m*v0^2/(2*beta))^(1/3)") == "(3·m·v₀²/(2·β))^(1/3)"
    assert pretty("sqrt(2*d*(F*cos(theta) - mu*m*g)/m)") == "√(2·d·(F·cos(θ) − μ·m·g)/m)"


def test_powers_and_signs_follow_the_usual_order() -> None:
    values = {"m": 3.0, "g": 2.0}
    assert evaluate(parse("-m^2", NAMES), values) == -9
    assert evaluate(parse("2^-1", NAMES), values) == 0.5
    assert evaluate(parse("m g^2", NAMES), values) == 12
    assert evaluate(parse("m/g/2", NAMES), values) == 0.75


def test_blanks_are_filled_with_numbers_as_physics_texts_write_them() -> None:
    values = {"m": 2.0, "x": 1.5, "W": -239.2, "v": 0.4864, "thing": "sled"}

    assert fill("A {m} kg {thing} moves {x} m", values) == "A 2.0 kg sled moves 1.5 m"
    assert fill("W = {W:.0f} J, v = {v}", values) == "W = −239 J, v = 0.486"
    with pytest.raises(FormulaError, match="no value"):
        fill("{nope}", values)


@pytest.mark.parametrize(
    ("x", "shown"),
    [
        (2, "2.0"),
        (0.5, "0.50"),
        (12, "12"),
        (1400, "1400"),
        (5.4772, "5.48"),
        (-0.6214, "−0.621"),
        (0, "0"),
    ],
)
def test_show_number(x: float, shown: str) -> None:
    assert show_number(x) == shown


# Found by a review, 2026-11-27.


def test_digits_after_a_name_multiply_it() -> None:
    assert equivalent("v2", "2*v", ["v"])
    assert equivalent("v√(2)", "v*sqrt(2)", ["v"])


def test_a_function_needs_brackets_except_sin_cos_tan_before_one_angle() -> None:
    with pytest.raises(FormulaError, match="Put brackets after sqrt"):
        parse("2√gh", NAMES)
    assert equivalent("F cos θ d", "F*cos(theta)*d", NAMES)


def test_a_number_with_two_points_is_refused() -> None:
    with pytest.raises(FormulaError, match="not a number"):
        parse("1.5.5", NAMES)


def test_a_long_run_of_letters_is_split_quickly() -> None:
    with pytest.raises(FormulaError):
        parse("mu" * 140 + "q", ["m", "u", "mu"])


def test_an_answer_defined_only_for_some_values_still_matches_itself() -> None:
    assert equivalent("sqrt(v^2 - 2gh)", "sqrt(v^2 - 2*g*h)", ["v", "g", "h"])


def test_bad_format_specs_and_minus_zero() -> None:
    with pytest.raises(FormulaError, match="not a number format"):
        fill("{m:d}", {"m": 2.5})
    assert fill("{a:.1f}", {"a": -0.04}) == "0.0"


@pytest.mark.parametrize(("x", "shown"), [(99.95, "100"), (1234.5, "1230"), (1e300, "1e+300")])
def test_show_number_rounds_to_three_figures_first(x: float, shown: str) -> None:
    assert show_number(x) == shown


# ---------- the math box (LaTeX) ----------


@pytest.mark.parametrize(
    ("typed", "answer", "names"),
    [
        # My tryout answer (2026-11-29): "/" in the math box makes one fraction.
        (r"\sqrt[3]{\frac{3mv0^2}{2\beta}}", "(3*m*v0^2/(2*beta))^(1/3)", ["m", "v0", "beta"]),
        (
            r"\left(\frac{3mv_{0}^{2}}{2\beta}\right)^{\frac13}",
            "(3*m*v0^2/(2*beta))^(1/3)",
            ["m", "v0", "beta"],
        ),
        (r"\sqrt{\frac{2Fd}{m}}", "sqrt(2*F*d/m)", ["F", "d", "m"]),
        (r"v=\sqrt{\frac{2Fd}{m}}", "sqrt(2*F*d/m)", ["F", "d", "m"]),
        (
            r"\sqrt{\frac{2d\left(F\cos\theta-\mu\left(mg-F\sin\theta\right)\right)}{m}}",
            "sqrt(2*d*(F*cos(theta)-mu*(m*g-F*sin(theta)))/m)",
            ["F", "theta", "mu", "m", "g", "d"],
        ),
        (r"\frac12mv^2", "0.5*m*v^2", ["m", "v"]),
        (r"Fd\cos\left(\theta\right)", "F*d*cos(theta)", ["F", "d", "theta"]),
        (r"2\cdot F\times d", "2*F*d", ["F", "d"]),
        (r"\frac{\alpha D^3}{3}", "alpha*D^3/3", ["alpha", "D"]),
    ],
)
def test_the_math_box_latex_is_read(typed: str, answer: str, names: list[str]) -> None:
    assert equivalent(typed, answer, names)


def test_a_math_box_fraction_keeps_its_bottom_together() -> None:
    # As plain text, 3m/2b means (3m/2)·b; drawn as a fraction it means 3m/(2b).
    assert equivalent(r"\frac{3m}{2b}", "3*m/(2*b)", ["m", "b"])
    assert not equivalent(r"\frac{3m}{2b}", "3*m/2*b", ["m", "b"])


@pytest.mark.parametrize(
    ("typed", "message"),
    [
        (r"\frac{1}{\placeholder{}}", "still empty"),
        (r"\int x", "cannot be used"),
        (r"\frac{1}{2", "not closed"),
        (r"x_{\frac12}", "must be plain"),
    ],
)
def test_math_box_latex_that_cannot_be_read_says_why(typed: str, message: str) -> None:
    with pytest.raises(FormulaError, match=message):
        parse(typed, ["x"])


@pytest.mark.parametrize(
    ("formula", "names"),
    [
        ("(3*m*v0^2/(2*beta))^(1/3)", ["m", "v0", "beta"]),
        ("sqrt(2*d*(F*cos(theta)-mu*(m*g-F*sin(theta)))/m)", ["F", "theta", "mu", "m", "g", "d"]),
        ("alpha*D^3/3", ["alpha", "D"]),
        ("0.5*m*v^2 - 2*m", ["m", "v"]),
        ("-(a+b)^2", ["a", "b"]),
        ("2*3*x", ["x"]),
    ],
)
def test_to_latex_reads_back_as_the_same_formula(formula: str, names: list[str]) -> None:
    assert equivalent(to_latex(formula, names), formula, names)


def test_to_latex_looks_like_math() -> None:
    assert to_latex("sqrt(2*F*d/m)", ["F", "d", "m"]) == r"\sqrt{\frac{2Fd}{m}}"
    assert to_latex("(3*m*v0^2/(2*beta))^(1/3)", ["m", "v0", "beta"]) == (
        r"\sqrt[3]{\frac{3mv_{0}^{2}}{2\beta }}"
    )


def test_a_plain_subscript_from_the_math_box_is_read() -> None:
    # The math box writes v_0 with no braces, so "_" alone must mean LaTeX too.
    assert equivalent("x_0+v_0t", "x0 + v0*t", ["x0", "v0", "t"])


def test_to_latex_keeps_brackets_where_the_reader_needs_them() -> None:
    assert equivalent(to_latex("exp(x)", ["x"]), "exp(x)", ["x"])
    assert to_latex("omega0*t", ["omega0", "t"]) == r"\omega _{0}t"


def test_a_root_of_a_number_that_is_not_ordinary_is_a_plain_error() -> None:
    # (F-5)^0.5 is not an ordinary number when F < 5, and sqrt of it used to crash.
    with pytest.raises(FormulaError, match="cannot be worked out|ordinary number"):
        evaluate(parse("sqrt((F-5)^0.5)", ["F"]), {"F": 1.0})


def test_a_blank_with_thousands_commas_is_filled() -> None:
    assert fill("{m:,}", {"m": 1600.0}) == "1,600.0"


def test_sin_before_a_number_needs_brackets() -> None:
    # "sin 2θ" could mean sin(2)·θ or sin(2θ), so the reader asks instead of guessing.
    with pytest.raises(FormulaError, match="Put brackets after sin"):
        parse("sin 2theta", ["theta"])
    assert equivalent(r"\sin\left(2\theta\right)", "sin(2*theta)", ["theta"])


# e, the base of exponentials (first real AI run, 2026-12-13: an answer with exp(...)
# could only be typed as "exp", which no student types)


@pytest.mark.parametrize(
    "typed",
    [
        "F0*L*(1-exp(-D/L))",
        "F0*L*(1-e^(-D/L))",
        "F0 L (1 - e^(-D/L))",
        "F0*L - F0*L*e^(-D/L)",
        "F0 L(1-e^{-\\frac{D}{L}})",  # from the page's math box
    ],
)
def test_e_to_a_power_is_read_as_the_exponential(typed: str) -> None:
    assert equivalent(typed, "F0*L*(1-exp(-D/L))", ["F0", "L", "D"])


def test_e_alone_is_the_number_e() -> None:
    assert evaluate(parse("2e", []), {}) == pytest.approx(2 * 2.718281828459045)


def test_a_given_symbol_called_e_stays_that_symbol() -> None:
    # In a problem about charge, e may be a given symbol: then it is not 2.718...
    assert evaluate(parse("e*V", ["e", "V"]), {"e": 3.0, "V": 2.0}) == 6.0
    assert not equivalent("e*V", "exp(1)*V", ["e", "V"])


@pytest.mark.parametrize(
    "typed, value",
    [("8.99e9*q", 8.99e9), ("6.67e-11*q", 6.67e-11), ("1.6E-19*q", 1.6e-19), ("2e3*q", 2000.0)],
)
def test_scientific_notation_is_a_power_of_ten_not_eulers_e(typed, value) -> None:
    assert evaluate(parse(typed, ["q"]), {"q": 1.0}) == pytest.approx(value)


def test_e_on_its_own_or_before_a_power_is_eulers_e() -> None:
    assert evaluate(parse("2e", []), {}) == pytest.approx(2 * math.e)
    assert evaluate(parse("xe^x", ["x"]), {"x": 1.0}) == pytest.approx(math.e)
    assert evaluate(parse("2e-x", ["x"]), {"x": 1.0}) == pytest.approx(2 * math.e - 1)


def test_a_name_nobody_gave_is_refused_not_spelled_out_with_e() -> None:
    with pytest.raises(FormulaError, match="theta"):
        parse("theta", ["t", "h", "a"])


def test_e_is_shown_as_e_and_tiny_numbers_as_powers_of_ten() -> None:
    assert to_latex("e^(-x/L)", ["x", "L"]) == "e^{\\frac{-x}{L}}"
    assert to_latex("1.6e-19*q", ["q"]) == "1.6\\times 10^{-19}q"


def test_the_math_box_e_key_is_read_as_e() -> None:
    formula = from_latex("\\exponentialE^{-\\frac{D}{L}}")
    assert evaluate(parse(formula, ["D", "L"]), {"D": 1.0, "L": 1.0}) == pytest.approx(1 / math.e)


def test_e_may_start_or_end_a_run_of_letters_but_not_sit_inside_one() -> None:
    import math

    assert evaluate(parse("ex", ["x"]), {"x": 2}) == pytest.approx(2 * math.e)
    assert evaluate(parse("emc", ["m", "c"]), {"m": 2, "c": 3}) == pytest.approx(6 * math.e)
    assert evaluate(parse("2e - 1", []), {}) == pytest.approx(2 * math.e - 1)
    with pytest.raises(FormulaError):
        parse("theta", ["t", "h", "a"])


def test_a_shown_formula_with_e_reads_back_the_same() -> None:
    for text in ["e*x", "e*x*e", "x*e^x"]:
        shown = to_latex(text, ["x"])
        assert equivalent(from_latex(shown), text, ["x"]), shown
