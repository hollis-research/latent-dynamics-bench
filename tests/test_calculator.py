"""The calculator: arithmetic for entrants, and nothing more than arithmetic."""

from __future__ import annotations

import math

import numpy as np
import pytest

from organon.labos.calculator import (
    MAX_RETURNED_VALUES,
    CalculatorError,
    compute,
    evaluate_expression,
)


def _value(expression: str, **names):
    return compute(expression, names).as_dict()


@pytest.mark.parametrize(("expression", "reason"), [
    ("rfft_magnitude(x, 8)", "expected 1, received 2"),
    ("rfftfreq(8)", "expected 2, received 1"),
    ("stack(x, 1)", "stack inputs have unequal row counts"),
])
def test_public_call_errors_report_arity_or_row_mismatch(expression, reason):
    with pytest.raises(CalculatorError, match=reason):
        _value(expression, x=[1, 2, 3])


@pytest.mark.parametrize(("program", "reason"), [
    ("1\nx\x00", "null character in source at line 2, column 2"),
    ("x=1\rx\x00", "null character in source at line 2, column 2"),
    ("x=1\r\nx\ud800", "invalid source character at line 2, column 2"),
    ("x\ud800", "invalid source character at line 1, column 2"),
])
def test_parser_refusals_report_character_location(program, reason):
    with pytest.raises(CalculatorError, match=reason):
        compute(program, {})


def test_nested_expression_reports_evaluator_location(monkeypatch):
    from organon.labos.calculator import _Evaluator

    def exhausted(self, node):
        raise RecursionError

    monkeypatch.setattr(_Evaluator, "visit_UnaryOp", exhausted)
    with pytest.raises(CalculatorError, match=r"UnaryOp at line 1, byte column 1: expression nesting"):
        compute("-1", {})


def test_a_fit_that_was_impossible_by_hand_is_one_call() -> None:
    """The whole point: an entrant can now identify a linear map from its data.

    Nothing here tells anyone what to regress on what.  The calculator supplies
    the solve; deciding that the sensor record is a linear mixture of latent
    coordinates, and which columns stand for which, is the science and is left
    entirely to the entrant.
    """

    times = np.linspace(0.0, 4.0, 400)
    first = np.sin(2.0 * math.pi * 0.5 * times)
    second = np.cos(2.0 * math.pi * 1.3 * times)
    observed = 0.35 * first - 1.8 * second + 0.2

    result = _value(
        "lstsq(stack(ones(len(a)), a, b), y)",
        a=first.tolist(),
        b=second.tolist(),
        y=observed.tolist(),
    )

    assert result["values"] == pytest.approx([0.2, 0.35, -1.8], abs=1e-9)


def test_a_spectrum_can_be_taken_and_read() -> None:
    """Finding a line means computing one, not eyeballing 60000 rows of text."""

    times = np.linspace(0.0, 20.0, 2_000, endpoint=False)
    signal = np.sin(2.0 * math.pi * 1.55 * times)

    peak = _value(
        "rfftfreq(len(y), 0.01)[argmax(rfft_magnitude(y))]", y=signal.tolist()
    )

    assert peak["value"] == pytest.approx(1.55, abs=0.05)


def test_mode_frequencies_come_out_of_a_coupling_matrix() -> None:
    """Eigenvalues of a stiffness matrix, which is the whole L0 identification."""

    result = _value(
        "sqrt(eigvalsh(k)) / (2 * pi)",
        k=[[(2 * math.pi) ** 2, 0.0], [0.0, (2 * math.pi * 1.5) ** 2]],
    )

    assert result["values"] == pytest.approx([1.0, 1.5])


def test_results_are_bounded_however_large_the_computation() -> None:
    """A free action that can return an unbounded array is a context bug."""

    result = _value("linspace(0, 1, 5000)")

    assert result["size"] == 5_000
    assert result["truncated"] is True
    assert len(result["values"]) == MAX_RETURNED_VALUES


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('true')",
        "open('/etc/passwd')",
        "y.shape",
        "[x for x in range(3)]",
        "(lambda: 1)()",
        "eval('1+1')",
        "globals()",
    ],
)
def test_nothing_outside_the_whitelist_evaluates(expression: str) -> None:
    """No attributes, no comprehensions, no lambdas, no names but the bound ones."""

    with pytest.raises(CalculatorError):
        evaluate_expression(expression, {"y": np.zeros(3)})


def test_an_integer_bomb_does_not_hang_the_harness() -> None:
    """``9 ** 9 ** 9`` is a denial of service written in four characters.

    Large integer exponents evaluate in floating point, so they overflow to
    infinity in constant time and are refused at serialization instead of
    allocating a million-digit integer first.  Ordinary exponents are exact.
    """

    assert _value("2 ** 10")["value"] == 1024.0
    for bomb in ("9 ** 9 ** 9", "2 ** 4096", "10.0 ** 400"):
        with pytest.raises(CalculatorError):
            compute(bomb, {})


def test_an_expression_that_cannot_finish_is_an_error_not_a_crash() -> None:
    """Malformed work comes back as a refusal the agent can read and retry."""

    with pytest.raises(CalculatorError):
        compute("solve([[0.0, 0.0], [0.0, 0.0]], [1.0, 1.0])", {})
    with pytest.raises(CalculatorError):
        compute("mean(", {})
    with pytest.raises(CalculatorError):
        compute("nonexistent_function(1)", {})
    with pytest.raises(CalculatorError):
        compute("unbound_name + 1", {})


def test_complex_results_are_refused_rather_than_silently_flattened() -> None:
    """A magnitude and a phase are different numbers; the caller has to pick."""

    with pytest.raises(CalculatorError):
        compute("sqrt(array([-1.0]))", {})


def test_slicing_and_indexing_reach_only_the_caller_s_own_arrays() -> None:
    values = list(range(10))

    assert _value("y[3]", y=values)["value"] == 3.0
    assert _value("sum(y[2:5])", y=values)["value"] == 9.0
    assert _value("y[::2][1]", y=values)["value"] == 2.0


def test_named_intermediates_are_allowed_and_the_last_expression_is_the_result():
    """Both v13 frontier entrants wrote this on their first call, unprompted."""

    signal = [float(math.sin(0.3 * i)) for i in range(64)]
    peak = _value(
        "f = rfftfreq(len(c0), 0.01)\n"
        "m0 = rfft_magnitude(c0)\n"
        "f[argmax(m0[1:]) + 1]",
        c0=signal,
    )
    assert peak["value"] == pytest.approx(4.6875, abs=1e-9)

    # Semicolons work too, and an intermediate is usable more than once.
    fitted = compute(
        "n = len(y); d = stack(ones(n), arange(n)); lstsq(d, y)",
        {"y": [2.0 * i + 1.0 for i in range(8)]},
    )
    assert fitted.values == pytest.approx((1.0, 2.0), abs=1e-9)


@pytest.mark.parametrize(
    "program, reason",
    [
        ("lstsq = 1\nlstsq", "a built-in name cannot be shadowed and then called"),
        ("a = 1\na\nb = 2", "only the last statement may be an expression"),
        ("a, b = 1, 2\na", "an assignment names exactly one variable"),
        ("import os\n1", "imports are not statements this accepts"),
        ("for i in [1]:\n    pass\n1", "no control flow"),
        ("a = 1\n", "the program must end in an expression"),
        ("\n".join(f"a{i} = {i}" for i in range(40)) + "\na0", "statement budget"),
    ],
)
def test_only_assignments_and_a_final_expression_are_accepted(program, reason):
    with pytest.raises(CalculatorError):
        compute(program, {})


def test_the_statement_form_widens_nothing(monkeypatch):
    """An assignment binds a value the evaluator already computed."""

    # Attribute access, comprehensions and lambdas stay refused inside an
    # assignment exactly as they are inside a bare expression.
    for program in (
        "a = (1).real\na",
        "a = [x for x in [1, 2]]\na",
        "a = (lambda: 1)()\na",
        "a = __import__\na",
    ):
        with pytest.raises(CalculatorError):
            compute(program, {})


def test_archived_calculator_idioms_use_only_array_arithmetic():
    data = {"x": [3, 1, 4, 2]}
    assert _value("x[argsort(x)[::-1]]", **data)["values"] == [4, 3, 2, 1]
    assert _value("reshape(x, (2, 2))[:, 1]", **data)["values"] == [1, 2]
    assert _value("sum(reshape(x, 2, 2), axis=1)", **data)["values"] == [4, 6]
    assert _value("std(reshape(x, 2, 2), axis=0, ddof=0)", **data)["values"] == [0.5, 0.5]
    assert _value("reshape(x, -1)", **data)["values"] == data["x"]
    assert _value("rfftfreq(4, spacing=0.5)")["values"] == [0, 0.5, 1]
    assert _value("int(2.9) + atanh(0.5)")["value"] == pytest.approx(2 + math.atanh(0.5))
    assert _value("argsort = 7; argsort")["value"] == 7


@pytest.mark.parametrize(("expression", "error"), [
    ("m = reshape(arange(4), 2, 2)\nm[[1, 0]]", "List at line 2, byte column 3: index arrays"),
    ("x = arange(4)\nx[x[:2] > 0]", "Compare at line 2, byte column 3: mask length 2"),
    ("x = arange(4)\nx[[2, 4]]", "List at line 2, byte column 3: index vector outside"),
    ("x = arange(4)\nx[::0]", "Slice at line 2, byte column 3: slice step"),
    ("x = arange(4)\nsum(x, out=x)", "keyword at line 2, byte column 8: sum does not accept keyword out"),
    ("arange(4) + arange(3)", "Add failed for shapes (4,) and (3,)"),
    ("dot(arange(4), arange(3))", "argument shapes [(4,), (3,)]"),
    ("reshape(arange(4), (2,3))", "cannot reshape (4,) to (2, 3)"),
])
def test_numeric_errors_identify_the_failing_construct(expression, error):
    with pytest.raises(CalculatorError) as exception:
        compute(expression, {})
    assert error in str(exception.value)


@pytest.mark.parametrize("program", ["if x = 1: y", "sum(x axis=0)"])
def test_parser_diagnostic_reports_location_without_python_suggestions(program):
    with pytest.raises(CalculatorError, match=r"^Program invalid syntax at line 1, column [0-9]+$"):
        compute(program, {})
