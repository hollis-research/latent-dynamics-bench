"""v17.3 numeric surface, legacy compatibility and deterministic resource boundaries."""

import numpy as np
import pytest

from organon.labos import calculator, numpy_compute as numeric
from organon.tool_schema import agent_tools


def test_numpy_worker_uses_fresh_locals_and_numeric_only_results():
    args = {"x": [1, 2, 3, 4]}
    out = numeric.compute("v = np.fft.rfft(x); np.abs(v)", args)
    np.testing.assert_allclose(out.values, np.abs(np.fft.rfft(args["x"])))
    assert args == {"x": [1, 2, 3, 4]}
    with pytest.raises(calculator.CalculatorError, match="unknown name: v"):
        numeric.compute("v", args)
    with pytest.raises(calculator.CalculatorError, match="final result must be a real"):
        numeric.compute("np.fft.rfft(x)", args)
    with pytest.raises(calculator.CalculatorError, match="result is not finite"):
        numeric.compute("np.concatenate((np.ones(200),[np.inf]))", {})


def test_least_squares_eigendecomposition_slicing_and_legacy_compatibility():
    x = np.arange(8, dtype=float)
    y = 3 + 2 * x
    names = {"x": x, "y": y}
    for program in (
        "lstsq(stack(ones(len(x)), x),y)",
        "e=np.column_stack((np.ones(len(x)), x)); c,r,k,s=np.linalg.lstsq(e,y,rcond=None);c",
        "np.linalg.lstsq(np.stack((ones(len(x)),x),axis=1),y)[0]",
    ):
        np.testing.assert_allclose(numeric.compute(program, names).values, [3, 2])
    out = numeric.compute("a=[[0,-1],[1,0]];w,v=np.linalg.eig(a);abs(w)", {})
    np.testing.assert_allclose(out.values, [1, 1])
    out = numeric.compute("a=np.reshape(np.arange(12), (3,4)); a[a[:,0]>0,1:3].T", {})
    assert out.shape == (2, 2)
    assert out.values == (5, 9, 6, 10)
    assert numeric.compute("np.std(x)-std(x,ddof=0)", names).scalar == pytest.approx(0)
    assert numeric.compute("e=3; e+np.e", {}).scalar == pytest.approx(3 + np.e)
    assert numeric.compute("np=3; np+np.sum([2])", {}).scalar == 5


def test_schema_and_statement_caps_stay_versioned():
    old = {s["function"]["name"]: s for s in agent_tools(director=True, substrate_version="v17.2")}
    new = {s["function"]["name"]: s for s in agent_tools(director=True)}
    assert old.keys() == new.keys()
    assert [k for k in old if old[k] != new[k]] == ["compute"]
    assert "32 newline-" in old["compute"]["function"]["description"]
    assert "64 newline-" in new["compute"]["function"]["description"]
    at_limit = "e=0;" + "e=e+1;" * 62 + "e"
    assert numeric.compute(at_limit, {}).scalar == 62
    with pytest.raises(calculator.CalculatorError, match="statement limit 64"):
        numeric.compute("e=0;" + at_limit, {})
    with pytest.raises(calculator.CalculatorError, match="statement limit 32"):
        calculator.compute(at_limit, {})


def test_v174_source_and_syntax_limits_reach_the_isolated_worker():
    import ast

    prefix = "x=0;" * 63 + "np.sum(["
    overhead = sum(1 for _ in ast.walk(ast.parse(prefix + "1])"))) - 1
    ones = 2_400 - overhead

    def program(count):
        return (prefix + ",".join(["1"] * count) + "])").ljust(6_000)

    exact = program(ones)
    assert sum(1 for _ in ast.walk(ast.parse(exact))) == 2_400
    assert numeric.compute(exact, {}, substrate_version="v17.4").scalar == ones
    with pytest.raises(calculator.CalculatorError, match="2401 AST nodes, limit 2400"):
        numeric.compute(program(ones + 1), {}, substrate_version="v17.4")
    with pytest.raises(calculator.CalculatorError, match="6000 characters"):
        numeric.compute(exact + " ", {}, substrate_version="v17.4")
    with pytest.raises(calculator.CalculatorError, match="4000 characters"):
        numeric.compute(exact, {}, substrate_version="v17.3")
    with pytest.raises(calculator.CalculatorError, match="1200"):
        numeric.compute(program(ones - 1_199).rstrip(), {}, substrate_version="v17.3")


@pytest.mark.parametrize(("program", "message"), [
    ("np.asarray([1]).dtype", "unsupported numeric attribute"),
    ("np.average([1,2])", "unsupported numerical function"),
    ("for i in [1]: x=i\nx", "only assignments"),
    ("np.zeros((3,1000000))+1", "too large"),
    ("np.linalg.eig(np.zeros((257,257)))", "smaller matrix dimension"),
    ("np.ones((10000,100))@np.ones((100,100))", "kernel work limit"),
    (";".join(f"a{i}=np.ones(2000000)" for i in range(9)) + ";a0[0]", "byte limit"),
    ("np.fft.rfftfreq(3,d=[1,2])", "sample spacing"),
    ("np.linalg.lstsq([[2]],[1],rcond=[1,2])", "rcond"),
    ("np.std([1,2],ddof=[1,2])", "ddof"),
])
def test_numeric_subset_refuses_unsupported_or_over_budget_operations(program, message):
    with pytest.raises(calculator.CalculatorError, match=message):
        numeric.compute(program, {})


def test_accepted_envelope_includes_boundary_arrays_and_decompositions():
    out = numeric.compute("np.zeros(2000000)", {})
    assert (out.shape, out.size, len(out.values), out.truncated) == ((2000000,), 2000000, 200, True)
    out = numeric.compute("w,v=np.linalg.eigh(np.zeros((256,256))); np.sum(w)", {})
    assert out.scalar == 0


def test_worker_watchdogs_fail_closed_on_numeric_jobs(monkeypatch):
    # Lower the supervisor budgets, leaving the same code and benign job in place.
    with monkeypatch.context() as settings:
        settings.setattr(numeric, "MAX_WALL_SECONDS", 0)
        with pytest.raises(calculator.CalculatorError, match="wall-time"):
            numeric.compute("1+1", {})
    with monkeypatch.context() as settings:
        settings.setattr(numeric, "MAX_RSS_BYTES", 1)
        # A short-lived job can finish between samples. Its OS peak still counts.
        settings.setattr(numeric, "_resident_bytes", lambda pid: 0)
        with pytest.raises(calculator.CalculatorError, match="resident-memory"):
            numeric.compute("np.sum(np.ones(2000000))", {})


def test_worker_cpu_limit_applies_to_ordinary_arithmetic():
    import signal
    import subprocess
    import sys
    from pathlib import Path

    # Omit all agent input; exercise the worker timer on fixed trusted arithmetic.
    child = subprocess.run(
        [sys.executable, "-c",
         "from organon.labos import numpy_compute as n\n"
         "n.MAX_CPU_SECONDS = 0.05\n"
         "n._restrict_worker()\n"
         "x = 1.0\n"
         "while True: x = (x + 2.0) / 2.0\n"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, timeout=3,
    )
    assert child.returncode == -signal.SIGPROF, child.stderr


@pytest.mark.parametrize(("expression", "fragments"), [
    ("np.row_stack([a,a,c])", ("np.row_stack call", "join axis 0", "lengths 5 and 801 on dimension 1", "(2, 801)")),
    ("np.hstack((a.T,a.T,v,v))", ("np.hstack call", "join axis 1", "lengths 5 and 801 on dimension 0", "(801, 1)")),
    ("np.vstack([np.ones((3,5)),0])", ("np.vstack call", "lengths 5 and 1 on dimension 1", "[(3, 5), ()]")),
    ("np.vstack((np.ones(6),np.ones((1,4))))", ("np.vstack call", "lengths 6 and 4 on dimension 1", "[(6,), (1, 4)]")),
    ("np.vstack([np.zeros((5,15)),np.ones((1,5)),np.zeros((1,9))])", ("np.vstack call", "lengths 15 and 5 on dimension 1")),
    ("stack([a,a,c])", ("List at line", "stack argument", "Elements 1 and 3", "(801, 5) and (2, 801)")),
    ("stack(a,c)", ("stack call", "join axis 1", "lengths 801 and 2 on dimension 0")),
    ("concat(a,c)", ("concat call", "join axis 0", "lengths 5 and 801 on dimension 1")),
    ("np.cumsum(a,axis=1)", ("np.cumsum call", "positional count expected 1, received 1", "Allowed keywords [], received [axis]")),
    ("np.cumsum(a,1)", ("np.cumsum call", "positional count expected 1, received 2")),
    ("argmax(a,1)", ("argmax call", "argument mismatch for (x)", "Received 2 positional arguments")),
    ("np.sum(a,9)", ("np.sum call", "axis 9 outside rank 2", "(801, 5)")),
    ("np.reshape(a,(2,7))", ("np.reshape call", "cannot reshape (801, 5) to (2, 7)")),
    ("np.add(a,c)", ("np.add call", "operand shapes [(801, 5), (2, 801)] do not broadcast")),
    ("a+c", ("BinOp at line", "operand shapes [(801, 5), (2, 801)] do not broadcast")),
    ("np.linalg.solve([[1,0],[0,0]],[1,1])", ("np.linalg.solve call", "Singular matrix", "(2, 2)", "(2,)")),
])
def test_refusals_identify_the_call_and_numeric_conflict(expression, fragments):
    # The iteration-5 design operands came from 801-sample workspace columns.
    source = "a=np.zeros((801,5));c=np.zeros((2,801));v=np.zeros((801,1))\n" + expression
    with pytest.raises(calculator.CalculatorError) as captured:
        numeric.compute(source, {})
    message = str(captured.value)
    assert "line 2, byte column" in message
    for fragment in fragments:
        assert fragment in message


def test_join_diagnostic_reports_a_late_conflict_in_a_bounded_shape_list():
    operands = ",".join(["[23,27]"] * 16 + ["[71]"])
    with pytest.raises(calculator.CalculatorError) as captured:
        numeric.compute(f"np.vstack([{operands}])", {})
    message = str(captured.value)
    assert "Operands 1 and 17 have lengths 2 and 1" in message
    assert "17 total" in message
    assert len(message) < 240
    assert all(value not in message for value in ("23", "27", "71"))
