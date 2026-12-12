"""A calculator for entrants, so the benchmark measures science and not arithmetic.

Every campaign so far has been asked to do system identification with no way to
compute anything.  Readouts arrive as rows of text through ``read_csv`` and the
only arithmetic available is whatever the model can carry in its head between
tool calls.  Under that constraint, fitting a five-by-seven observation map by
least squares is not hard, it is impossible - so an entrant that has correctly
recovered four mode frequencies has no route from there to a working model
except to hand-write the mixing matrix and hope.  The first V4 Flash campaign
did exactly that, and its submission scored worse than no submission at all.

Whether that was a capability gap or a missing-calculator gap was not
answerable while the calculator was missing.  It is answerable now.

What this deliberately is and is not:

*   It is a **calculator**, not a solver.  ``lstsq`` is here for the same
    reason a scientist's laptop has ``numpy``: a linear solve is arithmetic.
    Nothing here knows what a mode is, which columns to regress on what, or
    that there is a hidden band - the entrant supplies every one of those
    decisions, and supplying them is the thing being measured.
*   It is **free**.  Charging for arithmetic would measure budgeting again,
    and the credit ledger already measures that where it belongs, on
    experiments and instruments.
*   Its replies are **bounded**.  A free action that can return an unbounded
    array is a context-exhaustion bug waiting to happen; a free prediction
    reader with no page limit already cost one campaign its whole working
    window.  Results are truncated to a fixed number of values and say so.

Expressions are parsed with ``ast`` and walked against a whitelist.  There is
no attribute access, no indexing into anything but the caller's own arrays, no
comprehensions, no lambdas, no imports, and no names beyond the bound data and
the published function table.  Nothing in scope can reach the simulator, the
ledger, or the filesystem.
"""

from __future__ import annotations

import ast
import inspect
from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np


class CalculatorError(ValueError):
    """An expression that cannot be evaluated as written."""

    def __init__(self, message: str, node: ast.AST | None = None, *, construct: str | None = None) -> None:
        self.node = node
        self.reason = message
        if node is not None:
            if construct is None:
                construct = type(node).__name__
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS:
                    construct = f"{node.func.id} call"
            message = f"{construct} at line {node.lineno}, byte column {node.col_offset + 1}: {message}"
        super().__init__(message)


MAX_BINDINGS = 12
MAX_INLINE_VALUES = 10_000
MAX_EXPRESSION_CHARS = 4_000
# A design matrix for an eight-mode damped-sinusoid fit is around 260 nodes, and
# that is a realistic thing for an entrant to want, so the ceiling sits well
# above it. Parsing is not the expensive part; this only rules out pathologies.
MAX_NODES = 1_200
# Named intermediates in one call.  Generous enough for "build the basis, solve,
# take the residual, report R-squared" several times over, and small enough that
# nobody mistakes this for a scripting language.
MAX_STATEMENTS = 32
MAX_ELEMENTS = 2_000_000
MAX_RETURNED_VALUES = 200
# Beyond this an integer exponent is evaluated in floating point.  Python's
# arbitrary-precision integers make ``9 ** 9 ** 9`` a denial of service written
# in four characters, and no honest calculation needs an exact 10**4096.
MAX_EXACT_EXPONENT = 64


def _as_array(value: Any) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise CalculatorError("array elements must form a rectangular numeric array") from exc
    if array.size > MAX_ELEMENTS:
        raise CalculatorError("array is too large")
    return array


def _check(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.size > MAX_ELEMENTS:
            raise CalculatorError("intermediate array is too large")
        if value.dtype.kind == "c":
            raise CalculatorError("complex results are unsupported")
    return value


def _reduction(function: Callable[..., Any]) -> Callable[..., Any]:
    def call(values: Any, *rest: Any, **keywords: Any) -> Any:
        return function(_as_array(values), *rest, **keywords)

    return call


def _reshape(values: Any, rows: Any, columns: Any = None) -> np.ndarray:
    if columns is not None:
        shape = (int(rows), int(columns))
    elif isinstance(rows, np.ndarray):
        if rows.ndim != 1 or len(rows) not in (1, 2):
            raise CalculatorError("reshape expects one or two dimensions")
        if not np.all(np.isfinite(rows)) or not np.all(rows == np.trunc(rows)):
            raise CalculatorError("reshape dimensions must be integers")
        shape = tuple(int(dim) for dim in rows)
    else:
        shape = (int(rows),)
    values = _as_array(values)
    try:
        return values.reshape(shape)
    except ValueError as exc:
        raise CalculatorError(f"cannot reshape {values.shape} to {shape}") from exc


def _dispersion(function: Callable[..., Any]) -> Callable[..., Any]:
    def call(values: Any, ddof: Any = 1, *, axis: Any = None) -> Any:
        return function(_as_array(values), axis=axis, ddof=int(ddof))

    return call


def _lstsq(design: Any, target: Any) -> np.ndarray:
    """Least-squares coefficients of ``design @ x = target``.

    Returned without residuals or rank so the reply stays one array; both are
    computable from the coefficients with another call.
    """

    matrix = _as_array(design)
    vector = _as_array(target)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise CalculatorError("lstsq needs a two-dimensional design matrix")
    if vector.ndim not in (1, 2) or vector.shape[0] != matrix.shape[0]:
        raise CalculatorError("lstsq needs matching row counts")
    solution, _residuals, _rank, _singular = np.linalg.lstsq(
        matrix, vector, rcond=None
    )
    return solution


def _stack(*parts: Any) -> np.ndarray:
    arrays = [_as_array(part) for part in parts]
    try:
        return np.column_stack(arrays)
    except ValueError as exc:
        if len({array.shape[0] if array.ndim else 1 for array in arrays}) > 1:
            raise CalculatorError("stack inputs have unequal row counts") from exc
        raise


def _rfft_magnitude(values: Any) -> np.ndarray:
    array = _as_array(values)
    return np.abs(np.fft.rfft(array - array.mean()))


def _rfft_phase(values: Any) -> np.ndarray:
    array = _as_array(values)
    return np.angle(np.fft.rfft(array - array.mean()))


def _rfftfreq(count: Any, spacing: Any) -> np.ndarray:
    size = int(count)
    if not 0 < size <= MAX_ELEMENTS:
        raise CalculatorError("rfftfreq needs a positive sample count")
    return np.fft.rfftfreq(size, d=float(spacing))


def _eigvals_magnitude(matrix: Any) -> np.ndarray:
    return np.sort(np.abs(np.linalg.eigvals(_as_array(matrix))))


def _range(*args: Any) -> np.ndarray:
    values = [float(item) for item in args]
    if not 1 <= len(values) <= 3:
        raise CalculatorError("arange takes one to three arguments")
    array = np.arange(*values, dtype=np.float64)
    if array.size > MAX_ELEMENTS:
        raise CalculatorError("arange would produce too many values")
    return array


def _filled(shape: Any, value: float) -> np.ndarray:
    size = int(shape)
    if not 0 <= size <= MAX_ELEMENTS:
        raise CalculatorError("length is out of range")
    return np.full(size, value, dtype=np.float64)


FUNCTIONS: dict[str, Callable[..., Any]] = {
    # Scalar and element-wise mathematics.
    "abs": lambda x: np.abs(_as_array(x)) if isinstance(x, np.ndarray) else abs(x),
    "sqrt": lambda x: np.sqrt(_as_array(x)),
    "exp": lambda x: np.exp(_as_array(x)),
    "log": lambda x: np.log(_as_array(x)),
    "log10": lambda x: np.log10(_as_array(x)),
    "log2": lambda x: np.log2(_as_array(x)),
    "sin": lambda x: np.sin(_as_array(x)),
    "cos": lambda x: np.cos(_as_array(x)),
    "tan": lambda x: np.tan(_as_array(x)),
    "asin": lambda x: np.arcsin(_as_array(x)),
    "acos": lambda x: np.arccos(_as_array(x)),
    "atan": lambda x: np.arctan(_as_array(x)),
    "atan2": lambda y, x: np.arctan2(_as_array(y), _as_array(x)),
    "sinh": lambda x: np.sinh(_as_array(x)),
    "cosh": lambda x: np.cosh(_as_array(x)),
    "tanh": lambda x: np.tanh(_as_array(x)),
    "arctanh": lambda x: np.arctanh(_as_array(x)),
    "floor": lambda x: np.floor(_as_array(x)),
    "ceil": lambda x: np.ceil(_as_array(x)),
    "round": lambda x, digits=0: np.round(_as_array(x), int(digits)),
    "sign": lambda x: np.sign(_as_array(x)),
    "hypot": lambda a, b: np.hypot(_as_array(a), _as_array(b)),
    "degrees": lambda x: np.degrees(_as_array(x)),
    "radians": lambda x: np.radians(_as_array(x)),
    "clip": lambda x, low, high: np.clip(_as_array(x), float(low), float(high)),
    "where": lambda condition, a, b: np.where(
        _as_array(condition) != 0.0, _as_array(a), _as_array(b)
    ),
    # Reductions.
    "sum": _reduction(np.sum),
    "mean": _reduction(np.mean),
    "std": _dispersion(np.std),
    "var": _dispersion(np.var),
    "median": _reduction(np.median),
    "min": _reduction(np.min),
    "max": _reduction(np.max),
    "argmin": lambda x: int(np.argmin(_as_array(x))),
    "argmax": lambda x: int(np.argmax(_as_array(x))),
    "len": lambda x: int(_as_array(x).shape[0]),
    "percentile": lambda x, q: float(np.percentile(_as_array(x), float(q))),
    "corrcoef": lambda a, b: float(np.corrcoef(_as_array(a), _as_array(b))[0, 1]),
    # Array construction and shaping.
    "array": _as_array,
    "arange": _range,
    "linspace": lambda a, b, n: np.linspace(float(a), float(b), int(n)),
    "zeros": lambda n: _filled(n, 0.0),
    "ones": lambda n: _filled(n, 1.0),
    "concat": lambda *parts: np.concatenate([_as_array(part) for part in parts]),
    "stack": _stack,
    "reshape": _reshape,
    "transpose": lambda x: _as_array(x).T,
    "sort": lambda x: np.sort(_as_array(x)),
    "unique": lambda x: np.unique(_as_array(x)),
    "diff": lambda x: np.diff(_as_array(x)),
    "cumsum": lambda x: np.cumsum(_as_array(x)),
    "roll": lambda x, shift: np.roll(_as_array(x), int(shift)),
    "flip": lambda x: np.flip(_as_array(x)),
    "interp": lambda x, xp, fp: np.interp(_as_array(x), _as_array(xp), _as_array(fp)),
    # Linear algebra.  A solve is arithmetic; deciding what to solve is not.
    "dot": lambda a, b: _as_array(a) @ _as_array(b),
    "matmul": lambda a, b: _as_array(a) @ _as_array(b),
    "solve": lambda a, b: np.linalg.solve(_as_array(a), _as_array(b)),
    "lstsq": _lstsq,
    "inv": lambda a: np.linalg.inv(_as_array(a)),
    "pinv": lambda a: np.linalg.pinv(_as_array(a)),
    "det": lambda a: float(np.linalg.det(_as_array(a))),
    "norm": lambda a: float(np.linalg.norm(_as_array(a))),
    "matrix_rank": lambda a: int(np.linalg.matrix_rank(_as_array(a))),
    "eigvalsh": lambda a: np.linalg.eigvalsh(_as_array(a)),
    "eigvals_magnitude": _eigvals_magnitude,
    "svdvals": lambda a: np.linalg.svd(_as_array(a), compute_uv=False),
    "polyfit": lambda x, y, degree: np.polyfit(
        _as_array(x), _as_array(y), int(degree)
    ),
    "polyval": lambda coefficients, x: np.polyval(
        _as_array(coefficients), _as_array(x)
    ),
    # Spectra, returned as real magnitudes and phases.
    "rfft_magnitude": _rfft_magnitude,
    "rfft_phase": _rfft_phase,
    "rfftfreq": _rfftfreq,
}

# Keep previously valid local identifiers usable. Call targets have their own
# whitelist and never resolve through the values bound by an assignment.
_RESERVED_FUNCTION_NAMES = frozenset(FUNCTIONS)
FUNCTIONS.update({
    "argsort": lambda x: np.argsort(_as_array(x)),
    "atanh": FUNCTIONS["arctanh"],
    "int": int,
})

_REDUCTION_KEYWORDS = {
    name: {"axis"} for name in ("sum", "mean", "median", "min", "max")
}
_CALL_KEYWORDS = {
    **_REDUCTION_KEYWORDS, "std": {"axis", "ddof"}, "var": {"axis", "ddof"},
    "rfftfreq": {"count", "spacing"},
}

CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
}


_BINARY = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.MatMult: lambda a, b: a @ b,
}

_COMPARE = {
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
}


def _power(base: Any, exponent: Any) -> Any:
    if (
        isinstance(base, int)
        and isinstance(exponent, int)
        and abs(exponent) <= MAX_EXACT_EXPONENT
    ):
        return base**exponent
    # Everything else goes through float64, so an overflow lands on infinity in
    # constant time and is refused at serialization.  Python's own ``**`` would
    # either raise or allocate a million-digit integer first.
    with np.errstate(all="ignore"):
        return np.asarray(base, dtype=np.float64) ** np.asarray(
            exponent, dtype=np.float64
        )


@dataclass(frozen=True)
class ComputeResult:
    """One evaluated expression, bounded for transport."""

    scalar: float | None
    values: tuple[float, ...]
    shape: tuple[int, ...]
    size: int
    truncated: bool

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "shape": list(self.shape),
            "size": self.size,
            "truncated": self.truncated,
        }
        if self.scalar is not None:
            payload["value"] = self.scalar
        else:
            payload["values"] = list(self.values)
        return payload


class _Evaluator(ast.NodeVisitor):
    def __init__(self, names: Mapping[str, Any]) -> None:
        self.names = names

    def assign(self, statement: ast.Assign) -> None:
        if len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
            raise CalculatorError("an assignment must name exactly one variable", statement)
        target = statement.targets[0].id
        if target in _RESERVED_FUNCTION_NAMES or target in CONSTANTS:
            raise CalculatorError(f"{target} is a built-in name", statement.targets[0])
        self.names[target] = self.visit(statement.value)

    def visit(self, node: ast.AST) -> Any:
        method = getattr(self, "visit_" + type(node).__name__, self.generic_visit)
        try:
            return method(node)
        except CalculatorError as exc:
            if exc.node is not None:
                raise
            raise CalculatorError(str(exc), node) from exc
        except RecursionError as exc:
            raise CalculatorError("expression nesting exceeds evaluator recursion capacity", node) from exc
        except (ArithmeticError, ValueError, IndexError, TypeError) as exc:
            raise CalculatorError(type(exc).__name__, node) from exc

    def generic_visit(self, node: ast.AST) -> Any:  # pragma: no cover - guard
        raise CalculatorError(
            f"{type(node).__name__} is not allowed in an expression"
        )

    def visit_Expression(self, node: ast.Expression) -> Any:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> Any:
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculatorError("only finite numbers are allowed as literals")
        if not math.isfinite(node.value):
            raise CalculatorError("only finite numbers are allowed as literals")
        return node.value

    def visit_Name(self, node: ast.Name) -> Any:
        if node.id in self.names:
            return self.names[node.id]
        if node.id in CONSTANTS:
            return CONSTANTS[node.id]
        raise CalculatorError(f"unknown name: {node.id}")

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        value = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return _check(-value)
        if isinstance(node.op, ast.UAdd):
            return _check(+value)
        raise CalculatorError("unsupported unary operator")

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        left = self.visit(node.left)
        right = self.visit(node.right)
        if isinstance(node.op, ast.Pow):
            return _check(_power(left, right))
        operator = _BINARY.get(type(node.op))
        if operator is None:
            raise CalculatorError(f"unsupported operator {type(node.op).__name__}")
        with np.errstate(all="ignore"):
            try:
                return _check(operator(left, right))
            except ValueError as exc:
                raise CalculatorError(
                    f"{type(node.op).__name__} failed for shapes {np.shape(left)} and {np.shape(right)}"
                ) from exc

    def visit_Compare(self, node: ast.Compare) -> Any:
        if len(node.ops) != 1:
            raise CalculatorError("chained comparisons are not supported")
        operator = _COMPARE.get(type(node.ops[0]))
        if operator is None:
            raise CalculatorError("unsupported comparison")
        left = self.visit(node.left)
        right = self.visit(node.comparators[0])
        return _check(operator(left, right))

    def visit_IfExp(self, node: ast.IfExp) -> Any:
        return self.visit(node.body) if self.visit(node.test) else self.visit(node.orelse)

    def visit_Call(self, node: ast.Call) -> Any:
        if not isinstance(node.func, ast.Name):
            raise CalculatorError("only named functions may be called")
        name = node.func.id
        function = FUNCTIONS.get(name)
        if function is None:
            raise CalculatorError(f"unknown function: {name}")
        keywords = {}
        for keyword in node.keywords:
            if keyword.arg not in _CALL_KEYWORDS.get(name, ()):
                raise CalculatorError(f"{name} does not accept keyword {keyword.arg or '**'}", keyword)
            if keyword.arg in keywords:
                raise CalculatorError(f"duplicate keyword {keyword.arg} in {name}", keyword)
            keywords[keyword.arg] = self.visit(keyword.value)
        arguments = [self.visit(argument) for argument in node.args]
        try:
            with np.errstate(all="ignore"):
                return _check(function(*arguments, **keywords))
        except CalculatorError:
            raise
        except TypeError as exc:
            try:
                signature = inspect.signature(function)
            except (TypeError, ValueError):
                signature = None
            if signature is not None:
                parameters = signature.parameters.values()
                if not keywords and parameters and all(
                    p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty
                    for p in parameters
                ) and len(arguments) != len(parameters):
                    raise CalculatorError(
                        f"positional argument count: expected {len(parameters)}, received {len(arguments)}"
                    ) from exc
                try:
                    signature.bind(*arguments, **keywords)
                except TypeError as mismatch:
                    raise CalculatorError(f"argument mismatch: {mismatch}") from exc
            raise CalculatorError(f"{name} rejected numeric arguments with shapes "
                                  f"{[np.shape(arg) for arg in arguments]}") from exc
        except Exception as exc:
            raise CalculatorError(f"{name} failed: {type(exc).__name__}, "
                                  f"argument shapes {[np.shape(arg) for arg in arguments]}") from exc

    def visit_Subscript(self, node: ast.Subscript) -> Any:
        target = self.visit(node.value)
        if not isinstance(target, np.ndarray):
            raise CalculatorError("only arrays may be indexed")
        axes = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if not axes or len(axes) > target.ndim:
            raise CalculatorError(f"{len(axes)} indices for shape {target.shape}")
        indices = []
        for axis, spec in enumerate(axes):
            if isinstance(spec, ast.Slice):
                limits = [None if part is None else int(self.visit(part))
                          for part in (spec.lower, spec.upper, spec.step)]
                if limits[2] == 0:
                    raise CalculatorError("slice step may not be zero", spec)
                indices.append(slice(*limits))
                continue
            position = self.visit(spec)
            if not isinstance(position, np.ndarray):
                number = int(position)
                if not -target.shape[axis] <= number < target.shape[axis]:
                    raise CalculatorError(f"IndexError: index {number} outside axis {axis} "
                                          f"of length {target.shape[axis]}")
                indices.append(number)
                continue
            if position.ndim != 1 or target.ndim != 1:
                raise CalculatorError("index arrays and masks require a vector index and a vector target", spec)
            if position.dtype.kind == "b":
                if position.size != target.size:
                    raise CalculatorError(f"mask length {position.size} differs from target length {target.size}", spec)
                indices.append(position)
            else:
                if not np.all(np.isfinite(position)) or not np.all(position == np.trunc(position)):
                    raise CalculatorError("index vector must contain finite integers", spec)
                if np.any(position < -target.size) or np.any(position >= target.size):
                    raise CalculatorError(f"index vector outside target length {target.size}", spec)
                indices.append(position.astype(np.intp))
        return _check(target[tuple(indices)])

    def visit_List(self, node: ast.List) -> Any:
        return _as_array([self.visit(item) for item in node.elts])

    def visit_Tuple(self, node: ast.Tuple) -> Any:
        return _as_array([self.visit(item) for item in node.elts])


def _evaluate_program(expression: str, names: Mapping[str, Any], *,
                      evaluator_type: type[_Evaluator] = _Evaluator,
                      statement_limit: int = MAX_STATEMENTS,
                      source_limit: int = MAX_EXPRESSION_CHARS,
                      syntax_limit: int = MAX_NODES) -> tuple[Any, ast.expr]:
    """Evaluate a whitelisted numeric program over the bound arrays.

    Accepts either a single expression or a short sequence of ``name = expr``
    statements whose last statement is the result.  V4 Pro and V4 Flash both
    wrote multi-statement scripts on their very first ``compute`` call - one
    with ``let``, one without - and both recovered from the syntax refusal by
    collapsing everything into a single ``stack(...)``, which is strictly worse
    than what they wanted: no intermediates, and the same columns read twice.
    Two frontier models reaching for the same missing feature unprompted is
    about as clear as usability evidence gets.

    It widens nothing.  An assignment binds a value the evaluator already
    computed under exactly the same whitelist, into the same flat namespace,
    with the same node budget across the whole program.  Rebinding a function
    name is refused, so ``lstsq = 1`` cannot shadow the callable and then be
    called.
    """

    if not isinstance(expression, str) or not expression.strip():
        raise CalculatorError("Program at line 1, column 1: expression is required")
    if len(expression) > source_limit:
        raise CalculatorError(f"Program at line 1, column 1: program has {len(expression)} characters, limit {source_limit}")
    try:
        module = ast.parse(expression, mode="exec")
    except (SyntaxError, UnicodeEncodeError) as exc:
        if isinstance(exc, UnicodeEncodeError):
            index = exc.start
            reason = "invalid source character"
        elif "\x00" in expression:
            index = expression.index("\x00")
            reason = "null character in source"
        elif exc.lineno is not None and exc.offset is not None:
            raise CalculatorError(f"Program invalid syntax at line {exc.lineno}, column {exc.offset}") from exc
        else:
            raise CalculatorError("Program at line 1, column 1: invalid syntax (parser supplied no position)") from exc
        prefix = expression[:index].replace("\r\n", "\n").replace("\r", "\n")
        line = prefix.count("\n") + 1
        column = len(prefix.rsplit("\n", 1)[-1]) + 1
        raise CalculatorError(f"Program {reason} at line {line}, column {column}") from exc
    except RecursionError as exc:
        raise CalculatorError("Program at line 1, column 1: program nesting exceeds parser recursion capacity") from exc
    node_count = sum(1 for _ in ast.walk(module))
    if node_count > syntax_limit:
        raise CalculatorError(f"Program at line 1, column 1: program has {node_count} AST nodes, limit {syntax_limit}")
    statements = list(module.body)
    if not statements:
        raise CalculatorError("Program at line 1, column 1: expression is required")
    if len(statements) > statement_limit:
        raise CalculatorError(f"statement limit {statement_limit} exceeded", statements[statement_limit])
    # Callers bind plain JSON lists; every name is an array inside so that
    # slicing, indexing and broadcasting behave the same whatever was passed.
    bound = {}
    for key, value in names.items():
        try:
            bound[key] = _as_array(value) if isinstance(value, (list, tuple)) else value
        except CalculatorError as exc:
            raise CalculatorError(f"Binding data.{key}: {exc}") from exc
    evaluator = evaluator_type(bound)
    result: Any = None
    produced = False
    for index, statement in enumerate(statements):
        last = index == len(statements) - 1
        if isinstance(statement, ast.Assign):
            evaluator.assign(statement)
            continue
        if not isinstance(statement, ast.Expr):
            raise CalculatorError(
                "only assignments and a final expression are allowed", statement
            )
        result = evaluator.visit(statement.value)
        produced = True
        if not last:
            raise CalculatorError(
                "only the last statement may be a bare expression", statement
            )
    if not produced:
        raise CalculatorError("the last statement must be an expression", statements[-1])
    return result, statements[-1].value


def evaluate_expression(expression: str, names: Mapping[str, Any]) -> Any:
    """Evaluate a program over the bound arrays."""
    value, _ = _evaluate_program(expression, names)
    return value


def compute(expression: str, names: Mapping[str, Any]) -> ComputeResult:
    """Evaluate an expression and bound the result for transport."""

    return _format_result(*_evaluate_program(expression, names))


def _format_result(value: Any, result_node: ast.expr) -> ComputeResult:
    if isinstance(value, (bool, np.bool_)):
        value = float(value)
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _scalar(value, result_node)
        flat = value.reshape(-1)
        truncated = flat.size > MAX_RETURNED_VALUES
        head = flat[:MAX_RETURNED_VALUES]
        if not np.all(np.isfinite(head)):
            raise CalculatorError("result is not finite", result_node)
        return ComputeResult(
            scalar=None,
            values=tuple(float(item) for item in head),
            shape=tuple(int(item) for item in value.shape),
            size=int(value.size),
            truncated=truncated,
        )
    if isinstance(value, (int, float, np.floating, np.integer)):
        return _scalar(value, result_node)
    raise CalculatorError("expression did not produce a number", result_node)


def _scalar(value: Any, result_node: ast.expr) -> ComputeResult:
    try:
        value = float(value)
    except OverflowError as exc:
        raise CalculatorError("scalar exceeds the numeric return range", result_node) from exc
    if not math.isfinite(value):
        raise CalculatorError("result is not finite", result_node)
    return ComputeResult(
        scalar=value, values=(), shape=(), size=1, truncated=False
    )


def function_names() -> tuple[str, ...]:
    return tuple(sorted(FUNCTIONS))


__all__ = [
    "CONSTANTS",
    "FUNCTIONS",
    "MAX_RETURNED_VALUES",
    "CalculatorError",
    "ComputeResult",
    "compute",
    "evaluate_expression",
    "function_names",
]
