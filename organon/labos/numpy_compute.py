"""Versioned numeric language. Only explicit AST forms and numeric calls are interpreted."""

from __future__ import annotations

import ast
import inspect
import math
import weakref
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    # The isolated worker is started by absolute path with python -I. Load only
    # its sibling evaluator, without importing the campaign package or its state.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import calculator as legacy
else:
    from . import calculator as legacy


MAX_STATEMENTS = 64
MAX_JOIN_INPUTS = 1_200
MAX_BINDING_NAME_CHARS = 4_000
SYNTAX_LIMITS = {
    "v17.3": (legacy.MAX_EXPRESSION_CHARS, legacy.MAX_NODES),
    "v17.4": (6_000, 2_400),
}
MAX_RANK = 4
MAX_ARRAY_BYTES = 128 * 1024**2  # simultaneously held numeric backing arrays
MAX_KERNEL_WORK = 64_000_000
MAX_MATRIX_WIDTH = 256
MAX_CPU_SECONDS = 4
MAX_WALL_SECONDS = 10
MAX_RSS_BYTES = 384 * 1024**2
MAX_COLUMN_SAMPLES = 200_000
BACKEND = "numpy-subset-v1"
CalculatorError = legacy.CalculatorError


class NumericWorkerError(RuntimeError):
    """The trusted executor failed independently of a numeric-language refusal."""


_UNARY = {name: getattr(np, name) for name in (
    "abs sqrt exp log log10 log2 sin cos tan arcsin arccos arctan sinh cosh tanh "
    "arctanh floor ceil sign degrees radians real imag angle conj isfinite "
    "transpose sort argsort unique cumsum flip"
).split()}
_BINARY = {name: getattr(np, name) for name in
           ("hypot", "arctan2", "maximum", "minimum", "multiply", "add", "subtract", "divide")}
_REDUCTIONS = {name: getattr(np, name) for name in
               ("sum", "mean", "median", "min", "max", "std", "var", "argmin", "argmax")}
_LINEAR = {name: getattr(np.linalg, name) for name in
           ("solve", "lstsq", "inv", "pinv", "det", "eig", "eigh", "eigvals",
            "eigvalsh", "matrix_rank", "norm")}
_FFT = {name: getattr(np.fft, name) for name in ("fft", "ifft", "rfft", "irfft")}
_JOINS = {name: getattr(np, name) for name in
          ("stack", "column_stack", "row_stack", "vstack", "hstack", "concatenate")
          if name != "row_stack"}
_JOINS["row_stack"] = np.vstack

_ARRAY_ATTRIBUTES = {
    "T": lambda a: a.T, "shape": lambda a: np.asarray(a.shape, dtype=np.intp), "size": lambda a: a.size,
    "ndim": lambda a: a.ndim, "real": lambda a: a.real, "imag": lambda a: a.imag,
}

QUALIFIED_FUNCTIONS = tuple(sorted(
    {"np." + n for n in (*_UNARY, *_BINARY, *_REDUCTIONS, *_JOINS,
                          "array", "asarray", "arange", "ones", "zeros", "linspace",
                          "reshape", "dot", "matmul", "where", "clip", "diff",
                          "round", "roll", "interp", "percentile")}
    | {"np.linalg." + n for n in _LINEAR}
    | {"np.fft." + n for n in (*_FFT, "fftfreq", "rfftfreq")}
))


def description(substrate_version: str = "v17.3") -> str:
    source_limit, syntax_limit = SYNTAX_LIMITS[substrate_version]
    signatures = (
        "Bare concat(a, b, ...) joins rows, and bare stack(a, b, ...) joins columns. "
        "The NumPy calls np.concatenate((a, b, ...)) and np.stack((a, b, ...)) take an array sequence. "
        "Bare zeros(n) and ones(n) take a scalar length. np.zeros(shape) and np.ones(shape) accept a dimension or shape. "
        "Bare lstsq "
        if substrate_version == "v17.4" else "Bare stack joins columns; bare lstsq "
    )
    return (
        "Evaluate a numeric program in fresh local state for the configured compute price. "
        "Bind up to 12 names to workspace CSV columns as {path, column, start?, stop?, stride?} "
        "(200000 selected samples per column) or inline numbers as {values} (10000 per binding). "
        f"Programs have at most {source_limit} characters, {syntax_limit} Python AST nodes including operators and contexts, "
        "and 64 newline- or semicolon-separated statements. Local assignments and tuple unpacking "
        "precede a final expression. Supported syntax includes arithmetic, @, comparisons, conditional "
        "expressions, rectangular numeric literals and slicing. Each array subscript accepts at most "
        "one one-dimensional integer vector or same-length comparison mask, alongside scalar indices "
        "or slices on other axes. "
        "len(x) returns the length of the first axis. Array attributes are T, shape, size, ndim, real, imag. "
        "Constants are pi, e, tau, inf and np.pi, np.e, np.inf. Bare functions: "
        + " ".join(legacy.function_names()) + ". NumPy calls: " + " ".join(QUALIFIED_FUNCTIONS) + ". "
        + signatures + "returns coefficients. np.linalg.lstsq returns coefficients, "
        "residuals, rank and singular values. Bare std and var default to ddof=1; np.std and np.var "
        "default to ddof=0. Bare sum, mean, median, min, max, std and var accept a single integer axis. "
        "Their np spellings and np.argmin and np.argmax also accept a single integer axis. "
        "Bare and np std and var accept ddof. Bare rfft_magnitude "
        "and rfft_phase subtract the input mean before transforming; np.fft calls use the supplied input. "
        "Arrays have at most 4 dimensions and 2000000 elements. Distinct live numeric array buffers "
        "held by the evaluator are limited to 128 MiB. Matrix decompositions allow a smaller dimension up to 256; "
        "matrix work estimates are limited to 64000000. Worker limits are 4 CPU seconds, 10 wall seconds "
        "and 384 MiB monitored resident memory. The final result must be a finite real scalar or a "
        "rectangular numeric array of finite real values. Array replies contain shape, size, truncation "
        "status and up to the first 200 flattened values."
    )


def limits(substrate_version: str = "v17.3") -> dict:
    source_limit, syntax_limit = SYNTAX_LIMITS[substrate_version]
    return dict(backend=BACKEND, statements=MAX_STATEMENTS, source_chars=source_limit,
                syntax_nodes=syntax_limit, elements=legacy.MAX_ELEMENTS, rank=MAX_RANK,
                live_numeric_array_bytes=MAX_ARRAY_BYTES, matrix_smaller_dimension=MAX_MATRIX_WIDTH,
                kernel_work=MAX_KERNEL_WORK, cpu_seconds=MAX_CPU_SECONDS,
                wall_seconds=MAX_WALL_SECONDS, monitored_rss_bytes=MAX_RSS_BYTES,
                returned_values=legacy.MAX_RETURNED_VALUES, bindings=legacy.MAX_BINDINGS,
                inline_values=legacy.MAX_INLINE_VALUES, column_samples=MAX_COLUMN_SAMPLES)


def _integer(value, name="dimension") -> int:
    if np.ndim(value) or not np.isrealobj(value) or not np.isfinite(value) or value != int(value):
        raise CalculatorError(f"{name} must be a finite integer")
    return int(value)


def _shape(shape) -> tuple[int, ...]:
    raw = np.atleast_1d(shape)
    if raw.ndim != 1 or raw.size > MAX_RANK:
        raise CalculatorError("array dimensions exceed the declared limits")
    dims = tuple(_integer(x) for x in raw)
    if len(dims) > MAX_RANK or any(d < 0 or d > legacy.MAX_ELEMENTS for d in dims):
        raise CalculatorError("array dimensions exceed the declared limits")
    # Empty axes can disappear in reductions; bound the largest projection too.
    if math.prod(max(1, d) for d in dims) > legacy.MAX_ELEMENTS:
        raise CalculatorError("intermediate array is too large")
    return dims


def _work(units):
    if units > MAX_KERNEL_WORK:
        raise CalculatorError(f"kernel work limit {MAX_KERNEL_WORK} exceeded")


def _linear_bounds(a, b=None, *, square=False):
    if a.ndim != 2 or (square and a.shape[0] != a.shape[1]):
        raise CalculatorError(f"expected a {'square ' if square else ''}matrix, received shape {a.shape}")
    m, n = a.shape
    if min(m, n) > MAX_MATRIX_WIDTH:
        raise CalculatorError(f"smaller matrix dimension exceeds {MAX_MATRIX_WIDTH}")
    rhs = 1
    if b is not None:
        if b.ndim not in (1, 2) or b.shape[0] != m:
            raise CalculatorError(f"right-hand shape {b.shape} does not match {a.shape}")
        rhs = b.shape[1] if b.ndim == 2 else 1
        _shape((n, rhs))
    _work(m * n * max(min(m, n), rhs))


def _matmul(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim not in (1, 2) or b.ndim not in (1, 2) or a.shape[-1] != b.shape[0]:
        raise CalculatorError(f"incompatible matrix product shapes {a.shape} and {b.shape}")
    shape = (*a.shape[:-1], *b.shape[1:])
    _shape(shape)
    _work(math.prod(shape) * a.shape[-1])
    return a @ b


def _brief(items):
    limit = 5
    shown = [str(item)[:64] for item in items[:limit]]
    if len(items) > limit:
        shown.append(f"... ({len(items)} total)")
    return "[" + ", ".join(shown) + "]"


def _shape_of(value):
    if isinstance(value, tuple):
        # Result tuples can have heterogeneous shapes. Inspecting one must not
        # turn it into a new array just to deliver a refusal.
        return f"tuple of {len(value)} outputs"
    return value.shape if isinstance(value, (np.ndarray, np.generic)) else ()


def _broadcast(values):
    try:
        shape = np.broadcast_shapes(*(np.shape(x) for x in values))
    except ValueError as exc:
        raise CalculatorError(f"operand shapes {_brief([_shape_of(v) for v in values])} do not broadcast") from exc
    return _shape(shape)


def _valid_call(args, kw, low, high=None, allowed=()):
    high = low if high is None else high
    if not low <= len(args) <= high or not set(kw) <= set(allowed):
        expected = str(low) if low == high else f"{low} to {high}"
        raise CalculatorError(
            f"positional count expected {expected}, received {len(args)}. "
            f"Allowed keywords {_brief(allowed)}, received {_brief(list(kw))}"
        )


def _join_conflict(name, arrays, kw):
    shapes = [a.shape for a in arrays]
    comparison = shapes
    axis = kw.get("axis", 0)
    if name in {"vstack", "row_stack"}:
        comparison = [(1,) * max(0, 2 - len(s)) + s for s in shapes]
    elif name == "column_stack":
        comparison = [s + (1,) * max(0, 2 - len(s)) for s in shapes]
        axis = 1
    elif name == "hstack":
        comparison = [s or (1,) for s in shapes]
        axis = 0 if len(comparison[0]) == 1 else 1
    first = comparison[0]
    rank = len(first) + int(name == "stack")
    context = f"Operand shapes {_brief(shapes)}"
    if axis is None:
        return f"received axis None. {context}"
    if not -rank <= axis < rank:
        return f"axis {str(axis)[:32]} outside rank {rank}. {context}"
    join_axis = axis % rank
    for index, other in enumerate(comparison[1:], 2):
        if len(first) != len(other):
            return f"join axis {axis}. Operands 1 and {index} have ranks {len(first)} and {len(other)}. {context}"
        for dimension, (a, b) in enumerate(zip(first, other)):
            if a != b and (name == "stack" or dimension != join_axis):
                return (f"join axis {axis}. Operands 1 and {index} have lengths {a} and {b} "
                        f"on dimension {dimension}. {context}")
    return f"join axis {axis}. {context}"


def _join(name, arrays, kw):
    if not isinstance(arrays, (tuple, list, np.ndarray)) or not 1 <= len(arrays) <= MAX_JOIN_INPUTS:
        raise CalculatorError(f"joining arrays requires 1 to {MAX_JOIN_INPUTS} inputs")
    arrays = [np.asarray(a) for a in arrays]
    if sum(a.size for a in arrays) > legacy.MAX_ELEMENTS:
        raise CalculatorError("joined array is too large")
    _valid_call([], kw, 0, allowed=("axis",) if name in {"stack", "concatenate"} else ())
    try:
        return _JOINS[name](arrays, **kw)
    except (ValueError, TypeError) as exc:
        raise CalculatorError(_join_conflict(name, arrays, kw)) from exc


def _range(args):
    _valid_call(args, {}, 1, 3)
    lo, hi, step = ((0., args[0], 1.) if len(args) == 1 else (*args, 1.) if len(args) == 2 else args)
    lo, hi, step = float(lo), float(hi), float(step)
    if not all(map(math.isfinite, (lo, hi, step))) or not step:
        raise CalculatorError("arange requires finite endpoints and a nonzero step")
    _shape((max(0, math.ceil((hi - lo) / step)),))
    return np.arange(lo, hi, step, dtype=np.float64)


def _linear(name, args, kw):
    if name == "norm":
        _valid_call(args, kw, 1)
        return np.linalg.norm(args[0])
    extra = name in {"solve", "lstsq"}
    low = 2 if extra else 1
    _valid_call(args, kw, low, low + int(name == "lstsq"), ("rcond",) if name == "lstsq" else ())
    a = np.asarray(args[0])
    b = np.asarray(args[1]) if extra else None
    _linear_bounds(a, b, square=name not in {"lstsq", "pinv", "matrix_rank"})
    if name == "lstsq":
        if len(args) == 3 and "rcond" in kw:
            raise CalculatorError("rcond supplied twice")
        rcond = args[2] if len(args) == 3 else kw.get("rcond")
        if rcond is not None and (np.ndim(rcond) or not np.isrealobj(rcond) or not np.isfinite(rcond)):
            raise CalculatorError("rcond requires one finite real number or None")
        return np.linalg.lstsq(a, b, rcond=rcond)
    return _LINEAR[name](*args, **kw)


def _fft(name, args, kw):
    if name in {"fftfreq", "rfftfreq"}:
        _valid_call(args, kw, 1, 2, ("d",))
        n = _integer(args[0])
        _shape((n,))
        fn = np.fft.fftfreq if name == "fftfreq" else np.fft.rfftfreq
        if len(args) > 1 and "d" in kw:
            raise CalculatorError("sample spacing supplied twice")
        d = args[1] if len(args) > 1 else kw.get("d", 1)
        if np.ndim(d) or not np.isrealobj(d) or not np.isfinite(d) or d == 0:
            raise CalculatorError("sample spacing must be one finite nonzero real number")
        return fn(n, d=float(d))
    _valid_call(args, kw, 1, 3, ("n", "axis"))
    if (len(args) > 1 and "n" in kw) or (len(args) > 2 and "axis" in kw):
        raise CalculatorError("FFT argument supplied twice")
    a = np.asarray(args[0])
    axis = _integer(args[2] if len(args) > 2 else kw.get("axis", -1), "axis")
    if not -a.ndim <= axis < a.ndim:
        raise CalculatorError(f"axis {axis} outside shape {a.shape}")
    axis %= a.ndim
    n = args[1] if len(args) > 1 else kw.get("n")
    n = _integer(n) if n is not None else ((a.shape[axis] - 1) * 2 if name == "irfft" else a.shape[axis])
    shape = list(a.shape)
    shape[axis] = n
    _shape(shape)
    return _FFT[name](a, n=n, axis=axis)


def _numpy_call(name, args, kw):
    if name not in QUALIFIED_FUNCTIONS:
        raise CalculatorError(f"unsupported numerical function {name}")
    if name.startswith("np.linalg."):
        return _linear(name[10:], args, kw)
    if name.startswith("np.fft."):
        return _fft(name[7:], args, kw)
    name = name[3:]
    if "axis" in kw and kw["axis"] is not None:
        kw["axis"] = _integer(kw["axis"], "axis")
    if name in _JOINS:
        has_axis = name in {"stack", "concatenate"}
        _valid_call(args, kw, 1, 2 if has_axis else 1, ("axis",) if has_axis else ())
        if len(args) == 2:
            if "axis" in kw:
                raise CalculatorError("axis supplied twice")
            kw["axis"] = _integer(args[1], "axis")
        return _join(name, args[0], kw)
    if name in _REDUCTIONS:
        if len(args) == 2 and "axis" in kw:
            raise CalculatorError("axis supplied both positionally and by keyword")
        allowed = ("axis", "ddof") if name in {"std", "var"} else ("axis",)
        _valid_call(args, kw, 1, 2, allowed)
        if "ddof" in kw:
            if np.ndim(kw["ddof"]) or not np.isrealobj(kw["ddof"]) or not np.isfinite(kw["ddof"]):
                raise CalculatorError("ddof must be one finite real number")
            kw["ddof"] = float(kw["ddof"])
        if len(args) == 2 and args[1] is not None:
            args[1] = _integer(args[1], "axis")
        return _REDUCTIONS[name](*args, **kw)
    if name in _UNARY:
        _valid_call(args, kw, 1)
        return _UNARY[name](*args)
    if name in _BINARY or name in {"where", "clip"}:
        _valid_call(args, kw, 2 if name in _BINARY else 3)
        _broadcast(args)
        return (_BINARY.get(name) or {"where": np.where, "clip": np.clip}[name])(*args)
    if name in {"array", "asarray"}:
        _valid_call(args, kw, 1)
        return np.asarray(args[0])
    if name == "arange":
        _valid_call(args, kw, 1, 3)
        return _range(args)
    if name in {"ones", "zeros"}:
        _valid_call(args, kw, 1)
        return (np.ones if name == "ones" else np.zeros)(_shape(args[0]))
    if name == "linspace":
        _valid_call(args, kw, 2, 3, ("num",))
        if len(args) == 3 and "num" in kw:
            raise CalculatorError("num supplied twice")
        n = _integer(args[2] if len(args) == 3 else kw.get("num", 50))
        _shape((n,))
        return np.linspace(float(args[0]), float(args[1]), n)
    if name == "reshape":
        _valid_call(args, kw, 2)
        raw = np.atleast_1d(args[1])
        if raw.ndim != 1 or raw.size > MAX_RANK:
            raise CalculatorError("array dimensions exceed the declared limits")
        shape = tuple(_integer(x) for x in raw)
        if shape.count(-1) > 1 or any(x < -1 for x in shape):
            raise CalculatorError("invalid reshape dimensions")
        _shape([max(1, x) for x in shape])
        try:
            return np.reshape(args[0], shape)
        except ValueError as exc:
            raise CalculatorError(f"cannot reshape {_shape_of(args[0])} to {shape}") from exc
    if name in {"dot", "matmul"}:
        _valid_call(args, kw, 2)
        if name == "dot" and (np.ndim(args[0]) == 0 or np.ndim(args[1]) == 0):
            return np.multiply(*args)
        return _matmul(*args)
    if name == "diff":
        _valid_call(args, kw, 1, 2, ("axis",))
        n = _integer(args[1]) if len(args) > 1 else 1
        if not 0 <= n <= 64:
            raise CalculatorError("difference order must be between 0 and 64")
        _work(np.size(args[0]) * n)
        return np.diff(args[0], n=n, **kw)
    if name == "round":
        _valid_call(args, kw, 1, 2)
        return np.round(args[0], _integer(args[1]) if len(args) > 1 else 0)
    if name == "roll":
        _valid_call(args, kw, 2, allowed=("axis",))
        return np.roll(args[0], _integer(args[1]), **kw)
    if name == "interp":
        _valid_call(args, kw, 3)
        return np.interp(*args)
    _valid_call(args, kw, 2)
    return np.percentile(args[0], float(args[1]))


def _legacy_call(name, args, kw):
    """Preserve published bare semantics, with v17.3 allocation/work admission."""
    if name in {"dot", "matmul"}:
        _valid_call(args, kw, 2)
        return _matmul(*args)
    if any(np.iscomplexobj(x) for x in args):
        if name in _UNARY or name in _REDUCTIONS:
            if name in {"std", "var"}:
                _valid_call(args, kw, 1, 2, ("axis", "ddof"))
                if len(args) == 2:
                    if "ddof" in kw:
                        raise CalculatorError("ddof supplied twice")
                    kw["ddof"] = args.pop()
                kw.setdefault("ddof", 1)
            return _numpy_call("np." + name, args, kw)
        if name not in {"solve", "inv", "pinv", "det", "eigvalsh", "matrix_rank"}:
            raise CalculatorError(f"{name} requires real inputs")
    if name in {"arange", "linspace"}:
        return _numpy_call("np." + name, args, kw)
    if name in {"stack", "concat"}:
        _valid_call(args, kw, 1, MAX_JOIN_INPUTS)
        return _join("column_stack" if name == "stack" else "concatenate", args, {})
    if name in {"where", "hypot", "atan2"}:
        _broadcast(args)
    if name in {"solve", "inv", "pinv", "det", "eigvalsh", "matrix_rank"}:
        return _linear(name, args, kw)
    if name in {"lstsq", "svdvals", "eigvals_magnitude"} and args:
        a = np.asarray(args[0])
        if a.ndim == 1 and name == "lstsq":
            a = a.reshape(-1, 1)
        _linear_bounds(a, np.asarray(args[1]) if name == "lstsq" and len(args) > 1 else None,
                       square=name == "eigvals_magnitude")
    if name == "polyfit" and len(args) == 3:
        degree = _integer(args[2])
        if not 0 <= degree <= 64 or np.ndim(args[0]) != 1 or np.ndim(args[1]) != 1:
            raise CalculatorError("polyfit expects vectors and degree 0 to 64")
        _shape((np.size(args[0]), degree + 1))
        _work(np.size(args[0]) * (degree + 1)**2)
    if name == "polyval" and len(args) == 2:
        if np.ndim(args[0]) != 1:
            raise CalculatorError("polyval expects a vector of coefficients")
        _work(np.size(args[0]) * np.size(args[1]))
    if name == "corrcoef" and any(np.ndim(a) != 1 for a in args):
        raise CalculatorError("corrcoef requires two vectors")
    if name in legacy._REDUCTION_KEYWORDS:
        _valid_call(args, kw, 1, 2, ("axis",))
    if not set(kw) <= set(legacy._CALL_KEYWORDS.get(name, ())):
        raise CalculatorError(f"unsupported keyword in {name}")
    function = legacy.FUNCTIONS[name]
    try:
        return function(*args, **kw)
    except TypeError as exc:
        try:
            signature = inspect.signature(function)
        except (TypeError, ValueError):
            raise exc
        try:
            signature.bind(*args, **kw)
        except TypeError:
            raise CalculatorError(
                f"argument mismatch for {signature}. Received {len(args)} positional arguments "
                f"and keywords {_brief(list(kw))}"
            ) from exc
        raise


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _name(node.value) + "." + node.attr
    return ""


class _NumericEvaluator(legacy._Evaluator):
    def __init__(self, names):
        super().__init__(names)
        self.live_bytes = 0
        self.buffers = {}
        for array in names.values():
            self.track_buffer(array)

    def track_buffer(self, array):
        # Views share a single allocation. Releasing the final reference retires
        # its charge. Native kernel scratch remains subject to the worker RSS cap.
        while isinstance(array.base, np.ndarray):
            array = array.base
        key = id(array)
        if key in self.buffers:
            return
        size = array.nbytes
        if self.live_bytes + size > MAX_ARRAY_BYTES:
            raise CalculatorError("live numeric-array byte limit exceeded")
        self.live_bytes += size

        def release(_):
            self.buffers.pop(key)
            self.live_bytes -= size

        self.buffers[key] = weakref.ref(array, release)

    def visit(self, node):
        value = super().visit(node)
        arrays = value if isinstance(value, tuple) else (value,)
        for array in arrays:
            if isinstance(array, np.ndarray):
                _shape(array.shape)
                if array.dtype.kind not in "biufc":
                    raise CalculatorError("numeric arrays required", node)
                try:
                    self.track_buffer(array)
                except CalculatorError as exc:
                    raise CalculatorError(str(exc), node) from exc
        return value

    def assign(self, statement):
        if len(statement.targets) != 1:
            raise CalculatorError("assign to one name or a tuple of names", statement)
        target = statement.targets[0]
        targets = target.elts if isinstance(target, (ast.Tuple, ast.List)) else (target,)
        if not all(isinstance(t, ast.Name) for t in targets):
            raise CalculatorError("assignment requires local names", target)
        val = self.visit(statement.value)
        if isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(val, (tuple, np.ndarray)) or (isinstance(val, np.ndarray) and val.ndim == 0):
                raise CalculatorError("assignment requires a sequence", target)
            if len(val) != len(targets):
                raise CalculatorError("unpacking length differs from target count", target)
            self.names.update((t.id, v) for t, v in zip(targets, val, strict=True))
        else:
            self.names[target.id] = val

    def visit_Constant(self, node):
        if node.value is None or isinstance(node.value, bool):
            return node.value
        v = super().visit_Constant(node)
        return float(v) if isinstance(v, int) and v.bit_length() > 63 else v

    def visit_Attribute(self, node):
        name = _name(node)
        if name in {"np.pi", "np.e", "np.inf"}:
            return legacy.CONSTANTS[node.attr]
        if node.attr not in _ARRAY_ATTRIBUTES:
            raise CalculatorError("unsupported numeric attribute")
        a = np.asarray(self.visit(node.value))
        return _ARRAY_ATTRIBUTES[node.attr](a)

    def visit_Call(self, node):
        name = _name(node.func)
        if name not in legacy.FUNCTIONS and name not in QUALIFIED_FUNCTIONS:
            raise CalculatorError(f"unsupported numerical function {name[:80]}")
        if any(k.arg is None for k in node.keywords) or len({k.arg for k in node.keywords}) != len(node.keywords):
            raise CalculatorError("call requires distinct named keywords")
        args = []
        for i, arg in enumerate(node.args):
            if i == 0 and name.removeprefix("np.") in _JOINS and name.startswith("np.") and isinstance(arg, (ast.List, ast.Tuple)):
                args.append(tuple(self.visit(item) for item in arg.elts))
            else:
                try:
                    args.append(self.visit(arg))
                except CalculatorError as exc:
                    if exc.node is arg and isinstance(arg, (ast.Tuple, ast.List)):
                        raise CalculatorError(f"{name} argument: {exc.reason}", arg) from exc
                    raise
        kw = {k.arg: self.visit(k.value) for k in node.keywords}
        try:
            with np.errstate(all="ignore"):
                return _numpy_call(name, args, kw) if name.startswith("np.") else _legacy_call(name, args, kw)
        except CalculatorError as exc:
            if exc.node is not None:
                raise
            reason = exc.reason
        except np.exceptions.AxisError as exc:
            reason = (f"axis {str(exc.axis)[:32]} outside rank {exc.ndim}. "
                      f"Argument shapes {_brief([_shape_of(x) for x in args])}")
        except np.linalg.LinAlgError as exc:
            known = {"Singular matrix", "Eigenvalues did not converge", "SVD did not converge",
                     "Array must not contain infs or NaNs", "SVD did not converge in Linear Least Squares"}
            cause = str(exc) if str(exc) in known else "linear algebra operation failed"
            reason = f"{cause}. Argument shapes {_brief([_shape_of(x) for x in args])}"
        except (ArithmeticError, IndexError, TypeError, ValueError) as exc:
            reason = f"{type(exc).__name__} for argument shapes {_brief([_shape_of(x) for x in args])}"
        raise CalculatorError(reason, node, construct=f"{name} call")

    def visit_UnaryOp(self, node):
        x = self.visit(node.operand)
        if isinstance(node.op, ast.UAdd):
            return np.positive(x)
        if isinstance(node.op, ast.USub):
            return np.negative(x)
        return self.generic_visit(node)

    def visit_BinOp(self, node):
        a, b = self.visit(node.left), self.visit(node.right)
        if isinstance(node.op, ast.MatMult):
            return _matmul(a, b)
        _broadcast((a, b))
        op = legacy._BINARY.get(type(node.op))
        if isinstance(node.op, ast.Pow):
            return np.power(np.asarray(a, dtype=np.complex128 if np.iscomplexobj(a) else np.float64), b)
        if op is None:
            raise CalculatorError("unsupported arithmetic operator")
        dtype = np.complex128 if np.iscomplexobj(a) or np.iscomplexobj(b) else np.float64
        return op(np.asarray(a, dtype=dtype), np.asarray(b, dtype=dtype))

    def visit_Compare(self, node):
        if len(node.ops) != 1 or type(node.ops[0]) not in legacy._COMPARE:
            raise CalculatorError("unsupported comparison")
        a, b = self.visit(node.left), self.visit(node.comparators[0])
        _broadcast((a, b))
        return legacy._COMPARE[type(node.ops[0])](np.asarray(a), np.asarray(b))

    def visit_List(self, node):
        items = [self.visit(item) for item in node.elts]
        if items:
            shape = np.shape(items[0])
            for index, item in enumerate(items[1:], 2):
                other = np.shape(item)
                if other != shape:
                    raise CalculatorError(
                        f"array elements must form a rectangular numeric array. "
                        f"Elements 1 and {index} have shapes {shape} and {other}", node
                    )
            _shape((len(items), *shape))
        array = np.asarray(items)
        return array.astype(np.float64) if array.dtype.kind in "iu" else array

    visit_Tuple = visit_List

    def visit_Subscript(self, node):
        target = self.visit(node.value)
        if isinstance(target, tuple):
            return target[_integer(self.visit(node.slice), "index")]
        if not isinstance(target, np.ndarray):
            raise CalculatorError("only arrays or result tuples may be indexed")
        specs = node.slice.elts if isinstance(node.slice, ast.Tuple) else (node.slice,)
        if sum(not (isinstance(s,ast.Constant) and s.value is None) for s in specs) > target.ndim:
            raise CalculatorError(f"{len(specs)} indices for shape {target.shape}")
        axis = 0
        indices = []
        advanced = False
        for spec in specs:
            if isinstance(spec, ast.Slice):
                indices.append(slice(*(None if p is None else _integer(self.visit(p), "slice")
                                       for p in (spec.lower, spec.upper, spec.step))))
            else:
                pos = self.visit(spec)
                if pos is None:
                    indices.append(None)
                    continue
                if np.ndim(pos) == 0:
                    idx = _integer(pos, "index")
                    if not -target.shape[axis] <= idx < target.shape[axis]:
                        raise CalculatorError(f"IndexError: index {idx} outside axis {axis} of shape {target.shape}")
                    indices.append(idx)
                else:
                    pos = np.asarray(pos)
                    if advanced or pos.ndim != 1:
                        raise CalculatorError("at most one one-dimensional index vector is supported", spec)
                    advanced = True
                    if pos.dtype.kind == "b":
                        if pos.size != target.shape[axis]:
                            raise CalculatorError("mask length differs from axis length", spec)
                    else:
                        if not np.all(np.isfinite(pos)) or not np.all(pos == np.trunc(pos)):
                            raise CalculatorError("index vector must contain finite integers", spec)
                        if np.any(pos < -target.shape[axis]) or np.any(pos >= target.shape[axis]):
                            raise CalculatorError("index vector outside axis", spec)
                        _shape((*target.shape[:axis], pos.size, *target.shape[axis+1:]))
                        pos = pos.astype(np.intp)
                    indices.append(pos)
            axis += 1
        return target[tuple(indices)]


def evaluate_numeric(expression: str, names: dict, *, substrate_version: str = "v17.3"):
    """Trusted arithmetic entry point for offline qualification on resolved arrays."""
    source_limit, syntax_limit = SYNTAX_LIMITS[substrate_version]
    arrays = {key: np.asarray(value, dtype=np.float64) for key, value in names.items()}
    with np.errstate(all="ignore"):
        value, node = legacy._evaluate_program(expression, arrays, evaluator_type=_NumericEvaluator,
                                               statement_limit=MAX_STATEMENTS, source_limit=source_limit,
                                               syntax_limit=syntax_limit)
    if value is None or isinstance(value, tuple) or np.iscomplexobj(value):
        raise CalculatorError("final result must be a real scalar or rectangular numeric array", node)
    if not np.all(np.isfinite(value)):
        raise CalculatorError("result is not finite", node)
    return legacy._format_result(value, node)


def _restrict_worker():
    """Drop OS capabilities after trusted imports and before parsing the program."""
    import ctypes
    import errno
    import resource
    import signal
    import sys

    # ceil includes the small startup CPU charge of this fresh process.
    usage = resource.getrusage(resource.RUSAGE_SELF)
    cpu = math.ceil(usage.ru_utime + usage.ru_stime + MAX_CPU_SECONDS)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.setitimer(signal.ITIMER_PROF, MAX_CPU_SECONDS)
    if sys.platform == "darwin":
        sandbox = ctypes.CDLL("/usr/lib/libsandbox.1.dylib")
        error = ctypes.c_char_p()
        # Numeric code and inherited stdin/stdout need no file, network, or child access.
        profile = b"(version 1)(deny default)(allow sysctl-read)"
        if sandbox.sandbox_init(profile, 0, ctypes.byref(error)) != 0:
            raise RuntimeError("numeric worker isolation unavailable")
    elif sys.platform.startswith("linux"):
        # Bound further virtual allocation, independent of the BLAS image already mapped.
        import os
        current = int(Path("/proc/self/statm").read_text().split()[0]) * os.sysconf("SC_PAGE_SIZE")
        ceiling = current + MAX_RSS_BYTES
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if hard != resource.RLIM_INFINITY:
            ceiling = min(ceiling, hard)
        if soft != resource.RLIM_INFINITY:
            ceiling = min(ceiling, soft)
        resource.setrlimit(resource.RLIMIT_AS, (ceiling, ceiling))
        sec = ctypes.CDLL("libseccomp.so.2")
        sec.seccomp_init.argtypes = [ctypes.c_uint32]
        sec.seccomp_init.restype = ctypes.c_void_p
        sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
        sec.seccomp_load.argtypes = [ctypes.c_void_p]
        sec.seccomp_release.argtypes = [ctypes.c_void_p]
        sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
        ctx = sec.seccomp_init(0x00050000 | errno.EPERM)
        if not ctx:
            raise RuntimeError("numeric worker isolation unavailable")
        try:
            for syscall in (
                "read write close fstat lseek brk mmap mmap2 munmap mremap mprotect madvise "
                "futex futex_time64 sched_yield sched_getaffinity clock_gettime gettimeofday "
                "getpid gettid getrusage rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack "
                "exit exit_group"
            ).split():
                nr = sec.seccomp_syscall_resolve_name(syscall.encode())
                if nr >= 0 and sec.seccomp_rule_add(ctx, 0x7fff0000, nr, 0) != 0:
                    raise RuntimeError("numeric worker isolation unavailable")
            if sec.seccomp_load(ctx) != 0:
                raise RuntimeError("numeric worker isolation unavailable")
        finally:
            sec.seccomp_release(ctx)
    else:
        raise RuntimeError("numeric worker isolation unavailable on this host")


def _worker():
    import json
    import resource
    import struct
    import sys

    # Complete NumPy's lazy imports before the capability drop.
    np.linalg.lstsq(np.eye(2), np.ones(2), rcond=None)
    np.linalg.eig(np.eye(2))
    np.fft.rfft(np.ones(2))
    np.percentile(np.ones(2), 50)
    import encodings.unicode_escape  # noqa: F401 - parser for non-ASCII source
    _restrict_worker()
    data = sys.stdin.buffer
    length, = struct.unpack("!I", data.read(4))
    if length > 100_000:
        raise ValueError("invalid numerical input header")
    header = json.loads(data.read(length))
    names = {}
    for key, count in header["bindings"]:
        if len(names) >= legacy.MAX_BINDINGS or not 0 <= count <= MAX_COLUMN_SAMPLES:
            raise ValueError("numeric binding limits exceeded")
        names[key] = np.frombuffer(data.read(count * 8), dtype="<f8", count=count)
    try:
        result = evaluate_numeric(header["expression"], names,
                                  substrate_version=header["substrate_version"]).as_dict()
        payload = {"result": result}
    except (CalculatorError, TypeError, ValueError, ArithmeticError, MemoryError) as exc:
        payload = {"error": str(exc)[:600] or "numeric allocation failed"}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    payload["peak_rss_bytes"] = peak if sys.platform == "darwin" else peak * 1024
    sys.stdout.write(json.dumps(payload, allow_nan=False))


def _resident_bytes(pid):
    import ctypes
    import os
    import sys

    if sys.platform.startswith("linux"):
        try:
            return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (FileNotFoundError, ProcessLookupError, IndexError):
            return 0
    if sys.platform == "darwin":
        # PROC_PIDTASKINFO: pti_virtual_size, pti_resident_size, followed by counters.
        buf = (ctypes.c_uint64 * 32)()
        libc = ctypes.CDLL("/usr/lib/libproc.dylib")
        sz = libc.proc_pidinfo(pid, 4, 0, ctypes.byref(buf), ctypes.sizeof(buf))
        return buf[1] if sz >= 16 else 0
    raise CalculatorError("numeric worker isolation unavailable on this host")


def compute(expression: str, names: dict, *, substrate_version: str = "v17.3") -> legacy.ComputeResult:
    """Dispatch numeric inputs only to a one-shot capability-restricted worker."""
    import json
    import struct
    import subprocess
    import sys
    import threading

    source_limit, _ = SYNTAX_LIMITS[substrate_version]
    if not isinstance(expression, str) or len(expression) > source_limit:
        raise CalculatorError(f"program must be text with at most {source_limit} characters")
    if len(names) > legacy.MAX_BINDINGS:
        raise CalculatorError("numeric binding limit exceeded")
    bindings = []
    chunks = []
    for key, value in names.items():
        if not isinstance(key, str) or not key.isidentifier() or len(key) > MAX_BINDING_NAME_CHARS:
            raise CalculatorError("invalid numeric binding name")
        a = np.asarray(value, dtype="<f8")
        if a.ndim != 1 or a.size > MAX_COLUMN_SAMPLES or not np.all(np.isfinite(a)):
            raise CalculatorError("bindings must be finite vectors within the column sample limit")
        bindings.append((key, a.size))
        chunks.append(a.tobytes())
    header = json.dumps({"expression": expression, "bindings": bindings,
                         "substrate_version": substrate_version}).encode()
    request = b"".join([struct.pack("!I", len(header)), header, *chunks])
    env = {key: "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    done = threading.Event()
    exceeded = threading.Event()
    with subprocess.Popen([sys.executable, "-I", "-B", str(Path(__file__).resolve())],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          cwd="/", env=env, close_fds=True) as child:
        def monitor():
            while not done.wait(0.02):
                if _resident_bytes(child.pid) > MAX_RSS_BYTES:
                    exceeded.set()
                    child.kill()
                    return

        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        try:
            try:
                output, _ = child.communicate(request, timeout=MAX_WALL_SECONDS)
            except subprocess.TimeoutExpired as exc:
                child.kill()
                child.wait()
                raise CalculatorError("numeric worker wall-time limit exceeded") from exc
        finally:
            done.set()
            watcher.join()
    if exceeded.is_set():
        raise CalculatorError("numeric worker resident-memory limit exceeded")
    if child.returncode:
        import signal
        if child.returncode in {-signal.SIGPROF, -signal.SIGXCPU}:
            raise CalculatorError("numeric worker CPU-time limit exceeded")
        raise NumericWorkerError(f"numeric worker could not complete (status {child.returncode})")
    reply = json.loads(output)
    if reply["peak_rss_bytes"] > MAX_RSS_BYTES:
        raise CalculatorError("numeric worker resident-memory limit exceeded")
    if "error" in reply:
        raise CalculatorError(reply["error"])
    r = reply["result"]
    return legacy.ComputeResult(r.get("value"), tuple(r.get("values", ())), tuple(r["shape"]),
                                r["size"], r["truncated"])


def check_worker(substrate_version: str = "v17.3") -> None:
    """Verify host isolation and both native numerical libraries before an entrant is called."""
    program = "np.linalg.lstsq([[2]],[1],rcond=None)[0][0]+np.fft.rfft([2]).real[0]"
    if compute(program, {}, substrate_version=substrate_version).scalar != 2.5:
        raise NumericWorkerError("numeric worker qualification returned an unexpected value")


if __name__ == "__main__":
    _worker()
