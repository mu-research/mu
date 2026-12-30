"""Symbolic dimensions.

A dimension is an `int`, a `Var` (named, optionally bounded), or an `Expr`
(minimal expression tree with constant folding and canonical argument order).

Equality is structural. There is no ordering and no truthiness: unprovable
relations fail loudly instead of silently picking a branch.
"""

from __future__ import annotations

from typing import Mapping


def _as_dim(value: Dim) -> Dim:
    if isinstance(value, bool) or not isinstance(value, (int, Var, Expr)):
        raise TypeError(f"dimension must be int, Var or Expr, got {value!r}")
    return value


class Var:
    __slots__ = ("name", "lo", "hi")

    def __init__(self, name: str, lo: int = 0, hi: int | None = None):
        if not isinstance(name, str) or not name:
            raise ValueError("Var needs a non-empty name")
        if isinstance(lo, bool) or not isinstance(lo, int):
            raise TypeError("Var bounds must be ints")
        if hi is not None and (
            isinstance(hi, bool) or not isinstance(hi, int) or hi < lo
        ):
            raise ValueError("Var hi must be an int >= lo")
        self.name = name
        self.lo = lo
        self.hi = hi

    def __repr__(self):
        if self.hi is None:
            return (
                f"Var({self.name})"
                if self.lo == 0
                else f"Var({self.name}, lo={self.lo})"
            )
        return f"Var({self.name}, {self.lo}..{self.hi})"

    def __eq__(self, other):
        return (
            isinstance(other, Var)
            and self.name == other.name
            and self.lo == other.lo
            and self.hi == other.hi
        )

    def __hash__(self):
        return hash((Var, self.name, self.lo, self.hi))

    def __add__(self, other: Dim) -> Dim:
        return make_expr("add", (self, _as_dim(other)))

    def __radd__(self, other: Dim) -> Dim:
        return make_expr("add", (_as_dim(other), self))

    def __sub__(self, other: Dim) -> Dim:
        return self + (_as_dim(other) * -1)

    def __rsub__(self, other: Dim) -> Dim:
        return _as_dim(other) + (self * -1)

    def __mul__(self, other: Dim) -> Dim:
        return make_expr("mul", (self, _as_dim(other)))

    def __rmul__(self, other: Dim) -> Dim:
        return make_expr("mul", (_as_dim(other), self))

    def __floordiv__(self, other: Dim) -> Dim:
        return make_expr("floordiv", (self, _as_dim(other)))

    def __rfloordiv__(self, other: Dim) -> Dim:
        return make_expr("floordiv", (_as_dim(other), self))

    def __mod__(self, other: Dim) -> Dim:
        return make_expr("mod", (self, _as_dim(other)))

    def __rmod__(self, other: Dim) -> Dim:
        return make_expr("mod", (_as_dim(other), self))


class Expr:
    __slots__ = ("op", "args")

    def __init__(self, op: str, args: tuple[Dim, ...]):
        self.op = op
        self.args = args

    def __repr__(self):
        if self.op in ("max", "min"):
            return f"{self.op}({', '.join(repr(a) for a in self.args)})"
        symbols = {"add": "+", "mul": "*", "floordiv": "//", "mod": "%"}
        return "(" + f" {symbols[self.op]} ".join(repr(a) for a in self.args) + ")"

    def __eq__(self, other):
        return (
            isinstance(other, Expr) and self.op == other.op and self.args == other.args
        )

    def __hash__(self):
        return hash((Expr, self.op, self.args))

    def __add__(self, other: Dim) -> Dim:
        return make_expr("add", (self, _as_dim(other)))

    def __radd__(self, other: Dim) -> Dim:
        return make_expr("add", (_as_dim(other), self))

    def __sub__(self, other: Dim) -> Dim:
        return self + (_as_dim(other) * -1)

    def __rsub__(self, other: Dim) -> Dim:
        return _as_dim(other) + (self * -1)

    def __mul__(self, other: Dim) -> Dim:
        return make_expr("mul", (self, _as_dim(other)))

    def __rmul__(self, other: Dim) -> Dim:
        return make_expr("mul", (_as_dim(other), self))

    def __floordiv__(self, other: Dim) -> Dim:
        return make_expr("floordiv", (self, _as_dim(other)))

    def __rfloordiv__(self, other: Dim) -> Dim:
        return make_expr("floordiv", (_as_dim(other), self))

    def __mod__(self, other: Dim) -> Dim:
        return make_expr("mod", (self, _as_dim(other)))

    def __rmod__(self, other: Dim) -> Dim:
        return make_expr("mod", (_as_dim(other), self))


Dim = int | Var | Expr


_COMMUTATIVE = ("add", "mul", "max", "min")


def _fold(op: str, args: tuple[Dim, ...]) -> Dim | None:
    ints = [a for a in args if isinstance(a, int)]
    if len(ints) != len(args):
        return None
    if op == "add":
        return sum(ints)
    if op == "mul":
        out = 1
        for a in ints:
            out *= a
        return out
    if op == "floordiv":
        return ints[0] // ints[1]
    if op == "mod":
        return ints[0] % ints[1]
    if op == "max":
        return max(ints)
    if op == "min":
        return min(ints)
    raise ValueError(f"unknown dim op {op!r}")


def _flatten_mul_args(args: tuple[Dim, ...]) -> tuple[Dim, ...]:
    flat: list[Dim] = []

    def walk(arg: Dim) -> None:
        if isinstance(arg, Expr) and arg.op == "mul":
            for sub in arg.args:
                walk(sub)
        else:
            flat.append(arg)

    for arg in args:
        walk(arg)
    return tuple(flat)


def make_expr(op: str, args: tuple[Dim, ...]) -> Dim:
    args = tuple(_as_dim(a) for a in args)
    if op in ("floordiv", "mod") and len(args) != 2:
        raise ValueError(f"{op} needs exactly two dims")
    if op not in ("add", "mul", "floordiv", "mod", "max", "min"):
        raise ValueError(f"unknown dim op {op!r}")
    if op == "mul":
        flat = _flatten_mul_args(args)
        int_factor = 1
        has_int = False
        symbolic: list[Dim] = []
        for arg in flat:
            if isinstance(arg, int):
                has_int = True
                int_factor *= arg
            else:
                symbolic.append(arg)
        if has_int and int_factor == 0:
            return 0
        if has_int and int_factor != 1:
            symbolic.append(int_factor)
        if not symbolic:
            return 1
        if len(symbolic) == 1:
            return symbolic[0]
        return Expr("mul", tuple(sorted(symbolic, key=repr)))
    folded = _fold(op, args)
    if folded is not None:
        return folded
    if op == "add":
        args = tuple(a for a in args if a != 0)
    elif op == "floordiv" and args[1] == 1:
        return args[0]
    elif op == "mod" and args[1] == 1:
        return 0
    elif op in ("max", "min"):
        args = tuple(dict.fromkeys(args))
    if not args:
        return 0 if op == "add" else 1
    if len(args) == 1 and op in ("add", "mul", "max", "min"):
        return args[0]
    if op in _COMMUTATIVE:
        args = tuple(sorted(args, key=repr))
    return Expr(op, args)


def _eval_op(op: str, values: list[int]) -> int:
    result = _fold(op, tuple(values))
    assert isinstance(result, int)
    return result


def resolve(dim: Dim, bindings: dict[str, int]) -> int:
    if isinstance(dim, bool):
        raise TypeError(f"cannot resolve dimension {dim!r}")
    if isinstance(dim, int):
        return dim
    if isinstance(dim, Var):
        if dim.name not in bindings:
            raise KeyError(
                f"symbolic dim {dim.name!r} is not bound (bindings={bindings})"
            )
        value = bindings[dim.name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"binding for {dim.name!r} must be an int")
        return value
    if isinstance(dim, Expr):
        return _eval_op(dim.op, [resolve(a, bindings) for a in dim.args])
    raise TypeError(f"cannot resolve dimension {dim!r}")


def resolve_shape(shape: tuple[Dim, ...], bindings: dict[str, int]) -> tuple[int, ...]:
    return tuple(resolve(d, bindings) for d in shape)


def _iter_vars(value) -> list[Var]:
    if isinstance(value, bool):
        raise TypeError(f"dimension must not be bool, got {value!r}")
    if isinstance(value, int):
        return []
    if isinstance(value, Var):
        return [value]
    if isinstance(value, Expr):
        out: list[Var] = []
        for arg in value.args:
            out.extend(_iter_vars(arg))
        return out
    if isinstance(value, (tuple, list)):
        out = []
        for item in value:
            out.extend(_iter_vars(item))
        return out
    raise TypeError(f"expected Dim or dim shape, got {value!r}")


def free_vars(*values) -> tuple[Var, ...]:
    """Canonical, deduplicated variables referenced by dims/shapes/expressions."""
    found: dict[str, Var] = {}
    for var in _iter_vars(values):
        previous = found.get(var.name)
        if previous is not None and previous != var:
            raise ValueError(
                f"conflicting bounds for symbolic var {var.name!r}: "
                f"{previous!r} vs {var!r}"
            )
        found[var.name] = var
    return tuple(
        sorted(
            found.values(), key=lambda v: (v.name, v.lo, -1 if v.hi is None else v.hi)
        )
    )


def validate_env(
    vars: tuple[Var, ...], env: Mapping[str, int] | None
) -> tuple[int, ...]:
    """Resolve an ordered variable tuple from a name -> int environment."""
    env = {} if env is None else env
    out: list[int] = []
    for var in vars:
        if var.name not in env:
            raise ValueError(f"sym_env is missing variable {var.name!r}")
        value = env[var.name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"sym_env[{var.name!r}] must be an int, got {value!r}")
        if value < var.lo or (var.hi is not None and value > var.hi):
            raise ValueError(
                f"sym_env[{var.name!r}]={value} is outside "
                f"[{var.lo}, {var.hi if var.hi is not None else 'inf'}]"
            )
        out.append(value)
    return tuple(out)


def _mul_interval(a, b):
    a_lo, a_hi = a
    b_lo, b_hi = b
    if a_hi is not None and b_hi is not None:
        corners = (a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi)
        return min(corners), max(corners)
    # For an unbounded upper end, a sound lower bound needs non-negative
    # factors; otherwise the interval cannot be bounded here.
    if a_lo >= 0 and b_lo >= 0:
        return a_lo * b_lo, None
    raise ValueError("cannot bound product with an unbounded negative factor")


def _bounds(dim: Dim) -> tuple[int, int | None]:
    if isinstance(dim, bool):
        raise TypeError(f"dimension must not be bool, got {dim!r}")
    if isinstance(dim, int):
        return dim, dim
    if isinstance(dim, Var):
        return dim.lo, dim.hi
    if not isinstance(dim, Expr):
        raise TypeError(f"cannot bound dimension {dim!r}")
    if dim.op == "add":
        lo = 0
        hi: int | None = 0
        for a in dim.args:
            a_lo, a_hi = _bounds(a)
            lo += a_lo
            if hi is None or a_hi is None:
                hi = None
            else:
                hi += a_hi
        return lo, hi
    if dim.op == "mul":
        acc: tuple[int, int | None] = (1, 1)
        for a in dim.args:
            acc = _mul_interval(acc, _bounds(a))
        return acc
    if dim.op == "floordiv":
        a, b = dim.args
        a_lo, a_hi = _bounds(a)
        b_lo, b_hi = _bounds(b)
        if b_lo <= 0:
            raise ValueError("floordiv denominator must be positive")
        if a_lo < 0:
            raise ValueError("floordiv numerator must be non-negative")
        if b_hi is None:
            raise ValueError("floordiv denominator must be bounded")
        hi_q = None if a_hi is None else a_hi // b_lo
        return a_lo // b_hi, hi_q
    if dim.op == "mod":
        a, b = dim.args
        if isinstance(b, bool) or not isinstance(b, int) or b <= 0:
            raise ValueError("mod denominator must be a positive int")
        a_lo, a_hi = _bounds(a)
        if a_lo < 0:
            raise ValueError("mod numerator must be non-negative")
        if a_hi is None:
            return 0, b - 1
        return 0, min(a_hi, b - 1)
    if dim.op in ("min", "max"):
        bounds = [_bounds(a) for a in dim.args]
        lowers = [lo for lo, _ in bounds]
        uppers = [hi for _, hi in bounds]
        lo = min(lowers) if dim.op == "min" else max(lowers)
        if any(hi is None for hi in uppers):
            return lo, None
        concrete_uppers = [hi for hi in uppers if hi is not None]
        hi = min(concrete_uppers) if dim.op == "min" else max(concrete_uppers)
        return lo, hi
    raise ValueError(f"unsupported dim op {dim.op!r}")


def min_value(dim: Dim) -> int:
    """Lower bound of an integer dimension expression."""
    return _bounds(dim)[0]


def max_value(dim: Dim) -> int:
    """Upper bound of an integer dimension expression.

    Raises `ValueError` when a variable is unbounded or the operation has no
    interval rule; workspace sizing and static bound checks must fail loudly.
    """
    lo, hi = _bounds(dim)
    if hi is None:
        raise ValueError(f"symbolic dimension {dim!r} is unbounded")
    return hi


def render_dim(dim: Dim, var_map: Mapping[str, str]) -> str:
    """Render a Dim as a C/MSL integer expression from `var_map`."""
    if isinstance(dim, bool):
        raise TypeError(f"cannot render bool dimension {dim!r}")
    if isinstance(dim, int):
        return str(dim)
    if isinstance(dim, Var):
        try:
            return var_map[dim.name]
        except KeyError as exc:
            raise KeyError(
                f"symbolic var {dim.name!r} has no rendered binding"
            ) from exc
    if not isinstance(dim, Expr):
        raise TypeError(f"cannot render dimension {dim!r}")
    parts = [render_dim(a, var_map) for a in dim.args]
    if dim.op == "add":
        return "(" + " + ".join(parts) + ")"
    if dim.op == "mul":
        return "(" + " * ".join(parts) + ")"
    if dim.op == "floordiv":
        return f"(({parts[0]}) / ({parts[1]}))"
    if dim.op == "mod":
        return f"(({parts[0]}) % ({parts[1]}))"
    if dim.op in ("max", "min"):
        op = ">" if dim.op == "max" else "<"
        out = parts[0]
        for part in parts[1:]:
            out = f"(({out}) {op} ({part}) ? ({out}) : ({part}))"
        return out
    raise ValueError(f"unknown dim op {dim.op!r}")


def is_one(dim: Dim) -> bool:
    return _as_dim(dim) == 1


def is_zero(dim: Dim) -> bool:
    return isinstance(dim, int) and dim == 0


def prod(dims: tuple[Dim, ...]) -> Dim:
    out: Dim = 1
    for d in dims:
        out = out * _as_dim(d)
    return out


def broadcast_shapes(a: tuple[Dim, ...], b: tuple[Dim, ...]) -> tuple[Dim, ...]:
    a, b = tuple(_as_dim(d) for d in a), tuple(_as_dim(d) for d in b)
    if a == b:
        return a
    width = max(len(a), len(b))
    a = (1,) * (width - len(a)) + a
    b = (1,) * (width - len(b)) + b
    out = []
    for x, y in zip(a, b):
        if x == y:
            out.append(x)
        elif is_one(x):
            out.append(y)
        elif is_one(y):
            out.append(x)
        else:
            raise ValueError(
                f"cannot broadcast dimensions {x!r} and {y!r} in {a} vs {b}"
            )
    return tuple(out)


def strides_for_shape(shape: tuple[Dim, ...]) -> tuple[Dim, ...]:
    """Row-major strides for `shape` (symbolic dims stay symbolic)."""
    shape = tuple(_as_dim(d) for d in shape)
    strides: list[Dim] = []
    stride: Dim = 1
    for dim in reversed(shape):
        strides.append(stride)
        stride = stride * (dim if not is_zero(dim) else 1)
    return tuple(reversed(strides))


def is_contiguous(shape: tuple[Dim, ...], strides: tuple[Dim, ...]) -> bool:
    return tuple(strides) == strides_for_shape(tuple(shape))
