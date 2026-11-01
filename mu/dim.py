"""Symbolic dimensions.

A dimension is an `int`, a `Var` (named, optionally bounded), or an `Expr`
(minimal expression tree with constant folding and canonical argument order).

Equality is structural. There is no ordering and no truthiness: unprovable
relations fail loudly instead of silently picking a branch.
"""

from __future__ import annotations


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


def make_expr(op: str, args: tuple[Dim, ...]) -> Dim:
    args = tuple(_as_dim(a) for a in args)
    if op in ("floordiv", "mod") and len(args) != 2:
        raise ValueError(f"{op} needs exactly two dims")
    if op not in ("add", "mul", "floordiv", "mod", "max", "min"):
        raise ValueError(f"unknown dim op {op!r}")
    folded = _fold(op, args)
    if folded is not None:
        return folded
    if op == "add":
        args = tuple(a for a in args if a != 0)
    elif op == "mul":
        if any(a == 0 for a in args):
            return 0
        args = tuple(a for a in args if a != 1)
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
    shape = tuple(_as_dim(d) for d in shape)
    strides: list[Dim] = []
    stride: Dim = 1
    for dim in reversed(shape):
        strides.append(stride)
        stride = stride * (dim if not is_zero(dim) else 1)
    return tuple(reversed(strides))


def is_contiguous(shape: tuple[Dim, ...], strides: tuple[Dim, ...]) -> bool:
    return tuple(strides) == strides_for_shape(tuple(shape))
