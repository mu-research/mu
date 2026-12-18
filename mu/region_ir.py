"""Region IR: a tile-first fused-region program (Stage 3A, slice 1).

A `Region` is one kernel described as an ordered loop nest over target-neutral
buffers, loads/stores, elementwise ops, and reductions. Loop axes carry a kind
(`serial`, `parallel`, `reduction`) and an optional tile factor; buffers carry
an address space (`global`, `scratchpad`). No thread, pointer, or hardware
intrinsic types appear here.

The CPU lowering treats every buffer as `global` and every axis as serial; the
annotations exist so a GPU lowering can map the same program to threadgroups,
shared memory, and matrix units. `Matmul` is a composite tile stage with
explicit operand strides, so a transposed operand needs no materialization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mu.stitch import Op

__all__ = [
    "AXIS_KINDS",
    "BUFFER_SPACES",
    "ELEM_OPS",
    "MM_ACCUM",
    "MM_COL_AXIS",
    "MM_K_AXIS",
    "MM_ROW_AXIS",
    "UNARY_ELEM_OPS",
    "REDUCE_KINDS",
    "Axis",
    "Buffer",
    "Index",
    "Const",
    "Load",
    "Ref",
    "Elem",
    "Let",
    "For",
    "Reduce",
    "Store",
    "Matmul",
    "Region",
]

AXIS_KINDS = ("serial", "parallel", "reduction")
BUFFER_SPACES = ("global", "scratchpad")
ELEM_OPS = frozenset(
    {
        Op.ADD,
        Op.SUB,
        Op.MUL,
        Op.DIV,
        Op.EXP,
        Op.LOG,
        Op.SQRT,
        Op.TANH,
        Op.EQ,
    }
)
UNARY_ELEM_OPS = frozenset({Op.EXP, Op.LOG, Op.SQRT, Op.TANH})
REDUCE_KINDS = (Op.SUM, Op.MAX)

# Implicit coordinate axes for Matmul operand/epilogue expressions. Builders
# index loads in those expressions with these names; a backend binds them to
# its own row/k/column loop coordinates and the accumulator value.
MM_ROW_AXIS = "mu_mm_row"
MM_K_AXIS = "mu_mm_kdim"
MM_COL_AXIS = "mu_mm_col"
MM_ACCUM = "mu_mm_acc"


def _positive(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


def _non_negative(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")


def _dtype(obj: object, name: str = "dtype") -> None:
    if not (hasattr(obj, "kind") and hasattr(obj, "bits")):
        raise TypeError(f"{name} must be a DType-like object, got {obj!r}")


def _name(obj: object, what: str) -> None:
    if not isinstance(obj, str) or not obj:
        raise ValueError(f"{what} needs a non-empty string name, got {obj!r}")


@dataclass(frozen=True)
class Axis:
    """A loop axis: extent, execution kind, optional tile factor."""

    name: str
    extent: int
    kind: str = "serial"
    tile: int | None = None

    def __post_init__(self) -> None:
        _name(self.name, "axis")
        _positive("axis extent", self.extent)
        if self.kind not in AXIS_KINDS:
            raise ValueError(
                f"axis kind must be one of {AXIS_KINDS}, got {self.kind!r}"
            )
        if self.tile is not None:
            _positive("axis tile", self.tile)


@dataclass(frozen=True)
class Buffer:
    """A region-visible buffer: dtype plus layout, and global or scratchpad."""

    name: str
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: Any
    space: str = "global"
    offset: int = 0

    def __post_init__(self) -> None:
        _name(self.name, "buffer")
        if len(self.shape) != len(self.strides):
            raise ValueError("buffer shape and strides ranks differ")
        for dim in self.shape:
            _non_negative("buffer dim", dim)
        for stride in self.strides:
            if isinstance(stride, bool) or not isinstance(stride, int):
                raise ValueError(f"buffer stride must be an int, got {stride!r}")
        _dtype(self.dtype)
        if self.space not in BUFFER_SPACES:
            raise ValueError(
                f"buffer space must be one of {BUFFER_SPACES}, got {self.space!r}"
            )
        _non_negative("buffer offset", self.offset)

    @property
    def numel(self) -> int:
        out = 1
        for dim in self.shape:
            out *= dim
        return out


@dataclass(frozen=True)
class Index:
    """Affine address: `offset + sum(axis * stride)` over loop axes."""

    terms: tuple[tuple[str, int], ...] = ()
    offset: int = 0

    def __post_init__(self) -> None:
        for axis, stride in self.terms:
            _name(axis, "index axis")
            if isinstance(stride, bool) or not isinstance(stride, int):
                raise ValueError(f"index stride must be an int, got {stride!r}")
        if isinstance(self.offset, bool) or not isinstance(self.offset, int):
            raise ValueError(f"index offset must be an int, got {self.offset!r}")


@dataclass(frozen=True)
class Const:
    value: float | int
    dtype: Any

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise TypeError(f"Const value must be int or float, got {self.value!r}")
        _dtype(self.dtype)


@dataclass(frozen=True)
class Load:
    buffer: Buffer
    index: Index


@dataclass(frozen=True)
class Ref:
    """Reference to a `Let` or `Reduce` result in scope."""

    name: str

    def __post_init__(self) -> None:
        _name(self.name, "ref")


@dataclass(frozen=True)
class Elem:
    op: Op
    args: tuple[Const | Load | Ref | Elem, ...]
    dtype: Any

    def __post_init__(self) -> None:
        if self.op not in ELEM_OPS:
            raise ValueError(f"unsupported elementwise op {self.op!r}")
        arity = 1 if self.op in UNARY_ELEM_OPS else 2
        if len(self.args) != arity:
            raise ValueError(f"{self.op.name} needs {arity} args, got {len(self.args)}")
        _dtype(self.dtype)


@dataclass(frozen=True)
class Let:
    name: str
    value: Const | Load | Ref | Elem

    def __post_init__(self) -> None:
        _name(self.name, "let")


@dataclass(frozen=True)
class For:
    axis: Axis
    body: tuple[Stmt, ...] = ()

    def __post_init__(self) -> None:
        if self.axis.kind == "reduction":
            raise ValueError("reduction axes belong to Reduce, not For")


@dataclass(frozen=True)
class Reduce:
    """A reduction over `axis` (one axis or ordered axes) folding `of`.

    Multiple axes are folded as a nested loop nest in the given order, with
    one scalar accumulator, preserving per-output fold order.
    """

    name: str
    kind: Op
    axis: Any
    of: Const | Load | Ref | Elem
    dtype: Any
    acc_dtype: Any

    def __post_init__(self) -> None:
        _name(self.name, "reduce result")
        if self.kind not in REDUCE_KINDS:
            raise ValueError(
                f"reduce kind must be one of {REDUCE_KINDS}, got {self.kind!r}"
            )
        axes = self.axis if isinstance(self.axis, tuple) else (self.axis,)
        if not axes:
            raise ValueError("reduce needs at least one reduction axis")
        for ax in axes:
            if not isinstance(ax, Axis):
                raise TypeError(f"reduce axis must be an Axis, got {type(ax).__name__}")
            if ax.kind != "reduction":
                raise ValueError(
                    f"reduce axis must have kind 'reduction', got {ax.kind!r}"
                )
        _dtype(self.dtype)
        _dtype(self.acc_dtype, "acc_dtype")


@dataclass(frozen=True)
class Store:
    buffer: Buffer
    index: Index
    value: Const | Load | Ref | Elem


@dataclass(frozen=True)
class Matmul:
    """Composite tile matmul: `c[...] += a[...] @ b[...]` over m x n x k.

    Base indices place the tile origin in each buffer (affine over loop axes);
    the three stride pairs map the matmul's (i, k), (k, j), and (i, j) axes
    onto buffer offsets. Strides are explicit so a transposed operand (K^T)
    needs no materialization. Optional `a_expr`/`b_expr` are elementwise
    expression trees over `MM_ROW_AXIS`/`MM_K_AXIS`/`MM_COL_AXIS` (plus outer
    loop axes) that compute an operand element in place of a direct buffer
    load; `epilogue` is an expression tree over `MM_ROW_AXIS`/`MM_COL_AXIS`
    plus `Ref(MM_ACCUM)` applied to each accumulator before the store.
    `accumulate` chooses `c +=` (default) or a single overwrite store.
    """

    a: Buffer
    b: Buffer
    c: Buffer
    m: int
    n: int
    k: int
    a_index: Index
    b_index: Index
    c_index: Index
    a_strides: tuple[int, int]
    b_strides: tuple[int, int]
    c_strides: tuple[int, int]
    acc_dtype: Any
    a_expr: Any = None
    b_expr: Any = None
    epilogue: Any = None
    accumulate: bool = True

    def __post_init__(self) -> None:
        for name, value in (("m", self.m), ("n", self.n), ("k", self.k)):
            _positive(name, value)
        for name, strides in (
            ("a_strides", self.a_strides),
            ("b_strides", self.b_strides),
            ("c_strides", self.c_strides),
        ):
            if len(strides) != 2:
                raise ValueError(f"{name} needs two ints, got {strides!r}")
            for stride in strides:
                if isinstance(stride, bool) or not isinstance(stride, int):
                    raise ValueError(f"{name} entries must be ints, got {stride!r}")
        _dtype(self.acc_dtype, "acc_dtype")
        for name, expr in (
            ("a_expr", self.a_expr),
            ("b_expr", self.b_expr),
            ("epilogue", self.epilogue),
        ):
            if expr is not None and not isinstance(expr, (Const, Load, Ref, Elem)):
                raise TypeError(
                    f"{name} must be a region value expression, got {type(expr).__name__}"
                )
        if not isinstance(self.accumulate, bool):
            raise TypeError("accumulate must be a bool")


Stmt = Let | For | Reduce | Store | Matmul


@dataclass(frozen=True)
class Region:
    """One fused-region kernel: global buffers, scratchpads, and a body.

    For `compile_region`, `buffers[:n_outputs]` are the outputs and
    `buffers[n_outputs:]` are the inputs in bind order; the C emitter emits
    parameters in that same order.
    """

    name: str
    buffers: tuple[Buffer, ...] = ()
    scratch: tuple[Buffer, ...] = ()
    body: tuple[Stmt, ...] = ()
    n_outputs: int = 1

    def __post_init__(self) -> None:
        _name(self.name, "region")
        if (
            isinstance(self.n_outputs, bool)
            or not isinstance(self.n_outputs, int)
            or self.n_outputs <= 0
        ):
            raise ValueError(
                f"n_outputs must be a positive int, got {self.n_outputs!r}"
            )
        if self.buffers and self.n_outputs > len(self.buffers):
            raise ValueError(
                f"n_outputs {self.n_outputs} exceeds {len(self.buffers)} buffers"
            )
        seen: set[str] = set()
        for buf in self.buffers:
            if buf.space != "global":
                raise ValueError(f"region buffer {buf.name!r} must be global")
            if buf.name in seen:
                raise ValueError(f"duplicate buffer name {buf.name!r}")
            seen.add(buf.name)
        for buf in self.scratch:
            if buf.space != "scratchpad":
                raise ValueError(f"region scratch {buf.name!r} must be scratchpad")
            if buf.name in seen:
                raise ValueError(f"duplicate buffer name {buf.name!r}")
            seen.add(buf.name)
