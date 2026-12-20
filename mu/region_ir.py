"""Region IR: a tile-first fused-region program (Stage 3A, slice 1).

A `Region` is one kernel described as an ordered loop nest over target-neutral
buffers, loads/stores, elementwise ops, and reductions. Loop axes carry a kind
(`serial`, `parallel`, `reduction`) and an optional tile factor; buffers carry
an address space (`global`, `scratchpad`). No thread, pointer, or hardware
intrinsic types appear here.

The CPU lowering maps global buffers to pointers, scratchpad buffers to local
arrays, and parallel axes to GCD threads on macOS (serial elsewhere); tile
factors remain declarative. A GPU lowering maps the same annotations to
threadgroups, shared memory, and matrix units. `Matmul` is a composite tile
stage with explicit operand strides, so a transposed operand needs no
materialization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mu.stitch import Op

__all__ = [
    "UnsupportedKernel",
    "bound_input_nodes",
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


class UnsupportedKernel(Exception):
    """A region/group cannot be compiled to a kernel (yet)."""


def bound_input_nodes(nodes):
    """External inputs in bind order for a scheduled group or Region build.

    One helper owns this order for the executor, planner, and runtime: a
    Region's buffers are `outputs first, then inputs in this order`.
    """
    in_group = set(nodes)
    seen = set()
    ordered = []
    for n in nodes:
        for inp in n.inputs:
            if inp in in_group or inp in seen:
                continue
            seen.add(inp)
            if inp.op is Op.CONST:
                continue
            ordered.append(inp)
    return ordered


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
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"axis needs a non-empty string name, got {self.name!r}")
        extent = self.extent
        if type(extent) is not int or extent <= 0:
            if isinstance(extent, bool) or not isinstance(extent, int) or extent <= 0:
                raise ValueError(f"axis extent must be a positive int, got {extent!r}")
        if self.kind not in AXIS_KINDS:
            raise ValueError(
                f"axis kind must be one of {AXIS_KINDS}, got {self.kind!r}"
            )
        tile = self.tile
        if tile is not None and (
            isinstance(tile, bool) or not isinstance(tile, int) or tile <= 0
        ):
            raise ValueError(f"axis tile must be a positive int, got {tile!r}")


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
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"buffer needs a non-empty string name, got {self.name!r}")
        if len(self.shape) != len(self.strides):
            raise ValueError("buffer shape and strides ranks differ")
        for dim in self.shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
                raise ValueError(f"buffer dim must be a non-negative int, got {dim!r}")
        for stride in self.strides:
            if isinstance(stride, bool) or not isinstance(stride, int):
                raise ValueError(f"buffer stride must be an int, got {stride!r}")
        dtype = self.dtype
        if not (hasattr(dtype, "kind") and hasattr(dtype, "bits")):
            raise TypeError(f"dtype must be a DType-like object, got {dtype!r}")
        if self.space not in BUFFER_SPACES:
            raise ValueError(
                f"buffer space must be one of {BUFFER_SPACES}, got {self.space!r}"
            )
        offset = self.offset
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError(
                f"buffer offset must be a non-negative int, got {offset!r}"
            )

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
            if not isinstance(axis, str) or not axis:
                raise ValueError(
                    f"index axis needs a non-empty string name, got {axis!r}"
                )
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
        dtype = self.dtype
        if not (hasattr(dtype, "kind") and hasattr(dtype, "bits")):
            raise TypeError(f"dtype must be a DType-like object, got {dtype!r}")


@dataclass(frozen=True)
class Load:
    buffer: Buffer
    index: Index


@dataclass(frozen=True)
class Ref:
    """Reference to a `Let` or `Reduce` result in scope."""

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"ref needs a non-empty string name, got {self.name!r}")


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
        dtype = self.dtype
        if not (hasattr(dtype, "kind") and hasattr(dtype, "bits")):
            raise TypeError(f"dtype must be a DType-like object, got {dtype!r}")


@dataclass(frozen=True)
class Let:
    name: str
    value: Const | Load | Ref | Elem

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"let needs a non-empty string name, got {self.name!r}")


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
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(
                f"reduce result needs a non-empty string name, got {self.name!r}"
            )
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
        dtype = self.dtype
        if not (hasattr(dtype, "kind") and hasattr(dtype, "bits")):
            raise TypeError(f"dtype must be a DType-like object, got {dtype!r}")
        acc_dtype = self.acc_dtype
        if not (hasattr(acc_dtype, "kind") and hasattr(acc_dtype, "bits")):
            raise TypeError(f"acc_dtype must be a DType-like object, got {acc_dtype!r}")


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
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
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
        acc_dtype = self.acc_dtype
        if not (hasattr(acc_dtype, "kind") and hasattr(acc_dtype, "bits")):
            raise TypeError(f"acc_dtype must be a DType-like object, got {acc_dtype!r}")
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
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"region needs a non-empty string name, got {self.name!r}")
        n_outputs = self.n_outputs
        if (
            isinstance(n_outputs, bool)
            or not isinstance(n_outputs, int)
            or n_outputs <= 0
        ):
            raise ValueError(f"n_outputs must be a positive int, got {n_outputs!r}")
        if n_outputs > len(self.buffers):
            raise ValueError(
                f"n_outputs {n_outputs} exceeds {len(self.buffers)} buffers"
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
