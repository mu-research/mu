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

from dataclasses import dataclass, field
from typing import Any

from mu.dim import Dim, Expr, Var, free_vars, min_value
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
    "Gather",
    "QMatmul",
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
        Op.CAST,
    }
)
UNARY_ELEM_OPS = frozenset({Op.EXP, Op.LOG, Op.SQRT, Op.TANH, Op.CAST})
REDUCE_KINDS = (Op.SUM, Op.MAX)

# Implicit coordinate axes for Matmul operand/epilogue expressions. Builders
# index loads in those expressions with these names; a backend binds them to
# its own row/k/column loop coordinates and the accumulator value.
MM_ROW_AXIS = "mu_mm_row"
MM_K_AXIS = "mu_mm_kdim"
MM_COL_AXIS = "mu_mm_col"
MM_ACCUM = "mu_mm_acc"


def _dim(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, Var, Expr)):
        raise ValueError(f"{name} must be int or symbolic Dim, got {value!r}")


def _positive(name: str, value: Any) -> None:
    _dim(value, name)
    if min_value(value) < 1:
        raise ValueError(f"{name} must be a positive Dim, got {value!r}")


def _non_negative(name: str, value: Any) -> None:
    _dim(value, name)
    if min_value(value) < 0:
        raise ValueError(f"{name} must be a non-negative Dim, got {value!r}")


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
    extent: Dim
    kind: str = "serial"
    tile: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"axis needs a non-empty string name, got {self.name!r}")
        _positive("axis extent", self.extent)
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
    shape: tuple[Dim, ...]
    strides: tuple[Dim, ...]
    dtype: Any
    space: str = "global"
    offset: Dim = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"buffer needs a non-empty string name, got {self.name!r}")
        if len(self.shape) != len(self.strides):
            raise ValueError("buffer shape and strides ranks differ")
        for dim in self.shape:
            _non_negative("buffer dim", dim)
        for stride in self.strides:
            _dim(stride, "buffer stride")
        dtype = self.dtype
        if not (hasattr(dtype, "kind") and hasattr(dtype, "bits")):
            raise TypeError(f"dtype must be a DType-like object, got {dtype!r}")
        if self.space not in BUFFER_SPACES:
            raise ValueError(
                f"buffer space must be one of {BUFFER_SPACES}, got {self.space!r}"
            )
        _non_negative("buffer offset", self.offset)

    @property
    def numel(self) -> Dim:
        out: Dim = 1
        for dim in self.shape:
            out = out * dim
        return out


def _collect_dims(value: Any, out: list[Any]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        return
    if isinstance(value, (Var, Expr)):
        out.append(value)
        return
    if isinstance(value, Axis):
        out.append(value.extent)
        return
    if isinstance(value, Buffer):
        out.extend(value.shape)
        out.extend(value.strides)
        out.append(value.offset)
        return
    if isinstance(value, Index):
        for _axis, stride in value.terms:
            out.append(stride)
        out.append(value.offset)
        return
    if isinstance(value, Const):
        return
    if isinstance(value, Load):
        _collect_dims(value.buffer, out)
        _collect_dims(value.index, out)
        return
    if isinstance(value, Ref):
        return
    if isinstance(value, Elem):
        for arg in value.args:
            _collect_dims(arg, out)
        return
    if isinstance(value, Let):
        _collect_dims(value.value, out)
        return
    if isinstance(value, For):
        _collect_dims(value.axis, out)
        for stmt in value.body:
            _collect_dims(stmt, out)
        return
    if isinstance(value, Reduce):
        axes = value.axis if isinstance(value.axis, tuple) else (value.axis,)
        for axis in axes:
            _collect_dims(axis, out)
        _collect_dims(value.of, out)
        return
    if isinstance(value, Store):
        _collect_dims(value.buffer, out)
        _collect_dims(value.index, out)
        _collect_dims(value.value, out)
        return
    if isinstance(value, Matmul):
        _collect_dims(value.a, out)
        _collect_dims(value.b, out)
        _collect_dims(value.c, out)
        out.extend((value.m, value.n, value.k))
        _collect_dims(value.a_index, out)
        _collect_dims(value.b_index, out)
        _collect_dims(value.c_index, out)
        out.extend(value.a_strides)
        out.extend(value.b_strides)
        out.extend(value.c_strides)
        for expr in (value.a_expr, value.b_expr, value.epilogue):
            if expr is not None:
                _collect_dims(expr, out)
        return
    if isinstance(value, Gather):
        _collect_dims(value.out, out)
        _collect_dims(value.table, out)
        _collect_dims(value.indices, out)
        _collect_dims(value.out_index, out)
        _collect_dims(value.table_index, out)
        _collect_dims(value.indices_index, out)
        return
    if isinstance(value, QMatmul):
        for buf in (
            value.out,
            value.x,
            value.weight_q,
            value.scales,
            value.biases,
        ):
            _collect_dims(buf, out)
        for field in (
            value.out_index,
            value.x_index,
            value.m,
            value.n,
            value.k,
            value.x_offset,
            value.x_stride_m,
            value.x_stride_k,
            value.out_stride_m,
            value.out_stride_n,
        ):
            _collect_dims(field, out)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _collect_dims(item, out)
        return
    raise TypeError(f"unexpected value in region: {type(value).__name__}")


@dataclass(frozen=True)
class Index:
    """Affine address: `offset + sum(axis * stride)` over loop axes."""

    terms: tuple[tuple[str, Dim], ...] = ()
    offset: Dim = 0

    def __post_init__(self) -> None:
        for axis, stride in self.terms:
            if not isinstance(axis, str) or not axis:
                raise ValueError(
                    f"index axis needs a non-empty string name, got {axis!r}"
                )
            _dim(stride, "index stride")
        _dim(self.offset, "index offset")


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
    m: Dim
    n: Dim
    k: Dim
    a_index: Index
    b_index: Index
    c_index: Index
    a_strides: tuple[Dim, Dim]
    b_strides: tuple[Dim, Dim]
    c_strides: tuple[Dim, Dim]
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
                raise ValueError(f"{name} needs two strides, got {strides!r}")
            for stride in strides:
                _dim(stride, f"{name} entry")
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


@dataclass(frozen=True)
class Gather:
    """Indirect axis-0 table lookup: `out[...] = table[idx, tail...]`."""

    out: Buffer
    table: Buffer
    indices: Buffer
    out_index: Index
    table_index: Index
    indices_index: Index
    axis: int = 0

    def __post_init__(self) -> None:
        if (
            isinstance(self.axis, bool)
            or not isinstance(self.axis, int)
            or self.axis != 0
        ):
            raise ValueError(f"gather axis must be 0 in 4b-1, got {self.axis!r}")
        for name, buf in (
            ("out", self.out),
            ("table", self.table),
            ("indices", self.indices),
        ):
            if not isinstance(buf, Buffer):
                raise TypeError(
                    f"gather {name} must be a Buffer, got {type(buf).__name__}"
                )
        for name, value in (
            ("out_index", self.out_index),
            ("table_index", self.table_index),
            ("indices_index", self.indices_index),
        ):
            if not isinstance(value, Index):
                raise TypeError(
                    f"gather {name} must be an Index, got {type(value).__name__}"
                )
        if len({self.out.name, self.table.name, self.indices.name}) != 3:
            raise ValueError("gather out/table/indices buffers need distinct names")
        _dtype(self.out.dtype, "gather out dtype")
        _dtype(self.table.dtype, "gather table dtype")
        _dtype(self.indices.dtype, "gather indices dtype")

        def _gather_float(dtype) -> bool:
            return dtype.kind == "float" and dtype.bits in (16, 32)

        if not _gather_float(self.out.dtype) or not _gather_float(self.table.dtype):
            raise ValueError("gather supports float16/bfloat16/float32 out/table only")
        if (
            self.out.dtype.kind,
            self.out.dtype.bits,
            getattr(self.out.dtype, "name", None),
        ) != (
            self.table.dtype.kind,
            self.table.dtype.bits,
            getattr(self.table.dtype, "name", None),
        ):
            raise ValueError("gather out and table dtypes must match")
        if (self.indices.dtype.kind, self.indices.dtype.bits) != ("int", 32):
            raise ValueError("gather supports int32 indices only")
        if len(self.table.shape) < 1:
            raise ValueError("gather table must have rank >= 1")
        expected = tuple(self.indices.shape) + tuple(self.table.shape[1:])
        if tuple(self.out.shape) != expected:
            raise ValueError(
                f"gather out shape {self.out.shape} != indices+tail {expected}"
            )


@dataclass(frozen=True)
class QMatmul:
    """Fused 4-bit affine quantized matmul over flattened rows.

    `out[i, j] = sum_k x[x_offset + i*x_stride_m + k*x_stride_k] * `
    `(nibble(weight_q[j, k // 8], k % 8) * scales[j, k // G] + biases[j, k // G])`
    with `float32` accumulation; `m` is the total flattened row count across
    leading batch dims and `M`.
    """

    out: Buffer
    x: Buffer
    weight_q: Buffer
    scales: Buffer
    biases: Buffer
    out_index: Index
    x_index: Index
    m: Dim
    n: int
    k: int
    bits: int
    group_size: int
    acc_dtype: Any
    x_offset: Dim
    x_stride_m: Dim
    x_stride_k: int
    out_stride_m: Dim
    out_stride_n: int

    def __post_init__(self) -> None:
        for name, buf in (
            ("out", self.out),
            ("x", self.x),
            ("weight_q", self.weight_q),
            ("scales", self.scales),
            ("biases", self.biases),
        ):
            if not isinstance(buf, Buffer):
                raise TypeError(
                    f"qmatmul {name} must be a Buffer, got {type(buf).__name__}"
                )
            _dtype(buf.dtype, f"qmatmul {name} dtype")
        for name, idx in (("out_index", self.out_index), ("x_index", self.x_index)):
            if not isinstance(idx, Index):
                raise TypeError(
                    f"qmatmul {name} must be an Index, got {type(idx).__name__}"
                )
        _positive("qmatmul m", self.m)
        if isinstance(self.n, bool) or not isinstance(self.n, int) or self.n <= 0:
            raise ValueError(f"qmatmul n must be a positive int, got {self.n!r}")
        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k <= 0:
            raise ValueError(f"qmatmul k must be a positive int, got {self.k!r}")
        if isinstance(self.bits, bool) or self.bits != 4:
            raise ValueError(f"qmatmul bits must be 4, got {self.bits!r}")
        if isinstance(self.group_size, bool) or self.group_size not in (32, 64, 128):
            raise ValueError(
                f"qmatmul group_size must be 32, 64, or 128, got {self.group_size!r}"
            )
        if self.k % self.group_size or self.k % 8:
            raise ValueError(
                f"qmatmul k {self.k} must be divisible by group_size "
                f"{self.group_size} and 8"
            )
        _dtype(self.acc_dtype, "qmatmul acc_dtype")
        for name in ("x_offset", "x_stride_m", "out_stride_m"):
            dim = getattr(self, name)
            if isinstance(dim, bool) or not isinstance(dim, (int, Var, Expr)):
                raise ValueError(f"qmatmul {name} must be a Dim, got {dim!r}")
        for name in ("x_stride_k", "out_stride_n"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"qmatmul {name} must be an int, got {value!r}")
        if self.weight_q.dtype.kind != "uint" or self.weight_q.dtype.bits != 32:
            raise ValueError(
                f"qmatmul weight_q must be uint32, got {self.weight_q.dtype}"
            )


Stmt = Let | For | Reduce | Store | Matmul | Gather | QMatmul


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
    sym_params: tuple[Var, ...] = field(default=(), init=False, compare=True)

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
            for value in (*buf.shape, *buf.strides, buf.offset):
                if isinstance(value, (Var, Expr)):
                    raise ValueError(
                        f"scratch buffer {buf.name!r} layout must be concrete ints"
                    )
        dims: list[Any] = []

        def walk(value: Any) -> None:
            _collect_dims(value, dims)

        walk(self.buffers)
        walk(self.scratch)
        for stmt in self.body:
            walk(stmt)
        object.__setattr__(self, "sym_params", free_vars(*dims))
