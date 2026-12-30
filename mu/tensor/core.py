from mu.dim import (
    Expr,
    Var,
    is_contiguous,
    is_one,
    max_value,
    min_value,
    prod,
    strides_for_shape,
)
from mu.dtype import DType, dtypes, infer_dtype, least_upper_dtype
from mu.executor.alloc import alloc_zeros
from mu.executor.interpreter import CompileSession, Executor, materialize_view
from mu.scheduler import Scheduler
from mu.stitch import Node, Op, ShapeInference, Stitch
from mu.trace import active_trace
from mu.storage import Buffer, Handle, View, check_narrow_bounds, concrete

import random as _random
from contextvars import ContextVar

_GRAD_ENABLED: ContextVar[bool] = ContextVar("mu_grad_enabled", default=True)


class no_grad:
    """Disable gradient tracking for nodes created inside this context."""

    def __enter__(self):
        self._token = _GRAD_ENABLED.set(False)
        return self

    def __exit__(self, exc_type, exc, tb):
        _GRAD_ENABLED.reset(self._token)


class enable_grad:
    """Re-enable gradient tracking (default state) inside this context."""

    def __enter__(self):
        self._token = _GRAD_ENABLED.set(True)
        return self

    def __exit__(self, exc_type, exc, tb):
        _GRAD_ENABLED.reset(self._token)


# Inference is just "do not track gradients"; alias for readability.
inference_mode = no_grad


def is_grad_enabled() -> bool:
    """Whether new tensor operations track gradients in this context."""
    return bool(_GRAD_ENABLED.get())


_UNSIGNED_DTYPES = (dtypes.uint8, dtypes.uint32)


def _check_unsigned(dtype, op_name):
    if dtype in _UNSIGNED_DTYPES:
        raise TypeError(f"{op_name} does not support unsigned dtype {dtype}")


def _tensor_backend_tag(tensor):
    buf = tensor.buffer
    if buf is None:
        return None
    if isinstance(buf, View):
        buf = buf.base
    return getattr(buf, "backend", None)


def _make_node(op, inputs, shape, dtype, arg=None):
    """Create a computed node, honouring `no_grad` as well as propagation."""
    node = Node(op=op, inputs=inputs, shape=shape, dtype=dtype, arg=arg)
    if not _GRAD_ENABLED.get():
        node.requires_grad = False
    return node


def _rewrap_input(tensor, realized):
    """Fresh INPUT tensor over a realized buffer (never a view recipe)."""
    buf = realized.buffer
    if isinstance(buf, View):
        buf = materialize_view(buf)
    node = Node(
        op=Op.INPUT, inputs=[], shape=tensor.shape, dtype=tensor.dtype, value=buf
    )
    return Tensor(node=node, shape=tensor.shape, dtype=tensor.dtype, buffer=buf)


def _wrap_trace_handle(handle):
    """Wrap a realized handle as a standalone INPUT Tensor for trace capture.

    A View is reused without copying only when it is contiguous, offset zero,
    and covers the full backing buffer; otherwise it is materialized.
    """
    buf = handle.buffer
    if buf is None:
        raise RuntimeError("cannot wrap an unrealized trace handle")
    if isinstance(buf, View):
        shape = concrete(buf.shape)
        strides = concrete(buf.strides)
        offset = concrete(buf.offset)
        if (
            is_contiguous(shape, strides)
            and offset == 0
            and prod(shape) == buf.base.numel
        ):
            buf = buf.base
        else:
            buf = materialize_view(buf)
    node = Node(
        op=Op.INPUT, inputs=[], shape=handle.shape, dtype=handle.dtype, value=buf
    )
    return Tensor(
        node=node,
        shape=handle.shape,
        dtype=handle.dtype,
        buffer=buf,
        strides=strides_for_shape(handle.shape),
    )


def _nest(flat, shape):
    """Fold a flat value list into nested lists matching `shape`."""
    if not shape:
        (value,) = flat
        return value
    size = 1
    for d in shape[1:]:
        size *= d
    return [_nest(flat[i * size : (i + 1) * size], shape[1:]) for i in range(shape[0])]


class Tensor(Handle):
    """Lazy tensor handle: a semantic graph node plus its realized buffer."""

    def __init__(
        self,
        data=None,
        dtype=None,
        shape=None,
        strides=None,
        node=None,
        buffer=None,
        requires_grad: bool = False,
    ):
        if node is None:
            flat = self._flatten(data)
            shape = self._calculate_shape(data) if shape is None else shape
            if len(flat) != prod(shape):
                raise ValueError(
                    f"ragged or inconsistent data: {len(flat)} elements "
                    f"do not fill shape {shape}"
                )
            dtype = infer_dtype(data) if dtype is None else dtype
            strides = strides_for_shape(shape) if strides is None else strides
            buffer = Buffer(flat, dtype) if buffer is None else buffer
            node = Node(
                op=Op.INPUT,
                inputs=[],
                shape=shape,
                dtype=dtype,
                value=buffer,
                requires_grad=requires_grad,
            )
            super().__init__(node, shape, dtype, buffer, strides)
        else:
            super().__init__(
                node,
                shape if shape is not None else node.shape,
                dtype if dtype is not None else node.dtype,
                buffer,
                strides,
            )

    @classmethod
    def from_bytes(cls, data, shape, dtype, requires_grad: bool = False):
        """Dense construction from flat little-endian bytes.

        Bypasses nested Python lists: no per-element objects and no
        intermediate flat list. `shape` must be concrete ints and `dtype`
        is required, since bytes carry neither rank nor type.
        """
        if dtype is None:
            raise TypeError(
                "from_bytes requires an explicit dtype (bytes carry no type info)"
            )
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(
                f"from_bytes needs a bytes-like object, got {type(data).__name__}; "
                "use Tensor(...) for nested Python lists"
            )
        shape = tuple(shape)
        for d in shape:
            if isinstance(d, bool) or not isinstance(d, int):
                raise TypeError(f"from_bytes needs concrete int dims, got {d!r}")
        raw = bytearray(data)
        if len(raw) != prod(shape) * dtype.itemsize:
            raise ValueError(
                f"{len(raw)} bytes do not fill shape {shape} of {dtype} "
                f"({prod(shape) * dtype.itemsize} bytes expected)"
            )
        buf = Buffer(raw, dtype)
        node = Node(
            op=Op.INPUT,
            inputs=[],
            shape=shape,
            dtype=dtype,
            value=buf,
            requires_grad=requires_grad,
        )
        return cls(node=node, shape=shape, dtype=dtype, buffer=buf)

    @classmethod
    def zeros(
        cls, *shape, dtype=None, requires_grad: bool = False, backend: str = "c"
    ) -> "Tensor":
        """All-zero Tensor. Defaults to float32 like the standard frameworks."""
        shape = Tensor._shape_arg(shape, "zeros")
        for d in shape:
            if isinstance(d, bool) or not isinstance(d, int):
                raise TypeError(f"zeros/ones needs concrete int dims, got {d!r}")
            if d < 0:
                raise ValueError(f"zeros needs non-negative dims, got {d!r}")
        dtype = dtype or dtypes.float32
        buf = alloc_zeros(shape, dtype=dtype, backend=backend)
        node = Node(
            op=Op.INPUT,
            inputs=[],
            shape=shape,
            dtype=dtype,
            value=buf,
            requires_grad=requires_grad,
        )
        return cls(node=node, shape=shape, dtype=dtype, buffer=buf)

    @classmethod
    def ones(cls, *shape, dtype=None, requires_grad: bool = False) -> "Tensor":
        """All-one Tensor. Defaults to float32 like the standard frameworks."""
        shape = Tensor._shape_arg(shape, "ones")
        return cls._full(shape, 1, dtype, requires_grad)

    @classmethod
    def randn(cls, *shape, requires_grad: bool = False) -> "Tensor":
        """Standard-normal Tensor (stdlib `random.gauss`), float32."""
        shape = Tensor._shape_arg(shape, "randn")
        n = 1
        for d in shape:
            if isinstance(d, bool) or not isinstance(d, int):
                raise TypeError(f"randn needs concrete int dims, got {d!r}")
            n *= d
        return cls._from_flat(
            [_random.gauss(0.0, 1.0) for _ in range(n)],
            shape,
            dtypes.float32,
            requires_grad,
        )

    @staticmethod
    def _full(shape, value, dtype, requires_grad=False) -> "Tensor":
        n = 1
        for d in shape:
            if isinstance(d, bool) or not isinstance(d, int):
                raise TypeError(f"zeros/ones needs concrete int dims, got {d!r}")
            n *= d
        return Tensor._from_flat(
            [value] * n, shape, dtype or dtypes.float32, requires_grad
        )

    @staticmethod
    def _from_flat(flat, shape, dtype, requires_grad=False) -> "Tensor":
        buf = Buffer(list(flat), dtype)
        node = Node(
            op=Op.INPUT,
            inputs=[],
            shape=tuple(shape),
            dtype=dtype,
            value=buf,
            requires_grad=requires_grad,
        )
        return Tensor(node=node, shape=tuple(shape), dtype=dtype, buffer=buf)

    def __add__(self, other):
        other = self._normalize_operand(other)
        _check_unsigned(self.dtype, "add")
        _check_unsigned(other.dtype, "add")

        out_shape = ShapeInference([self.shape, other.shape], Op.ADD).infer_out_shape()

        out_dtype = least_upper_dtype(self.dtype, other.dtype)

        node = _make_node(
            op=Op.ADD, inputs=[self.node, other], shape=out_shape, dtype=out_dtype
        )

        return Tensor(shape=out_shape, dtype=out_dtype, node=node)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        other = self._normalize_operand(other)
        _check_unsigned(self.dtype, "sub")
        _check_unsigned(other.dtype, "sub")

        out_shape = ShapeInference([self.shape, other.shape], Op.SUB).infer_out_shape()

        out_dtype = least_upper_dtype(self.dtype, other.dtype)
        node = _make_node(
            op=Op.SUB, inputs=[self.node, other], shape=out_shape, dtype=out_dtype
        )

        return Tensor(shape=out_shape, dtype=out_dtype, node=node)

    def __rsub__(self, other):
        other = self._normalize_operand(other)
        _check_unsigned(self.dtype, "sub")
        _check_unsigned(other.dtype, "sub")

        out_shape = ShapeInference([other.shape, self.shape], Op.SUB).infer_out_shape()

        out_dtype = least_upper_dtype(other.dtype, self.dtype)
        node = _make_node(
            op=Op.SUB, inputs=[other, self.node], shape=out_shape, dtype=out_dtype
        )

        return Tensor(shape=out_shape, dtype=out_dtype, node=node)

    def __mul__(self, other):
        other = self._normalize_operand(other)
        _check_unsigned(self.dtype, "mul")
        _check_unsigned(other.dtype, "mul")

        out_shape = ShapeInference([self.shape, other.shape], Op.MUL).infer_out_shape()

        out_dtype = least_upper_dtype(self.dtype, other.dtype)
        node = _make_node(
            op=Op.MUL, inputs=[self.node, other], shape=out_shape, dtype=out_dtype
        )

        return Tensor(shape=out_shape, dtype=out_dtype, node=node)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        other = self._normalize_operand(other)
        _check_unsigned(self.dtype, "div")
        _check_unsigned(other.dtype, "div")

        out_shape = ShapeInference([self.shape, other.shape], Op.DIV).infer_out_shape()

        out_dtype = least_upper_dtype(self.dtype, other.dtype)
        node = _make_node(
            op=Op.DIV, inputs=[self.node, other], shape=out_shape, dtype=out_dtype
        )

        return Tensor(shape=out_shape, dtype=out_dtype, node=node)

    def __rtruediv__(self, other):
        other = self._normalize_operand(other)
        _check_unsigned(self.dtype, "div")
        _check_unsigned(other.dtype, "div")

        out_shape = ShapeInference([other.shape, self.shape], Op.DIV).infer_out_shape()

        out_dtype = least_upper_dtype(other.dtype, self.dtype)
        node = _make_node(
            op=Op.DIV, inputs=[other, self.node], shape=out_shape, dtype=out_dtype
        )

        return Tensor(shape=out_shape, dtype=out_dtype, node=node)

    def __neg__(self):
        return self * -1

    _FLOAT_DTYPES = (dtypes.float16, dtypes.bfloat16, dtypes.float32, dtypes.float64)
    _INT32_CAST_TARGETS = (dtypes.float16, dtypes.bfloat16, dtypes.float32)

    def cast(self, dtype: DType) -> "Tensor":
        """Explicit dtype cast (inference-first; float-to-float VJP allowed)."""
        if not isinstance(dtype, DType):
            raise TypeError(f"cast dtype must be a DType, got {dtype!r}")
        if self.dtype is dtype:
            return self
        if self.dtype is dtypes.uint32 or dtype is dtypes.uint32:
            raise NotImplementedError(
                f"uint32 cast is not supported: {self.dtype} -> {dtype}"
            )
        if self.dtype is dtypes.uint8 or dtype is dtypes.uint8:
            allowed = (self.dtype is dtypes.float32 and dtype is dtypes.uint8) or (
                self.dtype is dtypes.uint8 and dtype is dtypes.float32
            )
            if not allowed:
                raise NotImplementedError(
                    f"unsupported uint8 cast: {self.dtype} -> {dtype}"
                )
            if self.requires_grad and is_grad_enabled():
                raise RuntimeError("uint8 cast does not support gradients")
        else:
            src_is_float = self.dtype in self._FLOAT_DTYPES
            dst_is_float = dtype in self._FLOAT_DTYPES
            if src_is_float and dst_is_float:
                pass
            elif self.dtype is dtypes.int32 and dtype in self._INT32_CAST_TARGETS:
                if self.requires_grad and is_grad_enabled():
                    raise RuntimeError("int32 -> float cast does not support gradients")
            else:
                raise TypeError(
                    f"unsupported cast from {self.dtype} to {dtype} in Stage 4b-2"
                )
        node = _make_node(
            op=Op.CAST,
            inputs=[self.node],
            shape=self.shape,
            dtype=dtype,
            arg=dtype,
        )
        return Tensor(shape=self.shape, dtype=dtype, node=node)

    def exp(self):
        """Elementwise exp; float-only (matches torch, not NumPy promotion)."""
        if self.dtype.kind != "float":
            raise TypeError(f"exp needs float dtype, got {self.dtype}")
        out_shape = ShapeInference([self.shape], Op.EXP).infer_out_shape()
        node = _make_node(
            op=Op.EXP, inputs=[self.node], shape=out_shape, dtype=self.dtype
        )
        return Tensor(shape=out_shape, dtype=self.dtype, node=node)

    def log(self):
        """Elementwise natural log; float-only, inputs must be positive."""
        if self.dtype.kind != "float":
            raise TypeError(f"log needs float dtype, got {self.dtype}")
        out_shape = ShapeInference([self.shape], Op.LOG).infer_out_shape()
        node = _make_node(
            op=Op.LOG, inputs=[self.node], shape=out_shape, dtype=self.dtype
        )
        return Tensor(shape=out_shape, dtype=self.dtype, node=node)

    def sqrt(self):
        """Elementwise square root; float-only, negative inputs give nan."""
        if self.dtype.kind != "float":
            raise TypeError(f"sqrt needs float dtype, got {self.dtype}")
        out_shape = ShapeInference([self.shape], Op.SQRT).infer_out_shape()
        node = _make_node(
            op=Op.SQRT, inputs=[self.node], shape=out_shape, dtype=self.dtype
        )
        return Tensor(shape=out_shape, dtype=self.dtype, node=node)

    def tanh(self):
        """Elementwise tanh; float-only."""
        if self.dtype.kind != "float":
            raise TypeError(f"tanh needs float dtype, got {self.dtype}")
        out_shape = ShapeInference([self.shape], Op.TANH).infer_out_shape()
        node = _make_node(
            op=Op.TANH, inputs=[self.node], shape=out_shape, dtype=self.dtype
        )
        return Tensor(shape=out_shape, dtype=self.dtype, node=node)

    def __matmul__(self, other):
        return self.matmul(other)

    def matmul(self, other):
        """Matrix multiply over the last two dims; batch dims must match.

        This is the N-D op with identical leading batch dims. Batch
        broadcasting and rank-1 operands are deferred, not silent: they raise.
        """
        if not isinstance(other, Tensor):
            raise TypeError(f"matmul requires a Tensor, got {type(other).__name__}")
        _check_unsigned(self.dtype, "matmul")
        _check_unsigned(other.dtype, "matmul")
        if len(self.shape) < 2 or len(other.shape) < 2:
            raise ValueError(
                f"matmul needs rank >= 2, got {self.shape} @ {other.shape}"
            )
        if self.shape[-1] != other.shape[-2]:
            raise ValueError(f"matmul inner dims differ: {self.shape} @ {other.shape}")
        if tuple(self.shape[:-2]) != tuple(other.shape[:-2]):
            raise ValueError(
                "matmul batch dims must match (no broadcasting yet), "
                f"got {self.shape} @ {other.shape}"
            )
        out_shape = tuple(self.shape[:-2]) + (self.shape[-2], other.shape[-1])
        out_dtype = least_upper_dtype(self.dtype, other.dtype)
        node = _make_node(
            op=Op.MATMUL,
            inputs=[self.node, other.node],
            shape=out_shape,
            dtype=out_dtype,
        )
        return Tensor(shape=out_shape, dtype=out_dtype, node=node)

    def qmatmul(
        self,
        weight_q: "Tensor",
        scales: "Tensor",
        biases: "Tensor",
        *,
        group_size: int = 64,
        bits: int = 4,
    ) -> "Tensor":
        """Fused 4-bit affine quantized matmul: `x @ dequant(weight_q)^T`."""
        if not isinstance(weight_q, Tensor):
            raise TypeError(
                f"qmatmul weight_q must be a Tensor, got {type(weight_q).__name__}"
            )
        if not isinstance(scales, Tensor):
            raise TypeError(
                f"qmatmul scales must be a Tensor, got {type(scales).__name__}"
            )
        if not isinstance(biases, Tensor):
            raise TypeError(
                f"qmatmul biases must be a Tensor, got {type(biases).__name__}"
            )
        if isinstance(bits, bool) or bits != 4:
            raise ValueError(f"qmatmul supports bits=4 only, got {bits!r}")
        if isinstance(group_size, bool) or group_size not in (32, 64, 128):
            raise ValueError(
                f"qmatmul group_size must be 32, 64, or 128, got {group_size!r}"
            )
        if self.dtype not in self._FLOAT_DTYPES[:3]:
            raise ValueError(
                f"qmatmul x must be float32/float16/bfloat16, got {self.dtype}"
            )
        if weight_q.dtype is not dtypes.uint32:
            raise ValueError(f"qmatmul weight_q must be uint32, got {weight_q.dtype}")
        if scales.dtype is not self.dtype:
            raise ValueError(
                f"qmatmul scales dtype {scales.dtype} must equal x dtype {self.dtype}"
            )
        if biases.dtype is not self.dtype:
            raise ValueError(
                f"qmatmul biases dtype {biases.dtype} must equal x dtype {self.dtype}"
            )
        if len(self.shape) < 2:
            raise ValueError(f"qmatmul x needs rank >= 2, got {self.shape}")
        if len(weight_q.shape) != 2:
            raise ValueError(
                f"qmatmul weight_q must be 2-D, got shape {weight_q.shape}"
            )
        in_features = self.shape[-1]
        if (
            isinstance(in_features, bool)
            or not isinstance(in_features, int)
            or in_features <= 0
        ):
            raise ValueError(
                f"qmatmul needs a concrete positive K, got {in_features!r}"
            )
        if in_features % group_size:
            raise ValueError(
                f"qmatmul K={in_features} must be divisible by group_size {group_size}"
            )
        out_features = weight_q.shape[0]
        if (
            isinstance(out_features, bool)
            or not isinstance(out_features, int)
            or out_features <= 0
        ):
            raise ValueError(
                f"qmatmul needs a concrete positive N, got {out_features!r}"
            )
        if tuple(weight_q.shape) != (out_features, in_features // 8):
            raise ValueError(
                f"qmatmul weight_q shape {weight_q.shape} != "
                f"{(out_features, in_features // 8)}"
            )
        group_shape = (out_features, in_features // group_size)
        if tuple(scales.shape) != group_shape or tuple(biases.shape) != group_shape:
            raise ValueError(
                f"qmatmul scales/biases shapes must be {group_shape}, got "
                f"{scales.shape} and {biases.shape}"
            )
        tags = {
            tag
            for tag in (
                _tensor_backend_tag(self),
                _tensor_backend_tag(weight_q),
                _tensor_backend_tag(scales),
                _tensor_backend_tag(biases),
            )
            if tag is not None
        }
        if len(tags) > 1:
            raise ValueError(f"qmatmul inputs span multiple backends: {sorted(tags)}")
        if is_grad_enabled() and any(
            t.requires_grad for t in (self, weight_q, scales, biases)
        ):
            raise RuntimeError("qmatmul is inference-only and rejects requires_grad")
        out_shape = ShapeInference(
            [self.shape, weight_q.shape], Op.QMATMUL
        ).infer_out_shape()
        node = _make_node(
            op=Op.QMATMUL,
            inputs=[self.node, weight_q.node, scales.node, biases.node],
            shape=out_shape,
            dtype=self.dtype,
            arg=(bits, group_size),
        )
        node.requires_grad = False
        return Tensor(shape=out_shape, dtype=self.dtype, node=node)

    def sum(self, dim=None):
        """Sum over dims (negative allowed, like torch); reduced dims are dropped."""
        _check_unsigned(self.dtype, "sum")
        if dim is None:
            axes = tuple(range(len(self.shape)))
        elif isinstance(dim, int):
            axes = (dim,)
        else:
            axes = tuple(dim)
        norm = set()
        for a in axes:
            if isinstance(a, bool) or not isinstance(a, int):
                raise TypeError(f"sum dim must be an int, got {a!r}")
            a = a + len(self.shape) if a < 0 else a
            if not 0 <= a < len(self.shape):
                raise ValueError(f"sum dim {a} out of range for shape {self.shape}")
            norm.add(a)
        axes = tuple(sorted(norm))
        new_shape = tuple(d for i, d in enumerate(self.shape) if i not in norm)
        node = _make_node(
            op=Op.SUM, inputs=[self.node], shape=new_shape, dtype=self.dtype, arg=axes
        )
        return Tensor(shape=new_shape, dtype=self.dtype, node=node)

    def max(self, dim=None):
        """Max over dims (negative allowed); reduced dims are dropped.

        Ties split the gradient equally; max over an empty axis raises
        at execution (NumPy/torch agree it is undefined).
        """
        _check_unsigned(self.dtype, "max")
        if dim is None:
            axes = tuple(range(len(self.shape)))
        elif isinstance(dim, int):
            axes = (dim,)
        else:
            axes = tuple(dim)
        norm = set()
        for a in axes:
            if isinstance(a, bool) or not isinstance(a, int):
                raise TypeError(f"max dim must be an int, got {a!r}")
            a = a + len(self.shape) if a < 0 else a
            if not 0 <= a < len(self.shape):
                raise ValueError(f"max dim {a} out of range for shape {self.shape}")
            norm.add(a)
        axes = tuple(sorted(norm))
        new_shape = tuple(d for i, d in enumerate(self.shape) if i not in norm)
        node = _make_node(
            op=Op.MAX, inputs=[self.node], shape=new_shape, dtype=self.dtype, arg=axes
        )
        return Tensor(shape=new_shape, dtype=self.dtype, node=node)

    def eq(self, other):
        """Elementwise ==; always bool dtype (used for one-hot masks)."""
        other = self._normalize_operand(other)
        _check_unsigned(self.dtype, "eq")
        _check_unsigned(other.dtype, "eq")
        out_shape = ShapeInference([self.shape, other.shape], Op.EQ).infer_out_shape()
        node = _make_node(
            op=Op.EQ, inputs=[self.node, other], shape=out_shape, dtype=dtypes.bool
        )
        return Tensor(shape=out_shape, dtype=dtypes.bool, node=node)

    def gather(self, indices: "Tensor", dim: int = 0) -> "Tensor":
        """Axis-0 table lookup `out[idx...] = table[idx...]` (inference-only)."""
        if not isinstance(indices, Tensor):
            raise TypeError(
                f"gather indices must be a Tensor, got {type(indices).__name__}"
            )
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise TypeError(f"gather dim must be an int, got {dim!r}")
        if dim != 0:
            raise ValueError(f"gather supports dim=0 only in 4b-1, got {dim!r}")
        if self.dtype not in (dtypes.float16, dtypes.bfloat16, dtypes.float32):
            raise TypeError(
                f"gather table must be float16, bfloat16, or float32, got {self.dtype}"
            )
        if indices.dtype is not dtypes.int32:
            raise TypeError(f"gather indices must be int32, got {indices.dtype}")
        if len(self.shape) < 1:
            raise ValueError("gather table must have rank >= 1")
        if indices.node.op is not Op.INPUT or not isinstance(indices.buffer, Buffer):
            raise ValueError("gather indices must be a realized Op.INPUT leaf Tensor")
        if self.requires_grad:
            if is_grad_enabled():
                raise RuntimeError(
                    "GATHER backward is deferred (SCATTER_ADD not implemented yet)"
                )
        out_shape = ShapeInference(
            [self.shape, indices.shape], Op.GATHER
        ).infer_out_shape()
        node = _make_node(
            op=Op.GATHER,
            inputs=[self.node, indices.node],
            shape=out_shape,
            dtype=self.dtype,
            arg=(0,),
        )
        node.requires_grad = False
        return Tensor(shape=out_shape, dtype=self.dtype, node=node)

    def reshape(self, *dims):
        """Reshaped view (copies only if non-contiguous); one -1 infers the dim."""
        new_shape = self._shape_arg(dims, "reshape")
        if list(new_shape).count(-1) > 1:
            raise ValueError(
                f"reshape {self.shape} -> {new_shape}: only one -1 allowed"
            )
        if -1 in new_shape:
            concrete = [d for d in (*self.shape, *new_shape) if d != -1]
            if any(isinstance(d, bool) or not isinstance(d, int) for d in concrete):
                raise ValueError(
                    f"reshape with -1 needs concrete shapes, got {self.shape} -> {new_shape}"
                )
            known = 1
            for d in new_shape:
                if d != -1:
                    known *= d
            total = prod(self.shape)
            if total % known != 0:
                raise ValueError(
                    f"reshape {self.shape} -> {new_shape}: element count differs"
                )
            new_shape = tuple(total // known if d == -1 else d for d in new_shape)
        if prod(self.shape) != prod(new_shape):
            raise ValueError(
                f"reshape {self.shape} -> {new_shape}: element count differs"
            )
        node = _make_node(
            op=Op.RESHAPE, inputs=[self.node], shape=new_shape, dtype=self.dtype
        )
        return Tensor(shape=new_shape, dtype=self.dtype, node=node)

    def unsqueeze(self, dim: int) -> "Tensor":
        """Insert a size-1 axis at `dim` as a zero-copy reshape view."""
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise TypeError(f"unsqueeze dim must be an int, got {dim!r}")
        rank = len(self.shape)
        if not -rank - 1 <= dim <= rank:
            raise ValueError(f"unsqueeze dim {dim} out of range for rank {rank}")
        if dim < 0:
            dim += rank + 1
        new_shape = tuple(self.shape[:dim]) + (1,) + tuple(self.shape[dim:])
        node = _make_node(
            op=Op.RESHAPE, inputs=[self.node], shape=new_shape, dtype=self.dtype
        )
        return Tensor(shape=new_shape, dtype=self.dtype, node=node)

    def pad(self, dim: int, start: int, size: int) -> "Tensor":
        """Pad `dim` to `size`, placing this tensor at `start` with zeros elsewhere."""
        for name, value in (("dim", dim), ("start", start), ("size", size)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"pad {name} must be an int, got {value!r}")
        if not 0 <= dim < len(self.shape):
            raise ValueError(f"pad dim {dim} out of range for shape {self.shape}")
        if start < 0:
            raise ValueError(f"pad start {start} must be non-negative")
        if size < 0:
            raise ValueError(f"pad size {size} must be non-negative")
        try:
            end = max_value(start + self.shape[dim])
        except ValueError as exc:
            raise ValueError(f"pad bounds cannot be verified: {exc}") from exc
        if end > size:
            raise ValueError(
                f"pad [{start}:{start + self.shape[dim]!r}) exceeds size {size}"
            )
        new_shape = tuple(size if i == dim else d for i, d in enumerate(self.shape))
        node = _make_node(
            op=Op.PAD,
            inputs=[self.node],
            shape=new_shape,
            dtype=self.dtype,
            arg=(dim, start),
        )
        return Tensor(shape=new_shape, dtype=self.dtype, node=node)

    def permute(self, *axes):
        """Permuted view over the same bytes."""
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        else:
            axes = tuple(axes)
        for a in axes:
            if isinstance(a, bool) or not isinstance(a, int):
                raise TypeError(f"permute axes must be ints, got {a!r}")
        if sorted(axes) != list(range(len(self.shape))):
            raise ValueError(
                f"permute axes {axes} are not a permutation of rank {len(self.shape)}"
            )
        new_shape = tuple(self.shape[a] for a in axes)
        node = _make_node(
            op=Op.PERMUTE,
            inputs=[self.node],
            shape=new_shape,
            dtype=self.dtype,
            arg=axes,
        )
        return Tensor(shape=new_shape, dtype=self.dtype, node=node)

    def expand(self, *dims):
        """Broadcasted view; each new dim must be 1 or match."""
        new_shape = self._shape_arg(dims, "expand")
        if len(new_shape) < len(self.shape):
            raise ValueError(f"cannot expand {self.shape} to smaller rank {new_shape}")
        offset = len(new_shape) - len(self.shape)
        for i, old in enumerate(self.shape):
            new = new_shape[offset + i]
            if not (old == new or is_one(old)):
                raise ValueError(f"cannot expand dim {old!r} to {new!r}")
        node = _make_node(
            op=Op.EXPAND, inputs=[self.node], shape=new_shape, dtype=self.dtype
        )
        return Tensor(shape=new_shape, dtype=self.dtype, node=node)

    def narrow(self, dim, start, length):
        """Slice along one dim; forward-only (no grad rule yet)."""
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise TypeError(f"narrow dim must be an int, got {dim!r}")
        if not 0 <= dim < len(self.shape):
            raise ValueError(f"narrow dim {dim} out of range for shape {self.shape}")
        check_narrow_bounds(dim, start, length, self.shape[dim])
        new_shape = tuple(length if i == dim else s for i, s in enumerate(self.shape))
        node = _make_node(
            op=Op.NARROW,
            inputs=[self.node],
            shape=new_shape,
            dtype=self.dtype,
            arg=(dim, start, length),
        )
        return Tensor(shape=new_shape, dtype=self.dtype, node=node)

    def slice_write(self, src: "Tensor", dim: int, start) -> "Tensor":
        """Write `src` into this leaf state tensor at `(dim, start)`."""
        if not isinstance(src, Tensor):
            raise TypeError(
                f"slice_write source must be a Tensor, got {type(src).__name__}"
            )
        if self.requires_grad or src.requires_grad:
            raise RuntimeError("slice_write does not support requires_grad tensors")
        if self.node.op is not Op.INPUT:
            raise ValueError("slice_write destination must be an Op.INPUT leaf")
        if self.buffer is None or not isinstance(self.buffer, Buffer):
            raise ValueError("slice_write destination must own a Buffer")
        if self.strides != strides_for_shape(self.shape):
            raise ValueError("slice_write destination must be contiguous")
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise TypeError(f"slice_write dim must be an int, got {dim!r}")
        if not 0 <= dim < len(self.shape):
            raise ValueError(
                f"slice_write dim {dim} out of range for shape {self.shape}"
            )
        if src.dtype is not self.dtype:
            raise TypeError(f"slice_write dtype mismatch: {src.dtype} vs {self.dtype}")
        if len(src.shape) != len(self.shape):
            raise ValueError(f"slice_write rank mismatch: {src.shape} vs {self.shape}")
        for i, (a, b) in enumerate(zip(src.shape, self.shape)):
            if i != dim and a != b:
                raise ValueError(
                    f"slice_write non-slice dim {i} mismatch: {a!r} vs {b!r}"
                )
        if isinstance(start, bool) or not isinstance(start, (int, Var, Expr)):
            raise TypeError(f"slice_write start must be int or Dim, got {start!r}")
        if min_value(start) < 0:
            raise ValueError(f"slice_write start {start!r} must be non-negative")
        try:
            if max_value(start + src.shape[dim]) > max_value(self.shape[dim]):
                raise ValueError(
                    f"slice_write [{start}, {start} + {src.shape[dim]!r}) "
                    f"exceeds dim size {self.shape[dim]}"
                )
        except ValueError as exc:
            raise ValueError(f"slice_write bounds cannot be verified: {exc}") from exc
        node = Node(
            op=Op.SLICE_WRITE,
            inputs=[self.node, src.node],
            shape=self.shape,
            dtype=self.dtype,
            arg=(dim, start),
            requires_grad=False,
        )
        return Tensor(node=node, shape=self.shape, dtype=self.dtype)

    def numel(self) -> int:
        """Total element count."""
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def ndim(self) -> int:
        """Rank of the tensor."""
        return len(self.shape)

    @property
    def requires_grad(self) -> bool:
        """Whether this leaf participates in gradient computation."""
        return self.node.requires_grad

    @requires_grad.setter
    def requires_grad(self, value: bool) -> None:
        if self.node.op is not Op.INPUT:
            raise RuntimeError("requires_grad can only be set on a leaf tensor")
        self.node.requires_grad = bool(value)

    def requires_grad_(self, value: bool = True) -> "Tensor":
        """Set `requires_grad` in place and return self (PyTorch-style)."""
        self.requires_grad = value
        return self

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError("len() of a 0-d tensor")
        return self.shape[0]

    def realize(self, *others, backend="c"):
        """Run the graph needed to give these tensors values; returns self.

        Idempotent: already-realized tensors are skipped, and several
        tensors realize together as one multi-root graph (the same shape
        as tinygrad's `realize(*tensors)`).
        """
        tensors = (self, *others)
        pending = []
        seen = set()
        for t in tensors:
            if t.buffer is None and t.node not in seen:
                seen.add(t.node)
                pending.append(t)
        if not pending:
            return self
        ctx = active_trace()
        keep = ctx.keep_nodes() if ctx is not None else frozenset()
        roots = [t.node for t in pending]
        if ctx is not None:
            roots += ctx.extra_roots()
        stitch = Stitch(roots)
        ex = Executor(stitch)
        if backend == "interp":
            values = ex.run(keep=keep) if ctx is not None else ex.run()
        else:
            scheduler = Scheduler(stitch, backend=backend)
            candidates = (
                scheduler.schedule(keep=keep)
                if ctx is not None
                else scheduler.schedule()
            )
            if ctx is not None:
                values = ex.run_candidates(candidates, backend=backend, keep=keep)
            else:
                values = ex.run_candidates(candidates, backend=backend)
        if ctx is not None:
            ctx.record_values(ex.retained, _wrap_trace_handle)
        if len(roots) == 1:
            values = {roots[0]: values}
        for t in pending:
            handle = values[t.node]
            if not isinstance(handle, Handle):
                raise RuntimeError(f"realize did not produce a buffer for {t!r}")
            buf = handle.buffer
            if isinstance(buf, View):
                buf = materialize_view(buf)
            t.buffer = buf
            t.strides = strides_for_shape(t.shape)
        return self

    def tolist(self):
        """Nested Python lists matching `shape`, realizing if necessary."""
        if self.buffer is None:
            self.realize()
        return _nest(self.data, self.shape)

    def item(self):
        """The single element of a 1-element tensor as a Python scalar."""
        if self.numel() != 1:
            raise ValueError(f"item() needs exactly 1 element, got shape {self.shape}")
        if self.buffer is None:
            self.realize()
        (value,) = self.data
        return value

    def mean(self, dim=None) -> "Tensor":
        """Mean over all elements, or over dims (no keepdim yet)."""
        out = self.sum() if dim is None else self.sum(dim)
        if dim is None:
            reduced = tuple(self.shape)
        else:
            axes = (dim,) if isinstance(dim, int) else tuple(dim)
            rank = len(self.shape)
            norm = []
            for a in axes:
                if isinstance(a, bool) or not isinstance(a, int):
                    raise TypeError(f"mean dim must be an int, got {a!r}")
                a = a + rank if a < 0 else a
                if not 0 <= a < rank:
                    raise ValueError(f"mean dim {a} out of range for {self.shape}")
                norm.append(a)
            reduced = tuple(self.shape[a] for a in sorted(set(norm)))
        count = prod(reduced)
        if not isinstance(count, int):
            raise ValueError(
                f"mean over symbolic dimensions is not supported: {reduced}"
            )
        return out / float(count)

    def softmax(self, dim: int = -1) -> "Tensor":
        """Stable softmax over one dim (max-subtracted, then exp and divide).

        A composition of existing ops, not a fused kernel: `max`, `sum`,
        `exp`, `sub`, `div` each keep their own grad rule. Attention's
        per-row normalization is the second caller, so it lives here.
        """
        rank = len(self.shape)
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise TypeError(f"softmax dim must be an int, got {dim!r}")
        if not -rank <= dim < rank:
            raise ValueError(f"softmax dim {dim} out of range for shape {self.shape}")
        if self.dtype.kind != "float":
            raise TypeError(f"softmax needs float dtype, got {self.dtype}")
        dim = dim % rank
        shifted = self - Tensor._expand_reduced(self.max(dim), self.shape, (dim,))
        e = shifted.exp()
        return e / Tensor._expand_reduced(e.sum(dim), self.shape, (dim,))

    @staticmethod
    def _expand_reduced(t: "Tensor", shape, dims) -> "Tensor":
        """Broadcast a reduced tensor back to `shape` by re-inserting 1s."""
        reduced = set(dims)
        full = []
        it = iter(t.shape)
        for i in range(len(shape)):
            full.append(1 if i in reduced else next(it))
        return t.reshape(*full).expand(*shape)

    @property
    def T(self) -> "Tensor":
        """Reversed-dimensions view, like the standard transpose shortcut."""
        return self.permute(*reversed(range(len(self.shape))))

    def transpose(self, dim0: int, dim1: int) -> "Tensor":
        """Swap two dims (negative dims allowed, like the standard frameworks)."""
        rank = len(self.shape)
        for name, d in (("dim0", dim0), ("dim1", dim1)):
            if isinstance(d, bool) or not isinstance(d, int):
                raise TypeError(f"transpose {name} must be an int, got {d!r}")
        dim0 = dim0 + rank if dim0 < 0 else dim0
        dim1 = dim1 + rank if dim1 < 0 else dim1
        for d in (dim0, dim1):
            if not 0 <= d < rank:
                raise ValueError(f"transpose dim {d} out of range for rank {rank}")
        axes = list(range(rank))
        axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
        return self.permute(*axes)

    @property
    def grad(self):
        """Accumulated gradient (None until backward runs)."""
        return self.node.grad

    @grad.setter
    def grad(self, value):
        """Replace the gradient (e.g. after clipping) or clear it with None."""
        if value is not None:
            if not isinstance(value, Tensor):
                raise TypeError(
                    f"grad must be a Tensor or None, got {type(value).__name__}"
                )
            if value.shape != self.shape:
                raise ValueError(
                    f"grad shape {value.shape} does not match {self.shape}"
                )
        self.node.grad = value

    def zero_grad(self):
        """Clear the accumulated gradient."""
        self.grad = None

    def copy_(self, other: "Tensor") -> "Tensor":
        """Overwrite this tensor's own buffer with `other`'s values in place.

        Keeps node and buffer identity, so optimizer updates do not rebind
        parameters. Views are immutable metadata and are rejected.
        """
        if not isinstance(other, Tensor):
            raise TypeError(f"copy_ needs a Tensor, got {type(other).__name__}")
        if self.shape != other.shape or self.dtype is not other.dtype:
            raise ValueError(
                f"copy_ shape/dtype mismatch: {self.shape}/{self.dtype} "
                f"vs {other.shape}/{other.dtype}"
            )
        if self.buffer is None:
            self.realize()
        if isinstance(self.buffer, View):
            raise RuntimeError("copy_ needs a tensor with its own buffer, not a view")
        src = other.buffer
        if src is None:
            other.realize()
            src = other.buffer
        if isinstance(src, View):
            src = materialize_view(src)
        self.buffer.copy_from(src)
        return self

    def tap(self, name: str) -> "Tensor":
        """Name this tensor for capture/monitor/intervention under `trace()`."""
        ctx = active_trace()
        if ctx is None:
            return self
        if not isinstance(name, str) or not name:
            raise ValueError(f"tap name must be a non-empty string, got {name!r}")
        return ctx.on_tap(name, self)

    def stop_grad(self) -> "Tensor":
        """Identity view that blocks gradient flow to its input."""
        node = _make_node(
            op=Op.STOP_GRAD, inputs=[self.node], shape=self.shape, dtype=self.dtype
        )
        return Tensor(shape=self.shape, dtype=self.dtype, node=node)

    def detach(self, backend="c"):
        """Realize into a fresh INPUT tensor, cut from the graph."""
        ctx = active_trace()
        keep = ctx.keep_nodes() if ctx is not None else frozenset()
        roots = [self.node] + (ctx.extra_roots() if ctx is not None else [])
        stitch = Stitch(roots)
        ex = Executor(stitch, backend=backend)
        scheduler = Scheduler(stitch, backend=backend)
        if ctx is not None:
            realized = ex.run_candidates(
                scheduler.schedule(keep=keep), backend=backend, keep=keep
            )
        else:
            realized = ex.run_candidates(scheduler.schedule(), backend=backend)
        if ctx is not None:
            ctx.record_values(ex.retained, _wrap_trace_handle)
        if len(roots) > 1:
            realized = realized[self.node]
        return _rewrap_input(self, realized)

    @staticmethod
    def compile_session():
        """A reusable `CompileSession` (for callers that bunch realizations)."""
        return CompileSession()

    @staticmethod
    def detach_all(tensors, session=None, backend="c"):
        """Realize update expressions into fresh INPUTs, bunching compiles.

        Without a session each tensor detaches alone (one bundle per
        graph). With a caller-owned `CompileSession` — reused across
        steps — all updates plan first and compile into one shared
        library, then execute. Results are identical either way.
        """
        tensors = list(tensors)
        if session is None:
            return [t.detach(backend=backend) for t in tensors]
        if not tensors:
            return []
        # One multi-root graph: updates share no inputs, but planning and
        # launching them in one pass removes N schedule/plan/run cycles.
        ctx = active_trace()
        keep = ctx.keep_nodes() if ctx is not None else frozenset()
        roots = [t.node for t in tensors] + (
            ctx.extra_roots() if ctx is not None else []
        )
        stitch = Stitch(roots)
        scheduler = Scheduler(stitch, backend=backend)
        candidates = (
            scheduler.schedule(keep=keep) if ctx is not None else scheduler.schedule()
        )
        ex = Executor(stitch, backend=backend)
        ex.plan_into(candidates, keep, None, session)
        session.compile()
        if ctx is not None:
            realized = ex.run_candidates(
                candidates, backend=backend, session=session, keep=keep
            )
        else:
            realized = ex.run_candidates(candidates, backend=backend, session=session)
        if ctx is not None:
            ctx.record_values(ex.retained, _wrap_trace_handle)
        if len(roots) == 1:
            realized = {roots[0]: realized}
        return [_rewrap_input(t, realized[t.node]) for t in tensors]

    def backward(self, gradient=None, backend="c", replay=None, targets=None):
        """Reverse-mode grads for differentiable leaves.

        Needs a scalar output or an explicit `gradient`. With `targets=None`
        every `requires_grad` leaf is differentiated; pass a list of leaves
        to restrict (and prune) the backward graph.
        """
        from mu.tensor.autograd import backward as _backward

        _backward(self, gradient, backend, replay, targets)

    @staticmethod
    def _shape_arg(dims, op_name):
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        else:
            dims = tuple(dims)
        for d in dims:
            if isinstance(d, bool) or not isinstance(d, (int, Var, Expr)):
                raise TypeError(
                    f"{op_name} dims must be int or symbolic Dim, got {d!r}"
                )
        return dims

    def _calculate_shape(self, data):
        # covers only python list now
        if not isinstance(data, list):
            return ()
        if len(data) == 0:
            return (0,)

        inner_shape = self._calculate_shape(data[0])
        return (len(data),) + inner_shape

    def _flatten(self, data):
        if not isinstance(data, list):
            return [data]

        result = []
        for item in data:
            result.extend(self._flatten(item))
        return result

    def _normalize_operand(self, value):
        if isinstance(value, Node):
            return value
        if isinstance(value, Tensor):
            return value.node
        dtype = infer_dtype(value)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and self.dtype.kind == "float"
        ):
            dtype = self.dtype
        return Node(op=Op.CONST, inputs=[], shape=(), dtype=dtype, value=value)
