# Tensor

`Tensor` is the public lazy tensor type. Import it with:

```python
from mu import Tensor
```

## Construction

| API | Description |
|---|---|
| `Tensor(data, dtype=None, requires_grad=False)` | From nested Python lists or a scalar. Shape is inferred; dtype is inferred from elements unless given. |
| `Tensor.from_bytes(data, shape, dtype, requires_grad=False)` | From flat little-endian bytes. `shape` must be concrete ints and `dtype` is required. Accepts `bytes`, `bytearray`, or `memoryview`. |
| `Tensor.zeros(*shape, dtype=None, requires_grad=False, backend="c")` | Zero tensor; default `float32`. `backend` selects `"c"` or `"metal"`. |
| `Tensor.ones(*shape, dtype=None, requires_grad=False)` | One tensor; default `float32`. |
| `Tensor.randn(*shape, requires_grad=False)` | Standard-normal `float32` tensor using the standard library `random.gauss`. Seed with `random.seed`. |

```python
>>> Tensor([[1.0, 2.0], [3.0, 4.0]]).shape
(2, 2)
>>> Tensor.zeros(2, 3).dtype
float32
```

`Tensor.from_bytes` is the fast path for binary data such as `uint8` buffers,
`uint32` packed quantized weights, and half-precision arrays.

## Attributes

| Attribute | Meaning |
|---|---|
| `.shape` | Tuple of dimensions. |
| `.dtype` | Element type, e.g. `float32`. |
| `.strides` | Element strides for the current layout. |
| `.ndim` | Rank. |
| `.requires_grad` | Whether this leaf participates in autograd. Set only on leaves. |
| `.grad` | Accumulated gradient tensor, or `None`. |
| `.T` | Reversed-dimensions view. |
| `.data` | Flat Python list of realized values. Raises if the tensor is lazy. |
| `len(t)` | Size of the first dimension; raises for 0-d. |

`numel()` returns the total element count.

## Elementwise and arithmetic

| API | Notes |
|---|---|
| `a + b`, `a - b`, `a * b`, `a / b` | Broadcasting; dtype promotion via `least_upper_dtype`. Scalars are accepted. |
| `-a` | Negation. |
| `a.exp()`, `a.log()`, `a.sqrt()`, `a.tanh()` | Float-only. `log` expects positive inputs; `sqrt` of a negative gives `nan`. |
| `a.eq(b)` | Elementwise equality; result dtype is `bool`. |
| `a.cast(dtype)` | Explicit dtype cast; see [Casting and dtypes](#casting-and-dtypes). |

Comparison operators other than `eq()` are not part of the public surface.
Unsigned tensors (`uint8`, `uint32`) are storage/inference dtypes and are
rejected by arithmetic, comparison, reductions, and `matmul`.

## Matrix multiply

`a @ b` or `a.matmul(b)` multiplies the last two dimensions.

- Both operands must have rank >= 2.
- Inner dimensions must match.
- Leading batch dimensions must match exactly. There is no batch broadcasting
  and no rank-1 operand support; both raise.

```python
a = Tensor([[1.0, 2.0]])  # (1, 2)
b = Tensor([[3.0], [4.0]])  # (2, 1)
a @ b  # (1, 1)
```

## Quantized matrix multiply

`a.qmatmul(weight_q, scales, biases, *, group_size=64, bits=4)` computes
`a @ W_dequant^T` directly from packed 4-bit weights without materializing the
dequantized weight matrix.

- `bits` must be `4`; `group_size` must be `32`, `64`, or `128`.
- `a` (`x`) must have rank >= 2 and dtype `float32`, `float16`, or `bfloat16`;
  its trailing dimension `K` must be concrete and divisible by `group_size`.
- `weight_q` is `uint32` of shape `(N, K // 8)`; `scales` and `biases` have
  `a.dtype` and shape `(N, K // group_size)`.
- Result shape is `(*a.shape[:-1], N)` with `a.dtype`.
- Inference-only: calling it with gradient tracking enabled and any input
  requiring gradients raises `RuntimeError`; the result does not require
  gradients.
- If inputs already have realized buffers, their backend tags must agree; full
  four-operand equality is checked at execution.

See [`mu.nn`](nn.md) for `QuantizedLinear` and
[LLM inference](llm.md) for quantized checkpoint loading.

## Reductions

| API | Result |
|---|---|
| `a.sum(dim=None)` | Sum over all elements, or over `dim` (int or tuple). Reduced dims are dropped. |
| `a.max(dim=None)` | Maximum over all elements or `dim`. Reduced dims are dropped. Ties split the gradient. |
| `a.mean(dim=None)` | Mean over all elements or `dim`; reduced dims are dropped. |
| `a.softmax(dim=-1)` | Stable softmax along one dimension (max-subtracted). Float-only. |

There is no `keepdim`. Reductions over symbolic dimensions raise for `mean`.

## Views

Views share the base buffer and do not schedule a kernel on their own.

| API | Description |
|---|---|
| `a.reshape(*dims)` | Reshape; one `-1` infers the dimension. Copies only if non-contiguous and not representable as a view stride rule. Symbolic outer dims are supported for contiguous trailing-dim merges/splits. |
| `a.permute(*axes)` | Reorder dimensions. |
| `a.transpose(dim0, dim1)` | Swap two dimensions; negative dims allowed. |
| `a.unsqueeze(dim)` | Insert a size-1 axis. |
| `a.expand(*dims)` | Broadcast dimensions of size 1. |
| `a.narrow(dim, start, length)` | Slice along one dimension; supports concrete or symbolic bounds. |

## Padding and data movement

| API | Description |
|---|---|
| `a.pad(dim, start, size)` | Place `a` at `start` along `dim` in a zero-filled tensor with that dim expanded to `size`. |
| `a.gather(indices, dim=0)` | Table lookup along axis 0. `indices` must be an int32 realized leaf `Tensor`; table dtype must be `float16`, `bfloat16`, or `float32`. Output shape is `(*indices.shape, *table.shape[1:])`. Inference-only: requires `indices` leaf and rejects gradient tables under grad tracking. |
| `a.slice_write(src, dim, start)` | Write `src` into this contiguous leaf state tensor at `(dim, start)`. Non-slice dims must match; gradient tracking is rejected. Used to update pinned KV-cache state. |
| `a.copy_(other)` | Overwrite `a`'s own buffer with `other`'s values in place; shapes and dtypes must match. Keeps node/buffer identity stable for optimizer steps. Not differentiable. |

## Realization

| API | Description |
|---|---|
| `a.realize(*others, backend="c")` | Run the graph needed for this tensor and any others; returns `self`. Idempotent. |
| `a.tolist()` | Nested Python lists; realizes if needed. |
| `a.item()` | The single scalar in a one-element tensor; raises otherwise. |
| `a.tap(name)` | Register a named trace point when a `trace()` context is active; returns `a` unchanged otherwise. |

`backend="c"` is the default compiled CPU backend; `backend="interp"` runs the
reference interpreter; `backend="metal"` is the optional Apple Silicon backend.

## Autograd

| API | Description |
|---|---|
| `a.requires_grad_(value=True)` | Set gradient tracking on a leaf in place; returns `self`. |
| `a.backward(gradient=None, backend="c", replay=None, targets=None)` | Reverse-mode gradients. Needs a scalar output unless `gradient` is given. `targets` restricts and prunes to selected leaves. |
| `a.zero_grad()` | Clear `a.grad`. |
| `a.detach(backend="c")` | Realize and return a fresh `INPUT` tensor cut from the graph. |
| `a.stop_grad()` | Identity view that blocks gradients from flowing to its input. |
| `Tensor.detach_all(tensors, session=None, backend="c")` | Realize many update expressions, optionally sharing one `CompileSession`. |
| `Tensor.compile_session()` | Create a reusable `CompileSession`. |

Gradients accumulate across `backward()` calls. Call `zero_grad()` before the
next backward if you want fresh gradients.

```python
from mu import Tensor

x = Tensor([[1.0, 2.0]], requires_grad=True)
y = x.matmul(Tensor([[3.0], [4.0]])).sum()
y.backward()
print(x.grad.tolist())  # [[3.0, 4.0]]
```

### Tracing taps and gradient barriers

`a.tap(name)` is inert outside a `trace()` context. Inside
`with trace(capture=..., monitors=..., interventions=...) as ctx:`, taps name
intermediate tensors for captured values, derived metrics, or causal
interventions. `a.stop_grad()` is a view-family barrier: forward values pass
through unchanged, its output has `requires_grad=False`, and fused-region
matchers treat it as opaque. See the
[trace & interpretability guide](../trace-interpretability.md).

### Gradient modes

```python
from mu import enable_grad, inference_mode, no_grad

with no_grad():
    ...  # nodes created here do not track gradients

with enable_grad():
    ...  # tracking is on (the default)

with inference_mode():
    ...  # alias of no_grad, for readability
```

## Casting and dtypes

`Tensor.cast(dtype)` supports:

- float-to-float casts among `float16`, `bfloat16`, `float32`, `float64`;
- `int32 -> float16/bfloat16/float32`;
- `float32 <-> uint8` (`float32 -> uint8` clamps `<= 0` to `0`, `>= 255` to
  `255`, maps `NaN` to `0`, and rounds finite values in `(0, 255)` with
  round-to-nearest-even; `uint8 -> float32` widens exactly).

All required gradients are rejected on `uint8` casts and `int32 -> float`
casts when gradient tracking is active. `uint32` casting is not implemented.

```python
from mu.dtype import dtypes

dtypes.bool
dtypes.int8  # 1 byte
dtypes.uint8  # unsigned 1-byte storage
dtypes.int16
dtypes.int32
dtypes.uint32  # unsigned 4-byte storage
dtypes.int64
dtypes.float16  # IEEE binary16
dtypes.bfloat16  # bfloat16
dtypes.float32  # default for zeros/ones/randn and Python floats
dtypes.float64
```

Float32 is the practical default for training. Module-level layers restrict
their `dtype` to `float32`, `float16`, or `bfloat16`. CPU compiled matmul
accumulates in float32 (or float64 when `MU_ACC=double`) and half-precision
matmul accumulates in float32; the reference interpreter uses Python float64,
so compiled and interpreted gradients can differ slightly.

`mu.dtype` also provides `infer_dtype`, `upper_dtypes`, `least_upper_dtype`,
and bit-conversion helpers `f16_bits_to_f32`, `f32_to_f16_bits`,
`bf16_bits_to_f32`, and `f32_to_bf16_bits`.
