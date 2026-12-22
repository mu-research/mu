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
| `Tensor.zeros(*shape, dtype=None, requires_grad=False)` | Zero tensor; default float32. |
| `Tensor.ones(*shape, dtype=None, requires_grad=False)` | One tensor; default float32. |
| `Tensor.randn(*shape, requires_grad=False)` | Standard-normal float32 tensor using the standard library `random.gauss`. Seed with `random.seed`. |

```python
>>> Tensor([[1.0, 2.0], [3.0, 4.0]]).shape
(2, 2)
>>> Tensor.zeros(2, 3).dtype
float32
```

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

Comparison operators other than `eq()` are not part of the public surface.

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

## Reductions

| API | Result |
|---|---|
| `a.sum(dim=None)` | Sum over all elements, or over `dim` (int or tuple). Reduced dims are dropped. |
| `a.max(dim=None)` | Maximum over all elements or `dim`. Reduced dims are dropped. Ties split the gradient. |
| `a.mean(dim=None)` | Mean over all elements or `dim`; reduced dims are dropped. |
| `a.softmax(dim=-1)` | Stable softmax along one dimension (max-subtracted). Float-only. |

There is no `keepdim`.

## Views

Views share the base buffer and do not schedule a kernel on their own.

| API | Description |
|---|---|
| `a.reshape(*dims)` | Reshape; one `-1` infers the dimension. Copies only if non-contiguous. |
| `a.permute(*axes)` | Reorder dimensions. |
| `a.transpose(dim0, dim1)` | Swap two dimensions; negative dims allowed. |
| `a.expand(*dims)` | Broadcast a dimension of size 1. |
| `a.narrow(dim, start, length)` | Slice along one dimension. |

## Realization

| API | Description |
|---|---|
| `a.realize(*others, backend="c")` | Run the graph needed for this tensor and any others; returns `self`. Idempotent. |
| `a.tolist()` | Nested Python lists; realizes if needed. |
| `a.item()` | The single scalar in a one-element tensor; raises otherwise. |
| `a.tap(name)` | Register a named trace point when a `trace()` context is active; returns `a` unchanged otherwise. |

`backend="interp"` runs the reference interpreter instead of compiled C.

## Autograd

| API | Description |
|---|---|
| `a.requires_grad_(value=True)` | Set gradient tracking on a leaf in place; returns `self`. |
| `a.backward(gradient=None, backend="c", replay=None, targets=None)` | Reverse-mode gradients. Needs a scalar output unless `gradient` is given. `targets` restricts and prunes to selected leaves. |
| `a.zero_grad()` | Clear `a.grad`. |
| `a.detach()` | Realize and return a fresh `INPUT` tensor cut from the graph. |
| `a.stop_grad()` | Identity view that blocks gradients from flowing to its input. |
| `Tensor.detach_all(tensors, session=None)` | Realize many update expressions, optionally sharing one `CompileSession`. |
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
[trace & interpretability contract](../trace-interpretability.md).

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

## In-place update

`a.copy_(other)` overwrites `a`'s own buffer with `other`'s values and returns
`a`. Shapes and dtypes must match, and `a` must own its buffer (not be a view).
This keeps parameter node/buffer identity stable for optimizer steps. It is not
a differentiable operation.

## Dtypes

```python
from mu.dtype import dtypes

dtypes.float32  # default for zeros/ones/randn and Python floats
dtypes.float64
dtypes.int32
dtypes.int64
dtypes.bool
dtypes.float16
dtypes.int8
dtypes.int16
dtypes.bfloat16
```

Float32 is the practical default for training. Compiled matmul accumulates in
float32; the interpreter uses Python float64, so compiled and interpreted
gradients can differ slightly.
