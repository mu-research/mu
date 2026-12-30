# CompiledStep

`CompiledStep` captures forward, backward, and the optimizer update into one
replayable program. The first call captures; later calls replay with new input
buffers.

```python
from mu import CompiledStep
```

## Signature

```python
CompiledStep(
    loss_fn,
    optimizer,
    backend="c",
    materialize_grads=False,
    grad_transform=None,
)
```

- `loss_fn(*inputs)` must return a scalar `Tensor`.
- `optimizer` must expose `.params` (a list of `Parameter`/leaf `Tensor`s that
  require gradients) and `.lr` — `mu.nn.SGD` satisfies this.
- `backend` selects the compiled path (`"c"`, default). Other backends
  (including `"interp"` and `"metal"`) use the normal non-captured loop with
  that backend.
- `materialize_grads=True` keeps a stable `.grad` snapshot per step.
- `grad_transform` is a function `list[Tensor] -> list[Tensor]` applied to the
  gradients inside the captured graph, before the update. It is useful for
  clipping or scaling.

## Usage

```python
import random

from mu.nn import Linear, MSELoss, SGD
from mu.tensor import CompiledStep, Tensor

random.seed(0)
l1, l2 = Linear(2, 4), Linear(4, 1)
opt = SGD(l1.parameters() + l2.parameters(), lr=0.05)
loss_fn = MSELoss()

step = CompiledStep(lambda x, t: loss_fn(l2(l1(x)), t), opt)

x = Tensor([[1.0, 2.0], [3.0, 4.0]])
t = Tensor([[1.0], [0.0]])
for _ in range(5):
    loss = step(x, t)

print(loss, step.captures)  # loss is a float; captures == 1
```

`step.step(*inputs)` and `step(*inputs)` both run one iteration and return the
loss as a Python float.

## Semantics

1. **Capture.** The first call builds forward + backward + update as one graph,
   assigns stable slots, compiles it, and runs it.
2. **Replay.** Later calls with the same input shapes and dtypes rebind the input
   buffers and replay the program. Parameters are updated in place, so their
   node and buffer identity stays stable.
3. **Recapture once.** If an input shape or dtype changes, the step attempts one
   recapture.
4. **Fallback.** If capture is unsupported, or the shape changes again, the step
   falls back to the normal `loss.backward()` / `optimizer.step()` loop.

## Requirements and caveats

- The loss must be a scalar (`shape == ()`).
- Inputs must be leaf `Tensor`s.
- Every optimizer parameter must receive a gradient; otherwise capture fails or
  falls back.
- Active `trace()` contexts are rejected with `RuntimeError` during
  construction, capture, and replay in v1.
- The normal loop is unchanged; `CompiledStep` is opt-in.
- `materialize_grads=False` (default) means `.grad` is not populated by the
  captured step, because the update already runs inside the program.
- With `materialize_grads=True`, `.grad` is a **post-step** snapshot: the
  in-graph update has already run. Use the normal path if you need pre-update
  gradients for clipping, or use `grad_transform`.
- The first call is slower because it compiles new kernels; replay is warm.
- `step.captures` counts captures.
