"""Whole-step capture: compile one training iteration, then replay it.

`CompiledStep` builds forward + loss + backward + optimizer update as one
graph, captures it through `Executor.capture` (slot plan + `run_into`), and
replays it on later calls with rebound parameter/data buffers. The update is
applied by copying the captured update slots into the parameter buffers, so
node/buffer identity stays stable.

Opt-in: the normal `loss.backward()` / `optimizer.step()` loop is unchanged.
`grad_transform(grads)` runs inside the captured graph, before the update, for
clipping/scaling. Gradients are not materialized on `.grad` by default (the
update is already in the program). `materialize_grads=True` keeps a stable
snapshot of each gradient in `.grad`, but this is post-step introspection: the
in-graph update has already run, so use the normal path (or a future pre-update
hook) for clipping. Loss must be a scalar; inputs must be leaf Tensors. Any
unsupported graph falls back to the normal loop; `backend="interp"` uses the
normal loop too.
"""

from typing import Any

from mu.executor import Executor, UnsupportedKernel
from mu.scheduler import Scheduler
from mu.storage import Buffer
from mu.stitch import Node, Op, Stitch
from mu.stitch import FAMILY
from mu.tensor.autograd import grad_expressions
from mu.tensor.core import Tensor


def _wrap(buffer, shape, dtype):
    """A Tensor over an existing buffer (no copy), for in-place updates."""
    node = Node(op=Op.INPUT, inputs=[], shape=shape, dtype=dtype, value=buffer)
    return Tensor(node=node, shape=shape, dtype=dtype, buffer=buffer)


def _refuse_active_trace():
    from mu.trace import active_trace

    if active_trace() is not None:
        raise RuntimeError("CompiledStep does not support trace contexts yet")


class CompiledStep:
    """Capture and replay one whole training iteration."""

    def __init__(
        self,
        loss_fn,
        optimizer,
        backend="c",
        materialize_grads=False,
        grad_transform=None,
    ):
        _refuse_active_trace()
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.backend = backend
        self.materialize_grads = materialize_grads
        self.grad_transform = grad_transform
        self.program: Any = None
        self._fallback = False
        self._data_nodes: tuple = ()
        self._loss_node: Any = None
        self._update_nodes: tuple = ()
        self._grad_nodes: tuple = ()
        self.captures = 0

    def __call__(self, *inputs):
        return self.step(*inputs)

    def step(self, *inputs):
        """Run one iteration, returning the loss as a float."""
        _refuse_active_trace()
        if self._fallback or self.backend != "c":
            return self._normal_step(inputs)
        if self.program is None:
            try:
                return self._capture(inputs)
            except (UnsupportedKernel, KeyError, TypeError, ValueError):
                self._fallback = True
                return self._normal_step(inputs)
        try:
            return self._replay(inputs)
        except ValueError:
            # Input shape/dtype changed: re-capture once, else fall back.
            if self.captures >= 1:
                self._fallback = True
                return self._normal_step(inputs)
            return self._capture(inputs)

    # -- capture / replay -------------------------------------------------

    def _capture(self, inputs):
        _refuse_active_trace()
        params = self.optimizer.params
        loss = self.loss_fn(*inputs)
        if loss.shape != ():
            raise ValueError(f"CompiledStep needs a scalar loss, got {loss.shape}")
        data_nodes = []
        for tensor in inputs:
            if tensor.node.op is not Op.INPUT:
                raise ValueError("CompiledStep inputs must be leaf Tensors")
            data_nodes.append(tensor.node)
        grads = grad_expressions(
            loss, targets=[p.node for p in params], accumulate=False
        )
        if len(grads) != len(params):
            raise ValueError("some parameters did not receive gradients")
        ordered = self._transform_grads([grads[p.node] for p in params])
        updates = [p - self.optimizer.lr * g for p, g in zip(params, ordered)]
        grad_nodes = ()
        if self.materialize_grads:
            # Grad values must be contiguous terminals. Views get an explicit
            # zero-add copy; other grads are already contiguous, and the
            # scheduler's `keep` boundary ends their producer group without
            # adding a copy kernel.
            nodes: list = []
            for grad in ordered:
                if FAMILY.get(grad.node.op) == "view":
                    grad = grad + Tensor.zeros((), dtype=grad.dtype)
                nodes.append(grad.node)
            grad_nodes = tuple(nodes)
        roots = [loss.node] + [u.node for u in updates] + list(grad_nodes)
        stitch = Stitch(roots)
        candidates = Scheduler(stitch, backend=self.backend).schedule(keep=grad_nodes)
        program = Executor(stitch).capture(candidates, keep=grad_nodes)
        for node in data_nodes:
            if node not in program.input_slots:
                raise ValueError("input was not captured as a program binding")
        self.program = program
        self._data_nodes = tuple(data_nodes)
        self._loss_node = loss.node
        self._update_nodes = tuple(u.node for u in updates)
        self._grad_nodes = grad_nodes
        self.captures += 1
        return self._replay(inputs)

    def _transform_grads(self, grads):
        """Apply the optional in-graph gradient transform with validation."""
        if self.grad_transform is None:
            return list(grads)
        transformed = list(self.grad_transform(list(grads)))
        if len(transformed) != len(grads):
            raise ValueError(
                f"grad_transform returned {len(transformed)} grads for {len(grads)} params"
            )
        for param, grad in zip(self.optimizer.params, transformed):
            if not isinstance(grad, Tensor):
                raise TypeError(
                    f"grad_transform must return Tensors, got {type(grad).__name__}"
                )
            if grad.shape != param.shape or grad.dtype is not param.dtype:
                raise ValueError(
                    f"grad_transform shape/dtype mismatch for a parameter: "
                    f"{grad.shape}/{grad.dtype} vs {param.shape}/{param.dtype}"
                )
        return transformed

    def _replay(self, inputs):
        if len(inputs) != len(self._data_nodes):
            raise ValueError(
                f"CompiledStep expects {len(self._data_nodes)} inputs, got {len(inputs)}"
            )
        # Scalars such as the seed gradient (`Tensor(1.0)`) are INPUT nodes
        # with a value; bind their constant buffers, then override params/data.
        bindings = {
            slot: node.value
            for node, slot in self.program.input_slots.items()
            if node.value is not None
        }
        for param in self.optimizer.params:
            bindings[self.program.input_slots[param.node]] = param.buffer
        for node, tensor in zip(self._data_nodes, inputs):
            if tensor.shape != node.shape or tensor.dtype is not node.dtype:
                raise ValueError(
                    f"input shape/dtype changed: {tensor.shape}/{tensor.dtype} "
                    f"vs {node.shape}/{node.dtype}"
                )
            bindings[self.program.input_slots[node]] = tensor.buffer
        self.program.replay(bindings)
        # Validate and wrap every update before mutating any parameter, so a
        # failed replay cannot leave a partially updated model.
        pending = []
        for param, update_node in zip(self.optimizer.params, self._update_nodes):
            buffer = self.program.value(update_node)
            need = param.numel() * param.dtype.itemsize
            if buffer.nbytes < need:
                raise ValueError(f"update slot is {buffer.nbytes} bytes, needs {need}")
            pending.append((param, _wrap(buffer.slice(need), param.shape, param.dtype)))
        grad_pending = []
        if self._grad_nodes:
            for param, node in zip(self.optimizer.params, self._grad_nodes):
                source = self.program.value(node)
                need = param.numel() * node.dtype.itemsize
                if source.nbytes < need:
                    raise ValueError(
                        f"grad slot is {source.nbytes} bytes, needs {need}"
                    )
                # Copy out of the workspace: a held `p.grad` reference must
                # keep this step's values instead of changing on the next replay.
                snapshot = Buffer.wrap(bytearray(source.data[:need]), node.dtype)
                grad_pending.append((param, _wrap(snapshot, param.shape, node.dtype)))
        # Every binding was validated and every snapshot copied before any
        # parameter moves. A failure here must not leave a partial update.
        for param, updated in pending:
            param.copy_(updated)
        for param, grad in grad_pending:
            param.grad = grad
        loss = self.program.value(self._loss_node)
        return float(loss.to_list()[0])

    # -- fallback ---------------------------------------------------------

    def _normal_step(self, inputs):
        self.optimizer.zero_grad()
        loss = self.loss_fn(*inputs)
        loss.backward(
            backend=self.backend, targets=[p.node for p in self.optimizer.params]
        )
        if self.grad_transform is not None:
            transformed = self._transform_grads([p.grad for p in self.optimizer.params])
            for param, grad in zip(self.optimizer.params, transformed):
                param.grad = grad
        value = float(loss.item())
        self.optimizer.step()
        return value


__all__ = ["CompiledStep"]
