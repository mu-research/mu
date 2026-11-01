"""Stochastic gradient descent: `p <- p - lr * p.grad`, realized in place."""

from mu.tensor import Tensor


class SGD:
    """Minimal SGD. `step` bunches all updates through `detach_all` so a
    training step compiles them into one shared library (see Phase 10b).
    Call `zero_grad` (on the model or here) before the next `backward`."""

    def __init__(self, params, lr: float) -> None:
        self.params = list(params)
        if lr <= 0:
            raise ValueError(f"SGD needs a positive lr, got {lr}")
        for i, param in enumerate(self.params):
            if not isinstance(param, Tensor):
                raise TypeError(
                    f"SGD params must be Tensors, got {type(param).__name__}"
                )
            if not param.requires_grad:
                raise ValueError(
                    f"SGD param {i} does not require grad; use nn.Parameter or "
                    "Tensor.requires_grad_()"
                )
        self.lr = float(lr)
        # One shared session per optimizer: all parameter updates plan once and
        # execute as one multi-root graph, reusing compiled artifacts across
        # steps. Without it `detach_all` realizes one update per parameter.
        self._session = Tensor.compile_session()

    def zero_grad(self) -> None:
        """Clear gradients on all params."""
        for param in self.params:
            param.zero_grad()

    def step(self):
        """One SGD update, realized in place; needs backward() first.

        All updates realize as one multi-root graph through a shared compile
        session, then copy into each parameter's existing buffer in place.
        `.grad` survives because nothing is rebound; only `zero_grad()` clears
        it, matching the standard optimizer contract.
        """
        missing = [i for i, p in enumerate(self.params) if p.grad is None]
        if missing:
            raise RuntimeError(
                f"SGD.step needs grads (call backward() first); params {missing} have none"
            )
        updates = [(p - self.lr * p.grad) for p in self.params]
        fresh = Tensor.detach_all(updates, self._session)
        # In-place: parameter node/buffer identity is stable across steps, which
        # step capture needs. `.grad` stays attached because nothing is rebound.
        for param, updated in zip(self.params, fresh):
            param.copy_(updated)
        return self.params
