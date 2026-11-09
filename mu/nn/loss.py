"""Mean-squared-error and cross-entropy losses over Tensors."""

from mu.nn.module import Module
from mu.tensor import Tensor


class MSELoss(Module):
    """`((y - t) * (y - t)).sum() / numel`, matching the reference workload."""

    def forward(self, y: Tensor, t: Tensor) -> Tensor:
        """Mean of squared elementwise errors."""
        if y.shape != t.shape:
            raise ValueError(
                f"MSELoss needs matching shapes, got {y.shape} vs {t.shape}"
            )
        n = 1
        for dim in y.shape:
            n *= dim
        return ((y - t) * (y - t)).sum() / float(n)


class CrossEntropyLoss(Module):
    """Mean cross-entropy over token predictions.

    Logits `(..., vocab)`, integer targets `(...)`. Uses a numerically stable
    log-softmax (max-subtracted) with one-hot targets, so it composes only
    existing ops. No `ignore_index`, label smoothing, or class weights.
    """

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Mean negative log-likelihood of the target class per token."""
        if not isinstance(logits, Tensor) or not isinstance(targets, Tensor):
            raise TypeError(
                "CrossEntropyLoss needs Tensors, got "
                f"{type(logits).__name__} and {type(targets).__name__}"
            )
        if logits.dtype.kind != "float":
            raise TypeError(f"CrossEntropyLoss needs float logits, got {logits.dtype}")
        if targets.dtype.kind != "int":
            raise TypeError(
                f"CrossEntropyLoss needs integer targets, got {targets.dtype}"
            )
        lead = tuple(logits.shape[:-1]) if len(logits.shape) >= 1 else ()
        if tuple(targets.shape) != lead:
            raise ValueError(
                f"CrossEntropyLoss needs targets {tuple(targets.shape)} to match "
                f"logits batch dims {lead}"
            )
        v = logits.shape[-1]
        if v <= 0:
            raise ValueError(f"CrossEntropyLoss needs a nonempty vocab dim, got {v}")
        n = 1
        for dim in targets.shape:
            n *= dim
        if n == 0:
            raise ValueError("CrossEntropyLoss needs at least one target")
        flat = targets.data
        if min(flat) < 0 or max(flat) >= v:
            raise ValueError(f"CrossEntropyLoss target out of [0, {v})")
        vocab = Tensor(list(range(v)))
        onehot = targets.reshape(*targets.shape, 1).eq(
            vocab.reshape(*([1] * len(lead)), v)
        )
        shifted = logits - logits.max(dim=-1).reshape(*lead, 1).expand(*lead, v)
        log_probs = shifted - shifted.exp().sum(dim=-1).log().reshape(*lead, 1).expand(
            *lead, v
        )
        return -(onehot * log_probs).sum() / float(n)
