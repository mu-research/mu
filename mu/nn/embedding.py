"""Token embedding: integer ids to dense vectors via gather or one-hot matmul."""

import random

from mu.nn.module import Module, _check_module_dtype
from mu.nn.parameter import Parameter
from mu.tensor import DType, Tensor, dtypes, is_grad_enabled


class Embedding(Module):
    """Lookup table mapping integer token ids to dense vectors.

    Inference (or a frozen weight) uses `Op.GATHER`/`Tensor.gather`, reading
    only `N * D` values. Training with `requires_grad` weights keeps the
    differentiable one-hot `EQ + MATMUL` composition until `SCATTER_ADD` lands.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        backend: str = "c",
        dtype: DType = dtypes.float32,
    ) -> None:
        super().__init__()
        _check_module_dtype(dtype, "Embedding")
        self.dtype = dtype
        if num_embeddings <= 0 or embedding_dim <= 0:
            raise ValueError(
                f"Embedding needs positive sizes, got {(num_embeddings, embedding_dim)}"
            )
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        weight = [
            [random.gauss(0.0, 1.0) * 0.02 for _ in range(embedding_dim)]
            for _ in range(num_embeddings)
        ]
        if backend != "c" or dtype is not dtypes.float32:
            cpu_weight = Tensor(weight, dtype=dtype)
            owned = Tensor.zeros(
                num_embeddings,
                embedding_dim,
                dtype=dtype,
                requires_grad=True,
                backend=backend,
            )
            owned.copy_(cpu_weight)
            self.weight = Parameter(owned)
        else:
            self.weight = Parameter(weight)

    def forward(self, ids: Tensor) -> Tensor:
        """Embed integer ids `(...)` into `(..., embedding_dim)`."""
        if not isinstance(ids, Tensor):
            raise TypeError(
                f"Embedding needs a Tensor of ids, got {type(ids).__name__}"
            )
        if ids.dtype.kind != "int":
            raise TypeError(f"Embedding needs integer ids, got {ids.dtype}")
        if not is_grad_enabled() or not self.weight.requires_grad:
            return self.weight.gather(ids, dim=0)
        flat = ids.data
        if flat and (min(flat) < 0 or max(flat) >= self.num_embeddings):
            raise ValueError(
                f"Embedding id out of [0, {self.num_embeddings}): "
                f"min {min(flat)}, max {max(flat)}"
            )
        n = 1
        for d in ids.shape:
            n *= d
        vocab = Tensor(list(range(self.num_embeddings)))
        onehot = ids.reshape(n, 1).eq(vocab.reshape(1, self.num_embeddings))
        return onehot.matmul(self.weight).reshape(*ids.shape, self.embedding_dim)
