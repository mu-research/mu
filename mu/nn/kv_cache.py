"""Pluggable KV-cache protocol and standard fixed-capacity implementation."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from mu.tensor import Tensor

__all__ = ["KVCache", "StandardKVCache", "make_kv_cache"]


@runtime_checkable
class KVCache(Protocol):
    @property
    def seq_len(self) -> int: ...

    @property
    def max_seq_len(self) -> int: ...

    @property
    def batch_size(self) -> int: ...

    def update(
        self,
        layer_idx: int,
        k: Tensor,
        v: Tensor,
        *,
        pos: Any = None,
    ) -> tuple[Tensor, Tensor]:
        """Write `(B,H_kv,T,D)` at `pos` and return active `(K,V)` views."""
        ...

    def advance(self, n: int) -> None: ...

    def reset(self) -> None: ...


class StandardKVCache:
    """Fixed-capacity per-layer K/V state buffers in one backend."""

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        *,
        dtype: Any = None,
        backend: str = "c",
    ) -> None:
        for name, value in (
            ("num_layers", num_layers),
            ("batch_size", batch_size),
            ("num_kv_heads", num_kv_heads),
            ("head_dim", head_dim),
            ("max_seq_len", max_seq_len),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        if dtype is not None and not (
            getattr(dtype, "kind", None) == "float"
            and getattr(dtype, "bits", None) == 32
        ):
            raise ValueError(f"StandardKVCache needs float32 dtype, got {dtype!r}")
        self.num_layers = num_layers
        self._batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self._max_seq_len = max_seq_len
        self.backend = backend
        shape = (batch_size, num_kv_heads, max_seq_len, head_dim)
        self._states: list[tuple[Tensor, Tensor]] = []
        for _ in range(num_layers):
            k_state = Tensor.zeros(*shape, dtype=dtype, backend=backend)
            v_state = Tensor.zeros(*shape, dtype=dtype, backend=backend)
            self._states.append((k_state, v_state))
        self.dtype = self._states[0][0].dtype
        self._seq_len = 0

    @property
    def seq_len(self) -> int:
        return self._seq_len

    @property
    def max_seq_len(self) -> int:
        return self._max_seq_len

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def update(
        self,
        layer_idx: int,
        k: Tensor,
        v: Tensor,
        *,
        pos: Any = None,
    ) -> tuple[Tensor, Tensor]:
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int):
            raise TypeError(f"layer_idx must be an int, got {layer_idx!r}")
        if not 0 <= layer_idx < self.num_layers:
            raise ValueError(
                f"layer_idx {layer_idx} out of range for {self.num_layers} layers"
            )
        for name, tensor in (("k", k), ("v", v)):
            if not isinstance(tensor, Tensor):
                raise TypeError(
                    f"cache update {name} must be a Tensor, got {type(tensor).__name__}"
                )
            if len(tensor.shape) != 4:
                raise ValueError(
                    f"cache update {name} needs (B,H_kv,T,D), got {tensor.shape}"
                )
            if (
                tensor.shape[0] != self._batch_size
                or tensor.shape[1] != self.num_kv_heads
                or tensor.shape[3] != self.head_dim
            ):
                raise ValueError(
                    f"cache update {name} shape {tensor.shape} does not match "
                    f"({self._batch_size}, {self.num_kv_heads}, T, {self.head_dim})"
                )
            if tensor.dtype is not self.dtype:
                raise TypeError(
                    f"cache update {name} dtype {tensor.dtype} != {self.dtype}"
                )
        start = self._seq_len if pos is None else pos
        state_k, state_v = self._states[layer_idx]
        k_written = state_k.slice_write(k, 2, start)
        v_written = state_v.slice_write(v, 2, start)
        active_len = start + k.shape[2]
        return (
            k_written.narrow(2, 0, active_len),
            v_written.narrow(2, 0, active_len),
        )

    def advance(self, n: int) -> None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError(f"advance needs a non-negative int, got {n!r}")
        if self._seq_len + n > self._max_seq_len:
            raise ValueError(
                f"cache length {self._seq_len + n} exceeds max_seq_len "
                f"{self._max_seq_len}"
            )
        self._seq_len += n

    def reset(self) -> None:
        self._seq_len = 0


def make_kv_cache(mode: str = "standard", **kwargs: Any) -> KVCache:
    if mode == "standard":
        return StandardKVCache(**kwargs)
    raise ValueError(f"unknown KV-cache mode {mode!r} (supported: 'standard')")
