"""Pluggable KV-cache protocol and standard fixed-capacity implementation."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from mu.nn.module import _check_module_dtype
from mu.tensor import DType, Tensor, dtypes

__all__ = ["KVCache", "StandardKVCache", "QuantizedKVCache", "make_kv_cache"]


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


def _validate_update_inputs(cache, layer_idx, k, v) -> None:
    if isinstance(layer_idx, bool) or not isinstance(layer_idx, int):
        raise TypeError(f"layer_idx must be an int, got {layer_idx!r}")
    if not 0 <= layer_idx < cache.num_layers:
        raise ValueError(
            f"layer_idx {layer_idx} out of range for {cache.num_layers} layers"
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
            tensor.shape[0] != cache._batch_size
            or tensor.shape[1] != cache.num_kv_heads
            or tensor.shape[3] != cache.head_dim
        ):
            raise ValueError(
                f"cache update {name} shape {tensor.shape} does not match "
                f"({cache._batch_size}, {cache.num_kv_heads}, T, {cache.head_dim})"
            )
        if tensor.dtype is not cache.dtype:
            raise TypeError(
                f"cache update {name} dtype {tensor.dtype} != {cache.dtype}"
            )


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
        dtype: DType = dtypes.float32,
        backend: str = "c",
    ) -> None:
        _check_module_dtype(dtype, "StandardKVCache")
        for name, value in (
            ("num_layers", num_layers),
            ("batch_size", batch_size),
            ("num_kv_heads", num_kv_heads),
            ("head_dim", head_dim),
            ("max_seq_len", max_seq_len),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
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

    @property
    def state_nbytes(self) -> int:
        return sum(
            tensor.buffer.nbytes
            for pair in self._states
            for tensor in pair
            if tensor.buffer is not None
        )

    def update(
        self,
        layer_idx: int,
        k: Tensor,
        v: Tensor,
        *,
        pos: Any = None,
    ) -> tuple[Tensor, Tensor]:
        _validate_update_inputs(self, layer_idx, k, v)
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


class QuantizedKVCache:
    """Fixed-capacity per-layer unsigned 8-bit affine K/V state cache.

    Each `(B, H_kv, max_seq_len, D)` K/V tensor is stored as 5-D `uint8`
    quantized values plus 4-D per-group `scales` and `biases` in `self.dtype`.
    """

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        *,
        group_size: int = 64,
        dtype: DType = dtypes.float16,
        backend: str = "c",
    ) -> None:
        _check_module_dtype(dtype, "QuantizedKVCache")
        for name, value in (
            ("num_layers", num_layers),
            ("batch_size", batch_size),
            ("num_kv_heads", num_kv_heads),
            ("head_dim", head_dim),
            ("max_seq_len", max_seq_len),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        if (
            isinstance(group_size, bool)
            or not isinstance(group_size, int)
            or group_size <= 0
        ):
            raise ValueError(f"group_size must be a positive int, got {group_size!r}")
        if head_dim % group_size:
            raise ValueError(
                f"head_dim {head_dim} must be divisible by group_size {group_size}"
            )
        self.num_layers = num_layers
        self._batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self._max_seq_len = max_seq_len
        self.group_size = group_size
        self.n_groups = head_dim // group_size
        self.dtype = dtype
        self.backend = backend
        q_shape = (batch_size, num_kv_heads, max_seq_len, self.n_groups, group_size)
        stats_shape = (batch_size, num_kv_heads, max_seq_len, self.n_groups)
        self._k_q = tuple(
            Tensor.zeros(*q_shape, dtype=dtypes.uint8, backend=backend)
            for _ in range(num_layers)
        )
        self._v_q = tuple(
            Tensor.zeros(*q_shape, dtype=dtypes.uint8, backend=backend)
            for _ in range(num_layers)
        )
        self._k_scales = tuple(
            Tensor.zeros(*stats_shape, dtype=dtype, backend=backend)
            for _ in range(num_layers)
        )
        self._v_scales = tuple(
            Tensor.zeros(*stats_shape, dtype=dtype, backend=backend)
            for _ in range(num_layers)
        )
        self._k_biases = tuple(
            Tensor.zeros(*stats_shape, dtype=dtype, backend=backend)
            for _ in range(num_layers)
        )
        self._v_biases = tuple(
            Tensor.zeros(*stats_shape, dtype=dtype, backend=backend)
            for _ in range(num_layers)
        )
        self._seq_len = 0

    @property
    def k_q(self) -> tuple[Tensor, ...]:
        return self._k_q

    @property
    def v_q(self) -> tuple[Tensor, ...]:
        return self._v_q

    @property
    def k_scales(self) -> tuple[Tensor, ...]:
        return self._k_scales

    @property
    def v_scales(self) -> tuple[Tensor, ...]:
        return self._v_scales

    @property
    def k_biases(self) -> tuple[Tensor, ...]:
        return self._k_biases

    @property
    def v_biases(self) -> tuple[Tensor, ...]:
        return self._v_biases

    @property
    def seq_len(self) -> int:
        return self._seq_len

    @property
    def max_seq_len(self) -> int:
        return self._max_seq_len

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def state_nbytes(self) -> int:
        return sum(
            tensor.buffer.nbytes
            for group in (
                self._k_q,
                self._v_q,
                self._k_scales,
                self._v_scales,
                self._k_biases,
                self._v_biases,
            )
            for tensor in group
            if tensor.buffer is not None
        )

    def _quantize(self, x: Tensor):
        b, h, t, _d = x.shape
        n_groups = self.n_groups
        g = self.group_size
        xg = x.cast(dtypes.float32).reshape(b, h, t, n_groups, g)
        x_max = xg.max(dim=4)
        x_min = 0.0 - (0.0 - xg).max(dim=4)
        scale32 = (x_max - x_min) / 255.0
        scale32_b = scale32.unsqueeze(4).expand(b, h, t, n_groups, g)
        x_min_b = x_min.unsqueeze(4).expand(b, h, t, n_groups, g)
        q_g = ((xg - x_min_b) / (scale32_b + 1e-30)).cast(dtypes.uint8)
        scale = scale32.cast(self.dtype)
        bias = x_min.cast(self.dtype)
        return q_g, scale, bias

    def _dequantize(
        self,
        q_active: Tensor,
        s_active: Tensor,
        b_active: Tensor,
        active_len,
        b,
        h,
    ) -> Tensor:
        n_groups = self.n_groups
        g = self.group_size
        s_g = (
            s_active.cast(dtypes.float32)
            .unsqueeze(4)
            .expand(b, h, active_len, n_groups, g)
        )
        b_g = (
            b_active.cast(dtypes.float32)
            .unsqueeze(4)
            .expand(b, h, active_len, n_groups, g)
        )
        deq = (q_active.cast(dtypes.float32) * s_g + b_g).cast(self.dtype)
        return deq.reshape(b, h, active_len, self.head_dim)

    def update(
        self,
        layer_idx: int,
        k: Tensor,
        v: Tensor,
        *,
        pos: Any = None,
    ) -> tuple[Tensor, Tensor]:
        _validate_update_inputs(self, layer_idx, k, v)
        start_pos = self._seq_len if pos is None else pos
        b, h, t, d = k.shape
        active_len = start_pos + t
        k_q_g, k_s, k_b = self._quantize(k)
        v_q_g, v_s, v_b = self._quantize(v)
        k_q_w = self._k_q[layer_idx].slice_write(k_q_g, 2, start_pos)
        k_s_w = self._k_scales[layer_idx].slice_write(k_s, 2, start_pos)
        k_b_w = self._k_biases[layer_idx].slice_write(k_b, 2, start_pos)
        v_q_w = self._v_q[layer_idx].slice_write(v_q_g, 2, start_pos)
        v_s_w = self._v_scales[layer_idx].slice_write(v_s, 2, start_pos)
        v_b_w = self._v_biases[layer_idx].slice_write(v_b, 2, start_pos)
        k_q_active = k_q_w.narrow(2, 0, active_len)
        k_s_active = k_s_w.narrow(2, 0, active_len)
        k_b_active = k_b_w.narrow(2, 0, active_len)
        v_q_active = v_q_w.narrow(2, 0, active_len)
        v_s_active = v_s_w.narrow(2, 0, active_len)
        v_b_active = v_b_w.narrow(2, 0, active_len)
        k_out = self._dequantize(k_q_active, k_s_active, k_b_active, active_len, b, h)
        v_out = self._dequantize(v_q_active, v_s_active, v_b_active, active_len, b, h)
        return k_out, v_out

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
    if mode == "q8":
        return QuantizedKVCache(**kwargs)
    raise ValueError(f"unknown KV-cache mode {mode!r} (supported: 'standard', 'q8')")
