"""Symbolic single-token decode capture and replay."""

from __future__ import annotations


from mu.dim import Var, resolve_shape, strides_for_shape
from mu.dtype import dtypes
from mu.executor import Executor, UnsupportedKernel
from mu.scheduler import Scheduler
from mu.storage import Buffer
from mu.stitch import Op, Stitch
from mu.tensor.core import Tensor, inference_mode
from mu.trace import active_trace


class CompiledDecode:
    """Capture one symbolic `(B, 1)` decode program over a KV cache."""

    def __init__(
        self,
        model,
        cache,
        *,
        batch_size: int,
        backend: str = "c",
    ) -> None:
        if active_trace() is not None:
            raise RuntimeError("CompiledDecode does not support trace contexts yet")
        if backend == "interp":
            raise ValueError("CompiledDecode requires a compiled backend, got 'interp'")
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
        if not (0 <= cache.seq_len < cache.max_seq_len):
            raise ValueError(
                f"cache seq_len {cache.seq_len} must be in [0, {cache.max_seq_len})"
            )
        self.model = model
        self.cache = cache
        self.backend = backend
        self.batch_size = batch_size
        self._ids_dtype = dtypes.int32
        pos = Var("pos", lo=0, hi=cache.max_seq_len - 1)
        self.pos = pos
        ids_placeholder = Tensor.zeros(
            (batch_size, 1), dtype=self._ids_dtype, backend=backend
        )
        with inference_mode():
            logits = model(ids_placeholder, cache=cache, pos=pos)
        self._ids_node = ids_placeholder.node
        self._logits_node = logits.node
        stitch = Stitch(logits.node)
        groups = Scheduler(stitch, backend=backend).schedule()
        executor = Executor(
            stitch,
            backend=backend,
            allow_f32_reduction_accum=True,
        )
        self.program = executor.capture(
            groups,
            sym_env={"pos": cache.seq_len},
        )
        if self._ids_node not in self.program.input_slots:
            raise ValueError("decode ids were not captured as a program binding")
        self._ids_buffer = Tensor.zeros(
            (batch_size, 1), dtype=self._ids_dtype, backend=backend
        )
        self._bindings: dict[int, Buffer] = {}
        for node, slot in self.program.input_slots.items():
            if node is self._ids_node:
                self._bindings[slot] = self._ids_buffer.buffer
            elif isinstance(node.value, Buffer):
                self._bindings[slot] = node.value
            else:
                raise UnsupportedKernel(f"decode input {node!r} has no bindable buffer")
        self.captures = 1

    def step(self, token_ids) -> Tensor:
        if active_trace() is not None:
            raise RuntimeError("CompiledDecode does not support trace contexts yet")
        if not (0 <= self.cache.seq_len < self.cache.max_seq_len):
            raise ValueError(
                f"cache seq_len {self.cache.seq_len} must be in "
                f"[0, {self.cache.max_seq_len})"
            )
        if isinstance(token_ids, Tensor):
            if token_ids.node.op is not Op.INPUT or token_ids.buffer is None:
                raise ValueError("token_ids must be a realized leaf Tensor")
            if tuple(token_ids.shape) != (self.batch_size, 1):
                raise ValueError(
                    f"token_ids shape must be {(self.batch_size, 1)}, "
                    f"got {token_ids.shape}"
                )
            if token_ids.dtype is not self._ids_dtype:
                raise TypeError(
                    f"token_ids dtype must be {self._ids_dtype}, got {token_ids.dtype}"
                )
            src = token_ids.buffer
            if not isinstance(src, Buffer):
                raise ValueError("token_ids must own a contiguous Buffer")
        elif isinstance(token_ids, Buffer):
            src = token_ids
            if src.dtype is not self._ids_dtype:
                raise TypeError(
                    f"token_ids dtype must be {self._ids_dtype}, got {src.dtype}"
                )
            if src.nbytes != self.batch_size * self._ids_dtype.itemsize:
                raise ValueError(
                    f"token_ids buffer must hold {self.batch_size} elements"
                )
        else:
            raise TypeError(
                f"token_ids must be a Tensor or Buffer, got {type(token_ids).__name__}"
            )
        if src.nbytes != self._ids_buffer.buffer.nbytes:
            raise ValueError("token_ids buffer size mismatch")
        values = src.to_list()
        vocab_size = getattr(self.model, "vocab_size", None)
        if isinstance(vocab_size, int):
            for value in values:
                if not 0 <= value < vocab_size:
                    raise ValueError(f"token id {value} outside [0, {vocab_size})")
        self._ids_buffer.buffer.copy_from(src)
        self.program.replay(
            self._bindings,
            sym_env={"pos": self.cache.seq_len},
        )
        self.cache.advance(1)
        buf = self.program.value(self._logits_node)
        shape = buf.shape
        if shape is None:
            shape = resolve_shape(
                tuple(self._logits_node.shape),
                {"pos": self.cache.seq_len - 1},
            )
        strides = buf.strides
        if strides is None:
            strides = strides_for_shape(shape)
        return Tensor(
            node=self._logits_node,
            shape=tuple(shape),
            dtype=self._logits_node.dtype,
            buffer=buf,
            strides=strides,
        )


__all__ = ["CompiledDecode"]
