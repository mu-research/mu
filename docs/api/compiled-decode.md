# CompiledDecode

`CompiledDecode` captures a symbolic single-token decode step over a KV cache
into one replayable `Program`. It is intended for repeated next-token steps
after a prompt prefill.

```python
from mu import CompiledDecode
```

## Signature

```python
CompiledDecode(model, cache, *, batch_size: int, backend="c")
```

- `model(ids, cache=cache, pos=pos)` must accept int32 ids `(B, 1)`, a cache
  implementing the `KVCache` protocol (`StandardKVCache` or
  `QuantizedKVCache`), and a symbolic position `pos` (`mu.dim.Var`).
- `cache.seq_len` must be in `[0, cache.max_seq_len)` at construction time.
- `batch_size` must be a positive int.
- `backend` must be a compiled backend (`"c"` or `"metal"`); `"interp"` raises
  `ValueError`.
- Trace contexts are not supported: construction and `step` raise
  `RuntimeError` inside an active `trace()` context.

## Example

```python
from mu import CompiledDecode, Tensor, inference_mode
from mu.nn import DecoderConfig, DecoderLM, StandardKVCache, dtypes

cfg = DecoderConfig(
    vocab_size=64,
    d_model=32,
    num_layers=2,
    num_heads=4,
    num_kv_heads=2,
    head_dim=8,
    d_ff=64,
    max_seq_len=32,
    norm_eps=1e-5,
    rope_theta=10000.0,
)
model = DecoderLM(cfg)
cache = StandardKVCache(
    cfg.num_layers,
    1,
    cfg.num_kv_heads,
    cfg.head_dim,
    cfg.max_seq_len,
    dtype=dtypes.float32,
    backend="c",
)

with inference_mode():
    prefill = model(Tensor([[1, 2, 3, 4]], dtype=dtypes.int32), cache=cache, pos=0)
    prefill.realize(backend="c")

    decode = CompiledDecode(model, cache, batch_size=1, backend="c")
    logits = decode.step(Tensor([[5]], dtype=dtypes.int32))
```

## Semantics

- Construction builds the model forward graph with a symbolic
  `pos = Var("pos", lo=0, hi=cache.max_seq_len - 1)` and captures it with
  `Executor.capture`.
- Bindings include the token-id input buffer and all state/cache input buffers
  created by the cache.
- `step(token_ids)` accepts a realized leaf `Tensor` of shape `(batch_size, 1)`
  and dtype int32, or a `Buffer` of the matching size. If the model exposes
  `vocab_size`, token ids are validated before replay.
- The captured program is replayed with `sym_env={"pos": cache.seq_len}`;
  after replay the cache advances by one token (`cache.advance(1)`).
- `step` returns the next-token logits as a `Tensor` of shape
  `(batch_size, 1, vocab_size)` in the model's dtype, backed by the program's
  workspace.
- Invalid token ids, shape/dtype mismatches, an exhausted cache, or unsupported
  graphs raise before dispatch.

The compiled program is reused across steps; no recompilation or workspace
reallocation occurs on steady-state replays for a fixed model and cache.
