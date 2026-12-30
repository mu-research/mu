# nn

The `mu.nn` surface is small and built on lazy `Tensor`s. Parameters are
stdlib-initialized (no NumPy at runtime). Layer constructors accept
`backend="c"` (or `"metal"`) and `dtype=dtypes.float32` (or `float16` /
`bfloat16`) where noted.

```python
from mu.nn import (
    CrossEntropyLoss,
    DecoderConfig,
    DecoderLM,
    Embedding,
    GELU,
    GroupedQueryAttention,
    KVCache,
    LayerNorm,
    Linear,
    MSELoss,
    Module,
    MultiHeadAttention,
    Parameter,
    PositionalEncoding,
    QuantizedKVCache,
    QuantizedLinear,
    RMSNorm,
    RoPE,
    SGD,
    SiLU,
    StandardKVCache,
    SwiGLU,
    TransformerBlock,
    TransformerLM,
    dequantize_affine_4bit,
    make_kv_cache,
    quantize_affine_4bit,
    silu,
)
```

## Module

```python
class Module:
    def forward(self, *args, **kwargs): ...
    def __call__(self, *args, **kwargs): ...
    def parameters(self): ...
    def named_parameters(self): ...
    def zero_grad(self): ...
```

Subclass `Module` and implement `forward`. Assigning a `Tensor` or `Module` as
an attribute registers it automatically.

- `parameters()` returns all registered tensors, including submodules and
  plain non-grad buffers such as quantized scales.
- `named_parameters()` returns `(dotted_name, tensor)` pairs.
- `zero_grad()` clears gradients on every parameter.
- Calling the module calls `forward`.

## Parameter

```python
Parameter(data)
```

A `Tensor` with `requires_grad=True`. Accepts nested data, a scalar, or an
existing leaf `Tensor` (whose `requires_grad` is enabled in place).

## Linear

```python
Linear(in_features, out_features, bias=True, *, backend="c", dtype=dtypes.float32)
```

Computes `x @ weight + bias`.

- `weight.shape == (in_features, out_features)`
- `bias.shape == (out_features,)` when `bias=True`
- Initialization: `N(0, 1) * 0.5 / sqrt(in_features)`, zero bias
- Leading dimensions pass through: `(..., in_features) -> (..., out_features)`
- `dtype` may be `float32`, `float16`, or `bfloat16`.

## Normalization

```python
LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True)
RMSNorm(dim, eps=1e-6, *, backend="c", dtype=dtypes.float32)
```

- `LayerNorm` normalizes over trailing dimensions using the biased (population)
  variance and `eps` inside the square root. With `elementwise_affine=True`,
  learns a weight initialized to ones and a bias initialized to zeros.
- `RMSNorm` normalizes the last dimension with `mean(x^2) + eps` and multiplies
  by a learned weight.

## Activations

- `GELU()` — elementwise GELU using the tanh approximation:
  `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
- `SiLU()` / `silu(x)` — elementwise SiLU: `x / (1 + exp(-x))`.

## Embedding

```python
Embedding(num_embeddings, embedding_dim, *, backend="c", dtype=dtypes.float32)
```

Maps integer ids `(...)` to dense vectors `(..., embedding_dim)` using an
`N(0, 1) * 0.02` table.

- Inference or a frozen (`requires_grad=False`) weight uses `Tensor.gather`
  and reads only the selected rows.
- With training gradients enabled, it uses a differentiable one-hot `eq` +
  `matmul` composition.
- Integer ids in `[0, num_embeddings)` are required; out-of-range or
  non-integer ids raise.

## PositionalEncoding and RoPE

```python
PositionalEncoding(max_seq, d_model)
RoPE(head_dim, max_seq_len, theta=10000.0, *, interleaved=False, backend="c")
```

- `PositionalEncoding` holds a learned `(max_seq, d_model)` table and adds the
  first `S` rows to inputs of shape `(..., S, d_model)`, starting at optional
  `pos`.
- `RoPE` applies split-half rotary position embeddings to
  `(..., T, head_dim)` inputs starting at `pos`, using precomputed float32
  `cos`/`sin` tables of shape `(max_seq_len, head_dim // 2)`. Interleaved RoPE
  is not implemented.

## Attention and transformer blocks

```python
MultiHeadAttention(d_model, heads)
TransformerBlock(d_model, heads, d_ff)
```

`MultiHeadAttention` computes scaled dot-product self-attention over
`(batch, seq, d_model)` with `Linear` projections. `module(x)` is unmasked;
`module(x, mask)` accepts an additive mask broadcastable to
`(batch, heads, seq, seq)` (an upper-triangular `-inf` mask makes it causal).
There is no residual connection, dropout, or positional encoding inside it.

`TransformerBlock` is a pre-norm block over `(batch, seq, d_model)`:

```text
h = x + attn(norm1(x))
y = h + ff2(gelu(ff1(norm2(h))))
```

Pass `mask` through to attention for the causal decoder form; `None` gives the
unmasked encoder form. `TransformerBlock.forward` accepts keyword-only
`prefix="block"` and `MultiHeadAttention.forward` accepts `prefix="attn"`;
both emit standard trace taps (`<prefix>.scores`, `.probs`, `.out`, and block
`.resid_pre`, `.mlp.in`, `.mlp.out`, `.resid_post`).

### SwiGLU

```python
SwiGLU(d_model, d_ff, *, bias=False, backend="c", dtype=dtypes.float32, quant_group_size=None)
```

Gated MLP: `down_proj(silu(gate_proj(x)) * up_proj(x))`. When
`quant_group_size` is set, `gate_proj`, `up_proj`, and `down_proj` are
`QuantizedLinear` layers.

### GroupedQueryAttention

```python
GroupedQueryAttention(
    d_model, num_heads, num_kv_heads, head_dim, norm_eps=1e-6, *,
    qk_norm=False, rope=None, attention_bias=False, backend="c",
    dtype=dtypes.float32, quant_group_size=None,
)
```

Grouped-query attention over `(batch, seq, d_model)` with
`num_heads % num_kv_heads == 0`.

- K/V have shape `(batch, num_kv_heads, seq, head_dim)`; cache state is
  expanded to `(batch, num_kv_heads, group_size, L_kv, head_dim)` for the score
  and value matmuls.
- Optional `RMSNorm` on Q/K (`qk_norm`), RoPE (`rope`), and additive `mask`
  are supported.
- `forward(x, mask=None, *, prefix="attn", cache=None, layer_idx=None,
  pos=None)` stores K/V into `cache` when provided and uses K/V active up to
  the current position.
- With `quant_group_size` set, all four projections are `QuantizedLinear`;
  input/output activations stay in `dtype`.

### DecoderConfig and DecoderLM

```python
DecoderConfig(
    vocab_size, d_model, num_layers, num_heads, num_kv_heads, head_dim,
    d_ff, max_seq_len, norm_eps, rope_theta,
    attention_bias=False, mlp_bias=False, tie_word_embeddings=True,
    qk_norm=False, rope_scaling=None, allow_rope_scaling=False,
)
DecoderLM(
    config, *, dtype=dtypes.float32, backend="c", quant_group_size=None,
)
```

`DecoderLM` is a config-driven dense decoder-only transformer matching
Llama/Qwen3 tensor layouts (`RMSNorm`, `GroupedQueryAttention`, `RoPE`,
`SwiGLU`, tied or untied LM head).

- `dtype` may be `float32`, `float16`, or `bfloat16`; `quant_group_size` may
  be `None`, `32`, `64`, or `128` and must divide every block projection's
  input size.
- With `quant_group_size` set, the seven block projections (`q_proj`,
  `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) are
  `QuantizedLinear`; embeddings, norms, and tied/untied `lm_head` stay in
  `model.dtype`.
- `DecoderConfig` currently requires `attention_bias=False` and
  `mlp_bias=False`; non-standard `rope_scaling` raises unless explicitly
  acknowledged with `allow_rope_scaling=True` (still unscaled standard RoPE).
- `state_dict()` / `named_tensors()` return canonical names:
  `embed_tokens.weight`, `layers.{i}.input_layernorm.weight`,
  `layers.{i}.self_attn.{q,k,v,o}_proj.weight` (plus `.scales` and `.biases`
  for quantized projections, and `.bias` when present), optional
  `layers.{i}.self_attn.{q,k}_norm.weight`,
  `layers.{i}.post_attention_layernorm.weight`,
  `layers.{i}.mlp.{gate,up,down}_proj.weight` (plus `.scales`/`.biases` when
  quantized and `.bias` when present), `norm.weight`, and `lm_head.weight`
  when untied.
- `forward(ids, *, cache=None, pos=None)` takes int32 ids `(B, T)` and returns
  logits `(B, T, vocab_size)`. With a cache, positions start at `cache.seq_len`
  unless `pos` is supplied, and `cache.advance(T)` runs when positions are
  concrete.
- `quant_group_size` is a read-only property.

## Losses

```python
MSELoss()
CrossEntropyLoss()
```

- `MSELoss` computes mean squared error over all elements; `y` and `t` must
  have identical shapes.
- `CrossEntropyLoss` computes mean cross-entropy over tokens from logits
  `(..., vocab)` and integer targets `(...)`, using max-subtracted
  log-softmax. No `ignore_index`, label smoothing, or class weights.

## TransformerLM

```python
TransformerLM(vocab_size, d_model=128, heads=4, d_ff=512, blocks=2, max_seq=128)
```

Tiny decoder-only language model for examples and small-scale training: token
`Embedding`, learned `PositionalEncoding`, `blocks` causal
`TransformerBlock`s, final `LayerNorm`, and an LM head. `forward(ids)` takes
integer `(batch, seq)` and returns next-token logits `(batch, seq, vocab)`.
It emits trace taps `embed`, `block{i}.*`, and `logits`. See
[`examples/train_tiny_lm.py`](../../examples/train_tiny_lm.py) for a training
loop.

## KV caches

```python
StandardKVCache(num_layers, batch_size, num_kv_heads, head_dim, max_seq_len,
                *, dtype=dtypes.float32, backend="c")
QuantizedKVCache(num_layers, batch_size, num_kv_heads, head_dim, max_seq_len,
                 *, group_size=64, dtype=dtypes.float16, backend="c")
make_kv_cache(mode="standard", **kwargs)
```

Both implement the `KVCache` protocol (`seq_len`, `max_seq_len`, `batch_size`,
`update(layer_idx, k, v, *, pos=None)`, `advance(n)`, `reset()`). `update`
writes `(B, H_kv, T, D)` K/V at the starting position and returns active
`(K, V)` up to `start + T`; `advance` updates the logical sequence length.

- `StandardKVCache` stores K/V directly in `dtype` with shape
  `(B, H_kv, max_seq_len, head_dim)` per layer.
- `QuantizedKVCache` stores per-layer unsigned 8-bit affine K/V state:
  `k_q`, `v_q` as 5-D `uint8` `(B, H_kv, max_seq_len, n_groups, group_size)`
  and `k_scales`/`v_scales`/`k_biases`/`v_biases` in `dtype` shaped
  `(B, H_kv, max_seq_len, n_groups)`. Their read-only tuple properties expose
  the pinned per-layer buffers. `group_size` must be a positive divisor of
  `head_dim`.
- `state_nbytes` reports total bytes of per-layer cache buffers for both
  classes. At `group_size=64`, 16-bit `QuantizedKVCache` uses 53.125% of
  `StandardKVCache` storage.
- `make_kv_cache("standard", ...)` and `make_kv_cache("q8", ...)` construct
  the two implementations; unknown modes raise `ValueError`.

## Quantization

```python
quantize_affine_4bit(weight, *, group_size=64, scale_dtype=dtypes.bfloat16)
dequantize_affine_4bit(weight_q, scales, biases, *, group_size=64, bits=4)
```

- `quantize_affine_4bit` takes a 2-D CPU `(out_features, in_features)` float
  weight and returns `(weight_q, scales, biases)`:
  `weight_q` is `uint32` `(out_features, in_features // 8)` packing 8
  unsigned 4-bit values LSB-first per word; `scales` and `biases` have shape
  `(out_features, in_features // group_size)` and `scale_dtype`. `group_size`
  must be `32`, `64`, or `128`.
- `dequantize_affine_4bit` is the host-side float32 oracle returning a
  realized CPU `float32` leaf `Tensor` of shape `(out_features, in_features)`.

```python
QuantizedLinear(
    in_features, out_features, *, group_size=64, bits=4, bias=False,
    dtype=dtypes.float32, backend="c",
)
```

Inference-only linear layer backed by packed 4-bit affine weights.

- Validates `bits == 4`, `group_size in (32, 64, 128)`, positive feature sizes,
  divisibility by `group_size`, and `dtype in (float32, float16, bfloat16)`.
- Attributes: `in_features`, `out_features`, `group_size`, `bits`, `dtype`,
  `backend`, and plain non-grad `Tensor`s `weight` `(out, in // 8)` `uint32`,
  `scales`/`biases` `(out, in // G)` in `dtype`, plus optional `bias`.
- `forward(x)` calls `x.qmatmul(...)` and adds `bias` when present.
- `QuantizedLinear.from_linear(linear, *, group_size=64, bits=4)` returns a
  new quantized layer, transposing `linear.weight` `(in, out)` to
  `(out, in)` before quantization and preserving bias and backend. The source
  `Linear` is not mutated.

## SGD

```python
SGD(params, lr)
```

Plain stochastic gradient descent: `p <- p - lr * p.grad`, realized in place.

- `lr` must be positive; every parameter must require gradients.
- `step()` requires gradients; call `backward()` first.
- Updates run as one multi-root graph through a shared compile session, then
  copy into each parameter's existing buffer.
- No momentum, weight decay, or learning-rate schedule.
- `zero_grad()` clears all parameter gradients.

Typical loop:

```python
opt.zero_grad()
loss = loss_fn(model(x), target)
loss.backward()
opt.step()
```
