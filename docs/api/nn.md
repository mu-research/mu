# nn

The `mu.nn` surface is small and built on lazy `Tensor`s. Parameters are
stdlib-initialized (no NumPy at runtime).

```python
from mu.nn import (
    CrossEntropyLoss,
    Embedding,
    GELU,
    Linear,
    LayerNorm,
    MSELoss,
    Module,
    MultiHeadAttention,
    Parameter,
    PositionalEncoding,
    SGD,
    TransformerBlock,
    TransformerLM,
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

- `parameters()` returns all registered tensors, including submodules.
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
Linear(in_features, out_features, bias=True)
```

Computes `x @ weight + bias`.

- `weight.shape == (in_features, out_features)`
- `bias.shape == (out_features,)` when `bias=True`
- Initialization: `N(0, 1) * 0.5 / sqrt(in_features)`, zero bias
- Leading dimensions pass through: `(..., in_features) -> (..., out_features)`

## LayerNorm

```python
LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True)
```

Normalizes over the trailing dimensions given by `normalized_shape`, using the
biased (population) variance and `eps` inside the square root. With
`elementwise_affine=True`, learns a weight initialized to ones and a bias
initialized to zeros.

## GELU

```python
GELU()
```

Elementwise GELU using the tanh approximation:

```text
0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
```

## MultiHeadAttention

```python
MultiHeadAttention(d_model, heads)
module(x)  # unmasked
module(x, mask)  # additive mask, broadcastable to (batch, heads, seq, seq)
```

Self-attention over `(batch, seq, d_model)`.

- `d_model` must be divisible by `heads`.
- Projects Q, K, V and output with `Linear` layers.
- Computes scaled dot-product attention per head and returns
  `(batch, seq, d_model)`.
- With `mask=None` (default) the path is unmasked and byte-identical to the
  old behavior. An upper-triangular `-inf` mask makes it causal.
- There is no residual connection, dropout, or positional encoding inside
  this module. Residuals and normalization are provided by
  `TransformerBlock`.

## TransformerBlock

```python
TransformerBlock(d_model, heads, d_ff)
```

Pre-norm transformer block over `(batch, seq, d_model)`:

```text
h = x + attn(norm1(x))
y = h + ff2(gelu(ff1(norm2(h))))
```

Pass `mask` through to attention for the causal (decoder) form:
`block(x, mask)`. With `mask=None` it is the unmasked encoder form.
`TransformerBlock.forward` accepts keyword-only `prefix="block"`.
`MultiHeadAttention.forward` accepts keyword-only `prefix="attn"`; both
modules emit standard trace taps (`<prefix>.scores`, `.probs`, `.out`, and
block `.resid_pre`, `.mlp.in`, `.mlp.out`, `.resid_post`).

## Embedding

```python
Embedding(num_embeddings, embedding_dim)
```

Token ids `(...)` to dense vectors `(..., embedding_dim)`, via a one-hot
matmul against a learned `(num_embeddings, embedding_dim)` table
(`N(0, 1) * 0.02` init). Integer ids in `[0, num_embeddings)` are required;
out-of-range or non-integer ids raise.

## PositionalEncoding

```python
PositionalEncoding(max_seq, d_model)
```

Adds a learned `(max_seq, d_model)` table’s first `S` rows to inputs of
shape `(..., S, d_model)`. Raises if `S` exceeds `max_seq` or the trailing
dimension mismatches.

## MSELoss

```python
MSELoss()
```

Mean squared error over all elements: `((y - t) * (y - t)).sum() / numel`.
`y` and `t` must have identical shapes.

## CrossEntropyLoss

```python
CrossEntropyLoss()
```

Mean cross-entropy over tokens: `-(onehot * log_softmax(logits)).sum() /
numel`, with a numerically stable max-subtracted log-softmax. Logits
`(..., vocab)` must be float; targets `(...)` must be integer in
`[0, vocab)`. No `ignore_index`, label smoothing, or class weights.

## TransformerLM

```python
TransformerLM(vocab_size, d_model=128, heads=4, d_ff=512, blocks=2, max_seq=128)
```

Tiny decoder-only language model: token `Embedding`, learned positional
encoding, `blocks` causal `TransformerBlock`s, final `LayerNorm`, and an
LM head. `forward(ids)` takes integer `(batch, seq)` and returns next-token
logits `(batch, seq, vocab)`. It emits trace taps `embed`, `block{i}.*`, and
`logits` (see the
[trace & interpretability contract](../trace-interpretability.md)). See
`../../examples/train_tiny_lm.py` for a training loop.

## SGD

```python
SGD(params, lr)
```

Plain stochastic gradient descent: `p <- p - lr * p.grad`, realized in place.

- `lr` must be positive.
- Every parameter must require gradients.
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
