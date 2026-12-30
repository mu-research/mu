# LLM inference and checkpoints

`mu` includes a zero-dependency safetensors reader, Hugging Face config
mapping, decoder loading, KV-cache inference, and 4-bit affine quantization
support.

## `mu.io` — safetensors

```python
from mu.io import (
    MAX_HEADER_BYTES,
    SafeTensorsReader,
    TensorMeta,
    load_safetensors,
    read_safetensors_header,
    read_safetensors_index,
)
```

`TensorMeta(name, dtype, shape, data_offsets)` describes one tensor header
entry. Supported wire dtypes are `F32`, `F16`, `BF16`, and `U32` (uint32).
`itemsize`, `numel`, and `nbytes` are derived properties.

- `read_safetensors_header(path)` validates the header without reading tensor
  bytes and returns `(metadata, headers)`.
- `read_safetensors_index(path)` validates a sharded
  `model.safetensors.index.json` and returns a `tensor_name -> shard_path`
  mapping.
- `load_safetensors(path, *, target_dtype=dtypes.float32)` materializes all
  tensors as CPU `Buffer`s.

`SafeTensorsReader` is a context manager over a read-only memory map:

```python
with SafeTensorsReader(path, target_dtype=dtypes.bfloat16) as reader:
    meta = reader.headers["layers.0.self_attn.q_proj.weight"]
    weight = reader.read_tensor("layers.0.self_attn.q_proj.weight")
    raw = reader.read_tensor(
        "layers.0.self_attn.q_proj.weight", target_dtype=dtypes.uint32
    )
```

### Dtype conversion

`target_dtype` defaults to the reader's `target_dtype` and can be overridden
per `read_tensor` call:

- `None` preserves each tensor's native stored dtype.
- `F32`/`F16`/`BF16` can be converted among `float32`, `float16`, and
  `bfloat16`.
- `U32` tensors can be read as `dtypes.uint32` or native (`None`); converting
  between float dtypes and `U32` raises `ValueError`.

The reader validates headers, offsets, alignment, overlaps, and byte lengths
before reading and returns a copy valid after the context exits.

## `mu.llm` — configs and checkpoint loading

```python
from mu.llm import (
    decoder_config_from_hf,
    llama_3_2_1b_config,
    load_hf_decoder,
    qwen3_1_7b_config,
)
```

- `decoder_config_from_hf(data, *, qk_norm=False, allow_rope_scaling=False)`
  maps a Hugging Face `config.json` mapping to a `DecoderConfig`. It requires
  `vocab_size`, `hidden_size`, `num_hidden_layers`, `num_attention_heads`,
  `num_key_value_heads`, `intermediate_size`, `max_position_embeddings`,
  `rms_norm_eps`, and `rope_theta`; `head_dim` is derived when absent.
- `qwen3_1_7b_config()` and `llama_3_2_1b_config()` return verified dense
  decoder presets. Llama-3.2 RoPE scaling requires
  `allow_rope_scaling=True` and currently uses unscaled standard RoPE.
- `load_hf_decoder(model, path)` loads a single-file safetensors checkpoint or
  a sharded checkpoint/index into a `DecoderLM` and returns the model.

### Checkpoint modes

**Floating-point checkpoints (all models):** Pass 1 validates keys, dtypes,
and shapes before mutating the model. Pass 2 streams one tensor at a time,
converting stored `F32`/`F16`/`BF16` to `model.dtype` and transposing block
projection weights to match `Linear`'s `(in_features, out_features)` layout.
Tied checkpoints may include an `lm_head.weight` alias; it is validated and
skipped.

**Pre-quantized MLX checkpoints (Mode A, `model.quant_group_size` set):** the
seven block projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`,
`up_proj`, `down_proj`) in each layer must provide:

- `.weight`: `U32` of shape `(out_features, in_features // 8)` — read raw with
  zero transpose;
- `.scales` and `.biases`: floating-point of shape
  `(out_features, in_features // group_size)`.

Quantized `embed_tokens` checkpoints raise `NotImplementedError`. Missing,
partial, wrong-shape, wrong-dtype, or unexpected bias tensors raise
`ValueError` before mutation. Float tensors (embeddings, norms, `lm_head`,
optional biases) convert to `model.dtype`.

**Unquantized floating-point checkpoints on-load (Mode B):** when
`model.quant_group_size` is set and the checkpoint is floating-point, Pass 1
validates block projection weights as floating-point
`(out_features, in_features)` tensors. Pass 2 reads each block weight as
`float32`, quantizes one tensor at a time with
`quantize_affine_4bit(..., scale_dtype=model.dtype)`, and writes the packed
`weight`/`scales`/`biases` into the model's `QuantizedLinear` buffers.

## End-to-end inference example

```python
import json
from pathlib import Path

from mu import CompiledDecode, Tensor, inference_mode
from mu.dtype import dtypes
from mu.llm import decoder_config_from_hf, load_hf_decoder
from mu.nn import DecoderLM, make_kv_cache

config = decoder_config_from_hf(
    json.loads(Path("config.json").read_text()),
    qk_norm=True,  # for Qwen3 checkpoints
)
model = DecoderLM(
    config,
    dtype=dtypes.bfloat16,
    backend="c",
    quant_group_size=64,
)
load_hf_decoder(model, "model.safetensors")

cache = make_kv_cache(
    "q8",
    num_layers=config.num_layers,
    batch_size=1,
    num_kv_heads=config.num_kv_heads,
    head_dim=config.head_dim,
    max_seq_len=config.max_seq_len,
    group_size=64,
    dtype=dtypes.bfloat16,
    backend="c",
)
prompt = [3, 7, 11, 2]

with inference_mode():
    prefill = model(Tensor([prompt], dtype=dtypes.int32), cache=cache, pos=0)
    prefill.realize()

    decode = CompiledDecode(model, cache, batch_size=1, backend="c")
    logits = decode.step(Tensor([[9]], dtype=dtypes.int32))
    scores = logits.tolist()[0][0]
    next_token = max(range(config.vocab_size), key=scores.__getitem__)
```

`CompiledDecode` compiles a symbolic single-token decode program once and
reuses it for later steps; see [CompiledDecode](compiled-decode.md). For
`DecoderLM` and cache APIs, see [`mu.nn`](nn.md).

## Notes and current limits

- `load_hf_decoder` loads weights only; it does not load tokenizers or
  generation loops.
- Quantized embeddings and quantized `lm_head` are not supported.
- `DecoderConfig` currently requires `attention_bias=False` and
  `mlp_bias=False`.
- Checkpoints are read with little-endian host assumptions; `load_hf_decoder`
  explicitly rejects non-little-endian hosts before mutating the model.
- See [Limitations](../limitations.md) for the broader supported surface.
