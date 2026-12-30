# Changelog

All notable changes to `mu` are documented here. The project is pre-1.0 and
the API may change without a deprecation cycle.

## Unreleased

### Added

- Symbolic shapes, persistent `StandardKVCache`, `CompiledDecode`, and
  compiled symbolic decode on CPU and the optional Metal backend.
- Dense LLM operations: `GATHER`, `RMSNorm`, `RoPE`, `SwiGLU`,
  `GroupedQueryAttention`, and `DecoderConfig` / `DecoderLM`.
- Zero-dependency safetensors reader with `F32`, `F16`, `BF16`, and `U32`
  wire formats, sharded index support, and per-call `target_dtype` overrides.
- Hugging Face decoder config mapping and presets (`Qwen3-1.7B`,
  `Llama-3.2-1B`) plus `load_hf_decoder` for float and pre-quantized MLX
  checkpoints and on-load 4-bit quantization.
- Half-precision runtime support (`float16`, `bfloat16`): dtype lattice,
  weak Python scalars, `Op.CAST`, half tensor storage, C/Metal lowering, and
  half-precision KV-cache/module support.
- 4-bit affine weight quantization: `quantize_affine_4bit`,
  `dequantize_affine_4bit`, `QuantizedLinear`, and fused `Op.QMATMUL` with C
  and Metal lowering.
- `QuantizedKVCache` (`mode="q8"`) with 8-bit unsigned affine K/V state and
  `state_nbytes` reporting on both KV-cache implementations.
- Unsigned storage dtypes (`uint8`, `uint32`), strict `float32 <-> uint8`
  casting, and symbolic trailing reshape support.
- Apple Silicon Metal backend coverage for symbolic decode, half/bfloat16
  buffers, gather, and quantized matmul, with automatic bfloat16 capability
  probing.

### Changed

- Region IR is the single execution IR for composed and fused groups.
- Fused attention and LayerNorm regions run through the region route.
- Legacy Kernel lowering and second backend surface removed.
- Fused regions participate in replay caching and compile sessions.
- Empty-output regions compile instead of falling back to the interpreter.
- `Module` layers and KV caches accept `dtype` (`float32`, `float16`,
  `bfloat16`) and `backend` where applicable.
- Added macOS CI, package smoke testing, and contributor documentation.
