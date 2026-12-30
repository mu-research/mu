"""Hugging Face safetensors weight mapping for `DecoderLM`."""

from __future__ import annotations

import sys
from contextlib import ExitStack
from pathlib import Path

from mu.io import (
    SafeTensorsReader,
    TensorMeta,
    read_safetensors_header,
    read_safetensors_index,
)
from mu.io.safetensors import _validate_conversion
from mu.nn.decoder import DecoderLM
from mu.nn.module import _check_module_dtype
from mu.nn.quant import quantize_affine_4bit
from mu.tensor import Tensor, dtypes

__all__ = ["load_hf_decoder"]

_PROJECTION_BASES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
_TRANSPOSED_SUFFIXES = frozenset(f"{base}.weight" for base in _PROJECTION_BASES)
_PROJECTION_SCALES_SUFFIXES = frozenset(f"{base}.scales" for base in _PROJECTION_BASES)
_PROJECTION_BIASES_SUFFIXES = frozenset(f"{base}.biases" for base in _PROJECTION_BASES)
_PROJECTION_LINEAR_BIAS_SUFFIXES = frozenset(
    f"{base}.bias" for base in _PROJECTION_BASES
)
_PLAIN_SUFFIXES = frozenset(
    {
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    }
)


def _hf_specs(model: DecoderLM) -> list[tuple[str, str, bool, Tensor]]:
    specs: list[tuple[str, str, bool, Tensor]] = []
    for canonical, param in model.state_dict().items():
        if canonical == "embed_tokens.weight":
            hf_name, transpose = "model.embed_tokens.weight", False
        elif canonical == "norm.weight":
            hf_name, transpose = "model.norm.weight", False
        elif canonical == "lm_head.weight":
            hf_name, transpose = "lm_head.weight", True
        elif canonical.startswith("layers."):
            rest = canonical[len("layers.") :]
            parts = rest.split(".", 1)
            if len(parts) != 2 or not parts[0].isdigit():
                raise ValueError(f"unsupported model tensor {canonical!r}")
            suffix = parts[1]
            if suffix in _TRANSPOSED_SUFFIXES:
                transpose = True
            elif suffix in _PLAIN_SUFFIXES:
                transpose = False
            else:
                raise ValueError(f"unsupported model tensor {canonical!r}")
            hf_name = f"model.layers.{parts[0]}.{suffix}"
        else:
            raise ValueError(f"unsupported model tensor {canonical!r}")
        specs.append((hf_name, canonical, transpose, param))
    return specs


def _quantized_specs(
    model: DecoderLM,
) -> list[tuple[str, str, bool, Tensor, str]]:
    specs: list[tuple[str, str, bool, Tensor, str]] = []
    for canonical, param in model.state_dict().items():
        kind = "float"
        if canonical == "embed_tokens.weight":
            hf_name, transpose = "model.embed_tokens.weight", False
        elif canonical == "norm.weight":
            hf_name, transpose = "model.norm.weight", False
        elif canonical == "lm_head.weight":
            hf_name, transpose = "lm_head.weight", True
        elif canonical.startswith("layers."):
            rest = canonical[len("layers.") :]
            parts = rest.split(".", 1)
            if len(parts) != 2 or not parts[0].isdigit():
                raise ValueError(f"unsupported model tensor {canonical!r}")
            suffix = parts[1]
            hf_name = f"model.layers.{parts[0]}.{suffix}"
            if suffix in _TRANSPOSED_SUFFIXES:
                if param.dtype is dtypes.uint32:
                    kind = "proj_weight_q"
                    transpose = False
                else:
                    transpose = True
            elif suffix in _PROJECTION_SCALES_SUFFIXES:
                kind = "proj_scales"
                transpose = False
            elif suffix in _PROJECTION_BIASES_SUFFIXES:
                kind = "proj_biases"
                transpose = False
            elif suffix in _PROJECTION_LINEAR_BIAS_SUFFIXES:
                transpose = False
            elif suffix in _PLAIN_SUFFIXES:
                transpose = False
            else:
                raise ValueError(f"unsupported model tensor {canonical!r}")
        else:
            raise ValueError(f"unsupported model tensor {canonical!r}")
        specs.append((hf_name, canonical, transpose, param, kind))
    return specs


def _expected_hf_shape(param: Tensor, transpose: bool) -> tuple[int, ...]:
    shape = tuple(param.shape)
    if transpose:
        if len(shape) != 2:
            raise ValueError(f"cannot transpose non-2D parameter shape {shape}")
        return (shape[1], shape[0])
    return shape


def _validate_float_entry(
    hf_name: str,
    meta: TensorMeta,
    param: Tensor,
    transpose: bool,
    target_dtype,
) -> None:
    _validate_conversion(meta.dtype, target_dtype)
    want_shape = _expected_hf_shape(param, transpose)
    if meta.shape != want_shape:
        raise ValueError(
            f"shape mismatch for {hf_name}: checkpoint {meta.shape}, "
            f"model expects {want_shape}"
        )


def _validate_presence(
    file_tensors: dict[str, tuple[Path, TensorMeta]],
    expected: set[str],
    tied_alias: set[str],
) -> None:
    missing = sorted(expected - set(file_tensors))
    if missing:
        raise ValueError(f"missing required checkpoint tensors: {missing}")
    unexpected = sorted(set(file_tensors) - expected - tied_alias)
    if unexpected:
        raise ValueError(f"unexpected checkpoint tensors: {unexpected}")


def _validate_tied_alias(
    model: DecoderLM,
    file_tensors: dict[str, tuple[Path, TensorMeta]],
    tied_alias: set[str],
) -> None:
    if not tied_alias or "lm_head.weight" not in file_tensors:
        return
    _shard, meta = file_tensors["lm_head.weight"]
    _validate_conversion(meta.dtype, model.dtype)
    embed = model.embed_tokens.weight
    if meta.shape != tuple(embed.shape):
        raise ValueError(
            f"shape mismatch for tied lm_head.weight: checkpoint {meta.shape}, "
            f"embedding expects {tuple(embed.shape)}"
        )


def _resolve_checkpoint(path: str | Path) -> tuple[bool, Path | dict[str, Path]]:
    p = Path(path)
    if p.is_dir():
        index_path = p / "model.safetensors.index.json"
        single_path = p / "model.safetensors"
        if index_path.is_file():
            p = index_path
        elif single_path.is_file():
            p = single_path
        else:
            raise ValueError(
                f"directory {p} has no model.safetensors or index.json checkpoint"
            )
    if not p.exists():
        raise FileNotFoundError(p)
    if p.name.endswith(".json"):
        return True, read_safetensors_index(p)
    return False, p


def _collect_file_tensors(
    sharded: bool, target: Path | dict[str, Path]
) -> dict[str, tuple[Path, TensorMeta]]:
    if not sharded:
        assert isinstance(target, Path)
        _metadata, headers = read_safetensors_header(target)
        return {name: (target, meta) for name, meta in headers.items()}
    assert isinstance(target, dict)
    index_map = target
    shard_headers: dict[Path, dict[str, TensorMeta]] = {}
    for shard in sorted(set(index_map.values())):
        _metadata, headers = read_safetensors_header(shard)
        shard_headers[shard] = headers
    file_tensors: dict[str, tuple[Path, TensorMeta]] = {}
    for name, shard in index_map.items():
        headers = shard_headers[shard]
        if name not in headers:
            raise ValueError(
                f"index lists tensor {name!r} in {shard}, but shard header lacks it"
            )
        if name in file_tensors:
            raise ValueError(f"duplicate tensor {name!r} across shards")
        file_tensors[name] = (shard, headers[name])
    for shard, headers in shard_headers.items():
        for name in headers:
            if name not in index_map:
                raise ValueError(
                    f"unexpected tensor {name!r} in shard {shard} not in weight_map"
                )
            if index_map[name] != shard:
                raise ValueError(
                    f"tensor {name!r} in {shard} conflicts with index weight_map"
                )
    return file_tensors


def _write_param(param: Tensor, src, transpose: bool) -> None:
    if sys.byteorder != "little":
        raise RuntimeError("load_hf_decoder requires a little-endian host")
    buffer = param.buffer
    if buffer is None:
        raise ValueError("model parameter has no realized buffer")
    if src.dtype is not param.dtype:
        raise TypeError(
            f"checkpoint buffer dtype {src.dtype} != parameter dtype {param.dtype}"
        )
    if not transpose:
        buffer.copy_from(src)
        return
    in_f, out_f = tuple(param.shape)
    itemsize = param.dtype.itemsize
    if itemsize not in (2, 4):
        raise ValueError(
            f"cannot transpose {param.dtype} weights of itemsize {itemsize}"
        )
    if src.nbytes != in_f * out_f * itemsize:
        raise ValueError(
            f"transpose source has {src.nbytes} bytes, expected "
            f"{in_f * out_f * itemsize}"
        )
    raw = memoryview(src.data).cast("B")
    words = raw.cast("H" if itemsize == 2 else "I")
    out = bytearray(in_f * out_f * itemsize)
    dest = memoryview(out).cast("H" if itemsize == 2 else "I")
    for j in range(in_f):
        row = j * out_f
        for i in range(out_f):
            dest[row + i] = words[i * in_f + j]
    tensor = Tensor.from_bytes(bytes(out), tuple(param.shape), param.dtype)
    param.copy_(tensor)


def _load_float_decoder(
    model: DecoderLM,
    path: str | Path,
) -> DecoderLM:
    specs = _hf_specs(model)
    by_hf = {
        hf_name: (canonical, transpose, param)
        for hf_name, canonical, transpose, param in specs
    }
    sharded, target = _resolve_checkpoint(path)
    file_tensors = _collect_file_tensors(sharded, target)
    config = model.config
    expected = set(by_hf)
    tied_alias = {"lm_head.weight"} if config.tie_word_embeddings else set()
    _validate_presence(file_tensors, expected, tied_alias)
    for hf_name, (_canonical, transpose, param) in by_hf.items():
        _shard, meta = file_tensors[hf_name]
        _validate_float_entry(hf_name, meta, param, transpose, model.dtype)
    _validate_tied_alias(model, file_tensors, tied_alias)

    load_items: list[tuple[str, Path, bool, Tensor]] = []
    for hf_name, _canonical, transpose, param in specs:
        shard, _meta = file_tensors[hf_name]
        load_items.append((hf_name, shard, transpose, param))
    with ExitStack() as stack:
        readers: dict[Path, SafeTensorsReader] = {}
        for hf_name, shard, transpose, param in load_items:
            reader = readers.get(shard)
            if reader is None:
                reader = stack.enter_context(
                    SafeTensorsReader(shard, target_dtype=model.dtype)
                )
                readers[shard] = reader
            src = reader.read_tensor(hf_name)
            _write_param(param, src, transpose)
    return model


def _validate_quantized_mode_a(
    model: DecoderLM,
    specs: list[tuple[str, str, bool, Tensor, str]],
    file_tensors: dict[str, tuple[Path, TensorMeta]],
    tied_alias: set[str],
) -> None:
    by_hf = {
        hf_name: (canonical, transpose, param, kind)
        for hf_name, canonical, transpose, param, kind in specs
    }
    _validate_presence(file_tensors, set(by_hf), tied_alias)
    for hf_name, (_canonical, transpose, param, kind) in by_hf.items():
        _shard, meta = file_tensors[hf_name]
        if kind == "proj_weight_q":
            if meta.dtype != "U32":
                raise ValueError(
                    f"dtype mismatch for {hf_name}: expected U32, got {meta.dtype}"
                )
            if meta.shape != tuple(param.shape):
                raise ValueError(
                    f"shape mismatch for {hf_name}: checkpoint {meta.shape}, "
                    f"model expects {tuple(param.shape)}"
                )
        elif kind in ("proj_scales", "proj_biases"):
            _validate_float_entry(hf_name, meta, param, False, model.dtype)
        else:
            _validate_float_entry(hf_name, meta, param, transpose, model.dtype)
    _validate_tied_alias(model, file_tensors, tied_alias)


def _validate_quantized_mode_b(
    model: DecoderLM,
    specs: list[tuple[str, str, bool, Tensor, str]],
    file_tensors: dict[str, tuple[Path, TensorMeta]],
    tied_alias: set[str],
) -> list[tuple[str, str, bool, Tensor, str]]:
    assert model.quant_group_size is not None
    group_size = model.quant_group_size
    mode_specs = [s for s in specs if s[4] not in ("proj_scales", "proj_biases")]
    by_hf = {
        hf_name: (canonical, transpose, param, kind)
        for hf_name, canonical, transpose, param, kind in mode_specs
    }
    _validate_presence(file_tensors, set(by_hf), tied_alias)
    for hf_name, (_canonical, transpose, param, kind) in by_hf.items():
        _shard, meta = file_tensors[hf_name]
        if kind == "proj_weight_q":
            out_f, n_words = tuple(param.shape)
            in_f = n_words * 8
            if in_f % group_size:
                raise ValueError(
                    f"in_features {in_f} for {hf_name} must be divisible by "
                    f"quant_group_size {group_size}"
                )
            want_shape = (out_f, in_f)
            if meta.shape != want_shape:
                raise ValueError(
                    f"shape mismatch for {hf_name}: checkpoint {meta.shape}, "
                    f"model expects {want_shape}"
                )
            _validate_conversion(meta.dtype, dtypes.float32)
        else:
            _validate_float_entry(hf_name, meta, param, transpose, model.dtype)
    _validate_tied_alias(model, file_tensors, tied_alias)
    return mode_specs


def _load_quantized_mode_a(
    model: DecoderLM,
    specs: list[tuple[str, str, bool, Tensor, str]],
    file_tensors: dict[str, tuple[Path, TensorMeta]],
) -> None:
    if sys.byteorder != "little":
        raise RuntimeError("load_hf_decoder requires a little-endian host")
    with ExitStack() as stack:
        readers: dict[Path, SafeTensorsReader] = {}
        for hf_name, _canonical, transpose, param, kind in specs:
            shard, _meta = file_tensors[hf_name]
            reader = readers.get(shard)
            if reader is None:
                reader = stack.enter_context(
                    SafeTensorsReader(shard, target_dtype=model.dtype)
                )
                readers[shard] = reader
            if kind == "proj_weight_q":
                src = reader.read_tensor(hf_name, target_dtype=dtypes.uint32)
            else:
                src = reader.read_tensor(hf_name)
            _write_param(param, src, transpose)


def _load_quantized_mode_b(
    model: DecoderLM,
    specs: list[tuple[str, str, bool, Tensor, str]],
    file_tensors: dict[str, tuple[Path, TensorMeta]],
) -> None:
    assert model.quant_group_size is not None
    group_size = model.quant_group_size
    if sys.byteorder != "little":
        raise RuntimeError("load_hf_decoder requires a little-endian host")
    state = model.state_dict()
    with ExitStack() as stack:
        readers: dict[Path, SafeTensorsReader] = {}
        for hf_name, canonical, transpose, param, kind in specs:
            shard, meta = file_tensors[hf_name]
            reader = readers.get(shard)
            if reader is None:
                reader = stack.enter_context(
                    SafeTensorsReader(shard, target_dtype=model.dtype)
                )
                readers[shard] = reader
            if kind == "proj_weight_q":
                src = reader.read_tensor(hf_name, target_dtype=dtypes.float32)
                weight = Tensor.from_bytes(
                    bytes(src.data), tuple(meta.shape), dtypes.float32
                )
                weight_q, scales, biases = quantize_affine_4bit(
                    weight,
                    group_size=group_size,
                    scale_dtype=model.dtype,
                )
                base = canonical[: -len("weight")]
                param.copy_(weight_q)
                state[f"{base}scales"].copy_(scales)
                state[f"{base}biases"].copy_(biases)
            else:
                src = reader.read_tensor(hf_name)
                _write_param(param, src, transpose)


def load_hf_decoder(model: DecoderLM, path: str | Path) -> DecoderLM:
    """Load a single-file or sharded HF safetensors checkpoint into `model`."""
    if not isinstance(model, DecoderLM):
        raise TypeError(
            f"load_hf_decoder needs a DecoderLM, got {type(model).__name__}"
        )
    _check_module_dtype(model.dtype, "DecoderLM")
    if model.quant_group_size is None:
        return _load_float_decoder(model, path)

    sharded, target = _resolve_checkpoint(path)
    file_tensors = _collect_file_tensors(sharded, target)
    config = model.config
    tied_alias = {"lm_head.weight"} if config.tie_word_embeddings else set()
    for name, (_shard, meta) in file_tensors.items():
        if name == "model.embed_tokens.weight" and meta.dtype == "U32":
            raise NotImplementedError("quantized embed_tokens is not supported")
        if name in ("model.embed_tokens.scales", "model.embed_tokens.biases"):
            raise NotImplementedError("quantized embed_tokens is not supported")
    specs = _quantized_specs(model)
    quantized_markers = any(
        meta.dtype == "U32" for _s, meta in file_tensors.values()
    ) or any(
        name.endswith(".scales") or name.endswith(".biases") for name in file_tensors
    )
    if quantized_markers:
        _validate_quantized_mode_a(model, specs, file_tensors, tied_alias)
        _load_quantized_mode_a(model, specs, file_tensors)
    else:
        mode_b_specs = _validate_quantized_mode_b(
            model, specs, file_tensors, tied_alias
        )
        _load_quantized_mode_b(model, mode_b_specs, file_tensors)
    return model
