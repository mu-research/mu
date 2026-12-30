"""Zero-dependency safetensors parsing and HF decoder loading."""

from __future__ import annotations

import json
import math
import random
import struct
from pathlib import Path

import numpy as np
import pytest

from mu import Tensor, inference_mode
from mu.dtype import (
    bf16_bits_to_f32,
    dtypes,
    f16_bits_to_f32,
    f32_to_bf16_bits,
    f32_to_f16_bits,
)
from mu.io import (
    MAX_HEADER_BYTES,
    SafeTensorsReader,
    TensorMeta,
    load_safetensors,
    read_safetensors_header,
    read_safetensors_index,
)
from mu.llm import hf_map, load_hf_decoder
from mu.nn import DecoderConfig, DecoderLM, QuantizedLinear
from mu.device.metal import has_metal
from mu.storage import Buffer

METAL = has_metal()


def _f32(values):
    return struct.pack(f"<{len(values)}f", *[float(v) for v in values])


def _make_file(path, entries, metadata=None):
    data = bytearray()
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    for name, (dtype, shape, raw) in entries.items():
        itemsize = 4 if dtype in ("F32", "U32") else 2
        pad = (-len(data)) % itemsize
        if pad:
            data.extend(b"\x00" * pad)
        start = len(data)
        data.extend(raw)
        end = len(data)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start, end],
        }
    header_raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    Path(path).write_bytes(
        struct.pack("<Q", len(header_raw)) + header_raw + bytes(data)
    )


def _write_raw(path, raw_file):
    Path(path).write_bytes(raw_file)


def _header_file(header, data=b""):
    raw = header if isinstance(header, bytes) else json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw + data


def _tiny_cfg(*, qk_norm=True, tie=True):
    return DecoderConfig(
        vocab_size=16,
        d_model=8,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        d_ff=16,
        max_seq_len=8,
        norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=tie,
        qk_norm=qk_norm,
    )


def _hf_key(canonical):
    if canonical == "embed_tokens.weight":
        return "model.embed_tokens.weight", False
    if canonical == "norm.weight":
        return "model.norm.weight", False
    if canonical == "lm_head.weight":
        return "lm_head.weight", True
    rest = canonical[len("layers.") :]
    idx, suffix = rest.split(".", 1)
    transpose = suffix in (
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    )
    return f"model.layers.{idx}.{suffix}", transpose


def _checkpoint_entries(model, dtype="F32"):
    entries = {}
    for canonical, param in model.state_dict().items():
        hf_name, transpose = _hf_key(canonical)
        arr = np.asarray(param.tolist(), dtype=np.float32)
        if transpose:
            arr = arr.T
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        flat = arr.reshape(-1)
        if dtype == "F32":
            raw = flat.astype("<f4").tobytes()
        elif dtype == "F16":
            raw = flat.astype("<f2").tobytes()
        elif dtype == "BF16":
            bits = flat.view(np.uint32) >> 16
            raw = bits.astype("<u2").tobytes()
        else:
            raise AssertionError(dtype)
        entries[hf_name] = (dtype, tuple(arr.shape), raw)
    return entries


def test_read_header_reader_roundtrip_and_conversions(tmp_path):
    f16_bits = [0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0x0001, 0x8001, 0x4000]
    bf16_bits = [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x0001, 0x8001, 0x3F80]
    entries = {
        "f32": ("F32", (2, 2), _f32([1.0, 2.0, 3.0, 4.0])),
        "f16": (
            "F16",
            (len(f16_bits),),
            struct.pack(f"<{len(f16_bits)}H", *f16_bits),
        ),
        "bf16": (
            "BF16",
            (len(bf16_bits),),
            struct.pack(f"<{len(bf16_bits)}H", *bf16_bits),
        ),
        "scalar": ("F32", (), _f32([3.5])),
        "empty": ("F32", (2, 0), b""),
    }
    path = tmp_path / "model.safetensors"
    _make_file(path, entries, metadata={"format": "pt", "note": "x"})

    metadata, headers = read_safetensors_header(path)
    assert metadata == {"format": "pt", "note": "x"}
    assert list(headers) == list(entries)
    assert headers["f32"].shape == (2, 2)
    assert headers["f32"].numel == 4
    assert headers["f32"].nbytes == 16
    assert headers["scalar"].shape == ()
    assert headers["scalar"].numel == 1
    assert headers["empty"].numel == 0
    assert headers["empty"].nbytes == 0
    assert isinstance(headers["f32"], TensorMeta)

    with SafeTensorsReader(path) as reader:
        assert reader.metadata == metadata
        assert list(reader.headers) == list(entries)
        buf32 = reader.read_tensor("f32")
        assert buf32.dtype is dtypes.float32
        assert buf32.backend == "c"
        assert buf32.to_list() == pytest.approx([1.0, 2.0, 3.0, 4.0])
        buf16 = reader.read_tensor("f16")
        got16 = buf16.to_list()
        want16 = [
            struct.unpack(
                "<f", struct.pack("<f", struct.unpack("<e", struct.pack("<H", b))[0])
            )[0]
            for b in f16_bits
        ]
        assert math.copysign(1.0, got16[1]) == -1.0
        assert math.copysign(1.0, want16[1]) == -1.0
        assert math.isnan(got16[4])
        assert got16[5] == pytest.approx(2.0**-24)
        assert math.copysign(1.0, got16[6]) == -1.0
        assert got16[6] == pytest.approx(-(2.0**-24))
        assert got16[2] == float("inf") and got16[3] == float("-inf")
        assert all(
            (math.isnan(a) and math.isnan(b)) or a == b for a, b in zip(got16, want16)
        )
        buf_bf16 = reader.read_tensor("bf16")
        expected_bf16_bytes = b"".join(struct.pack("<I", b << 16) for b in bf16_bits)
        assert bytes(buf_bf16.data) == expected_bf16_bytes
        got_bf16 = buf_bf16.to_list()
        assert math.isnan(got_bf16[4])
        assert math.copysign(1.0, got_bf16[1]) == -1.0
        assert got_bf16[5] == pytest.approx(2.0**-133)
        assert got_bf16[7] == pytest.approx(1.0)
        assert reader.read_tensor("scalar").to_list() == [3.5]
        scalar_meta = reader.headers["scalar"]
        assert scalar_meta.shape == ()
        empty = reader.read_tensor("empty")
        assert empty.nbytes == 0 and empty.to_list() == []
        assert [name for name, _meta, _buf in reader.iter_tensors()] == list(entries)
        with pytest.raises(KeyError):
            reader.read_tensor("missing")
        it = reader.iter_tensors()
        first = next(it)
        assert first[0] == "f32"
        second = next(it)
        assert second[0] == "f16"
        first[2].data[0] ^= 0xFF
        assert reader.read_tensor("f32").to_list() == pytest.approx(
            [1.0, 2.0, 3.0, 4.0]
        )
    with pytest.raises(RuntimeError, match="closed"):
        reader.read_tensor("f32")
    with pytest.raises(RuntimeError, match="closed"):
        reader.headers

    loaded = load_safetensors(path)
    assert list(loaded) == list(entries)
    assert all(buf.backend == "c" for buf in loaded.values())
    assert all(buf.dtype is dtypes.float32 for buf in loaded.values())
    assert loaded["f32"].to_list() == pytest.approx([1.0, 2.0, 3.0, 4.0])


def test_all_bf16_bit_patterns_shift_exactly(tmp_path):
    bits = list(range(65536))
    path = tmp_path / "all_bf16.safetensors"
    _make_file(
        path,
        {"t": ("BF16", (65536,), struct.pack(f"<{65536}H", *bits))},
    )
    with SafeTensorsReader(path) as reader:
        buf = reader.read_tensor("t")
    expected = b"".join(struct.pack("<I", b << 16) for b in bits)
    assert bytes(buf.data) == expected


def test_safetensors_malformed_files_raise_value_error(tmp_path):
    good_entry = {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
    good_data = _f32([1.0])
    cases = []
    cases.append(("short-prefix", b"1234"))
    cases.append(("zero-header", struct.pack("<Q", 0)))
    cases.append(("huge-header", struct.pack("<Q", MAX_HEADER_BYTES + 1)))
    cases.append(("truncated-header", struct.pack("<Q", 100) + b"{}"))
    cases.append(("bad-utf8", struct.pack("<Q", 2) + b"\xff\xfe" + good_data))
    cases.append(("bad-json", struct.pack("<Q", 4) + b"{bad" + good_data))
    cases.append(("non-object", struct.pack("<Q", 2) + b"[]" + good_data))
    duplicate = (
        b'{"t":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},'
        b'"t":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    )
    cases.append(
        ("duplicate-key", struct.pack("<Q", len(duplicate)) + duplicate + good_data)
    )
    duplicate_meta = (
        b'{"__metadata__":{"a":"1","a":"2"},'
        b'"t":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    )
    cases.append(
        (
            "duplicate-meta-key",
            struct.pack("<Q", len(duplicate_meta)) + duplicate_meta + good_data,
        )
    )
    cases.append(
        (
            "metadata-not-object",
            _header_file({"__metadata__": 1, "t": good_entry}, good_data),
        )
    )
    cases.append(
        (
            "metadata-non-string",
            _header_file({"__metadata__": {"a": 1}, "t": good_entry}, good_data),
        )
    )
    cases.append(
        (
            "missing-field",
            _header_file({"t": {"dtype": "F32", "shape": [1]}}, good_data),
        )
    )
    cases.append(
        (
            "extra-field",
            _header_file({"t": dict(good_entry, extra=1)}, good_data),
        )
    )
    for dtype in ("I32", "F64", "U8", 7):
        cases.append(
            (
                f"bad-dtype-{dtype}",
                _header_file(
                    {"t": {"dtype": dtype, "shape": [1], "data_offsets": [0, 4]}},
                    good_data,
                ),
            )
        )
    for bad_shape in ([-1], [True], ["2"], "2"):
        cases.append(
            (
                f"bad-shape-{bad_shape}",
                _header_file(
                    {
                        "t": {
                            "dtype": "F32",
                            "shape": bad_shape,
                            "data_offsets": [0, 4],
                        }
                    },
                    good_data,
                ),
            )
        )
    for bad_offsets in ([0], [0, 4, 8], [-1, 4], [4, 0], [0, 8], [True, 4], [2, 6]):
        data = (
            good_data
            if bad_offsets != [0, 8] and bad_offsets != [2, 6]
            else good_data * 2
        )
        cases.append(
            (
                f"bad-offsets-{bad_offsets}",
                _header_file(
                    {
                        "t": {
                            "dtype": "F32",
                            "shape": [1],
                            "data_offsets": bad_offsets,
                        }
                    },
                    data,
                ),
            )
        )
    cases.append(
        (
            "out-of-bounds",
            _header_file(
                {"t": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}},
                good_data,
            ),
        )
    )
    cases.append(
        (
            "overlap",
            _header_file(
                {
                    "a": good_entry,
                    "b": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                },
                good_data,
            ),
        )
    )
    for name, raw in cases:
        path = tmp_path / f"{name}.safetensors"
        _write_raw(path, raw)
        with pytest.raises(ValueError):
            read_safetensors_header(path)
        with pytest.raises(ValueError):
            load_safetensors(path)
        with pytest.raises(ValueError):
            with SafeTensorsReader(path):
                pass


def test_safetensors_index_validation(tmp_path):
    shard1 = tmp_path / "model-1.safetensors"
    shard2 = tmp_path / "model-2.safetensors"
    _make_file(shard1, {"a": ("F32", (1,), _f32([1.0]))})
    _make_file(shard2, {"b": ("F32", (1,), _f32([2.0]))})
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(
        json.dumps(
            {
                "metadata": {"total_size": 8},
                "weight_map": {
                    "a": "model-1.safetensors",
                    "b": "model-2.safetensors",
                },
            }
        )
    )
    mapping = read_safetensors_index(index)
    assert mapping == {
        "a": shard1.resolve(),
        "b": shard2.resolve(),
    }

    bad_cases = [
        ("{bad", ValueError),
        ("[]", ValueError),
        ({"metadata": [], "weight_map": {}}, ValueError),
        ({"weight_map": []}, ValueError),
        ({"weight_map": {"a": 1}}, ValueError),
        ({"weight_map": {"a": "/tmp/abs.safetensors"}}, ValueError),
        ({"weight_map": {"a": "../escape.safetensors"}}, ValueError),
        ({"weight_map": {"a": "missing.safetensors"}}, FileNotFoundError),
    ]
    for payload, exc in bad_cases:
        if isinstance(payload, str):
            index.write_text(payload)
        else:
            index.write_text(json.dumps(payload))
        with pytest.raises(exc):
            read_safetensors_index(index)
    index.write_text(
        '{"weight_map": {"a": "model-1.safetensors", "a": "model-2.safetensors"}}'
    )
    with pytest.raises(ValueError):
        read_safetensors_index(index)


def test_load_hf_decoder_mapping_transpose_and_backends(tmp_path):
    cfg = _tiny_cfg(qk_norm=True, tie=True)
    random.seed(11)
    source = DecoderLM(cfg)
    entries = _checkpoint_entries(source, "F32")
    path = tmp_path / "model.safetensors"
    _make_file(path, entries)
    target = DecoderLM(cfg)
    assert load_hf_decoder(target, path) is target
    src_state = source.state_dict()
    dst_state = target.state_dict()
    for name in src_state:
        assert np.array_equal(
            np.asarray(dst_state[name].tolist(), dtype=np.float32),
            np.asarray(src_state[name].tolist(), dtype=np.float32),
        ), name
    assert all(p.buffer.backend == "c" for p in dst_state.values())
    ids = Tensor([[1, 2, 3]], dtype=dtypes.int32)
    with inference_mode():
        out_src = source(ids)
        out_src.realize(backend="c")
        out_dst = target(ids)
        out_dst.realize(backend="c")
    assert np.allclose(
        np.asarray(out_src.buffer.to_list()).reshape(1, 3, 16),
        np.asarray(out_dst.buffer.to_list()).reshape(1, 3, 16),
        rtol=1e-5,
        atol=1e-5,
    )
    if METAL:
        metal = DecoderLM(cfg, backend="metal")
        load_hf_decoder(metal, path)
        for name, param in metal.state_dict().items():
            assert param.buffer.backend == "metal", name
            assert np.array_equal(
                np.asarray(param.tolist(), dtype=np.float32),
                np.asarray(src_state[name].tolist(), dtype=np.float32),
            ), name


def test_load_hf_decoder_untied_and_f16_bf16(tmp_path):
    cfg = _tiny_cfg(qk_norm=False, tie=False)
    random.seed(12)
    source = DecoderLM(cfg)
    for dtype in ("F16", "BF16", "F32"):
        entries = _checkpoint_entries(source, dtype)
        path = tmp_path / f"model_{dtype}.safetensors"
        _make_file(path, entries)
        target = DecoderLM(cfg)
        load_hf_decoder(target, path)
        for name, src_param in source.state_dict().items():
            arr = np.asarray(src_param.tolist(), dtype=np.float32)
            if dtype == "F16":
                expected = arr.astype(np.float16).astype(np.float32)
            elif dtype == "BF16":
                bits = (arr.view(np.uint32) >> 16).astype(np.uint16)
                expected = (bits.astype(np.uint32) << 16).view(np.float32)
                expected = expected.reshape(arr.shape)
            else:
                expected = arr
            got = np.asarray(target.state_dict()[name].tolist(), dtype=np.float32)
            assert np.array_equal(got, expected), (dtype, name)


def test_load_hf_decoder_pass1_errors_leave_model_untouched(tmp_path):
    cfg = _tiny_cfg(qk_norm=True, tie=True)
    random.seed(13)
    source = DecoderLM(cfg)
    entries = _checkpoint_entries(source, "F32")
    target = DecoderLM(cfg)
    snapshot = {
        name: bytes(param.buffer.data) for name, param in target.state_dict().items()
    }

    def assert_unchanged():
        for name, param in target.state_dict().items():
            assert bytes(param.buffer.data) == snapshot[name], name

    missing = dict(entries)
    missing.pop("model.layers.0.self_attn.q_norm.weight")
    path = tmp_path / "missing.safetensors"
    _make_file(path, missing)
    with pytest.raises(ValueError, match="missing"):
        load_hf_decoder(target, path)
    assert_unchanged()

    unexpected = dict(entries)
    unexpected["extra.weight"] = ("F32", (1,), _f32([0.0]))
    path = tmp_path / "unexpected.safetensors"
    _make_file(path, unexpected)
    with pytest.raises(ValueError, match="unexpected"):
        load_hf_decoder(target, path)
    assert_unchanged()

    wrong_shape = dict(entries)
    wrong_shape["model.layers.0.self_attn.q_proj.weight"] = (
        "F32",
        (4, 4),
        _f32([0.0] * 16),
    )
    path = tmp_path / "wrong_shape.safetensors"
    _make_file(path, wrong_shape)
    with pytest.raises(ValueError, match="shape"):
        load_hf_decoder(target, path)
    assert_unchanged()

    wrong_alias = dict(entries)
    wrong_alias["lm_head.weight"] = ("F32", (4, 4), _f32([0.0] * 16))
    path = tmp_path / "wrong_alias.safetensors"
    _make_file(path, wrong_alias)
    with pytest.raises(ValueError, match="lm_head"):
        load_hf_decoder(target, path)
    assert_unchanged()

    no_qk_cfg = _tiny_cfg(qk_norm=False, tie=True)
    no_qk_target = DecoderLM(no_qk_cfg)
    path = tmp_path / "qk_unexpected.safetensors"
    _make_file(path, entries)
    snapshot_no_qk = {
        name: bytes(param.buffer.data)
        for name, param in no_qk_target.state_dict().items()
    }
    with pytest.raises(ValueError, match="unexpected"):
        load_hf_decoder(no_qk_target, path)
    for name, param in no_qk_target.state_dict().items():
        assert bytes(param.buffer.data) == snapshot_no_qk[name], name


def test_load_hf_decoder_skips_tied_lm_head_only_shard(tmp_path, monkeypatch):
    cfg = _tiny_cfg(qk_norm=False, tie=True)
    random.seed(14)
    source = DecoderLM(cfg)
    entries = _checkpoint_entries(source, "F32")
    shard1_entries = dict(entries)
    embed_raw = shard1_entries["model.embed_tokens.weight"][2]
    lm_head_entry = ("F32", (16, 8), embed_raw)
    shard1 = tmp_path / "model-00001-of-00002.safetensors"
    shard2 = tmp_path / "model-00002-of-00002.safetensors"
    _make_file(shard1, shard1_entries)
    _make_file(shard2, {"lm_head.weight": lm_head_entry})
    weight_map = {name: shard1.name for name in shard1_entries}
    weight_map["lm_head.weight"] = shard2.name
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(
        json.dumps({"metadata": {"total_size": 999}, "weight_map": weight_map})
    )
    opened = []
    real_reader = hf_map.SafeTensorsReader

    class RecordingReader:
        def __init__(self, path, *, target_dtype=dtypes.float32):
            self._inner = real_reader(path, target_dtype=target_dtype)
            opened.append(Path(path).resolve())

        def __enter__(self):
            self._inner.__enter__()
            return self

        def read_tensor(self, name):
            return self._inner.read_tensor(name)

        def __exit__(self, exc_type, exc, tb):
            return self._inner.__exit__(exc_type, exc, tb)

    monkeypatch.setattr(hf_map, "SafeTensorsReader", RecordingReader)
    target = DecoderLM(cfg)
    load_hf_decoder(target, tmp_path)
    assert shard1.resolve() in opened
    assert shard2.resolve() not in opened
    for name, param in source.state_dict().items():
        assert np.array_equal(
            np.asarray(target.state_dict()[name].tolist(), dtype=np.float32),
            np.asarray(param.tolist(), dtype=np.float32),
        )


def test_load_hf_decoder_duplicate_shard_tensor_and_directory(tmp_path):
    cfg = _tiny_cfg(qk_norm=False, tie=True)
    random.seed(15)
    source = DecoderLM(cfg)
    entries = _checkpoint_entries(source, "F32")
    shard1 = tmp_path / "model-00001-of-00002.safetensors"
    shard2 = tmp_path / "model-00002-of-00002.safetensors"
    names = list(entries)
    duplicate_name = names[0]
    shard1_entries = {name: entries[name] for name in names[1:]}
    shard2_entries = {
        duplicate_name: entries[duplicate_name],
        names[-1]: entries[names[-1]],
    }
    _make_file(shard1, shard1_entries)
    _make_file(shard2, shard2_entries)
    weight_map = {name: shard1.name for name in names[1:]}
    weight_map[names[-1]] = shard2.name
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": weight_map}))
    target = DecoderLM(cfg)
    with pytest.raises(ValueError, match="conflict|unexpected"):
        load_hf_decoder(target, tmp_path)
    index.unlink()
    (tmp_path / "model-00001-of-00002.safetensors").unlink()
    (tmp_path / "model-00002-of-00002.safetensors").unlink()
    # Single-file directory resolution works.
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    _make_file(single_dir / "model.safetensors", entries)
    target2 = DecoderLM(cfg)
    load_hf_decoder(target2, single_dir)
    assert np.array_equal(
        np.asarray(target2.embed_tokens.weight.tolist(), dtype=np.float32),
        np.asarray(source.embed_tokens.weight.tolist(), dtype=np.float32),
    )


_HALF_DTYPES = (dtypes.float16, dtypes.bfloat16)
_NATIVE_DTYPE = {
    "F32": dtypes.float32,
    "F16": dtypes.float16,
    "BF16": dtypes.bfloat16,
}


def _metal_supports_dtype(dtype) -> bool:
    if not METAL:
        return False
    if dtype is dtypes.bfloat16:
        from mu.backends.metal import MetalBackend

        return MetalBackend().supports_bfloat16
    return True


def test_safetensors_target_dtype_matrix_and_native_preservation(tmp_path):
    # Values covering RNE ties, subnormals, signed zero, infinity, and quiet NaN.
    val_f32 = [
        1.0,
        1.0009765625,
        1.001953125,
        0.0,
        -0.0,
        2.0**-24,
        2.0**-133,
        65520.0,
        float("inf"),
        -float("inf"),
        float("nan"),
    ]
    raw_by_stored = {
        "F32": struct.pack(f"<{len(val_f32)}f", *val_f32),
        "F16": struct.pack(f"<{len(val_f32)}H", *[f32_to_f16_bits(v) for v in val_f32]),
        "BF16": struct.pack(
            f"<{len(val_f32)}H", *[f32_to_bf16_bits(v) for v in val_f32]
        ),
    }
    path = tmp_path / "matrix.safetensors"
    for stored in ("F32", "F16", "BF16"):
        _make_file(path, {"t": (stored, (len(val_f32),), raw_by_stored[stored])})

        with SafeTensorsReader(path, target_dtype=None) as reader:
            native = reader.read_tensor("t")
        assert native.dtype is _NATIVE_DTYPE[stored]
        assert bytes(native.data) == raw_by_stored[stored]

        loaded_native = load_safetensors(path, target_dtype=None)["t"]
        assert loaded_native.dtype is _NATIVE_DTYPE[stored]
        assert bytes(loaded_native.data) == raw_by_stored[stored]

        for target in (dtypes.float32, dtypes.float16, dtypes.bfloat16):
            with SafeTensorsReader(path, target_dtype=target) as reader:
                buf = reader.read_tensor("t")
            assert buf.dtype is target
            assert buf.nbytes == len(val_f32) * target.itemsize
            loaded = load_safetensors(path, target_dtype=target)["t"]
            assert loaded.dtype is target
            assert bytes(loaded.data) == bytes(buf.data)

            if stored == "F32":
                if target is dtypes.float32:
                    assert bytes(buf.data) == raw_by_stored["F32"]
                elif target is dtypes.float16:
                    assert bytes(buf.data) == struct.pack(
                        f"<{len(val_f32)}H", *[f32_to_f16_bits(v) for v in val_f32]
                    )
                else:
                    assert bytes(buf.data) == struct.pack(
                        f"<{len(val_f32)}H", *[f32_to_bf16_bits(v) for v in val_f32]
                    )
            elif stored == "F16":
                vals = [
                    f16_bits_to_f32(w)
                    for w in struct.unpack(f"<{len(val_f32)}H", raw_by_stored["F16"])
                ]
                if target is dtypes.float32:
                    expected = Buffer(vals, dtypes.float32)
                    got = buf.to_list()
                    assert all(
                        (math.isnan(a) and math.isnan(b)) or a == b
                        for a, b in zip(got, expected.to_list())
                    )
                elif target is dtypes.float16:
                    assert bytes(buf.data) == raw_by_stored["F16"]
                else:
                    assert bytes(buf.data) == struct.pack(
                        f"<{len(val_f32)}H", *[f32_to_bf16_bits(v) for v in vals]
                    )
            else:
                vals = [
                    bf16_bits_to_f32(w)
                    for w in struct.unpack(f"<{len(val_f32)}H", raw_by_stored["BF16"])
                ]
                if target is dtypes.float32:
                    expected = Buffer(vals, dtypes.float32)
                    got = buf.to_list()
                    assert all(
                        (math.isnan(a) and math.isnan(b)) or a == b
                        for a, b in zip(got, expected.to_list())
                    )
                elif target is dtypes.bfloat16:
                    assert bytes(buf.data) == raw_by_stored["BF16"]
                else:
                    assert bytes(buf.data) == struct.pack(
                        f"<{len(val_f32)}H", *[f32_to_f16_bits(v) for v in vals]
                    )

    for bad in (dtypes.float64, dtypes.int32, dtypes.bool, "float16", 16):
        with pytest.raises(ValueError, match="target_dtype"):
            SafeTensorsReader(path, target_dtype=bad)
        with pytest.raises(ValueError, match="target_dtype"):
            load_safetensors(path, target_dtype=bad)


@pytest.mark.parametrize("src_dtype", ["F32", "F16", "BF16"])
@pytest.mark.parametrize(
    "target_dtype",
    [dtypes.float32, dtypes.float16, dtypes.bfloat16],
    ids=["fp32", "fp16", "bf16"],
)
def test_load_hf_decoder_target_dtype_matrix_and_backends(
    tmp_path, src_dtype, target_dtype
):
    cfg = _tiny_cfg(qk_norm=False, tie=True)
    random.seed(31)
    source = DecoderLM(cfg)
    path = tmp_path / f"model_{src_dtype}.safetensors"
    _make_file(path, _checkpoint_entries(source, src_dtype))
    ids = Tensor([[1, 2, 3]], dtype=dtypes.int32)
    with inference_mode():
        out_ref = source(ids)
        out_ref.realize(backend="c")
    ref = np.asarray(out_ref.buffer.to_list(), dtype=np.float64).reshape(1, 3, 16)
    tol = {
        dtypes.float32: (5e-2, 5e-2),
        dtypes.float16: (5e-2, 5e-2),
        dtypes.bfloat16: (5e-2, 5e-2),
    }[target_dtype]
    for backend in ("c", "metal"):
        if backend == "metal" and not _metal_supports_dtype(target_dtype):
            continue
        target = DecoderLM(cfg, dtype=target_dtype, backend=backend)
        load_hf_decoder(target, path)
        for name, param in target.state_dict().items():
            assert param.buffer.dtype is target_dtype, name
            assert param.buffer.backend == backend, name
        with inference_mode():
            out = target(ids)
            out.realize(backend=backend)
        assert out.dtype is target_dtype
        got = np.asarray(out.buffer.to_list(), dtype=np.float64).reshape(1, 3, 16)
        assert np.allclose(got, ref, rtol=tol[0], atol=tol[1])


@pytest.mark.parametrize(
    "code,target_dtype,pack_fmt,pattern",
    [
        ("F16", dtypes.float16, "H", [0x8000, 0x0001, 0x7E01, 0x3C00, 0xFC00, 0x0000]),
        (
            "BF16",
            dtypes.bfloat16,
            "H",
            [0x8000, 0x0001, 0x7FC1, 0x3F80, 0xFF80, 0x0000],
        ),
        (
            "F32",
            dtypes.float32,
            "I",
            [0x80000000, 0x00000001, 0x7FC00001, 0x3F800000, 0xFF800000, 0x00000000],
        ),
    ],
)
def test_load_hf_decoder_transposed_raw_bits_preserved(
    tmp_path, code, target_dtype, pack_fmt, pattern
):
    cfg = _tiny_cfg(qk_norm=False, tie=True)
    random.seed(32)
    source = DecoderLM(cfg)
    entries = _checkpoint_entries(source, code)
    name = "model.layers.0.self_attn.k_proj.weight"
    hf_shape = entries[name][1]
    numel = 1
    for dim in hf_shape:
        numel *= dim
    words = [pattern[i % len(pattern)] for i in range(numel)]
    entries[name] = (code, hf_shape, struct.pack(f"<{numel}{pack_fmt}", *words))
    path = tmp_path / f"raw_{code}.safetensors"
    _make_file(path, entries)
    in_f, out_f = (8, 4) if code in ("F16", "BF16") else (8, 4)
    assert hf_shape == (out_f, in_f)
    expected_words = [words[i * in_f + j] for j in range(in_f) for i in range(out_f)]
    expected_bytes = struct.pack(f"<{numel}{pack_fmt}", *expected_words)
    for backend in ("c", "metal"):
        if backend == "metal" and not _metal_supports_dtype(target_dtype):
            continue
        target = DecoderLM(cfg, dtype=target_dtype, backend=backend)
        load_hf_decoder(target, path)
        param = target.state_dict()["layers.0.self_attn.k_proj.weight"]
        assert param.buffer.dtype is target_dtype
        assert param.buffer.backend == backend
        assert bytes(param.buffer.data) == expected_bytes


def test_load_hf_decoder_pass1_model_dtype_and_byteorder_guard(tmp_path, monkeypatch):
    cfg = _tiny_cfg(qk_norm=True, tie=True)
    random.seed(33)
    source = DecoderLM(cfg)
    path = tmp_path / "model.safetensors"
    _make_file(path, _checkpoint_entries(source, "F32"))
    target = DecoderLM(cfg, dtype=dtypes.float16)
    snapshot = {
        name: bytes(param.buffer.data) for name, param in target.state_dict().items()
    }
    target.dtype = dtypes.float64
    with pytest.raises(ValueError, match="dtype"):
        load_hf_decoder(target, path)
    for name, param in target.state_dict().items():
        assert bytes(param.buffer.data) == snapshot[name], name
    target.dtype = "float16"
    with pytest.raises(TypeError, match="dtype"):
        load_hf_decoder(target, path)
    for name, param in target.state_dict().items():
        assert bytes(param.buffer.data) == snapshot[name], name
    target.dtype = dtypes.float16

    import types

    monkeypatch.setattr(hf_map, "sys", types.SimpleNamespace(byteorder="big"))
    with pytest.raises(RuntimeError, match="little-endian"):
        load_hf_decoder(target, path)
    for name, param in target.state_dict().items():
        assert bytes(param.buffer.data) == snapshot[name], name


def test_safetensors_u32_wire_roundtrip_and_per_call_target_dtype(tmp_path):
    values = [0, 1, 127, 255, 65535, 70000, 0x7FFFFFFF, 0xFFFFFFFF]
    raw = struct.pack("<8I", *values)
    path = tmp_path / "u32.safetensors"
    _make_file(
        path,
        {
            "u32": ("U32", (2, 4), raw),
            "f32": ("F32", (2,), _f32([1.5, -2.25])),
        },
    )
    _meta, headers = read_safetensors_header(path)
    meta = headers["u32"]
    assert meta.dtype == "U32"
    assert meta.itemsize == 4
    assert meta.numel == 8
    assert meta.nbytes == len(raw)

    with SafeTensorsReader(path, target_dtype=None) as reader:
        native = reader.read_tensor("u32")
        assert native.dtype is dtypes.uint32
        assert bytes(native.data) == raw
        assert native.to_list() == values
        explicit = reader.read_tensor("u32", target_dtype=dtypes.uint32)
        assert explicit.dtype is dtypes.uint32
        assert bytes(explicit.data) == raw
        f32 = reader.read_tensor("f32")
        assert f32.dtype is dtypes.float32
        assert f32.to_list() == pytest.approx([1.5, -2.25])
        with pytest.raises(ValueError, match="U32"):
            reader.read_tensor("u32", target_dtype=dtypes.float32)
        with pytest.raises(ValueError, match="U32"):
            reader.read_tensor("u32", target_dtype=dtypes.float16)
        with pytest.raises(ValueError, match="uint32"):
            reader.read_tensor("f32", target_dtype=dtypes.uint32)
        with pytest.raises(ValueError, match="target_dtype"):
            reader.read_tensor("u32", target_dtype=dtypes.int32)

    with SafeTensorsReader(path) as reader:
        with pytest.raises(ValueError, match="U32"):
            reader.read_tensor("u32")
        override = reader.read_tensor("u32", target_dtype=dtypes.uint32)
        assert override.dtype is dtypes.uint32
        assert bytes(override.data) == raw
        no_target = reader.read_tensor("u32", target_dtype=None)
        assert no_target.dtype is dtypes.uint32
        assert bytes(no_target.data) == raw

    with SafeTensorsReader(path, target_dtype=dtypes.uint32) as reader:
        assert bytes(reader.read_tensor("u32").data) == raw
        with pytest.raises(ValueError, match="uint32"):
            reader.read_tensor("f32")

    native_all = load_safetensors(path, target_dtype=None)
    assert native_all["u32"].dtype is dtypes.uint32
    assert bytes(native_all["u32"].data) == raw
    assert native_all["f32"].dtype is dtypes.float32
    with pytest.raises(ValueError, match="U32"):
        load_safetensors(path)
    only = tmp_path / "u32_only.safetensors"
    _make_file(only, {"u32": ("U32", (8,), raw)})
    loaded = load_safetensors(only, target_dtype=dtypes.uint32)["u32"]
    assert loaded.dtype is dtypes.uint32 and bytes(loaded.data) == raw


_QUANT_CFG_ARGS = dict(
    vocab_size=64,
    d_model=128,
    num_layers=1,
    num_heads=2,
    num_kv_heads=2,
    head_dim=64,
    d_ff=128,
    max_seq_len=32,
    norm_eps=1e-5,
    rope_theta=10000.0,
    attention_bias=False,
    mlp_bias=False,
    tie_word_embeddings=True,
    qk_norm=False,
)
_QUANT_PROJECTIONS = (
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("mlp", "down_proj"),
)


def _quant_cfg():
    return DecoderConfig(**_QUANT_CFG_ARGS)


def _flatten_nested(values):
    out = []
    for value in values:
        if isinstance(value, list):
            out.extend(_flatten_nested(value))
        else:
            out.append(value)
    return out


def _bf16_raw(values):
    return struct.pack(
        f"<{len(values)}H", *[f32_to_bf16_bits(float(v)) for v in values]
    )


def _u32_raw(values):
    return struct.pack(f"<{len(values)}I", *[int(v) for v in values])


def _quant_reference_model(source, dtype):
    cfg = source.config
    model = DecoderLM(cfg, backend="c", dtype=dtype, quant_group_size=64)
    model.embed_tokens.weight.copy_(source.embed_tokens.weight)
    model.norm.weight.copy_(source.norm.weight)
    for bq, bs in zip(model.layers, source.layers):
        bq.input_layernorm.weight.copy_(bs.input_layernorm.weight)
        bq.post_attention_layernorm.weight.copy_(bs.post_attention_layernorm.weight)
        for owner, name in _QUANT_PROJECTIONS:
            linear = getattr(getattr(bs, owner), name)
            quantized = QuantizedLinear.from_linear(linear, group_size=64)
            target = getattr(getattr(bq, owner), name)
            target.weight.copy_(quantized.weight)
            target.scales.copy_(quantized.scales)
            target.biases.copy_(quantized.biases)
    return model


def _mlx_entries(model):
    entries = {}
    for canonical, param in model.state_dict().items():
        hf_name, transpose = _hf_key(canonical)
        if param.dtype is dtypes.uint32:
            transpose = False
        values = _flatten_nested(param.tolist())
        shape = tuple(param.shape)
        if transpose:
            arr = (
                np.asarray(values, dtype=np.float32)
                .reshape(shape)
                .T.reshape(-1)
                .tolist()
            )
            shape = (shape[1], shape[0])
        else:
            arr = values
        if param.dtype is dtypes.uint32:
            entries[hf_name] = ("U32", shape, _u32_raw(arr))
        elif param.dtype is dtypes.bfloat16:
            entries[hf_name] = ("BF16", shape, _bf16_raw(arr))
        elif param.dtype is dtypes.float16:
            entries[hf_name] = (
                "F16",
                shape,
                struct.pack(f"<{len(arr)}H", *[f32_to_f16_bits(float(v)) for v in arr]),
            )
        else:
            entries[hf_name] = ("F32", shape, _f32(arr))
    return entries


def _snapshot_bytes(model):
    return {
        name: bytes(param.buffer.data) for name, param in model.state_dict().items()
    }


def _assert_snapshot(model, snapshot):
    for name, param in model.state_dict().items():
        assert bytes(param.buffer.data) == snapshot[name], name


def _model_logits(model, backend):
    ids = Tensor([[3, 7, 11]], dtype=dtypes.int32)
    with inference_mode():
        out = model(ids)
        out.realize(backend=backend)
    return np.asarray(out.buffer.to_list(), dtype=np.float64).reshape(1, 3, 64)


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_load_hf_decoder_mode_a_mlx_quantized(tmp_path, backend):
    if backend == "metal":
        if not METAL:
            pytest.skip("Metal device/runtime unavailable")
        from mu.backends.metal import MetalBackend

        if not MetalBackend().supports_bfloat16:
            pytest.skip("Metal bfloat16 unsupported on this host")
    cfg = _quant_cfg()
    random.seed(41)
    source = DecoderLM(cfg, backend="c", dtype=dtypes.bfloat16)
    reference = _quant_reference_model(source, dtypes.bfloat16)
    path = tmp_path / "mode_a.safetensors"
    _make_file(path, _mlx_entries(reference))
    target = DecoderLM(cfg, backend=backend, dtype=dtypes.bfloat16, quant_group_size=64)
    assert load_hf_decoder(target, path) is target
    ref_state = reference.state_dict()
    for name, param in target.state_dict().items():
        ref = ref_state[name]
        assert param.buffer.dtype is ref.buffer.dtype, name
        assert param.buffer.backend == backend, name
        assert bytes(param.buffer.data) == bytes(ref.buffer.data), name
    got = _model_logits(target, backend)
    expected = _model_logits(reference, "c")
    assert np.allclose(got, expected, rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_load_hf_decoder_mode_b_quantizes_on_load(tmp_path, backend):
    if backend == "metal":
        if not METAL:
            pytest.skip("Metal device/runtime unavailable")
        from mu.backends.metal import MetalBackend

        if not MetalBackend().supports_bfloat16:
            pytest.skip("Metal bfloat16 unsupported on this host")
    cfg = _quant_cfg()
    random.seed(42)
    source = DecoderLM(cfg, backend="c", dtype=dtypes.bfloat16)
    path = tmp_path / "mode_b.safetensors"
    _make_file(path, _checkpoint_entries(source, "BF16"))
    reference = _quant_reference_model(source, dtypes.bfloat16)
    target = DecoderLM(cfg, backend=backend, dtype=dtypes.bfloat16, quant_group_size=64)
    load_hf_decoder(target, path)
    ref_state = reference.state_dict()
    for name, param in target.state_dict().items():
        ref = ref_state[name]
        assert param.buffer.dtype is ref.buffer.dtype, name
        assert param.buffer.backend == backend, name
        assert bytes(param.buffer.data) == bytes(ref.buffer.data), name
    got = _model_logits(target, backend)
    expected = _model_logits(reference, "c")
    assert np.allclose(got, expected, rtol=5e-2, atol=5e-2)


def test_load_hf_decoder_quantized_pass1_rejects_malformed_without_mutation(tmp_path):
    cfg = _quant_cfg()
    random.seed(43)
    source = DecoderLM(cfg, backend="c", dtype=dtypes.bfloat16)
    reference = _quant_reference_model(source, dtypes.bfloat16)
    mode_a = _mlx_entries(reference)
    mode_b = _checkpoint_entries(source, "BF16")
    target = DecoderLM(cfg, dtype=dtypes.bfloat16, quant_group_size=64)
    snapshot = _snapshot_bytes(target)

    def reject(entries, exc, match):
        path = tmp_path / f"bad_{len(list(tmp_path.iterdir()))}.safetensors"
        _make_file(path, entries)
        with pytest.raises(exc, match=match):
            load_hf_decoder(target, path)
        _assert_snapshot(target, snapshot)

    missing = dict(mode_a)
    missing.pop("model.layers.0.self_attn.q_proj.scales")
    reject(missing, ValueError, "missing")

    wrong_dtype = dict(mode_a)
    wrong_dtype["model.layers.0.self_attn.q_proj.weight"] = (
        "F32",
        (128, 16),
        b"\0" * (128 * 16 * 4),
    )
    reject(wrong_dtype, ValueError, "dtype")

    wrong_shape = dict(mode_a)
    wrong_shape["model.layers.0.self_attn.q_proj.weight"] = (
        "U32",
        (128, 17),
        b"\0" * (128 * 17 * 4),
    )
    reject(wrong_shape, ValueError, "shape")

    wrong_scales_shape = dict(mode_a)
    wrong_scales_shape["model.layers.0.self_attn.q_proj.scales"] = (
        "BF16",
        (128, 3),
        b"\0" * (128 * 3 * 2),
    )
    reject(wrong_scales_shape, ValueError, "shape")

    wrong_scales_dtype = dict(mode_a)
    wrong_scales_dtype["model.layers.0.self_attn.q_proj.scales"] = (
        "U32",
        (128, 2),
        b"\0" * (128 * 2 * 4),
    )
    reject(wrong_scales_dtype, ValueError, "U32")

    partial = dict(mode_b)
    partial["model.layers.0.self_attn.q_proj.weight"] = (
        "U32",
        (128, 16),
        b"\0" * (128 * 16 * 4),
    )
    reject(partial, ValueError, "missing|shape|dtype")

    wrong_b_shape = dict(mode_b)
    wrong_b_shape["model.layers.0.self_attn.q_proj.weight"] = (
        "BF16",
        (129, 128),
        b"\0" * (129 * 128 * 2),
    )
    reject(wrong_b_shape, ValueError, "shape")

    bias_mismatch_a = dict(mode_a)
    bias_mismatch_a["model.layers.0.self_attn.q_proj.bias"] = (
        "BF16",
        (128,),
        b"\0" * (128 * 2),
    )
    reject(bias_mismatch_a, ValueError, "unexpected")

    bias_mismatch_b = dict(mode_b)
    bias_mismatch_b["model.layers.0.self_attn.q_proj.bias"] = (
        "BF16",
        (128,),
        b"\0" * (128 * 2),
    )
    reject(bias_mismatch_b, ValueError, "unexpected")

    quantized_embed = dict(mode_a)
    quantized_embed["model.embed_tokens.weight"] = (
        "U32",
        (64, 16),
        b"\0" * (64 * 16 * 4),
    )
    quantized_embed["model.embed_tokens.scales"] = (
        "BF16",
        (64, 1),
        b"\0" * (64 * 2),
    )
    quantized_embed["model.embed_tokens.biases"] = (
        "BF16",
        (64, 1),
        b"\0" * (64 * 2),
    )
    reject(quantized_embed, NotImplementedError, "embed_tokens")

    target._quant_group_size = 48
    try:
        reject(mode_b, ValueError, "divisible")
    finally:
        target._quant_group_size = 64
    _assert_snapshot(target, snapshot)
