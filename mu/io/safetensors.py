"""Zero-dependency `safetensors` reader (CPU Buffers, read-only mmap)."""

from __future__ import annotations

import json
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from mu.dtype import (
    DType,
    bf16_bits_to_f32,
    dtypes,
    f16_bits_to_f32,
    f32_to_bf16_bits,
    f32_to_f16_bits,
)
from mu.storage import Buffer

__all__ = [
    "MAX_HEADER_BYTES",
    "TensorMeta",
    "SafeTensorsReader",
    "read_safetensors_header",
    "load_safetensors",
    "read_safetensors_index",
]

MAX_HEADER_BYTES = 100 * 1024 * 1024
_ITEMSIZE = {"F32": 4, "F16": 2, "BF16": 2, "U32": 4}
_STORED_DTYPES = {
    "F32": dtypes.float32,
    "F16": dtypes.float16,
    "BF16": dtypes.bfloat16,
    "U32": dtypes.uint32,
}
_TARGET_DTYPES = (
    dtypes.float32,
    dtypes.float16,
    dtypes.bfloat16,
    dtypes.uint32,
)
_UNSET = object()
_ENTRY_FIELDS = frozenset(("dtype", "shape", "data_offsets"))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class TensorMeta:
    """One tensor entry from a safetensors header."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(
                f"tensor name must be a non-empty string, got {self.name!r}"
            )
        if self.dtype not in _ITEMSIZE:
            raise ValueError(f"unsupported safetensors dtype {self.dtype!r}")
        if not isinstance(self.shape, tuple):
            raise TypeError("tensor shape must be a tuple")
        for dim in self.shape:
            if not _is_int(dim) or dim < 0:
                raise ValueError(f"tensor {self.name!r} has invalid shape {self.shape}")
        if (
            not isinstance(self.data_offsets, tuple)
            or len(self.data_offsets) != 2
            or not all(_is_int(v) for v in self.data_offsets)
        ):
            raise ValueError(
                f"tensor {self.name!r} needs two int data_offsets, got {self.data_offsets!r}"
            )
        start, end = self.data_offsets
        if start < 0 or end < start:
            raise ValueError(
                f"tensor {self.name!r} has invalid data_offsets {self.data_offsets}"
            )
        if end - start != self.nbytes:
            raise ValueError(
                f"tensor {self.name!r} byte length {end - start} != {self.nbytes}"
            )

    @property
    def itemsize(self) -> int:
        return _ITEMSIZE[self.dtype]

    @property
    def numel(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    @property
    def nbytes(self) -> int:
        return self.numel * self.itemsize


def _parse_json(raw: bytes, what: str) -> Any:
    def no_duplicates(pairs):
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON key {key!r} in {what}")
            out[key] = value
        return out

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{what} is not valid UTF-8: {exc}") from exc
    try:
        return json.loads(text, object_pairs_hook=no_duplicates)
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON in {what}: {exc}") from exc


def _check_header_len(header_len: int, file_size: int) -> None:
    if header_len <= 0:
        raise ValueError(
            f"safetensors header length must be positive, got {header_len}"
        )
    if header_len > MAX_HEADER_BYTES:
        raise ValueError(
            f"safetensors header length {header_len} exceeds {MAX_HEADER_BYTES}"
        )
    if 8 + header_len > file_size:
        raise ValueError(
            f"safetensors header needs {8 + header_len} bytes, file has {file_size}"
        )


def _parse_header(
    raw: bytes, header_len: int, file_size: int
) -> tuple[dict[str, str], dict[str, TensorMeta], int]:
    _check_header_len(header_len, file_size)
    if len(raw) != header_len:
        raise ValueError("truncated safetensors header")
    data = _parse_json(raw, "safetensors header")
    if not isinstance(data, dict):
        raise ValueError("safetensors header must be a JSON object")
    metadata: dict[str, str] = {}
    sentinel = object()
    raw_metadata = data.pop("__metadata__", sentinel)
    if raw_metadata is not sentinel:
        if not isinstance(raw_metadata, dict):
            raise ValueError("__metadata__ must be a JSON object")
        for key, value in raw_metadata.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise ValueError("__metadata__ must map strings to strings")
            metadata[key] = value
    data_len = file_size - 8 - header_len
    headers: dict[str, TensorMeta] = {}
    spans: list[tuple[int, int, str]] = []
    for name, entry in data.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"invalid tensor name {name!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"tensor {name!r} entry must be a JSON object")
        if set(entry) != _ENTRY_FIELDS:
            raise ValueError(
                f"tensor {name!r} needs exactly keys {sorted(_ENTRY_FIELDS)}, "
                f"got {sorted(entry)}"
            )
        dtype = entry["dtype"]
        if not isinstance(dtype, str) or dtype not in _ITEMSIZE:
            raise ValueError(f"unsupported safetensors dtype {dtype!r} for {name!r}")
        raw_shape = entry["shape"]
        if not isinstance(raw_shape, list) or not all(
            _is_int(dim) and dim >= 0 for dim in raw_shape
        ):
            raise ValueError(f"invalid shape {raw_shape!r} for {name!r}")
        shape = tuple(raw_shape)
        raw_offsets = entry["data_offsets"]
        if (
            not isinstance(raw_offsets, list)
            or len(raw_offsets) != 2
            or not all(_is_int(v) for v in raw_offsets)
        ):
            raise ValueError(f"invalid data_offsets {raw_offsets!r} for {name!r}")
        start, end = raw_offsets
        if start < 0 or end < start or end > data_len:
            raise ValueError(
                f"tensor {name!r} offsets {raw_offsets} outside data section length {data_len}"
            )
        itemsize = _ITEMSIZE[dtype]
        if start % itemsize:
            raise ValueError(
                f"tensor {name!r} offset {start} is not aligned to {itemsize} bytes"
            )
        meta = TensorMeta(name, dtype, shape, (start, end))
        if end > data_len:
            raise ValueError(f"tensor {name!r} exceeds data section")
        headers[name] = meta
        if end > start:
            spans.append((start, end, name))
    spans.sort()
    prev_end = -1
    prev_name = ""
    for start, end, name in spans:
        if start < prev_end:
            raise ValueError(
                f"tensor {name!r} overlaps tensor {prev_name!r} in data section"
            )
        prev_end = end
        prev_name = name
    return metadata, headers, 8 + header_len


def read_safetensors_header(
    path: str | Path,
) -> tuple[dict[str, str], dict[str, TensorMeta]]:
    """Read and validate a safetensors header without reading tensor bytes."""
    p = Path(path)
    file_size = p.stat().st_size
    with p.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(
                f"safetensors file {p} is truncated (need 8-byte header prefix)"
            )
        header_len = struct.unpack("<Q", prefix)[0]
        _check_header_len(header_len, file_size)
        raw = handle.read(header_len)
    metadata, headers, _ = _parse_header(raw, header_len, file_size)
    return metadata, headers


def _validate_target_dtype(target_dtype: DType | None) -> None:
    if target_dtype is not None and target_dtype not in _TARGET_DTYPES:
        raise ValueError(f"unsupported safetensors target_dtype {target_dtype!r}")


def _validate_conversion(stored_dtype: str, target_dtype: DType | None) -> DType:
    if stored_dtype not in _STORED_DTYPES:
        raise ValueError(f"unsupported safetensors dtype {stored_dtype!r}")
    _validate_target_dtype(target_dtype)
    stored = _STORED_DTYPES[stored_dtype]
    if target_dtype is None:
        return stored
    if stored_dtype == "U32":
        if target_dtype is not dtypes.uint32:
            raise ValueError(f"cannot convert safetensors U32 to {target_dtype}")
        return target_dtype
    if target_dtype is dtypes.uint32:
        raise ValueError(f"cannot convert safetensors {stored_dtype} to {target_dtype}")
    return target_dtype


def _f32_to_f16(raw: bytes, n: int) -> bytes:
    out = bytearray(2 * n)
    chunk = 65536
    for start in range(0, n, chunk):
        count = min(chunk, n - start)
        vals = struct.unpack(f"<{count}f", raw[start * 4 : (start + count) * 4])
        words = [f32_to_f16_bits(v) for v in vals]
        out[start * 2 : (start + count) * 2] = struct.pack(f"<{count}H", *words)
    return bytes(out)


def _f32_to_bf16(raw: bytes, n: int) -> bytes:
    out = bytearray(2 * n)
    chunk = 65536
    for start in range(0, n, chunk):
        count = min(chunk, n - start)
        vals = struct.unpack(f"<{count}f", raw[start * 4 : (start + count) * 4])
        words = [f32_to_bf16_bits(v) for v in vals]
        out[start * 2 : (start + count) * 2] = struct.pack(f"<{count}H", *words)
    return bytes(out)


def _f16_to_f32(raw: bytes, n: int) -> bytes:
    out = bytearray(4 * n)
    chunk = 65536
    for start in range(0, n, chunk):
        count = min(chunk, n - start)
        words = struct.unpack(f"<{count}H", raw[start * 2 : (start + count) * 2])
        vals = [f16_bits_to_f32(w) for w in words]
        out[start * 4 : (start + count) * 4] = struct.pack(f"<{count}f", *vals)
    return bytes(out)


def _bf16_to_f32(raw: bytes, n: int) -> bytes:
    out = bytearray(4 * n)
    chunk = 65536
    for start in range(0, n, chunk):
        count = min(chunk, n - start)
        words = struct.unpack(f"<{count}H", raw[start * 2 : (start + count) * 2])
        bits = []
        for w in words:
            if (w & 0x7F80) == 0x7F80 and (w & 0x007F):
                bits.append(w << 16)
            else:
                val = bf16_bits_to_f32(w)
                bits.append(struct.unpack("<I", struct.pack("<f", val))[0])
        out[start * 4 : (start + count) * 4] = struct.pack(f"<{count}I", *bits)
    return bytes(out)


def _f16_to_bf16(raw: bytes, n: int) -> bytes:
    out = bytearray(2 * n)
    chunk = 65536
    for start in range(0, n, chunk):
        count = min(chunk, n - start)
        words = struct.unpack(f"<{count}H", raw[start * 2 : (start + count) * 2])
        out_words = [f32_to_bf16_bits(f16_bits_to_f32(w)) for w in words]
        out[start * 2 : (start + count) * 2] = struct.pack(f"<{count}H", *out_words)
    return bytes(out)


def _bf16_to_f16(raw: bytes, n: int) -> bytes:
    out = bytearray(2 * n)
    chunk = 65536
    for start in range(0, n, chunk):
        count = min(chunk, n - start)
        words = struct.unpack(f"<{count}H", raw[start * 2 : (start + count) * 2])
        out_words = [f32_to_f16_bits(bf16_bits_to_f32(w)) for w in words]
        out[start * 2 : (start + count) * 2] = struct.pack(f"<{count}H", *out_words)
    return bytes(out)


def _convert_tensor(raw: bytes, meta: TensorMeta, target_dtype: DType | None) -> Buffer:
    if len(raw) != meta.nbytes:
        raise ValueError(
            f"tensor {meta.name!r} has {len(raw)} bytes, expected {meta.nbytes}"
        )
    out_dtype = _validate_conversion(meta.dtype, target_dtype)
    stored_dtype = _STORED_DTYPES[meta.dtype]
    if stored_dtype is out_dtype:
        return Buffer(bytearray(raw), out_dtype)
    n = meta.numel
    if meta.dtype == "F32":
        if out_dtype is dtypes.float16:
            return Buffer(bytearray(_f32_to_f16(raw, n)), out_dtype)
        if out_dtype is dtypes.bfloat16:
            return Buffer(bytearray(_f32_to_bf16(raw, n)), out_dtype)
    elif meta.dtype == "F16":
        if out_dtype is dtypes.float32:
            return Buffer(bytearray(_f16_to_f32(raw, n)), out_dtype)
        if out_dtype is dtypes.bfloat16:
            return Buffer(bytearray(_f16_to_bf16(raw, n)), out_dtype)
    elif meta.dtype == "BF16":
        if out_dtype is dtypes.float32:
            return Buffer(bytearray(_bf16_to_f32(raw, n)), out_dtype)
        if out_dtype is dtypes.float16:
            return Buffer(bytearray(_bf16_to_f16(raw, n)), out_dtype)
    raise ValueError(f"cannot convert safetensors {meta.dtype} to {out_dtype}")


class SafeTensorsReader:
    """Read-only `mmap` context manager streaming one target-dtype Buffer at a time."""

    def __init__(
        self, path: str | Path, *, target_dtype: DType | None = dtypes.float32
    ) -> None:
        _validate_target_dtype(target_dtype)
        self.path = Path(path)
        self._target_dtype = target_dtype
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._metadata: dict[str, str] = {}
        self._headers: dict[str, TensorMeta] = {}
        self._data_start = 0

    def __enter__(self) -> "SafeTensorsReader":
        if self._mm is not None:
            raise RuntimeError("SafeTensorsReader is already open")
        fd = os.open(self.path, os.O_RDONLY)
        mm: mmap.mmap | None = None
        try:
            file_size = os.fstat(fd).st_size
            if file_size < 8:
                raise ValueError(f"safetensors file {self.path} is truncated")
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            prefix = bytes(mm[:8])
            header_len = struct.unpack("<Q", prefix)[0]
            _check_header_len(header_len, file_size)
            raw = bytes(mm[8 : 8 + header_len])
            metadata, headers, data_start = _parse_header(raw, header_len, file_size)
        except BaseException:
            if mm is not None:
                mm.close()
            os.close(fd)
            raise
        self._fd = fd
        self._mm = mm
        self._metadata = metadata
        self._headers = headers
        self._data_start = data_start
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def _ensure_open(self) -> None:
        if self._mm is None:
            raise RuntimeError("SafeTensorsReader is closed")

    @property
    def metadata(self) -> dict[str, str]:
        self._ensure_open()
        return dict(self._metadata)

    @property
    def headers(self) -> dict[str, TensorMeta]:
        self._ensure_open()
        return dict(self._headers)

    def read_tensor(
        self,
        name: str,
        *,
        target_dtype: DType | None = _UNSET,  # type: ignore[assignment]
    ) -> Buffer:
        """Read one tensor as a CPU Buffer in `target_dtype` (copy; valid after close)."""
        self._ensure_open()
        if name not in self._headers:
            raise KeyError(name)
        meta = self._headers[name]
        effective = self._target_dtype if target_dtype is _UNSET else target_dtype
        _validate_target_dtype(effective)
        start = self._data_start + meta.data_offsets[0]
        end = self._data_start + meta.data_offsets[1]
        assert self._mm is not None
        return _convert_tensor(bytes(self._mm[start:end]), meta, effective)

    def iter_tensors(self) -> Iterator[tuple[str, TensorMeta, Buffer]]:
        """Yield `(name, meta, buffer)` in header order, one at a time."""
        self._ensure_open()
        for name, meta in self._headers.items():
            yield name, meta, self.read_tensor(name)


def load_safetensors(
    path: str | Path, *, target_dtype: DType | None = dtypes.float32
) -> dict[str, Buffer]:
    """Materialize every tensor as a CPU Buffer in `target_dtype`."""
    with SafeTensorsReader(path, target_dtype=target_dtype) as reader:
        return {name: buf for name, _meta, buf in reader.iter_tensors()}


def read_safetensors_index(path: str | Path) -> dict[str, Path]:
    """Validate `model.safetensors.index.json` and return tensor -> shard path."""
    p = Path(path)
    data = _parse_json(p.read_bytes(), "safetensors index")
    if not isinstance(data, dict):
        raise ValueError("safetensors index must be a JSON object")
    if "metadata" in data and not isinstance(data["metadata"], dict):
        raise ValueError("safetensors index metadata must be a JSON object")
    weight_map = data.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError("safetensors index needs an object weight_map")
    parent = p.parent.resolve()
    mapping: dict[str, Path] = {}
    for name, rel in weight_map.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"invalid tensor name {name!r} in weight_map")
        if not isinstance(rel, str) or not rel:
            raise ValueError(f"invalid shard path {rel!r} for {name!r}")
        rel_path = Path(rel)
        if rel_path.is_absolute() or any(part == ".." for part in rel_path.parts):
            raise ValueError(f"shard path {rel!r} for {name!r} must be relative")
        resolved = (parent / rel_path).resolve()
        try:
            resolved.relative_to(parent)
        except ValueError:
            raise ValueError(
                f"shard path {rel!r} for {name!r} escapes index directory"
            ) from None
        if not resolved.is_file():
            raise FileNotFoundError(f"missing shard {rel!r} for tensor {name!r}")
        mapping[name] = resolved
    return mapping
