"""Zero-dependency model I/O: safetensors reader and index loading."""

from mu.io.safetensors import (
    MAX_HEADER_BYTES,
    SafeTensorsReader,
    TensorMeta,
    load_safetensors,
    read_safetensors_header,
    read_safetensors_index,
)

__all__ = [
    "MAX_HEADER_BYTES",
    "SafeTensorsReader",
    "TensorMeta",
    "load_safetensors",
    "read_safetensors_header",
    "read_safetensors_index",
]
