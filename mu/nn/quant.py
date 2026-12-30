"""4-bit affine weight quantization helpers and quantized linear layer."""

from __future__ import annotations

from mu.nn.linear import Linear
from mu.nn.module import Module, _check_module_dtype
from mu.tensor import DType, Tensor, dtypes

__all__ = [
    "QuantizedLinear",
    "quantize_affine_4bit",
    "dequantize_affine_4bit",
]

_ALLOWED_GROUP_SIZES = (32, 64, 128)
_ALLOWED_FLOAT_DTYPES = (dtypes.float32, dtypes.float16, dtypes.bfloat16)


def _check_group_size(group_size: int) -> int:
    if isinstance(group_size, bool) or group_size not in _ALLOWED_GROUP_SIZES:
        raise ValueError(
            f"group_size must be one of {_ALLOWED_GROUP_SIZES}, got {group_size!r}"
        )
    return group_size


def _check_bits(bits: int) -> int:
    if isinstance(bits, bool) or bits != 4:
        raise ValueError(f"bits must be 4, got {bits!r}")
    return bits


def _check_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def quantize_affine_4bit(
    weight: Tensor,
    *,
    group_size: int = 64,
    scale_dtype: DType = dtypes.bfloat16,
) -> tuple[Tensor, Tensor, Tensor]:
    """Quantize a 2-D `(out_features, in_features)` float weight to 4-bit affine."""
    if not isinstance(weight, Tensor):
        raise TypeError(f"weight must be a Tensor, got {type(weight).__name__}")
    if len(weight.shape) != 2:
        raise ValueError(f"weight must be 2-D, got shape {weight.shape}")
    if weight.dtype not in _ALLOWED_FLOAT_DTYPES:
        raise TypeError(f"weight must be float32/float16/bfloat16, got {weight.dtype}")
    _check_group_size(group_size)
    _check_module_dtype(scale_dtype, "quantize_affine_4bit")
    if weight.buffer is None:
        weight.realize()
    if getattr(weight.buffer, "backend", "c") != "c":
        raise ValueError("quantize_affine_4bit needs a CPU tensor")
    out_features, in_features = weight.shape
    if (
        isinstance(out_features, bool)
        or not isinstance(out_features, int)
        or out_features <= 0
    ):
        raise ValueError(f"weight needs positive out_features, got {out_features!r}")
    if (
        isinstance(in_features, bool)
        or not isinstance(in_features, int)
        or in_features <= 0
    ):
        raise ValueError(f"weight needs positive in_features, got {in_features!r}")
    if in_features % group_size:
        raise ValueError(
            f"in_features {in_features} must be divisible by group_size {group_size}"
        )

    rows = weight.tolist()
    n_groups = in_features // group_size
    raw_mins: list[float] = []
    raw_scales: list[float] = []
    for row in rows:
        for g in range(n_groups):
            group = row[g * group_size : (g + 1) * group_size]
            w_min = min(group)
            w_max = max(group)
            raw_mins.append(float(w_min))
            raw_scales.append(float(w_max - w_min) / 15.0)

    # Round bias/scale once in a batch through the single dtype-owner Buffer.
    bias_values = Tensor(raw_mins, dtype=scale_dtype).tolist()
    scale_values = Tensor(raw_scales, dtype=scale_dtype).tolist()

    words: list[list[int]] = []
    for o in range(out_features):
        row = rows[o]
        row_words: list[int] = []
        base_group = o * n_groups
        for word_idx in range(in_features // 8):
            word = 0
            for nibble in range(8):
                k = word_idx * 8 + nibble
                g = k // group_size
                bias = float(bias_values[base_group + g])
                scale = float(scale_values[base_group + g])
                if scale > 0.0:
                    raw = (float(row[k]) - bias) / scale
                    q = int(round(raw))
                    q = 0 if q < 0 else 15 if q > 15 else q
                else:
                    q = 0
                word |= (q & 0xF) << (4 * nibble)
            row_words.append(word)
        words.append(row_words)

    scales_rows = [
        scale_values[o * n_groups : (o + 1) * n_groups] for o in range(out_features)
    ]
    biases_rows = [
        bias_values[o * n_groups : (o + 1) * n_groups] for o in range(out_features)
    ]
    return (
        Tensor(words, dtype=dtypes.uint32),
        Tensor(scales_rows, dtype=scale_dtype),
        Tensor(biases_rows, dtype=scale_dtype),
    )


def dequantize_affine_4bit(
    weight_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> Tensor:
    """Host-side float32 dequantization oracle for 4-bit affine weights."""
    _check_bits(bits)
    _check_group_size(group_size)
    for name, tensor in (
        ("weight_q", weight_q),
        ("scales", scales),
        ("biases", biases),
    ):
        if not isinstance(tensor, Tensor):
            raise TypeError(f"{name} must be a Tensor, got {type(tensor).__name__}")
        if len(tensor.shape) != 2:
            raise ValueError(f"{name} must be 2-D, got shape {tensor.shape}")
    if weight_q.dtype is not dtypes.uint32:
        raise TypeError(f"weight_q must be uint32, got {weight_q.dtype}")
    if scales.dtype not in _ALLOWED_FLOAT_DTYPES:
        raise TypeError(f"scales must be float32/float16/bfloat16, got {scales.dtype}")
    if biases.dtype is not scales.dtype:
        raise TypeError("scales and biases must share a dtype")
    out_features, n_words = weight_q.shape
    in_features = n_words * 8
    n_groups = in_features // group_size
    if in_features % group_size or scales.shape != (out_features, n_groups):
        raise ValueError(
            f"scales shape {scales.shape} does not match ({out_features}, {n_groups})"
        )
    if biases.shape != scales.shape:
        raise ValueError(
            f"biases shape {biases.shape} does not match scales shape {scales.shape}"
        )

    words = weight_q.tolist()
    scale_rows = scales.tolist()
    bias_rows = biases.tolist()
    out: list[list[float]] = []
    for o in range(out_features):
        row: list[float] = []
        for g in range(n_groups):
            s = float(scale_rows[o][g])
            b = float(bias_rows[o][g])
            for j in range(group_size):
                k = g * group_size + j
                word = words[o][k // 8]
                q = (word >> (4 * (k % 8))) & 0xF
                row.append(float(q) * s + b)
        out.append(row)
    return Tensor(out, dtype=dtypes.float32)


class QuantizedLinear(Module):
    """Inference-only linear layer backed by 4-bit affine packed weights."""

    weight: Tensor
    scales: Tensor
    biases: Tensor
    bias: Tensor | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 64,
        bits: int = 4,
        bias: bool = False,
        dtype: DType = dtypes.float32,
        backend: str = "c",
    ) -> None:
        super().__init__()
        _check_module_dtype(dtype, "QuantizedLinear")
        _check_bits(bits)
        _check_group_size(group_size)
        _check_positive_int("in_features", in_features)
        _check_positive_int("out_features", out_features)
        if in_features % group_size:
            raise ValueError(
                f"in_features {in_features} must be divisible by group_size {group_size}"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.bits = bits
        self.dtype = dtype
        self.backend = backend
        self.weight = Tensor.zeros(
            out_features,
            in_features // 8,
            dtype=dtypes.uint32,
            backend=backend,
        )
        self.scales = Tensor.zeros(
            out_features,
            in_features // group_size,
            dtype=dtype,
            backend=backend,
        )
        self.biases = Tensor.zeros(
            out_features,
            in_features // group_size,
            dtype=dtype,
            backend=backend,
        )
        self.bias = (
            Tensor.zeros(out_features, dtype=dtype, backend=backend) if bias else None
        )

    def forward(self, x: Tensor) -> Tensor:
        if not isinstance(x, Tensor):
            raise TypeError(f"QuantizedLinear needs a Tensor, got {type(x).__name__}")
        qmatmul = getattr(x, "qmatmul")
        out = qmatmul(
            self.weight,
            self.scales,
            self.biases,
            group_size=self.group_size,
            bits=self.bits,
        )
        if self.bias is not None:
            out = out + self.bias
        return out

    @classmethod
    def from_linear(
        cls,
        linear: Linear,
        *,
        group_size: int = 64,
        bits: int = 4,
    ) -> "QuantizedLinear":
        if not isinstance(linear, Linear):
            raise TypeError(f"from_linear needs a Linear, got {type(linear).__name__}")
        _check_bits(bits)
        _check_group_size(group_size)
        in_features, out_features = linear.weight.shape
        dtype = linear.weight.dtype
        buf = linear.weight.buffer
        backend = buf.backend if buf is not None else "c"
        raw_rows = linear.weight.tolist()
        transposed = [list(col) for col in zip(*raw_rows)]
        weight_t = Tensor(transposed, dtype=dtype)
        weight_q, scales, biases = quantize_affine_4bit(
            weight_t,
            group_size=group_size,
            scale_dtype=dtype,
        )
        quantized = cls(
            in_features,
            out_features,
            group_size=group_size,
            bits=bits,
            bias=linear.bias is not None,
            dtype=dtype,
            backend=backend,
        )
        quantized.weight.copy_(weight_q)
        quantized.scales.copy_(scales)
        quantized.biases.copy_(biases)
        if quantized.bias is not None:
            assert linear.bias is not None
            quantized.bias.copy_(linear.bias)
        return quantized
