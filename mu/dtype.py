"""DType definitions, promotion tables, and Python-list dtype inference."""

import struct

__all__ = [
    "DType",
    "DTypes",
    "dtypes",
    "bool_dtype",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint32",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "infer_dtype",
    "upper_dtypes",
    "least_upper_dtype",
    "f16_bits_to_f32",
    "f32_to_f16_bits",
    "bf16_bits_to_f32",
    "f32_to_bf16_bits",
]


class DType:
    def __init__(self, name: str, kind: str, bits: int, priority: int):
        self.name = name
        self.kind = kind  # int || float
        self.bits = bits  # 32 || 64
        self.priority = priority

    def __repr__(self):
        return self.name

    @property
    def itemsize(self) -> int:
        return max(1, self.bits // 8)

    @property
    def struct_format(self):
        """struct format code for bulk pack/unpack, None for bfloat16."""
        return _STRUCT_FORMATS.get(self.name)


_STRUCT_FORMATS = {
    "bool": "?",
    "int8": "b",
    "int16": "h",
    "int32": "i",
    "int64": "q",
    "uint8": "B",
    "uint32": "I",
    "float16": "e",
    "bfloat16": None,
    "float32": "f",
    "float64": "d",
}


bool_dtype = DType("bool", "bool", 1, 0)
int8 = DType("int8", "int", 8, 1)
uint8 = DType("uint8", "uint", 8, 2)
int16 = DType("int16", "int", 16, 3)
int32 = DType("int32", "int", 32, 4)
uint32 = DType("uint32", "uint", 32, 5)
int64 = DType("int64", "int", 64, 6)
float16 = DType("float16", "float", 16, 7)
bfloat16 = DType("bfloat16", "float", 16, 8)
float32 = DType("float32", "float", 32, 9)
float64 = DType("float64", "float", 64, 10)


class DTypes:
    bool = bool_dtype
    int8 = int8
    int16 = int16
    int32 = int32
    int64 = int64
    uint8 = uint8
    uint32 = uint32
    float16 = float16
    bfloat16 = bfloat16
    float32 = float32
    float64 = float64


dtypes = DTypes()


def infer_dtype(data):  # construction time

    all_item_dtypes = []

    dtype_map = {  # default
        int: int32,
        float: float32,
        bool: bool_dtype,
    }

    if not isinstance(data, list):
        return dtype_map[type(data)]

    elif isinstance(data, list) and not data:
        return dtype_map[float]

    for item in data:
        item_dtype = infer_dtype(item)
        all_item_dtypes.append(item_dtype)

    highest = max(all_item_dtypes, key=lambda dtype: dtype.priority)
    return highest


def upper_dtypes(dtype):
    promotion = {
        bool_dtype: {
            bool_dtype,
            int8,
            int16,
            int32,
            int64,
            float16,
            bfloat16,
            float32,
            float64,
        },
        int8: {int8, int16, int32, int64, float16, bfloat16, float32, float64},
        int16: {int16, int32, int64, float16, bfloat16, float32, float64},
        int32: {int32, int64, float16, bfloat16, float32, float64},
        int64: {int64, float64},
        uint8: {
            uint8,
            uint32,
            int32,
            int64,
            float16,
            bfloat16,
            float32,
            float64,
        },
        uint32: {uint32, int64, float64},
        float16: {float16, float32, float64},
        bfloat16: {bfloat16, float32, float64},
        float32: {float32, float64},
        float64: {float64},
    }
    return promotion[dtype]


def least_upper_dtype(a_dtype, b_dtype):  # operation time
    upper_a_dtype = upper_dtypes(a_dtype)
    upper_b_dtype = upper_dtypes(b_dtype)
    intersection = upper_a_dtype.intersection(upper_b_dtype)
    least = min(intersection, key=lambda dtype: dtype.priority)
    return least


def f16_bits_to_f32(u16: int) -> float:
    """IEEE binary16 bits -> Python float (exact widening)."""
    if isinstance(u16, bool) or not isinstance(u16, int) or not 0 <= u16 <= 0xFFFF:
        raise ValueError(f"float16 bits must be in [0, 0xFFFF], got {u16!r}")
    h = u16
    sign = (h & 0x8000) << 16
    exp = (h >> 10) & 0x1F
    mant = h & 0x3FF
    if exp == 0:
        if mant == 0:
            bits = sign
        else:
            e = -14
            m = mant
            while not (m & 0x400):
                m <<= 1
                e -= 1
            bits = sign | ((e + 127) << 23) | ((m & 0x3FF) << 13)
    elif exp == 31:
        bits = sign | 0x7F800000 | (mant << 13)
    else:
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13)
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def f32_to_f16_bits(val: float) -> int:
    """Python float -> IEEE binary16 bits with round-to-nearest-even."""
    raw = float(val)
    try:
        packed = struct.pack("<f", raw)
    except OverflowError:
        packed = struct.pack("<f", float("inf") if raw > 0 else float("-inf"))
    bits = struct.unpack("<I", packed)[0]
    sign = (bits >> 16) & 0x8000
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if exp == 0xFF:
        if mant:
            payload = (mant >> 13) | 0x0200
            return sign | 0x7C00 | payload
        return sign | 0x7C00
    if exp == 0:
        return sign
    unbiased = exp - 127
    if unbiased > 15:
        return sign | 0x7C00
    if unbiased < -14:
        sig = mant | 0x800000
        shift = -unbiased - 1
        if shift >= 32:
            return sign
        q = sig >> shift
        rem = sig & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (q & 1)):
            q += 1
        if q == 0:
            return sign
        if q >= 1024:
            return sign | (1 << 10)
        return sign | q
    he = unbiased + 15
    q = mant >> 13
    rem = mant & ((1 << 13) - 1)
    half = 1 << 12
    if rem > half or (rem == half and (q & 1)):
        q += 1
        if q == 1024:
            q = 0
            he += 1
            if he >= 31:
                return sign | 0x7C00
    return sign | (he << 10) | q


def bf16_bits_to_f32(u16: int) -> float:
    """BFloat16 bits -> Python float (exact `u16 << 16` widening)."""
    if isinstance(u16, bool) or not isinstance(u16, int) or not 0 <= u16 <= 0xFFFF:
        raise ValueError(f"bfloat16 bits must be in [0, 0xFFFF], got {u16!r}")
    bits = u16 << 16
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def f32_to_bf16_bits(val: float) -> int:
    """Python float -> BFloat16 bits with round-to-nearest-even."""
    raw = float(val)
    try:
        packed = struct.pack("<f", raw)
    except OverflowError:
        packed = struct.pack("<f", float("inf") if raw > 0 else float("-inf"))
    bits = struct.unpack("<I", packed)[0]
    if (bits & 0x7F800000) == 0x7F800000 and (bits & 0x7FFFFF):
        return ((bits >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding_bias) >> 16) & 0xFFFF
