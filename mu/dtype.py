# Things to handle
# if the input is not a list
# if the input is list and empty by default you return float32
# if the data has multiple types upcast it to float32

# if python list, it has to recursively check all and promote to item with highest dtype
# in case of np.array or tensor.array the dtype is already known
# promotion + guarantee floating dtype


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
    "float16": "e",
    "bfloat16": None,
    "float32": "f",
    "float64": "d",
}


bool_dtype = DType("bool", "bool", 1, 0)
int8 = DType("int8", "int", 8, 1)
int16 = DType("int16", "int", 16, 2)
int32 = DType("int32", "int", 32, 3)
int64 = DType("int64", "int", 64, 4)
float16 = DType("float16", "float", 16, 5)
bfloat16 = DType("bfloat16", "float", 16, 6)
float32 = DType("float32", "float", 32, 7)
float64 = DType("float64", "float", 64, 8)


class DTypes:
    bool = bool_dtype
    int8 = int8
    int16 = int16
    int32 = int32
    int64 = int64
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
        int64: {int64, float16, bfloat16, float32, float64},
        float16: {float16, bfloat16, float32, float64},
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
