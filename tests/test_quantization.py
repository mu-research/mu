"""Stage 4b-3 Slice 1: unsigned dtypes, CAST f32<->u8, symbolic reshape, quant helpers."""

from __future__ import annotations

import random

import numpy as np
import pytest

from mu import Tensor, inference_mode, no_grad
from mu.backends import get_backend
from mu.backends.c.region import lower_region as lower_c
from mu.backends.metal.lower import lower_region as lower_metal
from mu.dim import (
    Var,
    is_contiguous,
    make_expr,
    prod,
    resolve_shape,
    strides_for_shape,
)
from mu.dtype import (
    bfloat16,
    bool_dtype,
    dtypes,
    float16,
    float32,
    float64,
    int8,
    int16,
    int32,
    int64,
    least_upper_dtype,
    uint8,
    uint32,
    upper_dtypes,
)
from mu.executor import Executor
from mu.executor.interpreter import materialize_view
from mu.nn import (
    Linear,
    Parameter,
    QuantizedKVCache,
    QuantizedLinear,
    StandardKVCache,
    dequantize_affine_4bit,
    make_kv_cache,
    quantize_affine_4bit,
)
from mu.region_groups import build_region
from mu.scheduler import Scheduler
from mu.storage import (
    Buffer,
    View,
    reshape_view,
    reshape_view_strides,
)
from mu.stitch import Node, Op, Stitch

from mu.device.metal import has_metal

METAL = has_metal()


def _run_backend(root, backend):
    stitch = Stitch(root.node)
    if backend == "interp":
        return Executor(stitch).run(), None
    groups = Scheduler(stitch, backend=backend).schedule()
    ex = Executor(stitch, backend=get_backend(backend))
    return ex.run_candidates(groups, backend=backend), ex


def _flat_values(handle):
    buf = handle.buffer if hasattr(handle, "buffer") else handle
    if isinstance(buf, View):
        buf = materialize_view(buf)
    if isinstance(buf, Buffer):
        return buf.to_list()
    return list(buf)


def test_uint8_uint32_buffer_and_from_bytes_preserve_exact_bytes():
    for dtype, values, raw in (
        (uint8, [0, 1, 127, 255], bytes([0, 1, 127, 255])),
        (
            uint32,
            [0, 1, 70000, 0xFFFFFFFF],
            bytes.fromhex("000000000100000070110100ffffffff"),
        ),
    ):
        buf = Buffer(values, dtype)
        assert buf.dtype is dtype
        assert buf.nbytes == len(values) * dtype.itemsize
        assert bytes(buf.data) == raw
        assert buf.to_list() == values
        tensor = Tensor.from_bytes(raw, (2, 2), dtype)
        assert tensor.dtype is dtype
        assert tensor.buffer.nbytes == len(raw)
        assert tensor.data == values
        nested = Tensor([[values[0], values[1]], [values[2], values[3]]], dtype=dtype)
        assert nested.data == values
        with pytest.raises(ValueError, match="do not fill"):
            Tensor.from_bytes(raw[:-1], (2, 2), dtype)


def test_unsigned_promotion_is_total_lossless_and_associative():
    assert upper_dtypes(uint8) == {
        uint8,
        uint32,
        int32,
        int64,
        float16,
        bfloat16,
        float32,
        float64,
    }
    assert upper_dtypes(uint32) == {uint32, int64, float64}
    expected = {
        (uint8, int8): int32,
        (uint8, uint32): uint32,
        (uint32, int32): int64,
        (uint32, float16): float64,
        (uint32, bfloat16): float64,
        (uint32, float32): float64,
        (uint8, float16): float16,
        (uint8, bfloat16): bfloat16,
        (uint8, float32): float32,
    }
    for (a, b), want in expected.items():
        assert least_upper_dtype(a, b) is want, (a, b)
        assert least_upper_dtype(b, a) is want, (b, a)
    all_dtypes = [
        bool_dtype,
        int8,
        uint8,
        int16,
        int32,
        uint32,
        int64,
        float16,
        bfloat16,
        float32,
        float64,
    ]
    for a in all_dtypes:
        assert least_upper_dtype(a, a) is a
        for b in all_dtypes:
            assert least_upper_dtype(a, b) is least_upper_dtype(b, a)
            for c in all_dtypes:
                assert least_upper_dtype(least_upper_dtype(a, b), c) is (
                    least_upper_dtype(a, least_upper_dtype(b, c))
                )


def test_unsigned_tensors_reject_arithmetic_comparison_reduction_and_matmul():
    x = Tensor([1, 2, 3], dtype=dtypes.uint8)
    y = Tensor([1, 2, 3], dtype=dtypes.uint8)
    z = Tensor([1, 2, 3], dtype=dtypes.uint32)
    f = Tensor([1.0, 2.0, 3.0])
    for op in (
        lambda: x + 1,
        lambda: 1 + x,
        lambda: x - 1,
        lambda: 1 - x,
        lambda: x * 2,
        lambda: 2 * x,
        lambda: x / 2,
        lambda: 2 / x,
        lambda: x + y,
        lambda: f + x,
        lambda: x.eq(1),
        lambda: x.eq(y),
        lambda: x.sum(),
        lambda: x.max(),
        lambda: x.mean(),
        lambda: x.matmul(x),
        lambda: z + 1,
        lambda: z * f,
        lambda: z.sum(),
        lambda: z.matmul(z),
    ):
        with pytest.raises(TypeError, match="unsigned"):
            op()
    # Views are allowed for unsigned storage.
    assert x.reshape(3, 1).shape == (3, 1)
    assert x.unsqueeze(0).shape == (1, 3)
    assert x.narrow(0, 1, 2).shape == (2,)


def test_symbolic_make_expr_and_trailing_reshape():
    B = Var("B", lo=1, hi=4)
    H = Var("H", lo=1, hi=4)
    L = Var("L", lo=1, hi=8)
    assert make_expr("mul", (B, make_expr("mul", (H, L)))) == make_expr(
        "mul", (B, H, L)
    )
    assert (B * 2) * 3 == B * 6
    n_groups, group = 2, 4
    D = n_groups * group
    old_shape = (2, 3, L, n_groups, group)
    new_shape = (2, 3, L, D)
    assert prod(old_shape) == prod(new_shape)
    old_strides = strides_for_shape(old_shape)
    new_strides = strides_for_shape(new_shape)
    assert is_contiguous(old_shape, old_strides)
    assert is_contiguous(new_shape, new_strides)
    assert reshape_view_strides(old_shape, old_strides, new_shape) == new_strides
    assert reshape_view_strides(new_shape, new_strides, old_shape) == old_strides

    buf = Buffer([0.0] * (2 * 3 * 9 * n_groups * group), dtypes.float32)
    view = reshape_view(buf, old_shape, old_strides, 0, new_shape)
    assert view.shape == new_shape
    assert view.strides == new_strides
    assert resolve_shape(view.shape, {"L": 5}) == (2, 3, 5, D)

    node = Node(
        op=Op.INPUT,
        inputs=[],
        shape=old_shape,
        dtype=dtypes.float32,
        value=buf,
    )
    tensor = Tensor(
        node=node,
        shape=old_shape,
        dtype=dtypes.float32,
        buffer=buf,
        strides=old_strides,
    )
    reshaped = tensor.reshape(2, 3, L, D)
    assert reshaped.node.op is Op.RESHAPE
    assert reshaped.shape == new_shape


def test_cast_float32_uint8_semantics_and_matrix():
    values = [
        float("nan"),
        -1.0,
        -0.0,
        0.0,
        0.5,
        1.5,
        2.5,
        3.5,
        127.5,
        254.5,
        255.0,
        300.0,
        float("inf"),
        float("-inf"),
    ]
    expected = [0, 0, 0, 0, 0, 2, 2, 4, 128, 254, 255, 255, 255, 0]
    for backend in ("interp", "c", "metal"):
        if backend == "metal" and not METAL:
            continue
        x = Tensor(values)
        casted = x.cast(dtypes.uint8)
        out, ex = _run_backend(casted, backend)
        assert out.dtype is dtypes.uint8
        assert out.buffer.nbytes == len(values)
        assert _flat_values(out) == expected
        if ex is not None:
            assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0
        roundtrip = x.cast(dtypes.uint8).cast(dtypes.float32)
        back, ex = _run_backend(roundtrip, backend)
        assert back.dtype is dtypes.float32
        assert _flat_values(back) == [float(v) for v in expected]
        if ex is not None:
            assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0

    # uint8 -> float32 exact widen.
    raw = Tensor.from_bytes(bytes([0, 1, 127, 255]), (4,), dtypes.uint8)
    for backend in ("interp", "c"):
        out, _ = _run_backend(raw.cast(dtypes.float32), backend)
        assert _flat_values(out) == [0.0, 1.0, 127.0, 255.0]

    x = Tensor([1.0, 2.0])
    with pytest.raises(NotImplementedError, match="uint32"):
        x.cast(dtypes.uint32)
    with pytest.raises(NotImplementedError, match="uint32"):
        Tensor([1], dtype=dtypes.uint32).cast(dtypes.float32)
    with pytest.raises(NotImplementedError, match="uint8"):
        Tensor([1.0], dtype=dtypes.float16).cast(dtypes.uint8)
    with pytest.raises(NotImplementedError, match="uint8"):
        Tensor([1.0], dtype=dtypes.bfloat16).cast(dtypes.uint8)
    with pytest.raises(NotImplementedError, match="uint8"):
        Tensor([1], dtype=dtypes.uint8).cast(dtypes.float16)
    with pytest.raises(NotImplementedError, match="uint8"):
        Tensor([1], dtype=dtypes.uint8).cast(dtypes.bfloat16)
    with pytest.raises(NotImplementedError, match="uint8"):
        Tensor([1], dtype=dtypes.uint8).cast(dtypes.int32)
    with pytest.raises(RuntimeError, match="grad"):
        Tensor([1.0], requires_grad=True).cast(dtypes.uint8)
    with no_grad():
        gradless = Tensor([1.0], requires_grad=True).cast(dtypes.uint8)
        assert gradless.requires_grad is False


def test_uint8_compiled_views_pad_and_slice_write_preserve_bytes():
    for backend in ("c", "metal"):
        if backend == "metal" and not METAL:
            continue
        src = Tensor.from_bytes(bytes([0, 1, 127, 128, 255, 42]), (2, 3), dtypes.uint8)
        padded, ex = _run_backend(src.pad(0, 1, 4), backend)
        assert _flat_values(padded) == [0, 0, 0, 0, 1, 127, 128, 255, 42, 0, 0, 0]
        assert ex is not None and ex.interp_nodes == 0 and ex.metal_fallbacks == 0

        state = Tensor.zeros((2, 4), dtype=dtypes.uint8, backend=backend)
        patch = Tensor.from_bytes(
            bytes([200, 1, 2, 250, 251, 252]), (2, 3), dtypes.uint8
        )
        with inference_mode():
            written = state.slice_write(patch, 1, 1)
        out, ex = _run_backend(written, backend)
        assert bytes(state.buffer.data) == bytes([0, 200, 1, 2, 0, 250, 251, 252])
        assert ex is not None and ex.interp_nodes == 0 and ex.metal_fallbacks == 0

        # A strided uint8 view materializes through the compiled copy path.
        view = src.permute(1, 0)
        copied, ex = _run_backend(view, backend)
        vals = _flat_values(copied)
        assert vals == [0, 128, 1, 255, 127, 42]
        if ex is not None:
            assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0


def _region_for(root):
    stitch = Stitch(root.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = {}
    for node in stitch.topo_sort():
        if node.op in (Op.INPUT, Op.CONST):
            values[node] = ex._execute_node(node, values)
    compute = [n for n in groups[0].nodes if n.op not in (Op.INPUT, Op.CONST)]
    return build_region(compute, root.node, lambda n: ex._resolve_for_kernel(n, values))


def test_cast_helper_does_not_change_fp32_sources():
    a = Tensor([1.0, 2.0])
    b = Tensor([3.0, 4.0])
    fp32_region = _region_for(a * b + a)
    assert "mu_f32_to_u8" not in lower_c(fp32_region)
    assert "mu_f32_to_u8" not in lower_metal(fp32_region).source

    u8_region = _region_for(Tensor([1.0, 2.0]).cast(dtypes.uint8))
    assert "mu_f32_to_u8" in lower_c(u8_region)
    assert "mu_f32_to_u8" in lower_metal(u8_region).source


def test_quantize_dequantize_affine_4bit_nibble_packing_and_roundtrip():
    group_size = 32
    row1 = [float(i % 16) for i in range(group_size)]
    row2 = [float(15 - (i % 16)) for i in range(group_size)]
    weight = Tensor([row1, row2], dtype=dtypes.float32)
    weight_q, scales, biases = quantize_affine_4bit(
        weight, group_size=group_size, scale_dtype=dtypes.float32
    )
    assert weight_q.dtype is dtypes.uint32
    assert weight_q.shape == (2, 4)
    assert weight_q.buffer.backend == "c"
    assert scales.dtype is dtypes.float32 and biases.dtype is dtypes.float32
    assert scales.shape == (2, 1) and biases.shape == (2, 1)
    assert scales.tolist() == [[1.0], [1.0]]
    assert biases.tolist() == [[0.0], [0.0]]
    expected_words_row1 = [
        sum(((i + 8 * w) % 16) << (4 * i) for i in range(8)) for w in range(4)
    ]
    expected_words_row2 = [
        sum((15 - ((i + 8 * w) % 16)) << (4 * i) for i in range(8)) for w in range(4)
    ]
    assert weight_q.tolist() == [expected_words_row1, expected_words_row2]

    deq = dequantize_affine_4bit(weight_q, scales, biases, group_size=group_size)
    assert deq.dtype is dtypes.float32
    assert deq.shape == (2, group_size)
    assert deq.buffer.backend == "c"
    assert deq.requires_grad is False
    assert deq.tolist() == [row1, row2]

    # Rounding ties-to-even: 2.5 -> 2, 3.5 -> 4, and clamp edges.
    tie_row = [0.0, 2.5, 3.5, 15.0] + [0.0] * (group_size - 4)
    tie_w = Tensor([tie_row], dtype=dtypes.float32)
    tie_wq, tie_s, tie_b = quantize_affine_4bit(
        tie_w, group_size=group_size, scale_dtype=dtypes.float32
    )
    assert tie_s.tolist() == [[1.0]] and tie_b.tolist() == [[0.0]]
    nibbles = [(tie_wq.tolist()[0][k // 8] >> (4 * (k % 8))) & 0xF for k in range(8)]
    assert nibbles[:4] == [0, 2, 4, 15]

    # Non-default scale dtypes and bf16/fp16 round-trip shape.
    for scale_dtype in (dtypes.float16, dtypes.bfloat16):
        w = Tensor(
            np.linspace(-1.0, 1.0, 2 * 64, dtype=np.float32).reshape(2, 64).tolist()
        )
        wq, s, b = quantize_affine_4bit(w, group_size=64, scale_dtype=scale_dtype)
        assert s.dtype is scale_dtype and b.dtype is scale_dtype
        dq = dequantize_affine_4bit(wq, s, b, group_size=64)
        assert dq.shape == (2, 64) and dq.dtype is dtypes.float32
        assert np.allclose(
            np.asarray(dq.tolist(), dtype=np.float32),
            np.asarray(w.tolist(), dtype=np.float32),
            atol=0.3,
        )


def test_quantized_linear_validation_bytes_and_from_linear():
    with pytest.raises(ValueError):
        QuantizedLinear(32, 4, bits=3)
    with pytest.raises(ValueError):
        QuantizedLinear(32, 4, group_size=16)
    with pytest.raises(ValueError):
        QuantizedLinear(30, 4, group_size=32)
    with pytest.raises(ValueError):
        QuantizedLinear(0, 4)
    with pytest.raises(ValueError):
        QuantizedLinear(32, 0)
    with pytest.raises(TypeError):
        QuantizedLinear(32, 4, dtype="float16")
    with pytest.raises(ValueError):
        QuantizedLinear(32, 4, dtype=dtypes.float64)

    for backend in ("c", "metal"):
        if backend == "metal" and not METAL:
            continue
        layer = QuantizedLinear(
            64, 8, group_size=32, dtype=dtypes.float16, backend=backend
        )
        assert layer.in_features == 64 and layer.out_features == 8
        assert layer.group_size == 32 and layer.bits == 4
        assert layer.dtype is dtypes.float16 and layer.backend == backend
        assert layer.weight.dtype is dtypes.uint32
        assert layer.weight.shape == (8, 8)
        assert layer.scales.dtype is dtypes.float16
        assert layer.scales.shape == (8, 2)
        assert layer.biases.shape == (8, 2)
        assert layer.bias is None
        assert layer.weight.requires_grad is False
        assert not isinstance(layer.weight, Parameter)
        for t in (layer.weight, layer.scales, layer.biases):
            assert t.buffer.backend == backend
        assert layer.weight.tolist() == [[0] * 8 for _ in range(8)]
        assert layer.scales.tolist() == [[0.0, 0.0] for _ in range(8)]
        assert {name for name, _ in layer.named_parameters()} >= {
            "weight",
            "scales",
            "biases",
        }

    # Exact 4.5-bit memory ratio for fp16/bf16 scales & biases.
    for dtype in (dtypes.float16, dtypes.bfloat16):
        q = QuantizedLinear(128, 128, group_size=64, dtype=dtype)
        lin = Linear(128, 128, bias=False, dtype=dtype)
        q_bytes = (
            q.weight.buffer.nbytes + q.scales.buffer.nbytes + q.biases.buffer.nbytes
        )
        expected = (128 * (128 // 8) * 4) + 2 * (128 * (128 // 64) * 2)
        assert q_bytes == expected
        assert q_bytes <= 0.282 * lin.weight.buffer.nbytes

    # from_linear does not mutate and preserves transpose/bias/backend.
    for backend in ("c", "metal"):
        if backend == "metal" and not METAL:
            continue
        random.seed(17)
        linear = Linear(32, 4, bias=True, backend=backend, dtype=dtypes.float32)
        before_weight = np.asarray(linear.weight.tolist(), dtype=np.float32).copy()
        before_bias = np.asarray(linear.bias.tolist(), dtype=np.float32).copy()
        quantized = QuantizedLinear.from_linear(linear, group_size=32)
        assert quantized is not linear
        assert isinstance(quantized, QuantizedLinear)
        assert quantized.in_features == 32 and quantized.out_features == 4
        assert quantized.weight.dtype is dtypes.uint32
        assert quantized.weight.shape == (4, 4)
        assert quantized.scales.shape == (4, 1)
        assert quantized.bias is not None
        assert quantized.bias.requires_grad is False
        assert quantized.weight.buffer.backend == backend
        assert quantized.scales.buffer.backend == backend
        assert quantized.biases.buffer.backend == backend
        assert quantized.bias.buffer.backend == backend
        assert np.array_equal(
            np.asarray(linear.weight.tolist(), dtype=np.float32), before_weight
        )
        assert np.array_equal(
            np.asarray(linear.bias.tolist(), dtype=np.float32), before_bias
        )
        assert quantized.bias.tolist() == linear.bias.tolist()

        transposed = Tensor(
            [list(col) for col in zip(*linear.weight.tolist())],
            dtype=linear.weight.dtype,
        )
        wq, s, b = quantize_affine_4bit(
            transposed,
            group_size=32,
            scale_dtype=linear.weight.dtype,
        )
        assert quantized.weight.tolist() == wq.tolist()
        assert quantized.scales.tolist() == s.tolist()
        assert quantized.biases.tolist() == b.tolist()


def _skip_metal(backend):
    if backend == "metal" and not METAL:
        pytest.skip("Metal device/runtime unavailable")


def _qmatmul_inputs(rng, out_features, in_features, group_size, dtype=dtypes.float32):
    weight = Tensor(
        rng.standard_normal((out_features, in_features)).astype(np.float32).tolist(),
        dtype=dtypes.float32,
    )
    weight_q, scales, biases = quantize_affine_4bit(
        weight, group_size=group_size, scale_dtype=dtype
    )
    deq = dequantize_affine_4bit(weight_q, scales, biases, group_size=group_size)
    return weight_q, scales, biases, np.asarray(deq.tolist(), dtype=np.float32)


def test_qmatmul_graph_validation_and_autograd_guard():
    rng = np.random.default_rng(7)
    K = 32
    group_size = 32
    N = 3
    weight_q, scales, biases, _ = _qmatmul_inputs(rng, N, K, group_size)
    x = Tensor(rng.standard_normal((2, K)).astype(np.float32).tolist())

    out = x.qmatmul(weight_q, scales, biases, group_size=group_size)
    assert out.node.op is Op.QMATMUL
    assert out.node.arg == (4, group_size)
    assert out.shape == (2, N)
    assert out.dtype is dtypes.float32
    assert out.requires_grad is False

    with pytest.raises(ValueError, match="bits"):
        x.qmatmul(weight_q, scales, biases, group_size=group_size, bits=3)
    with pytest.raises(ValueError, match="group_size"):
        x.qmatmul(weight_q, scales, biases, group_size=16)
    with pytest.raises(ValueError, match="float32/float16/bfloat16"):
        Tensor(x.tolist(), dtype=dtypes.float64).qmatmul(
            weight_q, scales, biases, group_size=group_size
        )
    with pytest.raises(ValueError, match="rank"):
        Tensor([1.0, 2.0]).qmatmul(weight_q, scales, biases, group_size=group_size)
    with pytest.raises(ValueError, match="uint32"):
        x.qmatmul(scales, scales, biases, group_size=group_size)
    with pytest.raises(ValueError, match="scales dtype"):
        x.qmatmul(
            weight_q,
            scales.cast(dtypes.float16),
            biases,
            group_size=group_size,
        )
    with pytest.raises(ValueError, match="biases dtype"):
        x.qmatmul(
            weight_q,
            scales,
            biases.cast(dtypes.float16),
            group_size=group_size,
        )
    with pytest.raises(ValueError, match="weight_q shape"):
        x.qmatmul(
            Tensor.zeros(3, K // 8 + 1, dtype=dtypes.uint32),
            scales,
            biases,
            group_size=group_size,
        )
    with pytest.raises(ValueError, match="scales/biases shapes"):
        x.qmatmul(
            weight_q,
            Tensor.zeros(N, 2, dtype=dtypes.float32),
            biases,
            group_size=group_size,
        )
    with pytest.raises(ValueError, match="divisible"):
        x.qmatmul(weight_q, scales, biases, group_size=64)
    with pytest.raises(TypeError, match="weight_q"):
        x.qmatmul([[0]], scales, biases)
    with pytest.raises(TypeError, match="scales"):
        x.qmatmul(weight_q, [], biases)
    with pytest.raises(TypeError, match="biases"):
        x.qmatmul(weight_q, scales, [])

    grad_x = Tensor(
        rng.standard_normal((2, K)).astype(np.float32).tolist(), requires_grad=True
    )
    with pytest.raises(RuntimeError, match="grad"):
        grad_x.qmatmul(weight_q, scales, biases, group_size=group_size)
    with no_grad():
        gradless = grad_x.qmatmul(weight_q, scales, biases, group_size=group_size)
        assert gradless.requires_grad is False

    # Backing buffer may be unrealized at graph construction.
    lazy_x = Tensor.zeros((2, K), dtype=dtypes.float32) + 0.0
    assert lazy_x.buffer is None
    lazy_out = lazy_x.qmatmul(weight_q, scales, biases, group_size=group_size)
    assert lazy_out.node.op is Op.QMATMUL

    if METAL:
        metal_weight_q = Tensor.zeros(
            weight_q.shape, dtype=dtypes.uint32, backend="metal"
        )
        with pytest.raises(ValueError, match="backend"):
            x.qmatmul(metal_weight_q, scales, biases, group_size=group_size)


def test_qmatmul_execution_rejects_mixed_backend_tags():
    if not METAL:
        pytest.skip("Metal device/runtime unavailable")
    K = 32
    N = 2
    G = 32
    weight_q = Tensor.zeros((N, K // 8), dtype=dtypes.uint32, backend="metal")
    scales = Tensor.zeros((N, 1), dtype=dtypes.float32, backend="metal")
    biases = Tensor.zeros((N, 1), dtype=dtypes.float32, backend="metal")
    # x is computed lazily, so graph-time validation has no tag for it.
    lazy_x = Tensor.zeros((1, K), dtype=dtypes.float32) + 0.0
    out = lazy_x.qmatmul(weight_q, scales, biases, group_size=G)
    stitch = Stitch(out.node)
    groups = Scheduler(stitch, backend="c").schedule()
    with pytest.raises(ValueError, match="backend"):
        Executor(stitch, backend="c").run_candidates(groups, backend="c")


@pytest.mark.parametrize("backend", ["c", "metal"])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_qmatmul_static_2d_and_batched_parity(backend, group_size):
    _skip_metal(backend)
    rng = np.random.default_rng(100 + group_size)
    K = 128
    N = 5
    weight_q, scales, biases, deq = _qmatmul_inputs(rng, N, K, group_size)
    for shape in ((2, K), (2, 3, K)):
        x_np = (0.5 * rng.standard_normal(shape)).astype(np.float32)
        x = Tensor(x_np.tolist(), dtype=dtypes.float32)
        out = x.qmatmul(weight_q, scales, biases, group_size=group_size)
        assert out.shape == (*shape[:-1], N)
        handle, ex = _run_backend(out, backend)
        assert handle.dtype is dtypes.float32
        assert ex is not None
        assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0
        assert ex.stats["launches"] == 1
        got = np.asarray(_flat_values(handle), dtype=np.float32).reshape(-1, N)
        ref = x_np.reshape(-1, K) @ deq.T
        assert np.allclose(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_qmatmul_strided_2d_input_parity(backend):
    _skip_metal(backend)
    rng = np.random.default_rng(21)
    K = 64
    N = 4
    G = 32
    weight_q, scales, biases, deq = _qmatmul_inputs(rng, N, K, G)
    base_np = rng.standard_normal((K, 3)).astype(np.float32)
    base = Tensor(base_np.tolist(), dtype=dtypes.float32)
    x = base.permute(1, 0)
    out = x.qmatmul(weight_q, scales, biases, group_size=G)
    handle, ex = _run_backend(out, backend)
    assert ex is not None and ex.interp_nodes == 0 and ex.metal_fallbacks == 0
    got = np.asarray(_flat_values(handle), dtype=np.float32).reshape(3, N)
    ref = base_np.T @ deq.T
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", ["c", "metal"])
@pytest.mark.parametrize("dtype", [dtypes.float16, dtypes.bfloat16])
def test_qmatmul_half_dtype_parity(backend, dtype):
    _skip_metal(backend)
    if backend == "metal" and dtype is dtypes.bfloat16:
        from mu.backends.metal import MetalBackend

        if not MetalBackend().supports_bfloat16:
            pytest.skip("Metal bfloat16 unsupported")
    rng = np.random.default_rng(31)
    K = 64
    N = 4
    G = 32
    weight_q, scales, biases, deq = _qmatmul_inputs(rng, N, K, G, dtype=dtype)
    x_np = (0.25 * rng.standard_normal((2, 3, K))).astype(np.float32)
    x = Tensor(x_np.tolist(), dtype=dtype)
    out = x.qmatmul(weight_q, scales, biases, group_size=G)
    handle, ex = _run_backend(out, backend)
    assert handle.dtype is dtype
    assert ex is not None and ex.interp_nodes == 0 and ex.metal_fallbacks == 0
    got = np.asarray(_flat_values(handle), dtype=np.float32).reshape(-1, N)
    ref = np.asarray(x.tolist(), dtype=np.float32).reshape(-1, K) @ deq.T
    if dtype is dtypes.float16:
        assert np.allclose(got, ref, rtol=2e-3, atol=2e-3)
    else:
        assert np.allclose(got, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_qmatmul_symbolic_m_parity(backend):
    _skip_metal(backend)
    rng = np.random.default_rng(41)
    K = 64
    N = 4
    G = 32
    H = Var("H", lo=1, hi=5)
    weight_q, scales, biases, deq = _qmatmul_inputs(rng, N, K, G)
    x_np = (0.5 * rng.standard_normal((5, K))).astype(np.float32)
    buf = Buffer(x_np.ravel().tolist(), dtypes.float32)
    node = Node(op=Op.INPUT, inputs=[], shape=(H, K), dtype=dtypes.float32, value=buf)
    x = Tensor(node=node, shape=(H, K), dtype=dtypes.float32, buffer=buf)
    out = x.qmatmul(weight_q, scales, biases, group_size=G)
    assert out.shape == (H, N)
    stitch = Stitch(out.node)
    groups = Scheduler(stitch, backend=backend).schedule()
    for value in (2, 5):
        ex = Executor(stitch, backend=get_backend(backend))
        handle = ex.run_candidates(groups, backend=backend, sym_env={"H": value})
        assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0
        got = np.asarray(_flat_values(handle), dtype=np.float32).reshape(value, N)
        ref = x_np[:value] @ deq.T
        assert np.allclose(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_qmatmul_zero_full_matrix_allocation_stats_and_program_replay(backend):
    _skip_metal(backend)
    rng = np.random.default_rng(51)
    G = 32
    K = 128
    N = 6
    M = 3
    weight_q, scales, biases, deq = _qmatmul_inputs(rng, N, K, G)
    x_np = (0.5 * rng.standard_normal((M, K))).astype(np.float32)
    x = Tensor(x_np.tolist(), dtype=dtypes.float32)
    out = x.qmatmul(weight_q, scales, biases, group_size=G)
    stitch = Stitch(out.node)
    groups = Scheduler(stitch, backend=backend).schedule()
    backend_obj = get_backend(backend)
    ex = Executor(stitch, backend=backend_obj)
    program = ex.capture(groups)
    assert len(program.calls) == 1
    assert program.calls[0].artifact.region.name == "qmatmul"
    full_bytes = N * K * x.dtype.itemsize
    assert all(slot.nbytes < full_bytes for slot in program.plan.slots)
    assert ex.peak_live_bytes < full_bytes
    read_bytes = (
        x.buffer.nbytes
        + weight_q.buffer.nbytes
        + scales.buffer.nbytes
        + biases.buffer.nbytes
    )
    assert ex.stats["bytes_read"] == read_bytes
    assert ex.stats["bytes_written"] == M * N * x.dtype.itemsize
    assert ex.stats["launches"] == 1

    ex2 = Executor(stitch, backend=backend_obj)
    handle = ex2.run_candidates(groups, backend=backend)
    assert ex2.interp_nodes == 0 and ex2.metal_fallbacks == 0
    assert ex2.peak_live_bytes < full_bytes
    assert ex2.stats["bytes_read"] == read_bytes
    assert ex2.stats["bytes_written"] == M * N * x.dtype.itemsize
    assert ex2.stats["launches"] == 1
    got = np.asarray(_flat_values(handle), dtype=np.float32).reshape(M, N)
    assert np.allclose(got, x_np @ deq.T, rtol=1e-4, atol=1e-4)

    bindings = {slot: node.value for node, slot in program.input_slots.items()}
    program.replay(bindings)
    assert np.allclose(
        np.asarray(program.value(out.node).to_list(), dtype=np.float32).reshape(M, N),
        x_np @ deq.T,
        rtol=1e-4,
        atol=1e-4,
    )


def test_qmatmul_program_replay_validates_backend_before_dispatch(monkeypatch):
    if not METAL:
        pytest.skip("Metal device/runtime unavailable")
    rng = np.random.default_rng(61)
    G = 32
    K = 32
    N = 2
    weight_q, scales, biases, _ = _qmatmul_inputs(rng, N, K, G)
    x = Tensor(rng.standard_normal((1, K)).astype(np.float32).tolist())
    out = x.qmatmul(weight_q, scales, biases, group_size=G)
    stitch = Stitch(out.node)
    groups = Scheduler(stitch, backend="c").schedule()
    program = Executor(stitch, backend="c").capture(groups)
    bindings = {slot: node.value for node, slot in program.input_slots.items()}
    weight_slot = program.input_slots[weight_q.node]
    bindings[weight_slot] = Tensor.zeros(
        weight_q.shape, dtype=dtypes.uint32, backend="metal"
    ).buffer
    calls = {"count": 0}

    def fake_replay(*args, **kwargs):
        calls["count"] += 1

    monkeypatch.setattr(program.runner, "replay", fake_replay)
    with pytest.raises(ValueError, match="backend"):
        program.replay(bindings)
    assert calls["count"] == 0


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_quantized_linear_forward_matches_dequant_oracle(backend):
    _skip_metal(backend)
    rng = np.random.default_rng(71)
    random.seed(5)
    linear = Linear(64, 5, bias=True, backend=backend, dtype=dtypes.float32)
    qlinear = QuantizedLinear.from_linear(linear, group_size=32)
    x_np = (0.5 * rng.standard_normal((4, 64))).astype(np.float32)
    host_x = Tensor(x_np.tolist(), dtype=dtypes.float32)
    x = Tensor.zeros((4, 64), dtype=dtypes.float32, backend=backend)
    x.copy_(host_x)
    out = qlinear(x)
    handle, ex = _run_backend(out, backend)
    assert out.shape == (4, 5) and handle.dtype is dtypes.float32
    assert ex is not None and ex.interp_nodes == 0 and ex.metal_fallbacks == 0
    deq = dequantize_affine_4bit(
        qlinear.weight,
        qlinear.scales,
        qlinear.biases,
        group_size=qlinear.group_size,
    )
    expected = x_np @ np.asarray(deq.tolist(), dtype=np.float32).T
    expected = expected + np.asarray(qlinear.bias.tolist(), dtype=np.float32)
    got = np.asarray(_flat_values(handle), dtype=np.float32).reshape(4, 5)
    assert np.allclose(got, expected, rtol=1e-4, atol=1e-4)


def test_quantized_kv_cache_state_nbytes_shapes_and_factory():
    for dtype in (dtypes.float32, dtypes.float16, dtypes.bfloat16):
        for group_size in (16, 64):
            quantized = QuantizedKVCache(
                2,
                1,
                2,
                64,
                8,
                group_size=group_size,
                dtype=dtype,
                backend="c",
            )
            standard = StandardKVCache(2, 1, 2, 64, 8, dtype=dtype, backend="c")
            expected = (
                standard.state_nbytes
                * (1 + 2 * dtype.itemsize / group_size)
                / dtype.itemsize
            )
            assert quantized.state_nbytes == expected
            assert standard.state_nbytes == 2 * 2 * (2 * 8 * 64 * dtype.itemsize)
            if dtype is dtypes.float16 and group_size == 16:
                assert quantized.state_nbytes * 8 == standard.state_nbytes * 5
            if dtype is dtypes.float16 and group_size == 64:
                assert quantized.state_nbytes == standard.state_nbytes * 0.53125
            assert quantized.k_q[0].shape == (
                1,
                2,
                8,
                64 // group_size,
                group_size,
            )
            assert quantized.num_layers == 2
            assert quantized.batch_size == 1
            assert quantized.max_seq_len == 8
            assert quantized.seq_len == 0
            assert quantized.group_size == group_size
            assert quantized.n_groups == 64 // group_size
            for group in (
                quantized.k_q,
                quantized.v_q,
                quantized.k_scales,
                quantized.v_scales,
                quantized.k_biases,
                quantized.v_biases,
            ):
                assert isinstance(group, tuple) and len(group) == 2
                for tensor in group:
                    assert tensor.buffer is not None
                    assert tensor.buffer.backend == "c"
                    assert tensor.dtype is (
                        dtypes.uint8
                        if group in (quantized.k_q, quantized.v_q)
                        else dtype
                    )
            for tensor in quantized.k_q + quantized.v_q:
                assert tensor.shape == (1, 2, 8, 64 // group_size, group_size)
            for tensor in (
                quantized.k_scales
                + quantized.v_scales
                + quantized.k_biases
                + quantized.v_biases
            ):
                assert tensor.shape == (1, 2, 8, 64 // group_size)
            with pytest.raises(AttributeError):
                quantized.k_q = ()  # type: ignore[misc]

    q8 = make_kv_cache(
        "q8",
        num_layers=1,
        batch_size=1,
        num_kv_heads=1,
        head_dim=64,
        max_seq_len=4,
    )
    assert isinstance(q8, QuantizedKVCache)
    assert q8.dtype is dtypes.float16 and q8.group_size == 64
    assert q8.k_q[0].shape == (1, 1, 4, 1, 64)
    standard = make_kv_cache(
        "standard",
        num_layers=1,
        batch_size=1,
        num_kv_heads=1,
        head_dim=4,
        max_seq_len=4,
    )
    assert isinstance(standard, StandardKVCache)
    with pytest.raises(ValueError, match="unknown"):
        make_kv_cache("bogus")

    for bad_dim in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive int"):
            QuantizedKVCache(bad_dim, 1, 1, 64, 8)
        with pytest.raises(ValueError, match="positive int"):
            QuantizedKVCache(1, bad_dim, 1, 64, 8)
        with pytest.raises(ValueError, match="positive int"):
            QuantizedKVCache(1, 1, bad_dim, 64, 8)
        with pytest.raises(ValueError, match="positive int"):
            QuantizedKVCache(1, 1, 1, bad_dim, 8)
        with pytest.raises(ValueError, match="positive int"):
            QuantizedKVCache(1, 1, 1, 64, bad_dim)
    for bad_group in (0, -8, True, 1.5):
        with pytest.raises(ValueError, match="group_size"):
            QuantizedKVCache(1, 1, 1, 64, 8, group_size=bad_group)
    with pytest.raises(ValueError, match="divisible"):
        QuantizedKVCache(1, 1, 1, 12, 8, group_size=8)
    with pytest.raises(TypeError, match="dtype"):
        QuantizedKVCache(1, 1, 1, 64, 8, dtype="float16")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dtype"):
        QuantizedKVCache(1, 1, 1, 64, 8, dtype=dtypes.float64)
    cache = QuantizedKVCache(1, 1, 1, 16, 4, group_size=16, dtype=dtypes.float16)
    with pytest.raises(ValueError, match="advance"):
        cache.advance(-1)
    with pytest.raises(ValueError, match="advance"):
        cache.advance(True)
    cache.advance(4)
    with pytest.raises(ValueError, match="exceeds"):
        cache.advance(1)
    cache.reset()
    assert cache.seq_len == 0


@pytest.mark.parametrize("backend", ["interp", "c", "metal"])
def test_quantized_kv_cache_update_zero_span_roundtrip_and_state(backend):
    _skip_metal(backend)
    rng = np.random.default_rng(13)
    B, H, L, D, G, T = 1, 2, 8, 16, 16, 2
    cache_backend = "c" if backend == "interp" else backend
    cache = QuantizedKVCache(
        1, B, H, D, L, group_size=G, dtype=dtypes.float16, backend=cache_backend
    )
    k_np = rng.standard_normal((B, H, T, D)).astype(np.float16)
    v_np = rng.standard_normal((B, H, T, D)).astype(np.float16)
    # One constant group must reconstruct x_min exactly with no NaNs.
    k_np[0, 1, 0, :] = np.float16(0.5)
    v_np[0, 0, 1, :] = np.float16(-0.25)
    k = Tensor(k_np.astype(np.float32).tolist(), dtype=dtypes.float16)
    v = Tensor(v_np.astype(np.float32).tolist(), dtype=dtypes.float16)
    k_out, v_out = cache.update(0, k, v, pos=0)
    assert k_out.shape == (B, H, T, D)
    assert v_out.shape == (B, H, T, D)
    assert k_out.dtype is dtypes.float16 and v_out.dtype is dtypes.float16
    stitch = Stitch([k_out.node, v_out.node])
    if backend == "interp":
        results = Executor(stitch).run()
        ex = None
    else:
        groups = Scheduler(stitch, backend=backend).schedule()
        ex = Executor(
            stitch,
            backend=get_backend(backend),
            allow_f32_reduction_accum=True,
        )
        results = ex.run_candidates(groups, backend=backend)
        assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0
    k_at = np.asarray(_flat_values(results[k_out.node]), dtype=np.float32).reshape(
        B, H, T, D
    )
    v_at = np.asarray(_flat_values(results[v_out.node]), dtype=np.float32).reshape(
        B, H, T, D
    )
    assert np.all(np.isfinite(k_at)) and np.all(np.isfinite(v_at))
    assert np.all(k_at[0, 1, 0, :] == np.float32(0.5))
    assert np.all(v_at[0, 0, 1, :] == np.float32(-0.25))
    assert np.all(np.not_equal(k_at, k_np.astype(np.float32)) | np.isfinite(k_at))
    # Output equals host dequantization of the stored state buffers.
    for state_group, scales_group, biases_group, got in (
        (cache.k_q, cache.k_scales, cache.k_biases, k_at),
        (cache.v_q, cache.v_scales, cache.v_biases, v_at),
    ):
        q = np.asarray(state_group[0].buffer.to_list(), dtype=np.int32).reshape(
            B, H, L, 1, G
        )
        scales = np.asarray(scales_group[0].buffer.to_list(), dtype=np.float32).reshape(
            B, H, L, 1
        )
        biases = np.asarray(biases_group[0].buffer.to_list(), dtype=np.float32).reshape(
            B, H, L, 1
        )
        deq = (q.astype(np.float32) * scales[..., None] + biases[..., None]).reshape(
            B, H, L, D
        )
        assert np.allclose(got, deq[:, :, :T, :], rtol=0, atol=2e-3)
    assert cache.seq_len == 0

    # Validation matches StandardKVCache.
    other = dtypes.bfloat16
    with pytest.raises(TypeError, match="layer_idx"):
        cache.update(True, k, v)
    with pytest.raises(ValueError, match="layer_idx"):
        cache.update(1, k, v)
    with pytest.raises(TypeError, match="Tensor"):
        cache.update(0, [[0.0]], v)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="needs"):
        cache.update(0, Tensor.zeros((B, H, T), dtype=dtypes.float16), v)
    with pytest.raises(ValueError, match="does not match"):
        cache.update(0, Tensor.zeros((B, H + 1, T, D), dtype=dtypes.float16), v)
    bad = Tensor.zeros((B, H, T, D), dtype=other, backend=cache_backend)
    with pytest.raises(TypeError, match="dtype"):
        cache.update(0, k, bad)
