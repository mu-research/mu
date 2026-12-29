"""RMSNorm, SiLU/SwiGLU, RoPE, Tensor.pad, and zero-copy singleton views."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mu import Tensor
from mu.backends.c import runtime as c_runtime
from mu.backends.metal import MetalBackend
from mu.device.metal import has_metal
from mu.dim import Var
from mu.dtype import dtypes
from mu.executor import Executor
from mu.nn import RMSNorm, RoPE, SiLU, SwiGLU, silu
from mu.scheduler import Scheduler
from mu.storage import Buffer, View, materialize, reshape_view_strides
from mu.stitch import Node, Op, Stitch

METAL = has_metal()


def _skip_metal(backend: str) -> None:
    if backend == "metal" and not METAL:
        pytest.skip("Metal device/runtime unavailable")


def _run(root, backend: str, sym_env=None):
    stitch = Stitch(root)
    groups = Scheduler(stitch, backend=backend).schedule()
    if backend == "metal":
        ex = Executor(stitch, backend=MetalBackend(), allow_f32_reduction_accum=True)
    else:
        ex = Executor(stitch, backend=backend, allow_f32_reduction_accum=True)
    got = ex.run_candidates(groups, backend=backend, sym_env=sym_env)
    return got, ex


def _flat32(handle):
    buf = handle.buffer if hasattr(handle, "buffer") else handle
    if isinstance(buf, View):
        return np.asarray(materialize(buf), dtype=np.float32)
    return np.asarray(buf.to_list(), dtype=np.float32)


def _symbolic_float_input(shape, values):
    buf = Buffer([float(v) for v in values], dtypes.float32)
    node = Node(op=Op.INPUT, inputs=[], shape=shape, dtype=dtypes.float32, value=buf)
    return Tensor(node=node, shape=shape, dtype=dtypes.float32, buffer=buf)


def _tolerances(backend):
    if backend == "metal":
        return dict(rtol=1e-4, atol=1e-4)
    return dict(rtol=1e-5, atol=1e-5)


def _rms_norm_oracle(x, eps):
    x64 = np.asarray(x, dtype=np.float64)
    return x64 / np.sqrt((x64 * x64).mean(axis=-1, keepdims=True) + eps)


def _rope_oracle(x, pos, theta, head_dim):
    x64 = np.asarray(x, dtype=np.float64)
    t = x64.shape[-2]
    half = head_dim // 2
    inv = np.array(
        [theta ** (-2.0 * i / head_dim) for i in range(half)], dtype=np.float64
    )
    angles = np.arange(pos, pos + t, dtype=np.float64)[:, None] * inv[None, :]
    cos = np.cos(angles).astype(np.float32).astype(np.float64)
    sin = np.sin(angles).astype(np.float32).astype(np.float64)
    x1, x2 = x64[..., :half], x64[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return np.concatenate([y1, y2], axis=-1)


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_rmsnorm_parity_and_backend_tags(backend):
    _skip_metal(backend)
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((2, 3, 8)).astype(np.float32)
    x = Tensor(x_np.tolist())
    module = RMSNorm(8, eps=1e-5)
    assert module.weight.shape == (8,)
    assert np.array_equal(
        np.asarray(module.weight.data, dtype=np.float32), np.ones(8, dtype=np.float32)
    )
    out = module(x)
    got, ex = _run(out.node, backend)
    arr = _flat32(got).reshape(2, 3, 8)
    ref = _rms_norm_oracle(x_np, 1e-5)
    assert np.allclose(arr, ref, **_tolerances(backend))
    assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0

    x_arg = Tensor(x_np.tolist(), requires_grad=True)
    assert module(x_arg).shape == (2, 3, 8)


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_rmsnorm_symbolic_leading_dim(backend):
    _skip_metal(backend)
    s = Var("S", lo=1, hi=4)
    rng = np.random.default_rng(8)
    values = rng.standard_normal((4, 8)).astype(np.float32).reshape(-1)
    x = _symbolic_float_input((s, 8), values)
    module = RMSNorm(8, eps=1e-6)
    out = module(x)
    assert out.shape == (s, 8)
    for n in (1, 2, 4):
        got, ex = _run(out.node, backend, sym_env={"S": n})
        arr = _flat32(got).reshape(n, 8)
        ref = _rms_norm_oracle(values[: n * 8].reshape(n, 8), 1e-6)
        assert np.allclose(arr, ref, **_tolerances(backend))
        assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0


def test_backend_owned_parameters_for_nn_modules():
    if not METAL:
        pytest.skip("Metal device/runtime unavailable")
    rms = RMSNorm(8, backend="metal")
    assert rms.weight.buffer.backend == "metal"
    assert np.array_equal(
        np.asarray(rms.weight.data, dtype=np.float32), np.ones(8, dtype=np.float32)
    )
    mlp = SwiGLU(4, 6, backend="metal")
    for module in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
        assert module.weight.buffer.backend == "metal"
        assert module.bias is None


def test_rmsnorm_validation():
    with pytest.raises(ValueError, match="positive"):
        RMSNorm(0)
    with pytest.raises(ValueError, match="positive"):
        RMSNorm(4, eps=0.0)
    module = RMSNorm(4)
    with pytest.raises(ValueError, match="shape"):
        module(Tensor([[[1.0, 2.0, 3.0]]]))


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_silu_and_swiglu_parity_and_extremes(backend):
    _skip_metal(backend)
    values = np.array([-100.0, -3.0, -0.5, 0.0, 0.5, 3.0, 100.0], dtype=np.float32)
    x = Tensor(values.tolist())
    out = silu(x)
    got, ex = _run(out.node, backend)
    arr = _flat32(got)
    assert np.all(np.isfinite(arr))
    assert not np.any(np.isnan(arr))
    ref = np.array(
        [float(v) / (1.0 + math.exp(-float(v))) for v in values],
        dtype=np.float64,
    )
    assert np.allclose(arr, ref, **_tolerances(backend))
    assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0
    got_cls, _ = _run(SiLU()(x).node, backend)
    assert np.array_equal(_flat32(got_cls), arr)

    rng = np.random.default_rng(9)
    x_np = rng.standard_normal((2, 3, 4)).astype(np.float32)
    d_model, d_ff = 4, 6
    module = SwiGLU(d_model, d_ff, bias=False)
    assert module.gate_proj.bias is None
    assert module.up_proj.bias is None
    assert module.down_proj.bias is None
    w_gate = rng.standard_normal((4, 6)).astype(np.float32)
    w_up = rng.standard_normal((4, 6)).astype(np.float32)
    w_down = rng.standard_normal((6, 4)).astype(np.float32)
    module.gate_proj.weight.copy_(Tensor(w_gate.tolist()))
    module.up_proj.weight.copy_(Tensor(w_up.tolist()))
    module.down_proj.weight.copy_(Tensor(w_down.tolist()))
    sw_out = module(Tensor(x_np.tolist()))
    got, ex = _run(sw_out.node, backend)
    arr = _flat32(got).reshape(2, 3, 4)
    x64 = x_np.astype(np.float64)
    gate = x64 @ w_gate.astype(np.float64)
    up = x64 @ w_up.astype(np.float64)
    silu_ref = gate / (1.0 + np.exp(-gate))
    ref = (silu_ref * up) @ w_down.astype(np.float64)
    assert np.allclose(arr, ref, **_tolerances(backend))
    assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0


def test_rope_tables_validation_and_metadata():
    rope = RoPE(8, 16, theta=10000.0)
    assert len(rope._tables) == 2
    cos_table, sin_table = rope._tables
    assert cos_table.shape == (16, 4)
    assert sin_table.shape == (16, 4)
    assert cos_table.dtype is dtypes.float32
    assert sin_table.dtype is dtypes.float32
    assert cos_table.requires_grad is False and sin_table.requires_grad is False
    assert rope.parameters() == []
    assert rope.named_parameters() == []
    assert rope._tensors == {}
    assert cos_table.buffer.backend == "c"

    inv = [10000.0 ** (-2.0 * i / 8) for i in range(4)]
    cos_ref = np.array(
        [[math.cos(t * f) for f in inv] for t in range(16)], dtype=np.float32
    )
    sin_ref = np.array(
        [[math.sin(t * f) for f in inv] for t in range(16)], dtype=np.float32
    )
    assert np.array_equal(
        np.asarray(cos_table.tolist(), dtype=np.float32).reshape(16, 4), cos_ref
    )
    assert np.array_equal(
        np.asarray(sin_table.tolist(), dtype=np.float32).reshape(16, 4), sin_ref
    )

    with pytest.raises(NotImplementedError, match="interleaved"):
        RoPE(8, 16, interleaved=True)
    with pytest.raises(ValueError, match="even"):
        RoPE(7, 16)
    with pytest.raises(ValueError, match="positive"):
        RoPE(8, 0)
    with pytest.raises(ValueError, match="theta"):
        RoPE(8, 16, theta=0.0)
    with pytest.raises(ValueError, match="shape"):
        rope(Tensor([[[1.0, 2.0]]]))

    if METAL:
        metal_rope = RoPE(8, 16, backend="metal")
        mcos, msin = metal_rope._tables
        assert mcos.buffer.backend == "metal"
        assert msin.buffer.backend == "metal"
        assert np.array_equal(
            np.asarray(mcos.tolist(), dtype=np.float32).reshape(16, 4), cos_ref
        )
        assert np.array_equal(
            np.asarray(msin.tolist(), dtype=np.float32).reshape(16, 4), sin_ref
        )


@pytest.mark.parametrize("backend", ["c", "metal"])
@pytest.mark.parametrize("shape", [(2, 3, 5, 8), (4, 8), (1, 2, 1, 8)])
def test_rope_split_half_parity(backend, shape):
    _skip_metal(backend)
    rng = np.random.default_rng(10)
    x_np = rng.standard_normal(shape).astype(np.float32)
    x = Tensor(x_np.tolist())
    rope = RoPE(8, 16, theta=10000.0)
    pos = 2 if shape[-2] == 5 else 0
    out = rope(x, pos)
    assert out.shape == shape
    got, ex = _run(out.node, backend)
    arr = _flat32(got).reshape(shape)
    ref = _rope_oracle(x_np, pos, 10000.0, 8)
    assert np.allclose(arr, ref, **_tolerances(backend))
    assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_rope_symbolic_pos_capture_replay(backend):
    _skip_metal(backend)
    rng = np.random.default_rng(11)
    x_np = rng.standard_normal((1, 2, 1, 8)).astype(np.float32)
    x = Tensor(x_np.tolist())
    rope = RoPE(8, 16, theta=500000.0)
    pos = Var("pos", lo=0, hi=15)
    out = rope(x, pos)
    stitch = Stitch(out.node)
    groups = Scheduler(stitch, backend=backend).schedule()
    if backend == "metal":
        mb = MetalBackend()
        ex = Executor(stitch, backend=mb, allow_f32_reduction_accum=True)
    else:
        ex = Executor(stitch, backend=backend, allow_f32_reduction_accum=True)
    program = ex.capture(groups, sym_env={"pos": 0})
    bindings = {}
    for node, slot in program.input_slots.items():
        assert isinstance(node.value, Buffer)
        bindings[slot] = node.value
    compile_before = (
        mb.compile_count
        if backend == "metal"
        else c_runtime._DEVICE.compiler.compile_count
    )
    first_allocs = None
    for n in (0, 1, 5, 12):
        program.replay(bindings, sym_env={"pos": n})
        val = program.value(out.node)
        arr = np.asarray(val.to_list(), dtype=np.float32).reshape(1, 2, 1, 8)
        ref = _rope_oracle(x_np, n, 500000.0, 8)
        assert np.allclose(arr, ref, **_tolerances(backend))
        if first_allocs is None:
            first_allocs = program.replay_allocs
        else:
            assert program.replay_allocs == first_allocs
    compile_after = (
        mb.compile_count
        if backend == "metal"
        else c_runtime._DEVICE.compiler.compile_count
    )
    assert compile_after == compile_before


def test_tensor_pad_values_validation_and_grad():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    p = x.pad(1, 1, 4)
    assert p.shape == (2, 4)
    for backend in ("c", "metal"):
        _skip_metal(backend)
        got, ex = _run(p.node, backend)
        assert np.array_equal(
            _flat32(got).reshape(2, 4),
            np.array([[0.0, 1.0, 2.0, 0.0], [0.0, 3.0, 4.0, 0.0]], dtype=np.float32),
        )
        assert ex.interp_nodes == 0
    assert x.pad(0, 2, 4).shape == (4, 2)
    with pytest.raises(TypeError, match="dim"):
        x.pad(1.0, 0, 4)
    with pytest.raises(TypeError, match="start"):
        x.pad(0, True, 4)
    with pytest.raises(ValueError, match="dim"):
        x.pad(2, 0, 4)
    with pytest.raises(ValueError, match="start"):
        x.pad(0, -1, 4)
    with pytest.raises(ValueError, match="exceeds"):
        x.pad(1, 1, 2)
    with pytest.raises(ValueError, match="size"):
        x.pad(1, 0, -1)
    p.sum().backward()
    assert x.grad.tolist() == [[1.0, 1.0], [1.0, 1.0]]


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_pad_reassembly_concrete_and_symbolic(backend):
    _skip_metal(backend)
    t = Var("T", lo=1, hi=4)
    rng = np.random.default_rng(12)
    values = rng.standard_normal(1 * 2 * 4 * 8).astype(np.float32)
    x = _symbolic_float_input((1, 2, t, 8), values)
    x1 = x.narrow(3, 0, 4)
    x2 = x.narrow(3, 4, 4)
    out = x1.pad(3, 0, 8) + x2.pad(3, 4, 8)
    assert out.shape == (1, 2, t, 8)
    for n in (1, 2, 4):
        got, ex = _run(out.node, backend, sym_env={"T": n})
        arr = _flat32(got).reshape(1, 2, n, 8)
        expected = values[: 1 * 2 * n * 8].reshape(1, 2, n, 8)
        assert np.array_equal(arr, expected)
        assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0


def test_singleton_reshape_strides_and_unsqueeze_zero_copy():
    assert reshape_view_strides((3, 2), (4, 1), (3, 1, 2)) == (4, 0, 1)
    assert reshape_view_strides((3, 1, 2), (4, 0, 1), (3, 2)) == (4, 1)
    assert reshape_view_strides((3, 2), (4, 1), (6,)) is None
    with pytest.raises(ValueError, match="element count"):
        reshape_view_strides((3, 2), (4, 1), (5,))
    assert reshape_view_strides((3, 2), (4, 1), (3, 1, 2)) == (4, 0, 1)

    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    base = Tensor(arr.tolist())
    view = base.narrow(1, 1, 2)
    u = view.unsqueeze(1)
    assert u.shape == (3, 1, 2)
    assert view.unsqueeze(-1).shape == (3, 2, 1)
    assert view.unsqueeze(0).shape == (1, 3, 2)
    with pytest.raises(TypeError, match="dim"):
        view.unsqueeze(True)
    with pytest.raises(ValueError, match="out of range"):
        view.unsqueeze(3)

    out = u * 2.0
    expected = arr[:, 1:3][:, None, :] * 2.0
    for backend in ("c", "metal"):
        _skip_metal(backend)
        got, ex = _run(out.node, backend)
        assert np.array_equal(_flat32(got).reshape(3, 1, 2), expected)
        assert ex.interp_nodes == 0

    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    program = ex.capture(groups)
    assert program.plan.slot_of(u.node) == program.plan.slot_of(base.node)
    assert all(
        getattr(call.artifact.region, "name", "") != "copy" for call in program.calls
    )
    program.replay({program.input_slots[base.node]: base.buffer})
    assert np.array_equal(
        np.asarray(program.value(out.node).to_list(), dtype=np.float32).reshape(
            3, 1, 2
        ),
        expected,
    )


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_unsqueeze_expand_symbolic_narrow_capture_replay(backend):
    _skip_metal(backend)
    rng = np.random.default_rng(13)
    base_np = rng.standard_normal((1, 2, 8, 3)).astype(np.float32)
    base = Tensor(base_np.tolist())
    pos = Var("pos", lo=0, hi=7)
    active = base.narrow(2, 0, pos + 1)
    expanded = active.unsqueeze(2).expand(1, 2, 2, pos + 1, 3)
    out = expanded + 1.0
    assert out.shape == (1, 2, 2, pos + 1, 3)
    stitch = Stitch(out.node)
    groups = Scheduler(stitch, backend=backend).schedule()
    if backend == "metal":
        mb = MetalBackend()
        ex = Executor(stitch, backend=mb, allow_f32_reduction_accum=True)
    else:
        ex = Executor(stitch, backend="c", allow_f32_reduction_accum=True)
    program = ex.capture(groups, sym_env={"pos": 0})
    assert program.plan.slot_of(expanded.node) == program.plan.slot_of(base.node)
    assert all(
        getattr(call.artifact.region, "name", "") != "copy" for call in program.calls
    )
    bindings = {}
    for node, slot in program.input_slots.items():
        assert isinstance(node.value, Buffer)
        bindings[slot] = node.value
    before = (
        mb.compile_count
        if backend == "metal"
        else c_runtime._DEVICE.compiler.compile_count
    )
    for n in (0, 1, 3, 5):
        program.replay(bindings, sym_env={"pos": n})
        val = program.value(out.node)
        arr = np.asarray(val.to_list(), dtype=np.float32).reshape(1, 2, 2, n + 1, 3)
        expected = np.broadcast_to(
            base_np[:, :, None, : n + 1, :] + 1.0, (1, 2, 2, n + 1, 3)
        )
        assert np.array_equal(arr, expected)
    after = (
        mb.compile_count
        if backend == "metal"
        else c_runtime._DEVICE.compiler.compile_count
    )
    assert after == before
