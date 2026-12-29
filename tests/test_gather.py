"""Op.GATHER / Tensor.gather and inference Embedding."""

from __future__ import annotations

import numpy as np
import pytest

from mu import Tensor, enable_grad, inference_mode, is_grad_enabled, no_grad
from mu.backends.c import runtime as c_runtime
from mu.backends.c.region import lower_region as lower_c
from mu.backends.metal import MetalBackend
from mu.backends.metal.lower import lower_region as lower_metal
from mu.device.metal import has_metal
from mu.dim import Var
from mu.dtype import dtypes
from mu.executor import Executor
from mu.nn import Embedding
from mu.nn.parameter import Parameter
from mu.scheduler import Scheduler
from mu.storage import Buffer
from mu.stitch import Node, Op, Stitch

METAL = has_metal()


def _skip_metal(backend: str) -> None:
    if backend == "metal" and not METAL:
        pytest.skip("Metal device/runtime unavailable")


def _run(root, backend: str, sym_env=None):
    stitch = Stitch(root)
    groups = Scheduler(stitch, backend=backend).schedule()
    if backend == "interp":
        ex = Executor(stitch)
        got = ex.run(sym_env=sym_env)
        return got, ex
    if backend == "metal":
        ex = Executor(stitch, backend=MetalBackend(), allow_f32_reduction_accum=True)
    else:
        ex = Executor(stitch, backend=backend, allow_f32_reduction_accum=True)
    got = ex.run_candidates(groups, backend=backend, sym_env=sym_env)
    return got, ex


def _flat32(handle):
    buf = handle.buffer if hasattr(handle, "buffer") else handle
    return np.asarray(buf.to_list(), dtype=np.float32)


def _symbolic_int_input(shape, values):
    buf = Buffer(list(values), dtypes.int32)
    node = Node(op=Op.INPUT, inputs=[], shape=shape, dtype=dtypes.int32, value=buf)
    return Tensor(node=node, shape=shape, dtype=dtypes.int32, buffer=buf)


def test_is_grad_enabled_contexts_and_exports():
    import mu
    from mu.tensor import is_grad_enabled as tensor_is_grad_enabled

    assert mu.is_grad_enabled is is_grad_enabled
    assert tensor_is_grad_enabled is is_grad_enabled
    assert is_grad_enabled() is True
    with no_grad():
        assert is_grad_enabled() is False
        with enable_grad():
            assert is_grad_enabled() is True
    with inference_mode():
        assert is_grad_enabled() is False
    assert is_grad_enabled() is True


def test_gather_shape_dtype_and_grad_policy():
    table = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    ids = Tensor([[0, 2], [1, 1]], dtype=dtypes.int32)
    out = table.gather(ids)
    assert out.shape == (2, 2, 2)
    assert out.dtype is dtypes.float32
    assert out.requires_grad is False

    one_d = table.gather(Tensor([2, 0], dtype=dtypes.int32))
    assert one_d.shape == (2, 2)
    rank3 = Tensor(np.arange(24, dtype=np.float32).reshape(4, 2, 3).tolist())
    out3 = rank3.gather(Tensor([3, 0], dtype=dtypes.int32))
    assert out3.shape == (2, 2, 3)
    rank1 = Tensor([10.0, 20.0, 30.0])
    assert rank1.gather(Tensor([2, 0], dtype=dtypes.int32)).shape == (2,)

    with pytest.raises(ValueError, match="dim=0"):
        table.gather(ids, dim=1)
    with pytest.raises(TypeError, match="dim"):
        table.gather(ids, dim=True)
    with pytest.raises(TypeError, match="Tensor"):
        table.gather([[0, 1]])
    with pytest.raises(TypeError, match="int32"):
        table.gather(Tensor([0, 1], dtype=dtypes.int64))
    with pytest.raises(TypeError, match="int32"):
        table.gather(Tensor([0.0, 1.0]))
    with pytest.raises(TypeError, match="float32"):
        Tensor([1, 2, 3]).gather(Tensor([0], dtype=dtypes.int32))
    with pytest.raises(ValueError, match="leaf"):
        table.gather(ids.reshape(4))
    with pytest.raises(ValueError, match="leaf"):
        table.gather(ids.narrow(0, 0, 1))

    param = Parameter(Tensor([[1.0, 2.0], [3.0, 4.0]]))
    ids = Tensor([1, 0], dtype=dtypes.int32)
    with pytest.raises(RuntimeError, match="SCATTER_ADD|backward"):
        param.gather(ids)
    assert param.requires_grad is True
    with inference_mode():
        inferred = param.gather(ids)
    assert inferred.requires_grad is False
    assert param.requires_grad is True
    with no_grad():
        assert param.gather(ids).requires_grad is False
    with enable_grad():
        with pytest.raises(RuntimeError, match="SCATTER_ADD|backward"):
            param.gather(ids)
    frozen = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=False)
    assert frozen.gather(ids).requires_grad is False


@pytest.mark.parametrize("backend", ["c", "metal", "interp"])
@pytest.mark.parametrize(
    "table_shape,index_shape",
    [
        ((7, 4), (2, 3)),
        ((5, 2, 3), (2, 1)),
        ((6,), (2, 2)),
    ],
)
def test_gather_parity_backends(backend, table_shape, index_shape):
    _skip_metal(backend)
    rng = np.random.default_rng(11)
    table_np = rng.standard_normal(table_shape).astype(np.float32)
    idx_np = rng.integers(0, table_shape[0], size=index_shape, dtype=np.int32)
    table = Tensor(table_np.tolist())
    ids = Tensor(idx_np.tolist(), dtype=dtypes.int32)
    out = table.gather(ids)
    got, ex = _run(out.node, backend)
    arr = _flat32(got).reshape(out.shape)
    expected = table_np[idx_np]
    assert np.array_equal(arr, expected)
    assert got.buffer.nbytes == expected.size * 4
    if backend != "interp":
        assert ex.interp_nodes == 0
        assert ex.metal_fallbacks == 0


def test_gather_symbolic_outer_index_dims():
    rng = np.random.default_rng(5)
    table_np = rng.standard_normal((5, 4)).astype(np.float32)
    idx_np = rng.integers(0, 5, size=(8, 2), dtype=np.int32)
    table = Tensor(table_np.tolist())
    n = Var("N", lo=1, hi=4)
    ids = _symbolic_int_input((n, 2), idx_np.reshape(-1))
    out = table.gather(ids)
    assert out.shape == (n, 2, 4)
    for backend in ("c", "metal"):
        _skip_metal(backend)
        if backend == "metal":
            mb = MetalBackend()
            st = Stitch(out.node)
            groups = Scheduler(st, backend="metal").schedule()
            ex = Executor(st, backend=mb, allow_f32_reduction_accum=True)
            before = mb.compile_count
            for value in (1, 2, 4):
                got = ex.run_candidates(groups, backend="metal", sym_env={"N": value})
                arr = _flat32(got).reshape(value, 2, 4)
                assert np.array_equal(arr, table_np[idx_np[:value]])
                assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0
            first = None
            for value in (1, 3):
                if first is None:
                    first = mb.compile_count - before
                else:
                    assert mb.compile_count - before == first
        else:
            st = Stitch(out.node)
            groups = Scheduler(st).schedule()
            before = c_runtime._DEVICE.compiler.compile_count
            for value in (1, 2, 4):
                ex = Executor(st, backend="c", allow_f32_reduction_accum=True)
                got = ex.run_candidates(groups, backend="c", sym_env={"N": value})
                arr = _flat32(got).reshape(value, 2, 4)
                assert np.array_equal(arr, table_np[idx_np[:value]])
                assert ex.interp_nodes == 0
            after = c_runtime._DEVICE.compiler.compile_count - before
            assert after <= 1
            ex = Executor(st, backend="c", allow_f32_reduction_accum=True)
            ex.run_candidates(groups, backend="c", sym_env={"N": 2})
            assert c_runtime._DEVICE.compiler.compile_count - before == after


def test_embedding_inference_uses_gather_without_one_hot_allocation():
    import random

    random.seed(0)
    emb = Embedding(64, 4)
    ids_np = np.array([[0, 5, 63], [7, 12, 31]], dtype=np.int32)
    ids = Tensor(ids_np.tolist(), dtype=dtypes.int32)
    with inference_mode():
        out = emb(ids)
    assert out.node.op is Op.GATHER
    assert out.shape == (2, 3, 4)
    assert out.requires_grad is False
    assert emb.weight.requires_grad is True
    topo = Stitch(out.node).topo_sort()
    ops = [n.op for n in topo]
    assert Op.GATHER in ops
    assert Op.EQ not in ops and Op.MATMUL not in ops
    weight = np.asarray(emb.weight.data, dtype=np.float32).reshape(64, 4)
    expected = weight[ids_np]
    for backend in ("c", "metal"):
        _skip_metal(backend)
        got, ex = _run(out.node, backend)
        assert np.array_equal(_flat32(got).reshape(2, 3, 4), expected)
        assert ex.peak_live_bytes == ids_np.size * 4 * 4
        assert ex.stats["allocs"] == 1
        assert ex.stats["bytes_written"] == ids_np.size * 4 * 4
        assert ex.interp_nodes == 0


def test_embedding_dispatch_training_vs_frozen_weight():
    import random

    random.seed(1)
    emb = Embedding(4, 3)
    ids = Tensor([[0, 2], [1, 3]], dtype=dtypes.int32)
    train_out = emb(ids)
    train_ops = [n.op for n in Stitch(train_out.node).topo_sort()]
    assert Op.GATHER not in train_ops
    assert Op.EQ in train_ops and Op.MATMUL in train_ops
    assert train_out.requires_grad is True
    train_out.sum().backward()
    assert emb.weight.grad.shape == (4, 3)

    frozen = Embedding(4, 3)
    frozen.weight.requires_grad_(False)
    assert is_grad_enabled() is True
    out = frozen(ids)
    assert out.node.op is Op.GATHER
    assert out.requires_grad is False
    assert [n.op for n in Stitch(out.node).topo_sort()][-1] is Op.GATHER


def test_gather_bounds_validation_eager_before_dispatch():
    table = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    for bad in ([0, 3], [-1, 0]):
        ids = Tensor(bad, dtype=dtypes.int32)
        out = table.gather(ids)
        stitch = Stitch(out.node)
        groups = Scheduler(stitch).schedule()
        ex = Executor(stitch)
        before = c_runtime._DEVICE.compiler.compile_count
        with pytest.raises(ValueError, match="outside"):
            ex.run_candidates(groups, backend="c")
        assert ex.stats["launches"] == 0
        assert c_runtime._DEVICE.compiler.compile_count == before
        with pytest.raises(ValueError, match="outside"):
            out.realize(backend="interp")


def test_gather_bounds_use_actual_table_shape_not_embedding_vocab():
    emb = Embedding(10, 2)
    emb.weight = Parameter(Tensor.zeros(4, 2))
    with inference_mode():
        ok = emb(Tensor([3], dtype=dtypes.int32))
        ok.realize(backend="c")
        assert ok.tolist() == [[0.0, 0.0]]
        bad = emb(Tensor([4], dtype=dtypes.int32))
    with pytest.raises(ValueError, match=r"\[0, 4\)"):
        bad.realize(backend="c")


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_gather_program_replay_validates_before_dispatch(backend, monkeypatch):
    _skip_metal(backend)
    rng = np.random.default_rng(2)
    table_np = rng.standard_normal((5, 3)).astype(np.float32)
    table = Tensor(table_np.tolist())
    placeholder = Tensor([0, 0, 0], dtype=dtypes.int32)
    out = table.gather(placeholder)
    stitch = Stitch(out.node)
    groups = Scheduler(stitch, backend=backend).schedule()
    if backend == "metal":
        ex = Executor(stitch, backend=MetalBackend(), allow_f32_reduction_accum=True)
    else:
        ex = Executor(stitch, backend="c", allow_f32_reduction_accum=True)
    program = ex.capture(groups)
    table_slot = program.input_slots[table.node]
    idx_slot = program.input_slots[placeholder.node]

    valid_ids = Tensor([4, 0, 2], dtype=dtypes.int32)
    program.replay({table_slot: table.buffer, idx_slot: valid_ids.buffer})
    got = np.asarray(program.value(out.node).to_list(), dtype=np.float32).reshape(3, 3)
    assert np.array_equal(got, table_np[[4, 0, 2]])

    bad_ids = Tensor([0, 5, 1], dtype=dtypes.int32)
    calls = {"count": 0}

    def fake_replay(*args, **kwargs):
        calls["count"] += 1

    monkeypatch.setattr(program.runner, "replay", fake_replay)
    with pytest.raises(ValueError, match="outside"):
        program.replay({table_slot: table.buffer, idx_slot: bad_ids.buffer})
    assert calls["count"] == 0


def test_gather_program_replay_retains_compiled_gather_and_64bit_addresses():
    table = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    ids = Tensor([2, 0], dtype=dtypes.int32)
    out = table.gather(ids)
    stitch = Stitch(out.node)
    ex = Executor(stitch, backend="c")
    program = ex.capture(Scheduler(stitch).schedule())
    assert len(program.calls) == 1
    region = program.calls[0].artifact.region
    c_source = lower_c(region)
    metal_spec = lower_metal(region)
    assert "int64_t mu_gather_idx" in c_source
    assert "int64_t mu_gather_off" in c_source
    assert "long gidx_" in metal_spec.source
    assert "(long)" in metal_spec.source
    assert program.replay(
        {
            program.input_slots[table.node]: table.buffer,
            program.input_slots[ids.node]: ids.buffer,
        }
    )
    assert program.value(out.node).to_list() == pytest.approx([5.0, 6.0, 1.0, 2.0])


def test_compiled_decode_invalid_token_does_not_dispatch_or_advance(monkeypatch):
    from mu import CompiledDecode
    from mu.nn import StandardKVCache, TransformerLM

    import random

    random.seed(3)
    model = TransformerLM(8, 4, 2, 8, 1, 8)
    cache = StandardKVCache(1, 1, 2, 2, 8, dtype=dtypes.float32, backend="c")
    with inference_mode():
        logits = model(Tensor([[1, 2]], dtype=dtypes.int32), cache=cache, pos=0)
        logits.realize(backend="c")
    assert cache.seq_len == 2
    decode = CompiledDecode(model, cache, batch_size=1, backend="c")
    calls = {"count": 0}

    def fake_replay(*args, **kwargs):
        calls["count"] += 1

    monkeypatch.setattr(decode.program.runner, "replay", fake_replay)
    before = cache.seq_len
    with pytest.raises(ValueError, match="outside"):
        decode.step(Tensor([[8]], dtype=dtypes.int32))
    assert calls["count"] == 0
    assert cache.seq_len == before
