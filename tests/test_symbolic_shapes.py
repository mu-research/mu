"""Symbolic shapes through dims, views, and compiled regions."""

from __future__ import annotations

import numpy as np
import pytest

from mu import Tensor
from mu.backends.metal import MetalBackend
from mu.device.metal import has_metal
from mu.dim import (
    Var,
    free_vars,
    make_expr,
    max_value,
    min_value,
    render_dim,
    validate_env,
)
from mu.dtype import dtypes
from mu.executor import Executor
from mu.nn import LayerNorm
from mu.scheduler import Scheduler
from mu.storage import Buffer, narrow_view, resolve_narrow_bounds
from mu.stitch import Node, Op, Stitch

METAL = has_metal()
skip_metal = pytest.mark.skipif(not METAL, reason="Metal device/runtime unavailable")


def _symbolic_tensor(shape, values):
    buf = Buffer([float(v) for v in values], dtypes.float32)
    node = Node(op=Op.INPUT, inputs=[], shape=shape, dtype=dtypes.float32, value=buf)
    return Tensor(node=node, shape=shape, dtype=dtypes.float32, buffer=buf)


def _flat_values(handle):
    buf = handle.buffer if hasattr(handle, "buffer") else handle
    if isinstance(buf, Buffer):
        return buf.to_list()
    return list(buf.data)


def test_dim_bounds_validation_and_render():
    s = Var("S", lo=1, hi=10)
    t = Var("T", lo=2, hi=4)
    assert min_value(s + t * 2 - 1) == 4
    assert max_value(s + t * 2 - 1) == 17
    assert min_value(s // t) == 0
    assert max_value(s // t) == 5
    assert (min_value(s % 3), max_value(s % 3)) == (0, 2)
    mn = make_expr("min", (s, t))
    mx = make_expr("max", (s, t))
    assert min_value(mn) == 1 and max_value(mn) == 4
    assert min_value(mx) == 2 and max_value(mx) == 10
    with pytest.raises(ValueError, match="unbounded"):
        max_value(Var("U"))
    with pytest.raises(ValueError, match="positive"):
        min_value(Var("N", lo=0, hi=4) // 0)
    assert free_vars(s, (t, s)) == (s, t)
    assert validate_env((s, t), {"S": 3, "T": 4}) == (3, 4)
    with pytest.raises(ValueError, match="missing"):
        validate_env((s,), {})
    with pytest.raises(ValueError, match="outside"):
        validate_env((s,), {"S": 11})
    assert render_dim(s + 1, {"S": "sym_vals[0]"}) == "(1 + sym_vals[0])"


def test_symbolic_narrow_expand_and_softmax_build():
    pos = Var("pos", lo=0, hi=7)
    b = Tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]])
    v = b.narrow(1, pos, 1)
    assert v.shape == (1, 1)
    base = Tensor.zeros((1, 4, 1, 1))
    expanded = base.expand(1, 4, 1, pos + 1)
    assert expanded.shape == (1, 4, 1, pos + 1)
    node = Node(
        op=Op.INPUT,
        inputs=[],
        shape=(1, 4, 1, pos + 1),
        dtype=dtypes.float32,
        value=base.buffer,
    )
    t = Tensor(
        node=node, shape=(1, 4, 1, pos + 1), dtype=dtypes.float32, buffer=base.buffer
    )
    s = t.softmax(dim=3)
    assert s.shape == (1, 4, 1, pos + 1)
    vw = narrow_view(Buffer([1.0] * 8, dtypes.float32), (8,), (1,), 0, 0, pos, 1)
    assert vw.shape == (1,)
    with pytest.raises(ValueError, match="out of bounds"):
        resolve_narrow_bounds(pos, 2, 4, {"pos": 3})
    with pytest.raises(ValueError, match="symbolic"):
        narrow_view(Buffer([1.0], dtypes.float32), (Var("B"),), (1,), 0, 0, 0, 1)


def _symbolic_graph(kind):
    s = Var("S", lo=1, hi=8)
    x = _symbolic_tensor((s, 4), np.arange(1, 1 + 8 * 4))
    if kind == "elementwise":
        return x * x + 2.0
    if kind == "matmul":
        w = Tensor(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]
        )
        return x.matmul(w)
    if kind == "reduce":
        return x.sum(dim=1)
    if kind == "layernorm":
        return LayerNorm(4)(x)
    raise AssertionError(kind)


def _reference(kind, n):
    x = np.arange(1, 1 + 8 * 4, dtype=np.float64).reshape(8, 4)[:n]
    if kind == "elementwise":
        return (x * x + 2.0).reshape(-1)
    if kind == "matmul":
        w = np.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]
        )
        return (x @ w).reshape(-1)
    if kind == "reduce":
        return x.sum(axis=1)
    if kind == "layernorm":
        mean = x.mean(axis=1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=1, keepdims=True)
        return ((x - mean) / np.sqrt(var + 1e-5)).reshape(-1)
    raise AssertionError(kind)


def _run_symbolic(root, backend, sym_env, metal_backend=None):
    stitch = Stitch(root.node)
    if backend == "metal":
        mb = metal_backend or MetalBackend()
        groups = Scheduler(stitch, backend="metal").schedule()
        ex = Executor(stitch, backend=mb, allow_f32_reduction_accum=True)
    else:
        groups = Scheduler(stitch, backend="c").schedule()
        ex = Executor(stitch, backend="c", allow_f32_reduction_accum=True)
    out = ex.run_candidates(groups, backend=backend, sym_env=sym_env)
    return out, ex


@pytest.mark.parametrize("kind", ["elementwise", "matmul", "reduce", "layernorm"])
def test_symbolic_regions_reuse_compiled_source_cpu(kind):
    root = _symbolic_graph(kind)
    from mu.backends.c import runtime as c_runtime

    compiler = c_runtime._DEVICE.compiler
    before = compiler.compile_count
    for n in (1, 2, 3, 5, 8):
        out, ex = _run_symbolic(root, "c", {"S": n})
        assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0
        got = np.asarray(_flat_values(out), dtype=np.float64)
        assert np.allclose(got, _reference(kind, n), rtol=1e-4, atol=1e-4)
    delta = compiler.compile_count - before
    # LayerNorm schedules multiple reduction/elementwise regions, each compiled
    # once across all five lengths; single-group graphs compile one source.
    assert delta <= (1 if kind != "layernorm" else 4)
    warmed = compiler.compile_count
    _run_symbolic(root, "c", {"S": 5})
    assert compiler.compile_count == warmed


@skip_metal
@pytest.mark.parametrize("kind", ["elementwise", "matmul", "reduce", "layernorm"])
def test_symbolic_regions_reuse_compiled_pipeline_metal(kind):
    root = _symbolic_graph(kind)
    mb = MetalBackend()
    before = mb.compile_count
    for n in (1, 2, 3, 5, 8):
        out, ex = _run_symbolic(root, "metal", {"S": n}, metal_backend=mb)
        assert ex.metal_fallbacks == 0 and ex.interp_nodes == 0
        assert ex.staging_copies == 0
        assert np.allclose(
            np.asarray(_flat_values(out), dtype=np.float64),
            _reference(kind, n),
            rtol=1e-4,
            atol=1e-4,
        )
    delta = mb.compile_count - before
    assert delta <= 4
    warmed = mb.compile_count
    _run_symbolic(root, "metal", {"S": 3}, metal_backend=mb)
    assert mb.compile_count == warmed


def _symbolic_attention():
    s = Var("S", lo=1, hi=8)
    q = Tensor(
        [[[[0.5, -0.25, 0.75, 0.1]], [[0.2, 0.4, -0.3, 0.6]]]],
        dtype=dtypes.float32,
    )
    k = Tensor(
        (np.arange(1, 1 + 2 * 8 * 4, dtype=np.float32) / 20)
        .reshape(1, 2, 8, 4)
        .tolist()
    ).narrow(2, 0, s)
    v = Tensor(
        (np.arange(1, 1 + 2 * 8 * 4, dtype=np.float32) / 30)
        .reshape(1, 2, 8, 4)
        .tolist()
    ).narrow(2, 0, s)
    scores = (q * 0.5).matmul(k.permute(0, 1, 3, 2))
    return scores.softmax(dim=3).matmul(v)


def _attention_reference(n):
    q = np.array(
        [[[[0.5, -0.25, 0.75, 0.1]], [[0.2, 0.4, -0.3, 0.6]]]],
        dtype=np.float64,
    )
    k = (np.arange(1, 1 + 2 * 8 * 4, dtype=np.float64).reshape(1, 2, 8, 4) / 20)[
        :, :, :n, :
    ]
    v = (np.arange(1, 1 + 2 * 8 * 4, dtype=np.float64).reshape(1, 2, 8, 4) / 30)[
        :, :, :n, :
    ]
    scores = (q * 0.5) @ k.transpose(0, 1, 3, 2)
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    return (probs @ v).reshape(-1)


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_symbolic_attention_reuses_compiled_artifact(backend):
    if backend == "metal" and not METAL:
        pytest.skip("Metal device/runtime unavailable")
    root = _symbolic_attention()
    groups = Scheduler(Stitch(root.node), backend=backend).schedule()
    mb = MetalBackend() if backend == "metal" else None
    if backend == "c":
        from mu.backends.c import runtime as c_runtime

        before = c_runtime._DEVICE.compiler.compile_count
    else:
        before = mb.compile_count
    for n in (1, 2, 3, 5, 8):
        out, ex = _run_symbolic(root, backend, {"S": n}, metal_backend=mb)
        assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0
        assert np.allclose(
            np.asarray(_flat_values(out), dtype=np.float64),
            _attention_reference(n),
            rtol=1e-4,
            atol=1e-4,
        )
    if backend == "c":
        delta = c_runtime._DEVICE.compiler.compile_count - before
        warmed = c_runtime._DEVICE.compiler.compile_count
        _run_symbolic(root, "c", {"S": 3})
        assert c_runtime._DEVICE.compiler.compile_count == warmed
    else:
        delta = mb.compile_count - before
        warmed = mb.compile_count
        _run_symbolic(root, "metal", {"S": 3}, metal_backend=mb)
        assert mb.compile_count == warmed
    assert delta <= len(groups)
