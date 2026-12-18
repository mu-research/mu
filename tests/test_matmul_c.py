"""Phase 6 (matmul hot path): tiled C matmul vs interpreter vs NumPy."""

import numpy as np
import pytest

from mu.backends.c import tune
from mu.backends.c.lower import lower
from mu.executor.interpreter import Executor
from mu.kernel_ir import UnsupportedKernel, build_kernel
from mu.scheduler import Scheduler
from mu.stitch import Op, Stitch
from mu.storage import Handle
from mu.tensor.core import Tensor


def realize_c(t, backend="c"):
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend=backend)
    return out, ex


def assert_close(result, expected):
    got = np.asarray(result.data, dtype=np.float64).reshape(result.shape)
    want = np.asarray(expected, dtype=np.float64).reshape(result.shape)
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)


CASES = [
    ((4, 4), (4, 4)),
    ((2, 3), (3, 5)),
    ((17, 33), (33, 15)),
    ((1, 8), (8, 1)),
    ((5, 1), (1, 7)),
    ((64, 32), (32, 16)),
]


@pytest.mark.parametrize("sa,sb", CASES)
def test_compiled_matmul_matches(sa, sb):
    rng = np.random.default_rng(sum(sa) + sum(sb))
    a = (rng.standard_normal(sa) * 2).tolist()
    b = (rng.standard_normal(sb) * 2).tolist()
    out, ex = realize_c(Tensor(a).matmul(Tensor(b)))
    assert_close(out, np.asarray(a) @ np.asarray(b))
    assert ex.stats["c_launches"] == 1


def test_compiled_matmul_int():
    a = [[1, 2], [3, 4]]
    b = [[5, 6], [7, 8]]
    out, ex = realize_c(Tensor(a).matmul(Tensor(b)))
    assert out.data == [19, 22, 43, 50]
    assert ex.stats["c_launches"] == 1


def test_compiled_matmul_transposed_input():
    a_np = np.arange(1.0, 7.0).reshape(2, 3)
    a = Tensor(a_np.tolist())
    out, ex = realize_c(a.permute(1, 0).matmul(a))
    assert_close(out, a_np.T @ a_np)
    assert ex.stats["c_launches"] == 1


def test_matmul_cache_distinguishes_layouts():
    x_np = np.arange(1.0, 5.0).reshape(2, 2)
    w_np = np.array([[0.5, -0.5], [1.0, 2.0]])
    x = Tensor(x_np.tolist())
    w = Tensor(w_np.tolist())

    out1, _ = realize_c(x.matmul(w.permute(1, 0)))
    out2, _ = realize_c(x.permute(1, 0).matmul(w))
    assert_close(out1, x_np @ w_np.T)
    assert_close(out2, x_np.T @ w_np)


def test_compiled_matmul_traffic():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    out, ex = realize_c(a.matmul(b))
    assert out.data == [19.0, 22.0, 43.0, 50.0]
    assert ex.stats == {
        "launches": 1,
        "c_launches": 1,
        "bytes_read": 2 * 2 * 2 * (4 + 4),
        "bytes_written": 4 * 4,
        "allocs": 1,
    }


def test_matmul_bool_falls_back_to_interp():
    a = Tensor([[True, False], [False, True]])
    b = Tensor([[True, True], [False, False]])
    stitch = Stitch((a.matmul(b)).node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    assert ex.stats["c_launches"] == 0
    assert out.data == [1, 1, 0, 0]


def test_build_kernel_matmul_rejects():
    from mu.dim import Var

    a = Tensor([[1.0, 2.0]])
    b = Tensor([[1.0], [2.0]])
    stitch = Stitch((a.matmul(b)).node)
    (node,) = [n for n in stitch.topo_sort() if n.op is Op.MATMUL]
    with pytest.raises(ValueError, match="terminal"):
        build_kernel([], node, lambda n: None)
    bv = Var("B")
    with pytest.raises(UnsupportedKernel, match="symbolic"):
        build_kernel(
            [node],
            node,
            lambda n: ("buf", None, (bv, 1), (1, 1), 0),
        )


def test_tile_choice_is_cached(monkeypatch):
    monkeypatch.setenv("MU_LEGACY_KERNEL", "1")
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    stitch = Stitch((a.matmul(b)).node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    shape_key = (2, 2, 2, "float", 32)
    tune._TILE_CHOICE_CACHE.pop(shape_key, None)
    tune._MATMUL_TUNE_LOG.pop(shape_key, None)
    try:
        ex.run_candidates(groups, backend="c")
        first = tune._TILE_CHOICE_CACHE[shape_key]
        ex.run_candidates(groups, backend="c")
        assert tune._TILE_CHOICE_CACHE[shape_key] == first
    finally:
        tune._TILE_CHOICE_CACHE.pop(shape_key, None)
        tune._MATMUL_TUNE_LOG.pop(shape_key, None)


def test_w2_end_to_end_compiled():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((16, 8), dtype=np.float32)
    w = (rng.standard_normal((8, 4), dtype=np.float32) * 0.1).astype(np.float32)
    b = rng.standard_normal((4,), dtype=np.float32)
    s = 2.0
    out, ex = realize_c(
        (Tensor(x.tolist()).matmul(Tensor(w.tolist())) + Tensor(b.tolist())) * s
    )
    assert_close(out, ((x @ w) + b) * s)
    # The bias add and the scale both fuse into the matmul (epilogue).
    assert ex.stats["c_launches"] == 1


def _large_pair(m, n, k, seed):
    rng = np.random.default_rng(seed)
    a = (rng.standard_normal((m, k), dtype=np.float32) * 0.1).astype(np.float32)
    b = (rng.standard_normal((k, n), dtype=np.float32) * 0.1).astype(np.float32)
    assert m * n * k >= tune._MATMUL_TUNE_MIN_WORK
    return a, b


def _pop_tune_keys(shape_key):
    tune._TILE_CHOICE_CACHE.pop(shape_key, None)
    tune._MATMUL_TUNE_LOG.pop(shape_key, None)


def test_default_tiles_when_tuning_disabled(monkeypatch):
    monkeypatch.delenv("MU_TUNE", raising=False)
    monkeypatch.setenv("MU_LEGACY_KERNEL", "1")
    a, b = _large_pair(64, 32, 512, seed=0)
    shape_key = (64, 32, 512, "float", 32)
    _pop_tune_keys(shape_key)
    try:
        out, _ = realize_c(Tensor(a.tolist()).matmul(Tensor(b.tolist())))
        assert_close(out, a @ b)
        assert tune._TILE_CHOICE_CACHE[shape_key] == tune._MATMUL_DEFAULT_TILES
        assert tune._MATMUL_TUNE_LOG[shape_key]["skipped"] == "tuning disabled"
    finally:
        _pop_tune_keys(shape_key)


def test_tuning_runs_when_opted_in(monkeypatch):
    monkeypatch.setenv("MU_TUNE", "1")
    monkeypatch.setenv("MU_LEGACY_KERNEL", "1")
    a, b = _large_pair(48, 48, 500, seed=1)
    shape_key = (48, 48, 500, "float", 32)
    _pop_tune_keys(shape_key)
    try:
        out, _ = realize_c(Tensor(a.tolist()).matmul(Tensor(b.tolist())))
        assert_close(out, a @ b)
        entry = tune._MATMUL_TUNE_LOG[shape_key]
        assert "times" in entry and entry["winner"] in tune._MATMUL_TILE_CHOICES
    finally:
        _pop_tune_keys(shape_key)


def _bool_float_pair():
    rng = np.random.default_rng(7)
    a = (rng.random((4, 4)) < 0.5).tolist()
    b = (rng.standard_normal((4, 4)) * 0.5).tolist()
    return np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)


def _matmul_source(t):
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = {}
    for n in stitch.topo_sort():
        if n.op is Op.INPUT:
            values[n] = Handle(node=n, shape=n.shape, dtype=n.dtype, buffer=n.value)
        elif n.op is Op.CONST:
            values[n] = n.value
    compute = [n for n in groups[0].nodes if n.op not in (Op.INPUT, Op.CONST)]
    kernel = build_kernel(compute, t.node, lambda n: ex._resolve_for_kernel(n, values))
    return lower(kernel)


def test_bool_and_float_matmul_lower_differently():
    a_f, b_f = _bool_float_pair()
    bool_src = _matmul_source(
        Tensor(a_f.astype(bool).tolist()).matmul(Tensor(b_f.tolist()))
    )
    float_src = _matmul_source(Tensor(b_f.tolist()).matmul(Tensor(b_f.tolist())))
    assert bool_src != float_src

    out_b, ex = realize_c(
        Tensor(a_f.astype(bool).tolist()).matmul(Tensor(b_f.tolist()))
    )
    assert_close(out_b, a_f.astype(bool).astype(np.float64) @ b_f)
    assert ex.stats["c_launches"] == 1
    out_f, _ = realize_c(Tensor(b_f.tolist()).matmul(Tensor(b_f.tolist())))
    assert_close(out_f, b_f @ b_f)
