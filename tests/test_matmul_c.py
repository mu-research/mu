"""Matmul C path: tiled region lowering vs interpreter vs NumPy."""

import numpy as np
import pytest

from mu.backends.c.region import lower_region
from mu.executor.interpreter import Executor
from mu.region_groups import build_region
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


def test_build_region_matmul_terminal_and_symbolic():
    from mu.dim import Var
    from mu.stitch import Node

    a = Tensor([[1.0, 2.0]])
    b = Tensor([[1.0], [2.0]])
    stitch = Stitch((a.matmul(b)).node)
    (node,) = [n for n in stitch.topo_sort() if n.op is Op.MATMUL]
    with pytest.raises(ValueError, match="terminal"):
        build_region([], node, lambda n: None)
    x = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    w = Tensor([[1.0], [2.0]])
    bv = Var("B", lo=1, hi=3)
    sym_node = Node(op=Op.MATMUL, inputs=[x.node, w.node], shape=(bv, 1), dtype=x.dtype)
    resolved = {
        x.node: ("buf", x.buffer, (bv, 2), (2, 1), 0),
        w.node: ("buf", w.buffer, (2, 1), (1, 1), 0),
    }
    region = build_region([sym_node], sym_node, lambda n: resolved[n])
    assert region.sym_params == (bv,)
    assert region.buffers[0].shape == (bv, 1)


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


def test_bool_matmul_falls_back_and_float_compiles():
    rng = np.random.default_rng(7)
    a_bool = (rng.random((4, 4)) < 0.5).astype(np.float64)
    b = rng.standard_normal((4, 4)) * 0.5
    t_bool = Tensor(a_bool.astype(bool).tolist()).matmul(Tensor(b.tolist()))
    out_b, ex = realize_c(t_bool)
    assert ex.stats["c_launches"] == 1
    assert_close(out_b, a_bool.astype(bool).astype(np.float64) @ b)

    t_float = Tensor(b.tolist()).matmul(Tensor(b.tolist()))
    out_f, ex_f = realize_c(t_float)
    assert ex_f.stats["c_launches"] == 1
    assert_close(out_f, b @ b)
    stitch = Stitch(t_float.node)
    group = Scheduler(stitch).schedule()[0]
    ex2 = Executor(stitch)
    values = {}
    for n in stitch.topo_sort():
        if n.op is Op.INPUT:
            values[n] = Handle(node=n, shape=n.shape, dtype=n.dtype, buffer=n.value)
        elif n.op is Op.CONST:
            values[n] = n.value
    compute = [n for n in group.nodes if n.op not in (Op.INPUT, Op.CONST)]
    region = build_region(
        compute, t_float.node, lambda n: ex2._resolve_for_kernel(n, values)
    )
    assert "mu_mm_tile" in lower_region(region)
