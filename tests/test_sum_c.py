"""Phase 8a: sum/reduce C lowering."""

import numpy as np
import pytest

from mu.dim import Var
from mu.executor.interpreter import Executor
from mu.region_groups import build_region
from mu.scheduler import Scheduler
from mu.stitch import Stitch
from mu.tensor.core import Tensor


def realize_c(t):
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    return out, ex


def check(t, expected):
    out, ex = realize_c(t)
    got = np.asarray(out.data, dtype=np.float64).reshape(out.shape)
    want = np.asarray(expected, dtype=np.float64).reshape(out.shape)
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)
    return ex


CASES = [
    ([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], None),
    ([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], 0),
    ([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], 1),
    ([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]], (0, 2)),
    ([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]], 1),
    ([1.0, 2.0, 3.0, 4.0], None),
    ([], None),
]


@pytest.mark.parametrize("data,axis", CASES)
def test_sum_matches_numpy(data, axis):
    expected = np.asarray(data, dtype=np.float64).sum(axis=axis)
    ex = check(Tensor(data).sum(axis), expected)
    assert ex.stats["c_launches"] == 1


def test_sum_empty_axes_copies():
    data = [[1.0, 2.0], [3.0, 4.0]]
    ex = check(Tensor(data).sum(dim=()), np.asarray(data))
    assert ex.stats["c_launches"] == 1


def test_sum_view_input():
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    ex = check(
        a.permute(1, 0).sum(0), np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).T.sum(0)
    )
    assert ex.stats["c_launches"] == 1


def test_sum_int():
    out, ex = realize_c(Tensor([[1, 2], [3, 4]]).sum(0))
    assert out.data == [4, 6]
    assert ex.stats["c_launches"] == 1


def test_sum_scalar():
    out, ex = realize_c(Tensor(5.0).sum())
    assert out.shape == ()
    assert out.data == [5.0]
    assert ex.stats["c_launches"] == 1


def test_sum_bool_falls_back():
    out, ex = realize_c(Tensor([[True, False], [True, True]]).sum(0))
    assert ex.stats["c_launches"] == 0
    assert out.data == [2, 1]


def test_sum_traffic():
    out, ex = realize_c(Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).sum())
    assert out.data == [21.0]
    assert ex.stats == {
        "launches": 1,
        "c_launches": 1,
        "bytes_read": 6 * 4,
        "bytes_written": 4,
        "allocs": 1,
    }


def test_sum_symbolic_compiled():
    from mu.backends import get_backend

    b = Tensor([1.0])
    bv = Var("B", lo=1, hi=8)
    node = b.expand(bv).sum().node
    region = build_region([node], node, lambda n: ("buf", b.buffer, (bv,), (0,), 0))
    assert region.sym_params == (bv,)
    cc = get_backend("c").compile_region(region)
    assert cc.run([b.buffer], sym_env={"B": 4}).to_list() == pytest.approx([4.0])
