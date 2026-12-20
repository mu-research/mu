"""Accumulation-dtype policy: region IR carries explicit numeric policy."""

import pytest

from mu.backends.c.region import lower_region
from mu.dtype import dtypes
from mu.executor.interpreter import Executor
from mu.executor.plan import Planner
from mu.region_groups import build_region
from mu.region_ir import Axis, Buffer, For, Index, Load, Matmul, Reduce, Region
from mu.regions import AttentionRegion
from mu.scheduler import Scheduler
from mu.stitch import Op, Stitch
from mu.tensor.core import Tensor


def _group_region(t):
    stitch = Stitch(t.node)
    cand = Scheduler(stitch).schedule()[0]
    ex = Executor(stitch)
    planned = Planner(ex)._plan_values(stitch.topo_sort())
    compute = [n for n in cand.nodes if n.op not in (Op.INPUT, Op.CONST)]
    return build_region(compute, t.node, lambda n: ex._resolve_for_kernel(n, planned))


def _find(stmts, kind):
    for st in stmts:
        if isinstance(st, kind):
            return st
        if isinstance(st, For):
            found = _find(st.body, kind)
            if found is not None:
                return found
    return None


def test_reduction_region_defaults_to_double_accumulator():
    region = _group_region(Tensor([1.0, 2.0]).sum())
    red = _find(region.body, Reduce)
    assert red is not None and red.acc_dtype is dtypes.float64
    assert "double red_acc = 0;" in lower_region(region)


def test_reduction_explicit_accumulator_dtype_wins():
    x = Buffer("x", (2,), (1,), dtypes.float32)
    out = Buffer("out", (), (), dtypes.float32)
    red = Reduce(
        "red",
        Op.SUM,
        Axis("i", 2, kind="reduction"),
        Load(x, Index((("i", 1),))),
        dtypes.float32,
        dtypes.float32,
    )
    region = Region("reduction", buffers=(out, x), body=(red,))
    src = lower_region(region)
    assert "float red_acc = 0;" in src
    assert "double red_acc" not in src


def test_matmul_region_accumulates_in_output_dtype():
    t = Tensor([[1.0, 2.0], [3.0, 4.0]]).matmul(Tensor([[5.0, 6.0], [7.0, 8.0]]))
    region = _group_region(t)
    mm = _find(region.body, Matmul)
    assert mm is not None and mm.acc_dtype is dtypes.float32
    src = lower_region(region)
    assert "mu_mm_tile" in src
    assert "double mu_mm_tile" not in src


def test_matmul_mu_acc_double_honors_env(monkeypatch):
    monkeypatch.setenv("MU_ACC", "double")
    t = Tensor([[1.0, 2.0], [3.0, 4.0]]).matmul(Tensor([[5.0, 6.0], [7.0, 8.0]]))
    region = _group_region(t)
    mm = _find(region.body, Matmul)
    assert mm is not None and mm.acc_dtype is dtypes.float64
    src = lower_region(region)
    assert "double mu_mm_tile" in src
    assert "float mu_mm_tile" not in src


def test_region_numeric_policy_defaults_and_validation():
    desc = AttentionRegion(batch=8, heads=8, seq=1024, head_dim=64)
    assert (desc.dtype, desc.acc_dtype, desc.stat_dtype) == (
        "float32",
        "float32",
        "float32",
    )
    with pytest.raises(ValueError, match="acc_dtype"):
        AttentionRegion(batch=8, heads=8, seq=1024, head_dim=64, acc_dtype="float16")
    with pytest.raises(ValueError, match="stat_dtype"):
        AttentionRegion(batch=8, heads=8, seq=1024, head_dim=64, stat_dtype="float64")
