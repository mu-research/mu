"""Phase 10b: one shared library per compile session.

A C run precompiles every plannable group into a single bundled `.so`
(one clang invocation, one dlopen) instead of one library per kernel.
These tests pin: bundled results match the reference, planning builds
sources identical to the legacy path, replay stats are unchanged, and
unplannable groups fall back to the legacy path without failing.
"""

import pytest

from mu.backends import NeedsTuning
from mu.backends import c as c_backend
from mu.executor.executor import Executor, ReplayCache
from mu.executor.plan import Planner
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import FAMILY, Op, Stitch
from mu.tensor.tensor import Tensor


def _mixed():
    a = Tensor([[1.0, 2.0, 3.0]])
    b = Tensor([[4.0, 5.0, 6.0]])
    m = Tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    return (((a + b * a).matmul(m) + 1.0).sum().node,)


def _realize(stitch, **kw):
    ex = Executor(stitch)
    return ex.run_candidates(Scheduler(stitch).schedule(), backend="c", **kw), ex


def test_session_single_bundle_matches_reference(tmp_path, monkeypatch):
    monkeypatch.setenv("MU_KERNEL_CACHE", str(tmp_path))
    (node,) = _mixed()
    stitch = Stitch(node)
    groups = Scheduler(stitch).schedule()
    assert len(groups) > 1
    (res, ex) = _realize(stitch)
    ref = Executor(Stitch(node)).run()
    assert res.data == pytest.approx(ref.data)
    assert ex.stats["c_launches"] == len(groups)
    libs = [
        p for p in (tmp_path / "bundles").iterdir() if p.suffix in (".so", ".dylib")
    ]
    assert len(libs) == 1


def test_session_source_identity_with_legacy():
    (node,) = _mixed()
    stitch = Stitch(node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = {}
    for n in stitch.topo_sort():
        values[n] = n.value if n.op is Op.CONST else ex._execute_node(n, values)

    def resolve(n):
        return ex._resolve_for_kernel(n, values)

    planned = Planner(ex)._plan_values(stitch.topo_sort())

    def plan_resolve(n):
        return ex._resolve_for_kernel(n, planned)

    for candidate in groups:
        compute = [n for n in candidate.nodes if n.op not in (Op.INPUT, Op.CONST)]
        sums = [n for n in compute if n.op is Op.SUM]
        if len(compute) == 1 and compute[0].op is Op.MATMUL:
            plan = c_backend.plan_matmul(compute, compute[0], plan_resolve)
            legacy_kernel = c_backend.build_matmul(compute, compute[0], resolve)
            if "cached" in plan:
                got = plan["cached"].kernel
            else:
                assert plan["source"] == c_backend.lower_matmul(
                    legacy_kernel, plan["tiles"]
                )
                got = plan["kernel"]
            assert (got.m, got.n, got.k) == (
                legacy_kernel.m,
                legacy_kernel.n,
                legacy_kernel.k,
            )
            assert tuple(got.a.strides) == tuple(legacy_kernel.a.strides)
        elif len(sums) == 1 and all(
            FAMILY.get(n.op) == "elementwise" or n is sums[0] for n in compute
        ):
            (sum_node,) = sums
            _, planned_src = c_backend.plan_sum(compute, sum_node, plan_resolve)
            assert planned_src == c_backend.lower_sum(
                c_backend.build_sum(compute, sum_node, resolve)
            )
        else:
            terminals = ex._group_terminals(
                candidate, compute, {n: [] for n in stitch.topo_sort()}, frozenset()
            )
            for t in terminals:
                _, planned_src = c_backend.plan_group(compute, t, plan_resolve)
                assert planned_src == c_backend.lower(
                    c_backend.build_kernel(compute, t, resolve)
                )


def test_session_replay_stats_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("MU_KERNEL_CACHE", str(tmp_path))
    cache = ReplayCache()
    (node,) = _mixed()
    out1, _ = cache.run(Stitch(node), backend="c")
    misses = cache.misses
    assert misses > 0 and cache.hits == 0
    out2, _ = cache.run(Stitch(node), backend="c")
    assert cache.misses == misses and cache.hits == misses
    assert out1.data == pytest.approx(out2.data)


def test_session_unsupported_group_falls_back(monkeypatch):
    orig = c_backend.plan_group
    calls = {"n": 0}

    def flaky(nodes, terminal, resolve):
        calls["n"] += 1
        if calls["n"] == 1:
            raise c_backend.UnsupportedKernel("injected")
        return orig(nodes, terminal, resolve)

    monkeypatch.setattr(c_backend.plan, "plan_group", flaky)
    (node,) = _mixed()
    (res, ex) = _realize(Stitch(node))
    ref = Executor(Stitch(node)).run()
    assert res.data == pytest.approx(ref.data)
    assert ex.stats["c_launches"] > 0


def test_session_tuning_need_falls_back_to_legacy(monkeypatch):

    monkeypatch.setenv("MU_TUNE", "1")
    monkeypatch.setattr(c_backend.tune, "_MATMUL_TUNE_MIN_WORK", 1)
    shape_key = (2, 2, 2, "float", 32)
    c_backend._TILE_CHOICE_CACHE.pop(shape_key, None)
    c_backend._MATMUL_TUNE_LOG.pop(shape_key, None)
    for key in [k for k in c_backend._MATMUL_CACHE if k[:5] == shape_key]:
        del c_backend._MATMUL_CACHE[key]
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    stitch = Stitch((a.matmul(b)).node)
    (mnode,) = [n for n in stitch.topo_sort() if n.op is Op.MATMUL]
    ex = Executor(stitch)
    planned = Planner(ex)._plan_values(stitch.topo_sort())
    with pytest.raises(NeedsTuning):
        c_backend.plan_matmul(
            [mnode], mnode, lambda n: ex._resolve_for_kernel(n, planned)
        )
    res, _ = _realize(stitch)
    assert res.data == pytest.approx([19.0, 22.0, 43.0, 50.0])
    assert (
        c_backend._MATMUL_TUNE_LOG[shape_key]["winner"]
        in c_backend._MATMUL_TILE_CHOICES
    )


def test_session_sum_and_views_covered(tmp_path, monkeypatch):
    monkeypatch.setenv("MU_KERNEL_CACHE", str(tmp_path))
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out = (a.permute(1, 0) + 1.0).sum()
    (res, ex) = _realize(Stitch(out.node))
    assert res.data == pytest.approx([27.0])
    # One mixed ADD+SUM group (the permute is address math, not a kernel).
    assert ex.stats["c_launches"] == 1
