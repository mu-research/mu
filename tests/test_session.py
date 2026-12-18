"""Phase 10b: one shared library per compile session.

A C run precompiles every plannable group into a single bundled `.so`
(one clang invocation, one dlopen) instead of one library per kernel.
These tests pin: bundled results match the reference, planning builds
sources identical to the legacy path, replay stats are unchanged, and
unplannable groups fall back to the legacy path without failing.
"""

import pytest

from mu.backends import NeedsTuning
from mu.backends.c import plan as c_plan
from mu.backends.c import runtime as c_runtime
from mu.backends.c import tune
from mu.backends.c.region import lower_region
from mu.region_groups import build_region
from mu.backends.c.lower import lower
from mu.executor.interpreter import CompileSession, Executor, ReplayCache
from mu.executor.plan import Planner
from mu.kernel_ir import UnsupportedKernel, build_kernel
from mu.scheduler import Scheduler
from mu.stitch import FAMILY, Op, Stitch
from mu.tensor.core import Tensor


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
            got, planned_src = c_plan.plan_group(compute, compute[0], plan_resolve)
            built = build_kernel(compute, compute[0], resolve)
            assert planned_src == lower(built)
            mm, bm = got.matmul, built.matmul
            assert (mm.m, mm.n, mm.k) == (bm.m, bm.n, bm.k)
            assert tuple(mm.a.strides) == tuple(bm.a.strides)
        elif len(sums) == 1 and all(
            FAMILY.get(n.op) == "elementwise" or n is sums[0] for n in compute
        ):
            (sum_node,) = sums
            _, planned_src = c_plan.plan_group(compute, sum_node, plan_resolve)
            assert planned_src == lower(build_kernel(compute, sum_node, resolve))
        else:
            terminals = ex._group_terminals(
                candidate, compute, {n: [] for n in stitch.topo_sort()}, frozenset()
            )
            for t in terminals:
                _, planned_src = c_plan.plan_group(compute, t, plan_resolve)
                assert planned_src == lower(build_kernel(compute, t, resolve))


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
    orig = c_runtime.plan_region
    calls = {"n": 0}

    def flaky(region):
        calls["n"] += 1
        if calls["n"] == 1:
            raise UnsupportedKernel("injected")
        return orig(region)

    monkeypatch.setattr(c_runtime, "plan_region", flaky)
    (node,) = _mixed()
    (res, ex) = _realize(Stitch(node))
    ref = Executor(Stitch(node)).run()
    assert res.data == pytest.approx(ref.data)
    assert ex.stats["c_launches"] > 0


def test_session_tuning_need_falls_back_to_legacy(monkeypatch):

    monkeypatch.setenv("MU_TUNE", "1")
    monkeypatch.setenv("MU_LEGACY_KERNEL", "1")
    monkeypatch.setattr(tune, "_MATMUL_TUNE_MIN_WORK", 1)
    shape_key = (2, 2, 2, "float", 32)
    tune._TILE_CHOICE_CACHE.pop(shape_key, None)
    tune._MATMUL_TUNE_LOG.pop(shape_key, None)
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    stitch = Stitch((a.matmul(b)).node)
    (mnode,) = [n for n in stitch.topo_sort() if n.op is Op.MATMUL]
    ex = Executor(stitch)
    planned = Planner(ex)._plan_values(stitch.topo_sort())
    with pytest.raises(NeedsTuning):
        c_plan.plan_group([mnode], mnode, lambda n: ex._resolve_for_kernel(n, planned))
    res, _ = _realize(stitch)
    assert res.data == pytest.approx([19.0, 22.0, 43.0, 50.0])
    assert tune._MATMUL_TUNE_LOG[shape_key]["winner"] in tune._MATMUL_TILE_CHOICES


def test_session_sum_and_views_covered(tmp_path, monkeypatch):
    monkeypatch.setenv("MU_KERNEL_CACHE", str(tmp_path))
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out = (a.permute(1, 0) + 1.0).sum()
    (res, ex) = _realize(Stitch(out.node))
    assert res.data == pytest.approx([27.0])
    # One mixed ADD+SUM group (the permute is address math, not a kernel).
    assert ex.stats["c_launches"] == 1


def test_session_region_plan_source_identity():
    from mu.executor.routing import GroupKeys, MatmulRoute, route_group

    (node,) = _mixed()
    stitch = Stitch(node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = {}
    for n in stitch.topo_sort():
        values[n] = n.value if n.op is Op.CONST else ex._execute_node(n, values)
    planned = Planner(ex)._plan_values(stitch.topo_sort())
    plan_resolve = lambda n: ex._resolve_for_kernel(n, planned)  # noqa: E731
    session = CompileSession()
    Planner(ex).plan_into(groups, frozenset(), None, session)
    assert session.plans
    sources = {plan["source"] for _kind, plan in session.plans.values()}
    consumers = {}
    for n in stitch.topo_sort():
        for inp in n.inputs:
            consumers.setdefault(inp, []).append(n)
    expected = set()
    for candidate in groups:
        compute = [n for n in candidate.nodes if n.op not in (Op.INPUT, Op.CONST)]
        route = route_group(compute)
        terminals = ex._group_terminals(candidate, compute, consumers, frozenset())
        if isinstance(route, MatmulRoute):
            finals = [t for t in terminals if t not in route.pro_set]
            assert len(finals) == 1
        pos = {n: i for i, n in enumerate(compute)}
        pos_pro = {n: i for i, n in enumerate(route.prologue)} if route else {}
        keys = GroupKeys(route, compute, None)
        for t in terminals:
            sub, _kind, _key = keys.terminal(t, pos, pos_pro)
            region = build_region(sub, t, plan_resolve)
            expected.add(lower_region(region))
    assert expected <= sources


def test_default_region_route_matches_legacy_kernel_ab(tmp_path, monkeypatch):
    monkeypatch.setenv("MU_KERNEL_CACHE", str(tmp_path))

    def run(legacy):
        if legacy:
            monkeypatch.setenv("MU_LEGACY_KERNEL", "1")
        else:
            monkeypatch.delenv("MU_LEGACY_KERNEL", raising=False)
        a = Tensor(
            [
                [0.5, -1.0, 2.0, 0.25],
                [1.5, 0.0, -0.5, 1.0],
                [-0.25, 0.75, 1.25, -1.5],
            ]
        )
        b = Tensor(
            [
                [1.0, 2.0, -1.0],
                [0.5, -0.5, 2.0],
                [-0.75, 1.5, 0.25],
                [2.0, 0.0, -0.5],
            ]
        )
        t = Tensor([[0.25, -0.5, 1.0], [1.0, 0.5, -0.25], [-0.5, 1.5, 0.0]])
        h = (a * 0.5).matmul(b) + 1.0
        loss = ((h - t) * (h - t)).sum() / 9.0
        stitch = Stitch(loss.node)
        ex = Executor(stitch)
        out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
        return out.buffer.to_list(), dict(ex.stats), ex.peak_live_bytes

    r_out, r_stats, r_peak = run(False)
    l_out, l_stats, l_peak = run(True)
    assert r_out == l_out
    assert r_stats == l_stats
    assert r_peak == l_peak
