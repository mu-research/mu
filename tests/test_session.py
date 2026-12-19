"""Compile sessions: one shared library, plan/execute identity, replay stats."""

import pytest

from mu.backends.c import runtime as c_runtime
from mu.backends.c.region import lower_region
from mu.executor.interpreter import CompileSession, Executor, ReplayCache
from mu.executor.plan import Planner
from mu.region_groups import build_region
from mu.region_ir import UnsupportedKernel
from mu.scheduler import Scheduler
from mu.stitch import Op, Stitch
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


def test_plan_region_returns_region_and_lowered_source():
    (node,) = _mixed()
    stitch = Stitch(node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    planned = Planner(ex)._plan_values(stitch.topo_sort())
    resolve = lambda n: ex._resolve_for_kernel(n, planned)  # noqa: E731
    for candidate in groups:
        compute = [n for n in candidate.nodes if n.op not in (Op.INPUT, Op.CONST)]
        terminals = ex._group_terminals(
            candidate, compute, {n: [] for n in stitch.topo_sort()}, frozenset()
        )
        for terminal in terminals:
            region = build_region(compute, terminal, resolve)
            planned_region, source = c_runtime.plan_region(region)
            assert planned_region is region
            assert source == lower_region(region)


def test_plan_region_rejects_multi_output():
    from mu.region_builders import attention_backward_region

    region = attention_backward_region(1, 1, 8, 4, query_tile=4, key_tile=4)
    with pytest.raises(UnsupportedKernel, match="multi-output"):
        c_runtime.plan_region(region)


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


def test_session_sum_and_views_covered(tmp_path, monkeypatch):
    monkeypatch.setenv("MU_KERNEL_CACHE", str(tmp_path))
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out = (a.permute(1, 0) + 1.0).sum()
    (res, ex) = _realize(Stitch(out.node))
    assert res.data == pytest.approx([27.0])
    assert ex.stats["c_launches"] == 1


def test_session_region_plan_source_identity():
    from mu.executor.routing import GroupKeys, MatmulRoute, route_group

    (node,) = _mixed()
    stitch = Stitch(node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    planned = Planner(ex)._plan_values(stitch.topo_sort())
    plan_resolve = lambda n: ex._resolve_for_kernel(n, planned)  # noqa: E731
    session = CompileSession()
    Planner(ex).plan_into(groups, frozenset(), None, session)
    assert session.plans
    assert all(kind == "region" for kind, _plan in session.plans.values())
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


def test_default_route_matches_interpreter(tmp_path, monkeypatch):
    monkeypatch.setenv("MU_KERNEL_CACHE", str(tmp_path))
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
    ref = Executor(Stitch(loss.node)).run()
    assert out.buffer.to_list() == pytest.approx(ref.data)
    assert ex.stats["c_launches"] > 0
    assert ex.peak_live_bytes > 0
