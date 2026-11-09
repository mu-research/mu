"""Phase 7: replay cache — skip Kernel IR build + compile on repeat graphs."""

import numpy as np
import pytest

from mu.executor.interpreter import Executor, ReplayCache
from mu.scheduler import Scheduler
from mu.stitch import Op, Stitch
from mu.tensor.core import Tensor


def build_chain(n=64):
    a = Tensor([float(i) for i in range(n)])
    b = Tensor([float(i + 1) for i in range(n)])
    c = Tensor([float(i + 2) for i in range(n)])
    d = Tensor([float(i + 3) for i in range(n)])
    return (a + b * c + d), np.arange(n, dtype=np.float64)


def test_replay_hits_on_identical_graph():
    cache = ReplayCache()
    out1, _ = cache.run(Stitch(build_chain()[0].node), backend="c")
    assert cache.misses == 1 and cache.hits == 0
    out2, ex = cache.run(Stitch(build_chain()[0].node), backend="c")
    assert cache.misses == 1 and cache.hits == 1
    assert out1.data == pytest.approx(out2.data)
    assert ex.stats["c_launches"] == 1
    assert ex.stats["launches"] == 1


def test_replay_matches_interpreter():
    cache = ReplayCache()
    out, _ = cache.run(Stitch(build_chain()[0].node), backend="c")
    ref = Executor(Stitch(build_chain()[0].node)).run()
    assert out.data == pytest.approx(ref.data)


def test_replay_miss_on_new_shape():
    cache = ReplayCache()
    cache.run(Stitch(build_chain()[0].node), backend="c")
    assert cache.misses == 1
    out, _ = cache.run(Stitch(build_chain(128)[0].node), backend="c")
    assert cache.misses == 2 and cache.hits == 0
    assert len(out.data) == 128


def test_replay_miss_on_new_const():
    def build(scalar):
        a = Tensor([1.0, 2.0])
        return a + scalar

    cache = ReplayCache()
    cache.run(Stitch(build(5.0).node), backend="c")
    assert cache.misses == 1
    out, _ = cache.run(Stitch(build(6.0).node), backend="c")
    assert cache.misses == 2 and cache.hits == 0
    assert out.data == pytest.approx([7.0, 8.0])


def test_replay_matmul_group():
    n = 8
    rng = np.random.default_rng(0)
    cache = ReplayCache()
    for _ in range(2):
        a = Tensor(rng.standard_normal((n, n)).tolist())
        b = Tensor(rng.standard_normal((n, n)).tolist())
        out, ex = cache.run(Stitch((a.matmul(b)).node), backend="c")
    assert cache.misses == 1 and cache.hits == 1
    assert ex.stats["c_launches"] == 1


def test_replay_mixed_graph_with_views():
    cache = ReplayCache()
    for _ in range(2):
        a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        out, ex = cache.run(Stitch((a.permute(1, 0) + 1.0).node), backend="c")
    assert cache.misses == 1 and cache.hits == 1
    assert out.data == pytest.approx([2.0, 5.0, 3.0, 6.0, 4.0, 7.0])


def test_replay_no_collision_when_inputs_alias():
    def alias():
        a = Tensor([1.0, 2.0])
        return Stitch(((a * 2.0) + a).node)

    def distinct():
        a = Tensor([1.0, 2.0])
        b = Tensor([3.0, 4.0])
        return Stitch(((a * 2.0) + b).node)

    cache = ReplayCache()
    r_alias, _ = cache.run(alias(), backend="c")
    r_distinct, _ = cache.run(distinct(), backend="c")
    assert r_alias.data == pytest.approx([3.0, 6.0])
    assert r_distinct.data == pytest.approx([5.0, 8.0])
    assert cache.misses == 2


def test_replay_shared_subexpr_chain():
    def build(steps):
        acc = Tensor([6.0, 6.0])
        outs = [acc]
        for j in range(steps):
            w = Tensor([float(j + 1)] * 2)
            outs.append(outs[-1] * w + outs[0])
        return Stitch(outs[-1].node)

    st = build(4)
    fresh = Executor(st).run_candidates(Scheduler(st).schedule(), backend="c")
    cache = ReplayCache()
    replayed, _ = cache.run(build(4), backend="c")
    expected = 6.0
    for j in range(4):
        expected = expected * (j + 1) + 6.0
    assert fresh.data == pytest.approx([expected] * 2)
    assert replayed.data == pytest.approx(fresh.data)


def test_kernel_rejects_wrong_buffer_count():
    from mu.backends.c.runtime import compile_group

    a = Tensor([1.0, 2.0])
    out = a + a
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = {}
    for node in stitch.topo_sort():
        if node.op in (Op.INPUT, Op.CONST):
            values[node] = ex._execute_node(node, values)
    compiled = compile_group(
        groups[0].nodes, out.node, lambda n: ex._resolve_for_kernel(n, values)
    )
    with pytest.raises(RuntimeError, match="expects 1 input buffer"):
        compiled.run([a.buffer, a.buffer])


def test_replay_sum_rebinds_input():
    cache = ReplayCache()
    out1, _ = cache.run(Stitch(Tensor([1.0, 2.0]).sum().node), backend="c")
    out2, _ = cache.run(Stitch(Tensor([10.0, 20.0]).sum().node), backend="c")
    assert out1.data == pytest.approx([3.0])
    assert out2.data == pytest.approx([30.0])
    assert cache.hits == 1 and cache.misses == 1


def test_replay_sum_after_fused_group_updates():
    cache = ReplayCache()
    out1, _ = cache.run(Stitch((Tensor([1.0, 2.0]) * 1.0).sum().node), backend="c")
    out2, _ = cache.run(Stitch((Tensor([10.0, 20.0]) * 1.0).sum().node), backend="c")
    assert out1.data == pytest.approx([3.0])
    assert out2.data == pytest.approx([30.0])
    # One mixed MUL+SUM group (not two groups), so one miss then one hit.
    assert cache.hits == 1 and cache.misses == 1


def _values_for(ex, stitch):
    values = {}
    for node in stitch.topo_sort():
        if node.op in (Op.INPUT, Op.CONST):
            values[node] = ex._execute_node(node, values)
    return values


def _compute_of(groups):
    return [n for n in groups[0].nodes if n.op not in (Op.INPUT, Op.CONST)]


def test_c_run_rejects_stale_fused_buffer():
    from mu.backends.c.runtime import compile_group
    from mu.storage import Buffer

    a = Tensor([1.0, 2.0])
    out = a + a
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = _values_for(ex, stitch)
    compute = _compute_of(groups)
    compiled = compile_group(
        groups[0].nodes, out.node, lambda n: ex._resolve_for_kernel(n, values)
    )
    stale = Buffer.from_values([9.0, 9.0])
    with pytest.raises(RuntimeError, match="stale"):
        ex._eval_compiled(out.node, compiled, [stale], compute, values)


def test_c_run_rejects_stale_matmul_buffer():
    from mu.backends.c.tune import compile_matmul_auto
    from mu.storage import Buffer

    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    out = a.matmul(b)
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = _values_for(ex, stitch)
    compute = _compute_of(groups)
    compiled = compile_matmul_auto(
        groups[0].nodes, out.node, lambda n: ex._resolve_for_kernel(n, values)
    )
    fresh = ex._bind_buffers(compute, values)
    stale = [Buffer.from_values([9.0] * f.numel, dtype=f.dtype) for f in fresh]
    with pytest.raises(RuntimeError, match="stale"):
        ex._eval_compiled_matmul(out.node, compiled, stale, compute, values)


def test_c_run_rejects_stale_sum_buffer():
    from mu.backends.c.runtime import compile_reduction
    from mu.storage import Buffer

    a = Tensor([1.0, 2.0])
    out = a.sum()
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = _values_for(ex, stitch)
    compute = _compute_of(groups)
    compiled = compile_reduction(
        groups[0].nodes, out.node, lambda n: ex._resolve_for_kernel(n, values)
    )
    stale = Buffer.from_values([9.0, 9.0])
    with pytest.raises(RuntimeError, match="stale"):
        ex._eval_compiled_reduction(out.node, compiled, [stale], compute, values)
