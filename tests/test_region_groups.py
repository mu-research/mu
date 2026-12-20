"""Region builders for scheduled composed groups (differential vs interpreter)."""

import numpy as np
import pytest

from mu.backends.c.runtime import compile_region
from mu.dtype import dtypes
from mu.executor.interpreter import Executor, materialize_view
from mu.executor.routing import route_group
from mu.executor.slots import group_terminals
from mu.region_groups import (
    build_region,
    copy_region,
    elementwise_multi_region,
)
from mu.region_ir import For, Reduce
from mu.region_ir import UnsupportedKernel
from mu.scheduler import Scheduler
from mu.stitch import Node, Op, Stitch
from mu.storage import Buffer, Handle, View
from mu.tensor.core import Tensor


def _values(ex, stitch):
    values = {}
    for n in stitch.topo_sort():
        if n.op is Op.INPUT:
            values[n] = Handle(node=n, shape=n.shape, dtype=n.dtype, buffer=n.value)
        elif n.op is Op.CONST:
            values[n] = n.value
        else:
            values[n] = ex._execute_node(n, values)
    return values


def _group_for(stitch, terminal):
    groups = Scheduler(stitch).schedule()
    for group in groups:
        if terminal in group.nodes:
            return group
    raise AssertionError("terminal not in any scheduled group")


def _group_parts(stitch, terminal):
    group = _group_for(stitch, terminal)
    compute = [n for n in group.nodes if n.op not in (Op.INPUT, Op.CONST)]
    ex = Executor(stitch)
    values = _values(ex, stitch)
    resolve = lambda n: ex._resolve_for_kernel(n, values)  # noqa: E731
    return compute, ex, values, resolve


def _find(stmts, kind):
    for st in stmts:
        if isinstance(st, kind):
            return st
        if isinstance(st, For):
            found = _find(st.body, kind)
            if found is not None:
                return found
    return None


def _check(t, *, generic=False):
    stitch = Stitch(t.node)
    compute, ex, values, resolve = _group_parts(stitch, t.node)
    region = build_region(compute, t.node, resolve)
    inputs = ex._bind_buffers(compute, values)
    compiled = compile_region(region)
    region_out = compiled.run(inputs)
    if generic:
        generic_out = compile_region(region, matmul_schedule="generic").run(inputs)
        assert generic_out.to_list() == region_out.to_list()
    ref = Executor(Stitch(t.node)).run()
    assert np.allclose(
        np.asarray(region_out.to_list(), dtype=np.float64),
        np.asarray(ref.data, dtype=np.float64),
        rtol=1e-4,
        atol=1e-5,
    )
    return region, region_out.to_list(), compiled


def test_elementwise_region_matches_interpreter():
    rng = np.random.default_rng(0)
    a = Tensor(rng.standard_normal((3, 5)).tolist())
    b = Tensor(rng.standard_normal((3, 5)).tolist())
    _check(a * b + 2.0)
    _check((a.exp() + a * a).sqrt())


def test_elementwise_broadcast_and_strided_view_region():
    rng = np.random.default_rng(1)
    a = Tensor(rng.standard_normal((2, 1)).tolist())
    b = Tensor(rng.standard_normal((1, 4)).tolist())
    _check(a + b * 3.0)
    base = Tensor(rng.standard_normal((3, 4)).tolist())
    _check(base.permute(1, 0) + Tensor(rng.standard_normal((4, 3)).tolist()))


def test_elementwise_int_region():
    a = Tensor([[1, 2], [3, 4]])
    b = Tensor([[5, 6], [7, 8]])
    _check(a + b * a)


def test_elementwise_int_division_rejected():
    a = Tensor([[4, 6]])
    b = Tensor([[2, 3]])
    t = a / b
    stitch = Stitch(t.node)
    compute, ex, values, resolve = _group_parts(stitch, t.node)
    with pytest.raises(UnsupportedKernel, match="division"):
        build_region(compute, t.node, resolve)
    out = Executor(stitch).run_candidates(Scheduler(stitch).schedule(), backend="c")
    assert out.data == pytest.approx([2.0, 2.0])


def test_reduction_regions_match_interpreter():
    rng = np.random.default_rng(2)
    a = Tensor(rng.standard_normal((3, 4, 2)).tolist())
    _check(a.sum(dim=1))
    _check(a.max(dim=2))
    _check(a.sum())
    _check((a * 2.0).sum(dim=0))
    _check(a.sum(dim=1) * 2.0 + 1.0)
    _check(a.max(dim=0))


def test_reduction_region_numeric_metadata():
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    region, _, compiled = _check(a.sum(dim=1))
    red = _find(region.body, Reduce)
    assert red is not None and red.acc_dtype is dtypes.float64
    assert compiled.reduce is not None
    assert compiled.matmul is None and compiled.write is None


def test_reduction_empty_axis_and_empty_axes():
    _check(Tensor([]).sum())
    _check(Tensor([[1.0, 2.0], [3.0, 4.0]]).sum(dim=()))


def test_reduction_dtype_changing_epilogue_rejected():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    t = a.sum(dim=1).eq(0.0)
    stitch = Stitch(t.node)
    compute, ex, values, resolve = _group_parts(stitch, t.node)
    with pytest.raises(UnsupportedKernel, match="preserve dtype"):
        build_region(compute, t.node, resolve)
    out = Executor(stitch).run_candidates(Scheduler(stitch).schedule(), backend="c")
    assert out.data == [False, False]


def test_reduction_axes_mismatch_rejected():
    t = Tensor([[1.0, 2.0], [3.0, 4.0]]).sum()
    t.node.arg = (0, 1, 2)
    stitch = Stitch(t.node)
    group = _group_for(stitch, t.node)
    compute = [n for n in group.nodes if n.op not in (Op.INPUT, Op.CONST)]
    with pytest.raises(ValueError, match="axes"):
        build_region(
            compute,
            t.node,
            lambda n: (_ for _ in ()).throw(AssertionError("unreachable")),
        )


def test_max_empty_axis_rejected():
    t = Tensor([]).max()
    stitch = Stitch(t.node)
    group = _group_for(stitch, t.node)
    compute = [n for n in group.nodes if n.op not in (Op.INPUT, Op.CONST)]
    with pytest.raises(UnsupportedKernel, match="empty"):
        build_region(
            compute,
            t.node,
            lambda n: (_ for _ in ()).throw(AssertionError("unreachable")),
        )


@pytest.mark.parametrize(
    "make",
    [
        lambda rng: Tensor(rng.standard_normal((4, 6)).tolist()).matmul(
            Tensor(rng.standard_normal((6, 5)).tolist())
        ),
        lambda rng: (Tensor(rng.standard_normal((2, 4, 6)).tolist())).matmul(
            Tensor(rng.standard_normal((2, 6, 5)).tolist())
        ),
        lambda rng: Tensor(rng.standard_normal((4, 6)).tolist()).matmul(
            Tensor(rng.standard_normal((5, 6)).tolist()).T
        ),
        lambda rng: (Tensor(rng.standard_normal((4, 6)).tolist()) * 2.0).matmul(
            Tensor(rng.standard_normal((6, 5)).tolist())
        ),
        lambda rng: Tensor(rng.standard_normal((4, 6)).tolist()).matmul(
            Tensor(rng.standard_normal((6, 5)).tolist()) + 1.0
        ),
        lambda rng: (
            Tensor(rng.standard_normal((4, 6)).tolist()).matmul(
                Tensor(rng.standard_normal((6, 5)).tolist())
            )
            * 2.0
            + 1.0
        ),
        lambda rng: (
            (Tensor(rng.standard_normal((4, 6)).tolist()) * 2.0).matmul(
                Tensor(rng.standard_normal((6, 5)).tolist())
            )
            * 3.0
        ),
        lambda rng: (Tensor(rng.standard_normal((2, 4, 6)).tolist()) * 0.5).matmul(
            Tensor(rng.standard_normal((2, 6, 5)).tolist())
        ),
        lambda rng: (
            (Tensor(rng.standard_normal((2, 4, 6)).tolist()) * 2.0).matmul(
                Tensor(rng.standard_normal((2, 6, 5)).tolist())
            )
            + 1.0
        ),
        lambda rng: (lambda x: x.matmul(x))(
            Tensor(rng.standard_normal((4, 4)).tolist())
        ),
        lambda rng: Tensor([[1, 2], [3, 4]]).matmul(Tensor([[5, 6], [7, 8]])) + 1,
        lambda rng: (
            Tensor(rng.standard_normal((4, 6)).tolist()).matmul(
                Tensor(rng.standard_normal((6, 5)).tolist())
            )
            * 2.0
            + 1.0
        ),
    ],
)
def test_matmul_regions_match_interpreter_and_generic(make):
    rng = np.random.default_rng(4)
    _check(make(rng), generic=True)


def test_matmul_bool_rejected():
    a = Tensor([[True, False], [False, True]])
    b = Tensor([[True, True], [False, False]])
    t = a.matmul(b)
    stitch = Stitch(t.node)
    compute, ex, values, resolve = _group_parts(stitch, t.node)
    with pytest.raises(UnsupportedKernel, match="bool"):
        build_region(compute, t.node, resolve)


def test_write_region_matches_interpreter():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    node = Node(
        op=Op.PAD,
        inputs=[x.node],
        shape=(2, 4),
        dtype=x.dtype,
        arg=(1, 1),
    )
    pad = Tensor(node=node, shape=(2, 4), dtype=x.dtype)
    stitch = Stitch(pad.node)
    compute, ex, values, resolve = _group_parts(stitch, pad.node)
    region = build_region(compute, pad.node, resolve)
    compiled = compile_region(region)
    inputs = ex._bind_buffers(compute, values)
    region_out = compiled.run(inputs)
    assert region_out.to_list() == [0.0, 1.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0]
    assert compiled.write is not None
    assert compiled.matmul is None and compiled.reduce is None


def test_copy_region_matches_materialize():
    base = Tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4).tolist())
    view = View(base.buffer, (2, 4, 3), (12, 1, 4), 0)
    want = materialize_view(view)
    region = copy_region(view.shape, view.strides, view.offset, base.dtype)
    got = compile_region(region).run([base.buffer])
    assert got.to_list() == want.to_list()


def test_elementwise_multi_output_region():
    rng = np.random.default_rng(5)
    a = Tensor(rng.standard_normal((2, 3)).tolist())
    b = Tensor(rng.standard_normal((2, 3)).tolist())
    y = a + b
    z = y * 2.0
    stitch = Stitch(z.node)
    group = _group_for(stitch, z.node)
    compute = [n for n in group.nodes if n.op not in (Op.INPUT, Op.CONST)]
    ex = Executor(stitch)
    values = _values(ex, stitch)
    resolve = lambda n: ex._resolve_for_kernel(n, values)  # noqa: E731
    region = elementwise_multi_region(compute, [y.node, z.node], resolve)
    assert region.n_outputs == 2
    inputs = ex._bind_buffers(compute, values)
    outs = compile_region(region).run(inputs)
    assert len(outs) == 2
    ref_y = Executor(Stitch(y.node)).run()
    ref_z = Executor(Stitch(z.node)).run()
    assert np.allclose(outs[0].to_list(), ref_y.data)
    assert np.allclose(outs[1].to_list(), ref_z.data)


def test_keep_prologue_terminal_builds_regions():
    rng = np.random.default_rng(6)
    a = rng.standard_normal((4, 8))
    b = rng.standard_normal((8, 4))
    ta = Tensor(a.tolist())
    scaled = ta * 2.0
    t = scaled.matmul(Tensor(b.tolist()))
    stitch = Stitch(t.node)
    group = _group_for(stitch, t.node)
    compute = [n for n in group.nodes if n.op not in (Op.INPUT, Op.CONST)]
    ex = Executor(stitch)
    values = _values(ex, stitch)
    resolve = lambda n: ex._resolve_for_kernel(n, values)  # noqa: E731
    consumers = {n: [] for n in stitch.topo_sort()}
    keep = frozenset({scaled.node})
    terminals = group_terminals(compute, consumers, set(stitch.roots), keep)
    route = route_group(compute)
    assert len(terminals) >= 1
    for terminal in terminals:
        sub = route.prologue if terminal in route.pro_set else compute
        region = build_region(sub, terminal, resolve)
        region_out = compile_region(region).run(ex._bind_buffers(sub, values))
        ref = Executor(Stitch(terminal)).run()
        assert np.allclose(region_out.to_list(), ref.data, rtol=1e-4, atol=1e-5)


def test_direct_batched_matmul_marks_batch_axes_parallel():
    rng = np.random.default_rng(10)
    t = Tensor(rng.standard_normal((2, 4, 6)).tolist()).matmul(
        Tensor(rng.standard_normal((2, 6, 5)).tolist())
    )
    stitch = Stitch(t.node)
    compute, ex, values, resolve = _group_parts(stitch, t.node)
    region = build_region(compute, t.node, resolve)
    assert region.name == "matmul"
    assert region.body[0].axis.kind == "parallel"


def test_build_region_rejects_terminal_not_in_group():
    a = Tensor([1.0, 2.0])
    b = Tensor([3.0, 4.0])
    out = a + b
    stitch = Stitch(out.node)
    ex = Executor(stitch)
    with pytest.raises(ValueError, match="terminal"):
        build_region([], out.node, lambda n: ex._resolve_for_kernel(n, {}))


def test_compiled_region_metadata_for_kinds():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    _, _, mm = _check(a.matmul(b), generic=True)
    assert mm.matmul is not None and mm.matmul.k == 2
    assert mm.reduce is None and mm.write is None
    _, _, red = _check(a.sum(dim=1))
    assert red.reduce is not None
    assert red.matmul is None and red.write is None
    _, _, elem = _check(a + b)
    assert elem.write is None and elem.matmul is None and elem.reduce is None


@pytest.mark.parametrize(
    "make",
    [
        lambda: Tensor.zeros(0, 3) + 1.0,
        lambda: Tensor.zeros(2, 0).sum(dim=0),
        lambda: Tensor.zeros(2, 0).max(dim=0),
        lambda: Tensor.zeros(0, 3).matmul(Tensor.zeros(3, 2)),
        lambda: Tensor.zeros(2, 0).matmul(Tensor.zeros(0, 3)),
    ],
)
def test_empty_output_regions_compile(make):
    t = make()
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    ref = Executor(Stitch(t.node)).run()
    assert ex.stats["c_launches"] == 1
    assert out.shape == t.shape
    assert out.data == ref.data


def test_empty_copy_region_compiles():
    region = copy_region((0, 3), (3, 1), 0, dtypes.float32)
    compiled = compile_region(region)
    out = compiled.run([Buffer(bytearray(0), dtypes.float32)])
    assert out.numel == 0
