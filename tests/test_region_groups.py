"""Region builders for legacy composed groups (Stage 3.5a-2, no route switch)."""

import numpy as np
import pytest

from mu.backends.c.lower import lower
from mu.backends.c.region import lower_region
from mu.backends.c.runtime import (
    CompiledKernel,
    _RegionKernel,
    compile_group,
    compile_region,
    compile_source,
)
from mu.executor.routing import route_group
from mu.executor.slots import group_terminals
from mu.dtype import dtypes
from mu.executor.interpreter import Executor, materialize_view
from mu.kernel_ir import build_kernel
from mu.region_groups import (
    build_region,
    copy_region,
    elementwise_multi_region,
    region_from_kernel,
)
from mu.scheduler import Scheduler
from mu.stitch import Node, Op, Stitch
from mu.storage import Handle, View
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


def _check(t, *, generic=False, exact=True):
    stitch = Stitch(t.node)
    compute, ex, values, resolve = _group_parts(stitch, t.node)
    kernel = build_kernel(compute, t.node, resolve)
    region = region_from_kernel(kernel)
    inputs = [kb.buffer for kb in kernel.inputs]
    c_out = compile_group(compute, t.node, resolve).run(
        ex._bind_buffers(compute, values)
    )
    region_out = compile_region(region).run(inputs)
    if generic:
        generic_out = compile_region(region, matmul_schedule="generic").run(inputs)
        assert generic_out.to_list() == region_out.to_list()
    if exact:
        assert region_out.to_list() == c_out.to_list()
    ref = Executor(Stitch(t.node)).run()
    assert np.allclose(
        np.asarray(region_out.to_list(), dtype=np.float64),
        np.asarray(ref.data, dtype=np.float64),
        rtol=1e-4,
        atol=1e-5,
    )
    return region, region_out.to_list()


def test_elementwise_region_matches_kernel():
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


def test_reduction_regions_match_kernel():
    rng = np.random.default_rng(2)
    a = Tensor(rng.standard_normal((3, 4, 2)).tolist())
    _check(a.sum(dim=1))
    _check(a.max(dim=2))
    _check(a.sum())
    _check((a * 2.0).sum(dim=0))
    _check(a.sum(dim=1) * 2.0 + 1.0)
    _check(a.max(dim=0))


def test_reduction_explicit_acc_dtype_region():
    rng = np.random.default_rng(3)
    a = Tensor(rng.standard_normal((4, 5)).tolist())
    out = a.sum(dim=1)
    stitch = Stitch(out.node)
    compute, ex, values, resolve = _group_parts(stitch, out.node)
    for dtype in (dtypes.float32, dtypes.float64):
        kernel = build_kernel(compute, out.node, resolve)
        kernel.acc_dtype = dtype
        region = region_from_kernel(kernel)
        c_out = CompiledKernel(kernel, compile_source(lower(kernel))).run(
            ex._bind_buffers(compute, values)
        )
        region_out = compile_region(region).run([kb.buffer for kb in kernel.inputs])
        assert region_out.to_list() == c_out.to_list()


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
    ],
)
def test_matmul_regions_match_kernel_and_generic(make):
    rng = np.random.default_rng(4)
    t = make(rng)
    _check(t, generic=True)


def test_write_region_matches_kernel():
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
    kernel = build_kernel(compute, pad.node, resolve)
    region = region_from_kernel(kernel)
    c_out = compile_group(compute, pad.node, resolve).run(
        ex._bind_buffers(compute, values)
    )
    region_out = compile_region(region).run([kb.buffer for kb in kernel.inputs])
    assert region_out.to_list() == c_out.to_list()
    assert region_out.to_list() == [0.0, 1.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0]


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
    # Use nodes in the group and both the interior and final terminal.
    region = elementwise_multi_region(compute, [y.node, z.node], resolve)
    assert region.n_outputs == 2
    inputs = [kb.buffer for kb in build_kernel(compute, z.node, resolve).inputs]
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
        kernel = build_kernel(sub, terminal, resolve)
        region = region_from_kernel(kernel)
        c_out = compile_group(sub, terminal, resolve).run(ex._bind_buffers(sub, values))
        region_out = compile_region(region).run([kb.buffer for kb in kernel.inputs])
        assert region_out.to_list() == c_out.to_list()


def test_write_region_direct_matches_kernel_conversion():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    node = Node(op=Op.PAD, inputs=[x.node], shape=(2, 4), dtype=x.dtype, arg=(1, 1))
    pad = Tensor(node=node, shape=(2, 4), dtype=x.dtype)
    stitch = Stitch(pad.node)
    compute, ex, values, resolve = _group_parts(stitch, pad.node)
    direct = build_region(compute, pad.node, resolve)
    kernel = build_kernel(compute, pad.node, resolve)
    converted = region_from_kernel(kernel)
    assert lower_region(direct) == lower_region(converted)
    inputs = [kb.buffer for kb in kernel.inputs]
    assert (
        compile_region(direct).run(inputs).to_list()
        == compile_region(converted).run(inputs).to_list()
        == [0.0, 1.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0]
    )
    rk = _RegionKernel(direct)
    assert rk.write is not None and rk.matmul is None and rk.reduce is None


@pytest.mark.parametrize(
    "make",
    [
        lambda rng: (
            Tensor(rng.standard_normal((3, 4)).tolist()) * 2.0
            + Tensor(rng.standard_normal((3, 4)).tolist())
        ),
        lambda rng: Tensor(rng.standard_normal((3, 4)).tolist()).permute(1, 0).exp(),
        lambda rng: Tensor([[1, 2], [3, 4]]) + Tensor([[5, 6], [7, 8]]) * 2,
        lambda rng: Tensor(rng.standard_normal((3, 4, 2)).tolist()).sum(dim=1),
        lambda rng: Tensor(rng.standard_normal((3, 4, 2)).tolist()).max(dim=2),
        lambda rng: Tensor(rng.standard_normal((3, 4, 2)).tolist()).sum(),
        lambda rng: (Tensor(rng.standard_normal((2, 4)).tolist()) * 2.0).sum(dim=0),
        lambda rng: Tensor([[1.0, 2.0], [3.0, 4.0]]).sum(dim=()),
        lambda rng: Tensor([]).sum(),
        lambda rng: Tensor(rng.standard_normal((4, 6)).tolist()).matmul(
            Tensor(rng.standard_normal((6, 5)).tolist())
        ),
        lambda rng: Tensor(rng.standard_normal((2, 4, 6)).tolist()).matmul(
            Tensor(rng.standard_normal((2, 6, 5)).tolist())
        ),
        lambda rng: Tensor(rng.standard_normal((4, 6)).tolist()).matmul(
            Tensor(rng.standard_normal((5, 6)).tolist()).permute(1, 0)
        ),
        lambda rng: (
            (Tensor(rng.standard_normal((4, 6)).tolist()) * 2.0).matmul(
                Tensor(rng.standard_normal((6, 5)).tolist())
            )
            * 3.0
        ),
        lambda rng: (lambda x: x.matmul(x))(
            Tensor(rng.standard_normal((4, 4)).tolist())
        ),
    ],
)
def test_direct_region_builder_matches_kernel_conversion(make):
    rng = np.random.default_rng(9)
    t = make(rng)
    stitch = Stitch(t.node)
    compute, ex, values, resolve = _group_parts(stitch, t.node)
    direct = build_region(compute, t.node, resolve)
    kernel = build_kernel(compute, t.node, resolve)
    converted = region_from_kernel(kernel)
    assert direct == converted
    assert lower_region(direct) == lower_region(converted)
    inputs = [kb.buffer for kb in kernel.inputs]
    assert (
        compile_region(direct).run(inputs).to_list()
        == compile_region(converted).run(inputs).to_list()
    )
    rk = _RegionKernel(direct)
    assert (rk.write is not None) == (kernel.write is not None)
    assert (rk.reduce is not None) == (kernel.reduce is not None)
    assert (rk.matmul is not None) == (kernel.matmul is not None)
    if kernel.matmul is not None:
        assert rk.matmul.k == kernel.matmul.k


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
