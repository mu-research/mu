"""Stage 2 S2.2: generic and tuned matmul schedules agree and match old source."""

import sys

import pytest

from mu.backends.c.lower import lower, lower_matmul
from mu.backends.c.runtime import CompiledKernel, compile_source
from mu.executor.interpreter import Executor
from mu.executor.plan import Planner
from mu.kernel_ir import UnsupportedKernel, build_kernel, build_matmul
from mu.scheduler import Scheduler
from mu.stitch import FAMILY, Op, Stitch
from mu.storage import Handle
from mu.tensor.core import Tensor

CASES = [
    ("plain", lambda: Tensor.randn(2, 2).matmul(Tensor.randn(2, 2))),
    ("batched", lambda: Tensor.randn(2, 3, 4).matmul(Tensor.randn(2, 4, 5))),
    ("alias", lambda: (lambda x: x.matmul(x))(Tensor.randn(2, 2))),
    (
        "int",
        lambda: Tensor([[1, 2], [3, 4]]).matmul(Tensor([[5, 6], [7, 8]])),
    ),
    (
        "prologue_a",
        lambda: (Tensor.randn(2, 2) * 2.0).matmul(Tensor.randn(2, 2)),
    ),
    (
        "prologue_b",
        lambda: Tensor.randn(2, 2).matmul(Tensor.randn(2, 2) + 1.0),
    ),
    (
        "epilogue",
        lambda: Tensor.randn(2, 2).matmul(Tensor.randn(2, 2)) * 2.0 + 1.0,
    ),
    (
        "prologue_epilogue",
        lambda: (Tensor.randn(2, 2) * 2.0).matmul(Tensor.randn(2, 2)) * 3.0,
    ),
    (
        "transposed_a",
        lambda: Tensor.randn(2, 3).permute(1, 0).matmul(Tensor.randn(2, 4)),
    ),
    (
        "transposed_b",
        lambda: Tensor.randn(3, 2).matmul(Tensor.randn(4, 2).permute(1, 0)),
    ),
    (
        "alias_epilogue",
        lambda: (lambda x: x.matmul(x) * 2.0 + 1.0)(Tensor.randn(2, 2)),
    ),
    (
        "int_epilogue",
        lambda: Tensor([[1, 2], [3, 4]]).matmul(Tensor([[5, 6], [7, 8]])) + 1,
    ),
    (
        "batched_epilogue",
        lambda: Tensor.randn(2, 3, 4).matmul(Tensor.randn(2, 4, 5)) * 3.0 + 1.0,
    ),
    (
        "batched_prologue_epilogue",
        lambda: (Tensor.randn(2, 3, 4) * 2.0).matmul(Tensor.randn(2, 4, 5)) * 3.0 + 1.0,
    ),
]


def _case(t):
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    assert len(groups) == 1
    compute = [n for n in groups[0].nodes if n.op not in (Op.INPUT, Op.CONST)]
    return stitch, compute


def _planned_resolve(stitch):
    ex = Executor(stitch)
    planned = Planner(ex)._plan_values(stitch.topo_sort())

    def resolve(n):
        return ex._resolve_for_kernel(n, planned)

    return resolve


def _actual(stitch):
    ex = Executor(stitch)
    values = {}
    topo = stitch.topo_sort()
    for n in topo:
        if n.op is Op.INPUT:
            values[n] = Handle(node=n, shape=n.shape, dtype=n.dtype, buffer=n.value)
        elif n.op is Op.CONST:
            values[n] = n.value
    for n in topo:
        if FAMILY.get(n.op) == "view":
            ex._materialize_view(n, values)
    return ex, values


def _run(kernel, buffers, variant):
    kernel.schedule.variant = variant
    compiled = CompiledKernel(kernel, compile_source(lower(kernel)))
    return compiled.run(buffers).to_list()


@pytest.mark.parametrize("name,make", CASES)
def test_tuned_source_matches_the_old_emitter(name, make):
    t = make()
    stitch, compute = _case(t)
    resolve = _planned_resolve(stitch)
    old = build_matmul(compute, t.node, resolve)
    new = build_kernel(compute, t.node, resolve)
    assert lower(new) == lower_matmul(old, (16, 16, 16))


@pytest.mark.parametrize("name,make", CASES)
def test_generic_and_tuned_are_bit_identical(name, make):
    t = make()
    stitch, compute = _case(t)
    ex, values = _actual(stitch)
    resolve = lambda n: ex._resolve_for_kernel(n, values)  # noqa: E731
    kernel = build_kernel(compute, t.node, resolve)
    buffers = ex._bind_buffers(compute, values)

    tuned = _run(kernel, buffers, "tuned")
    generic = _run(kernel, buffers, "generic")
    assert tuned == generic

    ref = Executor(Stitch(t.node)).run()
    assert tuned == pytest.approx(ref.data, rel=1e-5, abs=1e-6)


@pytest.mark.skipif(sys.platform != "darwin", reason="threaded matmul is Darwin-only")
def test_threaded_schedule_matches_serial():
    t = Tensor.randn(4, 8, 8).matmul(Tensor.randn(4, 8, 8))
    stitch, compute = _case(t)
    ex, values = _actual(stitch)
    resolve = lambda n: ex._resolve_for_kernel(n, values)  # noqa: E731
    kernel = build_kernel(compute, t.node, resolve)
    buffers = ex._bind_buffers(compute, values)

    serial = _run(kernel, buffers, "tuned")
    kernel.schedule.nthreads = 2
    threaded = _run(kernel, buffers, "tuned")
    assert serial == threaded


def test_unknown_schedule_is_rejected():
    t = Tensor.randn(2, 2).matmul(Tensor.randn(2, 2))
    stitch, compute = _case(t)
    ex, values = _actual(stitch)
    kernel = build_kernel(compute, t.node, lambda n: ex._resolve_for_kernel(n, values))
    kernel.schedule.variant = "nope"
    with pytest.raises(UnsupportedKernel, match="schedule"):
        lower(kernel)


def test_double_accumulation_schedules_agree(monkeypatch):
    monkeypatch.setenv("MU_ACC", "double")
    t = Tensor.randn(2, 2).matmul(Tensor.randn(2, 2)) * 2.0 + 1.0
    stitch, compute = _case(t)
    ex, values = _actual(stitch)
    resolve = lambda n: ex._resolve_for_kernel(n, values)  # noqa: E731
    kernel = build_kernel(compute, t.node, resolve)
    buffers = ex._bind_buffers(compute, values)
    assert _run(kernel, buffers, "tuned") == _run(kernel, buffers, "generic")
