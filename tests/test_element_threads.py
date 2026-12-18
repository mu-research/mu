"""GCD threading for elementwise and reduction kernels: parity and threshold."""

import os
import sys

import numpy as np
import pytest

from mu.backends.c import tune
from mu.backends.c.group import lower_group
from mu.backends.c.lower import lower
from mu.backends.c.runtime import CompiledKernel, compile_source
from mu.executor.interpreter import Executor
from mu.kernel_ir import build_kernel
from mu.scheduler import Scheduler
from mu.stitch import FAMILY, Op, Stitch
from mu.storage import Handle
from mu.tensor.core import Tensor


@pytest.fixture(autouse=True)
def _restore_env():
    keys = ("MU_THREADS", "MU_THREAD_MIN_ELEMS")
    old = {k: os.environ.get(k) for k in keys}
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _values(ex, stitch):
    values = {}
    for n in stitch.topo_sort():
        if n.op is Op.INPUT:
            values[n] = Handle(node=n, shape=n.shape, dtype=n.dtype, buffer=n.value)
        elif n.op is Op.CONST:
            values[n] = n.value
    for n in stitch.topo_sort():
        if FAMILY.get(n.op) == "view":
            ex._materialize_view(n, values)
    return values


def _kernel_and_buffers(t):
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    assert len(groups) == 1
    compute = [n for n in groups[0].nodes if n.op not in (Op.INPUT, Op.CONST)]
    ex = Executor(stitch)
    values = _values(ex, stitch)
    kernel = build_kernel(compute, t.node, lambda n: ex._resolve_for_kernel(n, values))
    return kernel, ex._bind_buffers(compute, values)


@pytest.mark.skipif(sys.platform != "darwin", reason="GCD threading is Darwin-only")
@pytest.mark.parametrize(
    "make",
    [
        lambda rng: (
            Tensor(rng.standard_normal((7, 5)).tolist()) * 2.0
            + Tensor(rng.standard_normal((7, 5)).tolist())
        ),
        lambda rng: (
            Tensor(rng.standard_normal((2, 3, 4, 5)).tolist())
            + Tensor(rng.standard_normal((1, 3, 1, 5)).tolist())
        ).exp(),
        lambda rng: Tensor(rng.standard_normal(17).tolist()).tanh(),
        lambda rng: Tensor(rng.standard_normal((7, 9)).tolist()).sum(dim=1),
        lambda rng: (
            Tensor(rng.standard_normal((6, 8, 5)).tolist()).max(dim=1) * 2.0 + 1.0
        ),
        lambda rng: (Tensor(rng.standard_normal((6, 8)).tolist()) * 1.5).sum(dim=0),
        lambda rng: Tensor(rng.standard_normal((2, 5, 3, 4)).tolist()).sum(dim=2),
        lambda rng: (
            (Tensor(rng.standard_normal((2, 3, 8, 16)).tolist()) * 0.5).exp().sum(dim=3)
        ),
    ],
)
def test_threaded_element_and_reduction_bit_identical(make):
    rng = np.random.default_rng(0)
    t = make(rng)
    kernel, buffers = _kernel_and_buffers(t)
    serial_src = lower(kernel)
    threaded_src = lower(kernel, threads=4)
    assert "dispatch_apply_f" not in serial_src
    assert threaded_src.count("void kernel(") == 1
    assert "dispatch_apply_f(4," in threaded_src
    serial = CompiledKernel(kernel, compile_source(serial_src))
    threaded = CompiledKernel(kernel, compile_source(threaded_src))
    want = serial.run(buffers).to_list()
    got = threaded.run(buffers).to_list()
    assert got == want
    ref = Executor(Stitch(t.node)).run().data
    assert got == pytest.approx(ref, rel=1e-5, abs=1e-6)


@pytest.mark.skipif(sys.platform != "darwin", reason="GCD threading is Darwin-only")
def test_element_threshold_keeps_small_serial():
    os.environ["MU_THREADS"] = "4"
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[1.0, 1.0], [1.0, 1.0]])
    t = a + b
    kernel, _ = _kernel_and_buffers(t)
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = _values(ex, stitch)
    resolve = lambda n: ex._resolve_for_kernel(n, values)  # noqa: E731
    os.environ.pop("MU_THREAD_MIN_ELEMS", None)
    assert tune.element_thread_count(kernel) == 1
    _, src = lower_group(groups[0].nodes, t.node, resolve)
    assert "dispatch_apply_f" not in src

    os.environ["MU_THREAD_MIN_ELEMS"] = "1"
    assert tune.element_thread_count(kernel) == 2
    _, src = lower_group(groups[0].nodes, t.node, resolve)
    assert "dispatch_apply_f" in src


@pytest.mark.skipif(sys.platform != "darwin", reason="GCD threading is Darwin-only")
def test_threaded_capture_and_replay():
    os.environ["MU_THREADS"] = "4"
    os.environ["MU_THREAD_MIN_ELEMS"] = "1"
    rng = np.random.default_rng(1)
    a = Tensor(rng.standard_normal((32, 32)).tolist())
    b = Tensor(rng.standard_normal((32, 32)).tolist())
    loss = ((a + b) * 2.0).sum()
    stitch = Stitch(loss.node)
    ex = Executor(stitch)
    program = ex.capture(Scheduler(stitch).schedule())
    program.replay(
        {program.input_slots[a.node]: a.buffer, program.input_slots[b.node]: b.buffer}
    )
    ref = Executor(Stitch(loss.node)).run().data
    assert program.value(loss.node).to_list() == pytest.approx(ref)
