"""GCD threading for composed elementwise/reduction regions: parity and threshold."""

import os
import sys

import numpy as np
import pytest

from mu.backends.c.region import lower_region
from mu.backends.c.runtime import compile_region
from mu.executor.interpreter import Executor
from mu.region_groups import build_region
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


def _region_and_buffers(t):
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    assert len(groups) == 1
    compute = [n for n in groups[0].nodes if n.op not in (Op.INPUT, Op.CONST)]
    ex = Executor(stitch)
    values = _values(ex, stitch)
    resolve = lambda n: ex._resolve_for_kernel(n, values)  # noqa: E731
    region = build_region(compute, t.node, resolve)
    return region, ex._bind_buffers(compute, values)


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
def test_threaded_element_and_reduction_bit_identical(make, monkeypatch):
    rng = np.random.default_rng(0)
    t = make(rng)
    region, buffers = _region_and_buffers(t)
    monkeypatch.setenv("MU_THREADS", "1")
    serial_src = lower_region(region)
    assert "dispatch_apply_f" not in serial_src
    serial = compile_region(region)
    monkeypatch.setenv("MU_THREADS", "4")
    monkeypatch.setenv("MU_THREAD_MIN_ELEMS", "1")
    threaded_src = lower_region(region)
    assert threaded_src.count("void kernel(") == 1
    assert "dispatch_apply_f(4," in threaded_src
    threaded = compile_region(region)
    want = serial.run(buffers).to_list()
    got = threaded.run(buffers).to_list()
    assert got == want
    ref = Executor(Stitch(t.node)).run().data
    assert got == pytest.approx(ref, rel=1e-5, abs=1e-6)


@pytest.mark.skipif(sys.platform != "darwin", reason="GCD threading is Darwin-only")
def test_element_threshold_keeps_small_serial(monkeypatch):
    monkeypatch.setenv("MU_THREADS", "4")
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[1.0, 1.0], [1.0, 1.0]])
    t = a + b
    region, buffers = _region_and_buffers(t)
    monkeypatch.delenv("MU_THREAD_MIN_ELEMS", raising=False)
    assert "dispatch_apply_f" not in lower_region(region)
    monkeypatch.setenv("MU_THREAD_MIN_ELEMS", "1")
    src = lower_region(region)
    assert "dispatch_apply_f(2," in src
    got = compile_region(region).run(buffers).to_list()
    ref = Executor(Stitch(t.node)).run().data
    assert got == pytest.approx(ref)


@pytest.mark.skipif(sys.platform != "darwin", reason="GCD threading is Darwin-only")
def test_threaded_capture_and_replay(monkeypatch):
    monkeypatch.setenv("MU_THREADS", "4")
    monkeypatch.setenv("MU_THREAD_MIN_ELEMS", "1")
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
