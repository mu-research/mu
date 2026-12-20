"""GCD threading for composed matmul regions: thresholding and bit-identical parity."""

import os
import sys

import numpy as np
import pytest

from mu.backends.c.region import lower_region
from mu.executor.interpreter import Executor
from mu.region_groups import build_region
from mu.scheduler import Scheduler
from mu.stitch import Op, Stitch
from mu.storage import Handle
from mu.tensor.core import Tensor


def _run(t, threads):
    os.environ["MU_THREADS"] = str(threads)
    os.environ["MU_THREAD_MIN_WORK"] = "1"
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    return np.asarray(out.data, dtype=np.float64).reshape(out.shape)


@pytest.fixture(autouse=True)
def _restore_threads():
    old_t = os.environ.get("MU_THREADS")
    old_w = os.environ.get("MU_THREAD_MIN_WORK")
    yield
    if old_t is None:
        os.environ.pop("MU_THREADS", None)
    else:
        os.environ["MU_THREADS"] = old_t
    if old_w is None:
        os.environ.pop("MU_THREAD_MIN_WORK", None)
    else:
        os.environ["MU_THREAD_MIN_WORK"] = old_w


def _region_for(t):
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = {}
    for n in stitch.topo_sort():
        if n.op is Op.INPUT:
            values[n] = Handle(node=n, shape=n.shape, dtype=n.dtype, buffer=n.value)
        elif n.op is Op.CONST:
            values[n] = n.value
    compute = [n for n in groups[0].nodes if n.op not in (Op.INPUT, Op.CONST)]
    return build_region(compute, t.node, lambda n: ex._resolve_for_kernel(n, values))


def test_small_stays_serial():
    os.environ["MU_THREADS"] = "4"
    os.environ.pop("MU_THREAD_MIN_WORK", None)
    a = np.ones((2, 3, 4)).tolist()
    b = np.ones((2, 4, 5)).tolist()
    region = _region_for(Tensor(a).matmul(Tensor(b)))
    assert "dispatch_apply_f" not in lower_region(region)


@pytest.mark.skipif(sys.platform != "darwin", reason="threaded matmul is Darwin-only")
def test_large_uses_threads():
    os.environ["MU_THREADS"] = "4"
    os.environ["MU_THREAD_MIN_WORK"] = "1"
    a = np.ones((128, 256)).tolist()
    b = np.ones((256, 128)).tolist()
    region = _region_for(Tensor(a).matmul(Tensor(b)))
    src = lower_region(region)
    assert "dispatch_apply_f" in src


@pytest.mark.skipif(sys.platform != "darwin", reason="threaded matmul is Darwin-only")
def test_single_batch_dim_uses_row_threads():
    os.environ["MU_THREADS"] = "2"
    os.environ["MU_THREAD_MIN_WORK"] = "1"
    a = np.ones((1, 4, 8)).tolist()
    b = np.ones((1, 8, 4)).tolist()
    region = _region_for(Tensor(a).matmul(Tensor(b)))
    assert "dispatch_apply_f" in lower_region(region)


def test_threaded_matches_serial_no_batch():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((128, 256))
    b = rng.standard_normal((256, 128))
    g1 = _run(Tensor(a.tolist()).matmul(Tensor(b.tolist())), 1)
    g4 = _run(Tensor(a.tolist()).matmul(Tensor(b.tolist())), 4)
    assert np.array_equal(g1, g4)


def test_threaded_matches_serial_batched():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((2, 2, 32, 16))
    b = rng.standard_normal((2, 2, 16, 32))
    g1 = _run(Tensor(a.tolist()).matmul(Tensor(b.tolist())), 1)
    g4 = _run(Tensor(a.tolist()).matmul(Tensor(b.tolist())), 4)
    assert np.array_equal(g1, g4)


def test_threaded_matches_serial_epilogue():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((64, 128))
    b = rng.standard_normal((128, 64))
    g1 = _run(Tensor(a.tolist()).matmul(Tensor(b.tolist())) * 2.0, 1)
    g4 = _run(Tensor(a.tolist()).matmul(Tensor(b.tolist())) * 2.0, 4)
    assert np.array_equal(g1, g4)


def test_threads_zero_forces_serial():
    rng = np.random.default_rng(3)
    a = rng.standard_normal((128, 256))
    b = rng.standard_normal((256, 128))
    g1 = _run(Tensor(a.tolist()).matmul(Tensor(b.tolist())), 1)
    g0 = _run(Tensor(a.tolist()).matmul(Tensor(b.tolist())), 0)
    assert np.array_equal(g1, g0)
