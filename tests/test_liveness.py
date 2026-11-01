"""Phase 9a: liveness — dead buffers free at last use; peak is accounted.

`Executor` previously held every value until the end of the run, so peak
memory was everything ever computed. Now each value drops out of `values`
after its last consumer runs (never the root), and `peak_live_bytes`
tracks the high-water mark of executor-allocated base buffers (shared
views count once; caller-owned INPUT bases never count).
"""

import numpy as np
import pytest

from mu.executor.executor import Executor
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor


def test_chain_peak_is_two_buffers_not_three():
    a = Tensor([1.0, 2.0, 3.0, 4.0])
    b = Tensor([5.0, 6.0, 7.0, 8.0])
    c = Tensor([2.0, 2.0, 2.0, 2.0])
    d = Tensor([3.0, 3.0, 3.0, 3.0])
    out = a + b * c + d
    stitch = Stitch(out.node)
    ex = Executor(stitch)
    got = ex.run()
    want = (
        np.array([1.0, 2.0, 3.0, 4.0])
        + np.array([5.0, 6.0, 7.0, 8.0]) * 2.0
        + np.array([3.0, 3.0, 3.0, 3.0])
    )
    assert np.allclose(np.asarray(got.data, dtype=np.float64), want)
    # Three buffers are allocated over the run, but at most two are alive
    # at once (each intermediate dies when its consumer finishes).
    assert ex.stats["bytes_written"] == 3 * got.buffer.nbytes
    assert ex.peak_live_bytes == 2 * got.buffer.nbytes
    assert ex.live_bytes == got.buffer.nbytes


def test_views_share_one_live_entry():
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out = a.permute(1, 0) + 1.0
    stitch = Stitch(out.node)
    ex = Executor(stitch)
    got = ex.run()
    assert np.allclose(
        np.asarray(got.data, dtype=np.float64).reshape(3, 2),
        (np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).T + 1.0),
    )
    # The permute is a view over the caller-owned input (never counted);
    # only the add output is executor-allocated.
    assert ex.stats["allocs"] == 1
    assert ex.peak_live_bytes == got.buffer.nbytes


def test_compiled_path_frees_intermediates():
    rng = np.random.default_rng(0)
    xl = rng.standard_normal((16, 8)).tolist()
    wl = (rng.standard_normal((8, 4)) * 0.1).tolist()
    bl = rng.standard_normal((4,)).tolist()
    out = (Tensor(xl).matmul(Tensor(wl)) + Tensor(bl)).sum()
    stitch = Stitch(out.node)
    ex = Executor(stitch)
    got = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    want = float(((np.asarray(xl) @ np.asarray(wl)) + np.asarray(bl)).sum())
    assert got.data[0] == pytest.approx(want, rel=1e-4)
    # The ADD is fused into the SUM (no intermediate is ever written), so
    # peak equals bytes written here; the invariant that nothing leaks is
    # the live_bytes check below (only the root survives).
    assert ex.peak_live_bytes <= ex.stats["bytes_written"]
    assert ex.live_bytes == got.buffer.nbytes


def test_root_and_inputs_survive_the_run():
    a = Tensor([1.0, 2.0])
    b = Tensor([3.0, 4.0])
    out = (a + b) * a
    stitch = Stitch(out.node)
    ex = Executor(stitch)
    got = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    assert got.data == pytest.approx([4.0, 12.0])
    # Caller buffers are untouched by freeing; the root is always kept.
    assert a.buffer.to_list() == [1.0, 2.0]
    assert b.buffer.to_list() == [3.0, 4.0]
