"""B1: fused vs unfused traffic on a + b*c + d (PLAN Phase 2).

Counting model: each executed elementwise op reads every input once per
output element (broadcast repeats loads) and writes the output once.
Scalars (CONST) are not counted as reads. Non-copy views cost nothing.
"""

import numpy as np

from mu.executor.executor import Executor
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor

N = 1024


def build_chain():
    a = Tensor([float(i) for i in range(N)])
    b = Tensor([float(i + 1) for i in range(N)])
    c = Tensor([float(i + 2) for i in range(N)])
    d = Tensor([float(i + 3) for i in range(N)])
    out = a + b * c + d
    na = np.arange(N, dtype=np.float64)
    expected = na + (na + 1) * (na + 2) + (na + 3)
    return out, expected


def test_scheduler_fuses_chain_into_one_group():
    out, _ = build_chain()
    groups = Scheduler(Stitch(out.node)).schedule()
    assert len(groups) == 1
    assert len(groups[0].nodes) == 3


def test_b1_fused_vs_unfused():
    out, expected = build_chain()
    stitch = Stitch(out.node)

    unfused_ex = Executor(stitch)
    unfused = unfused_ex.run()

    fused_ex = Executor(stitch)
    fused = fused_ex.run_candidates(Scheduler(stitch).schedule())

    assert np.allclose(np.asarray(fused.data, dtype=np.float64), expected)
    assert np.allclose(
        np.asarray(fused.data, dtype=np.float64),
        np.asarray(unfused.data, dtype=np.float64),
    )

    assert unfused_ex.stats == {
        "launches": 3,
        "c_launches": 0,
        "bytes_read": 3 * 2 * N * 4,
        "bytes_written": 3 * N * 4,
        "allocs": 3,
    }
    assert fused_ex.stats == {
        "launches": 1,
        "c_launches": 0,
        "bytes_read": 4 * N * 4,
        "bytes_written": N * 4,
        "allocs": 1,
    }


def test_multi_consumer_materializes():
    a = Tensor([1.0, 2.0, 3.0, 4.0])
    b = Tensor([5.0, 6.0, 7.0, 8.0])
    c = Tensor([2.0, 2.0, 2.0, 2.0])
    d = Tensor([3.0, 3.0, 3.0, 3.0])
    x = a + b
    out = x * c + x * d

    groups = Scheduler(Stitch(out.node)).schedule()
    assert len(groups) == 3

    ex = Executor(Stitch(out.node))
    result = ex.run_candidates(groups)
    want = (np.array([1.0, 2.0, 3.0, 4.0]) + np.array([5.0, 6.0, 7.0, 8.0])) * 2.0 + (
        np.array([1.0, 2.0, 3.0, 4.0]) + np.array([5.0, 6.0, 7.0, 8.0])
    ) * 3.0
    assert np.allclose(np.asarray(result.data, dtype=np.float64), want)
    assert ex.stats["launches"] == 3
