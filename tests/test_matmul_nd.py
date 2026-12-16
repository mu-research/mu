"""N-D batched matmul: B1 is interp + shape + VJP (no kernel changes).

The unified matmul stage handles N-D shapes; these tests keep the
interpreter parity and add compiled-source coverage.
"""

import numpy as np
import pytest

from mu.executor.interpreter import Executor, ReplayCache
from mu.scheduler import Scheduler
from mu.stitch import Op, Stitch
from mu.tensor.core import Tensor
from tests.gradcheck import gradcheck


def realize(t, backend="interp"):
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    if backend == "c":
        out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    else:
        out = ex.run()
    return out, ex


def check(t, expected, backend="interp"):
    out, ex = realize(t, backend)
    got = np.asarray(out.data, dtype=np.float64).reshape(out.shape)
    want = np.asarray(expected, dtype=np.float64).reshape(out.shape)
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)
    return ex


def test_matmul_3d_matches_numpy():
    a = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    b = (np.arange(40, dtype=np.float64).reshape(2, 4, 5) + 1) / 7.0
    check(Tensor(a.tolist()).matmul(Tensor(b.tolist())), a @ b)


def test_matmul_4d_matches_numpy():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((2, 2, 3, 4))
    b = rng.standard_normal((2, 2, 4, 5))
    check(Tensor(a.tolist()).matmul(Tensor(b.tolist())), a @ b)


def test_matmul_nd_view_input():
    base = np.arange(48, dtype=np.float64).reshape(2, 4, 6)
    other = (np.arange(48, dtype=np.float64).reshape(2, 4, 6) + 1) / 11.0
    a = Tensor(base.tolist()).permute(0, 2, 1)
    check(a.matmul(Tensor(other.tolist())), base.transpose(0, 2, 1) @ other)


def test_matmul_nd_int_dtype():
    a = np.arange(12).reshape(2, 3, 2)
    b = (np.arange(16).reshape(2, 2, 4) % 5) + 1
    check(Tensor(a.tolist()).matmul(Tensor(b.tolist())), a @ b)


def test_matmul_rank_mismatch_rejected():
    with pytest.raises(ValueError, match="rank"):
        Tensor([1.0, 2.0]).matmul(Tensor([[1.0]]))
    with pytest.raises(ValueError, match="inner dims"):
        Tensor(np.zeros((2, 3, 4)).tolist()).matmul(
            Tensor(np.zeros((2, 5, 6)).tolist())
        )
    with pytest.raises(ValueError, match="batch dims"):
        Tensor(np.zeros((2, 3, 4)).tolist()).matmul(
            Tensor(np.zeros((3, 4, 5)).tolist())
        )


def test_matmul_nd_compiles_to_c():
    a = np.arange(24, dtype=float).reshape(2, 3, 4)
    b = (np.arange(40, dtype=float).reshape(2, 4, 5) + 1) / 7.0
    out, ex = realize(Tensor(a.tolist()).matmul(Tensor(b.tolist())), backend="c")
    assert ex.stats["c_launches"] == 1
    assert np.allclose(
        np.asarray(out.data, dtype=np.float64).reshape(out.shape), a @ b, rtol=1e-4
    )


def test_matmul_nd_epilogue_compiles_to_c():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((3, 2, 4))
    b = rng.standard_normal((3, 4, 6))
    t = (Tensor(a.tolist()).matmul(Tensor(b.tolist()))) * 2.0
    out, ex = realize(t, backend="c")
    assert ex.stats["c_launches"] == 1
    assert np.allclose(
        np.asarray(out.data, dtype=np.float64).reshape(out.shape),
        (a @ b) * 2.0,
        rtol=1e-4,
    )


def _canonical_kernel(extra=None):
    from mu.dim import strides_for_shape
    from mu.kernel_ir import build_kernel

    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    t = a.matmul(b) if extra is None else extra(a.matmul(b))
    stitch = Stitch(t.node)
    cand = Scheduler(stitch).schedule()[0]
    nodes = [n for n in cand.nodes if n.op not in (Op.INPUT, Op.CONST)]

    def resolve(n):
        if n.op is Op.INPUT:
            return ("buf", n.value, n.shape, tuple(strides_for_shape(n.shape)), 0)
        if n.op is Op.CONST:
            return ("lit", n.value, n.dtype.kind, n.dtype.bits)
        raise AssertionError(n.op)

    return build_kernel(nodes, t.node, resolve)


def test_matmul_2d_source_byte_identical():
    """Rank-2 must emit exactly the pinned C; the disk cache keys on source."""
    from mu.backends.c.lower import lower

    assert lower(_canonical_kernel()) == _PLAIN_2D_SOURCE
    assert lower(_canonical_kernel(lambda t: t * 2.0)) == _EPILOGUE_2D_SOURCE


_PLAIN_2D_SOURCE = """#include <stdint.h>
#include <math.h>

void kernel(float *restrict out, float *restrict in0, float *restrict in1) {
  for (int64_t i0 = 0; i0 < 2; i0 += 16) {
    for (int64_t j0 = 0; j0 < 2; j0 += 16) {
      float tile[256];
      for (int64_t t = 0; t < 256; ++t) tile[t] = 0;
      for (int64_t k0 = 0; k0 < 2; k0 += 16) {
        for (int64_t i = i0; i < ((i0 + 16) < 2 ? (i0 + 16) : 2); ++i) {
          for (int64_t j = j0; j < ((j0 + 16) < 2 ? (j0 + 16) : 2); ++j) {
            for (int64_t kk = k0; kk < ((k0 + 16) < 2 ? (k0 + 16) : 2); ++kk) {
              tile[(i - i0) * 16 + (j - j0)] += (float)in0[(i*2) + (kk*1)] * (float)in1[(kk*2) + (j*1)];
            }
          }
        }
      }
      for (int64_t i = i0; i < ((i0 + 16) < 2 ? (i0 + 16) : 2); ++i) {
        for (int64_t j = j0; j < ((j0 + 16) < 2 ? (j0 + 16) : 2); ++j) {
          float acc = tile[(i - i0) * 16 + (j - j0)];
          out[i * 2 + j] = (float)acc;
        }
      }
    }
  }
}
"""

_EPILOGUE_2D_SOURCE = """#include <stdint.h>
#include <math.h>

void kernel(float *restrict out, float *restrict in0, float *restrict in1) {
  for (int64_t i0 = 0; i0 < 2; i0 += 16) {
    for (int64_t j0 = 0; j0 < 2; j0 += 16) {
      float tile[256];
      for (int64_t t = 0; t < 256; ++t) tile[t] = 0;
      for (int64_t k0 = 0; k0 < 2; k0 += 16) {
        for (int64_t i = i0; i < ((i0 + 16) < 2 ? (i0 + 16) : 2); ++i) {
          for (int64_t j = j0; j < ((j0 + 16) < 2 ? (j0 + 16) : 2); ++j) {
            for (int64_t kk = k0; kk < ((k0 + 16) < 2 ? (k0 + 16) : 2); ++kk) {
              tile[(i - i0) * 16 + (j - j0)] += (float)in0[(i*2) + (kk*1)] * (float)in1[(kk*2) + (j*1)];
            }
          }
        }
      }
      for (int64_t i = i0; i < ((i0 + 16) < 2 ? (i0 + 16) : 2); ++i) {
        for (int64_t j = j0; j < ((j0 + 16) < 2 ? (j0 + 16) : 2); ++j) {
          float acc = tile[(i - i0) * 16 + (j - j0)];
          float epi_acc = (float)acc;
          float t0 = (epi_acc * 2.0);
          out[i * 2 + j] = (float)t0;
        }
      }
    }
  }
}
"""


def test_matmul_nd_gradcheck():
    gradcheck(
        lambda a, b: (a.matmul(b)).sum(),
        [[[0.5, -1.0], [2.0, 0.25]], [[1.0, 1.5], [0.5, 1.0]]],
        [[[1.0, 0.5], [2.0, -1.0]], [[0.25, 1.5], [1.0, -0.5]]],
    )


def test_matmul_nd_replay_skips_group():
    rc = ReplayCache()
    data_a = np.arange(24, dtype=float).reshape(2, 3, 4).tolist()
    data_b = np.arange(40, dtype=float).reshape(2, 4, 5).tolist()
    a = Tensor(data_a)
    b = Tensor(data_b)
    t = a.matmul(b).sum()
    rc.run(Stitch(t.node))
    misses = rc.misses
    rc.run(Stitch(t.node))
    assert rc.misses == misses


def test_matmul_aliased_operands():
    """`a @ a` binds one buffer and reads it as both operands."""
    a = np.arange(16, dtype=np.float64).reshape(4, 4)
    t = Tensor(a.tolist()).matmul(Tensor(a.tolist()))
    # use the same tensor object on both sides to exercise aliasing
    same = Tensor(a.tolist())
    t2 = same.matmul(same)
    for graph, want in ((t, a @ a), (t2, a @ a)):
        out, ex = realize(graph, backend="c")
        assert ex.stats["c_launches"] == 1
        assert np.allclose(
            np.asarray(out.data, dtype=np.float64).reshape(out.shape), want
        )
