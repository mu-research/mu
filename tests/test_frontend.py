"""Tensor ergonomics: inspection, constructors, and shape shortcuts.

Differential vs NumPy where values are involved; the rest pins standard
conventions (defaults, errors, nesting).
"""

import pytest

from mu.executor.executor import Executor
from mu.nn import Linear
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor


def _eval(t):
    stitch = Stitch(t.node)
    return Executor(stitch).run_candidates(Scheduler(stitch).schedule(), backend="c")


def test_tolist_nests_by_shape():
    import numpy as np

    t = Tensor([[1.0, 2.0], [3.0, 4.0]])
    assert t.tolist() == np.array([[1.0, 2.0], [3.0, 4.0]]).tolist()
    assert Tensor(5.0).tolist() == 5.0


def test_item_single_and_errors():
    assert Tensor(5.0).item() == 5.0
    with pytest.raises(ValueError, match="exactly 1 element"):
        Tensor([1.0, 2.0]).item()


def test_lazy_data_is_strict_but_tolist_realizes():
    lazy = Tensor([1.0]) + 1.0
    with pytest.raises(RuntimeError, match="lazy"):
        _ = lazy.data
    assert lazy.tolist() == [2.0]


def test_zeros_ones_defaults_and_dtype():
    from mu.dtype import dtypes

    z = Tensor.zeros(2, 3)
    assert z.shape == (2, 3) and z.dtype == dtypes.float32
    assert z.tolist() == [[0.0] * 3] * 2
    o = Tensor.ones((2,), dtype=dtypes.int64)
    assert o.dtype == dtypes.int64 and o.tolist() == [1, 1]


def test_randn_shape_dtype_finite():
    import numpy as np

    from mu.dtype import dtypes

    t = Tensor.randn(4, 5)
    assert t.shape == (4, 5) and t.dtype == dtypes.float32
    assert all(np.isfinite(v) for v in t.data)


def test_mean_matches_numpy():

    t = Tensor([[1.0, 2.0], [3.0, 4.0]])
    assert _eval(t.mean()).data[0] == pytest.approx(2.5)


def test_mean_dim_matches_numpy():
    import numpy as np

    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    t = Tensor(a.tolist())
    assert _eval(t.mean(0)).data == pytest.approx(list(a.mean(0).flat))
    assert _eval(t.mean((1, 2))).data == pytest.approx(list(a.mean((1, 2)).flat))
    assert _eval(t.mean(-1)).data == pytest.approx(list(a.mean(-1).flat))


def test_sum_dim_kwarg():
    assert _eval(Tensor([[1.0, 2.0], [3.0, 4.0]]).sum(dim=1)).data == pytest.approx(
        [3.0, 7.0]
    )


def test_backward_gradient_kwarg():
    with pytest.raises(ValueError, match="shape"):
        Tensor([1.0, 2.0]).sum().backward(gradient=Tensor([1.0]))


def test_transpose_and_T_match_numpy():
    import numpy as np

    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert _eval(Tensor(a.tolist()).T).data == pytest.approx(list(a.T.flat))
    assert _eval(Tensor(a.tolist()).transpose(0, 1)).data == pytest.approx(
        list(a.T.flat)
    )
    assert _eval(Tensor(a.tolist()).transpose(-2, -1)).data == pytest.approx(
        list(a.T.flat)
    )
    b = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    assert _eval(Tensor(b.tolist()).T).data == pytest.approx(
        list(b.transpose(2, 1, 0).flat)
    )
    with pytest.raises(ValueError, match="out of range"):
        Tensor(a.tolist()).transpose(0, 5)


def test_numel_ndim_len():
    t = Tensor.zeros(2, 3, 4)
    assert t.numel() == 24 and t.ndim == 3 and len(t) == 2
    with pytest.raises(TypeError, match="0-d"):
        len(Tensor(1.0))


def test_reshape_minus_one():
    assert Tensor.zeros(2, 3).reshape(3, -1).shape == (3, 2)
    assert Tensor.zeros(2, 3).reshape(-1).shape == (6,)
    with pytest.raises(ValueError, match="only one -1"):
        Tensor.zeros(2, 3).reshape(-1, -1)
    with pytest.raises(ValueError, match="element count differs"):
        Tensor.zeros(2, 3).reshape(4, -1)


def test_named_parameters_dotted():
    from mu.nn import Module

    class Net(Module):
        def __init__(self):
            super().__init__()
            self.l1 = Linear(2, 2)
            self.l2 = Linear(2, 1)

        def forward(self, x):
            return self.l2(self.l1(x))

    names = [n for n, _ in Net().named_parameters()]
    assert names == ["l1.weight", "l1.bias", "l2.weight", "l2.bias"]
