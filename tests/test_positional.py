"""`nn.PositionalEncoding`: learned table added to the trailing dims."""

import random

import numpy as np
import pytest

from mu.nn import PositionalEncoding
from mu.tensor.core import Tensor


def test_positional_forward_adds_table_slice():
    random.seed(0)
    module = PositionalEncoding(max_seq=8, d_model=4)
    x = Tensor.randn(2, 5, 4)
    out = module(x)

    table = np.asarray(module.table.data, dtype=np.float64).reshape(8, 4)
    assert out.shape == (2, 5, 4)
    assert np.allclose(
        np.asarray(out.tolist(), dtype=np.float64),
        np.asarray(x.tolist(), dtype=np.float64) + table[:5],
    )


def test_positional_broadcasts_over_leading_dims():
    random.seed(1)
    module = PositionalEncoding(max_seq=6, d_model=3)
    two_d = module(Tensor.randn(4, 3))
    assert two_d.shape == (4, 3)
    four_d = module(Tensor.randn(2, 2, 4, 3))
    assert four_d.shape == (2, 2, 4, 3)


def test_positional_grad_flows_to_table():
    random.seed(2)
    module = PositionalEncoding(max_seq=8, d_model=4)
    x = Tensor.randn(2, 5, 4)
    module(x).sum().backward()

    assert module.table.grad is not None
    assert module.table.grad.shape == (8, 4)
    assert np.all(np.isfinite(np.asarray(module.table.grad.tolist())))


def test_positional_rejects_long_seq():
    module = PositionalEncoding(max_seq=4, d_model=8)
    with pytest.raises(ValueError, match="exceeds max_seq"):
        module(Tensor.randn(2, 5, 8))


def test_positional_rejects_bad_shapes():
    module = PositionalEncoding(max_seq=8, d_model=4)
    with pytest.raises(ValueError, match="rank"):
        module(Tensor.randn(4))
    with pytest.raises(ValueError, match="d_model"):
        module(Tensor.randn(2, 5, 6))
    with pytest.raises(TypeError, match="Tensor"):
        module([[1.0, 2.0]])


def test_positional_rejects_bad_sizes():
    with pytest.raises(ValueError, match="positive"):
        PositionalEncoding(0, 4)
    with pytest.raises(ValueError, match="positive"):
        PositionalEncoding(8, 0)


def test_positional_parameters_registered():
    module = PositionalEncoding(8, 4)
    assert [name for name, _ in module.named_parameters()] == ["table"]
    assert len(module.parameters()) == 1
