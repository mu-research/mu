from mu.tensor.tensor import Tensor
from mu.stitch.stitch import Stitch
from mu.executor.executor import Executor
import pytest


def test_tensor_stores_data():
    data = [1, 2, 3, 4]
    tensor = Tensor(data)

    assert tensor.data == data, "Tensor data was not stored"


def test_tensor_data_shape():
    data = [[[1, 2, 3], [4, 5, 6]]]
    tensor = Tensor(data)

    assert tensor.shape == (1, 2, 3), "Wrong Tensor shape"


def test_tensor_add():
    a = Tensor([1, 2, 3, 4])
    b = Tensor([5, 6, 7, 8])
    out = a + b
    stitch = Stitch(out.node)
    executor = Executor(stitch)
    result = executor.run()
    assert result.data == [6, 8, 10, 12], "Add operation result mismatch"


def test_tensor_sub():
    a = Tensor([1, 2, 3, 4])
    b = Tensor([5, 6, 7, 8])
    out = a - b
    stitch = Stitch(out.node)
    executor = Executor(stitch)
    result = executor.run()
    assert result.data == [-4, -4, -4, -4], "Sub operation result mismatch"


def test_tensor_mul():
    a = Tensor([1, 2, 3, 4])
    b = Tensor([5, 6, 7, 8])
    out = a * b
    stitch = Stitch(out.node)
    executor = Executor(stitch)
    result = executor.run()
    assert result.data == [5, 12, 21, 32], "Mul operation result mismatch"


def test_tensor_div():
    a = Tensor([1, 2, 3, 4])
    b = Tensor([5, 6, 7, 8])
    out = a / b
    stitch = Stitch(out.node)
    executor = Executor(stitch)
    result = executor.run()
    assert result.data == pytest.approx([0.2, 0.3333333333, 0.4285714286, 0.5]), (
        "Div operation result mismatch"
    )


def test_scalar_tensor_add():
    a = 5
    b = Tensor([1, 2, 3, 4])
    out = a + b
    stitch = Stitch(out.node)
    executor = Executor(stitch)
    result = executor.run()
    assert result.data == [6, 7, 8, 9], "Scalar/Tensor add operation failed"


def test_tensor_multi_op():
    a = 5
    b = Tensor([5, 6, 7, 8])
    c = Tensor([9, 10, 11, 12])
    d = Tensor([5, 10, 15, 20])
    e = 2

    f = a + b
    g = f * c
    h = g - d
    out = h / e

    stitch = Stitch(out.node)
    executor = Executor(stitch)
    result = executor.run()
    assert result.data == [42.5, 50.0, 58.5, 68.0], "Multi-op result mismatch"
