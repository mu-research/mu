"""Phase 4: autograd — finite-difference gradcheck plus training loop."""

import pytest

from mu.dtype import dtypes
from mu.nn import SGD
from mu.tensor.tensor import Tensor
from tests.gradcheck import gradcheck, realize_scalar


def leaf(data, **kwargs):
    kwargs.setdefault("requires_grad", True)
    return Tensor(data, **kwargs)


def test_gradcheck_add():
    gradcheck(lambda a, b: (a + b).sum(), [[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]])


def test_gradcheck_sub():
    gradcheck(lambda a, b: (a - b).sum(), [[1.0, 2.0, 3.0]], [[4.0, 1.0, 0.5]])


def test_gradcheck_mul():
    gradcheck(lambda a, b: (a * b).sum(), [[1.0, 2.0, 3.0]], [[4.0, 0.5, 2.0]])


def test_gradcheck_div():
    gradcheck(lambda a, b: (a / b).sum(), [[1.0, 2.0, 3.0]], [[4.0, 2.0, 0.5]])


def test_gradcheck_broadcast():
    gradcheck(
        lambda a, b: (a + b).sum(),
        [[1.0], [2.0]],
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
    )
    gradcheck(lambda a: (a * 2.0).sum(), [[1.0], [2.0]])


def test_gradcheck_matmul():
    gradcheck(
        lambda a, b: (a.matmul(b)).sum(),
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        [[1.0, 0.5], [2.0, 1.5], [0.5, 2.0]],
    )


def test_gradcheck_sum():
    gradcheck(lambda a: a.sum(), [[1.0, 2.0], [3.0, 4.0]])
    gradcheck(lambda a: a.sum(0).sum(), [[1.0, 2.0], [3.0, 4.0]])
    gradcheck(lambda a: a.sum(1).sum(), [[1.0, 2.0], [3.0, 4.0]])


def test_gradcheck_views():
    gradcheck(lambda a: a.reshape(3, 2).sum(), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    gradcheck(lambda a: a.permute(1, 0).sum(), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    gradcheck(lambda a: a.expand(2, 3).sum(), [1.0, 2.0, 3.0])


def test_accumulation():
    x = leaf([1.0, 2.0])
    a = leaf([3.0, 4.0])
    b = leaf([5.0, 6.0])
    ((x * a).sum() + (x * b).sum()).backward()
    assert x.grad.data == pytest.approx([8.0, 10.0])
    assert a.grad.data == pytest.approx([1.0, 2.0])


def test_zero_grad():
    x = leaf([1.0, 2.0])
    (x * x).sum().backward()
    assert x.grad is not None
    x.zero_grad()
    assert x.grad is None


def test_backward_errors():
    with pytest.raises(ValueError, match="scalar"):
        leaf([1.0, 2.0]).backward()
    with pytest.raises(ValueError, match="shape"):
        leaf([1.0, 2.0]).sum().backward(gradient=leaf([1.0, 2.0]))
    with pytest.raises(TypeError, match="Tensor"):
        leaf(1.0).backward(gradient=5.0)


def test_narrow_backward_writes_into_zero_buffer():
    a = leaf([1.0, 2.0, 3.0])
    a.narrow(0, 1, 2).sum().backward()
    assert a.grad.tolist() == [0.0, 1.0, 1.0]


def test_grad_is_a_value_not_a_graph():
    from mu.stitch.stitch import Op, Stitch

    x = leaf([1.0, 2.0])
    w = leaf([3.0, 4.0])
    ((x * w).sum() + (x * x).sum()).backward()
    for g in (x.grad, w.grad):
        assert g is not None
        nodes = Stitch(g.node).topo_sort()
        assert len(nodes) == 1 and nodes[0].op is Op.INPUT
    assert x.grad.data == pytest.approx([5.0, 8.0])
    assert w.grad.data == pytest.approx([1.0, 2.0])


def test_linear_regression_trains():
    X = leaf([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]])
    t = leaf([[3.0], [5.0], [7.0], [9.0]])
    w = leaf([[0.0], [0.0]])
    b = leaf([0.0])
    lr = 0.02

    def loss():
        diff = (X.matmul(w) + b) - t
        return (diff * diff).sum() / 4.0

    first = realize_scalar(loss())
    for _ in range(300):
        w.zero_grad()
        b.zero_grad()
        loss_val = loss()
        loss_val.backward()
        w = (w - lr * w.grad).detach().requires_grad_(True)
        b = (b - lr * b.grad).detach().requires_grad_(True)
    final = realize_scalar(loss())
    assert final < first / 100
    assert w.data[0] == pytest.approx(1.0, abs=0.1)
    assert w.data[1] == pytest.approx(1.0, abs=0.1)


def test_backward_with_view_checkpoint_source_matches_interp():

    def run_case(backend):
        a = leaf([[1.0, 2.0], [3.0, 4.0]])
        b = leaf([[5.0, 6.0], [7.0, 8.0]])
        out = (a.reshape(2, 2).matmul(b)).sum()
        out.backward(backend=backend)
        return a.grad.data, b.grad.data

    ac, bc = run_case("c")
    ai, bi = run_case("interp")
    assert ac == pytest.approx(ai, rel=1e-4)
    assert bc == pytest.approx(bi, rel=1e-4)
    # The reshape feeds the matmul, so it is a forward checkpoint held
    # across grad graphs (exercises keep + placeholder views).
    assert ac == pytest.approx([11.0, 15.0, 11.0, 15.0], rel=1e-4)
    assert bc == pytest.approx([4.0, 4.0, 6.0, 6.0], rel=1e-4)


def test_backward_through_matmul_with_elementwise_consumer():
    """Matmul output is a checkpoint source (operand of MUL), so the fused
    matmul group has two terminals (root + keep) and must stay correct."""

    def run_case(backend):
        a = leaf([[1.0, 2.0], [3.0, 4.0]])
        b = leaf([[1.0, 0.0], [0.0, 1.0]])
        c = leaf([[2.0, 3.0], [4.0, 5.0]])
        out = ((a.matmul(b)) * c).sum()
        out.backward(backend=backend)
        return a.grad.data, b.grad.data, c.grad.data

    ac, bc, cc = run_case("c")
    ai, bi, ci = run_case("interp")
    assert ac == pytest.approx(ai, rel=1e-4)
    assert bc == pytest.approx(bi, rel=1e-4)
    assert cc == pytest.approx(ci, rel=1e-4)


# --- gradient accumulation across backward() calls -------------------------


def test_backward_accumulates_across_calls():
    w = leaf([1.0, 2.0])
    (w * 2.0).sum().backward()
    assert w.grad.data == pytest.approx([2.0, 2.0])
    (w * 3.0).sum().backward()
    assert w.grad.data == pytest.approx([5.0, 5.0])
    w.zero_grad()
    assert w.grad is None


def test_backward_accumulates_three_calls():
    w = leaf([1.0, 2.0])
    (w * 2.0).sum().backward()
    (w * 3.0).sum().backward()
    (w * 4.0).sum().backward()
    assert w.grad.data == pytest.approx([9.0, 9.0])


def test_zero_grad_each_step_matches_single_call():
    w = leaf([1.0, 2.0])
    (w * 2.0).sum().backward()
    w.zero_grad()
    (w * 3.0).sum().backward()
    assert w.grad.data == pytest.approx([3.0, 3.0])


def test_accumulated_grad_is_realized():
    w = leaf([1.0, 2.0])
    (w * 2.0).sum().backward()
    (w * 3.0).sum().backward()
    assert w.grad.buffer is not None
    assert w.grad.data == pytest.approx([5.0, 5.0])


def test_accumulates_multiple_params():
    a = leaf([1.0])
    b = leaf([2.0])
    ((a * 2.0).sum() + (b * 3.0).sum()).backward()
    ((a * 4.0).sum() + (b * 5.0).sum()).backward()
    assert a.grad.data == pytest.approx([6.0])
    assert b.grad.data == pytest.approx([8.0])


def test_accumulate_after_optimizer_step():
    w = leaf([1.0, 2.0])
    opt = SGD([w], lr=0.5)
    opt.zero_grad()
    (w * 2.0).sum().backward()
    opt.step()
    (w * 3.0).sum().backward()
    assert w.grad.data == pytest.approx([5.0, 5.0])


def test_accumulate_preserves_dtype():
    w = leaf([1.0, 2.0])
    (w * 2.0).sum().backward()
    (w * 3.0).sum().backward()
    assert w.grad.dtype is w.dtype


def test_accumulate_rejects_dtype_mismatch():
    w = leaf([1.0, 2.0])
    w.grad = leaf([0.0, 0.0], dtype=dtypes.float64)
    with pytest.raises(TypeError, match="accumulate grad"):
        (w * 2.0).sum().backward()
