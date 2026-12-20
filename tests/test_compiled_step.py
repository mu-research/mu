"""Whole-step capture: one program per iteration, replays with new data."""

import random

import pytest

from mu.executor import Executor, UnsupportedKernel
from mu.nn import MSELoss, SGD, Linear
from mu.tensor import CompiledStep, Tensor


def _model():
    return Linear(2, 4), Linear(4, 1)


def _normal_losses(model, opt, loss_fn, x, t, steps):
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(model[1](model[0](x)), t)
        loss.backward()
        losses.append(float(loss.item()))
        opt.step()
    return losses


def test_compiled_step_matches_normal_training():
    x = Tensor([[1.0, 2.0], [3.0, 4.0], [0.5, -1.0]])
    t = Tensor([[1.0], [-1.0], [0.0]])
    loss_fn = MSELoss()

    random.seed(3)
    layers = _model()
    normal_opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.05)
    normal = _normal_losses(layers, normal_opt, loss_fn, x, t, 4)

    random.seed(3)
    layers = _model()
    opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.05)
    step = CompiledStep(lambda a, b: loss_fn(layers[1](layers[0](a)), b), opt)
    compiled = [step(x, t) for _ in range(4)]

    assert step.captures == 1
    assert step._fallback is False
    assert compiled == pytest.approx(normal, rel=1e-5, abs=1e-5)


def test_compiled_step_interp_backend_uses_normal_loop():
    x = Tensor([[1.0, 2.0]])
    t = Tensor([[1.0]])
    loss_fn = MSELoss()
    random.seed(2)
    layers = _model()
    opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.05)
    step = CompiledStep(
        lambda a, b: loss_fn(layers[1](layers[0](a)), b), opt, backend="interp"
    )
    got = step(x, t)
    assert step.captures == 0
    assert isinstance(got, float)


def test_compiled_step_replays_new_data_without_recapture():
    x = Tensor([[1.0, 2.0]])
    t = Tensor([[1.0]])
    loss_fn = MSELoss()
    random.seed(4)
    layers = _model()
    opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.1)
    step = CompiledStep(lambda a, b: loss_fn(layers[1](layers[0](a)), b), opt)
    step(x, t)

    x2 = Tensor([[2.0, -1.0], [0.0, 3.0]])
    t2 = Tensor([[0.5], [-0.5]])
    want = float(loss_fn(layers[1](layers[0](x2)), t2).item())
    got = step(x2, t2)
    assert got == pytest.approx(want, rel=1e-5, abs=1e-5)
    assert step.captures == 1


def test_compiled_step_falls_back_when_capture_is_unsupported(monkeypatch):
    def boom(self, candidates, keep=frozenset()):
        raise UnsupportedKernel("unsupported for test")

    monkeypatch.setattr(Executor, "capture", boom)
    x = Tensor([[1.0, 2.0]])
    t = Tensor([[1.0]])
    loss_fn = MSELoss()
    random.seed(5)
    layers = _model()
    opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.05)
    step = CompiledStep(lambda a, b: loss_fn(layers[1](layers[0](a)), b), opt)
    first = step(x, t)
    second = step(x, t)
    assert step._fallback is True
    assert second != first


def test_compiled_step_falls_back_on_shape_change():
    x = Tensor([[1.0, 2.0]])
    t = Tensor([[1.0]])
    loss_fn = MSELoss()
    random.seed(6)
    layers = _model()
    opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.05)
    step = CompiledStep(lambda a, b: loss_fn(layers[1](layers[0](a)), b), opt)
    step(x, t)
    assert step._fallback is False

    x2 = Tensor([[1.0, 2.0], [3.0, 4.0]])
    t2 = Tensor([[1.0], [0.0]])
    value = step(x2, t2)
    assert step._fallback is True
    assert isinstance(value, float)


def test_compiled_step_with_view_materialization():
    from mu.nn import Parameter

    def loss_fn(x, p):
        v = x.permute(1, 0).reshape(6)  # non-contiguous -> copy
        return (v * p).sum()

    x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    init = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

    p1 = Parameter(init)
    opt1 = SGD([p1], lr=0.1)
    normal = []
    for _ in range(3):
        opt1.zero_grad()
        loss = loss_fn(x, p1)
        loss.backward()
        normal.append(float(loss.item()))
        opt1.step()

    p2 = Parameter(init)
    opt2 = SGD([p2], lr=0.1)
    step = CompiledStep(lambda a: loss_fn(a, p2), opt2)
    compiled = [step(x) for _ in range(3)]

    assert step._fallback is False
    assert any(c.artifact.region.name == "copy" for c in step.program.calls)
    assert compiled == pytest.approx(normal, rel=1e-6, abs=1e-6)


def _flat(values):
    if isinstance(values, list):
        return [item for value in values for item in _flat(value)]
    return [values]


def test_compiled_step_materializes_grads_opt_in():
    x = Tensor([[1.0, 2.0], [3.0, 4.0], [0.5, -1.0]])
    t = Tensor([[1.0], [-1.0], [0.0]])
    loss_fn = MSELoss()
    normal_grads = []
    for i in range(3):
        random.seed(21)
        layers = _model()
        opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.05)
        for _ in range(i + 1):
            opt.zero_grad()
            loss = loss_fn(layers[1](layers[0](x)), t)
            loss.backward()
            if _ == i:
                normal_grads.append([p.grad.tolist() for p in opt.params])
            opt.step()

    random.seed(21)
    layers = _model()
    opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.05)
    step = CompiledStep(
        lambda a, b: loss_fn(layers[1](layers[0](a)), b),
        opt,
        materialize_grads=True,
    )
    for i in range(3):
        step(x, t)
        got = [p.grad.tolist() for p in opt.params]
        assert _flat(got) == pytest.approx(_flat(normal_grads[i]), rel=1e-5, abs=1e-6)

    assert step._fallback is False
    opt.zero_grad()
    assert all(p.grad is None for p in opt.params)
    step(x, t)
    assert all(p.grad is not None for p in opt.params)


def test_compiled_step_grads_are_opt_in():
    x = Tensor([[1.0, 2.0]])
    t = Tensor([[1.0]])
    loss_fn = MSELoss()
    random.seed(22)
    layers = _model()
    opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.05)
    step = CompiledStep(lambda a, b: loss_fn(layers[1](layers[0](a)), b), opt)
    step(x, t)
    assert all(p.grad is None for p in opt.params)


def test_compiled_step_grads_are_stable_snapshots():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    t = Tensor([[1.0], [-1.0]])
    x2 = Tensor([[-0.5, 0.25]])
    t2 = Tensor([[2.0]])
    loss_fn = MSELoss()
    random.seed(23)
    layers = _model()
    opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.05)
    step = CompiledStep(
        lambda a, b: loss_fn(layers[1](layers[0](a)), b),
        opt,
        materialize_grads=True,
    )
    step(x, t)
    held = [p.grad for p in opt.params]
    before = [_flat(p.grad.tolist()) for p in opt.params]
    step(x2, t2)
    after = [_flat(p.grad.tolist()) for p in opt.params]
    assert after != before
    assert [_flat(g.tolist()) for g in held] == before
    assert all(p.grad is not g for p, g in zip(opt.params, held))


def test_replay_validates_grads_before_mutating(monkeypatch):
    from mu.executor.program import Program

    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    t = Tensor([[1.0], [-1.0]])
    loss_fn = MSELoss()
    random.seed(24)
    layers = _model()
    opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.05)
    step = CompiledStep(
        lambda a, b: loss_fn(layers[1](layers[0](a)), b),
        opt,
        materialize_grads=True,
    )
    step(x, t)
    before = [p.tolist() for p in opt.params]
    original = Program.value

    def boom(self, node):
        if node in step._grad_nodes:
            raise ValueError("grad binding failed")
        return original(self, node)

    monkeypatch.setattr(Program, "value", boom)
    with pytest.raises(ValueError, match="grad binding failed"):
        step._replay((x, t))
    assert [p.tolist() for p in opt.params] == before


def test_compiled_step_grad_transform_matches_normal():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    t = Tensor([[1.0], [-1.0]])
    loss_fn = MSELoss()

    def transform(grads):
        return [g * 0.5 for g in grads]

    random.seed(25)
    layers = _model()
    opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.05)
    normal_losses = []
    normal_grads = []
    for _ in range(3):
        opt.zero_grad()
        loss = loss_fn(layers[1](layers[0](x)), t)
        loss.backward()
        for i, grad in enumerate(transform([p.grad for p in opt.params])):
            opt.params[i].grad = grad
        normal_losses.append(float(loss.item()))
        normal_grads.append([p.grad.tolist() for p in opt.params])
        opt.step()

    random.seed(25)
    layers = _model()
    opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.05)
    step = CompiledStep(
        lambda a, b: loss_fn(layers[1](layers[0](a)), b),
        opt,
        materialize_grads=True,
        grad_transform=transform,
    )
    compiled_losses = []
    compiled_grads = []
    for _ in range(3):
        compiled_losses.append(step(x, t))
        compiled_grads.append([p.grad.tolist() for p in opt.params])

    assert step._fallback is False
    assert compiled_losses == pytest.approx(normal_losses, rel=1e-5, abs=1e-6)
    for got, want in zip(compiled_grads, normal_grads):
        assert _flat(got) == pytest.approx(_flat(want), rel=1e-5, abs=1e-6)


def test_grad_transform_validates_length():
    x = Tensor([[1.0, 2.0]])
    t = Tensor([[1.0]])
    loss_fn = MSELoss()
    random.seed(26)
    layers = _model()
    opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.05)
    step = CompiledStep(
        lambda a, b: loss_fn(layers[1](layers[0](a)), b),
        opt,
        grad_transform=lambda grads: grads[:1],
    )
    with pytest.raises(ValueError, match="grad_transform returned"):
        step(x, t)


def _clip_norm(grads, max_norm=0.1):
    total = None
    for grad in grads:
        term = (grad * grad).sum()
        total = term if total is None else total + term
    norm = total.sqrt()
    one = Tensor.ones((), dtype=grads[0].dtype)
    a = max_norm / (norm + 1e-6)
    scale = (a + one - ((a - one) * (a - one)).sqrt()) * 0.5
    return [grad * scale for grad in grads]


def test_grad_transform_clip_norm_matches_normal():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    t = Tensor([[1.0], [-1.0]])
    loss_fn = MSELoss()

    random.seed(27)
    layers = _model()
    opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.05)
    normal_losses = []
    normal_grads = []
    for _ in range(3):
        opt.zero_grad()
        loss = loss_fn(layers[1](layers[0](x)), t)
        loss.backward()
        for i, grad in enumerate(_clip_norm([p.grad for p in opt.params])):
            opt.params[i].grad = grad
        normal_losses.append(float(loss.item()))
        normal_grads.append([p.grad.tolist() for p in opt.params])
        opt.step()

    random.seed(27)
    layers = _model()
    opt = SGD([p for layer in layers for p in layer.parameters()], lr=0.05)
    step = CompiledStep(
        lambda a, b: loss_fn(layers[1](layers[0](a)), b),
        opt,
        materialize_grads=True,
        grad_transform=_clip_norm,
    )
    compiled_losses = []
    compiled_grads = []
    for _ in range(3):
        compiled_losses.append(step(x, t))
        compiled_grads.append([p.grad.tolist() for p in opt.params])

    assert step._fallback is False
    assert compiled_losses == pytest.approx(normal_losses, rel=1e-5, abs=1e-6)
    for got, want in zip(compiled_grads, normal_grads):
        assert _flat(got) == pytest.approx(_flat(want), rel=1e-5, abs=1e-6)
