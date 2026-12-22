"""Trace & interpretability Layer 1: taps, monitors, interventions, STOP_GRAD."""

import math
import random

import numpy as np
import pytest

from mu import Tensor, trace
from mu.executor.interpreter import Executor
from mu.nn import SGD, TransformerLM
from mu.region_match import AttentionMatch
from mu.scheduler import Scheduler
from mu.stitch import Stitch
from mu.tensor.autograd import grad_expressions
from tests.gradcheck import gradcheck


def _model(blocks=1, max_seq=8):
    random.seed(0)
    return TransformerLM(
        vocab_size=16,
        d_model=8,
        heads=2,
        d_ff=16,
        blocks=blocks,
        max_seq=max_seq,
    )


def _ids(batch=1, seq=4, offset=0):
    return Tensor([[((i + j + offset) % 16) for j in range(seq)] for i in range(batch)])


def _run_loss(ids, model, backend="c"):
    logits = model(ids)
    return logits.sum(), logits


def test_trace_zero_cost_when_off(monkeypatch):
    def graph_stats():
        model = _model()
        ids = _ids()
        loss, _ = _run_loss(ids, model)
        grads = grad_expressions(loss, backend="c")
        stitch = Stitch([loss.node] + [g.node for g in grads.values()])
        groups = Scheduler(stitch).schedule()
        ex = Executor(stitch)
        ex.run_candidates(groups, backend="c")
        return len(stitch.topo_sort()), len(groups), ex.stats["launches"]

    baseline = graph_stats()
    monkeypatch.setattr(Tensor, "tap", lambda self, name: self)
    off = graph_stats()
    assert off == baseline


def test_capture_matches_oracle():
    model = _model()
    ids = _ids()
    with trace(capture=["block0.resid_post", "block0.mlp.out"]) as ctx:
        logits = model(ids)
        loss = logits.sum()
        loss.realize()
    assert set(ctx.captured) == {"block0.resid_post", "block0.mlp.out"}

    with trace(capture=["block0.resid_post", "block0.mlp.out"]) as ref_ctx:
        ref_logits = model(ids)
        ref_loss = ref_logits.sum()
        ref_loss.realize(backend="interp")
    for name in ("block0.resid_post", "block0.mlp.out"):
        got = np.asarray(ctx.captured[name].tolist(), dtype=np.float64)
        want = np.asarray(ref_ctx.captured[name].tolist(), dtype=np.float64)
        assert np.allclose(got, want, rtol=1e-4, atol=1e-5)


def test_monitors_keep_derived_only():
    model = _model()
    ids = _ids()
    spec = {"probe": ("block0.mlp.out", lambda x: (x * x).sum())}
    with trace(monitors=spec) as ctx:
        logits = model(ids)
        logits.sum().realize()
    key = "block0.mlp.out.probe"
    assert key in ctx.monitored
    assert ctx.captured == {}
    assert not ctx.tapped_nodes
    assert ctx.keep_nodes() == frozenset(ctx.monitor_nodes.values())

    with trace(monitors=spec) as ref_ctx:
        ref_logits = model(ids)
        ref_logits.sum().realize(backend="interp")
    got = np.asarray(ctx.monitored[key].tolist(), dtype=np.float64)
    want = np.asarray(ref_ctx.monitored[key].tolist(), dtype=np.float64)
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)


def test_selective_region_defusion():
    model = _model(blocks=2, max_seq=32)
    ids = _ids(seq=32)
    with trace(capture=["block0.attn.probs"]) as ctx:
        logits = model(ids)
        stitch = Stitch(logits.node)
        groups = Scheduler(stitch, backend="c").schedule(keep=ctx.keep_nodes())
    tap_node = ctx.tapped_nodes["block0.attn.probs"]
    attentions = [
        g.region
        for g in groups
        if isinstance(getattr(g, "region", None), AttentionMatch)
    ]
    assert len(attentions) == 1
    assert not any(tap_node in m.nodes for m in attentions)


def test_boundary_tap_preserves_fusion():
    model = _model(blocks=2, max_seq=32)
    ids = _ids(seq=32)
    with trace(capture=["block0.resid_post"]) as ctx:
        logits = model(ids)
        stitch = Stitch(logits.node)
        groups = Scheduler(stitch, backend="c").schedule(keep=ctx.keep_nodes())
        ex = Executor(stitch)
        ex.run_candidates(groups, backend="c")
    attentions = [
        g.region
        for g in groups
        if isinstance(getattr(g, "region", None), AttentionMatch)
    ]
    assert len(attentions) == 2
    assert ex.stats["launches"] == ex.stats["c_launches"]


def test_interventions_ablate_and_patch():
    model = _model()
    clean_ids = _ids(seq=4, offset=0)
    corrupt_ids = _ids(seq=4, offset=4)
    with trace(capture=["block0.resid_post", "logits"]) as clean_ctx:
        clean_logits = model(clean_ids)
        clean_logits.realize()
    with trace(capture=["logits"]) as corrupt_ctx:
        corrupt_logits = model(corrupt_ids)
        corrupt_logits.realize()
    clean_out = np.asarray(clean_ctx.captured["logits"].tolist(), dtype=np.float64)
    corrupt_out = np.asarray(corrupt_ctx.captured["logits"].tolist(), dtype=np.float64)
    assert not np.allclose(clean_out, corrupt_out)

    clean_act = clean_ctx.captured["block0.resid_post"]
    with trace(
        capture=["logits"],
        interventions={"block0.resid_post": lambda _: clean_act},
    ) as patch_ctx:
        patched = model(corrupt_ids)
        patched.realize()
    patched_out = np.asarray(patch_ctx.captured["logits"].tolist(), dtype=np.float64)
    assert np.allclose(patched_out, clean_out, rtol=1e-4, atol=1e-5)

    with trace(
        capture=["logits"],
        interventions={"block0.resid_post": lambda _: clean_act},
    ) as interp_ctx:
        interp = model(corrupt_ids)
        interp.realize(backend="interp")
    interp_out = np.asarray(interp_ctx.captured["logits"].tolist(), dtype=np.float64)
    assert np.allclose(patched_out, interp_out, rtol=1e-4, atol=1e-5)


def test_stop_grad_blocks_upstream_only():
    x = Tensor([1.0, 2.0], requires_grad=True)
    w1 = Tensor([3.0, 4.0], requires_grad=True)
    w2 = Tensor([5.0, 6.0], requires_grad=True)
    y = ((x * w1).stop_grad() * w2).sum()
    assert y.tolist() == pytest.approx(3.0 * 5.0 + 8.0 * 6.0)
    y.backward()
    assert w1.grad is None
    assert x.grad is None
    assert w2.grad.tolist() == pytest.approx([3.0, 8.0])
    upstream = (Tensor([1.0, 2.0]) * Tensor([3.0, 4.0])).stop_grad()
    gradcheck(lambda grad_w2: (upstream * grad_w2).sum(), [5.0, 6.0])


def test_compiled_step_refuses_active_trace():
    from mu.tensor.compiled_step import CompiledStep
    from mu.nn import Linear, MSELoss

    model = Linear(2, 1)
    opt = SGD(model.parameters(), lr=0.1)
    step = CompiledStep(lambda x, t: MSELoss()(model(x), t), opt)
    x = Tensor([[1.0, 2.0]])
    t = Tensor([[3.0]])
    from mu.trace import active_trace

    with trace(capture=["does.not.matter"]):
        with pytest.raises(RuntimeError, match="trace contexts"):
            step(x, t)
    assert active_trace() is None


def test_trace_rejects_duplicate_tap_names_and_keeps_monitor_names():
    from mu.trace import active_trace

    with pytest.raises(ValueError, match="more than once"):
        with trace(capture=["x"]):
            Tensor([1.0]).tap("x")
            Tensor([2.0]).tap("x")
    assert active_trace() is None
    with trace(
        monitors={
            "a": ("x", lambda t: t.sum()),
            "b": ("x", lambda t: t.max()),
        }
    ) as ctx:
        Tensor([1.0, 2.0]).tap("x")
    assert set(ctx.monitor_nodes) == {"x.a", "x.b"}


def test_stop_grad_is_opaque_to_fused_attention_matcher():
    from mu.region_match import AttentionRegion, match_attention
    from mu.stitch import Op

    rng = np.random.default_rng(3)
    q, k, v = [
        Tensor(rng.standard_normal((1, 1, 32, 4)).astype(np.float32).tolist())
        for _ in range(3)
    ]
    scores = (q * 0.5).matmul(k.permute(0, 1, 3, 2)).softmax(dim=3)
    out = scores.stop_grad().matmul(v)
    topo = Stitch(out.node).topo_sort()
    assert any(n.op is Op.STOP_GRAD for n in topo)
    assert match_attention(topo) == []
    groups = Scheduler(Stitch(out.node), backend="c").schedule()
    assert not any(
        isinstance(getattr(g, "region", None), AttentionRegion) for g in groups
    )


def test_compiled_step_refuses_active_trace_at_construction():
    from mu.nn import Linear, MSELoss
    from mu.tensor.compiled_step import CompiledStep
    from mu.trace import active_trace

    model = Linear(2, 1)
    opt = SGD(model.parameters(), lr=0.1)
    calls = []

    def loss_fn(x, t):
        calls.append(1)
        return MSELoss()(model(x), t)

    with pytest.raises(RuntimeError, match="trace contexts"):
        with trace(capture=["x"]):
            CompiledStep(loss_fn, opt)
    assert calls == []
    assert active_trace() is None


def test_stop_grad_mixed_paths_and_explicit_stopped_target():
    w = Tensor([1.0, 2.0], requires_grad=True)
    (w + w.stop_grad()).sum().backward()
    assert w.grad.tolist() == pytest.approx([1.0, 1.0])

    stopped = Tensor([1.0, 2.0], requires_grad=True)
    (stopped.stop_grad() * 2.0).sum().backward(targets=[stopped])
    assert stopped.grad is None


def test_backward_monitor_does_not_change_parameter_grads():
    ids = _ids()
    plain = _model()
    plain.zero_grad()
    plain(ids).sum().backward()

    traced = _model()
    traced.zero_grad()
    with trace(monitors={"probe": ("block0.mlp.out", lambda x: (x * x).sum())}) as ctx:
        traced(ids).sum().backward()
    assert "block0.mlp.out.probe" in ctx.monitored

    plain_params = dict(plain.named_parameters())
    traced_params = dict(traced.named_parameters())
    assert plain_params.keys() == traced_params.keys()
    for name, p in plain_params.items():
        q = traced_params[name]
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            assert p.grad.data == q.grad.data, name


def test_multi_realize_partial_capture_and_context_reset():
    from mu.trace import active_trace

    x = Tensor([1.0, 2.0])
    with trace(capture=["a", "b"]) as ctx:
        a = (x * 2.0).tap("a")
        b = (x * 3.0).tap("b")
        a.realize()
        assert set(ctx.captured) == {"a"}
        assert ctx.captured["a"].tolist() == [2.0, 4.0]
        b.realize()
        assert set(ctx.captured) == {"a", "b"}
        assert ctx.captured["b"].tolist() == [3.0, 6.0]
    assert active_trace() is None


def test_capture_observes_post_intervention_value():
    with trace(
        capture=["y"],
        monitors={"probe": ("y", lambda t: t.sum())},
        interventions={"y": lambda t: t * 10.0},
    ) as ctx:
        y = (Tensor([1.0, 2.0]) * 2.0).tap("y")
        y.realize()
    assert ctx.captured["y"].tolist() == [20.0, 40.0]
    assert ctx.monitored["y.probe"].tolist() == pytest.approx(60.0)


def test_captured_full_contiguous_view_reuses_backing_buffer():
    from mu.storage import View

    base = Tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    with trace(capture=["full", "partial"]) as ctx:
        full = base.reshape(4, 2).tap("full")
        partial = base.narrow(0, 0, 1).tap("partial")
        (full.sum() + partial.sum()).realize()
    assert ctx.captured["full"].buffer is base.buffer
    assert not isinstance(ctx.captured["full"].buffer, View)
    assert ctx.captured["partial"].buffer is not base.buffer
    assert not isinstance(ctx.captured["partial"].buffer, View)
    for name, expected in (("full", 8), ("partial", 4)):
        tensor = ctx.captured[name]
        assert tensor.buffer.numel == expected
        assert tensor.buffer.nbytes == expected * tensor.dtype.itemsize


def test_stop_grad_is_opaque_to_fused_backward_route():
    from mu.region_match import BackwardMatch
    from mu.tensor.autograd import grad_expressions

    def groups_for(freeze):
        rng = np.random.default_rng(4)
        q, k, v = [
            Tensor(
                rng.standard_normal((1, 1, 32, 4)).astype(np.float32).tolist(),
                requires_grad=True,
            )
            for _ in range(3)
        ]
        probs = (q * 0.5).matmul(k.permute(0, 1, 3, 2)).softmax(dim=3)
        if freeze:
            probs = probs.stop_grad()
        loss = probs.matmul(v).sum()
        grads = grad_expressions(loss, backend="c")
        stitch = Stitch([loss.node] + [g.node for g in grads.values()])
        groups = Scheduler(stitch, backend="c").schedule()
        return groups, grads

    control_groups, control_grads = groups_for(False)
    assert any(
        isinstance(getattr(g, "region", None), BackwardMatch) for g in control_groups
    )
    frozen_groups, frozen_grads = groups_for(True)
    assert not any(
        isinstance(getattr(g, "region", None), BackwardMatch) for g in frozen_groups
    )
    assert len(control_grads) == 3
    assert len(frozen_grads) == 1


def test_captured_views_are_materialized_when_not_full_contiguous():
    from mu.storage import View

    base = Tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    with trace(capture=["slice", "trans"]) as ctx:
        sliced = base.narrow(0, 1, 1).tap("slice")
        transposed = base.permute(1, 0).tap("trans")
        (sliced.sum() + transposed.sum()).realize()
    assert set(ctx.captured) == {"slice", "trans"}
    for name, expected_shape in (("slice", (1, 4)), ("trans", (4, 2))):
        tensor = ctx.captured[name]
        assert tensor.shape == expected_shape
        assert not isinstance(tensor.buffer, View)
        assert tensor.buffer.numel == math.prod(expected_shape)
        assert tensor.buffer.nbytes == math.prod(expected_shape) * tensor.dtype.itemsize
    assert ctx.captured["slice"].tolist() == [[5.0, 6.0, 7.0, 8.0]]
    assert ctx.captured["trans"].tolist() == [
        [1.0, 5.0],
        [2.0, 6.0],
        [3.0, 7.0],
        [4.0, 8.0],
    ]


def test_capture_and_monitor_during_backward():
    model = _model()
    ids = _ids()
    with trace(
        capture=["block0.resid_post"],
        monitors={"probe": ("block0.mlp.out", lambda x: (x * x).sum())},
    ) as ctx:
        loss = model(ids).sum()
        loss.backward()

    with trace(capture=["block0.resid_post"]) as ref_ctx:
        logits = model(ids)
        logits.realize()
    assert set(ctx.captured) == {"block0.resid_post"}
    assert "block0.mlp.out.probe" in ctx.monitored
    got = np.asarray(ctx.captured["block0.resid_post"].tolist(), dtype=np.float64)
    want = np.asarray(ref_ctx.captured["block0.resid_post"].tolist(), dtype=np.float64)
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)


def test_stop_grad_is_opaque_to_fused_layernorm_matcher():
    from mu.nn import LayerNorm
    from mu.region_match import match_layernorm
    from mu.stitch import Op

    x = Tensor.randn(4, 4)
    normal = LayerNorm(4)(x)
    assert match_layernorm(Stitch(normal.node).topo_sort())
    blocked = LayerNorm(4)(x.stop_grad())
    topo = Stitch(blocked.node).topo_sort()
    assert any(n.op is Op.STOP_GRAD for n in topo)
    assert match_layernorm(topo) == []
