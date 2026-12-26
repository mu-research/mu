"""Metal Spike Step 1a acceptance gates (G1-G5)."""

from __future__ import annotations

import ctypes
import gc
import os
import struct

import numpy as np
import pytest

from mu import Tensor
from mu.backends.metal import MetalBackend
from mu.backends.metal.runtime import MetalProgram
from mu.backends.metal.lower import lower_region, supports_region
from mu.dtype import dtypes
from mu.executor.interpreter import Executor
from mu.region_builders import layernorm_region
from mu.region_ir import (
    Axis,
    Buffer as RegionBuffer,
    For,
    Index,
    Load,
    Reduce,
    Ref,
    Region,
    Store,
)
from mu.scheduler import Scheduler
from mu.stitch import Node, Op, Stitch
from mu.storage import Buffer

from mu.device.metal import MetalCompiler, has_metal, metal_compiler, metal_limits

_REQUIRE_METAL = os.environ.get("MU_REQUIRE_METAL") == "1"
_METAL = has_metal()
if not _METAL and _REQUIRE_METAL:
    raise RuntimeError("MU_REQUIRE_METAL=1 but no Metal device/runtime is available")
pytestmark = pytest.mark.skipif(not _METAL, reason="Metal device/runtime unavailable")


def _run(t: Tensor, backend: str = "metal"):
    stitch = Stitch(t.node)
    groups = Scheduler(stitch, backend=backend).schedule()
    ex = Executor(stitch, backend=backend)
    out = ex.run_candidates(groups, backend=backend)
    return out, ex, groups


def _to_np(handle_or_buf, shape):
    if hasattr(handle_or_buf, "buffer"):
        data = handle_or_buf.data
    else:
        data = handle_or_buf.to_list()
    return np.asarray(data, dtype=np.float64).reshape(shape)


def test_metal_g1_device_extension_and_cache():
    assert _METAL
    path = MetalCompiler.artifact_path()
    assert path.exists()
    module = metal_compiler().load()
    assert module.available()
    info = metal_limits()
    assert info["max_threadgroup_memory_length"] > 0
    assert info["recommended_max_working_set_size"] > 0
    # Deterministic region labels for Metal debug captures (Xcode optional).
    assert lower_region(layernorm_region(4, 128)).label == "region.layernorm[4_128]"
    assert lower_region(_fake_region_reduce(Op.SUM)).label == "region.reduction[8]"
    c = MetalCompiler()
    assert c.load() is module
    assert c.cache_hits >= 1
    import subprocess
    import sys

    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "from mu.device.metal import MetalCompiler; "
            "c = MetalCompiler(); c.load(); print(c.cache_hits)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert int(out.stdout.strip()) >= 1


def test_metal_g2_zero_copy_buffer_lifetime_and_slice():
    backend = MetalBackend()
    buf = backend.alloc_buffer(16, dtypes.float32)
    assert buf._metal_backed_storage
    buf.data[:] = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    assert buf.to_list() == pytest.approx([1.0, 2.0, 3.0, 4.0])
    addr = ctypes.addressof((ctypes.c_char * 16).from_buffer(buf.data))
    assert addr == buf._metal_contents_addr() + buf.byte_offset
    sl = buf.slice(8, offset=4)
    assert sl.byte_offset == 4
    assert sl.to_list() == pytest.approx([2.0, 3.0])
    view = sl.data[:]
    del sl, buf
    gc.collect()
    assert bytes(view[:4]) == struct.pack("<f", 2.0)
    # Zero-length Metal buffers never call newBufferWithLength:0.
    zero = backend.alloc_buffer(0, dtypes.float32)
    assert zero.nbytes == 0 and zero._metal_backed_storage
    assert len(memoryview(zero.data)) == 0
    assert zero.slice(0).nbytes == 0
    # CPU buffers keep bytearray data untouched; slice still works.
    cpu = Buffer([1.0, 2.0], dtypes.float32)
    assert isinstance(cpu.data, bytearray)
    assert cpu.slice(4, offset=4).to_list() == pytest.approx([2.0])


def _fake_region_reduce(op):
    x = RegionBuffer("x", (8, 64), (64, 1), dtypes.float32)
    out = RegionBuffer("out", (8,), (1,), dtypes.float32)
    red_axis = Axis("i1", 64, kind="reduction")
    red = Reduce(
        "r",
        op,
        red_axis,
        Load(x, Index((("i0", 64), ("i1", 1)))),
        dtypes.float32,
        dtypes.float32,
    )
    return Region(
        "reduction",
        buffers=(out, x),
        body=(For(Axis("i0", 8), (red, Store(out, Index((("i0", 1),)), Ref("r")))),),
    )


def test_metal_g3_generic_region_parity():
    rng = np.random.default_rng(31)
    a_np = rng.standard_normal((2, 16, 32)).astype(np.float32)
    b_np = rng.standard_normal((2, 16, 32)).astype(np.float32)
    a, b = Tensor(a_np.tolist()), Tensor(b_np.tolist())
    t = (a * b + 2.0).exp()
    got, ex, _ = _run(t)
    ref = Executor(Stitch(t.node)).run()
    assert np.allclose(
        _to_np(got, t.shape),
        np.asarray(ref.data).reshape(t.shape),
        rtol=1e-5,
        atol=1e-5,
    )
    assert ex.metal_launches == 1 and ex.metal_fallbacks == 0 and ex.interp_nodes == 0
    assert ex.stats["c_launches"] == 0 and ex.staging_copies == 0
    assert set(ex.stats) == {
        "launches",
        "c_launches",
        "bytes_read",
        "bytes_written",
        "allocs",
    }

    # Float32 reductions (manual Region, because composed float reductions
    # request acc_dtype=float64 and must fall back explicitly in Step 1a).
    backend = MetalBackend()
    x_np = rng.standard_normal((8, 64)).astype(np.float32)
    x_buf = Buffer(x_np.reshape(-1).tolist(), dtypes.float32)
    for op, expected in (
        (Op.SUM, x_np.sum(axis=1, dtype=np.float64)),
        (Op.MAX, x_np.max(axis=1)),
    ):
        region = _fake_region_reduce(op)
        out = backend.compile_region(region).run([x_buf])
        assert np.allclose(
            np.asarray(out.to_list()).reshape(8), expected, rtol=1e-5, atol=1e-5
        )

    # Unary elementwise functions (exp/log/sqrt/tanh) and division.
    u_np = np.abs(rng.standard_normal((3, 16))).astype(np.float32) + 0.5
    u = Tensor(u_np.tolist())
    tu = ((u.log().exp() + u.sqrt()) / u.tanh()).tanh()
    gotu, exu, _ = _run(tu)
    refu = Executor(Stitch(tu.node)).run()
    assert np.allclose(
        _to_np(gotu, tu.shape),
        np.asarray(refu.data).reshape(tu.shape),
        rtol=1e-5,
        atol=1e-5,
    )
    assert exu.metal_fallbacks == 0 and exu.interp_nodes == 0

    # Matmul: 2D, batched, transposed/prologue, and epilogue variants.
    m_np = rng.standard_normal((32, 64)).astype(np.float32)
    n_np = rng.standard_normal((64, 48)).astype(np.float32)
    m, n = Tensor(m_np.tolist()), Tensor(n_np.tolist())
    t = m.matmul(n)
    got, ex, _ = _run(t)
    assert np.allclose(
        _to_np(got, t.shape),
        m_np.astype(np.float64) @ n_np.astype(np.float64),
        rtol=1e-4,
        atol=1e-4,
    )
    assert ex.metal_launches == 1 and ex.metal_fallbacks == 0 and ex.interp_nodes == 0

    q_np = rng.standard_normal((2, 4, 32, 16)).astype(np.float32)
    k_np = rng.standard_normal((2, 4, 32, 16)).astype(np.float32)
    q, k = Tensor(q_np.tolist()), Tensor(k_np.tolist())
    t = (q * 0.5).matmul(k.permute(0, 1, 3, 2))
    got, ex, _ = _run(t)
    want = (q_np.astype(np.float64) * 0.5) @ k_np.astype(np.float64).transpose(
        0, 1, 3, 2
    )
    assert np.allclose(_to_np(got, t.shape), want, rtol=1e-4, atol=1e-4)
    assert ex.metal_launches == 1 and ex.metal_fallbacks == 0 and ex.interp_nodes == 0

    t = (m.matmul(n) + 1.0) * 2.0
    got, ex, _ = _run(t)
    want_epi = (m_np.astype(np.float64) @ n_np.astype(np.float64) + 1.0) * 2.0
    assert np.allclose(_to_np(got, t.shape), want_epi, rtol=1e-4, atol=1e-4)
    assert ex.metal_launches == 1 and ex.metal_fallbacks == 0 and ex.interp_nodes == 0

    # PAD write region (zero-fill + copy). The existing Op.PAD pads one dim.
    p_np = np.arange(32, dtype=np.float32).reshape(4, 8)
    x = Tensor(p_np.tolist())
    node = Node(op=Op.PAD, inputs=[x.node], shape=(6, 8), dtype=x.dtype, arg=(0, 1))
    pad = Tensor(node=node, shape=(6, 8), dtype=x.dtype)
    got, ex, _ = _run(pad)
    want = np.zeros((6, 8), dtype=np.float64)
    want[1:5] = p_np
    assert np.allclose(_to_np(got, pad.shape), want, rtol=0, atol=0)
    assert ex.metal_launches == 1 and ex.metal_fallbacks == 0 and ex.interp_nodes == 0


def test_metal_g4_float64_rejection_and_fallback(monkeypatch):
    backend = MetalBackend()
    backend._ensure_runtime()
    region64 = layernorm_region(4, 128, dtype=dtypes.float64)
    ok, reason = supports_region(region64, metal_limits())
    assert not ok and "float32" in reason
    with pytest.raises(Exception):
        backend.compile_region(region64)

    # Composed float reductions use acc_dtype=float64 and must fall back
    # explicitly to the interpreter, recording counters without metal launches.
    x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    t = (x * 2.0).sum()
    got, ex, _ = _run(t)
    ref = Executor(Stitch(t.node)).run()
    assert np.allclose(_to_np(got, t.shape), np.asarray(ref.data), rtol=1e-4, atol=1e-4)
    assert ex.metal_launches == 0 and ex.metal_fallbacks >= 1 and ex.interp_nodes > 0
    assert ex.stats["c_launches"] == 0

    # Forced threadgroup-limit overflow rejects the region explicitly.
    backend._limits = dict(backend._limits or {})
    backend._limits["max_threadgroup_memory_length"] = 1
    # LayerNorm has no scratch, so use an attention region's scratchpad.
    from mu.region_builders import attention_region

    attn = attention_region(1, 1, 32, 4, query_tile=32, key_tile=32, scale=0.5)
    ok2, reason2 = supports_region(attn, backend._limits)
    assert not ok2 and "threadgroup" in reason2

    # GPU command-buffer errors propagate loudly instead of yielding stale bytes.
    backend2 = MetalBackend()
    region = layernorm_region(2, 128)
    compiled = backend2.compile_region(region)
    module = backend2._module
    old_run = module.run_pipeline

    def boom(*args):
        raise RuntimeError("Metal command buffer failed: injected")

    monkeypatch.setattr(module, "run_pipeline", boom)
    try:
        xbuf = Buffer([0.0] * (2 * 128), dtypes.float32)
        wbuf = Buffer([0.0] * 128, dtypes.float32)
        bbuf = Buffer([0.0] * 128, dtypes.float32)
        with pytest.raises(RuntimeError, match="injected"):
            compiled.run([xbuf, wbuf, bbuf])
    finally:
        monkeypatch.setattr(module, "run_pipeline", old_run)


def test_metal_g5_fused_layernorm_forward(monkeypatch):
    from mu.nn import LayerNorm

    rng = np.random.default_rng(51)
    for shape in ((16, 64, 128), (8, 64, 256)):
        ln = LayerNorm(shape[-1])
        x_np = rng.standard_normal(shape).astype(np.float32)
        x = Tensor(x_np.tolist())
        t = ln(x)
        got, ex, groups = _run(t)
        assert any(getattr(g, "region", None) is not None for g in groups)
        # Compare against the CPU compiled oracle for the threshold shapes.
        cpu_stitch = Stitch(t.node)
        cpu_out = Executor(cpu_stitch, backend="c").run_candidates(
            Scheduler(cpu_stitch, backend="c").schedule(), backend="c"
        )
        got_np = _to_np(got, t.shape)
        want_np = _to_np(cpu_out, t.shape)
        assert np.allclose(got_np, want_np, rtol=1e-4, atol=1e-4)
        assert (
            ex.metal_launches == 1 and ex.metal_fallbacks == 0 and ex.interp_nodes == 0
        )
        assert ex.staging_copies == 0

    # Forced-policy small LayerNorm compared against the interpreter oracle.
    monkeypatch.setattr("mu.regions.LAYERNORM_MIN_ELEMS", 0)
    monkeypatch.setattr("mu.regions.LAYERNORM_MIN_COLS", 1)
    ln = LayerNorm(128)
    x_np = rng.standard_normal((2, 16, 128)).astype(np.float32)
    t = ln(Tensor(x_np.tolist()))
    got, ex, groups = _run(t)
    ref = Executor(Stitch(t.node)).run()
    assert np.allclose(
        _to_np(got, t.shape),
        np.asarray(ref.data).reshape(t.shape),
        rtol=1e-4,
        atol=1e-4,
    )
    assert ex.metal_launches == 1 and ex.metal_fallbacks == 0 and ex.interp_nodes == 0


def test_metal_g6_fused_attention_and_transformerlm_forward(monkeypatch):
    from mu.nn import TransformerLM
    from mu.region_match import AttentionMatch
    import mu.regions as regions

    # Standalone core attention graph with additive causal mask.
    rng = np.random.default_rng(61)
    b, h, s, d = 2, 4, 64, 32
    q_np = rng.standard_normal((b, h, s, d)).astype(np.float32)
    k_np = rng.standard_normal((b, h, s, d)).astype(np.float32)
    v_np = rng.standard_normal((b, h, s, d)).astype(np.float32)
    mask_np = np.triu(np.full((s, s), -np.inf, dtype=np.float32), 1)
    q, k, v, mask = [Tensor(arr.tolist()) for arr in (q_np, k_np, v_np, mask_np)]
    scale = float(1.0 / np.sqrt(d))
    t = ((q * scale).matmul(k.permute(0, 1, 3, 2)) + mask).softmax(dim=3).matmul(v)
    st = Stitch(t.node)
    groups = Scheduler(st, backend="metal").schedule()
    att_matches = [
        g.region
        for g in groups
        if isinstance(getattr(g, "region", None), AttentionMatch)
    ]
    assert len(att_matches) == 1
    ex = Executor(st, backend="metal")
    out = ex.run_candidates(groups, backend="metal")
    ref = Executor(Stitch(t.node)).run()
    got = _to_np(out, t.shape)
    want = np.asarray(ref.data, dtype=np.float64).reshape(t.shape)
    assert np.allclose(got, want, rtol=1e-4, atol=1e-4)
    assert ex.metal_launches == 1 and ex.metal_fallbacks == 0 and ex.interp_nodes == 0
    assert ex.staging_copies == 0

    emitted = np.asarray(
        (
            (q_np.astype(np.float64) * scale)
            @ k_np.astype(np.float64).transpose(0, 1, 3, 2)
        )
        + mask_np.astype(np.float64),
        dtype=np.float64,
    )
    emitted = emitted - emitted.max(axis=-1, keepdims=True)
    probs = np.exp(emitted)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    want_attn = probs @ v_np.astype(np.float64)
    assert np.allclose(got, want_attn, rtol=1e-4, atol=1e-4)

    score_bytes = b * h * s * s * 4
    qkvo_bytes = b * h * s * d * 4
    assert score_bytes == 131072 and qkvo_bytes == 65536
    prog = Executor(st, backend="metal").capture(groups)
    assert max(slot.nbytes for slot in prog.plan.slots) < score_bytes
    original_policy = regions.should_fuse_region
    regions.should_fuse_region = lambda *a, **k: False  # type: ignore[assignment]
    try:
        composed = Executor(st, backend="c")
        composed.run_candidates(Scheduler(st, backend="c").schedule(), backend="c")
    finally:
        regions.should_fuse_region = original_policy  # type: ignore[assignment]
    assert ex.peak_live_bytes <= composed.peak_live_bytes - score_bytes

    # tiny-lm TransformerLM forward with forced LayerNorm fusion so every op is
    # inside a supported Metal region (the default D=32 shape is below the
    # LayerNorm policy threshold and would fall back on composed reductions).
    monkeypatch.setattr(regions, "LAYERNORM_MIN_ELEMS", 0)
    monkeypatch.setattr(regions, "LAYERNORM_MIN_COLS", 1)
    import random

    random.seed(0)
    model = TransformerLM(64, 32, 4, 64, 2, 32)
    ids = Tensor([[(i + j) % 64 for j in range(32)] for i in range(4)])
    logits = model(ids)
    st2 = Stitch(logits.node)
    groups2 = Scheduler(st2, backend="metal").schedule()
    assert (
        sum(isinstance(getattr(g, "region", None), AttentionMatch) for g in groups2)
        == 2
    )
    ex2 = Executor(st2, backend="metal")
    out2 = ex2.run_candidates(groups2, backend="metal")
    cpu2 = Executor(st2, backend="c")
    out2_c = cpu2.run_candidates(Scheduler(st2, backend="c").schedule(), backend="c")
    got2 = _to_np(out2, logits.shape)
    want2 = np.asarray(out2_c.data, dtype=np.float64).reshape(logits.shape)
    assert np.allclose(got2, want2, rtol=1e-4, atol=1e-4)
    assert ex2.metal_fallbacks == 0 and ex2.interp_nodes == 0
    assert ex2.staging_copies == 0


def test_metal_g7_trace_parity_and_selective_defusion():
    from mu import trace
    from mu.nn import TransformerLM
    from mu.region_match import AttentionMatch
    import random

    random.seed(0)
    model = TransformerLM(16, 8, 2, 16, 2, 32)
    ids = Tensor([[(i + j) % 16 for j in range(32)] for i in range(1)])

    with trace(
        capture=["block0.resid_post", "block0.attn.probs"],
        monitors={"probe": ("block*.resid_post", lambda x: (x * x).sum())},
    ) as ctx:
        logits = model(ids)
        logits.realize(backend="metal")

    with trace(
        capture=["block0.resid_post", "block0.attn.probs"],
        monitors={"probe": ("block*.resid_post", lambda x: (x * x).sum())},
    ) as ref_ctx:
        ref_logits = model(ids)
        ref_logits.realize(backend="interp")

    assert set(ctx.captured) == {"block0.resid_post", "block0.attn.probs"}
    for name in ctx.captured:
        got = np.asarray(ctx.captured[name].tolist(), dtype=np.float64)
        want = np.asarray(ref_ctx.captured[name].tolist(), dtype=np.float64)
        assert np.allclose(got, want, rtol=1e-4, atol=1e-4)
    for name in ctx.monitored:
        got = np.asarray(ctx.monitored[name].tolist(), dtype=np.float64)
        want = np.asarray(ref_ctx.monitored[name].tolist(), dtype=np.float64)
        assert np.allclose(got, want, rtol=1e-4, atol=1e-4)

    # Tapping block0 attention probabilities de-fuses only block 0.
    with trace(capture=["block0.attn.probs"]) as tap_ctx:
        probe = model(ids)
        st = Stitch(probe.node)
        groups = Scheduler(st, backend="metal").schedule(keep=tap_ctx.keep_nodes())
        tap_node = tap_ctx.tapped_nodes["block0.attn.probs"]
    attentions = [
        g.region
        for g in groups
        if isinstance(getattr(g, "region", None), AttentionMatch)
    ]
    assert len(attentions) == 1
    assert not any(tap_node in match.nodes for match in attentions)

    # Clean -> corrupt patch intervention matches the clean oracle.
    clean_ids = Tensor([[(i + j) % 16 for j in range(32)] for i in range(1)])
    corrupt_ids = Tensor([[(i + j + 3) % 16 for j in range(32)] for i in range(1)])
    with trace(capture=["block0.resid_post", "logits"]) as clean_ctx:
        clean_logits = model(clean_ids)
        clean_logits.realize(backend="metal")
    with trace(capture=["logits"]) as corrupt_ctx:
        corrupt_logits = model(corrupt_ids)
        corrupt_logits.realize(backend="metal")
    clean_np = np.asarray(clean_ctx.captured["logits"].tolist(), dtype=np.float64)
    corrupt_np = np.asarray(corrupt_ctx.captured["logits"].tolist(), dtype=np.float64)
    assert not np.allclose(clean_np, corrupt_np, rtol=1e-4, atol=1e-4)
    clean_act = clean_ctx.captured["block0.resid_post"]
    with trace(
        capture=["logits"], interventions={"block0.resid_post": lambda _: clean_act}
    ) as patch_ctx:
        patched = model(corrupt_ids)
        patched.realize(backend="metal")
    patched_np = np.asarray(patch_ctx.captured["logits"].tolist(), dtype=np.float64)
    assert np.allclose(patched_np, clean_np, rtol=1e-4, atol=1e-5)

    # CompiledStep still refuses active traces loudly in Step 1b.
    from mu.nn import Linear, MSELoss, SGD
    from mu.tensor.compiled_step import CompiledStep

    linear = Linear(2, 1)
    opt = SGD(linear.parameters(), lr=0.1)
    with pytest.raises(RuntimeError, match="trace contexts"):
        with trace(capture=["x"]):
            CompiledStep(
                lambda x, target: MSELoss()(linear(x), target), opt, backend="metal"
            )


def test_metal_g8_program_replay_and_bounded_pool(monkeypatch):
    from mu.nn import TransformerLM
    import mu.regions as regions
    import random

    assert not hasattr(
        __import__("mu.executor.program", fromlist=["Program"]).Program,
        "cmd_buffer_commits",
    )
    monkeypatch.setattr(regions, "LAYERNORM_MIN_ELEMS", 0)
    monkeypatch.setattr(regions, "LAYERNORM_MIN_COLS", 1)
    random.seed(0)
    model = TransformerLM(64, 32, 4, 64, 2, 32)
    ids = Tensor([[(i + j) % 64 for j in range(32)] for i in range(4)])
    logits = model(ids)
    st = Stitch(logits.node)
    groups = Scheduler(st, backend="metal").schedule()
    ex = Executor(st, backend="metal")
    program = ex.capture(groups)
    assert isinstance(program.runner, MetalProgram)
    assert not hasattr(program, "cmd_buffer_commits")
    bindings = {
        slot: node.value
        for node, slot in program.input_slots.items()
        if node.value is not None
    }
    assert len(bindings) == len(program.input_slots)

    cpu = Executor(st, backend="c")
    out_c = cpu.run_candidates(Scheduler(st, backend="c").schedule(), backend="c")
    want = np.asarray(out_c.data, dtype=np.float64).reshape(logits.shape)
    for _ in range(5):
        before = ex.backend.cmd_buffer_commits
        program.replay(bindings)
        assert ex.backend.cmd_buffer_commits - before == 1
        assert program.runner.cmd_buffer_commits == ex.backend.cmd_buffer_commits
        got = np.asarray(
            program.value(logits.node).to_list(), dtype=np.float64
        ).reshape(logits.shape)
        assert np.allclose(got, want, rtol=1e-4, atol=1e-4)
    assert ex.backend.pool_bytes <= ex.backend.pool_limit_bytes
    ex.backend.clear_cache()
    assert ex.backend.pool_bytes == 0
    # Bounded cap respects configured cap and device half-working-set.
    capped = MetalBackend(pool_cap=1024)
    assert capped.pool_limit_bytes <= 1024
    for nbytes in (64, 128, 512, 2048):
        buf = capped.acquire_buffer(nbytes, dtypes.float32)
        capped.release_buffer(buf)
        assert capped.pool_bytes <= capped.pool_limit_bytes
    assert 0 < capped.pool_bytes <= 1024
    capped.clear_cache()
    assert capped.pool_bytes == 0
    # Program.value before replay raises through the runner.
    fresh = Executor(st, backend="metal").capture(groups)
    with pytest.raises(RuntimeError, match="not been replayed"):
        fresh.value(logits.node)


def test_metal_g9_attention_backward_and_transformerlm_backward(monkeypatch):
    from mu.nn import MSELoss, TransformerLM
    from mu.region_match import BackwardMatch
    from mu.tensor.autograd import grad_expressions
    import mu.regions as regions
    import random

    # Multi-output Attention backward: compare dq/dk/dv against CPU C.
    rng = np.random.default_rng(71)
    q_np = rng.standard_normal((1, 2, 32, 8)).astype(np.float32)
    k_np = rng.standard_normal((1, 2, 32, 8)).astype(np.float32)
    v_np = rng.standard_normal((1, 2, 32, 8)).astype(np.float32)
    mask_np = np.triu(np.full((32, 32), -np.inf, dtype=np.float32), 1)
    scale = float(1.0 / np.sqrt(8))

    def run_attn_backward(backend):
        q = Tensor(q_np.tolist(), requires_grad=True)
        k = Tensor(k_np.tolist(), requires_grad=True)
        v = Tensor(v_np.tolist(), requires_grad=True)
        mask = Tensor(mask_np.tolist())
        out = (
            ((q * scale).matmul(k.permute(0, 1, 3, 2)) + mask).softmax(dim=3).matmul(v)
        )
        loss = out.sum()
        loss.backward(backend=backend)
        return (
            np.asarray(q.grad.data, dtype=np.float64),
            np.asarray(k.grad.data, dtype=np.float64),
            np.asarray(v.grad.data, dtype=np.float64),
            float(loss.item()),
        )

    got = run_attn_backward("metal")
    want = run_attn_backward("c")
    assert got[3] == pytest.approx(want[3], rel=1e-4, abs=1e-4)
    for name, a, b in zip(("dq", "dk", "dv"), got[:3], want[:3]):
        assert np.allclose(a, b, rtol=1e-4, atol=1e-3), name

    q = Tensor(q_np.tolist(), requires_grad=True)
    k = Tensor(k_np.tolist(), requires_grad=True)
    v = Tensor(v_np.tolist(), requires_grad=True)
    mask = Tensor(mask_np.tolist())
    loss = (
        ((q * scale).matmul(k.permute(0, 1, 3, 2)) + mask)
        .softmax(dim=3)
        .matmul(v)
        .sum()
    )
    grads = grad_expressions(loss, backend="metal")
    stitch = Stitch([loss.node] + [g.node for g in grads.values()])
    groups = Scheduler(stitch, backend="metal").schedule()
    assert any(isinstance(getattr(g, "region", None), BackwardMatch) for g in groups)

    # TransformerLM forward + backward parity against CPU C.
    monkeypatch.setattr(regions, "LAYERNORM_MIN_ELEMS", 0)
    monkeypatch.setattr(regions, "LAYERNORM_MIN_COLS", 1)

    def build_model():
        random.seed(0)
        return TransformerLM(64, 32, 4, 64, 2, 32)

    ids = Tensor([[(i + j) % 64 for j in range(32)] for i in range(4)])
    target = Tensor(np.zeros((4, 32, 64), dtype=np.float32).tolist())
    loss_fn = MSELoss()

    m_metal = build_model()
    logits_metal = m_metal(ids)
    loss_metal = loss_fn(logits_metal, target)
    loss_metal.backward(backend="metal")

    m_cpu = build_model()
    logits_cpu = m_cpu(ids)
    loss_cpu = loss_fn(logits_cpu, target)
    loss_cpu.backward(backend="c")
    assert float(loss_metal.item()) == pytest.approx(
        float(loss_cpu.item()), rel=1e-4, abs=1e-4
    )
    for i, (pm, pc) in enumerate(zip(m_metal.parameters(), m_cpu.parameters())):
        assert pm.grad is not None and pc.grad is not None, i
        got_g = np.asarray(pm.grad.data, dtype=np.float64)
        want_g = np.asarray(pc.grad.data, dtype=np.float64)
        assert np.allclose(got_g, want_g, rtol=1e-4, atol=1e-3), (
            i,
            float(np.max(np.abs(got_g - want_g))),
        )


def test_metal_tensor_zeros_backend_allocation():
    z = Tensor.zeros((2, 3), dtype=dtypes.float32, backend="metal")
    assert z.buffer.backend == "metal"
    assert z.buffer.to_list() == [0.0] * 6
