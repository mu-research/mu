"""KV-cache decode, compiled decode capture, and tracing."""

from __future__ import annotations

import random

import numpy as np
import pytest

from mu import CompiledDecode, Tensor, trace
from mu.dim import Var
from mu.dtype import dtypes
from mu.device.metal import has_metal
from mu.executor import Executor
from mu.nn import StandardKVCache, TransformerLM, make_kv_cache
from mu.scheduler import Scheduler
from mu.storage import Buffer
from mu.stitch import Stitch
from mu.tensor import inference_mode

METAL = has_metal()


def _flat_values(handle):
    buf = handle.buffer if hasattr(handle, "buffer") else handle
    if isinstance(buf, Buffer):
        return buf.to_list()
    return list(buf.data)


def _tiny_model(seed=3):
    random.seed(seed)
    return TransformerLM(64, 32, 4, 64, 2, 32)


def _prefill_cache(model, prompt, backend):
    cache = StandardKVCache(2, 1, 4, 8, 32, dtype=dtypes.float32, backend=backend)
    with inference_mode():
        logits = model(Tensor([prompt]), cache=cache, pos=0)
        logits.realize(backend=backend)
    vals = np.asarray(_flat_values(logits), dtype=np.float64).reshape(
        1, len(prompt), 64
    )
    return cache, vals


def test_compiled_decode_matches_tiny_lm_recompute():
    prompt = [3, 7, 11, 2, 9, 4, 15, 6]
    steps = 8
    # Find the deterministic greedy target tokens on CPU.
    cpu_model = _tiny_model()
    cpu_cache, cpu_prefill_logits = _prefill_cache(cpu_model, prompt, "c")
    cpu_decode = CompiledDecode(cpu_model, cpu_cache, batch_size=1, backend="c")
    fed = []
    cpu_logits = []
    cpu_margins = []
    token = int(np.argmax(cpu_prefill_logits[0, -1]))
    for _ in range(steps):
        fed.append(token)
        with inference_mode():
            res = cpu_decode.step(Tensor([[token]], dtype=dtypes.int32))
        vals = np.asarray(res.buffer.to_list(), dtype=np.float64)
        sv = np.sort(vals)
        cpu_margins.append(float(sv[-1] - sv[-2]))
        cpu_logits.append(vals)
        token = int(np.argmax(vals))
    assert min(cpu_margins) > 1e-2

    for backend in ("c", "metal"):
        if backend == "metal" and not METAL:
            continue
        model = _tiny_model()
        cache, _ = _prefill_cache(model, prompt, backend)
        decode = CompiledDecode(model, cache, batch_size=1, backend=backend)
        assert cache.seq_len == len(prompt)
        if backend == "c":
            from mu.backends.c import runtime as c_runtime
        prefix = list(prompt)
        first_allocs = None
        commits = None
        for step, token in enumerate(fed):
            prefix.append(token)
            if backend == "c":
                step_compile_before = c_runtime._DEVICE.compiler.compile_count
            else:
                step_compile_before = decode.program.runner.backend.compile_count
            with inference_mode():
                res = decode.step(Tensor([[token]], dtype=dtypes.int32))
            if backend == "c":
                assert c_runtime._DEVICE.compiler.compile_count == step_compile_before
            else:
                assert (
                    decode.program.runner.backend.compile_count == step_compile_before
                )
            got = np.asarray(res.buffer.to_list(), dtype=np.float64)
            if step == 0:
                first_allocs = decode.program.replay_allocs
                if backend == "metal":
                    commits = decode.program.runner.cmd_buffer_commits
            else:
                assert decode.program.replay_allocs == first_allocs
                if backend == "metal":
                    assert decode.program.runner.cmd_buffer_commits - commits == 1
                    commits = decode.program.runner.cmd_buffer_commits
            oracle_model = _tiny_model()
            with inference_mode():
                full = oracle_model(Tensor([prefix]))
                full.realize(backend="c")
            ref = (
                np.asarray(full.buffer.to_list(), dtype=np.float64)
                .reshape(1, len(prefix), 64)[0, -1, :]
                .reshape(-1)
            )
            if backend == "c":
                assert np.array_equal(got, ref)
                assert int(np.argmax(got)) == int(np.argmax(cpu_logits[step]))
            else:
                assert np.allclose(got, ref, rtol=1e-3, atol=1e-3)
                assert int(np.argmax(got)) == int(np.argmax(cpu_logits[step]))
                assert np.allclose(got, cpu_logits[step], rtol=1e-3, atol=1e-3)
        assert decode.program.replay_allocs == first_allocs
        if backend == "metal":
            assert decode.program.runner.staging_copies == 0


def test_causal_mask_policy_and_decode_error_guards():
    model = _tiny_model()
    assert model._mask_for(1, 0) is None
    assert model._mask_for(1, 5) is None
    m0 = model._mask_for(2, 0)
    assert tuple(m0.shape) == (2, 2)
    mc = model._mask_for(2, 3)
    assert tuple(mc.shape) == (2, 5)
    vals = mc.tolist()
    assert vals[0][:4] == [0.0, 0.0, 0.0, 0.0]
    assert vals[0][4] == float("-inf")
    assert vals[1][4] == 0.0
    with pytest.raises(ValueError, match="symbolic"):
        model._mask_for(Var("T", lo=1, hi=4), 0)
    with pytest.raises(ValueError, match="symbolic"):
        model._mask_for(2, Var("pos", lo=0, hi=4))
    cache = StandardKVCache(2, 1, 4, 8, 32, dtype=dtypes.float32, backend="c")
    with pytest.raises(ValueError, match="interp"):
        CompiledDecode(model, cache, batch_size=1, backend="interp")
    with pytest.raises(ValueError, match="unknown"):
        make_kv_cache("bogus")
    cache.advance(31)
    with pytest.raises(ValueError, match="exceeds"):
        cache.advance(2)
    cache.reset()
    assert cache.seq_len == 0
    with pytest.raises(ValueError, match="unknown backend"):
        Tensor.zeros((2,), backend="bogus")
    with pytest.raises(RuntimeError, match="trace"):
        with trace(capture=["x"]):
            CompiledDecode(model, cache, batch_size=1, backend="c")


def test_program_replay_trace_and_symbolic_env_guards():
    model = _tiny_model()
    cache = StandardKVCache(2, 1, 4, 8, 32, dtype=dtypes.float32, backend="c")
    decode = CompiledDecode(model, cache, batch_size=1, backend="c")
    with pytest.raises(ValueError, match="outside"):
        decode.program.replay(decode._bindings, sym_env={"pos": 99})
    with pytest.raises(RuntimeError, match="trace"):
        with trace(capture=["x"]):
            decode.program.replay(decode._bindings, sym_env={"pos": 0})
    a = Tensor([1.0, 2.0])
    stitch = Stitch(a.sum().node)
    program = Executor(stitch).capture(Scheduler(stitch).schedule())
    with pytest.raises(ValueError, match="missing"):
        program.replay({})
    with pytest.raises(RuntimeError, match="trace"):
        with trace(capture=["x"]):
            program.replay({program.input_slots[a.node]: a.buffer})


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_eager_cached_decode_trace_preserves_taps(backend):
    if backend == "metal" and not METAL:
        pytest.skip("Metal device/runtime unavailable")
    model = _tiny_model()
    cache = StandardKVCache(2, 1, 4, 8, 32, dtype=dtypes.float32, backend=backend)
    prompt = [3, 7, 11, 2, 9, 4, 15, 6]
    with inference_mode():
        with trace(capture=["embed", "logits"]) as ctx:
            out = model(Tensor([prompt]), cache=cache, pos=0)
            out.realize(backend=backend)
    assert set(ctx.captured) == {"embed", "logits"}
    assert cache.seq_len == len(prompt)
    with trace(capture=["logits"]) as ref_ctx:
        with inference_mode():
            ref = model(Tensor([prompt]))
            ref.realize(backend="c")
    assert np.allclose(
        np.asarray(ctx.captured["logits"].tolist()),
        np.asarray(ref_ctx.captured["logits"].tolist()),
        rtol=1e-4,
        atol=1e-4,
    )
