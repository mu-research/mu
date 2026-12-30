"""GQA, DecoderConfig/DecoderLM, and CompiledDecode integration."""

from __future__ import annotations

import functools
import math
import random

import numpy as np
import pytest

from mu import CompiledDecode, Tensor, inference_mode
from mu.backends.c import runtime as c_runtime
from mu.backends.metal import MetalBackend
from mu.device.metal import has_metal
from mu.dim import Var
from mu.dtype import dtypes
from mu.executor import Executor
from mu.llm import (
    decoder_config_from_hf,
    llama_3_2_1b_config,
    load_hf_decoder,
    qwen3_1_7b_config,
)
from mu.nn import (
    DecoderConfig,
    DecoderLM,
    Embedding,
    GroupedQueryAttention,
    Linear,
    QuantizedKVCache,
    QuantizedLinear,
    RMSNorm,
    StandardKVCache,
    SwiGLU,
    dequantize_affine_4bit,
    make_kv_cache,
)
from mu.scheduler import Scheduler
from mu.storage import View, materialize
from mu.stitch import Op, Stitch

METAL = has_metal()


def _skip_metal(backend: str) -> None:
    if backend == "metal" and not METAL:
        pytest.skip("Metal device/runtime unavailable")


def _tiny_config(*, qk_norm: bool, tie: bool = True) -> DecoderConfig:
    return DecoderConfig(
        vocab_size=64,
        d_model=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        d_ff=64,
        max_seq_len=32,
        norm_eps=1e-5,
        rope_theta=10000.0,
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=tie,
        qk_norm=qk_norm,
    )


def _make_model(
    cfg: DecoderConfig,
    backend: str,
    seed: int,
    *,
    dtype=dtypes.float32,
) -> DecoderLM:
    random.seed(seed)
    return DecoderLM(cfg, backend=backend, dtype=dtype)


def _logits_array(tensor: Tensor) -> np.ndarray:
    return np.asarray(tensor.buffer.to_list(), dtype=np.float32)


def test_decoder_config_factories_validation_and_from_hf():
    qwen = qwen3_1_7b_config()
    assert qwen.vocab_size == 151936
    assert qwen.d_model == 2048
    assert qwen.num_layers == 28
    assert qwen.num_heads == 16
    assert qwen.num_kv_heads == 8
    assert qwen.head_dim == 128
    assert qwen.d_ff == 6144
    assert qwen.max_seq_len == 40960
    assert qwen.norm_eps == 1e-6
    assert qwen.rope_theta == 1000000.0
    assert qwen.tie_word_embeddings is True
    assert qwen.qk_norm is True
    assert qwen.rope_scaling is None

    with pytest.raises(NotImplementedError, match="rope_scaling"):
        llama_3_2_1b_config()
    llama = llama_3_2_1b_config(allow_rope_scaling=True)
    assert llama.vocab_size == 128256
    assert llama.d_model == 2048
    assert llama.num_layers == 16
    assert llama.num_heads == 32
    assert llama.num_kv_heads == 8
    assert llama.head_dim == 64
    assert llama.d_ff == 8192
    assert llama.max_seq_len == 131072
    assert llama.norm_eps == 1e-5
    assert llama.rope_theta == 500000.0
    assert llama.qk_norm is False
    assert llama.tie_word_embeddings is True
    assert llama.rope_scaling["rope_type"] == "llama3"

    with pytest.raises(ValueError, match="attention_bias"):
        DecoderConfig(
            vocab_size=8,
            d_model=4,
            num_layers=1,
            num_heads=2,
            num_kv_heads=1,
            head_dim=2,
            d_ff=8,
            max_seq_len=8,
            norm_eps=1e-5,
            rope_theta=10000.0,
            attention_bias=True,
        )
    with pytest.raises(ValueError, match="mlp_bias"):
        DecoderConfig(
            vocab_size=8,
            d_model=4,
            num_layers=1,
            num_heads=2,
            num_kv_heads=1,
            head_dim=2,
            d_ff=8,
            max_seq_len=8,
            norm_eps=1e-5,
            rope_theta=10000.0,
            mlp_bias=True,
        )
    with pytest.raises(ValueError, match="divisible"):
        DecoderConfig(
            vocab_size=8,
            d_model=4,
            num_layers=1,
            num_heads=3,
            num_kv_heads=2,
            head_dim=2,
            d_ff=8,
            max_seq_len=8,
            norm_eps=1e-5,
            rope_theta=10000.0,
        )

    base = {
        "vocab_size": 16,
        "hidden_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 16,
        "max_position_embeddings": 8,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": False,
        "hidden_act": "silu",
    }
    cfg = decoder_config_from_hf(base, qk_norm=True)
    assert cfg.head_dim == 4
    assert cfg.qk_norm is True
    assert cfg.tie_word_embeddings is False
    bad_act = dict(base, hidden_act="gelu")
    with pytest.raises(ValueError, match="hidden_act"):
        decoder_config_from_hf(bad_act)
    scaled = dict(base, rope_scaling={"rope_type": "llama3"})
    with pytest.raises(NotImplementedError, match="rope_scaling"):
        decoder_config_from_hf(scaled)
    assert decoder_config_from_hf(scaled, allow_rope_scaling=True).rope_scaling == {
        "rope_type": "llama3"
    }
    with pytest.raises(ValueError, match="missing"):
        decoder_config_from_hf({"vocab_size": 8})


def test_decoder_lm_shared_rope_state_dict_and_tied_head():
    cfg = _tiny_config(qk_norm=True, tie=True)
    model = _make_model(cfg, "c", seed=3)
    assert model.vocab_size == cfg.vocab_size
    assert model.lm_head is None
    assert model.rope is model.layers[0].self_attn.rope
    assert model.rope is model.layers[1].self_attn.rope
    assert model.rope._tables[0] is model.layers[0].self_attn.rope._tables[0]
    names = [name for name, _ in model.named_tensors()]
    state = model.state_dict()
    assert names == list(state)
    assert names[0] == "embed_tokens.weight"
    assert names[-1] == "norm.weight"
    assert len(names) == len(model.parameters())
    assert not any("rope" in name or "mask" in name for name in names)
    assert "lm_head.weight" not in names
    assert "layers.0.self_attn.q_norm.weight" in names
    assert "layers.0.self_attn.k_norm.weight" in names
    assert state["embed_tokens.weight"] is model.embed_tokens.weight
    assert len(model.rope.parameters()) == 0

    untied_cfg = _tiny_config(qk_norm=False, tie=False)
    untied = _make_model(untied_cfg, "c", seed=4)
    unames = [name for name, _ in untied.named_tensors()]
    assert "lm_head.weight" in unames
    assert "layers.0.self_attn.q_norm.weight" not in unames
    assert untied.lm_head.weight.shape == (32, 64)
    assert untied.state_dict()["lm_head.weight"] is untied.lm_head.weight
    assert len(unames) == len(untied.parameters())


def test_gqa_mask_policy_and_validation():
    model = _make_model(_tiny_config(qk_norm=False), "c", seed=5)
    assert model._mask_for(1, 0) is None
    assert model._mask_for(1, 5) is None
    m0 = np.asarray(model._mask_for(2, 0).tolist(), dtype=np.float64)
    assert m0.shape == (1, 1, 1, 2, 2)
    assert m0[0, 0, 0, 0].tolist() == [0.0, float("-inf")]
    assert m0[0, 0, 0, 1].tolist() == [0.0, 0.0]
    mc = np.asarray(model._mask_for(2, 3).tolist(), dtype=np.float64)
    assert mc.shape == (1, 1, 1, 2, 5)
    assert mc[0, 0, 0, 0].tolist() == [0.0, 0.0, 0.0, 0.0, float("-inf")]
    assert mc[0, 0, 0, 1].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="symbolic"):
        model._mask_for(Var("T", lo=1, hi=4), 0)
    with pytest.raises(ValueError, match="symbolic"):
        model._mask_for(2, Var("pos", lo=0, hi=4))
    with pytest.raises(ValueError, match="divisible"):
        GroupedQueryAttention(8, 3, 2, 2)
    with pytest.raises(ValueError, match="positive"):
        GroupedQueryAttention(8, 2, 1, 0)
    attn = GroupedQueryAttention(8, 4, 2, 2)
    assert attn.q_norm is None and attn.k_norm is None
    attn_norm = GroupedQueryAttention(8, 4, 2, 2, qk_norm=True)
    assert attn_norm.q_norm is not None and attn_norm.k_norm is not None
    assert isinstance(attn_norm.q_norm, type(model.layers[0].input_layernorm))


def test_gqa_zero_copy_view_plan():
    cfg = _tiny_config(qk_norm=True)
    model = _make_model(cfg, "c", seed=6)
    cache = StandardKVCache(2, 1, 2, 8, 32, dtype=dtypes.float32, backend="c")
    cache.advance(4)
    pos = Var("pos", lo=1, hi=31)
    ids = Tensor.zeros((1, 1), dtype=dtypes.int32, backend="c")
    with inference_mode():
        logits = model(ids, cache=cache, pos=pos)
    stitch = Stitch(logits.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch, backend="c", allow_f32_reduction_accum=True)
    program = ex.capture(groups, sym_env={"pos": 4})
    expands = [
        n
        for n in stitch.topo_sort()
        if n.op is Op.EXPAND
        and len(n.shape) == 5
        and len(n.inputs[0].shape) == 5
        and n.inputs[0].shape[-1] == 8
    ]
    assert len(expands) == 4
    for node in expands:
        assert node not in program.plan.materialized
        assert program.plan.slot_of(node) in program.plan.state_slots
        (parent,) = node.inputs
        assert parent.op is Op.RESHAPE
        assert parent not in program.plan.materialized
        assert program.plan.slot_of(parent) == program.plan.slot_of(node)


@pytest.mark.parametrize("qk_norm", [False, True])
@pytest.mark.parametrize("backend", ["c", "metal"])
def test_decoder_lm_gqa_cached_decode_parity_and_metrics(qk_norm, backend):
    _skip_metal(backend)
    cfg = _tiny_config(qk_norm=qk_norm)
    prompt = [3, 7, 11, 2, 9, 4, 15, 6]
    steps = 8

    oracle = _make_model(cfg, "c", seed=17)
    with inference_mode():
        full = oracle(Tensor([prompt], dtype=dtypes.int32))
        full.realize(backend="c")
    prefill_logits = np.asarray(full.buffer.to_list(), dtype=np.float64).reshape(
        1, len(prompt), cfg.vocab_size
    )
    fed = []
    expected = []
    prefix = list(prompt)
    last = prefill_logits[0, -1, :]
    for _ in range(steps):
        token = int(np.argmax(last))
        fed.append(token)
        prefix.append(token)
        with inference_mode():
            out = oracle(Tensor([prefix], dtype=dtypes.int32))
            out.realize(backend="c")
        arr = np.asarray(out.buffer.to_list(), dtype=np.float64).reshape(
            1, len(prefix), cfg.vocab_size
        )
        last = arr[0, -1, :]
        expected.append(last.copy())

    model = _make_model(cfg, backend, seed=17)
    if backend == "metal":
        assert model.embed_tokens.weight.buffer.backend == "metal"
        assert model.layers[0].self_attn.q_proj.weight.buffer.backend == "metal"
        assert model.rope._tables[0].buffer.backend == "metal"
        assert model.rope._tables[1].buffer.backend == "metal"
    cache = StandardKVCache(
        cfg.num_layers,
        1,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.max_seq_len,
        dtype=dtypes.float32,
        backend=backend,
    )
    state_k = cache._states[0][0]
    assert state_k.shape == (1, cfg.num_kv_heads, cfg.max_seq_len, cfg.head_dim)
    if backend == "metal":
        assert state_k.buffer.backend == "metal"
    with inference_mode():
        pre = model(Tensor([prompt], dtype=dtypes.int32), cache=cache, pos=0)
        pre.realize(backend=backend)
    assert cache.seq_len == len(prompt)
    tol = 1e-3 if backend == "metal" else 1e-5
    pre_arr = np.asarray(pre.buffer.to_list(), dtype=np.float64).reshape(
        1, len(prompt), cfg.vocab_size
    )
    assert np.allclose(pre_arr, prefill_logits, rtol=tol, atol=tol)

    decode = CompiledDecode(model, cache, batch_size=1, backend=backend)
    if backend == "metal":
        runner = decode.program.runner
        compile_before = runner.backend.compile_count
        commits_before = runner.cmd_buffer_commits
        assert runner.staging_copies == 0
    else:
        compile_before = c_runtime._DEVICE.compiler.compile_count
    baseline_allocs = None
    for step in range(steps):
        if backend == "metal":
            commits = runner.cmd_buffer_commits
        with inference_mode():
            res = decode.step(Tensor([[fed[step]]], dtype=dtypes.int32))
        got = _logits_array(res).reshape(cfg.vocab_size).astype(np.float64)
        assert np.allclose(got, expected[step], rtol=tol, atol=tol)
        assert int(np.argmax(got)) == int(np.argmax(expected[step]))
        if backend == "metal":
            assert runner.backend.compile_count == compile_before
            assert runner.cmd_buffer_commits - commits == 1
            assert runner.staging_copies == 0
        else:
            assert c_runtime._DEVICE.compiler.compile_count == compile_before
        if baseline_allocs is None:
            baseline_allocs = decode.program.replay_allocs
        else:
            assert decode.program.replay_allocs == baseline_allocs
    if backend == "metal":
        assert runner.cmd_buffer_commits > commits_before


def test_gqa_cached_prefill_chunks_match_full_cpu():
    cfg = _tiny_config(qk_norm=True)
    model = _make_model(cfg, "c", seed=21)
    prompt = [3, 7, 11, 2, 9, 4, 15, 6]
    with inference_mode():
        full = model(Tensor([prompt], dtype=dtypes.int32))
        full.realize(backend="c")
    ref = np.asarray(full.buffer.to_list(), dtype=np.float64).reshape(1, 8, 64)
    cache = StandardKVCache(2, 1, 2, 8, 32, dtype=dtypes.float32, backend="c")
    with inference_mode():
        first = model(Tensor([prompt[:4]], dtype=dtypes.int32), cache=cache, pos=0)
        first.realize(backend="c")
        second = model(Tensor([prompt[4:]], dtype=dtypes.int32), cache=cache, pos=4)
        second.realize(backend="c")
    assert cache.seq_len == 8
    got_a = np.asarray(first.buffer.to_list(), dtype=np.float64).reshape(1, 4, 64)
    got_b = np.asarray(second.buffer.to_list(), dtype=np.float64).reshape(1, 4, 64)
    assert np.allclose(got_a, ref[:, :4], rtol=1e-5, atol=1e-5)
    assert np.allclose(got_b, ref[:, 4:], rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not METAL, reason="Metal device/runtime unavailable")
def test_gqa_rmsnorm_metal_eager_no_interpreter_fallback():
    cfg = DecoderConfig(
        vocab_size=32,
        d_model=16,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        head_dim=8,
        d_ff=32,
        max_seq_len=16,
        norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        qk_norm=True,
    )
    model = _make_model(cfg, "metal", seed=31)
    ids = Tensor([[1, 2, 3, 4]], dtype=dtypes.int32)
    with inference_mode():
        logits = model(ids)
    stitch = Stitch(logits.node)
    groups = Scheduler(stitch, backend="metal").schedule()
    ex = Executor(stitch, backend=MetalBackend(), allow_f32_reduction_accum=True)
    got = ex.run_candidates(groups, backend="metal")
    assert ex.interp_nodes == 0
    assert ex.metal_fallbacks == 0
    assert got.buffer.numel == 4 * 32


def test_load_hf_decoder_to_decoder_lm_logits_parity(tmp_path):
    from tests.test_safetensors import _checkpoint_entries, _make_file

    cfg = _tiny_config(qk_norm=True, tie=True)
    source = _make_model(cfg, "c", seed=41)
    path = tmp_path / "model.safetensors"
    _make_file(path, _checkpoint_entries(source, "F32"))
    target = _make_model(cfg, "c", seed=42)
    load_hf_decoder(target, path)
    metal_model = _make_model(cfg, "metal", seed=43) if METAL else None
    if metal_model is not None:
        load_hf_decoder(metal_model, path)
    ids = Tensor([[3, 7, 11]], dtype=dtypes.int32)
    with inference_mode():
        out_source = source(ids)
        out_source.realize(backend="c")
        out_target = target(ids)
        out_target.realize(backend="c")
        out_metal = None
        if metal_model is not None:
            out_metal = metal_model(ids)
            out_metal.realize(backend="metal")
    ref = np.asarray(out_source.buffer.to_list(), dtype=np.float64)
    got = np.asarray(out_target.buffer.to_list(), dtype=np.float64)
    assert np.allclose(got, ref, rtol=1e-5, atol=1e-5)
    if metal_model is not None:
        assert all(
            param.buffer.backend == "metal"
            for param in metal_model.state_dict().values()
        )
        assert out_metal is not None
        got_metal = np.asarray(out_metal.buffer.to_list(), dtype=np.float64)
        assert np.allclose(got_metal, ref, rtol=1e-3, atol=1e-3)


def test_decoder_lm_ids_validation():
    model = _make_model(_tiny_config(qk_norm=False), "c", seed=7)
    with pytest.raises(TypeError, match="int32"):
        model(Tensor([[1.0, 2.0]]))
    with pytest.raises(TypeError, match="int32"):
        model(Tensor([[1, 2]], dtype=dtypes.int64))
    with pytest.raises(ValueError, match=r"\(batch, seq\)"):
        model(Tensor([1, 2], dtype=dtypes.int32))


_HALF_DTYPES = (dtypes.float16, dtypes.bfloat16)


def _metal_supports_dtype(dtype) -> bool:
    if not METAL:
        return False
    if dtype is dtypes.bfloat16:
        return MetalBackend().supports_bfloat16
    return True


def _require_dtype_and_backend(backend, dtype) -> None:
    if backend != "metal":
        return
    if not METAL:
        pytest.skip("Metal device/runtime unavailable")
    if dtype is dtypes.bfloat16 and not MetalBackend().supports_bfloat16:
        pytest.skip("Metal bfloat16 unsupported on this host")


def test_module_dtype_validation_and_metadata():
    qk_cfg = _tiny_config(qk_norm=True)
    factories = {
        "Linear": lambda dtype: Linear(4, 3, dtype=dtype),
        "Embedding": lambda dtype: Embedding(4, 3, dtype=dtype),
        "RMSNorm": lambda dtype: RMSNorm(4, dtype=dtype),
        "SwiGLU": lambda dtype: SwiGLU(4, 6, dtype=dtype),
        "GroupedQueryAttention": lambda dtype: GroupedQueryAttention(
            8, 4, 2, 2, dtype=dtype
        ),
        "StandardKVCache": lambda dtype: StandardKVCache(1, 1, 1, 2, 4, dtype=dtype),
        "DecoderLM": lambda dtype: DecoderLM(qk_cfg, dtype=dtype),
    }
    for name, factory in factories.items():
        for bad, exc in (
            ("float16", TypeError),
            (None, TypeError),
            (dtypes.float64, ValueError),
            (dtypes.int32, ValueError),
            (dtypes.bool, ValueError),
        ):
            with pytest.raises(exc, match="dtype"):
                factory(bad)
        for dtype in (dtypes.float32, dtypes.float16, dtypes.bfloat16):
            obj = factory(dtype)
            assert obj.dtype is dtype, name
    cfg = _tiny_config(qk_norm=False)
    assert not hasattr(cfg, "dtype")
    for backend in ("c", "metal"):
        if backend == "metal" and not METAL:
            continue
        for dtype in (dtypes.float32, dtypes.float16, dtypes.bfloat16):
            if backend == "metal" and not _metal_supports_dtype(dtype):
                continue
            random.seed(3)
            emb = Embedding(4, 3, backend=backend, dtype=dtype)
            assert emb.weight.dtype is dtype
            assert emb.weight.buffer.backend == backend
            random.seed(4)
            swiglu = SwiGLU(4, 6, bias=True, backend=backend, dtype=dtype)
            for layer in (swiglu.gate_proj, swiglu.up_proj, swiglu.down_proj):
                assert layer.weight.dtype is dtype
                assert layer.weight.buffer.backend == backend
                assert layer.bias is not None and layer.bias.dtype is dtype
                assert layer.bias.buffer.backend == backend
            rms = RMSNorm(4, backend=backend, dtype=dtype)
            assert rms.weight.dtype is dtype
            assert rms.weight.buffer.backend == backend
            assert np.asarray(rms.weight.data, dtype=np.float64).tolist() == [1.0] * 4


def test_module_init_preserves_rng_order_and_dtype_rounding():
    for backend in ("c", "metal"):
        if backend == "metal" and not METAL:
            continue
        random.seed(123)
        scale = 0.5 / math.sqrt(4)
        expected_weight = [
            [random.gauss(0.0, 1.0) * scale for _ in range(3)] for _ in range(4)
        ]
        expected_bias = [0.0] * 3
        for dtype in (dtypes.float32, dtypes.float16, dtypes.bfloat16):
            if backend == "metal" and not _metal_supports_dtype(dtype):
                continue
            random.seed(123)
            layer = Linear(4, 3, backend=backend, dtype=dtype)
            want = Tensor(expected_weight, dtype=dtype)
            assert layer.weight.dtype is dtype
            assert layer.weight.buffer.backend == backend
            assert layer.weight.buffer.data == want.buffer.data
            assert layer.bias is not None
            assert layer.bias.dtype is dtype
            assert layer.bias.buffer.backend == backend
            assert np.asarray(layer.bias.data, dtype=np.float64).tolist() == (
                expected_bias
            )

        random.seed(456)
        expected_emb = [
            [random.gauss(0.0, 1.0) * 0.02 for _ in range(3)] for _ in range(5)
        ]
        for dtype in (dtypes.float32, dtypes.float16, dtypes.bfloat16):
            if backend == "metal" and not _metal_supports_dtype(dtype):
                continue
            random.seed(456)
            emb = Embedding(5, 3, backend=backend, dtype=dtype)
            want = Tensor(expected_emb, dtype=dtype)
            assert emb.weight.dtype is dtype
            assert emb.weight.buffer.backend == backend
            assert emb.weight.buffer.data == want.buffer.data


def test_kv_cache_half_state_bytes_and_mismatched_update_dtype():
    for dtype in _HALF_DTYPES:
        cache = StandardKVCache(2, 1, 2, 4, 8, dtype=dtype, backend="c")
        fp32 = StandardKVCache(2, 1, 2, 4, 8, dtype=dtypes.float32, backend="c")
        assert cache.dtype is dtype
        for (k, v), (k32, v32) in zip(cache._states, fp32._states):
            assert k.dtype is dtype and v.dtype is dtype
            assert k.buffer.nbytes * 2 == k32.buffer.nbytes
            assert v.buffer.nbytes * 2 == v32.buffer.nbytes
        k = Tensor.zeros((1, 2, 2, 4), dtype=dtype, backend="c")
        other = dtypes.bfloat16 if dtype is dtypes.float16 else dtypes.float16
        v_bad = Tensor.zeros((1, 2, 2, 4), dtype=other, backend="c")
        with pytest.raises(TypeError, match="dtype"):
            cache.update(0, k, v_bad)
        k_bad = Tensor.zeros((1, 2, 2, 4), dtype=other, backend="c")
        with pytest.raises(TypeError, match="dtype"):
            cache.update(0, k_bad, k_bad)


@pytest.mark.parametrize("dtype", _HALF_DTYPES, ids=["fp16", "bf16"])
@pytest.mark.parametrize("qk_norm", [False, True])
def test_decoder_lm_half_cached_decode_parity_and_metrics(dtype, qk_norm):
    cfg = _tiny_config(qk_norm=qk_norm)
    prompt = [3, 7, 11, 2, 9, 4, 15, 6]
    steps = 8
    oracle = _make_model(cfg, "c", seed=7)
    with inference_mode():
        full = oracle(Tensor([prompt], dtype=dtypes.int32))
        full.realize(backend="c")
    prefill_logits = np.asarray(full.buffer.to_list(), dtype=np.float64).reshape(
        1, len(prompt), cfg.vocab_size
    )
    fed = []
    expected = []
    margins = []
    prefix = list(prompt)
    last = prefill_logits[0, -1, :]
    for _ in range(steps):
        sorted_vals = np.sort(last)
        margins.append(float(sorted_vals[-1] - sorted_vals[-2]))
        token = int(np.argmax(last))
        fed.append(token)
        prefix.append(token)
        with inference_mode():
            out = oracle(Tensor([prefix], dtype=dtypes.int32))
            out.realize(backend="c")
        arr = np.asarray(out.buffer.to_list(), dtype=np.float64).reshape(
            1, len(prefix), cfg.vocab_size
        )
        last = arr[0, -1, :]
        expected.append(last.copy())
    assert min(margins) > 1e-2

    rtol, atol = (1e-2, 1e-2) if dtype is dtypes.float16 else (5e-2, 5e-2)
    for backend in ("c", "metal"):
        if backend == "metal" and not _metal_supports_dtype(dtype):
            continue
        model = _make_model(cfg, backend, seed=7, dtype=dtype)
        assert model.dtype is dtype
        assert all(p.dtype is dtype for p in model.state_dict().values())
        if backend == "metal":
            assert all(p.buffer.backend == "metal" for p in model.state_dict().values())
        assert model.rope._tables[0].dtype is dtypes.float32
        assert model.rope._tables[1].dtype is dtypes.float32
        state_names = {name for name, _ in model.named_tensors()}
        assert not any("rope" in name or "mask" in name for name in state_names)
        cache = StandardKVCache(
            cfg.num_layers,
            1,
            cfg.num_kv_heads,
            cfg.head_dim,
            cfg.max_seq_len,
            dtype=dtype,
            backend=backend,
        )
        assert cache.dtype is dtype
        state_k = cache._states[0][0]
        expected_bytes = 1 * cfg.num_kv_heads * cfg.max_seq_len * cfg.head_dim * 2
        assert state_k.buffer.nbytes == expected_bytes
        if backend == "metal":
            assert state_k.buffer.backend == "metal"

        with inference_mode():
            pre = model(Tensor([prompt], dtype=dtypes.int32), cache=cache, pos=0)
        assert pre.dtype is dtype
        stitch = Stitch(pre.node)
        groups = Scheduler(stitch, backend=backend).schedule()
        ex = Executor(
            stitch,
            backend=MetalBackend() if backend == "metal" else "c",
            allow_f32_reduction_accum=True,
        )
        got_pre = ex.run_candidates(groups, backend=backend)
        assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0
        pre_vals = (
            materialize(got_pre.buffer)
            if isinstance(got_pre.buffer, View)
            else got_pre.buffer.to_list()
        )
        pre_arr = np.asarray(pre_vals, dtype=np.float64).reshape(
            1, len(prompt), cfg.vocab_size
        )
        assert np.allclose(pre_arr, prefill_logits, rtol=rtol, atol=atol)
        assert cache.seq_len == len(prompt)

        decode = CompiledDecode(model, cache, batch_size=1, backend=backend)
        if backend == "metal":
            runner = decode.program.runner
            compile_before = runner.backend.compile_count
            commits_before = runner.cmd_buffer_commits
            assert runner.staging_copies == 0
        else:
            compile_before = c_runtime._DEVICE.compiler.compile_count
        baseline_allocs = None
        for step, token in enumerate(fed):
            if backend == "metal":
                commits = runner.cmd_buffer_commits
            with inference_mode():
                res = decode.step(Tensor([[token]], dtype=dtypes.int32))
            assert res.dtype is dtype
            assert res.buffer.nbytes == cfg.vocab_size * 2
            got = np.asarray(res.buffer.to_list(), dtype=np.float64).reshape(
                cfg.vocab_size
            )
            assert np.allclose(got, expected[step], rtol=rtol, atol=atol)
            assert int(np.argmax(got)) == int(np.argmax(expected[step]))
            if backend == "metal":
                assert runner.backend.compile_count == compile_before
                assert runner.cmd_buffer_commits - commits == 1
                assert runner.staging_copies == 0
            else:
                assert c_runtime._DEVICE.compiler.compile_count == compile_before
            if baseline_allocs is None:
                baseline_allocs = decode.program.replay_allocs
            else:
                assert decode.program.replay_allocs == baseline_allocs
        if backend == "metal":
            assert runner.cmd_buffer_commits > commits_before


def _quant_config(*, tie: bool = True) -> DecoderConfig:
    return DecoderConfig(
        vocab_size=64,
        d_model=128,
        num_layers=2,
        num_heads=2,
        num_kv_heads=2,
        head_dim=64,
        d_ff=128,
        max_seq_len=32,
        norm_eps=1e-5,
        rope_theta=10000.0,
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=tie,
        qk_norm=False,
    )


_QUANT_PROJECTIONS = (
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("mlp", "down_proj"),
)
_QUANT_PROMPT = [3, 7, 11, 2, 9, 4, 15, 6]
_QUANT_FED = [2, 5, 9, 4, 1, 7, 3, 6]


def _projection(model: DecoderLM, layer: int, owner: str, name: str):
    block = model.layers[layer]
    return getattr(getattr(block, owner), name)


@functools.lru_cache(maxsize=None)
def _quant_source(dtype) -> DecoderLM:
    random.seed(17)
    return DecoderLM(_quant_config(), backend="c", dtype=dtype)


@functools.lru_cache(maxsize=None)
def _quantized_template(dtype) -> DecoderLM:
    source = _quant_source(dtype)
    template = DecoderLM(_quant_config(), backend="c", dtype=dtype, quant_group_size=64)
    template.embed_tokens.weight.copy_(source.embed_tokens.weight)
    template.norm.weight.copy_(source.norm.weight)
    for i, (block_t, block_s) in enumerate(zip(template.layers, source.layers)):
        block_t.input_layernorm.weight.copy_(block_s.input_layernorm.weight)
        block_t.post_attention_layernorm.weight.copy_(
            block_s.post_attention_layernorm.weight
        )
        for owner, name in _QUANT_PROJECTIONS:
            linear = _projection(source, i, owner, name)
            quantized = QuantizedLinear.from_linear(linear, group_size=64)
            target = _projection(template, i, owner, name)
            target.weight.copy_(quantized.weight)
            target.scales.copy_(quantized.scales)
            target.biases.copy_(quantized.biases)
    return template


@functools.lru_cache(maxsize=None)
def _dequant_oracle_template(dtype) -> DecoderLM:
    source = _quant_source(dtype)
    oracle = DecoderLM(_quant_config(), backend="c", dtype=dtype)
    oracle.embed_tokens.weight.copy_(source.embed_tokens.weight)
    oracle.norm.weight.copy_(source.norm.weight)
    for i, (block_o, block_s) in enumerate(zip(oracle.layers, source.layers)):
        block_o.input_layernorm.weight.copy_(block_s.input_layernorm.weight)
        block_o.post_attention_layernorm.weight.copy_(
            block_s.post_attention_layernorm.weight
        )
        for owner, name in _QUANT_PROJECTIONS:
            linear = _projection(source, i, owner, name)
            quantized = QuantizedLinear.from_linear(linear, group_size=64)
            deq = dequantize_affine_4bit(
                quantized.weight,
                quantized.scales,
                quantized.biases,
                group_size=64,
            )
            deq_weight = Tensor(
                np.asarray(deq.tolist(), dtype=np.float32).T.tolist(),
                dtype=dtype,
            )
            _projection(oracle, i, owner, name).weight.copy_(deq_weight)
    return oracle


def _make_quantized_model(dtype, backend: str) -> DecoderLM:
    model = DecoderLM(
        _quant_config(), backend=backend, dtype=dtype, quant_group_size=64
    )
    template = _quantized_template(dtype)
    for name, param in model.state_dict().items():
        param.copy_(template.state_dict()[name])
    return model


@functools.lru_cache(maxsize=None)
def _quantized_oracle_logits(dtype):
    cfg = _quant_config()
    oracle = _dequant_oracle_template(dtype)
    cache = StandardKVCache(
        cfg.num_layers,
        1,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.max_seq_len,
        dtype=dtype,
        backend="c",
    )
    with inference_mode():
        pre = oracle(Tensor([_QUANT_PROMPT], dtype=dtypes.int32), cache=cache, pos=0)
        pre.realize(backend="c")
    pre_ref = np.asarray(pre.buffer.to_list(), dtype=np.float32).reshape(
        1, len(_QUANT_PROMPT), cfg.vocab_size
    )
    decode = CompiledDecode(oracle, cache, batch_size=1, backend="c")
    step_refs = []
    for token in _QUANT_FED:
        with inference_mode():
            res = decode.step(Tensor([[token]], dtype=dtypes.int32))
        step_refs.append(
            np.asarray(res.buffer.to_list(), dtype=np.float32)
            .reshape(cfg.vocab_size)
            .copy()
        )
    return pre_ref.copy(), tuple(step_refs)


@pytest.mark.parametrize(
    "dtype",
    [dtypes.float32, dtypes.float16, dtypes.bfloat16],
    ids=["fp32", "fp16", "bf16"],
)
def test_decoder_lm_quant_group_size_threading_and_state_dict(dtype):
    cfg = _quant_config()
    default = DecoderLM(cfg, backend="c", dtype=dtype)
    assert default.quant_group_size is None
    for block in default.layers:
        for owner, name in _QUANT_PROJECTIONS:
            projection = getattr(getattr(block, owner), name)
            assert isinstance(projection, Linear)
            assert not isinstance(projection, QuantizedLinear)

    model = DecoderLM(cfg, backend="c", dtype=dtype, quant_group_size=64)
    assert model.quant_group_size == 64
    with pytest.raises(AttributeError):
        model.quant_group_size = 32  # type: ignore[misc]
    for block in model.layers:
        for owner, name in _QUANT_PROJECTIONS:
            projection = getattr(getattr(block, owner), name)
            assert isinstance(projection, QuantizedLinear)
            assert projection.group_size == 64 and projection.dtype is dtype
            assert projection.weight.dtype is dtypes.uint32
            assert projection.scales.dtype is dtype and projection.biases.dtype is dtype
            assert projection.weight.buffer.backend == "c"
    assert isinstance(model.embed_tokens, Embedding)
    assert model.lm_head is None
    unquantized_tied = model.embed_tokens.weight.dtype is dtype

    untied_cfg = _quant_config(tie=False)
    untied = DecoderLM(untied_cfg, backend="c", dtype=dtype, quant_group_size=64)
    assert isinstance(untied.lm_head, Linear)
    assert not isinstance(untied.lm_head, QuantizedLinear)
    assert untied.lm_head.weight.dtype is dtype

    names = [name for name, _ in model.named_tensors()]
    state = model.state_dict()
    assert names == list(state)
    assert len(names) == len(model.parameters())
    for i in range(cfg.num_layers):
        for owner, name in _QUANT_PROJECTIONS:
            prefix = f"layers.{i}.{owner}.{name}"
            for suffix in ("weight", "scales", "biases"):
                assert f"{prefix}.{suffix}" in state
            projection = getattr(getattr(model.layers[i], owner), name)
            in_features = projection.in_features
            out_features = projection.out_features
            assert projection.weight.shape == (out_features, in_features // 8)
            assert projection.scales.shape == (out_features, in_features // 64)
            assert projection.biases.shape == (out_features, in_features // 64)
            assert state[f"{prefix}.scales"] is projection.scales
            assert state[f"{prefix}.biases"] is projection.biases
    assert "layers.0.self_attn.q_proj.weight" in state
    assert "layers.0.mlp.down_proj.biases" in state
    assert not any("rope" in name or "mask" in name for name in names)
    assert unquantized_tied

    for bad in (0, 16, 256, True, 1.5, "64"):
        with pytest.raises(ValueError):
            DecoderLM(cfg, backend="c", dtype=dtype, quant_group_size=bad)


@pytest.mark.parametrize(
    "dtype", [dtypes.float16, dtypes.bfloat16], ids=["fp16", "bf16"]
)
@pytest.mark.parametrize("backend", ["c", "metal"])
def test_decoder_lm_quantized_compiled_decode_parity_and_metrics(dtype, backend):
    _require_dtype_and_backend(backend, dtype)
    cfg = _quant_config()
    pre_ref, step_refs = _quantized_oracle_logits(dtype)
    model = _make_quantized_model(dtype, backend)
    assert model.dtype is dtype and model.quant_group_size == 64
    cache = make_kv_cache(
        "q8",
        num_layers=cfg.num_layers,
        batch_size=1,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        max_seq_len=cfg.max_seq_len,
        group_size=64,
        dtype=dtype,
        backend=backend,
    )
    assert isinstance(cache, QuantizedKVCache)
    standard = StandardKVCache(
        cfg.num_layers,
        1,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.max_seq_len,
        dtype=dtype,
        backend=backend,
    )
    expected_bytes = (
        standard.state_nbytes * (1 + 2 * dtype.itemsize / 64) / dtype.itemsize
    )
    assert cache.state_nbytes == expected_bytes
    if dtype is dtypes.float16 or dtype is dtypes.bfloat16:
        assert cache.state_nbytes == standard.state_nbytes * 0.53125
    assert cache.k_q[0].shape == (1, 2, 32, 1, 64)
    assert cache.k_scales[0].shape == (1, 2, 32, 1)
    assert cache.k_q[0].buffer.backend == backend

    rtol, atol = (1e-2, 1e-2) if dtype is dtypes.float16 else (5e-2, 5e-2)
    with inference_mode():
        pre = model(Tensor([_QUANT_PROMPT], dtype=dtypes.int32), cache=cache, pos=0)
    stitch = Stitch(pre.node)
    groups = Scheduler(stitch, backend=backend).schedule()
    ex = Executor(
        stitch,
        backend=MetalBackend() if backend == "metal" else "c",
        allow_f32_reduction_accum=True,
    )
    got_pre = ex.run_candidates(groups, backend=backend)
    assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0
    pre_vals = (
        materialize(got_pre.buffer)
        if isinstance(got_pre.buffer, View)
        else got_pre.buffer.to_list()
    )
    pre_arr = np.asarray(pre_vals, dtype=np.float32).reshape(
        1, len(_QUANT_PROMPT), cfg.vocab_size
    )
    assert np.allclose(pre_arr, pre_ref, rtol=rtol, atol=atol)
    assert cache.seq_len == len(_QUANT_PROMPT)

    decode = CompiledDecode(model, cache, batch_size=1, backend=backend)
    if backend == "metal":
        runner = decode.program.runner
        compile_before = runner.backend.compile_count
        commits_before = runner.cmd_buffer_commits
        assert runner.staging_copies == 0
    else:
        compile_before = c_runtime._DEVICE.compiler.compile_count
    baseline_allocs = None
    for step, token in enumerate(_QUANT_FED):
        if backend == "metal":
            commits = runner.cmd_buffer_commits
        with inference_mode():
            res = decode.step(Tensor([[token]], dtype=dtypes.int32))
        assert res.dtype is dtype
        assert res.buffer.nbytes == cfg.vocab_size * dtype.itemsize
        got = np.asarray(res.buffer.to_list(), dtype=np.float32).reshape(cfg.vocab_size)
        assert np.allclose(got, step_refs[step], rtol=rtol, atol=atol)
        if backend == "metal":
            assert runner.backend.compile_count == compile_before
            assert runner.cmd_buffer_commits - commits == 1
            assert runner.staging_copies == 0
        else:
            assert c_runtime._DEVICE.compiler.compile_count == compile_before
        if baseline_allocs is None:
            baseline_allocs = decode.program.replay_allocs
        else:
            assert decode.program.replay_allocs == baseline_allocs
    if backend == "metal":
        assert runner.cmd_buffer_commits > commits_before
