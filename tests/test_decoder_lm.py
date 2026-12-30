"""GQA, DecoderConfig/DecoderLM, and CompiledDecode integration."""

from __future__ import annotations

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
    GroupedQueryAttention,
    StandardKVCache,
)
from mu.scheduler import Scheduler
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


def _make_model(cfg: DecoderConfig, backend: str, seed: int) -> DecoderLM:
    random.seed(seed)
    return DecoderLM(cfg, backend=backend)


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
