"""Hugging Face config mapping and verified dense decoder presets."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mu.nn.decoder import DecoderConfig

__all__ = [
    "decoder_config_from_hf",
    "llama_3_2_1b_config",
    "qwen3_1_7b_config",
]


def decoder_config_from_hf(
    data: Mapping[str, Any],
    *,
    qk_norm: bool = False,
    allow_rope_scaling: bool = False,
) -> DecoderConfig:
    """Map a Hugging Face `config.json` mapping into a `DecoderConfig`."""
    if not isinstance(data, Mapping):
        raise TypeError(f"from_hf needs a mapping, got {type(data).__name__}")
    required = (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "intermediate_size",
        "max_position_embeddings",
        "rms_norm_eps",
        "rope_theta",
    )
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"HF config missing keys: {missing}")
    d_model = data["hidden_size"]
    num_heads = data["num_attention_heads"]
    head_dim = data.get("head_dim")
    if head_dim is None:
        if (
            isinstance(d_model, bool)
            or not isinstance(d_model, int)
            or isinstance(num_heads, bool)
            or not isinstance(num_heads, int)
            or num_heads <= 0
        ):
            raise ValueError("cannot derive head_dim without valid sizes")
        head_dim = d_model // num_heads
    hidden_act = data.get("hidden_act", "silu")
    if hidden_act != "silu":
        raise ValueError(f"unsupported hidden_act {hidden_act!r}; need 'silu'")
    return DecoderConfig(
        vocab_size=data["vocab_size"],
        d_model=d_model,
        num_layers=data["num_hidden_layers"],
        num_heads=num_heads,
        num_kv_heads=data["num_key_value_heads"],
        head_dim=head_dim,
        d_ff=data["intermediate_size"],
        max_seq_len=data["max_position_embeddings"],
        norm_eps=data["rms_norm_eps"],
        rope_theta=data["rope_theta"],
        attention_bias=data.get("attention_bias", False),
        mlp_bias=data.get("mlp_bias", False),
        tie_word_embeddings=data.get("tie_word_embeddings", True),
        qk_norm=qk_norm,
        rope_scaling=data.get("rope_scaling"),
        allow_rope_scaling=allow_rope_scaling,
    )


def qwen3_1_7b_config() -> DecoderConfig:
    """Verified Qwen/Qwen3-1.7B config (Qwen3-1.7B revision 70d244cc)."""
    return DecoderConfig(
        vocab_size=151936,
        d_model=2048,
        num_layers=28,
        num_heads=16,
        num_kv_heads=8,
        head_dim=128,
        d_ff=6144,
        max_seq_len=40960,
        norm_eps=1e-6,
        rope_theta=1000000.0,
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=True,
        qk_norm=True,
        rope_scaling=None,
    )


def llama_3_2_1b_config(*, allow_rope_scaling: bool = False) -> DecoderConfig:
    """Verified Llama-3.2-1B config (unsloth mirror revision 9535bd9b)."""
    return DecoderConfig(
        vocab_size=128256,
        d_model=2048,
        num_layers=16,
        num_heads=32,
        num_kv_heads=8,
        head_dim=64,
        d_ff=8192,
        max_seq_len=131072,
        norm_eps=1e-5,
        rope_theta=500000.0,
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=True,
        qk_norm=False,
        rope_scaling={
            "rope_type": "llama3",
            "factor": 32.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
        },
        allow_rope_scaling=allow_rope_scaling,
    )
