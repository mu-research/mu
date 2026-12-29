"""Config-driven dense decoder-only LM for open-weight Llama/Qwen3 layouts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from mu.nn.attention import GroupedQueryAttention
from mu.nn.embedding import Embedding
from mu.nn.linear import Linear
from mu.nn.mlp import SwiGLU
from mu.nn.module import Module
from mu.nn.norm import RMSNorm
from mu.nn.rope import RoPE
from mu.tensor import Tensor

__all__ = ["DecoderConfig", "DecoderLM"]


def _positive_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"DecoderConfig {name} must be a positive int, got {value!r}")


def _positive_float(name: str, value: Any) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            f"DecoderConfig {name} must be positive and finite, got {value!r}"
        )


@dataclass(frozen=True)
class DecoderConfig:
    """Dense decoder-only LM hyperparameters with verified HF field names."""

    vocab_size: int
    d_model: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    d_ff: int
    max_seq_len: int
    norm_eps: float
    rope_theta: float
    attention_bias: bool = False
    mlp_bias: bool = False
    tie_word_embeddings: bool = True
    qk_norm: bool = False
    rope_scaling: dict | None = None
    allow_rope_scaling: bool = False

    def __post_init__(self) -> None:
        for name in (
            "vocab_size",
            "d_model",
            "num_layers",
            "num_heads",
            "num_kv_heads",
            "head_dim",
            "d_ff",
            "max_seq_len",
        ):
            _positive_int(name, getattr(self, name))
        if self.num_kv_heads > self.num_heads or self.num_heads % self.num_kv_heads:
            raise ValueError(
                f"num_heads {self.num_heads} must be divisible by num_kv_heads "
                f"{self.num_kv_heads} and >= it"
            )
        _positive_float("norm_eps", self.norm_eps)
        _positive_float("rope_theta", self.rope_theta)
        if self.attention_bias is not False:
            raise ValueError("attention_bias must be False in Stage 4b-1")
        if self.mlp_bias is not False:
            raise ValueError("mlp_bias must be False in Stage 4b-1")
        if not isinstance(self.tie_word_embeddings, bool):
            raise TypeError("tie_word_embeddings must be a bool")
        if not isinstance(self.qk_norm, bool):
            raise TypeError("qk_norm must be a bool")
        if not isinstance(self.allow_rope_scaling, bool):
            raise TypeError("allow_rope_scaling must be a bool")
        if self.rope_scaling is not None:
            if not isinstance(self.rope_scaling, Mapping):
                raise ValueError("rope_scaling must be a mapping or None")
            if not self.allow_rope_scaling:
                raise NotImplementedError(
                    "rope_scaling is not implemented in Stage 4b-1; "
                    "pass allow_rope_scaling=True to explicitly opt into "
                    "unscaled standard RoPE"
                )

    @classmethod
    def from_hf(
        cls,
        data: Mapping[str, Any],
        *,
        qk_norm: bool = False,
        allow_rope_scaling: bool = False,
    ) -> "DecoderConfig":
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
        return cls(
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

    @classmethod
    def qwen3_1_7b(cls) -> "DecoderConfig":
        """Verified Qwen/Qwen3-1.7B config (Qwen3-1.7B revision 70d244cc)."""
        return cls(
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

    @classmethod
    def llama_3_2_1b(cls, *, allow_rope_scaling: bool = False) -> "DecoderConfig":
        """Verified Llama-3.2-1B config (unsloth mirror revision 9535bd9b)."""
        return cls(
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


class _DecoderBlock(Module):
    def __init__(self, config: DecoderConfig, rope: RoPE, *, backend: str) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(
            config.d_model, eps=config.norm_eps, backend=backend
        )
        self.self_attn = GroupedQueryAttention(
            config.d_model,
            config.num_heads,
            config.num_kv_heads,
            config.head_dim,
            config.norm_eps,
            qk_norm=config.qk_norm,
            rope=rope,
            attention_bias=config.attention_bias,
            backend=backend,
        )
        self.post_attention_layernorm = RMSNorm(
            config.d_model, eps=config.norm_eps, backend=backend
        )
        self.mlp = SwiGLU(
            config.d_model,
            config.d_ff,
            bias=config.mlp_bias,
            backend=backend,
        )

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        *,
        prefix: str = "block",
        cache=None,
        layer_idx=None,
        pos=None,
    ) -> Tensor:
        x = x.tap(f"{prefix}.resid_pre")
        h = x + self.self_attn(
            self.input_layernorm(x),
            mask,
            prefix=f"{prefix}.attn",
            cache=cache,
            layer_idx=layer_idx,
            pos=pos,
        )
        mlp_in = self.post_attention_layernorm(h).tap(f"{prefix}.mlp.in")
        mlp_out = self.mlp(mlp_in).tap(f"{prefix}.mlp.out")
        return (h + mlp_out).tap(f"{prefix}.resid_post")


class DecoderLM(Module):
    """Dense decoder-only LM matching Llama/Qwen3 weight names and layouts."""

    def __init__(self, config: DecoderConfig, *, backend: str = "c") -> None:
        super().__init__()
        if not isinstance(config, DecoderConfig):
            raise TypeError(
                f"DecoderLM needs a DecoderConfig, got {type(config).__name__}"
            )
        self.config = config
        self.vocab_size = config.vocab_size
        self.max_seq_len = config.max_seq_len
        self.backend = backend
        self.embed_tokens = Embedding(
            config.vocab_size, config.d_model, backend=backend
        )
        self.rope = RoPE(
            config.head_dim,
            config.max_seq_len,
            config.rope_theta,
            backend=backend,
        )
        self.layers: list[_DecoderBlock] = []
        for i in range(config.num_layers):
            block = _DecoderBlock(config, self.rope, backend=backend)
            self.layers.append(block)
            self._modules[f"layers.{i}"] = block
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps, backend=backend)
        self.lm_head: Linear | None
        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = Linear(
                config.d_model, config.vocab_size, bias=False, backend=backend
            )
        self._masks: dict[tuple[int, int], Tensor] = {}

    def _state_items(self) -> list[tuple[str, Tensor]]:
        items: list[tuple[str, Tensor]] = [
            ("embed_tokens.weight", self.embed_tokens.weight)
        ]
        for i, block in enumerate(self.layers):
            p = f"layers.{i}"
            attn = block.self_attn
            items.extend(
                [
                    (f"{p}.input_layernorm.weight", block.input_layernorm.weight),
                    (f"{p}.self_attn.q_proj.weight", attn.q_proj.weight),
                    (f"{p}.self_attn.k_proj.weight", attn.k_proj.weight),
                    (f"{p}.self_attn.v_proj.weight", attn.v_proj.weight),
                    (f"{p}.self_attn.o_proj.weight", attn.o_proj.weight),
                ]
            )
            if self.config.qk_norm:
                assert attn.q_norm is not None and attn.k_norm is not None
                items.extend(
                    [
                        (f"{p}.self_attn.q_norm.weight", attn.q_norm.weight),
                        (f"{p}.self_attn.k_norm.weight", attn.k_norm.weight),
                    ]
                )
            items.extend(
                [
                    (
                        f"{p}.post_attention_layernorm.weight",
                        block.post_attention_layernorm.weight,
                    ),
                    (f"{p}.mlp.gate_proj.weight", block.mlp.gate_proj.weight),
                    (f"{p}.mlp.up_proj.weight", block.mlp.up_proj.weight),
                    (f"{p}.mlp.down_proj.weight", block.mlp.down_proj.weight),
                ]
            )
        items.append(("norm.weight", self.norm.weight))
        if self.lm_head is not None:
            items.append(("lm_head.weight", self.lm_head.weight))
        return items

    def named_tensors(self) -> list[tuple[str, Tensor]]:
        """Canonical model weight names -> live Parameter Tensors."""
        return self._state_items()

    def state_dict(self) -> dict[str, Tensor]:
        """Canonical model weight names -> live Parameter Tensors."""
        return dict(self._state_items())

    def _mask_for(self, s, start) -> Tensor | None:
        if isinstance(s, int) and s == 1:
            return None
        if not isinstance(s, int) or not isinstance(start, int):
            raise ValueError("symbolic T > 1 causal masks are not supported")
        key = (s, start)
        mask = self._masks.get(key)
        if mask is None:
            width = start + s
            rows = [
                [0.0 if j <= start + i else float("-inf") for j in range(width)]
                for i in range(s)
            ]
            mask = Tensor([[[rows]]])
            self._masks[key] = mask
        return mask

    def forward(self, ids: Tensor, *, cache=None, pos=None) -> Tensor:
        """Next-token logits `(B, T, vocab_size)` for int32 ids `(B, T)`."""
        if not isinstance(ids, Tensor):
            raise TypeError(
                f"DecoderLM needs a Tensor of ids, got {type(ids).__name__}"
            )
        if ids.dtype.kind != "int" or ids.dtype.bits != 32:
            raise TypeError(f"DecoderLM needs int32 ids, got {ids.dtype}")
        if len(ids.shape) != 2:
            raise ValueError(f"DecoderLM needs (batch, seq) ids, got {ids.shape}")
        s = ids.shape[1]
        b = ids.shape[0]
        if cache is None:
            start_pos = 0 if pos is None else pos
        else:
            start_pos = cache.seq_len if pos is None else pos
        if isinstance(s, int) and isinstance(start_pos, int):
            if s > self.max_seq_len:
                raise ValueError(f"seq len {s} exceeds max_seq_len {self.max_seq_len}")
            if start_pos + s > self.max_seq_len:
                raise ValueError(
                    f"seq len {s} at pos {start_pos} exceeds max_seq_len {self.max_seq_len}"
                )
        x = self.embed_tokens(ids).tap("embed")
        mask = self._mask_for(s, start_pos)
        for i, block in enumerate(self.layers):
            x = block(
                x,
                mask,
                prefix=f"block{i}",
                cache=cache,
                layer_idx=i,
                pos=start_pos,
            )
        x = self.norm(x)
        x2 = x.reshape(b * s, self.config.d_model)
        if self.lm_head is None:
            w2 = self.embed_tokens.weight.permute(1, 0)
        else:
            w2 = self.lm_head.weight
        logits = x2.matmul(w2).reshape(b, s, self.vocab_size).tap("logits")
        if cache is not None and isinstance(s, int) and isinstance(start_pos, int):
            cache.advance(s)
        return logits
