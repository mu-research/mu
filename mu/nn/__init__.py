"""Minimal neural-network surface: modules, layers, losses, optimizers."""

from mu.nn.activation import GELU, SiLU, silu
from mu.nn.attention import GroupedQueryAttention, MultiHeadAttention
from mu.nn.decoder import DecoderConfig, DecoderLM
from mu.nn.embedding import Embedding
from mu.nn.block import TransformerBlock
from mu.nn.linear import Linear
from mu.nn.kv_cache import (
    KVCache,
    QuantizedKVCache,
    StandardKVCache,
    make_kv_cache,
)
from mu.nn.lm import TransformerLM
from mu.nn.loss import CrossEntropyLoss, MSELoss
from mu.nn.mlp import SwiGLU
from mu.nn.module import Module
from mu.nn.norm import LayerNorm, RMSNorm
from mu.nn.optim import SGD
from mu.nn.parameter import Parameter
from mu.nn.positional import PositionalEncoding
from mu.nn.quant import (
    QuantizedLinear,
    dequantize_affine_4bit,
    quantize_affine_4bit,
)
from mu.nn.rope import RoPE

__all__ = [
    "Module",
    "Linear",
    "LayerNorm",
    "RMSNorm",
    "GELU",
    "SiLU",
    "silu",
    "SwiGLU",
    "RoPE",
    "Embedding",
    "TransformerLM",
    "MultiHeadAttention",
    "GroupedQueryAttention",
    "DecoderConfig",
    "DecoderLM",
    "TransformerBlock",
    "MSELoss",
    "CrossEntropyLoss",
    "SGD",
    "Parameter",
    "PositionalEncoding",
    "KVCache",
    "StandardKVCache",
    "QuantizedKVCache",
    "make_kv_cache",
    "QuantizedLinear",
    "quantize_affine_4bit",
    "dequantize_affine_4bit",
]
