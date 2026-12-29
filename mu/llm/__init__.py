"""Hugging Face-facing layer: config mapping and safetensors model loading."""

from mu.llm.config import (
    decoder_config_from_hf,
    llama_3_2_1b_config,
    qwen3_1_7b_config,
)
from mu.llm.hf_map import load_hf_decoder

__all__ = [
    "decoder_config_from_hf",
    "llama_3_2_1b_config",
    "load_hf_decoder",
    "qwen3_1_7b_config",
]
