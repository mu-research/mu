"""Tiny decoder-only transformer language model."""

from mu.nn.block import TransformerBlock
from mu.nn.embedding import Embedding
from mu.nn.linear import Linear
from mu.nn.module import Module
from mu.nn.norm import LayerNorm
from mu.nn.positional import PositionalEncoding
from mu.tensor import Tensor


class TransformerLM(Module):
    """Token embedding -> positional -> causal blocks -> norm -> LM head.

    A decoder-only LM over integer token ids `(batch, seq)`, returning
    next-token logits `(batch, seq, vocab)`. Causality comes from the mask
    passed to every block; see `MultiHeadAttention.forward`.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        heads: int = 4,
        d_ff: int = 512,
        blocks: int = 2,
        max_seq: int = 128,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"TransformerLM needs a positive vocab, got {vocab_size}")
        if blocks <= 0:
            raise ValueError(f"TransformerLM needs positive blocks, got {blocks}")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq = max_seq
        self.blocks_n = blocks
        self.embedding = Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(max_seq, d_model)
        for i in range(blocks):
            setattr(self, f"layer{i}", TransformerBlock(d_model, heads, d_ff))
        self.norm = LayerNorm(d_model)
        self.head = Linear(d_model, vocab_size)
        self._masks: dict[int, Tensor] = {}

    def forward(self, ids: Tensor) -> Tensor:
        """Next-token logits `(batch, seq, vocab)` for integer `ids`."""
        if not isinstance(ids, Tensor):
            raise TypeError(
                f"TransformerLM needs a Tensor of ids, got {type(ids).__name__}"
            )
        if ids.dtype.kind != "int":
            raise TypeError(f"TransformerLM needs integer ids, got {ids.dtype}")
        if len(ids.shape) != 2:
            raise ValueError(f"TransformerLM needs (batch, seq) ids, got {ids.shape}")
        s = ids.shape[1]
        if s > self.max_seq:
            raise ValueError(f"seq len {s} exceeds max_seq {self.max_seq}")
        x = self.pos(self.embedding(ids)).tap("embed")
        mask = self._mask(s)
        for i in range(self.blocks_n):
            x = getattr(self, f"layer{i}")(x, mask, prefix=f"block{i}")
        return self.head(self.norm(x)).tap("logits")

    def _mask(self, s: int) -> Tensor:
        if s not in self._masks:
            self._masks[s] = Tensor(
                [[0.0 if j <= i else float("-inf") for j in range(s)] for i in range(s)]
            )
        return self._masks[s]
