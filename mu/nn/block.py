"""Pre-norm transformer encoder block (t1's composition)."""

from mu.nn.activation import GELU
from mu.nn.attention import MultiHeadAttention
from mu.nn.linear import Linear
from mu.nn.module import Module
from mu.nn.norm import LayerNorm
from mu.tensor import Tensor


class TransformerBlock(Module):
    """`h = x + attn(norm1(x))`, then `h = h + ff2(gelu(ff1(norm2(h))))`."""

    def __init__(self, d_model: int, heads: int, d_ff: int) -> None:
        super().__init__()
        if d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {d_ff}")
        self.norm1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, heads)
        self.norm2 = LayerNorm(d_model)
        self.ff1 = Linear(d_model, d_ff)
        self.act = GELU()
        self.ff2 = Linear(d_ff, d_model)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """Pre-norm transformer block with residual (batch, seq, d).

        `mask`, when given, is passed to attention (see
        `MultiHeadAttention.forward`); `None` keeps the unmasked path.
        """
        if len(x.shape) != 3:
            raise ValueError(f"TransformerBlock needs (batch, seq, d), got {x.shape}")
        h = x + self.attn(self.norm1(x), mask)
        return h + self.ff2(self.act(self.ff1(self.norm2(h))))
