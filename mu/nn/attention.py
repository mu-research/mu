"""Multi-head self-attention over `(batch, seq, d_model)` inputs.

Built on the batched matmul: scores and outputs are one compiled launch each
per matmul instead of broadcast products that materialize `(B, H, S, S, Dh)`.
The optional additive mask and softmax are composed from existing ops; the
scheduler may fuse the whole chain into one attention region.
"""

import math

from mu.nn.linear import Linear
from mu.nn.module import Module
from mu.tensor import Tensor


class MultiHeadAttention(Module):
    """Self-attention over `(batch, seq, d_model)` with `heads` heads."""

    def __init__(self, d_model: int, heads: int) -> None:
        super().__init__()
        if d_model <= 0 or heads <= 0:
            raise ValueError(
                f"MultiHeadAttention needs positive sizes, got {(d_model, heads)}"
            )
        if d_model % heads:
            raise ValueError(f"d_model {d_model} is not divisible by heads {heads}")
        self.d_model = d_model
        self.heads = heads
        self.d_head = d_model // heads
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.out_proj = Linear(d_model, d_model)

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        *,
        prefix: str = "attn",
        cache=None,
        layer_idx=None,
        pos=None,
    ) -> Tensor:
        """Self-attention over (batch, seq, d_model), plus an optional mask.

        `mask`, when given, is added to the scores before softmax; it must
        broadcast to the score shape. An upper-triangular `-inf` mask makes
        this causal. `prefix` names trace taps.
        """
        if len(x.shape) != 3:
            raise ValueError(
                f"MultiHeadAttention needs (batch, seq, d_model), got {x.shape}"
            )
        b, s, d = x.shape
        if d != self.d_model:
            raise ValueError(
                f"MultiHeadAttention expected d_model {self.d_model}, got {d}"
            )
        h, dh = self.heads, self.d_head
        q = _heads(self.q_proj(x), b, s, h, dh)
        k = _heads(self.k_proj(x), b, s, h, dh)
        v = _heads(self.v_proj(x), b, s, h, dh)
        if cache is not None:
            if (
                layer_idx is None
                or isinstance(layer_idx, bool)
                or not isinstance(layer_idx, int)
            ):
                raise ValueError("cached attention needs an int layer_idx")
            start = cache.seq_len if pos is None else pos
            k, v = cache.update(layer_idx, k, v, pos=start)

        scale = 1.0 / math.sqrt(dh)
        # Pre-scale q, not the scores: a single-MUL epilogue on the matmul
        # would put the matmul node itself into the backward checkpoint set,
        # forcing the group onto the interpreter. Algebraically identical up
        # to float rounding.
        scores = (q * scale).matmul(k.permute(0, 1, 3, 2))
        if mask is not None:
            if not isinstance(mask, Tensor):
                raise TypeError(
                    f"MultiHeadAttention mask must be a Tensor, got {type(mask).__name__}"
                )
            scores = scores + mask
        scores = scores.tap(f"{prefix}.scores")
        p = scores.softmax(dim=3).tap(f"{prefix}.probs")
        out = p.matmul(v)
        joined = out.permute(0, 2, 1, 3).reshape(b, s, d)
        return self.out_proj(joined).tap(f"{prefix}.out")


def _heads(t: Tensor, b, s, h, dh) -> Tensor:
    """(B, S, D) -> (B, H, S, Dh)."""
    return t.reshape(b, s, h, dh).permute(0, 2, 1, 3)
