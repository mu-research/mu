"""Multi-head self-attention over `(batch, seq, d_model)` inputs.

Built on the batched matmul: scores and outputs are one compiled launch each
per matmul instead of broadcast products that materialize `(B, H, S, S, Dh)`.
The optional additive mask and softmax are composed from existing ops; the
scheduler may fuse the whole chain into one attention region.
"""

import math

from mu.nn.linear import Linear
from mu.nn.module import Module, _check_module_dtype
from mu.nn.norm import RMSNorm
from mu.nn.quant import QuantizedLinear, _check_group_size
from mu.tensor import DType, Tensor, dtypes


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


class GroupedQueryAttention(Module):
    """Grouped-query attention over `(batch, seq, d_model)` with KV heads.

    K/V are stored by the cache as `(B, H_kv, max_seq, D)` and expanded to
    `(B, H_kv, G, L_kv, D)` with a stride-0 view on `G` for the rank-5 score
    and value matmuls.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        norm_eps: float = 1e-6,
        *,
        qk_norm: bool = False,
        rope=None,
        attention_bias: bool = False,
        backend: str = "c",
        dtype: DType = dtypes.float32,
        quant_group_size: int | None = None,
    ) -> None:
        super().__init__()
        _check_module_dtype(dtype, "GroupedQueryAttention")
        if quant_group_size is not None:
            _check_group_size(quant_group_size)
        self.dtype = dtype
        self.quant_group_size = quant_group_size
        for name, value in (
            ("d_model", d_model),
            ("num_heads", num_heads),
            ("num_kv_heads", num_kv_heads),
            ("head_dim", head_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"GroupedQueryAttention needs positive {name}")
        if num_kv_heads > num_heads or num_heads % num_kv_heads:
            raise ValueError(
                f"num_heads {num_heads} must be divisible by num_kv_heads "
                f"{num_kv_heads} and >= it"
            )
        if not isinstance(qk_norm, bool) or not isinstance(attention_bias, bool):
            raise TypeError("qk_norm and attention_bias must be bools")
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.group_size = num_heads // num_kv_heads
        self.qk_norm = qk_norm
        self.rope = rope
        self.q_proj: Linear | QuantizedLinear
        self.k_proj: Linear | QuantizedLinear
        self.v_proj: Linear | QuantizedLinear
        self.o_proj: Linear | QuantizedLinear
        if quant_group_size is None:
            self.q_proj = Linear(
                d_model,
                num_heads * head_dim,
                bias=attention_bias,
                backend=backend,
                dtype=dtype,
            )
            self.k_proj = Linear(
                d_model,
                num_kv_heads * head_dim,
                bias=attention_bias,
                backend=backend,
                dtype=dtype,
            )
            self.v_proj = Linear(
                d_model,
                num_kv_heads * head_dim,
                bias=attention_bias,
                backend=backend,
                dtype=dtype,
            )
            self.o_proj = Linear(
                num_heads * head_dim,
                d_model,
                bias=attention_bias,
                backend=backend,
                dtype=dtype,
            )
        else:
            self.q_proj = QuantizedLinear(
                d_model,
                num_heads * head_dim,
                group_size=quant_group_size,
                bias=attention_bias,
                dtype=dtype,
                backend=backend,
            )
            self.k_proj = QuantizedLinear(
                d_model,
                num_kv_heads * head_dim,
                group_size=quant_group_size,
                bias=attention_bias,
                dtype=dtype,
                backend=backend,
            )
            self.v_proj = QuantizedLinear(
                d_model,
                num_kv_heads * head_dim,
                group_size=quant_group_size,
                bias=attention_bias,
                dtype=dtype,
                backend=backend,
            )
            self.o_proj = QuantizedLinear(
                num_heads * head_dim,
                d_model,
                group_size=quant_group_size,
                bias=attention_bias,
                dtype=dtype,
                backend=backend,
            )
        self.q_norm: RMSNorm | None
        self.k_norm: RMSNorm | None
        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=norm_eps, backend=backend, dtype=dtype)
            self.k_norm = RMSNorm(head_dim, eps=norm_eps, backend=backend, dtype=dtype)
        else:
            self.q_norm = None
            self.k_norm = None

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
        """GQA forward over `(batch, seq, d_model)`."""
        if not isinstance(x, Tensor):
            raise TypeError(
                f"GroupedQueryAttention needs a Tensor, got {type(x).__name__}"
            )
        if len(x.shape) != 3:
            raise ValueError(
                f"GroupedQueryAttention needs (batch, seq, d_model), got {x.shape}"
            )
        b, s, d = x.shape
        if d != self.d_model:
            raise ValueError(
                f"GroupedQueryAttention expected d_model {self.d_model}, got {d}"
            )
        start = (
            cache.seq_len
            if cache is not None and pos is None
            else (0 if pos is None else pos)
        )
        q_lin = self.q_proj(x)
        k_lin = self.k_proj(x)
        v_lin = self.v_proj(x)
        q = q_lin.reshape(
            b, s, self.num_kv_heads, self.group_size, self.head_dim
        ).permute(0, 2, 3, 1, 4)
        k = k_lin.reshape(b, s, self.num_kv_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v_lin.reshape(b, s, self.num_kv_heads, self.head_dim).permute(0, 2, 1, 3)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        if self.rope is not None:
            q = self.rope(q, pos=start)
            k = self.rope(k, pos=start)
        if cache is not None:
            if (
                layer_idx is None
                or isinstance(layer_idx, bool)
                or not isinstance(layer_idx, int)
            ):
                raise ValueError("cached attention needs an int layer_idx")
            cache_pos = cache.seq_len if pos is None else pos
            k_active, v_active = cache.update(layer_idx, k, v, pos=cache_pos)
        else:
            k_active, v_active = k, v
        l_kv = k_active.shape[2]
        k_heads = k_active.unsqueeze(2).expand(
            b, self.num_kv_heads, self.group_size, l_kv, self.head_dim
        )
        v_heads = v_active.unsqueeze(2).expand(
            b, self.num_kv_heads, self.group_size, l_kv, self.head_dim
        )
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q * scale).matmul(k_heads.permute(0, 1, 2, 4, 3))
        scores = scores.tap(f"{prefix}.scores")
        scores32 = scores.cast(dtypes.float32)
        if mask is not None:
            if not isinstance(mask, Tensor):
                raise TypeError(
                    f"GroupedQueryAttention mask must be a Tensor, "
                    f"got {type(mask).__name__}"
                )
            scores32 = scores32 + mask
        p32 = scores32.softmax(dim=4)
        p = p32.cast(q.dtype).tap(f"{prefix}.probs")
        out = p.matmul(v_heads)
        joined = out.permute(0, 3, 1, 2, 4).reshape(
            b, s, self.num_heads * self.head_dim
        )
        return self.o_proj(joined).tap(f"{prefix}.out")
