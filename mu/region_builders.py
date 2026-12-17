"""Region builders: graph-level patterns expressed in the region IR (Stage 3A).

A builder turns a known pattern and concrete shapes into one `Region`; it does
not schedule or lower. LayerNorm is the first builder because it exercises
loops, reductions, broadcasts, and elementwise math without needing the matmul
stage, so it validates the IR before attention.
"""

import math
from typing import Any, cast

from mu.dim import strides_for_shape
from mu.dtype import dtypes
from mu.regions import MaskSpec
from mu.region_ir import (
    Axis,
    Buffer,
    Const,
    Elem,
    For,
    Index,
    Let,
    Load,
    Matmul,
    Reduce,
    Ref,
    Region,
    Store,
)
from mu.stitch import Op

__all__ = ["attention_region", "layernorm_region"]


def _global(name: str, shape: tuple[int, ...], dtype: Any) -> Buffer:
    strides = cast(tuple[int, ...], strides_for_shape(shape))
    return Buffer(name, shape, strides, dtype, space="global")


def _scratch(name: str, shape: tuple[int, ...], dtype: Any) -> Buffer:
    strides = cast(tuple[int, ...], strides_for_shape(shape))
    return Buffer(name, shape, strides, dtype, space="scratchpad")


def _positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


def layernorm_region(
    rows: int,
    cols: int,
    *,
    eps: float = 1e-5,
    elementwise_affine: bool = True,
    dtype: Any = dtypes.float32,
    acc_dtype: Any = dtypes.float32,
) -> Region:
    """Build one fused LayerNorm region over `rows` rows of `cols` columns.

    Two reductions (mean, then mean of centered squares) run per row, then one
    output loop normalizes and optionally scales and shifts. No intermediate
    tensor is materialized; the reductions are scalar temps in the region.
    """
    _positive_int("rows", rows)
    _positive_int("cols", cols)
    x = _global("x", (rows, cols), dtype)
    out = _global("out", (rows, cols), dtype)
    buffers: list[Buffer] = [out, x]
    weight = bias = None
    if elementwise_affine:
        weight = _global("weight", (cols,), dtype)
        bias = _global("bias", (cols,), dtype)
        buffers += [weight, bias]

    count = Const(float(cols), dtype)
    eps_c = Const(float(eps), dtype)

    def x_at(row_axis: str, col_axis: str) -> Load:
        return Load(
            x,
            Index(
                (
                    (row_axis, x.strides[0]),
                    (col_axis, x.strides[1]),
                )
            ),
        )

    mean_reduce = Reduce(
        "mean_s",
        Op.SUM,
        Axis("cm", cols, kind="reduction"),
        x_at("r", "cm"),
        dtype,
        acc_dtype,
    )
    mean = Let("mean", Elem(Op.DIV, (Ref("mean_s"), count), dtype))

    centered_sq = Elem(Op.SUB, (x_at("r", "cv"), Ref("mean")), dtype)
    var_reduce = Reduce(
        "sq_s",
        Op.SUM,
        Axis("cv", cols, kind="reduction"),
        Elem(Op.MUL, (centered_sq, centered_sq), dtype),
        dtype,
        acc_dtype,
    )
    var = Let("var", Elem(Op.DIV, (Ref("sq_s"), count), dtype))
    denom = Let(
        "denom",
        Elem(Op.SQRT, (Elem(Op.ADD, (Ref("var"), eps_c), dtype),), dtype),
    )

    inner: list[Any] = [
        Let("centered", Elem(Op.SUB, (x_at("r", "co"), Ref("mean")), dtype)),
        Let("norm", Elem(Op.DIV, (Ref("centered"), Ref("denom")), dtype)),
    ]
    value: Any = Ref("norm")
    if weight is not None:
        inner.append(
            Let(
                "scaled",
                Elem(
                    Op.MUL,
                    (
                        value,
                        Load(weight, Index((("co", weight.strides[0]),))),
                    ),
                    dtype,
                ),
            )
        )
        value = Ref("scaled")
    if bias is not None:
        value = Elem(
            Op.ADD,
            (value, Load(bias, Index((("co", bias.strides[0]),)))),
            dtype,
        )
    inner.append(
        Store(
            out,
            Index((("r", out.strides[0]), ("co", out.strides[1]))),
            value,
        )
    )
    body = (
        For(
            Axis("r", rows, kind="parallel"),
            (
                mean_reduce,
                mean,
                var_reduce,
                var,
                denom,
                For(Axis("co", cols, kind="parallel"), tuple(inner)),
            ),
        ),
    )
    return Region("layernorm", buffers=tuple(buffers), body=body)


def attention_region(
    batch: int,
    heads: int,
    seq: int,
    head_dim: int,
    *,
    query_tile: int,
    key_tile: int,
    mask: MaskSpec | None = None,
    scale: float | None = None,
    dtype: Any = dtypes.float32,
    acc_dtype: Any = dtypes.float32,
    stat_dtype: Any = dtypes.float32,
) -> Region:
    """Build one fused self-attention region over `(B*H, S, D)` buffers.

    QK and PV are `Matmul` stages over scratchpad tiles; softmax runs online per
    query row (running max/sum, rescaling the output accumulator). No S x S
    tensor exists. `mask` is `none`, or an additive `(S, S)` mask buffer, which
    also covers `causal` (an additive -inf upper triangle). `seq` must be
    divisible by both tile sizes; tail predication is not in the IR yet.
    """
    for name, value in (
        ("batch", batch),
        ("heads", heads),
        ("seq", seq),
        ("head_dim", head_dim),
        ("query_tile", query_tile),
        ("key_tile", key_tile),
    ):
        _positive_int(name, value)
    if seq % query_tile or seq % key_tile:
        raise ValueError(
            f"seq {seq} must be divisible by query_tile {query_tile} "
            f"and key_tile {key_tile}"
        )
    mask_spec = MaskSpec() if mask is None else mask
    if mask_spec.kind not in ("none", "additive", "causal"):
        raise ValueError(f"unsupported mask kind {mask_spec.kind!r}")

    bh, br, bc, d = batch * heads, query_tile, key_tile, head_dim
    s_stride = seq * d
    qkv_shape = (bh, seq, d)
    q = _global("q", qkv_shape, dtype)
    k = _global("k", qkv_shape, dtype)
    v = _global("v", qkv_shape, dtype)
    out = _global("out", qkv_shape, dtype)
    buffers: list[Buffer] = [out, q, k, v]
    mask_buf = None
    if mask_spec.kind != "none":
        mask_buf = _global("mask", (seq, seq), dtype)
        buffers.append(mask_buf)

    score = _scratch("score", (br, bc), dtype)
    acc_tile = _scratch("acc_tile", (br, d), dtype)
    mstat = _scratch("mstat", (br,), stat_dtype)
    lstat = _scratch("lstat", (br,), stat_dtype)
    corr_tile = _scratch("corr_tile", (br,), stat_dtype)
    pair = _scratch("pair", (2,), stat_dtype)
    scratch = (score, acc_tile, mstat, lstat, corr_tile, pair)

    def ix(*terms: tuple[str, int], offset: int = 0) -> Index:
        return Index(tuple(terms), offset)

    scale_value = 1.0 / math.sqrt(d) if scale is None else float(scale)
    scale_c = Const(scale_value, dtype)
    zero = Const(0.0, dtype)
    zero_stat = Const(0.0, stat_dtype)
    neg_big = Const(-1e30, stat_dtype)

    zero_acc = (
        For(
            Axis("zr", br),
            (
                For(
                    Axis("zd", d),
                    (Store(acc_tile, ix(("zr", d), ("zd", 1)), zero),),
                ),
            ),
        ),
    )
    init_l = (For(Axis("zl", br), (Store(lstat, ix(("zl", 1)), zero_stat),)),)
    init_m = (For(Axis("zm", br), (Store(mstat, ix(("zm", 1)), neg_big),)),)
    zero_score = (
        For(
            Axis("zsi", br),
            (
                For(
                    Axis("zsj", bc),
                    (Store(score, ix(("zsi", bc), ("zsj", 1)), zero),),
                ),
            ),
        ),
    )

    qk = Matmul(
        a=q,
        b=k,
        c=score,
        m=br,
        n=bc,
        k=d,
        a_index=ix(("bh", s_stride), ("i0", br * d)),
        b_index=ix(("bh", s_stride), ("j0", bc * d)),
        c_index=Index(),
        a_strides=(d, 1),
        b_strides=(1, d),
        c_strides=(bc, 1),
        acc_dtype=acc_dtype,
    )

    def scaled_score(mi_axis: str, mj_axis: str) -> Any:
        base = Load(score, ix((mi_axis, bc), (mj_axis, 1)))
        val: Any = Elem(Op.MUL, (base, scale_c), dtype)
        if mask_buf is not None:
            mval = Load(
                mask_buf,
                ix(
                    ("i0", br * seq),
                    (mi_axis, seq),
                    ("j0", bc),
                    (mj_axis, 1),
                ),
            )
            val = Elem(Op.ADD, (val, mval), dtype)
        return val

    mask_loop = For(
        Axis("mi", br),
        (
            For(
                Axis("mj", bc),
                (
                    Store(
                        score,
                        ix(("mi", bc), ("mj", 1)),
                        scaled_score("mi", "mj"),
                    ),
                ),
            ),
        ),
    )

    def row_stats() -> tuple[Any, ...]:
        return (
            Reduce(
                "bm",
                Op.MAX,
                Axis("rmax", bc, kind="reduction"),
                Load(score, ix(("rr", bc), ("rmax", 1))),
                stat_dtype,
                stat_dtype,
            ),
            Store(pair, Index(), Load(mstat, ix(("rr", 1)))),
            Store(pair, Index(offset=1), Ref("bm")),
            Reduce(
                "mnew",
                Op.MAX,
                Axis("rm", 2, kind="reduction"),
                Load(pair, ix(("rm", 1))),
                stat_dtype,
                stat_dtype,
            ),
            Let(
                "corr",
                Elem(
                    Op.EXP,
                    (
                        Elem(
                            Op.SUB,
                            (Load(mstat, ix(("rr", 1))), Ref("mnew")),
                            stat_dtype,
                        ),
                    ),
                    stat_dtype,
                ),
            ),
            Store(corr_tile, ix(("rr", 1)), Ref("corr")),
            Store(mstat, ix(("rr", 1)), Ref("mnew")),
            For(
                Axis("rd", d),
                (
                    Store(
                        acc_tile,
                        ix(("rr", d), ("rd", 1)),
                        Elem(
                            Op.MUL,
                            (
                                Load(acc_tile, ix(("rr", d), ("rd", 1))),
                                Ref("corr"),
                            ),
                            dtype,
                        ),
                    ),
                ),
            ),
            For(
                Axis("pj", bc),
                (
                    Store(
                        score,
                        ix(("rr", bc), ("pj", 1)),
                        Elem(
                            Op.EXP,
                            (
                                Elem(
                                    Op.SUB,
                                    (
                                        Load(score, ix(("rr", bc), ("pj", 1))),
                                        Ref("mnew"),
                                    ),
                                    dtype,
                                ),
                            ),
                            dtype,
                        ),
                    ),
                ),
            ),
            Reduce(
                "psum",
                Op.SUM,
                Axis("ps", bc, kind="reduction"),
                Load(score, ix(("rr", bc), ("ps", 1))),
                stat_dtype,
                stat_dtype,
            ),
            Store(
                lstat,
                ix(("rr", 1)),
                Elem(
                    Op.ADD,
                    (
                        Elem(
                            Op.MUL,
                            (Load(lstat, ix(("rr", 1))), Ref("corr")),
                            stat_dtype,
                        ),
                        Ref("psum"),
                    ),
                    stat_dtype,
                ),
            ),
        )

    pv = Matmul(
        a=score,
        b=v,
        c=acc_tile,
        m=br,
        n=d,
        k=bc,
        a_index=Index(),
        b_index=ix(("bh", s_stride), ("j0", bc * d)),
        c_index=Index(),
        a_strides=(bc, 1),
        b_strides=(d, 1),
        c_strides=(d, 1),
        acc_dtype=acc_dtype,
    )

    key_loop = For(
        Axis("j0", seq // bc),
        zero_score + (qk, mask_loop, For(Axis("rr", br), row_stats()), pv),
    )
    final = (
        For(
            Axis("orr", br),
            (
                For(
                    Axis("odd", d),
                    (
                        Store(
                            out,
                            ix(
                                ("bh", s_stride),
                                ("i0", br * d),
                                ("orr", d),
                                ("odd", 1),
                            ),
                            Elem(
                                Op.DIV,
                                (
                                    Load(acc_tile, ix(("orr", d), ("odd", 1))),
                                    Load(lstat, ix(("orr", 1))),
                                ),
                                dtype,
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    body = (
        For(
            Axis("bh", bh, kind="parallel"),
            (
                For(
                    Axis("i0", seq // br, kind="parallel"),
                    zero_acc + init_l + init_m + (key_loop,) + final,
                ),
            ),
        ),
    )
    return Region("attention", buffers=tuple(buffers), scratch=scratch, body=body)
