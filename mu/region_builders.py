"""Region builders: graph-level patterns expressed in the region IR (Stage 3A).

A builder turns a known pattern and concrete shapes into one `Region`; it does
not schedule or lower. LayerNorm is the first builder because it exercises
loops, reductions, broadcasts, and elementwise math without needing the matmul
stage, so it validates the IR before attention.
"""

from typing import Any, cast

from mu.dim import strides_for_shape
from mu.dtype import dtypes
from mu.region_ir import (
    Axis,
    Buffer,
    Const,
    Elem,
    For,
    Index,
    Let,
    Load,
    Reduce,
    Ref,
    Region,
    Store,
)
from mu.stitch import Op

__all__ = ["layernorm_region"]


def _global(name: str, shape: tuple[int, ...], dtype: Any) -> Buffer:
    strides = cast(tuple[int, ...], strides_for_shape(shape))
    return Buffer(name, shape, strides, dtype, space="global")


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
    buffers: list[Buffer] = [x]
    weight = bias = None
    if elementwise_affine:
        weight = _global("weight", (cols,), dtype)
        bias = _global("bias", (cols,), dtype)
        buffers += [weight, bias]
    buffers.append(out)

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
