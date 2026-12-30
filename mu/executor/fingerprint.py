"""Structural fingerprints used as replay and session cache keys."""

from mu.dim import Expr, Var, free_vars
from mu.stitch import FAMILY, Op


def _dim_enc(value):
    if isinstance(value, bool) or isinstance(value, int):
        return ("int", int(value))
    if isinstance(value, Var):
        return ("var", value.name, value.lo, value.hi)
    if isinstance(value, Expr):
        return (value.op, tuple(_dim_enc(a) for a in value.args))
    raise TypeError(f"unexpected dimension value {value!r}")


def _encode(value):
    if isinstance(value, (Var, Expr)) or isinstance(value, int):
        return _dim_enc(value)
    if isinstance(value, (list, tuple)):
        return tuple(_encode(v) for v in value)
    return value


def _collect_var_values(value, out: list) -> None:
    if isinstance(value, Var):
        out.append(value)
    elif isinstance(value, Expr):
        out.append(value)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_var_values(item, out)


def _fingerprint_group(compute, values, ex):
    """Structural key for replay, or None if not replayable.

    Covers one fused group, one single-matmul group, one sum group, or one
    write group: op sequence, shapes/args, dtypes, and every external input.
    Static and symbolic groups use distinct key tags; symbolic keys carry the
    variable domain plus expression structure, never runtime values.
    """
    sums = [n for n in compute if FAMILY.get(n.op) == "reduction"]
    heavies = [n for n in compute if FAMILY.get(n.op) == "heavy"]
    if len(heavies) == 1 and all(
        FAMILY.get(n.op) in ("heavy", "elementwise") for n in compute
    ):
        kind = "matmul"
    elif len(sums) == 1 and all(
        FAMILY.get(n.op) == "elementwise" or n is sums[0] for n in compute
    ):
        kind = "sum"
    elif len(compute) == 1 and compute[0].op is Op.GATHER:
        kind = "gather"
    elif len(compute) == 1 and compute[0].op is Op.QMATMUL:
        kind = "qmatmul"
    elif len(compute) == 1 and compute[0].op in (Op.PAD, Op.SLICE_WRITE):
        kind = "write"
    elif all(FAMILY.get(n.op) == "elementwise" for n in compute):
        kind = "fused"
    else:
        return None
    var_values: list = []
    try:
        in_group = set(compute)
        node_sigs = []
        for n in compute:
            shape = tuple(n.shape)
            _collect_var_values(shape, var_values)
            _collect_var_values(n.arg, var_values)
            node_sigs.append(
                (
                    n.op.name,
                    _encode(shape),
                    n.dtype.kind,
                    n.dtype.bits,
                    getattr(n.dtype, "name", None),
                    _encode(n.arg),
                )
            )
        exts: list = []
        seen = set()
        for n in compute:
            for inp in n.inputs:
                if inp in in_group or inp in seen:
                    continue
                seen.add(inp)
                if inp.op is Op.CONST:
                    exts.append(
                        (
                            "lit",
                            repr(inp.value),
                            inp.dtype.kind,
                            inp.dtype.bits,
                            getattr(inp.dtype, "name", None),
                        )
                    )
                else:
                    base, shape, strides, offset = ex._unwrap_tensor(values[inp])
                    _collect_var_values(shape, var_values)
                    _collect_var_values(strides, var_values)
                    _collect_var_values(offset, var_values)
                    exts.append(
                        (
                            "buf",
                            _encode(shape),
                            _encode(strides),
                            _encode(offset),
                            base.dtype.kind,
                            base.dtype.bits,
                            getattr(base.dtype, "name", None),
                        )
                    )
    except KeyError:
        return None
    vars_tuple = free_vars(*var_values)
    tag = "static" if not vars_tuple else "symbolic"
    var_domain = tuple((v.name, v.lo, v.hi) for v in vars_tuple)
    return (tag, kind, var_domain, tuple(node_sigs), tuple(exts))
