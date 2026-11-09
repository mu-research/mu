"""Structural fingerprints used as replay and session cache keys."""

from mu.stitch import FAMILY, Op
from mu.storage import concrete


def _norm_arg(arg):
    """Hashable form of a node arg (reduction axes are lists)."""
    if isinstance(arg, list):
        return tuple(arg)
    return arg


def _fingerprint_group(compute, values, ex):
    """Structural key for replay, or None if not replayable.

    Covers one fused group, one single-matmul group, or one sum group
    (a lone SUM or a SUM with an elementwise prologue): op sequence,
    shapes, dtypes, and every external input (buffers with concrete
    strides/offsets, consts by value). Symbolic shapes make a group
    unreplayable.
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
    elif len(compute) == 1 and compute[0].op is Op.PAD:
        kind = "pad"
    elif all(FAMILY.get(n.op) == "elementwise" for n in compute):
        kind = "fused"
    else:
        return None
    try:
        in_group = set(compute)
        node_sigs = tuple(
            (
                n.op.name,
                tuple(concrete(n.shape)),
                n.dtype.kind,
                n.dtype.bits,
                _norm_arg(n.arg),
            )
            for n in compute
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
                        ("lit", repr(inp.value), inp.dtype.kind, inp.dtype.bits)
                    )
                else:
                    base, shape, strides, offset = ex._unwrap_tensor(values[inp])
                    exts.append(
                        (
                            "buf",
                            tuple(concrete(shape)),
                            tuple(concrete(strides)),
                            concrete(offset),
                            base.dtype.kind,
                            base.dtype.bits,
                        )
                    )
    except KeyError:
        return None
    return (kind, node_sigs, tuple(exts))


"""Reference interpreter: executes the Stitch graph into Buffers."""
