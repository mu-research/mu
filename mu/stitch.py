"""Semantic graph: `Node`, `Op`, `ShapeInference`, `Stitch`."""

from mu.dim import broadcast_shapes
from enum import Enum
from typing import Any

__all__ = ["Node", "Op", "ShapeInference", "Stitch"]


class Op(Enum):
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    DIV = "div"
    EXP = "exp"
    LOG = "log"
    SQRT = "sqrt"
    TANH = "tanh"
    EQ = "eq"
    GATHER = "gather"
    CAST = "cast"
    QMATMUL = "qmatmul"
    STOP_GRAD = "stop_grad"
    MATMUL = "matmul"
    SUM = "sum"
    MAX = "max"
    RESHAPE = "reshape"
    PERMUTE = "permute"
    EXPAND = "expand"
    NARROW = "narrow"
    PAD = "pad"
    SLICE_WRITE = "slice_write"
    INPUT = "input"
    CONST = "const"


# Single source of truth for op classification. Schedulers, fusion,
# lowering, and dispatch read the family; nothing matches individual
# compute ops by identity. INPUT/CONST are leaves, not families.
FAMILY = {
    Op.ADD: "elementwise",
    Op.SUB: "elementwise",
    Op.MUL: "elementwise",
    Op.DIV: "elementwise",
    Op.EXP: "elementwise",
    Op.LOG: "elementwise",
    Op.SQRT: "elementwise",
    Op.TANH: "elementwise",
    Op.EQ: "elementwise",
    Op.GATHER: "gather",
    Op.CAST: "elementwise",
    Op.QMATMUL: "qmatmul",
    Op.RESHAPE: "view",
    Op.PERMUTE: "view",
    Op.EXPAND: "view",
    Op.NARROW: "view",
    Op.SUM: "reduction",
    Op.MAX: "reduction",
    Op.PAD: "write",
    Op.SLICE_WRITE: "write",
    Op.STOP_GRAD: "view",
    Op.MATMUL: "heavy",
}


class Stitch:
    """A DAG slice rooted at one or more nodes (several outputs allowed)."""

    def __init__(self, roots):
        if isinstance(roots, (list, tuple, set, frozenset)):
            roots = tuple(roots)
        else:
            roots = (roots,)
        if not roots:
            raise ValueError("Stitch needs at least one root")
        self.roots = roots

    @property
    def root(self):
        """The single root; raises when the graph has several."""
        if len(self.roots) != 1:
            raise ValueError(f"Stitch has {len(self.roots)} roots; use .roots")
        return self.roots[0]

    def topo_sort(self):
        """Inputs-first topological order (iterative: no recursion limit)."""
        visited = set()
        result = []
        stack = [(r, False) for r in reversed(self.roots)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                result.append(node)
                continue
            if node in visited:
                continue
            visited.add(node)
            stack.append((node, True))
            for input_node in reversed(node.inputs):
                stack.append((input_node, False))
        return result


class Node:
    def __init__(
        self,
        op: Op | None,
        inputs: list,
        shape,
        dtype,
        value=None,
        arg=None,
        requires_grad=None,
    ):
        self.op = op
        self.inputs = inputs
        self.shape = shape
        self.dtype = dtype
        self.value = value
        self.arg = arg
        self.grad: Any = None
        # A computed node is differentiable when any input is; leaves and
        # constants are not unless the caller says so. STOP_GRAD is always a
        # gradient barrier. Grad mode (no_grad) is applied by the Tensor layer,
        # which owns that flag.
        if op is Op.STOP_GRAD:
            requires_grad = False
        elif requires_grad is None:
            requires_grad = op not in (Op.INPUT, Op.CONST) and any(
                getattr(inp, "requires_grad", False) for inp in inputs
            )
        self.requires_grad = bool(requires_grad)

    def __repr__(self):
        name = self.op.name if self.op is not None else "region"
        return f"{name}{self.shape}"


class ShapeInference:
    def __init__(self, inputs_shape, op):
        self.inputs_shape = inputs_shape
        self.op = op

    def infer_out_shape(self):
        if self.op in (Op.ADD, Op.SUB, Op.MUL, Op.DIV, Op.EQ):
            return broadcast_shapes(self.inputs_shape[0], self.inputs_shape[1])
        if self.op in (Op.EXP, Op.LOG, Op.SQRT, Op.TANH, Op.STOP_GRAD):
            return self.inputs_shape[0]
        if self.op is Op.SLICE_WRITE:
            return self.inputs_shape[0]
        if self.op is Op.GATHER:
            table_shape, index_shape = self.inputs_shape
            return tuple(index_shape) + tuple(table_shape[1:])
        if self.op is Op.CAST:
            return self.inputs_shape[0]
        if self.op is Op.QMATMUL:
            return tuple(self.inputs_shape[0][:-1]) + (self.inputs_shape[1][0],)
        raise NotImplementedError(f"no shape rule for {self.op}")
