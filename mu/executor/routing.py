"""Group routing shared by the executor and the planner.

One classification decides which sub-group a terminal compiles from: the whole
fused group, a reduction's prologue, or the reduction output. Keeping it here
is what stops the execute and plan paths from drifting.
"""

from mu.kernel_ir import split_reduction_group
from mu.stitch import FAMILY


class ReductionRoute:
    """A reduction group split into its prologue and reduction sub-groups."""

    __slots__ = ("red", "prologue", "pro_set", "red_compute")

    def __init__(self, red, prologue):
        self.red = red
        self.prologue = prologue
        self.pro_set = set(prologue)
        self.red_compute = prologue + [red]


def route_group(compute):
    """Return a `ReductionRoute` for a reduction group, else None.

    A reduction group holds exactly one reduction and only elementwise nodes
    besides it. Heavy groups are handled by the matmul path; anything else is
    a fused group.
    """
    if any(FAMILY.get(n.op) == "heavy" for n in compute):
        return None
    sums = [n for n in compute if FAMILY.get(n.op) == "reduction"]
    if not sums:
        return None
    if len(sums) != 1 or any(
        n is not sums[0] and FAMILY.get(n.op) != "elementwise" for n in compute
    ):
        return None
    prologue, _ = split_reduction_group(compute, sums[0])
    return ReductionRoute(sums[0], prologue)


def terminal_route(route, compute, terminal, pos, pos_pro):
    """Return (sub_compute, kind, key_spec) for one terminal.

    `kind` is "fused" or "reduce". `key_spec` is ("compute", i), ("red",), or
    ("prologue", i); the caller resolves it to a fingerprint.
    """
    if route is None:
        return compute, "fused", ("compute", pos[terminal])
    if terminal is route.red:
        return route.red_compute, "reduce", ("red",)
    if terminal in route.pro_set:
        return route.prologue, "fused", ("prologue", pos_pro[terminal])
    return compute, "reduce", ("compute", pos[terminal])
