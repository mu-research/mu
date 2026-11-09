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


_UNSET = object()


class GroupKeys:
    """Lazy fingerprints and cache keys for one routed group's terminals.

    `fingerprint(nodes)` is the caller's key function (live values or planned
    placeholders) or None when keys are disabled. One instance per group, so
    the executor and planner share the key rules instead of mirroring them.
    """

    __slots__ = (
        "route",
        "compute",
        "fingerprint",
        "_compute",
        "_prologue",
        "_red",
    )

    def __init__(self, route, compute, fingerprint):
        self.route = route
        self.compute = compute
        self.fingerprint = fingerprint
        self._compute = _UNSET
        self._prologue = _UNSET
        self._red = _UNSET

    def _cached(self, slot, nodes):
        value = getattr(self, slot)
        if value is _UNSET:
            value = self.fingerprint(nodes)
            setattr(self, slot, value)
        return value

    def compute_fp(self):
        return self._cached("_compute", self.compute)

    def prologue_fp(self):
        if self.route is None:
            return None
        return self._cached("_prologue", self.route.prologue)

    def red_fp(self):
        if self.route is None:
            return None
        return self._cached("_red", self.route.red_compute)

    def ready(self):
        """True when every key the planner needs can be built."""
        if self.compute_fp() is None:
            return False
        return self.route is None or self.red_fp() is not None

    def terminal(self, terminal, pos, pos_pro):
        """Return (sub_compute, kind, key); key is None when disabled/invalid."""
        sub, kind, key_spec = terminal_route(
            self.route, self.compute, terminal, pos, pos_pro
        )
        if self.fingerprint is None:
            return sub, kind, None
        if key_spec[0] == "red":
            key = self.red_fp()
        elif key_spec[0] == "prologue":
            fp = self.prologue_fp()
            key = (fp, key_spec[1]) if fp is not None else None
        else:
            fp = self.compute_fp()
            key = (fp, key_spec[1]) if fp is not None else None
        return sub, kind, key
