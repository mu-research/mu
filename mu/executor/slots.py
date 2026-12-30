"""Deterministic buffer-slot planning for the scheduled graph.

This is planning only: it assigns a stable slot index to every value that
needs a buffer (inputs and group terminals), reusing slots by liveness. Step
capture consumes this to replay compiled regions with rebound pointers; the
normal executor still allocates per run.

Views alias their base slot (they are address math, not buffers). Constants
need no slot.
"""

from dataclasses import dataclass

from mu.dim import max_value, prod
from mu.stitch import FAMILY, Op


def group_terminals(compute, consumers, roots, keep):
    """Values a group must materialize (shared by `Executor` and slot planning)."""
    in_group = set(compute)
    return [
        n
        for n in compute
        if n in roots
        or n in keep
        or any(c not in in_group for c in consumers.get(n, []))
    ]


@dataclass(frozen=True)
class SlotSpec:
    """One reusable buffer slot: its capacity in bytes."""

    nbytes: int


class SlotPlan:
    """Stable node -> slot assignment plus the slot table."""

    __slots__ = (
        "slots",
        "assignment",
        "retained",
        "materialized",
        "state_slots",
        "_terminals",
    )

    def __init__(self, slots, assignment, retained, terminals, state_slots=frozenset()):
        self.slots = tuple(slots)
        self.assignment = dict(assignment)
        self.retained = frozenset(retained)
        self.materialized = set()
        self.state_slots = frozenset(state_slots)
        self._terminals = tuple(terminals)

    @property
    def key(self):
        signature = tuple(
            (
                getattr(n.op, "name", "region"),
                tuple(n.shape),
                n.dtype.kind,
                n.dtype.bits,
                getattr(n.dtype, "name", None),
            )
            for n in self._terminals
        )
        return (
            signature,
            tuple(slot.nbytes for slot in self.slots),
            tuple(sorted(self.state_slots)),
        )

    @property
    def nbytes(self) -> int:
        """Total arena size (sum of slot capacities)."""
        return sum(slot.nbytes for slot in self.slots)

    def add_materialized(self, node, nbytes):
        """Give a materialized view its own slot (capture only, deterministic)."""
        slot = len(self.slots)
        self.slots = self.slots + (SlotSpec(nbytes),)
        self.assignment[node] = slot
        self.materialized.add(node)
        return slot

    def slot_of(self, node):
        """Slot index for a node.

        Views alias their base unless they were materialized into their own
        buffer, in which case the nearest materialized view (or the base) wins.
        """
        while _is_view(node) and node not in self.materialized:
            (node,) = node.inputs
        return self.assignment[node]

    def __repr__(self):
        return f"SlotPlan(slots={len(self.slots)}, nbytes={self.nbytes})"


def _is_view(node):
    return FAMILY.get(node.op) == "view"


def _base_of(node):
    while _is_view(node):
        (node,) = node.inputs
    return node


def _execution_order(candidates):
    """Candidate indices in real execution order (dependencies first).

    The scheduler's list is built in topological *node* order, but fusion can
    pull a consumer into an earlier group than its producer, so the list index
    is not a safe liveness timeline. Kahn's algorithm with the smallest-index
    tie-break is deterministic and matches the executor's ready-group order.
    """
    owner: dict = {}
    for index, candidate in enumerate(candidates):
        for node in candidate.nodes:
            owner[node] = index
    depends: list[set[int]] = [set() for _ in candidates]
    for index, candidate in enumerate(candidates):
        for node in candidate.nodes:
            for inp in node.inputs:
                producer = owner.get(_base_of(inp))
                if producer is not None and producer != index:
                    depends[index].add(producer)
    remaining = set(range(len(candidates)))
    order = []
    while remaining:
        ready = [i for i in sorted(remaining) if not (depends[i] & remaining)]
        if not ready:
            raise RuntimeError("group dependency cycle")
        index = ready[0]
        order.append(index)
        remaining.remove(index)
    return order


def _nbytes(node):
    return max_value(prod(tuple(node.shape))) * node.dtype.itemsize


def _slice_write_state_map(stitch):
    """Map state dst INPUT nodes to their single SLICE_WRITE output node."""
    state_map = {}
    for node in stitch.topo_sort():
        if node.op is Op.SLICE_WRITE:
            dst = node.inputs[0]
            if dst.op is not Op.INPUT:
                raise ValueError("SLICE_WRITE destination must be an Op.INPUT leaf")
            if dst in state_map:
                raise ValueError("SLICE_WRITE destination has more than one writer")
            state_map[dst] = node
    return state_map


def assign_slots(stitch, candidates, keep=frozenset()):
    """Assign stable slots to inputs and group terminals, reusing by liveness.

    Deterministic: execution order is the scheduler's group order, ties break
    on topological position, and reuse picks the lowest free slot that fits.
    """
    topo = stitch.topo_sort()
    roots = set(stitch.roots)
    keep = frozenset(keep)
    state_map = _slice_write_state_map(stitch)
    state_nodes = set(state_map)
    consumers: dict = {}
    for node in topo:
        for inp in node.inputs:
            consumers.setdefault(inp, []).append(node)

    order = _execution_order(candidates)
    order_index = {candidate_index: pos for pos, candidate_index in enumerate(order)}
    group_of: dict = {}
    for index, candidate in enumerate(candidates):
        for node in candidate.nodes:
            group_of[node] = order_index[index]
    last_group = len(candidates)

    last_use: dict = {}

    def end_of(node):
        if node in last_use:
            return last_use[node]
        # Inputs live for the whole program; a view inherits its consumers.
        end = last_group if node.op is Op.INPUT else group_of.get(node, last_group)
        if node in roots or node in keep:
            end = last_group
        for consumer in consumers.get(node, ()):
            if consumer in roots or consumer in keep:
                end = max(end, last_group)
            elif _is_view(consumer):
                end = max(end, end_of(consumer))
            else:
                end = max(end, group_of.get(consumer, last_group))
        last_use[node] = end
        return end

    # Values that need a buffer: inputs, plus each group terminal's base.
    values: list = []
    seen: set = set()
    for node in topo:
        if node.op is Op.INPUT and (
            consumers.get(node) or node in roots or node in keep
        ):
            seen.add(node)
            values.append(node)
    for candidate in candidates:
        compute = [n for n in candidate.nodes if n.op not in (Op.INPUT, Op.CONST)]
        for terminal in group_terminals(compute, consumers, roots, keep):
            if terminal.op is Op.SLICE_WRITE:
                continue
            base = _base_of(terminal)
            if base in seen:
                continue
            seen.add(base)
            values.append(base)

    # (start, topo position) gives a stable order independent of dict iteration.
    position = {node: i for i, node in enumerate(topo)}
    inputs = [n for n in values if n.op is Op.INPUT]
    terminals = sorted(
        (n for n in values if n.op is not Op.INPUT),
        key=lambda n: (group_of.get(n, last_group), position[n]),
    )

    slot_nbytes: list[int] = []
    slot_end: list[int] = []
    assignment: dict = {}
    state_slots: set[int] = set()

    def allocate(nbytes, end, start):
        best = None
        for index in range(len(slot_nbytes)):
            if index in state_slots:
                continue
            if slot_end[index] < start and slot_nbytes[index] >= nbytes:
                best = index
                break
        if best is None:
            best = len(slot_nbytes)
            slot_nbytes.append(nbytes)
            slot_end.append(end)
        else:
            slot_nbytes[best] = max(slot_nbytes[best], nbytes)
            slot_end[best] = end
        return best

    # Inputs are program-owned: no reuse, live for the whole plan.
    for node in inputs:
        index = len(slot_nbytes)
        slot_nbytes.append(_nbytes(node))
        slot_end.append(last_group)
        assignment[node] = index
        if node in state_nodes:
            state_slots.add(index)

    for node in terminals:
        start = group_of.get(node, last_group)
        end = last_group if (node in roots or node in keep) else end_of(node)
        assignment[node] = allocate(_nbytes(node), end, start)

    # SLICE_WRITE outputs alias their pinned state destination slot.
    for dst, writer in state_map.items():
        if dst in assignment:
            assignment[writer] = assignment[dst]

    # Views are address math over a base slot.
    for node in topo:
        if _is_view(node):
            base = _base_of(node)
            if base in assignment:
                assignment[node] = assignment[base]

    slots = [SlotSpec(nbytes) for nbytes in slot_nbytes]
    retained = frozenset(n for n in values if n in roots or n in keep)
    return SlotPlan(
        slots,
        assignment,
        retained,
        terminals,
        state_slots=frozenset(state_slots),
    )


def assign_from_calls(records, stitch, keep=frozenset()):
    """Exact slot plan from recorded execution order.

    `records` are `(artifact, out_node, in_nodes, out_dtype, in_dtypes)` in
    call order. Liveness is measured on call indices, so it cannot disagree
    with the executor's real order (the group-list index can). A view output is
    a materialized copy and owns a slot.
    """
    roots = set(stitch.roots)
    keep = frozenset(keep)
    last_index = len(records) - 1
    state_map = _slice_write_state_map(stitch)
    state_nodes = set(state_map)
    materialized = {out for _, out, _, _, _ in records if _is_view(out)}

    producer: dict = {}
    for index, (_, out, _, _, _) in enumerate(records):
        if out in producer:
            raise ValueError(f"value produced twice: {out!r}")
        if out.op is Op.SLICE_WRITE:
            continue
        producer[out] = index

    def resolve(node):
        # Same rule as SlotPlan.slot_of: stop at a materialized view or base.
        while _is_view(node) and node not in materialized:
            (node,) = node.inputs
        return node

    last_use: dict = {}
    input_order: list = []
    seen_inputs: set = set()
    for node in stitch.topo_sort():
        if node.op is Op.INPUT and node in state_nodes:
            seen_inputs.add(node)
            input_order.append(node)
    for index, (_, _, ins, _, _) in enumerate(records):
        for node in ins:
            key = resolve(node)
            last_use[key] = max(last_use.get(key, index), index)
            if key.op is Op.INPUT and key not in seen_inputs:
                seen_inputs.add(key)
                input_order.append(key)

    slot_nbytes: list[int] = []
    slot_end: list[int] = []
    assignment: dict = {}
    state_slots: set[int] = set()

    def allocate(nbytes, end, start):
        for index in range(len(slot_nbytes)):
            if index in state_slots:
                continue
            if slot_end[index] < start and slot_nbytes[index] >= nbytes:
                slot_nbytes[index] = max(slot_nbytes[index], nbytes)
                slot_end[index] = end
                return index
        slot_nbytes.append(nbytes)
        slot_end.append(end)
        return len(slot_nbytes) - 1

    for node in input_order:
        slot = len(slot_nbytes)
        assignment[node] = slot
        slot_nbytes.append(_nbytes(node))
        slot_end.append(last_index)
        if node in state_nodes:
            state_slots.add(slot)

    for dst, writer in state_map.items():
        if dst in assignment:
            assignment[writer] = assignment[dst]

    for node, start in sorted(producer.items(), key=lambda item: item[1]):
        end = (
            last_index
            if (node in roots or node in keep)
            else max(last_use.get(node, start), start)
        )
        assignment[node] = allocate(_nbytes(node), end, start)

    for node in stitch.topo_sort():
        if _is_view(node) and node not in materialized:
            base = _base_of(node)
            if base in assignment:
                assignment[node] = assignment[base]

    terminals = [node for node, _ in sorted(producer.items(), key=lambda item: item[1])]
    slots = [SlotSpec(nbytes) for nbytes in slot_nbytes]
    retained = frozenset(node for node in terminals if node in roots or node in keep)
    plan = SlotPlan(
        slots,
        assignment,
        retained,
        terminals,
        state_slots=frozenset(state_slots),
    )
    plan.materialized.update(materialized)
    return plan
