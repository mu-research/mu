"""Fusion: group graph nodes into kernels that share one launch.

Elementwise chains fuse. Views carry address math and never schedule a
kernel. Reductions absorb single-consumer elementwise producers; matmuls
absorb single-consumer elementwise epilogues. Groups never mix matmuls and
reductions.
"""

from mu import regions
from mu.region_match import match_backward, match_regions
from mu.stitch import FAMILY, Op

__all__ = ["KernelCandidate", "Scheduler"]


class Scheduler:
    def __init__(self, stitch, backend="c"):
        self.stitch = stitch
        self.backend = backend

    def schedule(self, keep=frozenset()):
        """Group elementwise chains; views are transparent (never grouped).

        `keep` marks values that must be materialized. A kept value may fuse
        with its own producers (it becomes the group terminal), but its
        consumers never join its group: the kept value is a boundary.

        View ops carry address math, not compute, so they stay out of every
        group. Consumers reference them as externals and the executor
        materializes them on demand from already-computed bases. Heavy ops
        absorb single-consumer elementwise followers (epilogue); reductions
        absorb single-consumer elementwise producers (prologue). Groups
        never mix matmuls and reductions.
        """
        keep = frozenset(keep)
        nodes = self.stitch.topo_sort()
        consumers: dict = {}
        for node in nodes:
            consumers.setdefault(node, 0)
            for inp in node.inputs:
                consumers[inp] = consumers.get(inp, 0) + 1

        node_to_group: dict = {}
        groups: list = []
        region_by_id: dict = {}
        backward_nodes: set = set()
        for match, present in match_backward(nodes):
            group = list(present)
            groups.append(group)
            region_by_id[id(group)] = match
            for n in group:
                node_to_group[n] = group
                backward_nodes.add(n)
        match_nodes = [n for n in nodes if n not in backward_nodes]
        for match in match_regions(match_nodes, keep):
            if not regions.should_fuse_region(
                match.desc,
                single_consumer=True,
                keep=False,
                backend=self.backend,
            ):
                continue
            group = list(match.nodes)
            groups.append(group)
            region_by_id[id(group)] = match
            for n in group:
                node_to_group[n] = group
        for node in nodes:
            if node in node_to_group:
                continue
            if node.op in (Op.INPUT, Op.CONST) or FAMILY.get(node.op) == "view":
                continue
            target = None
            if FAMILY.get(node.op) == "heavy":
                # Matmul prologue: join a clean single-side producer group.
                # Zero or two qualifying sides stay split exactly as today;
                # dirty groups (heavy/reduction inside) never join. The
                # single-consumer gate is what keeps this regression-free:
                # a shared or branching producer has 2+ consumers and fails
                # it, so joined groups are chains feeding one operand.
                cands = []
                for inp in node.inputs:
                    if inp in keep:
                        continue
                    if inp not in node_to_group or consumers.get(inp, 0) != 1:
                        continue
                    cand = node_to_group[inp]
                    if id(cand) in region_by_id:
                        continue
                    if FAMILY.get(inp.op) != "elementwise":
                        continue
                    if any(FAMILY.get(n.op) in ("heavy", "reduction") for n in cand):
                        continue
                    cands.append(cand)
                if len(cands) == 1:
                    target = cands[0]
                if target is not None:
                    target.append(node)
                    node_to_group[node] = target
                    continue
            if FAMILY.get(node.op) == "elementwise":
                for inp in node.inputs:
                    if inp in keep:
                        continue
                    if inp not in node_to_group or consumers.get(inp, 0) != 1:
                        continue
                    cand = node_to_group[inp]
                    if id(cand) in region_by_id:
                        continue
                    if FAMILY.get(inp.op) == "elementwise":
                        target = cand
                        break
                    if FAMILY.get(inp.op) == "heavy":
                        target = cand
                        break
                    if FAMILY.get(inp.op) == "reduction":
                        # Reduce epilogue: join the reduction's group unless
                        # another input ties this node to a matmul group
                        # (groups never mix matmul and reduction).
                        if any(
                            FAMILY.get(i.op) == "heavy" and i in node_to_group
                            for i in node.inputs
                        ):
                            continue
                        target = cand
                        break
            elif FAMILY.get(node.op) == "reduction" and len(node.inputs) == 1:
                (src,) = node.inputs
                if (
                    src not in keep
                    and src in node_to_group
                    and FAMILY.get(src.op) == "elementwise"
                    and consumers.get(src, 0) == 1
                ):
                    cand = node_to_group[src]
                    if id(cand) in region_by_id:
                        continue
                    if not any(
                        FAMILY.get(n.op) in ("reduction", "heavy") for n in cand
                    ):
                        target = cand
            if target is None:
                target = []
                groups.append(target)
            target.append(node)
            node_to_group[node] = target
        return [
            KernelCandidate(group, region=region_by_id.get(id(group)))
            for group in groups
        ]


class KernelCandidate:
    def __init__(self, nodes, region=None):
        self.nodes = nodes
        self.region = region
