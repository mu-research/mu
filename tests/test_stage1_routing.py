"""Stage 1 S1.3: one routing decision shared by the executor and planner."""

from mu.executor.routing import GroupKeys, MatmulRoute, route_group, terminal_route
from mu.scheduler import Scheduler
from mu.stitch import Op, Stitch
from mu.tensor.core import Tensor


def _group(t):
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    assert len(groups) == 1
    return list(groups[0].nodes)


def test_route_group_distinguishes_fused_and_reduce():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    assert route_group(_group(a * 2.0)) is None

    nodes = _group((a * 2.0).sum(dim=1))
    route = route_group(nodes)
    assert route is not None
    assert route.red.op is Op.SUM
    assert route.prologue
    assert route.red_compute[-1] is route.red


def test_terminal_route_picks_subgroup():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    t = (a * 2.0).sum(dim=1) + 1.0
    nodes = _group(t)
    route = route_group(nodes)
    assert route is not None
    pos = {n: i for i, n in enumerate(nodes)}
    pos_pro = {n: i for i, n in enumerate(route.prologue)}

    sub, kind, key_spec = terminal_route(route, nodes, t.node, pos, pos_pro)
    assert sub is nodes
    assert kind == "reduce"
    assert key_spec == ("compute", pos[t.node])

    sub, kind, key_spec = terminal_route(route, nodes, route.red, pos, pos_pro)
    assert sub == route.red_compute
    assert kind == "reduce"
    assert key_spec == ("red",)

    pro = route.prologue[0]
    sub, kind, key_spec = terminal_route(route, nodes, pro, pos, pos_pro)
    assert sub == route.prologue
    assert kind == "fused"
    assert key_spec == ("prologue", pos_pro[pro])


def test_group_keys_lazily_build_and_cache_terminal_keys():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    t = (a * 2.0).sum(dim=1) + 1.0
    nodes = _group(t)
    route = route_group(nodes)
    assert route is not None
    pos = {n: i for i, n in enumerate(nodes)}
    pos_pro = {n: i for i, n in enumerate(route.prologue)}
    calls = []

    def fingerprint(part):
        calls.append(len(part))
        return ("k", len(part))

    keys = GroupKeys(route, nodes, fingerprint)
    sub, kind, key = keys.terminal(t.node, pos, pos_pro)
    assert sub is nodes
    assert kind == "reduce"
    assert key == (("k", len(nodes)), pos[t.node])

    sub, kind, key = keys.terminal(route.red, pos, pos_pro)
    assert sub == route.red_compute
    assert kind == "reduce"
    assert key == ("k", len(route.red_compute))
    # Compute and reduce fingerprints are cached; prologue was not requested.
    assert calls == [len(nodes), len(route.red_compute)]


def test_group_keys_ready_and_disabled():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    nodes = _group((a * 2.0).sum(dim=1))
    route = route_group(nodes)
    assert route is not None
    assert GroupKeys(route, nodes, lambda part: None).ready() is False
    assert GroupKeys(route, nodes, lambda part: ("k", len(part))).ready() is True
    sub, kind, key = GroupKeys(None, nodes, None).terminal(
        nodes[-1], {n: i for i, n in enumerate(nodes)}, {}
    )
    assert sub is nodes
    assert kind == "fused"
    assert key is None


def _compute(t):
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    assert len(groups) == 1
    return [n for n in groups[0].nodes if n.op not in (Op.INPUT, Op.CONST)]


def test_route_group_classifies_matmul():
    a = Tensor.randn(2, 2)
    b = Tensor.randn(2, 2)
    t = (a * 2.0).matmul(b) * 3.0 + 1.0
    nodes = _compute(t)
    route = route_group(nodes)
    assert isinstance(route, MatmulRoute)
    assert route.node.op is Op.MATMUL
    pos = {n: i for i, n in enumerate(nodes)}
    pos_pro = {n: i for i, n in enumerate(route.prologue)}

    sub, kind, key_spec = terminal_route(route, nodes, t.node, pos, pos_pro)
    assert sub is nodes
    assert kind == "matmul"
    assert key_spec == ("final",)

    pro = route.prologue[0]
    sub, kind, key_spec = terminal_route(route, nodes, pro, pos, pos_pro)
    assert sub == route.prologue
    assert kind == "fused"
    assert key_spec == ("prologue", pos_pro[pro])


def test_route_group_rejects_both_side_matmul():
    a = Tensor.randn(2, 2)
    b = Tensor.randn(2, 2)
    t = (a * 2.0).matmul(b + 1.0)
    stitch = Stitch(t.node)
    nodes = [n for n in stitch.topo_sort() if n.op not in (Op.INPUT, Op.CONST)]
    assert route_group(nodes) is None


def test_group_keys_matmul():
    a = Tensor.randn(2, 2)
    b = Tensor.randn(2, 2)
    t = (a * 2.0).matmul(b) * 3.0 + 1.0
    nodes = _compute(t)
    route = route_group(nodes)
    assert isinstance(route, MatmulRoute)
    pos = {n: i for i, n in enumerate(nodes)}
    pos_pro = {n: i for i, n in enumerate(route.prologue)}
    keys = GroupKeys(route, nodes, lambda part: ("k", len(part)))
    assert keys.ready() is True

    sub, kind, key = keys.terminal(t.node, pos, pos_pro)
    assert sub is nodes
    assert kind == "matmul"
    assert key == ("k", len(nodes))

    pro = route.prologue[0]
    sub, kind, key = keys.terminal(pro, pos, pos_pro)
    assert sub == route.prologue
    assert kind == "fused"
    assert key == (("k", len(route.prologue)), pos_pro[pro])
