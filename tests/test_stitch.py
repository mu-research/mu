# from tensor.tensor import Tensor
# from stitch.stitch import GraphBuilder, Stitch, Op

# def test_tensor_stitch():
#     input1 = Tensor([1, 2, 3, 4])
#     input2 = Tensor([5, 6, 7, 8])

#     builder = GraphBuilder()
#     result = builder.add(input1, input2)

#     stitch = Stitch(result)
#     assert [node.op for node in stitch.topo_sort()] == [Op.INPUT, Op.INPUT, Op.ADD], "Tensor stitch failed"

# def test_nested_stitch_op():
#     input1 = Tensor([1, 2, 3, 4])
#     input2 = Tensor([4, 5, 6, 7])
#     input3 = Tensor([8, 9, 10, 11])

#     builder = GraphBuilder()
#     x = builder.add(input1, input2)
#     result = builder.mul(x, input3)

#     stitch = Stitch(result)
#     assert [node.op for node in stitch.topo_sort()] == [Op.INPUT, Op.INPUT, Op.ADD, Op.INPUT, Op.MUL], "Nested stitch failed"

# def test_nested_stitch_shape():
#     input1 = Tensor([1, 2, 3, 4])
#     input2 = Tensor([4, 5, 6, 7])
#     input3 = Tensor([8, 9, 10, 11])

#     builder = GraphBuilder()
#     x = builder.add(input1, input2)
#     result = builder.mul(x, input3)

#     stitch = Stitch(result)
#     assert [node.shape for node in stitch.topo_sort()] == [(4,), (4,), (4,), (4,), (4,)], "Nested stitch shape mismatch"

# def test_op_with_scalar():
#     input1 = 5
#     input2 = Tensor([5, 6, 7, 8])
#     input3 = Tensor([9, 10, 11, 12])

#     builder = GraphBuilder()
#     x = builder.add(input1, input2)
#     result = builder.mul(x, input3)

#     stitch = Stitch(result)
#     assert [node.op for node in stitch.topo_sort()] == [Op.CONST, Op.INPUT, Op.ADD, Op.INPUT, Op.MUL], "Nested stitch with scalar value failed"


def test_deep_chain_has_no_recursion_limit():
    from mu.stitch.stitch import Stitch
    from mu.tensor.tensor import Tensor

    x = Tensor([1.0])
    for _ in range(5000):
        x = x + 1.0
    topo = Stitch(x.node).topo_sort()
    assert len(topo) == 1 + 5000 * 2  # INPUT plus one CONST+ADD per step
    assert topo[-1] is x.node


def test_topo_order_inputs_first():
    from mu.stitch.stitch import Stitch
    from mu.tensor.tensor import Tensor

    a = Tensor([1.0, 2.0])
    b = Tensor([3.0, 4.0])
    out = (a + b) * a
    topo = Stitch(out.node).topo_sort()
    pos = {id(n): i for i, n in enumerate(topo)}
    for node in topo:
        for inp in node.inputs:
            assert pos[id(inp)] < pos[id(node)]
    assert topo[-1] is out.node
    assert topo.count(a.node) == 1
