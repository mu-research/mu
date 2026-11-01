# from tensor.tensor import Tensor
# from stitch.stitch import GraphBuilder, Stitch, Op
# from executor.executor import Executor
# import pytest

# """
# NEED TO ADD TESTS
# - Broadcasting
# - Scalars
# - Different dimensional broadcasting
# - Negative values
# - Division edge cases
# """


# def test_add_executor():
#     input1 = Tensor([1, 2, 3, 4])
#     input2 = Tensor([5, 6, 7, 8])

#     builder = GraphBuilder()
#     result = builder.add(input1, input2)

#     stitch = Stitch(result)
#     executor = Executor(stitch)
#     out = executor.run()
#     assert out.data == [6, 8, 10, 12], "Add operation result mismatch"

# def test_sub_executor():
#     input1 = Tensor([1, 2, 3, 4])
#     input2 = Tensor([5, 6, 7, 8])

#     builder = GraphBuilder()
#     result = builder.sub(input1, input2)

#     stitch = Stitch(result)
#     executor = Executor(stitch)
#     out = executor.run()
#     assert out.data == [-4, -4, -4, -4], "Sub operation result mismatch"

# def test_mul_executor():
#     input1 = Tensor([1, 2, 3, 4])
#     input2 = Tensor([5, 6, 7, 8])

#     builder = GraphBuilder()
#     result = builder.mul(input1, input2)

#     stitch = Stitch(result)
#     executor = Executor(stitch)
#     out = executor.run()
#     assert out.data == [5, 12, 21, 32], "Mul operation result mismatch"

# def test_div_executor():
#     input1 = Tensor([1, 2, 3, 4])
#     input2 = Tensor([5, 6, 7, 8])

#     builder = GraphBuilder()
#     result = builder.div(input1, input2)

#     stitch = Stitch(result)
#     executor = Executor(stitch)
#     out = executor.run()
#     assert out.data == pytest.approx([0.2, 0.3333333333, 0.4285714286, 0.5]), "Div operation result mismatch"

# def test_multi_op_executor():
#     input1 = 5
#     input2 = Tensor([5, 6, 7, 8])
#     input3 = Tensor([9, 10, 11, 12])
#     input4 = Tensor([5, 10, 15, 20])
#     input5 = 2

#     builder = GraphBuilder()
#     add = builder.add(input1, input2)
#     mul = builder.mul(add, input3)
#     sub = builder.sub(mul, input4)
#     result = builder.div(sub, input5)

#     stitch = Stitch(result)
#     executor = Executor(stitch)
#     out = executor.run()
#     assert out.data == [42.5, 50.0, 58.5, 68.0], "Multi-op result mismatch"
