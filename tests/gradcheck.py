"""Finite-difference gradcheck shared by the op and component tests."""

import numpy as np

from mu.tensor.tensor import Tensor


def realize_scalar(t):
    from mu.executor.executor import Executor
    from mu.stitch.stitch import Stitch

    return Executor(Stitch(t.node)).run().data[0]


def to_nested(flat, shape):
    if not shape:
        return flat[0]
    n = len(flat) // shape[0]
    return [to_nested(flat[i * n : (i + 1) * n], shape[1:]) for i in range(shape[0])]


def flat_of(nested):
    if not isinstance(nested, list):
        return [nested]
    out = []
    for item in nested:
        out.extend(flat_of(item))
    return out


def shape_of(nested):
    if not isinstance(nested, list):
        return ()
    return (len(nested),) + shape_of(nested[0])


def gradcheck(f, *inputs, eps=1e-3, tol=1e-2):
    shapes = [shape_of(v) for v in inputs]
    ts = [Tensor(v, requires_grad=True) for v in inputs]
    out = f(*ts)
    assert out.shape == (), f"gradcheck needs a scalar output, got {out.shape}"
    out.backward()
    analytic = [
        np.asarray(ts[i].grad.data, dtype=np.float64) for i in range(len(inputs))
    ]

    numeric = []
    for i, values in enumerate(inputs):
        flat = [float(v) for v in flat_of(values)]
        num = []
        for j in range(len(flat)):
            up = list(flat)
            dn = list(flat)
            up[j] += eps
            dn[j] -= eps
            args_up = [
                Tensor(
                    to_nested(
                        up if k == i else [float(v) for v in flat_of(inputs[k])],
                        shapes[k],
                    )
                )
                for k in range(len(inputs))
            ]
            args_dn = [
                Tensor(
                    to_nested(
                        dn if k == i else [float(v) for v in flat_of(inputs[k])],
                        shapes[k],
                    )
                )
                for k in range(len(inputs))
            ]
            num.append(
                (realize_scalar(f(*args_up)) - realize_scalar(f(*args_dn))) / (2 * eps)
            )
        numeric.append(np.asarray(num, dtype=np.float64).reshape(shapes[i]))

    for a, n in zip(analytic, numeric):
        assert np.allclose(a.reshape(n.shape), n, rtol=tol, atol=tol), f"{a} vs {n}"
