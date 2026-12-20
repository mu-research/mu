"""Region IR slice 1: node validation and the CPU C lowering (differential)."""

import ctypes
import platform

import pytest

from mu.backends.c.region import lower_region
from mu.backends.c.runtime import compile_source
from mu.dtype import dtypes
from mu.region_ir import (
    Axis,
    Buffer,
    Const,
    Elem,
    For,
    Index,
    Let,
    Load,
    Matmul,
    Reduce,
    Ref,
    Region,
    Store,
)
from mu.stitch import Op

F32 = dtypes.float32


def _run(region: Region, **inputs: list[float]):
    src = lower_region(region)
    fn = compile_source(src).kernel
    arrays = []
    for buf in region.buffers:
        vals = inputs.get(buf.name, [0.0] * buf.numel)
        assert len(vals) == buf.numel
        arrays.append((ctypes.c_float * buf.numel)(*vals))
    fn.argtypes = [ctypes.POINTER(ctypes.c_float)] * len(region.buffers)
    fn.restype = None
    fn(*arrays)
    return {buf.name: list(arr) for buf, arr in zip(region.buffers, arrays)}, src


def _plain(name: str, numel: int, space: str = "global") -> Buffer:
    return Buffer(name, (numel,), (1,), F32, space=space)


# --- node validation -------------------------------------------------------


def test_axis_validation():
    with pytest.raises(ValueError, match="extent"):
        Axis("i", 0)
    with pytest.raises(ValueError, match="kind"):
        Axis("i", 4, kind="bad")
    with pytest.raises(ValueError, match="tile"):
        Axis("i", 4, tile=0)
    assert Axis("i", 4, kind="parallel", tile=2).tile == 2


def test_buffer_validation():
    with pytest.raises(ValueError, match="rank"):
        Buffer("x", (2, 2), (1,), F32)
    with pytest.raises(ValueError, match="space"):
        Buffer("x", (2,), (1,), F32, space="shared")
    with pytest.raises(ValueError, match="stride"):
        Buffer("x", (2,), (1.0,), F32)


def test_region_n_outputs_validation():
    x = _plain("x", 4)
    assert Region("r", buffers=(x,)).n_outputs == 1
    with pytest.raises(ValueError, match="n_outputs"):
        Region("r", buffers=(x,), n_outputs=0)
    with pytest.raises(ValueError, match="exceeds"):
        Region("r", buffers=(x,), n_outputs=2)
    with pytest.raises(ValueError, match="exceeds"):
        Region("r", n_outputs=1)


def test_region_buffer_spaces_and_unique_names():
    scratch = _plain("s", 4, space="scratchpad")
    with pytest.raises(ValueError, match="global"):
        Region("r", buffers=(_plain("x", 4), scratch))
    with pytest.raises(ValueError, match="scratchpad"):
        Region(
            "r",
            buffers=(_plain("x", 4),),
            scratch=(_plain("s", 4, space="global"),),
        )
    with pytest.raises(ValueError, match="duplicate"):
        Region("r", buffers=(_plain("x", 4), _plain("x", 4)))


def test_for_rejects_reduction_axis():
    with pytest.raises(ValueError, match="Reduce"):
        For(Axis("c", 4, kind="reduction"))


def test_reduce_validation():
    with pytest.raises(ValueError, match="kind"):
        Reduce("s", Op.ADD, Axis("c", 4, "reduction"), Const(1.0, F32), F32, F32)
    with pytest.raises(ValueError, match="reduction"):
        Reduce("s", Op.SUM, Axis("c", 4, "serial"), Const(1.0, F32), F32, F32)


def test_elem_validation():
    with pytest.raises(ValueError, match="elementwise"):
        Elem(Op.MATMUL, (Const(1.0, F32),), F32)
    with pytest.raises(ValueError, match="args"):
        Elem(Op.ADD, (Const(1.0, F32),), F32)
    with pytest.raises(ValueError, match="args"):
        Elem(Op.EXP, (Const(1.0, F32), Const(2.0, F32)), F32)


def _mm(a, b, c, m=2, n=2, k=2, **kwargs):
    defaults = {
        "a_index": Index(),
        "b_index": Index(),
        "c_index": Index(),
        "a_strides": (2, 1),
        "b_strides": (2, 1),
        "c_strides": (2, 1),
        "acc_dtype": F32,
    }
    defaults.update(kwargs)
    return Matmul(a, b, c, m, n, k, **defaults)


def test_matmul_stage_validation():
    a = Buffer("a", (2, 2), (2, 1), F32)
    b = Buffer("b", (2, 2), (2, 1), F32)
    c = Buffer("c", (2, 2), (2, 1), F32)
    with pytest.raises(ValueError, match="k"):
        _mm(a, b, c, k=0)
    with pytest.raises(ValueError, match="a_strides"):
        _mm(a, b, c, a_strides=(1,))
    with pytest.raises(ValueError, match="b_strides"):
        _mm(a, b, c, b_strides=(1, "x"))


def test_matmul_stage_accumulates():
    a = Buffer("a", (2, 2), (2, 1), F32)
    b = Buffer("b", (2, 2), (2, 1), F32)
    c = Buffer("c", (2, 2), (2, 1), F32)
    stage = _mm(a, b, c)
    region = Region("r", buffers=(a, b, c), body=(stage,))
    got, src = _run(
        region,
        a=[1.0, 2.0, 3.0, 4.0],
        b=[5.0, 6.0, 7.0, 8.0],
        c=[10.0, 0.0, 0.0, 10.0],
    )
    # a@b = [[19, 22], [43, 50]]; c starts with a diagonal 10.
    assert got["c"] == pytest.approx([29.0, 22.0, 43.0, 60.0])
    assert "mu_mm_acc" in src


def test_matmul_transposed_operand_via_strides():
    a = Buffer("a", (2, 3), (3, 1), F32)
    b = Buffer("b", (2, 3), (3, 1), F32)
    c = Buffer("c", (2, 2), (2, 1), F32)
    stage = _mm(
        a,
        b,
        c,
        m=2,
        n=2,
        k=3,
        a_strides=(3, 1),
        b_strides=(1, 3),
        c_strides=(2, 1),
    )
    region = Region("r", buffers=(a, b, c), body=(stage,))
    got, _ = _run(
        region,
        a=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        b=[1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
        c=[0.0] * 4,
    )
    assert got["c"] == pytest.approx([4.0, 5.0, 10.0, 11.0])


# --- lowering: tile + scratchpad ------------------------------------------


def test_tiled_copy_with_scratchpad():
    x = _plain("x", 8)
    out = _plain("out", 8)
    tile = _plain("tile", 4, space="scratchpad")
    body = (
        For(
            Axis("t", 2, kind="parallel", tile=1),
            (
                For(
                    Axis("i", 4),
                    (
                        Store(
                            tile,
                            Index((("i", 1),)),
                            Load(x, Index((("t", 4), ("i", 1)))),
                        ),
                    ),
                ),
                For(
                    Axis("j", 4, kind="parallel", tile=4),
                    (
                        Store(
                            out,
                            Index((("t", 4), ("j", 1))),
                            Elem(
                                Op.MUL,
                                (
                                    Load(tile, Index((("j", 1),))),
                                    Const(2.0, F32),
                                ),
                                F32,
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    region = Region("scaled", buffers=(x, out), scratch=(tile,), body=body)
    got, src = _run(region, x=[float(i) for i in range(1, 9)])
    assert got["out"] == [float(2 * i) for i in range(1, 9)]
    assert "float tile[4];" in src


# --- lowering: reductions and let/ref -------------------------------------


def test_reduction_then_div_by_ref():
    x = Buffer("x", (3, 4), (4, 1), F32)
    out = Buffer("out", (3,), (1,), F32)
    body = (
        For(
            Axis("r", 3, kind="parallel"),
            (
                Reduce(
                    "total",
                    Op.SUM,
                    Axis("c", 4, kind="reduction"),
                    Load(x, Index((("r", 4), ("c", 1)))),
                    F32,
                    F32,
                ),
                Store(
                    out,
                    Index((("r", 1),)),
                    Elem(
                        Op.DIV,
                        (Ref("total"), Const(4.0, F32)),
                        F32,
                    ),
                ),
            ),
        ),
    )
    region = Region("row_mean", buffers=(x, out), body=body)
    got, src = _run(region, x=[float(i) for i in range(1, 13)])
    assert got["out"] == pytest.approx([2.5, 6.5, 10.5])
    assert "float total_acc = 0;" in src
    assert "float total = (float)total_acc;" in src


def test_max_reduction_and_acc_dtype():
    x = Buffer("x", (2, 3), (3, 1), F32)
    out = Buffer("out", (2,), (1,), F32)
    body = (
        For(
            Axis("r", 2),
            (
                Reduce(
                    "m",
                    Op.MAX,
                    Axis("c", 3, kind="reduction"),
                    Load(x, Index((("r", 3), ("c", 1)))),
                    F32,
                    dtypes.float64,
                ),
                Store(out, Index((("r", 1),)), Ref("m")),
            ),
        ),
    )
    region = Region("row_max", buffers=(x, out), body=body)
    got, src = _run(region, x=[-5.0, -1.0, -3.0, 2.0, 7.0, 4.0])
    assert got["out"] == [-1.0, 7.0]
    assert "double m_acc = -INFINITY;" in src
    assert "float m = (float)m_acc;" in src


# --- lowering: broadcast, lets, unary, scalar -----------------------------


def test_broadcast_add_and_let():
    x = Buffer("x", (3, 4), (4, 1), F32)
    bias = Buffer("bias", (4,), (1,), F32)
    out = Buffer("out", (3, 4), (4, 1), F32)
    total = Elem(
        Op.ADD,
        (
            Load(x, Index((("r", 4), ("c", 1)))),
            Load(bias, Index((("c", 1),))),
        ),
        F32,
    )
    body = (
        For(
            Axis("r", 3),
            (
                For(
                    Axis("c", 4),
                    (
                        Let("sum", total),
                        Store(out, Index((("r", 4), ("c", 1))), Ref("sum")),
                    ),
                ),
            ),
        ),
    )
    region = Region("add_bias", buffers=(x, bias, out), body=body)
    got, _ = _run(
        region, x=[float(i) for i in range(12)], bias=[10.0, 20.0, 30.0, 40.0]
    )
    want = [float(i) + [10.0, 20.0, 30.0, 40.0][i % 4] for i in range(12)]
    assert got["out"] == pytest.approx(want)


def test_unary_and_scalar_store():
    out = Buffer("out", (), (), F32)
    body = (
        Store(
            out,
            Index(),
            Elem(
                Op.SQRT,
                (Elem(Op.ADD, (Const(1.0, F32), Const(8.0, F32)), F32),),
                F32,
            ),
        ),
    )
    region = Region("scalar", buffers=(out,), body=body)
    got, _ = _run(region)
    assert got["out"][0] == pytest.approx(3.0)


# --- scope / validation errors in lowering --------------------------------


def test_undefined_ref_and_axis_raise():
    x = _plain("x", 4)
    out = _plain("out", 4)
    bad_ref = Region(
        "r",
        buffers=(x, out),
        body=(Store(out, Index((("i", 1),)), Ref("missing")),),
    )
    with pytest.raises(ValueError, match="not in scope"):
        lower_region(bad_ref)
    bad_index = Region(
        "r",
        buffers=(x, out),
        body=(Store(out, Index((("i", 1),)), Load(x, Index())),),
    )
    with pytest.raises(ValueError, match="not in scope"):
        lower_region(bad_index)


def test_colliding_and_undeclared_names_raise():
    x = _plain("x", 4)
    out = _plain("out", 4)
    collide = Region(
        "r",
        buffers=(x, out),
        body=(For(Axis("x", 2), ()),),
    )
    with pytest.raises(ValueError, match="collides"):
        lower_region(collide)
    undeclared = Region(
        "r",
        buffers=(out,),
        body=(Store(out, Index((("i", 1),)), Load(x, Index((("i", 1),)))),),
    )
    with pytest.raises(ValueError, match="undeclared"):
        lower_region(undeclared)


def test_let_in_loop_is_scoped():
    x = _plain("x", 4)
    out = _plain("out", 4)
    region = Region(
        "r",
        buffers=(x, out),
        body=(
            For(Axis("i", 4), (Let("t", Load(x, Index((("i", 1),)))),)),
            Store(out, Index((("i", 1),)), Ref("t")),
        ),
    )
    with pytest.raises(ValueError, match="not in scope"):
        lower_region(region)


def test_threaded_region_runs_all_parallel_iterations(monkeypatch):
    monkeypatch.setenv("MU_THREADS", "2")
    x = _plain("x", 8)
    out = _plain("out", 8)
    body = (
        For(
            Axis("t", 8, kind="parallel"),
            (Store(out, Index((("t", 1),)), Load(x, Index((("t", 1),)))),),
        ),
    )
    region = Region("copy", buffers=(out, x), body=body)
    got, src = _run(region, x=[float(i) for i in range(8)])
    assert got["out"] == [float(i) for i in range(8)]
    if platform.system() == "Darwin":
        assert "dispatch_apply_f(8," in src
