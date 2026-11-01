"""Backend seam: the executor talks to the protocol, not to `backends.c`.

Structural pin for `docs/notes/CODE_ORGANIZATION.md` Debt 1.
"""

import numpy as np

from mu.backends import Backend, NeedsTuning
from mu.backends import c as c_backend
from mu.executor.executor import Executor
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor


def test_c_backend_implements_the_protocol():
    assert isinstance(c_backend.CBackend(), Backend)
    assert issubclass(NeedsTuning, Exception)
    assert c_backend.NeedsTuning is NeedsTuning


def test_executor_uses_the_injected_backend():
    class CountingBackend(c_backend.CBackend):
        def __init__(self):
            self.calls = []

        def plan_group(self, nodes, terminal, resolve_input):
            self.calls.append("plan_group")
            return super().plan_group(nodes, terminal, resolve_input)

        def plan_matmul(self, nodes, terminal, resolve_input):
            self.calls.append("plan_matmul")
            return super().plan_matmul(nodes, terminal, resolve_input)

    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    out_t = a.matmul(b) * 2.0 + a
    stitch = Stitch(out_t.node)
    backend = CountingBackend()
    ex = Executor(stitch, backend=backend)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    assert backend.calls, "executor did not use the injected backend"
    base = np.array([[1.0, 2.0], [3.0, 4.0]])
    other = np.array([[5.0, 6.0], [7.0, 8.0]])
    assert np.allclose(
        np.asarray(out.data, dtype=np.float64).reshape(out.shape),
        (base @ other) * 2.0 + base,
    )


def test_compile_session_uses_the_injected_backend():
    class CountingBackend(c_backend.CBackend):
        def __init__(self):
            self.bundles = 0

        def bundle_and_load(self, sources):
            self.bundles += 1
            return super().bundle_and_load(sources)

    from mu.executor.executor import CompileSession

    session = CompileSession(backend=CountingBackend())
    assert session.backend.bundles == 0
    session.compile()  # nothing planned: no bundle
    assert session.backend.bundles == 0
