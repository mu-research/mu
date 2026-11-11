"""Planning: lower a group without compiling, for session bundling."""

from mu.kernel_ir import build_kernel

from . import tune
from .lower import lower


def plan_group(nodes, terminal, resolve_input):
    """Lower one group without compiling.

    Returns (kernel, source) so a session can bundle many groups into one
    shared library before compiling once. Raises UnsupportedKernel exactly
    where compile_group would.
    """
    kernel = build_kernel(list(nodes), terminal, resolve_input)
    if kernel.matmul is not None:
        return tune.plan_matmul_kernel(kernel)
    return kernel, lower(kernel)
