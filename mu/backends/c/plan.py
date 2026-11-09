"""Planning: lower a group without compiling, for session bundling."""

from mu.kernel_ir import build_kernel, build_pad

from .lower import lower, lower_pad


def plan_group(nodes, terminal, resolve_input):
    """Lower one fused group without compiling.

    Returns (kernel, source) so a session can bundle many groups into one
    shared library before compiling once. Raises UnsupportedKernel exactly
    where compile_group would.
    """
    kernel = build_kernel(list(nodes), terminal, resolve_input)
    return kernel, lower(kernel)


def plan_reduction(nodes, terminal, resolve_input):
    """Lower one sum/max group without compiling: (kernel, source)."""
    kernel = build_kernel(list(nodes), terminal, resolve_input)
    return kernel, lower(kernel)


def plan_pad(nodes, terminal, resolve_input):
    """Lower one pad group without compiling: (kernel, source)."""
    kernel = build_pad(list(nodes), terminal, resolve_input)
    return kernel, lower_pad(kernel)
