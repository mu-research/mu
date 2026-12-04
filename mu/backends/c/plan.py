"""Planning: lower a group without compiling, for session bundling."""

from mu.backends.protocol import NeedsTuning

from .group import lower_group


def plan_group(nodes, terminal, resolve_input):
    """Lower one group without compiling.

    Returns (kernel, source) so a session can bundle many groups into one
    shared library before compiling once. Raises `UnsupportedKernel` exactly
    where compiling would, and `NeedsTuning` when a matmul needs the timed tile
    search (which needs real buffers).
    """
    kernel, source = lower_group(nodes, terminal, resolve_input)
    if source is None:
        raise NeedsTuning("matmul needs the timed tile search")
    return kernel, source
