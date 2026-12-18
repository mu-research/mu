"""One lowering entry for every group kind, shared by plan and compile.

Planning and compiling must produce identical sources. Keeping build-and-lower
in one place is what stops the two paths from drifting: `plan_group` returns the
pair, `compile_group` compiles it.
"""

from mu.backends.protocol import NeedsTuning
from mu.kernel_ir import build_kernel

from .lower import lower


def lower_group(nodes, terminal, resolve_input):
    """Build and lower one group into `(kernel, source)`.

    `source` is None when a matmul needs the timed tile search: timing needs
    real buffers, so the compiler retries that kernel with
    `tune.compile_matmul_kernel`. Every other case lowers here, so plan and
    compile share one build and one emitter call.
    """
    kernel = build_kernel(list(nodes), terminal, resolve_input)
    from . import tune

    if kernel.matmul is not None:
        try:
            return tune.lower_matmul_kernel(kernel)
        except NeedsTuning:
            return kernel, None
    threads = tune.element_thread_count(kernel)
    return kernel, lower(kernel, threads=threads)
