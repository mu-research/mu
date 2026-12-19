"""Replay cache: reuse compiled artifacts for structurally identical graphs."""

from mu.scheduler import Scheduler


class ReplayCache:
    """Skips Region build/lowering and compilation for structurally identical graphs.

    Records per-group compiled artifacts on first run; on later runs with a
    matching fingerprint, rebinds fresh buffers and reruns without rebuilding.
    Any structural mismatch (shapes, dtypes, consts, strides, symbolic dims)
    falls back to the full path.
    """

    def __init__(self):
        self.plans = {}
        self.hits = 0
        self.misses = 0

    def run(self, stitch, backend="c"):
        from .interpreter import Executor  # lazy: no import cycle at module load

        groups = Scheduler(stitch, backend=backend).schedule()
        ex = Executor(stitch)
        out = ex.run_candidates(groups, backend=backend, replay=self)
        return out, ex
