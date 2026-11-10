"""Matmul tuning: tile/thread choice and the scheduled compile/plan helpers."""

import os
import sys
import time

from mu.backends.protocol import NeedsTuning
from mu.device import CpuAllocator
from mu.kernel_ir import MATMUL_DEFAULT_TILES, MatmulSchedule

from . import runtime
from .lower import _kernel_inputs, lower

_MATMUL_TILE_CHOICES = ((16, 16, 16), (32, 32, 32), (64, 64, 32))
_MATMUL_DEFAULT_TILES = MATMUL_DEFAULT_TILES
_MATMUL_TUNE_MIN_WORK = 1_000_000
_TILE_CHOICE_CACHE: dict = {}
_MATMUL_TUNE_LOG: dict = {}

# R4: GCD row-split threading (Apple Silicon only). Serial elsewhere.
# Env: MU_THREADS (default: all host CPUs, 0/1 forces serial),
# MU_THREAD_MIN_WORK (min MACs, default 8M so t1 stays serial).
# Defaulting to every CPU measured 24% faster than the old 4 on t2
# (124 vs 154 ms/step); the P-core-only split left the E cores idle.
_THREAD_DEFAULT = min(max(1, os.cpu_count() or 1), 16)
_THREAD_MIN_WORK_DEFAULT = 8_000_000
# Keep the platform check out of `if sys.platform ...`: mypy narrows
# `sys.platform` to the target OS and would call the rest unreachable on Linux.
_IS_DARWIN: bool = sys.platform == "darwin"


def _matmul_dims(kernel):
    mm = getattr(kernel, "matmul", None)
    if mm is not None:
        return mm.m, mm.n, mm.k, mm.batch_shape
    return kernel.m, kernel.n, kernel.k, kernel.batch_shape


def _kernel_buffers(kernel):
    if getattr(kernel, "matmul", None) is not None:
        return [b.buffer for b in kernel.inputs]
    return [b.buffer for b in _kernel_inputs(kernel)]


def _matmul_thread_count(kernel) -> int:
    """Thread chunks for one matmul, 1 means serial.

    Apple Silicon (darwin) only; other platforms always return 1 so the
    GCD path never emits there. Thresholded on total MACs so t1-sized
    shapes stay serial; large t2 shapes go parallel.
    """
    if not _IS_DARWIN:
        return 1
    try:
        want = int(os.environ.get("MU_THREADS", str(_THREAD_DEFAULT)))
    except ValueError:
        return 1
    if want <= 1:
        return 1
    try:
        min_work = int(
            os.environ.get("MU_THREAD_MIN_WORK", str(_THREAD_MIN_WORK_DEFAULT))
        )
    except ValueError:
        min_work = _THREAD_MIN_WORK_DEFAULT
    m, n, k, batch = _matmul_dims(kernel)
    out_numel = m * n
    rows = m
    for d in batch:
        out_numel *= d
        rows *= d
    if out_numel * k < min_work:
        return 1
    if rows <= 1:
        return 1
    return min(want, rows)


def _compile_scheduled(kernel, tiles, nthreads, allocator=None):
    kernel.schedule = MatmulSchedule("tuned", tiles, nthreads)
    return runtime.CompiledKernel(
        kernel, runtime.compile_source(lower(kernel)), allocator=allocator
    )


def _choose_tiles(kernel):
    """Tile choice without compiling: cached winner, default, or timed search.

    Raises NeedsTuning when a timed search is required, since timing needs
    real buffers. Callers without buffers (e.g. ahead-of-time planning) fall
    back to a path that has them.
    """
    m, n, k, _batch = _matmul_dims(kernel)
    shape_key = (m, n, k, kernel.out_dtype.kind, kernel.out_dtype.bits)
    tiles = _TILE_CHOICE_CACHE.get(shape_key)
    if tiles is None:
        if m * n * k < _MATMUL_TUNE_MIN_WORK:
            tiles = _MATMUL_DEFAULT_TILES
            _MATMUL_TUNE_LOG[shape_key] = {"skipped": "small", "winner": tiles}
        elif os.environ.get("MU_TUNE", "0") != "1":
            # Fast default; timed search is opt-in (MU_TUNE=1), never on
            # the first-use path. Matches the standard shape: an untuned
            # default with opt-in autotuning.
            tiles = _MATMUL_DEFAULT_TILES
            _MATMUL_TUNE_LOG[shape_key] = {
                "skipped": "tuning disabled",
                "winner": tiles,
            }
        else:
            raise NeedsTuning(shape_key)
        _TILE_CHOICE_CACHE[shape_key] = tiles
    return tiles


def _tune_tiles(kernel):
    m, n, k, _batch = _matmul_dims(kernel)
    shape_key = (m, n, k, kernel.out_dtype.kind, kernel.out_dtype.bits)
    buffers = _kernel_buffers(kernel)
    timed = []
    for choice in _MATMUL_TILE_CHOICES:
        cc = _compile_scheduled(kernel, choice, 1)
        best = min(_time_run(cc, buffers) for _ in range(2))
        timed.append((best, choice))
    timed.sort(key=lambda t: t[0])
    tiles = timed[0][1]
    _MATMUL_TUNE_LOG[shape_key] = {
        "tiles": [t for _, t in timed],
        "times": [t for t, _ in timed],
        "winner": tiles,
    }
    _TILE_CHOICE_CACHE[shape_key] = tiles
    return tiles


def compile_matmul_kernel(kernel, allocator: CpuAllocator | None = None):
    """Choose the schedule, lower, and compile one unified matmul kernel."""
    nthreads = _matmul_thread_count(kernel)
    try:
        tiles = _choose_tiles(kernel)
    except NeedsTuning:
        tiles = _tune_tiles(kernel)
    return _compile_scheduled(kernel, tiles, nthreads, allocator)


def plan_matmul_kernel(kernel):
    """Choose the schedule and lower one matmul kernel without compiling."""
    nthreads = _matmul_thread_count(kernel)
    tiles = _choose_tiles(kernel)
    kernel.schedule = MatmulSchedule("tuned", tiles, nthreads)
    return kernel, lower(kernel)


def _time_run(compiled, buffers):
    t0 = time.perf_counter()
    compiled.run(buffers)
    return time.perf_counter() - t0
