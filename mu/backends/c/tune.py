"""Matmul tuning and in-process caching: tiles, thread count, caches."""

import os
import sys
import time

from mu.backends.protocol import NeedsTuning
from mu.device import CpuAllocator
from mu.kernel_ir import MATMUL_DEFAULT_TILES, build_matmul

from . import runtime
from .lower import _epilogue_key, _kernel_inputs, _prologue_key, lower_matmul

_MATMUL_TILE_CHOICES = ((16, 16, 16), (32, 32, 32), (64, 64, 32))
_MATMUL_DEFAULT_TILES = MATMUL_DEFAULT_TILES
_MATMUL_TUNE_MIN_WORK = 1_000_000
_MATMUL_CACHE: dict = {}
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
    if kernel.out_numel * kernel.k < min_work:
        return 1
    total_rows = kernel.m
    for d in kernel.batch_shape:
        total_rows *= d
    if total_rows <= 1:
        return 1
    return min(want, total_rows)


def _compile_matmul_kernel(kernel, tiles, allocator=None, in_dtypes=None, nthreads=1):
    return runtime.CompiledMatmul(
        kernel,
        runtime.compile_source(lower_matmul(kernel, tiles, nthreads)),
        tiles,
        allocator=allocator,
        in_dtypes=in_dtypes,
    )


def _choose_tiles(kernel):
    """Tile choice without compiling: cached winner, default, or timed search.

    Raises NeedsTuning when a timed search is required, since timing needs
    real buffers. Callers without buffers (e.g. ahead-of-time planning) fall
    back to a path that has them.
    """
    shape_key = (
        kernel.m,
        kernel.n,
        kernel.k,
        kernel.out_dtype.kind,
        kernel.out_dtype.bits,
    )
    tiles = _TILE_CHOICE_CACHE.get(shape_key)
    if tiles is None:
        if kernel.m * kernel.n * kernel.k < _MATMUL_TUNE_MIN_WORK:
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


def _kernel_in_dtypes(kernel):
    return [(b.buffer.dtype.kind, b.buffer.dtype.bits) for b in _kernel_inputs(kernel)]


def _tune_tiles(kernel):
    shape_key = (
        kernel.m,
        kernel.n,
        kernel.k,
        kernel.out_dtype.kind,
        kernel.out_dtype.bits,
    )
    buffers = [b.buffer for b in _kernel_inputs(kernel)]
    in_dtypes = _kernel_in_dtypes(kernel)
    timed = []
    for choice in _MATMUL_TILE_CHOICES:
        cc = _compile_matmul_kernel(kernel, choice, in_dtypes=in_dtypes)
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


def _matmul_cache_key(kernel, nthreads, in_dtypes):
    """In-process key for one compiled matmul.

    Includes the bound input dtypes: the same (m, n, k, strides) with
    different operand dtypes (e.g. bool vs float) compiles to a different
    function signature, so they must never share an artifact. A bool buffer
    bound where floats are expected reads out of bounds (or silently
    misreads, in the other order).
    """
    return (
        kernel.m,
        kernel.n,
        kernel.k,
        kernel.out_dtype.kind,
        kernel.out_dtype.bits,
        tuple(kernel.a.strides),
        kernel.a.offset,
        tuple(kernel.b.strides),
        kernel.b.offset,
        kernel.a is kernel.b,
        _epilogue_key(kernel),
        _prologue_key(kernel),
        tuple(kernel.batch_shape),
        nthreads,
        tuple(in_dtypes),
    )


def compile_matmul_auto(
    nodes, terminal, resolve_input, allocator: CpuAllocator | None = None
):
    kernel = build_matmul(list(nodes), terminal, resolve_input)
    nthreads = _matmul_thread_count(kernel)
    in_dtypes = runtime._bound_input_dtypes(list(nodes), resolve_input)
    key = _matmul_cache_key(kernel, nthreads, in_dtypes)
    if key in _MATMUL_CACHE:
        return _MATMUL_CACHE[key]

    try:
        tiles = _choose_tiles(kernel)
    except NeedsTuning:
        tiles = _tune_tiles(kernel)

    compiled = _compile_matmul_kernel(kernel, tiles, allocator, in_dtypes, nthreads)
    _MATMUL_CACHE[key] = compiled
    return compiled


def _time_run(compiled, buffers):
    t0 = time.perf_counter()
    compiled.run(buffers)
    return time.perf_counter() - t0


def plan_matmul(nodes, terminal, resolve_input):
    """Lower one matmul group without compiling.

    Returns {"cached": cc} on an in-process cache hit, else {"kernel",
    "tiles", "source", "cache_key"}. Raises NeedsTuning when tile choice
    needs timed runs on real buffers (the caller then uses the legacy
    per-group path, which has them), and UnsupportedKernel exactly where
    compile_matmul_auto would.
    """
    kernel = build_matmul(list(nodes), terminal, resolve_input)
    nthreads = _matmul_thread_count(kernel)
    in_dtypes = runtime._bound_input_dtypes(list(nodes), resolve_input)
    key = _matmul_cache_key(kernel, nthreads, in_dtypes)
    hit = _MATMUL_CACHE.get(key)
    if hit is not None:
        return {"cached": hit}
    tiles = _choose_tiles(kernel)
    return {
        "kernel": kernel,
        "tiles": tiles,
        "source": lower_matmul(kernel, tiles, nthreads),
        "cache_key": key,
        "in_dtypes": in_dtypes,
    }


def cache_matmul(key, compiled):
    """Record a session-built matmul so later runs reuse it in-process."""
    _MATMUL_CACHE[key] = compiled
