"""Probe: one fused attention-core kernel vs the composed path.

Bench-only experiment for Stage 3.0. It answers one question before any region
IR work: on this CPU, does a single kernel (QK -> online softmax -> PV) beat the
composed sequence of kernels on time and memory at medium sequence length?

This is not the Stage 3 implementation. It has no mask, no backward, no
scheduler integration, and lives in `bench/` only. The fused peak is reported
as allocated bytes: the kernel allocates q, k, v, and out, and keeps one row
block in registers, so no S x S tensor is ever created.

The kernel blocks query rows (`--block`) so a k/v tile is reused across the
block. Measured at S=1024, block sizes 1-64 change time by under 7%: the kernel
is compute-bound, not traffic-bound. It also times the composed matmuls
separately so the serial softmax tail is visible.

Usage:
    uv run python bench/fused_probe.py --check
    uv run python bench/fused_probe.py --seq 256 512 1024
    uv run python bench/fused_probe.py --threads 1 --block 16
"""

import argparse
import ctypes
import math
import os
import platform
import random
import statistics
import time
from typing import Any

IS_DARWIN = platform.system() == "Darwin"


def _threads(force: int | None = None) -> int:
    if force is not None:
        return force
    try:
        want = int(os.environ.get("PROBE_THREADS", str(os.cpu_count() or 1)))
    except ValueError:
        return 1
    return max(1, min(want, os.cpu_count() or 1))


def source(b: int, h: int, s: int, d: int, threads: int, block: int) -> str:
    """Emit the C source for the fused core, blocked over `block` query rows.

    A block keeps its `k`/`v` tile hot across `block` rows, so k/v traffic
    drops by the block factor instead of being reread per row.
    """
    scale = 1.0 / math.sqrt(d)
    per_bh = (s + block - 1) // block
    lines = [
        "#include <stdint.h>",
        "#include <math.h>",
        f"#define B {b}",
        f"#define H {h}",
        f"#define S {s}",
        f"#define D {d}",
        f"#define BR {block}",
        f"#define PER_BH {per_bh}",
        "#define BLOCKS (B*H*PER_BH)",
        f"#define SCALE {scale!r}f",
        "",
        "static void block_rows(float *out, const float *q, const float *k,",
        "                       const float *v, int bh, int i0, int nr) {",
        "  const float *qb = q + (int64_t)bh * S * D;",
        "  const float *kb = k + (int64_t)bh * S * D;",
        "  const float *vb = v + (int64_t)bh * S * D;",
        "  float *ob = out + (int64_t)bh * S * D;",
        "  float m[BR], l[BR], acc[BR * D];",
        "  for (int r = 0; r < nr; ++r) {",
        "    m[r] = -INFINITY;",
        "    l[r] = 0.0f;",
        "    for (int dd = 0; dd < D; ++dd) acc[r * D + dd] = 0.0f;",
        "  }",
        "  for (int j = 0; j < S; ++j) {",
        "    const float *kj = kb + (int64_t)j * D;",
        "    const float *vj = vb + (int64_t)j * D;",
        "    for (int r = 0; r < nr; ++r) {",
        "      const float *qr = qb + (int64_t)(i0 + r) * D;",
        "      float sc = 0.0f;",
        "      for (int dd = 0; dd < D; ++dd) sc += qr[dd] * kj[dd];",
        "      sc *= SCALE;",
        "      if (sc > m[r]) {",
        "        float corr = expf(m[r] - sc);",
        "        l[r] *= corr;",
        "        for (int dd = 0; dd < D; ++dd) acc[r * D + dd] *= corr;",
        "        m[r] = sc;",
        "      }",
        "      float p = expf(sc - m[r]);",
        "      l[r] += p;",
        "      for (int dd = 0; dd < D; ++dd) acc[r * D + dd] += p * vj[dd];",
        "    }",
        "  }",
        "  for (int r = 0; r < nr; ++r) {",
        "    float inv = 1.0f / l[r];",
        "    float *o = ob + (int64_t)(i0 + r) * D;",
        "    for (int dd = 0; dd < D; ++dd) o[dd] = acc[r * D + dd] * inv;",
        "  }",
        "}",
        "",
        "static void run_block(float *out, const float *q, const float *k,",
        "                      const float *v, int64_t t) {",
        "  int bh = (int)(t / PER_BH);",
        "  int bi = (int)(t - (int64_t)bh * PER_BH);",
        "  int i0 = bi * BR;",
        "  int nr = S - i0;",
        "  if (nr > BR) nr = BR;",
        "  block_rows(out, q, k, v, bh, i0, nr);",
        "}",
        "",
    ]
    if threads > 1 and IS_DARWIN:
        lines += [
            "#include <dispatch/dispatch.h>",
            "typedef struct { float *out; const float *q; const float *k;",
            "                 const float *v; int64_t total; int64_t chunk; } ctx_t;",
            "static void worker(void *p, size_t t) {",
            "  ctx_t *c = (ctx_t *)p;",
            "  int64_t r0 = (int64_t)t * c->chunk;",
            "  int64_t r1 = r0 + c->chunk;",
            "  if (r1 > c->total) r1 = c->total;",
            "  for (int64_t r = r0; r < r1; ++r)",
            "    run_block(c->out, c->q, c->k, c->v, r);",
            "}",
            "",
            "void kernel(float *out, const float *q, const float *k, const float *v) {",
            "  ctx_t c = {out, q, k, v, BLOCKS, (BLOCKS + "
            + str(threads)
            + " - 1) / "
            + str(threads)
            + "};",
            "  dispatch_apply_f("
            + str(threads)
            + ", dispatch_get_global_queue(0, 0), &c, worker);",
            "}",
        ]
    else:
        lines += [
            "void kernel(float *out, const float *q, const float *k, const float *v) {",
            "  for (int64_t t = 0; t < BLOCKS; ++t) run_block(out, q, k, v, t);",
            "}",
        ]
    return "\n".join(lines) + "\n"


def build(b: int, h: int, s: int, d: int, threads: int, block: int):
    from mu.backends.c.runtime import compile_source

    lib = compile_source(source(b, h, s, d, threads, block))
    fn = lib.kernel
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    fn.restype = None
    return fn


def _buffers(b: int, h: int, s: int, d: int):
    from mu.device import CpuAllocator

    n = b * h * s * d
    alloc = CpuAllocator()
    data = []
    for _ in range(4):
        raw = alloc.alloc(n * 4)
        data.append((raw, (ctypes.c_float * n).from_buffer(raw)))
    return data


def _run(fn, arrays) -> None:
    out, q, k, v = arrays
    fn(out, q, k, v)


def bench_point(
    b: int, h: int, s: int, d: int, threads: int, block: int
) -> dict[str, Any]:
    fn = build(b, h, s, d, threads, block)
    bufs = _buffers(b, h, s, d)
    arrays = [arr for _, arr in bufs]
    _run(fn, arrays)
    _run(fn, arrays)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        _run(fn, arrays)
        times.append(time.perf_counter() - t0)
    allocated = 4 * b * h * s * d * 4
    return {
        "s": s,
        "threads": threads,
        "block": block,
        "warm_s": statistics.median(times),
        "allocated_bytes": allocated,
    }


def composed_core_point(b: int, h: int, s: int, d: int, threads: int) -> dict[str, Any]:
    """The composed attention core only: QK -> softmax -> PV (no projections)."""
    from mu.dtype import dtypes
    from mu.executor.interpreter import CompileSession, Executor
    from mu.scheduler import Scheduler
    from mu.stitch import Stitch
    from mu.tensor.core import Tensor

    os.environ["MU_THREADS"] = str(threads)
    n = b * h * s * d
    q = Tensor.from_bytes(bytes(n * 4), (b, h, s, d), dtypes.float32)
    k = Tensor.from_bytes(bytes(n * 4), (b, h, s, d), dtypes.float32)
    v = Tensor.from_bytes(bytes(n * 4), (b, h, s, d), dtypes.float32)
    scale = 1.0 / math.sqrt(d)
    out = (q * scale).matmul(k.permute(0, 1, 3, 2)).softmax(dim=3).matmul(v)
    stitch = Stitch(out.node)
    candidates = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    session = CompileSession()
    ex.plan_into(candidates, frozenset(), None, session)
    session.compile()
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        ex.run_candidates(candidates, backend="c", session=session)
        times.append(time.perf_counter() - t0)
    return {
        "s": s,
        "threads": threads,
        "groups": len(candidates),
        "launches": ex.stats["launches"],
        "warm_s": statistics.median(times),
        "peak_live_bytes": ex.peak_live_bytes,
    }


def composed_matmul_point(
    b: int, h: int, s: int, d: int, threads: int
) -> dict[str, Any]:
    """Time only the two matmuls of the composed core (QK and PV)."""
    from mu.dtype import dtypes
    from mu.executor.interpreter import CompileSession, Executor
    from mu.scheduler import Scheduler
    from mu.stitch import Stitch
    from mu.tensor.core import Tensor

    os.environ["MU_THREADS"] = str(threads)
    n = b * h * s * d
    q = Tensor.from_bytes(bytes(n * 4), (b, h, s, d), dtypes.float32)
    k = Tensor.from_bytes(bytes(n * 4), (b, h, s, d), dtypes.float32)
    v = Tensor.from_bytes(bytes(n * 4), (b, h, s, d), dtypes.float32)
    p = Tensor.from_bytes(bytes(b * h * s * s * 4), (b, h, s, s), dtypes.float32)
    scale = 1.0 / math.sqrt(d)
    qk = (q * scale).matmul(k.permute(0, 1, 3, 2))
    pv = p.matmul(v)
    stitch = Stitch([qk.node, pv.node])
    candidates = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    session = CompileSession()
    ex.plan_into(candidates, frozenset(), None, session)
    session.compile()
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        ex.run_candidates(candidates, backend="c", session=session)
        times.append(time.perf_counter() - t0)
    return {"s": s, "threads": threads, "warm_s": statistics.median(times)}


def check() -> None:
    """Validate the fused core against the composed core on small random data."""
    from mu.scheduler import Scheduler
    from mu.stitch import Stitch
    from mu.executor.interpreter import Executor
    from mu.tensor.core import Tensor

    b, h, s, d = 2, 2, 8, 8
    rng = random.Random(1)
    data = [
        [
            [[rng.uniform(-1.0, 1.0) for _ in range(d)] for _ in range(s)]
            for _ in range(h)
        ]
        for _ in range(b)
    ]
    q = Tensor(data)
    k = Tensor(data)
    v = Tensor(data)
    scale = 1.0 / math.sqrt(d)
    ref = (q * scale).matmul(k.permute(0, 1, 3, 2)).softmax(dim=3).matmul(v)
    stitch = Stitch(ref.node)
    ex = Executor(stitch)
    got_ref = ex.run_candidates(Scheduler(stitch).schedule(), backend="c").data

    fn = build(b, h, s, d, 1, 4)
    import ctypes as ct

    n = b * h * s * d
    outs = []
    for _ in range(4):
        raw = bytearray(n * 4)
        arr = (ct.c_float * n).from_buffer(raw)
        outs.append(arr)
    flat = [x for bb in data for hh in bb for row in hh for x in row]
    for arr in outs[1:]:
        for i, val in enumerate(flat):
            arr[i] = val
    fn(outs[0], outs[1], outs[2], outs[3])
    got = list(outs[0])
    want = list(got_ref)
    diff = max(abs(a - b) for a, b in zip(got, want))
    print(f"max |fused - composed| = {diff:.3e}")
    if diff > 2e-5:
        raise SystemExit("fused core disagrees with the composed path")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="validate against composed"
    )
    parser.add_argument("--seq", type=int, nargs="*", default=[256, 512, 1024])
    parser.add_argument("--b", type=int, default=8)
    parser.add_argument("--h", type=int, default=8)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument(
        "--block", type=int, default=32, help="query rows per fused block"
    )
    parser.add_argument("--max-gib", type=float, default=8.0)
    args = parser.parse_args()
    if args.block < 1:
        parser.error("--block must be at least 1")

    if args.check:
        check()
        return

    threads = _threads(args.threads)
    print(
        f"fused probe: B={args.b} H={args.h} D={args.d} threads={threads} "
        f"block={args.block} host={platform.processor() or platform.machine()}\n"
    )
    header = (
        f"{'S':>6} {'composed ms':>12} {'matmul ms':>10} {'tail ms':>9} "
        f"{'fused ms':>9} {'fused MiB':>10} {'speed':>7} {'mem x':>7}"
    )
    print(header)
    print("-" * len(header))
    for s in args.seq:
        estimate = 4 * args.b * args.h * s * s * 4 / 2**30
        if estimate > args.max_gib:
            print(f"{s:>6} skipped (composed estimate {estimate:.1f} GiB)")
            continue
        fused = bench_point(args.b, args.h, s, args.d, threads, args.block)
        comp = composed_core_point(args.b, args.h, s, args.d, threads)
        mm = composed_matmul_point(args.b, args.h, s, args.d, threads)
        c_ms = 1000.0 * comp["warm_s"]
        mm_ms = 1000.0 * mm["warm_s"]
        f_ms = 1000.0 * fused["warm_s"]
        c_mib = comp["peak_live_bytes"] / 2**20
        f_mib = fused["allocated_bytes"] / 2**20
        print(
            f"{s:>6} {c_ms:>12.2f} {mm_ms:>10.2f} {c_ms - mm_ms:>9.2f} "
            f"{f_ms:>9.2f} {f_mib:>10.2f} {c_ms / f_ms:>7.2f} {c_mib / f_mib:>7.2f}  "
            f"(composed {comp['groups']} groups/{comp['launches']} launches)"
        )


if __name__ == "__main__":
    main()
