"""Fused-region evidence for the attention core: composed vs region.

Measures the unprojected self-attention core over `(B, H, S, D)` with zero
inputs: scheduled groups, launches, executor peak live bytes, and warm time
(min of `--runs`, after one warmup). Forward measures `out`; train measures
`loss = (out * dout).sum()` plus every `q/k/v` gradient graph. Composed
disables the policy seam; region uses the default policy (and enables the
fused backward in train mode).

Usage:
    uv run python bench/region.py
    uv run python bench/region.py --seq 256 512 1024 --mode train
    uv run python bench/region.py --mode forward --b 8 --h 8 --d 64
"""

import argparse
import json
import math
import time
from typing import Any

from mu import regions
from mu.dtype import dtypes
from mu.executor.interpreter import CompileSession, Executor
from mu.scheduler import Scheduler
from mu.stitch import Stitch
from mu.tensor.autograd import grad_expressions
from mu.tensor.core import Tensor


def _zeros(b: int, h: int, s: int, d: int, requires_grad: bool = False) -> Tensor:
    return Tensor.from_bytes(
        b"\x00" * (b * h * s * d * 4),
        (b, h, s, d),
        dtypes.float32,
        requires_grad=requires_grad,
    )


def run_point(
    b: int,
    h: int,
    s: int,
    d: int,
    mode: str,
    region: bool,
    runs: int,
    min_seq: int | None = None,
) -> dict[str, Any]:
    old = regions.should_fuse_region
    old_min = regions.ATTENTION_MIN_SEQ
    if min_seq is not None:
        regions.ATTENTION_MIN_SEQ = min_seq
    if not region:
        regions.should_fuse_region = lambda *a, **k: False
    try:
        grad = mode == "train"
        q, k, v = (_zeros(b, h, s, d, requires_grad=grad) for _ in range(3))
        scores = (q * (1.0 / math.sqrt(d))).matmul(k.permute(0, 1, 3, 2))
        out = scores.softmax(dim=3).matmul(v)
        if mode == "forward":
            roots = [out.node]
        else:
            dout = _zeros(b, h, s, d)
            loss = (out * dout).sum()
            grads = grad_expressions(loss, backend="c" if region else None)
            roots = [loss.node] + [g.node for g in grads.values()]
        stitch = Stitch(roots)
        candidates = Scheduler(stitch).schedule()
        ex = Executor(stitch)
        session = CompileSession()
        ex.plan_into(candidates, frozenset(), None, session)
        session.compile()
        ex.run_candidates(candidates, backend="c", session=session)
        warm = float("inf")
        for _ in range(runs):
            t0 = time.perf_counter()
            ex.run_candidates(candidates, backend="c", session=session)
            warm = min(warm, time.perf_counter() - t0)
        return {
            "mode": mode,
            "policy": "region" if region else "composed",
            "s": s,
            "groups": len(candidates),
            "launches": ex.stats["launches"],
            "regions": [
                type(c.region).__name__ for c in candidates if c.region is not None
            ],
            "peak_live_bytes": ex.peak_live_bytes,
            "peak_mib": ex.peak_live_bytes / 2**20,
            "warm_ms": warm * 1000.0,
        }
    finally:
        regions.should_fuse_region = old
        regions.ATTENTION_MIN_SEQ = old_min


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, nargs="*", default=[256, 512, 1024])
    parser.add_argument("--mode", choices=("forward", "train"), default="train")
    parser.add_argument("--b", type=int, default=8)
    parser.add_argument("--h", type=int, default=8)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--min-seq",
        type=int,
        default=None,
        help="override ATTENTION_MIN_SEQ for crossover measurements",
    )
    parser.add_argument(
        "--policy", choices=("both", "composed", "region"), default="both"
    )
    args = parser.parse_args()
    policies = (True, False) if args.policy == "both" else (args.policy == "region",)
    for s in args.seq:
        for region in policies:
            row = run_point(
                args.b,
                args.h,
                s,
                args.d,
                args.mode,
                region,
                args.runs,
                min_seq=args.min_seq,
            )
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
