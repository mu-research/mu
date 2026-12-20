"""Stage 3.0 baseline: composed attention vs sequence length.

Runs one subprocess per sequence length, records scheduled groups, launches,
peak live bytes, and warm time, then fits the scaling law.

The point is the shape of the curve, not the biggest number: peak live for the
composed path should grow as `B*H*S^2` (log-log slope 2). That measured slope
is what makes an S=2048/4096 prediction honest instead of assumed.

Usage:
    uv run python bench/stage3.py
    uv run python bench/stage3.py --seq 64 128 256 512 1024 --json out.json
    uv run python bench/stage3.py --mode train --seq 128 256 512
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
DEFAULT_SEQ = (64, 128, 256, 512, 1024)
# Peak live holds a few full S x S tensors (scores, shifted, probabilities).
# Used only to refuse obviously-too-big points before allocating; the measured
# value replaces it in the report.
ESTIMATE_LIVE = 4


def estimate_gib(b: int, h: int, s: int, d: int, copies: int) -> float:
    score = b * h * s * s * 4
    small = 4 * b * s * h * d * 4
    return (copies * score + small) / 2**30


def run_point(b: int, h: int, s: int, d: int, mode: str) -> dict[str, Any]:
    env = dict(os.environ)
    env.update(ATT_B=str(b), ATT_H=str(h), ATT_S=str(s), ATT_D=str(d), ATT_MODE=mode)
    proc = subprocess.run(
        [sys.executable, str(REPO / "bench" / "compare.py"), "run-one", "attention"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"attention S={s} failed:\n{proc.stderr.strip()}")
    lines = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    return json.loads(lines[-1])


def fit_loglog(points: list[tuple[float, float]]) -> tuple[float, float]:
    """Least-squares slope/intercept of log(y) against log(x)."""
    xs = [math.log(x) for x, _ in points]
    ys = [math.log(y) for _, y in points]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
    return slope, my - slope * mx


def fit_quadratic(seqs: list[int], values: list[float]) -> tuple[float, float]:
    """Least-squares fit of y = a*S^2 + c (the composed path's shape)."""
    xs = [float(s * s) for s in seqs]
    n = len(xs)
    mx, my = sum(xs) / n, sum(values) / n
    denom = sum((x - mx) ** 2 for x in xs)
    a = sum((x - mx) * (y - my) for x, y in zip(xs, values)) / denom
    return a, my - a * mx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, nargs="*", default=list(DEFAULT_SEQ))
    parser.add_argument("--b", type=int, default=8)
    parser.add_argument("--h", type=int, default=8)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--mode", choices=("forward", "train"), default="forward")
    parser.add_argument("--max-gib", type=float, default=8.0)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for s in args.seq:
        estimate = estimate_gib(args.b, args.h, s, args.d, ESTIMATE_LIVE)
        if estimate > args.max_gib:
            print(f"S={s}: skipped (estimated {estimate:.1f} GiB > {args.max_gib})")
            continue
        raw = run_point(args.b, args.h, s, args.d, args.mode)
        prefix = "train" if args.mode == "train" else "forward"
        peak = raw[f"{prefix}_peak_live_bytes"]
        score_bytes = args.b * args.h * s * s * 4
        row = {
            "s": s,
            "groups": raw[f"{prefix}_groups"],
            "launches": raw[f"{prefix}_launches"],
            "peak_live_bytes": peak,
            "warm_ms": 1000.0 * raw[f"{prefix}_warm_s"],
            "s_x_s_buffers": peak / score_bytes if score_bytes else 0.0,
        }
        rows.append(row)
        print(
            f"S={s:5d}  groups={row['groups']:3d}  launches={row['launches']:3d}  "
            f"peak={peak / 2**20:9.2f} MiB  k={row['s_x_s_buffers']:5.2f}  "
            f"warm={row['warm_ms']:9.2f} ms"
        )

    if len(rows) >= 3:
        seqs = [r["s"] for r in rows]
        peak_a, peak_c = fit_quadratic(seqs, [r["peak_live_bytes"] for r in rows])
        time_a, time_c = fit_quadratic(seqs, [r["warm_ms"] for r in rows])
        peak_log_slope, _ = fit_loglog([(r["s"], r["peak_live_bytes"]) for r in rows])
        time_log_slope, _ = fit_loglog([(r["s"], r["warm_ms"]) for r in rows])
        per_s2 = args.b * args.h * 4
        print(f"\npeak live: {peak_a:.1f} B/S^2 + {peak_c / 2**20:.2f} MiB")
        print(f"  implied live S x S buffers: {peak_a / per_s2:.2f}")
        print(f"  log-log slope (diagnostic): {peak_log_slope:.3f}")
        print(f"warm time: {time_a:.4f} ms/S^2 + {time_c:.2f} ms")
        print(f"  log-log slope (diagnostic): {time_log_slope:.3f}")
        predicted = {}
        for s in (2048, 4096):
            gib = (peak_a * s * s + peak_c) / 2**30
            predicted[s] = gib
            print(f"predicted S={s}: peak live {gib:.2f} GiB")
        rows.append(
            {
                "fit": {
                    "peak_bytes_per_s2": peak_a,
                    "peak_intercept_bytes": peak_c,
                    "live_s_s_buffers": peak_a / per_s2,
                    "peak_loglog_slope": peak_log_slope,
                    "time_ms_per_s2": time_a,
                    "time_intercept_ms": time_c,
                    "time_loglog_slope": time_log_slope,
                    "predicted_2048_gib": predicted[2048],
                    "predicted_4096_gib": predicted[4096],
                }
            }
        )

    if args.json:
        args.json.write_text(json.dumps(rows, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
