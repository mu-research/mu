"""Run the named workloads and print one evidence report.

Timing, launches, and peak memory come from `bench/compare.py` in fresh
processes, matching the recorded numbers. Compiled coverage (interpreter
nodes) is a test gate, not a timing report: see
`tests/test_compilation_coverage.py`.

Usage:
    uv run python bench/report.py
    uv run python bench/report.py tiny-lm t1 --cold
    uv run python bench/report.py --json
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
MODES = {
    "tiny-lm": "tiny-lm-train",
    "t1": "t1-mu-train",
    "t2": "t2-mu-train",
}


def run_one(name: str, cold: bool) -> dict[str, Any]:
    env = dict(os.environ)
    if cold:
        env["COLD"] = "1"
    proc = subprocess.run(
        [sys.executable, str(REPO / "bench" / "compare.py"), "run-one", MODES[name]],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"{name} failed:\n{proc.stderr.strip()}")
    lines = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    return json.loads(lines[-1])


def summarize(name: str, raw: dict[str, Any]) -> dict[str, Any]:
    spec = raw.get("spec", {})
    steps = spec.get("steps")
    warm_s = raw.get("warm_s")
    warm_ms = 1000.0 * warm_s / steps if warm_s is not None and steps else None
    return {
        "workload": name,
        "cold_s": raw.get("cold_s"),
        "warm_s": warm_s,
        "warm_ms_per_step": warm_ms,
        "forward_launches": raw.get("forward_launches"),
        "forward_peak_live_bytes": raw.get("forward_peak_live_bytes"),
        "backward_peak_live_bytes": raw.get("backward_peak_live_bytes"),
        "loss_first": raw.get("loss_first"),
        "loss_last": raw.get("loss_last"),
        "spec": spec,
    }


def _fmt(value: Any, width: int, spec: str) -> str:
    if value is None:
        return f"{'-':>{width}}"
    return f"{value:{spec}}".rjust(width)


def print_table(rows: list[dict[str, Any]]) -> None:
    header = (
        f"{'workload':10} {'cold_s':>8} {'warm_s':>8} {'ms/step':>8} "
        f"{'fwd_launch':>10} {'fwd_peak':>10} {'loss':>19}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        loss = (
            f"{row['loss_first']:.4f} -> {row['loss_last']:.4f}"
            if row["loss_first"] is not None
            else "-"
        )
        print(
            f"{row['workload']:10} "
            f"{_fmt(row['cold_s'], 8, '.3f')} "
            f"{_fmt(row['warm_s'], 8, '.3f')} "
            f"{_fmt(row['warm_ms_per_step'], 8, '.2f')} "
            f"{_fmt(row['forward_launches'], 10, 'd')} "
            f"{_fmt(row['forward_peak_live_bytes'], 10, 'd')} "
            f"{loss:>19}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "workloads",
        nargs="*",
        choices=list(MODES),
        default=[],
        help="workloads to run (default: all)",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument(
        "--cold", action="store_true", help="clear the kernel cache before each run"
    )
    args = parser.parse_args()
    names = args.workloads or list(MODES)
    rows = [summarize(name, run_one(name, args.cold)) for name in names]
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print_table(rows)


if __name__ == "__main__":
    main()
