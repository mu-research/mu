"""Manual decode benchmark: full recompute vs cached CompiledDecode.

Named workload `tiny-lm-decode`: decoder-only LM, batch 1, prompt 8 tokens,
8 decode tokens, d_model 32, 4 heads, d_ff 64, 2 blocks, vocab 64,
max_seq_len 32, deterministic seed 3. Runs a warm timing loop (median wall time
per token) and records compile/commit/allocation counters plus process RSS.

Usage:
    uv run python bench/decode.py --all
    uv run python bench/decode.py --backend c --mode cached
    uv run python bench/decode.py --backend metal --mode recompute --json
"""

from __future__ import annotations

import argparse
import json
import random
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

PROMPT = [3, 7, 11, 2, 9, 4, 15, 6]
DECODE_TOKENS = [1, 2, 3, 4, 5, 6, 7, 8]
SEED = 3


def _build_model():
    from mu.nn import TransformerLM

    random.seed(SEED)
    return TransformerLM(64, 32, 4, 64, 2, 32)


def _compile_count(backend: str) -> int:
    from mu.backends import get_backend

    return int(getattr(get_backend(backend), "compile_count", 0))


def _cmd_commits(backend: str) -> int:
    if backend != "metal":
        return 0
    from mu.backends import get_backend

    return int(getattr(get_backend("metal"), "cmd_buffer_commits", 0))


def _run_forward(model, ids: list[int], backend: str, cache=None, pos: int = 0):
    from mu.executor import Executor
    from mu.scheduler import Scheduler
    from mu.stitch import Stitch
    from mu.tensor import inference_mode
    from mu.tensor.core import Tensor

    with inference_mode():
        logits = model(Tensor([ids]), cache=cache, pos=pos)
    stitch = Stitch(logits.node)
    groups = Scheduler(stitch, backend=backend).schedule()
    ex = Executor(stitch, backend=backend, allow_f32_reduction_accum=True)
    out = ex.run_candidates(groups, backend=backend)
    return ex, out, logits


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def run_case(backend: str, mode: str, repeats: int) -> dict[str, Any]:
    from mu import CompiledDecode
    from mu.dtype import dtypes
    from mu.nn import StandardKVCache
    from mu.tensor import inference_mode
    from mu.tensor.core import Tensor

    model = _build_model()
    steps = len(DECODE_TOKENS)
    max_live = None
    interp_nodes = 0
    metal_fallbacks = 0
    capture_compiles = None
    replay_allocs = None
    steady_replay_allocs = None
    staging_copies = None
    state_bytes = None
    decode_compiles = None
    steady_compiles = None
    commits_per_token = None

    if mode == "cached":
        cache = StandardKVCache(2, 1, 4, 8, 32, dtype=dtypes.float32, backend=backend)
        state_bytes = sum(t.buffer.nbytes for pair in cache._states for t in pair)
        prefill_ex, _, _ = _run_forward(model, PROMPT, backend, cache=cache, pos=0)
        interp_nodes += prefill_ex.interp_nodes
        metal_fallbacks += prefill_ex.metal_fallbacks
        capture_before = _compile_count(backend)
        decode = CompiledDecode(model, cache, batch_size=1, backend=backend)
        capture_compiles = _compile_count(backend) - capture_before
        # First decode pass: counter deltas are measured before warm timing.
        compile_before = _compile_count(backend)
        commits_before = _cmd_commits(backend)
        with inference_mode():
            for token in DECODE_TOKENS:
                decode.step(Tensor([[token]], dtype=dtypes.int32))
        decode_compiles = _compile_count(backend) - compile_before
        commits_per_token = (_cmd_commits(backend) - commits_before) / steps
        replay_allocs = decode.program.replay_allocs
        staging_copies = decode.program.runner.staging_copies
        first_allocs = replay_allocs
        # Warm timing repeats: reset cache, prefill, then time decode steps.
        warm_compiles_before = _compile_count(backend)
        times: list[float] = []
        for _ in range(repeats):
            cache.reset()
            _run_forward(model, PROMPT, backend, cache=cache, pos=0)
            t0 = time.perf_counter()
            with inference_mode():
                for token in DECODE_TOKENS:
                    decode.step(Tensor([[token]], dtype=dtypes.int32))
            times.append((time.perf_counter() - t0) / steps)
        steady_compiles = _compile_count(backend) - warm_compiles_before
        steady_replay_allocs = decode.program.replay_allocs - first_allocs
        ms_per_token = statistics.median(times) * 1000.0
    elif mode == "recompute":
        compile_before = _compile_count(backend)
        commits_before = _cmd_commits(backend)
        seq = list(PROMPT)
        first_live = 0
        for token in DECODE_TOKENS:
            seq.append(token)
            ex, _, _ = _run_forward(model, seq, backend)
            first_live = max(first_live, ex.peak_live_bytes)
            interp_nodes += ex.interp_nodes
            metal_fallbacks += ex.metal_fallbacks
        decode_compiles = _compile_count(backend) - compile_before
        commits_per_token = (_cmd_commits(backend) - commits_before) / steps
        max_live = first_live
        warm_compiles_before = _compile_count(backend)
        times = []
        for _ in range(repeats):
            seq = list(PROMPT)
            t0 = time.perf_counter()
            for token in DECODE_TOKENS:
                seq.append(token)
                ex, _, _ = _run_forward(model, seq, backend)
                max_live = max(max_live, ex.peak_live_bytes)
                interp_nodes += ex.interp_nodes
                metal_fallbacks += ex.metal_fallbacks
            times.append((time.perf_counter() - t0) / steps)
        steady_compiles = _compile_count(backend) - warm_compiles_before
        steady_replay_allocs = None
        ms_per_token = statistics.median(times) * 1000.0
    else:
        raise ValueError(mode)

    return {
        "workload": "tiny-lm-decode",
        "backend": backend,
        "mode": mode,
        "prompt_len": len(PROMPT),
        "decode_tokens": steps,
        "repeats": repeats,
        "warm_ms_per_token": ms_per_token,
        "tokens_per_s": 1000.0 / ms_per_token,
        "capture_compile_count": capture_compiles,
        "decode_compile_count": decode_compiles,
        "steady_compile_count": steady_compiles,
        "replay_allocs": replay_allocs,
        "steady_replay_allocs": steady_replay_allocs,
        "cmd_buffer_commits_per_token": commits_per_token,
        "staging_copies": staging_copies,
        "interp_nodes": interp_nodes,
        "metal_fallbacks": metal_fallbacks,
        "peak_live_bytes": max_live,
        "state_bytes": state_bytes,
        "peak_rss_bytes": _peak_rss_bytes(),
    }


def _all_cases(repeats: int) -> list[dict[str, Any]]:
    cases = [
        (backend, mode)
        for backend in ("c", "metal")
        for mode in ("recompute", "cached")
    ]
    rows = []
    for backend, mode in cases:
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__)),
                "--backend",
                backend,
                "--mode",
                mode,
                "--repeats",
                str(repeats),
                "--json",
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise SystemExit(f"{backend}/{mode} failed:\n{proc.stderr.strip()}")
        rows.append(json.loads(proc.stdout))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("c", "metal"), default="c")
    parser.add_argument("--mode", choices=("recompute", "cached"), default="cached")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.all:
        rows = _all_cases(args.repeats)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for row in rows:
                print(json.dumps(row))
        return
    row = run_case(args.backend, args.mode, args.repeats)
    print(json.dumps(row, indent=2) if args.json else json.dumps(row))


if __name__ == "__main__":
    main()
