"""Cold-start breakdown: where does first-use compile time actually go?

Run: uv run python bench/cold_breakdown.py
Env: REF_BATCH (default 32), REF_STEPS (default 5)

Measurement only; no behavior changes. Runs the reference training loop with
a fresh kernel cache while patching the C backend in-process to split cold
time into clang subprocess / ctypes load / source I/O / kernel-IR build +
lowering / execution. Groups by kernel kind (fused, matmul, sum) and reports
unique-kernel counts, so Phase 10 knows which lever matters.

Numbers are a snapshot of one machine/compiler; rerun for a fresh baseline.
Cold is bimodal on macOS (per-file dylib scan: ~80 ms base, 3.1 s stalls),
so run this 3x and compare medians rather than trusting a single sample.
"""

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

CACHE = os.path.join(tempfile.gettempdir(), "mu_cold_breakdown")
shutil.rmtree(CACHE, ignore_errors=True)
os.environ["MU_KERNEL_CACHE"] = CACHE
os.environ.setdefault("MU_TUNE", "0")

import bench.compare as B  # noqa: E402
from mu.backends.c import runtime, tune  # noqa: E402
from mu.executor.interpreter import CompileSession, Executor, ReplayCache  # noqa: E402
from mu.scheduler import Scheduler  # noqa: E402
from mu.stitch import Stitch  # noqa: E402
from mu.tensor.core import Tensor  # noqa: E402


def _shape(terminal):
    try:
        return tuple(int(d) for d in terminal.shape)
    except Exception:  # noqa: BLE001 - symbolic dims: keep a readable label
        return tuple(str(d) for d in terminal.shape)


T: dict = {
    "cs_calls": 0,
    "cs_unique": 0,
    "cs_hits": 0,
    "cs_wall": 0.0,
    "cs_subprocess": 0.0,
    "cs_load": 0.0,
    "buildlower": 0.0,
    "kinds": {},
}
current = {"kind": "other", "shape": ()}


def _rec(kind):
    return T["kinds"].setdefault(
        kind,
        {
            "calls": 0,
            "unique": 0,
            "wall": 0.0,
            "cs_wall": 0.0,
            "subprocess": 0.0,
            "load": 0.0,
            "shapes": {},
        },
    )


def _so_path(source):
    key = hashlib.sha256(source.encode()).hexdigest()
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    return os.path.join(runtime.cache_dir(), key + ext)


orig_cs = runtime.compile_source


def timed_cs(source):
    existed = os.path.exists(_so_path(source))
    sub0, load0 = T["cs_subprocess"], T["cs_load"]
    t0 = time.perf_counter()
    try:
        return orig_cs(source)
    finally:
        wall = time.perf_counter() - t0
        kind = current["kind"]
        rec = _rec(kind)
        T["cs_calls"] += 1
        T["cs_wall"] += wall
        rec["calls"] += 1
        rec["cs_wall"] += wall
        if existed:
            T["cs_hits"] += 1
        else:
            T["cs_unique"] += 1
            rec["unique"] += 1
            rec["subprocess"] += T["cs_subprocess"] - sub0
            rec["load"] += T["cs_load"] - load0
            rec["shapes"][current["shape"]] = rec["shapes"].get(current["shape"], 0) + 1


orig_run = subprocess.run


def timed_run(*a, **k):
    t0 = time.perf_counter()
    try:
        return orig_run(*a, **k)
    finally:
        T["cs_subprocess"] += time.perf_counter() - t0


orig_cdll = ctypes.CDLL


def timed_cdll(*a, **k):
    t0 = time.perf_counter()
    try:
        return orig_cdll(*a, **k)
    finally:
        T["cs_load"] += time.perf_counter() - t0


def wrap(module, name, kind):
    orig = getattr(module, name)

    def inner(nodes, terminal, resolve, *a, **k):
        prev = current["kind"], current["shape"]
        current["kind"], current["shape"] = kind, _shape(terminal)
        cs0 = T["cs_wall"]
        t0 = time.perf_counter()
        try:
            return orig(nodes, terminal, resolve, *a, **k)
        finally:
            wall = time.perf_counter() - t0
            T["buildlower"] += wall - (T["cs_wall"] - cs0)
            _rec(kind)["wall"] += wall
            current["kind"], current["shape"] = prev

    return inner


runtime.compile_source = timed_cs  # type: ignore[misc]
subprocess.run = timed_run
ctypes.CDLL = timed_cdll  # type: ignore[misc, assignment]
runtime.compile_group = wrap(runtime, "compile_group", "fused")
tune.compile_matmul_auto = wrap(tune, "compile_matmul_auto", "matmul")
runtime.compile_reduction = wrap(runtime, "compile_reduction", "reduction")

orig_bundle = runtime.bundle_and_load
bundle_sources_per_call: list = []


def timed_bundle(sources):
    bundle_sources_per_call.append(len(sources))
    t0 = time.perf_counter()
    try:
        return orig_bundle(sources)
    finally:
        T["cs_calls"] += 1
        T["cs_wall"] += time.perf_counter() - t0


runtime.bundle_and_load = timed_bundle  # type: ignore[method-assign]


def cc_spawn_floor():
    from mu.device.cpu import CpuCompiler

    cc = CpuCompiler._compiler()
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        subprocess.run([cc, "--version"], capture_output=True)
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    np = B._numpy()
    s = B._ref_spec()
    steps = int(os.environ.get("REF_STEPS", "5"))
    d = B._ref_data(np, s["b"])
    x = B._mu_tensor(np, d["x"])
    t = B._mu_tensor(np, d["t"])
    ws = [B._mu_tensor(np, w) for w in d["ws"]]
    bs = [B._mu_tensor(np, b) for b in d["bs"]]
    cache = ReplayCache()
    updates = CompileSession()
    losses = []
    t0 = time.perf_counter()
    for _ in range(steps):
        for p in (*ws, *bs):
            p.zero_grad()
        y = B._ref_forward(x, ws, bs, s["alpha"])
        loss = ((y - t) * (y - t)).sum() / float(s["b"] * s["out"])
        loss.backward(replay=cache)
        stitch = Stitch(loss.node)
        losses.append(
            Executor(stitch)
            .run_candidates(Scheduler(stitch).schedule(), backend="c", replay=cache)
            .data[0]
        )
        updated = Tensor.detach_all(
            [(p - s["lr"] * p.grad) for p in (*ws, *bs)], updates
        )
        ws, bs = updated[: len(ws)], updated[len(ws) :]
    wall = time.perf_counter() - t0
    assert losses[-1] < losses[0], losses

    import glob

    ext = ".dylib" if sys.platform == "darwin" else ".so"
    bundle_files = sorted(glob.glob(os.path.join(CACHE, "bundles", "*" + ext)))
    legacy_files = sorted(glob.glob(os.path.join(CACHE, "*" + ext)))

    overhead = T["cs_wall"] - T["cs_subprocess"] - T["cs_load"]
    other = wall - T["cs_wall"] - T["buildlower"]
    out = {
        "batch": s["b"],
        "steps": steps,
        "total_wall_s": wall,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "kernels": {
            "calls": T["cs_calls"],
            "unique_compiled": T["cs_unique"],
            "cache_hits": T["cs_hits"],
            "bundles": len(bundle_sources_per_call),
            "bundle_sizes": bundle_sources_per_call,
            "bundle_files_written": len(bundle_files),
            "legacy_files_written": len(legacy_files),
        },
        "compile_s": {
            "total": T["cs_wall"],
            "clang_subprocess": T["cs_subprocess"],
            "ctypes_load": T["cs_load"],
            "source_io_hash": overhead,
        },
        "build_lower_s": T["buildlower"],
        "execution_other_s": other,
        "cc_spawn_floor_s": cc_spawn_floor(),
        "by_kind": {
            kind: {
                "unique": r["unique"],
                "calls": r["calls"],
                "wall_s": r["wall"],
                "clang_s": r["subprocess"],
                "shapes": {str(k): v for k, v in sorted(r["shapes"].items())},
            }
            for kind, r in T["kinds"].items()
        },
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
