"""Mu benchmark harness (+numpy baseline).

Each mode prints one JSON line. `run-all` spawns every mode in a subprocess
and reports wall time + peak RSS (via wait4), so memory numbers are isolated.

  python bench/compare.py run-all

Env: COLD=1 (mu clears its kernel disk cache at startup),
REF_BATCH (reference batch size, default 32).
"""

import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def _numpy():
    import numpy as np

    return np


def _mu_tensor(np, arr, requires_grad=False):
    from mu.dtype import dtypes
    from mu.tensor.core import Tensor

    arr = np.ascontiguousarray(arr)
    return Tensor.from_bytes(
        arr.tobytes(),
        tuple(int(d) for d in arr.shape),
        getattr(dtypes, np.dtype(arr.dtype).name),
        requires_grad=requires_grad,
    )


def mu_b2_w1():
    from mu.executor.interpreter import Executor
    from mu.scheduler import Scheduler
    from mu.stitch import Stitch

    n = 1_000_000
    np = _numpy()
    base = np.arange(n, dtype=np.float32)
    a = _mu_tensor(np, base + 0.0)
    b = _mu_tensor(np, base + 1.0)
    c = _mu_tensor(np, base + 2.0)
    d = _mu_tensor(np, base + 3.0)
    stitch = Stitch((a + b * c + d).node)
    groups = Scheduler(stitch).schedule()

    interp_runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        res = Executor(stitch).run()
        interp_runs.append((time.perf_counter() - t0, res))
    interp, best_res = min(interp_runs, key=lambda t: t[0])
    ex = Executor(stitch)
    cold = _time(lambda: ex.run_candidates(groups, backend="c"))
    steady_runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        res_c = ex.run_candidates(groups, backend="c")
        steady_runs.append((time.perf_counter() - t0, res_c))
    steady, res_c = min(steady_runs, key=lambda t: t[0])
    got = np.asarray(res_c.data, dtype=np.float64)
    want = np.asarray(best_res.data, dtype=np.float64)
    assert got.shape == want.shape and np.allclose(got, want, rtol=1e-4, atol=1e-5)
    return {
        "interp_s": interp,
        "c_cold_s": cold,
        "c_steady_s": steady,
        "c_max_abs_diff": float(np.max(np.abs(got - want))),
    }


def numpy_b2_w1():
    np = _numpy()
    n = 1_000_000
    a = np.arange(n, dtype=np.float32)
    b, c, d = a + 1, a + 2, a + 3

    def run_once():
        (a + b * c + d).sum()

    # force evaluation (numpy is eager already)
    steady = sorted(_time(run_once) for _ in range(5))[0]
    return {"steady_s": steady}


def _block_data(np, s_in=128, s_hid=64, s_batch=256):
    rng = np.random.default_rng(0)
    return {
        "x": rng.standard_normal((s_batch, s_in), dtype=np.float32),
        "w": rng.standard_normal((s_in, s_hid), dtype=np.float32) * 0.1,
        "b": rng.standard_normal((s_hid,), dtype=np.float32) * 0.1,
        "s": 2.0,
    }


def mu_b2_w2():
    from mu.executor.interpreter import Executor
    from mu.scheduler import Scheduler
    from mu.stitch import Stitch

    np = _numpy()
    d = _block_data(np)

    def build():
        x = _mu_tensor(np, d["x"])
        w = _mu_tensor(np, d["w"])
        b = _mu_tensor(np, d["b"])
        return ((x.matmul(w) + b) * d["s"]).sum()

    out = build()
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    interp_runs = []
    for _ in range(2):
        t0 = time.perf_counter()
        res = Executor(stitch).run()
        interp_runs.append((time.perf_counter() - t0, res))
    interp, best_res = min(interp_runs, key=lambda t: t[0])
    ex = Executor(stitch)
    cold = _time(lambda: ex.run_candidates(groups, backend="c"))
    steady_runs = []
    for _ in range(2):
        t0 = time.perf_counter()
        res_c = ex.run_candidates(groups, backend="c")
        steady_runs.append((time.perf_counter() - t0, res_c))
    steady, res_c = min(steady_runs, key=lambda t: t[0])
    got = np.asarray(res_c.data, dtype=np.float64)
    want = np.asarray(best_res.data, dtype=np.float64)
    assert got.shape == want.shape and np.allclose(got, want, rtol=1e-4, atol=1e-5)
    return {
        "interp_s": interp,
        "c_cold_s": cold,
        "c_steady_s": steady,
        "c_launches": ex.stats["c_launches"],
        "c_max_abs_diff": float(np.max(np.abs(got - want))),
    }


def numpy_b2_w2():
    np = _numpy()
    d = _block_data(np)

    def run_once():
        (((d["x"] @ d["w"]) + d["b"]) * d["s"]).sum()

    steady = sorted(_time(run_once) for _ in range(5))[0]
    return {"steady_s": steady}


def _train_data(np):
    rng = np.random.default_rng(1)
    b, i, h, o = 16, 32, 64, 8
    return {
        "x": rng.standard_normal((b, i), dtype=np.float32),
        "t": rng.standard_normal((b, o), dtype=np.float32),
        "w1": (rng.standard_normal((i, h), dtype=np.float32) * 0.1),
        "b1": np.zeros((h,), dtype=np.float32),
        "w2": (rng.standard_normal((h, o), dtype=np.float32) * 0.1),
        "b2": np.zeros((o,), dtype=np.float32),
        "lr": 0.01,
        "steps": 5,
    }


def mu_b3():
    from mu.executor.interpreter import Executor, ReplayCache
    from mu.scheduler import Scheduler
    from mu.stitch import Stitch

    np = _numpy()
    d = _train_data(np)
    x = _mu_tensor(np, d["x"])
    t = _mu_tensor(np, d["t"])
    w1 = _mu_tensor(np, d["w1"])
    b1 = _mu_tensor(np, d["b1"])
    w2 = _mu_tensor(np, d["w2"])
    b2 = _mu_tensor(np, d["b2"])
    lr, steps, n = d["lr"], d["steps"], d["x"].shape[0] * d["t"].shape[1]
    losses = []
    cache = ReplayCache()
    t0 = time.perf_counter()
    for _ in range(steps):
        h = x.matmul(w1) + b1
        y = (h * h).matmul(w2) + b2
        diff = y - t
        loss = (diff * diff).sum() / float(n)
        for p in (w1, b1, w2, b2):
            p.zero_grad()
        loss.backward(replay=cache)
        lstit = Stitch(loss.node)
        losses.append(
            Executor(lstit)
            .run_candidates(Scheduler(lstit).schedule(), backend="c", replay=cache)
            .data[0]
        )
        w1 = (w1 - lr * w1.grad).detach().requires_grad_(True)
        b1 = (b1 - lr * b1.grad).detach().requires_grad_(True)
        w2 = (w2 - lr * w2.grad).detach().requires_grad_(True)
        b2 = (b2 - lr * b2.grad).detach().requires_grad_(True)
    wall = time.perf_counter() - t0
    assert losses[-1] < losses[0], f"mu training did not converge: {losses}"
    return {
        "wall_s": wall,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "replay_hits": cache.hits,
        "replay_misses": cache.misses,
    }


def _time(fn):
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def _ref_spec(batch=None):
    # Locked in the reference workload spec: deep MLP with scaled square + residual adds.
    # Batch is parametric via REF_BATCH (default 32); edge modes pass 1.
    # Phase 9 grows batch until activations dominate params.
    if batch is None:
        batch = int(os.environ.get("REF_BATCH", "32"))
    return {
        "b": batch,
        "in_dim": 128,
        "width": 512,
        "layers": 6,
        "out": 64,
        "alpha": 0.1,
        "lr": 0.05,
        "steps": 5,
    }


def _ref_data(np, batch):
    s = _ref_spec()
    rng = np.random.default_rng(0)
    data = {
        "x": rng.standard_normal((batch, s["in_dim"]), dtype=np.float32),
        "t": rng.standard_normal((batch, s["out"]), dtype=np.float32),
        "ws": [],
        "bs": [],
    }
    widths = [s["in_dim"]] + [s["width"]] * s["layers"] + [s["out"]]
    for fan_in, fan_out in zip(widths[:-1], widths[1:]):
        data["ws"].append(
            (
                rng.standard_normal((fan_in, fan_out), dtype=np.float32)
                / np.sqrt(fan_in)
                * 0.5
            ).astype(np.float32)
        )
        data["bs"].append(np.zeros((fan_out,), dtype=np.float32))
    return data


def _ref_forward(x, ws, bs, alpha):
    n_hidden = len(ws) - 1
    h = x.matmul(ws[0]) + bs[0]
    h = h * h
    for i in range(1, n_hidden):
        h_in = h
        z = h.matmul(ws[i]) + bs[i]
        h = h_in + alpha * (z * z)
    return h.matmul(ws[n_hidden]) + bs[n_hidden]


def mu_ref_train():
    from mu.executor.interpreter import CompileSession, Executor, ReplayCache
    from mu.scheduler import Scheduler
    from mu.stitch import Stitch
    from mu.tensor.core import Tensor

    np = _numpy()
    s = _ref_spec()
    d = _ref_data(np, s["b"])
    x = _mu_tensor(np, d["x"])
    t = _mu_tensor(np, d["t"])
    ws = [_mu_tensor(np, w, requires_grad=True) for w in d["ws"]]
    bs = [_mu_tensor(np, b, requires_grad=True) for b in d["bs"]]
    cache = ReplayCache()
    updates = CompileSession()
    peak_live = 0

    def run_steps():
        nonlocal ws, bs, peak_live
        losses = []
        t0 = time.perf_counter()
        for _ in range(s["steps"]):
            for p in (*ws, *bs):
                p.zero_grad()
            y = _ref_forward(x, ws, bs, s["alpha"])
            n = s["b"] * s["out"]
            loss = ((y - t) * (y - t)).sum() / float(n)
            loss.backward(replay=cache)
            stitch = Stitch(loss.node)
            reader = Executor(stitch)
            losses.append(
                reader.run_candidates(
                    Scheduler(stitch).schedule(), backend="c", replay=cache
                ).data[0]
            )
            peak_live = max(peak_live, reader.peak_live_bytes)
            updated = Tensor.detach_all(
                [(p - s["lr"] * p.grad) for p in (*ws, *bs)], updates
            )
            for p in updated:
                p.requires_grad_(True)
            ws, bs = updated[: len(ws)], updated[len(ws) :]
        return time.perf_counter() - t0, losses

    cold_s, losses = run_steps()
    warm_s, warm_losses = run_steps()
    assert losses[-1] < losses[0], f"ref training did not converge: {losses}"
    return {
        "cold_s": cold_s,
        "warm_s": warm_s,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "warm_loss_last": warm_losses[-1],
        "replay_hits": cache.hits,
        "replay_misses": cache.misses,
        "peak_live_bytes": peak_live,
    }


def mu_ref_edge():
    from mu.executor.interpreter import Executor
    from mu.scheduler import Scheduler
    from mu.stitch import Stitch

    np = _numpy()
    s = _ref_spec(1)
    d = _ref_data(np, s["b"])
    x = _mu_tensor(np, d["x"])
    ws = [_mu_tensor(np, w, requires_grad=True) for w in d["ws"]]
    bs = [_mu_tensor(np, b, requires_grad=True) for b in d["bs"]]

    def run_once():
        y = _ref_forward(x, ws, bs, s["alpha"])
        stitch = Stitch(y.node)
        return Executor(stitch).run_candidates(
            Scheduler(stitch).schedule(), backend="c"
        )

    cold = _time(run_once)
    steady = sorted(_time(run_once) for _ in range(3))[0]
    out = run_once().data
    assert all(np.isfinite(out)), "edge output not finite"
    return {"cold_s": cold, "steady_s": steady, "checksum": float(np.sum(out))}


def _t1_spec():
    return {
        "b": int(os.environ.get("REF_BATCH", 32)),
        "s": 16,
        "d": 64,
        "h": 4,
        "ff": 128,
        "steps": 20,
        "lr": 0.05,
    }


def mu_t1_train():
    """Named workload t1: one pre-norm transformer encoder block, MSE."""
    import random

    from mu.executor.interpreter import Executor
    from mu.nn import MSELoss, SGD, TransformerBlock
    from mu.scheduler import Scheduler
    from mu.stitch import Stitch
    from mu.tensor.core import Tensor

    spec = _t1_spec()
    random.seed(0)
    block = TransformerBlock(spec["d"], spec["h"], spec["ff"])
    x = Tensor.randn(spec["b"], spec["s"], spec["d"])
    target = Tensor.randn(spec["b"], spec["s"], spec["d"])
    loss_fn = MSELoss()
    opt = SGD(block.parameters(), lr=spec["lr"])

    def realize(t):
        stitch = Stitch(t.node)
        ex = Executor(stitch)
        out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
        return out.data, ex

    # Forward metrics from one untimed pass (the step itself no longer
    # realizes the loss separately: backward computes it as a by-product).
    _, fwd_ex = realize(block(x))
    forward_launches = fwd_ex.stats["launches"]
    peak = fwd_ex.peak_live_bytes

    def run_steps():
        losses = []
        t0 = time.perf_counter()
        for _ in range(spec["steps"]):
            opt.zero_grad()
            loss = loss_fn(block(x), target)
            loss.backward(backend="c")
            losses.append(float(loss.item()))
            opt.step()
        return time.perf_counter() - t0, losses

    cold_s, losses = run_steps()
    warm_s, warm_losses = run_steps()
    assert losses[-1] < losses[0], f"t1 did not converge: {losses}"
    return {
        "cold_s": cold_s,
        "warm_s": warm_s,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "warm_loss_last": warm_losses[-1],
        "forward_launches": forward_launches,
        "forward_peak_live_bytes": peak,
        "spec": spec,
    }


def _tiny_lm_spec():
    """Tiny decoder-only LM workload: char-level next-token prediction."""
    return {
        "b": int(os.environ.get("REF_BATCH", 4)),
        "s": int(os.environ.get("TINYLM_SEQ", 32)),
        "d": int(os.environ.get("TINYLM_D", 32)),
        "h": int(os.environ.get("TINYLM_HEADS", 4)),
        "ff": int(os.environ.get("TINYLM_FF", 64)),
        "blocks": int(os.environ.get("TINYLM_BLOCKS", 2)),
        "vocab": int(os.environ.get("TINYLM_VOCAB", 64)),
        "steps": int(os.environ.get("TINYLM_STEPS", 10)),
        "lr": 0.05,
    }


def mu_tiny_lm_train():
    """Named workload tiny-lm: decoder-only transformer, cross-entropy."""
    import random

    from mu.executor.interpreter import Executor
    from mu.nn import CrossEntropyLoss, SGD, TransformerLM
    from mu.scheduler import Scheduler
    from mu.stitch import Stitch
    from mu.tensor.core import Tensor

    spec = _tiny_lm_spec()
    random.seed(0)
    model = TransformerLM(
        spec["vocab"],
        spec["d"],
        spec["h"],
        spec["ff"],
        spec["blocks"],
        spec["s"],
    )
    # Deterministic repeating pattern: learnable, no corpus needed.
    ids = [
        [(i + j) % spec["vocab"] for j in range(spec["s"])] for i in range(spec["b"])
    ]
    x = Tensor(ids)
    t = Tensor([row[1:] + row[:1] for row in ids])
    loss_fn = CrossEntropyLoss()
    opt = SGD(model.parameters(), lr=spec["lr"])

    def realize(t):
        stitch = Stitch(t.node)
        ex = Executor(stitch)
        out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
        return out.data, ex

    _, fwd_ex = realize(model(x))
    forward_launches = fwd_ex.stats["launches"]
    peak = fwd_ex.peak_live_bytes

    def run_steps():
        losses = []
        t0 = time.perf_counter()
        for _ in range(spec["steps"]):
            opt.zero_grad()
            loss = loss_fn(model(x), t)
            loss.backward(backend="c")
            losses.append(float(loss.item()))
            opt.step()
        return time.perf_counter() - t0, losses

    cold_s, losses = run_steps()
    warm_s, warm_losses = run_steps()
    assert losses[-1] < losses[0], f"tiny-lm did not converge: {losses}"
    return {
        "cold_s": cold_s,
        "warm_s": warm_s,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "warm_loss_last": warm_losses[-1],
        "forward_launches": forward_launches,
        "forward_peak_live_bytes": peak,
        "spec": spec,
    }


def _attn_spec():
    """Composed attention baseline: B, H, S, D and forward/train mode."""
    return {
        "b": int(os.environ.get("ATT_B", 8)),
        "h": int(os.environ.get("ATT_H", 8)),
        "s": int(os.environ.get("ATT_S", 128)),
        "d": int(os.environ.get("ATT_D", 64)),
        "mode": os.environ.get("ATT_MODE", "forward"),
    }


def mu_attention():
    """Composed attention baseline: groups, launches, peak live, warm time.

    Data is zeros: this measures allocation, scheduling, and execution cost,
    not numerics. Use `ATT_MODE=train` to measure the forward+backward graph.
    """
    from mu.dtype import dtypes
    from mu.executor.interpreter import CompileSession, Executor
    from mu.nn import MultiHeadAttention
    from mu.scheduler import Scheduler
    from mu.stitch import Stitch
    from mu.tensor.autograd import grad_expressions
    from mu.tensor.core import Tensor

    spec = _attn_spec()
    b, h, s, d = spec["b"], spec["h"], spec["s"], spec["d"]
    d_model = h * d
    mha = MultiHeadAttention(d_model, h)
    x = Tensor.from_bytes(
        b"\x00" * (b * s * d_model * 4), (b, s, d_model), dtypes.float32
    )

    def measure(roots):
        stitch = Stitch(roots)
        candidates = Scheduler(stitch).schedule()
        ex = Executor(stitch)
        session = CompileSession()
        ex.plan_into(candidates, frozenset(), None, session)
        session.compile()
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            ex.run_candidates(candidates, backend="c", session=session)
            best = min(best, time.perf_counter() - t0)
        return {
            "groups": len(candidates),
            "launches": ex.stats["launches"],
            "peak_live_bytes": ex.peak_live_bytes,
            "warm_s": best,
        }

    out = mha(x)
    fwd = measure([out.node])
    result = {
        "forward_groups": fwd["groups"],
        "forward_launches": fwd["launches"],
        "forward_peak_live_bytes": fwd["peak_live_bytes"],
        "forward_warm_s": fwd["warm_s"],
    }
    if spec["mode"] == "train":
        loss = out.sum()
        grads = grad_expressions(loss)
        roots = [loss.node] + [g.node for g in grads.values()]
        bwd = measure(roots)
        result.update(
            {
                "train_groups": bwd["groups"],
                "train_launches": bwd["launches"],
                "train_peak_live_bytes": bwd["peak_live_bytes"],
                "train_warm_s": bwd["warm_s"],
            }
        )
    result["spec"] = spec
    return result


def _t2_spec():
    """Stacked transformer workload: realistic sizes, env-overridable."""
    return {
        "b": int(os.environ.get("REF_BATCH", 8)),
        "s": int(os.environ.get("T2_SEQ", 128)),
        "d": int(os.environ.get("T2_D", 128)),
        "h": int(os.environ.get("T2_HEADS", 8)),
        "ff": int(os.environ.get("T2_FF", 512)),
        "blocks": int(os.environ.get("T2_BLOCKS", 4)),
        "steps": int(os.environ.get("T2_STEPS", 5)),
        "lr": 0.05,
    }


def mu_t2_train():
    """Named workload t2: stacked pre-norm transformer block, MSE."""
    import random

    from mu.executor.interpreter import Executor
    from mu.nn import MSELoss, SGD, TransformerBlock
    from mu.scheduler import Scheduler
    from mu.stitch import Stitch
    from mu.tensor.core import Tensor

    spec = _t2_spec()
    random.seed(0)
    blocks = [
        TransformerBlock(spec["d"], spec["h"], spec["ff"])
        for _ in range(spec["blocks"])
    ]
    x = Tensor.randn(spec["b"], spec["s"], spec["d"])
    target = Tensor.randn(spec["b"], spec["s"], spec["d"])
    params = [p for blk in blocks for p in blk.parameters()]
    loss_fn = MSELoss()
    opt = SGD(params, lr=spec["lr"])

    def forward(inp):
        out = inp
        for blk in blocks:
            out = blk(out)
        return out

    stitch = Stitch(forward(x).node)
    fwd_ex = Executor(stitch)
    fwd_ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    forward_launches = fwd_ex.stats["launches"]
    forward_peak = fwd_ex.peak_live_bytes

    peak_holder = {"bytes": 0}
    orig_run = Executor.run_candidates

    def counted(self, *a, **k):
        out = orig_run(self, *a, **k)
        peak_holder["bytes"] = max(peak_holder["bytes"], self.peak_live_bytes)
        return out

    def run_steps():
        losses = []
        t0 = time.perf_counter()
        for _ in range(spec["steps"]):
            opt.zero_grad()
            loss = loss_fn(forward(x), target)
            loss.backward(backend="c")
            losses.append(float(loss.item()))
            opt.step()
        return time.perf_counter() - t0, losses

    Executor.run_candidates = counted  # type: ignore[method-assign]
    try:
        cold_s, losses = run_steps()
        warm_s, warm_losses = run_steps()
    finally:
        Executor.run_candidates = orig_run  # type: ignore[method-assign]

    back_peak = peak_holder["bytes"]
    assert losses[-1] < losses[0], f"t2 did not converge: {losses}"
    return {
        "cold_s": cold_s,
        "warm_s": warm_s,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "warm_loss_last": warm_losses[-1],
        "forward_launches": forward_launches,
        "forward_peak_live_bytes": forward_peak,
        "backward_peak_live_bytes": back_peak,
        "spec": spec,
    }


def base_np():
    _numpy()
    return {"ok": True}


MODES = {
    "base-np": base_np,
    "b2-mu-w1": mu_b2_w1,
    "b2-numpy-w1": numpy_b2_w1,
    "b2-mu-w2": mu_b2_w2,
    "b2-numpy-w2": numpy_b2_w2,
    "b3-mu": mu_b3,
    "b8c-mu-train": mu_ref_train,
    "b8c-mu-edge": mu_ref_edge,
    "b8c-mu-train-1024": mu_ref_train,
    "t1-mu-train": mu_t1_train,
    "t2-mu-train": mu_t2_train,
    "tiny-lm-train": mu_tiny_lm_train,
    "attention": mu_attention,
}


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "run-one":
        if os.environ.get("COLD") == "1":
            import shutil
            from mu.backends.c.runtime import cache_dir

            shutil.rmtree(cache_dir(), ignore_errors=True)
        print(json.dumps(MODES[sys.argv[2]]()))
        return
    if len(sys.argv) == 2 and sys.argv[1] == "run-all":
        import platform
        import tempfile

        plan = [
            ("base-np", {}, 300),
            ("b2-mu-w1", {}, 600),
            ("b2-numpy-w1", {}, 300),
            ("b2-mu-w2", {}, 600),
            ("b2-numpy-w2", {}, 300),
            ("b3-mu", {}, 900),
            ("b8c-mu-train", {}, 1800),
            ("b8c-mu-edge", {}, 1200),
            ("b8c-mu-train-1024", {"REF_BATCH": "1024"}, 2400),
            ("t1-mu-train", {}, 1800),
            ("t2-mu-train", {}, 3600),
            ("tiny-lm-train", {}, 1200),
        ]
        is_darwin = platform.system() == "Darwin"
        results = {}
        for mode, env, timeout in plan:
            e = dict(os.environ)
            e.update(env)
            e["COLD"] = "1"
            e["MU_KERNEL_CACHE"] = os.path.join(tempfile.gettempdir(), "mu_kernels")
            t0 = time.perf_counter()
            try:
                out_f = tempfile.TemporaryFile(mode="w+")
                err_f = tempfile.TemporaryFile(mode="w+")
                p = subprocess.Popen(
                    [sys.executable, __file__, "run-one", mode],
                    stdout=out_f,
                    stderr=err_f,
                    env=e,
                    cwd=REPO,
                )
                ru = None
                while True:
                    pid, _, ru = os.wait4(p.pid, os.WNOHANG)
                    if pid == p.pid:
                        break
                    if time.perf_counter() - t0 > timeout:
                        p.kill()
                        _, _, ru = os.wait4(p.pid, 0)
                        raise TimeoutError(f"{mode} exceeded {timeout}s")
                    time.sleep(0.2)
                wall = time.perf_counter() - t0
                out_f.seek(0)
                err_f.seek(0)
                payload = json.loads(out_f.read().strip().splitlines()[-1])
                maxrss = ru.ru_maxrss
                maxrss_mb = maxrss / 1e6 if is_darwin else maxrss / 1e3
                results[mode] = {
                    "wall_s": wall,
                    "peak_rss_mb": maxrss_mb,
                    "result": payload,
                    "stderr_tail": err_f.read()[-500:],
                }
            except Exception as ex:  # noqa: BLE001
                results[mode] = {"error": f"{type(ex).__name__}: {ex}"}
        print(json.dumps(results, indent=1))
        return
    print("usage: compare.py run-all | run-one <mode>", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main()
