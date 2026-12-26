# Performance

`mu` measures wall time, kernel launches, peak live bytes, and peak RSS on
named workloads. Numbers are host-specific: treat them as evidence, not as a
promise for your machine.

## Measurement environment

The recorded numbers come from:

- Apple Silicon laptop, MacBook Air class, fanless, 24 GB unified memory
- CPU only, `clang` from the system toolchain
- matmul serial below `MU_THREAD_MIN_WORK` MACs; GCD row-split threading above
  it on macOS

Two consequences:

- Sustained multi-core work can thermally throttle a fanless host.
- Cold start on macOS is bimodal because macOS scans newly written dynamic
  libraries on first load. Use medians over several runs.

## Workloads

| Mode | Workload |
|---|---|
| `b8c-mu-train` | Deep MLP, batch 32, 5 SGD steps: input 128, six 512-wide hidden layers with scaled square + residual, output 64, MSE |
| `b8c-mu-edge` | The same model at batch 1, forward only |
| `b8c-mu-train-1024` | The same model at batch 1024 |
| `t1-mu-train` | One pre-norm transformer encoder block, batch 32, seq 16, d_model 64, 4 heads, d_ff 128, MSE |
| `t2-mu-train` | Stacked pre-norm transformer blocks; sizes controlled by environment variables |
| `tiny-lm-train` | Decoder-only transformer LM over integer ids: batch 4, seq 32, d_model 32, 4 heads, d_ff 64, 2 blocks, vocab 64, cross-entropy, 10 SGD steps; `TINYLM_*` and `REF_BATCH` override sizes |

All modes use fixed seeds. `REF_BATCH` overrides the default batch size.

## Stage 3 target workload (planned)

`stage3-lm-train` is the end-to-end benchmark for the fused-region work. It is
a char-level decoder-only transformer LM on a public-domain Shakespeare sample,
trained from scratch with SGD. Configuration is fixed here before any number is
claimed:

| Knob | Value |
|---|---|
| batch | 8 |
| sequence length | 256 |
| d_model | 128 |
| heads | 4 |
| d_ff | 512 |
| blocks | 2 |
| vocab | 96 (character level) |
| steps | 100 |
| optimizer | SGD, lr 0.05 |

Recorded metrics: tokens/sec, time to loss < 2.0, peak live bytes, peak RSS,
and compile/load time. The corpus and the fixed train/validation split are
vendored with the benchmark when it lands; TinyStories is deferred until a
tokenizer exists.

The synthetic attention baseline and the fused probe are recorded under
[Stage 3.0](#stage-30-attention-baseline-and-fused-probe). The end-to-end LM
benchmark is still planned.

Recorded metrics: tokens/sec, time-to-target loss, peak live bytes, peak RSS,
and compile/load time. TinyStories is deferred until a tokenizer exists.

## Reproduce

From the repository root:

```sh
python bench/compare.py run-one b8c-mu-train
COLD=1 python bench/compare.py run-one b8c-mu-train
REF_BATCH=1 python bench/compare.py run-one b8c-mu-train
python bench/compare.py run-all
```

With `uv`, use `uv run python bench/compare.py ...`.

- `COLD=1` clears the kernel cache before the run.
- `run-all` runs every mode in a subprocess with `COLD=1`, reports wall time
  and peak RSS (via `wait4`), and prints JSON.
- Matmul uses the C-local region schedule by default; the reference matmul
  schedule remains available for bit-identical differential checks in tests.

Stage 3.0 attention baseline and fused probe:

```sh
python bench/stage3.py                       # forward, S=64..1024
python bench/stage3.py --mode train          # forward+backward graph
python bench/fused_probe.py --check          # fused core vs composed core
python bench/fused_probe.py --seq 256 512 1024
python bench/fused_probe.py --threads 1      # serial comparison
```

Both write one JSON line per point and print the fitted law. `stage3.py` runs
one process per sequence length so peak live accounting starts clean.

## Recorded numbers

For the reference MLP (`b8c-mu-train`) at batch 32, 5 SGD steps, on the
development host:

| Metric | Value |
|---|---|
| Warm wall time | about 0.05 s (0.049-0.052 s, 5 samples) |
| Cold wall time | about 0.69 s median (0.686-0.775 s, 3 samples, `COLD=1`; bimodal on macOS) |
| Bundled libraries per training program | 2 (forward/backward checkpoint + update) |
| Forward peak live bytes | 196,608 B (192 KiB) |

Batch-1 forward-only steady state (`b8c-mu-edge`) was 0.74-0.79 ms over 3
samples. The transformer block (`t1-mu-train`, 20 steps) was about 0.21 s warm
with 23 forward launches and a 917,504 B forward peak live.

`tiny-lm-train` (10 SGD steps, `COLD=1`) measured 3.42 s cold and 0.188 s warm
on the same host, with 53 forward launches and 165,888 B forward peak live.

### Epilogue before store (2026-12-16)

The C emitter now applies a matmul or reduction epilogue to the register
accumulator and stores once, instead of a second loop that read `out` back.
Min of 7 warm runs, `MU_TUNE` off, same host:

| Workload (f32) | Before | After | Change |
|---|---|---|---|
| `(a @ b) * 2 + 1`, a 256×512, b 512×512 | 3.07 ms | **1.72 ms** | 1.78× |
| `row.sum(dim=1) / 3.0`, 2048×2048 to 2048 | 4.37 ms | **3.28 ms** | 1.33× |

Reference workloads are unchanged within noise: `tiny-lm` 17.49 ms/step and 53
forward launches, `t1` 23, `t2` 92; forward peak live and losses identical.
Epilogue-before-store structure (including no `out` read) is asserted in
`tests/test_epilogue_store.py`.

These are measurements from the development host, not assertions checked by
CI. They move with the compiler, kernel cache state, thermal state, and host.

## Compilation coverage

The compiled path can serve a graph partially: work the backend rejects is
executed by the reference interpreter instead, so results stay correct but
slower. Coverage is reported both as scheduled groups and as nodes executed by
the interpreter on a warmed run; zero means the compiled path handled the
graph.

`tiny-lm-train` at the defaults (batch 4, seq 32, d_model 32, 4 heads, d_ff 64,
2 blocks, vocab 64), one instrumented backward step:

| Metric | Value |
|---|---|
| Scheduled groups (forward, loss, backward) | 252 |
| Compiled groups | 252 |
| Nodes executed by the interpreter | 0 |
| Forward groups / compiled | 53 / 53 |
| Warm training step | about 0.017-0.019 s |

Before the Stage 0 fixes the same graph ran 84 nodes in the interpreter at
about 0.33 s per warm step. Two causes chained: a `PAD` node the session
planner could not model abandoned planning for the whole graph, and the
resulting legacy path hit a binder bug in 28 reduction groups. Both are fixed,
and the suite now pins the zero-interpreter result for `tiny-lm` and a
transformer block. No arithmetic op was missing.

## Stage 3.0: attention baseline and fused probe

Measured 2026-11-11 on the environment above. Workload: self-attention over
`(B, H, S, D) = (8, 8, S, 64)`, zeros input. `bench/stage3.py` runs one process
per sequence length; `bench/compare.py attention` records groups, launches,
peak live bytes, and warm time (median of three runs).

Composed path, forward graph (9 groups: 5 attention core + 4 projections):

| S | groups | launches | peak live | live S×S buffers | warm |
|---|---|---|---|---|---|
| 64 | 9 | 9 | 4.00 MiB | 4.00 | 12.4 ms |
| 128 | 9 | 9 | 10.03 MiB | 2.51 | 27.4 ms |
| 256 | 9 | 9 | 36.06 MiB | 2.25 | 67.2 ms |
| 512 | 9 | 9 | 136.12 MiB | 2.13 | 179.9 ms |
| 1024 | 9 | 9 | 528.25 MiB | 2.06 | 552.1 ms |

Composed path, forward + backward graph (34 groups):

| S | groups | launches | peak live | live S×S buffers | warm |
|---|---|---|---|---|---|
| 128 | 34 | 34 | 40.06 MiB | 10.02 | 69.2 ms |
| 256 | 34 | 34 | 136.13 MiB | 8.51 | 177.3 ms |
| 512 | 34 | 34 | 496.25 MiB | 7.75 | 523.5 ms |
| 1024 | 34 | 34 | 1888.50 MiB | 7.38 | 2047.2 ms |

Least-squares fit of `y = a*S^2 + c`:

| Graph | `a` | `c` | live S×S buffers | predicted S=2048 | predicted S=4096 |
|---|---|---|---|---|---|
| forward | 525.9 B/S² | 2.78 MiB | 2.05 | 2.06 GiB | 8.22 GiB |
| training | 1872.2 B/S² | 18.60 MiB | 7.31 | 7.33 GiB | 29.27 GiB |

Linearity in the other factor, forward at `S=512` (peak live):

| `B*H` | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| peak | 2.13 MiB | 8.51 MiB | 34.03 MiB | 136.12 MiB |
| live S×S | 2.13 | 2.13 | 2.13 | 2.13 |

The 2048 and 4096 rows are predictions from the fit, not measurements. They
are falsified if a measured point exceeds them by more than 20%; they are not
used as evidence until measured.

## Fused probe

Bench-only prototype (`bench/fused_probe.py`): one C kernel computing
`QK -> online softmax -> PV`, with no mask, no backward, and no projections.
It allocates q, k, v, and out and keeps one row accumulator in registers, so no
S×S tensor exists. Validated against the composed core at `B=2, H=2, S=8, D=8`:
max absolute difference 1.2e-7.

Comparison is core-to-core, same host and matching thread count. "fused MiB"
is allocated bytes (q, k, v, out); "composed MiB" is executor peak live.
"matmul" times only the two composed matmuls (QK and PV); "tail" is the
composed softmax chain, which mu runs in serial elementwise/reduction kernels.

Threaded (10 cores), fused blocked at 32 query rows:

| S | composed ms | composed MiB | matmul ms | tail ms | fused ms | fused MiB | speed | memory |
|---|---|---|---|---|---|---|---|---|
| 256 | 24.97 | 32.06 | 14.12 | 10.84 | 17.37 | 16.00 | 1.44x | 2.00x |
| 512 | 98.44 | 128.12 | 50.82 | 47.62 | 63.30 | 32.00 | 1.56x | 4.00x |
| 1024 | 386.64 | 512.25 | 195.53 | 191.11 | 240.88 | 64.00 | 1.61x | 8.00x |

Serial (1 thread):

| S | composed ms | composed MiB | matmul ms | tail ms | fused ms | speed | memory |
|---|---|---|---|---|---|---|---|
| 256 | 47.15 | 32.06 | 30.53 | 16.61 | 71.62 | 0.66x | 2.00x |
| 512 | 162.95 | 128.12 | 116.77 | 46.18 | 282.54 | 0.58x | 4.00x |
| 1024 | 634.54 | 512.25 | 457.98 | 176.56 | 1140.78 | 0.56x | 8.00x |

Reading: the memory advantage grows with S as expected (2x, 4x, 8x while S
doubles), because the composed path holds about two S×S tensors and the fused
kernel holds none. The time advantage is conditional: threaded, the prototype
is 1.44-1.61x faster; serial, it is 1.5-1.8x slower.

Blocking was tested directly (`--block 1/8/16/32/64` at S=1024): time changes by
under 7%, inside the noise. So the serial deficit is **not** k/v traffic; the
fused kernel is compute-bound, and its scalar dot plus online-softmax work is
less efficient per element than mu's tiled matmul. Blocking alone does not fix
it; vectorized tiling would.

The composed tail is 28-49% of composed time and runs in serial kernels, because
mu threads matmul only. Threading the elementwise/reduction kernels would close
much of the threaded gap, so the time comparison is not settled until that is
measured. Fusion's case at this size is memory, not time.

Not claimed: the LM benchmark (`stage3-lm-train`), backward for the fused path,
masked attention, or any GPU result. The fused prototype is not the Stage 3
implementation.

### Wired attention region (Stage 3A, 2026-12-17)

*Historical numbers measured before elementwise/reduction threading; see the
Stage 3C section below for current composed times and thresholds.*

The attention region is wired through the scheduler matcher, `should_fuse_region`,
the executor, and `CompiledKernel`; the region C schedule threads its top-level
`parallel` axis across GCD threads on macOS and its Matmul stage uses 4-wide
j-block accumulators with hoisted base indices. Composed = policy disabled;
region = default policy (threshold S >= 256, tiles 32). `(B, H, D) = (8, 8, 64)`,
warm min of 3 runs:

| S | composed groups/launches | region groups/launches | composed peak | region peak | composed time | region time | speed |
|---|---|---|---|---|---|---|---|
| 256 | 5 / 5 | 1 / 1 | 32.06 MiB | 4.00 MiB | 20.9 ms | 14.4 ms | 1.46x |
| 512 | 5 / 5 | 1 / 1 | 128.12 MiB | 8.00 MiB | 79.7 ms | 51.4 ms | 1.55x |
| 1024 | 5 / 5 | 1 / 1 | 512.25 MiB | 16.00 MiB | 328.7 ms | 209.3 ms | 1.57x |

The region path wins memory (8x/16x/32x tracked; the contiguous copy of the
permuted `k` view, 4/8/16 MiB, is allocated by `compile_copy` and not counted,
so true region peak is about 8/16/32 MiB, still 4x/8x/16x below composed),
launches (5 -> 1), and time (1.46-1.57x). The inner Matmul is still a scalar
loop nest with four independent accumulators per j-block (tiles and scratchpad
are not yet used for blocking); this is the first schedule improvement.

An earlier version of this table showed 4-6x; that measurement was invalid
because `dispatch_apply_f` was given the thread count instead of the axis
extent. Fixed 2026-12-17; the table above is the corrected, re-measured result.

Limits: `seq` must be divisible by the tile size; the threshold 256 is
provisional until the region schedule is tuned further.

### Wired LayerNorm region (Stage 3A, 2026-12-17)

Fused LayerNorm is wired through the scheduler matcher and executor route
(policy threshold: `rows * cols >= 4096`). Composed = policy disabled; region =
default policy; affine weight/bias at defaults; warm min of 3 runs:

| shape | composed groups/launches | region groups/launches | composed peak | region peak | composed time | region time | speed |
|---|---|---|---|---|---|---|---|
| 512 x 32 | 4 / 4 | 1 / 1 | 0.13 MiB | 0.06 MiB | 0.28 ms | 0.21 ms | 1.29x |
| 1024 x 64 | 4 / 4 | 1 / 1 | 0.50 MiB | 0.25 MiB | 2.06 ms | 1.20 ms | 1.72x |

Caller-owned inputs (x, weight, bias) are excluded from both peak numbers, as
in the other tables.

### Wired attention backward region (Stage 3B, 2026-12-18)

*Historical numbers measured before elementwise/reduction threading; see the
Stage 3C section below for current composed times and thresholds.*

The fused attention backward is wired through the autograd seam, scheduler,
executor, and multi-output region runner (`Region.n_outputs = 3`). `bench/region.py
--mode train` measures the unprojected attention core over
`(B, H, S, D) = (8, 8, S, 64)` with zero inputs and `loss = (out * dout).sum()`:
groups, launches, executor peak live bytes, and warm time (min of 3 runs after
one warmup, session planning). Composed disables `should_fuse_region`;
region uses the default policy and `grad_expressions(..., backend="c")`.
Caller-owned `q`, `k`, `v`, and `dout` are excluded from peak live bytes, as in
the other tables; all inputs are contiguous, so there are no untracked view
copies in this workload.

| S | composed groups/launches | region groups/launches | composed peak | region peak | peak ratio | composed time | region time | speed |
|---|---|---|---|---|---|---|---|---|
| 256 | 22 / 22 | 4 / 4 | 120.13 MiB | 20.00 MiB | 6.0x | 56.4 ms | 55.9 ms | 1.01x |
| 512 | 22 / 22 | 4 / 4 | 464.25 MiB | 40.00 MiB | 11.6x | 226.3 ms | 202.4 ms | 1.12x |
| 1024 | 22 / 22 | 4 / 4 | 1824.50 MiB | 80.00 MiB | 22.8x | 1043.3 ms | 791.7 ms | 1.32x |

The fused training graph now holds no S×S buffer: peak live is the
`q`-shaped forward output plus the `dO` and `dq/dk/dv` buffers, so it grows
linearly with S while composed grows quadratically (6x/11.6x/22.8x at
S=256/512/1024). Launches drop 22 -> 4 (forward region, loss reduction, `dO`
multiply, backward region). Time wins 1.01-1.32x and is essentially tied at
S=256: the backward region recomputes scores in two passes and its inner
`Matmul` stage is still the scalar 4-accumulator loop, so the time gain lags the
memory gain. No S=4096 training number is claimed here; the linear per-S peak
is a prediction to measure, not evidence.

### Threaded elementwise and reduction kernels (Stage 3C prerequisite, 2026-12-18)

Elementwise and reduction `Kernel` groups now use the same GCD row-split
threading as matmul on macOS (`MU_THREADS`; `MU_THREAD_MIN_ELEMS`, default 1M,
so small kernels stay serial; other platforms stay serial). Output rows/cells
are partitioned, so per-cell operation order is unchanged and threaded output
is bit-identical to serial. `lower_group` is the one scheduler for plan and
compile.

Named workloads (`bench/report.py`, warm): `t2` improved from 164.71 to
130.2 ms/step (about 1.27x; 68 launches and peak unchanged); `tiny-lm` and
`t1` stayed on the serial path and moved only within host noise (17.6 -> 18.5
and 10.9 -> 11.4 ms/step). The composed attention core also got faster at
`(B, H, S, D) = (8, 8, S, 64)`:

| S | forward before | forward after | training before | training after |
|---|---|---|---|---|
| 256 | 20.9 ms | 13.5 ms | 56.4 ms | 45.1 ms |
| 512 | 79.7 ms | 54.1 ms | 226.3 ms | 178.4 ms |
| 1024 | 328.7 ms | 204.2 ms | 1043.3 ms | 771.5 ms |

"Before" is the serial composed tail recorded in the Stage 3A/3B tables above;
"after" is `bench/region.py --policy composed --mode forward|train` on this
host. This changes the crossover, so the Stage 3C thresholds are re-derived
below; the Stage 3A/3B tables above remain historical pre-threading
measurements.

### Stage 3C thresholds and cleanup (2026-12-18)

Workload: unprojected attention core `(B, H, S, D) = (8, 8, S, 64)`, zero
inputs, `loss = (out * dout).sum()`, `bench/region.py --min-seq 1 --runs 2`
with one warmup before the timed runs (warm min of 2; `--min-seq 1` forces the
region path so the crossover can be measured below the new threshold).
Composed disables the policy seam.

Training (forward + backward):

| S | composed time | region time | speed | composed peak | region peak | peak ratio |
|---|---|---|---|---|---|---|
| 256 | 45.1 ms | 53.0 ms | 0.85x | 120.13 MiB | 20.00 MiB | 6.0x |
| 512 | 178.4 ms | 207.2 ms | 0.86x | 464.25 MiB | 40.00 MiB | 11.6x |
| 1024 | 771.5 ms | 796.7 ms | 0.97x | 1824.50 MiB | 80.00 MiB | 22.8x |
| 1536 | 1862.7 ms | 1931.5 ms | 0.96x | 4080.75 MiB | 120.00 MiB | 34.0x |
| 2048 | 4967.0 ms | 3569.3 ms | 1.39x | 7233.00 MiB | 160.00 MiB | 45.2x |

Forward:

| S | composed time | region time | speed | composed peak | region peak | peak ratio |
|---|---|---|---|---|---|---|
| 256 | 13.5 ms | 14.5 ms | 0.93x | 32.06 MiB | 4.00 MiB | 8.0x |
| 512 | 54.1 ms | 59.5 ms | 0.91x | 128.13 MiB | 8.00 MiB | 16.0x |
| 1024 | 204.2 ms | 240.8 ms | 0.85x | 512.25 MiB | 16.00 MiB | 32.0x |
| 1536 | 462.2 ms | 567.0 ms | 0.81x | 1152.38 MiB | 24.00 MiB | 48.0x |
| 2048 | 810.5 ms | 968.4 ms | 0.84x | 2048.50 MiB | 32.00 MiB | 64.0x |

**Thresholds.** `ATTENTION_MIN_SEQ` moves from 256 to **2048**, the measured
training crossover on the threaded composed path: below 2048 composed wins or
ties training time, and at 2048 the region wins training time by 1.39x with
45x lower peak live. (Training-first is the decided reference workload.)
Forward remains about 19% slower at 2048 but uses 64x less memory, so at or
above the threshold it is selected for training-first memory; below 2048 the
composed path is selected, so short sequences do not regress. Sequence
divisibility by the tile (32) is still required. *Superseded by the 3.5a-1
schedule below, which re-derives the attention threshold to the tile minimum.*

`LayerNorm` policy now requires both `cols >= 128` and `rows * cols >= 131072`
(`LAYERNORM_MIN_COLS`, `LAYERNORM_MIN_ELEMS`), replacing the 4096-element
threshold measured before threading. Representative measured points (min of
15 alternating runs):

| shape | elements | composed | region | speed |
|---|---|---|---|---|
| 1024 x 64 | 65536 | 0.144 ms | 0.163 ms | 0.88x |
| 2048 x 64 | 131072 | 0.194 ms | 0.219 ms | 0.89x |
| 1024 x 128 | 131072 | 0.205 ms | 0.195 ms | 1.06x |
| 2048 x 128 | 262144 | 0.303 ms | 0.266 ms | 1.14x |
| 1024 x 256 | 262144 | 0.616 ms | 0.342 ms | 1.80x |
| 2048 x 512 | 1048576 | 0.836 ms | 0.636 ms | 1.31x |

Narrow columns stay on the composed path even at large element counts; once
both thresholds pass, the region wins 1.06-1.80x, and its launch/memory
advantage from the Stage 3A table is unchanged (4 -> 1 launches).

**Gate status.** Peak live below composed is measured at S=256-2048 (6-64x
lower) and the fused training graph has no S×S scratch. The S=4096 composed
training baseline is not run on this host: its linear fit predicts about
29.27 GiB, above the 24 GiB unified memory, while the fused path scales
linearly (64 MiB forward, 320 MiB training predicted from the S=2048
measurements). The S=4096 point still needs a larger-memory host before
claiming the full Stage 3 gate; no measured S=4096 number is claimed here.

### Stage 3.5a-1: CPU-local region Matmul schedule (2026-12-18)

The C region emitter now uses a cache/register-tiled `Matmul` lowering
(16x16 cache blocks around 4x4 register tiles) and flattens a chain of nested
`parallel` loops into independent GCD tasks, so attention forward threads over
`bh × query_tiles` instead of only `bh`. The schedule choice stays C-local:
`lower_region(..., matmul_schedule="generic")` retains the scalar reference,
and tuned vs generic output is bit-identical across the matmul shape/stride
matrix and attention forward/backward (per-output k accumulation order is
unchanged). The attention backward query-tile loop is now marked serial in the
builder because `dk/dv` accumulate across query tiles; only `bh` is threaded
there. No shared cross-backend schedule descriptor was added.

Workload and method: unprojected attention core `(B, H, S, D) = (8, 8, S, 64)`,
zero inputs, `loss = (out * dout).sum()`, `bench/region.py --min-seq 1 --runs
2` (warm min of 2 after one warmup). "Region before" is the Stage 3C table
above; composed is re-measured in the same run.

Forward:

| S | composed | region before | region after | region improvement | region vs composed |
|---|---|---|---|---|---|
| 256 | 12.84 ms | 14.5 ms | 6.64 ms | 2.18x | 1.93x |
| 512 | 50.41 ms | 59.5 ms | 24.10 ms | 2.47x | 2.09x |
| 1024 | 192.12 ms | 240.8 ms | 90.55 ms | 2.66x | 2.12x |
| 2048 | 746.91 ms | 968.4 ms | 354.11 ms | 2.73x | 2.11x |

Training:

| S | composed | region before | region after | region improvement | region vs composed |
|---|---|---|---|---|---|
| 256 | 42.17 ms | 53.0 ms | 23.10 ms | 2.29x | 1.83x |
| 512 | 172.86 ms | 207.2 ms | 87.17 ms | 2.38x | 1.98x |
| 1024 | 783.63 ms | 796.7 ms | 333.73 ms | 2.39x | 2.35x |
| 2048 | 5210.76 ms | 3569.3 ms | 1389.28 ms | 2.57x | 3.75x |

Region launches are unchanged (1 forward, 4 training) and peak live is
unchanged (4/8/16/32 MiB forward, 20/40/80/160 MiB training at S=256/512/1024/
2048); the speedup comes from the inner matmul schedule and work mapping, not
from extra allocation. Prior to this slice region forward was 0.81-0.93x of
composed time; it is now 1.93-2.12x faster forward and 1.83-3.75x faster in
training. Threading flattened nested tasks and register tiling reduce operand
loads; the remaining gap to a hand-tuned SIMD matmul is the scalar C schedule.

#### Threshold re-derivation after 3.5a-1 (2026-12-18)

The tiled region matmul and flattened parallel tasks moved the crossover
below the old S=2048 threshold. Short-sequence measurements with
`bench/region.py --min-seq 1 --runs 3` (same core/method):

| Mode | S | composed | region | speed |
|---|---|---|---|---|
| forward | 32 | 0.766 ms | 0.621 ms | 1.23x |
| forward | 64 | 1.414 ms | 0.787 ms | 1.80x |
| forward | 96 | 2.121 ms | 1.244 ms | 1.70x |
| forward | 128 | 3.210 ms | 1.891 ms | 1.70x |
| training | 32 | 2.091 ms | 1.477 ms | 1.42x |
| training | 64 | 4.107 ms | 2.721 ms | 1.51x |
| training | 96 | 8.294 ms | 4.562 ms | 1.82x |
| training | 128 | 10.934 ms | 8.654 ms | 1.26x |

Region wins both time and memory at every tile-aligned size measured, so
`ATTENTION_MIN_SEQ` is set to **32**, the tile minimum: every sequence
divisible by the 32-element tile selects the region, while non-tile-divisible
short sequences and unsupported patterns keep the composed path. Composed
remains the oracle and fallback.

Named workloads after the threshold change (`bench/report.py`, warm, paired
runs before/after): `tiny-lm` 18.01 -> 17.09 ms/step (launches 53 -> 45, peak
165888 -> 114688 B), `t1` 11.26 -> 11.29 ms/step (launches/peak unchanged; its
seq=16 is not tile-divisible), `t2` 133.97 -> 131.72 ms/step (launches
68 -> 52, peak 9469952 -> 6815744 B; throughput within host noise on this
block but fewer launches and lower peak). Losses are unchanged.

### Stage 3.5b: composed groups through the region lowering (2026-12-18)

Composed scheduled groups (elementwise, reduction with prologue/epilogue,
matmul with batched/strided operands and prologue/epilogue, `PAD` write, and
copy/view materialization) now build `Region` programs directly in
`mu/region_groups.py` and plan/execute through `plan_region` / `compile_region`.
`MU_LEGACY_KERNEL=1` keeps the legacy `Kernel` path only as the A/B reference;
it is removed in 3.5c. `Region` construction for a group no longer round-trips
through `Kernel`, and the C lowering memoizes emitted source by immutable
region content plus the thread knobs (the compiler artifact key remains the
content hash of that source).

**Schedule finding and fix (C-backend-local, same Region IR).** The 4x4
register-tiled matmul schedule is needed for scratchpad-tiled fused stages but
was 1.2-2.0x slower than the legacy emitter on global composed matmuls
(isolated median, same inputs, interleaved: `(512,64)@(64,64)` 0.065 legacy vs
0.079 micro; `(64,512)@(512,64)` 0.057 vs 0.113; `(512,128)@(128,64)` 0.127 vs
0.180; `(1024,128)@(128,512)` 1.059 vs 1.058). A tile-buffer schedule matches
legacy on those small/medium global shapes (0.97-1.03x), is 0.51x (about 2x
faster) on the large threaded `(1024,128)@(128,512)` shape, and was slower for
fused attention (forward S=256: 9.50 vs 6.60 ms; S=1024: 123.25 vs 88.79 ms).
The C emitter therefore dispatches on buffer space: scratchpad stages use the
4x4 register schedule, global composed stages use the tile-buffer schedule.
Tuned and generic schedules remain bit-identical, and literal rendering plus
per-op dtype rounding match the legacy C semantics (A/B losses are
bit-identical, not just within tolerance).

**Named workloads.** Method: `bench/compare.py run-one` in fresh processes,
paired alternating region (`MU_LEGACY_KERNEL` unset) vs legacy
(`MU_LEGACY_KERNEL=1`), medians of 4 pairs for `tiny-lm`/`t1` and 2 for `t2`.

| workload | region warm ms/step | legacy warm | region cold | legacy cold | launches | peak live | loss |
|---|---:|---:|---:|---:|---:|---:|---|
| `tiny-lm` | 17.41 | 17.21 | 178.1 | 173.9 | 45 / 45 | 114688 / 114688 | identical |
| `t1` | 11.81 | 11.69 | 240.7 | 236.1 | 23 / 23 | 917504 / 917504 | identical |
| `t2` | 103.96 | 118.73 | 537.4 | 613.8 | 52 / 52 | 6815744 / 6815744 | identical |

Composed groups are on par with legacy on `tiny-lm`/`t1` (within ~1% host and
planning noise) and ~12% faster on `t2`; this is the expected parity for
degenerate regions, whose fusion policy is unchanged. The remaining ~1% is
Python planning/Region-construction overhead, not C kernel execution.

**Attention core with composed groups on the region lowering**
(`bench/region.py --min-seq 1 --runs 2`, same method as 3.5a-1; composed is the
legacy-recorded 3.5a-1 baseline, region is the current session):

| S | forward composed 3c | forward composed 3.5b | forward region | train composed 3c | train composed 3.5b | train region |
|---|---:|---:|---:|---:|---:|---:|
| 256 | 12.84 | 10.37 | 6.60 | 42.17 | 32.06 | 22.87 |
| 512 | 50.41 | 39.09 | 24.16 | 172.86 | 115.92 | 88.72 |
| 1024 | 192.12 | 149.18 | 88.79 | 783.63 | 466.93 | 332.37 |
| 2048 | 746.91 | 612.49 | 354.89 | 5210.76 | 3015.80 | 1372.67 |

Composed attention improves 1.2-1.7x over the legacy composed baseline because
the unified tile-buffer/row-thread schedule is faster on its global matmuls;
fused attention keeps its 3.5a-1 speed, launches (1 forward, 4 training), and
peak live bytes (4/8/16/32 MiB forward, 20/40/80/160 MiB training). Full suite:
741 tests pass, ruff/mypy clean, differential parity and A/B stats equal.

### Stage 3.5c: legacy Kernel lowering deleted (2026-12-19)

The legacy `Kernel` IR and backend surface (`mu/kernel_ir.py`,
`mu/backends/c/lower.py`, `group.py`, `plan.py`, `tune.py`) are deleted.
Composed and fused groups both build and lower `Region` programs; one
`CompiledRegion` runner and one `"region"` plan kind remain. This slice is a
deletion, so the target is unchanged named-workload behavior.

Method: `uv run python bench/report.py tiny-lm t1 t2` (warm, one sample per
workload on this host; same workload definitions and cache setup as 3.5b).

| workload | warm ms/step | forward launches | forward peak live bytes | loss trace |
|---|---:|---:|---:|---|
| `tiny-lm` | 16.18 | 45 | 114688 | 4.1723 -> 3.8856 |
| `t1` | 11.47 | 23 | 917504 | 2.0099 -> 1.9929 |
| `t2` | 100.53 | 52 | 6815744 | 2.0823 -> 2.0684 |

Compared with the 3.5b paired medians (`tiny-lm` 17.41, `t1` 11.81, `t2`
103.96 ms/step), warm times are within host noise and the deletion adds no
launch or peak-live change; launches (45/23/52), peak live, and loss traces are
identical. Full suite: 724 tests pass; ruff check/format and mypy are clean.
(The test count drops from 741 because obsolete legacy-`Kernel` tests were
ported to region equivalents and consolidated, not skipped or weakened.)

### Foundation audit cleanup (2026-12-20)

An audit pass updated stale docs, wired fused attention/LayerNorm regions into
the same `ReplayCache` and `CompileSession` planning paths as composed regions,
row-threaded single-batch matmul regions, and compiled empty-output regions
instead of falling back to the interpreter. Named workloads measured with
`bench/report.py tiny-lm t1 t2` (warm, one sample each):

| workload | warm ms/step | forward launches | forward peak live bytes |
|---|---:|---:|---:|
| `tiny-lm` | 17.38 | 45 | 114688 |
| `t1` | 11.57 | 23 | 917504 |
| `t2` | 109.15 | 52 | 6815744 |

Launches, peak live bytes, and loss traces are unchanged from the 3.5c sample
(16.18/11.47/100.53 ms/step); warm times are within host noise. Full suite:
734 tests pass; ruff check/format and mypy are clean.

### Trace Layer 1: inactive `.tap()` overhead (2026-12-22)

The `TransformerLM`/`TransformerBlock`/`MultiHeadAttention` trace taps are
present on every call; when no `TraceContext` is active each `.tap()` is one
`ContextVar.get()` and returns `self`. Method: `bench/compare.py run-one
tiny-lm-train` in fresh processes, alternating baseline `main` at `7cb006e`
(no tap calls) and the trace branch (inactive taps), 4 paired runs per side.
Medians of `warm_s / steps`:

| side | warm ms/step | forward launches | forward peak live bytes | loss trace |
|---|---:|---:|---:|---|
| baseline (`7cb006e`) | 17.79 | 45 | 114688 | 4.1723 -> 3.8856 |
| trace branch, taps inactive | 17.81 | 45 | 114688 | 4.1723 -> 3.8856 |

Observed difference +0.02 ms/step (~0.1%), within host noise; node count,
scheduler groups, launches, peak live bytes, and losses are identical
(`tests/test_trace.py` pins node/group/launch invariance). No latency claim is
made beyond this measurement; active tracing adds only the groups/launches its
capture or monitors require.

Full suite after trace Layer 1: see `docs/trace-interpretability.md` gates and
`./scripts/check.sh`.

### Stage 4a decode benchmark: `tiny-lm-decode` (2026-12-26)

Manual benchmark (`uv run python bench/decode.py --all --repeats 5`). Named
workload `tiny-lm-decode`: `B=1`, prompt 8 tokens, 8 decode tokens, `d_model=32`,
4 heads, `d_ff=64`, 2 blocks, vocab 64, `max_seq_len=32`, seed 3, fixed prompt
and decode tokens. Warm times are medians of 5 repeats; each repeat resets and
prefills the KV cache (not timed) and then times 8 decode steps. Full recompute
times the full-prefix forward graph on each decode step. Both paths run
composed/un-fused compiled groups with the Metal float32 reduction opt-in and
reported zero interpreter nodes and zero Metal fallbacks. Host: Apple M4 arm64,
macOS 27.3, Python 3.12.11.

| backend | mode | warm ms/token | tok/s | capture compile | decode compile | steady compile | commits/token | replay_allocs (total / steady delta) | staging copies | peak live bytes | cache state bytes | process peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `c` | recompute | 5.487 | 182.2 | - | 16 | 0 | 0 | - | - | 14336 | - | 28393472 |
| `c` | cached | 0.205 | 4870.1 | 2 | 0 | 0 | 0 | 47 / 0 | 0 | - | 16384 | 27344896 |
| `metal` | recompute | 15.863 | 63.0 | - | 144 | 0 | 55 | - | - | 14336 | - | 37486592 |
| `metal` | cached | 0.472 | 2119.1 | 19 | 0 | 0 | 1 | 86 / 0 | 0 | - | 16384 | 35127296 |

Cached decode is about 26.7x faster than full recompute on CPU and 33.6x faster
on Metal on this workload. The compiled decode performs zero compilations during
decode steps, zero steady-state runner allocations, and one Metal command-buffer
commit per decode token; `StandardKVCache` holds 16 KiB of state for this
fixture. Process peak RSS includes interpreter/compiler-cache overhead and is not
directly comparable to the executor `peak_live_bytes` column for recompute.
These are measurements on the development host, not assertions checked by CI.

Comparing backends: CPU cached decode is 2.30x faster than Metal cached decode
(0.205 vs 0.472 ms/token; 4870 vs 2119 tok/s), and CPU full recompute is 2.89x
faster than Metal full recompute (5.487 vs 15.863 ms/token). This is expected
for the Stage 4a correctness-first spike: symbolic Metal kernels use the serial
generic lowering and synchronous per-region dispatch, while CPU uses the
existing optimized region schedules; Metal performance optimization is deferred
to Step 2.

## Reading the numbers


- Compare like-for-like: same workload, batch, cache state, and host.
- Do not compare a cold run with a warm run.
- Do not compare a serial matmul with a threaded one.
- Use medians for cold start on macOS.
- A change is only a performance result if it reduces a counter (bytes,
  launches, peak memory) or wall time on a named workload.

## Where time goes

For this workload the kernel mix is dominated by matmul and elementwise work;
the executor also has host-side dispatch and buffer-binding overhead. The
compiled path removes most dispatch cost, and whole-step capture removes more
by replaying a fixed program. Startup cost is dominated by generating,
compiling, and loading C, which is why compile sessions bundle kernels and
cache artifacts on disk.
