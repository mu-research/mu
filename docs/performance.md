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
a char-level decoder-only transformer LM on Shakespeare, trained from scratch
with SGD. The exact batch, sequence length, model width, heads, feed-forward
width, block count, and step budget are fixed in Stage 3.0 and recorded here
before any numbers are claimed.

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
- `MU_TUNE=1` opts into a timed matmul tile search. It is off by default and is
  not on the first-use path; default tiles are 16x16x16, which the search also
  selects on the reference shapes.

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
