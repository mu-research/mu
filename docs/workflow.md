# Workflow

How a change moves from idea to merge, and which gates apply. The rules live
in [AGENTS.md](../AGENTS.md); this page is the loop.

## The loop

1. **Plan.** Read `AGENTS.md` and the relevant docs. State assumptions and
   what would falsify the approach.
2. **Contract.** Structural changes only: fill
   [the design contract template](design-contract-template.md) and review it
   before writing code.
3. **Slice.** Make the smallest behavior change, with a test.
4. **Gates.** Run `scripts/check.sh`.
5. **Measure.** Run `bench/report.py` when the change can move a number.
   Record the result in [Performance](performance.md).
6. **Review.** Read the diff and the numbers; update the debt ledger or stage
   status in the relevant design doc.
7. **Commit.** Only when asked.

## Tiers

| Change | Contract | `report.py` | Notes |
|---|---|---|---|
| Docs, comments, README | no | no | gates still run |
| Tests only | no | no | gates still run |
| Bugfix or small op | no | if behavior changes | differential test required |
| Optimization | no | **required** | before/after number |
| New op family or kind | short | required | coverage test |
| Seam, IR, scheduler, cache key, device | **required** | required | contract first |

## Triggers

- **`scripts/check.sh` before every commit.** CI runs the same gates on every
  push and PR. Compiled coverage is part of the suite
  (`tests/test_compilation_coverage.py`), so it is gated on every change.
- **`bench/report.py`** when the diff touches execution, codegen, scheduling,
  planning, allocation, or cache behavior, or when the change claims a number.
  Not for docs, comments, or test-only changes.
- **A contract** only for structural changes. Everything else would be
  paperwork.

## Commands

```sh
scripts/check.sh                          # all gates
uv run python bench/report.py             # all named workloads
uv run python bench/report.py tiny-lm t1  # selected workloads
uv run python bench/report.py --cold      # clear the kernel cache first
uv run python bench/report.py --json      # machine-readable
```

## Evidence

- No performance claim without a before/after number on a named workload.
- Every behavior change has a test, a coverage metric, or a measured number;
  a silent fallback is a regression.
- State assumptions and falsifiers for design claims; cite code or a number.

## Where things live

- Rules: [AGENTS.md](../AGENTS.md).
- Seams and layers: [Architecture](architecture.md).
- Lowering roadmap and debts: [Lowering IR](lowering-ir.md).
- Numbers and method: [Performance](performance.md).
- Structural change template: [Design contract](design-contract-template.md).
