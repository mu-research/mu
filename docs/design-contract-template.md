# Design contract template

Copy this page into the design doc for a **structural** change: a seam, the
lowering IR, a scheduler rule, a cache key, or the device boundary. Small ops
and bugfixes do not need a contract.

Replace each prompt with the answer. If an answer is unknown, say so and mark
it as an assumption. Delete this paragraph when filled.

## Status

Proposed / accepted / implemented. Date. Owner.

## Problem

What is wrong today, in one paragraph. Describe the failure or the ceiling,
not the solution.

## Evidence

The measured facts: counts, wall time, peak memory, failing tests, code
references. Anything not measured is an assumption, not evidence.

## Assumptions and falsifiers

- Assumption: ...
  Falsified by: ...

## Invariants

What must always hold: correctness, numerics, binding, lifetimes, cache
identity, dtype rules.

## Single sources of truth

What moves to exactly one place, and which duplicated copies are removed.

## Deletion rule

Which old path is removed, when, and what proves it can go.

## Metric and proof

The test, coverage count, or measured number that proves success, on a named
workload. For performance, record the before and after.

## Stages

For each stage: goal, work, acceptance, gate. No stage starts before the
previous one is green.

1. ...

## Non-goals

What this deliberately does not do.

## Accepted tradeoffs

Limits accepted for now, each with the trigger that would revisit it.

## References

Public docs only. Do not link, quote, or record paths under `docs/notes/`.
