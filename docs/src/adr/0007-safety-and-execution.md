# ADR 0007: Safety and execution

Status: Accepted

## Context

The library's initial correctness model should make memory behavior and CPU
execution straightforward to reason about and benchmark.

## Decision

Use safe Rust throughout the project's own v0.1 code and enforce
`#![forbid(unsafe_code)]` in the library. Introducing unsafe code requires a
separate ADR with measured benefit, a safety argument, and targeted checks.

Execute calls synchronously on one thread. Do not start hidden threads or
pools. Future internal parallel execution requires an explicit mode.

## Rationale and consequences

These constraints reduce the initial verification surface and make thread
usage predictable for host applications. Performance work must operate within
them until a new decision changes the contract.

Callers may use ordinary Rust concurrency when their values permit it.
`Send` and `Sync` follow the contained types and Rust's auto-trait rules;
arbitrary generic scalars do not receive unconditional thread-safety promises.
Single-thread execution does not imply bit-identical floating-point results
across platforms or compiler versions.
