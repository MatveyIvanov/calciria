# ADR 0011: Fallible allocation of numerical buffers

Status: Accepted

## Context

Numerical operations create owned results and may need temporary storage.
Buffer sizes depend on runtime dimensions. Callers need an error result when
an allocation request reports failure, consistently with the library's
structured error policy.

## Decision

For the v0.1 numerical API, reserve library-owned output and temporary buffers
through fallible allocation mechanisms. Propagate reported reservation failures
through the operation's typed `Result` error. Apply the same rule to
initializers, arithmetic, transpose, factorization, and solve whenever they
create such storage.

After reservation, filling a buffer must stay within its reserved capacity.
Copies needed by an operation must follow the same allocation policy. Creating
the error value itself must not require another heap allocation.

The initial `from_vec` constructors reuse the caller's existing vector storage.
Allocation of that input occurs before the constructor call and belongs to
the caller. Matrix construction errors retain the ownership behavior specified
in the [container contract](../container-api.md).

The guarantee covers failures returned by the reservation mechanism. It does
not promise recovery if an allocator or the operating system terminates the
process without reporting a failure to the library.

## Rationale and consequences

Callers can handle a reported inability to reserve a numerical buffer alongside
other operational errors. Implementations must account for temporary storage
and copies as well as the final result.

Stable Rust provides fallible vector reservation. A reservation can fail because
of capacity overflow or a reported allocator failure; successful reservation
provides at least the requested capacity, which need not be exactly that size.
[Vec::try_reserve_exact](https://doc.rust-lang.org/std/vec/struct.Vec.html#method.try_reserve_exact)

Error payloads, capacity validation, and precedence relative to structural
errors belong to the detailed API contracts. Expected numerical-buffer
allocation failures must not be handled by panicking or by catching a panic
from an infallible allocation.
