# ADR 0012: Container construction and element access

Status: Accepted

## Context

Generic owning containers need predictable construction, mutation, and error
behavior while preserving runtime shape invariants. Their public API must be
usable with element types that have no numeric or cloning capabilities.

## Decision

Expose `Matrix<T = f64>` and `Vector<T = f64>` at the crate root. Expose
structural and allocation error types through `calciria::error`. These public
types and structural operations are available without `linalg`; implementation
modules remain private.

Both containers accept owned vector data through `from_vec`. Matrix input is
ordered by complete rows. Its constructor first checks dimension-product
overflow, then requires the input length to match exactly. It returns a typed
construction error on failure and drops the supplied input. Vector construction
uses the input length directly and is infallible.

Provide `get` and `get_mut` for checked access, returning shared or mutable
element references through `Result`. Indices are zero-based. Vector indexing
uses one index; matrix indexing uses a row-column pair. Out-of-bounds indexing
panics as documented. Element changes preserve fixed dimensions and length.

Dimension queries return values directly. Empty containers retain their shape.
Exact equality compares shape and corresponding elements when the element type
supports `PartialEq`.

Use separate non-exhaustive error enums for matrix construction, matrix access,
and vector access. Their structured payloads carry the relevant dimensions,
indices, and counts. Buffer allocation follows
[ADR 0011](0011-fallible-buffer-allocation.md).

## Rationale and consequences

Strict construction establishes shape consistency before exposing a container.
Consuming input on both success and failure keeps construction errors
independent of the element type. Callers that need to retain separate data
must arrange ownership before the call.

Borrowed element access supports non-`Copy` and non-`Clone` types. Unrestricted
mutable element references preserve the base container invariants because
those invariants concern shape and length rather than element values.

Stable public paths and private implementation modules permit internal
reorganization while preserving the API. Input ordering, borrowing behavior,
and documented resource guarantees remain part of compatibility.

The [container API contract](../container-api.md) specifies signatures, error
variants, validation precedence, boundary cases, and implementation acceptance
criteria. It refines the generic-container and error policies in
[ADR 0002](0002-generic-containers.md) and
[ADR 0003](0003-operations-and-errors.md).
