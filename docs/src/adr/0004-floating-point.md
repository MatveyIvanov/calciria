# ADR 0004: Floating-point semantics

Status: Accepted

## Context

Floating-point arithmetic includes exceptional values and rounding. Storage,
basic operations, and strict numerical algorithms need different guarantees.

## Decision

Allow every `f64` value in the base containers. Basic arithmetic follows `f64`
semantics; a successful operation can contain infinities or NaNs. Strict
algorithms validate their required numerical conditions and report detected
failures under an explicit contract.

Exact equality compares shapes and elements. Approximate comparison is a
separate operation with explicit absolute and relative tolerances. NaN never
compares approximately equal; infinities do so only with the same sign.

Require documented numerical behavior across supported platforms and
versions, without a general promise of identical result bits.

## Rationale and consequences

Containers remain general-purpose while each algorithm states its limitations.
Finite outputs do not establish forward accuracy or good conditioning.
Optimizations must preserve numerical guarantees. Tolerances depend on the
operation and scale; there is no universal epsilon. Precise comparison and LU
policies are tracked in [open decisions](../open-decisions.md).
