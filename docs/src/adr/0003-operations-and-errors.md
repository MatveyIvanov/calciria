# ADR 0003: Explicit operations and structured errors

Status: Accepted

## Context

Runtime dimensions make invalid shapes possible. Callers need predictable
ownership, mutation, and failure behavior when composing numerical operations.

## Decision

Expose arithmetic exclusively through named checked methods in v0.1, without
arithmetic operator overloads. Checked access and expected operational failures
return `Result`; infallible operations return direct values. Indexing
and indexed assignment document their out-of-bounds panic.

Arithmetic and transpose return new owned results and preserve their inputs on
success and error. Future output-buffer methods expose mutation explicitly.

Group typed errors by API domain. Public error enums provide useful structured
data, implement `Debug`, `Display`, and `std::error::Error`, and are
`#[non_exhaustive]`.

## Rationale and consequences

Callers can handle shape and numerical failures without parsing strings.
Allocation and error paths remain visible in the contract. New error variants
can be added under the non-exhaustive contract; existing variant fields and
behavior still follow compatibility rules. Container signatures, structural
errors, and allocation guarantees are specified in the
[container API contract](../container-api.md), with the detailed policies in
[ADR 0011](0011-fallible-buffer-allocation.md) and
[ADR 0012](0012-container-construction-and-access.md). Remaining numerical error
contracts are tracked in [open decisions](../open-decisions.md).
