# Architecture decision records

These records define the architectural baseline. Detailed contracts and
unresolved parameters are maintained in the linked engineering guides and
[open decisions](../open-decisions.md).

| Record | Decision | Status |
| --- | --- | --- |
| [0001](0001-package-and-features.md) | One package, additive opt-in features, no third-party runtime dependencies | Accepted |
| [0002](0002-generic-containers.md) | Generic owning containers with private row-major storage | Accepted |
| [0003](0003-operations-and-errors.md) | Explicit operations and structured errors | Accepted |
| [0004](0004-floating-point.md) | Algorithm-specific numerical guarantees and separate approximate comparison | Accepted |
| [0005](0005-lu-factorization.md) | Reusable owning LU factorization | Accepted |
| [0006](0006-type-driven-api.md) | Types encode durable invariants and available operations | Accepted |
| [0007](0007-safety-and-execution.md) | Safe, synchronous, single-thread execution | Accepted |
| [0008](0008-numerical-verification.md) | Numerical TDD and benchmark evidence | Accepted |
| [0009](0009-toolchains-and-compatibility.md) | Stable toolchains, explicit MSRV, and versioned contracts | Accepted |
| [0010](0010-documentation.md) | English rustdoc API reference and mdBook manual | Accepted |
| [0011](0011-fallible-buffer-allocation.md) | Fallible allocation of library-owned numerical buffers | Accepted |

## Scope

ADRs record durable architectural decisions and their rationale. Create a record
when a change introduces or replaces a shared principle or architectural
boundary that materially constrains the library or several capabilities.
Examples include package boundaries, the dependency policy, ownership models,
allocation guarantees, numerical guarantees, and execution modes.

Routine features that follow the existing architecture are specified in
rustdoc, the relevant API or numerical contract, and their tests. Method names,
signatures, error variants, algorithm implementation details, and benchmark
workloads do not require individual ADRs. A public API change alone does not
require an ADR; compatibility, changelog, and migration requirements still
apply.

Engineering guides and API contracts provide the current rules and detailed
behavior. ADRs explain the architectural choices behind those rules. Keep
operational detail in the guides and link to it from the relevant record.

## Maintaining decisions

A record states the problem, decision, rationale, and consequences in terms
that are meaningful without development discussions. Accepted status records
a design commitment; implementation is verified through the development
workflow.

Clarify an existing record when its meaning remains unchanged. When replacing
an architectural decision, add a new record and link the old and new records
with an explicit supersession status. Keep the active guides consistent with
the current decision. Describe technical tradeoffs and resulting contracts.
