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
| [0012](0012-container-construction-and-access.md) | Strict owning construction, checked reference access, and stable public paths | Accepted |

## Maintaining decisions

A record states the problem, decision, rationale, and consequences in terms
that are meaningful without development discussions. Accepted status records
a design commitment; implementation is verified through the development
workflow.

Clarify an existing record when its meaning remains unchanged. When replacing
an architectural decision, add a new record and link the old and new records
with an explicit supersession status. Keep the active guides consistent with
the current decision. Describe technical tradeoffs and resulting contracts.
