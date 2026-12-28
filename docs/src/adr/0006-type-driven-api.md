# ADR 0006: Type-driven API design

Status: Accepted

## Context

Operations should be available only when their required structural guarantees
hold. Some guarantees can be preserved by the type system after validating
runtime data.

## Decision

Represent durable invariants and available operations with appropriate structs,
newtypes, enums, or typestate. Validate data-dependent conditions in fallible
constructors and transitions. Keep invariant-bearing fields private and ensure
mutation preserves the guarantee or explicitly returns a weaker type.

When a transition invalidates a previous state, consume its owned value.
For fallible transitions, specify whether the original value can be recovered.
Use compile-fail tests for prohibited uses and compiling counterparts for
allowed uses.

## Rationale and consequences

Types make valid usage discoverable and prevent repeated misuse of established
states. Runtime dimensions and numerical conditioning still need runtime
checks or numerical reasoning. Introduce abstractions around demonstrated
contracts; an interface trait is not required for every structure.

The [style guide](../style-guide.md) applies this rule to ownership, mutation,
and generic containers, including typed per-call policies when the result
guarantees depend on the selected behavior. The [LU and solve
specification](../lu-solve.md) applies these principles to factorization
states and checked solution values.
