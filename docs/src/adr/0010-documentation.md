# ADR 0010: Documentation

Status: Accepted

## Context

Callers need accurate API contracts, while implementers need mathematical
explanations and stable engineering rules. Keeping examples executable helps
the documentation stay aligned with the implementation.

## Decision

Write identifiers, comments, and documentation in English. Generate the API
reference with rustdoc. Use mdBook for the manual, mathematical derivations,
architecture, ADRs, and engineering guides, with MathJax for typeset equations.

Document public types and methods, including relevant invariants, failures,
ownership, mutation, allocation, and numerical limitations. Use executable
examples for the main scenarios and link the manual to the API reference.

## Rationale and consequences

Contracts live beside their API items and can be verified through doctests.
The manual can explain algorithms and cross-cutting guarantees without making
every API entry a mathematical tutorial. Documentation tools remain development
tools and do not become runtime dependencies.

The [documentation guide](../documentation.md) defines notation, feature-aware
examples, and content requirements and identifies the pinned mdBook version.
Select the hosting destination before publication.
