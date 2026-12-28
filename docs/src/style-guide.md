# Rust style and API design

## Formatting and linting

Use the default Rust formatting rules and check them in CI with `cargo fmt --all -- --check`. Gate CI on standard Clippy warnings. Adopt additional lints individually when they enforce a useful project rule. When a lint suggestion would make a contract or algorithm harder to follow, keep the exception local and explain the reason. [Rust Style Guide](https://doc.rust-lang.org/style-guide/), [Clippy usage](https://doc.rust-lang.org/clippy/usage.html)

Write explicit loops when indexing, traversal order, or numerical accumulation is clearer as a loop. Use iterators when they make the data flow clearer. Account for the cost of cloning values or buffers, especially inside numerical kernels. Use `unwrap` in contexts where failure is intentionally fatal, such as a test that requires a successful result. In library code, preserve the public error contract and make any assumption that makes failure unreachable apparent at the call site.

## Type-driven design

Encode durable invariants and available operations in types. Keep fields private when direct changes could invalidate shape, length, or a numerical guarantee. Validate facts that depend on the input at runtime in fallible constructors, methods, or transitions. Matrices and vectors have runtime dimensions. A shape check establishes compatibility for the operation that performed it.

Keep generic storage and structural operations independent of numerical capabilities. `Matrix<T = f64>` and `Vector<T = f64>` impose no numeric, `Copy`, or `Clone` bound on the container. Borrow elements for read access and require bounds on the operations that actually need them. Numerical operations in v0.1 use `f64`. Add shared abstractions when real implementations need them. [Architecture](architecture.md)

Use distinct structs, newtypes, enums, or typestate when they help callers see which operations are available. For example, an illustrative connection API could consume `Connection<Closed>` to open a `Connection<Opened>` and consume the opened value to close it. A consuming transition prevents reuse of the previous owned value. For a fallible transition, state whether the caller can recover the original value or whether the transition consumes it even on failure.

A method that mutates a validated value must preserve its invariant, validate the change before exposing the result, or return a type with weaker guarantees. Provide unrestricted mutable element access only when every permitted assignment preserves the type's invariant. For the base containers, element assignments preserve shape and length. Successful LU construction establishes the algorithm's factorization contract and gives the caller an object that owns its factors. Conditioning and forward accuracy require separate numerical reasoning. [Numerical contracts](numerics.md)

## Errors, ownership, and safety

Return `Result` for checked access and expected operational failures. Keep infallible operations direct. Indexing and indexed assignment panic on out-of-bounds access. Group public error enums by API domain, give them useful structured data, mark them `#[non_exhaustive]`, and implement `Debug`, `Display`, and `std::error::Error`. [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/checklist.html)

For project-defined functions and methods, do not add `try_` solely because
an operation returns `Result`. Use `try_` when it distinguishes actual
alternatives with different failure behavior.

Make ownership and mutation visible through signatures and names. The v0.1 container-valued arithmetic methods and transpose return new owned results and preserve their inputs on success and error. Scalar reductions borrow their inputs and document their numerical behavior and allocation requirements. Document copying, allocation, and buffer reuse where they affect the caller. Use the usual `as_`, `to_`, and `into_` naming conventions for conversions.

Apply `#![forbid(unsafe_code)]` to the library. Revisit this rule through an ADR only with a measured benefit, a defensible safety argument, and targeted checks.

## Numerical algorithm selection

Use an operation-specific enum when callers choose a numerical algorithm
with the same result type and capabilities. A short method can delegate to an
`_using` method with a documented default.
The explicit method keeps structural validation and ownership guarantees while
selecting the numerical kernel before its loop. Name variants after their
numerical behavior; performance depends on the implementation and workload.
Do not use global settings or behavior-changing Cargo features for this choice.
Defaults and variant semantics are public contracts subject to compatibility
rules. Use non-exhaustive strategy enums when future algorithms must be added
without breaking downstream matches.

When a choice changes the guarantees or capabilities of the result, use
concrete policy types and a sealed trait with associated output and error
types. A generic `_using` method can then express those differences at compile
time. Encode required inputs in the policy type; do not make a mandatory
reference an optional field checked only at runtime. Keep the abstraction
specific to the operation. Invariant-bearing results expose read-only access
and a consuming conversion to an ordinary mutable value.

## Comments and API documentation

Write identifiers, comments, and documentation in English. Make routine behavior
clear through meaningful names and straightforward code structure.

Use ordinary `//` and `/* ... */` comments only for reasoning that is not
apparent from the code: non-obvious invariants, algorithmic choices, numerical
limitations, or constraints that explain an otherwise surprising implementation.
Explain why the code works or why the approach is necessary. Do not narrate
statements, explain routine Rust syntax, or repeat the names of fields and
methods. Simple private fields and straightforward operations need no comments.

Use `///` and `//!` for rustdoc API documentation. These comments describe the
caller-facing contract and appear in the generated reference. Public error
variants and fields may need concise documentation of their meaning, such as
zero-based indices or supplied versus required dimensions. Keep documentation
focused on information useful to callers, including executable examples and
prohibited uses under the [documentation guide](documentation.md).
