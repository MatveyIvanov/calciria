# v0.1 implementation plan

The release milestone is a complete dense linear-algebra workflow: construct
an owned matrix and vector, compute with `f64`, solve a square system, and reuse
an LU factorization for several right-hand sides. The full capability list is
in [scope](overview.md).

The library scaffold, feature declaration, engineering rules, ADRs, and CI
configuration are in place. The tasks below cover the remaining implementation
and release preparation. The linked GitHub issues track delivery status.
Task IDs describe work items and are distinct from GitHub issue numbers.

## Delivery sequence

The order below is suitable for a single contributor. Dependencies identify
delivery prerequisites; contract design and test planning can begin earlier.
Numerical operations do not all depend on one another.
Each implementation task should produce a usable public behavior with its
verification and documentation. A task may span several small pull requests.

| ID | Task | Depends on |
| --- | --- | --- |
| [T01](https://github.com/MatveyIvanov/calciria/issues/2) | Specify container and structural error contracts | Existing architecture |
| [T02](https://github.com/MatveyIvanov/calciria/issues/3) | Implement the generic vector | T01 |
| [T03](https://github.com/MatveyIvanov/calciria/issues/4) | Implement the generic matrix | T01, T02 for shared test conventions |
| [T04](https://github.com/MatveyIvanov/calciria/issues/5) | Establish numerical verification and benchmark tooling | T02, T03 |
| [T05](https://github.com/MatveyIvanov/calciria/issues/6) | Implement initializers and transpose | T04 |
| [T06](https://github.com/MatveyIvanov/calciria/issues/7) | Implement explicit approximate comparison | T04 |
| [T07](https://github.com/MatveyIvanov/calciria/issues/8) | Implement element-wise arithmetic | T04 |
| [T08](https://github.com/MatveyIvanov/calciria/issues/9) | Implement dot product and Euclidean norm | T04 |
| [T09](https://github.com/MatveyIvanov/calciria/issues/10) | Implement matrix-vector and matrix-matrix products | T04 |
| [T10](https://github.com/MatveyIvanov/calciria/issues/11) | Specify the LU and solve contract | T01 |
| [T11](https://github.com/MatveyIvanov/calciria/issues/12) | Implement reusable LU factorization | T03, T04, T10 |
| [T12](https://github.com/MatveyIvanov/calciria/issues/13) | Implement reusable and one-shot solves | T02, T11 |
| [T13](https://github.com/MatveyIvanov/calciria/issues/14) | Validate the complete public workflow | T05–T09, T12 |
| [T14](https://github.com/MatveyIvanov/calciria/issues/15) | Prepare and verify the release candidate | T13 |

T05–T09 are separate numerical capabilities. T10 can begin once its listed
prerequisites are ready. LU tests must have independent references and must
not depend solely on Calciria's own multiplication or approximate comparison.

## Completion criteria for implementation tasks

Follow the [development workflow](development.md) and [testing rules](testing.md)
in every behavior change:

- Specify signatures, ownership, feature availability, shape requirements,
  failures, and applicable numerical guarantees before implementation.
- Write tests that fail for the intended missing behavior, implement, and
  refactor with passing checks. Cover unit behavior, principal public scenarios,
  and executable rustdoc examples. Add compile-fail tests with valid
  counterparts where the API deliberately prohibits a use.
- For each algorithm, record an independent reference, error measure,
  justified tolerances, difficult inputs, and meaningful properties. Test the
  documented special-value and invalid-input behavior.
- Include reproducible algorithm benchmarks and analyze results under the
  [benchmarking policy](benchmarking.md). The first implementation establishes
  a baseline; later changes compare against it. Add appropriate external
  comparisons and document any differences in the measured work.
- Update affected API documentation, manual contracts, and changelog entries.
  Resolve the relevant entries in [open decisions](open-decisions.md). Use an
  ADR for a new or changed shared architectural principle under the
  [scope policy](adr/index.md#scope).
- Pass the relevant local checks and CI, preserving the base/`linalg` boundary,
  MSRV, supported targets, safe-Rust policy, and runtime dependency policy.

Numerical test assertions must remain independent of the public approximate
comparison implementation. An agreement between two Calciria methods alone
does not establish correctness.

## Stage 1: Owning containers

### T01: Container and structural error contracts

Specify the public paths and signatures for `Vector<T = f64>` and
`Matrix<T = f64>`, construction from data into owning containers, dimensions,
checked shared and mutable access, indexing, and exact equality. Specify input ordering without
exposing the private storage representation.

Acceptance:

- Worked examples cover construction, reading, mutation, and structural
  failures. Operations have the minimum necessary trait bounds.
- Shape validation defines dimension-product overflow, capacity limits, buffer
  length mismatch, zero dimensions, and validation precedence.
- The allocation policy states which failures can be returned through `Result`
  and which allocations have no recoverable-failure guarantee. Apply that
  policy consistently to constructors and later allocating operations.
- Error domains, variants, payloads, and precedence are specified. Public error
  enums follow the existing non-exhaustive error policy.
- The construction, shape-validation, and allocation entries in the decision
  register are resolved for the container API. Numerical error details remain
  with the numerical tasks.

### T02: Generic vector

Implement construction from data, length queries, checked access, indexing,
explicit element mutation, and exact equality for the vector.

Acceptance:

- Empty and nonempty vectors retain their length after element changes.
- A test element without numeric, `Copy`, or `Clone` capabilities can be stored,
  read by reference, and replaced. Equality requires only its own element
  equality capability.
- Checked access returns the specified structured errors. Indexing and indexed
  assignment panic only as documented for out-of-bounds indices.
- Public integration tests and rustdoc examples establish the initial test
  layout. Choose the compile-fail mechanism, verify intended failure reasons,
  and include compiling counterparts for the protected invariants.
- All capabilities work without `linalg`; exact `f64` equality covers signed
  zeros and NaN.

### T03: Generic matrix

Implement construction from data, dimension queries, checked access, indexing,
explicit element mutation, and exact equality using private row-major storage.

Acceptance:

- Rectangular examples verify the constructor's input order and logical
  coordinates. Mutating an element preserves both dimensions.
- `0 x 0`, `0 x n`, and `n x 0` retain their shapes and compare according to
  shape and element equality.
- Shape mismatch, product overflow, capacity limits, and error precedence
  follow T01. Boundary validation tests avoid attempting enormous allocations.
- Non-`Copy`, non-`Clone`, nonnumeric elements work under the same structural
  contract as vectors. No public method can invalidate the shape-buffer
  relationship.
- Public examples and tests pass in the base configuration.

## Stage 2: Numerical building blocks

### T04: Numerical verification and benchmark tooling

Choose only the tools needed for the upcoming algorithms. Record versions,
commands, fixture locations, reproducibility information, and compiler support.
The first executable numerical benchmark can land together with T05.

Acceptance:

- Independent reference fixtures record their origin or generation procedure,
  input values, reference precision, and interpretation. Required checks can
  reproduce results without contacting an external service.
- Test helpers support operation-specific error measures and tolerances without
  using Calciria's public comparison method as the oracle. Generated cases, if
  used, have repeatable seeds and retain actionable failures.
- The benchmark harness, representative workloads, external comparison
  implementations, and result retention are selected. Development dependencies
  preserve the intended MSRV checks or have an explicitly separate tool scope.
- CI runs required new test mechanisms and verifies that benchmark targets
  build. Timing measurements use a documented environment and report
  variability; no uncalibrated timing threshold gates changes.

### T05: Initializers and transpose

Implement `f64` zero vectors, zero matrices, identity matrices, and owned matrix
transpose under `linalg`.

Acceptance:

- Zero-size and rectangular inputs have the specified output shapes and exact
  element mappings. Identity initialization covers size zero and ordinary sizes.
- Transpose returns a new owned matrix and preserves the source. Transposing
  twice restores the shape and element placement; NaN cases use suitable
  element checks rather than assuming ordinary equality.
- Allocation and shape failures follow the established contract. Benchmarks
  cover initialization and rectangular transpose with result allocation.

### T06: Approximate comparison

Specify and implement approximate comparison for `f64` matrices and vectors.

Acceptance:

- The finite-value formula, tolerance representation and valid domain,
  invalid-tolerance behavior, and shape-mismatch behavior are fixed before
  tests and implementation. Use a validated type if it provides a reusable
  invariant under the type-driven design policy.
- Tests cover values near zero, large scales, tolerance boundaries, invalid
  tolerances, empty shapes, and mismatched shapes.
- Signed zeros, NaN, and same-sign/opposite-sign infinities follow the numerical
  contract. Extreme finite inputs exercise arithmetic inside the comparison.
- Exact equality remains independently tested. Comparison benchmarks cover
  full scans and representative early exits.

### T07: Element-wise arithmetic

Implement named checked addition, subtraction, and scalar multiplication for
`f64` vectors and matrices.

Acceptance:

- Analytical cases cover each operation, rectangular matrices, and empty shapes.
- Incompatible operands return the specified structured errors. Success and
  failure preserve inputs; successful calls return newly owned results.
- Tests cover IEEE behavior for NaN, infinities, signed zeros, and overflow
  according to each operation's contract.
- Per-operation benchmarks record the cost of the full allocating call.

### T08: Dot product and Euclidean norm

Specify accumulation and scaling strategies, then implement the two vector
operations with separate numerical contracts.

Acceptance:

- Contracts state empty-input behavior, dimension requirements, exceptional
  values, accuracy assumptions, and limitations.
- Independent references cover ordinary inputs, cancellation, mixed scales,
  very large and very small finite values. Norm tests distinguish avoidable
  intermediate overflow or underflow from an unrepresentable result.
- Error measures and tolerances are justified for each input class. Numerical
  failures are assessed against the chosen contract, not one global epsilon.
- Benchmarks cover representative lengths and record any accuracy/performance
  tradeoffs against an appropriate reference implementation.

### T09: Matrix products

Specify accumulation and accuracy contracts, then implement matrix-vector and
matrix-matrix multiplication as named checked methods.

Acceptance:

- Matrix-vector multiplication returns a vector. Rectangular and incompatible
  shapes have explicit results or errors, including compatible products with
  an empty inner dimension.
- Analytical and independent reference cases verify shapes, elements,
  accumulation behavior, special values, and difficult scales. Inputs remain
  unchanged on success and failure.
- Test references do not call the production multiplication kernel. Sharing a
  private kernel with another method requires the same numerical contract.
- Benchmarks include small, rectangular, and larger workloads, align allocation
  and layout costs in comparisons, and preserve the single-thread contract.

## Stage 3: Linear systems

### T10: LU and solve contract

Complete the public and numerical contract before implementing factorization.

Acceptance:

- Specify factorization and solve signatures, the permutation convention,
  compatible shapes, ownership, and what successful factor construction proves.
- Decide zero-pivot and near-zero-pivot policies, singular-factor construction
  versus solve failure, empty systems, diagnostic data, validation precedence,
  and the stages that detect numerical breakdown or non-finite results.
- Specify one-shot and factor-reuse behavior, including the cost and validation
  performed by each path. Do not promise universal detection of ill-conditioning.
- Prepare analytical and independent reference cases requiring row swaps,
  well-conditioned and poorly conditioned systems, singular cases, and invalid
  inputs. Select reconstruction, residual/backward-error, and forward-error
  measures with justified expectations.
- Document the resulting LU and solve contract in the numerical guide and
  API reference. Update an ADR only if a shared architectural decision changes.

### T11: Reusable LU factorization

Implement partial-pivot LU as an owning factorization value under T10.

Acceptance:

- Cases requiring multiple row swaps check permutation handling and
  reconstruction under the chosen convention. Internal tests may inspect
  factors; test needs alone do not add public factor accessors.
- Independent references and analytical fixtures cover the numerical contract,
  including its singular, empty, non-finite, and detected-breakdown behavior.
- Construction preserves the source matrix. Internal checks verify that the
  factors own their data and retain their representation after the source is
  mutated or dropped. Public access cannot invalidate their guarantees.
- Factorization benchmarks include copying, allocation, and pivoting performed
  by the public call, with correctness checked outside the timed region.

### T12: Reusable and one-shot solves

Implement triangular solves with the stored permutation and expose both reuse
of an LU value and a one-shot matrix solve through the same implementation.

Acceptance:

- Multiple vector right-hand sides reuse one factorization and return fresh
  solution vectors. Valid solves do not mutate inputs or stored factors.
  Public integration tests solve successfully after the source matrix is
  mutated or dropped.
- Independently known solutions and external reference fixtures verify results.
  Poorly conditioned cases assess scaled residual and forward error separately.
- Shape errors, non-finite right-hand sides, detected numerical failures, and
  non-finite outputs follow T10, including its empty-system policy.
- One-shot and reused paths satisfy their shared contract. A failed solve
  preserves the factorization for a later valid right-hand side.
- Separate benchmarks measure factorization, solve from existing factors, and
  one-shot solve with equivalent work clearly identified in comparisons.

## Stage 4: Complete workflow and release

### T13: Public workflow and documentation

Exercise the complete v0.1 scope as a downstream library user.

Acceptance:

- A public integration scenario constructs a system, solves it, checks the
  result against an independent expectation, reuses factors with another
  right-hand side, and handles a documented error.
- Executable examples cover the main workflow and feature requirements. The
  manual connects the mathematics, numerical limitations, and public API.
- Every capability in the scope table maps to implementation, contract tests,
  documentation, and applicable benchmark coverage. This is a coverage audit;
  those artifacts are delivered with the preceding implementation tasks.
- Prohibited API uses have focused compile-fail checks with valid counterparts.
  All supported targets and required toolchain/feature configurations pass CI.

### T14: Release candidate

Prepare a reproducible candidate for version `0.1.0`.

Acceptance:

- All release-scope decisions are resolved. Future-extension decisions remain
  explicitly outside the release. Public API paths, trait bounds, errors, and
  documented guarantees receive a compatibility review.
- Benchmark baselines include environment, variation, comparison results, and
  investigated regressions. Performance claims match the measured workloads.
- Choose crate and documentation publication destinations, establish API/manual
  links, and document release commands and the migration-guide convention.
- Validate the distributable package and examples from the packaged source;
  check feature configurations, metadata, license files, and dependency policy.
- Complete the changelog and run the release checks against the same candidate
  revision. Publishing the crate, documentation, and release tag is a separate
  final action after the candidate passes.

## Starting point

Start with T01, then deliver T02 as the first working API. Subsequent contract
questions are resolved with the task that needs them. Views, additional scalar
arithmetic, output-buffer APIs, and parallel execution remain extension work
under the existing [architecture](architecture.md).
