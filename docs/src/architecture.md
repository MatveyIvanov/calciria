# Architecture

The planned v0.1 implementation follows these boundaries. See the [scope
and implementation status](overview.md).

## Package and module boundaries

Use one library package with private implementation modules and documented
public entry points. Dependencies between modules follow the capabilities
they require:

```text
linalg algorithms and LU
          |
          v
generic containers, access, and structural validation
```

The base layer must not depend on LU or other numerical algorithms. Keep error
types near their API domain. Internal kernels may be shared by multiple public
operations; public wrappers apply the relevant validation and ownership
contract.

The Cargo feature contract is:

```toml
[features]
default = []
linalg = []
```

| Configuration | Planned capabilities |
| --- | --- |
| Base | Generic containers, construction from data, dimensions, access, element changes, structural validation, exact equality where supported |
| `linalg` | The v0.1 `f64` initializers, numerical operations, approximate comparison, LU, and solve |

Features add capabilities and preserve the behavior of existing operations.
Cargo can unify requested features across dependency paths, so a feature must
not serve as an exclusive behavior switch. The library has no third-party
runtime dependencies; `std` is available. Third-party testing, benchmarking,
and documentation tools are permitted as development tooling.
[Cargo feature rules](https://doc.rust-lang.org/cargo/reference/features.html)

## Containers and representation

The [container API contract](container-api.md) specifies public paths,
construction, access, dimensions, exact equality, and typed errors.

`Matrix<T = f64>` owns its elements and retains both dimensions. `Vector<T = f64>`
owns its elements and retains its length. Constructors establish that the
element count matches the shape. Private fields preserve this relationship.
No numeric, `Copy`, or `Clone` bound is imposed on the container itself.
Individual operations require only the capabilities they use.

Both containers initially use contiguous buffers; matrices use row-major order.
Representation is private. Public indexing and traversal describe logical
coordinates and a documented order. Constructor input order must be explicit.
Changing storage must preserve these public semantics, as well as any
documented complexity, allocation, or borrowing guarantees.

Dimensions may be zero. Empty matrices retain both dimensions, so `0 x 0`,
`0 x 3`, and `3 x 0` are distinct shapes. Vectors may be empty. Element mutation
cannot change matrix dimensions or vector length in v0.1.

Future read-only and mutable views are distinct public types. Keeping them
separate makes borrowing and ownership visible and lets an owning container
retain its existing meaning. Generic storage also permits non-`Copy` scalars;
it does not establish that all numerical algorithms work for those scalars.

## Operations and failure

Checked access and expected operational failures return `Result`. Infallible
queries return their values directly. Indexing and indexed assignment have a
documented out-of-bounds panic.

Expose arithmetic exclusively through named checked methods in v0.1; do not
implement arithmetic operator overloads. Container-valued arithmetic and
transpose preserve their inputs on success and error and return new owned
results. Matrix-vector multiplication returns a vector. Vector reductions
borrow their inputs and return scalar values without allocation. Algorithm
selection uses explicit per-call enum values; default wrappers preserve their
documented numerical behavior. Methods that later write into existing
buffers must make that behavior explicit in their API.

Public errors are enums grouped by meaningful API domains, carry useful data,
implement `Debug`, `Display`, and `std::error::Error`, and use
`#[non_exhaustive]`. Exact signatures and error payloads are specified before
the corresponding implementation. Library-owned numerical output and temporary
buffers use fallible reservation and return reported failures through typed
errors under [ADR 0011](adr/0011-fallible-buffer-allocation.md). Structural
validation and allocation errors are specified in the
[container API contract](container-api.md). Remaining numerical error contracts
are tracked in [open decisions](open-decisions.md).

## Factorization as a reusable value

LU factorization owns its computed factors and permutation information and
preserves the original matrix. It can solve repeated systems with compatible
vector right-hand sides. Later changes to the source matrix cannot change an
existing factorization. The one-shot solve delegates to the same factorization
and solve implementation.

The v0.1 solver targets square nonsingular systems using partial pivoting.
Finite-input checks and detected numerical failures belong to its contract.
A factorization value represents the checks that construction performed. The
[LU and solve specification](lu-solve.md) distinguishes finite general factors
from factors whose computed pivots are all nonzero. Only the latter expose
solve. Neither state certifies good conditioning or small forward error.

Optional residual checking uses typed per-call policies and an immutable
checked result. Reusing an LU value for a checked solve requires an explicit
reference matrix; the factors retain no additional copy of the input matrix.
Independent checking uses the same componentwise criterion for square and
rectangular systems and preserves the candidate on error.

## Evolution

Keep storage details and algorithm kernels behind public entry points.
Introduce reusable abstractions when concrete implementations establish a
shared contract. Additional scalar types may need different operations,
precision contexts, or algorithms while using the same containers.

If independent release schedules or dependency boundaries justify multiple
packages, modules can become separate crates and the original crate can
retain a facade where compatible. A workspace migration still requires
checking public paths, trait implementations, feature propagation, and
dependency policy. Private modules reduce that work without making every
future split transparent.
