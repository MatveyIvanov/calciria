# Calciria

A modular numerical computing library for Rust.

**Status:** the generic owning `Matrix<T>` and `Vector<T>` support construction,
access, element changes, and exact equality. With `linalg`, `f64` containers
also support zero and identity initialization, owned transpose, and approximate
comparison with validated tolerances, addition, subtraction, and scalar
multiplication. Vectors provide compensated dot products and scaled Euclidean
norms without allocation. Explicit algorithm enums also select uncompensated
dot products and unscaled norms. Checked matrix and matrix-vector products
use the same accumulation choices and allocate new owned results. Square LU
factorization provides strict and general pivot states, owned factor copies,
a permutation iterator, and a consuming state transition. See the
[v0.1 scope](docs/src/overview.md).

Calciria is designed around generic owning containers, explicit ownership and
errors, and documented numerical contracts. The first milestone is dense
linear algebra with `f64`, including reusable LU factorization and square
linear-system solves. The library uses safe Rust and has no third-party
runtime dependencies.

## Features

No features are enabled by default. `Matrix`, `Vector`, and their structural
errors are available in every build. `linalg` enables `f64` initialization,
owned transpose, approximate comparison, element-wise arithmetic, vector
reductions, matrix products, LU factorization, and the linear-algebra module.
The [architecture](docs/src/architecture.md) specifies how generic containers
and numerical functionality fit together.

## Example

```rust
use calciria::{Matrix, Vector};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut values = Vector::from_vec(vec![1.0, 2.0, 3.0]);
    *values.get_mut(1)? = 20.0;
    assert_eq!(values[1], 20.0);
    assert_eq!(values.len(), 3);

    let mut matrix = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    assert_eq!(matrix[(1, 0)], 4.0);
    *matrix.get_mut(1, 2)? = 60.0;
    assert_eq!(matrix[(1, 2)], 60.0);
    assert_eq!((matrix.row_count(), matrix.column_count()), (2, 3));
    Ok(())
}
```

## Development

Install Rust through [rustup](https://rustup.rs/). The repository pins Rust
1.100.1 with rustfmt and Clippy; the MSRV is Rust 1.85.0.

```sh
cargo test --locked --no-default-features
cargo test --locked --features linalg
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
```

Each new behavior follows the [TDD and testing rules](docs/src/testing.md).
See [CONTRIBUTING.md](CONTRIBUTING.md) for all checks and the implementation
workflow.

## Documentation

- [v0.1 roadmap](docs/src/roadmap-v0.1.md)
- [Architecture and module boundaries](docs/src/architecture.md)
- [Container API contract](docs/src/container-api.md)
- [Initialization and transpose](docs/src/initialization.md)
- [Approximate comparison](docs/src/comparison.md)
- [Element-wise arithmetic](docs/src/arithmetic.md)
- [Dot product and Euclidean norm](docs/src/vector-reductions.md)
- [LU and solve specification](docs/src/lu-solve.md) and [reference cases](docs/src/lu-verification.md)
- [Rust style and API design](docs/src/style-guide.md)
- [Numerical contracts](docs/src/numerics.md)
- [Testing](docs/src/testing.md) and [benchmarking](docs/src/benchmarking.md)
- [Architecture decision records](docs/src/adr/index.md)
- [Open decisions](docs/src/open-decisions.md)

Build the API reference and manual locally:

```sh
cargo doc --locked --no-deps --all-features --open
cargo install mdbook --version 0.5.4 --locked
mdbook serve docs --open
```

All project documentation is written in English. The manual uses MathJax for
mathematical notation.

## License

Calciria is licensed under the [MIT license](LICENSE).
