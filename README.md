# Calciria

A modular numerical computing library for Rust.

**Status:** initial library scaffold. Container and numerical APIs are under
development; the [v0.1 scope](docs/src/overview.md) describes the implementation
milestone.

Calciria is designed around generic owning containers, explicit ownership and
errors, and documented numerical contracts. The first milestone is dense
linear algebra with `f64`, including reusable LU factorization and square
linear-system solves. The library uses safe Rust and has no third-party
runtime dependencies.

## Features

No features are enabled by default. `linalg` enables the linear-algebra module.
The [architecture](docs/src/architecture.md) specifies how generic containers
and numerical functionality fit together.

## Development

Install Rust through [rustup](https://rustup.rs/). The repository pins Rust
1.100.1 with rustfmt and Clippy; the MSRV is Rust 1.85.0.

```sh
cargo test --locked --no-default-features
cargo test --locked --features linalg
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
```

The scaffold currently has no numerical implementation or numerical tests.
Each new behavior follows the [TDD and testing rules](docs/src/testing.md).
See [CONTRIBUTING.md](CONTRIBUTING.md) for all checks and the implementation
workflow.

## Documentation

- [v0.1 implementation plan](docs/src/roadmap-v0.1.md)
- [Architecture and module boundaries](docs/src/architecture.md)
- [Container API contract](docs/src/container-api.md)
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
