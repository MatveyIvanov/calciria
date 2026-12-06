# Contributing

Read the [architecture](docs/src/architecture.md),
[style guide](docs/src/style-guide.md), and
[development workflow](docs/src/development.md) before implementing a change.
Read the [testing rules](docs/src/testing.md) before writing or editing tests.
Numerical work also follows the [numerical contracts](docs/src/numerics.md) and
[benchmarking policy](docs/src/benchmarking.md).

## Implementation workflow

Define the public interface and its contract, write tests that fail for the
intended reason, implement the behavior, and refactor with passing checks.
Resolve the relevant [open decisions](docs/src/open-decisions.md) before
committing to an API. Add benchmarks with numerical algorithms. Record new
or changed shared architectural principles under the
[ADR scope policy](docs/src/adr/index.md#scope). Describe routine feature and
API details in rustdoc and the relevant contract.

Keep documentation and the [changelog](CHANGELOG.md) aligned with the resulting
behavior. All project text is in English. Development tools and dependencies
are allowed; the library itself has no third-party runtime dependencies.

## Local checks

Run these commands from the repository root with rustup installed. The
`rust-toolchain.toml` file selects the development toolchain automatically.

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets --no-default-features -- -D warnings
cargo clippy --locked --all-targets --features linalg -- -D warnings
cargo test --locked --no-default-features
cargo test --locked --features linalg
```

Check the MSRV and current stable compiler:

```sh
rustup toolchain install 1.85.0 --profile minimal
cargo +1.85.0 test --locked --no-default-features
cargo +1.85.0 test --locked --features linalg
rustup toolchain install stable --profile minimal
cargo +stable test --locked --no-default-features
cargo +stable test --locked --features linalg
```

Build and validate documentation with Python 3 and mdBook 0.5.4:

```sh
python3 scripts/check-docs.py
cargo doc --locked --no-deps --no-default-features
cargo doc --locked --no-deps --all-features
cargo install mdbook --version 0.5.4 --locked
mdbook build docs
```

CI treats rustdoc warnings as errors using `RUSTDOCFLAGS=-D warnings`.
The link checker validates local file links and mdBook chapter coverage;
external URLs and fragment anchors require separate review.

## Verification coverage

CI tests the minimal and `linalg` configurations on the MSRV, pinned development
compiler, and current stable compiler for each supported target:

| Target | GitHub Actions runner |
| --- | --- |
| `x86_64-unknown-linux-gnu` | `ubuntu-24.04` |
| `aarch64-apple-darwin` | `macos-15` |
| `x86_64-apple-darwin` | `macos-15-intel` |
| `x86_64-pc-windows-msvc` | `windows-2022` |

Formatting, Clippy, and documentation builds use the pinned development
compiler. Update the manifest MSRV, toolchain file, CI, and guides together
when changing compiler support. Keep the mdBook version in the manifest's
tooling metadata, CI, and documentation in sync.

Tests, reference fixtures, and benchmark workloads are added with the behavior
they verify. The initial scaffold has no numerical tests or performance
baselines. Once algorithms exist, their checks must follow the numerical and
benchmarking policies; timing thresholds wait for stable measurements.

Commit `Cargo.lock` to reproduce development checks. Consumers resolve the
library's dependencies through their own project's lockfile.
