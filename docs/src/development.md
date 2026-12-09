# Development and compatibility

## Implementation workflow

1. Define the operation's public contract: ownership, shapes, output, failures,
   feature availability, and applicable numerical guarantees. Resolve any
   blocking item in the [decision register](open-decisions.md).
2. Specify the interface and write tests that fail for the intended missing
   behavior. For numerical work, define the reference, error measure,
   justified tolerances, difficult inputs, and properties first.
3. Implement the smallest complete behavior and run the relevant checks.
4. Refactor with passing checks, update executable examples and documentation,
   and add or update the algorithm's benchmarks.
5. Review the change against the numerical contract, compatibility rules, and
   performance evidence. Document routine feature and API details in rustdoc
   and the relevant contract. Use an ADR when introducing or changing a shared
   architectural principle, following the [scope policy](adr/index.md#scope).

Follow the [testing](testing.md), [style](style-guide.md), and
[benchmarking](benchmarking.md) requirements. A newly written test must fail
because of the intended behavior; an unrelated compilation or setup failure
does not establish the red step of TDD.

## Toolchain and CI

Development uses stable Rust 1.100.1 with rustfmt and Clippy as declared in
`rust-toolchain.toml`. The library uses Rust edition 2024 and declares
Rust 1.85.0 as its minimum supported Rust version (MSRV) in `Cargo.toml`.
Validate the library on the MSRV and current stable Rust. Update toolchain
versions in their configuration files and run the associated checks.

CI tests the minimal feature set and `linalg` on each target with the MSRV,
the pinned development toolchain, and current stable Rust.

| Target | GitHub Actions runner |
| --- | --- |
| `x86_64-unknown-linux-gnu` | `ubuntu-24.04` |
| `aarch64-apple-darwin` | `macos-15` |
| `x86_64-apple-darwin` | `macos-15-intel` |
| `x86_64-pc-windows-msvc` | `windows-2022` |

Separate jobs run rustfmt, Clippy for both feature configurations, rustdoc,
and mdBook with the pinned development toolchain. As public APIs are
implemented, add unit, integration, compile-fail, and documentation tests
for their configurations. Provide reproducible algorithm benchmarks under
the [benchmarking policy](benchmarking.md).

Development dependencies and tools are allowed without becoming library
runtime dependencies. Select versions that let the intended MSRV checks run;
document the scope of any checks that require a newer development toolchain.

## Local checks

Run these commands from the repository root with the pinned development toolchain
and mdBook 0.5.4.

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets --no-default-features -- -D warnings
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --no-default-features
cargo test --locked --features linalg
python3 scripts/generate-reference-fixtures.py --check
cargo bench --locked --no-default-features --bench containers -- --test
cargo bench --locked --features linalg --bench containers -- --test
cargo doc --locked --no-deps --all-features
python3 scripts/check-docs.py
mdbook build docs
```

## Compatibility and releases

Preserve public source and documented behavioral compatibility within `0.1.x`.
Breaking changes require the next minor series, starting with `0.2.0`, a
changelog entry, and migration instructions. Compatibility includes public
types and paths, feature availability, expected failures, ownership and
mutation behavior, and documented numerical and resource guarantees.
[Cargo compatibility guidance](https://doc.rust-lang.org/cargo/reference/semver.html)

`#[non_exhaustive]` permits future error variants with downstream wildcard
matching. It does not by itself make changes to existing variant fields or
promised behavior compatible.

Floating-point implementation changes may alter result bits while satisfying
the same numerical contract. Reassess the error evidence and performance
measurements when an algorithm or accumulation order changes. A stronger
operation-specific reproducibility guarantee, if introduced, becomes part
of compatibility.

For a release, verify the agreed scope, required checks, documentation,
changelog, compatibility impact, and resolution of release-blocking decisions.
Record benchmark conditions so later releases can make meaningful comparisons.
