# Agent instructions

Before changing the project, read the [architecture](docs/src/architecture.md),
[style guide](docs/src/style-guide.md), and
[development workflow](docs/src/development.md).

- For containers and buffer allocation, follow the
  [container API contract](docs/src/container-api.md).
- Before writing or changing tests, read the [testing rules](docs/src/testing.md).
- For numerical work, also read the [numerical contracts](docs/src/numerics.md)
  and [benchmarking rules](docs/src/benchmarking.md).
- Consult the [ADRs](docs/src/adr/index.md) and
  [open decisions](docs/src/open-decisions.md) before introducing public APIs or
  changing contracts. Resolve decisions required by the affected API first.
- Follow the [ADR scope policy](docs/src/adr/index.md#scope): record shared
  architectural decisions; keep routine feature details in contracts and rustdoc.
- Use the [v0.1 implementation plan](docs/src/roadmap-v0.1.md) for task dependencies
  and acceptance criteria.
- Follow TDD for new behavior. Keep the v0.1 scope, feature boundaries, safe-Rust
  policy, and absence of third-party runtime dependencies intact.
- Write code, comments, and documentation in English. Follow the
  [documentation guide](docs/src/documentation.md) and update affected contracts.
- Run the relevant checks in [CONTRIBUTING.md](CONTRIBUTING.md). Report their
  actual outcomes and any checks that could not run.
