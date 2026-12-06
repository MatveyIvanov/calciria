# Documentation

## Version scope and project tracking

API documentation describes the behavior of the documented library version.
Versioned specifications state their scope explicitly. Distinguish a specified
contract from an implemented API; implementation status must remain accurate.

Keep implementation stages, task identifiers, dependencies, and progress
checklists in the issue tracker. API contracts and guides describe behavior
without referring readers to unfinished tasks. Project issue and pull-request
links belong in the changelog when they provide useful change history.

A release roadmap lists planned features and fixes, with brief descriptions.
It contains no task links, dependency graph, or implementation checklist.

## API reference

Generate the API reference from source with rustdoc. Write `///` comments for items and `//!` comments for the crate and modules. Use CommonMark Markdown, intra-doc links for public items, and fenced Rust examples. Run `cargo doc --locked --no-deps --all-features` from the repository root to build the complete local reference. Add `--open` to preview it. [The rustdoc book](https://doc.rust-lang.org/rustdoc/how-to-write-documentation.html), [Cargo doc](https://doc.rust-lang.org/cargo/commands/cargo-doc.html)

Give each public type and method a summary that makes sense in search results. Document the following where it applies to the contract.

- Describe invariants, valid inputs, shape requirements, and the meaning of the result.
- Describe expected errors in **Errors** and panic conditions in **Panics** where applicable. Explain what happens to inputs and outputs on success and failure.
- Describe mutation, ownership transfer, and allocation when callers need them for correctness or resource use. Distinguish logical traversal from storage guarantees.
- For algorithms, identify mathematical assumptions and sources, complexity, and accuracy limits. State how exceptional floating-point values and detected failures affect the result where applicable.

Omit sections that add no information. Link to the public types and methods referenced by the contract. Keep behavioral guarantees beside the item. When the manual discusses a guarantee, link to that item and give enough context for the reader to follow the example. [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/checklist.html)

## Feature availability and examples

Document required feature flags in the crate-level feature list and at gated modules or public entry points. The default feature set is empty. The planned v0.1 configuration makes owning matrix and vector construction, access, and structural validation available in every build. Numerical linear algebra, including LU, will require `linalg`. Every example that uses gated behavior must identify the required feature.

Use executable doctests for the main public scenarios and run them in CI with the matching features. Test prohibited usages with focused `compile_fail` examples, such as a call to a method that the type deliberately does not expose. Include a compiling counterpart, and verify that the failing snippet is otherwise valid and fails for the intended reason. Cover numerical behavior and error paths with regular tests. [Documentation tests](https://doc.rust-lang.org/rustdoc/write-documentation/documentation-tests.html), [Testing guide](testing.md)

## Manual and mathematical notation

Build the manual with mdBook 0.5.4. The source is in `docs/src`. Use the manual for learning paths, mathematical derivations, numerical limitations, architecture, decisions, and engineering rules. Write in English throughout, as in the API reference.

From the repository root, run `mdbook build docs` to build the manual into
`docs/book` or `mdbook serve docs --open` to preview it. Run
`python3 scripts/check-docs.py` to check local documentation links.

Keep short expressions such as `P * A = L * U` in rustdoc prose. Use mdBook with MathJax for typeset equations. In `book.toml`, enable `mathjax-support = true` under `[output.html]`. In Markdown, use `\\( ... \\)` for inline math and `\\[ ... \\]` for display math. Define symbols where first used and link to the public API when moving from a derivation to a concrete operation. [mdBook MathJax support](https://rust-lang.github.io/mdBook/format/mathjax.html)
