# v0.1 roadmap

Version 0.1 targets dense linear algebra and square linear systems with `f64`
computation. The following capabilities are planned for the release.

| Feature | Description |
| --- | --- |
| Owning containers | Generic `Matrix<T = f64>` and `Vector<T = f64>` with runtime dimensions and owned storage |
| Construction and access | Construction from data, dimension queries, checked access, indexing, and explicit element changes |
| Initialization | Zero matrices and vectors and identity matrices for `f64` |
| Matrix operations | Addition, subtraction, scalar multiplication, matrix multiplication, matrix-vector multiplication, and transpose |
| Vector operations | Addition, subtraction, scalar multiplication, dot product, and Euclidean norm |
| Comparison | Exact element-wise equality where supported and separate approximate comparison with explicit tolerances for `f64` |
| Linear systems | Square LU with partial pivoting, typed pivot guarantees, reusable factors, and a one-shot solve with vector right-hand side and result |
| Residual checking | Optional typed solve verification and independent checks of candidates for square or rectangular systems, with explicit componentwise tolerances |
