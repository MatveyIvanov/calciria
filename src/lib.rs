//! Modular numerical computing for Rust.
//!
//! Use [`Matrix`] and [`Vector`] to own and access elements of any type.
//!
//! # Features
//!
//! [`Matrix`], [`Vector`], and their structural errors are available in every
//! build. The optional `linalg` feature enables `f64` zero and identity
//! initialization, owned transpose, approximate comparison, arithmetic, vector
//! dot products, Euclidean norms, and matrix products with explicit algorithm
//! selection, owned LU factorization with typed pivot states, and the
//! linear-algebra module.
//!
//! The [design manual](https://github.com/MatveyIvanov/calciria/blob/main/docs/src/overview.md)
//! defines the planned scope, architecture, and numerical contracts.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(feature = "linalg"),
    doc = r"
Without `linalg`, numerical initializers, transpose, approximate comparison,
arithmetic, dot products, Euclidean norms, matrix products, and LU are unavailable.
Enable the feature to use the examples in the linear-algebra API reference.

```compile_fail,E0599
use calciria::Vector;
let vector = Vector::<f64>::zeros(3);
```

```compile_fail,E0599
use calciria::Matrix;
let matrix = Matrix::<f64>::zeros(2, 3);
```

```compile_fail,E0599
use calciria::Matrix;
let matrix = Matrix::<f64>::identity(2);
```

```compile_fail,E0599
use calciria::Matrix;
let matrix = Matrix::from_vec(1, 2, vec![3.0_f64, 7.0]).unwrap();
let output = matrix.transpose();
```

```compile_fail,E0432
use calciria::ComparisonTolerance;
```

```compile_fail,E0599
use calciria::Matrix;
let matrix = Matrix::from_vec(1, 1, vec![1.0_f64]).unwrap();
let compare = Matrix::<f64>::approx_eq;
```

```compile_fail,E0599
use calciria::Vector;
let compare = Vector::<f64>::approx_eq;
```
```compile_fail,E0599
use calciria::Matrix;
let _ = Matrix::<f64>::add;
```

```compile_fail,E0599
use calciria::Matrix;
let _ = Matrix::<f64>::sub;
```

```compile_fail,E0599
use calciria::Matrix;
let _ = Matrix::<f64>::scale;
```

```compile_fail,E0599
use calciria::Vector;
let _ = Vector::<f64>::add;
```

```compile_fail,E0599
use calciria::Vector;
let _ = Vector::<f64>::sub;
```

```compile_fail,E0599
use calciria::Vector;
let _ = Vector::<f64>::scale;
```

```compile_fail,E0599
use calciria::Vector;
let _ = Vector::<f64>::dot;
```

```compile_fail,E0599
use calciria::Vector;
let _ = Vector::<f64>::norm_l2;
```

```compile_fail,E0432
use calciria::error::VectorDotProductError;
```

```compile_fail,E0599
use calciria::Vector;
let _ = Vector::<f64>::dot_using;
```

```compile_fail,E0599
use calciria::Vector;
let _ = Vector::<f64>::norm_l2_using;
```

```compile_fail,E0432
use calciria::DotAccumulation;
```

```compile_fail,E0432
use calciria::NormAlgorithm;
```

```compile_fail,E0599
use calciria::Matrix;
let _ = Matrix::<f64>::matmul;
```

```compile_fail,E0599
use calciria::Matrix;
let _ = Matrix::<f64>::matmul_using;
```

```compile_fail,E0599
use calciria::Matrix;
let _ = Matrix::<f64>::matvec;
```

```compile_fail,E0599
use calciria::Matrix;
let _ = Matrix::<f64>::matvec_using;
```

```compile_fail,E0432
use calciria::error::MatrixProductError;
```

```compile_fail,E0432
use calciria::error::MatrixVectorProductError;
```

```compile_fail,E0599
use calciria::Matrix;
let _ = Matrix::<f64>::lu;
```

```compile_fail,E0599
use calciria::Matrix;
let _ = Matrix::<f64>::lu_allowing_zero_pivots;
```

```compile_fail,E0432
use calciria::{Lu, LuMode, AnyPivots, NonZeroPivots};
```

```compile_fail,E0432
use calciria::error::{LuError, LuConversionError, LuStage};
```

"
)]

#[cfg(feature = "linalg")]
mod buffer;

pub mod error;
mod matrix;
mod vector;

pub use matrix::Matrix;
pub use vector::Vector;

#[cfg(feature = "linalg")]
pub mod linalg;

#[cfg(feature = "linalg")]
mod comparison;
#[cfg(feature = "linalg")]
mod tolerance;
#[cfg(feature = "linalg")]
pub use tolerance::ComparisonTolerance;

#[cfg(feature = "linalg")]
mod reduction;
#[cfg(feature = "linalg")]
mod reduction_options;
#[cfg(feature = "linalg")]
pub use reduction_options::{DotAccumulation, NormAlgorithm};

#[cfg(feature = "linalg")]
mod lu;
#[cfg(feature = "linalg")]
pub use lu::{AnyPivots, Lu, LuMode, NonZeroPivots};
