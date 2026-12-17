use std::ops::{Index, IndexMut};

use crate::error::VectorAccessError;
#[cfg(feature = "linalg")]
use crate::{
    ComparisonTolerance, DotAccumulation, NormAlgorithm, buffer, comparison,
    error::{AllocationError, VectorArithmeticError, VectorComparisonError, VectorDotProductError},
};

/// An owning, fixed-length vector with zero-based indices.
///
/// Elements retain their input order. They can be borrowed or replaced for
/// any element type. When `T: PartialEq`, vectors compare equal if they
/// have the same length and their corresponding elements compare equal.
/// For `f64`, signed zeros compare equal and NaN compares unequal to itself.
///
/// # Examples
///
/// ```
/// use calciria::Vector;
///
/// let mut values = Vector::from_vec(vec![10, 20, 30]);
/// assert_eq!(values.len(), 3);
/// assert!(!values.is_empty());
/// assert_eq!(values[0], 10);
/// values[2] = 40;
/// assert_eq!(*values.get(2)?, 40);
/// # Ok::<(), calciria::error::VectorAccessError>(())
/// ```
///
/// # Panics
///
/// Indexing or assigning through an index panics if it is greater than or
/// equal to the vector length. Use [`get`](Self::get) or
/// [`get_mut`](Self::get_mut) for checked access.
#[derive(Debug, PartialEq)]
pub struct Vector<T = f64> {
    elements: Vec<T>,
}

impl<T> Vector<T> {
    /// Takes ownership of the elements in `data` in their original order.
    ///
    /// The length is `data.len()`, including zero. The constructor reuses the
    /// existing storage without allocating a new buffer or cloning elements.
    pub fn from_vec(data: Vec<T>) -> Self {
        Self { elements: data }
    }

    /// Returns the number of elements.
    pub fn len(&self) -> usize {
        self.elements.len()
    }

    /// Returns whether the vector has zero elements.
    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }

    /// Borrows the element at the given zero-based index.
    ///
    /// # Errors
    ///
    /// Returns [`VectorAccessError::OutOfBounds`] if `index` is greater than or
    /// equal to the vector length.
    ///
    /// # Examples
    ///
    /// Use the reference while the vector is still in scope.
    ///
    /// ```
    /// use calciria::Vector;
    ///
    /// fn main() {
    ///     let values = Vector::from_vec(vec![10]);
    ///     let element = values.get(0).unwrap();
    ///     assert_eq!(*element, 10);
    /// }
    /// ```
    ///
    /// The element reference cannot outlive the vector.
    ///
    /// ```compile_fail,E0597
    /// use calciria::Vector;
    ///
    /// fn main() {
    ///     let element = {
    ///         let values = Vector::from_vec(vec![10]);
    ///         values.get(0).unwrap()
    ///     };
    ///     assert_eq!(*element, 10);
    /// }
    /// ```
    pub fn get(&self, index: usize) -> Result<&T, VectorAccessError> {
        self.elements
            .get(index)
            .ok_or(VectorAccessError::OutOfBounds {
                index,
                len: self.len(),
            })
    }

    /// Mutably borrows the element at the given zero-based index.
    ///
    /// The borrow permits changing or replacing that element while preserving
    /// the length of the vector.
    ///
    /// # Errors
    ///
    /// Returns [`VectorAccessError::OutOfBounds`] if `index` is greater than or
    /// equal to the vector length. An invalid index leaves all elements intact.
    ///
    /// # Examples
    ///
    /// A shared borrow can be followed by a mutable borrow after its last use.
    ///
    /// ```
    /// use calciria::Vector;
    ///
    /// fn main() {
    ///     let mut values = Vector::from_vec(vec![10]);
    ///     let element = values.get(0).unwrap();
    ///     assert_eq!(*element, 10);
    ///     *values.get_mut(0).unwrap() = 20;
    /// }
    /// ```
    ///
    /// Using a shared reference after taking a mutable borrow is a conflict.
    ///
    /// ```compile_fail,E0502
    /// use calciria::Vector;
    ///
    /// fn main() {
    ///     let mut values = Vector::from_vec(vec![10]);
    ///     let element = values.get(0).unwrap();
    ///     *values.get_mut(0).unwrap() = 20;
    ///     assert_eq!(*element, 10);
    /// }
    /// ```
    ///
    /// Take mutable borrows one at a time, even for different indices.
    ///
    /// ```
    /// use calciria::Vector;
    ///
    /// fn main() {
    ///     let mut values = Vector::from_vec(vec![10, 20]);
    ///     let first = values.get_mut(0).unwrap();
    ///     *first = 30;
    ///     let second = values.get_mut(1).unwrap();
    ///     *second = 40;
    /// }
    /// ```
    ///
    /// Overlapping mutable borrows of the vector are rejected.
    ///
    /// ```compile_fail,E0499
    /// use calciria::Vector;
    ///
    /// fn main() {
    ///     let mut values = Vector::from_vec(vec![10, 20]);
    ///     let first = values.get_mut(0).unwrap();
    ///     let second = values.get_mut(1).unwrap();
    ///     *first = 30;
    ///     *second = 40;
    /// }
    /// ```
    pub fn get_mut(&mut self, index: usize) -> Result<&mut T, VectorAccessError> {
        let len = self.len();
        self.elements
            .get_mut(index)
            .ok_or(VectorAccessError::OutOfBounds { index, len })
    }
}

#[cfg(feature = "linalg")]
impl Vector<f64> {
    /// Computes the dot product in logical index order without allocating storage.
    ///
    /// Uses [`dot_using`](Self::dot_using) with the default
    /// [`DotAccumulation::Compensated`] algorithm.
    ///
    /// Requires `linalg`. Lengths are checked before reading elements. Each product
    /// is an ordinary, separately rounded `f64` multiplication. Products are summed
    /// with Neumaier compensation using a main sum and a correction.
    ///
    /// If a product, main sum, or correction becomes non-finite, the correction is
    /// discarded permanently. Remaining products use ordinary left-to-right addition
    /// starting from the current main sum. Otherwise the result is the ordinary
    /// `f64` addition of the final main sum and correction, which can overflow.
    ///
    /// Empty vectors return positive zero. NaN propagates, including `infinity * 0`.
    /// Without invalid arithmetic, same-sign infinite contributions remain infinite;
    /// adding opposite infinities gives NaN.
    /// Product rounding and underflow are not repaired. Overflow can lose a finite
    /// mathematical result: `[1e308, 1e308, -1e308]` dotted with ones gives infinity.
    /// There is no universal correct-rounding or small relative-error guarantee
    /// under cancellation. NaN payloads and signs are not guaranteed.
    ///
    /// Takes O(len) time and O(1) additional memory. Both inputs remain unchanged
    /// on success and error.
    ///
    /// # Errors
    ///
    /// Returns [`VectorDotProductError::LengthMismatch`] when lengths differ.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::Vector;
    ///
    /// let values = Vector::from_vec(vec![1.0e16, 1.0, -1.0e16]);
    /// let ones = Vector::from_vec(vec![1.0, 1.0, 1.0]);
    /// assert_eq!(values.dot(&ones)?, 1.0);
    /// # Ok::<(), calciria::error::VectorDotProductError>(())
    /// ```
    ///
    /// Dot product is available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::Vector;
    /// let values = Vector::from_vec(vec![1_i32, 2, 3]);
    /// let result = values.dot(&values);
    /// ```
    pub fn dot(&self, other: &Self) -> Result<f64, VectorDotProductError> {
        self.dot_using(other, DotAccumulation::default())
    }

    /// Computes the dot product with an explicit accumulation algorithm.
    ///
    /// Requires `linalg`. Both algorithms validate lengths before reading elements,
    /// preserve the inputs, allocate no storage, and take O(len) time and O(1)
    /// additional memory. Products are separately rounded `f64` multiplications.
    ///
    /// [`DotAccumulation::Compensated`] uses the Neumaier accumulation and permanent
    /// fallback described by [`dot`](Self::dot).
    /// [`DotAccumulation::Uncompensated`] sums products without a correction. Its
    /// reduction grouping is an implementation detail; neither left-to-right
    /// accumulation nor bitwise agreement with another implementation is promised.
    /// Strong cancellation can make relative error large. Product and intermediate
    /// overflow or underflow remain possible in either algorithm.
    ///
    /// Empty vectors return positive zero. NaN products propagate, including
    /// `infinity * 0`; opposing infinite contributions produce NaN. Without invalid
    /// arithmetic, infinite contributions of one sign retain that infinity.
    /// NaN payloads and signs are unspecified.
    ///
    /// # Errors
    ///
    /// Returns [`VectorDotProductError::LengthMismatch`] when lengths differ,
    /// before selecting the numerical algorithm.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::{DotAccumulation, Vector};
    ///
    /// let left = Vector::from_vec(vec![1.0, 2.0, 3.0]);
    /// let right = Vector::from_vec(vec![4.0, -5.0, 6.0]);
    /// assert_eq!(left.dot_using(&right, DotAccumulation::Uncompensated)?, 12.0);
    /// assert_eq!(left.dot_using(&right, DotAccumulation::Compensated)?, 12.0);
    /// # Ok::<(), calciria::error::VectorDotProductError>(())
    /// ```
    ///
    /// Only `f64` vectors provide numerical reductions.
    ///
    /// ```compile_fail,E0599
    /// use calciria::{DotAccumulation, Vector};
    /// let values = Vector::from_vec(vec![1_i32, 2, 3]);
    /// let result = values.dot_using(&values, DotAccumulation::Compensated);
    /// ```
    ///
    /// A norm algorithm cannot select dot-product accumulation.
    ///
    /// ```compile_fail,E0308
    /// use calciria::{NormAlgorithm, Vector};
    /// let values = Vector::from_vec(vec![1.0_f64, 2.0]);
    /// let result = values.dot_using(&values, NormAlgorithm::Scaled);
    /// ```
    pub fn dot_using(
        &self,
        other: &Self,
        accumulation: DotAccumulation,
    ) -> Result<f64, VectorDotProductError> {
        if self.len() != other.len() {
            return Err(VectorDotProductError::LengthMismatch {
                left_len: self.len(),
                right_len: other.len(),
            });
        }
        Ok(match accumulation {
            DotAccumulation::Compensated => {
                let mut accumulator = DotAccumulator::Compensated {
                    sum: 0.0,
                    correction: 0.0,
                };
                for (&left, &right) in self.elements.iter().zip(&other.elements) {
                    let product = left * right;
                    accumulator.add(product);
                }
                accumulator.finish()
            }
            DotAccumulation::Uncompensated => uncompensated_dot(&self.elements, &other.elements),
        })
    }

    /// Computes the Euclidean norm with a one-pass running scale and sum of squares.
    ///
    /// Uses [`norm_l2_using`](Self::norm_l2_using) with the default
    /// [`NormAlgorithm::Scaled`] algorithm.
    ///
    /// Requires `linalg`. The algorithm squares ratios of finite magnitudes to a
    /// running scale, avoiding direct squaring of the original elements. The final
    /// result is `scale * sumsq.sqrt()` using ordinary `f64` arithmetic and square
    /// root. It takes O(len) time and O(1) additional memory, allocates no storage,
    /// and preserves the input.
    ///
    /// Empty and all-zero inputs return positive zero. Finite component signs do
    /// not affect the result. Any NaN takes priority over all infinities regardless
    /// of position; otherwise any signed infinity produces positive infinity.
    /// The algorithm never divides infinity by infinity. NaN payloads and signs
    /// are not guaranteed.
    ///
    /// Scaling avoids unnecessary overflow and underflow for inputs such as
    /// `[1e308, 1e308]` and `[1e-300, 1e-300]`. A norm beyond the `f64` range may
    /// still be infinite. Small contributions can disappear through ratio underflow
    /// or rounding, and accumulated rounding remains possible. The result is not
    /// guaranteed to be correctly rounded for every input.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::Vector;
    ///
    /// let values = Vector::from_vec(vec![-3.0, 4.0]);
    /// assert_eq!(values.norm_l2(), 5.0);
    /// ```
    ///
    /// Euclidean norm is available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::Vector;
    /// let values = Vector::from_vec(vec![3_i32, 4]);
    /// let result = values.norm_l2();
    /// ```
    pub fn norm_l2(&self) -> f64 {
        self.norm_l2_using(NormAlgorithm::default())
    }

    /// Computes the Euclidean norm with an explicit algorithm.
    ///
    /// Requires `linalg`. Both algorithms preserve the input, allocate no storage,
    /// and take O(len) time and O(1) additional memory.
    /// [`NormAlgorithm::Scaled`] uses the running-scale algorithm described by
    /// [`norm_l2`](Self::norm_l2). [`NormAlgorithm::Unscaled`] takes the square root
    /// of an uncompensated sum of separately rounded `value * value` products.
    /// Its reduction grouping is an implementation detail.
    ///
    /// Unscaled squares may overflow or underflow even when the mathematical norm
    /// is finite and nonzero: `[1e308]` gives infinity and `[1e-300]` gives zero.
    /// Neither algorithm guarantees universally correct rounding.
    ///
    /// Empty and all-zero inputs return positive zero. Finite component signs do
    /// not affect the result. Any NaN takes priority over all infinities regardless
    /// of position; otherwise any signed infinity produces positive infinity.
    /// NaN payloads and signs are unspecified.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::{NormAlgorithm, Vector};
    ///
    /// let values = Vector::from_vec(vec![-3.0, 4.0]);
    /// assert_eq!(values.norm_l2_using(NormAlgorithm::Unscaled), 5.0);
    /// assert_eq!(values.norm_l2_using(NormAlgorithm::Scaled), 5.0);
    /// ```
    ///
    /// Only `f64` vectors provide numerical reductions.
    ///
    /// ```compile_fail,E0599
    /// use calciria::{NormAlgorithm, Vector};
    /// let values = Vector::from_vec(vec![3_i32, 4]);
    /// let result = values.norm_l2_using(NormAlgorithm::Scaled);
    /// ```
    ///
    /// Dot-product accumulation cannot select a norm algorithm.
    ///
    /// ```compile_fail,E0308
    /// use calciria::{DotAccumulation, Vector};
    /// let values = Vector::from_vec(vec![3.0_f64, 4.0]);
    /// let result = values.norm_l2_using(DotAccumulation::Compensated);
    /// ```
    pub fn norm_l2_using(&self, algorithm: NormAlgorithm) -> f64 {
        match algorithm {
            NormAlgorithm::Scaled => self.scaled_norm_l2(),
            NormAlgorithm::Unscaled => uncompensated_dot(&self.elements, &self.elements).sqrt(),
        }
    }

    fn scaled_norm_l2(&self) -> f64 {
        let mut scale = 0.0;
        let mut sumsq: f64 = 1.0;
        let mut has_infinity = false;
        for &value in &self.elements {
            if value.is_nan() {
                return f64::NAN;
            }
            if value.is_infinite() {
                // Continue scanning so a later NaN retains priority over infinity.
                has_infinity = true;
                continue;
            }
            let magnitude = value.abs();
            if magnitude > scale {
                let ratio = scale / magnitude;
                sumsq = 1.0 + sumsq * (ratio * ratio);
                scale = magnitude;
            } else if magnitude != 0.0 {
                let ratio = magnitude / scale;
                sumsq += ratio * ratio;
            }
        }
        if has_infinity {
            f64::INFINITY
        } else {
            scale * sumsq.sqrt()
        }
    }

    /// Adds corresponding elements into a new owned result.
    ///
    /// Requires `linalg`. The result retains the input length. Inputs remain
    /// unchanged on success and error. Each output uses ordinary `f64` arithmetic:
    /// NaN and infinity are accepted, overflow may produce infinity, and signed
    /// zeros follow the scalar operation. NaN payloads and signs are not guaranteed.
    ///
    /// Takes O(len) time and new element storage. Empty results take
    /// constant time and need no element-storage allocation.
    ///
    /// # Errors
    ///
    /// Returns [`VectorArithmeticError::LengthMismatch`] when input lengths differ,
    /// before allocating output storage. Allocation failures return
    /// [`VectorArithmeticError::Allocation`].
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::Vector;
    ///
    /// let left = Vector::from_vec(vec![1.0, 3.0]);
    /// let right = Vector::from_vec(vec![2.0, 1.0]);
    /// let output = left.add(&right)?;
    /// assert_eq!(output, Vector::from_vec(vec![3.0, 4.0]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// This operation is available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::Vector;
    /// let value = Vector::from_vec(vec![1_i32]);
    /// let output = value.add(&value);
    /// ```
    pub fn add(&self, other: &Self) -> Result<Self, VectorArithmeticError> {
        self.zip_map(other, |left, right| left + right)
    }

    /// Subtracts corresponding elements of `other` from `self` into a new owned result.
    ///
    /// Requires `linalg`. The result retains the input length. Inputs remain
    /// unchanged on success and error. Each output uses ordinary `f64` arithmetic:
    /// NaN and infinity are accepted, overflow may produce infinity, and signed
    /// zeros follow the scalar operation. NaN payloads and signs are not guaranteed.
    ///
    /// Takes O(len) time and new element storage. Empty results take
    /// constant time and need no element-storage allocation.
    ///
    /// # Errors
    ///
    /// Returns [`VectorArithmeticError::LengthMismatch`] when input lengths differ,
    /// before allocating output storage. Allocation failures return
    /// [`VectorArithmeticError::Allocation`].
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::Vector;
    ///
    /// let left = Vector::from_vec(vec![1.0, 3.0]);
    /// let right = Vector::from_vec(vec![2.0, 1.0]);
    /// let output = left.sub(&right)?;
    /// assert_eq!(output, Vector::from_vec(vec![-1.0, 2.0]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// This operation is available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::Vector;
    /// let value = Vector::from_vec(vec![1_i32]);
    /// let output = value.sub(&value);
    /// ```
    pub fn sub(&self, other: &Self) -> Result<Self, VectorArithmeticError> {
        self.zip_map(other, |left, right| left - right)
    }

    /// Multiplies every element by `scalar` into a new owned result.
    ///
    /// Requires `linalg`. The result retains the input length. Inputs remain
    /// unchanged on success and error. Each output uses ordinary `f64` arithmetic:
    /// NaN and infinity are accepted, overflow may produce infinity, and signed
    /// zeros follow the scalar operation. NaN payloads and signs are not guaranteed.
    ///
    /// Takes O(len) time and new element storage. Empty results take
    /// constant time and need no element-storage allocation.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] if creating the result buffer fails under
    /// the fallible allocation contract.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::Vector;
    ///
    /// let left = Vector::from_vec(vec![1.0, 3.0]);
    /// let output = left.scale(2.0)?;
    /// assert_eq!(output, Vector::from_vec(vec![2.0, 6.0]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// This operation is available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::Vector;
    /// let value = Vector::from_vec(vec![1_i32]);
    /// let output = value.scale(2.0);
    /// ```
    pub fn scale(&self, scalar: f64) -> Result<Self, AllocationError> {
        let mut elements = buffer::with_capacity(self.elements.len())?;
        elements.extend(self.elements.iter().map(|&value| value * scalar));
        Ok(Self { elements })
    }

    fn zip_map(
        &self,
        other: &Self,
        operation: impl Fn(f64, f64) -> f64,
    ) -> Result<Self, VectorArithmeticError> {
        if self.len() != other.len() {
            return Err(VectorArithmeticError::LengthMismatch {
                left_len: self.len(),
                right_len: other.len(),
            });
        }
        let mut elements = buffer::with_capacity(self.elements.len())?;
        elements.extend(
            self.elements
                .iter()
                .zip(&other.elements)
                .map(|(&left, &right)| operation(left, right)),
        );
        Ok(Self { elements })
    }

    /// Compares corresponding elements using explicit absolute and relative tolerances.
    ///
    /// Requires `linalg`. Every pair must satisfy the scalar rules documented on
    /// [`ComparisonTolerance`]. NaN is never close; infinities are close only when
    /// equal. Equal-shaped empty containers are close. Exact `PartialEq` is unchanged.
    ///
    /// Borrows both inputs without changing or allocating storage. Takes O(len)
    /// time in the worst case and O(1) extra space, stopping at the first pair
    /// that is not close. Approximate equality is symmetric but is not transitive.
    ///
    /// # Errors
    ///
    /// Returns [`VectorComparisonError::LengthMismatch`] if lengths differ, before examining elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::{ComparisonTolerance, Vector};
    ///
    /// let left = Vector::from_vec(vec![1.0, 2.0]);
    /// let right = Vector::from_vec(vec![1.001, 2.002]);
    /// let tolerance = ComparisonTolerance::new(0.0, 0.01)?;
    /// assert!(left.approx_eq(&right, tolerance)?);
    /// assert_ne!(left, right);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// Approximate comparison is available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::{ComparisonTolerance, Vector};
    /// let tolerance = ComparisonTolerance::new(0.0, 0.01).unwrap();
    /// let value = Vector::from_vec(vec![1_i32]);
    /// let result = value.approx_eq(&value, tolerance);
    /// ```
    pub fn approx_eq(
        &self,
        other: &Self,
        tolerance: ComparisonTolerance,
    ) -> Result<bool, VectorComparisonError> {
        if self.len() != other.len() {
            return Err(VectorComparisonError::LengthMismatch {
                left_len: self.len(),
                right_len: other.len(),
            });
        }
        Ok(self
            .elements
            .iter()
            .zip(&other.elements)
            .all(|(&left, &right)| comparison::scalar_eq(left, right, tolerance)))
    }

    /// Creates a vector of `len` positive zeros (`0.0`).
    ///
    /// Requires `linalg`. Initialization takes O(len) time and element storage.
    /// Length zero creates an empty vector without allocating element storage.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`](crate::error::AllocationError) if the buffer
    /// layout is too large or fallible reservation reports a failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::Vector;
    ///
    /// let mut vector = Vector::zeros(3)?;
    /// vector[1] = 5.0;
    /// assert_eq!(vector, Vector::from_vec(vec![0.0, 5.0, 0.0]));
    /// # Ok::<(), calciria::error::AllocationError>(())
    /// ```
    ///
    /// Numerical initialization is available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::Vector;
    ///
    /// let vector = Vector::<i32>::zeros(3);
    /// ```
    pub fn zeros(len: usize) -> Result<Self, AllocationError> {
        let mut elements = buffer::with_capacity(len)?;
        elements.resize(len, 0.0);
        Ok(Self { elements })
    }
}

#[cfg(feature = "linalg")]
fn uncompensated_dot(left: &[f64], right: &[f64]) -> f64 {
    debug_assert_eq!(left.len(), right.len());
    let mut left_chunks = left.chunks_exact(8);
    let mut right_chunks = right.chunks_exact(8);
    let mut sums = [0.0; 8];
    for (left, right) in left_chunks.by_ref().zip(right_chunks.by_ref()) {
        for lane in 0..8 {
            let product = left[lane] * right[lane];
            sums[lane] += product;
        }
    }
    let mut sum =
        ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
    for (&left, &right) in left_chunks.remainder().iter().zip(right_chunks.remainder()) {
        let product = left * right;
        sum += product;
    }
    sum
}

#[cfg(feature = "linalg")]
enum DotAccumulator {
    Compensated { sum: f64, correction: f64 },
    Plain { sum: f64 },
}

#[cfg(feature = "linalg")]
impl DotAccumulator {
    fn add(&mut self, product: f64) {
        match *self {
            Self::Compensated { sum, correction } => {
                let next_sum = sum + product;
                if !product.is_finite() || !next_sum.is_finite() {
                    // Compensation with infinities can manufacture a spurious NaN.
                    *self = Self::Plain { sum: next_sum };
                    return;
                }
                let adjustment = if sum.abs() >= product.abs() {
                    (sum - next_sum) + product
                } else {
                    (product - next_sum) + sum
                };
                let next_correction = correction + adjustment;
                *self = if next_correction.is_finite() {
                    Self::Compensated {
                        sum: next_sum,
                        correction: next_correction,
                    }
                } else {
                    Self::Plain { sum: next_sum }
                };
            }
            Self::Plain { ref mut sum } => *sum += product,
        }
    }

    fn finish(self) -> f64 {
        match self {
            Self::Compensated { sum, correction } => sum + correction,
            Self::Plain { sum } => sum,
        }
    }
}

impl<T> Index<usize> for Vector<T> {
    type Output = T;

    /// Borrows the element at the given zero-based index.
    ///
    /// # Panics
    ///
    /// Panics if `index` is greater than or equal to the vector length.
    fn index(&self, index: usize) -> &Self::Output {
        &self.elements[index]
    }
}

impl<T> IndexMut<usize> for Vector<T> {
    /// Mutably borrows the element at the given zero-based index.
    ///
    /// # Panics
    ///
    /// Panics if `index` is greater than or equal to the vector length. A
    /// failed bounds check preserves all elements.
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.elements[index]
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::ptr;

    use super::{Vector, VectorAccessError};

    #[test]
    fn construction_reuses_storage_and_preserves_input_order() {
        let mut data = Vec::with_capacity(8);
        data.extend([12, 24, 36]);
        let original_start = data.as_ptr();

        let vector = Vector::from_vec(data);
        assert!(ptr::eq(original_start, &vector.elements[0]));
        assert_eq!(vector.elements, [12, 24, 36]);
    }

    #[test]
    fn dimension_queries_cover_empty_and_nonempty_vectors() {
        let empty = Vector::<f64> {
            elements: Vec::new(),
        };
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());

        let populated = Vector {
            elements: vec![10, 20],
        };
        assert_eq!(populated.len(), 2);
        assert!(!populated.is_empty());
    }

    #[test]
    fn zero_sized_elements_keep_their_logical_length() {
        let mut vector = Vector::from_vec(vec![(); 3]);
        assert_eq!(vector.len(), 3);
        assert!(vector.get(2).is_ok());
        assert!(vector.get_mut(2).is_ok());
        assert!(matches!(
            vector.get(3),
            Err(VectorAccessError::OutOfBounds { index: 3, len: 3 })
        ));
    }

    #[test]
    fn checked_access_borrows_and_replaces_nonclone_elements() {
        struct Entry(&'static str);

        let mut vector = Vector {
            elements: vec![Entry("first"), Entry("last")],
        };
        assert_eq!(vector.get(0).unwrap().0, "first");
        assert_eq!(vector.get(1).unwrap().0, "last");

        *vector.get_mut(1).unwrap() = Entry("updated");
        assert_eq!(vector.get(0).unwrap().0, "first");
        assert_eq!(vector.get(1).unwrap().0, "updated");
        assert_eq!(vector.len(), 2);
    }

    #[test]
    fn checked_access_reports_out_of_bounds_without_mutating_elements() {
        let mut vector = Vector {
            elements: vec![10, 20],
        };
        for index in [2, usize::MAX] {
            assert!(matches!(
                vector.get(index),
                Err(VectorAccessError::OutOfBounds { index: supplied, len: 2 })
                    if supplied == index
            ));
            assert!(matches!(
                vector.get_mut(index),
                Err(VectorAccessError::OutOfBounds { index: supplied, len: 2 })
                    if supplied == index
            ));
        }
        assert_eq!(vector.elements, [10, 20]);
    }

    #[test]
    fn checked_access_to_empty_vector_reports_zero_length() {
        let mut vector = Vector::<f64> {
            elements: Vec::new(),
        };
        assert!(matches!(
            vector.get(0),
            Err(VectorAccessError::OutOfBounds { index: 0, len: 0 })
        ));
        assert!(matches!(
            vector.get_mut(0),
            Err(VectorAccessError::OutOfBounds { index: 0, len: 0 })
        ));
    }

    #[test]
    fn indexing_preserves_input_order_and_panics_out_of_bounds() {
        let vector = Vector {
            elements: vec![10, 20],
        };
        assert_eq!(vector[0], 10);
        assert_eq!(vector[1], 20);
        assert!(catch_unwind(|| vector[2]).is_err());
    }

    #[test]
    fn indexed_assignment_changes_one_element_and_panics_before_invalid_mutation() {
        let mut vector = Vector {
            elements: vec![10, 20],
        };
        vector[1] = 30;
        assert_eq!(vector.elements, [10, 30]);
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                vector[usize::MAX] = 40;
            }))
            .is_err()
        );
        assert_eq!(vector.elements, [10, 30]);
    }

    #[test]
    fn equality_uses_lengths_and_ordered_elements() {
        #[derive(Debug, PartialEq)]
        struct Entry(&'static str);

        let vector = Vector {
            elements: vec![Entry("a"), Entry("b")],
        };
        let equal = Vector {
            elements: vec![Entry("a"), Entry("b")],
        };
        let reordered = Vector {
            elements: vec![Entry("b"), Entry("a")],
        };
        let shorter = Vector {
            elements: vec![Entry("a")],
        };
        assert_eq!(vector, equal);
        assert_ne!(vector, reordered);
        assert_ne!(vector, shorter);
    }

    #[test]
    fn floating_point_equality_follows_f64() {
        let positive_zero = Vector {
            elements: vec![0.0_f64],
        };
        let negative_zero = Vector {
            elements: vec![-0.0_f64],
        };
        let nan = Vector {
            elements: vec![f64::NAN],
        };

        assert_eq!(positive_zero, negative_zero);
        assert_ne!(nan, nan);
    }
}

#[cfg(all(test, feature = "linalg"))]
mod numerical_tests {
    use super::Vector;
    use crate::error::AllocationError;

    #[test]
    fn zeros_create_positive_zeros_and_preserve_length() {
        for len in [0, 1, 7] {
            let vector = Vector::zeros(len).unwrap();
            assert_eq!(vector.len(), len);
            assert!(vector.elements.iter().all(|value| value.to_bits() == 0));
            if len == 0 {
                assert_eq!(vector.elements.capacity(), 0);
            }
        }
    }

    #[test]
    fn zeros_reject_an_unrepresentable_buffer_before_allocation() {
        let len = (isize::MAX as usize) / size_of::<f64>() + 1;
        assert!(matches!(
            Vector::zeros(len),
            Err(AllocationError::BufferTooLarge { element_count, element_size })
                if element_count == len && element_size == size_of::<f64>()
        ));
    }
}

#[cfg(all(test, feature = "linalg"))]
mod comparison_tests {
    use super::*;

    #[test]
    fn comparison_checks_lengths_before_elements() {
        let tolerance = ComparisonTolerance::new(0.0, 0.0).unwrap();
        let left = Vector::from_vec(vec![f64::NAN]);
        let right = Vector::from_vec(vec![f64::NAN; 2]);
        assert!(matches!(
            left.approx_eq(&right, tolerance),
            Err(VectorComparisonError::LengthMismatch {
                left_len: 1,
                right_len: 2
            })
        ));
    }

    #[test]
    fn comparison_visits_every_pair_and_preserves_inputs() {
        let tolerance = ComparisonTolerance::new(0.125, 0.0).unwrap();
        let left = Vector::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        let mut right = Vector::from_vec(vec![1.125, 2.125, 3.125, 4.125]);
        assert!(left.approx_eq(&right, tolerance).unwrap());
        right.elements[3] = 9.0;
        assert!(!left.approx_eq(&right, tolerance).unwrap());
        assert_eq!(left.elements, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(right.elements, vec![1.125, 2.125, 3.125, 9.0]);
    }
}

#[cfg(all(test, feature = "linalg"))]
mod arithmetic_tests {
    use super::*;

    fn values(elements: Vec<f64>) -> Vector {
        Vector::from_vec(elements)
    }

    fn assert_elements(actual: &Vector, expected: &[f64]) {
        assert_eq!(actual.elements.len(), expected.len());
        for (index, (&actual, &expected)) in actual.elements.iter().zip(expected).enumerate() {
            if expected.is_nan() {
                assert!(actual.is_nan(), "element {index}");
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits(), "element {index}");
            }
        }
    }

    #[test]
    fn arithmetic_maps_each_coordinate_and_preserves_owned_inputs() {
        let left = values(vec![-2.0, 3.0, 4.0, 0.0, 1.5, -0.5]);
        let right = values(vec![5.0, 4.0, -4.0, -1.0, 0.5, 2.0]);
        let mut sum = left.add(&right).unwrap();
        let difference = left.sub(&right).unwrap();
        let scaled = left.scale(2.0).unwrap();
        assert_elements(&sum, &[3.0, 7.0, 0.0, -1.0, 2.0, 1.5]);
        assert_elements(&difference, &[-7.0, -1.0, 8.0, 1.0, 1.0, -2.5]);
        assert_elements(&scaled, &[-4.0, 6.0, 8.0, 0.0, 3.0, -1.0]);
        for output in [&sum, &difference, &scaled] {
            assert_eq!(output.len(), 6);
        }
        sum.elements[0] = 99.0;
        assert_elements(&left, &[-2.0, 3.0, 4.0, 0.0, 1.5, -0.5]);
        assert_elements(&right, &[5.0, 4.0, -4.0, -1.0, 0.5, 2.0]);
        drop(left);
        drop(right);
        assert_eq!(sum.elements[0], 99.0);
        assert_elements(&difference, &[-7.0, -1.0, 8.0, 1.0, 1.0, -2.5]);
    }

    #[test]
    fn add_preserves_scalar_special_value_behavior() {
        let left = values(vec![-0.0, 0.0, f64::INFINITY, f64::MAX, f64::NAN, 1.0]);
        let right = values(vec![-0.0, -0.0, f64::NEG_INFINITY, f64::MAX, 1.0, -1.0]);
        assert_elements(
            &left.add(&right).unwrap(),
            &[-0.0, 0.0, f64::NAN, f64::INFINITY, f64::NAN, 0.0],
        );
    }

    #[test]
    fn sub_preserves_scalar_special_value_behavior() {
        let left = values(vec![-0.0, 0.0, f64::INFINITY, -f64::MAX, f64::NAN, 1.0]);
        let right = values(vec![0.0, -0.0, f64::INFINITY, f64::MAX, 1.0, 1.0]);
        assert_elements(
            &left.sub(&right).unwrap(),
            &[-0.0, 0.0, f64::NAN, f64::NEG_INFINITY, f64::NAN, 0.0],
        );
    }

    #[test]
    fn scale_evaluates_zero_and_nonfinite_scalars_without_shortcuts() {
        let source = values(vec![
            -0.0,
            0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::MAX,
        ]);
        assert_elements(
            &source.scale(-0.0).unwrap(),
            &[0.0, -0.0, f64::NAN, f64::NAN, f64::NAN, -0.0],
        );
        assert_elements(&source.scale(f64::NAN).unwrap(), &[f64::NAN; 6]);
        assert_elements(
            &source.scale(f64::INFINITY).unwrap(),
            &[
                f64::NAN,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                f64::INFINITY,
            ],
        );
        assert_elements(
            &source.scale(2.0).unwrap(),
            &[
                -0.0,
                0.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                f64::INFINITY,
            ],
        );
    }

    #[test]
    fn scale_rounds_subnormal_ties_to_signed_zero() {
        let minimum = f64::from_bits(1);
        let source = values(vec![
            minimum,
            -minimum,
            minimum * 2.0,
            -minimum * 2.0,
            0.0,
            -0.0,
        ]);
        assert_elements(
            &source.scale(0.5).unwrap(),
            &[0.0, -0.0, minimum, -minimum, 0.0, -0.0],
        );
    }

    #[test]
    fn arithmetic_accepts_the_same_container_as_both_operands() {
        let source = values(vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0]);
        assert_elements(
            &source.add(&source).unwrap(),
            &[2.0, -4.0, 6.0, -8.0, 10.0, -12.0],
        );
        assert_elements(&source.sub(&source).unwrap(), &[0.0; 6]);
    }

    #[test]
    fn arithmetic_rejects_different_lengths_before_comparing_values() {
        for (left_len, right_len) in [(0, 1), (1, 0), (2, 3), (3, 2)] {
            let left = Vector::from_vec(vec![f64::NAN; left_len]);
            let right = Vector::from_vec(vec![f64::NAN; right_len]);
            for result in [left.add(&right), left.sub(&right)] {
                assert!(matches!(result, Err(VectorArithmeticError::LengthMismatch {
                    left_len: a, right_len: b,
                }) if (a,b) == (left_len,right_len)));
            }
            assert!(left.elements.iter().all(|value| value.is_nan()));
            assert!(right.elements.iter().all(|value| value.is_nan()));
        }
    }

    #[test]
    fn arithmetic_preserves_empty_vectors() {
        let empty = Vector::from_vec(Vec::new());
        for output in [
            empty.add(&empty).unwrap(),
            empty.sub(&empty).unwrap(),
            empty.scale(f64::NAN).unwrap(),
        ] {
            assert!(output.is_empty());
            assert_eq!(output.elements.capacity(), 0);
        }
    }
}

#[cfg(all(test, feature = "linalg"))]
mod reduction_tests {
    use super::*;

    fn dot(left: &[f64], right: &[f64]) -> f64 {
        Vector::from_vec(left.to_vec())
            .dot(&Vector::from_vec(right.to_vec()))
            .unwrap()
    }

    #[test]
    fn dot_validates_length_before_special_values() {
        for (left_len, right_len) in [(0, 1), (1, 0), (1, 2), (3, 2)] {
            let left = Vector::from_vec(vec![f64::NAN; left_len]);
            let right = Vector::from_vec(vec![f64::INFINITY; right_len]);
            assert!(
                matches!(left.dot(&right), Err(VectorDotProductError::LengthMismatch {
                left_len: actual_left, right_len: actual_right,
            }) if (actual_left, actual_right) == (left_len, right_len))
            );
        }
    }

    #[test]
    fn empty_reductions_return_positive_zero() {
        let empty = Vector::<f64>::from_vec(Vec::new());
        assert_eq!(empty.dot(&empty).unwrap().to_bits(), 0.0_f64.to_bits());
        assert_eq!(empty.norm_l2().to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn dot_recovers_small_terms_across_both_compensation_branches() {
        for (left, expected) in [
            ([1.0e16, 1.0, -1.0e16], 1.0),
            ([1.0, 1.0e16, -1.0e16], 1.0),
            ([-1.0e16, 1.0, 1.0e16], 1.0),
            ([1.0e16, -1.0, -1.0e16], -1.0),
        ] {
            assert_eq!(dot(&left, &[1.0; 3]), expected);
        }
        assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, -5.0, 6.0]), 12.0);
    }

    #[test]
    fn dot_does_not_repair_rounded_or_underflowed_products() {
        let increment = f64::from_bits((1023_u64 - 27) << 52);
        assert_eq!(dot(&[1.0 + increment, -1.0], &[1.0 - increment, 1.0]), 0.0);
        let minimum = f64::from_bits(1);
        assert_eq!(
            dot(&[minimum, minimum], &[0.5, 0.5]).to_bits(),
            0.0_f64.to_bits()
        );
    }

    #[test]
    fn dot_falls_back_when_finite_products_overflow_the_main_sum() {
        assert_eq!(dot(&[1.0e308, 1.0e308, -1.0e308], &[1.0; 3]), f64::INFINITY);
        assert_eq!(
            dot(&[-1.0e308, -1.0e308, 1.0e308], &[1.0; 3]),
            f64::NEG_INFINITY
        );
        assert!(dot(&[1.0e308, 1.0e308, f64::NAN], &[1.0; 3]).is_nan());
        assert!(dot(&[1.0e308, 1.0e308, f64::NEG_INFINITY], &[1.0; 3]).is_nan());
    }

    #[test]
    fn dot_special_products_keep_ieee_behavior_after_fallback() {
        assert_eq!(
            dot(&[f64::INFINITY, f64::INFINITY], &[1.0, 1.0]),
            f64::INFINITY
        );
        assert_eq!(
            dot(&[f64::NEG_INFINITY, f64::NEG_INFINITY], &[1.0, 1.0]),
            f64::NEG_INFINITY
        );
        assert_eq!(dot(&[f64::MAX, 1.0], &[2.0, 1.0]), f64::INFINITY);
        for (left, right) in [
            ([f64::INFINITY, f64::NEG_INFINITY], [1.0, 1.0]),
            ([f64::INFINITY, 1.0], [0.0, 1.0]),
            ([f64::MAX, -f64::MAX], [2.0, 2.0]),
            ([f64::INFINITY, f64::NAN], [1.0, 1.0]),
            ([f64::NAN, f64::INFINITY], [1.0, 1.0]),
        ] {
            assert!(dot(&left, &right).is_nan());
        }
    }

    #[test]
    fn dot_final_sum_and_correction_can_overflow() {
        // Each quarter-ULP term is lost from the main sum but retained in correction.
        let quarter_ulp = f64::from_bits((1023_u64 + 969) << 52);
        assert_eq!(
            dot(&[f64::MAX, quarter_ulp, quarter_ulp], &[1.0; 3]),
            f64::INFINITY
        );
    }

    #[test]
    fn overflowing_correction_permanently_discards_compensation() {
        // Seed the internal state to test correction overflow without a huge vector.
        let sum = f64::from_bits((1023_u64 + 1023) << 52);
        let half_ulp = f64::from_bits((1023_u64 + 970) << 52);
        let mut accumulator = DotAccumulator::Compensated {
            sum,
            correction: f64::MAX,
        };
        accumulator.add(half_ulp);
        assert!(matches!(accumulator, DotAccumulator::Plain { sum: actual } if actual == sum));
        accumulator.add(-sum);
        for product in [1.0e16, 1.0, -1.0e16] {
            accumulator.add(product);
        }
        assert_eq!(accumulator.finish(), 0.0);
    }

    #[test]
    fn norm_handles_zeros_signs_and_exact_power_of_two_scaling() {
        assert_eq!(
            Vector::from_vec(vec![0.0, -0.0]).norm_l2().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(Vector::from_vec(vec![-3.0, 4.0]).norm_l2(), 5.0);
        assert_eq!(Vector::from_vec(vec![4.0, -3.0]).norm_l2(), 5.0);
        for exponent in [-1000, 0, 1000] {
            let scale = f64::from_bits(((1023 + exponent) as u64) << 52);
            let norm = Vector::from_vec(vec![-3.0 * scale, 4.0 * scale]).norm_l2();
            assert_eq!(norm, 5.0 * scale);
        }
    }

    #[test]
    fn norm_avoids_unnecessary_overflow_and_underflow() {
        for scale in [1.0e308, 1.0e-300] {
            let norm = Vector::from_vec(vec![scale, scale]).norm_l2();
            assert!(norm.is_finite() && norm > 0.0);
            // Allow rounding in sqrt, the final product, and normalization of the error.
            let normalized_error = (norm / scale - std::f64::consts::SQRT_2).abs();
            assert!(normalized_error <= 4.0 * f64::EPSILON);
        }
        assert_eq!(
            Vector::from_vec(vec![f64::MAX, f64::MAX]).norm_l2(),
            f64::INFINITY
        );
        let minimum = f64::from_bits(1);
        assert_eq!(Vector::from_vec(vec![-minimum]).norm_l2(), minimum);
    }

    #[test]
    fn norm_nan_takes_priority_over_infinities_in_every_position() {
        for values in [
            vec![f64::NAN, f64::INFINITY, 1.0],
            vec![f64::INFINITY, f64::NAN, 1.0],
            vec![f64::NEG_INFINITY, 1.0, f64::NAN],
        ] {
            assert!(Vector::from_vec(values).norm_l2().is_nan());
        }
        for values in [
            vec![f64::INFINITY],
            vec![f64::NEG_INFINITY, 0.0],
            vec![f64::INFINITY, f64::NEG_INFINITY, 1.0],
        ] {
            assert_eq!(Vector::from_vec(values).norm_l2(), f64::INFINITY);
        }
    }

    #[test]
    fn reductions_preserve_input_bits_on_success_and_error() {
        let bits = [
            0x8000_0000_0000_0000,
            0x7ff8_0000_0000_0042,
            0x7ff0_0000_0000_0000,
        ];
        let values = Vector::from_vec(bits.map(f64::from_bits).to_vec());
        let ones = Vector::from_vec(vec![1.0; 3]);
        assert!(values.dot(&ones).unwrap().is_nan());
        assert!(values.norm_l2().is_nan());
        assert!(values.dot(&Vector::from_vec(vec![])).is_err());
        for (index, expected) in bits.into_iter().enumerate() {
            assert_eq!(values[index].to_bits(), expected);
        }
        assert_eq!(ones, Vector::from_vec(vec![1.0; 3]));
    }
}

#[cfg(all(test, feature = "linalg"))]
mod reduction_selection_tests {
    use super::*;

    #[test]
    fn dot_modes_include_every_chunk_and_tail_element_once() {
        for len in 0..=40 {
            let left = Vector::from_vec((1..=len).map(|value| value as f64).collect());
            let right = Vector::from_vec((1..=len).map(|value| (2 * value) as f64).collect());
            let expected = (len * (len + 1) * (2 * len + 1) / 3) as f64;
            for accumulation in [DotAccumulation::Compensated, DotAccumulation::Uncompensated] {
                assert_eq!(
                    left.dot_using(&right, accumulation).unwrap(),
                    expected,
                    "len {len}, {accumulation:?}"
                );
            }
        }
    }

    #[test]
    fn norm_modes_include_every_chunk_and_tail_element_once() {
        for len in 0..=40 {
            let values = Vector::from_vec(vec![-1.0; len]);
            let expected = (len as f64).sqrt();
            for algorithm in [NormAlgorithm::Scaled, NormAlgorithm::Unscaled] {
                assert_eq!(
                    values.norm_l2_using(algorithm),
                    expected,
                    "len {len}, {algorithm:?}"
                );
            }
        }
    }

    #[test]
    fn every_dot_mode_checks_lengths_before_special_values() {
        for accumulation in [DotAccumulation::Compensated, DotAccumulation::Uncompensated] {
            for (left_len, right_len) in [(0, 1), (1, 0), (7, 8), (8, 7), (15, 16), (16, 15)] {
                let left = Vector::from_vec(vec![f64::NAN; left_len]);
                let right = Vector::from_vec(vec![f64::INFINITY; right_len]);
                assert!(
                    matches!(left.dot_using(&right, accumulation), Err(VectorDotProductError::LengthMismatch {
                    left_len: actual_left, right_len: actual_right,
                }) if (actual_left, actual_right) == (left_len, right_len))
                );
            }
        }
    }

    #[test]
    fn all_modes_return_positive_zero_for_empty_or_all_zero_inputs() {
        for len in [0, 1, 7, 8, 9, 15, 16, 17] {
            let values = Vector::from_vec(vec![-0.0; len]);
            for accumulation in [DotAccumulation::Compensated, DotAccumulation::Uncompensated] {
                assert_eq!(
                    values.dot_using(&values, accumulation).unwrap().to_bits(),
                    0.0_f64.to_bits()
                );
            }
            for algorithm in [NormAlgorithm::Scaled, NormAlgorithm::Unscaled] {
                assert_eq!(values.norm_l2_using(algorithm).to_bits(), 0.0_f64.to_bits());
            }
        }
    }

    #[test]
    fn default_methods_preserve_the_existing_algorithms() {
        let values = Vector::from_vec(vec![1.0e16, 1.0, -1.0e16]);
        let ones = Vector::from_vec(vec![1.0; 3]);
        assert_eq!(values.dot(&ones).unwrap(), 1.0);
        assert_eq!(
            values.dot(&ones).unwrap(),
            values
                .dot_using(&ones, DotAccumulation::Compensated)
                .unwrap()
        );
        for values in [
            vec![3.0, 4.0],
            vec![1.0e308, 1.0e308],
            vec![1.0e-300, 1.0e-300],
        ] {
            let values = Vector::from_vec(values);
            assert_eq!(
                values.norm_l2(),
                values.norm_l2_using(NormAlgorithm::Scaled)
            );
            assert!(values.norm_l2().is_finite() && values.norm_l2() > 0.0);
        }
    }

    #[test]
    fn unscaled_norm_exposes_intermediate_overflow_and_underflow() {
        for len in [1, 7, 8, 9, 16, 17] {
            let mut large = vec![0.0; len];
            large[len - 1] = 1.0e308;
            let mut small = vec![0.0; len];
            small[len - 1] = 1.0e-300;
            let large = Vector::from_vec(large);
            let small = Vector::from_vec(small);
            assert_eq!(large.norm_l2_using(NormAlgorithm::Unscaled), f64::INFINITY);
            assert_eq!(
                small.norm_l2_using(NormAlgorithm::Unscaled).to_bits(),
                0.0_f64.to_bits()
            );
            assert_eq!(large.norm_l2_using(NormAlgorithm::Scaled), 1.0e308);
            assert_eq!(small.norm_l2_using(NormAlgorithm::Scaled), 1.0e-300);
        }
    }

    #[test]
    fn all_lanes_and_tails_propagate_dot_special_values() {
        let ones = Vector::from_vec(vec![1.0; 17]);
        for accumulation in [DotAccumulation::Compensated, DotAccumulation::Uncompensated] {
            for index in 0..17 {
                let mut values = vec![1.0; 17];
                values[index] = f64::INFINITY;
                let mut values = Vector::from_vec(values);
                assert_eq!(
                    values.dot_using(&ones, accumulation).unwrap(),
                    f64::INFINITY
                );
                values[index] = f64::NEG_INFINITY;
                assert_eq!(
                    values.dot_using(&ones, accumulation).unwrap(),
                    f64::NEG_INFINITY
                );
                values[index] = f64::NAN;
                assert!(values.dot_using(&ones, accumulation).unwrap().is_nan());
                values[index] = f64::INFINITY;
                let mut other = Vector::from_vec(vec![1.0; 17]);
                other[index] = 0.0;
                assert!(values.dot_using(&other, accumulation).unwrap().is_nan());
            }
            for opposite in [1, 8, 16] {
                let mut values = vec![1.0; 17];
                values[0] = f64::INFINITY;
                values[opposite] = f64::NEG_INFINITY;
                assert!(
                    Vector::from_vec(values)
                        .dot_using(&ones, accumulation)
                        .unwrap()
                        .is_nan()
                );
            }
        }
    }

    #[test]
    fn every_norm_mode_prioritizes_nan_across_lanes_and_tails() {
        for algorithm in [NormAlgorithm::Scaled, NormAlgorithm::Unscaled] {
            for index in 0..17 {
                let mut values = vec![1.0; 17];
                values[index] = f64::NEG_INFINITY;
                assert_eq!(
                    Vector::from_vec(values.clone()).norm_l2_using(algorithm),
                    f64::INFINITY
                );
                values[(index + 1) % 17] = f64::NAN;
                assert!(Vector::from_vec(values).norm_l2_using(algorithm).is_nan());
            }
        }
    }

    #[test]
    fn every_mode_preserves_input_bits_and_the_other_operand() {
        let bits = [
            0x8000_0000_0000_0000,
            0x7ff8_0000_0000_0042,
            0x7ff0_0000_0000_0000,
        ];
        let values = Vector::from_vec(bits.map(f64::from_bits).to_vec());
        let ones = Vector::from_vec(vec![1.0; 3]);
        for accumulation in [DotAccumulation::Compensated, DotAccumulation::Uncompensated] {
            assert!(values.dot_using(&ones, accumulation).unwrap().is_nan());
            assert!(
                values
                    .dot_using(&Vector::from_vec(vec![]), accumulation)
                    .is_err()
            );
        }
        for algorithm in [NormAlgorithm::Scaled, NormAlgorithm::Unscaled] {
            assert!(values.norm_l2_using(algorithm).is_nan());
        }
        for (index, expected) in bits.into_iter().enumerate() {
            assert_eq!(values[index].to_bits(), expected);
        }
        assert_eq!(ones, Vector::from_vec(vec![1.0; 3]));
    }
}
