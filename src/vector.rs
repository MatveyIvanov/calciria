use std::ops::{Index, IndexMut};

use crate::error::VectorAccessError;
#[cfg(feature = "linalg")]
use crate::{
    ComparisonTolerance, buffer, comparison,
    error::{AllocationError, VectorArithmeticError, VectorComparisonError},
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
        let mut elements = buffer::try_with_capacity(self.elements.len())?;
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
        let mut elements = buffer::try_with_capacity(self.elements.len())?;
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
        let mut elements = buffer::try_with_capacity(len)?;
        elements.resize(len, 0.0);
        Ok(Self { elements })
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
