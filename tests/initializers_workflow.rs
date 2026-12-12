#![cfg(feature = "linalg")]

use calciria::error::{AllocationError, MatrixInitializationError};
use calciria::{Matrix, Vector};

#[path = "fixtures/rectangular_transpose.rs"]
mod rectangular_transpose;

#[test]
fn initialized_containers_support_explicit_element_changes()
-> Result<(), Box<dyn std::error::Error>> {
    let mut vector = Vector::zeros(3)?;
    *vector.get_mut(1)? = 5.0;
    assert_eq!(vector, Vector::from_vec(vec![0.0, 5.0, 0.0]));

    let mut identity = Matrix::identity(2)?;
    identity[(0, 1)] = 7.0;
    assert_eq!(identity, Matrix::from_vec(2, 2, vec![1.0, 7.0, 0.0, 1.0])?);
    assert_eq!(Matrix::zeros(2, 3)?, Matrix::from_vec(2, 3, vec![0.0; 6])?);
    Ok(())
}

#[test]
fn transpose_matches_the_independent_rational_fixture() -> Result<(), Box<dyn std::error::Error>> {
    use rectangular_transpose::{COLS, INPUT, ROWS, TRANSPOSED};
    let source = Matrix::from_vec(ROWS, COLS, INPUT.to_vec())?;
    let transposed = source.transpose()?;
    assert_eq!(
        transposed,
        Matrix::from_vec(COLS, ROWS, TRANSPOSED.to_vec())?
    );
    assert_eq!(transposed.transpose()?, source);
    assert_eq!(source, Matrix::from_vec(ROWS, COLS, INPUT.to_vec())?);
    Ok(())
}

#[test]
fn transposed_output_remains_usable_after_the_source_is_dropped() {
    let mut output = {
        let source = Matrix::from_vec(1, 2, vec![3.0, 7.0]).unwrap();
        source.transpose().unwrap()
    };
    output[(1, 0)] = 9.0;
    assert_eq!(output, Matrix::from_vec(2, 1, vec![3.0, 9.0]).unwrap());
}

#[test]
fn initialization_errors_expose_shape_and_allocation_diagnostics() {
    match Matrix::zeros(usize::MAX, 2).unwrap_err() {
        MatrixInitializationError::SizeOverflow { rows, cols } => {
            assert_eq!((rows, cols), (usize::MAX, 2))
        }
        _ => panic!("expected a shape overflow"),
    }
    match Vector::zeros(usize::MAX).unwrap_err() {
        AllocationError::BufferTooLarge {
            element_count,
            element_size,
        } => {
            assert_eq!(element_count, usize::MAX);
            assert_eq!(element_size, size_of::<f64>());
        }
        _ => panic!("expected an invalid buffer layout"),
    }
}
