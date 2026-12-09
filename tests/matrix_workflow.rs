use calciria::Matrix;
use calciria::error::{MatrixAccessError, MatrixConstructionError};

#[test]
fn rectangular_data_can_be_borrowed_changed_and_replaced() -> Result<(), Box<dyn std::error::Error>>
{
    struct Entry {
        name: String,
    }

    let data = ["a", "b", "c", "d", "e", "f"]
        .into_iter()
        .map(|name| Entry {
            name: String::from(name),
        })
        .collect();
    let mut entries = Matrix::from_vec(2, 3, data)?;
    for (row, col, expected) in [
        (0, 0, "a"),
        (0, 1, "b"),
        (0, 2, "c"),
        (1, 0, "d"),
        (1, 1, "e"),
        (1, 2, "f"),
    ] {
        assert_eq!(entries.get(row, col)?.name, expected);
        assert_eq!(entries[(row, col)].name, expected);
    }
    entries.get_mut(0, 1)?.name.push_str(" updated");
    *entries.get_mut(1, 0)? = Entry {
        name: String::from("replacement"),
    };
    entries[(1, 2)] = Entry {
        name: String::from("indexed replacement"),
    };
    assert_eq!(entries[(0, 1)].name, "b updated");
    assert_eq!(entries[(1, 0)].name, "replacement");
    assert_eq!(entries.get(1, 2)?.name, "indexed replacement");
    assert_eq!((entries.row_count(), entries.column_count()), (2, 3));
    assert!(!entries.is_empty());
    Ok(())
}

#[test]
fn invalid_coordinates_report_the_shape_and_preserve_elements()
-> Result<(), Box<dyn std::error::Error>> {
    let mut matrix = Matrix::from_vec(2, 3, vec![1, 2, 3, 4, 5, 6])?;
    for (row, col) in [(0, 3), (2, 0), (2, 3), (usize::MAX, 1), (1, usize::MAX)] {
        for error in [
            matrix.get(row, col).unwrap_err(),
            matrix.get_mut(row, col).unwrap_err(),
        ] {
            match &error {
                MatrixAccessError::OutOfBounds {
                    row: actual_row,
                    col: actual_col,
                    rows,
                    cols,
                } => {
                    assert_eq!((*actual_row, *actual_col), (row, col));
                    assert_eq!((*rows, *cols), (2, 3));
                }
                other => panic!("unexpected matrix access error: {other}"),
            }
            let error: &dyn std::error::Error = &error;
            assert!(error.source().is_none());
        }
    }
    assert_eq!(matrix, Matrix::from_vec(2, 3, vec![1, 2, 3, 4, 5, 6])?);
    Ok(())
}

#[test]
fn construction_errors_expose_shape_and_count_diagnostics() {
    let error = Matrix::from_vec(2, 3, vec![1, 2, 3, 4]).unwrap_err();
    match &error {
        MatrixConstructionError::ElementCountMismatch {
            rows,
            cols,
            expected,
            actual,
        } => {
            assert_eq!((*rows, *cols, *expected, *actual), (2, 3, 6, 4));
        }
        other => panic!("unexpected matrix construction error: {other}"),
    }
    let error: Box<dyn std::error::Error> = Box::new(error);
    assert!(error.source().is_none());
    assert!(!error.to_string().is_empty());
    assert!(matches!(
        Matrix::<u8>::from_vec(usize::MAX, 2, Vec::new()),
        Err(MatrixConstructionError::SizeOverflow {
            rows: usize::MAX,
            cols: 2
        })
    ));
}

#[test]
fn empty_matrices_retain_both_dimensions() -> Result<(), Box<dyn std::error::Error>> {
    for (rows, cols) in [(0, 0), (0, 3), (3, 0), (0, usize::MAX), (usize::MAX, 0)] {
        let matrix = Matrix::<u8>::from_vec(rows, cols, Vec::new())?;
        assert_eq!((matrix.row_count(), matrix.column_count()), (rows, cols));
        assert!(matrix.is_empty());
        assert!(matches!(
            matrix.get(0, 0),
            Err(MatrixAccessError::OutOfBounds { row: 0, col: 0, rows: actual_rows, cols: actual_cols })
                if (actual_rows, actual_cols) == (rows, cols)
        ));
    }
    let no_rows = Matrix::<u8>::from_vec(0, 3, Vec::new())?;
    let no_columns = Matrix::<u8>::from_vec(3, 0, Vec::new())?;
    let no_axes = Matrix::<u8>::from_vec(0, 0, Vec::new())?;
    assert_ne!(no_rows, no_columns);
    assert_ne!(no_rows, no_axes);
    assert_eq!(no_columns, Matrix::from_vec(3, 0, Vec::new())?);
    Ok(())
}

#[test]
fn equality_uses_shape_and_needs_only_element_equality() -> Result<(), MatrixConstructionError> {
    #[derive(PartialEq)]
    struct Entry(String);

    let data = || vec![Entry(String::from("a")), Entry(String::from("b"))];
    let left = Matrix::from_vec(1, 2, data())?;
    let same = Matrix::from_vec(1, 2, data())?;
    let reshaped = Matrix::from_vec(2, 1, data())?;
    let reordered = Matrix::from_vec(
        1,
        2,
        vec![Entry(String::from("b")), Entry(String::from("a"))],
    )?;
    assert!(left == same);
    assert!(left != reshaped);
    assert!(left != reordered);
    Ok(())
}

#[test]
fn default_scalar_preserves_all_f64_values_and_exact_equality()
-> Result<(), Box<dyn std::error::Error>> {
    let mut matrix: Matrix = Matrix::from_vec(1, 3, vec![-0.0, f64::INFINITY, f64::NEG_INFINITY])?;
    assert_eq!(
        matrix,
        Matrix::from_vec(1, 3, vec![0.0, f64::INFINITY, f64::NEG_INFINITY])?
    );
    *matrix.get_mut(0, 0)? = f64::NAN;
    assert!(matrix[(0, 0)].is_nan());
    assert_ne!(matrix, matrix);
    assert_eq!((matrix.row_count(), matrix.column_count()), (1, 3));
    Ok(())
}
