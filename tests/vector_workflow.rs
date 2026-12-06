use calciria::Vector;
use calciria::error::VectorAccessError;

#[test]
fn owned_elements_can_be_borrowed_changed_and_replaced() -> Result<(), VectorAccessError> {
    struct Entry {
        name: String,
    }

    let data = vec![
        Entry {
            name: String::from("first"),
        },
        Entry {
            name: String::from("second"),
        },
    ];
    let mut entries = Vector::from_vec(data);

    assert_eq!(entries.get(0)?.name, "first");
    entries.get_mut(0)?.name.push_str(" updated");
    *entries.get_mut(1)? = Entry {
        name: String::from("replacement"),
    };
    assert_eq!(entries[0].name, "first updated");
    assert_eq!(entries[1].name, "replacement");

    entries[0] = Entry {
        name: String::from("indexed replacement"),
    };
    assert_eq!(entries.get(0)?.name, "indexed replacement");
    assert_eq!(entries.len(), 2);
    assert!(!entries.is_empty());
    Ok(())
}

#[test]
fn access_errors_can_be_matched_and_propagated() -> Result<(), Box<dyn std::error::Error>> {
    let mut values = Vector::from_vec(vec![10, 20]);
    let error = values.get_mut(usize::MAX).unwrap_err();
    match &error {
        VectorAccessError::OutOfBounds { index, len } => {
            assert_eq!(*index, usize::MAX);
            assert_eq!(*len, 2);
        }
        other => panic!("unexpected access error: {other}"),
    }
    let error: Box<dyn std::error::Error> = Box::new(error);
    assert!(error.source().is_none());
    assert!(!error.to_string().is_empty());
    assert_eq!(*values.get(0)?, 10);
    assert_eq!(*values.get(1)?, 20);
    assert_eq!(values.len(), 2);

    let empty = Vector::<String>::from_vec(Vec::new());
    assert!(empty.is_empty());
    assert!(matches!(
        empty.get(0),
        Err(VectorAccessError::OutOfBounds { index: 0, len: 0 })
    ));
    Ok(())
}

#[test]
fn equality_needs_only_element_equality() {
    #[derive(PartialEq)]
    struct Entry(String);

    let left = Vector::from_vec(vec![Entry(String::from("value"))]);
    let same = Vector::from_vec(vec![Entry(String::from("value"))]);
    let different = Vector::from_vec(vec![Entry(String::from("other"))]);
    let shorter = Vector::<Entry>::from_vec(Vec::new());
    assert!(left == same);
    assert!(left != different);
    assert!(left != shorter);
}

#[test]
fn default_scalar_preserves_all_f64_values_and_exact_equality() -> Result<(), VectorAccessError> {
    let mut values: Vector = Vector::from_vec(vec![-0.0, f64::INFINITY, f64::NEG_INFINITY]);
    assert!(values == Vector::from_vec(vec![0.0, f64::INFINITY, f64::NEG_INFINITY]));
    *values.get_mut(0)? = f64::NAN;
    assert!(values[0].is_nan());
    assert!(values != values);
    assert_eq!(values.len(), 3);
    Ok(())
}
