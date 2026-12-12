use std::alloc::Layout;
use std::collections::TryReserveError;
use std::mem::size_of;

use crate::error::AllocationError;

pub(crate) fn try_with_capacity<T>(element_count: usize) -> Result<Vec<T>, AllocationError> {
    try_with_capacity_using(element_count, Vec::try_reserve_exact)
}

fn try_with_capacity_using<T>(
    element_count: usize,
    reserve: impl FnOnce(&mut Vec<T>, usize) -> Result<(), TryReserveError>,
) -> Result<Vec<T>, AllocationError> {
    let element_size = size_of::<T>();
    Layout::array::<T>(element_count).map_err(|_| AllocationError::BufferTooLarge {
        element_count,
        element_size,
    })?;

    let mut elements = Vec::new();
    reserve(&mut elements, element_count).map_err(|source| AllocationError::ReservationFailed {
        element_count,
        element_size,
        source,
    })?;
    Ok(elements)
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::mem::size_of;

    use super::{try_with_capacity, try_with_capacity_using};
    use crate::error::AllocationError;

    #[test]
    fn reserves_uninitialized_capacity_for_nonclone_elements() {
        struct Element(u64);

        let mut elements = try_with_capacity::<Element>(3).unwrap();
        assert!(elements.is_empty());
        let capacity = elements.capacity();
        assert!(capacity >= 3);
        elements.extend([Element(10), Element(20), Element(30)]);
        assert_eq!(elements.capacity(), capacity);
        assert_eq!(elements[2].0, 30);
    }

    #[test]
    fn zero_length_and_zero_sized_elements_need_no_element_storage() {
        let empty = try_with_capacity::<f64>(0).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.capacity(), 0);

        let zero_sized = try_with_capacity::<()>(usize::MAX).unwrap();
        assert!(zero_sized.is_empty());
        assert_eq!(zero_sized.capacity(), usize::MAX);
    }

    #[test]
    fn rejects_byte_limit_and_multiplication_overflow_before_reservation() {
        for count in [(isize::MAX as usize) / size_of::<f64>() + 1, usize::MAX] {
            let error = try_with_capacity_using::<f64>(count, |_, _| {
                panic!("reservation must not run for an invalid layout")
            })
            .unwrap_err();
            assert!(matches!(
                error,
                AllocationError::BufferTooLarge {
                    element_count,
                    element_size: 8
                } if element_count == count
            ));
            assert!(error.source().is_none());
        }
    }

    #[test]
    fn reported_reservation_failure_preserves_request_and_source() {
        let source = Vec::<u8>::new().try_reserve_exact(usize::MAX).unwrap_err();
        let message = source.to_string();
        let error = try_with_capacity_using::<f64>(11, |elements, count| {
            assert!(elements.is_empty());
            assert_eq!(elements.capacity(), 0);
            assert_eq!(count, 11);
            Err(source)
        })
        .unwrap_err();
        assert!(matches!(
            error,
            AllocationError::ReservationFailed {
                element_count: 11,
                element_size: 8,
                ..
            }
        ));
        assert_eq!(error.source().unwrap().to_string(), message);
    }
}
