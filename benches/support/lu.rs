use std::hint::black_box;

use calciria::{Matrix, NonZeroPivots};
use criterion::{BatchSize, BenchmarkId, Criterion};
use nalgebra::{DMatrix, DVector};

const DIMENSIONS: [usize; 3] = [4, 32, 128];
const BATCH_SIZE: BatchSize = BatchSize::NumIterations(16);
const DENOMINATOR: i64 = 512;

fn lower_numerator(row: usize, col: usize) -> i64 {
    if row < col {
        0
    } else if row == col {
        DENOMINATOR
    } else {
        [-2, -1, 1, 2][(3 * row + col) % 4]
    }
}

fn upper_numerator(row: usize, col: usize) -> i64 {
    if row > col {
        0
    } else if row == col {
        2 * DENOMINATOR
    } else {
        [1, -2, 2, -1][(row + 3 * col) % 4]
    }
}

fn original_row(row: usize, dimension: usize, reversed: bool) -> usize {
    if reversed { dimension - 1 - row } else { row }
}

fn input_value(row: usize, col: usize, dimension: usize, reversed: bool) -> f64 {
    let row = original_row(row, dimension, reversed);
    // Construct the input from exact integer products, independently of either
    // floating-point elimination implementation. All numerators fit in i64.
    let numerator: i64 = (0..dimension)
        .map(|inner| lower_numerator(row, inner) * upper_numerator(inner, col))
        .sum();
    numerator as f64 / (DENOMINATOR * DENOMINATOR) as f64
}

fn check_factorization(calciria: &Matrix, nalgebra: &DMatrix<f64>, reversed: bool) {
    let dimension = calciria.row_count();
    let factors = calciria.lu_using(NonZeroPivots).unwrap();
    let reference_factors = nalgebra.clone().lu();
    assert_eq!(factors.dimension(), dimension);
    let lower = factors.lower().unwrap();
    let upper = factors.upper().unwrap();
    let reference_lower = reference_factors.l();
    let reference_upper = reference_factors.u();
    let permutation: Vec<_> = factors.permutation().collect();
    let mut reference_permutation = DVector::from_iterator(dimension, 0..dimension);
    reference_factors
        .p()
        .permute_rows(&mut reference_permutation);
    assert_eq!(permutation.len(), dimension);
    assert_eq!(
        (lower.row_count(), lower.column_count()),
        (dimension, dimension)
    );
    assert_eq!(
        (upper.row_count(), upper.column_count()),
        (dimension, dimension)
    );
    assert_eq!(reference_lower.shape(), (dimension, dimension));
    assert_eq!(reference_upper.shape(), (dimension, dimension));

    for row in 0..dimension {
        let expected_row = original_row(row, dimension, reversed);
        assert_eq!(permutation[row], expected_row);
        assert_eq!(reference_permutation[row], expected_row);
        for col in 0..dimension {
            let expected_lower = lower_numerator(row, col) as f64 / DENOMINATOR as f64;
            let expected_upper = upper_numerator(row, col) as f64 / DENOMINATOR as f64;
            assert_eq!(lower[(row, col)], expected_lower);
            assert_eq!(upper[(row, col)], expected_upper);
            assert_eq!(reference_lower[(row, col)], expected_lower);
            assert_eq!(reference_upper[(row, col)], expected_upper);

            // Pivots are exactly 2, multipliers are multiples of 1/512, and
            // updates and reconstruction sums have denominator 2^18 with
            // absolute numerator sums below 2^20. Every operation is exact.
            let mut reconstructed = 0.0;
            let mut reference_reconstructed = 0.0;
            for inner in 0..dimension {
                reconstructed += lower[(row, inner)] * upper[(inner, col)];
                reference_reconstructed +=
                    reference_lower[(row, inner)] * reference_upper[(inner, col)];
            }
            let expected = input_value(expected_row, col, dimension, reversed);
            assert_eq!(reconstructed, expected);
            assert_eq!(reference_reconstructed, expected);
            let original = input_value(row, col, dimension, reversed);
            assert_eq!(calciria[(row, col)], original);
            assert_eq!(nalgebra[(row, col)], original);
        }
    }
}

pub(super) fn benchmarks(criterion: &mut Criterion) {
    for (name, reversed) in [("diagonally_dominant", false), ("row_reversed", true)] {
        let mut group = criterion.benchmark_group(format!("matrix_lu/{name}"));
        for dimension in DIMENSIONS {
            let mut data = Vec::with_capacity(dimension * dimension);
            for row in 0..dimension {
                for col in 0..dimension {
                    data.push(input_value(row, col, dimension, reversed));
                }
            }
            let nalgebra = DMatrix::from_row_slice(dimension, dimension, &data);
            let calciria = Matrix::from_vec(dimension, dimension, data).unwrap();
            check_factorization(&calciria, &nalgebra, reversed);

            group.bench_function(BenchmarkId::new("calciria", dimension), |bencher| {
                bencher.iter_batched(
                    || black_box(&calciria),
                    |matrix| matrix.lu_using(NonZeroPivots).unwrap(),
                    BATCH_SIZE,
                );
            });
            group.bench_function(BenchmarkId::new("nalgebra", dimension), |bencher| {
                bencher.iter_batched(
                    || black_box(&nalgebra),
                    |matrix| matrix.clone().lu(),
                    BATCH_SIZE,
                );
            });
        }
        group.finish();
    }
}
