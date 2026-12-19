use std::hint::black_box;

use calciria::{DotAccumulation, Matrix, Vector};
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput};
use nalgebra::{DMatrix, DVector};

const MATMUL_SHAPES: [(usize, usize, usize); 3] = [(4, 4, 4), (24, 40, 16), (128, 128, 128)];
const MATVEC_SHAPES: [(usize, usize); 3] = [(4, 4), (32, 64), (256, 256)];
const BATCH_SIZE: BatchSize = BatchSize::NumIterations(16);

pub(super) fn benchmarks(criterion: &mut Criterion) {
    matrix_multiplication(criterion);
    matrix_vector_multiplication(criterion);
}

fn left_value(row: usize, inner: usize) -> f64 {
    (row as i64 + inner as i64 - 3) as f64 / 8.0
}

fn right_value(inner: usize, col: usize) -> f64 {
    (2 * inner as i64 - col as i64 + 1) as f64 / 16.0
}

fn expected_product(row: usize, inner_len: usize, col: usize) -> f64 {
    let a = row as i64 - 3;
    let b = 1 - col as i64;
    let k = inner_len as i64;
    let sum_indices = k * (k - 1) / 2;
    let sum_squares = k * (k - 1) * (2 * k - 1) / 6;
    // Expand (a + j)(b + 2j) and sum j and j^2 analytically.
    // Products and partial sums have denominator 128 and numerators below 2^26
    // in absolute value at these shapes, so no rounding tolerance is needed.
    (k * a * b + (2 * a + b) * sum_indices + 2 * sum_squares) as f64 / 128.0
}

fn matrix_data(rows: usize, cols: usize, value: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    let mut data = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            data.push(value(row, col));
        }
    }
    data
}

fn assert_matrix_values(
    calciria: &Matrix,
    nalgebra: &DMatrix<f64>,
    rows: usize,
    cols: usize,
    expected: impl Fn(usize, usize) -> f64,
) {
    assert_eq!(
        (calciria.row_count(), calciria.column_count()),
        (rows, cols)
    );
    assert_eq!(nalgebra.shape(), (rows, cols));
    for row in 0..rows {
        for col in 0..cols {
            let expected = expected(row, col);
            assert_eq!(calciria[(row, col)], expected);
            assert_eq!(nalgebra[(row, col)], expected);
        }
    }
}

fn assert_vector_values(
    calciria: &Vector,
    nalgebra: &DVector<f64>,
    len: usize,
    expected: impl Fn(usize) -> f64,
) {
    assert_eq!(calciria.len(), len);
    assert_eq!(nalgebra.len(), len);
    for index in 0..len {
        let expected = expected(index);
        assert_eq!(calciria[index], expected);
        assert_eq!(nalgebra[index], expected);
    }
}

fn matrix_multiplication(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("matrix_matmul");
    for (rows, inner, cols) in MATMUL_SHAPES {
        let left = matrix_data(rows, inner, left_value);
        let right = matrix_data(inner, cols, right_value);
        let nalgebra_left = DMatrix::from_row_slice(rows, inner, &left);
        let nalgebra_right = DMatrix::from_row_slice(inner, cols, &right);
        let calciria_left = Matrix::from_vec(rows, inner, left).unwrap();
        let calciria_right = Matrix::from_vec(inner, cols, right).unwrap();
        {
            let nalgebra_output = &nalgebra_left * &nalgebra_right;
            assert_matrix_values(
                &calciria_left.matmul(&calciria_right).unwrap(),
                &nalgebra_output,
                rows,
                cols,
                |row, col| expected_product(row, inner, col),
            );
            assert_matrix_values(
                &calciria_left
                    .matmul_using(&calciria_right, DotAccumulation::Uncompensated)
                    .unwrap(),
                &nalgebra_output,
                rows,
                cols,
                |row, col| expected_product(row, inner, col),
            );
        }
        assert_matrix_values(&calciria_left, &nalgebra_left, rows, inner, left_value);
        assert_matrix_values(&calciria_right, &nalgebra_right, inner, cols, right_value);

        let shape = format!("{rows}x{inner}x{cols}");
        group.throughput(Throughput::Elements((rows * inner * cols) as u64));
        group.bench_function(BenchmarkId::new("calciria", &shape), |bencher| {
            bencher.iter_batched(
                || (black_box(&calciria_left), black_box(&calciria_right)),
                |(left, right)| left.matmul(right).unwrap(),
                BATCH_SIZE,
            );
        });
        group.bench_function(
            BenchmarkId::new("calciria_uncompensated", &shape),
            |bencher| {
                bencher.iter_batched(
                    || {
                        (
                            black_box(&calciria_left),
                            black_box(&calciria_right),
                            black_box(DotAccumulation::Uncompensated),
                        )
                    },
                    |(left, right, accumulation)| left.matmul_using(right, accumulation).unwrap(),
                    BATCH_SIZE,
                );
            },
        );
        group.bench_function(BenchmarkId::new("nalgebra", &shape), |bencher| {
            bencher.iter_batched(
                || (black_box(&nalgebra_left), black_box(&nalgebra_right)),
                |(left, right)| left * right,
                BATCH_SIZE,
            );
        });
    }
    group.finish();
}

fn matrix_vector_multiplication(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("matrix_matvec");
    for (rows, cols) in MATVEC_SHAPES {
        let matrix = matrix_data(rows, cols, left_value);
        let vector: Vec<_> = (0..cols).map(|index| right_value(index, 0)).collect();
        let nalgebra_matrix = DMatrix::from_row_slice(rows, cols, &matrix);
        let nalgebra_vector = DVector::from_vec(vector.clone());
        let calciria_matrix = Matrix::from_vec(rows, cols, matrix).unwrap();
        let calciria_vector = Vector::from_vec(vector);
        {
            let nalgebra_output = &nalgebra_matrix * &nalgebra_vector;
            assert_vector_values(
                &calciria_matrix.matvec(&calciria_vector).unwrap(),
                &nalgebra_output,
                rows,
                |row| expected_product(row, cols, 0),
            );
            assert_vector_values(
                &calciria_matrix
                    .matvec_using(&calciria_vector, DotAccumulation::Uncompensated)
                    .unwrap(),
                &nalgebra_output,
                rows,
                |row| expected_product(row, cols, 0),
            );
        }
        assert_matrix_values(&calciria_matrix, &nalgebra_matrix, rows, cols, left_value);
        assert_vector_values(&calciria_vector, &nalgebra_vector, cols, |index| {
            right_value(index, 0)
        });

        let shape = format!("{rows}x{cols}");
        group.throughput(Throughput::Elements((rows * cols) as u64));
        group.bench_function(BenchmarkId::new("calciria", &shape), |bencher| {
            bencher.iter_batched(
                || (black_box(&calciria_matrix), black_box(&calciria_vector)),
                |(matrix, vector)| matrix.matvec(vector).unwrap(),
                BATCH_SIZE,
            );
        });
        group.bench_function(
            BenchmarkId::new("calciria_uncompensated", &shape),
            |bencher| {
                bencher.iter_batched(
                    || {
                        (
                            black_box(&calciria_matrix),
                            black_box(&calciria_vector),
                            black_box(DotAccumulation::Uncompensated),
                        )
                    },
                    |(matrix, vector, accumulation)| {
                        matrix.matvec_using(vector, accumulation).unwrap()
                    },
                    BATCH_SIZE,
                );
            },
        );
        group.bench_function(BenchmarkId::new("nalgebra", &shape), |bencher| {
            bencher.iter_batched(
                || (black_box(&nalgebra_matrix), black_box(&nalgebra_vector)),
                |(matrix, vector)| matrix * vector,
                BATCH_SIZE,
            );
        });
    }
    group.finish();
}
