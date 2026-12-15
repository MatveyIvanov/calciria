use std::hint::black_box;

use calciria::{Matrix, Vector};
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput};
use nalgebra::{DMatrix, DVector};

const VECTOR_LENGTHS: [usize; 3] = [16, 1_024, 65_536];
const MATRIX_SHAPES: [(usize, usize); 4] = [(32, 32), (256, 256), (32, 256), (256, 32)];
const BATCH_SIZE: BatchSize = BatchSize::NumIterations(16);
const SCALAR: f64 = -1.5;

pub(super) fn benchmarks(criterion: &mut Criterion) {
    vector_binary(
        criterion,
        "vector_add",
        |left, right| left.add(right).unwrap(),
        |left, right| left + right,
        expected_sum,
    );
    vector_binary(
        criterion,
        "vector_sub",
        |left, right| left.sub(right).unwrap(),
        |left, right| left - right,
        expected_difference,
    );
    vector_scale(criterion);
    matrix_binary(
        criterion,
        "matrix_add",
        |left, right| left.add(right).unwrap(),
        |left, right| left + right,
        expected_sum,
    );
    matrix_binary(
        criterion,
        "matrix_sub",
        |left, right| left.sub(right).unwrap(),
        |left, right| left - right,
        expected_difference,
    );
    matrix_scale(criterion);
}

fn left_value(index: usize) -> f64 {
    let k = (index % 64) as i64;
    (2 * k - 63) as f64 / 16.0
}

fn right_value(index: usize) -> f64 {
    let k = (index % 64) as i64;
    (3 * k + 1) as f64 / 8.0
}

fn expected_sum(index: usize) -> f64 {
    let k = (index % 64) as i64;
    (8 * k - 61) as f64 / 16.0
}

fn expected_difference(index: usize) -> f64 {
    let k = (index % 64) as i64;
    (-4 * k - 65) as f64 / 16.0
}

fn expected_scaled(index: usize) -> f64 {
    let k = (index % 64) as i64;
    (189 - 6 * k) as f64 / 32.0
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
        let expected = expected(index).to_bits();
        assert_eq!(calciria[index].to_bits(), expected);
        assert_eq!(nalgebra[index].to_bits(), expected);
    }
}

fn assert_matrix_values(
    calciria: &Matrix,
    nalgebra: &DMatrix<f64>,
    rows: usize,
    cols: usize,
    expected: impl Fn(usize) -> f64,
) {
    assert_eq!(
        (calciria.row_count(), calciria.column_count()),
        (rows, cols)
    );
    assert_eq!(nalgebra.shape(), (rows, cols));
    for row in 0..rows {
        for col in 0..cols {
            let expected = expected(row * cols + col).to_bits();
            assert_eq!(calciria[(row, col)].to_bits(), expected);
            assert_eq!(nalgebra[(row, col)].to_bits(), expected);
        }
    }
}

fn vector_binary(
    criterion: &mut Criterion,
    name: &str,
    calciria_operation: impl Fn(&Vector, &Vector) -> Vector,
    nalgebra_operation: impl Fn(&DVector<f64>, &DVector<f64>) -> DVector<f64>,
    expected: impl Fn(usize) -> f64,
) {
    let mut group = criterion.benchmark_group(name);
    for len in VECTOR_LENGTHS {
        let left: Vec<_> = (0..len).map(left_value).collect();
        let right: Vec<_> = (0..len).map(right_value).collect();
        let nalgebra_left = DVector::from_vec(left.clone());
        let nalgebra_right = DVector::from_vec(right.clone());
        let calciria_left = Vector::from_vec(left);
        let calciria_right = Vector::from_vec(right);
        assert_vector_values(
            &calciria_operation(&calciria_left, &calciria_right),
            &nalgebra_operation(&nalgebra_left, &nalgebra_right),
            len,
            &expected,
        );
        assert_vector_values(&calciria_left, &nalgebra_left, len, left_value);
        assert_vector_values(&calciria_right, &nalgebra_right, len, right_value);

        group.throughput(Throughput::Elements(len as u64));
        group.bench_function(BenchmarkId::new("calciria", len), |bencher| {
            bencher.iter_batched(
                || (black_box(&calciria_left), black_box(&calciria_right)),
                |(left, right)| calciria_operation(left, right),
                BATCH_SIZE,
            );
        });
        group.bench_function(BenchmarkId::new("nalgebra", len), |bencher| {
            bencher.iter_batched(
                || (black_box(&nalgebra_left), black_box(&nalgebra_right)),
                |(left, right)| nalgebra_operation(left, right),
                BATCH_SIZE,
            );
        });
    }
    group.finish();
}

fn vector_scale(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("vector_scale");
    for len in VECTOR_LENGTHS {
        let values: Vec<_> = (0..len).map(left_value).collect();
        let nalgebra = DVector::from_vec(values.clone());
        let calciria = Vector::from_vec(values);
        assert_vector_values(
            &calciria.scale(SCALAR).unwrap(),
            &(&nalgebra * SCALAR),
            len,
            expected_scaled,
        );
        assert_vector_values(&calciria, &nalgebra, len, left_value);

        group.throughput(Throughput::Elements(len as u64));
        group.bench_function(BenchmarkId::new("calciria", len), |bencher| {
            bencher.iter_batched(
                || (black_box(&calciria), black_box(SCALAR)),
                |(input, scalar)| input.scale(scalar).unwrap(),
                BATCH_SIZE,
            );
        });
        group.bench_function(BenchmarkId::new("nalgebra", len), |bencher| {
            bencher.iter_batched(
                || (black_box(&nalgebra), black_box(SCALAR)),
                |(input, scalar)| input * scalar,
                BATCH_SIZE,
            );
        });
    }
    group.finish();
}

fn matrix_binary(
    criterion: &mut Criterion,
    name: &str,
    calciria_operation: impl Fn(&Matrix, &Matrix) -> Matrix,
    nalgebra_operation: impl Fn(&DMatrix<f64>, &DMatrix<f64>) -> DMatrix<f64>,
    expected: impl Fn(usize) -> f64,
) {
    let mut group = criterion.benchmark_group(name);
    for (rows, cols) in MATRIX_SHAPES {
        let left: Vec<_> = (0..rows * cols).map(left_value).collect();
        let right: Vec<_> = (0..rows * cols).map(right_value).collect();
        let nalgebra_left = DMatrix::from_row_slice(rows, cols, &left);
        let nalgebra_right = DMatrix::from_row_slice(rows, cols, &right);
        let calciria_left = Matrix::from_vec(rows, cols, left).unwrap();
        let calciria_right = Matrix::from_vec(rows, cols, right).unwrap();
        assert_matrix_values(
            &calciria_operation(&calciria_left, &calciria_right),
            &nalgebra_operation(&nalgebra_left, &nalgebra_right),
            rows,
            cols,
            &expected,
        );
        assert_matrix_values(&calciria_left, &nalgebra_left, rows, cols, left_value);
        assert_matrix_values(&calciria_right, &nalgebra_right, rows, cols, right_value);

        let shape = format!("{rows}x{cols}");
        group.throughput(Throughput::Elements((rows * cols) as u64));
        group.bench_function(BenchmarkId::new("calciria", &shape), |bencher| {
            bencher.iter_batched(
                || (black_box(&calciria_left), black_box(&calciria_right)),
                |(left, right)| calciria_operation(left, right),
                BATCH_SIZE,
            );
        });
        group.bench_function(BenchmarkId::new("nalgebra", &shape), |bencher| {
            bencher.iter_batched(
                || (black_box(&nalgebra_left), black_box(&nalgebra_right)),
                |(left, right)| nalgebra_operation(left, right),
                BATCH_SIZE,
            );
        });
    }
    group.finish();
}

fn matrix_scale(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("matrix_scale");
    for (rows, cols) in MATRIX_SHAPES {
        let values: Vec<_> = (0..rows * cols).map(left_value).collect();
        let nalgebra = DMatrix::from_row_slice(rows, cols, &values);
        let calciria = Matrix::from_vec(rows, cols, values).unwrap();
        assert_matrix_values(
            &calciria.scale(SCALAR).unwrap(),
            &(&nalgebra * SCALAR),
            rows,
            cols,
            expected_scaled,
        );
        assert_matrix_values(&calciria, &nalgebra, rows, cols, left_value);

        let shape = format!("{rows}x{cols}");
        group.throughput(Throughput::Elements((rows * cols) as u64));
        group.bench_function(BenchmarkId::new("calciria", &shape), |bencher| {
            bencher.iter_batched(
                || (black_box(&calciria), black_box(SCALAR)),
                |(input, scalar)| input.scale(scalar).unwrap(),
                BATCH_SIZE,
            );
        });
        group.bench_function(BenchmarkId::new("nalgebra", &shape), |bencher| {
            bencher.iter_batched(
                || (black_box(&nalgebra), black_box(SCALAR)),
                |(input, scalar)| input * scalar,
                BATCH_SIZE,
            );
        });
    }
    group.finish();
}
