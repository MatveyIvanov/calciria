use std::hint::black_box;

use calciria::{Matrix, Vector};
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput};
use nalgebra::{DMatrix, DVector};

const MATRIX_SHAPES: [(usize, usize); 4] = [(32, 32), (256, 256), (32, 256), (256, 32)];
const BATCH_SIZE: BatchSize = BatchSize::NumIterations(16);

pub(super) fn benchmarks(criterion: &mut Criterion) {
    vector_zeros(criterion);
    matrix_zeros(criterion);
    matrix_identity(criterion);
    matrix_transpose(criterion);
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
            let expected = expected(row, col).to_bits();
            assert_eq!(calciria[(row, col)].to_bits(), expected);
            assert_eq!(nalgebra[(row, col)].to_bits(), expected);
        }
    }
}

fn vector_zeros(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("vector_zeros");
    for len in [16, 1_024, 65_536] {
        let calciria = Vector::zeros(len).unwrap();
        let nalgebra = DVector::<f64>::zeros(len);
        assert_eq!(calciria.len(), len);
        assert_eq!(nalgebra.len(), len);
        for index in 0..len {
            assert_eq!(calciria[index].to_bits(), 0.0_f64.to_bits());
            assert_eq!(nalgebra[index].to_bits(), 0.0_f64.to_bits());
        }

        group.throughput(Throughput::Elements(len as u64));
        group.bench_with_input(BenchmarkId::new("calciria", len), &len, |bencher, len| {
            bencher.iter_batched(
                || black_box(*len),
                |len| Vector::zeros(len).unwrap(),
                BATCH_SIZE,
            );
        });
        group.bench_with_input(BenchmarkId::new("nalgebra", len), &len, |bencher, len| {
            bencher.iter_batched(|| black_box(*len), DVector::<f64>::zeros, BATCH_SIZE);
        });
    }
    group.finish();
}

fn matrix_zeros(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("matrix_zeros");
    for (rows, cols) in MATRIX_SHAPES {
        let calciria = Matrix::zeros(rows, cols).unwrap();
        let nalgebra = DMatrix::<f64>::zeros(rows, cols);
        assert_matrix_values(&calciria, &nalgebra, rows, cols, |_, _| 0.0);

        let shape = format!("{rows}x{cols}");
        group.throughput(Throughput::Elements((rows * cols) as u64));
        group.bench_with_input(
            BenchmarkId::new("calciria", &shape),
            &(rows, cols),
            |bencher, shape| {
                bencher.iter_batched(
                    || black_box(*shape),
                    |(rows, cols)| Matrix::zeros(rows, cols).unwrap(),
                    BATCH_SIZE,
                );
            },
        );
        group.bench_with_input(
            BenchmarkId::new("nalgebra", &shape),
            &(rows, cols),
            |bencher, shape| {
                bencher.iter_batched(
                    || black_box(*shape),
                    |(rows, cols)| DMatrix::<f64>::zeros(rows, cols),
                    BATCH_SIZE,
                );
            },
        );
    }
    group.finish();
}

fn matrix_identity(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("matrix_identity");
    for size in [32, 256] {
        let calciria = Matrix::identity(size).unwrap();
        let nalgebra = DMatrix::<f64>::identity(size, size);
        assert_matrix_values(&calciria, &nalgebra, size, size, |row, col| {
            if row == col { 1.0 } else { 0.0 }
        });

        group.throughput(Throughput::Elements((size * size) as u64));
        group.bench_with_input(
            BenchmarkId::new("calciria", size),
            &size,
            |bencher, size| {
                bencher.iter_batched(
                    || black_box(*size),
                    |size| Matrix::identity(size).unwrap(),
                    BATCH_SIZE,
                );
            },
        );
        group.bench_with_input(
            BenchmarkId::new("nalgebra", size),
            &size,
            |bencher, size| {
                bencher.iter_batched(
                    || black_box(*size),
                    |size| DMatrix::<f64>::identity(size, size),
                    BATCH_SIZE,
                );
            },
        );
    }
    group.finish();
}

fn input_value(row: usize, col: usize, cols: usize) -> f64 {
    (row * cols + col) as f64 * 0.125 - 17.0
}

fn matrix_transpose(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("matrix_transpose");
    for (rows, cols) in MATRIX_SHAPES {
        let data: Vec<f64> = (0..rows)
            .flat_map(|row| (0..cols).map(move |col| input_value(row, col, cols)))
            .collect();
        let nalgebra = DMatrix::from_row_slice(rows, cols, &data);
        let calciria = Matrix::from_vec(rows, cols, data).unwrap();
        let calciria_transposed = calciria.transpose().unwrap();
        let nalgebra_transposed = nalgebra.transpose();
        assert_matrix_values(
            &calciria_transposed,
            &nalgebra_transposed,
            cols,
            rows,
            |row, col| input_value(col, row, cols),
        );
        assert_matrix_values(&calciria, &nalgebra, rows, cols, |row, col| {
            input_value(row, col, cols)
        });

        let shape = format!("{rows}x{cols}");
        group.throughput(Throughput::Elements((rows * cols) as u64));
        group.bench_with_input(
            BenchmarkId::new("calciria", &shape),
            &calciria,
            |bencher, input| {
                bencher.iter_batched(
                    || black_box(input),
                    |input| input.transpose().unwrap(),
                    BATCH_SIZE,
                );
            },
        );
        group.bench_with_input(
            BenchmarkId::new("nalgebra", &shape),
            &nalgebra,
            |bencher, input| {
                bencher.iter_batched(|| black_box(input), |input| input.transpose(), BATCH_SIZE);
            },
        );
    }
    group.finish();
}
