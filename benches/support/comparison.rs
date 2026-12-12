use std::hint::black_box;

use calciria::{ComparisonTolerance, Matrix, Vector};
use criterion::{BenchmarkId, Criterion, Throughput};
use nalgebra::{DMatrix, DVector};

const ABSOLUTE: f64 = 0.0;
const RELATIVE: f64 = 1.0 / 512.0;
const MATRIX_SHAPES: [(usize, usize); 4] = [(32, 32), (256, 256), (32, 256), (256, 32)];

#[derive(Clone, Copy)]
enum Scenario {
    Equal,
    Relative,
    FirstMismatch,
    LastMismatch,
}

impl Scenario {
    const ALL: [Self; 4] = [
        Self::Equal,
        Self::Relative,
        Self::FirstMismatch,
        Self::LastMismatch,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Equal => "equal",
            Self::Relative => "relative",
            Self::FirstMismatch => "first_mismatch",
            Self::LastMismatch => "last_mismatch",
        }
    }

    fn expected(self) -> bool {
        matches!(self, Self::Equal | Self::Relative)
    }

    fn visited(self, len: usize) -> u64 {
        match self {
            Self::FirstMismatch => 1,
            _ => len as u64,
        }
    }

    fn inputs(self, len: usize) -> (Vec<f64>, Vec<f64>) {
        let left: Vec<f64> = (0..len).map(|index| (index % 16 + 1) as f64).collect();
        let mut right = match self {
            Self::Equal => left.clone(),
            // Binary fractions keep the data exact and away from tolerance boundaries.
            _ => left
                .iter()
                .map(|value| value * (1.0 + 1.0 / 1_024.0))
                .collect(),
        };
        match self {
            Self::FirstMismatch => right[0] = left[0] * 2.0,
            Self::LastMismatch => right[len - 1] = left[len - 1] * 2.0,
            _ => {}
        }
        (left, right)
    }
}

pub(super) fn benchmarks(criterion: &mut Criterion) {
    vector_comparison(criterion);
    matrix_comparison(criterion);
}

fn vector_comparison(criterion: &mut Criterion) {
    let tolerance = ComparisonTolerance::new(ABSOLUTE, RELATIVE).unwrap();
    for scenario in Scenario::ALL {
        let mut group = criterion.benchmark_group(format!("vector_approx_eq_{}", scenario.name()));
        for len in [16, 1_024, 65_536] {
            let (left, right) = scenario.inputs(len);
            let nalgebra_left = DVector::from_vec(left.clone());
            let nalgebra_right = DVector::from_vec(right.clone());
            let calciria_left = Vector::from_vec(left);
            let calciria_right = Vector::from_vec(right);
            assert_eq!(
                calciria_left.approx_eq(&calciria_right, tolerance).unwrap(),
                scenario.expected()
            );
            assert_eq!(
                nalgebra_left.relative_eq(&nalgebra_right, ABSOLUTE, RELATIVE),
                scenario.expected()
            );

            group.throughput(Throughput::Elements(scenario.visited(len)));
            group.bench_function(BenchmarkId::new("calciria", len), |bencher| {
                bencher.iter(|| {
                    black_box(&calciria_left)
                        .approx_eq(black_box(&calciria_right), black_box(tolerance))
                        .unwrap()
                });
            });
            group.bench_function(BenchmarkId::new("nalgebra", len), |bencher| {
                bencher.iter(|| {
                    black_box(&nalgebra_left).relative_eq(
                        black_box(&nalgebra_right),
                        black_box(ABSOLUTE),
                        black_box(RELATIVE),
                    )
                });
            });
        }
        group.finish();
    }
}

fn matrix_comparison(criterion: &mut Criterion) {
    let tolerance = ComparisonTolerance::new(ABSOLUTE, RELATIVE).unwrap();
    for scenario in Scenario::ALL {
        let mut group = criterion.benchmark_group(format!("matrix_approx_eq_{}", scenario.name()));
        for (rows, cols) in MATRIX_SHAPES {
            let (left, right) = scenario.inputs(rows * cols);
            let nalgebra_left = DMatrix::from_row_slice(rows, cols, &left);
            let nalgebra_right = DMatrix::from_row_slice(rows, cols, &right);
            let calciria_left = Matrix::from_vec(rows, cols, left).unwrap();
            let calciria_right = Matrix::from_vec(rows, cols, right).unwrap();
            assert_eq!(
                calciria_left.approx_eq(&calciria_right, tolerance).unwrap(),
                scenario.expected()
            );
            assert_eq!(
                nalgebra_left.relative_eq(&nalgebra_right, ABSOLUTE, RELATIVE),
                scenario.expected()
            );

            let shape = format!("{rows}x{cols}");
            group.throughput(Throughput::Elements(scenario.visited(rows * cols)));
            group.bench_function(BenchmarkId::new("calciria", &shape), |bencher| {
                bencher.iter(|| {
                    black_box(&calciria_left)
                        .approx_eq(black_box(&calciria_right), black_box(tolerance))
                        .unwrap()
                });
            });
            group.bench_function(BenchmarkId::new("nalgebra", &shape), |bencher| {
                bencher.iter(|| {
                    black_box(&nalgebra_left).relative_eq(
                        black_box(&nalgebra_right),
                        black_box(ABSOLUTE),
                        black_box(RELATIVE),
                    )
                });
            });
        }
        group.finish();
    }
}
