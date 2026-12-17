use std::hint::black_box;

use calciria::{DotAccumulation, NormAlgorithm, Vector};
use criterion::{BenchmarkId, Criterion, Throughput};
use nalgebra::DVector;

const LENGTHS: [usize; 3] = [16, 1_024, 65_536];
// Exact powers 2^600 and 2^-600 overflow and underflow when squared directly.
const HUGE: f64 = f64::from_bits(0x6570_0000_0000_0000);
const TINY: f64 = f64::from_bits(0x1a70_0000_0000_0000);

#[derive(Clone, Copy)]
enum DotInput {
    Positive,
    Signed,
    Cancellation,
}

impl DotInput {
    fn name(self) -> &'static str {
        match self {
            Self::Positive => "vector_dot_positive",
            Self::Signed => "vector_dot_signed",
            Self::Cancellation => "vector_dot_cancellation",
        }
    }

    fn values(self, len: usize) -> (Vec<f64>, Vec<f64>) {
        (0..len)
            .map(|index| {
                let k = (index % 16) as i64;
                match self {
                    Self::Positive => ((k + 1) as f64 / 8.0, (k + 2) as f64 / 4.0),
                    Self::Signed => ((2 * k - 15) as f64 / 8.0, (k + 1) as f64 / 4.0),
                    Self::Cancellation => {
                        let large = 18_014_398_509_481_984.0;
                        ([large, 1.0, -large, 0.0][index % 4], 1.0)
                    }
                }
            })
            .unzip()
    }

    fn expected(self, len: usize) -> f64 {
        match self {
            Self::Positive => (len / 16) as f64 * 51.0,
            Self::Signed => (len / 16) as f64 * 21.25,
            Self::Cancellation => (len / 4) as f64,
        }
    }
}

#[derive(Clone, Copy)]
enum NormInput {
    Constant,
    Varied,
    Huge,
    Tiny,
    Mixed,
}

impl NormInput {
    fn name(self) -> &'static str {
        match self {
            Self::Constant => "vector_norm_l2_constant",
            Self::Varied => "vector_norm_l2_varied",
            Self::Huge => "vector_norm_l2_huge",
            Self::Tiny => "vector_norm_l2_tiny",
            Self::Mixed => "vector_norm_l2_mixed",
        }
    }

    fn values(self, len: usize) -> Vec<f64> {
        (0..len)
            .map(|index| match self {
                Self::Constant => 0.5,
                Self::Varied => [0.125, -0.25, 0.25, -0.5][index % 4],
                Self::Huge => HUGE,
                Self::Tiny => TINY,
                Self::Mixed => {
                    if index % 2 == 0 {
                        HUGE
                    } else {
                        -TINY
                    }
                }
            })
            .collect()
    }

    fn expected(self, len: usize) -> f64 {
        let root_len = (len as f64).sqrt();
        match self {
            Self::Constant => root_len / 2.0,
            Self::Varied => 5.0 * root_len / 16.0,
            Self::Huge => HUGE * root_len,
            Self::Tiny => TINY * root_len,
            Self::Mixed => HUGE * ((len / 4) as f64).sqrt() * std::f64::consts::SQRT_2,
        }
    }

    fn comparable(self) -> bool {
        matches!(self, Self::Constant | Self::Varied)
    }

    fn check(self, actual: f64, expected: f64) {
        assert!(actual.is_finite() && actual > 0.0);
        if matches!(self, Self::Mixed) {
            // Tiny components change the exact norm by less than 2^-2400 relatively.
            // Two epsilons cover the rounded root/reference and relative-error evaluation.
            assert!((actual / expected - 1.0).abs() <= 2.0 * f64::EPSILON);
        } else {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}

pub(super) fn benchmarks(criterion: &mut Criterion) {
    for input in [DotInput::Positive, DotInput::Signed, DotInput::Cancellation] {
        dot(criterion, input);
    }
    for input in [
        NormInput::Constant,
        NormInput::Varied,
        NormInput::Huge,
        NormInput::Tiny,
        NormInput::Mixed,
    ] {
        norm(criterion, input);
    }
}

fn dot(criterion: &mut Criterion, input: DotInput) {
    let mut group = criterion.benchmark_group(input.name());
    for len in LENGTHS {
        let (left, right) = input.values(len);
        let nalgebra_left = DVector::from_vec(left.clone());
        let nalgebra_right = DVector::from_vec(right.clone());
        let calciria_left = Vector::from_vec(left);
        let calciria_right = Vector::from_vec(right);
        let expected = input.expected(len);
        let calciria_result = calciria_left.dot(&calciria_right).unwrap();
        let uncompensated_result = calciria_left
            .dot_using(&calciria_right, DotAccumulation::Uncompensated)
            .unwrap();
        let nalgebra_result = nalgebra_left.dot(&nalgebra_right);
        assert_eq!(calciria_result, expected);
        let comparable = !matches!(input, DotInput::Cancellation);
        if comparable {
            assert_eq!(uncompensated_result, expected);
            assert_eq!(nalgebra_result, expected);
        } else {
            eprintln!(
                "{}/{len}: exact={expected:e}, calciria={calciria_result:e}, uncompensated={uncompensated_result:e}, nalgebra={nalgebra_result:e}; uncompensated and nalgebra observations only, not timed",
                input.name(),
            );
        }

        group.throughput(Throughput::Elements(len as u64));
        group.bench_function(BenchmarkId::new("calciria", len), |bencher| {
            bencher.iter(|| {
                black_box(&calciria_left)
                    .dot(black_box(&calciria_right))
                    .unwrap()
            });
        });
        if comparable {
            group.bench_function(BenchmarkId::new("nalgebra", len), |bencher| {
                bencher.iter(|| black_box(&nalgebra_left).dot(black_box(&nalgebra_right)));
            });
            group.bench_function(BenchmarkId::new("calciria_uncompensated", len), |bencher| {
                bencher.iter(|| {
                    black_box(&calciria_left)
                        .dot_using(
                            black_box(&calciria_right),
                            black_box(DotAccumulation::Uncompensated),
                        )
                        .unwrap()
                });
            });
        }
    }
    group.finish();
}

fn norm(criterion: &mut Criterion, input: NormInput) {
    let mut group = criterion.benchmark_group(input.name());
    for len in LENGTHS {
        let values = input.values(len);
        let nalgebra = DVector::from_vec(values.clone());
        let calciria = Vector::from_vec(values);
        let expected = input.expected(len);
        let calciria_result = calciria.norm_l2();
        let unscaled_result = calciria.norm_l2_using(NormAlgorithm::Unscaled);
        let nalgebra_result = nalgebra.norm();
        input.check(calciria_result, expected);
        if input.comparable() {
            input.check(unscaled_result, expected);
            input.check(nalgebra_result, expected);
        } else {
            eprintln!(
                "{}/{len}: reference={expected:e}, calciria={calciria_result:e}, unscaled={unscaled_result:e}, nalgebra={nalgebra_result:e}; unscaled and nalgebra observations only, not timed",
                input.name(),
            );
        }

        group.throughput(Throughput::Elements(len as u64));
        group.bench_function(BenchmarkId::new("calciria", len), |bencher| {
            bencher.iter(|| black_box(&calciria).norm_l2());
        });
        if input.comparable() {
            group.bench_function(BenchmarkId::new("nalgebra", len), |bencher| {
                bencher.iter(|| black_box(&nalgebra).norm());
            });
            group.bench_function(BenchmarkId::new("calciria_unscaled", len), |bencher| {
                bencher.iter(|| {
                    black_box(&calciria).norm_l2_using(black_box(NormAlgorithm::Unscaled))
                });
            });
        }
    }
    group.finish();
}
