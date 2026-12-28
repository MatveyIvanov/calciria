use std::hint::black_box;

use calciria::Vector;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use nalgebra::DVector;

#[cfg(feature = "linalg")]
#[path = "support/arithmetic.rs"]
mod arithmetic;

#[cfg(feature = "linalg")]
#[path = "support/comparison.rs"]
mod comparison;

#[cfg(feature = "linalg")]
#[path = "support/initializers.rs"]
mod initializers;

#[cfg(feature = "linalg")]
#[path = "support/lu.rs"]
mod lu;

#[cfg(feature = "linalg")]
#[path = "support/products.rs"]
mod products;

#[cfg(feature = "linalg")]
#[path = "support/reductions.rs"]
mod reductions;

fn scan_calciria(values: &Vector) -> f64 {
    let mut sum = 0.0;
    for index in 0..values.len() {
        sum += values[index];
    }
    sum
}

fn scan_nalgebra(values: &DVector<f64>) -> f64 {
    let mut sum = 0.0;
    for index in 0..values.len() {
        sum += values[index];
    }
    sum
}

fn indexed_scan(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("vector_indexed_scan");
    for len in [16, 1_024, 65_536] {
        let data: Vec<f64> = (0..len).map(|index| (index % 16) as f64).collect();
        let calciria = Vector::from_vec(data.clone());
        let nalgebra = DVector::from_vec(data);
        let expected = (len / 16 * 120) as f64;
        assert_eq!(scan_calciria(&calciria), expected);
        assert_eq!(scan_nalgebra(&nalgebra), expected);

        group.throughput(Throughput::Elements(len as u64));
        group.bench_with_input(
            BenchmarkId::new("calciria", len),
            &calciria,
            |bencher, values| {
                bencher.iter(|| scan_calciria(black_box(values)));
            },
        );
        group.bench_with_input(
            BenchmarkId::new("nalgebra", len),
            &nalgebra,
            |bencher, values| {
                bencher.iter(|| scan_nalgebra(black_box(values)));
            },
        );
    }
    group.finish();
}

#[cfg(not(feature = "linalg"))]
criterion_group!(benches, indexed_scan);
#[cfg(feature = "linalg")]
criterion_group!(
    benches,
    indexed_scan,
    initializers::benchmarks,
    comparison::benchmarks,
    arithmetic::benchmarks,
    reductions::benchmarks,
    products::benchmarks,
    lu::benchmarks
);
criterion_main!(benches);
