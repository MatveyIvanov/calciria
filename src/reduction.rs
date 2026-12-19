pub(crate) fn compensated_dot(left: &[f64], right: impl Fn(usize) -> f64) -> f64 {
    let mut accumulator = DotAccumulator::Compensated {
        sum: 0.0,
        correction: 0.0,
    };
    for (index, &left) in left.iter().enumerate() {
        let product = left * right(index);
        accumulator.add(product);
    }
    accumulator.finish()
}

// Paired chunks keep both operands' lane bounds visible to the optimizer.
pub(crate) fn uncompensated_dot(left: &[f64], right: &[f64]) -> f64 {
    debug_assert_eq!(left.len(), right.len());
    let mut left_chunks = left.chunks_exact(8);
    let mut right_chunks = right.chunks_exact(8);
    let mut sums = [0.0; 8];
    for (left, right) in left_chunks.by_ref().zip(right_chunks.by_ref()) {
        for lane in 0..8 {
            let product = left[lane] * right[lane];
            sums[lane] += product;
        }
    }
    let mut sum =
        ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
    for (&left, &right) in left_chunks.remainder().iter().zip(right_chunks.remainder()) {
        let product = left * right;
        sum += product;
    }
    sum
}

pub(crate) fn uncompensated_dot_by(left: &[f64], right: impl Fn(usize) -> f64) -> f64 {
    let mut chunks = left.chunks_exact(8);
    let mut sums = [0.0; 8];
    for (chunk_index, left) in chunks.by_ref().enumerate() {
        let offset = chunk_index * 8;
        for lane in 0..8 {
            let product = left[lane] * right(offset + lane);
            sums[lane] += product;
        }
    }
    let mut sum =
        ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
    let offset = left.len() - chunks.remainder().len();
    for (index, &left) in chunks.remainder().iter().enumerate() {
        let product = left * right(offset + index);
        sum += product;
    }
    sum
}

enum DotAccumulator {
    Compensated { sum: f64, correction: f64 },
    Plain { sum: f64 },
}

impl DotAccumulator {
    fn add(&mut self, product: f64) {
        match *self {
            Self::Compensated { sum, correction } => {
                let next_sum = sum + product;
                if !product.is_finite() || !next_sum.is_finite() {
                    // Compensation with infinities can manufacture a spurious NaN.
                    *self = Self::Plain { sum: next_sum };
                    return;
                }
                let adjustment = if sum.abs() >= product.abs() {
                    (sum - next_sum) + product
                } else {
                    (product - next_sum) + sum
                };
                let next_correction = correction + adjustment;
                *self = if next_correction.is_finite() {
                    Self::Compensated {
                        sum: next_sum,
                        correction: next_correction,
                    }
                } else {
                    Self::Plain { sum: next_sum }
                };
            }
            Self::Plain { ref mut sum } => *sum += product,
        }
    }

    fn finish(self) -> f64 {
        match self {
            Self::Compensated { sum, correction } => sum + correction,
            Self::Plain { sum } => sum,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overflowing_correction_permanently_discards_compensation() {
        // Seed the internal state to test correction overflow without a huge vector.
        let sum = f64::from_bits((1023_u64 + 1023) << 52);
        let half_ulp = f64::from_bits((1023_u64 + 970) << 52);
        let mut accumulator = DotAccumulator::Compensated {
            sum,
            correction: f64::MAX,
        };
        accumulator.add(half_ulp);
        assert!(matches!(accumulator, DotAccumulator::Plain { sum: actual } if actual == sum));
        accumulator.add(-sum);
        for product in [1.0e16, 1.0, -1.0e16] {
            accumulator.add(product);
        }
        assert_eq!(accumulator.finish(), 0.0);
    }
}
