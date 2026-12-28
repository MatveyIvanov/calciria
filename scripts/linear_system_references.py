"""Independent exact-rational references for the specified LU and residual APIs."""

from fractions import Fraction
from itertools import permutations
import math
import struct


UNIT_ROUNDOFF = Fraction(1, 2 ** 53)


def bits(value):
    return struct.unpack(">Q", struct.pack(">d", value))[0]


def from_bits(value):
    return struct.unpack(">d", struct.pack(">Q", value))[0]


def rust_bits(value):
    digits = "{:016x}".format(bits(value))
    grouped = "_".join(digits[index:index + 4] for index in range(0, 16, 4))
    return "f64::from_bits(0x{})".format(grouped)


def exact(value):
    return Fraction.from_float(value)


def rounded_up(value):
    """Round a nonnegative rational bound toward positive infinity."""
    assert value >= 0
    result = float(value)
    assert math.isfinite(result)
    if exact(result) < value:
        result = from_bits(bits(result) + 1)
    assert exact(result) >= value
    return result


def certified_round(value):
    """Check Fraction-to-binary64 conversion against exact neighboring midpoints."""
    candidate = float(value)
    assert math.isfinite(candidate)
    magnitude = abs(value)
    magnitude_bits = bits(abs(candidate))
    center = exact(abs(candidate))
    previous = exact(from_bits(magnitude_bits - 1)) if magnitude_bits else Fraction(0)
    following = (exact(from_bits(magnitude_bits + 1))
                 if magnitude_bits < 0x7fefffffffffffff else Fraction(2) ** 1024)
    lower = (previous + center) / 2
    upper = (center + following) / 2
    even = magnitude_bits % 2 == 0
    assert magnitude > lower or (even and magnitude == lower)
    assert magnitude < upper or (even and magnitude == upper)
    return candidate


def determinant(matrix):
    """Use the Leibniz formula, with the empty determinant equal to one."""
    size = len(matrix)
    assert size <= 3 and all(len(row) == size for row in matrix)
    result = Fraction(0)
    for order in permutations(range(size)):
        inversions = sum(order[i] > order[j] for i in range(size)
                         for j in range(i + 1, size))
        term = Fraction((-1) ** inversions)
        for row, col in enumerate(order):
            term *= matrix[row][col]
        result += term
    return result


def cramer(matrix, rhs):
    size = len(matrix)
    det = determinant(matrix)
    assert len(rhs) == size and det != 0
    solution = []
    for col in range(size):
        replaced = [[rhs[row] if index == col else value
                     for index, value in enumerate(values)]
                    for row, values in enumerate(matrix)]
        solution.append(determinant(replaced) / det)
    assert all(sum((value * solution[col] for col, value in enumerate(row)),
                   Fraction(0)) == rhs[index] for index, row in enumerate(matrix))
    return solution


def infinity_norm(matrix):
    return max((sum(map(abs, row), Fraction(0)) for row in matrix), default=Fraction(0))


def condition_infinity(matrix):
    size = len(matrix)
    if not size:
        return Fraction(0)
    columns = [cramer(matrix, [Fraction(row == col) for row in range(size)])
               for col in range(size)]
    inverse = [[columns[col][row] for col in range(size)] for row in range(size)]
    return infinity_norm(matrix) * infinity_norm(inverse)


def exact_residual(rows, cols, a, x, b):
    assert len(a) == rows * cols and len(x) == cols and len(b) == rows
    assert all(math.isfinite(value) for value in a + x + b)
    residuals, denominators, ratios = [], [], []
    for row in range(rows):
        products = [exact(a[row * cols + col]) * exact(x[col]) for col in range(cols)]
        residual = exact(b[row]) - sum(products, Fraction(0))
        denominator = abs(exact(b[row])) + sum(map(abs, products), Fraction(0))
        ratio = abs(residual) / denominator if denominator else Fraction(0)
        assert 0 <= ratio <= 1
        residuals.append(residual)
        denominators.append(denominator)
        ratios.append(ratio)
    return residuals, denominators, ratios, max(ratios, default=Fraction(0))


def rust_slice(field, values, formatter):
    formatted = [formatter(value) for value in values]
    content = ", ".join(formatted)
    inline = "        {}: &[{}],".format(field, content)
    if len(inline) <= 100 and (len(formatted) <= 1 or len(content) + 2 <= 60):
        return [inline]
    lines = ["        {}: &[".format(field)]
    lines.extend("            {},".format(value) for value in formatted)
    lines.append("        ],")
    return lines


def rational_literal(value):
    return '"{}"'.format(value)


def linear_system_cases():
    third = float.fromhex("0x1.5555555555555p-2")
    delta = float.fromhex("0x1p-40")
    cases = [
        ("empty", 0, [], [], [], [], [], None, "exact"),
        ("two_unique_row_swaps", 3,
         [0., 2., 1., 1., 1., 0., 4., 0., 2.], [3., 3., 2.], [2, 0, 1],
         [1., 0., 0., 0., 1., 0., 0.25, 0.5, 1.],
         [4., 0., 2., 0., 2., 1., 0., 0., -1.], None, "exact"),
        ("first_maximum_tie", 2, [1., 2., -1., 1.], [3., 0.], [0, 1],
         [1., 0., -1., 1.], [1., 2., 0., 3.], None, "exact"),
        ("sensitive_dyadic", 2, [1., 1., 1., 1. + delta], [2., 2. + delta], [0, 1],
         [1., 0., 1., 1.], [1., 1., 0., delta], None, "exact"),
        ("exact_singular", 2, [1., 2., 2., 4.], [3., 6.], [1, 0],
         [1., 0., 0.5, 1.], [2., 4., 0., 0.], 1, "singular"),
        ("zero_column_skip", 2, [0., 1., 0., 2.], [1., 2.], [0, 1],
         [1., 0., 0., 1.], [0., 1., 0., 2.], 0, "singular"),
        ("rounded_zero_pivot", 2, [3., 1., 1., third], [1., 0.], [], [], [],
         1, "rounded_zero"),
    ]
    for name, exponent in [("well_conditioned", 0), ("small_normal_scale", -500),
                           ("large_normal_scale", 500)]:
        scale = float.fromhex("0x1p{:+d}".format(exponent))
        cases.append((name, 2, [4. * scale, scale, scale, 3. * scale],
                      [scale, 2. * scale], [0, 1], [1., 0., 0.25, 1.],
                      [4. * scale, scale, 0., 2.75 * scale], None, "inexact"))
    return cases


def linear_system_reference():
    entries = []
    for name, size, a, b, order, lower, upper, zero_pivot, accuracy in linear_system_cases():
        matrix = [[exact(a[row * size + col]) for col in range(size)]
                  for row in range(size)]
        det = determinant(matrix)
        solution = cramer(matrix, list(map(exact, b))) if det else []
        rounded = [certified_round(value) for value in solution]
        reference_errors = [rounded_up(abs(exact(value) - truth))
                            for value, truth in zip(rounded, solution)]
        if lower:
            assert sorted(order) == list(range(size))
            for row in range(size):
                for col in range(size):
                    product = sum((exact(lower[row * size + k]) * exact(upper[k * size + col])
                                   for k in range(size)), Fraction(0))
                    assert product == matrix[order[row]][col]
                    assert row <= col or upper[row * size + col] == 0
                    assert row >= col or lower[row * size + col] == 0
                assert lower[row * size + row] == 1
        if accuracy == "exact":
            assert all(error == 0 for error in reference_errors)
        if name == "two_unique_row_swaps":
            assert order == [2, 0, 1] and 4 > 1 > 0 and 2 > 1
        if name == "rounded_zero_pivot":
            assert det == -Fraction(1, 2 ** 54)
            assert certified_round(Fraction(1, 3)) == a[3]
        condition = str(condition_infinity(matrix)) if det else "infinite"
        fields = ['        name: "{}",'.format(name), "        n: {},".format(size)]
        for field, values in [("a", a), ("b", b), ("solution_rounded", rounded),
                              ("solution_reference_errors", reference_errors),
                              ("lower", lower), ("upper", upper)]:
            fields += rust_slice(field, values, rust_bits)
        fields += rust_slice("solution_exact", solution, rational_literal)
        fields += rust_slice("permutation", order, str)
        fields.append('        determinant_exact: "{}",'.format(det))
        fields.append('        condition_infinity_exact: "{}",'.format(condition))
        fields.append('        accuracy_class: "{}",'.format(accuracy))
        limit = float(4 * UNIT_ROUNDOFF) if accuracy == "inexact" else 0.
        fields.append("        reconstruction_limit: {},".format(rust_bits(0.)))
        fields.append("        forward_relative_limit: {},".format(rust_bits(limit)))
        fields.append("        backward_error_limit: {},".format(rust_bits(limit)))
        fields.append("        first_computed_zero_pivot: {},".format(
            "Some({})".format(zero_pivot) if zero_pivot is not None else "None"))
        entries.append("    LinearSystemCase {\n" + "\n".join(fields) + "\n    },")
    return """//! Generated by `scripts/generate-reference-fixtures.py` with exact Fraction arithmetic.
//! Binary64 inputs are retained as bits; matrices and factors are row-major.
//! Solutions use determinants and Cramer's rule, independently of LU elimination.
//! Given analytical factors are checked by exact P*A=L*U multiplication.
//! Rational strings are exact; solution references round once to nearest, ties to even.
//! Reference errors are rounded upward. See docs/src/lu-verification.md for metrics.
//! Singular cases have no unique solution; rounded_zero has a unique mathematical
//! solution but no supplied factors and is expected to fail strict factorization.

pub struct LinearSystemCase {
    pub name: &'static str,
    pub n: usize,
    pub a: &'static [f64],
    pub b: &'static [f64],
    pub determinant_exact: &'static str,
    pub solution_exact: &'static [&'static str],
    pub solution_rounded: &'static [f64],
    pub solution_reference_errors: &'static [f64],
    pub permutation: &'static [usize],
    pub lower: &'static [f64],
    pub upper: &'static [f64],
    pub condition_infinity_exact: &'static str,
    pub accuracy_class: &'static str,
    pub reconstruction_limit: f64,
    pub forward_relative_limit: f64,
    pub backward_error_limit: f64,
    pub first_computed_zero_pivot: Option<usize>,
}

pub const CASES: &[LinearSystemCase] = &[
""" + "\n".join(entries) + "\n];\n"


def residual_cases():
    tiny = float.fromhex("0x0.0000000000001p-1022")
    maximum = float.fromhex("0x1.fffffffffffffp+1023")
    t = float.fromhex("0x1p+1022")
    delta = float.fromhex("0x1p-40")
    return [
        ("exact_satisfied", 1, 2, [2., 2.], [1., 1.], [4.], "exact"),
        ("zero_row", 1, 2, [0., 0.], [1., 2.], [0.], "exact"),
        ("direct_residual_cancellation", 1, 2,
         [float.fromhex("0x1.1c37937e08000p+53"), 1.], [1., 1.],
         [float.fromhex("0x1.1c37937e08000p+53")], "cancellation"),
        ("row_scale_masking", 2, 2, [1000., 0., 0., 1.], [1., 0.], [1000., 1.], "exact"),
        ("rectangular", 2, 3, [1., 0., 0., 0., 2., 0.], [1., 1., 5.], [1., 0.], "exact"),
        ("empty", 0, 0, [], [], [], "exact"),
        ("zero_rows", 0, 2, [], [1., 2.], [], "exact"),
        ("zero_columns_nonzero_rhs", 2, 0, [], [], [0., 2.], "exact"),
        ("zero_columns_zero_rhs", 2, 0, [], [], [0., 0.], "exact"),
        ("denominator_exceeds_binary64", 1, 1, [3. * t], [1.], [2. * t], "bounded"),
        ("positive_inexact_products", 1, 2,
         [float.fromhex("0x1.999999999999ap-4"), float.fromhex("0x1.999999999999ap-3")],
         [float.fromhex("0x1.3333333333333p-2"), float.fromhex("0x1.999999999999ap-2")],
         [0.5], "bounded"),
        ("sensitive_forward_error", 2, 2, [1., 1., 1., 1. + delta],
         [0., 2.], [2., 2. + delta], "bounded"),
        ("rounded_product_difference", 1, 2,
         [float.fromhex("0x1.0000000000001p+0"), 1.],
         [float.fromhex("0x1.ffffffffffffep-1"), -1.], [0.], "rounded_products"),
        ("product_underflow", 1, 1, [tiny], [0.5], [0.], "ProductUnderflow"),
        ("normalization_underflow", 1, 2, [tiny, maximum], [1., 1.],
         [maximum], "ScalingUnderflow"),
        ("rhs_normalization_underflow", 1, 1, [maximum], [1.], [tiny],
         "RightHandSideScalingUnderflow"),
        ("ratio_underflow", 1, 2, [-tiny, 1.], [1., 1.], [1.], "RatioUnderflow"),
        ("product_overflow", 1, 1, [maximum], [2.], [maximum], "ProductOverflow"),
    ]


def residual_check_reference():
    entries = []
    for name, rows, cols, a, x, b, accuracy in residual_cases():
        residuals, denominators, ratios, eta = exact_residual(rows, cols, a, x, b)
        rounded = certified_round(eta)
        reference_error = abs(exact(rounded) - eta)
        if accuracy == "exact":
            assert eta in (0, 1) and reference_error == 0
            expectation = "DiagnosticExpectation::Exact({})".format(rust_bits(rounded))
        elif accuracy in ("bounded", "cancellation"):
            budget = (4 * UNIT_ROUNDOFF * eta if accuracy == "cancellation"
                      else 64 * (cols + 1) * UNIT_ROUNDOFF)
            expectation = ("DiagnosticExpectation::Bounded {{\n"
                           "            absolute_error_limit: {},\n        }}"
                           .format(rust_bits(rounded_up(budget + reference_error))))
        elif accuracy == "rounded_products":
            assert residuals == [Fraction(1, 2 ** 104)]
            expectation = "DiagnosticExpectation::RoundedProducts({})".format(rust_bits(0.))
        else:
            expectation = "DiagnosticExpectation::{}".format(accuracy)
        if name == "direct_residual_cancellation":
            assert residuals == [-1] and eta == Fraction(1, 20000000000000001)
        if name == "denominator_exceeds_binary64":
            assert denominators[0] > exact(float.fromhex("0x1.fffffffffffffp+1023"))
            assert eta == Fraction(1, 5)
        if name == "ratio_underflow":
            assert 0 < eta < Fraction(1, 2 ** 1075) and rounded == 0
        fields = ['        name: "{}",'.format(name), "        rows: {},".format(rows),
                  "        cols: {},".format(cols)]
        for field, values in [("a", a), ("x", x), ("b", b)]:
            fields += rust_slice(field, values, rust_bits)
        for field, values in [("residual_exact", residuals), ("denominator_exact", denominators),
                              ("row_eta_exact", ratios)]:
            fields += rust_slice(field, values, rational_literal)
        fields.append('        eta_exact: "{}",'.format(eta))
        fields.append("        eta_rounded: {},".format(rust_bits(rounded)))
        fields.append("        eta_reference_error: {},".format(rust_bits(rounded_up(reference_error))))
        fields.append("        diagnostic: {},".format(expectation))
        entries.append("    ResidualCase {\n" + "\n".join(fields) + "\n    },")
    return """//! Generated by `scripts/generate-reference-fixtures.py` from exact binary64 inputs.
//! Each mathematical residual and denominator uses exact rational products and sums.
//! eta is the maximum row ratio, with true 0/0 and an empty maximum defined as zero.
//! Rational strings remain exact even outside binary64's range; eta rounds once.
//! Upward-rounded bounds include reference conversion error. Diagnostic expectations
//! distinguish mathematical comparison from rounded-product and range-failure cases.
//! Matrices are row-major; vectors are in logical index order.

pub enum DiagnosticExpectation {
    Exact(f64),
    Bounded { absolute_error_limit: f64 },
    RoundedProducts(f64),
    ProductUnderflow,
    ScalingUnderflow,
    RightHandSideScalingUnderflow,
    RatioUnderflow,
    ProductOverflow,
}

pub struct ResidualCase {
    pub name: &'static str,
    pub rows: usize,
    pub cols: usize,
    pub a: &'static [f64],
    pub x: &'static [f64],
    pub b: &'static [f64],
    pub residual_exact: &'static [&'static str],
    pub denominator_exact: &'static [&'static str],
    pub row_eta_exact: &'static [&'static str],
    pub eta_exact: &'static str,
    pub eta_rounded: f64,
    pub eta_reference_error: f64,
    pub diagnostic: DiagnosticExpectation,
}

pub const CASES: &[ResidualCase] = &[
""" + "\n".join(entries) + "\n];\n"


def reference_fixtures():
    return {
        "linear_systems.rs": linear_system_reference(),
        "residual_checks.rs": residual_check_reference(),
    }
