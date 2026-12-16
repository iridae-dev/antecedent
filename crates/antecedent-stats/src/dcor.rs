//! Univariate distance correlation in `O(n log n)` time and `O(n)` memory.
//!
//! Székely, Rizzo & Bakirov (2007) distance correlation with the V-statistic
//! normalisation, evaluated with the sorting / Fenwick-tree identities of Huo & Székely
//! (2016) instead of materialising the `n × n` distance matrices. With `a_ij = |x_i − x_j|`
//! and `b_ij = |y_i − y_j|`,
//!
//! `dCov² = S₁ + S₂ − 2 S₃`, where
//! `S₁ = n⁻² Σ_ij a_ij b_ij`, `S₂ = (n⁻² Σ a)(n⁻² Σ b)`, `S₃ = n⁻³ Σ_i (Σ_j a_ij)(Σ_j b_ij)`.
//!
//! Row sums come from one sort. `S₁` uses `|dx||dy| = dx·dy·sgn(dx)·sgn(dy)` and, scanning
//! points in increasing `x`, four Fenwick trees over the ranks of `y` that accumulate the
//! count, `x`, `y` and `x·y` of earlier points, so each point's concordance-signed sums
//! over all earlier points are two prefix queries.
//!
//! Distances are unchanged by a shift of either series, but the sums above are of the size of the
//! location, so a series far from zero would cancel to the square of its offset. Every entry
//! point therefore centres its inputs first (the subtraction of a nearby centre is exact), so a
//! direct caller is as accurate as one that centres beforehand.
//!
//! A series with no spread has an undefined distance correlation, as it has an undefined Pearson
//! correlation. The result is `NaN` (not `0`) for it, for fewer than two observations, a length
//! mismatch and a non-finite value; a caller decides what an undefined dependence means.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// The series shifted to its mean. Equal values stay exactly equal.
fn centred(x: &[f64]) -> Vec<f64> {
    let magnitude = x.iter().map(|value| value.abs()).fold(0.0, f64::max);
    // The statistic is invariant to independent positive rescaling. Leave room
    // for the fourth-order denominator and the unnormalized row-sum products.
    if magnitude > 0.0 && !(1e-40..=1e40).contains(&magnitude) {
        let origin = x[0];
        let nearby = magnitude * (1.0 / 67_108_864.0);
        if x.iter().all(|value| (value - origin).abs() <= nearby) {
            // Subtract the nearby origin exactly before scaling. Division by
            // the absolute magnitude can distort distances a few ulps apart.
            let mut offsets: Vec<_> = x.iter().map(|value| value - origin).collect();
            let spread = offsets.iter().map(|value| value.abs()).fold(0.0, f64::max);
            let scale =
                f64::from_bits(spread.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE);
            for offset in &mut offsets {
                *offset /= scale;
            }
            return centre_without_rescaling(&offsets);
        }
        let scaled: Vec<_> = x.iter().map(|value| value / magnitude).collect();
        return centre_without_rescaling(&scaled);
    }
    centre_without_rescaling(x)
}

fn centre_without_rescaling(x: &[f64]) -> Vec<f64> {
    let n = x.len() as f64;
    let first = x.iter().sum::<f64>() / n;
    // One correction pass recovers the digits the first sum lost to the size of the offset.
    let correction = x.iter().map(|v| v - first).sum::<f64>() / n;
    let centre = first + correction;
    x.iter().map(|v| v - centre).collect()
}

/// Whether every value equals the first (the series has no spread).
fn has_no_spread(x: &[f64]) -> bool {
    x.first().is_none_or(|first| {
        x.iter().all(|v| v.partial_cmp(first).is_some_and(std::cmp::Ordering::is_eq))
    })
}

/// Row sums `Σ_j |x_i − x_j|` for every `i`.
fn abs_diff_row_sums(x: &[f64], order: &[usize]) -> Vec<f64> {
    let n = x.len();
    let total: f64 = x.iter().sum();
    let mut out = vec![0.0; n];
    let mut prefix = 0.0;
    for (pos, &i) in order.iter().enumerate() {
        // `pos` points precede `i` in sorted order; ties contribute zero on either side.
        out[i] = x[i] * (2.0 * pos as f64 - n as f64) + total - 2.0 * prefix;
        prefix += x[i];
    }
    out
}

/// Fenwick tree over `[count, Σx, Σy, Σxy]`.
struct Fenwick {
    t: Vec<[f64; 4]>,
}

impl Fenwick {
    fn new(m: usize) -> Self {
        Self { t: vec![[0.0; 4]; m + 1] }
    }

    fn add(&mut self, mut k: usize, x: f64, y: f64) {
        let m = self.t.len() - 1;
        while k <= m {
            let node = &mut self.t[k];
            node[0] += 1.0;
            node[1] += x;
            node[2] += y;
            node[3] += x * y;
            k += k & k.wrapping_neg();
        }
    }

    fn prefix(&self, mut k: usize) -> [f64; 4] {
        let mut acc = [0.0; 4];
        while k > 0 {
            for (a, v) in acc.iter_mut().zip(&self.t[k]) {
                *a += v;
            }
            k -= k & k.wrapping_neg();
        }
        acc
    }
}

#[derive(Clone, Debug, Default)]
struct Ranks {
    by_row: Vec<usize>,
    distinct: usize,
}

impl Ranks {
    // Match sort + numeric dedup, so both signed zeros share one rank.
    fn new(y: &[f64], order: &[usize]) -> Self {
        let mut by_row = vec![0; y.len()];
        let mut distinct = 0;
        let mut previous = None;
        for &i in order {
            if previous != Some(y[i]) {
                distinct += 1;
                previous = Some(y[i]);
            }
            by_row[i] = distinct;
        }
        Self { by_row, distinct }
    }
}

/// `Σ_{i,j} |x_i − x_j| |y_i − y_j|` over ordered pairs.
fn cross_abs_diff_sum(x: &[f64], y: &[f64], order_x: &[usize], ranks: &Ranks) -> f64 {
    let n = x.len();
    let mut tree = Fenwick::new(ranks.distinct);
    let mut total = [0.0f64; 4];
    let mut acc = 0.0;
    let mut g = 0;
    while g < n {
        // Points with equal `x` are not ordered against each other: query the whole group
        // before inserting any of it.
        let mut h = g + 1;
        while h < n
            && x[order_x[h]].partial_cmp(&x[order_x[g]]).is_some_and(std::cmp::Ordering::is_eq)
        {
            h += 1;
        }
        for &i in &order_x[g..h] {
            let r = ranks.by_row[i];
            let below = tree.prefix(r - 1);
            let upto = tree.prefix(r);
            let mut signed = [0.0; 4];
            for k in 0..4 {
                // Earlier points with smaller `y` are concordant (+), larger `y` discordant (−).
                signed[k] = below[k] - (total[k] - upto[k]);
            }
            let [c1, cx, cy, cxy] = signed;
            acc += x[i] * y[i] * c1 - x[i] * cy - y[i] * cx + cxy;
        }
        for &i in &order_x[g..h] {
            tree.add(ranks.by_row[i], x[i], y[i]);
            total[0] += 1.0;
            total[1] += x[i];
            total[2] += y[i];
            total[3] += x[i] * y[i];
        }
        g = h;
    }
    2.0 * acc
}

fn sorted_order(x: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_unstable_by(|&a, &b| x[a].total_cmp(&x[b]));
    order
}

/// Squared distance covariance (V-statistic) of two equal-length series.
fn distance_covariance_sq(x: &[f64], y: &[f64], order_x: &[usize], order_y: &[usize]) -> f64 {
    let nf = x.len() as f64;
    let ax = abs_diff_row_sums(x, order_x);
    let ay = abs_diff_row_sums(y, order_y);
    let s1 = cross_abs_diff_sum(x, y, order_x, &Ranks::new(y, order_y)) / (nf * nf);
    let s2 = (ax.iter().sum::<f64>() / (nf * nf)) * (ay.iter().sum::<f64>() / (nf * nf));
    let s3 = ax.iter().zip(&ay).map(|(a, b)| a * b).sum::<f64>() / (nf * nf * nf);
    s1 + s2 - 2.0 * s3
}

/// Székely distance correlation `sqrt(dCov²(x,y) / sqrt(dVar²(x) dVar²(y)))` in
/// `O(n log n)` time and `O(n)` memory.
///
/// Returns `NaN` where the correlation is undefined: fewer than two observations, a length
/// mismatch, a non-finite value, or a series with no spread (zero distance variance).
#[must_use]
pub fn distance_correlation(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 || y.len() != n {
        return f64::NAN;
    }
    if x.iter().chain(y).any(|v| !v.is_finite()) || has_no_spread(x) || has_no_spread(y) {
        return f64::NAN;
    }
    let (x, y) = (centred(x), centred(y));
    let order_x = sorted_order(&x);
    let order_y = sorted_order(&y);
    let dxx = distance_covariance_sq(&x, &x, &order_x, &order_x);
    let dyy = distance_covariance_sq(&y, &y, &order_y, &order_y);
    let dxy = distance_covariance_sq(&x, &y, &order_x, &order_y);
    normalize_distance_covariance(dxy, dxx, dyy)
}

fn normalize_distance_covariance(dxy: f64, dxx: f64, dyy: f64) -> f64 {
    if !(dxy.is_finite() && dxx > 0.0 && dxx.is_finite() && dyy > 0.0 && dyy.is_finite()) {
        return f64::NAN;
    }
    (dxy.max(0.0) / (dxx * dyy).sqrt()).sqrt()
}

/// Sort order, absolute-difference row sums, and row-sum total of one regressand.
///
/// `S₁` still depends on both series. Only `y`'s sort, row sums, and their total are reused.
pub struct DistanceY {
    /// The regressand shifted to its mean.
    y: Vec<f64>,
    ranks: Ranks,
    row_sums: Vec<f64>,
    row_sum_total: f64,
    dyy: f64,
    defined: bool,
    finite: bool,
}

impl DistanceY {
    /// Precompute `y`. A later [`Self::correlate`] matches [`distance_correlation`] against this `y`.
    #[must_use]
    pub fn new(y: &[f64]) -> Self {
        let finite = y.iter().all(|v| v.is_finite());
        let defined = y.len() >= 2 && finite && !has_no_spread(y);
        if !defined {
            return Self {
                y: y.to_vec(),
                ranks: Ranks::default(),
                row_sums: Vec::new(),
                row_sum_total: 0.0,
                dyy: 0.0,
                defined: false,
                finite,
            };
        }
        let y = centred(y);
        let order = sorted_order(&y);
        let row_sums = abs_diff_row_sums(&y, &order);
        let row_sum_total = row_sums.iter().sum();
        let dyy = distance_covariance_sq(&y, &y, &order, &order);
        Self {
            ranks: Ranks::new(&y, &order),
            y,
            row_sums,
            row_sum_total,
            dyy,
            defined: true,
            finite,
        }
    }

    /// Whether the prepared series has a distance correlation with anything: at least two
    /// finite observations and some spread.
    #[must_use]
    pub const fn is_defined(&self) -> bool {
        self.defined && self.dyy > 0.0 && self.dyy.is_finite()
    }

    /// A dependence score for a procedure that needs a number: [`Self::correlate`], except that a
    /// finite series without spread is independent of everything and scores `0`. A non-finite
    /// value, a length mismatch and fewer than two observations stay `NaN`.
    #[must_use]
    pub fn correlate_or_zero_without_spread(&self, x: &[f64]) -> f64 {
        let comparable = x.len() >= 2
            && x.len() == self.y.len()
            && self.finite
            && x.iter().all(|v| v.is_finite());
        if !comparable {
            return f64::NAN;
        }
        if !self.defined || has_no_spread(x) {
            return 0.0;
        }
        self.correlate(x)
    }

    /// Distance correlation of `x` with the prepared `y`; `NaN` where it is undefined, as for
    /// [`distance_correlation`].
    ///
    /// Bit-identical to [`distance_correlation`]`(x, y)` for the slice passed to [`Self::new`].
    #[must_use]
    pub fn correlate(&self, x: &[f64]) -> f64 {
        let y = &self.y;
        let n = x.len();
        if n < 2 || y.len() != n || !self.is_defined() {
            return f64::NAN;
        }
        if x.iter().any(|v| !v.is_finite()) || has_no_spread(x) {
            return f64::NAN;
        }
        let x = centred(x);
        let order_x = sorted_order(&x);
        let dxx = distance_covariance_sq(&x, &x, &order_x, &order_x);
        let dxy = distance_covariance_sq_with_y_rows(
            &x,
            y,
            &order_x,
            &self.row_sums,
            self.row_sum_total,
            &self.ranks,
        );
        normalize_distance_covariance(dxy, dxx, self.dyy)
    }
}

/// `dCov²(x, y)` using `y`'s already computed row sums and their total.
fn distance_covariance_sq_with_y_rows(
    x: &[f64],
    y: &[f64],
    order_x: &[usize],
    ay: &[f64],
    ay_sum: f64,
    ranks: &Ranks,
) -> f64 {
    let nf = x.len() as f64;
    let ax = abs_diff_row_sums(x, order_x);
    let s1 = cross_abs_diff_sum(x, y, order_x, ranks) / (nf * nf);
    let s2 = (ax.iter().sum::<f64>() / (nf * nf)) * (ay_sum / (nf * nf));
    let s3 = ax.iter().zip(ay).map(|(a, b)| a * b).sum::<f64>() / (nf * nf * nf);
    s1 + s2 - 2.0 * s3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extreme_finite_columns_keep_their_distance_correlation() {
        let near_max = [f64::MAX, f64::MAX / 2.0];
        assert_eq!(distance_correlation(&near_max, &near_max).to_bits(), 1.0_f64.to_bits());
        assert_eq!(DistanceY::new(&near_max).correlate(&near_max).to_bits(), 1.0_f64.to_bits());
        for scale in [1e-200, 1e-100, 1e100, 1e200] {
            let x = [-scale, 0.0, scale, 0.0];
            let y = [-1.0, 0.0, 1.0, 0.0];
            assert_eq!(distance_correlation(&x, &y).to_bits(), 1.0_f64.to_bits());
            assert_eq!(DistanceY::new(&x).correlate(&y).to_bits(), 1.0_f64.to_bits());
        }
    }

    #[test]
    fn extreme_nearby_values_preserve_distance_ratios() {
        let y = [-1.0, 0.0, 0.0, 1.0];
        let offsets = [0, 2, 2, 3];
        let expected = brute(&offsets.map(|i| i as f64), &y);
        for mantissa in [1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 1.875] {
            let origin = mantissa * 2.0_f64.powi(600);
            for sign in [-1.0, 1.0] {
                let x = offsets.map(|i| sign * f64::from_bits(origin.to_bits() + i));
                assert!((distance_correlation(&x, &y) - expected).abs() < 1e-14);
                assert!((DistanceY::new(&y).correlate(&x) - expected).abs() < 1e-14);
                assert!((DistanceY::new(&x).correlate(&y) - expected).abs() < 1e-14);
            }
        }
    }

    /// Definition: double-centre both `n × n` L1 distance matrices.
    fn brute(x: &[f64], y: &[f64]) -> f64 {
        let n = x.len();
        let centered = |s: &[f64]| {
            let mut a = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    a[i * n + j] = (s[i] - s[j]).abs();
                }
            }
            let row: Vec<f64> =
                (0..n).map(|i| (0..n).map(|j| a[i * n + j]).sum::<f64>() / n as f64).collect();
            let mean = row.iter().sum::<f64>() / n as f64;
            for i in 0..n {
                for j in 0..n {
                    a[i * n + j] = a[i * n + j] - row[i] - row[j] + mean;
                }
            }
            a
        };
        let (a, b) = (centered(x), centered(y));
        let nn = (n * n) as f64;
        let dxy: f64 = a.iter().zip(&b).map(|(p, q)| p * q).sum::<f64>() / nn;
        let dxx: f64 = a.iter().map(|p| p * p).sum::<f64>() / nn;
        let dyy: f64 = b.iter().map(|q| q * q).sum::<f64>() / nn;
        (dxy.max(0.0) / (dxx * dyy).sqrt()).sqrt()
    }

    fn series(n: usize, seed: u64, ties: bool) -> (Vec<f64>, Vec<f64>) {
        let mut rng = antecedent_core::CausalRng::from_seed(seed);
        let mut next = move || rng.next_f64() - 0.5;
        let x: Vec<f64> = (0..n)
            .map(|_| {
                let v = next() * 4.0;
                if ties { (v * 3.0).round() / 3.0 } else { v }
            })
            .collect();
        let y: Vec<f64> = x
            .iter()
            .map(|v| {
                let w = v * v + 0.3 * next();
                if ties { (w * 2.0).round() / 2.0 } else { w }
            })
            .collect();
        (x, y)
    }

    #[test]
    fn matches_the_double_centred_definition() {
        for (n, seed, ties) in
            [(5usize, 1u64, false), (17, 2, false), (40, 3, false), (17, 4, true), (40, 5, true)]
        {
            let (x, y) = series(n, seed, ties);
            let fast = distance_correlation(&x, &y);
            let slow = brute(&x, &y);
            assert!((fast - slow).abs() < 1e-12, "n={n} ties={ties}: fast={fast} brute={slow}");
        }
    }

    #[test]
    fn self_correlation_is_one_and_an_undefined_correlation_is_nan() {
        let (x, _) = series(30, 9, false);
        assert!((distance_correlation(&x, &x) - 1.0).abs() < 1e-12);
        // A series without spread has no distance correlation, as it has no Pearson correlation.
        assert!(distance_correlation(&x, &vec![2.0; 30]).is_nan());
        assert!(distance_correlation(&vec![2.0; 30], &x).is_nan());
        assert!(distance_correlation(&vec![1.0e6 + 0.1; 30], &x).is_nan());
        assert!(distance_correlation(&[1.0], &[2.0]).is_nan());
        assert!(distance_correlation(&[1.0, 2.0], &[3.0]).is_nan());
        assert!(distance_correlation(&[1.0, f64::NAN, 3.0], &[1.0, 2.0, 3.0]).is_nan());
        let prepared = DistanceY::new(&vec![2.0; 30]);
        assert!(!prepared.is_defined());
        assert!(prepared.correlate(&x).is_nan());
        assert!(DistanceY::new(&x).is_defined());
        assert!(DistanceY::new(&x).correlate(&vec![2.0; 30]).is_nan());
        // A score for a procedure that needs a number: no spread is independence, not a value
        // for the correlation, and a non-finite value stays undefined.
        assert_eq!(
            DistanceY::new(&x).correlate_or_zero_without_spread(&vec![2.0; 30]).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(prepared.correlate_or_zero_without_spread(&x).to_bits(), 0.0_f64.to_bits());
        assert!(prepared.correlate_or_zero_without_spread(&vec![f64::NAN; 30]).is_nan());
        assert!(
            DistanceY::new(&[1.0, f64::NAN]).correlate_or_zero_without_spread(&[1.0, 2.0]).is_nan()
        );
        assert_eq!(
            DistanceY::new(&x).correlate_or_zero_without_spread(&x).to_bits(),
            DistanceY::new(&x).correlate(&x).to_bits()
        );
    }

    #[test]
    fn series_far_from_zero_match_the_exact_rational_definition() {
        let frozen: serde_json::Value =
            serde_json::from_str(include_str!("../tests/oracle_data/dcor_offset_reference.json"))
                .unwrap();
        let column = |v: &serde_json::Value| -> Vec<f64> {
            v.as_array().unwrap().iter().map(|e| e.as_f64().unwrap()).collect()
        };
        for case in frozen["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let (x, y) = (column(&case["x"]), column(&case["y"]));
            let want: f64 = case["dcor"].as_str().unwrap().parse().unwrap();
            let direct = distance_correlation(&x, &y);
            assert!((direct - want).abs() < 1e-12, "{name}: direct {direct} vs exact {want}");
            let prepared = DistanceY::new(&y).correlate(&x);
            assert_eq!(prepared.to_bits(), direct.to_bits(), "{name}: prepared route");
        }
    }

    #[test]
    fn prepared_y_matches_distance_correlation_bits() {
        let pairs: Vec<(Vec<f64>, Vec<f64>)> = vec![
            series(5, 1, false),
            series(17, 2, false),
            series(40, 3, false),
            series(17, 4, true),
            series(40, 5, true),
            {
                let (x, _) = series(30, 9, false);
                let y = x.clone();
                (x, y)
            },
            {
                let (x, _) = series(30, 9, false);
                (x, vec![2.0; 30])
            },
            (vec![1.0, f64::NAN, 3.0], vec![1.0, 2.0, 3.0]),
            (vec![1.0, 2.0, 3.0], vec![1.0, f64::NAN, 3.0]),
            (vec![1.0], vec![2.0]),
            (vec![1.0, 2.0], vec![3.0]),
        ];
        for (x, y) in pairs {
            let prepared = DistanceY::new(&y);
            assert_eq!(prepared.correlate(&x).to_bits(), distance_correlation(&x, &y).to_bits());
            let (other, _) = series(y.len().max(2), 11, true);
            let other = if other.len() == y.len() { other } else { y.clone() };
            assert_eq!(
                prepared.correlate(&other).to_bits(),
                distance_correlation(&other, &y).to_bits()
            );
        }
    }
}
