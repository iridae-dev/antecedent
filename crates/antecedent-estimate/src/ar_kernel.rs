//! Autoregressive models of a score series and the Bartlett kernel bias they imply.
//!
//! The one owner of the autoregressive family every temporal dispersion correction
//! reads: the Kendall-corrected AR(1) lag-1 coefficient, the BIC-selected Yule–Walker
//! AR(q ≤ 4), the model autocorrelations, and the share of the model's long-run variance
//! that a Bartlett kernel keeps. The Bayesian long-run tempering
//! ([`crate::serial_dependence`]) prewhitens with the same fits; the frequentist
//! circular-block SEs (scalar Pulse / Sustained / mediation and the response bands) take
//! [`kernel_bias_factor`] from here, so one score gets one correction wherever it is
//! read.
//!
//! The circular-block bootstrap variance of a level is (asymptotically) the Bartlett
//! long-run variance of that level's influence series at bandwidth `ℓ`, the block
//! length. The Bartlett kernel misses `O(1/ℓ)` of a persistent influence's long-run
//! variance, a bias the fixed-b critical value does not repair: for an AR(1) ρ = 0.9
//! influence at `ℓ = 13` the kernel keeps 46% of the long-run variance. Lengthening
//! the block does not close the gap either — at `ℓ = n/3` the kernel keeps 82% but
//! the fixed-b interval was measured at 0.930 coverage of nominal 0.95 (n = 160) against
//! 0.954 at `ℓ = ⌈√n⌉` with the correction below — and it degrades the sup-t band,
//! which needs many blocks per replicate.
//!
//! [`kernel_bias_factor`] fits the influence with a Kendall-corrected AR(1) and a
//! BIC-selected AR(q ≤ 4), reads the fraction of the fitted model's long-run variance
//! the Bartlett kernel at `ℓ` keeps, and returns `1/√fraction` (never below 1). A weakly
//! dependent influence keeps a factor within 1% of 1; the factor is model-based, so it
//! does not carry the sampling noise of a wide-bandwidth long-run-variance estimate.
//! What the model does not see, the factor does not correct: a persistent component that
//! is a small share of the influence (an AR(1) ρ = 0.9 residual under omitted iid
//! treatment lags) is invisible to the fit at short `n`; the short-series warning, not
//! this factor, says the series is too short for the dependence.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Largest absolute autoregressive coefficient a fit reports (Andrews & Monahan 1992 cap
/// the AR(1) coefficient the same way, so a near-unit-root score cannot make the model
/// long-run variance unbounded).
pub(crate) const MAX_AR_RHO: f64 = 0.97;

/// Largest autoregressive order the fixed-capacity score-likelihood model carries.
pub(crate) const MAX_AR_ORDER: usize = 4;

/// Largest order of the BIC search over `n` rows by the Schwert rule `⌊12 (n/100)^{1/4}⌋`,
/// never below [`MAX_AR_ORDER`], so the model space grows with the sample.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the rule is a small non-negative real floored to an order below n"
)]
pub(crate) fn schwert_order(n: usize) -> usize {
    let rule = (12.0 * (n as f64 / 100.0).powf(0.25)).floor() as usize;
    rule.max(MAX_AR_ORDER)
}

/// Fewest rows on which a score model is fitted; shorter series keep factor 1.
const MIN_ROWS: usize = 8;

/// Size below which an autocorrelation tail is negligible for the model long-run variance.
const TAIL_TOLERANCE: f64 = 1e-12;

/// Lags an autocorrelation tail is summed to when it does not decay by itself.
///
/// A root closer to the unit circle than `1/rows` cannot be told from a unit root by `rows`
/// observations, and a geometric tail of ratio `1 − 1/rows` falls below [`TAIL_TOLERANCE`]
/// after `−ln(TAIL_TOLERANCE) · rows` lags. That bounds a near-unit-root fit by what the sample
/// can resolve instead of by a fixed lag count.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the product is a positive lag count far below usize::MAX for any resident sample"
)]
fn resolvable_lags(rows: usize) -> usize {
    (-TAIL_TOLERANCE.ln() * rows.max(1) as f64).ceil() as usize
}

/// Kernel-bias factor of one influence series at block length `block`:
/// `1/√f`, `f` the fraction of the fitted autoregression's long-run variance that the
/// Bartlett kernel at `block` keeps, `f = (1 + 2 Σ_{k<ℓ} (1 − k/ℓ) ρ_k) / (1 + 2 Σ_k ρ_k)`
/// with `ρ_k` the model autocorrelation. Two fits are read and the larger factor kept:
/// a Kendall-corrected AR(1) (`ρ̂ + (1 + 3ρ̂)/n`, capped at 0.97) and, when BIC selects
/// an order of at least 2 (Yule–Walker, `q` up to the Schwert order of the sample), that AR(q). A model with no positive
/// long-run excess, a constant or non-finite series, or fewer than 8 rows gives `1`.
#[must_use]
pub fn kernel_bias_factor(influence: &[f64], block: usize) -> f64 {
    let n = influence.len();
    if n < MIN_ROWS || block == 0 || influence.iter().any(|v| !v.is_finite()) {
        return 1.0;
    }
    let mean = influence.iter().sum::<f64>() / n as f64;
    let s: Vec<f64> = influence.iter().map(|v| v - mean).collect();
    let gamma0 = dot(&s, &s) / n as f64;
    if !gamma0.is_finite() || gamma0 <= 0.0 {
        return 1.0;
    }
    let mut fraction = 1.0_f64;
    let rho1 = kendall_rho(&s);
    if rho1 > 0.0 {
        fraction = fraction.min(bartlett_capture(&ar1_acf(rho1, block), block));
    }
    let model = bic_autoregression_to(&s, schwert_order(n));
    if model.phi.len() >= 2 {
        fraction = fraction.min(bartlett_capture(&model.acf(block), block));
    }
    if fraction.is_finite() && fraction > 0.0 && fraction < 1.0 {
        fraction.sqrt().recip()
    } else {
        1.0
    }
}

/// Fraction of the long-run variance `1 + 2 Σ_k ρ_k` (over the whole `acf`, `acf[0] = 1`)
/// that the Bartlett kernel at `block` keeps; `1` when the model carries no positive
/// long-run excess.
pub(crate) fn bartlett_capture(acf: &[f64], block: usize) -> f64 {
    let full = 1.0 + 2.0 * acf.iter().skip(1).sum::<f64>();
    let kept = 1.0
        + 2.0
            * acf
                .iter()
                .enumerate()
                .skip(1)
                .take(block.saturating_sub(1))
                .map(|(k, rho)| (1.0 - k as f64 / block as f64) * rho)
                .sum::<f64>();
    if !full.is_finite() || !kept.is_finite() || full <= 1.0 || kept <= 0.0 {
        1.0
    } else {
        (kept / full).min(1.0)
    }
}

/// Model autocorrelations `ρ_0 = 1, ρ_1, …` of an AR(1) with coefficient `rho`, summed
/// until the tail is negligible (at least `block` lags).
///
/// The tail is geometric, so it falls below [`TAIL_TOLERANCE`] after `ln(tol)/ln|ρ|` lags: the
/// sum stops there with no fixed lag count. A coefficient outside the stationary range has no
/// decaying tail to sum and keeps the lags the kernel reads.
pub(crate) fn ar1_acf(rho: f64, block: usize) -> Vec<f64> {
    let decay = rho.abs();
    let tail_lags = if decay > 0.0 && decay < 1.0 {
        // The ratio is positive and finite for a decaying coefficient.
        resolvable_decay_lags(decay)
    } else {
        0
    };
    let lag_limit = block.max(tail_lags).saturating_add(2);
    let mut acf = vec![1.0];
    let mut value = 1.0;
    for k in 1..lag_limit {
        value *= rho;
        if k > block && value.abs() < TAIL_TOLERANCE {
            break;
        }
        acf.push(value);
    }
    acf
}

/// Lags after which a geometric tail of ratio `decay` in `(0, 1)` is below [`TAIL_TOLERANCE`].
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the quotient is positive and, for a ratio below one, a lag count the tail loop reaches"
)]
fn resolvable_decay_lags(decay: f64) -> usize {
    (TAIL_TOLERANCE.ln() / decay.ln()).ceil() as usize
}

/// Bias-corrected lag-1 autocorrelation of a mean-zero series (Kendall 1954:
/// `E[ρ̂] ≈ ρ − (1 + 3ρ)/n`), clamped to `±MAX_AR_RHO`. The uncentred lag-1 moment is
/// the convention for OLS residuals and scores, which have mean zero.
pub(crate) fn kendall_rho(s: &[f64]) -> f64 {
    let (num, den) = if s.len() < 2 {
        (0.0, 0.0)
    } else {
        let lead = &s[..s.len() - 1];
        (dot(&s[1..], lead), dot(lead, lead))
    };
    let rho_hat = if den > 0.0 { num / den } else { 0.0 };
    (rho_hat + (1.0 + 3.0 * rho_hat) / s.len() as f64).clamp(-MAX_AR_RHO, MAX_AR_RHO)
}

/// Yule–Walker autoregression of a mean-zero series at a BIC-selected order.
#[derive(Clone, Debug, Default)]
pub(crate) struct Autoregression {
    /// Coefficients `φ₁ … φ_q` (empty for `q = 0`).
    pub(crate) phi: Vec<f64>,
    /// Sample autocorrelations `r_0 = 1, r_1 … r_q` (the model's own up to lag `q`).
    autocorrelation: Vec<f64>,
    /// Rows the model was fitted on; they bound how far a slowly decaying tail is resolvable.
    rows: usize,
}

impl Autoregression {
    /// Model autocorrelations extended by the AR recursion until the tail is negligible
    /// (at least `block` lags).
    pub(crate) fn acf(&self, block: usize) -> Vec<f64> {
        let q = self.phi.len();
        let mut rho = self.autocorrelation.clone();
        let lag_limit = block.saturating_add(resolvable_lags(self.rows)).max(q + 2);
        for k in (q + 1)..lag_limit {
            let next: f64 = self.phi.iter().enumerate().map(|(j, f)| f * rho[k - 1 - j]).sum();
            if !next.is_finite() {
                break;
            }
            rho.push(next);
            if k > block && rho[k + 1 - q..=k].iter().all(|r| r.abs() < TAIL_TOLERANCE) {
                break;
            }
        }
        rho
    }
}

/// Smallest relative innovation-variance shrink and level a Levinson step may leave: below it
/// the reduction is rounding noise and `ln(variance)` is not a usable BIC term.
const RELATIVE_VARIANCE_FLOOR: f64 = 64.0 * f64::EPSILON;

/// Levinson–Durbin fit of a mean-zero series `s` (uncentred autocovariances, the
/// convention of [`kendall_rho`]) with `q ≤ MAX_AR_ORDER` minimizing
/// `n ln σ̂²_q + q ln n`. The Toeplitz autocovariance is positive definite, so every
/// fitted model is stationary.
pub(crate) fn bic_autoregression(s: &[f64]) -> Autoregression {
    bic_autoregression_to(s, MAX_AR_ORDER)
}

/// [`bic_autoregression`] over orders up to `order_limit` (and `n - 2`).
#[allow(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "the comparison deliberately refuses unordered values"
)]
pub(crate) fn bic_autoregression_to(s: &[f64], order_limit: usize) -> Autoregression {
    let n = s.len();
    let max_order = order_limit.min(n.saturating_sub(2));
    // One bound covers every lag. Multiplication and the threshold scaling
    // are monotone on nonnegative magnitudes, including underflow.
    let peak = f64::from_bits(s.iter().map(|x| x.abs().to_bits()).max().unwrap_or(0));
    let threshold = (peak * peak) * 2f64.powi(-40);
    let mut gamma = vec![0.0; max_order + 1];
    let mut groups = gamma.chunks_exact_mut(4);
    for (group, values) in groups.by_ref().enumerate() {
        let sums = lag_products::<4>(s, group * 4, threshold);
        for (value, sum) in values.iter_mut().zip(sums) {
            *value = sum / n as f64;
        }
    }
    let remaining = groups.into_remainder();
    let first = max_order + 1 - remaining.len();
    for (offset, value) in remaining.iter_mut().enumerate() {
        *value = lag_products::<1>(s, first + offset, threshold)[0] / n as f64;
    }
    if gamma[0] <= 0.0 || !gamma[0].is_finite() {
        return Autoregression::default();
    }
    let nf = n as f64;
    let mut phi: Vec<f64> = Vec::new();
    let mut variance = gamma[0];
    let (mut best_bic, mut best) = (nf * variance.ln(), Vec::new());
    for order in 1..=max_order {
        let acc = gamma[order]
            - phi.iter().enumerate().map(|(j, f)| f * gamma[order - 1 - j]).sum::<f64>();
        let reflection = acc / variance;
        // Stop where the Levinson update would leave only rounding noise of the innovation
        // variance: `1 − reflection²` within a few ulps of zero (or a non-stationary step).
        if !reflection.is_finite() || 1.0 - reflection * reflection <= RELATIVE_VARIANCE_FLOOR {
            break;
        }
        let mut next: Vec<f64> =
            (0..order - 1).map(|j| phi[j] - reflection * phi[order - 2 - j]).collect();
        next.push(reflection);
        phi = next;
        variance *= 1.0 - reflection * reflection;
        if !(variance > RELATIVE_VARIANCE_FLOOR * gamma[0]) {
            break;
        }
        let bic = nf * variance.ln() + order as f64 * nf.ln();
        if bic < best_bic {
            best_bic = bic;
            best.clone_from(&phi);
        }
    }
    let autocorrelation = gamma[..=best.len()].iter().map(|g| g / gamma[0]).collect();
    Autoregression { phi: best, autocorrelation, rows: n }
}

// Adjacent lags share the left column. Keep each dot's four
// accumulators independent and finish its own partial block in order.
fn lag_products<const L: usize>(s: &[f64], first: usize, threshold: f64) -> [f64; L] {
    let common = (s.len() - first - (L - 1)) / 4 * 4;
    let mut sums = [[0.0; 4]; L];
    for (x, window) in s[..common].chunks_exact(4).zip(s[first..].windows(L + 3).step_by(4)) {
        for lag in 0..L {
            for lane in 0..4 {
                sums[lag][lane] += window[lag + lane] * x[lane];
            }
        }
    }
    std::array::from_fn(|offset| {
        let lag = first + offset;
        let mut acc = sums[offset];
        let mut end = common;
        if s.len() - lag - end >= 4 {
            for lane in 0..4 {
                acc[lane] += s[lag + end + lane] * s[end + lane];
            }
            end += 4;
        }
        let tail = s[lag + end..].iter().zip(&s[end..]).fold(0.0, |sum, (x, y)| sum + x * y);
        let ordinary = (acc[0] + acc[1]) + (acc[2] + acc[3]) + tail;
        if ordinary.is_finite() && ordinary.abs() >= threshold {
            ordinary
        } else {
            dot(&s[lag..], s)
        }
    })
}

/// Dot product over the common length of `a` and `b` with four independent
/// accumulators (the score HAC passes are otherwise latency-bound on one
/// floating-point chain).
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0_f64; 4];
    // Nonnegative binary64 bit patterns have unsigned magnitude order.
    // Keep an independent maximum per sum lane. A nonfinite product
    // necessarily makes the ordinary sum nonfinite and takes the fallback.
    let mut maxima = [0_u64; 4];
    let (head_a, tail_a) = a.split_at(n - n % 4);
    let (head_b, tail_b) = b.split_at(n - n % 4);
    for (ca, cb) in head_a.chunks_exact(4).zip(head_b.chunks_exact(4)) {
        for k in 0..4 {
            let product = ca[k] * cb[k];
            acc[k] += product;
            maxima[k] = maxima[k].max(product.abs().to_bits());
        }
    }
    let mut largest = maxima[0].max(maxima[1]).max(maxima[2].max(maxima[3]));
    let mut tail = 0.0_f64;
    for (u, v) in tail_a.iter().zip(tail_b) {
        let product = u * v;
        tail += product;
        largest = largest.max(product.abs().to_bits());
    }
    let max_term = f64::from_bits(largest);
    let ordinary = (acc[0] + acc[1]) + (acc[2] + acc[3]) + tail;
    // A dot that still carries 40 bits beside its largest product is the ordinary
    // four-lane sum. Only a cancelled or overflowing product is recomputed.
    if ordinary.is_finite() && (max_term == 0.0 || ordinary.abs() >= max_term * 2f64.powi(-40)) {
        return ordinary;
    }
    let max_a = a.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let max_b = b.iter().map(|value| value.abs()).fold(0.0, f64::max);
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the product exponent is clamped to [-600, 600] before it is cast"
    )]
    let shift = |magnitude: f64| {
        if magnitude.is_finite() && magnitude > 0.0 {
            magnitude.log2().floor().clamp(-600.0, 600.0) as i32
        } else {
            0
        }
    };
    let (shift_a, shift_b) = (shift(max_a), shift(max_b));
    let (scale_a, scale_b) = (2.0_f64.powi(-shift_a), 2.0_f64.powi(-shift_b));
    let mut compensated = antecedent_kernels::numeric::CompensatedSum::default();
    for (u, v) in a.iter().zip(b) {
        compensated.add((u * scale_a) * (v * scale_b));
    }
    let restored = compensated.total() * 2.0_f64.powi(shift_a + shift_b);
    if restored.is_finite() { restored } else { ordinary }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_lags_preserve_the_per_product_guard() {
        for scale in [0.0, 1e-250, 1.0, 1e140, 1e250] {
            let series =
                [scale, -scale, -scale, scale, scale, scale * 1e-15, -scale, scale].repeat(4);
            let threshold = (scale * scale) * 2f64.powi(-40);
            for n in 1..=series.len() {
                let x = &series[..n];
                for first in 0..n.saturating_sub(3) {
                    let group = lag_products::<4>(x, first, threshold);
                    for (offset, value) in group.into_iter().enumerate() {
                        assert_eq!(value.to_bits(), dot(&x[first + offset..], x).to_bits());
                    }
                }
                for lag in 0..n {
                    assert_eq!(
                        lag_products::<1>(x, lag, threshold)[0].to_bits(),
                        dot(&x[lag..], x).to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn dot_matches_the_four_lane_sum_until_products_cancel() {
        let a = [0.2, -1.4, 3.0, 0.5];
        let b = [1.0, 0.3, -0.2, 4.0];
        let mut lane = [0.0; 4];
        for (k, (u, v)) in a.iter().zip(b).enumerate() {
            lane[k] += u * v;
        }
        let naive = (lane[0] + lane[1]) + (lane[2] + lane[3]);
        assert_eq!(dot(&a, &b).to_bits(), naive.to_bits());

        let shift = 2.0_f64.powi(520);
        let cancelled = [shift, 1.0, -shift];
        let ones = [1.0, 1.0, 1.0];
        let recovered = dot(&cancelled, &ones);
        assert!(recovered.is_finite(), "{recovered}");
        assert!((recovered - 1.0).abs() < 1e-6, "{recovered}");
    }

    #[test]
    fn schwert_order_grows_with_the_sample_and_never_drops_below_the_floor() {
        assert_eq!(schwert_order(1), MAX_AR_ORDER);
        assert_eq!(schwert_order(8), 6);
        assert_eq!(schwert_order(100), 12);
        assert!(schwert_order(10_000) > schwert_order(100));
    }

    /// Deterministic AR(1) series with Gaussian innovations (Box–Muller on splitmix64).
    fn gaussian_series(n: usize, rho: f64, seed: u64) -> Vec<f64> {
        let mut state = seed;
        let mut next = || crate::splitmix::splitmix64_unit(&mut state);
        let mut out = Vec::with_capacity(n);
        let mut previous = 0.0;
        for _ in 0..n {
            let (u, v) = (next().max(1e-12), next());
            let innovation = (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos();
            previous = rho * previous + innovation;
            out.push(previous);
        }
        out
    }

    #[test]
    fn bartlett_capture_matches_the_ar1_closed_form() {
        // AR(1) ρ: full ratio (1+ρ)/(1−ρ); kept 1 + 2 Σ_{k<ℓ} (1 − k/ℓ) ρ^k.
        let (rho, block) = (0.9_f64, 13_usize);
        let full = (1.0 + rho) / (1.0 - rho);
        let kept = 1.0
            + 2.0
                * (1..block)
                    .map(|k| (1.0 - k as f64 / block as f64) * rho.powf(k as f64))
                    .sum::<f64>();
        let acf = ar1_acf(rho, block);
        assert!((bartlett_capture(&acf, block) - kept / full).abs() < 1e-9);
        assert!((kept / full - 0.456).abs() < 0.01, "{}", kept / full);
        // No positive excess: the kernel keeps everything.
        assert!((bartlett_capture(&[1.0, -0.3, 0.09], 5) - 1.0).abs() < 1e-12);
        assert!((bartlett_capture(&[1.0], 5) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_autocorrelation_tail_stops_at_its_decay_or_at_what_the_sample_resolves() {
        // A decaying AR(1) stops where its geometric tail is negligible: no fixed lag count.
        let acf = ar1_acf(0.97, 10);
        assert!(acf.len() > 900 && acf.len() < 920, "{}", acf.len());
        assert!(acf.last().unwrap().abs() >= TAIL_TOLERANCE * 0.97);
        // A coefficient with no decaying tail keeps just the lags the kernel reads.
        assert_eq!(ar1_acf(1.0, 10).len(), 12);
        // A near-unit-root autoregression is summed only as far as its sample resolves.
        let near_unit = |rows| Autoregression {
            phi: vec![1.0 - 1e-9],
            autocorrelation: vec![1.0, 1.0 - 1e-9],
            rows,
        };
        let short = near_unit(100).acf(10);
        assert!(short.len() <= 10 + resolvable_lags(100) + 2, "{}", short.len());
        let long = near_unit(400).acf(10);
        assert!(long.len() > short.len(), "more rows resolve a longer tail");
    }

    #[test]
    fn kernel_bias_factor_is_near_one_for_white_noise_and_large_for_persistence() {
        let white = gaussian_series(400, 0.0, 3);
        let f0 = kernel_bias_factor(&white, 20);
        assert!((1.0..1.03).contains(&f0), "white noise factor {f0}");
        let persistent = gaussian_series(400, 0.9, 5);
        let f9 = kernel_bias_factor(&persistent, 20);
        // True capture at ℓ = 20 is 0.58: factor about 1.3.
        assert!((1.15..1.6).contains(&f9), "persistent factor {f9}");
        assert!(kernel_bias_factor(&persistent, 400) < f9, "longer blocks keep more");
        // Negative dependence, constants, short and non-finite series keep 1.
        let alternating: Vec<f64> = (0..100).map(|t| if t % 2 == 0 { 1.0 } else { -1.0 }).collect();
        assert!((kernel_bias_factor(&alternating, 10) - 1.0).abs() < 1e-12);
        assert!((kernel_bias_factor(&[2.0; 50], 5) - 1.0).abs() < 1e-12);
        assert!((kernel_bias_factor(&persistent[..6], 2) - 1.0).abs() < 1e-12);
        assert!(
            (kernel_bias_factor(&[1.0, f64::NAN, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 2) - 1.0).abs()
                < 1e-12
        );
    }

    #[test]
    fn bic_autoregression_recovers_an_ar2_and_its_acf_follows_the_recursion() {
        let (a, b) = (0.3_f64, 0.5_f64);
        let mut state = 0.0;
        let mut prev = 0.0;
        let mut white = gaussian_series(4_500, 0.0, 11).into_iter();
        let series: Vec<f64> = (0..4_500)
            .map(|_| {
                let next = a * state + b * prev + white.next().unwrap();
                prev = state;
                state = next;
                next
            })
            .skip(500)
            .collect();
        let mean = series.iter().sum::<f64>() / series.len() as f64;
        let centered: Vec<f64> = series.iter().map(|v| v - mean).collect();
        let fit = bic_autoregression(&centered);
        assert_eq!(fit.phi.len(), 2, "{fit:?}");
        assert!((fit.phi[0] - a).abs() < 0.06 && (fit.phi[1] - b).abs() < 0.06, "{fit:?}");
        let acf = fit.acf(10);
        for k in 3..acf.len() {
            let recursion = fit.phi[0] * acf[k - 1] + fit.phi[1] * acf[k - 2];
            assert!((acf[k] - recursion).abs() < 1e-12);
        }
        // The AR(2) model sees dependence the AR(1) fit under-reads: its factor is larger.
        let ar1_only = bartlett_capture(&ar1_acf(kendall_rho(&centered), 20), 20);
        let ar2 = bartlett_capture(&fit.acf(20), 20);
        assert!(ar2 < ar1_only, "AR(2) capture {ar2} vs AR(1) {ar1_only}");
        assert!(kernel_bias_factor(&centered, 20) >= ar2.sqrt().recip() - 1e-12);
    }

    /// The factor of a known AR(1) is the closed form `1/√f` with `f` the kernel's
    /// share of `(1 + ρ)/(1 − ρ)`; a long exact-AR(1) sample recovers it.
    #[test]
    fn kernel_bias_factor_matches_the_ar1_closed_form_on_a_long_sample() {
        let (rho, block) = (0.8_f64, 10_usize);
        let series = gaussian_series(20_000, rho, 21);
        let full = (1.0 + rho) / (1.0 - rho);
        let kept = 1.0
            + 2.0
                * (1..block)
                    .map(|k| (1.0 - k as f64 / block as f64) * rho.powf(k as f64))
                    .sum::<f64>();
        let truth = (full / kept).sqrt();
        let factor = kernel_bias_factor(&series, block);
        assert!((factor - truth).abs() < 0.06 * truth, "factor {factor} vs closed form {truth}");
    }

    /// Kendall (1954): `ρ̂ + (1 + 3ρ̂)/n`. A geometric series with ratio 0.2 has raw
    /// lag-1 moment ratio exactly 0.2, so with `n = 20` the corrected coefficient is
    /// `0.2 + 1.6/20 = 0.28`; a near-unit-root reading is capped at 0.97.
    #[test]
    fn kendall_rho_applies_the_small_sample_correction_and_the_cap() {
        let geometric: Vec<f64> = (0..20).map(|t| 0.2_f64.powi(t)).collect();
        assert!((kendall_rho(&geometric) - 0.28).abs() < 1e-12);
        let ramp: Vec<f64> = (0..50).map(f64::from).collect();
        assert!((kendall_rho(&ramp) - MAX_AR_RHO).abs() < 1e-12);
    }
}
