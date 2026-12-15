//! Exact draws of integer counts: binomial, hypergeometric and multinomial.
//!
//! Resampling a table of discrete rows needs only the count of rows in each cell, and every
//! count has a known law: a bootstrap resample's cell counts are multinomial, a Bernoulli
//! thinning's are binomial, and a permutation's are hypergeometric. Each draw here inverts
//! the cumulative distribution with one uniform, walking outward from the mode, so it is
//! exact up to floating-point rounding of the probability mass function and costs about one
//! standard deviation of the law in steps, independent of the number of rows.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::CausalRng;

/// `ln(k!)`: exact products below 21, then the Stirling series (error below 1e-13).
fn ln_factorial(k: u64) -> f64 {
    if k < 21 {
        return (2..=k).map(|i| (i as f64).ln()).sum();
    }
    let x = k as f64;
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    x * x.ln() - x
        + 0.5 * (std::f64::consts::TAU * x).ln()
        + inv * (1.0 / 12.0 - inv2 * (1.0 / 360.0 - inv2 * (1.0 / 1260.0)))
}

/// `ln C(n, k)`.
fn ln_choose(n: u64, k: u64) -> f64 {
    ln_factorial(n) - ln_factorial(k) - ln_factorial(n - k)
}

/// Inverse CDF of an integer law on `lo..=hi` from one uniform `u`, summing probabilities
/// outward from `mode` (alternating up and down). `pmf_mode` is `P(mode)` and `ratio(k)` is
/// `P(k + 1) / P(k)` for `k` in `lo..hi`. Any fixed visiting order is a valid inversion.
fn invert_from_mode(
    (lo, hi, mode): (u64, u64, u64),
    pmf_mode: f64,
    ratio: impl Fn(u64) -> f64,
    u: f64,
) -> u64 {
    let mut cumulative = pmf_mode;
    if u < cumulative {
        return mode;
    }
    let (mut up, mut down) = (mode, mode);
    let (mut p_up, mut p_down) = (pmf_mode, pmf_mode);
    loop {
        let mut moved = false;
        if up < hi {
            p_up *= ratio(up);
            up += 1;
            cumulative += p_up;
            moved = true;
            if u < cumulative {
                return up;
            }
        }
        if down > lo {
            // P(down - 1) = P(down) / ratio(down - 1).
            p_down /= ratio(down - 1);
            down -= 1;
            cumulative += p_down;
            moved = true;
            if u < cumulative {
                return down;
            }
        }
        if !moved || (p_up <= 0.0 && p_down <= 0.0) {
            // Rounding left `u` above the summed mass: the heavier tail end.
            return if p_up >= p_down { up } else { down };
        }
    }
}

/// One draw from `Binomial(trials, p)`; `p` outside `[0, 1]` or `NaN` is clamped to the
/// nearest endpoint (`NaN` to 0).
#[must_use]
pub fn sample_binomial(rng: &mut CausalRng, trials: u64, p: f64) -> u64 {
    let p = if p.is_nan() { 0.0 } else { p.clamp(0.0, 1.0) };
    if trials == 0 || p <= 0.0 {
        return 0;
    }
    if p >= 1.0 {
        return trials;
    }
    let u = rng.next_f64();
    let odds = p / (1.0 - p);
    let n = trials as f64;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "The distribution mode is nonnegative, floored, and clamped to its support."
    )]
    let mode = (((n + 1.0) * p).floor() as u64).min(trials);
    // Subtracting two large log-factorials loses the entire small-mode
    // coefficient. Sum its factors directly when that cancellation is severe.
    let small_mode = mode.min(trials - mode);
    let log_choose = if trials >= (1_u64 << 32) && small_mode <= 64 {
        (0..small_mode).map(|i| ((trials - i) as f64).ln()).sum::<f64>() - ln_factorial(small_mode)
    } else {
        ln_choose(trials, mode)
    };
    let ln_pmf = log_choose + mode as f64 * p.ln() + (trials - mode) as f64 * (-p).ln_1p();
    invert_from_mode(
        (0, trials, mode),
        ln_pmf.exp(),
        |k| (trials - k) as f64 / (k + 1) as f64 * odds,
        u,
    )
}

/// One draw from the hypergeometric law: successes among `draws` items taken without
/// replacement from `population` items of which `successes` are marked. `successes` and
/// `draws` are clamped to `population`.
#[must_use]
pub fn sample_hypergeometric(
    rng: &mut CausalRng,
    population: u64,
    successes: u64,
    draws: u64,
) -> u64 {
    let (k, d) = (successes.min(population), draws.min(population));
    let lo = (k + d).saturating_sub(population);
    let hi = k.min(d);
    if lo == hi {
        return lo;
    }
    let u = rng.next_f64();
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "The distribution mode is nonnegative, floored, and clamped to its support."
    )]
    let mode = ((((d + 1) as f64 * (k + 1) as f64) / (population + 2) as f64).floor() as u64)
        .clamp(lo, hi);
    let ln_pmf =
        ln_choose(k, mode) + ln_choose(population - k, d - mode) - ln_choose(population, d);
    invert_from_mode(
        (lo, hi, mode),
        ln_pmf.exp(),
        |x| {
            ((k - x) as f64 * (d - x) as f64)
                / ((x + 1) as f64 * (population + x + 1 - k - d) as f64)
        },
        u,
    )
}

/// Fill `out` with one draw from `Multinomial(trials, weights / Σ weights)`.
///
/// Sequential conditional binomials in cell order; a cell of zero weight is always 0. Negative
/// and non-finite weights carry no mass. With no mass at all, `out` is all zeros.
pub fn sample_multinomial(rng: &mut CausalRng, trials: u64, weights: &[f64], out: &mut Vec<u64>) {
    out.clear();
    out.resize(weights.len(), 0);
    let mass = |w: f64| if w.is_finite() && w > 0.0 { w } else { 0.0 };
    let mut remaining_mass: f64 = weights.iter().map(|&w| mass(w)).sum();
    let mut remaining = trials;
    let Some(last) = weights.iter().rposition(|&w| mass(w) > 0.0) else {
        return;
    };
    for (cell, &w) in weights.iter().enumerate().take(last) {
        let w = mass(w);
        if remaining == 0 {
            break;
        }
        if w > 0.0 {
            let draw = sample_binomial(rng, remaining, w / remaining_mass);
            out[cell] = draw;
            remaining -= draw;
            remaining_mass -= w;
        }
    }
    out[last] = remaining;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pmf_binomial(n: u64, p: f64) -> Vec<f64> {
        (0..=n)
            .map(|k| (ln_choose(n, k) + k as f64 * p.ln() + (n - k) as f64 * (1.0 - p).ln()).exp())
            .collect()
    }

    fn pmf_hyper(pop: u64, k: u64, d: u64) -> Vec<f64> {
        (0..=d)
            .map(|x| {
                if x > k || d - x > pop - k {
                    0.0
                } else {
                    (ln_choose(k, x) + ln_choose(pop - k, d - x) - ln_choose(pop, d)).exp()
                }
            })
            .collect()
    }

    /// Pearson statistic of `draws` samples against `pmf` over cells with expected count >= 5.
    fn chi_square(pmf: &[f64], draws: &[u64]) -> (f64, usize) {
        let n = draws.len() as f64;
        let mut counts = vec![0.0_f64; pmf.len()];
        for &d in draws {
            counts[usize::try_from(d).expect("the sample fits the reference PMF")] += 1.0;
        }
        let (mut stat, mut cells) = (0.0, 0);
        let (mut tail_e, mut tail_o) = (0.0, 0.0);
        for (p, c) in pmf.iter().zip(&counts) {
            let e = p * n;
            if e >= 5.0 {
                stat += (c - e).powi(2) / e;
                cells += 1;
            } else {
                tail_e += e;
                tail_o += c;
            }
        }
        if tail_e >= 5.0 {
            stat += (tail_o - tail_e).powi(2) / tail_e;
            cells += 1;
        }
        (stat, cells.max(2) - 1)
    }

    fn assert_fits(stat: f64, dof: usize) {
        // 99.99th percentile bound of chi-square(dof) via the Wilson-Hilferty normal at z = 3.72.
        let d = dof as f64;
        let bound = d * (1.0 - 2.0 / (9.0 * d) + 3.72 * (2.0 / (9.0 * d)).sqrt()).powi(3);
        assert!(stat < bound, "chi-square {stat} over {dof} dof exceeds {bound}");
    }

    #[test]
    fn binomial_large_trials_small_mode_mass() {
        let n = 1_u64 << 45;
        let p = 2_f64.powi(-45);
        let expected = 0.367_879_441_171_447_55_f64;
        let mass = ((n as f64).ln() + p.ln() + (n - 1) as f64 * (-p).ln_1p()).exp();
        assert!((mass - expected).abs() < 2e-15);
        let mut rng = CausalRng::from_seed(267);
        assert_eq!(sample_binomial(&mut rng, n, p), 2);
    }

    #[test]
    fn binomial_matches_its_mass_function() {
        let mut rng = CausalRng::from_seed(11);
        for &(n, p) in &[(1_u64, 0.3), (12, 0.8), (700, 0.05), (2_800, 0.5), (40, 0.97)] {
            let draws: Vec<u64> = (0..60_000).map(|_| sample_binomial(&mut rng, n, p)).collect();
            let (stat, dof) = chi_square(&pmf_binomial(n, p), &draws);
            assert_fits(stat, dof);
        }
    }

    #[test]
    fn hypergeometric_matches_its_mass_function() {
        let mut rng = CausalRng::from_seed(12);
        for &(pop, k, d) in &[(10_u64, 4, 3), (700, 90, 350), (2_800, 1_400, 2_000), (50, 49, 25)] {
            let draws: Vec<u64> =
                (0..60_000).map(|_| sample_hypergeometric(&mut rng, pop, k, d)).collect();
            let (stat, dof) = chi_square(&pmf_hyper(pop, k, d), &draws);
            assert_fits(stat, dof);
        }
    }

    #[test]
    fn degenerate_laws_are_exact() {
        let mut rng = CausalRng::from_seed(1);
        assert_eq!(sample_binomial(&mut rng, 0, 0.5), 0);
        assert_eq!(sample_binomial(&mut rng, 9, 0.0), 0);
        assert_eq!(sample_binomial(&mut rng, 9, 1.0), 9);
        assert_eq!(sample_hypergeometric(&mut rng, 10, 0, 4), 0);
        assert_eq!(sample_hypergeometric(&mut rng, 10, 10, 4), 4);
        assert_eq!(sample_hypergeometric(&mut rng, 10, 7, 10), 7);
    }

    #[test]
    fn multinomial_conserves_trials_and_matches_each_margin() {
        let mut rng = CausalRng::from_seed(13);
        let weights = [3.0, 0.0, 1.0, 6.0];
        let mut out = Vec::new();
        let mut margin = Vec::new();
        for _ in 0..40_000 {
            sample_multinomial(&mut rng, 50, &weights, &mut out);
            assert_eq!(out.iter().sum::<u64>(), 50);
            assert_eq!(out[1], 0);
            margin.push(out[3]);
        }
        let (stat, dof) = chi_square(&pmf_binomial(50, 0.6), &margin);
        assert_fits(stat, dof);
    }
}
