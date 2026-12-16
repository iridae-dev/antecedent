//! Group-sequential boundaries by alpha spending, and stage-wise crossing
//! probabilities, from the canonical joint distribution of the interim
//! statistics.
//!
//! With information fractions `t_1 < ... < t_K <= 1`, the standardized
//! statistics of a randomized comparison with independent increments are
//! jointly normal with `Z_k ~ N(theta sqrt(t_k), 1)` and
//! `Cov(Z_j, Z_k) = sqrt(t_j / t_k)` for `j <= k` (Jennison and Turnbull 2000,
//! ch. 3). A spending function `alpha*(t)` (Lan and `DeMets` 1983) fixes the
//! probability of first crossing at look `k` under `theta = 0` to be
//! `alpha*(t_k) - alpha*(t_{k-1})`. The boundaries are found by the recursive
//! integration of Armitage, `McPherson` and Rowe (1969): the sub-density of
//! `Z_k` on the continuation region is the convolution of the sub-density of
//! `Z_{k-1}` with the normal transition
//! `Z_k | Z_{k-1} = u ~ N(u sqrt(t_{k-1} / t_k), (t_k - t_{k-1}) / t_k)`.
//! The continuation probability of a candidate boundary is then a finite sum
//! over the previous stage's quadrature nodes of normal cumulative
//! probabilities, and the boundary solves a monotone equation by bisection.
//!
//! The spending functions are the O'Brien-Fleming-type function
//! `2 - 2 Phi(z_{alpha/2} / sqrt(t))` and the Pocock-type function
//! `alpha ln(1 + (e - 1) t)`. `alpha` is the total error spent by the rule:
//! for two-sided symmetric boundaries the probability of any crossing, for
//! one-sided boundaries the probability of an upper crossing.
//!
//! Information fractions are the actual fractions at which looks happen, so
//! unplanned look times spend alpha by the realized information (the
//! Lan-`DeMets` property). The guarantee is one of the independent-increment
//! model: a design whose assignment adapts to outcomes does not have
//! independent increments, and this module claims nothing for it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_kernels::{norm_cdf, norm_inv, norm_pdf, norm_sf};

use super::{AdaptiveInferenceError as Error, composite_rule, panel_rule};

/// Most interim looks one rule accepts.
pub const MAX_LOOKS: usize = 20;

const LOWER_TRUNCATION: f64 = -9.0;
const PANEL_WIDTH: f64 = 0.5;
/// Panel width as a multiple of the narrowest transition scale it must resolve.
const PANELS_PER_TRANSITION_SD: f64 = 1.5;
/// Most panels one stage's continuation region may be cut into. Looks so close that resolving
/// their transition needs more are refused: the density would otherwise be summed over nodes
/// spaced wider than the Gaussian transition between the looks, with an error that grows as
/// the looks approach each other.
const MAX_STAGE_PANELS: f64 = 400.0;
const BISECTIONS: usize = 100;
const BRACKET_HIGH: f64 = 12.0;
const BRACKET_LOW_ONE_SIDED: f64 = -8.5;
const BRACKET_WIDTH: f64 = 1e-14;
const STAGEWISE_BRACKET: f64 = 20.0;

/// How alpha is spent over the information fractions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SpendingFunction {
    /// `2 - 2 Phi(z_{alpha/2} / sqrt(t))`: little alpha early.
    OBrienFlemingType,
    /// `alpha ln(1 + (e - 1) t)`: alpha spread nearly evenly.
    PocockType,
}

impl SpendingFunction {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OBrienFlemingType => "obrien_fleming_type",
            Self::PocockType => "pocock_type",
        }
    }

    /// Cumulative alpha spent at information fraction `fraction` in `(0, 1]`
    /// for total error `alpha`.
    #[must_use]
    pub fn spend(self, fraction: f64, alpha: f64) -> f64 {
        match self {
            Self::OBrienFlemingType => {
                let z = norm_inv(1.0 - alpha / 2.0);
                2.0 * norm_sf(z / fraction.sqrt())
            }
            Self::PocockType => alpha * (1.0 + (std::f64::consts::E - 1.0) * fraction).ln(),
        }
    }
}

/// Which crossings stop the trial for efficacy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Sidedness {
    /// Stop when `Z_k >= c_k`.
    OneSidedUpper,
    /// Stop when `|Z_k| >= c_k`.
    TwoSidedSymmetric,
}

impl Sidedness {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OneSidedUpper => "one_sided_upper",
            Self::TwoSidedSymmetric => "two_sided_symmetric",
        }
    }
}

/// Efficacy boundaries and the alpha they spend.
#[derive(Clone, Debug, PartialEq)]
pub struct Boundaries {
    /// Critical value `c_k` on the standardized statistic at each look.
    pub critical: Vec<f64>,
    /// Cumulative alpha spent through each look.
    pub cumulative_spend: Vec<f64>,
    /// Alpha spent at each look alone.
    pub spend_increments: Vec<f64>,
}

fn check_fractions(fractions: &[f64]) -> Result<(), Error> {
    if fractions.is_empty() || fractions.len() > MAX_LOOKS {
        return Err(Error::Shape("a group-sequential rule has between 1 and 20 looks"));
    }
    let mut previous = 0.0;
    for &fraction in fractions {
        if !(fraction.is_finite() && fraction > previous && fraction <= 1.0) {
            return Err(Error::InvalidParameter(
                "information fractions must be strictly increasing in (0, 1]",
            ));
        }
        previous = fraction;
    }
    Ok(())
}

/// Continuation-region sub-density of the statistic at one look, on nodes.
struct Stage {
    fraction: f64,
    means: Vec<f64>,
    masses: Vec<f64>,
    sd: f64,
    mass: f64,
}

struct Recursion<'a> {
    fractions: &'a [f64],
    sidedness: Sidedness,
    drift: f64,
    rule: (Vec<f64>, Vec<f64>),
    stage: Option<Stage>,
}

impl<'a> Recursion<'a> {
    fn new(fractions: &'a [f64], sidedness: Sidedness, drift: f64) -> Self {
        Self { fractions, sidedness, drift, rule: panel_rule(), stage: None }
    }

    /// Probability of stopping at look `k` for the first time, given the
    /// candidate critical value.
    fn crossing(&self, k: usize, critical: f64) -> f64 {
        self.side_crossing(k, critical, false)
    }

    /// Probability of continuing to look `k` and then crossing upward, for a
    /// symmetric two-sided rule (or of crossing, for a one-sided rule) at the
    /// candidate critical value; with `upper_only` false, of crossing on
    /// either side.
    fn side_crossing(&self, k: usize, critical: f64, upper_only: bool) -> f64 {
        let t = self.fractions[k];
        let both = self.sidedness == Sidedness::TwoSidedSymmetric && !upper_only;
        match &self.stage {
            None => {
                let mean = self.drift * t.sqrt();
                if both {
                    norm_cdf(-critical - mean) + norm_sf(critical - mean)
                } else {
                    norm_sf(critical - mean)
                }
            }
            Some(previous) => {
                let sd = previous.sd;
                let mut continuing = 0.0;
                if both && self.drift == 0.0 {
                    // Mirrored nodes often yield exactly opposite rounded
                    // arguments. For x >= 1 the split erfc path returns
                    // (2 - mag)/2 at x and mag/2 at -x. Scaling by two
                    // is exact here (subnormal tails round the upper to 1).
                    // Never recover a small probability by subtraction.
                    let lower: Vec<_> = previous
                        .means
                        .iter()
                        .map(|&m| {
                            let x = (-critical - m) / sd;
                            (x, norm_cdf(x))
                        })
                        .collect();
                    for (i, (&mean, &mass)) in
                        previous.means.iter().zip(&previous.masses).enumerate()
                    {
                        let x = (critical - mean) / sd;
                        let (mirror, tail) = lower[lower.len() - 1 - i];
                        let upper = if x >= 1.0 && x.to_bits() == (-mirror).to_bits() {
                            1.0 - tail
                        } else {
                            norm_cdf(x)
                        };
                        continuing += mass * (upper - lower[i].1);
                    }
                    return previous.mass - continuing;
                }
                for (&mean, &mass) in previous.means.iter().zip(&previous.masses) {
                    // At nine standard deviations the omitted upper
                    // tail is below 1.2e-19, far inside the rounding bin
                    // of 1. Negative tails still use the split erfc path.
                    let cdf = |x: f64| if x >= 9.0 { 1.0 } else { norm_cdf(x) };
                    let upper = cdf((critical - mean) / sd);
                    let lower = if both { cdf((-critical - mean) / sd) } else { 0.0 };
                    continuing += mass * (upper - lower);
                }
                previous.mass - continuing
            }
        }
    }

    /// Replace the stored stage by the sub-density of look `k` on the
    /// continuation region implied by `critical`.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the panel count is a positive ceiling of a region at most a few tens wide"
    )]
    fn advance(&mut self, k: usize, critical: f64) -> Result<(), Error> {
        let t = self.fractions[k];
        let (lo, hi) = match self.sidedness {
            Sidedness::OneSidedUpper => (LOWER_TRUNCATION - self.drift.abs(), critical),
            Sidedness::TwoSidedSymmetric => (-critical, critical),
        };
        // The density of this stage has a Gaussian edge of scale `sqrt(dt / t)` from the
        // transition into it, and it is summed against the transition out of it, whose scale in
        // this stage's variable is `sqrt(dt_next / t)`: the panels must resolve the narrower.
        let mut scale = f64::INFINITY;
        if let Some(previous) = &self.stage {
            scale = scale.min(((t - previous.fraction) / t).sqrt());
        }
        if let Some(&next) = self.fractions.get(k + 1) {
            scale = scale.min(((next - t) / t).sqrt());
        }
        let width = PANEL_WIDTH.min(PANELS_PER_TRANSITION_SD * scale);
        let wanted = ((hi - lo) / width).ceil().max(1.0);
        if !wanted.is_finite() || wanted > MAX_STAGE_PANELS {
            return Err(Error::Limit("information fractions too close for the quadrature"));
        }
        let panels = wanted as usize;
        let (nodes, weights) = composite_rule(&self.rule, lo, hi, panels);
        let density: Vec<f64> = match &self.stage {
            None => {
                let mean = self.drift * t.sqrt();
                nodes.iter().map(|&z| norm_pdf(z - mean)).collect()
            }
            Some(previous) => {
                let sd = previous.sd;
                // At |x| >= 40 the exponent in norm_pdf is <= -800,
                // below binary64 rounding to zero. Test the actual rounded
                // argument, retaining the tails all the way through subnormals.
                let narrow = previous.means.is_sorted()
                    && previous.masses.iter().all(|&m| m.is_finite() && !m.is_sign_negative())
                    && previous.means.iter().all(|m| m.is_finite())
                    && sd > 0.0
                    && previous
                        .means
                        .last()
                        .zip(previous.means.first())
                        .is_some_and(|(hi, lo)| hi - lo > 40.0 * sd);
                nodes
                    .iter()
                    .map(|&z| {
                        let range = if narrow && z.is_finite() {
                            let start = previous.means.partition_point(|&m| (z - m) / sd >= 40.0);
                            let end = previous.means.partition_point(|&m| (z - m) / sd > -40.0);
                            start..end
                        } else {
                            0..previous.means.len()
                        };
                        let skipped = range.len() < previous.means.len();
                        let sum = previous.means[range.clone()]
                            .iter()
                            .zip(&previous.masses[range])
                            .map(|(&mean, &mass)| mass * norm_pdf((z - mean) / sd) / sd)
                            .sum::<f64>();
                        if skipped { sum + 0.0 } else { sum }
                    })
                    .collect()
            }
        };
        // A stage is only built when another look follows. Its transition
        // is fixed across all bisections and all next-stage density nodes.
        let next = self.fractions[k + 1];
        let dt = next - t;
        let sd = (dt / next).sqrt();
        let ratio = (t / next).sqrt();
        let shift = self.drift * dt / next.sqrt();
        let mut means = nodes;
        for u in &mut means {
            *u = *u * ratio + shift;
        }
        let mut masses = weights;
        for (w, g) in masses.iter_mut().zip(density) {
            *w *= g;
        }
        let mass = masses.iter().sum();
        self.stage = Some(Stage { fraction: t, means, masses, sd, mass });
        Ok(())
    }

    fn solve(&self, k: usize, target: f64) -> Result<f64, Error> {
        let (mut low, mut high) = match self.sidedness {
            Sidedness::OneSidedUpper => (BRACKET_LOW_ONE_SIDED, BRACKET_HIGH),
            Sidedness::TwoSidedSymmetric => (0.0, BRACKET_HIGH),
        };
        if self.crossing(k, low) < target {
            return Err(Error::Numerical(
                "the alpha spent at a look exceeds the probability of continuing to it",
            ));
        }
        if self.crossing(k, high) > target {
            return Err(Error::Numerical("a boundary lies above 12 standard errors"));
        }
        for _ in 0..BISECTIONS {
            let mid = 0.5 * (low + high);
            if self.crossing(k, mid) > target {
                low = mid;
            } else {
                high = mid;
            }
            if high - low < BRACKET_WIDTH {
                break;
            }
        }
        Ok(0.5 * (low + high))
    }
}

/// Efficacy boundaries that spend `alpha` over `fractions` by `spending`.
///
/// # Errors
/// Fractions that are not strictly increasing in `(0, 1]`, more than
/// [`MAX_LOOKS`] looks, `alpha` outside `(0, 1)`, a look that spends no alpha,
/// a boundary outside the search bracket, or cancellation.
pub fn boundaries(
    fractions: &[f64],
    alpha: f64,
    spending: SpendingFunction,
    sidedness: Sidedness,
    cancelled: &dyn Fn() -> bool,
) -> Result<Boundaries, Error> {
    check_fractions(fractions)?;
    if !(alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
        return Err(Error::InvalidParameter("the total alpha must lie in (0, 1)"));
    }
    let mut recursion = Recursion::new(fractions, sidedness, 0.0);
    let mut critical = Vec::with_capacity(fractions.len());
    let mut cumulative_spend = Vec::with_capacity(fractions.len());
    let mut spend_increments = Vec::with_capacity(fractions.len());
    let mut previous = 0.0;
    for (k, &fraction) in fractions.iter().enumerate() {
        if cancelled() {
            return Err(Error::Cancelled);
        }
        let cumulative = spending.spend(fraction, alpha);
        let increment = cumulative - previous;
        if !(increment.is_finite() && increment > 0.0) {
            return Err(Error::InvalidParameter("a look must spend a positive amount of alpha"));
        }
        let c = recursion.solve(k, increment)?;
        if k + 1 < fractions.len() {
            recursion.advance(k, c)?;
        }
        critical.push(c);
        cumulative_spend.push(cumulative);
        spend_increments.push(increment);
        previous = cumulative;
    }
    Ok(Boundaries { critical, cumulative_spend, spend_increments })
}

/// Probability of stopping for efficacy at each look for the first time,
/// when the standardized drift is `drift` (`Z_k ~ N(drift sqrt(t_k), 1)`).
///
/// With `drift = 0` the entries are the alpha increments the boundaries were
/// built to spend; with a positive drift their sum is the power of the rule.
///
/// # Errors
/// Invalid fractions, a non-finite drift or boundary, a mismatch of lengths,
/// or cancellation.
pub fn crossing_probabilities(
    fractions: &[f64],
    critical: &[f64],
    sidedness: Sidedness,
    drift: f64,
    cancelled: &dyn Fn() -> bool,
) -> Result<Vec<f64>, Error> {
    check_fractions(fractions)?;
    if critical.len() != fractions.len() {
        return Err(Error::Shape("one critical value per look"));
    }
    if !drift.is_finite() || critical.iter().any(|c| !c.is_finite()) {
        return Err(Error::InvalidParameter("drift and critical values must be finite"));
    }
    if sidedness == Sidedness::TwoSidedSymmetric && critical.iter().any(|c| *c < 0.0) {
        return Err(Error::InvalidParameter("symmetric critical values are nonnegative"));
    }
    let mut recursion = Recursion::new(fractions, sidedness, drift);
    let mut out = Vec::with_capacity(fractions.len());
    for (k, &c) in critical.iter().enumerate() {
        if cancelled() {
            return Err(Error::Cancelled);
        }
        out.push(recursion.crossing(k, c));
        if k + 1 < fractions.len() {
            recursion.advance(k, c)?;
        }
    }
    Ok(out)
}

/// One observed stopped statistic of a group-sequential trial.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StagewiseLook {
    /// Zero-based look at which the trial ended (stopped or ran out).
    pub look: usize,
    /// The standardized statistic at that look.
    pub statistic: f64,
}

/// Stagewise-ordering upper p-value of an observed stopped statistic at the
/// standardized drift `drift`: the probability, under `Z_k ~ N(drift
/// sqrt(t_k), 1)`, of stopping upward at an earlier look, or of continuing to
/// the observed look and there exceeding the observed statistic.
///
/// For a symmetric two-sided rule the earlier crossings counted are the upward
/// ones only. The lower tail is this function evaluated at `-drift` and `-statistic`
/// (the rule is symmetric).
///
/// # Errors
/// Invalid fractions, a boundary or statistic that is not finite, a look
/// outside the fractions, or cancellation.
pub fn stagewise_upper_p_value(
    fractions: &[f64],
    critical: &[f64],
    sidedness: Sidedness,
    observed: StagewiseLook,
    drift: f64,
    cancelled: &dyn Fn() -> bool,
) -> Result<f64, Error> {
    check_fractions(fractions)?;
    if critical.len() != fractions.len() {
        return Err(Error::Shape("one critical value per look"));
    }
    if observed.look >= fractions.len() {
        return Err(Error::Shape("the observed look is outside the declared looks"));
    }
    if !(drift.is_finite() && observed.statistic.is_finite())
        || critical.iter().any(|c| !c.is_finite())
    {
        return Err(Error::InvalidParameter("drift, statistic and critical values must be finite"));
    }
    let mut recursion = Recursion::new(fractions, sidedness, drift);
    let mut p = 0.0;
    for (k, &bound) in critical.iter().enumerate().take(observed.look + 1) {
        if cancelled() {
            return Err(Error::Cancelled);
        }
        if k == observed.look {
            p += recursion.side_crossing(k, observed.statistic, true);
        } else {
            p += recursion.side_crossing(k, bound, true);
            recursion.advance(k, bound)?;
        }
    }
    Ok(p.clamp(0.0, 1.0))
}

/// Median-unbiased estimate and confidence limits of the standardized drift
/// from the stagewise ordering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StagewiseInference {
    /// The drift at which the upper p-value is one half.
    pub median_unbiased: f64,
    /// Lower confidence limit: the drift at which the upper p-value is
    /// `1 - level` over two.
    pub lower: f64,
    /// Upper confidence limit.
    pub upper: f64,
    /// Upper p-value at drift zero (the one-sided test of no effect).
    pub p_value_at_null: f64,
}

/// Stagewise-ordered inference for the drift of an observed stopped
/// statistic, at two-sided `level` (for example 0.95).
///
/// Jennison and Turnbull (2000, ch. 8): the upper p-value is increasing in
/// the drift, so the limits solve `p(theta) = (1 - level) / 2` and
/// `p(theta) = 1 - (1 - level) / 2` by bisection and the median-unbiased
/// estimate solves `p(theta) = 1/2`. The inference is for the
/// independent-increment normal model of the boundaries.
///
/// # Errors
/// As [`stagewise_upper_p_value`], a `level` outside `(0, 1)`, or a root
/// outside the search bracket of plus or minus twenty standard errors.
pub fn stagewise_inference(
    fractions: &[f64],
    critical: &[f64],
    sidedness: Sidedness,
    observed: StagewiseLook,
    level: f64,
    cancelled: &dyn Fn() -> bool,
) -> Result<StagewiseInference, Error> {
    if !(level.is_finite() && level > 0.0 && level < 1.0) {
        return Err(Error::InvalidParameter("the confidence level must lie in (0, 1)"));
    }
    let p = |drift: f64| {
        stagewise_upper_p_value(fractions, critical, sidedness, observed, drift, cancelled)
    };
    let solve = |target: f64| -> Result<f64, Error> {
        let (mut low, mut high) = (-STAGEWISE_BRACKET, STAGEWISE_BRACKET);
        if p(low)? > target || p(high)? < target {
            return Err(Error::Numerical("a stagewise limit lies outside the search bracket"));
        }
        for _ in 0..BISECTIONS {
            let mid = 0.5 * (low + high);
            if p(mid)? < target {
                low = mid;
            } else {
                high = mid;
            }
            if high - low < BRACKET_WIDTH {
                break;
            }
        }
        Ok(0.5 * (low + high))
    };
    let tail = (1.0 - level) / 2.0;
    Ok(StagewiseInference {
        median_unbiased: solve(0.5)?,
        lower: solve(tail)?,
        upper: solve(1.0 - tail)?,
        p_value_at_null: p(0.0)?,
    })
}

/// The first look at which the statistic crosses its boundary.
#[must_use]
pub fn first_crossing(statistics: &[f64], critical: &[f64], sidedness: Sidedness) -> Option<usize> {
    statistics.iter().zip(critical).position(|(z, c)| match sidedness {
        Sidedness::OneSidedUpper => z >= c,
        Sidedness::TwoSidedSymmetric => z.abs() >= *c,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric_crossings_match_direct_cdfs() {
        for first in [0.2, 0.5, 0.999] {
            let fractions = [first, 1.0];
            let mut r = Recursion::new(&fractions, Sidedness::TwoSidedSymmetric, 0.0);
            r.advance(0, 2.71).unwrap();
            let stage = r.stage.as_ref().unwrap();
            for c in [0.0, 0.7, 1.0, 2.7, 8.3, 9.0, 38.0] {
                let mut sum = 0.0;
                for (&m, &w) in stage.means.iter().zip(&stage.masses) {
                    sum += w * (norm_cdf((c - m) / stage.sd) - norm_cdf((-c - m) / stage.sd));
                }
                assert_eq!(r.crossing(1, c).to_bits(), (stage.mass - sum).to_bits());
            }
        }
    }

    fn never() -> bool {
        false
    }

    #[test]
    fn one_look_is_the_fixed_sample_critical_value() {
        let b = boundaries(
            &[1.0],
            0.05,
            SpendingFunction::OBrienFlemingType,
            Sidedness::TwoSidedSymmetric,
            &never,
        )
        .unwrap();
        assert!((b.critical[0] - 1.959_963_984_540_054).abs() < 1e-9);
    }
}
