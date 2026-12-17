//! Incremental update of a Bayesian GLM posterior by reweighting retained draws.
//!
//! A state keeps `S` draws `θ_s` from a Gaussian proposal (the Laplace approximation of the
//! first fit) with the log importance weight
//! `log w_s = log π(θ_s) + Σ_i log p(y_i | x_i, θ_s) − log q(θ_s)`.
//! The weighted draws estimate the exact posterior under the declared Gaussian prior and
//! likelihood, whatever the quality of the proposal. New observations multiply every weight by
//! the likelihood of those observations at the draw, so the weights after an update equal the
//! weights of the batch over old and new observations at the same draws. This is exact at the
//! retained draws; a refit draws anew and agrees with it within Monte Carlo error.
//!
//! Reweighting cannot move draws. After enough new evidence the weights concentrate on few
//! draws; the effective sample size `(Σ w)² / Σ w²` falls below the declared fraction of `S`
//! and the update is refused with [`UpdateRefusal::RequiresRefit`], leaving the state as it
//! was. The same premises as for every incremental update apply: disjoint new observation
//! identities, the specification the state was built under, and its evidence lineage.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;
use std::sync::Arc;

use antecedent_core::CanonicalWriter;
use antecedent_kernels::softplus;
use antecedent_stats::{cholesky_spd, invert_square};

use crate::error::{StateError, UpdateRefusal};

const SPEC_TAG: &str = "antecedent.state.reweighted_update.specification";

fn refused(refusal: UpdateRefusal) -> StateError {
    StateError::UpdateRefused(refusal)
}

/// Likelihood family of a retained GLM posterior.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GlmFamily {
    /// Bernoulli outcome with logit link.
    Logistic,
    /// Poisson outcome with log link.
    Poisson,
}

impl GlmFamily {
    const fn tag(self) -> &'static str {
        match self {
            Self::Logistic => "logistic",
            Self::Poisson => "poisson",
        }
    }
}

/// Declared model assumptions of a reweighted GLM posterior.
#[derive(Clone, Debug, PartialEq)]
pub struct ReweightedGlmSpec {
    family: GlmFamily,
    prior_mean: Vec<f64>,
    prior_variance: Vec<f64>,
    n_draws: usize,
    min_ess_fraction: f64,
}

impl ReweightedGlmSpec {
    /// A GLM with independent normal priors `N(prior_mean[j], prior_variance[j])` on the
    /// coefficients, `n_draws` retained draws, refusing an update whose effective sample size
    /// falls below `min_ess_fraction` of the retained draws.
    ///
    /// # Errors
    /// Empty or unequal prior vectors, non-finite entries, non-positive variances, a draw
    /// count below two (two draws are the least that carry an effective sample size), or a fraction outside `(0, 1]`.
    pub fn new(
        family: GlmFamily,
        prior_mean: Vec<f64>,
        prior_variance: Vec<f64>,
        n_draws: usize,
        min_ess_fraction: f64,
    ) -> Result<Self, StateError> {
        let invalid = |message: &str| StateError::InvalidEvent(message.to_owned());
        if prior_mean.is_empty() || prior_mean.len() != prior_variance.len() {
            return Err(invalid("prior mean and variance must be non-empty and equal in length"));
        }
        if prior_mean.iter().any(|m| !m.is_finite())
            || prior_variance.iter().any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(invalid("prior needs finite means and positive finite variances"));
        }
        if n_draws < 2 {
            // An effective sample size needs at least two draws.
            return Err(invalid("retained draws must number at least two"));
        }
        if !(min_ess_fraction.is_finite() && min_ess_fraction > 0.0 && min_ess_fraction <= 1.0) {
            return Err(invalid("the minimum effective sample fraction must lie in (0, 1]"));
        }
        Ok(Self { family, prior_mean, prior_variance, n_draws, min_ess_fraction })
    }

    /// Likelihood family.
    #[must_use]
    pub const fn family(&self) -> GlmFamily {
        self.family
    }

    /// Number of coefficients.
    #[must_use]
    pub fn width(&self) -> usize {
        self.prior_mean.len()
    }

    /// Prior mean of each coefficient.
    #[must_use]
    pub fn prior_mean(&self) -> &[f64] {
        &self.prior_mean
    }

    /// Prior variance of each coefficient.
    #[must_use]
    pub fn prior_variance(&self) -> &[f64] {
        &self.prior_variance
    }

    /// Draws the state retains.
    #[must_use]
    pub const fn n_draws(&self) -> usize {
        self.n_draws
    }

    /// Content digest of the specification.
    #[must_use]
    pub fn digest(&self) -> String {
        let mut writer = CanonicalWriter::new(SPEC_TAG);
        writer.text(self.family.tag());
        writer.reals(&self.prior_mean).reals(&self.prior_variance);
        writer.word(u64::try_from(self.n_draws).unwrap_or(u64::MAX)).real(self.min_ess_fraction);
        writer.finish_hex()
    }

    fn log_prior(&self, theta: &[f64]) -> f64 {
        -0.5 * theta
            .iter()
            .zip(&self.prior_mean)
            .zip(&self.prior_variance)
            .map(|((t, m), v)| (t - m) * (t - m) / v)
            .sum::<f64>()
    }
}

/// One observation of a GLM, with the identity it enters the likelihood under.
#[derive(Clone, Debug, PartialEq)]
pub struct GlmObservation {
    /// Identity of the observation; each identity enters the state once.
    pub id: u64,
    /// Design row.
    pub x: Vec<f64>,
    /// Outcome.
    pub y: f64,
}

/// The Gaussian proposal the retained draws were taken from.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianProposal {
    mean: Vec<f64>,
    precision: Vec<f64>,
}

impl GaussianProposal {
    /// A proposal `N(mean, covariance)` with row-major `covariance`.
    ///
    /// # Errors
    /// A shape mismatch, a non-finite entry, or a covariance that is asymmetric, not
    /// positive definite, or numerically singular.
    pub fn new(mean: Vec<f64>, covariance: &[f64]) -> Result<Self, StateError> {
        let p = mean.len();
        if p == 0 || p.checked_mul(p) != Some(covariance.len()) {
            return Err(StateError::Shape("proposal mean and covariance disagree".into()));
        }
        if mean.iter().chain(covariance).any(|value| !value.is_finite()) {
            return Err(StateError::InvalidEvent("proposal has a non-finite entry".into()));
        }
        let mut symmetric = covariance.to_vec();
        for i in 0..p {
            for j in 0..i {
                let a = covariance[i * p + j];
                let b = covariance[j * p + i];
                // Laplace returns separately solved inverse columns. Allow roundoff
                // relative to the covariance scale of this pair.
                let tolerance =
                    1e-9 * covariance[i * p + i].abs().sqrt() * covariance[j * p + j].abs().sqrt();
                if (a - b).abs() > tolerance {
                    return Err(StateError::Numerical(
                        "proposal covariance is not symmetric".into(),
                    ));
                }
                let midpoint = a.midpoint(b);
                symmetric[i * p + j] = midpoint;
                symmetric[j * p + i] = midpoint;
            }
        }
        cholesky_spd(&symmetric, p).ok_or_else(|| {
            StateError::Numerical("proposal covariance is not positive definite".into())
        })?;
        drop(symmetric);
        // Keep the existing inverse and its rounding for accepted proposals.
        let precision = invert_square(covariance, p)
            .ok_or_else(|| StateError::Numerical("proposal covariance is singular".into()))?;
        Ok(Self { mean, precision })
    }

    fn log_density(&self, theta: &[f64]) -> f64 {
        let p = self.mean.len();
        let delta: Vec<f64> = theta.iter().zip(&self.mean).map(|(t, m)| t - m).collect();
        let mut quadratic = 0.0;
        for i in 0..p {
            let mut row = 0.0;
            for j in 0..p {
                row += self.precision[i * p + j] * delta[j];
            }
            quadratic += delta[i] * row;
        }
        -0.5 * quadratic
    }
}

/// A GLM posterior kept as importance-weighted draws.
#[derive(Clone, Debug)]
pub struct ReweightedGlmState {
    spec: ReweightedGlmSpec,
    spec_digest: String,
    lineage: Arc<str>,
    draws: Arc<[f64]>,
    n_draws: usize,
    log_base: Vec<f64>,
    log_weights: Vec<f64>,
    rows: Vec<GlmObservation>,
    ids: BTreeSet<u64>,
}

/// Moments and effective sample size of the weighted draws.
#[derive(Clone, Debug, PartialEq)]
pub struct ReweightedSummary {
    /// Retained draws.
    pub draws: usize,
    /// Effective sample size `(Σ w)² / Σ w²`.
    pub effective_sample_size: f64,
    /// Weighted posterior mean of each coefficient.
    pub mean: Vec<f64>,
    /// Weighted posterior standard deviation of each coefficient.
    pub standard_deviation: Vec<f64>,
    /// Observations absorbed.
    pub observations: usize,
}

fn row_log_likelihood(
    family: GlmFamily,
    x: &[f64],
    y: f64,
    theta: &[f64],
) -> Result<f64, StateError> {
    let eta: f64 = x.iter().zip(theta).map(|(a, b)| a * b).sum();
    let value = match family {
        GlmFamily::Logistic => -(y * softplus(-eta) + (1.0 - y) * softplus(eta)),
        GlmFamily::Poisson => y * eta - eta.exp(),
    };
    if value.is_finite() { Ok(value) } else { Err(refused(UpdateRefusal::LikelihoodNotFinite)) }
}

fn check_rows(
    spec: &ReweightedGlmSpec,
    ids: &BTreeSet<u64>,
    rows: &[GlmObservation],
) -> Result<(), StateError> {
    let invalid = |reason| refused(UpdateRefusal::InvalidObservations { reason });
    if rows.is_empty() {
        return Err(invalid("the batch holds no observations"));
    }
    for row in rows {
        if row.x.len() != spec.width() {
            return Err(invalid("a design row does not match the coefficient count"));
        }
        if row.x.iter().any(|v| !v.is_finite()) || !row.y.is_finite() {
            return Err(invalid("an observation has a non-finite value"));
        }
        let outcome_ok = match spec.family {
            GlmFamily::Logistic => row.y == 0.0 || row.y.to_bits() == 1.0_f64.to_bits(),
            GlmFamily::Poisson => row.y >= 0.0,
        };
        if !outcome_ok {
            return Err(invalid("an outcome lies outside the likelihood's support"));
        }
    }
    let mut batch = BTreeSet::new();
    let reused = rows.iter().filter(|row| ids.contains(&row.id) || !batch.insert(row.id)).count();
    if reused > 0 {
        return Err(refused(UpdateRefusal::ObservationsReused { count: reused }));
    }
    Ok(())
}

fn effective_sample_size(log_weights: &[f64]) -> f64 {
    let peak = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !peak.is_finite() {
        return 0.0;
    }
    let (mut total, mut squares) = (0.0, 0.0);
    for lw in log_weights {
        let w = (lw - peak).exp();
        total += w;
        squares += w * w;
    }
    total * total / squares
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "thousandths of an effective sample size, bounded by the draw count"
)]
fn milli(value: f64) -> u64 {
    (value * 1000.0).max(0.0).round() as u64
}

impl ReweightedGlmState {
    /// A state over `rows`, weighting `draws` (row-major `n_draws × width`) taken from
    /// `proposal` against the exact posterior of the declared prior and likelihood.
    ///
    /// `cancelled` is polled once per draw.
    ///
    /// # Errors
    /// Malformed rows or draws, a draw count other than the specification's,
    /// [`UpdateRefusal::LikelihoodNotFinite`] at a draw, [`UpdateRefusal::Cancelled`], or an
    /// effective sample size that is nonfinite or below the declared fraction
    /// ([`UpdateRefusal::RequiresRefit`]).
    pub fn start(
        spec: ReweightedGlmSpec,
        lineage: &str,
        draws: Arc<[f64]>,
        proposal: &GaussianProposal,
        rows: &[GlmObservation],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Self, StateError> {
        let p = spec.width();
        if proposal.mean.len() != p || draws.is_empty() || !draws.len().is_multiple_of(p) {
            return Err(StateError::Shape("draws, proposal and prior disagree".into()));
        }
        let n_draws = draws.len() / p;
        if n_draws != spec.n_draws {
            return Err(StateError::Shape(
                "the draws do not number the specification's draws".into(),
            ));
        }
        if n_draws < 2 || draws.iter().any(|v| !v.is_finite()) {
            return Err(StateError::InvalidEvent(
                "retained draws must be finite and at least two".into(),
            ));
        }
        check_rows(&spec, &BTreeSet::new(), rows)?;
        let mut log_base = Vec::with_capacity(n_draws);
        let mut log_weights = Vec::with_capacity(n_draws);
        for s in 0..n_draws {
            if cancelled() {
                return Err(refused(UpdateRefusal::Cancelled));
            }
            let theta = &draws[s * p..(s + 1) * p];
            let base = spec.log_prior(theta) - proposal.log_density(theta);
            let mut total = base;
            for row in rows {
                total += row_log_likelihood(spec.family, &row.x, row.y, theta)?;
            }
            log_base.push(base);
            log_weights.push(total);
        }
        let state = Self {
            spec_digest: spec.digest(),
            spec,
            lineage: Arc::from(lineage),
            draws,
            n_draws,
            log_base,
            log_weights,
            rows: rows.to_vec(),
            ids: rows.iter().map(|row| row.id).collect(),
        };
        state.require_effective_sample(&state.log_weights)?;
        Ok(state)
    }

    fn required(&self) -> f64 {
        #[allow(clippy::cast_precision_loss, reason = "draw counts are far below 2^53")]
        let n = self.n_draws as f64;
        self.spec.min_ess_fraction * n
    }

    fn require_effective_sample(&self, log_weights: &[f64]) -> Result<(), StateError> {
        let ess = effective_sample_size(log_weights);
        let required = self.required();
        if !ess.is_finite() || ess < required {
            return Err(refused(UpdateRefusal::RequiresRefit {
                effective_milli: milli(ess),
                required_milli: milli(required),
            }));
        }
        Ok(())
    }

    /// The specification the state was built under.
    #[must_use]
    pub const fn spec(&self) -> &ReweightedGlmSpec {
        &self.spec
    }

    /// The evidence lineage the state was built under.
    #[must_use]
    pub fn lineage(&self) -> &str {
        &self.lineage
    }

    /// Retained draws.
    #[must_use]
    pub const fn n_draws(&self) -> usize {
        self.n_draws
    }

    /// Observations absorbed.
    #[must_use]
    pub fn observations(&self) -> usize {
        self.rows.len()
    }

    /// Identities of the absorbed observations, in absorption order.
    pub fn observation_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.rows.iter().map(|row| row.id)
    }

    /// Multiply every weight by the likelihood of `rows`. The state is unchanged on an error.
    /// `cancelled` is polled once per draw.
    ///
    /// # Errors
    /// [`UpdateRefusal::LineageChanged`], [`UpdateRefusal::SpecificationChanged`] (including a
    /// different draw count), [`UpdateRefusal::InvalidObservations`],
    /// [`UpdateRefusal::ObservationsReused`], [`UpdateRefusal::LikelihoodNotFinite`],
    /// [`UpdateRefusal::Cancelled`], or [`UpdateRefusal::RequiresRefit`] when the reweighted
    /// draws are degenerate.
    pub fn update(
        &mut self,
        lineage: &str,
        spec: &ReweightedGlmSpec,
        rows: &[GlmObservation],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(), StateError> {
        if lineage != self.lineage.as_ref() {
            return Err(refused(UpdateRefusal::LineageChanged));
        }
        if spec.digest() != self.spec_digest {
            return Err(refused(UpdateRefusal::SpecificationChanged));
        }
        check_rows(&self.spec, &self.ids, rows)?;
        let p = self.spec.width();
        let mut log_weights = self.log_weights.clone();
        for (s, lw) in log_weights.iter_mut().enumerate() {
            if cancelled() {
                return Err(refused(UpdateRefusal::Cancelled));
            }
            let theta = &self.draws[s * p..(s + 1) * p];
            for row in rows {
                *lw += row_log_likelihood(self.spec.family, &row.x, row.y, theta)?;
            }
        }
        self.require_effective_sample(&log_weights)?;
        self.log_weights = log_weights;
        self.ids.extend(rows.iter().map(|row| row.id));
        self.rows.extend_from_slice(rows);
        Ok(())
    }

    fn normalized(log_weights: &[f64]) -> Vec<f64> {
        let peak = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let raw: Vec<f64> = log_weights.iter().map(|lw| (lw - peak).exp()).collect();
        let total: f64 = raw.iter().sum();
        raw.into_iter().map(|w| w / total).collect()
    }

    /// Normalized weights of the retained draws.
    #[must_use]
    pub fn weights(&self) -> Vec<f64> {
        Self::normalized(&self.log_weights)
    }

    /// Retained draws of coefficient `coordinate`, in draw order.
    ///
    /// # Errors
    /// `coordinate` is not a coefficient.
    pub fn coordinate_draws(&self, coordinate: usize) -> Result<Vec<f64>, StateError> {
        let p = self.spec.width();
        if coordinate >= p {
            return Err(StateError::Shape(format!("coefficient {coordinate} is not below {p}")));
        }
        Ok((0..self.n_draws).map(|s| self.draws[s * p + coordinate]).collect())
    }

    fn summarize(&self, log_weights: &[f64]) -> ReweightedSummary {
        let p = self.spec.width();
        let weights = Self::normalized(log_weights);
        let mut mean = vec![0.0; p];
        for (s, w) in weights.iter().enumerate() {
            for j in 0..p {
                mean[j] += w * self.draws[s * p + j];
            }
        }
        let mut variance = vec![0.0; p];
        for (s, w) in weights.iter().enumerate() {
            for j in 0..p {
                let d = self.draws[s * p + j] - mean[j];
                variance[j] += w * d * d;
            }
        }
        ReweightedSummary {
            draws: self.n_draws,
            effective_sample_size: effective_sample_size(log_weights),
            mean,
            standard_deviation: variance.into_iter().map(f64::sqrt).collect(),
            observations: self.rows.len(),
        }
    }

    /// Moments and effective sample size of the retained weights.
    #[must_use]
    pub fn summary(&self) -> ReweightedSummary {
        self.summarize(&self.log_weights)
    }

    /// The weights rebuilt from the prior, the proposal and every retained observation: batch
    /// recomputation at the same draws.
    ///
    /// # Errors
    /// A non-finite likelihood at a draw.
    pub fn fresh_log_weights(&self) -> Result<Vec<f64>, StateError> {
        let p = self.spec.width();
        let mut out = Vec::with_capacity(self.n_draws);
        for s in 0..self.n_draws {
            let theta = &self.draws[s * p..(s + 1) * p];
            let mut total = self.log_base[s];
            for row in &self.rows {
                total += row_log_likelihood(self.spec.family, &row.x, row.y, theta)?;
            }
            out.push(total);
        }
        Ok(out)
    }

    /// Compare the cached weights with the batch recomputation at the same draws.
    ///
    /// # Errors
    /// The first draw whose weight disagrees, or a non-finite likelihood.
    pub fn check_against_fresh(&self) -> Result<(), StateError> {
        let fresh = self.fresh_log_weights()?;
        let agree = fresh
            .iter()
            .zip(&self.log_weights)
            .all(|(a, b)| (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs())));
        if agree {
            Ok(())
        } else {
            Err(StateError::Numerical(
                "the retained weights disagree with the batch recomputation".into(),
            ))
        }
    }

    /// Weighted posterior probability that coefficient `coordinate` lies below `threshold`.
    ///
    /// # Errors
    /// `coordinate` is not a coefficient.
    pub fn probability_below(&self, coordinate: usize, threshold: f64) -> Result<f64, StateError> {
        let values = self.coordinate_draws(coordinate)?;
        Ok(self
            .weights()
            .iter()
            .zip(&values)
            .filter(|(_, v)| **v < threshold)
            .map(|(w, _)| w)
            .sum())
    }

    /// Weighted posterior quantile of coefficient `coordinate`: the smallest retained draw whose
    /// cumulative weight reaches `probability`.
    ///
    /// # Errors
    /// `coordinate` is not a coefficient, or `probability` is outside `(0, 1)`.
    pub fn quantile(&self, coordinate: usize, probability: f64) -> Result<f64, StateError> {
        if !(probability > 0.0 && probability < 1.0) {
            return Err(StateError::InvalidEvent("quantile probability must lie in (0,1)".into()));
        }
        let values = self.coordinate_draws(coordinate)?;
        let weights = self.weights();
        let mut order: Vec<usize> = (0..values.len()).collect();
        order.sort_by(|a, b| values[*a].total_cmp(&values[*b]));
        let mut cumulative = 0.0;
        for index in &order {
            cumulative += weights[*index];
            if cumulative >= probability {
                return Ok(values[*index]);
            }
        }
        Ok(values[order[order.len() - 1]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glm_prior_identity_retains_coefficient_pairs() {
        use antecedent_core::identity_collection_laws::compare_admission_cases;
        let mut cases = Vec::new();
        for reverse_mean in [false, true] {
            for reverse_variance in [false, true] {
                for n_draws in [10, 20] {
                    let mut mean = vec![0.0, 1.0];
                    let mut variance = vec![2.0, 3.0];
                    if reverse_mean {
                        mean.reverse();
                    }
                    if reverse_variance {
                        variance.reverse();
                    }
                    let key = (
                        mean.iter().map(|x: &f64| x.to_bits()).collect::<Vec<_>>(),
                        variance.iter().map(|x: &f64| x.to_bits()).collect::<Vec<_>>(),
                        n_draws,
                    );
                    cases.push(((mean, variance, n_draws), Ok(key)));
                }
            }
        }
        cases.push(cases[0].clone());
        cases.push((
            (vec![0.0, 0.0], vec![1.0, 1.0], 10),
            Ok((
                vec![0.0_f64.to_bits(), 0.0_f64.to_bits()],
                vec![1.0_f64.to_bits(), 1.0_f64.to_bits()],
                10,
            )),
        ));
        for (input, message) in [
            (
                (vec![0.0, 1.0], vec![1.0], 10),
                "prior mean and variance must be non-empty and equal in length",
            ),
            ((vec![0.0], vec![0.0], 10), "prior needs finite means and positive finite variances"),
            (
                (vec![f64::NAN], vec![1.0], 10),
                "prior needs finite means and positive finite variances",
            ),
            ((vec![0.0], vec![-1.0], 10), "prior needs finite means and positive finite variances"),
            ((vec![0.0], vec![1.0], 1), "retained draws must number at least two"),
        ] {
            cases.push((input, Err(message.to_owned())));
        }
        compare_admission_cases(&cases, |(mean, variance, n_draws)| {
            ReweightedGlmSpec::new(
                GlmFamily::Logistic,
                mean.clone(),
                variance.clone(),
                *n_draws,
                0.5,
            )
            .map(|spec| spec.digest())
            .map_err(|error| match error {
                StateError::InvalidEvent(message) => message,
                other => panic!("unexpected state refusal: {other:?}"),
            })
        });
    }

    fn draws(n: usize) -> Arc<[f64]> {
        // A deterministic spread of draws around the proposal mean.
        (0..n)
            .flat_map(|s| {
                let u = (s as f64 + 0.5) / n as f64;
                [(u - 0.5) * 4.0, (0.5 - u) * 2.0]
            })
            .collect::<Vec<_>>()
            .into()
    }

    fn spec() -> ReweightedGlmSpec {
        ReweightedGlmSpec::new(GlmFamily::Logistic, vec![0.0, 0.0], vec![4.0, 4.0], 400, 0.05)
            .unwrap()
    }

    fn obs(id: u64, x: f64, y: f64) -> GlmObservation {
        GlmObservation { id, x: vec![1.0, x], y }
    }

    fn never() -> bool {
        false
    }

    #[test]
    fn proposal_requires_a_symmetric_positive_definite_covariance() {
        assert!(GaussianProposal::new(vec![0.0], &[-1.0]).is_err());
        assert!(GaussianProposal::new(vec![0.0, 0.0], &[1.0, 2.0, 2.0, 1.0]).is_err());
        assert!(GaussianProposal::new(vec![0.0, 0.0], &[2.0, 1.0, 0.0, 2.0]).is_err());

        let rounded = [2.0, 0.3, 0.3_f64.next_up(), 1.0];
        let proposal = GaussianProposal::new(vec![0.0, 0.0], &rounded).unwrap();
        let expected = invert_square(&rounded, 2).unwrap();
        assert!(proposal.precision.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn unresolved_log_weights_refuse_start_and_leave_an_update_unchanged() {
        let spec =
            ReweightedGlmSpec::new(GlmFamily::Logistic, vec![0.0], vec![1.0], 2, 0.5).unwrap();
        let proposal = GaussianProposal::new(vec![0.0], &[1.0]).unwrap();
        let start = [GlmObservation { id: 1, x: vec![0.0], y: 0.0 }];
        assert!(matches!(
            ReweightedGlmState::start(
                spec.clone(),
                "cohort",
                Arc::from([0.0, 1e155]),
                &proposal,
                &start,
                &never,
            ),
            Err(StateError::UpdateRefused(UpdateRefusal::RequiresRefit {
                effective_milli: 0,
                required_milli: 1000
            }))
        ));

        let mut state = ReweightedGlmState::start(
            spec.clone(),
            "cohort",
            Arc::from([1.0, 1.25]),
            &proposal,
            &start,
            &never,
        )
        .unwrap();
        let before = state.weights();
        let mut batch = [
            GlmObservation { id: 2, x: vec![-1e308], y: 1.0 },
            GlmObservation { id: 3, x: vec![-1e308], y: 1.0 },
        ];
        assert!(matches!(
            state.update("cohort", &spec, &batch, &never),
            Err(StateError::UpdateRefused(UpdateRefusal::RequiresRefit {
                effective_milli: 0,
                required_milli: 1000
            }))
        ));
        assert_eq!(state.weights(), before);
        assert_eq!(state.observations(), 1);
        for row in &mut batch {
            row.x[0] = 0.0;
        }
        state.update("cohort", &spec, &batch, &never).unwrap();
        assert_eq!(state.observations(), 3);
    }

    #[test]
    fn the_updated_weights_equal_the_batch_weights_at_the_same_draws() {
        let proposal = GaussianProposal::new(vec![0.0, 0.0], &[4.0, 0.0, 0.0, 4.0]).unwrap();
        let old = vec![obs(0, 0.2, 1.0), obs(1, -0.4, 0.0), obs(2, 1.0, 1.0)];
        let new = vec![obs(10, 0.5, 1.0), obs(11, -1.0, 0.0)];
        let mut state =
            ReweightedGlmState::start(spec(), "cohort", draws(400), &proposal, &old, &never)
                .unwrap();
        state.update("cohort", &spec(), &new, &never).unwrap();
        state.check_against_fresh().unwrap();
        let all: Vec<_> = old.iter().chain(&new).cloned().collect();
        let batch =
            ReweightedGlmState::start(spec(), "cohort", draws(400), &proposal, &all, &never)
                .unwrap();
        for (a, b) in state.weights().iter().zip(batch.weights()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn premise_breaks_and_degeneracy_are_typed_and_leave_the_state_unchanged() {
        let proposal = GaussianProposal::new(vec![0.0, 0.0], &[4.0, 0.0, 0.0, 4.0]).unwrap();
        let mut state = ReweightedGlmState::start(
            spec(),
            "cohort",
            draws(400),
            &proposal,
            &[obs(0, 0.2, 1.0), obs(1, -0.4, 0.0)],
            &never,
        )
        .unwrap();
        let before = state.weights();
        assert!(matches!(
            state.update("cohort", &spec(), &[obs(1, 0.0, 1.0)], &never),
            Err(StateError::UpdateRefused(UpdateRefusal::ObservationsReused { count: 1 }))
        ));
        assert!(matches!(
            state.update("other", &spec(), &[obs(5, 0.0, 1.0)], &never),
            Err(StateError::UpdateRefused(UpdateRefusal::LineageChanged))
        ));
        // A large, decisive batch moves the posterior far from every retained draw.
        let decisive: Vec<_> = (100..400).map(|i| obs(i, 3.0, 1.0)).collect();
        assert!(matches!(
            state.update("cohort", &spec(), &decisive, &never),
            Err(StateError::UpdateRefused(UpdateRefusal::RequiresRefit { .. }))
        ));
        assert_eq!(state.weights(), before);
    }

    #[test]
    fn a_different_draw_count_is_a_different_specification() {
        let proposal = GaussianProposal::new(vec![0.0, 0.0], &[4.0, 0.0, 0.0, 4.0]).unwrap();
        let mut state = ReweightedGlmState::start(
            spec(),
            "cohort",
            draws(400),
            &proposal,
            &[obs(0, 0.2, 1.0), obs(1, -0.4, 0.0)],
            &never,
        )
        .unwrap();
        let more =
            ReweightedGlmSpec::new(GlmFamily::Logistic, vec![0.0, 0.0], vec![4.0, 4.0], 800, 0.05)
                .unwrap();
        assert_ne!(more.digest(), spec().digest());
        assert!(matches!(
            state.update("cohort", &more, &[obs(5, 0.0, 1.0)], &never),
            Err(StateError::UpdateRefused(UpdateRefusal::SpecificationChanged))
        ));
    }

    #[test]
    fn an_overflowing_likelihood_and_a_fired_token_are_typed_refusals() {
        let proposal = GaussianProposal::new(vec![0.0, 0.0], &[4.0, 0.0, 0.0, 4.0]).unwrap();
        let poisson =
            ReweightedGlmSpec::new(GlmFamily::Poisson, vec![0.0, 0.0], vec![4.0, 4.0], 400, 0.05)
                .unwrap();
        let mut state = ReweightedGlmState::start(
            poisson.clone(),
            "counts",
            draws(400),
            &proposal,
            &[obs(0, 0.2, 1.0), obs(1, -0.4, 0.0)],
            &never,
        )
        .unwrap();
        // exp(eta) overflows at a retained draw for a covariate this large.
        assert!(matches!(
            state.update("counts", &poisson, &[obs(9, 1.0e6, 1.0)], &never),
            Err(StateError::UpdateRefused(UpdateRefusal::LikelihoodNotFinite))
        ));
        assert!(matches!(
            state.update("counts", &poisson, &[obs(9, 0.1, 1.0)], &|| true),
            Err(StateError::UpdateRefused(UpdateRefusal::Cancelled))
        ));
        assert_eq!(state.observations(), 2);
    }
}
