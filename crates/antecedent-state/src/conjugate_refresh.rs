//! Prior update of a Gaussian linear model: sequential equals batch, with no double use.
//!
//! The model is `y | x, β, σ² ~ N(xᵀβ, σ²)` with the conjugate normal-inverse-gamma prior
//! `β | σ² ~ N(m₀, σ² Λ₀⁻¹)`, `σ² ~ InvGamma(a₀, b₀)`. The posterior depends on the data only
//! through the additive terms `XᵀX`, `Xᵀy`, `yᵀy` and `n`, so a posterior kept as the natural
//! parameters `Λ = Λ₀ + XᵀX`, `η = Λ₀m₀ + Xᵀy`, `c = m₀ᵀΛ₀m₀ + yᵀy`, `a = a₀ + n/2` is updated
//! by adding a block's terms, and updating block by block gives the same posterior as one
//! update with every block pooled. The coefficient posterior mean is `Λ⁻¹η` and
//! `b = b₀ + (c − ηᵀΛ⁻¹η)/2`.
//!
//! Conjugate updating is only valid when each observation enters the likelihood once:
//!
//! * a block is identified by a caller label and the digest of its terms; a block whose label
//!   was already used is refused, whether its terms are the same (double use) or different
//!   (a relabelled source);
//! * a prior built from a posterior ([`ConjugateOlsPosterior::to_prior`]) remembers the blocks
//!   it already used, so updating it with one of them again is the same refusal;
//! * a posterior answers only under the prior it was built with. A different prior is a
//!   different posterior: [`ConjugateOlsPosterior::update`] and
//!   [`ConjugateOlsPosterior::summary`] refuse it, and [`ConjugateOlsPosterior::reprior`] is the
//!   rebuild from every own block under the new prior.
//!
//! The model is a stated likelihood and prior, not a distribution-free interval; the prior
//! alone identifies no causal target.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent_core::CanonicalWriter;
use antecedent_stats::invert_square;

use crate::error::StateError;
use crate::suff_stats::{LinearOlsSuffStats, ShiftedNormalSolution, solve_shifted_normal};

const PRIOR_TAG: &str = "antecedent.state.conjugate_refresh.prior";
const BLOCK_TAG: &str = "antecedent.state.conjugate_refresh.block";

/// Normal-inverse-gamma prior of a Gaussian linear model.
#[derive(Clone, Debug, PartialEq)]
pub struct ConjugateOlsPrior {
    mean: Vec<f64>,
    precision: Vec<f64>,
    shape: f64,
    rate: f64,
    used: BTreeMap<Arc<str>, String>,
}

impl ConjugateOlsPrior {
    /// A prior with mean `m₀`, row-major precision `Λ₀` (`β | σ² ~ N(m₀, σ² Λ₀⁻¹)`), and
    /// `σ² ~ InvGamma(shape, rate)`.
    ///
    /// # Errors
    /// A non-finite entry, a non-symmetric or singular precision, or a non-positive shape or
    /// rate.
    pub fn new(
        mean: Vec<f64>,
        precision: Vec<f64>,
        shape: f64,
        rate: f64,
    ) -> Result<Self, StateError> {
        let p = mean.len();
        if p == 0 || precision.len() != p * p {
            return Err(StateError::Shape("prior mean and precision disagree".into()));
        }
        let finite = mean.iter().chain(&precision).all(|value| value.is_finite());
        if !finite || !positive(shape) || !positive(rate) {
            return Err(StateError::InvalidEvent(
                "prior needs finite entries and positive shape and rate".into(),
            ));
        }
        for i in 0..p {
            for j in 0..i {
                let upper = precision.get(j * p + i).copied().unwrap_or(f64::NAN);
                let lower = precision.get(i * p + j).copied().unwrap_or(f64::NAN);
                if (upper - lower).abs() > 1e-12 * (1.0 + upper.abs()) {
                    return Err(StateError::InvalidEvent(
                        "prior precision is not symmetric".into(),
                    ));
                }
            }
        }
        if invert_square(&precision, p).is_none() {
            return Err(StateError::InvalidEvent("prior precision is singular".into()));
        }
        Ok(Self { mean, precision, shape, rate, used: BTreeMap::new() })
    }

    /// Independent coefficients with prior variance `variance` (in units of `σ²`) around zero.
    ///
    /// # Errors
    /// `variance` is not positive, or the errors of [`Self::new`].
    pub fn isotropic(p: usize, variance: f64, shape: f64, rate: f64) -> Result<Self, StateError> {
        if !positive(variance) {
            return Err(StateError::InvalidEvent("prior variance must be positive".into()));
        }
        let mut precision = vec![0.0; p * p];
        for i in 0..p {
            if let Some(slot) = precision.get_mut(i * p + i) {
                *slot = 1.0 / variance;
            }
        }
        Self::new(vec![0.0; p], precision, shape, rate)
    }

    /// Content digest of the prior, including the blocks it already used.
    #[must_use]
    pub fn digest(&self) -> String {
        let mut writer = CanonicalWriter::new(PRIOR_TAG);
        writer.reals(&self.mean).reals(&self.precision).real(self.shape).real(self.rate);
        // The map is keyed by label; its key order is the written order.
        let used: Vec<(&Arc<str>, &String)> = self.used.iter().collect();
        writer.ordered_items(&used, |w, &(label, digest)| {
            w.text(label).text(digest);
        });
        writer.finish_hex()
    }

    /// Labels of the blocks this prior already used (empty for a prior stated up front).
    pub fn used_labels(&self) -> impl Iterator<Item = &str> {
        self.used.keys().map(AsRef::as_ref)
    }

    /// Number of coefficients.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.mean.len()
    }

    /// Prior mean `m₀`.
    #[must_use]
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Row-major prior precision `Λ₀`.
    #[must_use]
    pub fn precision(&self) -> &[f64] {
        &self.precision
    }

    /// Inverse-gamma shape of the innovation variance.
    #[must_use]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Inverse-gamma rate of the innovation variance.
    #[must_use]
    pub const fn rate(&self) -> f64 {
        self.rate
    }
}

/// Posterior summary of the model.
#[derive(Clone, Debug, PartialEq)]
pub struct ConjugateOlsSummary {
    /// Posterior mean of the coefficients, `Λ⁻¹η`.
    pub mean: Vec<f64>,
    /// Row-major posterior precision `Λ` (`β | σ² ~ N(mean, σ² Λ⁻¹)`).
    pub precision: Vec<f64>,
    /// Row-major `Λ⁻¹`.
    pub scale: Vec<f64>,
    /// Posterior shape of `σ²`.
    pub shape: f64,
    /// Posterior rate of `σ²`.
    pub rate: f64,
    /// Observations used by this posterior since its prior.
    pub n: u64,
}

impl ConjugateOlsSummary {
    /// Posterior mean of `σ²`, `rate / (shape − 1)`, when `shape > 1`.
    #[must_use]
    #[deprecated(since = "3.1.0", note = "no supported use; removed in 4.0")]
    pub fn residual_variance_mean(&self) -> Option<f64> {
        (self.shape > 1.0).then(|| self.rate / (self.shape - 1.0))
    }
}

/// Natural parameters of the posterior and the blocks that built it.
#[derive(Clone, Debug)]
pub struct ConjugateOlsPosterior {
    prior: ConjugateOlsPrior,
    prior_digest: String,
    precision: Vec<f64>,
    eta: Vec<f64>,
    /// Merge of every block added, kept with its translation-stable scatter so the residual
    /// sum of squares at the posterior mean does not cancel two large raw sums.
    pooled: Option<LinearOlsSuffStats>,
    shape: f64,
    n: u64,
    used: BTreeMap<Arc<str>, String>,
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn block_digest(block: &LinearOlsSuffStats) -> String {
    let mut writer = CanonicalWriter::new(BLOCK_TAG);
    writer.word(block.n()).reals(block.xtx()).reals(block.xty()).real(block.yty());
    writer.finish_hex()
}

fn quadratic(matrix: &[f64], p: usize, vector: &[f64]) -> f64 {
    let mut total = 0.0;
    for i in 0..p {
        for j in 0..p {
            let entry = matrix.get(i * p + j).copied().unwrap_or(0.0);
            let left = vector.get(i).copied().unwrap_or(0.0);
            let right = vector.get(j).copied().unwrap_or(0.0);
            total += left * entry * right;
        }
    }
    total
}

fn multiply(matrix: &[f64], p: usize, vector: &[f64]) -> Vec<f64> {
    (0..p)
        .map(|i| {
            (0..p)
                .map(|j| {
                    matrix.get(i * p + j).copied().unwrap_or(0.0)
                        * vector.get(j).copied().unwrap_or(0.0)
                })
                .sum()
        })
        .collect()
}

impl ConjugateOlsPosterior {
    /// The posterior of no observations: the prior itself.
    #[must_use]
    pub fn new(prior: &ConjugateOlsPrior) -> Self {
        let p = prior.ncols();
        let eta = multiply(&prior.precision, p, &prior.mean);
        Self {
            prior: prior.clone(),
            prior_digest: prior.digest(),
            precision: prior.precision.clone(),
            eta,
            pooled: None,
            shape: prior.shape,
            n: 0,
            used: prior.used.clone(),
        }
    }

    /// The prior this posterior answers under.
    #[must_use]
    pub const fn prior(&self) -> &ConjugateOlsPrior {
        &self.prior
    }

    fn check_prior(&self, prior: &ConjugateOlsPrior) -> Result<(), StateError> {
        if prior.digest() == self.prior_digest {
            return Ok(());
        }
        Err(StateError::StaleCache(
            "the posterior was built under another prior; a different prior is a different \
             posterior, so rebuild from every retained block under the new prior"
                .into(),
        ))
    }

    /// Add one block of observations under `prior`, which must be the prior this posterior
    /// was built with.
    ///
    /// # Errors
    /// A different prior, an invalidated or empty block, a column mismatch, or a block whose
    /// label was already used (by this posterior or by the prior it started from). Nothing
    /// changes.
    pub fn update(
        &mut self,
        prior: &ConjugateOlsPrior,
        label: &str,
        block: &LinearOlsSuffStats,
    ) -> Result<(), StateError> {
        self.check_prior(prior)?;
        let p = self.prior.ncols();
        if block.is_invalidated() {
            return Err(StateError::InvalidEvent(
                "block summary is invalidated; recompute it from the retained rows".into(),
            ));
        }
        if block.ncols() != p {
            return Err(StateError::Shape(format!("block ncols {} != {p}", block.ncols())));
        }
        if block.n() == 0 {
            return Err(StateError::InvalidEvent("block holds no observations".into()));
        }
        let digest = block_digest(block);
        if let Some(previous) = self.used.get(label) {
            let detail = if *previous == digest {
                "the same observations would enter the likelihood twice"
            } else {
                "the label was used for different observations"
            };
            return Err(StateError::InvalidEvent(format!(
                "block {label} was already used: {detail}; drop the duplicate block, or rebuild \
                 from the distinct blocks"
            )));
        }
        let mut precision = self.precision.clone();
        for (slot, add) in precision.iter_mut().zip(block.xtx()) {
            *slot += add;
        }
        let mut eta = self.eta.clone();
        for (slot, add) in eta.iter_mut().zip(block.xty()) {
            *slot += add;
        }
        let pooled = match &self.pooled {
            Some(existing) => {
                let mut merged = existing.clone();
                merged.merge(block)?;
                merged
            }
            None => block.clone(),
        };
        self.pooled = Some(pooled);
        self.precision = precision;
        self.eta = eta;
        self.shape += block.n() as f64 / 2.0;
        self.n = self.n.saturating_add(block.n());
        self.used.insert(Arc::from(label), digest);
        Ok(())
    }

    /// The posterior mean and `Λ⁻¹` from the pooled blocks' centred scatter.
    ///
    /// The raw natural parameters `Λ = Λ₀ + XᵀX` carry the square of a covariate offset in their
    /// entries, so their Cholesky factor resolves the mean only to the digits that survive that
    /// sum. The pooled summary also holds the exact decomposition `XᵀX = S + n x̄ x̄ᵀ` with `S`
    /// the centred scatter, and `Xᵀy = Sxy + n x̄ ȳ`, which `solve_shifted_normal` solves without
    /// forming the sum. `None` when there is no pooled block or the centred system is not
    /// positive definite, in which case the raw natural parameters decide.
    fn centred_solution(&self) -> Option<ShiftedNormalSolution> {
        let moments = self.pooled.as_ref()?.centred_moments()?;
        let p = self.prior.ncols();
        let mut b = moments.xx();
        for (slot, add) in b.iter_mut().zip(&self.prior.precision) {
            *slot += add;
        }
        let mut c = moments.xy();
        for (slot, add) in c.iter_mut().zip(multiply(&self.prior.precision, p, &self.prior.mean)) {
            *slot += add;
        }
        solve_shifted_normal(&b, &moments.mean_x(), moments.n as f64, &c, moments.mean_y())
    }

    /// The posterior, under `prior`, which must be the prior this posterior was built with.
    ///
    /// # Errors
    /// A different prior, or a singular posterior precision.
    pub fn summary(&self, prior: &ConjugateOlsPrior) -> Result<ConjugateOlsSummary, StateError> {
        self.check_prior(prior)?;
        let p = self.prior.ncols();
        let (mean, scale) = if let Some(solution) = self.centred_solution() {
            (solution.mean, solution.inverse)
        } else {
            let scale = invert_square(&self.precision, p)
                .ok_or_else(|| StateError::Numerical("singular posterior precision".into()))?;
            (multiply(&scale, p, &self.eta), scale)
        };
        let residual = match &self.pooled {
            Some(pooled) => pooled.residual_sum_of_squares(&mean).ok_or_else(|| {
                StateError::Numerical("residual sum of squares is not representable".into())
            })?,
            None => 0.0,
        };
        let shift: Vec<f64> = mean.iter().zip(&self.prior.mean).map(|(m, m0)| m - m0).collect();
        let rate = self.prior.rate + 0.5 * (residual + quadratic(&self.prior.precision, p, &shift));
        if !positive(rate) {
            return Err(StateError::Numerical("posterior rate is not positive".into()));
        }
        Ok(ConjugateOlsSummary {
            mean,
            precision: self.precision.clone(),
            scale,
            shape: self.shape,
            rate,
            n: self.n,
        })
    }

    /// The posterior as the prior of the next, independent data.
    ///
    /// The prior remembers every block this posterior used, so a later update with one of them
    /// again is refused.
    ///
    /// # Errors
    /// The errors of [`Self::summary`].
    pub fn to_prior(&self) -> Result<ConjugateOlsPrior, StateError> {
        let summary = self.summary(&self.prior)?;
        Ok(ConjugateOlsPrior {
            mean: summary.mean,
            precision: summary.precision,
            shape: summary.shape,
            rate: summary.rate,
            used: self.used.clone(),
        })
    }

    /// Rebuild under `new_prior` from every block this posterior added itself.
    ///
    /// `blocks` must be exactly those blocks (same labels, same terms), and `new_prior` must
    /// not already have used any of them.
    ///
    /// # Errors
    /// A missing, extra or changed block, a block `new_prior` already used, or the errors of
    /// [`Self::update`].
    pub fn reprior(
        &self,
        new_prior: &ConjugateOlsPrior,
        blocks: &[(&str, &LinearOlsSuffStats)],
    ) -> Result<Self, StateError> {
        let own: BTreeMap<Arc<str>, String> = self
            .used
            .iter()
            .filter(|(label, _)| !self.prior.used.contains_key(*label))
            .map(|(label, digest)| (Arc::clone(label), digest.clone()))
            .collect();
        let complete = blocks.len() == own.len()
            && blocks.iter().all(|(label, block)| {
                own.get(*label).is_some_and(|digest| *digest == block_digest(block))
            });
        if !complete {
            return Err(StateError::InvalidEvent(
                "the blocks are not exactly the ones this posterior used; supply every retained \
                 block, or fit the new prior from the observations"
                    .into(),
            ));
        }
        let mut rebuilt = Self::new(new_prior);
        for (label, block) in blocks {
            rebuilt.update(new_prior, label, block)?;
        }
        Ok(rebuilt)
    }
}

#[cfg(test)]
mod identity_collection_review {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn block_identity_refuses_changed_coordinate_associations_on_reprior() {
        let block = |first: f64, second: f64| {
            let mut stats = LinearOlsSuffStats::new(2).unwrap();
            stats.append_row(&[1.0, 0.0], first).unwrap();
            stats.append_row(&[0.0, 1.0], second).unwrap();
            stats
        };
        let original = block(1.0, 2.0);
        let reordered = block(2.0, 1.0);
        assert_eq!(original.n(), reordered.n());
        assert_eq!(original.xtx(), reordered.xtx());
        assert_eq!(original.yty().to_bits(), reordered.yty().to_bits());
        assert_ne!(original.xty(), reordered.xty());
        let prior =
            ConjugateOlsPrior::new(vec![0.0, 0.0], vec![1.0, 0.0, 0.0, 1.0], 2.0, 1.0).unwrap();
        let replacement =
            ConjugateOlsPrior::new(vec![1.0, 0.0], vec![1.0, 0.0, 0.0, 1.0], 2.0, 1.0).unwrap();
        let mut posterior = ConjugateOlsPosterior::new(&prior);
        posterior.update(&prior, "study", &original).unwrap();
        let summary = posterior.summary(&prior).unwrap();
        assert_eq!(summary.mean.len(), 2);
        for (observed, expected) in summary.mean.iter().zip([0.5, 1.0]) {
            assert!((observed - expected).abs() < 1e-12);
        }
        let same = posterior.update(&prior, "study", &original).unwrap_err();
        assert!(same.to_string().contains("same observations would enter the likelihood twice"));
        let changed = posterior.update(&prior, "study", &reordered).unwrap_err();
        assert!(changed.to_string().contains("label was used for different observations"));
        assert_eq!(posterior.summary(&prior).unwrap().mean, summary.mean);
        assert!(posterior.reprior(&replacement, &[("study", &reordered)]).is_err());
        assert!(posterior.reprior(&replacement, &[]).is_err());
        let rebuilt = posterior.reprior(&replacement, &[("study", &original)]).unwrap();
        let updated = rebuilt.summary(&replacement).unwrap();
        assert_eq!(updated.mean.len(), 2);
        assert!(updated.mean.iter().all(|value| (value - 1.0).abs() < 1e-12));
        let carried = posterior.to_prior().unwrap();
        let mut next = ConjugateOlsPosterior::new(&carried);
        assert!(next.update(&carried, "study", &original).is_err());
    }

    #[test]
    fn site_prior_coefficient_precision_and_used_pair_associations() {
        let mut identities = BTreeMap::new();
        for mean in 0..2 {
            for precision in 0..2 {
                for used in 0..2 {
                    for reverse in [false, true] {
                        let mut m = vec![1.0, 2.0];
                        if mean == 1 {
                            m.reverse();
                        }
                        let mut p = vec![1.0, 0.0, 0.0, 2.0];
                        if precision == 1 {
                            p = vec![2.0, 0.0, 0.0, 1.0];
                        }
                        let mut prior = ConjugateOlsPrior::new(m, p, 2.0, 3.0).unwrap();
                        let mut entries = [
                            ("a", if used == 0 { "x" } else { "y" }),
                            ("b", if used == 0 { "y" } else { "x" }),
                        ];
                        if reverse {
                            entries.reverse();
                        }
                        prior.used =
                            entries.into_iter().map(|(k, v)| (Arc::from(k), v.into())).collect();
                        let key = (mean, precision, used);
                        if let Some(old) = identities.insert(prior.digest(), key) {
                            assert_eq!(old, key);
                        }
                    }
                }
            }
        }
        assert_eq!(identities.len(), 8);
    }
}
