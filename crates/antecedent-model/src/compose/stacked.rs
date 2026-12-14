//! Predictive stacking of alternative composed models.
//!
//! A *stack* holds `K >= 2` alternative compositions of the same variables (for
//! example one with a shared parent mechanism and one with a contextual
//! specialization) together with stacking weights on the probability simplex.
//! The weights maximize the mean held-out log score of the mixture
//! `sum_k w_k p_k(y)` on validation units retained independently of the data
//! the candidates were fitted on (Yao, Vehtari, Simpson and Gelman 2018,
//! "Using stacking to average Bayesian predictive distributions", Bayesian
//! Analysis 13(3), doi 10.1214/17-BA1091); the optimizer and the Bayesian
//! bootstrap of the weights over validation units (Rubin 1981) live in
//! [`antecedent_stats::stacking`].
//!
//! # Held-out density
//!
//! * Linear-Gaussian candidates are scored by the log density of the *joint
//!   observational Gaussian law of all composed variables* at the validation
//!   row (declared latent causes included in the covariance). A joint density
//!   is used rather than the conditional of one outcome so that every
//!   candidate is scored on the same random vector; a factor that every
//!   candidate shares (for instance an identical exogenous mechanism) adds the
//!   same constant to a row's log densities and does not move the weights. A
//!   candidate whose observational covariance is singular has no joint density
//!   and is refused, never scored as `-inf`.
//! * Finite candidates are scored by the log probability of the observed joint
//!   cell under the exactly enumerated observational law. A candidate that gives
//!   probability zero to an observed cell is refused by name, never scored as
//!   `-inf`.
//!
//! # Queries
//!
//! The queries mirror those of one composition. The *point* answer is the
//! stacked mixture: for a mean contrast `sum_k w_k c_k`, for an outcome law the
//! mixture of the candidates' laws, for sampling a draw from candidate `k` with
//! probability `w_k`. Those values are the numerical law. They are not a
//! declared law: a candidate is a composed mechanism, not a declared law, so
//! there is no parent declaration to derive and no coordinates to invent. The
//! evidence the mixture rests on is [`StackedLinearGaussian::evidence`] or
//! [`StackedFinite::evidence`]: the union of the candidates' mechanism evidence
//! and the evidence of the weights. It is undeclared when either is.
//!
//! The uncertainty of a stacked contrast has two sources that are combined by
//! the law of total variance over the Bayesian-bootstrap replicates `b` of the
//! weights:
//!
//! ```text
//! Var = mean_b Var(T | w_b)  +  Var_b( sum_k w_bk c_k )
//! ```
//!
//! The first term is the within-candidate parameter uncertainty (first-order
//! delta method of each candidate, see
//! [`ComposedLinearGaussian::mean_contrast_uncertainty`]); the second is the
//! uncertainty of the weights themselves. The candidates are fitted to
//! overlapping data, so their parameter errors are not independent and the
//! dependence between candidates is never assumed: [`CandidateDependence`]
//! either takes the assumption-free upper bound `(sum_k w_k sd_k)^2` (the
//! largest variance any correlation structure can give) or, when the caller
//! declares independence, `sum_k w_k^2 sd_k^2`. Like the delta method itself the
//! result is a variance, not an interval with a coverage claim. The finite family
//! carries only the weight term (the finite executor is point-only).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_kernels::{categorical_from_u, norm_cdf};
use antecedent_stats::result_law::LawEvidence;
use antecedent_stats::stacking::{
    StackingBootstrap, StackingError, StackingFit, StackingInput, StackingOptions,
    admit_density_matrix, bootstrap_stacking_weights, stacking_weights,
};
use thiserror::Error;

use super::descriptor::{MechanismContext, MechanismDescriptor, MechanismForm, MechanismOrigin};
use super::gaussian::{ComposedLinearGaussian, MeanContrast, SampleTable, cholesky_lower};
use super::tabular::ComposedFinite;
use super::{COMPOSITION_STREAM_DOMAIN, CompositionError, noise_stream_index};

const WEIGHT_SUM_TOLERANCE: f64 = 1e-9;

/// Why a stack could not be built, scored or queried.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum StackedError {
    /// A candidate composition refused the underlying query.
    #[error(transparent)]
    Composition(#[from] CompositionError),
    /// The stacking optimizer or bootstrap refused its input.
    #[error(transparent)]
    Stacking(#[from] StackingError),
    /// Fewer than two candidates.
    #[error("a stack needs at least two candidates, got {got}")]
    TooFewCandidates {
        /// Count supplied.
        got: usize,
    },
    /// Two candidates carry the same label.
    #[error("candidate label `{0}` is used more than once")]
    DuplicateLabel(String),
    /// A candidate does not share the variables, units, transforms or levels of
    /// the first candidate.
    #[error("candidate `{candidate}` does not share the coordinates of the stack: {reason}")]
    IncompatibleCandidate {
        /// Label of the offending candidate.
        candidate: String,
        /// What differs.
        reason: String,
    },
    /// The validation rows do not carry a variable of the models.
    #[error("validation rows lack variable `{0}`")]
    MissingVariable(String),
    /// The validation rows are malformed.
    #[error("validation rows are malformed: {0}")]
    MalformedRows(&'static str),
    /// A validation value is not finite.
    #[error("validation value of `{variable}` in row {row} is not finite")]
    NonFiniteObservation {
        /// Row index.
        row: usize,
        /// Variable.
        variable: String,
    },
    /// A candidate's observational covariance is singular, so it has no joint
    /// density to score validation rows with.
    #[error("candidate `{candidate}` has a singular observational covariance and no joint density")]
    SingularCandidate {
        /// Label of the candidate.
        candidate: String,
    },
    /// A held-out log density is not finite.
    #[error("held-out log density of row {row} under candidate `{candidate}` is not finite")]
    NonFiniteDensity {
        /// Label of the candidate.
        candidate: String,
        /// Row index.
        row: usize,
    },
    /// A candidate gives probability zero to an observed validation cell.
    #[error("candidate `{candidate}` gives probability zero to the observed cell of row {row}")]
    ZeroProbabilityCell {
        /// Label of the candidate.
        candidate: String,
        /// Row index.
        row: usize,
    },
    /// A validation row names a level the model does not have.
    #[error("validation row {row} names unknown level `{level}` of `{variable}`")]
    UnknownLevel {
        /// Row index.
        row: usize,
        /// Variable.
        variable: String,
        /// Level name.
        level: String,
    },
    /// The number of declared regimes differs from the number of validation rows.
    #[error("{regimes} regimes were declared for {rows} validation rows")]
    RegimeCount {
        /// Validation rows.
        rows: usize,
        /// Declared regimes.
        regimes: usize,
    },
    /// A regime fixes a variable the models do not have.
    #[error("the regime of row {row} fixes `{variable}`, which the models do not have")]
    UnknownIntervenedVariable {
        /// Row index.
        row: usize,
        /// Variable.
        variable: String,
    },
    /// A regime fixes every variable, so nothing of the row is scored.
    #[error("the regime of row {row} fixes every variable, so no density is scored")]
    DegenerateInterventionalRow {
        /// Row index.
        row: usize,
    },
    /// Stack weights are malformed.
    #[error("invalid stack weights: {0}")]
    InvalidWeights(&'static str),
    /// A request outside the bounded stacked family.
    #[error("unsupported stacked query: {0}")]
    Unsupported(String),
}

/// One labelled alternative model of a stack.
#[derive(Clone, Debug)]
pub struct Candidate<M> {
    label: String,
    model: M,
}

impl<M> Candidate<M> {
    /// A candidate with a unique, human-readable label.
    #[must_use]
    pub fn new(label: impl Into<String>, model: M) -> Self {
        Self { label: label.into(), model }
    }

    /// The label.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The compiled model.
    #[must_use]
    pub fn model(&self) -> &M {
        &self.model
    }
}

/// Stacking weights, the fit that produced them (when there is one) and the
/// Bayesian-bootstrap replicates that carry their uncertainty (when computed).
#[derive(Clone, Debug, PartialEq)]
pub struct StackedWeights {
    weights: Vec<f64>,
    fit: Option<StackingFit>,
    bootstrap: Option<StackingBootstrap>,
}

impl StackedWeights {
    /// Weights taken from a stacking fit.
    ///
    /// # Errors
    /// A bootstrap over a different number of candidates.
    pub fn from_fit(
        fit: StackingFit,
        bootstrap: Option<StackingBootstrap>,
    ) -> Result<Self, StackedError> {
        if let Some(b) = &bootstrap
            && b.candidates() != fit.weights().len()
        {
            return Err(StackedError::InvalidWeights("bootstrap and fit disagree on candidates"));
        }
        Ok(Self { weights: fit.weights().to_vec(), fit: Some(fit), bootstrap })
    }

    /// Weights retained from an earlier fit (replay), without a fit record.
    ///
    /// # Errors
    /// Fewer than two weights, a weight that is not finite and nonnegative, a
    /// sum differing from one by more than `1e-9`, or a bootstrap over a
    /// different number of candidates.
    pub fn from_weights(
        weights: Vec<f64>,
        bootstrap: Option<StackingBootstrap>,
    ) -> Result<Self, StackedError> {
        if weights.len() < 2 {
            return Err(StackedError::TooFewCandidates { got: weights.len() });
        }
        if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err(StackedError::InvalidWeights("weights must be finite and nonnegative"));
        }
        if (weights.iter().sum::<f64>() - 1.0).abs() > WEIGHT_SUM_TOLERANCE {
            return Err(StackedError::InvalidWeights("weights must sum to one"));
        }
        if let Some(b) = &bootstrap
            && b.candidates() != weights.len()
        {
            return Err(StackedError::InvalidWeights(
                "bootstrap and weights disagree on candidates",
            ));
        }
        Ok(Self { weights, fit: None, bootstrap })
    }

    /// The point weights, one per candidate in candidate order.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The stacking fit, when the weights were fitted in this process.
    #[must_use]
    pub fn fit(&self) -> Option<&StackingFit> {
        self.fit.as_ref()
    }

    /// The Bayesian-bootstrap replicates of the weights, when computed.
    #[must_use]
    pub fn bootstrap(&self) -> Option<&StackingBootstrap> {
        self.bootstrap.as_ref()
    }
}

/// How the weights are fitted from validation densities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StackedFitOptions {
    stacking: StackingOptions,
    replicates: usize,
    seed: u64,
}

impl StackedFitOptions {
    /// Bootstrap `replicates` times (zero skips the bootstrap and the weight
    /// term of the uncertainty) from `seed`, with default optimizer controls.
    #[must_use]
    pub fn new(replicates: usize, seed: u64) -> Self {
        Self { stacking: StackingOptions::default(), replicates, seed }
    }

    /// Replace the optimizer controls.
    #[must_use]
    pub fn with_stacking(mut self, stacking: StackingOptions) -> Self {
        self.stacking = stacking;
        self
    }

    /// Bootstrap replicate count.
    #[must_use]
    pub fn replicates(&self) -> usize {
        self.replicates
    }

    /// Bootstrap seed.
    #[must_use]
    pub fn seed(&self) -> u64 {
        self.seed
    }
}

fn fit_weights(
    input: &StackingInput,
    options: &StackedFitOptions,
    ctx: &ExecutionContext,
) -> Result<StackedWeights, StackedError> {
    let fit = stacking_weights(input, &options.stacking, ctx)?;
    let bootstrap = if options.replicates == 0 {
        None
    } else {
        Some(bootstrap_stacking_weights(
            input,
            options.replicates,
            options.seed,
            &options.stacking,
            ctx,
        )?)
    };
    StackedWeights::from_fit(fit, bootstrap)
}

fn check_labels<M>(candidates: &[Candidate<M>]) -> Result<(), StackedError> {
    if candidates.len() < 2 {
        return Err(StackedError::TooFewCandidates { got: candidates.len() });
    }
    for (i, c) in candidates.iter().enumerate() {
        if candidates[..i].iter().any(|o| o.label == c.label) {
            return Err(StackedError::DuplicateLabel(c.label.clone()));
        }
    }
    Ok(())
}

/// How the parameter errors of different candidates are related when their
/// within-candidate variances are combined.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CandidateDependence {
    /// No assumption: the variance of the mixture is bounded by
    /// `(sum_k w_k sd_k)^2`, attained when the candidates' errors are perfectly
    /// correlated, and that bound is reported.
    AssumptionFreeBound,
    /// The caller declares the candidates' parameter errors independent, so the
    /// variance is `sum_k w_k^2 sd_k^2`. Candidates fitted to overlapping data
    /// rarely justify this.
    DeclaredIndependent,
}

impl CandidateDependence {
    /// Stable label of the assumption.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::AssumptionFreeBound => "assumption_free_upper_bound",
            Self::DeclaredIndependent => "declared_independent_candidates",
        }
    }

    fn within(self, weights: &[f64], variances: &[f64]) -> f64 {
        match self {
            Self::AssumptionFreeBound => {
                let s: f64 = weights.iter().zip(variances).map(|(w, v)| w * v.sqrt()).sum();
                s * s
            }
            Self::DeclaredIndependent => {
                weights.iter().zip(variances).map(|(w, v)| w * w * v).sum()
            }
        }
    }
}

/// Uncertainty of a stacked mean contrast.
///
/// A variance by the law of total variance over weight replicates; it is not a
/// confidence interval and carries no coverage claim.
#[derive(Clone, Debug, PartialEq)]
pub struct StackedFunctionalUncertainty {
    point: f64,
    within_variance: f64,
    weight_variance: f64,
    variance: f64,
    replicates: usize,
    dependence: CandidateDependence,
    candidate_points: Vec<f64>,
    candidate_variances: Vec<f64>,
}

impl StackedFunctionalUncertainty {
    /// The stacked contrast `sum_k w_k c_k` at the full-sample weights.
    #[must_use]
    pub fn point(&self) -> f64 {
        self.point
    }

    /// Mean over replicates of the within-candidate variance given the weights.
    #[must_use]
    pub fn within_variance(&self) -> f64 {
        self.within_variance
    }

    /// Sample variance over replicates of the stacked contrast: the uncertainty
    /// contributed by the weights (zero without replicates).
    #[must_use]
    pub fn weight_variance(&self) -> f64 {
        self.weight_variance
    }

    /// Total variance: within plus weight.
    #[must_use]
    pub fn variance(&self) -> f64 {
        self.variance
    }

    /// Square root of [`Self::variance`].
    #[must_use]
    pub fn standard_error(&self) -> f64 {
        self.variance.sqrt()
    }

    /// Bootstrap replicates used (zero when the stack has none).
    #[must_use]
    pub fn replicates(&self) -> usize {
        self.replicates
    }

    /// The cross-candidate dependence assumption the within term used.
    #[must_use]
    pub fn dependence(&self) -> CandidateDependence {
        self.dependence
    }

    /// Each candidate's own contrast value, in candidate order.
    #[must_use]
    pub fn candidate_points(&self) -> &[f64] {
        &self.candidate_points
    }

    /// Each candidate's own delta-method variance, in candidate order.
    #[must_use]
    pub fn candidate_variances(&self) -> &[f64] {
        &self.candidate_variances
    }

    /// Method label.
    #[must_use]
    pub fn method(&self) -> &'static str {
        "stacked_delta_method_total_variance"
    }
}

fn weighted(weights: &[f64], values: &[f64]) -> f64 {
    weights.iter().zip(values).map(|(w, v)| w * v).sum()
}

/// Sample variance over bootstrap replicates of `sum_k w_bk values_k`.
fn weight_replicate_variance(bootstrap: Option<&StackingBootstrap>, values: &[f64]) -> f64 {
    let Some(b) = bootstrap else { return 0.0 };
    let r = b.replicates();
    if r < 2 {
        return 0.0;
    }
    let draws: Vec<f64> =
        (0..r).filter_map(|i| b.replicate(i)).map(|w| weighted(w, values)).collect();
    let mean = draws.iter().sum::<f64>() / draws.len() as f64;
    draws.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / (draws.len() - 1) as f64
}

fn total_uncertainty(
    weights: &StackedWeights,
    points: &[f64],
    variances: &[f64],
    dependence: CandidateDependence,
) -> StackedFunctionalUncertainty {
    let point = weighted(&weights.weights, points);
    let (within, replicates) = match weights.bootstrap() {
        Some(b) if b.replicates() > 0 => {
            let sum: f64 = (0..b.replicates())
                .filter_map(|i| b.replicate(i))
                .map(|w| dependence.within(w, variances))
                .sum();
            (sum / b.replicates() as f64, b.replicates())
        }
        _ => (dependence.within(&weights.weights, variances), 0),
    };
    let weight_variance = weight_replicate_variance(weights.bootstrap(), points);
    StackedFunctionalUncertainty {
        point,
        within_variance: within,
        weight_variance,
        variance: within + weight_variance,
        replicates,
        dependence,
        candidate_points: points.to_vec(),
        candidate_variances: variances.to_vec(),
    }
}

/// A finite mixture of normal distributions.
///
/// The law of a stacked outcome or of a stacked contrast with each candidate's
/// own normal law as a component. Quantiles are found by bracketing and
/// bisection of the monotone mixture distribution function; a component with
/// zero standard deviation is a point mass.
#[derive(Clone, Debug, PartialEq)]
pub struct NormalMixture {
    components: Vec<(f64, f64, f64)>,
}

impl NormalMixture {
    /// A mixture from `(weight, mean, standard deviation)` components.
    ///
    /// # Errors
    /// No component, a non-finite value, a negative weight or standard
    /// deviation, or weights not summing to one within `1e-9`.
    pub fn new(components: Vec<(f64, f64, f64)>) -> Result<Self, StackedError> {
        if components.is_empty() {
            return Err(StackedError::InvalidWeights("a mixture needs a component"));
        }
        if components.iter().any(|&(w, m, s)| {
            !w.is_finite() || !m.is_finite() || !s.is_finite() || w < 0.0 || s < 0.0
        }) {
            return Err(StackedError::InvalidWeights(
                "mixture components must be finite with nonnegative weight and sd",
            ));
        }
        if (components.iter().map(|c| c.0).sum::<f64>() - 1.0).abs() > WEIGHT_SUM_TOLERANCE {
            return Err(StackedError::InvalidWeights("mixture weights must sum to one"));
        }
        Ok(Self { components })
    }

    /// The `(weight, mean, standard deviation)` components.
    #[must_use]
    pub fn components(&self) -> &[(f64, f64, f64)] {
        &self.components
    }

    /// Mean of the mixture.
    #[must_use]
    pub fn mean(&self) -> f64 {
        self.components.iter().map(|&(w, m, _)| w * m).sum()
    }

    /// Variance of the mixture: within plus between component variance.
    #[must_use]
    pub fn variance(&self) -> f64 {
        let mean = self.mean();
        self.components.iter().map(|&(w, m, s)| w * (s * s + (m - mean) * (m - mean))).sum()
    }

    /// Distribution function at `x`.
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        self.components
            .iter()
            .map(
                |&(w, m, s)| {
                    if s == 0.0 { if x >= m { w } else { 0.0 } } else { w * norm_cdf((x - m) / s) }
                },
            )
            .sum()
    }

    /// The smallest `x` with `cdf(x) >= p`, for `p` in `(0, 1)`.
    ///
    /// # Errors
    /// A probability outside `(0, 1)`, or a bracket that cannot be found.
    pub fn quantile(&self, p: f64) -> Result<f64, StackedError> {
        if !(p > 0.0 && p < 1.0) {
            return Err(StackedError::Unsupported("quantile probability must be in (0, 1)".into()));
        }
        let active = || self.components.iter().filter(|c| c.0 > 0.0);
        let mut lo = active().map(|&(_, m, s)| m - 10.0 * s).fold(f64::INFINITY, f64::min);
        let mut hi = active().map(|&(_, m, s)| m + 10.0 * s).fold(f64::NEG_INFINITY, f64::max);
        if lo >= hi {
            lo -= 1.0;
            hi += 1.0;
        }
        let mut width = hi - lo;
        for _ in 0..256 {
            if self.cdf(lo) <= p {
                break;
            }
            lo -= width;
            width *= 2.0;
        }
        width = hi - lo;
        for _ in 0..256 {
            if self.cdf(hi) >= p {
                break;
            }
            hi += width;
            width *= 2.0;
        }
        if !(self.cdf(lo) <= p && self.cdf(hi) >= p && lo.is_finite() && hi.is_finite()) {
            return Err(StackedError::Unsupported("quantile bracket not found".into()));
        }
        for _ in 0..300 {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            if self.cdf(mid) < p {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(0.5 * (lo + hi))
    }

    /// The equal-tailed interval `[q((1-level)/2), q((1+level)/2)]` of the
    /// mixture.
    ///
    /// # Errors
    /// A level outside `(0, 1)`, or as [`Self::quantile`].
    pub fn central_interval(&self, level: f64) -> Result<(f64, f64), StackedError> {
        if !(level > 0.0 && level < 1.0) {
            return Err(StackedError::Unsupported("interval level must be in (0, 1)".into()));
        }
        let tail = 0.5 * (1.0 - level);
        Ok((self.quantile(tail)?, self.quantile(1.0 - tail)?))
    }
}

fn component_assignments(
    weights: &[f64],
    n_rows: usize,
    ctx: &ExecutionContext,
) -> Result<Vec<usize>, StackedError> {
    let mut rng =
        ctx.rng.stream_for(COMPOSITION_STREAM_DOMAIN, noise_stream_index(3, "stacked_candidate"));
    let mut out = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        if r % 4096 == 4095 && ctx.cancellation.is_cancelled() {
            return Err(CompositionError::Cancelled.into());
        }
        let u = rng.next_f64();
        out.push(
            categorical_from_u(u, weights)
                .ok_or(StackedError::InvalidWeights("weights carry no positive mass"))?,
        );
    }
    Ok(out)
}

// ----------------------------------------------------------- linear Gaussian

/// Log density of each validation row under the observational joint Gaussian
/// law of a composed linear-Gaussian model.
///
/// `rows` is keyed by variable name (any column order, extra columns ignored);
/// every model variable must be present. `label` names the candidate in
/// refusals.
///
/// # Errors
/// Empty or ragged rows, a missing variable, a non-finite value, a singular
/// observational covariance, or a non-finite density.
pub fn linear_gaussian_held_out_log_density(
    model: &ComposedLinearGaussian,
    rows: &SampleTable,
    label: &str,
) -> Result<Vec<f64>, StackedError> {
    if rows.variables.len() != rows.columns.len() {
        return Err(StackedError::MalformedRows("variables and columns differ in count"));
    }
    let n = rows.columns.first().map_or(0, Vec::len);
    if n == 0 {
        return Err(StackingError::EmptyValidation.into());
    }
    if rows.columns.iter().any(|c| c.len() != n) {
        return Err(StackedError::MalformedRows("columns have unequal length"));
    }
    let vars = model.variables();
    let m = vars.len();
    let mut idx = Vec::with_capacity(m);
    for v in vars {
        let Some(pos) = rows.variables.iter().position(|x| x == v) else {
            return Err(StackedError::MissingVariable(v.clone()));
        };
        if let Some(r) = rows.columns[pos].iter().position(|x| !x.is_finite()) {
            return Err(StackedError::NonFiniteObservation { row: r, variable: v.clone() });
        }
        idx.push(pos);
    }
    let law = model.law(&[])?;
    let chol = cholesky_lower(law.covariance_matrix(), m)
        .ok_or_else(|| StackedError::SingularCandidate { candidate: label.to_owned() })?;
    let log_det: f64 = (0..m).map(|i| chol[i * m + i].ln()).sum::<f64>() * 2.0;
    let constant = m as f64 * (2.0 * std::f64::consts::PI).ln() + log_det;
    let mean = law.mean();
    let mut z = vec![0.0_f64; m];
    let mut out = Vec::with_capacity(n);
    for r in 0..n {
        let mut quad = 0.0;
        for i in 0..m {
            let mut s = rows.columns[idx[i]][r] - mean[i];
            for k in 0..i {
                s -= chol[i * m + k] * z[k];
            }
            z[i] = s / chol[i * m + i];
            quad += z[i] * z[i];
        }
        let lp = -0.5 * (constant + quad);
        if !lp.is_finite() {
            return Err(StackedError::NonFiniteDensity { candidate: label.to_owned(), row: r });
        }
        out.push(lp);
    }
    Ok(out)
}

/// The `n x K` held-out log density matrix of linear-Gaussian candidates on
/// validation rows, ready for [`antecedent_stats::stacking`].
///
/// # Errors
/// Fewer than two or incompatible candidates, a matrix the context's memory cannot admit,
/// or any error of [`linear_gaussian_held_out_log_density`].
pub fn linear_gaussian_log_density_matrix(
    candidates: &[Candidate<ComposedLinearGaussian>],
    rows: &SampleTable,
    ctx: &ExecutionContext,
) -> Result<StackingInput, StackedError> {
    check_labels(candidates)?;
    check_linear_gaussian_compatible(candidates)?;
    let units = rows.columns.first().map_or(0, Vec::len);
    let _matrix = admit_density_matrix(ctx, units, candidates.len())?;
    let columns: Vec<Vec<f64>> = candidates
        .iter()
        .map(|c| linear_gaussian_held_out_log_density(&c.model, rows, &c.label))
        .collect::<Result<_, _>>()?;
    interleave(&columns)
}

/// What a regime of validation rows needs of one candidate, computed once per distinct regime.
struct RegimeDensity {
    free: Vec<usize>,
    mean: Vec<f64>,
    chol: Vec<f64>,
    constant: f64,
}

/// Held-out log density of each validation row under the mutilated law of `model` in the
/// regime the row was observed in.
///
/// A row observed under `do(S = s)` contributes the density of the non-intervened variables
/// under that intervention, the marginal of the mutilated joint law on those coordinates
/// (Cooper and Yoo 1999; Hauser and Buhlmann 2012). The intervened coordinates add no density:
/// the value recorded for them is not scored. `regimes[r]` lists the variables fixed in row `r`
/// and their values; an empty regime is an observational row and scores as
/// [`linear_gaussian_held_out_log_density`] does.
///
/// # Errors
/// As [`linear_gaussian_held_out_log_density`], a regime count that differs from the row count,
/// a regime that fixes an unknown variable or every variable, and cancellation.
pub fn linear_gaussian_held_out_log_density_under(
    model: &ComposedLinearGaussian,
    rows: &SampleTable,
    regimes: &[Vec<(String, f64)>],
    label: &str,
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, StackedError> {
    if rows.variables.len() != rows.columns.len() {
        return Err(StackedError::MalformedRows("variables and columns differ in count"));
    }
    let n = rows.columns.first().map_or(0, Vec::len);
    if n == 0 {
        return Err(StackingError::EmptyValidation.into());
    }
    if rows.columns.iter().any(|c| c.len() != n) {
        return Err(StackedError::MalformedRows("columns have unequal length"));
    }
    if regimes.len() != n {
        return Err(StackedError::RegimeCount { rows: n, regimes: regimes.len() });
    }
    let vars = model.variables();
    let m = vars.len();
    let mut idx = Vec::with_capacity(m);
    for v in vars {
        let Some(pos) = rows.variables.iter().position(|x| x == v) else {
            return Err(StackedError::MissingVariable(v.clone()));
        };
        idx.push(pos);
    }
    let mut prepared: std::collections::BTreeMap<Vec<(String, u64)>, RegimeDensity> =
        std::collections::BTreeMap::new();
    let mut out = Vec::with_capacity(n);
    for r in 0..n {
        if r % 4096 == 4095 && ctx.cancellation.is_cancelled() {
            return Err(CompositionError::Cancelled.into());
        }
        let mut key: Vec<(String, u64)> =
            regimes[r].iter().map(|(v, x)| (v.clone(), x.to_bits())).collect();
        key.sort();
        if !prepared.contains_key(&key) {
            let mut fixed = vec![false; m];
            for (variable, _) in &key {
                let Some(i) = vars.iter().position(|v| v == variable) else {
                    return Err(StackedError::UnknownIntervenedVariable {
                        row: r,
                        variable: variable.clone(),
                    });
                };
                fixed[i] = true;
            }
            let free: Vec<usize> = (0..m).filter(|i| !fixed[*i]).collect();
            if free.is_empty() {
                return Err(StackedError::DegenerateInterventionalRow { row: r });
            }
            let interventions: Vec<(&str, f64)> =
                regimes[r].iter().map(|(v, x)| (v.as_str(), *x)).collect();
            let law = model.law(&interventions)?;
            let k = free.len();
            let mut sub = vec![0.0_f64; k * k];
            for (a, &i) in free.iter().enumerate() {
                for (b, &j) in free.iter().enumerate() {
                    sub[a * k + b] = law.covariance_matrix()[i * m + j];
                }
            }
            let chol = cholesky_lower(&sub, k)
                .ok_or_else(|| StackedError::SingularCandidate { candidate: label.to_owned() })?;
            let log_det: f64 = (0..k).map(|i| chol[i * k + i].ln()).sum::<f64>() * 2.0;
            let constant = k as f64 * (2.0 * std::f64::consts::PI).ln() + log_det;
            let mean = free.iter().map(|&i| law.mean()[i]).collect();
            prepared.insert(key.clone(), RegimeDensity { free, mean, chol, constant });
        }
        let regime = &prepared[&key];
        let k = regime.free.len();
        let mut z = vec![0.0_f64; k];
        let mut quad = 0.0;
        for a in 0..k {
            let column = &rows.columns[idx[regime.free[a]]];
            if !column[r].is_finite() {
                return Err(StackedError::NonFiniteObservation {
                    row: r,
                    variable: vars[regime.free[a]].clone(),
                });
            }
            let mut s = column[r] - regime.mean[a];
            for b in 0..a {
                s -= regime.chol[a * k + b] * z[b];
            }
            z[a] = s / regime.chol[a * k + a];
            quad += z[a] * z[a];
        }
        let lp = -0.5 * (regime.constant + quad);
        if !lp.is_finite() {
            return Err(StackedError::NonFiniteDensity { candidate: label.to_owned(), row: r });
        }
        out.push(lp);
    }
    Ok(out)
}

/// The `n x K` held-out log density matrix of linear-Gaussian candidates on rows observed in
/// declared regimes, ready for [`antecedent_stats::stacking`].
///
/// # Errors
/// As [`linear_gaussian_log_density_matrix`] and
/// [`linear_gaussian_held_out_log_density_under`].
pub fn linear_gaussian_log_density_matrix_under(
    candidates: &[Candidate<ComposedLinearGaussian>],
    rows: &SampleTable,
    regimes: &[Vec<(String, f64)>],
    ctx: &ExecutionContext,
) -> Result<StackingInput, StackedError> {
    check_labels(candidates)?;
    check_linear_gaussian_compatible(candidates)?;
    let units = rows.columns.first().map_or(0, Vec::len);
    let _matrix = admit_density_matrix(ctx, units, candidates.len())?;
    let columns: Vec<Vec<f64>> = candidates
        .iter()
        .map(|c| linear_gaussian_held_out_log_density_under(&c.model, rows, regimes, &c.label, ctx))
        .collect::<Result<_, _>>()?;
    interleave(&columns)
}

fn interleave(columns: &[Vec<f64>]) -> Result<StackingInput, StackedError> {
    let k = columns.len();
    let n = columns.first().map_or(0, Vec::len);
    let mut flat = Vec::with_capacity(n * k);
    for i in 0..n {
        for column in columns {
            flat.push(column[i]);
        }
    }
    Ok(StackingInput::new(flat, n, k)?)
}

/// Candidates of one stack answer for one population and regime: a mixture of compositions
/// built for different contexts would be scored on one validation set as if the contexts were
/// exchangeable, which stacking does not establish.
fn check_same_target(
    first: &MechanismContext,
    other: &MechanismContext,
    label: &str,
) -> Result<(), StackedError> {
    if first == other {
        return Ok(());
    }
    Err(StackedError::IncompatibleCandidate {
        candidate: label.to_owned(),
        reason: "the target population or regime differs from the first candidate's".into(),
    })
}

fn check_linear_gaussian_compatible(
    candidates: &[Candidate<ComposedLinearGaussian>],
) -> Result<(), StackedError> {
    let signature = |m: &ComposedLinearGaussian| -> Vec<(String, String, String)> {
        m.spec()
            .mechanisms
            .iter()
            .map(|d| (d.variable.clone(), d.output_units.clone(), d.output_transform.clone()))
            .collect()
    };
    let first = signature(&candidates[0].model);
    for c in &candidates[1..] {
        check_same_target(&candidates[0].model.spec().target, &c.model.spec().target, &c.label)?;
        let sig = signature(&c.model);
        if sig != first {
            let reason =
                if sig.len() == first.len() && sig.iter().zip(&first).all(|(a, b)| a.0 == b.0) {
                    "output units or transforms differ"
                } else {
                    "the variable sets differ"
                };
            return Err(StackedError::IncompatibleCandidate {
                candidate: c.label.clone(),
                reason: reason.into(),
            });
        }
    }
    Ok(())
}

/// The evidence the mechanisms of one composition declare.
///
/// A mechanism written down, not estimated, rests on no observations. A fitted
/// or externally bound mechanism contributes the provenance identity when that
/// text is a ledger digest. A provenance label does not name observations, so
/// that mechanism's evidence is undeclared, and so is the union.
#[must_use]
pub fn mechanisms_law_evidence(mechanisms: &[MechanismDescriptor]) -> LawEvidence {
    let mut evidence = LawEvidence::none();
    for mechanism in mechanisms {
        let part = match mechanism.provenance.origin {
            MechanismOrigin::Declared => LawEvidence::none(),
            MechanismOrigin::Fitted | MechanismOrigin::ExternalBinding => {
                match antecedent_core::digest_from_hex(mechanism.provenance.evidence_id.trim()) {
                    Some(bytes) => LawEvidence::declared(vec![SemanticDigest::from_bytes(bytes)]),
                    None => LawEvidence::undeclared(),
                }
            }
        };
        evidence = evidence.union(&part);
    }
    evidence
}

fn parent_evidence<M>(
    candidates: &[Candidate<M>],
    mechanisms: impl Fn(&M) -> &[MechanismDescriptor],
) -> LawEvidence {
    let mut evidence = LawEvidence::none();
    for candidate in candidates {
        evidence = evidence.union(&mechanisms_law_evidence(mechanisms(candidate.model())));
    }
    evidence
}

/// A stack of alternative composed linear-Gaussian models with stacking
/// weights.
#[derive(Clone, Debug)]
pub struct StackedLinearGaussian {
    candidates: Vec<Candidate<ComposedLinearGaussian>>,
    weights: StackedWeights,
    /// Fit evidence of the candidates' mechanisms.
    parents: LawEvidence,
    /// Evidence of the weights. Absent until the caller states it: the rows a
    /// fit scored, or the fact that supplied weights rest on no further
    /// observations. Until then [`Self::evidence`] is undeclared, because the
    /// parent identities alone do not say what else the weights rest on.
    weights_evidence: Option<LawEvidence>,
}

impl StackedLinearGaussian {
    /// A stack from candidates and weights (for example retained weights).
    ///
    /// # Errors
    /// Fewer than two candidates, repeated labels, candidates over different
    /// variables, units or transforms, or weights of another length.
    pub fn new(
        candidates: Vec<Candidate<ComposedLinearGaussian>>,
        weights: StackedWeights,
    ) -> Result<Self, StackedError> {
        check_labels(&candidates)?;
        check_linear_gaussian_compatible(&candidates)?;
        if weights.weights.len() != candidates.len() {
            return Err(StackedError::InvalidWeights("one weight per candidate is required"));
        }
        let parents = parent_evidence(&candidates, |model| &model.spec().mechanisms);
        Ok(Self { candidates, weights, parents, weights_evidence: None })
    }

    /// State the evidence the weights rest on.
    ///
    /// The stack's evidence is the union of this set and the candidates'
    /// mechanism evidence, and is undeclared when either is. `None` from
    /// [`Self::new`] is the unstated case, including a fit whose validation
    /// rows were not ledger identities; pass [`LawEvidence::none`] when the
    /// weights rest on no further observations.
    #[must_use]
    pub fn and_evidence(mut self, evidence: LawEvidence) -> Self {
        self.weights_evidence = Some(evidence);
        self
    }

    /// The evidence of the stacked law.
    ///
    /// Undeclared when the weight evidence was not stated, or when any
    /// candidate mechanism names a provenance label rather than a ledger
    /// identity.
    #[must_use]
    pub fn evidence(&self) -> LawEvidence {
        match &self.weights_evidence {
            Some(evidence) => self.parents.union(evidence),
            None => LawEvidence::undeclared(),
        }
    }

    /// Score the candidates on independently retained validation rows, fit the
    /// stacking weights and bootstrap them.
    ///
    /// # Errors
    /// As [`linear_gaussian_log_density_matrix`] and the stacking fit.
    pub fn fit(
        candidates: Vec<Candidate<ComposedLinearGaussian>>,
        validation: &SampleTable,
        options: &StackedFitOptions,
        ctx: &ExecutionContext,
    ) -> Result<Self, StackedError> {
        let input = linear_gaussian_log_density_matrix(&candidates, validation, ctx)?;
        Self::fit_from_log_densities(candidates, &input, options, ctx)
    }

    /// As [`Self::fit`] from a precomputed held-out log density matrix whose
    /// columns follow the candidate order.
    ///
    /// # Errors
    /// A matrix over a different number of candidates, or as [`Self::new`].
    pub fn fit_from_log_densities(
        candidates: Vec<Candidate<ComposedLinearGaussian>>,
        input: &StackingInput,
        options: &StackedFitOptions,
        ctx: &ExecutionContext,
    ) -> Result<Self, StackedError> {
        if input.candidates() != candidates.len() {
            return Err(StackedError::InvalidWeights("density matrix and candidates disagree"));
        }
        let weights = fit_weights(input, options, ctx)?;
        Self::new(candidates, weights)
    }

    /// The candidates in weight order.
    #[must_use]
    pub fn candidates(&self) -> &[Candidate<ComposedLinearGaussian>] {
        &self.candidates
    }

    /// The stacking weights.
    #[must_use]
    pub fn weights(&self) -> &StackedWeights {
        &self.weights
    }

    /// Each candidate's own contrast value.
    ///
    /// # Errors
    /// As [`ComposedLinearGaussian::mean_contrast`].
    pub fn candidate_mean_contrasts(
        &self,
        contrast: &MeanContrast,
    ) -> Result<Vec<f64>, StackedError> {
        self.candidates.iter().map(|c| Ok(c.model.mean_contrast(contrast)?)).collect()
    }

    /// The stacked contrast `sum_k w_k c_k`.
    ///
    /// # Errors
    /// As [`ComposedLinearGaussian::mean_contrast`].
    pub fn mixture_mean_contrast(&self, contrast: &MeanContrast) -> Result<f64, StackedError> {
        Ok(weighted(&self.weights.weights, &self.candidate_mean_contrasts(contrast)?))
    }

    /// Uncertainty of the stacked contrast: within-candidate parameter
    /// uncertainty and weight uncertainty, combined by the law of total
    /// variance over the weight replicates (see the module documentation).
    ///
    /// # Errors
    /// As [`ComposedLinearGaussian::mean_contrast_uncertainty`] for any
    /// candidate (a candidate without a declared parameter law refuses the
    /// whole claim).
    pub fn mean_contrast_uncertainty(
        &self,
        contrast: &MeanContrast,
        dependence: CandidateDependence,
    ) -> Result<StackedFunctionalUncertainty, StackedError> {
        let mut points = Vec::with_capacity(self.candidates.len());
        let mut variances = Vec::with_capacity(self.candidates.len());
        for c in &self.candidates {
            let u = c.model.mean_contrast_uncertainty(contrast)?;
            points.push(u.point);
            variances.push(u.variance);
        }
        Ok(total_uncertainty(&self.weights, &points, &variances, dependence))
    }

    /// The stacked law of `outcome` under `do(interventions)`: the mixture of
    /// the candidates' normal interventional laws at the point weights.
    ///
    /// # Errors
    /// As [`ComposedLinearGaussian::law`], or an unknown outcome.
    pub fn outcome_mixture(
        &self,
        interventions: &[(&str, f64)],
        outcome: &str,
    ) -> Result<NormalMixture, StackedError> {
        let mut components = Vec::with_capacity(self.candidates.len());
        for (c, &w) in self.candidates.iter().zip(&self.weights.weights) {
            let law = c.model.law(interventions)?;
            let (Some(mean), Some(variance)) = (law.mean_of(outcome), law.variance_of(outcome))
            else {
                return Err(CompositionError::Unsupported {
                    message: format!("unknown outcome `{outcome}`"),
                }
                .into());
            };
            components.push((w, mean, variance.max(0.0).sqrt()));
        }
        NormalMixture::new(components)
    }

    /// Equal-tailed interval of the stacked outcome law at `level`.
    ///
    /// # Errors
    /// As [`Self::outcome_mixture`] and [`NormalMixture::central_interval`].
    pub fn outcome_interval(
        &self,
        interventions: &[(&str, f64)],
        outcome: &str,
        level: f64,
    ) -> Result<(f64, f64), StackedError> {
        self.outcome_mixture(interventions, outcome)?.central_interval(level)
    }

    /// The model-averaged description of a contrast: component `k` is
    /// `Normal(c_k, V_k)` (candidate `k`'s contrast and its delta-method
    /// variance) with weight `w_k`, so the mixture carries both between-candidate
    /// disagreement and within-candidate parameter uncertainty. Its equal-tailed
    /// interval is claimed at the nominal level for candidates fitted on disjoint
    /// evidence when one candidate is the generating structure.
    ///
    /// # Errors
    /// As [`ComposedLinearGaussian::mean_contrast_uncertainty`] for any candidate.
    pub fn contrast_mixture(&self, contrast: &MeanContrast) -> Result<NormalMixture, StackedError> {
        let mut components = Vec::with_capacity(self.candidates.len());
        for (c, &w) in self.candidates.iter().zip(&self.weights.weights) {
            let u = c.model.mean_contrast_uncertainty(contrast)?;
            components.push((w, u.point, u.variance.max(0.0).sqrt()));
        }
        NormalMixture::new(components)
    }

    /// Equal-tailed interval of [`Self::contrast_mixture`] at `level`.
    ///
    /// # Errors
    /// As [`Self::contrast_mixture`] and [`NormalMixture::central_interval`].
    pub fn contrast_interval(
        &self,
        contrast: &MeanContrast,
        level: f64,
    ) -> Result<(f64, f64), StackedError> {
        self.contrast_mixture(contrast)?.central_interval(level)
    }

    /// Draw `n_rows` units from the stacked law under `do(interventions)`.
    ///
    /// Row `r` is row `r` of the candidate drawn for it with probability
    /// `w_k`; candidate draws use the composition's name-keyed noise streams and
    /// the assignment uses its own keyed stream, so the result is a function of
    /// the context seed alone.
    ///
    /// # Errors
    /// As [`ComposedLinearGaussian::sample`].
    pub fn sample(
        &self,
        interventions: &[(&str, f64)],
        n_rows: usize,
        ctx: &ExecutionContext,
    ) -> Result<SampleTable, StackedError> {
        let tables: Vec<SampleTable> = self
            .candidates
            .iter()
            .map(|c| c.model.sample(interventions, n_rows, ctx))
            .collect::<Result<_, _>>()?;
        let assign = component_assignments(&self.weights.weights, n_rows, ctx)?;
        let variables = tables[0].variables.clone();
        let columns: Vec<Vec<f64>> = (0..variables.len())
            .map(|v| assign.iter().enumerate().map(|(r, &k)| tables[k].columns[v][r]).collect())
            .collect();
        Ok(SampleTable { variables, columns })
    }
}

// ------------------------------------------------------------------- finite

/// Validation rows of a finite composition: level names keyed by variable.
#[derive(Clone, Debug, PartialEq)]
pub struct FiniteValidationRows {
    variables: Vec<String>,
    rows: Vec<Vec<String>>,
}

impl FiniteValidationRows {
    /// Rows of level names, one entry per variable in `variables` order.
    ///
    /// # Errors
    /// No row, or a row whose length differs from the variable count.
    pub fn new(variables: Vec<String>, rows: Vec<Vec<String>>) -> Result<Self, StackedError> {
        if rows.is_empty() {
            return Err(StackingError::EmptyValidation.into());
        }
        if rows.iter().any(|r| r.len() != variables.len()) {
            return Err(StackedError::MalformedRows("a row differs in length from the variables"));
        }
        Ok(Self { variables, rows })
    }

    /// The variables, in column order.
    #[must_use]
    pub fn variables(&self) -> &[String] {
        &self.variables
    }

    /// The rows of level names, one entry per variable in [`Self::variables`] order.
    #[must_use]
    pub fn rows(&self) -> &[Vec<String>] {
        &self.rows
    }

    /// Number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether there are no rows (never true for a constructed value).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

/// Log probability of each validation row's observed cell under the exactly
/// enumerated observational law of a composed finite model.
///
/// # Errors
/// A missing variable, an unknown level, a zero-probability observed cell
/// (refused by candidate `label`), or a cancelled enumeration.
pub fn finite_held_out_log_probability(
    model: &ComposedFinite,
    rows: &FiniteValidationRows,
    label: &str,
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, StackedError> {
    let law = model.law(&[], ctx)?;
    let vars = law.variables();
    let levels = law.levels();
    let n = vars.len();
    let mut strides = vec![1_usize; n];
    for i in (0..n.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * levels[i + 1].len();
    }
    let mut columns = Vec::with_capacity(n);
    for v in vars {
        let Some(pos) = rows.variables.iter().position(|x| x == v) else {
            return Err(StackedError::MissingVariable(v.clone()));
        };
        columns.push(pos);
    }
    let mut out = Vec::with_capacity(rows.rows.len());
    for (r, row) in rows.rows.iter().enumerate() {
        let mut state = 0_usize;
        for i in 0..n {
            let level = &row[columns[i]];
            let Some(l) = levels[i].iter().position(|x| x == level) else {
                return Err(StackedError::UnknownLevel {
                    row: r,
                    variable: vars[i].clone(),
                    level: level.clone(),
                });
            };
            state += l * strides[i];
        }
        let p = law.probabilities()[state];
        if !p.is_finite() || p <= 0.0 {
            return Err(StackedError::ZeroProbabilityCell { candidate: label.to_owned(), row: r });
        }
        out.push(p.ln());
    }
    Ok(out)
}

/// The `n x K` held-out log probability matrix of finite candidates.
///
/// # Errors
/// Fewer than two or incompatible candidates, a matrix the context's memory cannot admit,
/// or any error of [`finite_held_out_log_probability`].
pub fn finite_log_probability_matrix(
    candidates: &[Candidate<ComposedFinite>],
    rows: &FiniteValidationRows,
    ctx: &ExecutionContext,
) -> Result<StackingInput, StackedError> {
    check_labels(candidates)?;
    check_finite_compatible(candidates)?;
    let _matrix = admit_density_matrix(ctx, rows.len(), candidates.len())?;
    let columns: Vec<Vec<f64>> = candidates
        .iter()
        .map(|c| finite_held_out_log_probability(&c.model, rows, &c.label, ctx))
        .collect::<Result<_, _>>()?;
    interleave(&columns)
}

/// Log probability of each validation row's observed cell under the truncated factorization of
/// the regime the row was observed in.
///
/// A row observed under `do(S = s)` contributes the probability of the non-intervened
/// coordinates in the enumerated law of the mutilated model, in which the intervened variables
/// sit at `s` with probability one (Cooper and Yoo 1999). The level recorded for an intervened
/// variable is not scored. An empty regime is an observational row.
///
/// # Errors
/// As [`finite_held_out_log_probability`], a regime count that differs from the row count, a
/// regime that fixes an unknown variable, an unknown level or every variable.
pub fn finite_held_out_log_probability_under(
    model: &ComposedFinite,
    rows: &FiniteValidationRows,
    regimes: &[Vec<(String, String)>],
    label: &str,
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, StackedError> {
    if regimes.len() != rows.rows.len() {
        return Err(StackedError::RegimeCount { rows: rows.rows.len(), regimes: regimes.len() });
    }
    let mut cache: std::collections::BTreeMap<Vec<(String, String)>, _> =
        std::collections::BTreeMap::new();
    let mut out = Vec::with_capacity(rows.rows.len());
    for (r, row) in rows.rows.iter().enumerate() {
        if ctx.cancellation.is_cancelled() {
            return Err(CompositionError::Cancelled.into());
        }
        let mut key = regimes[r].clone();
        key.sort();
        if !cache.contains_key(&key) {
            let interventions: Vec<(&str, &str)> =
                key.iter().map(|(v, l)| (v.as_str(), l.as_str())).collect();
            let known = model.variables();
            for (variable, _) in &key {
                if !known.iter().any(|v| v == variable) {
                    return Err(StackedError::UnknownIntervenedVariable {
                        row: r,
                        variable: variable.clone(),
                    });
                }
            }
            if key.len() >= known.len() {
                return Err(StackedError::DegenerateInterventionalRow { row: r });
            }
            cache.insert(key.clone(), model.law(&interventions, ctx)?);
        }
        let law = &cache[&key];
        let vars = law.variables();
        let levels = law.levels();
        let n = vars.len();
        let mut strides = vec![1_usize; n];
        for i in (0..n.saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * levels[i + 1].len();
        }
        let mut state = 0_usize;
        for i in 0..n {
            let level = if let Some((_, fixed)) = key.iter().find(|(v, _)| *v == vars[i]) {
                fixed
            } else {
                let Some(pos) = rows.variables.iter().position(|x| *x == vars[i]) else {
                    return Err(StackedError::MissingVariable(vars[i].clone()));
                };
                &row[pos]
            };
            let Some(l) = levels[i].iter().position(|x| x == level) else {
                return Err(StackedError::UnknownLevel {
                    row: r,
                    variable: vars[i].clone(),
                    level: level.clone(),
                });
            };
            state += l * strides[i];
        }
        let p = law.probabilities()[state];
        if !p.is_finite() || p <= 0.0 {
            return Err(StackedError::ZeroProbabilityCell { candidate: label.to_owned(), row: r });
        }
        out.push(p.ln());
    }
    Ok(out)
}

/// The `n x K` held-out log probability matrix of finite candidates on rows observed in declared
/// regimes.
///
/// # Errors
/// As [`finite_log_probability_matrix`] and [`finite_held_out_log_probability_under`].
pub fn finite_log_probability_matrix_under(
    candidates: &[Candidate<ComposedFinite>],
    rows: &FiniteValidationRows,
    regimes: &[Vec<(String, String)>],
    ctx: &ExecutionContext,
) -> Result<StackingInput, StackedError> {
    check_labels(candidates)?;
    check_finite_compatible(candidates)?;
    let _matrix = admit_density_matrix(ctx, rows.len(), candidates.len())?;
    let columns: Vec<Vec<f64>> = candidates
        .iter()
        .map(|c| finite_held_out_log_probability_under(&c.model, rows, regimes, &c.label, ctx))
        .collect::<Result<_, _>>()?;
    interleave(&columns)
}

fn check_finite_compatible(candidates: &[Candidate<ComposedFinite>]) -> Result<(), StackedError> {
    let signature = |m: &ComposedFinite| -> Vec<(String, Vec<String>)> {
        m.spec()
            .mechanisms
            .iter()
            .map(|d| {
                let levels = match &d.form {
                    MechanismForm::Tabular { levels, .. } => levels.clone(),
                    MechanismForm::LinearGaussian { .. } => Vec::new(),
                };
                (d.variable.clone(), levels)
            })
            .collect()
    };
    let first = signature(&candidates[0].model);
    for c in &candidates[1..] {
        check_same_target(&candidates[0].model.spec().target, &c.model.spec().target, &c.label)?;
        let sig = signature(&c.model);
        if sig != first {
            let reason = if sig.iter().map(|s| &s.0).eq(first.iter().map(|s| &s.0)) {
                "the levels of a variable differ"
            } else {
                "the variable sets differ"
            };
            return Err(StackedError::IncompatibleCandidate {
                candidate: c.label.clone(),
                reason: reason.into(),
            });
        }
    }
    Ok(())
}

/// The stacked distribution of one finite outcome.
#[derive(Clone, Debug, PartialEq)]
pub struct StackedDistribution {
    levels: Vec<String>,
    probabilities: Vec<f64>,
    weight_variance: Vec<f64>,
    candidate_probabilities: Vec<Vec<f64>>,
}

impl StackedDistribution {
    /// Levels in canonical order.
    #[must_use]
    pub fn levels(&self) -> &[String] {
        &self.levels
    }

    /// Exact mixture probabilities `sum_k w_k p_k(level)` at the point weights.
    #[must_use]
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// Sample variance over weight replicates of each level's probability
    /// (zero without replicates); parameter uncertainty inside a candidate is
    /// not propagated by the finite executor.
    #[must_use]
    pub fn weight_variance(&self) -> &[f64] {
        &self.weight_variance
    }

    /// Each candidate's own level probabilities (candidate-major).
    #[must_use]
    pub fn candidate_probabilities(&self) -> &[Vec<f64>] {
        &self.candidate_probabilities
    }
}

/// The stacked probability of one finite event.
#[derive(Clone, Debug, PartialEq)]
pub struct StackedProbability {
    point: f64,
    weight_variance: f64,
    candidates: Vec<f64>,
}

impl StackedProbability {
    /// Mixture probability at the point weights.
    #[must_use]
    pub fn point(&self) -> f64 {
        self.point
    }

    /// Sample variance over weight replicates (zero without replicates).
    #[must_use]
    pub fn weight_variance(&self) -> f64 {
        self.weight_variance
    }

    /// Square root of [`Self::weight_variance`].
    #[must_use]
    pub fn weight_standard_error(&self) -> f64 {
        self.weight_variance.sqrt()
    }

    /// Each candidate's own probability.
    #[must_use]
    pub fn candidates(&self) -> &[f64] {
        &self.candidates
    }
}

/// A stack of alternative composed finite models with stacking weights.
#[derive(Clone, Debug)]
pub struct StackedFinite {
    candidates: Vec<Candidate<ComposedFinite>>,
    weights: StackedWeights,
    /// Fit evidence of the candidates' mechanisms.
    parents: LawEvidence,
    /// Evidence of the weights. See [`StackedLinearGaussian::and_evidence`].
    weights_evidence: Option<LawEvidence>,
}

impl StackedFinite {
    /// A stack from candidates and weights.
    ///
    /// # Errors
    /// Fewer than two candidates, repeated labels, candidates over different
    /// variables or levels, or weights of another length.
    pub fn new(
        candidates: Vec<Candidate<ComposedFinite>>,
        weights: StackedWeights,
    ) -> Result<Self, StackedError> {
        check_labels(&candidates)?;
        check_finite_compatible(&candidates)?;
        if weights.weights.len() != candidates.len() {
            return Err(StackedError::InvalidWeights("one weight per candidate is required"));
        }
        let parents = parent_evidence(&candidates, |model| &model.spec().mechanisms);
        Ok(Self { candidates, weights, parents, weights_evidence: None })
    }

    /// As [`StackedLinearGaussian::and_evidence`].
    #[must_use]
    pub fn and_evidence(mut self, evidence: LawEvidence) -> Self {
        self.weights_evidence = Some(evidence);
        self
    }

    /// As [`StackedLinearGaussian::evidence`].
    #[must_use]
    pub fn evidence(&self) -> LawEvidence {
        match &self.weights_evidence {
            Some(evidence) => self.parents.union(evidence),
            None => LawEvidence::undeclared(),
        }
    }

    /// Score the candidates on validation rows, fit the weights and bootstrap
    /// them.
    ///
    /// # Errors
    /// As [`finite_log_probability_matrix`] and the stacking fit.
    pub fn fit(
        candidates: Vec<Candidate<ComposedFinite>>,
        validation: &FiniteValidationRows,
        options: &StackedFitOptions,
        ctx: &ExecutionContext,
    ) -> Result<Self, StackedError> {
        let input = finite_log_probability_matrix(&candidates, validation, ctx)?;
        Self::fit_from_log_densities(candidates, &input, options, ctx)
    }

    /// As [`Self::fit`] from a precomputed held-out log probability matrix whose
    /// columns follow the candidate order.
    ///
    /// # Errors
    /// A matrix over a different number of candidates, or as [`Self::new`].
    pub fn fit_from_log_densities(
        candidates: Vec<Candidate<ComposedFinite>>,
        input: &StackingInput,
        options: &StackedFitOptions,
        ctx: &ExecutionContext,
    ) -> Result<Self, StackedError> {
        if input.candidates() != candidates.len() {
            return Err(StackedError::InvalidWeights("density matrix and candidates disagree"));
        }
        let weights = fit_weights(input, options, ctx)?;
        Self::new(candidates, weights)
    }

    /// The candidates in weight order.
    #[must_use]
    pub fn candidates(&self) -> &[Candidate<ComposedFinite>] {
        &self.candidates
    }

    /// The stacking weights.
    #[must_use]
    pub fn weights(&self) -> &StackedWeights {
        &self.weights
    }

    /// Exact stacked distribution of `outcome` under `do(interventions)`.
    ///
    /// # Errors
    /// As [`ComposedFinite::law`], or an unknown outcome.
    pub fn outcome_distribution(
        &self,
        interventions: &[(&str, &str)],
        outcome: &str,
        ctx: &ExecutionContext,
    ) -> Result<StackedDistribution, StackedError> {
        let mut per_candidate: Vec<Vec<f64>> = Vec::with_capacity(self.candidates.len());
        let mut levels: Vec<String> = Vec::new();
        for c in &self.candidates {
            let marginal = c.model.law(interventions, ctx)?.marginal(outcome)?;
            levels = marginal.iter().map(|(l, _)| l.clone()).collect();
            per_candidate.push(marginal.into_iter().map(|(_, p)| p).collect());
        }
        let width = levels.len();
        let mut probabilities = Vec::with_capacity(width);
        let mut weight_variance = Vec::with_capacity(width);
        for l in 0..width {
            let values: Vec<f64> = per_candidate.iter().map(|p| p[l]).collect();
            probabilities.push(weighted(&self.weights.weights, &values));
            weight_variance.push(weight_replicate_variance(self.weights.bootstrap(), &values));
        }
        Ok(StackedDistribution {
            levels,
            probabilities,
            weight_variance,
            candidate_probabilities: per_candidate,
        })
    }

    /// Exact stacked probability that every named variable takes its named level
    /// under `do(interventions)`.
    ///
    /// # Errors
    /// As [`ComposedFinite::law`] and [`super::FiniteLaw::probability`].
    pub fn event_probability(
        &self,
        interventions: &[(&str, &str)],
        event: &[(&str, &str)],
        ctx: &ExecutionContext,
    ) -> Result<StackedProbability, StackedError> {
        let mut values = Vec::with_capacity(self.candidates.len());
        for c in &self.candidates {
            values.push(c.model.law(interventions, ctx)?.probability(event)?);
        }
        Ok(StackedProbability {
            point: weighted(&self.weights.weights, &values),
            weight_variance: weight_replicate_variance(self.weights.bootstrap(), &values),
            candidates: values,
        })
    }

    /// Draw `n_rows` units from the stacked law; each row holds the level index
    /// of every variable in canonical order, as [`ComposedFinite::sample`].
    ///
    /// # Errors
    /// As [`ComposedFinite::sample`].
    pub fn sample(
        &self,
        interventions: &[(&str, &str)],
        n_rows: usize,
        ctx: &ExecutionContext,
    ) -> Result<Vec<Vec<usize>>, StackedError> {
        let tables: Vec<Vec<Vec<usize>>> = self
            .candidates
            .iter()
            .map(|c| c.model.sample(interventions, n_rows, ctx))
            .collect::<Result<_, _>>()?;
        let assign = component_assignments(&self.weights.weights, n_rows, ctx)?;
        Ok(assign.iter().enumerate().map(|(r, &k)| tables[k][r].clone()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::super::descriptor::{
        ComposedModelSpec, ContextCoordinate, Domain, InvarianceDeclaration, MechanismContext,
        MechanismDescriptor, MechanismOrigin, MechanismProvenance, MechanismUncertainty,
        ParameterTerm, ParentBinding, PosteriorDependence, TabularRow, UncertaintyMeaning,
    };
    use super::super::gaussian::ContrastArm;
    use antecedent_core::SemanticDigest;
    use antecedent_stats::result_law::LawEvidence;

    use super::*;

    fn provenance(var: &str) -> MechanismProvenance {
        MechanismProvenance {
            origin: MechanismOrigin::Fitted,
            artifact_id: format!("fit:{var}"),
            evidence_id: format!("data:{var}"),
        }
    }

    fn context() -> MechanismContext {
        MechanismContext { population: "pop".into(), regime: "observational".into() }
    }

    fn lg(
        var: &str,
        intercept: f64,
        sigma: f64,
        parents: &[(&str, f64)],
        intercept_variance: Option<f64>,
    ) -> MechanismDescriptor {
        MechanismDescriptor {
            variable: var.into(),
            form: MechanismForm::LinearGaussian {
                intercept,
                sigma,
                coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
            },
            parents: parents
                .iter()
                .map(|(p, _)| ParentBinding {
                    variable: (*p).into(),
                    units: "u".into(),
                    transform: "identity".into(),
                    domain: Domain::Real,
                })
                .collect(),
            conditioning_set: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
            output_units: "u".into(),
            output_transform: "identity".into(),
            output_support: Domain::Real,
            context: context(),
            provenance: provenance(var),
            latents: Vec::new(),
            uncertainty: intercept_variance.map(|v| MechanismUncertainty {
                meaning: UncertaintyMeaning::SamplingDistribution,
                parameters: vec![ParameterTerm::Intercept],
                covariance: vec![v],
            }),
        }
    }

    fn spec_of(mechanisms: Vec<MechanismDescriptor>) -> ComposedModelSpec {
        let mut edges = Vec::new();
        for m in &mechanisms {
            for p in &m.parents {
                edges.push((p.variable.clone(), m.variable.clone()));
            }
        }
        ComposedModelSpec {
            target: context(),
            mechanisms,
            edges,
            invariances: Vec::new(),
            selection_diagrams: Vec::new(),
            dependence: PosteriorDependence::IndependentByDesign {
                justification: "disjoint evidence".into(),
            },
            admit_declared_mechanisms: false,
        }
    }

    fn x_model(intercept: f64, sigma: f64, variance: Option<f64>) -> ComposedLinearGaussian {
        ComposedLinearGaussian::compile(&spec_of(vec![lg("X", intercept, sigma, &[], variance)]))
            .unwrap()
    }

    fn x_with(evidence: &str) -> ComposedLinearGaussian {
        let mut descriptor = lg("X", 0.0, 1.0, &[], None);
        descriptor.provenance.evidence_id = evidence.to_owned();
        ComposedLinearGaussian::compile(&spec_of(vec![descriptor])).unwrap()
    }

    fn x_contrast() -> MeanContrast {
        MeanContrast {
            outcome: "X".into(),
            arms: vec![ContrastArm { weight: 1.0, interventions: Vec::new() }],
        }
    }

    fn rows_x(values: &[f64]) -> SampleTable {
        SampleTable { variables: vec!["X".into()], columns: vec![values.to_vec()] }
    }

    fn log_normal(x: f64, mean: f64, sd: f64) -> f64 {
        -0.5 * (2.0 * std::f64::consts::PI).ln() - sd.ln() - 0.5 * ((x - mean) / sd).powi(2)
    }

    #[test]
    fn joint_gaussian_log_density_matches_the_factorized_chain() {
        // X = 1 + 2 e, M = 0.5 + 2 X + e: p(x, m) = N(x; 1, 4) N(m; 0.5 + 2x, 1).
        let spec =
            spec_of(vec![lg("X", 1.0, 2.0, &[], None), lg("M", 0.5, 1.0, &[("X", 2.0)], None)]);
        let model = ComposedLinearGaussian::compile(&spec).unwrap();
        // Columns deliberately in a different order than the model's.
        let rows = SampleTable {
            variables: vec!["M".into(), "X".into()],
            columns: vec![vec![3.0, -1.0], vec![0.7, 2.0]],
        };
        let got = linear_gaussian_held_out_log_density(&model, &rows, "chain").unwrap();
        for (r, (&m, &x)) in rows.columns[0].iter().zip(&rows.columns[1]).enumerate() {
            let want = log_normal(x, 1.0, 2.0) + log_normal(m, 0.5 + 2.0 * x, 1.0);
            assert!((got[r] - want).abs() < 1e-12, "{} vs {want}", got[r]);
        }
    }

    #[test]
    fn held_out_density_refuses_bad_rows() {
        let model = x_model(0.0, 1.0, None);
        assert!(matches!(
            linear_gaussian_held_out_log_density(&model, &rows_x(&[]), "a"),
            Err(StackedError::Stacking(StackingError::EmptyValidation))
        ));
        assert!(matches!(
            linear_gaussian_held_out_log_density(&model, &rows_x(&[0.0, f64::NAN]), "a"),
            Err(StackedError::NonFiniteObservation { row: 1, .. })
        ));
        let other = SampleTable { variables: vec!["Z".into()], columns: vec![vec![0.0]] };
        assert!(matches!(
            linear_gaussian_held_out_log_density(&model, &other, "a"),
            Err(StackedError::MissingVariable(v)) if v == "X"
        ));
        // A deterministic mechanism has no joint density.
        let degenerate = x_model(0.0, 0.0, None);
        assert!(matches!(
            linear_gaussian_held_out_log_density(&degenerate, &rows_x(&[0.0]), "d"),
            Err(StackedError::SingularCandidate { candidate }) if candidate == "d"
        ));
    }

    #[test]
    fn fitting_puts_the_weight_on_the_candidate_that_explains_validation() {
        let candidates = vec![
            Candidate::new("near", x_model(0.0, 1.0, None)),
            Candidate::new("far", x_model(5.0, 1.0, None)),
        ];
        let rows = rows_x(&[-0.5, 0.2, 0.1, -0.3, 0.6]);
        let stack = StackedLinearGaussian::fit(
            candidates,
            &rows,
            &StackedFitOptions::new(8, 11),
            &ExecutionContext::for_tests(1),
        )
        .unwrap();
        assert!(stack.weights().weights()[0] > 1.0 - 1e-6);
        assert_eq!(stack.weights().bootstrap().unwrap().replicates(), 8);
        assert!(stack.weights().fit().unwrap().converged());
        // The candidates name evidence as `data:{var}` and the fit was not given
        // ledger identities for the validation rows, so the observations the
        // stack rests on are unnamed.
        assert_eq!(stack.evidence(), LawEvidence::undeclared());
        let (fit_a, fit_b, validation) = (
            SemanticDigest::from_bytes([1; 32]),
            SemanticDigest::from_bytes([2; 32]),
            SemanticDigest::from_bytes([3; 32]),
        );
        let declared = StackedLinearGaussian::new(
            vec![
                Candidate::new("a", x_with(&fit_a.to_hex())),
                Candidate::new("b", x_with(&fit_b.to_hex())),
            ],
            StackedWeights::from_weights(vec![0.5, 0.5], None).unwrap(),
        )
        .unwrap()
        .and_evidence(LawEvidence::declared(vec![validation]));
        assert_eq!(declared.evidence(), LawEvidence::declared(vec![fit_a, fit_b, validation]));
    }

    #[test]
    fn stack_construction_refuses_incompatible_candidates() {
        let w = StackedWeights::from_weights(vec![0.5, 0.5], None).unwrap();
        let one = vec![Candidate::new("a", x_model(0.0, 1.0, None))];
        assert!(matches!(
            StackedLinearGaussian::new(one, w.clone()),
            Err(StackedError::TooFewCandidates { got: 1 })
        ));
        let dup = vec![
            Candidate::new("a", x_model(0.0, 1.0, None)),
            Candidate::new("a", x_model(1.0, 1.0, None)),
        ];
        assert!(matches!(
            StackedLinearGaussian::new(dup, w.clone()),
            Err(StackedError::DuplicateLabel(l)) if l == "a"
        ));
        let y_model =
            ComposedLinearGaussian::compile(&spec_of(vec![lg("Y", 0.0, 1.0, &[], None)])).unwrap();
        let mixed =
            vec![Candidate::new("x", x_model(0.0, 1.0, None)), Candidate::new("y", y_model)];
        assert!(matches!(
            StackedLinearGaussian::new(mixed, w),
            Err(StackedError::IncompatibleCandidate { candidate, .. }) if candidate == "y"
        ));
        assert!(StackedWeights::from_weights(vec![0.5, 0.6], None).is_err());
        assert!(StackedWeights::from_weights(vec![1.0, f64::NAN], None).is_err());
    }

    #[test]
    fn candidates_for_another_population_or_regime_are_refused() {
        let w = StackedWeights::from_weights(vec![0.5, 0.5], None).unwrap();
        for (population, regime) in [("other", "observational"), ("pop", "do(X)")] {
            let mut spec = spec_of(vec![lg("X", 1.0, 1.0, &[], None)]);
            spec.target = MechanismContext { population: population.into(), regime: regime.into() };
            // The mechanism is declared invariant across the differing coordinates, so the
            // composition admits it and the stack alone refuses the mismatched target.
            let declare = |coordinate, source: &str, target: &str| InvarianceDeclaration {
                variable: "X".into(),
                coordinate,
                source: source.into(),
                target: target.into(),
                assumption_id: "test-invariance".into(),
            };
            if population != "pop" {
                spec.invariances.push(declare(ContextCoordinate::Population, "pop", population));
            }
            if regime != "observational" {
                spec.invariances.push(declare(ContextCoordinate::Regime, "observational", regime));
            }
            let other = ComposedLinearGaussian::compile(&spec).unwrap();
            let mixed =
                vec![Candidate::new("a", x_model(0.0, 1.0, None)), Candidate::new("b", other)];
            assert!(matches!(
                StackedLinearGaussian::new(mixed, w.clone()),
                Err(StackedError::IncompatibleCandidate { candidate, .. }) if candidate == "b"
            ));
        }
    }

    fn two_candidate_stack(
        weights: Vec<f64>,
        bootstrap: Option<StackingBootstrap>,
    ) -> StackedLinearGaussian {
        StackedLinearGaussian::new(
            vec![
                Candidate::new("low", x_model(1.0, 1.0, Some(0.04))),
                Candidate::new("high", x_model(3.0, 2.0, Some(0.16))),
            ],
            StackedWeights::from_weights(weights, bootstrap).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn mixture_contrast_and_total_variance_match_hand_computation() {
        let boot = StackingBootstrap::from_weights(vec![0.5, 0.5, 1.0, 0.0], 2, 2, 0).unwrap();
        let stack = two_candidate_stack(vec![0.25, 0.75], Some(boot));
        let contrast = x_contrast();
        // 0.25 * 1 + 0.75 * 3.
        assert!((stack.mixture_mean_contrast(&contrast).unwrap() - 2.5).abs() < 1e-12);

        // Replicates give contrasts 2 and 1 (sample variance 0.5); the within
        // term under independence is mean(0.25*0.04 + 0.25*0.16, 0.04) = 0.045.
        let u = stack
            .mean_contrast_uncertainty(&contrast, CandidateDependence::DeclaredIndependent)
            .unwrap();
        assert!((u.point() - 2.5).abs() < 1e-12);
        assert!((u.within_variance() - 0.045).abs() < 1e-12);
        assert!((u.weight_variance() - 0.5).abs() < 1e-12);
        assert!((u.variance() - 0.545).abs() < 1e-12);
        assert_eq!(u.replicates(), 2);

        // Assumption-free bound per replicate: (0.5*0.2 + 0.5*0.4)^2 = 0.09 and
        // (1*0.2)^2 = 0.04, mean 0.065.
        let b = stack
            .mean_contrast_uncertainty(&contrast, CandidateDependence::AssumptionFreeBound)
            .unwrap();
        assert!((b.within_variance() - 0.065).abs() < 1e-12);
        assert!(b.variance() >= u.variance());
    }

    #[test]
    fn without_replicates_the_weight_term_is_zero_and_point_weights_are_used() {
        let stack = two_candidate_stack(vec![0.25, 0.75], None);
        let independent = stack
            .mean_contrast_uncertainty(&x_contrast(), CandidateDependence::DeclaredIndependent)
            .unwrap();
        // 0.0625 * 0.04 + 0.5625 * 0.16.
        assert!((independent.variance() - 0.0925).abs() < 1e-12);
        assert!(independent.weight_variance().abs() < 1e-15);
        assert_eq!(independent.replicates(), 0);
        let bound = stack
            .mean_contrast_uncertainty(&x_contrast(), CandidateDependence::AssumptionFreeBound)
            .unwrap();
        // (0.25 * 0.2 + 0.75 * 0.4)^2.
        assert!((bound.variance() - 0.1225).abs() < 1e-12);
    }

    #[test]
    fn uncertainty_refuses_when_a_candidate_has_no_parameter_law() {
        let stack = StackedLinearGaussian::new(
            vec![
                Candidate::new("a", x_model(1.0, 1.0, Some(0.04))),
                Candidate::new("b", x_model(3.0, 1.0, None)),
            ],
            StackedWeights::from_weights(vec![0.5, 0.5], None).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            stack
                .mean_contrast_uncertainty(&x_contrast(), CandidateDependence::AssumptionFreeBound),
            Err(StackedError::Composition(_))
        ));
    }

    #[test]
    fn normal_mixture_quantiles_match_known_cases() {
        let same = NormalMixture::new(vec![(0.5, 0.0, 1.0), (0.5, 0.0, 1.0)]).unwrap();
        let (lo, hi) = same.central_interval(0.95).unwrap();
        let z = antecedent_kernels::norm_inv(0.975);
        assert!((hi - z).abs() < 1e-9 && (lo + z).abs() < 1e-9);

        let split = NormalMixture::new(vec![(0.5, -3.0, 1.0), (0.5, 3.0, 1.0)]).unwrap();
        assert!(split.quantile(0.5).unwrap().abs() < 1e-9);
        assert!((split.cdf(0.0) - 0.5).abs() < 1e-12);
        assert!((split.mean()).abs() < 1e-15);
        assert!((split.variance() - 10.0).abs() < 1e-12);

        let point = NormalMixture::new(vec![(1.0, 2.0, 0.0)]).unwrap();
        assert!((point.quantile(0.3).unwrap() - 2.0).abs() < 1e-9);

        assert!(NormalMixture::new(vec![]).is_err());
        assert!(NormalMixture::new(vec![(0.5, 0.0, 1.0)]).is_err());
        assert!(NormalMixture::new(vec![(1.0, 0.0, -1.0)]).is_err());
        assert!(split.quantile(0.0).is_err());
        assert!(split.central_interval(1.0).is_err());
    }

    #[test]
    fn outcome_interval_covers_the_mixture_of_candidate_laws() {
        let stack = two_candidate_stack(vec![0.5, 0.5], None);
        let mixture = stack.outcome_mixture(&[], "X").unwrap();
        assert_eq!(mixture.components(), &[(0.5, 1.0, 1.0), (0.5, 3.0, 2.0)]);
        let (lo, hi) = stack.outcome_interval(&[], "X", 0.9).unwrap();
        assert!((mixture.cdf(lo) - 0.05).abs() < 1e-9);
        assert!((mixture.cdf(hi) - 0.95).abs() < 1e-9);
        assert!(stack.outcome_interval(&[], "nope", 0.9).is_err());
        let contrast = stack.contrast_mixture(&x_contrast()).unwrap();
        assert!((contrast.components()[0].2 - 0.2).abs() < 1e-12);
        assert!((contrast.components()[1].2 - 0.4).abs() < 1e-12);
    }

    #[test]
    fn sampling_is_deterministic_and_degenerate_weights_select_one_candidate() {
        let ctx = ExecutionContext::for_tests(99);
        let stack = two_candidate_stack(vec![1.0, 0.0], None);
        let drawn = stack.sample(&[], 64, &ctx).unwrap();
        let direct = stack.candidates()[0].model().sample(&[], 64, &ctx).unwrap();
        assert_eq!(drawn, direct);

        let mixed = two_candidate_stack(vec![0.5, 0.5], None);
        let a = mixed.sample(&[], 4000, &ExecutionContext::for_tests(5)).unwrap();
        let b = mixed.sample(&[], 4000, &ExecutionContext::for_tests(5)).unwrap();
        assert_eq!(a, b);
        let mean = a.columns[0].iter().sum::<f64>() / 4000.0;
        assert!((mean - 2.0).abs() < 0.2, "{mean}");
        assert!(mixed.sample(&[], 0, &ctx).is_err());
    }

    fn finite_x(p_zero: f64, p_one: f64) -> ComposedFinite {
        let levels = vec!["0".to_owned(), "1".to_owned()];
        let descriptor = MechanismDescriptor {
            variable: "X".into(),
            form: MechanismForm::Tabular {
                levels: levels.clone(),
                rows: vec![TabularRow {
                    parent_levels: Vec::new(),
                    probabilities: vec![("0".into(), p_zero), ("1".into(), p_one)],
                }],
            },
            parents: Vec::new(),
            conditioning_set: Vec::new(),
            output_units: "category".into(),
            output_transform: "identity".into(),
            output_support: Domain::Levels(levels),
            context: context(),
            provenance: provenance("X"),
            latents: Vec::new(),
            uncertainty: None,
        };
        ComposedFinite::compile(&spec_of(vec![descriptor])).unwrap()
    }

    fn finite_rows(levels: &[&str]) -> FiniteValidationRows {
        FiniteValidationRows::new(
            vec!["X".into()],
            levels.iter().map(|l| vec![(*l).to_owned()]).collect(),
        )
        .unwrap()
    }

    #[test]
    fn finite_scoring_stacking_and_queries_match_hand_computation() {
        let ctx = ExecutionContext::for_tests(3);
        let a = finite_x(0.6, 0.4);
        let b = finite_x(0.2, 0.8);
        let scores =
            finite_held_out_log_probability(&a, &finite_rows(&["0", "1"]), "a", &ctx).unwrap();
        assert!((scores[0] - 0.6_f64.ln()).abs() < 1e-12);
        assert!((scores[1] - 0.4_f64.ln()).abs() < 1e-12);

        let boot = StackingBootstrap::from_weights(vec![0.5, 0.5, 1.0, 0.0], 2, 2, 0).unwrap();
        let stack = StackedFinite::new(
            vec![Candidate::new("a", a), Candidate::new("b", b)],
            StackedWeights::from_weights(vec![0.25, 0.75], Some(boot)).unwrap(),
        )
        .unwrap();
        let dist = stack.outcome_distribution(&[], "X", &ctx).unwrap();
        // P(X=1) = 0.25 * 0.4 + 0.75 * 0.8 = 0.7.
        assert!((dist.probabilities()[1] - 0.7).abs() < 1e-12);
        assert!((dist.probabilities().iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // Replicate values 0.6 and 0.4: sample variance 0.02.
        assert!((dist.weight_variance()[1] - 0.02).abs() < 1e-12);
        let event = stack.event_probability(&[], &[("X", "1")], &ctx).unwrap();
        assert!((event.point() - 0.7).abs() < 1e-12);
        assert!((event.weight_standard_error() - 0.02_f64.sqrt()).abs() < 1e-12);
        let rows = stack.sample(&[], 2000, &ExecutionContext::for_tests(8)).unwrap();
        let frac = rows.iter().filter(|r| r[0] == 1).count() as f64 / 2000.0;
        assert!((frac - 0.7).abs() < 0.05, "{frac}");
    }

    #[test]
    fn finite_fit_runs_and_zero_probability_cells_are_refused_by_name() {
        let ctx = ExecutionContext::for_tests(3);
        let rows = finite_rows(&["0", "0", "0", "1", "1"]);
        let stack = StackedFinite::fit(
            vec![Candidate::new("a", finite_x(0.6, 0.4)), Candidate::new("b", finite_x(0.2, 0.8))],
            &rows,
            &StackedFitOptions::new(5, 1),
            &ctx,
        )
        .unwrap();
        let w = stack.weights().weights();
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(w.iter().all(|x| (0.0..=1.0).contains(x)));

        let err = StackedFinite::fit(
            vec![
                Candidate::new("sure_zero", finite_x(1.0, 0.0)),
                Candidate::new("b", finite_x(0.2, 0.8)),
            ],
            &rows,
            &StackedFitOptions::new(0, 1),
            &ctx,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            StackedError::ZeroProbabilityCell { ref candidate, row: 3 } if candidate == "sure_zero"
        ));
        let bad = finite_rows(&["2"]);
        assert!(matches!(
            finite_held_out_log_probability(&finite_x(0.5, 0.5), &bad, "a", &ctx),
            Err(StackedError::UnknownLevel { .. })
        ));
    }
}
