//! Partial pooling of a parent mechanism and its contextual specializations.
//!
//! A parent mechanism and its specializations (one per context, population or
//! regime) have the same structure and differ in their numbers. Each scalar
//! parameter is pooled by the normal-normal hierarchical model
//!
//! ```text
//! y_u | theta_u ~ Normal(theta_u, v_u)        (the unit's estimate and its variance)
//! theta_u | mu, tau ~ Normal(mu, tau^2)       (exchangeable across units)
//! ```
//!
//! reusing the summary-data routines of [`antecedent_stats::synthesis`]. The
//! between-context variance `tau^2` is estimated by restricted maximum
//! likelihood ([`random_effects_reml`], the default) or by the method of moments
//! ([`random_effects_dersimonian_laird`]), fixed by the caller, or integrated
//! over a declared finite prior with [`hierarchical_normal_borrowing`]. With a
//! plug-in `tau^2` the posterior of unit `u` is exact given `tau^2`:
//!
//! ```text
//! B_u = tau^2 / (tau^2 + v_u)
//! mean_u = B_u y_u + (1 - B_u) mu_hat
//! var_u  = B_u v_u + (1 - B_u)^2 var(mu_hat)
//! ```
//!
//! `B_u` is reported as the *own weight* of the unit: one means no pooling, zero
//! means complete pooling to the common mean. With `tau^2 = 0` every unit is
//! shrunk to the precision-weighted mean; as `tau^2` grows the own weights tend
//! to one. The plug-in `tau^2` does not carry its own uncertainty (the usual
//! empirical-Bayes understatement); a declared [`TauTreatment::Prior`] does.
//!
//! # Exchangeability
//!
//! [`Exchangeability::ParentAndChildren`] treats the parent as one more
//! exchangeable unit with a flat prior on `mu`. [`Exchangeability::ChildrenAroundParent`]
//! treats only the specializations as exchangeable and takes the parent's
//! estimate and variance as a normal prior for `mu`; the parent is returned
//! unchanged.
//!
//! # Families
//!
//! * **Linear-Gaussian.** The intercept and every coefficient are pooled
//!   separately from their reported variances (the diagonal of each unit's
//!   [`MechanismUncertainty`]). The residual scale is pooled on the log scale
//!   when every unit reports a standard error of `log sigma` (for a Gaussian
//!   regression with `nu` residual degrees of freedom, about `1 / sqrt(2 nu)`),
//!   and is otherwise left as each unit fitted it. Deviation: the pooling is
//!   per parameter, so the returned posterior covariance is diagonal and the
//!   within-unit covariance between coefficients and the covariance between
//!   pooled quantities are not carried.
//! * **Finite.** Each conditional distribution (one row per parent
//!   configuration) is pooled on the additive log-ratio scale against its last
//!   level, `eta_j = ln(p_j / p_ref)`, which is the logit for two levels. With
//!   `n` observations behind the row, the delta-method variance of `eta_j` is
//!   `1 / (n p_j) + 1 / (n p_ref)`; pooled log-ratios map back by the softmax and the
//!   probability standard errors follow by the delta method from the diagonal
//!   of the log-ratio variances. Deviation: log-ratios of one row are pooled
//!   independently, ignoring their sampling covariance `1 / (n p_ref)`, and the
//!   per-row counts must be supplied. A row with a probability of exactly zero or
//!   one has no finite log-ratio; it is refused unless
//!   [`ContinuityHandling::HalfCount`] is declared, which replaces
//!   `p_j` by `(n p_j + 1/2) / (n + L/2)` for the affected row of that unit.
//!
//! Inputs must be structurally identical (same coefficient names, or same
//! levels and parent configurations); anything else is refused. The result
//! carries ordinary [`MechanismForm`] and [`MechanismUncertainty`] values, so a
//! pooled mechanism enters a composition like any fitted one.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent_stats::synthesis::{
    MeanPrior, SynthesisError, TauPrior, hierarchical_normal_borrowing,
    random_effects_dersimonian_laird, random_effects_reml,
};
use thiserror::Error;

use super::descriptor::{
    MechanismForm, MechanismUncertainty, ParameterTerm, TabularRow, UncertaintyMeaning,
};

const PROBABILITY_SUM_TOLERANCE: f64 = 1e-9;

/// Why a pooling request was refused.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum PoolingError {
    /// A summary routine refused its input.
    #[error(transparent)]
    Synthesis(#[from] SynthesisError),
    /// Fewer exchangeable units than partial pooling needs (two).
    #[error("partial pooling needs at least two exchangeable units, got {got}")]
    TooFewUnits {
        /// Exchangeable units supplied.
        got: usize,
    },
    /// A unit is of another family than the parent (index 0 is the parent).
    #[error("unit {unit} is of another mechanism family than the parent")]
    FamilyMismatch {
        /// Unit index (parent is 0).
        unit: usize,
    },
    /// A unit is not structurally identical to the parent.
    #[error("unit {unit} is not structurally identical to the parent: {reason}")]
    StructureMismatch {
        /// Unit index (parent is 0).
        unit: usize,
        /// What differs.
        reason: String,
    },
    /// A unit's uncertainty does not give a variance for a parameter.
    #[error("no variance is reported for parameter `{term}`")]
    MissingParameterVariance {
        /// The parameter.
        term: String,
    },
    /// A reported variance or standard error is malformed.
    #[error("invalid uncertainty: {0}")]
    InvalidUncertainty(&'static str),
    /// A number is not finite or outside its domain.
    #[error("non-finite or out-of-domain input: {0}")]
    NonFinite(&'static str),
    /// Some, but not all, units report a standard error of `log sigma`.
    #[error("log-sigma standard errors are reported for some units only")]
    PartialSigmaStandardErrors,
    /// A row count is not finite and positive, or counts and rows disagree.
    #[error("invalid row counts: {0}")]
    InvalidCounts(&'static str),
    /// A conditional probability of exactly zero or one without a declared
    /// continuity handling.
    #[error(
        "unit {unit}, row {row}: probability of level `{level}` is {probability}, which has no \
         finite log-ratio; declare a continuity handling"
    )]
    BoundaryProbability {
        /// Unit index (parent is 0).
        unit: usize,
        /// Row index in canonical parent-configuration order.
        row: usize,
        /// The level at the boundary.
        level: String,
        /// The probability.
        probability: f64,
    },
    /// An option is outside its domain.
    #[error("invalid pooling option: {0}")]
    InvalidOption(&'static str),
}

/// Which units are exchangeable draws of the common distribution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Exchangeability {
    /// The parent and every specialization are exchangeable; the common mean has
    /// a flat prior.
    ParentAndChildren,
    /// Only the specializations are exchangeable; the parent's estimate and
    /// variance are a normal prior for the common mean, and the parent is
    /// returned unchanged. Needs at least two specializations.
    ChildrenAroundParent,
}

/// How the between-context variance `tau^2` is obtained.
#[derive(Clone, Debug, PartialEq)]
pub enum TauTreatment {
    /// Restricted maximum likelihood ([`random_effects_reml`]), plugged in.
    Reml,
    /// `DerSimonian`-Laird method of moments
    /// ([`random_effects_dersimonian_laird`]), plugged in.
    DerSimonianLaird,
    /// A declared `tau^2 >= 0`, plugged in (zero is complete pooling).
    Fixed(f64),
    /// Integrated over a declared finite prior on `tau`
    /// ([`hierarchical_normal_borrowing`]); the reported `tau^2` is its
    /// posterior mean.
    Prior(TauPrior),
}

/// What to do with a conditional probability of exactly zero or one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ContinuityHandling {
    /// Refuse the row.
    Refuse,
    /// Add half a count to every cell of the affected row of that unit.
    HalfCount,
}

/// Options of [`pool_mechanism_parameters`].
#[derive(Clone, Debug, PartialEq)]
pub struct PoolingOptions {
    tau: TauTreatment,
    continuity: ContinuityHandling,
}

impl Default for PoolingOptions {
    fn default() -> Self {
        Self { tau: TauTreatment::Reml, continuity: ContinuityHandling::Refuse }
    }
}

impl PoolingOptions {
    /// Options with a `tau^2` treatment and a boundary-probability handling.
    #[must_use]
    pub fn new(tau: TauTreatment, continuity: ContinuityHandling) -> Self {
        Self { tau, continuity }
    }

    /// The `tau^2` treatment.
    #[must_use]
    pub fn tau(&self) -> &TauTreatment {
        &self.tau
    }

    /// The boundary-probability handling.
    #[must_use]
    pub fn continuity(&self) -> ContinuityHandling {
        self.continuity
    }
}

/// A fitted linear-Gaussian mechanism with the variances of its parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearGaussianUnit {
    intercept: f64,
    sigma: f64,
    coefficients: Vec<(String, f64)>,
    variances: BTreeMap<ParameterTerm, f64>,
    log_sigma_se: Option<f64>,
}

impl LinearGaussianUnit {
    /// Take the numbers of a linear-Gaussian [`MechanismForm`] and the diagonal
    /// of its reported [`MechanismUncertainty`].
    ///
    /// `log_sigma_se`, when present, is the standard error of `ln sigma` and
    /// lets the residual scale be pooled.
    ///
    /// # Errors
    /// A non-linear-Gaussian form, non-finite numbers, a repeated coefficient, an
    /// uncertainty that is not square, repeats a parameter, names a parameter
    /// the mechanism does not have, lacks the variance of the intercept or of a
    /// coefficient, or gives a variance that is not finite and positive; a
    /// non-positive `sigma` or standard error with `log_sigma_se`.
    pub fn new(
        form: &MechanismForm,
        uncertainty: &MechanismUncertainty,
        log_sigma_se: Option<f64>,
    ) -> Result<Self, PoolingError> {
        let MechanismForm::LinearGaussian { intercept, sigma, coefficients } = form else {
            return Err(PoolingError::InvalidUncertainty("form is not linear-Gaussian"));
        };
        if !intercept.is_finite()
            || !sigma.is_finite()
            || *sigma < 0.0
            || coefficients.iter().any(|(_, c)| !c.is_finite())
        {
            return Err(PoolingError::NonFinite("intercept, sigma or a coefficient"));
        }
        let mut sorted: Vec<(String, f64)> = coefficients.clone();
        sorted.sort_by(|a, b| a.0.cmp(&b.0));
        if sorted.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(PoolingError::InvalidUncertainty("a coefficient is repeated"));
        }
        let k = uncertainty.parameters.len();
        if uncertainty.covariance.len() != k * k {
            return Err(PoolingError::InvalidUncertainty("covariance is not square"));
        }
        let mut variances = BTreeMap::new();
        for (i, term) in uncertainty.parameters.iter().enumerate() {
            let v = uncertainty.covariance[i * k + i];
            if !v.is_finite() || v <= 0.0 {
                return Err(PoolingError::InvalidUncertainty(
                    "a parameter variance is not finite and positive",
                ));
            }
            let known = match term {
                ParameterTerm::Intercept => true,
                ParameterTerm::Coefficient(name) => sorted.iter().any(|(n, _)| n == name),
            };
            if !known {
                return Err(PoolingError::InvalidUncertainty(
                    "uncertainty names a parameter the mechanism does not have",
                ));
            }
            if variances.insert(term.clone(), v).is_some() {
                return Err(PoolingError::InvalidUncertainty("a parameter is repeated"));
            }
        }
        if !variances.contains_key(&ParameterTerm::Intercept) {
            return Err(PoolingError::MissingParameterVariance { term: "intercept".into() });
        }
        for (name, _) in &sorted {
            if !variances.contains_key(&ParameterTerm::Coefficient(name.clone())) {
                return Err(PoolingError::MissingParameterVariance { term: name.clone() });
            }
        }
        if let Some(se) = log_sigma_se
            && (!se.is_finite() || se <= 0.0 || *sigma <= 0.0)
        {
            return Err(PoolingError::NonFinite(
                "log-sigma standard error needs a positive sigma and a positive finite error",
            ));
        }
        Ok(Self {
            intercept: *intercept,
            sigma: *sigma,
            coefficients: sorted,
            variances,
            log_sigma_se,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
struct FiniteRow {
    parent_levels: Vec<(String, String)>,
    probabilities: Vec<f64>,
    count: f64,
}

/// A fitted finite conditional table with the number of observations behind
/// each row.
#[derive(Clone, Debug, PartialEq)]
pub struct FiniteUnit {
    levels: Vec<String>,
    rows: Vec<FiniteRow>,
}

impl FiniteUnit {
    /// Take a tabular [`MechanismForm`] and, for each of its rows in the order
    /// given, the number of observations the row was estimated from.
    ///
    /// # Errors
    /// A non-tabular form, fewer than two levels, a repeated parent
    /// configuration, a row that is not a probability distribution over exactly
    /// the declared levels, or counts that are not finite and positive or
    /// differ in number from the rows.
    pub fn new(form: &MechanismForm, row_counts: &[f64]) -> Result<Self, PoolingError> {
        let MechanismForm::Tabular { levels, rows } = form else {
            return Err(PoolingError::InvalidCounts("form is not tabular"));
        };
        if rows.len() != row_counts.len() {
            return Err(PoolingError::InvalidCounts("one count per row is required"));
        }
        if row_counts.iter().any(|c| !c.is_finite() || *c <= 0.0) {
            return Err(PoolingError::InvalidCounts("counts must be finite and positive"));
        }
        let mut levels = levels.clone();
        levels.sort();
        if levels.len() < 2 || levels.windows(2).any(|w| w[0] == w[1]) {
            return Err(PoolingError::InvalidCounts("needs two or more distinct levels"));
        }
        let mut out: Vec<FiniteRow> = Vec::with_capacity(rows.len());
        for (row, &count) in rows.iter().zip(row_counts) {
            let TabularRow { parent_levels, probabilities } = row;
            let mut parent_levels = parent_levels.clone();
            parent_levels.sort();
            let mut probs = probabilities.clone();
            probs.sort_by(|a, b| a.0.cmp(&b.0));
            let names_match = probs.len() == levels.len()
                && probs.iter().zip(&levels).all(|((name, _), level)| name == level);
            if !names_match {
                return Err(PoolingError::InvalidCounts(
                    "a row must give each declared level once",
                ));
            }
            let p: Vec<f64> = probs.iter().map(|(_, v)| *v).collect();
            let sum: f64 = p.iter().sum();
            if p.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0)
                || (sum - 1.0).abs() > PROBABILITY_SUM_TOLERANCE
            {
                return Err(PoolingError::InvalidCounts("a row is not a probability distribution"));
            }
            out.push(FiniteRow {
                parent_levels,
                probabilities: p.iter().map(|v| v / sum).collect(),
                count,
            });
        }
        out.sort_by(|a, b| a.parent_levels.cmp(&b.parent_levels));
        if out.windows(2).any(|w| w[0].parent_levels == w[1].parent_levels) {
            return Err(PoolingError::InvalidCounts("a parent configuration appears twice"));
        }
        Ok(Self { levels, rows: out })
    }
}

/// One mechanism (the parent or a specialization) as pooling input.
#[derive(Clone, Debug, PartialEq)]
pub enum PoolingUnit {
    /// A linear-Gaussian mechanism.
    LinearGaussian(LinearGaussianUnit),
    /// A finite conditional table.
    Finite(FiniteUnit),
}

/// The scalar a pooling summary describes.
#[derive(Clone, Debug, PartialEq)]
pub enum PoolingTarget {
    /// The intercept.
    Intercept,
    /// The coefficient of the named parent.
    Coefficient(String),
    /// The natural log of the residual scale.
    LogSigma,
    /// The log-ratio of a level against the last level in one conditional row.
    LogRatio {
        /// The parent configuration of the row.
        parent_levels: Vec<(String, String)>,
        /// The numerator level.
        level: String,
    },
}

/// Pooling result for one scalar. Per-unit vectors list the parent first, then
/// the specializations in the order given.
#[derive(Clone, Debug, PartialEq)]
pub struct PoolingTermSummary {
    target: PoolingTarget,
    tau_squared: f64,
    common_mean: f64,
    common_mean_standard_error: f64,
    own_weights: Vec<f64>,
    posterior_standard_errors: Vec<f64>,
}

impl PoolingTermSummary {
    /// The pooled scalar.
    #[must_use]
    pub fn target(&self) -> &PoolingTarget {
        &self.target
    }

    /// Between-context variance used (the posterior mean under a declared prior).
    #[must_use]
    pub fn tau_squared(&self) -> f64 {
        self.tau_squared
    }

    /// Posterior mean of the common mean `mu`.
    #[must_use]
    pub fn common_mean(&self) -> f64 {
        self.common_mean
    }

    /// Posterior standard error of `mu`.
    #[must_use]
    pub fn common_mean_standard_error(&self) -> f64 {
        self.common_mean_standard_error
    }

    /// Weight each unit keeps on its own estimate (one: unpooled, zero: fully
    /// pooled).
    #[must_use]
    pub fn own_weights(&self) -> &[f64] {
        &self.own_weights
    }

    /// Posterior standard error of each unit's pooled value.
    #[must_use]
    pub fn posterior_standard_errors(&self) -> &[f64] {
        &self.posterior_standard_errors
    }
}

/// One mechanism after pooling, in the same form it entered a composition with.
#[derive(Clone, Debug, PartialEq)]
pub struct PooledMechanism {
    form: MechanismForm,
    uncertainty: Option<MechanismUncertainty>,
    log_sigma_standard_error: Option<f64>,
    probability_standard_errors: Vec<f64>,
}

impl PooledMechanism {
    /// The shrunken numbers, usable as the mechanism's [`MechanismForm`].
    #[must_use]
    pub fn form(&self) -> &MechanismForm {
        &self.form
    }

    /// For a linear-Gaussian mechanism, the posterior law of the intercept and
    /// coefficients (diagonal, meaning
    /// [`UncertaintyMeaning::Posterior`]); `None` for a finite mechanism, whose
    /// parameter law the descriptor cannot carry.
    #[must_use]
    pub fn uncertainty(&self) -> Option<&MechanismUncertainty> {
        self.uncertainty.as_ref()
    }

    /// Posterior standard error of `ln sigma` when the scale was pooled.
    #[must_use]
    pub fn log_sigma_standard_error(&self) -> Option<f64> {
        self.log_sigma_standard_error
    }

    /// For a finite mechanism, the delta-method standard error of every cell
    /// probability, row-major over rows in canonical parent-configuration order
    /// and levels in canonical order (empty for linear-Gaussian).
    #[must_use]
    pub fn probability_standard_errors(&self) -> &[f64] {
        &self.probability_standard_errors
    }
}

/// The result of pooling a parent and its specializations.
#[derive(Clone, Debug, PartialEq)]
pub struct PooledMechanisms {
    parent: PooledMechanism,
    children: Vec<PooledMechanism>,
    terms: Vec<PoolingTermSummary>,
    exchangeability: Exchangeability,
}

impl PooledMechanisms {
    /// The parent after pooling (unchanged under
    /// [`Exchangeability::ChildrenAroundParent`]).
    #[must_use]
    pub fn parent(&self) -> &PooledMechanism {
        &self.parent
    }

    /// The specializations after pooling, in input order.
    #[must_use]
    pub fn children(&self) -> &[PooledMechanism] {
        &self.children
    }

    /// One summary per pooled scalar, in canonical order.
    #[must_use]
    pub fn terms(&self) -> &[PoolingTermSummary] {
        &self.terms
    }

    /// The exchangeability the pooling assumed.
    #[must_use]
    pub fn exchangeability(&self) -> Exchangeability {
        self.exchangeability
    }
}

// ------------------------------------------------------------ scalar pooling

struct ScalarPool {
    tau_squared: f64,
    mu: f64,
    mu_variance: f64,
    means: Vec<f64>,
    variances: Vec<f64>,
    own: Vec<f64>,
}

fn pool_scalar(
    y: &[f64],
    v: &[f64],
    centre: Option<(f64, f64)>,
    tau: &TauTreatment,
) -> Result<ScalarPool, PoolingError> {
    if y.len() < 2 {
        return Err(PoolingError::TooFewUnits { got: y.len() });
    }
    if y.iter().any(|x| !x.is_finite()) || v.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err(PoolingError::NonFinite("an estimate or variance"));
    }
    if let TauTreatment::Prior(prior) = tau {
        let mean_prior = match centre {
            None => MeanPrior::Flat,
            Some((mean, variance)) => MeanPrior::Normal { mean, variance },
        };
        let post = hierarchical_normal_borrowing(y, v, mean_prior, prior)?;
        let tau_squared: f64 =
            prior.support.iter().zip(&post.tau_posterior).map(|(t, p)| p * t * t).sum();
        let own = v
            .iter()
            .map(|vi| {
                prior
                    .support
                    .iter()
                    .zip(&post.tau_posterior)
                    .map(|(t, p)| p * (t * t) / (t * t + vi))
                    .sum()
            })
            .collect();
        return Ok(ScalarPool {
            tau_squared,
            mu: post.mean,
            mu_variance: post.variance,
            means: post.study_means,
            variances: post.study_variances,
            own,
        });
    }
    let tau_squared = match tau {
        TauTreatment::Reml => random_effects_reml(y, v)?.tau_squared,
        TauTreatment::DerSimonianLaird => random_effects_dersimonian_laird(y, v)?.tau_squared,
        TauTreatment::Fixed(t) => {
            if !t.is_finite() || *t < 0.0 {
                return Err(PoolingError::InvalidOption("fixed tau^2 must be finite and >= 0"));
            }
            *t
        }
        TauTreatment::Prior(_) => unreachable!("handled above"),
    };
    let w: Vec<f64> = v.iter().map(|vi| 1.0 / (vi + tau_squared)).collect();
    let sum_w: f64 = w.iter().sum();
    let sum_wy: f64 = w.iter().zip(y).map(|(wi, yi)| wi * yi).sum();
    let (mu, mu_variance) = match centre {
        None => (sum_wy / sum_w, 1.0 / sum_w),
        Some((m0, v0)) => {
            if !m0.is_finite() || !v0.is_finite() || v0 <= 0.0 {
                return Err(PoolingError::NonFinite("parent estimate or variance"));
            }
            let precision = 1.0 / v0 + sum_w;
            ((m0 / v0 + sum_wy) / precision, 1.0 / precision)
        }
    };
    let own: Vec<f64> = v.iter().map(|vi| tau_squared / (tau_squared + vi)).collect();
    let means = own.iter().zip(y).map(|(b, yi)| b * yi + (1.0 - b) * mu).collect();
    let variances =
        own.iter().zip(v).map(|(b, vi)| b * vi + (1.0 - b) * (1.0 - b) * mu_variance).collect();
    Ok(ScalarPool { tau_squared, mu, mu_variance, means, variances, own })
}

struct UnitPool {
    means: Vec<f64>,
    standard_errors: Vec<f64>,
    own: Vec<f64>,
    tau_squared: f64,
    mu: f64,
    mu_se: f64,
}

/// Pool one scalar across `[parent, children...]`.
fn pool_units(
    estimates: &[f64],
    variances: &[f64],
    exchangeability: Exchangeability,
    tau: &TauTreatment,
) -> Result<UnitPool, PoolingError> {
    match exchangeability {
        Exchangeability::ParentAndChildren => {
            let p = pool_scalar(estimates, variances, None, tau)?;
            Ok(UnitPool {
                means: p.means,
                standard_errors: p.variances.iter().map(|x| x.max(0.0).sqrt()).collect(),
                own: p.own,
                tau_squared: p.tau_squared,
                mu: p.mu,
                mu_se: p.mu_variance.max(0.0).sqrt(),
            })
        }
        Exchangeability::ChildrenAroundParent => {
            let p = pool_scalar(
                &estimates[1..],
                &variances[1..],
                Some((estimates[0], variances[0])),
                tau,
            )?;
            let mut means = vec![estimates[0]];
            means.extend(p.means);
            let mut standard_errors = vec![variances[0].sqrt()];
            standard_errors.extend(p.variances.iter().map(|x| x.max(0.0).sqrt()));
            let mut own = vec![1.0];
            own.extend(p.own);
            Ok(UnitPool {
                means,
                standard_errors,
                own,
                tau_squared: p.tau_squared,
                mu: p.mu,
                mu_se: p.mu_variance.max(0.0).sqrt(),
            })
        }
    }
}

fn summary(target: PoolingTarget, pool: &UnitPool) -> PoolingTermSummary {
    PoolingTermSummary {
        target,
        tau_squared: pool.tau_squared,
        common_mean: pool.mu,
        common_mean_standard_error: pool.mu_se,
        own_weights: pool.own.clone(),
        posterior_standard_errors: pool.standard_errors.clone(),
    }
}

// ------------------------------------------------------------ linear Gaussian

fn pool_linear_gaussian(
    units: &[&LinearGaussianUnit],
    exchangeability: Exchangeability,
    tau: &TauTreatment,
) -> Result<(Vec<PooledMechanism>, Vec<PoolingTermSummary>), PoolingError> {
    let first = units[0];
    for (i, u) in units.iter().enumerate().skip(1) {
        let same = u.coefficients.len() == first.coefficients.len()
            && u.coefficients.iter().zip(&first.coefficients).all(|(a, b)| a.0 == b.0);
        if !same {
            return Err(PoolingError::StructureMismatch {
                unit: i,
                reason: "the coefficient names differ from the parent's".into(),
            });
        }
    }
    let sigma_reported = units.iter().filter(|u| u.log_sigma_se.is_some()).count();
    if sigma_reported != 0 && sigma_reported != units.len() {
        return Err(PoolingError::PartialSigmaStandardErrors);
    }
    let n = units.len();
    let mut terms = Vec::new();
    let mut summaries = Vec::new();
    let mut pooled_intercept = vec![0.0; n];
    let mut pooled_coefficients: Vec<Vec<f64>> = vec![vec![0.0; n]; first.coefficients.len()];
    let mut posterior_variances: Vec<Vec<f64>> = vec![Vec::new(); n];

    let mut run = |target: PoolingTarget,
                   term: ParameterTerm,
                   estimates: Vec<f64>|
     -> Result<UnitPool, PoolingError> {
        let variances: Vec<f64> = units.iter().map(|u| u.variances[&term]).collect();
        let pool = pool_units(&estimates, &variances, exchangeability, tau)?;
        summaries.push(summary(target, &pool));
        terms.push(term);
        Ok(pool)
    };

    let pool = run(
        PoolingTarget::Intercept,
        ParameterTerm::Intercept,
        units.iter().map(|u| u.intercept).collect(),
    )?;
    for u in 0..n {
        pooled_intercept[u] = pool.means[u];
        posterior_variances[u].push(pool.standard_errors[u] * pool.standard_errors[u]);
    }
    for (c, (name, _)) in first.coefficients.iter().enumerate() {
        let pool = run(
            PoolingTarget::Coefficient(name.clone()),
            ParameterTerm::Coefficient(name.clone()),
            units.iter().map(|u| u.coefficients[c].1).collect(),
        )?;
        for u in 0..n {
            pooled_coefficients[c][u] = pool.means[u];
            posterior_variances[u].push(pool.standard_errors[u] * pool.standard_errors[u]);
        }
    }

    let mut sigmas: Vec<f64> = units.iter().map(|u| u.sigma).collect();
    let mut sigma_se: Vec<Option<f64>> = vec![None; n];
    if sigma_reported == n {
        let estimates: Vec<f64> = units.iter().map(|u| u.sigma.ln()).collect();
        let variances: Vec<f64> =
            units.iter().map(|u| u.log_sigma_se.map_or(f64::NAN, |s| s * s)).collect();
        let pool = pool_units(&estimates, &variances, exchangeability, tau)?;
        summaries.push(summary(PoolingTarget::LogSigma, &pool));
        for u in 0..n {
            sigmas[u] = pool.means[u].exp();
            sigma_se[u] = Some(pool.standard_errors[u]);
        }
    }

    let parameters: Vec<ParameterTerm> = {
        let mut p = vec![ParameterTerm::Intercept];
        p.extend(
            first.coefficients.iter().map(|(name, _)| ParameterTerm::Coefficient(name.clone())),
        );
        p
    };
    debug_assert_eq!(parameters.len(), terms.len());
    let k = parameters.len();
    let mut out = Vec::with_capacity(n);
    for u in 0..n {
        let mut covariance = vec![0.0; k * k];
        for (i, v) in posterior_variances[u].iter().enumerate() {
            covariance[i * k + i] = *v;
        }
        out.push(PooledMechanism {
            form: MechanismForm::LinearGaussian {
                intercept: pooled_intercept[u],
                sigma: sigmas[u],
                coefficients: first
                    .coefficients
                    .iter()
                    .enumerate()
                    .map(|(c, (name, _))| (name.clone(), pooled_coefficients[c][u]))
                    .collect(),
            },
            uncertainty: Some(MechanismUncertainty {
                meaning: UncertaintyMeaning::Posterior,
                parameters: parameters.clone(),
                covariance,
            }),
            log_sigma_standard_error: sigma_se[u],
            probability_standard_errors: Vec::new(),
        });
    }
    Ok((out, summaries))
}

// --------------------------------------------------------------------- finite

/// Row probabilities after the declared continuity handling, with the
/// effective count behind them.
fn adjusted_row(
    unit: usize,
    row_index: usize,
    levels: &[String],
    row: &FiniteRow,
    continuity: ContinuityHandling,
) -> Result<(Vec<f64>, f64), PoolingError> {
    let boundary = row.probabilities.iter().position(|p| *p <= 0.0 || *p >= 1.0);
    let Some(j) = boundary else {
        return Ok((row.probabilities.clone(), row.count));
    };
    match continuity {
        ContinuityHandling::Refuse => Err(PoolingError::BoundaryProbability {
            unit,
            row: row_index,
            level: levels[j].clone(),
            probability: row.probabilities[j],
        }),
        ContinuityHandling::HalfCount => {
            let l = levels.len() as f64;
            let n = row.count + 0.5 * l;
            let p = row.probabilities.iter().map(|p| (row.count * p + 0.5) / n).collect();
            Ok((p, n))
        }
    }
}

fn softmax_with_zero_reference(eta: &[f64]) -> Vec<f64> {
    let max = eta.iter().copied().fold(0.0_f64, f64::max);
    let mut e: Vec<f64> = eta.iter().map(|x| (x - max).exp()).collect();
    e.push((-max).exp());
    let total: f64 = e.iter().sum();
    e.iter().map(|x| x / total).collect()
}

fn pool_finite(
    units: &[&FiniteUnit],
    exchangeability: Exchangeability,
    options: &PoolingOptions,
) -> Result<(Vec<PooledMechanism>, Vec<PoolingTermSummary>), PoolingError> {
    let first = units[0];
    for (i, u) in units.iter().enumerate().skip(1) {
        if u.levels != first.levels {
            return Err(PoolingError::StructureMismatch {
                unit: i,
                reason: "the levels differ from the parent's".into(),
            });
        }
        let same_rows = u.rows.len() == first.rows.len()
            && u.rows.iter().zip(&first.rows).all(|(a, b)| a.parent_levels == b.parent_levels);
        if !same_rows {
            return Err(PoolingError::StructureMismatch {
                unit: i,
                reason: "the parent configurations differ from the parent's".into(),
            });
        }
    }
    let n = units.len();
    let l = first.levels.len();
    let n_rows = first.rows.len();
    let mut summaries = Vec::new();
    // eta[u][r][j], eta_se[u][r][j] for the l - 1 non-reference levels.
    let mut eta = vec![vec![vec![0.0; l - 1]; n_rows]; n];
    let mut eta_se = vec![vec![vec![0.0; l - 1]; n_rows]; n];
    for r in 0..n_rows {
        let mut adjusted = Vec::with_capacity(n);
        for (u, unit) in units.iter().enumerate() {
            adjusted.push(adjusted_row(u, r, &first.levels, &unit.rows[r], options.continuity)?);
        }
        for j in 0..l - 1 {
            let estimates: Vec<f64> =
                adjusted.iter().map(|(p, _)| (p[j] / p[l - 1]).ln()).collect();
            let variances: Vec<f64> = adjusted
                .iter()
                .map(|(p, count)| 1.0 / (count * p[j]) + 1.0 / (count * p[l - 1]))
                .collect();
            let pool = pool_units(&estimates, &variances, exchangeability, &options.tau)?;
            for u in 0..n {
                eta[u][r][j] = pool.means[u];
                eta_se[u][r][j] = pool.standard_errors[u];
            }
            summaries.push(summary(
                PoolingTarget::LogRatio {
                    parent_levels: first.rows[r].parent_levels.clone(),
                    level: first.levels[j].clone(),
                },
                &pool,
            ));
        }
    }
    let mut out = Vec::with_capacity(n);
    for u in 0..n {
        let mut rows = Vec::with_capacity(n_rows);
        let mut standard_errors = Vec::with_capacity(n_rows * l);
        for r in 0..n_rows {
            let p = softmax_with_zero_reference(&eta[u][r]);
            for a in 0..l {
                let mut variance = 0.0;
                for m in 0..l - 1 {
                    let indicator = if a == m { 1.0 } else { 0.0 };
                    let derivative = p[a] * (indicator - p[m]);
                    variance += derivative * derivative * eta_se[u][r][m] * eta_se[u][r][m];
                }
                standard_errors.push(variance.sqrt());
            }
            rows.push(TabularRow {
                parent_levels: first.rows[r].parent_levels.clone(),
                probabilities: first.levels.iter().cloned().zip(p).collect(),
            });
        }
        out.push(PooledMechanism {
            form: MechanismForm::Tabular { levels: first.levels.clone(), rows },
            uncertainty: None,
            log_sigma_standard_error: None,
            probability_standard_errors: standard_errors,
        });
    }
    Ok((out, summaries))
}

/// Partially pool a parent mechanism and its contextual specializations.
///
/// All inputs must be of one family and structurally identical to the parent.
/// See the module documentation for the model, the `tau^2` treatments and the
/// deviations from a full multivariate hierarchical fit.
///
/// # Errors
/// An unsupported number of exchangeable units (two or more are needed: the
/// parent plus at least one specialization under
/// [`Exchangeability::ParentAndChildren`], at least two specializations under
/// [`Exchangeability::ChildrenAroundParent`]), a unit of another family or
/// structure than the parent, malformed variances, boundary probabilities
/// without a declared continuity handling, or a refusal of the summary routines.
pub fn pool_mechanism_parameters(
    parent: &PoolingUnit,
    children: &[PoolingUnit],
    exchangeability: Exchangeability,
    options: &PoolingOptions,
) -> Result<PooledMechanisms, PoolingError> {
    let exchangeable = match exchangeability {
        Exchangeability::ParentAndChildren => children.len() + 1,
        Exchangeability::ChildrenAroundParent => children.len(),
    };
    if exchangeable < 2 {
        return Err(PoolingError::TooFewUnits { got: exchangeable });
    }
    let (mut mechanisms, terms) = match parent {
        PoolingUnit::LinearGaussian(p) => {
            let mut units = vec![p];
            for (i, c) in children.iter().enumerate() {
                match c {
                    PoolingUnit::LinearGaussian(u) => units.push(u),
                    PoolingUnit::Finite(_) => {
                        return Err(PoolingError::FamilyMismatch { unit: i + 1 });
                    }
                }
            }
            pool_linear_gaussian(&units, exchangeability, &options.tau)?
        }
        PoolingUnit::Finite(p) => {
            let mut units = vec![p];
            for (i, c) in children.iter().enumerate() {
                match c {
                    PoolingUnit::Finite(u) => units.push(u),
                    PoolingUnit::LinearGaussian(_) => {
                        return Err(PoolingError::FamilyMismatch { unit: i + 1 });
                    }
                }
            }
            pool_finite(&units, exchangeability, options)?
        }
    };
    let rest = mechanisms.split_off(1);
    let parent = mechanisms.remove(0);
    Ok(PooledMechanisms { parent, children: rest, terms, exchangeability })
}

/// One pooled scalar of a joint pooling, as the scalar summary reports it.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct JointScalarView {
    /// The pooled scalar.
    pub target: PoolingTarget,
    /// Diagonal entry of the between-context covariance.
    pub tau_squared: f64,
    /// Posterior mean of the common mean of this coordinate.
    pub common_mean: f64,
    /// Posterior standard error of the common mean.
    pub common_mean_standard_error: f64,
    /// Own weight of each context (parent first), the diagonal of its own-weight matrix.
    pub own_weights: Vec<f64>,
    /// Marginal posterior standard error of each context.
    pub posterior_standard_errors: Vec<f64>,
}

impl PooledMechanisms {
    /// The scalar view of a joint pooling: each context's pooled form with its full marginal
    /// posterior law, and the per-coordinate summaries. Assembled only by the joint route.
    #[doc(hidden)]
    #[must_use]
    pub fn from_joint_marginals(
        exchangeability: Exchangeability,
        mut contexts: Vec<(MechanismForm, MechanismUncertainty)>,
        terms: Vec<JointScalarView>,
    ) -> Self {
        let wrap = |(form, uncertainty): (MechanismForm, MechanismUncertainty)| PooledMechanism {
            form,
            uncertainty: Some(uncertainty),
            log_sigma_standard_error: None,
            probability_standard_errors: Vec::new(),
        };
        let parent = wrap(contexts.remove(0));
        let children = contexts.into_iter().map(wrap).collect();
        let terms = terms
            .into_iter()
            .map(|t| PoolingTermSummary {
                target: t.target,
                tau_squared: t.tau_squared,
                common_mean: t.common_mean,
                common_mean_standard_error: t.common_mean_standard_error,
                own_weights: t.own_weights,
                posterior_standard_errors: t.posterior_standard_errors,
            })
            .collect();
        Self { parent, children, terms, exchangeability }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lg_form(intercept: f64, sigma: f64, coefficients: &[(&str, f64)]) -> MechanismForm {
        MechanismForm::LinearGaussian {
            intercept,
            sigma,
            coefficients: coefficients.iter().map(|(n, c)| ((*n).to_owned(), *c)).collect(),
        }
    }

    fn lg_unit(
        intercept: (f64, f64),
        coefficient: Option<(&str, f64, f64)>,
        sigma: (f64, Option<f64>),
    ) -> PoolingUnit {
        let mut parameters = vec![ParameterTerm::Intercept];
        let mut variances = vec![intercept.1];
        let mut coefficients = Vec::new();
        if let Some((name, value, variance)) = coefficient {
            parameters.push(ParameterTerm::Coefficient(name.to_owned()));
            variances.push(variance);
            coefficients.push((name, value));
        }
        let k = parameters.len();
        let mut covariance = vec![0.0; k * k];
        for (i, v) in variances.iter().enumerate() {
            covariance[i * k + i] = *v;
        }
        let uncertainty = MechanismUncertainty {
            meaning: UncertaintyMeaning::SamplingDistribution,
            parameters,
            covariance,
        };
        PoolingUnit::LinearGaussian(
            LinearGaussianUnit::new(
                &lg_form(intercept.0, sigma.0, &coefficients),
                &uncertainty,
                sigma.1,
            )
            .unwrap(),
        )
    }

    fn intercept_unit(value: f64, variance: f64) -> PoolingUnit {
        lg_unit((value, variance), None, (1.0, None))
    }

    fn intercept_of(m: &PooledMechanism) -> f64 {
        match m.form() {
            MechanismForm::LinearGaussian { intercept, .. } => *intercept,
            MechanismForm::Tabular { .. } => f64::NAN,
        }
    }

    fn fixed(tau_squared: f64) -> PoolingOptions {
        PoolingOptions::new(TauTreatment::Fixed(tau_squared), ContinuityHandling::Refuse)
    }

    #[test]
    fn zero_between_variance_pools_completely_to_the_precision_weighted_mean() {
        let parent = intercept_unit(1.0, 0.04);
        let children = [intercept_unit(3.0, 0.16), intercept_unit(2.0, 0.09)];
        let pooled = pool_mechanism_parameters(
            &parent,
            &children,
            Exchangeability::ParentAndChildren,
            &fixed(0.0),
        )
        .unwrap();
        let w = [1.0 / 0.04, 1.0 / 0.16, 1.0 / 0.09];
        let mu = (w[0] * 1.0 + w[1] * 3.0 + w[2] * 2.0) / w.iter().sum::<f64>();
        let se = (1.0 / w.iter().sum::<f64>()).sqrt();
        for m in std::iter::once(pooled.parent()).chain(pooled.children()) {
            assert!((intercept_of(m) - mu).abs() < 1e-12);
            let u = m.uncertainty().unwrap();
            assert!((u.covariance[0].sqrt() - se).abs() < 1e-12);
            assert_eq!(u.meaning, UncertaintyMeaning::Posterior);
        }
        let t = &pooled.terms()[0];
        assert_eq!(t.target(), &PoolingTarget::Intercept);
        assert!(t.own_weights().iter().all(|b| b.abs() < 1e-15));
        assert!((t.common_mean() - mu).abs() < 1e-12);
    }

    #[test]
    fn large_between_context_spread_leaves_the_estimates_almost_alone() {
        let parent = intercept_unit(0.0, 0.01);
        let children = [intercept_unit(100.0, 0.01), intercept_unit(-100.0, 0.01)];
        let pooled = pool_mechanism_parameters(
            &parent,
            &children,
            Exchangeability::ParentAndChildren,
            &PoolingOptions::default(),
        )
        .unwrap();
        assert!(pooled.terms()[0].tau_squared() > 1000.0);
        assert!(pooled.terms()[0].own_weights().iter().all(|b| *b > 0.999));
        assert!((intercept_of(&pooled.children()[0]) - 100.0).abs() < 0.2);
        assert!((intercept_of(&pooled.children()[1]) + 100.0).abs() < 0.2);
    }

    #[test]
    fn method_of_moments_tau_squared_matches_the_hand_computation() {
        // y = (0, 1, 2), v = 0.1: Q = 20, C = 20, tau^2 = (20 - 2) / 20 = 0.9.
        let parent = intercept_unit(0.0, 0.1);
        let children = [intercept_unit(1.0, 0.1), intercept_unit(2.0, 0.1)];
        let options =
            PoolingOptions::new(TauTreatment::DerSimonianLaird, ContinuityHandling::Refuse);
        let pooled = pool_mechanism_parameters(
            &parent,
            &children,
            Exchangeability::ParentAndChildren,
            &options,
        )
        .unwrap();
        let t = &pooled.terms()[0];
        assert!((t.tau_squared() - 0.9).abs() < 1e-12);
        assert!(t.own_weights().iter().all(|b| (b - 0.9).abs() < 1e-12));
        // mu = 1; unit 0: 0.9 * 0 + 0.1 * 1 = 0.1.
        assert!((intercept_of(pooled.parent()) - 0.1).abs() < 1e-12);
        assert!((intercept_of(&pooled.children()[1]) - 1.9).abs() < 1e-12);
    }

    #[test]
    fn children_around_the_parent_use_the_parent_as_a_prior_mean() {
        // tau^2 = 0.04: w = 12.5 each, prior precision 100, so
        // mu = (100 * 1 + 12.5 * 1.2 + 12.5 * 0.8) / 125 = 1, var(mu) = 0.008,
        // B = 0.5, child 1: mean 1.1, var 0.5 * 0.04 + 0.25 * 0.008 = 0.022.
        let parent = intercept_unit(1.0, 0.01);
        let children = [intercept_unit(1.2, 0.04), intercept_unit(0.8, 0.04)];
        let pooled = pool_mechanism_parameters(
            &parent,
            &children,
            Exchangeability::ChildrenAroundParent,
            &fixed(0.04),
        )
        .unwrap();
        assert!((intercept_of(pooled.parent()) - 1.0).abs() < 1e-15);
        assert!((pooled.terms()[0].own_weights()[0] - 1.0).abs() < 1e-15);
        assert!((intercept_of(&pooled.children()[0]) - 1.1).abs() < 1e-12);
        let var = pooled.children()[0].uncertainty().unwrap().covariance[0];
        assert!((var - 0.022).abs() < 1e-12);
        assert!((pooled.terms()[0].common_mean_standard_error().powi(2) - 0.008).abs() < 1e-12);
    }

    #[test]
    fn a_declared_point_prior_on_tau_equals_the_fixed_value() {
        let parent = intercept_unit(1.0, 0.04);
        let children = [intercept_unit(3.0, 0.16), intercept_unit(2.0, 0.09)];
        let prior = TauPrior { support: vec![0.3], probabilities: vec![1.0] };
        let by_prior = pool_mechanism_parameters(
            &parent,
            &children,
            Exchangeability::ParentAndChildren,
            &PoolingOptions::new(TauTreatment::Prior(prior), ContinuityHandling::Refuse),
        )
        .unwrap();
        let by_fixed = pool_mechanism_parameters(
            &parent,
            &children,
            Exchangeability::ParentAndChildren,
            &fixed(0.09),
        )
        .unwrap();
        for (a, b) in by_prior.children().iter().zip(by_fixed.children()) {
            assert!((intercept_of(a) - intercept_of(b)).abs() < 1e-12);
            let (va, vb) =
                (a.uncertainty().unwrap().covariance[0], b.uncertainty().unwrap().covariance[0]);
            assert!((va - vb).abs() < 1e-12);
        }
        assert!((by_prior.terms()[0].tau_squared() - 0.09).abs() < 1e-12);
    }

    #[test]
    fn coefficients_and_log_sigma_are_pooled_per_parameter() {
        let parent = lg_unit((1.0, 0.01), Some(("x", 2.0, 0.04)), (1.0, Some(0.1)));
        let child = lg_unit((1.0, 0.01), Some(("x", 4.0, 0.04)), (std::f64::consts::E, Some(0.1)));
        let pooled = pool_mechanism_parameters(
            &parent,
            &[child],
            Exchangeability::ParentAndChildren,
            &fixed(0.0),
        )
        .unwrap();
        let MechanismForm::LinearGaussian { coefficients, sigma, .. } = pooled.parent().form()
        else {
            panic!("linear-Gaussian expected");
        };
        // Equal variances: coefficient mean 3, log sigma mean 0.5.
        assert!((coefficients[0].1 - 3.0).abs() < 1e-12);
        assert!((sigma - 0.5_f64.exp()).abs() < 1e-12);
        assert!(
            (pooled.parent().log_sigma_standard_error().unwrap() - (0.005_f64).sqrt()).abs()
                < 1e-12
        );
        assert_eq!(pooled.terms().len(), 3);
        assert_eq!(pooled.terms()[2].target(), &PoolingTarget::LogSigma);
        let u = pooled.parent().uncertainty().unwrap();
        assert_eq!(
            u.parameters,
            vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("x".into())]
        );
        assert!((u.covariance[3] - 0.02).abs() < 1e-12);
    }

    #[test]
    fn linear_gaussian_refusals() {
        let ok = intercept_unit(1.0, 0.04);
        let with_x = lg_unit((1.0, 0.04), Some(("x", 1.0, 0.04)), (1.0, None));
        let mismatch = pool_mechanism_parameters(
            &ok,
            std::slice::from_ref(&with_x),
            Exchangeability::ParentAndChildren,
            &fixed(0.0),
        );
        assert!(matches!(mismatch, Err(PoolingError::StructureMismatch { unit: 1, .. })));
        assert!(matches!(
            pool_mechanism_parameters(&ok, &[], Exchangeability::ParentAndChildren, &fixed(0.0)),
            Err(PoolingError::TooFewUnits { got: 1 })
        ));
        assert!(matches!(
            pool_mechanism_parameters(
                &ok,
                std::slice::from_ref(&ok),
                Exchangeability::ChildrenAroundParent,
                &fixed(0.0)
            ),
            Err(PoolingError::TooFewUnits { got: 1 })
        ));
        assert!(matches!(
            pool_mechanism_parameters(
                &ok,
                std::slice::from_ref(&ok),
                Exchangeability::ParentAndChildren,
                &fixed(-1.0)
            ),
            Err(PoolingError::InvalidOption(_))
        ));
        let partial_sigma = lg_unit((1.0, 0.04), None, (1.0, Some(0.1)));
        assert!(matches!(
            pool_mechanism_parameters(
                &ok,
                &[partial_sigma],
                Exchangeability::ParentAndChildren,
                &fixed(0.0)
            ),
            Err(PoolingError::PartialSigmaStandardErrors)
        ));
        let finite = PoolingUnit::Finite(binary_unit(&[(0.5, 100.0)]));
        assert!(matches!(
            pool_mechanism_parameters(
                &ok,
                &[finite],
                Exchangeability::ParentAndChildren,
                &fixed(0.0)
            ),
            Err(PoolingError::FamilyMismatch { unit: 1 })
        ));
        // Input validation.
        let bad = MechanismUncertainty {
            meaning: UncertaintyMeaning::Posterior,
            parameters: vec![ParameterTerm::Intercept],
            covariance: vec![0.0],
        };
        assert!(LinearGaussianUnit::new(&lg_form(1.0, 1.0, &[]), &bad, None).is_err());
        let missing = MechanismUncertainty {
            meaning: UncertaintyMeaning::Posterior,
            parameters: vec![ParameterTerm::Intercept],
            covariance: vec![0.1],
        };
        assert!(matches!(
            LinearGaussianUnit::new(&lg_form(1.0, 1.0, &[("x", 1.0)]), &missing, None),
            Err(PoolingError::MissingParameterVariance { .. })
        ));
        assert!(LinearGaussianUnit::new(&lg_form(f64::NAN, 1.0, &[]), &missing, None).is_err());
    }

    fn binary_unit(rows: &[(f64, f64)]) -> FiniteUnit {
        // One row per entry; the single parent `z` takes levels "0", "1", ...
        let table_rows = rows
            .iter()
            .enumerate()
            .map(|(i, (p_one, _))| TabularRow {
                parent_levels: if rows.len() == 1 {
                    Vec::new()
                } else {
                    vec![("z".to_owned(), i.to_string())]
                },
                probabilities: vec![("0".into(), 1.0 - p_one), ("1".into(), *p_one)],
            })
            .collect();
        let counts: Vec<f64> = rows.iter().map(|(_, n)| *n).collect();
        FiniteUnit::new(
            &MechanismForm::Tabular { levels: vec!["0".into(), "1".into()], rows: table_rows },
            &counts,
        )
        .unwrap()
    }

    fn probability_of_one(m: &PooledMechanism, row: usize) -> f64 {
        let MechanismForm::Tabular { rows, .. } = m.form() else { panic!("tabular expected") };
        rows[row].probabilities[1].1
    }

    #[test]
    fn finite_rows_pool_on_the_logit_scale_with_delta_method_errors() {
        let parent = PoolingUnit::Finite(binary_unit(&[(0.5, 100.0)]));
        let child = PoolingUnit::Finite(binary_unit(&[(0.8, 100.0)]));
        let pooled = pool_mechanism_parameters(
            &parent,
            &[child],
            Exchangeability::ParentAndChildren,
            &fixed(0.0),
        )
        .unwrap();
        // logit 0 with variance 1/25 and logit ln 4 with variance 1/16.
        let (w0, w1) = (25.0, 16.0);
        let eta = (w0 * 0.0 + w1 * 4.0_f64.ln()) / (w0 + w1);
        let p = 1.0 / (1.0 + (-eta).exp());
        let se_eta = (1.0 / (w0 + w1)).sqrt();
        for m in [pooled.parent(), &pooled.children()[0]] {
            assert!((probability_of_one(m, 0) - p).abs() < 1e-12);
            let se = m.probability_standard_errors();
            assert_eq!(se.len(), 2);
            assert!((se[1] - p * (1.0 - p) * se_eta).abs() < 1e-12);
            assert!((se[0] - se[1]).abs() < 1e-12);
        }
        assert_eq!(pooled.terms().len(), 1);
        assert!(matches!(
            pooled.terms()[0].target(),
            PoolingTarget::LogRatio { level, .. } if level == "0"
        ));
    }

    #[test]
    fn finite_pooling_with_a_spread_keeps_each_rows_own_structure() {
        let parent = PoolingUnit::Finite(binary_unit(&[(0.2, 500.0), (0.9, 500.0)]));
        let children = [
            PoolingUnit::Finite(binary_unit(&[(0.25, 500.0), (0.85, 500.0)])),
            PoolingUnit::Finite(binary_unit(&[(0.15, 500.0), (0.95, 500.0)])),
        ];
        let pooled = pool_mechanism_parameters(
            &parent,
            &children,
            Exchangeability::ParentAndChildren,
            &PoolingOptions::default(),
        )
        .unwrap();
        let MechanismForm::Tabular { rows, .. } = pooled.children()[0].form() else {
            panic!("tabular expected");
        };
        assert_eq!(rows.len(), 2);
        for row in rows {
            let sum: f64 = row.probabilities.iter().map(|(_, p)| p).sum();
            assert!((sum - 1.0).abs() < 1e-12);
        }
        assert!(probability_of_one(&pooled.children()[0], 0) < 0.5);
        assert!(probability_of_one(&pooled.children()[0], 1) > 0.5);
    }

    #[test]
    fn boundary_probabilities_are_refused_unless_a_continuity_handling_is_declared() {
        let parent = PoolingUnit::Finite(binary_unit(&[(0.0, 50.0)]));
        let child = PoolingUnit::Finite(binary_unit(&[(0.4, 100.0)]));
        let refused = pool_mechanism_parameters(
            &parent,
            std::slice::from_ref(&child),
            Exchangeability::ParentAndChildren,
            &fixed(0.0),
        );
        assert!(matches!(
            refused,
            Err(PoolingError::BoundaryProbability { unit: 0, row: 0, ref level, .. }) if level == "0"
        ));
        let handled = pool_mechanism_parameters(
            &parent,
            &[child],
            Exchangeability::ParentAndChildren,
            &PoolingOptions::new(TauTreatment::Fixed(0.0), ContinuityHandling::HalfCount),
        )
        .unwrap();
        // Parent: p1 = (0 + 0.5) / 51, n = 51 for the log-ratio variance.
        let p1: f64 = 0.5 / 51.0;
        let eta_parent = (p1 / (1.0 - p1)).ln();
        let v_parent = 1.0 / (51.0 * p1) + 1.0 / (51.0 * (1.0 - p1));
        let eta_child = (0.4_f64 / 0.6).ln();
        let v_child = 1.0 / (100.0 * 0.4) + 1.0 / (100.0 * 0.6);
        let (w_p, w_c) = (1.0 / v_parent, 1.0 / v_child);
        // The log-ratio is of level "0" against "1": negate.
        let mu = (w_p * -eta_parent + w_c * -eta_child) / (w_p + w_c);
        let want_one = 1.0 / (1.0 + mu.exp());
        assert!((probability_of_one(handled.parent(), 0) - want_one).abs() < 1e-12);
        assert!(probability_of_one(handled.parent(), 0).is_finite());
    }

    #[test]
    fn finite_structure_and_count_refusals() {
        let a = PoolingUnit::Finite(binary_unit(&[(0.5, 100.0)]));
        let two_rows = PoolingUnit::Finite(binary_unit(&[(0.5, 100.0), (0.5, 100.0)]));
        assert!(matches!(
            pool_mechanism_parameters(
                &a,
                &[two_rows],
                Exchangeability::ParentAndChildren,
                &fixed(0.0)
            ),
            Err(PoolingError::StructureMismatch { unit: 1, .. })
        ));
        let form = MechanismForm::Tabular {
            levels: vec!["0".into(), "1".into()],
            rows: vec![TabularRow {
                parent_levels: Vec::new(),
                probabilities: vec![("0".into(), 0.5), ("1".into(), 0.5)],
            }],
        };
        assert!(FiniteUnit::new(&form, &[0.0]).is_err());
        assert!(FiniteUnit::new(&form, &[f64::NAN]).is_err());
        assert!(FiniteUnit::new(&form, &[1.0, 2.0]).is_err());
        let three = MechanismForm::Tabular {
            levels: vec!["0".into(), "1".into(), "2".into()],
            rows: vec![TabularRow {
                parent_levels: Vec::new(),
                probabilities: vec![("0".into(), 0.2), ("1".into(), 0.3), ("2".into(), 0.5)],
            }],
        };
        let t = PoolingUnit::Finite(FiniteUnit::new(&three, &[100.0]).unwrap());
        assert!(matches!(
            pool_mechanism_parameters(&a, &[t], Exchangeability::ParentAndChildren, &fixed(0.0)),
            Err(PoolingError::StructureMismatch { unit: 1, .. })
        ));
    }

    #[test]
    fn three_level_rows_return_normalized_probabilities() {
        let three = |p: [f64; 3]| {
            let form = MechanismForm::Tabular {
                levels: vec!["a".into(), "b".into(), "c".into()],
                rows: vec![TabularRow {
                    parent_levels: Vec::new(),
                    probabilities: vec![("a".into(), p[0]), ("b".into(), p[1]), ("c".into(), p[2])],
                }],
            };
            PoolingUnit::Finite(FiniteUnit::new(&form, &[200.0]).unwrap())
        };
        let pooled = pool_mechanism_parameters(
            &three([0.2, 0.3, 0.5]),
            &[three([0.3, 0.3, 0.4])],
            Exchangeability::ParentAndChildren,
            &fixed(0.0),
        )
        .unwrap();
        let MechanismForm::Tabular { rows, .. } = pooled.parent().form() else {
            panic!("tabular expected");
        };
        let sum: f64 = rows[0].probabilities.iter().map(|(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert_eq!(pooled.terms().len(), 2);
        assert_eq!(pooled.parent().probability_standard_errors().len(), 3);
        assert!(pooled.parent().probability_standard_errors().iter().all(|s| s.is_finite()));
    }
}
