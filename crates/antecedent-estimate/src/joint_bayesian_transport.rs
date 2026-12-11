//! Joint Bayesian source-target transport.
//!
//! # The one model
//!
//! This module is a **model provider**, not a posterior wrapper on a frequentist point.
//! It reads one already identified transport row (the learned continuous trial
//! transport of [`crate::learned_continuous`]): a certified direct or
//! baseline-standardization derivation ([`TransportIdentification`]) over a fixed DAG,
//! a randomized binary source treatment `A`, certified covariates `X` (the
//! standardizers) and a continuous outcome `Y`, plus a target covariate sample.
//!
//! * **Graph class.** The fixed DAG and selection assumptions of the supplied
//!   certificate. An ADMG or a graph posterior is refused
//!   (`route_not_supported`, `bayesian_transport.unsupported_graph`).
//! * **Likelihood (one per source `s`, independent units).**
//!   `Y_i | A_i, X_i ~ Normal(w_i' theta + v_i' gamma_s, sigma_s^2)` with the noise
//!   variance `sigma_s^2` **declared and known**. The unknown-variance case is not
//!   modeled: the interval of this cell would not account for estimating `sigma^2`.
//! * **Invariant mechanism.** `theta` is shared by every source and the target. With
//!   `w = [A, A*x_1..A*x_p]` (the effect block) plus `[x_1..x_p]` when the covariate
//!   main effects are invariant ([`VaryingBlock::Intercept`]). Mean exchangeability of
//!   the exact binary recovery row is the statement that the whole outcome mechanism except the declared
//!   varying block transports.
//! * **Varying mechanism.** `gamma_s` is a population-varying block that never
//!   interacts with treatment: `v = [1]` ([`VaryingBlock::Intercept`]) or
//!   `v = [1, x_1..x_p]` ([`VaryingBlock::InterceptAndCovariates`]). Because the block
//!   does not interact with `A`, the contrast below never involves it, so a varying
//!   treatment effect is structurally impossible to declare. The block is either one
//!   independent block per source ([`SourceSharing::IndependentVaryingBlocks`]) or one
//!   block shared by all sources ([`SourceSharing::SharedVaryingBlock`], explicit draw
//!   sharing).
//! * **Priors.** `theta ~ N(m_theta, S_theta)` and each varying block
//!   `gamma ~ N(m_gamma, S_gamma)`, independent across blocks, with full dense
//!   covariances. A prior carries a [`PriorProvenance`]: a prior built from a prior bank
//!   names every datum or snapshot it consumed.
//! * **Overlap condition.** The target covariate rows must lie in the estimated support of
//!   at least one source covariate sample: the union of closed balls (in covariates scaled
//!   by the source's spread) around its rows, whose radius `n^(-1/(d+2))` depends only on the
//!   source's row count `n` and the covariate count `d`. This is a support test, not a
//!   bounding-box test: a hole in the source covariate law is unsupported, and a discrete
//!   covariate is supported only on its observed atoms. The unsupported target mass must not exceed the declared
//!   tolerance, else the fit refuses (`bayesian_transport.weak_overlap`). A support test is
//!   not a density-ratio bound. An exhausted work or memory budget refuses with
//!   `execution_resource_limit` (`bayesian_transport.support_resource_limit`), never as a
//!   support verdict.
//! * **Estimand (posterior predictive).** The average intervention effect in the target
//!   sample, `psi = mean_target[ E(Y|A=1,x) - E(Y|A=0,x) ] = c_t' theta` with
//!   `c_t = [1, xbar_t, 0]`, as a function of the posterior of `theta`. The source sample
//!   effect `c_s' theta` of every source is reported on the same draws.
//!
//! # Exact posterior and draws
//!
//! The model is conjugate (Gaussian prior, Gaussian likelihood, known variance), so the
//! joint posterior of `(theta, gamma_1..gamma_B)` is Gaussian with precision
//! `P0 + sum_s Z_s' Z_s / sigma_s^2` and mean `Sigma (P0 m0 + sum_s Z_s' y_s / sigma_s^2)`.
//! The engine reports these exact moments and draws **aligned joint** samples
//! (`DrawAlignment::Joint`): one draw is one realization of every parameter and of every
//! effect, so source-target coupling through the shared `theta` is preserved. The draws
//! are iid, so the effective sample size equals the draw count; the field exists for a
//! future numerical (MCMC) path, which this module does not provide.
//!
//! # What this is not
//!
//! * Prior mass never changes the structural identification status: identification is
//!   the supplied [`TransportIdentification`], read once and copied to the result.
//! * A datum or snapshot may enter exactly one of the likelihood and the construction of
//!   a prior bank; both refuse as `bayesian_transport.prior_data_overlap`.
//! * Sources must be independent samples with disjoint units; overlapping or unknown
//!   dependence refuses. Conflicting sources are never silently pooled: pairwise
//!   posterior disagreement of the per-source target effects is reported.
//! * Calibration is **`not_measured`**. No coverage is claimed and the public interval route
//!   is reported with its calibration annotation, never refused.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::splitmix::{seed_mix, splitmix64};
use crate::{EstimationError, RefusalFields};
use antecedent_core::ExecutionContext;
use antecedent_identify::{TransportFormula, TransportIdentification};
use std::collections::BTreeSet;
use std::fmt;

/// Former ceiling on posterior draws, kept as a figure recorded in every fit identity and
/// artifact digest. Nothing enforces it: the draws are charged to the fit work limit and the
/// memory limit of the execution context.
#[deprecated(
    since = "3.2.0",
    note = "no longer enforced: the fit work limit and the memory limit of the execution context bound the draws; kept as a recorded identity figure"
)]
pub const JOINT_TRANSPORT_MAX_DRAWS: usize = 100_000;
/// Former ceiling on model parameters, kept as a figure recorded in every fit identity and
/// artifact digest. Nothing enforces it: the parameters are charged to the fit work limit and
/// the memory limit of the execution context.
#[deprecated(
    since = "3.2.0",
    note = "no longer enforced: the fit work limit and the memory limit of the execution context bound the parameters; kept as a recorded identity figure"
)]
pub const JOINT_TRANSPORT_MAX_PARAMETERS: usize = 256;
/// Sampler recorded on exact conjugate fits.
pub const JOINT_TRANSPORT_SAMPLER: &str = "exact_conjugate_iid";

/// Detail of an unsupported graph class.
pub const DETAIL_UNSUPPORTED_GRAPH: &str =
    antecedent_core::reason_details::bayesian_transport::UNSUPPORTED_GRAPH;
/// Detail of observations used by both a prior bank and the likelihood.
pub const DETAIL_PRIOR_DATA_OVERLAP: &str =
    antecedent_core::reason_details::bayesian_transport::PRIOR_DATA_OVERLAP;
/// Detail of target covariate mass outside the source support.
pub const DETAIL_WEAK_OVERLAP: &str =
    antecedent_core::reason_details::bayesian_transport::WEAK_OVERLAP;
/// Detail of a target support test that exceeded its work or memory limit (never a support
/// verdict).
pub const DETAIL_SUPPORT_RESOURCE_LIMIT: &str =
    antecedent_core::reason_details::bayesian_transport::SUPPORT_RESOURCE_LIMIT;
/// Detail of a singular or numerically failed fit.
pub const DETAIL_SINGULAR_FIT: &str =
    antecedent_core::reason_details::bayesian_transport::SINGULAR_FIT;
/// Detail of posterior draws whose work exceeds the execution context's fit work limit.
pub const DETAIL_TOO_MANY_DRAWS: &str =
    antecedent_core::reason_details::bayesian_transport::TOO_MANY_DRAWS;
/// Detail of a model whose parameter count exceeds what the execution context's fit work
/// limit funds.
pub const DETAIL_TOO_MANY_PARAMETERS: &str =
    antecedent_core::reason_details::bayesian_transport::TOO_MANY_PARAMETERS;
/// Detail of a missing target covariate law.
pub const DETAIL_MISSING_LAW: &str =
    antecedent_core::reason_details::bayesian_transport::MISSING_LAW;
/// Detail of absent source evidence.
pub const DETAIL_MISSING_SOURCE: &str =
    antecedent_core::reason_details::bayesian_transport::MISSING_SOURCE;
/// Detail of undeclared, overlapping or unknown source dependence.
pub const DETAIL_SOURCE_DEPENDENCE: &str =
    antecedent_core::reason_details::bayesian_transport::SOURCE_DEPENDENCE;
/// Detail of a certificate that does not support the model.
pub const DETAIL_IDENTIFICATION: &str =
    antecedent_core::reason_details::bayesian_transport::IDENTIFICATION_NOT_CERTIFIED;
/// Detail of covariates that differ from the certified standardizers.
pub const DETAIL_FEATURE_MISMATCH: &str =
    antecedent_core::reason_details::bayesian_transport::FEATURE_MISMATCH;
/// Detail of a prior of the wrong dimension.
pub const DETAIL_PRIOR_DIMENSION: &str =
    antecedent_core::reason_details::bayesian_transport::PRIOR_DIMENSION;
/// Detail of a prior that is not a symmetric positive definite Gaussian.
pub const DETAIL_INVALID_PRIOR: &str =
    antecedent_core::reason_details::bayesian_transport::INVALID_PRIOR;
/// Detail of malformed data or options.
pub const DETAIL_INVALID_INPUT: &str =
    antecedent_core::reason_details::bayesian_transport::INVALID_INPUT;
/// Detail of a cancelled fit.
pub const DETAIL_CANCELLED: &str = antecedent_core::reason_details::bayesian_transport::CANCELLED;

/// Graph class a model declaration names.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransportGraphClass {
    /// The fixed DAG and selection assumptions of the supplied certificate.
    FixedDag,
    /// An ADMG transport query (refused).
    Admg,
    /// A graph posterior (refused).
    GraphPosterior,
}

/// Population-varying coefficient block of the outcome mechanism.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VaryingBlock {
    /// Source-specific intercept; covariate main effects are invariant.
    Intercept,
    /// Source-specific intercept and covariate main effects (none interact with `A`).
    InterceptAndCovariates,
}

/// Declared sharing of the varying block across sources.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceSharing {
    /// One independent varying block per source.
    IndependentVaryingBlocks,
    /// One varying block shared by every source (explicit draw sharing).
    SharedVaryingBlock,
}

/// Declared dependence between the source samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceDependence {
    /// Independent samples with disjoint units: the only supported design.
    IndependentSamples,
    /// Sources share units (refused: the likelihood would double count them).
    OverlappingUnits,
    /// Dependence not declared (refused).
    Unknown,
}

/// Identity of the observations a likelihood or a prior consumed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DataIdentity {
    /// Snapshot digest of the dataset.
    pub snapshot_digest: String,
    /// Stable ids of the individual data or units.
    pub datum_ids: Vec<String>,
}

/// Where a prior came from.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PriorProvenance {
    /// Declared by the analyst without reference to data.
    Declared,
    /// Built from a prior bank; every consumed observation is named.
    Bank {
        /// Bank identity.
        bank_id: String,
        /// Observations the bank construction consumed.
        consumed: Vec<DataIdentity>,
    },
}

/// A dense Gaussian prior block.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianPrior {
    /// Prior mean, one entry per coefficient.
    pub mean: Vec<f64>,
    /// Row-major symmetric positive definite covariance, `dim * dim` entries.
    pub covariance: Vec<f64>,
    /// Provenance of the prior.
    pub provenance: PriorProvenance,
}

impl GaussianPrior {
    /// Independent prior with one mean and one variance for every coefficient.
    #[must_use]
    pub fn isotropic(dim: usize, mean: f64, variance: f64, provenance: PriorProvenance) -> Self {
        let mut covariance = vec![0.0; dim * dim];
        for i in 0..dim {
            covariance[i * dim + i] = variance;
        }
        Self { mean: vec![mean; dim], covariance, provenance }
    }
}

pub(crate) fn prior_identity_bits(prior: &GaussianPrior) -> String {
    let bits: Vec<String> = prior
        .mean
        .iter()
        .chain(&prior.covariance)
        .map(|value| format!("{:016x}", value.to_bits()))
        .collect();
    bits.join(",")
}

/// Priors of the invariant block and of every varying block.
#[derive(Clone, Debug, PartialEq)]
pub struct JointPriors {
    /// Prior of the invariant coefficients `theta`.
    pub invariant: GaussianPrior,
    /// Prior of one varying block `gamma` (applied to every block).
    pub varying: GaussianPrior,
}

/// Declaration of the joint source-target model.
#[derive(Clone, Debug, PartialEq)]
pub struct JointTransportModel {
    /// Graph class; only [`TransportGraphClass::FixedDag`] is supported.
    pub graph: TransportGraphClass,
    /// Raw variable ids of the covariates; must equal the certified standardizers.
    pub features: Vec<u32>,
    /// Varying coefficient block.
    pub varying: VaryingBlock,
    /// Sharing of the varying block across sources.
    pub sharing: SourceSharing,
    /// Declared dependence between the sources.
    pub dependence: SourceDependence,
    /// Priors.
    pub priors: JointPriors,
    /// Largest accepted unsupported target mass, in `[0, 1)`.
    pub max_unsupported_mass: f64,
    /// Standardized disagreement above which two sources are flagged, positive.
    pub conflict_z_threshold: f64,
}

/// One source trial (a randomized binary treatment and a continuous outcome).
#[derive(Clone, Debug, PartialEq)]
pub struct SourceData {
    /// Stable, unique source id.
    pub id: String,
    /// Identity of the observations this likelihood consumes.
    pub identity: DataIdentity,
    /// Treatment indicator per unit.
    pub treatment: Vec<bool>,
    /// Outcome per unit.
    pub outcome: Vec<f64>,
    /// Covariate columns (one vector per feature, one entry per unit).
    pub covariates: Vec<Vec<f64>>,
    /// Declared known outcome noise variance, positive.
    pub noise_variance: f64,
}

/// The target covariate sample (no outcomes: nothing enters the likelihood).
#[derive(Clone, Debug, PartialEq)]
pub struct TargetData {
    /// Identity of the target observations.
    pub identity: DataIdentity,
    /// Number of target units.
    pub rows: usize,
    /// Covariate columns (one vector per feature, `rows` entries each).
    pub covariates: Vec<Vec<f64>>,
}

/// Draw request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct JointTransportOptions {
    /// Number of aligned joint draws, at least one; the execution context's fit work limit and
    /// memory limit bound it.
    pub draws: usize,
    /// Master seed of the draw stream.
    pub seed: u64,
}

/// Diagnostics retained with a refused fit; absent entries were not measured.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FailedFitDiagnostics {
    /// Stage that refused (`validate`, `overlap`, `fit`, ...).
    pub stage: &'static str,
    /// Smallest relative pivot of the failed factorization.
    pub min_pivot_ratio: Option<f64>,
    /// Parameter the failed pivot belongs to.
    pub failing_column: Option<String>,
    /// Target mass outside the source support.
    pub unsupported_mass: Option<f64>,
    /// Declared tolerance of the unsupported mass.
    pub tolerance: Option<f64>,
    /// Snapshot digests or datum ids implicated by an ownership refusal.
    pub overlapping_ids: Vec<String>,
}

/// A typed refusal with a registered reason code and a `bayesian_transport.*` detail.
#[derive(Clone, Debug, PartialEq)]
pub struct JointTransportRefusal {
    /// Registered reason code.
    pub code: &'static str,
    /// Namespaced detail, a `DETAIL_*` constant.
    pub detail: &'static str,
    /// What was refused and what the caller can change.
    pub message: String,
    /// Retained failure diagnostics.
    pub failure: FailedFitDiagnostics,
}

impl JointTransportRefusal {
    fn new(code: &'static str, detail: &'static str, message: impl Into<String>) -> Self {
        Self { code, detail, message: message.into(), failure: FailedFitDiagnostics::default() }
    }

    fn at(mut self, stage: &'static str) -> Self {
        self.failure.stage = stage;
        self
    }
}

impl fmt::Display for JointTransportRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}{}: {}: {}",
            antecedent_core::reason_code::PREFIX,
            self.code,
            self.detail,
            self.message
        )
    }
}

impl std::error::Error for JointTransportRefusal {}

impl From<JointTransportRefusal> for EstimationError {
    fn from(refusal: JointTransportRefusal) -> Self {
        let fields = RefusalFields {
            stage: Some(refusal.failure.stage.to_owned()),
            subject: Some(refusal.detail.to_owned()),
            reason: Some(refusal.message.clone()),
            implicated_columns: refusal.failure.failing_column.into_iter().collect(),
            ..RefusalFields::default()
        };
        Self::refused_detail_with_fields(refusal.code, refusal.detail, refusal.message, fields)
    }
}

/// Private fallible helpers box the refusal so their `Result` stays small; the public entry
/// point unboxes it.
type Refused = Box<JointTransportRefusal>;

pub(crate) fn invalid(detail: &'static str, message: impl Into<String>) -> JointTransportRefusal {
    JointTransportRefusal::new(antecedent_core::reason_code!("invalid_argument"), detail, message)
        .at("validate")
}

/// The refusal of a graph class other than the fixed DAG.
#[must_use]
pub fn unsupported_graph_refusal() -> JointTransportRefusal {
    JointTransportRefusal::new(
        antecedent_core::reason_code!("route_not_supported"),
        DETAIL_UNSUPPORTED_GRAPH,
        "an ADMG or graph-posterior transport query is not supported by the fixed-DAG model",
    )
    .at("validate")
}

/// Identification read from the checked transport derivation; never changed by a prior.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IdentificationRecord {
    /// Rule id of the certificate.
    pub rule: String,
    /// `identified`: the only status a fit can carry.
    pub status: &'static str,
    /// `direct` or `standardize`.
    pub formula: &'static str,
}

/// Inferential status of a fit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JointTransportCalibration {
    /// Calibration of credible intervals is `not_measured`; no coverage is claimed.
    NotMeasured,
}

/// Target-effect posterior of one source alone, for disagreement diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceEffectSummary {
    /// Source id.
    pub source_id: String,
    /// Posterior mean of the target effect from this source alone.
    pub mean: f64,
    /// Posterior variance of the target effect from this source alone.
    pub variance: f64,
}

/// Standardized posterior disagreement of two sources.
#[derive(Clone, Debug, PartialEq)]
pub struct PairDisagreement {
    /// First source id.
    pub left: String,
    /// Second source id.
    pub right: String,
    /// `(mean_left - mean_right) / sqrt(var_left + var_right)`.
    pub z: f64,
}

/// Disagreement between sources; reported, never silently pooled away.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceDisagreement {
    /// Per-source target-effect posteriors (empty for a single source).
    pub per_source: Vec<SourceEffectSummary>,
    /// Pairwise standardized differences.
    pub pairs: Vec<PairDisagreement>,
    /// Largest absolute standardized difference (zero for a single source).
    pub max_abs_z: f64,
    /// Whether `max_abs_z` exceeds the declared threshold.
    pub flagged: bool,
}

/// Overlap measured against the estimated source supports.
#[derive(Clone, Debug, PartialEq)]
pub struct OverlapDiagnostic {
    /// Target mass outside every source's estimated support.
    pub unsupported_mass: f64,
    /// Declared tolerance.
    pub tolerance: f64,
}

/// Diagnostics of a successful fit.
#[derive(Clone, Debug, PartialEq)]
pub struct JointTransportDiagnostics {
    /// [`JOINT_TRANSPORT_SAMPLER`].
    pub sampler: &'static str,
    /// Number of draws.
    pub draw_count: usize,
    /// Effective sample size (equal to `draw_count` for exact iid draws).
    pub effective_sample_size: f64,
    /// Split R-hat of a future chain-based path; absent for exact iid draws.
    pub r_hat: Option<f64>,
    /// Smallest relative pivot of the data information matrix.
    pub min_pivot_ratio: f64,
    /// Target overlap.
    pub overlap: OverlapDiagnostic,
    /// Source disagreement.
    pub disagreement: SourceDisagreement,
    /// Always [`JointTransportCalibration::NotMeasured`].
    pub calibration: JointTransportCalibration,
}

/// Aligned joint draws: row `i` is one realization of every coordinate.
#[derive(Clone, Debug, PartialEq)]
pub struct JointDraws {
    /// Coordinate names in column order: parameters, source effects, target effect.
    pub names: Vec<String>,
    /// Draw-major values, `n_draws * names.len()`.
    pub values: Vec<f64>,
    /// Number of draws.
    pub n_draws: usize,
    /// RNG algorithm, seed and stream identity.
    pub rng_id: String,
}

impl JointDraws {
    /// Number of coordinates per draw.
    #[must_use]
    pub fn width(&self) -> usize {
        self.names.len()
    }

    /// Column of the named coordinate.
    #[must_use]
    pub fn column(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|candidate| candidate == name)
    }

    /// One coordinate across draws.
    #[must_use]
    pub fn coordinate(&self, column: usize) -> Vec<f64> {
        let width = self.width();
        (0..self.n_draws).map(|draw| self.values[draw * width + column]).collect()
    }
}

#[derive(Clone, Debug, PartialEq)]
struct JointCalibrationScope {
    rows: u64,
    varying: VaryingBlock,
    sharing: SourceSharing,
    sources: usize,
}

/// Exact conjugate fit of the joint model.
#[derive(Clone, Debug, PartialEq)]
pub struct JointTransportFit {
    calibration_scope: JointCalibrationScope,
    // Same executed model facts, with source-order labels canonicalized only for evidence.
    calibration_model_identity: String,
    /// Parameter names in order: invariant, then every varying block.
    pub parameter_names: Vec<String>,
    /// Exact posterior mean of the parameters.
    pub posterior_mean: Vec<f64>,
    /// Exact posterior covariance, row-major `D * D`.
    pub posterior_covariance: Vec<f64>,
    /// Names of the effects: every source (`effect.source.<id>`) then `effect.target`.
    pub effect_names: Vec<String>,
    /// Exact posterior mean of each effect.
    pub effect_means: Vec<f64>,
    /// Exact posterior covariance of the effects, row-major `E * E`.
    pub effect_covariance: Vec<f64>,
    /// Posterior mean of the target effect.
    pub target_effect_mean: f64,
    /// Posterior variance of the target effect.
    pub target_effect_variance: f64,
    /// Aligned joint draws of parameters and effects.
    pub draws: JointDraws,
    /// Diagnostics.
    pub diagnostics: JointTransportDiagnostics,
    /// Identification of the checked derivation.
    pub identification: IdentificationRecord,
    /// Canonical identity of the model, priors and bounds.
    pub model_identity: String,
}

impl JointTransportFit {
    /// Bind an internal measurement to the actual producing posterior construction.
    /// The private source scope was captured by the successful fit. This supplies
    /// no public interval, independently authenticated sampling design or activation.
    #[allow(
        clippy::result_large_err,
        reason = "the public refusal type is deliberately rich and part of the stable signature"
    )]
    pub fn target_calibration_basis(
        &self,
        level: f64,
    ) -> Result<antecedent_core::CalibrationBasis, JointTransportRefusal> {
        use std::sync::Arc;
        if !level.is_finite() || level <= 0. || level >= 1. {
            return Err(invalid(DETAIL_INVALID_INPUT, "candidate nominal level is invalid"));
        }
        if self.diagnostics.sampler != JOINT_TRANSPORT_SAMPLER
            || self.draws.n_draws != self.diagnostics.draw_count
            || self.identification.status != "identified"
        {
            return Err(invalid(
                DETAIL_INVALID_INPUT,
                "candidate measurement differs from executed posterior",
            ));
        }
        let draws = u32::try_from(self.draws.n_draws)
            .map_err(|_| invalid(DETAIL_INVALID_INPUT, "candidate draw count overflow"))?;
        let scope = &self.calibration_scope;
        let functional = format!(
            "target_average_effect.{:?}.{:?}.sources{}",
            scope.varying, scope.sharing, scope.sources
        );
        // The full executed model identity includes the known variances and every
        // Gaussian prior hyperparameter. Measurement cannot silently cover a new prior.
        let posterior = format!("{JOINT_TRANSPORT_SAMPLER}.{}", self.calibration_model_identity);
        Ok(antecedent_core::CalibrationBasis::new(
            [
                "ClassicalTransport",
                "Dag",
                "fixed",
                "multi_env",
                "Bayesian",
                "joint_bayesian_transport",
                "posterior_quantile",
                "",
                "iid",
                &posterior,
                &functional,
            ]
            .map(Arc::from),
            level,
            Arc::from("point"),
            scope.rows,
            None,
            Some(draws),
            0.,
        )
        .with_validation("not_applicable"))
    }

    /// Effect columns (source effects then target effect) of the joint draws, draw-major.
    #[must_use]
    pub fn effect_draws(&self) -> (Vec<String>, Vec<f64>) {
        let width = self.draws.width();
        let first = width - self.effect_names.len();
        let mut values = Vec::with_capacity(self.draws.n_draws * self.effect_names.len());
        for draw in 0..self.draws.n_draws {
            values.extend_from_slice(&self.draws.values[draw * width + first..(draw + 1) * width]);
        }
        (self.effect_names.clone(), values)
    }
}

/// Number of covariates and sizes of the parameter blocks.
#[derive(Clone, Copy)]
struct Layout {
    p: usize,
    q: usize,
    r: usize,
    blocks: usize,
    sharing: SourceSharing,
    varying: VaryingBlock,
}

impl Layout {
    fn new(p: usize, model: &JointTransportModel, sources: usize) -> Self {
        let (q, r) = match model.varying {
            VaryingBlock::Intercept => (1 + 2 * p, 1),
            VaryingBlock::InterceptAndCovariates => (1 + p, 1 + p),
        };
        let blocks = match model.sharing {
            SourceSharing::IndependentVaryingBlocks => sources,
            SourceSharing::SharedVaryingBlock => 1,
        };
        Self { p, q, r, blocks, sharing: model.sharing, varying: model.varying }
    }

    const fn dim(&self) -> usize {
        self.q + self.blocks * self.r
    }

    /// Block of the source at `position` among the sources of the fit.
    const fn block(&self, position: usize) -> usize {
        match self.sharing {
            SourceSharing::IndependentVaryingBlocks => position,
            SourceSharing::SharedVaryingBlock => 0,
        }
    }

    /// Global parameter index of local row feature `k` (`0..q+r`) in `block`.
    const fn index(&self, k: usize, block: usize) -> usize {
        if k < self.q { k } else { self.q + block * self.r + (k - self.q) }
    }

    /// Row features `[w, v]` of one unit.
    fn row(&self, treated: bool, x: &[f64], out: &mut Vec<f64>) {
        out.clear();
        let a = if treated { 1.0 } else { 0.0 };
        out.push(a);
        out.extend(x.iter().map(|value| a * value));
        if self.varying == VaryingBlock::Intercept {
            out.extend_from_slice(x);
        }
        out.push(1.0);
        if self.varying == VaryingBlock::InterceptAndCovariates {
            out.extend_from_slice(x);
        }
    }

    /// Effect vector `[1, xbar, 0..]` over the full parameter space.
    fn effect_vector(&self, mean_x: &[f64]) -> Vec<f64> {
        let mut c = vec![0.0; self.dim()];
        c[0] = 1.0;
        c[1..=self.p].copy_from_slice(mean_x);
        c
    }
}

fn feature_name(model: &JointTransportModel, j: usize) -> String {
    format!("x{}", model.features[j])
}

fn parameter_names(layout: &Layout, model: &JointTransportModel, ids: &[&str]) -> Vec<String> {
    let mut names = vec!["theta.treatment".to_owned()];
    for j in 0..layout.p {
        names.push(format!("theta.treatment:{}", feature_name(model, j)));
    }
    if layout.varying == VaryingBlock::Intercept {
        for j in 0..layout.p {
            names.push(format!("theta.{}", feature_name(model, j)));
        }
    }
    let owners: Vec<&str> = match layout.sharing {
        SourceSharing::IndependentVaryingBlocks => ids[..layout.blocks].to_vec(),
        SourceSharing::SharedVaryingBlock => vec!["shared"; layout.blocks],
    };
    for owner in owners {
        names.push(format!("gamma.{owner}.intercept"));
        if layout.varying == VaryingBlock::InterceptAndCovariates {
            for j in 0..layout.p {
                names.push(format!("gamma.{owner}.{}", feature_name(model, j)));
            }
        }
    }
    names
}

/// Lower Cholesky factor with its smallest relative pivot, or the failing index and its
/// relative pivot, under the one kernel acceptance rule.
fn cholesky(a: &[f64], n: usize) -> Result<(Vec<f64>, f64), (usize, f64)> {
    use antecedent_kernels::cholesky::{CholeskyError, cholesky_spd_pivots_into};
    let mut l = vec![0.0; n * n];
    match cholesky_spd_pivots_into(a, n, &mut l) {
        Ok(smallest) => Ok((l, smallest)),
        Err(refusal) => Err(match refusal.error {
            CholeskyError::NotPositiveDefinite { index } => (index, refusal.ratio),
            CholeskyError::BufferTooShort => (0, f64::NAN),
        }),
    }
}

/// Solve `L y = b`.
fn forward_solve(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    antecedent_kernels::forward_solve_into(l, n, b, &mut y);
    y
}

/// Solve `L' x = y`.
fn back_solve(l: &[f64], n: usize, y: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; n];
    antecedent_kernels::back_solve_into(l, n, y, &mut x);
    x
}

fn chol_solve(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    back_solve(l, n, &forward_solve(l, n, b))
}

fn chol_inverse(l: &[f64], n: usize) -> Vec<f64> {
    antecedent_kernels::chol_inverse(l, n)
}

fn mat_vec(a: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    (0..n).map(|i| (0..n).map(|j| a[i * n + j] * x[j]).sum()).collect()
}

fn quadratic(a: &[f64], n: usize, left: &[f64], right: &[f64]) -> f64 {
    let image = mat_vec(a, n, right);
    left.iter().zip(&image).map(|(l, r)| l * r).sum()
}

fn column_means(columns: &[Vec<f64>], rows: usize) -> Vec<f64> {
    columns.iter().map(|column| column.iter().sum::<f64>() / rows as f64).collect()
}

/// Validated prior precision of one block.
struct PriorBlock {
    mean: Vec<f64>,
    precision: Vec<f64>,
}

fn prior_block(prior: &GaussianPrior, dim: usize) -> Result<PriorBlock, Refused> {
    if prior.mean.len() != dim || prior.covariance.len() != dim * dim {
        return Err(JointTransportRefusal::new(
            antecedent_core::reason_code!("prior_dimension_mismatch"),
            DETAIL_PRIOR_DIMENSION,
            format!("prior block needs {dim} coefficients and a {dim}x{dim} covariance"),
        )
        .at("validate")
        .into());
    }
    let scale = prior.covariance.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let mut symmetric = true;
    for i in 0..dim {
        for j in 0..i {
            let gap = (prior.covariance[i * dim + j] - prior.covariance[j * dim + i]).abs();
            symmetric &= gap <= 1e-12 * scale;
        }
    }
    if !symmetric || prior.mean.iter().chain(&prior.covariance).any(|value| !value.is_finite()) {
        return Err(
            invalid(DETAIL_INVALID_PRIOR, "prior covariance must be finite and symmetric").into()
        );
    }
    let (factor, _) = cholesky(&prior.covariance, dim).map_err(|(index, ratio)| {
        let mut refusal =
            invalid(DETAIL_INVALID_PRIOR, "prior covariance must be positive definite");
        refusal.failure.min_pivot_ratio = Some(ratio);
        refusal.failure.failing_column = Some(format!("prior[{index}]"));
        refusal
    })?;
    Ok(PriorBlock { mean: prior.mean.clone(), precision: chol_inverse(&factor, dim) })
}

/// Exact Gaussian posterior with its precision factor.
struct Posterior {
    mean: Vec<f64>,
    covariance: Vec<f64>,
    precision_factor: Vec<f64>,
    min_pivot_ratio: f64,
}

fn singular(names: &[String], index: usize, ratio: f64, what: &str) -> JointTransportRefusal {
    let mut refusal = JointTransportRefusal::new(
        antecedent_core::reason_code!("design_rank_deficient"),
        DETAIL_SINGULAR_FIT,
        format!("{what} is singular at parameter {}", names[index]),
    )
    .at("fit");
    refusal.failure.min_pivot_ratio = Some(ratio);
    refusal.failure.failing_column = Some(names[index].clone());
    refusal
}

struct Assembly<'a> {
    layout: &'a Layout,
    theta: &'a PriorBlock,
    gamma: &'a PriorBlock,
    names: &'a [String],
}

fn assemble_posterior(
    asm: &Assembly<'_>,
    sources: &[&SourceData],
    check_data_information: bool,
) -> Result<Posterior, Refused> {
    let layout = asm.layout;
    let dim = layout.dim();
    let mut info = vec![0.0; dim * dim];
    let mut moment = vec![0.0; dim];
    let mut row = Vec::new();
    let mut x = vec![0.0; layout.p];
    for (position, source) in sources.iter().enumerate() {
        let block = layout.block(position);
        let weight = 1.0 / source.noise_variance;
        for i in 0..source.outcome.len() {
            for (j, column) in source.covariates.iter().enumerate() {
                x[j] = column[i];
            }
            layout.row(source.treatment[i], &x, &mut row);
            for (k, zk) in row.iter().enumerate() {
                let gk = layout.index(k, block);
                moment[gk] += weight * zk * source.outcome[i];
                for (m, zm) in row.iter().enumerate() {
                    info[gk * dim + layout.index(m, block)] += weight * zk * zm;
                }
            }
        }
    }
    let data_pivot = match cholesky(&info, dim) {
        Ok((_, smallest)) => smallest,
        Err((index, ratio)) if check_data_information => {
            return Err(singular(asm.names, index, ratio, "the data information matrix").into());
        }
        Err((_, ratio)) => ratio,
    };
    let mut precision = info;
    let mut prior_mean = vec![0.0; dim];
    let q = layout.q;
    prior_mean[..q].copy_from_slice(&asm.theta.mean);
    for i in 0..q {
        for j in 0..q {
            precision[i * dim + j] += asm.theta.precision[i * q + j];
        }
    }
    for block in 0..layout.blocks {
        let offset = q + block * layout.r;
        prior_mean[offset..offset + layout.r].copy_from_slice(&asm.gamma.mean);
        for i in 0..layout.r {
            for j in 0..layout.r {
                precision[(offset + i) * dim + offset + j] += asm.gamma.precision[i * layout.r + j];
            }
        }
    }
    let prior_part = prior_precision_times_mean(asm, &prior_mean);
    for (m, p) in moment.iter_mut().zip(prior_part) {
        *m += p;
    }
    let (factor, _) = cholesky(&precision, dim)
        .map_err(|(index, ratio)| singular(asm.names, index, ratio, "the posterior precision"))?;
    let mean = chol_solve(&factor, dim, &moment);
    let covariance = chol_inverse(&factor, dim);
    antecedent_prob::fit_counts::note_posterior_fit();
    Ok(Posterior { mean, covariance, precision_factor: factor, min_pivot_ratio: data_pivot })
}

/// `P0 m0` block by block, from the prior precisions.
fn prior_precision_times_mean(asm: &Assembly<'_>, prior_mean: &[f64]) -> Vec<f64> {
    let layout = asm.layout;
    let mut out = vec![0.0; layout.dim()];
    let head = mat_vec(&asm.theta.precision, layout.q, &prior_mean[..layout.q]);
    out[..layout.q].copy_from_slice(&head);
    for block in 0..layout.blocks {
        let offset = layout.q + block * layout.r;
        let part = mat_vec(&asm.gamma.precision, layout.r, &prior_mean[offset..offset + layout.r]);
        out[offset..offset + layout.r].copy_from_slice(&part);
    }
    out
}

fn ids_overlap(left: &[String], right: &[String]) -> Vec<String> {
    let set: BTreeSet<&String> = left.iter().collect();
    right.iter().filter(|id| set.contains(id)).cloned().collect()
}

fn validate_declaration(
    id: &TransportIdentification,
    model: &JointTransportModel,
    options: &JointTransportOptions,
) -> Result<IdentificationRecord, Refused> {
    if model.graph != TransportGraphClass::FixedDag {
        return Err(unsupported_graph_refusal().into());
    }
    let (record, over): (IdentificationRecord, Vec<u32>) = match id {
        TransportIdentification::Transportable {
            formula: TransportFormula::Direct(_),
            certificate,
        } => (
            IdentificationRecord {
                rule: certificate.rule.to_string(),
                status: "identified",
                formula: "direct",
            },
            Vec::new(),
        ),
        TransportIdentification::Transportable {
            formula: TransportFormula::Standardize { over, .. },
            certificate,
        } => (
            IdentificationRecord {
                rule: certificate.rule.to_string(),
                status: "identified",
                formula: "standardize",
            },
            over.iter().map(|v| v.raw()).collect(),
        ),
        TransportIdentification::MissingEvidence(_) => {
            return Err(JointTransportRefusal::new(
                antecedent_core::reason_code!("transport_missing_evidence"),
                DETAIL_IDENTIFICATION,
                "the transport derivation lacks a required source regime",
            )
            .at("identify")
            .into());
        }
        _ => {
            return Err(JointTransportRefusal::new(
                antecedent_core::reason_code!("transport_not_certified"),
                DETAIL_IDENTIFICATION,
                "a direct or standardization transport certificate is required; a prior \
                 cannot supply identification",
            )
            .at("identify")
            .into());
        }
    };
    let mut expected = over;
    expected.sort_unstable();
    let mut actual = model.features.clone();
    actual.sort_unstable();
    if expected != actual {
        return Err(JointTransportRefusal::new(
            antecedent_core::reason_code!("invalid_argument"),
            DETAIL_FEATURE_MISMATCH,
            "model covariates must equal the certified standardizers",
        )
        .at("validate")
        .into());
    }
    if options.draws == 0 {
        return Err(invalid(DETAIL_INVALID_INPUT, "draw count must be at least 1").into());
    }
    if model.dependence != SourceDependence::IndependentSamples {
        return Err(JointTransportRefusal::new(
            antecedent_core::reason_code!("sampling_dependence_unknown"),
            DETAIL_SOURCE_DEPENDENCE,
            "only independent source samples with disjoint units are supported",
        )
        .at("validate")
        .into());
    }
    let tolerance_ok = model.max_unsupported_mass.is_finite()
        && (0.0..1.0).contains(&model.max_unsupported_mass)
        && model.conflict_z_threshold.is_finite()
        && model.conflict_z_threshold > 0.0;
    if !tolerance_ok {
        return Err(invalid(
            DETAIL_INVALID_INPUT,
            "overlap tolerance must be in [0, 1) and the conflict threshold positive",
        )
        .into());
    }
    Ok(record)
}

fn validate_sources(model: &JointTransportModel, sources: &[SourceData]) -> Result<(), Refused> {
    if sources.is_empty() {
        return Err(JointTransportRefusal::new(
            antecedent_core::reason_code!("transport_missing_evidence"),
            DETAIL_MISSING_SOURCE,
            "at least one source trial is required",
        )
        .at("validate")
        .into());
    }
    let p = model.features.len();
    let mut seen = BTreeSet::new();
    for source in sources {
        let n = source.outcome.len();
        let finite = source.outcome.iter().all(|v| v.is_finite())
            && source.covariates.iter().all(|c| c.len() == n && c.iter().all(|v| v.is_finite()));
        if n == 0
            || source.treatment.len() != n
            || source.covariates.len() != p
            || !finite
            || !source.noise_variance.is_finite()
            || source.noise_variance <= 0.0
            || source.id.trim().is_empty()
            || source.identity.snapshot_digest.trim().is_empty()
            || !seen.insert(source.id.as_str())
        {
            return Err(invalid(
                DETAIL_INVALID_INPUT,
                format!(
                    "source `{}` is malformed (shape, finiteness, noise or identity)",
                    source.id
                ),
            )
            .into());
        }
    }
    Ok(())
}

fn validate_target<'a>(
    model: &JointTransportModel,
    target: Option<&'a TargetData>,
) -> Result<&'a TargetData, Refused> {
    let missing = || {
        JointTransportRefusal::new(
            antecedent_core::reason_code!("joint_law_required"),
            DETAIL_MISSING_LAW,
            "the target covariate law (a nonempty target sample) is required",
        )
        .at("validate")
    };
    let target = target.ok_or_else(missing)?;
    if target.rows == 0 {
        return Err(missing().into());
    }
    let finite =
        target.covariates.iter().all(|c| c.len() == target.rows && c.iter().all(|v| v.is_finite()));
    if target.covariates.len() != model.features.len()
        || !finite
        || target.identity.snapshot_digest.trim().is_empty()
    {
        return Err(invalid(DETAIL_INVALID_INPUT, "target covariates are malformed").into());
    }
    Ok(target)
}

/// Unit ownership: sources are disjoint from each other and from the target.
fn check_unit_ownership(sources: &[SourceData], target: &TargetData) -> Result<(), Refused> {
    let mut owners: Vec<&[String]> =
        sources.iter().map(|source| source.identity.datum_ids.as_slice()).collect();
    owners.push(&target.identity.datum_ids);
    for i in 0..owners.len() {
        for j in (i + 1)..owners.len() {
            let shared = ids_overlap(owners[i], owners[j]);
            if !shared.is_empty() {
                let mut refusal = JointTransportRefusal::new(
                    antecedent_core::reason_code!("sampling_dependence_unknown"),
                    DETAIL_SOURCE_DEPENDENCE,
                    "sources and target must own disjoint units; shared units would be \
                     counted twice",
                )
                .at("validate");
                refusal.failure.overlapping_ids = shared;
                return Err(refusal.into());
            }
        }
    }
    Ok(())
}

/// A datum or snapshot may enter exactly one of the likelihood and a prior bank.
///
/// # Errors
/// `invalid_argument` / [`DETAIL_PRIOR_DATA_OVERLAP`] naming the shared snapshot or ids.
#[allow(
    clippy::result_large_err,
    reason = "the public refusal type is deliberately rich; no caller or test depends on boxing it"
)]
pub(crate) fn check_prior_data_overlap(
    priors: &JointPriors,
    sources: &[SourceData],
) -> Result<(), JointTransportRefusal> {
    for prior in [&priors.invariant, &priors.varying] {
        let PriorProvenance::Bank { consumed, .. } = &prior.provenance else {
            continue;
        };
        let mut shared = Vec::new();
        for used in consumed {
            for source in sources {
                if used.snapshot_digest == source.identity.snapshot_digest {
                    shared.push(used.snapshot_digest.clone());
                }
                shared.extend(ids_overlap(&used.datum_ids, &source.identity.datum_ids));
            }
        }
        if !shared.is_empty() {
            shared.sort();
            shared.dedup();
            let mut refusal = JointTransportRefusal::new(
                antecedent_core::reason_code!("invalid_argument"),
                DETAIL_PRIOR_DATA_OVERLAP,
                "observations used to build the prior bank also enter the likelihood; each \
                 datum may enter exactly one",
            )
            .at("validate");
            refusal.failure.overlapping_ids = shared;
            return Err(refusal);
        }
    }
    Ok(())
}

/// Historical ceiling on the logical operations of one support test.
#[deprecated(
    since = "3.2.0",
    note = "no longer enforced: the support test's work is charged to the composition work limit of the execution context"
)]
pub const JOINT_TRANSPORT_MAX_SUPPORT_WORK: u64 = 4_000_000_000;

/// Dimension up to which a k-d tree answers nearest-source queries in logarithmic time; above
/// it the quote is the exhaustive scan.
const SUPPORT_TREE_MAX_DIM: u64 = 8;

/// Bytes of dense `f64` matrices of the model's order a fit holds at once (prior covariance,
/// posterior precision, its factor and a work matrix).
const DENSE_MODEL_COPIES: u128 = 4;

/// Why a fit's declared size cannot be funded by the execution context.
#[doc(hidden)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FitSizeRefusal {
    /// The parameter count's dense work exceeds the fit work limit.
    Parameters(String),
    /// The draws' work exceeds the fit work limit.
    Draws(String),
    /// The admission pool cannot hold the model's dense matrices.
    Memory(String),
}

impl FitSizeRefusal {
    /// The typed refusal, under the caller's `(parameters, draws, admission)` details. Work
    /// above the limit is an `execution_resource_limit`; an unfunded pool keeps the
    /// admission refusal the draw buffer already raises.
    pub(crate) fn into_refusal(
        self,
        details: (&'static str, &'static str, &'static str),
    ) -> JointTransportRefusal {
        let (parameters, draws, admission) = details;
        let (code, detail, message) = match self {
            Self::Parameters(message) => {
                (antecedent_core::reason_code!("execution_resource_limit"), parameters, message)
            }
            Self::Draws(message) => {
                (antecedent_core::reason_code!("execution_resource_limit"), draws, message)
            }
            Self::Memory(message) => {
                (antecedent_core::reason_code!("transport_budget_cancel"), admission, message)
            }
        };
        JointTransportRefusal::new(code, detail, message).at("validate")
    }
}

/// Admit a fit of `dim` parameters, `draws` aligned draws and `effects` effect vectors against
/// `ctx`: the dense work of factoring the `dim x dim` posterior (`dim^3`) and of back-solving
/// and projecting every draw (`dim * (dim + effects)` each) must fit the fit work limit, and
/// the pool must hold the dense matrices. The returned lease holds those bytes while the fit
/// runs.
///
/// # Errors
///
/// The work or the dense matrices exceed what `ctx` funds.
#[doc(hidden)]
pub fn admit_fit_size(
    dim: usize,
    draws: usize,
    effects: usize,
    ctx: &ExecutionContext,
) -> Result<antecedent_core::execution::AdmissionLease, FitSizeRefusal> {
    let limit = u128::from(ctx.fit_work_limit());
    let order = dim as u128;
    let factor_work = order.saturating_mul(order).saturating_mul(order);
    if factor_work > limit {
        return Err(FitSizeRefusal::Parameters(format!(
            "the model has {dim} parameters; factoring its posterior needs {factor_work} \
             operations, above the fit work limit {limit}; next attempt: declare fewer \
             covariates or raise the fit work limit"
        )));
    }
    let draw_work =
        (draws as u128).saturating_mul(order.saturating_mul(order.saturating_add(effects as u128)));
    if draw_work > limit {
        return Err(FitSizeRefusal::Draws(format!(
            "{draws} draws of {dim} parameters need {draw_work} operations, above the fit work \
             limit {limit}; next attempt: request fewer draws or raise the fit work limit"
        )));
    }
    let bytes = order
        .saturating_mul(order)
        .saturating_mul(DENSE_MODEL_COPIES)
        .saturating_mul(size_of::<f64>() as u128);
    u64::try_from(bytes)
        .map_err(|_| "the dense model size overflows".to_owned())
        .and_then(|bytes| ctx.acquire_admission(0, bytes).map_err(|error| error.to_string()))
        .map_err(|detail| {
            FitSizeRefusal::Memory(format!(
                "the admission pool cannot fund the {dim}-parameter model: {detail}"
            ))
        })
}

/// Parameter count of the model `model` declares over `sources` sources.
#[doc(hidden)]
#[must_use]
pub fn declared_parameters(model: &JointTransportModel, sources: usize) -> usize {
    Layout::new(model.features.len(), model, sources).dim()
}

/// Target rows tested between cancellation checks.
const SUPPORT_QUERY_CHUNK: usize = 1024;

/// Why the support test could not decide the unsupported mass.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum SupportTestFailure {
    /// The execution context was cancelled.
    Cancelled,
    /// The quoted work or memory exceeded what the context may spend.
    ResourceLimit(String),
    /// The covariates cannot be indexed.
    Invalid(String),
}

fn support_failure(error: &antecedent_stats::StatsError) -> SupportTestFailure {
    use antecedent_core::execution::AdmissionError;
    use antecedent_stats::StatsError;
    match error {
        StatsError::Cancelled | StatsError::Admission(AdmissionError::Cancelled) => {
            SupportTestFailure::Cancelled
        }
        StatsError::Admission(_)
        | StatsError::ResourceLimit { .. }
        | StatsError::WorkLimit { .. } => SupportTestFailure::ResourceLimit(error.to_string()),
        _ => SupportTestFailure::Invalid(error.to_string()),
    }
}

/// Logical operations one source's support test needs: building its index and answering the
/// target queries, each touching `dim` coordinates per visited row.
fn support_work_quote(source_rows: usize, target_rows: usize, dim: usize) -> Option<u64> {
    let sources = u64::try_from(source_rows).ok()?;
    let rows = sources.checked_add(u64::try_from(target_rows).ok()?)?;
    let dim = u64::try_from(dim).ok()?;
    let visited = if dim <= SUPPORT_TREE_MAX_DIM {
        u64::from(u64::BITS - sources.leading_zeros()).max(1)
    } else {
        sources.max(1)
    };
    rows.checked_mul(visited)?.checked_mul(dim)
}

/// Smallest scale, relative to the column's magnitude, a covariate column is measured in.
const SUPPORT_MIN_RELATIVE_SCALE: f64 = 1e-8;

/// Spread of a covariate column: its standard deviation, floored at a tiny fraction of the
/// column's magnitude so that a constant column (one atom) has a vanishing scale: only an exact
/// match is then within reach of it.
fn support_scale(column: &[f64]) -> f64 {
    let n = column.len() as f64;
    let mean = column.iter().sum::<f64>() / n;
    let sd = (column.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt();
    if sd.is_finite() { sd.max(SUPPORT_MIN_RELATIVE_SCALE * mean.abs().max(1.0)) } else { 1.0 }
}

/// Radius of the support balls of a source with `rows` rows in `dim` standardized dimensions:
/// `rows^(-1 / (dim + 2))`.
///
/// It shrinks with the sample (the estimated support converges to the true one) while
/// `rows * radius^dim` grows without bound (every ball region is eventually populated), the two
/// conditions of Devroye and Wise (1980), and it is independent of the sample's own spacing, so
/// one stray row or a covariate that repeats in clumps cannot widen or narrow it. A gap in
/// the covariate law larger than this fraction of its spread is a hole.
fn support_radius(rows: usize, dim: usize) -> f64 {
    (rows as f64).powf(-1.0 / (dim as f64 + 2.0))
}

/// Fraction of target rows outside the support of every source covariate law.
///
/// This is a support test, not a range test. A source's support is estimated by the union of
/// closed balls, in covariates scaled by that source's own spread, centered on its rows with the
/// sample-size radius of [`support_radius`] (Devroye and Wise 1980). A target row is supported
/// when some source ball contains it, so a hole in the covariate law (two clusters, a ring, an
/// L-shaped design) leaves target rows inside the covariates' bounding box unsupported, a
/// discrete covariate is supported only on its observed atoms (atoms farther apart than the
/// radius), a target row far outside every source is unsupported exactly as a range test would
/// find, and a sparse or clumpy sample (replicated values with gaps between them) still supports
/// the target rows between its atoms, within the radius.
///
/// # Errors
///
/// Cancellation, a quoted work above the composition work limit of `ctx` or memory the context
/// cannot fund, or covariates that cannot be indexed.
pub(crate) fn unsupported_mass(
    sources: &[SourceData],
    target: &TargetData,
    ctx: &ExecutionContext,
) -> Result<f64, SupportTestFailure> {
    let dim = target.covariates.len();
    if dim == 0 || target.rows == 0 {
        return Ok(0.0);
    }
    let mut work = 0_u64;
    for source in sources {
        work = support_work_quote(source.outcome.len(), target.rows, dim)
            .and_then(|quote| work.checked_add(quote))
            .ok_or_else(|| {
                SupportTestFailure::ResourceLimit("the support test's work quote overflows".into())
            })?;
    }
    let limit = ctx.composition_work_limit();
    if work > limit {
        return Err(SupportTestFailure::ResourceLimit(format!(
            "the support test needs {work} operations, above the composition work limit \
             {limit}; next attempt: subsample the source or target rows, declare fewer \
             covariates, or raise the composition work limit"
        )));
    }
    let mut supported = vec![false; target.rows];
    let mut query = vec![0.0; dim];
    for source in sources {
        if ctx.cancellation.is_cancelled() {
            return Err(SupportTestFailure::Cancelled);
        }
        let rows = source.outcome.len();
        let scales: Vec<f64> = source.covariates.iter().map(|c| support_scale(c)).collect();
        let mut features = Vec::with_capacity(rows * dim);
        for row in 0..rows {
            features.extend(source.covariates.iter().zip(&scales).map(|(c, scale)| c[row] / scale));
        }
        let radius = support_radius(rows, dim);
        let index = antecedent_stats::MatchingIndex::exact_within(
            &features,
            dim,
            &(0..rows).collect::<Vec<_>>(),
            antecedent_stats::MatchingDistance::Euclidean,
            ctx,
        )
        .map_err(|error| support_failure(&error))?;
        for (row, flag) in supported.iter_mut().enumerate() {
            if row % SUPPORT_QUERY_CHUNK == 0 && ctx.cancellation.is_cancelled() {
                return Err(SupportTestFailure::Cancelled);
            }
            if *flag {
                continue;
            }
            let columns = target.covariates.iter().zip(&scales);
            for (slot, (column, scale)) in query.iter_mut().zip(columns) {
                *slot = column[row] / scale;
            }
            *flag = index
                .nearest(&query, Some(radius))
                .map_err(|error| support_failure(&error))?
                .is_some();
        }
    }
    let outside = supported.iter().filter(|flag| !**flag).count();
    Ok(outside as f64 / target.rows as f64)
}

/// The typed refusal of a support test that could not decide: cancellation, an exhausted
/// resource (`execution_resource_limit`, never a support verdict) or covariates that cannot be
/// indexed. `details` are the caller's `(cancelled, resource limit, invalid input)` details.
pub(crate) fn support_test_refusal(
    failure: SupportTestFailure,
    details: (&'static str, &'static str, &'static str),
) -> JointTransportRefusal {
    let (cancelled, limit, invalid_input) = details;
    let (code, detail, message) = match failure {
        SupportTestFailure::Cancelled => (
            antecedent_core::reason_code!("transport_budget_cancel"),
            cancelled,
            "the target support test was cancelled".to_owned(),
        ),
        SupportTestFailure::ResourceLimit(reason) => (
            antecedent_core::reason_code!("execution_resource_limit"),
            limit,
            format!("the target support test cannot run within its resources: {reason}"),
        ),
        SupportTestFailure::Invalid(reason) => (
            antecedent_core::reason_code!("invalid_argument"),
            invalid_input,
            format!("the covariates cannot be tested for support: {reason}"),
        ),
    };
    JointTransportRefusal::new(code, detail, message).at("overlap")
}

/// Box-Muller normals over a `SplitMix64` stream.
struct NormalStream {
    state: u64,
    spare: Option<f64>,
}

impl NormalStream {
    const fn new(seed: u64) -> Self {
        Self { state: seed_mix(seed), spare: None }
    }

    fn unit(&mut self) -> f64 {
        (splitmix64(&mut self.state) >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn next(&mut self) -> f64 {
        if let Some(value) = self.spare.take() {
            return value;
        }
        let u1 = 1.0 - self.unit();
        let u2 = self.unit();
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        self.spare = Some(radius * angle.sin());
        radius * angle.cos()
    }
}

fn disagreement(
    asm: &Assembly<'_>,
    model: &JointTransportModel,
    sources: &[SourceData],
    target_effect: &[f64],
) -> Result<SourceDisagreement, Refused> {
    if sources.len() < 2 {
        return Ok(SourceDisagreement {
            per_source: Vec::new(),
            pairs: Vec::new(),
            max_abs_z: 0.0,
            flagged: false,
        });
    }
    let alone_layout = Layout { blocks: 1, ..*asm.layout };
    let mut per_source = Vec::with_capacity(sources.len());
    for source in sources {
        let names = parameter_names(&alone_layout, model, &[source.id.as_str()]);
        let alone = Assembly { layout: &alone_layout, names: &names, ..*asm };
        let posterior = assemble_posterior(&alone, &[source], false)?;
        let c = &target_effect[..alone_layout.dim()];
        per_source.push(SourceEffectSummary {
            source_id: source.id.clone(),
            mean: c.iter().zip(&posterior.mean).map(|(a, b)| a * b).sum(),
            variance: quadratic(&posterior.covariance, alone_layout.dim(), c, c),
        });
    }
    let mut pairs = Vec::new();
    let mut max_abs_z = 0.0_f64;
    for i in 0..per_source.len() {
        for j in (i + 1)..per_source.len() {
            let (a, b) = (&per_source[i], &per_source[j]);
            let z = (a.mean - b.mean) / (a.variance + b.variance).sqrt();
            max_abs_z = max_abs_z.max(z.abs());
            pairs.push(PairDisagreement {
                left: a.source_id.clone(),
                right: b.source_id.clone(),
                z,
            });
        }
    }
    Ok(SourceDisagreement {
        per_source,
        pairs,
        max_abs_z,
        flagged: max_abs_z > model.conflict_z_threshold,
    })
}

fn model_identity(model: &JointTransportModel, layout: &Layout, sources: &[SourceData]) -> String {
    let labels: Vec<_> = sources.iter().map(|s| s.id.as_str()).collect();
    model_identity_with_source_labels(model, layout, sources, &labels)
}

fn calibration_model_identity(
    model: &JointTransportModel,
    layout: &Layout,
    sources: &[SourceData],
) -> String {
    // IDs label columns and provenance; source order, known variances and all model facts
    // remain exact. Preserve the original measured s0/s1 construction byte for byte.
    let labels: Vec<_> = (0..sources.len()).map(|i| format!("s{i}")).collect();
    let labels: Vec<_> = labels.iter().map(String::as_str).collect();
    model_identity_with_source_labels(model, layout, sources, &labels)
}

#[allow(deprecated, reason = "the retired ceilings stay as recorded identity figures")]
fn model_identity_with_source_labels(
    model: &JointTransportModel,
    layout: &Layout,
    sources: &[SourceData],
    labels: &[&str],
) -> String {
    format!(
        "joint_bayesian_transport_v1|graph=fixed_dag|features={:?}|varying={:?}|sharing={:?}|\
         sources={}|noise={:?}|theta_prior={}|gamma_prior={}|dim={}|max_draws={}|max_parameters={}",
        model.features,
        model.varying,
        model.sharing,
        labels.join(","),
        sources.iter().map(|s| s.noise_variance.to_bits()).collect::<Vec<_>>(),
        prior_identity_bits(&model.priors.invariant),
        prior_identity_bits(&model.priors.varying),
        layout.dim(),
        JOINT_TRANSPORT_MAX_DRAWS,
        JOINT_TRANSPORT_MAX_PARAMETERS,
    )
}

struct EffectSet {
    names: Vec<String>,
    vectors: Vec<Vec<f64>>,
}

fn effect_set(layout: &Layout, sources: &[SourceData], target: &TargetData) -> EffectSet {
    let mut names = Vec::with_capacity(sources.len() + 1);
    let mut vectors = Vec::with_capacity(sources.len() + 1);
    for source in sources {
        names.push(format!("effect.source.{}", source.id));
        vectors.push(layout.effect_vector(&column_means(&source.covariates, source.outcome.len())));
    }
    names.push("effect.target".to_owned());
    vectors.push(layout.effect_vector(&column_means(&target.covariates, target.rows)));
    EffectSet { names, vectors }
}

fn draw_joint(
    posterior: &Posterior,
    effects: &EffectSet,
    parameter_names: &[String],
    options: &JointTransportOptions,
    ctx: &ExecutionContext,
) -> Result<JointDraws, Refused> {
    let dim = posterior.mean.len();
    let width = dim + effects.vectors.len();
    let mut stream = NormalStream::new(options.seed);
    if ctx.cancellation.is_cancelled() {
        return Err(JointTransportRefusal::new(
            antecedent_core::reason_code!("transport_budget_cancel"),
            DETAIL_CANCELLED,
            "joint transport draws were cancelled",
        )
        .at("draw")
        .into());
    }
    // The retained draws are leased on the pool before they are allocated.
    let _admitted = options
        .draws
        .checked_mul(width)
        .and_then(|cells| u64::try_from(cells.checked_mul(size_of::<f64>())?).ok())
        .ok_or("draw buffer size overflow".to_owned())
        .and_then(|bytes| ctx.acquire_admission(0, bytes).map_err(|error| error.to_string()))
        .map_err(|detail| {
            Refused::from(
                JointTransportRefusal::new(
                    antecedent_core::reason_code!("transport_budget_cancel"),
                    antecedent_core::reason_details::bayesian_transport::ADMISSION_REFUSED,
                    format!("the admission pool cannot fund the joint draws: {detail}"),
                )
                .at("draw"),
            )
        })?;
    let mut values = Vec::with_capacity(options.draws * width);
    let mut z = vec![0.0; dim];
    for draw in 0..options.draws {
        if draw % 1024 == 0 && ctx.cancellation.is_cancelled() {
            return Err(JointTransportRefusal::new(
                antecedent_core::reason_code!("transport_budget_cancel"),
                DETAIL_CANCELLED,
                "joint transport draws were cancelled",
            )
            .at("draw")
            .into());
        }
        for value in &mut z {
            *value = stream.next();
        }
        let shift = back_solve(&posterior.precision_factor, dim, &z);
        let parameters: Vec<f64> = posterior.mean.iter().zip(&shift).map(|(m, s)| m + s).collect();
        values.extend_from_slice(&parameters);
        for c in &effects.vectors {
            values.push(c.iter().zip(&parameters).map(|(a, b)| a * b).sum());
        }
        antecedent_prob::fit_counts::note_posterior_draw();
    }
    let mut names = parameter_names.to_vec();
    names.extend(effects.names.iter().cloned());
    Ok(JointDraws {
        names,
        values,
        n_draws: options.draws,
        rng_id: format!("splitmix64_box_muller_v1:seed={}:stream=0", options.seed),
    })
}

/// Fit the joint source-target model exactly and draw aligned joint posterior samples.
///
/// Identification is read from `id` and copied to the result; no prior can change it.
///
/// # Errors
/// A [`JointTransportRefusal`] (convertible to [`EstimationError`]): unsupported graph,
/// uncertified derivation, mismatched covariates, missing law or source, undeclared source
/// dependence, prior/likelihood double use, prior or draw bounds, weak target overlap,
/// singular data information, or cancellation.
#[allow(
    clippy::result_large_err,
    reason = "the public refusal type is deliberately rich and part of the stable signature; the private pipeline boxes it and this boundary unboxes it"
)]
pub fn fit_joint_bayesian_transport(
    id: &TransportIdentification,
    model: &JointTransportModel,
    sources: &[SourceData],
    target: Option<&TargetData>,
    options: &JointTransportOptions,
    ctx: &ExecutionContext,
) -> Result<JointTransportFit, JointTransportRefusal> {
    fit_inner(id, model, sources, target, options, ctx).map_err(|refusal| *refusal)
}

/// Admit the fit's dense work and matrices against `ctx`, refusing a cancelled context first.
fn admit_fit(
    dim: usize,
    draws: usize,
    sources: usize,
    ctx: &ExecutionContext,
) -> Result<antecedent_core::execution::AdmissionLease, Refused> {
    if ctx.cancellation.is_cancelled() {
        return Err(JointTransportRefusal::new(
            antecedent_core::reason_code!("transport_budget_cancel"),
            DETAIL_CANCELLED,
            "joint transport was cancelled",
        )
        .at("validate")
        .into());
    }
    admit_fit_size(dim, draws, sources + 1, ctx).map_err(|refusal| {
        Refused::from(refusal.into_refusal((
            DETAIL_TOO_MANY_PARAMETERS,
            DETAIL_TOO_MANY_DRAWS,
            antecedent_core::reason_details::bayesian_transport::ADMISSION_REFUSED,
        )))
    })
}

fn fit_inner(
    id: &TransportIdentification,
    model: &JointTransportModel,
    sources: &[SourceData],
    target: Option<&TargetData>,
    options: &JointTransportOptions,
    ctx: &ExecutionContext,
) -> Result<JointTransportFit, Refused> {
    let identification = validate_declaration(id, model, options)?;
    validate_sources(model, sources)?;
    let target = validate_target(model, target)?;
    let layout = Layout::new(model.features.len(), model, sources.len());
    let _dense = admit_fit(layout.dim(), options.draws, sources.len(), ctx)?;
    let theta = prior_block(&model.priors.invariant, layout.q)?;
    let gamma = prior_block(&model.priors.varying, layout.r)?;
    check_unit_ownership(sources, target)?;
    check_prior_data_overlap(&model.priors, sources)?;
    let mass = unsupported_mass(sources, target, ctx).map_err(|failure| {
        Refused::from(support_test_refusal(
            failure,
            (DETAIL_CANCELLED, DETAIL_SUPPORT_RESOURCE_LIMIT, DETAIL_INVALID_INPUT),
        ))
    })?;
    if mass > model.max_unsupported_mass {
        let mut refusal = JointTransportRefusal::new(
            antecedent_core::reason_code!("transport_support_failure"),
            DETAIL_WEAK_OVERLAP,
            "target covariate mass outside the source support exceeds the declared tolerance",
        )
        .at("overlap");
        refusal.failure.unsupported_mass = Some(mass);
        refusal.failure.tolerance = Some(model.max_unsupported_mass);
        return Err(refusal.into());
    }
    let ids: Vec<&str> = sources.iter().map(|s| s.id.as_str()).collect();
    let names = parameter_names(&layout, model, &ids);
    let asm = Assembly { layout: &layout, theta: &theta, gamma: &gamma, names: &names };
    let refs: Vec<&SourceData> = sources.iter().collect();
    let posterior = assemble_posterior(&asm, &refs, true)?;
    let effects = effect_set(&layout, sources, target);
    let target_vector = effects.vectors[effects.vectors.len() - 1].clone();
    let disagreement = disagreement(&asm, model, sources, &target_vector)?;
    let draws = draw_joint(&posterior, &effects, &names, options, ctx)?;
    let dim = layout.dim();
    let count = effects.vectors.len();
    let effect_means: Vec<f64> = effects
        .vectors
        .iter()
        .map(|c| c.iter().zip(&posterior.mean).map(|(a, b)| a * b).sum())
        .collect();
    let mut effect_covariance = vec![0.0; count * count];
    for i in 0..count {
        for j in 0..count {
            effect_covariance[i * count + j] =
                quadratic(&posterior.covariance, dim, &effects.vectors[i], &effects.vectors[j]);
        }
    }
    Ok(JointTransportFit {
        calibration_scope: JointCalibrationScope {
            rows: sources
                .iter()
                .try_fold(0_u64, |n, source| {
                    n.checked_add(u64::try_from(source.outcome.len()).ok()?)
                })
                .ok_or_else(|| {
                    invalid(DETAIL_INVALID_INPUT, "candidate source row count overflow")
                })?,
            varying: model.varying,
            sharing: model.sharing,
            sources: sources.len(),
        },
        target_effect_mean: effect_means[count - 1],
        target_effect_variance: effect_covariance[count * count - 1],
        model_identity: model_identity(model, &layout, sources),
        calibration_model_identity: calibration_model_identity(model, &layout, sources),
        diagnostics: JointTransportDiagnostics {
            sampler: JOINT_TRANSPORT_SAMPLER,
            draw_count: options.draws,
            effective_sample_size: options.draws as f64,
            r_hat: None,
            min_pivot_ratio: posterior.min_pivot_ratio,
            overlap: OverlapDiagnostic {
                unsupported_mass: mass,
                tolerance: model.max_unsupported_mass,
            },
            disagreement,
            calibration: JointTransportCalibration::NotMeasured,
        },
        parameter_names: names,
        posterior_mean: posterior.mean,
        posterior_covariance: posterior.covariance,
        effect_names: effects.names,
        effect_means,
        effect_covariance,
        draws,
        identification,
    })
}

#[cfg(test)]
mod prior_identity_bits_tests {
    use super::{GaussianPrior, PriorProvenance, prior_identity_bits};

    #[test]
    fn prior_identity_preserves_order_and_float_bits() {
        let prior = GaussianPrior {
            mean: vec![0.0, -0.0, f64::INFINITY],
            covariance: vec![f64::from_bits(0x7ff8_0000_0000_1234), -1.0],
            provenance: PriorProvenance::Declared,
        };
        assert_eq!(
            prior_identity_bits(&prior),
            "0000000000000000,8000000000000000,7ff0000000000000,7ff8000000001234,bff0000000000000"
        );
        let empty = GaussianPrior {
            mean: vec![],
            covariance: vec![],
            provenance: PriorProvenance::Declared,
        };
        assert_eq!(prior_identity_bits(&empty), "");
    }
}
