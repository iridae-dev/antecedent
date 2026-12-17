//! Explicit penalized binary-propensity configuration for cross-fitted AIPW.
//!
//! This is a *declared nuisance choice*, distinct from `GlmOptions::ridge_on_separation`
//! (a rescue the estimation paths refuse to keep). A ridge-logistic or lasso-logistic
//! propensity is fit on each cross-fit fold's **training rows only**; its penalty is chosen
//! from a fixed grid by inner cross-validated log loss on those same training rows (seeded and
//! replayable), so the evaluation fold never informs the penalty (nor, for the lasso, the
//! selected support). The fits reuse `antecedent-learn`'s [`RidgeLogisticLearner`] /
//! [`LassoLogisticLearner`] and cross-fit driver; there is no second ML stack.
//!
//! Penalty scale: the objective is `-loglik + (lambda / 2) * ||beta||^2` (ridge) or
//! `-loglik + lambda * ||beta||_1` (lasso) on a *sum* (not mean) log likelihood over the
//! fold's training rows, with the intercept unpenalized and each non-intercept column
//! standardized by the training rows' own mean and standard deviation (a column with no
//! variance is zeroed, so it carries no coefficient). The penalty grid is therefore comparable
//! across covariate units but not across training-set sizes.
//!
//! The intervals of these routes (`docs/guides/penalized-aipw.md`) rest on the cross-fitted
//! orthogonal-score argument under a stated remainder condition; the declared configuration
//! travels with the score table through its provenance string.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::hash::{Hash, Hasher};

use antecedent_core::{CanonicalWriter, ExecutionContext, VariableId};
use antecedent_learn::{
    DesignView, FittedPredictor, LassoLogisticLearner, LearnError, LearnerFactory,
    LearnerProvenance, PredictionMap, RidgeLogisticLearner, TargetView,
    cross_fit_with_folds_weighted,
};

use super::penalized_report::{FailedFit, FoldSupport};
use crate::arm::TreatmentArm;
use crate::crossfit_plan::{FoldSource, SHARED_FOLD_ID_ERRORS, derive_fold_ids};
use crate::error::EstimationError;
use crate::learn_nuisance::{intercept_is_constant, learn_err};
use crate::splitmix::mix64;
use crate::util::refuse;

/// Conservative per-declaration configuration cap for penalty grids.
///
/// The 256 MiB policy uses a planning allowance of 4096 bytes per input penalty
/// for copies, Python conversion, and worst-case legacy identity formatting. It is
/// not a shared reservation: downstream copies and concurrent declarations are
/// not charged to this cap or to a later execution context.
const CONTEXT_FREE_GRID_POLICY_BYTES: u64 = 256 * 1024 * 1024;
const CONTEXT_FREE_GRID_BYTES_PER_PENALTY: u64 = 4096;

/// Inner cross-validation folds used to choose the penalty when none is declared.
pub(crate) const DEFAULT_RIDGE_INNER_FOLDS: usize = 5;

/// Default ridge penalty grid (sum-scale `lambda`, standardized covariates).
pub const DEFAULT_RIDGE_GRID: [f64; 6] = [1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3];

/// Default lasso penalty grid (sum-scale `lambda`, standardized covariates): from a nearly
/// unpenalized fit to one that zeroes every slope at moderate sample sizes.
pub(crate) const DEFAULT_LASSO_GRID: [f64; 8] = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0];

/// Marker the score table's provenance carries when its propensity was ridge-penalized.
const RIDGE_PROVENANCE_TAG: &str = ";propensity=ridge_logistic";

/// Marker the score table's provenance carries when its propensity was lasso-penalized.
const LASSO_PROVENANCE_TAG: &str = ";propensity=lasso";

/// Stream tag of the inner penalty-selection fold plan.
const INNER_PLAN_TAG: u64 = 0x1AE5_17D0_F01D_0001;

/// A refusal carrying its registered reason code and the namespaced detail callers switch on.
pub(crate) fn invalid(message: &str) -> EstimationError {
    refuse(
        antecedent_core::reason_code!("invalid_argument"),
        antecedent_core::reason_details::penalized_propensity::INVALID_PENALTY,
        message,
    )
}

fn allocate_penalty_grid(count: usize) -> Result<Vec<f64>, EstimationError> {
    let mut grid = Vec::new();
    grid.try_reserve_exact(count).map_err(|_| {
        refuse(
            antecedent_core::reason_code!("execution_resource_limit"),
            antecedent_core::reason_details::penalized_propensity::GRID_ALLOCATION,
            "could not allocate the declared penalty grid",
        )
    })?;
    Ok(grid)
}

/// Declared penalty tuning rule: a fixed grid and the inner folds that rank it.
///
/// Shared by the ridge and the lasso propensity (the name is the first penalty it served).
/// The grid is stored sorted ascending and deduplicated, so equal declarations have one
/// canonical form. Fields are private: every value passed [`Self::new`], so each penalty is
/// finite and positive and equality is total.
#[derive(Clone, Debug, PartialEq)]
pub struct RidgeTuning {
    lambdas: Vec<f64>,
    inner_folds: usize,
}

impl Eq for RidgeTuning {}

impl Default for RidgeTuning {
    fn default() -> Self {
        Self { lambdas: DEFAULT_RIDGE_GRID.to_vec(), inner_folds: DEFAULT_RIDGE_INNER_FOLDS }
    }
}

impl RidgeTuning {
    /// Declare a penalty grid and the number of inner cross-validation folds.
    ///
    /// # Errors
    ///
    /// A refusal with the `invalid_argument` reason code for an empty grid, a penalty that is
    /// not finite and positive, or fewer than two inner folds (the fold plan refuses more
    /// folds than the training rows hold), or an `execution_resource_limit` refusal if the
    /// declared grid cannot be allocated or exceeds the finite per-declaration
    /// configuration cap. This cap does not reserve a later execution budget.
    pub fn new(lambdas: &[f64], inner_folds: usize) -> Result<Self, EstimationError> {
        Self::check_context_free_grid_len(lambdas.len())?;
        if lambdas.is_empty() {
            return Err(invalid("penalty grid must hold at least one value"));
        }
        if let Some(bad) = lambdas.iter().find(|l| !l.is_finite() || **l <= 0.0) {
            return Err(invalid(&format!("penalty must be finite and > 0, got {bad}")));
        }
        if inner_folds < 2 {
            return Err(invalid(&format!(
                "penalty selection needs at least 2 inner folds, got {inner_folds}"
            )));
        }
        let mut sorted = allocate_penalty_grid(lambdas.len())?;
        sorted.extend_from_slice(lambdas);
        sorted.sort_unstable_by(f64::total_cmp);
        sorted.dedup_by(|a, b| a.total_cmp(b).is_eq());
        Ok(Self { lambdas: sorted, inner_folds })
    }

    /// Maximum number of input penalties in one bounded declaration.
    #[must_use]
    pub const fn context_free_max_grid_len() -> u64 {
        CONTEXT_FREE_GRID_POLICY_BYTES / CONTEXT_FREE_GRID_BYTES_PER_PENALTY
    }

    /// Check the configuration cap before copying or iterating caller input.
    ///
    /// # Errors
    /// Returns `execution_resource_limit` if the input exceeds the cap.
    pub fn check_context_free_grid_len(count: usize) -> Result<(), EstimationError> {
        let fits = u64::try_from(count)
            .ok()
            .and_then(|n| n.checked_mul(CONTEXT_FREE_GRID_BYTES_PER_PENALTY))
            .is_some_and(|bytes| bytes <= CONTEXT_FREE_GRID_POLICY_BYTES);
        if !fits {
            return Err(refuse(
                antecedent_core::reason_code!("execution_resource_limit"),
                antecedent_core::reason_details::penalized_propensity::GRID_ALLOCATION,
                "penalty grid exceeds the per-declaration configuration cap",
            ));
        }
        Ok(())
    }

    /// The default lasso tuning ([`DEFAULT_LASSO_GRID`], five inner folds).
    #[must_use]
    pub fn default_lasso() -> Self {
        Self { lambdas: DEFAULT_LASSO_GRID.to_vec(), inner_folds: DEFAULT_RIDGE_INNER_FOLDS }
    }

    /// The penalty grid, ascending.
    #[must_use]
    pub fn lambdas(&self) -> &[f64] {
        &self.lambdas
    }

    /// Inner cross-validation folds that rank the grid.
    #[must_use]
    pub const fn inner_folds(&self) -> usize {
        self.inner_folds
    }

    fn key(&self, label: &str) -> String {
        use std::fmt::Write;
        let mut key = format!("{label}.cv(k={},grid=", self.inner_folds);
        for (index, value) in self.lambdas.iter().enumerate() {
            if index != 0 {
                key.push(',');
            }
            write!(key, "{:016x}", value.to_bits()).expect("writing to String cannot fail");
        }
        key.push(')');
        key
    }

    fn write_identity(&self, stream: &mut CanonicalWriter) {
        stream.word(self.inner_folds as u64).real_set(&self.lambdas);
    }

    /// Human-readable grid for a calibration label (shortest round-trip spelling).
    fn label(&self, label: &str) -> String {
        use std::fmt::Write;
        let mut result = format!("{label}:k{}:g", self.inner_folds);
        for (index, value) in self.lambdas.iter().enumerate() {
            if index != 0 {
                result.push('|');
            }
            write!(result, "{value}").expect("writing to String cannot fail");
        }
        result
    }
}

/// Penalty on the binary propensity nuisance of a cross-fitted AIPW.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum PropensityPenalty {
    /// The unpenalized logistic MLE (the established route).
    #[default]
    None,
    /// Ridge logistic with a penalty chosen on each fold's training rows.
    RidgeLogistic(RidgeTuning),
    /// Lasso logistic: penalty and selected support both chosen on each fold's training
    /// rows. Cross-fitted only; a full-sample lasso is refused
    /// (`selection_inference_not_supported`) because selection on the evaluation rows is not
    /// excluded.
    Lasso(RidgeTuning),
}

/// Declared GLM-to-penalized nuisance fallback.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum NuisanceFallback {
    /// A failed nuisance fit is a refusal.
    #[default]
    None,
    /// Fall back to a flexible machine-learning learner (forest, boosting). Closed: that
    /// destination has no cross-fitted support or uncertainty support, so a failed fit is
    /// refused with the failure recorded (`nuisance_fallback_not_supported`).
    Ml,
    /// On a failed GLM propensity fit, run the whole cross-fitted route again with a
    /// ridge-logistic propensity of this tuning (same estimand, the destination's claim).
    RidgeLogistic(RidgeTuning),
    /// As [`Self::RidgeLogistic`] with a lasso-logistic propensity.
    Lasso(RidgeTuning),
}

impl NuisanceFallback {
    fn key(&self) -> Option<String> {
        match self {
            Self::None => None,
            Self::Ml => Some("ml".to_string()),
            Self::RidgeLogistic(tuning) => Some(tuning.key("ridge_logistic")),
            Self::Lasso(tuning) => Some(tuning.key("lasso")),
        }
    }
}

/// Canonical, fingerprintable configuration of the binary propensity nuisance.
///
/// `Eq` and `Hash` are consistent with [`Self::identity_digest`], the form a batch or
/// contract identity binds: two configurations share nuisance fits only if equal.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PropensityNuisance {
    penalty: PropensityPenalty,
    fallback: NuisanceFallback,
}

impl Hash for PropensityNuisance {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.identity_digest().hash(state);
    }
}

impl PropensityNuisance {
    /// Ridge-logistic propensity with the declared tuning rule.
    #[must_use]
    pub fn ridge_logistic(tuning: RidgeTuning) -> Self {
        Self { penalty: PropensityPenalty::RidgeLogistic(tuning), fallback: NuisanceFallback::None }
    }

    /// Lasso-logistic propensity with the default tuning ([`RidgeTuning::default_lasso`]).
    #[must_use]
    pub fn lasso() -> Self {
        Self::lasso_with(RidgeTuning::default_lasso())
    }

    /// Lasso-logistic propensity with the declared tuning rule.
    #[must_use]
    pub fn lasso_with(tuning: RidgeTuning) -> Self {
        Self { penalty: PropensityPenalty::Lasso(tuning), fallback: NuisanceFallback::None }
    }

    /// This configuration with a declared fallback policy.
    #[must_use]
    pub fn with_fallback(self, fallback: NuisanceFallback) -> Self {
        Self { fallback, ..self }
    }

    /// Declared penalty.
    #[must_use]
    pub const fn penalty(&self) -> &PropensityPenalty {
        &self.penalty
    }

    /// Declared fallback policy.
    #[must_use]
    pub const fn fallback(&self) -> &NuisanceFallback {
        &self.fallback
    }

    /// Whether this is the established unpenalized, no-fallback configuration.
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Whether a penalty is declared.
    #[must_use]
    pub const fn is_penalized(&self) -> bool {
        !matches!(self.penalty, PropensityPenalty::None)
    }

    /// Whether the declared penalty is the lasso.
    #[must_use]
    pub const fn is_lasso(&self) -> bool {
        matches!(self.penalty, PropensityPenalty::Lasso(_))
    }

    /// The fold-level fit this configuration runs, with its tuning.
    pub(crate) fn fold_penalty(&self) -> Option<(FoldPenalty, &RidgeTuning)> {
        match &self.penalty {
            PropensityPenalty::None => None,
            PropensityPenalty::RidgeLogistic(tuning) => Some((FoldPenalty::Ridge, tuning)),
            PropensityPenalty::Lasso(tuning) => Some((FoldPenalty::Lasso, tuning)),
        }
    }

    /// Refuse an incoherent declaration before any work is done.
    ///
    /// # Errors
    ///
    /// `invalid_argument` for a fallback declared beside a penalized primary: the fallback
    /// replaces a failed GLM fit, and a penalized primary is not one, so it could never run.
    pub fn validate_for_execution(&self) -> Result<(), EstimationError> {
        if self.is_penalized() && self.fallback != NuisanceFallback::None {
            return Err(refuse(
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::penalized_propensity::FALLBACK_WITH_PENALTY,
                "a nuisance fallback replaces a failed GLM propensity fit; a penalized \
                 propensity is declared as the primary route, so the fallback could never run",
            ));
        }
        Ok(())
    }

    /// The refusal of a lasso on a route that is not the cross-fitted untrimmed
    /// `AllObserved` mean ATE: a full-sample lasso selects on the rows it scores.
    #[must_use]
    pub fn lasso_not_cross_fitted() -> EstimationError {
        refuse(
            antecedent_core::reason_code!("selection_inference_not_supported"),
            antecedent_core::reason_details::penalized_propensity::SELECTION_NOT_SUPPORTED,
            "a lasso propensity is supported only inside the cross-fitted untrimmed AllObserved \
             mean ATE, where the support is selected on training rows only; a full-sample \
             lasso selects covariates on the rows it scores, so no interval is valid after \
             that selection",
        )
    }

    /// Record a failed nuisance fit of a full-sample route (trimmed, ATT/ATC, predicate) under
    /// a declared fallback. A fallback runs only on the cross-fitted untrimmed `AllObserved`
    /// mean ATE route (see [`Self::resolve_failed_fit`]), so here the failure is the result
    /// and nothing is silently substituted. Any other declaration (or a non-fit failure)
    /// passes `error` through unchanged.
    #[must_use]
    pub fn record_failed_fit(&self, error: EstimationError) -> EstimationError {
        if self.fallback != NuisanceFallback::None && matches!(error, EstimationError::Stats(_)) {
            let tail = if self.fallback == NuisanceFallback::Ml {
                "the declared ML fallback has no support or uncertainty support for this estimand"
            } else {
                "the declared fallback runs only on the cross-fitted untrimmed AllObserved mean \
                 ATE, and this route refits full-sample nuisances"
            };
            return Self::refuse_fallback(&error, tail);
        }
        error
    }

    fn refuse_fallback(error: &EstimationError, tail: &str) -> EstimationError {
        // The failed primary fit's own record (stage, reason, iterations, rank, ...) rides on
        // the refusal; whatever that fit did not measure stays absent.
        let fields = error.refusal_fields().map(std::borrow::Cow::into_owned);
        EstimationError::refused_detail_with_fields(
            antecedent_core::reason_code!("nuisance_fallback_not_supported"),
            antecedent_core::reason_details::penalized_propensity::FALLBACK_NOT_SUPPORTED,
            format!(
                "the primary nuisance fit failed ({error}); {tail}, so the failed fit is \
                 reported and no fallback result is produced"
            ),
            fields.unwrap_or_default(),
        )
    }

    /// The configuration a cross-fitted score table is rebuilt with after its GLM propensity
    /// fit failed with `error`: the declared penalized destination.
    ///
    /// # Errors
    ///
    /// `error` unchanged when no fallback is declared (or the primary is not a GLM fit), and
    /// `nuisance_fallback_not_supported` for the machine-learning destination, which has no
    /// cross-fitted support; both leave the failed fit on the result.
    pub(crate) fn resolve_failed_fit(
        &self,
        error: EstimationError,
    ) -> Result<Self, EstimationError> {
        if let Some(destination) = self.fallback_destination() {
            return Ok(destination);
        }
        if self.is_penalized() {
            return Err(error);
        }
        match &self.fallback {
            NuisanceFallback::Ml => Err(Self::refuse_fallback(
                &error,
                "the declared ML fallback has no support or uncertainty support for this \
                 estimand",
            )),
            _ => Err(error),
        }
    }

    /// The penalized configuration a declared ridge or lasso fallback runs when the GLM fit
    /// fails; `None` without one (and for a penalized primary, which has no GLM fit to fail).
    #[must_use]
    pub(crate) fn fallback_destination(&self) -> Option<Self> {
        if self.is_penalized() {
            return None;
        }
        match &self.fallback {
            NuisanceFallback::RidgeLogistic(tuning) => Some(Self::ridge_logistic(tuning.clone())),
            NuisanceFallback::Lasso(tuning) => Some(Self::lasso_with(tuning.clone())),
            NuisanceFallback::None | NuisanceFallback::Ml => None,
        }
    }

    /// Domain-separated digest of the penalty and fallback: a versioned tag, a variant word
    /// for each, then the tuning (inner folds and the penalty grid as `f64` bit patterns).
    /// This is the form a batch, contract or recalculation identity binds.
    #[must_use]
    pub fn identity_digest(&self) -> [u8; 32] {
        let mut stream = CanonicalWriter::new("antecedent.propensity_nuisance.v2");
        match &self.penalty {
            PropensityPenalty::None => {
                stream.word(0);
            }
            PropensityPenalty::RidgeLogistic(tuning) => {
                stream.word(1);
                tuning.write_identity(&mut stream);
            }
            PropensityPenalty::Lasso(tuning) => {
                stream.word(2);
                tuning.write_identity(&mut stream);
            }
        }
        match &self.fallback {
            NuisanceFallback::None => {
                stream.word(0);
            }
            NuisanceFallback::Ml => {
                stream.word(1);
            }
            NuisanceFallback::RidgeLogistic(tuning) => {
                stream.word(2);
                tuning.write_identity(&mut stream);
            }
            NuisanceFallback::Lasso(tuning) => {
                stream.word(3);
                tuning.write_identity(&mut stream);
            }
        }
        stream.finish()
    }

    /// Human-readable canonical key, stable across runs (penalties as `f64` bit patterns).
    #[must_use]
    pub fn canonical_key(&self) -> String {
        let mut key = match &self.penalty {
            PropensityPenalty::None => "glm".to_string(),
            PropensityPenalty::RidgeLogistic(tuning) => tuning.key("ridge_logistic"),
            PropensityPenalty::Lasso(tuning) => tuning.key("lasso"),
        };
        if let Some(fallback) = self.fallback.key() {
            key.push_str(";fallback=");
            key.push_str(&fallback);
        }
        key
    }

    /// The suffix a calibration key's functional label carries for this configuration, so an
    /// interval measured under one nuisance never binds to another; `None` for the default.
    #[must_use]
    pub fn calibration_label(&self) -> Option<String> {
        let mut label = match &self.penalty {
            PropensityPenalty::None => String::new(),
            PropensityPenalty::RidgeLogistic(tuning) => tuning.label("ridge_logistic"),
            PropensityPenalty::Lasso(tuning) => tuning.label("lasso"),
        };
        let fallback = match &self.fallback {
            NuisanceFallback::None => None,
            NuisanceFallback::Ml => Some("glm_fallback_ml".to_string()),
            NuisanceFallback::RidgeLogistic(tuning) => {
                Some(format!("glm_fallback_{}", tuning.label("ridge_logistic")))
            }
            NuisanceFallback::Lasso(tuning) => {
                Some(format!("glm_fallback_{}", tuning.label("lasso")))
            }
        };
        if let Some(fallback) = fallback {
            label = fallback;
        }
        (!label.is_empty()).then(|| format!("propensity={label}"))
    }

    /// The `nuisance_provenance` suffix a score table carries for this configuration and
    /// the penalties it selected per fold; empty for an unpenalized configuration.
    pub(crate) fn provenance_suffix(&self, selections: &[RidgeFoldSelection]) -> String {
        self.provenance_suffix_with(selections, &[])
    }

    /// [`Self::provenance_suffix`] naming a lasso's selected support after `adjustment`
    /// (design column `j >= 1` is `adjustment[j - 1]`).
    pub(crate) fn provenance_suffix_with(
        &self,
        selections: &[RidgeFoldSelection],
        adjustment: &[VariableId],
    ) -> String {
        if !self.is_penalized() {
            return String::new();
        }
        let mut suffix = format!(";propensity={}", self.canonical_key());
        if !selections.is_empty() {
            let chosen: Vec<String> =
                selections.iter().map(|s| format!("{:016x}", s.lambda.to_bits())).collect();
            suffix.push_str(";selected_lambda=");
            suffix.push_str(&chosen.join(","));
        }
        let supports: Vec<String> = fold_supports(selections, adjustment)
            .iter()
            .map(|s| format!("{}:{}", s.fold, s.names.join("+")))
            .collect();
        if !supports.is_empty() {
            suffix.push_str(";selected_support=");
            suffix.push_str(&supports.join("|"));
        }
        suffix
    }
}

/// The `nuisance_provenance` suffix of a table rebuilt after a failed GLM fit: the failure's
/// class and fold and the declared configuration (which names the fallback destination).
pub(crate) fn fallback_provenance(declared: &PropensityNuisance, failure: &FailedFit) -> String {
    format!(
        ";nuisance_fallback=glm_failed:{}@fold{};declared={}",
        failure.reason,
        failure.fold,
        declared.canonical_key()
    )
}

/// Covariates each lasso fold kept, named after `adjustment`; empty for ridge selections.
pub(crate) fn fold_supports(
    selections: &[RidgeFoldSelection],
    adjustment: &[VariableId],
) -> Vec<FoldSupport> {
    selections
        .iter()
        .filter_map(|s| {
            let columns = s.support.clone()?;
            let names = columns
                .iter()
                .map(|&j| {
                    j.checked_sub(1)
                        .and_then(|k| adjustment.get(k))
                        .map_or_else(|| format!("x{j}"), ToString::to_string)
                })
                .collect();
            Some(FoldSupport { fold: s.fold, columns, names })
        })
        .collect()
}

/// Whether a score table's provenance marks a score table whose interval is not supported:
/// whole-cluster (cluster-DML) cross-fitting, learner-supplied joint-cell nuisances, or a
/// factorized joint-cell family.
///
/// Such a table is a point-and-score artifact unless a separate dependence receipt
/// supports its covariance and interval. The cluster-DML route supplies that receipt;
/// factorized joint cells do not. Ridge- and lasso-penalized propensity tables are not
/// withheld: their intervals are the routes of `docs/guides/penalized-aipw.md`.
#[must_use]
pub fn provenance_withholds_interval(provenance: &str) -> bool {
    crate::cluster_dml_aipw::provenance_marks_cluster_units(provenance)
        || crate::joint_cell_factorized::provenance_marks_learned(provenance)
        || crate::joint_cell_factorized::provenance_marks_joint_cells(provenance)
}

/// Whether a score table's provenance marks a penalized (ridge or lasso) propensity.
#[must_use]
pub fn provenance_marks_penalized(provenance: &str) -> bool {
    provenance.contains(RIDGE_PROVENANCE_TAG) || provenance.contains(LASSO_PROVENANCE_TAG)
}

/// Which penalized fit a cross-fit fold runs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FoldPenalty {
    /// Ridge logistic.
    Ridge,
    /// Lasso logistic.
    Lasso,
}

impl FoldPenalty {
    fn factory(self, lambda: f64) -> Result<Box<dyn LearnerFactory>, LearnError> {
        Ok(match self {
            Self::Ridge => Box::new(RidgeLogisticLearner::new(lambda)?),
            Self::Lasso => Box::new(LassoLogisticLearner::new(lambda)?),
        })
    }

    const fn spec_name(self) -> &'static str {
        match self {
            Self::Ridge => "logistic",
            Self::Lasso => "lasso_logistic",
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Ridge => "ridge-logistic",
            Self::Lasso => "lasso-logistic",
        }
    }
}

/// Penalty chosen on one cross-fit fold's training rows.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RidgeFoldSelection {
    /// Outer fold the penalty was chosen for.
    pub(crate) fold: usize,
    /// Selected penalty.
    pub(crate) lambda: f64,
    /// Inner cross-validated mean log loss of the selected penalty.
    pub(crate) inner_logloss: f64,
    /// Fitted learner identity of the final training-fold model.
    pub(crate) provenance: LearnerProvenance,
    /// Design columns (`>= 1`) with a nonzero coefficient: the selected support of a lasso
    /// fold; `None` for a ridge fold, which selects nothing.
    pub(crate) support: Option<Vec<usize>>,
}

/// One outer fold's training and evaluation rows for a penalized propensity fit.
pub(crate) struct RidgeFoldInput<'a> {
    /// Column-major `[1 | Z...]` training design.
    pub(crate) design_train: &'a [f64],
    /// Training rows.
    pub(crate) n_train: usize,
    /// Column-major `[1 | Z...]` evaluation design.
    pub(crate) design_valid: &'a [f64],
    /// Evaluation rows.
    pub(crate) n_valid: usize,
    /// Design width.
    pub(crate) ncols: usize,
    /// Training treatment, 0/1.
    pub(crate) t_train: &'a [f64],
    /// Unit (original row) identity of each training row.
    pub(crate) units: &'a [antecedent_data::GlobalId],
    /// Outer fold index.
    pub(crate) fold: usize,
    /// Seed of the fold plan the outer folds were drawn from.
    pub(crate) seed: u64,
    /// Sampling weight of each training row (mean one over the analysed rows), or `None`.
    /// With weights the penalty is chosen by the weighted inner cross-validated log loss, the
    /// columns are standardized by weighted training moments, and every fit is the
    /// prior-weighted penalized likelihood.
    pub(crate) weights: Option<&'a [f64]>,
}

/// Standardize every non-intercept column by the training rows' mean and standard
/// deviation, applying the training statistics to the evaluation rows.
fn standardize(input: &RidgeFoldInput<'_>) -> (Vec<f64>, Vec<f64>) {
    let (n_train, n_valid) = (input.n_train, input.n_valid);
    let mut train = input.design_train.to_vec();
    let mut valid = input.design_valid.to_vec();
    for c in 1..input.ncols {
        let col = &input.design_train[c * n_train..(c + 1) * n_train];
        let share = |i: usize| input.weights.map_or(1.0, |w| w[i]);
        let mass: f64 = (0..n_train).map(share).sum();
        let mean = col.iter().enumerate().map(|(i, v)| share(i) * v).sum::<f64>() / mass;
        let var =
            col.iter().enumerate().map(|(i, v)| share(i) * (v - mean) * (v - mean)).sum::<f64>()
                / mass;
        let sd = var.sqrt();
        let scale = if sd > 1e-12 * mean.abs().max(1.0) { 1.0 / sd } else { 0.0 };
        for v in &mut train[c * n_train..(c + 1) * n_train] {
            *v = (*v - mean) * scale;
        }
        for v in &mut valid[c * n_valid..(c + 1) * n_valid] {
            *v = (*v - mean) * scale;
        }
    }
    (train, valid)
}

/// Weighted mean log loss `Σ m_i (−y_i ln p_i − (1 − y_i) ln(1 − p_i)) / Σ m_i` of out-of-fold
/// probabilities, the criterion that selects a penalty on a sampling-weighted population.
fn weighted_logloss(y: &[f64], probability: &[f64], weights: &[f64]) -> f64 {
    const FLOOR: f64 = 1e-12;
    let mass: f64 = weights.iter().sum();
    let total: f64 = y
        .iter()
        .zip(probability)
        .zip(weights)
        .map(|((&t, &p), &m)| {
            let p = p.clamp(FLOOR, 1.0 - FLOOR);
            -m * (t * p.ln() + (1.0 - t) * (1.0 - p).ln())
        })
        .sum();
    total / mass
}

/// Design columns (`>= 1`) a fitted lasso kept: the nonzero non-intercept coefficients.
fn selected_columns(model: &dyn FittedPredictor) -> Result<Vec<usize>, EstimationError> {
    match model.portable().map_err(learn_err)?.model {
        PredictionMap::Linear { coefficients, .. } => Ok(coefficients
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, b)| **b != 0.0)
            .map(|(j, _)| j)
            .collect()),
        PredictionMap::Trees { .. } => Err(EstimationError::stats_msg(
            "lasso-logistic propensity exported a non-linear prediction map".to_string(),
        )),
    }
}

/// Fit the ridge-logistic propensity of one outer fold and predict its evaluation rows
/// (see [`fit_penalized_fold`]).
///
/// # Errors
///
/// As [`fit_penalized_fold`].
pub(crate) fn fit_ridge_fold(
    tuning: &RidgeTuning,
    input: &RidgeFoldInput<'_>,
    ctx: &ExecutionContext,
) -> Result<(Vec<f64>, RidgeFoldSelection), EstimationError> {
    fit_penalized_fold(FoldPenalty::Ridge, tuning, input, ctx)
}

/// Fit the penalized logistic propensity of one outer fold and predict its evaluation rows.
///
/// The penalty is the grid value with the smallest inner cross-validated log loss over the
/// training rows (ties go to the larger penalty); a grid value whose inner fit fails is not a
/// candidate. The inner folds are a seeded, arm-stratified, unit-level plan, so the selection
/// (and, for the lasso, the selected support) is a function of the training rows, the seed,
/// and the grid alone.
///
/// # Errors
///
/// A design without a leading intercept, an inner fold plan the training units cannot
/// support, cancellation (`cancelled_no_claim`), or no grid value with a usable fit (the
/// failure of the last candidate is recorded in the message).
pub(crate) fn fit_penalized_fold(
    penalty: FoldPenalty,
    tuning: &RidgeTuning,
    input: &RidgeFoldInput<'_>,
    ctx: &ExecutionContext,
) -> Result<(Vec<f64>, RidgeFoldSelection), EstimationError> {
    if !intercept_is_constant(input.design_train, input.n_train) {
        return Err(EstimationError::data_msg(format!(
            "{} propensity requires the leading intercept column",
            penalty.label()
        )));
    }
    let (train, valid) = standardize(input);
    let train_view =
        DesignView::from_column_major(&train, input.n_train, input.ncols).map_err(learn_err)?;
    let valid_view =
        DesignView::from_column_major(&valid, input.n_valid, input.ncols).map_err(learn_err)?;
    let target = TargetView::new(input.t_train);

    let arms: Vec<u32> =
        input.t_train.iter().map(|&t| u32::from(TreatmentArm::is_treated_indicator(t))).collect();
    let plan = derive_fold_ids(
        arms.len(),
        tuning.inner_folds,
        FoldSource::Stratified {
            strata: &arms,
            units: input.units,
            seed: mix64(input.seed ^ INNER_PLAN_TAG.wrapping_add(input.fold as u64)),
        },
        &SHARED_FOLD_ID_ERRORS,
    )?;
    let inner: Vec<u16> = plan.iter().map(|&f| u16::try_from(f).unwrap_or(u16::MAX)).collect();

    let mut best: Option<(f64, f64, Box<dyn FittedPredictor>)> = None;
    let mut failed = 0usize;
    let mut last_failure = String::new();
    for &lambda in tuning.lambdas() {
        if ctx.cancellation.is_cancelled() {
            return Err(refuse(
                antecedent_core::reason_code!("cancelled_no_claim"),
                antecedent_core::reason_details::penalized_propensity::CANCELLED,
                &format!(
                    "{} penalty selection was cancelled; no estimate is reported",
                    penalty.label()
                ),
            ));
        }
        let factory = penalty.factory(lambda).map_err(learn_err)?;
        let inner_loss = cross_fit_with_folds_weighted(
            factory.as_ref(),
            train_view,
            target,
            input.weights,
            inner.clone(),
            ctx,
            None,
        )
        .map_err(|error| error.to_string())
        .and_then(|oof| {
            let loss = match input.weights {
                Some(weights) => weighted_logloss(input.t_train, &oof.predictions, weights),
                None => oof.validation.logloss.unwrap_or(f64::NAN),
            };
            if loss.is_finite() { Ok(loss) } else { Err("non-finite inner log loss".to_string()) }
        });
        match inner_loss {
            // A penalty is a candidate only if its fit on all training rows is usable too: the
            // inner folds fit fewer rows, so a penalty can pass inside and still saturate here.
            Ok(loss) if best.as_ref().is_none_or(|(_, b, _)| loss <= *b) => {
                match factory.fit(train_view, target, input.weights, ctx) {
                    Ok(model) => best = Some((lambda, loss, model)),
                    Err(error) => {
                        failed += 1;
                        last_failure = error.to_string();
                    }
                }
            }
            Ok(_) => {}
            Err(failure) => {
                failed += 1;
                last_failure = failure;
            }
        }
    }
    let Some((lambda, inner_logloss, model)) = best else {
        return Err(EstimationError::stats_msg(format!(
            "{} propensity: none of the {failed} penalties in the grid produced a \
             usable inner cross-validated fit on fold {} (last failure: {last_failure})",
            penalty.label(),
            input.fold
        )));
    };
    let mut predictions = vec![0.0; input.n_valid];
    model.predict(valid_view, &mut predictions, ctx).map_err(learn_err)?;
    let support = match penalty {
        FoldPenalty::Ridge => None,
        FoldPenalty::Lasso => Some(selected_columns(model.as_ref())?),
    };
    // The learner reports the family; the chosen penalty is part of the fitted identity,
    // spelled like `LearnerSpec::name` (`logistic:<bits of lambda>`).
    let mut provenance = model.provenance();
    provenance.spec = format!("{}:{}", penalty.spec_name(), lambda.to_bits());
    let selection =
        RidgeFoldSelection { fold: input.fold, lambda, inner_logloss, provenance, support };
    Ok((predictions, selection))
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;

    use antecedent_stats::{FaerBackend, GlmOptions, PropensityWorkspace, fit_propensity};

    use super::*;
    use crate::splitmix::splitmix64_unit;

    fn hash_of(nuisance: &PropensityNuisance) -> u64 {
        let mut hasher = DefaultHasher::new();
        nuisance.hash(&mut hasher);
        hasher.finish()
    }

    #[test]
    fn tuning_validates_and_canonicalizes_the_declared_grid() {
        let tuning = RidgeTuning::new(&[10.0, 0.5, 10.0, 2.0], 4).unwrap();
        assert_eq!(tuning.lambdas(), &[0.5, 2.0, 10.0]);
        assert_eq!(tuning.inner_folds(), 4);
        for bad in [
            RidgeTuning::new(&[], 5),
            RidgeTuning::new(&[0.0], 5),
            RidgeTuning::new(&[-1.0], 5),
            RidgeTuning::new(&[f64::NAN], 5),
            RidgeTuning::new(&[f64::INFINITY], 5),
            RidgeTuning::new(&[1.0], 1),
        ] {
            let error = bad.unwrap_err();
            assert!(error.to_string().contains("invalid_argument"), "{error}");
        }
    }

    #[test]
    fn grid_allocation_and_configuration_cap_are_resource_limits_and_large_grids_stay_canonical() {
        // A 128-value grid is accepted and canonically ordered.
        let values = (1_u32..=128).rev().map(f64::from).collect::<Vec<_>>();
        let tuning = RidgeTuning::new(&values, 3).unwrap();
        assert_eq!(tuning.lambdas(), &(1_u32..=128).map(f64::from).collect::<Vec<_>>());
        // Allocation is fallible.
        let error = allocate_penalty_grid(usize::MAX).unwrap_err();
        assert_eq!(error.reason_code(), Some("execution_resource_limit"));
        // The configuration cap precedes input validation and copying.
        let max = usize::try_from(RidgeTuning::context_free_max_grid_len()).unwrap();
        assert!(max > values.len(), "the cap admits the canonical grid above");
        assert!(RidgeTuning::check_context_free_grid_len(max).is_ok());
        assert!(RidgeTuning::check_context_free_grid_len(max + 1).is_err());
        let oversized = vec![f64::NAN; max + 1];
        assert_eq!(
            RidgeTuning::new(&oversized, 3).unwrap_err().reason_code(),
            Some("execution_resource_limit")
        );
    }

    #[test]
    fn streamed_grid_text_preserves_canonical_format() {
        let tuning = RidgeTuning::new(&[10.0, 0.1, 10.0], 3).unwrap();
        assert_eq!(
            tuning.key("ridge_logistic"),
            "ridge_logistic.cv(k=3,grid=3fb999999999999a,4024000000000000)"
        );
        assert_eq!(tuning.label("ridge"), "ridge:k3:g0.1|10");
    }

    #[test]
    fn identity_digests_are_pinned_golden_vectors() {
        let ridge = PropensityNuisance::ridge_logistic(RidgeTuning::new(&[1.0, 10.0], 5).unwrap());
        assert_eq!(
            antecedent_core::to_hex(&ridge.identity_digest()),
            "44ead11b62beaee2eecdd1107c556b88a1a7e2e04bcaf228e0fb22e051af7169"
        );
        let lasso_fallback = PropensityNuisance::default()
            .with_fallback(NuisanceFallback::Lasso(RidgeTuning::default_lasso()));
        assert_eq!(
            antecedent_core::to_hex(&lasso_fallback.identity_digest()),
            "ef549f5b8f9ba7d6e9f38c50c9adb9b490b1875945dbe44849f1ca4ecf65a62b"
        );
        assert_ne!(ridge.identity_digest(), PropensityNuisance::default().identity_digest());
    }

    #[test]
    fn canonical_identity_separates_every_declared_choice() {
        let base = PropensityNuisance::ridge_logistic(RidgeTuning::new(&[1.0, 10.0], 5).unwrap());
        let same = PropensityNuisance::ridge_logistic(RidgeTuning::new(&[10.0, 1.0], 5).unwrap());
        assert_eq!(base, same);
        assert_eq!(hash_of(&base), hash_of(&same));
        assert_eq!(base.identity_digest(), same.identity_digest());
        let others = [
            PropensityNuisance::default(),
            PropensityNuisance::lasso(),
            PropensityNuisance::ridge_logistic(RidgeTuning::new(&[1.0, 10.0], 4).unwrap()),
            PropensityNuisance::ridge_logistic(RidgeTuning::new(&[1.0, 10.5], 5).unwrap()),
            PropensityNuisance::ridge_logistic(RidgeTuning::new(&[1.0], 5).unwrap()),
            base.clone().with_fallback(NuisanceFallback::Ml),
        ];
        for other in &others {
            assert_ne!(&base, other);
            assert_ne!(base.identity_digest(), other.identity_digest());
            assert_ne!(base.canonical_key(), other.canonical_key());
        }
        assert!(PropensityNuisance::default().is_default());
        assert_eq!(PropensityNuisance::default().canonical_key(), "glm");
        assert!(!base.is_default() && base.is_penalized());
    }

    #[test]
    fn lasso_is_supported_inside_the_cross_fit_and_refused_outside_it() {
        assert!(PropensityNuisance::lasso().validate_for_execution().is_ok());
        assert!(PropensityNuisance::default().validate_for_execution().is_ok());
        assert!(
            PropensityNuisance::ridge_logistic(RidgeTuning::default())
                .validate_for_execution()
                .is_ok()
        );
        let error = PropensityNuisance::lasso_not_cross_fitted();
        assert!(error.to_string().contains("selection_inference_not_supported"), "{error}");
        assert!(
            PropensityNuisance::lasso().is_lasso() && !PropensityNuisance::default().is_lasso()
        );
        // A fallback beside a penalized primary could never run: refused, not ignored.
        for penalized in [
            PropensityNuisance::lasso(),
            PropensityNuisance::ridge_logistic(RidgeTuning::default()),
        ] {
            let error = penalized.with_fallback(NuisanceFallback::Ml).validate_for_execution();
            assert!(error.unwrap_err().to_string().contains("invalid_argument"));
        }
        assert!(
            PropensityNuisance::default()
                .with_fallback(NuisanceFallback::RidgeLogistic(RidgeTuning::default()))
                .validate_for_execution()
                .is_ok()
        );
    }

    #[test]
    fn a_failed_glm_fit_resolves_to_the_declared_penalized_destination_or_stays_a_refusal() {
        let failure = || EstimationError::stats_msg("separated".to_string());
        let ridge = RidgeTuning::new(&[1.0, 10.0], 3).unwrap();
        let declared = PropensityNuisance::default()
            .with_fallback(NuisanceFallback::RidgeLogistic(ridge.clone()));
        assert_eq!(
            declared.resolve_failed_fit(failure()).unwrap(),
            PropensityNuisance::ridge_logistic(ridge.clone())
        );
        let lasso = PropensityNuisance::default()
            .with_fallback(NuisanceFallback::Lasso(RidgeTuning::default_lasso()));
        assert!(lasso.resolve_failed_fit(failure()).unwrap().is_lasso());
        let error = PropensityNuisance::default()
            .with_fallback(NuisanceFallback::Ml)
            .resolve_failed_fit(failure())
            .unwrap_err();
        let text = error.to_string();
        assert!(text.contains("nuisance_fallback_not_supported"), "{text}");
        assert!(text.contains("primary nuisance fit failed"), "{text}");
        // No fallback declared: the original failure is the result.
        let plain = PropensityNuisance::default().resolve_failed_fit(failure()).unwrap_err();
        assert_eq!(plain.to_string(), failure().to_string());
        // The destination and the declaration are distinct identities.
        assert_ne!(
            declared.canonical_key(),
            PropensityNuisance::ridge_logistic(ridge).canonical_key()
        );
        assert!(declared.canonical_key().contains(";fallback=ridge_logistic.cv("));
    }

    #[test]
    fn the_calibration_label_separates_every_nuisance_a_coverage_record_could_describe() {
        assert_eq!(PropensityNuisance::default().calibration_label(), None);
        let labels: Vec<Option<String>> = [
            PropensityNuisance::ridge_logistic(RidgeTuning::default()),
            PropensityNuisance::ridge_logistic(RidgeTuning::new(&[1.0], 5).unwrap()),
            PropensityNuisance::lasso(),
            PropensityNuisance::default()
                .with_fallback(NuisanceFallback::RidgeLogistic(RidgeTuning::default())),
            PropensityNuisance::default().with_fallback(NuisanceFallback::Ml),
        ]
        .iter()
        .map(PropensityNuisance::calibration_label)
        .collect();
        for (i, a) in labels.iter().enumerate() {
            assert!(a.as_deref().is_some_and(|l| l.starts_with("propensity=")), "{a:?}");
            for b in &labels[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    #[test]
    fn provenance_marks_penalized_tables_and_records_the_selected_penalties_and_support() {
        let ridge = PropensityNuisance::ridge_logistic(RidgeTuning::default());
        let selection = |fold, lambda| RidgeFoldSelection {
            fold,
            lambda,
            inner_logloss: 0.5,
            provenance: LearnerProvenance {
                spec: "logistic".into(),
                implementation: "faer_ridge".into(),
                version: "0".into(),
            },
            support: None,
        };
        let suffix = ridge.provenance_suffix(&[selection(0, 1.0), selection(1, 10.0)]);
        // A penalized table is marked, and is not an interval-withheld artifact.
        assert!(provenance_marks_penalized(&format!("aipw.crossfit.v1{suffix}")));
        assert!(!provenance_withholds_interval(&format!("aipw.crossfit.v1{suffix}")));
        assert!(suffix.contains(&format!(
            "{:016x},{:016x}",
            1.0_f64.to_bits(),
            10.0_f64.to_bits()
        )));
        assert_eq!(PropensityNuisance::default().provenance_suffix(&[]), "");
        let fallback_only = PropensityNuisance::default().with_fallback(NuisanceFallback::Ml);
        assert_eq!(fallback_only.provenance_suffix(&[]), "");
        assert!(!provenance_marks_penalized("aipw.crossfit.v1;batch.shared_design"));
        assert!(!provenance_withholds_interval("aipw.crossfit.v1;batch.shared_design"));
        // A lasso table names the covariates each fold kept, after the adjustment set.
        let lasso = PropensityNuisance::lasso();
        let kept = |fold, columns: Vec<usize>| RidgeFoldSelection {
            support: Some(columns),
            ..selection(fold, 5.0)
        };
        let adjustment = [VariableId::from_raw(7), VariableId::from_raw(9)];
        let suffix =
            lasso.provenance_suffix_with(&[kept(0, vec![2]), kept(1, vec![])], &adjustment);
        assert!(suffix.starts_with(";propensity=lasso.cv("), "{suffix}");
        assert!(suffix.contains(";selected_support=0:V9|1:"), "{suffix}");
        assert!(provenance_marks_penalized(&suffix));
        let supports = fold_supports(&[kept(0, vec![1, 2])], &adjustment);
        assert_eq!(supports[0].names, vec!["V7".to_string(), "V9".to_string()]);
        // Out of range columns fall back to a positional name rather than panicking.
        assert_eq!(
            fold_supports(&[kept(0, vec![5])], &adjustment)[0].names,
            vec!["x5".to_string()]
        );
    }

    /// Independent standardization: the training mean/sd are applied to the evaluation rows,
    /// a constant column is zeroed, and the intercept is untouched.
    #[test]
    fn standardization_uses_training_statistics_only() {
        let train = [1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 6.0, 8.0, 3.0, 3.0, 3.0, 3.0];
        let valid = [1.0, 1.0, 100.0, -3.0, 5.0, 7.0];
        let units = [0u64, 1, 2, 3].map(antecedent_data::GlobalId::new);
        let t = [0.0, 1.0, 0.0, 1.0];
        let input = RidgeFoldInput {
            design_train: &train,
            n_train: 4,
            design_valid: &valid,
            n_valid: 2,
            ncols: 3,
            t_train: &t,
            units: &units,
            fold: 0,
            seed: 1,
            weights: None,
        };
        let (zt, zv) = standardize(&input);
        let sd = 5.0_f64.sqrt();
        assert_eq!(&zt[..4], &[1.0; 4]);
        for (got, raw) in zt[4..8].iter().zip([2.0, 4.0, 6.0, 8.0]) {
            assert!((got - (raw - 5.0) / sd).abs() < 1e-12);
        }
        assert_eq!(&zt[8..], &[0.0; 4]);
        assert_eq!(&zv[..2], &[1.0, 1.0]);
        assert!((zv[2] - (100.0 - 5.0) / sd).abs() < 1e-12);
        assert!((zv[3] - (-3.0 - 5.0) / sd).abs() < 1e-12);
        assert_eq!(&zv[4..], &[0.0, 0.0]);
    }
    /// `[1 | a | b | a]` for 80 training and 20 evaluation rows, with a treatment that
    /// depends on `a` and `b`: the last column duplicates the second.
    struct Duplicated {
        train: Vec<f64>,
        valid: Vec<f64>,
        t: Vec<f64>,
        units: Vec<antecedent_data::GlobalId>,
    }

    fn duplicated() -> Duplicated {
        let (n, nv) = (80usize, 20usize);
        let mut state = 17u64;
        let mut cols = [vec![1.0; n + nv], vec![0.0; n + nv], vec![0.0; n + nv]];
        let mut t = vec![0.0; n + nv];
        for (i, slot) in t.iter_mut().enumerate() {
            let a = splitmix64_unit(&mut state) - 0.5;
            let b = splitmix64_unit(&mut state) - 0.5;
            cols[1][i] = a;
            cols[2][i] = b;
            let p = antecedent_kernels::sigmoid(2.0 * a - b);
            *slot = f64::from(u8::from(splitmix64_unit(&mut state) < p));
        }
        let design = |rows: std::ops::Range<usize>| -> Vec<f64> {
            [&cols[0], &cols[1], &cols[2], &cols[1]]
                .iter()
                .flat_map(|c| c[rows.clone()].iter().copied())
                .collect()
        };
        Duplicated {
            train: design(0..n),
            valid: design(n..n + nv),
            t: t[..n].to_vec(),
            units: (0..80).map(antecedent_data::GlobalId::new).collect(),
        }
    }

    /// An exact duplicate column is a rank deficiency: the unpenalized logistic refuses it,
    /// the penalized fit does not (the standardized duplicates share one penalty), and the
    /// penalty it selects comes from the declared grid.
    #[test]
    fn a_duplicated_column_defeats_the_unpenalized_fit_but_not_the_ridge_fit() {
        let d = duplicated();
        let unpenalized = fit_propensity(
            &d.train,
            80,
            4,
            &d.t,
            &FaerBackend,
            &mut PropensityWorkspace::default(),
            &GlmOptions::default(),
        );
        assert!(unpenalized.is_err(), "rank-deficient design must refuse the plain logistic");
        let tuning = RidgeTuning::new(&[0.1, 1.0, 10.0], 4).unwrap();
        let input = RidgeFoldInput {
            design_train: &d.train,
            n_train: 80,
            design_valid: &d.valid,
            n_valid: 20,
            ncols: 4,
            t_train: &d.t,
            units: &d.units,
            fold: 0,
            seed: 5,
            weights: None,
        };
        let (predicted, selection) =
            fit_ridge_fold(&tuning, &input, &ExecutionContext::for_tests(5)).unwrap();
        assert_eq!(predicted.len(), 20);
        assert!(predicted.iter().all(|p| *p > 0.0 && *p < 1.0));
        assert!(tuning.lambdas().contains(&selection.lambda));
        assert_eq!(selection.provenance.spec, format!("logistic:{}", selection.lambda.to_bits()));
        // The same inputs replay bit for bit.
        let (again, same) =
            fit_ridge_fold(&tuning, &input, &ExecutionContext::for_tests(5)).unwrap();
        assert_eq!(
            again.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
            predicted.iter().map(|p| p.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(same, selection);
    }

    #[test]
    fn equivalent_penalty_sets_replay_selection_and_changed_grids_bind_identity() {
        let declarations: &[(&[f64], usize)] = &[
            (&[0.1, 1.0, 10.0], 4),
            (&[10.0, 0.1, 1.0, 0.1], 4),
            (&[0.1, 1.0], 4),
            (&[0.1, 1.0, 10.0], 3),
        ];
        let mut keys = Vec::new();
        let mut identities = Vec::new();
        let full = &[0.1_f64, 1.0, 10.0][..];
        for ((values, folds), expected) in declarations.iter().zip([full, full, &full[..2], full]) {
            let tuning = RidgeTuning::new(values, *folds).unwrap();
            assert_eq!(tuning.lambdas(), expected);
            keys.push((expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), *folds));
            identities.push(PropensityNuisance::ridge_logistic(tuning).identity_digest());
        }
        for (i, key) in keys.iter().enumerate() {
            for (j, other) in keys.iter().enumerate() {
                assert_eq!(
                    key == other,
                    identities[i] == identities[j],
                    "ridge_grid_fold_identity"
                );
            }
        }
        let d = duplicated();
        let input = RidgeFoldInput {
            design_train: &d.train,
            n_train: 80,
            design_valid: &d.valid,
            n_valid: 20,
            ncols: 4,
            t_train: &d.t,
            units: &d.units,
            fold: 0,
            seed: 5,
            weights: None,
        };
        let first = RidgeTuning::new(declarations[0].0, 4).unwrap();
        let duplicate = RidgeTuning::new(declarations[1].0, 4).unwrap();
        let (prediction, selection) =
            fit_ridge_fold(&first, &input, &ExecutionContext::for_tests(5)).unwrap();
        let (again, repeated) =
            fit_ridge_fold(&duplicate, &input, &ExecutionContext::for_tests(5)).unwrap();
        assert_eq!(
            prediction.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            again.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "ridge_equivalent_grid_predictions"
        );
        assert_eq!(selection, repeated, "ridge_equivalent_grid_selection");
        assert!(first.lambdas().contains(&selection.lambda));
        assert!(RidgeTuning::new(&[1.0, f64::NAN], 4).is_err());
        assert!(RidgeTuning::new(&[1.0], 1).is_err());
    }

    #[test]
    fn a_ridge_fold_refuses_a_cancelled_selection_and_a_design_without_a_leading_intercept() {
        let d = duplicated();
        let shifted: Vec<f64> = d.train.iter().map(|v| v + 3.0).collect();
        for (case, design_train, cancelled) in
            [("cancelled selection", &d.train, true), ("no leading intercept", &shifted, false)]
        {
            let input = RidgeFoldInput {
                design_train,
                n_train: 80,
                design_valid: &d.valid,
                n_valid: 20,
                ncols: 4,
                t_train: &d.t,
                units: &d.units,
                fold: 0,
                seed: 5,
                weights: None,
            };
            let ctx = ExecutionContext::for_tests(5);
            if cancelled {
                ctx.cancellation.cancel();
            }
            let error = fit_ridge_fold(&RidgeTuning::default(), &input, &ctx).unwrap_err();
            if cancelled {
                // A stop, never a verdict.
                assert_eq!(error.reason_code(), Some("cancelled_no_claim"), "{case}: {error}");
            } else {
                assert!(
                    matches!(
                        error,
                        EstimationError::Data(antecedent_data::DataError::InvalidArgument { .. })
                    ),
                    "{case}: {error:?}"
                );
            }
        }
    }

    /// The lasso fold keeps only the covariates with a nonzero coefficient: a penalty far
    /// above every score zeroes the slopes, the support is a subset of the real columns, and
    /// the selection replays bit for bit and carries the lasso learner identity.
    #[test]
    fn a_lasso_fold_records_its_selected_support_and_replays() {
        let d = duplicated();
        let input = RidgeFoldInput {
            design_train: &d.train,
            n_train: 80,
            design_valid: &d.valid,
            n_valid: 20,
            ncols: 4,
            t_train: &d.t,
            units: &d.units,
            fold: 0,
            seed: 5,
            weights: None,
        };
        let ctx = ExecutionContext::for_tests(5);
        let tuning = RidgeTuning::new(&[1.0, 5.0, 50.0], 4).unwrap();
        let (predicted, selection) =
            fit_penalized_fold(FoldPenalty::Lasso, &tuning, &input, &ctx).unwrap();
        assert_eq!(predicted.len(), 20);
        assert!(predicted.iter().all(|p| *p > 0.0 && *p < 1.0));
        let support = selection.support.clone().expect("a lasso fold records its support");
        assert!(support.iter().all(|&j| (1..4).contains(&j)), "{support:?}");
        assert!(tuning.lambdas().contains(&selection.lambda));
        assert!(selection.provenance.spec.starts_with("lasso_logistic:"));
        let (again, same) = fit_penalized_fold(FoldPenalty::Lasso, &tuning, &input, &ctx).unwrap();
        assert_eq!(again, predicted);
        assert_eq!(same, selection);
        // A penalty above every standardized score selects nothing.
        let flat = RidgeTuning::new(&[1e6], 4).unwrap();
        let (_, empty) = fit_penalized_fold(FoldPenalty::Lasso, &flat, &input, &ctx).unwrap();
        assert_eq!(empty.support, Some(Vec::new()));
        // Ridge selects no covariates, so it records no support.
        let (_, ridge) = fit_penalized_fold(FoldPenalty::Ridge, &tuning, &input, &ctx).unwrap();
        assert_eq!(ridge.support, None);
    }
}

#[cfg(test)]
#[path = "penalized_reference_tests.rs"]
mod reference_tests;
