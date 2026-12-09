//! Joint mechanism deviations for the registered surrogate z-transport formula.
//!
//! The formula `psi = sum_w P_W(w) [m(w, 1) - m(w, 0)]`, with
//! `m(w, x) = sum_y y P_Y(y | w, x, do(z))`, cites two source factors: the
//! outcome kernel and the shared parent marginal. Each declared factor is
//! box-independently contaminated, `Q_i = (1 - eps_i) P_i + eps_i R_i` with
//! `R_i` free in its simplex and `eps_i <= e_i`. The derivation in
//! `docs/guides/joint-mechanism-sensitivity.md` shows:
//!
//! * the box's extremal range is attained at `eps = e` (containment), so no
//!   continuous fraction optimization exists;
//! * `psi` is linear in each replacement given the others, so the extrema sit
//!   at product-polytope vertices and have the closed form
//!   `U = (1 - e_W) sum_w P_W(w) D+(w) + e_W max_w D+(w)` with
//!   `D+(w) = (1 - e_Y) Delta(w) + e_Y (y_max - y_min)`, `L` symmetric;
//! * nested boxes give nested ranges, and `U` (`L`) is monotone in each
//!   fraction, so a tipping frontier is bracketed by bisection.
//!
//! The kernel stage reuses the one-factor [`DiscreteKernelSensitivity`] evaluator,
//! so a single kernel factor is bit-equal to [`crate::z_transport_mechanism_sensitivity`].
//! The law's byte quote is compared with the memory cap before its cells are
//! read; the read itself is charged one operation per parent level to one
//! [`antecedent_core::SearchBudget`], which the closed-form range and then the
//! frontier's certified brackets (the only iterative work) share. The range is
//! an assumption range, never a confidence interval. Sampling uncertainty is
//! not offered by this record: its conservative composition below is compiled
//! reported by [`joint_sensitivity_bootstrap_interval_internal`] with the calibration
//! slot of record `structural.joint_z_transport_sensitivity_interval`; calibration annotates it and never
//! withholds it. Its construction is checked against an exhaustive vertex
//! enumeration in exact rational arithmetic
//! (`tests/joint_uncertainty_reference.rs`).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{
    ExecutionContext, RegimeId, SearchBudget, SearchLimits, SearchReceipt, SearchStop, reason_code,
};
use antecedent_expr::ExactTransportData;
use antecedent_graph::SelectionDiagram;
use antecedent_identify::BoundZTransportFunctional;
use thiserror::Error;

use crate::mechanism_sensitivity::{
    DiscreteKernelSensitivity, DiscreteKernelSensitivityError, DiscreteKernelSensitivityResult,
    DiscreteKernelSlopes, ScanStop, ZSurrogateKernels, ZTransportSensitivityError,
    z_surrogate_kernels_metered,
};

/// Historical bound on shared-parent levels. Not enforced: the scan is charged to the shared
/// operation and memory budgets.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: the scan is charged to the shared operation and memory budgets; removed in 4.0"
)]
pub const JOINT_SENSITIVITY_MAX_PARENT_LEVELS: usize = 4096;
/// Historical bound on outcome categories. Not enforced: the scan is charged to the shared
/// operation and memory budgets.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: the scan is charged to the shared operation and memory budgets; removed in 4.0"
)]
pub const JOINT_SENSITIVITY_MAX_OUTCOME_CATEGORIES: usize = 1024;
/// Most points of the reported tipping-frontier grid. The grid is part of the result (one row
/// per point) and is allocated before any step is charged, so its size is bounded by the format
/// rather than by a work budget; 257 points are `2^8 + 1`, a grid spacing of 1/256 of the
/// contamination box.
pub const JOINT_SENSITIVITY_MAX_FRONTIER_POINTS: usize = 257;
/// Default operation limit of the shared budget when the caller sets nothing.
/// A larger declaration is the caller's limit.
pub const JOINT_SENSITIVITY_MAX_OPERATIONS: usize = 100_000;
/// Number of source factors of the registered formula `psi = sum_w P_W(w) [m(w, 1) - m(w, 0)]`
/// (the outcome kernel and the shared parent marginal). This is the formula's arity, not a
/// work limit: every declaration beyond it is a duplicate of one of the two factors or a factor
/// the formula does not contain, so the count is refused before the kind is examined. A formula
/// with another factor set is a different registered formula with its own range.
pub const JOINT_SENSITIVITY_MAX_FACTORS: usize = 2;
/// Cap on the depth limit (bisection iterations per bracket). Every bracket lies inside the
/// unit interval of contamination fractions, so 64 halvings reach the spacing of `f64`
/// (53 significant bits): a deeper bisection cannot narrow a bracket further and the cap is a
/// numerical fact of the representation, not a work limit.
pub const JOINT_SENSITIVITY_MAX_DEPTH: usize = 64;
/// Default memory cap of the shared budget.
pub(crate) const JOINT_SENSITIVITY_DEFAULT_MEMORY_BYTES: u64 = 64 * 1024 * 1024;
/// Historical memory ceiling. Not a refusal: a declared cap is limited by the
/// execution pool. The default for a caller who sets nothing is
/// [`JOINT_SENSITIVITY_DEFAULT_MEMORY_BYTES`].
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: a declared memory cap is limited by the execution pool; removed in 4.0"
)]
pub const JOINT_SENSITIVITY_MAX_MEMORY_BYTES: u64 = antecedent_core::DEFAULT_SEARCH_MEMORY_BYTES;
/// Hard cap on replicates of the (not supported) endpoint bootstrap. This is the upper end of the
/// replicate range the recorded coverage measurements of the route cover (record
/// `structural.joint_z_transport_sensitivity_interval`, bound `max_bootstrap_internal`), so it moves only with a new
/// measurement, not with a work budget.
pub const JOINT_SENSITIVITY_MAX_BOOTSTRAP: u32 = 2000;
/// Smallest admitted bracketing tolerance.
pub const JOINT_SENSITIVITY_MIN_TOLERANCE: f64 = crate::tipping::MIN_TOLERANCE;
/// Largest admitted bracketing tolerance.
pub const JOINT_SENSITIVITY_MAX_TOLERANCE: f64 = 1e-2;
/// Largest admitted `|sum - 1|` of the shared parent marginal (the one-factor
/// evaluator's kernel-row tolerance).
const JOINT_SENSITIVITY_UNIT_MASS_TOLERANCE: f64 = 1e-10;
/// Optimization method recorded in every receipt.
pub(crate) const JOINT_SENSITIVITY_METHOD: &str = "box-independent epsilon contamination of the outcome kernel and the shared parent marginal; closed-form product-polytope vertex extrema (one-factor kernel stage, then the parent-simplex vertex); certified bisection brackets for the tipping frontier";
/// Interpretation of the reported range.
pub(crate) const JOINT_SENSITIVITY_INTERPRETATION: &str = "assumption range over the declared joint contamination box; not a confidence interval and not a sampling interval";
/// The only inference claim the range carries.
pub const ASSUMPTION_RANGE_CLAIM: &str = "assumption_range";
/// The one sampling composition declared for this cell (unsupported route).
pub(crate) const JOINT_SENSITIVITY_SAMPLING_METHOD: &str =
    "conservative_endpoint_percentile_bootstrap";
/// The coverage target that composition is measured against.
pub(crate) const JOINT_SENSITIVITY_COVERAGE_TARGET: &str = "one_sided: coverage of psi(delta0) at least nominal for any fixed true deviation delta0 inside the box; exactly the percentile bootstrap at the zero box";
/// Detail of a budget stop, before the range (a refusal) or during bracketing
/// (the frontier's unresolved reason).
pub(crate) const JOINT_SENSITIVITY_BUDGET_DETAIL: &str =
    antecedent_core::reason_details::joint_sensitivity::BUDGET;
/// Detail of the withheld sampling interval.
pub(crate) const JOINT_SENSITIVITY_NO_INTERVAL_METHOD: &str =
    antecedent_core::reason_details::joint_sensitivity::NO_INTERVAL_METHOD;

/// A mechanism factor a caller may ask to perturb.
///
/// Only [`Self::OutcomeKernel`] and [`Self::SharedParentMarginal`] are factors
/// of the registered surrogate formula; the others are named so that their
/// requests refuse with a typed detail instead of being silently ignored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum JointFactor {
    /// `P(Y | w, x, do(z))`, contaminated per `(w, x)` stratum.
    OutcomeKernel,
    /// `P(w | do(z))`, the shared parent marginal.
    SharedParentMarginal,
    /// The treatment mechanism; the treatment is set by intervention.
    TreatmentMechanism,
    /// A parent mechanism on the fixed-graph route (out of scope).
    FixedGraphParentMechanism,
    /// The fixed-graph conditional-mechanism joint problem (out of scope).
    FixedGraphConditionalMechanism,
    /// Source-target discrepancy diagnostics (out of scope).
    SourceTargetDiscrepancy,
}

impl JointFactor {
    /// Stable wire name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::OutcomeKernel => "outcome_kernel",
            Self::SharedParentMarginal => "shared_parent_marginal",
            Self::TreatmentMechanism => "treatment_mechanism",
            Self::FixedGraphParentMechanism => "fixed_graph_parent",
            Self::FixedGraphConditionalMechanism => "fixed_graph_conditional",
            Self::SourceTargetDiscrepancy => "source_target_discrepancy",
        }
    }

    /// Parse a wire name; `None` for a name outside the vocabulary.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        [
            Self::OutcomeKernel,
            Self::SharedParentMarginal,
            Self::TreatmentMechanism,
            Self::FixedGraphParentMechanism,
            Self::FixedGraphConditionalMechanism,
            Self::SourceTargetDiscrepancy,
        ]
        .into_iter()
        .find(|factor| factor.name() == name)
    }
}

/// One declared factor and its contamination bound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointFactorBound {
    /// The perturbed factor.
    pub factor: JointFactor,
    /// Largest contamination fraction, in `[0, 1]`.
    pub max_fraction: f64,
}

/// Limits of the one shared budget: every range and bracketing step is charged.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct JointSensitivityLimits {
    /// Operation limit. [`JOINT_SENSITIVITY_MAX_OPERATIONS`] is the default, not a ceiling.
    pub operations: usize,
    /// Depth limit: bisection iterations per bracket. [`JOINT_SENSITIVITY_MAX_DEPTH`]
    /// is a numerical fact of `f64` bisection and stays a refusal.
    pub depth: usize,
    /// Memory cap. The effective cap is the smaller of this declaration and the
    /// execution pool. [`JOINT_SENSITIVITY_DEFAULT_MEMORY_BYTES`] applies when
    /// the caller sets nothing.
    pub memory_bytes: u64,
}

impl Default for JointSensitivityLimits {
    fn default() -> Self {
        Self {
            operations: JOINT_SENSITIVITY_MAX_OPERATIONS,
            depth: JOINT_SENSITIVITY_MAX_DEPTH,
            memory_bytes: JOINT_SENSITIVITY_DEFAULT_MEMORY_BYTES,
        }
    }
}

/// The declared joint deviation set and its analysis settings.
#[derive(Clone, Debug, PartialEq)]
pub struct JointDeviationSpec {
    /// Perturbed factors with their bounds (any order; reported canonically).
    pub factors: Vec<JointFactorBound>,
    /// A total budget coupling the fractions (`sum eps <= B`); refused.
    pub total_budget: Option<f64>,
    /// Optional decision threshold for the tipping frontier.
    pub decision_threshold: Option<f64>,
    /// Width at which a bisection bracket is accepted.
    pub tolerance: f64,
    /// Parent-fraction grid size of the frontier (1 to 33).
    pub frontier_points: usize,
    /// Limits of the one shared budget.
    pub limits: JointSensitivityLimits,
}

impl JointDeviationSpec {
    /// A spec over `factors` with no threshold, tolerance `1e-9`, a 17-point
    /// frontier grid and the default limits.
    #[must_use]
    pub fn new(factors: Vec<JointFactorBound>) -> Self {
        Self {
            factors,
            total_budget: None,
            decision_threshold: None,
            tolerance: 1e-9,
            frontier_points: 17,
            limits: JointSensitivityLimits::default(),
        }
    }

    /// The same spec with a decision threshold.
    #[must_use]
    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.decision_threshold = Some(threshold);
        self
    }

    /// Declared bound of `factor`, or zero when it is not declared.
    #[must_use]
    pub fn fraction(&self, factor: JointFactor) -> f64 {
        self.factors.iter().find(|bound| bound.factor == factor).map_or(0.0, |b| b.max_fraction)
    }
}

/// Typed refusal of the joint sensitivity contract.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum JointSensitivityError {
    /// A reason-coded refusal with its `joint_sensitivity.*` detail.
    #[error("{detail}: {message}")]
    Refused {
        /// Registered reason code.
        code: &'static str,
        /// Namespaced detail.
        detail: &'static str,
        /// Human-readable context.
        message: String,
    },
    /// The shared budget stopped before the range was computed.
    #[error(
        "{JOINT_SENSITIVITY_BUDGET_DETAIL}: the shared budget stopped before the range ({})",
        .0.stop.code()
    )]
    Budget(SearchReceipt),
}

impl JointSensitivityError {
    /// Registered reason code.
    #[must_use]
    pub const fn reason_code(&self) -> &'static str {
        match self {
            Self::Refused { code, .. } => code,
            Self::Budget(_) => reason_code!("transport_budget_cancel"),
        }
    }

    /// Namespaced `joint_sensitivity.*` detail.
    #[must_use]
    pub const fn detail(&self) -> &'static str {
        match self {
            Self::Refused { detail, .. } => detail,
            Self::Budget(_) => JOINT_SENSITIVITY_BUDGET_DETAIL,
        }
    }
}

fn refuse(
    code: &'static str,
    detail: &'static str,
    message: impl Into<String>,
) -> JointSensitivityError {
    JointSensitivityError::Refused { code, detail, message: message.into() }
}

/// Exact extrema over the declared box and their vertex witnesses.
#[derive(Clone, Debug, PartialEq)]
pub struct JointSensitivityRange {
    /// Minimum response over the box.
    pub minimum: f64,
    /// Maximum response over the box.
    pub maximum: f64,
    /// Outcome vertex per `(w, x)` stratum at the minimum (kernel-stage witness).
    pub minimizing_outcome_by_stratum: Vec<usize>,
    /// Outcome vertex per `(w, x)` stratum at the maximum.
    pub maximizing_outcome_by_stratum: Vec<usize>,
    /// Parent-simplex vertex at the minimum; `None` when the parent is not perturbed.
    pub minimizing_parent_level: Option<usize>,
    /// Parent-simplex vertex at the maximum.
    pub maximizing_parent_level: Option<usize>,
}

/// Where a tipping search along one line ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TippingStatus {
    /// The threshold is reached with no deviation along the searched coordinate.
    ReachedAtOrigin,
    /// The first crossing lies inside the certified bracket.
    Bracketed,
    /// The threshold is not reached inside the box.
    NotReachedInBox,
    /// The shared budget stopped before this line was resolved.
    Unevaluated,
}

impl TippingStatus {
    /// Stable wire name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ReachedAtOrigin => "reached_at_origin",
            Self::Bracketed => "bracketed",
            Self::NotReachedInBox => "not_reached_in_box",
            Self::Unevaluated => "unevaluated",
        }
    }
}

/// Certified bracket `[lower, upper]` of the smallest crossing fraction: the
/// response does not reach the threshold at `lower` (unless `lower` is zero and
/// the status is `ReachedAtOrigin`) and does at `upper`. The bracket is the
/// unresolved region. It is certified against the floating-point evaluation of
/// the closed-form range, not in exact arithmetic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TippingBracket {
    /// Largest evaluated fraction that does not reach the threshold.
    pub lower: f64,
    /// Smallest evaluated fraction that reaches the threshold.
    pub upper: f64,
    /// Bisection iterations spent.
    pub iterations: usize,
}

/// One frontier line: the parent fraction is held and the kernel fraction searched.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrontierPoint {
    /// Parent-marginal fraction of this line.
    pub parent_fraction: f64,
    /// How the search ended.
    pub status: TippingStatus,
    /// Kernel-fraction bracket when resolved.
    pub bracket: Option<TippingBracket>,
}

/// Tipping point along one axis (the other factor unperturbed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisTipping {
    /// The factor whose fraction is searched.
    pub factor: JointFactor,
    /// The one-factor analytic tipping fraction.
    pub analytic: Option<f64>,
    /// How the bracket search ended.
    pub status: TippingStatus,
    /// Certified bracket when resolved.
    pub bracket: Option<TippingBracket>,
}

/// Declared sampling composition and the status of a result that carries no interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JointSensitivityUncertainty {
    /// The one declared method.
    pub method: &'static str,
    /// Its coverage target.
    pub coverage_target: &'static str,
    /// Registered reason code of the withheld interval.
    pub reason_code: &'static str,
    /// `joint_sensitivity.no_interval_method`.
    pub detail: &'static str,
}

impl JointSensitivityUncertainty {
    /// The status of a result that carries no sampling interval: none was requested for it.
    #[must_use]
    pub const fn withheld() -> Self {
        Self {
            method: JOINT_SENSITIVITY_SAMPLING_METHOD,
            coverage_target: JOINT_SENSITIVITY_COVERAGE_TARGET,
            reason_code: reason_code!("uncertainty_representation_insufficient"),
            detail: JOINT_SENSITIVITY_NO_INTERVAL_METHOD,
        }
    }
}

/// Optimization and bracketing receipt.
#[derive(Clone, Debug, PartialEq)]
pub struct JointSensitivityReceipt {
    /// Optimization method.
    pub method: &'static str,
    /// Declared box: `[kernel fraction, parent fraction]`.
    pub fraction_box: [f64; 2],
    /// Bracketing tolerance.
    pub tolerance: f64,
    /// Limits in force.
    pub limits: JointSensitivityLimits,
    /// Effective memory cap (never absent).
    pub memory_limit_bytes: u64,
    /// Operations charged.
    pub operations_consumed: usize,
    /// Deepest bisection level charged.
    pub depth_reached: usize,
    /// Largest cumulative live-state estimate charged, in bytes.
    pub live_state_bytes: u64,
    /// Why bracketing stopped, when the budget stopped it.
    pub stop: Option<SearchStop>,
    /// Stages fully evaluated, in order.
    pub explored: Vec<String>,
    /// Stages left unevaluated by a stop.
    pub unevaluated: Vec<String>,
}

/// Auditable joint mechanism sensitivity of the registered surrogate formula.
#[derive(Clone, Debug, PartialEq)]
pub struct JointMechanismSensitivityResult {
    /// Stable identity of the checked derivation's inputs.
    pub query_binding: String,
    /// Provider snapshot used by the formula.
    pub provider_snapshot: String,
    /// Source law regime used by the formula.
    pub source_regime: RegimeId,
    /// Declared factors in canonical order.
    pub factors: Vec<JointFactorBound>,
    /// Decision threshold.
    pub decision_threshold: Option<f64>,
    /// Response under the unmodified source factors (the baseline).
    pub baseline: f64,
    /// Exact range over the box.
    pub range: JointSensitivityRange,
    /// Axis tipping points, one per declared factor (empty without a threshold).
    pub axis_tipping: Vec<AxisTipping>,
    /// Frontier lines over the parent-fraction grid (empty without a threshold
    /// or without the kernel factor).
    pub frontier: Vec<FrontierPoint>,
    /// `Some(joint_sensitivity.budget)` when the budget left lines unresolved.
    pub unresolved_detail: Option<&'static str>,
    /// Receipt.
    pub receipt: JointSensitivityReceipt,
    /// Interpretation statement.
    pub interpretation: &'static str,
    /// Always [`ASSUMPTION_RANGE_CLAIM`].
    pub inference_claim: &'static str,
    /// Declared sampling composition. Its interval is attached with
    /// [`JointMechanismSensitivityResult::with_sampling_interval`]; until then the status says no
    /// interval was requested for this result.
    pub uncertainty: JointSensitivityUncertainty,
    /// The conservative endpoint-bootstrap interval, when it was computed for this result. It is
    /// reported next to, never inside, the assumption range, with its calibration annotation.
    pub sampling: Option<JointSensitivityInterval>,
}

impl JointMechanismSensitivityResult {
    /// Attach the endpoint-bootstrap sampling interval computed from the same data, diagram and
    /// spec ([`joint_sensitivity_bootstrap_interval_internal`]).
    #[must_use]
    pub fn with_sampling_interval(mut self, interval: JointSensitivityInterval) -> Self {
        self.sampling = Some(interval);
        self
    }
}

impl From<&JointMechanismSensitivityResult>
    for antecedent_io_core::sensitivity_artifact::JointSensitivityView
{
    fn from(result: &JointMechanismSensitivityResult) -> Self {
        use antecedent_io_core::sensitivity_artifact::{
            JointFactorView, JointSensitivityView, SourceTipping,
        };
        JointSensitivityView {
            inference_claim: result.inference_claim.into(),
            interpretation: result.interpretation.into(),
            sampling: result.sampling.as_ref().map(|interval| {
                antecedent_io_core::sensitivity_artifact::JointSamplingView {
                    level: interval.level,
                    method: interval.method.into(),
                    calibration: Some(interval.calibration.clone()),
                    baselines: interval.replicate_baselines.clone(),
                    minima: interval.replicate_minima.clone(),
                    maxima: interval.replicate_maxima.clone(),
                }
            }),
            withheld_reason_code: result.uncertainty.reason_code.into(),
            withheld_detail: result.uncertainty.detail.into(),
            query_binding: result.query_binding.clone(),
            provider_snapshot: result.provider_snapshot.clone(),
            source_regime: result.source_regime.raw(),
            method: result.receipt.method.into(),
            decision_threshold: result.decision_threshold,
            baseline: result.baseline,
            minimum: result.range.minimum,
            maximum: result.range.maximum,
            factors: result
                .factors
                .iter()
                .map(|bound| JointFactorView {
                    factor: bound.factor.name().into(),
                    max_fraction: bound.max_fraction,
                })
                .collect(),
            axis_tipping: result
                .axis_tipping
                .iter()
                .map(|axis| SourceTipping {
                    factor: axis.factor.name().into(),
                    status: axis.status.name().into(),
                    lower: axis.bracket.map(|b| b.lower),
                    upper: axis.bracket.map(|b| b.upper),
                    analytic: axis.analytic,
                })
                .collect(),
        }
    }
}

/// Validated box.
#[derive(Clone, Copy, Debug)]
struct JointBox {
    kernel: Option<f64>,
    parent: Option<f64>,
}

impl JointBox {
    fn kernel(self) -> f64 {
        self.kernel.unwrap_or(0.0)
    }

    fn parent(self) -> f64 {
        self.parent.unwrap_or(0.0)
    }
}

/// Validate the declared deviation set, in the order a caller would fix it.
#[allow(
    clippy::too_many_lines,
    reason = "one flat list of ordered refusals, one per declared detail"
)]
fn validate_spec(spec: &JointDeviationSpec) -> Result<JointBox, JointSensitivityError> {
    if spec.total_budget.is_some() {
        return Err(refuse(
            reason_code!("route_not_supported"),
            antecedent_core::reason_details::joint_sensitivity::BUDGET_COUPLING,
            "a total budget coupling the fractions needs a polynomial optimizer; only box-independent fractions are supported",
        ));
    }
    if spec.factors.is_empty() || spec.factors.len() > JOINT_SENSITIVITY_MAX_FACTORS {
        return Err(refuse(
            reason_code!("route_not_supported"),
            antecedent_core::reason_details::joint_sensitivity::FACTOR_COUNT,
            format!("{} factors declared; one or two are admitted", spec.factors.len()),
        ));
    }
    for bound in &spec.factors {
        match bound.factor {
            JointFactor::OutcomeKernel | JointFactor::SharedParentMarginal => {}
            JointFactor::TreatmentMechanism => {
                return Err(refuse(
                    reason_code!("invalid_argument"),
                    antecedent_core::reason_details::joint_sensitivity::TREATMENT_FACTOR,
                    "the treatment is set by intervention; its mechanism is not in the target response",
                ));
            }
            JointFactor::FixedGraphParentMechanism => {
                return Err(refuse(
                    reason_code!("route_not_supported"),
                    antecedent_core::reason_details::joint_sensitivity::FIXED_GRAPH_PARENT,
                    "a fixed-graph parent-mechanism perturbation contradicts the supplied target parent law",
                ));
            }
            JointFactor::FixedGraphConditionalMechanism => {
                return Err(refuse(
                    reason_code!("route_not_supported"),
                    antecedent_core::reason_details::joint_sensitivity::FIXED_GRAPH_CONDITIONAL,
                    "the fixed-graph conditional-mechanism joint problem is not supported",
                ));
            }
            JointFactor::SourceTargetDiscrepancy => {
                return Err(refuse(
                    reason_code!("route_not_supported"),
                    antecedent_core::reason_details::joint_sensitivity::SOURCE_TARGET_DISCREPANCY,
                    "source-target discrepancy diagnostics are not part of this route",
                ));
            }
        }
    }
    let mut kernel = None;
    let mut parent = None;
    for bound in &spec.factors {
        let slot =
            if bound.factor == JointFactor::OutcomeKernel { &mut kernel } else { &mut parent };
        if slot.is_some() {
            return Err(refuse(
                reason_code!("invalid_argument"),
                antecedent_core::reason_details::joint_sensitivity::DUPLICATE_FACTOR,
                format!("factor {} is declared twice", bound.factor.name()),
            ));
        }
        if !bound.max_fraction.is_finite() || !(0.0..=1.0).contains(&bound.max_fraction) {
            return Err(refuse(
                reason_code!("invalid_argument"),
                antecedent_core::reason_details::joint_sensitivity::INVALID_FRACTION,
                format!(
                    "fraction bound {} of {} is outside [0, 1]",
                    bound.max_fraction,
                    bound.factor.name()
                ),
            ));
        }
        *slot = Some(bound.max_fraction);
    }
    if spec.decision_threshold.is_some_and(|t| !t.is_finite()) {
        return Err(refuse(
            reason_code!("invalid_argument"),
            antecedent_core::reason_details::joint_sensitivity::INVALID_THRESHOLD,
            "the decision threshold must be finite",
        ));
    }
    if !spec.tolerance.is_finite()
        || !(JOINT_SENSITIVITY_MIN_TOLERANCE..=JOINT_SENSITIVITY_MAX_TOLERANCE)
            .contains(&spec.tolerance)
    {
        return Err(refuse(
            reason_code!("invalid_argument"),
            antecedent_core::reason_details::joint_sensitivity::INVALID_TOLERANCE,
            format!("tolerance {} is outside [1e-12, 1e-2]", spec.tolerance),
        ));
    }
    // Depth is a numerical fact of f64 bisection (see JOINT_SENSITIVITY_MAX_DEPTH),
    // not a work ceiling. Operations and memory are the caller's declaration.
    if spec.frontier_points == 0
        || spec.frontier_points > JOINT_SENSITIVITY_MAX_FRONTIER_POINTS
        || spec.limits.depth > JOINT_SENSITIVITY_MAX_DEPTH
    {
        return Err(refuse(
            reason_code!("route_not_supported"),
            antecedent_core::reason_details::joint_sensitivity::BOUNDS_EXCEEDED,
            format!(
                "frontier grid {} (1-{JOINT_SENSITIVITY_MAX_FRONTIER_POINTS}) or depth {} (<= {JOINT_SENSITIVITY_MAX_DEPTH}, an f64 bisection fact) is outside the declared bounds",
                spec.frontier_points, spec.limits.depth
            ),
        ));
    }
    Ok(JointBox { kernel, parent })
}

/// Live-state bytes of the factors the evaluator holds for a law of this
/// shape: two kernel rows per level, their weights, three per-level
/// quantities (`Delta`, the parent marginal and its normalization) and the
/// outcome values. Known from the shape, so the scan is charged with it.
fn factor_bytes(levels: usize, categories: usize) -> u64 {
    let cells = 2 * levels * categories + 2 * levels + 3 * levels + categories;
    (cells * std::mem::size_of::<f64>()) as u64
}

/// Read the surrogate factors. The factors' byte quote is compared with
/// `memory_cap` before any kernel storage is allocated; a quote that does not
/// fit returns [`SearchStop::Memory`] and does not start the scan. The read is
/// then charged one operation per parent level to `budget`, when one is given.
fn read_factors(
    diagram: &SelectionDiagram,
    functional: &BoundZTransportFunctional,
    data: &ExactTransportData,
    ctx: &ExecutionContext,
    mut budget: Option<&mut SearchBudget<'_>>,
    limits: SearchLimits,
    memory_cap: u64,
) -> Result<JointFactors, JointSensitivityError> {
    let bytes = std::cell::Cell::new(0);
    let read = z_surrogate_kernels_metered(
        diagram,
        functional,
        data,
        ctx,
        &mut |levels, categories| {
            let quoted = factor_bytes(levels, categories);
            bytes.set(quoted);
            if quoted > memory_cap {
                return Err(JointSensitivityError::Budget(SearchReceipt {
                    stop: SearchStop::Memory,
                    operations_limit: limits.operations,
                    depth_limit: limits.depth,
                    memory_limit_bytes: Some(memory_cap),
                    operations_consumed: None,
                    depth_reached: None,
                    explored: Vec::new(),
                    unevaluated: vec!["range".into()],
                }));
            }
            Ok(())
        },
        &mut |_| match budget.as_deref_mut() {
            Some(budget) => budget.charge(0, bytes.get()).map_err(|stop| {
                JointSensitivityError::Budget(budget.receipt(
                    stop,
                    Vec::new(),
                    vec!["range".into()],
                ))
            }),
            None => Ok(()),
        },
    );
    match read {
        Ok(kernels) => JointFactors::new(kernels),
        Err(ScanStop::Hook(error)) => Err(error),
        Err(ScanStop::Kernel(ZTransportSensitivityError::Cancelled)) => match budget {
            Some(budget) => Err(JointSensitivityError::Budget(budget.receipt(
                SearchStop::Cancelled,
                Vec::new(),
                vec!["range".into()],
            ))),
            None => Err(kernel_error(&ZTransportSensitivityError::Cancelled)),
        },
        Err(ScanStop::Kernel(error)) => Err(kernel_error(&error)),
    }
}

fn kernel_error(error: &ZTransportSensitivityError) -> JointSensitivityError {
    match error {
        ZTransportSensitivityError::InvalidProof
        | ZTransportSensitivityError::IncompatibleFormula => refuse(
            reason_code!("transport_not_certified"),
            antecedent_core::reason_details::joint_sensitivity::FORMULA_INCOMPATIBLE,
            error.to_string(),
        ),
        ZTransportSensitivityError::ProviderMismatch => refuse(
            reason_code!("transport_missing_provider"),
            antecedent_core::reason_details::joint_sensitivity::PROVIDER_MISMATCH,
            error.to_string(),
        ),
        ZTransportSensitivityError::UnsupportedDomain
        | ZTransportSensitivityError::InvalidSensitivity(
            DiscreteKernelSensitivityError::InvalidContrast,
        ) => refuse(
            reason_code!("route_not_supported"),
            antecedent_core::reason_details::joint_sensitivity::UNSUPPORTED_DOMAIN,
            error.to_string(),
        ),
        ZTransportSensitivityError::InvalidSensitivity(
            DiscreteKernelSensitivityError::InvalidFraction,
        ) => refuse(
            reason_code!("invalid_argument"),
            antecedent_core::reason_details::joint_sensitivity::INVALID_FRACTION,
            error.to_string(),
        ),
        ZTransportSensitivityError::Cancelled => refuse(
            reason_code!("transport_budget_cancel"),
            antecedent_core::reason_details::joint_sensitivity::CANCELLED,
            error.to_string(),
        ),
        ZTransportSensitivityError::IncompleteKernel
        | ZTransportSensitivityError::InvalidSensitivity(_) => refuse(
            reason_code!("transport_support_failure"),
            antecedent_core::reason_details::joint_sensitivity::INCOMPLETE_KERNEL,
            error.to_string(),
        ),
    }
}

/// The surrogate formula's factors in the form the joint evaluator reads.
#[derive(Debug)]
pub(crate) struct JointFactors {
    kernels: ZSurrogateKernels,
    /// The kernel stage read once: its baseline, extremal slopes and
    /// witnesses, evaluated at any kernel fraction without copying the kernel.
    kernel: DiscreteKernelSlopes,
    /// `Delta(w) = m(w, 1) - m(w, 0)` under the source kernel.
    deltas: Vec<f64>,
    /// Shared parent marginal as read (unit mass checked, not renormalized).
    parent: Vec<f64>,
    /// `y_max - y_min` over the numeric values of the law's `Y` axis (the
    /// listed outcome levels, not a declared outcome domain).
    spread: f64,
}

impl JointFactors {
    fn new(kernels: ZSurrogateKernels) -> Result<Self, JointSensitivityError> {
        let levels = kernels.parent_marginal.len();
        if kernels.outcome_values.iter().any(|y| !y.is_finite()) {
            return Err(refuse(
                reason_code!("route_not_supported"),
                antecedent_core::reason_details::joint_sensitivity::UNSUPPORTED_DOMAIN,
                "outcome values must be finite numbers",
            ));
        }
        let mean =
            |row: &[f64]| row.iter().zip(&kernels.outcome_values).map(|(p, y)| p * y).sum::<f64>();
        let deltas = (0..levels)
            .map(|w| mean(&kernels.kernels[2 * w + 1]) - mean(&kernels.kernels[2 * w]))
            .collect();
        // Factor normalization is enforced, not repaired. Kernel rows are the
        // law's conditionals and are re-checked by the one-factor evaluator; the
        // shared parent marginal is the law's own mass, which a caller's loose
        // `LawTolerance` can leave far from one. The contamination class is
        // defined only on distributions, so the marginal must have unit mass
        // within the one-factor evaluator's row tolerance (the same sum it checks). It
        // is then used as read, never renormalized: the kernel stage weights it
        // as read, so the range, the frontier and both axis values share one
        // scale.
        let total = kernels.parent_marginal.iter().sum::<f64>();
        if !(total.is_finite() && (total - 1.0).abs() <= JOINT_SENSITIVITY_UNIT_MASS_TOLERANCE) {
            return Err(refuse(
                reason_code!("transport_support_failure"),
                antecedent_core::reason_details::joint_sensitivity::INCOMPLETE_KERNEL,
                format!(
                    "the shared parent marginal has mass {total}, not 1 within {JOINT_SENSITIVITY_UNIT_MASS_TOLERANCE:e}"
                ),
            ));
        }
        let parent = kernels.parent_marginal.clone();
        let high = kernels.outcome_values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let low = kernels.outcome_values.iter().copied().fold(f64::INFINITY, f64::min);
        let kernel = DiscreteKernelSensitivity {
            source_kernel: kernels.kernels.clone(),
            outcome_values: kernels.outcome_values.clone(),
            stratum_contrast_weights: kernels.weights.clone(),
            max_fraction: 0.0,
            decision_threshold: None,
        }
        .slopes()
        .map_err(|error| kernel_error(&ZTransportSensitivityError::InvalidSensitivity(error)))?;
        Ok(Self { kernels, kernel, deltas, parent, spread: high - low })
    }

    /// Response under the unmodified source factors (the baseline).
    fn baseline(&self) -> f64 {
        self.kernel.baseline()
    }

    /// Live-state bytes of the factors held by the evaluator.
    fn bytes(&self) -> u64 {
        factor_bytes(self.deltas.len(), self.kernels.outcome_values.len())
    }

    /// The kernel stage at `fraction` (bit-equal to
    /// [`crate::z_transport_mechanism_sensitivity`]).
    fn kernel_stage(
        &self,
        fraction: f64,
        threshold: Option<f64>,
    ) -> Result<DiscreteKernelSensitivityResult, JointSensitivityError> {
        self.kernel
            .at(fraction, threshold)
            .map_err(|error| kernel_error(&ZTransportSensitivityError::InvalidSensitivity(error)))
    }

    /// The one-factor root-mechanism stage for the parent marginal alone.
    fn parent_stage(
        &self,
        fraction: f64,
        threshold: Option<f64>,
    ) -> Result<DiscreteKernelSensitivityResult, JointSensitivityError> {
        DiscreteKernelSensitivity {
            source_kernel: vec![self.parent.clone()],
            outcome_values: self.deltas.clone(),
            stratum_contrast_weights: vec![1.0],
            max_fraction: fraction,
            decision_threshold: threshold,
        }
        .evaluate()
        .map_err(|error| kernel_error(&ZTransportSensitivityError::InvalidSensitivity(error)))
    }

    /// Exact `(L, U)` at the box corner `(kernel, parent)` with the parent
    /// vertices that attain them (`None` when the parent is not perturbed).
    ///
    /// `U = A + e_W max(max_w D+(w) - A, 0)` where `A` is the kernel-stage
    /// maximum (`sum_w P_W(w) D+(w)`), which equals the closed form
    /// `(1 - e_W) A + e_W max_w D+(w)`; `max_w D+ >= A` holds exactly, so the
    /// clamp only removes rounding. At `e_W = 0` the kernel stage is returned
    /// unchanged, which makes a single kernel factor bit-equal to the one-factor result. Nothing
    /// is allocated: this is the bisection step of every frontier line.
    fn extrema_at(&self, kernel: f64, parent: f64) -> (f64, f64, Option<usize>, Option<usize>) {
        let (stage_min, stage_max) = self.kernel.extrema(kernel);
        if parent <= 0.0 {
            return (stage_min, stage_max, None, None);
        }
        let (mut high_level, mut high) = (0, f64::NEG_INFINITY);
        let (mut low_level, mut low) = (0, f64::INFINITY);
        for (level, delta) in self.deltas.iter().enumerate() {
            let up = delta + kernel * (self.spread - delta);
            let down = delta - kernel * (self.spread + delta);
            if up > high {
                (high_level, high) = (level, up);
            }
            if down < low {
                (low_level, low) = (level, down);
            }
        }
        (
            stage_min + parent * (low - stage_min).min(0.0),
            stage_max + parent * (high - stage_max).max(0.0),
            Some(low_level),
            Some(high_level),
        )
    }

    /// [`Self::extrema_at`] with the kernel witnesses.
    fn bounds_at(
        &self,
        kernel: f64,
        parent: f64,
    ) -> Result<JointSensitivityRange, JointSensitivityError> {
        let stage = self.kernel_stage(kernel, None)?;
        let (minimum, maximum, minimizing_parent_level, maximizing_parent_level) =
            self.extrema_at(kernel, parent);
        Ok(JointSensitivityRange {
            minimum,
            maximum,
            minimizing_outcome_by_stratum: stage.receipt.minimizing_outcome_by_stratum,
            maximizing_outcome_by_stratum: stage.receipt.maximizing_outcome_by_stratum,
            minimizing_parent_level,
            maximizing_parent_level,
        })
    }
}

/// Which coordinate a bracket searches.
#[derive(Clone, Copy)]
enum Line {
    /// Kernel fraction searched at a fixed parent fraction.
    Kernel { parent: f64 },
    /// Parent fraction searched with the kernel unperturbed.
    Parent,
}

struct Bracketing<'b, 'c> {
    factors: &'b JointFactors,
    budget: &'b mut SearchBudget<'c>,
    threshold: f64,
    upward: bool,
    tolerance: f64,
    bytes: u64,
}

impl Bracketing<'_, '_> {
    /// Certified bisection of the first crossing on `[0, extent]`, charging
    /// every iteration (depth = iteration) with the cumulative live state;
    /// `Err` is the budget stop that left the line unresolved.
    fn bracket(
        &mut self,
        line: Line,
        extent: f64,
    ) -> Result<(TippingStatus, Option<TippingBracket>), SearchStop> {
        let bytes = self.bytes;
        self.budget.charge(0, bytes)?;
        let factors = self.factors;
        let upward = self.upward;
        let threshold = self.threshold;
        let crossing = crate::tipping::first_crossing(
            0.0,
            extent,
            self.tolerance,
            usize::MAX,
            |t| {
                let (minimum, maximum, ..) = match line {
                    Line::Kernel { parent } => factors.extrema_at(t, parent),
                    Line::Parent => factors.extrema_at(0.0, t),
                };
                if upward { maximum >= threshold } else { minimum <= threshold }
            },
            |iteration| self.budget.charge(iteration, bytes),
        )?;
        Ok(match crossing {
            crate::tipping::Crossing::AtOrigin => (
                TippingStatus::ReachedAtOrigin,
                Some(TippingBracket { lower: 0.0, upper: 0.0, iterations: 0 }),
            ),
            crate::tipping::Crossing::NotInInterval => (TippingStatus::NotReachedInBox, None),
            crate::tipping::Crossing::Bracket { lower, upper, iterations } => {
                (TippingStatus::Bracketed, Some(TippingBracket { lower, upper, iterations }))
            }
        })
    }
}

/// Byte estimate of one resolved frontier or axis entry.
const LINE_BYTES: u64 = std::mem::size_of::<FrontierPoint>() as u64;

/// Evaluate the registered surrogate z formula under a box-independent joint
/// deviation of its outcome kernel and shared parent marginal.
///
/// The declared spec is validated and the law's shape checked against the
/// bounds before any cell of the law is read; the read (three passes over the
/// law per parent level) is charged one operation per parent level. The exact
/// range is then computed in closed form (uncharged, O(levels x categories));
/// with a threshold, the axis tipping points and the frontier over the
/// parent-fraction grid are bracketed under the same budget. A budget stop
/// during the read refuses with its receipt; a stop during bracketing keeps
/// the exact range and reports the remaining lines unevaluated with the
/// receipt.
///
/// # Errors
///
/// A typed [`JointSensitivityError`] carrying its reason code and
/// `joint_sensitivity.*` detail.
///
/// A missing stage outcome is a refusal (`joint_sensitivity.stage_accounting`), not a panic.
#[allow(
    clippy::too_many_lines,
    reason = "one sensitivity grid evaluated in order; the stages share the bound transport formula"
)]
pub fn z_transport_joint_mechanism_sensitivity(
    diagram: &SelectionDiagram,
    functional: &BoundZTransportFunctional,
    data: &ExactTransportData,
    spec: &JointDeviationSpec,
    ctx: &ExecutionContext,
) -> Result<JointMechanismSensitivityResult, JointSensitivityError> {
    let joint_box = validate_spec(spec)?;
    let limits = SearchLimits { operations: spec.limits.operations, depth: spec.limits.depth };
    let memory_cap = ctx
        .memory_limit_bytes()
        .map_or(spec.limits.memory_bytes, |hard| hard.min(spec.limits.memory_bytes));
    let mut budget = SearchBudget::with_memory(limits, spec.limits.memory_bytes, ctx)
        .map_err(JointSensitivityError::Budget)?;
    let factors =
        read_factors(diagram, functional, data, ctx, Some(&mut budget), limits, memory_cap)?;
    let (kernel, parent) = (joint_box.kernel(), joint_box.parent());
    let bytes = factors.bytes();
    let baseline = factors.baseline();
    let range = factors.bounds_at(kernel, parent)?;
    let mut explored = vec!["range".to_owned()];
    let mut unevaluated = Vec::new();
    let mut axis_tipping = Vec::new();
    let mut frontier = Vec::new();
    let mut stop = None;
    let mut peak_bytes = bytes;
    if let Some(threshold) = spec.decision_threshold {
        let upward = threshold >= baseline;
        let grid = if joint_box.parent.is_some() && spec.frontier_points > 1 {
            (0..spec.frontier_points)
                .map(|j| parent * j as f64 / (spec.frontier_points - 1) as f64)
                .collect::<Vec<_>>()
        } else {
            vec![0.0]
        };
        // Stages in charge order: the kernel axis (frontier line 0), the
        // remaining frontier lines, then the parent axis.
        let mut stages: Vec<(String, Line, f64)> = Vec::new();
        if joint_box.kernel.is_some() {
            for fraction in &grid {
                stages.push((
                    format!("frontier[parent_fraction={fraction}]"),
                    Line::Kernel { parent: *fraction },
                    kernel,
                ));
            }
        }
        if joint_box.parent.is_some() {
            stages.push(("axis[shared_parent_marginal]".into(), Line::Parent, parent));
        }
        let mut line_bytes = bytes;
        let mut outcomes = Vec::with_capacity(stages.len());
        let mut bracketing = Bracketing {
            factors: &factors,
            budget: &mut budget,
            threshold,
            upward,
            tolerance: spec.tolerance,
            bytes: line_bytes,
        };
        for (index, (name, line, extent)) in stages.iter().enumerate() {
            if stop.is_some() {
                unevaluated.push(name.clone());
                outcomes.push((TippingStatus::Unevaluated, None));
                continue;
            }
            line_bytes += LINE_BYTES;
            peak_bytes = line_bytes;
            bracketing.bytes = line_bytes;
            match bracketing.bracket(*line, *extent) {
                Ok(outcome) => {
                    explored.push(name.clone());
                    outcomes.push(outcome);
                    if let Some(progress) = &ctx.progress {
                        progress.report(
                            (index + 1) as f64 / stages.len() as f64,
                            "joint sensitivity frontier",
                        );
                    }
                }
                Err(halt) => {
                    stop = Some(halt);
                    unevaluated.extend(stages[index..].iter().map(|(name, ..)| name.clone()));
                    outcomes.extend(std::iter::repeat_n(
                        (TippingStatus::Unevaluated, None),
                        stages.len() - index,
                    ));
                    break;
                }
            }
        }
        let mut outcomes = outcomes.into_iter();
        if joint_box.kernel.is_some() {
            for fraction in &grid {
                let (status, bracket) = outcomes.next().ok_or_else(|| {
                    refuse(
                        reason_code!("invalid_argument"),
                        antecedent_core::reason_details::joint_sensitivity::STAGE_ACCOUNTING,
                        "joint sensitivity recorded fewer bracketing outcomes than frontier stages",
                    )
                })?;
                frontier.push(FrontierPoint { parent_fraction: *fraction, status, bracket });
            }
            let first = frontier[0];
            axis_tipping.push(AxisTipping {
                factor: JointFactor::OutcomeKernel,
                analytic: factors.kernel_stage(kernel, Some(threshold))?.tipping_fraction,
                status: first.status,
                bracket: first.bracket,
            });
        }
        if joint_box.parent.is_some() {
            let (status, bracket) = outcomes.next().ok_or_else(|| {
                refuse(
                    reason_code!("invalid_argument"),
                    antecedent_core::reason_details::joint_sensitivity::STAGE_ACCOUNTING,
                    "joint sensitivity recorded fewer bracketing outcomes than frontier stages",
                )
            })?;
            axis_tipping.push(AxisTipping {
                factor: JointFactor::SharedParentMarginal,
                analytic: factors.parent_stage(parent, Some(threshold))?.tipping_fraction,
                status,
                bracket,
            });
        }
    }
    let mut canonical = spec.factors.clone();
    canonical.sort_by_key(|bound| bound.factor);
    let receipt = JointSensitivityReceipt {
        method: JOINT_SENSITIVITY_METHOD,
        fraction_box: [kernel, parent],
        tolerance: spec.tolerance,
        limits: spec.limits,
        memory_limit_bytes: budget.memory_limit_bytes(),
        operations_consumed: budget.operations(),
        depth_reached: budget.depth_reached(),
        live_state_bytes: peak_bytes,
        stop,
        explored,
        unevaluated,
    };
    Ok(JointMechanismSensitivityResult {
        query_binding: factors.kernels.query_binding.clone(),
        provider_snapshot: factors.kernels.provider_snapshot.clone(),
        source_regime: factors.kernels.source_regime,
        factors: canonical,
        decision_threshold: spec.decision_threshold,
        baseline,
        range,
        axis_tipping,
        frontier,
        unresolved_detail: stop.map(|_| JOINT_SENSITIVITY_BUDGET_DETAIL),
        receipt,
        interpretation: JOINT_SENSITIVITY_INTERPRETATION,
        inference_claim: ASSUMPTION_RANGE_CLAIM,
        uncertainty: JointSensitivityUncertainty::withheld(),
        sampling: None,
    })
}

/// Conservative endpoint percentile-bootstrap interval.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq)]
pub struct JointSensitivityInterval {
    /// `q_{(1-level)/2}` of the replicate minima.
    pub lower: f64,
    /// `q_{(1+level)/2}` of the replicate maxima.
    pub upper: f64,
    /// Ordinary percentile interval of the replicate baselines (zero deviation).
    pub pointwise_at_zero: (f64, f64),
    /// Nominal level.
    pub level: f64,
    /// [`JOINT_SENSITIVITY_SAMPLING_METHOD`].
    pub method: &'static str,
    /// [`JOINT_SENSITIVITY_COVERAGE_TARGET`].
    pub coverage_target: &'static str,
    /// Requested replicates.
    pub replicates_requested: u32,
    /// Replicates whose range evaluated.
    pub replicates_ok: u32,
    /// Replicates whose draw or range failed.
    pub replicates_failed: u32,
    /// Range baseline (zero deviation) of each evaluated replicate, in draw order.
    pub replicate_baselines: Vec<f64>,
    /// Range minimum over the declared box of each evaluated replicate.
    pub replicate_minima: Vec<f64>,
    /// Range maximum over the declared box of each evaluated replicate.
    pub replicate_maxima: Vec<f64>,
    /// Calibration of the interval, resolved from its construction basis: `calibrated`
    /// inside a current record's measured scope, otherwise the status that names why not.
    /// It annotates the interval and never withholds it.
    pub calibration: antecedent_io_core::contract_section::CalibrationSlotWire,
}

fn interval_calibration(
    data: &ExactTransportData,
    level: f64,
    replicates_ok: u32,
) -> antecedent_io_core::contract_section::CalibrationSlotWire {
    use antecedent_io_core::calibration::{
        CalibrationBasisWire, CalibrationKeyWire, CalibrationScopeWire, capability_interval_slot,
    };
    let rows = data
        .laws()
        .iter()
        .filter_map(|law| law.empirical_counts().map(|counts| counts.iter().sum::<u64>()))
        .min()
        .unwrap_or(0);
    capability_interval_slot(
        "structural.joint_z_transport_sensitivity_interval",
        &CalibrationBasisWire {
            key: CalibrationKeyWire {
                validation: "not_applicable".into(),
                query: "ClassicalTransport".into(),
                graph_class: "Admg".into(),
                structure: "fixed".into(),
                modality: "tabular".into(),
                inference: "Frequentist".into(),
                estimator: "transport.z_joint_sensitivity_endpoint_bootstrap".into(),
                interval_method: "percentile_bootstrap".into(),
                se_kind: "percentile".into(),
                dependence: "iid".into(),
                posterior: String::new(),
                functional: "target_interventional_mean".into(),
                level,
                identification: "point".into(),
            },
            scope: CalibrationScopeWire {
                row_count: rows,
                replicates_ok: Some(replicates_ok),
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
        },
    )
}

/// The closed conservative endpoint bootstrap: each iid row-bootstrap draw of
/// the cited count table is evaluated by the exact joint range, and the
/// interval is `[q_{(1-level)/2}(L*), q_{(1+level)/2}(U*)]`.
///
/// For any fixed true deviation inside the box, `L*_b <= psi*_b <= U*_b`, so
/// the interval contains the pointwise percentile interval of `psi(delta0)`.
/// # Errors
///
/// An invalid spec, a formula or provider refusal on the observed data, fewer
/// than two replicates or cancellation.
#[doc(hidden)]
pub fn joint_sensitivity_bootstrap_interval_internal(
    diagram: &SelectionDiagram,
    functional: &BoundZTransportFunctional,
    data: &ExactTransportData,
    spec: &JointDeviationSpec,
    replicates: u32,
    level: f64,
    ctx: &ExecutionContext,
) -> Result<Result<JointSensitivityInterval, &'static str>, JointSensitivityError> {
    let joint_box = validate_spec(spec)?;
    if !(2..=JOINT_SENSITIVITY_MAX_BOOTSTRAP).contains(&replicates)
        || !level.is_finite()
        || level <= 0.0
        || level >= 1.0
    {
        return Err(refuse(
            reason_code!("route_not_supported"),
            antecedent_core::reason_details::joint_sensitivity::BOUNDS_EXCEEDED,
            format!("{replicates} replicates (2-2000) or level {level} (strictly inside (0, 1))"),
        ));
    }
    let limits = SearchLimits { operations: spec.limits.operations, depth: spec.limits.depth };
    let memory_cap = ctx
        .memory_limit_bytes()
        .map_or(spec.limits.memory_bytes, |hard| hard.min(spec.limits.memory_bytes));
    read_factors(diagram, functional, data, ctx, None, limits, memory_cap)?;
    let draws =
        antecedent_estimate::z_transport_bootstrap_law_draws(functional, data, replicates, ctx)
            .map_err(|error| {
                if ctx.cancellation.is_cancelled() {
                    refuse(
                        reason_code!("transport_budget_cancel"),
                        antecedent_core::reason_details::joint_sensitivity::BUDGET,
                        error.to_string(),
                    )
                } else {
                    refuse(
                        reason_code!("transport_support_failure"),
                        antecedent_core::reason_details::joint_sensitivity::INCOMPLETE_KERNEL,
                        error.to_string(),
                    )
                }
            })?;
    let draws = match draws {
        Ok(draws) => draws,
        Err(reason) => return Ok(Err(reason)),
    };
    let (mut lows, mut highs, mut zeros) = (Vec::new(), Vec::new(), Vec::new());
    let mut failed = 0u32;
    for draw in draws {
        if ctx.cancellation.is_cancelled() {
            return Err(refuse(
                reason_code!("transport_budget_cancel"),
                antecedent_core::reason_details::joint_sensitivity::BUDGET,
                "endpoint bootstrap cancelled",
            ));
        }
        let evaluated = draw.and_then(|draw| {
            let factors =
                read_factors(diagram, functional, &draw, ctx, None, limits, memory_cap).ok()?;
            let range = factors.bounds_at(joint_box.kernel(), joint_box.parent()).ok()?;
            Some((range.minimum, range.maximum, factors.baseline()))
        });
        match evaluated {
            Some((low, high, zero)) => {
                lows.push(low);
                highs.push(high);
                zeros.push(zero);
            }
            None => failed += 1,
        }
    }
    let ok = u32::try_from(lows.len()).unwrap_or(u32::MAX);
    if let Err(reason) =
        antecedent_estimate::ReplicatePolicy::BOOTSTRAP.decide(replicates, ok, failed)
    {
        return Ok(Err(reason));
    }
    let (Some((lower, _)), Some((_, upper)), Some(pointwise_at_zero)) = (
        antecedent_estimate::percentile_interval(&lows, level),
        antecedent_estimate::percentile_interval(&highs, level),
        antecedent_estimate::percentile_interval(&zeros, level),
    ) else {
        return Ok(Err(antecedent_estimate::INTERVAL_NUMERICAL_FAILURE));
    };
    Ok(Ok(JointSensitivityInterval {
        lower,
        upper,
        pointwise_at_zero,
        level,
        method: JOINT_SENSITIVITY_SAMPLING_METHOD,
        coverage_target: JOINT_SENSITIVITY_COVERAGE_TARGET,
        replicates_requested: replicates,
        replicates_ok: ok,
        replicates_failed: failed,
        replicate_baselines: zeros,
        replicate_minima: lows,
        replicate_maxima: highs,
        calibration: interval_calibration(data, level, ok),
    }))
}

#[cfg(test)]
mod kernel_error_tests {
    use super::{ZTransportSensitivityError, kernel_error};

    #[test]
    fn no_budget_cancellation_is_its_own_detail() {
        let error = kernel_error(&ZTransportSensitivityError::Cancelled);
        assert_eq!(error.detail(), antecedent_core::reason_details::joint_sensitivity::CANCELLED);
        assert_eq!(error.reason_code(), "transport_budget_cancel");
        assert_ne!(
            error.detail(),
            antecedent_core::reason_details::joint_sensitivity::INCOMPLETE_KERNEL
        );
    }
}
