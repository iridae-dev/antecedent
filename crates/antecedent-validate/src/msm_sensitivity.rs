//! Marginal sensitivity model (MSM) bounds with a tipping point.
//!
//! Family: Tan (2006) and Zhao, Small and Bhattacharya (2019) marginal sensitivity
//! model for inverse-propensity-weighted effects, specialized to a binary treatment
//! `T`, a discrete adjustment set (finite strata `x`) and exact population-level
//! inputs. There is no sampling in this module: the stratum masses, propensities
//! and outcome laws are supplied as exact quantities, so every number returned is an
//! assumption range or an identified value, never an estimate with an interval.
//!
//! # Definition
//!
//! * **Perturbation scale.** `Lambda >= 1`. The odds of treatment given `(x, Y(t))`
//!   differ from the odds given `x` by a factor in `[1/Lambda, Lambda]`. `Lambda = 1`
//!   is no unmeasured confounding and reproduces the stratified identified value.
//! * **Feasible set.** Write `e(x) = P(T = 1 | x)`, `f1(. | x)` for the outcome law
//!   of the treated and `rho(x, y) = odds(x) / odds(x, y)`. The inverse propensity
//!   weight is `1 / e(x, y) = 1 + (1 / e(x) - 1) rho(x, y)`, so it lies in
//!   `[1 + (1/e - 1)/Lambda, 1 + (1/e - 1) Lambda]`. The identity
//!   `E[1 / e(x, Y(1)) | T = 1, x] = 1 / e(x)` forces `E_{f1}[rho | x] = 1`. The
//!   feasible set per stratum and arm is therefore
//!   `{ rho : 1/Lambda <= rho <= Lambda, E_f[rho] = 1 }`. Equivalently `rho f1` is the
//!   law of `Y(1)` among the untreated, a law whose density ratio to the treated law
//!   lies in `[1/Lambda, Lambda]`. The same set, built on `1 - e(x)` and the control
//!   law `f0`, bounds `Y(0)` among the treated.
//! * **Factor compatibility.** One `Lambda` is shared by every stratum and both
//!   arms. The unobserved laws of the two arms are separate free parameters, so the
//!   bounds of the two arms combine independently.
//! * **Normalization.** The constraint `E_f[rho] = 1` is imposed exactly. This is the
//!   population-exact version; it is not the Hajek (ratio) renormalization of the
//!   sample program, which drops the constraint, enlarges the feasible set and gives
//!   weakly wider, non-sharp population bounds.
//! * **Target.** The average treatment effect `ATE = sum_x P(x) (E[Y(1)|x] - E[Y(0)|x])`
//!   over the supplied strata, which sum to mass one.
//! * **Tipping point.** The smallest `Lambda` in `[1, lambda_max]` at which the
//!   identified-side bound of the ATE reaches a declared threshold: the lower bound
//!   falls to the threshold when the identified ATE is above it, the upper bound rises
//!   to it when the identified ATE is below it. It is found by bisection on a monotone
//!   predicate (the sets nest in `Lambda`); the result reports the tolerance, the
//!   certified bracket `[lower, upper]` (the unresolved region) and `bracketed`.
//!
//! # Sharp bound
//!
//! Fix a stratum and the treated arm: `E[Y(1) | x] = e m + (1 - e) E_{rho f1}[y]` with
//! `m = E_{f1}[y]`, because the treated contribute `e f1` and the untreated
//! `(1 - e) rho f1`. So the bound is a linear program in `rho`:
//! maximize `sum_j q_j rho_j y_j` over `1/Lambda <= rho_j <= Lambda`,
//! `sum_j q_j rho_j = 1`. Write `rho_j = 1/Lambda + s_j` with
//! `0 <= s_j <= Lambda - 1/Lambda` and `sum_j q_j s_j = 1 - 1/Lambda`: a fractional
//! knapsack in which atom `j` has value `y_j` per unit of `q_j s_j`, capacity
//! `q_j (Lambda - 1/Lambda)` and a common budget. The greedy rule (fill the largest
//! `y` first, splitting one atom if needed) is optimal for a fractional knapsack, so
//! the optimum gives `rho = Lambda` on the top probability mass
//! `tau = (1 - 1/Lambda) / (Lambda - 1/Lambda) = 1 / (Lambda + 1)` and `rho = 1/Lambda`
//! elsewhere. With `T_top` the sum of `y q` over that top mass,
//!
//! `U = m + (1 - e)(Lambda - 1/Lambda)(T_top - tau m)`,
//!
//! and the lower bound `L` is the same expression with the bottom mass. Both are
//! attained, hence sharp for the exact constraint set, and nested in `Lambda` because
//! the feasible sets nest (so the bounds widen monotonically and `Lambda = 1` gives
//! `m`). The control arm uses `e` in place of `1 - e`. ATE bounds are
//! `sum_x P(x)(L1 - U0)` and `sum_x P(x)(U1 - L0)`: sharp because the arm and stratum
//! parameters are free independently.
//!
//! Assumption ranges, identified values and sampling intervals stay distinct: the
//! result's `identified` is the `Lambda = 1` value, its grid bounds are an assumption
//! range, and `uncertainty` withholds any sampling interval
//! (`sampling interval: not reported`). A requested sampling composition refuses with
//! `msm_sensitivity.composition_not_supported`. Calibration is `not_measured`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use thiserror::Error;

use antecedent_core::reason_code;

use crate::joint_mechanism_sensitivity::{TippingBracket, TippingStatus};

/// Retired strata cap, no longer read: prepared strata are admitted against the execution's
/// memory limit.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: strata are bounded by the execution's memory limit; removed in 4.0"
)]
pub const MSM_MAX_STRATA: usize = 1 << 20;
/// Retired per-law atom cap, no longer read: atoms are admitted against the execution's memory
/// limit.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: atoms are bounded by the execution's memory limit; removed in 4.0"
)]
pub const MSM_MAX_OUTCOME_ATOMS: usize = 4096;
/// Retired law-cell cap, no longer read: atoms are admitted against the execution's memory
/// limit.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: atoms are bounded by the execution's memory limit; removed in 4.0"
)]
pub const MSM_MAX_LAW_CELLS: usize = 1 << 24;
/// Retired grid-point cap, no longer read: the grid is bounded by the execution's work and
/// memory limits.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: the grid is bounded by the execution's budgets; removed in 4.0"
)]
pub const MSM_MAX_GRID_POINTS: usize = 8192;
/// Retired work cap, no longer read: `grid points x law cells` is charged against the
/// execution's fit work limit.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: work is bounded by the execution's fit work limit; removed in 4.0"
)]
pub const MSM_MAX_WORK: u64 = 1 << 32;
/// Largest admitted `Lambda`. Every `Lambda >= 1` is valid; the bound only keeps
/// `Lambda - 1/Lambda` and `1/(Lambda + 1)` well inside `f64` range.
pub const MSM_MAX_LAMBDA: f64 = 1.0e12;
/// Smallest admitted bisection tolerance.
pub const MSM_MIN_TOLERANCE: f64 = crate::tipping::MIN_TOLERANCE;
/// Largest admitted bisection tolerance.
pub const MSM_MAX_TOLERANCE: f64 = 1e-3;
/// Largest admitted `|sum - 1|` of a stratum-mass vector or an outcome law.
const MSM_UNIT_MASS_TOLERANCE: f64 = 1e-9;
/// Safety cap on bisection iterations (the tolerance bound makes it unreachable).
const MSM_MAX_BISECTIONS: usize = 200;
/// Family identity.
pub const MSM_FAMILY: &str = "marginal_sensitivity_model_ate";
/// Perturbation scale.
pub const MSM_PERTURBATION_SCALE: &str = "lambda_odds_ratio_bound";
/// Normalization statement.
pub const MSM_NORMALIZATION: &str =
    "exact population constraint E[rho]=1 per stratum and arm; not Hajek renormalization";
/// Target statement.
pub const MSM_TARGET: &str = "average_treatment_effect_over_supplied_strata";
/// Optimization method recorded in every result.
pub const MSM_METHOD: &str = "closed-form sharp bounds of the Tan/Zhao-Small-Bhattacharya marginal sensitivity model on finite strata (fractional-knapsack extremum over the top/bottom 1/(Lambda+1) outcome mass); bisection tipping point";
/// Interpretation of the reported range.
pub const MSM_INTERPRETATION: &str = "assumption range over the declared marginal sensitivity set; not a confidence interval and not a sampling interval";
/// The only inference claim the range carries.
pub const MSM_ASSUMPTION_RANGE_CLAIM: &str = "assumption_range";
/// The statement of the withheld sampling interval.
pub const MSM_SAMPLING_STATEMENT: &str = "sampling interval: not reported";
/// Detail of the withheld sampling interval.
pub const MSM_NO_INTERVAL_METHOD: &str =
    antecedent_core::reason_details::msm_sensitivity::NO_INTERVAL_METHOD;

/// A finite-support outcome law (values and probabilities, any order).
#[derive(Clone, Debug, PartialEq)]
pub struct MsmOutcomeLaw {
    /// Finite outcome values.
    pub values: Vec<f64>,
    /// Probabilities, one per value, summing to one.
    pub probabilities: Vec<f64>,
}

/// One stratum of the adjustment set.
#[derive(Clone, Debug, PartialEq)]
pub struct MsmStratum {
    /// Population mass `P(x)` of the stratum.
    pub mass: f64,
    /// Propensity `e(x) = P(T = 1 | x)`, strictly inside `(0, 1)`.
    pub propensity: f64,
    /// Outcome law of the treated in the stratum.
    pub treated: MsmOutcomeLaw,
    /// Outcome law of the untreated in the stratum.
    pub control: MsmOutcomeLaw,
}

/// Analysis settings.
#[derive(Clone, Debug, PartialEq)]
pub struct MsmSensitivitySpec {
    /// Largest `Lambda` of the grid (and of the tipping search); above one.
    pub lambda_max: f64,
    /// Grid points from `1` to `lambda_max`, equally spaced (2 to 1024).
    pub grid_points: usize,
    /// Optional decision threshold of the ATE for the tipping point.
    pub decision_threshold: Option<f64>,
    /// Width at which the tipping bracket is accepted.
    pub tolerance: f64,
    /// A requested sampling composition; always refused.
    pub sampling_composition: Option<String>,
}

impl MsmSensitivitySpec {
    /// A spec up to `lambda_max` with a 17-point grid, no threshold and tolerance `1e-10`.
    #[must_use]
    pub fn new(lambda_max: f64) -> Self {
        Self {
            lambda_max,
            grid_points: 17,
            decision_threshold: None,
            tolerance: 1e-10,
            sampling_composition: None,
        }
    }

    /// The same spec with a decision threshold.
    #[must_use]
    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.decision_threshold = Some(threshold);
        self
    }
}

/// Typed refusal of the MSM contract.
#[derive(Clone, Debug, PartialEq, Error)]
#[error("{detail}: {message}")]
pub struct MsmSensitivityError {
    /// Registered reason code.
    pub code: &'static str,
    /// Namespaced `msm_sensitivity.*` detail.
    pub detail: &'static str,
    /// Human-readable context.
    pub message: String,
}

impl MsmSensitivityError {
    /// Registered reason code.
    #[must_use]
    pub const fn reason_code(&self) -> &'static str {
        self.code
    }

    /// Namespaced detail.
    #[must_use]
    pub const fn detail(&self) -> &'static str {
        self.detail
    }
}

fn refuse(
    code: &'static str,
    detail: &'static str,
    message: impl Into<String>,
) -> MsmSensitivityError {
    MsmSensitivityError { code, detail, message: message.into() }
}

/// ATE bounds at one `Lambda`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MsmPoint {
    /// The perturbation `Lambda`.
    pub lambda: f64,
    /// Sharp lower bound of the ATE.
    pub lower: f64,
    /// Sharp upper bound of the ATE.
    pub upper: f64,
}

/// Which bound the tipping search follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MsmTippingDirection {
    /// The identified ATE is at or above the threshold; the lower bound falls to it.
    LowerBoundFalls,
    /// The identified ATE is below the threshold; the upper bound rises to it.
    UpperBoundRises,
}

impl MsmTippingDirection {
    /// Stable wire name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::LowerBoundFalls => "lower_bound_falls",
            Self::UpperBoundRises => "upper_bound_rises",
        }
    }
}

/// The tipping point of the ATE bound against a threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MsmTipping {
    /// The declared threshold.
    pub threshold: f64,
    /// Which bound is followed.
    pub direction: MsmTippingDirection,
    /// How the search ended (`NotReachedInBox` when `lambda_max` does not reach it).
    pub status: TippingStatus,
    /// Whether the first crossing lies inside the certified bracket (the unresolved
    /// region is `bracket`); false at the origin or when not reached.
    pub bracketed: bool,
    /// Certified bracket in `Lambda`: not reached at `lower`, reached at `upper`.
    pub bracket: Option<TippingBracket>,
    /// Bisection tolerance in `Lambda`.
    pub tolerance: f64,
}

/// Sampling status, distinct from the assumption range. A scientific refusal: the inputs
/// are exact population quantities, so there is no estimation whose sampling an interval
/// could describe (`uncertainty_representation_insufficient`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MsmSensitivityUncertainty {
    /// [`MSM_SAMPLING_STATEMENT`].
    pub sampling_interval: &'static str,
    /// Registered reason code of the withheld interval.
    pub reason_code: &'static str,
    /// [`MSM_NO_INTERVAL_METHOD`].
    pub detail: &'static str,
}

impl MsmSensitivityUncertainty {
    /// The withheld status every result carries.
    #[must_use]
    pub const fn withheld() -> Self {
        Self {
            sampling_interval: MSM_SAMPLING_STATEMENT,
            reason_code: reason_code!("uncertainty_representation_insufficient"),
            detail: MSM_NO_INTERVAL_METHOD,
        }
    }
}

/// Auditable MSM sensitivity of the stratified ATE.
#[derive(Clone, Debug, PartialEq)]
pub struct MsmSensitivityResult {
    /// [`MSM_FAMILY`].
    pub family: &'static str,
    /// [`MSM_PERTURBATION_SCALE`].
    pub perturbation_scale: &'static str,
    /// [`MSM_NORMALIZATION`].
    pub normalization: &'static str,
    /// [`MSM_TARGET`].
    pub target: &'static str,
    /// Identified stratified ATE (the `Lambda = 1` value).
    pub identified: f64,
    /// Largest `Lambda`.
    pub lambda_max: f64,
    /// Bounds on the `Lambda` grid, ascending, first `1`, last `lambda_max`.
    pub grid: Vec<MsmPoint>,
    /// Threshold used for the tipping point, when declared.
    pub decision_threshold: Option<f64>,
    /// Tipping point, when a threshold was declared.
    pub tipping: Option<MsmTipping>,
    /// Bisection tolerance.
    pub tolerance: f64,
    /// Number of strata.
    pub strata: usize,
    /// [`MSM_METHOD`].
    pub method: &'static str,
    /// [`MSM_INTERPRETATION`].
    pub interpretation: &'static str,
    /// Always [`MSM_ASSUMPTION_RANGE_CLAIM`].
    pub inference_claim: &'static str,
    /// Sampling status (withheld).
    pub uncertainty: MsmSensitivityUncertainty,
    /// The finite stratum laws the bounds were computed from.
    pub laws: Vec<MsmStratum>,
}

/// One arm of one stratum, prepared: atoms ascending by value.
struct Arm {
    atoms: Vec<(f64, f64)>,
    mean: f64,
    /// Fraction of the stratum whose potential outcome in this arm is unobserved.
    hidden: f64,
}

struct Prepared {
    mass: f64,
    treated: Arm,
    control: Arm,
}

fn invalid_law(message: &str) -> MsmSensitivityError {
    refuse(
        reason_code!("invalid_argument"),
        antecedent_core::reason_details::msm_sensitivity::OUTCOME_LAW,
        message,
    )
}

fn bounds_exceeded(message: impl Into<String>) -> MsmSensitivityError {
    refuse(
        reason_code!("route_not_supported"),
        antecedent_core::reason_details::msm_sensitivity::BOUNDS_EXCEEDED,
        message,
    )
}

/// Admit `bytes` against the active workflow's memory pool; outside a workflow nothing is
/// charged. The lease is held for as long as the caller keeps it.
fn admit_bytes(
    bytes: Option<u64>,
    what: &str,
) -> Result<Option<antecedent_core::execution::AdmissionLease>, MsmSensitivityError> {
    let Some(bytes) = bytes else {
        return Err(bounds_exceeded(format!("{what} overflow the addressable size")));
    };
    match antecedent_core::numerical_admission::acquire(bytes) {
        None => Ok(None),
        Some(Ok(lease)) => Ok(Some(lease)),
        Some(Err(_)) => Err(bounds_exceeded(format!(
            "{what} need {bytes} bytes, more than the execution's memory limit admits"
        ))),
    }
}

/// Bytes a copy of `strata` holds: the stratum records and both outcome laws' atoms.
fn strata_copy_bytes(strata: &[MsmStratum]) -> Option<u64> {
    let atoms = strata.iter().try_fold(0usize, |total, stratum| {
        let law = |law: &MsmOutcomeLaw| law.values.len().checked_add(law.probabilities.len());
        total.checked_add(law(&stratum.treated)?)?.checked_add(law(&stratum.control)?)
    })?;
    let records = strata.len().checked_mul(size_of::<MsmStratum>())?;
    let bytes = atoms.checked_mul(size_of::<f64>())?.checked_add(records)?;
    u64::try_from(bytes).ok()
}

fn prepare_arm(law: &MsmOutcomeLaw, hidden: f64) -> Result<Arm, MsmSensitivityError> {
    let n = law.values.len();
    if n == 0 || law.probabilities.len() != n {
        return Err(invalid_law(
            "an outcome law needs at least one value with one probability each",
        ));
    }
    if law.values.iter().any(|v| !v.is_finite())
        || law.probabilities.iter().any(|p| !p.is_finite() || *p < 0.0)
    {
        return Err(invalid_law("outcome values must be finite and probabilities nonnegative"));
    }
    let total = law.probabilities.iter().sum::<f64>();
    if (total - 1.0).abs() > MSM_UNIT_MASS_TOLERANCE {
        return Err(invalid_law(&format!("outcome probabilities sum to {total}, not 1")));
    }
    let mut atoms: Vec<(f64, f64)> = Vec::new();
    atoms
        .try_reserve_exact(n)
        .map_err(|_| bounds_exceeded("the outcome law atoms do not fit in memory"))?;
    atoms.extend(law.values.iter().copied().zip(law.probabilities.iter().copied()));
    atoms.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mean = atoms.iter().map(|(y, q)| y * q).sum::<f64>();
    Ok(Arm { atoms, mean, hidden })
}

type Admitted = (Vec<Prepared>, Option<antecedent_core::execution::AdmissionLease>);

fn prepare(strata: &[MsmStratum]) -> Result<Admitted, MsmSensitivityError> {
    if strata.is_empty() {
        return Err(bounds_exceeded("no strata declared; at least one is needed"));
    }
    let cells = strata.iter().try_fold(0usize, |acc, s| {
        acc.checked_add(s.treated.values.len())?.checked_add(s.control.values.len())
    });
    let bytes = cells
        .and_then(|c| c.checked_mul(size_of::<(f64, f64)>()))
        .and_then(|b| {
            strata.len().checked_mul(size_of::<Prepared>()).and_then(|p| b.checked_add(p))
        })
        .and_then(|b| u64::try_from(b).ok());
    let lease = admit_bytes(bytes, "the prepared strata and outcome-law atoms")?;
    let mut total = 0.0;
    let mut prepared = Vec::new();
    prepared
        .try_reserve_exact(strata.len())
        .map_err(|_| bounds_exceeded("the prepared strata do not fit in memory"))?;
    for stratum in strata {
        let e = stratum.propensity;
        if !e.is_finite() || e <= 0.0 || e >= 1.0 {
            return Err(refuse(
                reason_code!("route_not_supported"),
                antecedent_core::reason_details::msm_sensitivity::POSITIVITY,
                format!("propensity {e} is not strictly inside (0, 1); the weights are undefined"),
            ));
        }
        if !stratum.mass.is_finite() || stratum.mass <= 0.0 {
            return Err(refuse(
                reason_code!("invalid_argument"),
                antecedent_core::reason_details::msm_sensitivity::STRATUM_MASS,
                format!("stratum mass {} must be positive and finite", stratum.mass),
            ));
        }
        total += stratum.mass;
        prepared.push(Prepared {
            mass: stratum.mass,
            treated: prepare_arm(&stratum.treated, 1.0 - e)?,
            control: prepare_arm(&stratum.control, e)?,
        });
    }
    if (total - 1.0).abs() > MSM_UNIT_MASS_TOLERANCE {
        return Err(refuse(
            reason_code!("invalid_argument"),
            antecedent_core::reason_details::msm_sensitivity::STRATUM_MASS,
            format!("stratum masses sum to {total}, not 1"),
        ));
    }
    Ok((prepared, lease))
}

/// Sum of `y q` over the first `tau` probability mass of `atoms` (one atom split).
fn mass_sum<'a>(atoms: impl Iterator<Item = &'a (f64, f64)>, tau: f64) -> f64 {
    let mut remaining = tau;
    let mut sum = 0.0;
    for &(value, probability) in atoms {
        if remaining <= 0.0 {
            break;
        }
        let take = probability.min(remaining);
        sum += take * value;
        remaining -= take;
    }
    sum
}

/// Sharp `(lower, upper)` of `E[Y(arm) | x]` at `lambda`.
fn arm_bounds(arm: &Arm, lambda: f64) -> (f64, f64) {
    let spread = lambda - 1.0 / lambda;
    let tau = 1.0 / (lambda + 1.0);
    let top = mass_sum(arm.atoms.iter().rev(), tau);
    let bottom = mass_sum(arm.atoms.iter(), tau);
    let scale = arm.hidden * spread;
    (arm.mean + scale * (bottom - tau * arm.mean), arm.mean + scale * (top - tau * arm.mean))
}

/// Sharp ATE `(lower, upper)` at `lambda`.
fn ate_bounds(prepared: &[Prepared], lambda: f64) -> (f64, f64) {
    let (mut lower, mut upper) = (0.0, 0.0);
    for stratum in prepared {
        let (low1, up1) = arm_bounds(&stratum.treated, lambda);
        let (low0, up0) = arm_bounds(&stratum.control, lambda);
        lower += stratum.mass * (low1 - up0);
        upper += stratum.mass * (up1 - low0);
    }
    (lower, upper)
}

fn check_lambda(lambda: f64) -> Result<(), MsmSensitivityError> {
    if !lambda.is_finite() || lambda < 1.0 {
        return Err(refuse(
            reason_code!("invalid_argument"),
            antecedent_core::reason_details::msm_sensitivity::LAMBDA_BELOW_ONE,
            format!("Lambda {lambda} must be finite and at least 1"),
        ));
    }
    if lambda > MSM_MAX_LAMBDA {
        return Err(refuse(
            reason_code!("route_not_supported"),
            antecedent_core::reason_details::msm_sensitivity::BOUNDS_EXCEEDED,
            format!("Lambda {lambda} exceeds {MSM_MAX_LAMBDA}"),
        ));
    }
    Ok(())
}

fn validate_spec(spec: &MsmSensitivitySpec) -> Result<(), MsmSensitivityError> {
    if let Some(method) = &spec.sampling_composition {
        return Err(refuse(
            reason_code!("route_not_supported"),
            antecedent_core::reason_details::msm_sensitivity::COMPOSITION_NOT_SUPPORTED,
            format!(
                "composing a sampling interval with the assumption range by `{method}` is not supported"
            ),
        ));
    }
    check_lambda(spec.lambda_max)?;
    if spec.lambda_max <= 1.0 {
        return Err(refuse(
            reason_code!("invalid_argument"),
            antecedent_core::reason_details::msm_sensitivity::LAMBDA_RANGE_EMPTY,
            "lambda_max must exceed 1 so the grid spans an assumption range",
        ));
    }
    // A grid needs its two endpoints; the upper end is bounded by the work and memory budgets.
    if spec.grid_points < 2 {
        return Err(bounds_exceeded(format!(
            "{} grid points; at least 2 are needed",
            spec.grid_points
        )));
    }
    if spec.decision_threshold.is_some_and(|t| !t.is_finite()) {
        return Err(refuse(
            reason_code!("invalid_argument"),
            antecedent_core::reason_details::msm_sensitivity::INVALID_THRESHOLD,
            "the decision threshold must be finite",
        ));
    }
    if !spec.tolerance.is_finite()
        || !(MSM_MIN_TOLERANCE..=MSM_MAX_TOLERANCE).contains(&spec.tolerance)
    {
        return Err(refuse(
            reason_code!("invalid_argument"),
            antecedent_core::reason_details::msm_sensitivity::INVALID_TOLERANCE,
            format!("tolerance {} is outside [1e-12, 1e-3]", spec.tolerance),
        ));
    }
    Ok(())
}

/// Sharp ATE bounds of the stratified MSM at one `Lambda`.
///
/// # Errors
///
/// A typed [`MsmSensitivityError`]: `Lambda` below one or not finite
/// (`msm_sensitivity.lambda_below_one`), a propensity outside `(0, 1)`
/// (`msm_sensitivity.positivity`), malformed masses or outcome laws, or exceeded bounds.
pub fn msm_ate_bounds_at(
    strata: &[MsmStratum],
    lambda: f64,
) -> Result<MsmPoint, MsmSensitivityError> {
    check_lambda(lambda)?;
    let (prepared, _lease) = prepare(strata)?;
    let (lower, upper) = ate_bounds(&prepared, lambda);
    Ok(MsmPoint { lambda, lower, upper })
}

fn grid_of(spec: &MsmSensitivitySpec) -> Result<Vec<f64>, MsmSensitivityError> {
    let last = spec.grid_points - 1;
    let mut grid = Vec::new();
    grid.try_reserve_exact(spec.grid_points)
        .map_err(|_| bounds_exceeded("the lambda grid does not fit in memory"))?;
    grid.extend((0..spec.grid_points).map(|j| match j {
        0 => 1.0,
        _ if j == last => spec.lambda_max,
        _ => 1.0 + (spec.lambda_max - 1.0) * j as f64 / last as f64,
    }));
    Ok(grid)
}

fn tipping_of(
    prepared: &[Prepared],
    identified: f64,
    threshold: f64,
    spec: &MsmSensitivitySpec,
) -> MsmTipping {
    let downward = identified >= threshold;
    let reached = |lambda: f64| {
        let (lower, upper) = ate_bounds(prepared, lambda);
        if downward { lower <= threshold } else { upper >= threshold }
    };
    let direction = if downward {
        MsmTippingDirection::LowerBoundFalls
    } else {
        MsmTippingDirection::UpperBoundRises
    };
    let done = |status: TippingStatus, bracket: Option<TippingBracket>| MsmTipping {
        threshold,
        direction,
        status,
        bracketed: status == TippingStatus::Bracketed,
        bracket,
        tolerance: spec.tolerance,
    };
    let crossing = match crate::tipping::first_crossing(
        1.0,
        spec.lambda_max,
        spec.tolerance,
        MSM_MAX_BISECTIONS,
        reached,
        |_| Ok::<(), std::convert::Infallible>(()),
    ) {
        Ok(crossing) => crossing,
        // The hook is infallible; a budget stop is not part of this contract.
        Err(infallible) => match infallible {},
    };
    match crossing {
        crate::tipping::Crossing::AtOrigin => done(
            TippingStatus::ReachedAtOrigin,
            Some(TippingBracket { lower: 1.0, upper: 1.0, iterations: 0 }),
        ),
        crate::tipping::Crossing::NotInInterval => done(TippingStatus::NotReachedInBox, None),
        crate::tipping::Crossing::Bracket { lower, upper, iterations } => {
            done(TippingStatus::Bracketed, Some(TippingBracket { lower, upper, iterations }))
        }
    }
}

/// Marginal sensitivity model bounds of the stratified ATE over a `Lambda` grid, with
/// an optional tipping point against a declared threshold.
///
/// The strata (exact masses, propensities and outcome laws) are validated first;
/// nothing is sampled. Every grid point is the sharp assumption range at that
/// `Lambda`; the ranges nest, so the bounds widen with `Lambda`. A declared sampling
/// composition refuses.
///
/// # Errors
///
/// A typed [`MsmSensitivityError`] carrying its reason code and `msm_sensitivity.*`
/// detail: `composition_not_supported`, `lambda_below_one`, `lambda_range_empty`,
/// `positivity`, `stratum_mass`, `outcome_law`, `invalid_threshold`,
/// `invalid_tolerance` or `bounds_exceeded`.
pub fn msm_ate_sensitivity(
    strata: &[MsmStratum],
    spec: &MsmSensitivitySpec,
) -> Result<MsmSensitivityResult, MsmSensitivityError> {
    validate_spec(spec)?;
    let (prepared, _prepared_lease) = prepare(strata)?;
    let cells: u64 =
        prepared.iter().map(|p| (p.treated.atoms.len() + p.control.atoms.len()) as u64).sum();
    let limit = antecedent_core::numerical_admission::fit_work_limit();
    if cells.saturating_mul(spec.grid_points as u64) > limit {
        return Err(bounds_exceeded(format!(
            "{} grid points over {cells} atoms exceeds the work budget of {limit}",
            spec.grid_points
        )));
    }
    let grid_bytes = spec
        .grid_points
        .checked_mul(size_of::<f64>() + size_of::<MsmPoint>())
        .and_then(|b| u64::try_from(b).ok());
    let _grid_lease = admit_bytes(grid_bytes, "the lambda grid")?;
    // The result keeps a copy of the laws; pay for it before it is made.
    let _laws_lease = admit_bytes(strata_copy_bytes(strata), "the retained outcome laws")?;
    let (identified, _) = ate_bounds(&prepared, 1.0);
    let lambdas = grid_of(spec)?;
    let mut grid = Vec::new();
    grid.try_reserve_exact(lambdas.len())
        .map_err(|_| bounds_exceeded("the lambda grid does not fit in memory"))?;
    grid.extend(lambdas.into_iter().map(|lambda| {
        let (lower, upper) = ate_bounds(&prepared, lambda);
        MsmPoint { lambda, lower, upper }
    }));
    let tipping =
        spec.decision_threshold.map(|threshold| tipping_of(&prepared, identified, threshold, spec));
    Ok(MsmSensitivityResult {
        family: MSM_FAMILY,
        perturbation_scale: MSM_PERTURBATION_SCALE,
        normalization: MSM_NORMALIZATION,
        target: MSM_TARGET,
        identified,
        lambda_max: spec.lambda_max,
        grid,
        decision_threshold: spec.decision_threshold,
        tipping,
        tolerance: spec.tolerance,
        strata: strata.len(),
        method: MSM_METHOD,
        interpretation: MSM_INTERPRETATION,
        inference_claim: MSM_ASSUMPTION_RANGE_CLAIM,
        uncertainty: MsmSensitivityUncertainty::withheld(),
        laws: strata.to_vec(),
    })
}

/// Dirichlet posterior mean of the stratum masses and outcome laws, pushed through
/// [`msm_ate_sensitivity`] at `Lambda = 1`.
///
/// A structural zero in an outcome law stays zero. A tiny concentration stays at the
/// identified stratified average treatment effect. The returned number is that posterior
/// mean. No interval is returned.
///
/// # Errors
///
/// `msm_posterior.non_positive_scale`, `msm_posterior.mapped_prior`,
/// `msm_posterior.external_power_prior`, `msm_posterior.band_not_constructed`,
/// `msm_posterior.empty_law`, or a refusal of the sensitivity engine.
pub fn msm_dirichlet_posterior(
    strata: &[MsmStratum],
    request: antecedent_estimate::posterior_mean::PosteriorRequest,
) -> Result<f64, antecedent_estimate::EstimationError> {
    use antecedent_estimate::posterior_mean::{DirichletNamespace, dirichlet_supported_mean};
    // The updated copy of the strata and the posterior-mean vectors live until the result is
    // read: lease them before they are allocated.
    let _updated_lease = admit_bytes(
        strata_copy_bytes(strata)
            .and_then(|bytes| bytes.checked_add((strata.len() * size_of::<f64>()) as u64)),
        "the posterior strata",
    )
    .map_err(|error| {
        antecedent_estimate::EstimationError::refused(error.code, error.to_string())
    })?;
    let masses: Vec<f64> = strata.iter().map(|stratum| stratum.mass).collect();
    let masses = dirichlet_supported_mean(&masses, request, DirichletNamespace::Msm)?;
    let mut updated = strata.to_vec();
    for (stratum, mass) in updated.iter_mut().zip(masses) {
        stratum.mass = mass;
        stratum.treated.probabilities = dirichlet_supported_mean(
            &stratum.treated.probabilities,
            request,
            DirichletNamespace::Msm,
        )?;
        stratum.control.probabilities = dirichlet_supported_mean(
            &stratum.control.probabilities,
            request,
            DirichletNamespace::Msm,
        )?;
    }
    let spec = MsmSensitivitySpec {
        lambda_max: 1.0 + 1e-8,
        grid_points: 2,
        decision_threshold: None,
        tolerance: 1e-10,
        sampling_composition: None,
    };
    msm_ate_sensitivity(&updated, &spec).map(|result| result.identified).map_err(|error| {
        antecedent_estimate::EstimationError::refused(error.code, error.to_string())
    })
}

#[cfg(test)]
mod lease_tests {
    use super::*;

    fn law() -> MsmOutcomeLaw {
        MsmOutcomeLaw { values: vec![0.0, 1.0], probabilities: vec![0.5, 0.5] }
    }

    fn strata() -> Vec<MsmStratum> {
        vec![MsmStratum { mass: 1.0, propensity: 0.5, treated: law(), control: law() }]
    }

    #[test]
    fn a_copy_of_the_strata_is_charged_at_its_real_size() {
        let bytes = strata_copy_bytes(&strata()).unwrap();
        // Eight atoms of eight bytes and the stratum record.
        assert_eq!(bytes, (8 * size_of::<f64>() + size_of::<MsmStratum>()) as u64);
    }

    #[test]
    fn the_retained_laws_are_leased_and_refused_past_the_memory_limit() {
        let bytes = strata_copy_bytes(&strata()).unwrap();
        let tight =
            antecedent_core::ExecutionContext::for_tests(1).with_memory_limit(Some(bytes - 1));
        let refused = antecedent_core::numerical_admission::with_context(&tight, || {
            admit_bytes(Some(bytes), "the retained outcome laws").map(|lease| lease.is_some())
        });
        assert!(refused.is_err());
        let roomy = antecedent_core::ExecutionContext::for_tests(1).with_memory_limit(Some(bytes));
        let held = antecedent_core::numerical_admission::with_context(&roomy, || {
            admit_bytes(Some(bytes), "the retained outcome laws").map(|lease| lease.is_some())
        });
        assert_eq!(held.unwrap(), true);
    }
}
