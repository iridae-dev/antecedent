//! Semantic contract for observation-conditioned scientific queries.
//!
//! A query that conditions on an observation and one that intervenes are
//! different claims, including when both are computed from the same causal
//! model, and a value read off an instrument is not the construct the
//! instrument measures. This module decides whether a *request* is of the kind
//! the numerical layer may execute at all, and says which request it refused
//! and what declaration would support it. It computes no probability.
//!
//! Refusals are [`ExternalRefusal`]s under the `observation_query` detail
//! namespace, each with a registered reason code and an actionable remedy:
//!
//! - an intervention (or any value that was assigned rather than recorded)
//!   placed in a conditioning slot, and an intervention supplied to a
//!   conditioning query;
//! - a conditional intervention in which a recorded variable is itself
//!   intervened on (the mechanism an intervention removes is set, not
//!   observed); observations of other variables after an intervention are the
//!   composition of the interventional law with conditioning and are admitted;
//! - the recorded value of an indicator used as the construct it measures,
//!   unless a measurement model relating the two is declared and applies in
//!   the request's population, regime and arm;
//! - a level that no admissible evidence reaches, stating the most extreme
//!   value that is reachable;
//! - an interval or a calibrated-probability claim, both not supported.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent_core::measurement_model::{
    ArmBinding, ErrorStructure, MeasurementKind, MeasurementModel, MeasurementParameters,
    RepresentationVersion,
};

use crate::measurement::{check_representation_transfer, model_refusal};
use crate::{ExternalRefusal, MechanismOriginKind};

/// Stage reported by every refusal of this module.
pub const OBSERVATION_QUERY_STAGE: &str = "observe";

/// Which operation a query performs. The tag is part of every claim's
/// identity, so the same variables, levels and model give two distinct claims.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ObservationOperation {
    /// `P(outcome | observed values)`: the observational law, keeping every
    /// association between the observed variables and the outcome.
    Conditioning,
    /// `P(outcome | do(assignment))`: the truncated factorization.
    Intervention,
}

impl ObservationOperation {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Conditioning => "conditioning",
            Self::Intervention => "intervention",
        }
    }
}

/// How a value placed in a slot came to be.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SlotProvenance {
    /// Recorded for a unit: the only value a conditioning slot may hold.
    Recorded,
    /// Assigned by an action or an intervention.
    Assigned,
    /// A what-if value that was never recorded.
    Hypothetical,
}

impl SlotProvenance {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Recorded => "recorded",
            Self::Assigned => "assigned",
            Self::Hypothetical => "hypothetical",
        }
    }
}

/// An indicator whose recorded value is offered about a model variable.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredIndicator {
    /// Stable identity of the recorded column.
    pub indicator_id: String,
    /// What kind of quantity the recorded column is.
    pub kind: MeasurementKind,
    /// The measurement model relating the indicator to the variable. `None`
    /// states that the recorded value is being used as the variable itself,
    /// which is refused.
    pub model: Option<MeasurementModel>,
    /// For a binary indicator, which level of the variable is the positive
    /// class (the one `sensitivity` is the rate for).
    pub positive_level: Option<String>,
    /// The representation the caller expects the indicator in.
    pub representation: RepresentationVersion,
}

/// What a slot's value is a value of.
#[derive(Clone, Debug, PartialEq)]
#[allow(
    clippy::large_enum_variant,
    reason = "a slot is declared once per request and boxing the indicator would change the public variant shape"
)]
pub enum SlotValue {
    /// The model variable itself, recorded without error.
    Direct,
    /// The recorded value of an indicator of the model variable.
    Measured(MeasuredIndicator),
}

/// One value placed in a conditioning slot.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservedSlot {
    /// The model variable the value is about.
    pub variable_id: String,
    /// The level. For a measured value this is the level of the *recorded*
    /// indicator, in the variable's level coding.
    pub level: String,
    /// How the value came to be.
    pub provenance: SlotProvenance,
    /// What the value is a value of.
    pub value: SlotValue,
}

/// A request to be checked before any probability is formed.
#[derive(Clone, Debug)]
pub struct ObservationSlotsRequest<'a> {
    /// The operation the request performs.
    pub operation: ObservationOperation,
    /// The outcome variable.
    pub outcome_id: &'a str,
    /// Values placed in conditioning slots.
    pub conditioning: &'a [ObservedSlot],
    /// `(variable, level)` assignments of `do()`.
    pub interventions: &'a [(String, String)],
}

fn refuse(
    code: &'static str,
    detail: &str,
    offending: impl Into<String>,
    remedy: &'static str,
) -> ExternalRefusal {
    ExternalRefusal::new(code, OBSERVATION_QUERY_STAGE, detail)
        .with_offending(offending)
        .with_remedy(remedy)
}

fn blank(text: &str) -> bool {
    text.trim().is_empty()
}

/// Check the slots of a request.
///
/// # Errors
/// The first failed check, as a coded structured refusal: a blank name; an
/// assigned or hypothetical value (or an intervention) in a conditioning
/// slot; observations and an intervention in one request; a variable assigned
/// twice; the outcome among the assigned variables; an indicator of a kind
/// that is not a proxy; a measured value without a measurement model (the
/// recorded value used as the construct); more than one measured signal.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
)]
#[allow(
    clippy::too_many_lines,
    reason = "a flat sequence of independent slot checks, each with its own coded refusal"
)]
pub fn check_observation_slots(
    request: &ObservationSlotsRequest<'_>,
) -> Result<(), ExternalRefusal> {
    let invalid = antecedent_core::reason_code!("invalid_argument");
    if blank(request.outcome_id) {
        return Err(refuse(
            invalid,
            antecedent_core::reason_details::observation_query::BLANK_FIELD,
            "outcome_id",
            "name the outcome variable",
        ));
    }
    for slot in request.conditioning {
        if blank(&slot.variable_id) || blank(&slot.level) {
            return Err(refuse(
                invalid,
                antecedent_core::reason_details::observation_query::BLANK_FIELD,
                "conditioning",
                "name the variable and the level of every conditioning slot",
            ));
        }
    }
    for slot in request.conditioning {
        if slot.provenance != SlotProvenance::Recorded {
            return Err(ExternalRefusal::new(
                antecedent_core::reason_code!("quantity_semantics_mismatch"),
                OBSERVATION_QUERY_STAGE,
                antecedent_core::reason_details::observation_query::INTERVENTION_IN_CONDITIONING_SLOT,
            )
            .with_offending(slot.variable_id.clone())
            .with_expected(SlotProvenance::Recorded.as_str())
            .with_supplied(slot.provenance.as_str())
            .with_remedy(
                "a conditioning slot holds only values that were recorded; state an assigned value as an intervention (a separate interventional claim), never as an observation",
            ));
        }
    }
    if request.operation == ObservationOperation::Conditioning {
        if let Some((variable, _)) = request.interventions.first() {
            return Err(ExternalRefusal::new(
                antecedent_core::reason_code!("quantity_semantics_mismatch"),
                OBSERVATION_QUERY_STAGE,
                antecedent_core::reason_details::observation_query::INTERVENTION_IN_CONDITIONING_SLOT,
            )
            .with_offending(variable.clone())
            .with_expected(ObservationOperation::Conditioning.as_str())
            .with_supplied(ObservationOperation::Intervention.as_str())
            .with_remedy(
                "an intervention is its own claim: ask for the interventional distribution as an intervention query, and for the conditional distribution as a conditioning query",
            ));
        }
    } else if let Some(slot) = request
        .conditioning
        .iter()
        .find(|slot| request.interventions.iter().any(|(v, _)| *v == slot.variable_id))
    {
        return Err(mixed_conditioning_refusal(&slot.variable_id));
    }
    let mut seen = BTreeSet::new();
    let assigned = request
        .conditioning
        .iter()
        .map(|s| s.variable_id.as_str())
        .chain(request.interventions.iter().map(|(v, _)| v.as_str()));
    for variable in assigned {
        if variable == request.outcome_id {
            return Err(refuse(
                invalid,
                antecedent_core::reason_details::observation_query::OUTCOME_ASSIGNED,
                variable,
                "ask about an outcome that is not itself conditioned on or intervened on",
            ));
        }
        if !seen.insert(variable) {
            return Err(refuse(
                invalid,
                antecedent_core::reason_details::observation_query::REPEATED_SLOT,
                variable,
                "assign each variable at most once",
            ));
        }
    }
    let mut measured = 0_usize;
    for slot in request.conditioning {
        if let SlotValue::Measured(indicator) = &slot.value {
            measured += 1;
            if matches!(
                indicator.kind,
                MeasurementKind::Observed | MeasurementKind::LatentScientific
            ) {
                return Err(refuse(
                    invalid,
                    antecedent_core::reason_details::observation_query::INDICATOR_KIND,
                    indicator.indicator_id.clone(),
                    "a measured value is offered for a noisy, assigned, learned or derived indicator; an error-free recorded value is a direct slot",
                ));
            }
            if indicator.model.is_none() {
                return Err(measured_as_construct(slot, indicator));
            }
        }
    }
    if measured > 1 {
        return Err(refuse(
            antecedent_core::reason_code!("route_not_supported"),
            antecedent_core::reason_details::observation_query::MULTIPLE_MEASURED_SIGNALS,
            "conditioning",
            "condition on one measured signal per query; several indicators need a joint measurement model",
        ));
    }
    Ok(())
}

/// Check a joint observation of several noisy indicators of one construct.
/// The existing one-indicator checker remains unchanged; this additive route
/// requires an explicit measurement-error independence declaration and checks
/// every indicator under the same interventions and direct observations.
///
/// # Errors
/// An invalid indicator, repeated identity, mixed construct or incomplete
/// dependence declaration (the number of slots and indicators is bounded by the evaluation's
/// work and memory admission, not here), plus every refusal of [`check_observation_slots`].
#[allow(clippy::result_large_err, reason = "a scientific refusal is the cold path")]
pub fn check_joint_measured_slots(
    request: &ObservationSlotsRequest<'_>,
    dependence: &str,
) -> Result<(), ExternalRefusal> {
    if dependence != "conditionally_independent_given_construct"
        || request
            .conditioning
            .iter()
            .filter(|slot| matches!(&slot.value, SlotValue::Measured(_)))
            .count()
            < 2
    {
        return Err(refuse(
            antecedent_core::reason_code!("invalid_argument"),
            antecedent_core::reason_details::observation_query::INVALID_DECLARATION,
            "joint measurement",
            "declare at least 2 indicators and conditional independence of their errors given one construct",
        ));
    }
    let mut direct = Vec::new();
    let mut measured = Vec::new();
    for slot in request.conditioning {
        match &slot.value {
            SlotValue::Direct => direct.push(slot.clone()),
            SlotValue::Measured(indicator) => measured.push((slot, indicator)),
        }
    }
    let construct = measured[0].0.variable_id.clone();
    let mut ids = BTreeSet::new();
    for (slot, indicator) in measured {
        if slot.variable_id != construct || !ids.insert(indicator.indicator_id.as_str()) {
            return Err(refuse(
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::observation_query::INVALID_DECLARATION,
                indicator.indicator_id.clone(),
                "name distinct indicators of the same latent construct",
            ));
        }
        let mut one = direct.clone();
        one.push(slot.clone());
        check_observation_slots(&ObservationSlotsRequest {
            operation: request.operation,
            outcome_id: request.outcome_id,
            conditioning: &one,
            interventions: request.interventions,
        })?;
    }
    Ok(())
}

/// The refusal of a variable that is both recorded and intervened on.
#[must_use]
pub fn mixed_conditioning_refusal(variable: &str) -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("route_not_supported"),
        OBSERVATION_QUERY_STAGE,
        antecedent_core::reason_details::observation_query::MIXED_CONDITIONING_AND_INTERVENTION,
    )
    .with_offending(variable.to_owned())
    .with_remedy(
        "an intervention removes the mechanism of the variable it sets, so that variable is set and not observed and cannot also be a recorded value or a measured signal; condition on recorded variables that are not intervened on (a descendant of the intervention carries information about the unobserved causes of the outcome), or ask the interventional claim alone",
    )
}

/// A request with real-valued evidence and interventions, to be checked before
/// any probability is formed. The values are typed: a continuous variable is
/// never conditioned on a level string.
#[derive(Clone, Debug)]
pub struct ContinuousSlotsRequest<'a> {
    /// The operation the request performs.
    pub operation: ObservationOperation,
    /// The outcome variable.
    pub outcome_id: &'a str,
    /// `(variable, value)` recorded without error.
    pub observed: &'a [(String, f64)],
    /// `(variable, value)` assignments of `do()`.
    pub interventions: &'a [(String, f64)],
}

/// Check the evidence of a request on continuous variables.
///
/// # Errors
/// The first failed check, as a coded structured refusal: a blank name; a value
/// that is not finite; an intervention supplied to a conditioning query; the
/// outcome among the assigned variables; a variable assigned twice; a variable
/// both recorded and intervened on.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
)]
pub fn check_continuous_assignments(
    request: &ContinuousSlotsRequest<'_>,
) -> Result<(), ExternalRefusal> {
    let invalid = antecedent_core::reason_code!("invalid_argument");
    if blank(request.outcome_id) {
        return Err(refuse(
            invalid,
            antecedent_core::reason_details::observation_query::BLANK_FIELD,
            "outcome_id",
            "name the outcome variable",
        ));
    }
    for (variable, value) in request.observed.iter().chain(request.interventions) {
        if blank(variable) {
            return Err(refuse(
                invalid,
                antecedent_core::reason_details::observation_query::BLANK_FIELD,
                "continuous",
                "name the variable of every observed value and intervention",
            ));
        }
        if !value.is_finite() {
            return Err(refuse(
                invalid,
                antecedent_core::reason_details::observation_query::VALUE_NOT_FINITE,
                variable.clone(),
                "supply a finite real value",
            ));
        }
    }
    if request.operation == ObservationOperation::Conditioning
        && let Some((variable, _)) = request.interventions.first()
    {
        return Err(ExternalRefusal::new(
                antecedent_core::reason_code!("quantity_semantics_mismatch"),
                OBSERVATION_QUERY_STAGE,
                antecedent_core::reason_details::observation_query::INTERVENTION_IN_CONDITIONING_SLOT,
            )
            .with_offending(variable.clone())
            .with_expected(ObservationOperation::Conditioning.as_str())
            .with_supplied(ObservationOperation::Intervention.as_str())
            .with_remedy(
                "an intervention is its own claim: ask for the interventional distribution as an intervention query, and for the conditional distribution as a conditioning query",
            ));
    }
    let mut seen = BTreeSet::new();
    for variable in request
        .observed
        .iter()
        .map(|(v, _)| v.as_str())
        .chain(request.interventions.iter().map(|(v, _)| v.as_str()))
    {
        if variable == request.outcome_id {
            return Err(refuse(
                invalid,
                antecedent_core::reason_details::observation_query::OUTCOME_ASSIGNED,
                variable,
                "ask about an outcome that is not itself conditioned on or intervened on",
            ));
        }
        if !seen.insert(variable) {
            let intervened = request.interventions.iter().any(|(v, _)| v == variable);
            let observed = request.observed.iter().any(|(v, _)| v == variable);
            if intervened && observed {
                return Err(mixed_conditioning_refusal(variable));
            }
            return Err(refuse(
                invalid,
                antecedent_core::reason_details::observation_query::REPEATED_SLOT,
                variable,
                "assign each variable at most once",
            ));
        }
    }
    Ok(())
}

// ------------------------------------------------------- aggregate and interval evidence

/// A named linear functional of named variables: `sum_j weight_j * variable_j`. A sum, a mean
/// and an end-of-window value over declared periods are all of this one form; the periods are
/// the variables the caller names, in the order it names them.
#[derive(Clone, Debug, PartialEq)]
pub struct ContinuousAggregate {
    /// The name of the aggregate, unique among the evidence of one request.
    pub name: String,
    /// The `(variable, weight)` terms. A variable appears once; a weight is finite and not zero.
    pub terms: Vec<(String, f64)>,
}

impl ContinuousAggregate {
    /// The sum of `variables` under `name`.
    #[must_use]
    pub fn sum<S: AsRef<str>>(name: impl Into<String>, variables: &[S]) -> Self {
        Self {
            name: name.into(),
            terms: variables.iter().map(|v| (v.as_ref().to_owned(), 1.0)).collect(),
        }
    }

    /// The mean of `variables` under `name`: every weight is `1 / variables.len()`.
    #[must_use]
    pub fn mean<S: AsRef<str>>(name: impl Into<String>, variables: &[S]) -> Self {
        let weight = 1.0 / variables.len().max(1) as f64;
        Self {
            name: name.into(),
            terms: variables.iter().map(|v| (v.as_ref().to_owned(), weight)).collect(),
        }
    }

    /// A weighted combination of variables under `name`.
    #[must_use]
    pub fn weighted(name: impl Into<String>, terms: Vec<(String, f64)>) -> Self {
        Self { name: name.into(), terms }
    }

    /// The single variable `variable`, named by it: an interval on one variable is an interval
    /// on this aggregate.
    #[must_use]
    pub fn of_variable(variable: &str) -> Self {
        Self { name: variable.to_owned(), terms: vec![(variable.to_owned(), 1.0)] }
    }
}

/// Evidence on a linear aggregate of a continuous joint law.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum AggregateEvidence {
    /// The aggregate was recorded at `value`, with an optional observation-noise variance. No
    /// noise states an exact recording.
    Value {
        /// The aggregate.
        aggregate: ContinuousAggregate,
        /// The recorded value.
        value: f64,
        /// The variance of the recording error, finite and not negative.
        noise_variance: Option<f64>,
    },
    /// The aggregate lies in `[lower, upper]`; a bound may be infinite.
    Interval {
        /// The aggregate.
        aggregate: ContinuousAggregate,
        /// The lower bound.
        lower: f64,
        /// The upper bound.
        upper: f64,
    },
}

impl AggregateEvidence {
    /// The aggregate the evidence is about.
    #[must_use]
    pub const fn aggregate(&self) -> &ContinuousAggregate {
        match self {
            Self::Value { aggregate, .. } | Self::Interval { aggregate, .. } => aggregate,
        }
    }
}

/// A request with single-variable values, aggregate values and intervals, to be checked before
/// any probability is formed.
#[derive(Clone, Debug)]
pub struct ContinuousEvidenceRequest<'a> {
    /// The single-variable values and interventions, checked as by
    /// [`check_continuous_assignments`].
    pub assignments: ContinuousSlotsRequest<'a>,
    /// The aggregate values and intervals.
    pub aggregates: &'a [AggregateEvidence],
    /// The variables of the law the evidence is about; `None` leaves unknown names to the
    /// evaluator.
    pub variables: Option<&'a [String]>,
}

/// The terms of an aggregate as a sorted, comparable signature.
fn aggregate_signature(terms: &[(String, f64)]) -> Vec<(&str, u64)> {
    let mut signature: Vec<(&str, u64)> =
        terms.iter().map(|(v, w)| (v.as_str(), w.to_bits())).collect();
    signature.sort_unstable();
    signature
}

/// Check the aggregate evidence of a request together with its single-variable values.
///
/// # Errors
/// The first failed check, as a coded structured refusal: every refusal of
/// [`check_continuous_assignments`]; a blank aggregate or variable name; an aggregate with no
/// terms, a repeated term, or a weight that is zero or not finite; a name used by two pieces of
/// evidence (a single-variable value counts under its variable's name); two pieces of evidence
/// about the same functional (a value and an interval, or two intervals, would restate or
/// contradict one another); a variable the law does not have; a value that is not finite; a
/// noise variance that is negative or not finite; an interval that is empty or not a number.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
)]
#[allow(
    clippy::too_many_lines,
    reason = "a flat sequence of independent evidence checks, each with its own coded refusal"
)]
#[allow(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "a bound that is not a number must be refused with the empty interval"
)]
pub fn check_continuous_evidence(
    request: &ContinuousEvidenceRequest<'_>,
) -> Result<(), ExternalRefusal> {
    check_continuous_assignments(&request.assignments)?;
    let invalid = antecedent_core::reason_code!("invalid_argument");
    let mut names: BTreeSet<&str> =
        request.assignments.observed.iter().map(|(v, _)| v.as_str()).collect();
    let single_weight = 1.0_f64.to_bits();
    let mut signatures: BTreeSet<Vec<(&str, u64)>> = request
        .assignments
        .observed
        .iter()
        .map(|(v, _)| vec![(v.as_str(), single_weight)])
        .collect();
    for evidence in request.aggregates {
        let aggregate = evidence.aggregate();
        if blank(&aggregate.name) {
            return Err(refuse(
                invalid,
                antecedent_core::reason_details::observation_query::BLANK_FIELD,
                "aggregate",
                "name every aggregate",
            ));
        }
        if aggregate.terms.is_empty() {
            return Err(refuse(
                invalid,
                antecedent_core::reason_details::observation_query::INVALID_DECLARATION,
                aggregate.name.clone(),
                "an aggregate combines at least one variable",
            ));
        }
        if !names.insert(aggregate.name.as_str()) {
            return Err(refuse(
                invalid,
                antecedent_core::reason_details::observation_query::REPEATED_SLOT,
                aggregate.name.clone(),
                "give each piece of evidence its own name and state each aggregate once",
            ));
        }
        let mut variables = BTreeSet::new();
        for (variable, weight) in &aggregate.terms {
            if blank(variable) {
                return Err(refuse(
                    invalid,
                    antecedent_core::reason_details::observation_query::BLANK_FIELD,
                    aggregate.name.clone(),
                    "name the variable of every term of an aggregate",
                ));
            }
            if !weight.is_finite() {
                return Err(refuse(
                    invalid,
                    antecedent_core::reason_details::observation_query::VALUE_NOT_FINITE,
                    format!("{}:{variable}", aggregate.name),
                    "supply a finite weight",
                ));
            }
            if weight.abs() <= 0.0 {
                return Err(refuse(
                    invalid,
                    antecedent_core::reason_details::observation_query::INVALID_DECLARATION,
                    format!("{}:{variable}", aggregate.name),
                    "omit a term of weight zero",
                ));
            }
            if !variables.insert(variable.as_str()) {
                return Err(refuse(
                    invalid,
                    antecedent_core::reason_details::observation_query::REPEATED_SLOT,
                    format!("{}:{variable}", aggregate.name),
                    "name each variable once in an aggregate and combine its weights",
                ));
            }
            if let Some(known) = request.variables
                && !known.iter().any(|k| k == variable)
            {
                return Err(refuse(
                    antecedent_core::reason_code!("unknown_variable"),
                    antecedent_core::reason_details::observation_query::UNKNOWN_VARIABLE,
                    variable.clone(),
                    "name a variable of the composed model",
                ));
            }
        }
        if !signatures.insert(aggregate_signature(&aggregate.terms)) {
            return Err(refuse(
                invalid,
                antecedent_core::reason_details::observation_query::REPEATED_SLOT,
                aggregate.name.clone(),
                "this functional already carries evidence; state it once, with the intersection of its intervals",
            ));
        }
        match evidence {
            AggregateEvidence::Value { value, noise_variance, .. } => {
                if !value.is_finite() {
                    return Err(refuse(
                        invalid,
                        antecedent_core::reason_details::observation_query::VALUE_NOT_FINITE,
                        aggregate.name.clone(),
                        "supply a finite real value",
                    ));
                }
                if let Some(noise) = noise_variance
                    && (!noise.is_finite() || *noise < 0.0)
                {
                    return Err(refuse(
                        invalid,
                        antecedent_core::reason_details::observation_query::INVALID_DECLARATION,
                        aggregate.name.clone(),
                        "declare the observation noise as a finite, non-negative variance",
                    ));
                }
            }
            AggregateEvidence::Interval { lower, upper, .. } => {
                if !(lower < upper) {
                    return Err(refuse(
                        invalid,
                        antecedent_core::reason_details::observation_query::INVALID_INTERVAL,
                        aggregate.name.clone(),
                        "state an interval with its lower bound below its upper bound",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn measured_as_construct(slot: &ObservedSlot, indicator: &MeasuredIndicator) -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("proxy_offered_as_construct"),
        OBSERVATION_QUERY_STAGE,
        antecedent_core::reason_details::observation_query::MEASURED_AS_CONSTRUCT,
    )
    .with_offending(slot.variable_id.clone())
    .with_supplied(format!("{}:{}", indicator.kind.as_str(), indicator.indicator_id))
    .with_expected(MeasurementKind::LatentScientific.as_str())
    .with_remedy(
        "declare a measurement model (a confusion matrix or reliability) relating the recorded indicator to the construct and condition on the indicator through it, or ask the question about the recorded indicator itself",
    )
}

/// Population, regime and arm a query is about.
#[derive(Clone, Copy, Debug)]
pub struct ObservationContext<'a> {
    /// Population the query is about.
    pub population_id: &'a str,
    /// Regime the query is about.
    pub regime_id: &'a str,
    /// Arm the query is about; `None` for all arms.
    pub arm_id: Option<&'a str>,
}

fn mismatch(detail: &str, expected: &str, supplied: &str) -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("measurement_binding_mismatch"),
        OBSERVATION_QUERY_STAGE,
        detail,
    )
    .with_expected(expected)
    .with_supplied(supplied)
    .with_remedy(
        "establish the measurement model for this population, regime and arm, or declare the invariance premise under a transport contract",
    )
}

/// `P(recorded indicator value | construct = level)` for every level of the
/// construct, aligned with `construct_levels`.
///
/// This is the likelihood the Bayes inversion needs. It exists only for a
/// measured slot whose measurement model is non-differential, is declared for
/// exactly this construct and indicator, applies in the request's population,
/// regime and arm and representation, and is a binary-misclassification or
/// categorical-confusion route.
///
/// # Errors
/// A measured value without a model (the recorded value used as the
/// construct); a malformed model; a different indicator, construct,
/// population, regime, arm or representation; error declared to differ by
/// arm, population or time; a route with no confusion matrix; levels that do
/// not match the model's.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
)]
pub fn measured_likelihood(
    slot: &ObservedSlot,
    construct_levels: &[String],
    context: &ObservationContext<'_>,
) -> Result<Vec<f64>, ExternalRefusal> {
    let SlotValue::Measured(indicator) = &slot.value else {
        return Err(refuse(
            antecedent_core::reason_code!("invalid_argument"),
            antecedent_core::reason_details::observation_query::INDICATOR_KIND,
            slot.variable_id.clone(),
            "only a measured slot has an indicator likelihood",
        ));
    };
    let Some(model) = &indicator.model else {
        return Err(measured_as_construct(slot, indicator));
    };
    model.validate().map_err(|error| model_refusal(&error))?;
    if indicator.indicator_id != model.indicator.id {
        return Err(mismatch(
            antecedent_core::reason_details::observation_query::INDICATOR_MISMATCH,
            &model.indicator.id,
            &indicator.indicator_id,
        ));
    }
    if slot.variable_id != model.construct.id {
        return Err(mismatch(
            antecedent_core::reason_details::observation_query::CONSTRUCT_MISMATCH,
            &model.construct.id,
            &slot.variable_id,
        ));
    }
    if context.population_id != model.binding.population_id {
        return Err(mismatch(
            antecedent_core::reason_details::observation_query::POPULATION_MISMATCH,
            &model.binding.population_id,
            context.population_id,
        ));
    }
    if context.regime_id != model.binding.regime_id {
        return Err(mismatch(
            antecedent_core::reason_details::observation_query::REGIME_MISMATCH,
            &model.binding.regime_id,
            context.regime_id,
        ));
    }
    if let ArmBinding::Arm(bound) = &model.binding.arm
        && context.arm_id != Some(bound.as_str())
    {
        return Err(mismatch(
            antecedent_core::reason_details::observation_query::ARM_MISMATCH,
            bound,
            context.arm_id.unwrap_or("all_arms"),
        ));
    }
    check_representation_transfer(
        &model.representation,
        &indicator.representation,
        None,
        false,
        model.indicator.kind,
    )?;
    if model.structure != ErrorStructure::NonDifferential {
        return Err(ExternalRefusal::new(
            antecedent_core::reason_code!("differential_error_not_pooled"),
            OBSERVATION_QUERY_STAGE,
            antecedent_core::reason_details::observation_query::DIFFERENTIAL_ERROR_UNSUPPORTED,
        )
        .with_offending(indicator.indicator_id.clone())
        .with_remedy(
            "the Bayes inversion assumes error independent of every other variable given the construct; error that differs by arm, population or time has no bounded conditioning route",
        ));
    }
    if !construct_levels.iter().any(|l| l == &slot.level) {
        return Err(refuse(
            antecedent_core::reason_code!("invalid_argument"),
            antecedent_core::reason_details::observation_query::UNKNOWN_LEVEL,
            slot.level.clone(),
            "name a recorded level in the construct's level coding",
        ));
    }
    match &model.parameters {
        MeasurementParameters::Binary { rates, .. } => {
            binary_likelihood(slot, indicator, construct_levels, rates)
        }
        MeasurementParameters::Categorical { levels, confusion, .. } => {
            categorical_likelihood(slot, construct_levels, levels, confusion)
        }
        _ => Err(ExternalRefusal::new(
            antecedent_core::reason_code!("route_not_supported"),
            OBSERVATION_QUERY_STAGE,
            antecedent_core::reason_details::observation_query::MEASUREMENT_ROUTE,
        )
        .with_supplied(model.route.as_str())
        .with_remedy(
            "conditioning on a measured signal needs a confusion matrix: declare a binary-misclassification or categorical-confusion measurement model",
        )),
    }
}

#[allow(
    clippy::result_large_err,
    reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
)]
fn binary_likelihood(
    slot: &ObservedSlot,
    indicator: &MeasuredIndicator,
    construct_levels: &[String],
    rates: &[antecedent_core::measurement_model::BinaryArmRates],
) -> Result<Vec<f64>, ExternalRefusal> {
    let invalid = antecedent_core::reason_code!("invalid_argument");
    let Some(positive) = indicator.positive_level.as_deref() else {
        return Err(refuse(
            invalid,
            antecedent_core::reason_details::observation_query::POSITIVE_LEVEL,
            indicator.indicator_id.clone(),
            "declare which level of the construct is the positive class the sensitivity refers to",
        ));
    };
    if construct_levels.len() != 2 || !construct_levels.iter().any(|l| l == positive) {
        return Err(refuse(
            invalid,
            antecedent_core::reason_details::observation_query::POSITIVE_LEVEL,
            positive.to_owned(),
            "a binary indicator needs a construct with exactly two levels, one of them the declared positive level",
        ));
    }
    let Some(rate) = rates.first() else {
        return Err(refuse(
            invalid,
            antecedent_core::reason_details::observation_query::INVALID_DECLARATION,
            indicator.indicator_id.clone(),
            "the binary model carries no sensitivity and specificity",
        ));
    };
    let observed_positive = slot.level == positive;
    Ok(construct_levels
        .iter()
        .map(|level| {
            let truly_positive = level == positive;
            match (observed_positive, truly_positive) {
                (true, true) => rate.sensitivity,
                (false, true) => 1.0 - rate.sensitivity,
                (true, false) => 1.0 - rate.specificity,
                (false, false) => rate.specificity,
            }
        })
        .collect())
}

#[allow(
    clippy::result_large_err,
    reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
)]
fn categorical_likelihood(
    slot: &ObservedSlot,
    construct_levels: &[String],
    model_levels: &[String],
    confusion: &[f64],
) -> Result<Vec<f64>, ExternalRefusal> {
    let k = model_levels.len();
    let same_set =
        construct_levels.len() == k && construct_levels.iter().all(|l| model_levels.contains(l));
    if !same_set {
        return Err(mismatch(
            antecedent_core::reason_details::observation_query::CONSTRUCT_MISMATCH,
            &model_levels.join(","),
            &construct_levels.join(","),
        ));
    }
    let Some(observed) = model_levels.iter().position(|l| l == &slot.level) else {
        return Err(refuse(
            antecedent_core::reason_code!("invalid_argument"),
            antecedent_core::reason_details::observation_query::UNKNOWN_LEVEL,
            slot.level.clone(),
            "name a recorded level in the confusion model's level coding",
        ));
    };
    // Row-major [observed][true].
    Ok(construct_levels
        .iter()
        .map(|level| {
            let truth = model_levels.iter().position(|l| l == level).unwrap_or(0);
            confusion[observed * k + truth]
        })
        .collect())
}

// ------------------------------------------------------------ unsupported routes

/// The refusal of a sampling interval for the value of a declared model: its posterior
/// probability is an exact number with no sampling distribution. A probability computed
/// from tables fitted to counts has its own measured interval route.
#[must_use]
pub fn interval_refusal() -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("uncertainty_representation_insufficient"),
        OBSERVATION_QUERY_STAGE,
        antecedent_core::reason_details::observation_query::DECLARED_MODEL_HAS_NO_SAMPLING_INTERVAL,
    )
    .with_remedy(
        "a declared model's posterior probability is an exact number with no sampling distribution, so it has no sampling interval; for a probability computed from tables fitted to counts, request the count-fitted interval, which reports posterior quantiles bound to a currently attesting coverage record",
    )
}

/// The refusal of a calibration claim for a posterior or decision probability.
#[must_use]
pub fn calibration_refusal() -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("uncertainty_representation_insufficient"),
        OBSERVATION_QUERY_STAGE,
        antecedent_core::reason_details::observation_query::NO_CALIBRATED_PROBABILITY,
    )
    .with_remedy(
        "a declared model's probability is an exact number and makes no claim about how often it is right; a probability computed from tables fitted to counts is reported with posterior quantiles only through the count-fitted interval, bound to a currently attesting whole-method coverage record",
    )
}

/// The refusal of a level that no admissible evidence reaches, stating the
/// most extreme reachable value (a supremum when raising, an infimum when
/// lowering) and why it is the limit.
#[must_use]
pub fn level_unreachable_refusal(
    level: f64,
    extremum: f64,
    direction: &str,
    bound: &str,
) -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("evidence_cannot_reach_level"),
        OBSERVATION_QUERY_STAGE,
        antecedent_core::reason_details::observation_query::LEVEL_UNREACHABLE,
    )
    .with_offending(format!("{direction}:{bound}"))
    .with_expected(format!("{level}"))
    .with_supplied(format!("{extremum}"))
    .with_remedy(
        "state a level inside the reachable range, supply a signal with a larger likelihood ratio, or allow more observations",
    )
}

/// The refusal of conditioning on evidence the model gives probability zero.
#[must_use]
pub fn zero_probability_evidence_refusal() -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("invalid_argument"),
        OBSERVATION_QUERY_STAGE,
        antecedent_core::reason_details::observation_query::ZERO_PROBABILITY_EVIDENCE,
    )
    .with_remedy(
        "condition on values the declared model gives positive probability, or revise the model's support",
    )
}

/// How an observation-conditioned value is to be read.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum InferenceBasis {
    /// Exact given a model the analyst declared: a statement about the
    /// declared model, not about any sample.
    DeclaredModel,
    /// Computed from a model fitted to a sample (or supplied by an external
    /// provider): a point value with no coverage or calibration claim.
    SampleFittedPointOnly,
}

impl InferenceBasis {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeclaredModel => "exact_given_declared_model",
            Self::SampleFittedPointOnly => "point_only_sample_fitted",
        }
    }

    /// The basis implied by the origins of the mechanisms behind a value:
    /// declared only when every mechanism was written down by the analyst.
    #[must_use]
    pub fn from_origins(origins: &[MechanismOriginKind]) -> Self {
        if origins.iter().all(|o| *o == MechanismOriginKind::Declared) {
            Self::DeclaredModel
        } else {
            Self::SampleFittedPointOnly
        }
    }
}

#[cfg(test)]
mod tests {
    use antecedent_core::measurement_model::{
        BinaryArmRates, MeasurementBinding, MeasurementRoute, MeasurementVariable,
        ParameterEvidence,
    };

    use super::*;

    fn representation() -> RepresentationVersion {
        RepresentationVersion { coordinate_system_id: "assay".into(), version: 1 }
    }

    fn binary_model() -> MeasurementModel {
        MeasurementModel {
            model_id: "assay-validation".into(),
            route: MeasurementRoute::BinaryMisclassification,
            indicator: MeasurementVariable {
                id: "test_result".into(),
                kind: MeasurementKind::NoisyMisclassified,
                units: "binary".into(),
            },
            construct: MeasurementVariable {
                id: "disease".into(),
                kind: MeasurementKind::LatentScientific,
                units: "binary".into(),
            },
            binding: MeasurementBinding {
                population_id: "clinic".into(),
                regime_id: "observational".into(),
                arm: ArmBinding::AllArms,
            },
            structure: ErrorStructure::NonDifferential,
            parameters: MeasurementParameters::Binary {
                rates: vec![BinaryArmRates {
                    arm_id: None,
                    sensitivity: 0.9,
                    specificity: 0.8,
                    sensitivity_variance: 0.0,
                    specificity_variance: 0.0,
                }],
                min_youden: 0.1,
            },
            representation: representation(),
            evidence: ParameterEvidence::Declared { declarer: "lab".into() },
        }
    }

    fn measured_slot(model: Option<MeasurementModel>, level: &str) -> ObservedSlot {
        ObservedSlot {
            variable_id: "disease".into(),
            level: level.into(),
            provenance: SlotProvenance::Recorded,
            value: SlotValue::Measured(MeasuredIndicator {
                indicator_id: "test_result".into(),
                kind: MeasurementKind::NoisyMisclassified,
                model,
                positive_level: Some("1".into()),
                representation: representation(),
            }),
        }
    }

    fn direct(variable: &str, level: &str, provenance: SlotProvenance) -> ObservedSlot {
        ObservedSlot {
            variable_id: variable.into(),
            level: level.into(),
            provenance,
            value: SlotValue::Direct,
        }
    }

    fn levels() -> Vec<String> {
        vec!["0".into(), "1".into()]
    }

    const CONTEXT: ObservationContext<'static> =
        ObservationContext { population_id: "clinic", regime_id: "observational", arm_id: None };

    fn conditioning(slots: &[ObservedSlot]) -> ObservationSlotsRequest<'_> {
        ObservationSlotsRequest {
            operation: ObservationOperation::Conditioning,
            outcome_id: "outcome",
            conditioning: slots,
            interventions: &[],
        }
    }

    #[test]
    fn recorded_values_pass_and_an_assigned_value_is_an_intervention_in_a_conditioning_slot() {
        let ok = [direct("signal", "1", SlotProvenance::Recorded)];
        assert!(check_observation_slots(&conditioning(&ok)).is_ok());

        for provenance in [SlotProvenance::Assigned, SlotProvenance::Hypothetical] {
            let smuggled = [direct("signal", "1", provenance)];
            let refusal = check_observation_slots(&conditioning(&smuggled)).unwrap_err();
            assert_eq!(refusal.code, "quantity_semantics_mismatch");
            assert_eq!(
                refusal.detail,
                antecedent_core::reason_details::observation_query::INTERVENTION_IN_CONDITIONING_SLOT
            );
            assert_eq!(refusal.offending.as_deref(), Some("signal"));
            assert_eq!(refusal.supplied.as_deref(), Some(provenance.as_str()));
            assert!(refusal.remedy.is_some());
            assert!(refusal.validate().is_ok());
        }
    }

    #[test]
    fn an_intervention_supplied_to_a_conditioning_query_is_refused_and_an_intervened_variable_cannot_be_observed()
     {
        let interventions = [("signal".to_owned(), "1".to_owned())];
        let request = ObservationSlotsRequest {
            operation: ObservationOperation::Conditioning,
            outcome_id: "outcome",
            conditioning: &[],
            interventions: &interventions,
        };
        let refusal = check_observation_slots(&request).unwrap_err();
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::observation_query::INTERVENTION_IN_CONDITIONING_SLOT
        );
        assert_eq!(refusal.supplied.as_deref(), Some("intervention"));

        // Observations of other variables after an intervention are the interventional
        // law conditioned on them.
        let observed = [direct("other", "0", SlotProvenance::Recorded)];
        let mixed = ObservationSlotsRequest {
            operation: ObservationOperation::Intervention,
            outcome_id: "outcome",
            conditioning: &observed,
            interventions: &interventions,
        };
        assert!(check_observation_slots(&mixed).is_ok());

        // A variable cannot be both recorded and set.
        let set_and_seen = [direct("signal", "1", SlotProvenance::Recorded)];
        let both = ObservationSlotsRequest {
            operation: ObservationOperation::Intervention,
            outcome_id: "outcome",
            conditioning: &set_and_seen,
            interventions: &interventions,
        };
        let refusal = check_observation_slots(&both).unwrap_err();
        assert_eq!(refusal.code, "route_not_supported");
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::observation_query::MIXED_CONDITIONING_AND_INTERVENTION
        );
        assert!(refusal.remedy.is_some());

        let alone = ObservationSlotsRequest {
            operation: ObservationOperation::Intervention,
            outcome_id: "outcome",
            conditioning: &[],
            interventions: &interventions,
        };
        assert!(check_observation_slots(&alone).is_ok());
    }

    #[test]
    fn continuous_evidence_is_typed_and_checked() {
        let observed = [("x".to_owned(), 1.5)];
        let interventions = [("s".to_owned(), 2.0)];
        let ok = ContinuousSlotsRequest {
            operation: ObservationOperation::Intervention,
            outcome_id: "y",
            observed: &observed,
            interventions: &interventions,
        };
        assert!(check_continuous_assignments(&ok).is_ok());

        let nan = [("x".to_owned(), f64::NAN)];
        let refusal =
            check_continuous_assignments(&ContinuousSlotsRequest { observed: &nan, ..ok.clone() })
                .unwrap_err();
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::observation_query::VALUE_NOT_FINITE
        );

        let both = [("s".to_owned(), 0.0)];
        let refusal =
            check_continuous_assignments(&ContinuousSlotsRequest { observed: &both, ..ok.clone() })
                .unwrap_err();
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::observation_query::MIXED_CONDITIONING_AND_INTERVENTION
        );

        let refusal = check_continuous_assignments(&ContinuousSlotsRequest {
            operation: ObservationOperation::Conditioning,
            ..ok.clone()
        })
        .unwrap_err();
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::observation_query::INTERVENTION_IN_CONDITIONING_SLOT
        );

        let outcome = [("y".to_owned(), 0.0)];
        let refusal =
            check_continuous_assignments(&ContinuousSlotsRequest { observed: &outcome, ..ok })
                .unwrap_err();
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::observation_query::OUTCOME_ASSIGNED
        );
    }

    fn evidence_request<'a>(
        aggregates: &'a [AggregateEvidence],
        observed: &'a [(String, f64)],
        variables: &'a [String],
    ) -> ContinuousEvidenceRequest<'a> {
        ContinuousEvidenceRequest {
            assignments: ContinuousSlotsRequest {
                operation: ObservationOperation::Conditioning,
                outcome_id: "y",
                observed,
                interventions: &[],
            },
            aggregates,
            variables: Some(variables),
        }
    }

    fn period_names() -> Vec<String> {
        ["x1", "x2", "x3", "x4", "y"].iter().map(|v| (*v).to_owned()).collect()
    }

    #[test]
    fn aggregate_values_and_intervals_over_named_periods_are_checked() {
        let variables = period_names();
        let periods = ["x1", "x2", "x3", "x4"];
        let ok = [
            AggregateEvidence::Value {
                aggregate: ContinuousAggregate::sum("total", &periods),
                value: 10.0,
                noise_variance: Some(0.5),
            },
            AggregateEvidence::Interval {
                aggregate: ContinuousAggregate::of_variable("x2"),
                lower: 0.0,
                upper: f64::INFINITY,
            },
        ];
        assert!(check_continuous_evidence(&evidence_request(&ok, &[], &variables)).is_ok());
        let mean = ContinuousAggregate::mean("average", &periods);
        assert!(mean.terms.iter().all(|(_, w)| w.to_bits() == 0.25_f64.to_bits()));
    }

    #[test]
    fn inconsistent_duplicated_or_unknown_aggregate_evidence_is_refused() {
        let variables = period_names();
        let periods = ["x1", "x2"];
        let value = |name: &str, terms: &[&str], noise: Option<f64>| AggregateEvidence::Value {
            aggregate: ContinuousAggregate::sum(name, terms),
            value: 1.0,
            noise_variance: noise,
        };
        let detail = |aggregates: &[AggregateEvidence], observed: &[(String, f64)]| {
            check_continuous_evidence(&evidence_request(aggregates, observed, &variables))
                .unwrap_err()
                .detail
        };
        use antecedent_core::reason_details::observation_query as details;
        // A name used twice, and the same functional stated twice under two names.
        assert_eq!(
            detail(&[value("a", &periods, None), value("a", &["x3"], None)], &[]),
            details::REPEATED_SLOT
        );
        assert_eq!(
            detail(&[value("a", &periods, None), value("b", &["x2", "x1"], None)], &[]),
            details::REPEATED_SLOT
        );
        // An interval on a variable that also has a recorded value.
        let interval = AggregateEvidence::Interval {
            aggregate: ContinuousAggregate { name: "w".into(), terms: vec![("x1".into(), 1.0)] },
            lower: 0.0,
            upper: 1.0,
        };
        assert_eq!(
            detail(std::slice::from_ref(&interval), &[("x1".to_owned(), 0.5)]),
            details::REPEATED_SLOT
        );
        // A variable the law does not have, a repeated term, a zero weight, a negative noise.
        assert_eq!(detail(&[value("a", &["nope"], None)], &[]), details::UNKNOWN_VARIABLE);
        assert_eq!(detail(&[value("a", &["x1", "x1"], None)], &[]), details::REPEATED_SLOT);
        let zero = AggregateEvidence::Value {
            aggregate: ContinuousAggregate::weighted("z", vec![("x1".into(), 0.0)]),
            value: 1.0,
            noise_variance: None,
        };
        assert_eq!(detail(&[zero], &[]), details::INVALID_DECLARATION);
        assert_eq!(detail(&[value("a", &periods, Some(-1.0))], &[]), details::INVALID_DECLARATION);
        // An empty interval, a point interval and a bound that is not a number.
        for (lower, upper) in [(2.0, 1.0), (1.0, 1.0), (f64::NAN, 1.0)] {
            let empty = AggregateEvidence::Interval {
                aggregate: ContinuousAggregate::of_variable("x1"),
                lower,
                upper,
            };
            assert_eq!(detail(&[empty], &[]), details::INVALID_INTERVAL);
        }
        // A value that is not finite and an aggregate with no terms.
        let nan = AggregateEvidence::Value {
            aggregate: ContinuousAggregate::sum("n", &periods),
            value: f64::NAN,
            noise_variance: None,
        };
        assert_eq!(detail(&[nan], &[]), details::VALUE_NOT_FINITE);
        let none: [&str; 0] = [];
        assert_eq!(detail(&[value("e", &none, None)], &[]), details::INVALID_DECLARATION);
        // Refusals carry their remedy.
        let refusal = check_continuous_evidence(&evidence_request(
            &[value("a", &["nope"], None)],
            &[],
            &variables,
        ))
        .unwrap_err();
        assert!(refusal.remedy.is_some() && refusal.validate().is_ok());
    }

    #[test]
    fn repeated_slots_and_an_assigned_outcome_are_refused() {
        let repeated = [
            direct("signal", "1", SlotProvenance::Recorded),
            direct("signal", "0", SlotProvenance::Recorded),
        ];
        assert_eq!(
            check_observation_slots(&conditioning(&repeated)).unwrap_err().detail,
            antecedent_core::reason_details::observation_query::REPEATED_SLOT
        );
        let outcome = [direct("outcome", "1", SlotProvenance::Recorded)];
        assert_eq!(
            check_observation_slots(&conditioning(&outcome)).unwrap_err().detail,
            antecedent_core::reason_details::observation_query::OUTCOME_ASSIGNED
        );
        let blank_level = [direct("signal", " ", SlotProvenance::Recorded)];
        assert_eq!(
            check_observation_slots(&conditioning(&blank_level)).unwrap_err().detail,
            antecedent_core::reason_details::observation_query::BLANK_FIELD
        );
    }

    #[test]
    fn a_measured_value_used_as_the_construct_is_refused_until_a_model_is_declared() {
        let bare = [measured_slot(None, "1")];
        let refusal = check_observation_slots(&conditioning(&bare)).unwrap_err();
        assert_eq!(refusal.code, "proxy_offered_as_construct");
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::observation_query::MEASURED_AS_CONSTRUCT
        );
        assert_eq!(refusal.offending.as_deref(), Some("disease"));
        assert!(refusal.remedy.is_some());
        assert!(refusal.validate().is_ok());
        // The likelihood function refuses the same way.
        let same = measured_likelihood(&bare[0], &levels(), &CONTEXT).unwrap_err();
        assert_eq!(
            same.detail,
            antecedent_core::reason_details::observation_query::MEASURED_AS_CONSTRUCT
        );

        let modelled = [measured_slot(Some(binary_model()), "1")];
        assert!(check_observation_slots(&conditioning(&modelled)).is_ok());

        // An error-free kind is not a measured indicator.
        let mut wrong_kind = measured_slot(None, "1");
        if let SlotValue::Measured(m) = &mut wrong_kind.value {
            m.kind = MeasurementKind::Observed;
        }
        assert_eq!(
            check_observation_slots(&conditioning(&[wrong_kind])).unwrap_err().detail,
            antecedent_core::reason_details::observation_query::INDICATOR_KIND
        );

        // Two measured signals are not combined.
        let two = [
            measured_slot(Some(binary_model()), "1"),
            ObservedSlot {
                variable_id: "other".into(),
                ..measured_slot(Some(binary_model()), "0")
            },
        ];
        let refusal = check_observation_slots(&conditioning(&two)).unwrap_err();
        assert_eq!(refusal.code, "route_not_supported");
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::observation_query::MULTIPLE_MEASURED_SIGNALS
        );
    }

    #[test]
    fn the_binary_likelihood_is_the_declared_sensitivity_and_specificity() {
        let positive = measured_slot(Some(binary_model()), "1");
        let l = measured_likelihood(&positive, &levels(), &CONTEXT).unwrap();
        // P(M=1 | C=0) = 1 - 0.8, P(M=1 | C=1) = 0.9.
        assert!((l[0] - 0.2).abs() < 1e-15 && (l[1] - 0.9).abs() < 1e-15, "{l:?}");
        let negative = measured_slot(Some(binary_model()), "0");
        let l = measured_likelihood(&negative, &levels(), &CONTEXT).unwrap();
        // P(M=0 | C=0) = 0.8, P(M=0 | C=1) = 1 - 0.9.
        assert!((l[0] - 0.8).abs() < 1e-15 && (l[1] - 0.1).abs() < 1e-15, "{l:?}");
        // Level order of the construct, not of the declaration, decides alignment.
        let swapped = vec!["1".to_owned(), "0".to_owned()];
        let l = measured_likelihood(&positive, &swapped, &CONTEXT).unwrap();
        assert!((l[0] - 0.9).abs() < 1e-15 && (l[1] - 0.2).abs() < 1e-15, "{l:?}");
    }

    #[test]
    fn the_categorical_likelihood_reads_the_observed_row_of_the_confusion_matrix() {
        let mut model = binary_model();
        model.route =
            antecedent_core::measurement_model::MeasurementRoute::ProbabilisticCategorical;
        model.indicator.kind = MeasurementKind::ProbabilisticFeatureAssignment;
        // Column-stochastic, row-major [observed][true]; levels a, b, c.
        model.parameters = MeasurementParameters::Categorical {
            levels: vec!["a".into(), "b".into(), "c".into()],
            confusion: vec![0.8, 0.1, 0.0, 0.1, 0.7, 0.2, 0.1, 0.2, 0.8],
            column_counts: None,
            max_condition: 100.0,
        };
        let mut slot = measured_slot(Some(model), "b");
        if let SlotValue::Measured(m) = &mut slot.value {
            m.kind = MeasurementKind::ProbabilisticFeatureAssignment;
            m.positive_level = None;
        }
        let construct: Vec<String> = vec!["c".into(), "a".into(), "b".into()];
        let l = measured_likelihood(&slot, &construct, &CONTEXT).unwrap();
        // Observed b: row [0.1, 0.7, 0.2] over true (a, b, c) -> aligned (c, a, b).
        assert!((l[0] - 0.2).abs() < 1e-15, "{l:?}");
        assert!((l[1] - 0.1).abs() < 1e-15, "{l:?}");
        assert!((l[2] - 0.7).abs() < 1e-15, "{l:?}");
        // Mismatched level sets are refused.
        let narrower: Vec<String> = vec!["a".into(), "b".into()];
        assert_eq!(
            measured_likelihood(&slot, &narrower, &CONTEXT).unwrap_err().detail,
            antecedent_core::reason_details::observation_query::CONSTRUCT_MISMATCH
        );
    }

    #[test]
    fn a_model_for_another_construct_population_or_error_structure_is_not_applied() {
        let slot = measured_slot(Some(binary_model()), "1");
        let other_population = ObservationContext { population_id: "hospital", ..CONTEXT };
        let refusal = measured_likelihood(&slot, &levels(), &other_population).unwrap_err();
        assert_eq!(refusal.code, "measurement_binding_mismatch");
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::observation_query::POPULATION_MISMATCH
        );
        assert_eq!(refusal.expected.as_deref(), Some("clinic"));
        assert_eq!(refusal.supplied.as_deref(), Some("hospital"));

        let other_regime = ObservationContext { regime_id: "randomized", ..CONTEXT };
        assert_eq!(
            measured_likelihood(&slot, &levels(), &other_regime).unwrap_err().detail,
            antecedent_core::reason_details::observation_query::REGIME_MISMATCH
        );

        let mut wrong_construct = slot.clone();
        wrong_construct.variable_id = "something_else".into();
        assert_eq!(
            measured_likelihood(&wrong_construct, &levels(), &CONTEXT).unwrap_err().detail,
            antecedent_core::reason_details::observation_query::CONSTRUCT_MISMATCH
        );

        let mut wrong_indicator = slot.clone();
        if let SlotValue::Measured(m) = &mut wrong_indicator.value {
            m.indicator_id = "another_column".into();
        }
        assert_eq!(
            measured_likelihood(&wrong_indicator, &levels(), &CONTEXT).unwrap_err().detail,
            antecedent_core::reason_details::observation_query::INDICATOR_MISMATCH
        );

        let mut differential = binary_model();
        differential.structure =
            ErrorStructure::Differential(antecedent_core::measurement_model::DifferentialAxis::Arm);
        differential.parameters = MeasurementParameters::Binary {
            rates: vec![
                BinaryArmRates {
                    arm_id: Some("a".into()),
                    sensitivity: 0.9,
                    specificity: 0.8,
                    sensitivity_variance: 0.0,
                    specificity_variance: 0.0,
                },
                BinaryArmRates {
                    arm_id: Some("b".into()),
                    sensitivity: 0.7,
                    specificity: 0.8,
                    sensitivity_variance: 0.0,
                    specificity_variance: 0.0,
                },
            ],
            min_youden: 0.1,
        };
        let refusal =
            measured_likelihood(&measured_slot(Some(differential), "1"), &levels(), &CONTEXT)
                .unwrap_err();
        assert_eq!(refusal.code, "differential_error_not_pooled");
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::observation_query::DIFFERENTIAL_ERROR_UNSUPPORTED
        );

        let mut moved = slot.clone();
        if let SlotValue::Measured(m) = &mut moved.value {
            m.representation.version = 2;
        }
        assert_eq!(
            measured_likelihood(&moved, &levels(), &CONTEXT).unwrap_err().code,
            "representation_mapping_required"
        );
    }

    #[test]
    fn unsupported_routes_and_unreachable_levels_carry_registered_codes_and_remedies() {
        for refusal in [
            interval_refusal(),
            calibration_refusal(),
            level_unreachable_refusal(0.9, 0.78, "raise", "no_observation_crosses"),
            zero_probability_evidence_refusal(),
        ] {
            assert!(refusal.validate().is_ok(), "{refusal:?}");
            assert!(refusal.remedy.is_some());
        }
        let unreachable = level_unreachable_refusal(0.9, 0.78, "raise", "no_observation_crosses");
        assert_eq!(unreachable.code, "evidence_cannot_reach_level");
        assert_eq!(unreachable.expected.as_deref(), Some("0.9"));
        assert_eq!(unreachable.supplied.as_deref(), Some("0.78"));
        assert_eq!(interval_refusal().code, "uncertainty_representation_insufficient");
        assert_eq!(calibration_refusal().code, "uncertainty_representation_insufficient");
        assert_eq!(
            calibration_refusal().detail,
            antecedent_core::reason_details::observation_query::NO_CALIBRATED_PROBABILITY
        );
    }

    #[test]
    fn the_inference_basis_is_declared_only_when_every_mechanism_was_written_down() {
        assert_eq!(
            InferenceBasis::from_origins(&[MechanismOriginKind::Declared; 2]),
            InferenceBasis::DeclaredModel
        );
        assert_eq!(
            InferenceBasis::from_origins(&[
                MechanismOriginKind::Declared,
                MechanismOriginKind::Fitted
            ]),
            InferenceBasis::SampleFittedPointOnly
        );
        assert_eq!(InferenceBasis::from_origins(&[]), InferenceBasis::DeclaredModel);
    }
}
