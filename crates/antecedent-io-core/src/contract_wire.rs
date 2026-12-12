//! Plain-data sections of the analysis-result contract.
//!
//! The checked lowering payloads and the four reasoning slots carry no
//! estimator type, so identity digests and structural certificates below the
//! estimators can name them. [`contract_section`] in `antecedent-io` re-exports
//! them with the claim and calibration sections and the consumer.
//!
//! [`contract_section`]: https://docs.rs/antecedent-io
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_learn::{ElasticNetSpec, LearnerSpec, LinearSpec, LogisticSpec, RidgeSpec};
use serde::{Deserialize, Serialize};

use crate::convert::to_cbor;
use crate::error::IoError;
use crate::identity::payload_digest;

/// Semantic choices retained by the checked AIPW lowering.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CheckedAipwLoweringWire {
    /// Lowering payload format.
    pub format: u16,
    /// Selected causal functional expression id.
    pub functional: u32,
    /// Treatment variable id.
    pub treatment: u32,
    /// Outcome variable id.
    pub outcome: u32,
    /// Adjustment variable ids in selected-estimand order.
    pub adjustment: Vec<u32>,
    /// Target population name (`all_observed` for this checked route).
    pub population: String,
    /// Supported procedure: `cross_fitted_logistic_ols` under an untrimmed overlap
    /// policy, `trimmed_logistic_ols` (full-sample common-support refit) under a
    /// trimming one.
    pub procedure: String,
    /// Cross-fitting folds (zero for the trimmed procedure).
    pub folds: u64,
    /// Analytic standard-error kind.
    pub se_kind: String,
    /// Lag for lagged analytic standard-error methods, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub se_lag: Option<u64>,
    /// Bootstrap replicate count (zero means disabled).
    pub bootstrap_replicates: u32,
    /// Propensity trim threshold bits of the retained overlap policy; present
    /// exactly for the `trimmed_logistic_ols` procedure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trim_bits: Option<u64>,
}

/// Wire format of [`CheckedDrLoweringWire`].
pub const CHECKED_DR_LOWERING_FORMAT: u16 = 1;

/// Procedure tag of a cross-fitted doubly-robust learner lowering.
pub const CHECKED_DR_PROCEDURE: &str = "cross_fitted_dr_learner";

/// A learner specification in canonical wire form: a tag and the exact bit patterns of its
/// numeric parameters, in declaration order.
///
/// Only the learners whose fits are deterministic functions of their inputs and the declared
/// seed have a form: `linear` (no parameters), `ridge` (penalty), `logistic` (penalty) and
/// `elastic_net` (mixing ratio, penalty).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CheckedLearnerWire {
    /// Learner tag.
    pub kind: String,
    /// Bit patterns of the numeric parameters.
    pub parameters: Vec<u64>,
}

impl CheckedLearnerWire {
    /// The wire form of `spec`, or `None` for a learner without one.
    #[must_use]
    pub fn from_spec(spec: LearnerSpec) -> Option<Self> {
        let (kind, parameters) = match spec {
            LearnerSpec::Linear(_) => ("linear", Vec::new()),
            LearnerSpec::Ridge(ridge) => ("ridge", vec![ridge.lambda.to_bits()]),
            LearnerSpec::Logistic(logistic) => ("logistic", vec![logistic.ridge_lambda.to_bits()]),
            LearnerSpec::ElasticNet(net) => {
                ("elastic_net", vec![net.l1_ratio.to_bits(), net.lambda.to_bits()])
            }
            _ => return None,
        };
        Some(Self { kind: kind.into(), parameters })
    }

    /// The learner this wire form names, or `None` for an unknown tag or a parameter list of
    /// the wrong length.
    #[must_use]
    pub fn to_spec(&self) -> Option<LearnerSpec> {
        match (self.kind.as_str(), self.parameters.as_slice()) {
            ("linear", []) => Some(LearnerSpec::Linear(LinearSpec {})),
            ("ridge", [lambda]) => {
                Some(LearnerSpec::Ridge(RidgeSpec { lambda: f64::from_bits(*lambda) }))
            }
            ("logistic", [lambda]) => {
                Some(LearnerSpec::Logistic(LogisticSpec { ridge_lambda: f64::from_bits(*lambda) }))
            }
            ("elastic_net", [l1_ratio, lambda]) => Some(LearnerSpec::ElasticNet(ElasticNetSpec {
                l1_ratio: f64::from_bits(*l1_ratio),
                lambda: f64::from_bits(*lambda),
            })),
            _ => None,
        }
    }
}

/// Settings of an unweighted, independent-row, all-observed-population cross-fitted
/// doubly-robust (DR-learner) average effect on a binary 0/1 treatment, as the executed
/// configuration set them.
///
/// Together with the complete-case columns of a full-source witness and the master seed the
/// result body records (`crossfit_seed`), these settings determine the point estimate and the
/// fitted effect model, so a verifier can recompute them. The seed is an execution fact, not
/// a program fact, so it is not part of this declaration.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CheckedDrLoweringWire {
    /// Lowering payload format ([`CHECKED_DR_LOWERING_FORMAT`]).
    pub format: u16,
    /// Treatment variable id.
    pub treatment: u32,
    /// Outcome variable id.
    pub outcome: u32,
    /// Adjustment variable ids in selected-estimand order.
    pub adjustment: Vec<u32>,
    /// Target population name (`all_observed`).
    pub population: String,
    /// Procedure tag ([`CHECKED_DR_PROCEDURE`]).
    pub procedure: String,
    /// Cross-fitting folds.
    pub folds: u64,
    /// Per-arm outcome regression learner.
    pub outcome_learner: CheckedLearnerWire,
    /// Treatment propensity learner.
    pub treatment_learner: CheckedLearnerWire,
    /// Final-stage learner of the doubly-robust scores.
    pub final_learner: CheckedLearnerWire,
    /// Propensity clip bits, when the overlap policy clips.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlap_clip_bits: Option<u64>,
    /// Propensity trim bits, when the overlap policy trims.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlap_trim_bits: Option<u64>,
    /// Whether the caller declared the overlap policy, as opposed to receiving the default.
    pub overlap_declared: bool,
    /// Whether the active treatment level lies numerically above the control level.
    pub active_level_above_control: bool,
    /// Whether the final-stage design carries a leading constant column.
    pub intercept: bool,
}

/// Data-dependent complete-case rows bound to a checked AIPW lowering.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CheckedAipwRowsWire {
    /// Row-binding payload format.
    pub format: u16,
    /// Source row ids retained by the checked estimator, in source order.
    pub rows: Vec<u64>,
    /// Data snapshot identity these rows came from.
    pub data_snapshot: [u8; 32],
}

/// Semantic roles, procedure, weak-instrument policy, and complete-case scope
/// retained by a checked prepared IV operation.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CheckedIvLoweringWire {
    /// Lowering payload format.
    pub format: u16,
    /// Selected causal Wald-ratio functional expression id.
    pub functional: u32,
    /// Endogenous treatment variable id.
    pub treatment: u32,
    /// Outcome variable id.
    pub outcome: u32,
    /// Single instrument variable id.
    pub instrument: u32,
    /// Exogenous adjustment variable ids in selected-estimand order.
    pub adjustment: Vec<u32>,
    /// Queried active treatment value bits.
    pub active_bits: u64,
    /// Queried control treatment value bits.
    pub control_bits: u64,
    /// Instrument's active arm value bits.
    pub instrument_active_bits: u64,
    /// Instrument's control arm value bits.
    pub instrument_control_bits: u64,
    /// `wald` or `two_stage_least_squares`.
    pub procedure: String,
    /// Analytic standard-error method selected by the prepared operation.
    pub se_kind: String,
    /// Weak-instrument confidence-set route, including an explicit withheld state.
    pub weak_instrument_uncertainty: String,
    /// Number of complete-case observations in the prepared design.
    pub complete_case_rows: u64,
}

/// Hash a checked AIPW row binding for inclusion in contract identities.
///
/// # Errors
///
/// CBOR encoding failure.
pub fn checked_aipw_rows_digest(rows: &CheckedAipwRowsWire) -> Result<[u8; 32], IoError> {
    Ok(payload_digest("analysis_result.checked_aipw_rows", &to_cbor(rows)?))
}

/// Optional slot: exactly one of `value` or `unavailable` is required.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SlotSectionWire<T> {
    /// Present value.
    pub value: Option<T>,
    /// Stable unavailable reason.
    pub unavailable: Option<String>,
}

/// Compact identification slot.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct IdentificationSlotWire {
    /// Identification status.
    pub status: String,
    /// Identified mass.
    pub identified_mass: f64,
    /// Unidentified mass.
    pub unidentified_mass: f64,
    /// Unevaluable mass.
    pub unevaluable_mass: f64,
    /// Incomplete-search mass.
    pub incomplete_search_mass: f64,
    /// Whether reported mass covers the full class.
    pub full_mass_scope: bool,
    /// Search was capped before a determination.
    pub search_capped: bool,
    /// What the masses measure (`posterior_probability`,
    /// `completion_enumeration`, `caller_supplied_class_prior`). Enumeration
    /// weights are not probabilities; absent for a single identified atom.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_basis: Option<String>,
}

/// Compact support slot.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SupportSlotWire {
    /// Matrix evidence status.
    pub matrix_status: String,
    /// Matrix coordinate, when classified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matrix_coordinate: Option<String>,
    /// Empirical support, or `unavailable:<reason>`.
    pub empirical: String,
}

/// One uncertainty component.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct UncertaintyComponentWire {
    /// Source name.
    pub source: String,
    /// Reported target.
    pub target: String,
    /// Omitted / unresolved.
    pub omitted: bool,
}

/// Compact uncertainty slot.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct UncertaintySlotWire {
    /// Declared components.
    pub components: Vec<UncertaintyComponentWire>,
}

/// The components of a bound coordinate, each as the lowercase hex digest of its text.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CoordinateComponentsWire {
    /// Population.
    pub population: String,
    /// Regime.
    pub regime: String,
    /// Quantity.
    pub quantity: String,
    /// Units.
    pub units: String,
    /// Horizon step.
    pub horizon: u32,
    /// Operation, node or step that left the obligation open.
    pub step: String,
}

/// The coordinate of a bound obligation scope: its digest and, when it was built from a
/// quantity, its components. Absent for every unbound scope.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CoordinateWire {
    /// Lowercase hex digest.
    pub digest: String,
    /// The components, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub components: Option<CoordinateComponentsWire>,
}

impl CoordinateWire {
    /// The wire form of a coordinate.
    #[must_use]
    pub fn of(coordinate: &antecedent_contract::obligation::ObligationCoordinate) -> Self {
        let text = coordinate.to_text();
        Self {
            digest: text.digest,
            components: text.components.map(|c| CoordinateComponentsWire {
                population: c.population,
                regime: c.regime,
                quantity: c.quantity,
                units: c.units,
                horizon: c.horizon,
                step: c.step,
            }),
        }
    }

    /// The coordinate this names, or `None` when a digest is not canonical lowercase hex or
    /// the components do not derive the digest.
    #[must_use]
    pub fn to_coordinate(&self) -> Option<antecedent_contract::obligation::ObligationCoordinate> {
        use antecedent_contract::obligation::{ComponentText, CoordinateText};
        antecedent_contract::obligation::ObligationCoordinate::from_text(&CoordinateText {
            digest: self.digest.clone(),
            components: self.components.as_ref().map(|c| ComponentText {
                population: c.population.clone(),
                regime: c.regime.clone(),
                quantity: c.quantity.clone(),
                units: c.units.clone(),
                horizon: c.horizon,
                step: c.step.clone(),
            }),
        })
    }
}

/// Compact obligation record (full assumption encodings stay on the body).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ObligationSectionWire {
    /// Stable obligation id.
    pub id: String,
    /// Scope name: a plain label for every scope kind (`bound` for a bound scope).
    pub scope: String,
    /// The coordinate of a bound scope; absent for every other scope, so a record without
    /// one encodes to the bytes it always did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinate: Option<CoordinateWire>,
    /// Kind name.
    pub kind: String,
    /// Assumption status.
    pub status: String,
}

/// Compact assumption slot.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct AssumptionSlotWire {
    /// Scoped obligations.
    pub obligations: Vec<ObligationSectionWire>,
}

/// Four reasoning slots.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ReasoningSectionWire {
    /// Identification.
    pub identification: SlotSectionWire<IdentificationSlotWire>,
    /// Support.
    pub support: SlotSectionWire<SupportSlotWire>,
    /// Uncertainty.
    pub uncertainty: SlotSectionWire<UncertaintySlotWire>,
    /// Assumptions.
    pub assumptions: SlotSectionWire<AssumptionSlotWire>,
}
