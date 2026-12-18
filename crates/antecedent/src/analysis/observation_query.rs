//! Observation-conditioned scientific queries: prepare, execute, export and
//! independently consume.
//!
//! Conditioning on an observation and intervening are different claims, also
//! when both are computed from the same causal model. This module routes a
//! request through the layers that own each rule and adds none of its own:
//!
//! 1. **Check** (`antecedent_contract::check_observation_slots`): a
//!    conditioning slot holds only recorded values; an assigned or
//!    hypothetical value, or an intervention supplied to a conditioning query,
//!    is refused as an intervention smuggled into a conditioning slot. A
//!    recorded variable that is itself intervened on is refused (it is set, not
//!    observed); recorded values of other variables after an intervention are
//!    the interventional law conditioned on them. A
//!    recorded value of an *indicator* offered about a construct is refused as
//!    `observation_query.measured_as_construct` unless a measurement model
//!    relating the two is declared and applies in the model's population,
//!    regime and arm.
//! 2. **Execute** (`antecedent_model::observation_query`) on the composed
//!    model of [`PreparedMechanismComposition`]: exact enumeration for a finite
//!    model, the Schur complement of the observed block of the (possibly
//!    intervened) joint law for a linear-Gaussian model whose evidence is typed
//!    real values ([`ContinuousAssignments`]); or on a declared finite or
//!    conjugate Bayes model: outcome probability given a signal, posterior
//!    after new evidence, the observations that cross a threshold, and the
//!    evidence required to reach a level.
//! 3. **Export** seals the premises, the query, the operation and the reading
//!    into `observation_query_v1`; **consume** recomputes the identity,
//!    recompiles the premises and replays the query to identical result bits.
//!
//! # What a value means
//!
//! A value computed from mechanisms the analyst declared is exact given that
//! declaration (`exact_given_declared_model`). A value computed from a model
//! fitted to a sample, or supplied by a provider, is a point value
//! (`point_only_sample_fitted`): no interval and no calibration claim is
//! made, and [`ObservationClaim::interval`] and
//! [`ObservationClaim::calibrated_probability`] refuse with the stated remedy.
//!
//! # Measured signals
//!
//! Conditioning on a recorded indicator value `m` of a construct `C` inverts
//! the declared confusion through the model's own law:
//! `P(y | m) = sum_c P(y | c) P(c | m)` with `P(c | m)` proportional to
//! `P(m | c) P(c)`. The indicator is assumed conditionally independent of the
//! outcome and of every other observed variable given the construct
//! (non-differential error); error declared to differ by arm, population or
//! time is refused rather than pooled.
//!
//! # Parameter uncertainty
//!
//! [`PreparedMechanismComposition::observe_with_parameter_uncertainty`] redraws
//! the parameters of mechanisms whose fitting data was retained (sufficient
//! statistics for a regression, parent-configuration counts for a table) from
//! their conjugate posterior and re-answers the query under each draw. The
//! result is aligned draws (one row is one joint realization of every queried
//! quantity) carried in the distribution artifact's alignment identity. Their
//! spread is labelled `uncalibrated_spread`; an interval is returned only
//! through the composed-interval gate and a currently attesting coverage record
//! ([`ObservationClaim::parameter_interval`]), and is otherwise refused.
//!
//! # Lifecycle
//!
//! A claim holds the premises it was computed from. Refreshing the composition
//! with refitted mechanisms ([`PreparedMechanismComposition::refresh_mechanisms`])
//! returns a new composition; a query asked of it is a new claim with a new
//! identity, and the earlier claim is unchanged.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::planner::PlanView;
use crate::planner::lowered::{
    ClaimDemand, Composition, DesignShape, EvidenceDecisionProgram, EvidenceRole,
    EvidenceSourceRef, FunctionalKind, IdentificationLayer, LoweredProgram,
    NonGraphicalIdentification, PhysicalLayer, ProblemTarget, ProgramCell, ProgramIdentityScope,
    ScientificProblem, StandaloneCompositionLoweredParts, UncertaintyReading,
};
use crate::planner::statistical::{ModelRole, ModelSlot, Realization, StatisticalProgram};
use antecedent_contract::{ClaimKind, DataClassification};
use antecedent_contract::{
    ComposedCoordinate, ContinuousSlotsRequest, CoverageRecord, ExternalRefusal, InferenceBasis,
    InputAlignment, InputRole, MeasuredIndicator, ObservationOperation, ObservationSlotsRequest,
    ObservedSlot, PropagationDependence, PropagationInput, PropagationOperation,
    PropagationRequest, RequestedReading, SlotProvenance, SlotValue, calibration_refusal,
    check_composed_interval, check_continuous_assignments, check_joint_measured_slots,
    check_observation_slots, check_propagation, interval_refusal,
};
use antecedent_core::{
    ByteEstimates, CanonicalWriter, ExecutionContext, PhysicalEffect, PhysicalOperator,
    SemanticDigest,
};
use antecedent_io::IoError;
use antecedent_io::RetainedArtifactIdentity;
use antecedent_io::measurement_model_wire::model_to_wire;
use antecedent_io::mechanism_composition_artifact::MechanismCompositionPremisesWire;
use antecedent_io::observation_query_artifact::{
    ConsumedObservationQuery, ObservationQueryArtifactError, ObservationQueryArtifactWire,
};
use std::sync::Arc;

pub use super::mechanism_exports::model_crate::observation_query::Direction;
pub use super::mechanism_exports::model_crate::observation_uncertainty::RedrawPrior;
pub use antecedent_io::observation_query_artifact::{
    DependentMeasurementWire, MeasuredSlotWire, ObservationQueryWire, ObservationResultWire,
    RedrawPriorWire, RedrawTargetWire, RetainedMechanismWire,
};

use super::PreparedMechanismComposition;
use super::joint_law_composed_basis::{Resolution, composed_basis, resolve_for};
use super::mechanism_exports::model_crate::compose::MechanismFamily;
use super::mechanism_exports::model_crate::observation_uncertainty::GaussianSufficient;
use super::program_handle::{CompiledProgramHandle, ProgramPublication, gate_program};

/// The refusals of an observation query: each with a registered reason code, a
/// namespaced `observation_query.*` detail, the offending subject, expected
/// and supplied semantics and a remedy.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ObservationQueryRefusal {
    /// Every refusal, in the order the checkers found them. Never empty.
    pub refusals: Vec<ExternalRefusal>,
}

impl ObservationQueryRefusal {
    fn one(refusal: ExternalRefusal) -> Self {
        Self { refusals: vec![refusal] }
    }

    fn of(
        code: &'static str,
        stage: &'static str,
        detail: &str,
        subject: impl Into<String>,
    ) -> Self {
        Self::one(ExternalRefusal::new(code, stage, detail).with_offending(subject.into()))
    }

    pub(crate) fn of_cancelled() -> Self {
        cancelled()
    }

    /// The code of the first refusal.
    #[must_use]
    pub fn code(&self) -> &'static str {
        self.refusals.first().map_or(antecedent_core::reason_code!("invalid_argument"), |r| r.code)
    }

    /// The namespaced detail of every refusal.
    #[must_use]
    pub fn details(&self) -> Vec<&str> {
        self.refusals.iter().map(|r| r.detail.as_str()).collect()
    }
}

impl std::fmt::Display for ObservationQueryRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.refusals.first() {
            Some(first) => {
                write!(
                    f,
                    "{}{}: {}",
                    antecedent_core::reason_code::PREFIX,
                    first.code,
                    first.detail
                )?;
                if let Some(subject) = &first.offending {
                    write!(f, " ({subject})")?;
                }
                if self.refusals.len() > 1 {
                    write!(f, " and {} more", self.refusals.len() - 1)?;
                }
                Ok(())
            }
            None => f.write_str("observation query refused"),
        }
    }
}

impl std::error::Error for ObservationQueryRefusal {}

impl From<ObservationQueryRefusal> for IoError {
    fn from(refusal: ObservationQueryRefusal) -> Self {
        Self::Refused { code: refusal.code(), message: refusal.to_string() }
    }
}

impl From<ObservationQueryRefusal> for crate::CausalError {
    fn from(refusal: ObservationQueryRefusal) -> Self {
        Self::Serialization(refusal.into())
    }
}

fn cancelled() -> ObservationQueryRefusal {
    ObservationQueryRefusal::of(
        antecedent_core::reason_code!("cancelled_no_claim"),
        "observe",
        antecedent_core::reason_details::observation_query::CANCELLED,
        "cancelled before a value was formed; this is not a verdict on the model",
    )
}

fn artifact_refusal(error: ObservationQueryArtifactError) -> ObservationQueryRefusal {
    match error {
        ObservationQueryArtifactError::Incoherent { refusals }
        | ObservationQueryArtifactError::Refused { refusals } => {
            ObservationQueryRefusal { refusals }
        }
        ObservationQueryArtifactError::Cancelled => cancelled(),
        ObservationQueryArtifactError::IdentityMismatch
        | ObservationQueryArtifactError::ResultMismatch => ObservationQueryRefusal::of(
            antecedent_core::reason_code!("invalid_argument"),
            "consume",
            antecedent_core::reason_details::observation_query::ARTIFACT_REFUSED,
            "the premises, query and reading do not hash to the stored or the retained identity, \
             or the stored result is not their replay",
        ),
        other => ObservationQueryRefusal::of(
            antecedent_core::reason_code!("invalid_argument"),
            "consume",
            antecedent_core::reason_details::observation_query::ARTIFACT_INVALID,
            other.to_string(),
        ),
    }
}

fn check_cancelled(ctx: &ExecutionContext) -> Result<(), ObservationQueryRefusal> {
    if ctx.cancellation.is_cancelled() {
        return Err(cancelled());
    }
    Ok(())
}

fn levels_of(bits: &[(String, u64)]) -> Vec<(String, f64)> {
    bits.iter().map(|(l, p)| (l.clone(), f64::from_bits(*p))).collect()
}

/// Typed real values for a composition of continuous variables: never a level
/// string. Used with a linear-Gaussian composition in place of the conditioning
/// slots and the level assignments, which belong to a finite composition.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContinuousAssignments {
    /// `(variable, value)` recorded without error.
    pub observed: Vec<(String, f64)>,
    /// `(variable, value)` assignments of `do()`.
    pub interventions: Vec<(String, f64)>,
}

/// What is asked of a composed causal model.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservationRequest {
    /// Whether the request conditions or intervenes.
    pub operation: ObservationOperation,
    /// The outcome variable.
    pub outcome: String,
    /// Values placed in conditioning slots (a finite composition).
    pub conditioning: Vec<ObservedSlot>,
    /// `(variable, level)` assignments of `do()` (a finite composition).
    pub interventions: Vec<(String, String)>,
    /// Real-valued evidence and interventions (a linear-Gaussian composition).
    pub continuous: ContinuousAssignments,
}

/// A request together with the retained data its parameters are redrawn from.
#[derive(Clone, Debug, PartialEq)]
pub struct ParameterRedrawRequest {
    /// The conditional functional whose parameter uncertainty is asked.
    pub request: ObservationRequest,
    /// The data the redrawn mechanisms were fitted from.
    pub retained: Vec<RetainedMechanismWire>,
    /// The priors of the redraw.
    pub prior: RedrawPrior,
    /// Number of posterior draws.
    pub draws: u32,
    /// Seed of the draw streams.
    pub seed: u64,
}

/// Retain the sufficient statistics of `y` regressed on an intercept and the
/// named parent columns, for a parameter redraw of a linear-Gaussian mechanism.
///
/// # Errors
/// No rows, columns of unequal length, a non-finite value or too many regressors.
pub fn retain_regression(
    variable: &str,
    parents: &[(&str, &[f64])],
    y: &[f64],
) -> Result<RetainedMechanismWire, ObservationQueryRefusal> {
    let stats = GaussianSufficient::from_columns(variable, parents, y).map_err(|error| {
        ObservationQueryRefusal::of(
            antecedent_core::reason_code!("invalid_argument"),
            "observe",
            antecedent_core::reason_details::observation_query::INVALID_DECLARATION,
            error.to_string(),
        )
    })?;
    Ok(RetainedMechanismWire::Gaussian {
        variable: stats.variable,
        parents: stats.parents,
        gram_bits: stats.gram.iter().map(|v| v.to_bits()).collect(),
        xty_bits: stats.xty.iter().map(|v| v.to_bits()).collect(),
        yty_bits: stats.yty.to_bits(),
        rows: stats.rows,
    })
}

/// Retain the parent-configuration counts a finite mechanism was fitted from.
///
/// `rows` is one `(parent configuration, (level, count))` entry per
/// configuration of the mechanism's table.
#[must_use]
#[allow(
    clippy::type_complexity,
    reason = "preserve the public versioned parent-configuration and level-count wire tuple"
)]
pub fn retain_counts(
    variable: &str,
    rows: Vec<(Vec<(String, String)>, Vec<(String, u64)>)>,
) -> RetainedMechanismWire {
    RetainedMechanismWire::Table { variable: variable.to_owned(), rows }
}

/// The aligned posterior draws of a parameter-redraw claim.
#[derive(Clone, Debug, PartialEq)]
pub struct PosteriorDraws {
    /// Functional ids of the quantities, in column order.
    pub quantities: Vec<String>,
    /// Number of draws.
    pub draws: usize,
    /// The quantities under the composition's own (fitted) numbers.
    pub point: Vec<f64>,
    /// Draw-major values: draw `i` occupies `i * quantities.len()..`.
    pub values: Vec<f64>,
    /// Alignment identity: rows are realizations of one joint law only under
    /// this identity.
    pub alignment_identity: String,
    /// The reading of the spread: always `uncalibrated_spread`.
    pub reading: String,
}

impl PosteriorDraws {
    /// The draws of one quantity.
    #[must_use]
    pub fn column(&self, quantity: usize) -> Vec<f64> {
        let width = self.quantities.len();
        (0..self.draws).map(|d| self.values[d * width + quantity]).collect()
    }

    /// Mean and sample standard deviation of one quantity over the draws. A
    /// spread of exact posterior draws; it makes no coverage statement.
    #[must_use]
    pub fn spread(&self, quantity: usize) -> (f64, f64) {
        let column = self.column(quantity);
        let n = column.len() as f64;
        let mean = column.iter().sum::<f64>() / n;
        let ss: f64 = column.iter().map(|v| (v - mean) * (v - mean)).sum();
        (mean, (ss / (n - 1.0)).sqrt())
    }
}

/// An interval of redrawn quantities that a currently attesting coverage record
/// supported.
#[derive(Clone, Debug, PartialEq)]
pub struct ParameterInterval {
    /// The quantity.
    pub quantity: String,
    /// The composed coordinate the record was matched against.
    pub coordinate_id: String,
    /// The governing coverage record, when one matched.
    pub record_id: Option<String>,
    /// Calibration of this interval.
    pub calibration: antecedent_io::contract_section::CalibrationSlotWire,
    /// The construction the interval was built with.
    pub construction: String,
    /// The nominal level.
    pub nominal_level: f64,
    /// The label of the result.
    pub label: &'static str,
    /// The equal-tailed bounds of the aligned draws; present for the draw
    /// constructions.
    pub bounds: Option<(f64, f64)>,
}

/// One answered observation query: the value, how it is to be read, and the
/// identity that binds the operation, the premises and the query.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservationClaim {
    wire: ObservationQueryArtifactWire,
}

/// The two laws of a paired claim and their largest absolute difference.
pub type PairedLaws = (Vec<(String, f64)>, Vec<(String, f64)>, f64);

/// The rows of a threshold-crossing claim and the total crossing probability.
pub type ThresholdRows = (Vec<(String, f64, f64, bool)>, f64);

impl ObservationClaim {
    /// Identity of the claim (premises, query, operation and reading).
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.wire.identity
    }

    /// The operation the claim performs: `conditioning`, `intervention`,
    /// `conditioning_and_intervention`, `threshold_crossing`,
    /// `posterior_update` or `evidence_requirement`.
    #[must_use]
    pub fn operation(&self) -> &'static str {
        self.wire.query.operation()
    }

    /// How the value is to be read: `exact_given_declared_model` or
    /// `point_only_sample_fitted`.
    #[must_use]
    pub fn inference_basis(&self) -> &str {
        &self.wire.inference_basis
    }

    /// Re-open a sealed claim from its artifact bytes, after the independent
    /// consumer has recomputed the identity, recompiled the premises and
    /// replayed the query to identical result bits, as the program of the
    /// claim's family.
    ///
    /// # Errors
    /// Any refusal of [`consume_observation_query_artifact`].
    pub fn from_artifact(
        bytes: &[u8],
        expected_identity: Option<&str>,
        ctx: &ExecutionContext,
    ) -> Result<Self, ObservationQueryRefusal> {
        check_cancelled(ctx)?;
        let encoding = crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)
            .map_err(|error| artifact_refusal(ObservationQueryArtifactError::from(error)))?;
        let wire =
            ObservationQueryArtifactWire::decode_in(&encoding, ctx).map_err(artifact_refusal)?;
        replay(&wire, expected_identity, ctx)?;
        Ok(Self { wire })
    }

    /// [`Self::from_artifact`], admitting only the artifact the consumer retained: the bytes
    /// bind to `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::from_artifact`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_artifact_expecting(
        bytes: &[u8],
        retained: &RetainedArtifactIdentity,
        expected_identity: Option<&str>,
        ctx: &ExecutionContext,
    ) -> Result<Self, ObservationQueryRefusal> {
        crate::analysis::family_container::unwrap_expecting(bytes, FAMILY_KIND, retained).map_err(
            |error| {
                ObservationQueryRefusal::of(
                    antecedent_core::reason_code!("external_binding_mismatch"),
                    "consume",
                    antecedent_core::reason_details::observation_query::RETAINED_ARTIFACT_MISMATCH,
                    error.to_string(),
                )
            },
        )?;
        Self::from_artifact(bytes, expected_identity, ctx)
    }

    /// The stored result, as bit patterns.
    #[must_use]
    pub const fn result(&self) -> &ObservationResultWire {
        &self.wire.result
    }

    /// The query that was answered.
    #[must_use]
    pub const fn query(&self) -> &ObservationQueryWire {
        &self.wire.query
    }

    /// Seal the claim as `observation_query_v1` bytes.
    ///
    /// # Errors
    /// A bound exceeded or an encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, ObservationQueryRefusal> {
        let bytes = self.wire.export().map_err(artifact_refusal)?;
        crate::analysis::family_container::wrap(FAMILY_KIND, &bytes)
            .map_err(|error| artifact_refusal(ObservationQueryArtifactError::from(error)))
    }

    /// An interval for any observation-conditioned value.
    ///
    /// # Errors
    /// Always `uncertainty_representation_insufficient` with
    /// `observation_query.declared_model_has_no_sampling_interval`: the value is exact.
    pub fn interval(&self) -> Result<std::convert::Infallible, ObservationQueryRefusal> {
        Err(ObservationQueryRefusal::one(interval_refusal()))
    }

    /// A calibration claim for a posterior or decision probability.
    ///
    /// # Errors
    /// Always `uncertainty_representation_insufficient` with
    /// `observation_query.no_calibrated_probability`: no measured
    /// whole-method record exists at any query's coordinate.
    pub fn calibrated_probability(
        &self,
    ) -> Result<std::convert::Infallible, ObservationQueryRefusal> {
        Err(ObservationQueryRefusal::one(calibration_refusal()))
    }

    /// `(level, probability)` of the outcome of a conditioning claim.
    #[must_use]
    pub fn conditional_levels(&self) -> Option<Vec<(String, f64)>> {
        match &self.wire.result {
            ObservationResultWire::Conditional { levels, .. } => Some(levels_of(levels)),
            _ => None,
        }
    }

    /// Probability of the evidence of a conditioning claim.
    #[must_use]
    pub fn evidence_probability(&self) -> Option<f64> {
        match &self.wire.result {
            ObservationResultWire::Conditional { evidence_probability_bits, .. }
            | ObservationResultWire::FinitePosterior { evidence_probability_bits, .. } => {
                Some(f64::from_bits(*evidence_probability_bits))
            }
            ObservationResultWire::Paired { conditioning_evidence_bits, .. } => {
                Some(f64::from_bits(*conditioning_evidence_bits))
            }
            _ => None,
        }
    }

    /// `(conditional mean, conditional variance, log density of the evidence)`
    /// of a Gaussian claim; the log density is `None` when nothing was observed.
    #[must_use]
    pub fn gaussian_conditional(&self) -> Option<(f64, f64, Option<f64>)> {
        if let ObservationResultWire::ConditionalLaw { exact, .. } = &self.wire.result {
            let ObservationQueryWire::GaussianAggregateOutcome { outcome, .. } = &self.wire.query
            else {
                return None;
            };
            let law = self.conditional_law()?;
            let (mean, variance) = law.outcome_moments(outcome)?;
            return Some((
                mean,
                variance,
                exact.map(|exact| f64::from_bits(exact.log_evidence_density_bits)),
            ));
        }
        match &self.wire.result {
            ObservationResultWire::GaussianConditional {
                mean_bits,
                variance_bits,
                evidence_log_density_bits,
                ..
            } => Some((
                f64::from_bits(*mean_bits),
                f64::from_bits(*variance_bits),
                evidence_log_density_bits.map(f64::from_bits),
            )),
            _ => None,
        }
    }

    /// The aligned posterior draws of a parameter-redraw claim.
    #[must_use]
    pub fn parameter_draws(&self) -> Option<PosteriorDraws> {
        match &self.wire.result {
            ObservationResultWire::ParameterDraws {
                quantities,
                draws,
                point_bits,
                values_bits,
                alignment_identity,
                reading,
            } => Some(PosteriorDraws {
                quantities: quantities.clone(),
                draws: *draws as usize,
                point: point_bits.iter().map(|b| f64::from_bits(*b)).collect(),
                values: values_bits.iter().map(|b| f64::from_bits(*b)).collect(),
                alignment_identity: alignment_identity.clone(),
                reading: reading.clone(),
            }),
            _ => None,
        }
    }

    /// The aligned draws of a parameter-redraw claim as the repo's
    /// distribution artifact (alignment `Joint`, calibration `NotMeasured`).
    ///
    /// # Errors
    /// A claim that redraws nothing, or draws that do not form a distribution.
    pub fn distribution(
        &self,
    ) -> Result<antecedent_io::distribution_artifact::DistributionArtifact, ObservationQueryRefusal>
    {
        self.wire.distribution().map_err(artifact_refusal)
    }

    /// The interval of one redrawn quantity, supported only by a currently
    /// attesting coverage record the registry holds for exactly this composed
    /// coordinate, construction, nominal level and evidence size. The caller
    /// supplies no record. Without one the interval is not supported with the typed
    /// refusal and the spread of the draws is the labelled
    /// `uncalibrated_spread` ([`PosteriorDraws::spread`]).
    ///
    /// `evidence_rows` is declared, not authenticated: the number of
    /// observations behind the least-supported retained mechanism.
    ///
    /// # Errors
    /// A claim without parameter draws, an unknown quantity, or the refusals of
    /// `antecedent_contract::check_composed_interval` (a missing or
    /// non-attesting record).
    #[allow(
        clippy::too_many_lines,
        reason = "The interval uses the same declared parameter and admission through the entire computation."
    )]
    pub fn parameter_interval(
        &self,
        quantity: &str,
        construction: &str,
        evidence_rows: u64,
    ) -> Result<ParameterInterval, ObservationQueryRefusal> {
        let Some(draws) = self.parameter_draws() else {
            return Err(ObservationQueryRefusal::of(
                antecedent_core::reason_code!("invalid_argument"),
                "observe",
                antecedent_core::reason_details::observation_query::NO_PARAMETER_DRAWS,
                "this claim carries no parameter draws; ask for parameter uncertainty with a retained-data redraw",
            ));
        };
        let Some(index) = draws.quantities.iter().position(|q| q == quantity) else {
            return Err(ObservationQueryRefusal::of(
                antecedent_core::reason_code!("invalid_argument"),
                "observe",
                antecedent_core::reason_details::observation_query::UNKNOWN_QUANTITY,
                quantity,
            ));
        };
        let request = PropagationRequest {
            operation: PropagationOperation::LinearTransform,
            inputs: vec![PropagationInput {
                id: format!("observation_query:{quantity}"),
                evidence_id: self.wire.identity.clone(),
                role: InputRole::Estimate,
                alignment: InputAlignment::Aligned {
                    alignment_id: draws.alignment_identity.clone(),
                },
            }],
            dependence: PropagationDependence::AlignedJointLaw,
            reading: RequestedReading::Interval,
        };
        let spread = PropagationRequest { reading: RequestedReading::Spread, ..request.clone() };
        let propagation = check_propagation(&spread).map_err(ObservationQueryRefusal::one)?;
        let coordinate = ComposedCoordinate::of(&spread, &propagation);
        let coordinate_id = coordinate.id();
        let basis = composed_basis(
            &coordinate_id,
            propagation.route.as_str(),
            &request.dependence,
            construction,
            evidence_rows,
        );
        let record = match resolve_for(
            crate::support::units_generated::STRUCTURAL_COUNT_FITTED_INTERVAL.as_str(),
            &basis,
        ) {
            Resolution::NoRecord => None,
            Resolution::NotAttesting { record_id, .. } => Some(CoverageRecord {
                record_id,
                coordinate_id,
                construction: construction.to_owned(),
                nominal_level: super::joint_law_composed_basis::COMPOSED_LEVEL,
                measured: false,
            }),
            Resolution::Calibrated { record_id } => Some(CoverageRecord {
                record_id,
                coordinate_id,
                construction: construction.to_owned(),
                nominal_level: super::joint_law_composed_basis::COMPOSED_LEVEL,
                measured: true,
            }),
        };
        let plan = check_composed_interval(&request, record.as_ref(), construction)
            .map_err(ObservationQueryRefusal::one)?;
        let rule = if construction == antecedent_stats::DRAW_EXCHANGEABLE_RANK_CONSTRUCTION {
            Some(antecedent_stats::QuantileRule::ExchangeableRank)
        } else if construction == antecedent_stats::DRAW_INTERPOLATED_CONSTRUCTION {
            Some(antecedent_stats::QuantileRule::Interpolated)
        } else {
            None
        };
        let bounds = match rule {
            Some(rule) => {
                let candidate = antecedent_stats::draw_interval_candidate(
                    &draws.column(index),
                    plan.nominal_level,
                    rule,
                )
                .map_err(|error| {
                    ObservationQueryRefusal::of(
                        antecedent_core::reason_code!("invalid_argument"),
                        "observe",
                        antecedent_core::reason_details::observation_query::INVALID_INTERVAL,
                        error.to_string(),
                    )
                })?;
                Some((candidate.lower, candidate.upper))
            }
            None => None,
        };
        Ok(ParameterInterval {
            quantity: quantity.to_owned(),
            coordinate_id: plan.coordinate.id(),
            record_id: plan.record_id,
            calibration: super::joint_law_composed_basis::slot_for(
                crate::support::units_generated::STRUCTURAL_COUNT_FITTED_INTERVAL.as_str(),
                &basis,
            ),
            construction: plan.construction,
            nominal_level: plan.nominal_level,
            label: plan.label,
            bounds,
        })
    }

    /// `(level, probability)` of the construct given a measured signal.
    #[must_use]
    pub fn construct_posterior(&self) -> Option<Vec<(String, f64)>> {
        match &self.wire.result {
            ObservationResultWire::Conditional { construct_posterior: Some(p), .. } => {
                Some(levels_of(p))
            }
            _ => None,
        }
    }

    /// `(level, probability)` of the outcome of an interventional claim.
    #[must_use]
    pub fn interventional_levels(&self) -> Option<Vec<(String, f64)>> {
        match &self.wire.result {
            ObservationResultWire::Interventional { levels, .. } => Some(levels_of(levels)),
            _ => None,
        }
    }

    /// The two laws of a paired claim: `(conditioning, intervention, largest
    /// absolute difference)`.
    #[must_use]
    pub fn paired(&self) -> Option<PairedLaws> {
        match &self.wire.result {
            ObservationResultWire::Paired {
                conditioning,
                intervention,
                max_abs_difference_bits,
                ..
            } => Some((
                levels_of(conditioning),
                levels_of(intervention),
                f64::from_bits(*max_abs_difference_bits),
            )),
            _ => None,
        }
    }

    /// The observations of a threshold-crossing claim:
    /// `(signal level, probability of observing it, conditional probability,
    /// crosses)`, and the total probability of a crossing observation.
    #[must_use]
    pub fn threshold_rows(&self) -> Option<ThresholdRows> {
        match &self.wire.result {
            ObservationResultWire::ThresholdCrossing { crossing_probability_bits, rows } => Some((
                rows.iter()
                    .map(|(l, p, c, x)| (l.clone(), f64::from_bits(*p), f64::from_bits(*c), *x))
                    .collect(),
                f64::from_bits(*crossing_probability_bits),
            )),
            _ => None,
        }
    }

    /// `(hypothesis, posterior probability)` of a finite-posterior claim.
    #[must_use]
    pub fn posterior(&self) -> Option<Vec<(String, f64)>> {
        match &self.wire.result {
            ObservationResultWire::FinitePosterior { posterior, .. } => Some(levels_of(posterior)),
            _ => None,
        }
    }

    /// `(alpha, beta, predictive success probability)` of a conjugate claim.
    #[must_use]
    pub fn conjugate_posterior(&self) -> Option<(f64, f64, f64)> {
        match &self.wire.result {
            ObservationResultWire::ConjugatePosterior {
                alpha_bits,
                beta_bits,
                predictive_success_bits,
            } => Some((
                f64::from_bits(*alpha_bits),
                f64::from_bits(*beta_bits),
                f64::from_bits(*predictive_success_bits),
            )),
            _ => None,
        }
    }

    /// The Bayes factor of a required-factor claim.
    #[must_use]
    pub fn required_factor(&self) -> Option<f64> {
        match &self.wire.result {
            ObservationResultWire::RequiredBayesFactor { factor_bits, .. } => {
                Some(f64::from_bits(*factor_bits))
            }
            _ => None,
        }
    }

    /// `(observations, probability at that count)` of a required-observations
    /// claim.
    #[must_use]
    pub fn required_observations(&self) -> Option<(u64, f64)> {
        match &self.wire.result {
            ObservationResultWire::RequiredObservations { observations, value_bits, .. } => {
                Some((*observations, f64::from_bits(*value_bits)))
            }
            _ => None,
        }
    }
}

fn measured_wire(
    slot: &ObservedSlot,
    indicator: &MeasuredIndicator,
) -> Result<MeasuredSlotWire, ObservationQueryRefusal> {
    let Some(model) = &indicator.model else {
        return Err(ObservationQueryRefusal::of(
            antecedent_core::reason_code!("proxy_offered_as_construct"),
            "observe",
            antecedent_core::reason_details::observation_query::MEASURED_AS_CONSTRUCT,
            slot.variable_id.clone(),
        ));
    };
    Ok(MeasuredSlotWire {
        construct: slot.variable_id.clone(),
        indicator_id: indicator.indicator_id.clone(),
        indicator_kind: indicator.kind.as_str().to_owned(),
        recorded_level: slot.level.clone(),
        positive_level: indicator.positive_level.clone(),
        representation_system: indicator.representation.coordinate_system_id.clone(),
        representation_version: indicator.representation.version,
        model: model_to_wire(model),
    })
}

/// Seal a query that runs on a declared model (no composed premises).
///
/// Used by posterior-update and evidence-requirement routes without a composed model.
pub(crate) fn seal_declared_query(
    query: ObservationQueryWire,
    basis: InferenceBasis,
    ctx: &ExecutionContext,
) -> Result<ObservationClaim, ObservationQueryRefusal> {
    seal_compiled(None, query, basis, ctx)
}

struct DeclaredObservationProgram<'a> {
    spec: Option<&'a antecedent_model::compose::ComposedModelSpec>,
    query: ObservationQueryWire,
    basis: InferenceBasis,
    lowered: Arc<LoweredProgram>,
}

impl CompiledProgramHandle for DeclaredObservationProgram<'_> {
    fn program(&self) -> &Arc<LoweredProgram> {
        &self.lowered
    }
}

// ------------------------------------------------ aggregate and interval evidence

pub use antecedent_contract::observation_query::{AggregateEvidence, ContinuousAggregate};
use antecedent_contract::observation_query::{
    ContinuousEvidenceRequest, check_continuous_evidence,
};
use antecedent_io::observation_query_artifact::{
    AggregateEvidenceWire, AggregateRowWire, ConditionalLawWire, ConditioningDrawsWire,
};
use antecedent_stats::result_law::{
    AlignmentKey, DrawsLaw, EmpiricalMean, EmpiricalSettings, GaussianLaw, LinearFunctional,
    NormalityBasis, ResultLaw, ResultLawError,
};

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "observation-query";

/// The draws evidence is applied to when it is not an exact value on a Gaussian law: interval
/// evidence needs them. The count and the seed fix the draw set; neither enters the identity of
/// the conditional law.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AggregateSampling {
    /// Number of draws taken from the law before the evidence is applied.
    pub draws: u32,
    /// Seed of the draw stream.
    pub seed: u64,
}

/// A request for the conditional joint law of a linear-Gaussian composition, given recorded
/// values, aggregate values (with optional observation noise) and intervals on variables or
/// aggregates, optionally under `do(...)`.
#[derive(Clone, Debug, PartialEq)]
pub struct AggregateObservationRequest {
    /// The outcome variable whose mean and variance the claim also answers.
    pub outcome: String,
    /// `(variable, value)` set by intervention.
    pub interventions: Vec<(String, f64)>,
    /// `(variable, value)` recorded exactly.
    pub observed: Vec<(String, f64)>,
    /// Evidence on linear aggregates of the variables.
    pub aggregates: Vec<AggregateEvidence>,
    /// The draws interval evidence is applied to; required exactly when there is any.
    pub sampling: Option<AggregateSampling>,
}

/// The conditional law of a claim, with its own identity.
///
/// Exact aggregate values give a Gaussian law on the declared-model basis. Interval evidence
/// gives weighted draws: every statement taken from them is an empirical statement with its
/// Monte Carlo bound, and the law declares no CDF, quantile or density.
#[derive(Clone, Debug, PartialEq)]
pub struct ConditionalLaw {
    identity: String,
    base_identity: String,
    variables: Vec<String>,
    law: ResultLaw,
}

impl ConditionalLaw {
    /// The identity of the conditional law (lowercase hex): derived from the base law's identity
    /// and the evidence, not from the draw count or the seed.
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// The identity of the law that was conditioned.
    #[must_use]
    pub fn base_identity(&self) -> &str {
        &self.base_identity
    }

    /// The variables, in the order of the law's coordinates.
    #[must_use]
    pub fn variables(&self) -> &[String] {
        &self.variables
    }

    /// The law.
    #[must_use]
    pub const fn law(&self) -> &ResultLaw {
        &self.law
    }

    fn index_of(&self, variable: &str) -> Result<usize, ResultLawError> {
        self.variables
            .iter()
            .position(|name| name == variable)
            .ok_or(ResultLawError::Shape { reason: "the law has no such variable" })
    }

    /// `P(variable <= t)` of a Gaussian conditional law; a draw-set law declares no CDF and
    /// refuses.
    ///
    /// # Errors
    /// An unknown variable, or `UndeclaredOperation` for a draw set.
    pub fn cdf(&self, variable: &str, t: f64) -> Result<f64, ResultLawError> {
        let index = self.index_of(variable)?;
        self.law.cdf(&LinearFunctional::coordinate(self.variables.len(), index)?, t)
    }

    /// The empirical mean of `variable` with its Monte Carlo standard error, for a draw-set law.
    ///
    /// # Errors
    /// An unknown variable, a law that is not a draw set (its mean is declared, read from
    /// [`Self::law`]), or too few effective draws.
    pub fn empirical_mean(
        &self,
        variable: &str,
        confidence: f64,
        ctx: &ExecutionContext,
    ) -> Result<EmpiricalMean, ResultLawError> {
        let index = self.index_of(variable)?;
        let ResultLaw::Draws(draws) = &self.law else {
            return Err(ResultLawError::Shape {
                reason: "the law is declared Gaussian: read its mean directly",
            });
        };
        draws.mean_statement(
            &LinearFunctional::coordinate(self.variables.len(), index)?,
            &EmpiricalSettings::new(confidence)?,
            ctx,
        )
    }

    /// The mean and variance of one variable: declared for a Gaussian law, the weighted draws'
    /// estimates for a draw set.
    fn outcome_moments(&self, variable: &str) -> Option<(f64, f64)> {
        let index = self.index_of(variable).ok()?;
        let n = self.variables.len();
        match &self.law {
            ResultLaw::Gaussian(gaussian) => {
                Some((gaussian.mean()[index], gaussian.covariance()[index * n + index]))
            }
            ResultLaw::Draws(draws) => {
                let values = draws.values();
                let rows = draws.len();
                let weight = |row: usize| draws.weights().map_or(1.0 / rows as f64, |w| w[row]);
                let mean: f64 = (0..rows).map(|row| weight(row) * values[row * n + index]).sum();
                let variance: f64 = (0..rows)
                    .map(|row| weight(row) * (values[row * n + index] - mean).powi(2))
                    .sum();
                Some((mean, variance))
            }
            _ => None,
        }
    }
}

fn from_bits(bits: &[u64]) -> Vec<f64> {
    bits.iter().map(|b| f64::from_bits(*b)).collect()
}

impl ObservationClaim {
    /// The conditional joint law of a claim made through
    /// [`PreparedMechanismComposition::observe_aggregates`], rebuilt from the stored result;
    /// `None` for any other claim.
    #[must_use]
    pub fn conditional_law(&self) -> Option<ConditionalLaw> {
        let ObservationResultWire::ConditionalLaw {
            variables,
            base_law_identity,
            law_identity,
            law,
            ..
        } = &self.wire.result
        else {
            return None;
        };
        let rebuilt = match law {
            ConditionalLawWire::Gaussian { mean_bits, covariance_bits } => ResultLaw::Gaussian(
                GaussianLaw::new(
                    from_bits(mean_bits),
                    &from_bits(covariance_bits),
                    NormalityBasis::DeclaredModelLaw,
                )
                .ok()?,
            ),
            ConditionalLawWire::Draws { values_bits, weights_bits, alignment_digest, .. } => {
                ResultLaw::Draws(
                    DrawsLaw::new(
                        from_bits(values_bits),
                        variables.len(),
                        Some(from_bits(weights_bits)),
                        // The draws are rows of one joint law only under the stored key; the digest
                        // of that key is carried as a declared block so no other set pairs with it.
                        AlignmentKey::DeclaredBlock(SemanticDigest::from_bytes(
                            antecedent_core::digest_from_hex(alignment_digest)?,
                        )),
                    )
                    .ok()?,
                )
            }
        };
        Some(ConditionalLaw {
            identity: law_identity.clone(),
            base_identity: base_law_identity.clone(),
            variables: variables.clone(),
            law: rebuilt,
        })
    }
}

fn aggregate_row_wire(aggregate: &ContinuousAggregate) -> AggregateRowWire {
    AggregateRowWire {
        name: aggregate.name.clone(),
        terms: aggregate.terms.iter().map(|(v, w)| (v.clone(), w.to_bits())).collect(),
    }
}

impl PreparedMechanismComposition {
    /// The conditional joint law of this linear-Gaussian composition given recorded values,
    /// aggregate values (optionally noisy) and intervals, under `do(interventions)` when there
    /// are any.
    ///
    /// Aggregate values on the Gaussian law are exact: the claim's law is Gaussian on the
    /// declared-model basis. Interval evidence is applied to draws: the claim's law is the
    /// weighted draw set, and every statement from it is an empirical statement with its Monte
    /// Carlo bound. The law carries an identity derived from the base law and the evidence.
    ///
    /// Published as `structural.aggregate_observation`.
    ///
    /// # Errors
    /// The support refusal of the unit in a release build; a finite composition; any refusal
    /// of the evidence check (blank, duplicate, unknown or
    /// inconsistent evidence, an empty interval); interval evidence without draws; evidence of
    /// probability zero or no draw satisfying it; inadmissible work or memory; cancellation.
    pub fn observe_aggregates(
        &self,
        request: &AggregateObservationRequest,
        ctx: &ExecutionContext,
    ) -> Result<ObservationClaim, ObservationQueryRefusal> {
        check_cancelled(ctx)?;
        if !matches!(self.family(), MechanismFamily::LinearGaussian) {
            return Err(ObservationQueryRefusal::of(
                antecedent_core::reason_code!("route_not_supported"),
                "observe",
                antecedent_core::reason_details::observation_query::REQUEST_UNSUPPORTED,
                "aggregate evidence on a finite composition",
            ));
        }
        check_continuous_evidence(&ContinuousEvidenceRequest {
            assignments: ContinuousSlotsRequest {
                operation: if request.interventions.is_empty() {
                    ObservationOperation::Conditioning
                } else {
                    ObservationOperation::Intervention
                },
                outcome_id: &request.outcome,
                observed: &request.observed,
                interventions: &request.interventions,
            },
            aggregates: &request.aggregates,
            variables: None,
        })
        .map_err(ObservationQueryRefusal::one)?;
        let mut aggregates = Vec::with_capacity(request.aggregates.len());
        for evidence in &request.aggregates {
            aggregates.push(match evidence {
                AggregateEvidence::Value { aggregate, value, noise_variance } => {
                    AggregateEvidenceWire::Value {
                        row: aggregate_row_wire(aggregate),
                        value_bits: value.to_bits(),
                        noise_variance_bits: noise_variance.map(f64::to_bits),
                    }
                }
                AggregateEvidence::Interval { aggregate, lower, upper } => {
                    AggregateEvidenceWire::Interval {
                        row: aggregate_row_wire(aggregate),
                        lower_bits: lower.to_bits(),
                        upper_bits: upper.to_bits(),
                    }
                }
                other => {
                    return Err(ObservationQueryRefusal::of(
                        antecedent_core::reason_code!("route_not_supported"),
                        "observe",
                        antecedent_core::reason_details::observation_query::REQUEST_UNSUPPORTED,
                        other.aggregate().name.clone(),
                    ));
                }
            });
        }
        let query = ObservationQueryWire::GaussianAggregateOutcome {
            outcome: request.outcome.clone(),
            interventions: real_bits(&request.interventions),
            observed: real_bits(&request.observed),
            aggregates,
            sampling: request
                .sampling
                .map(|s| ConditioningDrawsWire { draws: s.draws, seed: s.seed }),
        };
        seal_compiled(Some(self.spec()), query, InferenceBasis::DeclaredModel, ctx)
    }
}

/// What one observation query lowers to: its program cell, plan id, functional, graph class and
/// reading.
struct ObservationFamily {
    cell: ProgramCell,
    plan_id: &'static str,
    functional: FunctionalKind,
    graph_class: &'static str,
    reading: super::supplied_terminal::Reading,
}

/// The program family of `query`, which runs on a composed model when `composed`; `None` for a
/// query no sealed claim of that shape answers.
fn observation_family(composed: bool, query: &ObservationQueryWire) -> Option<ObservationFamily> {
    use super::supplied_terminal::Reading;
    use ObservationQueryWire as Query;

    let (cell, plan_id, functional, graph_class, reading) = match (composed, query) {
        (true, Query::ParameterRedraw { .. }) => (
            ProgramCell::DeclaredObservation,
            "observation.parameter_redraw.v1",
            FunctionalKind::ConditionalObservation,
            "composed_model",
            Reading::Posterior,
        ),
        (true, Query::GaussianAggregateOutcome { sampling, .. }) => (
            ProgramCell::AggregateObservation,
            "observation.aggregate_query.v1",
            FunctionalKind::ConditionalObservation,
            "composed_model",
            // Evidence applied to draws is a Monte Carlo reading; exact values are exact.
            if sampling.is_some() { Reading::MonteCarlo } else { Reading::Exact },
        ),
        (
            true,
            Query::ConditionalOutcome { .. }
            | Query::InterventionalOutcome { .. }
            | Query::ConditioningVersusIntervention { .. }
            | Query::ThresholdCrossing { .. }
            | Query::GaussianOutcome { .. }
            | Query::ConditionalInterventionalOutcome { .. },
        ) => (
            ProgramCell::DeclaredObservation,
            "observation.model_query.v1",
            FunctionalKind::ConditionalObservation,
            "composed_model",
            Reading::Exact,
        ),
        (false, Query::FinitePosterior { .. } | Query::ConjugatePosterior { .. }) => (
            ProgramCell::ObservationPosteriorUpdate,
            "observation.posterior_update.v1",
            FunctionalKind::PropagatedChain,
            "none",
            Reading::Exact,
        ),
        (
            false,
            Query::RequiredBayesFactor { .. }
            | Query::RequiredObservationsBinarySignal { .. }
            | Query::RequiredObservationsConjugate { .. },
        ) => (
            ProgramCell::ObservationEvidenceRequirement,
            "observation.evidence_requirement.v1",
            FunctionalKind::PropagatedChain,
            "none",
            Reading::Exact,
        ),
        _ => return None,
    };
    Some(ObservationFamily { cell, plan_id, functional, graph_class, reading })
}

/// Lower the canonical `query` over `premises` read under `basis` to the program of its family:
/// the one lowering a sealed claim and the replay of its artifact share, so both run as the same
/// program. `Ok(None)` for a query with no sealed-claim family; the error is the text of a
/// declaration that cannot be lowered.
fn lowered_observation(
    premises: Option<&MechanismCompositionPremisesWire>,
    query: &ObservationQueryWire,
    basis: &str,
) -> Result<Option<(ProgramCell, Arc<LoweredProgram>)>, String> {
    use super::supplied_terminal::{Reading, TerminalSpec, lower};

    let Some(ObservationFamily { cell, plan_id, functional, graph_class, reading }) =
        observation_family(premises.is_some(), query)
    else {
        return Ok(None);
    };
    let declaration =
        antecedent_io::to_cbor(&(premises, query, basis)).map_err(|error| error.to_string())?;
    let lowered = lower(TerminalSpec {
        cell,
        plan_id,
        functional,
        graph_class,
        question: CanonicalWriter::digest_bytes(
            "antecedent.declared_observation.question.v1",
            &declaration,
        ),
        evaluator: query.operation(),
        reading,
        role: EvidenceRole::Observations,
        composition: Composition::Single,
        decision: None,
        claim: Some(if reading == Reading::Posterior {
            ClaimKind::Mixture
        } else {
            ClaimKind::Point
        }),
    })
    .map_err(|error| error.to_string())?;
    Ok(Some((cell, lowered)))
}

fn seal_compiled(
    spec: Option<&antecedent_model::compose::ComposedModelSpec>,
    query: ObservationQueryWire,
    basis: InferenceBasis,
    ctx: &ExecutionContext,
) -> Result<ObservationClaim, ObservationQueryRefusal> {
    use super::supplied_terminal::admit_compile;

    check_cancelled(ctx)?;
    let invalid = |message| {
        ObservationQueryRefusal::of(
            antecedent_core::reason_code!("invalid_argument"),
            "observe",
            antecedent_core::reason_details::observation_query::INVALID_DECLARATION,
            message,
        )
    };
    admit_compile(ctx).map_err(|error| invalid(error.to_string()))?;
    let query = query.canonical();
    let premises = spec.map(MechanismCompositionPremisesWire::from_spec);
    let Some((_, lowered)) =
        lowered_observation(premises.as_ref(), &query, basis.as_str()).map_err(invalid)?
    else {
        return Err(invalid("query differs from its declared observation family".into()));
    };
    let program = DeclaredObservationProgram { spec, query, basis, lowered };
    let scoped = ctx.enter_lowered_dispatch(program.lowered.identity());
    let publication =
        gate_program(&scoped, &program).map_err(|refusal| unsupported_refusal(&refusal))?;
    publication.finish(seal(program.spec, program.query, program.basis, &scoped))
}

fn seal(
    spec: Option<&antecedent_model::compose::ComposedModelSpec>,
    query: ObservationQueryWire,
    basis: InferenceBasis,
    ctx: &ExecutionContext,
) -> Result<ObservationClaim, ObservationQueryRefusal> {
    check_cancelled(ctx)?;
    let wire =
        ObservationQueryArtifactWire::seal(spec, query, basis, ctx).map_err(artifact_refusal)?;
    Ok(ObservationClaim { wire })
}

/// Recorded conditioning and the optional measured signal occupy separate axes.
struct ConditioningSlots {
    observed: Vec<(String, String)>,
    measured: Option<MeasuredSlotWire>,
}

/// Split conditioning slots into direct recorded values and the one measured
/// signal, if any.
fn split_slots(slots: &[ObservedSlot]) -> Result<ConditioningSlots, ObservationQueryRefusal> {
    let mut observed = Vec::new();
    let mut measured = None;
    for slot in slots {
        match &slot.value {
            SlotValue::Direct => observed.push((slot.variable_id.clone(), slot.level.clone())),
            SlotValue::Measured(indicator) => measured = Some(measured_wire(slot, indicator)?),
        }
    }
    Ok(ConditioningSlots { observed, measured })
}

/// A finite-model query with several recorded noisy indicators of one
/// construct. Their measurement errors are explicitly declared independent
/// conditional on that construct; the resulting law remains model conditional.
#[derive(Clone, Debug, PartialEq)]
pub struct JointMeasuredObservationRequest {
    /// Outcome whose conditional level law is requested.
    pub outcome: String,
    /// Direct recorded values and measured indicator slots.
    pub conditioning: Vec<ObservedSlot>,
    /// Optional hard interventions applied before conditioning.
    pub interventions: Vec<(String, String)>,
    /// Must be `conditionally_independent_given_construct`.
    pub dependence: String,
}

/// A complete joint indicator-error law for one finite construct. The law
/// gives every indicator combination under each construct level, so dependent
/// errors do not need an artificial conditional-independence premise.
#[derive(Clone, Debug, PartialEq)]
pub struct DependentMeasuredObservationRequest {
    /// Outcome whose conditional level law is requested.
    pub outcome: String,
    /// Exact direct observations.
    pub observed: Vec<(String, String)>,
    /// Recorded indicator identity and level.
    pub measured: Vec<(String, String)>,
    /// Optional hard interventions applied before conditioning.
    pub interventions: Vec<(String, String)>,
    /// Complete scoped joint error law, including its evidence identity.
    pub error_law: DependentMeasurementWire,
}

/// The same retained six-layer observation plan under the version-4
/// dependent-error measurement rule.
pub type DependentMeasuredObservationPlan = JointMeasuredObservationPlan;

/// A retained six-layer program for a joint measured-signal observation.
#[derive(Clone, Debug)]
pub struct JointMeasuredObservationPlan {
    composition: PreparedMechanismComposition,
    query: ObservationQueryWire,
    lowered: Arc<LoweredProgram>,
}

impl CompiledProgramHandle for JointMeasuredObservationPlan {
    fn program(&self) -> &Arc<LoweredProgram> {
        &self.lowered
    }
}

/// The refusal a release build returns when the unit an observation program runs under is not
/// supported.
pub(crate) fn unsupported_refusal(
    refusal: &antecedent_core::NotSupported,
) -> ObservationQueryRefusal {
    ObservationQueryRefusal::of(
        refusal.code(),
        "observe",
        antecedent_core::reason_details::observation_query::REQUEST_UNSUPPORTED,
        refusal.to_string(),
    )
}

/// Pass the support gate of the unit the plan's route runs under with the dispatch-scoped
/// context: a release build refuses a route whose unit is not supported.
pub(crate) fn gate_observation_program(
    ctx: &ExecutionContext,
    plan: &JointMeasuredObservationPlan,
) -> Result<ProgramPublication, ObservationQueryRefusal> {
    gate_program(ctx, plan).map_err(|refusal| unsupported_refusal(&refusal))
}

impl JointMeasuredObservationPlan {
    /// Every layer of the compiled measurement and observation program.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        &self.lowered
    }

    /// Inspect the program without evaluating the requested law.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        CompiledProgramHandle::plan_view(self)
    }

    /// Condition the intervened or observational finite law on the joint
    /// measurement likelihood inside the retained compiler dispatch.
    ///
    /// # Errors
    /// An invalid model, impossible evidence or cancellation.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<ObservationClaim, ObservationQueryRefusal> {
        let scoped = ctx.enter_lowered_dispatch(self.lowered.identity());
        let publication = gate_observation_program(&scoped, self)?;
        publication.finish(self.evaluate_declared(&scoped))
    }

    fn evaluate_declared(
        &self,
        scoped: &ExecutionContext,
    ) -> Result<ObservationClaim, ObservationQueryRefusal> {
        seal(
            Some(self.composition.spec()),
            self.query.clone(),
            InferenceBasis::DeclaredModel,
            scoped,
        )
    }

    /// Reexecute the retained model and query, then independently
    /// consume an exported v3 observation artifact and compare every result bit.
    ///
    /// # Errors
    /// A different program identity, query, premise or numerical result.
    pub fn consume(
        &self,
        bytes: &[u8],
        expected_program: SemanticDigest,
        ctx: &ExecutionContext,
    ) -> Result<ObservationClaim, ObservationQueryRefusal> {
        let scoped = ctx.enter_lowered_dispatch(self.lowered.identity());
        let _admission = gate_observation_program(&scoped, self)?;
        if expected_program != self.lowered.identity() {
            return Err(ObservationQueryRefusal::of(
                antecedent_core::reason_code!("invalid_argument"),
                "observe",
                antecedent_core::reason_details::observation_query::INVALID_DECLARATION,
                "joint measurement program identity mismatch",
            ));
        }
        let replayed = ObservationClaim::from_artifact(bytes, None, &scoped)?;
        let produced = self.evaluate_declared(&scoped)?;
        if replayed.query() != &self.query
            || replayed.identity() != produced.identity()
            || replayed.result() != produced.result()
        {
            return Err(ObservationQueryRefusal::of(
                antecedent_core::reason_code!("invalid_argument"),
                "observe",
                antecedent_core::reason_details::observation_query::INVALID_DECLARATION,
                "joint measurement artifact differs from its compiler program",
            ));
        }
        Ok(replayed)
    }
}

impl PreparedMechanismComposition {
    /// Compile a joint noisy-indicator observation on the complete finite
    /// model. Existing one-indicator queries retain their original semantics.
    ///
    /// # Errors
    /// A non-finite model, invalid slots, missing measurement model or
    /// undeclared error dependence is refused before evaluation.
    #[allow(clippy::too_many_lines, reason = "the steps read in order in one place")]
    pub fn compile_joint_measured_observation(
        &self,
        request: &JointMeasuredObservationRequest,
    ) -> Result<JointMeasuredObservationPlan, ObservationQueryRefusal> {
        if self.family() != MechanismFamily::Tabular {
            return Err(ObservationQueryRefusal::of(
                antecedent_core::reason_code!("route_not_supported"),
                "observe",
                antecedent_core::reason_details::observation_query::INVALID_DECLARATION,
                "joint measured indicators require a finite composed model",
            ));
        }
        let slots = ObservationSlotsRequest {
            operation: if request.interventions.is_empty() {
                ObservationOperation::Conditioning
            } else {
                ObservationOperation::Intervention
            },
            outcome_id: &request.outcome,
            conditioning: &request.conditioning,
            interventions: &request.interventions,
        };
        check_joint_measured_slots(&slots, &request.dependence)
            .map_err(ObservationQueryRefusal::one)?;
        let mut observed = Vec::new();
        let mut measured = Vec::new();
        for slot in &request.conditioning {
            match &slot.value {
                SlotValue::Direct => observed.push((slot.variable_id.clone(), slot.level.clone())),
                SlotValue::Measured(indicator) => measured.push(measured_wire(slot, indicator)?),
            }
        }
        let query = ObservationQueryWire::JointMeasuredOutcome {
            outcome: request.outcome.clone(),
            interventions: request.interventions.clone(),
            observed,
            measured,
            dependence: request.dependence.clone(),
        }
        .canonical();
        let premises = MechanismCompositionPremisesWire::from_spec(self.spec());
        let premises_bytes = antecedent_io::to_cbor(&premises).map_err(|error| {
            ObservationQueryRefusal::of(
                antecedent_core::reason_code!("invalid_argument"),
                "observe",
                antecedent_core::reason_details::observation_query::INVALID_DECLARATION,
                error.to_string(),
            )
        })?;
        let query_bytes = antecedent_io::to_cbor(&query).map_err(|error| {
            ObservationQueryRefusal::of(
                antecedent_core::reason_code!("invalid_argument"),
                "observe",
                antecedent_core::reason_details::observation_query::INVALID_DECLARATION,
                error.to_string(),
            )
        })?;
        let mut writer = CanonicalWriter::new("antecedent.joint_measured_observation_program.v1");
        writer.bytes(&premises_bytes).bytes(&query_bytes);
        let digest = writer.finish();
        let model_digest = CanonicalWriter::digest_bytes(
            "antecedent.joint_measured_observation_model.v1",
            &premises_bytes,
        );
        let scientific = ScientificProblem {
            runtime_query: None,
            identity_scope: ProgramIdentityScope::Semantic,
            target: ProblemTarget::QueryFunctional {
                kind: FunctionalKind::ConditionalObservation,
                outcome: None,
                query: digest,
            },
            plan_id: Arc::from("joint_measured_observation.v1"),
            data: DataClassification::Tabular,
            graph_class: "composed_finite_model",
            query_variables: Arc::from(Vec::new()),
            source_digest: Some(model_digest),
            support_coordinate: None,
            supported: false,
            support_status: None,
        };
        let identification = IdentificationLayer::NonGraphical(Arc::new(
            NonGraphicalIdentification::SpecifiedModelConditional { model: model_digest },
        ));
        let models = query.clone();
        let ObservationQueryWire::JointMeasuredOutcome { measured, .. } = models else {
            unreachable!("the compiler created a joint measured query")
        };
        let slots: Vec<ModelSlot> = measured
            .iter()
            .map(|indicator| ModelSlot {
                role: ModelRole::Mechanism,
                family: Arc::from(format!("joint_measurement.{}", indicator.indicator_id)),
                inputs: Arc::from(Vec::new()),
                output: None,
            })
            .collect();
        let design = DesignShape::not_design_based(
            "exact finite model enumeration with declared measurement likelihood",
        );
        let statistical = StatisticalProgram {
            identifier: None,
            estimator: None,
            realization: Realization::ExactPoint {
                evaluator: Arc::from("joint_measured_observation.conditional_law"),
            },
            models: Arc::from(slots),
            folds: None,
            resampling: None,
            posterior: None,
            design,
            operators: Arc::from(Vec::new()),
        };
        let evidence = EvidenceDecisionProgram {
            sources: Arc::from(vec![
                EvidenceSourceRef { role: EvidenceRole::Observations, digest: Some(model_digest) },
                EvidenceSourceRef { role: EvidenceRole::Observations, digest: Some(digest) },
            ]),
            composition: Composition::Chained { stages: measured.len() + 1 },
            decision: None,
            planning: None,
            chain: None,
        };
        let quote = (measured.len() as u64 + 1).saturating_mul(1024);
        let mut operators = Vec::with_capacity(measured.len() + 2);
        for effect in std::iter::once(PhysicalEffect::Read)
            .chain(std::iter::repeat_n(PhysicalEffect::Condition, measured.len() + 1))
        {
            operators.push(
                PhysicalOperator::declare(effect)
                    .estimates(ByteEstimates::absent().with_output(quote))
                    .build()
                    .map_err(|error| {
                        ObservationQueryRefusal::of(
                            antecedent_core::reason_code!("invalid_argument"),
                            "observe",
                            antecedent_core::reason_details::observation_query::INVALID_DECLARATION,
                            error.to_string(),
                        )
                    })?,
            );
        }
        let physical = PhysicalLayer { operators: Arc::from(operators), design };
        let claim =
            ClaimDemand { uncertainty: UncertaintyReading::None, kind: Some(ClaimKind::Point) };
        let lowered = Arc::new(
            StandaloneCompositionLoweredParts {
                cell: ProgramCell::JointMeasuredObservation,
                scientific,
                identification,
                statistical,
                evidence,
                physical,
                claim,
            }
            .finish(),
        );
        Ok(JointMeasuredObservationPlan { composition: self.clone(), query, lowered })
    }

    /// Compile conditioning on a complete dependent-error indicator table.
    /// The table and its evidence identity are bound to a separate scientific
    /// program and version-4 artifact. All numeric conditioning occurs only
    /// after compilation and is replayed by the artifact consumer.
    ///
    /// # Errors
    /// Non-finite composition, invalid direct observations or intervention,
    /// missing scope, or physical program refusal.
    #[allow(clippy::too_many_lines, reason = "the steps read in order in one place")]
    pub fn compile_dependent_measured_observation(
        &self,
        request: &DependentMeasuredObservationRequest,
    ) -> Result<DependentMeasuredObservationPlan, ObservationQueryRefusal> {
        let invalid = |detail: String| {
            ObservationQueryRefusal::of(
                antecedent_core::reason_code!("invalid_argument"),
                "observe",
                antecedent_core::reason_details::observation_query::INVALID_DECLARATION,
                detail,
            )
        };
        if self.family() != MechanismFamily::Tabular {
            return Err(invalid("dependent indicators require a finite composed model".into()));
        }
        if request.error_law.construct.trim().is_empty()
            || request.error_law.population_id != self.spec().target.population
            || request.error_law.evidence_id.trim().is_empty()
            || request.observed.iter().any(|(variable, _)| variable == &request.error_law.construct)
        {
            return Err(invalid(
                "dependent measurement needs one scoped, evidenced latent construct".into(),
            ));
        }
        let direct: Vec<ObservedSlot> = request
            .observed
            .iter()
            .map(|(variable, level)| ObservedSlot {
                variable_id: variable.clone(),
                level: level.clone(),
                provenance: SlotProvenance::Recorded,
                value: SlotValue::Direct,
            })
            .collect();
        check_observation_slots(&ObservationSlotsRequest {
            operation: if request.interventions.is_empty() {
                ObservationOperation::Conditioning
            } else {
                ObservationOperation::Intervention
            },
            outcome_id: &request.outcome,
            conditioning: &direct,
            interventions: &request.interventions,
        })
        .map_err(ObservationQueryRefusal::one)?;
        let query = ObservationQueryWire::DependentMeasuredOutcome {
            outcome: request.outcome.clone(),
            interventions: request.interventions.clone(),
            observed: request.observed.clone(),
            measured: request.measured.clone(),
            error_law: request.error_law.clone(),
        }
        .canonical();
        antecedent_io::observation_query_artifact::check_query_bounds(&query)
            .map_err(artifact_refusal)?;
        let premises = MechanismCompositionPremisesWire::from_spec(self.spec());
        let premises_bytes =
            antecedent_io::to_cbor(&premises).map_err(|error| invalid(error.to_string()))?;
        let query_bytes =
            antecedent_io::to_cbor(&query).map_err(|error| invalid(error.to_string()))?;
        let mut writer =
            CanonicalWriter::new("antecedent.dependent_measured_observation_program.v1");
        writer.bytes(&premises_bytes).bytes(&query_bytes);
        let digest = writer.finish();
        let model_digest = CanonicalWriter::digest_bytes(
            "antecedent.dependent_measured_observation_model.v1",
            &premises_bytes,
        );
        let scientific = ScientificProblem {
            runtime_query: None,
            identity_scope: ProgramIdentityScope::Semantic,
            target: ProblemTarget::QueryFunctional {
                kind: FunctionalKind::ConditionalObservation,
                outcome: None,
                query: digest,
            },
            plan_id: Arc::from("dependent_measured_observation.v1"),
            data: DataClassification::Tabular,
            graph_class: "composed_finite_model_dependent_measurement",
            query_variables: Arc::from(Vec::new()),
            source_digest: Some(model_digest),
            support_coordinate: None,
            supported: false,
            support_status: None,
        };
        let identification = IdentificationLayer::NonGraphical(Arc::new(
            NonGraphicalIdentification::SpecifiedModelConditional { model: model_digest },
        ));
        let statistical = StatisticalProgram {
            identifier: None,
            estimator: None,
            realization: Realization::ExactPoint {
                evaluator: Arc::from("dependent_measured_observation.joint_likelihood"),
            },
            models: Arc::from(vec![ModelSlot {
                role: ModelRole::Mechanism,
                family: Arc::from("joint_dependent_measurement"),
                inputs: Arc::from(Vec::new()),
                output: None,
            }]),
            folds: None,
            resampling: None,
            posterior: None,
            design: DesignShape::not_design_based(
                "exact finite model enumeration with declared joint error law",
            ),
            operators: Arc::from(Vec::new()),
        };
        let evidence = EvidenceDecisionProgram {
            sources: Arc::from(vec![
                EvidenceSourceRef { role: EvidenceRole::Observations, digest: Some(model_digest) },
                EvidenceSourceRef { role: EvidenceRole::Observations, digest: Some(digest) },
            ]),
            composition: Composition::Chained { stages: 2 },
            decision: None,
            planning: None,
            chain: None,
        };
        let design = DesignShape::not_design_based(
            "exact finite model enumeration with declared joint error law",
        );
        let quote = (request.error_law.probability_bits.len() as u64)
            .saturating_mul(8)
            .saturating_add(1024);
        let physical = PhysicalLayer {
            operators: Arc::from([
                PhysicalOperator::declare(PhysicalEffect::Read)
                    .estimates(ByteEstimates::absent().with_output(quote))
                    .build()
                    .map_err(|error| invalid(error.to_string()))?,
                PhysicalOperator::declare(PhysicalEffect::Condition)
                    .estimates(ByteEstimates::absent().with_output(quote))
                    .build()
                    .map_err(|error| invalid(error.to_string()))?,
            ]),
            design,
        };
        let claim =
            ClaimDemand { uncertainty: UncertaintyReading::None, kind: Some(ClaimKind::Point) };
        let lowered = Arc::new(
            StandaloneCompositionLoweredParts {
                cell: ProgramCell::DependentMeasuredObservation,
                scientific,
                identification,
                statistical,
                evidence,
                physical,
                claim,
            }
            .finish(),
        );
        Ok(JointMeasuredObservationPlan { composition: self.clone(), query, lowered })
    }
}

fn real_bits(pairs: &[(String, f64)]) -> Vec<(String, u64)> {
    pairs.iter().map(|(name, value)| (name.clone(), value.to_bits())).collect()
}

impl PreparedMechanismComposition {
    /// Answer one observation query on this composed model.
    ///
    /// On a finite composition the request is checked first: an assigned value
    /// in a conditioning slot, an intervention supplied to a conditioning
    /// query, a recorded variable that is also intervened on, and a recorded
    /// indicator value without a measurement model are each refused with their
    /// own detail. Recorded values of other variables together with an
    /// intervention are the interventional law conditioned on them,
    /// `P(y | do(s), z)`. On a linear-Gaussian composition the evidence and the
    /// interventions are the typed real values of
    /// [`ObservationRequest::continuous`], and the answer is the conditional
    /// mean and variance of the outcome (Schur complement of the observed
    /// block of the possibly intervened joint law).
    ///
    /// # Errors
    /// Any refusal of the slot check; level strings given to a linear-Gaussian
    /// composition or real values given to a finite one; an unknown variable
    /// or level; evidence of probability zero or of singular covariance;
    /// incoherent mechanisms; cancellation.
    pub fn observe(
        &self,
        request: &ObservationRequest,
        ctx: &ExecutionContext,
    ) -> Result<ObservationClaim, ObservationQueryRefusal> {
        check_cancelled(ctx)?;
        let query = self.query_of(request)?;
        seal_compiled(Some(self.spec()), query, InferenceBasis::DeclaredModel, ctx)
    }

    /// The wire query a request states, after the slot checks of its family.
    fn query_of(
        &self,
        request: &ObservationRequest,
    ) -> Result<ObservationQueryWire, ObservationQueryRefusal> {
        match self.family() {
            MechanismFamily::LinearGaussian => {
                if !request.conditioning.is_empty() || !request.interventions.is_empty() {
                    return Err(ObservationQueryRefusal::one(
                        ExternalRefusal::new(
                            antecedent_core::reason_code!("invalid_argument"),
                            "observe",
                            antecedent_core::reason_details::observation_query::LEVELS_FOR_CONTINUOUS_MODEL,
                        )
                        .with_offending(
                            request
                                .conditioning
                                .first()
                                .map(|s| s.variable_id.clone())
                                .or_else(|| request.interventions.first().map(|(v, _)| v.clone()))
                                .unwrap_or_default(),
                        )
                        .with_remedy(
                            "state the evidence and the interventions of a linear-Gaussian composition as typed real values (the `continuous` assignments), not as levels",
                        ),
                    ));
                }
                check_continuous_assignments(&ContinuousSlotsRequest {
                    operation: request.operation,
                    outcome_id: &request.outcome,
                    observed: &request.continuous.observed,
                    interventions: &request.continuous.interventions,
                })
                .map_err(ObservationQueryRefusal::one)?;
                Ok(ObservationQueryWire::GaussianOutcome {
                    outcome: request.outcome.clone(),
                    interventions: real_bits(&request.continuous.interventions),
                    observed: real_bits(&request.continuous.observed),
                })
            }
            MechanismFamily::Tabular => {
                if let Some((variable, _)) = request
                    .continuous
                    .observed
                    .first()
                    .or_else(|| request.continuous.interventions.first())
                {
                    return Err(ObservationQueryRefusal::one(
                        ExternalRefusal::new(
                            antecedent_core::reason_code!("invalid_argument"),
                            "observe",
                            antecedent_core::reason_details::observation_query::REAL_VALUES_FOR_FINITE_MODEL,
                        )
                        .with_offending(variable.clone())
                        .with_remedy(
                            "state the evidence and the interventions of a finite composition as levels of the variable (conditioning slots and level assignments), not as real values",
                        ),
                    ));
                }
                check_observation_slots(&ObservationSlotsRequest {
                    operation: request.operation,
                    outcome_id: &request.outcome,
                    conditioning: &request.conditioning,
                    interventions: &request.interventions,
                })
                .map_err(ObservationQueryRefusal::one)?;
                let ConditioningSlots { observed, measured } = split_slots(&request.conditioning)?;
                Ok(match request.operation {
                    ObservationOperation::Intervention if request.conditioning.is_empty() => {
                        ObservationQueryWire::InterventionalOutcome {
                            outcome: request.outcome.clone(),
                            interventions: request.interventions.clone(),
                        }
                    }
                    ObservationOperation::Intervention => {
                        ObservationQueryWire::ConditionalInterventionalOutcome {
                            outcome: request.outcome.clone(),
                            interventions: request.interventions.clone(),
                            observed,
                            measured,
                        }
                    }
                    ObservationOperation::Conditioning => {
                        ObservationQueryWire::ConditionalOutcome {
                            outcome: request.outcome.clone(),
                            observed,
                            measured,
                        }
                    }
                })
            }
        }
    }

    /// The parameter uncertainty of a conditional query, by retained-data
    /// redraw: the parameters of every mechanism with retained data are drawn
    /// from their conjugate posterior (Normal-Inverse-Gamma for a regression,
    /// Dirichlet for a table), the query is re-answered under each draw and the
    /// quantities are returned as aligned draws.
    ///
    /// Intervals are not produced here: the spread is labelled
    /// `uncalibrated_spread`, and an interval is available only through
    /// [`ObservationClaim::parameter_interval`] and a currently attesting
    /// coverage record. A measured signal is not redrawn (its error rates are
    /// declared, not fitted from retained data).
    ///
    /// # Errors
    /// The refusals of [`Self::observe`]; a measured signal; retained data that
    /// does not match the composition; a prior outside its range; a draw count
    /// outside the supported range; evidence of probability zero under a draw.
    pub fn observe_with_parameter_uncertainty(
        &self,
        request: &ParameterRedrawRequest,
        ctx: &ExecutionContext,
    ) -> Result<ObservationClaim, ObservationQueryRefusal> {
        check_cancelled(ctx)?;
        let query = self.query_of(&request.request)?;
        let target = match query {
            ObservationQueryWire::GaussianOutcome { outcome, interventions, observed } => {
                RedrawTargetWire::Gaussian { outcome, interventions, observed }
            }
            ObservationQueryWire::ConditionalOutcome { outcome, observed, measured: None } => {
                RedrawTargetWire::Finite { outcome, interventions: Vec::new(), observed }
            }
            ObservationQueryWire::InterventionalOutcome { outcome, interventions } => {
                RedrawTargetWire::Finite { outcome, interventions, observed: Vec::new() }
            }
            ObservationQueryWire::ConditionalInterventionalOutcome {
                outcome,
                interventions,
                observed,
                measured: None,
            } => RedrawTargetWire::Finite { outcome, interventions, observed },
            other => {
                return Err(ObservationQueryRefusal::of(
                    antecedent_core::reason_code!("route_not_supported"),
                    "observe",
                    antecedent_core::reason_details::observation_query::MEASURED_SIGNAL_NOT_REDRAWN,
                    other.operation(),
                ));
            }
        };
        seal_compiled(
            Some(self.spec()),
            ObservationQueryWire::ParameterRedraw {
                target,
                retained: request.retained.clone(),
                prior: RedrawPriorWire::from(&request.prior),
                draws: request.draws,
                seed: request.seed,
            },
            InferenceBasis::DeclaredModel,
            ctx,
        )
    }

    /// `P(outcome | observed values)`: the conditioning claim.
    ///
    /// # Errors
    /// As [`Self::observe`].
    pub fn condition_on(
        &self,
        outcome: &str,
        conditioning: &[ObservedSlot],
        ctx: &ExecutionContext,
    ) -> Result<ObservationClaim, ObservationQueryRefusal> {
        self.observe(
            &ObservationRequest {
                operation: ObservationOperation::Conditioning,
                outcome: outcome.to_owned(),
                conditioning: conditioning.to_vec(),
                interventions: Vec::new(),
                continuous: ContinuousAssignments::default(),
            },
            ctx,
        )
    }

    /// `P(outcome | do(interventions))`: the interventional claim.
    ///
    /// # Errors
    /// As [`Self::observe`].
    pub fn intervene_on(
        &self,
        outcome: &str,
        interventions: &[(String, String)],
        ctx: &ExecutionContext,
    ) -> Result<ObservationClaim, ObservationQueryRefusal> {
        self.observe(
            &ObservationRequest {
                operation: ObservationOperation::Intervention,
                outcome: outcome.to_owned(),
                conditioning: Vec::new(),
                interventions: interventions.to_vec(),
                continuous: ContinuousAssignments::default(),
            },
            ctx,
        )
    }

    /// `P(outcome | do(interventions), observed values)` on a linear-Gaussian
    /// composition: the conditional mean and variance of the outcome given
    /// typed real values. Either list may be empty; with no interventions this
    /// is conditioning and with no observed values it is intervention.
    ///
    /// # Errors
    /// As [`Self::observe`].
    pub fn observe_continuous(
        &self,
        outcome: &str,
        interventions: &[(String, f64)],
        observed: &[(String, f64)],
        ctx: &ExecutionContext,
    ) -> Result<ObservationClaim, ObservationQueryRefusal> {
        self.observe(
            &ObservationRequest {
                operation: if interventions.is_empty() {
                    ObservationOperation::Conditioning
                } else {
                    ObservationOperation::Intervention
                },
                outcome: outcome.to_owned(),
                conditioning: Vec::new(),
                interventions: Vec::new(),
                continuous: ContinuousAssignments {
                    observed: observed.to_vec(),
                    interventions: interventions.to_vec(),
                },
            },
            ctx,
        )
    }

    /// Both laws of one assignment from this model, with the largest absolute
    /// difference. Where a common cause of the assigned variables and the
    /// outcome is in the model the two differ.
    ///
    /// # Errors
    /// An unknown variable or level, an assigned outcome, evidence of
    /// probability zero, a linear-Gaussian composition, or cancellation.
    pub fn condition_versus_intervene(
        &self,
        outcome: &str,
        assignment: &[(String, String)],
        ctx: &ExecutionContext,
    ) -> Result<ObservationClaim, ObservationQueryRefusal> {
        check_cancelled(ctx)?;
        let slots: Vec<ObservedSlot> = assignment
            .iter()
            .map(|(variable, level)| ObservedSlot {
                variable_id: variable.clone(),
                level: level.clone(),
                provenance: antecedent_contract::SlotProvenance::Recorded,
                value: SlotValue::Direct,
            })
            .collect();
        check_observation_slots(&ObservationSlotsRequest {
            operation: ObservationOperation::Conditioning,
            outcome_id: outcome,
            conditioning: &slots,
            interventions: &[],
        })
        .map_err(ObservationQueryRefusal::one)?;
        seal_compiled(
            Some(self.spec()),
            ObservationQueryWire::ConditioningVersusIntervention {
                outcome: outcome.to_owned(),
                assignment: assignment.to_vec(),
            },
            InferenceBasis::DeclaredModel,
            ctx,
        )
    }

    /// The observed levels of `signal` under which
    /// `P(outcome = outcome_level)` reaches `threshold`, with the probability
    /// of observing one. `background` is recorded values held fixed.
    ///
    /// # Errors
    /// `evidence_cannot_reach_level` (stating the most extreme conditional
    /// probability any observation attains) when no observed level crosses;
    /// the refusals of [`Self::observe`].
    #[allow(
        clippy::too_many_arguments,
        reason = "the query names the outcome, its level, the signal, the background, the threshold and its direction as separate declared values"
    )]
    pub fn threshold_crossing(
        &self,
        outcome: &str,
        outcome_level: &str,
        signal: &str,
        background: &[ObservedSlot],
        threshold: f64,
        direction: Direction,
        ctx: &ExecutionContext,
    ) -> Result<ObservationClaim, ObservationQueryRefusal> {
        check_cancelled(ctx)?;
        check_observation_slots(&ObservationSlotsRequest {
            operation: ObservationOperation::Conditioning,
            outcome_id: outcome,
            conditioning: background,
            interventions: &[],
        })
        .map_err(ObservationQueryRefusal::one)?;
        let mut fixed = Vec::with_capacity(background.len());
        for slot in background {
            if matches!(slot.value, SlotValue::Measured(_)) {
                return Err(ObservationQueryRefusal::of(
                    antecedent_core::reason_code!("route_not_supported"),
                    "observe",
                    antecedent_core::reason_details::observation_query::MEASURED_BACKGROUND,
                    slot.variable_id.clone(),
                ));
            }
            fixed.push((slot.variable_id.clone(), slot.level.clone()));
        }
        seal_compiled(
            Some(self.spec()),
            ObservationQueryWire::ThresholdCrossing {
                outcome: outcome.to_owned(),
                outcome_level: outcome_level.to_owned(),
                signal: signal.to_owned(),
                background: fixed,
                threshold_bits: threshold.to_bits(),
                direction: direction.as_str().to_owned(),
            },
            InferenceBasis::DeclaredModel,
            ctx,
        )
    }
}

// ------------------------------------------------------------------ consume

/// A consumed `observation_query_v1` artifact.
#[derive(Clone, Debug, PartialEq)]
pub struct ConsumedObservationClaim {
    /// The identity that was recomputed and verified.
    pub identity: String,
    /// The operation the claim performed.
    pub operation: String,
    /// How the value is to be read.
    pub inference_basis: String,
    /// The replayed result, bit-identical to the stored one.
    pub result: ObservationResultWire,
}

/// Independently consume an observation-query artifact: recompute the
/// identity, recompile the premises under the coherence checker and replay
/// the query to identical result bits.
///
/// `expected_identity` is the identity the consumer holds independently of the
/// bytes.
///
/// # Errors
/// Corrupt or unsupported bytes, an identity that is not the stored or the
/// retained one, premises that no longer compose (with every structured
/// refusal), a query that is now refused, or a stored result that does not
/// replay.
pub fn consume_observation_query_artifact(
    bytes: &[u8],
    expected_identity: Option<&str>,
    ctx: &ExecutionContext,
) -> Result<ConsumedObservationClaim, ObservationQueryRefusal> {
    check_cancelled(ctx)?;
    let encoding = crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)
        .map_err(|error| artifact_refusal(ObservationQueryArtifactError::from(error)))?;
    let wire = ObservationQueryArtifactWire::decode_in(&encoding, ctx).map_err(artifact_refusal)?;
    let consumed = replay(&wire, expected_identity, ctx)?;
    Ok(ConsumedObservationClaim {
        identity: consumed.identity,
        operation: consumed.operation,
        inference_basis: consumed.inference_basis,
        result: consumed.result,
    })
}

/// [`consume_observation_query_artifact`], admitting only the artifact the consumer retained:
/// the bytes bind to `retained` before they are read.
///
/// # Errors
/// As [`consume_observation_query_artifact`], and `external_binding_mismatch` when the bytes
/// are not the retained artifact.
pub fn consume_observation_query_artifact_expecting(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    expected_identity: Option<&str>,
    ctx: &ExecutionContext,
) -> Result<ConsumedObservationClaim, ObservationQueryRefusal> {
    crate::analysis::family_container::unwrap_expecting(bytes, FAMILY_KIND, retained).map_err(
        |error| {
            ObservationQueryRefusal::of(
                antecedent_core::reason_code!("external_binding_mismatch"),
                "consume",
                antecedent_core::reason_details::observation_query::RETAINED_ARTIFACT_MISMATCH,
                error.to_string(),
            )
        },
    )?;
    consume_observation_query_artifact(bytes, expected_identity, ctx)
}

/// Tag of the declared inputs of the replay of an artifact no sealed-claim family lowers.
const REPLAY_QUESTION_TAG: &str = "antecedent.observation_query.replay.v1";

/// Replay a decoded artifact as the program its claim lowers to and publish the replay under the
/// unit of that program's family.
///
/// A claim that runs on a composed model, a posterior update or an evidence requirement replays
/// as the program its producer lowered, so the claim and its replay share one program identity.
/// A measured-indicator claim is lowered by its plan, which a stored artifact does not carry: it
/// replays as an entry of its own family, over the artifact's identity. The identity the consumer
/// retained is checked against the recomputed one before any result is replayed.
fn replay(
    wire: &ObservationQueryArtifactWire,
    expected_identity: Option<&str>,
    ctx: &ExecutionContext,
) -> Result<ConsumedObservationQuery, ObservationQueryRefusal> {
    use super::supplied_identity::Declaration;
    use super::supplied_terminal::{enter_family, enter_lowered_program};

    let invalid = |message: String| {
        ObservationQueryRefusal::of(
            antecedent_core::reason_code!("invalid_argument"),
            "consume",
            antecedent_core::reason_details::observation_query::ARTIFACT_INVALID,
            message,
        )
    };
    // A producer on a composed model declares the basis; the stored basis is the one its
    // mechanisms derive. Without premises the stored basis is the declared one.
    let basis = if wire.premises.is_some() {
        InferenceBasis::DeclaredModel.as_str()
    } else {
        wire.inference_basis.as_str()
    };
    let lowered =
        lowered_observation(wire.premises.as_ref(), &wire.query, basis).map_err(invalid)?;
    let entered = if let Some((cell, lowered)) = lowered {
        enter_lowered_program(ctx, cell, &lowered)
    } else {
        let cell = match &wire.query {
            ObservationQueryWire::JointMeasuredOutcome { .. } => {
                ProgramCell::JointMeasuredObservation
            }
            ObservationQueryWire::DependentMeasuredOutcome { .. } => {
                ProgramCell::DependentMeasuredObservation
            }
            _ => {
                let what = "query differs from its declared observation family";
                return Err(invalid(what.into()));
            }
        };
        let mut question = Declaration::new(REPLAY_QUESTION_TAG);
        question.field("artifact", wire.identity.as_str());
        enter_family(ctx, cell, wire.query.operation(), question.finish())
    };
    let (scoped, publication) = entered.map_err(|refusal| unsupported_refusal(&refusal))?;
    publication.finish(wire.consume(expected_identity, &scoped).map_err(artifact_refusal))
}

#[cfg(test)]
pub(crate) mod site_tests {
    use super::*;
    use crate::analysis::StudyBuilder;
    use crate::analysis::mechanism_composition::{
        DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource,
    };
    use crate::identity_laws::{all_distinct, set_laws};
    use antecedent_contract::{
        MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
    };
    use antecedent_core::measurement_model::{
        ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
        MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
        ParameterEvidence, RepresentationVersion,
    };
    use antecedent_model::compose::{Domain, TabularRow};

    pub(crate) fn query_of(lowered: &LoweredProgram) -> [u8; 32] {
        match lowered.scientific().target() {
            ProblemTarget::QueryFunctional { query, .. } => *query,
            _ => panic!("the program target is a query functional"),
        }
    }

    fn quantity(variable: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: variable.into(),
            variable_name: format!("label of {variable}"),
            role: if variable == "Y" { QuantityRole::Outcome } else { QuantityRole::Covariate },
            units: "category".into(),
            population_id: "pop".into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: "realization".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }
    }

    fn table_input(
        variable: &str,
        parents: &[&str],
        rows: &[(&[&str], [f64; 2])],
    ) -> MechanismInput {
        let levels = vec!["0".to_owned(), "1".to_owned()];
        MechanismInput {
            declaration: MechanismDeclaration {
                output: quantity(variable),
                parents: parents.iter().map(|parent| quantity(parent)).collect(),
                conditioning_variable_ids: parents
                    .iter()
                    .map(|parent| (*parent).to_owned())
                    .collect(),
                origin: MechanismOriginKind::Declared,
                artifact_id: format!("declared:{variable}"),
                evidence_id: format!("assumed:{variable}"),
                latent_causes: Vec::new(),
            },
            source: MechanismSource::DeclaredTable {
                levels: levels.clone(),
                rows: rows
                    .iter()
                    .map(|(config, p)| TabularRow {
                        parent_levels: parents
                            .iter()
                            .zip(config.iter())
                            .map(|(parent, level)| ((*parent).to_owned(), (*level).to_owned()))
                            .collect(),
                        probabilities: vec![("0".to_owned(), p[0]), ("1".to_owned(), p[1])],
                    })
                    .collect(),
            },
            output_support: Domain::Levels(levels.clone()),
            parent_domains: parents
                .iter()
                .map(|parent| ((*parent).to_owned(), Domain::Levels(levels.clone())))
                .collect(),
            uncertainty: None,
            latent_loadings: Vec::new(),
        }
    }

    /// A binary construct `C` with `P(C = 1) = prevalence` and the outcome `Y` it causes.
    pub(crate) fn construct_model(prevalence: f64) -> PreparedMechanismComposition {
        StudyBuilder::mechanism_composition(
            MechanismCompositionRequest {
                target_population_id: "pop".into(),
                target_regime_id: "observational".into(),
                mechanisms: vec![
                    table_input("C", &[], &[(&[], [1.0 - prevalence, prevalence])]),
                    table_input("Y", &["C"], &[(&["0"], [0.9, 0.1]), (&["1"], [0.3, 0.7])]),
                ],
                edges: vec![("C".into(), "Y".into())],
                admissions: Vec::new(),
                dependence: DependenceInput::Unknown,
                admit_declared_mechanisms: true,
            },
            &ExecutionContext::for_tests(1),
        )
        .expect("a declared finite composition")
    }

    /// The two recorded indicators of the dependent-error table, in table order.
    pub(crate) fn measured_pairs() -> Vec<(String, String)> {
        vec![("assay_a".into(), "1".into()), ("assay_b".into(), "1".into())]
    }

    /// Row-major `[construct level][joint indicator cell]` error probabilities, as bits.
    pub(crate) fn table_bits() -> Vec<u64> {
        [0.7_f64, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.85].into_iter().map(f64::to_bits).collect()
    }

    pub(crate) fn dependent_request(
        measured: &[(String, String)],
        probability_bits: &[u64],
    ) -> DependentMeasuredObservationRequest {
        DependentMeasuredObservationRequest {
            outcome: "Y".into(),
            observed: Vec::new(),
            measured: measured.to_vec(),
            interventions: Vec::new(),
            error_law: DependentMeasurementWire {
                construct: "C".into(),
                population_id: "pop".into(),
                regime_id: "observational".into(),
                evidence_id: "joint-assay-validation".into(),
                indicator_ids: vec!["assay_a".into(), "assay_b".into()],
                indicator_levels: vec![vec!["0".into(), "1".into()], vec!["0".into(), "1".into()]],
                construct_levels: vec!["0".into(), "1".into()],
                probability_bits: probability_bits.to_vec(),
            },
        }
    }

    fn representation() -> RepresentationVersion {
        RepresentationVersion { coordinate_system_id: "assay".into(), version: 1 }
    }

    fn indicator(index: u32, sensitivity: f64) -> ObservedSlot {
        let id = format!("test_result_{index}");
        let model = MeasurementModel {
            model_id: format!("assay-validation-{index}"),
            route: MeasurementRoute::BinaryMisclassification,
            indicator: MeasurementVariable {
                id: id.clone(),
                kind: MeasurementKind::NoisyMisclassified,
                units: "category".into(),
            },
            construct: MeasurementVariable {
                id: "C".into(),
                kind: MeasurementKind::LatentScientific,
                units: "category".into(),
            },
            binding: MeasurementBinding {
                population_id: "pop".into(),
                regime_id: "observational".into(),
                arm: ArmBinding::AllArms,
            },
            structure: ErrorStructure::NonDifferential,
            parameters: MeasurementParameters::Binary {
                rates: vec![BinaryArmRates {
                    arm_id: None,
                    sensitivity,
                    specificity: 0.8,
                    sensitivity_variance: 0.0,
                    specificity_variance: 0.0,
                }],
                min_youden: 0.1,
            },
            representation: representation(),
            evidence: ParameterEvidence::Declared { declarer: "lab".into() },
        };
        ObservedSlot {
            variable_id: "C".into(),
            level: "1".into(),
            provenance: SlotProvenance::Recorded,
            value: SlotValue::Measured(MeasuredIndicator {
                indicator_id: id,
                kind: MeasurementKind::NoisyMisclassified,
                model: Some(model),
                positive_level: Some("1".into()),
                representation: representation(),
            }),
        }
    }

    #[test]
    fn site_observation_query_joint_measured_indicators_are_a_set() {
        let prepared = construct_model(0.1);
        let identity = |conditioning: &[ObservedSlot]| {
            prepared
                .compile_joint_measured_observation(&JointMeasuredObservationRequest {
                    outcome: "Y".into(),
                    conditioning: conditioning.to_vec(),
                    interventions: Vec::new(),
                    dependence: "conditionally_independent_given_construct".into(),
                })
                .ok()
                .map(|plan| query_of(plan.lowered()))
        };
        // The indicators are keyed by their identity (a repeated identity is refused); the
        // likelihood multiplies their independent errors, so listing order is not meaning.
        let slots = vec![indicator(1, 0.9), indicator(2, 0.7), indicator(3, 0.8)];
        set_laws(&slots, identity);
        let other_model = construct_model(0.2)
            .compile_joint_measured_observation(&JointMeasuredObservationRequest {
                outcome: "Y".into(),
                conditioning: slots.clone(),
                interventions: Vec::new(),
                dependence: "conditionally_independent_given_construct".into(),
            })
            .ok()
            .map(|plan| query_of(plan.lowered()));
        let mut recorded = slots.clone();
        recorded[0].level = "0".into();
        all_distinct(&[identity(&slots), identity(&recorded), other_model]);
    }

    #[test]
    fn site_observation_query_dependent_indicators_are_a_set_and_the_table_is_ordered() {
        let prepared = construct_model(0.1);
        let identity = |measured: &[(String, String)], bits: &[u64]| {
            prepared
                .compile_dependent_measured_observation(&dependent_request(measured, bits))
                .ok()
                .map(|plan| query_of(plan.lowered()))
        };
        crate::identity_laws::set_laws_restricted(
            &measured_pairs(),
            |measured: &[(String, String)]| identity(measured, &table_bits()),
        );
        // The error table is row-major over the sorted indicator identities: a cell is read by
        // its position.
        crate::identity_laws::ordered_swaps_laws(&table_bits(), |bits: &[u64]| {
            identity(&measured_pairs(), bits)
        });
        let mut recorded = measured_pairs();
        recorded[0].1 = "0".into();
        let other_model = construct_model(0.2)
            .compile_dependent_measured_observation(&dependent_request(
                &measured_pairs(),
                &table_bits(),
            ))
            .ok()
            .map(|plan| query_of(plan.lowered()));
        all_distinct(&[
            identity(&measured_pairs(), &table_bits()),
            identity(&recorded, &table_bits()),
            other_model,
        ]);
    }
}
