//! Native measured interval authority, separate from unchanged candidate artifacts.
//!
//! Serialized report flags and caller expectations confer no authority. Only
//! crate-owned producer/consumer adapters that derive each basis from a real
//! execution can construct [`MeasuredInference`]. Every reported scalar must
//! resolve to a current attesting non-boundary calibration record. Consumers
//! independently replay the original source and compare the complete report.
// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::IoError;
use crate::calibration::{CalibrationBasisWire, CalibrationKeyWire, CalibrationScopeWire};
use crate::contract_section::CalibrationSlotWire;
use crate::refusal::refused;
use antecedent_core::{CalibrationBasis, IdentityDomain};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The default ceiling on the bytes of an envelope decoded without an execution context
/// ([`decode`]). [`decode_within`] and [`MeasuredInference::consume`] admit the bytes against the
/// context's memory limit instead; a writer applies no fixed ceiling.
pub const MAX_MEASURED_ARTIFACT_BYTES: usize = 64 * 1024 * 1024;
const MAX_SCALARS: usize = 32;
const FEATURE: &str = "measured_inference_v1";
pub(crate) mod adaptive_interval;
/// Fixed, scientifically closed categorical candidate source replay.
pub mod categorical_candidate;
pub(crate) mod choice_interval;
pub mod cohort_interval;
pub mod count_fitted_interval;
pub mod graph_candidate;
pub mod mnar_candidate;
pub(crate) mod nested;
pub(crate) mod recovery_temporal;
pub mod split_effect;
pub mod split_parent_set_effect;
pub(crate) mod transport;

fn invalid(detail: &str, message: &str) -> IoError {
    refused(antecedent_core::reason_code!("invalid_argument"), detail, message)
}

fn validate_split_header(
    version_ok: bool,
    names: usize,
    columns: usize,
    detail: &str,
) -> Result<(), IoError> {
    if !version_ok || names != columns {
        return Err(invalid(
            detail,
            "unknown format version or names and columns of different counts",
        ));
    }
    if columns < 3 {
        return Err(invalid(
            detail,
            "a treatment, an outcome and at least one more searched variable are needed",
        ));
    }
    Ok(())
}

fn validate_split_columns(
    columns: &[Vec<f64>],
    treatment: u32,
    outcome: u32,
    max_rows: usize,
    detail: &str,
) -> Result<usize, IoError> {
    let rows = columns[0].len();
    if !(8..=max_rows).contains(&rows) || columns.iter().any(|c| c.len() != rows) {
        return Err(invalid(detail, "columns must have one length between 8 and 2^20 rows"));
    }
    if columns.iter().flatten().any(|v| !v.is_finite()) {
        return Err(invalid(detail, "missing or non-finite values are not supported"));
    }
    let (t, y) = (treatment as usize, outcome as usize);
    if t >= columns.len() || y >= columns.len() || t == y {
        return Err(invalid(detail, "treatment and outcome must be two distinct columns"));
    }
    Ok(rows)
}

/// A caller's immutable expected source and reported question. This is a
/// declaration, never support or a substitute for actual source replay.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasuredExpectation {
    /// Executed adapter route.
    pub route: String,
    /// Canonical original candidate bytes digest.
    pub candidate_digest: String,
    /// Original native premise identity.
    pub premises_digest: String,
    /// Original native data identity.
    pub data_digest: String,
    /// Exact requested nominal level.
    pub level: f64,
    /// Ordered names of every reported scalar.
    pub scalars: Vec<String>,
    /// Whole measured report identity.
    pub seal: String,
}
/// One actual execution's scalar and governing record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasuredScalarReport {
    /// Exact scalar functional name.
    pub name: String,
    /// Actual point estimate.
    pub point: f64,
    /// Actual interval lower endpoint.
    pub lower: f64,
    /// Actual interval upper endpoint.
    pub upper: f64,
    /// Actual nominal level.
    pub level: f64,
    /// Actual resolver output, including native basis and measured Git commit.
    pub calibration: CalibrationSlotWire,
}
/// Readable report; deserializing it does not construct native authority.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasuredInferenceReport {
    /// Format version.
    pub version: u32,
    /// Native route.
    pub route: String,
    /// `calibrated` only when every scalar's basis resolves to attesting evidence;
    /// otherwise the most severe scalar status. Annotation only.
    pub calibration: String,
    /// Complete reported scalar list, with individual record bindings.
    pub scalars: Vec<MeasuredScalarReport>,
    /// Adapter-derived checked facts and explicitly declared model assumptions.
    pub validated_scope: serde_json::Value,
    /// Complete caller-retainable expected question/source identity.
    pub identity: MeasuredExpectation,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
/// Untrusted readable envelope DTO. Decoding or constructing it never grants authority.
pub struct MeasuredEnvelopeWire {
    /// Format version.
    pub version: u32,
    /// Required wire semantics.
    pub required_features: Vec<String>,
    /// Original candidate source bytes.
    pub source: Vec<u8>,
    /// Readable report, not an authorized native result.
    pub report: MeasuredInferenceReport,
}

#[derive(Serialize)]
struct EnvelopeView<'a> {
    version: u32,
    required_features: [&'static str; 1],
    source: &'a [u8],
    report: &'a MeasuredInferenceReport,
}

/// Factory-only native authorization. It has no public constructor or
/// deserializer, and holds immutable original source and verified report bytes.
#[derive(Clone, Debug)]
pub struct MeasuredInference {
    report: MeasuredInferenceReport,
    bytes: Arc<[u8]>,
    source: Arc<[u8]>,
}
impl MeasuredInference {
    /// Actual verified report.
    #[must_use]
    pub const fn report(&self) -> &MeasuredInferenceReport {
        &self.report
    }
    /// Original unmodified candidate artifact (including its candidate standing).
    #[must_use]
    pub fn source_artifact(&self) -> &[u8] {
        &self.source
    }
    /// Immutable canonical measured envelope; exporting never refits.
    #[must_use]
    pub fn export(&self) -> &[u8] {
        &self.bytes
    }
    /// Source/question expectation for independent fresh consumption.
    #[must_use]
    pub const fn expectation(&self) -> &MeasuredExpectation {
        &self.report.identity
    }

    /// Independently replay a supported original source and re-resolve every scalar.
    /// Caller expectations constrain identity; they never supply calibration authority.
    /// # Errors
    /// Unsupported route, changed source/question/result, original native refusal,
    /// exceeded native bounds, or evidence that is not currently attesting.
    pub fn consume(
        bytes: &[u8],
        expected: &MeasuredExpectation,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        // The envelope is admitted against the context's memory limit before any route reads it.
        let (_ceiling, _lease) = crate::artifact_budget::admit_artifact_read(ctx, bytes)?;
        match expected.route.as_str() {
            "joint_bayesian" => crate::joint_bayesian_transport_artifact::JointBayesianArtifactWire::consume_measured(bytes, expected, crate::joint_bayesian_transport_artifact::JointBayesianConsumeLimits::default(), ctx).map(|(_, _, measured)| measured),
            "learned_joint" => crate::learned_joint_transport_artifact::LearnedJointArtifactWire::consume_measured(bytes, expected, crate::learned_joint_transport_artifact::LearnedJointConsumeLimits::default(), ctx).map(|(_, _, measured)| measured),
            "nested_fisher" => crate::nested_markov_artifact::NestedFisherArtifact::consume_measured(bytes, expected, crate::nested_markov_artifact::NestedMarkovConsumeLimits::default(), ctx).map(|(_, measured)| measured),
            "nested_bayesian" => crate::nested_markov_bayesian_artifact::Artifact::consume_measured(bytes, expected, crate::nested_markov_bayesian_artifact::Limits::default(), ctx).map(|(_, measured)| measured),
            "sampled_recovery" => crate::sampled_recovery_artifact::SampledRecoveryArtifactWire::consume_measured(bytes, expected, crate::sampled_recovery_artifact::SampledRecoveryConsumeLimits::default(), ctx),
            "temporal_interval" => crate::temporal_interval_artifact::TemporalIntervalArtifactWire::consume_measured(bytes, expected, &crate::temporal_interval_artifact::TemporalIntervalConsumeLimits::default(), ctx),
            "cohort_interval" => cohort_interval::CohortIntervalArtifactWire::consume_measured(bytes, expected, ctx),
            "count_fitted_interval" => count_fitted_interval::CountFittedIntervalArtifactWire::consume_measured(bytes, expected),
            "adaptive_interval" => crate::adaptive_inference_result_artifact::AdaptiveInferenceResultArtifact::consume_measured_interval(bytes, expected, ctx),
            "choice_interval" => crate::choice_inference_result_artifact::ChoiceInferenceResultArtifact::consume_measured_interval(bytes, expected, ctx),
            "graph_imputation_interval" => graph_candidate::consume_measured(bytes, expected, ctx),
            "mnar_fixed_shift_interval" => mnar_candidate::consume_measured(bytes, expected, ctx),
            "categorical_prior_predictive_interval" => categorical_candidate::consume_measured(bytes, expected, ctx),
            "sampled_counterfactual_transport" => crate::sampled_counterfactual_transport_artifact::SampledCounterfactualTransportArtifactWire::consume_measured(bytes, expected, crate::sampled_counterfactual_transport_artifact::SampledCounterfactualTransportConsumeLimits::default(), ctx),
            "split_effect" => crate::measured_inference::split_effect::consume_measured(bytes, expected, ctx),
            "split_parent_set_effect" => crate::measured_inference::split_parent_set_effect::consume_measured(bytes, expected, ctx),
            _ => Err(refusal("measured_inference.unsupported_route", "no measured native consumer is registered for the requested route")),
        }
    }

    /// [`Self::consume`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn consume_expecting(
        bytes: &[u8],
        expected: &MeasuredExpectation,
        ctx: &antecedent_core::ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume(bytes, expected, ctx)
        })
    }
}

/// Scalar declaration for stateless record lookup/report construction. A caller's
/// basis can construct readable metadata only, never opaque native authority.
pub struct ScalarExecution {
    /// Reported scalar name.
    pub name: String,
    /// Declared point estimate.
    pub point: f64,
    /// Declared interval endpoints.
    pub interval: (f64, f64),
    /// Declared calibration basis; a route must derive it independently before authorization.
    pub basis: CalibrationBasis,
}
fn refusal(detail: &str, message: &str) -> IoError {
    let code = match detail {
        "measured_inference.unsupported_route" | "measured_inference.bounds_exceeded" => {
            antecedent_core::reason_code!("route_not_supported")
        }
        _ => antecedent_core::reason_code!("invalid_argument"),
    };
    IoError::Refused { code, message: format!("{detail}: {message}") }
}
fn basis_wire(b: &CalibrationBasis) -> CalibrationBasisWire {
    CalibrationBasisWire {
        key: CalibrationKeyWire {
            validation: b.validation.to_string(),
            query: b.query.to_string(),
            graph_class: b.graph_class.to_string(),
            structure: b.structure.to_string(),
            modality: b.modality.to_string(),
            inference: b.inference.to_string(),
            estimator: b.estimator.to_string(),
            interval_method: b.interval_method.to_string(),
            se_kind: b.se_kind.to_string(),
            dependence: b.dependence.to_string(),
            posterior: b.posterior.to_string(),
            functional: b.functional.to_string(),
            level: b.level,
            identification: b.identification.to_string(),
        },
        scope: CalibrationScopeWire {
            row_count: b.row_count,
            replicates_ok: b.replicates_ok,
            posterior_draws: b.posterior_draws,
            unidentified_mass: b.unidentified_mass,
        },
    }
}
/// Canonical readable report seal. A checksum does not grant inference authority.
/// # Errors
/// Canonical report serialization failure.
pub fn report_seal(report: &MeasuredInferenceReport) -> Result<String, IoError> {
    let mut identity = report.identity.clone();
    identity.seal.clear();
    crate::digest_hex(
        IdentityDomain::Claim,
        &(
            FEATURE,
            report.version,
            &report.route,
            &report.calibration,
            &report.scalars,
            &report.validated_scope,
            identity,
        ),
    )
}

/// Report-level status: `calibrated` only when every scalar is; otherwise the
/// most severe scalar status. Calibration annotates the interval, never gates it.
fn aggregate_status(scalars: &[MeasuredScalarReport]) -> &'static str {
    for status in ["measured_below_nominal", "outside_measured_scope", "not_measured"] {
        if scalars.iter().any(|s| s.calibration.status == status) {
            return status;
        }
    }
    "calibrated"
}

/// Build readable record-bound metadata from supplied declarations. This is
/// stateless lookup and formatting only: arbitrary caller bases never construct
/// [`MeasuredInference`] or authenticate an execution/model/sampling design.
/// # Errors
/// Invalid or bounded scalar inputs.
pub fn build_report(
    route: &str,
    source: &[u8],
    premises: &str,
    data: &str,
    scope: serde_json::Value,
    executions: Vec<ScalarExecution>,
) -> Result<MeasuredInferenceReport, IoError> {
    build_report_for(None, route, source, premises, data, scope, executions)
}

/// Build readable metadata after the facade determines the native publisher.
/// The report carries no authority to execute or authenticate a supplied basis.
#[doc(hidden)]
pub fn build_report_for(
    owner: Option<&str>,
    route: &str,
    source: &[u8],
    premises: &str,
    data: &str,
    scope: serde_json::Value,
    executions: Vec<ScalarExecution>,
) -> Result<MeasuredInferenceReport, IoError> {
    if executions.is_empty() || executions.len() > MAX_SCALARS {
        return Err(refusal(
            "measured_inference.bounds_exceeded",
            "scalar count exceeds native measured bounds",
        ));
    }
    let level = executions[0].basis.level;
    let mut names = std::collections::BTreeSet::new();
    let mut scalars = Vec::with_capacity(executions.len());
    for execution in executions {
        if !names.insert(execution.name.clone())
            || !execution.point.is_finite()
            || !execution.interval.0.is_finite()
            || !execution.interval.1.is_finite()
            || execution.interval.0 > execution.interval.1
            || execution.basis.level.to_bits() != level.to_bits()
        {
            return Err(refusal(
                "measured_inference.invalid_report",
                "actual reported scalar is invalid or has a different nominal level",
            ));
        }
        let basis = basis_wire(&execution.basis);
        let slot = slot_for(owner, &basis);
        scalars.push(MeasuredScalarReport {
            name: execution.name,
            point: execution.point,
            lower: execution.interval.0,
            upper: execution.interval.1,
            level,
            calibration: slot,
        });
    }
    let identity = MeasuredExpectation {
        route: route.into(),
        candidate_digest: crate::identity::digest_canonical(IdentityDomain::Claim, source).to_hex(),
        premises_digest: premises.into(),
        data_digest: data.into(),
        level,
        scalars: scalars.iter().map(|s| s.name.clone()).collect(),
        seal: String::new(),
    };
    let mut report = MeasuredInferenceReport {
        version: 1,
        route: route.into(),
        calibration: aggregate_status(&scalars).into(),
        scalars,
        validated_scope: scope,
        identity,
    };
    report.identity.seal = report_seal(&report)?;
    Ok(report)
}

/// Kind of the study-container node that holds the measured envelope.
const FAMILY_KIND: &str = "measured_inference";

/// The study container a measured envelope is exported as: one family node declaring the
/// envelope's seal as its identity.
pub(crate) fn container(
    envelope: &[u8],
    report: &MeasuredInferenceReport,
) -> Result<Vec<u8>, IoError> {
    antecedent_io_core::compiled_study::export_family_artifact(
        FAMILY_KIND,
        &[&report.identity.seal],
        envelope,
    )
}

/// Encode readable DTOs without constructing any native inference authority.
/// # Errors
/// Invalid identities or canonical serialization failure. No fixed byte ceiling applies: the
/// reader's context decides what it admits.
pub fn encode_report(source: &[u8], report: &MeasuredInferenceReport) -> Result<Vec<u8>, IoError> {
    if report.identity.seal != report_seal(report)?
        || report.identity.candidate_digest
            != crate::identity::digest_canonical(IdentityDomain::Claim, source).to_hex()
    {
        return Err(refusal(
            "measured_inference.artifact_mismatch",
            "readable source/report identity is invalid",
        ));
    }
    crate::to_cbor(&EnvelopeView { version: 1, required_features: [FEATURE], source, report })
}

#[cfg(test)]
thread_local! {
    static TEST_RECORDS: std::cell::RefCell<Option<Vec<antecedent_io_core::coverage_records_data::CoverageRecord>>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f` with `records` as the only coverage evidence, so tests exercise the
/// supported path without a measured record in the shipped table.
#[cfg(test)]
pub(crate) fn with_test_records<R>(
    records: Vec<antecedent_io_core::coverage_records_data::CoverageRecord>,
    f: impl FnOnce() -> R,
) -> R {
    TEST_RECORDS.with(|cell| *cell.borrow_mut() = Some(records));
    let out = f();
    TEST_RECORDS.with(|cell| *cell.borrow_mut() = None);
    out
}

fn slot_for(owner: Option<&str>, basis: &CalibrationBasisWire) -> CalibrationSlotWire {
    #[cfg(test)]
    if let Some(records) = TEST_RECORDS.with(|cell| cell.borrow().clone()) {
        return crate::calibration::calibration_slot_in(basis, &records);
    }
    owner.map_or_else(
        || crate::calibration::calibration_slot(basis),
        |id| crate::calibration::capability_interval_slot(id, basis),
    )
}

/// What the measurement records say about the products of the unit that publishes the native
/// route `route`. A route no unit publishes has no evidence unit.
#[must_use = "the measurement is assembled on each call"]
pub fn route_measurement(route: &str) -> antecedent_io_core::unit_measurement::Measurement {
    use antecedent_io_core::unit_measurement::Measurement;
    publication_owner(route)
        .map_or_else(Measurement::without_unit, |unit| Measurement::of_unit("capability", unit))
}

impl MeasuredInference {
    /// What the measurement records say about the products of the unit that publishes this
    /// route.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> antecedent_io_core::unit_measurement::Measurement {
        route_measurement(&self.report.route)
    }
}

// Called only after an adapter independently replays this native route.
fn publication_owner(route: &str) -> Option<&'static str> {
    Some(match route {
        "joint_bayesian" => "structural.joint_bayesian_transport",
        "learned_joint" => "structural.learned_joint_transport",
        "nested_fisher" => "structural.nested_markov_fisher_interval",
        "nested_bayesian" => "structural.nested_markov_posterior",
        "sampled_recovery" => "structural.sampled_observation_recovery",
        "temporal_interval" => "temporal.temporal_dependent_interval",
        "cohort_interval" => "structural.cohort_mean_interval",
        "count_fitted_interval" => "structural.count_fitted_interval",
        "choice_interval" => "design_based.choice_result_interval",
        "graph_imputation_interval" => "graph_imputation.graph_imputation",
        "mnar_fixed_shift_interval" => "design_based.mnar_fixed_shift",
        "categorical_prior_predictive_interval" => {
            "categorical_posterior_candidate.categorical_posterior_candidate"
        }
        "sampled_counterfactual_transport" => {
            "structural.sampled_counterfactual_transport_interval"
        }
        "split_effect" => "structural.sample_split_effect",
        "split_parent_set_effect" => "structural.sample_split_parent_set_effect",
        _ => return None,
    })
}

/// Crate-owned adapters derive these inputs from actual successful fit/replay.
/// Public report utilities cannot call this opaque authority factory.
pub(crate) fn authorize(
    route: &str,
    source: Vec<u8>,
    premises: &str,
    data: &str,
    scope: serde_json::Value,
    executions: Vec<ScalarExecution>,
) -> Result<MeasuredInference, IoError> {
    authorize_for(publication_owner(route), route, source, premises, data, scope, executions)
}

/// The separately calibrated readings that the adaptive source can replay.
#[derive(Clone, Copy)]
enum AdaptiveIntervalOwner {
    Thompson,
    Weighted,
    Anytime,
    GroupSequential,
}

fn authorize_adaptive(
    owner: AdaptiveIntervalOwner,
    source: Vec<u8>,
    premises: &str,
    data: &str,
    scope: serde_json::Value,
    executions: Vec<ScalarExecution>,
) -> Result<MeasuredInference, IoError> {
    let owner = match owner {
        AdaptiveIntervalOwner::Thompson => "design_based.adaptive_result_interval",
        AdaptiveIntervalOwner::Weighted => {
            "propagation_chain.adaptive_live_repeated_measures_weighting"
        }
        AdaptiveIntervalOwner::Anytime => "propagation_chain.adaptive_live_confidence_sequence",
        AdaptiveIntervalOwner::GroupSequential => {
            "propagation_chain.adaptive_live_group_sequential"
        }
    };
    authorize_for(Some(owner), "adaptive_interval", source, premises, data, scope, executions)
}

fn authorize_for(
    owner: Option<&str>,
    route: &str,
    source: Vec<u8>,
    premises: &str,
    data: &str,
    scope: serde_json::Value,
    executions: Vec<ScalarExecution>,
) -> Result<MeasuredInference, IoError> {
    let report = build_report_for(owner, route, &source, premises, data, scope, executions)?;
    let bytes = container(&encode_report(&source, &report)?, &report)?;
    Ok(MeasuredInference { report, source: Arc::from(source), bytes: Arc::from(bytes) })
}

/// Decode an untrusted envelope only. This never grants measured authority. The bytes are held
/// to the ambient memory ceiling; [`decode_within`] raises it
/// to the memory limit of an execution context.
/// # Errors
/// Byte bound, canonical wire, checksum or caller expected-identity mismatch.
pub fn decode(
    bytes: &[u8],
    expected: &MeasuredExpectation,
) -> Result<MeasuredEnvelopeWire, IoError> {
    decode_ceiling(
        bytes,
        expected,
        antecedent_io_core::artifact_admission::artifact_byte_ceiling_ambient(),
    )
}

/// [`decode`] under the execution context `ctx`: the bytes are admitted against its memory
/// limit, which sets the largest envelope this call reads in place of the default ceiling.
/// # Errors
/// As [`decode`], and `execution_resource_limit` when the context does not admit the bytes.
pub fn decode_within(
    bytes: &[u8],
    expected: &MeasuredExpectation,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<MeasuredEnvelopeWire, IoError> {
    let (ceiling, _lease) = crate::artifact_budget::admit_artifact_read(ctx, bytes)?;
    decode_ceiling(bytes, expected, ceiling)
}

/// [`decode_within`], admitting only the artifact the consumer retained: the bytes bind to
/// `retained` before they are read.
///
/// # Errors
/// As [`decode_within`], and `external_binding_mismatch` when the bytes are not the retained
/// artifact.
pub fn decode_expecting_within(
    bytes: &[u8],
    expected: &MeasuredExpectation,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<MeasuredEnvelopeWire, IoError> {
    antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
        decode_within(bytes, expected, ctx)
    })
}

fn decode_ceiling(
    bytes: &[u8],
    expected: &MeasuredExpectation,
    ceiling: usize,
) -> Result<MeasuredEnvelopeWire, IoError> {
    if bytes.len() > ceiling {
        return Err(refusal(
            "measured_inference.bounds_exceeded",
            "measured envelope exceeds the byte ceiling",
        ));
    }
    let family = antecedent_io_core::compiled_study::open_family_artifact(bytes, FAMILY_KIND)?;
    let bytes = family.bytes.as_slice();
    let wire: MeasuredEnvelopeWire = crate::from_cbor(bytes)?;
    if wire.version != 1
        || wire.required_features != [FEATURE]
        || wire.report.version != 1
        || wire.report.identity != *expected
        || wire.report.route != expected.route
        || wire.report.identity.seal != report_seal(&wire.report)?
        || wire.report.identity.candidate_digest
            != crate::identity::digest_canonical(IdentityDomain::Claim, &wire.source).to_hex()
        || wire.report.scalars.len() > MAX_SCALARS
        || crate::to_cbor(&wire)? != bytes
    {
        return Err(refusal(
            "measured_inference.artifact_mismatch",
            "measured envelope differs from expected identity or canonical source",
        ));
    }
    Ok(wire)
}

/// [`decode`], admitting only the artifact the consumer retained: the bytes bind to `retained`
/// ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
///
/// # Errors
///
/// As [`decode`], and `external_binding_mismatch` when the bytes are not the retained artifact.
pub fn decode_expecting(
    bytes: &[u8],
    expected: &MeasuredExpectation,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
) -> Result<MeasuredEnvelopeWire, IoError> {
    antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
        decode(bytes, expected)
    })
}
/// Compare to fresh native authorization after the original independent replay.
pub(crate) fn compare_replay(
    wire: &MeasuredEnvelopeWire,
    measured: &MeasuredInference,
) -> Result<(), IoError> {
    let actual = &wire.report;
    let expected = measured.report();
    let mut historical = actual.clone();
    let same_slot = |stored: &mut MeasuredScalarReport, live: &MeasuredScalarReport| {
        if stored.calibration.basis != live.calibration.basis
            || (stored.calibration != live.calibration
                && !crate::calibration::historical_slot_matches(&stored.calibration))
        {
            return false;
        }
        stored.calibration.clone_from(&live.calibration);
        true
    };
    let calibration_matches = actual.calibration == aggregate_status(&actual.scalars)
        && historical.scalars.len() == expected.scalars.len()
        && historical
            .scalars
            .iter_mut()
            .zip(&expected.scalars)
            .all(|(stored, live)| same_slot(stored, live));
    historical.calibration.clone_from(&expected.calibration);
    historical.identity.seal.clone_from(&expected.identity.seal);
    if !calibration_matches
        || crate::to_cbor(&historical)? != crate::to_cbor(expected)?
        || wire.source != measured.source_artifact()
    {
        return Err(refusal(
            "measured_inference.artifact_mismatch",
            "actual native source, basis, scalar or governing record differs on replay",
        ));
    }
    Ok(())
}

/// The measured posterior-quantile construction: equal-tailed type-7 quantiles.
pub(crate) fn posterior_interval(mut draws: Vec<f64>, level: f64) -> Result<(f64, f64), IoError> {
    if draws.len() < 2 || draws.iter().any(|x| !x.is_finite()) || !(0.0 < level && level < 1.0) {
        return Err(refusal(
            "measured_inference.invalid_report",
            "actual posterior interval inputs are invalid",
        ));
    }
    draws.sort_by(f64::total_cmp);
    let quantile = |p: f64| {
        #[allow(clippy::cast_precision_loss, reason = "bounded native posterior draw indexing")]
        let h = p * (draws.len() - 1) as f64;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "bounded native posterior draw indexing"
        )]
        let lo = h.floor() as usize;
        #[allow(clippy::cast_precision_loss, reason = "bounded native posterior draw indexing")]
        let fraction = h - lo as f64;
        draws[lo] + fraction * (draws[(lo + 1).min(draws.len() - 1)] - draws[lo])
    };
    Ok((quantile((1.0 - level) / 2.0), quantile(1.0 - (1.0 - level) / 2.0)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn posterior_interval_matches_independent_linear_quantile_oracle() {
        let interval = posterior_interval(vec![30.0, 0.0, 10.0, 20.0], 0.5).unwrap();
        assert!((interval.0 - 7.5).abs() < f64::EPSILON);
        assert!((interval.1 - 22.5).abs() < f64::EPSILON);
        assert!(posterior_interval(vec![f64::NAN, 1.0], 0.95).is_err());
        assert!(posterior_interval(vec![1.0], 0.95).is_err());
        assert!(posterior_interval(vec![1.0, 2.0], 1.0).is_err());
    }
    #[test]
    fn sealed_calibrated_flags_and_forged_record_never_grant_source_authority() {
        let source = vec![1, 2, 3];
        for route in ["joint_bayesian", "learned_joint", "nested_fisher", "nested_bayesian"] {
            let mut slot = CalibrationSlotWire::not_measured("invented");
            slot.status = "calibrated".into();
            slot.record_id = Some("invented.record".into());
            slot.calibration_sha = Some("0".repeat(40));
            let mut report = MeasuredInferenceReport {
                version: 1,
                route: route.into(),
                calibration: "calibrated".into(),
                scalars: vec![MeasuredScalarReport {
                    name: "target_effect".into(),
                    point: 2.0,
                    lower: 1.0,
                    upper: 3.0,
                    level: 0.95,
                    calibration: slot,
                }],
                validated_scope: serde_json::json!({"forged":true}),
                identity: MeasuredExpectation {
                    route: route.into(),
                    candidate_digest: crate::identity::digest_canonical(
                        IdentityDomain::Claim,
                        &source,
                    )
                    .to_hex(),
                    premises_digest: "a".repeat(64),
                    data_digest: "b".repeat(64),
                    level: 0.95,
                    scalars: vec!["target_effect".into()],
                    seal: String::new(),
                },
            };
            report.identity.seal = report_seal(&report).unwrap();
            let expected = report.identity.clone();
            let envelope = MeasuredEnvelopeWire {
                version: 1,
                required_features: vec![FEATURE.into()],
                source: source.clone(),
                report,
            };
            let bytes = container(&crate::to_cbor(&envelope).unwrap(), &envelope.report).unwrap();
            // A valid checksum is only an untrusted declaration, not a native factory.
            assert!(decode(&bytes, &expected).is_ok());
            let ctx = antecedent_core::ExecutionContext::for_tests(1);
            assert!(MeasuredInference::consume(&bytes, &expected, &ctx).is_err());
            let mut changed = expected;
            changed.level = 0.9;
            assert!(decode(&bytes, &changed).is_err());
        }
    }

    fn coverage(
        id: &'static str,
        n_min: u64,
        n_max: u64,
    ) -> antecedent_io_core::coverage_records_data::CoverageRecord {
        antecedent_io_core::coverage_records_data::CoverageRecord {
            id,
            validation_schema: 2,
            validation: "none",
            query: "AverageEffect",
            graph_class: "Dag",
            structure: "fixed",
            modality: "tabular",
            inference: "Frequentist",
            estimator: "aipw",
            interval_method: "bootstrap_se",
            se_kind: "",
            dependence: "iid",
            posterior: "",
            functional: "all_observed.mean",
            identification: "point",
            nominal: 0.95,
            n_min,
            n_max,
            replicates_min: 200,
            posterior_draws_min: 0,
            unidentified_mass_max: 0.0,
            observed: 0.96,
            mcse: 0.01,
            replicates: 400,
            boundary: false,
            grid: &[],
            confirmation: &[],
            confirmed_passing_range: None,
            dgp: "fixture",
            test: "fixture",
            calibration_sha: "0123456789abcdef0123456789abcdef01234567",
        }
    }

    fn basis(rows: u64, unidentified_mass: f64) -> CalibrationBasisWire {
        CalibrationBasisWire {
            key: CalibrationKeyWire {
                validation: "none".into(),
                query: "AverageEffect".into(),
                graph_class: "Dag".into(),
                structure: "fixed".into(),
                modality: "tabular".into(),
                inference: "Frequentist".into(),
                estimator: "aipw".into(),
                interval_method: "bootstrap_se".into(),
                se_kind: String::new(),
                dependence: "iid".into(),
                posterior: String::new(),
                functional: "all_observed.mean".into(),
                level: 0.95,
                identification: "point".into(),
            },
            scope: CalibrationScopeWire {
                row_count: rows,
                replicates_ok: Some(200),
                posterior_draws: None,
                unidentified_mass,
            },
        }
    }

    #[test]
    fn mixed_scalar_standing_is_conservative_and_replayed_before_authorization() {
        let mut passing = coverage("cov.mixed.passing.v2_validation_none", 500, 500);
        passing.functional = "passing";
        let mut boundary = coverage("cov.mixed.boundary.v2_validation_none", 500, 500);
        boundary.functional = "boundary";
        boundary.boundary = true;
        let mut outside = coverage("cov.mixed.outside.v2_validation_none", 500, 500);
        outside.functional = "outside";
        // A matching functional without a validation marker carries no standing.
        let mut unmarked = coverage("cov.mixed.unmarked", 500, 500);
        unmarked.functional = "unmarked";
        let records = vec![passing, boundary, outside, unmarked];
        let scalar = |name: &str, rows: u64| ScalarExecution {
            name: name.into(),
            point: 1.0,
            interval: (0.0, 2.0),
            basis: CalibrationBasis::new(
                [
                    "AverageEffect",
                    "Dag",
                    "fixed",
                    "tabular",
                    "Frequentist",
                    "aipw",
                    "bootstrap_se",
                    "",
                    "iid",
                    "",
                    name,
                ]
                .map(Arc::from),
                0.95,
                Arc::from("point"),
                rows,
                Some(200),
                None,
                0.0,
            )
            .with_validation("none"),
        };
        // Keys without records, out-of-range keys, and boundary and passing records
        // produce four distinct native statuses. Check all ordered pairs independently.
        let cases = [
            ("passing", 500, "calibrated", 0),
            ("missing", 500, "not_measured", 1),
            ("unmarked", 500, "not_measured", 1),
            ("outside", 1200, "outside_measured_scope", 2),
            ("boundary", 500, "measured_below_nominal", 3),
        ];
        with_test_records(records, || {
            for &(left, left_rows, left_status, left_rank) in &cases {
                for &(right, right_rows, right_status, right_rank) in &cases {
                    // Scalar names must be distinct even when their bases match.
                    let mut a = scalar(left, left_rows);
                    let mut b = scalar(right, right_rows);
                    a.name = "first".into();
                    b.name = "second".into();
                    let measured = authorize_for(
                        None,
                        "fixture",
                        vec![1, 2, 3],
                        "premises",
                        "data",
                        serde_json::json!({}),
                        vec![a, b],
                    )
                    .unwrap();
                    let report = measured.report();
                    assert_eq!(
                        report.scalars[0].calibration.status, left_status,
                        "aggregate_left_slot"
                    );
                    assert_eq!(
                        report.scalars[1].calibration.status, right_status,
                        "aggregate_right_slot"
                    );
                    let expected = if left_rank >= right_rank { left_status } else { right_status };
                    assert_eq!(report.calibration, expected, "aggregate_mixed_severity");
                    let wire = decode(measured.export(), measured.expectation()).unwrap();
                    assert!(compare_replay(&wire, &measured).is_ok(), "aggregate_matching_replay");
                    if expected != "calibrated" {
                        let mut forged = wire;
                        forged.report.calibration = "calibrated".into();
                        forged.report.identity.seal = report_seal(&forged.report).unwrap();
                        let bytes =
                            container(&crate::to_cbor(&forged).unwrap(), &forged.report).unwrap();
                        let wire = decode(&bytes, &forged.report.identity).unwrap();
                        assert!(
                            matches!(compare_replay(&wire, &measured), Err(IoError::Refused { message, .. }) if message.starts_with("measured_inference.artifact_mismatch:")),
                            "aggregate_resealed_promotion_refusal"
                        );
                    }
                }
            }
        });
    }

    #[test]
    fn slot_for_does_not_calibrate_outside_the_records_or_a_non_finite_mass() {
        use crate::calibration::{
            SAMPLE_SIZE_OUTSIDE_MEASURED_RANGE, UNIDENTIFIED_MASS_ABOVE_MEASURED,
        };
        let uncovered = slot_for(None, &basis(500, 0.0));
        assert_ne!(uncovered.status.as_str(), "calibrated");
        let record = coverage("cov.slot.v2_validation_none", 500, 500);
        let inside = with_test_records(vec![record], || slot_for(None, &basis(500, 0.0)));
        assert_eq!(inside.status.as_str(), "calibrated");
        let outside = with_test_records(vec![record], || slot_for(None, &basis(1200, 0.0)));
        assert_ne!(outside.status.as_str(), "calibrated");
        assert_eq!(outside.reason.as_deref(), Some(SAMPLE_SIZE_OUTSIDE_MEASURED_RANGE));
        let heavy = with_test_records(vec![record], || slot_for(None, &basis(500, 1.0)));
        assert_ne!(heavy.status.as_str(), "calibrated");
        assert_eq!(heavy.reason.as_deref(), Some(UNIDENTIFIED_MASS_ABOVE_MEASURED));
        let non_finite = with_test_records(vec![record], || slot_for(None, &basis(500, f64::NAN)));
        assert_ne!(non_finite.status.as_str(), "calibrated");
        assert_eq!(non_finite.reason.as_deref(), Some(UNIDENTIFIED_MASS_ABOVE_MEASURED));
        let infinite =
            with_test_records(vec![record], || slot_for(None, &basis(500, f64::INFINITY)));
        assert_ne!(infinite.status.as_str(), "calibrated");
        assert_eq!(infinite.reason.as_deref(), Some(UNIDENTIFIED_MASS_ABOVE_MEASURED));
    }
}

#[cfg(test)]
mod shared_refusal_tests {
    use super::{IoError, invalid, refused};

    #[test]
    fn measured_refusals_preserve_code_and_exact_detail_message() {
        for (code, value) in [
            ("route_not_supported", refused("route_not_supported", "detail:slot", "line\nbreak")),
            ("invalid_argument", invalid("detail:slot", "line\nbreak")),
        ] {
            match value {
                IoError::Refused { code: actual, message } => {
                    assert_eq!(actual, code);
                    assert_eq!(message, "detail:slot: line\nbreak");
                }
                other => panic!("unexpected error: {other}"),
            }
        }
    }
}

#[cfg(test)]
mod shared_split_validation_tests {
    #[test]
    fn header_then_columns_preserve_error_order_and_bounds() {
        use super::{validate_split_columns, validate_split_header};
        assert!(
            validate_split_header(false, 0, 0, "detail")
                .unwrap_err()
                .to_string()
                .contains("unknown format version")
        );
        assert!(
            validate_split_header(true, 2, 2, "detail")
                .unwrap_err()
                .to_string()
                .contains("at least one more")
        );
        let mut columns = vec![vec![0.0; 8]; 3];
        assert_eq!(validate_split_columns(&columns, 0, 1, 8, "detail").unwrap(), 8);
        columns[0].push(f64::NAN);
        assert!(
            validate_split_columns(&columns, 0, 0, 8, "detail")
                .unwrap_err()
                .to_string()
                .contains("one length")
        );
        columns[0].pop();
        columns[0][0] = f64::NAN;
        assert!(
            validate_split_columns(&columns, 0, 0, 8, "detail")
                .unwrap_err()
                .to_string()
                .contains("non-finite")
        );
        columns[0][0] = 0.0;
        assert!(
            validate_split_columns(&columns, 0, 0, 8, "detail")
                .unwrap_err()
                .to_string()
                .contains("distinct columns")
        );
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;

    #[test]
    fn measured_inference_expecting_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        support::assert_binds(
            MeasuredInference::consume(
                support::bytes(),
                &crate::retained_test_support::measured_expectation(),
                &ctx,
            ),
            MeasuredInference::consume_expecting(
                support::bytes(),
                &crate::retained_test_support::measured_expectation(),
                &ctx,
                &support::matching_container(),
            ),
            MeasuredInference::consume_expecting(
                support::bytes(),
                &crate::retained_test_support::measured_expectation(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            decode(support::bytes(), &crate::retained_test_support::measured_expectation()),
            decode_expecting(
                support::bytes(),
                &crate::retained_test_support::measured_expectation(),
                &support::matching_container(),
            ),
            decode_expecting(
                support::bytes(),
                &crate::retained_test_support::measured_expectation(),
                &support::other(),
            ),
        );
    }

    #[test]
    fn measured_decode_expecting_within_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        let expected = support::measured_expectation();
        support::assert_binds(
            decode_within(support::bytes(), &expected, &ctx),
            decode_expecting_within(
                support::bytes(),
                &expected,
                &support::matching_container(),
                &ctx,
            ),
            decode_expecting_within(support::bytes(), &expected, &support::other(), &ctx),
        );
    }
}

#[cfg(test)]
mod ceiling_tests {
    use super::*;

    #[test]
    fn a_small_memory_limit_refuses_the_bytes() {
        let ctx =
            antecedent_core::ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        let expected = MeasuredExpectation {
            route: "adaptive_interval".into(),
            candidate_digest: String::new(),
            premises_digest: String::new(),
            data_digest: String::new(),
            level: 0.95,
            scalars: Vec::new(),
            seal: String::new(),
        };
        assert!(decode_within(&[0u8; 4096], &expected, &ctx).is_err());
        assert!(MeasuredInference::consume(&[0u8; 4096], &expected, &ctx).is_err());
    }
}
