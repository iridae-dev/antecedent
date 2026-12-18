//! Measured whole-unit inference from the ORIGINAL checked temporal source.
//! The native source proof and both effect arms are replayed; plain-panel
//! calibration is never substituted for checked-source evidence.
use super::recalc_temporal::{TemporalRunError, TemporalSession, consume_temporal_recalc_artifact};
use antecedent_core::{ExecutionContext, RngFactory, reason_code};
use antecedent_estimate::temporal_dependent_interval::{DependentIntervalConfig, IntervalMethod};
use antecedent_io::IoError;
use antecedent_io::measured_inference::{
    MeasuredExpectation, MeasuredInferenceReport, ScalarExecution, build_report_for, decode,
    encode_report,
};
use antecedent_io::temporal_interval_artifact::{IntervalConfigWire, IntervalResultWire};
use antecedent_io::temporal_recalc_artifact::{TemporalFunctionalWire, TemporalRecalcArtifactWire};
use antecedent_io_core::unit_calibration::{LEGACY_WIRE_STATUS, is_v1_wire_status};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
/// Optional caller byte bound of the original source inside a measured temporal artifact.
/// The default states none: the source is admitted against the context's memory limit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MeasuredLimits {
    /// Largest original source proof, in bytes.
    pub max_source_bytes: usize,
}

impl Default for MeasuredLimits {
    fn default() -> Self {
        Self { max_source_bytes: usize::MAX }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckedSource {
    version: u32,
    required_features: Vec<String>,
    calibration: String,
    source: Vec<u8>,
    config: IntervalConfigWire,
    result: IntervalResultWire,
}
/// Native factory-only measured original-source interval. Serialized report
/// flags or caller-provided bases cannot construct this type.
#[derive(Clone, Debug)]
pub struct CheckedMeasuredTemporal {
    report: MeasuredInferenceReport,
    bytes: Arc<[u8]>,
    source: Arc<[u8]>,
}
fn refused(code: &'static str, detail: &str, message: &str) -> TemporalRunError {
    crate::error::io_refused(code, detail, message).into()
}
// Every method uses the same complete balanced history design as its calibration.
// Counting sixteen rows alone would admit duplicated or missing cells in basic/percentile.
fn complete_binary_unit(unit: &antecedent_io::temporal_recalc_artifact::TemporalUnitWire) -> bool {
    if unit.histories.len() != 16 {
        return false;
    }
    let mut seen = 0u16;
    for h in &unit.histories {
        let (&[a1, a2], &[l2]) = (h.actions.as_slice(), h.covariates.as_slice()) else {
            return false;
        };
        if [h.s0, a1, l2, a2].iter().any(|state| *state > 1)
            || ![0.0f64.to_bits(), (-0.0f64).to_bits(), 1.0f64.to_bits()].contains(&h.y.to_bits())
        {
            return false;
        }
        let bit = 1u16 << (h.s0 * 8 + a1 * 4 + l2 * 2 + a2);
        if seen & bit != 0 {
            return false;
        }
        seen |= bit;
    }
    seen == u16::MAX
}
fn preflight(
    source: &TemporalRecalcArtifactWire,
    config: &DependentIntervalConfig,
    ctx: &ExecutionContext,
    source_bytes: usize,
) -> Result<(&'static str, bool), TemporalRunError> {
    let request = &source.request;
    let measured_effect = matches!(
        &request.functional,
        TemporalFunctionalWire::Effect { active, control }
            if active.as_slice() == [1, 1] && control.as_slice() == [0, 0]
    );
    let measured_response = matches!(
        &request.functional,
        TemporalFunctionalWire::Response { sequence } if sequence.as_slice() == [0, 0]
    );
    let effect = matches!(&request.functional, TemporalFunctionalWire::Effect { .. });
    // A request outside the measured protocol is still computed and reported; its calibration
    // slot says `not_measured`. Calibration annotates the interval and never gates it.
    let measured = (measured_effect
        || (measured_response && config.method == IntervalMethod::Studentized))
        && config.level.to_bits() == 0.95f64.to_bits()
        && config.replicates == config.method.default_replicates()
        && config.min_units == 20
        && config.max_failed_fraction.to_bits() == 0.05f64.to_bits()
        && request.initial_state.map(f64::to_bits) == [0.3f64.to_bits(), 0.7f64.to_bits()]
        && request.horizon == 2
        && request.lag_alignment == [0, 1, 2, 2, 2]
        && request.bidirected.is_empty()
        && request.selection_targets == [0]
        && request.edges.len() == 10
        && [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
            .iter()
            .all(|edge| request.edges.contains(edge))
        && (64..=256).contains(&request.units.len())
        && request.units.iter().all(complete_binary_unit);
    if ctx.cancellation.is_cancelled() {
        return Err(IoError::Refused {
            code: reason_code!("cancelled_no_claim"),
            message: "checked temporal interval cancelled before replay".into(),
        }
        .into());
    }
    let rows = request.units.iter().map(|u| u.histories.len()).sum::<usize>();
    let planned = u64::try_from(rows)
        .unwrap_or(u64::MAX)
        .saturating_mul(2048)
        .saturating_add(u64::try_from(source_bytes).unwrap_or(u64::MAX).saturating_mul(8))
        .saturating_add(4 * 1024 * 1024);
    if ctx.memory_limit_bytes().is_some_and(|limit| limit < planned) {
        return Err(refused(
            reason_code!("execution_resource_limit"),
            "checked_temporal.resource_limit",
            "planned source replay and interval receipt exceed memory budget",
        ));
    }
    Ok((if effect { "effect" } else { "response" }, measured))
}

/// Replay the scalar geometry and its basis. The original seal was already checked against
/// the caller's retained expectation. Its historical annotations do not authorize the replay.
fn reports_match(
    historical: &MeasuredInferenceReport,
    current: &MeasuredInferenceReport,
) -> Result<bool, IoError> {
    let mut projected = current.clone();
    let ([stored], [live]) = (historical.scalars.as_slice(), projected.scalars.as_mut_slice())
    else {
        return Ok(false);
    };
    if historical.calibration != stored.calibration.status.as_str()
        || !stored.calibration.secondary.is_empty()
        || antecedent_io::to_cbor(&stored.calibration.basis)?
            != antecedent_io::to_cbor(&live.calibration.basis)?
        || (stored.calibration != live.calibration
            && !antecedent_io::calibration::historical_slot_matches(&stored.calibration))
    {
        return Ok(false);
    }
    live.calibration = stored.calibration.clone();
    projected.calibration.clone_from(&historical.calibration);
    projected.identity.seal.clone_from(&historical.identity.seal);
    Ok(antecedent_io::to_cbor(&projected)? == antecedent_io::to_cbor(historical)?)
}

impl CheckedMeasuredTemporal {
    /// What the measurement records say about the products of
    /// `propagation_chain.recalculation_temporal`.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::PROPAGATION_CHAIN_RECALCULATION_TEMPORAL,
        )
    }

    /// Produce from a retained checked session and its ORIGINAL source proof.
    /// # Errors
    /// Not measured protocol, source/interval refusal, cancellation, limits or stale evidence.
    pub fn produce(
        session: &TemporalSession,
        config: &DependentIntervalConfig,
        ctx: &ExecutionContext,
    ) -> Result<Self, TemporalRunError> {
        Self::produce_with_limits(session, config, ctx, MeasuredLimits::default())
    }
    /// [`Self::produce`] under caller-declared byte limits.
    /// # Errors
    /// As [`Self::produce`], with `limits.max_source_bytes` as the source bound.
    pub fn produce_with_limits(
        session: &TemporalSession,
        config: &DependentIntervalConfig,
        ctx: &ExecutionContext,
        limits: MeasuredLimits,
    ) -> Result<Self, TemporalRunError> {
        let (scoped, publication) = super::recalc_receipt::begin_recalc_publication(
            Some(ctx),
            crate::planner::lowered::ProgramCell::RecalculationTemporal,
            "antecedent.recalc_temporal.TemporalSession.dependent_interval",
        )?;
        publication.finish(Self::produce_with_wire_status(
            session,
            config,
            &scoped,
            limits,
            LEGACY_WIRE_STATUS,
        ))
    }

    fn produce_with_wire_status(
        session: &TemporalSession,
        config: &DependentIntervalConfig,
        ctx: &ExecutionContext,
        limits: MeasuredLimits,
        wire_status: &str,
    ) -> Result<Self, TemporalRunError> {
        let original = session.export_result()?;
        if original.len() > limits.max_source_bytes {
            return Err(refused(
                reason_code!("execution_resource_limit"),
                "checked_temporal.resource_limit",
                "original source exceeds the declared source byte limit",
            ));
        }
        let source = TemporalRecalcArtifactWire::decode(&original)?;
        let (name, measured) = preflight(&source, config, ctx, original.len())?;
        let mut producing = ctx.clone();
        producing.rng = RngFactory::from_seed(source.seed);
        let result = session.candidate_interval_replay(config, &producing)?;
        let bundle = CheckedSource {
            version: 1,
            required_features: vec!["checked_temporal_measured_source_v1".into()],
            calibration: wire_status.into(),
            source: original,
            config: IntervalConfigWire::from_config(config),
            result: IntervalResultWire::from_interval(&result),
        };
        let bytes = antecedent_io::to_cbor(&bundle)?;
        let scope = serde_json::json!({
            "validation_design":"independent_binary_units_checked_initial_shift",
            "evidence_interpretation":"finite validation grid for the original checked binary two-step source; no arbitrary temporal-model or callback coverage",
            "declared_model_assumptions":["independent units","correct source graph and initial-state-only selection","complete binary two-step histories"],
            "sampling_assumptions_authenticated_from_rows":false,
            "functional":source.request.functional,"target_law":source.request.initial_state,
            "source_data_digest":source.data_digest,"source_premises_digest":source.premises_digest,
            "snapshot_id":source.request.snapshot_id,"initial_state_id":source.request.initial_state_id,
            "producing_seed":source.seed,"bootstrap_seed":config.seed,"config":bundle.config,
            "units":result.units,"histories_per_unit":16,"reported_scalar":name
        });
        let report = build_report_for(
            Some(
                crate::support::units_generated::PROPAGATION_CHAIN_RECALCULATION_TEMPORAL.as_str(),
            ),
            "checked_temporal",
            &bytes,
            &source.premises_digest,
            &source.data_digest,
            scope,
            vec![ScalarExecution {
                name: name.into(),
                point: result.point,
                interval: (result.lower, result.upper),
                basis: {
                    let mut basis = result.calibration_basis();
                    if !measured {
                        basis.estimator =
                            format!("{}+outside_measured_protocol", basis.estimator).into();
                    }
                    basis
                },
            }],
        )?;
        let envelope = encode_report(&bytes, &report)?;
        // Exported as the one saved-study container, identified by the report's own seal; the
        // consumer's `decode` opens that container before it reads the envelope.
        let envelope = antecedent_io_core::compiled_study::export_family_artifact(
            "measured_inference",
            &[&report.identity.seal],
            envelope,
        )?;
        Ok(Self { report, bytes: Arc::from(envelope), source: Arc::from(bytes) })
    }
    /// Consume by freshly reidentifying/refitting the original source and both arms,
    /// then replaying every whole-unit draw and rederiving all scalar evidence.
    /// # Errors
    /// Any changed source, full interval receipt, expected identity, scope or evidence.
    pub fn consume(
        bytes: &[u8],
        expected: &MeasuredExpectation,
        ctx: &ExecutionContext,
    ) -> Result<Self, TemporalRunError> {
        Self::consume_with_limits(bytes, expected, ctx, MeasuredLimits::default())
    }
    /// [`Self::consume`] under caller-declared byte limits.
    /// # Errors
    /// As [`Self::consume`], with `limits.max_source_bytes` as the source bound.
    pub fn consume_with_limits(
        bytes: &[u8],
        expected: &MeasuredExpectation,
        ctx: &ExecutionContext,
        limits: MeasuredLimits,
    ) -> Result<Self, TemporalRunError> {
        let wire = decode(bytes, expected)?;
        let bundle: CheckedSource = antecedent_io::from_cbor(&wire.source)?;
        if bundle.version != 1
            || bundle.required_features != ["checked_temporal_measured_source_v1"]
            || !is_v1_wire_status(&bundle.calibration)
            || bundle.source.len() > limits.max_source_bytes
            || antecedent_io::to_cbor(&bundle)? != wire.source
        {
            return Err(refused(
                reason_code!("invalid_argument"),
                "checked_temporal.foreign_bundle",
                "foreign or noncanonical checked source bundle",
            ));
        }
        let original = TemporalRecalcArtifactWire::decode(&bundle.source)?;
        let config = bundle.config.to_config()?;
        preflight(&original, &config, ctx, bundle.source.len())?;
        let mut producing = ctx.clone();
        producing.rng = RngFactory::from_seed(original.seed);
        let (session, _) = consume_temporal_recalc_artifact(&bundle.source, &producing)?;
        let measured = Self::produce_with_wire_status(
            &session,
            &config,
            &producing,
            limits,
            &bundle.calibration,
        )?;
        if measured.source_artifact() != wire.source
            || !reports_match(&wire.report, measured.report())?
        {
            return Err(refused(
                reason_code!("external_verification_failed"),
                "checked_temporal.replay_mismatch",
                "original proof, complete interval receipt or calibrated scalar differs on independent replay",
            ));
        }
        Ok(measured)
    }
    /// Actual verified scalar report.
    #[must_use]
    pub const fn report(&self) -> &MeasuredInferenceReport {
        &self.report
    }
    /// Original source, proof, configuration and interval bundle with its historical wire marker.
    #[must_use]
    pub fn source_artifact(&self) -> &[u8] {
        &self.source
    }
    /// Immutable canonical measured envelope; export performs no fits.
    #[must_use]
    pub fn export(&self) -> &[u8] {
        &self.bytes
    }
    /// Retain this expectation separately for fresh independent consumption.
    #[must_use]
    pub const fn expectation(&self) -> &MeasuredExpectation {
        &self.report.identity
    }
    /// Readable original checked source/proof and complete interval receipt.
    /// # Errors
    /// Internal stored encoding failure.
    pub fn source_report(&self) -> Result<serde_json::Value, IoError> {
        let bundle: CheckedSource = antecedent_io::from_cbor(&self.source)?;
        let source = TemporalRecalcArtifactWire::decode(&bundle.source)?;
        Ok(
            serde_json::json!({"calibration":crate::support::capability_calibration("propagation_chain.recalculation_temporal"),"source":source,"config":bundle.config,"result":bundle.result}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::recalc_temporal::{
        TemporalFunctional, TemporalHistoryWire, TemporalRequest, TemporalUnitWire,
        execute_temporal_with_receipt,
    };
    use super::*;

    fn session() -> TemporalSession {
        let mut state = 731u64;
        let mut units = Vec::new();
        for unit_id in 0..80u64 {
            let mut histories = Vec::new();
            for s0 in 0..2u32 {
                for a1 in 0..2u32 {
                    for l2 in 0..2u32 {
                        for a2 in 0..2u32 {
                            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                            let y = f64::from(u32::from(
                                (state >> 32) % 10 < u64::from(3 + s0 + l2 + a1 + a2),
                            ));
                            histories.push(TemporalHistoryWire::two_step(
                                u64::try_from(histories.len()).unwrap() * 3,
                                s0,
                                a1,
                                l2,
                                a2,
                                y,
                            ));
                        }
                    }
                }
            }
            units.push(TemporalUnitWire { unit_id, histories });
        }
        let request = TemporalRequest {
            edges: vec![
                (0, 1),
                (0, 2),
                (0, 3),
                (0, 4),
                (1, 2),
                (1, 3),
                (1, 4),
                (2, 3),
                (2, 4),
                (3, 4),
            ],
            bidirected: vec![],
            selection_targets: vec![0],
            horizon: 2,
            lag_alignment: vec![0, 1, 2, 2, 2],
            period: (0, 49),
            units,
            snapshot_id: "measured-artifact-oracle".into(),
            initial_state: [0.3, 0.7],
            initial_state_id: "fixed-target-law".into(),
            functional: TemporalFunctional::Effect { active: vec![1, 1], control: vec![0, 0] },
            benefit_per_unit: 1.0,
            cost: 0.0,
        };
        let mut session = TemporalSession::new();
        execute_temporal_with_receipt(&mut session, &request, &ExecutionContext::for_tests(731))
            .unwrap();
        session
    }

    #[test]
    fn a_checked_effect_is_reported_with_an_ordered_interval() {
        let context = ExecutionContext::for_tests(99_991);
        let config = DependentIntervalConfig {
            method: IntervalMethod::Studentized,
            seed: 901,
            ..DependentIntervalConfig::default()
        };
        let measured = CheckedMeasuredTemporal::produce(&session(), &config, &context)
            .expect("the interval is reported with its calibration annotation");
        let scalar = &measured.report().scalars[0];
        assert_eq!(scalar.name, "effect");
        assert!(scalar.lower <= scalar.point && scalar.point <= scalar.upper);
    }

    fn estimator(config: &DependentIntervalConfig) -> String {
        let measured = CheckedMeasuredTemporal::produce(
            &session(),
            config,
            &ExecutionContext::for_tests(99_991),
        )
        .expect("the interval is reported with its calibration annotation");
        let basis = measured.report().scalars[0].calibration.basis.clone().expect("a basis");
        basis.key.estimator.clone()
    }

    #[test]
    fn a_percentile_effect_runs_inside_the_protocol_only_at_its_replicate_count() {
        let inside = DependentIntervalConfig {
            seed: 901,
            ..DependentIntervalConfig::for_method(IntervalMethod::Percentile)
        };
        assert_eq!(inside.replicates, 2000);
        assert!(!estimator(&inside).ends_with("+outside_measured_protocol"));
        let outside = DependentIntervalConfig { replicates: 500, ..inside };
        assert!(estimator(&outside).ends_with("+outside_measured_protocol"));
    }

    #[test]
    fn historical_v1_checked_temporal_annotation_preserves_exact_scalar_replay() {
        let context = ExecutionContext::for_tests(99_991);
        let config = DependentIntervalConfig { replicates: 40, seed: 901, ..Default::default() };
        // The v1 producer used the temporal recalculation unit's then-current snapshot label.
        let historical = CheckedMeasuredTemporal::produce_with_wire_status(
            &session(),
            &config,
            &context,
            MeasuredLimits::default(),
            "measured_below_nominal",
        )
        .unwrap();
        let held = historical.expectation().clone();
        let live = CheckedMeasuredTemporal::consume(historical.export(), &held, &context).unwrap();
        assert_eq!(live.export(), historical.export());
        assert_eq!(
            live.source_report().unwrap()["calibration"],
            crate::support::capability_calibration("propagation_chain.recalculation_temporal")
        );

        let mut archived_report = historical.report().clone();
        archived_report.calibration = "measured_below_nominal".into();
        archived_report.scalars[0].calibration.status = "measured_below_nominal".into();
        assert!(!reports_match(&archived_report, live.report()).unwrap());
        archived_report.scalars[0].upper += 1.0;
        assert!(!reports_match(&archived_report, live.report()).unwrap());
    }
}
