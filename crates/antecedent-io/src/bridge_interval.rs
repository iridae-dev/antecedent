//! The interval of a bridged claim: the source claim's declared sampling uncertainty
//! carried through the bridge's mapping together with the mapping's own estimation
//! uncertainty.
//!
//! A bridged value is a function of the source estimate and of what the mapping was
//! estimated from. Its interval is built from both, by mapping:
//!
//! * identity and declared affine maps are exact transforms of the source interval
//!   (`value = a + b * source`; the endpoints are mapped and ordered); the map is
//!   declared exact, so only the source's standard error enters;
//! * a trial-level least-squares line gives the prediction interval of the terminal
//!   effect of a new trial: variance
//!   `s^2 (1 + 1/k + (x - xbar)^2 / Sxx) + slope^2 se^2`, Student-t with `k - 2`
//!   degrees of freedom, where `s^2` is the residual variance of the `k` validation
//!   trials (treated as exact points, which is what the contract's mapping does) and
//!   `se` is the source standard error;
//! * a binary-misclassification correction propagates the source standard error and the
//!   declared variances of the sensitivity and specificity by the delta method:
//!   `p = (q + Sp - 1) / J`, `Var(p) = [se_q^2 + p^2 Var(Se) + (1 - p)^2 Var(Sp)] / J^2`
//!   with `J = Se + Sp - 1`; the forward map has
//!   `Var(q) = J^2 se_p^2 + p^2 Var(Se) + (1 - p)^2 Var(Sp)`. The interval is clipped to
//!   `[0, 1]`.
//!
//! What it requires: the source claim's standard error, supplied with it (a declared
//! source claim carries a point value only and nothing here estimates it). Without
//! one the request refuses. What it does not carry: the declared assumptions of the
//! bridge (they stay unresolved obligations), invariance of the mapping across
//! populations beyond a declared premise, and any individual-level reading.
//!
//! The interval is reported with its calibration status: `calibrated` where a current
//! attesting coverage record measured this construction at this bridge kind, mapping,
//! direction and (for a trial-level line) number of validation trials, and otherwise the
//! status that names why not. The record is resolved from the shipped coverage table and
//! nothing the caller declares sets the status.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ExternalRefusal;
use antecedent_contract::bridge::{
    BridgeMapping, BridgedClaim, MappingKind, MeasurementDirection, SourceMappingDependence,
    TrialEffectPair,
};
use antecedent_core::measurement_model::{MeasurementParameters, ParameterEvidence};
use antecedent_core::reason_code;
use antecedent_io_core::calibration::{
    CalibrationBasisWire, CalibrationKeyWire, CalibrationScopeWire, capability_interval_slot,
};
use antecedent_io_core::contract_section::{CalibrationSlotWire, CalibrationStatus};
use antecedent_stats::{normal_ppf, student_t_ppf};

/// Query axis name of every bridged-claim interval coverage record.
pub const BRIDGE_INTERVAL_QUERY: &str = "BridgedClaimInterval";
/// Smallest Youden index of a measurement correction the delta method is published for.
pub const BRIDGE_INTERVAL_MIN_YOUDEN: f64 = 0.3;
/// Largest standard error of a declared sensitivity or specificity the delta method is
/// published for.
pub const BRIDGE_INTERVAL_MAX_RATE_SD: f64 = 0.05;
/// Assumptions every bridged interval states.
pub const BRIDGE_INTERVAL_ASSUMPTIONS: &str = "the source estimate is approximately normal \
    with the declared standard error; the mapping's evidence is independent of the source \
    estimate; the trial-level relation is linear with exchangeable residuals and the validation \
    effects are exact points; the declared assumptions of the bridge are unresolved obligations \
    the interval does not discharge";

const BRIDGE_INTERVAL_STAGE: &str = "bind";
const BRIDGE_INTERVAL_DETAIL_SOURCE_UNCERTAINTY: &str =
    antecedent_core::reason_details::scientific_bridge::INTERVAL_SOURCE_UNCERTAINTY_REQUIRED;
const BRIDGE_INTERVAL_DETAIL_OUTSIDE_MEASURED: &str =
    antecedent_core::reason_details::scientific_bridge::INTERVAL_SCOPE_OUTSIDE_MEASURED;

/// The interval of a bridged value.
#[derive(Clone, Debug, PartialEq)]
pub struct BridgedClaimInterval {
    /// Lower end.
    pub lower: f64,
    /// Upper end.
    pub upper: f64,
    /// Nominal two-sided level.
    pub level: f64,
    /// The source value that was bridged.
    pub source_value: f64,
    /// The bridged value.
    pub value: f64,
    /// The source standard error supplied with the claim.
    pub source_standard_error: f64,
    /// Standard error of the bridged value: the source's, propagated, together with the
    /// mapping's own.
    pub standard_error: f64,
    /// Degrees of freedom of the Student-t reference; `None` for the normal reference.
    pub degrees_of_freedom: Option<f64>,
    /// The mapping.
    pub mapping: MappingKind,
    /// Construction label.
    pub construction: &'static str,
    /// What supports the interval: `coverage_record` (a current attesting record measured
    /// the construction), `uncalibrated_construction` (computed; the calibration slot says why no
    /// record governs it) or `exact_transform_of_declared_source_interval` (an identity or
    /// declared affine map of the source interval: the bridge adds no uncertainty and
    /// no estimation, so the interval's level is the declared source interval's own).
    pub supported_by: &'static str,
    /// Governing coverage record (empty on an unsupported construction or an exact transform).
    pub coverage_record: String,
    /// Commit the governing record was measured at (empty on an unsupported construction or an
    /// exact transform).
    pub calibration_sha: String,
    /// Stated assumptions, [`BRIDGE_INTERVAL_ASSUMPTIONS`].
    pub assumptions: &'static str,
    /// Calibration annotation resolved from the construction basis. It annotates the interval:
    /// a design no coverage record measured is reported with `not_measured` or
    /// `outside_measured_scope`, never refused.
    pub calibration: CalibrationSlotWire,
}

impl BridgedClaimInterval {
    /// What the measurement records say about the products of the bridged-interval unit.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> antecedent_io_core::unit_measurement::Measurement {
        antecedent_io_core::unit_measurement::Measurement::of_unit(
            "capability",
            "propagation_chain.scientific_bridge_interval",
        )
    }
}

/// An interval built from the bridged claim with the calibration basis a coverage record
/// would have to match. Unsupported: `coverage_record` is empty, and the value is not a
/// published claim; [`bridged_claim_interval`] is the only route that publishes.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstructedBridgeInterval {
    /// The interval, with no governing record.
    pub interval: BridgedClaimInterval,
    /// The key and scope a coverage record must equal and cover.
    pub basis: CalibrationBasisWire,
}

fn bridge_interval_refusal(
    code: &'static str,
    detail: &str,
    remedy: &'static str,
) -> ExternalRefusal {
    ExternalRefusal::new(code, BRIDGE_INTERVAL_STAGE, detail).with_remedy(remedy)
}

fn bridge_interval_scope_refusal(message: String) -> ExternalRefusal {
    bridge_interval_refusal(
        reason_code!("route_not_supported"),
        BRIDGE_INTERVAL_DETAIL_OUTSIDE_MEASURED,
        "ask for the interval inside a measured design: a bridge kind and mapping with a \
         current attesting coverage record, a validated trial count, rates with a Youden index \
         and standard errors inside the measured range, and level 0.95",
    )
    .with_offending(message)
}

fn bridge_interval_mapping_label(kind: MappingKind) -> &'static str {
    match kind {
        MappingKind::Identity => "identity",
        MappingKind::Affine => "affine",
        MappingKind::TrialLevelLinear => "trial_level_linear",
        MappingKind::MeasurementCorrection => "measurement_correction",
        _ => "unsupported_mapping",
    }
}

fn bridge_interval_trial_moments(trials: &[TrialEffectPair]) -> (f64, f64, f64, f64, f64) {
    let k = trials.len() as f64;
    let mean_x = trials.iter().map(|t| t.surrogate_effect).sum::<f64>() / k;
    let mean_y = trials.iter().map(|t| t.terminal_effect).sum::<f64>() / k;
    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    for t in trials {
        let dx = t.surrogate_effect - mean_x;
        let dy = t.terminal_effect - mean_y;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    (mean_x, sxx, sxy, syy, k)
}

#[allow(clippy::result_large_err, reason = "the refusal is the shared external refusal type")]
fn validate_bridge_interval_input(
    bridged: &BridgedClaim,
    source_standard_error: Option<f64>,
    level: f64,
) -> Result<f64, ExternalRefusal> {
    if let (BridgeMapping::Identity | BridgeMapping::Affine { .. }, Some(uncertainty)) =
        (&bridged.contract.mapping, &bridged.contract.mapping_uncertainty)
        && (uncertainty.intercept_variance > 0.0 || uncertainty.slope_variance > 0.0)
    {
        return Err(bridge_interval_scope_refusal(format!(
            "the affine map declares uncertainty `{}`: it is no exact transform of the \
                 source interval, and its propagated variance is an uncalibrated spread that no \
                 coverage record measured",
            uncertainty.id
        )));
    }
    if let Some(SourceMappingDependence::SlopeCovariance { evidence, .. }) =
        &bridged.contract.source_dependence
    {
        return Err(bridge_interval_scope_refusal(format!(
            "the source and the mapping share information (`{evidence}`): the interval's \
             calibration basis states they are independent, and no coverage record measured a \
             dependent design"
        )));
    }
    let Some(se) = source_standard_error else {
        return Err(bridge_interval_refusal(
            reason_code!("required_option_missing"),
            BRIDGE_INTERVAL_DETAIL_SOURCE_UNCERTAINTY,
            "supply the source claim's standard error with its own provenance: a bridged \
             interval carries the source estimate's sampling uncertainty, which the declared \
             point value does not state",
        ));
    };
    if !(se.is_finite() && se >= 0.0) {
        return Err(bridge_interval_scope_refusal(format!(
            "source standard error {se} is not a finite non-negative number"
        )));
    }
    if !(level.is_finite() && level > 0.0 && level < 1.0) {
        return Err(bridge_interval_scope_refusal(format!(
            "level {level} is not strictly inside (0, 1)"
        )));
    }
    Ok(se)
}

fn bridge_interval_basis(
    bridged: &BridgedClaim,
    construction: &str,
    direction: &str,
    row_count: u64,
    level: f64,
    measurement_outside_range: bool,
) -> CalibrationBasisWire {
    let mapping = bridged.mapping;
    CalibrationBasisWire {
        key: CalibrationKeyWire {
            validation: "not_applicable".into(),
            query: BRIDGE_INTERVAL_QUERY.to_owned(),
            graph_class: "NotApplicable".to_owned(),
            structure: "fixed".to_owned(),
            modality: "claim_value".to_owned(),
            inference: "Frequentist".to_owned(),
            estimator: format!(
                "scientific_bridge_{}{}",
                bridge_interval_mapping_label(mapping),
                if measurement_outside_range { "+rates_outside_measured_range" } else { "" }
            ),
            interval_method: construction.to_owned(),
            se_kind: "declared_source_standard_error".to_owned(),
            dependence: "source_independent_of_mapping_evidence".to_owned(),
            posterior: String::new(),
            functional: format!("bridge={};direction={direction}", bridged.kind().as_str()),
            level,
            identification: "point".to_owned(),
        },
        scope: CalibrationScopeWire {
            row_count,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
    }
}

/// Construct the interval of `bridged` from the source claim's standard error, without
/// resolving a coverage record. A measurement scores this; a caller publishes through
/// [`bridged_claim_interval`].
///
/// # Errors
/// `required_option_missing` with `scientific_bridge.interval_source_uncertainty_required`
/// when the source standard error is absent; `route_not_supported` with
/// `scientific_bridge.interval_scope_outside_measured` for a level outside
/// `[0.5, 0.9999]`, a negative or non-finite standard error, a Youden index or declared
/// rate standard error outside the measured range, or a degenerate trial-level fit.
#[allow(
    clippy::too_many_lines,
    clippy::result_large_err,
    reason = "one construction per mapping kind; the refusal is the shared external refusal type"
)]
pub fn construct_bridged_claim_interval(
    bridged: &BridgedClaim,
    source_standard_error: Option<f64>,
    level: f64,
) -> Result<ConstructedBridgeInterval, ExternalRefusal> {
    let se = validate_bridge_interval_input(bridged, source_standard_error, level)?;
    // Any level strictly inside (0, 1) is computed; its calibration status comes from the
    // coverage record that matches it, `not_measured` when none does.
    let support = bridged.contract.check_support()?;
    let tail = 1.0 - (1.0 - level) / 2.0;
    let x0 = bridged.source_value;
    let value = bridged.value;
    let z = normal_ppf(tail);
    let validation_units;
    let mut measurement_outside_range = false;
    let (lower, upper, standard_error, degrees_of_freedom, construction, direction, row_count) =
        match &bridged.contract.mapping {
            BridgeMapping::Identity => {
                (value - z * se, value + z * se, se, None, "normal_exact_transform", "none", 1_u64)
            }
            BridgeMapping::Affine { slope, .. } => {
                let half = z * slope.abs() * se;
                (
                    value - half,
                    value + half,
                    slope.abs() * se,
                    None,
                    "normal_exact_transform",
                    "none",
                    1,
                )
            }
            BridgeMapping::TrialLevelLinear(validation) => {
                let (mean_x, sxx, sxy, syy, k) = bridge_interval_trial_moments(&validation.trials);
                if k < 3.0 || sxx <= 0.0 {
                    return Err(bridge_interval_scope_refusal(
                        "the validation trials do not determine a line".to_owned(),
                    ));
                }
                let slope = sxy / sxx;
                let rss = (syy - sxy * sxy / sxx).max(0.0);
                let df = k - 2.0;
                let residual_variance = rss / df;
                let leverage = 1.0 / k + (x0 - mean_x).powi(2) / sxx;
                let variance = residual_variance * (1.0 + leverage) + slope * slope * se * se;
                let sd = variance.sqrt();
                if !(sd.is_finite() && sd > 0.0) {
                    return Err(bridge_interval_scope_refusal(
                        "the trial-level residual variance is zero and the source has no \
                         standard error; no prediction interval is built"
                            .to_owned(),
                    ));
                }
                let t = student_t_ppf(tail, df);
                (
                    value - t * sd,
                    value + t * sd,
                    sd,
                    Some(df),
                    "student_t_prediction_interval",
                    "none",
                    validation.trials.len() as u64,
                )
            }
            BridgeMapping::MeasurementCorrection(model) => {
                let MeasurementParameters::Binary { rates, .. } = &model.parameters else {
                    return Err(bridge_interval_scope_refusal(
                        "the measurement model is not a binary one".to_owned(),
                    ));
                };
                let [shared] = rates.as_slice() else {
                    return Err(bridge_interval_scope_refusal(
                        "the correction needs one shared pair of rates".to_owned(),
                    ));
                };
                let ParameterEvidence::ValidationSample { units, .. } = &model.evidence else {
                    return Err(bridge_interval_scope_refusal(
                        "the rates' sampling variances are propagated only for rates estimated \
                         from a stated validation sample"
                            .to_owned(),
                    ));
                };
                validation_units = *units;
                let j = shared.sensitivity + shared.specificity - 1.0;
                let (var_se, var_sp) = (shared.sensitivity_variance, shared.specificity_variance);
                let positive = matches!(j.partial_cmp(&0.0), Some(std::cmp::Ordering::Greater));
                if !positive || !var_se.is_finite() || !var_sp.is_finite() {
                    return Err(bridge_interval_scope_refusal(format!(
                        "Youden index {j} is not positive or a declared rate variance is not \
                         finite: the correction is not invertible"
                    )));
                }
                // A Youden index below BRIDGE_INTERVAL_MIN_YOUDEN or a rate standard error above
                // BRIDGE_INTERVAL_MAX_RATE_SD is computed and reported; the basis then names a
                // design no record measured.
                measurement_outside_range = j < BRIDGE_INTERVAL_MIN_YOUDEN
                    || var_se.sqrt() > BRIDGE_INTERVAL_MAX_RATE_SD
                    || var_sp.sqrt() > BRIDGE_INTERVAL_MAX_RATE_SD;
                let (variance, label) = match support.direction {
                    MeasurementDirection::MeasuredToLatent => (
                        (se * se + value * value * var_se + (1.0 - value) * (1.0 - value) * var_sp)
                            / (j * j),
                        "measured_to_latent",
                    ),
                    MeasurementDirection::LatentToMeasured => (
                        j * j * se * se + x0 * x0 * var_se + (1.0 - x0) * (1.0 - x0) * var_sp,
                        "latent_to_measured",
                    ),
                };
                let sd = variance.sqrt();
                (
                    (value - z * sd).max(0.0),
                    (value + z * sd).min(1.0),
                    sd,
                    None,
                    "normal_delta_method_clipped",
                    label,
                    validation_units,
                )
            }
            _ => {
                return Err(bridge_interval_scope_refusal(
                    "the mapping has no interval construction".to_owned(),
                ));
            }
        };
    let (lo, hi) = if lower <= upper { (lower, upper) } else { (upper, lower) };
    let mapping = bridged.mapping;
    let basis = bridge_interval_basis(
        bridged,
        construction,
        direction,
        row_count,
        level,
        measurement_outside_range,
    );
    Ok(ConstructedBridgeInterval {
        interval: BridgedClaimInterval {
            lower: lo,
            upper: hi,
            level,
            source_value: x0,
            value,
            source_standard_error: se,
            standard_error,
            degrees_of_freedom,
            mapping,
            construction,
            supported_by: "coverage_record",
            coverage_record: String::new(),
            calibration_sha: String::new(),
            assumptions: BRIDGE_INTERVAL_ASSUMPTIONS,
            calibration: CalibrationSlotWire::not_measured("not_resolved"),
        },
        basis,
    })
}

/// Build the interval of `bridged` and report it with its calibration annotation.
///
/// The slot is resolved from the shipped coverage table
/// ([`antecedent_io_core::calibration::calibration_slot`]): `calibrated` when a current
/// attesting non-boundary record measured exactly this construction, otherwise the status that
/// names why not. Calibration never withholds the interval.
///
/// # Errors
/// As [`construct_bridged_claim_interval`].
#[allow(clippy::result_large_err, reason = "the refusal is the shared external refusal type")]
pub fn bridged_claim_interval(
    bridged: &BridgedClaim,
    source_standard_error: Option<f64>,
    level: f64,
) -> Result<BridgedClaimInterval, ExternalRefusal> {
    let ConstructedBridgeInterval { mut interval, basis } =
        construct_bridged_claim_interval(bridged, source_standard_error, level)?;
    if matches!(interval.mapping, MappingKind::Identity | MappingKind::Affine) {
        // An exact monotone map of the declared source interval estimates nothing: its
        // coverage is the source interval's by construction, so there is nothing to measure.
        interval.supported_by = "exact_transform_of_declared_source_interval";
        return Ok(interval);
    }
    let slot = capability_interval_slot("propagation_chain.scientific_bridge_interval", &basis);
    if let (CalibrationStatus::Calibrated, Some(id), Some(sha)) =
        (&slot.status, &slot.record_id, &slot.calibration_sha)
    {
        interval.coverage_record.clone_from(id);
        interval.calibration_sha.clone_from(sha);
    }
    if slot.status != CalibrationStatus::Calibrated {
        interval.supported_by = "uncalibrated_construction";
    }
    interval.calibration = slot;
    Ok(interval)
}

#[cfg(test)]
mod construction_standing {
    use std::sync::Arc;

    use antecedent_contract::bridge::{
        AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind,
        BridgeMapping, BridgeScope, BridgeSource, QuantityClass, ValueKind, derive_bridged_claim,
    };
    use antecedent_contract::{
        ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus, QuantityRole, ReasoningView,
        ScientificQuantity, SlotAvailability,
    };
    use antecedent_core::{ContractIdentities, SemanticDigest};
    use antecedent_io_core::contract_section::CalibrationStatus;

    use super::construct_bridged_claim_interval;

    fn digest(byte: u8) -> SemanticDigest {
        SemanticDigest::from_bytes([byte; 32])
    }

    fn quantity(variable: &str, units: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: variable.into(),
            variable_name: variable.into(),
            role: QuantityRole::Outcome,
            units: units.into(),
            population_id: "adults".into(),
            regime_id: "do(t=1)".into(),
            horizon: 0,
            functional_id: "average_effect".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }
    }

    fn affine() -> BridgedClaim {
        let contract = BridgeContract {
            kind: BridgeKind::SurrogateTerminalOutcome,
            source: BridgeEndpoint {
                quantity: quantity("trial:biomarker", "mmol_per_l"),
                class: QuantityClass::SurrogateEndpoint,
            },
            target: BridgeEndpoint {
                quantity: quantity("trial:survival", "log_hazard"),
                class: QuantityClass::TerminalOutcome,
            },
            source_value: ValueKind::Mean,
            target_value: ValueKind::Mean,
            evidence_scope: BridgeScope {
                population_id: "adults".into(),
                regime_id: "do(t=1)".into(),
            },
            mapping: BridgeMapping::Affine { intercept: 0.06, slope: 0.92 },
            assumptions: vec![BridgeAssumption {
                id: "validation".into(),
                kind: AssumptionKind::SurrogateValidation,
                statement: "the surrogate is validated at the trial level".into(),
                evidence: Some("meta-analysis:ckd-2024".into()),
            }],
            transport: None,
            mapping_uncertainty: None,
            source_dependence: None,
            estimand_bridge: None,
        };
        let claim = ClaimEnvelope::new(
            digest(1),
            ContractIdentities::new(
                digest(10),
                digest(11),
                Some(digest(12)),
                Some(digest(13)),
                digest(14),
                digest(15),
                digest(16),
            ),
            ClaimKind::Point,
            Some(0.8),
            Some(Arc::from("mmol_per_l")),
            ReasoningView::new(
                SlotAvailability::unavailable("fixture"),
                SlotAvailability::unavailable("fixture"),
                SlotAvailability::unavailable("fixture"),
                SlotAvailability::unavailable("fixture"),
            ),
            ClaimDomains::new(
                DomainStatus::Identified,
                DomainStatus::Supported,
                DomainStatus::Evaluated,
            ),
            Some(digest(77)),
            [Arc::<str>::from("prior:p0")],
        );
        let quantity = contract.source.quantity.clone();
        derive_bridged_claim(&contract, &BridgeSource { claim: &claim, quantity: &quantity })
            .expect("affine bridge")
    }

    use antecedent_contract::bridge::BridgedClaim;

    #[test]
    fn construct_stays_unmeasured_and_refuses_a_bad_error_or_level() {
        let bridged = affine();
        assert!(construct_bridged_claim_interval(&bridged, None, 0.95).is_err());
        assert!(construct_bridged_claim_interval(&bridged, Some(-0.05), 0.95).is_err());
        assert!(construct_bridged_claim_interval(&bridged, Some(f64::NAN), 0.95).is_err());
        assert!(construct_bridged_claim_interval(&bridged, Some(f64::INFINITY), 0.95).is_err());
        assert!(construct_bridged_claim_interval(&bridged, Some(0.05), 1.5).is_err());
        assert!(construct_bridged_claim_interval(&bridged, Some(0.05), f64::NAN).is_err());
        let built = construct_bridged_claim_interval(&bridged, Some(0.05), 0.95).expect("built");
        assert_eq!(built.interval.calibration.status, CalibrationStatus::NotMeasured);
        assert_eq!(built.interval.calibration.reason.as_deref(), Some("not_resolved"));
        assert_eq!(built.interval.standard_error.to_bits(), (0.92_f64.abs() * 0.05).to_bits());
        let scaled = construct_bridged_claim_interval(&bridged, Some(0.10), 0.95).expect("scaled");
        assert_eq!(scaled.interval.calibration.status, CalibrationStatus::NotMeasured);
        assert_eq!(scaled.interval.standard_error.to_bits(), (0.92_f64.abs() * 0.10).to_bits());
        assert_ne!(
            scaled.interval.standard_error.to_bits(),
            built.interval.standard_error.to_bits()
        );
    }
}
