//! Adapter from a marginal sensitivity model result into the
//! [`SensitivityArtifact`].
//!
//! The assumption coordinate is `Lambda` (the odds-ratio bound, scale
//! `odds_ratio_bound`, declared range `[1, lambda_max]`); the one surface quantity is
//! the effect, with the sharp `[lower, upper]` ATE bounds at each grid `Lambda`. The
//! decision composition ([`SensitivityArtifact::decision_outcome`] here, and
//! `evaluate_sensitivity_decision` in `antecedent-design`) then classifies the actions
//! over the declared `Lambda` range as an invariant action, an assumption-dependent
//! switch or no robust action.
//!
//! The three uncertainty kinds stay apart: the surface is an assumption range, no
//! partial-identification bound is declared (the `Lambda = 1` value is a point
//! identification, available as the first grid point), and the sampling interval is
//! withheld exactly as the result declares it (`sampling interval: not reported`).
//! No sampling composition is expressible: a composed interval is refused by the
//! artifact (`composition_not_supported`).
//!
//! [`msm_sensitivity_artifact_from_bytes`] reads such an artifact back: the generic
//! recomputing consumer of [`SensitivityArtifact`] runs first (identities, numbers and
//! the decision outcome replay, under the `MAX_SENSITIVITY_*` caps or the caller's
//! [`SensitivityLimits`]), then the marginal sensitivity shape is required, so a
//! sensitivity artifact of another producer, or one resealed with another coordinate,
//! range, support or uncertainty statement, is refused with a typed error.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ScientificQuantity;
pub use antecedent_validate::{
    MsmOutcomeLaw, MsmPoint, MsmSensitivityError, MsmSensitivityResult, MsmSensitivitySpec,
    MsmStratum, MsmTipping, MsmTippingDirection, msm_ate_bounds_at, msm_ate_sensitivity,
};

use crate::error::IoError;
use crate::quantity_wire::ScientificQuantityWire;
use crate::sensitivity_artifact::{
    ActionUtility, AssumptionCoordinate, AssumptionRangeStatement, PointSupport,
    SENSITIVITY_INFERENCE_CLAIM, SamplingStatus, SensitivityArtifact, SensitivityIdentity,
    SensitivityLimits, SensitivityParts, SensitivityProvenance, SourceTipping, SurfaceQuantity,
    UncertaintyRelationship,
};

/// Producer kind recorded in the artifact's provenance.
pub const MSM_SOURCE_KIND: &str = crate::artifact_kinds::MARGINAL_SENSITIVITY_MODEL;
/// Coordinate identity of the perturbation.
pub const MSM_COORDINATE_ID: &str = "msm_lambda";
/// Coordinate scale of the perturbation.
pub const MSM_COORDINATE_SCALE: &str = "odds_ratio_bound";

/// `detail` is the full literal detail (`sensitivity_decision_composition.<slot>`), so the
/// refusal inventory can read each one.
fn refused(code: &'static str, detail: &str, text: &str) -> IoError {
    IoError::Refused { code, message: format!("{detail}: {text}") }
}

fn invalid_effect() -> IoError {
    refused(
        antecedent_core::reason_code!("invalid_argument"),
        antecedent_core::reason_details::sensitivity_decision_composition::INVALID_SURFACE,
        "a surface quantity coordinate is invalid",
    )
}

/// The effect surface (the two ATE bounds per grid `Lambda`) followed by the declared
/// point quantities (lower equal to upper, one value per grid point).
fn surfaces(
    result: &MsmSensitivityResult,
    effect: &ScientificQuantity,
    point_quantities: &[(ScientificQuantity, Vec<f64>)],
) -> Result<Vec<SurfaceQuantity>, IoError> {
    effect.validate().map_err(|_| invalid_effect())?;
    let mut quantities = vec![SurfaceQuantity {
        quantity: ScientificQuantityWire::from(effect),
        lower: result.grid.iter().map(|point| point.lower).collect(),
        upper: result.grid.iter().map(|point| point.upper).collect(),
    }];
    for (quantity, values) in point_quantities {
        quantity.validate().map_err(|_| invalid_effect())?;
        quantities.push(SurfaceQuantity {
            quantity: ScientificQuantityWire::from(quantity),
            lower: values.clone(),
            upper: values.clone(),
        });
    }
    Ok(quantities)
}

/// Build the sensitivity artifact of a marginal sensitivity result.
///
/// `effect` is the scientific coordinate of the ATE (its units are the utility units
/// the `actions` read). `point_quantities` are optional assumption-dependent point
/// quantities (for example a cost that depends on the assumed `Lambda`), each with one
/// value per result grid point. `actions` are the compared actions' utilities.
///
/// # Errors
///
/// A result that is not an assumption range, a grid that is empty or not inside
/// `[1, lambda_max]` (`invalid_surface`), an invalid effect coordinate, or any
/// [`SensitivityArtifact::new`] refusal (fewer than two actions or units that differ:
/// `wrong_contract`).
pub fn msm_sensitivity_artifact(
    result: &MsmSensitivityResult,
    effect: &ScientificQuantity,
    point_quantities: &[(ScientificQuantity, Vec<f64>)],
    actions: Vec<ActionUtility>,
    causal_contract_id: &str,
) -> Result<SensitivityArtifact, IoError> {
    if result.inference_claim != SENSITIVITY_INFERENCE_CLAIM {
        return Err(refused(
            antecedent_core::reason_code!("decision_contract_unsatisfied"),
            antecedent_core::reason_details::sensitivity_decision_composition::WRONG_CONTRACT,
            "only an assumption-range result can be adapted",
        ));
    }
    let quantities = surfaces(result, effect, point_quantities)?;
    let grid: Vec<f64> = result.grid.iter().map(|point| point.lambda).collect();
    let n = grid.len();
    SensitivityArtifact::new(SensitivityParts {
        coordinate: AssumptionCoordinate {
            id: MSM_COORDINATE_ID.into(),
            scale: MSM_COORDINATE_SCALE.into(),
            units: "dimensionless".into(),
            minimum: 1.0,
            maximum: result.lambda_max,
        },
        grid,
        support: vec![PointSupport::Supported; n],
        quantities,
        actions,
        uncertainty: UncertaintyRelationship {
            assumption_range: AssumptionRangeStatement {
                kind: "assumption_range".into(),
                interpretation: result.interpretation.into(),
            },
            identified_bound: None,
            sampling: SamplingStatus::Withheld {
                reason_code: result.uncertainty.reason_code.into(),
                detail: result.uncertainty.detail.into(),
            },
        },
        provenance: SensitivityProvenance {
            source_kind: MSM_SOURCE_KIND.into(),
            query_binding: format!(
                "{}:strata={}:lambda_max={}",
                result.family, result.strata, result.lambda_max
            ),
            provider_snapshot: "exact_population_inputs".into(),
            source_regime: effect.regime_id.clone(),
            method: result.method.into(),
            causal_contract_id: causal_contract_id.into(),
            decision_threshold: result.decision_threshold,
            source_tipping: result
                .tipping
                .iter()
                .map(|tipping| SourceTipping {
                    factor: MSM_COORDINATE_ID.into(),
                    status: tipping.status.name().into(),
                    lower: tipping.bracket.map(|b| b.lower),
                    upper: tipping.bracket.map(|b| b.upper),
                    analytic: None,
                })
                .collect(),
        },
    })
}

fn wrong_contract(text: &str) -> IoError {
    refused(
        antecedent_core::reason_code!("decision_contract_unsatisfied"),
        antecedent_core::reason_details::sensitivity_decision_composition::WRONG_CONTRACT,
        text,
    )
}

fn invalid_surface(text: &str) -> IoError {
    refused(
        antecedent_core::reason_code!("invalid_argument"),
        antecedent_core::reason_details::sensitivity_decision_composition::INVALID_SURFACE,
        text,
    )
}

/// Read a marginal sensitivity artifact written by [`msm_sensitivity_artifact`].
///
/// `expected` is the identity the consumer retained independently of the bytes, when it
/// has one. The artifact is consumed by recomputation under the default
/// `MAX_SENSITIVITY_*` caps ([`SensitivityArtifact::from_bytes`]) and must then have the
/// marginal sensitivity shape.
///
/// # Errors
///
/// Any refusal of [`SensitivityArtifact::from_bytes`] (corruption, an oversized artifact,
/// a changed identity or outcome); `wrong_contract` when another producer wrote it, or it
/// states an identified bound, a reported sampling interval or another assumption-range
/// kind; `invalid_surface` when its coordinate is not `Lambda` on `[1, lambda_max]`, a
/// grid point is not supported, or the effect's lower bound exceeds its upper bound.
pub fn msm_sensitivity_artifact_from_bytes(
    bytes: &[u8],
    expected: Option<&SensitivityIdentity>,
) -> Result<SensitivityArtifact, IoError> {
    msm_sensitivity_artifact_from_bytes_within(bytes, expected, &SensitivityLimits::default())
}

/// [`msm_sensitivity_artifact_from_bytes`] under the caller's intake caps.
///
/// # Errors
///
/// As [`msm_sensitivity_artifact_from_bytes`]; a cap of `limits` exceeded is refused.
pub fn msm_sensitivity_artifact_from_bytes_within(
    bytes: &[u8],
    expected: Option<&SensitivityIdentity>,
    limits: &SensitivityLimits,
) -> Result<SensitivityArtifact, IoError> {
    let artifact = SensitivityArtifact::from_bytes_within(bytes, expected, limits)?;
    check_msm_shape(artifact.parts())?;
    Ok(artifact)
}

/// [`msm_sensitivity_artifact_from_bytes`], admitting only the artifact the consumer retained:
/// the bytes bind to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are
/// read.
///
/// # Errors
///
/// As [`msm_sensitivity_artifact_from_bytes`], and `external_binding_mismatch` when the bytes
/// are not the retained artifact.
#[deprecated(since = "3.1.0", note = "no supported use; removed in 4.0")]
pub fn msm_sensitivity_artifact_from_bytes_expecting(
    bytes: &[u8],
    expected: Option<&SensitivityIdentity>,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
) -> Result<SensitivityArtifact, IoError> {
    antecedent_io_core::load_expecting(bytes, retained, |bytes| {
        msm_sensitivity_artifact_from_bytes(bytes, expected)
    })
}

/// [`msm_sensitivity_artifact_from_bytes_within`], admitting only the artifact the consumer
/// retained: the bytes bind to `retained` ([`antecedent_io_core::bind_retained_artifact`])
/// before they are read.
///
/// # Errors
///
/// As [`msm_sensitivity_artifact_from_bytes_within`], and `external_binding_mismatch` when the
/// bytes are not the retained artifact.
#[deprecated(since = "3.1.0", note = "no supported use; removed in 4.0")]
pub fn msm_sensitivity_artifact_from_bytes_within_expecting(
    bytes: &[u8],
    expected: Option<&SensitivityIdentity>,
    limits: &SensitivityLimits,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
) -> Result<SensitivityArtifact, IoError> {
    antecedent_io_core::load_expecting(bytes, retained, |bytes| {
        msm_sensitivity_artifact_from_bytes_within(bytes, expected, limits)
    })
}

fn check_msm_shape(parts: &SensitivityParts) -> Result<(), IoError> {
    if parts.provenance.source_kind != MSM_SOURCE_KIND {
        return Err(wrong_contract(
            "the artifact was not written from a marginal sensitivity result",
        ));
    }
    let coordinate = &parts.coordinate;
    if coordinate.id != MSM_COORDINATE_ID
        || coordinate.scale != MSM_COORDINATE_SCALE
        || coordinate.units != "dimensionless"
        || coordinate.minimum.to_bits() != 1.0_f64.to_bits()
        || !coordinate.maximum.is_finite()
        || coordinate.maximum < 1.0
    {
        return Err(invalid_surface(
            "the coordinate is not the odds-ratio bound on [1, lambda_max]",
        ));
    }
    if parts.support.iter().any(|support| *support != PointSupport::Supported) {
        return Err(invalid_surface(
            "every grid point of a marginal sensitivity surface is evaluated",
        ));
    }
    let Some(effect) = parts.quantities.first() else {
        return Err(invalid_surface("a marginal sensitivity surface carries the effect bounds"));
    };
    if effect.lower.iter().zip(&effect.upper).any(|(lower, upper)| lower > upper) {
        return Err(invalid_surface("an effect lower bound exceeds its upper bound"));
    }
    let uncertainty = &parts.uncertainty;
    if uncertainty.assumption_range.kind != "assumption_range"
        || uncertainty.identified_bound.is_some()
        || !matches!(uncertainty.sampling, SamplingStatus::Withheld { .. })
    {
        return Err(wrong_contract(
            "a marginal sensitivity result states an assumption range, no identified bound and \
             a withheld sampling interval",
        ));
    }
    if parts.provenance.source_tipping.iter().any(|tipping| tipping.factor != MSM_COORDINATE_ID) {
        return Err(wrong_contract("a tipping result names another coordinate"));
    }
    Ok(())
}
