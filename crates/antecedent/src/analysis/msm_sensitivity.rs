//! Marginal sensitivity model (MSM) bounds, tipping point and the sensitivity artifact.
//!
//! The facade routes and owns no scientific rule of its own:
//!
//! * [`msm_sensitivity`] runs the exact-input sharp bounds and tipping point of
//!   `antecedent-validate` ([`msm_ate_sensitivity`]);
//! * [`msm_sensitivity_artifact`] adapts the result into the composition-ready
//!   [`SensitivityArtifact`] that `sensitivity_decision` evaluates;
//! * [`msm_sensitivity_artifact_bytes`] exports that artifact through the bounded
//!   sectioned container.
//!
//! Every number is an assumption range or an identified value. The sampling interval is
//! withheld (`sampling interval: not reported`) and a requested sampling composition refuses
//! with `not_supported` / `msm_sensitivity.composition_not_supported`. Calibration is
//! `not_measured`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ScientificQuantity;
use antecedent_core::ExecutionContext;
use antecedent_io::IoError;
pub use antecedent_io::msm_sensitivity_adapter::{
    MSM_COORDINATE_ID, MSM_COORDINATE_SCALE, MSM_SOURCE_KIND, MsmOutcomeLaw, MsmPoint,
    MsmSensitivityError, MsmSensitivityResult, MsmSensitivitySpec, MsmStratum, MsmTipping,
    MsmTippingDirection,
};
pub use antecedent_io::sensitivity_artifact::{ActionUtility, SensitivityArtifact};
#[allow(deprecated)]
pub use antecedent_validate::msm_sensitivity::{
    MSM_ASSUMPTION_RANGE_CLAIM, MSM_FAMILY, MSM_INTERPRETATION, MSM_MAX_GRID_POINTS,
    MSM_MAX_LAMBDA, MSM_MAX_OUTCOME_ATOMS, MSM_MAX_STRATA, MSM_MAX_TOLERANCE, MSM_METHOD,
    MSM_MIN_TOLERANCE, MSM_NO_INTERVAL_METHOD, MSM_NORMALIZATION, MSM_PERTURBATION_SCALE,
    MSM_SAMPLING_STATEMENT, MSM_TARGET, MsmSensitivityUncertainty,
};

/// Marginal sensitivity model bounds of the stratified ATE over a `Lambda` grid, with
/// an optional tipping point against a declared threshold.
///
/// The strata (exact masses, propensities and outcome laws) are validated first;
/// nothing is sampled. Every grid point is the sharp assumption range at that
/// `Lambda`; the ranges nest, so the bounds widen with `Lambda`. A declared sampling
/// composition refuses.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
/// names. This forwards to [`antecedent_io::msm_sensitivity_adapter::msm_ate_sensitivity`].
///
/// # Errors
///
/// A typed `MsmSensitivityError` carrying its reason code and `msm_sensitivity.*`
/// detail: `composition_not_supported`, `lambda_below_one`, `lambda_range_empty`,
/// `positivity`, `stratum_mass`, `outcome_law`, `invalid_threshold`,
/// `invalid_tolerance` or `bounds_exceeded`.
#[deprecated(
    since = "3.1.0",
    note = "use PreparedStudy::sensitivity_range with SensitivityRangeRequest::MarginalSensitivity on a two-level average-effect study: it builds the empirical strata of the study's adjustment set (mass, propensity and each arm's outcome law, as Python msm_sensitivity.from_analysis does) and calls msm_ate_sensitivity"
)]
pub fn msm_ate_sensitivity(
    strata: &[antecedent_validate::MsmStratum],
    spec: &antecedent_validate::MsmSensitivitySpec,
) -> Result<antecedent_validate::MsmSensitivityResult, antecedent_validate::MsmSensitivityError> {
    antecedent_io::msm_sensitivity_adapter::msm_ate_sensitivity(strata, spec)
}

/// Sharp ATE bounds of the stratified MSM at one `Lambda`.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
/// names. This forwards to [`antecedent_io::msm_sensitivity_adapter::msm_ate_bounds_at`].
///
/// # Errors
///
/// A typed `MsmSensitivityError`: `Lambda` below one or not finite
/// (`msm_sensitivity.lambda_below_one`), a propensity outside `(0, 1)`
/// (`msm_sensitivity.positivity`), malformed masses or outcome laws, or exceeded bounds.
#[deprecated(
    since = "3.1.0",
    note = "use PreparedStudy::sensitivity_range with SensitivityRangeRequest::MarginalSensitivity; every grid point of its result is msm_ate_bounds_at at that Lambda on the study's empirical strata"
)]
pub fn msm_ate_bounds_at(
    strata: &[antecedent_validate::MsmStratum],
    lambda: f64,
) -> Result<antecedent_validate::MsmPoint, antecedent_validate::MsmSensitivityError> {
    antecedent_io::msm_sensitivity_adapter::msm_ate_bounds_at(strata, lambda)
}

/// The same sharp bounds, published as `design_based.msm_bounds_estimate`.
///
/// # Errors
///
/// The support refusal of that unit, or any refusal of [`msm_ate_bounds_at`].
#[allow(deprecated, reason = "the published bounds are msm_ate_bounds_at")]
pub fn published_msm_ate_bounds(
    strata: &[antecedent_validate::MsmStratum],
    lambda: f64,
    ctx: &ExecutionContext,
) -> Result<antecedent_validate::MsmPoint, antecedent_validate::MsmSensitivityError> {
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family_dispatch(
        ctx,
        crate::planner::lowered::ProgramCell::MsmBoundsEstimate,
        "msm_ate_bounds_at",
        bounds_question(strata, lambda),
    )
    .map_err(|error| antecedent_validate::MsmSensitivityError {
        code: error.code(),
        detail: error.detail,
        message: error.to_string(),
    })?;
    publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
        msm_ate_bounds_at(strata, lambda)
    }))
}

/// Sharp ATE bounds of the stratified marginal sensitivity model over a `Lambda` grid with an
/// optional tipping point.
///
/// # Errors
///
/// The typed [`MsmSensitivityError`] of the contract (`composition_not_supported`,
/// `lambda_below_one`, `lambda_range_empty`, `positivity`, `stratum_mass`, `outcome_law`,
/// `invalid_threshold`, `invalid_tolerance`, `bounds_exceeded`).
pub fn msm_sensitivity(
    strata: &[MsmStratum],
    spec: &MsmSensitivitySpec,
    ctx: &ExecutionContext,
) -> Result<MsmSensitivityResult, MsmSensitivityError> {
    if ctx.cancellation.is_cancelled() {
        return Err(MsmSensitivityError {
            code: "execution_cancelled",
            detail: antecedent_core::reason_details::msm_sensitivity::CANCELLED,
            message: "the execution context is cancelled".to_owned(),
        });
    }
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family_dispatch(
        ctx,
        crate::planner::lowered::ProgramCell::MsmBoundsEstimate,
        "msm_sensitivity",
        grid_question(strata, spec),
    )
    .map_err(|error| MsmSensitivityError {
        code: error.code(),
        detail: error.detail,
        message: error.to_string(),
    })?;
    publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
        antecedent_validate::msm_ate_sensitivity(strata, spec)
    }))
}

fn bounds_question(strata: &[MsmStratum], lambda: f64) -> [u8; 32] {
    let mut declaration = crate::analysis::supplied_identity::Declaration::new(
        "antecedent.msm_sensitivity.bounds.v2",
    );
    declaration.field("strata", strata).field("lambda", &lambda);
    declaration.finish()
}

fn grid_question(strata: &[MsmStratum], spec: &MsmSensitivitySpec) -> [u8; 32] {
    let mut declaration =
        crate::analysis::supplied_identity::Declaration::new("antecedent.msm_sensitivity.grid.v2");
    declaration
        .field("strata", strata)
        .field("spec", &crate::analysis::supplied_identity::Digest(spec_identity(spec)));
    declaration.finish()
}

#[allow(clippy::needless_pass_by_value, reason = "used as an owned error conversion callback")]
fn unsupported(error: antecedent_core::NotSupported) -> MsmSensitivityError {
    MsmSensitivityError { code: error.code(), detail: error.detail, message: error.to_string() }
}

/// Bind one exact sensitivity coordinate and its stratum laws.
///
/// # Errors
/// Returns a compiler refusal if this program cannot be admitted.
pub fn prepare_msm_ate_bounds(
    strata: Vec<MsmStratum>,
    lambda: f64,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<MsmPoint, MsmSensitivityError>, crate::CausalError> {
    super::PreparedCalculation::bind(
        ctx,
        crate::planner::lowered::ProgramCell::MsmBoundsEstimate,
        "msm_ate_bounds_at",
        bounds_question(&strata, lambda),
        unsupported,
        move |_| antecedent_io::msm_sensitivity_adapter::msm_ate_bounds_at(&strata, lambda),
    )
}

/// Bind a declared grid, strata and tipping-point request without evaluating bounds.
///
/// # Errors
/// Returns a compiler refusal if this program cannot be admitted.
pub fn prepare_msm_sensitivity(
    strata: Vec<MsmStratum>,
    spec: MsmSensitivitySpec,
    ctx: &ExecutionContext,
) -> Result<super::PreparedCalculation<MsmSensitivityResult, MsmSensitivityError>, crate::CausalError>
{
    super::PreparedCalculation::bind(
        ctx,
        crate::planner::lowered::ProgramCell::MsmBoundsEstimate,
        "msm_sensitivity",
        grid_question(&strata, &spec),
        unsupported,
        move |scoped| {
            if scoped.cancellation.is_cancelled() {
                return Err(MsmSensitivityError {
                    code: "execution_cancelled",
                    detail: antecedent_core::reason_details::msm_sensitivity::CANCELLED,
                    message: "the execution context is cancelled".to_owned(),
                });
            }
            antecedent_validate::msm_ate_sensitivity(&strata, &spec)
        },
    )
}

/// The sensitivity artifact of a result.
///
/// `effect` is the scientific coordinate of the ATE, `point_quantities` are optional
/// assumption-dependent point quantities (one value per grid point) and `actions` the compared
/// actions' utilities.
///
/// # Errors
///
/// Any refusal of the adapter (`invalid_surface`, `wrong_contract`).
pub fn msm_sensitivity_artifact(
    result: &MsmSensitivityResult,
    effect: &ScientificQuantity,
    point_quantities: &[(ScientificQuantity, Vec<f64>)],
    actions: Vec<ActionUtility>,
    causal_contract_id: &str,
) -> Result<SensitivityArtifact, IoError> {
    antecedent_io::msm_sensitivity_adapter::msm_sensitivity_artifact(
        result,
        effect,
        point_quantities,
        actions,
        causal_contract_id,
    )
}

/// The artifact of a result, serialized through the bounded sectioned container.
///
/// # Errors
///
/// Any adapter refusal, or a serialization failure.
pub fn msm_sensitivity_artifact_bytes(
    result: &MsmSensitivityResult,
    effect: &ScientificQuantity,
    point_quantities: &[(ScientificQuantity, Vec<f64>)],
    actions: Vec<ActionUtility>,
    causal_contract_id: &str,
    artifact_id: &str,
) -> Result<Vec<u8>, IoError> {
    msm_sensitivity_artifact(result, effect, point_quantities, actions, causal_contract_id)?
        .to_bytes(artifact_id)
}

impl crate::analysis::supplied_identity::Canonical for MsmStratum {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        out.real(self.mass).real(self.propensity);
        for law in [&self.treated, &self.control] {
            out.reals(&law.values).reals(&law.probabilities);
        }
    }
}

/// Identity of the settings of an MSM analysis, each field by its exact value.
fn spec_identity(spec: &MsmSensitivitySpec) -> [u8; 32] {
    let mut writer = antecedent_core::CanonicalWriter::new("antecedent.msm_sensitivity.spec.v1");
    writer.real(spec.lambda_max).word(spec.grid_points as u64);
    match spec.decision_threshold {
        Some(threshold) => {
            writer.word(1).real(threshold);
        }
        None => {
            writer.word(0);
        }
    }
    writer.real(spec.tolerance);
    match &spec.sampling_composition {
        Some(composition) => {
            writer.word(1).text(composition);
        }
        None => {
            writer.word(0);
        }
    }
    writer.finish()
}

#[cfg(test)]
mod identity_tests {
    use super::*;
    use antecedent_validate::MsmOutcomeLaw;

    fn stratum(propensity: f64) -> MsmStratum {
        let law = MsmOutcomeLaw { values: vec![0.0, 1.0], probabilities: vec![0.5, 0.5] };
        MsmStratum { mass: 1.0, propensity, treated: law.clone(), control: law }
    }

    fn identity(strata: &[MsmStratum], lambda_max: f64) -> [u8; 32] {
        let mut declaration =
            crate::analysis::supplied_identity::Declaration::new("antecedent.msm_test.v1");
        declaration.field("strata", strata);
        declaration.field(
            "spec",
            &crate::analysis::supplied_identity::Digest(spec_identity(&MsmSensitivitySpec::new(
                lambda_max,
            ))),
        );
        declaration.finish()
    }

    #[test]
    fn fa7_msm_law_roles() {
        let cases: Vec<_> = (0_u8..16).collect();
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&mask| {
                let mut s = stratum(0.4);
                for (i, law) in [&mut s.treated, &mut s.control].into_iter().enumerate() {
                    law.probabilities = vec![0.25, 0.75];
                    if mask & (1 << i) != 0 {
                        law.values.reverse();
                    }
                    if mask & (4 << i) != 0 {
                        law.probabilities.reverse();
                    }
                }
                Some(identity(&[s], 2.0))
            },
        );
    }

    #[test]
    fn the_identity_is_deterministic_and_follows_every_number() {
        let base = identity(&[stratum(0.4)], 2.0);
        assert_eq!(base, identity(&[stratum(0.4)], 2.0));
        assert_ne!(base, identity(&[stratum(0.45)], 2.0));
        assert_ne!(base, identity(&[stratum(0.4)], 3.0));
    }
}
