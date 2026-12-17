//! Typed boundaries of two posteriors that have no same-target counterpart.
//!
//! * A trajectory survival contrast under a prescribed time-varying regime is estimated from
//!   supplied treatment probabilities and censoring weights. Resampling subjects with those
//!   weights attached gives an interval conditional on them
//!   ([`trajectory_survival_bootstrap`]); a credible interval for the survival under the
//!   regime needs a joint likelihood for the confounders, treatment, censoring and hazard,
//!   which the weights do not supply, so [`trajectory_hazard_credible_interval`] always
//!   refuses with `route_not_supported` and names that likelihood and the next attempt.
//! * The temporal response-curve posterior is a tempered generalized posterior. An ordinary
//!   posterior needs the innovation law of the series in the likelihood;
//!   [`require_ordinary_temporal_curve_posterior`] refuses the ordinary reading with
//!   `distribution_meaning_mismatch` and `temporal_curve.ordinary_posterior_not_supported` unless the
//!   caller attests independent innovations, and names the next attempt.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use antecedent_estimate::temporal_curve_posterior_meaning::{
    SerialErrorModel, TemporalCurvePosteriorMeaning, temporal_curve_posterior_meaning,
};
pub use antecedent_estimate::trajectory_survival::{
    TrajectoryBootstrapIntervals, TrajectoryRows, TrajectorySurvivalContrast,
};

use crate::analysis::supplied_identity::{Canonical, Declaration};
use crate::analysis::supplied_terminal::enter_family;
use crate::error::CausalError;
use crate::planner::lowered::ProgramCell;
use antecedent_estimate::EstimationError;

/// Trajectory rows, as the identity of a question: the shape, every per-period column and
/// the positivity floor.
struct RowsIdentity<'a, 'r>(&'a TrajectoryRows<'r>);

impl Canonical for RowsIdentity<'_, '_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        let rows = self.0;
        out.word(rows.subjects as u64).word(rows.periods as u64);
        rows.treatment.encode(out);
        rows.event.encode(out);
        rows.at_risk.encode(out);
        out.reals(rows.treatment_probability).reals(rows.censoring_weight);
        out.real(rows.minimum_probability);
    }
}

fn trajectory_question(
    tag: &str,
    rows: &TrajectoryRows<'_>,
    active: &[bool],
    control: &[bool],
    bootstrap: Option<(u32, u64)>,
) -> [u8; 32] {
    let mut declaration = Declaration::new(tag);
    declaration.field("rows", &RowsIdentity(rows));
    declaration.field("active", active).field("control", control);
    declaration.field("bootstrap", &bootstrap);
    declaration.finish()
}

fn data_error(message: &str) -> CausalError {
    CausalError::Estimate(EstimationError::data_msg(message.to_owned()))
}

/// Weighted product-limit survival and restricted-mean contrast of two regimes: a point.
///
/// # Errors
/// Invalid trajectories, identical regimes, an empty weighted risk set or a treatment
/// probability outside the declared positivity floor.
#[deprecated(since = "3.1.0", note = "use trajectory_survival_contrast_in; removed in 4.0")]
pub fn trajectory_survival_contrast(
    rows: &TrajectoryRows<'_>,
    active: &[bool],
    control: &[bool],
) -> Result<TrajectorySurvivalContrast, CausalError> {
    trajectory_survival_contrast_in(
        rows,
        active,
        control,
        &crate::analysis::supplied_terminal::ambient_context(),
    )
}

/// [`trajectory_survival_contrast`] under `ctx`: the publication and the contrast are scoped to
/// the program.
///
/// # Errors
/// As [`trajectory_survival_contrast`].
pub fn trajectory_survival_contrast_in(
    rows: &TrajectoryRows<'_>,
    active: &[bool],
    control: &[bool],
    ctx: &antecedent_core::ExecutionContext,
) -> Result<TrajectorySurvivalContrast, CausalError> {
    let (scoped, publication) = enter_family(
        ctx,
        ProgramCell::TrajectorySurvivalBootstrap,
        "posterior_boundaries::trajectory_survival_contrast",
        trajectory_question(
            "antecedent.estimate.trajectory_survival_contrast.v2",
            rows,
            active,
            control,
            None,
        ),
    )?;
    publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
        antecedent_estimate::trajectory_survival::trajectory_survival_contrast(
            rows, active, control,
        )
        .map_err(data_error)
    }))
}

/// Percentile subject-bootstrap intervals of the weighted product-limit contrast,
/// conditional on the supplied treatment probabilities and censoring weights.
///
/// # Errors
/// Every error of [`trajectory_survival_contrast`], fewer than 199 replicates, a working
/// set the execution pool cannot fund, cancellation, or more than a tenth of the
/// replicates lost to empty risk sets.
pub fn trajectory_survival_bootstrap(
    rows: &TrajectoryRows<'_>,
    active: &[bool],
    control: &[bool],
    replicates: u32,
    seed: u64,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<TrajectoryBootstrapIntervals, CausalError> {
    let (scoped, publication) = enter_family(
        ctx,
        ProgramCell::TrajectorySurvivalBootstrap,
        "posterior_boundaries::trajectory_survival_bootstrap",
        trajectory_question(
            "antecedent.estimate.trajectory_survival_bootstrap.v2",
            rows,
            active,
            control,
            Some((replicates, seed)),
        ),
    )?;
    let intervals = antecedent_estimate::trajectory_survival::trajectory_survival_bootstrap(
        rows, active, control, replicates, seed, &scoped,
    )
    .map_err(|message| match message {
        "trajectory bootstrap exceeds the execution pool" => {
            CausalError::Resource { message: message.into() }
        }
        "trajectory bootstrap was cancelled" => {
            CausalError::Cancelled { stage: crate::analysis::stage::STAGE_ESTIMATE_POINT }
        }
        other => data_error(other),
    })?;
    publication.returned_interval("percentile_bootstrap");
    Ok(intervals)
}

/// Credible interval of the trajectory survival contrast: always refused.
///
/// # Errors
/// Invalid trajectories as for [`trajectory_survival_contrast`]; otherwise always a
/// `route_not_supported` refusal (`trajectory_survival.credible_interval_not_supported`) naming
/// the missing joint likelihood and the next attempt.
pub fn trajectory_hazard_credible_interval(
    rows: &TrajectoryRows<'_>,
    active: &[bool],
    control: &[bool],
) -> Result<[f64; 2], CausalError> {
    let message =
        match antecedent_estimate::trajectory_survival::trajectory_hazard_credible_interval(
            rows, active, control,
        ) {
            Ok(interval) => return Ok(interval),
            Err(message) => message,
        };
    match antecedent_estimate::trajectory_survival::trajectory_survival_contrast(
        rows, active, control,
    ) {
        Err(invalid) => Err(data_error(invalid)),
        Ok(_) => Err(CausalError::Estimate(EstimationError::refused_detail(
            antecedent_core::reason_code!("route_not_supported"),
            "trajectory_survival.credible_interval_not_supported",
            message,
        ))),
    }
}

/// Require the ordinary-likelihood reading of a temporal response-curve posterior.
///
/// # Errors
/// A `distribution_meaning_mismatch` refusal with detail `temporal_curve.ordinary_posterior_not_supported`
/// when the innovation dependence is [`SerialErrorModel::Unmodeled`]; the message names the
/// missing likelihood and the next attempt.
pub fn require_ordinary_temporal_curve_posterior(
    serial: SerialErrorModel,
) -> Result<(), CausalError> {
    antecedent_estimate::temporal_curve_posterior_meaning::require_ordinary_temporal_curve_posterior(
        serial,
    )
    .map_err(CausalError::from)
}

#[cfg(test)]
mod question_tests {
    use super::*;

    #[test]
    fn trajectory_identity_preserves_subject_weight_associations() {
        let treatment = [true, true, false, false];
        let event = [true, false, true, false];
        let at_risk = [true; 4];
        let active = [true];
        let control = [false];
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        let cases: Vec<_> = (0..4).flat_map(|p| (0..4).map(move |w| (p, w))).collect();
        crate::identity_laws::injective(
            &cases,
            |case| *case,
            |&(p, w)| {
                let probability = [
                    if p & 1 == 0 { 0.5 } else { 0.25 },
                    if p & 2 == 0 { 0.5 } else { 0.25 },
                    0.5,
                    0.5,
                ];
                let censoring = [
                    if w & 1 == 0 { 1.0 } else { 2.0 },
                    if w & 2 == 0 { 1.0 } else { 2.0 },
                    1.0,
                    1.0,
                ];
                let rows = TrajectoryRows {
                    subjects: 4,
                    periods: 1,
                    treatment: &treatment,
                    event: &event,
                    at_risk: &at_risk,
                    treatment_probability: &probability,
                    censoring_weight: &censoring,
                    minimum_probability: 0.2,
                };
                let result =
                    trajectory_survival_contrast_in(&rows, &active, &control, &ctx).unwrap();
                let event_weight = censoring[0] / probability[0];
                let survivor_weight = censoring[1] / probability[1];
                let expected = 1.0 - event_weight / (event_weight + survivor_weight);
                assert!((result.active.survival - expected).abs() < 1e-12);
                assert!((result.control.survival - 0.5).abs() < 1e-12);
                Some(trajectory_question(
                    "antecedent.estimate.trajectory_survival_contrast.v2",
                    &rows,
                    &active,
                    &control,
                    None,
                ))
            },
        );
        let rows = TrajectoryRows {
            subjects: 4,
            periods: 1,
            treatment: &treatment[..3],
            event: &event,
            at_risk: &at_risk,
            treatment_probability: &[0.5; 4],
            censoring_weight: &[1.0; 4],
            minimum_probability: 0.2,
        };
        let error = trajectory_survival_contrast_in(&rows, &active, &control, &ctx).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("trajectory arrays must share one positive subject-period length")
        );
    }

    #[test]
    fn a_trajectory_question_binds_rows_regimes_and_bootstrap_settings() {
        let treatment = [true, false];
        let event = [false, true];
        let at_risk = [true, true];
        let probability = [0.5, 0.5];
        let weight = [1.0, 1.0];
        let rows = |floor: f64| TrajectoryRows {
            subjects: 1,
            periods: 2,
            treatment: &treatment,
            event: &event,
            at_risk: &at_risk,
            treatment_probability: &probability,
            censoring_weight: &weight,
            minimum_probability: floor,
        };
        let tag = "antecedent.estimate.trajectory_survival_bootstrap.v2";
        let question = |floor: f64, seed: u64, active: &[bool]| {
            trajectory_question(tag, &rows(floor), active, &[false, false], Some((199, seed)))
        };
        assert_eq!(question(0.1, 1, &[true, true]), question(0.1, 1, &[true, true]));
        assert_ne!(question(0.1, 1, &[true, true]), question(0.2, 1, &[true, true]));
        assert_ne!(question(0.1, 1, &[true, true]), question(0.1, 2, &[true, true]));
        assert_ne!(question(0.1, 1, &[true, true]), question(0.1, 1, &[true, false]));
    }
}
