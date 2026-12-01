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

use crate::analysis::supplied_terminal::{enter_family, rendered_question};
use crate::error::CausalError;
use crate::planner::lowered::ProgramCell;
use crate::support::unit::{SupportKey, UnitId, begin_publication};
use antecedent_estimate::EstimationError;

const TRAJECTORY_SURVIVAL_UNIT: UnitId = UnitId::new("estimate.trajectory_survival");

fn data_error(message: &str) -> CausalError {
    CausalError::Estimate(EstimationError::data_msg(message.to_owned()))
}

/// Weighted product-limit survival and restricted-mean contrast of two regimes: a point.
///
/// # Errors
/// Invalid trajectories, identical regimes, an empty weighted risk set or a treatment
/// probability outside the declared positivity floor.
pub fn trajectory_survival_contrast(
    rows: &TrajectoryRows<'_>,
    active: &[bool],
    control: &[bool],
) -> Result<TrajectorySurvivalContrast, CausalError> {
    let publication = begin_publication(
        None,
        &SupportKey::Unit(TRAJECTORY_SURVIVAL_UNIT),
        "posterior_boundaries::trajectory_survival_contrast",
    )?;
    publication.finish(
        antecedent_estimate::trajectory_survival::trajectory_survival_contrast(
            rows, active, control,
        )
        .map_err(data_error),
    )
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
    let (_, publication) = enter_family(
        ctx,
        ProgramCell::TrajectorySurvivalBootstrap,
        "posterior_boundaries::trajectory_survival_bootstrap",
        rendered_question(
            "antecedent.estimate.trajectory_survival_bootstrap.v1",
            &[&rows, &active, &control, &replicates, &seed],
        ),
    )?;
    let intervals = antecedent_estimate::trajectory_survival::trajectory_survival_bootstrap(
        rows, active, control, replicates, seed, ctx,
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
    publication.returned_interval(ProgramCell::TrajectorySurvivalBootstrap, "percentile_bootstrap");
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
