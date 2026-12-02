//! Responder-weighted intention-to-treat contrast of a randomized trial with missing outcomes.
//!
//! The contrast reweights each arm's responders by the inverse of their fitted probability of
//! being observed given the declared baseline covariates, so it speaks for every assigned
//! participant when outcomes are missing at random given arm and those covariates. This entry
//! publishes the randomized-missing-outcomes unit and is the one place the facade runs the
//! kernel, for the study route and for a direct call.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use antecedent_estimate::randomized_missing::ResponderWeightedItt;

use crate::error::CausalError;

/// Estimate the intention-to-treat contrast with responder weighting.
///
/// `outcome[i]` is read only where `observed[i]`; `covariates_colmajor` holds `ncov` complete
/// baseline columns of length `n` (no intercept).
///
/// # Errors
///
/// A release build refuses an unsupported unit. Misaligned inputs, an arm with no responders,
/// an observation model that is separated or has a responder below the positivity floor, a
/// singular observation-model information matrix, or a non-finite result.
pub fn responder_weighted_itt(
    outcome: &[f64],
    observed: &[bool],
    treated: &[bool],
    covariates_colmajor: &[f64],
    ncov: usize,
) -> Result<ResponderWeightedItt, CausalError> {
    let publication = crate::analysis::supplied_terminal::enter_family_unscoped(
        crate::planner::lowered::ProgramCell::RandomizedMissingOutcomesItt,
        "antecedent.randomized_missing.responder_weighted_itt",
        crate::analysis::supplied_terminal::rendered_question(
            "antecedent.randomized_missing.responder_weighted_itt.v1",
            &[&outcome, &observed, &treated, &covariates_colmajor, &ncov],
        ),
    )?;
    publication.finish(
        antecedent_estimate::randomized_missing::responder_weighted_itt(
            outcome,
            observed,
            treated,
            covariates_colmajor,
            ncov,
        )
        .map_err(CausalError::from),
    )
}
