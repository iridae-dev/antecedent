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

/// The identity of one responder-weighted contrast: every declared column and the covariate count.
fn itt_question(
    outcome: &[f64],
    observed: &[bool],
    treated: &[bool],
    covariates_colmajor: &[f64],
    ncov: usize,
) -> [u8; 32] {
    use crate::analysis::supplied_identity::Declaration;
    let mut d = Declaration::new("antecedent.randomized_missing.responder_weighted_itt.v2");
    d.field("outcome", outcome)
        .field("observed", observed)
        .field("treated", treated)
        .field("covariates", covariates_colmajor)
        .field("ncov", &ncov);
    d.finish()
}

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
#[deprecated(since = "3.1.0", note = "use responder_weighted_itt_in; removed in 4.0")]
pub fn responder_weighted_itt(
    outcome: &[f64],
    observed: &[bool],
    treated: &[bool],
    covariates_colmajor: &[f64],
    ncov: usize,
) -> Result<ResponderWeightedItt, CausalError> {
    responder_weighted_itt_in(
        outcome,
        observed,
        treated,
        covariates_colmajor,
        ncov,
        &crate::analysis::supplied_terminal::ambient_context(),
    )
}

/// [`responder_weighted_itt`] under `ctx`: the publication and the estimate are scoped to the
/// program.
///
/// # Errors
///
/// As [`responder_weighted_itt`].
pub fn responder_weighted_itt_in(
    outcome: &[f64],
    observed: &[bool],
    treated: &[bool],
    covariates_colmajor: &[f64],
    ncov: usize,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<ResponderWeightedItt, CausalError> {
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::RandomizedMissingOutcomesItt,
        "antecedent.randomized_missing.responder_weighted_itt",
        itt_question(outcome, observed, treated, covariates_colmajor, ncov),
    )?;
    publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
        antecedent_estimate::randomized_missing::responder_weighted_itt(
            outcome,
            observed,
            treated,
            covariates_colmajor,
            ncov,
        )
        .map_err(CausalError::from)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_itt_question_is_deterministic_and_binds_every_input() {
        let ask =
            |outcome: &[f64], observed: &[bool], treated: &[bool], covariates: &[f64], ncov| {
                itt_question(outcome, observed, treated, covariates, ncov)
            };
        let base = ask(&[1.0, 2.0], &[true, false], &[true, false], &[0.1, 0.2], 1);
        assert_eq!(base, ask(&[1.0, 2.0], &[true, false], &[true, false], &[0.1, 0.2], 1));
        assert_ne!(base, ask(&[1.0, 2.5], &[true, false], &[true, false], &[0.1, 0.2], 1));
        assert_ne!(base, ask(&[1.0, 2.0], &[true, true], &[true, false], &[0.1, 0.2], 1));
        assert_ne!(base, ask(&[1.0, 2.0], &[true, false], &[false, true], &[0.1, 0.2], 1));
        assert_ne!(base, ask(&[1.0, 2.0], &[true, false], &[true, false], &[0.1, 0.3], 1));
        assert_ne!(base, ask(&[1.0, 2.0], &[true, false], &[true, false], &[0.1, 0.2], 2));
    }
}
