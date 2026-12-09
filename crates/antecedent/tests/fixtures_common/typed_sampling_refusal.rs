// SPDX-License-Identifier: MIT OR Apache-2.0
//! Typed access to the sampling-design refusal of a study error, for tests that assert the
//! design, attempted rule and allowed rule rather than the message text.

use antecedent::CausalError;
use antecedent_core::{
    AllowedRule, AttemptedRule, DeclaredSamplingDesign, ResamplingRule, SamplingDesignError,
};
use antecedent_data::DataError;

/// The typed sampling-design refusal a study error carries, if it is one.
pub fn sampling_design_refusal(error: &CausalError) -> Option<SamplingDesignError> {
    match error.peeled() {
        CausalError::Data(DataError::SamplingDesign(refusal))
        | CausalError::Estimate(antecedent_estimate::EstimationError::Data(
            DataError::SamplingDesign(refusal),
        )) => Some(*refusal),
        _ => None,
    }
}

/// Assert the error refuses `attempted` resampling under `design` and names `allowed`.
pub fn assert_resampling_refused(
    error: &CausalError,
    design: DeclaredSamplingDesign,
    attempted: ResamplingRule,
    allowed: ResamplingRule,
) {
    let refusal = sampling_design_refusal(error)
        .unwrap_or_else(|| panic!("{design:?}: not a sampling-design refusal: {error:?}"));
    assert!(
        matches!(
            refusal,
            SamplingDesignError::FailedAttempt {
                design: refused_design,
                attempted: AttemptedRule::Resampling(refused_rule),
                allowed: AllowedRule::Resampling(allowed_rule),
            } if refused_design == design && refused_rule == attempted && allowed_rule == allowed
        ),
        "{design:?}: {refusal:?}"
    );
}
