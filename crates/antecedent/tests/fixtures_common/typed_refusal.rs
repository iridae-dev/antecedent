// SPDX-License-Identifier: MIT OR Apache-2.0
//! Typed access to the detail id of a study refusal, for tests that assert the refusal's
//! code and detail rather than its message text.

use antecedent::CausalError;

/// The registered detail id of a coded estimator refusal, when the error carries one.
pub fn detail_id(error: &CausalError) -> Option<String> {
    match error.peeled() {
        CausalError::Estimate(estimation) => {
            estimation.coded_refusal().and_then(|(_, message)| message.detail().map(str::to_owned))
        }
        _ => None,
    }
}
