// SPDX-License-Identifier: MIT OR Apache-2.0
//! Typed access to the query validation fault of a study refusal, for tests that assert which
//! contract a declaration violated rather than the message text.

use antecedent::{CausalError, CompileCause};
use antecedent_core::QueryError;

/// The query validation fault a study refusal carries, when the query failed its own checks.
pub fn query_error(error: &CausalError) -> Option<&QueryError> {
    match error.peeled() {
        CausalError::Rejected(failure) => match failure.cause() {
            CompileCause::Query(query) => Some(query),
            _ => None,
        },
        _ => None,
    }
}
