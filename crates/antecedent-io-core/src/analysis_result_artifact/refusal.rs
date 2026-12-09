//! Coded refusals of a result artifact whose stored sections do not meet their claims.

use crate::IoError;

/// A refusal under `invalid_argument` that names its registered `detail`, then explains.
pub(super) fn refuse(detail: &str, message: &str) -> IoError {
    IoError::Refused {
        code: antecedent_core::reason_code!("invalid_argument"),
        message: format!("{detail}: {message}"),
    }
}
