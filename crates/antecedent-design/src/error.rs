//! Design-crate errors.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use thiserror::Error;

/// Errors from experiment / measurement design evaluation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum DesignError {
    /// Worker admission could not fund this design evaluation.
    #[error("design resource refusal: {0}")]
    Resource(String),
    /// Empty candidate list.
    #[error("no candidate designs to rank")]
    EmptyCandidates,
    /// Empty graph / model posterior draws.
    #[error("empty posterior ensemble for design evaluation")]
    EmptyPosterior,
    /// Shape / length mismatch in inputs.
    #[error("design shape error: {0}")]
    Shape(String),
    /// Invalid configuration (budget, threshold, etc.).
    #[error("invalid design config: {0}")]
    Config(String),
    /// Numerical failure (singular Gram, non-finite score).
    #[error("design numerical failure: {0}")]
    Numerical(String),
    /// Probability / stats layer failure.
    #[error("probability error: {0}")]
    Prob(String),
    /// No action of a decision problem meets its chance threshold, so there is no
    /// decision to value.
    #[error("no admissible action: {0}")]
    NoAdmissibleAction(String),
    /// In-process utility / constraint callback failed.
    #[error("callback {name}: {message}")]
    Callback {
        /// Callback name (`utility` or a constraint name).
        name: String,
        /// Failure detail.
        message: String,
    },
    /// A foreign utility / constraint callback raised. The failure is structured data, so a
    /// host binding finds the exception it retained from the error chain; the text is the
    /// same as the [`Self::Callback`] it replaces.
    #[error("callback {name}: {failure}")]
    CallbackFailed {
        /// Callback name (`utility` or a constraint name).
        name: String,
        /// The structured failure.
        #[source]
        failure: antecedent_core::CallbackFailure,
    },
    /// The caller cancelled the evaluation. A partial ranking is not a result.
    #[error("design evaluation cancelled")]
    Cancelled,
}

/// Refuse a design workload whose logical operation count exceeds the work ceiling the
/// execution context (or, outside a workflow, the finite default) authorizes.
///
/// # Errors
///
/// [`DesignError::Resource`] when `work` exceeds `limit`.
pub(crate) fn charge_work(work: u128, limit: u64, what: &str) -> Result<(), DesignError> {
    if work > u128::from(limit) {
        return Err(DesignError::Resource(format!(
            "{what} needs about {work} logical operations, above the execution context's work \
             limit of {limit}"
        )));
    }
    Ok(())
}

/// The byte budget a reader may admit under `ctx`: its memory limit, or unbounded when the
/// context sets none (the input is already resident).
pub(crate) fn read_budget(ctx: &antecedent_core::ExecutionContext) -> usize {
    ctx.memory_limit_bytes()
        .map_or(usize::MAX, |limit| usize::try_from(limit).unwrap_or(usize::MAX))
}

/// How many `unit`-byte items `budget` admits, never fewer than `floor`.
pub(crate) fn budget_items(budget: usize, unit: usize, floor: usize) -> usize {
    (budget / unit.max(1)).max(floor)
}

/// Refuse a design allocation of `bytes` that exceeds the execution context's memory limit.
///
/// # Errors
///
/// [`DesignError::Resource`] when `bytes` exceeds the configured memory limit.
pub(crate) fn admit_bytes(
    bytes: u128,
    memory_limit: Option<u64>,
    what: &str,
) -> Result<(), DesignError> {
    if let Some(limit) = memory_limit
        && bytes > u128::from(limit)
    {
        return Err(DesignError::Resource(format!(
            "{what} needs about {bytes} bytes, above the execution context's memory limit of \
             {limit}"
        )));
    }
    Ok(())
}

/// Charge `work` operations and `bytes` of storage against the active workflow, or against the
/// finite default work limit when the call carries no workflow context. For validation paths
/// that run before an execution context is in hand.
///
/// # Errors
///
/// [`DesignError::Resource`] when `work` exceeds the active composition work limit or the
/// active workflow cannot admit `bytes`.
pub(crate) fn admit_ambient(work: u128, bytes: u64, what: &str) -> Result<(), DesignError> {
    charge_work(work, antecedent_core::numerical_admission::composition_work_limit(), what)?;
    if let Some(Err(error)) = antecedent_core::numerical_admission::acquire(bytes) {
        return Err(DesignError::Resource(format!("{what} cannot be admitted: {error}")));
    }
    Ok(())
}

#[cfg(test)]
#[allow(
    clippy::items_after_test_module,
    reason = "the conversion implementation remains beside the error definition"
)]
mod tests {
    use super::DesignError;
    use antecedent_core::CallbackFailure;

    #[test]
    fn a_callback_failure_round_trips_through_the_design_error() {
        let failure = CallbackFailure::new(Some(5), "utility failed: boom", None);
        let error =
            DesignError::CallbackFailed { name: "utility".into(), failure: failure.clone() };
        assert_eq!(error.to_string(), "callback utility: utility failed: boom");
        assert_eq!(CallbackFailure::in_chain(&error), Some(&failure));
        assert!(CallbackFailure::in_chain(&DesignError::Cancelled).is_none());
    }
}

impl<E> From<antecedent_core::execution::MapExecutionError<E>> for DesignError
where
    Self: From<E>,
{
    fn from(error: antecedent_core::execution::MapExecutionError<E>) -> Self {
        match error {
            antecedent_core::execution::MapExecutionError::Admission(error) => {
                if matches!(error, antecedent_core::execution::AdmissionError::Cancelled) {
                    Self::Cancelled
                } else {
                    Self::Resource(error.to_string())
                }
            }
            antecedent_core::execution::MapExecutionError::Work(error) => Self::from(error),
        }
    }
}
