//! Typed refusals of a nowcast and its reconciliation.
//!
//! Every refusal carries a registered reason code, a namespaced detail, the offending subject
//! and a remedy. The detail ids are re-exported from the generated registry, where each id is
//! spelled once.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ExternalRefusal;
use antecedent_model::compose::gaussian_linear::{AdmissionRefusal, DrawLawError};
use antecedent_model::error::ModelError;
use antecedent_model::reconcile::ReconcileError;
use antecedent_stats::result_law::ResultLawError;

use crate::IoError;
use crate::retained_artifact::RETAINED_ARTIFACT_REFUSAL;

/// The registered detail ids of the nowcast and reconciliation refusals.
pub mod details {
    /// The artifact bytes are not a well formed nowcast artifact.
    pub use antecedent_core::reason_details::nowcast::ARTIFACT_INVALID;
    /// The artifact does not bind to the retained identity, or its stored result is not the
    /// replay of its declaration.
    pub use antecedent_core::reason_details::nowcast::ARTIFACT_REFUSED;
    /// The run was cancelled before a law was formed.
    pub use antecedent_core::reason_details::nowcast::CANCELLED;
    /// A declared covariance is not positive semidefinite.
    pub use antecedent_core::reason_details::nowcast::COVARIANCE_NOT_PSD;
    /// A latent series, observed series or target name is declared twice.
    pub use antecedent_core::reason_details::nowcast::DUPLICATE_NAME;
    /// A declared parameter, loading, weight or count is malformed.
    pub use antecedent_core::reason_details::nowcast::PARAMETER_INVALID;
    /// The declared sizes exceed the context's work or memory limits.
    pub use antecedent_core::reason_details::nowcast::RESOURCE_LIMIT;
    /// An observed series or target names a latent series that was not declared.
    pub use antecedent_core::reason_details::nowcast::UNKNOWN_SERIES;
    /// The values of an observed series do not line up with its windows.
    pub use antecedent_core::reason_details::nowcast::VALUES_MISALIGNED;
    /// An aggregate window does not fit the clock under its edge policy.
    pub use antecedent_core::reason_details::nowcast::WINDOW_PAST_CLOCK;
    /// The declared error covariance is not positive definite.
    pub use antecedent_core::reason_details::reconciliation::COVARIANCE_NOT_PSD as RECONCILIATION_COVARIANCE_NOT_PSD;
    /// The base draws are not rows of one joint realization.
    pub use antecedent_core::reason_details::reconciliation::DRAWS_UNALIGNED;
    /// The structure is not coherent: rank deficient, not a projection, or the reconciled
    /// draws do not satisfy it.
    pub use antecedent_core::reason_details::reconciliation::INCOHERENT_STRUCTURE;
    /// The law does not declare an operation the reconciliation needs.
    pub use antecedent_core::reason_details::reconciliation::OPERATION_UNDECLARED;
    /// A coordinate of the law is not a row of the structure.
    pub use antecedent_core::reason_details::reconciliation::SERIES_MISMATCH;
    /// A series of the structure has no coordinate in the law.
    pub use antecedent_core::reason_details::reconciliation::UNKNOWN_SERIES as RECONCILIATION_UNKNOWN_SERIES;
}

/// The refusals of a nowcast or its reconciliation: each with a registered reason code, a
/// namespaced detail, the offending subject and a remedy.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NowcastRefusal {
    /// Every refusal, in the order they were found. Never empty.
    pub refusals: Vec<ExternalRefusal>,
}

impl NowcastRefusal {
    pub(super) fn of(
        code: &'static str,
        stage: &'static str,
        detail: &str,
        subject: impl Into<String>,
        remedy: &'static str,
    ) -> Self {
        Self {
            refusals: vec![
                ExternalRefusal::new(code, stage, detail)
                    .with_offending(subject.into())
                    .with_remedy(remedy),
            ],
        }
    }

    /// The code of the first refusal.
    #[must_use]
    pub fn code(&self) -> &'static str {
        self.refusals.first().map_or(antecedent_core::reason_code!("invalid_argument"), |r| r.code)
    }

    /// The namespaced detail of every refusal.
    #[must_use]
    pub fn details(&self) -> Vec<&str> {
        self.refusals.iter().map(|r| r.detail.as_str()).collect()
    }
}

impl std::fmt::Display for NowcastRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.refusals.first() {
            Some(first) => {
                write!(
                    f,
                    "{}{}: {}",
                    antecedent_core::reason_code::PREFIX,
                    first.code,
                    first.detail
                )?;
                if let Some(subject) = &first.offending {
                    write!(f, " ({subject})")?;
                }
                if self.refusals.len() > 1 {
                    write!(f, " and {} more", self.refusals.len() - 1)?;
                }
                Ok(())
            }
            None => f.write_str("nowcast refused"),
        }
    }
}

impl std::error::Error for NowcastRefusal {}

impl From<IoError> for NowcastRefusal {
    fn from(error: IoError) -> Self {
        from_io(&error)
    }
}

impl From<NowcastRefusal> for IoError {
    fn from(refusal: NowcastRefusal) -> Self {
        Self::Refused { code: refusal.code(), message: refusal.to_string() }
    }
}

/// A declaration refused for the reason `detail`.
pub(super) fn declared(
    code: &'static str,
    detail: &str,
    subject: impl Into<String>,
    remedy: &'static str,
) -> NowcastRefusal {
    NowcastRefusal::of(code, "declare", detail, subject, remedy)
}

/// A malformed parameter, count or weight.
pub(super) fn parameter(subject: impl Into<String>) -> NowcastRefusal {
    declared(
        antecedent_core::reason_code!("invalid_argument"),
        details::PARAMETER_INVALID,
        subject,
        "declare finite parameters of the stated shape",
    )
}

/// A name declared twice.
pub(super) fn duplicate(subject: impl Into<String>) -> NowcastRefusal {
    declared(
        antecedent_core::reason_code!("invalid_argument"),
        details::DUPLICATE_NAME,
        subject,
        "give every latent series, observed series and target its own name",
    )
}

/// A name that no latent series carries.
pub(super) fn unknown_series(subject: impl Into<String>) -> NowcastRefusal {
    declared(
        antecedent_core::reason_code!("unknown_variable"),
        details::UNKNOWN_SERIES,
        subject,
        "declare the latent series before observing or targeting it",
    )
}

/// A window that does not fit the clock.
pub(super) fn past_clock(subject: impl Into<String>) -> NowcastRefusal {
    declared(
        antecedent_core::reason_code!("invalid_argument"),
        details::WINDOW_PAST_CLOCK,
        subject,
        "lengthen the clock to cover the window, shorten the window, or allow an incomplete \
         trailing window for an observed series",
    )
}

/// Values that do not line up with their windows.
pub(super) fn misaligned(subject: impl Into<String>) -> NowcastRefusal {
    declared(
        antecedent_core::reason_code!("invalid_argument"),
        details::VALUES_MISALIGNED,
        subject,
        "give one value or an explicit missing value per window, and none for a window that \
         runs past the clock",
    )
}

/// The run stopped because the context was cancelled.
pub(super) fn cancelled() -> NowcastRefusal {
    NowcastRefusal::of(
        antecedent_core::reason_code!("cancelled_no_claim"),
        "execute",
        details::CANCELLED,
        "cancelled before a law was formed; this is not a verdict on the model",
        "run again with a context that is not cancelled",
    )
}

/// The declared sizes exceed what the context admits.
pub(super) fn resource(subject: impl Into<String>) -> NowcastRefusal {
    NowcastRefusal::of(
        antecedent_core::reason_code!("execution_resource_limit"),
        "execute",
        details::RESOURCE_LIMIT,
        subject,
        "raise the context's work or memory limit, or declare a smaller clock, model or draw \
         count",
    )
}

/// A refusal of the artifact container.
pub(super) fn artifact_invalid(subject: impl Into<String>) -> NowcastRefusal {
    NowcastRefusal::of(
        antecedent_core::reason_code!("invalid_argument"),
        "consume",
        details::ARTIFACT_INVALID,
        subject,
        "read an artifact written by the nowcast route",
    )
}

/// An artifact that does not bind to the expected identity or does not replay.
#[doc(hidden)]
pub fn artifact_refused(subject: impl Into<String>) -> NowcastRefusal {
    NowcastRefusal::of(
        antecedent_core::reason_code!("invalid_argument"),
        "consume",
        details::ARTIFACT_REFUSED,
        subject,
        "read the artifact the producer wrote, with the identity the consumer retained",
    )
}

/// The refusal for an error of the state-space or aggregate kernels.
pub(super) fn from_model(error: &ModelError) -> NowcastRefusal {
    let text = error.to_string();
    match error {
        ModelError::Cancelled => cancelled(),
        ModelError::WorkLimit { .. } | ModelError::ResourceLimit { .. } => resource(text),
        ModelError::CovarianceNotPositiveSemidefinite { .. } => declared(
            antecedent_core::reason_code!("invalid_argument"),
            details::COVARIANCE_NOT_PSD,
            text,
            "declare a symmetric positive semidefinite covariance",
        ),
        _ => parameter(text),
    }
}

/// The refusal for an error of the law kernels.
pub(super) fn from_law(error: &ResultLawError) -> NowcastRefusal {
    let text = error.to_string();
    match error {
        ResultLawError::Cancelled => cancelled(),
        ResultLawError::Admission { .. } => resource(text),
        ResultLawError::UndeclaredOperation { .. } => operation_undeclared(text),
        _ => parameter(text),
    }
}

/// The refusal for a law that does not declare an operation the reconciliation needs.
pub(super) fn operation_undeclared(subject: impl Into<String>) -> NowcastRefusal {
    NowcastRefusal::of(
        antecedent_core::reason_code!("uncertainty_representation_insufficient"),
        "reconcile",
        details::OPERATION_UNDECLARED,
        subject,
        "reconcile a law that declares sampling, or supply retained joint draws",
    )
}

/// The refusal for an error of the reconciliation kernel.
pub(super) fn from_reconcile(error: &ReconcileError) -> NowcastRefusal {
    let text = error.to_string();
    match error {
        ReconcileError::Admission(AdmissionRefusal::Cancelled) => cancelled(),
        ReconcileError::Admission(_) => resource(text),
        ReconcileError::Draws(DrawLawError::NotAligned) => reconciled(
            text,
            details::DRAWS_UNALIGNED,
            antecedent_core::reason_code!("joint_law_required"),
            "reconcile draws that share one alignment key",
        ),
        ReconcileError::Law(inner) => from_law(inner),
        ReconcileError::NotDraws { .. } => operation_undeclared(text),
        ReconcileError::Model(inner) => from_model(inner),
        ReconcileError::MissingSeries { .. } | ReconcileError::IncompleteRow { .. } => reconciled(
            text,
            details::RECONCILIATION_UNKNOWN_SERIES,
            antecedent_core::reason_code!("unknown_variable"),
            "declare a structure whose every row is a coordinate of the law",
        ),
        ReconcileError::DuplicateSeries { .. } => duplicate(text),
        ReconcileError::ZeroVarianceSeries { .. }
        | ReconcileError::InvalidVariance { .. }
        | ReconcileError::ErrorCovarianceSingular { .. } => reconciled(
            text,
            details::RECONCILIATION_COVARIANCE_NOT_PSD,
            antecedent_core::reason_code!("invalid_argument"),
            "declare a positive definite error covariance",
        ),
        _ => reconciled(
            text,
            details::INCOHERENT_STRUCTURE,
            antecedent_core::reason_code!("invalid_argument"),
            "declare a summing structure of full column rank over the bottom series",
        ),
    }
}

/// A refusal of the reconcile stage.
pub(super) fn reconciled(
    subject: impl Into<String>,
    detail: &str,
    code: &'static str,
    remedy: &'static str,
) -> NowcastRefusal {
    NowcastRefusal::of(code, "reconcile", detail, subject, remedy)
}

/// The refusal for an error of the artifact container or its admission.
pub(super) fn from_io(error: &IoError) -> NowcastRefusal {
    let text = error.to_string();
    match error {
        IoError::Admission(antecedent_core::execution::AdmissionError::Cancelled) => cancelled(),
        IoError::Admission(_) | IoError::StreamBudgetRefused { .. } => resource(text),
        IoError::Refused { message, .. } if message.contains(RETAINED_ARTIFACT_REFUSAL) => {
            NowcastRefusal::of(
                antecedent_core::reason_code!("external_binding_mismatch"),
                "consume",
                details::ARTIFACT_REFUSED,
                text,
                "read the artifact the consumer retained",
            )
        }
        _ => artifact_invalid(text),
    }
}
