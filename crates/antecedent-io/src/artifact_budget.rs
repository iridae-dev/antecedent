//! Computation and export budgets for artifacts whose fit does not depend on their size.
//!
//! A fit and the artifact that carries it are separate things: the fit runs on any number of
//! rows the caller's [`ExecutionContext`] can pay for, and the artifact is exported only when
//! its bytes fit the export budget. Each refusal names the quantity that exceeded its bound; the
//! in-memory fit is unaffected by an export refusal.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;

/// The shape the budgeted treatment artifacts (`categorical_treatment`, `vector_treatment`)
/// share: a fit sealed under the computation budget of an [`ExecutionContext`], exported under
/// a byte budget and consumed by recomputation within a replay budget.
///
/// An implementor supplies the budgeted operations; the unbudgeted `seal`, `to_bytes` and
/// `from_bytes` follow from them. `seal` runs with no memory limit, `to_bytes` applies no fixed
/// ceiling and `from_bytes` reads under the ambient memory ceiling (the active workflow's memory limit, or none outside
/// one), which [`Self::from_bytes_with`] replaces with the memory limit of its context.
pub trait BudgetedTreatmentArtifact: Sized {
    /// What is fitted and sealed.
    type Request;
    /// The identity a consumer retains independently of the artifact.
    type Identity;
    /// Why sealing, exporting or consuming was refused.
    type Error;

    /// Fit the request and seal the answer under the computation budget of `ctx`.
    ///
    /// # Errors
    /// The core fit's refusals, the format's bounds and the memory or cancellation refusals.
    fn seal_with(request: &Self::Request, ctx: &ExecutionContext) -> Result<Self, Self::Error>;

    /// Serialize when the whole artifact fits `export_budget` bytes; `None` applies no ceiling.
    ///
    /// # Errors
    /// An empty id, an encoding failure or an export budget exceeded.
    fn to_bytes_within(
        &self,
        artifact_id: &str,
        export_budget: Option<usize>,
    ) -> Result<Vec<u8>, Self::Error>;

    /// Consume an artifact by recomputation within the replay budget of `ctx`. The bytes are
    /// admitted against the memory limit of `ctx`, which sets the largest artifact this call
    /// reads.
    ///
    /// # Errors
    /// Corruption, another major version, a changed identity, a stored result that does not
    /// replay, or a memory or cancellation refusal.
    fn from_bytes_with(
        bytes: &[u8],
        expected: Option<&Self::Identity>,
        ctx: &ExecutionContext,
    ) -> Result<Self, Self::Error>;

    /// Consume an artifact by recomputation within the replay budget of `ctx`, reading at most
    /// `ceiling` bytes. The shared implementation of [`Self::from_bytes_with`], which passes the
    /// context's ceiling, and [`Self::from_bytes`], which passes the ambient ceiling.
    ///
    /// # Errors
    /// As [`Self::from_bytes_with`].
    fn from_bytes_ceiling(
        bytes: &[u8],
        expected: Option<&Self::Identity>,
        ctx: &ExecutionContext,
        ceiling: usize,
    ) -> Result<Self, Self::Error>;

    /// [`Self::seal_with`] with no memory limit.
    ///
    /// # Errors
    /// As [`Self::seal_with`].
    fn seal(request: &Self::Request) -> Result<Self, Self::Error> {
        Self::seal_with(request, &unbounded_context())
    }

    /// [`Self::to_bytes_within`] with no fixed ceiling.
    ///
    /// # Errors
    /// As [`Self::to_bytes_within`].
    fn to_bytes(&self, artifact_id: &str) -> Result<Vec<u8>, Self::Error> {
        self.to_bytes_within(artifact_id, None)
    }

    /// [`Self::from_bytes_with`] with no memory limit, reading at most the ambient memory ceiling.
    ///
    /// # Errors
    /// As [`Self::from_bytes_with`].
    fn from_bytes(bytes: &[u8], expected: Option<&Self::Identity>) -> Result<Self, Self::Error> {
        Self::from_bytes_ceiling(
            bytes,
            expected,
            &unbounded_context(),
            antecedent_io_core::artifact_admission::artifact_byte_ceiling_ambient(),
        )
    }
}

/// The refusal details one artifact reports, spelled out where the artifact is defined.
#[derive(Clone, Copy)]
pub(crate) struct BudgetDetails {
    /// Cancelled before the work started: the registered reason code and the detail.
    pub(crate) cancelled: (&'static str, &'static str),
    /// Planned working set over the memory limit.
    pub(crate) memory: &'static str,
    /// Artifact over the export budget.
    pub(crate) export: &'static str,
}

/// A typed refusal: the registered reason code, the detail identifier and the explanation.
pub(crate) type BudgetRefusal = (&'static str, &'static str, String);

/// The context the size-independent entry points run under: no memory limit, not cancelled.
pub(crate) fn unbounded_context() -> ExecutionContext {
    ExecutionContext::production(0, 1)
}

/// Bytes of `rows` rows of `words_per_row` eight-byte words plus `fixed_words` more, or `None`
/// when the product does not fit.
pub(crate) fn planned_bytes(rows: usize, words_per_row: usize, fixed_words: usize) -> Option<u64> {
    let words = rows.checked_mul(words_per_row)?.checked_add(fixed_words)?;
    u64::try_from(words).ok()?.checked_mul(8)
}

/// Refuse before any work when the context is cancelled or `planned` bytes exceed its hard
/// memory limit.
///
/// `planned` is a conservative planning estimate of the working set, not allocator accounting;
/// `None` (an overflowing estimate) exceeds every limit.
pub(crate) fn admit_computation(
    details: BudgetDetails,
    planned: Option<u64>,
    ctx: &ExecutionContext,
) -> Result<(), BudgetRefusal> {
    if ctx.cancellation.is_cancelled() {
        return Err((
            details.cancelled.0,
            details.cancelled.1,
            "cancelled before the work started".to_owned(),
        ));
    }
    let planned = planned.unwrap_or(u64::MAX);
    match ctx.memory_limit_bytes() {
        Some(limit) if planned > limit => Err((
            antecedent_core::reason_code!("route_not_supported"),
            details.memory,
            format!(
                "the work needs about {planned} bytes, over the {limit}-byte memory budget \
                 of the execution context"
            ),
        )),
        _ => Ok(()),
    }
}

/// Admit the bytes of an artifact read under `ctx`: the ceiling the reader applies where the
/// format's default ceiling would otherwise go (the context's memory limit), and the lease that
/// holds the bytes and their decoded form for the decode.
///
/// A refusal is `execution_resource_limit`; it maps into an artifact's error through its
/// conversion from [`crate::IoError`].
pub(crate) fn admit_artifact_read(
    ctx: &ExecutionContext,
    bytes: &[u8],
) -> Result<(usize, antecedent_io_core::artifact_admission::AdmittedArtifact), crate::IoError> {
    let lease =
        antecedent_io_core::artifact_admission::admit_artifact(ctx, bytes).map_err(|error| {
            crate::IoError::Refused {
                code: antecedent_core::reason_code!("execution_resource_limit"),
                message: error.to_string(),
            }
        })?;
    Ok((antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx), lease))
}

/// [`admit_artifact_read`] for an artifact that reports its refusals by detail: an artifact the
/// context's memory limit cannot hold is the artifact's memory-budget refusal, and a cancelled
/// context its cancelled one.
pub(crate) fn admit_artifact_read_budget(
    details: BudgetDetails,
    ctx: &ExecutionContext,
    bytes: &[u8],
) -> Result<(usize, antecedent_io_core::artifact_admission::AdmittedArtifact), BudgetRefusal> {
    if ctx.cancellation.is_cancelled() {
        return Err((
            details.cancelled.0,
            details.cancelled.1,
            "cancelled before the work started".to_owned(),
        ));
    }
    let lease =
        antecedent_io_core::artifact_admission::admit_artifact(ctx, bytes).map_err(|error| {
            (
                antecedent_core::reason_code!("route_not_supported"),
                details.memory,
                format!(
                    "the artifact does not fit the memory budget of the execution context: {error}"
                ),
            )
        })?;
    Ok((antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx), lease))
}

/// Acquire a byte-only lease after checking the context's configured hard limit.
/// Callers map the returned message into their own artifact error type.
pub(crate) fn admit_bytes(
    ctx: &ExecutionContext,
    bytes: u64,
) -> Result<antecedent_core::execution::AdmissionLease, String> {
    if ctx.memory_limit_bytes().is_some_and(|limit| bytes > limit) {
        return Err("configured memory limit".into());
    }
    ctx.acquire_admission(0, bytes).map_err(|error| error.to_string())
}

/// Admit the working set of a dense regression of `rows` rows on `columns` design columns: the
/// request's columns, the design built from them, the residuals and a few `columns`-square
/// matrices. A conservative planning estimate, not allocator accounting.
pub(crate) fn admit_regression(
    details: BudgetDetails,
    rows: usize,
    columns: usize,
    ctx: &ExecutionContext,
) -> Result<(), BudgetRefusal> {
    let per_row = columns.checked_mul(3).and_then(|words| words.checked_add(4));
    let fixed = columns.checked_mul(columns).and_then(|words| words.checked_mul(4));
    let planned =
        per_row.zip(fixed).and_then(|(per_row, fixed)| planned_bytes(rows, per_row, fixed));
    admit_computation(details, planned, ctx)
}

/// Refuse an export of `needed` bytes above `budget`.
pub(crate) fn admit_export(
    details: BudgetDetails,
    needed: usize,
    budget: Option<usize>,
) -> Result<(), BudgetRefusal> {
    if let Some(budget) = budget
        && needed > budget
    {
        return Err((
            antecedent_core::reason_code!("route_not_supported"),
            details.export,
            format!(
                "the artifact needs {needed} bytes, over the export budget of {budget} \
                 bytes; the fit is complete and stays in memory"
            ),
        ));
    }
    Ok(())
}

/// Overflow-safe sum of structural replay work units. These are conservative planning units,
/// not a wall-clock prediction. Every product and the sum must fit the consumer's allowance.
pub(crate) struct ReplayWork(Option<usize>);

impl ReplayWork {
    pub(crate) fn new() -> Self {
        Self(Some(0))
    }

    pub(crate) fn add(&mut self, factors: &[usize]) {
        self.0 = self.0.and_then(|total| {
            factors
                .iter()
                .try_fold(1usize, |v, &factor| v.checked_mul(factor))
                .and_then(|term| total.checked_add(term))
        });
    }

    #[cfg(test)]
    pub(crate) fn units(&self) -> Option<usize> {
        self.0
    }

    pub(crate) fn admit(&self, limit: usize) -> Result<(), ReplayWorkExceeded> {
        if self.0.is_some_and(|work| work <= limit) { Ok(()) } else { Err(ReplayWorkExceeded) }
    }
}

/// The replay work estimate overflowed or exceeded the caller's allowance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ReplayWorkExceeded;

#[cfg(test)]
mod admission_tests {
    use super::*;

    #[test]
    fn a_small_memory_limit_refuses_the_artifact_bytes() {
        let ctx = ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        assert!(admit_artifact_read(&ctx, &[0u8; 16]).is_ok());
        assert!(matches!(
            admit_artifact_read(&ctx, &[0u8; 4096]),
            Err(crate::IoError::Refused { code, .. })
                if code == antecedent_core::reason_code!("execution_resource_limit")
        ));
    }
}

#[cfg(test)]
mod replay_work_tests {
    use super::*;
    #[test]
    fn checked_work_boundary_and_overflow() {
        let mut work = ReplayWork::new();
        work.add(&[3, 4]);
        work.add(&[2, 5]);
        assert!(work.admit(22).is_ok());
        assert!(work.admit(21).is_err());
        work.add(&[usize::MAX, 2]);
        assert!(work.admit(usize::MAX).is_err());
    }
}
