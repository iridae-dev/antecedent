//! State-crate errors.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use thiserror::Error;

use crate::retention::RetentionRefusal;

/// Errors from incremental causal state.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StateError {
    /// Unknown registry id.
    #[error("unknown state id: {0}")]
    UnknownId(String),
    /// Shape / length mismatch.
    #[error("state shape error: {0}")]
    Shape(String),
    /// Cache budget refused an insert.
    #[error("cache budget exceeded (need {need} bytes, remaining {remaining})")]
    CacheBudget {
        /// Requested bytes.
        need: u64,
        /// Remaining budget.
        remaining: u64,
    },
    /// Numerical failure in sufficient statistics.
    #[error("state numerical failure: {0}")]
    Numerical(String),
    /// A fit whose likelihood is unbounded (zero residual scale or variance): no finite score
    /// exists, and a search should treat the candidate as unusable rather than abort.
    #[error("degenerate score: {0}")]
    DegenerateScore(String),
    /// A cache was asked to score data other than the data it was filled from.
    #[error("cache bound to different data: {0}")]
    StaleCache(String),
    /// Invalid event / configuration.
    #[error("invalid state event: {0}")]
    InvalidEvent(String),
    /// A publication named a state version other than the current one.
    #[error("invalid state event: stale commit: expected version {expected} but state is {actual}")]
    StaleCommit {
        /// Version the publication was made against.
        expected: u64,
        /// Version the state holds.
        actual: u64,
    },
    /// A publication republished the data snapshot recorded before the latest data event.
    #[error(
        "invalid state event: query {query} republishes the data snapshot recorded before the \
         latest data event; recompute on the current data before publishing"
    )]
    RepublishedBeforeDataEvent {
        /// Query whose result was republished.
        query: u64,
    },
    /// An incremental update broke a premise of the retained likelihood state.
    #[error("incremental update refused: {0}")]
    UpdateRefused(UpdateRefusal),
    /// A reduced retention mode was asked for an operation it no longer serves; the refusal
    /// names the mode and the operation.
    #[error(
        "invalid state event: {} cannot serve {}; reload the rows of this source and rebuild from \
         them",
        .0.mode(),
        .0.operation()
    )]
    RetentionRefused(RetentionRefusal),
}

/// The premise of a retained likelihood state that an incremental update broke.
///
/// The state is unchanged after each refusal; the next attempt is stated by the variant.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum UpdateRefusal {
    /// Observation identities the state already absorbed (or that repeat inside the batch).
    /// Each observation enters the likelihood once; offer only new observation identities.
    #[error(
        "{count} observation identities were already used by this state or repeat in the batch"
    )]
    ObservationsReused {
        /// How many identities repeat.
        count: usize,
    },
    /// The model assumptions, prior or specification differ from the retained state's. A
    /// different specification is a different posterior; refit from the full data.
    #[error("the specification differs from the one the retained state was built under")]
    SpecificationChanged,
    /// The evidence lineage differs from the retained state's. Observations of another
    /// lineage are not new observations of this evidence; refit under the new lineage.
    #[error("the evidence lineage differs from the one the retained state was built under")]
    LineageChanged,
    /// The new observations are malformed or empty.
    #[error("invalid new observations: {reason}")]
    InvalidObservations {
        /// What is wrong.
        reason: &'static str,
    },
    /// Reweighting the retained draws leaves too few effective draws to describe the
    /// posterior. The retained draws no longer cover it; refit from the full data.
    #[error(
        "the effective sample size {effective_milli}/1000 is below the required \
         {required_milli}/1000; refit from the full data"
    )]
    RequiresRefit {
        /// Effective sample size of the reweighted draws, in thousandths.
        effective_milli: u64,
        /// Required effective sample size, in thousandths.
        required_milli: u64,
    },
    /// The caller's cancellation token fired while the retained draws were being weighted.
    #[error("the update was cancelled before it finished")]
    Cancelled,
    /// A likelihood term is not finite at a retained draw: a new observation lies so far from
    /// the retained draws that its likelihood overflows. The retained draws cannot weight it;
    /// refit from the full data.
    #[error("a likelihood term is not finite at a retained draw; refit from the full data")]
    LikelihoodNotFinite,
    /// A hierarchical posterior needs observations in at least two groups; the state keeps a
    /// single group's statistics and the posterior is refused until a second group arrives.
    #[error("a hierarchical posterior needs at least two groups; the state holds {groups}")]
    TooFewGroups {
        /// Groups the state holds.
        groups: usize,
    },
}
