//! Incremental causal state.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod conjugate_block_refresh;
pub mod conjugate_refresh;
pub mod covariance_refresh;
pub mod disk_retention;
pub mod error;
pub mod event;
pub mod graph_score;
pub mod hierarchical_update;
pub mod invalidation;
pub mod mechanism_diag;
pub mod ols_refresh;
pub mod particle_filter;
pub mod refresh_contract;
pub mod retention;
pub mod reweighted_update;
pub mod state;
pub mod store;
pub mod suff_stats;
pub mod weighted_refresh;

pub use conjugate_block_refresh::ConjugateBlockRefresh;
pub use conjugate_refresh::{ConjugateOlsPosterior, ConjugateOlsPrior, ConjugateOlsSummary};
pub use covariance_refresh::{CovarianceRefresh, CovarianceRow, CovarianceSnapshot};
pub use disk_retention::{SpillHandle, SpillRegistry, SpillStats, Spillable};
pub use error::{StateError, UpdateRefusal};
pub use event::StateEvent;
pub use graph_score::{
    DEFAULT_LOCAL_SCORE_CACHE_BYTES, GraphScoreCacheKey, GraphScoreData, GraphScoreFamily,
    LocalScoreCache, ParentSetOp, full_graph_score,
};
pub use hierarchical_update::{
    GroupObservation, GroupPosterior, HierarchicalNormalSpec, HierarchicalNormalState,
    HierarchicalSummary,
};
pub use invalidation::{
    ChangedInput, InvalidationEntry, InvalidationLog, InvalidationReason, InvalidationTarget,
    PrunedHistory, TemporalDisposition, TemporalFactor, TemporalProduct,
};
pub use mechanism_diag::{
    RollingMechanismDiagnostics, evict_mechanism_diag, insert_mechanism_diag,
};
pub use ols_refresh::{OlsLedgerState, OlsRefresh, OlsSnapshot, RefreshOutcome, RefreshRow};
pub use particle_filter::{
    DEFAULT_PARTICLE_BYTE_BUDGET, LgssmParams, PARTICLE_BYTES, ParticleFilterState,
};
pub use refresh_contract::{RefreshChange, RefreshDisposition, RefreshRoute, route_contract};
pub use retention::RetentionPolicy;
pub use reweighted_update::{
    GaussianProposal, GlmFamily, GlmObservation, ReweightedGlmSpec, ReweightedGlmState,
    ReweightedSummary,
};
pub use state::{CausalState, ResultPublication, StateLimits};
pub use store::{
    CachedResult, ConstraintId, DataBatchRef, DataCatalog, DataVersion, GraphConstraintRecord,
    GraphEvidenceRecord, GraphEvidenceStore, InterventionRecord, ModelRecord, ModelStore,
    PublishedLineage, QueryRecord, QueryStore, ResultStore, SuffStatStore,
};
#[allow(deprecated, reason = "the retired cap stays exported until the next major version")]
pub use suff_stats::{
    LagIndexCacheEntry, LagIndexCacheKey, LinearOlsDelta, LinearOlsSuffStats, MAX_OLS_COLUMNS,
    MERGE_ABS_TOL, MERGE_REL_TOL, StreamingCovariance, merge_within_tolerance,
};
pub use weighted_refresh::{WeightedLedger, WeightedOlsRefresh, WeightedRow, WeightedSnapshot};
