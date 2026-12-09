//! Temporal node identity and dense unfolding indexes.
//!
//! Dense indexes are process-local and **must not** be serialized.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::ids::{Lag, VariableId};

/// Errors from temporal indexing.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum TemporalIndexError {
    /// The variable count or the horizon is zero.
    #[error("variable_count and horizon must be non-zero")]
    EmptyDimension,
    /// History plus horizon overflows the slice counter.
    #[error("history+horizon overflow")]
    WindowOverflow,
    /// The number of dense nodes overflows.
    #[error("dense index space overflow")]
    DenseSpaceOverflow,
    /// A node offset lies outside the unfolding window.
    #[error("temporal offset outside unfolding window")]
    OffsetOutsideWindow,
    /// A dense index does not fit in 32 bits.
    #[error("dense id exceeds u32")]
    DenseIdExceedsU32,
    /// A dense index is not a node of the indexer.
    #[error("dense id out of range")]
    DenseIdOutOfRange,
    /// A recovered offset does not fit in 32 bits.
    #[error("offset overflow")]
    OffsetOverflow,
    /// The unfolded node table does not fit the active workflow's memory limit.
    #[error("the unfolded node table needs {needed_bytes} bytes, over the memory limit")]
    MemoryLimit {
        /// Bytes the table of `variable_count * (history + horizon)` nodes needs.
        needed_bytes: u64,
    },
    /// Variable id outside the indexer.
    #[error("unknown variable id {}", id.raw())]
    UnknownVariable {
        /// Variable.
        id: VariableId,
    },
}

/// Stable unfolded temporal node identity (serializable).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct TemporalNodeKey {
    /// Variable.
    pub variable: VariableId,
    /// Offset relative to the analysis origin (may be negative for history).
    pub offset: i32,
}

impl TemporalNodeKey {
    /// Contemporaneous node at the origin.
    #[must_use]
    pub const fn contemporaneous(variable: VariableId) -> Self {
        Self { variable, offset: 0 }
    }

    /// Node at `t - lag` when lag is non-negative and fits in `i32`.
    #[must_use]
    pub fn lagged(variable: VariableId, lag: Lag) -> Option<Self> {
        let lag_i = i32::try_from(lag.raw()).ok()?;
        Some(Self { variable, offset: -lag_i })
    }
}

/// Finite unfolding indexer: time-major dense layout.
///
/// `dense_index = time_slice_index * variable_count + variable_index`
/// where `time_slice_index = offset + history`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TemporalIndexer {
    variable_count: u32,
    /// Number of historical slices before offset 0.
    history: u32,
    /// Number of forward slices including offset 0.
    horizon: u32,
    /// Cached `variable_count * (history + horizon)`.
    dense_len: usize,
    /// The node table of the window, held against the workflow's memory limit for as long as
    /// the indexer (and every clone of it) lives.
    table: NodeTableLease,
}

/// The lease of a window's node table. It takes no part in equality: two indexers over the same
/// window are equal whatever holds their memory.
#[derive(Clone, Default)]
struct NodeTableLease(Option<std::sync::Arc<crate::execution::AdmissionLease>>);

impl std::fmt::Debug for NodeTableLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() { "NodeTableLease(held)" } else { "NodeTableLease(none)" })
    }
}

impl PartialEq for NodeTableLease {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for NodeTableLease {}

/// Former fixed ceiling on the nodes of an unfolded window. The bound is now the width of the
/// dense node index (`u32`), and what a window costs is admitted by the memory limit of the
/// graphs built over it.
#[deprecated(
    since = "3.1.0",
    note = "an unfolded window is bounded by the u32 dense index and the context memory limit; removed in 4.0"
)]
pub const MAX_UNFOLDED_NODES: u32 = 1 << 24;

impl TemporalIndexer {
    /// Create an indexer.
    ///
    /// # Errors
    ///
    /// When counts are zero, products overflow, or the node table of the window exceeds the
    /// memory limit of the active workflow (outside a workflow nothing is charged).
    pub fn new(
        variable_count: u32,
        history: u32,
        horizon: u32,
    ) -> Result<Self, TemporalIndexError> {
        if variable_count == 0 || horizon == 0 {
            return Err(TemporalIndexError::EmptyDimension);
        }
        let slices = history.checked_add(horizon).ok_or(TemporalIndexError::WindowOverflow)?;
        let dense_u32 =
            variable_count.checked_mul(slices).ok_or(TemporalIndexError::DenseSpaceOverflow)?;
        // `DenseNodeId` is a `u32`, so the product above is the whole representation bound.
        let dense_len =
            usize::try_from(dense_u32).map_err(|_| TemporalIndexError::DenseSpaceOverflow)?;
        // Graphs built over the window hold one key per node; admit that table against the
        // workflow's memory limit instead of a fixed node count, and hold the lease for the
        // life of the indexer.
        let needed_bytes = (dense_len as u64).saturating_mul(size_of::<TemporalNodeKey>() as u64);
        let table = match crate::numerical_admission::acquire(needed_bytes) {
            Some(Ok(lease)) => NodeTableLease(Some(std::sync::Arc::new(lease))),
            Some(Err(_)) => return Err(TemporalIndexError::MemoryLimit { needed_bytes }),
            None => NodeTableLease(None),
        };
        Ok(Self { variable_count, history, horizon, dense_len, table })
    }

    /// Variable count.
    #[must_use]
    pub const fn variable_count(&self) -> u32 {
        self.variable_count
    }

    /// History depth.
    #[must_use]
    pub const fn history(&self) -> u32 {
        self.history
    }

    /// Horizon (including t=0).
    #[must_use]
    pub const fn horizon(&self) -> u32 {
        self.horizon
    }

    /// Total dense nodes.
    #[must_use]
    pub const fn dense_len(&self) -> usize {
        self.dense_len
    }

    /// Convert a stable key to a dense index.
    ///
    /// # Errors
    ///
    /// Out of range variable or offset.
    pub fn dense_id(&self, key: TemporalNodeKey) -> Result<u32, TemporalIndexError> {
        let v = key.variable.raw();
        if v >= self.variable_count {
            return Err(TemporalIndexError::UnknownVariable { id: key.variable });
        }
        let slice = i64::from(key.offset) + i64::from(self.history);
        if slice < 0 || slice >= i64::from(self.history) + i64::from(self.horizon) {
            return Err(TemporalIndexError::OffsetOutsideWindow);
        }
        let slice_u = u64::try_from(slice).map_err(|_| TemporalIndexError::OffsetOutsideWindow)?;
        let dense = slice_u * u64::from(self.variable_count) + u64::from(v);
        u32::try_from(dense).map_err(|_| TemporalIndexError::DenseIdExceedsU32)
    }

    /// Invert a dense index to a stable key.
    ///
    /// # Errors
    ///
    /// Out of range dense id.
    pub fn key_of(&self, dense: u32) -> Result<TemporalNodeKey, TemporalIndexError> {
        let dense_usize =
            usize::try_from(dense).map_err(|_| TemporalIndexError::DenseIdOutOfRange)?;
        if dense_usize >= self.dense_len() {
            return Err(TemporalIndexError::DenseIdOutOfRange);
        }
        let vc = self.variable_count;
        let slice = dense / vc;
        let var = dense % vc;
        let offset = i32::try_from(i64::from(slice) - i64::from(self.history))
            .map_err(|_| TemporalIndexError::OffsetOverflow)?;
        Ok(TemporalNodeKey { variable: VariableId::from_raw(var), offset })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_window_is_bounded_by_the_dense_index_width_only() {
        assert!(super::TemporalIndexer::new(1, 0, (1 << 24) + 1).is_ok());
        assert_eq!(
            super::TemporalIndexer::new(2, 0, u32::MAX).unwrap_err(),
            super::TemporalIndexError::DenseSpaceOverflow
        );
    }

    use super::*;

    #[test]
    fn a_window_over_the_workflow_memory_limit_is_refused() {
        let ctx = crate::ExecutionContext::for_tests(1).with_memory_limit(Some(1024));
        let refused =
            crate::numerical_admission::with_context(&ctx, || TemporalIndexer::new(1, 0, 1 << 20));
        assert!(matches!(refused, Err(TemporalIndexError::MemoryLimit { .. })));
        let admitted =
            crate::numerical_admission::with_context(&ctx, || TemporalIndexer::new(1, 0, 4));
        assert!(admitted.is_ok());
    }

    #[test]
    fn the_node_table_stays_leased_while_the_indexer_lives() {
        let ctx = crate::ExecutionContext::for_tests(1).with_memory_limit(Some(1024));
        crate::numerical_admission::with_context(&ctx, || {
            let first = TemporalIndexer::new(1, 0, 100).expect("800 bytes fit in 1024");
            // The first table is still held, so a second one of the same size does not fit.
            assert!(matches!(
                TemporalIndexer::new(1, 0, 100),
                Err(TemporalIndexError::MemoryLimit { .. })
            ));
            let clone = first.clone();
            assert_eq!(first, clone);
            drop(first);
            // A clone keeps the table leased.
            assert!(TemporalIndexer::new(1, 0, 100).is_err());
            drop(clone);
            assert!(TemporalIndexer::new(1, 0, 100).is_ok());
        });
    }

    #[test]
    fn time_major_dense_round_trip() {
        let idx = TemporalIndexer::new(3, 2, 4).unwrap();
        assert_eq!(idx.dense_len(), 18);
        let key = TemporalNodeKey { variable: VariableId::from_raw(1), offset: -1 };
        let dense = idx.dense_id(key).unwrap();
        assert_eq!(dense, 4);
        assert_eq!(idx.key_of(dense).unwrap(), key);
    }
}
