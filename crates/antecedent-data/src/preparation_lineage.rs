//! Source and preparation identity retained with a prepared data table.
// SPDX-License-Identifier: MIT OR Apache-2.0
use std::sync::Arc;

/// The declared source snapshot and native preparation digest for a derived table.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparationLineage {
    /// Original source snapshot declaration.
    pub source_snapshot: Arc<str>,
    /// Digest of the checked preparation declaration and its source records.
    pub preparation_identity: Arc<str>,
    /// Bounded caller-attested, human-readable preparation declaration.
    pub declaration: Option<Arc<str>>,
}
