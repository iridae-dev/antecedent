//! Retained conditional-independence statistics, keyed by the exact input coordinate.
//!
//! A statistic is reused only when the test, its settings, the random seed, the kernel
//! policy, the column indexes the test is handed and the *content* of every column it reads
//! are all identical. The key is the 256-bit digest of that complete input, so a lookup
//! cannot collide and no retained-input validation is needed: a changed value at an unchanged
//! shape, an equal label over different rows, or a permuted row order is a different key.
//!
//! The store is the single place a statistic is computed or served from. A hit is answered
//! with the bit pattern computed earlier and is never counted as executed work; a miss is
//! counted as attempted when it is handed to the test and as completed when the test
//! returns.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use antecedent_core::{CanonicalWriter, ExecutionContext};
use antecedent_stats::{
    CiBatchRequest, CiBatchResult, CiPreparationPlan, CiQuery, CiResult, CiWorkspace,
    ConditionalIndependenceTest, ConfidenceMethod, PreparedCiTest, SignificanceMethod, StatsError,
};

use super::identity::{Digest, SELECTIVE_IDENTITY_VERSION, column_digest};
use super::refusal::SelectiveDiscoveryError;

fn statistics_invalid(detail: &'static str, remedy: impl Into<String>) -> SelectiveDiscoveryError {
    SelectiveDiscoveryError::refused(
        antecedent_core::reason_code!("discovery_statistics_invalid"),
        detail,
        remedy,
    )
}

const COORDINATE_TAG: &str = "antecedent.selective_discovery.ci_coordinate.v1";
const RECEIPTS_TAG: &str = "antecedent.selective_discovery.receipts.v1";

/// Most statistics one store retains by default. This is a retention policy of a reuse
/// cache, not a size limit: beyond it a test still runs and is still counted, only its
/// result is not retained (and is reported in [`StoreCounters::not_retained`]). A caller sets
/// the capacity through [`SelectiveLimits::store_capacity`].
pub const DEFAULT_STORE_CAPACITY: usize = 4_000_000;
/// Receipts a portable state may carry unless a caller declares a bound through
/// [`SelectiveLimits::max_portable_receipts`]: no fixed count. A loaded state is bounded by the
/// container's byte ceiling, which the execution's memory limit sets.
const UNBOUNDED_RECEIPTS: usize = usize::MAX;

/// Caller-configurable bounds of the statistics a selective-discovery run retains and a
/// portable state carries. The default capacity is [`DEFAULT_STORE_CAPACITY`]; receipts have no
/// fixed bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SelectiveLimits {
    /// Most statistics one store retains; beyond it a test still runs and is counted, but
    /// its result is not retained.
    pub store_capacity: usize,
    /// Most receipts a portable state carries, exported or loaded.
    pub max_portable_receipts: usize,
}

impl SelectiveLimits {
    /// The documented defaults.
    pub const DEFAULT: Self =
        Self { store_capacity: DEFAULT_STORE_CAPACITY, max_portable_receipts: UNBOUNDED_RECEIPTS };
}

impl Default for SelectiveLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One retained statistic with the digest of the coordinate it was computed at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StatisticReceipt {
    /// Digest of the complete input coordinate.
    pub coordinate: Digest,
    /// Test statistic.
    pub statistic: f64,
    /// P-value (or posterior probability for the Bayesian tests).
    pub p_value: f64,
    /// Residual degrees of freedom.
    pub df: f64,
    /// Optional analytic interval for the statistic.
    pub interval: Option<(f64, f64)>,
}

impl StatisticReceipt {
    fn from_result(coordinate: Digest, result: CiResult) -> Self {
        Self {
            coordinate,
            statistic: result.statistic,
            p_value: result.p_value,
            df: result.df,
            interval: result.ci,
        }
    }

    fn to_result(self) -> CiResult {
        CiResult {
            statistic: self.statistic,
            p_value: self.p_value,
            df: self.df,
            ci: self.interval,
        }
    }

    /// Whether the receipt is a usable statistic: finite statistic, p-value in `[0, 1]`, no
    /// NaN degrees of freedom and finite interval endpoints.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.statistic.is_finite()
            && self.p_value.is_finite()
            && (0.0..=1.0).contains(&self.p_value)
            && !self.df.is_nan()
            && self.interval.is_none_or(|(lo, hi)| lo.is_finite() && hi.is_finite())
    }
}

/// Whether a miss computes the statistic or is a refusal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StoreMode {
    /// A miss runs the test and retains the result.
    Compute,
    /// A miss is probed to verify an untestable refusal. A successful probe is refused
    /// and never retained or consumed; replay may only consume retained statistics.
    ReplayOnly,
}

/// Counters of one store since creation (or since it was forked).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StoreCounters {
    /// Tests handed to the test implementation.
    pub attempted: u64,
    /// Tests the implementation returned a result for.
    pub completed: u64,
    /// Requests answered from a retained statistic.
    pub reused: u64,
    /// Completed results not retained because the store was at capacity.
    pub not_retained: u64,
}

#[derive(Debug, Default)]
struct StoreInner {
    entries: HashMap<Digest, CiResult>,
    consumed: HashSet<Digest>,
}

/// Retained statistics of one stage lineage.
#[derive(Debug)]
pub struct StatisticStore {
    inner: Mutex<StoreInner>,
    mode: StoreMode,
    capacity: usize,
    attempted: AtomicU64,
    completed: AtomicU64,
    reused: AtomicU64,
    not_retained: AtomicU64,
    replay_miss: AtomicBool,
}

impl StatisticStore {
    /// An empty store that computes on a miss.
    #[must_use]
    pub fn new() -> Self {
        Self::with_mode(StoreMode::Compute, DEFAULT_STORE_CAPACITY)
    }

    fn with_mode(mode: StoreMode, capacity: usize) -> Self {
        Self {
            inner: Mutex::new(StoreInner::default()),
            mode,
            capacity,
            attempted: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            reused: AtomicU64::new(0),
            not_retained: AtomicU64::new(0),
            replay_miss: AtomicBool::new(false),
        }
    }

    /// An empty store with an explicit capacity (tests and bounded callers).
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_mode(StoreMode::Compute, capacity)
    }

    /// A replay-only store holding exactly `receipts`.
    ///
    /// # Errors
    ///
    /// A receipt that is not a usable statistic, a repeated coordinate, or more receipts
    /// than the default, which is unbounded.
    pub fn replay_only(receipts: &[StatisticReceipt]) -> Result<Self, SelectiveDiscoveryError> {
        Self::replay_only_within(receipts, UNBOUNDED_RECEIPTS)
    }

    /// [`Self::replay_only`] under the caller's receipt bound instead of
    /// the default, which is unbounded.
    ///
    /// # Errors
    ///
    /// As [`Self::replay_only`], with `max_receipts` as the bound.
    pub fn replay_only_within(
        receipts: &[StatisticReceipt],
        max_receipts: usize,
    ) -> Result<Self, SelectiveDiscoveryError> {
        let store = Self::with_mode(StoreMode::ReplayOnly, receipts.len().max(1));
        store.load(receipts, max_receipts)?;
        Ok(store)
    }

    /// A computing store seeded with `receipts` (a resume that may continue to compute).
    ///
    /// # Errors
    ///
    /// As [`Self::replay_only`].
    pub fn seeded(receipts: &[StatisticReceipt]) -> Result<Self, SelectiveDiscoveryError> {
        Self::seeded_within(receipts, &SelectiveLimits::DEFAULT)
    }

    /// [`Self::seeded`] under the caller's bounds instead of [`DEFAULT_STORE_CAPACITY`] and
    /// the default, which is unbounded.
    ///
    /// # Errors
    ///
    /// As [`Self::replay_only`], with `limits.max_portable_receipts` as the bound.
    pub fn seeded_within(
        receipts: &[StatisticReceipt],
        limits: &SelectiveLimits,
    ) -> Result<Self, SelectiveDiscoveryError> {
        let store = Self::with_capacity(limits.store_capacity);
        store.load(receipts, limits.max_portable_receipts)?;
        Ok(store)
    }

    fn load(
        &self,
        receipts: &[StatisticReceipt],
        max_receipts: usize,
    ) -> Result<(), SelectiveDiscoveryError> {
        if receipts.len() > max_receipts {
            return Err(statistics_invalid(
                antecedent_core::reason_details::selective_discovery::RECEIPT_LIMIT,
                format!("a portable state carries at most {max_receipts} receipts"),
            ));
        }
        let mut inner = self.lock();
        for receipt in receipts {
            if !receipt.is_valid() {
                return Err(statistics_invalid(
                    antecedent_core::reason_details::selective_discovery::RECEIPT_INVALID,
                    "a retained statistic is not finite or its p-value is outside [0, 1]; \
                     recompute it from the raw data",
                ));
            }
            if inner.entries.insert(receipt.coordinate, receipt.to_result()).is_some() {
                return Err(statistics_invalid(
                    antecedent_core::reason_details::selective_discovery::RECEIPT_REPEATED,
                    "one input coordinate carries two receipts; the state is not a record of \
                     one run",
                ));
            }
        }
        Ok(())
    }

    /// A copy holding the same statistics with zeroed counters and the same mode.
    ///
    /// Candidate runs execute on a fork so that a failed or cancelled update leaves the live
    /// store untouched.
    #[must_use]
    pub fn fork(&self) -> Self {
        let entries = self.lock().entries.clone();
        let fork = Self::with_mode(self.mode, self.capacity);
        fork.lock().entries = entries;
        fork
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, StoreInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Statistics currently retained.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock().entries.len()
    }

    /// Whether nothing is retained.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The mode.
    #[must_use]
    pub const fn mode(&self) -> StoreMode {
        self.mode
    }

    /// Whether a replay-only run asked for a statistic that was not retained.
    #[must_use]
    pub fn replay_missed(&self) -> bool {
        self.replay_miss.load(Ordering::SeqCst)
    }

    /// Counters since creation.
    #[must_use]
    pub fn counters(&self) -> StoreCounters {
        StoreCounters {
            attempted: self.attempted.load(Ordering::SeqCst),
            completed: self.completed.load(Ordering::SeqCst),
            reused: self.reused.load(Ordering::SeqCst),
            not_retained: self.not_retained.load(Ordering::SeqCst),
        }
    }

    /// Every retained statistic, ascending by coordinate.
    #[must_use]
    pub fn receipts(&self) -> Vec<StatisticReceipt> {
        let mut out: Vec<StatisticReceipt> = self
            .lock()
            .entries
            .iter()
            .map(|(coordinate, result)| StatisticReceipt::from_result(*coordinate, *result))
            .collect();
        out.sort_unstable_by_key(|a| a.coordinate);
        out
    }

    /// Identity of a receipt list (order as given; pass [`Self::receipts`] output).
    #[must_use]
    pub fn receipts_identity(receipts: &[StatisticReceipt]) -> Digest {
        let mut writer = CanonicalWriter::new(RECEIPTS_TAG);
        writer.word(SELECTIVE_IDENTITY_VERSION);
        writer.ordered_items(receipts, |w, receipt| {
            w.bytes(&receipt.coordinate)
                .real(receipt.statistic)
                .real(receipt.p_value)
                .real(receipt.df);
            match receipt.interval {
                Some((lo, hi)) => w.word(1).real(lo).real(hi),
                None => w.word(0),
            };
        });
        writer.finish()
    }

    /// Receipts actually read by this replay, in canonical order.
    pub(crate) fn consumed_receipts(&self) -> Vec<StatisticReceipt> {
        let inner = self.lock();
        let mut receipts: Vec<_> = inner
            .consumed
            .iter()
            .filter_map(|key| {
                inner.entries.get(key).map(|result| StatisticReceipt::from_result(*key, *result))
            })
            .collect();
        receipts.sort_unstable_by_key(|a| a.coordinate);
        receipts
    }

    fn lookup(&self, keys: &[Digest]) -> Vec<Option<CiResult>> {
        let mut inner = self.lock();
        keys.iter()
            .map(|key| {
                let result = inner.entries.get(key).copied();
                if self.mode == StoreMode::ReplayOnly && result.is_some() {
                    inner.consumed.insert(*key);
                }
                result
            })
            .collect()
    }

    fn insert(&self, key: Digest, result: CiResult) {
        let mut inner = self.lock();
        if inner.entries.len() >= self.capacity && !inner.entries.contains_key(&key) {
            self.not_retained.fetch_add(1, Ordering::SeqCst);
            return;
        }
        inner.entries.insert(key, result);
    }
}

impl Default for StatisticStore {
    fn default() -> Self {
        Self::new()
    }
}

fn write_significance(writer: &mut CanonicalWriter, significance: SignificanceMethod) {
    match significance {
        SignificanceMethod::Analytic => {
            writer.word(0);
        }
        SignificanceMethod::BlockShuffle { replicates, block_size } => {
            writer.word(1).word(u64::from(replicates)).word(block_size as u64);
        }
    }
}

fn write_confidence(writer: &mut CanonicalWriter, confidence: ConfidenceMethod) {
    match confidence {
        ConfidenceMethod::None => {
            writer.word(0);
        }
        ConfidenceMethod::Analytic { level } => {
            writer.word(1).real(level);
        }
    }
}

/// A conditional-independence test that serves repeated requests from a [`StatisticStore`].
///
/// It implements the same trait as the test it wraps, so any discovery algorithm runs on it
/// unchanged. A request is answered from the store only at an identical input coordinate;
/// every other request runs the wrapped test on exactly that request and retains the result.
/// Results are therefore bit-identical to a run on the wrapped test alone, which holds as
/// long as the wrapped test's result is a function of its request, the context seed and the
/// kernel policy (the contract every test of this library states: a permutation stream is
/// keyed by the query, never by its position in a batch).
pub struct SelectiveCi {
    inner: Arc<dyn ConditionalIndependenceTest + Send + Sync>,
    store: Arc<StatisticStore>,
    test_identity: Arc<str>,
}

impl std::fmt::Debug for SelectiveCi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SelectiveCi")
            .field("test_identity", &self.test_identity)
            .field("retained", &self.store.len())
            .finish_non_exhaustive()
    }
}

impl SelectiveCi {
    /// Wrap `inner`, identified by `test_identity`, over `store`.
    ///
    /// `test_identity` must name the test and every setting that changes its result (a
    /// permutation count, a salt, a bandwidth). Two tests that can return different results
    /// for one request must not share an identity.
    #[must_use]
    pub fn new(
        inner: Arc<dyn ConditionalIndependenceTest + Send + Sync>,
        store: Arc<StatisticStore>,
        test_identity: impl Into<Arc<str>>,
    ) -> Self {
        Self { inner, store, test_identity: test_identity.into() }
    }

    /// The store this test serves from.
    #[must_use]
    pub const fn store(&self) -> &Arc<StatisticStore> {
        &self.store
    }

    fn coordinates(
        &self,
        request: &CiBatchRequest<'_>,
        ctx: &ExecutionContext,
    ) -> Result<Vec<Digest>, StatsError> {
        let mut base = CanonicalWriter::new(COORDINATE_TAG);
        base.word(SELECTIVE_IDENTITY_VERSION).text(&self.test_identity);
        write_significance(&mut base, request.significance);
        write_confidence(&mut base, request.confidence);
        base.word(ctx.rng.master_seed());
        let policy = ctx.kernel_policy;
        base.word(u64::from(policy.allow_portable_optimized))
            .word(u64::from(policy.allow_arch_simd))
            .word(u64::from(policy.force_scalar));
        let mut digests: Vec<Option<Digest>> = vec![None; request.columns.len()];
        let mut column = |index: usize| -> Result<Digest, StatsError> {
            let slot = digests
                .get_mut(index)
                .ok_or(StatsError::Shape { message: "CI query column index out of range" })?;
            Ok(*slot.get_or_insert_with(|| column_digest(request.columns[index])))
        };
        let mut keys = Vec::with_capacity(request.queries.len());
        for query in request.queries {
            let end = query.z_start.checked_add(query.z_len).filter(|e| *e <= request.z_flat.len());
            let Some(end) = end else {
                return Err(StatsError::Shape { message: "CI query conditioning range" });
            };
            let z = &request.z_flat[query.z_start..end];
            let mut writer = base.clone();
            writer.word(query.x as u64).word(query.y as u64).word(z.len() as u64);
            for &index in z {
                writer.word(index as u64);
            }
            writer.bytes(&column(query.x)?).bytes(&column(query.y)?);
            for &index in z {
                writer.bytes(&column(index)?);
            }
            keys.push(writer.finish());
        }
        Ok(keys)
    }
}

impl ConditionalIndependenceTest for SelectiveCi {
    fn prepare(
        &self,
        columns: &[&[f64]],
        plan: &CiPreparationPlan,
        ctx: &ExecutionContext,
    ) -> Result<PreparedCiTest, StatsError> {
        self.inner.prepare(columns, plan, ctx)
    }

    fn test_batch(
        &self,
        prepared: &PreparedCiTest,
        request: &CiBatchRequest<'_>,
        workspace: &mut CiWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<CiBatchResult, StatsError> {
        prepared.ensure_compatible(request)?;
        let keys = self.coordinates(request, ctx)?;
        let mut results = self.store.lookup(&keys);
        let missing: Vec<usize> =
            results.iter().enumerate().filter(|(_, r)| r.is_none()).map(|(i, _)| i).collect();
        self.store.reused.fetch_add((keys.len() - missing.len()) as u64, Ordering::SeqCst);
        if !missing.is_empty() {
            if self.store.mode == StoreMode::ReplayOnly {
                // Untestable outcomes have no serialized receipt. Verify a miss with the
                // underlying test, accepting only its recognized untestable refusal.
                let queries: Vec<CiQuery> = missing.iter().map(|&i| request.queries[i]).collect();
                let sub = CiBatchRequest {
                    columns: request.columns,
                    queries: &queries,
                    z_flat: request.z_flat,
                    significance: request.significance,
                    confidence: request.confidence,
                };
                self.store.attempted.fetch_add(queries.len() as u64, Ordering::SeqCst);
                self.inner.test_batch(prepared, &sub, workspace, ctx)?;
                self.store.completed.fetch_add(queries.len() as u64, Ordering::SeqCst);
                self.store.replay_miss.store(true, Ordering::SeqCst);
                return Err(StatsError::Backend(
                    "selective_discovery.replay_miss: a statistic that was not retained was requested during replay".to_owned(),
                ));
            }
            let queries: Vec<CiQuery> = missing.iter().map(|&i| request.queries[i]).collect();
            let sub = CiBatchRequest {
                columns: request.columns,
                queries: &queries,
                z_flat: request.z_flat,
                significance: request.significance,
                confidence: request.confidence,
            };
            self.store.attempted.fetch_add(queries.len() as u64, Ordering::SeqCst);
            let computed = self.inner.test_batch(prepared, &sub, workspace, ctx)?;
            if computed.results.len() != queries.len() {
                return Err(StatsError::Shape { message: "CI test returned a different count" });
            }
            self.store.completed.fetch_add(queries.len() as u64, Ordering::SeqCst);
            for (&slot, result) in missing.iter().zip(computed.results) {
                self.store.insert(keys[slot], result);
                results[slot] = Some(result);
            }
        }
        let results = results
            .into_iter()
            .collect::<Option<Vec<CiResult>>>()
            .ok_or(StatsError::Shape { message: "CI result missing after evaluation" })?;
        Ok(CiBatchResult { results })
    }

    fn min_attainable_p(&self, significance: SignificanceMethod) -> f64 {
        self.inner.min_attainable_p(significance)
    }

    fn min_resolvable_p(&self, significance: SignificanceMethod, rows: usize) -> f64 {
        self.inner.min_resolvable_p(significance, rows)
    }

    fn series_aligned_weights_len(&self) -> Option<usize> {
        self.inner.series_aligned_weights_len()
    }

    fn p_value_is_frequentist(&self) -> bool {
        self.inner.p_value_is_frequentist()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_stats::PartialCorrelation;

    #[allow(
        clippy::cast_precision_loss,
        reason = "test generator maps a 53-bit integer onto the unit interval"
    )]
    fn series(seed: u64, n: usize) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (state >> 11) as f64 / (1u64 << 53) as f64
            })
            .collect()
    }

    fn request<'a>(
        columns: &'a [&'a [f64]],
        queries: &'a [CiQuery],
        z: &'a [usize],
    ) -> CiBatchRequest<'a> {
        CiBatchRequest {
            columns,
            queries,
            z_flat: z,
            significance: SignificanceMethod::Analytic,
            confidence: ConfidenceMethod::default(),
        }
    }

    #[test]
    fn fa7_receipts_bind_coordinate_statistic_and_interval_pairs() {
        let a = StatisticReceipt {
            coordinate: [1; 32],
            statistic: 1.0,
            p_value: 0.1,
            df: 10.0,
            interval: Some((0.5, 1.5)),
        };
        let b = StatisticReceipt {
            coordinate: [2; 32],
            statistic: 2.0,
            p_value: 0.2,
            df: 20.0,
            interval: None,
        };
        let base = vec![a, b];
        let reversed = vec![b, a];
        assert_ne!(
            StatisticStore::receipts_identity(&base),
            StatisticStore::receipts_identity(&reversed)
        );
        let store = StatisticStore::seeded(&reversed).unwrap();
        assert_eq!(store.receipts(), base);
        assert!(StatisticStore::seeded(&[a, a]).is_err());
        let mut reassociated = base.clone();
        reassociated[0].statistic = 2.0;
        reassociated[1].statistic = 1.0;
        let mut interval_changed = base.clone();
        interval_changed[0].interval = Some((1.5, 0.5));
        let mut no_interval = base.clone();
        no_interval[0].interval = None;
        let mut duplicate = base.clone();
        duplicate.push(a);
        let cases = [base, reversed, reassociated, interval_changed, no_interval, duplicate];
        for (i, x) in cases.iter().enumerate() {
            for (j, y) in cases.iter().enumerate() {
                assert_eq!(
                    StatisticStore::receipts_identity(x) == StatisticStore::receipts_identity(y),
                    i == j
                );
            }
        }
    }

    #[test]
    fn selective_ci_preserves_arrangement_resolution_and_configured_sparse_budget() {
        let store = Arc::new(StatisticStore::new());
        let ci = SelectiveCi::new(Arc::new(PartialCorrelation), Arc::clone(&store), "parcorr");
        let significance = SignificanceMethod::BlockShuffle { replicates: 999, block_size: 50 };
        assert_eq!(ci.min_resolvable_p(significance, 100).to_bits(), 0.5_f64.to_bits());
        let sparse = SelectiveCi::new(
            Arc::new(antecedent_stats::SparseDiscreteCi::new(999).unwrap()),
            store,
            "sparse999",
        );
        assert_eq!(
            sparse.min_resolvable_p(SignificanceMethod::Analytic, 100).to_bits(),
            0.001_f64.to_bits()
        );
    }

    #[test]
    fn hit_is_bit_identical_and_not_executed_work() {
        let (a, b, c) = (series(1, 60), series(2, 60), series(3, 60));
        let columns: Vec<&[f64]> = vec![&a, &b, &c];
        let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len: 1 }];
        let z = [2usize];
        let store = Arc::new(StatisticStore::new());
        let ci = SelectiveCi::new(Arc::new(PartialCorrelation), Arc::clone(&store), "parcorr");
        let ctx = ExecutionContext::for_tests(7);
        let plan = CiPreparationPlan::default();
        let prepared = ci.prepare(&columns, &plan, &ctx).unwrap();
        let mut ws = CiWorkspace::default();
        let first =
            ci.test_batch(&prepared, &request(&columns, &queries, &z), &mut ws, &ctx).unwrap();
        let direct = PartialCorrelation
            .test_batch(&prepared, &request(&columns, &queries, &z), &mut ws, &ctx)
            .unwrap();
        assert_eq!(first.results[0].p_value.to_bits(), direct.results[0].p_value.to_bits());
        assert_eq!(first.results[0].statistic.to_bits(), direct.results[0].statistic.to_bits());
        let again =
            ci.test_batch(&prepared, &request(&columns, &queries, &z), &mut ws, &ctx).unwrap();
        assert_eq!(again.results[0], first.results[0]);
        let counters = store.counters();
        assert_eq!((counters.attempted, counters.completed, counters.reused), (1, 1, 1));
    }

    #[test]
    fn changed_value_at_unchanged_shape_is_a_different_coordinate() {
        let (a, b, mut c) = (series(1, 60), series(2, 60), series(3, 60));
        let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len: 1 }];
        let z = [2usize];
        let store = Arc::new(StatisticStore::new());
        let ci = SelectiveCi::new(Arc::new(PartialCorrelation), Arc::clone(&store), "parcorr");
        let ctx = ExecutionContext::for_tests(7);
        let mut ws = CiWorkspace::default();
        let plan = CiPreparationPlan::default();
        let columns: Vec<&[f64]> = vec![&a, &b, &c];
        let prepared = ci.prepare(&columns, &plan, &ctx).unwrap();
        let _ = ci.test_batch(&prepared, &request(&columns, &queries, &z), &mut ws, &ctx).unwrap();
        c[10] += 0.25;
        let columns: Vec<&[f64]> = vec![&a, &b, &c];
        let _ = ci.test_batch(&prepared, &request(&columns, &queries, &z), &mut ws, &ctx).unwrap();
        let counters = store.counters();
        assert_eq!((counters.attempted, counters.reused), (2, 0));
        assert_eq!(store.len(), 2);
    }

    #[test]
    fn replay_only_refuses_a_missing_statistic_and_flags_it() {
        let (a, b) = (series(1, 40), series(2, 40));
        let columns: Vec<&[f64]> = vec![&a, &b];
        let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len: 0 }];
        let store = Arc::new(StatisticStore::replay_only(&[]).unwrap());
        let ci = SelectiveCi::new(Arc::new(PartialCorrelation), Arc::clone(&store), "parcorr");
        let ctx = ExecutionContext::for_tests(1);
        let prepared = ci.prepare(&columns, &CiPreparationPlan::default(), &ctx).unwrap();
        let err = ci
            .test_batch(
                &prepared,
                &request(&columns, &queries, &[]),
                &mut CiWorkspace::default(),
                &ctx,
            )
            .unwrap_err();
        assert!(err.to_string().contains("replay_miss"), "{err}");
        assert!(store.replay_missed());
        // Replay verifies whether an absent receipt represents an untestable query.
        // This query is testable, so its probe completes but cannot enter the replay.
        let counters = store.counters();
        assert_eq!((counters.attempted, counters.completed, counters.reused), (1, 1, 0));
        assert!(store.is_empty());
        assert!(store.consumed_receipts().is_empty());
    }

    #[test]
    fn invalid_receipts_are_refused_on_load() {
        let bad = StatisticReceipt {
            coordinate: [1; 32],
            statistic: 0.1,
            p_value: 1.5,
            df: 10.0,
            interval: None,
        };
        assert!(StatisticStore::replay_only(&[bad]).is_err());
        let nan = StatisticReceipt { p_value: f64::NAN, ..bad };
        assert!(StatisticStore::seeded(&[nan]).is_err());
        let good = StatisticReceipt { p_value: 0.5, ..bad };
        assert!(StatisticStore::replay_only(&[good, good]).is_err());
        assert_eq!(StatisticStore::replay_only(&[good]).unwrap().len(), 1);
    }

    #[test]
    fn caller_limits_bound_the_receipts_and_the_retained_statistics() {
        let receipt = |n: u8| StatisticReceipt {
            coordinate: [n; 32],
            statistic: 0.1,
            p_value: 0.5,
            df: 10.0,
            interval: None,
        };
        let two = [receipt(1), receipt(2)];
        // Under the default two receipts load; under a bound of one they are refused.
        assert_eq!(StatisticStore::seeded(&two).unwrap().len(), 2);
        let one = SelectiveLimits { max_portable_receipts: 1, ..SelectiveLimits::DEFAULT };
        assert!(StatisticStore::seeded_within(&two, &one).is_err());
        assert!(StatisticStore::replay_only_within(&two, 1).is_err());
        assert_eq!(StatisticStore::replay_only_within(&two, 2).unwrap().len(), 2);

        // A capacity of zero computes every test but retains none.
        let (a, b) = (series(1, 40), series(2, 40));
        let columns: Vec<&[f64]> = vec![&a, &b];
        let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len: 0 }];
        let store = Arc::new(
            StatisticStore::seeded_within(
                &[],
                &SelectiveLimits { store_capacity: 0, ..SelectiveLimits::DEFAULT },
            )
            .unwrap(),
        );
        let ci = SelectiveCi::new(Arc::new(PartialCorrelation), Arc::clone(&store), "parcorr");
        let ctx = ExecutionContext::for_tests(1);
        let prepared = ci.prepare(&columns, &CiPreparationPlan::default(), &ctx).unwrap();
        ci.test_batch(
            &prepared,
            &request(&columns, &queries, &[]),
            &mut CiWorkspace::default(),
            &ctx,
        )
        .unwrap();
        assert_eq!(store.len(), 0);
        assert_eq!(store.counters().not_retained, 1);
    }
}
