//! Sampled observation recovery: the exact binary m-graph recovery
//! formula applied to finite counted observation-pattern rows, with a whole-method
//! outer bootstrap.
//!
//! The estimator is one composed procedure. The rows are tabulated into the
//! empirical observed pattern law over `R ∪ X* ∪ O`; the whole recovered law
//! `P(X(1), O)` is evaluated through [`crate::evaluate_exact_recovery`] (the one
//! checked formula of the derivation, nothing re-derived here) and the downstream
//! effect through [`crate::evaluate_recovered_effect`]. The interval resamples
//! whole ROWS with replacement, so every observed margin of a replicate is computed
//! from the same drawn rows and the covariance of margins computed from overlapping
//! rows is preserved. Each replicate reruns recovery and effect evaluation and the
//! requested interval is formed from the replicate effects, never from per-margin
//! variances.
//!
//! The empirical law is a finite-sample table, so the recovered masses need not
//! sum to one (the population identity is exact, the sample one is not). The
//! recovered law is never renormalized; its mass defect is reported and bounded by
//! an explicit tolerance, and the effect probabilities are normalized by the
//! evaluated total. A zero complete-case cell forces a zero denominator in the
//! recovery formula (every margin the formula divides by contains that cell), so
//! it is refused as `route_not_supported` /
//! `sampled_recovery.unrecoverable_pattern` with the offending patterns retained.
//!
//! The interval is reported with its calibration annotation; whole-method coverage is
//! `not_measured` outside the measured scope, and no coverage claim is made. The digests
//! are fingerprints (FNV-based), not cryptographic.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

use antecedent_core::{CanonicalWriter, EvidenceCatalog, ExecutionContext, Value, VariableId};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactDistribution, ExactEvaluationLimits,
    LawTolerance,
};
use antecedent_graph::Admg;
use antecedent_identify::recovery::MISSING_LEVEL;
use antecedent_identify::{
    ObservationRecoveryQuery, RecoveredEffectQuery, RecoveryDecision, RecoveryDerivation,
    RecoveryDetail, RecoveryError, RecoveryLimits, decide_observation_recovery,
};

use antecedent_kernels::{norm_cdf, norm_inv};

use crate::arm::TreatmentArm;
use crate::recovery::{RecoveredEffectBinding, RecoveredLaw, RecoveryEvaluation};
use crate::splitmix::{mix64, seed_mix, splitmix64};

/// Retired row cap, no longer read: the rows are charged against the execution's memory limit
/// and the resampling work against its fit work limit.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: rows are bounded by the execution's memory and fit work limits; removed in 4.0"
)]
pub const SAMPLED_RECOVERY_MAX_ROWS: usize = 1_000_000;
/// Retired binary-variable cap, no longer read: the dense observed-law cell count is charged
/// against the execution's fit work and memory limits.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: the observed-law cells are bounded by the execution's budgets; removed in 4.0"
)]
pub const SAMPLED_RECOVERY_MAX_BINARY_VARIABLES: usize = 6;
/// Bytes held per observation row: its cell index and its id, over the run.
const ROW_BYTES: u128 = 16;
/// Nominal level of the whole-row `BCa` interval.
pub(crate) const SAMPLED_RECOVERY_INTERVAL_LEVEL: f64 = 0.95;
/// The calibration state of the sampled-recovery unit, distinct from measured-envelope authorization.
#[must_use]
pub fn sampled_recovery_calibration() -> &'static str {
    antecedent_io_core::unit_calibration::capability("structural.sampled_observation_recovery")
}

/// Why a sampled-recovery request was refused. The detail and reason code are
/// fixed per kind.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SampledRecoveryDetail {
    /// An interval was requested from per-margin variances alone.
    ComponentVarianceOnly,
    /// An observation pattern, zero cell or graph violates the exact recovery
    /// formula.
    UnrecoverablePattern,
    /// Too many bootstrap replicates hit a zero cell or failed recovery.
    TooManyFailedReplicates,
    /// A declared bound is exceeded.
    BoundsExceeded,
    /// A malformed row set, snapshot, derivation or configuration.
    InvalidInput,
    /// A stored receipt does not match its recomputed digest or replay.
    ReceiptMismatch,
    /// The execution context was cancelled.
    Cancelled,
}

impl SampledRecoveryDetail {
    /// Stable namespaced detail.
    #[must_use]
    pub const fn detail(self) -> &'static str {
        match self {
            Self::ComponentVarianceOnly => {
                antecedent_core::reason_details::sampled_recovery::COMPONENT_VARIANCE_ONLY
            }
            Self::UnrecoverablePattern => {
                antecedent_core::reason_details::sampled_recovery::UNRECOVERABLE_PATTERN
            }
            Self::TooManyFailedReplicates => {
                antecedent_core::reason_details::sampled_recovery::TOO_MANY_FAILED_REPLICATES
            }
            Self::BoundsExceeded => {
                antecedent_core::reason_details::sampled_recovery::BOUNDS_EXCEEDED
            }
            Self::InvalidInput => antecedent_core::reason_details::sampled_recovery::INVALID_INPUT,
            Self::ReceiptMismatch => {
                antecedent_core::reason_details::sampled_recovery::RECEIPT_MISMATCH
            }
            Self::Cancelled => antecedent_core::reason_details::sampled_recovery::CANCELLED,
        }
    }

    /// Registered top-level reason code.
    #[must_use]
    pub const fn reason_code(self) -> &'static str {
        match self {
            Self::ComponentVarianceOnly => {
                antecedent_core::reason_code!("estimator_inference_mismatch")
            }
            Self::UnrecoverablePattern | Self::TooManyFailedReplicates | Self::BoundsExceeded => {
                antecedent_core::reason_code!("route_not_supported")
            }
            Self::InvalidInput | Self::ReceiptMismatch => {
                antecedent_core::reason_code!("invalid_argument")
            }
            Self::Cancelled => antecedent_core::reason_code!("transport_budget_cancel"),
        }
    }
}

/// A typed sampled-recovery refusal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SampledRecoveryError {
    /// Why.
    pub detail: SampledRecoveryDetail,
    /// Human explanation.
    pub message: String,
    /// The offending observation patterns (zero complete-case cells), retained.
    pub patterns: Vec<ObservationPattern>,
    /// The exact-recovery refusal this wraps, when one caused it.
    pub recovery: Option<RecoveryDetail>,
}

impl SampledRecoveryError {
    /// Registered reason code.
    #[must_use]
    pub const fn reason_code(&self) -> &'static str {
        self.detail.reason_code()
    }
}

impl fmt::Display for SampledRecoveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.detail.detail(), self.message)
    }
}

impl std::error::Error for SampledRecoveryError {}

fn refusal(detail: SampledRecoveryDetail, message: impl Into<String>) -> SampledRecoveryError {
    SampledRecoveryError { detail, message: message.into(), patterns: Vec::new(), recovery: None }
}

fn cancelled() -> SampledRecoveryError {
    refusal(SampledRecoveryDetail::Cancelled, "sampled recovery cancelled")
}

fn unrecoverable(patterns: Vec<ObservationPattern>, message: String) -> SampledRecoveryError {
    SampledRecoveryError {
        detail: SampledRecoveryDetail::UnrecoverablePattern,
        message,
        patterns,
        recovery: None,
    }
}

/// Wrap an exact-recovery refusal, keeping its detail.
fn from_recovery(error: &RecoveryError) -> SampledRecoveryError {
    let detail = match error.detail {
        RecoveryDetail::Budget => SampledRecoveryDetail::Cancelled,
        RecoveryDetail::Positivity
        | RecoveryDetail::InvalidObservedLaw
        | RecoveryDetail::HandoffMismatch
        | RecoveryDetail::NonrecoverableWitness
        | RecoveryDetail::UnsupportedMechanism => SampledRecoveryDetail::UnrecoverablePattern,
        _ => SampledRecoveryDetail::InvalidInput,
    };
    SampledRecoveryError {
        detail,
        message: error.to_string(),
        patterns: Vec::new(),
        recovery: Some(error.detail),
    }
}

/// The refusal of an interval built from per-margin variances alone: the margins
/// of one recovered law are computed from overlapping rows, so their covariance
/// (carried by the whole-method bootstrap) is required.
#[must_use]
pub fn refuse_component_variance_only(margin_variances: &[f64]) -> SampledRecoveryError {
    refusal(
        SampledRecoveryDetail::ComponentVarianceOnly,
        format!(
            "{} per-margin variance(s) offered: an interval needs the covariance of margins \
             computed from overlapping rows and the whole recovered-effect path, not component \
             variances",
            margin_variances.len()
        ),
    )
}

/// One observation pattern. Bit `i` of each field refers to the `i`-th partially
/// observed variable in ascending variable-id order (the derivation's canonical
/// query order), and bit `j` of `fully` to the `j`-th fully observed variable.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ObservationPattern {
    /// Response indicators `R_i` (1 observed, 0 missing).
    pub responses: u8,
    /// Proxy values `X*_i` when `R_i = 1` (the bit must be 0 when `R_i = 0`,
    /// where the proxy is `?`).
    pub proxies: u8,
    /// Fully observed values `O_j`.
    pub fully: u8,
}

/// One observation row: a unit's identity and its observed pattern.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObservationRow {
    /// Row (unit) identity; unique within the input.
    pub id: u64,
    /// Observed pattern.
    pub pattern: ObservationPattern,
}

/// Finite counted observation rows of one snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SampledObservationInput {
    /// Snapshot identity of the rows; must equal the snapshot the derivation's
    /// catalog binds.
    pub snapshot_id: String,
    /// The rows.
    pub rows: Vec<ObservationRow>,
}

/// Supported bias-corrected and accelerated whole-row interval procedure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SampledIntervalMethod {
    /// Bias-corrected and accelerated whole-row bootstrap (artifact v3).
    Bca,
}

impl SampledIntervalMethod {
    /// Actual interval identity, never a coverage claim.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bca => "bootstrap_bca",
        }
    }
}

/// A delete-one-row effect shared by every row of this observation pattern.
#[derive(Clone, Debug, PartialEq)]
pub struct SampledJackknifeRecord {
    /// Original observed pattern.
    pub pattern: ObservationPattern,
    /// Number of rows with that pattern; every delete-one-row value is represented.
    pub multiplicity: u64,
    /// Effect from all original rows except one row of this pattern.
    pub effect: f64,
}

/// `BCa` arithmetic and the complete count-compressed delete-one jackknife.
#[derive(Clone, Debug, PartialEq)]
pub struct SampledBcaReceipt {
    /// Bias correction: inverse-normal rank with half weight for exact ties.
    pub bias_correction: f64,
    /// Jackknife acceleration, with multiplicity weights.
    pub acceleration: f64,
    /// Adjusted probabilities used for type-7 quantiles.
    pub adjusted_probabilities: [f64; 2],
    /// Every nonempty observed pattern, in canonical pattern order.
    pub jackknife: Vec<SampledJackknifeRecord>,
}

/// Request configuration. Numerical tolerances are explicit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampledRecoveryConfig {
    /// Explicit supported interval procedure.
    pub interval_method: SampledIntervalMethod,
    /// Bootstrap replicates, at least 2; the count is bounded by the declared work limit.
    pub replicates: usize,
    /// Bootstrap seed; replicate `r` draws from a stream depending only on
    /// `(seed, r)`.
    pub seed: u64,
    /// Must be zero: every failed replicate invalidates the supported `BCa` procedure.
    pub max_failed_fraction: f64,
    /// Absolute tolerance on the unit mass of the empirical observed law and the
    /// recovered law (the recovered law is not renormalized).
    pub normalization_tolerance: f64,
    /// Recovered cells whose expected count `n * p` is below this are reported as
    /// small cells (diagnostic only).
    pub small_cell_count: f64,
    /// Treatment level of the effect contrast.
    pub treated_level: f64,
    /// Reference level of the effect contrast.
    pub control_level: f64,
}

impl SampledRecoveryConfig {
    /// `replicates` bootstrap replicates from `seed`, with the default
    /// tolerances and the contrast `do(1) - do(0)`.
    #[must_use]
    pub const fn new(replicates: usize, seed: u64) -> Self {
        Self {
            interval_method: SampledIntervalMethod::Bca,
            replicates,
            seed,
            max_failed_fraction: 0.0,
            normalization_tolerance: 0.1,
            small_cell_count: 5.0,
            treated_level: 1.0,
            control_level: 0.0,
        }
    }
    /// Frozen `BCa` candidate protocol: 2,000 whole-row bootstrap draws; no failed
    /// draw is discarded to form a conditional distribution.
    #[must_use]
    pub const fn bca(seed: u64) -> Self {
        Self {
            interval_method: SampledIntervalMethod::Bca,
            max_failed_fraction: 0.0,
            ..Self::new(2000, seed)
        }
    }
}

/// Small-cell and support diagnostics of the point recovery.
#[derive(Clone, Debug, PartialEq)]
pub struct SampledRecoveryDiagnostics {
    /// Number of rows.
    pub rows: usize,
    /// Count of every nonempty observed pattern, ascending by pattern.
    pub pattern_counts: Vec<(ObservationPattern, u64)>,
    /// Smallest count over the complete-case patterns (`R = 1` everywhere).
    pub min_complete_case_count: u64,
    /// Smallest recovered cell probability.
    pub min_recovered_cell: f64,
    /// Smallest recovered cell expected count (`rows * min_recovered_cell`).
    pub min_recovered_cell_count: f64,
    /// Indices (recovered-law cell order) of cells below the small-cell count.
    pub small_recovered_cells: Vec<usize>,
    /// Total mass of the recovered law.
    pub recovered_total: f64,
    /// `|recovered_total - 1|`.
    pub normalization_defect: f64,
    /// The tolerance the defect was bounded by.
    pub normalization_tolerance: f64,
}

/// The requested interval of the whole-method bootstrap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampledEffectInterval {
    /// Nominal level.
    pub level: f64,
    /// Lower empirical quantile endpoint.
    pub lower: f64,
    /// Upper empirical quantile endpoint.
    pub upper: f64,
    /// Always [`sampled_recovery_calibration`]: no coverage claim is made.
    pub calibration: &'static str,
}

/// One bootstrap replicate: its identity, the digest of the rows it drew and its
/// effect, or why it failed.
#[derive(Clone, Debug, PartialEq)]
pub struct SampledReplicateRecord {
    /// Replicate id.
    pub id: u32,
    /// Digest of the drawn row ids, in draw order.
    pub selection_digest: String,
    /// The recovered effect, `None` when the replicate failed.
    pub effect: Option<f64>,
    /// Why it failed.
    pub failure: Option<String>,
    /// Zero complete-case patterns of a failed replicate.
    pub zero_patterns: Vec<ObservationPattern>,
}

/// Replayable receipt of one sampled recovery.
#[derive(Clone, Debug, PartialEq)]
pub struct SampledRecoveryReceipt {
    /// Snapshot identity of the rows.
    pub snapshot_id: String,
    /// Number of rows.
    pub rows: usize,
    /// Identity of the recovery derivation.
    pub derivation_identity: String,
    /// Digest of the snapshot, ids and patterns of every row, in order.
    pub input_digest: String,
    /// The configuration, including the seed.
    pub config: SampledRecoveryConfig,
    /// The recovered effect point.
    pub point_effect: f64,
    /// The requested interval.
    pub interval: SampledEffectInterval,
    /// Every replicate, failed ones included, in id order.
    pub replicates: Vec<SampledReplicateRecord>,
    /// Exact `BCa` settings and jackknife; required for every supported receipt.
    pub bca: Option<SampledBcaReceipt>,
    /// Digest of everything above.
    pub receipt_digest: String,
}

impl SampledRecoveryReceipt {
    /// Recompute the receipt digest from the stored fields (not from
    /// `receipt_digest`).
    #[must_use]
    pub fn recompute_digest(&self) -> String {
        let mut digest = CanonicalWriter::new("sampled_recovery.receipt.bca.v1");
        digest.text(&self.snapshot_id);
        digest.word(to_u64(self.rows));
        digest.text(&self.derivation_identity);
        digest.text(&self.input_digest);
        digest.word(to_u64(self.config.replicates));
        digest.word(self.config.seed);
        digest.real(self.config.max_failed_fraction);
        digest.real(self.config.normalization_tolerance);
        digest.real(self.config.small_cell_count);
        digest.real(self.config.treated_level);
        digest.real(self.config.control_level);
        digest.real(self.point_effect);
        digest.real(self.interval.level);
        digest.real(self.interval.lower);
        digest.real(self.interval.upper);
        digest.text(self.interval.calibration);
        digest.word(to_u64(self.replicates.len()));
        for record in &self.replicates {
            digest.word(u64::from(record.id));
            digest.text(&record.selection_digest);
            match record.effect {
                Some(effect) => {
                    digest.bytes(&[1]);
                    digest.real(effect);
                }
                None => {
                    digest.bytes(&[0]);
                }
            }
            if self.config.interval_method == SampledIntervalMethod::Bca {
                match &record.failure {
                    Some(reason) => {
                        digest.bytes(&[1]);
                        digest.text(reason);
                    }
                    None => {
                        digest.bytes(&[0]);
                    }
                }
            }
            digest.word(to_u64(record.zero_patterns.len()));
            for pattern in &record.zero_patterns {
                write_pattern(&mut digest, *pattern);
            }
        }
        if self.config.interval_method == SampledIntervalMethod::Bca {
            digest.text(self.config.interval_method.name());
            digest.text("midrank_exact_ties:type7:delete_one_row");
            match &self.bca {
                Some(bca) => {
                    digest.bytes(&[1]);
                    digest.real(bca.bias_correction);
                    digest.real(bca.acceleration);
                    for p in bca.adjusted_probabilities {
                        digest.real(p);
                    }
                    digest.word(to_u64(bca.jackknife.len()));
                    for row in &bca.jackknife {
                        write_pattern(&mut digest, row.pattern);
                        digest.word(row.multiplicity);
                        digest.real(row.effect);
                    }
                }
                None => {
                    digest.bytes(&[0]);
                }
            }
        }
        digest.finish_hex()
    }

    /// Whether the stored digest is the recomputed one.
    #[must_use]
    pub fn verify_digest(&self) -> bool {
        self.recompute_digest() == self.receipt_digest
    }
}

/// The result of one sampled recovery.
#[derive(Clone, Debug)]
pub struct SampledRecoveryResult {
    /// The whole recovered law `P(X(1), O)` of the sample.
    pub recovered_law: RecoveredLaw,
    /// The recovered effect point `P(y | do(treated)) - P(y | do(control))`.
    pub effect: f64,
    /// Small-cell and support diagnostics.
    pub diagnostics: SampledRecoveryDiagnostics,
    /// The requested interval of the whole-method bootstrap.
    pub interval: SampledEffectInterval,
    /// Effects of the replicates that succeeded, in replicate order.
    pub replicate_effects: Vec<f64>,
    /// Number of replicates that failed and were dropped jointly.
    pub failed_replicates: usize,
    /// Bootstrap standard error of the effect.
    pub effect_standard_error: f64,
    /// Number of recovered-law cells (the side of the covariance matrix).
    pub recovered_cells: usize,
    /// Full bootstrap covariance matrix of the recovered-law cells, row-major
    /// `recovered_cells x recovered_cells`, from the successful replicates.
    pub recovered_cell_covariance: Vec<f64>,
    /// The replayable receipt.
    pub receipt: SampledRecoveryReceipt,
}

/// A count that fits keeps its value. A count that does not fit saturates.
fn bounded_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// A count that fits keeps its value. A count that does not fit saturates.
fn bounded_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

impl SampledRecoveryResult {
    /// Bind the internal whole-row candidate to its actual whole-method receipt.
    /// A checked recovery derivation and the complete executed row/replicate scope
    /// remain visible; this is not a public confidence-interval activation.
    #[must_use]
    pub fn calibration_basis(&self) -> antecedent_core::CalibrationBasis {
        let functional = format!(
            "recovered_effect:{}:treated={:016x}:control={:016x}",
            self.recovered_law.scientific_derivation_identity(),
            self.receipt.config.treated_level.to_bits(),
            self.receipt.config.control_level.to_bits()
        );
        antecedent_core::CalibrationBasis::new(
            [
                "RecoveredEffect",
                "MGraph",
                "fixed",
                "tabular",
                "Frequentist",
                "sampled_observation_recovery",
                self.receipt.config.interval_method.name(),
                "",
                "iid",
                "",
                &functional,
            ]
            .map(Arc::from),
            self.interval.level,
            Arc::from("point"),
            bounded_u64(self.receipt.rows),
            Some(bounded_u32(self.replicate_effects.len())),
            None,
            0.,
        )
        .with_validation("not_applicable")
    }

    /// Covariance of recovered-law cells `i` and `j`.
    #[must_use]
    pub fn cell_covariance(&self, i: usize, j: usize) -> Option<f64> {
        if i >= self.recovered_cells || j >= self.recovered_cells {
            return None;
        }
        self.recovered_cell_covariance.get(i * self.recovered_cells + j).copied()
    }
}

/// Decide the exact recovery of a sampled request, mapping every graph-level
/// refusal (a self-censoring edge with a witness, an unsupported mechanism, a
/// missing margin, ...) to a sampled refusal that keeps the exact detail.
pub fn derive_sampled_recovery(
    graph: &Admg,
    query: &ObservationRecoveryQuery,
    catalog: &EvidenceCatalog,
    effect: &RecoveredEffectQuery,
    limits: RecoveryLimits,
    ctx: &ExecutionContext,
) -> Result<Box<RecoveryDerivation>, SampledRecoveryError> {
    match decide_observation_recovery(graph, query, catalog, Some(effect), limits, ctx) {
        Ok(RecoveryDecision::Recovered(derivation)) => Ok(derivation),
        Ok(RecoveryDecision::NonRecoverable(witness)) => Err(SampledRecoveryError {
            detail: SampledRecoveryDetail::UnrecoverablePattern,
            message: format!(
                "the self-censoring edge {:?} has a verified nonrecoverability witness",
                witness.edge
            ),
            patterns: Vec::new(),
            recovery: Some(RecoveryDetail::NonrecoverableWitness),
        }),
        Err(error) => Err(from_recovery(&error)),
    }
}

/// One observation pattern as its three bit masks, length-prefixed.
fn write_pattern(digest: &mut CanonicalWriter, pattern: ObservationPattern) {
    digest.bytes(&[pattern.responses, pattern.proxies, pattern.fully]);
}

fn to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// Bit mask of the lowest `n` bits.
fn mask(n: usize) -> u8 {
    (0..n).fold(0u8, |acc, i| acc | (1u8 << i))
}

#[derive(Clone, Copy)]
enum Role {
    Response(usize),
    Proxy(usize),
    Full(usize),
}

/// Dense layout of the observed pattern law: axes sorted by variable id, last
/// axis fastest, proxies with levels `[0, 1, ?]`.
struct Layout {
    axes: Vec<DiscreteAxis>,
    roles: Vec<Role>,
    strides: Vec<usize>,
    cards: Vec<usize>,
    cells: usize,
    k: usize,
    m: usize,
    complete: Vec<usize>,
}

/// Work units charged per cell of the dense observed law: its share of the row assignment,
/// the resampled recoveries and the effect evaluation.
const CELL_WORK: u128 = 1 << 12;
/// Bytes held per cell of the dense observed law across the layout, the counts and one
/// resampled law.
const CELL_BYTES: u128 = 64;

impl Layout {
    fn new(
        query: &ObservationRecoveryQuery,
        ctx: &ExecutionContext,
    ) -> Result<Self, SampledRecoveryError> {
        let k = query.partially_observed.len();
        let m = query.fully_observed.len();
        // Pattern bits are `u8` masks, so each role holds at most seven variables; the dense
        // law is then bounded by its cell count below, not by a variable count.
        if k > 7 || m > 7 {
            return Err(refusal(
                SampledRecoveryDetail::BoundsExceeded,
                format!("{k} partially and {m} fully observed variables; at most 7 of each"),
            ));
        }
        let mut axes = Vec::new();
        let mut roles = Vec::new();
        let mut cards = Vec::new();
        for variable in query.observed() {
            let response = query.partially_observed.iter().position(|p| p.response == variable);
            let proxy = query.partially_observed.iter().position(|p| p.proxy == variable);
            let full = query.fully_observed.iter().position(|v| *v == variable);
            let (role, card) = match (response, proxy, full) {
                (Some(i), _, _) => (Role::Response(i), 2),
                (None, Some(i), _) => (Role::Proxy(i), 3),
                (None, None, Some(j)) => (Role::Full(j), 2),
                (None, None, None) => {
                    return Err(refusal(
                        SampledRecoveryDetail::InvalidInput,
                        "an observed coordinate has no role in the query",
                    ));
                }
            };
            let mut values = vec![Value::f64(0.0), Value::f64(1.0)];
            if card == 3 {
                values.push(Value::Label(Arc::from(MISSING_LEVEL)));
            }
            axes.push(DiscreteAxis { variable, values: Arc::from(values) });
            roles.push(role);
            cards.push(card);
        }
        let mut strides = vec![1usize; cards.len()];
        let mut cells = 1usize;
        for (axis, card) in cards.iter().enumerate().rev() {
            strides[axis] = cells;
            cells = cells.saturating_mul(*card);
        }
        // The dense law is bounded by the context: each cell is processed once per replicate
        // and per pattern, charged to the fit work limit, and held in memory a few times over.
        let cell_work = (cells as u128).saturating_mul(CELL_WORK);
        let bytes = (cells as u128).saturating_mul(CELL_BYTES);
        let over_memory = ctx.memory_limit_bytes().is_some_and(|hard| bytes > u128::from(hard));
        if cell_work > u128::from(ctx.fit_work_limit()) || over_memory {
            return Err(refusal(
                SampledRecoveryDetail::BoundsExceeded,
                format!(
                    "{cells} observed-law cells need {cell_work} work units and {bytes} bytes, \
                     over the context fit work limit or memory limit"
                ),
            ));
        }
        let mut layout = Self { axes, roles, strides, cards, cells, k, m, complete: Vec::new() };
        let responses = mask(k);
        let mut complete = Vec::new();
        for proxies in 0..(1u8 << k) {
            for fully in 0..(1u8 << m) {
                complete.push(layout.cell(ObservationPattern { responses, proxies, fully }));
            }
        }
        layout.complete = complete;
        Ok(layout)
    }

    fn level(pattern: ObservationPattern, role: Role) -> usize {
        match role {
            Role::Response(i) => usize::from((pattern.responses >> i) & 1),
            Role::Proxy(i) => {
                if (pattern.responses >> i) & 1 == 1 {
                    usize::from((pattern.proxies >> i) & 1)
                } else {
                    2
                }
            }
            Role::Full(j) => usize::from((pattern.fully >> j) & 1),
        }
    }

    fn cell(&self, pattern: ObservationPattern) -> usize {
        self.roles
            .iter()
            .zip(&self.strides)
            .map(|(&role, &stride)| Self::level(pattern, role) * stride)
            .sum()
    }

    fn pattern(&self, cell: usize) -> ObservationPattern {
        let mut pattern = ObservationPattern::default();
        for (axis, role) in self.roles.iter().enumerate() {
            let level = (cell / self.strides[axis]) % self.cards[axis];
            if level != 1 {
                continue;
            }
            match *role {
                Role::Response(i) => pattern.responses |= 1u8 << i,
                Role::Proxy(i) => pattern.proxies |= 1u8 << i,
                Role::Full(j) => pattern.fully |= 1u8 << j,
            }
        }
        pattern
    }

    /// A pattern the proxy model allows: bits in range and a missing proxy
    /// carries no value.
    fn valid(&self, pattern: ObservationPattern) -> bool {
        pattern.responses >> self.k == 0
            && pattern.proxies >> self.k == 0
            && pattern.fully >> self.m == 0
            && pattern.proxies & !pattern.responses == 0
    }

    /// Complete-case patterns with no mass, ascending.
    fn zero_complete_cells(&self, counts: &[u64]) -> Vec<ObservationPattern> {
        let mut zero: Vec<ObservationPattern> = self
            .complete
            .iter()
            .filter(|cell| counts[**cell] == 0)
            .map(|cell| self.pattern(*cell))
            .collect();
        zero.sort_unstable();
        zero
    }
}

fn validate_config(config: &SampledRecoveryConfig) -> Result<(), SampledRecoveryError> {
    let invalid = |message: &str| Err(refusal(SampledRecoveryDetail::InvalidInput, message));
    if config.interval_method == SampledIntervalMethod::Bca && config.max_failed_fraction != 0.0 {
        return invalid("BCa allows zero failed replicates");
    }
    if config.replicates < 2 {
        return invalid("too few replicates to form the BCa interval");
    }
    if !(config.max_failed_fraction.is_finite()
        && (0.0..=0.5).contains(&config.max_failed_fraction))
    {
        return invalid("max_failed_fraction must be in [0, 0.5]");
    }
    if !(config.normalization_tolerance.is_finite()
        && config.normalization_tolerance >= 1e-12
        && config.normalization_tolerance < 1.0)
    {
        return invalid("normalization_tolerance must be in [1e-12, 1)");
    }
    if !config.small_cell_count.is_finite() || config.small_cell_count < 0.0 {
        return invalid("small_cell_count must be finite and nonnegative");
    }
    if !config.treated_level.is_finite()
        || !config.control_level.is_finite()
        || (config.treated_level - config.control_level).abs() < f64::EPSILON
    {
        return invalid("the effect contrast needs two distinct finite levels");
    }
    Ok(())
}

fn effect_variables(
    derivation: &RecoveryDerivation,
) -> Result<(VariableId, VariableId), SampledRecoveryError> {
    let Some(effect) = derivation.effect() else {
        return Err(refusal(
            SampledRecoveryDetail::InvalidInput,
            "the derivation identified no downstream effect",
        ));
    };
    match (effect.treatments(), effect.outcomes()) {
        ([treatment], [outcome]) => Ok((*treatment, *outcome)),
        _ => Err(refusal(
            SampledRecoveryDetail::InvalidInput,
            "the sampled effect contrast needs exactly one treatment and one outcome",
        )),
    }
}

fn check_input(
    derivation: &RecoveryDerivation,
    input: &SampledObservationInput,
    layout: &Layout,
    config: &SampledRecoveryConfig,
    ctx: &ExecutionContext,
) -> Result<antecedent_core::execution::AdmissionLease, SampledRecoveryError> {
    let invalid = |message: String| Err(refusal(SampledRecoveryDetail::InvalidInput, message));
    if input.rows.is_empty() {
        return invalid("no observation rows".to_string());
    }
    // Rows are held in memory (their cell index and a sorted id copy) and each replicate
    // resamples every row once, so the row count is charged to the context: the work against
    // its fit work limit, the bytes as a lease the caller holds for the whole run.
    let rows = input.rows.len() as u128;
    let bytes = rows.saturating_mul(ROW_BYTES);
    let work = rows.saturating_mul(config.replicates as u128 + 1);
    let over_work = work > u128::from(ctx.fit_work_limit());
    let lease = match u64::try_from(bytes).map(|bytes| ctx.acquire_admission(0, bytes)) {
        Ok(Err(antecedent_core::execution::AdmissionError::Cancelled)) => {
            return Err(cancelled());
        }
        Ok(Ok(lease)) => Some(lease),
        Ok(Err(_)) | Err(_) => None,
    };
    let Some(lease) = lease.filter(|_| !over_work) else {
        return Err(refusal(
            SampledRecoveryDetail::BoundsExceeded,
            format!(
                "{rows} rows over {} replicates need {work} work units and {bytes} bytes, over \
                 the context fit work limit or memory limit",
                config.replicates
            ),
        ));
    };
    if input.snapshot_id.is_empty() {
        return invalid("the snapshot id is empty".to_string());
    }
    if let Some(bound) = &derivation.observed().snapshot
        && bound.as_ref() != input.snapshot_id
    {
        return invalid(format!(
            "the rows' snapshot {:?} is not the snapshot {:?} the catalog binds",
            input.snapshot_id,
            bound.as_ref()
        ));
    }
    if let Some(row) = input.rows.iter().find(|row| !layout.valid(row.pattern)) {
        return invalid(format!("row {} has a pattern the proxy model excludes", row.id));
    }
    let mut ids: Vec<u64> = input.rows.iter().map(|row| row.id).collect();
    ids.sort_unstable();
    if ids.windows(2).any(|pair| pair[0] == pair[1]) {
        return invalid("row ids are not unique".to_string());
    }
    Ok(lease)
}

fn input_digest(input: &SampledObservationInput) -> String {
    let mut digest = CanonicalWriter::new("sampled_recovery.input.v1");
    digest.text(&input.snapshot_id);
    digest.word(to_u64(input.rows.len()));
    for row in &input.rows {
        digest.word(row.id);
        write_pattern(&mut digest, row.pattern);
    }
    digest.finish_hex()
}

/// Probability that the outcome is 1, normalized by the evaluated total.
fn outcome_one_probability(distribution: &ExactDistribution, outcome: VariableId) -> f64 {
    let Some(axis) = distribution.outcomes.iter().position(|v| *v == outcome) else {
        return f64::NAN;
    };
    let mut one = 0.0;
    let mut total = 0.0;
    for (atom, p) in distribution.atoms.iter().zip(distribution.probabilities.iter()) {
        total += *p;
        if atom.get(axis).and_then(Value::as_f64).is_some_and(TreatmentArm::is_treated_indicator) {
            one += *p;
        }
    }
    if total > 0.0 { one / total } else { f64::NAN }
}

struct Replicated {
    record: SampledReplicateRecord,
    values: Option<(f64, Vec<f64>)>,
}

struct Bootstrap {
    records: Vec<SampledReplicateRecord>,
    effects: Vec<f64>,
    cells: Vec<Vec<f64>>,
}

struct Run<'a> {
    derivation: &'a RecoveryDerivation,
    evaluation: RecoveryEvaluation<'a>,
    input: &'a SampledObservationInput,
    layout: Layout,
    cells_of_row: Vec<usize>,
    treatment: VariableId,
    outcome: VariableId,
    config: &'a SampledRecoveryConfig,
    ctx: &'a ExecutionContext,
}

impl Run<'_> {
    fn tabulate(&self) -> Vec<u64> {
        let mut counts = vec![0u64; self.layout.cells];
        for cell in &self.cells_of_row {
            counts[*cell] += 1;
        }
        counts
    }

    /// Recover the whole law and the effect from one table of counts.
    fn recover(&mut self, counts: &[u64]) -> Result<(RecoveredLaw, f64), RecoveryError> {
        let total = counts.iter().sum::<u64>() as f64;
        let probabilities: Vec<f64> = counts.iter().map(|count| *count as f64 / total).collect();
        let query = self.derivation.query();
        let law = ExactDiscreteLaw::try_new(
            Arc::clone(&query.population),
            query.observed_regime,
            Vec::new(),
            self.layout.axes.clone(),
            probabilities,
            self.input.snapshot_id.as_str(),
            LawTolerance { absolute: self.config.normalization_tolerance, relative: 0.0 },
        )
        .map_err(|e| RecoveryError::new(RecoveryDetail::InvalidObservedLaw, e.to_string()))?;
        let recovered = self.evaluation.evaluate(&law, self.ctx)?;
        let binding = RecoveredEffectBinding::new(self.derivation, &recovered, self.ctx)?;
        let level_probability = |level| -> Result<f64, RecoveryError> {
            let request = Assignment::from_pairs([(self.treatment, Value::f64(level))]);
            let distribution =
                binding.evaluate(request, ExactEvaluationLimits::default(), self.ctx)?;
            Ok(outcome_one_probability(&distribution, self.outcome))
        };
        let treated = level_probability(self.config.treated_level)?;
        let control = level_probability(self.config.control_level)?;
        Ok((recovered, treated - control))
    }

    fn diagnostics(&self, counts: &[u64], recovered: &RecoveredLaw) -> SampledRecoveryDiagnostics {
        let rows = self.input.rows.len();
        let mut pattern_counts: Vec<(ObservationPattern, u64)> = counts
            .iter()
            .enumerate()
            .filter(|(_, count)| **count > 0)
            .map(|(cell, count)| (self.layout.pattern(cell), *count))
            .collect();
        pattern_counts.sort_unstable();
        let cells = recovered.law().probabilities();
        let total: f64 = cells.iter().sum();
        let min_cell = cells.iter().copied().fold(f64::INFINITY, f64::min);
        SampledRecoveryDiagnostics {
            rows,
            pattern_counts,
            min_complete_case_count: self
                .layout
                .complete
                .iter()
                .map(|cell| counts[*cell])
                .min()
                .unwrap_or(0),
            min_recovered_cell: min_cell,
            min_recovered_cell_count: min_cell * rows as f64,
            small_recovered_cells: cells
                .iter()
                .enumerate()
                .filter(|(_, p)| **p * (rows as f64) < self.config.small_cell_count)
                .map(|(index, _)| index)
                .collect(),
            recovered_total: total,
            normalization_defect: (total - 1.0).abs(),
            normalization_tolerance: self.config.normalization_tolerance,
        }
    }

    /// Draw one row-level bootstrap sample: `n` rows with replacement, every
    /// observed margin of the replicate computed from the same drawn rows.
    fn resample(&self, id: usize, counts: &mut [u64]) -> String {
        let rows = &self.input.rows;
        let n = to_u64(rows.len());
        let mut state = seed_mix(self.config.seed ^ mix64(to_u64(id).wrapping_add(1)));
        counts.fill(0);
        let mut digest = CanonicalWriter::new("sampled_recovery.selection.v1");
        digest.word(n);
        digest.word(to_u64(id));
        for _ in 0..rows.len() {
            let scaled = (u128::from(splitmix64(&mut state)) * u128::from(n)) >> 64;
            let draw = usize::try_from(scaled).unwrap_or(0);
            counts[self.cells_of_row[draw]] += 1;
            digest.word(rows[draw].id);
        }
        digest.finish_hex()
    }

    fn replicate(
        &mut self,
        id: usize,
        counts: &mut [u64],
    ) -> Result<Replicated, SampledRecoveryError> {
        if self.ctx.cancellation.is_cancelled() {
            return Err(cancelled());
        }
        let selection_digest = self.resample(id, counts);
        let record_id = u32::try_from(id).unwrap_or(u32::MAX);
        let failed = |failure: String, zero_patterns: Vec<ObservationPattern>| Replicated {
            record: SampledReplicateRecord {
                id: record_id,
                selection_digest: selection_digest.clone(),
                effect: None,
                failure: Some(failure),
                zero_patterns,
            },
            values: None,
        };
        let zero = self.layout.zero_complete_cells(counts);
        if !zero.is_empty() {
            return Ok(failed("zero_complete_case_cell".to_string(), zero));
        }
        match self.recover(counts) {
            Ok((recovered, effect)) if effect.is_finite() => Ok(Replicated {
                record: SampledReplicateRecord {
                    id: record_id,
                    selection_digest: selection_digest.clone(),
                    effect: Some(effect),
                    failure: None,
                    zero_patterns: Vec::new(),
                },
                values: Some((effect, recovered.law().probabilities().to_vec())),
            }),
            Ok(_) => Ok(failed("nonfinite_effect".to_string(), Vec::new())),
            Err(error) if error.detail == RecoveryDetail::Budget => Err(cancelled()),
            Err(error) => Ok(failed(error.to_string(), Vec::new())),
        }
    }

    fn jackknife(
        &mut self,
        counts: &[u64],
    ) -> Result<Vec<SampledJackknifeRecord>, SampledRecoveryError> {
        let mut records = Vec::new();
        let mut reduced = counts.to_vec();
        for (cell, count) in counts.iter().copied().enumerate().filter(|(_, n)| *n > 0) {
            if self.ctx.cancellation.is_cancelled() {
                return Err(cancelled());
            }
            reduced[cell] -= 1;
            let zero = self.layout.zero_complete_cells(&reduced);
            if !zero.is_empty() {
                return Err(unrecoverable(
                    zero,
                    "a delete-one-row table leaves a zero complete-case cell".into(),
                ));
            }
            let (_, effect) = self.recover(&reduced).map_err(|e| from_recovery(&e))?;
            if !effect.is_finite() {
                return Err(unrecoverable(Vec::new(), "nonfinite delete-one-row effect".into()));
            }
            records.push(SampledJackknifeRecord {
                pattern: self.layout.pattern(cell),
                multiplicity: count,
                effect,
            });
            reduced[cell] += 1;
        }
        records.sort_by_key(|r| r.pattern);
        Ok(records)
    }

    fn bootstrap(&mut self) -> Result<Bootstrap, SampledRecoveryError> {
        let mut out = Bootstrap {
            records: Vec::with_capacity(self.config.replicates),
            effects: Vec::new(),
            cells: Vec::new(),
        };
        let mut counts = vec![0; self.layout.cells];
        for id in 0..self.config.replicates {
            let replicated = self.replicate(id, &mut counts)?;
            out.records.push(replicated.record);
            if let Some((effect, cells)) = replicated.values {
                out.effects.push(effect);
                out.cells.push(cells);
            }
        }
        Ok(out)
    }
}

/// Hyndman–Fan type-7 quantile of a sorted sample: the rule the receipt names
/// (`midrank_exact_ties:type7:delete_one_row`) for the bootstrap endpoints.
fn type7_quantile(sorted: &[f64], p: f64) -> f64 {
    antecedent_stats::quantile_sorted(sorted, p, antecedent_stats::QuantileRule::Interpolated)
}

/// Sample covariance (divisor `n - 1`) of equal-length rows, row-major.
fn covariance(samples: &[Vec<f64>]) -> Vec<f64> {
    let n = samples.len();
    let cells = samples.first().map_or(0, Vec::len);
    let mut means = vec![0.0; cells];
    for sample in samples {
        for (mean, value) in means.iter_mut().zip(sample) {
            *mean += value / n as f64;
        }
    }
    let mut out = vec![0.0; cells * cells];
    for sample in samples {
        for i in 0..cells {
            for j in 0..cells {
                out[i * cells + j] += (sample[i] - means[i]) * (sample[j] - means[j]);
            }
        }
    }
    let divisor = (n.max(2) - 1) as f64;
    out.iter().map(|value| value / divisor).collect()
}

/// Efron (1987) `BCa` transformation. This is a `not_measured` candidate, not a
/// finite-sample coverage guarantee. Failures and unresolved tails are refused.
fn bca_receipt(
    point: f64,
    samples: &[f64],
    jackknife: Vec<SampledJackknifeRecord>,
) -> Result<SampledBcaReceipt, SampledRecoveryError> {
    let unsupported = |message| refusal(SampledRecoveryDetail::UnrecoverablePattern, message);
    let n: u64 = jackknife.iter().map(|r| r.multiplicity).sum();
    let mean = jackknife.iter().map(|r| r.effect * r.multiplicity as f64).sum::<f64>() / n as f64;
    let squared =
        jackknife.iter().map(|r| (mean - r.effect).powi(2) * r.multiplicity as f64).sum::<f64>();
    let cubed =
        jackknife.iter().map(|r| (mean - r.effect).powi(3) * r.multiplicity as f64).sum::<f64>();
    if !squared.is_finite() || squared <= 0.0 {
        return Err(unsupported("degenerate BCa jackknife"));
    }
    let acceleration = cubed / (6.0 * squared.powf(1.5));
    let below = samples.iter().filter(|x| **x < point).count();
    let ties = samples
        .iter()
        .filter(|x| (**x).partial_cmp(&point) == Some(std::cmp::Ordering::Equal))
        .count();
    let rank = (below as f64 + 0.5 * ties as f64) / samples.len() as f64;
    if !(0.0..1.0).contains(&rank) || rank == 0.0 {
        return Err(unsupported("BCa bias rank is on a boundary"));
    }
    let bias_correction = norm_inv(rank);
    let mut adjusted_probabilities = [0.0; 2];
    for (index, tail) in [0.025, 0.975].into_iter().enumerate() {
        let z = bias_correction + norm_inv(tail);
        let denominator = 1.0 - acceleration * z;
        if !denominator.is_finite() || denominator <= 0.0 {
            return Err(unsupported("BCa transformation reaches a pole"));
        }
        let p = norm_cdf(bias_correction + z / denominator);
        let resolution = 1.0 / (samples.len() + 1) as f64;
        if !p.is_finite() || !(resolution..=1.0 - resolution).contains(&p) {
            return Err(unsupported(
                "BCa adjusted tail is unresolved by the frozen bootstrap budget",
            ));
        }
        adjusted_probabilities[index] = p;
    }
    if !acceleration.is_finite() || adjusted_probabilities[0] >= adjusted_probabilities[1] {
        return Err(unsupported("invalid BCa adjusted probabilities"));
    }
    Ok(SampledBcaReceipt { bias_correction, acceleration, adjusted_probabilities, jackknife })
}

fn too_many_failed(records: &[SampledReplicateRecord], failed: usize) -> SampledRecoveryError {
    let patterns: BTreeSet<ObservationPattern> =
        records.iter().flat_map(|r| r.zero_patterns.iter().copied()).collect();
    SampledRecoveryError {
        detail: SampledRecoveryDetail::TooManyFailedReplicates,
        message: format!(
            "{failed} of {} bootstrap replicates failed jointly (a zero complete-case cell or \
             a refused recovery), above the allowed fraction",
            records.len()
        ),
        patterns: patterns.into_iter().collect(),
        recovery: None,
    }
}

/// Estimate the whole recovered law and effect from observation-pattern rows and
/// form the requested whole-method interval.
///
/// # Errors
///
/// `sampled_recovery.unrecoverable_pattern` for a zero complete-case cell (the
/// offending patterns are retained) or a refused exact recovery,
/// `sampled_recovery.too_many_failed_replicates`,
/// `sampled_recovery.bounds_exceeded`, `sampled_recovery.invalid_input` and
/// `sampled_recovery.cancelled`.
pub fn estimate_sampled_recovery(
    derivation: &RecoveryDerivation,
    input: &SampledObservationInput,
    config: &SampledRecoveryConfig,
    ctx: &ExecutionContext,
) -> Result<SampledRecoveryResult, SampledRecoveryError> {
    validate_config(config)?;
    let (treatment, outcome) = effect_variables(derivation)?;
    let layout = Layout::new(derivation.query(), ctx)?;
    let _rows = check_input(derivation, input, &layout, config, ctx)?;
    let cells_of_row = input.rows.iter().map(|row| layout.cell(row.pattern)).collect();
    let mut run = Run {
        derivation,
        evaluation: RecoveryEvaluation::new(derivation),
        input,
        layout,
        cells_of_row,
        treatment,
        outcome,
        config,
        ctx,
    };
    let counts = run.tabulate();
    let zero = run.layout.zero_complete_cells(&counts);
    if !zero.is_empty() {
        let message = format!(
            "{} complete-case pattern(s) have zero count: the recovery formula divides by a \
             margin that contains them",
            zero.len()
        );
        return Err(unrecoverable(zero, message));
    }
    let (recovered_law, effect) = run.recover(&counts).map_err(|e| from_recovery(&e))?;
    if !effect.is_finite() {
        return Err(unrecoverable(Vec::new(), "the recovered effect is not finite".to_string()));
    }
    let diagnostics = run.diagnostics(&counts, &recovered_law);
    // Validate every delete-one domain before spending the bootstrap budget.
    let jackknife = run.jackknife(&counts)?;
    let boot = run.bootstrap()?;
    let failed = boot.records.len() - boot.effects.len();
    if boot.effects.len() < 2
        || failed as f64 / boot.records.len() as f64 > config.max_failed_fraction
    {
        return Err(too_many_failed(&boot.records, failed));
    }
    let mut sorted = boot.effects.clone();
    sorted.sort_by(f64::total_cmp);
    let corrected = bca_receipt(effect, &boot.effects, jackknife)?;
    let probabilities = corrected.adjusted_probabilities;
    let bca = Some(corrected);
    let interval = SampledEffectInterval {
        level: SAMPLED_RECOVERY_INTERVAL_LEVEL,
        lower: type7_quantile(&sorted, probabilities[0]),
        upper: type7_quantile(&sorted, probabilities[1]),
        calibration: sampled_recovery_calibration(),
    };
    let mut receipt = SampledRecoveryReceipt {
        snapshot_id: input.snapshot_id.clone(),
        rows: input.rows.len(),
        derivation_identity: derivation.identity(),
        input_digest: input_digest(input),
        config: *config,
        point_effect: effect,
        interval,
        replicates: boot.records,
        bca,
        receipt_digest: String::new(),
    };
    receipt.receipt_digest = receipt.recompute_digest();
    let effect_standard_error = antecedent_stats::sample_std(&boot.effects);
    Ok(SampledRecoveryResult {
        recovered_cells: recovered_law.law().probabilities().len(),
        recovered_cell_covariance: covariance(&boot.cells),
        recovered_law,
        effect,
        diagnostics,
        interval,
        replicate_effects: boot.effects,
        failed_replicates: failed,
        effect_standard_error,
        receipt,
    })
}

/// Rerun a stored sampled recovery from its inputs and refuse unless the rerun
/// reproduces the stored receipt digest bit for bit. The configuration (seed
/// included) is the receipt's own.
///
/// # Errors
///
/// `sampled_recovery.receipt_mismatch` when the stored digest does not recompute
/// or the rerun differs; any refusal of [`estimate_sampled_recovery`].
pub fn replay_sampled_recovery(
    derivation: &RecoveryDerivation,
    input: &SampledObservationInput,
    expected: &SampledRecoveryReceipt,
    ctx: &ExecutionContext,
) -> Result<SampledRecoveryResult, SampledRecoveryError> {
    if (expected.config.interval_method == SampledIntervalMethod::Bca) != expected.bca.is_some() {
        return Err(refusal(
            SampledRecoveryDetail::ReceiptMismatch,
            "interval method and BCa receipt disagree",
        ));
    }
    if !expected.verify_digest() {
        return Err(refusal(
            SampledRecoveryDetail::ReceiptMismatch,
            "the stored receipt digest does not recompute from its fields",
        ));
    }
    let result = estimate_sampled_recovery(derivation, input, &expected.config, ctx)?;
    // Legacy v1 receipt fingerprints did not include failure text. Preserve their
    // digest format, but compare every replayed field as well.
    if result.receipt != *expected {
        return Err(refusal(
            SampledRecoveryDetail::ReceiptMismatch,
            "the rerun does not reproduce the stored receipt (changed pattern, snapshot, \
             derivation, seed or interval)",
        ));
    }
    Ok(result)
}

#[cfg(test)]
mod bca_tests {
    use super::*;

    fn jack(values: &[f64]) -> Vec<SampledJackknifeRecord> {
        values
            .iter()
            .enumerate()
            .map(|(i, effect)| SampledJackknifeRecord {
                pattern: ObservationPattern {
                    responses: 0,
                    proxies: 0,
                    fully: u8::try_from(i).unwrap(),
                },
                multiplicity: 1,
                effect: *effect,
            })
            .collect()
    }

    #[test]
    fn bca_midrank_ties_and_domain_refusals_are_explicit() {
        let samples: Vec<f64> = (0..2000).map(|i| f64::from(i % 3) - 1.0).collect();
        let bca = bca_receipt(0.0, &samples, jack(&[-1.0, 0.0, 1.0])).unwrap();
        // 667 below + half of 667 tied; never silently strict-less z0.
        assert!((bca.bias_correction - norm_inv((667.0 + 0.5 * 667.0) / 2000.0)).abs() < 1e-12);
        assert!(bca.acceleration.abs() < f64::EPSILON);
        assert!(bca_receipt(0.0, &samples, jack(&[1.0, 1.0])).is_err());
        assert!(bca_receipt(-2.0, &samples, jack(&[-1.0, 0.0, 1.0])).is_err());
        assert!(bca_receipt(2.0, &samples, jack(&[-1.0, 0.0, 1.0])).is_err());
        // A resolvable bias rank alone does not ensure adjusted tails resolve.
        let tail: Vec<f64> = (0..2000).map(f64::from).collect();
        assert!(bca_receipt(1.5, &tail, jack(&[-1.0, 0.0, 1.0])).is_err());
    }
}

#[cfg(test)]
mod digest_tests {
    use super::*;

    #[test]
    fn input_digest_is_the_canonical_stream_of_snapshot_ids_and_patterns() {
        // Golden vector: BLAKE3 over the tag, the snapshot id, the row count, then each row's
        // id word and its three pattern masks as length-prefixed bytes.
        let pattern = ObservationPattern { responses: 1, proxies: 1, fully: 2 };
        let input = SampledObservationInput {
            snapshot_id: "snap".to_string(),
            rows: vec![ObservationRow { id: 7, pattern }, ObservationRow { id: 9, pattern }],
        };
        let mut writer = CanonicalWriter::new("sampled_recovery.input.v1");
        writer.text("snap").word(2);
        for id in [7u64, 9] {
            writer.word(id).bytes(&[1, 1, 2]);
        }
        let expected = writer.finish_hex();
        assert_eq!(input_digest(&input), expected);
        let mut other = input.clone();
        other.rows[1].id = 10;
        assert_ne!(input_digest(&other), expected);
        assert_eq!(expected, "4228b6b0d6d24cee0ec11fa8fa1cef9ef555fa0c88c3d07a1fec07a8d9986153");
    }

    fn sampled_receipt_fixture() -> SampledRecoveryReceipt {
        SampledRecoveryReceipt {
            snapshot_id: "snap".to_string(),
            rows: 4,
            derivation_identity: "deriv".to_string(),
            input_digest: "in".to_string(),
            config: SampledRecoveryConfig {
                normalization_tolerance: 0.25,
                ..SampledRecoveryConfig::bca(99)
            },
            point_effect: 0.4,
            interval: SampledEffectInterval {
                level: 0.95,
                lower: 0.1,
                upper: 0.7,
                calibration: sampled_recovery_calibration(),
            },
            replicates: vec![
                SampledReplicateRecord {
                    id: 0,
                    selection_digest: "sel0".to_string(),
                    effect: Some(0.4),
                    failure: None,
                    zero_patterns: Vec::new(),
                },
                SampledReplicateRecord {
                    id: 1,
                    selection_digest: "sel1".to_string(),
                    effect: None,
                    failure: Some("zero cell".to_string()),
                    zero_patterns: vec![ObservationPattern { responses: 1, proxies: 0, fully: 1 }],
                },
            ],
            bca: Some(SampledBcaReceipt {
                bias_correction: 0.1,
                acceleration: -0.2,
                adjusted_probabilities: [0.025, 0.975],
                jackknife: vec![SampledJackknifeRecord {
                    pattern: ObservationPattern { responses: 3, proxies: 1, fully: 2 },
                    multiplicity: 4,
                    effect: 0.35,
                }],
            }),
            receipt_digest: String::new(),
        }
    }

    #[cfg(test)]
    #[test]
    fn fa7_sampled_receipt_replicate_roles() {
        let mut seen = std::collections::HashSet::new();
        for m in 0..32 {
            let mut r = sampled_receipt_fixture();
            if m & 1 != 0 {
                r.replicates.reverse();
            }
            if m & 2 != 0 {
                let (l, h) = r.replicates.split_at_mut(1);
                std::mem::swap(&mut l[0].selection_digest, &mut h[0].selection_digest);
            }
            let jk = &mut r.bca.as_mut().unwrap().jackknife;
            let mut other = jk[0].clone();
            other.effect = 0.25;
            other.pattern.responses = 1;
            jk.push(other);
            if m & 4 != 0 {
                jk.reverse();
            }
            if m & 8 != 0 {
                jk[0].multiplicity += 1;
            }
            if m & 16 != 0 {
                let (l, h) = jk.split_at_mut(1);
                std::mem::swap(&mut l[0].effect, &mut h[0].effect);
            }
            assert!(seen.insert(r.recompute_digest()));
        }
    }
    #[test]
    fn receipt_digest_matches_the_independent_derivation() {
        // Golden vector derived in Python from the documented framing (tags, length-prefixed
        // text and byte masks, little-endian words and real bit patterns) and a from-scratch
        // BLAKE3 (`tests/oracle_data/sampled_receipt_digest_reference.py`). The interval
        // calibration text is part of the framing: the status was renamed from `unmeasured`
        // to `not_measured`, and the reference reproduces the earlier vector for the old text
        // and this one for the current text.
        let receipt = sampled_receipt_fixture();
        assert_eq!(
            receipt.recompute_digest(),
            "f431887cf34ec45b0cd19426814494b847d938c617e1e3d014e96136c6cfa9d8"
        );
    }
}

#[cfg(test)]
#[test]
fn fa7_sampled_input_row_roles() {
    let mut seen = std::collections::HashSet::new();
    for m in 0..16 {
        let row = |id, bit| ObservationRow {
            id,
            pattern: ObservationPattern {
                responses: if m & bit == 0 { 1 } else { 2 },
                proxies: 1,
                fully: 2,
            },
        };
        let mut rows = vec![row(7, 1), row(9, 2)];
        if m & 4 != 0 {
            rows.reverse();
        }
        if m & 8 != 0 {
            rows.push(rows[0].clone());
        }
        assert!(
            seen.insert(input_digest(&SampledObservationInput { snapshot_id: "s".into(), rows }))
        );
    }
}
