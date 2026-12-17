//! Dependence-preserving sampling interval for the finite action sequence.
//!
//! Observations of one repeated unit share that unit's dependence, so the
//! interval resamples whole units: every complete history of a drawn unit moves
//! together, unit and time identities stay stable and are recorded, and the
//! entire prepared sequence estimator is re-run on each replicate (no row-IID
//! fallback). Replicate ids and unit-selection digests are deterministic
//! functions of the seed and the panel identity so a consumer can replay them.
//!
//! The separately named `bootstrap_studentized` candidate is restricted to
//! original native response/effect estimators with an exact balanced-unit score
//! derivation: identical positive binary history multiplicities make all fitted
//! covariate weights and denominators invariant under unit resampling. Thus
//! `theta = mean(z_i)`, and `SE² = sum((z_i - mean(z))²)/(n(n-1))`. Every bootstrap
//! draw still refits the original estimator, checks its equality to the selected
//! unit-score mean, and uses its own selected-score SE. Equal-tailed quantiles of
//! `(theta* - theta)/SE*` are inverted as `theta - q_upper SE, theta - q_lower SE`.
//! This follows the bootstrap-t construction discussed by Hall (1988),
//! <https://doi.org/10.1214/aos/1176350933>. It is neither a symmetric-interval
//! higher-order claim nor a finite-sample guarantee; lattice, degenerate,
//! unbalanced and unsupported designs need their own methods/evidence.
//!
//! The interval is reported with a calibration annotation resolved from
//! [`DependentInterval::calibration_basis`]; calibration never withholds it. Its
//! bootstrap-t scores, standard errors, pivots and endpoints are checked against a
//! multiprecision construction in `temporal_dependent_interval_reference.rs`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use antecedent_core::{CanonicalWriter, ExecutionContext, reason_code};

use crate::error::EstimationError;
use crate::splitmix::{seed_mix, splitmix64};

/// Retired replicate cap. The replicate count is bounded by the execution's fit work
/// limit and memory limit instead (see `charge_interval_work`); this value is no longer read.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: the replicate count is bounded by the execution budget"
)]
pub const INTERVAL_MAX_REPLICATES: usize = 2000;
/// Fewest replicates an interval may use.
pub const INTERVAL_MIN_REPLICATES: usize = 20;
/// Retired unit cap. The panel size is bounded by the execution's fit work limit and
/// memory limit instead; this value is no longer read.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: the panel size is bounded by the execution budget"
)]
pub const INTERVAL_MAX_UNITS: usize = 100_000;
/// Fewest repeated units an interval is attempted with by default.
pub(crate) const DEFAULT_MIN_UNITS: usize = 20;
/// Inference claim of this engine: dependence is preserved, coverage is not measured.
pub const INTERVAL_CLAIM: &str = "dependence_preserving_calibration_not_measured";
/// The calibration state of the dependent-interval unit.
#[must_use]
pub fn interval_calibration_status() -> &'static str {
    antecedent_io_core::unit_calibration::capability("temporal.temporal_dependent_interval")
}

/// Detail: unit ownership, time order or dependence is absent or incompatible.
pub(crate) const TEMPORAL_INTERVAL_UNKNOWN_UNITS: &str =
    antecedent_core::reason_details::temporal_interval::UNKNOWN_UNITS;
/// Detail: too few repeated units for a dependent interval.
pub const TEMPORAL_INTERVAL_TOO_FEW_UNITS: &str =
    antecedent_core::reason_details::temporal_interval::TOO_FEW_UNITS;
/// Detail: a history the estimator needs has no support.
pub const TEMPORAL_INTERVAL_UNSUPPORTED_HISTORY: &str =
    antecedent_core::reason_details::temporal_interval::UNSUPPORTED_HISTORY;
/// Detail: more replicates than the retired cap (no longer returned; the work limit refuses).
pub const TEMPORAL_INTERVAL_TOO_MANY_REPLICATES: &str =
    antecedent_core::reason_details::temporal_interval::TOO_MANY_REPLICATES;
/// Refusal detail: the studentized request exceeds the fit work limit.
pub(crate) const TEMPORAL_INTERVAL_EXECUTION_BUDGET_EXCEEDED: &str =
    antecedent_core::reason_details::temporal_interval::EXECUTION_BUDGET_EXCEEDED;

fn unknown_units(message: impl AsRef<str>) -> EstimationError {
    EstimationError::refused_detail(
        reason_code!("route_not_supported"),
        TEMPORAL_INTERVAL_UNKNOWN_UNITS,
        message,
    )
}

fn unsupported_history(message: impl AsRef<str>) -> EstimationError {
    EstimationError::refused_detail(
        reason_code!("route_not_supported"),
        TEMPORAL_INTERVAL_UNSUPPORTED_HISTORY,
        message,
    )
}

/// One complete history of a unit over `H` steps: the initial state, the first
/// action, then for every later step its covariate and action, and the outcome
/// after the last action, observed at `time_id`. With two steps the coordinates
/// in time order are `s0, a1, l2, a2, y`.
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceHistory {
    /// Stable id of the period (window) the history starts at.
    pub time_id: u64,
    /// Pre-action state level.
    pub s0: u32,
    /// Action level of each step, in time order; one per step.
    pub actions: Vec<u32>,
    /// Covariate level observed before the action of each step after the first:
    /// one fewer than the actions.
    pub covariates: Vec<u32>,
    /// Outcome after the last action.
    pub y: f64,
}

impl SequenceHistory {
    /// A complete history of the two-step sequence.
    #[must_use]
    pub fn two_step(time_id: u64, s0: u32, a1: u32, l2: u32, a2: u32, y: f64) -> Self {
        Self { time_id, s0, actions: vec![a1, a2], covariates: vec![l2], y }
    }

    /// The number of steps.
    #[must_use]
    pub fn horizon(&self) -> usize {
        self.actions.len()
    }

    /// Whether the history has at least one step and one covariate per step after
    /// the first.
    #[must_use]
    pub fn is_well_formed(&self) -> bool {
        !self.actions.is_empty() && self.covariates.len() + 1 == self.actions.len()
    }

    /// The levels before the outcome in time order: the state, the first action,
    /// then each later step's covariate and action.
    pub fn coordinates(&self) -> impl Iterator<Item = u32> + '_ {
        std::iter::once(self.s0).chain(self.actions.iter().enumerate().flat_map(
            move |(step, &action)| {
                step.checked_sub(1)
                    .and_then(|later| self.covariates.get(later))
                    .copied()
                    .into_iter()
                    .chain(std::iter::once(action))
            },
        ))
    }
}

/// Every complete history of one repeated unit; they are resampled together.
#[derive(Clone, Debug, PartialEq)]
pub struct UnitHistories {
    /// Stable unit id.
    pub unit_id: u64,
    /// The unit's complete histories, strictly increasing in `time_id`.
    pub histories: Vec<SequenceHistory>,
}

/// Domain tag of the panel identity.
const PANEL_DIGEST_TAG: &str = "antecedent.estimate.temporal_dependent_interval.panel";
/// Domain tag of the replicate id (the stream key of one resample).
const REPLICATE_ID_TAG: &str = "antecedent.estimate.temporal_dependent_interval.replicate_id";
/// Domain tag of the digest of one replicate's drawn units.
const SELECTION_DIGEST_TAG: &str = "antecedent.estimate.temporal_dependent_interval.selection";
/// Domain tag of the digest over every replicate of an interval.
const REPLICATE_SET_TAG: &str = "antecedent.estimate.temporal_dependent_interval.replicate_set";

/// A snapshot of repeated units with their complete histories.
#[derive(Clone, Debug)]
pub struct TemporalUnitPanel {
    snapshot_id: String,
    units: Vec<UnitHistories>,
    digest: u64,
}

impl TemporalUnitPanel {
    /// Declare a panel. `units` is `None` when no unit map was supplied.
    ///
    /// # Errors
    /// `route_not_supported` / `temporal_interval.unknown_units` for an absent unit
    /// map or snapshot id, duplicate unit ids, a unit without histories, a
    /// non-finite outcome or a unit whose time ids are not strictly increasing;
    /// (the panel size is bounded at interval time by the execution's work limit).
    pub fn new(
        snapshot_id: impl Into<String>,
        units: Option<Vec<UnitHistories>>,
    ) -> Result<Self, EstimationError> {
        let snapshot_id = snapshot_id.into();
        let Some(units) = units else {
            return Err(unknown_units(
                "no unit map was supplied; row-level independence is not assumed",
            ));
        };
        if snapshot_id.is_empty() {
            return Err(unknown_units("the panel has no snapshot id"));
        }
        let mut seen = BTreeSet::new();
        let mut horizon: Option<usize> = None;
        let mut digest = CanonicalWriter::new(PANEL_DIGEST_TAG);
        digest.text(&snapshot_id);
        for unit in &units {
            if !seen.insert(unit.unit_id) {
                return Err(unknown_units(format!("unit id {} appears twice", unit.unit_id)));
            }
            if unit.histories.is_empty() {
                return Err(unknown_units(format!(
                    "unit {} has no complete history",
                    unit.unit_id
                )));
            }
            digest.word(unit.unit_id);
            let mut previous: Option<u64> = None;
            for history in &unit.histories {
                if previous.is_some_and(|p| history.time_id <= p) {
                    return Err(unknown_units(format!(
                        "unit {} has time ids that are not strictly ordered",
                        unit.unit_id
                    )));
                }
                if !history.is_well_formed()
                    || *horizon.get_or_insert(history.horizon()) != history.horizon()
                {
                    return Err(unknown_units(format!(
                        "unit {} has a history whose steps are malformed or differ from the \
                         panel's other histories",
                        unit.unit_id
                    )));
                }
                if !history.y.is_finite() {
                    return Err(unknown_units(format!(
                        "unit {} has a non-finite outcome",
                        unit.unit_id
                    )));
                }
                previous = Some(history.time_id);
                digest.word(history.time_id);
                for coordinate in history.coordinates() {
                    digest.word(u64::from(coordinate));
                }
                digest.word(history.y.to_bits());
            }
        }
        Ok(Self { snapshot_id, units, digest: crate::util::canonical_word(&digest) })
    }

    /// Snapshot id.
    #[must_use]
    pub fn snapshot_id(&self) -> &str {
        &self.snapshot_id
    }

    /// The units, in declared order.
    #[must_use]
    pub fn units(&self) -> &[UnitHistories] {
        &self.units
    }

    /// Number of units.
    #[must_use]
    pub fn unit_count(&self) -> usize {
        self.units.len()
    }

    /// The number of steps every history of the panel has, or `None` for a panel
    /// without histories.
    #[must_use]
    pub fn horizon(&self) -> Option<usize> {
        self.units.iter().find_map(|u| u.histories.first()).map(SequenceHistory::horizon)
    }

    /// Number of complete histories over all units.
    #[must_use]
    pub fn history_count(&self) -> usize {
        self.units.iter().map(|u| u.histories.len()).sum()
    }

    /// Identity of the snapshot, every unit id, every time id and every value.
    #[must_use]
    pub const fn digest(&self) -> u64 {
        self.digest
    }
}

/// Why a conditional response could not be formed from histories.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResponseGap {
    /// No history has this initial state with the first action.
    NoState,
    /// The cell of this covariate level, observed before the action of `step`,
    /// has no history that follows the sequence through that step.
    NoCell { step: usize, covariate: u32 },
}

/// One pass of counts over histories for a fixed action sequence.
///
/// For step `k` (indexed from one) the counts are keyed by the path
/// `(s0, l_2, ..., l_k)` of the state and the covariates before the step's action.
/// `reached[k - 1]` counts the histories whose first `k - 1` actions follow the
/// sequence (every history at step one); `followed[k - 1]` counts those whose
/// first `k` actions follow it, with the sum of their outcomes.
#[derive(Debug, Default)]
pub(crate) struct SequenceTallies {
    reached: Vec<BTreeMap<Vec<u32>, u64>>,
    followed: Vec<BTreeMap<Vec<u32>, (u64, f64)>>,
    total: u64,
}

fn bump(counts: &mut BTreeMap<Vec<u32>, u64>, path: &[u32]) {
    if let Some(n) = counts.get_mut(path) {
        *n += 1;
    } else {
        counts.insert(path.to_vec(), 1);
    }
}

fn bump_outcome(counts: &mut BTreeMap<Vec<u32>, (u64, f64)>, path: &[u32], y: f64) {
    if let Some(entry) = counts.get_mut(path) {
        entry.0 += 1;
        entry.1 += y;
    } else {
        // A first outcome is added to zero, as an accumulating entry would.
        counts.insert(path.to_vec(), (1, 0. + y));
    }
}

impl SequenceTallies {
    fn with_steps(steps: usize) -> Self {
        Self {
            reached: (0..steps).map(|_| BTreeMap::new()).collect(),
            followed: (0..steps).map(|_| BTreeMap::new()).collect(),
            total: 0,
        }
    }

    pub(crate) fn of(units: &[&UnitHistories], sequence: &[u32]) -> Self {
        let mut tallies = Self::with_steps(sequence.len());
        let mut path = Vec::new();
        for history in units.iter().flat_map(|u| u.histories.iter()) {
            path_of(history, &mut path);
            tallies.observe(history, sequence, &path);
        }
        tallies
    }

    fn observe(&mut self, history: &SequenceHistory, sequence: &[u32], path: &[u32]) {
        let steps = sequence.len();
        // A history of another horizon is not a history of this sequence.
        if steps == 0 || history.actions.len() != steps || path.len() != steps {
            return;
        }
        self.total += 1;
        // How many leading actions of the history follow the sequence.
        let following = history
            .actions
            .iter()
            .zip(sequence)
            .take_while(|(taken, wanted)| taken == wanted)
            .count();
        for step in 0..steps {
            let key = &path[..=step];
            if following >= step {
                bump(&mut self.reached[step], key);
            }
            if following > step {
                if step + 1 == steps {
                    bump_outcome(&mut self.followed[step], key, history.y);
                } else {
                    bump_outcome(&mut self.followed[step], key, 0.);
                }
            }
        }
    }

    pub(crate) fn of_many(units: &[&UnitHistories], sequences: &[Vec<u32>]) -> Vec<Self> {
        if sequences.is_empty() {
            return Vec::new();
        }
        let mut tallies = sequences.iter().map(|s| Self::with_steps(s.len())).collect::<Vec<_>>();
        let mut path = Vec::new();
        for history in units.iter().flat_map(|u| &u.histories) {
            path_of(history, &mut path);
            for (tally, sequence) in tallies.iter_mut().zip(sequences) {
                tally.observe(history, sequence, &path);
            }
        }
        tallies
    }

    /// Share of all histories that start in `s0` (the observed initial-state law).
    #[allow(clippy::cast_precision_loss, reason = "counts are far below 2^53")]
    pub(crate) fn observed_state_mass(&self, s0: u32) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        let at_state = self.reached.first().and_then(|states| states.get(&[s0][..]));
        at_state.copied().unwrap_or(0) as f64 / self.total as f64
    }

    /// Observed initial states, ascending.
    pub(crate) fn observed_states(&self) -> Vec<u32> {
        self.reached.first().map_or_else(Vec::new, |states| {
            states.keys().filter_map(|path| path.first().copied()).collect()
        })
    }

    /// Response of the whole sequence given the initial state `s0`:
    /// `sum_l P(l_2 | s0, a_1) ... sum_l P(l_H | ..., a_{H-1}) E[y | ..., l_H, a_H]`,
    /// read from the histories. With two steps this is
    /// `sum_l P(l | s0, a_1) E[y | s0, a_1, l, a_2]`.
    pub(crate) fn response(&self, s0: u32) -> Result<f64, ResponseGap> {
        let started = self
            .followed
            .first()
            .and_then(|states| states.get(&[s0][..]))
            .is_some_and(|(n, _)| *n > 0);
        if !started {
            return Err(ResponseGap::NoState);
        }
        self.conditional(&mut vec![s0])
    }

    /// The response given the path `(s0, l_2, ..., l_k)`, whose first `k` actions follow
    /// the sequence.
    #[allow(clippy::cast_precision_loss, reason = "counts are far below 2^53")]
    fn conditional(&self, path: &mut Vec<u32>) -> Result<f64, ResponseGap> {
        let step = path.len() - 1;
        if step + 1 == self.followed.len() {
            return match self.followed[step].get(path.as_slice()) {
                Some(&(n, sum)) if n > 0 => Ok(sum / n as f64),
                _ => Err(ResponseGap::NoCell {
                    step: step + 1,
                    covariate: path.last().copied().unwrap_or(0),
                }),
            };
        }
        let parent = self.followed[step].get(path.as_slice()).map_or(0, |(n, _)| *n);
        if parent == 0 {
            return Err(ResponseGap::NoCell {
                step: step + 1,
                covariate: path.last().copied().unwrap_or(0),
            });
        }
        let mut lower = path.clone();
        lower.push(0);
        let mut upper = path.clone();
        upper.push(u32::MAX);
        let children = self.reached[step + 1]
            .range(lower..=upper)
            .map(|(child, &n)| (child[step + 1], n))
            .collect::<Vec<_>>();
        let mut total = 0.0;
        for (covariate, n_covariate) in children {
            path.push(covariate);
            let response = self.conditional(path);
            path.pop();
            total += (n_covariate as f64 / parent as f64) * response?;
        }
        Ok(total)
    }
}

/// The path `(s0, l_2, ..., l_H)` of a history: its state then its covariates.
fn path_of(history: &SequenceHistory, path: &mut Vec<u32>) {
    path.clear();
    path.push(history.s0);
    path.extend(&history.covariates);
}

/// One prepared whole estimator of a scalar sequence quantity, re-run
/// unchanged on every unit-resampled replicate.
pub trait TemporalEstimator {
    /// Typed estimand label; an interval carries it so it cannot be relabeled.
    fn label(&self) -> &'static str;

    /// Estimate from `units` (a resample may repeat a unit).
    ///
    /// # Errors
    /// A refusal when a history the estimator needs has no support.
    fn estimate(&self, units: &[&UnitHistories]) -> Result<f64, EstimationError>;

    /// Checked estimator-specific exact unit scores for a balanced binary panel.
    /// The default declines studentization. Advanced Rust implementations may
    /// override this hook, but the result remains `not_measured`; an override does
    /// not grant the closed checked-adapter or replay-artifact scope.
    /// # Errors
    /// A certified implementation refuses incompatible balance/support.
    fn balanced_unit_scores(
        &self,
        _units: &[&UnitHistories],
        _ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Option<Vec<f64>>, EstimationError> {
        Ok(None)
    }
}

/// The sequence response averaged over the panel's own observed initial-state law.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObservedStateSequence {
    /// The action of each step.
    pub sequence: Vec<u32>,
}

impl ObservedStateSequence {
    /// Estimand label.
    pub const LABEL: &'static str = "observed_initial_state";
}

impl TemporalEstimator for ObservedStateSequence {
    fn balanced_unit_scores(
        &self,
        units: &[&UnitHistories],
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Option<Vec<f64>>, EstimationError> {
        balanced_linear_unit_scores(self, units, ctx)
    }

    fn label(&self) -> &'static str {
        Self::LABEL
    }

    fn estimate(&self, units: &[&UnitHistories]) -> Result<f64, EstimationError> {
        let tallies = SequenceTallies::of(units, &self.sequence);
        let mut total = 0.0;
        for s0 in tallies.observed_states() {
            let response = tallies.response(s0).map_err(|gap| {
                unsupported_history(format!("observed initial state {s0}: {gap:?}"))
            })?;
            total += tallies.observed_state_mass(s0) * response;
        }
        Ok(total)
    }
}

/// Closed native estimator family with an exact balanced-unit score derivation.
/// This wrapper accepts original checked query types, never arbitrary callbacks.
#[derive(Clone, Debug)]
pub enum BalancedTemporalEstimator {
    /// Original observed-state response.
    Observed(ObservedStateSequence),
    /// Original fixed-state response.
    Fixed(crate::temporal_initial_state::FixedStateQuery),
    /// Original fixed-target marginalized response.
    Marginalized(crate::temporal_initial_state::MarginalizedQuery),
}
impl TemporalEstimator for BalancedTemporalEstimator {
    fn label(&self) -> &'static str {
        match self {
            Self::Observed(q) => q.label(),
            Self::Fixed(q) => q.label(),
            Self::Marginalized(q) => q.label(),
        }
    }
    fn estimate(&self, units: &[&UnitHistories]) -> Result<f64, EstimationError> {
        match self {
            Self::Observed(q) => q.estimate(units),
            Self::Fixed(q) => q.estimate(units),
            Self::Marginalized(q) => q.estimate(units),
        }
    }
    fn balanced_unit_scores(
        &self,
        units: &[&UnitHistories],
        ctx: &ExecutionContext,
    ) -> Result<Option<Vec<f64>>, EstimationError> {
        balanced_linear_unit_scores(self, units, ctx)
    }
}

/// Exact linear scores for the original finite-history estimators only.
/// Every unit must contain the same positive multiplicity of all `4^H` binary
/// histories of `H` steps (sixteen with two). Then fixed target weights, covariate
/// probabilities and denominators
/// are invariant to unit resampling, and the estimator is the mean of unit scores.
/// This public helper does not establish the score derivation for an arbitrary
/// callback. The checked adapter and artifact consumer use original native
/// estimators and independently replay their scores.
/// # Errors
/// Unequal/nonbinary/incomplete histories, or unsupported unit fits.
pub fn balanced_linear_unit_scores<E: TemporalEstimator + ?Sized>(
    estimator: &E,
    units: &[&UnitHistories],
    ctx: &ExecutionContext,
) -> Result<Option<Vec<f64>>, EstimationError> {
    let histogram = |unit: &UnitHistories| {
        let mut cells = BTreeMap::new();
        for h in &unit.histories {
            *cells.entry(h.coordinates().collect::<Vec<_>>()).or_insert(0_usize) += 1;
        }
        cells
    };
    let Some(first) = units.first() else {
        return Err(unsupported_history("empty unit-score panel"));
    };
    let expected = histogram(first);
    // Every binary assignment of the state, the actions and the covariates.
    let complete = expected.keys().next().is_some_and(|cell| {
        u32::try_from(cell.len())
            .ok()
            .and_then(|width| 1_usize.checked_shl(width))
            .is_some_and(|cells| cells == expected.len())
    });
    if !complete
        || expected.keys().flatten().any(|&level| level > 1)
        || units.iter().any(|unit| histogram(unit) != expected)
    {
        return Err(EstimationError::refused_detail(
            reason_code!("route_not_supported"),
            antecedent_core::reason_details::temporal_interval::STUDENTIZED_UNBALANCED,
            "exact unit scores require identical complete binary history multiplicities",
        ));
    }
    units
        .iter()
        .map(|unit| {
            crate::transport::refuse_cancelled(ctx, "temporal original unit score")?;
            estimator.estimate(&[*unit])
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

/// How the interval is read off the replicate points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntervalMethod {
    /// Equal-tailed percentile interval of a checked paired effect only.
    Percentile,
    /// Checked paired-effect reverse percentile: `2 * point - upper, 2 * point - lower`.
    Basic,
    /// Equal-tailed bootstrap-t with exact balanced-unit scores and per-draw SE.
    /// This distinct candidate has no finite-sample or calibrated guarantee.
    Studentized,
}

impl IntervalMethod {
    /// Replicates this method is run with by default, and the count its measured protocol fixes.
    ///
    /// A percentile endpoint is a single tail order statistic of the replicate points, so at
    /// a 95% level it needs 2000 replicates (50 points beyond each endpoint) to be read
    /// stably; basic and studentized intervals use 500.
    #[must_use]
    pub const fn default_replicates(self) -> usize {
        match self {
            Self::Percentile => 2000,
            Self::Basic | Self::Studentized => 500,
        }
    }
}

/// Resampling design and bounds of one dependent interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DependentIntervalConfig {
    /// Replicates, at least [`INTERVAL_MIN_REPLICATES`].
    pub replicates: usize,
    /// Seed of the replicate stream.
    pub seed: u64,
    /// Two-sided level in (0, 1).
    pub level: f64,
    /// Interval construction.
    pub method: IntervalMethod,
    /// Fewest units an interval is attempted with.
    pub min_units: usize,
    /// Largest tolerated fraction of failed (dropped) replicates.
    pub max_failed_fraction: f64,
}

impl DependentIntervalConfig {
    /// The default design for `method`, with [`IntervalMethod::default_replicates`] replicates.
    #[must_use]
    pub const fn for_method(method: IntervalMethod) -> Self {
        Self {
            replicates: method.default_replicates(),
            seed: 0,
            level: 0.95,
            method,
            min_units: DEFAULT_MIN_UNITS,
            max_failed_fraction: 0.05,
        }
    }
}

impl Default for DependentIntervalConfig {
    /// The studentized design: [`DependentIntervalConfig::for_method`] with
    /// [`IntervalMethod::Studentized`].
    fn default() -> Self {
        Self::for_method(IntervalMethod::Studentized)
    }
}

/// One replicate: stable id, the digest of the units it drew and its point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReplicateRecord {
    /// Replicate index.
    pub index: usize,
    /// Deterministic id from the seed, panel identity and index.
    pub replicate_id: u64,
    /// Digest of the drawn unit ids, in draw order.
    pub selection_digest: u64,
    /// The re-estimated point, or `None` when the replicate failed and was dropped.
    pub point: Option<f64>,
}

/// Complete studentization receipt, separate from original replicate points.
#[derive(Clone, Debug, PartialEq)]
pub struct StudentizationReceipt {
    /// Original whole-unit mean standard error, unbiased sample variance / n.
    pub standard_error: f64,
    /// Exact original unit scores, in original panel order.
    pub unit_scores: Vec<f64>,
    /// Each resample's own standard error; None for invalid/zero-variance draws.
    pub replicate_standard_errors: Vec<Option<f64>>,
    /// Each centered and studentized pivot, aligned with original draws.
    pub pivots: Vec<Option<f64>>,
}

/// A dependence-preserving interval with its replay receipt.
#[derive(Clone, Debug, PartialEq)]
pub struct DependentInterval {
    /// Estimand label of the estimator.
    pub estimand: &'static str,
    /// Point estimate on the original panel.
    pub point: f64,
    /// Lower bound.
    pub lower: f64,
    /// Upper bound.
    pub upper: f64,
    /// Nominal level.
    pub level: f64,
    /// Construction.
    pub method: IntervalMethod,
    /// Present only for the distinct exact balanced-unit bootstrap-t method.
    pub studentization: Option<StudentizationReceipt>,
    /// Every replicate, in order.
    pub replicates: Vec<ReplicateRecord>,
    /// Replicates dropped as failed.
    pub failed: usize,
    /// Units of the panel.
    pub units: usize,
    /// Snapshot id of the panel.
    pub snapshot_id: String,
    /// Identity of the panel (snapshot, unit ids, time ids, values).
    pub panel_digest: u64,
    /// Seed of the replicate stream.
    pub seed: u64,
    /// Always [`INTERVAL_CLAIM`].
    pub claim: &'static str,
    /// Always [`interval_calibration_status`].
    pub calibration: &'static str,
}

/// A count that fits keeps its value. A count that does not fit saturates.
fn bounded_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// A count that fits keeps its value. A count that does not fit saturates.
fn bounded_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

impl DependentInterval {
    /// Actual construction and observed work of this internal measurement candidate.
    /// Units, successful replicates and the nominal level are those of the executed
    /// whole-unit procedure; this neither authenticates a sampling design nor activates it.
    #[must_use]
    pub fn calibration_basis(&self) -> antecedent_core::CalibrationBasis {
        use std::sync::Arc;
        let interval = match self.method {
            IntervalMethod::Percentile => "bootstrap_percentile",
            IntervalMethod::Basic => "bootstrap_basic",
            IntervalMethod::Studentized => "bootstrap_studentized",
        };
        antecedent_core::CalibrationBasis::new(
            [
                "TemporalTransport",
                "SelectionAdmg",
                "fixed",
                "panel",
                "Frequentist",
                "dependent_temporal_interval",
                interval,
                "",
                "whole_unit",
                "",
                self.estimand,
            ]
            .map(Arc::from),
            self.level,
            Arc::from("point"),
            bounded_u64(self.units),
            Some(bounded_u32(self.replicates.len() - self.failed)),
            None,
            0.,
        )
        .with_validation("not_applicable")
    }

    /// Upper minus lower.
    #[must_use]
    pub fn width(&self) -> f64 {
        self.upper - self.lower
    }

    /// Whether `value` lies within the closed interval.
    #[must_use]
    pub fn contains(&self, value: f64) -> bool {
        self.lower <= value && value <= self.upper
    }

    /// Digest over every replicate id, selection digest and point.
    #[must_use]
    pub fn replicate_digest(&self) -> u64 {
        replicate_set_digest(self.seed, self.panel_digest, &self.replicates)
    }
}

/// The identity word over a seed, a panel identity and every replicate record.
fn replicate_set_digest(seed: u64, panel_digest: u64, replicates: &[ReplicateRecord]) -> u64 {
    let mut digest = CanonicalWriter::new(REPLICATE_SET_TAG);
    digest.word(seed).word(panel_digest);
    // The replicate records end the stream, so their count is not framed.
    digest.ordered_items_uncounted(replicates, |w, record| {
        w.word(record.replicate_id).word(record.selection_digest);
        w.word(record.point.map_or(u64::MAX, f64::to_bits));
    });
    crate::util::canonical_word(&digest)
}

/// Check an interval configuration: the replicate count at or above the minimum, the
/// level, and the failed-replicate fraction.
///
/// # Errors
/// A coded refusal naming the first violated bound.
pub fn validate_config(config: &DependentIntervalConfig) -> Result<(), EstimationError> {
    let bad = |message: &str| EstimationError::refused(reason_code!("invalid_argument"), message);
    if config.replicates < INTERVAL_MIN_REPLICATES {
        return Err(bad("a dependent interval needs at least 20 replicates"));
    }
    if !(config.level > 0.0 && config.level < 1.0) {
        return Err(bad("the interval level must lie strictly between 0 and 1"));
    }
    if !(0.0..1.0).contains(&config.max_failed_fraction) {
        return Err(bad("the failed-replicate fraction must lie in [0, 1)"));
    }
    Ok(())
}

/// Hyndman–Fan type-7 quantile of an ascending slice, the bootstrap-percentile rule.
fn quantile(sorted: &[f64], p: f64) -> f64 {
    antecedent_stats::quantile_sorted(sorted, p, antecedent_stats::QuantileRule::Interpolated)
}

/// Bias-corrected and accelerated percentile endpoints (Efron 1987): the bias constant
/// is the normal score of the replicate mass below the point estimate, and the
/// acceleration is the skewness of the complete delete-one-unit jackknife. `None` when
/// a leave-one-out estimate is unsupported or the constants are not finite, so the
/// plain percentile endpoints stand.
#[cfg(test)]
fn bias_corrected_accelerated<E: TemporalEstimator + ?Sized>(
    all: &[&UnitHistories],
    estimator: &E,
    point: f64,
    sorted: &[f64],
    tail: f64,
) -> Option<(f64, f64)> {
    use antecedent_kernels::{norm_cdf, norm_inv};
    #[allow(clippy::cast_precision_loss, reason = "replicate counts are far below 2^52")]
    let total = sorted.len() as f64;
    let below = sorted.iter().filter(|v| **v < point).count() as f64;
    let equal = sorted
        .iter()
        .filter(|v| (**v).partial_cmp(&point) == Some(std::cmp::Ordering::Equal))
        .count() as f64;
    let fraction = (below + 0.5 * equal) / total;
    if !(fraction > 0.0 && fraction < 1.0) {
        return None;
    }
    let bias = norm_inv(fraction);
    let mut jackknife = Vec::with_capacity(all.len());
    for skip in 0..all.len() {
        let rest = all
            .iter()
            .enumerate()
            .filter_map(|(index, unit)| (index != skip).then_some(*unit))
            .collect::<Vec<_>>();
        jackknife.push(estimator.estimate(&rest).ok()?);
    }
    #[allow(clippy::cast_precision_loss, reason = "unit counts are small")]
    let mean = jackknife.iter().sum::<f64>() / jackknife.len() as f64;
    let cubes = jackknife.iter().map(|v| (mean - v).powi(3)).sum::<f64>();
    let squares = jackknife.iter().map(|v| (mean - v).powi(2)).sum::<f64>();
    if squares <= 0.0 || !squares.is_finite() {
        return None;
    }
    let acceleration = cubes / (6.0 * squares.powf(1.5));
    let adjust = |z: f64| {
        let shifted = bias + z;
        norm_cdf(bias + shifted / (1.0 - acceleration * shifted))
    };
    let (p_low, p_high) = (adjust(norm_inv(tail)), adjust(norm_inv(1.0 - tail)));
    if !(p_low.is_finite() && p_high.is_finite() && p_low < p_high) {
        return None;
    }
    Some((quantile(sorted, p_low.clamp(0.0, 1.0)), quantile(sorted, p_high.clamp(0.0, 1.0))))
}

fn draw_units(panel: &TemporalUnitPanel, replicate_id: u64) -> (Vec<&UnitHistories>, u64) {
    let n = panel.units.len();
    let wide = u128::try_from(n).unwrap_or(1);
    let mut state = seed_mix(replicate_id);
    let mut selected = Vec::with_capacity(n);
    let mut digest = CanonicalWriter::new(SELECTION_DIGEST_TAG);
    digest.word(replicate_id);
    for _ in 0..n {
        let draw = u128::from(splitmix64(&mut state));
        let index = usize::try_from((draw * wide) >> 64).unwrap_or(0).min(n - 1);
        digest.word(panel.units[index].unit_id);
        selected.push(&panel.units[index]);
    }
    (selected, crate::util::canonical_word(&digest))
}

/// Refuse a request whose resampling work exceeds the execution's fit work limit: one
/// estimate of the original panel plus one per replicate, each reading every unit and history.
/// The replicate buffer is separately admitted against the memory limit in `run_replicates`.
fn charge_interval_work(
    panel: &TemporalUnitPanel,
    config: &DependentIntervalConfig,
    ctx: &ExecutionContext,
    detail: &'static str,
) -> Result<(), EstimationError> {
    let histories = panel.units.iter().map(|unit| unit.histories.len() as u128).sum::<u128>();
    let per_pass = histories.saturating_add(panel.units.len() as u128);
    let work = (config.replicates as u128).saturating_add(1).saturating_mul(per_pass);
    if work > u128::from(ctx.fit_work_limit()) {
        return Err(EstimationError::refused_detail(
            reason_code!("execution_resource_limit"),
            detail,
            format!(
                "{} replicates over {} units need {work} logical operations, above the \
                 fit work limit {}",
                config.replicates,
                panel.units.len(),
                ctx.fit_work_limit()
            ),
        ));
    }
    Ok(())
}

fn run_replicates<E: TemporalEstimator + ?Sized>(
    panel: &TemporalUnitPanel,
    estimator: &E,
    config: &DependentIntervalConfig,
    ctx: &ExecutionContext,
) -> Result<Vec<ReplicateRecord>, EstimationError> {
    let mut base = CanonicalWriter::new(REPLICATE_ID_TAG);
    base.word(config.seed).word(panel.digest);
    let _admitted = crate::util::admit_array::<ReplicateRecord>(ctx, config.replicates, 1)?;
    let mut records = Vec::with_capacity(config.replicates);
    for index in 0..config.replicates {
        crate::transport::refuse_cancelled(ctx, "temporal dependent interval replicate")?;
        let mut keyed = base.clone();
        keyed.word(index as u64);
        let replicate_id = crate::util::canonical_word(&keyed);
        let (selected, selection_digest) = draw_units(panel, replicate_id);
        let point = estimator.estimate(&selected).ok().filter(|p| p.is_finite());
        records.push(ReplicateRecord { index, replicate_id, selection_digest, point });
    }
    Ok(records)
}

fn mean_se(values: &[f64]) -> Option<(f64, f64)> {
    // A studentization needs a strictly positive standard error: the owner
    // returns a zero SE as `Some`, so the refusal is this call site's policy.
    antecedent_stats::mean_and_se(values).filter(|&(_, se)| se > 0.0)
}

fn prepare_studentization<E: TemporalEstimator + ?Sized>(
    panel: &TemporalUnitPanel,
    estimator: &E,
    point: f64,
    ctx: &ExecutionContext,
) -> Result<StudentizationReceipt, EstimationError> {
    let all = panel.units.iter().collect::<Vec<_>>();
    let scores = estimator.balanced_unit_scores(&all, ctx)?.ok_or_else(|| {
        EstimationError::refused_detail(
            reason_code!("route_not_supported"),
            antecedent_core::reason_details::temporal_interval::STUDENTIZED_ESTIMATOR_NOT_CERTIFIED,
            "",
        )
    })?;
    let (mean, standard_error) = mean_se(&scores).ok_or_else(|| {
        unsupported_history(
        "temporal_interval.studentized_zero_variance: unit scores need positive finite variance")
    })?;
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-10 * (1.0 + a.abs() + b.abs());
    if scores.len() != all.len() || !close(mean, point) {
        return Err(unsupported_history(
            antecedent_core::reason_details::temporal_interval::STUDENTIZED_SCORE_MISMATCH,
        ));
    }
    Ok(StudentizationReceipt {
        standard_error,
        unit_scores: scores,
        replicate_standard_errors: Vec::new(),
        pivots: Vec::new(),
    })
}

fn studentize_replicates(
    panel: &TemporalUnitPanel,
    point: f64,
    records: &[ReplicateRecord],
    mut receipt: StudentizationReceipt,
    ctx: &ExecutionContext,
) -> Result<StudentizationReceipt, EstimationError> {
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-10 * (1.0 + a.abs() + b.abs());
    let lookup = panel
        .units
        .iter()
        .zip(&receipt.unit_scores)
        .map(|(unit, &score)| (unit.unit_id, score))
        .collect::<BTreeMap<_, _>>();
    let mut errors = Vec::with_capacity(records.len());
    let mut pivots = Vec::with_capacity(records.len());
    for record in records {
        crate::transport::refuse_cancelled(ctx, "temporal studentization replicate")?;
        let (selected, _) = draw_units(panel, record.replicate_id);
        let selected_scores = selected.iter().map(|unit| lookup[&unit.unit_id]).collect::<Vec<_>>();
        let variance = mean_se(&selected_scores);
        if let (Some(estimate), Some((mean, _))) = (record.point, variance)
            && !close(mean, estimate)
        {
            return Err(unsupported_history(
                antecedent_core::reason_details::temporal_interval::STUDENTIZED_SCORE_MISMATCH,
            ));
        }
        let pair = record
            .point
            .zip(variance)
            .map(|(estimate, (_, se))| (se, (estimate - point) / se))
            .filter(|(_, pivot)| pivot.is_finite());
        errors.push(pair.map(|(se, _)| se));
        pivots.push(pair.map(|(_, pivot)| pivot));
    }
    receipt.replicate_standard_errors = errors;
    receipt.pivots = pivots;
    Ok(receipt)
}

/// Resample whole units and construct the balanced-unit studentized interval.
///
/// This receipt retains `not_measured` standing. A separate source-bound measured
/// adapter resolves evidence for its exact validated protocol.
///
/// # Errors
/// `too_few_clusters` / `temporal_interval.too_few_units` below the minimum unit
/// count; `route_not_supported` with `temporal_interval.unsupported_history` when the original panel (or
/// too large a fraction of replicates) leaves a needed history unsupported;
/// `execution_resource_limit` with `temporal_interval.execution_budget_exceeded` when the replicates
/// times the panel's histories exceed the execution's fit work limit;
/// `transport_budget_cancel` on cancellation.
pub fn dependent_unit_interval<E: TemporalEstimator + ?Sized>(
    panel: &TemporalUnitPanel,
    estimator: &E,
    config: &DependentIntervalConfig,
    ctx: &ExecutionContext,
) -> Result<DependentInterval, EstimationError> {
    validate_config(config)?;
    if config.method != IntervalMethod::Studentized {
        return Err(EstimationError::refused_detail(
            reason_code!("route_not_supported"),
            antecedent_core::reason_details::temporal_interval::RETIRED_METHOD,
            "direct intervals require studentized",
        ));
    }
    // The studentization needs a score per original unit and a per-draw SE. A request beyond
    // the execution's work limit is refused: answering it with the retired percentile
    // construction would return another interval than the one declared.
    charge_interval_work(panel, config, ctx, TEMPORAL_INTERVAL_EXECUTION_BUDGET_EXCEEDED)?;
    if panel.units.len() < config.min_units.max(2) {
        return Err(EstimationError::refused_detail(
            reason_code!("too_few_clusters"),
            TEMPORAL_INTERVAL_TOO_FEW_UNITS,
            format!(
                "{} repeated units, at least {} required",
                panel.units.len(),
                config.min_units.max(2)
            ),
        ));
    }
    crate::transport::refuse_cancelled(ctx, "temporal dependent interval")?;
    let all = panel.units.iter().collect::<Vec<_>>();
    let point = estimator
        .estimate(&all)
        .map_err(|error| unsupported_history(format!("the original panel: {error}")))?;
    let prepared = prepare_studentization(panel, estimator, point, ctx)?;
    let replicates = run_replicates(panel, estimator, config, ctx)?;
    let receipt = studentize_replicates(panel, point, &replicates, prepared, ctx)?;
    let se = receipt.standard_error;
    let mut points = receipt.pivots.iter().flatten().copied().collect::<Vec<_>>();
    let studentization = Some(receipt);
    let failed = replicates.len() - points.len();
    #[allow(clippy::cast_precision_loss, reason = "replicate counts are far below 2^52")]
    let fraction = failed as f64 / replicates.len() as f64;
    if fraction > config.max_failed_fraction || points.len() < 2 {
        return Err(unsupported_history(format!(
            "{failed} of {} unit-resampled replicates left a needed history unsupported, above \
             the allowed fraction {}",
            replicates.len(),
            config.max_failed_fraction
        )));
    }
    points.sort_by(f64::total_cmp);
    let tail = (1.0 - config.level) / 2.0;
    let (low, high) = (quantile(&points, tail), quantile(&points, 1.0 - tail));
    let (lower, upper) = (point - high * se, point - low * se);
    Ok(DependentInterval {
        estimand: estimator.label(),
        point,
        lower,
        upper,
        level: config.level,
        method: config.method,
        studentization,
        replicates,
        failed,
        units: panel.units.len(),
        snapshot_id: panel.snapshot_id.clone(),
        panel_digest: panel.digest,
        seed: config.seed,
        claim: INTERVAL_CLAIM,
        calibration: interval_calibration_status(),
    })
}

/// Percentile/basic resampling of a checked paired effect, sharing each unit draw.
/// This helper returns a `not_measured` receipt; public authority additionally requires
/// the original checked source/proof and the exact calibrated effect protocol.
/// # Errors
/// Invalid configuration, unsupported resampled histories or cancellation.
#[doc(hidden)]
pub fn checked_paired_effect_interval<E: TemporalEstimator + ?Sized>(
    panel: &TemporalUnitPanel,
    estimator: &E,
    config: &DependentIntervalConfig,
    ctx: &ExecutionContext,
) -> Result<DependentInterval, EstimationError> {
    validate_config(config)?;
    if config.method == IntervalMethod::Studentized {
        return dependent_unit_interval(panel, estimator, config, ctx);
    }
    if panel.units.len() < config.min_units.max(2) {
        return Err(EstimationError::refused_detail(
            reason_code!("too_few_clusters"),
            TEMPORAL_INTERVAL_TOO_FEW_UNITS,
            format!(
                "{} repeated units, at least {} required",
                panel.units.len(),
                config.min_units.max(2)
            ),
        ));
    }
    charge_interval_work(panel, config, ctx, TEMPORAL_INTERVAL_EXECUTION_BUDGET_EXCEEDED)?;
    crate::transport::refuse_cancelled(ctx, "temporal dependent interval")?;
    let all = panel.units.iter().collect::<Vec<_>>();
    let point = estimator
        .estimate(&all)
        .map_err(|error| unsupported_history(format!("the original panel: {error}")))?;
    let replicates = run_replicates(panel, estimator, config, ctx)?;
    let mut points = replicates.iter().filter_map(|record| record.point).collect::<Vec<_>>();
    let failed = replicates.len() - points.len();
    #[allow(clippy::cast_precision_loss, reason = "replicate counts are far below 2^52")]
    let fraction = failed as f64 / replicates.len() as f64;
    if fraction > config.max_failed_fraction || points.len() < 2 {
        return Err(unsupported_history(format!(
            "{failed} of {} unit-resampled replicates left a needed history unsupported, above the allowed fraction {}",
            replicates.len(),
            config.max_failed_fraction
        )));
    }
    points.sort_by(f64::total_cmp);
    let tail = (1.0 - config.level) / 2.0;
    let (low, high) = (quantile(&points, tail), quantile(&points, 1.0 - tail));
    let (lower, upper) = match config.method {
        IntervalMethod::Percentile => (low, high),
        IntervalMethod::Basic => (2.0_f64.mul_add(point, -high), 2.0_f64.mul_add(point, -low)),
        IntervalMethod::Studentized => {
            return Err(EstimationError::unsupported(
                "studentized temporal intervals are built on the studentized path",
            ));
        }
    };
    Ok(DependentInterval {
        estimand: estimator.label(),
        point,
        lower,
        upper,
        level: config.level,
        method: config.method,
        studentization: None,
        replicates,
        failed,
        units: panel.units.len(),
        snapshot_id: panel.snapshot_id.clone(),
        panel_digest: panel.digest,
        seed: config.seed,
        claim: INTERVAL_CLAIM,
        calibration: interval_calibration_status(),
    })
}

#[cfg(test)]
mod digest_tests {
    use super::*;

    /// The mean outcome of the drawn units' histories, in draw order.
    struct MeanOutcome;

    impl TemporalEstimator for MeanOutcome {
        fn label(&self) -> &'static str {
            "mean_outcome"
        }

        fn estimate(&self, units: &[&UnitHistories]) -> Result<f64, EstimationError> {
            let ys: Vec<f64> = units.iter().flat_map(|u| u.histories.iter().map(|h| h.y)).collect();
            Ok(ys.iter().sum::<f64>() / ys.len() as f64)
        }
    }

    fn history(time_id: u64, s0: u32, a1: u32, l2: u32, a2: u32, y: f64) -> SequenceHistory {
        SequenceHistory::two_step(time_id, s0, a1, l2, a2, y)
    }

    fn panel() -> TemporalUnitPanel {
        let units = vec![
            UnitHistories {
                unit_id: 5,
                histories: vec![history(0, 0, 1, 0, 1, 0.5), history(1, 1, 0, 1, 0, 1.0)],
            },
            UnitHistories { unit_id: 9, histories: vec![history(0, 0, 0, 0, 0, 2.0)] },
            UnitHistories { unit_id: 12, histories: vec![history(3, 1, 1, 1, 1, -1.5)] },
        ];
        TemporalUnitPanel::new("snap", Some(units)).unwrap()
    }

    /// Golden vectors: every value below was derived independently in Python from the
    /// documented framing (a length-prefixed tag, little-endian words, real bit patterns),
    /// a from-scratch BLAKE3, and the `SplitMix64` unit draws.
    #[test]
    fn panel_replicate_and_set_digests_match_the_independent_derivation() {
        let panel = panel();
        assert_eq!(panel.digest, 18_395_352_411_797_752_298);
        let config = DependentIntervalConfig { seed: 7, ..DependentIntervalConfig::default() };
        let ctx = ExecutionContext::for_tests(1);
        let mut config = config;
        config.replicates = 3;
        let records = run_replicates(&panel, &MeanOutcome, &config, &ctx).unwrap();
        let expected = [
            (13_596_569_364_991_760_287_u64, 9_528_841_699_978_479_609_u64, -1.0 / 3.0),
            (8_518_135_389_417_753_826, 18_080_053_928_592_104_426, -1.0 / 3.0),
            (1_008_529_447_291_554_322, 11_298_647_489_980_813_686, 2.0),
        ];
        assert_eq!(records.len(), 3);
        for (record, (id, selection, point)) in records.iter().zip(expected) {
            assert_eq!(record.replicate_id, id);
            assert_eq!(record.selection_digest, selection);
            assert!((record.point.unwrap() - point).abs() < 1e-15);
        }
        assert_eq!(replicate_set_digest(7, panel.digest, &records), 12_687_347_855_711_543_481);
        // A different seed or panel changes every replicate id.
        let other = DependentIntervalConfig { seed: 8, replicates: 3, ..config };
        let moved = run_replicates(&panel, &MeanOutcome, &other, &ctx).unwrap();
        assert!(moved.iter().zip(&records).all(|(a, b)| a.replicate_id != b.replicate_id));
    }

    #[test]
    fn percentile_is_equal_tailed_even_when_bca_differs() {
        let panel = panel();
        let ctx = ExecutionContext::for_tests(1);
        let config = DependentIntervalConfig {
            replicates: 200,
            seed: 7,
            level: 0.8,
            method: IntervalMethod::Percentile,
            min_units: 2,
            ..Default::default()
        };
        let interval = checked_paired_effect_interval(&panel, &MeanOutcome, &config, &ctx).unwrap();
        let mut points: Vec<_> =
            interval.replicates.iter().filter_map(|record| record.point).collect();
        points.sort_by(f64::total_cmp);
        let tail = (1.0 - config.level) / 2.0;
        let expected = (quantile(&points, tail), quantile(&points, 1.0 - tail));
        assert_eq!((interval.lower, interval.upper), expected);
        let all: Vec<_> = panel.units.iter().collect();
        let bca =
            bias_corrected_accelerated(&all, &MeanOutcome, interval.point, &points, tail).unwrap();
        assert!((bca.0 - expected.0).abs() > 1e-12 || (bca.1 - expected.1).abs() > 1e-12);
        assert_eq!(interval.calibration_basis().interval_method.as_ref(), "bootstrap_percentile");
    }

    #[test]
    fn calibration_basis_keeps_counts_that_fit() {
        let interval = DependentInterval {
            estimand: "mean",
            point: 1.0,
            lower: 0.0,
            upper: 2.0,
            level: 0.95,
            method: IntervalMethod::Percentile,
            studentization: None,
            replicates: vec![ReplicateRecord {
                index: 0,
                replicate_id: 1,
                selection_digest: 2,
                point: Some(1.0),
            }],
            failed: 0,
            units: 3,
            snapshot_id: "snap".to_owned(),
            panel_digest: 4,
            seed: 5,
            claim: INTERVAL_CLAIM,
            calibration: interval_calibration_status(),
        };
        let basis = interval.calibration_basis();
        assert_eq!(basis.row_count, 3);
        assert_eq!(basis.replicates_ok, Some(1));
    }
}

#[cfg(test)]
mod longer_horizon_tests {
    use super::*;

    fn three_steps(rows: &[(u32, [u32; 3], [u32; 2], f64)]) -> Vec<UnitHistories> {
        rows.iter()
            .enumerate()
            .map(|(index, &(s0, actions, covariates, y))| UnitHistories {
                unit_id: index as u64,
                histories: vec![SequenceHistory {
                    time_id: 0,
                    s0,
                    actions: actions.to_vec(),
                    covariates: covariates.to_vec(),
                    y,
                }],
            })
            .collect()
    }

    #[test]
    fn the_response_of_three_steps_nests_the_covariate_laws() {
        // State 0, sequence (1, 1, 1). Four histories follow the first action; two have
        // l2 = 0 and two l2 = 1. Of the l2 = 1 pair only one takes the second action.
        let units = three_steps(&[
            (0, [1, 1, 1], [0, 0], 1.0),
            (0, [1, 1, 1], [0, 1], 3.0),
            (0, [1, 1, 1], [1, 0], 5.0),
            (0, [1, 0, 1], [1, 1], 100.0),
            (0, [0, 1, 1], [0, 0], 50.0),
        ]);
        let refs = units.iter().collect::<Vec<_>>();
        let tallies = SequenceTallies::of(&refs, &[1, 1, 1]);
        // P(l2 = 0) = 1/2 with E[y | l3] = (1 + 3) / 2, P(l2 = 1) = 1/2 with y = 5.
        assert_eq!(tallies.response(0), Ok(0.5 * 2.0 + 0.5 * 5.0));
        assert_eq!(tallies.response(7), Err(ResponseGap::NoState));
        assert_eq!(tallies.observed_states(), vec![0]);
        assert!((tallies.observed_state_mass(0) - 1.0).abs() < 1e-12);
        // A history of another horizon belongs to no tally of this sequence.
        let two = [UnitHistories {
            unit_id: 9,
            histories: vec![SequenceHistory::two_step(0, 0, 1, 0, 1, 2.0)],
        }];
        let mixed = two.iter().chain(&units).collect::<Vec<_>>();
        assert_eq!(SequenceTallies::of(&mixed, &[1, 1, 1]).response(0), tallies.response(0));
    }

    #[test]
    fn a_covariate_path_without_the_following_action_is_a_support_gap() {
        // The only history takes the third action 0, so the cell of l3 = 0 has no history
        // that follows the sequence.
        let units = three_steps(&[(0, [1, 1, 0], [0, 0], 1.0)]);
        let refs = units.iter().collect::<Vec<_>>();
        let gap = SequenceTallies::of(&refs, &[1, 1, 1]).response(0);
        assert_eq!(gap, Err(ResponseGap::NoCell { step: 3, covariate: 0 }));
        // The l2 = 1 history never takes the second action, so nothing follows it there.
        let units = three_steps(&[(0, [1, 1, 1], [0, 0], 1.0), (0, [1, 0, 0], [1, 0], 2.0)]);
        let refs = units.iter().collect::<Vec<_>>();
        let gap = SequenceTallies::of(&refs, &[1, 1, 1]).response(0);
        assert_eq!(gap, Err(ResponseGap::NoCell { step: 2, covariate: 1 }));
    }

    #[test]
    fn the_panel_requires_one_horizon_and_hashes_the_two_step_coordinates_unchanged() {
        let mixed = vec![
            UnitHistories {
                unit_id: 1,
                histories: vec![SequenceHistory::two_step(0, 0, 1, 0, 1, 2.0)],
            },
            UnitHistories {
                unit_id: 2,
                histories: three_steps(&[(0, [1, 1, 1], [0, 0], 1.0)]).remove(0).histories,
            },
        ];
        assert!(TemporalUnitPanel::new("snap", Some(mixed)).is_err());
        let malformed = vec![UnitHistories {
            unit_id: 1,
            histories: vec![SequenceHistory {
                time_id: 0,
                s0: 0,
                actions: vec![1, 1],
                covariates: vec![],
                y: 0.0,
            }],
        }];
        assert!(TemporalUnitPanel::new("snap", Some(malformed)).is_err());
        let history = SequenceHistory::two_step(3, 1, 0, 1, 1, 0.5);
        assert_eq!(history.coordinates().collect::<Vec<_>>(), vec![1, 0, 1, 1]);
        let long = SequenceHistory {
            time_id: 0,
            s0: 1,
            actions: vec![0, 1, 0],
            covariates: vec![1, 0],
            y: 0.0,
        };
        assert_eq!(long.coordinates().collect::<Vec<_>>(), vec![1, 0, 1, 1, 0, 0]);
    }
}

#[cfg(test)]
#[test]
fn fa7_dependent_replicate_pairs() {
    let mut seen = std::collections::BTreeSet::new();
    for m in 0..32 {
        let mut rows = vec![
            ReplicateRecord {
                index: 0,
                replicate_id: 1,
                selection_digest: if m & 1 == 0 { 2 } else { 3 },
                point: if m & 2 == 0 { None } else { Some(0.) },
            },
            ReplicateRecord {
                index: 1,
                replicate_id: 4,
                selection_digest: 5,
                point: Some(if m & 4 == 0 { 1. } else { 2. }),
            },
        ];
        if m & 8 != 0 {
            rows.reverse();
        }
        if m & 16 != 0 {
            rows.push(rows[0]);
        }
        assert!(seen.insert(replicate_set_digest(1, 2, &rows)));
    }
}
