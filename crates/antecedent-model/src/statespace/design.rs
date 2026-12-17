//! The observation side: observed rows, their augmentation of the state, and the data table.
//!
//! An [`ObservationDesign`] holds the time-varying observation rows `y = z' x + d + eta`,
//! where `x` is the state augmented by whatever the aggregation needs, and the diagonal
//! observation variances. It is built either from explicit rows or from a declared
//! [`AggregateOperator`] over a latent process `x_t = L alpha_t`.
//!
//! # Column convention
//!
//! The operator's inputs are the latent series by clock period, series-major: input column
//! `s * horizon + p` is latent series `s` at clock period `p`. The operator must have exactly
//! `n_series * horizon` inputs, where `horizon` is the number of clock periods (the sample
//! plus any forecast periods to nowcast into). This is the layout of
//! [`AggregateOperator::kron`] with the series operator on the left and the period operator
//! on the right.
//!
//! # How a row is observed
//!
//! A complete row is observed at the clock period of its last term. Its terms fall in one of
//! three routes:
//!
//! * a row whose terms all lie in one period observes `L alpha_t` directly (a stock row, or
//!   any single-period combination of series): no augmentation;
//! * the multi-period rows of one latent series whose spans are pairwise disjoint share one
//!   accumulator state per series. The accumulator `c_t` holds the declared weighted sum of
//!   the window's periods *before* `t`: `c_{t+1} = keep_t c_t + drive_t' alpha_t`, with
//!   `keep_t = 0` and `drive_t = 0` on the transition into a window's first period and
//!   `keep_t = 1` elsewhere. The row observes `w_last l' alpha_t + c_t`. The coefficients
//!   are stored per period beside one constant transition; no per-period matrix is stored;
//! * any other multi-period row (overlapping windows, or a row mixing series) uses lag
//!   states: for every latent series, copies of its latent value one, two, ... periods back,
//!   up to the longest look-back any such row needs.
//!
//! An incomplete row (a ragged-edge window) produces no observation.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_core::identity::{CanonicalWriter, SemanticDigest};

use super::budget::{quote, quote_in, run_quote};
use super::dense::{numerical, shape};
use super::model::StateSpaceModel;
use crate::aggregate::AggregateOperator;
use crate::error::ModelError;

/// A declared selection or loading of the state: latent series `s` is `x_s = l_s' alpha`.
#[derive(Clone, Debug, PartialEq)]
pub struct LatentLoading {
    n_series: usize,
    n_states: usize,
    loading: Vec<f64>,
}

impl LatentLoading {
    /// Loadings as a dense row-major `n_series x n_states` matrix.
    ///
    /// # Errors
    /// [`ModelError::Shape`] for a length mismatch or zero series;
    /// [`ModelError::Numerical`] for a non-finite entry.
    pub fn new(n_series: usize, n_states: usize, loading: Vec<f64>) -> Result<Self, ModelError> {
        if n_series == 0 {
            return Err(shape("latent loading: no latent series".into()));
        }
        if n_series.checked_mul(n_states) != Some(loading.len()) {
            return Err(shape(format!(
                "latent loading L: expected {n_series}x{n_states} entries, got {}",
                loading.len()
            )));
        }
        if let Some(index) = loading.iter().position(|v| !v.is_finite()) {
            return Err(numerical(format!("latent loading L: entry {index} is not finite")));
        }
        Ok(Self { n_series, n_states, loading })
    }

    /// Latent series `s` is state coordinate `coordinates[s]`.
    ///
    /// # Errors
    /// [`ModelError::Shape`] when a coordinate is out of range or `coordinates` is empty.
    pub fn selection(n_states: usize, coordinates: &[usize]) -> Result<Self, ModelError> {
        let mut loading = vec![0.0; coordinates.len() * n_states];
        for (s, &coordinate) in coordinates.iter().enumerate() {
            if coordinate >= n_states {
                return Err(shape(format!(
                    "latent loading L: series {s} selects state {coordinate} of {n_states}"
                )));
            }
            loading[s * n_states + coordinate] = 1.0;
        }
        Self::new(coordinates.len(), n_states, loading)
    }

    /// Number of latent series.
    #[must_use]
    pub fn n_series(&self) -> usize {
        self.n_series
    }

    /// Number of state coordinates the loadings read.
    #[must_use]
    pub fn n_states(&self) -> usize {
        self.n_states
    }

    /// Loading row of latent series `s`.
    ///
    /// # Panics
    /// When `s >= n_series()`.
    #[must_use]
    pub fn row(&self, s: usize) -> &[f64] {
        &self.loading[s * self.n_states..(s + 1) * self.n_states]
    }

    /// The identity of the loading: its shape and every entry.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        let mut writer = CanonicalWriter::new(TAG_LOADING);
        writer.word(self.n_series as u64).word(self.n_states as u64).reals(&self.loading);
        SemanticDigest::from_bytes(writer.finish())
    }
}

/// An explicit observation row over the base states, for [`ObservationDesign::from_rows`].
#[derive(Clone, Debug, PartialEq)]
pub struct ObservationRowSpec {
    name: String,
    period: usize,
    loading: Vec<f64>,
    offset: f64,
    variance: f64,
}

impl ObservationRowSpec {
    /// A row observing `loading' alpha_period + offset + eta`, `eta ~ N(0, variance)`.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        period: usize,
        loading: Vec<f64>,
        offset: f64,
        variance: f64,
    ) -> Self {
        Self { name: name.into(), period, loading, offset, variance }
    }
}

/// One observed scalar row: `y = z' x_period + offset + eta`, `eta ~ N(0, variance)`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ObservedRow {
    pub(super) name: String,
    pub(super) source: usize,
    pub(super) period: usize,
    /// Sparse loading over the augmented state, ascending by index.
    pub(super) z: Vec<(usize, f64)>,
    pub(super) offset: f64,
    pub(super) variance: f64,
}

/// A time-varying row of the augmented transition: the state `state` follows
/// `x_{t+1}[state] = keep[t] x_t[state] + sum drive[t] (k, w) w * alpha_t[k]`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Accumulator {
    pub(super) state: usize,
    pub(super) keep: Vec<f64>,
    pub(super) drive: Vec<Vec<(usize, f64)>>,
}

/// One extra accumulator: keep-weights over the horizon, and the drives into it.
type AccumulatorExtra = (Vec<f64>, Vec<Vec<(usize, f64)>>);

/// The observation rows of a state-space model with the augmentation they need.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservationDesign {
    n_base: usize,
    n_aug: usize,
    horizon: usize,
    rows: Vec<ObservedRow>,
    order: Vec<usize>,
    period_start: Vec<usize>,
    transition_extra: Vec<(usize, usize, f64)>,
    accumulators: Vec<Accumulator>,
    n_lag_states: usize,
}

fn compress(buffer: &[f64]) -> Vec<(usize, f64)> {
    buffer.iter().enumerate().filter(|(_, v)| v.abs() > 0.0).map(|(i, v)| (i, *v)).collect()
}

fn index_by_period(rows: &[ObservedRow], horizon: usize) -> (Vec<usize>, Vec<usize>) {
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by_key(|&i| rows[i].period);
    let mut start = vec![0usize; horizon + 1];
    for row in rows {
        start[row.period + 1] += 1;
    }
    for t in 0..horizon {
        start[t + 1] += start[t];
    }
    (order, start)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Route {
    Direct,
    Accumulator,
    Lag,
}

struct Pending {
    source: usize,
    /// `(series, period, weight)`.
    terms: Vec<(usize, usize, f64)>,
    first: usize,
    last: usize,
    series: Option<usize>,
}

impl ObservationDesign {
    /// A design of explicit rows over the base states, with no augmentation.
    ///
    /// # Errors
    /// [`ModelError::Shape`] for a zero horizon, a period outside it, or a loading whose
    /// length is not the state dimension; [`ModelError::Numerical`] for a non-finite loading
    /// or offset or a negative or non-finite variance.
    pub fn from_rows(
        model: &StateSpaceModel,
        horizon: usize,
        specs: Vec<ObservationRowSpec>,
    ) -> Result<Self, ModelError> {
        let n = model.state_dim();
        if horizon == 0 {
            return Err(shape("observation design: the horizon is zero periods".into()));
        }
        let mut rows = Vec::with_capacity(specs.len());
        for (index, spec) in specs.into_iter().enumerate() {
            if spec.period >= horizon {
                return Err(shape(format!(
                    "observation row {}: period {} is outside the {horizon}-period sample",
                    spec.name, spec.period
                )));
            }
            if spec.loading.len() != n {
                return Err(shape(format!(
                    "observation row {}: loading has {} entries for {n} states",
                    spec.name,
                    spec.loading.len()
                )));
            }
            check_row_numbers(&spec.name, &spec.loading, spec.offset, spec.variance)?;
            rows.push(ObservedRow {
                z: compress(&spec.loading),
                name: spec.name,
                source: index,
                period: spec.period,
                offset: spec.offset,
                variance: spec.variance,
            });
        }
        let (order, period_start) = index_by_period(&rows, horizon);
        Ok(Self {
            n_base: n,
            n_aug: n,
            horizon,
            rows,
            order,
            period_start,
            transition_extra: Vec::new(),
            accumulators: Vec::new(),
            n_lag_states: 0,
        })
    }

    /// Observation rows from the complete rows of `aggregate` over the latent series
    /// `loading` on a clock of `horizon` periods (see the module documentation for the
    /// column convention). `row_variance[i]` is the observation variance of operator row `i`
    /// and `row_offset[i]` its offset (zero when `None`). Incomplete rows are skipped.
    ///
    /// Design row `i` is the `i`-th complete operator row; [`Self::row_source`] gives the
    /// operator row.
    ///
    /// # Errors
    /// [`ModelError::Shape`] for a dimension mismatch (including an operator whose input
    /// count is not `n_series * horizon`) and for a complete row that maps to no period inside
    /// the sample, naming the row; [`ModelError::Numerical`] for a negative or non-finite
    /// variance or a non-finite offset.
    pub fn from_aggregate(
        model: &StateSpaceModel,
        loading: &LatentLoading,
        aggregate: &AggregateOperator,
        row_variance: &[f64],
        row_offset: Option<&[f64]>,
        horizon: usize,
    ) -> Result<Self, ModelError> {
        Self::build_from_aggregate(
            model,
            loading,
            aggregate,
            row_variance,
            row_offset,
            horizon,
            None,
        )
    }

    /// [`Self::from_aggregate`] with the work and storage of the construction quoted against
    /// `ctx` before they are allocated: the pending terms of the complete rows, then the lag
    /// and accumulator states and the rows once the routing has fixed their number.
    ///
    /// # Errors
    /// As [`Self::from_aggregate`]; [`ModelError::WorkLimit`] or [`ModelError::ResourceLimit`]
    /// when a quote exceeds the context; [`ModelError::Cancelled`] when cancelled.
    pub fn from_aggregate_admitted(
        model: &StateSpaceModel,
        loading: &LatentLoading,
        aggregate: &AggregateOperator,
        row_variance: &[f64],
        row_offset: Option<&[f64]>,
        horizon: usize,
        ctx: &ExecutionContext,
    ) -> Result<Self, ModelError> {
        Self::build_from_aggregate(
            model,
            loading,
            aggregate,
            row_variance,
            row_offset,
            horizon,
            Some(ctx),
        )
    }

    /// Quote the work and storage of a filter, a smoother and a predictive law over this
    /// design and `model`, with `extra_states` further accumulator states appended for the
    /// predictive functionals, against `ctx`. Nothing is held.
    ///
    /// # Errors
    /// [`ModelError::WorkLimit`] or [`ModelError::ResourceLimit`] when the quote exceeds the
    /// context; [`ModelError::Cancelled`] when cancelled.
    pub fn quote_run(
        &self,
        model: &StateSpaceModel,
        extra_states: usize,
        ctx: &ExecutionContext,
    ) -> Result<(), ModelError> {
        let (work, bytes) = run_quote(
            self.n_aug.saturating_add(extra_states),
            self.n_base,
            model.shock_dim(),
            self.horizon,
            self.rows.len(),
        );
        quote(ctx, work, bytes)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "routing, state allocation and row assembly share the same per-row tables"
    )]
    fn build_from_aggregate(
        model: &StateSpaceModel,
        loading: &LatentLoading,
        aggregate: &AggregateOperator,
        row_variance: &[f64],
        row_offset: Option<&[f64]>,
        horizon: usize,
        ctx: Option<&ExecutionContext>,
    ) -> Result<Self, ModelError> {
        let nb = model.state_dim();
        if loading.n_states != nb {
            return Err(shape(format!(
                "latent loading reads {} states but the model has {nb}",
                loading.n_states
            )));
        }
        if horizon == 0 {
            return Err(shape("observation design: the horizon is zero periods".into()));
        }
        let n_series = loading.n_series;
        let expected = n_series.checked_mul(horizon).ok_or_else(|| {
            shape("observation design: latent series times horizon overflows".into())
        })?;
        if aggregate.n_inputs() != expected {
            return Err(shape(format!(
                "aggregate operator has {} inputs but {n_series} latent series over {horizon} \
                 periods need {expected} (series-major: column = series * horizon + period)",
                aggregate.n_inputs()
            )));
        }
        let n_rows = aggregate.n_rows();
        if row_variance.len() != n_rows {
            return Err(shape(format!(
                "{} observation variances for {n_rows} aggregate rows",
                row_variance.len()
            )));
        }
        if let Some(offsets) = row_offset
            && offsets.len() != n_rows
        {
            return Err(shape(format!(
                "{} observation offsets for {n_rows} aggregate rows",
                offsets.len()
            )));
        }

        // The terms of every complete row are held at once while the rows are routed.
        let term_count = aggregate.nnz() as u128;
        quote_in(
            ctx,
            term_count.saturating_add(n_rows as u128),
            term_count
                .saturating_mul(size_of::<(usize, usize, f64)>() as u128)
                .saturating_add((n_rows as u128).saturating_mul(size_of::<Pending>() as u128)),
        )?;
        let mut pending: Vec<Pending> = Vec::new();
        for i in 0..n_rows {
            let name = &aggregate.names()[i];
            let offset = row_offset.map_or(0.0, |offsets| offsets[i]);
            check_row_numbers(name, &[], offset, row_variance[i])?;
            if !aggregate.is_complete(i) {
                continue;
            }
            let terms: Vec<(usize, usize, f64)> = aggregate
                .row(i)
                .map(|(column, weight)| (column / horizon, column % horizon, weight))
                .collect();
            let Some(first) = terms.iter().map(|term| term.1).min() else {
                return Err(shape(format!(
                    "aggregate row {name}: the window maps to no period inside the sample"
                )));
            };
            let last = terms.iter().map(|term| term.1).max().unwrap_or(first);
            let first_series = terms[0].0;
            let series = terms.iter().all(|term| term.0 == first_series).then_some(first_series);
            pending.push(Pending { source: i, terms, first, last, series });
        }

        // Route every row.
        let mut route: Vec<Route> = pending
            .iter()
            .map(|p| if p.first == p.last { Route::Direct } else { Route::Lag })
            .collect();
        let mut accumulator_series: Vec<usize> = Vec::new();
        for s in 0..n_series {
            let mut candidates: Vec<usize> = (0..pending.len())
                .filter(|&i| pending[i].series == Some(s) && pending[i].first != pending[i].last)
                .collect();
            if candidates.is_empty() {
                continue;
            }
            candidates.sort_by_key(|&i| pending[i].first);
            let disjoint = candidates.windows(2).all(|w| pending[w[1]].first > pending[w[0]].last);
            if disjoint {
                for &i in &candidates {
                    route[i] = Route::Accumulator;
                }
                accumulator_series.push(s);
            }
        }

        // Lag states: one chain per latent series, as long as its longest look-back.
        let mut max_lag = vec![0usize; n_series];
        for (index, p) in pending.iter().enumerate() {
            if route[index] == Route::Lag {
                for &(s, period, _) in &p.terms {
                    max_lag[s] = max_lag[s].max(p.last - period);
                }
            }
        }
        // The routing fixes the number of lag and accumulator states, so the storage of the
        // chains, the accumulator tables and the assembled rows is quoted before it is built.
        let lag_states = max_lag.iter().fold(0u128, |sum, &lag| sum.saturating_add(lag as u128));
        let accumulator_states = accumulator_series.len() as u128;
        let augmented = (nb as u128).saturating_add(lag_states).saturating_add(accumulator_states);
        let densest = (0..n_series)
            .map(|s| loading.row(s).iter().filter(|w| w.abs() > 0.0).count() as u128)
            .max()
            .unwrap_or(0)
            .max(1);
        let spread = term_count.saturating_mul(densest);
        let chain_bytes = lag_states
            .saturating_mul((size_of::<usize>() + size_of::<(usize, usize, f64)>()) as u128)
            .saturating_add((n_series as u128).saturating_mul(densest).saturating_mul(size_of::<(
                usize,
                usize,
                f64,
            )>(
            )
                as u128));
        let accumulator_bytes = accumulator_states
            .saturating_mul(horizon as u128)
            .saturating_mul((size_of::<f64>() + size_of::<Vec<(usize, f64)>>()) as u128)
            .saturating_add(spread.saturating_mul(size_of::<(usize, f64)>() as u128));
        let row_bytes = (pending.len() as u128)
            .saturating_mul(size_of::<ObservedRow>() as u128)
            .saturating_add(spread.saturating_mul(size_of::<(usize, f64)>() as u128))
            .saturating_add(augmented.saturating_mul(size_of::<f64>() as u128));
        quote_in(
            ctx,
            spread
                .saturating_add(lag_states)
                .saturating_add(accumulator_states.saturating_mul(horizon as u128))
                .saturating_add(pending.len() as u128),
            chain_bytes.saturating_add(accumulator_bytes).saturating_add(row_bytes),
        )?;
        let mut next = nb;
        let mut lag_state: Vec<Vec<usize>> = vec![Vec::new(); n_series];
        let mut transition_extra: Vec<(usize, usize, f64)> = Vec::new();
        for s in 0..n_series {
            for lag in 1..=max_lag[s] {
                let state = next;
                next += 1;
                if lag == 1 {
                    for (k, &w) in loading.row(s).iter().enumerate() {
                        if w.abs() > 0.0 {
                            transition_extra.push((state, k, w));
                        }
                    }
                } else {
                    transition_extra.push((state, lag_state[s][lag - 2], 1.0));
                }
                lag_state[s].push(state);
            }
        }
        let n_lag_states = next - nb;

        // Accumulator states.
        let mut accumulators: Vec<Accumulator> = Vec::new();
        let mut accumulator_of = vec![usize::MAX; n_series];
        for &s in &accumulator_series {
            accumulator_of[s] = accumulators.len();
            accumulators.push(Accumulator {
                state: next,
                keep: vec![1.0; horizon],
                drive: vec![Vec::new(); horizon],
            });
            next += 1;
        }
        let n_aug = next;
        for (index, p) in pending.iter().enumerate() {
            if route[index] != Route::Accumulator {
                continue;
            }
            let s = p.series.unwrap_or(0);
            let acc = &mut accumulators[accumulator_of[s]];
            for &(_, period, w) in &p.terms {
                acc.drive[period] = loading
                    .row(s)
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| l.abs() > 0.0)
                    .map(|(k, l)| (k, w * l))
                    .collect();
            }
        }
        for (index, p) in pending.iter().enumerate() {
            if route[index] != Route::Accumulator || p.first == 0 {
                continue;
            }
            let s = p.series.unwrap_or(0);
            let acc = &mut accumulators[accumulator_of[s]];
            acc.keep[p.first - 1] = 0.0;
            acc.drive[p.first - 1].clear();
        }

        // The rows.
        let mut rows = Vec::with_capacity(pending.len());
        for (index, p) in pending.iter().enumerate() {
            let mut buffer = vec![0.0; n_aug];
            match route[index] {
                Route::Direct => {
                    for &(s, _, w) in &p.terms {
                        for (k, &l) in loading.row(s).iter().enumerate() {
                            buffer[k] += w * l;
                        }
                    }
                }
                Route::Accumulator => {
                    let s = p.series.unwrap_or(0);
                    let last_weight =
                        p.terms.iter().find(|term| term.1 == p.last).map_or(0.0, |term| term.2);
                    for (k, &l) in loading.row(s).iter().enumerate() {
                        buffer[k] += last_weight * l;
                    }
                    buffer[accumulators[accumulator_of[s]].state] += 1.0;
                }
                Route::Lag => {
                    for &(s, period, w) in &p.terms {
                        let lag = p.last - period;
                        if lag == 0 {
                            for (k, &l) in loading.row(s).iter().enumerate() {
                                buffer[k] += w * l;
                            }
                        } else {
                            buffer[lag_state[s][lag - 1]] += w;
                        }
                    }
                }
            }
            rows.push(ObservedRow {
                name: aggregate.names()[p.source].clone(),
                source: p.source,
                period: p.last,
                z: compress(&buffer),
                offset: row_offset.map_or(0.0, |offsets| offsets[p.source]),
                variance: row_variance[p.source],
            });
        }
        let (order, period_start) = index_by_period(&rows, horizon);
        Ok(Self {
            n_base: nb,
            n_aug,
            horizon,
            rows,
            order,
            period_start,
            transition_extra,
            accumulators,
            n_lag_states,
        })
    }

    /// A copy with extra accumulator states appended. Each entry is `(keep, drive)` over the
    /// horizon; the new states' indices are returned in order.
    pub(super) fn with_accumulators(&self, extra: Vec<AccumulatorExtra>) -> (Self, Vec<usize>) {
        let mut design = self.clone();
        let mut states = Vec::with_capacity(extra.len());
        for (keep, drive) in extra {
            states.push(design.n_aug);
            design.accumulators.push(Accumulator { state: design.n_aug, keep, drive });
            design.n_aug += 1;
        }
        (design, states)
    }

    /// Number of base states.
    #[must_use]
    pub fn base_dim(&self) -> usize {
        self.n_base
    }

    /// Dimension of the augmented state the filter runs on.
    #[must_use]
    pub fn augmented_dim(&self) -> usize {
        self.n_aug
    }

    /// Number of clock periods.
    #[must_use]
    pub fn horizon(&self) -> usize {
        self.horizon
    }

    /// Number of observed rows.
    #[must_use]
    pub fn n_rows(&self) -> usize {
        self.rows.len()
    }

    /// Number of accumulator states.
    #[must_use]
    pub fn n_accumulators(&self) -> usize {
        self.accumulators.len()
    }

    /// Number of lag states.
    #[must_use]
    pub fn n_lag_states(&self) -> usize {
        self.n_lag_states
    }

    /// Name of design row `i`.
    ///
    /// # Panics
    /// When `i >= n_rows()`.
    #[must_use]
    pub fn row_name(&self, i: usize) -> &str {
        &self.rows[i].name
    }

    /// Clock period at which design row `i` is observed.
    ///
    /// # Panics
    /// When `i >= n_rows()`.
    #[must_use]
    pub fn row_period(&self, i: usize) -> usize {
        self.rows[i].period
    }

    /// Operator row (or declaration index) that design row `i` came from.
    ///
    /// # Panics
    /// When `i >= n_rows()`.
    #[must_use]
    pub fn row_source(&self, i: usize) -> usize {
        self.rows[i].source
    }

    /// Observation variance of design row `i`.
    ///
    /// # Panics
    /// When `i >= n_rows()`.
    #[must_use]
    pub fn row_variance(&self, i: usize) -> f64 {
        self.rows[i].variance
    }

    /// Offset of design row `i`.
    ///
    /// # Panics
    /// When `i >= n_rows()`.
    #[must_use]
    pub fn row_offset(&self, i: usize) -> f64 {
        self.rows[i].offset
    }

    pub(super) fn row(&self, i: usize) -> &ObservedRow {
        &self.rows[i]
    }

    pub(super) fn accumulators(&self) -> &[Accumulator] {
        &self.accumulators
    }

    pub(super) fn transition_extra(&self) -> &[(usize, usize, f64)] {
        &self.transition_extra
    }

    /// Design rows observed at period `t`, in declaration order.
    pub(super) fn rows_at(&self, t: usize) -> &[usize] {
        &self.order[self.period_start[t]..self.period_start[t + 1]]
    }

    /// Total non-zeros of all loading rows (for work quotes).
    pub(super) fn loading_nnz(&self) -> usize {
        self.rows.iter().map(|row| row.z.len()).sum()
    }

    /// The identity of the design: the clock, every observed row (name, source, period,
    /// sparse loading, offset and variance) and the augmentation of the state those rows
    /// need. Two designs with equal identity observe the same quantities the same way.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        let mut writer = CanonicalWriter::new(TAG_DESIGN);
        writer
            .word(self.n_base as u64)
            .word(self.n_aug as u64)
            .word(self.horizon as u64)
            .word(self.n_lag_states as u64)
            .word(self.rows.len() as u64);
        for row in &self.rows {
            writer.text(&row.name).word(row.source as u64).word(row.period as u64);
            writer.word(row.z.len() as u64);
            for &(index, weight) in &row.z {
                writer.word(index as u64).reals(&[weight]);
            }
            writer.reals(&[row.offset, row.variance]);
        }
        writer.word(self.transition_extra.len() as u64);
        for &(row, column, weight) in &self.transition_extra {
            writer.word(row as u64).word(column as u64).reals(&[weight]);
        }
        writer.word(self.accumulators.len() as u64);
        for accumulator in &self.accumulators {
            writer.word(accumulator.state as u64).reals(&accumulator.keep);
            writer.word(accumulator.drive.len() as u64);
            for period in &accumulator.drive {
                writer.word(period.len() as u64);
                for &(index, weight) in period {
                    writer.word(index as u64).reals(&[weight]);
                }
            }
        }
        SemanticDigest::from_bytes(writer.finish())
    }
}

const TAG_LOADING: &str = "antecedent.model.statespace.loading.v1";
const TAG_DESIGN: &str = "antecedent.model.statespace.design.v1";
const TAG_DATA: &str = "antecedent.model.statespace.data.v1";

fn check_row_numbers(
    name: &str,
    loading: &[f64],
    offset: f64,
    variance: f64,
) -> Result<(), ModelError> {
    if loading.iter().any(|v| !v.is_finite()) {
        return Err(numerical(format!("observation row {name}: loading is not finite")));
    }
    if !offset.is_finite() {
        return Err(numerical(format!("observation row {name}: offset is not finite")));
    }
    if !variance.is_finite() || variance < 0.0 {
        return Err(numerical(format!(
            "observation row {name}: observation variance H must be finite and not negative"
        )));
    }
    Ok(())
}

/// The data: one optional value per design row. `None` is not observed (a ragged edge, a
/// missing value, or a wholly missing period); nothing is imputed or padded.
#[derive(Clone, Debug, PartialEq)]
pub struct Observations {
    values: Vec<Option<f64>>,
}

impl Observations {
    /// Values aligned with the design rows.
    ///
    /// # Errors
    /// [`ModelError::Shape`] for a length mismatch; [`ModelError::Numerical`] for a
    /// non-finite value (use `None` for an unobserved one).
    pub fn new(design: &ObservationDesign, values: Vec<Option<f64>>) -> Result<Self, ModelError> {
        if values.len() != design.n_rows() {
            return Err(shape(format!(
                "observations: {} values for {} design rows",
                values.len(),
                design.n_rows()
            )));
        }
        for (i, value) in values.iter().enumerate() {
            if value.is_some_and(|v| !v.is_finite()) {
                return Err(numerical(format!(
                    "observations: the value of row {} is not finite",
                    design.row_name(i)
                )));
            }
        }
        Ok(Self { values })
    }

    /// Every row unobserved.
    #[must_use]
    pub fn all_missing(design: &ObservationDesign) -> Self {
        Self { values: vec![None; design.n_rows()] }
    }

    /// Values indexed by the operator row (or declaration index) each design row came from.
    /// An operator row the design skipped as incomplete must be `None`.
    ///
    /// # Errors
    /// [`ModelError::Shape`] for a length shorter than a source row, or a value for a skipped
    /// row; [`ModelError::Numerical`] for a non-finite value.
    pub fn from_source_rows(
        design: &ObservationDesign,
        source_values: &[Option<f64>],
    ) -> Result<Self, ModelError> {
        let mut covered = vec![false; source_values.len()];
        let mut values = Vec::with_capacity(design.n_rows());
        for i in 0..design.n_rows() {
            let source = design.row_source(i);
            let value = source_values.get(source).copied().ok_or_else(|| {
                shape(format!("observations: no value slot for source row {source}"))
            })?;
            covered[source] = true;
            values.push(value);
        }
        if let Some(extra) = covered.iter().zip(source_values).position(|(c, v)| !c && v.is_some())
        {
            return Err(shape(format!(
                "observations: source row {extra} is not observable (incomplete) but has a value"
            )));
        }
        Self::new(design, values)
    }

    /// The value of design row `i`, or `None` when unobserved.
    #[must_use]
    pub fn value(&self, i: usize) -> Option<f64> {
        self.values.get(i).copied().flatten()
    }

    /// All values, aligned with the design rows.
    #[must_use]
    pub fn values(&self) -> &[Option<f64>] {
        &self.values
    }

    /// The identity of the data: which rows are observed and every observed value.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        let mut writer = CanonicalWriter::new(TAG_DATA);
        writer.word(self.values.len() as u64);
        for value in &self.values {
            match value {
                Some(v) => writer.presence(true).reals(&[*v]),
                None => writer.presence(false),
            };
        }
        SemanticDigest::from_bytes(writer.finish())
    }

    pub(super) fn check_against(&self, design: &ObservationDesign) -> Result<(), ModelError> {
        if self.values.len() == design.n_rows() {
            Ok(())
        } else {
            Err(shape(format!(
                "observations: {} values for {} design rows",
                self.values.len(),
                design.n_rows()
            )))
        }
    }
}

#[cfg(test)]
mod loading_sequence_review {
    use super::*;
    use antecedent_core::identity_collection_laws::compare_admission_cases;

    #[test]
    fn loading_series_and_state_axes_are_positioned() {
        let mut cases = Vec::new();
        for swap_series in [false, true] {
            for swap_states in [false, true] {
                let mut entries = vec![1.0_f64, 2.0, 3.0, 4.0];
                if swap_series {
                    entries.swap(0, 2);
                    entries.swap(1, 3);
                }
                if swap_states {
                    entries.swap(0, 1);
                    entries.swap(2, 3);
                }
                let key = (2, 2, entries.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
                cases.push(((2, 2, entries), Ok(key)));
            }
        }
        cases.push(cases[0].clone());
        cases.push(((2, 2, vec![1.0, 2.0, 3.0]), Err("shape")));
        cases.push(((1, 1, vec![f64::NAN]), Err("numerical")));
        compare_admission_cases(&cases, |(series, states, entries)| {
            LatentLoading::new(*series, *states, entries.clone())
                .map(|loading| loading.identity())
                .map_err(|error| match error {
                    ModelError::Shape { .. } => "shape",
                    ModelError::Numerical { .. } => "numerical",
                    other => panic!("unexpected loading refusal: {other:?}"),
                })
        });
        let loading = LatentLoading::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(loading.row(0), &[1.0, 2.0], "loading_first_series");
        assert_eq!(loading.row(1), &[3.0, 4.0], "loading_second_series");
        let selection = LatentLoading::selection(2, &[1, 0]).unwrap();
        assert_eq!(
            selection.identity(),
            LatentLoading::new(2, 2, vec![0.0, 1.0, 1.0, 0.0]).unwrap().identity(),
            "loading_selection_equivalence"
        );
    }
}
