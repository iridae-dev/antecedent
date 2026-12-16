//! Predictive stacking of candidate models on held-out log predictive densities,
//! with Bayesian-bootstrap uncertainty in the stacking weights.
//!
//! # Estimator
//!
//! Given an `n x K` matrix of held-out log predictive densities
//! `l_ik = log p_k(y_i)` (each candidate `k` scored on validation unit `i`
//! without having been fitted to it), the stacking weights are the maximizer on
//! the probability simplex of
//!
//! ```text
//! S(w) = (1 / sum_i u_i) * sum_i u_i * log( sum_k w_k * exp(l_ik) )
//! ```
//!
//! with unit weights `u_i = 1` by default (Yao, Vehtari, Simpson and Gelman 2018,
//! "Using stacking to average Bayesian predictive distributions", Bayesian
//! Analysis 13(3), doi 10.1214/17-BA1091, eq. 2 with the log score).
//!
//! # Numerical choices
//!
//! * `S` is concave in `w` (a nonnegative combination of logarithms of linear
//!   functions), so the set of maximizers is convex. When two candidates are
//!   indistinguishable on the validation units (identical or affinely dependent
//!   density columns on the support of the unit weights) the maximizer is not
//!   unique; the weights returned are the limit of the iteration below started
//!   from the uniform weights `1/K`, which is deterministic and treats
//!   indistinguishable candidates symmetrically.
//! * The maximizer is computed by the monotone fixed-point (EM) iteration for
//!   mixture weights, `w_k <- sum_i u_i g_ik / sum_i u_i` with responsibilities
//!   `g_ik = w_k p_ik / sum_j w_j p_ij` evaluated in log space with a
//!   log-sum-exp shift, so `S` never decreases and no density is exponentiated
//!   unshifted. Convergence is declared when the objective changes by at most
//!   `tolerance * (1 + |S|)` between iterations; the iteration count, the
//!   convergence flag and the attained objective are reported, never hidden.
//! * Weight uncertainty is carried by the Bayesian bootstrap over validation
//!   units (Rubin 1981, Annals of Statistics 9(1):130-134): each replicate
//!   draws unit weights `u ~ Dirichlet(1, ..., 1)` (scaled to mean one) and
//!   refits the weights. Replicate `b` uses its own keyed random stream, so the
//!   result depends on the seed and the replicate index only, never on thread
//!   count or evaluation order.
//!
//! Refusals: non-finite or empty input, fewer than two candidates, malformed
//! unit weights, a degenerate objective, and a quote the execution cannot
//! admit. The size of a problem and the replicate count are limited by the
//! memory of the [`ExecutionContext`] alone: the bytes a fit or a bootstrap
//! needs are admitted from its pool before anything is allocated. Nothing in
//! this module returns `NaN`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::execution::AdmissionLease;
use antecedent_core::{ExecutionContext, RngFactory, SearchReceipt, StreamDomain};
use antecedent_kernels::{bayesian_bootstrap_weights, quantile_type7_sorted};
use thiserror::Error;

const BOOTSTRAP_STREAM: u64 = 0x5354_4B42_0000_0000;

/// Why a stacking computation refused its input or failed numerically.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum StackingError {
    /// No validation unit was supplied.
    #[error("stacking needs at least one validation unit")]
    EmptyValidation,
    /// Fewer than two candidates.
    #[error("stacking needs at least 2 candidates, got {got}")]
    CandidateCount {
        /// Count supplied.
        got: usize,
    },
    /// Buffer lengths disagree with the declared shape, or the shape overflows.
    #[error("stacking shape error: {0}")]
    Shape(&'static str),
    /// A held-out log density is NaN or infinite.
    #[error("held-out log density of unit {unit} under candidate {candidate} is not finite")]
    NonFiniteDensity {
        /// Row index.
        unit: usize,
        /// Column index.
        candidate: usize,
    },
    /// Unit weights are malformed (length, sign, finiteness or total).
    #[error("invalid unit weights: {0}")]
    InvalidUnitWeights(&'static str),
    /// An option is outside its domain.
    #[error("invalid stacking option: {0}")]
    InvalidOption(&'static str),
    /// A replicate count of zero.
    #[error("replicate count must be at least 1, got {got}")]
    ReplicateCount {
        /// Count supplied.
        got: usize,
    },
    /// The objective or a weight became non-finite.
    #[error("stacking objective is degenerate: {0}")]
    Degenerate(&'static str),
    /// The quoted bytes or work do not fit the execution. Nothing was allocated.
    #[error("{summary}")]
    Search {
        /// Stop code (`search.operations`, `search.depth`, `search.memory`, `search.cancelled`).
        stop: &'static str,
        /// Receipt summary: the bound, the consumed work, and what was not entered.
        summary: String,
        /// The receipt.
        receipt: Box<SearchReceipt>,
    },
    /// The execution's cancellation token fired before the computation finished.
    #[error("stacking cancelled")]
    Cancelled,
}

fn stacking_search(receipt: SearchReceipt) -> StackingError {
    let stop = receipt.stop.code();
    let summary = receipt.summary();
    StackingError::Search { stop, summary, receipt: Box::new(receipt) }
}

/// Admit `bytes` of live state and `operations` of work from the execution's pool, before
/// anything is allocated. The lease is held for the computation.
fn admit_stacking(
    ctx: &ExecutionContext,
    operations: Option<u64>,
    bytes: Option<u64>,
    unevaluated: &'static str,
) -> Result<AdmissionLease, StackingError> {
    let (Some(operations), Some(bytes)) = (operations, bytes) else {
        return Err(stacking_search(crate::execution_quote::unrepresentable_quote(unevaluated)));
    };
    crate::execution_quote::admit_execution_quote(
        ctx,
        operations.max(1),
        operations,
        bytes,
        unevaluated,
    )
    .map_err(stacking_search)
}

/// Admit the bytes of building an `n x k` held-out log density matrix from per-candidate
/// columns: the columns and the interleaved copy [`StackingInput::new`] takes. Hold the lease
/// while the matrix is built.
///
/// # Errors
/// [`StackingError::Search`] when the pool cannot admit the quote (or it does not fit in
/// `u64`); nothing is allocated.
pub fn admit_density_matrix(
    ctx: &ExecutionContext,
    units: usize,
    candidates: usize,
) -> Result<AdmissionLease, StackingError> {
    let cells = units.checked_mul(candidates);
    admit_stacking(
        ctx,
        cells.and_then(|c| u64::try_from(c).ok()),
        cells.and_then(words).and_then(|bytes| bytes.checked_mul(2)),
        "stacking density matrix",
    )
}

fn words(count: usize) -> Option<u64> {
    u64::try_from(count).ok()?.checked_mul(8)
}

/// Bytes one weighted fit holds beyond the input: the normalized unit weights, the weights,
/// their logarithms, the responsibilities, the shifted row and the candidate scores.
fn fit_bytes(n: usize, k: usize) -> Option<u64> {
    words(n)?.checked_add(words(k.checked_mul(6)?)?)
}

fn fit_operations(input: &StackingInput) -> Option<u64> {
    u64::try_from(input.n.checked_mul(input.k)?).ok()
}

/// A validated `n x K` matrix of held-out log predictive densities.
#[derive(Clone, Debug, PartialEq)]
pub struct StackingInput {
    n: usize,
    k: usize,
    log_density: Vec<f64>,
}

impl StackingInput {
    /// Validate a row-major `n x k` buffer: `log_density[i * k + j]` is the
    /// held-out log density of unit `i` under candidate `j`.
    ///
    /// # Errors
    /// Empty validation, `k < 2`, a length that is not `n * k`, or any non-finite entry (a zero held-out density must be
    /// resolved by the caller, never passed as negative infinity).
    pub fn new(log_density: Vec<f64>, n: usize, k: usize) -> Result<Self, StackingError> {
        Self::validate(log_density, n, k, false)
    }

    /// Log densities relative to one common measure, allowing exact zeros
    /// (negative infinity). A candidate with a zero on a positively weighted
    /// unit has a standalone score of negative infinity.
    ///
    /// # Errors
    /// As [`Self::new`], except that individual zeros are allowed when at
    /// least one candidate covers each validation unit.
    pub fn from_log_measures(
        log_density: Vec<f64>,
        n: usize,
        k: usize,
    ) -> Result<Self, StackingError> {
        Self::validate(log_density, n, k, true)
    }

    fn validate(
        log_density: Vec<f64>,
        n: usize,
        k: usize,
        allow_zero: bool,
    ) -> Result<Self, StackingError> {
        if n == 0 {
            return Err(StackingError::EmptyValidation);
        }
        if k < 2 {
            return Err(StackingError::CandidateCount { got: k });
        }
        let cells = n.checked_mul(k).ok_or(StackingError::Shape("n * k overflows"))?;
        if log_density.len() != cells {
            return Err(StackingError::Shape("buffer length is not n * k"));
        }
        if let Some(pos) = log_density
            .iter()
            .position(|v| !v.is_finite() && !(allow_zero && *v == f64::NEG_INFINITY))
        {
            return Err(StackingError::NonFiniteDensity { unit: pos / k, candidate: pos % k });
        }
        if allow_zero
            && log_density.chunks_exact(k).any(|row| row.iter().all(|v| *v == f64::NEG_INFINITY))
        {
            return Err(StackingError::Degenerate("no candidate covers a validation unit"));
        }
        Ok(Self { n, k, log_density })
    }

    /// Validate rows of per-candidate log densities (one row per unit).
    ///
    /// # Errors
    /// As [`Self::new`], and rows of unequal length.
    pub fn from_rows(rows: &[Vec<f64>]) -> Result<Self, StackingError> {
        let n = rows.len();
        if n == 0 {
            return Err(StackingError::EmptyValidation);
        }
        let k = rows[0].len();
        if rows.iter().any(|r| r.len() != k) {
            return Err(StackingError::Shape("rows have unequal length"));
        }
        Self::new(rows.iter().flatten().copied().collect(), n, k)
    }

    /// Number of validation units.
    #[must_use]
    pub fn units(&self) -> usize {
        self.n
    }

    /// Number of candidates.
    #[must_use]
    pub fn candidates(&self) -> usize {
        self.k
    }

    /// Held-out log density of unit `unit` under candidate `candidate`.
    #[must_use]
    pub fn log_density(&self, unit: usize, candidate: usize) -> Option<f64> {
        (unit < self.n && candidate < self.k).then(|| self.log_density[unit * self.k + candidate])
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.log_density[i * self.k..(i + 1) * self.k]
    }
}

/// Convergence controls of the stacking iteration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StackingOptions {
    tolerance: f64,
    max_iterations: usize,
}

impl Default for StackingOptions {
    fn default() -> Self {
        Self { tolerance: 1e-13, max_iterations: 50_000 }
    }
}

impl StackingOptions {
    /// Options with an objective-change `tolerance` (relative to `1 + |S|`) and
    /// an iteration cap.
    ///
    /// # Errors
    /// A tolerance that is not finite and positive, or a zero iteration cap.
    pub fn new(tolerance: f64, max_iterations: usize) -> Result<Self, StackingError> {
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(StackingError::InvalidOption("tolerance must be finite and positive"));
        }
        if max_iterations == 0 {
            return Err(StackingError::InvalidOption("max_iterations must be positive"));
        }
        Ok(Self { tolerance, max_iterations })
    }

    /// Objective-change tolerance.
    #[must_use]
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// Iteration cap.
    #[must_use]
    pub fn max_iterations(&self) -> usize {
        self.max_iterations
    }
}

/// The fitted stacking weights and how they were reached.
#[derive(Clone, Debug, PartialEq)]
pub struct StackingFit {
    weights: Vec<f64>,
    objective: f64,
    iterations: usize,
    converged: bool,
    candidate_scores: Vec<f64>,
    indistinguishable: Vec<Vec<usize>>,
}

/// Relative tolerance under which two held-out log densities of one unit are the same density.
const INDISTINGUISHABLE_TOLERANCE: f64 = 1e-10;

/// Groups of candidates, of two or more, whose held-out log densities agree on every scored
/// unit (positive unit weight), each in ascending candidate order and the groups in order of
/// their first member. Such candidates are interchangeable in the objective, so the optimum
/// is not unique along the split among them.
fn indistinguishable_groups(input: &StackingInput, units: &[f64]) -> Vec<Vec<usize>> {
    let k = input.k;
    let same = |a: usize, b: usize| {
        (0..input.n).filter(|&i| units[i] > 0.0).all(|i| {
            let row = input.row(i);
            (row[a] == f64::NEG_INFINITY && row[b] == f64::NEG_INFINITY)
                || (row[a].is_finite()
                    && (row[a] - row[b]).abs()
                        <= INDISTINGUISHABLE_TOLERANCE * (1.0 + row[a].abs()))
        })
    };
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for j in 0..k {
        match groups.iter_mut().find(|group| same(group[0], j)) {
            Some(group) => group.push(j),
            None => groups.push(vec![j]),
        }
    }
    groups.retain(|group| group.len() > 1);
    groups
}

impl StackingFit {
    /// Stacking weights on the simplex, one per candidate.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The attained objective `S(w)` (mean held-out log score of the stacked
    /// mixture) at [`Self::weights`].
    #[must_use]
    pub fn objective(&self) -> f64 {
        self.objective
    }

    /// Iterations of the fixed-point map performed.
    #[must_use]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Whether the objective change fell below the tolerance before the cap.
    #[must_use]
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// Mean held-out log score of each candidate on its own (the objective at
    /// the vertex of the simplex), under the same unit weights.
    #[must_use]
    pub fn candidate_scores(&self) -> &[f64] {
        &self.candidate_scores
    }

    /// The groups of candidates the validation units cannot tell apart: candidate indices, in
    /// ascending order, of candidates whose held-out log densities agree on every scored unit
    /// (to a relative `1e-10`). The objective depends on the weights of such a group only
    /// through their sum, so the split inside a group is the limit of the iteration from the
    /// uniform start, not something the evidence determined. Groups of one candidate are not
    /// listed; the list is empty when every candidate is distinguished.
    #[must_use]
    pub fn indistinguishable_groups(&self) -> &[Vec<usize>] {
        &self.indistinguishable
    }
}

fn log_sum_exp(values: &[f64]) -> f64 {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    max + values.iter().map(|v| (v - max).exp()).sum::<f64>().ln()
}

fn normalized_units(n: usize, unit_weights: Option<&[f64]>) -> Result<Vec<f64>, StackingError> {
    let Some(u) = unit_weights else {
        return Ok(vec![1.0 / n as f64; n]);
    };
    if u.len() != n {
        return Err(StackingError::InvalidUnitWeights("length differs from the unit count"));
    }
    if u.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(StackingError::InvalidUnitWeights("weights must be finite and nonnegative"));
    }
    let total: f64 = u.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(StackingError::InvalidUnitWeights("weights must have a positive finite sum"));
    }
    Ok(u.iter().map(|v| v / total).collect())
}

fn fit_normalized(
    input: &StackingInput,
    units: &[f64],
    options: &StackingOptions,
) -> Result<StackingFit, StackingError> {
    let (n, k) = (input.n, input.k);
    let mut w = vec![1.0 / k as f64; k];
    let mut log_w: Vec<f64> = w.iter().map(|x| x.ln()).collect();
    let mut resp = vec![0.0_f64; k];
    let mut shifted = vec![0.0_f64; k];
    let mut objective = f64::NEG_INFINITY;
    let mut iterations = 0_usize;
    let mut converged = false;
    loop {
        resp.fill(0.0);
        let mut current = 0.0;
        for i in 0..n {
            if units[i] == 0.0 {
                continue;
            }
            let row = input.row(i);
            for j in 0..k {
                shifted[j] = log_w[j] + row[j];
            }
            let l = log_sum_exp(&shifted);
            if !l.is_finite() {
                return Err(StackingError::Degenerate("mixture density is not finite"));
            }
            current += units[i] * l;
            for j in 0..k {
                resp[j] += units[i] * (shifted[j] - l).exp();
            }
        }
        if !current.is_finite() {
            return Err(StackingError::Degenerate("objective is not finite"));
        }
        let settled = iterations > 0
            && (current - objective).abs() <= options.tolerance * (1.0 + current.abs());
        objective = current;
        if settled {
            converged = true;
            break;
        }
        if iterations >= options.max_iterations {
            break;
        }
        let total: f64 = resp.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return Err(StackingError::Degenerate("responsibilities have no mass"));
        }
        for j in 0..k {
            w[j] = resp[j] / total;
            log_w[j] = if w[j] > 0.0 { w[j].ln() } else { f64::NEG_INFINITY };
        }
        iterations += 1;
    }
    let candidate_scores: Vec<f64> = (0..k)
        .map(|j| {
            (0..n)
                .filter(|&i| units[i] > 0.0)
                .map(|i| units[i] * input.log_density[i * k + j])
                .sum::<f64>()
        })
        .collect();
    let indistinguishable = indistinguishable_groups(input, units);
    Ok(StackingFit {
        weights: w,
        objective,
        iterations,
        converged,
        candidate_scores,
        indistinguishable,
    })
}

/// Stacking weights of `input` with equal unit weights.
///
/// Maximizes the concave objective documented at module level by the monotone
/// EM fixed point from the uniform start. The returned weights lie on the
/// simplex; when the maximizer is not unique the limit from the uniform start
/// is returned.
///
/// The fit holds `8 * (n + 6k)` bytes beyond the input; they are admitted from `ctx` before
/// they are allocated and released when the fit returns.
///
/// # Errors
/// [`StackingError::Degenerate`] when an intermediate quantity is not finite,
/// [`StackingError::Search`] when the pool cannot admit the fit,
/// [`StackingError::Cancelled`] when the context is cancelled.
pub fn stacking_weights(
    input: &StackingInput,
    options: &StackingOptions,
    ctx: &ExecutionContext,
) -> Result<StackingFit, StackingError> {
    let _lease = admit_stacking(
        ctx,
        fit_operations(input),
        fit_bytes(input.n, input.k),
        "stacking weights",
    )?;
    let units = normalized_units(input.n, None)?;
    fit_normalized(input, &units, options)
}

/// Stacking weights with explicit nonnegative `unit_weights` in the objective
/// (the weighted objective of the Bayesian bootstrap; a weight of zero removes a
/// unit, an integer weight is row duplication).
///
/// # Errors
/// Malformed unit weights, or as [`stacking_weights`].
pub fn stacking_weights_weighted(
    input: &StackingInput,
    unit_weights: &[f64],
    options: &StackingOptions,
    ctx: &ExecutionContext,
) -> Result<StackingFit, StackingError> {
    let _lease = admit_stacking(
        ctx,
        fit_operations(input),
        fit_bytes(input.n, input.k),
        "stacking weights",
    )?;
    let units = normalized_units(input.n, Some(unit_weights))?;
    fit_normalized(input, &units, options)
}

/// Bayesian-bootstrap replicates of the stacking weights.
///
/// Row `b` of [`Self::weights_matrix`] is the stacking fit under unit weights
/// drawn from `Dirichlet(1, ..., 1)` for replicate `b`.
#[derive(Clone, Debug, PartialEq)]
pub struct StackingBootstrap {
    replicates: usize,
    k: usize,
    weights: Vec<f64>,
    non_converged: usize,
    seed: u64,
}

impl StackingBootstrap {
    /// Rebuild a bootstrap from stored replicate weights (row-major
    /// `replicates x k`), for replay of a retained result.
    ///
    /// # Errors
    /// A shape that disagrees with the buffer, `k < 2`, no replicate, or a row
    /// that is not a probability vector (non-finite, negative, or not summing
    /// to one within `1e-9`).
    pub fn from_weights(
        weights: Vec<f64>,
        replicates: usize,
        k: usize,
        seed: u64,
    ) -> Result<Self, StackingError> {
        if replicates == 0 {
            return Err(StackingError::ReplicateCount { got: replicates });
        }
        if k < 2 {
            return Err(StackingError::CandidateCount { got: k });
        }
        if replicates.checked_mul(k) != Some(weights.len()) {
            return Err(StackingError::Shape("buffer length is not replicates * k"));
        }
        for row in weights.chunks_exact(k) {
            let total: f64 = row.iter().sum();
            if row.iter().any(|w| !w.is_finite() || *w < 0.0) || (total - 1.0).abs() > 1e-9 {
                return Err(StackingError::InvalidUnitWeights(
                    "replicate weights are not a probability vector",
                ));
            }
        }
        Ok(Self { replicates, k, weights, non_converged: 0, seed })
    }

    /// Number of replicates.
    #[must_use]
    pub fn replicates(&self) -> usize {
        self.replicates
    }

    /// Number of candidates.
    #[must_use]
    pub fn candidates(&self) -> usize {
        self.k
    }

    /// Seed the replicates were drawn from.
    #[must_use]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Replicates whose fixed-point iteration hit the iteration cap (their
    /// weights are still valid simplex points).
    #[must_use]
    pub fn non_converged(&self) -> usize {
        self.non_converged
    }

    /// Row-major `replicates x candidates` weight matrix.
    #[must_use]
    pub fn weights_matrix(&self) -> &[f64] {
        &self.weights
    }

    /// Weights of replicate `b`.
    #[must_use]
    pub fn replicate(&self, b: usize) -> Option<&[f64]> {
        (b < self.replicates).then(|| &self.weights[b * self.k..(b + 1) * self.k])
    }

    /// Mean of each candidate's weight over replicates.
    #[must_use]
    pub fn mean(&self) -> Vec<f64> {
        let mut m = vec![0.0; self.k];
        for row in self.weights.chunks_exact(self.k) {
            for (slot, w) in m.iter_mut().zip(row) {
                *slot += w;
            }
        }
        for slot in &mut m {
            *slot /= self.replicates as f64;
        }
        m
    }

    /// Sample standard deviation of each candidate's weight over replicates
    /// (zero for a single replicate).
    #[must_use]
    pub fn std_dev(&self) -> Vec<f64> {
        if self.replicates < 2 {
            return vec![0.0; self.k];
        }
        let mean = self.mean();
        let mut acc = vec![0.0; self.k];
        for row in self.weights.chunks_exact(self.k) {
            for ((slot, w), m) in acc.iter_mut().zip(row).zip(&mean) {
                *slot += (w - m) * (w - m);
            }
        }
        acc.iter().map(|s| (s / (self.replicates - 1) as f64).sqrt()).collect()
    }

    /// Type-7 quantile of each candidate's weight at probability `p`.
    ///
    /// # Errors
    /// `p` outside `[0, 1]`.
    pub fn quantile(&self, p: f64) -> Result<Vec<f64>, StackingError> {
        if !(0.0..=1.0).contains(&p) {
            return Err(StackingError::InvalidOption("quantile probability outside [0, 1]"));
        }
        let mut out = Vec::with_capacity(self.k);
        let mut column = Vec::with_capacity(self.replicates);
        for j in 0..self.k {
            column.clear();
            column.extend((0..self.replicates).map(|b| self.weights[b * self.k + j]));
            column.sort_by(f64::total_cmp);
            out.push(quantile_type7_sorted(&column, p));
        }
        Ok(out)
    }

    /// Mean, standard deviation and the requested per-candidate quantiles.
    ///
    /// # Errors
    /// A probability outside `[0, 1]`.
    pub fn summary(
        &self,
        probabilities: &[f64],
    ) -> Result<StackingBootstrapSummary, StackingError> {
        let mut quantiles = Vec::with_capacity(probabilities.len());
        for &p in probabilities {
            quantiles.push((p, self.quantile(p)?));
        }
        Ok(StackingBootstrapSummary { mean: self.mean(), std_dev: self.std_dev(), quantiles })
    }
}

/// Per-candidate summary of a [`StackingBootstrap`].
#[derive(Clone, Debug, PartialEq)]
pub struct StackingBootstrapSummary {
    mean: Vec<f64>,
    std_dev: Vec<f64>,
    quantiles: Vec<(f64, Vec<f64>)>,
}

impl StackingBootstrapSummary {
    /// Mean weight of each candidate over replicates.
    #[must_use]
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Standard deviation of each candidate's weight.
    #[must_use]
    pub fn std_dev(&self) -> &[f64] {
        &self.std_dev
    }

    /// `(probability, per-candidate quantile)` pairs in request order.
    #[must_use]
    pub fn quantiles(&self) -> &[(f64, Vec<f64>)] {
        &self.quantiles
    }
}

/// Bayesian bootstrap of the stacking weights over validation units.
///
/// Replicate `b` draws `u ~ Dirichlet(1, ..., 1)` (Rubin 1981) from the stream
/// keyed by `(seed, b)` and refits the weights under unit weights `u`. The
/// result is deterministic in `(input, replicates, seed, options)` and does not
/// depend on thread count.
///
/// The replicate weights (`8 * replicates * k` bytes), one draw of unit weights and one
/// fit's scratch are admitted from `ctx` before they are allocated, so the replicate count
/// is limited by the execution's memory alone.
///
/// # Errors
/// A replicate count of zero, [`StackingError::Search`] when the pool cannot admit the
/// quote, [`StackingError::Cancelled`] when the context is cancelled, or an error of the
/// weighted fit.
pub fn bootstrap_stacking_weights(
    input: &StackingInput,
    replicates: usize,
    seed: u64,
    options: &StackingOptions,
    ctx: &ExecutionContext,
) -> Result<StackingBootstrap, StackingError> {
    if replicates == 0 {
        return Err(StackingError::ReplicateCount { got: replicates });
    }
    let quoted_bytes = replicates
        .checked_mul(input.k)
        .and_then(words)
        .zip(words(input.n))
        .and_then(|(held, draw)| held.checked_add(draw))
        .zip(fit_bytes(input.n, input.k))
        .and_then(|(held, fit)| held.checked_add(fit));
    let quoted_operations = fit_operations(input)
        .zip(u64::try_from(replicates).ok())
        .and_then(|(fit, replicates)| fit.checked_mul(replicates));
    let _lease = admit_stacking(ctx, quoted_operations, quoted_bytes, "stacking bootstrap")?;
    let factory = RngFactory::from_seed(seed);
    let mut weights = Vec::with_capacity(replicates * input.k);
    let mut non_converged = 0;
    for b in 0..replicates {
        if ctx.cancellation.is_cancelled() {
            return Err(StackingError::Cancelled);
        }
        // The replicate index is added to the tag, which agrees with OR-ing it in for every
        // index below 2^32 and stays injective above it.
        let mut rng =
            factory.stream_for(StreamDomain::Resample, BOOTSTRAP_STREAM.wrapping_add(b as u64));
        let unit = bayesian_bootstrap_weights(&mut rng, input.n, true);
        let units = normalized_units(input.n, Some(&unit))?;
        let fit = fit_normalized(input, &units, options)?;
        if !fit.converged {
            non_converged += 1;
        }
        weights.extend_from_slice(&fit.weights);
    }
    Ok(StackingBootstrap { replicates, k: input.k, weights, non_converged, seed })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input_from_densities(rows: &[[f64; 2]]) -> StackingInput {
        let rows: Vec<Vec<f64>> = rows.iter().map(|r| r.iter().map(|d| d.ln()).collect()).collect();
        StackingInput::from_rows(&rows).unwrap()
    }

    #[test]
    fn dominated_candidate_gets_negligible_weight() {
        let input = input_from_densities(&[[0.9, 0.1], [0.8, 0.2], [0.7, 0.1], [0.9, 0.3]]);
        let fit = stacking_weights(&input, &StackingOptions::default(), &ctx()).unwrap();
        assert!(fit.converged());
        assert!(fit.weights()[0] > 1.0 - 1e-6);
        assert!(fit.weights()[1] < 1e-6);
        assert!((fit.weights().iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn identical_candidates_split_evenly() {
        let input = input_from_densities(&[[0.3, 0.3], [0.5, 0.5], [0.1, 0.1]]);
        let fit = stacking_weights(&input, &StackingOptions::default(), &ctx()).unwrap();
        assert!((fit.weights()[0] - 0.5).abs() < 1e-12);
        assert!((fit.weights()[1] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn candidates_with_equal_densities_on_every_unit_form_a_group() {
        let input = StackingInput::from_rows(&[
            vec![-1.0, -1.0, -3.0],
            vec![-2.0, -2.0, -0.5],
            vec![-0.7, -0.7, -1.1],
        ])
        .unwrap();
        let fit = stacking_weights(&input, &StackingOptions::default(), &ctx()).unwrap();
        assert_eq!(fit.indistinguishable_groups(), &[vec![0, 1]]);
        let apart = input_from_densities(&[[0.9, 0.1], [0.8, 0.2]]);
        let fit = stacking_weights(&apart, &StackingOptions::default(), &ctx()).unwrap();
        assert!(fit.indistinguishable_groups().is_empty());
    }

    #[test]
    fn a_unit_with_no_weight_does_not_separate_candidates() {
        let input = StackingInput::from_rows(&[vec![-1.0, -1.0], vec![-2.0, -9.0]]).unwrap();
        let weighted =
            stacking_weights_weighted(&input, &[1.0, 0.0], &StackingOptions::default(), &ctx())
                .unwrap();
        assert_eq!(weighted.indistinguishable_groups(), &[vec![0, 1]]);
    }

    #[test]
    fn symmetric_two_unit_case_is_one_half() {
        let input = input_from_densities(&[[4.0, 1.0], [1.0, 4.0]]);
        let fit = stacking_weights(&input, &StackingOptions::default(), &ctx()).unwrap();
        assert!((fit.weights()[0] - 0.5).abs() < 1e-9);
        assert!((fit.objective() - 2.5_f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn asymmetric_two_unit_case_matches_the_stationarity_condition() {
        // Stationarity: 1/(1+w) - 2/(3-2w) = 0, so w = 1/4 and
        // S = (ln 1.25 + ln 2.5) / 2.
        let input = input_from_densities(&[[2.0, 1.0], [1.0, 3.0]]);
        let fit = stacking_weights(&input, &StackingOptions::default(), &ctx()).unwrap();
        assert!((fit.weights()[0] - 0.25).abs() < 1e-5);
        assert!((fit.objective() - 0.5 * 3.125_f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn row_permutation_does_not_change_the_weights() {
        let rows = [[2.0, 1.0], [1.0, 3.0], [0.5, 0.7], [1.2, 0.4], [0.9, 2.0]];
        let a = stacking_weights(&input_from_densities(&rows), &StackingOptions::default(), &ctx())
            .unwrap();
        let mut permuted = rows;
        permuted.reverse();
        permuted.swap(1, 3);
        let b =
            stacking_weights(&input_from_densities(&permuted), &StackingOptions::default(), &ctx())
                .unwrap();
        for (x, y) in a.weights().iter().zip(b.weights()) {
            assert!((x - y).abs() < 1e-6);
        }
    }

    #[test]
    fn integer_unit_weights_equal_row_duplication() {
        let base = [[2.0, 1.0], [1.0, 3.0]];
        let weighted = stacking_weights_weighted(
            &input_from_densities(&base),
            &[2.0, 1.0],
            &StackingOptions::default(),
            &ctx(),
        )
        .unwrap();
        let duplicated = stacking_weights(
            &input_from_densities(&[base[0], base[0], base[1]]),
            &StackingOptions::default(),
            &ctx(),
        )
        .unwrap();
        assert!((weighted.weights()[0] - duplicated.weights()[0]).abs() < 1e-6);
    }

    #[test]
    fn far_apart_log_densities_stay_finite() {
        let input =
            StackingInput::from_rows(&[vec![-1000.0, -5000.0], vec![-1000.0, -4000.0]]).unwrap();
        let fit = stacking_weights(&input, &StackingOptions::default(), &ctx()).unwrap();
        assert!(fit.weights().iter().all(|w| w.is_finite()));
        assert!(fit.weights()[0] > 1.0 - 1e-9);
        assert!((fit.objective() + 1000.0).abs() < 1e-6);
    }

    #[test]
    fn bootstrap_is_deterministic_in_the_seed() {
        let input = input_from_densities(&[[2.0, 1.0], [1.0, 3.0], [0.5, 0.7], [1.2, 0.4]]);
        let options = StackingOptions::default();
        let a = bootstrap_stacking_weights(&input, 20, 7, &options, &ctx()).unwrap();
        let b = bootstrap_stacking_weights(&input, 20, 7, &options, &ctx()).unwrap();
        let c = bootstrap_stacking_weights(&input, 20, 8, &options, &ctx()).unwrap();
        assert_eq!(a, b);
        assert_ne!(a.weights_matrix(), c.weights_matrix());
        assert_eq!(a.weights_matrix().len(), 40);
        for row in a.weights_matrix().chunks_exact(2) {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        let summary = a.summary(&[0.025, 0.5, 0.975]).unwrap();
        assert!((summary.mean().iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(summary.quantiles()[0].1[0] <= summary.quantiles()[2].1[0]);
        assert!(summary.std_dev().iter().all(|s| s.is_finite() && *s >= 0.0));
    }

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(1)
    }

    #[test]
    fn zero_mass_is_distinct_from_positive_mass_and_zero_weight_omits_the_unit() {
        let zero = f64::NEG_INFINITY;
        assert!(StackingInput::from_log_measures(vec![zero, zero], 1, 2).is_err());
        let input = StackingInput::from_log_measures(vec![zero, 0.0, 0.0, 0.0], 2, 2).unwrap();
        let options = StackingOptions::default();
        let fit = stacking_weights(&input, &options, &ctx()).unwrap();
        assert!(fit.indistinguishable_groups().is_empty());
        assert!(fit.weights()[1] > 0.999);
        let omitted = stacking_weights_weighted(&input, &[0.0, 1.0], &options, &ctx()).unwrap();
        assert!(omitted.candidate_scores().iter().all(|v| v.is_finite()));
        assert_eq!(omitted.indistinguishable_groups(), &[vec![0, 1]]);
    }

    #[test]
    fn refusals_are_typed() {
        assert_eq!(StackingInput::new(vec![], 0, 2), Err(StackingError::EmptyValidation));
        assert_eq!(
            StackingInput::new(vec![0.0, 0.0], 2, 1),
            Err(StackingError::CandidateCount { got: 1 })
        );
        assert!(matches!(StackingInput::new(vec![0.0; 3], 2, 2), Err(StackingError::Shape(_))));
        assert_eq!(
            StackingInput::new(vec![0.0, f64::NAN], 1, 2),
            Err(StackingError::NonFiniteDensity { unit: 0, candidate: 1 })
        );
        assert!(matches!(
            StackingInput::new(vec![0.0, f64::NEG_INFINITY], 1, 2),
            Err(StackingError::NonFiniteDensity { .. })
        ));
        let input = input_from_densities(&[[1.0, 2.0], [2.0, 1.0]]);
        let options = StackingOptions::default();
        assert!(stacking_weights_weighted(&input, &[1.0], &options, &ctx()).is_err());
        assert!(stacking_weights_weighted(&input, &[1.0, -1.0], &options, &ctx()).is_err());
        assert!(stacking_weights_weighted(&input, &[0.0, 0.0], &options, &ctx()).is_err());
        assert!(matches!(
            bootstrap_stacking_weights(&input, 0, 1, &options, &ctx()),
            Err(StackingError::ReplicateCount { got: 0 })
        ));
        assert!(StackingOptions::new(0.0, 10).is_err());
        assert!(StackingOptions::new(1e-9, 0).is_err());
    }

    #[test]
    fn problem_and_replicate_sizes_are_bounded_by_the_execution_memory_budget_not_a_constant() {
        use antecedent_core::execution::AdmissionPool;

        let input = input_from_densities(&[[2.0, 1.0], [1.0, 3.0], [0.5, 0.7], [1.2, 0.4]]);
        let options = StackingOptions::default();
        let tight = ExecutionContext::for_tests(1).with_admission(AdmissionPool::fixed(1, 64));
        assert!(matches!(
            stacking_weights(&input, &options, &tight),
            Err(StackingError::Search { stop: "search.memory", .. })
        ));
        assert!(matches!(
            bootstrap_stacking_weights(&input, 1_000, 3, &options, &tight),
            Err(StackingError::Search { stop: "search.memory", .. })
        ));
        assert_eq!(tight.admission().available().bytes(), 64, "a refusal holds nothing");

        // 1 000 replicates were beyond the pool that refused them; a roomier pool admits
        // them and releases the lease afterwards. The count is not capped by a constant.
        let roomy = ExecutionContext::for_tests(1).with_admission(AdmissionPool::fixed(1, 1 << 20));
        let boot = bootstrap_stacking_weights(&input, 1_000, 3, &options, &roomy).unwrap();
        assert_eq!(boot.replicates(), 1_000);
        assert!(stacking_weights(&input, &options, &roomy).is_ok());
        assert_eq!(roomy.admission().available().bytes(), 1 << 20, "the lease is released");

        assert!(matches!(
            bootstrap_stacking_weights(&input, usize::MAX, 3, &options, &roomy),
            Err(StackingError::Search { .. })
        ));
    }
}
