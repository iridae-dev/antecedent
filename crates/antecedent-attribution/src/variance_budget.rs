//! Uncertainty budget kernel: the split of a composed output's variance among layers.
//!
//! A composed result's variance is apportioned to the layers that contribute uncertainty
//! (measurement, mechanism parameters, transport, structure choice, forecast noise, ...) so
//! that the shares sum to the total. A layer's share is its Shapley value under the
//! coalition value
//!
//! ```text
//! v(S) = Var( E[ Y | Z_S ] ),   v(empty) = 0,   v(all layers) = Var(Y),
//! ```
//!
//! where `Z_i` is layer `i`'s random input and a row index names the same joint draw in every
//! layer. Shapley effects are non-negative in expectation, remain defined for dependent
//! layers, and sum to `Var(Y)` by construction.
//!
//! # Estimating `v(S)`
//!
//! `v(S)` is estimated from the supplied draws alone, with no re-evaluation of the model, by
//! the within-neighbourhood form of the law of total variance,
//! `Var(E[Y | Z_S]) = Var(Y) - E[Var(Y | Z_S)]`:
//!
//! 1. the columns of `Z_S` are standardised (centred, divided by their population standard
//!    deviation); a column that is constant over the rows carries no information and is dropped
//!    and reported;
//! 2. each row `r` takes its `k` nearest rows in the standardised `Z_S` (Euclidean distance,
//!    the row itself always included; ties are broken by row index);
//! 3. `W_r` is the variance of `Y` over that neighbourhood, with divisor `k - 1`
//!    ([`VarianceConvention::Sample`]) or `k` ([`VarianceConvention::Population`]);
//! 4. `v(S) = clamp(Var(Y) - mean_r W_r, 0, Var(Y))`, with `Var(Y)` computed with divisor
//!    `n - 1` or `n` of the same convention.
//!
//! The neighbour search is exact. A one-dimensional coalition (one non-constant column in
//! total) is answered by sorting and a two-sided window, `O(n log n + n k)`; a wider coalition
//! scans all rows, `O(n^2 d)`, behind the single function `nearest_scan`, which a spatial
//! tree can replace without touching the rest.
//!
//! **Consistency.** With the sample convention `W_r` is unbiased for the conditional variance
//! when `Y` is homoscedastic over the neighbourhood, and its mean converges to
//! `E[Var(Y | Z_S)]` as `n` grows with `k >= 2` fixed, provided `E[Y | Z_S = z]` is continuous
//! (the neighbourhood radius shrinks to zero, so the neighbourhood mean is the conditional
//! mean). The rate falls with the number of non-constant columns of `Z_S`. The population
//! convention divides by `k`, which understates the conditional variance by the factor
//! `(k - 1) / k`, so it is consistent only as `k` also grows with `k / n -> 0`; it is the
//! exact plug-in form for a complete lattice whose neighbourhoods are whole cells.
//!
//! `v(all layers)` is the sample variance itself and `v(empty)` is zero, so the shares sum to
//! that variance up to floating-point rounding. Clipping to `[0, Var(Y)]` and the finite-draw
//! noise in `v(S)` do not break the sum: every permutation's marginal contributions
//! telescope from `v(empty)` to `v(all)`.
//!
//! # Layers supplied as a variance only
//!
//! A layer with no draws enters only when declared independent of every other layer and
//! additive in the output ([`VarianceDeclaration::IndependentAdditive`]); then
//! `v(S + {e}) = v(S) + sigma_e^2` exactly, its share is `sigma_e^2`, the other shares are
//! unchanged, and the total is `Var(Y) + sum sigma_e^2`. Without that declaration
//! ([`VarianceDeclaration::Undeclared`]) the variance is an unattributed remainder: counted
//! in the total, never apportioned.
//!
//! # Error from finite draws
//!
//! Permutation sampling contributes a per-layer Monte Carlo standard error (zero in exact
//! mode). Separately, the rows can be split into `B` disjoint batches (row `r` goes to batch
//! `r mod B`); the shares are recomputed per batch with the same permutation stream, and the
//! spread of those shares gives the standard error of the batch mean.
//!
//! # Resources
//!
//! No count is capped by a constant. The work of the plan (coalition evaluations times the
//! per-evaluation scan work) is admitted against the context's composition work limit before
//! anything runs, working memory is leased from the context's admission pool, and
//! cancellation is polled on a stride inside every neighbour search. Exact enumeration of the
//! `2^L` coalitions is chosen when its work and memory fit the context; otherwise permutation
//! sampling is used.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::borrow::Cow;

use rustc_hash::FxHashMap;
use thiserror::Error;

use antecedent_core::execution::AdmissionError;
use antecedent_core::{ComponentId, ExecutionContext, ShapleyConfig};
use antecedent_kernels::numeric::CompensatedSum;
use antecedent_stats::result_law::{AlignmentKey, DrawsLaw, jointly_usable};

use crate::coalition::Coalition;
use crate::error::AttributionError;
use crate::shapley::{CoalitionPayoff, ShapleyEstimate, estimate_shapley};

/// Logical operations between cancellation polls inside one neighbour search.
const POLL_WORK: usize = 1 << 16;

/// Bytes charged per retained coalition value (memo entry plus value table slot).
const BYTES_PER_COALITION: u128 = 64;

/// Errors of the uncertainty budget.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum BudgetError {
    /// No layer with draws was supplied.
    #[error("the budget needs at least one layer with draws")]
    NoLayers,
    /// Fewer than two rows.
    #[error("the budget needs at least two rows, found {rows}")]
    TooFewRows {
        /// Rows supplied.
        rows: usize,
    },
    /// A layer declared zero columns.
    #[error("layer `{layer}` declares zero columns")]
    NoColumns {
        /// Layer name.
        layer: String,
    },
    /// A value block whose length is not a whole number of rows.
    #[error("layer `{layer}` has {len} values, not a multiple of its {columns} columns")]
    RaggedBlock {
        /// Layer name.
        layer: String,
        /// Declared columns.
        columns: usize,
        /// Values supplied.
        len: usize,
    },
    /// A layer whose row count differs from the output's.
    #[error("layer `{layer}` has {found} rows, the output has {expected}")]
    RowMismatch {
        /// Layer name.
        layer: String,
        /// Rows of the output.
        expected: usize,
        /// Rows of the layer.
        found: usize,
    },
    /// A non-finite draw.
    #[error("layer `{layer}` has a non-finite value at row {row}, column {column}")]
    NonFinite {
        /// Layer name (`output` for the output draws).
        layer: String,
        /// Row index.
        row: usize,
        /// Column index.
        column: usize,
    },
    /// Two layers share a name.
    #[error("layer name `{name}` is used more than once")]
    DuplicateName {
        /// The repeated name.
        name: String,
    },
    /// A variance-only layer whose variance is negative or not finite.
    #[error("layer `{layer}` has an invalid variance")]
    InvalidVariance {
        /// Layer name.
        layer: String,
    },
    /// Neighbour count outside `2..=rows`.
    #[error("neighbour count {neighbours} must lie in 2..={rows}")]
    NeighboursOutOfRange {
        /// Requested count.
        neighbours: usize,
        /// Rows available.
        rows: usize,
    },
    /// Batch count that leaves a batch with fewer rows than neighbours.
    #[error("{batches} batches of {rows} rows cannot each hold {neighbours} neighbours")]
    BatchesOutOfRange {
        /// Requested batches.
        batches: usize,
        /// Rows available.
        rows: usize,
        /// Neighbour count.
        neighbours: usize,
    },
    /// An option outside its domain.
    #[error("invalid option: {option}")]
    InvalidOption {
        /// Which option.
        option: &'static str,
    },
    /// The output draws are not one coordinate.
    #[error("the output draws have {dimension} coordinates, not one")]
    OutputNotScalar {
        /// Coordinates of the output draw set.
        dimension: usize,
    },
    /// A weighted draw set: the estimator is unweighted and never resamples silently.
    #[error("`{layer}` carries draw weights, which the budget does not use")]
    WeightedDraws {
        /// Layer name (`output` for the output draws).
        layer: String,
    },
    /// A draw set whose rows are not declared rows of the output's joint draws.
    #[error(
        "`{layer}` is not jointly usable with the output draws: its alignment key is unaligned or differs"
    )]
    NotJointlyUsable {
        /// Layer name (`output` for the output draws).
        layer: String,
    },
    /// Failure of the shared attribution machinery: resource limits, cancellation, admission.
    #[error(transparent)]
    Attribution(#[from] AttributionError),
}

fn admission_error(error: AdmissionError) -> AttributionError {
    match error {
        AdmissionError::Cancelled => AttributionError::Cancelled,
        other => AttributionError::Budget { message: other.to_string() },
    }
}

/// How a variance-only layer is treated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum VarianceDeclaration {
    /// Independent of every other layer and additive in the output: apportioned exactly its
    /// own variance.
    IndependentAdditive,
    /// No such declaration: counted in the total, never apportioned.
    Undeclared,
}

/// Which variance divisors the estimator uses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum VarianceConvention {
    /// Divisor `n - 1` for the total and `k - 1` within a neighbourhood: consistent for fixed
    /// `k >= 2`.
    Sample,
    /// Divisor `n` for the total and `k` within a neighbourhood: exact on complete lattices
    /// whose neighbourhoods are whole cells.
    Population,
}

/// One layer's aligned draws: a row-major block of `rows x columns` values.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerDraws {
    name: String,
    columns: usize,
    values: Vec<f64>,
}

impl LayerDraws {
    /// A layer from its row-major draws.
    ///
    /// # Errors
    ///
    /// [`BudgetError::NoColumns`], [`BudgetError::RaggedBlock`] or [`BudgetError::NonFinite`].
    pub fn new(
        name: impl Into<String>,
        columns: usize,
        values: Vec<f64>,
    ) -> Result<Self, BudgetError> {
        let name = name.into();
        if columns == 0 {
            return Err(BudgetError::NoColumns { layer: name });
        }
        if !values.len().is_multiple_of(columns) {
            return Err(BudgetError::RaggedBlock { layer: name, columns, len: values.len() });
        }
        if let Some(at) = values.iter().position(|v| !v.is_finite()) {
            return Err(BudgetError::NonFinite {
                layer: name,
                row: at / columns,
                column: at % columns,
            });
        }
        Ok(Self { name, columns, values })
    }

    /// The layer name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Columns per row.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Rows supplied.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.values.len() / self.columns
    }
}

/// A layer known only by its variance.
#[derive(Clone, Debug, PartialEq)]
pub struct VarianceLayer {
    name: String,
    variance: f64,
    declaration: VarianceDeclaration,
}

impl VarianceLayer {
    /// A variance-only layer.
    ///
    /// # Errors
    ///
    /// [`BudgetError::InvalidVariance`] when `variance` is negative or not finite.
    pub fn new(
        name: impl Into<String>,
        variance: f64,
        declaration: VarianceDeclaration,
    ) -> Result<Self, BudgetError> {
        let name = name.into();
        if !variance.is_finite() || variance < 0.0 {
            return Err(BudgetError::InvalidVariance { layer: name });
        }
        Ok(Self { name, variance, declaration })
    }

    /// The layer name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The declared variance.
    #[must_use]
    pub const fn variance(&self) -> f64 {
        self.variance
    }

    /// How the layer is treated.
    #[must_use]
    pub const fn declaration(&self) -> VarianceDeclaration {
        self.declaration
    }
}

/// Validated inputs: the output draws and the layers.
#[derive(Clone, Debug, PartialEq)]
pub struct BudgetInputs {
    output: Vec<f64>,
    layers: Vec<LayerDraws>,
    variance_layers: Vec<VarianceLayer>,
}

impl BudgetInputs {
    /// Validate and bundle the output draws with the layers.
    ///
    /// # Errors
    ///
    /// [`BudgetError::TooFewRows`], [`BudgetError::NoLayers`], [`BudgetError::NonFinite`] in
    /// the output, [`BudgetError::RowMismatch`] and [`BudgetError::DuplicateName`].
    pub fn new(
        output: Vec<f64>,
        layers: Vec<LayerDraws>,
        variance_layers: Vec<VarianceLayer>,
    ) -> Result<Self, BudgetError> {
        let rows = output.len();
        if rows < 2 {
            return Err(BudgetError::TooFewRows { rows });
        }
        if layers.is_empty() {
            return Err(BudgetError::NoLayers);
        }
        if let Some(row) = output.iter().position(|v| !v.is_finite()) {
            return Err(BudgetError::NonFinite { layer: "output".to_owned(), row, column: 0 });
        }
        for layer in &layers {
            if layer.rows() != rows {
                return Err(BudgetError::RowMismatch {
                    layer: layer.name.clone(),
                    expected: rows,
                    found: layer.rows(),
                });
            }
        }
        let names = layers
            .iter()
            .map(LayerDraws::name)
            .chain(variance_layers.iter().map(VarianceLayer::name));
        let mut seen: Vec<&str> = Vec::new();
        for name in names {
            if seen.contains(&name) {
                return Err(BudgetError::DuplicateName { name: name.to_owned() });
            }
            seen.push(name);
        }
        Ok(Self { output, layers, variance_layers })
    }

    /// Rows (joint draws).
    #[must_use]
    pub fn rows(&self) -> usize {
        self.output.len()
    }

    /// Layers with draws.
    #[must_use]
    pub fn layers(&self) -> &[LayerDraws] {
        &self.layers
    }

    /// Validate and bundle an output and layers that are draw sets of result laws, taking the
    /// row pairing from their alignment keys rather than from the caller's word.
    ///
    /// The output and every layer must carry one shared, declared alignment key
    /// ([`antecedent_stats::result_law::jointly_usable`]): rows are then one joint realization
    /// of the layers and the output, which is what the budget's neighbourhoods assume. The
    /// estimator is the one of [`BudgetInputs::new`] and sees the same values.
    ///
    /// # Errors
    ///
    /// [`BudgetError::OutputNotScalar`] for an output that is not one coordinate;
    /// [`BudgetError::WeightedDraws`] for a weighted draw set (the estimator is unweighted and
    /// never resamples silently); [`BudgetError::NotJointlyUsable`] for a layer whose key is
    /// unaligned or differs from the output's; then the errors of [`BudgetInputs::new`].
    pub fn from_aligned(
        output: &DrawsLaw,
        layers: &[AlignedLayer],
        variance_layers: Vec<VarianceLayer>,
    ) -> Result<Self, BudgetError> {
        if output.dimension() != 1 {
            return Err(BudgetError::OutputNotScalar { dimension: output.dimension() });
        }
        if output.weights().is_some() {
            return Err(BudgetError::WeightedDraws { layer: "output".to_owned() });
        }
        if matches!(output.alignment(), AlignmentKey::Unaligned) {
            return Err(BudgetError::NotJointlyUsable { layer: "output".to_owned() });
        }
        let mut blocks = Vec::with_capacity(layers.len());
        for layer in layers {
            let law = layer.law();
            if law.weights().is_some() {
                return Err(BudgetError::WeightedDraws { layer: layer.name().to_owned() });
            }
            if !jointly_usable(output.alignment(), law.alignment()) {
                return Err(BudgetError::NotJointlyUsable { layer: layer.name().to_owned() });
            }
            blocks.push(LayerDraws::new(layer.name(), law.dimension(), law.values().to_vec())?);
        }
        Self::new(output.values().to_vec(), blocks, variance_layers)
    }
}

/// One layer of the budget as a draw set of a result law: its name and its draws, whose
/// alignment key says which output draws they pair with.
#[derive(Clone, Debug, PartialEq)]
pub struct AlignedLayer {
    name: String,
    law: DrawsLaw,
}

impl AlignedLayer {
    /// A layer from its draw set.
    #[must_use]
    pub fn new(name: impl Into<String>, law: DrawsLaw) -> Self {
        Self { name: name.into(), law }
    }

    /// The layer name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The layer's draws.
    #[must_use]
    pub const fn law(&self) -> &DrawsLaw {
        &self.law
    }
}

/// Caller-declared settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BudgetOptions {
    neighbours: Option<usize>,
    batches: usize,
    permutations: Option<usize>,
    seed: u64,
    convention: VarianceConvention,
}

impl BudgetOptions {
    /// Defaults: [`default_neighbours`], one batch (no batch error), [`default_permutations`],
    /// [`VarianceConvention::Sample`].
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            neighbours: None,
            batches: 1,
            permutations: None,
            seed,
            convention: VarianceConvention::Sample,
        }
    }

    /// Declare the neighbour count `k`.
    #[must_use]
    pub const fn with_neighbours(mut self, neighbours: usize) -> Self {
        self.neighbours = Some(neighbours);
        self
    }

    /// Declare the number of disjoint row batches `B` for the finite-draw error (`1` reports
    /// none).
    #[must_use]
    pub const fn with_batches(mut self, batches: usize) -> Self {
        self.batches = batches;
        self
    }

    /// Declare the permutation count used when exact enumeration is not admitted.
    #[must_use]
    pub const fn with_permutations(mut self, permutations: usize) -> Self {
        self.permutations = Some(permutations);
        self
    }

    /// Choose the variance divisors.
    #[must_use]
    pub const fn with_convention(mut self, convention: VarianceConvention) -> Self {
        self.convention = convention;
        self
    }
}

/// Default neighbour count for `n_rows` rows: the smallest `k >= 2` with `k^3 >= n_rows`,
/// at most `n_rows`. It grows with the sample, so the neighbourhood radius shrinks while
/// each neighbourhood keeps enough rows for a stable variance.
#[must_use]
pub fn default_neighbours(n_rows: usize) -> usize {
    let mut k = 2usize;
    while k.saturating_mul(k).saturating_mul(k) < n_rows {
        k += 1;
    }
    k.min(n_rows)
}

/// Default permutation count for `layers` layers: eight per layer, at least 64.
#[must_use]
pub fn default_permutations(layers: usize) -> usize {
    layers.saturating_mul(8).max(64)
}

/// How the Shapley values were obtained.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BudgetMode {
    /// Every coalition enumerated.
    Exact,
    /// Permutation sampling.
    Sampled {
        /// Permutations drawn.
        permutations: usize,
    },
}

/// Whether the draw-based part of the output had any variance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BudgetState {
    /// The output draws vary; shares are apportioned.
    Apportioned,
    /// The output draws are constant: every draw-layer share is zero, nothing is divided.
    ZeroOutputVariance,
}

/// How a layer's share arose.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum LayerStanding {
    /// A layer with draws: its Shapley value.
    Apportioned,
    /// A variance-only layer declared independent and additive: exactly its variance.
    IndependentAdditive,
    /// A variance-only layer with no declaration: counted in the total, share zero.
    Unattributed,
}

/// One layer's entry in the budget.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerShare {
    name: String,
    standing: LayerStanding,
    share: f64,
    mc_stderr: f64,
    batch_stderr: Option<f64>,
}

impl LayerShare {
    /// Layer name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// How the share arose.
    #[must_use]
    pub const fn standing(&self) -> LayerStanding {
        self.standing
    }

    /// The variance share (zero for an unattributed layer).
    #[must_use]
    pub const fn share(&self) -> f64 {
        self.share
    }

    /// Permutation-sampling standard error of the share (zero in exact mode and for
    /// variance-only layers).
    #[must_use]
    pub const fn mc_stderr(&self) -> f64 {
        self.mc_stderr
    }

    /// Standard error of the share's batch mean, from estimating `v(S)` on finite draws.
    /// `None` with one batch and for variance-only layers.
    #[must_use]
    pub const fn batch_stderr(&self) -> Option<f64> {
        self.batch_stderr
    }
}

/// A column dropped for being constant over the rows.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DroppedColumn {
    /// Layer name.
    pub layer: String,
    /// Column index within the layer.
    pub column: usize,
}

/// The uncertainty budget of a composed output.
#[derive(Clone, Debug, PartialEq)]
pub struct VarianceBudget {
    layers: Vec<LayerShare>,
    total_variance: f64,
    output_variance: f64,
    sum_of_shares: f64,
    unattributed: f64,
    closure_residual: f64,
    state: BudgetState,
    mode: BudgetMode,
    neighbours: usize,
    batches: usize,
    convention: VarianceConvention,
    dropped: Vec<DroppedColumn>,
    seed: u64,
}

impl VarianceBudget {
    /// Layers with draws first (input order), then variance-only layers.
    #[must_use]
    pub fn layers(&self) -> &[LayerShare] {
        &self.layers
    }

    /// Total variance: the output draws' variance plus every variance-only layer.
    #[must_use]
    pub const fn total_variance(&self) -> f64 {
        self.total_variance
    }

    /// Variance of the output draws alone.
    #[must_use]
    pub const fn output_variance(&self) -> f64 {
        self.output_variance
    }

    /// Sum of the shares.
    #[must_use]
    pub const fn sum_of_shares(&self) -> f64 {
        self.sum_of_shares
    }

    /// Variance of undeclared variance-only layers: in the total, in no share.
    #[must_use]
    pub const fn unattributed_variance(&self) -> f64 {
        self.unattributed
    }

    /// `|sum of shares + unattributed - total|`, zero up to rounding.
    #[must_use]
    pub const fn closure_residual(&self) -> f64 {
        self.closure_residual
    }

    /// Whether the output draws varied.
    #[must_use]
    pub const fn state(&self) -> BudgetState {
        self.state
    }

    /// Exact enumeration or permutation sampling.
    #[must_use]
    pub const fn mode(&self) -> BudgetMode {
        self.mode
    }

    /// Neighbour count used.
    #[must_use]
    pub const fn neighbours(&self) -> usize {
        self.neighbours
    }

    /// Batches used for the finite-draw error.
    #[must_use]
    pub const fn batches(&self) -> usize {
        self.batches
    }

    /// Variance divisors used.
    #[must_use]
    pub const fn convention(&self) -> VarianceConvention {
        self.convention
    }

    /// Constant columns dropped from the coalitions.
    #[must_use]
    pub fn dropped_columns(&self) -> &[DroppedColumn] {
        &self.dropped
    }

    /// The seed of the permutation stream.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }
}

/// Variance of `values` with divisor `n - 1` or `n`.
fn variance_of(values: &[f64], convention: VarianceConvention) -> f64 {
    let n = values.len() as f64;
    let mean = CompensatedSum::of(values.iter().copied()) / n;
    let ss = CompensatedSum::of(values.iter().map(|v| (v - mean) * (v - mean)));
    match convention {
        VarianceConvention::Sample => ss / (n - 1.0),
        VarianceConvention::Population => ss / n,
    }
}

/// Whether every value equals the first.
#[allow(clippy::float_cmp, reason = "constancy means bitwise equality of the supplied draws")]
fn is_constant(values: &[f64]) -> bool {
    values.first().is_none_or(|first| values.iter().all(|v| v == first))
}

/// A layer's standardised, non-constant columns.
struct StdLayer {
    /// Source column of each kept column.
    kept: Vec<usize>,
    /// Row-major `rows x kept.len()` standardised values.
    z: Vec<f64>,
}

/// The rows of one game: output, total variance and standardised layers.
struct Table<'a> {
    rows: usize,
    y: Cow<'a, [f64]>,
    total: f64,
    layers: Vec<StdLayer>,
    declared_columns: usize,
    dropped: Vec<(usize, usize)>,
}

impl<'a> Table<'a> {
    /// Standardise `raw` (`(columns, row-major values)` per layer) against `y`.
    fn build(y: Cow<'a, [f64]>, raw: &[(usize, &[f64])], convention: VarianceConvention) -> Self {
        let rows = y.len();
        let total = variance_of(&y, convention);
        let mut layers = Vec::with_capacity(raw.len());
        let mut dropped = Vec::new();
        let mut declared_columns = 0usize;
        let mut column = Vec::with_capacity(rows);
        for (layer, &(d, values)) in raw.iter().enumerate() {
            declared_columns += d;
            let mut kept = Vec::new();
            let mut moments = Vec::new();
            for j in 0..d {
                column.clear();
                column.extend((0..rows).map(|r| values[r * d + j]));
                if is_constant(&column) {
                    dropped.push((layer, j));
                    continue;
                }
                let mean = CompensatedSum::of(column.iter().copied()) / rows as f64;
                let ss = CompensatedSum::of(column.iter().map(|x| (x - mean) * (x - mean)));
                let sd = (ss / rows as f64).sqrt();
                if sd > 0.0 && sd.is_finite() {
                    kept.push(j);
                    moments.push((mean, sd));
                } else {
                    dropped.push((layer, j));
                }
            }
            let m = kept.len();
            let mut z = vec![0.0; rows * m];
            for r in 0..rows {
                for (c, &j) in kept.iter().enumerate() {
                    let (mean, sd) = moments[c];
                    z[r * m + c] = (values[r * d + j] - mean) / sd;
                }
            }
            layers.push(StdLayer { kept, z });
        }
        Self { rows, y, total, layers, declared_columns, dropped }
    }
}

/// Work of one coalition evaluation: an upper bound on the all-pairs scan over every declared
/// column plus neighbourhood variances.
fn evaluation_work(rows: usize, columns: usize, neighbours: usize) -> u128 {
    let n = rows as u128;
    n * n * (columns.max(1) as u128) + n * (neighbours as u128) + n
}

/// Sum of squared deviations of `y` over the rows `idx` about their mean.
fn neighbourhood_ss(y: &[f64], idx: &[usize]) -> f64 {
    let mean = idx.iter().map(|&j| y[j]).sum::<f64>() / idx.len() as f64;
    idx.iter().map(|&j| (y[j] - mean) * (y[j] - mean)).sum()
}

/// The `k` entries of `dist` (`(squared distance, row)`) nearest to row `row`, written to
/// `out`. The row itself ranks first among equal distances, then lower row indices.
///
/// This is the one function boundary a spatial tree can replace.
fn nearest_scan(dist: &mut [(f64, usize)], row: usize, k: usize, out: &mut Vec<usize>) {
    dist.select_nth_unstable_by(k - 1, |a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| (a.1 != row).cmp(&(b.1 != row)))
            .then_with(|| a.1.cmp(&b.1))
    });
    out.clear();
    out.extend(dist[..k].iter().map(|entry| entry.1));
}

/// Reusable buffers of one evaluator.
#[derive(Default)]
struct Scratch {
    zs: Vec<f64>,
    dist: Vec<(f64, usize)>,
    idx: Vec<usize>,
    order: Vec<usize>,
    ys: Vec<f64>,
}

/// `v(S)` over one table, memoised per coalition. A pure function of the coalition.
struct SubsetPayoff<'t> {
    table: &'t Table<'t>,
    neighbours: usize,
    convention: VarianceConvention,
    within_divisor: f64,
    work: usize,
    ctx: &'t ExecutionContext,
    memo: FxHashMap<Coalition, f64>,
    scratch: Scratch,
}

impl<'t> SubsetPayoff<'t> {
    fn new(
        table: &'t Table<'t>,
        neighbours: usize,
        convention: VarianceConvention,
        ctx: &'t ExecutionContext,
    ) -> Self {
        let within_divisor = match convention {
            VarianceConvention::Sample => (neighbours - 1) as f64,
            VarianceConvention::Population => neighbours as f64,
        };
        let work = usize::try_from(evaluation_work(table.rows, table.declared_columns, neighbours))
            .unwrap_or(usize::MAX);
        Self {
            table,
            neighbours,
            convention,
            within_divisor,
            work,
            ctx,
            memo: FxHashMap::default(),
            scratch: Scratch::default(),
        }
    }

    /// Mean within-neighbourhood variance of `y` for the coalition with `members`.
    fn mean_within_variance(
        &mut self,
        members: &[usize],
        columns: usize,
    ) -> Result<f64, AttributionError> {
        let table = self.table;
        let (n, k) = (table.rows, self.neighbours);
        let y: &[f64] = &table.y;
        let scratch = &mut self.scratch;
        let mut sum = CompensatedSum::default();
        if columns == 1 {
            let Some(layer) =
                members.iter().map(|&i| &table.layers[i]).find(|l| !l.kept.is_empty())
            else {
                return Ok(0.0);
            };
            let z = &layer.z;
            scratch.order.clear();
            scratch.order.extend(0..n);
            scratch.order.sort_unstable_by(|&a, &b| z[a].total_cmp(&z[b]).then(a.cmp(&b)));
            scratch.ys.clear();
            scratch.ys.extend(scratch.order.iter().map(|&j| y[j]));
            let order = &scratch.order;
            let ys = &scratch.ys;
            let stride = (POLL_WORK / k).max(1);
            for p in 0..n {
                if p % stride == 0 && self.ctx.cancellation.is_cancelled() {
                    return Err(AttributionError::Cancelled);
                }
                let (mut lo, mut hi) = (p, p);
                while hi - lo + 1 < k {
                    let left = (lo > 0).then(|| z[order[p]] - z[order[lo - 1]]);
                    let right = (hi + 1 < n).then(|| z[order[hi + 1]] - z[order[p]]);
                    let take_left = match (left, right) {
                        (Some(l), Some(r)) => l <= r,
                        (Some(_), None) => true,
                        _ => false,
                    };
                    if take_left {
                        lo -= 1;
                    } else {
                        hi += 1;
                    }
                }
                let window = &ys[lo..=hi];
                let mean = window.iter().sum::<f64>() / k as f64;
                sum.add(window.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>());
            }
        } else {
            scratch.zs.clear();
            for r in 0..n {
                for &i in members {
                    let layer = &table.layers[i];
                    let m = layer.kept.len();
                    scratch.zs.extend_from_slice(&layer.z[r * m..(r + 1) * m]);
                }
            }
            let m = columns;
            let stride = (POLL_WORK / (n * m).max(1)).max(1);
            for r in 0..n {
                if r % stride == 0 && self.ctx.cancellation.is_cancelled() {
                    return Err(AttributionError::Cancelled);
                }
                scratch.dist.clear();
                let zr = &scratch.zs[r * m..(r + 1) * m];
                for j in 0..n {
                    let zj = &scratch.zs[j * m..(j + 1) * m];
                    let d: f64 = zr.iter().zip(zj).map(|(a, b)| (a - b) * (a - b)).sum();
                    scratch.dist.push((d, j));
                }
                nearest_scan(&mut scratch.dist, r, k, &mut scratch.idx);
                sum.add(neighbourhood_ss(y, &scratch.idx));
            }
        }
        Ok(sum.total() / self.within_divisor / n as f64)
    }

    fn compute(&mut self, coalition: &Coalition) -> Result<f64, AttributionError> {
        let table = self.table;
        let members: Vec<usize> =
            (0..table.layers.len()).filter(|&i| coalition.contains(i)).collect();
        if members.is_empty() {
            return Ok(0.0);
        }
        if members.len() == table.layers.len() {
            return Ok(table.total);
        }
        let columns: usize = members.iter().map(|&i| table.layers[i].kept.len()).sum();
        if columns == 0 {
            return Ok(0.0);
        }
        let within = self.mean_within_variance(&members, columns)?;
        Ok((table.total - within).clamp(0.0, table.total))
    }
}

impl CoalitionPayoff for SubsetPayoff<'_> {
    fn value(&mut self, coalition: &Coalition) -> Result<f64, AttributionError> {
        if let Some(&v) = self.memo.get(coalition) {
            return Ok(v);
        }
        let v = self.compute(coalition)?;
        self.memo.insert(coalition.clone(), v);
        Ok(v)
    }

    fn fork<'a>(&'a self) -> Option<Box<dyn CoalitionPayoff + Send + 'a>> {
        Some(Box::new(SubsetPayoff::new(self.table, self.neighbours, self.convention, self.ctx)))
    }

    fn samples_per_evaluation(&self) -> usize {
        self.work
    }
}

/// The Shapley values of `table`'s layers.
fn run_game(
    table: &Table<'_>,
    neighbours: usize,
    convention: VarianceConvention,
    players: &[ComponentId],
    config: &ShapleyConfig,
    ctx: &ExecutionContext,
) -> Result<ShapleyEstimate, AttributionError> {
    let mut payoff = SubsetPayoff::new(table, neighbours, convention, ctx);
    estimate_shapley(players, config, &mut payoff, ctx)
}

fn size_limit(requested: u128, max: u128) -> AttributionError {
    AttributionError::SizeLimit {
        kind: "variance budget work",
        requested: usize::try_from(requested).unwrap_or(usize::MAX),
        max: usize::try_from(max).unwrap_or(usize::MAX),
    }
}

/// Compute the uncertainty budget of `inputs`.
///
/// # Errors
///
/// [`BudgetError::NeighboursOutOfRange`], [`BudgetError::BatchesOutOfRange`],
/// [`BudgetError::InvalidOption`], and [`BudgetError::Attribution`] carrying
/// [`AttributionError::SizeLimit`] when the planned work exceeds the context's composition
/// work limit, [`AttributionError::Budget`] when working memory is not admitted, or
/// [`AttributionError::Cancelled`].
#[allow(
    clippy::too_many_lines,
    reason = "one sequential plan: validate, plan resources, run the game, run the batches, assemble"
)]
pub fn variance_budget(
    inputs: &BudgetInputs,
    options: &BudgetOptions,
    ctx: &ExecutionContext,
) -> Result<VarianceBudget, BudgetError> {
    let n = inputs.rows();
    let layer_count = inputs.layers.len();
    let convention = options.convention;
    let k = options.neighbours.unwrap_or_else(|| default_neighbours(n));
    if k < 2 || k > n {
        return Err(BudgetError::NeighboursOutOfRange { neighbours: k, rows: n });
    }
    let batches = options.batches;
    if batches == 0 {
        return Err(BudgetError::InvalidOption { option: "batches must be at least 1" });
    }
    if batches >= 2 && n / batches < k {
        return Err(BudgetError::BatchesOutOfRange { batches, rows: n, neighbours: k });
    }
    if options.permutations == Some(0) {
        return Err(BudgetError::InvalidOption { option: "permutations must be at least 1" });
    }
    let players: Vec<ComponentId> = (0..layer_count)
        .map(|i| u32::try_from(i).map(ComponentId::from_raw))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            BudgetError::Attribution(size_limit(layer_count as u128, u128::from(u32::MAX)))
        })?;

    let raw: Vec<(usize, &[f64])> =
        inputs.layers.iter().map(|l| (l.columns, l.values.as_slice())).collect();
    let table = Table::build(Cow::Borrowed(inputs.output.as_slice()), &raw, convention);
    let degenerate = is_constant(&inputs.output);
    let output_variance = if degenerate { 0.0 } else { table.total };
    let columns = table.declared_columns;

    let mut phi = vec![0.0; layer_count];
    let mut mc = vec![0.0; layer_count];
    let mut batch_stderr: Vec<Option<f64>> = vec![None; layer_count];
    let mut mode = BudgetMode::Exact;

    if !degenerate {
        // Plan: exact enumeration when its work and memory fit the context, else sampling.
        let work = evaluation_work(n, columns, k);
        let work_limit = u128::from(ctx.composition_work_limit());
        let per_payoff = (n as u128) * (columns as u128 * 8 + 24);
        let fixed = 2 * (n as u128) * (columns as u128 * 8 + 8)
            + (u128::from(ctx.parallelism.max_threads.get()) + 1) * per_payoff;
        let exact_coalitions = (layer_count < 100).then(|| 1u128 << layer_count);
        let memory_limit = ctx.memory_limit_bytes().map(u128::from);
        let exact_admitted = layer_count <= 63
            && exact_coalitions.is_some_and(|c| {
                c.saturating_mul(work) <= work_limit
                    && memory_limit.is_none_or(|m| {
                        fixed.saturating_add(c.saturating_mul(BYTES_PER_COALITION)) <= m
                    })
            });
        let (config, planned) = if exact_admitted {
            let config = ShapleyConfig::exact()
                .with_max_exact_components(layer_count)
                .with_seed(options.seed);
            (config, exact_coalitions.unwrap_or(0))
        } else {
            let permutations =
                options.permutations.unwrap_or_else(|| default_permutations(layer_count));
            mode = BudgetMode::Sampled { permutations };
            let planned = (permutations as u128).saturating_mul(layer_count as u128 + 1);
            (ShapleyConfig::permutation(permutations).with_seed(options.seed), planned)
        };
        let planned_work = planned.saturating_mul(work);
        if planned_work > work_limit {
            return Err(size_limit(planned_work, work_limit).into());
        }
        let bytes =
            u64::try_from(fixed.saturating_add(planned.saturating_mul(BYTES_PER_COALITION)))
                .map_err(|_| AttributionError::Budget {
                    message: "variance budget bytes overflow".into(),
                })?;
        let _lease = ctx.acquire_admission(0, bytes).map_err(admission_error)?;

        let estimate = run_game(&table, k, convention, &players, &config, ctx)?;
        phi.copy_from_slice(&estimate.values);
        if let Some(stderr) = &estimate.component_mc_stderr {
            mc.copy_from_slice(stderr);
        }

        if batches >= 2 {
            let mut per_batch: Vec<Vec<f64>> = Vec::with_capacity(batches);
            for b in 0..batches {
                let picked: Vec<usize> = (b..n).step_by(batches).collect();
                let y: Vec<f64> = picked.iter().map(|&r| inputs.output[r]).collect();
                let blocks: Vec<Vec<f64>> = inputs
                    .layers
                    .iter()
                    .map(|l| {
                        picked
                            .iter()
                            .flat_map(|&r| {
                                l.values[r * l.columns..(r + 1) * l.columns].iter().copied()
                            })
                            .collect()
                    })
                    .collect();
                let batch_raw: Vec<(usize, &[f64])> = inputs
                    .layers
                    .iter()
                    .zip(&blocks)
                    .map(|(l, block)| (l.columns, block.as_slice()))
                    .collect();
                let batch_table = Table::build(Cow::Owned(y), &batch_raw, convention);
                let est = run_game(&batch_table, k, convention, &players, &config, ctx)?;
                per_batch.push(est.values);
            }
            let count = batches as f64;
            for (i, slot) in batch_stderr.iter_mut().enumerate() {
                let mean = per_batch.iter().map(|v| v[i]).sum::<f64>() / count;
                let ss: f64 = per_batch.iter().map(|v| (v[i] - mean) * (v[i] - mean)).sum();
                *slot = Some((ss / (count - 1.0) / count).sqrt());
            }
        }
    }

    let mut entries: Vec<LayerShare> = inputs
        .layers
        .iter()
        .enumerate()
        .map(|(i, layer)| LayerShare {
            name: layer.name.clone(),
            standing: LayerStanding::Apportioned,
            share: phi[i],
            mc_stderr: mc[i],
            batch_stderr: batch_stderr[i],
        })
        .collect();
    let mut additive = CompensatedSum::default();
    let mut unattributed = CompensatedSum::default();
    for layer in &inputs.variance_layers {
        let (standing, share) = match layer.declaration {
            VarianceDeclaration::IndependentAdditive => {
                additive.add(layer.variance);
                (LayerStanding::IndependentAdditive, layer.variance)
            }
            VarianceDeclaration::Undeclared => {
                unattributed.add(layer.variance);
                (LayerStanding::Unattributed, 0.0)
            }
        };
        entries.push(LayerShare {
            name: layer.name.clone(),
            standing,
            share,
            mc_stderr: 0.0,
            batch_stderr: None,
        });
    }
    let (additive, unattributed) = (additive.total(), unattributed.total());
    let sum_of_shares = CompensatedSum::of(entries.iter().map(LayerShare::share));
    let total_variance = output_variance + additive + unattributed;
    let dropped = table
        .dropped
        .iter()
        .map(|&(layer, column)| DroppedColumn { layer: inputs.layers[layer].name.clone(), column })
        .collect();
    Ok(VarianceBudget {
        layers: entries,
        total_variance,
        output_variance,
        sum_of_shares,
        unattributed,
        closure_residual: (sum_of_shares + unattributed - total_variance).abs(),
        state: if degenerate { BudgetState::ZeroOutputVariance } else { BudgetState::Apportioned },
        mode,
        neighbours: k,
        batches,
        convention,
        dropped,
        seed: options.seed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_core::CancellationToken;

    const EPS: f64 = 1e-12;

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(1)
    }

    /// Full factorial grid: row-major `(a, b)` for every `a` in `av`, then every `b` in `bv`.
    fn grid(av: &[f64], bv: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for &x in av {
            for &y in bv {
                a.push(x);
                b.push(y);
            }
        }
        (a, b)
    }

    fn layer(name: &str, values: Vec<f64>) -> LayerDraws {
        LayerDraws::new(name, 1, values).unwrap()
    }

    fn population(k: usize) -> BudgetOptions {
        BudgetOptions::new(7).with_neighbours(k).with_convention(VarianceConvention::Population)
    }

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= EPS * expected.abs().max(1.0),
            "{actual} != {expected}"
        );
    }

    fn assert_closure(budget: &VarianceBudget) {
        let total = budget.total_variance();
        assert!(
            (budget.sum_of_shares() + budget.unattributed_variance() - total).abs()
                <= EPS * total.max(1.0),
            "shares do not close on the total"
        );
        assert!(budget.closure_residual() <= EPS * total.max(1.0));
    }

    /// `A in {-1,0,1}`, `B in {-3,0,3}`, a full grid of 9 rows, cell size 3.
    fn additive_grid() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (a, b) = grid(&[-1.0, 0.0, 1.0], &[-3.0, 0.0, 3.0]);
        let y = a.iter().zip(&b).map(|(x, z)| x + z).collect();
        (a, b, y)
    }

    #[test]
    #[allow(clippy::float_cmp, reason = "an exact mode has a Monte Carlo error of zero")]
    fn additive_independent_layers_get_their_own_variances() {
        // Population variances: Var(A) = (1 + 0 + 1) / 3 = 2/3, Var(B) = (9 + 0 + 9) / 3 = 6,
        // so Var(Y) = 20/3 (A and B are exactly uncorrelated on the grid).
        // k = 3 = cell size: for {A} the neighbours are the three rows with the same A, whose
        // Y varies only through B, so the mean within-variance is 6 and v({A}) = 20/3 - 6 =
        // 2/3. Likewise v({B}) = 20/3 - 2/3 = 6. Shapley of A = (v(A) + v(AB) - v(B)) / 2
        // = (2/3 + 20/3 - 6) / 2 = 2/3, and B gets 6.
        let (a, b, y) = additive_grid();
        let inputs = BudgetInputs::new(y, vec![layer("a", a), layer("b", b)], vec![]).unwrap();
        let budget = variance_budget(&inputs, &population(3), &ctx()).unwrap();
        close(budget.layers()[0].share(), 2.0 / 3.0);
        close(budget.layers()[1].share(), 6.0);
        close(budget.total_variance(), 20.0 / 3.0);
        assert_eq!(budget.mode(), BudgetMode::Exact);
        assert_eq!(budget.layers()[0].mc_stderr(), 0.0);
        assert_eq!(budget.state(), BudgetState::Apportioned);
        assert_closure(&budget);
    }

    #[test]
    fn a_layer_outside_the_output_gets_nothing() {
        // Y = A on a 3 x 3 grid of (A, C), k = 3. Var(Y) = Var(A) = T. For {A} the
        // neighbours share A, Y is constant on them, so v({A}) = T. For {C} the neighbours
        // share C and carry all three A values, so the within-variance is T and v({C}) = 0.
        // Shapley: A = (T + T - 0) / 2 = T, C = (0 + T - T) / 2 = 0.
        let (a, c) = grid(&[1.0, 2.0, 4.0], &[5.0, 6.0, 7.0]);
        let y = a.clone();
        let inputs = BudgetInputs::new(y, vec![layer("a", a), layer("c", c)], vec![]).unwrap();
        let budget = variance_budget(&inputs, &population(3), &ctx()).unwrap();
        let t = budget.output_variance();
        close(budget.layers()[0].share(), t);
        assert!(budget.layers()[1].share().abs() <= EPS * t);
        assert_closure(&budget);
    }

    #[test]
    fn a_pure_interaction_splits_evenly() {
        // A, B in {-1,0,1} on the full grid, Y = A * B, k = 3. Mean(Y) = 0 and
        // Var(Y) = E[A^2] E[B^2] = (2/3)(2/3) = 4/9. For {A}: within a cell the Y values are
        // A * {-1,0,1}, whose mean is 0 and population variance is A^2 * 2/3; averaged over
        // rows that is (2/3)(2/3) = 4/9, so v({A}) = 0, and v({B}) = 0 likewise.
        // Shapley: each = (0 + 4/9 - 0) / 2 = 2/9.
        let (a, b) = grid(&[-1.0, 0.0, 1.0], &[-1.0, 0.0, 1.0]);
        let y = a.iter().zip(&b).map(|(x, z)| x * z).collect();
        let inputs = BudgetInputs::new(y, vec![layer("a", a), layer("b", b)], vec![]).unwrap();
        let budget = variance_budget(&inputs, &population(3), &ctx()).unwrap();
        close(budget.layers()[0].share(), 2.0 / 9.0);
        close(budget.layers()[1].share(), 2.0 / 9.0);
        assert_closure(&budget);
    }

    #[test]
    fn perfectly_dependent_layers_split_evenly() {
        // A takes -2, -1, 1, 2, each on three rows; B = A; Y = A + B = 2A takes -4, -2, 2, 4,
        // so Var(Y) = (16 + 4 + 4 + 16) / 4 = 10. With k = 3 the neighbours of a row are the
        // three rows sharing its A (distance 0), on which Y is constant: v({A}) = v({B}) = 10
        // = v({A, B}). Shapley: each = (10 + 10 - 10) / 2 = 5.
        let a: Vec<f64> =
            [-2.0, -1.0, 1.0, 2.0].iter().flat_map(|&v| std::iter::repeat_n(v, 3)).collect();
        let y = a.iter().map(|v| 2.0 * v).collect();
        let inputs =
            BudgetInputs::new(y, vec![layer("a", a.clone()), layer("b", a)], vec![]).unwrap();
        let budget = variance_budget(&inputs, &population(3), &ctx()).unwrap();
        close(budget.layers()[0].share(), 5.0);
        close(budget.layers()[1].share(), 5.0);
        assert_closure(&budget);
    }

    #[test]
    fn the_sample_convention_uses_its_own_divisors() {
        // A, B in {-1, 1} on the 2 x 2 grid, Y = A + B, k = 2. Sample total variance:
        // Y = -2, 0, 0, 2, so Var(Y) = 8 / 3. For {A}: the neighbours are the two rows with
        // the same A, Y = A - 1, A + 1, whose sample variance (divisor 1) is 2, so
        // v({A}) = 8/3 - 2 = 2/3 and v({B}) = 2/3. Shapley: (2/3 + 8/3 - 2/3) / 2 = 4/3 each.
        let (a, b) = grid(&[-1.0, 1.0], &[-1.0, 1.0]);
        let y = a.iter().zip(&b).map(|(x, z)| x + z).collect();
        let inputs = BudgetInputs::new(y, vec![layer("a", a), layer("b", b)], vec![]).unwrap();
        let options = BudgetOptions::new(1).with_neighbours(2);
        let budget = variance_budget(&inputs, &options, &ctx()).unwrap();
        close(budget.total_variance(), 8.0 / 3.0);
        close(budget.layers()[0].share(), 4.0 / 3.0);
        close(budget.layers()[1].share(), 4.0 / 3.0);
        assert_eq!(budget.convention(), VarianceConvention::Sample);
    }

    #[test]
    fn three_layers_close_on_the_sample_variance() {
        let rows = 30usize;
        let col =
            |m: usize, p: usize| -> Vec<f64> { (0..rows).map(|i| ((i * m) % p) as f64).collect() };
        let (a, b, c) = (col(7, 11), col(5, 13), col(3, 7));
        let y: Vec<f64> = (0..rows).map(|i| a[i] * b[i] + c[i] + (i % 4) as f64).collect();
        let inputs =
            BudgetInputs::new(y.clone(), vec![layer("a", a), layer("b", b), layer("c", c)], vec![])
                .unwrap();
        for convention in [VarianceConvention::Sample, VarianceConvention::Population] {
            let options = BudgetOptions::new(3).with_convention(convention);
            let budget = variance_budget(&inputs, &options, &ctx()).unwrap();
            close(budget.output_variance(), variance_of(&y, convention));
            assert_closure(&budget);
        }
    }

    #[test]
    #[allow(clippy::float_cmp, reason = "the remainder of an exact budget is zero")]
    fn a_declared_variance_layer_adds_exactly_its_variance() {
        let (a, b, y) = additive_grid();
        let ext = VarianceLayer::new("ext", 5.0, VarianceDeclaration::IndependentAdditive).unwrap();
        let inputs = BudgetInputs::new(y, vec![layer("a", a), layer("b", b)], vec![ext]).unwrap();
        let budget = variance_budget(&inputs, &population(3), &ctx()).unwrap();
        close(budget.total_variance(), 20.0 / 3.0 + 5.0);
        close(budget.layers()[0].share(), 2.0 / 3.0);
        close(budget.layers()[1].share(), 6.0);
        assert_eq!(budget.layers()[2].standing(), LayerStanding::IndependentAdditive);
        close(budget.layers()[2].share(), 5.0);
        assert_eq!(budget.unattributed_variance(), 0.0);
        assert_closure(&budget);
    }

    #[test]
    #[allow(clippy::float_cmp, reason = "an undeclared layer contributes a share of exactly zero")]
    fn an_undeclared_variance_layer_is_an_unattributed_remainder() {
        let (a, b, y) = additive_grid();
        let ext = VarianceLayer::new("ext", 5.0, VarianceDeclaration::Undeclared).unwrap();
        let inputs = BudgetInputs::new(y, vec![layer("a", a), layer("b", b)], vec![ext]).unwrap();
        let budget = variance_budget(&inputs, &population(3), &ctx()).unwrap();
        close(budget.total_variance(), 20.0 / 3.0 + 5.0);
        close(budget.unattributed_variance(), 5.0);
        assert_eq!(budget.layers()[2].standing(), LayerStanding::Unattributed);
        assert_eq!(budget.layers()[2].share(), 0.0);
        close(budget.sum_of_shares(), 20.0 / 3.0);
        close(budget.layers()[0].share(), 2.0 / 3.0);
        assert_closure(&budget);
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "a constant output has variance and shares of exactly zero"
    )]
    fn a_constant_output_is_the_degenerate_state() {
        let (a, b, _) = additive_grid();
        let inputs =
            BudgetInputs::new(vec![5.0; 9], vec![layer("a", a), layer("b", b)], vec![]).unwrap();
        let budget = variance_budget(&inputs, &population(3), &ctx()).unwrap();
        assert_eq!(budget.state(), BudgetState::ZeroOutputVariance);
        assert_eq!(budget.total_variance(), 0.0);
        assert!(budget.layers().iter().all(|l| l.share() == 0.0));
        assert_eq!(budget.closure_residual(), 0.0);
    }

    #[test]
    fn a_constant_column_is_dropped_and_reported() {
        // Layer "a" carries a second, constant column; the shares equal the one-column case.
        let (a, b, y) = additive_grid();
        let two_columns: Vec<f64> = a.iter().flat_map(|&v| [v, 7.0]).collect();
        let a2 = LayerDraws::new("a", 2, two_columns).unwrap();
        let inputs = BudgetInputs::new(y, vec![a2, layer("b", b)], vec![]).unwrap();
        let budget = variance_budget(&inputs, &population(3), &ctx()).unwrap();
        assert_eq!(budget.dropped_columns(), &[DroppedColumn { layer: "a".to_owned(), column: 1 }]);
        close(budget.layers()[0].share(), 2.0 / 3.0);
        close(budget.layers()[1].share(), 6.0);
    }

    #[test]
    fn batches_of_exact_grids_have_no_finite_draw_error() {
        // Rows are the 9 grid cells interleaved with 4 copies: row 4g + c is cell g, copy c,
        // so batch c (rows with r mod 4 = c) is exactly the full grid and every batch gives
        // the shares 2/3 and 6. The batch standard error is therefore zero; a wrong row
        // partition would mix cells and make it positive.
        let (a, b, y) = additive_grid();
        let copies = 4;
        let spread = |v: &[f64]| -> Vec<f64> {
            v.iter().flat_map(|&x| std::iter::repeat_n(x, copies)).collect()
        };
        let inputs = BudgetInputs::new(
            spread(&y),
            vec![layer("a", spread(&a)), layer("b", spread(&b))],
            vec![],
        )
        .unwrap();
        let options = population(3).with_batches(copies);
        let budget = variance_budget(&inputs, &options, &ctx()).unwrap();
        for entry in budget.layers() {
            assert!(entry.batch_stderr().unwrap() <= 1e-9);
        }
        let single = variance_budget(&inputs, &population(3), &ctx()).unwrap();
        assert!(single.layers().iter().all(|l| l.batch_stderr().is_none()));
    }

    fn twelve_layer_inputs() -> BudgetInputs {
        let rows = 12usize;
        let layers: Vec<LayerDraws> = (0..12usize)
            .map(|i| {
                layer(
                    &format!("l{i}"),
                    (0..rows).map(|r| ((r * (2 * i + 1) + i) % 29) as f64).collect(),
                )
            })
            .collect();
        let y: Vec<f64> = (0..rows)
            .map(|r| layers.iter().map(|l| l.values[r]).sum::<f64>() + ((r * r) % 7) as f64)
            .collect();
        BudgetInputs::new(y, layers, vec![]).unwrap()
    }

    #[test]
    fn too_many_layers_for_the_work_limit_switch_to_sampling() {
        // 12 layers, 12 rows, k = 3: one evaluation is bounded by 12*12*12 + 12*3 + 12 =
        // 1776 operations. Exact enumeration plans 4096 * 1776 (about 7.3e6) > 4e6; 40
        // permutations plan 40 * 13 * 1776 (about 9.2e5) <= 4e6.
        let inputs = twelve_layer_inputs();
        let ctx = ctx().with_composition_work_limit(4_000_000);
        let options = BudgetOptions::new(11).with_neighbours(3).with_permutations(40);
        let budget = variance_budget(&inputs, &options, &ctx).unwrap();
        assert_eq!(budget.mode(), BudgetMode::Sampled { permutations: 40 });
        assert!(budget.layers().iter().any(|l| l.mc_stderr() > 0.0));
        assert_closure(&budget);
        let again = variance_budget(&inputs, &options, &ctx).unwrap();
        assert_eq!(budget, again);
        assert_eq!(budget.seed(), 11);
    }

    #[test]
    fn work_over_the_limit_is_refused() {
        let (a, b, y) = additive_grid();
        let inputs = BudgetInputs::new(y, vec![layer("a", a), layer("b", b)], vec![]).unwrap();
        let ctx = ctx().with_composition_work_limit(10);
        let error = variance_budget(&inputs, &population(3), &ctx).unwrap_err();
        assert!(matches!(error, BudgetError::Attribution(AttributionError::SizeLimit { .. })));
    }

    #[test]
    fn cancellation_stops_the_run() {
        let (a, b, y) = additive_grid();
        let inputs = BudgetInputs::new(y, vec![layer("a", a), layer("b", b)], vec![]).unwrap();
        let cancelled = ctx();
        cancelled.cancellation.cancel();
        assert_eq!(
            variance_budget(&inputs, &population(3), &cancelled).unwrap_err(),
            BudgetError::Attribution(AttributionError::Cancelled)
        );

        let rows = 200usize;
        let col = |m: usize| -> Vec<f64> { (0..rows).map(|i| ((i * m) % 31) as f64).collect() };
        let (p, q, r) = (col(7), col(11), col(13));
        let y: Vec<f64> = (0..rows).map(|i| p[i] + q[i] * r[i]).collect();
        let inputs =
            BudgetInputs::new(y, vec![layer("p", p), layer("q", q), layer("r", r)], vec![])
                .unwrap();
        let mut mid_run = ctx();
        mid_run.cancellation = CancellationToken::cancel_after_checks(2);
        assert_eq!(
            variance_budget(&inputs, &BudgetOptions::new(1).with_neighbours(3), &mid_run)
                .unwrap_err(),
            BudgetError::Attribution(AttributionError::Cancelled)
        );
    }

    #[test]
    fn validation_errors_fire() {
        let ok = || layer("a", vec![1.0, 2.0, 3.0]);
        assert!(matches!(LayerDraws::new("a", 0, vec![1.0]), Err(BudgetError::NoColumns { .. })));
        assert!(matches!(
            LayerDraws::new("a", 2, vec![1.0, 2.0, 3.0]),
            Err(BudgetError::RaggedBlock { len: 3, .. })
        ));
        assert_eq!(
            LayerDraws::new("a", 2, vec![1.0, 2.0, 3.0, f64::NAN]).unwrap_err(),
            BudgetError::NonFinite { layer: "a".to_owned(), row: 1, column: 1 }
        );
        assert_eq!(
            BudgetInputs::new(vec![1.0, f64::INFINITY, 2.0], vec![ok()], vec![]).unwrap_err(),
            BudgetError::NonFinite { layer: "output".to_owned(), row: 1, column: 0 }
        );
        assert_eq!(
            BudgetInputs::new(vec![1.0, 2.0], vec![ok()], vec![]).unwrap_err(),
            BudgetError::RowMismatch { layer: "a".to_owned(), expected: 2, found: 3 }
        );
        assert_eq!(
            BudgetInputs::new(vec![1.0], vec![layer("a", vec![1.0])], vec![]).unwrap_err(),
            BudgetError::TooFewRows { rows: 1 }
        );
        assert_eq!(
            BudgetInputs::new(vec![1.0, 2.0, 3.0], vec![], vec![]).unwrap_err(),
            BudgetError::NoLayers
        );
        assert_eq!(
            BudgetInputs::new(vec![1.0, 2.0, 3.0], vec![ok(), ok()], vec![]).unwrap_err(),
            BudgetError::DuplicateName { name: "a".to_owned() }
        );
        let clash = VarianceLayer::new("a", 1.0, VarianceDeclaration::Undeclared).unwrap();
        assert!(matches!(
            BudgetInputs::new(vec![1.0, 2.0, 3.0], vec![ok()], vec![clash]),
            Err(BudgetError::DuplicateName { .. })
        ));
        assert!(matches!(
            VarianceLayer::new("v", -1.0, VarianceDeclaration::Undeclared),
            Err(BudgetError::InvalidVariance { .. })
        ));

        let inputs = BudgetInputs::new(
            vec![1.0, 2.0, 4.0, 8.0],
            vec![layer("a", vec![1.0, 2.0, 3.0, 5.0])],
            vec![],
        )
        .unwrap();
        for k in [1, 5] {
            assert_eq!(
                variance_budget(&inputs, &BudgetOptions::new(0).with_neighbours(k), &ctx())
                    .unwrap_err(),
                BudgetError::NeighboursOutOfRange { neighbours: k, rows: 4 }
            );
        }
        assert!(matches!(
            variance_budget(
                &inputs,
                &BudgetOptions::new(0).with_neighbours(2).with_batches(3),
                &ctx()
            ),
            Err(BudgetError::BatchesOutOfRange { batches: 3, .. })
        ));
        assert!(matches!(
            variance_budget(&inputs, &BudgetOptions::new(0).with_batches(0), &ctx()),
            Err(BudgetError::InvalidOption { .. })
        ));
    }

    fn aligned_draws(values: Vec<f64>, columns: usize, key: AlignmentKey) -> DrawsLaw {
        DrawsLaw::new(values, columns, None, key).unwrap()
    }

    fn block(seed: u8) -> AlignmentKey {
        AlignmentKey::DeclaredBlock(antecedent_core::identity::SemanticDigest::from_bytes(
            [seed; 32],
        ))
    }

    // Catches an aligned input that changes what the estimator sees: the bundled inputs are
    // exactly those built from the same values by hand (output 1, 2, 4, 8 and a two-column
    // layer holding (1, 5), (2, 6), (3, 7), (5, 9) row by row).
    #[test]
    fn aligned_layers_bundle_to_the_same_inputs_as_the_value_blocks() {
        let output = aligned_draws(vec![1.0, 2.0, 4.0, 8.0], 1, block(1));
        let layers = [
            AlignedLayer::new("a", aligned_draws(vec![1.0, 2.0, 3.0, 5.0], 1, block(1))),
            AlignedLayer::new(
                "b",
                aligned_draws(vec![1.0, 5.0, 2.0, 6.0, 3.0, 7.0, 5.0, 9.0], 2, block(1)),
            ),
        ];
        let aligned = BudgetInputs::from_aligned(&output, &layers, vec![]).unwrap();
        let by_hand = BudgetInputs::new(
            vec![1.0, 2.0, 4.0, 8.0],
            vec![
                layer("a", vec![1.0, 2.0, 3.0, 5.0]),
                LayerDraws::new("b", 2, vec![1.0, 5.0, 2.0, 6.0, 3.0, 7.0, 5.0, 9.0]).unwrap(),
            ],
            vec![],
        )
        .unwrap();
        assert_eq!(aligned, by_hand);
        assert_eq!(aligned.rows(), 4);
    }

    // Catches pairing rows that are not declared to be one realization: a different key, an
    // unaligned layer, an unaligned output, weights, and a non-scalar output are each refused,
    // and the layer is named.
    #[test]
    fn layers_that_are_not_jointly_usable_are_refused_by_name() {
        let output = aligned_draws(vec![1.0, 2.0, 4.0, 8.0], 1, block(1));
        let values = vec![1.0, 2.0, 3.0, 5.0];
        let refuse = |output: &DrawsLaw, law: DrawsLaw| {
            BudgetInputs::from_aligned(output, &[AlignedLayer::new("a", law)], vec![]).unwrap_err()
        };
        assert_eq!(
            refuse(&output, aligned_draws(values.clone(), 1, block(2))),
            BudgetError::NotJointlyUsable { layer: "a".into() }
        );
        assert_eq!(
            refuse(&output, aligned_draws(values.clone(), 1, AlignmentKey::Unaligned)),
            BudgetError::NotJointlyUsable { layer: "a".into() }
        );
        let unaligned = aligned_draws(vec![1.0, 2.0, 4.0, 8.0], 1, AlignmentKey::Unaligned);
        assert_eq!(
            refuse(&unaligned, aligned_draws(values.clone(), 1, AlignmentKey::Unaligned)),
            BudgetError::NotJointlyUsable { layer: "output".into() }
        );
        let weighted =
            DrawsLaw::new(values.clone(), 1, Some(vec![1.0, 1.0, 1.0, 2.0]), block(1)).unwrap();
        assert_eq!(refuse(&output, weighted), BudgetError::WeightedDraws { layer: "a".into() });
        let wide = aligned_draws(vec![1.0, 2.0, 4.0, 8.0], 2, block(1));
        assert_eq!(
            refuse(&wide, aligned_draws(values.clone(), 1, block(1))),
            BudgetError::OutputNotScalar { dimension: 2 }
        );
        // Rows that differ in count are refused by the shared validation after the key check.
        let short = aligned_draws(vec![1.0, 2.0, 3.0], 1, block(1));
        assert!(matches!(refuse(&output, short), BudgetError::RowMismatch { .. }));
    }

    #[test]
    fn default_neighbours_grow_with_the_sample() {
        assert_eq!(default_neighbours(2), 2);
        assert_eq!(default_neighbours(8), 2);
        assert_eq!(default_neighbours(9), 3);
        assert_eq!(default_neighbours(1000), 10);
        assert_eq!(default_neighbours(1_000_000), 100);
    }
}
