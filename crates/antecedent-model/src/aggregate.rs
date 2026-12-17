//! The linear aggregate operator: how observed quantities are linear aggregates of latent
//! states or of bottom-level series.
//!
//! An [`AggregateOperator`] is a sparse matrix with `n_rows` named rows and `n_inputs`
//! columns. A column is one input: a latent period on a declared clock, a bottom-level
//! series, or (after [`AggregateOperator::kron`]) a series-by-period pair. Every consumer
//! reads this one type, so a sum declared once means the same thing wherever it is used:
//! the observation equation of a mixed-frequency state-space model, the summing structure
//! of a reconciliation, and one linear functional of an observation query.
//!
//! Sizes are whatever the caller declares. Nothing here caps them; callers quote
//! [`AggregateOperator::work_estimate`] and [`AggregateOperator::gram_work_estimate`] to the
//! execution context before running.
//!
//! # Conventions
//!
//! * Rows are stored in declaration order; terms inside a row are stored sorted by column.
//! * A row's terms are merged never: two terms on one column are refused.
//! * A zero weight is refused; omit the term instead.
//! * An *incomplete* row is a window that runs past the end of the clock and was declared as
//!   not yet observable. It keeps the terms that fall inside the clock (possibly none) and is
//!   flagged by [`AggregateOperator::is_complete`]; consumers skip it as an observation.
//!   [`AggregateOperator::apply`] evaluates it as written (the partial value), which is not
//!   an observation.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::canonical_order::TotalReal;
use antecedent_core::identity::{CanonicalWriter, SemanticDigest};
use antecedent_stats::result_law::LinearFunctional;

use crate::error::ModelError;

const TAG_IDENTITY: &str = "antecedent.model.aggregate.operator.v1";

fn shape(message: String) -> ModelError {
    ModelError::Shape { message }
}

fn numerical(message: String) -> ModelError {
    ModelError::Numerical { message }
}

fn is_zero(weight: f64) -> bool {
    weight.abs() <= 0.0
}

fn is_one(weight: f64) -> bool {
    weight.to_bits() == 1.0_f64.to_bits()
}

/// What one row of an [`AggregateOperator`] computes.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum RowKind {
    /// Sum over a window: every weight is exactly 1.
    Flow,
    /// Average over a window: every weight is `1 / len` for a window of `len` terms.
    Mean,
    /// The value at the last period of the window: a single term of weight 1.
    Stock,
    /// Explicit declared weights (also used for identity rows and mixed products).
    Weighted,
}

impl RowKind {
    fn code(self) -> u64 {
        match self {
            Self::Flow => 1,
            Self::Mean => 2,
            Self::Stock => 3,
            Self::Weighted => 4,
        }
    }

    /// The kind of the product of a row of kind `self` with a row of kind `other`.
    fn product(self, other: Self) -> Self {
        match (self, other) {
            (Self::Flow, Self::Flow) => Self::Flow,
            (Self::Mean, Self::Mean) => Self::Mean,
            (Self::Stock, Self::Stock) => Self::Stock,
            _ => Self::Weighted,
        }
    }
}

/// Whether a window that runs past the clock refuses or becomes an incomplete row.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum EdgePolicy {
    /// A window that runs past the clock is refused, naming its row.
    RequireComplete,
    /// A window that starts inside the clock but runs past it is kept as an incomplete row
    /// (a ragged edge): not yet observable, never truncated into a shorter window.
    AllowIncompleteTrailing,
}

/// A window declaration on a clock: window `k` covers periods
/// `offset + k * stride .. offset + k * stride + length`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct WindowSpec {
    length: usize,
    stride: usize,
    offset: usize,
}

impl WindowSpec {
    /// A window of `length` periods, repeating every `stride` periods from `offset`.
    ///
    /// # Errors
    /// [`ModelError::Shape`] when `length` or `stride` is zero.
    pub fn new(length: usize, stride: usize, offset: usize) -> Result<Self, ModelError> {
        if length == 0 {
            return Err(shape("window length is zero: a window must cover a period".into()));
        }
        if stride == 0 {
            return Err(shape("window stride is zero: windows must advance".into()));
        }
        Ok(Self { length, stride, offset })
    }

    /// Periods per window.
    #[must_use]
    pub const fn length(&self) -> usize {
        self.length
    }

    /// Periods between window starts.
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// Period of the first window's start.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }
}

/// One row declaration for [`AggregateOperator::from_rows`].
#[derive(Clone, Debug, PartialEq)]
pub struct RowSpec {
    name: String,
    kind: RowKind,
    complete: bool,
    terms: Vec<(usize, f64)>,
}

impl RowSpec {
    /// A complete row `name` of `kind` with `(column, weight)` terms in any order.
    #[must_use]
    pub fn new(name: impl Into<String>, kind: RowKind, terms: Vec<(usize, f64)>) -> Self {
        Self { name: name.into(), kind, complete: true, terms }
    }

    /// Mark the row incomplete (not yet observable). It may then hold fewer terms than its
    /// kind implies, including none.
    #[must_use]
    pub fn incomplete(mut self) -> Self {
        self.complete = false;
        self
    }
}

/// A sparse linear map from `n_inputs` inputs to named rows, in compressed-sparse-row form.
///
/// Built only through the validating constructors; every operator it returns satisfies the
/// conventions in the module documentation.
///
/// # Identity
/// [`Self::identity`] covers `n_inputs` and the rows in order of row name, each with its
/// name, kind, completeness and `(column, weight-bits)` terms sorted by column. The order in
/// which rows were declared does not change it; rows are addressed by name.
#[derive(Clone, Debug, PartialEq)]
pub struct AggregateOperator {
    n_inputs: usize,
    names: Vec<String>,
    kinds: Vec<RowKind>,
    complete: Vec<bool>,
    row_ptr: Vec<usize>,
    cols: Vec<usize>,
    weights: Vec<f64>,
    /// Row indices sorted by row name.
    order: Vec<usize>,
}

impl AggregateOperator {
    /// An operator with no rows over `n_inputs` inputs. This is the only constructor that
    /// yields zero rows; it is explicit so an empty declaration is never an accident.
    ///
    /// # Errors
    /// Never fails in practice; returns `Result` to share the constructor shape.
    pub fn empty(n_inputs: usize) -> Result<Self, ModelError> {
        Self::build(n_inputs, Vec::new())
    }

    /// An operator from explicit row declarations.
    ///
    /// # Errors
    /// [`ModelError::Shape`] for: no rows, an empty row name, duplicate row names, a column
    /// `>= n_inputs`, a column repeated within a row, a zero weight, a complete row with no
    /// terms, or weights inconsistent with the row kind (`Flow`: all exactly 1; `Mean`: all
    /// `1/len`; `Stock`: one term of weight 1). [`ModelError::Numerical`] for a non-finite
    /// weight. Each message names the offending row or column.
    pub fn from_rows(n_inputs: usize, rows: Vec<RowSpec>) -> Result<Self, ModelError> {
        if rows.is_empty() {
            return Err(shape(
                "aggregate operator has no rows; use AggregateOperator::empty to declare that"
                    .into(),
            ));
        }
        Self::build(n_inputs, rows)
    }

    /// Expand a window declaration for series `series` over a clock of `clock_len` periods
    /// into rows named `"{series}[{k}]"` for window index `k`. `kind` is `Flow`, `Mean` or
    /// `Stock`; use [`Self::from_weighted_windows`] for `Weighted`.
    ///
    /// Window `k` is complete when its last period is inside the clock. Windows start while
    /// their first period is inside the clock. Under [`EdgePolicy::RequireComplete`] a
    /// window past the clock is refused; under [`EdgePolicy::AllowIncompleteTrailing`] it is
    /// kept as an incomplete row holding the in-clock terms (a `Stock` row holds none).
    ///
    /// # Errors
    /// [`ModelError::Shape`] when `kind` is `Weighted`, when no window starts inside the
    /// clock, when a window runs past the clock under `RequireComplete` (naming the row), or
    /// when a position overflows `usize`.
    pub fn from_windows(
        series: &str,
        kind: RowKind,
        spec: WindowSpec,
        clock_len: usize,
        edge: EdgePolicy,
    ) -> Result<Self, ModelError> {
        if matches!(kind, RowKind::Weighted) {
            return Err(shape(format!(
                "series {series}: Weighted windows need weights; use from_weighted_windows"
            )));
        }
        Self::expand_windows(series, kind, spec, None, clock_len, edge)
    }

    /// Like [`Self::from_windows`] with kind `Weighted`: `weights` (one per period of the
    /// window, in time order) apply to every window. An incomplete window keeps the
    /// prefix of `weights` that falls inside the clock.
    ///
    /// # Errors
    /// As [`Self::from_windows`], plus [`ModelError::Shape`] when `weights.len()` is not the
    /// window length, and the weight refusals of [`Self::from_rows`].
    pub fn from_weighted_windows(
        series: &str,
        spec: WindowSpec,
        weights: &[f64],
        clock_len: usize,
        edge: EdgePolicy,
    ) -> Result<Self, ModelError> {
        if weights.len() != spec.length {
            return Err(shape(format!(
                "series {series}: {} weights for a window of length {}",
                weights.len(),
                spec.length
            )));
        }
        Self::expand_windows(series, RowKind::Weighted, spec, Some(weights), clock_len, edge)
    }

    fn expand_windows(
        series: &str,
        kind: RowKind,
        spec: WindowSpec,
        weights: Option<&[f64]>,
        clock_len: usize,
        edge: EdgePolicy,
    ) -> Result<Self, ModelError> {
        let overflow = || shape(format!("series {series}: window position overflows usize"));
        let mean_weight = 1.0 / spec.length as f64;
        let mut rows = Vec::new();
        let mut index = 0usize;
        loop {
            let start = index
                .checked_mul(spec.stride)
                .and_then(|moved| moved.checked_add(spec.offset))
                .ok_or_else(overflow)?;
            if start >= clock_len {
                break;
            }
            let end = start.checked_add(spec.length).ok_or_else(overflow)?;
            let name = format!("{series}[{index}]");
            let complete = end <= clock_len;
            if !complete && matches!(edge, EdgePolicy::RequireComplete) {
                return Err(shape(format!(
                    "row {name}: window {start}..{end} runs past the clock of {clock_len} \
                     periods; declare the trailing window as incomplete or shorten it"
                )));
            }
            let last_in_clock = end.min(clock_len);
            let mut terms = Vec::new();
            match kind {
                RowKind::Stock => {
                    if complete {
                        terms.push((end - 1, 1.0));
                    }
                }
                _ => {
                    for column in start..last_in_clock {
                        let weight = match (kind, weights) {
                            (RowKind::Mean, _) => mean_weight,
                            (_, Some(declared)) => declared[column - start],
                            _ => 1.0,
                        };
                        terms.push((column, weight));
                    }
                }
            }
            let mut row = RowSpec::new(name, kind, terms);
            row.complete = complete;
            rows.push(row);
            index += 1;
        }
        if rows.is_empty() {
            return Err(shape(format!(
                "series {series}: no window starts inside a clock of {clock_len} periods \
                 (offset {})",
                spec.offset
            )));
        }
        Self::build(clock_len, rows)
    }

    fn build(n_inputs: usize, rows: Vec<RowSpec>) -> Result<Self, ModelError> {
        let mut names = Vec::with_capacity(rows.len());
        let mut kinds = Vec::with_capacity(rows.len());
        let mut complete = Vec::with_capacity(rows.len());
        let mut row_ptr = Vec::with_capacity(rows.len() + 1);
        row_ptr.push(0usize);
        let mut cols = Vec::new();
        let mut weights = Vec::new();
        for mut row in rows {
            row.terms.sort_by_key(|term| term.0);
            validate_row(&row, n_inputs)?;
            for &(column, weight) in &row.terms {
                cols.push(column);
                weights.push(weight);
            }
            row_ptr.push(cols.len());
            names.push(row.name);
            kinds.push(row.kind);
            complete.push(row.complete);
        }
        let mut order: Vec<usize> = (0..names.len()).collect();
        order.sort_by(|&a, &b| names[a].cmp(&names[b]));
        for pair in order.windows(2) {
            if names[pair[0]] == names[pair[1]] {
                return Err(shape(format!("duplicate row name {}", names[pair[0]])));
            }
        }
        Ok(Self { n_inputs, names, kinds, complete, row_ptr, cols, weights, order })
    }

    /// Rows of `self` followed by the rows of `other`, over the same inputs.
    ///
    /// # Errors
    /// [`ModelError::Shape`] when the input counts differ or a row name occurs in both.
    pub fn stack(&self, other: &Self) -> Result<Self, ModelError> {
        if self.n_inputs != other.n_inputs {
            return Err(shape(format!(
                "cannot stack operators over {} and {} inputs",
                self.n_inputs, other.n_inputs
            )));
        }
        let mut rows = self.row_specs();
        rows.extend(other.row_specs());
        Self::build(self.n_inputs, rows)
    }

    /// Append one identity row per input after the rows of `self`: the summing structure
    /// `S = [A; I]`. Identity row `j` is named `names[j]`, has kind `Weighted` and the single
    /// term `(j, 1)`.
    ///
    /// # Errors
    /// [`ModelError::Shape`] when `names.len() != n_inputs` or a name collides with an
    /// existing row or another name.
    pub fn with_identity<S: AsRef<str>>(&self, names: &[S]) -> Result<Self, ModelError> {
        if names.len() != self.n_inputs {
            return Err(shape(format!(
                "{} identity names for {} inputs",
                names.len(),
                self.n_inputs
            )));
        }
        let mut rows = self.row_specs();
        for (column, name) in names.iter().enumerate() {
            rows.push(RowSpec::new(name.as_ref(), RowKind::Weighted, vec![(column, 1.0)]));
        }
        Self::build(self.n_inputs, rows)
    }

    /// Kronecker product `self ⊗ other`: inputs are pairs `(a, b)` at column
    /// `a * other.n_inputs + b` (series-major when `self` is over series and `other` over
    /// periods); rows are pairs `(i, j)` at index `i * other.n_rows + j`, named
    /// `"{self row}|{other row}"`, with weight the product. A product row keeps its kind
    /// when both factors share a `Flow`, `Mean` or `Stock` kind, and is `Weighted`
    /// otherwise; it is complete only when both factors are.
    ///
    /// # Errors
    /// [`ModelError::Shape`] when the input count overflows `usize` or a product weight
    /// underflows to zero; [`ModelError::Numerical`] when one overflows.
    pub fn kron(&self, other: &Self) -> Result<Self, ModelError> {
        let n_inputs = self.n_inputs.checked_mul(other.n_inputs).ok_or_else(|| {
            shape(format!(
                "kron of {} and {} inputs overflows usize",
                self.n_inputs, other.n_inputs
            ))
        })?;
        let mut rows = Vec::new();
        for i in 0..self.n_rows() {
            for j in 0..other.n_rows() {
                let mut terms = Vec::with_capacity(
                    (self.row_ptr[i + 1] - self.row_ptr[i])
                        * (other.row_ptr[j + 1] - other.row_ptr[j]),
                );
                for (ca, wa) in self.row(i) {
                    for (cb, wb) in other.row(j) {
                        terms.push((ca * other.n_inputs + cb, wa * wb));
                    }
                }
                let mut row = RowSpec::new(
                    format!("{}|{}", self.names[i], other.names[j]),
                    self.kinds[i].product(other.kinds[j]),
                    terms,
                );
                row.complete = self.complete[i] && other.complete[j];
                rows.push(row);
            }
        }
        Self::build(n_inputs, rows)
    }

    fn row_specs(&self) -> Vec<RowSpec> {
        (0..self.n_rows())
            .map(|i| RowSpec {
                name: self.names[i].clone(),
                kind: self.kinds[i],
                complete: self.complete[i],
                terms: self.row(i).collect(),
            })
            .collect()
    }

    /// Number of inputs (columns).
    #[must_use]
    pub const fn n_inputs(&self) -> usize {
        self.n_inputs
    }

    /// Number of rows.
    #[must_use]
    pub fn n_rows(&self) -> usize {
        self.names.len()
    }

    /// Row names in declaration order.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Row kinds in declaration order.
    #[must_use]
    pub fn kinds(&self) -> &[RowKind] {
        &self.kinds
    }

    /// Whether row `i` is complete (observable). `false` for an out-of-range row.
    #[must_use]
    pub fn is_complete(&self, i: usize) -> bool {
        self.complete.get(i).copied().unwrap_or(false)
    }

    /// Index of the row named `name`, by binary search over the sorted names.
    #[must_use]
    pub fn row_index(&self, name: &str) -> Option<usize> {
        self.order
            .binary_search_by(|&row| self.names[row].as_str().cmp(name))
            .ok()
            .map(|position| self.order[position])
    }

    /// Terms `(column, weight)` of row `i`, ascending by column.
    ///
    /// # Panics
    /// When `i >= n_rows()`.
    pub fn row(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let range = self.row_ptr[i]..self.row_ptr[i + 1];
        self.cols[range.clone()].iter().copied().zip(self.weights[range].iter().copied())
    }

    /// First and last column of row `i`; `None` for a row with no terms or `i` out of range.
    #[must_use]
    pub fn column_span(&self, i: usize) -> Option<(usize, usize)> {
        if i >= self.n_rows() {
            return None;
        }
        let range = self.row_ptr[i]..self.row_ptr[i + 1];
        let terms = &self.cols[range];
        Some((*terms.first()?, *terms.last()?))
    }

    /// Whether every row is complete, so every row is an observable quantity.
    #[must_use]
    pub fn all_complete(&self) -> bool {
        self.complete.iter().all(|&complete| complete)
    }

    /// The name of the first incomplete row, or `None` when every row is complete.
    #[must_use]
    pub fn first_incomplete(&self) -> Option<&str> {
        self.complete.iter().position(|&complete| !complete).map(|i| self.names[i].as_str())
    }

    /// Row `i` as the stats crate's linear functional of the `n_inputs` inputs: the dense
    /// weights of the row and a zero shift. An operator row is the one representation of a
    /// linear functional in this crate; this is the conversion for the law operations of the
    /// stats crate (CDF, quantile and variance of a functional).
    ///
    /// # Errors
    /// [`ModelError::Shape`] for a row out of range, an incomplete row (a window that runs past
    /// the clock is not a quantity) or an operator with no inputs.
    pub fn row_functional(&self, i: usize) -> Result<LinearFunctional, ModelError> {
        if i >= self.n_rows() {
            return Err(shape(format!("row {i} of an operator with {} rows", self.n_rows())));
        }
        if !self.complete[i] {
            return Err(shape(format!(
                "row {} is an incomplete window and is not a quantity",
                self.names[i]
            )));
        }
        let mut weights = vec![0.0; self.n_inputs];
        for (column, weight) in self.row(i) {
            weights[column] = weight;
        }
        LinearFunctional::new(weights, 0.0)
            .map_err(|error| shape(format!("row {}: {error}", self.names[i])))
    }

    /// Whether no column is used by two rows, i.e. the rows are non-overlapping windows when
    /// the operator holds the rows of one series. Allocates `n_inputs` flags.
    #[must_use]
    pub fn is_disjoint_windows(&self) -> bool {
        let mut used = vec![false; self.n_inputs];
        for &column in &self.cols {
            if used[column] {
                return false;
            }
            used[column] = true;
        }
        true
    }

    /// Stored terms: the multiply-adds of one [`Self::apply`] or [`Self::apply_transpose`].
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.cols.len()
    }

    /// Cost of one `apply` or `apply_transpose` in multiply-adds (equal to [`Self::nnz`]).
    #[must_use]
    pub fn work_estimate(&self) -> usize {
        self.nnz()
    }

    /// Cost of [`Self::gram_weighted`] in multiply-adds, plus `n_inputs²` output cells to
    /// allocate: the sum over rows of (terms in the row)², saturating at `u64::MAX`.
    #[must_use]
    pub fn gram_work_estimate(&self) -> u64 {
        let mut total = 0u64;
        for i in 0..self.n_rows() {
            let len = (self.row_ptr[i + 1] - self.row_ptr[i]) as u64;
            total = total.saturating_add(len.saturating_mul(len));
        }
        total
    }

    /// `out = A x`. Allocates nothing.
    ///
    /// # Errors
    /// [`ModelError::Shape`] when `x.len() != n_inputs` or `out.len() != n_rows`.
    pub fn apply(&self, x: &[f64], out: &mut [f64]) -> Result<(), ModelError> {
        if x.len() != self.n_inputs || out.len() != self.n_rows() {
            return Err(shape(format!(
                "apply expects {} inputs and {} outputs, got {} and {}",
                self.n_inputs,
                self.n_rows(),
                x.len(),
                out.len()
            )));
        }
        for (i, slot) in out.iter_mut().enumerate() {
            let range = self.row_ptr[i]..self.row_ptr[i + 1];
            let mut acc = 0.0;
            for (&column, &weight) in self.cols[range.clone()].iter().zip(&self.weights[range]) {
                acc += weight * x[column];
            }
            *slot = acc;
        }
        Ok(())
    }

    /// `out = A' y`, overwriting `out`. Allocates nothing.
    ///
    /// # Errors
    /// [`ModelError::Shape`] when `y.len() != n_rows` or `out.len() != n_inputs`.
    pub fn apply_transpose(&self, y: &[f64], out: &mut [f64]) -> Result<(), ModelError> {
        if y.len() != self.n_rows() || out.len() != self.n_inputs {
            return Err(shape(format!(
                "apply_transpose expects {} rows and {} inputs, got {} and {}",
                self.n_rows(),
                self.n_inputs,
                y.len(),
                out.len()
            )));
        }
        out.fill(0.0);
        for (i, &value) in y.iter().enumerate() {
            let range = self.row_ptr[i]..self.row_ptr[i + 1];
            for (&column, &weight) in self.cols[range.clone()].iter().zip(&self.weights[range]) {
                out[column] += weight * value;
            }
        }
        Ok(())
    }

    /// The dense `n_rows x n_inputs` matrix, row-major. For small problems and tests.
    #[must_use]
    pub fn dense(&self) -> Vec<f64> {
        let mut matrix = vec![0.0; self.n_rows() * self.n_inputs];
        for i in 0..self.n_rows() {
            for (column, weight) in self.row(i) {
                matrix[i * self.n_inputs + column] = weight;
            }
        }
        matrix
    }

    /// The dense `n_inputs x n_inputs` matrix `A' diag(w) A`, row-major and symmetric, for an
    /// operator used as a summing structure. `w_inv_diag` holds one non-negative weight per
    /// row (`None` means all ones).
    ///
    /// Cost: [`Self::gram_work_estimate`] multiply-adds and `n_inputs²` cells of memory.
    ///
    /// # Errors
    /// [`ModelError::Shape`] when `w_inv_diag.len() != n_rows`; [`ModelError::Numerical`]
    /// when a weight is negative or non-finite.
    pub fn gram_weighted(&self, w_inv_diag: Option<&[f64]>) -> Result<Vec<f64>, ModelError> {
        if let Some(diag) = w_inv_diag {
            if diag.len() != self.n_rows() {
                return Err(shape(format!(
                    "{} row weights for {} rows",
                    diag.len(),
                    self.n_rows()
                )));
            }
            for (i, &value) in diag.iter().enumerate() {
                if !value.is_finite() || value < 0.0 {
                    return Err(numerical(format!(
                        "row {}: gram weight {value} is not finite and non-negative",
                        self.names[i]
                    )));
                }
            }
        }
        let m = self.n_inputs;
        let mut gram = vec![0.0; m * m];
        for i in 0..self.n_rows() {
            let scale = w_inv_diag.map_or(1.0, |diag| diag[i]);
            let range = self.row_ptr[i]..self.row_ptr[i + 1];
            let cols = &self.cols[range.clone()];
            let weights = &self.weights[range];
            for (a, (&ca, &wa)) in cols.iter().zip(weights).enumerate() {
                for (&cb, &wb) in cols[a..].iter().zip(&weights[a..]) {
                    gram[ca * m + cb] += scale * wa * wb;
                }
            }
        }
        for r in 0..m {
            for c in 0..r {
                gram[r * m + c] = gram[c * m + r];
            }
        }
        Ok(gram)
    }

    /// Identity digest of the operator; see the type documentation for what it covers.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        let mut w = CanonicalWriter::new(TAG_IDENTITY);
        w.word(self.n_inputs as u64);
        // Rows are the set of (name, position); names are unique, so the name addresses a row
        // and declaration order never reaches the digest.
        let rows: Vec<(&str, usize)> =
            self.names.iter().enumerate().map(|(i, name)| (name.as_str(), i)).collect();
        w.sorted_set(rows, |w, &(name, i)| {
            w.text(name).word(self.kinds[i].code()).word(u64::from(self.complete[i]));
            let terms: Vec<(usize, TotalReal)> =
                self.row(i).map(|(column, weight)| (column, TotalReal(weight))).collect();
            w.sorted_set(terms, |w, &(column, weight)| {
                w.word(column as u64).real(weight.0);
            });
        });
        SemanticDigest::from_bytes(w.finish())
    }
}

fn validate_row(row: &RowSpec, n_inputs: usize) -> Result<(), ModelError> {
    let name = &row.name;
    if name.is_empty() {
        return Err(shape("a row has an empty name".into()));
    }
    for &(column, weight) in &row.terms {
        if column >= n_inputs {
            return Err(shape(format!(
                "row {name}: column {column} is out of range for {n_inputs} inputs"
            )));
        }
        if !weight.is_finite() {
            return Err(numerical(format!("row {name}: weight at column {column} is not finite")));
        }
        if is_zero(weight) {
            return Err(shape(format!(
                "row {name}: weight at column {column} is zero; omit the term instead"
            )));
        }
    }
    for pair in row.terms.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(shape(format!(
                "row {name}: column {} appears twice; terms are not merged",
                pair[0].0
            )));
        }
    }
    if row.complete && row.terms.is_empty() {
        return Err(shape(format!("row {name} has no terms")));
    }
    let count = row.terms.len();
    match row.kind {
        RowKind::Flow => {
            if let Some(&(column, _)) = row.terms.iter().find(|term| !is_one(term.1)) {
                return Err(shape(format!(
                    "row {name}: a Flow weight at column {column} is not 1"
                )));
            }
        }
        RowKind::Mean => {
            let first = row.terms.first().map_or(1.0, |term| term.1);
            let expected = if row.complete { 1.0 / count as f64 } else { first };
            let tolerance = 8.0 * f64::EPSILON * expected.abs();
            if row.terms.iter().any(|term| (term.1 - expected).abs() > tolerance) {
                return Err(shape(format!("row {name}: Mean weights are not all equal to 1/len")));
            }
        }
        RowKind::Stock => {
            let single_ok = if row.complete { count == 1 } else { count <= 1 };
            if !single_ok || row.terms.iter().any(|term| !is_one(term.1)) {
                return Err(shape(format!("row {name}: a Stock row is one term of weight 1")));
            }
        }
        RowKind::Weighted => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(length: usize, stride: usize, offset: usize) -> WindowSpec {
        WindowSpec::new(length, stride, offset).expect("valid window")
    }

    fn rows_of(op: &AggregateOperator) -> Vec<Vec<f64>> {
        let dense = op.dense();
        dense.chunks(op.n_inputs()).map(<[f64]>::to_vec).collect()
    }

    fn text(error: &ModelError) -> String {
        error.to_string()
    }

    fn total_of_two() -> AggregateOperator {
        AggregateOperator::from_rows(
            2,
            vec![RowSpec::new("total", RowKind::Flow, vec![(0, 1.0), (1, 1.0)])],
        )
        .expect("total")
    }

    #[test]
    fn quarterly_flow_over_six_months_sums_each_quarter() {
        let op = AggregateOperator::from_windows(
            "q",
            RowKind::Flow,
            spec(3, 3, 0),
            6,
            EdgePolicy::RequireComplete,
        )
        .expect("flow");
        assert_eq!(op.names(), ["q[0]".to_string(), "q[1]".to_string()]);
        assert_eq!(
            rows_of(&op),
            vec![vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]
        );
        assert!(op.is_disjoint_windows());
        assert_eq!(op.column_span(1), Some((3, 5)));
    }

    #[test]
    fn mean_row_weights_sum_to_one() {
        let op = AggregateOperator::from_windows(
            "m",
            RowKind::Mean,
            spec(3, 3, 0),
            6,
            EdgePolicy::RequireComplete,
        )
        .expect("mean");
        for i in 0..op.n_rows() {
            let sum: f64 = op.row(i).map(|term| term.1).sum();
            assert!((sum - 1.0).abs() < 1e-15, "row {i} sums to {sum}");
            assert!(op.row(i).all(|term| (term.1 - 1.0 / 3.0).abs() < 1e-15));
        }
    }

    #[test]
    fn stock_row_picks_the_last_period_of_the_window() {
        let op = AggregateOperator::from_windows(
            "s",
            RowKind::Stock,
            spec(3, 3, 0),
            6,
            EdgePolicy::RequireComplete,
        )
        .expect("stock");
        assert_eq!(
            rows_of(&op),
            vec![vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]
        );
    }

    #[test]
    fn offset_shifts_the_windows() {
        let op = AggregateOperator::from_windows(
            "f",
            RowKind::Flow,
            spec(2, 2, 1),
            5,
            EdgePolicy::RequireComplete,
        )
        .expect("offset");
        assert_eq!(
            rows_of(&op),
            vec![vec![0.0, 1.0, 1.0, 0.0, 0.0], vec![0.0, 0.0, 0.0, 1.0, 1.0]]
        );
    }

    #[test]
    fn a_window_past_the_clock_refuses_naming_its_row() {
        let message = text(
            &AggregateOperator::from_windows(
                "q",
                RowKind::Flow,
                spec(3, 3, 0),
                7,
                EdgePolicy::RequireComplete,
            )
            .expect_err("past the clock"),
        );
        assert!(message.contains("q[2]"), "{message}");
    }

    #[test]
    fn a_ragged_edge_is_kept_as_an_incomplete_row() {
        let op = AggregateOperator::from_windows(
            "q",
            RowKind::Flow,
            spec(3, 3, 0),
            7,
            EdgePolicy::AllowIncompleteTrailing,
        )
        .expect("ragged");
        assert_eq!(op.n_rows(), 3);
        assert!(op.is_complete(0) && op.is_complete(1) && !op.is_complete(2));
        assert_eq!(op.row(2).collect::<Vec<_>>(), vec![(6, 1.0)]);
        let stock = AggregateOperator::from_windows(
            "s",
            RowKind::Stock,
            spec(3, 3, 0),
            7,
            EdgePolicy::AllowIncompleteTrailing,
        )
        .expect("ragged stock");
        assert!(!stock.is_complete(2));
        assert_eq!(stock.column_span(2), None);
        let mean = AggregateOperator::from_windows(
            "m",
            RowKind::Mean,
            spec(3, 3, 0),
            7,
            EdgePolicy::AllowIncompleteTrailing,
        )
        .expect("ragged mean");
        assert!(!mean.is_complete(2));
    }

    #[test]
    fn weighted_windows_apply_the_declared_weights() {
        let op = AggregateOperator::from_weighted_windows(
            "w",
            spec(2, 2, 0),
            &[0.25, 0.75],
            4,
            EdgePolicy::RequireComplete,
        )
        .expect("weighted");
        assert_eq!(rows_of(&op), vec![vec![0.25, 0.75, 0.0, 0.0], vec![0.0, 0.0, 0.25, 0.75]]);
        let message = text(
            &AggregateOperator::from_weighted_windows(
                "w",
                spec(2, 2, 0),
                &[1.0],
                4,
                EdgePolicy::RequireComplete,
            )
            .expect_err("weight count"),
        );
        assert!(message.contains("weights"), "{message}");
    }

    #[test]
    fn overlapping_windows_are_not_disjoint() {
        let op = AggregateOperator::from_windows(
            "f",
            RowKind::Flow,
            spec(2, 1, 0),
            4,
            EdgePolicy::AllowIncompleteTrailing,
        )
        .expect("rolling");
        // Windows start at periods 0, 1, 2 and 3 of the 4-period clock: 0..2, 1..3 and 2..4 are
        // complete, 3..5 runs past the clock and is kept as the incomplete trailing row.
        assert_eq!(op.n_rows(), 4);
        assert!(op.is_complete(2) && !op.is_complete(3));
        assert!(!op.is_disjoint_windows());
    }

    #[test]
    #[allow(clippy::float_cmp, reason = "the fixture entries are the exact weights written above")]
    fn apply_and_transpose_agree_with_the_dense_matrix() {
        let op = AggregateOperator::from_rows(
            3,
            vec![
                RowSpec::new("a", RowKind::Weighted, vec![(1, 2.0), (0, 1.0)]),
                RowSpec::new("b", RowKind::Weighted, vec![(1, 3.0), (2, 4.0)]),
            ],
        )
        .expect("operator");
        assert_eq!(op.dense(), vec![1.0, 2.0, 0.0, 0.0, 3.0, 4.0]);
        let mut out = [0.0; 2];
        op.apply(&[1.0, 1.0, 1.0], &mut out).expect("apply");
        assert_eq!(out, [3.0, 7.0]);
        let mut back = [9.0; 3];
        op.apply_transpose(&[1.0, 2.0], &mut back).expect("transpose");
        assert_eq!(back, [1.0, 8.0, 8.0]);
        assert!(op.apply(&[1.0, 1.0], &mut out).is_err());
        assert!(op.apply_transpose(&[1.0], &mut back).is_err());
        assert_eq!(op.nnz(), 4);
        assert_eq!(op.gram_work_estimate(), 8);
        assert_eq!(op.row_index("b"), Some(1));
        assert_eq!(op.row_index("c"), None);
    }

    #[test]
    fn with_identity_builds_the_summing_structure() {
        let s = total_of_two().with_identity(&["a", "b"]).expect("summing");
        assert_eq!(s.names(), ["total".to_string(), "a".to_string(), "b".to_string()]);
        assert_eq!(rows_of(&s), vec![vec![1.0, 1.0], vec![1.0, 0.0], vec![0.0, 1.0]]);
        assert!(total_of_two().with_identity(&["a"]).is_err());
        let message = text(&total_of_two().with_identity(&["total", "b"]).expect_err("collision"));
        assert!(message.contains("total"), "{message}");
    }

    #[test]
    fn stack_appends_rows_and_refuses_mismatched_inputs() {
        let identity_rows = AggregateOperator::empty(2).expect("empty").with_identity(&["a", "b"]);
        let stacked = total_of_two().stack(&identity_rows.expect("identity")).expect("stack");
        assert_eq!(rows_of(&stacked), vec![vec![1.0, 1.0], vec![1.0, 0.0], vec![0.0, 1.0]]);
        let other = AggregateOperator::empty(3).expect("empty");
        assert!(total_of_two().stack(&other).is_err());
    }

    #[test]
    fn kron_pairs_series_with_periods_series_major() {
        let s = total_of_two().with_identity(&["a", "b"]).expect("summing");
        let flow = AggregateOperator::from_windows(
            "f",
            RowKind::Flow,
            spec(2, 2, 0),
            2,
            EdgePolicy::RequireComplete,
        )
        .expect("flow");
        let cross = s.kron(&flow).expect("kron");
        assert_eq!(
            cross.names(),
            ["total|f[0]".to_string(), "a|f[0]".to_string(), "b|f[0]".to_string()]
        );
        // Columns are (series, period): a0 a1 b0 b1.
        assert_eq!(
            rows_of(&cross),
            vec![vec![1.0, 1.0, 1.0, 1.0], vec![1.0, 1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0, 1.0]]
        );
        let stock = AggregateOperator::from_rows(
            2,
            vec![RowSpec::new("s", RowKind::Stock, vec![(1, 1.0)])],
        )
        .expect("stock");
        let last = s.kron(&stock).expect("kron stock");
        assert_eq!(
            rows_of(&last),
            vec![vec![0.0, 1.0, 0.0, 1.0], vec![0.0, 1.0, 0.0, 0.0], vec![0.0, 0.0, 0.0, 1.0]]
        );
        assert_eq!(last.kinds()[0], RowKind::Weighted);
        assert_eq!(flow.kron(&flow).expect("flow kron").kinds()[0], RowKind::Flow);
    }

    fn base_for_identity() -> Vec<RowSpec> {
        vec![
            RowSpec::new("r1", RowKind::Stock, vec![(0, 1.0)]),
            RowSpec::new("r2", RowKind::Weighted, vec![(0, 2.0), (1, 3.0)]),
        ]
    }

    #[test]
    fn identity_ignores_declaration_order_and_tracks_every_field() {
        let build = |n, rows| AggregateOperator::from_rows(n, rows).expect("operator").identity();
        let base = build(2, base_for_identity());
        let mut reversed = base_for_identity();
        reversed.reverse();
        assert_eq!(base, build(2, reversed.clone()));
        let mut terms_reordered = base_for_identity();
        terms_reordered[1] = RowSpec::new("r2", RowKind::Weighted, vec![(1, 3.0), (0, 2.0)]);
        assert_eq!(base, build(2, terms_reordered.clone()));

        let mut weight = base_for_identity();
        weight[1] = RowSpec::new("r2", RowKind::Weighted, vec![(0, 2.0), (1, 3.5)]);
        assert_ne!(base, build(2, weight.clone()));
        let mut renamed = base_for_identity();
        renamed[1] = RowSpec::new("r3", RowKind::Weighted, vec![(0, 2.0), (1, 3.0)]);
        assert_ne!(base, build(2, renamed.clone()));
        let mut kind = base_for_identity();
        kind[0] = RowSpec::new("r1", RowKind::Weighted, vec![(0, 1.0)]);
        assert_ne!(base, build(2, kind.clone()));
        assert_ne!(base, build(3, base_for_identity()));
        let mut column = base_for_identity();
        column[0] = RowSpec::new("r1", RowKind::Stock, vec![(1, 1.0)]);
        assert_ne!(base, build(2, column.clone()));
        let mut incomplete = base_for_identity();
        incomplete[1] =
            RowSpec::new("r2", RowKind::Weighted, vec![(0, 2.0), (1, 3.0)]).incomplete();
        assert_ne!(base, build(2, incomplete.clone()));

        // Digest equality follows the scientific fields: row name, kind, completeness
        // and the column/weight-bit pairs. Declaration order is not one of those fields.
        let operators = [
            AggregateOperator::from_rows(2, base_for_identity()).expect("base"),
            AggregateOperator::from_rows(2, reversed).expect("reversed"),
            AggregateOperator::from_rows(2, terms_reordered).expect("terms"),
            AggregateOperator::from_rows(2, weight).expect("weight"),
            AggregateOperator::from_rows(2, renamed).expect("renamed"),
            AggregateOperator::from_rows(2, kind).expect("kind"),
            AggregateOperator::from_rows(3, base_for_identity()).expect("width"),
            AggregateOperator::from_rows(2, column).expect("column"),
            AggregateOperator::from_rows(2, incomplete).expect("incomplete"),
            AggregateOperator::from_rows(
                2,
                vec![RowSpec::new("r1", RowKind::Stock, vec![(0, 1.0)])],
            )
            .expect("dropped row"),
        ];
        for (i, left) in operators.iter().enumerate() {
            for right in operators.iter().skip(i + 1) {
                assert_eq!(
                    scientific_key(left) == scientific_key(right),
                    left.identity() == right.identity(),
                    "digest equivalence disagreed with the scientific fields"
                );
            }
        }
    }

    type RowFields = (RowKind, bool, Vec<(usize, u64)>);
    type ScientificRows = std::collections::BTreeMap<String, RowFields>;

    fn scientific_key(op: &AggregateOperator) -> (usize, ScientificRows) {
        let mut rows = std::collections::BTreeMap::new();
        for i in 0..op.n_rows() {
            let mut terms: Vec<(usize, u64)> =
                op.row(i).map(|(column, weight)| (column, weight.to_bits())).collect();
            terms.sort_unstable();
            rows.insert(op.names()[i].clone(), (op.kinds()[i], op.is_complete(i), terms));
        }
        (op.n_inputs(), rows)
    }

    #[test]
    fn each_validation_refusal_fires_and_names_the_offender() {
        let one = |row: RowSpec| AggregateOperator::from_rows(2, vec![row]);
        assert!(
            text(&AggregateOperator::from_rows(2, Vec::new()).expect_err("no rows"))
                .contains("no rows")
        );
        assert_eq!(AggregateOperator::empty(2).expect("explicit empty").n_rows(), 0);
        assert!(text(&WindowSpec::new(0, 1, 0).expect_err("length")).contains("length"));
        assert!(text(&WindowSpec::new(1, 0, 0).expect_err("stride")).contains("stride"));
        let message = text(
            &one(RowSpec::new("bad", RowKind::Weighted, vec![(0, f64::NAN)])).expect_err("nan"),
        );
        assert!(message.contains("bad") && message.contains("finite"), "{message}");
        let message =
            text(&one(RowSpec::new("bad", RowKind::Weighted, vec![(0, 0.0)])).expect_err("zero"));
        assert!(message.contains("bad") && message.contains("zero"), "{message}");
        let message = text(
            &one(RowSpec::new("bad", RowKind::Flow, vec![(0, 1.0), (1, 2.0)])).expect_err("flow"),
        );
        assert!(message.contains("bad") && message.contains("Flow"), "{message}");
        let message = text(
            &one(RowSpec::new("bad", RowKind::Mean, vec![(0, 0.5), (1, 0.6)])).expect_err("mean"),
        );
        assert!(message.contains("bad") && message.contains("Mean"), "{message}");
        let message = text(
            &one(RowSpec::new("bad", RowKind::Stock, vec![(0, 1.0), (1, 1.0)])).expect_err("stock"),
        );
        assert!(message.contains("bad") && message.contains("Stock"), "{message}");
        let message = text(
            &AggregateOperator::from_rows(
                2,
                vec![
                    RowSpec::new("dup", RowKind::Weighted, vec![(0, 1.0)]),
                    RowSpec::new("dup", RowKind::Weighted, vec![(1, 1.0)]),
                ],
            )
            .expect_err("duplicate names"),
        );
        assert!(message.contains("dup"), "{message}");
        let message =
            text(&one(RowSpec::new("far", RowKind::Weighted, vec![(2, 1.0)])).expect_err("range"));
        assert!(message.contains("far") && message.contains("column 2"), "{message}");
        let message = text(
            &one(RowSpec::new("twice", RowKind::Weighted, vec![(1, 1.0), (1, 2.0)]))
                .expect_err("duplicate column"),
        );
        assert!(message.contains("twice") && message.contains("column 1"), "{message}");
        let message =
            text(&one(RowSpec::new("hollow", RowKind::Weighted, Vec::new())).expect_err("terms"));
        assert!(message.contains("hollow"), "{message}");
        assert!(one(RowSpec::new("", RowKind::Weighted, vec![(0, 1.0)])).is_err());
        assert!(
            AggregateOperator::from_windows(
                "w",
                RowKind::Weighted,
                spec(1, 1, 0),
                3,
                EdgePolicy::RequireComplete
            )
            .is_err()
        );
        assert!(
            AggregateOperator::from_windows(
                "w",
                RowKind::Flow,
                spec(1, 1, 5),
                3,
                EdgePolicy::RequireComplete
            )
            .is_err()
        );
    }

    #[test]
    fn gram_of_the_summing_structure_matches_the_hand_matrix() {
        let s = total_of_two().with_identity(&["a", "b"]).expect("summing");
        assert_eq!(s.gram_weighted(None).expect("gram"), vec![2.0, 1.0, 1.0, 2.0]);
        // 1*[[1,1],[1,1]] + 2*[[1,0],[0,0]] + 3*[[0,0],[0,1]]
        assert_eq!(
            s.gram_weighted(Some(&[1.0, 2.0, 3.0])).expect("weighted gram"),
            vec![3.0, 1.0, 1.0, 4.0]
        );
        assert!(s.gram_weighted(Some(&[1.0])).is_err());
        assert!(s.gram_weighted(Some(&[1.0, -1.0, 1.0])).is_err());
        assert_eq!(s.gram_work_estimate(), 4 + 1 + 1);
    }

    // The row "total" of `total_of_two` is x0 + x1: dense weights (1, 1) and no shift. A mean
    // row over a window of 2 of 3 inputs has weights (0.5, 0.5, 0).
    #[test]
    #[allow(clippy::float_cmp, reason = "the row weights are the exact coefficients written above")]
    fn a_row_converts_to_the_stats_linear_functional() {
        let functional = total_of_two().row_functional(0).expect("row");
        assert_eq!(functional.weights(), [1.0, 1.0]);
        assert_eq!(functional.shift(), 0.0);
        let mean = AggregateOperator::from_rows(
            3,
            vec![RowSpec::new("m", RowKind::Mean, vec![(1, 0.5), (0, 0.5)])],
        )
        .expect("mean");
        assert_eq!(mean.row_functional(0).expect("row").weights(), [0.5, 0.5, 0.0]);
    }

    // An incomplete window is not a quantity, and a row past the end does not exist.
    #[test]
    fn an_incomplete_or_missing_row_is_refused_as_a_functional() {
        let operator = AggregateOperator::from_windows(
            "q",
            RowKind::Flow,
            spec(3, 3, 0),
            4,
            EdgePolicy::AllowIncompleteTrailing,
        )
        .expect("operator");
        assert!(!operator.all_complete());
        assert_eq!(operator.first_incomplete(), Some("q[1]"));
        assert!(operator.row_functional(0).is_ok());
        assert!(text(&operator.row_functional(1).expect_err("incomplete")).contains("q[1]"));
        assert!(operator.row_functional(2).is_err());
        assert!(total_of_two().all_complete());
        assert_eq!(total_of_two().first_incomplete(), None);
    }
}
