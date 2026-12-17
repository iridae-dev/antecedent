//! Probabilistic reconciliation of forecasts over a declared aggregation structure.
//!
//! The structure is a summing matrix `S` (`n x m`) mapping the `m` bottom-level coordinates
//! to every level: it is declared from an [`AggregateOperator`] of aggregate rows (the kernel
//! appends the identity rows, `S = [A; I]`) or supplied as a dense matrix. Nothing about it
//! is inferred from names or data.
//!
//! Reconciliation is sample-based minimum-trace reconciliation. With `W` the covariance of the
//! base-forecast errors, every joint draw `y` of the base forecasts is mapped by the same
//! linear map
//!
//! ```text
//! y~ = S G y,   G = (S' W^-1 S)^-1 S' W^-1
//! ```
//!
//! computed with Cholesky factors and triangular solves; neither `W` nor `S' W^-1 S` is ever
//! inverted explicitly. The map is applied to the joint draws, never to marginals or to
//! summaries, so the dependence between series is kept. The base forecasts are assumed
//! unbiased; that premise is an obligation on the reconciled declaration, and the method
//! does not repair a bias.
//!
//! # Error covariance
//!
//! One estimator is declared and recorded on the result; there is no fallback between them.
//!
//! * [`ErrorCovariance::Identity`]: ordinary least squares.
//! * [`ErrorCovariance::VarianceScaling`]: a declared diagonal.
//! * [`ErrorCovariance::Shrinkage`]: shrinkage toward the diagonal on the correlation scale.
//!   With the error columns centred and standardised (denominator `R - 1`), `r_ij` the sample
//!   correlation and `w_kij` the product of the standardised errors in row `k`,
//!   `Var^(r_ij) = R / (R - 1)^3 * sum_k (w_kij - mean_k w_kij)^2` and
//!   `lambda = sum_{i != j} Var^(r_ij) / sum_{i != j} r_ij^2`, clipped to `[0, 1]`
//!   (`lambda = 1` when no pair has any in-sample correlation, which includes a single
//!   series). `W = D^(1/2) (lambda I + (1 - lambda) R_corr) D^(1/2)` with `D` the sample
//!   variances. The cost is `O(R n^2)`. A series whose error variance is zero to rounding
//!   (at most `(R eps)^2` times its mean square) is refused, naming it.
//!
//! # Tolerances
//!
//! * Full column rank of `S`: the Cholesky factorization of `S' W^-1 S` fails when a pivot is
//!   at most `16 m eps` times its diagonal entry; the refusal names the bottom series whose
//!   column is dependent on the earlier ones. The same relative rule decides whether `W` is
//!   positive definite.
//! * Coherence of each draw: the all-levels output is `S (G y)`, produced by the operator's
//!   apply. For every draw and every row `r` of `S` it is compared with a separately stored
//!   bottom block summed independently: a compensated (Neumaier) sum of the row's terms
//!   `S_rj bottom_j`, taken from the operator's row terms rather than its apply, so it shares
//!   no arithmetic with the output. The values must agree within `(nnz_r + 1) * eps * scale_r`,
//!   where `nnz_r` is the number of terms of row `r` and
//!   `scale_r = |value_r| + sum_j |S_rj| |bottom_j|`. This guards the output against a
//!   mismatch between the all-levels and bottom blocks; it does not test `G`.
//! * Projection property of the structure, once per call: `G S = I` (`m x m`). It is computed
//!   by pushing every column of `S` through the same solve that maps the draws, and it holds
//!   exactly when coherent base draws (`y = S b`) are returned unchanged (`G y = b`). It fails
//!   for a wrong `G`. Each entry of `G S - I` must be at most
//!   `16 (n + m) eps max(1, kappa)`, where `kappa = (max L_ii / min L_ii)^2` is the pivot
//!   ratio of the Cholesky factor `L` of `S' W^-1 S`, the conditioning of the solve. A
//!   structure that fails is refused before any draw is returned.
//!
//! Sizes are whatever the caller declares. Work and bytes are admitted through the execution
//! context before allocating, and cancellation is polled in every loop over draws.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_core::identity::{CanonicalWriter, SemanticDigest};
use antecedent_stats::result_law::{
    DrawsLaw, LawDeclaration, LawForm, ObligationRef, ResultLaw, ResultLawError,
};

use crate::aggregate::{AggregateOperator, RowKind, RowSpec};
use crate::compose::gaussian_linear::{
    AdmissionRefusal, DrawLawError, admit_kernel, cholesky_spd, draw_row, poll, require_joint,
    solve_lower, solve_lower_transpose,
};
use crate::error::ModelError;

const TAG_STRUCTURE: &str = "antecedent.model.reconcile.structure.v1";
const TAG_RECONCILED: &str = "antecedent.model.reconcile.reconciled.v1";

/// Why a reconciliation was refused.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ReconcileError {
    /// Not admitted: cancelled, over the work limit or over the memory pool.
    #[error(transparent)]
    Admission(#[from] AdmissionRefusal),
    /// The base draws are not usable as a joint law (their alignment key is unaligned).
    #[error(transparent)]
    Draws(#[from] DrawLawError),
    /// A refusal of the stats crate's law construction.
    #[error(transparent)]
    Law(#[from] ResultLawError),
    /// Reconciliation is sample-based: the base law must be retained joint draws.
    #[error("reconciliation needs retained draws as its base law, not a {form} law")]
    NotDraws {
        /// The form of the base law supplied.
        form: LawForm,
    },
    /// A refusal of the aggregate operator.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// An input has the wrong shape or an inconsistent declaration.
    #[error("reconciliation: {0}")]
    Shape(String),
    /// An input value is not finite.
    #[error("reconciliation: {0} is not finite")]
    NotFinite(String),
    /// An aggregate row is an incomplete window and has no observable value.
    #[error("aggregate row `{row}` is an incomplete window and cannot enter a summing structure")]
    IncompleteRow {
        /// The row.
        row: String,
    },
    /// A series of the structure has no column in the base draws or the error sample.
    #[error("series `{name}` of the structure is missing from {from}")]
    MissingSeries {
        /// The series.
        name: String,
        /// Where it was looked up.
        from: &'static str,
    },
    /// A name occurs more than once among the base columns.
    #[error("base series `{name}` is named more than once")]
    DuplicateSeries {
        /// The series.
        name: String,
    },
    /// `S` does not have full column rank under `W`: the column of this bottom series is a
    /// combination of the earlier ones.
    #[error("the summing structure is rank deficient: bottom series `{series}` is dependent")]
    RankDeficient {
        /// The bottom series.
        series: String,
    },
    /// A series has zero error variance.
    #[error("series `{series}` has zero error variance; its correlations are undefined")]
    ZeroVarianceSeries {
        /// The series.
        series: String,
    },
    /// A declared error variance is not finite and positive.
    #[error("series `{series}` has error variance {variance}; it must be finite and positive")]
    InvalidVariance {
        /// The series.
        series: String,
        /// The declared variance.
        variance: f64,
    },
    /// The error covariance is not positive definite; the series is the first whose pivot
    /// vanished.
    #[error("the error covariance is singular at series `{series}`")]
    ErrorCovarianceSingular {
        /// The series.
        series: String,
    },
    /// The map `G` does not satisfy `G S = I` for this structure within the stated tolerance,
    /// so coherent base draws would not be returned unchanged.
    #[error(
        "the reconciliation map is not a projection onto the structure: G S differs from the \
         identity by {residual} at bottom series `{series}` (tolerance {tolerance})"
    )]
    NotAProjection {
        /// The bottom series of the first entry of `G S - I` that exceeded the tolerance.
        series: String,
        /// The absolute deviation of that entry.
        residual: f64,
        /// The tolerance it exceeded.
        tolerance: f64,
    },
    /// A reconciled draw is not coherent with the structure.
    #[error(
        "reconciled draw {draw} is not coherent at row `{row}`: it differs from the structure \
         applied to its bottom values by {violation} (tolerance {tolerance})"
    )]
    Incoherent {
        /// The draw.
        draw: usize,
        /// The row.
        row: String,
        /// The absolute difference.
        violation: f64,
        /// The tolerance it exceeded.
        tolerance: f64,
    },
}

fn work_of(a: usize, b: usize, c: usize) -> u128 {
    (a as u128).saturating_mul(b as u128).saturating_mul(c as u128)
}

// -------------------------------------------------------------------- structure

/// A declared summing structure: `n` named rows over `m` bottom-level coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct SummingStructure {
    operator: AggregateOperator,
    bottom_names: Vec<String>,
    identity: SemanticDigest,
}

impl SummingStructure {
    /// `S = [A; I]` from the aggregate rows `A` over the bottom series `bottom_names` (one
    /// per input of `A`). Rows of `S` are the aggregate rows in declaration order, then one
    /// identity row per bottom series carrying its name.
    ///
    /// # Errors
    /// [`ReconcileError::IncompleteRow`] for an incomplete aggregate row, naming it;
    /// [`ReconcileError::Shape`] when `bottom_names` does not match the inputs of `A`;
    /// [`ReconcileError::Model`] when a name collides.
    pub fn from_aggregates(
        aggregates: &AggregateOperator,
        bottom_names: &[String],
    ) -> Result<Self, ReconcileError> {
        for i in 0..aggregates.n_rows() {
            if !aggregates.is_complete(i) {
                return Err(ReconcileError::IncompleteRow { row: aggregates.names()[i].clone() });
            }
        }
        if bottom_names.len() != aggregates.n_inputs() {
            return Err(ReconcileError::Shape(format!(
                "{} bottom series for {} aggregate inputs",
                bottom_names.len(),
                aggregates.n_inputs()
            )));
        }
        let operator = aggregates.with_identity(bottom_names)?;
        Ok(Self::finish(operator, bottom_names.to_vec()))
    }

    /// A structure from a dense row-major `S` (`row_names.len()` rows by `bottom_names.len()`
    /// columns). Rank is checked when reconciling.
    ///
    /// # Errors
    /// [`ReconcileError::Shape`] when `S` has the wrong length or fewer rows than columns;
    /// [`ReconcileError::NotFinite`]; [`ReconcileError::Model`] for a repeated or empty name or
    /// an all-zero row.
    pub fn from_matrix(
        row_names: &[String],
        bottom_names: &[String],
        s: &[f64],
    ) -> Result<Self, ReconcileError> {
        let (n, m) = (row_names.len(), bottom_names.len());
        if n.checked_mul(m) != Some(s.len()) || m == 0 {
            return Err(ReconcileError::Shape(format!(
                "{} values for {n} rows and {m} bottom series",
                s.len()
            )));
        }
        if n < m {
            return Err(ReconcileError::Shape(format!(
                "{n} rows cannot span {m} bottom series: the structure needs n >= m"
            )));
        }
        if s.iter().any(|v| !v.is_finite()) {
            return Err(ReconcileError::NotFinite("the summing matrix".into()));
        }
        let rows: Vec<RowSpec> = (0..n)
            .map(|i| {
                let terms: Vec<(usize, f64)> = (0..m)
                    .filter(|&j| s[i * m + j].abs() > 0.0)
                    .map(|j| (j, s[i * m + j]))
                    .collect();
                RowSpec::new(row_names[i].clone(), RowKind::Weighted, terms)
            })
            .collect();
        let operator = AggregateOperator::from_rows(m, rows)?;
        Ok(Self::finish(operator, bottom_names.to_vec()))
    }

    fn finish(operator: AggregateOperator, bottom_names: Vec<String>) -> Self {
        let operator_identity = operator.identity();
        let mut w = CanonicalWriter::new(TAG_STRUCTURE);
        w.bytes(operator_identity.as_bytes()).texts(&bottom_names);
        Self { identity: SemanticDigest::from_bytes(w.finish()), operator, bottom_names }
    }

    /// Number of rows `n` (every level, bottom included).
    #[must_use]
    pub fn n_rows(&self) -> usize {
        self.operator.n_rows()
    }

    /// Number of bottom-level coordinates `m`.
    #[must_use]
    pub const fn n_bottom(&self) -> usize {
        self.operator.n_inputs()
    }

    /// Row names in structure order.
    #[must_use]
    pub fn row_names(&self) -> &[String] {
        self.operator.names()
    }

    /// Bottom-level names in column order.
    #[must_use]
    pub fn bottom_names(&self) -> &[String] {
        &self.bottom_names
    }

    /// The summing matrix as an aggregate operator.
    #[must_use]
    pub const fn operator(&self) -> &AggregateOperator {
        &self.operator
    }

    /// Identity of the structure: the operator's identity and the bottom names.
    #[must_use]
    pub const fn identity(&self) -> SemanticDigest {
        self.identity
    }
}

// ------------------------------------------------------------ error covariance

/// Declared base-forecast errors: `n_rows` error vectors over named series, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct ErrorSample {
    names: Vec<String>,
    data: Vec<f64>,
    n_rows: usize,
}

impl ErrorSample {
    /// An error sample of `n_rows` rows over the series `names`.
    ///
    /// # Errors
    /// [`ReconcileError::Shape`] for fewer than two rows, no series or a buffer of another
    /// length; [`ReconcileError::DuplicateSeries`]; [`ReconcileError::NotFinite`].
    pub fn new(names: Vec<String>, data: Vec<f64>, n_rows: usize) -> Result<Self, ReconcileError> {
        if n_rows < 2 || names.is_empty() {
            return Err(ReconcileError::Shape(
                "an error sample needs at least two rows and one series".into(),
            ));
        }
        if n_rows.checked_mul(names.len()) != Some(data.len()) {
            return Err(ReconcileError::Shape(format!(
                "{} values for {n_rows} error rows of {} series",
                data.len(),
                names.len()
            )));
        }
        for (i, name) in names.iter().enumerate() {
            if names[..i].contains(name) {
                return Err(ReconcileError::DuplicateSeries { name: name.clone() });
            }
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(ReconcileError::NotFinite("the error sample".into()));
        }
        Ok(Self { names, data, n_rows })
    }

    /// Number of error rows.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Series names, one per column.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }
}

/// The declared estimator of the base-forecast error covariance `W`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ErrorCovariance {
    /// `W = I`: ordinary least squares.
    Identity,
    /// A declared diagonal `W`, one variance per structure row, in structure order.
    VarianceScaling(Vec<f64>),
    /// Shrinkage toward the diagonal estimated from declared error rows.
    Shrinkage(ErrorSample),
}

/// The estimator that was used, as recorded on a result.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ErrorEstimator {
    /// `W = I`.
    Identity,
    /// A declared diagonal.
    VarianceScaling,
    /// Shrinkage with the intensity it produced.
    Shrinkage {
        /// The intensity used, clipped to `[0, 1]`.
        lambda: f64,
        /// The intensity before clipping.
        raw_lambda: f64,
        /// Error rows it was estimated from.
        n_error_rows: usize,
    },
}

/// A shrinkage estimate of the error covariance.
#[derive(Clone, Debug, PartialEq)]
pub struct ShrinkageEstimate {
    matrix: Vec<f64>,
    lambda: f64,
    raw_lambda: f64,
}

impl ShrinkageEstimate {
    /// Row-major `n x n` covariance, in the order of the requested series.
    #[must_use]
    pub fn matrix(&self) -> &[f64] {
        &self.matrix
    }

    /// The intensity used, clipped to `[0, 1]`.
    #[must_use]
    pub const fn lambda(&self) -> f64 {
        self.lambda
    }

    /// The analytic intensity before clipping.
    #[must_use]
    pub const fn raw_lambda(&self) -> f64 {
        self.raw_lambda
    }
}

/// Shrinkage estimate of the error covariance over the series `order`, matching sample
/// columns to `order` by name.
///
/// # Errors
/// [`ReconcileError::MissingSeries`] when a series of `order` has no column;
/// [`ReconcileError::Shape`] when the sample has extra columns;
/// [`ReconcileError::ZeroVarianceSeries`]; admission refusals.
pub fn shrinkage_error_covariance(
    sample: &ErrorSample,
    order: &[String],
    ctx: &ExecutionContext,
) -> Result<ShrinkageEstimate, ReconcileError> {
    let n = order.len();
    let r = sample.n_rows;
    if sample.names.len() != n {
        return Err(ReconcileError::Shape(format!(
            "the error sample has {} series for a structure of {n} rows",
            sample.names.len()
        )));
    }
    let mut columns = Vec::with_capacity(n);
    for name in order {
        let position =
            sample.names.iter().position(|candidate| candidate == name).ok_or_else(|| {
                ReconcileError::MissingSeries { name: name.clone(), from: "the error sample" }
            })?;
        columns.push(position);
    }
    let _lease = admit_kernel(
        ctx,
        work_of(r, n, n).saturating_mul(2).saturating_add(work_of(r, n, 1).saturating_mul(3)),
        work_of(r, n, 1).saturating_add(work_of(n, n, 2)),
    )?;
    let width = sample.names.len();
    let rows_f = r as f64;
    // Standardised errors, one column per series in the order requested.
    let mut z = vec![0.0_f64; r * n];
    let mut sd = vec![0.0_f64; n];
    for (i, &column) in columns.iter().enumerate() {
        poll(ctx)?;
        let mean = (0..r).map(|k| sample.data[k * width + column]).sum::<f64>() / rows_f;
        let square_mean =
            (0..r).map(|k| sample.data[k * width + column].powi(2)).sum::<f64>() / rows_f;
        let variance =
            (0..r).map(|k| (sample.data[k * width + column] - mean).powi(2)).sum::<f64>()
                / (rows_f - 1.0);
        let floor = (rows_f * f64::EPSILON).powi(2) * square_mean;
        if !variance.is_finite() || variance <= floor {
            return Err(ReconcileError::ZeroVarianceSeries { series: order[i].clone() });
        }
        sd[i] = variance.sqrt();
        for k in 0..r {
            z[k * n + i] = (sample.data[k * width + column] - mean) / sd[i];
        }
    }
    let mut correlation = vec![0.0_f64; n * n];
    let mut numerator = 0.0_f64;
    let mut denominator = 0.0_f64;
    let scale_r = rows_f / (rows_f - 1.0);
    for i in 0..n {
        poll(ctx)?;
        for j in 0..i {
            let w_mean = (0..r).map(|k| z[k * n + i] * z[k * n + j]).sum::<f64>() / rows_f;
            let spread: f64 = (0..r).map(|k| (z[k * n + i] * z[k * n + j] - w_mean).powi(2)).sum();
            let rho = scale_r * w_mean;
            numerator += rows_f / (rows_f - 1.0).powi(3) * spread;
            denominator += rho * rho;
            correlation[i * n + j] = rho;
            correlation[j * n + i] = rho;
        }
    }
    let raw_lambda = if denominator > 0.0 { numerator / denominator } else { 1.0 };
    let lambda = raw_lambda.clamp(0.0, 1.0);
    let mut matrix = vec![0.0_f64; n * n];
    for i in 0..n {
        matrix[i * n + i] = sd[i] * sd[i];
        for j in 0..i {
            let value = (1.0 - lambda) * correlation[i * n + j] * sd[i] * sd[j];
            matrix[i * n + j] = value;
            matrix[j * n + i] = value;
        }
    }
    Ok(ShrinkageEstimate { matrix, lambda, raw_lambda })
}

// ------------------------------------------------------------------- result

/// How far the reconciled draws are from exact coherence and the map from a projection, and
/// the rules that decided it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoherenceCheck {
    max_violation: f64,
    max_tolerance_ratio: f64,
    projection_residual: f64,
    projection_tolerance: f64,
}

impl CoherenceCheck {
    /// The largest absolute entry of `G S - I` (the projection property of the structure,
    /// checked once per call).
    #[must_use]
    pub const fn projection_residual(&self) -> f64 {
        self.projection_residual
    }

    /// The tolerance [`Self::projection_residual`] was held to.
    #[must_use]
    pub const fn projection_tolerance(&self) -> f64 {
        self.projection_tolerance
    }

    /// The largest `|value_r - (S bottom)_r|` over all draws and rows, the right-hand side
    /// summed independently of the operator's apply.
    #[must_use]
    pub const fn max_violation(&self) -> f64 {
        self.max_violation
    }

    /// The largest violation as a fraction of its row's tolerance
    /// `(nnz_r + 1) * eps * scale_r`; at most one for a set that was returned.
    #[must_use]
    pub const fn max_tolerance_ratio(&self) -> f64 {
        self.max_tolerance_ratio
    }
}

/// Reconciled joint draws and the lineage that produced them.
///
/// The all-levels draws are a draw set of the stats crate: each is the base draw mapped by the
/// one linear map, so the weights and the alignment key of the base draws are kept (a
/// transformation applied draw by draw does not change which rows go together). The result
/// is a law of its own: its declaration records the base law's identity, the summing
/// structure and the covariance choice, and carries the parents' obligations plus the
/// premise that the base forecasts are unbiased. An assessment of the base law does not
/// carry over.
#[derive(Clone, Debug, PartialEq)]
pub struct ReconciledDraws {
    all: DrawsLaw,
    bottom: DrawsLaw,
    row_names: Vec<String>,
    bottom_names: Vec<String>,
    estimator: ErrorEstimator,
    structure_identity: SemanticDigest,
    coherence: CoherenceCheck,
    base_identity: SemanticDigest,
    declaration: LawDeclaration,
    law_identity: SemanticDigest,
}

impl ReconciledDraws {
    /// The reconciled draws at every level as a result law.
    #[must_use]
    pub fn law(&self) -> ResultLaw {
        ResultLaw::Draws(self.all.clone())
    }

    /// The reconciled draws at every level, `n_draws x n_rows`, in structure row order.
    #[must_use]
    pub const fn draws(&self) -> &DrawsLaw {
        &self.all
    }

    /// The reconciled bottom-level draws, `n_draws x n_bottom`: the same draws read at the
    /// bottom coordinates, under the same weights and alignment key.
    #[must_use]
    pub const fn bottom_draws(&self) -> &DrawsLaw {
        &self.bottom
    }

    /// Reconciled draws at every level, row-major `n_draws x n_rows`, in structure row order.
    #[must_use]
    pub fn all_levels(&self) -> &[f64] {
        self.all.values()
    }

    /// Reconciled bottom-level draws, row-major `n_draws x n_bottom`.
    #[must_use]
    pub fn bottom(&self) -> &[f64] {
        self.bottom.values()
    }

    /// Number of draws.
    #[must_use]
    pub fn n_draws(&self) -> usize {
        self.all.len()
    }

    /// The declaration of the reconciled law: the base declaration with a declaration digest
    /// that records the base law's identity, the summing structure and the covariance choice.
    #[must_use]
    pub const fn declaration(&self) -> &LawDeclaration {
        &self.declaration
    }

    /// Bind an admitted error source to the reconciled law's evidence.
    #[doc(hidden)]
    #[must_use]
    pub fn with_error_evidence(mut self, evidence: SemanticDigest) -> Self {
        self.declaration = self.declaration.with_evidence(evidence);
        self.law_identity = self.all.law_identity(&self.declaration);
        self
    }

    /// The identity of the base law the draws were reconciled from.
    #[must_use]
    pub const fn base_identity(&self) -> SemanticDigest {
        self.base_identity
    }

    /// The law identity of the reconciled law. It differs from the base law's.
    #[must_use]
    pub const fn law_identity(&self) -> SemanticDigest {
        self.law_identity
    }

    /// Row names of [`Self::all_levels`].
    #[must_use]
    pub fn row_names(&self) -> &[String] {
        &self.row_names
    }

    /// Column names of [`Self::bottom`].
    #[must_use]
    pub fn bottom_names(&self) -> &[String] {
        &self.bottom_names
    }

    /// The error-covariance estimator used.
    #[must_use]
    pub const fn estimator(&self) -> &ErrorEstimator {
        &self.estimator
    }

    /// The shrinkage intensity, when the shrinkage estimator was used.
    #[must_use]
    pub fn lambda(&self) -> Option<f64> {
        match self.estimator {
            ErrorEstimator::Shrinkage { lambda, .. } => Some(lambda),
            _ => None,
        }
    }

    /// Identity of the structure.
    #[must_use]
    pub const fn structure_identity(&self) -> SemanticDigest {
        self.structure_identity
    }

    /// The coherence checks every returned draw and the map passed.
    #[must_use]
    pub const fn coherence(&self) -> CoherenceCheck {
        self.coherence
    }
}

// ------------------------------------------------------------- reconciliation

/// The error covariance in the form the projection solves with.
enum Weighting {
    /// Inverse variances (`None` is the identity).
    Diagonal(Option<Vec<f64>>),
    /// The lower Cholesky factor of a dense `W`.
    Full(Vec<f64>),
}

/// The map `G` from one base draw to its bottom coordinates: `G y = (S' W^-1 S)^-1 S' W^-1 y`
/// by the weighting's solves and the Cholesky factor of `S' W^-1 S`.
struct Projector<'a> {
    weighting: &'a Weighting,
    whitened: Option<&'a [f64]>,
    operator: &'a AggregateOperator,
    identity_tail: bool,
    gram_factor: &'a [f64],
    n: usize,
    m: usize,
}

// A single total over an identity block makes both sparse products
// contiguous. Keep the two triangular solves and the row addition order.
fn project_total<const M: usize>(
    draws: &[f64],
    factor: &[f64],
    all: &mut [f64],
    bottom: &mut [f64],
    ctx: &ExecutionContext,
) -> Result<(), ReconcileError> {
    for ((draw, output), rhs) in
        draws.chunks_exact(M + 1).zip(all.chunks_exact_mut(M + 1)).zip(bottom.chunks_exact_mut(M))
    {
        poll(ctx)?;
        let mut b = [0.0; M];
        for i in 0..M {
            b[i] = (0.0 + draw[0]) + draw[i + 1];
        }
        solve_lower(factor, M, &mut b);
        solve_lower_transpose(factor, M, &mut b);
        let mut total = 0.0;
        for i in 0..M {
            total += b[i];
            output[i + 1] = 0.0 + b[i];
        }
        output[0] = total;
        rhs.copy_from_slice(&b);
    }
    Ok(())
}

impl Projector<'_> {
    /// Overwrite `y` (length `n`, destroyed) and write `G y` into `rhs` (length `m`).
    fn solve(&self, y: &mut [f64], rhs: &mut [f64]) -> Result<(), ReconcileError> {
        let (n, m) = (self.n, self.m);
        match (self.weighting, self.whitened) {
            (Weighting::Diagonal(winv), _) => {
                if let Some(winv) = winv {
                    for (slot, w) in y.iter_mut().zip(winv) {
                        *slot *= w;
                    }
                }
                if self.identity_tail {
                    // Accumulate aggregate rows first to preserve CSR addition order.
                    rhs.fill(0.0);
                    let (aggregates, inputs) = y.split_at(n - m);
                    for (i, &v) in aggregates.iter().enumerate() {
                        for (j, weight) in self.operator.row(i) {
                            rhs[j] += weight * v;
                        }
                    }
                    for (slot, &v) in rhs.iter_mut().zip(inputs) {
                        *slot += v;
                    }
                } else {
                    self.operator.apply_transpose(y, rhs)?;
                }
            }
            (Weighting::Full(factor), Some(z)) => {
                solve_lower(factor, n, y);
                for (c, slot) in rhs.iter_mut().enumerate() {
                    *slot = (0..n).map(|i| z[i * m + c] * y[i]).sum();
                }
            }
            (Weighting::Full(_), None) => {
                return Err(ReconcileError::Shape("the whitened structure is missing".into()));
            }
        }
        solve_lower(self.gram_factor, m, rhs);
        solve_lower_transpose(self.gram_factor, m, rhs);
        Ok(())
    }
}

/// Reconcile the jointly aligned `base` law (retained draws, columns named `base_names`) over
/// `structure` with the declared error covariance. `base_declaration` is the declaration of
/// the base law; the base law's identity is computed from it and recorded, with the structure
/// and the covariance choice, in the declaration of the reconciled law.
///
/// The map is applied to every draw alone, so the weights and the alignment key of the base
/// draws are kept on the result. Base columns are matched to the structure's rows by name and
/// every column must be used.
///
/// # Errors
/// [`ReconcileError::NotDraws`] for a base law that is not retained draws;
/// [`DrawLawError::NotAligned`] for unaligned draws;
/// [`ReconcileError::MissingSeries`] / [`ReconcileError::DuplicateSeries`] /
/// [`ReconcileError::Shape`] for a mismatch of names; [`ReconcileError::RankDeficient`];
/// [`ReconcileError::InvalidVariance`]; [`ReconcileError::ErrorCovarianceSingular`];
/// [`ReconcileError::NotAProjection`]; [`ReconcileError::Incoherent`]; admission refusals.
#[allow(clippy::too_many_lines, reason = "the reconciliation steps read in order in one place")]
pub fn reconcile(
    structure: &SummingStructure,
    base: &ResultLaw,
    base_declaration: &LawDeclaration,
    base_names: &[String],
    covariance: &ErrorCovariance,
    ctx: &ExecutionContext,
) -> Result<ReconciledDraws, ReconcileError> {
    type TotalKernel =
        fn(&[f64], &[f64], &mut [f64], &mut [f64], &ExecutionContext) -> Result<(), ReconcileError>;
    const SMALL_TOTALS: [TotalKernel; 8] = [
        project_total::<1>,
        project_total::<2>,
        project_total::<3>,
        project_total::<4>,
        project_total::<5>,
        project_total::<6>,
        project_total::<7>,
        project_total::<8>,
    ];

    let Some(base_draws) = base.as_draws() else {
        return Err(ReconcileError::NotDraws { form: base.form() });
    };
    require_joint(base_draws)?;
    let base_identity = base.law_identity(base_declaration);
    let (n, m, big_n) = (structure.n_rows(), structure.n_bottom(), base_draws.len());
    if base_draws.dimension() != n || base_names.len() != n {
        return Err(ReconcileError::Shape(format!(
            "the base draws have {} columns and {} names for a structure of {n} rows",
            base_draws.dimension(),
            base_names.len()
        )));
    }
    for (i, name) in base_names.iter().enumerate() {
        if base_names[..i].contains(name) {
            return Err(ReconcileError::DuplicateSeries { name: name.clone() });
        }
    }
    let mut column_of_row = Vec::with_capacity(n);
    for name in structure.row_names() {
        let position =
            base_names.iter().position(|candidate| candidate == name).ok_or_else(|| {
                ReconcileError::MissingSeries { name: name.clone(), from: "the base draws" }
            })?;
        column_of_row.push(position);
    }
    let operator = structure.operator();

    let (weighting, estimator) = match covariance {
        ErrorCovariance::Identity => (Weighting::Diagonal(None), ErrorEstimator::Identity),
        ErrorCovariance::VarianceScaling(variances) => {
            if variances.len() != n {
                return Err(ReconcileError::Shape(format!(
                    "{} variances for a structure of {n} rows",
                    variances.len()
                )));
            }
            for (i, &variance) in variances.iter().enumerate() {
                if !variance.is_finite() || variance <= 0.0 {
                    return Err(ReconcileError::InvalidVariance {
                        series: structure.row_names()[i].clone(),
                        variance,
                    });
                }
            }
            (
                Weighting::Diagonal(Some(variances.iter().map(|v| 1.0 / v).collect())),
                ErrorEstimator::VarianceScaling,
            )
        }
        ErrorCovariance::Shrinkage(sample) => {
            let estimate = shrinkage_error_covariance(sample, structure.row_names(), ctx)?;
            let factor = cholesky_spd(estimate.matrix(), n, 16.0 * n as f64 * f64::EPSILON)
                .map_err(|j| ReconcileError::ErrorCovarianceSingular {
                    series: structure.row_names()[j].clone(),
                })?;
            (
                Weighting::Full(factor),
                ErrorEstimator::Shrinkage {
                    lambda: estimate.lambda(),
                    raw_lambda: estimate.raw_lambda(),
                    n_error_rows: sample.n_rows(),
                },
            )
        }
    };

    // Per draw (and once per column of S for the projection check): the weighting, the
    // transpose product and the two triangular solves.
    let per_draw =
        work_of(n, n, 1).saturating_add(work_of(n, m, 2)).saturating_add(work_of(m, m, 2));
    let work = per_draw
        .saturating_mul((big_n as u128).saturating_add(m as u128))
        .saturating_add(work_of(n, n, m))
        .saturating_add(work_of(n, m, m))
        .saturating_add(work_of(m, m, m));
    let cells = work_of(big_n, n + m, 2)
        .saturating_add(work_of(big_n, 2, 1))
        .saturating_add(work_of(n, n, 1))
        .saturating_add(work_of(n, m, 2))
        .saturating_add(work_of(m, m, 2))
        .saturating_add(work_of(n, m, 1))
        .saturating_add((2 * n + 2 * m) as u128);
    let _lease = admit_kernel(ctx, work, cells)?;

    // S' W^-1 S through its Cholesky factor, and for a full W the whitened summing matrix.
    let rank_tolerance = 16.0 * m as f64 * f64::EPSILON;
    let (gram, whitened) = match &weighting {
        Weighting::Diagonal(winv) => (operator.gram_weighted(winv.as_deref())?, None),
        Weighting::Full(factor) => {
            let s_dense = operator.dense();
            let mut z = vec![0.0_f64; n * m];
            let mut column = vec![0.0_f64; n];
            for c in 0..m {
                poll(ctx)?;
                for (i, slot) in column.iter_mut().enumerate() {
                    *slot = s_dense[i * m + c];
                }
                solve_lower(factor, n, &mut column);
                for (i, &value) in column.iter().enumerate() {
                    z[i * m + c] = value;
                }
            }
            let mut gram = vec![0.0_f64; m * m];
            for a in 0..m {
                for b in 0..=a {
                    let sum: f64 = (0..n).map(|i| z[i * m + a] * z[i * m + b]).sum();
                    gram[a * m + b] = sum;
                    gram[b * m + a] = sum;
                }
            }
            (gram, Some(z))
        }
    };
    let gram_factor = cholesky_spd(&gram, m, rank_tolerance).map_err(|j| {
        ReconcileError::RankDeficient { series: structure.bottom_names()[j].clone() }
    })?;

    let projector = Projector {
        weighting: &weighting,
        whitened: whitened.as_deref(),
        operator,
        identity_tail: (0..m).all(|j| operator.row(n - m + j).eq([(j, 1.0)])),
        gram_factor: &gram_factor,
        n,
        m,
    };
    let mut all = vec![0.0_f64; big_n * n];
    let mut bottom = vec![0.0_f64; big_n * m];
    let total = projector.identity_tail
        && n == m + 1
        && matches!(weighting, Weighting::Diagonal(None))
        && column_of_row.iter().copied().eq(0..n)
        && operator.row(0).eq((0..m).map(|j| (j, 1.0)));
    if total && let Some(kernel) = SMALL_TOTALS.get(m - 1) {
        kernel(base_draws.values(), &gram_factor, &mut all, &mut bottom, ctx)?;
    } else {
        let mut y = vec![0.0_f64; n];
        for d in 0..big_n {
            poll(ctx)?;
            let draw = draw_row(base_draws, d);
            for (slot, &column) in y.iter_mut().zip(&column_of_row) {
                *slot = draw[column];
            }
            let rhs = &mut bottom[d * m..(d + 1) * m];
            projector.solve(&mut y, rhs)?;
            let output = &mut all[d * n..(d + 1) * n];
            if projector.identity_tail {
                let (aggregates, inputs) = output.split_at_mut(n - m);
                for (i, slot) in aggregates.iter_mut().enumerate() {
                    *slot = operator.row(i).fold(0.0, |acc, (j, w)| acc + w * rhs[j]);
                }
                // Keep the initial addition for negative zero.
                for (slot, &v) in inputs.iter_mut().zip(rhs.iter()) {
                    *slot = 0.0 + v;
                }
            } else {
                operator.apply(rhs, output)?;
            }
        }
    }
    // G S = I once for the structure, through the same solve the draws went through.
    let tolerance = projection_tolerance(n, &gram_factor, m);
    let projection_residual = {
        let mut column = vec![0.0_f64; n];
        check_projection(structure, tolerance, ctx, &mut |source, out| {
            column.copy_from_slice(source);
            projector.solve(&mut column, out)
        })?
    };
    let coherence =
        check_coherence(structure, &all, &bottom, big_n, projection_residual, tolerance, ctx)?;

    // The lineage: the structure and the covariance choice with the data it was estimated
    // from. The map is a function of these. The base law's identity joins it in the derived
    // declaration.
    let mut w = CanonicalWriter::new(TAG_RECONCILED);
    w.bytes(structure.identity().as_bytes());
    match covariance {
        ErrorCovariance::Identity => {
            w.word(0);
        }
        ErrorCovariance::VarianceScaling(variances) => {
            w.word(1).reals(variances);
        }
        ErrorCovariance::Shrinkage(sample) => {
            w.word(2).texts(&sample.names).word(sample.n_rows as u64).reals(&sample.data);
        }
    }
    let lineage = SemanticDigest::from_bytes(w.finish());
    // The premise is recorded beside the map, on the declaration. Admission of the input
    // stays with the caller.
    let unbiased = ObligationRef::new(base_identity, "unbiased_base_forecasts");
    let declaration =
        LawDeclaration::derived((base_declaration, &base_identity), &[], &lineage, &[unbiased]);
    // Every draw went through the same map on its own, so weights and key are the base's.
    let weights = base_draws.weights().map(<[f64]>::to_vec);
    let alignment = *base_draws.alignment();
    let all = DrawsLaw::new(all, n, weights.clone(), alignment)?;
    let bottom = DrawsLaw::new(bottom, m, weights, alignment)?;
    let law_identity = all.law_identity(&declaration);
    Ok(ReconciledDraws {
        all,
        bottom,
        row_names: structure.row_names().to_vec(),
        bottom_names: structure.bottom_names().to_vec(),
        estimator,
        structure_identity: structure.identity(),
        coherence,
        base_identity,
        declaration,
        law_identity,
    })
}

/// The tolerance for the entries of `G S - I`: `16 (n + m) eps max(1, kappa)`, with `kappa`
/// the squared ratio of the largest to the smallest diagonal entry of the Cholesky factor of
/// `S' W^-1 S` (the conditioning of the solve).
fn projection_tolerance(n: usize, gram_factor: &[f64], m: usize) -> f64 {
    let mut largest = 0.0_f64;
    let mut smallest = f64::INFINITY;
    for i in 0..m {
        let pivot = gram_factor[i * m + i].abs();
        largest = largest.max(pivot);
        smallest = smallest.min(pivot);
    }
    let kappa = if smallest > 0.0 { (largest / smallest).powi(2) } else { f64::INFINITY };
    16.0 * (n + m) as f64 * f64::EPSILON * kappa.max(1.0)
}

/// One column of the summing map, applied the same way the draws are.
type ColumnProject<'a> = dyn FnMut(&[f64], &mut [f64]) -> Result<(), ReconcileError> + 'a;

/// `G S = I`: pushes each column of the dense `S` through `project` (the map that is applied to
/// the draws) and compares the `m` results with the identity columns. Returns the largest
/// absolute entry of `G S - I`.
///
/// # Errors
/// [`ReconcileError::NotAProjection`] when an entry is non-finite or exceeds `tolerance`;
/// admission refusals when cancelled; whatever `project` returns.
fn check_projection(
    structure: &SummingStructure,
    tolerance: f64,
    ctx: &ExecutionContext,
    project: &mut ColumnProject<'_>,
) -> Result<f64, ReconcileError> {
    let (n, m) = (structure.n_rows(), structure.n_bottom());
    let dense = structure.operator().dense();
    let mut column = vec![0.0_f64; n];
    let mut image = vec![0.0_f64; m];
    let mut residual = 0.0_f64;
    for c in 0..m {
        poll(ctx)?;
        for (i, slot) in column.iter_mut().enumerate() {
            *slot = dense[i * m + c];
        }
        project(&column, &mut image)?;
        for (j, &value) in image.iter().enumerate() {
            let expected = if j == c { 1.0 } else { 0.0 };
            let deviation = (value - expected).abs();
            if !deviation.is_finite() || deviation > tolerance {
                return Err(ReconcileError::NotAProjection {
                    series: structure.bottom_names()[j].clone(),
                    residual: deviation,
                    tolerance,
                });
            }
            residual = residual.max(deviation);
        }
    }
    Ok(residual)
}

/// Neumaier compensated sum of `weight * x[column]` over a row's terms.
fn compensated_row_sum(terms: impl Iterator<Item = (usize, f64)>, x: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut compensation = 0.0_f64;
    for (column, weight) in terms {
        let term = weight * x[column];
        let next = sum + term;
        compensation +=
            if sum.abs() >= term.abs() { (sum - next) + term } else { (term - next) + sum };
        sum = next;
    }
    sum + compensation
}

/// Every reconciled value equals the compensated sum of its row's terms over the draw's
/// separately stored bottom block, within `(nnz_r + 1) * eps * scale_r`; non-finite values
/// fail. The sum uses the operator's row terms and not its apply, so it shares no arithmetic
/// with the all-levels output.
fn check_coherence(
    structure: &SummingStructure,
    all: &[f64],
    bottom: &[f64],
    n_draws: usize,
    projection_residual: f64,
    projection_tolerance: f64,
    ctx: &ExecutionContext,
) -> Result<CoherenceCheck, ReconcileError> {
    let (n, m) = (structure.n_rows(), structure.n_bottom());
    let operator = structure.operator();
    // For [A; I] the last m checks compare one unit-weight term
    // with its independently stored bottom value. Verify the actual
    // operator once, since arbitrary user matrices are accepted too.
    let identity_tail = (0..m).all(|j| operator.row(n - m + j).eq([(j, 1.0)]));
    let mut max_violation = 0.0_f64;
    let mut max_ratio = 0.0_f64;
    for d in 0..n_draws {
        poll(ctx)?;
        let b = &bottom[d * m..(d + 1) * m];
        let draw = &all[d * n..(d + 1) * n];
        // An exact finite match contributes zero violation and ratio.
        // On any mismatch run the full ordered check, including tolerance
        // and the original error location.
        let checked = if identity_tail
            && draw[n - m..].iter().zip(b).all(|(&x, &y)| x.is_finite() && x.eq(&y))
        {
            n - m
        } else {
            n
        };
        for (r, &value) in draw[..checked].iter().enumerate() {
            let expected = compensated_row_sum(operator.row(r), b);
            let mut scale = value.abs();
            let mut terms = 0usize;
            for (column, weight) in operator.row(r) {
                scale += weight.abs() * b[column].abs();
                terms += 1;
            }
            let tolerance = (terms + 1) as f64 * f64::EPSILON * scale;
            let violation = (value - expected).abs();
            if !violation.is_finite() || violation > tolerance {
                return Err(ReconcileError::Incoherent {
                    draw: d,
                    row: structure.row_names()[r].clone(),
                    violation,
                    tolerance,
                });
            }
            max_violation = max_violation.max(violation);
            let ratio = if tolerance > 0.0 { violation / tolerance } else { 0.0 };
            max_ratio = max_ratio.max(ratio);
        }
    }
    Ok(CoherenceCheck {
        max_violation,
        max_tolerance_ratio: max_ratio,
        projection_residual,
        projection_tolerance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aggregate::{EdgePolicy, WindowSpec};
    use antecedent_stats::result_law::{
        AlignmentKey, Basis, ColumnCoordinate, Coordinates, GaussianLaw, LawEvidence, LawParts,
        NormalityBasis, ObligationRef, ProviderSource, QuantityCoordinates, Reading, Regime,
        Subject,
    };

    fn declaration(seed: u8) -> LawDeclaration {
        let d = |b: u8| SemanticDigest::from_bytes([b; 32]);
        let quantity = QuantityCoordinates {
            population: d(1),
            regime: Regime::observed().labelled(d(2)),
            horizon: d(3),
            functional: d(4),
            units: d(5),
        };
        LawDeclaration::new(LawParts {
            declaration: d(seed),
            coordinates: Coordinates::uniform(ColumnCoordinate::new(quantity)),
            provider: d(6),
            source: ProviderSource::Native { mechanism_version: d(7) },
            reading: Reading::Observational,
            subject: Subject::Outcome,
            basis: Basis::Predictive,
            evidence: LawEvidence::declared(vec![d(9)]),
        })
        .expect("an observational declaration")
    }

    fn base_law(data: &[f64], n: usize) -> ResultLaw {
        ResultLaw::Draws(
            DrawsLaw::new(data.to_vec(), n, None, AlignmentKey::DeclaredBlock(digest()))
                .expect("draws"),
        )
    }

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(1)
    }

    fn names(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    fn digest() -> SemanticDigest {
        SemanticDigest::from_bytes([3; 32])
    }

    fn close(a: f64, b: f64, tolerance: f64) {
        assert!((a - b).abs() <= tolerance, "{a} differs from {b} by more than {tolerance}");
    }

    fn total_of_two() -> SummingStructure {
        let total = AggregateOperator::from_rows(
            2,
            vec![RowSpec::new("total", RowKind::Flow, vec![(0, 1.0), (1, 1.0)])],
        )
        .expect("total");
        SummingStructure::from_aggregates(&total, &names(&["b1", "b2"])).expect("structure")
    }

    fn run(
        structure: &SummingStructure,
        data: &[f64],
        base_names: &[String],
        covariance: &ErrorCovariance,
    ) -> Result<ReconciledDraws, ReconcileError> {
        let n = base_names.len();
        let law = base_law(data, n);
        reconcile(structure, &law, &declaration(1), base_names, covariance, &ctx())
    }

    #[test]
    fn structure_keeps_bottom_names_bound_to_matrix_columns() {
        let rows = names(&["total", "a", "b"]);
        let bottoms = names(&["a", "b"]);
        let matrix = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let original = SummingStructure::from_matrix(&rows, &bottoms, &matrix).unwrap();
        let reversed_names = names(&["b", "a"]);
        let reversed_matrix = [1.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let together =
            SummingStructure::from_matrix(&rows, &reversed_names, &reversed_matrix).unwrap();
        let reassigned = SummingStructure::from_matrix(&rows, &reversed_names, &matrix).unwrap();
        assert_ne!(original.identity(), together.identity());
        assert_ne!(original.identity(), reassigned.identity());
        assert_ne!(together.identity(), reassigned.identity());
        assert_eq!(original.bottom_names(), bottoms);
        assert_eq!(together.bottom_names(), reversed_names);
        let data = [10.0, 3.0, 4.0];
        let a = run(&original, &data, &rows, &ErrorCovariance::Identity).unwrap();
        let b = run(&together, &data, &rows, &ErrorCovariance::Identity).unwrap();
        for (x, y) in a.all_levels().iter().zip(b.all_levels()) {
            close(*x, *y, 1e-12);
        }
        for (x, y) in a.bottom().iter().zip(b.bottom().iter().rev()) {
            close(*x, *y, 1e-12);
        }
        for (x, expected) in a.all_levels().iter().zip([9.0, 4.0, 5.0]) {
            close(*x, expected, 1e-12);
        }
        assert!(SummingStructure::from_matrix(&rows, &bottoms, &[1.0]).is_err());
        let invalid = names(&["total", "a", "missing"]);
        assert!(matches!(
            run(&original, &data, &invalid, &ErrorCovariance::Identity),
            Err(ReconcileError::MissingSeries { .. })
        ));
    }

    #[test]
    fn declared_error_variances_follow_structure_rows_not_forecast_columns() {
        let structure = total_of_two();
        let rows = names(&["total", "b1", "b2"]);
        let covariance = ErrorCovariance::VarianceScaling(vec![1.0, 2.0, 3.0]);
        let a = run(&structure, &[10.0, 3.0, 4.0], &rows, &covariance).unwrap();
        let reordered =
            run(&structure, &[4.0, 10.0, 3.0], &names(&["b2", "total", "b1"]), &covariance)
                .unwrap();
        // Correction of gap 10 - 3 - 4 = 3 is proportional to the error
        // variances (1,2,3); total loses 0.5 and bottoms gain 1 and 1.5.
        for (got, expected) in a.all_levels().iter().zip([9.5, 4.0, 5.5]) {
            close(*got, expected, 1e-12);
        }
        for (got, expected) in reordered.all_levels().iter().zip([9.5, 4.0, 5.5]) {
            close(*got, expected, 1e-12);
        }
        let reassigned = run(
            &structure,
            &[10.0, 3.0, 4.0],
            &rows,
            &ErrorCovariance::VarianceScaling(vec![1.0, 3.0, 2.0]),
        )
        .unwrap();
        for (got, expected) in reassigned.all_levels().iter().zip([9.5, 4.5, 5.0]) {
            close(*got, expected, 1e-12);
        }
        assert_ne!(a.law_identity(), reassigned.law_identity());
        assert!(matches!(
            run(
                &structure,
                &[10.0, 3.0, 4.0],
                &rows,
                &ErrorCovariance::VarianceScaling(vec![1.0, 2.0])
            ),
            Err(ReconcileError::Shape(_))
        ));
        assert!(matches!(
            run(
                &structure,
                &[10.0, 3.0, 4.0],
                &rows,
                &ErrorCovariance::VarianceScaling(vec![1.0, 0.0, 3.0])
            ),
            Err(ReconcileError::InvalidVariance { .. })
        ));
    }

    #[test]
    fn small_totals_match_generic_unit_variance_projection_bits() {
        for m in 1..=9 {
            let names: Vec<_> = (0..m).map(|i| format!("b{i}")).collect();
            let op = AggregateOperator::from_rows(
                m,
                vec![crate::aggregate::RowSpec::new(
                    "total",
                    crate::aggregate::RowKind::Flow,
                    (0..m).map(|i| (i, 1.0)).collect(),
                )],
            )
            .unwrap();
            let structure = SummingStructure::from_aggregates(&op, &names).unwrap();
            let values: Vec<_> = (0..(m + 1) * 129)
                .map(|i| match i % 5 {
                    0 => -0.0,
                    1 => 1e-100,
                    2 => -1e9,
                    _ => (i as f64).sin(),
                })
                .collect();
            let law = base_law(&values, m + 1);
            let run = |cov| {
                reconcile(&structure, &law, &declaration(1), structure.row_names(), &cov, &ctx())
                    .unwrap()
            };
            let fast = run(ErrorCovariance::Identity);
            let generic = run(ErrorCovariance::VarianceScaling(vec![1.0; m + 1]));
            for (a, b) in
                [(fast.all_levels(), generic.all_levels()), (fast.bottom(), generic.bottom())]
            {
                assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
            }
            assert_eq!(fast.coherence(), generic.coherence());
        }
    }

    #[test]
    fn identity_tail_checks_mismatches_with_the_original_tolerance() {
        let structure = total_of_two();
        let verify =
            |x| check_coherence(&structure, &[3.0, x, 2.0], &[1.0, 2.0], 1, 0.0, 0.0, &ctx());
        assert_eq!(verify(1.0).unwrap().max_violation().to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            verify(1.0 + f64::EPSILON).unwrap().max_violation().to_bits(),
            f64::EPSILON.to_bits()
        );
        for value in [1.01, f64::INFINITY, f64::NAN] {
            assert!(
                matches!(verify(value), Err(ReconcileError::Incoherent {draw:0,row,..}) if row=="b1")
            );
        }
    }

    // Catches a wrong projection: S = [[1,1],[1,0],[0,1]] with W = I projects orthogonally
    // onto col(S) = {total = b1 + b2}. The unit normal of that plane is (1, -1, -1) / sqrt 3
    // and the incoherence of (10, 3, 4) is 10 - 7 = 3, so the point moves by 3 / 3 = 1 along
    // (-1, 1, 1): (9, 4, 5). The incoherence is split equally in absolute value, total -1 and
    // each bottom +1. (Solving S'S b = S'y: [[2,1],[1,2]] b = (13, 14) gives b = (4, 5).)
    #[test]
    fn ordinary_least_squares_splits_the_incoherence_equally() {
        let structure = total_of_two();
        let result = run(
            &structure,
            &[10.0, 3.0, 4.0],
            &names(&["total", "b1", "b2"]),
            &ErrorCovariance::Identity,
        )
        .expect("reconciles");
        for (got, want) in result.all_levels().iter().zip([9.0, 4.0, 5.0]) {
            close(*got, want, 1e-13);
        }
        close(result.bottom()[0], 4.0, 1e-13);
        close(result.bottom()[1], 5.0, 1e-13);
        assert_eq!(*result.estimator(), ErrorEstimator::Identity);
        assert_eq!(result.lambda(), None);
    }

    // Catches a projection that moves coherent draws: both draws already satisfy
    // total = b1 + b2.
    #[test]
    fn coherent_draws_are_returned_unchanged() {
        let structure = total_of_two();
        let data = [7.0, 3.0, 4.0, 12.5, 5.25, 7.25];
        let result =
            run(&structure, &data, &names(&["total", "b1", "b2"]), &ErrorCovariance::Identity)
                .expect("reconciles");
        for (got, want) in result.all_levels().iter().zip(data) {
            close(*got, want, 1e-12);
        }
    }

    // Catches an incoherent output: draws with different incoherence are each coherent after
    // the same map, and the check passed.
    #[test]
    fn every_reconciled_draw_is_exactly_coherent() {
        let structure = total_of_two();
        let data = [10.0, 3.0, 4.0, -2.0, 1.5, 0.25, 0.0, 9.0, -9.5, 100.0, 0.001, 0.002];
        let result =
            run(&structure, &data, &names(&["total", "b1", "b2"]), &ErrorCovariance::Identity)
                .expect("reconciles");
        for d in 0..4 {
            let row = &result.all_levels()[d * 3..(d + 1) * 3];
            close(row[0], row[1] + row[2], 1e-12);
        }
        assert!(result.coherence().max_tolerance_ratio() <= 1.0);
    }

    // Catches a wrong map G. For S = [[1,1],[1,0],[0,1]] and W = I,
    // G = (S'S)^-1 S' = 1/3 [[1, 2, -1], [1, -1, 2]] (S'S = [[2,1],[1,2]] has inverse
    // 1/3 [[2,-1],[-1,2]]), and G S = I: G (1,1,0)' = (1, 0)' and G (1,0,1)' = (0, 1)'.
    // Raising entry (0, 1) of G from 2/3 to 0.7 gives G (1,1,0)' = (1 + 1/30, 0)', a deviation
    // of 1/30 far above any rounding tolerance.
    #[test]
    fn the_projection_check_accepts_the_true_map_and_catches_a_perturbed_one() {
        let structure = total_of_two();
        let apply = |g: [[f64; 3]; 2], source: &[f64], out: &mut [f64]| {
            for (row, slot) in g.iter().zip(out.iter_mut()) {
                *slot = row.iter().zip(source).map(|(a, b)| a * b).sum();
            }
            Ok(())
        };
        let exact = [[1.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0], [1.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0]];
        let tolerance = 16.0 * 5.0 * f64::EPSILON * 9.0;
        let residual =
            check_projection(&structure, tolerance, &ctx(), &mut |s, o| apply(exact, s, o))
                .expect("true map");
        assert!(residual <= tolerance);
        let mut wrong = exact;
        wrong[0][1] = 0.7;
        let error = check_projection(&structure, tolerance, &ctx(), &mut |s, o| apply(wrong, s, o))
            .expect_err("perturbed map");
        match error {
            ReconcileError::NotAProjection { series, residual, .. } => {
                assert_eq!(series, "b1");
                close(residual, 1.0 / 30.0, 1e-14);
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    // Catches a projection residual that is not reported or exceeds its tolerance on a real
    // run with a non-trivial weighting.
    #[test]
    fn a_reconciliation_reports_the_projection_residual_within_its_tolerance() {
        let structure = total_of_two();
        let result = run(
            &structure,
            &[10.0, 3.0, 4.0],
            &names(&["total", "b1", "b2"]),
            &ErrorCovariance::VarianceScaling(vec![0.01, 1.0, 1.0]),
        )
        .expect("reconciles");
        let check = result.coherence();
        assert!(check.projection_residual() <= check.projection_tolerance());
        assert!(check.projection_tolerance() < 1e-9);
    }

    // Catches a diagonal that is ignored. W = diag(0.01, 1, 1) gives S'W^-1 S =
    // [[101, 100], [100, 101]] (det 201) and S'W^-1 y = (1003, 1004) for y = (10, 3, 4), so
    // b1 = (101 * 1003 - 100 * 1004) / 201 = 301/67, b2 = 368/67 and the total
    // 669/67 = 9.985...: the trusted total barely moves and the bottoms absorb the gap.
    #[test]
    fn a_trusted_total_leaves_the_bottoms_to_absorb_the_incoherence() {
        let structure = total_of_two();
        let result = run(
            &structure,
            &[10.0, 3.0, 4.0],
            &names(&["total", "b1", "b2"]),
            &ErrorCovariance::VarianceScaling(vec![0.01, 1.0, 1.0]),
        )
        .expect("reconciles");
        close(result.all_levels()[0], 669.0 / 67.0, 1e-12);
        close(result.all_levels()[1], 301.0 / 67.0, 1e-12);
        close(result.all_levels()[2], 368.0 / 67.0, 1e-12);
        assert_eq!(*result.estimator(), ErrorEstimator::VarianceScaling);
    }

    // Catches base columns matched by position: the columns arrive in another order than
    // the structure's rows and the answer must not change.
    #[test]
    fn base_columns_are_matched_by_name() {
        let structure = total_of_two();
        let result = run(
            &structure,
            &[4.0, 10.0, 3.0],
            &names(&["b2", "total", "b1"]),
            &ErrorCovariance::Identity,
        )
        .expect("reconciles");
        for (got, want) in result.all_levels().iter().zip([9.0, 4.0, 5.0]) {
            close(*got, want, 1e-13);
        }
        let missing = run(
            &structure,
            &[4.0, 10.0, 3.0],
            &names(&["b2", "total", "other"]),
            &ErrorCovariance::Identity,
        )
        .expect_err("series missing");
        assert!(matches!(missing, ReconcileError::MissingSeries { .. }));
    }

    // Catches wrong intensity or covariance arithmetic. Two series with errors
    // a = b = (1, 1, 1, -3): mean 0, variance 12/3 = 4, correlation exactly 1. The
    // standardised products are a^2 / 4 = (1/4, 1/4, 1/4, 9/4), mean 3/4, squared deviations
    // sum 3 * (1/2)^2 + (3/2)^2 = 3, so Var^(r) = 4 / 27 * 3 = 4/9 and lambda = 4/9 (r^2 = 1).
    // W has variance 4 on the diagonal and (1 - 4/9) * 1 * 2 * 2 = 20/9 off it.
    #[test]
    fn the_shrinkage_intensity_and_covariance_match_a_hand_sample() {
        let sample =
            ErrorSample::new(names(&["a", "b"]), vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -3.0, -3.0], 4)
                .expect("sample");
        let estimate =
            shrinkage_error_covariance(&sample, &names(&["a", "b"]), &ctx()).expect("estimate");
        close(estimate.lambda(), 4.0 / 9.0, 1e-13);
        close(estimate.raw_lambda(), 4.0 / 9.0, 1e-13);
        close(estimate.matrix()[0], 4.0, 1e-13);
        close(estimate.matrix()[3], 4.0, 1e-13);
        close(estimate.matrix()[1], 20.0 / 9.0, 1e-13);
        close(estimate.matrix()[2], 20.0 / 9.0, 1e-13);
    }

    // Catches a missing upper clip. a = (1, 1, -1, -1), b = (2, -1, -2, 1): the products are
    // u = (2, -1, 2, -1) and for two series
    // lambda = R / (R - 1) * (sum u^2 - (sum u)^2 / R) / (sum u)^2 = 4/3 * (10 - 1) / 4 = 3,
    // clipped to 1, so W is the diagonal of the variances 4/3 and 10/3.
    #[test]
    fn an_intensity_above_one_is_clipped_to_one() {
        let sample = ErrorSample::new(
            names(&["a", "b"]),
            vec![1.0, 2.0, 1.0, -1.0, -1.0, -2.0, -1.0, 1.0],
            4,
        )
        .expect("sample");
        let estimate =
            shrinkage_error_covariance(&sample, &names(&["a", "b"]), &ctx()).expect("estimate");
        close(estimate.raw_lambda(), 3.0, 1e-12);
        close(estimate.lambda(), 1.0, 0.0);
        close(estimate.matrix()[0], 4.0 / 3.0, 1e-13);
        close(estimate.matrix()[3], 10.0 / 3.0, 1e-13);
        close(estimate.matrix()[1], 0.0, 1e-15);
    }

    // Catches a lower bound that is missing: perfectly stable products (a = b) give no
    // variance in the correlation estimate, so the intensity is 0 (to rounding) and W is the
    // sample covariance.
    #[test]
    fn a_perfectly_stable_correlation_gives_no_shrinkage() {
        let sample = ErrorSample::new(
            names(&["a", "b"]),
            vec![1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0],
            4,
        )
        .expect("sample");
        let estimate =
            shrinkage_error_covariance(&sample, &names(&["a", "b"]), &ctx()).expect("estimate");
        assert!(estimate.lambda() >= 0.0 && estimate.lambda() < 1e-12);
        close(estimate.matrix()[1], 4.0 / 3.0, 1e-11);
    }

    // Catches a wrong convention for uncorrelated errors: three columns with zero in-sample
    // correlation and equal variance 4/3 give lambda = 1 and W = (4/3) I, and a scalar W
    // leaves the orthogonal projection (9, 4, 5) unchanged. The estimator and intensity are
    // recorded.
    #[test]
    fn uncorrelated_errors_shrink_fully_and_the_estimator_is_recorded() {
        let sample = ErrorSample::new(
            names(&["b2", "total", "b1"]),
            vec![
                1.0, 1.0, 1.0, //
                1.0, -1.0, -1.0, //
                -1.0, 1.0, -1.0, //
                -1.0, -1.0, 1.0,
            ],
            4,
        )
        .expect("sample");
        let estimate = shrinkage_error_covariance(&sample, &names(&["total", "b1", "b2"]), &ctx())
            .expect("estimate");
        close(estimate.lambda(), 1.0, 0.0);
        close(estimate.matrix()[0], 4.0 / 3.0, 1e-13);
        let structure = total_of_two();
        let result = run(
            &structure,
            &[10.0, 3.0, 4.0],
            &names(&["total", "b1", "b2"]),
            &ErrorCovariance::Shrinkage(sample),
        )
        .expect("reconciles");
        for (got, want) in result.all_levels().iter().zip([9.0, 4.0, 5.0]) {
            close(*got, want, 1e-12);
        }
        assert_eq!(result.lambda(), Some(1.0));
        assert!(matches!(result.estimator(), ErrorEstimator::Shrinkage { n_error_rows: 4, .. }));
        let check = result.coherence();
        assert!(check.projection_residual() <= check.projection_tolerance());
    }

    // Catches a silent default for a constant series.
    #[test]
    fn a_zero_variance_series_is_refused_by_name() {
        let sample = ErrorSample::new(names(&["a", "b"]), vec![1.0, 5.0, 2.0, 5.0, 3.0, 5.0], 3)
            .expect("sample");
        let error = shrinkage_error_covariance(&sample, &names(&["a", "b"]), &ctx())
            .expect_err("constant series");
        assert_eq!(error, ReconcileError::ZeroVarianceSeries { series: "b".into() });
    }

    // Catches an unchecked rank: S with proportional columns has S'S = [[14, 14], [14, 14]],
    // whose second pivot vanishes, naming the second bottom series.
    #[test]
    fn a_rank_deficient_structure_is_refused() {
        let structure = SummingStructure::from_matrix(
            &names(&["r1", "r2", "r3"]),
            &names(&["x", "y"]),
            &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
        )
        .expect("structure");
        let error = run(
            &structure,
            &[1.0, 2.0, 3.0],
            &names(&["r1", "r2", "r3"]),
            &ErrorCovariance::Identity,
        )
        .expect_err("rank deficient");
        assert_eq!(error, ReconcileError::RankDeficient { series: "y".into() });
    }

    // Catches an unobservable window used as an aggregate.
    #[test]
    fn an_incomplete_aggregate_row_is_refused_by_name() {
        let operator = AggregateOperator::from_windows(
            "q",
            RowKind::Flow,
            WindowSpec::new(3, 3, 0).expect("window"),
            4,
            EdgePolicy::AllowIncompleteTrailing,
        )
        .expect("operator");
        let error = SummingStructure::from_aggregates(&operator, &names(&["m0", "m1", "m2", "m3"]))
            .expect_err("incomplete row");
        assert_eq!(error, ReconcileError::IncompleteRow { row: "q[1]".into() });
    }

    // Catches pairing across unaligned rows: draws that pair with nothing are refused.
    #[test]
    fn unaligned_draws_are_refused() {
        let law = ResultLaw::Draws(
            DrawsLaw::new(vec![10.0, 3.0, 4.0], 3, None, AlignmentKey::Unaligned).expect("draws"),
        );
        let error = reconcile(
            &total_of_two(),
            &law,
            &declaration(1),
            &names(&["total", "b1", "b2"]),
            &ErrorCovariance::Identity,
            &ctx(),
        )
        .expect_err("unaligned");
        assert_eq!(error, ReconcileError::Draws(DrawLawError::NotAligned));
    }

    // Catches a moment or Gaussian law being reconciled as if it were retained draws.
    #[test]
    fn a_base_law_that_is_not_draws_is_refused() {
        let gaussian = ResultLaw::Gaussian(
            GaussianLaw::new(
                vec![10.0, 3.0, 4.0],
                &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                NormalityBasis::DeclaredModelLaw,
            )
            .expect("gaussian"),
        );
        let error = reconcile(
            &total_of_two(),
            &gaussian,
            &declaration(1),
            &names(&["total", "b1", "b2"]),
            &ErrorCovariance::Identity,
            &ctx(),
        )
        .expect_err("not draws");
        assert_eq!(error, ReconcileError::NotDraws { form: LawForm::Gaussian });
    }

    // Catches a result that loses the weights or the key of the base draws: the map acts on
    // each draw alone, so both are the base's. Weights (1, 3) carry through unchanged and the
    // reconciled rows are (9, 4, 5) twice (each of the two base draws is the same point).
    #[test]
    fn weights_and_the_alignment_key_of_the_base_draws_are_kept() {
        let draws = DrawsLaw::new(
            vec![10.0, 3.0, 4.0, 10.0, 3.0, 4.0],
            3,
            Some(vec![1.0, 3.0]),
            AlignmentKey::DeclaredBlock(digest()),
        )
        .expect("draws");
        let result = reconcile(
            &total_of_two(),
            &ResultLaw::Draws(draws.clone()),
            &declaration(1),
            &names(&["total", "b1", "b2"]),
            &ErrorCovariance::Identity,
            &ctx(),
        )
        .expect("reconciles");
        assert_eq!(result.draws().alignment(), draws.alignment());
        assert_eq!(result.bottom_draws().alignment(), draws.alignment());
        assert_eq!(result.draws().weights(), draws.weights());
        assert_eq!(result.bottom_draws().weights(), draws.weights());
        assert_eq!(result.n_draws(), 2);
        for (got, want) in result.all_levels().iter().zip([9.0, 4.0, 5.0, 9.0, 4.0, 5.0]) {
            close(*got, want, 1e-13);
        }
        for (got, want) in result.bottom().iter().zip([4.0, 5.0, 4.0, 5.0]) {
            close(*got, want, 1e-13);
        }
    }

    // Catches a temporal structure that is not the declared one. Quarterly flows over six
    // months: each quarter is the block (q, m1, m2, m3) with normal (1, -1, -1, -1) and the
    // orthogonal projection removes (n . y / |n|^2) n. Quarter 0: y = (6, 1, 1, 1), n . y = 3,
    // |n|^2 = 4, so the point moves by 3/4 and becomes (5.25, 1.75, 1.75, 1.75). Quarter 1:
    // y = (6, 2, 2, 2) is already coherent and is unchanged.
    #[test]
    fn a_quarterly_flow_over_monthly_bottoms_reconciles_a_hand_case() {
        let quarters = AggregateOperator::from_windows(
            "q",
            RowKind::Flow,
            WindowSpec::new(3, 3, 0).expect("window"),
            6,
            EdgePolicy::RequireComplete,
        )
        .expect("quarters");
        let months = names(&["m0", "m1", "m2", "m3", "m4", "m5"]);
        let structure = SummingStructure::from_aggregates(&quarters, &months).expect("structure");
        assert_eq!(structure.n_rows(), 8);
        let result = run(
            &structure,
            &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 6.0, 6.0],
            &names(&["m0", "m1", "m2", "m3", "m4", "m5", "q[0]", "q[1]"]),
            &ErrorCovariance::Identity,
        )
        .expect("reconciles");
        let expected = [5.25, 6.0, 1.75, 1.75, 1.75, 2.0, 2.0, 2.0];
        assert_eq!(result.row_names()[0], "q[0]");
        for (got, want) in result.all_levels().iter().zip(expected) {
            close(*got, want, 1e-12);
        }
    }

    // Catches a law identity that does not move with the lineage: the base declaration, the
    // covariance choice and the structure each change it, and it records the base identity.
    #[test]
    fn the_reconciled_law_identity_covers_the_base_the_structure_and_the_covariance() {
        let structure = total_of_two();
        let base = names(&["total", "b1", "b2"]);
        let law = base_law(&[10.0, 3.0, 4.0], 3);
        let go = |structure: &SummingStructure, seed: u8, covariance: &ErrorCovariance| {
            reconcile(structure, &law, &declaration(seed), &base, covariance, &ctx())
                .expect("reconciles")
        };
        let a = go(&structure, 1, &ErrorCovariance::Identity);
        let b = go(&structure, 2, &ErrorCovariance::Identity);
        let c = go(&structure, 1, &ErrorCovariance::VarianceScaling(vec![1.0, 1.0, 1.0]));
        assert_ne!(a.law_identity(), b.law_identity());
        assert_ne!(a.law_identity(), c.law_identity());
        assert_eq!(a.law_identity(), go(&structure, 1, &ErrorCovariance::Identity).law_identity());
        // The base identity is the one the base law has under its own declaration.
        assert_eq!(a.base_identity(), law.law_identity(&declaration(1)));
        assert_ne!(a.base_identity(), b.base_identity());
        // The reconciled law is a law of its own.
        assert_ne!(a.law_identity(), a.base_identity());
        assert_ne!(*a.declaration(), declaration(1));
        // Another structure over the same series changes it too.
        let other = SummingStructure::from_matrix(
            &base,
            &names(&["b1", "b2"]),
            &[1.0, 2.0, 1.0, 0.0, 0.0, 1.0],
        )
        .expect("structure");
        let d = go(&other, 1, &ErrorCovariance::Identity);
        assert_ne!(a.law_identity(), d.law_identity());
    }

    #[test]
    fn a_premise_on_the_base_declaration_is_on_the_reconciled_law() {
        let premise = ObligationRef::new(digest(), "positivity");
        let base_declaration = declaration(1).with_obligation(premise.clone());
        let result = reconcile(
            &total_of_two(),
            &base_law(&[10.0, 3.0, 4.0], 3),
            &base_declaration,
            &names(&["total", "b1", "b2"]),
            &ErrorCovariance::Identity,
            &ctx(),
        )
        .expect("reconciles");
        assert!(result.declaration().obligations().contains(&premise));
        assert!(
            result
                .declaration()
                .obligations()
                .iter()
                .any(|obligation| obligation.kind() == "unbiased_base_forecasts")
        );
    }
}
