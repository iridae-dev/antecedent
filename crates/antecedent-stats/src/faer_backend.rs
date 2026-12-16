//! `faer` dense backend — column-pivoted QR least squares.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::qr::col_pivoting::factor::{
    qr_in_place, qr_in_place_scratch, recommended_block_size,
};
use faer::linalg::qr::col_pivoting::solve::{
    solve_lstsq_in_place_scratch, solve_lstsq_in_place_with_conj,
};
use faer::linalg::svd::{ComputeSvdVectors, SvdError, svd, svd_scratch};
use faer::reborrow::{Reborrow, ReborrowMut};
use faer::{Conj, Mat, MatMut, MatRef, Spec};

use crate::error::StatsError;
use antecedent_core::execution::AdmissionLease;

use crate::faer_scope::{FaerScope, FaerScopeError};
use crate::layout_rules::{LayoutOp, LayoutRefusal, LayoutRequest, StorageLayout, select_layout};
use crate::linalg::{DenseLinearAlgebra, FitDiagnostics, LeastSquaresFit, LeastSquaresWorkspace};

mod resampling;
pub use resampling::{ResampledLeastSquares, ResampledLeastSquaresWorkspace};

/// Design copies and scratch the dense solver paths performed on this thread.
///
/// Counted where the work happens: a gather is the one pass that writes the equilibrated
/// `nrows × ncols` factor from the caller's column-major design, a scratch allocation is a
/// `faer` buffer that was actually created (a buffer that already fits is reused and not
/// counted), and an in-place view is a factorization that read the caller's design without
/// copying it. Read it through [`observe_solver_traffic`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SolverTraffic {
    /// Passes that copied a whole design.
    pub design_gathers: u64,
    /// Design cells those passes wrote.
    pub gathered_cells: u64,
    /// `faer` scratch buffers created.
    pub scratch_allocations: u64,
    /// Bytes of every scratch buffer created.
    pub scratch_bytes_allocated: u64,
    /// Largest single scratch buffer created while observing.
    pub largest_scratch_bytes: u64,
    /// Factorizations that read the caller's design in place.
    pub in_place_views: u64,
}

thread_local! {
    static TRAFFIC: Cell<SolverTraffic> = const {
        Cell::new(SolverTraffic {
            design_gathers: 0,
            gathered_cells: 0,
            scratch_allocations: 0,
            scratch_bytes_allocated: 0,
            largest_scratch_bytes: 0,
            in_place_views: 0,
        })
    };
}

fn record_traffic(update: impl FnOnce(&mut SolverTraffic)) {
    TRAFFIC.with(|cell| {
        let mut traffic = cell.get();
        update(&mut traffic);
        cell.set(traffic);
    });
}

/// Run `work` and report the design gathers, scratch allocations and in-place views the solver
/// paths performed on this thread while it ran.
///
/// This counts what the backend executed, not what a caller declares. Nested observations
/// each see the work inside them.
pub fn observe_solver_traffic<R>(work: impl FnOnce() -> R) -> (R, SolverTraffic) {
    let before = TRAFFIC.with(Cell::get);
    TRAFFIC.with(|cell| cell.set(SolverTraffic { largest_scratch_bytes: 0, ..before }));
    let result = work();
    let after = TRAFFIC.with(Cell::get);
    TRAFFIC.with(|cell| {
        cell.set(SolverTraffic {
            largest_scratch_bytes: before.largest_scratch_bytes.max(after.largest_scratch_bytes),
            ..after
        });
    });
    let observed = SolverTraffic {
        design_gathers: after.design_gathers.saturating_sub(before.design_gathers),
        gathered_cells: after.gathered_cells.saturating_sub(before.gathered_cells),
        scratch_allocations: after.scratch_allocations.saturating_sub(before.scratch_allocations),
        scratch_bytes_allocated: after
            .scratch_bytes_allocated
            .saturating_sub(before.scratch_bytes_allocated),
        largest_scratch_bytes: after.largest_scratch_bytes,
        in_place_views: after.in_place_views.saturating_sub(before.in_place_views),
    };
    (result, observed)
}

/// Size the residual and right-hand-side buffers a fit writes.
///
/// The `faer` paths never read `workspace.scratch`, so it is left alone rather than grown to
/// a second design-sized buffer. A growth counts once, as [`LeastSquaresWorkspace::prepare`]
/// counts it.
fn prepare_workspace(workspace: &mut LeastSquaresWorkspace, nrows: usize, ncols: usize) {
    let mut grew = false;
    if workspace.rhs.len() < ncols {
        workspace.rhs.resize(ncols, 0.0);
        grew = true;
    }
    if workspace.residuals.len() < nrows {
        workspace.residuals.resize(nrows, 0.0);
        grew = true;
    }
    if grew {
        workspace.grow_count = workspace.grow_count.saturating_add(1);
    }
}

#[allow(clippy::too_many_arguments, reason = "use the caller's full solve diagnostics")]
fn full_fit(
    design: &[f64],
    nrows: usize,
    ncols: usize,
    y: &[f64],
    coefficients: Vec<f64>,
    rank: usize,
    rcond: Option<f64>,
    workspace: &mut LeastSquaresWorkspace,
) -> Result<LeastSquaresFit, StatsError> {
    prepare_workspace(workspace, nrows, ncols);
    let rss = write_residuals(design, nrows, ncols, y, &coefficients, &mut workspace.residuals);
    check_residual_rss(rss)?;
    Ok(LeastSquaresFit {
        coefficients,
        residuals: workspace.residuals[..nrows].to_vec(),
        rank,
        rss,
        diagnostics: FitDiagnostics::new(rank, rcond, "faer", workspace.grow_count),
    })
}

#[cfg(antecedent_numerical_integrity)]
#[path = "../../../tools/numerical-integrity/faer_boundary.rs"]
pub(crate) mod numerical_integrity;

/// Default `faer` backend.
#[derive(Clone, Copy, Debug, Default)]
pub struct FaerBackend;

impl DenseLinearAlgebra for FaerBackend {
    fn least_squares(
        &self,
        x_colmajor: &[f64],
        nrows: usize,
        ncols: usize,
        y: &[f64],
        workspace: &mut LeastSquaresWorkspace,
    ) -> Result<LeastSquaresFit, StatsError> {
        antecedent_core::execution_attempt::run_operation(
            antecedent_core::execution_attempt::Operation::LeastSquaresSolve,
            || {
                let (coefficients, rank, rcond) = solve_full_rank(x_colmajor, nrows, ncols, y)?;
                let fit =
                    full_fit(x_colmajor, nrows, ncols, y, coefficients, rank, rcond, workspace)?;
                crate::fit_counts::completed_solve();
                Ok(fit)
            },
        )
    }

    fn shared_least_squares_fit<'a>(
        &'a self,
        design: &'a [f64],
        nrows: usize,
        ncols: usize,
    ) -> crate::linalg::SharedLeastSquaresFit<'a> {
        let mut shared = self.shared_design_least_squares(design, nrows, ncols);
        Box::new(move |y, workspace| {
            antecedent_core::execution_attempt::run_operation(
                antecedent_core::execution_attempt::Operation::LeastSquaresSolve,
                || {
                    let solved = shared.solve(y);
                    // The IV callers interleave separate design sessions. Reuse
                    // each factor without holding its scratch lease across solves.
                    shared.scratch = FactorScratch::new();
                    let (coefficients, rank, rcond) = solved?;
                    let fit =
                        full_fit(design, nrows, ncols, y, coefficients, rank, rcond, workspace)?;
                    crate::fit_counts::completed_solve();
                    Ok(fit)
                },
            )
        })
    }

    fn row_scaled_least_squares(
        &self,
        x_colmajor: &[f64],
        nrows: usize,
        ncols: usize,
        row_scale: &[f64],
        y: &[f64],
        workspace: &mut LeastSquaresWorkspace,
    ) -> Result<LeastSquaresFit, StatsError> {
        antecedent_core::execution_attempt::run_operation(
            antecedent_core::execution_attempt::Operation::LeastSquaresSolve,
            || {
                let (coefficients, rank, rcond) =
                    solve_row_scaled(x_colmajor, nrows, ncols, row_scale, y, workspace)?;
                prepare_workspace(workspace, nrows, ncols);
                let residuals = &mut workspace.residuals[..nrows];
                for row in 0..nrows {
                    let mut predicted = 0.0;
                    let mut max_term = 0.0_f64;
                    for column in 0..ncols {
                        let term = (x_colmajor[column * nrows + row] * row_scale[row])
                            * coefficients[column];
                        predicted += term;
                        max_term = max_term.max(term.abs());
                    }
                    residuals[row] = stable_residual(y[row], predicted, max_term, || {
                        let mut acc = antecedent_kernels::numeric::CompensatedSum::default();
                        for column in 0..ncols {
                            acc.add(
                                (x_colmajor[column * nrows + row] * row_scale[row])
                                    * coefficients[column],
                            );
                        }
                        acc.total()
                    });
                }
                let rss = residuals.iter().map(|residual| residual * residual).sum();
                check_residual_rss(rss)?;
                crate::fit_counts::completed_solve();
                Ok(LeastSquaresFit {
                    coefficients,
                    residuals: workspace.residuals[..nrows].to_vec(),
                    rank,
                    rss,
                    diagnostics: FitDiagnostics::new(rank, rcond, "faer", workspace.grow_count),
                })
            },
        )
    }

    fn row_scaled_coefficients(
        &self,
        x_colmajor: &[f64],
        nrows: usize,
        ncols: usize,
        row_scale: &[f64],
        y: &[f64],
        workspace: &mut LeastSquaresWorkspace,
    ) -> Result<Vec<f64>, StatsError> {
        antecedent_core::execution_attempt::run_operation(
            antecedent_core::execution_attempt::Operation::LeastSquaresSolve,
            || {
                let (coefficients, _, _) =
                    solve_row_scaled(x_colmajor, nrows, ncols, row_scale, y, workspace)?;
                // The residual buffer is still sized so the workspace's growth diagnostics
                // match the full fit; it is just never written or copied out.
                prepare_workspace(workspace, nrows, ncols);
                crate::fit_counts::completed_solve();
                Ok(coefficients)
            },
        )
    }
}

/// Row-scaled equilibrated QR solve. The `n x p` factor is a view of the workspace's scratch, refilled
/// in place on every call of the same shape, so an IRLS loop allocates it once.
fn solve_row_scaled(
    x_colmajor: &[f64],
    nrows: usize,
    ncols: usize,
    row_scale: &[f64],
    y: &[f64],
    workspace: &mut LeastSquaresWorkspace,
) -> Result<(Vec<f64>, usize, Option<f64>), StatsError> {
    checked_design_cells(x_colmajor, nrows, ncols, y)?;
    if row_scale.len() != nrows {
        return Err(StatsError::Shape { message: "row scale length != nrows" });
    }
    if !all_finite(row_scale) {
        return Err(StatsError::Unsupported {
            message: "least squares requires finite row scales",
        });
    }
    if nrows < ncols {
        return Err(StatsError::RankDeficient { rank: nrows, ncols });
    }
    // Column scales of the row-scaled design, without building it.
    let mut scales = vec![0.0; ncols];
    for (column, scale) in scales.iter_mut().enumerate() {
        // As in the unweighted factor, absolute binary64 encodings order
        // magnitudes and place every nonfinite product above finite ones.
        let magnitude = x_colmajor[column * nrows..(column + 1) * nrows]
            .iter()
            .zip(row_scale)
            .map(|(value, weight)| (value * weight).abs().to_bits())
            .max()
            .unwrap_or(0);
        let largest = f64::from_bits(magnitude);
        if !largest.is_finite() {
            return Err(StatsError::Unsupported {
                message: "least squares requires a finite scaled design",
            });
        }
        *scale = if largest == 0.0 { 1.0 } else { largest };
    }
    let scope = serial_scope();
    let mut scratch = FactorScratch::new();
    // The equilibrated factor lives in the workspace's own scratch vector, which keeps its size
    // from one IRLS iteration to the next, so no design-sized matrix is allocated per solve.
    let cells = nrows * ncols;
    if workspace.scratch.len() < cells {
        workspace.scratch.resize(cells, 0.0);
    }
    let buffer = &mut workspace.scratch[..cells];
    for (column, &scale) in scales.iter().enumerate() {
        let start = column * nrows;
        let source = &x_colmajor[start..start + nrows];
        let target = &mut buffer[start..start + nrows];
        for ((entry, &value), &weight) in target.iter_mut().zip(source).zip(row_scale) {
            *entry = (value * weight) / scale;
        }
    }
    let mut qr = MatMut::from_column_major_slice_mut(buffer, nrows, ncols);
    record_traffic(|traffic| {
        traffic.design_gathers = traffic.design_gathers.saturating_add(1);
        traffic.gathered_cells =
            traffic.gathered_cells.saturating_add(u64::try_from(cells).unwrap_or(u64::MAX));
    });
    let (q_coeff, perm_forward, perm_inverse) =
        pivoted_qr_in_place(qr.rb_mut(), scope, &mut scratch)?;
    let (rank, rcond) = rank_and_rcond_of(qr.rb(), nrows);
    if rank < ncols {
        return Err(StatsError::RankDeficient { rank, ncols });
    }
    let coefficients = solve_pivoted(
        qr.rb(),
        q_coeff.as_ref(),
        (&perm_forward, &perm_inverse),
        |row, col| (x_colmajor[col * nrows + row] * row_scale[row]) / scales[col],
        y,
        &scales,
        scope,
        &mut scratch,
    )?;
    Ok((coefficients, rank, rcond))
}

impl FaerBackend {
    /// Fit by pivoted QR and return a row-major square root of the inverse
    /// information. Multiplying it by standard normals gives a unit-noise
    /// coefficient perturbation. Rows are in original coefficient order.
    ///
    /// # Errors
    ///
    /// Invalid input, a rank-deficient design, or unrepresentable fit or factor.
    #[doc(hidden)]
    pub fn least_squares_with_information_root(
        &self,
        design: &[f64],
        nrows: usize,
        ncols: usize,
        y: &[f64],
        workspace: &mut LeastSquaresWorkspace,
    ) -> Result<(LeastSquaresFit, Vec<f64>), StatsError> {
        checked_design_cells(design, nrows, ncols, y)?;
        if nrows < ncols {
            return Err(StatsError::RankDeficient { rank: nrows, ncols });
        }
        let scope = serial_scope();
        let mut scratch = FactorScratch::new();
        let mut scales = Vec::new();
        write_column_scales(design, nrows, ncols, &mut scales);
        let factor = factor_equilibrated(design, nrows, ncols, &scales, scope, &mut scratch)?;
        let (rank, rcond) = factor.rank_and_rcond(nrows);
        if rank < ncols {
            return Err(StatsError::RankDeficient { rank, ncols });
        }
        let coefficients = solve_equilibrated(&factor, design, y, &scales, scope, &mut scratch)?;
        let fit = full_fit(design, nrows, ncols, y, coefficients, rank, rcond, workspace)?;
        let original = factor.information_root(&scales, scope)?;
        crate::fit_counts::completed_solve();
        Ok((fit, original))
    }

    /// Compute inverse information from the equilibrated faer QR factor.
    ///
    /// # Errors
    ///
    /// Invalid or rank-deficient design, or unrepresentable inverse information.
    #[doc(hidden)]
    pub fn least_squares_inverse_information(
        &self,
        design: &[f64],
        nrows: usize,
        ncols: usize,
    ) -> Result<Vec<f64>, StatsError> {
        if ncols == 0 || nrows < ncols {
            return Err(StatsError::RankDeficient { rank: nrows.min(ncols), ncols });
        }
        let cells = nrows
            .checked_mul(ncols)
            .ok_or(StatsError::Shape { message: "design size overflows" })?;
        let design =
            design.get(..cells).ok_or(StatsError::Shape { message: "X buffer too short" })?;
        if design.iter().any(|value| !value.is_finite()) {
            return Err(StatsError::Shape { message: "information design must be finite" });
        }
        let scope = serial_scope();
        let mut scratch = FactorScratch::new();
        let mut scales = Vec::new();
        write_column_scales(design, nrows, ncols, &mut scales);
        let factor = factor_equilibrated(design, nrows, ncols, &scales, scope, &mut scratch)?;
        let (rank, _) = factor.rank_and_rcond(nrows);
        if rank < ncols {
            return Err(StatsError::RankDeficient { rank, ncols });
        }
        let root = factor.information_root(&scales, scope)?;
        let root = MatRef::<f64>::from_row_major_slice(&root, ncols, ncols);
        let mut inverse = vec![0.0; ncols * ncols];
        faer::linalg::matmul::matmul(
            MatMut::from_row_major_slice_mut(&mut inverse, ncols, ncols),
            faer::Accum::Replace,
            root,
            root.transpose(),
            1.0,
            scope.parallelism(),
        );
        #[cfg(antecedent_numerical_integrity)]
        numerical_integrity::product(
            "inverse_information_product",
            root,
            root.transpose(),
            MatRef::from_row_major_slice(&inverse, ncols, ncols),
            false,
        );
        if inverse.iter().any(|value| !value.is_finite()) {
            return Err(StatsError::Backend(
                "least-squares inverse information exceeds the numeric range".into(),
            ));
        }
        Ok(inverse)
    }

    /// Solve full-rank least squares when only the coefficients are consumed.
    ///
    /// Uses the same equilibrated, column-pivoted QR and numerical-rank check as
    /// the full fit, without allocating or evaluating unused residual vectors.
    ///
    /// # Errors
    ///
    /// Shape mismatch, or a rank below the column count. A design with fewer rows than
    /// columns never identifies its coefficients; it is rank deficient, and
    /// [`Self::min_norm_least_squares`] is the explicit way to pick one solution.
    pub fn least_squares_coefficients(
        &self,
        x_colmajor: &[f64],
        nrows: usize,
        ncols: usize,
        y: &[f64],
    ) -> Result<Vec<f64>, StatsError> {
        antecedent_core::execution_attempt::run_operation(
            antecedent_core::execution_attempt::Operation::LeastSquaresSolve,
            || {
                let (coefficients, _, _) = solve_full_rank(x_colmajor, nrows, ncols, y)?;
                crate::fit_counts::completed_solve();
                Ok(coefficients)
            },
        )
    }

    /// Full-rank coefficients and residual sum of squares without a retained residual vector.
    ///
    /// The QR, rank check and residual summation are the same as the full fit.
    /// # Errors
    /// Invalid input shape or numerical rank deficiency, as in the full fit.
    #[doc(hidden)]
    pub fn least_squares_coefficients_and_rss(
        &self,
        x_colmajor: &[f64],
        nrows: usize,
        ncols: usize,
        y: &[f64],
    ) -> Result<(Vec<f64>, f64), StatsError> {
        antecedent_core::execution_attempt::run_operation(
            antecedent_core::execution_attempt::Operation::LeastSquaresSolve,
            || {
                let (coefficients, _, _) = solve_full_rank(x_colmajor, nrows, ncols, y)?;
                let rss = residual_sum_of_squares(x_colmajor, nrows, ncols, y, &coefficients);
                check_residual_rss(rss)?;
                crate::fit_counts::completed_solve();
                Ok((coefficients, rss))
            },
        )
    }

    /// A design that is factored on its first solve and reused for every later outcome.
    ///
    /// Internal to compiled execution and not a supported entry point.
    ///
    /// Each [`SharedDesignLeastSquares::coefficients`] call returns exactly what
    /// [`Self::least_squares_coefficients`] returns for the same design and outcome:
    /// the same equilibrated, column-pivoted QR and numerical-rank check are run once,
    /// and only the right-hand side is replaced.
    #[doc(hidden)]
    #[must_use]
    pub const fn shared_design_least_squares<'a>(
        &self,
        x_colmajor: &'a [f64],
        nrows: usize,
        ncols: usize,
    ) -> SharedDesignLeastSquares<'a> {
        SharedDesignLeastSquares {
            design: x_colmajor,
            nrows,
            ncols,
            factor: None,
            scratch: FactorScratch::new(),
        }
    }

    /// Least squares by column-pivoted QR, falling back to the minimum-norm solution when the
    /// design is rank deficient or has fewer rows than columns.
    ///
    /// One scratch buffer serves the QR, the triangular solve and the fallback SVD, and the
    /// fallback reads the caller's design in place: the only design copy is the equilibrated
    /// factor the QR needs, and it is dropped before the SVD runs. A design with fewer rows
    /// than columns is never gathered at all. Calling [`DenseLinearAlgebra::least_squares`]
    /// and, on its rank refusal, [`Self::min_norm_least_squares`] pays a second scratch buffer.
    /// The fit's diagnostics name the path that produced it (`"faer"` or `"faer-svd"`).
    ///
    /// # Errors
    ///
    /// Shape mismatch, or an SVD that fails to converge.
    pub fn least_squares_or_min_norm(
        &self,
        x_colmajor: &[f64],
        nrows: usize,
        ncols: usize,
        y: &[f64],
        workspace: &mut LeastSquaresWorkspace,
    ) -> Result<LeastSquaresFit, StatsError> {
        antecedent_core::execution_attempt::run_operation(
            antecedent_core::execution_attempt::Operation::LeastSquaresSolve,
            || {
                checked_design_cells(x_colmajor, nrows, ncols, y)?;
                let scope = serial_scope();
                let mut scratch = FactorScratch::new();
                if nrows >= ncols {
                    let mut scales = Vec::new();
                    write_column_scales(x_colmajor, nrows, ncols, &mut scales);
                    let factored = factor_equilibrated(
                        x_colmajor,
                        nrows,
                        ncols,
                        &scales,
                        scope,
                        &mut scratch,
                    )?;
                    let (rank, rcond) = factored.rank_and_rcond(nrows);
                    if rank == ncols {
                        let coefficients = solve_equilibrated(
                            &factored,
                            x_colmajor,
                            y,
                            &scales,
                            scope,
                            &mut scratch,
                        )?;
                        drop(factored);
                        let fit = full_fit(
                            x_colmajor,
                            nrows,
                            ncols,
                            y,
                            coefficients,
                            rank,
                            rcond,
                            workspace,
                        )?;
                        crate::fit_counts::completed_solve();
                        return Ok(fit);
                    }
                }
                let fit = min_norm_on_column_major(
                    x_colmajor,
                    nrows,
                    ncols,
                    y,
                    scope,
                    &mut scratch,
                    workspace.grow_count,
                )?;
                crate::fit_counts::completed_solve();
                Ok(fit)
            },
        )
    }

    /// Full-rank least-squares coefficients with the worker count and scratch both taken from
    /// the caller's budget.
    ///
    /// The worker count is the measured choice for this shape ([`select_layout`]) capped at
    /// `available_workers`. Scratch is sized from `faer`'s own requirement for that choice and
    /// drawn from `scratch`, the caller's lease, before any buffer is allocated: a requirement
    /// the lease cannot hold is refused with nothing gathered and nothing allocated.
    ///
    /// # Errors
    ///
    /// Shape mismatch, a rank below the column count, no workers, or
    /// [`StatsError::ResourceLimit`] when the scratch does not fit the lease.
    pub fn least_squares_coefficients_leased(
        &self,
        x_colmajor: &[f64],
        nrows: usize,
        ncols: usize,
        y: &[f64],
        available_workers: u32,
        scratch: &AdmissionLease,
    ) -> Result<Vec<f64>, StatsError> {
        antecedent_core::execution_attempt::run_operation(
            antecedent_core::execution_attempt::Operation::LeastSquaresSolve,
            || {
                checked_design_cells(x_colmajor, nrows, ncols, y)?;
                if nrows < ncols {
                    return Err(StatsError::RankDeficient { rank: nrows, ncols });
                }
                let budget = scratch.remainder().bytes();
                let choice = select_layout(&LayoutRequest {
                    op: LayoutOp::ColumnPivotedQr,
                    storage: StorageLayout::Dense,
                    rows: nrows,
                    cols: ncols,
                    available_workers,
                    scratch_budget_bytes: budget,
                })
                .map_err(|refusal| match refusal {
                    LayoutRefusal::ScratchOverBudget { required_bytes, budget_bytes } => {
                        StatsError::ResourceLimit {
                            message: "column-pivoted QR scratch",
                            required_bytes,
                            limit_bytes: budget_bytes,
                        }
                    }
                    LayoutRefusal::NoWorkers => {
                        StatsError::Shape { message: "least squares needs at least one worker" }
                    }
                    _ => StatsError::Shape { message: "least squares needs a non-empty design" },
                })?;
                let scope = FaerScope::try_new(choice.workers).map_err(backend_error)?;
                let held = scratch
                    .acquire_child(0, budget)
                    .map_err(|error| StatsError::Backend(error.to_string()))?;
                let mut factor_scratch = FactorScratch::under(held);
                let (coefficients, _, _) =
                    solve_full_rank_in(x_colmajor, nrows, ncols, y, scope, &mut factor_scratch)?;
                crate::fit_counts::completed_solve();
                Ok(coefficients)
            },
        )
    }

    /// Minimum-norm least squares `β = X⁺ y` through a thin SVD, for designs that may be rank
    /// deficient.
    ///
    /// Singular values at or below `max(nrows, ncols) · ε · σ_max` are treated as zero. When
    /// the columns are collinear the coefficients are not identified individually; this picks
    /// the solution of smallest Euclidean norm, whose fitted values and residuals are the
    /// orthogonal projection of `y` on the column space, the same as any least-squares solution.
    /// Prefer [`DenseLinearAlgebra::least_squares`] when the design is full rank.
    ///
    /// # Errors
    ///
    /// Shape mismatch, or an SVD that fails to converge.
    pub fn min_norm_least_squares(
        &self,
        x_colmajor: &[f64],
        nrows: usize,
        ncols: usize,
        y: &[f64],
    ) -> Result<LeastSquaresFit, StatsError> {
        if y.len() != nrows {
            return Err(StatsError::Shape { message: "y length != nrows" });
        }
        let Some(cells) = nrows.checked_mul(ncols) else {
            return Err(StatsError::Shape { message: "X buffer too short" });
        };
        if x_colmajor.len() < cells {
            return Err(StatsError::Shape { message: "X buffer too short" });
        }
        let mut scratch = FactorScratch::new();
        min_norm_on_column_major(x_colmajor, nrows, ncols, y, serial_scope(), &mut scratch, 0)
    }
}

/// Shared factorization, rank decision and solve for both output contracts.
///
/// A short, wide design cannot identify its coefficients, so it is refused as rank
/// deficient with the rank its rows allow; [`StatsError::Shape`] is reserved for a buffer
/// that does not match `nrows` and `ncols`. Callers that want the minimum-norm selection
/// ask for it through [`FaerBackend::min_norm_least_squares`].
fn solve_full_rank(
    x: &[f64],
    nrows: usize,
    ncols: usize,
    y: &[f64],
) -> Result<(Vec<f64>, usize, Option<f64>), StatsError> {
    let mut scratch = FactorScratch::new();
    solve_full_rank_in(x, nrows, ncols, y, serial_scope(), &mut scratch)
}

/// [`solve_full_rank`] under the caller's scope and scratch.
fn solve_full_rank_in(
    x: &[f64],
    nrows: usize,
    ncols: usize,
    y: &[f64],
    scope: FaerScope,
    scratch: &mut FactorScratch,
) -> Result<(Vec<f64>, usize, Option<f64>), StatsError> {
    if nrows < ncols {
        checked_design_cells(x, nrows, ncols, y)?;
        return Err(StatsError::RankDeficient { rank: nrows, ncols });
    }
    checked_design_shape(x, nrows, ncols, y)?;
    let mut scales = Vec::with_capacity(ncols);
    let mut finite = true;
    for column in 0..ncols {
        // Absolute binary64 bit patterns sort by magnitude. Both infinities
        // and every NaN sort above all finite magnitudes, so this one maximum
        // also checks the entire column, including non-pivot rows.
        let magnitude = x[column * nrows..(column + 1) * nrows]
            .iter()
            .map(|value| value.abs().to_bits())
            .max()
            .unwrap_or(0);
        let scale = f64::from_bits(magnitude);
        finite &= scale.is_finite();
        scales.push(if scale == 0.0 { 1.0 } else { scale });
    }
    if !finite || !all_finite(y) {
        return Err(StatsError::Unsupported {
            message: "least squares requires finite design and outcome values",
        });
    }
    let factored = factor_equilibrated(x, nrows, ncols, &scales, scope, scratch)?;
    let (rank, rcond) = factored.rank_and_rcond(nrows);
    if rank < ncols {
        return Err(StatsError::RankDeficient { rank, ncols });
    }
    let coefficients = solve_equilibrated(&factored, x, y, &scales, scope, scratch)?;
    Ok((coefficients, rank, rcond))
}

/// Full-rank least squares over one design and many outcomes.
///
/// Internal to compiled execution and not a supported entry point.
///
/// Built by [`FaerBackend::shared_design_least_squares`]. The first successful solve keeps
/// the design's column scales and equilibrated QR; a solve that fails keeps nothing, so the
/// next one starts again from the design exactly as a fresh solve would.
#[doc(hidden)]
pub struct SharedDesignLeastSquares<'a> {
    design: &'a [f64],
    nrows: usize,
    ncols: usize,
    factor: Option<(Vec<f64>, ScopedQr)>,
    scratch: FactorScratch,
}

impl SharedDesignLeastSquares<'_> {
    /// Coefficients for `y`, identical to [`FaerBackend::least_squares_coefficients`] on the
    /// same design and outcome.
    ///
    /// Internal to compiled execution and not a supported entry point.
    ///
    /// # Errors
    ///
    /// Shape mismatch, non-finite design or outcome values, or a rank below the column count.
    #[doc(hidden)]
    pub fn coefficients(&mut self, y: &[f64]) -> Result<Vec<f64>, StatsError> {
        antecedent_core::execution_attempt::run_operation(
            antecedent_core::execution_attempt::Operation::LeastSquaresSolve,
            || {
                let (coefficients, _, _) = self.solve(y)?;
                crate::fit_counts::completed_solve();
                Ok(coefficients)
            },
        )
    }

    fn solve(&mut self, y: &[f64]) -> Result<(Vec<f64>, usize, Option<f64>), StatsError> {
        let scope = serial_scope();
        let (nrows, ncols) = (self.nrows, self.ncols);
        if let Some((scales, factored)) = &self.factor {
            if y.len() != nrows {
                return Err(StatsError::Shape { message: "y length != nrows" });
            }
            if !all_finite(y) {
                return Err(StatsError::Unsupported {
                    message: "least squares requires finite design and outcome values",
                });
            }
            let coefficients =
                solve_equilibrated(factored, self.design, y, scales, scope, &mut self.scratch)?;
            let (rank, rcond) = factored.rank_and_rcond(nrows);
            return Ok((coefficients, rank, rcond));
        }
        checked_design_cells(self.design, nrows, ncols, y)?;
        if nrows < ncols {
            return Err(StatsError::RankDeficient { rank: nrows, ncols });
        }
        let mut scales = Vec::new();
        write_column_scales(self.design, nrows, ncols, &mut scales);
        let factored =
            factor_equilibrated(self.design, nrows, ncols, &scales, scope, &mut self.scratch)?;
        let (rank, rcond) = factored.rank_and_rcond(nrows);
        if rank < ncols {
            return Err(StatsError::RankDeficient { rank, ncols });
        }
        let coefficients =
            solve_equilibrated(&factored, self.design, y, &scales, scope, &mut self.scratch)?;
        self.factor = Some((scales, factored));
        Ok((coefficients, rank, rcond))
    }
}

// Non-short-circuiting within each contiguous slice lets the compiler
// validate several adjacent entries at once before factorization.
fn all_finite(values: &[f64]) -> bool {
    values.iter().fold(true, |valid, value| valid & value.is_finite())
}

/// Cells of a `nrows × ncols` design after the shape checks every solve makes.
fn checked_design_cells(
    x: &[f64],
    nrows: usize,
    ncols: usize,
    y: &[f64],
) -> Result<usize, StatsError> {
    let cells = checked_design_shape(x, nrows, ncols, y)?;
    if !all_finite(&x[..cells]) || !all_finite(y) {
        return Err(StatsError::Unsupported {
            message: "least squares requires finite design and outcome values",
        });
    }
    Ok(cells)
}

fn checked_design_shape(
    x: &[f64],
    nrows: usize,
    ncols: usize,
    y: &[f64],
) -> Result<usize, StatsError> {
    if y.len() != nrows {
        return Err(StatsError::Shape { message: "y length != nrows" });
    }
    let Some(cells) = nrows.checked_mul(ncols) else {
        return Err(StatsError::Shape { message: "X buffer too short" });
    };
    if x.len() < cells {
        return Err(StatsError::Shape { message: "X buffer too short" });
    }
    Ok(cells)
}

/// Column-pivoted QR kept with the design that produced it.
pub(crate) struct ScopedQr {
    matrix: Mat<f64>,
    q_coeff: QrCoefficients,
    perm_forward: PivotIndices,
    perm_inverse: PivotIndices,
}

impl ScopedQr {
    fn information_root(&self, scales: &[f64], scope: FaerScope) -> Result<Vec<f64>, StatsError> {
        let ncols = scales.len();
        let mut root = Mat::<f64>::identity(ncols, ncols);
        faer::linalg::triangular_solve::solve_upper_triangular_in_place(
            self.matrix.as_ref().get(..ncols, ..),
            root.as_mut(),
            scope.parallelism(),
        );
        #[cfg(antecedent_numerical_integrity)]
        numerical_integrity::triangular_inverse(
            self.matrix.as_ref().get(..ncols, ..),
            root.as_ref(),
        );
        let mut original = Vec::with_capacity(ncols * ncols);
        for (row, scale) in scales.iter().enumerate() {
            for col in 0..ncols {
                original.push(root[(self.perm_inverse[row], col)] / scale);
            }
        }
        if original.iter().any(|value| !value.is_finite()) {
            return Err(StatsError::Backend(
                "least-squares inverse information root exceeds the numeric range".into(),
            ));
        }
        Ok(original)
    }

    /// Numerical rank and `min|R_ii| / max|R_ii|` from the leading triangle.
    ///
    /// The tolerance is `sqrt(nrows) · ε · max|R_ii|`, the same rule as
    /// [`DenseLinearAlgebra::least_squares`].
    #[must_use]
    pub(crate) fn rank_and_rcond(&self, nrows: usize) -> (usize, Option<f64>) {
        rank_and_rcond_of(self.matrix.as_ref(), nrows)
    }
}

/// [`ScopedQr::rank_and_rcond`] of a leading triangle held anywhere.
fn rank_and_rcond_of(r_factor: MatRef<'_, f64>, nrows: usize) -> (usize, Option<f64>) {
    let size = r_factor.nrows().min(r_factor.ncols());
    let mut max_diag = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    for index in 0..size {
        let diagonal = r_factor[(index, index)].abs();
        max_diag = max_diag.max(diagonal);
        if diagonal > 0.0 {
            min_diag = min_diag.min(diagonal);
        }
    }
    let tolerance = (nrows as f64).sqrt() * f64::EPSILON * max_diag;
    let mut rank = 0usize;
    for index in 0..size {
        if r_factor[(index, index)].abs() > tolerance {
            rank += 1;
        }
    }
    let rcond =
        if max_diag > 0.0 && min_diag.is_finite() { Some(min_diag / max_diag) } else { None };
    (rank, rcond)
}

/// One scratch buffer reused across QR, the triangular solve, and a fallback SVD.
pub(crate) struct FactorScratch {
    buffer: Option<MemBuffer>,
    root: Option<AdmissionLease>,
    child: Option<AdmissionLease>,
}

impl FactorScratch {
    /// Empty scratch. Nothing is allocated. The first [`Self::ensure`] draws a
    /// detached serial lease because [`FaerBackend::least_squares`] has no study
    /// [`ExecutionContext`](antecedent_core::ExecutionContext) to lease from.
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self { buffer: None, root: None, child: None }
    }

    /// Scratch paid by `root` instead of a detached pool.
    #[must_use]
    pub(crate) const fn under(root: AdmissionLease) -> Self {
        Self { buffer: None, root: Some(root), child: None }
    }

    /// Bytes of the retained buffer. Zero when nothing has been allocated.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> u64 {
        match self.buffer.as_ref() {
            Some(buffer) => u64::try_from(buffer.len()).unwrap_or(u64::MAX),
            None => 0,
        }
    }

    /// Whether this scratch holds one buffer.
    #[must_use]
    #[cfg(test)]
    pub(crate) const fn is_allocated(&self) -> bool {
        self.buffer.is_some()
    }

    fn ensure(&mut self, scope: FaerScope, required: StackReq) -> Result<(), StatsError> {
        let bytes = match u64::try_from(required.size_bytes()) {
            Ok(bytes) if required.align_bytes() != 0 => bytes,
            _ => {
                return Err(backend_error(FaerScopeError::ScratchOverflow));
            }
        };
        if buffer_fits(self.buffer.as_ref(), required, bytes) {
            return Ok(());
        }
        self.buffer = None;
        self.child = None;
        let child = if let Some(root) = self.root.as_ref() {
            scope.admit_scratch(root, required).map_err(backend_error)?
        } else if let Some(admitted) = antecedent_core::numerical_admission::acquire(bytes) {
            admitted.map_err(StatsError::Admission)?
        } else {
            let context = antecedent_core::ExecutionContext::for_tests(0)
                .with_admission(antecedent_core::execution::AdmissionPool::fixed(0, bytes));
            context
                .acquire_admission(0, bytes)
                .map_err(|error| StatsError::Backend(error.to_string()))?
        };
        self.buffer = Some(MemBuffer::new(required));
        self.child = Some(child);
        record_traffic(|traffic| {
            traffic.scratch_allocations = traffic.scratch_allocations.saturating_add(1);
            traffic.scratch_bytes_allocated = traffic.scratch_bytes_allocated.saturating_add(bytes);
            traffic.largest_scratch_bytes = traffic.largest_scratch_bytes.max(bytes);
        });
        Ok(())
    }

    fn buffer_mut(&mut self) -> Result<&mut MemBuffer, StatsError> {
        self.buffer
            .as_mut()
            .ok_or_else(|| StatsError::Backend("faer scratch was not allocated".into()))
    }
}

/// One worker. Scratch for this scope is drawn by [`FactorScratch`] from a
/// detached serial lease: this function has no study [`ExecutionContext`].
#[must_use]
pub(crate) fn serial_scope() -> FaerScope {
    FaerScope::try_new(1).unwrap_or_else(|_| unreachable!("one worker is a scope"))
}

/// Column scales: the max absolute entry, with a zero column stored as `1`.
pub(crate) fn write_column_scales(
    design: &[f64],
    nrows: usize,
    ncols: usize,
    scales: &mut Vec<f64>,
) {
    scales.resize(ncols, 0.0);
    for column in 0..ncols {
        let mut scale = 0.0_f64;
        for value in &design[column * nrows..(column + 1) * nrows] {
            scale = scale.max(value.abs());
        }
        scales[column] = if scale == 0.0 { 1.0 } else { scale };
    }
}

/// Equilibrated column-pivoted QR into `scratch`.
///
/// The input design is not modified. Column `c` of the factor is the design
/// column divided by `scales[c]`.
pub(crate) fn factor_equilibrated(
    design: &[f64],
    nrows: usize,
    ncols: usize,
    scales: &[f64],
    scope: FaerScope,
    scratch: &mut FactorScratch,
) -> Result<ScopedQr, StatsError> {
    let matrix = Mat::<f64>::from_fn(nrows, ncols, |row, column| {
        design[column * nrows + row] / scales[column]
    });
    record_traffic(|traffic| {
        traffic.design_gathers = traffic.design_gathers.saturating_add(1);
        traffic.gathered_cells =
            traffic.gathered_cells.saturating_add(u64::try_from(nrows * ncols).unwrap_or(u64::MAX));
    });
    column_pivoted_qr(matrix, scope, scratch)
}

/// Solve the equilibrated system and divide the coefficients by `scales`.
pub(crate) fn solve_equilibrated(
    factored: &ScopedQr,
    design: &[f64],
    y: &[f64],
    scales: &[f64],
    scope: FaerScope,
    scratch: &mut FactorScratch,
) -> Result<Vec<f64>, StatsError> {
    solve_pivoted(
        factored.matrix.as_ref(),
        factored.q_coeff.as_ref(),
        (&factored.perm_forward, &factored.perm_inverse),
        |row, col| design[col * y.len() + row] / scales[col],
        y,
        scales,
        scope,
        scratch,
    )
}

fn check_residual_rss(rss: f64) -> Result<(), StatsError> {
    if rss.is_finite() {
        Ok(())
    } else {
        Err(StatsError::Backend(
            "least-squares residual sum of squares exceeds the numeric range".into(),
        ))
    }
}

/// Write `y - Xβ` into `residuals` and return the residual sum of squares.
pub(crate) fn write_residuals(
    design: &[f64],
    nrows: usize,
    ncols: usize,
    y: &[f64],
    coefficients: &[f64],
    residuals: &mut [f64],
) -> f64 {
    let residuals = &mut residuals[..nrows];
    accumulate_residuals(design, nrows, ncols, &y[..nrows], &coefficients[..ncols], |i, r| {
        residuals[i] = r;
    })
}

fn residual_sum_of_squares(
    design: &[f64],
    nrows: usize,
    ncols: usize,
    y: &[f64],
    coefficients: &[f64],
) -> f64 {
    accumulate_residuals(design, nrows, ncols, y, coefficients, |_, _| {})
}

// Accumulate independent predictions across rows. The order of the column
// products, cancellation test and final sum of squares are the scalar ones.
fn accumulate_residuals(
    design: &[f64],
    nrows: usize,
    ncols: usize,
    y: &[f64],
    coefficients: &[f64],
    mut store: impl FnMut(usize, f64),
) -> f64 {
    let mut rss = -0.0;
    let (blocks, tail) = y.as_chunks::<8>();
    for (block, outcomes) in blocks.iter().enumerate() {
        let start = block * 8;
        let mut predicted = [0.0; 8];
        let mut largest = [0.0_f64; 8];
        for (column, &coefficient) in coefficients.iter().enumerate() {
            let base = column * nrows + start;
            for (lane, &entry) in design[base..base + 8].iter().enumerate() {
                let term = entry * coefficient;
                predicted[lane] += term;
                largest[lane] = largest[lane].max(term.abs());
            }
        }
        for lane in 0..8 {
            let residual = stable_residual(outcomes[lane], predicted[lane], largest[lane], || {
                compensated_prediction(design, nrows, coefficients, start + lane)
            });
            store(start + lane, residual);
            rss += residual * residual;
        }
    }
    for row in nrows - tail.len()..nrows {
        let residual = residual_at(design, nrows, ncols, y, coefficients, row);
        store(row, residual);
        rss += residual * residual;
    }
    rss
}

fn compensated_prediction(design: &[f64], nrows: usize, coefficients: &[f64], row: usize) -> f64 {
    let mut acc = antecedent_kernels::numeric::CompensatedSum::default();
    for (column, &coefficient) in coefficients.iter().enumerate() {
        acc.add(design[column * nrows + row] * coefficient);
    }
    acc.total()
}

fn residual_at(
    design: &[f64],
    nrows: usize,
    ncols: usize,
    y: &[f64],
    coefficients: &[f64],
    row: usize,
) -> f64 {
    let mut predicted = 0.0;
    let mut max_term = 0.0_f64;
    for column in 0..ncols {
        let term = design[column * nrows + row] * coefficients[column];
        predicted += term;
        max_term = max_term.max(term.abs());
    }
    stable_residual(y[row], predicted, max_term, || {
        compensated_prediction(design, nrows, &coefficients[..ncols], row)
    })
}

/// `y - predicted`, keeping that subtraction unless it cancelled past `2^-40` of the
/// largest term. The compensated prediction is consulted only on that path, so an
/// ordinary residual is bit-identical to the left-to-right difference.
fn stable_residual(
    y: f64,
    predicted: f64,
    max_term: f64,
    compensated: impl FnOnce() -> f64,
) -> f64 {
    let residual = y - predicted;
    if residual.is_finite()
        && predicted.is_finite()
        && (max_term == 0.0 || residual.abs() >= max_term * 2f64.powi(-40))
    {
        return residual;
    }
    let better = compensated();
    if better.to_bits() == predicted.to_bits() {
        return residual;
    }
    let recovered = y - better;
    if recovered.is_finite() { recovered } else { residual }
}

/// Minimum-norm coefficients of a column-major design, viewed in place.
///
pub(crate) fn min_norm_on_column_major(
    design: &[f64],
    nrows: usize,
    ncols: usize,
    y: &[f64],
    scope: FaerScope,
    scratch: &mut FactorScratch,
    grow_count: u32,
) -> Result<LeastSquaresFit, StatsError> {
    let cells = checked_design_cells(design, nrows, ncols, y)?;
    let view = MatRef::from_column_major_slice(&design[..cells], nrows, ncols);
    record_traffic(|traffic| traffic.in_place_views = traffic.in_place_views.saturating_add(1));
    // A tall or square design is reduced by an unpivoted QR first, exactly as `faer`'s own
    // tall SVD does, so the SVD sees the `ncols x ncols` triangular factor and the right-hand
    // side is reduced to `Q^T y`. Memory: the QR factor lives in the one scratch buffer (a
    // design-sized phase), and that phase ends, leaving only the small triangular factor and
    // `Q^T y`, before the SVD of the triangular factor takes the same buffer. The peak is
    // therefore the caller's vectors plus one design-sized scratch, never the design-sized left
    // factor `U` beside the SVD's own design-sized workspace. The singular values of the
    // triangular factor are those of the design, so the rank test and the solution are the same.
    let reduced;
    let (svd_input, rhs): (MatRef<'_, f64>, &[f64]);
    let triangular;
    if nrows >= ncols {
        reduced = qr_reduce(view, y, scope, scratch)?;
        triangular = reduced.0;
        svd_input = triangular.as_ref();
        rhs = &reduced.1;
    } else {
        svd_input = view;
        rhs = y;
    }
    let svd = thin_svd_in_scope(svd_input, scope, scratch).map_err(|_| {
        StatsError::Backend("minimum-norm least squares: SVD did not converge".into())
    })?;
    let (u, s, v) = (svd.u.as_ref(), svd.s.as_ref().column_vector(), svd.v.as_ref());
    let size = nrows.min(ncols);
    let s_max = (0..size).map(|index| s[index].abs()).fold(0.0_f64, f64::max);
    let tolerance = (nrows.max(ncols) as f64) * f64::EPSILON * s_max;
    let mut coefficients = vec![0.0; ncols];
    let mut rank = 0usize;
    let mut s_min = f64::INFINITY;
    for index in 0..size {
        let singular = s[index].abs();
        if singular <= tolerance {
            continue;
        }
        rank += 1;
        s_min = s_min.min(singular);
        let projection: f64 = (0..u.nrows()).map(|row| u[(row, index)] * rhs[row]).sum();
        let weight = projection / s[index];
        for (column, coefficient) in coefficients.iter_mut().enumerate() {
            *coefficient += v[(column, index)] * weight;
        }
    }
    let mut residuals = vec![0.0; nrows];
    let rss = write_residuals(design, nrows, ncols, y, &coefficients, &mut residuals);
    let rcond = (rank > 0).then(|| s_min / s_max);
    Ok(LeastSquaresFit {
        coefficients,
        residuals,
        rank,
        rss,
        diagnostics: FitDiagnostics::new(rank, rcond, "faer-svd", grow_count),
    })
}

/// Unpivoted QR of a tall or square column-major design held in `scratch`: the
/// `ncols x ncols` upper-triangular factor and the first `ncols` entries of `Q^T y`.
///
/// The design-sized factor, its Householder coefficients and the transformed right-hand side
/// are all carved from the one scratch buffer, so the phase's memory is that buffer and the two
/// small owned results.
fn qr_reduce(
    design: MatRef<'_, f64>,
    y: &[f64],
    scope: FaerScope,
    scratch: &mut FactorScratch,
) -> Result<(Mat<f64>, Vec<f64>), StatsError> {
    use faer::linalg::householder::{
        apply_block_householder_sequence_transpose_on_the_left_in_place_scratch as apply_scratch,
        apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj as apply_transpose,
    };
    use faer::linalg::qr::no_pivoting::factor as plain;
    use faer::linalg::{temp_mat_scratch, temp_mat_zeroed};
    use faer::mat::AsMatMut;
    use faer::reborrow::{Reborrow, ReborrowMut};

    let (nrows, ncols) = design.shape();
    let par = scope.parallelism();
    let block_size = plain::recommended_block_size::<f64>(nrows, ncols);
    let required = temp_mat_scratch::<f64>(nrows, ncols)
        .and(temp_mat_scratch::<f64>(block_size, ncols))
        .and(temp_mat_scratch::<f64>(nrows, 1))
        .and(
            plain::qr_in_place_scratch::<f64>(nrows, ncols, block_size, par, Spec::default())
                .or(apply_scratch::<f64>(nrows, block_size, 1)),
        );
    scratch.ensure(scope, required)?;
    let stack = MemStack::new(scratch.buffer_mut()?);
    let (mut qr, stack) = temp_mat_zeroed::<f64, _, _>(nrows, ncols, stack);
    let mut qr = qr.as_mat_mut();
    let (mut coeff, stack) = temp_mat_zeroed::<f64, _, _>(block_size, ncols, stack);
    let mut coeff = coeff.as_mat_mut();
    let (mut rhs, stack) = temp_mat_zeroed::<f64, _, _>(nrows, 1, stack);
    let mut rhs = rhs.as_mat_mut();
    qr.rb_mut().copy_from(design);
    let _ = plain::qr_in_place(qr.rb_mut(), coeff.rb_mut(), par, stack, Spec::default());
    for (row, value) in y.iter().enumerate() {
        rhs[(row, 0)] = *value;
    }
    apply_transpose(qr.rb(), coeff.rb(), Conj::No, rhs.rb_mut(), par, stack);
    #[cfg(antecedent_numerical_integrity)]
    if numerical_integrity::admit("unpivoted_qr", nrows, ncols, ncols.saturating_mul(2)) {
        let q = numerical_audit_q(qr.rb(), coeff.rb(), par);
        numerical_integrity::qr_factor("unpivoted_qr", design, qr.rb(), q.as_ref(), |col| col);
        numerical_integrity::qr_projection(q.as_ref(), y, rhs.rb());
    }
    let triangular =
        Mat::<f64>::from_fn(
            ncols,
            ncols,
            |row, column| {
                if row <= column { qr[(row, column)] } else { 0.0 }
            },
        );
    let reduced = (0..ncols).map(|row| rhs[(row, 0)]).collect();
    Ok((triangular, reduced))
}

fn column_pivoted_qr(
    mut qr: Mat<f64>,
    scope: FaerScope,
    scratch: &mut FactorScratch,
) -> Result<ScopedQr, StatsError> {
    let (q_coeff, perm_forward, perm_inverse) = pivoted_qr_in_place(qr.as_mut(), scope, scratch)?;
    Ok(ScopedQr { matrix: qr, q_coeff, perm_forward, perm_inverse })
}

// Keep short pivot lists inside the factor. The row-scaled solve also
// consumes them directly, without allocating a pair of temporary vectors.
enum PivotIndices {
    Inline { entries: [usize; 4], len: usize },
    Owned(Vec<usize>),
}

impl PivotIndices {
    fn new(len: usize) -> Self {
        if len <= 4 { Self::Inline { entries: [0; 4], len } } else { Self::Owned(vec![0; len]) }
    }

    fn into_vec(self) -> Vec<usize> {
        match self {
            Self::Inline { entries, len } => entries[..len].to_vec(),
            Self::Owned(entries) => entries,
        }
    }
}

impl std::ops::Deref for PivotIndices {
    type Target = [usize];

    fn deref(&self) -> &[usize] {
        match self {
            Self::Inline { entries, len } => &entries[..*len],
            Self::Owned(entries) => entries,
        }
    }
}

impl std::ops::DerefMut for PivotIndices {
    fn deref_mut(&mut self) -> &mut [usize] {
        match self {
            Self::Inline { entries, len } => &mut entries[..*len],
            Self::Owned(entries) => entries,
        }
    }
}

// Faer stores block_size × min(rows, columns) Householder coefficients.
// Keep the tiny blocks with the factor, including when a two-column
// design crosses from one to two rows of coefficients.
enum QrCoefficients {
    Inline { data: [f64; 4], rows: usize, cols: usize },
    Owned(Mat<f64>),
}

impl QrCoefficients {
    fn zeros(rows: usize, cols: usize) -> Self {
        if rows <= 2 && cols <= 2 {
            Self::Inline { data: [0.0; 4], rows, cols }
        } else {
            Self::Owned(Mat::zeros(rows, cols))
        }
    }

    fn as_ref(&self) -> MatRef<'_, f64> {
        match self {
            Self::Inline { data, rows, cols } => {
                MatRef::from_column_major_slice(&data[..rows * cols], *rows, *cols)
            }
            Self::Owned(matrix) => matrix.as_ref(),
        }
    }

    fn as_mut(&mut self) -> MatMut<'_, f64> {
        match self {
            Self::Inline { data, rows, cols } => {
                MatMut::from_column_major_slice_mut(&mut data[..*rows * *cols], *rows, *cols)
            }
            Self::Owned(matrix) => matrix.as_mut(),
        }
    }
}

type PivotedQrFactors = (QrCoefficients, PivotIndices, PivotIndices);

fn pivoted_qr_in_place(
    mut qr: MatMut<'_, f64>,
    scope: FaerScope,
    scratch: &mut FactorScratch,
) -> Result<PivotedQrFactors, StatsError> {
    let (nrows, ncols) = qr.shape();
    let par = scope.parallelism();
    let block_size = recommended_block_size::<f64>(nrows, ncols);
    let required = StackReq::and(
        qr_in_place_scratch::<usize, f64>(nrows, ncols, block_size, par, Spec::default()),
        solve_lstsq_in_place_scratch::<usize, f64>(nrows, ncols, block_size, 1, par),
    );
    scratch.ensure(scope, required)?;
    let buffer = scratch.buffer_mut()?;
    let size = nrows.min(ncols);
    let mut q_coeff = QrCoefficients::zeros(block_size, size);
    let mut perm_forward = PivotIndices::new(ncols);
    let mut perm_inverse = PivotIndices::new(ncols);
    #[cfg(antecedent_numerical_integrity)]
    let input = numerical_integrity::admit("pivoted_qr", nrows, ncols, size.saturating_mul(2))
        .then(|| Mat::from_fn(nrows, ncols, |row, col| qr[(row, col)]));
    // A one-column factor has identity permutations and no trailing update.
    // Keep faer's norm, global scaling, reflector and triangular rescaling.
    let single_norm = if ncols == 1 && nrows > 0 && qr.row_stride() == 1 {
        qr.rb().col(0).norm_l2()
    } else {
        0.0
    };
    if single_norm.is_normal() {
        let scale = single_norm.recip();
        let column =
            qr.rb_mut().col_mut(0).try_as_col_major_mut().expect("unit row stride").as_slice_mut();
        for entry in &mut *column {
            *entry *= scale;
        }
        let (head, tail) = column.split_first_mut().expect("nonempty column");
        q_coeff.as_mut()[(0, 0)] = faer::linalg::householder::make_householder_in_place(
            head,
            faer::ColMut::from_slice_mut(tail),
        )
        .tau;
        *head *= single_norm;
    } else {
        let _ = qr_in_place(
            qr.rb_mut(),
            q_coeff.as_mut(),
            &mut perm_forward,
            &mut perm_inverse,
            par,
            MemStack::new(buffer),
            Spec::default(),
        );
    }
    #[cfg(antecedent_numerical_integrity)]
    if let Some(input) = input {
        let q = numerical_audit_q(qr.rb(), q_coeff.as_ref(), par);
        numerical_integrity::qr_factor(
            "pivoted_qr",
            input.as_ref(),
            qr.rb(),
            q.as_ref(),
            |column| perm_forward[column],
        );
    }
    Ok((q_coeff, perm_forward, perm_inverse))
}

#[cfg(antecedent_numerical_integrity)]
fn numerical_audit_q(
    qr: MatRef<'_, f64>,
    coefficients: MatRef<'_, f64>,
    par: faer::Par,
) -> Mat<f64> {
    use faer::linalg::householder::{
        apply_block_householder_sequence_on_the_left_in_place_scratch as apply_scratch,
        apply_block_householder_sequence_on_the_left_in_place_with_conj as apply,
    };
    let (rows, cols) = qr.shape();
    let size = rows.min(cols);
    let mut q = Mat::<f64>::identity(rows, size);
    let mut temporary = MemBuffer::new(apply_scratch::<f64>(rows, coefficients.nrows(), size));
    apply(qr, coefficients, Conj::No, q.as_mut(), par, MemStack::new(&mut temporary));
    q
}

/// Solve from the original in-place factor. faer reads the implicit-unit
/// lower trapezoid for Householder application and the upper triangle for R.
#[allow(clippy::too_many_arguments, reason = "shares the original factor with scaled refinement")]
fn solve_pivoted(
    qr: MatRef<'_, f64>,
    q_coeff: MatRef<'_, f64>,
    permutation: (&[usize], &[usize]),
    equilibrated_entry: impl Fn(usize, usize) -> f64,
    y: &[f64],
    scales: &[f64],
    scope: FaerScope,
    scratch: &mut FactorScratch,
) -> Result<Vec<f64>, StatsError> {
    let magnitude = y.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let scale = if magnitude > 0.0 && !(1e-150..=1e150).contains(&magnitude) {
        #[allow(clippy::cast_possible_truncation, reason = "validated finite binary exponent")]
        let exponent = magnitude.log2().floor().clamp(-1022.0, 1023.0) as i32;
        2.0_f64.powi(exponent)
    } else {
        1.0
    };
    // Ordinary responses need only a copy. Extreme values retain the original
    // power-of-two scaling and refinement below.
    let mut rhs = if scale.to_bits() == 1.0_f64.to_bits() {
        Mat::<f64>::from_fn(y.len(), 1, |row, _| y[row])
    } else {
        Mat::<f64>::from_fn(y.len(), 1, |row, _| y[row] / scale)
    };
    let par = scope.parallelism();
    let (nrows, ncols) = qr.shape();
    let required =
        solve_lstsq_in_place_scratch::<usize, f64>(nrows, ncols, q_coeff.nrows(), 1, par);
    scratch.ensure(scope, required)?;
    let buffer = scratch.buffer_mut()?;
    let (forward, inverse) = permutation;
    let perm = faer::perm::PermRef::new_checked(forward, inverse, ncols);
    let mut solve = |mut rhs: MatMut<'_, f64>| {
        #[cfg(antecedent_numerical_integrity)]
        let audit_input = numerical_integrity::least_squares_input(rhs.rb(), ncols);
        solve_lstsq_in_place_with_conj(
            qr,
            q_coeff,
            qr,
            perm,
            Conj::No,
            rhs.rb_mut(),
            par,
            MemStack::new(&mut *buffer),
        );
        #[cfg(antecedent_numerical_integrity)]
        if let Some(input) = audit_input {
            numerical_integrity::least_squares(&equilibrated_entry, &input, rhs.rb(), ncols);
        }
    };
    solve(rhs.as_mut());
    if scale.to_bits() != 1.0_f64.to_bits() {
        // On very large exact fits a rounding-sized coefficient error can lead
        // to an unrepresentable raw RSS. Refine in the same scaled system.
        let mut correction = Mat::<f64>::from_fn(nrows, 1, |row, _| {
            (0..ncols).fold(y[row] / scale, |residual, col| {
                (-equilibrated_entry(row, col)).mul_add(rhs[(col, 0)], residual)
            })
        });
        solve(correction.as_mut());
        for col in 0..ncols {
            rhs[(col, 0)] += correction[(col, 0)];
        }
    }
    let coefficients: Vec<_> = (0..scales.len())
        .map(|col| {
            let ratio = scale / scales[col];
            if scale.to_bits() == 1.0_f64.to_bits() {
                rhs[(col, 0)] / scales[col]
            } else if ratio.is_normal() {
                rhs[(col, 0)] * ratio
            } else {
                (rhs[(col, 0)] * scale) / scales[col]
            }
        })
        .collect();
    if coefficients.iter().any(|value| !value.is_finite()) {
        return Err(StatsError::Backend(
            "least-squares coefficients exceed the numeric range".into(),
        ));
    }
    Ok(coefficients)
}

fn buffer_fits(buffer: Option<&MemBuffer>, required: StackReq, bytes: u64) -> bool {
    let Some(buffer) = buffer else {
        return false;
    };
    let size_ok = match u64::try_from(buffer.len()) {
        Ok(len) => len >= bytes,
        Err(_) => true,
    };
    let align = required.align_bytes();
    let align_ok = align <= 1 || buffer.as_ptr().cast::<u8>().align_offset(align) == 0;
    size_ok && align_ok
}

fn backend_error(error: FaerScopeError) -> StatsError {
    StatsError::Backend(error.to_string())
}

/// Symmetric eigendecomposition under an explicit scope.
///
/// This calls `self_adjoint_evd` with the scope's degree. It does not call
/// `self_adjoint_eigenvalues` or `self_adjoint_eigen`.
pub(crate) fn symmetric_eigen_in_scope(
    matrix: MatRef<'_, f64>,
    scope: FaerScope,
) -> Result<(Diag<f64>, Mat<f64>), StatsError> {
    let n = matrix.nrows();
    let par = scope.parallelism();
    let required = faer::linalg::evd::self_adjoint_evd_scratch::<f64>(
        n,
        faer::linalg::evd::ComputeEigenvectors::Yes,
        par,
        Spec::default(),
    );
    let mut scratch = FactorScratch::new();
    scratch.ensure(scope, required)?;
    let buffer = scratch.buffer_mut()?;
    let mut values = Diag::<f64>::zeros(n);
    let mut vectors = Mat::<f64>::zeros(n, n);
    faer::linalg::evd::self_adjoint_evd(
        matrix,
        values.as_mut(),
        Some(vectors.as_mut()),
        par,
        MemStack::new(buffer),
        Spec::default(),
    )
    .map_err(|_| StatsError::Backend("symmetric eigendecomposition failed".into()))?;
    #[cfg(antecedent_numerical_integrity)]
    numerical_integrity::symmetric_eigen(matrix, vectors.as_ref(), |index| {
        values.as_ref().column_vector()[index]
    });
    Ok((values, vectors))
}

struct ThinSvd {
    u: Mat<f64>,
    s: Diag<f64>,
    v: Mat<f64>,
}

fn thin_svd_in_scope(
    a: MatRef<'_, f64>,
    scope: FaerScope,
    scratch: &mut FactorScratch,
) -> Result<ThinSvd, SvdError> {
    let (nrows, ncols) = a.shape();
    let size = nrows.min(ncols);
    let par = scope.parallelism();
    let compute = ComputeSvdVectors::Thin;
    let required = svd_scratch::<f64>(nrows, ncols, compute, compute, par, Spec::default());
    scratch.ensure(scope, required).map_err(|_| SvdError::NoConvergence)?;
    let buffer = scratch.buffer_mut().map_err(|_| SvdError::NoConvergence)?;
    let mut u = Mat::<f64>::zeros(nrows, size);
    let mut v = Mat::<f64>::zeros(ncols, size);
    let mut s = Diag::<f64>::zeros(size);
    svd(
        a,
        s.as_mut(),
        Some(u.as_mut()),
        Some(v.as_mut()),
        par,
        MemStack::new(buffer),
        Spec::default(),
    )?;
    #[cfg(antecedent_numerical_integrity)]
    numerical_integrity::thin_svd(a, u.as_ref(), v.as_ref(), |index| {
        s.as_ref().column_vector()[index]
    });
    Ok(ThinSvd { u, s, v })
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    reason = "tests assert exactly representable values (rank counts, copied inputs) and cast small fixture indices"
)]
mod tests {
    use super::*;

    #[test]
    fn least_squares_refuses_nonfinite_design_and_outcome_on_every_solve_path() {
        let design = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 2.0, 3.0];
        let outcome = [1.0, 3.0, 5.0, 7.0];
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for in_design in [false, true] {
                let mut x = design;
                let mut y = outcome;
                if in_design {
                    x[6] = value;
                } else {
                    y[2] = value;
                }
                let mut workspace = LeastSquaresWorkspace::default();
                assert!(matches!(
                    FaerBackend.least_squares(&x, 4, 2, &y, &mut workspace),
                    Err(StatsError::Unsupported { .. })
                ));
                assert!(matches!(
                    FaerBackend.least_squares_coefficients(&x, 4, 2, &y),
                    Err(StatsError::Unsupported { .. })
                ));
                assert!(matches!(
                    FaerBackend.min_norm_least_squares(&x, 4, 2, &y),
                    Err(StatsError::Unsupported { .. })
                ));
                assert!(matches!(
                    FaerBackend.least_squares_or_min_norm(&x, 4, 2, &y, &mut workspace),
                    Err(StatsError::Unsupported { .. })
                ));
                assert!(matches!(
                    FaerBackend.row_scaled_least_squares(&x, 4, 2, &[1.0; 4], &y, &mut workspace),
                    Err(StatsError::Unsupported { .. })
                ));
            }
        }
        // An unused tail is not part of the declared design.
        let mut with_tail = design.to_vec();
        with_tail.push(f64::NAN);
        assert!(FaerBackend.least_squares_coefficients(&with_tail, 4, 2, &outcome).is_ok());
        for scale in [[1.0, f64::NAN, 1.0, 1.0], [f64::INFINITY; 4]] {
            assert!(matches!(
                FaerBackend.row_scaled_least_squares(
                    &design,
                    4,
                    2,
                    &scale,
                    &outcome,
                    &mut LeastSquaresWorkspace::default(),
                ),
                Err(StatsError::Unsupported { .. })
            ));
        }
        assert!(matches!(
            FaerBackend.row_scaled_least_squares(
                &[1e308; 4],
                4,
                1,
                &[2.0; 4],
                &outcome,
                &mut LeastSquaresWorkspace::default(),
            ),
            Err(StatsError::Unsupported { .. })
        ));
    }

    #[test]
    fn coefficients_only_matches_full_qr_including_rank_refusal() {
        for n in [8, 31, 128, 10_000] {
            for scale in [1e-9, 1.0, 1e9] {
                let mut x = vec![1.0; n * 3];
                let y: Vec<_> = (0..n)
                    .map(|i| {
                        x[n + i] = scale * i as f64;
                        x[2 * n + i] = ((i * 17) % 23) as f64;
                        2.0 + 0.7 * i as f64 + 0.3 * x[2 * n + i]
                    })
                    .collect();
                let full = FaerBackend
                    .least_squares(&x, n, 3, &y, &mut LeastSquaresWorkspace::default())
                    .unwrap();
                let coefs = FaerBackend.least_squares_coefficients(&x, n, 3, &y).unwrap();
                assert_eq!(coefs, full.coefficients);
                let retained =
                    FaerBackend.shared_design_least_squares(&x, n, 3).coefficients(&y).unwrap();
                assert!(
                    coefs
                        .iter()
                        .zip(retained)
                        .all(|(compact, retained)| { compact.to_bits() == retained.to_bits() })
                );
            }
        }
        let x = [1.0; 8];
        let y = [1.0; 4];
        assert!(matches!(
            FaerBackend.least_squares_coefficients(&x, 4, 2, &y),
            Err(StatsError::RankDeficient { .. })
        ));
        assert!(FaerBackend.least_squares_coefficients(&x, 4, 2, &y[..3]).is_err());
        assert!(FaerBackend.least_squares_coefficients(&x[..7], 4, 2, &y).is_err());
    }

    #[test]
    fn bootstrap_residual_blocks_match_scalar_recovery_and_row_order() {
        for n in 1..=33 {
            let mut x = vec![0.0; 3 * n];
            let mut y = vec![0.0; n];
            for i in 0..n {
                // Rows include zero bootstrap counts, cancellation where the
                // low term must be recovered, and ordinary inexact predictions.
                let (first, second, third, outcome) = match i % 4 {
                    0 => (1e16, 1.0, -1e16, 1.25),
                    1 => (-0.0, 0.0, -0.0, -0.0),
                    2 => (0.25, -0.75, 0.125, 0.375),
                    _ => (1.0, 0.1, -0.5, 0.6),
                };
                x[i] = first;
                x[n + i] = second;
                x[2 * n + i] = third;
                y[i] = outcome;
            }
            let coefficients = [1.0; 3];
            let mut residuals = vec![0.0; n];
            let expected: f64 = (0..n)
                .map(|row| residual_at(&x, n, 3, &y, &coefficients, row))
                .map(|r| r * r)
                .sum();
            let written = write_residuals(&x, n, 3, &y, &coefficients, &mut residuals);
            assert_eq!(written.to_bits(), expected.to_bits(), "rows={n}");
            for (row, residual) in residuals.iter().enumerate() {
                let scalar = residual_at(&x, n, 3, &y, &coefficients, row);
                assert_eq!(residual.to_bits(), scalar.to_bits(), "rows={n} row={row}");
            }
            assert_eq!(residuals[0].to_bits(), 0.25_f64.to_bits());
            let actual = residual_sum_of_squares(&x, n, 3, &y, &coefficients);
            assert_eq!(actual.to_bits(), expected.to_bits(), "rows={n}");
        }
    }

    #[test]
    fn bootstrap_refuses_nonfinite_magnitudes_in_every_lane() {
        for invalid in [f64::INFINITY, f64::NEG_INFINITY, f64::from_bits(0xfff8_0000_0000_0012)] {
            for i in 0..17 {
                let mut values = [1.0; 17];
                values[i] = invalid;
                for (x, y) in [(&values, &[1.0; 17]), (&[1.0; 17], &values)] {
                    assert!(matches!(
                        FaerBackend.least_squares_coefficients_and_rss(x, 17, 1, y),
                        Err(StatsError::Unsupported { .. })
                    ));
                }
            }
        }
    }

    #[test]
    fn coefficients_and_rss_match_the_full_weighted_fit_bit_for_bit() {
        for n in [8, 31, 128] {
            for scale in [1e-9, 1.0, 1e9] {
                let mut x = vec![0.0; n * 2];
                let y: Vec<_> = (0..n)
                    .map(|row| {
                        let root = ((row * 17 % 13) as f64).sqrt();
                        x[row] = root;
                        x[n + row] = scale * row as f64 * root;
                        (2.0 + 0.7 * row as f64 + (row % 3) as f64) * root
                    })
                    .collect();
                let full = FaerBackend
                    .least_squares(&x, n, 2, &y, &mut LeastSquaresWorkspace::default())
                    .unwrap();
                let (coefficients, rss) =
                    FaerBackend.least_squares_coefficients_and_rss(&x, n, 2, &y).unwrap();
                assert!(
                    coefficients
                        .iter()
                        .zip(full.coefficients)
                        .all(|(fast, full)| fast.to_bits() == full.to_bits())
                );
                assert_eq!(rss.to_bits(), full.rss.to_bits());
            }
        }
        assert!(matches!(
            FaerBackend.least_squares_coefficients_and_rss(&[1.0; 8], 4, 2, &[1.0; 4]),
            Err(StatsError::RankDeficient { .. })
        ));
    }

    #[test]
    fn scratch_above_the_budget_is_refused_before_allocation() {
        let scope = FaerScope::try_new(2).unwrap();
        assert_eq!(scope.parallelism().degree(), 2);
        let root = {
            let pool = antecedent_core::execution::AdmissionPool::fixed(1, 8);
            antecedent_core::ExecutionContext::for_tests(1)
                .with_admission(pool)
                .acquire_admission(1, 8)
                .expect("pool funds the scratch lease")
        };
        let mut scratch = FactorScratch::under(root);
        let error = scratch.ensure(scope, StackReq::new::<u8>(9)).unwrap_err();
        assert!(matches!(error, StatsError::Backend(_)));
        assert!(!scratch.is_allocated());
        assert_eq!(scratch.bytes(), 0);
    }

    #[test]
    fn review_qr_rank_is_invariant_to_design_units() {
        for scale in [1e-30, 1.0, 1e30] {
            let x = [scale, scale, scale, scale, 0.0, scale, 2.0 * scale, 3.0 * scale];
            let y = [3.0, 7.0, 11.0, 15.0];
            let fit = FaerBackend
                .least_squares(&x, 4, 2, &y, &mut LeastSquaresWorkspace::default())
                .unwrap();
            assert!((fit.coefficients[0] * scale - 3.0).abs() < 1e-12);
            assert!((fit.coefficients[1] * scale - 4.0).abs() < 1e-12);
            let independent_units = [1.0, 1.0, 1.0, 1.0, 0.0, scale, 2.0 * scale, 3.0 * scale];
            let fit = FaerBackend
                .least_squares(&independent_units, 4, 2, &y, &mut LeastSquaresWorkspace::default())
                .unwrap();
            assert!((fit.coefficients[0] - 3.0).abs() < 1e-12);
            assert!((fit.coefficients[1] * scale - 4.0).abs() < 1e-12);
        }
    }

    /// `x1 = 2·x0`: the minimum-norm solution splits the effect `β0 + 2β1 = 3` as
    /// `(3/5, 6/5)` and reproduces the least-squares fit exactly.
    #[test]
    fn min_norm_least_squares_resolves_collinear_columns() {
        let n = 20usize;
        let x0: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin()).collect();
        let mut x = x0.clone();
        x.extend(x0.iter().map(|v| 2.0 * v));
        let y: Vec<f64> = x0.iter().map(|v| 3.0 * v).collect();
        assert!(
            FaerBackend.least_squares(&x, n, 2, &y, &mut LeastSquaresWorkspace::default()).is_err()
        );
        let fit = FaerBackend.min_norm_least_squares(&x, n, 2, &y).unwrap();
        assert_eq!(fit.rank, 1);
        assert!((fit.coefficients[0] - 0.6).abs() < 1e-12, "{:?}", fit.coefficients);
        assert!((fit.coefficients[1] - 1.2).abs() < 1e-12, "{:?}", fit.coefficients);
        assert!(fit.rss < 1e-24);

        // Full rank: agrees with the QR solve.
        let mut full = x0.clone();
        full.extend((0..n).map(|i| i as f64 / n as f64));
        let yf: Vec<f64> = (0..n).map(|i| 1.5 * full[i] - 0.5 * full[n + i]).collect();
        let qr = FaerBackend
            .least_squares(&full, n, 2, &yf, &mut LeastSquaresWorkspace::default())
            .unwrap();
        let mn = FaerBackend.min_norm_least_squares(&full, n, 2, &yf).unwrap();
        for (a, b) in qr.coefficients.iter().zip(&mn.coefficients) {
            assert!((a - b).abs() < 1e-10, "{a} vs {b}");
        }
    }

    fn smooth_design(n: usize, p: usize) -> (Vec<f64>, Vec<f64>) {
        let mut x = vec![0.0; n * p];
        let mut y = vec![0.0; n];
        for row in 0..n {
            x[row] = 1.0;
            y[row] = 0.5;
            for column in 1..p {
                let value = ((row as f64 + 1.0) * (column as f64 + 0.7) * 0.31).sin();
                x[column * n + row] = value;
                y[row] += value * column as f64 * 0.1;
            }
        }
        (x, y)
    }

    #[test]
    fn shared_design_solves_equal_fresh_solves_bit_for_bit() {
        let (n, p) = (120usize, 5usize);
        let (x, y) = smooth_design(n, p);
        let outcomes: Vec<Vec<f64>> = (0..19)
            .map(|step| {
                let cut = 0.5 + 0.05 * f64::from(step) - 0.45;
                y.iter().map(|&value| f64::from(value > cut)).collect()
            })
            .chain(std::iter::once(y.clone()))
            .collect();
        let ((), traffic) = observe_solver_traffic(|| {
            let mut shared = FaerBackend.shared_design_least_squares(&x, n, p);
            for outcome in &outcomes {
                let fresh = FaerBackend
                    .least_squares(&x, n, p, outcome, &mut LeastSquaresWorkspace::default())
                    .unwrap()
                    .coefficients;
                let reused = shared.coefficients(outcome).unwrap();
                assert_eq!(
                    fresh.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    reused.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
        });
        // One gather per fresh solve plus the shared design's single factorization.
        assert_eq!(traffic.design_gathers, outcomes.len() as u64 + 1);

        // Refusals match a fresh solve's after the design is factored.
        let mut shared = FaerBackend.shared_design_least_squares(&x, n, p);
        shared.coefficients(&y).unwrap();
        let mut bad = y.clone();
        bad[3] = f64::NAN;
        let fresh = FaerBackend.least_squares_coefficients(&x, n, p, &bad).unwrap_err();
        assert_eq!(format!("{:?}", shared.coefficients(&bad).unwrap_err()), format!("{fresh:?}"));
        let fresh = FaerBackend.least_squares_coefficients(&x, n, p, &y[1..]).unwrap_err();
        assert_eq!(
            format!("{:?}", shared.coefficients(&y[1..]).unwrap_err()),
            format!("{fresh:?}")
        );
        // A rank-deficient design refuses on every solve, as a fresh solve does.
        let mut collinear = x.clone();
        for row in 0..n {
            collinear[4 * n + row] = 2.0 * collinear[n + row];
        }
        let mut shared = FaerBackend.shared_design_least_squares(&collinear, n, p);
        let fresh = FaerBackend.least_squares_coefficients(&collinear, n, p, &y).unwrap_err();
        for _ in 0..2 {
            assert_eq!(format!("{:?}", shared.coefficients(&y).unwrap_err()), format!("{fresh:?}"));
        }
    }

    #[test]
    fn full_rank_fit_gathers_the_design_once_and_reuses_one_scratch_buffer() {
        let (n, p) = (200usize, 6usize);
        let (x, y) = smooth_design(n, p);
        let (fit, traffic) = observe_solver_traffic(|| {
            FaerBackend
                .least_squares_or_min_norm(&x, n, p, &y, &mut LeastSquaresWorkspace::default())
                .unwrap()
        });
        assert_eq!(fit.diagnostics.backend, "faer");
        assert_eq!((traffic.design_gathers, traffic.gathered_cells), (1, (n * p) as u64));
        // QR and the triangular solve share the buffer the QR sized for both.
        assert_eq!(traffic.scratch_allocations, 1);
        assert_eq!(traffic.in_place_views, 0);
        let plain =
            FaerBackend.least_squares(&x, n, p, &y, &mut LeastSquaresWorkspace::default()).unwrap();
        assert_eq!(fit.coefficients, plain.coefficients);
        // The fit does not size a design-sized workspace buffer it never reads.
        let mut workspace = LeastSquaresWorkspace::default();
        FaerBackend.least_squares(&x, n, p, &y, &mut workspace).unwrap();
        assert!(workspace.scratch.is_empty());
        assert!(workspace.residuals.len() >= n && workspace.rhs.len() >= p);
    }

    #[test]
    fn rank_deficient_fallback_reads_the_design_in_place_after_one_gather() {
        let (n, p) = (200usize, 6usize);
        let (mut x, y) = smooth_design(n, p);
        for row in 0..n {
            x[5 * n + row] = 2.0 * x[2 * n + row];
        }
        let ((fallback, shared), shared_traffic) = observe_solver_traffic(|| {
            let fit = FaerBackend
                .least_squares_or_min_norm(&x, n, p, &y, &mut LeastSquaresWorkspace::default())
                .unwrap();
            (fit.clone(), fit)
        });
        assert_eq!(shared.diagnostics.backend, "faer-svd");
        assert_eq!(shared.rank, p - 1);
        assert_eq!(shared_traffic.design_gathers, 1);
        assert_eq!(shared_traffic.in_place_views, 1);
        assert!(shared_traffic.scratch_allocations <= 2);
        let ((), separate) = observe_solver_traffic(|| {
            assert!(matches!(
                FaerBackend.least_squares(&x, n, p, &y, &mut LeastSquaresWorkspace::default()),
                Err(StatsError::RankDeficient { .. })
            ));
            FaerBackend.min_norm_least_squares(&x, n, p, &y).unwrap();
        });
        assert_eq!(separate.design_gathers, 1);
        assert!(shared_traffic.scratch_allocations <= separate.scratch_allocations);
        assert!(shared_traffic.scratch_bytes_allocated <= separate.scratch_bytes_allocated);
        let direct = FaerBackend.min_norm_least_squares(&x, n, p, &y).unwrap();
        assert_eq!(fallback.coefficients, direct.coefficients);
    }

    #[test]
    fn wide_design_goes_to_the_svd_without_any_design_gather() {
        let x = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let y = [1.0, 1.0];
        let (fit, traffic) = observe_solver_traffic(|| {
            FaerBackend
                .least_squares_or_min_norm(&x, 2, 3, &y, &mut LeastSquaresWorkspace::default())
                .unwrap()
        });
        assert_eq!(fit.diagnostics.backend, "faer-svd");
        assert_eq!((traffic.design_gathers, traffic.gathered_cells), (0, 0));
        assert_eq!(traffic.in_place_views, 1);
        assert_eq!(traffic.scratch_allocations, 1);
    }

    #[test]
    fn observation_nests_and_leaves_outer_totals_intact() {
        let (n, p) = (64usize, 3usize);
        let (x, y) = smooth_design(n, p);
        let ((), outer) = observe_solver_traffic(|| {
            FaerBackend.least_squares_coefficients(&x, n, p, &y).unwrap();
            let ((), inner) = observe_solver_traffic(|| {
                FaerBackend.least_squares_coefficients(&x, n, p, &y).unwrap();
            });
            assert_eq!(inner.design_gathers, 1);
            FaerBackend.least_squares_coefficients(&x, n, p, &y).unwrap();
        });
        assert_eq!(outer.design_gathers, 3);
        assert!(outer.largest_scratch_bytes > 0);
        assert!(outer.largest_scratch_bytes <= outer.scratch_bytes_allocated);
    }

    #[test]
    fn two_column_factor_matches_faer_across_block_sizes() {
        let scope = serial_scope();
        let par = scope.parallelism();
        let mut scratch = FactorScratch::new();
        for n in [2, 32, 127, 128, 129, 513] {
            let block = recommended_block_size::<f64>(n, 2);
            let mut work = MemBuffer::new(qr_in_place_scratch::<usize, f64>(
                n,
                2,
                block,
                par,
                Spec::default(),
            ));
            for mode in 0..3 {
                let mut reference = Mat::from_fn(n, 2, |i, j| match mode {
                    0 => {
                        if i == j {
                            1.0
                        } else {
                            -0.0
                        }
                    }
                    1 => {
                        if i % 2 == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    _ => {
                        if j == 0 {
                            0.25
                        } else if i % 3 == 0 {
                            -2.0
                        } else {
                            1.0
                        }
                    }
                });
                let actual = column_pivoted_qr(reference.clone(), scope, &mut scratch).unwrap();
                assert!(matches!(actual.q_coeff, QrCoefficients::Inline { .. }));
                let mut q = Mat::<f64>::zeros(block, 2);
                let mut forward = [usize::MAX; 2];
                let mut inverse = [usize::MAX; 2];
                let _ = qr_in_place(
                    reference.as_mut(),
                    q.as_mut(),
                    &mut forward,
                    &mut inverse,
                    par,
                    MemStack::new(&mut work),
                    Spec::default(),
                );
                assert_eq!(&actual.perm_forward[..], forward);
                assert_eq!(&actual.perm_inverse[..], inverse);
                for (got, expected) in [
                    (actual.matrix.as_ref(), reference.as_ref()),
                    (actual.q_coeff.as_ref(), q.as_ref()),
                ] {
                    assert_eq!(got.shape(), expected.shape());
                    for j in 0..2 {
                        for i in 0..expected.nrows() {
                            assert_eq!(
                                got[(i, j)].to_bits(),
                                expected[(i, j)].to_bits(),
                                "n={n} mode={mode} at ({i},{j})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn single_column_matches_faer_factor_bits() {
        let scope = serial_scope();
        let par = scope.parallelism();
        let mut scratch = FactorScratch::new();
        for n in [1, 2, 3, 7, 8, 17, 128, 513, 1024, 4097] {
            for mode in 0..5 {
                let mut reference = Mat::from_fn(n, 1, |i, _| match mode {
                    0 => -0.0,
                    1 => {
                        if i == 0 {
                            -1.0
                        } else {
                            -0.0
                        }
                    }
                    2 => {
                        if i == 0 {
                            f64::MIN_POSITIVE
                        } else {
                            0.0
                        }
                    }
                    3 => {
                        if i % 3 == 0 {
                            0.0
                        } else {
                            1.0
                        }
                    }
                    _ => {
                        if i % 2 == 0 {
                            -0.375
                        } else {
                            0.8125
                        }
                    }
                });
                let actual = column_pivoted_qr(reference.clone(), scope, &mut scratch).unwrap();
                let mut q = Mat::<f64>::zeros(1, 1);
                let mut forward = [usize::MAX];
                let mut inverse = [usize::MAX];
                let mut buffer = MemBuffer::new(qr_in_place_scratch::<usize, f64>(
                    n,
                    1,
                    1,
                    par,
                    Spec::default(),
                ));
                let _ = qr_in_place(
                    reference.as_mut(),
                    q.as_mut(),
                    &mut forward,
                    &mut inverse,
                    par,
                    MemStack::new(&mut buffer),
                    Spec::default(),
                );
                assert_eq!(&actual.perm_forward[..], forward);
                assert_eq!(&actual.perm_inverse[..], inverse);
                assert_eq!(actual.q_coeff.as_ref()[(0, 0)].to_bits(), q[(0, 0)].to_bits());
                for i in 0..n {
                    assert_eq!(
                        actual.matrix[(i, 0)].to_bits(),
                        reference[(i, 0)].to_bits(),
                        "length {n}, mode {mode}, row {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn pivot_storage_preserves_nontrivial_permutations_across_inline_cutoff() {
        let scope = serial_scope();
        let mut scratch = FactorScratch::new();
        for p in 2..=6 {
            // Orthogonal columns with strictly increasing norms pivot in reverse.
            let matrix = Mat::<f64>::from_fn(11, p, |row, col| {
                if row == col { f64::from(u32::try_from(col + 1).unwrap()) } else { 0.0 }
            });
            let factor = column_pivoted_qr(matrix, scope, &mut scratch).unwrap();
            let expected: Vec<_> = (0..p).rev().collect();
            assert_eq!(&factor.perm_forward[..], expected);
            assert_eq!(&factor.perm_inverse[..], expected);
            assert_eq!(factor.perm_forward.into_vec(), expected);
        }
    }

    #[test]
    fn weighted_qr_rejects_overflow_before_writing_the_factor() {
        let mut ws = LeastSquaresWorkspace::default();
        for row in 0..17 {
            let mut design = [1.0; 17];
            design[row] = f64::MAX;
            let result = solve_row_scaled(&design, 17, 1, &[2.0; 17], &[1.0; 17], &mut ws);
            assert!(matches!(
                result,
                Err(StatsError::Unsupported {
                    message: "least squares requires a finite scaled design",
                })
            ));
            assert!(ws.scratch.is_empty());
        }
    }

    #[test]
    fn row_scaled_solve_equals_the_materialized_scaled_design_bit_for_bit() {
        let (n, p) = (150usize, 5usize);
        let (x, y) = smooth_design(n, p);
        let root: Vec<f64> = (0..n).map(|row| 0.5 + (row % 7) as f64 * 0.25).collect();
        let y_w: Vec<f64> = y.iter().zip(&root).map(|(v, s)| v * s).collect();
        let mut x_w = x.clone();
        for column in 0..p {
            for row in 0..n {
                x_w[column * n + row] = x[column * n + row] * root[row];
            }
        }
        let direct = FaerBackend
            .least_squares(&x_w, n, p, &y_w, &mut LeastSquaresWorkspace::default())
            .unwrap();
        let (folded, traffic) = observe_solver_traffic(|| {
            FaerBackend
                .row_scaled_least_squares(
                    &x,
                    n,
                    p,
                    &root,
                    &y_w,
                    &mut LeastSquaresWorkspace::default(),
                )
                .unwrap()
        });
        assert_eq!(traffic.design_gathers, 1);
        assert_eq!(folded.coefficients, direct.coefficients);
        assert_eq!(folded.residuals, direct.residuals);
        assert_eq!(folded.rss.to_bits(), direct.rss.to_bits());
        assert_eq!(folded.rank, direct.rank);
        let mut ws = LeastSquaresWorkspace::default();
        assert!(matches!(
            FaerBackend.row_scaled_least_squares(&x, n, p, &root[..n - 1], &y_w, &mut ws),
            Err(StatsError::Shape { .. })
        ));
        let mut duplicate = x.clone();
        for row in 0..n {
            duplicate[4 * n + row] = 3.0 * duplicate[n + row];
        }
        assert!(matches!(
            FaerBackend.row_scaled_least_squares(&duplicate, n, p, &root, &y_w, &mut ws),
            Err(StatsError::RankDeficient { .. })
        ));
    }

    fn pool_lease(bytes: u64) -> AdmissionLease {
        let pool = antecedent_core::execution::AdmissionPool::fixed(1, bytes);
        antecedent_core::ExecutionContext::for_tests(1)
            .with_admission(pool)
            .acquire_admission(0, bytes)
            .expect("the pool funds the lease")
    }

    #[test]
    fn leased_solve_draws_scratch_from_the_callers_lease_and_refuses_before_gathering() {
        let (n, p) = (96usize, 5usize);
        let (x, y) = smooth_design(n, p);
        let expected = FaerBackend.least_squares_coefficients(&x, n, p, &y).unwrap();
        let lease = pool_lease(1 << 24);
        let (coefficients, traffic) = observe_solver_traffic(|| {
            FaerBackend.least_squares_coefficients_leased(&x, n, p, &y, 4, &lease).unwrap()
        });
        for (a, b) in coefficients.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-10, "{a} vs {b}");
        }
        assert_eq!(traffic.design_gathers, 1);
        assert!(traffic.largest_scratch_bytes > 0);
        assert!(traffic.largest_scratch_bytes <= 1 << 24);
        // The lease is whole again once the solve returns.
        assert_eq!(lease.remainder().bytes(), 1 << 24);

        let tight = pool_lease(8);
        let (refused, traffic) = observe_solver_traffic(|| {
            FaerBackend.least_squares_coefficients_leased(&x, n, p, &y, 4, &tight)
        });
        assert!(matches!(
            refused,
            Err(StatsError::ResourceLimit {
                message: "column-pivoted QR scratch",
                limit_bytes: 8,
                ..
            })
        ));
        assert_eq!(traffic, SolverTraffic::default());
        assert_eq!(tight.remainder().bytes(), 8);
        assert!(matches!(
            FaerBackend.least_squares_coefficients_leased(&x, n, p, &y, 0, &lease),
            Err(StatsError::Shape { .. })
        ));
    }

    /// A design that identifies no coefficient vector is refused as rank deficient, not as a
    /// shape error, whatever its rows are; the explicit minimum-norm solve of `X b = [1, 1]`
    /// on two independent rows and three columns is `(1/3, 1/3, 2/3)`.
    #[test]
    #[allow(clippy::items_after_statements)]
    #[allow(clippy::type_complexity)]
    fn rank_deficient_and_short_designs_are_refused_and_minimum_norm_is_explicit() {
        let n = 10usize;
        let mut dup_x = vec![0.0; n * 2];
        for i in 0..n {
            dup_x[i] = 1.0;
            dup_x[n + i] = 2.0; // duplicate of intercept up to scale
        }
        let dup_y = vec![1.0; n];
        let short_x = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let short_y = [1.0, 1.0];
        let ones_x = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        type Check = fn(&StatsError) -> bool;
        let cases: [(&str, &[f64], usize, usize, &[f64], Check); 3] = [
            ("duplicate column up to scale", &dup_x, n, 2, &dup_y, |e| {
                matches!(e, StatsError::RankDeficient { .. })
            }),
            ("two independent rows, three columns", &short_x, 2, 3, &short_y, |e| {
                matches!(e, StatsError::RankDeficient { rank: 2, ncols: 3 })
            }),
            ("short all-ones design", &ones_x, 2, 3, &short_y, |e| {
                matches!(e, StatsError::RankDeficient { ncols: 3, .. })
            }),
        ];
        for (case, x, nrows, ncols, y, check) in cases {
            let mut ws = LeastSquaresWorkspace::default();
            let err = FaerBackend.least_squares(x, nrows, ncols, y, &mut ws).unwrap_err();
            assert!(check(&err), "{case}: {err:?}");
        }
        let mut ws = LeastSquaresWorkspace::default();
        assert!(
            matches!(
                FaerBackend.least_squares_coefficients(&short_x, 2, 3, &short_y),
                Err(StatsError::RankDeficient { .. })
            ),
            "coefficients-only solve of the short design"
        );
        assert!(
            matches!(
                FaerBackend.least_squares(&ones_x, 2, 3, &short_y[..1], &mut ws),
                Err(StatsError::Shape { .. })
            ),
            "a genuinely mismatched response is still a shape error"
        );
        let fit =
            FaerBackend.min_norm_least_squares(&short_x, 2, 3, &short_y).expect("minimum norm");
        assert_eq!(fit.rank, 2);
        let expect = [1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0];
        for (got, want) in fit.coefficients.iter().zip(expect) {
            assert!((got - want).abs() < 1e-10, "{got} vs {want}");
        }
        assert!(fit.rss < 1e-18, "rss {}", fit.rss);
    }
}

#[cfg(test)]
mod scale_tests {
    use super::*;

    #[test]
    fn faer_solves_an_extreme_response_without_overflowing_the_qr_rhs() {
        let fit = FaerBackend
            .least_squares(
                &[2.0, 2.0],
                2,
                1,
                &[1.4e308, 1.4e308],
                &mut LeastSquaresWorkspace::default(),
            )
            .unwrap();
        assert_eq!(fit.coefficients, [7e307]);
        assert_eq!(fit.rss.abs().to_bits(), 0.0_f64.to_bits());
        assert!(
            FaerBackend
                .least_squares(
                    &[1e-310, 1e-310],
                    2,
                    1,
                    &[1.0, 1.0],
                    &mut LeastSquaresWorkspace::default(),
                )
                .is_err()
        );
    }
}
