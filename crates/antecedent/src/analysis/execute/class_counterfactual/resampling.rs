//! Population-level counterfactual resampling and its admission lease.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{Case, CausalError, CounterfactualProcedure, ExecutionContext, Table, invalid_query};
use crate::counterfactual_id::CounterfactualIdDraws;
use antecedent_core::CausalRng;
use antecedent_estimate::RowResampling;
use antecedent_expr::ExactDiscreteLaw;

/// Stream key of the frequentist replicates.
const FREQUENTIST_STREAM: u64 = 0x0CF1_C1A5;
/// Stream key of the Bayesian-bootstrap draws.
const BAYESIAN_STREAM: u64 = 0x0CF1_BA7E;

// Admission covers the nested matrix headers and values, plus the peak row
// weights and block-weight vector. The lease travels with the matrix.
pub(super) fn admit_counterfactual_resamples(
    ctx: &ExecutionContext,
    draws: usize,
    width: usize,
    rows: usize,
) -> Result<antecedent_core::execution::AdmissionLease, CausalError> {
    let bytes = draws
        .checked_mul(width)
        .and_then(|n| n.checked_mul(std::mem::size_of::<f64>()))
        .and_then(|n| {
            draws
                .checked_mul(std::mem::size_of::<Vec<f64>>())
                .and_then(|headers| n.checked_add(headers))
        })
        .and_then(|n| {
            rows.checked_mul(2 * std::mem::size_of::<f64>())
                .and_then(|scratch| n.checked_add(scratch))
        })
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| CausalError::Resource {
            message: "counterfactual resample size overflow".into(),
        })?;
    ctx.acquire_admission(0, bytes).map_err(|error| match error {
        antecedent_core::execution::AdmissionError::Cancelled => {
            CausalError::Cancelled { stage: super::super::super::stage::STAGE_UNCERTAINTY }
        }
        other => {
            CausalError::Resource { message: format!("counterfactual resample admission: {other}") }
        }
    })
}

// Fields drop in declaration order: release the matrix before its admission.
pub(super) struct AdmittedCounterfactualMatrix {
    pub(super) matrix: Vec<Vec<f64>>,
    _lease: antecedent_core::execution::AdmissionLease,
}

/// What the resampling of the identified functional produced.
pub(super) enum Resampled {
    /// Point only.
    None,
    /// Bootstrap replicates: one row of case values per successful replicate.
    Replicates { held: AdmittedCounterfactualMatrix, failed: u32, requested: u32 },
    /// Bayesian-bootstrap draws: one row of case values per draw.
    Draws { held: AdmittedCounterfactualMatrix },
}

/// How one Bayesian-bootstrap draw puts its Dirichlet weight on the table's cells, derived from
/// the study's row resampling.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum CellWeights {
    /// The rows are exchangeable ([`RowResampling::Rows`]): the Dirichlet(1, ..., 1) row
    /// weights summed by cell are independent `Gamma(count, 1)` masses, one per occupied cell
    /// (Dirichlet aggregation), so a draw is one gamma per occupied cell and the normalized
    /// masses are `Dirichlet(counts)`, the law the row weights put on the cells.
    Cells {
        /// Observed rows of every cell, in cell order.
        counts: Vec<u64>,
    },
    /// Blocks of consecutive rows share one weight ([`RowResampling::SeriesBlocks`],
    /// [`RowResampling::WindowBlocks`]): cells are not exchangeable across blocks, so the draw
    /// keeps its row weights and sums them by cell.
    Blocks {
        /// Rows per block.
        length: usize,
    },
}

impl CellWeights {
    /// The cell weighting of `resampling` on `table`.
    pub(super) fn of(
        resampling: RowResampling,
        table: &Table,
        ctx: &ExecutionContext,
    ) -> Result<Self, CausalError> {
        Ok(match resampling {
            RowResampling::Rows => {
                Self::Cells { counts: table.counts(&vec![1.0; table.cells.len()], ctx)? }
            }
            RowResampling::SeriesBlocks | RowResampling::WindowBlocks { .. } => Self::Blocks {
                length: antecedent_data::circular_block_length(1, table.cells.len()),
            },
        })
    }

    /// One draw's unnormalized mass on every cell.
    #[allow(clippy::cast_precision_loss, reason = "cell counts are far below 2^53")]
    pub(super) fn draw(&self, table: &Table, rng: &mut CausalRng) -> Vec<f64> {
        match self {
            Self::Cells { counts } => counts
                .iter()
                .map(|&count| {
                    if count == 0 {
                        0.0
                    } else {
                        antecedent_kernels::sample_gamma(count as f64, 1.0, rng)
                    }
                })
                .collect(),
            Self::Blocks { length } => {
                table.row_mass(&super::super::temporal_attribution::block_dirichlet_row_weights(
                    table.cells.len(),
                    *length,
                    rng,
                ))
            }
        }
    }
}

/// The identified functionals of every case, each compiled once to be evaluated on the laws of
/// many resamples.
pub(super) struct CompiledCases<'c> {
    draws: Vec<Vec<CounterfactualIdDraws<'c>>>,
}

impl<'c> CompiledCases<'c> {
    pub(super) fn new(cases: &'c [Case]) -> Self {
        Self {
            draws: cases
                .iter()
                .map(|case| case.prepared.iter().map(|prepared| prepared.compile_draws()).collect())
                .collect(),
        }
    }

    /// Values of every case's functional on `law`, laid out as [`super::case_values`] lays them
    /// and equal to them bit for bit.
    pub(super) fn values(
        &self,
        law: &ExactDiscreteLaw,
        ctx: &ExecutionContext,
    ) -> Result<Vec<f64>, CausalError> {
        let mut values = Vec::with_capacity(self.draws.iter().map(Vec::len).sum());
        for case in &self.draws {
            for draws in case {
                values.push(draws.effect(law, ctx)?.ok_or_else(|| {
                    invalid_query("the outcome levels are not numeric; the contrast has no value")
                })?);
            }
        }
        Ok(values)
    }
}

impl super::super::Study {
    /// Which outcomes publish the exact posterior mean (ADR 0037): the draws are
    /// `Dirichlet(counts)` on the cells (Bayesian inference over exchangeable rows) and every
    /// case's derivation of the outcome is neutral under it, so the posterior mean is the
    /// pooled value on the empirical law. One flag per outcome, in the query's order.
    pub(super) fn exact_posterior_means(
        &self,
        cases: &[Case],
        width: usize,
    ) -> Result<Vec<bool>, CausalError> {
        let dirichlet_cells =
            matches!(
                CounterfactualProcedure::for_inference(&self.settings.inference)?,
                CounterfactualProcedure::DirichletRowWeights { .. }
            ) && matches!(self.functional_row_resampling()?.0, RowResampling::Rows);
        Ok((0..width)
            .map(|outcome| {
                dirichlet_cells
                    && cases.iter().all(|case| {
                        case.prepared
                            .get(outcome)
                            .is_some_and(|prepared| prepared.derivation().neutral_under_dirichlet())
                    })
            })
            .collect())
    }

    /// Resample the identified functionals: a row bootstrap or a Dirichlet-weighted bootstrap.
    ///
    /// Every resample evaluates the functionals compiled once, under one publication of the
    /// evaluation unit for all of them.
    ///
    /// A point-only run ([`ExecutionContext::point_only`]) takes no resample whenever the point
    /// does not read one: the bootstrap's point is the pooled value on the empirical law, and
    /// so is the Bayesian point of outcomes whose posterior mean is `exact` (ADR 0037).
    pub(super) fn resample_counterfactual(
        &self,
        table: &Table,
        cases: &[Case],
        exact: &[bool],
        ctx: &ExecutionContext,
    ) -> Result<Resampled, CausalError> {
        let procedure = CounterfactualProcedure::for_inference(&self.settings.inference)?;
        let dirichlet = matches!(procedure, CounterfactualProcedure::DirichletRowWeights { .. });
        if (!dirichlet && self.settings.bootstrap_replicates == 0)
            || (ctx.point_only() && (!dirichlet || exact.iter().all(|&exact| exact)))
        {
            return Ok(Resampled::None);
        }
        let canonical: Vec<String> = cases
            .iter()
            .flat_map(|case| case.prepared.iter().map(|p| p.derivation().canonical_text()))
            .collect();
        let (_scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::CounterfactualIdEvaluation,
            "PreparedCounterfactualId::evaluate",
            crate::analysis::supplied_terminal::rendered_question(
                "antecedent.counterfactual_id.evaluate_resamples.v1",
                &[&canonical, &procedure, &self.settings.bootstrap_replicates],
            ),
        )?;
        publication.finish(self.resample_compiled(table, cases, &procedure, ctx))
    }

    fn resample_compiled(
        &self,
        table: &Table,
        cases: &[Case],
        procedure: &CounterfactualProcedure,
        ctx: &ExecutionContext,
    ) -> Result<Resampled, CausalError> {
        let rows = table.cells.len();
        let (resampling, _) = self.functional_row_resampling()?;
        let block = match resampling {
            RowResampling::Rows => None,
            RowResampling::SeriesBlocks | RowResampling::WindowBlocks { .. } => {
                Some(antecedent_data::circular_block_length(1, rows))
            }
        };
        let cancelled =
            || CausalError::Cancelled { stage: super::super::super::stage::STAGE_UNCERTAINTY };
        let compiled = CompiledCases::new(cases);
        let width = cases
            .iter()
            .try_fold(0usize, |n, case| n.checked_add(case.prepared.len()))
            .ok_or_else(|| CausalError::Resource {
                message: "counterfactual resample width overflow".into(),
            })?;
        if let CounterfactualProcedure::DirichletRowWeights { draws } = *procedure {
            let lease = admit_counterfactual_resamples(ctx, draws, width, rows)?;
            let weights = CellWeights::of(resampling, table, ctx)?;
            let mut rng =
                ctx.rng.stream_for(antecedent_core::StreamDomain::Attribution, BAYESIAN_STREAM);
            let mut matrix = Vec::with_capacity(draws);
            for _ in 0..draws {
                if ctx.cancellation.is_cancelled() {
                    return Err(cancelled());
                }
                let law = table.weighted_law(weights.draw(table, &mut rng), ctx)?;
                matrix.push(compiled.values(&law, ctx)?);
            }
            return Ok(Resampled::Draws {
                held: AdmittedCounterfactualMatrix { matrix, _lease: lease },
            });
        }
        if block.is_none() {
            super::super::gcm_bootstrap::require_subject_resampling(self.declared.sampling_design)?;
        }
        let requested = self.settings.bootstrap_replicates;
        let draws = usize::try_from(requested).map_err(|_| CausalError::Resource {
            message: "counterfactual replicate count overflow".into(),
        })?;
        let lease = admit_counterfactual_resamples(ctx, draws, width, rows)?;
        let mut matrix = Vec::with_capacity(draws);
        let mut failed = 0_u32;
        for replicate in 0..requested {
            if ctx.cancellation.is_cancelled() {
                return Err(cancelled());
            }
            let mut rng =
                super::super::gcm_bootstrap::replicate_stream(ctx, FREQUENTIST_STREAM, replicate);
            let counts = match block {
                None => super::super::gcm_bootstrap::bootstrap_counts(&mut rng, rows),
                Some(length) => super::super::temporal_attribution::block_bootstrap_counts(
                    rows, length, &mut rng,
                ),
            };
            let values = table
                .empirical_law(table.counts(&counts, ctx)?)
                .and_then(|law| compiled.values(&law, ctx));
            match values {
                Ok(values) => matrix.push(values),
                Err(_) if ctx.cancellation.is_cancelled() => return Err(cancelled()),
                Err(_) => failed += 1,
            }
        }
        Ok(Resampled::Replicates {
            held: AdmittedCounterfactualMatrix { matrix, _lease: lease },
            failed,
            requested,
        })
    }
}
