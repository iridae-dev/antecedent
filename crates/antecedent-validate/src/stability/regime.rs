//! Regime stability via RPCMCI block bootstrap.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent_core::{ExecutionContext, RegimeId, VariableId};
use antecedent_data::{TableView, TimeSeriesData};
use antecedent_discovery::{DiscoveryWorkspace, LaggedLink, RegimeAssignment, Rpcmci};

use crate::common::map_drawn_replicates;
use crate::error::ValidationError;

use super::pcmci_grid::{DiscoveryStabilityReport, report_from_counts};
use super::{gap_masking_constraints, gapped_block_bootstrap};

/// Per-regime link-frequency stability under fixed caller labels.
#[derive(Clone, Debug)]
pub struct RegimeStabilityReport {
    /// Per-regime discovery stability reports.
    pub per_regime: BTreeMap<RegimeId, DiscoveryStabilityReport>,
    /// Bootstrap replicates.
    pub replicates: u32,
    /// Moving-block length.
    pub block_size: usize,
}

/// Block-bootstrap regime stability around [`Rpcmci`] with fixed assignments.
#[derive(Clone, Debug)]
pub struct RegimeStability {
    /// RPCMCI configuration (`alternating_iters` should be 0 for fixed labels).
    pub rpcmci: Rpcmci,
    /// Caller-supplied regime labels (no unsupervised search).
    pub assignment: RegimeAssignment,
    /// Bootstrap replicates.
    pub replicates: u32,
    /// Block length.
    pub block_size: usize,
}

impl RegimeStability {
    /// Build with fixed assignment; forces `alternating_iters = 0`.
    #[must_use]
    pub fn new(rpcmci: Rpcmci, assignment: RegimeAssignment) -> Self {
        Self {
            rpcmci: rpcmci.with_alternating_iters(0),
            assignment,
            replicates: 10,
            block_size: 20,
        }
    }

    /// Run regime stability assessment.
    ///
    /// Bootstraps the series, re-applies the same regime labels, and re-runs RPCMCI. Only the
    /// default `yxz` CI `mask_type` drops the block-junction gap rows in every role; a partial
    /// mask is replaced by `yxz` on data with no missing or masked row (it selects nothing there).
    ///
    /// # Errors
    ///
    /// Length mismatch, empty configs, or discovery failures;
    /// [`ValidationError::NotApplicable`] for a partial CI `mask_type` on data with missing or
    /// masked rows.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DiscoveryValidation route, which runs this kernel function with the same inputs"
    )]
    pub fn run(
        &self,
        data: &TimeSeriesData,
        variables: &[VariableId],
        _workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<RegimeStabilityReport, ValidationError> {
        self.run_kernel(data, variables, _workspace, ctx)
    }

    #[doc(hidden)]
    pub fn run_kernel(
        &self,
        data: &TimeSeriesData,
        variables: &[VariableId],
        _workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<RegimeStabilityReport, ValidationError> {
        if self.replicates == 0 || self.block_size == 0 {
            return Err(ValidationError::NotApplicable {
                message: "regime stability requires positive replicates and block_size",
            });
        }
        if self.assignment.len() != data.row_count() {
            return Err(ValidationError::NotApplicable {
                message: "regime assignment length must match series length",
            });
        }
        if self.block_size >= data.row_count() {
            return Err(ValidationError::NotApplicable {
                message: "block-bootstrap stability requires block_size smaller than series length",
            });
        }
        let regimes = self.assignment.unique_regimes();
        let mut counts: BTreeMap<RegimeId, BTreeMap<LaggedLink, u32>> = BTreeMap::new();
        for &r in &regimes {
            counts.insert(r, BTreeMap::new());
        }
        let mut rng = ctx.rng.stream(crate::streams::STABILITY_REGIME);
        let mut index_scratch = Vec::new();
        // RPCMCI's nested PCMCI+ materializes lags up to twice its maximum lag: separate blocks
        // by that many missing rows so no lag window mixes two blocks, and so none straddles
        // two regimes at a junction (see `gapped_block_bootstrap`).
        let gap = 2 * self.rpcmci.pcmci_plus.engine().constraints.temporal.max_lag.raw() as usize;
        let pcmci_plus = &self.rpcmci.pcmci_plus;
        let rpcmci =
            match gap_masking_constraints(&pcmci_plus.engine().constraints, data, variables)? {
                Some(constraints) => self
                    .rpcmci
                    .clone()
                    .with_pcmci_plus(pcmci_plus.clone().with_constraints(constraints)),
                None => self.rpcmci.clone(),
            };
        // Replicates share one bootstrap stream, drawn in order here (with their re-mapped fixed
        // labels); the RPCMCI runs go to the pool and report which links each regime found.
        let found = map_drawn_replicates(
            ctx,
            self.replicates,
            |_| {
                let boot = gapped_block_bootstrap(
                    data,
                    self.block_size,
                    gap,
                    &mut rng,
                    &mut index_scratch,
                )?;
                // Re-apply fixed labels by mapping every position back to its original row's
                // regime (a separator row takes its predecessor's label; its values are missing
                // anyway).
                let boot_labels = boot
                    .source_rows
                    .iter()
                    .map(|&i| {
                        self.assignment.at(i).ok_or_else(|| {
                            ValidationError::estimation_msg(
                                "bootstrap index is outside the regime assignment",
                            )
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let assignment =
                    RegimeAssignment::try_new(boot_labels).map_err(ValidationError::from)?;
                Ok((boot.series, assignment))
            },
            DiscoveryWorkspace::default,
            |workspace, ctx, _r, (series, assignment)| {
                let result = rpcmci
                    .run_kernel(series, variables, assignment, workspace, ctx)
                    .map_err(ValidationError::from)?;
                let mut per_regime_links = Vec::new();
                for (idx, &(regime, _)) in result.graphs.graphs.iter().enumerate() {
                    let Some(per) = result.per_regime.get(idx) else {
                        continue;
                    };
                    per_regime_links.push((
                        regime,
                        per.evidence.links.iter().map(|s| s.link).collect::<Vec<_>>(),
                    ));
                }
                Ok(per_regime_links)
            },
        )?;
        for (regime, links) in found.into_iter().flatten() {
            let entry = counts.entry(regime).or_default();
            for link in links {
                *entry.entry(link).or_insert(0) += 1;
            }
        }
        let mut per_regime = BTreeMap::new();
        for (regime, c) in counts {
            per_regime.insert(regime, report_from_counts(c, self.replicates, self.block_size));
        }
        Ok(RegimeStabilityReport {
            per_regime,
            replicates: self.replicates,
            block_size: self.block_size,
        })
    }
}

#[cfg(test)]
mod tests {
    use antecedent_core::{
        CausalSchemaBuilder, ExecutionContext, Lag, MeasurementSpec, RoleHint, SmallRoleSet,
        ValueType, VariableId,
    };
    use antecedent_data::{
        Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
        TimeSeriesData, ValidityBitmap,
    };
    use antecedent_discovery::{
        CiMaskType, DiscoveryConstraints, DiscoveryWorkspace, PcmciPlus, TemporalConstraints,
        two_regime_half_split,
    };
    use std::sync::Arc;

    use super::*;
    use crate::stability::GAP_MASK_REFUSAL;

    fn two_regime_series(n: usize) -> (TimeSeriesData, Vec<VariableId>) {
        let mut b = CausalSchemaBuilder::new();
        for name in ["x", "y"] {
            b.add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        }
        let schema = b.build().unwrap();
        let mid = n / 2;
        let mut x = vec![0.0; n];
        let mut y = vec![0.0; n];
        for t in 1..n {
            x[t] = 0.5 * x[t - 1] + (t as f64 * 0.01).sin() * 0.1;
            if t < mid {
                y[t] = 0.8 * x[t - 1] + 0.2 * y[t - 1];
            } else {
                y[t] = -0.7 * x[t - 1] + 0.2 * y[t - 1];
            }
        }
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(0),
                    Arc::from(x),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(1),
                    Arc::from(y),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
        ];
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        let data = TimeSeriesData::try_new(
            storage,
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
        )
        .unwrap();
        (data, vec![VariableId::from_raw(0), VariableId::from_raw(1)])
    }

    #[test]
    fn regime_stability_runs_two_regimes() {
        let n = 200usize;
        let (data, vars) = two_regime_series(n);
        let assign = two_regime_half_split(n);
        let constraints = DiscoveryConstraints {
            temporal: TemporalConstraints { max_lag: Lag::from_raw(1), min_lag: Lag::from_raw(1) },
            max_cond_size: 1,
            alpha: 0.15,
            ..Default::default()
        };
        let rpcmci = Rpcmci::new()
            .with_pcmci_plus(PcmciPlus::new().with_fdr(false).with_constraints(constraints))
            .with_min_regime_len(40)
            .with_alternating_iters(0);
        let stab = RegimeStability { rpcmci, assignment: assign, replicates: 3, block_size: 25 };
        let mut ws = DiscoveryWorkspace::default();
        let ctx = ExecutionContext::for_tests(3);
        let report = stab.run_kernel(&data, &vars, &mut ws, &ctx).unwrap();
        assert_eq!(report.replicates, 3);
        assert!(!report.per_regime.is_empty());
    }

    #[test]
    fn partial_ci_mask_on_data_with_missing_rows_is_refused() {
        let n = 200usize;
        let (data, vars) = two_regime_series(n);
        // Same series with one missing outcome row.
        let cols: Vec<Vec<f64>> = vars
            .iter()
            .map(|&v| {
                let antecedent_data::ColumnView::Float64(c) = data.column(v).unwrap() else {
                    panic!("float64")
                };
                c.values.as_slice().to_vec()
            })
            .collect();
        let gappy = crate::test_support::series_with_missing(&cols, &[(1, 70)]);
        let mut constraints = DiscoveryConstraints {
            temporal: TemporalConstraints { max_lag: Lag::from_raw(1), min_lag: Lag::from_raw(1) },
            max_cond_size: 1,
            alpha: 0.15,
            ..Default::default()
        };
        constraints.mask_type = CiMaskType::Yx;
        let rpcmci = Rpcmci::new()
            .with_pcmci_plus(PcmciPlus::new().with_fdr(false).with_constraints(constraints))
            .with_min_regime_len(40)
            .with_alternating_iters(0);
        let stab = RegimeStability {
            rpcmci,
            assignment: two_regime_half_split(n),
            replicates: 2,
            block_size: 25,
        };
        let ctx = ExecutionContext::for_tests(3);
        let err =
            stab.run_kernel(&gappy, &vars, &mut DiscoveryWorkspace::default(), &ctx).unwrap_err();
        assert_eq!(err, ValidationError::NotApplicable { message: GAP_MASK_REFUSAL });
        // Complete data: the partial mask is replaced by yxz and the check runs.
        let report =
            stab.run_kernel(&data, &vars, &mut DiscoveryWorkspace::default(), &ctx).unwrap();
        assert_eq!(report.replicates, 2);
    }
}
