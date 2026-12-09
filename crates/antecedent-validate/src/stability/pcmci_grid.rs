//! PCMCI link-frequency stability and parameter grids.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent_core::{ExecutionContext, Lag, VariableId};
use antecedent_data::{TableView, TimeSeriesData};
use antecedent_discovery::{DiscoveryWorkspace, LaggedLink, Pcmci, ci_from_name};

use crate::common::map_drawn_replicates;
use crate::error::ValidationError;
use crate::stability::{gap_masking_constraints, gapped_block_bootstrap};

/// Stability frequency for one lagged link.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkStability {
    /// Link.
    pub link: LaggedLink,
    /// Fraction of bootstrap replicates / grid cells retaining the link.
    pub frequency: f64,
}

/// Report from discovery stability or parameter-sensitivity grids.
///
/// For [`BlockBootstrapStability`], `replicates` is the bootstrap count and
/// `block_size` is the moving-block length. For parameter sweeps
/// ([`AlphaThresholdSensitivity`], [`LagWindowSensitivity`], [`CiTestSensitivity`]),
/// `replicates` is the number of grid cells and `block_size` is `0`.
#[derive(Clone, Debug)]
pub struct DiscoveryStabilityReport {
    /// Per-link frequencies (links seen in ≥1 replicate / grid cell).
    pub frequencies: Arc<[LinkStability]>,
    /// Replicates run (bootstrap) or grid cell count (parameter sweeps).
    pub replicates: u32,
    /// Block size used (`0` for parameter sweeps).
    pub block_size: usize,
}

/// Block-bootstrap stability around a [`Pcmci`] configuration.
///
/// Blocks of `block_size` consecutive rows are resampled with replacement and joined; each
/// junction is followed by missing rows so that no lag window mixes two blocks (rebuilding lags on
/// the bare concatenation would pair outcomes with regressors from unrelated blocks and bias link
/// frequencies toward independence). The complete windows PCMCI keeps are therefore genuine
/// within-block windows, and the effective sample shrinks by the separators.
///
/// Only the default `yxz` CI `mask_type` drops the separator rows in every role. A partial mask
/// is replaced by `yxz` when the data has no missing or masked row (it selects nothing there),
/// and refused as [`ValidationError::NotApplicable`] otherwise.
#[derive(Clone, Debug)]
pub struct BlockBootstrapStability {
    /// PCMCI configuration to re-run.
    pub pcmci: Pcmci,
    /// Bootstrap replicates.
    pub replicates: u32,
    /// Block length.
    pub block_size: usize,
}

impl Default for BlockBootstrapStability {
    fn default() -> Self {
        Self::new()
    }
}

impl BlockBootstrapStability {
    /// Defaults: 20 replicates, block size 20.
    #[must_use]
    pub fn new() -> Self {
        Self { pcmci: Pcmci::new().with_fdr(false), replicates: 20, block_size: 20 }
    }

    /// Run stability assessment.
    ///
    /// # Errors
    ///
    /// Data or discovery failures; [`ValidationError::NotApplicable`] for a partial CI
    /// `mask_type` on data with missing or masked rows.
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
    ) -> Result<DiscoveryStabilityReport, ValidationError> {
        self.run_kernel(data, variables, _workspace, ctx)
    }

    #[doc(hidden)]
    pub fn run_kernel(
        &self,
        data: &TimeSeriesData,
        variables: &[VariableId],
        _workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DiscoveryStabilityReport, ValidationError> {
        if self.replicates == 0 || self.block_size == 0 {
            return Err(ValidationError::NotApplicable {
                message: "stability requires positive replicates and block_size",
            });
        }
        if self.block_size >= data.row_count() {
            return Err(ValidationError::NotApplicable {
                message: "block-bootstrap stability requires block_size smaller than series length",
            });
        }
        let mut counts: BTreeMap<LaggedLink, u32> = BTreeMap::new();
        let mut rng = ctx.rng.stream(crate::streams::STABILITY_PCMCI);
        let mut index_scratch = Vec::new();
        // PCMCI materializes lags up to twice its maximum lag; that is the separator width that
        // keeps every lag window inside one block (see `gapped_block_bootstrap`).
        let gap = 2 * self.pcmci.engine().constraints.temporal.max_lag.raw() as usize;
        let pcmci =
            match gap_masking_constraints(&self.pcmci.engine().constraints, data, variables)? {
                Some(constraints) => self.pcmci.clone().with_constraints(constraints),
                None => self.pcmci.clone(),
            };
        // Replicates share one bootstrap stream, drawn in order here; the discovery runs go to
        // the pool.
        let found = map_drawn_replicates(
            ctx,
            self.replicates,
            |_| gapped_block_bootstrap(data, self.block_size, gap, &mut rng, &mut index_scratch),
            DiscoveryWorkspace::default,
            |workspace, ctx, _r, boot| {
                let result = pcmci
                    .run_kernel(&boot.series, variables, workspace, ctx)
                    .map_err(ValidationError::from)?;
                Ok(result.evidence.links.iter().map(|s| s.link).collect::<Vec<_>>())
            },
        )?;
        for link in found.into_iter().flatten() {
            *counts.entry(link).or_insert(0) += 1;
        }
        Ok(report_from_counts(counts, self.replicates, self.block_size))
    }
}

/// Alpha-threshold sensitivity: re-run PCMCI across an `alpha` grid on the same data.
#[derive(Clone, Debug)]
pub struct AlphaThresholdSensitivity {
    /// Base PCMCI configuration (FDR, CI, `max_lag`, …).
    pub pcmci: Pcmci,
    /// Significance levels to sweep.
    pub alphas: Arc<[f64]>,
}

impl AlphaThresholdSensitivity {
    /// Build with a base config and alpha grid.
    #[must_use]
    pub fn new(pcmci: Pcmci, alphas: impl Into<Arc<[f64]>>) -> Self {
        Self { pcmci, alphas: alphas.into() }
    }

    /// Run the alpha grid.
    ///
    /// # Errors
    ///
    /// Empty/invalid grid, or discovery failures.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DiscoveryValidation route, which runs this kernel function with the same inputs"
    )]
    pub fn run(
        &self,
        data: &TimeSeriesData,
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DiscoveryStabilityReport, ValidationError> {
        self.run_kernel(data, variables, workspace, ctx)
    }

    #[doc(hidden)]
    pub fn run_kernel(
        &self,
        data: &TimeSeriesData,
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DiscoveryStabilityReport, ValidationError> {
        if self.alphas.is_empty() {
            return Err(ValidationError::NotApplicable {
                message: "alpha sensitivity requires a non-empty alphas grid",
            });
        }
        if self.alphas.iter().any(|&a| !(a > 0.0 && a <= 1.0)) {
            return Err(ValidationError::NotApplicable {
                message: "alpha sensitivity requires alphas in (0, 1]",
            });
        }
        let configs = self.alphas.iter().map(|&alpha| {
            let mut constraints = self.pcmci.engine().constraints.clone();
            constraints.alpha = alpha;
            self.pcmci.clone().with_constraints(constraints)
        });
        run_param_grid(configs, data, variables, workspace, ctx)
    }
}

/// Lag-window sensitivity: re-run PCMCI across a `max_lag` grid on the same data.
#[derive(Clone, Debug)]
pub struct LagWindowSensitivity {
    /// Base PCMCI configuration.
    pub pcmci: Pcmci,
    /// Maximum lags to sweep.
    pub max_lags: Arc<[u32]>,
}

impl LagWindowSensitivity {
    /// Build with a base config and max-lag grid.
    #[must_use]
    pub fn new(pcmci: Pcmci, max_lags: impl Into<Arc<[u32]>>) -> Self {
        Self { pcmci, max_lags: max_lags.into() }
    }

    /// Run the lag-window grid.
    ///
    /// # Errors
    ///
    /// Empty/invalid grid, or discovery failures.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DiscoveryValidation route, which runs this kernel function with the same inputs"
    )]
    pub fn run(
        &self,
        data: &TimeSeriesData,
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DiscoveryStabilityReport, ValidationError> {
        self.run_kernel(data, variables, workspace, ctx)
    }

    #[doc(hidden)]
    pub fn run_kernel(
        &self,
        data: &TimeSeriesData,
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DiscoveryStabilityReport, ValidationError> {
        if self.max_lags.is_empty() {
            return Err(ValidationError::NotApplicable {
                message: "lag-window sensitivity requires a non-empty max_lags grid",
            });
        }
        let min_lag = self.pcmci.engine().constraints.temporal.min_lag.raw();
        if self.max_lags.iter().any(|&m| m < min_lag) {
            return Err(ValidationError::NotApplicable {
                message: "lag-window sensitivity requires max_lag ≥ constraints.min_lag",
            });
        }
        let configs = self.max_lags.iter().map(|&max_lag| {
            let mut constraints = self.pcmci.engine().constraints.clone();
            constraints.temporal.max_lag = Lag::from_raw(max_lag);
            self.pcmci.clone().with_constraints(constraints)
        });
        run_param_grid(configs, data, variables, workspace, ctx)
    }
}

/// CI-test sensitivity: re-run PCMCI across named CI tests on the same data.
#[derive(Clone, Debug)]
pub struct CiTestSensitivity {
    /// Base PCMCI configuration (constraints / FDR fixed).
    pub pcmci: Pcmci,
    /// CI test names resolved via [`ci_from_name`].
    pub ci_names: Arc<[Arc<str>]>,
}

impl CiTestSensitivity {
    /// Build with a base config and CI name grid.
    #[must_use]
    pub fn new(pcmci: Pcmci, ci_names: impl Into<Arc<[Arc<str>]>>) -> Self {
        Self { pcmci, ci_names: ci_names.into() }
    }

    /// Run the CI-test grid.
    ///
    /// # Errors
    ///
    /// Empty grid, unknown CI name, or discovery failures.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DiscoveryValidation route, which runs this kernel function with the same inputs"
    )]
    pub fn run(
        &self,
        data: &TimeSeriesData,
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DiscoveryStabilityReport, ValidationError> {
        self.run_kernel(data, variables, workspace, ctx)
    }

    #[doc(hidden)]
    pub fn run_kernel(
        &self,
        data: &TimeSeriesData,
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DiscoveryStabilityReport, ValidationError> {
        if self.ci_names.is_empty() {
            return Err(ValidationError::NotApplicable {
                message: "CI-test sensitivity requires a non-empty ci_names grid",
            });
        }
        let mut configs = Vec::with_capacity(self.ci_names.len());
        for name in self.ci_names.iter() {
            let ci = ci_from_name(name).map_err(|_e| ValidationError::NotApplicable {
                message: "CI-test sensitivity: unknown or unsupported CI name",
            })?;
            configs.push(self.pcmci.clone().with_ci(ci));
        }
        run_param_grid(configs, data, variables, workspace, ctx)
    }
}

pub(crate) fn run_param_grid(
    configs: impl IntoIterator<Item = Pcmci>,
    data: &TimeSeriesData,
    variables: &[VariableId],
    workspace: &mut DiscoveryWorkspace,
    ctx: &ExecutionContext,
) -> Result<DiscoveryStabilityReport, ValidationError> {
    let mut counts: BTreeMap<LaggedLink, u32> = BTreeMap::new();
    let mut cells = 0u32;
    for pcmci in configs {
        cells = cells.saturating_add(1);
        let result =
            pcmci.run_kernel(data, variables, workspace, ctx).map_err(ValidationError::from)?;
        for s in result.evidence.links.iter() {
            *counts.entry(s.link).or_insert(0) += 1;
        }
    }
    if cells == 0 {
        return Err(ValidationError::NotApplicable {
            message: "parameter sensitivity grid produced zero cells",
        });
    }
    Ok(report_from_counts(counts, cells, 0))
}

pub(crate) fn report_from_counts(
    counts: BTreeMap<LaggedLink, u32>,
    replicates: u32,
    block_size: usize,
) -> DiscoveryStabilityReport {
    let mut frequencies = Vec::with_capacity(counts.len());
    for (link, c) in counts {
        frequencies.push(LinkStability { link, frequency: f64::from(c) / f64::from(replicates) });
    }
    frequencies.sort_by(|a, b| b.frequency.total_cmp(&a.frequency));
    DiscoveryStabilityReport { frequencies: Arc::from(frequencies), replicates, block_size }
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
        CiMaskType, DiscoveryConstraints, DiscoveryWorkspace, TemporalConstraints,
    };

    use super::*;
    use crate::stability::GAP_MASK_REFUSAL;
    use crate::test_support::series_with_missing;

    fn linked_series() -> (TimeSeriesData, Vec<VariableId>) {
        let n = 300usize;
        let mut b = CausalSchemaBuilder::new();
        b.add_variable(
            "x",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        b.add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        let schema = b.build().unwrap();
        let (x, y) = crate::test_support::driven_xy(n);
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

    fn base_pcmci() -> Pcmci {
        Pcmci::new().with_fdr(false).with_constraints(DiscoveryConstraints {
            temporal: TemporalConstraints { max_lag: Lag::from_raw(2), min_lag: Lag::from_raw(1) },
            max_cond_size: 1,
            alpha: 0.05,
            ..DiscoveryConstraints::default()
        })
    }

    fn true_link_freq(report: &DiscoveryStabilityReport) -> f64 {
        report
            .frequencies
            .iter()
            .find(|f| {
                f.link.source == VariableId::from_raw(0)
                    && f.link.target == VariableId::from_raw(1)
                    && f.link.source_lag.raw() == 1
            })
            .map_or(0.0, |f| f.frequency)
    }

    #[test]
    fn true_link_is_stable() {
        let (data, vars) = linked_series();
        let mut stab = BlockBootstrapStability::new();
        stab.replicates = 8;
        stab.block_size = 25;
        stab.pcmci = base_pcmci();
        let mut ws = DiscoveryWorkspace::default();
        let ctx = ExecutionContext::for_tests(5);
        let report = stab.run_kernel(&data, &vars, &mut ws, &ctx).unwrap();
        assert!(
            true_link_freq(&report) > 0.0,
            "expected true link to appear; report={:?}",
            report.frequencies
        );
    }

    /// Two independent white-noise series centred far from zero: a zero-filled block-junction gap
    /// row read as data is an extreme joint outlier that fabricates every cross link.
    fn independent_offset_series(n: usize) -> Vec<Vec<f64>> {
        let mut rng = ExecutionContext::for_tests(41).rng.stream(7);
        (0..2).map(|_| (0..n).map(|_| 100.0 + rng.next_f64()).collect()).collect()
    }

    fn masked_pcmci(mask_type: CiMaskType) -> Pcmci {
        let mut constraints = base_pcmci().engine().constraints.clone();
        constraints.mask_type = mask_type;
        base_pcmci().with_constraints(constraints)
    }

    fn sorted_frequencies(report: &DiscoveryStabilityReport) -> Vec<(LaggedLink, f64)> {
        let mut out: Vec<_> = report.frequencies.iter().map(|f| (f.link, f.frequency)).collect();
        out.sort_by_key(|(link, _)| *link);
        out
    }

    #[test]
    fn partial_ci_mask_does_not_let_gap_rows_into_the_test() {
        // Under mask_type `z` an empty conditioning set masks no column, so before the fix the
        // zero-filled separator rows entered every lag-0 marginal test as (0, 0) points and
        // fabricated cross links between independent series. On fully valid data a partial mask
        // changes nothing for the original analysis, so the bootstrap must run as under `yxz`.
        let data = series_with_missing(&independent_offset_series(240), &[]);
        let vars = vec![VariableId::from_raw(0), VariableId::from_raw(1)];
        let ctx = ExecutionContext::for_tests(5);
        let run = |mask_type| {
            let stab = BlockBootstrapStability {
                pcmci: masked_pcmci(mask_type),
                replicates: 6,
                block_size: 20,
            };
            stab.run_kernel(&data, &vars, &mut DiscoveryWorkspace::default(), &ctx)
                .map_err(|e| format!("{mask_type:?}: {e}"))
                .unwrap()
        };
        let full = run(CiMaskType::Yxz);
        for mask_type in [CiMaskType::Z, CiMaskType::Y, CiMaskType::X, CiMaskType::Yx] {
            assert_eq!(
                sorted_frequencies(&run(mask_type)),
                sorted_frequencies(&full),
                "mask_type {mask_type:?} let gap rows into a block-bootstrap replicate"
            );
        }
    }

    #[test]
    fn partial_ci_mask_on_data_with_missing_rows_is_refused() {
        // With genuinely missing rows a partial mask is part of the analysis; no single mask both
        // keeps it and drops the separator rows in every role, so the check refuses.
        let data = series_with_missing(&independent_offset_series(240), &[(0, 50)]);
        let vars = vec![VariableId::from_raw(0), VariableId::from_raw(1)];
        let ctx = ExecutionContext::for_tests(5);
        let stab = BlockBootstrapStability {
            pcmci: masked_pcmci(CiMaskType::Y),
            replicates: 2,
            block_size: 20,
        };
        let err =
            stab.run_kernel(&data, &vars, &mut DiscoveryWorkspace::default(), &ctx).unwrap_err();
        assert_eq!(err, ValidationError::NotApplicable { message: GAP_MASK_REFUSAL });
        let default_mask = BlockBootstrapStability { pcmci: base_pcmci(), ..stab };
        default_mask.run_kernel(&data, &vars, &mut DiscoveryWorkspace::default(), &ctx).unwrap();
    }

    #[test]
    fn alpha_threshold_retains_true_link() {
        let (data, vars) = linked_series();
        let sens = AlphaThresholdSensitivity::new(base_pcmci(), Arc::from([0.05f64, 0.1, 0.2]));
        let mut ws = DiscoveryWorkspace::default();
        let ctx = ExecutionContext::for_tests(5);
        let report = sens.run_kernel(&data, &vars, &mut ws, &ctx).unwrap();
        assert_eq!(report.replicates, 3);
        assert_eq!(report.block_size, 0);
        assert!(true_link_freq(&report) > 0.0);
    }

    #[test]
    fn lag_window_retains_true_link() {
        let (data, vars) = linked_series();
        let sens = LagWindowSensitivity::new(base_pcmci(), Arc::from([1u32, 2, 3]));
        let mut ws = DiscoveryWorkspace::default();
        let ctx = ExecutionContext::for_tests(5);
        let report = sens.run_kernel(&data, &vars, &mut ws, &ctx).unwrap();
        assert_eq!(report.replicates, 3);
        assert!(true_link_freq(&report) > 0.0);
    }

    #[test]
    fn ci_test_retains_true_link() {
        let (data, vars) = linked_series();
        let names: Arc<[Arc<str>]> =
            Arc::from([Arc::<str>::from("parcorr"), Arc::<str>::from("robust_parcorr")]);
        let sens = CiTestSensitivity::new(base_pcmci(), names);
        let mut ws = DiscoveryWorkspace::default();
        let ctx = ExecutionContext::for_tests(5);
        let report = sens.run_kernel(&data, &vars, &mut ws, &ctx).unwrap();
        assert_eq!(report.replicates, 2);
        assert!(true_link_freq(&report) > 0.0);
    }

    #[test]
    fn every_parameter_sensitivity_grid_retains_the_true_link() {
        let (data, vars) = linked_series();
        let mut ws = DiscoveryWorkspace::default();
        let ctx = ExecutionContext::for_tests(5);
        let names: Arc<[Arc<str>]> =
            Arc::from([Arc::<str>::from("parcorr"), Arc::<str>::from("robust_parcorr")]);
        // (sensitivity, report, grid cells)
        let cases = [
            (
                "alpha threshold",
                AlphaThresholdSensitivity::new(base_pcmci(), Arc::from([0.05f64, 0.1, 0.2]))
                    .run_kernel(&data, &vars, &mut ws, &ctx)
                    .unwrap(),
                3,
            ),
            (
                "lag window",
                LagWindowSensitivity::new(base_pcmci(), Arc::from([1u32, 2, 3]))
                    .run_kernel(&data, &vars, &mut ws, &ctx)
                    .unwrap(),
                3,
            ),
            (
                "ci test",
                CiTestSensitivity::new(base_pcmci(), names)
                    .run_kernel(&data, &vars, &mut ws, &ctx)
                    .unwrap(),
                2,
            ),
        ];
        for (name, report, cells) in cases {
            assert_eq!(report.replicates, cells, "{name}: one replicate per grid cell");
            assert_eq!(report.block_size, 0, "{name}: a parameter sweep has no block");
            assert!(true_link_freq(&report) > 0.0, "{name}: the true link is retained");
        }
    }

    #[test]
    fn empty_grids_not_applicable() {
        let (data, vars) = linked_series();
        let mut ws = DiscoveryWorkspace::default();
        let ctx = ExecutionContext::for_tests(5);
        assert!(matches!(
            AlphaThresholdSensitivity::new(base_pcmci(), Arc::from([]) as Arc<[f64]>)
                .run_kernel(&data, &vars, &mut ws, &ctx),
            Err(ValidationError::NotApplicable { .. })
        ));
        assert!(matches!(
            LagWindowSensitivity::new(base_pcmci(), Arc::from([]) as Arc<[u32]>)
                .run_kernel(&data, &vars, &mut ws, &ctx),
            Err(ValidationError::NotApplicable { .. })
        ));
        assert!(matches!(
            CiTestSensitivity::new(base_pcmci(), Arc::from([]) as Arc<[Arc<str>]>)
                .run_kernel(&data, &vars, &mut ws, &ctx),
            Err(ValidationError::NotApplicable { .. })
        ));
    }
}
