//! Public lagged PCMCI algorithm.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::{LaggedFrame, TimeSeriesData};
use antecedent_graph::TemporalGraphReview;
use antecedent_stats::FdrAdjustment;

use crate::constraints::KnowledgeScope;
use crate::engine::{DiscoveryWorkspace, PcmciEngine};
use crate::error::DiscoveryError;
use crate::evidence::{
    fdr_family_size, graph_evidence_from_scored_with_sepsets, threshold_scored_links,
};
use crate::pcmci_family::pcmci_family_builders;
use crate::result::{AlgorithmRecord, DagDiscoveryResult};

/// Lagged PCMCI discovery algorithm.
#[derive(Clone, Debug)]
pub struct Pcmci {
    /// Shared PCMCI engine (crate-private; use builders / [`Self::engine`]).
    pub(crate) engine: PcmciEngine,
    /// Multiple-testing adjustment over the MCI family (`None` = off).
    pub fdr: Option<FdrAdjustment>,
}

impl Default for Pcmci {
    fn default() -> Self {
        Self::new()
    }
}

impl Pcmci {
    /// Default PCMCI (BH FDR on, alpha 0.05).
    #[must_use]
    pub fn new() -> Self {
        Self { engine: PcmciEngine::new(), fdr: Some(FdrAdjustment::bh()) }
    }

    pcmci_family_builders!();

    /// Run lagged PCMCI on `variables` in `data`.
    ///
    /// MCI scores the full constrained candidate family (all allowed
    /// `(X_{t−τ}, Y_t)` pairs); PC parent sets supply conditioning only. When
    /// FDR is set, that family is adjusted, then alpha retains links.
    ///
    /// # Errors
    ///
    /// Propagates engine / data failures.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DiscoverTemporal route, which runs this kernel function with the same inputs"
    )]
    pub fn run(
        &self,
        data: &TimeSeriesData,
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DagDiscoveryResult, DiscoveryError> {
        self.run_kernel(data, variables, workspace, ctx)
    }

    #[doc(hidden)]
    pub fn run_kernel(
        &self,
        data: &TimeSeriesData,
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DagDiscoveryResult, DiscoveryError> {
        self.check_background_knowledge(variables)?;
        let frame = LaggedFrame::from_series(
            data,
            variables,
            self.engine.frame_depth()?,
            &ctx.kernel_policy,
        )?;
        self.run_with(&frame, variables, workspace, ctx)
    }

    /// Run lagged PCMCI over the units of a panel: every unit's lag windows are built inside
    /// that unit and the rows are pooled (see [`PcmciEngine::run_pc_mci_panel`]).
    ///
    /// # Errors
    ///
    /// Propagates engine / data failures.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DiscoverTemporal route, which runs this kernel function with the same inputs"
    )]
    pub fn run_panel(
        &self,
        units: &[TimeSeriesData],
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DagDiscoveryResult, DiscoveryError> {
        self.run_panel_kernel(units, variables, workspace, ctx)
    }

    #[doc(hidden)]
    pub fn run_panel_kernel(
        &self,
        units: &[TimeSeriesData],
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DagDiscoveryResult, DiscoveryError> {
        self.check_background_knowledge(variables)?;
        let frame = LaggedFrame::from_panel(
            units,
            variables,
            self.engine.frame_depth()?,
            &ctx.kernel_policy,
        )?;
        self.run_with(&frame, variables, workspace, ctx)
    }

    fn check_background_knowledge(&self, variables: &[VariableId]) -> Result<(), DiscoveryError> {
        self.engine.constraints.validate_temporal_ci_options()?;
        self.engine
            .constraints
            .check_background_knowledge(KnowledgeScope::Lagged, variables)
            .map_err(DiscoveryError::Knowledge)
    }

    fn run_with(
        &self,
        frame: &LaggedFrame,
        variables: &[VariableId],
        workspace: &mut DiscoveryWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DagDiscoveryResult, DiscoveryError> {
        if self.engine.constraints.temporal.min_lag.is_contemporaneous() {
            return Err(DiscoveryError::unsupported(
                "Pcmci requires min_lag >= 1 (lagged-only); contemporaneous links need \
                 PcmciPlus, which supplies collider/Meek orientation instead of cycle-race \
                 tiebreaking",
            ));
        }
        crate::ci::ensure_ci_decisions_meaningful(
            &*self.engine.ci,
            self.engine.constraints.significance,
            frame.n_effective(),
            self.engine.constraints.alpha,
            self.fdr.is_some(),
        )?;
        let mut result = self.engine.run_pc_mci_on_frame(frame, variables, workspace, ctx)?;
        let alpha = self.engine.constraints.alpha;

        let links: Vec<_> = result.evidence.links.iter().copied().collect();
        let fdr_diagnostic = crate::ci::fdr_resolution_diagnostic(
            &*self.engine.ci,
            self.engine.constraints.significance,
            frame.n_effective(),
            alpha,
            fdr_family_size(&links, self.fdr),
        );
        let scored = self
            .engine
            .constraints
            .with_required_links(threshold_scored_links(links.clone(), self.fdr, alpha), &links);
        result.diagnostics.extend(fdr_diagnostic);

        result.evidence = graph_evidence_from_scored_with_sepsets(scored, &result.sepsets)?;
        result.algorithm = AlgorithmRecord {
            id: Arc::from("pcmci"),
            config: Arc::from(format!(
                "alpha={},max_lag={},fdr={:?}{}",
                alpha,
                self.engine.constraints.temporal.max_lag.raw(),
                self.fdr,
                self.engine.constraints.knowledge_config()
            )),
        };
        result.review = TemporalGraphReview::from_graph(
            result.evidence.graph.clone(),
            result.algorithm.id.clone(),
        );
        result.performance.links_retained = result.evidence.links.len() as u64;
        Ok(result)
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    reason = "calibration tests cast small non-negative simulation indices and counts, which fit their targets"
)]
mod calibration_tests {
    use super::*;
    use antecedent_core::{
        CausalSchemaBuilder, Lag, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
    };
    use antecedent_data::{
        Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
        ValidityBitmap,
    };

    use crate::constraints::{DiscoveryConstraints, TemporalConstraints};

    fn next_gauss(rng: &mut antecedent_core::CausalRng) -> f64 {
        antecedent_kernels::standard_normal(rng)
    }

    fn independent_noise_series(n_vars: usize, n_obs: usize, seed: u64) -> TimeSeriesData {
        let mut b = CausalSchemaBuilder::new();
        for i in 0..n_vars {
            b.add_variable(
                format!("v{i}"),
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        }
        let schema = b.build().unwrap();
        let mut state = antecedent_core::CausalRng::from_seed(seed);
        let owned: Vec<OwnedColumn> = (0..n_vars)
            .map(|i| {
                let vals: Vec<f64> = (0..n_obs).map(|_| next_gauss(&mut state)).collect();
                OwnedColumn::Float64(
                    Float64Column::new(
                        VariableId::from_raw(i as u32),
                        Arc::from(vals),
                        ValidityBitmap::all_valid(n_obs),
                    )
                    .unwrap(),
                )
            })
            .collect();
        let storage = OwnedColumnarStorage::try_new(schema, owned, None, None).unwrap();
        TimeSeriesData::try_new(
            storage,
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n_obs },
        )
        .unwrap()
    }

    fn planted_lag1_series(n_obs: usize, seed: u64) -> (TimeSeriesData, Vec<VariableId>) {
        // Y_t = 0.7 X_{t-1} + ε; X_t = η (independent noise).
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
        let mut state = antecedent_core::CausalRng::from_seed(seed);
        let mut x = vec![0.0; n_obs];
        let mut y = vec![0.0; n_obs];
        for t in 0..n_obs {
            x[t] = next_gauss(&mut state);
            if t == 0 {
                y[t] = next_gauss(&mut state);
            } else {
                y[t] = 0.7 * x[t - 1] + 0.5 * next_gauss(&mut state);
            }
        }
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(0),
                    Arc::from(x),
                    ValidityBitmap::all_valid(n_obs),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(1),
                    Arc::from(y),
                    ValidityBitmap::all_valid(n_obs),
                )
                .unwrap(),
            ),
        ];
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        let data = TimeSeriesData::try_new(
            storage,
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n_obs },
        )
        .unwrap();
        (data, vec![VariableId::from_raw(0), VariableId::from_raw(1)])
    }

    /// A permutation test with 49 replicates cannot report p below 0.02, while BH over the
    /// 8-link family keeps a lone link only at p <= 0.05/8. The strong planted link then
    /// vanishes; the result must say why instead of looking like evidence of no links.
    #[test]
    fn block_resolution_uses_lag_aligned_and_complete_case_rows() {
        let constraints = DiscoveryConstraints {
            temporal: TemporalConstraints { max_lag: Lag::from_raw(1), min_lag: Lag::from_raw(1) },
            alpha: 0.2,
            significance: antecedent_stats::SignificanceMethod::BlockShuffle {
                replicates: 49,
                block_size: 50,
            },
            ..DiscoveryConstraints::default()
        };
        let run = Pcmci::new().with_fdr(false).with_constraints(constraints);
        let ctx = ExecutionContext::for_tests(3);
        let (short, vars) = planted_lag1_series(102, 7);
        // The raw series has three blocks, but the 100 aligned rows have only
        // two arrangements, so alpha=0.2 cannot resolve a rejection.
        let error =
            run.run_kernel(&short, &vars, &mut DiscoveryWorkspace::default(), &ctx).unwrap_err();
        assert!(error.to_string().contains("smallest attainable p-value"), "{error}");

        let (long, _) = planted_lag1_series(500, 7);
        let table = antecedent_data::TabularData::new(long.storage().clone())
            .with_analysis_mask(ValidityBitmap::from_bools(
                &(0..500).map(|row| row < 102).collect::<Vec<_>>(),
            ))
            .unwrap();
        let masked =
            TimeSeriesData::try_new(table.storage().clone(), long.time_index().clone()).unwrap();
        // The full frame resolves alpha, but each complete-case test still
        // has only the first 100 aligned rows and must be refused as well.
        let error =
            run.run_kernel(&masked, &vars, &mut DiscoveryWorkspace::default(), &ctx).unwrap_err();
        assert!(error.to_string().contains("smallest attainable p-value"), "{error}");
    }

    #[test]
    fn fdr_beyond_permutation_resolution_is_reported() {
        let (data, vars) = planted_lag1_series(200, 7);
        let constraints = DiscoveryConstraints {
            temporal: TemporalConstraints { max_lag: Lag::from_raw(2), min_lag: Lag::from_raw(1) },
            significance: antecedent_stats::SignificanceMethod::BlockShuffle {
                replicates: 49,
                block_size: 1,
            },
            ..DiscoveryConstraints::default()
        };
        let code = "ci.fdr_resolution";
        let mut ws = DiscoveryWorkspace::default();
        let ctx = ExecutionContext::for_tests(3);
        let with_fdr = Pcmci::new().with_constraints(constraints.clone());
        let result = with_fdr.run_kernel(&data, &vars, &mut ws, &ctx).unwrap();
        assert!(
            result.diagnostics.iter().any(|d| d.code.as_ref() == code),
            "{:?}",
            result.diagnostics
        );
        let without = Pcmci::new().with_fdr(false).with_constraints(constraints);
        let result = without.run_kernel(&data, &vars, &mut ws, &ctx).unwrap();
        assert!(!result.diagnostics.iter().any(|d| d.code.as_ref() == code));
    }

    /// Independent noise series: PCMCI link retention rate should track α.
    ///
    /// Candidate family size = `n_vars²` · (`max_lag−min_lag+1`) − `n_vars` (skip self@0 when
    /// lag0 allowed; here `min_lag=1` so family = `n_vars²` · `n_lags`). FDR off so alpha is
    /// the sole threshold. Band: ±4 MC SE of Bernoulli(α) plus floor/ceiling.
    #[test]
    #[ignore = "measurement: run via assurance/measurement.sh"]
    fn pcmci_null_fpr_near_alpha() {
        const N_VARS: usize = 3;
        const N_OBS: usize = 300;
        const N_SIM: u32 = 40;
        const ALPHA: f64 = 0.05;
        const MAX_LAG: u32 = 1;
        let constraints = DiscoveryConstraints {
            temporal: TemporalConstraints {
                max_lag: Lag::from_raw(MAX_LAG),
                min_lag: Lag::from_raw(1),
            },
            alpha: ALPHA,
            max_cond_size: 1,
            ..DiscoveryConstraints::default()
        };
        let pcmci = Pcmci::new().with_fdr(false).with_constraints(constraints.clone());
        let vars: Vec<VariableId> = (0..N_VARS as u32).map(VariableId::from_raw).collect();
        let mut family = 0u32;
        for &t in &vars {
            family += constraints.candidate_sources(&vars, t).len() as u32;
        }
        let mut retained = 0u32;
        let mut total = 0u32;
        for s in 0..N_SIM {
            let data = independent_noise_series(N_VARS, N_OBS, 11_000 + u64::from(s));
            let mut ws = DiscoveryWorkspace::default();
            let ctx = ExecutionContext::for_tests(200 + u64::from(s));
            let result = pcmci.run_kernel(&data, &vars, &mut ws, &ctx).unwrap();
            retained += result.evidence.links.len() as u32;
            total += family;
        }
        let rate = f64::from(retained) / f64::from(total);
        let se = (ALPHA * (1.0 - ALPHA) / f64::from(total)).sqrt();
        // PCMCI MCI can be slightly conservative under iid noise; allow floor 0.01.
        let lo = (ALPHA - 4.0 * se).max(0.01);
        let hi = (ALPHA + 4.0 * se).min(0.12);
        assert!(
            rate >= lo && rate <= hi,
            "PCMCI null link rate={rate:.3} outside [{lo:.3}, {hi:.3}] \
             ({retained}/{total}; α={ALPHA})"
        );
    }

    /// A panel of short units pools each unit's own lag windows: the planted X→Y@lag1 link is
    /// recovered from rows no single 60-step unit could support alone, and the pooled frame has
    /// exactly the per-unit effective rows (no window crosses a unit boundary).
    #[test]
    fn pcmci_panel_pools_per_unit_lag_windows() {
        const UNITS: u64 = 6;
        const N_OBS: usize = 60;
        let constraints = DiscoveryConstraints {
            temporal: TemporalConstraints { max_lag: Lag::from_raw(1), min_lag: Lag::from_raw(1) },
            alpha: 0.05,
            max_cond_size: 1,
            ..DiscoveryConstraints::default()
        };
        let pcmci = Pcmci::new().with_fdr(false).with_constraints(constraints);
        let mut units = Vec::new();
        let mut vars = Vec::new();
        for u in 0..UNITS {
            let (data, v) = planted_lag1_series(N_OBS, 13_000 + u);
            units.push(data);
            vars = v;
        }
        let mut ws = DiscoveryWorkspace::default();
        let ctx = ExecutionContext::for_tests(400);
        let result = pcmci.run_panel_kernel(&units, &vars, &mut ws, &ctx).unwrap();
        assert!(result.evidence.links.iter().any(|s| {
            s.link.source == VariableId::from_raw(0)
                && s.link.target == VariableId::from_raw(1)
                && s.link.source_lag.raw() == 1
        }));
        // PC and MCI share one frame of depth 2·max_lag: every unit loses 2 rows, none more.
        let expected_rows = UNITS as usize * (N_OBS - 2);
        assert_eq!(
            result.performance.lagged_frame_bytes,
            (expected_rows * vars.len() * 3 * std::mem::size_of::<f64>()) as u64
        );
    }

    /// Light power check: planted X→Y@lag1 recovered often under moderate SNR.
    #[test]
    #[ignore = "measurement: run via assurance/measurement.sh"]
    fn pcmci_planted_lag1_power() {
        const N_SIM: u32 = 30;
        const N_OBS: usize = 250;
        let constraints = DiscoveryConstraints {
            temporal: TemporalConstraints { max_lag: Lag::from_raw(1), min_lag: Lag::from_raw(1) },
            alpha: 0.05,
            max_cond_size: 1,
            ..DiscoveryConstraints::default()
        };
        let pcmci = Pcmci::new().with_fdr(false).with_constraints(constraints);
        let mut hits = 0u32;
        for s in 0..N_SIM {
            let (data, vars) = planted_lag1_series(N_OBS, 12_000 + u64::from(s));
            let mut ws = DiscoveryWorkspace::default();
            let ctx = ExecutionContext::for_tests(300 + u64::from(s));
            let result = pcmci.run_kernel(&data, &vars, &mut ws, &ctx).unwrap();
            let has = result.evidence.links.iter().any(|s| {
                s.link.source == VariableId::from_raw(0)
                    && s.link.target == VariableId::from_raw(1)
                    && s.link.source_lag.raw() == 1
            });
            if has {
                hits += 1;
            }
        }
        let power = f64::from(hits) / f64::from(N_SIM);
        // SNR ≈ 0.7 / 0.5; expect high recovery. Floor 0.70 allows MC noise at N=30.
        assert!(
            power >= 0.70,
            "PCMCI planted lag-1 power={power:.2} ({hits}/{N_SIM}); expected ≥0.70"
        );
    }
}

#[cfg(test)]
mod constraint_validation_tests {
    use super::*;
    use antecedent_core::{
        CausalSchemaBuilder, Lag, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
    };
    use antecedent_data::{
        Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
        ValidityBitmap,
    };

    use crate::constraints::{DiscoveryConstraints, TemporalConstraints};

    fn tiny_series() -> (TimeSeriesData, Vec<VariableId>) {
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
        let schema = b.build().unwrap();
        let n = 5;
        let vals: Vec<f64> = vec![0.0, 1.0, 0.5, -0.5, 0.2];
        let cols = vec![OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(0),
                Arc::from(vals),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        )];
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        let data = TimeSeriesData::try_new(
            storage,
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
        )
        .unwrap();
        (data, vec![VariableId::from_raw(0)])
    }

    /// `Pcmci` has no collider/Meek orientation machinery — that's `PcmciPlus`. A
    /// contemporaneous `min_lag=0` would otherwise let both `(X→Y)` and `(Y→X)` reach the
    /// `TemporalDag` as separate candidates, with the loser silently dropped as a cycle
    /// (order-dependent) before alpha/FDR even runs. Reject the configuration instead.
    #[test]
    fn contemporaneous_min_lag_is_rejected() {
        let (data, vars) = tiny_series();
        let constraints = DiscoveryConstraints {
            temporal: TemporalConstraints {
                max_lag: Lag::from_raw(1),
                min_lag: Lag::CONTEMPORANEOUS,
            },
            ..DiscoveryConstraints::default()
        };
        let pcmci = Pcmci::new().with_constraints(constraints);
        let mut ws = DiscoveryWorkspace::default();
        let ctx = ExecutionContext::for_tests(1);
        let err = pcmci.run_kernel(&data, &vars, &mut ws, &ctx).unwrap_err();
        assert!(
            matches!(err, DiscoveryError::Unsupported { .. }),
            "expected DiscoveryError::Unsupported, got {err:?}"
        );
    }
}

#[cfg(test)]
#[path = "pcmci_oracle_tests.rs"]
mod oracle_tests;
