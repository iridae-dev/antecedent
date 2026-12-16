//! Refresh, refute and modality-specific entry points of a prepared handle.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::estimate::{ClickNotes, ClickScores, Rebound};
use super::prepare::Diagnostics;
use super::sealed::{SeriesCall, SeriesEntry};
use super::{
    PreparedExecution, PreparedModality, PreparedStudy, overlay_prepared_score_functional,
};
use crate::analysis::builder::{DataInput, RefuteSuite};
use crate::analysis::execute::Study;
use crate::analysis::helpers::{RefutationRun, project_for_ate_estimate};
use crate::analysis::route_guards::series_input;
use crate::analysis::stage::{STAGE_VALIDATE, StageClock};
use crate::error::CausalError;
use crate::inference::InferenceMode;
use crate::planner::RouteDefaults;
use crate::result::StudyResult;
use antecedent_core::{AverageEffectQuery, CausalQuery, ExecutionContext};
use antecedent_data::{PanelData, TableView, TabularData, TimeSeriesData};
use antecedent_estimate::{AipwAte, EstimationWorkspace};
use std::sync::Arc;
use std::time::Instant;

impl PreparedStudy {
    /// Requote retained declarations and data under new execution controls without fitting.
    ///
    /// # Errors
    /// Returns declaration, resource, or cancellation errors during preparation.
    pub fn reconfigure_execution(&self, ctx: &ExecutionContext) -> Result<Self, CausalError> {
        self.analysis.prepare_deferred_retaining(&self.plan, Diagnostics::Retained(self), ctx)
    }

    /// Branch onto compatible tabular observations without fitting.
    ///
    /// # Errors
    /// Returns schema, declaration, resource, or cancellation errors.
    pub fn rebind_data(
        &self,
        data: TabularData,
        ctx: &ExecutionContext,
    ) -> Result<Self, CausalError> {
        self.ensure_schema_compatible(&data)?;
        if let Some(design) = self.analysis.shared_batch_design.as_ref() {
            // An individual result from a batch is also a scalar prepared study. Its
            // materialization must see covariates and fold metadata for the new rows,
            // rather than the data-dependent design frozen on the original batch.
            let shared = Arc::new(design.rebind(&data)?);
            return self.rebind_batch_data(data, Some(shared), false, ctx);
        }
        self.rebind_input(DataInput::Tabular(data), ctx)
    }

    /// Bind a batch member and its shared design before materializing statistical state.
    pub(crate) fn rebind_batch_data(
        &self,
        data: TabularData,
        shared: Option<Arc<crate::analysis::batch::SharedBatchDesign>>,
        same_binding: bool,
        ctx: &ExecutionContext,
    ) -> Result<Self, CausalError> {
        self.ensure_schema_compatible(&data)?;
        let mut analysis = self.analysis.clone();
        analysis.data = DataInput::Tabular(data);
        analysis.shared_batch_design = shared;
        let diagnostics =
            if same_binding { Diagnostics::Retained(self) } else { Diagnostics::Evaluate };
        let mut next = analysis.prepare_deferred_retaining(&self.plan, diagnostics, ctx)?;
        next.retained = self.branch_retention();
        Ok(next)
    }

    /// The operation a branch rebound from this one offers to its own materialization: this
    /// branch's, when it owns one, else the one it was itself offered.
    fn branch_retention(&self) -> Option<Arc<super::RetainedBranch>> {
        if self.materialized {
            Some(Arc::new(super::RetainedBranch {
                execution: self.execution.clone(),
                // Only a checked mean ATE estimate publishes the table it builds; every other
                // route reads its frozen scores while it estimates.
                scored: self
                    .score_table
                    .as_ref()
                    .filter(|_| self.execution.aipw_operation().is_some())
                    .map(antecedent_estimate::ScoreTable::reads_shared_design),
            }))
        } else {
            self.retained.clone()
        }
    }

    /// Whether the branch already owns a materialized statistical operation.
    pub(crate) fn is_materialized(&self) -> bool {
        self.materialized
    }

    /// Requote unchanged batch observations, retaining only compatible statistical state.
    ///
    /// The batch checks seed equality before calling this operation. A physical backend or
    /// lowered-program change keeps the explicitly rebuilt deferred plan instead of using
    /// an operation sealed for a different execution strategy.
    pub(crate) fn requote_batch_execution(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<Self, CausalError> {
        let mut next = self.analysis.prepare_deferred_retaining(
            &self.plan,
            Diagnostics::Retained(self),
            ctx,
        )?;
        if self.materialized
            && self.plan.lowered_program_semantic_identity().is_some()
            && self.plan.lowered_program_semantic_identity()
                == next.plan.lowered_program_semantic_identity()
            && self.plan.binding() == next.plan.binding()
            && self.plan.choice.selected() == next.plan.choice.selected()
        {
            next.execution = self.execution.clone();
            next.score_table.clone_from(&self.score_table);
            next.materialized = true;
            next.program_cache = std::sync::OnceLock::new();
            next.contract_cache = std::sync::OnceLock::new();
            next.inspection_header = std::sync::OnceLock::new();
        } else {
            next.retained = self.branch_retention();
        }
        next.seal_inspection_metadata()?;
        Ok(next)
    }

    /// Branch onto compatible temporal observations without fitting.
    ///
    /// # Errors
    /// Returns schema, regularity, declaration, resource, or cancellation errors.
    pub fn rebind_series(
        &self,
        data: TimeSeriesData,
        ctx: &ExecutionContext,
    ) -> Result<Self, CausalError> {
        self.ensure_series_compatible(&data)?;
        self.rebind_input(series_input(&self.analysis.data, data), ctx)
    }

    /// Branch onto a compatible panel without fitting.
    ///
    /// # Errors
    /// Returns modality, schema, regularity, resource, or cancellation errors.
    pub fn rebind_panel(
        &self,
        data: PanelData,
        ctx: &ExecutionContext,
    ) -> Result<Self, CausalError> {
        self.ensure_panel_compatible(&data)?;
        self.rebind_input(DataInput::Panel(data), ctx)
    }

    /// Branch onto compatible environments without fitting.
    ///
    /// # Errors
    /// Returns modality, schema, regularity, resource, or cancellation errors.
    pub fn rebind_multi_env(
        &self,
        data: antecedent_data::MultiEnvironmentData,
        ctx: &ExecutionContext,
    ) -> Result<Self, CausalError> {
        self.ensure_multi_env_compatible(&data)?;
        self.rebind_input(DataInput::MultiEnv(data), ctx)
    }

    fn rebind_input(&self, data: DataInput, ctx: &ExecutionContext) -> Result<Self, CausalError> {
        let mut analysis = self.analysis.clone();
        if let DataInput::Tabular(units) = &data {
            // The fixed interference network and assignment describe the units of
            // the retained table; a branch on new observations of the same units
            // binds them to that table, as a fresh preparation on it would.
            analysis.interference =
                analysis.interference.as_ref().map(|spec| spec.bound_to(units)).transpose()?;
        }
        analysis.data = data;
        // Identification caches are immutable, key-checked scientific products. A new
        // physical plan admits the new row count; preparation retains no old fitted law.
        let tabular = matches!(analysis.data, DataInput::Tabular(_));
        let mut next =
            analysis.prepare_deferred_retaining(&self.plan, Diagnostics::Evaluate, ctx)?;
        if tabular {
            next.retained = self.branch_retention();
        }
        Ok(next)
    }

    /// The retained snapshot, operation, caches, scores and invalidation log
    /// change together only after execution and final publication both succeed.
    fn commit_refresh(
        &mut self,
        ctx: &ExecutionContext,
        build: impl FnOnce(&mut Self) -> Result<StudyResult, CausalError>,
    ) -> Result<StudyResult, CausalError> {
        if ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: "refresh" });
        }
        let mut candidate = self.clone();
        let result = build(&mut candidate)?;
        // Native estimators may return a usable partial bootstrap result after
        // cancellation. A mutating transaction must never publish that candidate.
        if ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: "refresh" });
        }
        candidate.state.data_diagnostics = candidate
            .analysis
            .data_diagnostics
            .as_ref()
            .map(|policy| {
                super::super::data_diagnostics::evaluate(&candidate.analysis, policy, ctx, true)
            })
            .transpose()?;
        candidate.inspection_header = std::sync::OnceLock::new();
        candidate.seal_inspection_metadata()?;
        if ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: "refresh" });
        }
        *self = candidate;
        Ok(result)
    }

    /// Refresh a retained AIPW study after changing only its numerical estimator options.
    ///
    /// The checked graph/query and cached identification are immutable inputs to this
    /// operation. The numerical problem, checked AIPW receipt and score table are rebuilt
    /// from `estimator` and `data`; the identification cache itself remains retained.
    /// Updates are transactional: a failed preparation or refresh leaves `self` unchanged.
    ///
    /// # Errors
    ///
    /// The handle is not a checked AIPW average-effect study, the schema/configuration is
    /// incompatible, or the refreshed estimate cannot be computed.
    pub(crate) fn refresh_aipw_configuration(
        &mut self,
        data: TabularData,
        estimator: AipwAte,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        use crate::estimator_spec::EstimatorSpec;
        use crate::strategy_table::EstimatorId;

        if self.analysis.declared.estimator != Some(EstimatorId::Aipw)
            || !matches!(self.analysis.query, CausalQuery::AverageEffect(_))
            || self.analysis.static_cache().is_none()
            || !matches!(
                self.execution,
                PreparedExecution::EstimatorRoute(_) | PreparedExecution::CheckedAipw(_)
            )
        {
            return Err(CausalError::Unsupported {
                message: "AIPW configuration refresh requires the same checked average-effect study",
            });
        }

        self.transform_capability(antecedent_contract::TransformIntent::CompatibleDataReplace)?;
        self.ensure_schema_compatible(&data)?;

        self.commit_refresh(ctx, |candidate| {
            let spec = EstimatorSpec::Aipw(Box::new(estimator));
            candidate.install_numerical_spec(spec);
            candidate.reconfigure_numerical_plan(&data, ctx)?;
            candidate.refresh_candidate(data, ctx)
        })
    }

    /// A configured estimator owns its overlap policy and replicate budget, as
    /// it does at initial build. Keep the resolved study fields and identity
    /// projection synchronized instead of adding a second overlap declaration.
    fn install_numerical_spec(&mut self, spec: crate::estimator_spec::EstimatorSpec) {
        Arc::make_mut(&mut self.analysis.config).estimator_spec_identity =
            Some(crate::analysis::declared_learners::spec_identity(
                &spec,
                self.analysis.declared.learner_factories.as_ref(),
            ));
        if let Some(replicates) = spec.bootstrap_replicates() {
            self.analysis.settings.bootstrap_replicates = replicates;
        }
        self.analysis.declared.overlap_policy = None;
        self.analysis.declared.estimator_spec = Some(Arc::new(spec));
        self.program_cache = std::sync::OnceLock::new();
        self.contract_cache = std::sync::OnceLock::new();
        self.inspection_header = std::sync::OnceLock::new();
    }

    /// Rebuild statistical work and admission from the new options and rows,
    /// retaining the key-validated causal proof already held by this plan.
    fn reconfigure_numerical_plan(
        &mut self,
        data: &TabularData,
        ctx: &ExecutionContext,
    ) -> Result<(), CausalError> {
        self.ensure_schema_compatible(data)?;
        let mut analysis = self.analysis.clone();
        analysis.data = DataInput::Tabular(data.clone());
        let plan = Arc::new(crate::analysis::lowering::reconfigure_retained(
            &analysis,
            (*self.plan).clone(),
            ctx,
        )?);
        let binding = plan.binding();
        let execution = super::sealers::seal_execution(&super::sealers::SealContext {
            source: &analysis,
            analysis: &analysis,
            plan: &plan,
            binding: &binding,
            ctx,
            route: analysis.route_input_classified(),
            counterfactual: None,
            nested_counterfactual: None,
            previous: Some(&self.execution),
        })?;
        self.analysis = analysis;
        self.plan = plan;
        self.execution = execution;
        Ok(())
    }

    /// Replace retained data and re-estimate as one transaction, for a bound-preview refresh.
    ///
    /// Everything the click derives from the new rows is handed to the
    /// handle rather than derived again: the rebound sealed operation, the
    /// frozen scores of a functional click, and, through one shared
    /// nuisance scope, the cross-fitted nuisances of the click and of the
    /// frozen score table (see [`Self::refresh_scoped`]).
    pub(crate) fn refresh_in_place(
        &mut self,
        data: TabularData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        self.commit_refresh(ctx, |candidate| candidate.refresh_candidate(data, ctx))
    }

    /// Build a complete replacement, including its executed contract, before commit.
    fn refresh_candidate(
        &mut self,
        data: TabularData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        self.transform_capability(antecedent_contract::TransformIntent::CompatibleDataReplace)?;
        self.ensure_schema_compatible(&data)?;
        if crate::analysis::functional_validation::requested(&self.analysis) {
            let mut refreshed = self.analysis.clone();
            refreshed.data = DataInput::Tabular(data);
            self.install_requoted_refresh(&refreshed, ctx)?;
            let mut result = crate::analysis::functional_validation::run_validated_from(
                &self.analysis,
                &self.plan,
                ctx,
            )?;
            result.stamp_would_refuse(&self.analysis.would_refuse, ctx);
            // Bound once, to the snapshot the handle now retains.
            result.executed_contract = Some(self.executed_contract(
                &self.analysis.data,
                self.analysis.settings.refute,
                None,
            )?);
            return Ok(result);
        }
        // The refreshed result carries the same native observations a fresh estimate does, so
        // its claim identity agrees with the one the retained handle reproduces.
        let mut observed = antecedent_core::execution_attempt::observe_with_context(ctx, || {
            antecedent_estimate::prepare::with_preparation_budget(
                crate::planner::PhysicalExecutionPlan::preparation_budget(ctx),
                || {
                    antecedent_estimate::CrossfitNuisanceCache::within_scope(|| {
                        self.refresh_scoped(data, ctx)
                    })
                },
            )
        });
        if let Ok(result) = &mut observed.result {
            result.view.performance.native_execution.clone_from(&observed.facts);
        }
        observed.result
    }

    /// The body of [`Self::refresh_in_place`], run inside one nuisance scope.
    ///
    /// The click and the frozen score table of the refreshed study fit the
    /// same cross-fitted nuisances: the same design, treatment coding, fold
    /// plan (seeded by the context) and learner options. The scope keys every
    /// fit on all of those inputs, so the second request is served from the
    /// first fit and the table is bit-identical to an unshared build.
    fn refresh_scoped(
        &mut self,
        data: TabularData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        let shared = self
            .analysis
            .shared_batch_design
            .as_ref()
            .map(|s| s.rebind(&data).map(Arc::new))
            .transpose()?;
        // The checked static lowering belongs to the prepared handle. Execute
        // through it before replacing the retained data snapshot; otherwise the
        // generic Study refresh route would rederive an unchecked preparation.
        let mut notes = ClickNotes::deferred();
        let click = if self.execution.runs_shared_dispatch() {
            None
        } else {
            Some(
                self.estimate_with_shared_unnamed(&data, shared.clone(), ctx, &mut notes)
                    .map_err(|error| self.name_stats_refusal(&data, error, ctx))?,
            )
        };
        let mut refreshed = self.analysis.clone();
        refreshed.shared_batch_design = shared;
        refreshed.interference =
            refreshed.interference.as_ref().map(|spec| spec.bound_to(&data)).transpose()?;
        refreshed.data = DataInput::Tabular(data);
        if let Some(mut result) = click {
            let ClickNotes { rebound, scores, .. } = notes;
            // Any prepared route that retained scores before execution must
            // rebuild them against the refreshed rows. A functional click has
            // already built them for exactly this study snapshot and context;
            // cell-AIPW response operations are sealed too, but their row
            // scores remain the source for retargeting after the click.
            let scores = match scores {
                ClickScores::Built(built) => built.filter(|_| self.score_table.is_some()),
                ClickScores::NotBuilt if self.score_table.is_some() => {
                    refreshed.prepare_score_table(ctx)?
                }
                ClickScores::NotBuilt => None,
            };
            self.replace_study(refreshed);
            // Row-bound receipts and empirical factor providers must describe
            // the retained snapshot. Keep the click's exact rebound operation
            // so contract publication neither rescans rows nor carries stale
            // prepare-time laws or row counts.
            if let Some(rebound) = rebound {
                self.install_rebound(rebound);
            }
            self.score_table = scores;
            // The click ran while this handle still referenced its previous
            // study snapshot. Refresh has now replaced the retained data and
            // any data-bound evidence (such as the fixed interference
            // network), so the result is bound once, to the snapshot the
            // handle actually retains.
            result.stamp_would_refuse(&self.analysis.would_refuse, ctx);
            result.executed_contract = Some(self.executed_contract(
                &self.analysis.data,
                self.analysis.settings.refute,
                None,
            )?);
            return Ok(result);
        }
        self.install_requoted_refresh(&refreshed, ctx)?;
        let data = self.analysis.data.clone();
        let mut result = self.analysis.execute_shared(&self.plan, Some(&self.execution), ctx)?;
        overlay_prepared_score_functional(
            &self.analysis.query,
            self.score_table.as_ref(),
            &mut result,
        )?;
        self.stamp(&data, result, ctx)
    }

    /// Retain the compatible proof and admit the new data and execution policy together.
    /// The caller owns a refresh candidate, so a failed execution drops this state.
    fn install_requoted_refresh(
        &mut self,
        refreshed: &Study,
        ctx: &ExecutionContext,
    ) -> Result<(), CausalError> {
        let mut next =
            refreshed.prepare_deferred_retaining(&self.plan, Diagnostics::Transient, ctx)?;
        next.retained = self.branch_retention();
        if self.materialized {
            next = next.materialize(ctx)?;
        }
        next.state.temporal_namespace.clone_from(&self.state.temporal_namespace);
        next.temporal_log.clone_from(&self.temporal_log);
        next.base_fits = Arc::clone(&self.base_fits);
        self.state = next.state;
        Ok(())
    }

    /// Install a click's rebound operation. Out of line so the refresh frame
    /// never holds a second execution value.
    #[inline(never)]
    fn install_rebound(&mut self, rebound: Rebound) {
        if let Rebound::Linear(operation) = &rebound {
            self.plan = Arc::clone(&operation.common.physical);
        }
        self.execution = rebound.into_execution();
    }

    /// Execute the retained discrete ADMG response providers without rebuilding them.
    pub(crate) fn execute_static_functional_retained(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        let operation = self.execution.admg_response_curve().ok_or(CausalError::Unsupported {
            message: "prepared static functional response required",
        })?;
        let DataInput::Tabular(data) = &self.analysis.data else {
            return Err(CausalError::Unsupported {
                message: "static functional tabular data required",
            });
        };
        let mut result = operation.execute(data, ctx)?;
        result.executed_contract =
            Some(self.executed_contract(&self.analysis.data, operation.refute, None)?);
        Ok(result)
    }
    /// Rebind only the empirical factor providers of the retained checked static response.
    pub(crate) fn rebind_static_functional_data(
        &mut self,
        data: TabularData,
        ctx: &ExecutionContext,
    ) -> Result<(), CausalError> {
        self.ensure_schema_compatible(&data)?;
        let operation = self
            .execution
            .admg_response_curve()
            .ok_or(CausalError::Unsupported {
                message: "prepared static functional response required",
            })?
            .rebind(&data)?;
        let mut study = self.analysis.clone();
        study.data = DataInput::Tabular(data);
        let diagnostics = study
            .data_diagnostics
            .as_ref()
            .map(|policy| super::super::data_diagnostics::evaluate(&study, policy, ctx, true))
            .transpose()?;
        self.replace_study(study);
        self.state.data_diagnostics = diagnostics;
        self.execution = PreparedExecution::AdmgResponseCurve(operation);
        self.seal_inspection_metadata()?;
        Ok(())
    }

    /// Refresh only a DML/DR nuisance configuration, retaining the checked causal query.
    /// The adapter has already checked that graph/query/regime/schema identities are unchanged.
    pub(crate) fn refresh_dr_configuration(
        &mut self,
        data: TabularData,
        spec: crate::estimator_spec::EstimatorSpec,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        use crate::strategy_table::EstimatorId;
        if !matches!(spec.id(), EstimatorId::Dml | EstimatorId::DrLearner)
            || self.analysis.declared.estimator != Some(spec.id())
            || !self.execution.runs_shared_dispatch()
            || self.analysis.static_cache().is_none()
        {
            return Err(CausalError::Unsupported {
                message: "DML/DR configuration refresh requires the same checked estimator family",
            });
        }
        self.commit_refresh(ctx, |candidate| {
            candidate.install_numerical_spec(spec);
            candidate.reconfigure_numerical_plan(&data, ctx)?;
            candidate.refresh_candidate(data, ctx)
        })
    }

    /// Second-click / background refute: replace validation on a prior estimate.
    ///
    /// Leaves ATE / identification / estimand unchanged. Records `validate` stage timing.
    /// Prefer `suite=PlaceboAndRcc` or `Full` after an interactive first click with
    /// Cheap / None.
    ///
    /// A query without a second-click refuter of its own (every query but an average effect,
    /// a scalar intervention response and a static mediation) is refuted by running the
    /// analysis again under `suite`, served the base fits this handle computed, so its
    /// estimate is not refitted ([`Self::run_sharing_base`]).
    ///
    /// # Errors
    ///
    /// Schema mismatch, a prior that is not this handle's result, cancel, or validator
    /// failures.
    pub fn refute(
        &self,
        prior: &StudyResult,
        data: &TabularData,
        suite: RefuteSuite,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        self.ensure_schema_compatible(data)?;
        let _checked = crate::analysis::target_validation::checked_refutation_input(
            prior,
            crate::analysis::target_validation::PreparedTargetData::Tabular(data),
            ctx,
        )?;
        if let CausalQuery::Mediation(query) = &self.analysis.query {
            return self.refute_mediation(prior, data, suite, query, ctx);
        }
        let query = match &self.analysis.query {
            CausalQuery::AverageEffect(query) => query.clone(),
            CausalQuery::Response(response)
                if matches!(
                    response.functional,
                    antecedent_core::ResponseFunctional::InterventionResponse { .. }
                ) && prior.estimate.as_effect().is_some_and(|effect| effect.ate.is_finite()) =>
            {
                AverageEffectQuery::binary_ate(
                    prior.treatment.ok_or(CausalError::Unsupported {
                        message: "scalar response result has no treatment id",
                    })?,
                    prior.outcome,
                )
            }
            _ => {
                return self.refute_by_rerun(prior, DataInput::Tabular(data.clone()), suite, ctx);
            }
        };
        if prior.treatment != Some(query.treatment) || prior.outcome != query.outcome {
            return Err(CausalError::Compile {
                message: "refute prior result treatment/outcome does not match prepared query"
                    .into(),
            });
        }
        if matches!(self.analysis.settings.inference, InferenceMode::Bayesian(_)) {
            return self.refute_bayesian_rerun(prior, data, suite, ctx);
        }
        let (support_status, support_unit) = self.support_after_refute(prior, suite, ctx)?;
        let estimator = self.plan.binding().estimator_or(RouteDefaults::STATIC_ATE)?;

        let (data_est, query_est, estimand_est) =
            project_for_ate_estimate(data, &query, &prior.estimand)?;

        let mut clock = StageClock::new();
        clock.begin(ctx, STAGE_VALIDATE, 0.8)?;
        if ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: STAGE_VALIDATE });
        }
        let mut workspace = EstimationWorkspace::default();
        let started = Instant::now();
        let effect = prior.estimate.as_effect().ok_or_else(|| CausalError::Compile {
            message: "second-click refuters require an effect estimate".into(),
        })?;
        let (reports, na_diagnostics) = RefutationRun {
            data: &data_est,
            estimand: &estimand_est,
            query: &query_est,
            estimate: effect,
            suite,
            estimator: estimator.as_str(),
            custom: &self.analysis.declared.custom_validators,
            temporal: None,
        }
        .reports(&mut workspace, None, ctx)?;
        clock.finish(STAGE_VALIDATE);
        let validate_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);

        let mut out = prior.clone();
        out.stamp_support(support_status, support_unit);
        out.refutations = reports;
        crate::analysis::helpers::mirror_refuted_evalue(&mut out.estimate, &out.view.refutations);
        out.diagnostics.extend(na_diagnostics);
        out.performance.stage_timings_ns.push((Arc::from(STAGE_VALIDATE), validate_ns));
        out.performance.wall_time_ns =
            Some(out.performance.wall_time_ns.unwrap_or(0).saturating_add(validate_ns));
        let suite_label: Arc<str> = Arc::from(suite.diagnostic_label());
        out.diagnostics.push(antecedent_core::Diagnostic::new(
            "exec.refute.second_click",
            antecedent_core::DiagnosticKind::Execution,
            antecedent_core::DiagnosticSeverity::Info,
            format!("second-click refute suite={suite_label}"),
        ));
        self.stamp_refuted(prior, data, suite, out)
    }

    /// Refute a prior series estimate of this handle under `suite`.
    ///
    /// The analysis runs again on `data` under `suite`, served the base fits this handle's
    /// estimate computed (see [`Self::run_sharing_base`]): the estimate is fitted once and
    /// only the suite's refuters run, and the result is the one a fresh run of the analysis
    /// under `suite` returns.
    ///
    /// # Errors
    ///
    /// A prior that is not this handle's unmodified result, a series of another schema or
    /// time index, a suite whose support cell refuses, or execution failures.
    pub fn refute_series(
        &self,
        prior: &StudyResult,
        data: &TimeSeriesData,
        suite: RefuteSuite,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        self.ensure_modality(PreparedModality::Series)?;
        self.ensure_series_compatible(data)?;
        let input = match &self.analysis.data {
            DataInput::Event(_) => DataInput::Event(data.clone()),
            _ => DataInput::Temporal(data.clone()),
        };
        self.refute_by_rerun(prior, input, suite, ctx)
    }

    /// Refute a prior panel estimate of this handle under `suite`, as
    /// [`Self::refute_series`] does for a series.
    ///
    /// # Errors
    ///
    /// As [`Self::refute_series`], for a panel.
    pub fn refute_panel(
        &self,
        prior: &StudyResult,
        data: &PanelData,
        suite: RefuteSuite,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        self.ensure_modality(PreparedModality::Panel)?;
        self.ensure_panel_compatible(data)?;
        self.refute_by_rerun(prior, DataInput::Panel(data.clone()), suite, ctx)
    }

    /// Run `study`, serving it the base fits this handle has computed.
    ///
    /// A fit is served when every input it is handed equals the input of a fit this handle
    /// already ran: the same rows, the same resolved structure, the same query and inference
    /// settings and the same numerical settings of the context. A validation suite changes
    /// only which refuters run after the estimate, so the same analysis under several suites
    /// fits its estimate once, and a study whose structure resolves to the same structure
    /// shares it too; a refuter refitting perturbed rows hands its fit other inputs and is
    /// computed. The result is the result of `study.run(ctx)`.
    ///
    /// # Errors
    ///
    /// As [`Study::run`].
    pub fn run_sharing_base(
        &self,
        study: &Study,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        super::base_reuse::within(&self.base_fits, || study.run(ctx))
    }

    /// Refute `prior` by running this handle's analysis on `data` under `suite`, served the
    /// base fits the handle computed.
    fn refute_by_rerun(
        &self,
        prior: &StudyResult,
        data: DataInput,
        suite: RefuteSuite,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        // A static identification records the query it identified, which for a conditional
        // effect on a DAG is the average-effect projection carrying the modifiers; the prior
        // answers the prepared query when it records that query or its projection.
        let identified = &prior.identification.query;
        if *identified != self.analysis.query
            && *identified != crate::identify_api::static_identify_query(&self.analysis.query)
        {
            return Err(CausalError::Compile {
                message: "refute prior result does not answer the prepared query".into(),
            });
        }
        let target = match &data {
            DataInput::Tabular(rows) => {
                crate::analysis::target_validation::PreparedTargetData::Tabular(rows)
            }
            DataInput::Temporal(series) | DataInput::Event(series) => {
                crate::analysis::target_validation::PreparedTargetData::Series(series)
            }
            DataInput::Panel(panel) => {
                crate::analysis::target_validation::PreparedTargetData::Panel(panel)
            }
            DataInput::MultiEnv(multi) => {
                crate::analysis::target_validation::PreparedTargetData::MultiEnv(multi)
            }
        };
        let _checked =
            crate::analysis::target_validation::checked_refutation_input(prior, target, ctx)?;
        let (support_status, support_unit) = self.support_after_refute(prior, suite, ctx)?;
        let mut study = self.analysis.clone();
        study.settings.refute = suite;
        study.support_status = support_status;
        study.support_unit = support_unit;
        study.data = data;
        self.run_sharing_base(&study, ctx)
    }

    /// The support status of a prior result once a second click validates it under `suite`.
    ///
    /// The status is a property of the validation axis too, so a suite whose cell the build
    /// would have refused is refused here rather than inheriting the prior's status.
    fn support_after_refute(
        &self,
        prior: &StudyResult,
        suite: RefuteSuite,
        ctx: &ExecutionContext,
    ) -> Result<(Option<crate::support::CellStatus>, Option<crate::support::UnitRef>), CausalError>
    {
        let analysis = &self.analysis;
        let class = if analysis.graph_posterior.is_some() {
            analysis.graph.class().as_str()
        } else {
            crate::support::matrix_graph_class(
                &analysis.graph,
                &analysis.query,
                analysis.declared.tiered.as_ref(),
            )
        };
        let mut status = support_after_suite_change(
            prior.support_status(),
            (&analysis.query, class, analysis.structure_source, &analysis.settings.inference),
            (analysis.settings.refute, suite),
            ctx,
        )?;
        let unit = crate::support::support_cell_named(
            &analysis.query,
            class,
            analysis.structure_source,
            &analysis.settings.inference,
            suite,
        )
        .map_or_else(
            || prior.unit().cloned(),
            |cell| match prior.unit() {
                Some(crate::support::UnitRef::Construction { key, .. }) => {
                    Some(crate::support::UnitRef::Construction { cell, key })
                }
                Some(crate::support::UnitRef::Matrix(_)) => {
                    Some(crate::support::UnitRef::Matrix(cell))
                }
                // An undecided prior gains the suite's cell only when that cell decided anew.
                None => (status != prior.support_status())
                    .then_some(crate::support::UnitRef::Matrix(cell)),
                Some(other) => Some(other.clone()),
            },
        );
        if let Some(unit @ crate::support::UnitRef::Construction { key, .. }) = &unit {
            let decision = crate::support::construction_status(unit).unwrap_or_else(|| {
                crate::support::unit::UnitDecision {
                    status: crate::support::CellStatus::NotSupported,
                    unit: unit.clone(),
                    missing_evidence: vec![*key],
                }
            });
            // A construction a release build supports passes silently; a development build
            // records what a release build lacks, including for one it supports on its admitted
            // compile recipe.
            crate::support::unit::require_decided(ctx, &decision, "refute the construction")?;
            if decision.status != crate::support::CellStatus::Supported {
                status = Some(decision.status);
            }
        }
        if let (Some(unit), Some(status)) = (&unit, &status) {
            crate::support::trace_executed(unit, status);
        }
        Ok((status, unit))
    }

    /// Second-click refute of a static mediation prior under `suite`.
    fn refute_mediation(
        &self,
        prior: &StudyResult,
        data: &TabularData,
        suite: RefuteSuite,
        query: &antecedent_core::MediationQuery,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        if prior.treatment != Some(query.treatment)
            || prior.outcome != query.outcome
            || prior.identification.query != self.analysis.query
        {
            return Err(CausalError::Compile {
                message: "refute prior does not match mediation query".into(),
            });
        }
        let (support_status, support_unit) = self.support_after_refute(prior, suite, ctx)?;
        let graph =
            self.analysis.graph.as_dag().ok_or(CausalError::Unsupported {
                message: "static mediation refute requires Dag",
            })?;
        let mediation = prior.mediation().ok_or(CausalError::Unsupported {
            message: "refute requires prior mediation result",
        })?;
        let mut result = prior.clone();
        result.stamp_support(support_status, support_unit);
        result.refutations = if suite == RefuteSuite::None {
            Vec::new()
        } else {
            antecedent_validate::mediation::refute_static_mediation(
                data,
                graph,
                query,
                mediation,
                suite == RefuteSuite::Full,
                ctx,
            )?
        };
        self.stamp_refuted(prior, data, suite, result)
    }

    /// Second-click refute of a Bayesian prior by re-running the frozen plan with `suite`.
    fn refute_bayesian_rerun(
        &self,
        prior: &StudyResult,
        data: &TabularData,
        suite: RefuteSuite,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        // Bayesian validation also includes prior/posterior predictive checks
        // (and, for Full, prior sensitivity/MCMC diagnostics). Re-running the
        // frozen physical plan is the only path that constructs those artifacts;
        // retain the prior point/identification while replacing validation state.
        let (support_status, support_unit) = self.support_after_refute(prior, suite, ctx)?;
        let started = Instant::now();
        let mut analysis = self.analysis.clone();
        analysis.settings.refute = suite;
        let mut plan = Arc::clone(&self.plan);
        if let Some(binding) = &self.plan.execution_binding {
            let next = binding.for_refutation(self.analysis.settings.refute, suite)?;
            Arc::make_mut(&mut plan).execution_binding = Some(Arc::new(next));
        }
        let validated = analysis.execute_on(
            &DataInput::Tabular(data.clone()),
            &plan,
            Some(&self.execution),
            None,
            ctx,
        )?;
        let validate_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let mut out = prior.clone();
        out.refutations = validated.view.refutations;
        crate::analysis::helpers::mirror_refuted_evalue(&mut out.estimate, &out.view.refutations);
        out.predictive_checks = validated.view.predictive_checks;
        out.posterior = validated.view.posterior;
        // A suite whose cell executes unsupported (the Bayesian intervention-level
        // refuter state) must not inherit the supported status of the estimate.
        out.stamp_support(support_status, support_unit);
        out.performance.stage_timings_ns.push((Arc::from(STAGE_VALIDATE), validate_ns));
        out.performance.wall_time_ns =
            Some(out.performance.wall_time_ns.unwrap_or(0).saturating_add(validate_ns));
        out.diagnostics.push(antecedent_core::Diagnostic::new(
            "exec.refute.second_click",
            antecedent_core::DiagnosticKind::Execution,
            antecedent_core::DiagnosticSeverity::Info,
            format!("second-click refute suite={}", suite.diagnostic_label()),
        ));
        self.stamp_refuted(prior, data, suite, out)
    }

    /// Stamp a second-click refute under the refute suite that produced its
    /// refutations. The estimate and the refutations must come from this
    /// handle on the same data snapshot; otherwise the result mixes two
    /// executions and carries no contract stamp (it cannot be exported).
    fn stamp_refuted(
        &self,
        prior: &StudyResult,
        data: &TabularData,
        suite: RefuteSuite,
        mut out: StudyResult,
    ) -> Result<StudyResult, CausalError> {
        let input = DataInput::Tabular(data.clone());
        let retargeted = prior.retarget_population();
        let population = retargeted.as_ref();
        let same_execution = match &prior.executed_contract {
            Some(stamp) => *stamp == self.executed_contract(&input, stamp.refute, population)?,
            None => false,
        };
        out.executed_contract = if same_execution {
            Some(self.executed_contract(&input, suite, population)?)
        } else {
            None
        };
        // Only a checked same-execution second click may replace an issued report
        // vector. Validate the supplied prior before issuing the new binding.
        crate::analysis::target_validation::validate_runtime_refutation_proof(prior)?;
        if same_execution {
            out.authority = crate::result::RuntimeRefutationAuthority::Fresh;
        }
        crate::analysis::target_validation::stamp_route_refutations(&mut out);
        if same_execution {
            out.trace_publication(self.plan.require_lowered(None)?.route());
        } else {
            out.stamp_support(Some(crate::support::CellStatus::NotSupported), None);
        }
        Ok(out)
    }

    /// Refuse data of a modality other than the one the plan was prepared for.
    fn ensure_modality(&self, requested: PreparedModality) -> Result<(), CausalError> {
        if self.modality == requested {
            return Ok(());
        }
        Err(CausalError::Compile {
            message: format!(
                "{prefix}{code}: {detail}: prepared {prepared} analysis requires {prepared} data; \
                 use {entry} (re-prepare to analyse {requested} data)",
                prefix = crate::error::REASON_PREFIX,
                code = antecedent_core::reason_code!("invalid_argument"),
                detail = antecedent_core::reason_details::prepared_refresh::MODALITY_MISMATCH,
                prepared = self.modality.label(),
                entry = self.modality.estimate_entry(),
                requested = requested.label(),
            ),
        })
    }

    /// Refuse a time index whose sampling regularity differs from prepare time.
    fn ensure_regularity(
        &self,
        regularity: &antecedent_data::SamplingRegularity,
    ) -> Result<(), CausalError> {
        if self.time_regularity.as_ref() == Some(regularity) {
            return Ok(());
        }
        Err(CausalError::Compile {
            message: format!(
                "{}{}: {}: prepared {} analysis requires the same time-index regularity as \
                 prepare-time data; re-prepare after a time-index change",
                crate::error::REASON_PREFIX,
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::prepared_refresh::REGULARITY_MISMATCH,
                self.modality.label()
            ),
        })
    }

    /// Refuse replacement rows that the declared participant binding cannot label.
    ///
    /// The binding is the digest of one label per original row, so it is positional: a
    /// replacement with another row count cannot be the same participants, and the retained
    /// snapshot would otherwise keep labelling it with the original binding. A replacement that
    /// carries its own [`antecedent_data::UnitKey`] must state the same unit assignment; one
    /// without a key inherits the declared binding.
    fn ensure_participants_fit(
        &self,
        rows: usize,
        key: Option<&antecedent_data::UnitKey>,
    ) -> Result<(), CausalError> {
        let Some(binding) = &self.analysis.declared.participants else {
            return Ok(());
        };
        if !usize::try_from(binding.rows).is_ok_and(|bound| bound == rows) {
            return Err(CausalError::Compile {
                message: format!(
                    "prepared analysis declares participants for {} rows, but the replacement \
                     has {rows} rows; next attempt: prepare the study again with a participant \
                     binding for the new rows",
                    binding.rows
                ),
            });
        }
        if key.is_some_and(|key| !binding.names(key)) {
            return Err(CausalError::Compile {
                message: "the replacement rows belong to other participants than the declared \
                          binding (other labels, or the same labels on other rows); next \
                          attempt: prepare the study again with the new participant binding"
                    .into(),
            });
        }
        Ok(())
    }

    pub(super) fn ensure_schema_compatible(&self, data: &TabularData) -> Result<(), CausalError> {
        self.ensure_modality(PreparedModality::Tabular)?;
        self.ensure_participants_fit(data.row_count(), data.unit_key())?;
        if data.schema() != &self.schema {
            return Err(crate::compile_reason!(
                "schema_mismatch",
                "{}: prepared analysis refresh requires the same schema \
                    (variable names, types, and order) as prepare-time data; next attempt: \
                    supply data with the prepare-time schema, or prepare the study again on \
                    the new schema",
                antecedent_core::reason_details::prepared_refresh::SCHEMA_CHANGED
            ));
        }
        Ok(())
    }

    fn ensure_series_compatible(&self, data: &TimeSeriesData) -> Result<(), CausalError> {
        self.ensure_modality(PreparedModality::Series)?;
        self.ensure_participants_fit(data.row_count(), None)?;
        if data.schema() != &self.schema {
            return Err(crate::compile_reason!(
                "schema_mismatch",
                "{}: prepared temporal analysis requires the same schema \
                    (variable names, types, and order) as prepare-time data; next attempt: \
                    supply a series with the prepare-time schema, or prepare the study again \
                    on the new schema",
                antecedent_core::reason_details::prepared_refresh::SCHEMA_CHANGED
            ));
        }
        self.ensure_regularity(&data.time_index().regularity)?;
        if let Some(split) = &self.analysis.declared.split
            && split.series_len != data.row_count()
        {
            return Err(CausalError::Compile {
                message: format!(
                    "{}{}: {}: prepared temporal analysis discovery-estimation split is bound to \
                         {} rows, but the new series has {} rows; next attempt: prepare the study \
                         again with a split declared for the new series length",
                    crate::error::REASON_PREFIX,
                    antecedent_core::reason_code!("invalid_argument"),
                    antecedent_core::reason_details::prepared_refresh::SPLIT_LENGTH_MISMATCH,
                    split.series_len,
                    data.row_count(),
                ),
            });
        }
        Ok(())
    }

    /// Re-estimate a prepared temporal response on series data (no re-identify).
    ///
    /// # Errors
    ///
    /// Schema / time-index mismatch, or estimation failures.
    pub fn estimate_series(
        &self,
        data: &TimeSeriesData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        super::base_reuse::within(&self.base_fits, || {
            crate::analysis::latency::within_wall_limit(ctx, self.analysis.wall_ms, |ctx| {
                self.estimate_series_with_provenance(data, None, ctx)
            })
        })
    }

    pub(crate) fn estimate_series_with_provenance(
        &self,
        data: &TimeSeriesData,
        provenance: Option<&crate::analysis::execute::TemporalRowProvenance>,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        if !self.materialized {
            return self.materialize(ctx)?.estimate_series_with_provenance(data, provenance, ctx);
        }
        self.ensure_series_compatible(data)?;
        let input = series_input(&self.analysis.data, data.clone());
        // A provenance-bearing call is already an internal outer refit; it
        // evaluates the target once, rather than nesting another validation and
        // losing the gathered source coordinates.
        if provenance.is_none() && crate::analysis::functional_validation::requested(&self.analysis)
        {
            let result = crate::analysis::functional_validation::validate_data(
                &self.analysis,
                input.clone(),
                &self.plan,
                ctx,
            )?;
            return self.stamp(&input, result, ctx);
        }
        let mut refit_study = None;
        if provenance.is_some() && crate::analysis::functional_validation::requested(&self.analysis)
        {
            let mut study = self.analysis.clone();
            study.settings.refute = crate::analysis::builder::RefuteSuite::None;
            refit_study = Some(study);
        }
        let execution_study = refit_study.as_ref().unwrap_or(&self.analysis);
        let mut result = if crate::analysis::missing_imputation::imputes_series(execution_study) {
            self.estimate_series_imputed(
                execution_study,
                data,
                SeriesEntry::Estimate,
                provenance,
                ctx,
            )?
        } else {
            match self.run_sealed_series(
                execution_study,
                &input,
                ctx,
                SeriesEntry::Estimate,
                provenance,
            )? {
                Some(result) => result,
                None => execution_study.execute_on(
                    &input,
                    &self.plan,
                    Some(&self.execution),
                    provenance,
                    ctx,
                )?,
            }
        };
        crate::analysis::execute::push_lag_zero_average_effect_disclosure(
            &self.analysis,
            &mut result,
        );
        self.stamp(&input, result, ctx)
    }

    /// The series click under a declared multiple imputation: the retained operation runs on
    /// every completed series and the fits are pooled. The click runs on complete series, so it
    /// runs under a study that declares no policy; the declaration is the pooling's.
    #[inline(never)]
    fn estimate_series_imputed(
        &self,
        study: &Study,
        data: &TimeSeriesData,
        entry: SeriesEntry,
        provenance: Option<&crate::analysis::execute::TemporalRowProvenance>,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        let mut complete = study.clone();
        complete.declared.missing = None;
        crate::analysis::missing_imputation::impute_fit_pool_series(
            study,
            data,
            ctx,
            |table, ctx| {
                let input = series_input(&study.data, table.clone());
                match self.run_sealed_series(&complete, &input, ctx, entry, provenance)? {
                    Some(result) => Ok(result),
                    None => complete.execute_on(
                        &input,
                        &self.plan,
                        Some(&self.execution),
                        provenance,
                        ctx,
                    ),
                }
            },
        )
    }

    /// Execute the retained series operation, if any, over `study` and
    /// `input`. `study` is the prepared study (estimate) or its refreshed
    /// clone (refresh); `entry` selects the wording of each refusal.
    /// `None` means no series family is sealed and ordinary dispatch applies.
    #[inline(never)]
    fn run_sealed_series(
        &self,
        study: &Study,
        input: &DataInput,
        ctx: &ExecutionContext,
        entry: SeriesEntry,
        provenance: Option<&crate::analysis::execute::TemporalRowProvenance>,
    ) -> Result<Option<StudyResult>, CausalError> {
        let (DataInput::Temporal(series) | DataInput::Event(series)) = input else {
            unreachable!("series execution constructs temporal data")
        };
        let scoped = ctx.enter_lowered_dispatch(self.plan.require_lowered(None)?.identity());
        self.execution.operation().estimate_series(&SeriesCall {
            handle: self,
            study,
            input,
            series,
            provenance,
            ctx: &scoped,
            entry,
        })
    }

    /// Re-estimate a prepared panel Pulse/Sustained analysis (no re-identify).
    ///
    /// Compatible new units and observations are admitted when schema and
    /// sampling regularity match. Incompatible schema, time regularity, or an
    /// empty panel is refused and the retained handle is unchanged.
    ///
    /// # Errors
    ///
    /// Schema / regularity mismatch, empty panel, or estimation failures.
    pub fn estimate_panel(
        &self,
        data: &PanelData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        super::base_reuse::within(&self.base_fits, || {
            crate::analysis::latency::within_wall_limit(ctx, self.analysis.wall_ms, |ctx| {
                self.estimate_panel_unscoped(data, ctx)
            })
        })
    }

    fn estimate_panel_unscoped(
        &self,
        data: &PanelData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        if !self.materialized {
            return self.materialize(ctx)?.estimate_panel(data, ctx);
        }
        self.execution.operation().require_retained_program(&self.plan)?;
        self.ensure_panel_compatible(data)?;
        let input = DataInput::Panel(data.clone());
        if crate::analysis::functional_validation::requested(&self.analysis) {
            let result = crate::analysis::functional_validation::validate_data(
                &self.analysis,
                input.clone(),
                &self.plan,
                ctx,
            )?;
            return self.stamp(&input, result, ctx);
        }
        let result =
            self.analysis.execute_on(&input, &self.plan, Some(&self.execution), None, ctx)?;
        self.stamp(&input, result, ctx)
    }

    /// Replace retained panel data and re-estimate without re-identifying.
    ///
    /// # Errors
    ///
    /// Same refusals as [`Self::estimate_panel`].
    pub fn refresh_panel(
        &mut self,
        data: PanelData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        self.commit_refresh(ctx, |candidate| candidate.refresh_panel_candidate(data, ctx))
    }

    /// Build a complete replacement, including its executed contract, before commit.
    fn refresh_panel_candidate(
        &mut self,
        data: PanelData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        self.transform_capability(antecedent_contract::TransformIntent::CompatibleDataReplace)?;
        self.execution.operation().require_retained_program(&self.plan)?;
        self.ensure_panel_compatible(&data)?;
        let mut refreshed = self.analysis.clone();
        refreshed.data = DataInput::Panel(data);
        self.install_requoted_refresh(&refreshed, ctx)?;
        if crate::analysis::functional_validation::requested(&self.analysis) {
            return crate::analysis::functional_validation::run_validated_from(
                &self.analysis,
                &self.plan,
                ctx,
            );
        }
        let result = self.analysis.execute_shared(&self.plan, Some(&self.execution), ctx)?;
        let data = self.analysis.data.clone();
        self.stamp(&data, result, ctx)
    }

    /// Re-estimate a prepared multi-environment temporal analysis (no re-identify).
    ///
    /// # Errors
    ///
    /// Schema / regularity mismatch, or estimation failures.
    pub fn estimate_multi_env(
        &self,
        data: &antecedent_data::MultiEnvironmentData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        super::base_reuse::within(&self.base_fits, || {
            crate::analysis::latency::within_wall_limit(ctx, self.analysis.wall_ms, |ctx| {
                self.estimate_multi_env_unscoped(data, ctx)
            })
        })
    }

    fn estimate_multi_env_unscoped(
        &self,
        data: &antecedent_data::MultiEnvironmentData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        if !self.materialized {
            return self.materialize(ctx)?.estimate_multi_env(data, ctx);
        }
        self.execution.operation().require_retained_program(&self.plan)?;
        self.ensure_multi_env_compatible(data)?;
        let input = DataInput::MultiEnv(data.clone());
        if crate::analysis::functional_validation::requested(&self.analysis) {
            let result = crate::analysis::functional_validation::validate_data(
                &self.analysis,
                input.clone(),
                &self.plan,
                ctx,
            )?;
            return self.stamp(&input, result, ctx);
        }
        let result =
            self.analysis.execute_on(&input, &self.plan, Some(&self.execution), None, ctx)?;
        self.stamp(&input, result, ctx)
    }

    /// Replace retained multi-environment data and re-estimate without re-identifying.
    ///
    /// # Errors
    ///
    /// Same refusals as [`Self::estimate_multi_env`].
    pub fn refresh_multi_env(
        &mut self,
        data: antecedent_data::MultiEnvironmentData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        self.commit_refresh(ctx, |candidate| candidate.refresh_multi_env_candidate(data, ctx))
    }

    /// Build a complete replacement, including its executed contract, before commit.
    fn refresh_multi_env_candidate(
        &mut self,
        data: antecedent_data::MultiEnvironmentData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        self.transform_capability(antecedent_contract::TransformIntent::CompatibleDataReplace)?;
        self.execution.operation().require_retained_program(&self.plan)?;
        self.ensure_multi_env_compatible(&data)?;
        let mut refreshed = self.analysis.clone();
        refreshed.data = DataInput::MultiEnv(data);
        self.install_requoted_refresh(&refreshed, ctx)?;
        if crate::analysis::functional_validation::requested(&self.analysis) {
            return crate::analysis::functional_validation::run_validated_from(
                &self.analysis,
                &self.plan,
                ctx,
            );
        }
        let result = self.analysis.execute_shared(&self.plan, Some(&self.execution), ctx)?;
        let data = self.analysis.data.clone();
        self.stamp(&data, result, ctx)
    }

    fn ensure_multi_env_compatible(
        &self,
        data: &antecedent_data::MultiEnvironmentData,
    ) -> Result<(), CausalError> {
        self.ensure_modality(PreparedModality::MultiEnv)?;
        if data.schema() != &self.schema {
            return Err(crate::compile_reason!(
                "schema_mismatch",
                "{}: prepared multi-env analysis requires the same schema \
                    (variable names, types, and order) as prepare-time data",
                antecedent_core::reason_details::prepared_refresh::SCHEMA_CHANGED
            ));
        }
        for env in data.environments() {
            self.ensure_regularity(&env.time_index().regularity)?;
        }
        Ok(())
    }

    fn ensure_panel_compatible(&self, data: &PanelData) -> Result<(), CausalError> {
        self.ensure_modality(PreparedModality::Panel)?;
        if data.schema() != &self.schema {
            return Err(crate::compile_reason!(
                "schema_mismatch",
                "{}: prepared panel analysis requires the same schema \
                    (variable names, types, and order) as prepare-time data",
                antecedent_core::reason_details::prepared_refresh::SCHEMA_CHANGED
            ));
        }
        if data.unit_count() == 0 {
            return Err(CausalError::Compile {
                message: "prepared panel refresh refuses an empty panel; prior state is retained"
                    .into(),
            });
        }
        for unit in data.units() {
            self.ensure_regularity(&unit.series.time_index().regularity)?;
        }
        Ok(())
    }

    /// Estimate using the data retained by preparation or the latest successful refresh.
    ///
    /// Uses the existing modality-specific executor and preserves identification caches.
    ///
    /// # Errors
    ///
    /// Execution failures, or an unsupported retained data modality.
    pub fn estimate_retained(&self, ctx: &ExecutionContext) -> Result<StudyResult, CausalError> {
        match &self.analysis.data {
            DataInput::Tabular(data) => self.estimate(data, ctx),
            DataInput::Temporal(data) | DataInput::Event(data) => self.estimate_series(data, ctx),
            DataInput::Panel(data) => self.estimate_panel(data, ctx),
            DataInput::MultiEnv(data) => self.estimate_multi_env(data, ctx),
        }
    }

    /// Replace the sealed binding with one that differs in `choice`.
    #[cfg(test)]
    pub(crate) fn substitute_sealed_choice(&mut self, choice: &str) {
        let plan = std::sync::Arc::make_mut(&mut self.plan);
        let admitted = plan.execution_binding.take().expect("compile seals the binding");
        plan.execution_binding = Some(std::sync::Arc::new(admitted.substitute(choice)));
    }

    /// Replace retained series and re-estimate.
    ///
    /// The handle is updated only when estimation succeeds; a refused or
    /// failed refresh leaves the retained series unchanged.
    ///
    /// # Errors
    ///
    /// Schema / time-index mismatch, or estimation failures.
    pub fn refresh_series(
        &mut self,
        data: TimeSeriesData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        self.commit_refresh(ctx, |candidate| candidate.refresh_series_candidate(data, ctx))
    }

    /// Build a complete replacement, including its executed contract, before commit.
    fn refresh_series_candidate(
        &mut self,
        data: TimeSeriesData,
        ctx: &ExecutionContext,
    ) -> Result<StudyResult, CausalError> {
        self.transform_capability(antecedent_contract::TransformIntent::CompatibleDataReplace)?;
        self.ensure_series_compatible(&data)?;
        let mut refreshed = self.analysis.clone();
        refreshed.data = series_input(&self.analysis.data, data);
        let snapshot_before =
            self.contract().ok().map(|contract| contract.identities.data_snapshot);
        self.install_requoted_refresh(&refreshed, ctx)?;
        if crate::analysis::functional_validation::requested(&self.analysis) {
            return crate::analysis::functional_validation::run_validated_from(
                &self.analysis,
                &self.plan,
                ctx,
            );
        }
        let imputes = crate::analysis::missing_imputation::imputes_series(&self.analysis);
        let result = match &self.analysis.data {
            DataInput::Temporal(series) if imputes => self.estimate_series_imputed(
                &self.analysis,
                series,
                SeriesEntry::Refresh,
                None,
                ctx,
            )?,
            _ => match self.run_sealed_series(
                &self.analysis,
                &self.analysis.data,
                ctx,
                SeriesEntry::Refresh,
                None,
            )? {
                Some(result) => result,
                None => self.analysis.execute_shared(&self.plan, Some(&self.execution), ctx)?,
            },
        };
        let data = self.analysis.data.clone();
        // A series whose data snapshot is unchanged is not a new period: no product read a
        // changed input, so nothing is invalidated.
        let snapshot_after = self.contract().ok().map(|contract| contract.identities.data_snapshot);
        if snapshot_before.is_some() && snapshot_before == snapshot_after {
            return self.stamp(&data, result, ctx);
        }
        // A refreshed series is a new observation period of the same declared study: the
        // graph, query, history, horizon, cadence and initial law are unchanged (the schema
        // and the sampling regularity were checked), so the period is the one factor that
        // moved. The mechanism is not declared invariant across periods, so the products
        // that read the period or the model are invalidated and the identification is reused.
        let version = antecedent_core::StateVersion::from_raw(
            self.temporal_log.entries.last().map_or(2, |entry| entry.at_version.raw() + 1),
        );
        let moved = std::collections::BTreeSet::from([antecedent_state::TemporalFactor::Period]);
        self.temporal_log.push_temporal_change(
            version,
            &moved,
            false,
            "series period replaced on refresh",
        );
        self.stamp(&data, result, ctx)
    }

    /// The prepared temporal products each refreshed period invalidated, one log entry per
    /// product that read the changed period; a product with no entry (the identification) was
    /// reused.
    #[must_use]
    pub fn temporal_invalidations(&self) -> &antecedent_state::InvalidationLog {
        &self.temporal_log
    }
}

/// The support status after a second click under `suite` of a handle built under `built`.
///
/// A suite whose cell is supported keeps the prior status. A cell the closed rules mark as
/// executing unsupported runs and reports `Refused`. Any other unsupported cell refuses the click,
/// as the build would have refused it, provided the cell of the built suite is supported (a
/// coordinate the matrix cannot place is not evidence against the click).
fn support_after_suite_change(
    prior: Option<crate::support::CellStatus>,
    (query, class, source, inference): (
        &CausalQuery,
        &'static str,
        crate::support::StructureSource,
        &InferenceMode,
    ),
    (built, suite): (RefuteSuite, RefuteSuite),
    ctx: &ExecutionContext,
) -> Result<Option<crate::support::CellStatus>, CausalError> {
    use crate::support::{CellStatus, classify, support_cell_named};
    let Some(cell) = support_cell_named(query, class, source, inference, suite) else {
        return Ok(prior);
    };
    if classify(cell) == CellStatus::Supported {
        // Records what a release build lacks for a cell a development build supports on its
        // admitted compile recipe; passes silently otherwise.
        crate::support::refuse_if_not_applicable_in(cell, ctx)?;
        return Ok(prior);
    }
    let built_supported = support_cell_named(query, class, source, inference, built)
        .is_some_and(|built_cell| classify(built_cell) == CellStatus::Supported);
    if built_supported {
        crate::support::refuse_if_not_applicable_in(cell, ctx).map(Some)
    } else {
        Ok(prior)
    }
}

#[cfg(test)]
mod suite_support_tests {
    use super::*;
    use crate::support::{CellStatus, StructureSource};

    #[test]
    fn a_second_click_keeps_support_when_the_tiered_suite_is_supported() {
        let query = CausalQuery::AverageEffect(AverageEffectQuery::binary_ate(
            antecedent_core::VariableId::from_raw(0),
            antecedent_core::VariableId::from_raw(1),
        ));
        let coordinates =
            (&query, "CoDetermined", StructureSource::Explicit, &InferenceMode::Frequentist);
        let kept = support_after_suite_change(
            Some(CellStatus::Supported),
            coordinates,
            (RefuteSuite::None, RefuteSuite::None),
            &ExecutionContext::for_tests(0),
        );
        assert_eq!(kept.unwrap(), Some(CellStatus::Supported));
        let validated = support_after_suite_change(
            Some(CellStatus::Supported),
            coordinates,
            (RefuteSuite::None, RefuteSuite::Full),
            &ExecutionContext::for_tests(0),
        );
        assert_eq!(validated.unwrap(), Some(CellStatus::Supported));
    }
}
