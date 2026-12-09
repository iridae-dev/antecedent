//! Shared-plan recalculation over the existing checked DML-AIPW and DR-Learner engines.
//! Model-point CATE prediction is distinct from marginal score inference.
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::PreparedStudy;
use super::recalc_common::{
    Fields, dag_from_edges, float_bytes, identity, literal, table_from_columns,
};
use super::recalc_receipt::{
    Columns, Counter, DecisionValue, LawValue, NonFinite, RecalcOutcome, RecalcRequestCode,
    RecalcRunError, ReceiptRecorder, TargetWeights, UtilitySpec, decide,
};
use crate::estimator_spec::EstimatorSpec;
use crate::graph::Dag;
use crate::{RefuteSuite, Study, StudyResult};
use antecedent_core::recalc::{
    Boundary, RecalcCapabilities, RecalcPlan, RequestSupport, ResumeContext, RetargetSupport,
    Stage, StageIdentities, StageStatus,
};
use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::{TableView, TabularData};
use antecedent_estimate::dml::{DmlScore, count_aipw_score_builds};
use antecedent_estimate::dr::count_dr_final_fits;
use antecedent_estimate::{
    CrossfitNuisanceCache, DmlAte, DrLearner, FittedEffect, OverlapPolicy, ScoreTable,
};
use antecedent_io::frozen_scores_artifact::FrozenScoreTable;
use antecedent_learn::LearnerSpec;
use antecedent_learn::fit_counts::count_resolved_fits;
use std::sync::Arc;

/// Existing estimator configuration. PLR and trimmed score reuse are explicitly unsupported.
#[derive(Clone, Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "a session holds one estimator configuration; boxing would only move the allocation"
)]
pub enum DrEstimator {
    /// DML AIPW marginal score contract.
    Dml(DmlAte),
    /// DR-Learner marginal scores and retained CATE predictor.
    Cate(DrLearner),
}
impl DrEstimator {
    fn spec(&self) -> EstimatorSpec {
        match self {
            Self::Dml(config) => config.clone().into(),
            Self::Cate(config) => config.clone().into(),
        }
    }
    fn family(&self) -> &'static str {
        match self {
            Self::Dml(_) => "dml_aipw",
            Self::Cate(_) => "dr_cate",
        }
    }
    fn supported(&self) -> bool {
        let continuous = |s: LearnerSpec| {
            matches!(s, LearnerSpec::Linear(_) | LearnerSpec::Ridge(_)) && s.validate().is_ok()
        };
        let treatment = |s: LearnerSpec| {
            matches!(s, LearnerSpec::Linear(_) | LearnerSpec::Ridge(_) | LearnerSpec::Logistic(_))
                && s.validate().is_ok()
        };
        match self {
            Self::Dml(config) => {
                config.folds >= 2
                    && config.overlap.validate().is_ok()
                    && continuous(config.outcome)
                    && treatment(config.treatment)
                    && config.outcome_prior.is_none()
                    && config.score == DmlScore::Aipw
                    && !matches!(
                        config.overlap,
                        OverlapPolicy::RequireDiagnostics { trim: Some(_), .. }
                    )
            }
            Self::Cate(config) => {
                config.folds >= 2
                    && config.overlap.validate().is_ok()
                    && continuous(config.outcome)
                    && treatment(config.treatment)
                    && continuous(config.final_learner)
                    && !matches!(
                        config.overlap,
                        OverlapPolicy::RequireDiagnostics { trim: Some(_), .. }
                    )
            }
        }
    }
}
/// Binary average-effect request with automatic checked graph adjustment and complete-case rows.
#[derive(Clone, Debug)]
pub struct DrRequest {
    /// Stable variable ids are positions in this schema.
    pub columns: Columns,
    /// Directed edges in stable id space.
    pub edges: Vec<(u32, u32)>,
    /// Binary treatment role.
    pub treatment: u32,
    /// Outcome role.
    pub outcome: u32,
    /// Exact nuisance/final learner, folds and overlap configuration.
    pub estimator: DrEstimator,
    /// Target weights in the retained score row order, not raw frame order.
    pub target: Option<TargetWeights>,
    /// Net benefit rule.
    pub utility: UtilitySpec,
}
impl DrRequest {
    /// Own identity of every causal, physical and decision stage.
    #[must_use]
    pub fn identities(&self, ctx: &ExecutionContext) -> StageIdentities {
        let mut ids = StageIdentities::new();
        ids.set(Stage::Graph, super::recalc_cell::graph_identity(self.columns.len(), &self.edges));
        ids.set(
            Stage::Query,
            Fields::new()
                .text("binary.mean")
                .word(u64::from(self.treatment))
                .word(u64::from(self.outcome))
                .text(self.estimator.family())
                .identity("dr.query"),
        );
        ids.set(Stage::Regime, literal("dr.regime", "static.binary.0_1"));
        ids.set(Stage::Evidence, literal("dr.evidence", "observational.no_external"));
        ids.set(Stage::SourcePopulation, literal("dr.source", "all_observed"));
        ids.set(Stage::TargetPopulation, super::recalc_cell::target_identity(self.target.as_ref()));
        let mut parts = Vec::new();
        for (name, values) in &self.columns {
            parts.push(name.as_bytes().to_vec());
            parts.push(float_bytes(values));
        }
        ids.set(Stage::DataSnapshot, identity("dr.snapshot", &parts));
        ids.set(
            Stage::RowDesign,
            literal("dr.rows", &format!("complete_case.raw={}", self.columns.n_rows())),
        );
        ids.set(Stage::TreatmentGrid, literal("dr.grid", "binary.0_1"));
        ids.set(
            Stage::LearnerFoldsRng,
            Fields::new()
                .wire(&super::contract_identity::estimator_spec_identity(&self.estimator.spec()))
                .word(ctx.rng.master_seed())
                .identity("dr.config"),
        );
        ids.set(Stage::Utility, super::recalc_cell::utility_identity(self.utility));
        ids.set(
            Stage::Identification,
            literal("dr.identification", "checked_study.average_effect"),
        );
        ids.set(
            Stage::ScoreArtifact,
            literal("dr.fit", "complete_case.marginal_scores.retained_cate.v1"),
        );
        ids.set(Stage::Law, literal("dr.law", "weighted_binary_average_effect"));
        ids.set(Stage::Decision, literal("dr.decision", "net_benefit"));
        ids
    }
    fn graph(&self) -> Result<Dag, RecalcRunError> {
        dag_from_edges(self.columns.len(), &self.edges, RecalcRequestCode::InvalidGraph)
    }
    fn data(&self) -> Result<TabularData, RecalcRunError> {
        table_from_columns(&self.columns)
            .map_err(|_| RecalcRunError::Request(RecalcRequestCode::InvalidData))
    }
    fn study(&self, data: TabularData) -> Result<Study, RecalcRunError> {
        Ok(Study::tabular(data)
            .graph(self.graph()?)
            .query(AverageEffectQuery::binary_ate(
                VariableId::from_raw(self.treatment),
                VariableId::from_raw(self.outcome),
            ))
            .estimator(self.estimator.spec())
            .refute(RefuteSuite::None)
            .build()?)
    }
    fn validate(&self) -> Result<(), RecalcRunError> {
        self.utility.validate()?;
        if !self.columns.is_well_formed(NonFinite::MissingAsNan) {
            return Err(RecalcRunError::Request(RecalcRequestCode::InvalidData));
        }
        if self.treatment == self.outcome
            || !self.columns.are_distinct_roles(&[self.treatment, self.outcome])
        {
            return Err(RecalcRunError::Request(RecalcRequestCode::InvalidQuery));
        }
        if let Some(target) = &self.target
            && (!target.are_valid(None)
                || target.depends_on.iter().any(|id| {
                    id.raw() == self.treatment
                        || id.raw() == self.outcome
                        || self.columns.column(id.raw()).is_none()
                }))
        {
            return Err(RecalcRunError::Request(RecalcRequestCode::InvalidTargetWeights));
        }
        Ok(())
    }
}
struct Live {
    prepared: Arc<PreparedStudy>,
    result: Arc<StudyResult>,
    fit_context: ExecutionContext,
    law: LawValue,
    decision: DecisionValue,
    bounds: Vec<(VariableId, f64, f64)>,
}
/// Holds checked prepared computation, scores and an actual optional CATE predictor.
pub struct DrSession {
    previous: StageIdentities,
    live: Option<Live>,
    boundary: Boundary,
    input_rows: u64,
}
impl Default for DrSession {
    fn default() -> Self {
        Self::new()
    }
}
impl DrSession {
    /// Empty in-process workflow.
    #[must_use]
    pub fn new() -> Self {
        Self {
            previous: StageIdentities::new(),
            live: None,
            boundary: Boundary::InProcess,
            input_rows: 0,
        }
    }
    /// Identities-only resume: only real raw data may rebuild; flags do not supply fits/scores.
    #[must_use]
    pub fn resume(previous: StageIdentities, resume: ResumeContext) -> Self {
        Self {
            previous,
            live: None,
            boundary: Boundary::FreshProcess(ResumeContext {
                supplied_data: resume.supplied_data,
                ..ResumeContext::default()
            }),
            input_rows: 0,
        }
    }
    /// Actual state boundary.
    #[must_use]
    pub const fn boundary(&self) -> Boundary {
        self.boundary
    }
    /// Last successful declared stage inputs.
    #[must_use]
    pub const fn identities(&self) -> &StageIdentities {
        &self.previous
    }
    /// Whether actual prepared fit/score state exists.
    #[must_use]
    pub const fn is_live(&self) -> bool {
        self.live.is_some()
    }
    /// Actual marginal scores including original row ids and executed folds.
    #[must_use]
    pub fn score_table(&self) -> Option<&ScoreTable> {
        self.live.as_ref().and_then(|live| live.prepared.score_table())
    }
    /// Exact retained final CATE model; absent for DML or a nonportable learner.
    #[must_use]
    pub fn fitted_effect(&self) -> Option<&FittedEffect> {
        self.live
            .as_ref()
            .and_then(|live| live.result.estimate.as_effect())
            .and_then(|effect| effect.heterogeneity.fitted_effect.as_deref())
    }
    /// Feature names in the retained CATE model's exact role order.
    #[must_use]
    pub fn prediction_columns(&self) -> Option<Vec<String>> {
        let live = self.live.as_ref()?;
        let model = self.fitted_effect()?;
        let super::builder::DataInput::Tabular(data) = &live.prepared.study().data else {
            return None;
        };
        let schema = data.schema();
        model
            .features
            .iter()
            .map(|&id| {
                schema.variables().iter().find(|v| v.id.raw() == id).map(|v| v.name.to_string())
            })
            .collect()
    }
    /// Shared plan for the actual estimator and retained state.
    #[must_use]
    pub fn plan(&self, request: &DrRequest, ctx: &ExecutionContext) -> RecalcPlan {
        self.plan_ids(&request.identities(ctx), request)
    }
    fn plan_ids(&self, ids: &StageIdentities, request: &DrRequest) -> RecalcPlan {
        RecalcPlan::plan(
            &self.previous,
            ids,
            &RecalcCapabilities {
                retarget: RetargetSupport::Supported,
                request: if request.estimator.supported() {
                    RequestSupport::OnGrid
                } else {
                    RequestSupport::Unsupported { supported_route: None }
                },
                boundary: self.boundary,
            },
        )
    }
    /// Predict model-point CATE values. This supplies no profile uncertainty or positivity claim.
    /// # Errors
    /// Missing predictor, different feature schema, nonfinite/outside retained covariate ranges,
    /// cancellation/workspace or learner prediction failures.
    pub fn predict(
        &self,
        features: &[VariableId],
        columns: &[&[f64]],
        nrows: usize,
        ctx: &ExecutionContext,
    ) -> Result<Vec<f64>, RecalcRunError> {
        let live = self.live.as_ref().ok_or(RecalcRunError::NoLiveState(Stage::ScoreArtifact))?;
        let model = self
            .fitted_effect()
            .ok_or(RecalcRunError::Request(RecalcRequestCode::DrPredictorUnavailable))?;
        if features.iter().map(|id| id.raw()).collect::<Vec<_>>() != model.features
            || columns.len() != features.len()
            || columns.iter().any(|col| col.len() != nrows || col.iter().any(|x| !x.is_finite()))
        {
            return Err(RecalcRunError::Request(RecalcRequestCode::DrPredictionSchemaMismatch));
        }
        for (col, (_, lo, hi)) in columns.iter().zip(&live.bounds) {
            if col.iter().any(|x| x < lo || x > hi) {
                return Err(RecalcRunError::Request(RecalcRequestCode::DrPredictionOutOfSupport));
            }
        }
        let (scoped, publication) = super::recalc_receipt::begin_recalc_publication(
            Some(ctx),
            crate::planner::lowered::ProgramCell::RecalculationDoublyRobust,
            "antecedent.recalc_dr.DrSession.predict",
        )?;
        let predicted = model.predict(features, columns, nrows, &scoped).map_err(|e| {
            RecalcRunError::Execution(antecedent_estimate::EstimationError::from(e).into())
        });
        publication.finish(predicted)
    }
    /// Export frozen marginal scores for the existing independent score resume consumer.
    /// # Errors
    /// Missing live scores, or an invalid frozen score/identity binding.
    pub fn export_scores(&self) -> Result<FrozenScoreTable, RecalcRunError> {
        super::recalc_cell::freeze(
            self.score_table().ok_or(RecalcRunError::NoLiveState(Stage::ScoreArtifact))?,
            &self.previous,
            self.input_rows,
            RetargetSupport::Supported,
        )
    }
    /// Export the original fitted response and predictor through the existing result codec.
    /// The producing RNG/context is retained: an export context does not redefine the fit.
    /// # Errors
    /// Missing predictor/live result, or the contracted-result codec refuses its source binding.
    pub fn export_predictor_result(
        &self,
        _ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, RecalcRunError> {
        let live = self.live.as_ref().ok_or(RecalcRunError::NoLiveState(Stage::ScoreArtifact))?;
        if self.fitted_effect().is_none() {
            return Err(RecalcRunError::Request(RecalcRequestCode::DrPredictorUnavailable));
        }
        Ok(live.prepared.encode_contracted_result(
            &live.result,
            "recalc-dr-predictor",
            &live.fit_context,
        )?)
    }

    /// Export the retained predictor with an explicitly supplied, snapshot-bound source table.
    ///
    /// The artifact includes every source row and column. The retained fit context supplies
    /// the producing execution settings; the caller's context supplies resource admission and
    /// cancellation. A consumer must still verify the checked operation and its source replay.
    ///
    /// # Errors
    /// Missing live predictor, a mismatched source table, or a source-export refusal.
    pub fn export_predictor_result_with_source(
        &self,
        data: &TabularData,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, RecalcRunError> {
        if ctx.cancellation.is_cancelled() {
            return Err(crate::CausalError::Cancelled { stage: "recalc.dr_source_export" }.into());
        }
        let live = self.live.as_ref().ok_or(RecalcRunError::NoLiveState(Stage::ScoreArtifact))?;
        if self.fitted_effect().is_none() {
            return Err(RecalcRunError::Request(RecalcRequestCode::DrPredictorUnavailable));
        }
        let mut replay_ctx = live.fit_context.clone();
        replay_ctx.admission = ctx.admission.clone();
        replay_ctx.cancellation = ctx.cancellation.clone();
        let bytes = live.prepared.encode_contracted_result_with_source(
            &live.result,
            data,
            "recalc-dr-predictor",
            &replay_ctx,
        )?;
        if ctx.cancellation.is_cancelled() {
            return Err(crate::CausalError::Cancelled { stage: "recalc.dr_source_export" }.into());
        }
        Ok(bytes)
    }
}
fn recomputed(plan: &RecalcPlan, stage: Stage) -> bool {
    matches!(plan.status(stage), Some(StageStatus::Recomputed { .. }))
}
/// Prepared study, retained result, fit context and effect-model feature bounds of one DR stage.
type DrStage =
    (Arc<PreparedStudy>, Arc<StudyResult>, ExecutionContext, Vec<(VariableId, f64, f64)>);

/// Score-artifact stage: fits and retains the DR study, or reuses the live one, with the effect-model feature bounds.
fn dr_stage(
    request: &DrRequest,
    plan: &RecalcPlan,
    held: Option<&Live>,
    recorder: &mut ReceiptRecorder,
    ctx: &ExecutionContext,
) -> Result<DrStage, RecalcRunError> {
    Ok(if recomputed(plan, Stage::ScoreArtifact) {
        let cache = CrossfitNuisanceCache::charged_to(ctx);
        let (((built, score_builds), final_fits), all_fits) = count_resolved_fits(|| {
            count_dr_final_fits(|| {
                count_aipw_score_builds(|| {
                    cache
                        .scope(|| -> Result<_, RecalcRunError> {
                            let data = request.data()?;
                            let (prepared, result) = if recomputed(plan, Stage::Identification) {
                                let prepared = request.study(data)?.prepare(ctx)?;
                                recorder.record(Counter::Identification, 1);
                                let result = prepared.estimate_retained(ctx)?;
                                (prepared, result)
                            } else {
                                let mut prepared = held
                                    .ok_or(RecalcRunError::NoLiveState(Stage::Identification))?
                                    .prepared
                                    .as_ref()
                                    .clone();
                                let result = prepared.refresh_dr_configuration(
                                    data,
                                    request.estimator.spec(),
                                    ctx,
                                )?;
                                (prepared, result)
                            };
                            if prepared.score_table().is_none() {
                                return Err(RecalcRunError::Request(
                                    RecalcRequestCode::DrScoresUnavailable,
                                ));
                            }
                            let bounds = feature_bounds(request, &prepared, &result)?;
                            Ok((Arc::new(prepared), Arc::new(result), ctx.clone(), bounds))
                        })
                        .0
                })
            })
        });
        recorder.record(
            Counter::FoldFit,
            all_fits
                .checked_sub(final_fits)
                .ok_or(RecalcRunError::Request(RecalcRequestCode::DrFitCounterMismatch))?,
        );
        recorder.record(Counter::ModelFit, final_fits);
        recorder.record(Counter::ScoreComputation, score_builds);
        built?
    } else {
        let live = held.ok_or(RecalcRunError::NoLiveState(Stage::ScoreArtifact))?;
        (
            Arc::clone(&live.prepared),
            Arc::clone(&live.result),
            live.fit_context.clone(),
            live.bounds.clone(),
        )
    })
}

/// Observed range of every feature the fitted heterogeneous-effect model reads, over the score table rows.
fn feature_bounds(
    request: &DrRequest,
    prepared: &PreparedStudy,
    result: &StudyResult,
) -> Result<Vec<(VariableId, f64, f64)>, RecalcRunError> {
    let mut bounds = Vec::new();
    if let Some(model) =
        result.estimate.as_effect().and_then(|e| e.heterogeneity.fitted_effect.as_ref())
    {
        let table = prepared
            .score_table()
            .ok_or(RecalcRunError::Request(RecalcRequestCode::DrScoresUnavailable))?;
        // Convert the row ids once, then take both bounds of each feature in a single pass.
        let rows: Vec<usize> = table
            .row_index
            .iter()
            .map(|row| usize::try_from(row.get()))
            .collect::<Result<_, _>>()
            .map_err(|_| RecalcRunError::Request(RecalcRequestCode::DrScoresUnavailable))?;
        for &id in &model.features {
            let values = request
                .columns
                .values(id)
                .ok_or(RecalcRunError::Request(RecalcRequestCode::InvalidData))?;
            let (lo, hi) =
                rows.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &row| {
                    (lo.min(values[row]), hi.max(values[row]))
                });
            bounds.push((VariableId::from_raw(id), lo, hi));
        }
    }
    Ok(bounds)
}

/// Execute checked preparation/refresh, score-law retarget and decision stages with actual fits.
/// # Errors
/// Unsupported PLR/trimmed requests, unavailable state, invalid roles/weights, failed checked
/// preparation/fits or receipts. Failures leave the prior successful state unchanged.
pub fn execute_dr_with_receipt(
    session: &mut DrSession,
    request: &DrRequest,
    ctx: &ExecutionContext,
) -> Result<RecalcOutcome, RecalcRunError> {
    let (_scoped, publication) = super::recalc_receipt::begin_recalc_publication(
        Some(ctx),
        crate::planner::lowered::ProgramCell::RecalculationDoublyRobust,
        "antecedent.recalc_dr.DrSession.execute",
    )?;
    request.validate()?;
    let requested = request.identities(ctx);
    let plan = session.plan_ids(&requested, request);
    if !plan.is_executable() {
        return Err(RecalcRunError::Refused(Box::new(plan)));
    }
    if ctx.cancellation.is_cancelled() {
        return Err(RecalcRunError::Request(RecalcRequestCode::Cancelled));
    }
    if let (Some(target), Some(table)) = (&request.target, session.score_table())
        && !recomputed(&plan, Stage::Identification)
        && !recomputed(&plan, Stage::ScoreArtifact)
        && (target.weights.len() != table.n_rows
            || target.depends_on.iter().any(|id| !table.adjustment_set.contains(id)))
    {
        return Err(RecalcRunError::Request(RecalcRequestCode::InvalidTargetWeights));
    }
    if recomputed(&plan, Stage::ScoreArtifact) {
        let n = request.columns.n_rows() as u64;
        let p = request.columns.len() as u64;
        let bytes = n
            .saturating_mul(p.saturating_add(32))
            .saturating_mul(128)
            .saturating_add(p.saturating_mul(p).saturating_mul(128));
        if ctx.memory_limit_bytes().into_iter().any(|limit| bytes > limit) {
            return Err(RecalcRunError::Request(RecalcRequestCode::MemoryBudgetExceeded));
        }
    }
    let mut recorder = ReceiptRecorder::new();
    let held = session.live.as_ref();
    let (prepared, result, fit_context, bounds) =
        dr_stage(request, &plan, held, &mut recorder, ctx)?;
    let law = if recomputed(&plan, Stage::Law) {
        let table = prepared
            .score_table()
            .ok_or(RecalcRunError::Request(RecalcRequestCode::DrScoresUnavailable))?;
        let ones;
        let (weights, parents) = if let Some(target) = &request.target {
            (target.weights.as_slice(), target.depends_on.as_slice())
        } else {
            ones = vec![1.; table.n_rows];
            (ones.as_slice(), &[][..])
        };
        let retarget = prepared.retarget_retained(weights, parents, ctx)?;
        let effect = retarget
            .estimate
            .as_effect()
            .ok_or(RecalcRunError::Request(RecalcRequestCode::DrEffectUnavailable))?;
        recorder.record(Counter::Reweight, 1);
        LawValue { ate: effect.ate, std_error: effect.se_analytic() }
    } else {
        held.ok_or(RecalcRunError::NoLiveState(Stage::Law))?.law
    };
    let decision = if recomputed(&plan, Stage::Decision) {
        decide(law, request.utility, &mut recorder)?
    } else {
        held.ok_or(RecalcRunError::NoLiveState(Stage::Decision))?.decision
    };
    let receipt = recorder.finish(&plan)?;
    session.live = Some(Live { prepared, result, fit_context, law, decision, bounds });
    session.previous = requested;
    session.boundary = Boundary::InProcess;
    session.input_rows = request.columns.n_rows() as u64;
    publication.finish(Ok(RecalcOutcome { plan, receipt, law, decision }))
}
