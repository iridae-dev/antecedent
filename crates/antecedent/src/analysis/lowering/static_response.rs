//! Lowering of the static response cells: DAG, PAG and CPDAG response curves, the
//! co-determined joint response, and the mixed-graph response.
//!
//! Layer one is the world-indexed target the query asks for: one world per grid
//! level of a mean curve, one joint world for an intervention response, and the
//! response-derivative functional for derivatives and Jacobians. An intervention the
//! world algebra cannot state (a callback action) lowers to the typed response
//! functional keyed by the query's digest. Layer two retains
//! the identification preparation would compute. Layer three reads the estimator the
//! route record resolved, its nuisance models over the identified adjustment set, the
//! cross-fitting split and the multiplier band the response options declare. Layer
//! five states that the response nuisances are not one quoted adjustment design.
//!
//! The shared assembly here also serves the structural family.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::ClaimKind;
use antecedent_core::{
    AssumptionSet, ByteEstimates, CancellationPoint, CausalSchema, Conditioning, EvidenceClaims,
    GraphFamily, InferenceSelection, Intervention, InterventionWorld, ModelAssumptions,
    ObservationUnit, Operator, OperatorDeclaration, OperatorEffect, OperatorGraph, OperatorPorts,
    OperatorRole, OutcomeQuantity, PhysicalEffect, PhysicalOperator, QuantityUnits,
    ResponseFunctional, ResponseQuery, ScientificTarget, ScientificTargetError, ScientificWorldId,
    SourceDependencyId, TargetForm, TimeFrame, Value, VariableId, WorldAction, WorldBinding,
    WorldCollection,
};
use antecedent_data::TableView;

use super::LoweringContext;
use crate::analysis::IdentificationCache;
use crate::analysis::execute::RouteInput;
use crate::analysis::prepared::CachedStaticIdentification;
use crate::error::CausalError;
use crate::planner::PhysicalExecutionPlan;
use crate::planner::lowered::{
    ClaimDemand, DesignShape, FunctionalKind, IdentificationLayer, LoweredParts, LoweredProgram,
    LoweringDepth, PhysicalLayer, ProblemTarget, ScientificProblem, UncertaintyReading,
};
use crate::planner::statistical::{
    DeclaredProgram, FoldPlan, ModelRole, ModelSlot, PosteriorPlan, Realization, ResampleUnit,
    ResamplingMethod, ResamplingPlan, StatisticalProgram,
};
use crate::{EstimatorId, GraphClass, IdentifierId, InferenceMode};

/// Why a response route quotes no adjustment-design width.
const RESPONSE_WIDTH: &str = "response nuisances are fitted on spline, cell or plug-in bases \
                              sized at execution, not on one quoted adjustment design";
/// Observation unit every static response world reads.
const ROW_UNIT: &str = "row";
/// Units of an outcome whose schema declares none.
const UNSPECIFIED_UNITS: &str = "unspecified";
/// Source dependency every read and fit of these programs names.
const SOURCE_DEPENDENCY: u64 = 1;

/// Lower one cell of this family.
pub(super) fn lower(cx: &LoweringContext<'_>) -> Result<LoweredProgram, CausalError> {
    let (data, query, family, class) = match cx.input {
        Some(RouteInput::StaticResponseDag { data, query, .. }) => {
            (data, query, GraphFamily::Dag, false)
        }
        Some(RouteInput::StaticResponsePag { data, query, .. }) => {
            (data, query, GraphFamily::Pag, true)
        }
        Some(RouteInput::StaticResponseCpdag { data, query, .. }) => {
            (data, query, GraphFamily::Cpdag, true)
        }
        Some(RouteInput::CodeterminedJoint { data, query, .. }) => {
            (data, query, GraphFamily::CoDetermined, false)
        }
        Some(RouteInput::MixedAdmgResponse { data, query }) => {
            let family = if cx.study.graph.class() == GraphClass::TemporalAdmg {
                GraphFamily::TemporalAdmg
            } else {
                GraphFamily::Admg
            };
            (data, query, family, false)
        }
        _ => return Err(super::not_lowered_by("static response", cx)),
    };
    let study = cx.study;
    let identification = retain_or_defer(cx)?;
    let cache = retained_static(&identification);
    let assumptions = cache
        .as_ref()
        .map_or_else(AssumptionSet::new, |cache| cache.identification.required_assumptions.clone());
    let key = super::query_digest(&study.query);
    // A query whose worlds are not portable (for example a callback intervention)
    // lowers to its typed functional rather than a target that misstates it.
    let target = response_target(
        data.schema(),
        query,
        family,
        assumptions,
        inference_selection(&study.settings.inference),
        key,
    )
    .unwrap_or_else(|_| ProblemTarget::QueryFunctional {
        kind: FunctionalKind::InterventionalDistribution,
        outcome: query.functional.outcome_ids().first().copied(),
        query: key,
    });
    let estimator = record_estimator(cx);
    let adjustment: &[VariableId] = match cache.as_ref() {
        Some(cache) => &cache.estimand.adjustment_set,
        None => &[],
    };
    let models = response_models(estimator, query, adjustment);
    let (folds, resampling) = response_sampling(cx, estimator, query);
    assemble(
        cx,
        CellProgram {
            target,
            identification,
            realization: RealizationChoice::Declared,
            models,
            folds,
            resampling,
            intervenes: true,
            width: RESPONSE_WIDTH,
            claim: ClaimDemand {
                uncertainty: if class {
                    UncertaintyReading::Envelope
                } else {
                    declared_uncertainty(&study.settings.inference)
                },
                kind: Some(ClaimKind::Response),
            },
        },
    )
}

/// The cross-fitting split and resampling the resolved response estimator runs.
///
/// The doubly robust and Riesz estimators cross-fit on the study's response
/// options, and the joint-cell estimator on its own fold count. A frequentist mean
/// curve with a simultaneous band draws row-level wild multipliers. The functional
/// plug-in resamples with the study's bootstrap request. Every other response
/// estimator reports influence-function or posterior uncertainty and draws nothing.
fn response_sampling(
    cx: &LoweringContext<'_>,
    estimator: Option<EstimatorId>,
    query: &ResponseQuery,
) -> (Option<FoldPlan>, Resampling) {
    let options = cx.study.response_options.clone().unwrap_or_default();
    let frequentist = matches!(cx.study.settings.inference, InferenceMode::Frequentist);
    let folds = match estimator {
        Some(EstimatorId::ResponseKennedyDr | EstimatorId::ResponseRieszAde) if frequentist => {
            Some(FoldPlan { folds: options.folds, unit: ResampleUnit::Row, embargo: None })
        }
        Some(EstimatorId::CellAipw) => Some(FoldPlan {
            folds: antecedent_estimate::CellSaturatedAipw::new().folds,
            unit: ResampleUnit::Row,
            embargo: None,
        }),
        _ => None,
    };
    let resampling = match (estimator, &query.functional, options.simultaneous_replicates) {
        (Some(EstimatorId::FunctionalEffect), _, _) => Resampling::Declared,
        (
            Some(EstimatorId::ResponseKennedyDr),
            ResponseFunctional::MeanCurve { .. },
            Some(replicates),
        ) if frequentist && replicates > 0 => Resampling::Plan(ResamplingPlan {
            method: ResamplingMethod::Bootstrap,
            replicates,
            unit: ResampleUnit::Row,
        }),
        _ => Resampling::Off,
    };
    (folds, resampling)
}

/// The target a static response query asks for. `key` is the canonical digest of
/// the study's query, which keys a derivative functional.
///
/// # Errors
///
/// The outcome is not in `schema`, a grid does not resolve, or an intervention is not
/// a portable world action.
fn response_target(
    schema: &CausalSchema,
    query: &ResponseQuery,
    family: GraphFamily,
    assumptions: AssumptionSet,
    inference: InferenceSelection,
    key: [u8; 32],
) -> Result<ProblemTarget, CausalError> {
    let form = match &query.functional {
        ResponseFunctional::MeanCurve { outcome, treatment } => {
            let binding = response_world_binding(schema, query, *outcome)?;
            let worlds = treatment
                .grid
                .values()?
                .into_iter()
                .zip(0_u32..)
                .map(|(level, id)| {
                    response_world(
                        id,
                        [Intervention::set(treatment.variable, Value::f64(level))],
                        false,
                        &binding,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            TargetForm::Worlds(WorldCollection::new(worlds).map_err(target_error)?)
        }
        ResponseFunctional::InterventionResponse { outcome, interventions } => {
            let binding = response_world_binding(schema, query, *outcome)?;
            TargetForm::World(response_world(0, interventions.iter().cloned(), false, &binding)?)
        }
        ResponseFunctional::AverageDerivative { outcome, .. }
        | ResponseFunctional::PointDerivative { outcome, .. } => {
            return Ok(ProblemTarget::QueryFunctional {
                kind: FunctionalKind::ResponseDerivative,
                outcome: Some(*outcome),
                query: key,
            });
        }
        ResponseFunctional::DirectionalDerivative { outcomes, .. }
        | ResponseFunctional::Jacobian { outcomes, .. } => {
            return Ok(ProblemTarget::QueryFunctional {
                kind: FunctionalKind::ResponseDerivative,
                outcome: outcomes.first().copied(),
                query: key,
            });
        }
    };
    Ok(ProblemTarget::Target(ScientificTarget::new(
        form,
        ModelAssumptions::new(family, assumptions),
        inference,
    )))
}

/// Population, observation unit, outcome quantity and conditioning shared by every
/// world of one static response on `outcome`. A mean reads the outcome's declared
/// units; any other outcome functional is dimensionless.
///
/// # Errors
///
/// `outcome` is not in `schema`, or the population or units are not usable.
pub(crate) fn response_world_binding(
    schema: &CausalSchema,
    query: &ResponseQuery,
    outcome: VariableId,
) -> Result<WorldBinding, CausalError> {
    let units = if query.outcome_functional.is_mean() {
        QuantityUnits::new(schema.get(outcome)?.unit.as_deref().unwrap_or(UNSPECIFIED_UNITS))
            .map_err(target_error)?
    } else {
        QuantityUnits::dimensionless()
    };
    WorldBinding::new(
        query.target_population.clone(),
        ObservationUnit::new(ROW_UNIT).map_err(target_error)?,
        OutcomeQuantity::new(outcome, query.outcome_functional.clone(), units)
            .map_err(target_error)?,
        Conditioning::unconditional(),
    )
    .map_err(target_error)
}

/// One static decision-time world setting `interventions`.
///
/// # Errors
///
/// The interventions are empty, repeat a variable, or are not portable.
pub(crate) fn response_world(
    id: u32,
    interventions: impl IntoIterator<Item = Intervention>,
    reference: bool,
    binding: &WorldBinding,
) -> Result<InterventionWorld, CausalError> {
    let action = WorldAction::at_decision(interventions).map_err(target_error)?;
    InterventionWorld::new(
        ScientificWorldId::from_raw(id),
        action,
        reference,
        binding.clone(),
        TimeFrame::static_decision(),
    )
    .map_err(target_error)
}

/// Nuisance and outcome models the resolved response estimator fits.
fn response_models(
    estimator: Option<EstimatorId>,
    query: &ResponseQuery,
    adjustment: &[VariableId],
) -> Vec<ModelSlot> {
    let Some(estimator) = estimator else { return Vec::new() };
    let family = estimator.kernel_label();
    let treatments = query.functional.treatment_ids();
    let regressors = union(&treatments, adjustment);
    let mut models: Vec<_> = query
        .functional
        .outcome_ids()
        .into_iter()
        .map(|outcome| slot(ModelRole::Outcome, family, &regressors, Some(outcome)))
        .collect();
    match estimator {
        EstimatorId::ResponseKennedyDr => {
            models.push(slot(
                ModelRole::Propensity,
                family,
                adjustment,
                treatments.first().copied(),
            ));
        }
        EstimatorId::CellAipw => {
            // One propensity over the joint treatment cells, not one per treatment.
            models.push(slot(ModelRole::Propensity, family, adjustment, None));
        }
        EstimatorId::ResponseRieszAde => {
            models.push(slot(ModelRole::Nuisance, family, &regressors, None));
        }
        _ => {}
    }
    models
}

/// How a cell's resampling departs from the study's declared bootstrap request.
pub(super) enum Resampling {
    /// The route resamples as the study declares.
    Declared,
    /// The route does not resample; its uncertainty comes from elsewhere.
    Off,
    /// The route draws this plan.
    Plan(ResamplingPlan),
}

/// Whether a cell's realization is the study's declared inference.
pub(super) enum RealizationChoice {
    /// The declared inference realization and posterior plan.
    Declared,
    /// The realization the route actually runs.
    Override {
        /// Realization.
        realization: Realization,
        /// Posterior computation, when the realization is a posterior.
        posterior: Option<PosteriorPlan>,
    },
}

/// Everything one cell of the response, mediation or structural-model families states.
pub(super) struct CellProgram {
    pub(super) target: ProblemTarget,
    pub(super) identification: IdentificationLayer,
    pub(super) realization: RealizationChoice,
    pub(super) models: Vec<ModelSlot>,
    pub(super) folds: Option<FoldPlan>,
    pub(super) resampling: Resampling,
    /// Whether the program sets an intervention world.
    pub(super) intervenes: bool,
    /// Why the route quotes no adjustment-design width.
    pub(super) width: &'static str,
    pub(super) claim: ClaimDemand,
}

/// Assemble a complete lowered program for `cell`.
///
/// The identifier and estimator are the ones the route record resolved. The design
/// shape is not design-based and carries no rows or columns, so the physical record
/// keeps the planner's sizing and is not re-planned.
///
/// # Errors
///
/// An operator declaration is refused, a declaration name is blank, or a decision
/// goal demands a carrier the realization cannot publish.
pub(super) fn assemble(
    cx: &LoweringContext<'_>,
    cell: CellProgram,
) -> Result<LoweredProgram, CausalError> {
    let study = cx.study;
    let plan = cx.plan;
    let record = &plan.logical.record;
    let identifier =
        record.identifier.as_deref().and_then(|name| name.parse::<IdentifierId>().ok());
    let estimator = record_estimator(cx);
    let scientific = ScientificProblem {
        runtime_query: super::has_runtime_callback(&study.query).then(|| study.query.clone()),
        identity_scope: if super::has_runtime_callback(&study.query) {
            crate::planner::lowered::ProgramIdentityScope::RuntimeCallbackDeclarationOnly
        } else {
            crate::planner::lowered::ProgramIdentityScope::Semantic
        },
        target: cell.target,
        plan_id: Arc::clone(&record.plan_id),
        data: record.data_classification,
        graph_class: study.graph.class().as_str(),
        query_variables: Arc::clone(&record.query_variables),
        source_digest: None,
        support_coordinate: crate::analysis::contract::matrix_coordinate(study).map(Arc::from),
        supported: matches!(study.support_status(), Some(crate::support::CellStatus::Supported)),
        support_status: study.support_status,
    };
    let design = DesignShape::not_design_based(cell.width);
    let mut statistical = StatisticalProgram::declared(DeclaredProgram {
        identifier,
        estimator,
        inference: &study.settings.inference,
        bootstrap_replicates: study.settings.bootstrap_replicates,
        sampling_design: study.declared.sampling_design,
        design,
        operators: program_operators(cell.intervenes)?,
    })?;
    if let RealizationChoice::Override { realization, posterior } = cell.realization {
        statistical.realization = realization;
        statistical.posterior = posterior;
    }
    statistical.models = Arc::from(cell.models);
    statistical.folds = cell.folds;
    match cell.resampling {
        Resampling::Declared => {}
        Resampling::Off => statistical.resampling = None,
        Resampling::Plan(resampling) => statistical.resampling = Some(resampling),
    }
    let draws = statistical.resampling.is_some() || statistical.posterior.is_some();
    let physical = PhysicalLayer {
        operators: Arc::from(physical_operators(plan, cell.intervenes, draws)?),
        design,
    };
    let evidence = super::decision::evidence_program(cx, None, &statistical)?;
    Ok(LoweredParts {
        cell: cx.cell,
        depth: LoweringDepth::Complete,
        scientific,
        identification: cell.identification,
        statistical,
        evidence,
        physical,
        claim: cell.claim,
    }
    .finish())
}

/// Identify at compile what preparation would identify and retain it.
///
/// A study whose identification refuses keeps a deferred layer that records why:
/// preparation then identifies and refuses exactly as before, and a one-shot run
/// that never prepares is not refused at compile.
///
/// # Errors
///
/// Compile was cancelled.
pub(super) fn retain_or_defer(
    cx: &LoweringContext<'_>,
) -> Result<IdentificationLayer, CausalError> {
    match super::retain_identification(cx, None) {
        Ok(layer) => Ok(layer),
        Err(error @ CausalError::Cancelled { .. }) => Err(error),
        Err(_) => Ok(super::identification_refused_at_compile()),
    }
}

/// The static identification product a retained layer installs, when it has one.
pub(super) fn retained_static(
    layer: &IdentificationLayer,
) -> Option<Arc<CachedStaticIdentification>> {
    let IdentificationLayer::Retained(retained) = layer else { return None };
    retained.caches().iter().find_map(|cache| match cache {
        IdentificationCache::Static(cache) => Some(Arc::clone(cache)),
        _ => None,
    })
}

/// The estimator the route record resolved.
pub(super) fn record_estimator(cx: &LoweringContext<'_>) -> Option<EstimatorId> {
    cx.plan.logical.record.estimator.as_deref().and_then(|name| name.parse::<EstimatorId>().ok())
}

/// The inference label a scientific target carries.
pub(super) const fn inference_selection(inference: &InferenceMode) -> InferenceSelection {
    match inference {
        InferenceMode::Frequentist => InferenceSelection::Frequentist,
        InferenceMode::Bayesian(_) => InferenceSelection::Bayesian,
    }
}

/// How the uncertainty of the declared realization is read.
pub(super) const fn declared_uncertainty(inference: &InferenceMode) -> UncertaintyReading {
    match inference {
        InferenceMode::Frequentist => UncertaintyReading::Sampling,
        InferenceMode::Bayesian(_) => UncertaintyReading::Posterior,
    }
}

/// One fitted model.
pub(super) fn slot(
    role: ModelRole,
    family: &str,
    inputs: &[VariableId],
    output: Option<VariableId>,
) -> ModelSlot {
    ModelSlot { role, family: Arc::from(family), inputs: Arc::from(inputs), output }
}

/// `first` followed by the members of `second` it lacks, in order.
pub(super) fn union(first: &[VariableId], second: &[VariableId]) -> Vec<VariableId> {
    let mut joined = first.to_vec();
    for variable in second {
        if !joined.contains(variable) {
            joined.push(*variable);
        }
    }
    joined
}

/// Read and fit edges, with the intervention edge when the program sets a world.
///
/// The read is provenance, the fit is execution, and the intervention is causal.
///
/// # Errors
///
/// An operator declaration is refused. These declarations are fixed.
fn program_operators(intervenes: bool) -> Result<Vec<Operator>, CausalError> {
    let mut operators = vec![operator(
        OperatorEffect::Read,
        OperatorGraph::Provenance,
        &[OperatorRole::Population],
        &[OperatorRole::Outcome],
        EvidenceClaims::observation_read(),
    )?];
    if intervenes {
        operators.push(operator(
            OperatorEffect::Fit,
            OperatorGraph::Execution,
            &[OperatorRole::Outcome, OperatorRole::WorldOrSchedule],
            &[OperatorRole::FitHandle],
            EvidenceClaims::nuisance_fit(),
        )?);
        operators.push(operator(
            OperatorEffect::Intervene,
            OperatorGraph::Causal,
            &[OperatorRole::Population],
            &[OperatorRole::WorldOrSchedule],
            EvidenceClaims::none(),
        )?);
    } else {
        operators.push(operator(
            OperatorEffect::Fit,
            OperatorGraph::Execution,
            &[OperatorRole::Outcome],
            &[OperatorRole::FitHandle],
            EvidenceClaims::nuisance_fit(),
        )?);
    }
    Ok(operators)
}

fn operator(
    effect: OperatorEffect,
    graph: OperatorGraph,
    inputs: &[OperatorRole],
    outputs: &[OperatorRole],
    claims: EvidenceClaims,
) -> Result<Operator, CausalError> {
    let declaration = OperatorDeclaration::new(
        effect,
        graph,
        OperatorPorts::new(inputs.iter().copied(), outputs.iter().copied()),
    )
    .with_evidence_claims(claims);
    Operator::new(declaration).map_err(|error| CausalError::Compile { message: error.to_string() })
}

/// Physical read and fit, with the intervention when the program sets a world.
///
/// Byte estimates come from the plan record; a record without them leaves them
/// absent rather than declaring a size. `draws` declares a resample cancellation
/// point on the fit, for bootstrap replicates and posterior draws alike.
///
/// # Errors
///
/// An operator declaration is refused.
fn physical_operators(
    plan: &PhysicalExecutionPlan,
    intervenes: bool,
    draws: bool,
) -> Result<Vec<PhysicalOperator>, CausalError> {
    let copy = plan.record.estimated_copy_bytes;
    let workspace = plan.record.workspace_bytes;
    let read =
        copy.map_or_else(ByteEstimates::absent, |copy| ByteEstimates::absent().with_output(copy));
    let mut fit = ByteEstimates::absent();
    if let Some(workspace) = workspace {
        fit = fit.with_scratch(workspace);
    }
    if let Some(copy) = copy {
        fit = fit.with_retained(copy);
    }
    let source = SourceDependencyId::from_raw(SOURCE_DEPENDENCY);
    let mut fit_operator =
        PhysicalOperator::declare(PhysicalEffect::Fit).source(source).estimates(fit);
    if draws {
        fit_operator = fit_operator.cancellation_point(CancellationPoint::Resample);
    }
    let mut operators = vec![
        PhysicalOperator::declare(PhysicalEffect::Read).source(source).estimates(read).build(),
        fit_operator.build(),
    ];
    if intervenes {
        operators.push(PhysicalOperator::declare(PhysicalEffect::Intervene).build());
    }
    operators
        .into_iter()
        .map(|built| built.map_err(|error| CausalError::Compile { message: error.to_string() }))
        .collect()
}

#[allow(clippy::needless_pass_by_value, reason = "Result::map_err consumes its error")]
pub(super) fn target_error(error: ScientificTargetError) -> CausalError {
    CausalError::Compile { message: format!("scientific target: {error}") }
}

// What each capability unit this family lowers states: its claim is composed from this
// statement (ADR 0034).

crate::support::statement! {
    operation: crate::support::units_generated::RESPONSE_JOINT_LINEAR_WORLDS,
    estimand: "Joint linear response of the compiled worlds with shared covariance.",
    applies: "The retained data and target coordinates specified by the checked request.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Joint linear response of the compiled worlds with shared covariance.",
    reference: "assurance/verification/provenance/response.joint_linear_worlds.toml",
    guarantee: "response_joint_linear_worlds",
    graph_class: "The checked Rust model, query or source declaration.",
    question: "Joint linear response of the compiled worlds with shared covariance.",
}

// What each route cell this module lowers states, on the coordinates it holds on (ADR 0034).

crate::support::statement! {
    operation: super::RouteCell::CodeterminedJoint,
    when: [crate::support::SupportInference::Bayesian],
    states: "Same-tier joint do(t1, t2) on the CoDetermined tier-closure ADMG via the Bayesian \
        response.bayesian cell: the outcome regression on the treatments and the closure's \
        generalized adjustment set (the tier identification the Frequentist cell.aipw cell uses) \
        is additive in the treatments, so the published level is that model's joint level, not \
        the saturated cell mean cell.aipw estimates. A law with a treatment interaction is \
        answered by the additive model, not by the saturated mean.",
}

crate::support::statement! {
    operation: super::RouteCell::CodeterminedJoint,
    when: [crate::support::SupportInference::Frequentist],
    states: "Same-tier joint do(T1,T2) on the CoDetermined closure ADMG via Frequentist \
        cell.aipw. Identification is joint ADMG adjustment on the known closure, not a supplied \
        Admg response plug-in.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::Admg],
    states: "Every identified completion of a Cpdag or Pag (every DAG of the Markov class, every \
        MAG completion of a PAG read as its most-confounded ADMG) is identified by one adjustment \
        set valid for the derivative, and an Admg is identified by the adjustment criterion on \
        its proper back-door graph, so a latent common cause stays in the graph; the estimator is \
        fitted on that set and is checked against the exact rational least-squares structural \
        slope of a confounded linear law (the confounded slope is not what a route publishes).",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalAdmg],
    states: "The TemporalAdmg functional is the static ADMG functional after the contemporaneous \
        projection: each variable appears once, at lag 0, with the same directed and bidirected \
        edges. general.id and the static estimator run on that projection. A variable at more \
        than one lag is refused rather than retargeted onto a different estimand. The rows are \
        read as the consecutive times of one series. Frequentist: the whole projected plug-in is \
        refit on circular blocks of consecutive rows (block length the structural rule for a lag \
        span of one; IntervalMethod CircularBlockSe, dependence circular_block:row_block), and \
        the trial-to-target IPW SE is the Newey-West long-run variance of its per-row influence \
        at that length. Bayesian: the Bayesian bootstrap shares one Dirichlet weight per block of \
        consecutive rows (trial rows of a transport share their block's weight). A declared \
        independent-subject or clustered-panel design refuses the draw with a typed reason naming \
        the next attempt (a row-level draw is not allowed under either, and the table has no \
        subject or cluster labels); without replicates the frequentist point stands.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalAdmg],
    states: "The random common cause applies only to the adjustment fit and is reported as not \
        applicable for the plug-in, because the ID plug-in has no adjustment set to which a \
        covariate could be added.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "These verdicts speak to the estimator's behaviour under perturbation of the data it \
        was given and do not certify identification. ATE-shaped contrast refuters do not apply.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Bayesian],
    states: "Same identification as Frequentist; Bayesian uses the existing functional.effect \
        draw path. Not HMC.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Bayesian],
    states: "Same identification as Frequentist; each grid level uses the existing \
        functional.effect Bayesian-bootstrap path (not HMC, not bayesian.gcomp).",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Frequentist],
    states: "Bidirected edges stay bidirected; this is not g-computation and not transport.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Frequentist],
    states: "Not gcomp; not transport. Bidirected edges stay bidirected; this is not \
        g-computation on a coerced DAG and not transport. MeanCurve is the identified \
        P(Y|do(X=x)) grid.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::Admg, crate::support::SupportValidation::Cheap],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check), and the central finite difference of the \
        identified intervention levels against the published derivative on its reported scale.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::Admg, crate::support::SupportValidation::Full],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check), and the central finite difference of the \
        identified intervention levels against the published derivative on its reported scale, \
        and a whole-procedure row bootstrap of the derivative whose 95% range must contain the \
        published value.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportGraphClass::Admg, crate::support::SupportValidation::Cheap],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check) (a multivariate point is Supported only \
        when it lies within the marginal ranges and no farther from its nearest observed \
        treatment row than 95% of the rows are from their own nearest other row); the \
        contrast-shaped finite difference has no plug-in for a vector-valued derivative and is \
        not reported.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportGraphClass::Admg, crate::support::SupportValidation::Full],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check) (a multivariate point is Supported only \
        when it lies within the marginal ranges and no farther from its nearest observed \
        treatment row than 95% of the rows are from their own nearest other row); the \
        contrast-shaped finite difference has no plug-in for a vector-valued derivative and is \
        not reported, and a whole-procedure row bootstrap of the derivative whose 95% range must \
        contain the published value.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Contrast-shaped ATE refuters are not supported.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportValidation::None],
    states: "Cheap/full run plugin-level overlap / sampling-stability on the intervention mean.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Cheap],
    states: "Checks: support of the published curve; a placebo treatment (the treatment column \
        permuted; the refit curve must be flat).",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "A TemporalAdmg curve is read through its contemporaneous ADMG projection and runs \
        the static ADMG executor: the general-ID functional plug-in over the graph's discrete \
        variables (or, without a bidirected edge, the adjustment fit) is refit whole on the \
        perturbed table.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Full],
    states: "Checks: support of the published curve; a placebo treatment (the treatment column \
        permuted; the refit curve must be flat), and, under full, a random 80% row subset (the \
        full-sample curve must be a typical draw among the subset curves).",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Bayesian studies add the prior and posterior predictive checks of the outcome \
        regression and, under full, prior sensitivity.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "Accepted ADMG shares the explicit Bayesian functional.effect intervention-mean \
        evaluator.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "Bayesian cheap runs plugin-level overlap on the functional.effect intervention mean.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Bayesian full runs plugin-level overlap plus sampling-stability on the \
        functional.effect intervention mean.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "Accepted ADMG shares the explicit Bayesian functional.effect response evaluator.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses (an ADMG curve is the \
        general-ID functional plug-in over the graph's discrete variables, refit whole on the \
        perturbed data; an ADMG without a bidirected edge is adjustment-identified and takes the \
        adjustment fit); under Bayesian inference the refits publish the posterior mean curve \
        (the same posterior path, prior and draws configuration as the cell): support of the \
        published curve (a grid point beyond the observed treatment range fails the check); a \
        placebo treatment (the treatment column permuted, which keeps its marginal and removes \
        every relation to the outcome and the adjustment set; the refit curve must be flat); the \
        random common cause is applicable only to the adjustment fit, because the ID plug-in has \
        no adjustment set to which a covariate could be added, and is reported as not applicable \
        with that reason.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses (an ADMG curve is the \
        general-ID functional plug-in over the graph's discrete variables, refit whole on the \
        perturbed data; an ADMG without a bidirected edge is adjustment-identified and takes the \
        adjustment fit); under Bayesian inference the refits publish the posterior mean curve \
        (the same posterior path, prior and draws configuration as the cell): support of the \
        published curve (a grid point beyond the observed treatment range fails the check); a \
        placebo treatment (the treatment column permuted, which keeps its marginal and removes \
        every relation to the outcome and the adjustment set; the refit curve must be flat); the \
        random common cause is applicable only to the adjustment fit, because the ID plug-in has \
        no adjustment set to which a covariate could be added, and is reported as not applicable \
        with that reason, and, under full, a random 80% data subset (the full-sample curve must \
        be a typical draw among the subset curves).",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "Accepted ADMG shares the explicit general.id + functional.effect intervention-mean \
        evaluator.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "general.id on the supplied ADMG plus the functional.effect plug-in at the requested \
        Set level.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap runs plugin-level overlap on the identified intervention mean.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Full runs plugin-level overlap plus sampling-stability on the identified \
        intervention mean.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "Cheap/full run plugin-level overlap / sampling-stability on the intervention mean; \
        contrast-shaped ATE refuters stay out.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "Accepted ADMG shares the explicit general.id + functional.effect response evaluator.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "general.id on the supplied ADMG plus the functional.effect plug-in at each grid \
        level. Accepted shares this evaluator.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses (an ADMG curve is the \
        general-ID functional plug-in over the graph's discrete variables, refit whole on the \
        perturbed data; an ADMG without a bidirected edge is adjustment-identified and takes the \
        adjustment fit): support of the published curve (a grid point beyond the observed \
        treatment range fails the check); a placebo treatment (the treatment column permuted, \
        which keeps its marginal and removes every relation to the outcome and the adjustment \
        set; the refit curve must be flat); the random common cause is applicable only to the \
        adjustment fit, because the ID plug-in has no adjustment set to which a covariate could \
        be added, and is reported as not applicable with that reason.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses (an ADMG curve is the \
        general-ID functional plug-in over the graph's discrete variables, refit whole on the \
        perturbed data; an ADMG without a bidirected edge is adjustment-identified and takes the \
        adjustment fit): support of the published curve (a grid point beyond the observed \
        treatment range fails the check); a placebo treatment (the treatment column permuted, \
        which keeps its marginal and removes every relation to the outcome and the adjustment \
        set; the refit curve must be flat); the random common cause is applicable only to the \
        adjustment fit, because the ID plug-in has no adjustment set to which a covariate could \
        be added, and is reported as not applicable with that reason, and, under full, a random \
        80% data subset (the full-sample curve must be a typical draw among the subset curves).",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "Accepted Bayesian ADMG shares the explicit plugin-level cheap suite on the \
        intervention mean.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Accepted Bayesian ADMG shares the explicit plugin-level full suite on the \
        intervention mean.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Accepted ADMG shares the explicit plugin-level cheap suite on the intervention mean.",
}

crate::support::statement! {
    operation: super::RouteCell::MixedAdmgResponse,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Accepted ADMG shares the explicit plugin-level full suite on the intervention mean.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity],
    states: "Every identified completion of a Cpdag or Pag (every DAG of the Markov class, every \
        MAG completion of a PAG read as its most-confounded ADMG) is identified by one adjustment \
        set valid for the derivative, and an Admg is identified by the adjustment criterion on \
        its proper back-door graph, so a latent common cause stays in the graph; the estimator is \
        fitted on that set and is checked against the exact rational least-squares structural \
        slope of a confounded linear law (the confounded slope is not what a route publishes).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::InterventionResponse],
    states: "Runtime class stays Cpdag.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Bayesian],
    states: "Disagreeing completions withhold a posterior; no simultaneous band or general \
        multi-atom posterior mixture is supported.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Frequentist],
    states: "When every identified completion yields the same value the band is the joint \
        influence-function band on shared rows.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Frequentist],
    states: "Runtime class stays Cpdag. The two-point [0,1] grid is outside the observed \
        treatment support (reported OutsideEmpiricalSupport) and is not compared with the CPDAG \
        ATE cell. Same generalized-adjustment MEC envelope as the CPDAG ATE cell, evaluated \
        pointwise with Kennedy-DR per completion. The unambiguous linear case, each completion's \
        own curve and the accounting of the gap to AverageEffect are asserted separately. This is \
        not MAG/PAG response ID.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::SemiElasticity, crate::support::SupportValidation::Cheap],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check), and the central finite difference of the \
        identified intervention levels against the published derivative on its reported scale.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::SemiElasticity, crate::support::SupportValidation::Full],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check), and the central finite difference of the \
        identified intervention levels against the published derivative on its reported scale, \
        and a whole-procedure row bootstrap of the derivative whose 95% range must contain the \
        published value.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportValidation::Cheap],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check) (a multivariate point is Supported only \
        when it lies within the marginal ranges and no farther from its nearest observed \
        treatment row than 95% of the rows are from their own nearest other row); the \
        contrast-shaped finite difference has no plug-in for a vector-valued derivative and is \
        not reported.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportValidation::Full],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check) (a multivariate point is Supported only \
        when it lies within the marginal ranges and no farther from its nearest observed \
        treatment row than 95% of the rows are from their own nearest other row); the \
        contrast-shaped finite difference has no plug-in for a vector-valued derivative and is \
        not reported, and a whole-procedure row bootstrap of the derivative whose 95% range must \
        contain the published value.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Cheap and full InterventionResponse on a supplied or accepted Cpdag or Pag run the \
        plugin-level suite (overlap; full adds the overlap rule) on every completion's own level \
        and estimand, mix the reports only when every completion answers the same level, and \
        report how far the completions disagree.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "These verdicts speak to the estimator's behaviour under perturbation of the data it \
        was given and do not certify identification. ATE-shaped contrast refuters do not apply.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Bayesian studies add the prior and posterior predictive checks of the outcome \
        regression and, under full, prior sensitivity.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "Accepted Cpdag shares the explicit Cpdag response.bayesian evaluator: per-completion \
        posteriors are not mixed, and disagreeing completions publish the completion identified \
        set.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "Per-completion posterior draws are not mixed \
        (estimate.envelope.response_posterior_not_mixed); completions that all return the same \
        response publish that shared posterior band, which is one posterior rather than a mixture.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses and independently for \
        every identified completion of the equivalence class (each completion against its own \
        adjustment estimand and its own published curve; completions identified through a front \
        door or by the general ID algorithm have no adjustment fit to perturb and are reported as \
        unchecked mass; reports are mixed by completion weight only when every completion \
        publishes the same curve, otherwise each completion's reports are kept); under Bayesian \
        inference the refits publish the posterior mean curve (the same posterior path, prior and \
        draws configuration as the cell): support of the published curve (a grid point beyond the \
        observed treatment range fails the check); a placebo treatment (the treatment column \
        permuted, which keeps its marginal and removes every relation to the outcome and the \
        adjustment set; the refit curve must be flat); a random common cause (an independent \
        standard-normal covariate added to the completion's adjustment set; the refit curve must \
        not move from the published one).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses and independently for \
        every identified completion of the equivalence class (each completion against its own \
        adjustment estimand and its own published curve; completions identified through a front \
        door or by the general ID algorithm have no adjustment fit to perturb and are reported as \
        unchecked mass; reports are mixed by completion weight only when every completion \
        publishes the same curve, otherwise each completion's reports are kept); under Bayesian \
        inference the refits publish the posterior mean curve (the same posterior path, prior and \
        draws configuration as the cell): support of the published curve (a grid point beyond the \
        observed treatment range fails the check); a placebo treatment (the treatment column \
        permuted, which keeps its marginal and removes every relation to the outcome and the \
        adjustment set; the refit curve must be flat); a random common cause (an independent \
        standard-normal covariate added to the completion's adjustment set; the refit curve must \
        not move from the published one), and, under full, a random 80% data subset (the \
        full-sample curve must be a typical draw among the subset curves).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "Accepted Cpdag shares the explicit Cpdag intervention g-computation evaluator: \
        disagreeing completions publish the completion identified set, agreeing ones the joint \
        influence-function band.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "Accepted Cpdag shares the explicit Cpdag Kennedy-DR evaluator: disagreeing \
        completions publish the completion identified set, agreeing ones the joint \
        influence-function band.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses and independently for \
        every identified completion of the equivalence class (each completion against its own \
        adjustment estimand and its own published curve; completions identified through a front \
        door or by the general ID algorithm have no adjustment fit to perturb and are reported as \
        unchecked mass; reports are mixed by completion weight only when every completion \
        publishes the same curve, otherwise each completion's reports are kept): support of the \
        published curve (a grid point beyond the observed treatment range fails the check); a \
        placebo treatment (the treatment column permuted, which keeps its marginal and removes \
        every relation to the outcome and the adjustment set; the refit curve must be flat); a \
        random common cause (an independent standard-normal covariate added to the completion's \
        adjustment set; the refit curve must not move from the published one).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseCpdag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses and independently for \
        every identified completion of the equivalence class (each completion against its own \
        adjustment estimand and its own published curve; completions identified through a front \
        door or by the general ID algorithm have no adjustment fit to perturb and are reported as \
        unchecked mass; reports are mixed by completion weight only when every completion \
        publishes the same curve, otherwise each completion's reports are kept): support of the \
        published curve (a grid point beyond the observed treatment range fails the check); a \
        placebo treatment (the treatment column permuted, which keeps its marginal and removes \
        every relation to the outcome and the adjustment set; the refit curve must be flat); a \
        random common cause (an independent standard-normal covariate added to the completion's \
        adjustment set; the refit curve must not move from the published one), and, under full, a \
        random 80% data subset (the full-sample curve must be a typical draw among the subset \
        curves).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::AverageDerivative],
    states: "The representer assumes the treatment is homoskedastic Gaussian given the adjustment \
        set with an additive mean (assumption response.riesz_ade.gaussian_score).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity],
    states: "A coordinate with no directed path from the treatment to the outcome is the exact \
        structural zero with a degenerate band and the typed note response.dag.no_directed_path.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::DirectionalDerivative],
    states: "A directional query is the unnormalized inner product of that gradient with the \
        supplied direction.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::ResponseJacobian],
    states: "Additive-GAM plug-in gradients with at most two treatments, a common adjustment set, \
        and a shared complete-case row set; not doubly robust. Treatment smooths are unpenalized \
        cubic regression splines on the nuisance basis (a roughness penalty shrank the published \
        gradient at first order, even for linear components under quantile knots); adjustment \
        smooths keep nuisance_lambda. Differential missingness across outcomes is refused. \
        Support at the evaluation point is a declared diagnostic, not a guarantee: the \
        nearest-row joint criterion (response.joint_nearest_row_distance, criterion \
        nearest_row_leave_one_out_p95) reports the nearest-row distance and its threshold, and a \
        Supported status reads within observed joint support by this criterion only.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::ResponseJacobian],
    states: "The published value is the row-major Jacobian of outcomes with respect to treatments.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportInference::Bayesian],
    states: "Rubin Dirichlet(1,...,1)/Exp(1) row-weight posterior: each draw cross-fits: every \
        fold refits the additive-GAM outcome mu and the Gaussian treatment law alpha on its \
        weighted training rows and scores its held-out rows with the Riesz ADE, and the draw is \
        the weighted mean of the held-out scores (not a frozen-score reweight, and not an \
        in-sample plug-in); quantile credible interval.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Bayesian],
    states: "Estimator ids stay Riesz/point/GAM; inference is not rewritten to bayesian.gcomp or \
        response.bayesian. Coefficient priors and transfer fail closed (no mapping to the \
        Riesz/local-polynomial/GAM parameterization).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportInference::Bayesian],
    states: "Rubin Dirichlet(1,...,1)/Exp(1) row-weight posterior: each draw refits the additive \
        regression spline under the draw's weights with fixed knots and penalty; pointwise \
        quantile bands. The band covers the derivative when the additive components lie in, or \
        are well approximated by, the cubic-spline space; sieve approximation bias is not inside \
        it.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::Elasticity, crate::support::SupportInference::Bayesian],
    states: "Unlike the Frequentist cell, elasticity publishes this draw-based interval because \
        the per-draw transform carries the joint level/slope uncertainty.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Bayesian],
    states: "Rubin Dirichlet(1,...,1)/Exp(1) row-weight posterior of the Kennedy-DR point \
        derivative: every draw refits the cross-fitted additive-GAM outcome and Gaussian \
        treatment nuisances on its weighted training folds and rebuilds the pseudo-outcome (not a \
        frozen reweight); held fixed across draws are only the caller bandwidth, fold assignment, \
        spline knots, and penalty (assumption bayesian.derivative.estimator_bootstrap and \
        diagnostic response.derivative_interval_bias_corrected say so). The value is the \
        posterior mean of the weighted local-quadratic coordinate; the credible interval and \
        standard_error come from the per-draw robust bias-corrected coordinate (local-cubic \
        slope; local-quartic level and curvature) at the same bandwidth, and scale transforms are \
        applied per draw.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Bayesian],
    states: "Log-treatment scales require a positive evaluation point.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Bayesian],
    states: "Static response.bayesian; Gaussian, Bernoulli logit/probit, or Poisson log-link \
        additive outcome regression; non-Gaussian posterior draws are evaluated on the outcome \
        scale, one treatment, complete observations, AllObserved. Known linear surfaces and \
        posterior projection checks.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportInference::Frequentist],
    states: "Observed-law Gaussian-score Riesz ADE with a cross-fitted additive-GAM outcome \
        derivative; custom and uniform weighting are refused. The interval is the \
        influence-function interval and conditions on the fitted nuisances.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Frequentist],
    states: "Complete observations only.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportInference::Frequentist],
    states: "The Frequentist additive-GAM plug-in publishes a pointwise coefficient-sandwich band \
        around the gradient.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::Elasticity, crate::support::SupportInference::Frequentist],
    states: "Kennedy-DR pseudo-outcome from cross-fitted additive-GAM outcome and homoskedastic \
        Gaussian treatment-density nuisances is smoothed by a Gaussian local quadratic at an \
        explicit caller bandwidth; Silverman bandwidth is refused. Elasticity is a*m'(a)/mu(a) at \
        a positive treatment point and positive fitted response. The reported standard_error is a \
        local delta-method approximation and the Fieller bounds need not be symmetric. When the \
        response level is not statistically separated from zero, the Fieller set is unbounded and \
        no finite scalar interval is reported (response.derivative_interval_unbounded); the point \
        value remains available. The interval conditions on the fixed caller bandwidth and fitted \
        nuisances.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportInference::Frequentist],
    states: "response.intervention_gcomp only; Set/Shift/Bernoulli/Gaussian/Categorical \
        interventions are supported, Soft and Sequence interventions require a \
        structural/temporal model and are refused.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::PointDerivative, crate::support::SupportInference::Frequentist],
    states: "The estimand is the true slope m'(a), not a bandwidth-smoothed surrogate. The point \
        value is the local-quadratic slope. Identity-scale intervals are robust bias-corrected \
        (Calonico-Cattaneo-Titiunik, pilot bandwidth = caller bandwidth, numerically the \
        local-cubic slope for order 1 and the local-quartic curvature for order 2, each with its \
        own Eicker-White SE): centered at the bias-corrected slope, not at the local-quadratic \
        point value, with standard_error the bias-corrected SE (runtime diagnostic \
        response.derivative_interval_bias_corrected). Local intervals condition on fitted \
        nuisances and bandwidth.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Frequentist],
    states: "Kennedy-DR pseudo-outcome (cross-fitted additive-GAM outcome and homoskedastic \
        Gaussian treatment-density nuisances) smoothed by a Gaussian local quadratic at an \
        explicit caller bandwidth; Silverman's rule is refused. The interval treats the \
        cross-fitted pseudo-outcome as data and conditions on the caller bandwidth.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Frequentist],
    states: "Only selected AIPW, marginal KM and conditional Cox IPCW are supported; no \
        conditional delayed entry, interval/truncation MLE or joint observation/curve bands. The \
        simultaneous critical value is floored at the pointwise z. Bands condition on the fitted \
        nuisances and bandwidth. Conditional delayed entry, interval/truncation MLE and joint \
        observation/curve bands are unavailable.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Frequentist],
    states: "The estimand is the true slope m'(a), not a bandwidth-smoothed surrogate. \
        log_scale=treatment (a*m'(a)) requires a positive evaluation point; log_scale=outcome \
        (m'/mu) requires a positive fitted response. The treatment-scale order-1 interval is \
        robust bias-corrected (Calonico-Cattaneo-Titiunik, pilot bandwidth = caller bandwidth, \
        numerically the local-cubic slope for order 1 and the local-quartic curvature for order \
        2, each with its own Eicker-White SE): centered at the bias-corrected slope, not at the \
        local-quadratic point value, with standard_error the bias-corrected SE (runtime \
        diagnostic response.derivative_interval_bias_corrected). Local intervals condition on \
        fitted nuisances and bandwidth; transformed intervals make no coverage claim.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseCurve, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "ATE-shaped contrast refuters do not apply.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::SemiElasticity, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "The refuter state checks the derivative itself: support at the evaluation point (an \
        evaluation point beyond the observed treatment range fails the check), the central finite \
        difference of the identified intervention levels against the published derivative on its \
        reported scale (within a declared relative band of the closed-form value of a linear \
        structural law), and under full a whole-procedure row bootstrap of the derivative under \
        independent subjects whose 95% range must contain the published value (failed replicates \
        are kept).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "The refuter state checks the derivative itself: support at the evaluation point (an \
        evaluation point beyond the observed treatment range fails the check) (a multivariate \
        point is Supported only when it lies within the marginal ranges and no farther from its \
        nearest observed treatment row than 95% of the rows are from their own nearest other row, \
        in standard-deviation units); the contrast-shaped finite difference has no plug-in for a \
        vector-valued derivative and is not reported, and under full a whole-procedure row \
        bootstrap of the derivative under independent subjects whose 95% range must contain the \
        published value (failed replicates are kept).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "These verdicts speak to the estimator's behaviour under perturbation of the data it \
        was given and do not certify identification.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Bayesian studies add the prior and posterior predictive checks of the outcome \
        regression (a residual law that is not Gaussian fails the posterior predictive check; the \
        prior predictive check may report that the default prior is diffuse relative to the data, \
        a statement about the prior) and, under full, prior sensitivity refitting the whole \
        derivative at each grid point.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Bayesian InterventionResponse cheap and full on a static DAG (explicit, accepted, or \
        a graph posterior of DAG atoms) run the Bayesian refuter state on the intervention level. \
        Cheap runs the plugin-level overlap assessment on the posterior-mean level and the prior \
        and posterior predictive checks of the outcome regression; full adds the overlap rule, \
        level-native prior sensitivity (the response is refitted at each prior-grid point and its \
        posterior-mean level read back, not a dose coefficient). A graph posterior runs the \
        plugin-level suite on the pooled level and the posterior checks on its primary identified \
        atom.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses; under Bayesian \
        inference the refits publish the posterior mean curve (the same posterior path, prior and \
        draws configuration as the cell): support of the published curve (a grid point beyond the \
        observed treatment range fails the check); a placebo treatment (the treatment column \
        permuted, which keeps its marginal and removes every relation to the outcome and the \
        adjustment set; the refit curve must be flat); a random common cause (an independent \
        standard-normal covariate added to the adjustment set; the refit curve must not move from \
        the published one).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses; under Bayesian \
        inference the refits publish the posterior mean curve (the same posterior path, prior and \
        draws configuration as the cell): support of the published curve (a grid point beyond the \
        observed treatment range fails the check); a placebo treatment (the treatment column \
        permuted, which keeps its marginal and removes every relation to the outcome and the \
        adjustment set; the refit curve must be flat); a random common cause (an independent \
        standard-normal covariate added to the adjustment set; the refit curve must not move from \
        the published one), and, under full, a random 80% data subset (the full-sample curve must \
        be a typical draw among the subset curves).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "No partial-graph, weighted-representer, or derivative-native validation support.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "No partial-graph, graph-posterior, observation-adjusted, or derivative-native \
        validation support.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::Elasticity, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "The point value is the conventional local-quadratic ratio; the Frequentist \
        confidence interval is the bounded Fieller set obtained by inverting the joint normal \
        test for the bias-corrected local level and slope with their full \
        heteroskedasticity-robust covariance.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "Scalar cell mean on an accepted Dag.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "Scalar cell mean on a supplied Dag.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap, cell.aipw: overlap + E-value on the requested-cell minus control-cell (arm 0) \
        contrast, not the intervention level. Cheap, plugin g-comp: overlap only; E-value is not \
        supported for a plugin intervention level.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Full, cell.aipw: the effect-refuter suite on the requested-cell minus control-cell \
        contrast. Full, plugin g-comp: overlap plus sampling-stability of the g-comp intervention \
        level (bootstrap, data-subset, graph). Contrast-shaped refuters (placebo, dummy outcome, \
        RCC/UCC, E-value, sensitivity, Riesz) are not supported for a plugin level.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "Observation pairs are explicitly constrained by docs/observation-contract.md: \
        selected AIPW with OutcomeIndependentGiven(Z), marginal right/left KM with \
        IndependentGiven([]), conditional right/left Cox with IndependentGiven(Z).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses: support of the \
        published curve (a grid point beyond the observed treatment range fails the check); a \
        placebo treatment (the treatment column permuted, which keeps its marginal and removes \
        every relation to the outcome and the adjustment set; the refit curve must be flat); a \
        random common cause (an independent standard-normal covariate added to the adjustment \
        set; the refit curve must not move from the published one).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses: support of the \
        published curve (a grid point beyond the observed treatment range fails the check); a \
        placebo treatment (the treatment column permuted, which keeps its marginal and removes \
        every relation to the outcome and the adjustment set; the refit curve must be flat); a \
        random common cause (an independent standard-normal covariate added to the adjustment \
        set; the refit curve must not move from the published one), and, under full, a random 80% \
        data subset (the full-sample curve must be a typical draw among the subset curves).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponseDag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "This is a shared correctly specified linear contract, not nonlinear response-curve \
        validation.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity],
    states: "Every identified completion of a Cpdag or Pag (every DAG of the Markov class, every \
        MAG completion of a PAG read as its most-confounded ADMG) is identified by one adjustment \
        set valid for the derivative, and an Admg is identified by the adjustment criterion on \
        its proper back-door graph, so a latent common cause stays in the graph; the estimator is \
        fitted on that set and is checked against the exact rational least-squares structural \
        slope of a confounded linear law (the confounded slope is not what a route publishes).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::InterventionResponse],
    states: "Each valid MAG completion is identified on its own: generalized adjustment first, \
        then Shpitser-Pearl ID on the completion with every invisible directed edge (Zhang 2008) \
        also read as latent-confounded. Runtime class stays Pag.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportInference::Bayesian],
    states: "A circle-free graph that is not a maximal ancestral graph has no completion and is \
        refused; estimated with response.bayesian per completion; disagreeing completions publish \
        the completion identified set.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Bayesian],
    states: "Disagreeing completions withhold a posterior; no simultaneous band or general \
        multi-atom posterior mixture is supported.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Frequentist],
    states: "When every identified completion yields the same value the band is the joint \
        influence-function band on shared rows.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Frequentist],
    states: "Runtime class stays Pag. Same generalized-adjustment envelope as the PAG ATE cell, \
        evaluated pointwise with Kennedy-DR per completion. This is not MAG/PAG response ID.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::SemiElasticity, crate::support::SupportValidation::Cheap],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check), and the central finite difference of the \
        identified intervention levels against the published derivative on its reported scale.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::SemiElasticity, crate::support::SupportValidation::Full],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check), and the central finite difference of the \
        identified intervention levels against the published derivative on its reported scale, \
        and a whole-procedure row bootstrap of the derivative whose 95% range must contain the \
        published value.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportValidation::Cheap],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check) (a multivariate point is Supported only \
        when it lies within the marginal ranges and no farther from its nearest observed \
        treatment row than 95% of the rows are from their own nearest other row); the \
        contrast-shaped finite difference has no plug-in for a vector-valued derivative and is \
        not reported.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportValidation::Full],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check) (a multivariate point is Supported only \
        when it lies within the marginal ranges and no farther from its nearest observed \
        treatment row than 95% of the rows are from their own nearest other row); the \
        contrast-shaped finite difference has no plug-in for a vector-valued derivative and is \
        not reported, and a whole-procedure row bootstrap of the derivative whose 95% range must \
        contain the published value.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Cheap and full InterventionResponse on a supplied or accepted Cpdag or Pag run the \
        plugin-level suite (overlap; full adds the overlap rule) on every completion's own level \
        and estimand, mix the reports only when every completion answers the same level, and \
        report how far the completions disagree.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "These verdicts speak to the estimator's behaviour under perturbation of the data it \
        was given and do not certify identification. ATE-shaped contrast refuters do not apply.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Bayesian studies add the prior and posterior predictive checks of the outcome \
        regression and, under full, prior sensitivity.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "Accepted Pag shares the explicit Pag response.bayesian evaluator: per-completion \
        posteriors are not mixed, and disagreeing completions publish the completion identified \
        set.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "Per-completion posterior draws are not mixed \
        (estimate.envelope.response_posterior_not_mixed); completions that all return the same \
        response publish that shared posterior band, which is one posterior rather than a mixture.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses and independently for \
        every identified completion of the equivalence class (each completion against its own \
        adjustment estimand and its own published curve; completions identified through a front \
        door or by the general ID algorithm have no adjustment fit to perturb and are reported as \
        unchecked mass; reports are mixed by completion weight only when every completion \
        publishes the same curve, otherwise each completion's reports are kept); under Bayesian \
        inference the refits publish the posterior mean curve (the same posterior path, prior and \
        draws configuration as the cell): support of the published curve (a grid point beyond the \
        observed treatment range fails the check); a placebo treatment (the treatment column \
        permuted, which keeps its marginal and removes every relation to the outcome and the \
        adjustment set; the refit curve must be flat); a random common cause (an independent \
        standard-normal covariate added to the completion's adjustment set; the refit curve must \
        not move from the published one).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses and independently for \
        every identified completion of the equivalence class (each completion against its own \
        adjustment estimand and its own published curve; completions identified through a front \
        door or by the general ID algorithm have no adjustment fit to perturb and are reported as \
        unchecked mass; reports are mixed by completion weight only when every completion \
        publishes the same curve, otherwise each completion's reports are kept); under Bayesian \
        inference the refits publish the posterior mean curve (the same posterior path, prior and \
        draws configuration as the cell): support of the published curve (a grid point beyond the \
        observed treatment range fails the check); a placebo treatment (the treatment column \
        permuted, which keeps its marginal and removes every relation to the outcome and the \
        adjustment set; the refit curve must be flat); a random common cause (an independent \
        standard-normal covariate added to the completion's adjustment set; the refit curve must \
        not move from the published one), and, under full, a random 80% data subset (the \
        full-sample curve must be a typical draw among the subset curves).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "Accepted Pag shares the explicit Pag intervention g-computation evaluator: \
        disagreeing completions publish the completion identified set, agreeing ones the joint \
        influence-function band.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "Accepted Pag shares the explicit Pag Kennedy-DR evaluator: disagreeing completions \
        publish the completion identified set, agreeing ones the joint influence-function band.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses and independently for \
        every identified completion of the equivalence class (each completion against its own \
        adjustment estimand and its own published curve; completions identified through a front \
        door or by the general ID algorithm have no adjustment fit to perturb and are reported as \
        unchecked mass; reports are mixed by completion weight only when every completion \
        publishes the same curve, otherwise each completion's reports are kept): support of the \
        published curve (a grid point beyond the observed treatment range fails the check); a \
        placebo treatment (the treatment column permuted, which keeps its marginal and removes \
        every relation to the outcome and the adjustment set; the refit curve must be flat); a \
        random common cause (an independent standard-normal covariate added to the completion's \
        adjustment set; the refit curve must not move from the published one).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticResponsePag,
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "The refuter state judges the whole curve on its grid, never a scalar, by refitting \
        the published grid through the same estimation path the cell uses and independently for \
        every identified completion of the equivalence class (each completion against its own \
        adjustment estimand and its own published curve; completions identified through a front \
        door or by the general ID algorithm have no adjustment fit to perturb and are reported as \
        unchecked mass; reports are mixed by completion weight only when every completion \
        publishes the same curve, otherwise each completion's reports are kept): support of the \
        published curve (a grid point beyond the observed treatment range fails the check); a \
        placebo treatment (the treatment column permuted, which keeps its marginal and removes \
        every relation to the outcome and the adjustment set; the refit curve must be flat); a \
        random common cause (an independent standard-normal covariate added to the completion's \
        adjustment set; the refit curve must not move from the published one), and, under full, a \
        random 80% data subset (the full-sample curve must be a typical draw among the subset \
        curves).",
}

#[cfg(test)]
#[path = "static_response_tests.rs"]
mod tests;
