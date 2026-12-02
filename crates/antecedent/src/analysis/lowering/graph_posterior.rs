//! Lowering of studies that carry a graph posterior instead of one graph.
//!
//! The program is a mixture over the posterior's graph atoms.
//!
//! * Layer one states the target every atom answers: the contrast, world or
//!   worlds of the query under the atoms' graph family, one mediation target per
//!   requested horizon, or the typed functional of the query (keyed by its
//!   canonical digest) for the cross-world queries no world-indexed target states.
//! * Layer two identifies every atom once, at compile, through the same per-atom
//!   builders preparation used, and retains the products so preparation installs
//!   them instead of identifying again. A cross-world query identifies on its probe
//!   at each execution, so it retains nothing.
//! * Layer three is the declared inference realized over the atoms: an ordinary
//!   Bayesian likelihood or a frequentist score per atom, or an identified-set
//!   envelope when the retained identification leaves posterior mass unidentified.
//!   The posterior plan mixes the atoms under the supplied structure posterior.
//! * Layer four is the atom mixture; layer five has no single design width, since
//!   every atom fits its own adjustment design.
//!
//! Identification is refused before any atom is identified when the query is one
//! every execution of the cell refuses; the atoms are otherwise identified one by
//! one at any posterior width, under the existing work and memory budgets.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::ClaimKind;
use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CanonicalWriter, CausalQuery, CausalSchema, Conditioning,
    CrossWorldPremise, GraphFamily, HistoryWindow, InferenceSelection, InitialLaw, Intervention,
    InterventionContrast, InterventionWorld, MediationArms, MediationComponent, MediationContrast,
    MediationQuery, MediationTarget, ModelAssumptions, ObservationUnit, OutcomeFunctional,
    OutcomeQuantity, POSTERIOR_MASS_TOLERANCE, PartialIdentificationEnvelope, PhysicalOperator,
    Prior, QuantityUnits, ResponseFunctional, ResponseQuery, ScientificTarget,
    ScientificTargetError, ScientificWorldId, TargetForm, TargetPopulation, TemporalEffectQuery,
    TemporalPolicy, TimeFrame, Value, VariableId, WorldAction, WorldBinding, WorldCollection,
};
use antecedent_data::TableView;
use antecedent_discovery::{GraphPosterior, GraphPosteriorAtomKind};

use super::{GraphPosteriorCell, LoweringContext, RouteCell};
use crate::analysis::IdentificationCache;
use crate::analysis::builder::DataInput;
use crate::error::CausalError;
use crate::planner::lowered::{
    ClaimDemand, DesignShape, FunctionalKind, IdentificationLayer, LoweredParts, LoweredProgram,
    LoweringDepth, PhysicalLayer, ProblemTarget, ScientificProblem, UncertaintyReading,
};
use crate::planner::statistical::{
    DeclaredProgram, ModelRole, ModelSlot, PosteriorAlgorithm, PosteriorPlan, Realization,
    ResampleUnit, ResamplingMethod, StatisticalProgram,
};
use crate::{EstimatorId, IdentifierId, InferenceMode, Study};

#[cfg(test)]
#[path = "graph_posterior_tests.rs"]
mod tests;

/// Why a cross-world cell retains no identification.
const CROSS_WORLD_IDENTIFIES_PER_EXECUTION: &str = "a cross-world or attribution query over a graph posterior identifies each atom on its own \
     structure at each execution";
/// Why an atom-route cell retains no identification.
const ATOM_ROUTE_IDENTIFIES_PER_EXECUTION: &str = "a latent-confounded conditional effect, derivative or multi-coordinate response over a \
     graph posterior identifies each atom on its own structure at each execution";
/// The per-atom operations a latent-confounded conditional effect defers.
const ADMG_CONDITIONAL_OPERATIONS: &str = "per-atom identification and estimator of the conditional effect: each ADMG atom runs the \
     IDC conditional executor, or the DAG conditional route when it has no bidirected edge";
/// The per-atom operations a derivative or multi-coordinate response defers.
const ATOM_RESPONSE_OPERATIONS: &str = "per-atom identification and estimator of the response: each atom runs the response, derivative \
     or class executor of its own structure (DAG, ADMG, CPDAG or PAG)";
/// Why a graph-posterior program has no single design width.
const ATOM_DESIGNS: &str = "every graph-posterior atom fits its own adjustment design";
/// Declaration name used when the route record names no estimator.
const UNNAMED_ESTIMATOR: &str = "unnamed";
/// Domain tag of the supplied structure posterior's digest.
const STRUCTURE_PRIOR_TAG: &str = "antecedent.lowered_program.graph_posterior.structure";
const CONTROL_WORLD: u32 = 0;
const ACTIVE_WORLD: u32 = 1;
/// Observation unit of a static target.
const ROW_UNIT: &str = "row";
/// Observation unit of a series target: the lag window each estimator averages over.
const LAG_WINDOW_UNIT: &str = "lag_window";

/// Lower one cell of this family.
///
/// # Errors
///
/// The study carries no graph posterior, the query is refused before
/// identification, an atom's identification refuses as preparation would have, a
/// declaration name is empty, or a decision goal demands a carrier the realization
/// cannot publish.
pub(super) fn lower(cx: &LoweringContext<'_>) -> Result<LoweredProgram, CausalError> {
    let RouteCell::GraphPosterior(cell) = cx.cell else {
        return Err(CausalError::Compile {
            message: format!("the graph-posterior lowering received {}", cx.cell.as_str()),
        });
    };
    let study = cx.study;
    let posterior = study.graph_posterior.as_ref().ok_or(CausalError::Unsupported {
        message: "a graph-posterior cell requires a study that carries a graph posterior",
    })?;
    refuse_before_identification(study)?;
    let plan = cx.plan;
    let record = &plan.logical.record;
    let identifier =
        record.identifier.as_deref().and_then(|name| name.parse::<IdentifierId>().ok());
    let estimator = record.estimator.as_deref().and_then(|name| name.parse::<EstimatorId>().ok());
    let family = atom_family(posterior);
    let target = problem_target(study, cell, family, &record.query_variables);
    let deferred = deferred_atom_operations(study, posterior);
    let identification = if cell == GraphPosteriorCell::CrossWorld {
        IdentificationLayer::PerExecution { reason: CROSS_WORLD_IDENTIFIES_PER_EXECUTION }
    } else {
        let layer = super::retain_identification(cx, None)?;
        // Nothing was retained for the atoms of a deferred cell: their identification is
        // the executor's, at each execution.
        let nothing_retained = matches!(
            &layer,
            IdentificationLayer::Retained(retained) if retained.caches().is_empty()
        );
        if deferred.is_some() && nothing_retained {
            IdentificationLayer::PerExecution { reason: ATOM_ROUTE_IDENTIFIES_PER_EXECUTION }
        } else {
            layer
        }
    };
    let envelope = unidentified_mass(&identification) > POSTERIOR_MASS_TOLERANCE;
    let design = DesignShape::not_design_based(ATOM_DESIGNS);
    let statistical = statistical_program(&ProgramInputs {
        study,
        cell,
        posterior,
        identifier,
        estimator,
        envelope,
        design,
        query_variables: &record.query_variables,
    })?;
    let scientific = ScientificProblem {
        runtime_query: super::has_runtime_callback(&study.query).then(|| study.query.clone()),
        identity_scope: if super::has_runtime_callback(&study.query) {
            crate::planner::lowered::ProgramIdentityScope::RuntimeCallbackDeclarationOnly
        } else {
            crate::planner::lowered::ProgramIdentityScope::Semantic
        },
        target,
        plan_id: Arc::clone(&record.plan_id),
        data: record.data_classification,
        graph_class: study.graph.class().as_str(),
        query_variables: query_variables(&study.query, &record.query_variables),
        source_digest: None,
        support_coordinate: crate::analysis::contract::matrix_coordinate(study).map(Arc::from),
        supported: matches!(study.support_status(), Some(crate::support::CellStatus::Supported)),
        support_status: study.support_status,
    };
    let physical = PhysicalLayer { operators: Arc::<[PhysicalOperator]>::from(Vec::new()), design };
    let claim = ClaimDemand {
        uncertainty: match (&statistical.realization, &study.settings.inference) {
            (Realization::Envelope(_), _) => UncertaintyReading::Envelope,
            (_, InferenceMode::Bayesian(_)) => UncertaintyReading::Posterior,
            (_, InferenceMode::Frequentist) => UncertaintyReading::Sampling,
        },
        kind: Some(if is_response(cell) { ClaimKind::Response } else { ClaimKind::Mixture }),
    };
    let evidence = super::decision::evidence_program(cx, None, &statistical)?;
    Ok(LoweredParts {
        cell: cx.cell,
        depth: deferred.map_or(LoweringDepth::Complete, |operations| {
            LoweringDepth::AtomOperationsDeferred { operations }
        }),
        scientific,
        identification,
        statistical,
        evidence,
        physical,
        claim,
    }
    .finish())
}

/// The per-atom operations the cell defers to execution, when it defers any: a
/// latent-confounded conditional effect and a derivative or multi-coordinate response
/// retain no per-atom identification and choose each atom's executor from its structure.
fn deferred_atom_operations(study: &Study, posterior: &GraphPosterior) -> Option<&'static str> {
    match (&study.data, &study.query) {
        (DataInput::Tabular(_), CausalQuery::ConditionalEffect(_))
            if matches!(
                posterior.atom_kind(),
                GraphPosteriorAtomKind::Admg | GraphPosteriorAtomKind::TemporalAdmg
            ) =>
        {
            Some(ADMG_CONDITIONAL_OPERATIONS)
        }
        (DataInput::Tabular(_), CausalQuery::Response(query))
            if crate::analysis::execute::atom_route_response(query) =>
        {
            Some(ATOM_RESPONSE_OPERATIONS)
        }
        _ => None,
    }
}

/// Refuse, before any atom is identified, a query every execution of the cell refuses.
fn refuse_before_identification(study: &Study) -> Result<(), CausalError> {
    match (&study.data, &study.query) {
        // A derivative or multi-coordinate level is answered atom by atom, and each atom's
        // executor states its own refusals.
        (DataInput::Tabular(_), CausalQuery::Response(query)) => {
            if crate::analysis::execute::atom_route_response(query) {
                Ok(())
            } else {
                crate::analysis::execute::graph_posterior_response_supported(query)
            }
        }
        (DataInput::Temporal(_) | DataInput::Event(_), CausalQuery::Response(query)) => {
            crate::analysis::execute::dbn_posterior_response_supported(query)
        }
        _ => Ok(()),
    }
}

const fn is_response(cell: GraphPosteriorCell) -> bool {
    matches!(cell, GraphPosteriorCell::StaticResponse | GraphPosteriorCell::TemporalResponse)
}

const fn is_series(cell: GraphPosteriorCell) -> bool {
    matches!(
        cell,
        GraphPosteriorCell::TemporalEffect
            | GraphPosteriorCell::TemporalResponse
            | GraphPosteriorCell::TemporalMediation
            | GraphPosteriorCell::CrossWorld
    )
}

/// Graph family every atom of `posterior` belongs to.
fn atom_family(posterior: &GraphPosterior) -> GraphFamily {
    let temporal = posterior.lag_masks().is_some() || posterior.max_lag().is_some();
    match (posterior.atom_kind(), temporal) {
        (GraphPosteriorAtomKind::Cpdag, false) => GraphFamily::Cpdag,
        (GraphPosteriorAtomKind::Cpdag, true) => GraphFamily::TemporalCpdag,
        (GraphPosteriorAtomKind::Pag, false) => GraphFamily::Pag,
        (GraphPosteriorAtomKind::Pag, true) => GraphFamily::TemporalPag,
        (GraphPosteriorAtomKind::Admg, _) => GraphFamily::Admg,
        (GraphPosteriorAtomKind::TemporalAdmg, _) => GraphFamily::TemporalAdmg,
        (_, true) => GraphFamily::TemporalDag,
        (_, false) => GraphFamily::Dag,
    }
}

/// Posterior mass the retained identification leaves unidentified; zero when
/// nothing was retained.
#[allow(
    clippy::match_same_arms,
    reason = "each posterior cache is a different type; the arms cannot share one pattern"
)]
fn unidentified_mass(identification: &IdentificationLayer) -> f64 {
    let IdentificationLayer::Retained(retained) = identification else { return 0.0 };
    retained
        .caches()
        .iter()
        .map(|cache| match cache {
            IdentificationCache::GraphPosterior(cache) => cache.graphs.unidentified_mass(),
            IdentificationCache::DbnPosterior(cache) => cache.graphs.unidentified_mass(),
            IdentificationCache::TemporalClassPosterior(cache) => cache.graphs.unidentified_mass(),
            _ => 0.0,
        })
        .fold(0.0, f64::max)
}

/// Layer-one variables: the route record's, plus the mediators a mediation query names.
fn query_variables(query: &CausalQuery, recorded: &Arc<[VariableId]>) -> Arc<[VariableId]> {
    let CausalQuery::Mediation(mediation) = query else { return Arc::clone(recorded) };
    let mut variables = recorded.to_vec();
    for mediator in mediation.mediators.iter() {
        if !variables.contains(mediator) {
            variables.push(*mediator);
        }
    }
    Arc::from(variables)
}

// ---------------------------------------------------------------------------
// Layer one: the target common to every atom.
// ---------------------------------------------------------------------------

/// The target every atom of the posterior answers.
///
/// A world-indexed target where the query states one; one target per requested
/// horizon for a multi-horizon mediation. A query the target algebra refuses (a
/// callback intervention, a zero horizon, a schedule outside its horizon) and the
/// cross-world queries take the typed functional of the query instead.
fn problem_target(
    study: &Study,
    cell: GraphPosteriorCell,
    family: GraphFamily,
    recorded: &[VariableId],
) -> ProblemTarget {
    let functional =
        |kind: FunctionalKind| super::query_functional(study, kind, recorded.get(1).copied());
    let fallback = match &study.query {
        CausalQuery::Counterfactual(_) => FunctionalKind::Counterfactual,
        CausalQuery::NestedCounterfactual(_) | CausalQuery::PathSpecific(_) => {
            FunctionalKind::PathSpecific
        }
        CausalQuery::AnomalyAttribution(_) => FunctionalKind::AnomalyAttribution,
        CausalQuery::ChangeAttribution(_) => FunctionalKind::ChangeAttribution,
        CausalQuery::Interference(_) => FunctionalKind::ExposureContrast,
        CausalQuery::Mediation(query) if query.contrast != MediationContrast::Total => {
            FunctionalKind::PathSpecific
        }
        CausalQuery::AverageEffect(_)
        | CausalQuery::ConditionalEffect(_)
        | CausalQuery::TemporalEffect(_)
        | CausalQuery::Mediation(_)
        | CausalQuery::Transport(_) => FunctionalKind::InterventionContrast,
        CausalQuery::Response(query)
            if !matches!(
                query.functional,
                ResponseFunctional::MeanCurve { .. }
                    | ResponseFunctional::InterventionResponse { .. }
            ) =>
        {
            FunctionalKind::ResponseDerivative
        }
        _ => FunctionalKind::InterventionalDistribution,
    };
    if cell == GraphPosteriorCell::CrossWorld {
        return functional(fallback);
    }
    let Some(schema) = schema(study) else { return functional(fallback) };
    let model = ModelAssumptions::new(family, AssumptionSet::new());
    let inference = if study.settings.inference.is_bayesian() {
        InferenceSelection::Bayesian
    } else {
        InferenceSelection::Frequentist
    };
    let built = match (&study.query, cell) {
        (CausalQuery::AverageEffect(query), GraphPosteriorCell::AverageEffect) => {
            static_contrast(schema, query, &model, inference).map(ProblemTarget::Target)
        }
        (CausalQuery::ConditionalEffect(query), GraphPosteriorCell::ConditionalEffect) => {
            static_contrast(schema, &query.inner, &model, inference).map(ProblemTarget::Target)
        }
        (CausalQuery::Response(query), GraphPosteriorCell::StaticResponse) => {
            static_response(schema, query, &model, inference).map(ProblemTarget::Target)
        }
        (CausalQuery::Transport(query), GraphPosteriorCell::Transport) => {
            transport_contrast(schema, query, &model, inference).map(ProblemTarget::Target)
        }
        (CausalQuery::TemporalEffect(query), GraphPosteriorCell::TemporalEffect) => {
            temporal_contrast(schema, query, &model, inference).map(ProblemTarget::Target)
        }
        (CausalQuery::Response(query), GraphPosteriorCell::TemporalResponse) => {
            temporal_response(schema, query, &model, inference).map(ProblemTarget::Target)
        }
        (CausalQuery::Mediation(query), GraphPosteriorCell::TemporalMediation) => {
            temporal_mediation(schema, query, family, inference)
        }
        _ => Err(unrepresented()),
    };
    built.unwrap_or_else(|_| functional(fallback))
}

fn schema(study: &Study) -> Option<&CausalSchema> {
    match &study.data {
        DataInput::Tabular(data) => Some(data.schema()),
        DataInput::Temporal(data) | DataInput::Event(data) => Some(data.schema()),
        DataInput::MultiEnv(_) | DataInput::Panel(_) => None,
    }
}

#[allow(clippy::needless_pass_by_value, reason = "Result::map_err consumes its error")]
fn target_error(error: ScientificTargetError) -> CausalError {
    CausalError::Compile { message: format!("graph-posterior scientific target: {error}") }
}

fn unrepresented() -> CausalError {
    CausalError::Compile {
        message: "the query states no world-indexed graph-posterior target".into(),
    }
}

fn conditioning(modifiers: &[VariableId]) -> Conditioning {
    if modifiers.is_empty() {
        Conditioning::unconditional()
    } else {
        Conditioning::on(modifiers.iter().copied())
    }
}

/// Population, unit, outcome quantity and conditioning shared by the target's worlds.
fn binding(
    schema: &CausalSchema,
    population: TargetPopulation,
    unit: &str,
    outcome: VariableId,
    functional: OutcomeFunctional,
    conditioning: Conditioning,
) -> Result<WorldBinding, CausalError> {
    let units = QuantityUnits::new(schema.get(outcome)?.unit.as_deref().unwrap_or("unspecified"))
        .map_err(target_error)?;
    WorldBinding::new(
        population,
        ObservationUnit::new(unit).map_err(target_error)?,
        OutcomeQuantity::new(outcome, functional, units).map_err(target_error)?,
        conditioning,
    )
    .map_err(target_error)
}

fn world(
    raw: u32,
    action: WorldAction,
    reference: bool,
    binding: &WorldBinding,
    time: &TimeFrame,
) -> Result<InterventionWorld, CausalError> {
    InterventionWorld::new(
        ScientificWorldId::from_raw(raw),
        action,
        reference,
        binding.clone(),
        time.clone(),
    )
    .map_err(target_error)
}

fn world_id(index: usize) -> Result<u32, CausalError> {
    u32::try_from(index).map_err(|_| CausalError::Compile {
        message: "a graph-posterior target has more worlds than ids".into(),
    })
}

/// Active-minus-control contrast with the control world as the reference.
fn contrast(
    control: InterventionWorld,
    active: InterventionWorld,
    model: &ModelAssumptions,
    inference: InferenceSelection,
) -> Result<ScientificTarget, CausalError> {
    let worlds = WorldCollection::new([control, active]).map_err(target_error)?;
    let contrast = InterventionContrast::difference(
        worlds,
        ScientificWorldId::from_raw(ACTIVE_WORLD),
        ScientificWorldId::from_raw(CONTROL_WORLD),
        ScientificWorldId::from_raw(CONTROL_WORLD),
    )
    .map_err(target_error)?;
    Ok(ScientificTarget::new(TargetForm::Contrast(contrast), model.clone(), inference))
}

/// Static average or conditional effect: the contrast of the query's two worlds.
fn static_contrast(
    schema: &CausalSchema,
    query: &AverageEffectQuery,
    model: &ModelAssumptions,
    inference: InferenceSelection,
) -> Result<ScientificTarget, CausalError> {
    let binding = binding(
        schema,
        query.target_population.clone(),
        ROW_UNIT,
        query.outcome,
        query.outcome_functional.clone(),
        conditioning(&query.effect_modifiers),
    )?;
    let time = TimeFrame::static_decision();
    let at = |intervention: &Intervention| {
        WorldAction::at_decision([intervention.clone()]).map_err(target_error)
    };
    let control = world(CONTROL_WORLD, at(&query.control)?, true, &binding, &time)?;
    let active = world(ACTIVE_WORLD, at(&query.active)?, false, &binding, &time)?;
    contrast(control, active, model, inference)
}

/// Transported contrast: the inner response's treatment set to one against zero in the target
/// population, every atom answering the same target by its own selection diagram.
fn transport_contrast(
    schema: &CausalSchema,
    query: &antecedent_core::TransportQuery,
    model: &ModelAssumptions,
    inference: InferenceSelection,
) -> Result<ScientificTarget, CausalError> {
    let (treatment, outcome) =
        query.response.functional.primary_pair().ok_or_else(unrepresented)?;
    let binding = binding(
        schema,
        query.response.target_population.clone(),
        ROW_UNIT,
        outcome,
        OutcomeFunctional::Mean,
        Conditioning::unconditional(),
    )?;
    let time = TimeFrame::static_decision();
    let at = |level: f64| {
        WorldAction::at_decision([Intervention::set(treatment, Value::f64(level))])
            .map_err(target_error)
    };
    let control = world(CONTROL_WORLD, at(0.0)?, true, &binding, &time)?;
    let active = world(ACTIVE_WORLD, at(1.0)?, false, &binding, &time)?;
    contrast(control, active, model, inference)
}

/// The scalar treatment levels a response reads, one action per level.
fn response_actions(functional: &ResponseFunctional) -> Result<Vec<Intervention>, CausalError> {
    match functional {
        ResponseFunctional::InterventionResponse { interventions, .. } => {
            Ok(interventions.to_vec())
        }
        ResponseFunctional::MeanCurve { treatment, .. } => Ok(treatment
            .grid
            .values()?
            .into_iter()
            .map(|level| Intervention::set(treatment.variable, Value::f64(level)))
            .collect()),
        _ => Err(unrepresented()),
    }
}

fn response_outcome(query: &ResponseQuery) -> Result<VariableId, CausalError> {
    query.functional.outcome_ids().into_iter().next().ok_or_else(unrepresented)
}

/// Static response: the world of an intervention response, or one world per
/// level of a mean curve.
fn static_response(
    schema: &CausalSchema,
    query: &ResponseQuery,
    model: &ModelAssumptions,
    inference: InferenceSelection,
) -> Result<ScientificTarget, CausalError> {
    let binding = binding(
        schema,
        query.target_population.clone(),
        ROW_UNIT,
        response_outcome(query)?,
        query.outcome_functional.clone(),
        Conditioning::unconditional(),
    )?;
    let time = TimeFrame::static_decision();
    let form = match &query.functional {
        ResponseFunctional::InterventionResponse { interventions, .. } => {
            let action =
                WorldAction::at_decision(interventions.iter().cloned()).map_err(target_error)?;
            TargetForm::World(world(CONTROL_WORLD, action, false, &binding, &time)?)
        }
        functional => {
            let mut worlds = Vec::new();
            for (index, intervention) in response_actions(functional)?.into_iter().enumerate() {
                let action = WorldAction::at_decision([intervention]).map_err(target_error)?;
                worlds.push(world(world_id(index)?, action, false, &binding, &time)?);
            }
            TargetForm::Worlds(WorldCollection::new(worlds).map_err(target_error)?)
        }
    };
    Ok(ScientificTarget::new(form, model.clone(), inference))
}

fn history(max_lag: Option<u32>) -> HistoryWindow {
    max_lag.map_or_else(HistoryWindow::planner_default, HistoryWindow::max_lag)
}

/// Temporal effect: the contrast of the query's scheduled worlds at its horizon.
fn temporal_contrast(
    schema: &CausalSchema,
    query: &TemporalEffectQuery,
    model: &ModelAssumptions,
    inference: InferenceSelection,
) -> Result<ScientificTarget, CausalError> {
    let binding = binding(
        schema,
        query.target_population.clone(),
        LAG_WINDOW_UNIT,
        query.outcome,
        OutcomeFunctional::Mean,
        conditioning(&query.effect_modifiers),
    )?;
    let time = TimeFrame::temporal(
        query.horizon_steps,
        history(query.max_history_lag),
        InitialLaw::contemporaneous_observed(),
    )
    .map_err(target_error)?;
    let scheduled = |intervention: &Intervention| {
        WorldAction::schedule(intervention.clone(), query.policy.clone()).map_err(target_error)
    };
    let control = world(CONTROL_WORLD, scheduled(&query.control)?, true, &binding, &time)?;
    let active = world(ACTIVE_WORLD, scheduled(&query.active)?, false, &binding, &time)?;
    contrast(control, active, model, inference)
}

/// Temporal response: one scheduled world per (horizon, level).
fn temporal_response(
    schema: &CausalSchema,
    query: &ResponseQuery,
    model: &ModelAssumptions,
    inference: InferenceSelection,
) -> Result<ScientificTarget, CausalError> {
    let spec = query.temporal.as_ref().ok_or_else(unrepresented)?;
    let binding = binding(
        schema,
        query.target_population.clone(),
        LAG_WINDOW_UNIT,
        response_outcome(query)?,
        query.outcome_functional.clone(),
        Conditioning::unconditional(),
    )?;
    let actions = response_actions(&query.functional)?;
    let window = history(spec.max_history_lag);
    let mut worlds = Vec::new();
    for &horizon in spec.horizons.iter() {
        let time = TimeFrame::temporal(horizon, window, InitialLaw::contemporaneous_observed())
            .map_err(target_error)?;
        for intervention in &actions {
            let action = WorldAction::schedule(intervention.clone(), spec.policy.clone())
                .map_err(target_error)?;
            worlds.push(world(world_id(worlds.len())?, action, false, &binding, &time)?);
        }
    }
    Ok(ScientificTarget::new(
        TargetForm::Worlds(WorldCollection::new(worlds).map_err(target_error)?),
        model.clone(),
        inference,
    ))
}

/// Temporal mediation: one target per requested horizon, in request order, with the
/// cross-world premises a natural component carries. A one-horizon request is one
/// target. Every requested horizon is also a mediator and outcome model of layer three.
fn temporal_mediation(
    schema: &CausalSchema,
    query: &MediationQuery,
    family: GraphFamily,
    inference: InferenceSelection,
) -> Result<ProblemTarget, CausalError> {
    query.validate()?;
    let mut targets = query
        .horizons
        .iter()
        .map(|&horizon| temporal_mediation_at(schema, query, horizon, family, inference))
        .collect::<Result<Vec<_>, _>>()?;
    match targets.len() {
        0 => Err(unrepresented()),
        1 => targets.pop().map(ProblemTarget::Target).ok_or_else(unrepresented),
        _ => Ok(ProblemTarget::Targets(Arc::from(targets))),
    }
}

/// The mediation target of `query` at one `horizon`.
fn temporal_mediation_at(
    schema: &CausalSchema,
    query: &MediationQuery,
    horizon: u32,
    family: GraphFamily,
    inference: InferenceSelection,
) -> Result<ScientificTarget, CausalError> {
    let component = match query.contrast {
        MediationContrast::Total => MediationComponent::Total,
        MediationContrast::Direct => MediationComponent::Direct,
        MediationContrast::NaturalDirect => MediationComponent::NaturalDirect,
        MediationContrast::Mediated => MediationComponent::Mediated,
        MediationContrast::NaturalIndirect => MediationComponent::NaturalIndirect,
    };
    let binding = binding(
        schema,
        query.target_population.clone(),
        LAG_WINDOW_UNIT,
        query.outcome,
        OutcomeFunctional::Mean,
        Conditioning::unconditional(),
    )?;
    let time = TimeFrame::temporal(
        horizon,
        HistoryWindow::planner_default(),
        InitialLaw::contemporaneous_observed(),
    )
    .map_err(target_error)?;
    let arms = MediationArms::new(
        query.treatment,
        query.mediators.iter().copied(),
        query.control.clone(),
        query.active.clone(),
        component,
    )
    .map_err(target_error)?;
    let premises = if component == MediationComponent::Total {
        Vec::new()
    } else {
        vec![
            CrossWorldPremise::Composition,
            CrossWorldPremise::CrossWorldIndependence,
            CrossWorldPremise::PathSpecificNested,
        ]
    };
    // The temporal mediation identifier sets the treatment one step before the origin.
    let mediation =
        MediationTarget::new(binding, time, Some(TemporalPolicy::pulse(-1)), arms, premises)
            .map_err(target_error)?;
    Ok(ScientificTarget::new(
        TargetForm::Mediation(mediation),
        ModelAssumptions::new(family, AssumptionSet::new()),
        inference,
    ))
}

// ---------------------------------------------------------------------------
// Layer three: the statistical program over the atoms.
// ---------------------------------------------------------------------------

struct ProgramInputs<'a> {
    study: &'a Study,
    cell: GraphPosteriorCell,
    posterior: &'a GraphPosterior,
    identifier: Option<IdentifierId>,
    estimator: Option<EstimatorId>,
    envelope: bool,
    design: DesignShape,
    query_variables: &'a [VariableId],
}

fn statistical_program(inputs: &ProgramInputs<'_>) -> Result<StatisticalProgram, CausalError> {
    let ProgramInputs {
        study,
        cell,
        posterior,
        identifier,
        estimator,
        envelope,
        design,
        query_variables,
    } = *inputs;
    let mut program = StatisticalProgram::declared(DeclaredProgram {
        identifier,
        estimator,
        inference: &study.settings.inference,
        bootstrap_replicates: study.settings.bootstrap_replicates,
        sampling_design: study.declared.sampling_design,
        design,
        operators: Vec::new(),
    })?;
    let name = estimator.map_or(UNNAMED_ESTIMATOR, |estimator| estimator.as_str());
    if envelope {
        program.realization = Realization::Envelope(
            PartialIdentificationEnvelope::new(format!("graph_posterior_identified_set({name})"))
                .map_err(declaration_error)?,
        );
    }
    // A series with no declared sampling design is resampled in contiguous blocks
    // of calendar time, shared across every atom.
    if is_series(cell)
        && !matches!(study.data, DataInput::Tabular(_))
        && study.declared.sampling_design.is_none()
        && let Some(plan) = program.resampling.as_mut()
    {
        plan.method = ResamplingMethod::BlockBootstrap;
        plan.unit = ResampleUnit::CalendarBlock;
    }
    let structure = structure_prior_name(posterior);
    let declared = program.posterior.take();
    let per_atom = declared.as_ref().map(|plan| plan.algorithm.as_str());
    program.posterior = Some(match &study.settings.inference {
        InferenceMode::Bayesian(config) => PosteriorPlan {
            algorithm: PosteriorAlgorithm::AtomMixture,
            draws: config.n_draws,
            prior: Prior::new(match &declared {
                Some(plan) => format!("{} | {structure}", plan.prior.name()),
                None => structure,
            })
            .map_err(declaration_error)?,
        },
        InferenceMode::Frequentist => PosteriorPlan {
            algorithm: PosteriorAlgorithm::AtomMixture,
            draws: posterior.n_graphs(),
            prior: Prior::new(structure).map_err(declaration_error)?,
        },
    });
    let family: Arc<str> = match per_atom {
        Some(algorithm) => Arc::from(format!("{name}.{algorithm}")),
        None => Arc::from(name),
    };
    program.models = Arc::from(model_slots(&study.query, &family, query_variables));
    Ok(program)
}

/// The supplied structure posterior, named by its producer, atom kind, and a digest
/// of its weights, graph keys, lag and mark structure. A different posterior is a
/// different prior over graphs.
fn structure_prior_name(posterior: &GraphPosterior) -> String {
    let mut writer = CanonicalWriter::new(STRUCTURE_PRIOR_TAG);
    writer
        .text(posterior.atom_kind().as_str())
        .word(posterior.n_vars() as u64)
        .word(posterior.n_graphs() as u64)
        .opt_word(posterior.max_lag().map(u64::from))
        .reals(posterior.weights());
    for key in posterior.graph_keys().iter() {
        writer.word(*key);
    }
    match posterior.lag_masks() {
        Some(masks) => {
            writer.word(1).word(masks.len() as u64);
            for mask in masks.iter() {
                writer.word(mask.key());
            }
        }
        None => {
            writer.word(0);
        }
    }
    // Lagged latent-confounder edges distinguish two templates with the same directed edges;
    // a posterior without them writes nothing here.
    if let Some(masks) = posterior.lag_bidirected_masks() {
        writer.word(2).word(masks.len() as u64);
        for mask in masks.iter() {
            writer.word(mask.key());
        }
    }
    match posterior.mark_atoms() {
        Some(marks) => {
            writer.word(1).word(marks.len() as u64);
            for mark in marks.iter() {
                writer.word(mark.key());
            }
        }
        None => {
            writer.word(0);
        }
    }
    format!(
        "graph_posterior(algorithm={}, atom_kind={}, atoms={}, digest={})",
        posterior.algorithm().map_or("unnamed", |algorithm| &**algorithm),
        posterior.atom_kind().as_str(),
        posterior.n_graphs(),
        writer.finish_hex()
    )
}

/// The models every atom fits: the outcome model of an effect or response, the
/// mediator and outcome models of each mediation horizon, or the mechanism a
/// cross-world probe evaluates.
fn model_slots(query: &CausalQuery, family: &Arc<str>, recorded: &[VariableId]) -> Vec<ModelSlot> {
    fn with_modifiers(treatment: VariableId, modifiers: &[VariableId]) -> Vec<VariableId> {
        let mut inputs = vec![treatment];
        inputs.extend(modifiers.iter().copied().filter(|modifier| *modifier != treatment));
        inputs
    }
    let slot = |role: ModelRole, family: Arc<str>, inputs: Vec<VariableId>, output| ModelSlot {
        role,
        family,
        inputs: Arc::from(inputs),
        output,
    };
    match query {
        CausalQuery::AverageEffect(query) => vec![slot(
            ModelRole::Outcome,
            Arc::clone(family),
            with_modifiers(query.treatment, &query.effect_modifiers),
            Some(query.outcome),
        )],
        CausalQuery::ConditionalEffect(query) => vec![slot(
            ModelRole::Outcome,
            Arc::clone(family),
            with_modifiers(query.inner.treatment, &query.inner.effect_modifiers),
            Some(query.inner.outcome),
        )],
        CausalQuery::TemporalEffect(query) => vec![slot(
            ModelRole::Outcome,
            Arc::clone(family),
            with_modifiers(query.treatment, &query.effect_modifiers),
            Some(query.outcome),
        )],
        CausalQuery::Response(query) => vec![slot(
            ModelRole::Outcome,
            Arc::clone(family),
            query.functional.treatment_ids(),
            query.functional.outcome_ids().into_iter().next(),
        )],
        CausalQuery::Mediation(query) => {
            let mut slots = Vec::new();
            for horizon in query.horizons.iter() {
                let at_horizon: Arc<str> = Arc::from(format!("{family}.horizon_{horizon}"));
                for mediator in query.mediators.iter() {
                    slots.push(slot(
                        ModelRole::Mediator,
                        Arc::clone(&at_horizon),
                        vec![query.treatment],
                        Some(*mediator),
                    ));
                }
                let mut inputs = vec![query.treatment];
                inputs.extend(query.mediators.iter().copied());
                slots.push(slot(ModelRole::Outcome, at_horizon, inputs, Some(query.outcome)));
            }
            slots
        }
        CausalQuery::Transport(query) => query.response.functional.primary_pair().map_or_else(
            Vec::new,
            |(treatment, outcome)| {
                vec![slot(ModelRole::Outcome, Arc::clone(family), vec![treatment], Some(outcome))]
            },
        ),
        CausalQuery::Interference(query) => {
            let antecedent_core::InterferenceFunctional::ExposureContrast { outcome, .. } =
                query.functional;
            vec![slot(ModelRole::Outcome, Arc::clone(family), Vec::new(), Some(outcome))]
        }
        _ => vec![slot(
            ModelRole::Mechanism,
            Arc::clone(family),
            recorded.first().copied().into_iter().collect(),
            recorded.get(1).copied(),
        )],
    }
}

fn declaration_error(error: antecedent_core::DeclarationError) -> CausalError {
    CausalError::Compile { message: error.to_string() }
}

// What each route cell this module lowers states, on the coordinates it holds on (ADR 0034).

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Admg],
    states: "Outer weights are posterior probabilities via StructuralAggregationPolicy. \
        Unidentified mass is retained and not redistributed.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag],
    states: "Disagreeing estimands skip the outer scalar mix and do not compare against a pooled \
        mixture ATE. Outer weights are posterior probabilities.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Cpdag],
    states: "Same class-posterior envelope as none: each CPDAG atom uses the class ATE envelope \
        (completion enumeration is not posterior probability) and outer weights are posterior \
        probabilities. Each CPDAG posterior atom is evaluated with the existing class ATE \
        envelope (completion enumeration is not posterior probability).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag],
    states: "Unidentified and unevaluable posterior mass are retained and not redistributed.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Dag],
    states: "Under the interactive latency tier at most 16 identified atoms are fitted \
        (estimate.envelope.interactive_subsample); subsampled-out mass is reported separately. \
        Staged prepared and fresh results are equal; prepared execution consumes cached per-atom \
        identification.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Pag],
    states: "Atoms that disagree on estimand identity publish an identified set / GraphDependent \
        result rather than a scalar mixture. Same class-posterior envelope as none: each PAG atom \
        uses the class ATE envelope (completion enumeration is not posterior probability) and \
        outer weights are posterior probabilities. Each PAG posterior atom is evaluated with the \
        existing class ATE envelope (completion enumeration is not posterior probability).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::TemporalAdmg],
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
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Bayesian],
    states: "Same ADMG graph-posterior envelope as none: each ADMG atom uses general.id + \
        functional.effect (not bayesian.gcomp or class completion enumeration). Each ADMG \
        posterior atom is identified with general.id and estimated with functional.effect (not \
        bayesian.gcomp). ADMG atoms are single graphs, not MEC completions; bidirected edges are \
        not coerced to Dag.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Frequentist],
    states: "Same ADMG graph-posterior envelope as none: each ADMG atom uses general.id + \
        functional.effect (not class completion enumeration or bayesian.gcomp). Each ADMG \
        posterior atom is identified with general.id and estimated with functional.effect. ADMG \
        atoms are single graphs, not MEC completions; bidirected edges are not coerced to Dag; \
        completion enumeration is not posterior probability.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Admg, crate::support::SupportValidation::Cheap],
    states: "Cheap runs ATE refuters on every identified atom against that atom's own estimate, \
        then mixes atom reports by frozen posterior weight when StructuralAggregationPolicy is \
        SameEstimandWeightedMean; the mixed check passes only if every contributing atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Admg, crate::support::SupportValidation::Full],
    states: "Full runs ATE refuters on every identified atom against that atom's own estimate, \
        then mixes atom reports by frozen posterior weight when StructuralAggregationPolicy is \
        SameEstimandWeightedMean; the mixed check passes only if every contributing atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag, crate::support::SupportInference::Bayesian],
    states: "Unidentified mass is retained; priors do not upgrade unidentified atoms. Priors do \
        not upgrade unidentified atoms.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag, crate::support::SupportInference::Frequentist],
    states: "Unidentified mass is retained.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Cpdag, crate::support::SupportInference::Bayesian],
    states: "Atoms that disagree on estimand identity publish an identified set / GraphDependent \
        result rather than a scalar mixture.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Cpdag, crate::support::SupportInference::Frequentist],
    states: "With more than one contributing atom the Frequentist SE is the joint \
        influence-function covariance of the atoms' IFs on shared rows with frozen graph weights \
        (estimate.graph_posterior.joint_if_se). Atoms that disagree on estimand identity publish \
        an identified set / GraphDependent result rather than a scalar mixture; \
        SameEstimandWeightedMean publishes E[τ | identified] on estimate.ate and \
        structural_response.conditional_on_identified even when unidentified mass is retained.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag, crate::support::SupportValidation::Cheap],
    states: "Cheap runs ATE refuters on every identified completion against that completion's own \
        estimate, mixes those reports by completion weight within the atom, then mixes atom \
        reports by frozen posterior weight when StructuralAggregationPolicy is \
        SameEstimandWeightedMean; the mixed check passes only if every contributing atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag, crate::support::SupportValidation::Full],
    states: "Full runs ATE refuters on every identified completion against that completion's own \
        estimate, mixes those reports by completion weight within the atom, then mixes atom \
        reports by frozen posterior weight when StructuralAggregationPolicy is \
        SameEstimandWeightedMean; the mixed check passes only if every contributing atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Frequentist],
    states: "StructuralAggregationPolicy is GraphDependentAtoms: estimate.ate and Frequentist SE \
        are withheld, structural_response publishes the identified set, and per-atom values are \
        retained. Unidentified mass is not redistributed. Under the interactive latency tier at \
        most 16 identified atoms are fitted (the highest-posterior-weight atoms, \
        estimate.envelope.interactive_subsample); subsampled-out mass is reported separately, not \
        as unidentified mass, and the result is GraphDependent.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Pag, crate::support::SupportInference::Frequentist],
    states: "StructuralAggregationPolicy chooses SameEstimandWeightedMean, IdentifiedSetEnvelope, \
        or GraphDependentAtoms.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "Cheap runs per-atom refuters and PPC against each atom's own estimate; outer scalar \
        mix is skipped under GraphDependentAtoms (`refute.envelope.graph_dependent_atoms`).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Full runs per-atom refuters, PPC, and prior-sensitivity against each atom's own \
        estimate; outer scalar mix is skipped under GraphDependentAtoms \
        (`refute.envelope.graph_dependent_atoms`). A mixed prior-sensitivity object is withheld.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap runs per-atom refuters (refute.envelope.class_posterior) against each atom's \
        own estimate; outer scalar mix is skipped.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::AverageEffect),
    when: [crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Full runs per-atom refuters (refute.envelope.class_posterior) against each atom's \
        own estimate; outer scalar mix is skipped.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::ConditionalEffect),
    when: [crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::TemporalAdmg],
    states: "A ConditionalEffect on a graph posterior of Admg atoms (or of TemporalAdmg atoms, \
        each read as the contemporaneous projection of its template) is answered on every atom by \
        the executor the query has on a supplied ADMG (the modifier-conditioned IDC contrast on a \
        latent-confounded atom, the DAG estimator on a latent-free one) and the atoms mix by \
        posterior probability. An atom the identifier refuses is unidentified posterior mass and \
        an atom whose estimator cannot be evaluated is unevaluable mass; neither is \
        redistributed, the result states both and resolves its status to graph-dependent when \
        either exceeds the tolerance. Several atoms that report row influence publish the \
        interval of the weighted influence on one shared sample, otherwise they are re-run on \
        shared resampled tables (Frequentist) or pooled draw by draw (Bayesian); an interval that \
        cannot be formed is withheld with the reason stated. Cheap and full run each atom's own \
        refuter suite against that atom's own estimate and mix the reports by posterior weight; a \
        mixed verdict passes only if every contributing atom passes. A latent-confounded atom \
        must be encodable without a bow (a directed and a bidirected edge on one pair).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::ConditionalEffect),
    when: [crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag],
    states: "Each CPDAG/PAG posterior atom is evaluated with the existing class ConditionalEffect \
        envelope (completion enumeration is not posterior probability). Outer weights are frozen \
        posterior probabilities via StructuralAggregationPolicy. Unidentified class mass is \
        retained. Atoms that disagree on estimand identity withhold the scalar and publish \
        structural_response.identified_set under GraphDependentAtoms; SameEstimandWeightedMean \
        publishes E[τ | identified] on estimate.ate and \
        structural_response.conditional_on_identified. Cheap/full run per-completion refuters \
        inside each atom (refute.envelope.class_posterior); outer scalar mix is skipped under \
        GraphDependentAtoms.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::ConditionalEffect),
    when: [crate::support::SupportGraphClass::Dag],
    states: "Per-atom conditional identification on DAG graph-posterior atoms. Published moments \
        are E[τ | identified] (identified-atom BMA); unidentified mass is a separate \
        non-renormalized axis (assumption envelope.conditional_on_identification). Frequentist \
        uses conditional.linear.adjustment; Bayesian uses conditional.bayesian and is not a \
        silent Frequentist reuse. Cheap/full run the refuters on each contributing atom against \
        that atom's own CATE and mix the reports by graph mass; the mixed check passes only if \
        every atom passes. Under the interactive latency tier at most 16 identified atoms are \
        fitted (the highest-posterior-weight atoms, estimate.envelope.interactive_subsample); the \
        mass of the atoms not fitted is reported separately as subsampled-out mass (in the \
        envelope diagnostic, and as subsampled_out_mass on the structured response or posterior \
        where the cell publishes one), not as unidentified or unevaluable mass, and the result is \
        GraphDependent.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::ConditionalEffect),
    when: [crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Frequentist],
    states: "With more than one contributing atom the Frequentist SE is the joint \
        influence-function covariance of the atoms' CATE IFs on shared rows with frozen graph \
        weights (estimate.graph_posterior.joint_if_se); each atom's CATE influence function \
        includes the sampling variance of the modifier mean.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::ConditionalEffect),
    when: [crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Prior sensitivity perturbs the prior in force (variance-multiplier grid around a \
        staged or transferred prior, alpha grid for a prior-bank compose, isotropic scale grid \
        only when no prior was supplied; the summary records the family) and the prior PPC \
        simulates from that prior.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportQuery::ChangeAttribution],
    states: "Atoms' posteriors are conditional on their structures and never mixed: the posterior \
        is published only when every atom publishes the very same draws, and is held to its \
        closed-form Dirichlet moments.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Admg],
    states: "Anomaly attribution over a graph posterior whose atoms are an Admg (attributed to \
        the noise blocks of its ancestral sub-graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportGraphClass::Admg],
    states: "Natural direct effect over a graph posterior of Admg atoms: the path-specific effect \
        along the edges that avoid the mediator, answered on every atom by the executor of the \
        atom's kind and mixed by posterior probability over the atoms that identify it.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Dag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg],
    states: "Every atom is answered by the executor the counterfactual has on a supplied \
        structure of the atom's kind and the atoms mix by posterior probability: the value is the \
        posterior-weighted mean over the atoms that identify and evaluate it; an atom the \
        identifier refuses is unidentified posterior mass, stated in the result, which resolves \
        its status to graph-dependent.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Dag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg],
    states: "The mixture is the posterior-weighted mean probability of each outcome level.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::MediationEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Dag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg],
    states: "Every atom is answered by the executor the query has on a supplied structure of the \
        atom's kind and the atoms mix by posterior probability: the value is the \
        posterior-weighted mean over the atoms that identify and evaluate it; an atom the \
        identifier refuses is unidentified posterior mass and is not redistributed, stated in the \
        result, which resolves its status to graph-dependent. The components of a mediation are \
        mixed one by one and no estimate.mediation.joint is disclosed over a graph posterior. A \
        graph posterior atom cannot hold a bow (a directed and a bidirected edge on one pair); \
        such an atom is refused when the posterior is built.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::MediationEffect, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Dag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg],
    states: "Each component is mixed over the atoms that identify it, never total minus direct.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Dag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg],
    states: "An atom the identifier refuses is unidentified posterior mass and is not \
        redistributed; the status resolves to graph-dependent. Cheap and full validation run each \
        atom's own refuter suite against that atom's own estimate and mix the reports by \
        posterior weight; a mixed verdict passes only if every contributing atom passes. \
        Frequentist: point only.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Cpdag],
    states: "Anomaly attribution over a graph posterior whose atoms are a Cpdag (member by member \
        over its DAG completions).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportGraphClass::Cpdag],
    states: "Natural direct effect over a graph posterior of Cpdag atoms: the path-specific \
        effect along the edges that avoid the mediator, answered on every atom by the executor of \
        the atom's kind and mixed by posterior probability over the atoms that identify it.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Dag],
    states: "Anomaly attribution over a graph posterior whose atoms are a Dag atom.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Pag],
    states: "Anomaly attribution over a graph posterior whose atoms are a Pag (member by member \
        over its MAG completions, each read as its most-confounded mixed graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportGraphClass::Pag],
    states: "Natural direct effect over a graph posterior of Pag atoms: the path-specific effect \
        along the edges that avoid the mediator, answered on every atom by the executor of the \
        atom's kind and mixed by posterior probability over the atoms that identify it.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalAdmg],
    states: "Anomaly attribution over a graph posterior whose atoms are a TemporalAdmg (the \
        template unrolled over the window its longest lag spans).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportGraphClass::TemporalAdmg],
    states: "Natural direct effect over a graph posterior of TemporalAdmg atoms: the \
        path-specific effect along the edges that avoid the mediator, answered on every atom by \
        the executor of the atom's kind and mixed by posterior probability over the atoms that \
        identify it.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalCpdag],
    states: "Anomaly attribution over a graph posterior whose atoms are a TemporalCpdag (member \
        by member over its temporal DAG completions).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::TemporalCpdag],
    states: "Linear unfolded point of a temporal cross-world effect on a TemporalCpdag graph \
        posterior (one atom per sampled template, mixed by posterior probability) with one lag: \
        the nested direct effect, the path-specific effect through the mediator, the total effect \
        of a counterfactual and the interventional-mean contrast, read from the temporal linear \
        adjustment slopes under the back-door set of the declared graph; a class graph runs on \
        every completion and publishes the completion-weighted mean.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportGraphClass::TemporalPag],
    states: "The sampling weights of a resampled series are read by the slope fits. A mapped \
        coefficient prior and a nonempty back-door set refuse.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag],
    states: "Linear point on each identified completion whose back-door set is empty, using the \
        existing temporal linear adjustment slopes. The published point is the \
        completion-weighted mean; enumeration is not a posterior probability. Nested is the \
        direct slope times the treatment contrast. Path-specific is the one-mediator edge \
        product. Counterfactual is the total slope times the contrast. InterventionalDistribution \
        publishes the linear interventional mean. The Bayesian point is the completion-weighted \
        mean of isotropic posterior means. A nonempty back-door set and a mapped coefficient \
        prior are refused.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalDag],
    states: "Anomaly attribution over a graph posterior whose atoms are a TemporalDag atom.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::TemporalDag],
    states: "Linear unfolded point of a temporal cross-world effect on a TemporalDag graph \
        posterior (one atom per sampled template, mixed by posterior probability) with one lag: \
        the nested direct effect, the path-specific effect through the mediator, the total effect \
        of a counterfactual and the interventional-mean contrast, read from the temporal linear \
        adjustment slopes under the back-door set of the declared graph.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalPag],
    states: "Anomaly attribution over a graph posterior whose atoms are a TemporalPag (member by \
        member over its temporal MAG completions).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::TemporalPag],
    states: "Linear unfolded point of a temporal cross-world effect on a TemporalPag graph \
        posterior (one atom per sampled template, mixed by posterior probability) with one lag: \
        the nested direct effect, the path-specific effect through the mediator, the total effect \
        of a counterfactual and the interventional-mean contrast, read from the temporal linear \
        adjustment slopes under the back-door set of the declared graph; a class graph runs on \
        every completion and publishes the completion-weighted mean.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::Admg, crate::support::SupportValidation::None],
    states: "Change attribution over a graph posterior whose atoms are an Admg (attributed to the \
        noise blocks of its ancestral sub-graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::MediationEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Dag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportInference::Frequentist],
    states: "Frequentist: each atom is evaluated by its own plug-in, with the row bootstrap of \
        the whole procedure for uncertainty when replicates are requested.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::MediationEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Dag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Cheap],
    states: "Validation cheap runs each atom's own refuter suite against that atom's own estimate \
        and mixes the reports of each refuter by posterior weight; a mixed verdict passes only if \
        every contributing atom passes (checked against the verdicts the same refuters give when \
        each atom runs alone), and a refuter that ran on only part of the mass says so \
        (refute.envelope.partial_coverage).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::MediationEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Dag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "The permutation placebos are compared for presence only, because each context draws \
        its own permutation.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::MediationEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Dag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Full],
    states: "Validation full runs each atom's own refuter suite against that atom's own estimate \
        and mixes the reports of each refuter by posterior weight; a mixed verdict passes only if \
        every contributing atom passes (checked against the verdicts the same refuters give when \
        each atom runs alone), and a refuter that ran on only part of the mass says so \
        (refute.envelope.partial_coverage).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Dag, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Cheap],
    states: "Cheap runs the functional refuter state of the whole procedure on the mixed value.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Dag, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Full],
    states: "Full refits the whole graph-posterior procedure under the functional refuters.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::Cpdag, crate::support::SupportValidation::None],
    states: "Change attribution over a graph posterior whose atoms are a Cpdag (member by member \
        over its DAG completions).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::Dag, crate::support::SupportValidation::None],
    states: "Change attribution over a graph posterior whose atoms are a Dag atom.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportGraphClass::Dag, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::None],
    states: "Natural direct effect over a graph posterior of Dag atoms: the path-specific effect \
        along the edges that avoid the mediator, answered on every atom by the executor of the \
        atom's kind and mixed by posterior probability over the atoms that identify it.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::Pag, crate::support::SupportValidation::None],
    states: "Change attribution over a graph posterior whose atoms are a Pag (member by member \
        over its MAG completions, each read as its most-confounded mixed graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::None],
    states: "Change attribution over a graph posterior whose atoms are a TemporalAdmg (the \
        template unrolled over the window its longest lag spans).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Bayesian],
    states: "TemporalCpdag, graph_posterior, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist],
    states: "TemporalCpdag, graph_posterior, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportValidation::None],
    states: "Change attribution over a graph posterior whose atoms are a TemporalCpdag (member by \
        member over its temporal DAG completions).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Bayesian],
    states: "Interval: each identified completion's functional is drawn from the tempered \
        Gaussian-likelihood slope posterior of its regressions; one completion publishes that \
        posterior and its equal-tailed credible interval, several publish an interval for the \
        identified set over the completion posteriors (enumeration weights are not posterior \
        mass, so the completion posteriors are not mixed).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "Interval: one shared circular-block bootstrap of series times refits every \
        regression of every identified completion on the same resampled times and reapplies the \
        frozen completion weights (CircularBlockSe for the reported completion-weighted point); \
        with several completions an Imbens-Manski interval for the identified set over the \
        completions is read off the same replicates. Withheld when no replicates are requested, \
        the bootstrap is cancelled, or too few replicates survive.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportValidation::None],
    states: "Change attribution over a graph posterior whose atoms are a TemporalDag atom.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Bayesian],
    states: "TemporalPag, graph_posterior, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportQuery::InterventionalDistribution, crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportQuery::PathSpecificEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "TemporalPag, graph_posterior, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::CrossWorld),
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportValidation::None],
    states: "Change attribution over a graph posterior whose atoms are a TemporalPag (member by \
        member over its temporal MAG completions).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::Interference),
    states: "An InterferenceQuery over a graph posterior executes the exposure contrast once \
        under the declared assignment design. The contrast is identified by the known assignment \
        mechanism and the exposure mapping on the fixed network, so no edge of any atom enters \
        the identification and the posterior cannot move the contrast, its sampling interval or \
        its posterior. Every atom that is a member of the posterior's graph class is an \
        identified atom with the one design identification, an atom that is not a member (a \
        cyclic mask or an unreadable mark) is unidentified posterior mass, and the structural \
        mixture and the mass axes are those of every graph-posterior route; the posterior's \
        variables must equal the unit table's.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::Interference),
    when: [crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "ATE-shaped contrast refuters do not apply.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::Interference),
    when: [crate::support::SupportValidation::Full],
    states: "Full validation adds a re-randomization test that the contrast is unbiased around \
        zero under the sharp null with the outcomes held fixed (the enumerated two-unit design \
        has re-drawn contrasts of mean zero and variance 18); the Gaussian posterior has no \
        re-randomization.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg],
    states: "Beside them the support of the curve over the posterior atoms is reported \
        (curve.atom_support): the identified mass equals the posterior weight of the accepted \
        atoms.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag],
    states: "Each CPDAG/PAG posterior atom is evaluated with the existing class response envelope \
        (completion enumeration is not posterior probability). Outer weights are frozen posterior \
        probabilities via StructuralAggregationPolicy \
        (estimate.graph_posterior.structural_aggregation). Unidentified class mass is retained. \
        Multi-atom aggregate bands are withheld under GraphDependentAtoms.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::Dag],
    states: "Every atom is answered by the executor the query has on a supplied Dag and the atoms \
        mix by posterior probability coordinate by coordinate: the value is the \
        posterior-weighted mean over the atoms that identify and evaluate it; an atom the \
        identifier refuses (a cyclic sample) is unidentified posterior mass, stated in the \
        result, which resolves its status to graph-dependent. An atom whose graph has no directed \
        path from the treatment to the outcome contributes the exact structural zero (degenerate \
        band, typed note response.dag.no_directed_path), checked against an exact zero. The \
        uncertainty of a mixture of several atoms is withheld with the stated reason when no \
        replicates are requested.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Dag],
    states: "One intervention coordinate only.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Dag],
    states: "Failed estimation is unevaluable, not unidentified: the atom keeps its \
        identification status with no value, its mass is reported as unevaluable_mass (also in \
        Python), and any unevaluable mass makes the result GraphDependent. Under the interactive \
        latency tier at most 16 identified atoms are fitted (the highest-posterior-weight atoms, \
        estimate.envelope.interactive_subsample); the mass of the atoms not fitted is reported \
        separately as subsampled-out mass (in the envelope diagnostic, and as subsampled_out_mass \
        on the structured response or posterior where the cell publishes one), not as \
        unidentified or unevaluable mass, and the result is GraphDependent.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Dag],
    states: "The random common cause is not applicable: the covariates of every atom are fixed by \
        that atom's graph, so an independent variable is not a node of any certified adjustment.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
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
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Bayesian],
    states: "Bayesian ADMG graph-posterior InterventionResponse uses functional.effect per atom \
        with frozen posterior mixing; aggregate bands are withheld when multiple atoms contribute.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Frequentist],
    states: "One intervention coordinate. Each ADMG posterior atom is identified with general.id \
        and estimated with functional.effect, then mixed by frozen posterior weight via \
        StructuralAggregationPolicy. Unidentified mass is retained. Multi-atom aggregate bands \
        are withheld. ADMG atoms are single graphs, not MEC completions.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Contrast-shaped ATE refuters are not supported.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Cheap],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check), and the central finite difference of the \
        identified intervention levels against the published derivative on its reported scale.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Full],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check), and the central finite difference of the \
        identified intervention levels against the published derivative on its reported scale, \
        and a whole-procedure row bootstrap of the derivative whose 95% range must contain the \
        published value.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Cheap],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check) (a multivariate point is Supported only \
        when it lies within the marginal ranges and no farther from its nearest observed \
        treatment row than 95% of the rows are from their own nearest other row); the \
        contrast-shaped finite difference has no plug-in for a vector-valued derivative and is \
        not reported.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Full],
    states: "The refuter state checks support at the evaluation point (an evaluation point beyond \
        the observed treatment range fails the check) (a multivariate point is Supported only \
        when it lies within the marginal ranges and no farther from its nearest observed \
        treatment row than 95% of the rows are from their own nearest other row); the \
        contrast-shaped finite difference has no plug-in for a vector-valued derivative and is \
        not reported, and a whole-procedure row bootstrap of the derivative whose 95% range must \
        contain the published value.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "A curve conditional on the atoms that identify it (lost mass to atoms the identifier \
        refuses) is refuted as that same conditional curve.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Cpdag, crate::support::SupportInference::Frequentist],
    states: "InterventionResponse cheap/full use query-native plugin-level refuters on the \
        frozen-weight scalar when SameEstimandWeightedMean applies.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag, crate::support::SupportInference::Bayesian],
    states: "Frozen graph weights, unidentified mass, failed mass, and subsampled-out mass remain \
        in structural_response.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag, crate::support::SupportInference::Bayesian],
    states: "Disagreeing completions withhold a posterior; no simultaneous band or general \
        multi-atom posterior mixture is supported.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag, crate::support::SupportInference::Frequentist],
    states: "Each CPDAG/PAG posterior atom is evaluated with the existing class response envelope \
        (completion enumeration is not posterior probability). Outer weights are frozen posterior \
        probabilities via StructuralAggregationPolicy \
        (estimate.graph_posterior.structural_aggregation). Unidentified class mass is retained. \
        Multi-atom aggregate bands are withheld under GraphDependentAtoms.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Bayesian],
    states: "Per-atom Bayesian g-computation supplies point responses; posterior graph weights \
        and all mass categories remain explicit. Multi-atom Bayesian aggregate intervals are \
        withheld.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Bayesian],
    states: "Per-atom Bayesian g-computation supplies atom point responses. Posterior graph \
        weights and all mass categories are retained; the conditional-on-identified point mean is \
        probability-weighted. Multi-atom Bayesian aggregate intervals are withheld \
        (`estimate.response.graph_posterior.uncertainty_withheld`): graph-specific dispersion and \
        a frozen-weight aggregate are different objects.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Frequentist],
    states: "Scalar one-coordinate Frequentist plugin level. Atom values, posterior graph \
        weights, mass categories, pointwise identified set, and conditional-on-identified mean \
        are retained. A Frequentist multi-atom frozen-weight aggregate publishes a joint-IF SE \
        from atom influences aligned on the shared data rows by complete-case row index \
        (`estimate.response.graph_posterior.joint_if_se`), at response_options.confidence_level; \
        response options apply to every atom; without aligned influences the interval is withheld \
        (`estimate.response.graph_posterior.uncertainty_withheld`).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Frequentist],
    states: "Simultaneous bands are not claimed.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Frequentist],
    states: "Each DAG atom is identified and estimated independently. Posterior graph weights, \
        atom values, identified/unidentified/unevaluable mass, the pointwise identified set, and \
        the conditional-on-identified mean are retained. The joint-IF SE is published only for a \
        scalar aggregate; a multi-atom curve withholds its band \
        (`estimate.response.graph_posterior.uncertainty_withheld`).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::Dag, crate::support::SupportValidation::Cheap],
    states: "Cheap runs each atom's own derivative refuter state against that atom's own estimate \
        (support at the evaluation point, the central finite difference of the identified levels \
        for a scalar derivative) and mixes the reports of each refuter by the posterior weight of \
        the atoms that produced them; a mixed verdict passes only if every contributing atom \
        passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::Dag, crate::support::SupportValidation::Full],
    states: "Full adds, per atom, the whole-procedure row bootstrap stability of the derivative \
        to the atom's own state (support at the evaluation point, the central finite difference \
        of the identified levels for a scalar derivative) and mixes the reports of each refuter \
        by the posterior weight of the atoms that produced them; a mixed verdict passes only if \
        every contributing atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportGraphClass::Dag, crate::support::SupportValidation::Cheap],
    states: "Cheap runs each atom's own derivative refuter state against that atom's own estimate \
        (support at the evaluation point) and mixes the reports of each refuter by the posterior \
        weight of the atoms that produced them; a mixed verdict passes only if every contributing \
        atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportGraphClass::Dag, crate::support::SupportValidation::Full],
    states: "Full adds, per atom, the whole-procedure row bootstrap stability of the derivative \
        to the atom's own state (support at the evaluation point) and mixes the reports of each \
        refuter by the posterior weight of the atoms that produced them; a mixed verdict passes \
        only if every contributing atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Dag, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "The whole graph-posterior procedure (every atom identified and fitted, atoms mixed \
        by posterior probability, mass the identifier refuses retained as unidentified) is re-run \
        on a permuted placebo treatment and, under full, on a random 80% row subset; the mixed \
        curve (the conditional-on-identified curve when mass is unidentified) is judged. These \
        verdicts speak to the estimator's behaviour under perturbation of the data it was given \
        and do not certify identification. ATE-shaped contrast refuters do not apply.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Pag, crate::support::SupportInference::Frequentist],
    states: "InterventionResponse cheap/full use query-native plugin-level refuters on the \
        frozen-weight scalar when SameEstimandWeightedMean applies.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "Bayesian cheap runs plugin-level overlap on the mixed intervention mean when \
        StructuralAggregationPolicy is SameEstimandWeightedMean.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Bayesian full runs plugin-level overlap plus sampling-stability on the mixed \
        intervention mean when StructuralAggregationPolicy is SameEstimandWeightedMean.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap runs plugin-level overlap on the mixed intervention mean when \
        StructuralAggregationPolicy is SameEstimandWeightedMean.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Full runs plugin-level overlap plus sampling-stability on the mixed intervention \
        mean when StructuralAggregationPolicy is SameEstimandWeightedMean.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::Admg, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Bayesian studies add the prior and posterior predictive checks of the outcome \
        regression and, under full, prior sensitivity.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Cpdag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "Each CPDAG completion keeps its Bayesian posterior response; cheap validation runs \
        overlap against the posterior-mean intervention level of each evaluable atom and mixes \
        reports only when atoms share an estimand.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Cpdag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Each CPDAG completion keeps its Bayesian posterior response; full validation runs \
        overlap and sampling-stability checks against each evaluable atom's posterior-mean \
        intervention level, mixing reports only when atoms share an estimand.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Cpdag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::None],
    states: "InterventionResponse cheap/full use query-native plugin-level refuters on the \
        frozen-weight scalar when SameEstimandWeightedMean applies.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "InterventionResponse cheap/full use query-native plugin-level refuters on the \
        frozen-weight scalar when SameEstimandWeightedMean applies.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Bayesian studies add the prior and posterior predictive checks and, under full, \
        prior sensitivity.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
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
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap runs overlap only against the conditional-on-identified mixture level; it is \
        not an ATE contrast suite.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Full adds sampling-stability of the g-comp level to overlap. Contrast-shaped \
        E-values are not supported.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Pag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "Each PAG completion keeps its Bayesian posterior response; cheap validation runs \
        overlap against the posterior-mean intervention level of each evaluable atom and mixes \
        reports only when atoms share an estimand.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Pag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Each PAG completion keeps its Bayesian posterior response; full validation runs \
        overlap and sampling-stability checks against each evaluable atom's posterior-mean \
        intervention level, mixing reports only when atoms share an estimand.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::StaticResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::Pag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::None],
    states: "InterventionResponse cheap/full use query-native plugin-level refuters on the \
        frozen-weight scalar when SameEstimandWeightedMean applies.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalAdmg],
    states: "Contrast of a pulse of the treatment at the first treated period read at the next \
        period, on a graph posterior of lagged TemporalAdmg atoms, each atom identified on the \
        unrolled window of its own template and mixed by posterior weight, unconditional on any \
        variable but the modifier, finite-discrete series.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalAdmg],
    states: "The window holds three periods (the history, the treated period and the outcome \
        period) and is identified by the complete ID algorithm (IDC for a conditional contrast). \
        A window that holds a hedge is refused with the next attempts, and a modifier a treated \
        period can reach is refused. Contemporaneous atoms and multiple outcome horizons are \
        refused.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalAdmg],
    states: "Contrast of the treatment held at the first treated period and the one after it, \
        read at the second, on a graph posterior of lagged TemporalAdmg atoms, each atom \
        identified on the unrolled window of its own template and mixed by posterior weight, \
        unconditional on any variable but the modifier, finite-discrete series.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportGraphClass::TemporalAdmg],
    states: "Contrast of a pulse of the treatment contrasted within the levels of a modifier read \
        at the first treated period and averaged over the modifier, on a graph posterior of \
        lagged TemporalAdmg atoms, each atom identified on the unrolled window of its own \
        template and mixed by posterior weight, unconditional on any variable but the modifier, \
        finite-discrete series.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalAdmg],
    states: "Contrast of the held treatment contrasted within the levels of a modifier read at \
        the first treated period and averaged over the modifier, on a graph posterior of lagged \
        TemporalAdmg atoms, each atom identified on the unrolled window of its own template and \
        mixed by posterior weight, unconditional on any variable but the modifier, \
        finite-discrete series.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag],
    states: "Outer weights are frozen posterior probabilities via StructuralAggregationPolicy.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag],
    states: "Same TemporalCpdag class-posterior envelope as none.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::AverageEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportGraphClass::TemporalPag],
    states: "An AverageEffect on one series under a temporal graph denotes the lag-0 contrast \
        E[Y_t | do(X_t = active)] - E[Y_t | do(X_t = control)]. A class graph posterior under \
        Bayesian inference mixes the frequentist-style suite (no predictive checks, no prior \
        sensitivity). The e-value passes only through the confidence limit of the effect, so a \
        TemporalDag Frequentist study without bootstrap replicates (no standard error) reports it \
        uninformative and failed, correctly, while the class and graph-posterior studies pass it. \
        Effect modifiers, a non-mean functional and a population other than AllObserved are \
        refused (next attempt: TemporalConditionalPulse or a temporal ResponseCurve).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportGraphClass::TemporalPag],
    states: "The circular-block bootstrap stability of a conditional effect is refused, not run: \
        the interaction design reads no sampling weights, and a weighted series is refused by the \
        class path as it is by the TemporalDag path.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag],
    states: "Atoms that disagree on estimand identity withhold estimate.ate and publish \
        structural_response.identified_set under GraphDependentAtoms; SameEstimandWeightedMean \
        publishes E[τ | identified] on estimate.ate and \
        structural_response.conditional_on_identified.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag],
    states: "One-modifier marginal effect on each identified completion of the temporal class, \
        using the existing temporal linear adjustment fit. The published point is the \
        completion-weighted mean; enumeration is not a posterior probability. W is \
        contemporaneous with the outcome. A single step only. The Bayesian point is the \
        completion-weighted mean of isotropic posterior means. More than one modifier, a \
        multi-step window and a mapped coefficient prior are refused.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportGraphClass::TemporalDag],
    states: "The functional refuter state runs the circular-shift placebo treatment, \
        contiguous-window subset stability and, under full, the placebo outcome and the \
        negative-control outcome, pre-trend and anticipation checks (Bayesian: placebo treatment, \
        prior sensitivity and, under full, the placebo outcome, the posterior predictive check of \
        a lag-aware reference model and the same control checks); the placebo and control checks \
        sit at the exact null 0 and the stability checks at the original value, and a planted \
        effect of the treatment of the pulse period is detected by the pre-trend check.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalDag],
    states: "A temporal conditional effect on a graph posterior of TemporalDag atoms is answered \
        on every atom (a stationary template with its lag mask) by the temporal adjustment route \
        of that template, and the atoms mix by posterior probability; an atom the identifier \
        refuses is unidentified posterior mass and an atom whose estimator cannot be evaluated is \
        unevaluable mass, neither redistributed. The result artifact declares the unfolded window \
        of the template its identification names. Cheap and full refit the whole graph-posterior \
        procedure under the refuters and mix each refuter's report by posterior weight.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalDag],
    states: "The functional refuter state runs the circular-shift placebo treatment, \
        contiguous-window subset stability and, under full, the placebo outcome and the \
        negative-control outcome, pre-trend and anticipation checks (Bayesian: placebo treatment, \
        prior sensitivity and, under full, the placebo outcome, the posterior predictive check of \
        a lag-aware reference model and the same control checks); the placebo and control checks \
        sit at the exact null 0 and the stability checks at the original value, and a planted \
        effect of the treatment of the pulse period is detected by the pre-trend check.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalPag],
    states: "Same TemporalPag class-posterior envelope as none.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalPag],
    states: "Outer weights are frozen posterior probabilities.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportInference::Frequentist],
    states: "Frequentist: the identified functional is evaluated by the finite-discrete plug-in \
        on the lag-aligned window table, with circular blocks of consecutive windows (never \
        shorter than the window) for uncertainty when replicates are requested.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Cheap],
    states: "Validation cheap: Cheap validation refits the plug-in on a random contiguous stretch \
        of 80% of the windows and on windows whose treatment columns are rotated together by \
        whole windows; full adds a 50% stretch and a split-half stationarity test.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Full],
    states: "Validation full: Cheap validation refits the plug-in on a random contiguous stretch \
        of 80% of the windows and on windows whose treatment columns are rotated together by \
        whole windows; full adds a 50% stretch and a split-half stationarity test.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Bayesian],
    states: "Same TemporalCpdag class-posterior envelope as none: completion enumeration is not \
        posterior probability; outer weights are frozen posterior probabilities; unidentified \
        mass is retained; priors do not upgrade unidentified atoms.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Bayesian],
    states: "Each TemporalCpdag posterior atom is reconstructed from adjacency + lag_masks and \
        evaluated with the existing temporal class Bayesian envelope (completion enumeration is \
        not posterior probability).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Bayesian],
    states: "Outer weights are frozen posterior probabilities.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Bayesian],
    states: "TemporalCpdag, graph_posterior, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist],
    states: "Same TemporalCpdag class-posterior envelope as none: completion enumeration is not \
        posterior probability; outer weights are frozen posterior probabilities; unidentified \
        mass is retained. Unidentified class mass is retained and not redistributed.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist],
    states: "Each TemporalCpdag posterior atom is reconstructed from adjacency + lag_masks and \
        evaluated with the existing temporal class envelope (completion enumeration is not \
        posterior probability).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist],
    states: "Outer weights are frozen posterior probabilities via StructuralAggregationPolicy.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist],
    states: "TemporalCpdag, graph_posterior, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "The functional refuter state runs the circular-shift placebo treatment, \
        contiguous-window subset stability and, under full, the placebo outcome and the \
        negative-control outcome, pre-trend and anticipation checks (Bayesian: placebo treatment, \
        prior sensitivity and, under full, the placebo outcome, the posterior predictive check of \
        a lag-aware reference model and the same control checks); the placebo and control checks \
        sit at the exact null 0 and the stability checks at the original value, and a planted \
        effect of the treatment of the pulse period is detected by the pre-trend check.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "The functional refuter state runs the circular-shift placebo treatment, \
        contiguous-window subset stability and, under full, the placebo outcome and the \
        negative-control outcome, pre-trend and anticipation checks (Bayesian: placebo treatment, \
        prior sensitivity and, under full, the placebo outcome, the posterior predictive check of \
        a lag-aware reference model and the same control checks); the placebo and control checks \
        sit at the exact null 0 and the stability checks at the original value, and a planted \
        effect of the treatment of the pulse period is detected by the pre-trend check.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Bayesian],
    states: "Unidentified class mass is retained; priors do not upgrade unidentified atoms.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Bayesian],
    states: "Interval: each identified completion's functional is drawn from the tempered \
        Gaussian-likelihood slope posterior of its regressions; one completion publishes that \
        posterior and its equal-tailed credible interval, several publish an interval for the \
        identified set over the completion posteriors (enumeration weights are not posterior \
        mass, so the completion posteriors are not mixed).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "With more than one contributing atom the Frequentist SE is the joint \
        influence-function covariance of the atoms' IFs on shared rows with frozen graph weights \
        (estimate.graph_posterior.joint_if_se).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "Unidentified class mass is retained.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "Interval: one shared circular-block bootstrap of series times refits every \
        regression of every identified completion on the same resampled times and reapplies the \
        frozen completion weights (CircularBlockSe for the reported completion-weighted point); \
        with several completions an Imbens-Manski interval for the identified set over the \
        completions is read off the same replicates. Withheld when no replicates are requested, \
        the bootstrap is cancelled, or too few replicates survive.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "ATE refuters are not attached.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportValidation::Cheap],
    states: "Cheap runs existing TemporalDag Pulse/Sustained refuters on each contributing \
        identified completion, then mixes those atom reports by frozen posterior weight; the \
        mixed check passes only if every contributing atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportValidation::Full],
    states: "Full runs existing TemporalDag Pulse/Sustained refuters on each contributing \
        identified completion, then mixes those atom reports by frozen posterior weight; the \
        mixed check passes only if every contributing atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Bayesian],
    states: "PPC aggregates contributing atoms. Every completion or graph atom is fitted under \
        this correction before mixing. The prior PPC simulates from the prior in force. Under the \
        interactive latency tier at most 16 identified atoms are fitted (the \
        highest-posterior-weight atoms, estimate.envelope.interactive_subsample); the mass of the \
        atoms not fitted is reported separately as subsampled-out mass (in the envelope \
        diagnostic, and as subsampled_out_mass on the structured response or posterior where the \
        cell publishes one), not as unidentified or unevaluable mass, and the result is \
        GraphDependent.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Bayesian],
    states: "Multi-step uses sequential g-computation with no last-step collapse. The staged \
        prepared result equals fresh and consumes cached per-atom identification.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Frequentist],
    states: "They do not rediscover graphs. Each identified DBN atom uses its own I(h), with \
        fixed posterior graph weights and unidentified mass retained. When requested, uncertainty \
        refits every contributing atom on the same circular-block replicate before mixing; it is \
        not a sum of atom variances.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Frequentist],
    states: "Frequentist uncertainty (when replicates are requested) is a shared circular-block \
        bootstrap over lag-aligned series times: blocks of consecutive times are resampled over \
        the window where every atom's maximal lag window is available, each atom's lag-aligned \
        design keeps its rows' original lag windows (no row pairs an outcome with lags from an \
        unrelated block), every contributing atom is refit on the same resampled times, and the \
        replicate SD is scaled by the circular-Bartlett fixed-b factor. Block length is max(span, \
        ⌈m^{1/3}⌉) over the m shared times (span = max lag + 1), lengthened to ⌈b_PW·m^{1/6}⌉ \
        (the Politis-White length at the fixed-b testing rate) when any atom's influence, the \
        mixture score, or any fitted regression's normal-equation score (residuals included) is \
        persistently dependent; estimate.temporal.circular_block_se.short_series warns when the \
        score effective rows (the smallest over every atom's and the mixture's score of the lag-1 \
        and block-length readings) fall below 155 (docs/short-series-thresholds.md). Python \
        reaches this cell through analyze(discovery=DbnPosterior(...) or GraphPosterior(...), \
        inference=Frequentist()) and PreparedAnalysis.prepare(discovery=...); the shared-block \
        replicate count follows an explicit bootstrap or the latency tier (interactive: 0, SE \
        withheld). The result carries structural_response (posterior-probability atoms, \
        identified and unidentified mass, identified set).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Frequentist],
    states: "Single- and multi-step sustained policies use per-atom temporal \
        adjustment/sequential g-computation. Fixed graph weights are mixed inside each shared \
        circular-block replicate.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Multi-step cheap/full refit the actual sequential model on each graph atom; the \
        intervention window is preserved.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Bayesian],
    states: "Outer weights are frozen posterior probabilities.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Bayesian],
    states: "Each TemporalPag posterior atom is reconstructed from adjacency + lag_masks + \
        mark_masks and evaluated with the existing temporal class Bayesian envelope (completion \
        enumeration is not posterior probability).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Bayesian],
    states: "TemporalPag, graph_posterior, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "Outer weights are frozen posterior probabilities via StructuralAggregationPolicy. \
        Unidentified class mass is retained.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "Each TemporalPag posterior atom is reconstructed from adjacency + lag_masks + \
        mark_masks and evaluated with the existing temporal class envelope (completion \
        enumeration is not posterior probability).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "TemporalPag, graph_posterior, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportValidation::Cheap],
    states: "Cheap runs existing TemporalDag Pulse/Sustained refuters on each contributing \
        identified completion, then mixes those atom reports by frozen posterior weight; the \
        mixed check passes only if every contributing atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportValidation::Full],
    states: "Full runs existing TemporalDag Pulse/Sustained refuters on each contributing \
        identified completion, then mixes those atom reports by frozen posterior weight; the \
        mixed check passes only if every contributing atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalPulse, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "The functional refuter state runs the circular-shift placebo treatment, \
        contiguous-window subset stability and, under full, the placebo outcome and the \
        negative-control outcome, pre-trend and anticipation checks (Bayesian: placebo treatment, \
        prior sensitivity and, under full, the placebo outcome, the posterior predictive check of \
        a lag-aware reference model and the same control checks); the placebo and control checks \
        sit at the exact null 0 and the stability checks at the original value, and a planted \
        effect of the treatment of the pulse period is detected by the pre-trend check.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::TemporalConditionalSustained, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "The functional refuter state runs the circular-shift placebo treatment, \
        contiguous-window subset stability and, under full, the placebo outcome and the \
        negative-control outcome, pre-trend and anticipation checks (Bayesian: placebo treatment, \
        prior sensitivity and, under full, the placebo outcome, the posterior predictive check of \
        a lag-aware reference model and the same control checks); the placebo and control checks \
        sit at the exact null 0 and the stability checks at the original value, and a planted \
        effect of the treatment of the pulse period is detected by the pre-trend check.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "Cheap runs existing TemporalDag Pulse/Sustained refuters on each contributing \
        identified completion, then mixes those atom reports by frozen posterior weight; the \
        mixed check passes only if every contributing atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Full runs existing TemporalDag Pulse/Sustained refuters on each contributing \
        identified completion, then mixes those atom reports by frozen posterior weight; the \
        mixed check passes only if every contributing atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap runs existing TemporalDag Pulse/Sustained refuters on each contributing \
        identified completion (or that atom's shared design), then mixes those atom reports by \
        frozen posterior weight; the mixed check passes only if every contributing atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Full runs existing TemporalDag Pulse/Sustained refuters on each contributing \
        identified completion (or that atom's shared design), then mixes those atom reports by \
        frozen posterior weight; the mixed check passes only if every contributing atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Full prior sensitivity perturbs the prior in force (variance-multiplier grid around \
        a staged or transferred prior, alpha grid for a prior-bank compose, isotropic scale grid \
        only when no prior was supplied); the prior PPC simulates from that prior and the \
        posterior PPC adds a lag-1 residual-autocorrelation (serial) discrepancy.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Applicable temporal refuters run on every contributing atom against that atom's own \
        posterior mean (not the pooled mean) and mix by posterior mass; they do not rediscover \
        graphs.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "PPC and prior-sensitivity aggregate contributing atoms.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Bayesian PPC checks each stationary mechanism separately; full prior sensitivity \
        refits the composed effect.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Full prior sensitivity perturbs the prior in force (variance-multiplier grid around \
        a staged or transferred prior, alpha grid for a prior-bank compose, isotropic scale grid \
        only when no prior was supplied, which is always the case for multi-step windows because \
        they refuse transfer); the prior PPC simulates from that prior and the posterior PPC adds \
        a lag-1 residual-autocorrelation (serial) discrepancy.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::None],
    states: "Single-step cheap/full retain temporal refuters. Multi-step cheap/full refit the \
        composed sequential effect per atom; Bayesian PPC checks stationary mechanisms and full \
        prior sensitivity refits the whole effect.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalEffect),
    when: [crate::support::SupportQuery::PulseEffect, crate::support::SupportQuery::SustainedEffect, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Applicable temporal refuters run on every contributing atom against that atom's own \
        estimate (not the pooled mean) and mix by fixed graph weight; the mixed check passes only \
        if every atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalAdmg],
    states: "Natural mediation of one treatment on one outcome at the pulse period through the \
        declared mediator, on a graph posterior of lagged TemporalAdmg atoms, each atom \
        identified on the unrolled window of its own template and mixed by posterior weight, \
        finite-discrete series: the path-specific identifier decides the total, natural direct \
        and pure natural indirect effects on the unrolled window ADMG (the edge g-formula, or the \
        district formula with the recanting-district criterion).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportGraphClass::TemporalPag],
    states: "The treatment is the pulse period's coordinate, the outcome the horizon period's \
        coordinate and the mediators the declared variable at every period between them. One \
        outcome horizon per study.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalCpdag],
    states: "Outer weights are frozen posterior probabilities via StructuralAggregationPolicy.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalPag],
    states: "Natural mediation of one treatment on one outcome at the pulse period through the \
        declared mediator, on a graph posterior of TemporalPag atoms, finite-discrete series: \
        each stationary MAG completion of the template is unfolded one template lag further back \
        than the window, marginalized onto it by the inducing-path rule and read through the \
        ADMGs that share its MAG; the contrast is reported only when every candidate identifies \
        it, as a point when the candidates yield one functional and as the identified set over \
        the distinct functionals otherwise.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "Frequentist: the identified functional is evaluated by the finite-discrete plug-in \
        on the lag-aligned window table, with circular blocks of consecutive windows (never \
        shorter than the window) for uncertainty when replicates are requested.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportValidation::Cheap],
    states: "Validation cheap: Cheap and full validation run the mediation-native suite on the \
        window table.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportValidation::Full],
    states: "Validation full: Cheap and full validation run the mediation-native suite on the \
        window table.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Bayesian],
    states: "Same TemporalCpdag class-posterior Bayesian mediation envelope as none. Each \
        TemporalCpdag posterior atom is reconstructed from adjacency + lag_masks and evaluated \
        with the existing temporal class Bayesian mediation envelope. Unidentified class mass is \
        retained; priors do not upgrade unidentified atoms.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist],
    states: "Same TemporalCpdag class-posterior mediation envelope as none. Single horizon only. \
        Each TemporalCpdag posterior atom is reconstructed from adjacency + lag_masks and \
        evaluated with the existing temporal class mediation envelope (completion enumeration is \
        not posterior probability). Unidentified class mass is retained. Each atom uses its own \
        S(h); sets are not unioned across atoms. Total, Direct and Mediated are fixed-weight \
        means over evaluable atoms when StructuralAggregationPolicy is SameEstimandWeightedMean. \
        Shared circular-block bootstrap across posterior atoms when mixable.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Bayesian],
    states: "Under the interactive latency tier at most 16 identified atoms are fitted (the \
        highest-posterior-weight atoms, estimate.envelope.interactive_subsample); the mass of the \
        atoms not fitted is reported separately as subsampled-out mass (in the envelope \
        diagnostic, and as subsampled_out_mass on the structured response or posterior where the \
        cell publishes one), not as unidentified or unevaluable mass, and the result is \
        GraphDependent. Each atom uses that atom's cached per-horizon S(h) (its I(h) plus its \
        mediator-outcome confounders), not a union across atoms. Frozen posterior weights publish \
        StructuralAggregationPolicy in estimate.graph_posterior.structural_aggregation.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Frequentist],
    states: "They do not rediscover graphs. Single horizon only; multi-horizon grids are refused \
        (fresh and prepared). Frozen posterior weights via StructuralAggregationPolicy \
        (estimate.graph_posterior.structural_aggregation). Each identified atom uses its own S(h) \
        (its I(h) plus mediator-outcome confounders); sets are not unioned. Total, Direct and \
        Mediated are fixed-weight means over evaluable atoms. When replicates are requested, one \
        shared circular-block replicate over the lag-aligned series times every atom can evaluate \
        refits every atom's three mechanism regressions and mixes them with the frozen weights \
        inside the replicate, so the three SEs are for the reported aggregate and include \
        between-atom covariance; the block length is dependence-aware (at least max(span, \
        ⌈m^{1/3}⌉), lengthened on persistent contrast or normal-equation scores) and the \
        replicate SD carries the circular-Bartlett fixed-b factor; \
        estimate.temporal.circular_block_se.short_series warns below the temporal mediation \
        threshold (one atom) or the mixture threshold. With one identified atom this is that \
        atom's own block bootstrap. Without usable replicates the aggregate SE is withheld \
        (estimate.dbn_posterior.mediation.uncertainty_withheld); no iid SE is substituted. \
        Identified/unidentified/unevaluable mass, atom values and the atom range are in \
        structural_response (posterior_probability weights); unidentified or unevaluable mass \
        makes the status GraphDependent. Failed estimation is unevaluable, not unidentified.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap runs mediation refuters on each contributing posterior atom against that \
        atom's own contrast, then mixes those atom reports by frozen posterior weight when \
        SameEstimandWeightedMean applies. ATE refuters are not attached.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Full runs mediation refuters on each contributing posterior atom against that atom's \
        own contrast, then mixes those atom reports by frozen posterior weight when \
        SameEstimandWeightedMean applies.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "Cheap runs the mediation suite on every contributing atom against that atom's own \
        composed effect using that atom's S(h), mixes reports by posterior mass, and adds \
        mechanism PPC.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Full adds contiguous-window stability and contrast prior sensitivity to the cheap \
        mediation refuters and mechanism PPC, mixed by posterior mass.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap runs the mediation suite (placebo-mediator, RCC, empirical binary \
        mediator-range overlap when applicable) on every contributing atom against that atom's \
        own contrast using that atom's S(h), not the pooled mean, and mixes reports by fixed \
        graph weight; the mixed check passes only if every atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalMediation),
    when: [crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Full adds contiguous-window stability to the cheap per-atom mediation refuters, \
        mixed by fixed graph weight; the mixed check passes only if every atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity],
    states: "Every atom (a stationary template with its lag mask) is answered by the temporal \
        slope design of that template and the atoms mix by posterior probability; an atom the \
        identifier refuses (a cyclic sample) is unidentified posterior mass, stated in the \
        result, which resolves its status to graph-dependent.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse],
    states: "Same mixed intervention surface as none. One intervention coordinate. Unidentified \
        mass is retained.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::ResponseCurve],
    states: "The random common cause is not applicable: the adjustment of each horizon is a \
        certified set of lagged nodes of the supplied graph, so an independent series is not a \
        node of any certified adjustment, and that is reported with this reason. Complete \
        observations only.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag],
    states: "Local linear slope on each identified completion, using the existing temporal \
        derivative response. The published point is the completion-weighted mean of those slopes; \
        enumeration is not a posterior probability. The Bayesian point is the completion-weighted \
        mean of isotropic posterior means. Order other than one, more than one horizon and a \
        mapped coefficient prior are refused.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag],
    states: "Unidentified class mass is retained.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportQuery::ResponseCurve, crate::support::SupportInference::Bayesian],
    states: "Multi-atom aggregate credible bands are withheld.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportInference::Frequentist],
    states: "Multi-atom aggregate bands are withheld.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportValidation::Cheap],
    states: "Cheap runs each atom's own derivative refuter state against that atom's own estimate \
        (support at the evaluation point, and for an identity-scale first derivative the \
        unit-step difference of the identified levels) and the TemporalDag Pulse-native suite on \
        its Pulse witness, and mixes the reports of each refuter by the posterior weight of the \
        atoms that produced them.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportValidation::Full],
    states: "Full adds, per atom, the treatment placebo, data subset and circular-block stability \
        checks (Frequentist) of the Pulse witness to the atom's own state (support at the \
        evaluation point, and for an identity-scale first derivative the unit-step difference of \
        the identified levels) and mixes the reports of each refuter by the posterior weight of \
        the atoms that produced them.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::SemiElasticity, crate::support::SupportValidation::Cheap],
    states: "Cheap runs each atom's own derivative refuter state against that atom's own estimate \
        (support at the evaluation point) and the TemporalDag Pulse-native suite on its Pulse \
        witness, and mixes the reports of each refuter by the posterior weight of the atoms that \
        produced them.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::SemiElasticity, crate::support::SupportValidation::Full],
    states: "Full adds, per atom, the treatment placebo, data subset and circular-block stability \
        checks (Frequentist) of the Pulse witness to the atom's own state (support at the \
        evaluation point) and mixes the reports of each refuter by the posterior weight of the \
        atoms that produced them.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "These verdicts speak to the estimator's behaviour under perturbation of the data it \
        was given and do not certify identification. ATE-shaped contrast refuters do not apply.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Bayesian],
    states: "TemporalCpdag, graph_posterior, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Bayesian],
    states: "Per-atom Bayesian TemporalCpdag class envelopes are mixed by frozen posterior weight \
        via StructuralAggregationPolicy.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Bayesian],
    states: "Each TemporalCpdag posterior atom is reconstructed and evaluated with the existing \
        temporal class Bayesian response envelope; outer weights are frozen posterior \
        probabilities via StructuralAggregationPolicy.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist],
    states: "TemporalCpdag, graph_posterior, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist],
    states: "Each TemporalCpdag posterior atom is reconstructed and evaluated with the existing \
        temporal class InterventionResponse envelope, then mixed by frozen posterior weight via \
        StructuralAggregationPolicy.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportInference::Frequentist],
    states: "Each TemporalCpdag posterior atom is reconstructed and evaluated with the existing \
        temporal class response envelope; outer weights are frozen posterior probabilities via \
        StructuralAggregationPolicy.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Bayesian],
    states: "Band: each identified completion's derivative is drawn from the tempered \
        Gaussian-likelihood slope posterior; one completion publishes its credible band (sup-t \
        simultaneous band for several coordinates), several publish the union of the completions' \
        credible intervals as an envelope band for the identified set (completion posteriors are \
        not mixed).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "Band: one shared circular-block bootstrap of series times refits every outcome \
        regression of every identified completion and reapplies the frozen completion weights; a \
        scalar interval or pointwise band for the completion-weighted derivative, with a sup-t \
        simultaneous band for several coordinates (CircularBlockSe). Withheld when no replicates \
        are requested, the bootstrap is cancelled, or too few replicates survive.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "Multi-atom aggregate bands are withheld.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportValidation::Cheap],
    states: "The whole temporal executor (horizon proofs, every identified completion and the \
        class mixing, every posterior atom and the posterior mixing, estimation) is re-run on \
        perturbed series: support of the published curve; a placebo treatment (the treatment \
        series with its time-ordered blocks of about n^(1/3) steps shuffled, which keeps the \
        serial structure inside a block and removes every link to the outcome and the adjustment \
        lags; the refit curve must be flat).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportValidation::Full],
    states: "The whole temporal executor (horizon proofs, every identified completion and the \
        class mixing, every posterior atom and the posterior mixing, estimation) is re-run on \
        perturbed series: support of the published curve; a placebo treatment (the treatment \
        series with its time-ordered blocks of about n^(1/3) steps shuffled, which keeps the \
        serial structure inside a block and removes every link to the outcome and the adjustment \
        lags; the refit curve must be flat); under full, a circular 80% window of the series \
        (every step is kept with equal probability, so the window curves are centred on the \
        full-sample curve; every retained step keeps its true predecessor except the one after \
        the wrap) is added and the full-sample curve must be a typical draw among the window \
        curves.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Bayesian],
    states: "Per-atom Bayesian TemporalDag intervention surfaces are mixed by frozen posterior \
        weight via StructuralAggregationPolicy (estimate.graph_posterior.structural_aggregation).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Bayesian],
    states: "Per-atom Bayesian TemporalDag response surfaces are mixed by frozen posterior \
        weight. Unidentified mass is retained; the result is GraphDependent when any mass is \
        unidentified or unevaluable.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Frequentist],
    states: "Each TemporalDag atom is identified and estimated with the existing temporal \
        InterventionResponse estimator, then mixed by frozen posterior weight via \
        StructuralAggregationPolicy (estimate.graph_posterior.structural_aggregation).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Frequentist],
    states: "Each TemporalDag posterior atom is identified at every requested horizon with its \
        own I(h) and estimated with the existing TemporalDag response estimator. Frozen posterior \
        weights mix the atom surfaces (`StructuralAggregationPolicy`); unidentified mass is \
        retained and makes the result GraphDependent. Failed estimation is unevaluable, not \
        unidentified. Completion enumeration is not used (atoms are DAGs). Multi-atom aggregate \
        bands are withheld (`estimate.response.dbn_posterior.uncertainty_withheld`).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportValidation::Cheap],
    states: "The whole temporal executor (horizon proofs, every posterior atom and the posterior \
        mixing, estimation) is re-run on perturbed series: support of the published curve; a \
        placebo treatment (the treatment series with its time-ordered blocks of about n^(1/3) \
        steps shuffled, which keeps the serial structure inside a block and removes every link to \
        the outcome and the adjustment lags; the refit curve must be flat).",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportValidation::Full],
    states: "The whole temporal executor (horizon proofs, every posterior atom and the posterior \
        mixing, estimation) is re-run on perturbed series: support of the published curve; a \
        placebo treatment (the treatment series with its time-ordered blocks of about n^(1/3) \
        steps shuffled, which keeps the serial structure inside a block and removes every link to \
        the outcome and the adjustment lags; the refit curve must be flat); under full, a \
        circular 80% window of the series (every step is kept with equal probability, so the \
        window curves are centred on the full-sample curve; every retained step keeps its true \
        predecessor except the one after the wrap) is added and the full-sample curve must be a \
        typical draw among the window curves.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Bayesian],
    states: "TemporalPag, graph_posterior, Bayesian.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Bayesian],
    states: "Per-atom Bayesian TemporalPag class envelopes are mixed by frozen posterior weight \
        via StructuralAggregationPolicy.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Bayesian],
    states: "Each TemporalPag posterior atom is reconstructed and evaluated with the existing \
        temporal class Bayesian response envelope; outer weights are frozen posterior \
        probabilities via StructuralAggregationPolicy.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "TemporalPag, graph_posterior, Frequentist.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "Each TemporalPag posterior atom is reconstructed and evaluated with the existing \
        temporal class InterventionResponse envelope, then mixed by frozen posterior weight via \
        StructuralAggregationPolicy.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::ResponseCurve, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist],
    states: "Each TemporalPag posterior atom is reconstructed and evaluated with the existing \
        temporal class response envelope; outer weights are frozen posterior probabilities via \
        StructuralAggregationPolicy.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::AverageDerivative, crate::support::SupportQuery::DirectionalDerivative, crate::support::SupportQuery::Elasticity, crate::support::SupportQuery::PointDerivative, crate::support::SupportQuery::ResponseJacobian, crate::support::SupportQuery::SemiElasticity, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Bayesian studies add the prior and posterior predictive checks of the witness \
        regression and, under full, prior sensitivity.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "Cheap runs the Pulse-native temporal refuters on every contributing class-posterior \
        atom against that atom's own Pulse witness and mixes by frozen graph weight; the mixed \
        check passes only if every atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Full runs the Pulse-native temporal refuters on every contributing class-posterior \
        atom against that atom's own Pulse witness and mixes by frozen graph weight; the mixed \
        check passes only if every atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap runs the TemporalDag Pulse-native suite on every contributing class-posterior \
        atom against that atom's own Pulse witness and mixes those reports by frozen graph \
        weight; the mixed check passes only if every atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Full runs the TemporalDag Pulse-native suite on every contributing class-posterior \
        atom against that atom's own Pulse witness and mixes those reports by frozen graph \
        weight; the mixed check passes only if every atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Cheap],
    states: "Cheap runs the Pulse-native temporal refuters on every contributing atom against \
        that atom's own Pulse witness and mixes by frozen graph weight; the mixed check passes \
        only if every atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::Full],
    states: "Full runs the Pulse-native temporal refuters (and Bayesian predictive checks) on \
        every contributing atom against that atom's own Pulse witness and mixes by frozen graph \
        weight; the mixed check passes only if every atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap],
    states: "Cheap runs the TemporalDag Pulse-native suite on every contributing atom against \
        that atom's own Pulse witness (first requested horizon) and mixes those reports by frozen \
        graph weight; the mixed check passes only if every atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "AverageEffect refuters are not attached to ResponseCurve.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::TemporalResponse),
    when: [crate::support::SupportQuery::InterventionResponse, crate::support::SupportGraphClass::TemporalDag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::Full],
    states: "Full runs the TemporalDag Pulse-native suite on every contributing atom against that \
        atom's own Pulse witness and mixes those reports by frozen graph weight; the mixed check \
        passes only if every atom passes.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::Transport),
    states: "A TransportQuery over a graph posterior reads every posterior atom as a selection \
        diagram with the declared selection targets and decides it by sID on its own graph. An \
        atom with a certified formula is an identified atom that retains it; an atom sID does not \
        certify is unidentified posterior mass, and a certified recursive factorization the \
        trial-to-target weighting cannot evaluate is unevaluable mass. The atoms mix by posterior \
        probability and neither lost mass is redistributed: the published contrast is the \
        transported contrast conditional on the atoms that identify and evaluate, and the result \
        states the unidentified and unevaluable mass and resolves its status to graph-dependent \
        when either exceeds the tolerance. The contrast is estimated by the trial-to-target \
        weighting of the supplied selection and treatment probabilities (binary Dahabreh IPW from \
        caller-supplied trial membership and known probabilities). RecursiveFactorization and \
        NotCertified refuse.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::Transport),
    when: [crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag],
    states: "An atom of a Cpdag or Pag posterior names a class of selection diagrams, so it is \
        run through the class envelope of sID (every DAG completion of a Cpdag read as the ADMG \
        with no bidirected edge, every ADMG sharing the m-separation model of a MAG completion of \
        a Pag): the atom is identified when some member certifies a formula and unidentified mass \
        when none does, and the members the class leaves uncertified are disclosed on the result. \
        Completion weights inside an atom are enumeration weights, not posterior probabilities.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::Transport),
    when: [crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "ATE-shaped contrast refuters do not apply.",
}

crate::support::statement! {
    operation: super::RouteCell::GraphPosterior(super::GraphPosteriorCell::Transport),
    when: [crate::support::SupportValidation::Full],
    states: "Full validation adds to the cheap transport-native suite a whole-procedure bootstrap \
        of the transported contrast (rows, or circular blocks on one series) whose 95% percentile \
        range must contain the published value; replicates whose resampled table has no trial \
        row, no target row or a single arm are failed and not counted.",
}
