//! Lowering of the static mediation and structural-model cells: mediation and nested
//! counterfactuals on a DAG, and the counterfactual, attribution and change queries
//! on a DAG or a lag-aligned temporal DAG.
//!
//! Mediation lowers to the natural-effect theorem target, built here once for the
//! static and temporal mediation executors alike. The structural-model queries
//! lower to their typed functional, with one mechanism model per graph node from
//! the candidate registry the route fits, and the Dirichlet row-weight posterior the
//! Bayesian procedures draw.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::ClaimKind;
use antecedent_core::{
    AssumptionSet, CausalQuery, Conditioning, CrossWorldPremise, GraphFamily, HistoryWindow,
    InferenceSelection, InitialLaw, Lag, LikelihoodModel, MediationArms, MediationComponent,
    MediationContrast, MediationQuery, MediationTarget, ModelAssumptions, NodeRef, ObservationUnit,
    OrdinaryBayesianLikelihood, OutcomeQuantity, Prior, QuantityUnits, ScientificTarget,
    ScoreFrequentist, ScoreModel, TargetForm, TemporalPolicy, TimeFrame, VariableId, WorldBinding,
};
use antecedent_data::{TableView, TabularData};
use antecedent_graph::{Dag, DenseNodeId, MarkedEdge, TemporalDag};
use std::collections::{BTreeMap, BTreeSet};

use super::LoweringContext;
use super::static_response::{
    CellProgram, RealizationChoice, Resampling, assemble, declared_uncertainty,
    inference_selection, record_estimator, retain_or_defer, retained_static, slot, union,
};
use crate::accepted::GraphRef;
use crate::analysis::execute::{
    ANOMALY_DIRICHLET_BACKEND, ATTRIBUTE_DIRICHLET_BACKEND, CHANGE_DIRICHLET_BACKEND,
    COUNTERFACTUAL_DIRICHLET_BACKEND, RouteInput, StaticMediationSource, attribute_posterior_draws,
    attribute_posterior_supported, is_mechanism_change_query,
};
use crate::error::CausalError;
use crate::planner::lowered::{
    ClaimDemand, FunctionalKind, LoweredProgram, ProblemTarget, UncertaintyReading,
};
use crate::planner::statistical::{
    ModelRole, ModelSlot, PosteriorAlgorithm, PosteriorPlan, Realization,
};
use crate::{EstimatorId, InferenceMode};

/// Why a mediation route quotes no adjustment-design width.
const MEDIATION_WIDTH: &str = "linear mediation fits one regression per mediator and one \
                               for the outcome, not one quoted adjustment design";
/// Why a structural-model route quotes no adjustment-design width.
const MECHANISM_WIDTH: &str = "structural mechanisms are fitted node by node from a candidate \
                               registry, not on one quoted adjustment design";
/// Candidate set the attribution and change routes fit, chosen per node by validation score.
const STANDARD_REGISTRY: &str = "gcm.registry.standard.best_score";
/// Candidate set the counterfactual route fits: the standard families beside the
/// heterogeneity-capable ones, chosen per node by validation score.
const HETEROGENEITY_REGISTRY: &str = "gcm.registry.heterogeneity.best_score";
/// Prior of the Bayesian structural-model procedures: one shared Dirichlet(1, …, 1)
/// weight vector over the observed rows per draw (a Bayesian bootstrap).
const DIRICHLET_ROW_PRIOR: &str = "dirichlet_row_weights(1)";
/// Backend of the posterior probability of a mechanism change: the Gaussian likelihood-ratio
/// statistic of the residuals, deflated for serial dependence, as a unit-information Bayes factor.
const MECHANISM_CHANGE_POSTERIOR_BACKEND: &str = "gcm.mechanism_change.bic_posterior";
/// Prior of that posterior: the probability of a change the query declares.
const CHANGE_INDICATOR_PRIOR: &str = "declared_change_indicator_prior";
/// Score of mechanism-change detection.
const MECHANISM_CHANGE_SCORE: &str = "gcm.mechanism_change.likelihood_ratio";

/// Lower one cell of this family.
pub(super) fn lower(cx: &LoweringContext<'_>) -> Result<LoweredProgram, CausalError> {
    match cx.input {
        Some(RouteInput::StaticMediationDag { data, source, .. }) => {
            lower_mediation(cx, data, source)
        }
        Some(RouteInput::GcmDag { graph, .. }) => {
            lower_structural(cx, static_mechanisms(graph, registry(&cx.study.query)))
        }
        Some(
            RouteInput::GcmAttributeDag { graph, .. } | RouteInput::GcmSimulateDag { graph, .. },
        ) => {
            let family = super::discovery::mechanism_label(cx.study);
            lower_structural(cx, static_mechanisms(graph, &family))
        }
        Some(RouteInput::GcmTemporal { .. }) => {
            // The route classifies as this cell only on a supplied temporal DAG.
            let graph = cx
                .study
                .graph
                .as_temporal_dag()
                .ok_or_else(|| super::not_lowered_by("structural", cx))?;
            lower_structural(cx, lagged_mechanisms(graph, registry(&cx.study.query)))
        }
        Some(RouteInput::GcmClass { .. } | RouteInput::GcmTemporalClass { .. }) => {
            lower_structural(
                cx,
                class_mechanisms(cx.study.graph.graph_ref(), registry(&cx.study.query)),
            )
        }
        _ => Err(super::not_lowered_by("structural", cx)),
    }
}

/// Natural-effect mediation on a supplied DAG, from a mediation or a nested
/// counterfactual query.
fn lower_mediation(
    cx: &LoweringContext<'_>,
    data: &TabularData,
    source: StaticMediationSource<'_>,
) -> Result<LoweredProgram, CausalError> {
    let study = cx.study;
    let query = match source {
        StaticMediationSource::Mediation(query) => query.clone(),
        StaticMediationSource::Nested(query) => query.as_mediation_query(),
    };
    let identification = retain_or_defer(cx)?;
    let cache = retained_static(&identification);
    let assumptions = cache
        .as_ref()
        .map_or_else(AssumptionSet::new, |cache| cache.identification.required_assumptions.clone());
    // A mediation the theorem target cannot state (for example arms that are not
    // portable world actions) lowers to its typed path-specific functional.
    let target = theorem_mediation_target(
        &query,
        data.schema(),
        &assumptions,
        inference_selection(&study.settings.inference),
        None,
    )
    .map_or_else(
        |_| super::query_functional(study, FunctionalKind::PathSpecific, Some(query.outcome)),
        ProblemTarget::Target,
    );
    let adjustment: &[VariableId] = match cache.as_ref() {
        Some(cache) => &cache.estimand.adjustment_set,
        None => &[],
    };
    let family = record_estimator(cx).unwrap_or(EstimatorId::StaticMediationLinear).kernel_label();
    let treatment = [query.treatment];
    let mediator_inputs = union(&treatment, adjustment);
    let mut models: Vec<ModelSlot> = query
        .mediators
        .iter()
        .map(|&mediator| slot(ModelRole::Mediator, family, &mediator_inputs, Some(mediator)))
        .collect();
    let outcome_inputs = union(&union(&treatment, &query.mediators), adjustment);
    models.push(slot(ModelRole::Outcome, family, &outcome_inputs, Some(query.outcome)));
    assemble(
        cx,
        CellProgram {
            target,
            identification,
            realization: RealizationChoice::Declared,
            models,
            folds: None,
            resampling: match study.settings.inference {
                // The posterior carries the uncertainty; no bootstrap is drawn.
                InferenceMode::Bayesian(_) => Resampling::Off,
                InferenceMode::Frequentist => Resampling::Declared,
            },
            intervenes: true,
            width: MEDIATION_WIDTH,
            claim: ClaimDemand {
                uncertainty: declared_uncertainty(&study.settings.inference),
                kind: Some(ClaimKind::Point),
            },
        },
    )
}

/// A counterfactual, attribution or change query on a fitted structural model.
fn lower_structural(
    cx: &LoweringContext<'_>,
    models: Vec<ModelSlot>,
) -> Result<LoweredProgram, CausalError> {
    let study = cx.study;
    let kind = match &study.query {
        CausalQuery::Counterfactual(_) => FunctionalKind::Counterfactual,
        CausalQuery::AnomalyAttribution(_) => FunctionalKind::AnomalyAttribution,
        CausalQuery::ChangeAttribution(_) => FunctionalKind::ChangeAttribution,
        CausalQuery::MechanismChange(_) => FunctionalKind::MechanismChange,
        CausalQuery::UnitChange(_) => FunctionalKind::UnitChange,
        CausalQuery::Attribute(_) => FunctionalKind::Attribution,
        CausalQuery::Simulate(_) => FunctionalKind::Simulation,
        _ => return Err(super::not_lowered_by("structural", cx)),
    };
    let (_, outcome) = crate::analysis::execute::gcm_query_vars(&study.query)?;
    let identification = retain_or_defer(cx)?;
    let backend = match kind {
        FunctionalKind::Counterfactual => Some(COUNTERFACTUAL_DIRICHLET_BACKEND),
        FunctionalKind::AnomalyAttribution => Some(ANOMALY_DIRICHLET_BACKEND),
        FunctionalKind::ChangeAttribution => Some(CHANGE_DIRICHLET_BACKEND),
        // The fitted-model attribution has a posterior over the mechanisms for intrinsic
        // influence, distribution change and root causes; its other targets are point answers.
        FunctionalKind::Attribution | FunctionalKind::Simulation
            if attribute_posterior_supported(&study.query) =>
        {
            Some(ATTRIBUTE_DIRICHLET_BACKEND)
        }
        _ => None,
    };
    let (realization, posterior, uncertainty) = match (kind, backend, &study.settings.inference) {
        (_, Some(backend), InferenceMode::Bayesian(config)) => {
            let draws = if matches!(kind, FunctionalKind::Attribution | FunctionalKind::Simulation)
            {
                attribute_posterior_draws(&study.query, config)
            } else {
                config.n_draws
            };
            let (realization, posterior) = dirichlet_row_weights(backend, draws)?;
            (realization, Some(posterior), UncertaintyReading::Posterior)
        }
        // Under Bayesian inference a detection reads as the posterior probability of a change
        // under the prior the query declares over the change indicator.
        (
            FunctionalKind::MechanismChange | FunctionalKind::Attribution,
            _,
            InferenceMode::Bayesian(_),
        ) if is_mechanism_change_query(&study.query) => (
            Realization::Bayesian(OrdinaryBayesianLikelihood::new(
                LikelihoodModel::new(MECHANISM_CHANGE_POSTERIOR_BACKEND)
                    .map_err(declaration_error)?,
                Prior::new(CHANGE_INDICATOR_PRIOR).map_err(declaration_error)?,
            )),
            None,
            UncertaintyReading::Posterior,
        ),
        // Detection is a likelihood-ratio test with a sampling law, whatever the
        // study's inference mode.
        (FunctionalKind::MechanismChange, _, _) => (
            Realization::Frequentist(ScoreFrequentist::new(
                ScoreModel::new(MECHANISM_CHANGE_SCORE).map_err(declaration_error)?,
            )),
            None,
            UncertaintyReading::Sampling,
        ),
        // Unit effects, anomaly scores and change shares are computed under the fitted
        // mechanisms and publish no sampling interval.
        _ => (
            Realization::ExactPoint {
                evaluator: Arc::from(record_estimator(cx).unwrap_or(EstimatorId::GcmFit).as_str()),
            },
            None,
            UncertaintyReading::None,
        ),
    };
    assemble(
        cx,
        CellProgram {
            target: super::query_functional(study, kind, Some(outcome)),
            identification,
            realization: RealizationChoice::Override { realization, posterior },
            models,
            folds: None,
            resampling: Resampling::Off,
            intervenes: matches!(kind, FunctionalKind::Counterfactual | FunctionalKind::Simulation),
            width: MECHANISM_WIDTH,
            claim: ClaimDemand { uncertainty, kind: Some(ClaimKind::Point) },
        },
    )
}

/// The candidate registry the route for `query` fits.
fn registry(query: &CausalQuery) -> &'static str {
    if matches!(query, CausalQuery::Counterfactual(_)) {
        HETEROGENEITY_REGISTRY
    } else {
        STANDARD_REGISTRY
    }
}

/// One mechanism per node of a static DAG, reading the node's parents.
fn static_mechanisms(graph: &Dag, family: &str) -> Vec<ModelSlot> {
    let nodes = graph.nodes();
    graph
        .node_ids()
        .zip(nodes)
        .map(|(id, node)| {
            let parents = parent_variables(nodes, graph.parents(id));
            slot(ModelRole::Mechanism, family, &parents, Some(node.variable()))
        })
        .collect()
}

/// One mechanism per contemporaneous node of a temporal DAG, reading the variables of
/// its parents at every lag. The fit runs on the lag-aligned unfolding of this graph.
fn lagged_mechanisms(graph: &TemporalDag, family: &str) -> Vec<ModelSlot> {
    let nodes = graph.nodes();
    let ids = (0..nodes.len()).map(DenseNodeId::from_index);
    ids.zip(nodes)
        .filter(|(_, node)| node.lag().is_some_and(Lag::is_contemporaneous))
        .map(|(id, node)| {
            let mut parents = parent_variables(nodes, graph.parents(id));
            parents.sort_unstable();
            parents.dedup();
            slot(ModelRole::Mechanism, family, &parents, Some(node.variable()))
        })
        .collect()
}

/// One mechanism per variable of a structure class, reading every variable that may be one of
/// its parents in some member: its parents in a mixed graph, its neighbors in a CPDAG or a PAG.
/// The fit runs once per member of the class, on that member's parents.
fn class_mechanisms(graph: GraphRef<'_>, family: &str) -> Vec<ModelSlot> {
    let ids = |count: usize| (0..count).map(DenseNodeId::from_index);
    let from_edges = |count: usize, edges: &[MarkedEdge]| {
        let mut adjacent = vec![Vec::new(); count];
        for edge in edges {
            adjacent[edge.a.as_usize()].push(edge.b);
            adjacent[edge.b.as_usize()].push(edge.a);
        }
        adjacent
    };
    let (nodes, adjacent): (&[NodeRef], Vec<Vec<DenseNodeId>>) = match graph {
        GraphRef::Admg(g) => {
            (g.nodes(), ids(g.node_count()).map(|id| g.parents(id).to_vec()).collect())
        }
        GraphRef::TemporalAdmg(g) => {
            (g.nodes(), ids(g.node_count()).map(|id| g.parents(id).to_vec()).collect())
        }
        GraphRef::Cpdag(g) => (g.nodes(), ids(g.node_count()).map(|id| g.adjacent(id)).collect()),
        GraphRef::Pag(g) => (
            g.nodes(),
            ids(g.node_count())
                .map(|id| g.neighbors(id).map(|(other, _, _)| other).collect())
                .collect(),
        ),
        GraphRef::TemporalCpdag(g) => (g.nodes(), from_edges(g.node_count(), &g.edges())),
        GraphRef::TemporalPag(g) => (g.nodes(), from_edges(g.node_count(), &g.edges())),
        _ => return Vec::new(),
    };
    let mut inputs: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    for (index, node) in nodes.iter().enumerate() {
        let entry = inputs.entry(node.variable().raw()).or_default();
        for other in &adjacent[index] {
            if let Some(neighbor) = nodes.get(other.as_usize()) {
                entry.insert(neighbor.variable().raw());
            }
        }
    }
    inputs
        .into_iter()
        .map(|(variable, adjacent)| {
            let parents: Vec<VariableId> = adjacent.into_iter().map(VariableId::from_raw).collect();
            slot(ModelRole::Mechanism, family, &parents, Some(VariableId::from_raw(variable)))
        })
        .collect()
}

fn parent_variables(nodes: &[NodeRef], parents: &[DenseNodeId]) -> Vec<VariableId> {
    parents
        .iter()
        .filter_map(|parent| nodes.get(parent.as_usize()).copied().map(NodeRef::variable))
        .collect()
}

/// The Bayesian bootstrap the structural-model procedures draw: each draw refits the
/// mechanisms under one shared Dirichlet(1, …, 1) row-weight vector, which is the
/// conjugate posterior of the empirical row law.
fn dirichlet_row_weights(
    backend: &str,
    draws: usize,
) -> Result<(Realization, PosteriorPlan), CausalError> {
    let prior = Prior::new(DIRICHLET_ROW_PRIOR).map_err(declaration_error)?;
    let likelihood = LikelihoodModel::new(backend).map_err(declaration_error)?;
    Ok((
        Realization::Bayesian(OrdinaryBayesianLikelihood::new(likelihood, prior.clone())),
        PosteriorPlan { algorithm: PosteriorAlgorithm::BayesianBootstrap, draws, prior },
    ))
}

fn declaration_error(error: antecedent_core::DeclarationError) -> CausalError {
    CausalError::Compile { message: error.to_string() }
}

/// The natural-effect scientific target of a mediation query.
///
/// The natural-effect and linear temporal theorems carry their own premises. This
/// target is retained beside their validated proofs, never accepted by the generic
/// joint-world support validator. Temporal frames describe the observed lag-window law
/// already averaged by the estimator; they do not introduce independent initial-state
/// draws.
///
/// `temporal` is `(horizon, history)` for a temporal mediation, `None` for a static one.
///
/// # Errors
///
/// The query is invalid, its outcome is not in `schema`, or a target component is
/// refused.
pub(crate) fn theorem_mediation_target(
    query: &MediationQuery,
    schema: &antecedent_core::CausalSchema,
    assumptions: &AssumptionSet,
    inference: InferenceSelection,
    temporal: Option<(u32, u32)>,
) -> Result<ScientificTarget, CausalError> {
    query.validate()?;
    let component = match query.contrast {
        MediationContrast::Total => MediationComponent::Total,
        MediationContrast::Direct => MediationComponent::Direct,
        MediationContrast::NaturalDirect => MediationComponent::NaturalDirect,
        MediationContrast::Mediated => MediationComponent::Mediated,
        MediationContrast::NaturalIndirect => MediationComponent::NaturalIndirect,
    };
    let (graph, unit, time, schedule) = match temporal {
        None => (GraphFamily::Dag, "row", TimeFrame::static_decision(), None),
        Some((horizon, history)) => (
            GraphFamily::TemporalDag,
            "lag_window",
            TimeFrame::temporal(
                horizon,
                HistoryWindow::max_lag(history),
                InitialLaw::contemporaneous_observed(),
            )
            .map_err(mediation_target_error)?,
            // TemporalMediationIdentifier sets T at -1 and Y at h-1 (estimator lag h).
            Some(TemporalPolicy::pulse(-1)),
        ),
    };
    let binding = WorldBinding::new(
        query.target_population.clone(),
        ObservationUnit::new(unit).map_err(mediation_target_error)?,
        OutcomeQuantity::mean(
            query.outcome,
            QuantityUnits::new(schema.get(query.outcome)?.unit.as_deref().unwrap_or("unspecified"))
                .map_err(mediation_target_error)?,
        )
        .map_err(mediation_target_error)?,
        Conditioning::unconditional(),
    )
    .map_err(mediation_target_error)?;
    let arms = MediationArms::new(
        query.treatment,
        query.mediators.iter().copied(),
        query.control.clone(),
        query.active.clone(),
        component,
    )
    .map_err(mediation_target_error)?;
    let premises = if component == MediationComponent::Total {
        Vec::new()
    } else {
        vec![
            CrossWorldPremise::Composition,
            CrossWorldPremise::CrossWorldIndependence,
            CrossWorldPremise::PathSpecificNested,
        ]
    };
    let mediation = MediationTarget::new(binding, time, schedule, arms, premises)
        .map_err(mediation_target_error)?;
    Ok(ScientificTarget::new(
        TargetForm::Mediation(mediation),
        ModelAssumptions::new(graph, assumptions.clone()),
        inference,
    ))
}

/// The refusal wording the mediation executors have always reported.
#[allow(clippy::needless_pass_by_value, reason = "Result::map_err consumes its error")]
fn mediation_target_error(error: antecedent_core::ScientificTargetError) -> CausalError {
    CausalError::Compile { message: format!("mediation scientific target: {error}") }
}

// What each capability unit this family lowers states: its claim is composed from this
// statement (ADR 0034).

crate::support::statement! {
    operation: crate::support::units_generated::ATTRIBUTION_MECHANISM_CHANGE_DETECTION,
    estimand: "the indicator that the target mechanism differs between the two populations",
    applies: "Two row ranges of one table, each of independent rows.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "The frequentist reading is a two-sample test of the residual law of the target \
        given its parents: a changed flag at the declared level with a raw and a family-adjusted \
        p-value from a permutation or closed-form null; it carries no magnitude and no interval. \
        The Bayesian reading is the posterior probability of a change under the prior over the \
        change indicator the query declares, from conjugate normal-inverse-gamma marginal \
        likelihoods of the pooled and the split residual models. A credible set over {no change, \
        change} is the more probable value alone once its mass reaches the level, else both \
        values, so it holds at least its stated mass by construction. Not inherited: the \
        alternative's prior on the size of a change is the conjugate default, not a statement \
        about the data; no error rate of the frequentist flag is measured.",
    reference: "assurance/verification/provenance/attribution.mechanism_change_detection.toml",
    guarantee: "qualitative_detection_flag_no_interval_and_posterior_probability_credible_set_at_least_nominal_under_declared_prior",
    graph_class: "A caller-declared or accepted static DAG; on a TemporalDag the test runs on the \
        lag-aligned unfolding with a block-permutation null.",
    question: "Did the mechanism of a variable change between two populations, and how probable \
        is a change under a declared prior?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ATTRIBUTION_UNIT_CHANGE,
    estimand: "the per-unit Shapley contribution of each parent to the outcome's deviation from \
        its reference",
    applies: "The submitted unit rows; parent means of the whole table are the reference point.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "For a mechanism with additive noise abducted per unit, the coalition payoff \
        evaluates the outcome mechanism on factual or parent-mean values with that noise held \
        fixed, and the per-unit Shapley values over the outcome's parents sum to the \
        factual-minus-reference change. For a linear mechanism each parent's value is its slope \
        times the unit's deviation from the parent mean. Not inherited: the route publishes the \
        fitted model's point answer; the component standard error is the permutation-sampling \
        error about that answer, not an interval about a population value.",
    reference: "assurance/verification/provenance/attribution.unit_change.toml",
    guarantee: "per_unit_shapley_contributions_of_parents_point_only_no_interval",
    graph_class: "A caller-declared or accepted static DAG with a fitted additive-noise outcome \
        mechanism.",
    question: "How much of each unit's deviation of the outcome from its reference does each \
        parent account for under the fitted mechanism?",
}

crate::support::statement! {
    operation: crate::support::units_generated::COHORT_DECISION_DECLARED_SHIFT,
    estimand: "The weighted mean of the source model's conditional contrast at the target \
        cohort's rows, labelled with the declared shift.",
    applies: "A source population (the model's) and a different target population (the cohort's), \
        named by the declaration.",
    states: "Point only. The covariate-shift variance of a transported mean, the density-ratio \
        overlap and the invariance premise are not assessed; the support box is the only overlap \
        check.",
    theorem: "Declared covariate shift under a selection diagram in which the selection node \
        enters only the covariates X: the conditional contrast tau(x) = E[Y(1) - Y(0) | X = x] is \
        the same function in the source and target populations (Pearl and Bareinboim 2014, \
        selection diagrams; Stuart et al. 2011, generalizing effects to target populations), so \
        for target rows x_i with weights w_i the target cohort-mean contrast is sum_i w_i \
        tau(x_i), evaluated with the source model. The invariance is a declaration the data \
        cannot verify. Positivity is checked as a necessary condition by requiring each target \
        row to lie in the fitted-row support contract; a box is not a density-ratio overlap, so \
        the result is labelled extrapolative and point-only and is never presented as native \
        target-population data.",
    reference: "assurance/verification/provenance/cohort_decision.declared_shift.toml",
    guarantee: "declared_invariance_cohort_mean_point_only_extrapolative_label",
    graph_class: "A selection diagram declared by the caller: the invariant effect modifiers are \
        exactly the model's features and the selection node enters only them.",
    question: "Can a fitted effect model decide for a cohort drawn from a different population \
        when the conditional contrast is declared invariant across the two populations and every \
        cohort row lies in the fitted support?",
}

crate::support::statement! {
    operation: crate::support::units_generated::COHORT_DECISION_INTERVAL,
    estimand: "The declared cohort's weighted mean of the true linear conditional treatment \
        effect, as a two-sided Student-t interval at the stated level.",
    applies: "The cohort is drawn from the fitted population; a shifted target population is \
        point-only.",
    states: "The interval is always reported for a native fit; its calibration status \
        (calibrated, outside_measured_scope, measured_below_nominal or not_measured) is annotated \
        from the coverage record whose construction equals the reported basis. The native-fit \
        marker (fitting procedure, retained n and p and the producer digest of the coefficient \
        vector and covariance) sits in the export identity and is never trusted: the measured \
        envelope retains the fit rows and the consumer refits and requires the export to \
        reproduce exactly.",
    theorem: "For a linear conditional effect tau(x) = b' phi(x) fitted natively by ordinary \
        least squares of the outcome on the declared basis and its treatment interaction, the \
        cohort-mean target phibar' b of a declared cohort (phibar = sum_i w_i phi(x_i)) has the \
        Student-t interval phibar' b_hat +/- t_(n-p) sqrt(phibar' V phibar), with V the HC3 \
        sandwich covariance of the interaction coefficients and n and p the retained row count \
        and design width. It is reported only as a measured scalar bound to a currently attesting \
        coverage record of exactly this construction: randomized or observed-confounded binary \
        treatment, two to four modifiers, heteroskedastic noise, declared cohorts of 50 to 200 \
        rows of the fitted population, levels 0.90 and 0.95. A caller-built compact export \
        carries coefficients and a covariance nobody here produced and stays point-only with its \
        own refusal; a cohort of a declared shifted population and a portable fitted model stay \
        point-only. A misspecified effect basis and a cohort of high-leverage rows are named \
        boundaries of the measured coverage and are not claims.",
    reference: "assurance/verification/provenance/cohort_decision.interval.toml",
    guarantee: "student_t_hc3_cohort_mean_interval_measured_native_linear_effect_fit_declared_export_point_only",
    graph_class: "As cohort_decision.mean_contrast.",
    question: "Can an interval be reported for the declared-cohort mean of a linear conditional \
        treatment effect, and under which fit does it carry measured coverage?",
}

crate::support::statement! {
    operation: crate::support::units_generated::COHORT_DECISION_MEAN_CONTRAST,
    estimand: "The weighted mean of the conditional treatment contrast over the declared cohort, \
        as a mean_difference coordinate conditioned on the cohort snapshot digest.",
    applies: "The model's own population: the cohort is declared to be drawn from the population \
        the model was fitted for, and every row must lie in the retained support contract. A \
        cohort from another population is the separate declared-shift record.",
    states: "The value is exact given the retained model and cohort. No utility standard error or \
        interval is inherited. The model-based variance of a linear compact model is a separate \
        record (cohort_decision.interval).",
    theorem: "Let tau(x) be the retained model's conditional treatment contrast (a CATE map \
        fitted on rows with support box B) and let a cohort be rows x_1..x_n with finite \
        nonnegative weights w_i summing to one. The cohort-mean contrast is tau_bar = sum_i w_i \
        tau(x_i), issued only when every x_i lies in B (or inside the compact model's declared \
        ranges and outside its refusal mask). By linearity of expectation, for an affine utility \
        u = a tau_bar + b the cohort expectation is a tau_bar + b exactly. Conditional contrasts \
        are differences: they do not determine the two absolute potential-outcome means, the law \
        of the contrast across units, a probability, a quantile or the value of a nonlinear \
        utility, so those requests are refused. The value is a point: no standard error, interval \
        or posterior is inherited from the fit.",
    reference: "assurance/verification/provenance/cohort_decision.mean_contrast.toml",
    guarantee: "weighted_cohort_mean_of_retained_contrast_predictions_affine_expectation_point_only",
    graph_class: "Not applicable beyond the parent analysis: the parent claim's identification \
        (adjustment by the model's features) is retained, not re-derived.",
    question: "What is the weighted mean treatment contrast of a retained fitted effect model \
        over a declared cohort, as one native quantity a decision can use under an affine utility?",
}

crate::support::statement! {
    operation: crate::support::units_generated::COUNTERFACTUAL_ADMG_EXACT_EVALUATION,
    estimand: "Finite-law probability and effect of treatment on the treated under the checked \
        counterfactual derivation.",
    applies: "The retained data and target coordinates specified by the checked request.",
    states: "Current scientific evidence is owed for this exact Rust publisher. The same program \
        also answers counterfactual.admg_identification: P(Y_x = y | X = x') = P(Y_x = y, X = x') \
        / P(X = x'), the outcome distribution over every level of Y, E[Y_x | X = x'] and the \
        contrast E[Y_x | X = x'] - E[Y | X = x']. Named premises: consistency, mechanism \
        invariance across worlds, the semi-Markovian model of the ADMG (exogenous terms shared \
        across worlds and marginalized, not abducted), positivity of P(X = x') and of every \
        conditional the functional evaluates with positive weight. Scope: One population; the \
        observational joint describes it; the conditioning event X = x' selects the treated \
        sub-population whose counterfactual outcome is asked. No transport.",
    theorem: "Finite-law probability and effect of treatment on the treated under the checked \
        counterfactual derivation.",
    reference: "assurance/verification/provenance/counterfactual.admg_exact_evaluation.toml",
    guarantee: "counterfactual_admg_exact_evaluation",
    graph_class: "The checked Rust model, query or source declaration.",
    question: "Finite-law probability and effect of treatment on the treated under the checked \
        counterfactual derivation.",
}

crate::support::statement! {
    operation: crate::support::units_generated::COUNTERFACTUAL_DAG_EDGE_EFFECT,
    estimand: "DAG edge contrast under a single fitted and coupled abduction-action-prediction \
        calculation.",
    applies: "The retained data and target coordinates specified by the checked request.",
    states: "Current scientific evidence is owed for this exact Rust publisher. The same program \
        also answers counterfactual.path_specific_edge: E[Y_1] - E[Y_0]: world 0 is do(X = \
        control) with every edge reading its own world; world 1 is do(X = active) with each edge \
        reading either world 1 (sees the intervened value) or world 0 (sees the baseline value); \
        one shared abduced exogenous term per unit and variable, for the outcome as for every \
        other variable. NDE = edge set {X->Y}; NIE = {X->M, M->Y}. Named premises: consistency by \
        construction, Markovian no latent confounding, invariant mechanisms, correct mechanism \
        specification (none of the last three or consistency is tested from data). Scope: Fixed \
        single population; the shared exogenous term is per unit; no transport.",
    theorem: "DAG edge contrast under a single fitted and coupled abduction-action-prediction \
        calculation.",
    reference: "assurance/verification/provenance/counterfactual.dag_edge_effect.toml",
    guarantee: "counterfactual_dag_edge_effect",
    graph_class: "The checked Rust model, query or source declaration.",
    question: "DAG edge contrast under a single fitted and coupled abduction-action-prediction \
        calculation.",
}

crate::support::statement! {
    operation: crate::support::units_generated::COUNTERFACTUAL_GCM_CONTRAST_SET,
    estimand: "Set of unit-level contrasts over two intervention worlds from one fitted model and \
        shared abduction.",
    applies: "The retained data and target coordinates specified by the checked request.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Set of unit-level contrasts over two intervention worlds from one fitted model and \
        shared abduction.",
    reference: "assurance/verification/provenance/counterfactual.gcm_contrast_set.toml",
    guarantee: "counterfactual_gcm_contrast_set",
    graph_class: "The checked Rust model, query or source declaration.",
    question: "Set of unit-level contrasts over two intervention worlds from one fitted model and \
        shared abduction.",
}

crate::support::statement! {
    operation: crate::support::units_generated::COUNTERFACTUAL_TRANSPORT_SAMPLED,
    estimand: "P*(event | conditioning) of the stored counterfactual transport derivation, as a \
        plug-in estimate with its standard error; or, for an unseen-mass envelope request, a \
        structural range over a finite family of fillings.",
    applies: "One target population and up to 4 source populations as in \
        counterfactual.transport_general; sampled evidence per population and regime. Tables are \
        independent samples unless the declaration says they share units; shared units are \
        modelled only for tables that are the same observations. An undeclared relation is \
        refused.",
    states: "Four claims are kept in separate fields: structural identification (the stored \
        derivation), exact finite-law evaluation (exact on the estimated tables only), point \
        estimate (plug-in or smoothed plug-in), statistical inference (withheld). The \
        delta-method standard error is implemented and not_measured; whole-method coverage across \
        the sample-size grid is measured for the named queries and owned by \
        counterfactual.transport_sampled_interval, which reports the interval only as a measured \
        scalar. Outside that scope, or where a record does not attest, the point estimate ships \
        labelled and the interval refuses.",
    theorem: "Plug-in estimation of an identified functional. The stored identification of \
        counterfactual.transport_general expresses the target probability as a continuous \
        function (sums of products and ratios of conditional probabilities read from the regime \
        laws) of the finite regime laws wherever every conditioning event it divides by has \
        positive mass. This route evaluates that stored function on laws estimated from counts, \
        so the estimate converges to the identified value as every cited table's sample grows \
        when the declared sampling design holds and the identification premises hold; that is an \
        engineering claim checked by finite-SCM simulation, not a theorem of the counterfactual \
        transportability papers, which assume exact distributions. The standard error is the \
        first-order delta method of the multinomial cell proportions of each independent dataset \
        (van der Vaart, Asymptotic Statistics, ch. 3): the variance of the gradient of the whole \
        functional under the table's multinomial covariance, with the gradient taken by a central \
        difference at relative step 1e-5. It is reported only as uncalibrated_standard_error. \
        Unseen cells are refused, smoothed under a declared additive pseudo-count (the posterior \
        mean of a symmetric Dirichlet, labelled smoothed), or reported as a structural envelope \
        over a finite family of fillings of a declared unseen mass; none is zero-filled. A factor \
        that reads fewer coordinates than the table supplying it is evaluated as its \
        mass-weighted average over the unread coordinates. No coverage statement, interval or \
        posterior is derived.",
    reference: "assurance/verification/provenance/counterfactual.transport_sampled.toml",
    guarantee: "plug_in_point_estimate_standard_error_uncalibrated_interval_not_supported",
    graph_class: "Static finite-discrete acyclic semi-Markovian ADMG over at most 8 observed \
        variables with at most 4 declared levels each; the selection diagram and bounds of \
        counterfactual.transport_general. Continuous, cyclic, temporal and selected-sample \
        designs are separate rows.",
    question: "What is the estimated value of a nested or conditional counterfactual probability \
        in a target population when the observational and interventional laws of the target and \
        of the sources are known only through sampled counts, and what does the sample support \
        about it?",
}

crate::support::statement! {
    operation: crate::support::units_generated::COUNTERFACTUAL_TRANSPORT_SAMPLED_INTERVAL,
    estimand: "P*(event | conditioning) of the stored counterfactual transport derivation, as a \
        95% interval around the plug-in estimate.",
    applies: "As counterfactual.transport_sampled.",
    states: "Calibrated only through a currently attesting coverage record whose construction \
        equals the reported basis; the three measured queries are the named records below. Any \
        other query, sample size, unseen-cell rule, smoothing or sampling design resolves to no \
        record, and the interval is reported annotated as not calibrated.",
    theorem: "Delta-method Wald interval of the plug-in sampled counterfactual transport \
        estimate, estimate +/- z * se clamped to [0, 1], reported only as a measured scalar bound \
        to a currently attesting coverage record of exactly this construction: the stored query, \
        independent units, refused unseen cells, unsmoothed tables, equal table totals of 250 to \
        4000 units, conditioning mass at least 0.02 and level 0.95. The original estimate and \
        artifact still carry no interval; the interval is a separate measured envelope that a \
        fresh consumer re-derives by replaying the artifact. A request outside that scope, or \
        whose record no longer attests, still reports the interval, annotated \
        outside_measured_scope, measured_below_nominal or not_measured instead of calibrated; a \
        design whose variance the delta method does not give (a stratified table, tables sharing \
        one dataset) is refused as route_not_supported.",
    reference: "assurance/verification/provenance/counterfactual.transport_sampled_interval.toml",
    guarantee: "delta_wald_interval_measured_named_queries_independent_units_refused_unseen_cells",
    graph_class: "As counterfactual.transport_sampled.",
    question: "Can an interval, posterior or coverage statement be reported for a sampled \
        counterfactual transport estimate?",
}

crate::support::statement! {
    operation: crate::support::units_generated::COUNTERFACTUAL_TRANSPORTED_ADDITIVE,
    estimand: "The target-population path-specific edge-intervention mean contrast for two named \
        edge assignments (natural direct, natural indirect or any assignment), with the source \
        contrast, the per-unit contrast at every target support point and the derivation that \
        separates checked from declared premises.",
    applies: "Named source and target populations over the same variables, with finite-support \
        covariate laws; the structural equations of every mediator and outcome node and the noise \
        laws are shared between them, and each unit carries one exogenous draw into both worlds \
        of the contrast.",
    states: "A point under a fully specified structural fit: no interval, no sampling uncertainty \
        in the supplied fit, and calibration not_measured. Source-fit identification is declared, \
        not verified, and nonparametric identification from data is not claimed. Overlap is \
        exact-point matching on finite support.",
    theorem: "Derived in-repo (module documentation of \
        crates/antecedent-counterfactual/src/transported_path_specific.rs), not inherited. Class: \
        a Markovian static DAG with pre-treatment covariates Z whose finite-support law may \
        differ between source and target, a treatment A that is only set, and mechanism nodes V_i \
        = alpha_i(Z) + sum_p beta_ip(Z) V_p + U_i with alpha and beta affine in Z and mutually \
        independent noises independent of Z. Checked from the supplied objects: no selection node \
        points to a mediator or the outcome (only to a covariate or the treatment), the target \
        support lies inside the source support (exact-point matching on finite support), and the \
        model is well formed and acyclic. Declared by the caller and never checked: additive \
        noise, noise laws shared between the populations and independent of the covariates, the \
        unit-level cross-world coupling (one exogenous draw per unit fed to both worlds), and \
        that the supplied source fit equals the structural equations. Conclusion: the target \
        path-specific contrast is the sum over z of P_T(z) G(z), with G(z) = Y_{g+}(z,u) - \
        Y_{g-}(z,u) the same for every u (the noise cancels because the equations are affine in \
        the endogenous parents) and computed from the source equations alone; it composes the \
        fixed-population edge-intervention contrast with the covariate-selected transport \
        formula. A selection on a mediator or outcome mechanism is outside the class: two models \
        that agree on the whole source population can differ on the target contrast, and when the \
        contrast is sensitive to the selected coefficient the refusal carries an explicit \
        two-model witness (transport_proven_non_transportable), otherwise not_supported without a \
        witness. Departure from the frozen wording: only this narrow class is proved; the general \
        class (nonparametric mechanisms, recanting witnesses, nonlinear additive noise) remains \
        the not_delivered record counterfactual.transported_path_specific. Path-specific effects \
        follow Pearl (2001) and Avin, Shpitser and Pearl (2005); the covariate-selected transport \
        formula follows Bareinboim and Pearl; no theorem number is claimed.",
    reference: "prerequisites counterfactual.path_specific_edge and \
        transport.finite_scenario_envelope; \
        assurance/verification/provenance/counterfactual.transported_additive.toml",
    guarantee: "affine_additive_markovian_class_target_contrast_sum_over_target_covariate_law_declared_noise_premises_point_only",
    graph_class: "Static fully observed Markovian DAG with affine additive-noise mechanisms and \
        selection only on covariates or the treatment; no latent confounding, no selection on a \
        mediator or outcome mechanism, no temporal structure.",
    question: "Can a static path-specific counterfactual contrast (a natural direct or indirect \
        effect, or any edge assignment) be transported to a named target population under a \
        stated affine additive-noise structural class?",
}

crate::support::statement! {
    operation: crate::support::units_generated::CROSS_WORLD_EXECUTION_FINITE_MARKOVIAN_SCM,
    estimand: "Per-unit counterfactual probability, mean contrast, joint event or \
        natural/path-specific contrast, and their mean over units.",
    applies: "One population and one history, those the mechanisms are declared for; another \
        target population or history is refused with its prerequisites.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "In a Markovian SCM over finite variables with independent finite exogenous terms \
        and declared mechanisms, the counterfactual law over worlds given a unit's factual \
        evidence is the push-forward of the exogenous posterior P(u | e) through the intervened \
        equations, every world reading the same posterior state (abduction-action-prediction; \
        Pearl 2009 ch. 7; Balke and Pearl 1994; natural effects as nested counterfactuals, Pearl \
        2001). The posterior is enumerated exactly. Independently drawn world noise gives an \
        interventional, not a counterfactual, joint law and is never paired; pairing is decided \
        only by the joint-law rule. Mechanism adequacy is a premise, not a check.",
    reference: "assurance/verification/provenance/cross_world_execution.finite_markovian_scm.toml",
    guarantee: "exact_enumeration_point_only_conditional_on_declared_model",
    graph_class: "Static Markovian SCM over finite variables (up to 4096 variables and 256 \
        levels, with independent finite exogenous terms); semi-Markovian and nonparametric ADMG \
        requests are refused.",
    question: "What would the same observed unit have had under another action, and what do \
        worlds that share its exogenous history jointly do, in a declared finite Markovian SCM?",
}

crate::support::statement! {
    operation: crate::support::units_generated::CROSS_WORLD_EXECUTION_SAMPLED_AND_INTERVAL_READINGS,
    estimand: "The population mean of the unit counterfactual probabilities (independent sample) \
        or the mean of the realized counterfactual outcomes of the units (fixed units), as a 95% \
        normal-approximation interval, conditional on the declared mechanisms.",
    applies: "As the finite Markovian row.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "Posterior and sampled-abduction readings are undefined by logic: the mechanisms are \
        declared and the exogenous posterior is enumerated exactly, so there is no parameter \
        uncertainty for a posterior to describe and a sampled abduction only adds Monte Carlo \
        error to an exact value. An interval is read only through a declared unit sampling (an \
        independent sample of a population, or fixed units) from the derived whole-path spread, \
        is conditional on the declared mechanisms being the truth, and needs a currently \
        attesting whole-path coverage record; component intervals do not cover the composition. \
        The exact-enumeration point value is supported. The calibration design (whole-path, \
        response-type finite SCMs, nominal 0.95, 2-4 levels, up to 3 variables) is recorded in \
        docs/cross-world-execution.md and not measured.",
    reference: "assurance/verification/provenance/cross_world_execution.sampled_and_interval_readings.toml",
    guarantee: "measured_interval_under_the_declared_model_from_60_units_posterior_and_sampled_abduction_not_supported",
    graph_class: "Finite Markovian SCM.",
    question: "May a cross-world value carry an interval, a posterior or a sampled abduction?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DISCOVERY_SAMPLE_SPLIT_EFFECT,
    estimand: "The linear causal effect of the treatment on the outcome: its structural \
        coefficient per unit, with a 0.95 interval.",
    applies: "One population of exchangeable rows split disjointly by a seeded permutation; \
        weighted, masked, temporal, panel or clustered rows are refused.",
    states: "estimate_effect_on_split returns the classical least-squares interval as a \
        model-conditional computation; it is attested only by measure, which replays the source \
        and resolves the interval to a current attesting non-boundary coverage record of \
        structure discovered_sample_split, estimator sample_split.pc_parcorr.linear_adjustment, \
        level 0.95 and the analysis row count. No known-graph record is inherited. Weak or \
        near-cancelling edges, a misspecified conditional-independence test and the reuse of the \
        discovery rows for the analysis are measured as named boundaries under their own keys and \
        never attest. Recovery of the true graph over the family is a measured table in the \
        documentation, not support.",
    theorem: "Rows are split by a seeded permutation into disjoint discovery and analysis halves. \
        PC with the partial-correlation test runs on the discovery half only; the structure is \
        accepted only when the search finished without conflict and the result is one fully \
        directed graph. The effect is the coefficient of the treatment in the least-squares \
        regression of the outcome on the treatment and the treatment's parents in that graph, on \
        the analysis half, with a Student-t interval. Because the halves share no row, \
        conditional on the accepted graph the analysis half is an independent sample: if the \
        graph is a member of the true Markov equivalence class and the model is linear-Gaussian \
        the parents of the treatment are a valid backdoor set, the coefficient is the structural \
        effect and the interval is exact; if it is not, the interval can miss. Faithfulness and \
        causal sufficiency are not testable from the discovery half, so no per-dataset statement \
        is made: coverage over discovery outcomes is a property of the whole method over a \
        declared family and is supported only from a measured coverage record keyed \
        discovered_sample_split.",
    reference: "assurance/verification/provenance/discovery.sample_split_effect.toml",
    guarantee: "whole_method_coverage_of_the_true_effect_measured_over_a_declared_family_never_a_per_dataset_recovery_statement",
    graph_class: "A static float64 table of five to seven searched variables whose generating DAG \
        is linear-Gaussian, causally sufficient and faithful, with a fully orientable equivalence \
        class.",
    question: "After discovery on one half of a table, what is the linear effect of a treatment \
        on an outcome estimated by adjustment on the disjoint other half, and over which measured \
        family of generating processes does its interval cover the true effect?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DISCOVERY_SAMPLE_SPLIT_PARENT_SET_EFFECT,
    estimand: "The total effect of the treatment on the outcome per unit (linear), or the ratio \
        of the outcome's mean under the intervention that multiplies the treatment by exp(shift) \
        to its mean without it (log-linear), with a 0.95 interval.",
    applies: "One population of exchangeable rows split disjointly by a seeded permutation; \
        weighted, masked, temporal, panel or clustered rows are refused.",
    states: "estimate_parent_set_effect returns the classical least-squares interval, or its \
        exponential image, as a model-conditional computation; it is attested only by measure, \
        which replays the source and resolves the interval to a current attesting non-boundary \
        coverage record of structure discovered_sample_split.treatment_parent_set, the estimator \
        of the declared transformation, a functional naming the variable count, declared degree \
        and topology (a cell is attested only when all three nominal topologies' records attest \
        it), level 0.95 and the analysis row count. The fully directed five-to-seven-variable \
        record is never inherited and none of these records widens it. The reporting share, \
        per-topology coverage, interval width and treatment-parent recovery are printed by the \
        harness and published as a measured table, not as support. Version 2 resolves only \
        functional keys containing discovery_fraction_0_75. Existing version-1 records and their \
        original half-split replay remain historical; they cannot attest version 2. Some \
        version-2 records are collected, but actual scored replicate minima and current \
        attestation remain release obligations. Deliberate whole-procedure stress boundaries \
        support no nominal route.",
    theorem: "The analysis scale is declared first: linear, or log-linear, which requires every \
        searched column to be positive and analyses its natural logarithm. Rows are split by a \
        seeded permutation into a discovery share of 0.75 and disjoint analysis share of 0.25 \
        (version 2; version 1 retains equal halves). PC with the partial-correlation test, a \
        conditioning-set size and a parent limit equal to the declared maximum degree (at most \
        four) runs on the discovery partition only; the class is accepted when the search \
        finished without conflict, no adjacency was removed by the parent limit and every edge \
        incident to the treatment is directed. A directed edge of a completed partially directed \
        graph is directed in every member of the class, so the treatment's parents are the same \
        in every member; if the class contains the true graph and the model is linear Gaussian on \
        the declared scale those parents are a valid backdoor set, the coefficient of the \
        treatment in the least-squares regression of the outcome on the treatment and its parents \
        on the analysis partition is the total effect, and the Student interval is exact \
        conditional on the accepted class. For a log-linear study the reported intervention mean \
        ratio is the exponential of the shift times that coefficient, with the exponential image \
        of its interval. Undirected edges elsewhere are listed and never completed; an undirected \
        edge at the treatment is refused. Faithfulness and causal sufficiency are not testable \
        from the discovery partition, so coverage over discovery outcomes is a property of the \
        whole method over a declared family and is supported only from a measured coverage record \
        keyed discovered_sample_split.treatment_parent_set.",
    reference: "assurance/verification/provenance/discovery.sample_split_parent_set_effect.toml",
    guarantee: "whole_method_coverage_of_the_true_effect_measured_over_a_declared_family_never_a_per_dataset_recovery_statement",
    graph_class: "A static float64 table of ten to twenty searched variables, connected, of \
        maximum degree at most four, whose generating DAG is linear Gaussian (log-normal on the \
        original scale for a log-linear study), causally sufficient and strongly faithful, with \
        every edge incident to the treatment oriented in its equivalence class.",
    question: "After discovery on three quarters of a table of ten to twenty variables, when only \
        the treatment's parent set is unambiguous, what is the total effect (linear study) or \
        intervention mean ratio (log-linear study) of a treatment on an outcome estimated by \
        parent adjustment on the disjoint remaining quarter, with the unrelated undirected edges \
        preserved, and over which measured family of generating processes does its interval cover \
        the truth?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_LATENT_SOFT_INTERVENTION,
    estimand: "Context-conditional joint law of the recorded action as delivered and its baseline \
        comparator.",
    applies: "One declared population, independent randomized recorded-action and baseline arms, \
        conditional execution-version exogeneity.",
    states: "Gaussian mixture at fitted parameters. Optional whole-fit resampling is diagnostic \
        and supplies no confidence interval. Release support awaits independent evidence.",
    theorem: "A baseline-anchored linear Gaussian DAG and conditionally exogenous version \
        assignment define a bounded mixture of sparse intercept shifts. The honest split \
        comparison addresses the specified single-Gaussian null. Target scores are descriptive, \
        and indistinguishable pathways are retained as competing hypotheses. Scope and claims \
        remain conditional on the declared model.",
    reference: "assurance/verification/provenance/estimate.latent_soft_intervention.toml",
    guarantee: "compiled_model_conditional_gaussian_mixture_response",
    graph_class: "Fully observed static continuous DAG with supplied pre-intervention roots and \
        two to six candidate equations.",
    question: "Which declared structural equations may shift under unlabelled executions of a \
        recorded action, and what joint response does the fitted action law predict from \
        pre-intervention context?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_NONLINEAR_MEDIATION,
    estimand: "natural direct, natural indirect and total effects of a binary treatment through a \
        continuous mediator",
    applies: "One row snapshot of a single population; the effects average over the observed \
        covariate distribution and over the fitted Gaussian residual law of the mediator. Overlap \
        requires the cross-world mediator law to lie within the treated arm's observed mediator \
        range.",
    states: "The natural direct, indirect and total effects carry a seeded bootstrap standard \
        error and a percentile bootstrap interval (fixed seed, replicate ids 0 .. replicates; \
        interval status percentile_bootstrap_interval). The interval is reported for every \
        request with replicates and is annotated with a calibration slot per interval \
        (calibrated, outside_measured_scope, measured_below_nominal or not_measured, resolved \
        from its basis); calibration annotates and never withholds it. The interval is the hand \
        percentile of the retained replicate effects, and no coverage record is allocated here.",
    theorem: "Under sequential ignorability, no treatment-induced mediator-outcome confounder and \
        cross-world independence (Pearl 2001; Imai, Keele and Tingley 2010), with theta(a, a') \
        the outcome mean when treatment is a and the mediator law is that under a', the natural \
        direct effect is theta(1,0) - theta(0,0), the natural indirect effect is theta(1,1) - \
        theta(1,0) and the total effect is theta(1,1) - theta(0,0) = NDE + NIE. The mediator is a \
        Gaussian linear model M = alpha A + gamma X + e_M and the outcome a polynomial in M with \
        treatment interaction; theta is integrated over e_M by Gauss-Hermite quadrature, with an \
        n versus 2n node error check. Hand-derived anchor: SCM alpha = gamma = 0.5, sigma2 = \
        0.64, b0 = 1, b1 = 0.8, c1 = 0.6, c2 = 0.4, delta = 0.3, bx = 0.7 with E[X] = 1 gives NDE \
        = b1 + delta gamma E[X] = 0.95, NIE = (c1 + delta) alpha + c2 (alpha^2 + 2 alpha gamma \
        E[X]) = 0.75 and TE = 1.70. An unmeasured confounder, a treatment-induced \
        mediator-outcome confounder, an undeclared cross-world independence, weak overlap or a \
        quadrature disagreement above the tolerance refuses; the interventional \
        (randomized-intervention) estimand is CLOSED. The natural-effect intervals are whole-row \
        percentile bootstrap candidates, with calibration reported independently.",
    reference: "Pearl (2001) natural effects, Imai, Keele and Tingley (2010), Abramowitz and \
        Stegun section 25.4; assurance/verification/provenance/estimate.nonlinear_mediation.toml",
    guarantee: "nonlinear_mediation_natural_effects_percentile_bootstrap_interval_annotated_by_calibration",
    graph_class: "Binary treatment, one continuous mediator and measured covariates under \
        declared sequential ignorability, cross-world independence and no treatment-induced \
        mediator-outcome confounding; these are declared premises recorded as declared, never \
        verified.",
    question: "Can natural direct and indirect effects of a binary treatment through a continuous \
        mediator with a nonlinear outcome be consumed under a checked semantic contract, with the \
        interventional estimand refused?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_NONLINEAR_MEDIATION_BAYESIAN,
    estimand: "posterior mean of the mediator and outcome coefficient vectors",
    applies: "The same one-population row snapshot the frequentist fit uses.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Independent normal priors on the non-intercept columns of the mediator and outcome \
        designs the nonlinear-mediation fit already computed, intercept unpenalized, plug-in \
        residual variance. The published numbers are those posterior means. Draws are not an \
        interval. A wide prior stays at the exact SCM coefficients. A mapped coefficient prior, \
        an external power prior, and a request for a not_measured band refuse. Not calibrated. \
        Not TemporalAdmg.",
    reference: "assurance/verification/provenance/estimate.nonlinear_mediation.bayesian.toml",
    guarantee: "nonlinear_mediation_coefficient_posterior_mean_point_only",
    graph_class: "The same declared mediation premises as the frequentist record. No new graph.",
    question: "Can the posterior mean of the mediator and outcome coefficients be consumed as a \
        point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::FORECAST_EVENT_PROCESS,
    estimand: "Horizon event path law, paired grid summaries, decision and finite modeled value \
        of a binary count observation.",
    applies: "Complete observation windows in a single clock and named stream, with shared \
        exogenous inputs across intervention worlds.",
    states: "Model-conditional predictive paths and Monte Carlo functionals. The count interval \
        owns separate coverage evidence. Forecast scores describe a particular held-out timeline.",
    theorem: "Nonnegative fixed-decay linear Hawkes intensity admits a direct compensator, \
        conditional thinning and a stationary regime under a strict subcritical branching matrix. \
        Under declared exogenous input semantics, an aligned finite path law carries a \
        model-conditional response and action comparison.",
    reference: "assurance/verification/provenance/forecast.event_process.toml",
    guarantee: "conditional_event_predictive_path_and_decision",
    graph_class: "Named timestamped point process composed with an explicit cyclic SDE.",
    question: "How do uncertain arrivals affect paired intervention histories, and what would \
        observing more of the same stream be worth?",
}

crate::support::statement! {
    operation: crate::support::units_generated::FORECAST_HAWKES_EXCITATION,
    estimand: "Horizon and lifetime direct offspring and descendants of one event; the immigrant \
        diagnostic reading of one edge; the in-window offspring of two release times under an \
        agreed reading.",
    applies: "The conditional intensity of one stream: a declared kernel, or the kernels fitted \
        to one complete observation window.",
    states: "Functionals of the conditional intensity and a declared-tolerance diagnostic. No \
        interval, posterior, calibration or causal claim; agreement is not identification.",
    theorem: "For an exponential kernel the expected direct children of one event on [0, H) are \
        alpha (1 - exp(-beta H)); lifetime descendants excluding the initiator are the column of \
        (I - A)^{-1} - I; descendants on [0, H) solve the linear filter ODE of the cluster \
        process (for one type alpha / (1 - alpha) (1 - exp(-beta (1 - alpha) H))). The immigrant \
        challenge fits the constant-baseline model and a model whose immigrant intensity adds a \
        declared nonnegative feature, and agrees only when the two horizon direct masses differ \
        by at most a declared tolerance and neither fit is weakly identified or on its cap; \
        agreement is a robustness check of two conditional intensities, not identification. A \
        release at time t is scored by the offspring of one added event over the remaining \
        horizon of the window.",
    reference: "assurance/verification/provenance/forecast.hawkes_excitation.toml",
    guarantee: "closed_form_offspring_functionals_and_declared_tolerance_immigrant_diagnostic",
    graph_class: "None: a named catalog or finite-rank marked Hawkes kernel; the program reads no \
        graph.",
    question: "How many direct and all-generation offspring does one event of a fitted or \
        declared Hawkes kernel have on a horizon and over its lifetime, does that direct mass \
        survive a declared immigrant trend, and which of two release times puts more offspring in \
        a publisher's window?",
}

crate::support::statement! {
    operation: crate::support::units_generated::FORECAST_HAWKES_PARAMETER_BRIDGE,
    estimand: "The bridged direct-offspring (or total-offspring) mean of one added event under \
        each member of the declared structure with its envelope and mixture, the mixture \
        intervened continuation of one release action, the lag-count query of an excluded shock, \
        and the value of observing the stream for the release under each member kernel and their \
        mixture.",
    applies: "The observed stream the kernel was fitted on; the response regime the bridge names \
        differs from the observational one.",
    states: "A point bridged mean conditional on the bridge's structural premise and the declared \
        structure it cites; the envelope is the range over identified members and the mixture is \
        conditional on them, neither is an interval; model-conditional intervened paths. No \
        interval, posterior or calibration is computed or claimed.",
    theorem: "The bridge maps the agreed horizon direct mass by its declared identity or affine \
        map, so the bridged mean is intercept + slope x the direct mass; under an identity map \
        the lifetime total offspring, the resolvent column entry [(I - A)^{-1} - I]_ts (direct \
        mass plus feedback descendants), may cross instead, and under an affine map the resolvent \
        value is reported beside the carried direct mass. Each member of the declared structure \
        reads the bridged kernel value where it orients s into t, the bridged zero where the edge \
        is absent or reversed (the complete ID algorithm identifies that effect as zero), and \
        nothing where its identification fails; the reading reports the envelope over identified \
        members, their weight, and for weighted forms the mixture conditional on them. One added \
        event of type s at time r changes the intensity of type t by alpha_ts beta_ts \
        exp(-beta_ts (u - r)) beside the observed history's excitation, so the intervened \
        continuation is the kernel's conditional law given the history and that event, drawn by \
        Ogata thinning; null members draw the same stream without the event, so the mixture law's \
        member difference is structural. The structural reading is premise-conditional: its \
        evidence is the provenance of the search the structure came from, or the declared \
        structure's canonical identity, never a label.",
    reference: "assurance/verification/provenance/forecast.hawkes_parameter_bridge.toml",
    guarantee: "premise_conditional_bridged_direct_mass_and_intervened_continuation",
    graph_class: "A declared structure over the event catalog or prototype names: one DAG, ADMG, \
        temporal DAG or temporal ADMG; a CPDAG, PAG, temporal CPDAG or temporal PAG read through \
        its completions; an explicit candidate set; a DAG or ADMG graph posterior; or a cyclic \
        system whose edges are read as lags.",
    question: "When an immigrant diagnostic agreed, what intervention-response mean does the \
        parameter-intervention bridge carry for one added event under every member of a declared \
        structure (an accepted graph or equivalence class, a candidate set, a graph posterior or \
        a cyclic system), what continuations does one release action draw across those members, \
        and what is observing the stream worth for that release per member?",
}

crate::support::statement! {
    operation: crate::support::units_generated::FORECAST_MARKED_EVENT_PROCESS,
    estimand: "The conditional log likelihood, the capped maximum-likelihood coefficients with \
        their diagnostics, and model-conditional path draws.",
    applies: "One complete marked observation window in a single clock and named stream, every \
        arrival identified with a declared prototype.",
    states: "A point likelihood, point coefficients and model-conditional paths. No interval, \
        posterior or calibration is computed or claimed.",
    theorem: "With fixed decays and nonnegative prototype features, the intensity of prototype q \
        is m_q sum_f phi_qf (mu_f + sum_k E_fk z_k(t)), where filter z_k jumps by beta_k v_k(x) \
        at an arrival of mark x and decays at rate beta_k. The intensity is linear in (mu, E), so \
        the conditional log likelihood (log intensities at the arrivals less the integrated \
        ground intensity) is concave in them. The prototype branching matrix B_yx = m_y sum_{f,k} \
        phi_yf E_fk v_k(x) is subcritical when a positive witness w satisfies B w < w. The fit \
        maximizes the likelihood over the half-space where no declared prototype has more than \
        the reproduction cap of lifetime direct children, a convex sufficient condition for \
        spectral radius below one. Draws are Ogata thinning conditional on the arrivals before \
        the draw window.",
    reference: "assurance/verification/provenance/forecast.marked_event_process.toml",
    guarantee: "conditional_marked_likelihood_capped_fit_and_thinned_paths",
    graph_class: "None: a finite-rank marked point process on declared prototypes; the program \
        reads no graph.",
    question: "What is the conditional likelihood of a marked event history under a finite-rank \
        Hawkes kernel on declared mark prototypes, which capped kernel maximizes it, and which \
        paths does a declared kernel draw?",
}

crate::support::statement! {
    operation: crate::support::units_generated::GCM_ATTRIBUTE_MECHANISM_REFIT,
    estimand: "the total and mechanism components of a mean-difference change, the path products, \
        the feature relevance scores and the mean anomaly score of the fitted model",
    applies: "Independent rows of one table (two row ranges for a change target), or one \
        dependent series whose consecutive times are kept inside blocks of length ceil(n^(1/3)).",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "The attribution is a functional of the fitted mechanisms of a declared DAG. Its \
        uncertainty over the mechanisms is read from refits: under a frequentist replicate count \
        every mechanism is refit on a multinomial row resample (circular blocks of consecutive \
        times on a lag-aligned series) and the standard deviation of the recomputed quantity is \
        the standard error of a normal interval; under Bayesian inference every mechanism is \
        refit under Exp(1) weights on the rows (one weight per block of consecutive times on a \
        series; one weight vector per population of a change target) and the recomputed \
        quantities are the posterior draws. A weighted mean under Exp(1) weights on K units has \
        posterior variance s^2 (K - 1) / (K (K + 1)) and normal tails, where the reference \
        posterior of a mean with unknown scale is the mean plus s / sqrt(K) times a Student-t \
        variate on K - 1 degrees of freedom; each draw is therefore referred to that reference by \
        multiplying its deviation from the posterior mean by sqrt((K + 1) / (K - 1)) sqrt(nu / \
        chi2_nu), nu = P (K - 1) for P independently weighted populations, with one chi-square \
        variate per draw so that a total and its components stay additive. Not inherited: the \
        mechanism families are held at the ones selected on the original rows, so selection \
        uncertainty is not in the interval; the data references an attribution reads (feature \
        means, parent means, the anomaly reference) stay at their observed values; \
        misspecification and identification are not addressed.",
    reference: "Rubin (1981) The Bayesian bootstrap; Efron (1979) Bootstrap methods; Kuensch \
        (1989) and Politis and Romano (1992) for block resampling; \
        assurance/verification/provenance/estimate.gcm.fit.bayesian.toml",
    guarantee: "mechanism_refit_interval_of_a_fitted_model_attribution_measured_targets_only_selection_held",
    graph_class: "A caller-declared or accepted static DAG, or a TemporalDag run on its \
        lag-aligned unfolding; no latent confounding between mechanisms.",
    question: "What does a fitted graphical causal model attribute a change, a path effect, a \
        feature shift or an anomaly to, and how uncertain is that answer given the rows the \
        mechanisms were fitted on?",
}

crate::support::statement! {
    operation: crate::support::units_generated::GCM_ATTRIBUTION_INTRINSIC_INFLUENCE,
    estimand: "the Shapley value of each noise term in the variance game v(S) = Var(E[Y | U_S]), \
        the target variance, and the allocation residual",
    applies: "The structural model's own law: noise is drawn from the fitted mechanisms, no rows \
        of the data enter except through the optional mechanism-fit bootstrap.",
    states: "Inference claim none; nothing beyond the estimand and scope is claimed.",
    theorem: "For a structural model with mutually independent exogenous noises U and target Y = \
        f(U), the game v(S) = Var(E[Y | U_S]) satisfies v(empty) = 0 and v(all) = Var(Y), so its \
        Shapley values split Var(Y) exactly (efficiency); for a linear model with independent \
        noise v(S) is the sum over S of squared total path coefficient times noise variance, so \
        each Shapley value is that term. With outer groups of inner draws, the sample variance of \
        the group means has expectation Var(E[Y | U_S]) + E[Var(Y | U_S)]/inner and the mean \
        within-group sample variance has expectation E[Var(Y | U_S)], so their corrected \
        difference is unbiased for v(S). Not inherited: the corrected estimator can be negative, \
        the Shapley values of estimated coalition values satisfy efficiency only up to estimation \
        error, the standard errors are uncalibrated, and independence of the noise terms is a \
        caller declaration rather than a checked property.",
    reference: "Janzing, Bloebaum, Mastakouri, Faller, Minorics and Budhathoki (2024) Quantifying \
        intrinsic causal contributions via structure preserving interventions, AISTATS; \
        assurance/verification/provenance/gcm.attribution.intrinsic_influence.toml",
    guarantee: "variance_shapley_of_noise_terms_unbiased_nested_coalition_values_component_standard_errors_uncalibrated",
    graph_class: "A caller-declared static DAG with fitted mechanisms and mutually independent \
        exogenous noise terms; bidirected edges and latent common causes are refused.",
    question: "How much of a target's variance is each upstream noise term (and the target's own) \
        responsible for, and how well is that split determined by the simulation, the permutation \
        sample and the fitted mechanisms separately?",
}

crate::support::statement! {
    operation: crate::support::units_generated::GCM_MODEL_GRAPH_FALSIFICATION,
    estimand: "the number of local Markov implications rejected at the declared level, and the \
        share of node relabellings with at most that many",
    applies: "All rows of the data, every graph column fully observed and finite; rows are never \
        dropped.",
    states: "Inference claim none; nothing beyond the estimand and scope is claimed.",
    theorem: "For a DAG G, the local Markov property implies that each node is independent of its \
        non-descendants given its parents, so each non-parent non-descendant j of a node i gives \
        the testable statement i independent of j given the parents of i. Two DAGs on the same \
        nodes are Markov equivalent exactly when they share a skeleton and unshielded colliders \
        (Verma and Pearl 1990), so relabellings equivalent to G imply the same independencies and \
        can never have a worse violation count in expectation. The route counts rejected \
        implications at a declared level for G and for node relabellings of G on the same data, \
        and reports the add-one Monte Carlo share of relabellings with at most as many violations \
        (the exact share when every non-identity relabelling is enumerated). Not inherited: the \
        violation count is a sum of dependent, uncorrected tests, the p-value is a comparison \
        statistic with no calibrated error rate, and a graph that is not rejected is not shown \
        correct.",
    reference: "Eulig et al. (2023) Toward falsifying causal graphs using a permutation-based \
        test; Verma and Pearl (1990) Equivalence and synthesis of causal models; \
        assurance/verification/provenance/gcm.model.graph_falsification.toml",
    guarantee: "graph_node_permutation_comparison_of_local_markov_violations_diagnostic_no_error_rate_claim",
    graph_class: "A caller-declared static DAG over the observed columns of the data; causal \
        sufficiency and no selection are assumed.",
    question: "Is a declared causal DAG better than random relabellings of its own nodes at \
        agreeing with the conditional independencies in the data, and can that comparison \
        separate it from them at all?",
}

crate::support::statement! {
    operation: crate::support::units_generated::GCM_MODEL_MECHANISM_SELECTION,
    estimand: "the selected family, the candidate scores and the failed families of every node",
    applies: "All rows of the data under the declared split design.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Each node's candidate families are scored on the same held-out folds (shuffled, \
        time-ordered or clustered splits) and the selection rule picks one; ties keep the listing \
        order; a family that cannot be fit is listed as failed, never dropped. The selection \
        record is part of the compiled program identity. Not inherited: a selected fit is not a \
        causal identification claim, and the route publishes no interval: selection uncertainty \
        reaches a result only through the whole-procedure interval of an intrinsic influence, \
        which re-selects inside every refit.",
    reference: "assurance/verification/provenance/model.registry.toml",
    guarantee: "held_out_score_selection_record_point_only_no_interval",
    graph_class: "The declared DAG of a fitted graphical causal model; one mechanism per node.",
    question: "Which mechanism family was fitted for each node of a graphical causal model, and \
        on what held-out evidence was it chosen?",
}

crate::support::statement! {
    operation: crate::support::units_generated::GCM_ROOT_CAUSE_RANKING,
    estimand: "Root-cause rank of a retained change attribution under the declared ranking rule.",
    applies: "The retained data and target coordinates specified by the checked request.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Root-cause rank of a retained change attribution under the declared ranking rule.",
    reference: "assurance/verification/provenance/gcm.root_cause_ranking.toml",
    guarantee: "gcm_root_cause_ranking",
    graph_class: "The checked Rust model, query or source declaration.",
    question: "Root-cause rank of a retained change attribution under the declared ranking rule.",
}

crate::support::statement! {
    operation: crate::support::units_generated::GCM_SIMULATE_MECHANISM_REFIT,
    estimand: "the policy mean, the baseline mean and their paired difference of the fitted \
        model; the per-step means of a temporal rollout",
    applies: "Independent rows of one table, or one dependent series kept in blocks of \
        consecutive times.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "A simulation draws from the fitted mechanisms under an intervention program (a hard \
        set, a shift, an assignment or a transform compiled as an overlay) and reports the fitted \
        model's value. Its uncertainty over the mechanisms is read from refits exactly as for the \
        attribution record gcm.attribute.mechanism_refit: a row bootstrap (standard error of the \
        paired mean difference, the quantity the point is) or Exp(1) row or block weights whose \
        draws are referred to the Student-t reference of a mean of the weighted units. Every \
        refit simulates on the query's own seed, so the Monte Carlo error of the simulation is an \
        offset common to all refits and is not in the interval: it is negligible only when the \
        simulated draws are many times the fitted rows. Not inherited: selection of the mechanism \
        families, misspecification, identification; the value is the fitted model's, not an \
        identified estimand.",
    reference: "Rubin (1981) The Bayesian bootstrap; Efron (1979) Bootstrap methods; \
        assurance/verification/provenance/estimate.gcm.fit.bayesian.toml; \
        assurance/verification/provenance/model.intervention_programs.toml",
    guarantee: "mechanism_refit_interval_of_a_fitted_model_policy_value_measured_targets_only_simulation_error_excluded",
    graph_class: "A caller-declared or accepted static DAG; a temporal rollout on a TemporalDag \
        steps the fitted dynamics on the lag-aligned unfolding.",
    question: "What does a fitted graphical causal model say an intervention program does to an \
        outcome, and how uncertain is that value given the rows the mechanisms were fitted on?",
}

crate::support::statement! {
    operation: crate::support::units_generated::IDENTIFY_BINARY_NESTED_MARKOV,
    estimand: "Selected original supported do(X2) mean0, mean1 and contrast with pointwise 95% \
        full11D posterior credible endpoints under the exact uniform or Beta(2,2) prior and \
        guarded sampler protocol. Original empirical plug-in, posterior parameters, covariance \
        and diagnostics retain their separate model-conditional standing.",
    applies: "One population and one observational regime; the 16-cell count table is one \
        snapshot. No source/target or experimental regimes in this pilot.",
    states: "Original whole-method measurement5c76724f and immutable main e4 collection remain \
        unchanged. Actual clean main13705704 representative replay is bit-identical under \
        reviewed source equivalence; recovery uses one independently verified native \
        scientific-identity projection. Current attestation and final normal public/source-bound \
        consumer gates apply. Historical source candidate bytes remain not_measured; only named \
        scalar endpoints are supported, not parameters/covariance/draws/diagnostics/simultaneous \
        intervals or arbitrary generating models. Named mean0/mean1/contrast95, n2000..8000 \
        positive integer IID multinomial counts on original selected binary Verma ADMG; original \
        supported generalID/interior point eligibility, default fit; all11 Beta(1,1) OR all11 \
        Beta(2,2),4chains2048warmup4096draws5Mproposals, fixed rank/folded Rhat<=1.01 and \
        bulk/tailESS>=400 all14. Conditional proper posterior and finite chosen validation \
        designs, no universal model guarantee.",
    theorem: "Derived in-repo (crates/antecedent-estimate/src/nested_markov_binary.rs), not \
        inherited. The selected graph is the Verma ADMG X1 -> X2 -> X3 -> X4 with X2 <-> X4 over \
        four binary variables, districts {X1}, {X3}, {X2, X4}. Its nested-Markov likelihood is \
        P(x1,x2,x3,x4) = Pa(x1) C(x3 | x2) Q(x2, x4 | x1, x3) through the district c-factor \
        Mobius parameterization: 11 free parameters (a, c[x2], and the head/tail parameters \
        q2[x1], q4[x3], g[x1][x3] of the {X2, X4} c-factor) against 15 for the saturated model, \
        hence 4 equality constraints (X3 independent of X1 given X2, and the Verma constraint) \
        that hold on every law of the model and are reported as residuals. Normalization of the \
        16 cells is checked numerically, never assumed. A law satisfying the constraints is its \
        own maximum-likelihood fit; otherwise a and c are closed form and the c-factor block is \
        maximized by profiling g inside block coordinate ascent over q2 and q4, bounded by \
        max_iterations. The estimand is E[X4 | do(X2 = 1)] - E[X4 | do(X2 = 0)] from the \
        observational regime alone, P(x4 | do(x2)) = sum_{x3} P(x3 | x2) sum_{x1, x2'} P(x1, x2') \
        P(x4 | x1, x2', x3), evaluated from the model and as the empirical plug-in of the same \
        formula (they agree exactly on a law satisfying the constraints). An ordinary DAG \
        factorization P(x1) P(x2|x1) P(x3|x2) P(x4|x3) is not this likelihood. The pilot executes \
        the existing general-ID checker on its declared graph and X2-to-X4 binary contrast before \
        likelihood fitting; identification standing requires its actual identified estimand. The \
        separately supported finite static response row exercises the same Verma coordinate \
        through public execution and independent SCM truth. The older conditional ADMG row is \
        lineage only. One observational regime is admitted. The point engine itself produces no \
        posterior. A separate full11D original raw-Beta-kernel posterior now binds this same \
        successful supported identification and positive integer table, reports aligned joint \
        draws, covariance and95% credible candidates, and independently replays; its fixed \
        named-prior whole-method measurement and normal named-scalar lifecycle are currently \
        attesting. The separate expected-Fisher/delta method does not supply Bayesian evidence. \
        The eleven-parameter example and regular-interior asymptotic result are verified in the \
        separately owned Fisher provenance. Original candidate calibration stays not_measured; \
        the standard scalar endpoints require current method-specific attestation. Exact measured \
        scalar eligibility and independent source replay are separate from the original candidate \
        calculation; see the scoped inference notes and normal evidence fixtures.",
    reference: "assurance/verification/provenance/identify.binary_nested_markov.toml; \
        assurance/verification/provenance/identify.binary_nested_markov_fisher.toml; \
        assurance/verification/provenance/identify.binary_nested_markov_posterior.toml; \
        docs/nested-markov-bayesian-measurement.md; docs/recalculation-capabilities.md",
    guarantee: "original_native_method_replay_exact_scoped_measured_scalar_authorization",
    graph_class: "Exactly the Verma ADMG X1 -> X2 -> X3 -> X4, X2 <-> X4 over four binary \
        observed variables (at most 6 observed variables admitted by the scope check, only this \
        graph fits); every other ADMG, regime or non-binary domain is outside the pilot and \
        refuses.",
    question: "Can one bounded binary ADMG transport functional be evaluated through a correctly \
        normalized nested-Markov likelihood?",
}

crate::support::statement! {
    operation: crate::support::units_generated::IDENTIFY_BINARY_NESTED_MARKOV_FISHER,
    estimand: "do(X2) mean0,mean1 and mean1-minus-mean0 with full shared covariance.",
    applies: "One population and one observational regime; the 16-cell count table is one \
        snapshot. No source/target or experimental regimes in this pilot.",
    states: "Original whole-method measurement5c76724f and immutable main e4 collection remain \
        unchanged. Actual clean main13705704 representative replay is bit-identical under \
        reviewed source equivalence; recovery uses one independently verified native \
        scientific-identity projection. Current attestation and final normal public/source-bound \
        consumer gates apply. Historical source candidate bytes remain not_measured; only named \
        scalar endpoints are supported, not parameters/covariance/draws/diagnostics/simultaneous \
        intervals or arbitrary generating models. Named mean0/mean1/contrast95, n1000..4000 \
        positive integer IID counts on original selected binary Verma ADMG; original supported \
        ID/default interior fit, full expected-Fisher/delta covariance. 90% remains \
        internal/unsupported publicly; no posterior or simultaneous interval claim.",
    theorem: "Verified Example1.1 and Section5.3/Theorem5.5/Corollary5.6 of Evans-Richardson \
        arXiv1511.06813v2 justify the strictly positive eleven-dimensional model coordinate. \
        Original analytic derivative implementation uses IID multinomial expected information N \
        sum dp dp^T/p and unregularized Cholesky inversion; full covariance delta-propagates to \
        both means and their contrast. Normal interval candidates assume correct model \
        specification and interior regularity. Independent stratified model oracle gives \
        contrast0.2 and variance29/(75N); no finite-sample coverage is inherited. Exact measured \
        scalar eligibility and independent source replay are separate from the original candidate \
        calculation; see the scoped inference notes and normal evidence fixtures.",
    reference: "assurance/verification/provenance/identify.binary_nested_markov_fisher.toml; \
        existing Verma pilot",
    guarantee: "original_native_method_replay_exact_scoped_measured_scalar_authorization",
    graph_class: "Exactly the Verma ADMG X1 -> X2 -> X3 -> X4, X2 <-> X4 over four binary \
        observed variables (at most 6 observed variables admitted by the scope check, only this \
        graph fits); every other ADMG, regime or non-binary domain is outside the pilot and \
        refuses.",
    question: "Can the selected binary nested-Markov model propagate its entire constrained \
        likelihood covariance into both intervention means and their contrast?",
}

crate::support::statement! {
    operation: crate::support::units_generated::IDENTIFY_PAG_DIRECT,
    estimand: "Marginal or conditional interventional distribution of an arbitrary nonempty \
        outcome set for disjoint intervention and conditioning sets.",
    applies: "One declared observational population and the same population when evaluated under \
        hard interventions.",
    states: "The numerical route evaluates a declared exact law. There is no fitted estimator, \
        interval, calibration, or causal discovery claim.",
    theorem: "For a valid oracle PAG over a recursive causal model without selection variables, \
        the 2022 complete IDP and CIDP algorithms identify any marginal or conditional effect \
        computable from a strictly positive observational law. IDP uses possible ancestors, \
        invisible collider connectivity, circle buckets, quotient elimination and the 2019 region \
        decomposition. CIDP iterates the two rule-2 exchanges before applying IDP and \
        normalization.",
    reference: "assurance/verification/provenance/identify.pag_direct.toml",
    guarantee: "complete_marginal_and_conditional_identification_within_declared_oracle_pag_scope",
    graph_class: "Static oracle PAG with invariant endpoint marks for a single Markov-equivalence \
        class without selection variables; latent confounding is allowed.",
    question: "Does a declared oracle PAG identify an interventional distribution, either \
        marginally or conditional on observed values, and what observational functional or \
        obstruction does it imply?",
}

crate::support::statement! {
    operation: crate::support::units_generated::MEASUREMENT_MODEL_CONTRACT,
    estimand: "Not an estimand: the contract supports or refuses a downstream corrected \
        functional.",
    applies: "Each model names its population, regime and arm; error that differs by arm is an \
        explicit declared case; a representation changes version only through an explicit mapping \
        that carries values and not intervention meaning unless declared.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Semantic contract; no identification or coverage claim. Measurement-error models \
        relate an indicator W to a latent X by a stated error structure (Carroll, Ruppert, \
        Stefanski and Crainiceanu 2006, ch. 1-2); a result for X is conditional on that \
        structure, and non-differential error means W is independent of the outcome given X. \
        Nothing here inherits a theorem: it freezes which request may use a model.",
    reference: "docs/measurement-models.md",
    guarantee: "typed_measurement_semantics_only_no_identification_or_coverage",
    graph_class: "Not applicable: the contract binds a measured column to a construct and imposes \
        no graph class; identification of any downstream estimand belongs to the identification \
        layer.",
    question: "Can a measured column be related to the latent scientific quantity it is offered \
        for, bound to a population, regime, arm and representation version, with differential \
        error declared and proxy-as-construct refused?",
}

crate::support::statement! {
    operation: crate::support::units_generated::MECHANISM_COMPOSITION_ACYCLIC_JOINT_MODEL,
    estimand: "Joint law of all variables, interventional mean/covariance (linear-Gaussian) or \
        interventional distribution (finite), and a first-order parameter-covariance variance of \
        a linear contrast of interventional means.",
    applies: "One target population and regime. A mechanism fitted in another population or \
        regime is admitted only through a declared selection diagram with no arrow into its \
        variable or an explicit invariance assumption; otherwise refused.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Pearl (2009) ch. 1 and 7: an acyclic structural model composes mechanisms into one \
        joint law (Markov factorization; truncated factorization under do). Bollen (1989) ch. 2: \
        the implied mean and covariance of a linear structural system are path sums of the \
        structural coefficients. Pearl and Bareinboim (2014): a mechanism of a variable with no \
        selection arrow into it is invariant across the populations of the selection diagram. \
        Composition is exact given the declared mechanisms; nothing is inferred about units, \
        populations, shared causes or dependence. The first-order delta method propagates a \
        declared parameter covariance to a linear contrast of interventional means and omits \
        second-order terms. NOT inherited: any coverage or interval guarantee.",
    reference: "assurance/verification/provenance/mechanism_composition.acyclic_joint_model.toml",
    guarantee: "exact_given_declared_mechanisms_point_only",
    graph_class: "Static acyclic directed graph over named variables; linear-Gaussian \
        additive-noise mechanisms with declared unit-variance Gaussian shared latents and \
        loadings, or finite-discrete conditional tables; one family per composition.",
    question: "Do independently fitted conditional mechanisms establish one coherent acyclic \
        joint law, and what does that law say under intervention, with parameter uncertainty \
        propagated only under a declared dependence?",
}

crate::support::statement! {
    operation: crate::support::units_generated::MODEL_DISCRETIZED_LINEAR_GAUSSIAN_SCM,
    estimand: "The mean contrast of the discretized finite model with the closed-form Gaussian \
        value beside it and the computed mean-error bound.",
    applies: "The composition's own population and regime; the origin and source evidence are \
        inherited and never promoted to a fit.",
    states: "The bound is deterministic (validity probability 1); no interval or coverage is \
        claimed and posterior covariance is not propagated through the grid.",
    theorem: "Each variable's observational marginal N(mu, s^2) is cut into n equal-probability \
        cells with the open outer cells kept; the cell value is the conditional mean mu + s \
        (phi(z_j) - phi(z_{j+1})) so the discretized marginal mean is exact. The child's table at \
        a parent configuration is N(a + sum b x_rep, sigma^2) integrated over its cells by normal \
        cdf differences, giving a finite composition evaluated by exact enumeration and truncated \
        factorization. For the mean of a linear contrast of interventional means the \
        per-mechanism error e_v = max over parent configurations |table mean - Gaussian mean at \
        the parent values| gives err_v <= e_v + sum |b_vp| err_p (intervened err = 0), summed \
        over the arm weights: a computed, rigorous bound on |discretized - closed form|. The \
        bound covers means of linear contrasts only, not variances, probabilities or \
        counterfactual quantities, and declared parameter uncertainty of the source mechanisms is \
        not propagated.",
    reference: "assurance/verification/provenance/model.discretized_linear_gaussian_scm.toml",
    guarantee: "exact_finite_enumeration_of_the_discretized_model_with_a_computed_mean_contrast_error_bound_point_only",
    graph_class: "A Markovian acyclic linear-Gaussian composition over the real line (no latent \
        loadings), 2 to 64 levels per variable and at most 2^20 joint states.",
    question: "Can a composed linear-Gaussian mechanism model be discretized into an exact finite \
        SCM, with a computed bound on the error of a mean contrast, so finite-law routes can \
        consume it?",
}

crate::support::statement! {
    operation: crate::support::units_generated::OBSERVATION_QUERY_CALIBRATED_PROBABILITY,
    estimand: "P(outcome level | evidence) under the generating tables of a count-fitted finite \
        model, as an equal-tailed posterior interval; none for a declared model.",
    applies: "As observation_query.finite_law_conditioning.",
    states: "Calibrated only through a currently attesting coverage record whose construction \
        equals the reported basis. A declared model is exact and has no sampling interval; any \
        other level, prior, draw count, incomplete rows or sample size resolves to no record and \
        refuses.",
    theorem: "A declared model's posterior probability is an exact number with no sampling \
        distribution, so a sampling interval for it is logically closed \
        (observation_query.declared_model_has_no_sampling_interval; \
        observation_query.no_calibrated_probability). A probability computed from conditional \
        tables estimated from counts does have one: with per-parent-configuration counts and an \
        independent Dirichlet posterior over every fitted conditional, the equal-tailed posterior \
        quantiles of P(Y = y | evidence), computed by Monte Carlo over joint table draws with \
        exact enumeration of each draw, are reported only as a measured scalar bound to a \
        currently attesting coverage record of exactly this construction: complete binary rows, a \
        confounded common-cause model with or without a declared measured signal, uniform prior, \
        at least 2000 draws (the supported minimum; the endpoint Monte Carlo error is reported \
        and bounded), levels 0.90 and 0.95. Sparse parent configurations and rare conditioning \
        events are named boundaries. The calibration claim of the posterior probability is this \
        same interval claim.",
    reference: "docs/observation-queries.md",
    guarantee: "declared_model_has_no_sampling_interval_count_fitted_posterior_interval_measured",
    graph_class: "As observation_query.finite_law_conditioning.",
    question: "Can an interval or a calibration claim be reported for a posterior or decision \
        probability computed from an observation-conditioned query, and for which construction is \
        it earned?",
}

crate::support::statement! {
    operation: crate::support::units_generated::OBSERVATION_QUERY_EVIDENCE_REQUIREMENT,
    estimand: "The minimal Bayes factor, or the minimal observation count and the probability it \
        reaches, or the reachable extremum when the level is out of reach.",
    applies: "Whatever population the declared signal rates and prior describe.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Posterior odds are prior odds times the Bayes factor (Kass and Raftery, 1995), so \
        moving a probability from p0 to a level q needs the factor [q/(1-q)]/[p0/(1-p0)]. With n \
        conditionally independent readings of one kind, each of Bayes factor B, the posterior \
        odds are odds0 * B^n and the minimum n is the smallest integer count reaching the level; \
        for a Beta(a, b) predictive probability, n successes give (a + n)/(a + b + n) and n \
        failures give a/(a + b + n) (Gelman et al., ch. 2). A level the readings cannot reach is \
        refused with the supremum (raising) or infimum (lowering) of the reachable values. NOT \
        inherited: any claim about how often a fitted model's posterior crosses the level.",
    reference: "assurance/verification/provenance/observation_query.evidence_requirement.toml",
    guarantee: "exact_minimum_given_the_declared_signal_or_a_refusal_stating_the_reachable_extremum",
    graph_class: "Not applicable: a declared binary hypothesis with a declared signal, or a \
        Beta-Bernoulli predictive probability.",
    question: "How much evidence is needed to move a posterior or decision probability past a \
        declared level, and is that level reachable at all?",
}

crate::support::statement! {
    operation: crate::support::units_generated::OBSERVATION_QUERY_FINITE_LAW_CONDITIONING,
    estimand: "P(outcome | observed values), P(outcome | do(assignment)), their paired \
        comparison, P(outcome, construct | recorded indicator value), and the observed levels of \
        a signal that move an outcome probability across a level.",
    applies: "One target population and regime of the composed model. A measurement model applies \
        only in the population, regime and arm it was established for.",
    states: "Parameter-redraw producers return aligned posterior parameter draws and their \
        uncalibrated spread under declared retained statistics and priors. The spread itself \
        makes no coverage claim; a parameter interval of the draws is reported with its \
        calibration status, calibrated only under a currently attesting measured-coverage record, \
        and the interval of a declared-model value refuses with a scientific refusal because that \
        value has no sampling distribution.",
    theorem: "Pearl (2009) ch. 1 and 3: on an acyclic finite structural model the observational \
        law is the Markov factorization and P(y | s) = P(y, s)/P(s) is a ratio of two finite sums \
        of it, while P(y | do(s)) is the truncated factorization that drops the factor of S; the \
        two agree only when no open path other than S to Y remains, and they differ when a common \
        cause of S and Y is in the model. Conditioning on the recorded value m of an indicator M \
        of a construct C, with M independent of every other variable given C (non-differential \
        error), is P(y | m) = sum_c P(y | c) P(c | m) with P(c | m) proportional to P(m | c) P(c) \
        (Bayes). NOT inherited: any statement about sampling uncertainty, an interval or \
        calibration when the tables were fitted to a sample; the conditional intervention P(y | \
        do(s), z) is a different query and is refused.",
    reference: "assurance/verification/provenance/observation_query.finite_law_conditioning.toml",
    guarantee: "exact_given_declared_model_or_labelled_point_value_of_a_fitted_model_no_interval",
    graph_class: "Static acyclic directed graph over finite-discrete variables compiled from \
        declared conditional tables; one executable joint law per composition, enumerated within \
        the finite-state bound.",
    question: "Given a supported causal model over finite variables, what is the probability of \
        an outcome given an observed signal, how does it differ from the probability under an \
        intervention that sets the signal, and what changes when the signal is a measured value \
        of a latent construct?",
}

crate::support::statement! {
    operation: crate::support::units_generated::OBSERVATION_QUERY_POSTERIOR_UPDATE,
    estimand: "Posterior probabilities of the hypotheses with the evidence and the predictive \
        distribution of the next observation, or the Beta posterior shapes and the predictive \
        success probability.",
    applies: "Whatever population the declared prior and likelihood describe; the route does not \
        reason about populations.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Bayes' rule on a finite hypothesis space with conditionally independent \
        exchangeable observations: P(h | o_1..o_n) is proportional to P(h) prod_i P(o_i | h), the \
        evidence is its normalizer, and the predictive probability of the next observation is \
        sum_h P(h | o) P(o' | h) (Gelman et al., ch. 1). Beta-Bernoulli: a Beta(a, b) prior and s \
        successes and f failures give Beta(a + s, b + f) with predictive success probability (a + \
        s)/(a + b + s + f) (Gelman et al., ch. 2). NOT inherited: any statement about a prior or \
        likelihood fitted to a sample, a posterior interval or calibration.",
    reference: "assurance/verification/provenance/observation_query.posterior_update.toml",
    guarantee: "exact_given_the_declared_prior_and_likelihood_no_interval",
    graph_class: "Not applicable: a declared finite hypothesis space with a likelihood table, or \
        a one-parameter conjugate model.",
    question: "After new evidence, what is the posterior over a declared finite hypothesis space \
        or a declared Beta-Bernoulli model, and what is the probability of the next observation?",
}

crate::support::statement! {
    operation: crate::support::units_generated::RECOVERY_SAMPLED_OBSERVATION,
    estimand: "Recovered target interventional effect do(1)-do(0), with a currently attesting \
        pointwise 95% whole-row BCa interval under the exact independent unweighted \
        observed-provider protocol. The failed percentile prototype is retired; retained source \
        covariance and candidate receipt are not separately calibrated.",
    applies: "One population, one observation-pattern sampling design (iid rows with stable row \
        ids) and a snapshot shared by recovery and effect estimation.",
    states: "Original whole-method measurement5c76724f and immutable main e4 collection remain \
        unchanged. Actual clean main13705704 representative replay is bit-identical under \
        reviewed source equivalence; recovery uses one independently verified native \
        scientific-identity projection. Current attestation and final normal public/source-bound \
        consumer gates apply. Historical source candidate bytes remain not_measured; only named \
        scalar endpoints are supported, not parameters/covariance/draws/diagnostics/simultaneous \
        intervals or arbitrary generating models. Named recovered_effect95,n1000..4000,unweighted \
        IID whole rows under exact original native six-role binary missingness derivation/effect, \
        B2000 BCa, exact compressed all-row delete-one acceleration,strict half-tie z0, zero \
        failed replicates,normalizationtol.1,smallcell5,treatment1/control0. Exact verified \
        source-label identity alias only; scientific graph/effect/row sampling/weights changes \
        refuse or distinct basis. Failed B500 percentile/v2 retired.",
    theorem: "Only the exact recovery functional of the supported binary m-graph is inherited. \
        The composed sampled estimator tabulates whole observed pattern rows, evaluates the \
        original recovery formula without renormalizing its mass, and repeats the entire \
        recovery/effect evaluation for every B2000 whole-row bootstrap draw. BCa uses midrank \
        bias correction, exact multiplicity-weighted all-row delete-one acceleration and resolved \
        adjusted equal-tail probabilities with type7 quantiles. Whole-row covariance is \
        preserved; per-margin variance does not supply an effect interval. Any failed draw, \
        invalid delete-one support, degenerate acceleration or unresolved adjusted tail refuses. \
        The failed B500 percentile estimator and version2 runtime are retired, with original \
        1874/2000 failure evidence archived at623f16dd. No finite-sample or second-order \
        guarantee for this composed ratio functional is inherited. The v3 original source \
        candidate stays not_measured; a distinct normal measured scalar envelope requires the \
        original scientific method basis, current attesting record and independent replay. \
        Current changed-surface attestation is supported by actual main-source bit-identical \
        replay and the independently verified exact functional-identity projection.",
    reference: "prerequisite recovery.binary_observation; \
        assurance/verification/provenance/recovery.sampled_observation.toml",
    guarantee: "original_native_method_replay_exact_scoped_measured_scalar_authorization",
    graph_class: "The binary m-graph class and exact recoverable effect query of the supported \
        binary observation recovery row, with at most 6 binary substantive variables; the \
        recovery derivation is re-checked by the identification engine, and adjacent or \
        non-recoverable m-graphs refuse. Other missingness graphs need separate formulas.",
    question: "What sampling uncertainty surrounds an effect computed from the exact binary \
        observation-recovery formula?",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_JOINT_MECHANISM,
    estimand: "Target active-minus-control mean outcome contrast; output is the baseline, the \
        exact joint assumption range [L, U] over the declared box, the axis tipping points, the \
        tipping frontier over the parent-marginal fraction grid with certified brackets, and the \
        optimization receipt. No sampling interval is produced.",
    applies: "Source population supplies the cited do(Z) joint; the target differs from it only \
        through the declared contamination of the outcome kernel and of the shared parent \
        marginal, each within its own fraction bound (box-independent, no budget coupling). The \
        treatment is set by intervention and is never a perturbed factor.",
    states: "The range is an assumption range over the declared contamination box and is never \
        labelled a confidence interval (a consumer refuses an artifact that relabels it: \
        estimator_inference_mismatch / joint_sensitivity.union_labelled_ci). This range record's \
        results and version-3 artifacts carry a sampling descriptor (status no_interval_method) \
        (method name, coverage target, uncertainty_representation_insufficient / \
        joint_sensitivity.no_interval_method, no interval value), and the artifact consumer \
        refuses an artifact carrying an interval. The separate sensitivity.joint_uncertainty \
        record exposes supported Rust/Python interval routes; its zero-box two-sided and \
        positive-box one-sided-upper measurements are historical and do not attest the current \
        branch.",
    theorem: "Derived in-repo (docs/guides/joint-mechanism-sensitivity.md), not taken from a \
        source. For the registered surrogate formula psi = sum_w P_W(w) [m(w,1) - m(w,0)], m(w,x) \
        = sum_y y P_Y(y | w, x, do(z)), each perturbed factor is box-independently \
        epsilon-contaminated, Q_i = (1 - eps_i) P_i + eps_i R_i with R_i free in its simplex (R_Y \
        free per (w, x) stratum, as in the existing one-factor route). The outcome range y_max - \
        y_min is read from the numeric values of the law's Y axis (the observed outcome levels), \
        not from a declared outcome domain: a replacement kernel can only move mass among those \
        levels. (1) Containment: {Q_i : eps_i <= e_i} equals the set at eps_i = e_i, so the box \
        range is attained at its corner and no continuous eps optimization exists. (2) psi is \
        linear in each R_i given the others, so its extrema over the product of simplices are \
        attained at product-polytope vertices; for fixed Q_W >= 0 the kernel optimum is per \
        stratum, giving the closed form U = (1 - e_W) sum_w P_W(w) D+(w) + e_W max_w D+(w) with \
        D+(w) = (1 - e_Y) Delta(w) + e_Y (y_max - y_min), and L symmetric with D-(w) = (1 - e_Y) \
        Delta(w) - e_Y (y_max - y_min). The range is exact (complete within the declared class) \
        and verified against brute-force vertex enumeration and random interior points; it is an \
        assumption range, not a sharp identification claim beyond the declared contamination \
        class. (3) Nested boxes give nested ranges and U (L) is non-decreasing (non-increasing) \
        in each eps, so for a threshold the tipping set is monotone. The frontier is a family of \
        axis-parallel lines: each holds the parent fraction at a grid value and searches the \
        kernel fraction, along which U (L) is convex (concave) and piecewise linear (a max (min) \
        over w of functions linear in e_Y); each line's first crossing is bracketed by bisection, \
        and each axis reduces to the existing one-factor tipping point. A bracket [lo, hi] is \
        certified against the floating-point evaluation of U (L) by the same closed form (hi \
        reaches the threshold, lo does not), not in exact arithmetic. Conditional on the existing \
        checked z derivation and binding (the formula and its catalog binding are verified by the \
        existing route). Sampling uncertainty is separate from this range record. The \
        conservative composition and one-sided target belong to sensitivity.joint_uncertainty, \
        whose Rust/Python interval route is supported and has two historical measurements; those \
        measurements do not attest the current branch. The composition's interior coverage \
        argument remains paper-inherited. The range is never a confidence interval.",
    reference: "docs/guides/joint-mechanism-sensitivity.md",
    guarantee: "exact_range_complete_within_declared_contamination_class (range only; sampling \
        uncertainty is not offered by this record. A separate supported Rust/Python interval \
        route is registered under sensitivity.joint_uncertainty with two historical coverage \
        measurements that do not attest the current branch; its interior coverage argument is \
        paper-inherited)",
    graph_class: "Single-source selection ADMG whose bounded z-transport derivation is the \
        registered surrogate formula sum_w P(Y | w, X, do(Z)) P(w | do(Z)): one outcome, one \
        binary treatment, one shared parent W, one cited source regime (the class \
        z_transport_mechanism_sensitivity accepts).",
    question: "How far can the registered surrogate z-transport contrast move when the outcome \
        kernel and the shared parent marginal it cites deviate together from their source values, \
        and which joint deviations cross a decision threshold? The answer is an exact assumption \
        range; this record does not offer sampling uncertainty. The separate \
        sensitivity.joint_uncertainty record exposes a supported Rust/Python interval route with \
        two historical coverage measurements; those measurements do not attest the current \
        branch. The version-3 range artifact remains range-only and withholds sampling endpoints.",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_JOINT_UNCERTAINTY,
    estimand: "psi(delta0), the target active-minus-control mean outcome contrast at any fixed \
        true deviation delta0 inside the declared box; the interval [q_{a/2}(L*), q_{1-a/2}(U*)] \
        with a one-sided (at least nominal) coverage target.",
    applies: "As the range record, plus iid row sampling of the cited source do(z) count table; \
        the true deviation delta0 is fixed inside the declared box.",
    states: "Historical measurements at the 5c76724f cut cover two exact designs only: the zero \
        box has a two-sided gated record (the composition is the ordinary percentile bootstrap \
        there), and the positive box has a one_sided record (side upper) for the true upper \
        extremal bound U at the maximizing vertex of the true law \
        (the_calibration_truths_are_the_extremal_vertex_of_the_true_law). Positive-box acceptance \
        uses the one-sided level - 3 MCSE floor and the 1000-replicate precision floor, with no \
        upper band or ceiling (crates/antecedent/tests/common/measurement.rs; checked by \
        scripts/gate_parity_schema.sh and collected by scripts/collect_coverage_records.py). \
        These inherited measurements do not attest the current branch's public tuple wrapper or \
        arbitrary interior two-sided coverage. The public interval returns its existing \
        Rust/Python result, with an additional separately versioned replayable interval artifact; \
        the version 3 range artifact continues to carry a withheld interval descriptor, and its \
        consumer refuses forged interval values.",
    theorem: "Derived in-repo (docs/guides/joint-mechanism-sensitivity.md). One conservative \
        composition over record sensitivity.joint_mechanism: [q_{a/2}(L*_b), q_{1-a/2}(U*_b)] \
        over iid row-bootstrap replicates of the cited count table, each evaluated by the exact \
        joint range. For any fixed true deviation delta0 in the box L*_b <= psi*_b(delta0) <= \
        U*_b, so the interval contains the pointwise percentile interval at delta0, and its \
        asymptotic coverage of psi(delta0) is at least nominal whenever the pointwise percentile \
        bootstrap is consistent (one-sided, conservative target; exactly the percentile bootstrap \
        at the zero box). paper-inherited: that pointwise consistency, and the framing of \
        percentile-bootstrap sensitivity intervals with at-least-nominal coverage (Zhao, Small \
        and Bhattacharya, arXiv 1711.11286, abstract only read) and the failure of bootstrap \
        consistency for non-differentiable maps such as a tied max over w (Fang and Santos, arXiv \
        1404.3763, abstract only read); neither theorem statement was verified. The interval \
        would never be a confidence interval for the sensitivity set. The one-sided target is \
        measured by the coverage harness's one_sided role (CoverageTally::assert_one_sided: a \
        floor at the level with no upper band or ceiling, the record stating its side and target).",
    reference: "docs/guides/joint-mechanism-sensitivity.md",
    guarantee: "conservative_one_sided_coverage_target_paper_inherited",
    graph_class: "As record sensitivity.joint_mechanism: single-source selection ADMG whose \
        bounded z-transport derivation is the registered surrogate formula (one outcome, one \
        binary treatment, one shared parent W, one cited source regime).",
    question: "What sampling uncertainty surrounds the joint deviation range of the registered \
        surrogate z contrast, composed by the conservative endpoint percentile bootstrap whose \
        coverage is measured at its own coordinate?",
}

crate::support::statement! {
    operation: crate::support::units_generated::SEQUENTIAL_EVALUATION_POLICY_EVALUATION,
    estimand: "The expected total utility of a fixed contingent policy over the declared finite \
        horizon, with receipts for every reachable history and decision.",
    applies: "The model's own population, regime and period, bound into every measurement model \
        and into the model identity. A value for another population or period is a transport \
        request and is refused naming the missing selection-diagram and invariance contract.",
    states: "Values are exact given the declared model and the named identification premises, or \
        an importance-weighted point estimate from logged data. The importance-weighting standard \
        error and the rollout error are uncalibrated diagnostics. An exact or rollout value \
        supports no interval, posterior or coverage statement \
        (uncertainty_representation_insufficient); the importance-weighted estimate reports a \
        Wald interval whose calibration annotation is not_measured. Parameter uncertainty of the \
        measurement models is not propagated: the declared parameters are used as exact.",
    theorem: "Sequential g-formula (Robins 1986; Murphy, van der Laan and Robins 2001) on a \
        finite dynamic structural model whose per-action transition and observation laws are \
        interventional laws given the information set. For a fixed policy pi the value is V(pi) = \
        sum over observed histories h reachable under pi of P(h | pi) * realized(h), exact by \
        enumeration, with beliefs updated by Bayes' rule on the declared model (Kaelbling, \
        Littman and Cassandra 1998), delayed outcomes credited when they fall due by the tower \
        property, and a commit action's outstanding outcomes evolved under its own transition. \
        Identification rests on exchangeability (the declared laws are interventional given the \
        information set), consistency (the realized outcome of an action is its declared outcome) \
        and positivity (every action taken with positive probability in a reachable history is \
        supported there), each declared and none testable from the data. From logged trajectories \
        under a known logging policy mu, the ordinary importance-weighted mean of w * G with w \
        the product over policy steps of pi(a|h)/mu(a|h) is unbiased for V(pi) when mu > 0 \
        wherever pi > 0 (Horvitz and Thompson 1952, applied sequentially). Observations enter a \
        belief update only through a typed, bound, non-differential measurement model; each \
        action and observation is recorded once in the evidence ledger. A reweighted static score \
        table, a policy changed from the data under evaluation, a different population or period, \
        a request that extrapolates across an unsupported history, and any interval or posterior \
        are refused.",
    reference: "assurance/verification/provenance/sequential_evaluation.policy_evaluation.toml",
    guarantee: "fixed_policy_value_exact_enumeration_and_importance_weighted_estimate_point_only",
    graph_class: "A finite-horizon dynamic finite structural model with at most 32 latent states, \
        16 actions and 12 decision times; the information set of a decision is the observed \
        history of action and observation pairs.",
    question: "What is the value of a caller-supplied contingent policy over a finite horizon of \
        action, observation, belief update and action, with delayed outcomes, a resource budget, \
        stopping boundaries and a terminal utility, and how does acting now compare with waiting, \
        collecting evidence or choosing differently after an observation?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_ADAPTIVE_TRIAL_SOURCE,
    estimand: "The target-population mean of each compared arm and their contrast, standardized \
        over the target stratum law.",
    applies: "The adaptive trial's population (named) and a different target population with a \
        supplied stratum law; a diagram whose source differs from the trial population is refused.",
    states: "Uncalibrated; no variance is reported. A stopping-rule-induced sample-size selection \
        bias is not corrected.",
    theorem: "With units i in stratum s_i, arm a_i assigned with recorded probability p_i and \
        outcome y_i (the mean of the unit's measurements), the Hajek estimate of the arm mean in \
        stratum s is sum_{i in s, a_i = a} y_i / p_i divided by sum_{i in s, a_i = a} 1 / p_i; \
        the target mean is the stratum average of these under the target stratum law q. This \
        identifies the target arm mean when the outcome mechanism given stratum and arm is \
        invariant between the trial and the target (only the stratum law may shift), every target \
        stratum with mass has an analysed unit under each compared arm, outcomes are \
        ignorable-delay available at the final look, and every analysed unit's assigned arm had \
        probability above the declared floor. The cells supported are exactly those the adaptive \
        contract already supports for adaptively weighted scores; other cells refuse with the \
        contract's own details.",
    reference: "assurance/verification/provenance/transport.adaptive_trial_source.toml",
    guarantee: "recorded_probability_hajek_standardization_to_target_stratum_law_point_only_uncalibrated_no_variance",
    graph_class: "Finite strata with a declared selection diagram marking the stratum law shifted \
        and the outcome mechanism given stratum and arm invariant.",
    question: "What are the arm means of an adaptively assigned trial standardized to a target \
        population's stratum law, using the recorded assignment probabilities, under a declared \
        selection diagram?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_ADMG_CONDITIONAL_BAYESIAN,
    estimand: "conditional transport of the Dirichlet posterior means",
    applies: "The source experiments and target observational joint that record already binds.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Dirichlet posterior means of the supplied finite laws on the existing selection \
        diagram, pushed through the conditional transport identifier. A tiny concentration stays \
        at the enumerated conditional truth. This is not TemporalAdmg support. No interval.",
    reference: "assurance/verification/provenance/transport.admg_conditional.bayesian.toml",
    guarantee: "admg_conditional_dirichlet_mean_point_only",
    graph_class: "The selection diagram of transport.admg_conditional. No TemporalAdmg.",
    question: "Can a Dirichlet posterior mean of the supplied finite laws be pushed through the \
        conditional ADMG identifier?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_AUGMENTED_RESPONSE_GRID,
    estimand: "The transported target-population mean response at each treatment grid point, with \
        the source effective sample size of the correction weights per point and the selection \
        overlap.",
    applies: "Source-trial rows and target (nonparticipant) rows of one table; target outcomes \
        are read only to check that they are finite.",
    states: "Point-only: the route fits no nuisance, chooses no bandwidth and forms no interval; \
        calibration is reported as not_measured.",
    theorem: "With selection odds (1 - s_i) / s_i on the trial rows, the mean at grid point g is \
        (1 / n_target) (sum over target rows of m_g(x_i) + sum over trial rows of (1 - s_i) / s_i \
        * w_g(i) * (y_i - m(x_i, a_i))): the trial-generalization augmented formula of Dahabreh \
        et al. (DR1) with a grid-local source correction. The route evaluates this equation on \
        the supplied values exactly; the composition inherits neither component's double \
        robustness nor an inference theorem.",
    reference: "assurance/verification/provenance/transport.augmented_response_grid.toml",
    guarantee: "exact_evaluation_of_the_supplied_augmented_equation_under_a_certified_transport_formula_point_only",
    graph_class: "A selection diagram whose sID certificate is a direct or standardizing formula; \
        a recursive factorization is refused.",
    question: "Given trial and target rows with supplied selection probabilities, caller-supplied \
        outcome regressions at each treatment grid point and at the observed treatment, and \
        caller-supplied local response weights, what is the transported mean response of the \
        target population at each grid point under a certified direct or standardizing transport \
        formula?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_BRIDGE_DECISION,
    estimand: "Expected utility of each declared action over the transported terminal-outcome \
        law, conditional on the declared premise.",
    applies: "The target population of the bridge and the decision; the source law comes from the \
        population and regime the premise names, and the premise is declared, not estimated.",
    states: "A decision under a declared premise with an uncalibrated spread; no interval, \
        coverage or decision reliability is claimed (calibration is reported as not_measured).",
    theorem: "The source draws are mapped row for row by the declared bridge mapping (an affine \
        map, or the fitted trial-level line with its Student-t coefficient draws), so the \
        transported law is the source table with the bridged column replaced under the same \
        alignment; each action's utility is then averaged over those rows, so a linear utility \
        scores the mean of the mapped draws and a squared utility their second moment. The result \
        is conditional on the declared transport premise, which is retained in the program \
        identity and never estimated here.",
    reference: "assurance/verification/provenance/transport.bridge_decision.toml",
    guarantee: "premise_conditional_decision_on_the_transported_predictive_law_with_independent_replay",
    graph_class: "Not applicable: a declared bridge contract and a declared transport premise, \
        not a graph.",
    question: "Given a surrogate-to-terminal bridge whose transportability premise is declared, \
        what decision does the transported predictive law of the terminal outcome support, and \
        can an independent consumer replay it?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_BRIDGE_DECISION_ASSESSED,
    estimand: "Expected utility of each declared action under the same transported source law as \
        the base decision, with the separate discrepancy screen.",
    applies: "The declared target population and its source regime, with validation trial scopes \
        bound to the bridge contract.",
    states: "The discrepancy screen is a model-conditional diagnostic. Calibration of the \
        decision is reported as not_measured.",
    theorem: "The compiler binds a premise assessment with the same trial mapping and declared \
        transport premise as the base bridge. It uses the base bridge's transported source law \
        for the decision and reports the assessment's target-minus-source discrepancy and \
        equivalence screen alongside it. The screen leaves the decision conditional on the \
        declared premise.",
    reference: "assurance/verification/provenance/transport.bridge_decision.assessed.toml",
    guarantee: "matched_premise_assessment_with_premise_conditional_decision_and_independent_replay",
    graph_class: "Not applicable. The compiler binds a declared bridge contract to an assessment \
        of independent trials.",
    question: "What does the transported source law imply for the decision when assessed against \
        matching independent source and target trials?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_BRIDGE_DECISION_POSTERIOR,
    estimand: "Expected utility and expected regret of each action under the target posterior \
        predictive law with transferred source innovation.",
    applies: "The declared target population, informed by independent target validation trials \
        and the transported source innovation under the stated premises.",
    states: "The posterior predictive spread and the action verdict are conditional on the \
        declared model. Calibration is reported as not_measured.",
    theorem: "The independent target trial line is fitted using a normal residual likelihood and \
        the declared reference-variance prior proportional to inverse residual variance. A draw \
        from its joint coefficient and variance posterior is combined with the transported source \
        innovation under the declared independence premise. Utility and regret are scored over \
        the resulting positively weighted predictive law.",
    reference: "assurance/verification/provenance/transport.bridge_decision.posterior.toml",
    guarantee: "expected_regret_on_the_declared_target_posterior_predictive_law_with_independent_replay",
    graph_class: "Not applicable. The compiler binds a declared bridge contract to an assessment \
        of independent trials.",
    question: "Which action minimizes expected regret when an independent target-trial line \
        posterior is combined with the transported source innovation?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_BRIDGE_DECISION_ROBUST,
    estimand: "Minimum and maximum expected utility over the evaluated discrepancy scenarios for \
        each action, with a maximin action verdict.",
    applies: "The declared target population under the matched assessment, with transported \
        source draws shifted over the assessed discrepancy envelope.",
    states: "The Wald bands supply the range of shifts. The utility envelope has no coverage or \
        reliability claim and calibration is reported as not_measured.",
    theorem: "The decision shifts every row of the transported law across the range from the \
        smallest lower bound to the largest upper bound of the matched assessment. Action \
        utilities are evaluated over the declared shift scenarios, and the decision selects the \
        action with the largest minimum utility. The envelope is conditional on the independent \
        trial model and assessed grid.",
    reference: "assurance/verification/provenance/transport.bridge_decision.robust.toml",
    guarantee: "maximin_utility_over_the_declared_discrepancy_scenarios_with_independent_replay",
    graph_class: "Not applicable. The compiler binds a declared bridge contract to an assessment \
        of independent trials.",
    question: "Which action maximizes worst-case utility across the discrepancy envelope measured \
        by the matched assessment?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_BRIDGE_PREMISE_ASSESSMENT,
    estimand: "The difference between the target and source trial-level terminal-effect lines at \
        each grid point, with its band.",
    applies: "The source scope of the validated surrogate relation and the target scope it is \
        proposed to apply to; the trials of each scope are supplied and independent.",
    states: "Uncalibrated simultaneous bands and a screen; no coverage or equivalence error \
        control is claimed (calibration is reported as not_measured).",
    theorem: "Each scope's trials are fitted by ordinary least squares; at a grid point x the \
        discrepancy is the target line minus the source line, its variance is the sum over scopes \
        of rss / (n - 2) * (1 / n + (x - xbar)^2 / Sxx), and the band is the Gaussian Wald band \
        difference +- z se with z the normal quantile 1 - 0.05 / (2 k) over the k grid points. \
        The equivalence screen passes when every band lies strictly inside the margin. The bands \
        are model-conditional diagnostics under independent Gaussian trial residuals; the screen \
        is not proof of transportability and no error control is claimed.",
    reference: "assurance/verification/provenance/transport.bridge_premise_assessment.toml",
    guarantee: "model_conditional_simultaneous_wald_bands_with_equivalence_screen_and_independent_replay",
    graph_class: "Not applicable: two sets of validation trials and a declared premise.",
    question: "How far do the source and target validation trials' surrogate-to-terminal lines \
        differ over a prespecified surrogate grid, and does the discrepancy stay inside a stated \
        margin?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_COVARIATE_SHIFT_COHORT_EFFECT,
    estimand: "The weighted mean of the conditional treatment contrast over the target cohort, \
        with per-row contrasts and the overlap assessment, under the declared selection premise.",
    applies: "A source population the model was fitted in and a different target population the \
        cohort is drawn from; a cohort declared to be the model's own population is refused as no \
        transport.",
    states: "The value is exact given the retained model, the cohort and the declared premise. It \
        is labelled extrapolative and carries no standard error, interval or law; an interval \
        needs whole-method coverage that includes the transport and support-check steps, which is \
        not measured.",
    theorem: "Let tau(x) be a retained model's conditional treatment contrast with fitted-row \
        support box B, and let a target cohort be rows x_1..x_n with finite nonnegative weights \
        w_i summing to one. If the declared selection diagram has its selection node pointing \
        only into the effect modifiers X, and X is exactly the model's feature set, then tau is \
        the same function of x in the source and the target population (Pearl and Bareinboim \
        2014, selection diagrams; Stuart et al. 2011, generalization conditions), so the target \
        cohort mean is sum_i w_i tau(x_i). Overlap is checked only as the necessary box \
        condition: every row inside B, and no feature range disjoint from B. The premise is a \
        declaration and is never tested; a cohort outside B is refused, never trimmed. The value \
        is a point: no standard error, interval or law is inherited from the source fit.",
    reference: "assurance/verification/provenance/transport.covariate_shift_cohort_effect.toml",
    guarantee: "declared_selection_premise_weighted_cohort_mean_of_retained_contrast_point_only_box_overlap_checked",
    graph_class: "A selection diagram declared by the caller: one selection node whose children \
        are a subset of the effect modifiers, which are exactly the model's features. The \
        structure is checked, the invariance it states is not tested.",
    question: "What is the weighted mean treatment contrast of a retained fitted effect model \
        over a declared target cohort in another population, when the only difference between the \
        populations is declared to enter through the model's effect modifiers?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_CPDAG_COMPLETION,
    estimand: "Per-completion target intervention distribution and the unweighted structural \
        envelope over the identified completions, with identified, unidentified, unevaluated and \
        never-enumerated completion counts kept apart and never renormalized.",
    applies: "One target population and one snapshot; evidence is bound per completion identity \
        (or declared shared by the caller) and the evidence identity of every completion is \
        retained in the receipt. Departure from the frozen wording: only exact supplied laws are \
        evaluated, counted laws are refused at the Python bridge \
        (cpdag_scenarios.exact_laws_only).",
    states: "Point-only per completion and unweighted: no graph probability, no weighted report, \
        no interval and no inferential statement across completions. The spread of the envelope \
        is a structural range, not a confidence interval.",
    theorem: "Finite enumeration of the DAG completions of a supplied CPDAG (every DAG with the \
        CPDAG's skeleton and exactly its v-structures that keeps each directed CPDAG edge and is \
        acyclic), each completion then decided by the already supported classical catalog \
        transport route as one scenario of the existing finite scenario set and evaluated against \
        supplied exact laws. Two DAGs are Markov equivalent exactly when they share skeleton and \
        v-structures (Verma and Pearl 1990), and a CPDAG is the essential graph of such a class \
        (Andersson, Madigan and Perlman 1997); the enumeration relies on that characterization \
        for a valid CPDAG and the invalid-input check refuses an input that is not one. \
        Enumeration does not identify a mixture, assign graph probabilities or transfer evidence \
        by variable name alone: a catalog bound to one completion identity never satisfies \
        another. Completeness holds exactly within the declared bounds (at most 6 nodes and 64 \
        completions) and is never inherited beyond them.",
    reference: "prerequisite transport.finite_scenario_envelope",
    guarantee: "bounded_completion_enumeration_per_completion_decision_structural_envelope_no_graph_probability",
    graph_class: "Supplied CPDAG of fully observed static nodes, of any size the search budget \
        can enumerate (operations, depth, memory, cancellation), each consistent DAG completion \
        retained separately under a canonical BLAKE3 identity over its sorted parent-child edges; \
        selection edges and latent (bidirected) pairs are refused, never projected away. A \
        completion is decided by the classical catalog route with that row's scope inherited \
        unchanged.",
    question: "Does a target effect remain identified and invariant across every DAG completion \
        of a supplied CPDAG when each completion receives evidence bound to its own assumptions?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_EXACT_LAW,
    estimand: "The complete normalized target interventional probability mass.",
    applies: "One named target population, under the bound intervention.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Evaluate the checked classical transport functional on the immutable, normalized \
        exact laws bound to its evidence catalog and requested intervention.",
    reference: "assurance/verification/provenance/transport.classical_identification.toml",
    guarantee: "exact_law_evaluation_with_required_factor_support",
    graph_class: "Static selection diagram with a checked classical derivation.",
    question: "What target interventional law follows from the checked transport proof and exact \
        supplied factors?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_FINITE_SCENARIO_ENVELOPE,
    estimand: "Per-scenario target response; unweighted structural envelope (min/max over \
        identified scenarios with the unidentified/unevaluated set named); optional \
        declared-weight mixture report with residual mass preserved.",
    applies: "One declared coordinate schema (names, domains, cardinalities, units) shared by \
        every scenario and validated against each graph, the catalog, laws, sample rows and the \
        request; the same target question; edges and selection targets vary per scenario. A value \
        must be a finite number inside its declared domain (a non-finite or non-numeric value \
        belongs to no domain, unspecified included). Units are compared only between scenario \
        schema declarations and catalog environments (and only when both declare one); an \
        unspecified catalog or schema domain makes no claim and so cannot disagree; laws, samples \
        and the request carry no units, so a value's unit is never checked.",
    states: "Point-only per scenario: the classical row's within-scenario bootstrap is not \
        carried into the envelope (the empirical plug-in's bootstrap is fixed at zero \
        replicates). Weighted ranges use the declared outcome domain limits and are withheld when \
        unaccounted mass meets an unbounded domain. Cross-scenario aggregate inference with \
        shared data is not supported and refuses (scenario_aggregate_not_supported). Spread is \
        never labelled a confidence interval or sharp bound.",
    theorem: "No new theorem: each scenario is decided independently by the already supported \
        classical catalog transport contract (sID with checked s-hedge obstructions). The \
        envelope is a report over those results, not an identification claim about an equivalence \
        class.",
    reference: "https://arxiv.org/abs/1312.7485v1",
    guarantee: "per_scenario_contract_guarantee",
    graph_class: "Finite non-empty list of fixed selection diagrams (directed and bidirected \
        edges over static observed variables, any number of outcomes and treatments) over any \
        number of shared observed variables (bounded by the search budget alone), Rust callers \
        choose the scenario-count bound; Python routes admit at most 64. Each scenario is decided \
        by the already supported classical catalog sID row with that row's scope inherited \
        unchanged. Every scenario result is a checked derivation or an independently verified \
        s-hedge, so the row's own limit (multi-outcome and larger general graphs are not \
        enumerated against a latent-SCM oracle) narrows its conformance coverage, not what the \
        path admits; no random ADMG in the scenario tests reached not_certified, which is a \
        defensive status for this route. A set may instead ask the conditional question P*(y | \
        do(x), w) of the ADMG conditional transport row (transport.admg_conditional), promoted \
        into the envelope after that standalone row passed: every scenario is then decided by the \
        bounded ADMG conditional route with that route's scope inherited unchanged (at most 6 \
        observed variables, 0-3 treatments, 1-3 conditioned variables, refused for the whole set \
        as route_not_supported / admg_transport.bounds_exceeded otherwise), and that route does \
        reach not_certified (a reduced-joint s-hedge without a verified witness, reported with \
        its inspection-only candidate); such a scenario is structurally_unidentified only when \
        the route's exactly verified two-model witness proves it. No CPDAG/PAG-native transport \
        ID.",
    question: "Which transport conclusions survive each of a finite, explicitly supplied set of \
        graph/selection scenarios?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_FITTED_LINEAR_GAUSSIAN_MECHANISM,
    estimand: "The mean contrast and first-order source-fit variance of a composed \
        linear-Gaussian model whose mechanisms were carried from the source population or \
        refitted in the target.",
    applies: "Mechanisms fitted in a source population carried to a target population; \
        target-fitted mechanisms are used as fitted there; a mechanism fitted in neither is \
        refused.",
    states: "The contrast variance is the delta-method parameter variance of the source fit, \
        scoped fitted_parameters_only_transport_assumption_not_propagated; the interval route \
        reports its first-order Wald band at the requested level.",
    theorem: "A fitted additive-noise linear-Gaussian mechanism of variable V estimated in a \
        source population is carried to the target only if no selection node points into V or \
        into a latent cause V loads on: a selection arrow into a mechanism is the statement that \
        the mechanism differs, so it dominates any analyst invariance for the same variable \
        (Pearl and Bareinboim 2014). A natively refitted target mechanism always takes precedence \
        and is never averaged with a carried one. The composition is the existing linear-Gaussian \
        composition, so the contrast and its delta-method variance are the source-fit parameter \
        variance only, labelled; transport adds no variance and none is invented. On the same \
        fixtures the composition refusal and the finite counterfactual transport obstruction \
        agree.",
    reference: "assurance/verification/provenance/transport.fitted_linear_gaussian_mechanism.toml",
    guarantee: "diagram_checked_carry_of_fitted_linear_gaussian_mechanisms_first_order_source_fit_variance_labelled",
    graph_class: "A declared acyclic causal graph over the composed variables and a selection \
        diagram between a source and a target population; latent causes only as declared loadings.",
    question: "Which fitted linear-Gaussian mechanisms of a source population may be carried into \
        a composition for a target population under a declared selection diagram, and what does \
        the carried composition compute?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_FITTED_MECHANISM_QUERY,
    estimand: "Sealed computation on a fitted and cross-population-bound mechanism model.",
    applies: "The retained data and target coordinates specified by the checked request.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Sealed computation on a fitted and cross-population-bound mechanism model.",
    reference: "assurance/verification/provenance/transport.fitted_mechanism_query.toml",
    guarantee: "transport_fitted_mechanism_query",
    graph_class: "The checked Rust model, query or source declaration.",
    question: "Sealed computation on a fitted and cross-population-bound mechanism model.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_JOINT_BAYESIAN,
    estimand: "Posterior target average intervention effect psi = c_t theta over the declared \
        target covariate sample; the named target_effect scalar has a currently attesting \
        pointwise 95% posterior interval in the frozen known-variance/prior/design scope. \
        Remaining source effects, parameter covariance and draws retain model-conditional \
        standing.",
    applies: "Named source trials and target population, with separate study lineage and target \
        snapshot; sources and the target must own disjoint units (independent samples only). \
        Posterior draws preserve source-target parameter coupling through the shared invariant \
        block.",
    states: "Original whole-method measurement5c76724f and immutable main e4 collection remain \
        unchanged. Actual clean main13705704 representative replay is bit-identical under \
        reviewed source equivalence; recovery uses one independently verified native \
        scientific-identity projection. Current attestation and final normal public/source-bound \
        consumer gates apply. Historical source candidate bytes remain not_measured; only named \
        scalar endpoints are supported, not parameters/covariance/draws/diagnostics/simultaneous \
        intervals or arbitrary generating models. Named target_effect95 only, source \
        sizes150..600 each; four original known-variance joint Gaussian configurations, isotropic \
        variance1000 declared prior,4096 draws, frozen balanced independent source/target design \
        and original native identification. Parameters, covariance, diagnostics and draws keep \
        model-conditional/not_measured source standing.",
    theorem: "Exact conjugate Gaussian joint source-target linear model with declared known noise \
        variance (antecedent_estimate::joint_bayesian_transport): per source s, Y | A, X ~ \
        Normal(w'theta + v'gamma_s, sigma_s^2), an invariant block theta shared by every source \
        and the target, a population-varying block gamma_s that never interacts with treatment, \
        independent dense Gaussian priors. The joint posterior of (theta, gamma_1..gamma_B) is \
        Gaussian with precision P0 + sum_s Z_s'Z_s / sigma_s^2 and mean Sigma (P0 m0 + sum_s \
        Z_s'y_s / sigma_s^2); the engine reports these exact moments and draws aligned joint \
        samples (one draw is one realization of every parameter and effect, so source-target \
        coupling through theta is preserved; draws are iid, effective sample size equals the draw \
        count). The target effect is the posterior of psi = c_t'theta, the average intervention \
        effect over the target covariate sample. Departures from the frozen wording: the \
        likelihood is Gaussian with KNOWN variance (the unknown-variance case is not modeled, so \
        an interval would not account for estimating sigma^2), there is no MCMC or numerical \
        approximation, and the oracle is a Gaussian closed form (an independently coded dense \
        inversion in the test file), not the Beta-binomial example once allocated in the evidence \
        ledger. Prior mass never changes structural identification: identification is the \
        supplied certificate (direct or standardization), read once. The conjugate posterior is \
        textbook Bayesian linear regression (the Normal linear model with a Gaussian prior, as in \
        Lindley and Smith 1972 and Gelman et al., Bayesian Data Analysis 3rd ed., chapter 14); no \
        theorem number is claimed. Exact measured scalar eligibility and independent source \
        replay are separate from the original candidate calculation; see the scoped inference \
        notes and normal evidence fixtures.",
    reference: "prerequisite transport.learned_continuous_trial; \
        assurance/verification/provenance/transport.joint_bayesian.toml",
    guarantee: "original_native_method_replay_exact_scoped_measured_scalar_authorization",
    graph_class: "The fixed DAG and selection assumptions of a separately supported transport \
        derivation; no ADMG or graph-class posterior in this cell.",
    question: "What target effect posterior follows from a declared joint source and target model \
        and the supplied transport evidence?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_JOINT_TRANSPORT_DECISION,
    estimand: "Expected utility of each declared action over the target average-effect posterior \
        (effect route) or over the paired target outcome worlds (predictive route).",
    applies: "The target population named by the transport query; its covariate frame is supplied \
        as an empirical sample, and for the predictive route the source baseline block and the \
        residual variance are assumed to apply in it.",
    states: "A decision on exact posterior draws; no interval, coverage or decision reliability \
        is claimed (calibration is reported as not_measured).",
    theorem: "With a known noise variance and Gaussian priors the joint posterior of the shared \
        treatment block and the source-varying block is the exact conjugate Gaussian (precision \
        P0 + sum Z'Z / sigma^2); the effect route scores utilities on the aligned posterior draws \
        of the target average effect, which for a model without covariates is the treatment \
        coefficient, and the predictive route scores paired outcome draws b + e0 and b + tau + e1 \
        whose disturbances share the declared correlation rho, so the paired difference has \
        variance Var(tau) + 2 sigma^2 (1 - rho). The structural identification is the supplied \
        certificate; the cross-world correlation and the transport of the baseline and residual \
        variance are declared premises.",
    reference: "assurance/verification/provenance/transport.joint_transport_decision.toml",
    guarantee: "exact_conjugate_posterior_decision_conditional_on_declared_baseline_and_cross_world_premises",
    graph_class: "Fixed selection DAG with a randomized binary treatment and a continuous \
        outcome; an ADMG or a graph posterior is refused.",
    question: "Given randomized source trials and a target covariate frame, what decision do the \
        target average treatment effect posterior, or the paired target outcome worlds, support \
        under the joint source-target Gaussian transport model?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_LEARNED_CONTINUOUS_TRIAL_BAYESIAN,
    estimand: "posterior mean of the learned-continuous AIPW score table",
    applies: "Nested cohort of the known-truth scenario.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "A normal posterior mean of the per-row AIPW scores the learned-continuous fit \
        already computed. The scores are scaled so their sample mean is the augmented estimate. \
        The published number is that posterior mean. Draws are not an interval. A wide prior \
        stays at the estimate, which the known-truth fixture places at 2.5. A mapped coefficient \
        prior, an external power prior, and a request for a not_measured band refuse. Not \
        calibrated. Not TemporalAdmg.",
    reference: "assurance/verification/provenance/transport.learned_continuous_trial.bayesian.toml",
    guarantee: "learned_continuous_score_posterior_mean_point_only",
    graph_class: "The same trial-to-target certificate as the frequentist record. No new graph.",
    question: "Can the posterior mean of the learned continuous trial's score table be consumed \
        as a point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_LEARNED_JOINT,
    estimand: "Posterior target average intervention effect under the declared degree-two \
        polynomial outcome mechanism; the named target_effect scalar has a currently attesting \
        pointwise 95% posterior interval in the frozen known-variance/prior/design scope. \
        Remaining posterior fields retain model-conditional standing.",
    applies: "Named source trials and a target covariate sample with separate lineage; sources \
        and the target own disjoint units (independent samples only). Posterior draws preserve \
        source-target coupling through the shared invariant block.",
    states: "Original whole-method measurement5c76724f and immutable main e4 collection remain \
        unchanged. Actual clean main13705704 representative replay is bit-identical under \
        reviewed source equivalence; recovery uses one independently verified native \
        scientific-identity projection. Current attestation and final normal public/source-bound \
        consumer gates apply. Historical source candidate bytes remain not_measured; only named \
        scalar endpoints are supported, not parameters/covariance/draws/diagnostics/simultaneous \
        intervals or arbitrary generating models. Same four original joint configurations and \
        sample/design protocol, degree2 learned polynomial basis only with retained original \
        provider; target_effect95 only. Degree3, arbitrary basis/provider and priors remain \
        unsupported.",
    theorem: "The learned counterpart of transport.joint_bayesian \
        (antecedent_estimate::learned_joint_transport), the model-provider row. Per source s, Y | \
        A, X ~ Normal(w'theta + v'gamma_s, sigma_s^2) with w = [A, A phi(x)] (plus phi(x) when \
        the basis main effects are invariant) over a polynomial basis phi of declared degree 1 to \
        6 in the certified covariates, an invariant block theta shared by every source and the \
        target, a population-varying block gamma_s that never interacts with treatment, a dense \
        Gaussian prior and a declared known noise variance per source. The fit is the \
        antecedent-learn KnownVarianceBasisRegression over a PolynomialBasis: an EXACT conjugate \
        Gaussian posterior with closed-form precision and mean and iid Gaussian draws, NOT a \
        non-conjugate sampler. There is no MCMC, so the effective sample size equals the draw \
        count and no R-hat exists; unknown variance, non-Gaussian likelihoods and MCMC are not \
        provided. The target effect is psi = mean over the target covariate sample of E(Y | A=1, \
        x) - E(Y | A=0, x). With degree 1 the model is exactly that of the joint engine, which \
        the tests use as a labelled regression cross-check between two Antecedent paths. \
        Identification is read once from the supplied certificate (direct or standardization) and \
        prior mass never changes it. Exact measured scalar eligibility and independent source \
        replay are separate from the original candidate calculation; see the scoped inference \
        notes and normal evidence fixtures.",
    reference: "prerequisite transport.learned_continuous_trial; \
        assurance/verification/provenance/transport.learned_joint.toml",
    guarantee: "original_native_method_replay_exact_scoped_measured_scalar_authorization",
    graph_class: "The fixed DAG and selection assumptions of a separately supported transport \
        derivation (direct or baseline standardization); an ADMG or a graph posterior refuses.",
    question: "What target effect posterior follows from a declared joint source and target model \
        whose outcome mechanism is fitted through the antecedent-learn polynomial basis provider?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_MEASUREMENT_MODEL,
    estimand: "The latent prevalence or mean in the target population corrected with the carried \
        (invariant) or target-established (differential) error model.",
    applies: "A source population the measurement model was established in and a target \
        population the indicator data is observed in; the premise names both, and a model never \
        serves a third population.",
    states: "The correction's delta-method standard error is the established route's uncalibrated \
        diagnostic, conditional on the premise; no interval or coverage is claimed.",
    theorem: "A classification or reading error model (sensitivity and specificity, a confusion \
        matrix, or an additive error variance) corrects an observed prevalence or mean only in \
        the population whose errors it describes. It may be carried to another population only \
        under an explicit premise that each parameter the correction uses is invariant between \
        the populations (Carroll, Ruppert, Stefanski and Crainiceanu 2006, ch. 1.8 and 2; Rogan \
        and Gladen 1978 for the prevalence correction). A parameter that differs by population is \
        not pooled: the target population's own model is required. The premise is a declaration, \
        never tested; the correction is then the established route applied with the carried model.",
    reference: "assurance/verification/provenance/transport.measurement_model.toml",
    guarantee: "declared_error_parameter_invariance_carried_model_correction_point_only",
    graph_class: "Not applicable: the premise is an invariance of declared measurement-error \
        parameters between named populations, not a graph claim.",
    question: "Can a measurement-error model established in a source population correct an \
        indicator observed in a target population, and under which declared invariance of its \
        error parameters?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_MIXED_SOURCE_POINT,
    estimand: "Exact evaluation of a checked mixed-source functional reads the regime named by \
        each retained factor and reports one distribution per intervention.",
    applies: "Population identities are those named in the retained Rust input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Exact evaluation of a checked mixed-source functional reads the regime named by \
        each retained factor and reports one distribution per intervention.",
    reference: "assurance/verification/provenance/transport.mixed_source_point.toml",
    guarantee: "transport_mixed_source_point",
    graph_class: "Discrete ADMG and an independently checked mixed-source derivation.",
    question: "Exact evaluation of a checked mixed-source functional reads the regime named by \
        each retained factor and reports one distribution per intervention.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_MULTI_SOURCE_LIMITED_EXPERIMENT_BAYESIAN,
    estimand: "multi-source transport of the Dirichlet posterior means of the supplied laws",
    applies: "The source and target finite laws that record already binds.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Dirichlet posterior means of the supplied finite laws, structural zeros held at \
        zero, pushed through the multi-source identifier the frequentist record already runs. A \
        tiny concentration stays at the target interventional truth. No TemporalAdmg. No interval.",
    reference: "assurance/verification/provenance/transport.multi_source_limited_experiment.bayesian.toml",
    guarantee: "multi_source_dirichlet_mean_point_only",
    graph_class: "The selection diagram of transport.multi_source_limited_experiment.",
    question: "Can a Dirichlet posterior mean of the supplied finite laws be pushed through the \
        multi-source identifier?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_PERIOD_SHIFT_POLICY,
    estimand: "The expected utility of the supplied policy in the target period.",
    applies: "A model period and a different named target period with a supplied target \
        initial-state law.",
    states: "Exact finite-law arithmetic supplies no interval support.",
    theorem: "The same g-formula as the population route with a time-invariance declaration in \
        place of the selection diagram: transition, observation and utility mechanisms are \
        declared invariant across the periods over one stated fixed horizon, the action and \
        observation symbol alphabets are identical, and only the initial-state law of the target \
        period differs. A horizon change, a re-keyed policy table and a time-varying mechanism \
        are not bounded routes and are refused. The value is exact finite arithmetic and a point.",
    reference: "assurance/verification/provenance/transport.period_shift_policy.toml",
    guarantee: "declared_time_invariance_fixed_horizon_identical_alphabets_exact_finite_enumeration_point_only",
    graph_class: "A finite sequential model with a declared per-mechanism time-invariance status \
        and one fixed horizon equal across model, declaration and target period.",
    question: "What is the value of a supplied contingent policy in a later period when \
        mechanisms are declared time-invariant over a fixed horizon and only the initial-state \
        law changes?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_POLICY_EVALUATION,
    estimand: "The expected utility of the supplied policy in the target population, with the \
        source value, the shifted mechanism set and both enumerations.",
    applies: "The model's own population and a different named target population with a supplied \
        target initial-state law; a target equal to the source is refused as no transport.",
    states: "Exact finite-law arithmetic supplies no interval support. The model's laws are taken \
        as given interventional laws; fitting them and propagating their uncertainty is a \
        separate, closed route.",
    theorem: "For a finite sequential model with initial-state law pi_s, transition, observation \
        and utility mechanisms and a fixed contingent policy, the policy value is the g-formula \
        sum over histories. If a declared selection diagram marks the transition, observation and \
        utility mechanisms invariant between the model's population and the target and only the \
        initial-state law shifted, then the target value is the same g-formula with the target \
        initial-state law pi_t in place of pi_s, provided pi_t has support inside the states the \
        source reaches. A utility declared shifted is a valuation, not a causal mechanism: it is \
        read from a supplied target utility over the source's own actions and states with finite \
        values and a declared provenance, and the same g-formula is evaluated with it in place of \
        the source's; a shifted utility relaxes neither the invariance of transitions and \
        observations nor the support rule. Every mechanism needs a declared status; invariance is \
        never assumed. The value is exact finite arithmetic under the declared premises and is a \
        point.",
    reference: "assurance/verification/provenance/transport.policy_evaluation.toml",
    guarantee: "declared_selection_diagram_only_initial_state_law_shifted_exact_finite_enumeration_point_only",
    graph_class: "A finite sequential model with a declared selection diagram assigning invariant \
        or shifted to the initial-state law and to every transition, observation and utility \
        mechanism; only the initial-state law, and the utility when a target utility with \
        provenance is supplied, may be shifted.",
    question: "What is the value of a supplied contingent policy in a target population when the \
        only differences from the model's population are the initial-state law and, optionally, \
        the target's own declared utility, under a declared selection diagram over every model \
        mechanism?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SCENARIO_INVARIANCE,
    estimand: "None: a structural report of assumptions and invariances per scenario and per \
        envelope extreme. It states what an answer rests on, not whether the assumptions hold.",
    applies: "One source and one target population per scenario set; the report names the \
        population of every factor, the regime it is read from and which mechanisms are assumed \
        shared. It adds no evidence and no population.",
    states: "Structural only: the report lists assumptions and carries no value, interval or \
        inference. The envelope it explains is the unweighted structural range.",
    theorem: "A report read off the verified classical catalog derivation of each scenario, not a \
        new decision. Per scenario it lists the selection differences (the selection targets, the \
        shared mechanisms, every other variable, and the directed and bidirected edges the \
        scenario assumes). For an identified scenario it lists the invariances the formula relies \
        on: the distribution leaves under the root expression of the checked derivation are \
        partitioned by population, each source leaf is attributed to the reachable leaf-producing \
        proof step (sid.line10, transport.direct or transport.pretreatment_standardize) whose \
        output contains it, and the leaf is reported with its variables, conditioning variables, \
        do set, catalog regime and rule, together with the mechanisms of its variables that the \
        formula takes as shared between source and target; target factors are listed apart \
        because they are target laws, not invariances. The S-admissibility of those factors was \
        already established by the checker, so nothing is re-decided here. A source leaf that no \
        proof step produced contradicts the derivation and its formula and is refused. A scenario \
        that is not identified reports its structural obstruction instead (the s-hedge or witness \
        variables), and one whose evidence is missing reports its undecided status and \
        obligations, never an invariance list. The range over scenarios lists, for each envelope \
        extreme, the scenario behind it with its edges, selections and invariances. Each report \
        has a canonical text and an identity inv.v1.<blake3> that ignores edge, selection and \
        scenario order. Selection-diagram transportability and S-admissibility follow Bareinboim \
        and Pearl (2013, 2014); the extraction is original engineering on the existing derivation \
        and claims no theorem beyond reading the verified proof.",
    reference: "prerequisite transport.finite_scenario_envelope; \
        assurance/verification/provenance/transport.scenario_invariance.toml",
    guarantee: "report_read_from_the_verified_derivation_selection_differences_invariances_obstruction_structural_no_new_decision",
    graph_class: "The static selection diagrams the classical catalog transport route decides \
        (fully observed static nodes with directed and bidirected edges and selection targets); a \
        non-static node refuses. Scope is inherited unchanged from that route.",
    question: "For each scenario of a finite transport scenario set, which selection differences \
        does it assume, which invariances does its identified formula rely on, and what stands \
        behind each extreme of the range over scenarios?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SHARED_SCENARIO_COVARIANCE,
    estimand: "Joint sampling covariance matrix of the scenario-specific effect estimates under \
        multinomial row resampling, with the per-scenario means and the replicate accounting \
        (used, failed and failed mass).",
    applies: "One target population and one row snapshot with stable unit identities; a replicate \
        selects the same units for every scenario. Scenarios on a different snapshot, a different \
        or reordered unit list, duplicate unit identities, a declared independent sample or an \
        undeclared dependence are refused, never reported as a zero off-diagonal.",
    states: "A covariance matrix of plug-in estimates is a point-only claim: no standard error, \
        interval or coverage is derived from it and its meaning is fixed by the interpretation \
        string joint_sampling_covariance_of_scenario_estimates_point_only_not_an_interval. The \
        bootstrap covariance is a Monte Carlo estimate of the resampling covariance and carries \
        no calibration claim.",
    theorem: "Whole-row resampling that preserves one replicate identity across scenarios: every \
        replicate resamples the rows once and feeds the same per-row multiplicities to every \
        scenario's plug-in estimator, so the joint covariance matrix of the estimates is \
        estimated, not assumed; independent per-scenario resamples cannot estimate shared-data \
        covariance and always report a zero off-diagonal. Two methods share one output: a seeded \
        whole-row nonparametric bootstrap (Efron 1979) with the R/(R-1) covariance correction, \
        and exact enumeration of the multinomial resampling distribution for at most 24 rows, \
        which has no Monte Carlo error. A replicate or count vector on which any estimator fails \
        is dropped for every scenario jointly, its mass is reported and the surviving mass is \
        renormalized. This record makes no interval claim. Departures from the frozen wording: \
        the estimators are plug-in functionals (not influence-function calculations) and the \
        family is not restricted to CPDAG completions, any scenarios declared over the same row \
        snapshot qualify.",
    reference: "prerequisite transport.cpdag_completion",
    guarantee: "shared_row_resampling_covariance_point_only_no_interval",
    graph_class: "No graph claim of its own: the scenario estimates are supplied plug-in \
        functionals of one complete-row table (a linear score of per-row terms, or a stratified \
        adjusted contrast), typically those of the identified completions of the bounded CPDAG \
        cell. Identification of each scenario's estimand belongs to its own record.",
    question: "How correlated are effect estimates from identified DAG completions that reuse the \
        same observed units?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SHARED_SCENARIO_COVARIANCE_BAYESIAN,
    estimand: "posterior mean of the shared scenario covariance",
    applies: "One shared row snapshot.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Independent normal priors at zero on the shared scenario covariance entries. The \
        plug-in variance of each entry is the sampling variance of the covariance estimator: \
        correction squared times the weighted second moment of the centered replicate products, \
        divided by the number of rows. A wide scale stays at the enumerated covariance. A tight \
        scale shrinks each entry toward 0 by the normal-normal weight. A constant matrix uses \
        that sampling variance and is not refused for zero cross-entry spread. The scenario \
        envelope stays a structural envelope. No interval.",
    reference: "assurance/verification/provenance/transport.shared_scenario_covariance.bayesian.toml",
    guarantee: "scenario_covariance_posterior_mean_point_only",
    graph_class: "The scenario set the frequentist covariance already reads. The envelope stays \
        structural.",
    question: "Can the posterior mean of the shared scenario covariance be consumed as a point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SMOOTHED_DOSE_RESPONSE_BAYESIAN,
    estimand: "posterior mean of each grid dose's score table",
    applies: "Nested cohort of the known-truth scenario.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "A normal posterior mean of the per-row score contributions the smoothed-dose fit \
        already computed, one table per grid dose. The scores are scaled so their sample mean is \
        the grid estimate. The published numbers are those posterior means. Draws are not an \
        interval. A wide prior stays at each grid estimate, which the known-truth fixture places \
        on the smoothed curve. A mapped coefficient prior, an external power prior, and a request \
        for a not_measured band refuse. Not calibrated. Not TemporalAdmg.",
    reference: "assurance/verification/provenance/transport.smoothed_dose_response.bayesian.toml",
    guarantee: "smoothed_dose_score_posterior_mean_point_only",
    graph_class: "The same dose-response certificate as the frequentist record. No new graph.",
    question: "Can the posterior mean of each smoothed-dose score table be consumed as a point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_STATISTICAL_EMPIRICAL_SUPPORT_POSTERIOR,
    estimand: "Evaluate each joint Bayesian bootstrap law over the observed finite-state support, \
        with optional equal-tail posterior intervals.",
    applies: "Population identities are those named in the retained Rust input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Evaluate each joint Bayesian bootstrap law over the observed finite-state support, \
        with optional equal-tail posterior intervals.",
    reference: "assurance/verification/provenance/transport.statistical_empirical_support_posterior.toml",
    guarantee: "transport_statistical_empirical_support_posterior",
    graph_class: "A checked finite categorical transport derivation and independently sampled \
        providers.",
    question: "Evaluate each joint Bayesian bootstrap law over the observed finite-state support, \
        with optional equal-tail posterior intervals.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_STATISTICAL_LEARNED_CATEGORICAL,
    estimand: "Evaluate the checked transport expression against a coherent learned categorical \
        joint with empirically checked conditioning support.",
    applies: "Population identities are those named in the retained Rust input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Evaluate the checked transport expression against a coherent learned categorical \
        joint with empirically checked conditioning support.",
    reference: "assurance/verification/provenance/transport.statistical_learned_categorical.toml",
    guarantee: "transport_statistical_learned_categorical",
    graph_class: "A checked transport derivation and declared categorical learner on one or more \
        sampled providers.",
    question: "Evaluate the checked transport expression against a coherent learned categorical \
        joint with empirically checked conditioning support.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_STATISTICAL_PLUGIN,
    estimand: "Evaluate each checked finite-law transport factor against complete empirical cell \
        frequencies; the interval assay observes actual returned shared outer-bootstrap intervals.",
    applies: "Population identities are those named in the retained Rust input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Evaluate each checked finite-law transport factor against complete empirical cell \
        frequencies; the interval assay observes actual returned shared outer-bootstrap intervals.",
    reference: "assurance/verification/provenance/transport.statistical_plugin.toml",
    guarantee: "transport_statistical_plugin",
    graph_class: "A checked classical transport derivation with sampled finite joint laws and \
        optional supplied exact laws.",
    question: "Evaluate each checked finite-law transport factor against complete empirical cell \
        frequencies; the interval assay observes actual returned shared outer-bootstrap intervals.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_STATISTICAL_STATE_SPACE_POSTERIOR,
    estimand: "Evaluate joint posterior transport laws for complete declared categorical states \
        under a symmetric Dirichlet prior, with optional equal-tail posterior intervals.",
    applies: "Population identities are those named in the retained Rust input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Evaluate joint posterior transport laws for complete declared categorical states \
        under a symmetric Dirichlet prior, with optional equal-tail posterior intervals.",
    reference: "assurance/verification/provenance/transport.statistical_state_space_posterior.toml",
    guarantee: "transport_statistical_state_space_posterior",
    graph_class: "A checked finite categorical transport derivation, full declared state space \
        and independently sampled providers.",
    question: "Evaluate joint posterior transport laws for complete declared categorical states \
        under a symmetric Dirichlet prior, with optional equal-tail posterior intervals.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SURROGATE_BRIDGE_PREMISE,
    estimand: "The mean terminal effect implied by the surrogate effect through the validated \
        mapping in the claim population.",
    applies: "A validation population where the surrogate relation was established and a claim \
        population; a claim in the validated population needs no premise and ignores the diagram.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "A surrogate-terminal relation validated in population P_v is carried to a claim in \
        population P_c only under the premise surrogate_terminal_relation_invariant: no selection \
        node of the selection diagram between P_v and P_c points into the terminal outcome or \
        into a declared modifier of the relation (Pearl and Bareinboim 2014). The mapping itself \
        is the existing trial-level linear mapping (Prentice 1989; Buyse et al. 2000), a point \
        mean, valid only inside its validated surrogate range. The premise is checked against the \
        diagram and remains an unresolved obligation of the derived claim; it is not discharged \
        by the check.",
    reference: "assurance/verification/provenance/transport.surrogate_bridge_premise.toml",
    guarantee: "diagram_checked_invariance_premise_trial_level_mapping_point_mean_inside_validated_range",
    graph_class: "A selection diagram declared between the validation population and the claim's \
        population over the terminal outcome and the declared relation modifiers.",
    question: "Can a trial-level surrogate-to-terminal mapping validated in one population carry \
        a surrogate effect into a claim about another population, and which selection-diagram \
        premise supports it?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SYNTHESIS_BORROWING,
    estimand: "The posterior mean and variance of the common effect under the declared \
        heterogeneity prior and transport variances.",
    applies: "Native claims drawn in one target population and transported claims whose transport \
        identities all name that same target; mixing targets is refused.",
    states: "The reported variance is a model variance under the declared transport variances; it \
        is not an interval. tau_t^2 is a caller declaration and is never derived from the diagram.",
    theorem: "Each transported summary has its variance inflated by its declared transport \
        variance; the common-mean posterior then follows the existing hierarchical borrowing \
        normal-normal update under the declared heterogeneity prior (a point-mass tau reduces to \
        inverse-variance weights on inflated variances). One transport that serves several claims \
        needs a covariance and is refused on this route rather than counted per claim; the claim \
        is a posterior mean and variance under the declared prior, nothing more.",
    reference: "assurance/verification/provenance/transport.synthesis.toml",
    guarantee: "hierarchical_borrowing_posterior_mean_and_variance_under_declared_heterogeneity_and_transport_variance_no_interval",
    graph_class: "Not applicable: the combination consumes the evidence ledger's source \
        declarations and the transport identities (populations, assumptions, selection diagram \
        digest) of each claim.",
    question: "What is the posterior mean and variance of a common effect when transported claims \
        are borrowed with a declared between-claim heterogeneity prior and each transported \
        variance is inflated by its transport error?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SYNTHESIS_POOLING,
    estimand: "The GLS pooled estimate and its model variance of a native and transported claims \
        of one target quantity.",
    applies: "Native claims drawn in one target population and transported claims whose transport \
        identities all name that same target; mixing targets is refused.",
    states: "The reported variance is a model variance under the declared transport variances; it \
        is not an interval. tau_t^2 is a caller declaration and is never derived from the diagram.",
    theorem: "With summaries y_i of one target quantity, sampling variances v_i and a transport \
        error b_t of variance tau_t^2 shared by every summary that passed through the same \
        transport identity, the vector y has covariance diag(v) + sum_t tau_t^2 1_t 1_t (a shared \
        transport adds its tau_t^2 to every diagonal entry and to every off-diagonal entry of its \
        members). The pooled estimate is the generalized least squares estimator (1S^-1 1)^-1 \
        1S^-1 y with variance (1S^-1 1)^-1, computed by the existing fixed-effect GLS. A zero \
        transport variance equals the native pool; cross terms from a shared transport with \
        overlapping or unknown observations are refused unless a sampling covariance is supplied.",
    reference: "assurance/verification/provenance/transport.synthesis.toml",
    guarantee: "gls_fixed_effect_pool_with_declared_transport_variance_counted_once_model_variance_no_interval",
    graph_class: "Not applicable: the combination consumes the evidence ledger's source \
        declarations and the transport identities (populations, assumptions, selection diagram \
        digest) of each claim.",
    question: "What is the fixed-effect pooled estimate of a native claim and claims transported \
        into the same target population, with the transport error counted once per transport?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SYNTHESIS_TRANSPORTED_PRIOR,
    estimand: "The normal-normal posterior mean and variance of the native likelihood under the \
        transported prior.",
    applies: "Native claims drawn in one target population and transported claims whose transport \
        identities all name that same target; mixing targets is refused.",
    states: "The reported variance is a model variance under the declared transport variances; it \
        is not an interval. tau_t^2 is a caller declaration and is never derived from the diagram.",
    theorem: "A transported claim with mean m and variance s^2 + tau_t^2 (its own sampling \
        variance plus the declared transport variance) is the normal prior of a native likelihood \
        with estimate y and variance v. The conjugate normal-normal update gives posterior mean \
        (m/(s^2 + tau^2) + y/v) / (1/(s^2 + tau^2) + 1/v) and variance (1/(s^2 + tau^2) + \
        1/v)^-1. The claim is registered through the ledger as a prior plus a native likelihood \
        on disjoint observations; the transported prior may not overlap the likelihood.",
    reference: "assurance/verification/provenance/transport.synthesis.toml",
    guarantee: "normal_normal_posterior_of_a_native_likelihood_under_a_transported_prior_no_interval",
    graph_class: "Not applicable: the combination consumes the evidence ledger's source \
        declarations and the transport identities (populations, assumptions, selection diagram \
        digest) of each claim.",
    question: "What is the posterior of a native likelihood when one transported claim is the \
        prior, with its transport error carried once?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_TRIAL_IPW_DECISION,
    estimand: "Expected utility of each declared action over the target average-effect draws \
        (effect route) or over the predictive outcome worlds (predictive route).",
    applies: "Source-trial units and target units with supplied selection and treatment \
        probabilities; target outcomes and assignments are ignored and the target sample size is \
        fixed.",
    states: "A decision on Dirichlet draws conditional on the supplied probabilities; no \
        interval, coverage or decision reliability is claimed (calibration is reported as \
        not_measured).",
    theorem: "With Dirichlet(1, ..., 1) weights pi over the m trial rows the effect draw is (m / \
        n_target) sum_i pi_i score_i with the inverse-odds score sign * (1 - s) / s * y / P(arm) \
        (Dahabreh et al. 2020, equation 2), so its mean is sum_i score_i / n_target and its \
        variance (m / n_target)^2 var_pop(score) / (m + 1). The predictive route selects an arm \
        row with probability proportional to its Dirichlet mass times a within-arm constant, so \
        each arm's marginal law is that arm's empirical outcome law, and the two arms use \
        disjoint Dirichlet blocks. The cross-world independence of the two potential outcomes \
        given the mass is a declared premise.",
    reference: "assurance/verification/provenance/transport.trial_ipw_decision.toml",
    guarantee: "model_conditional_dirichlet_pushforward_decision_with_declared_cross_world_independence",
    graph_class: "Fixed selection DAG with a randomized binary treatment; the structural \
        certificate must yield a direct or standardizing formula.",
    question: "Given independent trial rows with known selection and treatment probabilities and \
        a target sample, what decision do the Bayesian-bootstrap target average effect, or the \
        predictive outcome worlds on the trial's empirical support, support?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_TWO_STEP_TEMPORAL,
    estimand: "Target distribution and mean of the outcome under do(A_1=a1, A_2=a2), with the \
        history/horizon-local support, every invariance used per time slice and the time-varying \
        confounders reported beside it.",
    applies: "Fixed initial-state law per population (baseline and step-1 covariates; a point, \
        never uncertain). It is supplied as the target's observational law rather than declared \
        separately, and what is enforced is that a same-window refresh may not move the target's \
        initial-state masses (beyond 1e-9): a moved initial state is initial-state uncertainty or \
        a new period and refuses as a changed window. Hard sequence semantics (one fixed action \
        per step, never a policy that reads the history); source evidence availability declared \
        per time slice through the evidence catalog; each mechanism difference is a selection \
        target at its own slice and every other coordinate is assumed invariant at its slice.",
    states: "Exact and point-only. Temporal sampling intervals, initial-state uncertainty and \
        new-period refresh are not supported; an interval request refuses \
        (temporal_transport.interval_requested).",
    theorem: "Classical sID on the explicit two-slice unrolled selection diagram, identifying \
        do(A1=a1, A2=a2) as one joint intervention; executed by the exact finite evaluator over \
        the identified history-aware functional.",
    reference: "https://arxiv.org/abs/1312.7485v1",
    guarantee: "sound_incomplete",
    graph_class: "Explicit acyclic two-slice unrolling (ADR 0021 temporal coordinates, \
        TemporalDag unfolding or supplied directly) as a selection ADMG: baseline covariates, \
        time-varying covariates observed before each action, one action per step over one \
        discrete alphabet, one outcome after the last action, latent confounding as bidirected \
        edges, and time-indexed selection targets. This route covers horizon 2; action alphabet, \
        history-state growth and coordinates are governed by the shared search budget.",
    question: "Does a fixed two-step intervention sequence [a1, a2] transfer from the source to \
        the target population, and what is its target response?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_TWO_STEP_TEMPORAL_BAYESIAN,
    estimand: "two-step temporal transport of the Dirichlet posterior means",
    applies: "The source and target finite laws of the two-step sequence.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Dirichlet posterior means of the supplied finite laws on the existing two-slice \
        selection diagram, pushed through the temporal sequence identifier. A tiny concentration \
        stays at the target truth. This is not TemporalAdmg support. No interval.",
    reference: "assurance/verification/provenance/transport.two_step_temporal.bayesian.toml",
    guarantee: "two_step_dirichlet_mean_point_only",
    graph_class: "The existing fixed two-slice selection diagram. No TemporalAdmg.",
    question: "Can a Dirichlet posterior mean of the supplied finite laws be pushed through the \
        two-step temporal identifier?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_TYPED_MECHANISM_COMPOSITION,
    estimand: "Carry invariant mechanisms and use only target fits for shifted mechanisms, with \
        identity-bound consistency diagnostics.",
    applies: "The target and source populations are as declared by the checked transport request.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed. The \
        same program also answers transport.typed_mechanism_transport: The interventional mean \
        contrast of a composed typed-mechanism model whose mechanisms were carried from the \
        source population or refitted in the target, with its Monte Carlo error and first-order \
        parameter variance. Scope: Mechanisms fitted in a source population carried to a target \
        population where no selection node points into them; shifted mechanisms used only as \
        fitted in the target; a shifted mechanism fitted in neither is refused.",
    theorem: "Carry invariant mechanisms and use only target fits for shifted mechanisms, with \
        identity-bound consistency diagnostics.",
    reference: "assurance/verification/provenance/transport.typed_mechanism_transport.toml",
    guarantee: "transport_typed_mechanism_composition",
    graph_class: "Declared acyclic mechanism graph with checked source-to-target selection \
        premises.",
    question: "Carry invariant mechanisms and use only target fits for shifted mechanisms, with \
        identity-bound consistency diagnostics.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_TYPED_MECHANISM_FIT,
    estimand: "Fit typed mechanisms on the declared data; an intercept-only Gaussian matches the \
        independent sample moments.",
    applies: "The target and source populations are as declared by the checked transport request.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Fit typed mechanisms on the declared data; an intercept-only Gaussian matches the \
        independent sample moments.",
    reference: "assurance/verification/provenance/transport.typed_mechanism_transport.toml",
    guarantee: "transport_typed_mechanism_fit",
    graph_class: "Declared acyclic mechanism graph with checked source-to-target selection \
        premises.",
    question: "Fit typed mechanisms on the declared data; an intercept-only Gaussian matches the \
        independent sample moments.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_TYPED_MECHANISM_INTERVAL,
    estimand: "Report the conditional first-order Wald endpoints from the contrast and \
        fit-parameter variance.",
    applies: "The target and source populations are as declared by the checked transport request.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "Report the conditional first-order Wald endpoints from the contrast and \
        fit-parameter variance.",
    reference: "assurance/verification/provenance/transport.typed_mechanism_transport.toml",
    guarantee: "transport_typed_mechanism_interval",
    graph_class: "Declared acyclic mechanism graph with checked source-to-target selection \
        premises.",
    question: "Report the conditional first-order Wald endpoints from the contrast and \
        fit-parameter variance.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_TYPED_MECHANISM_POINT,
    estimand: "Compute the transported interventional mean contrast.",
    applies: "The target and source populations are as declared by the checked transport request.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Compute the transported interventional mean contrast.",
    reference: "assurance/verification/provenance/transport.typed_mechanism_transport.toml",
    guarantee: "transport_typed_mechanism_point",
    graph_class: "Declared acyclic mechanism graph with checked source-to-target selection \
        premises.",
    question: "Compute the transported interventional mean contrast.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_TYPED_MECHANISM_REFIT,
    estimand: "Refit the source design on target data; an intercept-only Gaussian matches the \
        shifted target sample moments.",
    applies: "The target and source populations are as declared by the checked transport request.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Refit the source design on target data; an intercept-only Gaussian matches the \
        shifted target sample moments.",
    reference: "assurance/verification/provenance/transport.typed_mechanism_transport.toml",
    guarantee: "transport_typed_mechanism_refit",
    graph_class: "Declared acyclic mechanism graph with checked source-to-target selection \
        premises.",
    question: "Refit the source design on target data; an intercept-only Gaussian matches the \
        shifted target sample moments.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_TYPED_MECHANISM_UNCERTAINTY,
    estimand: "Compute first-order fit-parameter variance of the transported contrast separately \
        from Monte Carlo error.",
    applies: "The target and source populations are as declared by the checked transport request.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Compute first-order fit-parameter variance of the transported contrast separately \
        from Monte Carlo error.",
    reference: "assurance/verification/provenance/transport.typed_mechanism_transport.toml",
    guarantee: "transport_typed_mechanism_uncertainty",
    graph_class: "Declared acyclic mechanism graph with checked source-to-target selection \
        premises.",
    question: "Compute first-order fit-parameter variance of the transported contrast separately \
        from Monte Carlo error.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_Z_TRANSPORT_INDEPENDENT_COMPONENTS,
    estimand: "Product distribution when the component outcome and treatment sets lie in \
        disconnected graph components.",
    applies: "A common target and two distinct source populations under compatible interventions.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Product distribution when the component outcome and treatment sets lie in \
        disconnected graph components. The input laws remain scoped to their own checked source \
        and target contracts.",
    reference: "assurance/verification/provenance/transport.single_source_z_transport.toml",
    guarantee: "exact_joint_target_product_under_checked_factorization",
    graph_class: "A common finite discrete selection ADMG with the appropriate checked separation.",
    question: "What is the joint target outcome law for two separately checked z-transport \
        factors?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_Z_TRANSPORT_INTERVENTION_FACTORIZED_COMPONENTS,
    estimand: "Product distribution when intervened outcomes m-separate conditional on the union \
        of treatments.",
    applies: "A common target and two distinct source populations under compatible interventions.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Product distribution when intervened outcomes m-separate conditional on the union \
        of treatments. The input laws remain scoped to their own checked source and target \
        contracts.",
    reference: "assurance/verification/provenance/transport.single_source_z_transport.toml",
    guarantee: "exact_joint_target_product_under_checked_factorization",
    graph_class: "A common finite discrete selection ADMG with the appropriate checked separation.",
    question: "What is the joint target outcome law for two separately checked z-transport \
        factors?",
}

// What each route cell this module lowers states, on the coordinates it holds on (ADR 0034).

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    states: "A series is read on the lag-aligned design (the first rows repeat the first period) \
        and a contemporaneous edge of a template repeats in every period.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportInference::Bayesian],
    states: "The Bayesian row-weight posterior is held to its closed-form Dirichlet moments; \
        members that disagree keep their posteriors on their atoms and publish none.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Accepted],
    states: "The anomaly scores and Shapley noise contributions on an Admg (attributed to the \
        noise blocks of its ancestral sub-graph), accepted (the record is the structure's \
        provenance, not a different graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Explicit],
    states: "The anomaly scores and Shapley noise contributions on an Admg (attributed to the \
        noise blocks of its ancestral sub-graph), supplied.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Admg, crate::support::SupportValidation::Cheap],
    states: "Anomaly attribution on an Admg (attributed to the noise blocks of its ancestral \
        sub-graph) at validation cheap: the whole vector of mean scores and per-component \
        contributions is refitted by the same compiled program on random row subsets (the \
        held-out-population check of the fitted mechanisms) and, under full, on bootstrap \
        resamples, each refuter reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Admg, crate::support::SupportValidation::Full],
    states: "Anomaly attribution on an Admg (attributed to the noise blocks of its ancestral \
        sub-graph) at validation full: the whole vector of mean scores and per-component \
        contributions is refitted by the same compiled program on random row subsets (the \
        held-out-population check of the fitted mechanisms) and, under full, on bootstrap \
        resamples, each refuter reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Cpdag, crate::support::SupportStructure::Accepted],
    states: "The anomaly scores and Shapley noise contributions on a Cpdag (member by member over \
        its DAG completions), accepted (the record is the structure's provenance, not a different \
        graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Cpdag, crate::support::SupportStructure::Explicit],
    states: "The anomaly scores and Shapley noise contributions on a Cpdag (member by member over \
        its DAG completions), supplied.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Cpdag, crate::support::SupportValidation::Cheap],
    states: "Anomaly attribution on a Cpdag (member by member over its DAG completions) at \
        validation cheap: the whole vector of mean scores and per-component contributions is \
        refitted by the same compiled program on random row subsets (the held-out-population \
        check of the fitted mechanisms) and, under full, on bootstrap resamples, each refuter \
        reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Cpdag, crate::support::SupportValidation::Full],
    states: "Anomaly attribution on a Cpdag (member by member over its DAG completions) at \
        validation full: the whole vector of mean scores and per-component contributions is \
        refitted by the same compiled program on random row subsets (the held-out-population \
        check of the fitted mechanisms) and, under full, on bootstrap resamples, each refuter \
        reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Pag, crate::support::SupportStructure::Accepted],
    states: "The anomaly scores and Shapley noise contributions on a Pag (member by member over \
        its MAG completions, each read as its most-confounded mixed graph), accepted (the record \
        is the structure's provenance, not a different graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Pag, crate::support::SupportStructure::Explicit],
    states: "The anomaly scores and Shapley noise contributions on a Pag (member by member over \
        its MAG completions, each read as its most-confounded mixed graph), supplied.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Pag, crate::support::SupportValidation::Cheap],
    states: "Anomaly attribution on a Pag (member by member over its MAG completions, each read \
        as its most-confounded mixed graph) at validation cheap: the whole vector of mean scores \
        and per-component contributions is refitted by the same compiled program on random row \
        subsets (the held-out-population check of the fitted mechanisms) and, under full, on \
        bootstrap resamples, each refuter reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::Pag, crate::support::SupportValidation::Full],
    states: "Anomaly attribution on a Pag (member by member over its MAG completions, each read \
        as its most-confounded mixed graph) at validation full: the whole vector of mean scores \
        and per-component contributions is refitted by the same compiled program on random row \
        subsets (the held-out-population check of the fitted mechanisms) and, under full, on \
        bootstrap resamples, each refuter reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Accepted, crate::support::SupportValidation::None],
    states: "The mechanism-swap Shapley contributions to the change of the mean on an Admg \
        (attributed to the noise blocks of its ancestral sub-graph), accepted (the record is the \
        structure's provenance, not a different graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Explicit, crate::support::SupportValidation::None],
    states: "The mechanism-swap Shapley contributions to the change of the mean on an Admg \
        (attributed to the noise blocks of its ancestral sub-graph), supplied.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::Cpdag, crate::support::SupportStructure::Accepted, crate::support::SupportValidation::None],
    states: "The mechanism-swap Shapley contributions to the change of the mean on a Cpdag \
        (member by member over its DAG completions), accepted (the record is the structure's \
        provenance, not a different graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::Cpdag, crate::support::SupportStructure::Explicit, crate::support::SupportValidation::None],
    states: "The mechanism-swap Shapley contributions to the change of the mean on a Cpdag \
        (member by member over its DAG completions), supplied.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::Pag, crate::support::SupportStructure::Accepted, crate::support::SupportValidation::None],
    states: "The mechanism-swap Shapley contributions to the change of the mean on a Pag (member \
        by member over its MAG completions, each read as its most-confounded mixed graph), \
        accepted (the record is the structure's provenance, not a different graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GcmClass,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::Pag, crate::support::SupportStructure::Explicit, crate::support::SupportValidation::None],
    states: "The mechanism-swap Shapley contributions to the change of the mean on a Pag (member \
        by member over its MAG completions, each read as its most-confounded mixed graph), \
        supplied.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::AnomalyAttribution],
    states: "A temporal series is windowed circularly (every period equally often) and \
        block-resampled as gathered series.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::Counterfactual],
    states: "Every family is scored by its mean held-out predictive log-likelihood on one shared \
        seeded 5-fold partition (stratified on the outcome for categorical families) less a \
        BIC-scaled parameter-count penalty (k ln n / 2n per row), so a richer family wins only by \
        predicting rows it did not fit, and the score shifts by exactly minus the log of the \
        outcome's scale when the outcome is rescaled. Basis families are refused (recorded in \
        failed_families) for a node with fewer than two parents or fewer than 10 rows per \
        expanded column. Selection is invariant to the units of the outcome and of every parent. \
        Parents are standardized inside every basis and parent-conditional categorical fit and \
        back-transformed, so a rescaled parent gives the same mechanism; a categorical fit that \
        still does not converge is refused with reason mechanism_fit_not_converged. Diagnostic \
        gcm.counterfactual.support reports the pooled treatment range and, per unit \
        (counterfactual.unit_extrapolative), whether the unit's covariate cell or its abducted \
        additive disturbance lies outside the range observed in the arm it is predicted into; \
        flagged units are still predicted, by the fitted surface's extrapolation. Unit-level ITEs \
        are exact only for invertible additive-noise mechanisms (linear-Gaussian, \
        linear_interactions, linear_spline, hierarchical linear, BVAR, state-space residual path, \
        constant, GP predictive mean, dynamic), whose disturbances are recovered by exact \
        inversion (diagnostic gcm.counterfactual reports noise_inference=Invertible). State-space \
        mechanisms recover their residual path by exact inversion.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportInference::Bayesian],
    states: "Conditional on mechanism-family selection from unweighted observed data; each draw \
        refits all mechanisms under shared Dirichlet row weights while holding observed marginal \
        reference statistics fixed.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportQuery::ChangeAttribution, crate::support::SupportInference::Bayesian],
    states: "Does not address model misspecification or identification uncertainty.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportInference::Bayesian],
    states: "Discrete mechanisms are many-to-one: their disturbance is drawn uniformly within the \
        observed category's CDF bin (noise_inference=PosteriorNoise). The categorical-node noise \
        is drawn once per posterior draw and replayed under both interventions, so the posterior \
        integrates over it rather than resting on one seeded draw; unit effects downstream of \
        those nodes rest on a rank-preserving coupling recorded in the result's notes and are not \
        a point-identified unit ITE. Bayesian bootstrap over fitted GCM mechanisms, then \
        abduction-action-prediction on the original units for every draw. Identifier \
        gcm.parametric, estimator gcm.fit.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportInference::Frequentist],
    states: "Not an average treatment effect.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportQuery::ChangeAttribution, crate::support::SupportInference::Frequentist],
    states: "Identification is parametric (gcm.parametric); estimator gcm.fit.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportInference::Frequentist],
    states: "Same GCM parametric identification, gcm.fit estimator, and two-world ITE. \
        One-treatment, one-outcome two-world ITE Y(a)-Y(a0) under fitted GCM mechanisms and \
        abducted disturbances, not a factual-versus-counterfactual residual. Control lives on the \
        query (default hard set of treatment to 0). Mechanisms refit on each data click. Sampling \
        uncertainty is unavailable: neither mean_ite nor unit_effects carries an interval \
        (counterfactual.unit_effect_intervals is None; diagnostic \
        gcm.counterfactual.uncertainty_unavailable). The per-unit None is deliberate: a unit's \
        ITE is not identified from data, only computed under the fitted SCM; it depends jointly \
        on every path mechanism's parameters and on disturbances abducted with those same \
        parameters (or one seeded noise draw downstream of a discrete mechanism), and each \
        mechanism family is selected on the same data, so a delta-method interval conditional on \
        the selected family would ignore selection. Identification is parametric \
        (gcm.parametric). Execution records estimator `gcm.fit`, not linear ATE.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "ATE-shaped contrast refuters do not apply; the Bayesian study runs the same data \
        refuters and no prior-sensitivity state.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "Mean unit effect of the fitted structural model on a supplied or accepted DAG, \
        validated by the functional refuter state: the placebo treatment (the permuted treatment \
        removes the mechanism the abducted noise is pushed through), the cross-world sensitivity \
        range, subset stability and, under full, the placebo outcome and the bootstrap stability \
        of the whole procedure. Subset stability of a homogeneous linear effect has a constant \
        target across subsets and is reported as a refuter that did not run, not asserted.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportValidation::None],
    states: "Mechanisms are selected per node on validation score from linear-Gaussian, \
        linear_interactions (every cross-parent product) and linear_spline (additive cubic \
        regression spline, three fixed quantile knots per parent with at least five distinct \
        values, plus cross-parent products of every smooth column) for continuous nodes, and from \
        discrete, discrete_interactions and discrete_spline (the same expansions inside the \
        multinomial logit) for categorical nodes; constant is admissible only for a degenerate \
        column. The per-unit effects are disclosed as equal by construction \
        (estimate.unit_effects_homogeneous = true, diagnostic \
        gcm.counterfactual.unit_effects_homogeneous, Python homogeneous-mechanism marker) only \
        when every path mechanism is additively separable and no heterogeneity-capable family was \
        successfully fit on those paths; when one was fit and lost, equal effects are an \
        empirical finding and diagnostic gcm.counterfactual.heterogeneity_rejected names the \
        rejected families and scores instead.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "Bayesian-bootstrap posterior of target mean anomaly scores on an accepted Dag, \
        attributed exactly as a supplied structure: the accepted record is the structure's \
        provenance, not a different graph.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "Bayesian-bootstrap posterior of target mean anomaly scores on an explicit Dag.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::None],
    states: "Conditional on mechanism-family selection from unweighted populations; one Dirichlet \
        row-weight vector per population is shared across its mechanism factors.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "Accepted-structure counterpart of Counterfactual × Dag × explicit × Bayesian × none. \
        Same Dirichlet mechanism-refit posterior and gcm.fit estimator. Graph source and review \
        provenance stay on the AcceptedGraph; acceptance does not remove parametric GCM \
        assumptions.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "Four axes published; unit_effects are the posterior mean of the per-draw unit ITEs. \
        The posterior draws, standard error, and credible interval describe mean_ite, the average \
        contrast over the observed units, and carry mechanism-refit uncertainty only: abducted \
        disturbances are recomputed from the observed rows, so it is not an interval for a \
        population beyond the observed units (diagnostic gcm.counterfactual.bayesian).",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "GCM anomaly scores on an accepted Dag, attributed exactly as a supplied structure: \
        the accepted record is the structure's provenance, not a different graph.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "GCM anomaly scores on a supplied explicit Dag. With no replicate count (the default) \
        the route publishes the scores and no interval, standard error or posterior; the \
        point-only claim is about that default.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "Python analyze(data, graph=Dag, query=AnomalyAttribution(...)) and the Rust Study \
        API run this cell and retain a study; a second-click refuter suite refuses with \
        option_not_applicable.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "Python analyze(data, graph=Dag, query=ChangeAttribution(...)) and the Rust Study API \
        run this cell and retain a study; a second-click refuter suite refuses with \
        option_not_applicable.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::Counterfactual, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "Accepted-structure counterpart of Counterfactual × Dag × explicit × Frequentist × \
        none. Like the explicit cell, neither mean_ite nor unit_effects carries an interval \
        (counterfactual.unit_effect_intervals is None, for the reasons recorded there; diagnostic \
        gcm.counterfactual.uncertainty_unavailable). Graph source, schema binding, and review \
        provenance stay on the AcceptedGraph; acceptance does not establish the counterfactual \
        mechanism model.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Accepted, crate::support::SupportValidation::Cheap],
    states: "Anomaly attribution on a accepted Dag at validation cheap: the whole vector of mean \
        scores and per-component Shapley contributions is refitted by the same compiled program \
        on random row subsets (the held-out-population check of the fitted mechanisms) and, under \
        full, on bootstrap resamples, each refuter reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Accepted, crate::support::SupportValidation::Full],
    states: "Anomaly attribution on a accepted Dag at validation full: the whole vector of mean \
        scores and per-component Shapley contributions is refitted by the same compiled program \
        on random row subsets (the held-out-population check of the fitted mechanisms) and, under \
        full, on bootstrap resamples, each refuter reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Explicit, crate::support::SupportValidation::Cheap],
    states: "Anomaly attribution on a explicit Dag at validation cheap: the whole vector of mean \
        scores and per-component Shapley contributions is refitted by the same compiled program \
        on random row subsets (the held-out-population check of the fitted mechanisms) and, under \
        full, on bootstrap resamples, each refuter reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Explicit, crate::support::SupportValidation::Full],
    states: "Anomaly attribution on a explicit Dag at validation full: the whole vector of mean \
        scores and per-component Shapley contributions is refitted by the same compiled program \
        on random row subsets (the held-out-population check of the fitted mechanisms) and, under \
        full, on bootstrap resamples, each refuter reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::None],
    states: "Bayesian-bootstrap posterior of mechanism-change Shapley contributions on an \
        accepted Dag, attributed exactly as a supplied structure: the accepted record is the \
        structure's provenance, not a different graph.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::None],
    states: "Bayesian-bootstrap posterior of mechanism-change Shapley contributions on two \
        time-range populations.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "GCM distribution-change Shapley, two time-range populations on an accepted Dag, \
        attributed exactly as a supplied structure: the accepted record is the structure's \
        provenance, not a different graph.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmDag,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "GCM distribution-change Shapley on a supplied explicit Dag, two time-range \
        populations. With no replicate count (the default) the route publishes the total change \
        and its allocation and no interval, standard error or posterior; the point-only claim is \
        about that default.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportInference::Bayesian],
    states: "Does not address model misspecification or identification uncertainty.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportInference::Frequentist],
    states: "Interval (when bootstrap_replicates is requested): a whole-procedure circular-block \
        multinomial bootstrap of the lag-aligned times (blocks of at least the lag span plus one \
        rows, each drawn at a uniform start and wrapping); every mechanism is refit under the \
        replicate's frequency weights and the published quantity (total change, or the first \
        target's mean anomaly score) is recomputed; the SE is the replicate SD (IntervalMethod \
        CircularBlockSe, dependence circular_block:row_block). A declared independent-subject or \
        clustered design refuses the block resample. Without replicates the point is published \
        alone.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::AnomalyAttribution],
    states: "A temporal series is windowed circularly (every period equally often) and \
        block-resampled as gathered series.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportInference::Bayesian],
    states: "Conditional on mechanism-family selection from unweighted observed data.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "Each draw places Dirichlet weights on contiguous blocks of lag-aligned times (one \
        Exp(1) weight per block of at least the lag span plus one rows, shared by every row of \
        the block) and refits every mechanism under them; the posterior and its equal-tailed \
        credible interval are published.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "ATE-shaped contrast refuters do not apply; the Bayesian study runs the same data \
        refuters and no prior-sensitivity state.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian],
    states: "Bayesian-bootstrap posterior of target mean anomaly scores on an accepted \
        TemporalDag unfolded to a lag-aligned static SCM, attributed exactly as a supplied \
        structure: the accepted record is the structure's provenance, not a different graph.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "Posterior mean of target mean anomaly scores on an explicit TemporalDag unfolded to \
        a lag-aligned static SCM.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::None],
    states: "Conditional on mechanism-family selection from unweighted populations.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist],
    states: "GCM anomaly scores on an accepted TemporalDag unfolded to a lag-aligned static SCM, \
        attributed exactly as a supplied structure: the accepted record is the structure's \
        provenance, not a different graph.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "GCM anomaly scores on an explicit TemporalDag unfolded to a lag-aligned static SCM.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "Identification is parametric (gcm.parametric); estimator gcm.fit.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Accepted, crate::support::SupportValidation::Cheap],
    states: "Anomaly attribution on a accepted TemporalDag at validation cheap: the whole vector \
        of mean scores and per-component Shapley contributions is refitted by the same compiled \
        program on random row subsets (the held-out-population check of the fitted mechanisms) \
        and, under full, on bootstrap resamples, each refuter reporting one joint chi-square \
        statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Accepted, crate::support::SupportValidation::Full],
    states: "Anomaly attribution on a accepted TemporalDag at validation full: the whole vector \
        of mean scores and per-component Shapley contributions is refitted by the same compiled \
        program on random row subsets (the held-out-population check of the fitted mechanisms) \
        and, under full, on bootstrap resamples, each refuter reporting one joint chi-square \
        statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Explicit, crate::support::SupportValidation::Cheap],
    states: "Anomaly attribution on a explicit TemporalDag at validation cheap: the whole vector \
        of mean scores and per-component Shapley contributions is refitted by the same compiled \
        program on random row subsets (the held-out-population check of the fitted mechanisms) \
        and, under full, on bootstrap resamples, each refuter reporting one joint chi-square \
        statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportStructure::Explicit, crate::support::SupportValidation::Full],
    states: "Anomaly attribution on a explicit TemporalDag at validation full: the whole vector \
        of mean scores and per-component Shapley contributions is refitted by the same compiled \
        program on random row subsets (the held-out-population check of the fitted mechanisms) \
        and, under full, on bootstrap resamples, each refuter reporting one joint chi-square \
        statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::None],
    states: "Bayesian-bootstrap posterior of mechanism-change Shapley contributions on an \
        accepted TemporalDag unfolded to a lag-aligned static SCM, attributed exactly as a \
        supplied structure: the accepted record is the structure's provenance, not a different \
        graph.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::None],
    states: "Posterior mean of mechanism-change Shapley contributions on an explicit TemporalDag \
        unfolded to a lag-aligned static SCM.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportStructure::Accepted, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "GCM distribution-change Shapley, two time-range populations on an accepted \
        TemporalDag unfolded to a lag-aligned static SCM, attributed exactly as a supplied \
        structure: the accepted record is the structure's provenance, not a different graph.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporal,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "GCM distribution-change Shapley on an explicit TemporalDag unfolded to a lag-aligned \
        static SCM, two time-range populations.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    states: "A series is read on the lag-aligned design (the first rows repeat the first period) \
        and a contemporaneous edge of a template repeats in every period.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportInference::Bayesian],
    states: "The Bayesian row-weight posterior is held to its closed-form Dirichlet moments; \
        members that disagree keep their posteriors on their atoms and publish none.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportStructure::Accepted],
    states: "The anomaly scores and Shapley noise contributions on a TemporalAdmg (the template \
        unrolled over the window its longest lag spans), accepted (the record is the structure's \
        provenance, not a different graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportStructure::Explicit],
    states: "The anomaly scores and Shapley noise contributions on a TemporalAdmg (the template \
        unrolled over the window its longest lag spans), supplied.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Cheap],
    states: "Anomaly attribution on a TemporalAdmg (the template unrolled over the window its \
        longest lag spans) at validation cheap: the whole vector of mean scores and per-component \
        contributions is refitted by the same compiled program on random row subsets (the \
        held-out-population check of the fitted mechanisms) and, under full, on bootstrap \
        resamples, each refuter reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportValidation::Full],
    states: "Anomaly attribution on a TemporalAdmg (the template unrolled over the window its \
        longest lag spans) at validation full: the whole vector of mean scores and per-component \
        contributions is refitted by the same compiled program on random row subsets (the \
        held-out-population check of the fitted mechanisms) and, under full, on bootstrap \
        resamples, each refuter reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted],
    states: "The anomaly scores and Shapley noise contributions on a TemporalCpdag (member by \
        member over its temporal DAG completions), accepted (the record is the structure's \
        provenance, not a different graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Explicit],
    states: "The anomaly scores and Shapley noise contributions on a TemporalCpdag (member by \
        member over its temporal DAG completions), supplied.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportValidation::Cheap],
    states: "Anomaly attribution on a TemporalCpdag (member by member over its temporal DAG \
        completions) at validation cheap: the whole vector of mean scores and per-component \
        contributions is refitted by the same compiled program on random row subsets (the \
        held-out-population check of the fitted mechanisms) and, under full, on bootstrap \
        resamples, each refuter reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportValidation::Full],
    states: "Anomaly attribution on a TemporalCpdag (member by member over its temporal DAG \
        completions) at validation full: the whole vector of mean scores and per-component \
        contributions is refitted by the same compiled program on random row subsets (the \
        held-out-population check of the fitted mechanisms) and, under full, on bootstrap \
        resamples, each refuter reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted],
    states: "The anomaly scores and Shapley noise contributions on a TemporalPag (member by \
        member over its temporal MAG completions), accepted (the record is the structure's \
        provenance, not a different graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Explicit],
    states: "The anomaly scores and Shapley noise contributions on a TemporalPag (member by \
        member over its temporal MAG completions), supplied.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportValidation::Cheap],
    states: "Anomaly attribution on a TemporalPag (member by member over its temporal MAG \
        completions) at validation cheap: the whole vector of mean scores and per-component \
        contributions is refitted by the same compiled program on random row subsets (the \
        held-out-population check of the fitted mechanisms) and, under full, on bootstrap \
        resamples, each refuter reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::AnomalyAttribution, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportValidation::Full],
    states: "Anomaly attribution on a TemporalPag (member by member over its temporal MAG \
        completions) at validation full: the whole vector of mean scores and per-component \
        contributions is refitted by the same compiled program on random row subsets (the \
        held-out-population check of the fitted mechanisms) and, under full, on bootstrap \
        resamples, each refuter reporting one joint chi-square statistic.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportStructure::Accepted, crate::support::SupportValidation::None],
    states: "The mechanism-swap Shapley contributions to the change of the mean on a TemporalAdmg \
        (the template unrolled over the window its longest lag spans), accepted (the record is \
        the structure's provenance, not a different graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportStructure::Explicit, crate::support::SupportValidation::None],
    states: "The mechanism-swap Shapley contributions to the change of the mean on a TemporalAdmg \
        (the template unrolled over the window its longest lag spans), supplied.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Accepted, crate::support::SupportValidation::None],
    states: "The mechanism-swap Shapley contributions to the change of the mean on a \
        TemporalCpdag (member by member over its temporal DAG completions), accepted (the record \
        is the structure's provenance, not a different graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::TemporalCpdag, crate::support::SupportStructure::Explicit, crate::support::SupportValidation::None],
    states: "The mechanism-swap Shapley contributions to the change of the mean on a \
        TemporalCpdag (member by member over its temporal DAG completions), supplied.",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Accepted, crate::support::SupportValidation::None],
    states: "The mechanism-swap Shapley contributions to the change of the mean on a TemporalPag \
        (member by member over its temporal MAG completions), accepted (the record is the \
        structure's provenance, not a different graph).",
}

crate::support::statement! {
    operation: super::RouteCell::GcmTemporalClass,
    when: [crate::support::SupportQuery::ChangeAttribution, crate::support::SupportGraphClass::TemporalPag, crate::support::SupportStructure::Explicit, crate::support::SupportValidation::None],
    states: "The mechanism-swap Shapley contributions to the change of the mean on a TemporalPag \
        (member by member over its temporal MAG completions), supplied.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticMediationDag,
    when: [crate::support::SupportQuery::MediationEffect],
    states: "Indirect contrasts report total − direct (the total natural indirect effect) while \
        identification certifies the pure natural indirect effect; they coincide under the \
        no-interaction restriction, recorded as assumption mediation.no_interaction. The \
        identification claim is downgraded to IdentifiedUnderParametricRestrictions with the \
        mediation.linear_no_interaction restriction whenever mediation.linear runs.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticMediationDag,
    when: [crate::support::SupportQuery::NestedCounterfactualEffect],
    states: "Natural direct effect Y(active, M(control)) - Y(control, M(control)) on a supplied \
        or accepted DAG under the shared-exogenous linear-Gaussian route, point only. Validation \
        runs the functional refuter state: the placebo treatment (which removes the direct and \
        indirect paths the cross-world functional reads), the mediator placebo (which returns the \
        total effect), the cross-world sensitivity range, subset stability and, under full, the \
        placebo outcome and the bootstrap stability of the whole procedure. No interval is \
        published. The accepted-structure cell executes exactly as the supplied one; acceptance \
        does not establish the cross-world assumptions.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticMediationDag,
    when: [crate::support::SupportQuery::MediationEffect, crate::support::SupportInference::Bayesian],
    states: "Bayesian linear natural effects: mechanism posterior then natural-effect product. \
        Identifier path_specific.natural, estimator mediation.linear. Cheap/full run \
        refute_static_mediation. A shared coefficient prior assigned to both mechanisms is \
        refused.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticMediationDag,
    when: [crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportInference::Bayesian],
    states: "Same natural direct effect as the Frequentist cell: Y(active, M(control)) - \
        Y(control, M(control)) on the fixed Markovian DAG treatment -> mediator, treatment -> \
        outcome, mediator -> outcome. A shared coefficient prior, an unmapped prior artifact, or \
        an external power prior is refused by the mediation prior contract.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticMediationDag,
    when: [crate::support::SupportQuery::MediationEffect, crate::support::SupportInference::Frequentist],
    states: "Static complete-data DAG. Additive linear parent regressions with independent \
        disturbances and no treatment-mediator interaction; Direct/Mediated aliases denote \
        natural direct/indirect effects in this model. Identification is path-specific natural: a \
        treatment-induced intermediate covariate that is not listed as a mediator and starts both \
        a mediated and an unmediated directed path is a recanting witness, and the query is \
        refused as not identified (as are empty and truncated path sets). Cheap/full run a static \
        mediation-native suite: placebo mediator targets the indirect effect, RCC and subset \
        target the requested contrast. The Frequentist interval is the pairs-bootstrap SD \
        (se_bootstrap; se_analytic is NaN).",
}

crate::support::statement! {
    operation: super::RouteCell::StaticMediationDag,
    when: [crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportInference::Frequentist],
    states: "Natural direct effect Y(active, M(control)) - Y(control, M(control)) for the fixed \
        Markovian DAG treatment -> mediator, treatment -> outcome, mediator -> outcome under the \
        compatible linear-Gaussian SCM. The mediator's control-world value and both outcome \
        worlds are replayed from one abduced exogenous table. This is a point-only claim: no \
        sampling interval or repeated-sampling coverage is published.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticMediationDag,
    when: [crate::support::SupportQuery::NestedCounterfactualEffect, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "The published number is the posterior mean of that effect under the isotropic \
        conjugate Gaussian prior (the Study Bayesian conjugate configuration, including its prior \
        scale).",
}

#[cfg(test)]
#[path = "structural_tests.rs"]
mod tests;
