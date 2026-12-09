//! Fuzz the compiled-program and lowering boundaries of the facade: each arm builds one program
//! family's declaration from the bytes, compiles it through its public compile function and
//! evaluates the handle. The first byte picks the family.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]
#![allow(deprecated, reason = "the direct entries are the surfaces under test")]
#![allow(clippy::needless_range_loop, reason = "index loops mirror the probability-table laws")]

#[path = "../../../examples/rust/joint_panel_fixture.rs"]
mod panel_fixture;

#[path = "../common/invariants.rs"]
mod invariants;

use std::sync::Arc;

use antecedent::analysis::PropagationChain;
use antecedent::analysis::adaptive_inference::{
    AdaptiveDesignDeclaration, AdaptiveInferenceSession, AdaptiveRequest, AssignmentFamily,
    BoundarySidedness, DelayMechanism, InterimAnalysis, MonitoringStrategy, OutcomeAvailability,
    OutcomeStructure, PolicyEpoch, ProcedureCell, SpendingKind, StoppingRuleDeclaration,
    StoppingRuleKind, StoppingSpec,
};
use antecedent::analysis::cohort_decision::{
    CATE_FUNCTIONAL_ID, CohortBinding, CohortColumn, CohortDecisionSource, CohortOptions,
    ContrastDeclaration, FittedEffectModel, NativeCohortFit, fit_cohort_effect,
};
use antecedent::analysis::compiled_adaptive_interval::CompiledAdaptiveInterval;
use antecedent::analysis::compiled_cohort_interval::CompiledCohortInterval;
use antecedent::analysis::compiled_external_feedback::{
    CompiledExternalFeedbackFit, ExternalFeedbackFitRequest,
};
use antecedent::analysis::compiled_linear::CompiledLinearProgram;
use antecedent::analysis::compiled_transport_scenarios::CompiledTransportScenarios;
use antecedent::analysis::discovery_validation::{DiscoveryCheck, DiscoveryValidation};
use antecedent::analysis::joint_panel::declare_joint_panel_gaussian_restriction;
use antecedent::analysis::kernel_programs::chain_recovery::CompiledChainObservationRecovery;
use antecedent::analysis::kernel_programs::nested_markov::{
    CompiledNestedMarkovFisher, CompiledNestedMarkovPosterior, PosteriorStep,
};
use antecedent::analysis::preference_learning_programs::{
    CompiledPreferenceChoiceModel, CompiledPreferenceCompatibleSet, compile_choice_model,
    compile_choice_model_relearn, compile_compatible_set, compile_compatible_set_relearn,
};
use antecedent::analysis::propagation_chain::{
    ChainOpWire, ChainReading, ChainSourceWire, ChainStageWire, LawMeaning, StageKind,
    TableConstruction, compile_propagation_chain,
};
use antecedent::analysis::{EvidenceSearch, PreparedTransportScenarios};
use antecedent::discovery::{BackgroundKnowledge, DiscoverParams, MultiDatasetConstraints};
use antecedent::discovery_defaults::{DEFAULT_MAX_COND_SIZE, resolve_ci};
use antecedent::estimate::nested_markov_bayesian::{Options as SamplerOptions, Prior};
use antecedent::planner::lowered::ChainProgram;
use antecedent::{DiscoverySpec, RefuteSuite, Study, StudyBuilder};
use antecedent_core::{
    AverageEffectQuery, CausalSchemaBuilder, DistributionAvailability, EvidenceCatalog,
    EvidenceKind, EvidenceRegime, ExecutionContext, RegimeId, RegimeKind, SearchLimits,
    SemanticDigest, Value, VariableDomain, VariableId,
};
use antecedent_data::{SamplingRegularity, TabularData, TimeIndex, TimeSeriesData};
use antecedent_design::accepted_preferences::AcceptedPreferences;
use antecedent_design::choice_record::{
    BeliefSource, ChoiceOption, ChoiceRecord, ChoiceRecordSet, OptionBelief, Pooling,
};
use antecedent_design::preference_choice_model::ChoiceModelOptions;
use antecedent_design::preference_model::{
    Attribute, PreferenceExpr as P, PreferenceParameter, PreferenceSet, ValueModel,
};
use antecedent_design::preference_set_learning::SetLearningOptions;
use antecedent_estimate::ChainPatternLaw;
use antecedent_estimate::external_cyclic_fit::ExternalFitPolicy;
use antecedent_estimate::joint_panel::PanelInference;
use antecedent_estimate::nested_markov_binary::{
    AdmgDeclaration, FitOptions, NestedMarkovInput, Regime, RegimeCounts,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    InterventionAssignment, LawTolerance,
};
use antecedent_graph::{Admg, Dag, DenseNodeId, NodeRef, SelectionDiagram};
use antecedent_identify::panel_unrolled::{PanelNode, UnrolledPanelGraph, UnrolledPanelSpec};
use antecedent_identify::sid::scenarios::{
    ScenarioCoordinate, TransportScenario, TransportScenarioSet,
};
use antecedent_identify::{
    ChainPartial, ChainRecoveryDecision, ChainRecoveryQuery, ClassicalTransportQuery,
    decide_chain_recovery,
};
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_model::external_mechanism::{
    ExternalFeedbackSystem, ExternalFitParameter, SystemEquation,
};
use antecedent_model::nonlinear_equilibrium::{Activation, Clamp, Equation, RegimeRow};
use libfuzzer_sys::fuzz_target;

/// A cursor over the fuzz bytes whose reads never fail.
struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn byte(&mut self) -> u8 {
        match self.0.split_first() {
            Some((&b, rest)) => {
                self.0 = rest;
                b
            }
            None => 0,
        }
    }

    fn unit(&mut self) -> f64 {
        f64::from(self.byte()) / 255.0
    }

    fn count(&mut self, max: usize) -> usize {
        usize::from(self.byte()) % (max + 1)
    }

    fn flag(&mut self) -> bool {
        self.byte() & 1 == 1
    }

    fn seed(&mut self) -> u64 {
        (0..8).fold(0_u64, |acc, _| (acc << 8) | u64::from(self.byte()))
    }
}

/// A small deterministic stream the fixtures draw their rows from.
struct Lcg(u64);

impl Lcg {
    fn uniform(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0
    }

    fn normal(&mut self) -> f64 {
        let (u, w) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * w).cos()
    }
}

fn var(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// Run `body` on a thread with the stack the structure searches are written for.
fn on_large_stack(body: impl FnOnce() + Send + 'static) {
    if let Ok(handle) = std::thread::Builder::new().stack_size(32 * 1024 * 1024).spawn(body) {
        let _ = handle.join();
    }
}

// ---------------------------------------------------------------------------------------------
// Adaptive interval
// ---------------------------------------------------------------------------------------------

fn adaptive_interval(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let total = 60 + 3 * r.count(20);
    let sizes = [total / 3, 2 * total / 3, total];
    let effect = r.unit();
    let mut rng = Lcg(r.seed());
    let arms: Vec<u32> = (0..total).map(|unit| u32::from(unit % 2 == 1)).collect();
    let outcomes: Vec<Vec<f64>> =
        arms.iter().map(|&arm| vec![effect * f64::from(arm) + rng.normal()]).collect();
    let looks = sizes
        .iter()
        .map(|&n| InterimAnalysis {
            units_enrolled: u32::try_from(n).unwrap_or(u32::MAX),
            information_fraction: n as f64 / total as f64,
        })
        .collect();
    let available_at_look = (0..total)
        .map(|unit| sizes.iter().position(|&n| unit < n).and_then(|look| u32::try_from(look).ok()))
        .collect();
    let declaration = AdaptiveDesignDeclaration {
        label: "group_sequential".to_owned(),
        cell: ProcedureCell {
            assignment: AssignmentFamily::FixedRandomization,
            outcome: OutcomeStructure::SingleOutcome,
            monitoring: MonitoringStrategy::GroupSequential,
            stopping: StoppingRuleKind::Efficacy,
        },
        arm_labels: vec!["control".to_owned(), "treatment".to_owned()],
        assigned_arm: arms.clone(),
        policy_history: Some(vec![PolicyEpoch {
            first_unit: 0,
            policy_identity: SemanticDigest::from_bytes([16; 32]),
        }]),
        assignment_probabilities: Some(vec![vec![0.5, 0.5]; total]),
        exposure: Some(arms),
        availability: Some(OutcomeAvailability {
            available_at_look,
            delay: DelayMechanism::Immediate,
        }),
        outcomes,
        interim_analyses: Some(looks),
        stopping_rule: Some(StoppingRuleDeclaration {
            kind: StoppingRuleKind::Efficacy,
            spec: StoppingSpec::AlphaSpending {
                spending: SpendingKind::OBrienFlemingType,
                total_alpha: 0.05,
                sidedness: BoundarySidedness::TwoSidedSymmetric,
            },
            ended_by_rule: false,
        }),
        probability_floor: 0.5,
    };
    let Ok(session) = AdaptiveInferenceSession::prepare(declaration) else {
        return;
    };
    let (control_arm, treatment_arm) = if r.flag() { (0, 1) } else { (1, 0) };
    let request =
        AdaptiveRequest::GroupSequential { look: r.count(2) as u32, control_arm, treatment_arm };
    if let Ok(handle) = Study::compile_adaptive_interval(&session, request, "group-sequential") {
        let _ = CompiledAdaptiveInterval::execute(&handle, &ctx);
    }
}

// ---------------------------------------------------------------------------------------------
// Cohort interval
// ---------------------------------------------------------------------------------------------

fn cohort_wire(id: &str, role: &str, functional: &str, regime: &str) -> ScientificQuantityWire {
    ScientificQuantityWire {
        version: 1,
        variable_id: id.into(),
        variable_name: id.into(),
        role: role.into(),
        units: "unit".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn cohort_source(
    native: &NativeCohortFit,
    cohort_x: &[f64],
    ctx: &ExecutionContext,
) -> Option<CohortDecisionSource> {
    let model = FittedEffectModel::from_compact_export(native.export()).ok()?;
    let cohort = CohortBinding::new(
        "cohort",
        "target",
        (0..cohort_x.len()).map(|i| format!("r{i}")).collect(),
        vec!["x".into()],
        vec![CohortColumn::Numeric(cohort_x.to_vec())],
        CohortBinding::uniform_weights(cohort_x.len()).ok()?,
    )
    .ok()?;
    model.decision_source(&cohort, "unit", &CohortOptions::default(), ctx).ok()
}

fn cohort_interval(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let pairs = 40 + r.count(40);
    let mut rng = Lcg(r.seed());
    let (mut x, mut t, mut y) = (vec![], vec![], vec![]);
    for i in 0..pairs {
        let xi = 4.0 * rng.uniform() - 2.0;
        let ti = f64::from(u8::from(i % 2 == 0));
        let mean = 2.0 + xi + ti * (1.0 + 0.5 * xi);
        let noise = rng.uniform() - 0.5;
        for sign in [1.0, -1.0] {
            x.push(xi);
            t.push(ti);
            y.push(mean + sign * noise);
        }
    }
    let response = cohort_wire(
        "y",
        "outcome",
        CATE_FUNCTIONAL_ID,
        &ContrastDeclaration::regime_of("t", 1.0, 0.0),
    );
    let Ok(native) = fit_cohort_effect(
        &y,
        &t,
        &[x.as_slice()],
        &response,
        &[cohort_wire("x", "covariate", "mean", "observed")],
    ) else {
        return;
    };
    let cohort: Vec<f64> = x.iter().step_by(2).take(100).copied().collect();
    let Some(source) = cohort_source(&native, &cohort, &ctx) else {
        return;
    };
    let level = 0.8 + 0.19 * r.unit();
    if let Ok(handle) = Study::compile_cohort_interval(native, source, level) {
        let _ = CompiledCohortInterval::execute(&handle, &ctx);
    }
}

// ---------------------------------------------------------------------------------------------
// External feedback fit
// ---------------------------------------------------------------------------------------------

fn external_feedback_fit(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let equation = |id: &str, weights: Vec<f64>| SystemEquation::Builtin {
        equation: Equation {
            id: id.to_owned(),
            intercept: 0.0,
            weights,
            activation: Activation::Tanh,
            expression: None,
            parameters: vec![],
        },
    };
    let system = ExternalFeedbackSystem {
        equations: vec![equation("a", vec![0.0, 0.2]), equation("b", vec![0.1, 0.0])],
        noise_covariance: vec![1.0, 0.0, 0.0, 1.0],
    };
    let rows: Vec<RegimeRow> = (0..4 + r.count(8))
        .map(|_| {
            let level = 4.0 * r.unit() - 2.0;
            RegimeRow {
                values: vec![0.7 * level.tanh() + 0.2 * (r.unit() - 0.5), level],
                clamps: vec![Clamp { variable: 1, value: level }],
            }
        })
        .collect();
    let request = ExternalFeedbackFitRequest::new(
        system,
        vec![ExternalFitParameter::Intercept { equation: 0 }],
        rows,
        ExternalFitPolicy { max_iterations: 40, ..ExternalFitPolicy::default() },
    );
    if let Ok(handle) = Study::compile_external_feedback_fit(request) {
        let _ = CompiledExternalFeedbackFit::execute(&handle, None, &ctx);
    }
}

// ---------------------------------------------------------------------------------------------
// Linear program of a static study
// ---------------------------------------------------------------------------------------------

fn linear_study(r: &mut Reader) -> Option<Study> {
    let schema = CausalSchemaBuilder::new()
        .continuous("t")
        .treatment()
        .continuous("y")
        .outcome()
        .build()
        .ok()?;
    let rows = 8 + 2 * r.count(16);
    let mut rng = Lcg(r.seed());
    let treatment: Vec<f64> = (0..rows).map(|i| f64::from(u8::from(i % 2 == 1))).collect();
    let outcome: Vec<f64> = treatment.iter().map(|t| 1.0 + 2.0 * t + 0.3 * rng.normal()).collect();
    let data = TabularData::try_from_schema_f64(
        schema.clone(),
        [("t", treatment.as_slice()), ("y", outcome.as_slice())],
    )
    .ok()?;
    let graph = Dag::from_named_edges(&schema, &[("t", "y")]).ok()?;
    Study::tabular(data)
        .graph(graph)
        .query(AverageEffectQuery::binary_ate(var(0), var(1)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .ok()
}

fn compiled_linear(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let Some(study) = linear_study(r) else {
        return;
    };
    if let Ok(plan) = study.compile(&ctx)
        && let Some(program) = plan.compiled_linear_program()
    {
        let _ = CompiledLinearProgram::physical_operators(program);
        let _ = CompiledLinearProgram::source_digest(program);
    }
    if let Ok(prepared) = study.prepare(&ctx)
        && let Some(program) = prepared.compiled_linear_program()
    {
        let _ = CompiledLinearProgram::physical_operators(program);
    }
}

// ---------------------------------------------------------------------------------------------
// Transport scenarios
// ---------------------------------------------------------------------------------------------

const Z: u32 = 0;
const X: u32 = 1;
const Y: u32 = 2;

fn pr(p: f64, one: usize) -> f64 {
    if one == 1 { p } else { 1.0 - p }
}

fn binary_axis(variable: u32) -> DiscreteAxis {
    DiscreteAxis { variable: var(variable), values: Arc::from([Value::f64(0.0), Value::f64(1.0)]) }
}

fn scenario_regime(
    id: u32,
    population: &str,
    interventions: &[u32],
    measured: &[u32],
) -> Option<EvidenceRegime> {
    EvidenceRegime::try_new(
        RegimeId::from_raw(id),
        if interventions.is_empty() { RegimeKind::Observational } else { RegimeKind::Experimental },
        EvidenceKind::Available,
        interventions.iter().copied().map(var).collect::<Vec<_>>(),
        [],
        measured.iter().copied().map(var).collect::<Vec<_>>(),
        population,
        DistributionAvailability::Joint,
    )
    .ok()
}

fn prepared_scenarios(r: &mut Reader) -> Option<PreparedTransportScenarios> {
    let ctx = ExecutionContext::production_default(0);
    let mut p = || 0.1 + 0.8 * r.unit();
    let (pz, pu) = (p(), p());
    let px = [[p(), p()], [p(), p()]];
    let py = [[[p(), p()], [p(), p()]], [[p(), p()], [p(), p()]]];
    let target_pz = p();
    let mut experiment = Vec::new();
    for z in 0..2 {
        for y in 0..2 {
            let given: f64 = (0..2).map(|u| pr(pu, u) * py[1][z][u]).sum();
            experiment.push(pr(pz, z) * pr(given, y));
        }
    }
    let mut joint = Vec::new();
    for z in 0..2 {
        for x in 0..2 {
            for y in 0..2 {
                joint.push(
                    (0..2)
                        .map(|u| {
                            pr(target_pz, z) * pr(pu, u) * pr(px[z][u], x) * pr(py[x][z][u], y)
                        })
                        .sum::<f64>(),
                );
            }
        }
    }
    let data = ExactTransportData::try_new(
        vec![
            ExactDiscreteLaw::try_new(
                "source",
                RegimeId::from_raw(1),
                [InterventionAssignment::concrete(var(X), Value::f64(1.0))],
                vec![binary_axis(Z), binary_axis(Y)],
                experiment,
                "trial",
                LawTolerance::default(),
            )
            .ok()?,
            ExactDiscreteLaw::try_new(
                "target",
                RegimeId::from_raw(0),
                [],
                vec![binary_axis(Z), binary_axis(X), binary_axis(Y)],
                joint,
                "target",
                LawTolerance::default(),
            )
            .ok()?,
        ],
        1000,
    )
    .ok()?;
    let mut graph = Admg::with_variables(3);
    for (a, b) in [(Z, X), (Z, Y), (X, Y)] {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).ok()?;
    }
    graph.insert_bidirected(DenseNodeId::from_raw(X), DenseNodeId::from_raw(Y)).ok()?;
    let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from(vec![var(X)])).ok()?;
    let coordinates: Arc<[ScenarioCoordinate]> = [(Z, "z"), (X, "x"), (Y, "y")]
        .iter()
        .map(|(id, name)| ScenarioCoordinate {
            variable: var(*id),
            name: Arc::from(*name),
            domain: VariableDomain::Binary,
            unit: None,
        })
        .collect::<Vec<_>>()
        .into();
    let set = TransportScenarioSet::try_new(vec![TransportScenario {
        name: Arc::from("placement"),
        diagram,
        weight: None,
        coordinates,
    }])
    .ok()?;
    let catalog = EvidenceCatalog::try_new(
        [],
        vec![
            scenario_regime(1, "source", &[X], &[Z, Y])?,
            scenario_regime(0, "target", &[], &[Z, X, Y])?,
        ],
        [],
        None,
    )
    .ok()?;
    StudyBuilder::transport_scenarios(
        &set,
        ClassicalTransportQuery {
            outcomes: Arc::from([var(Y)]),
            treatments: Arc::from([var(X)]),
            source: Arc::from("source"),
            target: Arc::from("target"),
        },
        EvidenceSearch { catalog, budget: SearchLimits { operations: 100_000, depth: 256 } },
        data,
        Assignment::from_pairs([(var(X), Value::f64(1.0))]),
        ExactEvaluationLimits::default(),
        &ctx,
    )
    .ok()
}

fn transport_scenarios(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let Some(prepared) = prepared_scenarios(r) else {
        return;
    };
    let Ok(handle) = Study::compile_transport_scenarios(prepared) else {
        return;
    };
    if let Ok(run) = CompiledTransportScenarios::execute(&handle, &ctx) {
        let _ = CompiledTransportScenarios::export(&handle, &run);
    }
    let _ = CompiledTransportScenarios::estimate(&handle, &ctx);
}

// ---------------------------------------------------------------------------------------------
// Discovery validation
// ---------------------------------------------------------------------------------------------

fn discovery_validation(r: &mut Reader) {
    let n = 80 + r.count(60);
    let seed = r.seed();
    let selector = r.byte();
    let replicates = 2 + u32::from(r.byte() % 3);
    on_large_stack(move || {
        let ctx = ExecutionContext::production_default(0);
        let mut rng = Lcg(seed);
        let (mut x, mut y) = (vec![0.0; n], vec![0.0; n]);
        for t in 1..n {
            x[t] = rng.normal();
            y[t] = 0.8 * x[t - 1] + 0.2 * rng.normal();
        }
        let Ok(data) = TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())])
        else {
            return;
        };
        let Ok(series) = TimeSeriesData::try_new(
            data.storage().clone(),
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
        ) else {
            return;
        };
        let Ok(ci) = resolve_ci("parcorr", None) else {
            return;
        };
        let params = DiscoverParams {
            max_lag: 1,
            alpha: 0.1,
            fdr: None,
            ci,
            multi_dataset: MultiDatasetConstraints::default(),
            max_cond_size: DEFAULT_MAX_COND_SIZE,
            knowledge: BackgroundKnowledge::default(),
        };
        let Ok(study) = Study::series(series)
            .discovery(DiscoverySpec::pcmci(params, "parcorr"), vec![var(0), var(1)])
            .build()
        else {
            return;
        };
        let check = match selector % 3 {
            0 => DiscoveryCheck::BlockBootstrap { replicates, block_size: 10 },
            1 => DiscoveryCheck::Alpha { alphas: Arc::from([0.05, 0.1]) },
            _ => DiscoveryCheck::LagWindow { max_lags: Arc::from([1_u32, 2]) },
        };
        let validation: Result<DiscoveryValidation, _> = study.validate_discovery(check, &ctx);
        let _ = validation.map(|run| run.report().clone());
    });
}

// ---------------------------------------------------------------------------------------------
// Joint panel graph attempt
// ---------------------------------------------------------------------------------------------

fn joint_panel_attempt(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let data = panel_fixture::source_lag_zero();
    let mut request =
        panel_fixture::request_lag_zero(&data, PanelInference::Frequentist { draws: 0 });
    if r.flag() {
        request.target = declare_joint_panel_gaussian_restriction(&request.target);
    }
    let Ok(panel) = Study::prepare_joint_panel(data, request, &ctx) else {
        return;
    };
    let last = 23;
    let latent_confounding = if r.flag() {
        vec![(PanelNode::Channel { channel: 0, period: last }, PanelNode::Outcome(last))]
    } else {
        vec![]
    };
    let spec = UnrolledPanelSpec {
        periods: 24,
        channels: 2,
        contexts: 1,
        carryover_reach: r.count(2),
        outcome_persistence: r.flag(),
        history_feedback: r.flag(),
        latent_confounding,
        ..UnrolledPanelSpec::default()
    };
    let Ok(graph) = UnrolledPanelGraph::build(spec) else {
        return;
    };
    if let Ok(bound) = panel.with_unrolled_graph_attempt(&graph, &[last], &ctx) {
        let _ = bound.static_source_proof();
    }
}

// ---------------------------------------------------------------------------------------------
// Chain recovery
// ---------------------------------------------------------------------------------------------

/// The six-variable ordered-response graph and its query: `[X1, X2, R1, R2, X*1, X*2]`.
fn chain_graph(r: &mut Reader) -> Option<(Admg, ChainRecoveryQuery)> {
    let head = r.flag();
    let dependent = r.flag();
    let ids: [u32; 6] = [0, 1, 2, 3, 4, 5];
    let [x1, x2, r1, r2, p1, p2] = ids;
    let mut edges = vec![(x1, x2), (x1, p1), (r1, p1), (x2, p2), (r2, p2)];
    if head {
        edges.push((r2, r1));
        if dependent {
            edges.push((x2, r1));
        }
    } else {
        edges.push((r1, r2));
        if dependent {
            edges.push((x1, r2));
        }
    }
    let mut graph = Admg::empty();
    let mut dense = Vec::new();
    for raw in ids {
        dense.push(graph.add_node(NodeRef::Static(var(raw))).ok()?);
    }
    for (a, b) in edges {
        let _ = graph.insert_directed(dense[a as usize], dense[b as usize]);
    }
    let query = ChainRecoveryQuery {
        first: ChainPartial { variable: var(x1), response: var(r1), proxy: var(p1) },
        second: ChainPartial { variable: var(x2), response: var(r2), proxy: var(p2) },
    };
    Some((graph, query))
}

fn chain_recovery(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let Some((graph, query)) = chain_graph(r) else {
        return;
    };
    let Ok(ChainRecoveryDecision::Recovered(plan)) = decide_chain_recovery(&graph, &query, &ctx)
    else {
        return;
    };
    let weights: Vec<f64> = (0..8).map(|_| r.unit()).collect();
    let total: f64 = weights.iter().sum::<f64>() + 0.01;
    let cell = |i: usize| weights[i] / total;
    let neither = 1.0 - (0..8).map(cell).sum::<f64>();
    let Ok(law) = ChainPatternLaw::new(
        [[cell(0), cell(1)], [cell(2), cell(3)]],
        [cell(4), cell(5)],
        [cell(6), cell(7)],
        neither,
    ) else {
        return;
    };
    if let Ok(handle) = Study::compile_chain_observation_recovery(*plan, law, &ctx) {
        let _ = CompiledChainObservationRecovery::plan(&handle);
        let _ = CompiledChainObservationRecovery::evaluate(&handle, &ctx);
    }
}

// ---------------------------------------------------------------------------------------------
// Nested Markov
// ---------------------------------------------------------------------------------------------

fn nested_markov(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let cells: Vec<f64> = (0..16).map(|_| 1.0 + f64::from(r.byte())).collect();
    let input = NestedMarkovInput {
        graph: AdmgDeclaration::selected(),
        regimes: vec![RegimeCounts {
            regime: Regime::Observational,
            levels: vec![2, 2, 2, 2],
            cells,
        }],
    };
    let level = 0.8 + 0.19 * r.unit();
    if let Ok(handle) =
        Study::compile_nested_markov_fisher(input.clone(), FitOptions::default(), level, &ctx)
    {
        let _ = CompiledNestedMarkovFisher::fit(&handle, &ctx);
        invariants::checked(CompiledNestedMarkovFisher::measure(&handle, &ctx).map(|t| t.1));
    }
    let sampler = SamplerOptions {
        chains: 4,
        warmup: 64,
        draws: 256,
        max_proposals: 400_000,
        seed: r.seed(),
        credible_mass: 0.95,
    };
    if let Ok(handle) = Study::compile_nested_markov_posterior(
        input,
        FitOptions::default(),
        Prior::default(),
        sampler,
        &ctx,
    ) {
        let _ = CompiledNestedMarkovPosterior::fit(&handle, &ctx);
        nested_markov_chain_steps(r, &handle, &ctx);
    }
}

/// The checkpointed chain entries of the nested-Markov sampler: a genuine pending state, then
/// the same state with arbitrary identity and bytes, each delivered alone and merged with a
/// second delivery. Every outcome is a typed refusal or a step; the work request is at most one
/// chain per call and the payload read is bounded by the retained-state decoder's own cap.
fn nested_markov_chain_steps(
    r: &mut Reader,
    handle: &CompiledNestedMarkovPosterior,
    ctx: &ExecutionContext,
) {
    let implementation = [r.byte(); 32];
    let work = match r.byte() % 3 {
        0 => None,
        1 => Some(0),
        _ => Some(1),
    };
    let pending = match handle.advance(Some(1), &implementation, &[], ctx) {
        Ok(PosteriorStep::Pending(pending)) => Some(pending),
        _ => None,
    };
    let mut forged_bytes: Vec<u8> = r.0.iter().copied().take(256).collect();
    let mut identity: String =
        String::from_utf8_lossy(&r.0[r.0.len().min(256)..]).chars().take(64).collect();
    if let Some(pending) = &pending {
        let mut bytes = pending.bytes.clone();
        if let Some(slot) = bytes.get_mut(usize::from(r.byte()) % pending.bytes.len().max(1)) {
            *slot ^= r.byte() | 1;
        }
        let _ = handle.advance(work, &implementation, &[(&bytes, &pending.identity)], ctx);
        let _ = handle.advance_measured(
            work,
            &implementation,
            &[(&pending.bytes, &pending.identity), (&bytes, &pending.identity)],
            ctx,
        );
        forged_bytes.extend_from_slice(&pending.bytes[..pending.bytes.len().min(64)]);
        identity.push_str(&pending.identity);
    }
    let _ = handle.advance_measured(work, &implementation, &[(&forged_bytes, &identity)], ctx);
    let _ = handle.advance(work, &implementation, &[(&forged_bytes, &identity)], ctx);
}

// ---------------------------------------------------------------------------------------------
// Preference learning
// ---------------------------------------------------------------------------------------------

fn rate_model() -> ValueModel {
    ValueModel {
        attributes: vec![
            Attribute { id: "x0".into(), units: "unit_0".into() },
            Attribute { id: "x1".into(), units: "unit_1".into() },
        ],
        preferences: PreferenceSet::new(
            vec![PreferenceParameter {
                id: "t0".into(),
                units: "utility/unit".into(),
                lower: -4.0,
                upper: 4.0,
                assumption_id: "declared_t0".into(),
            }],
            vec![],
        ),
        value: P::sum(P::Attribute(0), P::product(P::Parameter(0), P::Attribute(1))),
        utility_units: "utility".into(),
    }
}

fn choice_record(id: &str, options: &[(&str, [f64; 2])], chosen: &str) -> ChoiceRecord {
    ChoiceRecord {
        id: id.into(),
        decider: "d".into(),
        options: options
            .iter()
            .map(|(option, means)| ChoiceOption {
                id: (*option).into(),
                belief: OptionBelief::Means(means.to_vec()),
            })
            .collect(),
        chosen: chosen.into(),
        belief_source: BeliefSource::RecordedForecast { source_id: "forecast".into() },
        observation_rows: vec![format!("{id}#row")],
    }
}

fn preference_learning(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let model = rate_model();
    let records = |pooling: Pooling, r: &mut Reader| ChoiceRecordSet {
        attributes: model.attributes.clone(),
        population: "decision makers".into(),
        records: (0..2 + r.count(4))
            .map(|k| {
                let (low, high) = (4.0 * r.unit(), 4.0 * r.unit());
                let chosen = if r.flag() { "a" } else { "b" };
                choice_record(&format!("r{k}"), &[("a", [0.0, low]), ("b", [high, 0.0])], chosen)
            })
            .collect(),
        pooling,
    };
    let per_decider = records(Pooling::PerDecider, r);
    let pooled =
        records(Pooling::Pooled { assumption_id: "assumption.shared_preferences".into() }, r);
    let options = SetLearningOptions::default();
    if let Ok(program) = compile_compatible_set(model.clone(), per_decider.clone(), options, &ctx) {
        let _ = CompiledPreferenceCompatibleSet::execute(&program, &ctx);
        let _ = CompiledPreferenceCompatibleSet::accept(&program, Some("d"), &ctx);
    }
    if let Ok(declared) = AcceptedPreferences::declared(model.clone())
        && let Ok(program) = compile_compatible_set_relearn(declared, per_decider, options, &ctx)
    {
        let _ = CompiledPreferenceCompatibleSet::accept(&program, Some("d"), &ctx);
    }
    let choice_options = ChoiceModelOptions {
        n_draws: 64 + r.count(64),
        seed: r.seed(),
        ..ChoiceModelOptions::default()
    };
    if let Ok(program) = compile_choice_model(model.clone(), pooled.clone(), choice_options, &ctx) {
        let _ = CompiledPreferenceChoiceModel::execute(&program, &ctx);
        let _ = CompiledPreferenceChoiceModel::accept(&program, None, &ctx);
    }
    if let Ok(declared) = AcceptedPreferences::declared(model)
        && let Ok(program) = compile_choice_model_relearn(declared, pooled, choice_options, &ctx)
    {
        let _ = CompiledPreferenceChoiceModel::accept(&program, None, &ctx);
    }
}

// ---------------------------------------------------------------------------------------------
// Propagation chain program
// ---------------------------------------------------------------------------------------------

fn chain_program(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let draws: Vec<f64> = (0..3 + r.count(5)).map(|_| r.unit()).collect();
    let draft = PropagationChain::draft(
        TableConstruction::JointDraws,
        ChainReading::AssumptionEnvelope,
        "answer",
        vec![
            ChainSourceWire::draws("estimate", LawMeaning::Sampling, "table", &draws),
            ChainSourceWire::interval("bias", 0.0, r.unit()),
        ],
        vec![ChainStageWire::new(
            "answer",
            StageKind::DerivedQuantity,
            &["estimate", "bias"],
            ChainOpWire::binary("sum"),
        )],
    )
    .with_output_quantity(ScientificQuantityWire {
        version: 1,
        variable_id: "study.estimate_plus_bias".into(),
        variable_name: "Estimate plus bias".into(),
        role: "outcome".into(),
        units: "points".into(),
        population_id: "target".into(),
        regime_id: "observed".into(),
        horizon: 1,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    });
    let Ok(plan) = compile_propagation_chain(draft, &ctx) else {
        return;
    };
    if let Some(program) = plan.lowered().propagation_chain() {
        let _ = ChainProgram::plan(program);
        let _ = ChainProgram::draft(program);
        let _ = ChainProgram::declaration_identity(program);
        let _ = ChainProgram::dependents_of(program, "estimate");
        let _ = ChainProgram::deferred(program);
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&tag, rest)) = data.split_first() else {
        return;
    };
    let mut r = Reader(rest);
    match tag % 13 {
        0 => adaptive_interval(&mut r),
        1 => cohort_interval(&mut r),
        2 => external_feedback_fit(&mut r),
        3 => compiled_linear(&mut r),
        4 => transport_scenarios(&mut r),
        5 => discovery_validation(&mut r),
        6 => joint_panel_attempt(&mut r),
        7 => chain_recovery(&mut r),
        8 => nested_markov(&mut r),
        9 => preference_learning(&mut r),
        10 => chain_program(&mut r),
        11 => compiled_linear(&mut r),
        _ => preference_learning(&mut r),
    }
});
