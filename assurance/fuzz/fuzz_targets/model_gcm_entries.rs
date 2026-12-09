//! Fuzz the model, GCM, cyclic-system, identification and propagation entry points. The first
//! byte picks one entry; the remainder is decoded (never failing) into small tables, graphs,
//! parameters or wire bytes for that entry, and every call accepts the input or returns its typed
//! refusal.
//!
//! Results with a cheap contractual invariant are asserted through `invariants`; the other
//! discarded results carry none, so for them this target checks the absence of panics and undefined
//! behaviour only.
#![no_main]
#![allow(deprecated, reason = "the direct entries are the surfaces under test")]

#[path = "../common/invariants.rs"]
mod invariants;

use std::sync::Arc;

use antecedent::analysis::discretized_composition::PreparedDiscretizedComposition;
use antecedent::analysis::graph_imputation::{
    CompiledGraphImputation, GraphImputationPoint, GraphImputationSpec, GraphImputationSupport,
};
use antecedent::analysis::recovery_chain::{
    ChainPartial, ChainPatternLaw, ChainRecoveryDecision, ChainRecoveryQuery, RecoveryChain,
};
use antecedent::counterfactual_id::{
    CounterfactualIdOptions, PreparedCounterfactualId, prepare_counterfactual_id,
};
use antecedent::cross_world::{CrossWorldOptions, evaluate_cross_world_effect};
use antecedent::gcm::{self, FittedGcm, GraphFalsificationConfig};
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource,
    PreparedMechanismComposition, StudyBuilder,
};
use antecedent_attribution::intrinsic_influence::{
    IntrinsicInfluenceQuery, NoiseIndependence, intrinsic_influence_with_temporal_runs,
};
use antecedent_contract::{
    InputAlignment, InputRole, MechanismDeclaration, MechanismOriginKind, PropagationDependence,
    PropagationInput, PropagationOperation, PropagationRequest, QuantityRole, RequestedReading,
    ScientificQuantity,
};
use antecedent_core::{
    CausalRng, CounterfactualEventQuery, CrossWorldQuery, ExecutionContext, RegimeId, Value,
    VariableId,
};
use antecedent_data::{ImputationSpec, TabularData};
use antecedent_discovery::{DiscoveryWorkspace, Pcmci};
use antecedent_estimate::external_cyclic_fit::ExternalFitPolicy;
use antecedent_expr::{DiscreteAxis, ExactDiscreteLaw, InterventionAssignment, LawTolerance};
use antecedent_graph::{Admg, Dag, DenseNodeId, NodeRef};
use antecedent_io::cyclic_family_artifact::CyclicFamilyRequest;
use antecedent_io::cyclic_system_artifact::CyclicExecutionRequest;
use antecedent_io::joint_law_propagation_artifact::PropagationRequestWire;
use antecedent_io::scenario_covariance_artifact::{
    CovarianceSpec, ScenarioCovarianceConsumeLimits,
};
use antecedent_io_core::pag_identification::{PagIdentificationArtifact, PagIdentificationProblem};
use antecedent_io_core::{EndpointWire, MarkedEdgeWire, PagWire};
use antecedent_model::compose::{
    ComposedLinearGaussian, ComposedModelSpec, Domain, MechanismContext, MechanismDescriptor,
    MechanismForm, MechanismOrigin, MechanismProvenance, ParentBinding, PosteriorDependence,
};
use antecedent_model::discretized_scm::{
    DiscreteArm, DiscreteContrast, DiscretizationMethod, DiscretizationPlan,
    DiscretizedLinearGaussian,
};
use antecedent_model::external_mechanism::{
    ExternalFeedbackSystem, ExternalFitParameter, SystemEquation,
};
use antecedent_model::local_cyclic::{LocalCyclicMechanism, LocalCyclicModel, LocalCyclicPolicy};
use antecedent_model::nonlinear_equilibrium::{
    Activation, Clamp, Equation, EquilibriumError, RegimeRow,
};
use antecedent_model::{KdeDoSampler, MechanismWorkspace, ModelEvaluator, ModelView, NoiseTable};
use antecedent_validate::SyntheticNullCalibration;
use libfuzzer_sys::fuzz_target;

/// A cursor over the fuzz bytes whose reads never fail.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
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

    /// A value in a modest range with frequent non-finite, zero and negative values.
    fn wild(&mut self) -> f64 {
        match self.byte() % 12 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => -1.0,
            5 => 1e300,
            6 => f64::MIN_POSITIVE,
            _ => f64::from(self.byte()) / 16.0 - 2.0,
        }
    }

    /// A well-behaved value in `[-2, 2]`, occasionally a wild one.
    fn coef(&mut self) -> f64 {
        if self.byte().is_multiple_of(16) { self.wild() } else { 4.0 * self.unit() - 2.0 }
    }

    /// A positive scale in `[0.2, 2.2]`, occasionally a wild one.
    fn scale(&mut self) -> f64 {
        if self.byte().is_multiple_of(16) { self.wild() } else { 0.2 + 2.0 * self.unit() }
    }

    fn count(&mut self, max: usize) -> usize {
        usize::from(self.byte()) % (max + 1)
    }

    fn flag(&mut self) -> bool {
        self.byte() & 1 == 1
    }

    fn units(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.unit()).collect()
    }

    fn bits(&mut self, n: usize) -> Vec<u64> {
        (0..n).map(|_| self.wild().to_bits()).collect()
    }

    fn rest(&self) -> &'a [u8] {
        self.0
    }
}

fn context() -> ExecutionContext {
    ExecutionContext::production_default(0)
}

fn var(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn node(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

// ---------------------------------------------------------------------------------------------
// Small tables and graphs
// ---------------------------------------------------------------------------------------------

/// `n_cols` columns of `rows` values, each a noisy copy of the previous one.
fn chain_columns(r: &mut Reader, n_cols: usize, rows: usize) -> Vec<Vec<f64>> {
    let mut cols: Vec<Vec<f64>> = Vec::new();
    for _ in 0..n_cols {
        let col: Vec<f64> = (0..rows)
            .map(|i| {
                let noise =
                    if r.byte().is_multiple_of(32) { r.wild() } else { 2.0 * r.unit() - 1.0 };
                match cols.last() {
                    Some(prev) => 0.8 * prev.get(i).copied().unwrap_or(0.0) + 0.5 * noise,
                    None => noise,
                }
            })
            .collect();
        cols.push(col);
    }
    cols
}

fn table(cols: &[Vec<f64>]) -> Option<TabularData> {
    let named: Vec<(String, &[f64])> =
        cols.iter().enumerate().map(|(i, c)| (format!("v{i}"), c.as_slice())).collect();
    TabularData::from_f64_columns(named.iter().map(|(n, c)| (n.as_str(), *c))).ok()
}

fn chain_dag() -> Dag {
    let mut dag = Dag::with_variables(3);
    for (a, b) in [(0, 1), (1, 2)] {
        let _ = dag.insert_directed(node(a), node(b));
    }
    dag
}

fn triangle_dag() -> Dag {
    let mut dag = Dag::with_variables(3);
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        let _ = dag.insert_directed(node(a), node(b));
    }
    dag
}

/// A three-variable chain table, its graph and the standard mechanisms fitted to it.
fn fitted_chain(r: &mut Reader) -> Option<(Dag, TabularData, FittedGcm)> {
    let rows = 8 + r.count(8);
    let data = table(&chain_columns(r, 3, rows))?;
    let dag = chain_dag();
    let fitted = gcm::fit_gcm(dag.clone(), &data).ok()?;
    Some((dag, data, fitted))
}

// ---------------------------------------------------------------------------------------------
// Counterfactual identification and cross-world contrast
// ---------------------------------------------------------------------------------------------

fn counterfactual_id(r: &mut Reader) {
    let ctx = context();
    let mut admg = Admg::with_variables(3);
    let _ = admg.insert_directed(node(0), node(1));
    let _ = admg.insert_directed(node(1), node(2));
    let _ = admg.insert_bidirected(node(0), node(2));
    let Ok(query) = CounterfactualEventQuery::effect_on_treated(
        var(0),
        1.0,
        0.0,
        var(2),
        f64::from(r.byte() & 1),
    ) else {
        return;
    };
    let names = vec!["x".to_owned(), "m".to_owned(), "y".to_owned()];
    let Ok(prepared) = prepare_counterfactual_id(
        admg,
        names,
        vec![vec![0.0, 1.0]; 3],
        &query,
        CounterfactualIdOptions::default(),
        &ctx,
    ) else {
        return;
    };
    let mut weights: Vec<f64> = r.units(8).into_iter().map(|w| w + 0.01).collect();
    if r.flag() {
        weights[2] = 0.0;
        weights[3] = 0.0;
    }
    let total: f64 = weights.iter().sum();
    let probabilities: Vec<f64> = weights.iter().map(|w| w / total).collect();
    let axes: Vec<DiscreteAxis> = (0..3)
        .map(|i| DiscreteAxis {
            variable: var(i),
            values: vec![Value::f64(0.0), Value::f64(1.0)].into(),
        })
        .collect();
    let Ok(law) = ExactDiscreteLaw::try_new(
        "target",
        RegimeId::from_raw(0),
        Vec::<InterventionAssignment>::new(),
        axes,
        probabilities,
        "unit",
        LawTolerance::default(),
    ) else {
        return;
    };
    invariants::checked(PreparedCounterfactualId::evaluate(&prepared, &law, &ctx));
}

fn cross_world(r: &mut Reader) {
    let ctx = context();
    let rows = 8 + r.count(8);
    let Some(data) = table(&chain_columns(r, 3, rows)) else {
        return;
    };
    let all = [(var(0), var(1)), (var(0), var(2)), (var(1), var(2))];
    let chosen: Vec<(VariableId, VariableId)> = all.iter().copied().filter(|_| r.flag()).collect();
    let control = r.unit();
    let active = if r.byte().is_multiple_of(8) { r.wild() } else { 1.0 + r.unit() };
    let Ok(query) = CrossWorldQuery::path_specific(var(0), var(2), control, active, &all, &chosen)
    else {
        return;
    };
    let _ = evaluate_cross_world_effect(
        triangle_dag(),
        &data,
        &query,
        CrossWorldOptions::default(),
        &ctx,
    );
}

// ---------------------------------------------------------------------------------------------
// Cyclic system and family requests, local cyclic callbacks, external feedback
// ---------------------------------------------------------------------------------------------

fn cyclic_system(r: &mut Reader) {
    let body = r.rest();
    if body.len() > 8192 {
        return;
    }
    if let Ok(request) = serde_json::from_slice::<CyclicExecutionRequest>(body) {
        let _ = CyclicExecutionRequest::execute(&request, &context());
    }
}

fn cyclic_family(r: &mut Reader) {
    let body = r.rest();
    if body.len() > 8192 {
        return;
    }
    if let Ok(request) = serde_json::from_slice::<CyclicFamilyRequest>(body) {
        let _ = CyclicFamilyRequest::execute(&request, &context());
    }
}

/// A smooth one-input callback with its derivative.
struct Smooth {
    id: String,
    reads: Vec<usize>,
    gain: f64,
    scale: f64,
    offset: f64,
}

impl LocalCyclicMechanism for Smooth {
    fn id(&self) -> &str {
        &self.id
    }

    fn reads(&self) -> &[usize] {
        &self.reads
    }

    fn evaluate(&self, inputs: &[f64]) -> Result<(f64, Vec<f64>), EquilibriumError> {
        let x = inputs.first().copied().unwrap_or(0.0);
        let t = (self.gain * x).tanh();
        Ok((self.offset + self.scale * t, vec![self.scale * self.gain * (1.0 - t * t)]))
    }
}

fn local_cyclic(r: &mut Reader) {
    let ctx = context();
    let n = 2 + r.count(1);
    let mut mechanisms: Vec<Box<dyn LocalCyclicMechanism>> = Vec::new();
    for i in 0..n {
        let read = if r.byte().is_multiple_of(16) { r.count(n) } else { (i + 1) % n };
        mechanisms.push(Box::new(Smooth {
            id: format!("m{i}"),
            reads: vec![read],
            gain: 2.0 * r.unit(),
            scale: r.unit() - 0.5,
            offset: r.unit() - 0.5,
        }));
    }
    let model = LocalCyclicModel { mechanisms };
    let noise: Vec<f64> = (0..n).map(|_| r.unit() - 0.5).collect();
    let initial: Vec<f64> = (0..n).map(|_| r.unit() - 0.5).collect();
    let clamps = if r.flag() {
        vec![Clamp { variable: r.count(n), value: r.unit() - 0.5 }]
    } else {
        Vec::new()
    };
    let policy = LocalCyclicPolicy {
        tolerance: 1e-12 + 1e-4 * r.unit(),
        max_iterations: 1 + r.count(63),
        max_evaluations: 16 + 8 * r.count(60),
    };
    let _ = LocalCyclicModel::solve(&model, &noise, &clamps, &initial, policy, &ctx);
    let _ = LocalCyclicModel::abduce(&model, &initial, policy, &ctx);
}

fn external_feedback(r: &mut Reader) {
    let ctx = context();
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
    let policy = ExternalFitPolicy { max_iterations: 20, ..ExternalFitPolicy::default() };
    let _ = antecedent::estimate::external_cyclic_fit::fit_external_feedback(
        &system,
        None,
        &[ExternalFitParameter::Intercept { equation: 0 }],
        &rows,
        policy,
        &ctx,
    );
}

// ---------------------------------------------------------------------------------------------
// PAG identification and discovery validation
// ---------------------------------------------------------------------------------------------

fn endpoint(byte: u8) -> EndpointWire {
    match byte % 4 {
        0 => EndpointWire::Tail,
        1 => EndpointWire::Arrow,
        2 => EndpointWire::Circle,
        _ => EndpointWire::Conflict,
    }
}

fn subset(n: u32, mask: u8) -> Vec<u32> {
    (0..n).filter(|i| ((mask >> i) & 1) == 1).collect()
}

fn pag_identification(r: &mut Reader) {
    let ctx = context();
    let n = 2 + u32::from(r.byte() % 3);
    let edges: Vec<MarkedEdgeWire> = (0..r.count(5))
        .map(|_| MarkedEdgeWire {
            a: u32::from(r.byte()) % n,
            b: u32::from(r.byte()) % n,
            at_a: endpoint(r.byte()),
            at_b: endpoint(r.byte()),
        })
        .collect();
    let problem = PagIdentificationProblem {
        graph: PagWire { node_count: n, edges },
        names: (0..n).map(|i| format!("v{i}")).collect(),
        actions: subset(n, r.byte()),
        outcomes: subset(n, r.byte()),
        given: subset(n, r.byte()),
        population: "pop".to_owned(),
    };
    let _ = PagIdentificationArtifact::execute(problem.clone(), &ctx);
    let _ = PagIdentificationArtifact::execute_retaining_stop(problem, &ctx);
}

fn synthetic_null(r: &mut Reader) {
    let ctx = context();
    let calibration = SyntheticNullCalibration::new(
        Pcmci::new(),
        0.01 + 0.2 * r.unit(),
        1 + u32::from(r.byte() % 2),
        8 + r.count(24),
        2 + r.count(1),
    );
    let mut workspace = DiscoveryWorkspace::default();
    let _ = SyntheticNullCalibration::run(&calibration, &mut workspace, &ctx);
}

// ---------------------------------------------------------------------------------------------
// Discretized linear-Gaussian composition
// ---------------------------------------------------------------------------------------------

fn binding(variable: &str) -> ParentBinding {
    ParentBinding {
        variable: variable.into(),
        units: "u".into(),
        transform: "identity".into(),
        domain: Domain::Real,
    }
}

fn linear_descriptor(
    variable: &str,
    intercept: f64,
    sigma: f64,
    parents: &[(&str, f64)],
) -> MechanismDescriptor {
    MechanismDescriptor {
        variable: variable.into(),
        form: MechanismForm::LinearGaussian {
            intercept,
            sigma,
            coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        },
        parents: parents.iter().map(|(p, _)| binding(p)).collect(),
        conditioning_set: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
        output_units: "u".into(),
        output_transform: "identity".into(),
        output_support: Domain::Real,
        context: MechanismContext { population: "pop".into(), regime: "observational".into() },
        provenance: MechanismProvenance {
            origin: MechanismOrigin::Fitted,
            artifact_id: format!("fit:{variable}"),
            evidence_id: format!("data:{variable}"),
        },
        latents: Vec::new(),
        uncertainty: None,
    }
}

/// The coefficients of `X -> M -> Y` (with `X -> Y`) or of `X -> Y` alone.
struct ChainNumbers {
    mediated: bool,
    x: (f64, f64),
    m: (f64, f64, f64),
    y: (f64, f64, f64, f64),
}

impl ChainNumbers {
    fn read(r: &mut Reader) -> Self {
        Self {
            mediated: r.flag(),
            x: (r.coef(), r.scale()),
            m: (r.coef(), r.scale(), r.coef()),
            y: (r.coef(), r.scale(), r.coef(), r.coef()),
        }
    }
}

fn model_spec(numbers: &ChainNumbers) -> ComposedModelSpec {
    let mut mechanisms = vec![linear_descriptor("X", numbers.x.0, numbers.x.1, &[])];
    if numbers.mediated {
        mechanisms.push(linear_descriptor("M", numbers.m.0, numbers.m.1, &[("X", numbers.m.2)]));
        mechanisms.push(linear_descriptor(
            "Y",
            numbers.y.0,
            numbers.y.1,
            &[("X", numbers.y.2), ("M", numbers.y.3)],
        ));
    } else {
        mechanisms.push(linear_descriptor("Y", numbers.y.0, numbers.y.1, &[("X", numbers.y.2)]));
    }
    let mut edges = Vec::new();
    for mechanism in &mechanisms {
        for parent in &mechanism.parents {
            edges.push((parent.variable.clone(), mechanism.variable.clone()));
        }
    }
    ComposedModelSpec {
        target: MechanismContext { population: "pop".into(), regime: "observational".into() },
        mechanisms,
        edges,
        invariances: Vec::new(),
        selection_diagrams: Vec::new(),
        dependence: PosteriorDependence::Unknown,
        admit_declared_mechanisms: false,
    }
}

fn contrast_of(r: &mut Reader, levels: usize) -> DiscreteContrast {
    let high = r.count(levels);
    let low = r.count(levels);
    let weight = if r.byte().is_multiple_of(16) { r.wild() } else { 1.0 };
    DiscreteContrast {
        outcome: "Y".into(),
        arms: vec![
            DiscreteArm { weight, interventions: vec![("X".into(), high)] },
            DiscreteArm { weight: -weight, interventions: vec![("X".into(), low)] },
        ],
    }
}

fn discretized_model(r: &mut Reader) {
    let ctx = context();
    let numbers = ChainNumbers::read(r);
    let spec = model_spec(&numbers);
    let levels = 2 + r.count(3);
    let names: Vec<String> = spec.mechanisms.iter().map(|m| m.variable.clone()).collect();
    let plan =
        DiscretizationPlan::uniform(DiscretizationMethod::EqualProbabilityQuantile, &names, levels);
    let contrast = contrast_of(r, levels);
    if let Ok(bridge) = DiscretizedLinearGaussian::from_spec(&spec, &plan, &ctx) {
        invariants::checked(DiscretizedLinearGaussian::mean_contrast(&bridge, &contrast, &ctx));
    }
    if let Ok(model) = ComposedLinearGaussian::compile(&spec) {
        let _ = DiscretizedLinearGaussian::new(&model, &plan, &ctx);
    }
}

fn quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: match variable {
            "X" => QuantityRole::Treatment,
            "M" => QuantityRole::Mediator,
            "Y" => QuantityRole::Outcome,
            _ => QuantityRole::Covariate,
        },
        units: "u".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn linear_input(
    variable: &str,
    intercept: f64,
    sigma: f64,
    parents: &[(&str, f64)],
) -> MechanismInput {
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity(variable),
            parents: parents.iter().map(|(p, _)| quantity(p)).collect(),
            conditioning_variable_ids: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: format!("fit:{variable}"),
            evidence_id: format!("data:{variable}"),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::FittedLinear {
            intercept,
            sigma,
            coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        },
        output_support: Domain::Real,
        parent_domains: parents.iter().map(|(p, _)| ((*p).to_owned(), Domain::Real)).collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn discretized_facade(r: &mut Reader) {
    let ctx = context();
    let numbers = ChainNumbers::read(r);
    let mut mechanisms = vec![linear_input("X", numbers.x.0, numbers.x.1, &[])];
    if numbers.mediated {
        mechanisms.push(linear_input("M", numbers.m.0, numbers.m.1, &[("X", numbers.m.2)]));
        mechanisms.push(linear_input(
            "Y",
            numbers.y.0,
            numbers.y.1,
            &[("X", numbers.y.2), ("M", numbers.y.3)],
        ));
    } else {
        mechanisms.push(linear_input("Y", numbers.y.0, numbers.y.1, &[("X", numbers.y.2)]));
    }
    let mut edges = Vec::new();
    for mechanism in &mechanisms {
        for parent in &mechanism.declaration.parents {
            edges.push((
                parent.variable_id.clone(),
                mechanism.declaration.output.variable_id.clone(),
            ));
        }
    }
    let request = MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        mechanisms,
        edges,
        admissions: Vec::new(),
        dependence: DependenceInput::Unknown,
        admit_declared_mechanisms: false,
    };
    let Ok(prepared) = StudyBuilder::mechanism_composition(request, &ctx) else {
        return;
    };
    let levels = 2 + r.count(3);
    let plan = DiscretizationPlan::uniform(
        DiscretizationMethod::EqualProbabilityQuantile,
        PreparedMechanismComposition::variables(&prepared),
        levels,
    );
    let Ok(bridged) = PreparedMechanismComposition::discretize(&prepared, &plan, &ctx) else {
        return;
    };
    let contrast = contrast_of(r, levels);
    invariants::checked(PreparedDiscretizedComposition::mean_contrast(&bridged, &contrast, &ctx));
}

// ---------------------------------------------------------------------------------------------
// Fitted-model attribution, simulation and falsification
// ---------------------------------------------------------------------------------------------

fn model_arrow_strengths(r: &mut Reader) {
    if let Some((_, _, fitted)) = fitted_chain(r) {
        let _ = gcm::arrow_strengths(&fitted.model);
    }
}

fn model_attribution(r: &mut Reader) {
    let ctx = context();
    let Some((_, data, fitted)) = fitted_chain(r) else {
        return;
    };
    let _ = gcm::path_decompose(&fitted.model, &[var(0)], var(2), 4, 4, &ctx);
    let mut query = IntrinsicInfluenceQuery::new(var(2)).with_simulation(8, 4, 2);
    query.seed = u64::from(r.byte());
    let _ = intrinsic_influence_with_temporal_runs(
        &fitted.model,
        NoiseIndependence::Declared,
        Some(&data),
        &query,
        None,
        None,
        &ctx,
    );
}

fn model_simulation(r: &mut Reader) {
    let ctx = context();
    let Some((_, data, fitted)) = fitted_chain(r) else {
        return;
    };
    let mut rng = CausalRng::from_seed(u64::from(r.byte()));
    let mut workspace = MechanismWorkspace::default();
    let sampler = KdeDoSampler::new(var(2));
    let draws = 1 + r.count(15);
    let _ =
        KdeDoSampler::sample(&sampler, &fitted.model, &[], draws, &mut rng, &mut workspace, &ctx);
    let evaluator = ModelEvaluator { alpha: 0.05, n_permutations: 4, seed: u64::from(r.byte()) };
    let _ = ModelEvaluator::evaluate(&evaluator, &fitted.model, &data, &ctx);
}

fn model_noise(r: &mut Reader) {
    let ctx = context();
    let Some((_, _, fitted)) = fitted_chain(r) else {
        return;
    };
    let view = ModelView::observational(&fitted.model);
    let n_rows = 1 + r.count(7);
    if let Ok(mut noise) = NoiseTable::sample(&view, n_rows, &ctx) {
        let nodes: Vec<DenseNodeId> = (0..3).filter(|_| r.flag()).map(node).collect();
        let _ = NoiseTable::randomize(&mut noise, &view, &nodes, u64::from(r.byte()), &ctx);
    }
    let mut rng = CausalRng::from_seed(u64::from(r.byte()));
    let mut workspace = MechanismWorkspace::default();
    let _ = gcm::sample_observational(&fitted.model, n_rows, &mut rng, &mut workspace, &ctx);
}

fn graph_falsification(r: &mut Reader) {
    let ctx = context();
    let rows = 12 + r.count(12);
    let Some(data) = table(&chain_columns(r, 3, rows)) else {
        return;
    };
    let config = GraphFalsificationConfig {
        n_permutations: 4,
        min_permutations: 1,
        ..GraphFalsificationConfig::default()
    };
    let _ = gcm::evaluate_graph(&chain_dag(), &data, &config, &ctx);
}

fn graph_imputation(r: &mut Reader) {
    let ctx = context();
    let rows = 16 + r.count(8);
    let treatment: Vec<f64> = (0..rows).map(|_| f64::from(u8::from(r.flag()))).collect();
    let outcome: Vec<f64> = (0..rows).map(|i| 1.0 + 2.0 * treatment[i] + r.unit()).collect();
    let covariate: Vec<f64> =
        (0..rows).map(|i| if i % 4 == 3 { f64::NAN } else { r.unit() }).collect();
    let Ok(data) = TabularData::from_f64_columns([
        ("t", &treatment[..]),
        ("y", &outcome[..]),
        ("x", &covariate[..]),
    ]) else {
        return;
    };
    let spec = GraphImputationSpec {
        treatment: var(0),
        outcome: var(1),
        support: GraphImputationSupport::TreatmentRootDirectEffect,
        imputation: ImputationSpec::new()
            .with_imputations(2)
            .with_iterations(2)
            .with_seed(u64::from(r.byte())),
        domains: Arc::from(&[1u8, 0, 0][..]),
        posterior_draws: 8 + u32::from(r.byte() % 8),
        prior_scale: 0.1 + r.unit(),
        execution_seed: u64::from(r.byte()),
    };
    let Ok(compiled) = CompiledGraphImputation::compile(data, &spec, &ctx) else {
        return;
    };
    if let Ok(point) = CompiledGraphImputation::execute(&compiled, &ctx) {
        invariants::checked(GraphImputationPoint::measured(&point));
    }
}

// ---------------------------------------------------------------------------------------------
// Scenario covariance, joint-law propagation, ordered-response recovery
// ---------------------------------------------------------------------------------------------

fn scenario_covariance(r: &mut Reader) {
    let body = r.rest();
    if body.len() > 8192 {
        return;
    }
    if let Ok(spec) = serde_json::from_slice::<CovarianceSpec>(body) {
        let limits = ScenarioCovarianceConsumeLimits {
            max_rows: Some(64),
            max_replicates: Some(32),
            max_compositions: Some(1000),
        };
        let _ = CovarianceSpec::compute_within(&spec, &context(), &limits);
    }
}

fn propagation(r: &mut Reader) {
    let ctx = context();
    let operation = match r.byte() % 9 {
        0 => PropagationOperation::LinearTransform,
        1 => PropagationOperation::Contrast,
        2 => PropagationOperation::Sum,
        3 => PropagationOperation::WeightedSum,
        4 => PropagationOperation::Product,
        5 => PropagationOperation::NonlinearFunctional,
        6 => PropagationOperation::ChainedSampling,
        7 => PropagationOperation::Mixture,
        _ => PropagationOperation::TransportedComposition,
    };
    let k = 1 + r.count(2);
    let inputs: Vec<PropagationInput> = (0..k)
        .map(|i| PropagationInput {
            id: format!("i{i}"),
            evidence_id: format!("e{}", i % 2),
            role: InputRole::Estimate,
            alignment: match r.byte() % 3 {
                0 => InputAlignment::Aligned { alignment_id: "a".to_owned() },
                1 => InputAlignment::IndependentMarginals,
                _ => InputAlignment::MomentsOnly,
            },
        })
        .collect();
    let dependence = match r.byte() % 7 {
        0 => PropagationDependence::Unknown,
        1 => PropagationDependence::DeclaredIndependent,
        2 => PropagationDependence::Covariance { id: "cov".to_owned() },
        3 => PropagationDependence::AlignedJointLaw,
        4 => PropagationDependence::KnownWeights,
        5 => PropagationDependence::CorrelationRange { rho_lo: r.coef(), rho_hi: r.coef() },
        _ => PropagationDependence::MarginalsOnly,
    };
    let reading = match r.byte() % 5 {
        0 => RequestedReading::Point,
        1 => RequestedReading::Spread,
        2 => RequestedReading::Interval,
        3 => RequestedReading::Posterior,
        _ => RequestedReading::Envelope,
    };
    let declared = PropagationRequest { operation, inputs, dependence, reading };
    let wire = if r.flag() {
        PropagationRequestWire::LinearCombination {
            coefficients: r.bits(k),
            means: r.bits(k),
            covariance: r.bits(k * k),
        }
    } else {
        let draws = r.count(6);
        PropagationRequestWire::AlignedLinearCombination {
            a: r.wild().to_bits(),
            b: r.wild().to_bits(),
            x: r.bits(draws),
            y: r.bits(draws),
        }
    };
    let _ = antecedent::analysis::joint_law_propagation::propagate(&declared, wire, &ctx);
}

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
        let _ = graph.insert_directed(*dense.get(a as usize)?, *dense.get(b as usize)?);
    }
    let query = ChainRecoveryQuery {
        first: ChainPartial { variable: var(x1), response: var(r1), proxy: var(p1) },
        second: ChainPartial { variable: var(x2), response: var(r2), proxy: var(p2) },
    };
    Some((graph, query))
}

fn pattern_law(r: &mut Reader) -> Option<ChainPatternLaw> {
    let weights = r.units(8);
    let total: f64 = weights.iter().sum::<f64>() + 0.01;
    let cell = |i: usize| weights.get(i).copied().unwrap_or(0.0) / total;
    let neither = 1.0 - (0..8).map(cell).sum::<f64>();
    ChainPatternLaw::new(
        [[cell(0), cell(1)], [cell(2), cell(3)]],
        [cell(4), cell(5)],
        [cell(6), cell(7)],
        neither,
    )
    .ok()
}

fn chain_recovery(r: &mut Reader) {
    let ctx = context();
    let Some((graph, query)) = chain_graph(r) else {
        return;
    };
    let decision =
        antecedent::analysis::recovery_chain::decide_chain_recovery(&graph, &query, &ctx);
    let Ok(ChainRecoveryDecision::Recovered(plan)) = decision else {
        return;
    };
    let Some(law) = pattern_law(r) else {
        return;
    };
    let _ = antecedent::analysis::recovery_chain::evaluate_chain_recovery(&plan, &law);
    let names: Vec<String> = (0..6).map(|i| format!("v{i}")).collect();
    if let Ok(chain) = RecoveryChain::decide(&graph, &query, &names, &ctx) {
        let _ = RecoveryChain::recover(chain, law);
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, body)) = data.split_first() else {
        return;
    };
    let mut r = Reader(body);
    match selector % 19 {
        0 => counterfactual_id(&mut r),
        1 => cross_world(&mut r),
        2 => cyclic_system(&mut r),
        3 => cyclic_family(&mut r),
        4 => pag_identification(&mut r),
        5 => synthetic_null(&mut r),
        6 => discretized_model(&mut r),
        7 => discretized_facade(&mut r),
        8 => external_feedback(&mut r),
        9 => model_arrow_strengths(&mut r),
        10 => model_attribution(&mut r),
        11 => model_simulation(&mut r),
        12 => model_noise(&mut r),
        13 => graph_falsification(&mut r),
        14 => graph_imputation(&mut r),
        15 => local_cyclic(&mut r),
        16 => scenario_covariance(&mut r),
        17 => propagation(&mut r),
        _ => chain_recovery(&mut r),
    }
});
