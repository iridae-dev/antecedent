//! Fuzz the boundary modules that no other target enters: each arm builds one module's inputs from
//! the bytes (a compact model and bundle to refit, temporal, design-based and tabular studies,
//! an imputed joint panel, a local feedback system, a transported counterfactual request,
//! producer draws, a z-transport plan, measured-inference artifacts, mediation columns and
//! marginal sensitivity artifacts) and drives the module's public entry. The first byte picks the
//! arm.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

#[path = "../../../examples/rust/joint_panel_fixture.rs"]
mod panel_fixture;

#[path = "../common/invariants.rs"]
mod invariants;

use std::sync::Arc;

use antecedent::analysis::cohort_decision::{
    CATE_FUNCTIONAL_ID, ContrastDeclaration, fit_cohort_effect,
};
use antecedent::analysis::compiled_local_cyclic::{
    DeclaredCyclicMechanism, LocalCyclicRun, compile_local_cyclic,
};
use antecedent::analysis::compiled_transported_counterfactual::CompiledTransportedCounterfactual;
use antecedent::analysis::composition::{self, BundleBuilder, export_bundle};
use antecedent::analysis::transported_counterfactual::{
    AffineWire, AssignmentWire, EvidenceWire, LawWire, ModelWire, PremisesWire, SelectionWire,
    SupportPointWire, TransportedCounterfactual, TransportedCounterfactualRequestWire,
};
use antecedent::{InferenceMode, RefuteSuite, Study};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    AverageEffectQuery, BatchCallback, CallbackError, CallbackImplementation, CallbackOutput,
    CallbackSpec, CausalQuery, DerivativeWeighting, DistributionAvailability, Environment,
    EvidenceCatalog, EvidenceCatalogDelta, EvidenceKind, EvidenceRegime, ExecutionContext,
    InterventionAssignment, Lag, RegimeId, RegimeKind, ResponseFunctional, ResponseQuery,
    SequentialContrastQuery, TemporalEffectQuery, TemporalPolicy, TemporalResponseSpec, Value,
    VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_data::{
    ImputationDomain, ImputationModel, ImputationSpec, MissingnessAssumption, TabularData,
    TimeSeriesData,
};
use antecedent_design::decision_reliability::{
    CohortUtilityDraws, JointLawDeclaration, OffPolicyReturnDraws, PointOnlyOutput, ProducerKind,
    ProducerOutput, RolloutNoise, RolloutUtilityDraws, SourceParadigm, StreamPurpose,
    WithinStreamDependence, reach_carrier,
};
use antecedent_design::{
    CandidateDesign, DesignCost, MeasurementPlan, TransportEvidenceCandidate, ZTransportPlanSpec,
    plan_z_transport_evidence, snapshot_z_transport_failure,
};
use antecedent_estimate::cohort_linear_effect::FIT_PROCEDURE_ID;
use antecedent_estimate::joint_panel::PanelInference;
use antecedent_graph::{
    Admg, Dag, DenseNodeId, SelectionDiagram, TemporalCpdag, TemporalDag, ensure_lagged,
};
use antecedent_identify::{SidLimits, ZTransportQuery};
use antecedent_io::adaptive_inference_result_artifact::AdaptiveInferenceResultArtifact;
use antecedent_io::choice_inference_result_artifact::ChoiceInferenceResultArtifact;
use antecedent_io::measured_inference::{MeasuredExpectation, MeasuredInference};
use antecedent_io::msm_sensitivity_adapter::{
    MsmOutcomeLaw, MsmSensitivitySpec, MsmStratum, msm_ate_sensitivity, msm_sensitivity_artifact,
    msm_sensitivity_artifact_from_bytes, msm_sensitivity_artifact_from_bytes_within,
};
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_io::sensitivity_artifact::{
    ActionUtility, SensitivityArtifact, SensitivityLimits, UtilityTerm,
};
use antecedent_io::transported_counterfactual_artifact::TransportedCounterfactualMechanismWire;
use antecedent_io_core::RetainedArtifactIdentity;
use antecedent_model::local_cyclic::LocalCyclicPolicy;
use antecedent_model::nonlinear_equilibrium::Clamp;
use antecedent_validate::mediation_sensitivity::{
    cross_world_noise_range, mediation_sensitivity_fit, natural_direct_range, residual_correlation,
    total_effect_slope,
};
use antecedent_validate::{RefutationTarget, TargetQuadrant};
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

    fn count(&mut self, max: usize) -> usize {
        usize::from(self.byte()) % (max + 1)
    }

    fn flag(&mut self) -> bool {
        self.byte() & 1 == 1
    }

    fn seed(&mut self) -> u64 {
        (0..8).fold(0_u64, |acc, _| (acc << 8) | u64::from(self.byte()))
    }

    fn rest(&self) -> &'a [u8] {
        self.0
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
}

fn var(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn context() -> ExecutionContext {
    ExecutionContext::production_default(0)
}

fn column(r: &mut Reader, rows: usize) -> Vec<f64> {
    (0..rows).map(|_| 4.0 * r.unit() - 2.0).collect()
}

// ---------------------------------------------------------------------------------------------
// Compact model refit
// ---------------------------------------------------------------------------------------------

fn quantity_wire(id: &str, role: &str, functional: &str, regime: &str) -> ScientificQuantityWire {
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

fn compact_refit(r: &mut Reader) {
    let ctx = context();
    let pairs = 12 + r.count(20);
    let noise_scale = r.unit();
    let mut rng = Lcg(r.seed());
    let (mut x, mut t, mut y) = (vec![], vec![], vec![]);
    for i in 0..pairs {
        let xi = 4.0 * rng.uniform() - 2.0;
        let ti = f64::from(u8::from(i % 2 == 0));
        let mean = 2.0 + xi + ti * (1.0 + 0.5 * xi);
        let noise = noise_scale * (rng.uniform() - 0.5) + 0.01;
        for sign in [1.0, -1.0] {
            x.push(xi);
            t.push(ti);
            y.push(mean + sign * noise);
        }
    }
    let response = quantity_wire(
        "y",
        "outcome",
        CATE_FUNCTIONAL_ID,
        &ContrastDeclaration::regime_of("t", 1.0, 0.0),
    );
    let Ok(fit) = fit_cohort_effect(
        &y,
        &t,
        &[x.as_slice()],
        &response,
        &[quantity_wire("x", "covariate", "mean", "observed")],
    ) else {
        return;
    };
    let model = fit.export();
    let Ok(mut bytes) = model.to_bytes("retained-native-model") else {
        return;
    };
    let mut rows = fit.rows().clone();
    let mut learner = FIT_PROCEDURE_ID;
    let mut identity = model.identity().to_owned();
    match r.byte() % 5 {
        1 if rows.outcome.len() > 3 => rows.outcome.swap(0, 3),
        2 => learner = "another-learner",
        3 if !bytes.is_empty() => {
            let at = usize::from(r.byte()) % bytes.len();
            bytes[at] ^= 1 << (r.byte() % 8);
        }
        4 => identity = "0".repeat(64),
        _ => {}
    }
    let _ = composition::refit_compact_model(&bytes, &identity, rows.clone(), learner, &ctx);

    // The same model embedded in a bundle is resolved by the bundle identity and node name.
    let mut builder = BundleBuilder::new();
    if builder.add_detected_artifact(Some("native-model"), &bytes).is_err() {
        return;
    }
    let Ok(bundle) = builder.build() else {
        return;
    };
    let Ok(bundle_bytes) = export_bundle(&bundle, "native-model-bundle") else {
        return;
    };
    let node = if r.flag() { "native-model" } else { "absent-node" };
    let bundle_identity = if r.flag() { bundle.identity().to_owned() } else { "0".repeat(64) };
    let _ = composition::refit_compact_bundle_model(
        &bundle_bytes,
        &bundle_identity,
        node,
        rows,
        learner,
        &ctx,
    );
}

// ---------------------------------------------------------------------------------------------
// Temporal class point
// ---------------------------------------------------------------------------------------------

fn conditional_dag() -> Option<TemporalDag> {
    let mut graph = TemporalDag::empty();
    let x1 = ensure_lagged(&mut graph, var(0), Lag::from_raw(1)).ok()?;
    let y0 = ensure_lagged(&mut graph, var(1), Lag::CONTEMPORANEOUS).ok()?;
    let w0 = ensure_lagged(&mut graph, var(2), Lag::CONTEMPORANEOUS).ok()?;
    graph.insert_directed(x1, y0).ok()?;
    graph.insert_directed(w0, y0).ok()?;
    Some(graph)
}

fn temporal_class_point(data: Vec<u8>) {
    let mut r = Reader(&data);
    let ctx = context();
    let rows = 24 + r.count(40);
    let x = column(&mut r, rows);
    let w: Vec<f64> = (0..rows).map(|i| f64::from(u8::from(i % 2 == 0 || r.flag()))).collect();
    let mut y = vec![0.0; rows];
    let (slope, modifier, noise) = (3.0 * r.unit(), r.unit(), r.unit());
    for t in 1..rows {
        y[t] =
            slope * x[t - 1] + 0.2 * w[t] + modifier * x[t - 1] * w[t] + noise * (r.unit() - 0.5);
    }
    let columns = [("x", x.as_slice()), ("y", y.as_slice()), ("w", w.as_slice())];
    let (Ok(series), Some(dag)) = (TimeSeriesData::from_f64_columns(columns, 1), conditional_dag())
    else {
        return;
    };
    let level = 4.0 * r.unit() - 2.0;
    let base = TemporalEffectQuery::pulse(var(0), var(1), level)
        .with_horizon_steps(1)
        .with_max_history_lag(Some(1));
    let policy =
        if r.flag() { TemporalPolicy::sustained(-1, -1) } else { TemporalPolicy::pulse(-1) };
    let mut queries = vec![
        // With an effect modifier the query is of the temporal class point family.
        CausalQuery::TemporalEffect(
            base.clone().with_policy(policy.clone()).with_effect_modifiers([var(2)]),
        ),
        // Without one it is not.
        CausalQuery::TemporalEffect(base.with_policy(policy)),
    ];
    if let Ok(spec) = TemporalResponseSpec::new([1], TemporalPolicy::pulse(-1), Some(1)) {
        queries.push(CausalQuery::Response(
            ResponseQuery::new(ResponseFunctional::AverageDerivative {
                outcome: var(1),
                treatment: var(0),
                weighting: DerivativeWeighting::Observed,
            })
            .with_temporal(spec),
        ));
    }
    let query = queries.swap_remove(usize::from(r.byte()) % queries.len());
    let builder = Study::series(series)
        .query(query)
        .refute(RefuteSuite::None)
        .graph(TemporalCpdag::from_temporal_dag(&dag));
    if let Ok(study) = builder.build() {
        let _ = antecedent::analysis::fuzzing::fuzz_temporal_class_point(&study, &ctx);
    }
}

/// Run `body` on a thread with the stack the structure searches are written for.
fn on_large_stack(body: impl FnOnce() + Send + 'static) {
    if let Ok(handle) = std::thread::Builder::new().stack_size(32 * 1024 * 1024).spawn(body) {
        let _ = handle.join();
    }
}

// ---------------------------------------------------------------------------------------------
// Design-based lowering
// ---------------------------------------------------------------------------------------------

fn design_based(r: &mut Reader) {
    let ctx = context();
    let subjects = 16 + r.count(48);
    let (mut l0s, mut a0s, mut l1s, mut a1s, mut ys) = (vec![], vec![], vec![], vec![], vec![]);
    let (confounding, effect) = (r.unit(), 2.0 * r.unit());
    for _ in 0..subjects {
        let l0 = 2.0 * r.unit() - 1.0;
        let a0 = f64::from(u8::from(r.unit() < 0.5 + 0.2 * confounding * l0));
        let l1 = 0.5 * l0 + 0.8 * a0 + (r.unit() - 0.5);
        let a1 = f64::from(u8::from(r.unit() < 0.5 + 0.1 * (l1 - 0.4)));
        ys.push(1.0 + 0.5 * l0 + effect * a0 + 1.5 * a1 + 0.4 * l1 + (2.0 * r.unit() - 1.0));
        l0s.push(l0);
        a0s.push(a0);
        l1s.push(l1);
        a1s.push(a1);
    }
    let Ok(data) = TabularData::from_f64_columns([
        ("l0", l0s.as_slice()),
        ("a0", a0s.as_slice()),
        ("l1", l1s.as_slice()),
        ("a1", a1s.as_slice()),
        ("y", ys.as_slice()),
    ]) else {
        return;
    };
    let bits = |byte: u8| [byte & 1, (byte >> 1) & 1];
    let query = SequentialContrastQuery {
        outcome: var(4),
        first_treatment: var(1),
        second_treatment: var(3),
        baseline: Arc::from([var(0)]),
        intermediate: Arc::from([var(2)]),
        active: bits(r.byte()),
        control: bits(r.byte()),
        fold_of_row: (0..subjects).map(|row| u32::from(matches!(row % 4, 1 | 2))).collect(),
        fold_count: 2 + u32::from(r.flag()),
        min_probability: 0.01 + 0.49 * r.unit(),
    };
    let inference = if r.flag() { InferenceMode::Frequentist } else { InferenceMode::default() };
    if let Ok(study) = Study::tabular(data)
        .query(CausalQuery::SequentialContrast(query))
        .inference(inference)
        .build()
    {
        let _ = antecedent::analysis::fuzzing::fuzz_design_based_lowering(&study, &ctx);
    }
}

// ---------------------------------------------------------------------------------------------
// Query digest
// ---------------------------------------------------------------------------------------------

fn tabular_study(
    columns: &[Vec<f64>],
    edges: &[(u32, u32)],
    treatment: u32,
    outcome: u32,
) -> Option<Study> {
    let named: Vec<(String, &[f64])> =
        columns.iter().enumerate().map(|(i, c)| (format!("v{i}"), c.as_slice())).collect();
    let table = TabularData::from_f64_columns(named.iter().map(|(n, c)| (n.as_str(), *c))).ok()?;
    let mut dag = Dag::with_variables(columns.len() as u32);
    for &(from, to) in edges {
        let _ = dag.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to));
    }
    let query = AverageEffectQuery::binary_ate(var(treatment), var(outcome));
    Study::tabular(table).graph(dag).average_effect(query).build().ok()
}

fn query_digest(r: &mut Reader) {
    let rows = 8 + r.count(56);
    let columns: Vec<Vec<f64>> = (0..4).map(|_| column(r, rows)).collect();
    let edges: Vec<(u32, u32)> =
        (0..3).map(|_| (u32::from(r.byte() % 3), 1 + u32::from(r.byte() % 3))).collect();
    let (treatment, outcome) = (u32::from(r.byte() % 4), u32::from(r.byte() % 4));
    let Some(study) = tabular_study(&columns, &edges, treatment, outcome) else {
        return;
    };
    let first = antecedent::analysis::fuzzing::fuzz_query_digest_identities(&study);
    // A study differing in one field: its outcome column.
    let changed = (outcome + 1 + u32::from(r.byte() % 3)) % 4;
    if let Some(other) = tabular_study(&columns, &edges, treatment, changed) {
        let second = antecedent::analysis::fuzzing::fuzz_query_digest_identities(&other);
        let _ = (first.1 == second.1, first.0 == second.0);
    }
}

// ---------------------------------------------------------------------------------------------
// Imputed joint panel
// ---------------------------------------------------------------------------------------------

fn joint_panel_imputation(r: &mut Reader) {
    let ctx = context();
    let data = panel_fixture::source(false);
    let draws = 2 + r.count(6);
    let request = panel_fixture::request(&data, false, PanelInference::Frequentist { draws });
    let model =
        if r.flag() { ImputationModel::ChainedEquations } else { ImputationModel::JointNormal };
    let assumption = if r.byte().is_multiple_of(8) {
        MissingnessAssumption::MissingNotAtRandom
    } else {
        MissingnessAssumption::MissingAtRandom
    };
    let spec = ImputationSpec::new()
        .with_model(model)
        .with_imputations(2 + r.count(1) as u32)
        .with_iterations(1 + r.count(1) as u32)
        .with_seed(r.seed())
        .with_assumption(assumption);
    let domain = if r.flag() { ImputationDomain::Continuous } else { ImputationDomain::Binary };
    let domains = [(Arc::<str>::from("confounder"), domain)];
    if let Ok(prepared) =
        Study::prepare_joint_panel_imputed_with_domains(data, request, spec, &domains, &ctx)
    {
        let _ = prepared.estimate(&ctx);
    }
}

// ---------------------------------------------------------------------------------------------
// Local feedback system
// ---------------------------------------------------------------------------------------------

#[derive(Debug)]
struct Smooth {
    spec: CallbackSpec,
    gain: f64,
    scale: f64,
    offset: f64,
    derivatives: bool,
}

impl Smooth {
    fn declared(id: &str, r: &mut Reader) -> Arc<dyn BatchCallback> {
        Arc::new(Self {
            spec: CallbackSpec {
                name: id.to_owned(),
                inputs: Arc::from(vec!["x".to_owned()]),
                output: CallbackOutput::Real,
                dependencies: Arc::from([]),
                implementation: CallbackImplementation::Runtime,
            },
            gain: 2.0 * r.unit(),
            scale: r.unit() - 0.5,
            offset: r.unit() - 0.5,
            derivatives: !r.byte().is_multiple_of(8),
        })
    }
}

impl BatchCallback for Smooth {
    fn spec(&self) -> &CallbackSpec {
        &self.spec
    }

    fn call(&self, inputs: &[&[f64]], out: &mut [f64]) -> Result<(), CallbackError> {
        for (row, slot) in out.iter_mut().enumerate() {
            let x = inputs.first().and_then(|column| column.get(row)).copied().unwrap_or(0.0);
            *slot = self.offset + self.scale * (self.gain * x).tanh();
        }
        Ok(())
    }

    fn value_and_derivatives(&self, inputs: &[f64]) -> Result<(f64, Vec<f64>), CallbackError> {
        if !self.derivatives {
            return Err(CallbackError::DerivativesNotProvided { name: self.spec.name.clone() });
        }
        let x = inputs.first().copied().unwrap_or(0.0);
        let t = (self.gain * x).tanh();
        Ok((self.offset + self.scale * t, vec![self.scale * self.gain * (1.0 - t * t)]))
    }
}

fn local_cyclic(r: &mut Reader) {
    let ctx = context();
    let n = 2 + r.count(1);
    let ids = ["x0", "x1", "x2"];
    let mechanisms: Vec<DeclaredCyclicMechanism> = (0..n)
        .map(|i| DeclaredCyclicMechanism {
            id: ids[i].to_owned(),
            reads: vec![if r.byte().is_multiple_of(16) { r.count(n) } else { (i + 1) % n }],
            callback: Smooth::declared(ids[i], r),
        })
        .collect();
    let clamps =
        if r.flag() { vec![Clamp { variable: r.count(n), value: r.unit() - 0.5 }] } else { vec![] };
    let run = LocalCyclicRun {
        noise: (0..n).map(|_| r.unit() - 0.5).collect(),
        clamps,
        initial: (0..n).map(|_| r.unit() - 0.5).collect(),
        factual: if r.flag() { Some((0..n).map(|_| r.unit() - 0.5).collect()) } else { None },
        policy: LocalCyclicPolicy {
            tolerance: 1e-12 + 1e-4 * r.unit(),
            max_iterations: 1 + r.count(63),
            max_evaluations: 16 + 8 * r.count(60),
        },
    };
    let _ = compile_local_cyclic(&mechanisms, &run, &ctx);
}

// ---------------------------------------------------------------------------------------------
// Transported path-specific counterfactual
// ---------------------------------------------------------------------------------------------

fn affine_wire(constant: f64, slopes: &[(&str, f64)]) -> AffineWire {
    AffineWire {
        constant,
        covariate_slopes: slopes.iter().map(|(n, s)| ((*n).to_owned(), *s)).collect(),
    }
}

fn weights(r: &mut Reader, count: usize) -> Vec<f64> {
    let raw: Vec<f64> = (0..count).map(|_| 0.1 + r.unit()).collect();
    let total: f64 = raw.iter().sum();
    raw.iter().map(|w| w / total).collect()
}

fn support(weights: &[f64]) -> LawWire {
    LawWire {
        points: weights
            .iter()
            .enumerate()
            .map(|(i, w)| SupportPointWire { values: vec![("z".into(), i as f64)], weight: *w })
            .collect(),
    }
}

fn transported_path_specific(r: &mut Reader) {
    let ctx = context();
    // A request decoded from the bytes themselves.
    if let Ok(request) = serde_json::from_slice::<TransportedCounterfactualRequestWire>(r.rest()) {
        compile_transported(&request, &ctx);
        return;
    }
    let (mediator_z, mediator_a, interaction) = (r.unit(), 1.0 + r.unit(), r.unit() - 0.5);
    let (outcome_a, outcome_m, outcome_z) = (3.0 * r.unit(), 4.0 * r.unit(), 2.0 * r.unit());
    let (source_weights, target_weights) = (weights(r, 3), weights(r, 2));
    let (treated, control) = (1.0 + r.unit(), r.unit());
    let premises =
        (!r.byte().is_multiple_of(5), !r.byte().is_multiple_of(5), !r.byte().is_multiple_of(5));
    let request = TransportedCounterfactualRequestWire {
        model: ModelWire {
            treatment: "a".into(),
            covariates: vec!["z".into()],
            mechanisms: vec![
                TransportedCounterfactualMechanismWire {
                    node: "m".into(),
                    intercept: affine_wire(0.0, &[]),
                    parents: vec![
                        ("z".into(), affine_wire(mediator_z, &[])),
                        ("a".into(), affine_wire(mediator_a, &[("z", interaction)])),
                    ],
                },
                TransportedCounterfactualMechanismWire {
                    node: "y".into(),
                    intercept: affine_wire(0.0, &[]),
                    parents: vec![
                        ("a".into(), affine_wire(outcome_a, &[("z", 0.75)])),
                        ("m".into(), affine_wire(outcome_m, &[])),
                        ("z".into(), affine_wire(outcome_z, &[])),
                    ],
                },
            ],
        },
        source_law: support(&source_weights),
        target_law: support(&target_weights),
        selections: vec![SelectionWire { label: "S".into(), target: "z".into() }],
        assignment: AssignmentWire {
            outcome: "y".into(),
            treated_value: treated,
            control_value: control,
            plus: vec!["y".into()],
            minus: Vec::new(),
        },
        premises: PremisesWire {
            additive_noise: premises.0,
            noise_laws_shared: premises.1,
            cross_world_independence: premises.2,
        },
        evidence: ["source", "target"]
            .iter()
            .map(|role| EvidenceWire {
                role: (*role).into(),
                regime: "observational".into(),
                label: "evidence".into(),
            })
            .collect(),
    };
    compile_transported(&request, &ctx);
}

/// Compile the request; an admitted program is keyed by its lowered identity and handed back as
/// the transported contrast.
fn compile_transported(request: &TransportedCounterfactualRequestWire, ctx: &ExecutionContext) {
    if let Ok(compiled) = TransportedCounterfactual::compile(request, ctx) {
        let _ = CompiledTransportedCounterfactual::lowered(&compiled).identity();
        let _ = CompiledTransportedCounterfactual::into_counterfactual(compiled);
    }
}

// ---------------------------------------------------------------------------------------------
// Decision reliability producers
// ---------------------------------------------------------------------------------------------

fn policies(r: &mut Reader, draws: usize) -> Vec<(String, Vec<f64>)> {
    (0..2 + r.count(1))
        .map(|i| (format!("action{i}"), (0..draws).map(|_| 10.0 * r.unit()).collect()))
        .collect()
}

fn reported(r: &mut Reader, actions: &[(String, Vec<f64>)]) -> Vec<(String, f64)> {
    match r.byte() % 3 {
        0 => Vec::new(),
        1 => actions
            .iter()
            .map(|(name, draws)| {
                (name.clone(), draws.iter().sum::<f64>() / draws.len().max(1) as f64)
            })
            .collect(),
        _ => actions.iter().map(|(name, _)| (name.clone(), 10.0 * r.unit())).collect(),
    }
}

fn stream_purpose(byte: u8) -> StreamPurpose {
    [
        StreamPurpose::Source,
        StreamPurpose::Selection,
        StreamPurpose::Validation,
        StreamPurpose::Evaluation,
    ][usize::from(byte) % 4]
}

fn producer_carrier(r: &mut Reader) {
    let draws = 2 + r.count(30);
    let actions = policies(r, draws);
    let reported_means = reported(r, &actions);
    let (seed, replicate, purpose, bound) =
        (r.seed(), u64::from(r.byte()), stream_purpose(r.byte()), 5.0 * r.unit());
    let output = match r.byte() % 4 {
        0 => ProducerOutput::Cohort(CohortUtilityDraws {
            source_identity: "cohort-source".into(),
            utility_unit: "utility".into(),
            run_seed: seed,
            purpose,
            replicate,
            label: "posterior".into(),
            source: [
                SourceParadigm::Posterior,
                SourceParadigm::SamplingDistribution,
                SourceParadigm::KnownLaw,
            ][r.count(2)],
            joint_law: [
                JointLawDeclaration::OneSharedLaw,
                JointLawDeclaration::SeparateMarginals,
                JointLawDeclaration::Undeclared,
            ][r.count(2)],
            within_stream: [
                WithinStreamDependence::Independent,
                WithinStreamDependence::Autocorrelated,
                WithinStreamDependence::Unknown,
            ][r.count(2)],
            actions,
            reported_means,
            max_standard_errors: bound,
        }),
        1 => ProducerOutput::Rollout(RolloutUtilityDraws {
            model_identity: "model".into(),
            stream_scheme: "keyed".into(),
            seed,
            utility_unit: "utility".into(),
            purpose,
            replicate,
            noise: if r.flag() {
                RolloutNoise::StructuralExogenous
            } else {
                RolloutNoise::ImplementationKeyed
            },
            policies: actions,
            reported_means,
            max_standard_errors: bound,
        }),
        2 => ProducerOutput::OffPolicy(OffPolicyReturnDraws {
            model_identity: "model".into(),
            log_identity: "log".into(),
            run_seed: seed,
            utility_unit: "utility".into(),
            purpose,
            replicate,
            policies: actions,
            reported_means,
            max_standard_errors: bound,
        }),
        _ => ProducerOutput::PointOnly(PointOnlyOutput {
            producer: [
                ProducerKind::CohortMeanDecision,
                ProducerKind::SequentialRollout,
                ProducerKind::SequentialOffPolicy,
            ][r.count(2)],
            identity: "point".into(),
        }),
    };
    if let Ok(carrier) = reach_carrier(output) {
        let _ = (carrier.producer(), carrier.joint_law());
    }
}

// ---------------------------------------------------------------------------------------------
// Z-transport evidence plan
// ---------------------------------------------------------------------------------------------

fn z_transport_plan(r: &mut Reader) {
    let ctx = context();
    let mut graph = Admg::with_variables(4);
    for (a, b) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
        if graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).is_err() {
            return;
        }
    }
    for (a, b) in [(0, 3), (1, 3), (1, 2)] {
        if graph.insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).is_err() {
            return;
        }
    }
    let Ok(diagram) = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])) else {
        return;
    };
    let query = ZTransportQuery {
        outcomes: Arc::from([var(3)]),
        treatments: Arc::from([var(2)]),
        controllable: Arc::from([var(1)]),
        experiment_assignment: Arc::from([InterventionAssignment {
            variable: var(1),
            value: Value::Bool(false),
        }]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let environments: Vec<Environment> = ["target", "source"]
        .into_iter()
        .filter_map(|name| {
            Environment::try_new(
                name,
                (0..4)
                    .map(|raw| VariableCoordinate {
                        variable: var(raw),
                        domain: VariableDomain::Binary,
                        unit: None,
                    })
                    .collect::<Vec<_>>(),
                [],
            )
            .ok()
        })
        .collect();
    let Ok(catalog) = EvidenceCatalog::try_new(environments, [], [], None) else {
        return;
    };
    let Ok(snapshot) =
        snapshot_z_transport_failure(&diagram, &query, &catalog, SidLimits::default(), &ctx)
    else {
        return;
    };
    let snapshot = Arc::new(snapshot);
    let mut candidates = Vec::new();
    for index in 0..r.count(5) {
        let measured: Vec<VariableId> = (0..4).filter(|_| r.flag()).map(var).collect();
        let population = if r.flag() { "source" } else { "target" };
        let Ok(regime) = EvidenceRegime::try_new(
            RegimeId::from_raw(2 + u32::from(r.byte() % 3)),
            RegimeKind::Observational,
            EvidenceKind::Proposed,
            [],
            [],
            measured.clone(),
            population,
            DistributionAvailability::Joint,
        ) else {
            continue;
        };
        let Ok(delta) = EvidenceCatalogDelta::try_new(&catalog, [regime]) else {
            continue;
        };
        let cost = DesignCost { amount: 5.0 * r.unit(), sample_budget: u64::from(r.byte()) };
        candidates.push(TransportEvidenceCandidate {
            id: Arc::from(format!("candidate{index}")),
            delta,
            design: CandidateDesign::Measure(MeasurementPlan {
                variables: measured.into(),
                cost,
                tag: u64::from(r.byte()),
            }),
            recruitment_sampling: Arc::from(format!("{population} population")),
            feasibility_constraints: Arc::from([]),
            cost,
        });
    }
    let spec = ZTransportPlanSpec {
        candidates,
        max_evaluated: r.count(6),
        identification_limits: SidLimits::default(),
    };
    let _ = plan_z_transport_evidence(&snapshot, &spec, &ctx);
}

// ---------------------------------------------------------------------------------------------
// Measured inference
// ---------------------------------------------------------------------------------------------

const ROUTES: [&str; 16] = [
    "adaptive_interval",
    "choice_interval",
    "cohort_interval",
    "temporal_interval",
    "sampled_recovery",
    "joint_bayesian",
    "learned_joint",
    "nested_fisher",
    "nested_bayesian",
    "count_fitted_interval",
    "graph_imputation_interval",
    "mnar_fixed_shift_interval",
    "categorical_prior_predictive_interval",
    "sampled_counterfactual_transport",
    "split_effect",
    "unregistered_route",
];

fn hex(r: &mut Reader, bytes: usize) -> String {
    (0..bytes).map(|_| format!("{:02x}", r.byte())).collect()
}

fn measured_inference(r: &mut Reader) {
    let ctx = context();
    let route = ROUTES[usize::from(r.byte()) % ROUTES.len()];
    let (candidate_digest, premises_digest, data_digest) = (hex(r, 8), hex(r, 8), hex(r, 8));
    let expected = MeasuredExpectation {
        route: route.to_owned(),
        candidate_digest,
        premises_digest,
        data_digest,
        level: r.unit(),
        scalars: (0..r.count(2)).map(|i| format!("scalar{i}")).collect(),
        seal: hex(r, 8),
    };
    let body = r.rest();
    let body = &body[..body.len().min(1 << 16)];
    let retained =
        RetainedArtifactIdentity::of_bytes(if r.flag() { body } else { &b"retained"[..] });

    let _ = MeasuredInference::consume(body, &expected, &ctx);
    let _ = MeasuredInference::consume_expecting(body, &expected, &ctx, &retained);
    invariants::checked(AdaptiveInferenceResultArtifact::consume_measured_interval(
        body, &expected, &ctx,
    ));
    invariants::checked(ChoiceInferenceResultArtifact::consume_measured_interval(
        body, &expected, &ctx,
    ));
    if r.flag() {
        invariants::checked(AdaptiveInferenceResultArtifact::consume_measured_interval_expecting(
            body, &expected, &ctx, &retained,
        ));
        invariants::checked(ChoiceInferenceResultArtifact::consume_measured_interval_expecting(
            body, &expected, &ctx, &retained,
        ));
    }
    // An expectation decoded from the bytes themselves.
    if let Ok(decoded) = serde_json::from_slice::<MeasuredExpectation>(body) {
        let _ = MeasuredInference::consume(body, &decoded, &ctx);
        invariants::checked(AdaptiveInferenceResultArtifact::consume_measured_interval(
            body, &decoded, &ctx,
        ));
        invariants::checked(ChoiceInferenceResultArtifact::consume_measured_interval(
            body, &decoded, &ctx,
        ));
    }
}

// ---------------------------------------------------------------------------------------------
// Mediation sensitivity
// ---------------------------------------------------------------------------------------------

fn mediation_sensitivity(r: &mut Reader) {
    let n = 8 + r.count(24);
    let treatment = column(r, n);
    let (to_mediator, to_outcome, direct) = (r.unit(), r.unit(), r.unit());
    let mediator: Vec<f64> = treatment.iter().map(|t| to_mediator * t + r.unit() - 0.5).collect();
    let outcome: Vec<f64> = treatment
        .iter()
        .zip(&mediator)
        .map(|(t, m)| direct * t + to_outcome * m + r.unit() - 0.5)
        .collect();
    let covariates: Vec<Vec<f64>> = (0..r.count(2)).map(|_| column(r, n)).collect();
    // A column one row short makes the lengths disagree.
    let cut = usize::from(r.flag());
    let outcome = &outcome[..outcome.len() - cut];
    let target = RefutationTarget::scalar_average_effect(
        TargetQuadrant { bayesian: r.flag(), temporal: r.flag() },
        [0; 32],
    );

    let total = total_effect_slope(&treatment, outcome, &covariates);
    let partial = residual_correlation(&treatment, outcome, &covariates);
    if let Ok(summary) = mediation_sensitivity_fit(&treatment, &mediator, outcome, &covariates) {
        let _ =
            natural_direct_range(target.clone(), &summary, total.as_ref().copied().unwrap_or(0.0));
    }
    let _ = cross_world_noise_range(target.clone(), total.unwrap_or(0.0), partial.unwrap_or(0.0));
    // A residual correlation outside (-1, 1) and a non-finite effect are refused.
    let _ = cross_world_noise_range(target, 4.0 * r.unit() - 2.0, 3.0 * r.unit() - 1.5);
}

// ---------------------------------------------------------------------------------------------
// Marginal sensitivity model artifacts
// ---------------------------------------------------------------------------------------------

fn binary_law(rate: f64) -> MsmOutcomeLaw {
    MsmOutcomeLaw { values: vec![0.0, 1.0], probabilities: vec![1.0 - rate, rate] }
}

fn effect_quantity() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "ate".into(),
        variable_name: "ate".into(),
        role: QuantityRole::Outcome,
        units: "utils".into(),
        population_id: "target".into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "msm_ate".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn msm_artifact(r: &mut Reader) -> Option<SensitivityArtifact> {
    let rate = |r: &mut Reader| 0.05 + 0.9 * r.unit();
    let strata: Vec<MsmStratum> = (0..2)
        .map(|_| MsmStratum {
            mass: 0.5,
            propensity: 0.1 + 0.8 * r.unit(),
            treated: binary_law(rate(r)),
            control: binary_law(rate(r)),
        })
        .collect();
    let mut spec = MsmSensitivitySpec::new(1.1 + 3.0 * r.unit());
    spec.grid_points = 2 + r.count(14);
    if r.flag() {
        spec = spec.with_threshold(r.unit() - 0.5);
    }
    let result = msm_ate_sensitivity(&strata, &spec).ok()?;
    let actions = vec![
        ActionUtility { id: "treat".into(), utility: UtilityTerm::quantity("ate") },
        ActionUtility { id: "skip".into(), utility: UtilityTerm::Const(r.unit() - 0.5) },
    ];
    msm_sensitivity_artifact(&result, &effect_quantity(), &[], actions, "checked-contract").ok()
}

fn msm_sensitivity(r: &mut Reader) {
    let caps = SensitivityLimits {
        max_bytes: 1 << 16,
        max_grid_points: 64,
        max_quantities: 8,
        max_actions: 8,
        max_scenario_evaluations: 1 << 14,
        max_utility_depth: 8,
        max_utility_nodes: 64,
        max_scenario_node_evaluations: 1 << 16,
    };
    // The bytes themselves, under the default and under small caps.
    let raw = r.rest();
    let raw = &raw[..raw.len().min(1 << 16)];
    let _ = msm_sensitivity_artifact_from_bytes(raw, None);
    let _ = msm_sensitivity_artifact_from_bytes_within(raw, None, &caps);

    // A valid artifact with one byte flipped, and the unflipped control.
    let flip = (r.byte(), r.byte() % 8);
    let Some(artifact) = msm_artifact(r) else {
        return;
    };
    let Ok(mut bytes) = artifact.to_bytes("msm-sensitivity") else {
        return;
    };
    let _ = msm_sensitivity_artifact_from_bytes(&bytes, Some(artifact.identity()));
    if !bytes.is_empty() {
        let at = usize::from(flip.0) * 257 % bytes.len();
        bytes[at] ^= 1 << flip.1;
    }
    let _ = msm_sensitivity_artifact_from_bytes(&bytes, None);
    let _ = msm_sensitivity_artifact_from_bytes_within(&bytes, Some(artifact.identity()), &caps);
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, body)) = data.split_first() else {
        return;
    };
    let mut r = Reader(body);
    match selector % 12 {
        0 => compact_refit(&mut r),
        1 => on_large_stack({
            let owned = body.to_vec();
            move || temporal_class_point(owned)
        }),
        2 => design_based(&mut r),
        3 => query_digest(&mut r),
        4 => joint_panel_imputation(&mut r),
        5 => local_cyclic(&mut r),
        6 => transported_path_specific(&mut r),
        7 => producer_carrier(&mut r),
        8 => z_transport_plan(&mut r),
        9 => measured_inference(&mut r),
        10 => mediation_sensitivity(&mut r),
        _ => msm_sensitivity(&mut r),
    }
});
