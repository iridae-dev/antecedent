//! Fuzz the construction of request, declaration and compiled-handle types from decoded bytes.
//! The first byte picks one type; the remainder is decoded (or read as bounded numbers) into its
//! constructor, and a built handle or request is passed to its compile, prepare or check entry.
//!
//! Results with a cheap contractual invariant are asserted through `invariants`; the other
//! discarded results carry none, so for them this target checks the absence of panics and undefined
//! behaviour only.
#![no_main]

#[path = "../common/invariants.rs"]
mod invariants;

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::compiled_dose_grid_bias_aware::DoseGridBiasAwareRequest;
use antecedent::analysis::events::{
    BaselineFeature, EventHistory, ExcludedShock, HawkesParameters, MarkedHistory,
};
use antecedent::analysis::graph_imputation::{
    CompiledGraphImputation, GraphImputationSpec, GraphImputationSupport,
};
use antecedent::analysis::kernel_programs::split_effect::CompiledParentSetEffect;
use antecedent::analysis::mnar_fixed_shift::PreparedMnarFixedShift;
use antecedent::gcm::{CacheStats, ChangeAttributionResult, ComputeBudget};
use antecedent_contract::adaptive_design::{
    AdaptiveDesignContract, AdaptiveDesignDeclaration, procedure_cells,
};
use antecedent_contract::{
    InputAlignment, InputRole, PropagationDependence, PropagationInput, PropagationOperation,
    PropagationRequest, QuantityRole, RequestedReading, ScientificQuantity, check_propagation,
};
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};
use antecedent_core::mnar_fixed_shift::{FixedShiftSource, SamplingPremise, SourceRow};
use antecedent_core::{ExecutionContext, SearchLimits, VariableId};
use antecedent_data::{ImputationSpec, TabularData};
use antecedent_design::decision_reliability::{NoiseDependence, RankingRequest};
use antecedent_design::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, EvaluationLimits,
    FiniteSequentialModel, HistoryKey, HistoryStep, ObservationChannel,
};
use antecedent_design::temporal_policy_transport::{
    HistoryAlphabet, TemporalPolicyRequest, TemporalTarget, TimeInvariance,
    evaluate_temporal_policy,
};
use antecedent_design::transport_sensitivity::{
    TransportRoute, TransportSensitivitySpec, ViolationFamily, transport_assumption_range,
};
use antecedent_design::transported_policy::{
    MechanismStatus, ModelMechanism, SelectionDiagram, TransportedPolicyRequest,
    evaluate_transported_policy,
};
use antecedent_design::{DesignRankConfig, RepairLimits};
use antecedent_discovery::{GraphPosterior, SamplingSummary};
use antecedent_estimate::dose_grid_functional::{
    ClaimSet, DoseDesign, DoseFunctional, DoseGridRequest,
};
use antecedent_estimate::joint_panel::PanelResponse;
use antecedent_estimate::measurement_transport::PopulationErrorStructure;
use antecedent_estimate::{Availability, MeanPair};
use antecedent_graph::Dag;
use antecedent_identify::{BinaryIvLaw, binary_iv_ate_bounds};
use antecedent_io::dose_grid_functional_artifact::DoseGridRequestWire;
use antecedent_io_core::patient_surrogate::PatientSurrogateRequest;
use antecedent_model::{CompiledCausalModel, ModelView};
use antecedent_prob::InferenceDiagnostics;
use antecedent_prob::{GammaHyperparameters, KernelFamily, compose_gamma_power_priors};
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

    fn units(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.unit()).collect()
    }

    fn rest(&self) -> &'a [u8] {
        self.0
    }
}

fn graph_posterior(r: &mut Reader) {
    let atoms = 1 + r.count(3);
    let weights: Vec<f64> = r.units(atoms);
    let total: f64 = weights.iter().sum::<f64>() + 1e-3;
    let weights: Vec<f64> = weights.into_iter().map(|w| w / total).collect();
    let adjacency: Vec<u64> = (0..atoms).map(|_| u64::from(r.byte() & 0b11)).collect();
    let sampling = SamplingSummary {
        ess: 1.0 + r.unit(),
        diagnostics: InferenceDiagnostics::analytic("static"),
        rejected_invalid: 0,
    };
    let _ = GraphPosterior::new(2, weights, adjacency, vec![0.0; 4], vec![0.0; 4], sampling);
}

fn alarm_model() -> MeasurementModel {
    MeasurementModel {
        model_id: "inspection_alarm".into(),
        route: MeasurementRoute::BinaryMisclassification,
        indicator: MeasurementVariable {
            id: "alarm".into(),
            kind: MeasurementKind::NoisyMisclassified,
            units: "category".into(),
        },
        construct: MeasurementVariable {
            id: "unit_condition".into(),
            kind: MeasurementKind::LatentScientific,
            units: "category".into(),
        },
        binding: MeasurementBinding {
            population_id: "plant_a".into(),
            regime_id: "operations".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity: 0.75,
                specificity: 0.75,
                sensitivity_variance: 0.0,
                specificity_variance: 0.0,
            }],
            min_youden: 0.1,
        },
        representation: RepresentationVersion {
            coordinate_system_id: "alarm_panel".into(),
            version: 1,
        },
        evidence: ParameterEvidence::Declared { declarer: "reliability_engineering".into() },
    }
}

fn commit(label: &str, immediate: [f64; 2]) -> ActionSpec {
    ActionSpec {
        label: label.into(),
        role: ActionRole::Commit,
        utility_cost: 0.0,
        resource_use: 0.0,
        transition: vec![1.0, 0.0, 0.0, 1.0],
        channel: None,
        immediate_utility: immediate.to_vec(),
        delayed: None,
    }
}

fn sequential_model(initial: [f64; 2]) -> FiniteSequentialModel {
    FiniteSequentialModel {
        label: "inspection".into(),
        population: "plant_a".into(),
        regime: "operations".into(),
        period: "2026".into(),
        state_variable: "unit_condition".into(),
        states: vec!["sound".into(), "faulty".into()],
        initial: initial.to_vec(),
        horizon: 2,
        actions: vec![
            ActionSpec {
                label: "inspect".into(),
                role: ActionRole::Continue,
                utility_cost: 0.0,
                resource_use: 0.0,
                transition: vec![1.0, 0.0, 0.0, 1.0],
                channel: Some(ObservationChannel { measurement: alarm_model() }),
                immediate_utility: vec![0.0, 0.0],
                delayed: None,
            },
            commit("ship", [10.0, -10.0]),
            commit("hold", [0.0, 0.0]),
        ],
        terminal_utility: vec![0.0, 0.0],
        censoring: CensoringRule::Refuse,
        resource_budget: None,
        stopping: Vec::new(),
        support: ActionSupport::everywhere(3),
    }
}

fn inspection_policy() -> ContingentPolicy {
    let after =
        |observation: usize| HistoryKey::from_steps([HistoryStep { action: 0, observation }]);
    ContingentPolicy::new("inspect_then_ship_on_quiet")
        .decide(HistoryKey::root(), 0)
        .decide(after(0), 1)
        .decide(after(1), 2)
}

fn invariant_but_initial(model: &FiniteSequentialModel) -> Vec<(ModelMechanism, MechanismStatus)> {
    let mut rows = vec![
        (ModelMechanism::InitialState, MechanismStatus::Shifted),
        (ModelMechanism::Utility, MechanismStatus::Invariant),
    ];
    for (action, spec) in model.actions.iter().enumerate() {
        rows.push((ModelMechanism::Transition { action }, MechanismStatus::Invariant));
        if spec.channel.is_some() {
            rows.push((ModelMechanism::Observation { action }, MechanismStatus::Invariant));
        }
    }
    rows
}

fn transported_policy(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let source_initial = r.unit();
    let faulty = r.unit();
    let source = sequential_model([1.0 - source_initial, source_initial]);
    let policy = inspection_policy();
    let diagram = SelectionDiagram {
        source_population: "plant_a".into(),
        target_population: "plant_b".into(),
        mechanisms: invariant_but_initial(&source),
    };
    let law = [1.0 - faulty, faulty];
    let request = TransportedPolicyRequest {
        source: &source,
        policy: &policy,
        target_population: "plant_b",
        target_initial: Some(&law),
        diagram: if r.flag() { Some(&diagram) } else { None },
        target_utility: None,
        limits: EvaluationLimits::default(),
    };
    let _ = evaluate_transported_policy(&request, &ctx);
}

fn temporal_policy(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let source_initial = r.unit();
    let faulty = r.unit();
    let source = sequential_model([1.0 - source_initial, source_initial]);
    let policy = inspection_policy();
    let invariance = TimeInvariance {
        source_period: "2026".into(),
        target_period: "2027".into(),
        horizon: source.horizon,
        mechanisms: invariant_but_initial(&source),
    };
    let Ok(alphabet) = HistoryAlphabet::of_model(&source) else {
        return;
    };
    let target = TemporalTarget { period: "2027".into(), horizon: source.horizon, alphabet };
    let law = [1.0 - faulty, faulty];
    let request = TemporalPolicyRequest {
        source: &source,
        policy: &policy,
        target: &target,
        target_initial: Some(&law),
        invariance: if r.flag() { Some(&invariance) } else { None },
        limits: EvaluationLimits::default(),
    };
    let _ = evaluate_temporal_policy(&request, &ctx);
}

fn parent_set_effect(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    if let Ok(compiled) = Study::compile_split_parent_set_effect_source(r.rest(), &ctx) {
        let _ = CompiledParentSetEffect::source_artifact(&compiled);
        invariants::checked(CompiledParentSetEffect::measure(&compiled, &ctx));
    }
}

fn noise_dependence(r: &mut Reader) {
    assert_eq!(
        serde_json::from_slice::<NoiseDependence>(r.rest()).is_ok(),
        serde_json::from_slice::<NoiseDependence>(r.rest()).is_ok()
    );
}

fn transport_sensitivity_spec(r: &mut Reader) {
    let quantity = ScientificQuantity {
        variable_id: "Y".into(),
        variable_name: "Y".into(),
        role: QuantityRole::Outcome,
        units: "u".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    };
    let family = if r.flag() {
        ViolationFamily::AdditiveShift { bound: r.unit() + 0.01 }
    } else {
        ViolationFamily::ProportionalShift { bound: r.unit() + 0.01 }
    };
    let spec = TransportSensitivitySpec {
        route: TransportRoute::CohortDecision,
        quantity,
        point_value: r.unit(),
        family,
        grid_points: 2 + r.count(30),
        source_population: "source".into(),
        target_population: "target".into(),
        query_binding: "binding".into(),
        provider_snapshot: "snapshot".into(),
        causal_contract_id: "contract".into(),
    };
    let _ = transport_assumption_range(&spec);
}

fn design_rank_config(r: &mut Reader) {
    let config = DesignRankConfig {
        min_batches: u32::from(r.byte() % 8),
        max_batches: u32::from(r.byte() % 16),
        rank_uncertainty_threshold: r.unit(),
        batch_size: u32::from(r.byte() % 16),
    };
    let _ = DesignRankConfig::clone(&config);
}

fn adaptive_design_contract(r: &mut Reader) {
    let cells = procedure_cells();
    if cells.is_empty() {
        return;
    }
    let cell = cells[usize::from(r.byte()) % cells.len()];
    let units = r.count(24);
    let declaration = AdaptiveDesignDeclaration {
        label: "design".into(),
        cell,
        arm_labels: vec!["control".into(), "treated".into()],
        assigned_arm: (0..units).map(|_| u32::from(r.byte() % 2)).collect(),
        policy_history: None,
        assignment_probabilities: None,
        exposure: None,
        availability: None,
        outcomes: (0..units).map(|_| vec![r.unit()]).collect(),
        interim_analyses: None,
        stopping_rule: None,
        probability_floor: r.unit() * 0.5,
    };
    let _ = AdaptiveDesignContract::new(declaration);
}

fn change_attribution_result(r: &mut Reader) {
    let result = ChangeAttributionResult {
        outcome: VariableId::from_raw(u32::from(r.byte() % 8)),
        total_change: r.unit(),
        observed_change: if r.flag() { Some(r.unit()) } else { None },
        contributions: Arc::from(Vec::new()),
        interactions: Arc::from(Vec::new()),
        path_breakdown: Arc::from(Vec::new()),
        unidentified: Arc::from(Vec::new()),
        graph_sensitivity: None,
        budget: ComputeBudget::default(),
        monte_carlo_stderr: None,
        component_mc_stderr: None,
        cache_stats: CacheStats::default(),
        fit_uncertainty: None,
    };
    let _ = ChangeAttributionResult::clone(&result);
}

fn dose_grid_request_wire(r: &mut Reader) {
    assert_eq!(
        serde_json::from_slice::<DoseGridRequestWire>(r.rest()).is_ok(),
        serde_json::from_slice::<DoseGridRequestWire>(r.rest()).is_ok()
    );
}

fn ranking_request(r: &mut Reader) {
    assert_eq!(
        serde_json::from_slice::<RankingRequest>(r.rest()).is_ok(),
        serde_json::from_slice::<RankingRequest>(r.rest()).is_ok()
    );
}

fn mnar_fixed_shift(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let n = r.count(40);
    let rows: Vec<SourceRow> = (0..n)
        .map(|i| {
            let treated = r.flag();
            let observed = r.flag();
            let value = r.unit();
            SourceRow {
                subject_id: i as u64,
                treated,
                outcome: if observed { Some(value + f64::from(u8::from(treated))) } else { None },
            }
        })
        .collect();
    let shift = r.unit() - 0.5;
    if let Ok(source) = FixedShiftSource::new(
        "population".into(),
        0,
        1,
        SamplingPremise::IndependentRandomizedArms,
        shift,
        rows,
    ) && let Ok(prepared) = Study::prepare_mnar_fixed_shift(source, &ctx)
    {
        let _ = PreparedMnarFixedShift::plan_view(&prepared);
        let _ = PreparedMnarFixedShift::source(&prepared);
    }
}

fn model_view(r: &mut Reader) {
    let dag = Dag::with_variables(1 + u32::from(r.byte() % 6));
    if let Ok(model) = CompiledCausalModel::compile(dag) {
        let view = ModelView::observational(&model);
        let _ = (view.model.n_nodes(), view.overlay.clone());
    }
}

fn hawkes_parameters(r: &mut Reader) {
    assert_eq!(
        serde_json::from_slice::<HawkesParameters>(r.rest()).is_ok(),
        serde_json::from_slice::<HawkesParameters>(r.rest()).is_ok()
    );
}

fn binary_iv_law(r: &mut Reader) {
    let mut cells = [[0.0_f64; 4]; 2];
    for arm in &mut cells {
        let raw: Vec<f64> = r.units(4);
        let total: f64 = raw.iter().sum::<f64>() + 1e-3;
        for (cell, value) in arm.iter_mut().zip(raw) {
            *cell = value / total;
        }
    }
    let law = BinaryIvLaw { cells };
    invariants::checked(binary_iv_ate_bounds(law));
}

fn marked_history(r: &mut Reader) {
    assert_eq!(
        serde_json::from_slice::<MarkedHistory>(r.rest()).is_ok(),
        serde_json::from_slice::<MarkedHistory>(r.rest()).is_ok()
    );
}

fn panel_response(r: &mut Reader) {
    assert_eq!(
        serde_json::from_slice::<PanelResponse>(r.rest()).is_ok(),
        serde_json::from_slice::<PanelResponse>(r.rest()).is_ok()
    );
    let n = r.count(8);
    let response = PanelResponse { means: r.units(n), program: "program".into() };
    let _ = PanelResponse::clone(&response);
}

fn propagation_request(r: &mut Reader) {
    let input = |r: &mut Reader, id: &str, evidence: &str| PropagationInput {
        id: id.into(),
        evidence_id: evidence.into(),
        role: InputRole::Estimate,
        alignment: match r.byte() % 3 {
            0 => InputAlignment::Aligned { alignment_id: "draws".into() },
            1 => InputAlignment::IndependentMarginals,
            _ => InputAlignment::MomentsOnly,
        },
    };
    let first = input(r, "a", "evidence-a");
    let shared = r.flag();
    let second = input(r, "b", if shared { "evidence-a" } else { "evidence-b" });
    let dependence = match r.byte() % 5 {
        0 => PropagationDependence::Unknown,
        1 => PropagationDependence::DeclaredIndependent,
        2 => PropagationDependence::Covariance { id: "covariance".into() },
        3 => PropagationDependence::AlignedJointLaw,
        _ => PropagationDependence::CorrelationRange { rho_lo: -r.unit(), rho_hi: r.unit() },
    };
    let operation = match r.byte() % 4 {
        0 => PropagationOperation::Sum,
        1 => PropagationOperation::Contrast,
        2 => PropagationOperation::Product,
        _ => PropagationOperation::WeightedSum,
    };
    let reading = match r.byte() % 3 {
        0 => RequestedReading::Point,
        1 => RequestedReading::Spread,
        _ => RequestedReading::Interval,
    };
    let request =
        PropagationRequest { inputs: vec![first, second], dependence, operation, reading };
    let _ = check_propagation(&request);
}

fn repair_limits(r: &mut Reader) {
    let limits = RepairLimits {
        search: SearchLimits { operations: r.count(4096), depth: r.count(4) },
        memory_limit_bytes: u64::from(r.byte()) << 16,
    };
    let _ = RepairLimits::clone(&limits);
}

fn dose_grid_bias_aware(r: &mut Reader) {
    let n = 4 + r.count(40);
    let dose = r.units(n);
    let outcome = r.units(n);
    let grid_len = 1 + r.count(6);
    let grid = r.units(grid_len);
    let request = DoseGridRequest {
        dose: &dose,
        outcome: &outcome,
        grid: &grid,
        bandwidth: 0.05 + r.unit(),
        bandwidth_range: (0.01, 2.0),
        minimum_local_ess: r.unit() * 5.0,
        functional: DoseFunctional::Level,
        claims: ClaimSet { pointwise_level: true, derivative: false, simultaneous_band: false },
        design: DoseDesign::RandomizedDose,
    };
    let bias_aware = DoseGridBiasAwareRequest::new(&request, r.unit(), 16 + r.count(48));
    let _ = Study::compile_dose_grid_bias_aware(bias_aware);
}

fn graph_imputation(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let rows = 16 + r.count(24);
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
        treatment: VariableId::from_raw(0),
        outcome: VariableId::from_raw(1),
        support: GraphImputationSupport::TreatmentRootDirectEffect,
        imputation: ImputationSpec::new()
            .with_imputations(2)
            .with_iterations(2)
            .with_seed(u64::from(r.byte())),
        domains: Arc::from(&[1u8, 0, 0][..]),
        posterior_draws: 8 + u32::from(r.byte() % 24),
        prior_scale: 0.1 + r.unit(),
        execution_seed: u64::from(r.byte()),
    };
    if let Ok(compiled) = CompiledGraphImputation::compile(data, &spec, &ctx) {
        let _ = CompiledGraphImputation::plan_view(&compiled);
        let _ = CompiledGraphImputation::source_identity(&compiled);
    }
}

fn population_error_structure(r: &mut Reader) {
    let structure =
        PopulationErrorStructure::Differential { declarer: format!("declarer-{}", r.byte()) };
    let _ = PopulationErrorStructure::clone(&structure);
}

fn mean_pair(r: &mut Reader) {
    let covariance = if r.flag() {
        Availability::Available([r.unit(), r.unit() - 0.5, r.unit()])
    } else {
        Availability::Available([0.0, 0.0, 0.0])
    };
    let pair = MeanPair { active: r.unit(), control: r.unit(), covariance };
    let _ = MeanPair::clone(&pair);
}

fn excluded_shock(r: &mut Reader) {
    let rest = r.rest();
    let (history_bytes, feature_bytes) = rest.split_at(rest.len() / 2);
    let Ok(history) = serde_json::from_slice::<EventHistory>(history_bytes) else {
        return;
    };
    let Ok(feature) = serde_json::from_slice::<BaselineFeature>(feature_bytes) else {
        return;
    };
    let shock = ExcludedShock {
        history,
        feature,
        source: 0,
        target: 1,
        horizon: 1.0,
        instrument: "instrument".into(),
    };
    let _ = ExcludedShock::clone(&shock);
}

fn kernel_family(r: &mut Reader) {
    let _ = KernelFamily::parse(&String::from_utf8_lossy(r.rest()));
    for name in ["gaussian", "epanechnikov", "tricube"] {
        if let Ok(family) = KernelFamily::parse(name) {
            let _ = KernelFamily::id(family);
        }
    }
}

fn gamma_hyperparameters(r: &mut Reader) {
    let mean = 0.1 + 5.0 * r.unit();
    let variance = 0.1 + 5.0 * r.unit();
    let base = GammaHyperparameters::from_moments(mean, variance)
        .unwrap_or(GammaHyperparameters { shape: 1.0, rate: 1.0 });
    let count = u64::from(r.byte());
    let _ = compose_gamma_power_priors(base, &[(count, 1.0 + 10.0 * r.unit(), r.unit())]);
}

fn patient_surrogate_request(r: &mut Reader) {
    assert_eq!(
        serde_json::from_slice::<PatientSurrogateRequest>(r.rest()).is_ok(),
        serde_json::from_slice::<PatientSurrogateRequest>(r.rest()).is_ok()
    );
}

fuzz_target!(|data: &[u8]| {
    let Some((&tag, rest)) = data.split_first() else {
        return;
    };
    let mut r = Reader(rest);
    match tag % 32 {
        0 => graph_posterior(&mut r),
        1 => transported_policy(&mut r),
        2 => temporal_policy(&mut r),
        3 => parent_set_effect(&mut r),
        4 => noise_dependence(&mut r),
        5 => transport_sensitivity_spec(&mut r),
        6 => design_rank_config(&mut r),
        7 => adaptive_design_contract(&mut r),
        8 => change_attribution_result(&mut r),
        9 => dose_grid_request_wire(&mut r),
        10 => ranking_request(&mut r),
        11 => mnar_fixed_shift(&mut r),
        12 => model_view(&mut r),
        13 => hawkes_parameters(&mut r),
        14 => binary_iv_law(&mut r),
        15 => marked_history(&mut r),
        16 => panel_response(&mut r),
        17 => propagation_request(&mut r),
        18 => repair_limits(&mut r),
        19 => dose_grid_bias_aware(&mut r),
        20 => graph_imputation(&mut r),
        21 => population_error_structure(&mut r),
        22 => mean_pair(&mut r),
        23 => excluded_shock(&mut r),
        24 => kernel_family(&mut r),
        25 => gamma_hyperparameters(&mut r),
        26 => patient_surrogate_request(&mut r),
        _ => {}
    }
});
