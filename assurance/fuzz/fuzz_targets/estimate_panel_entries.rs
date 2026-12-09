//! Fuzz the estimation, panel, bridge, prior-selection and recovery entry points that take a
//! small decoded table, graph, request or wire artifact. The first byte picks one entry; the
//! remainder is decoded by a never-failing cursor into that entry's inputs, and the entry must
//! return a result or a typed error.
//!
//! Results with a cheap contractual invariant are asserted through `invariants`; the other
//! discarded results carry none, so for them this target checks the absence of panics and undefined
//! behaviour only.
#![no_main]
#![allow(deprecated)]

#[path = "../common/invariants.rs"]
mod invariants;

use std::num::NonZeroU32;
use std::sync::Arc;

use antecedent::analysis::dose_grid_functional::estimate_dose_grid_bias_aware;
use antecedent::analysis::horizon_composition::horizon_composition_interval;
use antecedent::analysis::temporal_counterfactual::{
    ActionHistoryWire, FactualUnitWire, FitWire, MechanismWire, TemporalCounterfactualRequestWire,
    TemporalGraphWire, execute_selective,
};
use antecedent::estimate::joint_panel::decomposition::{ChangeComponent, decompose_values};
use antecedent::estimate::joint_panel::time_varying::{
    PanelMeanParameter, TemporalPanelSpec, fit_temporal_panel,
};
use antecedent::estimate::joint_panel::{
    PanelChannel, PanelData, PanelFamily, PanelFitOptions, PanelGroup, PanelInference,
    PanelOptimizerOptions, PanelResponse, project_panel_responses,
};
use antecedent::estimate::survival::{
    KnownCensoring, SurvivalEndpoint, SurvivalRows, randomized_survival_ipcw_summary,
};
use antecedent::estimate::{estimate_sampled_recovery, fit_factorized_joint_cells_with_factories};
use antecedent::inference::{
    kernel_bandwidth_sensitivity, select_beta_power_prior, select_beta_prior,
    select_gamma_power_prior, select_gamma_prior,
};
use antecedent_contract::PropagationOperation;
use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, FixedBridgeDomain, QuantityClass, ValueInterval, ValueKind,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalResponse, ConditionalEffectQuery, ContinuousDomain,
    DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind,
    EvidenceRegime, ExecutionContext, GridSpec, IdentificationStatus, KernelPolicy, Lag,
    MediationContrast, MediationQuery, RegimeBinding, RegimeId, RegimeKind, ResponseFunctional,
    ResponseIdentification, ResponseUncertainty, ResponseValue, SamplingDesign, SupportRegion,
    SupportReport, SupportStatus, VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_counterfactual::selective::TemporalExecutor;
use antecedent_data::{LaggedColumn, TabularData, TimeSeriesData};
use antecedent_discovery::selective::populations::{PerPopulationDiscovery, PopulationRows};
use antecedent_discovery::selective::{CiTestSpec, StaticAlgorithm, StaticDiscoveryContract};
use antecedent_estimate::dose_grid_functional::{
    ClaimSet, DoseDesign, DoseFunctional, DoseGridRequest,
};
use antecedent_estimate::{
    ConditionalLinearAdjustment, FactorizedJointConfig, ObservationPattern, ObservationRow,
    RidgeTuning, SampledObservationInput, SampledRecoveryConfig, TemporalLinearPredictor,
    TemporalMediationEstimator, derive_sampled_recovery,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_graph::{Admg, DenseNodeId, NodeRef, TemporalDag};
use antecedent_identify::{
    ObservationRecoveryQuery, PartiallyObserved, RecoveredEffectQuery, RecoveryLimits,
    TemporalMediationIdentifier,
};
use antecedent_io::sampled_counterfactual_transport_artifact::{
    SampledCounterfactualTransportArtifactWire, SampledCounterfactualTransportConsumeLimits,
    SampledCounterfactualTransportExpectedIdentity,
};
use antecedent_io::sampled_recovery_artifact::{
    SampledRecoveryArtifactWire, SampledRecoveryConsumeLimits, SampledRecoveryExpectation,
};
use antecedent_io_core::bridge_joint_outcomes::{JointOutcomeMap, JointOutcomeTerm};
use antecedent_io_core::bridge_posterior_interval::PosteriorAffineBridge;
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::patient_surrogate::{
    ObservedSurrogatePatient, PatientSurrogateDesign, PatientSurrogateEvidence,
    PatientSurrogateRequest,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
use antecedent_learn::{LearnerSpec, LinearSpec, LogisticSpec, PredictionTask, resolve_for};
use antecedent_prob::power_prior_alpha::{AlphaCriterion, AlphaSelectionOptions};
use antecedent_prob::{
    BetaBinomialPosterior, BetaHyperparameters, BetaSource, GammaHyperparameters,
    GammaPoissonPosterior, GammaSource, KernelFamily,
};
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

    /// A value in `[-4, 4]`, non-finite only rarely.
    fn value(&mut self) -> f64 {
        if self.byte().is_multiple_of(40) { self.wild() } else { self.unit() * 8.0 - 4.0 }
    }

    fn wilds(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.wild()).collect()
    }

    fn values(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.value()).collect()
    }

    fn count(&mut self, max: usize) -> usize {
        usize::from(self.byte()) % (max + 1)
    }

    fn flag(&mut self) -> bool {
        self.byte() & 1 == 1
    }

    fn flags(&mut self, n: usize) -> Vec<bool> {
        (0..n).map(|_| self.flag()).collect()
    }

    fn seed(&mut self) -> u64 {
        u64::from(self.byte()) | (u64::from(self.byte()) << 8)
    }

    fn rest(&self) -> &'a [u8] {
        self.0
    }
}

fn var(raw: usize) -> VariableId {
    VariableId::from_raw(u32::try_from(raw).unwrap_or(0))
}

fn series(cols: &[Vec<f64>]) -> Option<TimeSeriesData> {
    let names: Vec<String> = (0..cols.len()).map(|i| format!("v{i}")).collect();
    TimeSeriesData::from_f64_columns(
        names.iter().zip(cols).map(|(n, c)| (n.as_str(), c.as_slice())),
        1_000_000_000,
    )
    .ok()
}

// ---------------------------------------------------------------------------------------------
// ConditionalDag
// ---------------------------------------------------------------------------------------------

fn conditional_dag(r: &mut Reader) {
    let n = 12 + r.count(20);
    let t: Vec<f64> = (0..n).map(|_| f64::from(r.byte() % 2)).collect();
    let z = r.values(n);
    let w = r.values(n);
    let noise = r.values(n);
    let y: Vec<f64> =
        (0..n).map(|i| 2.0 * t[i] + z[i] + 0.5 * w[i] * t[i] + 0.3 * noise[i]).collect();
    let Ok(data) = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
        ("w", w.as_slice()),
    ]) else {
        return;
    };
    let estimand = IdentifiedEstimand::new(
        "backdoor.adjustment",
        Arc::from([var(2), var(3)]),
        Arc::from([]),
        Arc::from([]),
        ExprId::from_raw(0),
        None,
    );
    let inner = AverageEffectQuery::with_levels(var(0), var(1), 0.0, 1.0)
        .with_effect_modifiers(vec![var(3)]);
    let Ok(query) = ConditionalEffectQuery::try_new(inner) else {
        return;
    };
    let ctx = ExecutionContext::production_default(u64::from(r.byte()));
    let _ = ConditionalLinearAdjustment::new().estimate(&data, &estimand, &query, &ctx);
}

// ---------------------------------------------------------------------------------------------
// DoseGridBiasAware
// ---------------------------------------------------------------------------------------------

fn dose_grid_bias_aware(r: &mut Reader) {
    let n = r.count(48);
    let dose = r.wilds(n);
    let outcome = r.wilds(n);
    let grid_len = r.count(8);
    let grid = r.wilds(grid_len);
    let request = DoseGridRequest {
        bandwidth: r.wild(),
        bandwidth_range: (r.wild(), r.wild()),
        claims: ClaimSet {
            derivative: r.flag(),
            pointwise_level: r.flag(),
            simultaneous_band: r.flag(),
        },
        design: if r.flag() { DoseDesign::Observational } else { DoseDesign::RandomizedDose },
        dose: &dose,
        functional: match r.byte() % 3 {
            0 => DoseFunctional::Level,
            1 => DoseFunctional::Derivative,
            _ => DoseFunctional::Contrast { from: r.wild(), to: r.wild() },
        },
        grid: &grid,
        minimum_local_ess: r.wild(),
        outcome: &outcome,
    };
    let curvature = r.wild();
    let replicates = r.count(8);
    let ctx = ExecutionContext::production_default(u64::from(r.byte()));
    let _ = estimate_dose_grid_bias_aware(&request, curvature, replicates, &ctx);
}

// ---------------------------------------------------------------------------------------------
// ExternalPriorTransport
// ---------------------------------------------------------------------------------------------

fn external_prior_transport(r: &mut Reader) {
    let family = match r.byte() % 3 {
        0 => KernelFamily::Gaussian,
        1 => KernelFamily::Epanechnikov,
        _ => KernelFamily::Tricube,
    };
    let n_bandwidths = r.count(4);
    let bandwidths = r.wilds(n_bandwidths);
    let n = r.count(12);
    let distances = r.wilds(n);
    let n_effects = if r.flag() { n } else { r.count(12) };
    let effects = r.wilds(n_effects);
    let min_ess = r.wild();
    let _ = kernel_bandwidth_sensitivity(family, &bandwidths, &distances, &effects, min_ess);
}

// ---------------------------------------------------------------------------------------------
// HorizonCompositionFunctional
// ---------------------------------------------------------------------------------------------

fn horizon_composition(r: &mut Reader) {
    let response = CausalResponse {
        estimand: ResponseFunctional::MeanCurve {
            outcome: var(1),
            treatment: ContinuousDomain::new(var(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
        },
        identification_status: IdentificationStatus::NonparametricallyIdentified,
        estimate: ResponseIdentification::PointIdentified(ResponseValue::Scalar(r.wild())),
        uncertainty: ResponseUncertainty::None,
        support: SupportReport {
            status: SupportStatus::Supported,
            query_region: SupportRegion { minima: Arc::from([0.0]), maxima: Arc::from([1.0]) },
            diagnostics: Vec::new(),
            warnings: Vec::new(),
            point_status: None,
        },
        assumptions: AssumptionSet::default(),
        provenance_id: Arc::from("fuzz-response"),
        horizon_identification: None,
        interaction_structurally_zero: false,
    };
    let operation = match r.byte() % 5 {
        0 => PropagationOperation::LinearTransform,
        1 => PropagationOperation::Contrast,
        2 => PropagationOperation::Sum,
        3 => PropagationOperation::WeightedSum,
        _ => PropagationOperation::NonlinearFunctional,
    };
    let dose_index = r.count(3);
    let n = r.count(4);
    let coefficients = r.wilds(n);
    invariants::checked(horizon_composition_interval(
        &response,
        dose_index,
        &coefficients,
        operation,
    ));
}

// ---------------------------------------------------------------------------------------------
// JointCellsLearnerFit
// ---------------------------------------------------------------------------------------------

fn joint_cells_learner_fit(r: &mut Reader) {
    let n = 40 + r.count(40);
    let mut t0 = Vec::with_capacity(n);
    let mut t1 = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let (a, b) = if i < 4 {
            (i & 1, (i >> 1) & 1)
        } else {
            (usize::from(r.flag()), usize::from(r.flag()))
        };
        let zi = f64::from(r.byte() % 2);
        t0.push(a as f64);
        t1.push(b as f64);
        z.push(zi);
        y.push(0.4 * (a + 2 * b) as f64 + 0.5 * zi + 0.3 * r.value());
    }
    let Ok(data) = TabularData::from_f64_columns([
        ("t0", t0.as_slice()),
        ("t1", t1.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ]) else {
        return;
    };
    let mut config = FactorizedJointConfig::new(RidgeTuning::default());
    config.folds = 2 + r.count(3);
    config.seed = u64::from(r.byte());
    config.min_cell_ess = 1.0;
    let Ok(outcome_factory) =
        resolve_for(LearnerSpec::Linear(LinearSpec::default()), PredictionTask::Regression)
    else {
        return;
    };
    let Ok(propensity_factory) = resolve_for(
        LearnerSpec::Logistic(LogisticSpec::default()),
        PredictionTask::BinaryProbability,
    ) else {
        return;
    };
    let orderings = vec![vec![0, 1]];
    let ctx = ExecutionContext::production_default(u64::from(r.byte()));
    let _ = fit_factorized_joint_cells_with_factories(
        &data,
        &[var(0), var(1)],
        var(2),
        &[var(3)],
        &orderings,
        &config,
        &ctx,
        outcome_factory.as_ref(),
        propensity_factory.as_ref(),
    );
}

// ---------------------------------------------------------------------------------------------
// Bridges: JointOutcomeBridge, PosteriorAffineBridge
// ---------------------------------------------------------------------------------------------

fn bridge_quantity(variable: &str, units: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: "adults".into(),
        regime_id: "do(t=1)".into(),
        horizon: 0,
        functional_id: "average_effect".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn affine_contract(
    source: ScientificQuantity,
    target: ScientificQuantity,
    value: ValueKind,
    intercept: f64,
    slope: f64,
) -> BridgeContract {
    BridgeContract {
        kind: BridgeKind::ScientificDecisionUtility,
        source: BridgeEndpoint { quantity: source, class: QuantityClass::ScientificEndpoint },
        target: BridgeEndpoint { quantity: target, class: QuantityClass::DecisionUtility },
        source_value: value,
        target_value: value,
        evidence_scope: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
        mapping: BridgeMapping::Affine { intercept, slope },
        assumptions: vec![BridgeAssumption {
            id: "utility".into(),
            kind: AssumptionKind::UtilityMapping,
            statement: "a declared utility function maps the endpoint to decision utility".into(),
            evidence: Some("utility:fixture".into()),
        }],
        transport: None,
        mapping_uncertainty: None,
        source_dependence: None,
        estimand_bridge: None,
    }
}

fn joint_table(
    semantic: DistributionMeaningWire,
    columns: &[ScientificQuantity],
    draws: Vec<f64>,
) -> Option<DistributionArtifact> {
    let identity = DistributionIdentity::new(
        semantic,
        columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "fuzz-source".into(),
            provider_id: "fuzz-provider".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "fuzz-snapshot".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .ok()?;
    let width = columns.len();
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [draws.len() / width.max(1), width],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .ok()
}

fn joint_outcome_bridge(r: &mut Reader) {
    let source = bridge_quantity("x", "u");
    let other = bridge_quantity("w", "u");
    let target = bridge_quantity("y", "u");
    let rows = 2 + r.count(6);
    let draws: Vec<f64> = (0..rows * 2).map(|_| r.value()).collect();
    let Some(table) = joint_table(
        DistributionMeaningWire::InterventionalPredictive,
        &[source.clone(), other],
        draws,
    ) else {
        return;
    };
    let contract =
        affine_contract(source, target, ValueKind::JointOutcomeLaw, r.value(), r.value());
    let domain = FixedBridgeDomain(ValueInterval { low: -8.0, high: 8.0 });
    let map = JointOutcomeMap { outputs: vec![vec![JointOutcomeTerm { contract, domain }]] };
    let ctx = ExecutionContext::production_default(0);
    let _ = map.apply(&table, &ctx);
}

fn posterior_affine_bridge(r: &mut Reader) {
    let source = bridge_quantity("x", "u");
    let intercept_shift = bridge_quantity("a", "u");
    let slope_shift = bridge_quantity("b", "u/u");
    let target = bridge_quantity("y", "u");
    let rows = 2 + r.count(8);
    let draws: Vec<f64> = (0..rows * 3).map(|_| r.value()).collect();
    let Some(table) = joint_table(
        DistributionMeaningWire::ParameterPosterior,
        &[source.clone(), intercept_shift.clone(), slope_shift.clone()],
        draws,
    ) else {
        return;
    };
    let contract = affine_contract(source, target, ValueKind::Posterior, r.value(), r.value());
    let bridge = PosteriorAffineBridge {
        contract,
        intercept_shift,
        slope_shift,
        domain: FixedBridgeDomain(ValueInterval { low: -8.0, high: 8.0 }),
    };
    let level = r.unit();
    let ctx = ExecutionContext::production_default(0);
    let _ = bridge.interval(&table, level, &ctx);
}

// ---------------------------------------------------------------------------------------------
// JointPanelResponse, JointPanelTimeVarying
// ---------------------------------------------------------------------------------------------

fn joint_panel_response(r: &mut Reader) {
    let mut hybrids = [0.0; 16];
    for slot in &mut hybrids {
        *slot = r.value();
    }
    let mut pool = vec![
        ChangeComponent::Exposure,
        ChangeComponent::Saturation,
        ChangeComponent::Population,
        ChangeComponent::Mechanism,
    ];
    let mut order = Vec::with_capacity(4);
    while !pool.is_empty() {
        let at = usize::from(r.byte()) % pool.len();
        order.push(pool.swap_remove(at));
    }
    if let Ok(order) = <[ChangeComponent; 4]>::try_from(order) {
        let _ = decompose_values(hybrids, order);
    }
    let n_rows = r.count(3);
    let horizon = 1 + r.count(3);
    let rows: Vec<PanelResponse> = (0..n_rows)
        .map(|i| PanelResponse { program: format!("p{i}"), means: r.values(horizon) })
        .collect();
    let n_weights = if r.flag() { n_rows } else { r.count(3) };
    let weights: Vec<Vec<f64>> = (0..n_weights).map(|_| r.values(horizon)).collect();
    let _ = project_panel_responses(&rows, &weights);
}

fn joint_panel_time_varying(r: &mut Reader) {
    let periods = 8;
    let groups: Vec<PanelGroup> = (0..3)
        .map(|g| PanelGroup {
            id: format!("g{g}"),
            history: vec![[r.unit() * 2.0, r.unit() * 2.0]],
            channels: vec![(0..periods).map(|_| r.unit() * 3.0).collect()],
            outcome: (0..periods).map(|_| r.unit() * 10.0).collect(),
            confounder: (0..periods).map(|_| r.unit()).collect(),
            season: vec![0; periods],
            weight: 1.0,
        })
        .collect();
    let data = PanelData {
        channels: vec![PanelChannel { id: "c0".into() }],
        interactions: Vec::new(),
        groups,
        seasons: 1,
        lag_order: 2,
        family: PanelFamily::default(),
    };
    let spec = TemporalPanelSpec {
        varying: if r.flag() {
            vec![PanelMeanParameter::Intercept]
        } else {
            vec![PanelMeanParameter::Intercept, PanelMeanParameter::Channel { id: "c0".into() }]
        },
        change_points: vec![3],
        minimum_segment: 3,
        weak_change_gap: r.unit() * 4.0,
        smooth_knots: vec![0, periods - 1],
        smoothing: vec![1.0],
        path_prior_sd: 0.5 + r.unit(),
    };
    let options = PanelFitOptions {
        optimizer: PanelOptimizerOptions {
            max_iterations: 2 + r.count(3),
            gradient_tolerance: 1e-3,
        },
        inference: PanelInference::Frequentist { draws: 2 },
        initial: None,
    };
    let ctx = ExecutionContext::production_default(u64::from(r.byte()));
    let _ = fit_temporal_panel(&data, &spec, &options, &ctx);
}

// ---------------------------------------------------------------------------------------------
// MappedPosteriorTransfer
// ---------------------------------------------------------------------------------------------

fn mapped_posterior_transfer(r: &mut Reader) {
    let prior = BetaHyperparameters { alpha: r.wild(), beta: r.wild() };
    let trials = u64::from(r.byte());
    let successes = if r.flag() { u64::from(r.byte()) % (trials + 1) } else { u64::from(r.byte()) };
    if let Ok(posterior) = BetaBinomialPosterior::new(prior, successes, trials) {
        let updated = posterior.posterior();
        let kernel = posterior.posterior_kernel();
        let _ = (updated.alpha, updated.beta, kernel.alpha, posterior.mean());
        invariants::checked(posterior.credible_interval(r.unit()));
    }
    let gamma = GammaHyperparameters { shape: r.wild(), rate: r.wild() };
    let total = u64::from(r.byte());
    if let Ok(posterior) = GammaPoissonPosterior::from_totals(gamma, total, r.wild()) {
        let updated = posterior.posterior();
        let kernel = posterior.posterior_kernel();
        let _ = (updated.shape, updated.rate, kernel.shape, posterior.mean());
        invariants::checked(posterior.credible_interval(r.unit()));
    }
}

// ---------------------------------------------------------------------------------------------
// MeasuredSampledObservationRecovery, SampledCounterfactualTransportInterval
// ---------------------------------------------------------------------------------------------

fn measured_sampled_recovery(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    invariants::checked(SampledRecoveryArtifactWire::measure(
        r.rest(),
        &SampledRecoveryExpectation::default(),
        SampledRecoveryConsumeLimits::default(),
        &ctx,
    ));
}

fn sampled_counterfactual_transport(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    invariants::checked(SampledCounterfactualTransportArtifactWire::measure(
        r.rest(),
        &SampledCounterfactualTransportExpectedIdentity::default(),
        SampledCounterfactualTransportConsumeLimits::default(),
        &ctx,
    ));
}

// ---------------------------------------------------------------------------------------------
// PatientSurrogateIdentification
// ---------------------------------------------------------------------------------------------

fn patient_surrogate(r: &mut Reader) {
    let premise = |r: &mut Reader| !r.byte().is_multiple_of(8);
    let design = PatientSurrogateDesign {
        trial_id: format!("trial{}", r.byte() % 3),
        population: "adults".into(),
        surrogate: "biomarker".into(),
        outcome: "survival".into(),
        surrogate_visit: u32::from(r.byte() % 4),
        outcome_visit: u32::from(r.byte() % 4),
        control: "control".into(),
        treatment: if r.flag() { "active".into() } else { "control".into() },
        consistency_and_no_interference: premise(r),
        randomized_exchangeability: premise(r),
        complete_joint_follow_up: premise(r),
        monotone_surrogate: premise(r),
    };
    let evidence = if r.flag() {
        let cells = |r: &mut Reader| [0, 1, 2, 3].map(|_| u32::from(r.byte() % 16));
        PatientSurrogateEvidence::PopulationJointLaw {
            evidence_id: "law".into(),
            control_cells: cells(r),
            treatment_cells: cells(r),
        }
    } else {
        let n = r.count(12);
        let patients = (0..n)
            .map(|i| ObservedSurrogatePatient {
                id: format!("patient{}", if r.byte().is_multiple_of(16) { 0 } else { i }),
                treated: r.flag(),
                surrogate: r.flag(),
                outcome: r.flag(),
            })
            .collect();
        PatientSurrogateEvidence::CompletePatientSample { patients }
    };
    let request = PatientSurrogateRequest { design, evidence };
    let ctx = ExecutionContext::production_default(0);
    let _ = request.evaluate(&ctx);
}

// ---------------------------------------------------------------------------------------------
// PerPopulationStructureSearch
// ---------------------------------------------------------------------------------------------

fn population_table(r: &mut Reader, n: usize, coefficient: f64) -> Option<TabularData> {
    let a: Vec<f64> = r.values(n);
    let b: Vec<f64> = a.iter().map(|v| coefficient * v + 0.5 * r.value()).collect();
    let c: Vec<f64> = b.iter().map(|v| coefficient * v + 0.5 * r.value()).collect();
    TabularData::from_f64_columns([
        ("v0", a.as_slice()),
        ("v1", b.as_slice()),
        ("v2", c.as_slice()),
    ])
    .ok()
}

fn per_population_search(r: &mut Reader) {
    let n = 24 + r.count(16);
    let second_coefficient = if r.flag() { -0.8 } else { 0.3 };
    let first = population_table(r, n, 0.8);
    let second = population_table(r, n, second_coefficient);
    let (Some(first), Some(second)) = (first, second) else {
        return;
    };
    let algorithm = if r.flag() { StaticAlgorithm::Pc } else { StaticAlgorithm::Fci };
    let contract = StaticDiscoveryContract::new(
        algorithm,
        vec![var(0), var(1), var(2)],
        CiTestSpec::named("fisher_z"),
        u64::from(r.byte()),
    );
    let populations = [
        PopulationRows { population: "north", data: &first },
        PopulationRows { population: if r.flag() { "south" } else { "north" }, data: &second },
    ];
    let ctx = ExecutionContext::production_default(u64::from(r.byte()));
    let mut driver = PerPopulationDiscovery::new();
    let _ = driver.run(&contract, &populations, &ctx);
}

// ---------------------------------------------------------------------------------------------
// PowerPriorBetaSelection, PowerPriorGammaSelection
// ---------------------------------------------------------------------------------------------

fn selection_options(r: &mut Reader) -> AlphaSelectionOptions {
    let criterion = if r.flag() {
        AlphaCriterion::EmpiricalBayes
    } else {
        AlphaCriterion::CrossValidated { folds: 2 + r.count(3) }
    };
    let mut options = AlphaSelectionOptions::new(criterion);
    options.grid = vec![0.0, 0.2 + 0.6 * r.unit(), 1.0];
    options.level = if r.flag() { 0.5 + 0.49 * r.unit() } else { r.wild() };
    options.discrepancy_bound = r.flag().then(|| r.unit());
    options.seed = u64::from(r.byte());
    options
}

fn power_prior_beta(r: &mut Reader) {
    let trials = u64::from(r.byte());
    let source = BetaSource {
        base: BetaHyperparameters { alpha: 0.5 + 2.0 * r.unit(), beta: 0.5 + 2.0 * r.unit() },
        successes: u64::from(r.byte()) % (trials + 1),
        trials,
    };
    let n = 2 + r.count(10);
    let outcomes = r.flags(n);
    let options = selection_options(r);
    let _ = select_beta_prior(source, &outcomes, &options);
    let _ = select_beta_power_prior(source, &outcomes, &options);
}

fn power_prior_gamma(r: &mut Reader) {
    let source = GammaSource {
        base: GammaHyperparameters { shape: 0.5 + 2.0 * r.unit(), rate: 0.5 + 2.0 * r.unit() },
        total_count: u64::from(r.byte()),
        exposure: 1.0 + f64::from(r.byte()),
    };
    let n = 2 + r.count(10);
    let counts: Vec<u64> = (0..n).map(|_| u64::from(r.byte() % 12)).collect();
    let options = selection_options(r);
    let _ = select_gamma_prior(source, &counts, &options);
    let _ = select_gamma_power_prior(source, &counts, &options);
}

// ---------------------------------------------------------------------------------------------
// SampledObservationRecovery
// ---------------------------------------------------------------------------------------------

/// The binary missingness m-graph `O -> X0, O -> X1, X0 -> X1, O -> R0, X0 -> R1` with proxies.
fn recovery_graph() -> Option<Admg> {
    let (k, m) = (2u32, 1u32);
    let mut graph = Admg::with_variables(3 * k + m);
    let node = DenseNodeId::from_raw;
    let mut edges = vec![(0, 1), (2, 0), (2, 1), (2, 3), (0, 4)];
    for i in 0..k {
        edges.push((i, 2 * k + m + i));
        edges.push((k + m + i, 2 * k + m + i));
    }
    for (a, b) in edges {
        graph.insert_directed(node(a), node(b)).ok()?;
    }
    Some(graph)
}

fn recovery_catalog() -> Option<EvidenceCatalog> {
    let population = "clinic";
    let snapshot = "snap-observed";
    let v = VariableId::from_raw;
    let regime = EvidenceRegime::try_new(
        RegimeId::from_raw(7),
        RegimeKind::Observational,
        EvidenceKind::Available,
        [],
        [],
        (2..7).map(v).collect::<Vec<_>>(),
        population,
        DistributionAvailability::Joint,
    )
    .ok()?;
    let mut labelled = regime;
    labelled.label = Some(Arc::from("observed"));
    let coordinates = (0..7)
        .map(|n| VariableCoordinate {
            variable: v(n),
            domain: if n >= 5 {
                VariableDomain::Categorical { cardinality: 3 }
            } else {
                VariableDomain::Binary
            },
            unit: None,
        })
        .collect::<Vec<_>>();
    Some(EvidenceCatalog {
        environments: Arc::from([Environment::try_new(population, coordinates, []).ok()?]),
        regimes: Arc::from([labelled]),
        bindings: Arc::from([RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(7),
            snapshot_identity: Arc::from(snapshot),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        }]),
        target_sampling: None,
    })
}

fn sampled_observation_recovery(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let (Some(graph), Some(catalog)) = (recovery_graph(), recovery_catalog()) else {
        return;
    };
    let query = ObservationRecoveryQuery {
        population: Arc::from("clinic"),
        observed_regime: RegimeId::from_raw(7),
        partially_observed: vec![
            PartiallyObserved { variable: var(0), response: var(3), proxy: var(5) },
            PartiallyObserved { variable: var(1), response: var(4), proxy: var(6) },
        ]
        .into(),
        fully_observed: vec![var(2)].into(),
    };
    let mut effect_graph = Admg::empty();
    for n in 0..3 {
        if effect_graph.add_node(NodeRef::Static(var(n))).is_err() {
            return;
        }
    }
    for (a, b) in [(0, 1), (2, 0), (2, 1)] {
        let _ = effect_graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b));
    }
    let effect = RecoveredEffectQuery {
        graph: effect_graph,
        outcomes: Arc::from([var(1)]),
        treatments: Arc::from([var(0)]),
    };
    let Ok(derivation) =
        derive_sampled_recovery(&graph, &query, &catalog, &effect, RecoveryLimits::default(), &ctx)
    else {
        return;
    };
    let n = 4 + r.count(20);
    let rows: Vec<ObservationRow> = (0..n)
        .map(|i| {
            let responses = r.byte() & 3;
            ObservationRow {
                id: i as u64,
                pattern: ObservationPattern {
                    responses,
                    proxies: r.byte() & responses,
                    fully: r.byte() & 1,
                },
            }
        })
        .collect();
    let input = SampledObservationInput {
        snapshot_id: if r.byte().is_multiple_of(16) {
            "other".into()
        } else {
            "snap-observed".into()
        },
        rows,
    };
    let config = SampledRecoveryConfig::new(2 + r.count(20), r.seed());
    let _ = estimate_sampled_recovery(&derivation, &input, &config, &ctx);
}

// ---------------------------------------------------------------------------------------------
// Survival
// ---------------------------------------------------------------------------------------------

fn survival(r: &mut Reader) {
    let n = 8 + r.count(24);
    let duration: Vec<f64> = (0..n).map(|_| 0.01 + r.unit() * 3.0).collect();
    let event_code: Vec<i64> = (0..n).map(|_| i64::from(r.byte() % 3)).collect();
    let treated: Vec<bool> = (0..n).map(|i| if i < 4 { i % 2 == 0 } else { r.flag() }).collect();
    let rows = SurvivalRows {
        duration: &duration,
        event_code: &event_code,
        treated: &treated,
        delayed_entry: None,
    };
    let times = [0.0, 1.0, 2.0, 3.0];
    let mut survival = Vec::with_capacity(n * times.len());
    for _ in 0..n {
        let mut level = 1.0;
        for _ in 0..times.len() {
            survival.push(level);
            level *= 0.7 + 0.3 * r.unit();
        }
    }
    let censoring =
        KnownCensoring { times: &times, survival: &survival, minimum_probability: 0.05 };
    let tau = if r.flag() { 1.0 + 2.0 * r.unit() } else { r.wild() };
    let endpoint = if r.flag() {
        SurvivalEndpoint::Survival
    } else {
        SurvivalEndpoint::CumulativeIncidence { target_cause: i64::from(r.byte() % 3) }
    };
    let _ = randomized_survival_ipcw_summary(&rows, &censoring, tau, endpoint);
}

// ---------------------------------------------------------------------------------------------
// TemporalFixedPopulation
// ---------------------------------------------------------------------------------------------

fn temporal_mechanism(node: &str, intercept: f64, parents: &[(&str, f64)]) -> MechanismWire {
    MechanismWire {
        node: node.into(),
        intercept,
        parent_coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        noise_halfwidth: None,
    }
}

fn temporal_fixed_population(r: &mut Reader) {
    let names: Vec<String> = (0..4).map(|i| format!("unit-{i}")).collect();
    let edges = [
        ("covariate_0", "covariate_1"),
        ("action_0", "covariate_1"),
        ("covariate_0", "outcome"),
        ("action_0", "outcome"),
        ("covariate_1", "outcome"),
        ("action_1", "outcome"),
    ]
    .iter()
    .map(|(p, c)| ((*p).to_owned(), (*c).to_owned()))
    .collect();
    let factual = names
        .iter()
        .map(|unit| {
            let noise = [r.unit() * 2.0 - 1.0, r.unit() * 2.0 - 1.0, r.unit() * 2.0 - 1.0];
            let a = [f64::from(r.byte() % 2), f64::from(r.byte() % 2)];
            let l0 = 1.0 + noise[0];
            let l1 = 0.5 + 0.8 * l0 + 1.5 * a[0] + noise[1];
            let y = -1.0 + 0.5 * l0 + 0.7 * a[0] + 2.0 * l1 + 1.2 * a[1] + noise[2];
            FactualUnitWire {
                unit: unit.clone(),
                history: format!("hist-{unit}"),
                times: [0, 1],
                values: [
                    l0,
                    a[0],
                    l1,
                    a[1],
                    if r.byte().is_multiple_of(32) { r.wild() } else { y },
                ],
            }
        })
        .collect();
    let plus = f64::from(r.byte() % 2);
    let request = TemporalCounterfactualRequestWire {
        graph: TemporalGraphWire { horizon: 2, edges, latent_confounding: false },
        fit: FitWire {
            fit_id: "fit-fuzz".into(),
            mechanisms: vec![
                temporal_mechanism("covariate_0", 1.0, &[]),
                temporal_mechanism("covariate_1", 0.5, &[("covariate_0", 0.8), ("action_0", 1.5)]),
                temporal_mechanism(
                    "outcome",
                    -1.0,
                    &[
                        ("covariate_0", 0.5),
                        ("action_0", 0.7),
                        ("covariate_1", 2.0),
                        ("action_1", 1.2),
                    ],
                ),
            ],
        },
        snapshot: "snapshot-1".into(),
        factual,
        plus: ActionHistoryWire {
            name: "always_treat".into(),
            times: [0, 1],
            actions: [plus, plus],
            units: names.clone(),
        },
        minus: ActionHistoryWire {
            name: "never_treat".into(),
            times: [0, 1],
            actions: [0.0, 0.0],
            units: names,
        },
    };
    let ctx = ExecutionContext::production_default(0);
    let mut executor = TemporalExecutor::new();
    let _ = execute_selective(&mut executor, &request, &ctx);
}

// ---------------------------------------------------------------------------------------------
// TemporalLinearPrediction
// ---------------------------------------------------------------------------------------------

fn temporal_linear_prediction(r: &mut Reader) {
    let n = 16 + r.count(24);
    let cols: Vec<Vec<f64>> = (0..2).map(|_| r.values(n)).collect();
    let Some(data) = series(&cols) else {
        return;
    };
    let Some(one) = NonZeroU32::new(1) else {
        return;
    };
    let parents = vec![
        LaggedColumn { variable: var(1), lag: Lag::historical(one) },
        LaggedColumn { variable: var(0), lag: Lag::historical(one) },
    ];
    let policy = KernelPolicy::default_policy();
    if let Ok(predictor) = TemporalLinearPredictor::fit(&data, var(0), parents, &policy) {
        let held = var(r.count(2));
        let level = r.wild();
        let _ = predictor.predict_conditional(&data, held, level, &policy);
    }
}

// ---------------------------------------------------------------------------------------------
// TemporalMediationCpdag, TemporalMediationDag
// ---------------------------------------------------------------------------------------------

fn mediation_inputs(
    r: &mut Reader,
) -> Option<(TimeSeriesData, IdentifiedEstimand, MediationQuery)> {
    let n = 20 + r.count(20);
    let cols: Vec<Vec<f64>> = (0..3).map(|_| r.values(n)).collect();
    let data = series(&cols)?;
    let estimand = IdentifiedEstimand::new(
        "temporal_mediation.total",
        Arc::from([]),
        Arc::from([]),
        Arc::from([var(1)]),
        ExprId::from_raw(0),
        None,
    );
    let contrast = match r.byte() % 3 {
        0 => MediationContrast::Total,
        1 => MediationContrast::NaturalDirect,
        _ => MediationContrast::NaturalIndirect,
    };
    let query = MediationQuery::binary(var(0), var(2), vec![var(1)], contrast);
    Some((data, estimand, query))
}

fn temporal_mediation_cpdag(r: &mut Reader) {
    let Some((data, estimand, query)) = mediation_inputs(r) else {
        return;
    };
    let mut estimator = TemporalMediationEstimator::new();
    estimator.allow_natural_controlled_alias = r.flag();
    let ctx = ExecutionContext::production_default(u64::from(r.byte()));
    let _ = estimator.estimate(&data, &estimand, &query, &ctx);
}

fn temporal_mediation_dag(r: &mut Reader) {
    let mut graph = TemporalDag::empty();
    let mut ids = Vec::new();
    for variable in 0..3 {
        for lag in 0..2 {
            if let Ok(id) = graph.add_lagged(var(variable), Lag::from_raw(lag)) {
                ids.push(id);
            }
        }
    }
    for _ in 0..r.count(8) {
        let (a, b) = (usize::from(r.byte()), usize::from(r.byte()));
        if let (Some(&from), Some(&to)) =
            (ids.get(a % ids.len().max(1)), ids.get(b % ids.len().max(1)))
        {
            let _ = graph.insert_directed(from, to);
        }
    }
    let contrast =
        if r.flag() { MediationContrast::Total } else { MediationContrast::NaturalIndirect };
    let query = MediationQuery::binary(var(0), var(2), vec![var(1)], contrast);
    let _ = TemporalMediationIdentifier::adjustment_nodes(&graph, &query);
    if let Some((data, estimand, query)) = mediation_inputs(r) {
        let mut estimator = TemporalMediationEstimator::new();
        estimator.allow_natural_controlled_alias = true;
        let ctx = ExecutionContext::production_default(u64::from(r.byte()));
        let _ = estimator.effect_surface(&data, &estimand, &query, &ctx);
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&which, rest)) = data.split_first() else {
        return;
    };
    let mut r = Reader(rest);
    match which % 22 {
        0 => conditional_dag(&mut r),
        1 => dose_grid_bias_aware(&mut r),
        2 => external_prior_transport(&mut r),
        3 => horizon_composition(&mut r),
        4 => joint_cells_learner_fit(&mut r),
        5 => joint_outcome_bridge(&mut r),
        6 => joint_panel_response(&mut r),
        7 => joint_panel_time_varying(&mut r),
        8 => mapped_posterior_transfer(&mut r),
        9 => measured_sampled_recovery(&mut r),
        10 => patient_surrogate(&mut r),
        11 => per_population_search(&mut r),
        12 => posterior_affine_bridge(&mut r),
        13 => power_prior_beta(&mut r),
        14 => power_prior_gamma(&mut r),
        15 => sampled_counterfactual_transport(&mut r),
        16 => sampled_observation_recovery(&mut r),
        17 => survival(&mut r),
        18 => temporal_fixed_population(&mut r),
        19 => temporal_linear_prediction(&mut r),
        20 => temporal_mediation_cpdag(&mut r),
        _ => temporal_mediation_dag(&mut r),
    }
});
