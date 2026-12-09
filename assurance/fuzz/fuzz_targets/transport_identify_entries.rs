//! Fuzz the transport, identification, measurement-correction and sensitivity entry points. The
//! first byte picks one entry; the remainder is decoded (small tables, graphs, parameters and
//! wire bytes) into that entry's inputs, and the entry is called. Every call accepts the input or
//! returns a typed refusal.
//!
//! Results with a cheap contractual invariant are asserted through `invariants`; the other
//! discarded results carry none, so for them this target checks the absence of panics and undefined
//! behaviour only.
#![no_main]
#![allow(deprecated)]

#[path = "../common/invariants.rs"]
mod invariants;

use std::sync::Arc;

use antecedent::analysis::transported_cohort::{SelectionShiftDeclaration, TargetCohort};
use antecedent::analysis::transported_constructors::{
    AdaptiveTransportRequest, BridgeSelectionDiagram, HistoryAlphabet, MechanismStatus,
    ModelMechanism, SelectionDiagram as PolicyDiagram, TemporalPolicyRequest, TemporalTarget,
    TimeInvariance, TransportedContribution, TransportedPolicyRequest, TransportedSurrogateBridge,
    TransportedSynthesisMethod,
};
use antecedent::analysis::transported_measurement::{
    ErrorParameter, InvarianceDeclaration, PooledDifferentialRequest, PopulationErrorStructure,
    PopulationValidation,
};
use antecedent::analysis::trial_ipw_transport_decision::{
    CompiledTrialIpwTransportDecision, TrialIpwRows, TrialIpwTransportDecisionRequest,
    compile_trial_ipw_transport_decision,
};
use antecedent::estimate::measurement::{
    ExposureMeasurement, ImputationData, SoftExposureCombination,
};
use antecedent::estimate::nested_markov_binary::{
    AdmgDeclaration, FitOptions, NestedMarkovInput, Regime, RegimeCounts,
};
use antecedent::identify::{
    BinaryIvLaw, ClassicalTransportQuery, ConditionalTransportQuery,
    CounterfactualTransportProblem, CounterfactualTransportQuery, CounterfactualTransportSource,
    MixedSourceQuery, MzTransportQuery, ObservationRecoveryQuery, PartiallyObserved,
    RecoveryLimits, SidLimits, ZTransportQuery, ZTransportResult, ZTransportSourceSpec,
};
use antecedent::validate::rosenbaum::{MatchedSet, MatchedSetScore};
use antecedent_contract::bridge::{BridgeScope, TrialEffectPair, TrialLevelValidation};
use antecedent_contract::evidence_ledger::{EvidenceLedger, SourceDeclaration, SourceKind};
use antecedent_contract::{
    ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus, QuantityRole, ReasoningView,
    ScientificQuantity, SlotAvailability,
};
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};
use antecedent_core::{
    ContinuousDomain, ContractIdentities, CounterfactualEvent, CounterfactualEventQuery,
    DependenceGroup, DistributionAvailability, EdgeRoute, Environment, EvidenceCatalog,
    EvidenceKind, EvidenceRegime, ExecutionContext, ExogenousCoupling, GridSpec,
    InterventionAssignment as CoreAssignment, RegimeBinding, RegimeId, RegimeKind,
    ResponseFunctional, ResponseQuery, SamplingDesign, SearchLimits, SemanticDigest,
    TransportQuery, Value, VariableCoordinate, VariableDomain, VariableId, WorldId, WorldSpec,
};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::sensitivity_decision::{SensitivityDecisionSpec, contract_from_artifact};
use antecedent_design::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, EvaluationLimits,
    FiniteSequentialModel, HistoryKey, HistoryStep, ObservationChannel,
};
use antecedent_discovery::selective::DiscoveredStructure;
use antecedent_estimate::measurement::DataBinding;
use antecedent_estimate::transport_scenarios::{PreparedScenarioSet, prepare_transport_scenarios};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    InterventionAssignment as ExprAssignment, LawTolerance,
};
use antecedent_graph::{Admg, Dag, DenseNodeId, SelectionDiagram};
use antecedent_identify::sid::scenarios::{
    ScenarioCoordinate, TransportScenario, TransportScenarioSet, decide_transport_scenarios,
};
use antecedent_io::mechanism_discrepancy_artifact::{
    MeasurementWire, MechanismDiscrepancyRequestWire, ParentWire, PopulationWire,
};
use antecedent_io::msm_sensitivity_adapter::{
    MsmOutcomeLaw, MsmSensitivitySpec, MsmStratum, msm_ate_sensitivity, msm_sensitivity_artifact,
};
use antecedent_io::sensitivity_artifact::{ActionUtility, UtilityTerm};
use antecedent_learn::{
    EffectSupport, FeatureRange, FittedEffect, LearnerProvenance, PortablePredictor, PredictionMap,
};
use antecedent_stats::measurement_error::{
    BinaryErrorRates, DetectionAnchor, DetectionData, DetectionDeclaration, DetectionDirection,
    DetectionFunction, ExposureErrorStructure, ExposureOutcomeCounts, FalsePositiveRate,
    LatentClassConstraints, LatentClassData, LatentClassSettings, SoftExposureData,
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

    fn wilds(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.wild()).collect()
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

    fn flags(&mut self, n: usize) -> Vec<bool> {
        (0..n).map(|_| self.flag()).collect()
    }

    fn word(&mut self) -> u16 {
        let high = u16::from(self.byte());
        let low = u16::from(self.byte());
        (high << 8) | low
    }

    fn rest(&self) -> &'a [u8] {
        self.0
    }
}

// ---------------------------------------------------------------------------------------------
// Shared fixtures
// ---------------------------------------------------------------------------------------------

fn var(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// One of the four graph variables, or an unknown fifth.
fn pick_var(r: &mut Reader) -> VariableId {
    var(u32::from(r.byte() % 5))
}

fn pick_set(r: &mut Reader, max: usize) -> Arc<[VariableId]> {
    let n = r.count(max);
    let list: Vec<VariableId> = (0..n).map(|_| pick_var(r)).collect();
    Arc::from(list)
}

const DIRECTED: [(u32, u32); 6] = [(0, 1), (1, 2), (2, 3), (0, 3), (0, 2), (1, 3)];
const BIDIRECTED: [(u32, u32); 4] = [(0, 3), (1, 3), (1, 2), (0, 2)];

/// A four-variable graph whose directed edges are the low bits of `mask` and whose bidirected
/// edges are bits eight and up.
fn graph(mask: u16) -> Admg {
    let mut graph = Admg::with_variables(4);
    for (index, (from, to)) in DIRECTED.iter().enumerate() {
        if (mask >> index) & 1 == 1 {
            let _ = graph.insert_directed(DenseNodeId::from_raw(*from), DenseNodeId::from_raw(*to));
        }
    }
    for (index, (a, b)) in BIDIRECTED.iter().enumerate() {
        if (mask >> (8 + index)) & 1 == 1 {
            let _ = graph.insert_bidirected(DenseNodeId::from_raw(*a), DenseNodeId::from_raw(*b));
        }
    }
    graph
}

fn search_limits(r: &mut Reader) -> SearchLimits {
    SearchLimits { operations: 50 + 15 * usize::from(r.byte()), depth: 2 + r.count(14) }
}

/// A catalog over the four binary variables for the populations `source` and `target`.
fn catalog() -> Option<EvidenceCatalog> {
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
    EvidenceCatalog::try_new(environments, [], [], None).ok()
}

fn quantity(name: &str, population: &str, regime: &str, functional: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: "u".into(),
        population_id: population.into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn refutation_target() -> RefutationTarget {
    RefutationTarget::scalar_average_effect(
        TargetQuadrant { temporal: false, bayesian: false },
        [0; 32],
    )
}

// ---------------------------------------------------------------------------------------------
// Constructors of the transported routes
// ---------------------------------------------------------------------------------------------

fn adaptive_trial(r: &mut Reader) {
    let units = r.count(24);
    let label_count = 1 + r.count(4);
    let labels: Vec<String> = (0..label_count).map(|i| format!("stratum{i}")).collect();
    let strata: Vec<usize> =
        (0..units).map(|_| usize::from(r.byte()) % (label_count + 1)).collect();
    let law = r.units(label_count);
    let request = AdaptiveTransportRequest {
        contract: None,
        control_arm: r.count(3),
        diagram: None,
        stratum_labels: &labels,
        target_stratum_law: if r.flag() { Some(law.as_slice()) } else { None },
        treatment_arm: r.count(3),
        trial_population: "trial",
        unit_strata: &strata,
    };
    let _ = antecedent::analysis::transported_constructors::transport_adaptive_trial(&request);
}

fn alarm_model(sensitivity: f64, specificity: f64) -> MeasurementModel {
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
                sensitivity,
                specificity,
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
                channel: Some(ObservationChannel { measurement: alarm_model(0.75, 0.75) }),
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
    let diagram = PolicyDiagram {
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
    let _ =
        antecedent::analysis::transported_constructors::evaluate_transported_policy(&request, &ctx);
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
    let _ =
        antecedent::analysis::transported_constructors::evaluate_temporal_policy(&request, &ctx);
}

fn claim_envelope(r: &mut Reader) -> ClaimEnvelope {
    ClaimEnvelope::new(
        digest(r.byte()),
        ContractIdentities::new(
            digest(10),
            digest(11),
            Some(digest(12)),
            Some(digest(13)),
            digest(14),
            digest(15),
            digest(16),
        ),
        ClaimKind::Point,
        Some(r.unit()),
        Some(Arc::from("units")),
        ReasoningView::new(
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
        ),
        ClaimDomains::new(
            DomainStatus::Identified,
            DomainStatus::Supported,
            DomainStatus::Evaluated,
        ),
        None,
        [Arc::<str>::from("prior:p0")],
    )
}

fn surrogate_bridge(r: &mut Reader) {
    let pair_count = r.count(6);
    let trials: Vec<TrialEffectPair> = (0..pair_count)
        .map(|_| TrialEffectPair { surrogate_effect: r.wild(), terminal_effect: r.wild() })
        .collect();
    let min_trials = u32::from(r.byte() % 8);
    let min_r_squared = r.unit();
    let selection_targets = if r.flag() { vec!["Y".to_owned()] } else { Vec::new() };
    let bridge = TransportedSurrogateBridge {
        surrogate: quantity("S", "source", "observational", "mean"),
        terminal: quantity("Y", "source", "observational", "mean"),
        validation: TrialLevelValidation { trials, min_trials, min_r_squared },
        validated_in: BridgeScope {
            population_id: "source".into(),
            regime_id: "observational".into(),
        },
        validation_evidence: "validation".into(),
        diagram: BridgeSelectionDiagram {
            source_population: "source".into(),
            target_population: "target".into(),
            selection_targets,
        },
        terminal_variable: "Y".into(),
        relation_modifiers: Vec::new(),
    };
    let claim = claim_envelope(r);
    let _ = antecedent::analysis::transported_constructors::surrogate_bridge_response(
        &bridge, &claim, "provider",
    );
}

fn synthesis_pooling(r: &mut Reader) {
    let mut ledger = EvidenceLedger::new();
    let mut contributions = Vec::new();
    let sources = r.count(3);
    for index in 0..sources {
        let Ok(source) = ledger
            .add_source(SourceDeclaration::new(format!("s{index}"), SourceKind::ExternalClaim))
        else {
            continue;
        };
        contributions.push(TransportedContribution {
            source,
            estimate: r.wild(),
            sampling_variance: r.unit(),
            transport_variance: if r.flag() { Some(r.unit()) } else { None },
        });
    }
    let covariance_len = contributions.len() * contributions.len();
    let sampling_covariance = if r.flag() { Some(r.units(covariance_len)) } else { None };
    let method = TransportedSynthesisMethod::Pool { sampling_covariance };
    let native = if r.flag() { Some("target") } else { None };
    let _ = antecedent::analysis::transported_constructors::transported_synthesis_response(
        &mut ledger,
        "synthesis",
        &contributions,
        &method,
        native,
        quantity("Y", "target", "observational", "mean"),
        "provider",
    );
}

// ---------------------------------------------------------------------------------------------
// Transported measurement models
// ---------------------------------------------------------------------------------------------

fn measurement_transport(r: &mut Reader) {
    let models = vec![alarm_model(r.unit(), r.unit())];
    let structure = match r.byte() % 3 {
        0 => None,
        1 => Some(PopulationErrorStructure::Differential { declarer: "declarer".into() }),
        _ => Some(PopulationErrorStructure::Invariant(InvarianceDeclaration::new(
            "plant_a",
            "plant_b",
            "declarer",
            &[ErrorParameter::Sensitivity, ErrorParameter::Specificity],
        ))),
    };
    let binding = DataBinding {
        population_id: if r.flag() { "plant_a".into() } else { "plant_b".into() },
        regime_id: "operations".into(),
        arm_id: None,
        representation: RepresentationVersion {
            coordinate_system_id: "alarm_panel".into(),
            version: 1,
        },
    };
    let _ = antecedent::analysis::transported_measurement::transport_measurement_model(
        &models,
        structure.as_ref(),
        &binding,
    );
}

fn pooled_differential(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let source_count = r.count(4);
    let sources: Vec<PopulationValidation> = (0..source_count)
        .map(|i| PopulationValidation {
            population: format!("p{i}"),
            true_positive: u64::from(r.byte()),
            false_positive: u64::from(r.byte()),
            true_negative: u64::from(r.byte()),
            false_negative: u64::from(r.byte()),
        })
        .collect();
    let target = PopulationValidation {
        population: "target".to_owned(),
        true_positive: u64::from(r.byte()),
        false_positive: u64::from(r.byte()),
        true_negative: u64::from(r.byte()),
        false_negative: u64::from(r.byte()),
    };
    let request = PooledDifferentialRequest {
        draws: r.count(64),
        observed_positive: u64::from(r.byte()),
        observed_total: u64::from(r.byte()),
        sources: &sources,
        target_population: "target",
        target_validation: if r.flag() { Some(&target) } else { None },
    };
    let _ = antecedent::analysis::transported_measurement::transport_pooled_differential_prevalence(
        request, &ctx,
    );
}

// ---------------------------------------------------------------------------------------------
// Measurement-error corrections
// ---------------------------------------------------------------------------------------------

fn detection_prevalence(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let n = r.count(24);
    let detected = r.flags(n);
    let covariate = r.units(n);
    let data = DetectionData { detected: &detected, covariate: &covariate };
    let declaration = match r.byte() % 3 {
        0 => DetectionDeclaration::Full(DetectionFunction::Logistic {
            intercept: r.wild(),
            slope: r.wild(),
            intercept_variance: r.unit() * 0.1,
            covariance: 0.0,
            slope_variance: r.unit() * 0.1,
        }),
        1 => DetectionDeclaration::Full(DetectionFunction::Table {
            knots: vec![0.0, 0.5, 1.0],
            values: r.units(3),
        }),
        _ => DetectionDeclaration::Partial {
            direction: if r.flag() {
                DetectionDirection::Nondecreasing
            } else {
                DetectionDirection::Nonincreasing
            },
            anchors: vec![DetectionAnchor {
                covariate: r.unit(),
                lower: r.unit() * 0.5,
                upper: 0.5 + r.unit() * 0.5,
            }],
        },
    };
    let false_positive = FalsePositiveRate { rate: r.unit() * 0.2, variance: r.unit() * 0.01 };
    let min_net_detection = r.unit() * 0.5;
    let _ = antecedent::estimate::measurement::correct_detection_dependent_prevalence(
        &data,
        &declaration,
        &false_positive,
        min_net_detection,
        &ctx,
    );
}

fn error_rates(r: &mut Reader) -> BinaryErrorRates {
    BinaryErrorRates {
        sensitivity: r.unit(),
        specificity: r.unit(),
        sensitivity_variance: r.unit() * 0.01,
        specificity_variance: r.unit() * 0.01,
    }
}

fn exposure_misclassification(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let cases = u64::from(r.byte());
    let controls = u64::from(r.byte());
    let counts = ExposureOutcomeCounts {
        cases,
        controls,
        exposed_cases: u64::from(r.byte()) % (cases + 1),
        exposed_controls: u64::from(r.byte()) % (controls + 1),
    };
    let structure = if r.flag() {
        ExposureErrorStructure::Shared(error_rates(r))
    } else {
        ExposureErrorStructure::ByOutcome { controls: error_rates(r), cases: error_rates(r) }
    };
    let min_youden = r.unit() * 0.5;
    let _ = antecedent::estimate::measurement::correct_exposure_misclassification(
        &counts, &structure, min_youden, &ctx,
    );
}

fn impute_exposure(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let n = 20 + r.count(12);
    let outcome = r.units(n);
    let covariates = r.units(n);
    let probability = r.units(n);
    let declaration = ExposureMeasurement::Soft { probability };
    let data = ImputationData { outcome: &outcome, covariates: &covariates, covariate_count: 1 };
    let draw_count = 2 + r.count(3);
    let seed = u64::from(r.byte());
    let _ = antecedent::estimate::measurement::impute_exposure(
        &declaration,
        &data,
        draw_count,
        seed,
        &ctx,
    );
}

fn repeat_codings(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let units = 8 + r.count(32);
    let coding_count = 3;
    let codings: Vec<u8> = (0..units * coding_count).map(|_| r.byte() % 2).collect();
    let data =
        LatentClassData { codings: &codings, units, coding_count, categories: 2, latent_levels: 2 };
    let constraints = LatentClassConstraints { exchangeable: r.flag(), lowest_level: None };
    let settings = LatentClassSettings {
        starts: 1 + r.count(2),
        max_iterations: 1 + r.count(40),
        tolerance: 1e-6,
        min_separation: 0.05,
        seed: u64::from(r.byte()),
    };
    let _ =
        antecedent::estimate::measurement::fit_repeat_codings(&data, &constraints, &settings, &ctx);
}

fn soft_exposure(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let n = r.count(32);
    let outcome = r.units(n);
    let probability = r.units(n);
    let covariates = r.units(n);
    let draw_len = r.count(16);
    let draws = r.units(draw_len);
    let data = SoftExposureData {
        outcome: &outcome,
        probability: &probability,
        covariates: &covariates,
        covariate_count: 1,
    };
    let combination = match r.byte() % 3 {
        0 => SoftExposureCombination::PosteriorMean,
        1 => SoftExposureCombination::MultipleImputation {
            draw_count: 2 + r.count(6),
            seed: u64::from(r.byte()),
        },
        _ => SoftExposureCombination::SuppliedDraws { draws: &draws, draw_count: r.count(4) },
    };
    let _ =
        antecedent::estimate::measurement::correct_soft_exposure_effect(&data, &combination, &ctx);
}

fn nested_markov_pilot(r: &mut Reader) {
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
    let options = FitOptions { max_iterations: 1 + r.count(300), ..FitOptions::default() };
    let _ = antecedent::estimate::nested_markov_binary::published_nested_markov_pilot(
        &input, &options, &ctx,
    );
}

// ---------------------------------------------------------------------------------------------
// Identification
// ---------------------------------------------------------------------------------------------

fn admg_conditional(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let mask = r.word();
    let Some(catalog) = catalog() else {
        return;
    };
    let targets: Vec<VariableId> = pick_set(r, 2).to_vec();
    let Ok(diagram) = SelectionDiagram::try_new(graph(mask), Arc::<[VariableId]>::from(targets))
    else {
        return;
    };
    let query = ConditionalTransportQuery {
        base: ClassicalTransportQuery {
            outcomes: pick_set(r, 2),
            treatments: pick_set(r, 2),
            source: Arc::from("source"),
            target: Arc::from("target"),
        },
        conditioned_on: pick_set(r, 2),
    };
    let limits = search_limits(r);
    let _ = antecedent::identify::decide_admg_conditional_transport(
        &diagram, &query, &catalog, limits, &ctx,
    );
}

fn counterfactual_transport(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let Some(catalog) = catalog() else {
        return;
    };
    let n = 2 + u32::from(r.byte() % 2);
    let variables: Vec<(VariableId, Vec<f64>)> = (0..n).map(|i| (var(i), vec![0.0, 1.0])).collect();
    let mut directed = Vec::new();
    if r.flag() {
        directed.push((var(0), var(1)));
    }
    if r.flag() && n > 2 {
        directed.push((var(1), var(2)));
    }
    let mut bidirected = Vec::new();
    if r.flag() {
        bidirected.push((var(0), var(n - 1)));
    }
    let Ok(problem) = CounterfactualTransportProblem::new(&variables, &directed, &bidirected)
    else {
        return;
    };
    let level = f64::from(r.byte() % 2);
    let Ok(world) = WorldSpec::new([(var(0), level)], Vec::<EdgeRoute>::new()) else {
        return;
    };
    let Ok(event) = CounterfactualEvent::new(WorldId::new(0), var(1), f64::from(r.byte() % 2))
    else {
        return;
    };
    let Ok(event_query) = CounterfactualEventQuery::new(
        vec![world],
        ExogenousCoupling::SharedLatentExogenous,
        vec![event],
        Vec::<CounterfactualEvent>::new(),
    ) else {
        return;
    };
    let source = CounterfactualTransportSource {
        population: Arc::from("source"),
        selection_targets: pick_set(r, 1),
        controllable: pick_set(r, 2),
    };
    let query = CounterfactualTransportQuery {
        event: event_query,
        sources: Arc::from(vec![source]),
        target: Arc::from("target"),
    };
    let limits = search_limits(r);
    let _ = antecedent::identify::identify_counterfactual_transport(
        &problem, &query, &catalog, limits, &ctx,
    );
}

fn source_specs(r: &mut Reader) -> Arc<[ZTransportSourceSpec]> {
    let n = 1 + r.count(1);
    let mut specs = Vec::new();
    for index in 0..n {
        let assignment_count = r.count(1);
        let assignments: Vec<CoreAssignment> = (0..assignment_count)
            .map(|_| CoreAssignment { variable: pick_var(r), value: Value::Bool(r.flag()) })
            .collect();
        specs.push(ZTransportSourceSpec {
            population: Arc::from(if index == 0 { "source" } else { "source2" }),
            controllable: pick_set(r, 2),
            experiment_assignment: Arc::from(assignments),
            selection_targets: pick_set(r, 1),
        });
    }
    Arc::from(specs)
}

fn mixed_source(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let mask = r.word();
    let Some(catalog) = catalog() else {
        return;
    };
    let query = MixedSourceQuery {
        outcomes: pick_set(r, 2),
        treatments: pick_set(r, 2),
        target: Arc::from("target"),
        sources: source_specs(r),
    };
    let limits = search_limits(r);
    let _ = antecedent::identify::decide_mixed_source(&graph(mask), &query, &catalog, limits, &ctx);
}

fn mz_transport(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let mask = r.word();
    let Some(catalog) = catalog() else {
        return;
    };
    let query = MzTransportQuery {
        outcomes: pick_set(r, 2),
        treatments: pick_set(r, 2),
        target: Arc::from("target"),
        sources: source_specs(r),
    };
    let limits = search_limits(r);
    let _ = antecedent::identify::decide_mz_transport(&graph(mask), &query, &catalog, limits, &ctx);
}

fn observation_recovery(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let mask = r.word();
    let Some(catalog) = catalog() else {
        return;
    };
    let partial_count = r.count(2);
    let partials: Vec<PartiallyObserved> = (0..partial_count)
        .map(|_| PartiallyObserved {
            variable: pick_var(r),
            response: pick_var(r),
            proxy: pick_var(r),
        })
        .collect();
    let query = ObservationRecoveryQuery {
        population: Arc::from("target"),
        observed_regime: RegimeId::from_raw(u32::from(r.byte() % 3)),
        partially_observed: Arc::from(partials),
        fully_observed: pick_set(r, 2),
    };
    let limits = RecoveryLimits { search: search_limits(r), ..RecoveryLimits::default() };
    let _ = antecedent::identify::decide_observation_recovery(
        &graph(mask),
        &query,
        &catalog,
        None,
        limits,
        &ctx,
    );
}

fn binary_iv_bounds(r: &mut Reader) {
    let mut cells = [[0.0_f64; 4]; 2];
    for arm in &mut cells {
        let raw: Vec<f64> = r.units(4);
        let total: f64 = raw.iter().sum::<f64>() + 1e-3;
        for (cell, value) in arm.iter_mut().zip(raw) {
            *cell = value / total;
        }
    }
    let law = BinaryIvLaw { cells };
    invariants::checked(antecedent::identify::binary_iv_ate_bounds(law));
}

/// The registered four-variable z-transport graph `W -> Z -> X -> Y`, `W -> Y`, with bidirected
/// `W <-> Y`, `Z <-> Y`, `Z <-> X`.
fn z_diagram() -> Option<SelectionDiagram> {
    SelectionDiagram::try_new(graph(0x070F), Arc::<[VariableId]>::from([])).ok()
}

fn z_query(r: &mut Reader) -> ZTransportQuery {
    let treatment = if r.byte().is_multiple_of(4) { pick_var(r) } else { var(2) };
    ZTransportQuery {
        outcomes: Arc::from([var(3)]),
        treatments: Arc::from([treatment]),
        controllable: Arc::from([var(1)]),
        experiment_assignment: Arc::from([CoreAssignment {
            variable: var(1),
            value: Value::Bool(r.flag()),
        }]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    }
}

/// A catalog that holds the two experimental regimes `do(Z = 0)` and `do(Z = 1)` of the source.
fn z_catalog() -> Option<EvidenceCatalog> {
    let coordinates = [0, 1, 2, 3].map(|raw| VariableCoordinate {
        variable: var(raw),
        domain: VariableDomain::Binary,
        unit: None,
    });
    let environments =
        vec![Environment::try_new("source", coordinates, Arc::<[VariableId]>::from([])).ok()?];
    let measured: Arc<[VariableId]> = Arc::from([var(0), var(1), var(2), var(3)]);
    let mut regimes = Vec::new();
    for level in [false, true] {
        regimes.push(
            EvidenceRegime::try_new(
                RegimeId::from_raw(u32::from(level)),
                RegimeKind::Experimental,
                EvidenceKind::Available,
                [var(1)],
                [CoreAssignment { variable: var(1), value: Value::Bool(level) }],
                Arc::clone(&measured),
                "source",
                DistributionAvailability::Joint,
            )
            .ok()?,
        );
    }
    let bindings = [false, true].map(|level| RegimeBinding {
        dataset_identity: None,
        regime: RegimeId::from_raw(u32::from(level)),
        snapshot_identity: Arc::from(format!("do-z-{}", u8::from(level))),
        schema_names: Arc::from([]),
        sampling: SamplingDesign::Independent,
        weights: None,
        dependence: DependenceGroup::IndependentStudies,
    });
    EvidenceCatalog::try_new(environments, regimes, bindings, None).ok()
}

/// The source law `P(W, X, Y | do(Z = 0))`, factorised from the supplied probabilities.
fn z_data(r: &mut Reader) -> Option<ExactTransportData> {
    let mut probability = || f64::from(r.byte().clamp(1, 254)) / 255.0;
    let (pw, px, py) = (probability(), probability(), probability());
    let mut probabilities = Vec::with_capacity(8);
    for wv in [false, true] {
        for xv in [false, true] {
            for yv in [false, true] {
                probabilities.push(
                    (if wv { pw } else { 1.0 - pw })
                        * (if xv { px } else { 1.0 - px })
                        * (if yv == xv { py } else { 1.0 - py }),
                );
            }
        }
    }
    let law = ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(0),
        [ExprAssignment::concrete(var(1), Value::Bool(false))],
        [var(0), var(2), var(3)].map(|variable| DiscreteAxis {
            variable,
            values: Arc::from([Value::Bool(false), Value::Bool(true)]),
        }),
        probabilities,
        "do-z-0",
        LawTolerance::default(),
    )
    .ok()?;
    ExactTransportData::try_new([law], 128).ok()
}

fn z_identification(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let Some(diagram) = z_diagram() else {
        return;
    };
    let query = z_query(r);
    let limits = SidLimits { steps: 50 + 100 * usize::from(r.byte()), depth: 4 + r.count(60) };
    let Ok(result) = antecedent::identify::identify_z_transport(&diagram, &query, limits, &ctx)
    else {
        return;
    };
    if let Some(open) = catalog() {
        let _ = antecedent::identify::decide_z_transport_inspecting(
            &diagram, &query, &open, limits, &ctx,
        );
    }
    let ZTransportResult::Identified(proof) = result else {
        return;
    };
    let Some(catalog) = z_catalog() else {
        return;
    };
    let _ = antecedent::identify::bind_z_transport_catalog(&diagram, &query, &proof, &catalog);
}

fn z_sensitivity(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let Some(diagram) = z_diagram() else {
        return;
    };
    let query = z_query(r);
    let Ok(ZTransportResult::Identified(proof)) =
        antecedent::identify::identify_z_transport(&diagram, &query, SidLimits::default(), &ctx)
    else {
        return;
    };
    let Some(catalog) = z_catalog() else {
        return;
    };
    let Ok(functional) =
        antecedent::identify::bind_z_transport_catalog(&diagram, &query, &proof, &catalog)
    else {
        return;
    };
    let Some(data) = z_data(r) else {
        return;
    };
    let max_fraction = r.unit();
    let threshold = if r.flag() { Some(r.unit() - 0.5) } else { None };
    let _ = antecedent::validate::z_transport_mechanism_sensitivity(
        &diagram,
        &functional,
        &data,
        max_fraction,
        threshold,
        &ctx,
    );
}

// ---------------------------------------------------------------------------------------------
// Scenario sets, cohorts and the raw-trial decision
// ---------------------------------------------------------------------------------------------

fn scenario(name: &str, selections: &[u32]) -> Option<TransportScenario> {
    let mut graph = Admg::with_variables(3);
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).ok()?;
    }
    graph.insert_bidirected(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).ok()?;
    let selections: Vec<VariableId> = selections.iter().copied().map(var).collect();
    Some(TransportScenario {
        name: Arc::from(name),
        diagram: SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from(selections)).ok()?,
        weight: None,
        coordinates: [(0, "z"), (1, "x"), (2, "y")]
            .into_iter()
            .map(|(id, label)| ScenarioCoordinate {
                variable: var(id),
                name: Arc::from(label),
                domain: VariableDomain::Binary,
                unit: None,
            })
            .collect(),
    })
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

fn scenario_axis(variable: u32) -> DiscreteAxis {
    DiscreteAxis { variable: var(variable), values: Arc::from([Value::f64(0.0), Value::f64(1.0)]) }
}

fn normalised(r: &mut Reader, cells: usize) -> Vec<f64> {
    let raw: Vec<f64> = (0..cells).map(|_| 1.0 + f64::from(r.byte())).collect();
    let total: f64 = raw.iter().sum();
    raw.into_iter().map(|value| value / total).collect()
}

fn scenario_laws(r: &mut Reader) -> Option<ExactTransportData> {
    let source_cells = normalised(r, 4);
    let target_cells = normalised(r, 8);
    let source = ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(1),
        [ExprAssignment::concrete(var(1), Value::f64(1.0))],
        [scenario_axis(0), scenario_axis(2)],
        source_cells,
        "trial",
        LawTolerance::default(),
    )
    .ok()?;
    let target = ExactDiscreteLaw::try_new(
        "target",
        RegimeId::from_raw(0),
        [],
        [scenario_axis(0), scenario_axis(1), scenario_axis(2)],
        target_cells,
        "target",
        LawTolerance::default(),
    )
    .ok()?;
    ExactTransportData::try_new(vec![source, target], 1000).ok()
}

fn scenario_set(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let mut scenarios = Vec::new();
    for (name, selections) in [("standardize", vec![0]), ("direct", vec![]), ("shift", vec![2])] {
        if scenarios.is_empty() || r.flag() {
            let Some(built) = scenario(name, &selections) else {
                return;
            };
            scenarios.push(built);
        }
    }
    let Ok(set) = TransportScenarioSet::try_new(scenarios) else {
        return;
    };
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([var(2)]),
        treatments: Arc::from([var(1)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let (Some(source), Some(target)) = (
        scenario_regime(1, "source", &[1], &[0, 2]),
        scenario_regime(0, "target", &[], &[0, 1, 2]),
    ) else {
        return;
    };
    let Ok(catalog) = EvidenceCatalog::try_new([], vec![source, target], [], None) else {
        return;
    };
    let Ok(decision) = decide_transport_scenarios(
        &set,
        &query,
        &catalog,
        SearchLimits { operations: 20_000, depth: 64 },
        &ctx,
    ) else {
        return;
    };
    let Some(data) = scenario_laws(r) else {
        return;
    };
    let request = Assignment::from_pairs([(var(1), Value::f64(1.0))]);
    let Ok(prepared) = prepare_transport_scenarios(
        decision,
        data,
        request,
        ExactEvaluationLimits::default(),
        &ctx,
    ) else {
        return;
    };
    let _ = PreparedScenarioSet::evaluate(&prepared, &ctx);
    if let Some(fresh) = scenario_laws(r)
        && let Ok(refreshed) = PreparedScenarioSet::refresh(&prepared, fresh, &ctx)
    {
        let _ = PreparedScenarioSet::evaluate(&refreshed, &ctx);
    }
}

fn cohort_effect(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let effect = FittedEffect {
        version: 1,
        features: vec![3, 4],
        intercept: true,
        predictor: PortablePredictor {
            version: 1,
            columns: 3,
            provenance: LearnerProvenance {
                spec: "linear".into(),
                implementation: "fuzz".into(),
                version: "1".into(),
            },
            model: PredictionMap::Linear {
                coefficients: vec![r.wild(), r.unit(), r.unit()],
                logistic: r.flag(),
            },
        },
        support: Some(EffectSupport {
            version: 1,
            rows: 100,
            ranges: vec![FeatureRange { lo: 0.0, hi: 1.0 }, FeatureRange { lo: 0.0, hi: 2.0 }],
        }),
    };
    let rows = 1 + r.count(5);
    let w: Vec<f64> = (0..rows).map(|_| r.unit() * 2.4).collect();
    let z: Vec<f64> = (0..rows).map(|_| r.unit() * 1.2).collect();
    let weight = 1.0 / rows as f64;
    let cohort = TargetCohort {
        population_id: "clinic_b".into(),
        row_ids: (0..rows).map(|i| format!("r{i}")).collect(),
        features: vec!["w".into(), "z".into()],
        columns: vec![w, z],
        weights: vec![weight; rows],
    };
    let shift = if r.flag() {
        Some(SelectionShiftDeclaration::new("clinic_a", "clinic_b", "S", &["z"], &["z", "w"]))
    } else {
        None
    };
    let _ = antecedent::analysis::transported_cohort::transport_cohort_effect(
        &effect,
        &["z".to_owned(), "w".to_owned()],
        "model-1",
        "clinic_a",
        &cohort,
        shift.as_ref(),
        &ctx,
    );
}

fn trial_ipw(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let (treatment, outcome) = (var(0), var(2));
    let mut causal = Admg::with_variables(3);
    if causal.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).is_err() {
        return;
    }
    let Ok(diagram) = SelectionDiagram::try_new(causal, Arc::<[VariableId]>::from([var(1)])) else {
        return;
    };
    let query = TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome,
            treatment: ContinuousDomain::new(treatment, GridSpec::Values(Arc::from([0.0, 1.0]))),
        }),
        "trial",
        "target",
        [treatment],
    );
    let mut coordinate = quantity("2", "target", "do(0=1)-do(0=0)", "average_effect");
    coordinate.units = "score".into();
    let cost = r.unit();
    let decision = DecisionContract {
        actions: vec![
            DecisionAction {
                id: "treat".into(),
                kind: ActionKind::External,
                inputs: vec![coordinate.clone()],
                utility: UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(cost)),
            },
            DecisionAction {
                id: "hold".into(),
                kind: ActionKind::External,
                inputs: vec![coordinate.clone()],
                utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.0)),
            },
        ],
        utility_units: "score".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    };
    let n = 6 + r.count(8);
    let mut selection_probability: Vec<f64> = (0..n).map(|_| 0.05 + 0.9 * r.unit()).collect();
    if r.flag() {
        selection_probability[0] = r.wild();
    }
    let rows = TrialIpwRows {
        unit_ids: (0..n).map(|i| format!("unit-{i}")).collect(),
        outcomes: (0..n).map(|_| 4.0 * r.unit()).collect(),
        treatment: (0..n).map(|i| i % 2 == 0).collect(),
        trial: (0..n).map(|i| i + 2 < n).collect(),
        selection_probability,
        treatment_probability: (0..n).map(|_| 0.05 + 0.9 * r.unit()).collect(),
        draws: 40 + r.count(60),
        seed: u64::from(r.byte()),
    };
    let request =
        TrialIpwTransportDecisionRequest { diagram, query, rows, quantity: coordinate, decision };
    let Ok(handle) = compile_trial_ipw_transport_decision(request) else {
        return;
    };
    let _ = CompiledTrialIpwTransportDecision::execute(&handle, &ctx);
    let _ = CompiledTrialIpwTransportDecision::calibration_candidate(&handle, &ctx);
}

// ---------------------------------------------------------------------------------------------
// Sensitivity
// ---------------------------------------------------------------------------------------------

fn matched_design(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let set_count = r.count(5);
    let sets: Vec<MatchedSet> = (0..set_count)
        .map(|_| {
            let size = 2 + r.count(3);
            let outcomes = if r.flag() { r.wilds(size) } else { r.units(size) };
            MatchedSet { outcomes, treated: r.count(size) }
        })
        .collect();
    let score = if r.flag() { MatchedSetScore::Outcomes } else { MatchedSetScore::AlignedRanks };
    let gamma = 1.0 + 3.0 * r.unit();
    let alpha = 0.01 + 0.2 * r.unit();
    invariants::checked(antecedent::validate::matched_sets_upper_p(&sets, score, gamma));
    let _ = antecedent::validate::matched_sets_break_even(&sets, score, alpha);

    let pair_count = r.count(8);
    let differences = if r.flag() { r.wilds(pair_count) } else { r.units(pair_count) };
    let gamma_count = 1 + r.count(3);
    let gammas: Vec<f64> = (0..gamma_count).map(|_| 1.0 + 2.0 * r.unit()).collect();
    let _ = antecedent::validate::rosenbaum_range(
        refutation_target(),
        &differences,
        &gammas,
        alpha,
        Some(&ctx),
    );
    let vector_differences = vec![differences.clone(), r.units(pair_count)];
    let _ = antecedent::validate::rosenbaum_vector_range(
        refutation_target(),
        &vector_differences,
        &gammas,
        alpha,
        None,
    );
}

fn binary_law(rate: f64) -> MsmOutcomeLaw {
    MsmOutcomeLaw { values: vec![0.0, 1.0], probabilities: vec![1.0 - rate, rate] }
}

fn msm_strata(r: &mut Reader) -> Vec<MsmStratum> {
    let rate = |r: &mut Reader| 0.05 + 0.9 * r.unit();
    (0..2)
        .map(|_| MsmStratum {
            mass: 0.5,
            propensity: 0.1 + 0.8 * r.unit(),
            treated: binary_law(rate(r)),
            control: binary_law(rate(r)),
        })
        .collect()
}

fn msm_bounds(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let strata = msm_strata(r);
    let lambda = if r.flag() { 1.0 + 3.0 * r.unit() } else { r.wild() };
    let _ = antecedent::analysis::msm_sensitivity::published_msm_ate_bounds(&strata, lambda, &ctx);
}

fn sensitivity_decision(r: &mut Reader) {
    let strata = msm_strata(r);
    let mut spec = MsmSensitivitySpec::new(1.1 + 3.0 * r.unit());
    spec.grid_points = 2 + r.count(14);
    if r.flag() {
        spec = spec.with_threshold(r.unit() - 0.5);
    }
    let Ok(result) = msm_ate_sensitivity(&strata, &spec) else {
        return;
    };
    let actions = vec![
        ActionUtility { id: "treat".into(), utility: UtilityTerm::quantity("ate") },
        ActionUtility { id: "skip".into(), utility: UtilityTerm::Const(r.unit() - 0.5) },
    ];
    let mut effect = quantity("ate", "target", "do(a=1)", "msm_ate");
    effect.units = "utils".into();
    let Ok(artifact) = msm_sensitivity_artifact(&result, &effect, &[], actions, "checked-contract")
    else {
        return;
    };
    let Ok(contract) =
        contract_from_artifact(&artifact, StructuralPolicy::RequireInvariantBestAction)
    else {
        return;
    };
    let range = if r.flag() { Some((r.unit() * 2.0, 1.0 + r.unit() * 3.0)) } else { None };
    let weight_count = r.count(4);
    let weights = if r.flag() { Some(r.units(weight_count)) } else { None };
    let decision_spec = SensitivityDecisionSpec { range, weights, sampling_composition: None };
    let _ = antecedent::analysis::sensitivity_decision::evaluate_sensitivity_decision(
        &contract,
        &artifact,
        &decision_spec,
    );
}

fn population_wire(r: &mut Reader, label: &str) -> PopulationWire {
    PopulationWire {
        label: label.to_owned(),
        measurement: MeasurementWire {
            node: "V".to_owned(),
            node_unit: "mg".to_owned(),
            parents: vec![ParentWire { name: "x".to_owned(), unit: "cm".to_owned() }],
            protocol_id: "protocol-1".to_owned(),
        },
        n: u64::from(r.byte()),
        xtx: vec![r.unit() * 40.0, r.unit() * 10.0, r.unit() * 10.0, r.unit() * 40.0],
        xty: vec![r.unit() * 40.0, r.unit() * 40.0],
        yty: r.unit() * 100.0,
    }
}

fn mechanism_discrepancy(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    if let Ok(request) = serde_json::from_slice::<MechanismDiscrepancyRequestWire>(r.rest()) {
        let _ = antecedent::analysis::mechanism_discrepancy::published_mechanism_discrepancy(
            &request, &ctx,
        );
    }
    let request = MechanismDiscrepancyRequestWire {
        source: population_wire(r, "source"),
        target: population_wire(r, "target"),
        compare_intercept: r.flag(),
        alpha: 0.01 + 0.2 * r.unit(),
        power: 0.5 + 0.49 * r.unit(),
        dependence: "independent".to_owned(),
    };
    let _ = antecedent::analysis::mechanism_discrepancy::published_mechanism_discrepancy(
        &request, &ctx,
    );
}

fn stability_structure(r: &mut Reader, nodes: u32) -> DiscoveredStructure {
    let mut dag = Dag::with_variables(nodes);
    let edges = r.count(4);
    for _ in 0..edges {
        let from = u32::from(r.byte()) % nodes;
        let to = u32::from(r.byte()) % nodes;
        let _ = dag.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to));
    }
    DiscoveredStructure::from_dag(&dag)
}

fn structure_stability(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let nodes = 2 + u32::from(r.byte() % 3);
    let reference = stability_structure(r, nodes);
    let resample_count = r.count(5);
    let resamples: Vec<DiscoveredStructure> =
        (0..resample_count).map(|_| stability_structure(r, nodes)).collect();
    let requested = u32::try_from(resample_count).unwrap_or(0) + u32::from(r.byte() % 3);
    let _ = antecedent::analysis::published_stability_frequencies(
        reference, &resamples, requested, &ctx,
    );
}

// ---------------------------------------------------------------------------------------------
// Cross-fitted AIPW helpers
// ---------------------------------------------------------------------------------------------

fn aipw_crossfit(r: &mut Reader) {
    let n = r.count(16);
    let treatment: Vec<f64> = r.flags(n).into_iter().map(|b| f64::from(u8::from(b))).collect();
    let outcome = r.wilds(n);
    let propensity = r.units(n);
    let mu0 = r.units(n);
    let mu1 = r.units(n);
    let scores =
        antecedent_learn::aipw_crossfit::aipw_scores(&treatment, &outcome, &propensity, &mu0, &mu1);
    let mut clipped = propensity;
    let clip = if r.flag() { Some(0.01 + 0.48 * r.unit()) } else { None };
    antecedent_learn::aipw_crossfit::clip_propensities(&mut clipped, clip);
    let design = r.units(2 * n);
    let constant = antecedent_learn::aipw_crossfit::intercept_is_constant(&design, n);
    std::hint::black_box((scores, clipped, constant));
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, body)) = data.split_first() else {
        return;
    };
    let mut r = Reader(body);
    match selector % 30 {
        0 => adaptive_trial(&mut r),
        1 => admg_conditional(&mut r),
        2 => nested_markov_pilot(&mut r),
        3 => counterfactual_transport(&mut r),
        4 => detection_prevalence(&mut r),
        5 => exposure_misclassification(&mut r),
        6 => binary_iv_bounds(&mut r),
        7 => impute_exposure(&mut r),
        8 => measurement_transport(&mut r),
        9 => mixed_source(&mut r),
        10 => mz_transport(&mut r),
        11 => observation_recovery(&mut r),
        12 => pooled_differential(&mut r),
        13 => repeat_codings(&mut r),
        14 => soft_exposure(&mut r),
        15 => surrogate_bridge(&mut r),
        16 => synthesis_pooling(&mut r),
        17 => temporal_policy(&mut r),
        18 => scenario_set(&mut r),
        19 => cohort_effect(&mut r),
        20 => transported_policy(&mut r),
        21 => trial_ipw(&mut r),
        22 => z_identification(&mut r),
        23 => z_sensitivity(&mut r),
        24 => matched_design(&mut r),
        25 => msm_bounds(&mut r),
        26 => sensitivity_decision(&mut r),
        27 => mechanism_discrepancy(&mut r),
        28 => structure_stability(&mut r),
        _ => aipw_crossfit(&mut r),
    }
});
