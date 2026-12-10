//! Fuzz entry points that take compiled handles, fitted mechanisms, transport inputs and bridge
//! experiments. The first byte picks one fixture; the rest of the bytes size and perturb it, and
//! the fixture is built through its public constructors and passed to the entries that read it.
//!
//! Results with a cheap contractual invariant are asserted through `invariants`; the other
//! discarded results carry none, so for them this target checks the absence of panics and undefined
//! behaviour only.
#![no_main]
#![allow(deprecated, reason = "the direct entries are the surfaces under test")]

#[path = "../common/invariants.rs"]
mod invariants;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use antecedent::analysis::EvidenceSearch;
use antecedent::analysis::api::transport_trial_to_weighted_target;
use antecedent::analysis::claim_decision_programs::SuppliedClaimSet;
use antecedent::analysis::compiled_discovered_temporal_transport::{
    CompiledDiscoveredTemporalClassTransport, DiscoveredTemporalClassStage,
    DiscoveredTemporalClassTransportRequest,
};
use antecedent::analysis::compiled_discovered_transport::{
    CompiledDiscoveredClassTransport, DiscoveredClassStage, DiscoveredClassTransportRequest,
};
use antecedent::analysis::discovered_transport_temporal::TemporalHorizon;
use antecedent::analysis::events::{
    AcceptedExcitation, Arrival, BaselineFeature, Continuation, DeclaredQuantity, EventHistory,
    EventWindow, ExcitationChallenge, HawkesFitSpec, PreparedReleaseLaw, QuestionChallenge,
    ReleaseAction, ReleaseDraw, ReleaseQuestion, parameter_bridge,
};
use antecedent::analysis::kernel_programs::external_feedback::CompiledExternalFeedback;
use antecedent::analysis::kernel_programs::learned_joint_transport::{
    CompiledJointBayesianTransport, CompiledLearnedJointTransport,
};
use antecedent::analysis::scientific_bridge::PreparedScientificBridgeDistribution;
use antecedent::analysis::scientific_bridge_measurement::derive_measurement_bridge_expecting;
use antecedent::analysis::temporal_counterfactual::{PopulationRole, RegimeFactorKey};
use antecedent::analysis::tradeoff_decision_programs::{
    CompiledTradeoffCertifiedStructuralDecision, CompiledTradeoffStructuralDecision,
    CompiledTradeoffStructures, compile_tradeoff_structural_decision,
};
use antecedent::analysis::transported_counterfactual::{
    AdditiveLinearScm, Affine, AffineWire, AssignmentWire, CovariateLaw, DeclaredAssumptions,
    EdgeAssignment, EvidenceWire, LawWire, LinearMechanism, ModelWire, PathSpecificQuery,
    PathSpecificSelectionDiagram, PremisesWire, SelectionNode, SelectionWire, SupportPointWire,
    TransportedCounterfactual, TransportedCounterfactualRequestWire, TransportedPathSpecificInput,
    evaluate_transported_path_specific,
};
use antecedent::analysis::transported_mechanism::transport_linear_gaussian;
use antecedent::analysis::typed_transported_mechanism::{
    CompiledTypedMechanismTransport, FittedMechanism, MeanSpec, MechanismSpec, ParameterDependence,
    ResponseFamily, TypedTransportRequest, TypedTransportedComposition,
    compile_typed_mechanism_transport, fit_typed_mechanism, refit_typed_mechanism_in_target,
    transport_typed_mechanisms, verify_typed_transport,
};
use antecedent::analysis::{
    MeasurementAnalysisBinding, PreparedScientificBridge, ScientificBridgeDistributionResult,
};
use antecedent::estimate::external_learner::{
    DesignView, FittedPredictor, LearnError, LearnerCapabilities, LearnerFactory,
    LearnerProvenance, PredictionTask, TargetView, cross_fit_aipw_with_factories,
};
use antecedent::estimate::{
    ResponseGridInputs, estimate_smoothed_dose_with_factories, estimate_trial_aipw_with_factories,
    transport_augmented_response_grid, transport_augmented_response_grid_with_context,
    trial_to_target_effect_with_context,
};
use antecedent::{
    AcceptedGraph, BatchRetargetReport, BatchRetargetRequest, BatchStudy, CompletedBatch,
    EstimatorId, PreparedBatch, RefuteSuite, RetargetClaim, RetargetContrast, StructureProvenance,
    Study, StudyBuilder, WeightedTargetDeclaration,
};
use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, BridgeSource, MappingUncertainty, QuantityClass, SourceMappingDependence,
    TrialEffectPair, TrialLevelValidation, ValueKind,
};
use antecedent_contract::{
    ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus, QuantityRole, ReasoningView,
    ScientificQuantity, SlotAvailability,
};
use antecedent_core::measurement_model::{MeasurementModel, RepresentationVersion};
use antecedent_core::{
    AverageEffectQuery, CausalSchemaBuilder, ContinuousDomain, ContractIdentities,
    DistributionAvailability, EvidenceCatalog, EvidenceKind, EvidenceRegime, ExecutionContext,
    GridSpec, RegimeId, RegimeKind, ResponseFunctional, ResponseQuery, SearchLimits,
    SemanticDigest, SmoothedDoseTransportQuery, SmoothingKernel, TransportQuery, Value,
    VariableDomain, VariableId,
};
use antecedent_data::{TabularData, TimeSeriesData};
use antecedent_design::decision_adapters::{ClaimProbability, SuppliedClaim};
use antecedent_design::decision_contract::{ActionKind, DecisionCriterion, StructuralPolicy};
use antecedent_design::decision_robustness::AtomSupport;
use antecedent_design::decision_structural::AtomEvidence;
use antecedent_design::preference_contract::{
    ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
};
use antecedent_design::preference_evaluation::PreferenceEvaluationOptions;
use antecedent_design::preference_model::{
    Attribute, PreferenceExpr as P, PreferenceParameter, PreferenceSet, ValueModel,
};
use antecedent_discovery::selective::{
    CiTestSpec, StaticAlgorithm, StaticDiscoveryContract, TemporalAlgorithm,
    TemporalDiscoveryContract,
};
use antecedent_estimate::joint_bayesian_transport::{
    DataIdentity, GaussianPrior, JointPriors, JointTransportModel, JointTransportOptions,
    PriorProvenance, SourceData, SourceDependence, SourceSharing, TargetData, TransportGraphClass,
    VaryingBlock,
};
use antecedent_estimate::learned_joint_transport::LearnedJointModel;
use antecedent_estimate::{
    SmoothedDoseInput, SmoothedDoseOptions, TrialAipwInput, TrialAipwOptions, TrialSampling,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    InterventionAssignment, LawTolerance,
};
use antecedent_graph::{Admg, Dag, DenseNodeId, SelectionDiagram};
use antecedent_identify::sid::scenarios::{
    ScenarioCoordinate, TransportScenario, TransportScenarioSet,
};
use antecedent_identify::{
    ClassicalTransportQuery, MissingEvidenceCertificate, PopulationFactor, TransportCertificate,
    TransportFormula, TransportIdentification,
};
use antecedent_io::RetainedArtifactIdentity;
use antecedent_io::external_cyclic_artifact::ExternalCyclicRequest;
use antecedent_io::joint_bayesian_transport_artifact::JointBayesianArtifactWire;
use antecedent_io::learned_joint_transport_artifact::LearnedJointArtifactWire;
use antecedent_io::quantity_wire::DistributionMeaningWire;
use antecedent_io::transported_counterfactual_artifact::TransportedCounterfactualMechanismWire;
use antecedent_io_core::bridge_image_artifact::{BridgeImageRequest, StoredBridgeImage};
use antecedent_io_core::bridge_trial_interval::{TrialBridgeExperiment, TrialMeanStudy};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_model::compose::{
    ContextCoordinate, ContrastArm, Domain, InvarianceDeclaration, LatentDependence, MeanContrast,
    MechanismContext, MechanismDescriptor, MechanismForm, MechanismOrigin, MechanismProvenance,
    ParentBinding, PosteriorDependence, SelectionDiagramDeclaration, SelectionNodeDeclaration,
};
use antecedent_model::external_mechanism::{ExternalFeedbackSystem, SystemEquation};
use antecedent_model::mechanism_transport::MechanismTransportRequest;
use antecedent_model::nonlinear_equilibrium::{Activation, Clamp, Equation, SolvePolicy};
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

/// A certified standardization of covariate 7 from a source to a target population.
fn transportable() -> TransportIdentification {
    TransportIdentification::Transportable {
        formula: TransportFormula::Standardize {
            over: Arc::from([var(7)]),
            source_response: PopulationFactor {
                population: Arc::from("source"),
                regime: None,
                variables: Arc::from([var(100)]),
                conditioned_on: Arc::from([var(7)]),
                interventions: Arc::from([var(101)]),
            },
            target_law: PopulationFactor {
                population: Arc::from("target"),
                regime: None,
                variables: Arc::from([var(7)]),
                conditioned_on: Arc::from([]),
                interventions: Arc::from([]),
            },
        },
        certificate: TransportCertificate {
            rule: Arc::from("transport.sid.standardize"),
            selection_targets: Arc::from([var(7)]),
            premises: Arc::from([Arc::from("standardizers are pre-treatment")]),
        },
    }
}

/// The identification a run picks: certified, or a missing-evidence record the entries refuse.
fn identification(r: &mut Reader) -> TransportIdentification {
    if r.byte().is_multiple_of(4) {
        TransportIdentification::MissingEvidence(MissingEvidenceCertificate {
            reason: Arc::from("fuzz.missing"),
            missing: Arc::from([var(7)]),
            message: Arc::from("a source regime is absent"),
        })
    } else {
        transportable()
    }
}

// ---------------------------------------------------------------------------------------------
// Batch retarget
// ---------------------------------------------------------------------------------------------

fn batch_retarget(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let n = 24 + r.count(24);
    let mut rng = Lcg(r.seed());
    let (mut t, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = rng.normal();
        let p = 1.0 / (1.0 + (-(0.8 * z[i])).exp());
        t[i] = f64::from(u8::from(rng.uniform() < p));
    }
    t[0] = 0.0;
    t[1] = 1.0;
    for i in 0..n {
        y[i] = 2.0 * t[i] + z[i] + 0.3 * rng.normal();
    }
    let Ok(data) = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ]) else {
        return;
    };
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(2, 0), (2, 1), (0, 1)] {
        let _ = graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to));
    }
    let query = AverageEffectQuery::binary_ate(var(0), var(1));
    let batch = BatchStudy::new(data, graph)
        .estimator(EstimatorId::Aipw)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0);
    let Ok(prepared) = batch.prepare(&[query], &ctx) else {
        return;
    };
    let Ok(completed) = PreparedBatch::execute_retained(&prepared, &ctx) else {
        return;
    };
    let Ok(Some(rows)) = completed.scores().common_rows() else {
        return;
    };
    let weights = |sign: f64| -> Vec<f64> {
        rows.iter()
            .map(|row| {
                let at = usize::try_from(row.get()).unwrap_or(0) % n;
                (sign * 0.4 * z[at]).exp()
            })
            .collect()
    };
    let claim = |name: &str, sign: f64| RetargetClaim {
        name: name.into(),
        query_index: 0,
        weights: weights(sign),
        depends_on: vec![var(2)],
    };
    let request = BatchRetargetRequest {
        claims: vec![claim("up", 1.0), claim("down", -1.0)],
        contrasts: vec![RetargetContrast {
            name: "gap".into(),
            coefficients: vec![("up".into(), 1.0), ("down".into(), -1.0)],
        }],
        expected_snapshot: if r.flag() {
            completed.scores().snapshot_id().ok().flatten()
        } else {
            None
        },
    };
    if let Ok(report) = CompletedBatch::retarget(&completed, &request, &ctx) {
        let level = 0.8 + 0.19 * r.unit();
        invariants::checked(BatchRetargetReport::simultaneous_interval(
            &report,
            level,
            r.seed(),
            200,
            &ctx,
        ));
    }
}

// ---------------------------------------------------------------------------------------------
// Transport scenario set
// ---------------------------------------------------------------------------------------------

const Z: u32 = 0;
const X: u32 = 1;
const Y: u32 = 2;

/// Binary structural model `z`, `u`, `x | z, u`, `y | x, z, u` with its conditional rates.
#[derive(Clone, Copy)]
struct Scm {
    pz: f64,
    pu: f64,
    px: [[f64; 2]; 2],
    py: [[[f64; 2]; 2]; 2],
}

impl Scm {
    fn read(r: &mut Reader) -> Self {
        let mut p = || 0.1 + 0.8 * r.unit();
        Self {
            pz: p(),
            pu: p(),
            px: [[p(), p()], [p(), p()]],
            py: [[[p(), p()], [p(), p()]], [[p(), p()], [p(), p()]]],
        }
    }
}

fn pr(p: f64, one: usize) -> f64 {
    if one == 1 { p } else { 1.0 - p }
}

fn binary_axis(variable: u32) -> DiscreteAxis {
    DiscreteAxis { variable: var(variable), values: Arc::from([Value::f64(0.0), Value::f64(1.0)]) }
}

fn scenario_laws(source: &Scm, target: &Scm) -> Option<ExactTransportData> {
    let mut experiment = Vec::new();
    for z in 0..2 {
        for y in 0..2 {
            let given: f64 = (0..2).map(|u| pr(source.pu, u) * source.py[1][z][u]).sum();
            experiment.push(pr(source.pz, z) * pr(given, y));
        }
    }
    let mut joint = Vec::new();
    for z in 0..2 {
        for x in 0..2 {
            for y in 0..2 {
                joint.push(
                    (0..2)
                        .map(|u| {
                            pr(target.pz, z)
                                * pr(target.pu, u)
                                * pr(target.px[z][u], x)
                                * pr(target.py[x][z][u], y)
                        })
                        .sum::<f64>(),
                );
            }
        }
    }
    ExactTransportData::try_new(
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
    .ok()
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

fn scenario_set(selected: &[u32]) -> Option<TransportScenarioSet> {
    let mut graph = Admg::with_variables(3);
    for (a, b) in [(Z, X), (Z, Y), (X, Y)] {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).ok()?;
    }
    graph.insert_bidirected(DenseNodeId::from_raw(X), DenseNodeId::from_raw(Y)).ok()?;
    let diagram = SelectionDiagram::try_new(
        graph,
        Arc::<[VariableId]>::from(selected.iter().copied().map(var).collect::<Vec<_>>()),
    )
    .ok()?;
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
    TransportScenarioSet::try_new(vec![TransportScenario {
        name: Arc::from("placement"),
        diagram,
        weight: None,
        coordinates,
    }])
    .ok()
}

fn scenario_invariance(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let (source, target) = (Scm::read(r), Scm::read(r));
    let selected: &[u32] = match r.byte() % 3 {
        0 => &[],
        1 => &[X],
        _ => &[Z],
    };
    let (Some(set), Some(data)) = (scenario_set(selected), scenario_laws(&source, &target)) else {
        return;
    };
    let (Some(source_regime), Some(target_regime)) = (
        scenario_regime(1, "source", &[X], &[Z, Y]),
        scenario_regime(0, "target", &[], &[Z, X, Y]),
    ) else {
        return;
    };
    let Ok(catalog) = EvidenceCatalog::try_new([], vec![source_regime, target_regime], [], None)
    else {
        return;
    };
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([var(Y)]),
        treatments: Arc::from([var(X)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let Ok(prepared) = StudyBuilder::transport_scenarios(
        &set,
        query,
        EvidenceSearch { catalog, budget: SearchLimits { operations: 100_000, depth: 256 } },
        data,
        Assignment::from_pairs([(var(X), Value::f64(1.0))]),
        ExactEvaluationLimits::default(),
        &ctx,
    ) else {
        return;
    };
    if let Ok(report) = prepared.estimate(&ctx) {
        let _ = StudyBuilder::scenario_invariance(prepared.prepared(), &report, &ctx);
    }
}

// ---------------------------------------------------------------------------------------------
// Weighted target, response grid, trial and dose estimators
// ---------------------------------------------------------------------------------------------

/// A small randomized trial with a target sample: trial rows are two thirds of the rows.
struct TrialRows {
    x: Vec<f64>,
    outcome: Vec<f64>,
    treatment: Vec<bool>,
    trial: Vec<bool>,
    selection: Vec<f64>,
    treatment_probability: Vec<f64>,
    dose: Vec<f64>,
}

fn trial_rows(r: &mut Reader) -> TrialRows {
    let n = 18 + r.count(18);
    let mut rng = Lcg(r.seed());
    let x: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
    let trial: Vec<bool> = (0..n).map(|i| i % 3 != 0).collect();
    let treatment: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
    let dose: Vec<f64> = (0..n).map(|_| rng.uniform()).collect();
    let outcome: Vec<f64> = (0..n)
        .map(|i| {
            1.0 + 0.5 * x[i]
                + f64::from(u8::from(treatment[i])) * (1.0 + 0.3 * x[i])
                + dose[i]
                + 0.3 * rng.normal()
        })
        .collect();
    let selection: Vec<f64> = (0..n).map(|_| 0.2 + 0.6 * rng.uniform()).collect();
    TrialRows { x, outcome, treatment, trial, selection, treatment_probability: vec![0.5; n], dose }
}

/// A factory whose predictor is the mean of its training target.
struct MeanFactory {
    binary: bool,
}

struct MeanPredictor {
    level: f64,
}

impl LearnerFactory for MeanFactory {
    fn task(&self) -> PredictionTask {
        if self.binary { PredictionTask::BinaryProbability } else { PredictionTask::Regression }
    }

    fn capabilities(&self) -> LearnerCapabilities {
        LearnerCapabilities {
            regression: !self.binary,
            binary_probability: self.binary,
            sample_weights: false,
            missing_values: false,
            categorical_native: false,
            deterministic_seed: true,
            parallelism_control: false,
        }
    }

    fn fit(
        &self,
        _x: DesignView<'_>,
        y: TargetView<'_>,
        _weights: Option<&[f64]>,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn FittedPredictor>, LearnError> {
        let values = y.values();
        let mean =
            if values.is_empty() { 0.5 } else { values.iter().sum::<f64>() / values.len() as f64 };
        let level = if self.binary { mean.clamp(0.1, 0.9) } else { mean };
        Ok(Box::new(MeanPredictor { level }))
    }
}

impl FittedPredictor for MeanPredictor {
    fn predict(
        &self,
        _x: DesignView<'_>,
        out: &mut [f64],
        _ctx: &ExecutionContext,
    ) -> Result<(), LearnError> {
        out.fill(self.level);
        Ok(())
    }

    fn provenance(&self) -> LearnerProvenance {
        LearnerProvenance {
            spec: "mean".into(),
            implementation: "fuzz".into(),
            version: "0".into(),
        }
    }
}

fn weighted_target(r: &mut Reader) {
    let rows = trial_rows(r);
    let n = rows.x.len();
    let weights: Vec<f64> = (0..n).map(|_| 0.1 + r.unit()).collect();
    let Ok(declaration) = WeightedTargetDeclaration::row_weights(weights, vec![var(0)]) else {
        return;
    };
    let Ok(table) = TabularData::from_f64_columns([("x", rows.x.as_slice())]) else {
        return;
    };
    let _ = transport_trial_to_weighted_target(
        &declaration,
        &table,
        &identification(r),
        &rows.outcome,
        &rows.treatment,
        &rows.trial,
        &rows.selection,
        &rows.treatment_probability,
        None,
    );
}

fn transport_estimators(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let rows = trial_rows(r);
    let n = rows.x.len();
    let id = identification(r);

    let _ = trial_to_target_effect_with_context(
        &id,
        &rows.outcome,
        &rows.treatment,
        &rows.trial,
        &rows.selection,
        &rows.treatment_probability,
        None,
        &ctx,
    );

    let grid = [0.25, 0.75];
    let observed_regression: Vec<f64> = rows.x.iter().map(|v| 0.5 * v).collect();
    let target_regression: Vec<f64> =
        (0..grid.len() * n).map(|k| grid[k / n] + 0.5 * rows.x[k % n]).collect();
    let response_weight: Vec<f64> = (0..grid.len() * n).map(|_| 1.0 / n as f64).collect();
    let inputs = ResponseGridInputs {
        grid: &grid,
        observed_regression: &observed_regression,
        target_regression: &target_regression,
        response_weight: &response_weight,
    };
    let _ = transport_augmented_response_grid(
        &id,
        &rows.outcome,
        &rows.trial,
        &rows.selection,
        &inputs,
    );
    let _ = transport_augmented_response_grid_with_context(
        &id,
        &rows.outcome,
        &rows.trial,
        &rows.selection,
        &inputs,
        &ctx,
    );

    let outcome_factory = MeanFactory { binary: false };
    let membership_factory = MeanFactory { binary: true };

    let trial_input = TrialAipwInput {
        features: vec![7],
        covariates: vec![rows.x.clone()],
        outcome: rows.outcome.clone(),
        treatment: rows.treatment.clone(),
        source: rows.trial.clone(),
        randomization: vec![0.5; n],
        sampling: TrialSampling::NestedCohort,
    };
    let trial_options = TrialAipwOptions { folds: 2, bootstrap: 0, ..TrialAipwOptions::default() };
    let _ = estimate_trial_aipw_with_factories(
        &id,
        &trial_input,
        &trial_options,
        &ctx,
        &outcome_factory,
        &membership_factory,
    );

    let query = SmoothedDoseTransportQuery {
        outcome: var(1),
        dose: var(2),
        source_population: Arc::from("source"),
        target_population: Arc::from("target"),
        grid: Arc::from([0.3, 0.5, 0.7]),
        bandwidth: 0.25,
        kernel: SmoothingKernel::Epanechnikov,
        dose_support: (0.0, 1.0),
        density_provenance: Arc::from("known"),
    };
    let dose_input = SmoothedDoseInput {
        features: vec![7],
        covariates: vec![rows.x.clone()],
        outcome: rows.outcome.clone(),
        dose: rows.dose.clone(),
        dose_density: vec![1.0; n],
        source: rows.trial.clone(),
        sampling: TrialSampling::NestedCohort,
        sampling_weights: None,
        cluster: None,
        serial_lag: None,
    };
    let dose_options =
        SmoothedDoseOptions { folds: 2, bootstrap: 0, ..SmoothedDoseOptions::default() };
    let _ = estimate_smoothed_dose_with_factories(
        &id,
        &query,
        &dose_input,
        &dose_options,
        &ctx,
        &outcome_factory,
        &membership_factory,
    );

    let (Ok(x_outcome), Ok(x_treat)) = (
        DesignView::from_column_major(&rows.x, n, 1),
        DesignView::from_column_major(&rows.x, n, 1),
    ) else {
        return;
    };
    let t: Vec<f64> = rows.treatment.iter().map(|&b| f64::from(u8::from(b))).collect();
    let folds: Vec<u16> = (0..n).map(|i| u16::from(i % 2 == 0)).collect();
    let _ = cross_fit_aipw_with_factories(
        &outcome_factory,
        &membership_factory,
        x_outcome,
        x_treat,
        &rows.outcome,
        &t,
        (2, folds),
        &ctx,
        None,
    );
}

// ---------------------------------------------------------------------------------------------
// Discovered class transport
// ---------------------------------------------------------------------------------------------

fn discovered_class_transport(r: &mut Reader) {
    let seed = u64::from(r.byte());
    let ctx = ExecutionContext::production_default(seed);
    let n = 40 + r.count(40);
    let mut rng = Lcg(r.seed());
    let a: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
    let b: Vec<f64> = a.iter().map(|v| 0.8 * v + 0.5 * rng.normal()).collect();
    let c: Vec<f64> = b.iter().map(|v| 0.8 * v + 0.5 * rng.normal()).collect();
    let Ok(data) = TabularData::from_f64_columns([
        ("v0", a.as_slice()),
        ("v1", b.as_slice()),
        ("v2", c.as_slice()),
    ]) else {
        return;
    };
    let algorithm = if r.flag() { StaticAlgorithm::Pc } else { StaticAlgorithm::Fci };
    let contract = StaticDiscoveryContract::new(
        algorithm,
        vec![var(0), var(1), var(2)],
        CiTestSpec::named("fisher_z"),
        seed,
    );
    let query = TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: var(2),
            treatment: ContinuousDomain::new(var(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
        }),
        "trial",
        "clinic",
        [var(0)],
    );
    let request = DiscoveredClassTransportRequest::new(
        contract,
        data,
        vec![var(1)],
        query,
        DiscoveredClassStage::Envelope,
    );
    if let Ok(compiled) = Study::compile_discovered_class_transport(request, &ctx) {
        let _ = CompiledDiscoveredClassTransport::execute(&compiled, &ctx);
    }
    discovered_temporal_class_transport(r, seed, &a, &b, &c);
}

/// The temporal route over a fuzzed series, horizon, member bound and stage.
fn discovered_temporal_class_transport(r: &mut Reader, seed: u64, a: &[f64], b: &[f64], c: &[f64]) {
    let ctx = ExecutionContext::production_default(seed);
    let Ok(series) =
        TimeSeriesData::from_f64_columns([("v0", a), ("v1", b), ("v2", c)], 1_000_000_000)
    else {
        return;
    };
    let contract = TemporalDiscoveryContract::new(
        TemporalAlgorithm::PcmciPlus,
        vec![var(0), var(1), var(2)],
        CiTestSpec::named("parcorr"),
        seed,
    );
    let query = TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: var(1),
            treatment: ContinuousDomain::new(var(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
        }),
        "trial",
        "clinic",
        [var(0)],
    );
    let horizon = TemporalHorizon { horizon_steps: 1 + u32::from(r.byte() % 3), history: None };
    let request = DiscoveredTemporalClassTransportRequest::new(
        contract,
        series,
        horizon,
        vec![var(2)],
        query,
        DiscoveredTemporalClassStage::Envelope,
    )
    .with_member_bound(r.count(8));
    if let Ok(compiled) = Study::compile_discovered_temporal_class_transport(request, &ctx) {
        let _ = CompiledDiscoveredTemporalClassTransport::execute(&compiled, &ctx);
    }
}

// ---------------------------------------------------------------------------------------------
// Excitation question, release law
// ---------------------------------------------------------------------------------------------

fn declared_quantity(regime: &str) -> DeclaredQuantity {
    DeclaredQuantity {
        variable_id: "edge.release_to_activity".into(),
        variable_name: "direct offspring".into(),
        units: "count".into(),
        population_id: "observed_stream".into(),
        regime_id: regime.into(),
        horizon: 1,
        functional_id: "direct_offspring".into(),
    }
}

fn release_structure() -> Option<AcceptedGraph> {
    let schema = CausalSchemaBuilder::new()
        .continuous("release")
        .treatment()
        .continuous("activity")
        .outcome()
        .build()
        .ok()?;
    let dag = Dag::from_named_edges(&schema, &[("release", "activity")]).ok()?;
    Some(AcceptedGraph::dag(dag).with_schema(&schema).with_provenance(Arc::new(
        StructureProvenance {
            method: "pc".into(),
            inference: "frequentist".into(),
            discovered_class: "dag".into(),
            query: [1; 32],
            search_bounds: "alpha=0.05;max_cond_size=1;max_lag=1;schedule=none".into(),
            data_snapshot: [2; 32],
            program: [3; 32],
            claim: [4; 32],
            review: "accepted".into(),
            resolved_marks: 0,
            structure_prior: None,
            pooling: None,
        },
    )))
}

fn excitation_release(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let mut rng = Lcg(r.seed());
    let count = 24 + r.count(24);
    let mut times: Vec<f64> = (0..count).map(|_| 24.0 * rng.uniform()).collect();
    times.sort_by(f64::total_cmp);
    let history = EventHistory {
        catalog: vec!["release".into(), "activity".into()],
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "log".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end: 24.0 },
        left: vec![],
        events: times
            .iter()
            .enumerate()
            .map(|(index, &time)| Arrival { time, kind: usize::from((index % 2 == 0) ^ r.flag()) })
            .collect(),
        gaps: vec![],
    };
    let challenge = ExcitationChallenge {
        history: history.clone(),
        fit: HawkesFitSpec { decay: vec![1.0; 4], column_cap: 0.9, iterations: 200 },
        alternative: BaselineFeature { knots: vec![0.0, 12.0], values: vec![0.0, 1.0] },
        source: 0,
        target: 1,
        horizon: 1.0,
        tolerance: 1.0e6,
    };
    let Ok(bridge) = parameter_bridge(
        declared_quantity("observational"),
        declared_quantity("do_one_release"),
        Some(0.0),
        Some(2.0),
        "one added event yields this direct mass under the declared kernel",
    ) else {
        return;
    };
    let draw = ReleaseDraw {
        release: 24.0,
        window_end: 26.0,
        paths: 1 + r.count(3),
        max_events: 16,
        seed: r.seed(),
    };
    let question = ReleaseQuestion {
        challenge: QuestionChallenge::Catalog(challenge),
        bridge,
        action: ReleaseAction::Now,
        draw,
    };
    let Some(structure) = release_structure() else {
        return;
    };
    let Ok(prepared) = Study::prepare_release_question(question, &structure, &ctx) else {
        return;
    };
    let Ok(outcome) = prepared.execute(&ctx) else {
        return;
    };
    let Some(accepted) = outcome.accepted else {
        return;
    };
    let continuation = || Continuation::Catalog(&history);
    let _ = AcceptedExcitation::intervened_law(&accepted, continuation(), draw, &ctx);
    let delayed = ReleaseAction::Delay { release: 24.5 };
    let _ = AcceptedExcitation::release_law(&accepted, continuation(), delayed, draw, &ctx);
    let changed = ReleaseAction::ChangeMark { kind: 1, release: 24.5 };
    if let Ok(plan) = Study::prepare_release_law(&accepted, continuation(), changed, draw, &ctx) {
        let _ = PreparedReleaseLaw::execute(&plan, &ctx);
    }
}

// ---------------------------------------------------------------------------------------------
// Joint transport producers
// ---------------------------------------------------------------------------------------------

fn joint_source(id: &str, offset: usize, n: usize, effect: f64, rng: &mut Lcg) -> SourceData {
    let mut x = Vec::new();
    let mut a = Vec::new();
    let mut y = Vec::new();
    for i in 0..n {
        let xi = 1.5 * (0.37 * (i + offset) as f64).sin() + 0.2 + 0.1 * rng.normal();
        let treated = i % 2 == 0;
        let t = f64::from(u8::from(treated));
        x.push(xi);
        a.push(treated);
        y.push(1.0 + 0.5 * xi + t * (effect + 1.5 * xi) + 0.3 * rng.normal());
    }
    SourceData {
        id: id.into(),
        identity: DataIdentity {
            snapshot_digest: format!("snap-{id}"),
            datum_ids: (0..n).map(|i| format!("{id}-{i}")).collect(),
        },
        treatment: a,
        outcome: y,
        covariates: vec![x],
        noise_variance: 0.09,
    }
}

fn joint_target(rows: usize, rng: &mut Lcg) -> TargetData {
    TargetData {
        identity: DataIdentity {
            snapshot_digest: "snap-target".into(),
            datum_ids: (0..rows).map(|j| format!("t-{j}")).collect(),
        },
        rows,
        covariates: vec![
            (0..rows).map(|j| 0.4 * (0.21 * j as f64).cos() + 0.3 + 0.05 * rng.normal()).collect(),
        ],
    }
}

fn joint_transport(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let mut rng = Lcg(r.seed());
    let n = 20 + r.count(20);
    let effect = 3.0 * r.unit();
    let sources = vec![
        joint_source("s1", 0, n, effect, &mut rng),
        joint_source("s2", 400, n, effect, &mut rng),
    ];
    let target = joint_target(12 + r.count(12), &mut rng);
    let options = JointTransportOptions { draws: 16 + r.count(48), seed: r.seed() };
    let level = 0.8 + 0.19 * r.unit();
    let id = transportable();
    let covariates = r.flag();
    let sharing = if r.flag() {
        SourceSharing::SharedVaryingBlock
    } else {
        SourceSharing::IndependentVaryingBlocks
    };
    let (varying, invariant, varying_dim) = if covariates {
        (VaryingBlock::InterceptAndCovariates, 2, 2)
    } else {
        (VaryingBlock::Intercept, 3, 1)
    };
    let priors = JointPriors {
        invariant: GaussianPrior::isotropic(invariant, 0.0, 4.0, PriorProvenance::Declared),
        varying: GaussianPrior::isotropic(varying_dim, 0.0, 4.0, PriorProvenance::Declared),
    };
    let model = JointTransportModel {
        graph: TransportGraphClass::FixedDag,
        features: vec![7],
        varying,
        sharing,
        dependence: SourceDependence::IndependentSamples,
        priors: priors.clone(),
        max_unsupported_mass: 0.0,
        conflict_z_threshold: 3.0,
    };
    let learned = LearnedJointModel {
        graph: TransportGraphClass::FixedDag,
        features: vec![7],
        basis_degree: 1,
        varying,
        sharing,
        dependence: SourceDependence::IndependentSamples,
        priors,
        max_unsupported_mass: 0.0,
        conflict_z_threshold: 3.0,
    };

    if let Ok(handle) = Study::compile_joint_bayesian_transport(
        id.clone(),
        model.clone(),
        sources.clone(),
        target.clone(),
        options,
        &ctx,
    ) {
        let _ = CompiledJointBayesianTransport::measure(&handle, level, &ctx);
    }
    if let Ok(handle) = Study::compile_learned_joint_transport(
        id.clone(),
        learned.clone(),
        sources.clone(),
        target.clone(),
        options,
        &ctx,
    ) {
        let _ = CompiledLearnedJointTransport::measure(&handle, level, &ctx);
    }
    let _ = JointBayesianArtifactWire::build(&id, &model, &sources, &target, options, &ctx);
    let _ = JointBayesianArtifactWire::build_measured(
        &id, &model, &sources, &target, options, level, &ctx,
    );
    let _ = LearnedJointArtifactWire::build(&id, &learned, &sources, &target, options, &ctx);
    let _ = LearnedJointArtifactWire::build_measured(
        &id, &learned, &sources, &target, options, level, &ctx,
    );
}

// ---------------------------------------------------------------------------------------------
// Tradeoff structural decision
// ---------------------------------------------------------------------------------------------

fn preference_quantity(name: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: "u".into(),
        population_id: "target".into(),
        regime_id: format!("do({name}=1)"),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn preference_law(values: &[f64]) -> Option<DistributionArtifact> {
    let names = ["a_gain", "a_cost", "b_gain", "b_cost"];
    let columns: Vec<ScientificQuantity> = names.iter().map(|n| preference_quantity(n)).collect();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "enumerated".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration-1".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .ok()?;
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [values.len() / names.len(), names.len()],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        values.to_vec(),
    )
    .ok()
}

fn preference_contract(r: &mut Reader) -> PreferenceContract {
    let action = |id: &str, gain: &str, cost: &str| PreferenceAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![
            ActionInput::Quantity(preference_quantity(gain)),
            ActionInput::Quantity(preference_quantity(cost)),
        ],
    };
    let criterion = if r.flag() {
        DecisionCriterion::ExpectedRegret
    } else {
        DecisionCriterion::PosteriorExpectedUtility
    };
    let policy = match r.byte() % 3 {
        0 => PreferencePolicy::Maximin,
        1 => PreferencePolicy::MinimaxRegret,
        _ => PreferencePolicy::ReportOnly,
    };
    PreferenceContract {
        model: ValueModel {
            attributes: (0..2)
                .map(|k| Attribute { id: format!("x{k}"), units: "u".into() })
                .collect(),
            preferences: PreferenceSet::new(
                vec![PreferenceParameter {
                    id: "w".into(),
                    units: "u/u".into(),
                    lower: 0.0,
                    upper: 1.0,
                    assumption_id: "w-judgment".into(),
                }],
                vec![],
            ),
            value: P::difference(P::Attribute(0), P::product(P::Parameter(0), P::Attribute(1))),
            utility_units: "u".into(),
        },
        actions: vec![action("A", "a_gain", "a_cost"), action("B", "b_gain", "b_cost")],
        criterion,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
        preference_policy: policy,
    }
}

fn tradeoff_structural(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let claim = |id: &str, r: &mut Reader| {
        let rows = 1 + r.count(5);
        let values: Vec<f64> = (0..rows * 4).map(|_| 10.0 * r.unit()).collect();
        preference_law(&values).map(|law| SuppliedClaim {
            id: id.into(),
            probability: ClaimProbability::Unspecified,
            evidence: AtomEvidence::Evaluated(Box::new(law)),
            support: AtomSupport::supported(),
        })
    };
    let (Some(first), Some(second)) = (claim("g1", r), claim("g2", r)) else {
        return;
    };
    let compiled = compile_tradeoff_structural_decision(
        preference_contract(r),
        None,
        PreferenceEvaluationOptions::default(),
        SuppliedClaimSet::GraphDependent(vec![first, second]),
        &ctx,
    );
    match compiled {
        Ok(CompiledTradeoffStructures::Exact(handle)) => {
            let _ = CompiledTradeoffStructuralDecision::execute(&handle, &ctx);
        }
        Ok(CompiledTradeoffStructures::Certified(handle)) => {
            let _ = CompiledTradeoffCertifiedStructuralDecision::execute(&handle, &ctx);
        }
        Err(_) => {}
    }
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

fn affine(constant: f64, slopes: &[(&str, f64)]) -> Affine {
    Affine {
        constant,
        covariate_slopes: slopes.iter().map(|(n, s)| ((*n).to_owned(), *s)).collect(),
    }
}

fn transported_path_specific(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let (mediator_z, mediator_a, interaction) = (r.unit(), 1.0 + r.unit(), r.unit() - 0.5);
    let (outcome_a, outcome_m, outcome_z) = (3.0 * r.unit(), 4.0 * r.unit(), 2.0 * r.unit());
    let weights = |r: &mut Reader, count: usize| -> Vec<f64> {
        let raw: Vec<f64> = (0..count).map(|_| 0.1 + r.unit()).collect();
        let total: f64 = raw.iter().sum();
        raw.iter().map(|w| w / total).collect()
    };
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
        source_law: LawWire {
            points: source_weights
                .iter()
                .enumerate()
                .map(|(i, w)| SupportPointWire { values: vec![("z".into(), i as f64)], weight: *w })
                .collect(),
        },
        target_law: LawWire {
            points: target_weights
                .iter()
                .enumerate()
                .map(|(i, w)| SupportPointWire { values: vec![("z".into(), i as f64)], weight: *w })
                .collect(),
        },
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
    let _ = TransportedCounterfactual::compile(&request, &ctx);

    let model = AdditiveLinearScm {
        treatment: "a".into(),
        covariates: vec!["z".into()],
        mechanisms: vec![
            (
                "m".into(),
                LinearMechanism {
                    intercept: affine(0.0, &[]),
                    parents: vec![
                        ("a".into(), affine(mediator_a, &[("z", interaction)])),
                        ("z".into(), affine(mediator_z, &[])),
                    ],
                },
            ),
            (
                "y".into(),
                LinearMechanism {
                    intercept: affine(0.0, &[]),
                    parents: vec![
                        ("a".into(), affine(outcome_a, &[("z", 0.75)])),
                        ("m".into(), affine(outcome_m, &[])),
                        ("z".into(), affine(outcome_z, &[])),
                    ],
                },
            ),
        ],
    };
    let law = |weights: &[f64]| CovariateLaw {
        points: weights
            .iter()
            .enumerate()
            .map(|(i, w)| (BTreeMap::from([("z".to_owned(), i as f64)]), *w))
            .collect(),
    };
    let (source_law, target_law) = (law(&source_weights), law(&target_weights));
    let diagram = PathSpecificSelectionDiagram {
        selections: vec![SelectionNode { label: "S".into(), target: "z".into() }],
    };
    let query = PathSpecificQuery {
        outcome: "y".into(),
        treated_value: treated,
        control_value: control,
        plus: EdgeAssignment { treated: BTreeSet::from(["y".to_owned()]) },
        minus: EdgeAssignment { treated: BTreeSet::new() },
    };
    let factors: BTreeMap<RegimeFactorKey, String> =
        [PopulationRole::Source, PopulationRole::Target]
            .into_iter()
            .map(|role| {
                (RegimeFactorKey { role, regime: "observational".into() }, "evidence".into())
            })
            .collect();
    let _ = evaluate_transported_path_specific(&TransportedPathSpecificInput {
        model: &model,
        diagram: &diagram,
        source_law: &source_law,
        target_law: &target_law,
        query: &query,
        assumptions: DeclaredAssumptions {
            additive_noise: premises.0,
            noise_laws_shared: premises.1,
            cross_world_independence: premises.2,
        },
        supplied_factors: &factors,
    });
}

// ---------------------------------------------------------------------------------------------
// Fitted linear-Gaussian mechanism transport
// ---------------------------------------------------------------------------------------------

fn gaussian_mechanism(
    variable: &str,
    population: &str,
    intercept: f64,
    coefficients: &[(&str, f64)],
    shared_with: &str,
) -> MechanismDescriptor {
    let binding = |name: &str| ParentBinding {
        variable: name.into(),
        units: "u".into(),
        transform: "identity".into(),
        domain: Domain::Real,
    };
    MechanismDescriptor {
        variable: variable.into(),
        form: MechanismForm::LinearGaussian {
            intercept,
            sigma: 1.0,
            coefficients: coefficients
                .iter()
                .map(|(name, coefficient)| ((*name).to_owned(), *coefficient))
                .collect(),
        },
        parents: coefficients.iter().map(|(name, _)| binding(name)).collect(),
        conditioning_set: coefficients.iter().map(|(name, _)| (*name).to_owned()).collect(),
        output_units: "u".into(),
        output_transform: "identity".into(),
        output_support: Domain::Real,
        context: MechanismContext { population: population.into(), regime: "observational".into() },
        provenance: MechanismProvenance {
            origin: MechanismOrigin::Fitted,
            artifact_id: format!("fit:{variable}:{population}"),
            evidence_id: format!("data:{variable}:{population}"),
        },
        latents: vec![LatentDependence {
            latent: "u".into(),
            loading: Some(1.0),
            shared_with: vec![shared_with.into()],
        }],
        uncertainty: None,
    }
}

fn mechanism_transport(r: &mut Reader) {
    let (source_x, target_x) = (4.0 * r.unit() - 2.0, 4.0 * r.unit() - 2.0);
    let (outcome_intercept, slope) = (r.unit(), 4.0 * r.unit() - 2.0);
    let request = MechanismTransportRequest {
        target: MechanismContext { population: "target".into(), regime: "observational".into() },
        diagram: SelectionDiagramDeclaration {
            source_population: "source".into(),
            target_population: "target".into(),
            selection_nodes: vec![SelectionNodeDeclaration {
                name: "S".into(),
                points_into: vec!["x".into()],
            }],
        },
        source_mechanisms: vec![
            gaussian_mechanism("x", "source", source_x, &[], "y"),
            gaussian_mechanism("y", "source", outcome_intercept, &[("x", slope)], "x"),
        ],
        target_mechanisms: if r.byte().is_multiple_of(4) {
            vec![]
        } else {
            vec![gaussian_mechanism("x", "target", target_x, &[], "y")]
        },
        edges: vec![("x".into(), "y".into())],
        invariances: vec![InvarianceDeclaration {
            variable: "y".into(),
            coordinate: ContextCoordinate::Population,
            source: "source".into(),
            target: "target".into(),
            assumption_id: "assumption:outcome-mechanism-invariant".into(),
        }],
        dependence: PosteriorDependence::Unknown,
    };
    if let Ok(carried) = transport_linear_gaussian(&request) {
        let effect = MeanContrast {
            outcome: "y".into(),
            arms: vec![
                ContrastArm { weight: 1.0, interventions: vec![("x".into(), 1.0)] },
                ContrastArm { weight: -1.0, interventions: vec![("x".into(), 0.0)] },
            ],
        };
        let _ = carried.mean_contrast(&effect);
    }
}

// ---------------------------------------------------------------------------------------------
// Typed mechanisms
// ---------------------------------------------------------------------------------------------

fn typed_context(population: &str) -> MechanismContext {
    MechanismContext { population: population.into(), regime: "observational".into() }
}

fn typed_provenance(population: &str) -> MechanismProvenance {
    MechanismProvenance {
        origin: MechanismOrigin::Fitted,
        artifact_id: format!("fit:{population}:x"),
        evidence_id: format!("evidence:{population}"),
    }
}

fn typed_request(source: &FittedMechanism) -> TypedTransportRequest {
    TypedTransportRequest {
        target: typed_context("target"),
        diagram: SelectionDiagramDeclaration {
            source_population: "source".into(),
            target_population: "target".into(),
            selection_nodes: vec![],
        },
        source_mechanisms: vec![source.clone()],
        target_mechanisms: vec![],
        invariances: vec![],
        dependence: ParameterDependence::Unknown,
        invariance_level: 0.01,
    }
}

fn typed_mechanisms(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let mut rng = Lcg(r.seed());
    let n = 8 + r.count(24);
    let shift = 3.0 * r.unit();
    let x: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
    let source_columns = BTreeMap::from([("x".to_owned(), x.clone())]);
    let target_columns =
        BTreeMap::from([("x".to_owned(), x.iter().map(|v| v + shift).collect::<Vec<f64>>())]);
    let spec = MechanismSpec {
        variable: "x".into(),
        parents: vec![],
        mean: MeanSpec::Polynomial { degree: 1, interactions: false },
        family: ResponseFamily::Gaussian,
    };
    let Ok(source) = fit_typed_mechanism(
        &spec,
        &source_columns,
        typed_context("source"),
        typed_provenance("source"),
        None,
        &ctx,
    ) else {
        return;
    };
    let _ = refit_typed_mechanism_in_target(
        &source,
        &target_columns,
        typed_context("target"),
        typed_provenance("target"),
        &ctx,
    );
    let request = typed_request(&source);
    if let Ok(compiled) = compile_typed_mechanism_transport(typed_request(&source), &ctx) {
        let _ = CompiledTypedMechanismTransport::execute(&compiled, &ctx);
    }
    let Ok(composition) = transport_typed_mechanisms(&request, &ctx) else {
        return;
    };
    let identity = composition.identity_hex();
    let _ = verify_typed_transport(&request, &identity, &ctx);
    let _ = verify_typed_transport(&request, &format!("{identity}{}", r.byte()), &ctx);
    let contrast = MeanContrast {
        outcome: "x".into(),
        arms: vec![ContrastArm { weight: 1.0, interventions: vec![] }],
    };
    let draws = 16 + r.count(48);
    let _ = TypedTransportedComposition::mean_contrast(&composition, &contrast, draws, &ctx);
    invariants::checked(TypedTransportedComposition::mean_contrast_uncertainty(
        &composition,
        &contrast,
        draws,
        &ctx,
    ));
    invariants::checked(TypedTransportedComposition::interval(
        &composition,
        &contrast,
        draws,
        &ctx,
        0.95,
    ));
}

// ---------------------------------------------------------------------------------------------
// External cyclic request
// ---------------------------------------------------------------------------------------------

fn external_cyclic(r: &mut Reader) {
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
    let (feedback, forward) = (0.5 * r.unit(), 0.5 * r.unit());
    let worlds = (0..1 + r.count(3))
        .map(|_| vec![Clamp { variable: 1, value: 2.0 * r.unit() - 1.0 }])
        .collect();
    let noise = (0..1 + r.count(3)).map(|_| vec![r.unit() - 0.5, r.unit() - 0.5]).collect();
    let request = ExternalCyclicRequest {
        system: ExternalFeedbackSystem {
            equations: vec![equation("a", vec![0.0, feedback]), equation("b", vec![forward, 0.0])],
            noise_covariance: vec![1.0, 0.0, 0.0, 1.0],
        },
        fit: None,
        worlds,
        noise,
        initial: vec![0.0; 2],
        policy: SolvePolicy::default(),
        factual: if r.flag() { Some(vec![r.unit(), r.unit()]) } else { None },
    };
    let _ = ExternalCyclicRequest::execute(&request, None, &ctx);
    if let Ok(compiled) = Study::compile_external_feedback(request, &ctx) {
        let _ = CompiledExternalFeedback::evaluate(&compiled, None, &ctx);
    }
}

// ---------------------------------------------------------------------------------------------
// Bridge experiments and stored bridge images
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

fn bridge_experiment(r: &mut Reader) -> TrialBridgeExperiment {
    let mut rng = Lcg(r.seed());
    let trials = 6 + r.count(18);
    let pairs: Vec<TrialEffectPair> = (0..trials)
        .map(|_| {
            let surrogate = 2.0 * rng.uniform() - 1.0;
            TrialEffectPair {
                surrogate_effect: surrogate,
                terminal_effect: 0.1 + 0.9 * surrogate + 0.35 * rng.normal(),
            }
        })
        .collect();
    let shared = r.flag();
    let independent: Vec<f64> = (0..trials).map(|_| rng.uniform() - 0.25).collect();
    let contract = BridgeContract {
        kind: BridgeKind::SurrogateTerminalOutcome,
        source: BridgeEndpoint {
            quantity: bridge_quantity("trial:biomarker", "mmol_per_l"),
            class: QuantityClass::SurrogateEndpoint,
        },
        target: BridgeEndpoint {
            quantity: bridge_quantity("trial:survival", "log_hazard"),
            class: QuantityClass::TerminalOutcome,
        },
        source_value: ValueKind::Bootstrap,
        target_value: ValueKind::Bootstrap,
        evidence_scope: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
        mapping: BridgeMapping::TrialLevelLinear(TrialLevelValidation {
            trials: pairs,
            min_trials: 3,
            min_r_squared: 0.0,
        }),
        assumptions: vec![BridgeAssumption {
            id: "validation".into(),
            kind: AssumptionKind::SurrogateValidation,
            statement: "the surrogate is validated at the trial level".into(),
            evidence: Some("meta-analysis:fixture".into()),
        }],
        transport: None,
        mapping_uncertainty: None,
        source_dependence: Some(if shared {
            SourceMappingDependence::SharedTrialMean { evidence: "meta-analysis:fixture".into() }
        } else {
            SourceMappingDependence::Independent {
                evidence: "independently generated external source trials".into(),
            }
        }),
        estimand_bridge: None,
    };
    TrialBridgeExperiment {
        contract,
        study: if shared {
            TrialMeanStudy::Shared
        } else {
            TrialMeanStudy::Independent {
                study_id: "external".into(),
                surrogate_effects: independent,
            }
        },
        replicates: 16 + u32::from(r.byte() % 48),
        level: 0.8 + 0.19 * r.unit(),
        seed: r.seed(),
        release_design: None,
    }
}

/// The prepared bridge deriving a claim whose value and standard error come from the input: the
/// value outside the validated range, a negative or non-finite standard error and a claim about
/// another quantity are typed refusals.
fn bridge_derivation(r: &mut Reader, contract: &BridgeContract) {
    let Ok(bridge) = PreparedScientificBridge::prepare(contract.clone()) else {
        return;
    };
    let digest = |byte: u8| SemanticDigest::from_bytes([byte; 32]);
    let claim = ClaimEnvelope::new(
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
        Some(4.0 * r.unit() - 2.0),
        Some(Arc::from("mmol_per_l")),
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
        [Arc::<str>::from("data:study")],
    );
    let other = bridge_quantity("trial:other", "mmol_per_l");
    let quantity = if r.flag() { &contract.source.quantity } else { &other };
    let source = BridgeSource { claim: &claim, quantity };
    let standard_error = match r.byte() % 4 {
        0 => None,
        1 => Some(f64::NAN),
        2 => Some(-r.unit()),
        _ => Some(r.unit()),
    };
    let _ = bridge.derive_with_standard_error(&source, standard_error);
}

/// The measurement-prevalence bridge producer on bytes that are no retained measurement artifact:
/// a retained identity that is not the bytes' own, bytes that are not a measurement model and an
/// empty model set are each a refusal; nothing is derived.
fn bridge_measurement(r: &mut Reader, contract: &BridgeContract) {
    let Ok(bridge) = PreparedScientificBridge::prepare(contract.clone()) else {
        return;
    };
    let length = r.0.len().min(64);
    let bytes = r.0[..length].to_vec();
    let retained = if r.flag() {
        RetainedArtifactIdentity::of_bytes(&bytes)
    } else {
        RetainedArtifactIdentity::of_bytes(b"foreign")
    };
    let binding = MeasurementAnalysisBinding::for_construct(
        &contract.source.quantity,
        None,
        RepresentationVersion {
            coordinate_system_id: "sensor".into(),
            version: u32::from(r.byte()),
        },
    );
    let models: &[MeasurementModel] = &[];
    let expected = format!("{:064x}", r.seed());
    let _ = derive_measurement_bridge_expecting(
        &bridge, &bytes, &retained, &expected, models, None, &binding, &expected,
    );
}

/// The interval of a bridge of posterior draws at a byte-derived level, over a draw table with
/// byte-derived values and a mapping that is exact or carries uncertain coefficients or a declared
/// slope covariance: a level outside (0, 1), a mapping outside the measured scope and a table
/// that is no valid distribution are typed refusals.
fn bridge_distribution_interval(r: &mut Reader) {
    let mut contract = bridge_experiment(r).contract;
    contract.source_value = ValueKind::Posterior;
    contract.target_value = ValueKind::Posterior;
    contract.mapping = BridgeMapping::Affine { intercept: 0.5, slope: 4.0 * r.unit() - 2.0 };
    contract.source_dependence = None;
    contract.mapping_uncertainty = None;
    match r.byte() % 3 {
        0 => {}
        1 => {
            contract.mapping_uncertainty = Some(MappingUncertainty {
                id: "calibration-fit".into(),
                intercept_variance: 0.01,
                slope_variance: 0.04,
                intercept_slope_covariance: -0.005,
            });
        }
        _ => {
            contract.source_dependence = Some(SourceMappingDependence::SlopeCovariance {
                covariance: 0.1 * r.unit(),
                evidence: "shared-sample".into(),
            });
        }
    }
    let rows = 8 + r.count(56);
    let columns =
        [bridge_quantity("trial:biomarker", "mmol_per_l"), bridge_quantity("trial:cost", "usd")];
    let Ok(identity) = DistributionIdentity::new(
        DistributionMeaningWire::CausalFunctionalPosterior,
        &columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "study-1".into(),
            provider_id: "posterior.provider".into(),
            rng_id: "seed:11".into(),
            snapshot_id: "snapshot-1".into(),
            causal_contract_id: "contract-1".into(),
        },
    ) else {
        return;
    };
    let draws: Vec<f64> = (0..rows * 2).map(|_| 4.0 * r.unit() - 1.0).collect();
    let Ok(table) = DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows, 2],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    ) else {
        return;
    };
    let Ok(prepared) = PreparedScientificBridgeDistribution::prepare(contract) else {
        return;
    };
    let ctx = ExecutionContext::production_default(0);
    let Ok(result) = prepared.derive_in(&table, None, r.seed(), &ctx) else {
        return;
    };
    let result: ScientificBridgeDistributionResult = result;
    let level = match r.byte() % 6 {
        0 => f64::NAN,
        1 => 0.0,
        2 => 1.0,
        3 => -0.5,
        4 => 1.5,
        _ => 0.5 + 0.49 * r.unit(),
    };
    let _ = result.bridged_interval(level);
}

fn bridge_images(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let experiment = bridge_experiment(r);
    bridge_derivation(r, &experiment.contract);
    bridge_measurement(r, &experiment.contract);
    bridge_distribution_interval(r);
    let _ = TrialBridgeExperiment::construct(&experiment, &ctx);
    invariants::checked(TrialBridgeExperiment::interval(&experiment, &ctx));
    let request = BridgeImageRequest::TrialConfidence(Box::new(experiment));
    let _ = BridgeImageRequest::evaluate(&request, &ctx);
    let _ = BridgeImageRequest::replay_image(&request, &ctx);
    let digest = |byte: u8| SemanticDigest::from_bytes([byte; 32]);
    if let Ok(stored) = StoredBridgeImage::open(r.0, digest(r.byte()), digest(r.byte())) {
        let _ = BridgeImageRequest::evaluate(&stored.request, &ctx);
        let _ = BridgeImageRequest::replay_image(&stored.request, &ctx);
    }
}

/// The statistical-transport study handle: its checked estimate, grid estimate and refresh run
/// on a study built from byte-derived cell counts, with a stale execution identity, an empty or
/// repeated request grid and a cancelled context among the inputs. Each is a typed refusal or a
/// result; the grid is capped at four requests.
mod statistical_entries {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use antecedent::analysis::StatisticalPreparedState;
    use antecedent::{PreparedStudy, StudyBuilder};
    use antecedent_core::{
        DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind,
        EvidenceRegime, ExecutionContext, RegimeBinding, RegimeId, RegimeKind, SamplingDesign,
        TargetSampling, Value, VariableCoordinate, VariableDomain, VariableId,
    };
    use antecedent_estimate::{EmpiricalTableOptions, RegimeSample, StatisticalTransportInput};
    use antecedent_expr::{Assignment, ExactEvaluationLimits};
    use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
    use antecedent_identify::{ClassicalTransportQuery, SidLimits};

    use super::Reader;

    fn v(i: u32) -> VariableId {
        VariableId::from_raw(i)
    }

    fn sample(snapshot: &str, counts: [usize; 4]) -> RegimeSample {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for (xv, yv, n) in [
            (0.0, 0.0, counts[0]),
            (0.0, 1.0, counts[1]),
            (1.0, 0.0, counts[2]),
            (1.0, 1.0, counts[3]),
        ] {
            x.extend(std::iter::repeat_n(Some(xv), n));
            y.extend(std::iter::repeat_n(Some(yv), n));
        }
        RegimeSample {
            population: Arc::from("target"),
            regime: RegimeId::from_raw(0),
            snapshot_identity: Arc::from(snapshot),
            interventions: Arc::from([]),
            columns: BTreeMap::from([(v(0), x), (v(1), y)]),
        }
    }

    pub(super) fn run(r: &mut Reader) {
        let mut graph = Admg::with_variables(2);
        if graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).is_err() {
            return;
        }
        let Ok(diagram) = SelectionDiagram::try_new(graph, [v(1)]) else {
            return;
        };
        let query = ClassicalTransportQuery {
            outcomes: Arc::from([v(1)]),
            treatments: Arc::from([v(0)]),
            source: Arc::from("source"),
            target: Arc::from("target"),
        };
        let ctx = ExecutionContext::production_default(u64::from(r.byte()));
        let Ok(antecedent_identify::ClassicalTransportResult::Identified(proof)) =
            antecedent_identify::identify_classical_transport(
                &diagram,
                &query,
                SidLimits::default(),
                &ctx,
            )
        else {
            return;
        };
        let coordinate = |i: u32| VariableCoordinate {
            variable: v(i),
            domain: VariableDomain::Binary,
            unit: None,
        };
        let Ok(environment) = Environment::try_new("target", [coordinate(0), coordinate(1)], [])
        else {
            return;
        };
        let Ok(regime) = EvidenceRegime::try_new(
            RegimeId::from_raw(0),
            RegimeKind::Observational,
            EvidenceKind::Available,
            [],
            [],
            [v(0), v(1)],
            "target",
            DistributionAvailability::Joint,
        ) else {
            return;
        };
        let snapshot = "fuzz-entry";
        let Ok(catalog) = EvidenceCatalog::try_new(
            [environment],
            [regime],
            [RegimeBinding {
                dataset_identity: None,
                regime: RegimeId::from_raw(0),
                snapshot_identity: Arc::from(snapshot),
                schema_names: Arc::from([]),
                sampling: SamplingDesign::Independent,
                weights: None,
                dependence: DependenceGroup::IndependentStudies,
            }],
            Some(TargetSampling::RepresentativeSample),
        ) else {
            return;
        };
        let Ok(bound) = proof.bind_catalog(&catalog) else {
            return;
        };
        let counts = [
            1 + usize::from(r.byte() % 12),
            usize::from(r.byte() % 12),
            usize::from(r.byte() % 12),
            1 + usize::from(r.byte() % 12),
        ];
        let options =
            EmpiricalTableOptions { bootstrap_replicates: 0, ..EmpiricalTableOptions::default() };
        let request = |value: i64| Assignment::from_pairs([(v(0), Value::Int64(value))]);
        let input = StatisticalTransportInput {
            supplied: Vec::new(),
            samples: vec![sample(snapshot, counts)],
        };
        let built: Result<PreparedStudy<StatisticalPreparedState>, _> =
            StudyBuilder::statistical_transport(
                diagram,
                bound,
                input,
                request(1),
                ExactEvaluationLimits::default(),
                options,
                &ctx,
            );
        let Ok(mut study) = built else {
            return;
        };
        if r.flag() {
            ctx.cancellation.cancel();
        }
        let stale: String = r.0.iter().take(16).map(|byte| char::from(byte & 0x7f)).collect();
        let _ = study.estimate_checked(&stale, &ctx);
        let grid: Vec<Assignment> =
            (0..r.count(4)).map(|_| request(i64::from(r.byte() % 3))).collect();
        let _ = study.estimate_grid(&grid, &ctx);
        let _ = study.refresh(
            StatisticalTransportInput {
                supplied: Vec::new(),
                samples: vec![sample(snapshot, [counts[3], counts[2], counts[1], counts[0]])],
            },
            &ctx,
        );
    }
}

/// Mechanism revision entries: a pooled set's joint law and a stack's sample.
mod revision_entries {
    use super::Reader;
    use antecedent::analysis::mechanism_revision::{
        JointBetweenSpec, JointMemberSpec, JointPoolingSpec, JointWithinSpec,
    };
    use antecedent::{
        DependenceInput, EvidenceLedgerSession, MechanismCompositionRequest, MechanismInput,
        MechanismPoolingRequest, MechanismRevisionSession, MechanismSource, PoolingMemberSpec,
        RevisionOptions, StackCandidate, StackValidation, StackingConfig, StudyBuilder,
    };
    use antecedent_contract::evidence_ledger::{
        ObservationId, SourceDeclaration, SourceId, SourceKind,
    };
    use antecedent_contract::mechanism_revision::{
        EvidenceMembership, EvidenceRole, RevisionContext,
    };
    use antecedent_contract::{
        MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
    };
    use antecedent_core::ExecutionContext;
    use antecedent_model::compose::pooling::{ContinuityHandling, Exchangeability, TauTreatment};
    use antecedent_model::compose::{
        Domain, MechanismUncertainty, ParameterTerm, SampleTable, UncertaintyMeaning,
    };

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(5)
    }

    fn quantity(variable: &str, population: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: variable.into(),
            variable_name: variable.into(),
            role: if variable == "X" { QuantityRole::Treatment } else { QuantityRole::Outcome },
            units: "u".into(),
            population_id: population.into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: "realization".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }
    }

    fn linear(
        variable: &str,
        population: &str,
        intercept: f64,
        parents: &[(&str, f64)],
        artifact: &str,
        evidence: SourceId,
        uncertainty: Option<MechanismUncertainty>,
    ) -> MechanismInput {
        MechanismInput {
            declaration: MechanismDeclaration {
                output: quantity(variable, population),
                parents: parents.iter().map(|(p, _)| quantity(p, population)).collect(),
                conditioning_variable_ids: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
                origin: MechanismOriginKind::Fitted,
                artifact_id: artifact.into(),
                evidence_id: evidence.to_hex(),
                latent_causes: Vec::new(),
            },
            source: MechanismSource::FittedLinear {
                intercept,
                sigma: 1.0,
                coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
            },
            output_support: Domain::Real,
            parent_domains: parents.iter().map(|(p, _)| ((*p).to_owned(), Domain::Real)).collect(),
            uncertainty,
            latent_loadings: Vec::new(),
        }
    }

    fn law(variance: f64) -> MechanismUncertainty {
        MechanismUncertainty {
            meaning: UncertaintyMeaning::SamplingDistribution,
            parameters: vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())],
            covariance: vec![variance, 0.0, 0.0, variance],
        }
    }

    fn request(mechanisms: Vec<MechanismInput>) -> MechanismCompositionRequest {
        let edges = mechanisms
            .iter()
            .flat_map(|m| {
                m.declaration
                    .parents
                    .iter()
                    .map(|p| (p.variable_id.clone(), m.declaration.output.variable_id.clone()))
            })
            .collect();
        MechanismCompositionRequest {
            target_population_id: "pop".into(),
            target_regime_id: "observational".into(),
            mechanisms,
            edges,
            admissions: Vec::new(),
            dependence: DependenceInput::IndependentByDesign {
                justification: "estimated from disjoint evidence".into(),
            },
            admit_declared_mechanisms: false,
        }
    }

    fn source(
        ledger: &mut EvidenceLedgerSession,
        label: &str,
        rows: std::ops::Range<u64>,
    ) -> SourceId {
        ledger
            .add_source(
                SourceDeclaration::new(label, SourceKind::ObservationSet).with_observations(
                    rows.map(|i| ObservationId::from_key("unit", &i.to_le_bytes())),
                ),
            )
            .unwrap()
    }

    struct Sources {
        ledger: EvidenceLedgerSession,
        root: SourceId,
        first: SourceId,
        second: SourceId,
        valid: SourceId,
    }

    fn sources() -> Sources {
        let mut ledger = StudyBuilder::evidence_ledger();
        let first = source(&mut ledger, "first fit", 0..100);
        let second = source(&mut ledger, "second fit", 100..200);
        let valid = source(&mut ledger, "held-out", 200..300);
        let root = source(&mut ledger, "root fit", 400..500);
        Sources { ledger, root, first, second, valid }
    }

    /// One fixture of two alternatives with fuzzed slopes, estimate variance, draw count and row
    /// count: a pooled set's joint law and a stack's sample are each a result or a typed refusal.
    pub fn run(r: &mut Reader) {
        let fx = sources();
        let variance = 0.001 + r.unit();
        let slopes = (r.unit() * 4.0 - 2.0, r.unit() * 4.0 - 2.0);
        let mut uncertain = |slope: f64, artifact: &str, evidence| {
            linear("Y", "pop", r.unit(), &[("X", slope)], artifact, evidence, Some(law(variance)))
        };
        let first = uncertain(slopes.0, "fit:Y", fx.first);
        let second = uncertain(slopes.1, "fit:Y:1", fx.second);
        let Ok(composition) = StudyBuilder::mechanism_composition(
            request(vec![linear("X", "pop", 0.0, &[], "fit:X", fx.root, None), first]),
            &ctx(),
        ) else {
            return;
        };
        let Ok(mut session) = MechanismRevisionSession::introduce(composition) else {
            return;
        };
        let Some(parent) = session.version_of("Y") else {
            return;
        };
        let draws = r.count(40);
        let rows = r.count(40);
        if r.flag() {
            let Ok(revised) = session.specialize(
                "Y",
                RevisionContext {
                    population_id: "pop_1".into(),
                    regime_id: "observational".into(),
                },
                linear(
                    "Y",
                    "pop_1",
                    0.0,
                    &[("X", slopes.1)],
                    "fit:Y:1",
                    fx.second,
                    Some(law(variance)),
                ),
                &RevisionOptions::default(),
            ) else {
                return;
            };
            let child = revised.versions()[0];
            let member = |version, evidence| PoolingMemberSpec {
                version,
                evidence: vec![evidence],
                row_counts: Vec::new(),
                log_sigma_standard_error: None,
            };
            let covariance = vec![variance, 0.0, 0.0, variance];
            let joint_member = || JointMemberSpec {
                more_versions: Vec::new(),
                within: JointWithinSpec::Supplied(covariance.clone()),
                evidence_dependence: None,
            };
            let request = MechanismPoolingRequest {
                parent: member(parent, fx.first),
                children: vec![member(child, fx.second)],
                exchangeability: Exchangeability::ParentAndChildren,
                assumption_id: Some("exchangeable".into()),
                tau: TauTreatment::Reml,
                continuity: ContinuityHandling::Refuse,
                joint: Some(JointPoolingSpec {
                    coordinates: None,
                    between: JointBetweenSpec::Fixed(vec![variance, 0.0, 0.0, variance]),
                    covariance_id: "between".into(),
                    members: vec![joint_member(), joint_member()],
                }),
            };
            let pooled: Result<antecedent::PooledMechanismSet, _> =
                session.pool(&request, &fx.ledger, &ctx());
            if let Ok(pooled) = pooled {
                let _ = pooled.joint_law(&[0, 1], draws, &ctx());
                let _ = pooled.joint_law(&[0], draws, &ctx());
            }
            return;
        }
        let Ok(alternative) = session.add_alternative("Y", second, &RevisionOptions::default())
        else {
            return;
        };
        let alternative = alternative.versions()[0];
        let Ok(base) = session.composition().cloned() else {
            return;
        };
        let Ok(other) = session.composition_with(&[alternative], &ctx()) else {
            return;
        };
        let candidates = vec![
            StackCandidate { label: "first".into(), composition: base, version: Some(parent) },
            StackCandidate {
                label: "second".into(),
                composition: other,
                version: Some(alternative),
            },
        ];
        let table = SampleTable {
            variables: vec!["X".into(), "Y".into()],
            columns: vec![vec![1.0, 1.0], vec![r.unit(), r.unit() * 3.0]],
        };
        let memberships = vec![
            EvidenceMembership::new(EvidenceRole::Fit, [fx.first, fx.second]),
            EvidenceMembership::new(EvidenceRole::Validation, [fx.valid]),
        ];
        let stacked: Result<antecedent::StackedMechanismComposition, _> = session.stack(
            candidates,
            StackValidation::Gaussian(table),
            memberships,
            &fx.ledger,
            StackingConfig::new(60, 3),
            &ctx(),
        );
        if let Ok(stacked) = stacked {
            let _ = stacked.sample(&[("X", r.unit())], rows, &ctx());
            let _ = stacked.sample(&[("Z", 1.0)], rows, &ctx());
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&tag, rest)) = data.split_first() else {
        return;
    };
    let mut r = Reader(rest);
    match tag % 15 {
        0 => batch_retarget(&mut r),
        1 => scenario_invariance(&mut r),
        2 => weighted_target(&mut r),
        3 => transport_estimators(&mut r),
        4 => discovered_class_transport(&mut r),
        5 => excitation_release(&mut r),
        6 => joint_transport(&mut r),
        7 => tradeoff_structural(&mut r),
        8 => transported_path_specific(&mut r),
        9 => mechanism_transport(&mut r),
        10 => typed_mechanisms(&mut r),
        11 => external_cyclic(&mut r),
        12 => bridge_images(&mut r),
        13 => statistical_entries::run(&mut r),
        14 => revision_entries::run(&mut r),
        _ => transport_estimators(&mut r),
    }
});
