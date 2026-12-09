//! Fuzz the construction of input and compiled-handle types from decoded bytes. The first byte
//! picks one type; the remainder is decoded (or read as bounded numbers) into its constructor,
//! and a built handle is passed to its compile, prepare or evaluate entry.
//!
//! Results with a cheap contractual invariant are asserted through `invariants`; the other
//! discarded results carry none, so for them this target checks the absence of panics and undefined
//! behaviour only.
#![no_main]

#[path = "../common/invariants.rs"]
mod invariants;

use std::sync::Arc;

use antecedent::analysis::claim_decision_programs::{ContractSource, SuppliedClaimSet};
use antecedent::analysis::compiled_temporal_interval::TemporalDependentIntervalRequest;
use antecedent::analysis::events::{ForecastAssessmentRequest, PreparedForecastAssessment};
use antecedent::analysis::kernel_programs::split_effect::CompiledSplitEffect;
use antecedent::analysis::tradeoff_decision_programs::{
    CompiledTradeoffCertifiedLawDecision, CompiledTradeoffCertifiedStructuralDecision,
    CompiledTradeoffDecision, CompiledTradeoffLawDecision, CompiledTradeoffStructures,
    compile_tradeoff_decision, compile_tradeoff_structural_decision,
};
use antecedent::analysis::transport_identification::{
    CompiledTransportIdentification, TransportIdentificationRequest,
    compile_transport_identification,
};
use antecedent::inference::PartialCorrelation;
use antecedent::inference::measurement_error::{
    BinaryErrorRates, ExposureErrorStructure, ExposureOutcomeCounts, LatentClassData,
    LatentClassSettings, SoftExposureData,
};
use antecedent::{
    DependenceInput, EvidenceLedgerSession, IntervalEstimand, MechanismCompositionRequest,
    MechanismInput, MechanismSource, PreparedMechanismComposition, Study, StudyBuilder,
};
use antecedent_contract::{
    ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus, MechanismDeclaration,
    MechanismOriginKind, QuantityRole, ReasoningView, ScientificQuantity, SlotAvailability,
};
use antecedent_core::{
    ContractIdentities, CounterfactualEvent, CounterfactualEventQuery, EdgeRoute, ExecutionContext,
    ExogenousCoupling, RegimeId, SemanticDigest, SupportStatus, Value, VariableId, WorldId,
    WorldSpec,
};
use antecedent_design::decision_contract::{ActionKind, DecisionCriterion, StructuralPolicy};
use antecedent_design::decision_reliability::WithinStreamDependence;
use antecedent_design::decision_transported_source::{
    TransportDeclaration, TransportedResponse, TransportedRoute,
};
use antecedent_design::intervention_schedule_decision::ScheduleTargetCohort;
use antecedent_design::preference_contract::{
    ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
};
use antecedent_design::preference_evaluation::PreferenceEvaluationOptions;
use antecedent_design::preference_model::{
    Attribute, PreferenceExpr as P, PreferenceParameter, PreferenceSet, ValueModel,
};
use antecedent_design::{
    DecisionConstraint, DecisionProblem, DesignError, Utility, evaluate_decision,
};
use antecedent_discovery::selective::DiscoveredStructure;
use antecedent_estimate::SamplingWeights;
use antecedent_estimate::measurement::ExposureMeasurement;
use antecedent_estimate::policy_value::{BinaryPolicyDesign, evaluate_policy_value_scores};
use antecedent_estimate::temporal_dependent_interval::{DependentIntervalConfig, IntervalMethod};
use antecedent_estimate::{
    AdjustedEstimate, ChainPatternLaw, ReportingScale, evaluate_chain_recovery,
};
use antecedent_expr::{DiscreteAxis, ExactDiscreteLaw, InterventionAssignment, LawTolerance};
use antecedent_graph::{Admg, Dag, NodeRef};
use antecedent_identify::{
    ChainPartial, ChainRecoveryDecision, ChainRecoveryPlan, ChainRecoveryQuery,
    CounterfactualTransportQuery, CounterfactualTransportSource, decide_chain_recovery,
};
use antecedent_io::mechanism_discrepancy_artifact::MechanismDiscrepancyRequestWire;
use antecedent_io_core::PriorCatalog;
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
use antecedent_model::compose::{Domain, TabularRow};
use antecedent_prob::{
    BetaHyperparameters, BetaSource, GammaHyperparameters, GammaSource, WeightedTarget,
    compose_beta_power_priors,
};
use antecedent_validate::{MsmWeightPeriod, msm_parameter_fit_refitting_weights};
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

    fn rest(&self) -> &'a [u8] {
        self.0
    }
}

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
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
        dense.push(graph.add_node(NodeRef::Static(VariableId::from_raw(raw))).ok()?);
    }
    for (a, b) in edges {
        let _ = graph.insert_directed(dense[a as usize], dense[b as usize]);
    }
    let v = VariableId::from_raw;
    let query = ChainRecoveryQuery {
        first: ChainPartial { variable: v(x1), response: v(r1), proxy: v(p1) },
        second: ChainPartial { variable: v(x2), response: v(r2), proxy: v(p2) },
    };
    Some((graph, query))
}

fn chain_recovery(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let Some((graph, query)) = chain_graph(r) else {
        return;
    };
    if let Ok(ChainRecoveryDecision::Recovered(plan)) = decide_chain_recovery(&graph, &query, &ctx)
    {
        let _ = ChainRecoveryPlan::is_intact(&plan);
        let weights = r.units(8);
        let total: f64 = weights.iter().sum::<f64>() + 0.01;
        let cell = |i: usize| weights[i] / total;
        let neither = 1.0 - (0..8).map(cell).sum::<f64>();
        if let Ok(law) = ChainPatternLaw::new(
            [[cell(0), cell(1)], [cell(2), cell(3)]],
            [cell(4), cell(5)],
            [cell(6), cell(7)],
            neither,
        ) {
            // The same plan and law give the same verdict.
            assert_eq!(
                evaluate_chain_recovery(&plan, &law).is_ok(),
                evaluate_chain_recovery(&plan, &law).is_ok()
            );
        }
    }
}

fn transport_identification(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let Some((graph, query)) = chain_graph(r) else {
        return;
    };
    let request = TransportIdentificationRequest::ChainRecovery { graph, query };
    if let Ok(compiled) = compile_transport_identification(request, &ctx) {
        let _ = CompiledTransportIdentification::plan_view(&compiled);
        let _ = CompiledTransportIdentification::identify(&compiled, &ctx);
    }
}

struct ZeroUtility;

impl Utility<u8, u8> for ZeroUtility {
    fn evaluate_batch(
        &self,
        _actions: &[u8],
        _outcomes: &[u8],
        out: &mut [f64],
    ) -> Result<(), DesignError> {
        out.fill(0.0);
        Ok(())
    }
}

struct AlwaysSatisfied;

impl DecisionConstraint<u8, u8> for AlwaysSatisfied {
    fn name(&self) -> &str {
        "always"
    }

    fn satisfaction_batch(&self, _actions: &[u8], _outcomes: &[u8], out: &mut [f64]) {
        out.fill(1.0);
    }
}

fn decision_problem(r: &mut Reader) {
    let actions: Vec<u8> = (0..=r.count(7)).map(|i| i as u8).collect();
    let outcomes: Vec<u8> = (0..=r.count(15)).map(|i| i as u8).collect();
    let problem =
        DecisionProblem::new(actions, Arc::new(ZeroUtility), vec![Arc::new(AlwaysSatisfied)]);
    assert_eq!(
        evaluate_decision(&problem, &outcomes).is_ok(),
        evaluate_decision(&problem, &outcomes).is_ok()
    );
}

fn binary_policy_design(r: &mut Reader) {
    let n = r.count(32);
    let outcome = r.units(n);
    let assignment = r.flags(n);
    let actions = r.flags(n);
    let reference = r.flags(n);
    let propensity: Vec<f64> = r.units(n).into_iter().map(|p| 0.1 + 0.8 * p).collect();
    let costs = r.units(n);
    let reference_costs = r.units(n);
    let mu0 = r.units(n);
    let mu1 = r.units(n);
    let design = BinaryPolicyDesign {
        assignment: &assignment,
        actions: &actions,
        propensity: &propensity,
        reference: &reference,
        costs: &costs,
        reference_costs: &reference_costs,
    };
    assert_eq!(
        evaluate_policy_value_scores(&outcome, &design, &mu0, &mu1).is_ok(),
        evaluate_policy_value_scores(&outcome, &design, &mu0, &mu1).is_ok()
    );
}

fn schedule_target_cohort(r: &mut Reader) {
    assert_eq!(
        serde_json::from_slice::<ScheduleTargetCohort>(r.rest()).is_ok(),
        serde_json::from_slice::<ScheduleTargetCohort>(r.rest()).is_ok()
    );
    let n = r.count(48);
    let baseline = r.flags(n);
    assert_eq!(
        ScheduleTargetCohort::fit(&baseline).is_ok(),
        ScheduleTargetCohort::fit(&baseline).is_ok()
    );
}

fn exposure_measurement(r: &mut Reader) {
    let n = r.count(32);
    let measurement = ExposureMeasurement::Soft { probability: r.units(n) };
    let copy = ExposureMeasurement::clone(&measurement);
    let _ = ExposureMeasurement::units(&copy);
    let _ = ExposureMeasurement::identity(&copy);
}

fn exposure_outcome_counts(r: &mut Reader) {
    let cases = u64::from(r.byte());
    let controls = u64::from(r.byte());
    let counts = ExposureOutcomeCounts {
        cases,
        controls,
        exposed_cases: u64::from(r.byte()) % (cases + 1),
        exposed_controls: u64::from(r.byte()) % (controls + 1),
    };
    let rates = BinaryErrorRates {
        sensitivity: r.unit(),
        specificity: r.unit(),
        sensitivity_variance: r.unit() * 0.01,
        specificity_variance: r.unit() * 0.01,
    };
    std::hint::black_box((&counts, ExposureErrorStructure::Shared(rates)));
}

fn forecast_assessment(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    if let Ok(request) = serde_json::from_slice::<ForecastAssessmentRequest>(r.rest())
        && let Ok(prepared) = Study::prepare_event_assessment(request, &ctx)
    {
        let _ = PreparedForecastAssessment::plan_view(&prepared);
    }
}

fn scientific_quantity(variable: &str, role: QuantityRole) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role,
        units: "category".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn table_input(variable: &str, parents: &[&str], rows: &[(&[&str], [f64; 2])]) -> MechanismInput {
    let levels = vec!["0".to_owned(), "1".to_owned()];
    let role =
        |name: &str| if name == "Y" { QuantityRole::Outcome } else { QuantityRole::Covariate };
    MechanismInput {
        declaration: MechanismDeclaration {
            output: scientific_quantity(variable, role(variable)),
            parents: parents.iter().map(|p| scientific_quantity(p, role(p))).collect(),
            conditioning_variable_ids: parents.iter().map(|p| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::Declared,
            artifact_id: format!("declared:{variable}"),
            evidence_id: format!("assumed:{variable}"),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::DeclaredTable {
            levels: levels.clone(),
            rows: rows
                .iter()
                .map(|(config, p)| TabularRow {
                    parent_levels: parents
                        .iter()
                        .zip(config.iter())
                        .map(|(parent, level)| ((*parent).to_owned(), (*level).to_owned()))
                        .collect(),
                    probabilities: vec![("0".to_owned(), p[0]), ("1".to_owned(), p[1])],
                })
                .collect(),
        },
        output_support: Domain::Levels(levels.clone()),
        parent_domains: parents
            .iter()
            .map(|parent| ((*parent).to_owned(), Domain::Levels(levels.clone())))
            .collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn mechanism_composition(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let prevalence = r.unit();
    let outcome_given_zero = r.unit();
    let outcome_given_one = r.unit();
    let request = MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        mechanisms: vec![
            table_input("C", &[], &[(&[], [1.0 - prevalence, prevalence])]),
            table_input(
                "Y",
                &["C"],
                &[
                    (&["0"], [1.0 - outcome_given_zero, outcome_given_zero]),
                    (&["1"], [1.0 - outcome_given_one, outcome_given_one]),
                ],
            ),
        ],
        edges: vec![("C".into(), "Y".into())],
        admissions: Vec::new(),
        dependence: DependenceInput::Unknown,
        admit_declared_mechanisms: true,
    };
    if let Ok(prepared) = StudyBuilder::mechanism_composition(request, &ctx) {
        let _ = PreparedMechanismComposition::family(&prepared);
        let _ = PreparedMechanismComposition::variables(&prepared);
        invariants::checked_hex(&PreparedMechanismComposition::plan_identity_hex(&prepared));
    }
}

fn distribution_identity(r: &mut Reader) {
    assert_eq!(
        serde_json::from_slice::<DistributionIdentity>(r.rest()).is_ok(),
        serde_json::from_slice::<DistributionIdentity>(r.rest()).is_ok()
    );
}

fn split_effect(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    if let Ok(compiled) = Study::compile_split_effect_source(r.rest(), &ctx) {
        let _ = CompiledSplitEffect::source_artifact(&compiled);
        invariants::checked(CompiledSplitEffect::measure(&compiled, &ctx));
    }
}

fn counterfactual_transport_query(r: &mut Reader) {
    let v = VariableId::from_raw;
    let level = r.unit();
    let Ok(world) = WorldSpec::new([(v(0), level)], Vec::<EdgeRoute>::new()) else {
        return;
    };
    let event = CounterfactualEvent::new(WorldId::new(0), v(1), r.unit());
    let Ok(event) = event else {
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
        selection_targets: Arc::from(vec![v(0)]),
        controllable: Arc::from(vec![v(0)]),
    };
    let query = CounterfactualTransportQuery {
        event: event_query,
        sources: Arc::from(vec![source]),
        target: Arc::from("target"),
    };
    let _ = CounterfactualTransportQuery::clone(&query);
}

fn claim_envelope(r: &mut Reader) {
    let envelope = ClaimEnvelope::new(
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
    );
    let _ = ClaimEnvelope::clone(&envelope);
}

fn discovered_structure(r: &mut Reader) {
    let dag = Dag::with_variables(u32::try_from(r.count(6)).unwrap_or(0));
    let structure = DiscoveredStructure::from_dag(&dag);
    let _ = DiscoveredStructure::clone(&structure);
}

fn transported_response(r: &mut Reader) {
    let declaration = TransportDeclaration {
        route: TransportedRoute::Policy,
        source_identity: "transport-1".into(),
        source_populations: vec!["trial".into()],
        target_population: "pop".into(),
        transport_identities: vec!["diagram-1".into()],
        assumptions: vec!["selection acts on age only".into()],
        support: SupportStatus::Extrapolative,
        uncalibrated_standard_error: Some(r.unit()),
        provider_id: "transport-provider".into(),
        snapshot_id: "snapshot-1".into(),
        causal_contract_id: "contract-1".into(),
    };
    let coordinate = ScientificQuantity {
        variable_id: "Y".into(),
        variable_name: "Y".into(),
        role: QuantityRole::Outcome,
        units: "u".into(),
        population_id: "pop".into(),
        regime_id: "do(X=a)".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    };
    let mean = r.unit();
    if let Ok(response) =
        TransportedResponse::declared_point(vec![coordinate], vec![mean], &declaration)
    {
        let _ = TransportedResponse::clone(&response);
    }
}

fn within_stream_dependence(r: &mut Reader) {
    assert_eq!(
        serde_json::from_slice::<WithinStreamDependence>(r.rest()).is_ok(),
        serde_json::from_slice::<WithinStreamDependence>(r.rest()).is_ok()
    );
}

fn partial_correlation(_r: &mut Reader) {
    let test = PartialCorrelation::new();
    let _ = PartialCorrelation::clone(&test);
}

fn evidence_ledger_session(_r: &mut Reader) {
    let session = EvidenceLedgerSession::default();
    let _ = EvidenceLedgerSession::clone(&session);
}

fn soft_exposure_data(r: &mut Reader) {
    let n = r.count(32);
    let outcome = r.units(n);
    let probability = r.units(n);
    let covariates = r.units(n);
    let data = SoftExposureData {
        outcome: &outcome,
        probability: &probability,
        covariates: &covariates,
        covariate_count: 1,
    };
    std::hint::black_box(&data);
}

fn msm_weight_period(r: &mut Reader) {
    let n = r.count(24);
    let outcome = r.units(n);
    let exposures = vec![r.units(n)];
    let period = MsmWeightPeriod {
        treatment: r.flags(n).into_iter().map(|b| f64::from(u8::from(b))).collect(),
        numerator: vec![r.units(n)],
        denominator: vec![r.units(n), r.units(n)],
    };
    let replicates = r.count(8);
    let seed = u64::from(r.byte());
    let _ = msm_parameter_fit_refitting_weights(&outcome, &exposures, &[period], replicates, seed);
}

fn prior_catalog(_r: &mut Reader) {
    let empty = PriorCatalog::new();
    let from_sources = PriorCatalog::from_sources(Vec::new());
    let _ = PriorCatalog::clone(&empty) == from_sources;
}

fn exact_discrete_law(r: &mut Reader) {
    let first = r.unit();
    let axis = DiscreteAxis {
        variable: VariableId::from_raw(0),
        values: Arc::from(vec![Value::f64(0.0), Value::f64(1.0)]),
    };
    let _ = ExactDiscreteLaw::try_new(
        "pop",
        RegimeId::from_raw(0),
        Vec::<InterventionAssignment>::new(),
        vec![axis],
        vec![first, 1.0 - first],
        "snapshot",
        LawTolerance::default(),
    );
}

fn temporal_dependent_interval(r: &mut Reader) {
    let config = DependentIntervalConfig {
        replicates: 100 + r.count(100),
        seed: u64::from(r.byte()),
        level: 0.5 + 0.49 * r.unit(),
        method: IntervalMethod::Studentized,
        min_units: r.count(20),
        max_failed_fraction: r.unit(),
    };
    let sequence = [u32::from(r.byte() % 3), u32::from(r.byte() % 3)];
    let estimand = if r.flag() {
        IntervalEstimand::Observed
    } else {
        IntervalEstimand::FixedState(u32::from(r.byte() % 3))
    };
    let request =
        TemporalDependentIntervalRequest::new("snapshot", None, sequence, estimand, config);
    let _ = Study::compile_temporal_dependent_interval(request);
}

fn beta_hyperparameters(r: &mut Reader) {
    let mean = r.unit();
    let variance = r.unit() * 0.25;
    let base = BetaHyperparameters::from_moments(mean, variance)
        .unwrap_or(BetaHyperparameters { alpha: 1.0, beta: 1.0 });
    let trials = u64::from(r.byte()) + 1;
    let successes = u64::from(r.byte()) % (trials + 1);
    let _ = compose_beta_power_priors(base, &[(successes, trials, r.unit())]);
}

fn power_prior_sources(r: &mut Reader) {
    let alpha = r.wild();
    let beta = BetaSource {
        base: BetaHyperparameters { alpha: r.wild(), beta: r.wild() },
        successes: u64::from(r.byte()) * u64::from(r.flag()) * 1_000_000_007,
        trials: u64::from(r.byte()) * 1_000_000_007,
    };
    invariants::checked(beta.power_prior(alpha));
    invariants::checked(beta.power_prior(r.unit()));
    let gamma = GammaSource {
        base: GammaHyperparameters { shape: r.wild(), rate: r.wild() },
        total_count: u64::from(r.byte()) * 1_000_000_007,
        exposure: r.wild(),
    };
    invariants::checked(gamma.power_prior(alpha));
    invariants::checked(gamma.power_prior(r.unit()));
}

fn weighted_target_and_sampling_weights(r: &mut Reader) {
    let n_effects = r.count(64);
    let n_weights = if r.flag() { n_effects } else { r.count(64) };
    let effects = r.wilds(n_effects);
    let weights = r.wilds(n_weights);
    if let Ok(target) = WeightedTarget::from_row_weights(effects, weights.clone()) {
        let _ = target.overlap();
        let _ = target.check_overlap();
        if let Ok(strict) = target.with_min_ess_fraction(r.wild()) {
            let _ = strict.overlap();
            let _ = strict.check_overlap();
        }
    }
    if let Ok(declared) = SamplingWeights::new(weights) {
        let rows = if r.flag() { declared.source().len() } else { r.count(64) };
        let mut mask = r.flags(rows);
        let zero_weight_rows = u64::from(r.byte());
        let _ = declared.retained(&mask, zero_weight_rows);
        let _ = declared.restrict(&mut mask);
    }
}

fn adjusted_estimate(r: &mut Reader) {
    let scale = match r.byte() % 4 {
        0 => ReportingScale::MeanDifference,
        1 => ReportingScale::RiskDifference,
        2 => ReportingScale::LogRiskRatio,
        _ => ReportingScale::LogOddsRatio,
    };
    let estimate = AdjustedEstimate {
        estimate: r.unit(),
        se: if r.flag() { Some(r.unit()) } else { None },
        active: r.unit(),
        control: r.unit(),
        scale,
        all_observed_population: r.flag(),
    };
    let _ = AdjustedEstimate::clone(&estimate);
    let _ = AdjustedEstimate::mean_difference(r.unit(), None);
}

fn mechanism_discrepancy_request(r: &mut Reader) {
    assert_eq!(
        serde_json::from_slice::<MechanismDiscrepancyRequestWire>(r.rest()).is_ok(),
        serde_json::from_slice::<MechanismDiscrepancyRequestWire>(r.rest()).is_ok()
    );
}

fn marked_parameters(r: &mut Reader) {
    assert_eq!(
        serde_json::from_slice::<antecedent::analysis::events::MarkedParameters>(r.rest()).is_ok(),
        serde_json::from_slice::<antecedent::analysis::events::MarkedParameters>(r.rest()).is_ok()
    );
}

fn latent_class_settings(r: &mut Reader) {
    let units = 8 + r.count(32);
    let coding_count = 3;
    let codings: Vec<u8> = (0..units * coding_count).map(|_| r.byte() % 2).collect();
    let data =
        LatentClassData { codings: &codings, units, coding_count, categories: 2, latent_levels: 2 };
    let settings = LatentClassSettings {
        starts: 1 + r.count(2),
        max_iterations: 1 + r.count(40),
        tolerance: 1e-6,
        min_separation: 0.05,
        seed: u64::from(r.byte()),
    };
    std::hint::black_box((&data, &settings));
}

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
    let value = P::difference(P::Attribute(0), P::product(P::Parameter(0), P::Attribute(1)));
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
            value,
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

fn tradeoff_law_decisions(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let rows = 1 + r.count(7);
    let values: Vec<f64> = (0..rows * 4).map(|_| 10.0 * r.unit()).collect();
    let Some(law) = preference_law(&values) else {
        return;
    };
    let contract = preference_contract(r);
    let compiled = compile_tradeoff_decision(
        contract,
        None,
        PreferenceEvaluationOptions::default(),
        ContractSource::Law(law),
        &ctx,
    );
    match compiled {
        Ok(CompiledTradeoffDecision::Exact(handle)) => {
            let _ = CompiledTradeoffLawDecision::plan_view(&handle);
            let _ = CompiledTradeoffLawDecision::identity(&handle);
        }
        Ok(CompiledTradeoffDecision::Certified(handle)) => {
            let _ = CompiledTradeoffCertifiedLawDecision::plan_view(&handle);
            let _ = CompiledTradeoffCertifiedLawDecision::identity(&handle);
        }
        Err(_) => {}
    }
}

fn tradeoff_structural_decision(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let contract = preference_contract(r);
    let compiled = compile_tradeoff_structural_decision(
        contract,
        None,
        PreferenceEvaluationOptions::default(),
        SuppliedClaimSet::GraphDependent(Vec::new()),
        &ctx,
    );
    if let Ok(CompiledTradeoffStructures::Certified(handle)) = compiled {
        let _ = CompiledTradeoffCertifiedStructuralDecision::plan_view(&handle);
        let _ = CompiledTradeoffCertifiedStructuralDecision::identity(&handle);
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&tag, rest)) = data.split_first() else {
        return;
    };
    let mut r = Reader(rest);
    match tag % 32 {
        0 => chain_recovery(&mut r),
        1 => transport_identification(&mut r),
        2 => decision_problem(&mut r),
        3 => binary_policy_design(&mut r),
        4 => schedule_target_cohort(&mut r),
        5 => exposure_measurement(&mut r),
        6 => exposure_outcome_counts(&mut r),
        7 => forecast_assessment(&mut r),
        8 => mechanism_composition(&mut r),
        9 => distribution_identity(&mut r),
        10 => split_effect(&mut r),
        11 => counterfactual_transport_query(&mut r),
        12 => claim_envelope(&mut r),
        13 => discovered_structure(&mut r),
        14 => transported_response(&mut r),
        15 => within_stream_dependence(&mut r),
        16 => partial_correlation(&mut r),
        17 => evidence_ledger_session(&mut r),
        18 => soft_exposure_data(&mut r),
        19 => msm_weight_period(&mut r),
        20 => prior_catalog(&mut r),
        21 => exact_discrete_law(&mut r),
        22 => temporal_dependent_interval(&mut r),
        23 => beta_hyperparameters(&mut r),
        24 => adjusted_estimate(&mut r),
        25 => mechanism_discrepancy_request(&mut r),
        26 => marked_parameters(&mut r),
        27 => latent_class_settings(&mut r),
        28 => tradeoff_law_decisions(&mut r),
        29 => tradeoff_structural_decision(&mut r),
        30 => power_prior_sources(&mut r),
        31 => weighted_target_and_sampling_weights(&mut r),
        _ => {}
    }
});
