//! Fuzz the adaptive and choice inference entries, study ranking, compact export evaluation, the
//! event-process handles, the evidence-ledger interval candidate, the temporal interval and
//! refresh artifacts, the categorical and missing-outcome candidates and the inverse-query
//! sources. The first byte picks one entry; the remainder is decoded into its inputs by a
//! cursor whose reads never fail.
//!
//! Results with a cheap contractual invariant are asserted through `invariants`; the other
//! discarded results carry none, so for them this target checks the absence of panics and undefined
//! behaviour only.
#![no_main]
#![allow(deprecated, reason = "the deprecated direct entries are the surfaces under test")]

#[path = "../common/invariants.rs"]
mod invariants;

use antecedent::analysis::categorical_posterior_candidate::{
    self, CategoricalPosteriorCandidateRequest, CategoricalSamplingPremise,
    PreparedCategoricalPosteriorCandidate,
};
use antecedent::analysis::choice_ranking::{self, StudyCandidate};
use antecedent::analysis::compact_export::{
    CompactExport, ExportInput, ExportQuery, ExportSpec, InputSupport, TermSpec, evaluate_export,
    evaluate_export_with_refusal,
};
use antecedent::analysis::declared_law::reconcile_gaussian;
use antecedent::analysis::events::{
    Arrival, EventBelief, EventForecastRequest, EventHistory, EventHypothesis, EventObservation,
    EventSource, EventWindow, HawkesParameters, MarkPrototype, MarkedArrival, MarkedFitSpec,
    MarkedHistory, PreparedEventForecast, PreparedEventUpdate, PreparedExcitationOffspring,
    PreparedMarkedFit,
};
use antecedent::analysis::evidence_ledger::{ObservationId, SourceDeclaration, SourceKind};
use antecedent::analysis::inverse_query::{
    Comparison, GridScope, InverseConstraint, InverseQuery, SelectionRule,
};
use antecedent::analysis::inverse_sources::{
    self, InverseDemand, ObservationalScenarioQuery, OutcomeEvent, ScenarioCell, ScenarioCondition,
    TransportDeclaration, TransportedInputPolicy, TransportedResponse, TransportedRoute,
};
use antecedent::analysis::mnar_fixed_shift::PreparedMnarFixedShift;
use antecedent::analysis::nowcast::{
    ErrorCovarianceDeclaration, ReconciliationDeclaration, StructureRow,
};
use antecedent::analysis::recalc_receipt::{
    RecalcRequest, RecalcSession, UtilitySpec, execute_with_receipt,
};
use antecedent::analysis::repair;
use antecedent::{
    ActionSpec, AdaptiveInferenceSession, BetweenStudy, ChoiceInferenceSession, EstimatorId,
    EvidenceLedgerSession, ForwardEvaluation, IntervalEstimand, InverseQuery as OutcomeQuery,
    PoolingDeclaration, PoolingRequest, Study, StudySummary, SupportBasis, TargetDirection,
};
use antecedent_contract::adaptive_design::{
    AdaptiveDesignContract, AdaptiveDesignDeclaration, AssignmentFamily, BoundarySidedness,
    ChoiceDesignDeclaration, ChoiceLook, ChoiceRespondent, DelayMechanism, InterimAnalysis,
    MonitoringStrategy, OutcomeAvailability, OutcomeStructure, PolicyEpoch, ProcedureCell,
    RetainedChoiceSource, SpendingKind, StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::categorical_candidate_contract::{
    CREDIBLE_LEVEL, LEVEL_PRECISION, MIN_LEVEL_ROWS, NUISANCE_PRECISION, VARIANCE_SCALE,
    VARIANCE_SHAPE,
};
use antecedent_core::mnar_fixed_shift::{FixedShiftSource, SamplingPremise, SourceRow};
use antecedent_core::sampling_design::SamplingDesign;
use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CancellationToken, CausalQuery, CausalRng, ExecutionContext,
    SemanticDigest, SupportStatus, VariableId,
};
use antecedent_design::DecisionFunctional;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_estimate::AipwAte;
use antecedent_estimate::temporal_dependent_interval::{
    DependentIntervalConfig, IntervalMethod, SequenceHistory, UnitHistories,
};
use antecedent_graph::{Admg, Dag, DenseNodeId};
use antecedent_identify::{DerivationTrace, IdentificationPerformanceRecord, IdentificationResult};
use antecedent_io::adaptive_inference_result_artifact::{
    AdaptiveInferenceResultArtifact, AdaptiveResultSpec, compute_adaptive_result,
};
use antecedent_io::categorical_treatment_artifact::{
    CategoricalPosteriorDeclaration, CategoricalSpecWire, CategoricalTreatmentRequest,
    CovarianceKindWire, LevelScaleWire,
};
use antecedent_io::choice_inference_result_artifact::{
    ChoiceInferenceResultArtifact, ChoiceResultSpec, compute_choice_result,
};
use antecedent_io::temporal_initial_state_artifact::TemporalInitialStateConsumeLimits;
use antecedent_io::temporal_refresh_artifact::TemporalRefreshArtifactWire;
use antecedent_io_core::adaptive_monitoring_contract_artifact::contract_boundaries;
use antecedent_io_core::analysis_result_artifact::decode_analysis_result_artifact;
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::migrate::read_and_migrate;
use antecedent_io_core::quantity_wire::{DistributionMeaningWire, ScientificQuantityWire};
use antecedent_stats::result_law::{GaussianLaw, NormalityBasis, ResultLaw};
use antecedent_validate::attrition_bounds::randomized_attrition_bounds;
use antecedent_validate::omitted_variable_bias::{LinearAdjustmentSummary, ovb_contour};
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

    /// A modest finite value, occasionally replaced by a wild one.
    fn value(&mut self) -> f64 {
        if self.byte().is_multiple_of(16) {
            self.wild()
        } else {
            f64::from(self.byte()) / 32.0 - 4.0
        }
    }

    fn count(&mut self, max: usize) -> usize {
        usize::from(self.byte()) % (max + 1)
    }

    fn flag(&mut self) -> bool {
        self.byte() & 1 == 1
    }

    fn small(&mut self, modulus: u8) -> u32 {
        u32::from(self.byte() % modulus.max(1))
    }
}

fn ctx() -> ExecutionContext {
    ExecutionContext::production_default(0)
}

// ---------------------------------------------------------------------------------------------
// adaptive inference
// ---------------------------------------------------------------------------------------------

fn adaptive_declaration(r: &mut Reader, thompson: bool) -> AdaptiveDesignDeclaration {
    let cell = if thompson {
        ProcedureCell {
            assignment: AssignmentFamily::ThompsonBetaBernoulli,
            outcome: OutcomeStructure::SingleOutcome,
            monitoring: MonitoringStrategy::FixedInterimLooks,
            stopping: StoppingRuleKind::Efficacy,
        }
    } else {
        ProcedureCell {
            assignment: AssignmentFamily::FixedRandomization,
            outcome: OutcomeStructure::SingleOutcome,
            monitoring: MonitoringStrategy::GroupSequential,
            stopping: StoppingRuleKind::Efficacy,
        }
    };
    let assigned_arm: Vec<u32> = (0..12u32).map(|unit| unit % 2).collect();
    let outcomes: Vec<Vec<f64>> = (0..12)
        .map(|_| {
            let raw = r.byte();
            vec![if thompson { f64::from(raw & 1) } else { f64::from(raw % 5) * 0.5 }]
        })
        .collect();
    let stopping_rule = if thompson {
        StoppingRuleDeclaration {
            kind: StoppingRuleKind::Efficacy,
            spec: StoppingSpec::PosteriorProbabilityBest { threshold: 0.5 + 0.49 * r.unit() },
            ended_by_rule: true,
        }
    } else {
        StoppingRuleDeclaration {
            kind: StoppingRuleKind::Efficacy,
            spec: StoppingSpec::AlphaSpending {
                spending: if r.flag() {
                    SpendingKind::OBrienFlemingType
                } else {
                    SpendingKind::PocockType
                },
                total_alpha: 0.001 + 0.2 * r.unit(),
                sidedness: if r.flag() {
                    BoundarySidedness::TwoSidedSymmetric
                } else {
                    BoundarySidedness::OneSidedUpper
                },
            },
            ended_by_rule: false,
        }
    };
    AdaptiveDesignDeclaration {
        label: "fuzz_trial".to_owned(),
        cell,
        arm_labels: vec!["control".to_owned(), "treatment".to_owned()],
        assigned_arm: assigned_arm.clone(),
        policy_history: Some(vec![PolicyEpoch {
            first_unit: 0,
            policy_identity: SemanticDigest::from_bytes([7; 32]),
        }]),
        assignment_probabilities: Some(vec![vec![0.5, 0.5]; 12]),
        exposure: Some(assigned_arm),
        availability: Some(OutcomeAvailability {
            available_at_look: (0..12u32).map(|unit| Some(u32::from(unit >= 6))).collect(),
            delay: DelayMechanism::Immediate,
        }),
        outcomes,
        interim_analyses: Some(vec![
            InterimAnalysis { units_enrolled: 6, information_fraction: 0.1 + 0.8 * r.unit() },
            InterimAnalysis { units_enrolled: 12, information_fraction: 1.0 },
        ]),
        stopping_rule: Some(stopping_rule),
        probability_floor: 0.01 + 0.2 * r.unit(),
    }
}

fn adaptive_spec(r: &mut Reader) -> AdaptiveResultSpec {
    let look = r.small(3);
    match r.byte() % 3 {
        0 => AdaptiveResultSpec::BayesianPosterior {
            look,
            prior_alpha: if r.flag() { r.wild() } else { 1.0 + 3.0 * r.unit() },
            prior_beta: if r.flag() { r.wild() } else { 1.0 + 3.0 * r.unit() },
        },
        1 => AdaptiveResultSpec::ConfidenceSequence {
            look,
            alpha: if r.flag() { r.wild() } else { 0.01 + 0.3 * r.unit() },
            tuning_samples: f64::from(r.byte()) + 1.0,
            contrast: if r.flag() { Some((r.small(2), r.small(2))) } else { None },
        },
        _ => AdaptiveResultSpec::GroupSequential {
            look,
            control_arm: r.small(2),
            treatment_arm: r.small(2),
        },
    }
}

fn adaptive_entries(r: &mut Reader) {
    let ctx = ctx();
    let thompson = r.flag();
    let declaration = adaptive_declaration(r, thompson);
    let spec = adaptive_spec(r);
    let Ok(session) = AdaptiveInferenceSession::prepare(declaration) else {
        return;
    };
    let _ = AdaptiveInferenceSession::analyse(&session, &spec, &ctx);
    let _ = AdaptiveInferenceSession::export_result(&session, &spec, "fuzz", &ctx);
    let contract = AdaptiveInferenceSession::contract(&session);
    let _ = compute_adaptive_result(contract, &spec, &ctx);
    invariants::checked(AdaptiveInferenceResultArtifact::measure_live_interval(
        contract, &spec, "fuzz", &ctx,
    ));
}

// ---------------------------------------------------------------------------------------------
// choice inference
// ---------------------------------------------------------------------------------------------

fn choice_declaration(r: &mut Reader, repeated: bool, looks: bool) -> ChoiceDesignDeclaration {
    let labels = || ["a", "b", "c"].map(String::from).to_vec();
    let cell = ProcedureCell {
        assignment: AssignmentFamily::FixedRandomization,
        outcome: if repeated {
            OutcomeStructure::RepeatedChoice
        } else {
            OutcomeStructure::CategoricalChoice
        },
        monitoring: if looks {
            MonitoringStrategy::FixedInterimLooks
        } else {
            MonitoringStrategy::FinalAnalysisOnly
        },
        stopping: if looks {
            StoppingRuleKind::DecisionTheoretic
        } else {
            StoppingRuleKind::NoStopping
        },
    };
    let rule = if looks {
        StoppingRuleDeclaration {
            kind: StoppingRuleKind::DecisionTheoretic,
            spec: StoppingSpec::PosteriorExpectedLoss { loss_threshold: 0.05 + 0.5 * r.unit() },
            ended_by_rule: false,
        }
    } else {
        StoppingRuleDeclaration {
            kind: StoppingRuleKind::NoStopping,
            spec: StoppingSpec::NoStopping,
            ended_by_rule: false,
        }
    };
    let respondents: Vec<ChoiceRespondent> = (0..4)
        .map(|i| {
            let counts = if repeated {
                let first = u32::from(r.byte() % 4);
                let second = u32::from(r.byte()) % (4 - first);
                vec![first, second, 3 - first - second]
            } else {
                let mut counts = vec![0, 0, 0];
                counts[usize::from(r.byte() % 3)] = 1;
                counts
            };
            ChoiceRespondent { id: format!("r{i}"), counts }
        })
        .collect();
    let retained_sources = if repeated {
        Vec::new()
    } else {
        vec![RetainedChoiceSource {
            label: "wave0".into(),
            option_labels: labels(),
            meaning: "chosen in the pricing task".into(),
            population: "customers".into(),
            counts: vec![10.0, 5.0, 5.0],
            observation_ids: (0..20).map(|i| format!("old{i}#0")).collect(),
            discount: r.unit(),
            transfer_rationale: None,
            posterior_proof: None,
        }]
    };
    ChoiceDesignDeclaration {
        label: "pricing".into(),
        cell,
        option_labels: labels(),
        meaning: "chosen in the pricing task".into(),
        population: "customers".into(),
        respondents,
        initial_prior: vec![1.0; 3],
        retained_sources,
        looks: Some(if looks {
            vec![ChoiceLook { respondents: 2 }, ChoiceLook { respondents: 4 }]
        } else {
            vec![ChoiceLook { respondents: 4 }]
        }),
        stopping_rule: Some(rule),
    }
}

fn choice_spec(r: &mut Reader) -> ChoiceResultSpec {
    let look = r.small(3);
    let scale = 0.5 + 2.0 * r.unit();
    let shapes = vec![scale; 3];
    let mean = 1.0 + 2.0 * r.unit();
    let sd = if r.flag() { r.wild() } else { 0.1 + r.unit() };
    match r.byte() % 4 {
        0 => ChoiceResultSpec::Posterior { look },
        1 => ChoiceResultSpec::Stopping { look },
        2 => ChoiceResultSpec::Hierarchical {
            look,
            shapes,
            log_concentration_mean: mean,
            log_concentration_sd: sd,
        },
        _ => ChoiceResultSpec::HierarchicalStopping {
            look,
            shapes,
            log_concentration_mean: mean,
            log_concentration_sd: sd,
        },
    }
}

fn choice_entries(r: &mut Reader) {
    let ctx = ctx();
    let repeated = r.flag();
    let looks = r.flag();
    let declaration = choice_declaration(r, repeated, looks);
    let spec = choice_spec(r);
    let Ok(session) = ChoiceInferenceSession::prepare(declaration) else {
        return;
    };
    let _ = ChoiceInferenceSession::analyse(&session, &spec, &ctx);
    let _ = ChoiceInferenceSession::export_result(&session, &spec, "fuzz", &ctx);
    let contract = ChoiceInferenceSession::contract(&session);
    let _ = compute_choice_result(contract, &spec, &ctx);
    invariants::checked(ChoiceInferenceResultArtifact::measure_live_interval(
        contract, &spec, "fuzz", &ctx,
    ));
}

fn choice_ranking_entries(r: &mut Reader) {
    let ctx = ctx();
    let options = 2 + r.count(1);
    let alpha: Vec<f64> = (0..options)
        .map(|_| if r.byte().is_multiple_of(8) { r.wild() } else { 0.1 + 5.0 * r.unit() })
        .collect();
    let values: Vec<f64> = (0..options).map(|_| r.value()).collect();
    let candidates: Vec<StudyCandidate> = (0..1 + r.count(1))
        .map(|i| StudyCandidate {
            label: format!("study{i}"),
            observations: r.small(7),
            cost: if r.byte().is_multiple_of(8) { r.wild() } else { r.unit() },
        })
        .collect();
    let seed = u64::from(r.byte());
    invariants::checked(choice_ranking::rank_studies(&alpha, &values, &candidates, seed));
    invariants::checked(choice_ranking::rank_studies_with_context(
        &alpha,
        &values,
        &candidates,
        seed,
        &ctx,
    ));
}

// ---------------------------------------------------------------------------------------------
// compact export
// ---------------------------------------------------------------------------------------------

fn quantity_wire(id: &str, role: &str, units: &str) -> ScientificQuantityWire {
    ScientificQuantityWire {
        version: 1,
        variable_id: id.into(),
        variable_name: id.into(),
        role: role.into(),
        units: units.into(),
        population_id: "target".into(),
        regime_id: "observed".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn compact_export_entries(r: &mut Reader) {
    let ctx = ctx();
    let (first, second) = (r.unit() * 0.1, r.unit() * 0.1);
    let cross = (r.unit() - 0.5) * (first * second).sqrt();
    let spec = ExportSpec {
        response: quantity_wire("y", "outcome", "mmHg"),
        inputs: vec![ExportInput {
            quantity: quantity_wire("z", "covariate", "1"),
            support: InputSupport::Range { lo: -1.0, hi: 1.0 },
        }],
        terms: vec![TermSpec::Intercept, TermSpec::Linear { quantity: "z".into() }],
        coefficients: vec![r.value(), r.value()],
        covariance: vec![first, cross, cross, second],
        mask: vec![],
    };
    let Ok(export) = CompactExport::build(spec) else {
        return;
    };
    let at = if r.flag() { r.wild() } else { r.unit() * 2.0 - 1.0 };
    let query = ExportQuery::new().with_number("z", at);
    invariants::checked(evaluate_export(&export, &query, Some(&ctx)));
    invariants::checked(evaluate_export_with_refusal(&export, &query, None));
}

// ---------------------------------------------------------------------------------------------
// event-process handles
// ---------------------------------------------------------------------------------------------

/// A one-type history over `[0, end)` with strictly increasing arrivals.
fn event_history(r: &mut Reader) -> EventHistory {
    let end = 1.0 + 3.0 * r.unit();
    let n = r.count(6);
    let step = end / (n as f64 + 1.0);
    let events: Vec<Arrival> = (0..n)
        .map(|i| Arrival { time: (i as f64 + 0.05 + 0.9 * r.unit()) * step, kind: 0 })
        .collect();
    EventHistory {
        catalog: vec!["mention".into()],
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "news".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end },
        left: vec![],
        events,
        gaps: vec![],
    }
}

fn hawkes_parameters(r: &mut Reader) -> HawkesParameters {
    HawkesParameters {
        baseline: vec![0.05 + 2.0 * r.unit()],
        branching: vec![0.9 * r.unit()],
        decay: vec![0.2 + 3.0 * r.unit()],
    }
}

fn event_forecast(r: &mut Reader) {
    let ctx = ctx();
    let history = event_history(r);
    let start = history.window.end;
    let request = EventForecastRequest {
        forecast: EventWindow { start, end: start + 0.5 + 2.0 * r.unit() },
        history,
        source: EventSource::Declared { parameters: hawkes_parameters(r) },
        paths: 64,
        max_events: 64,
        seed: u64::from(r.byte()),
    };
    let Ok(prepared) = Study::prepare_event_forecast(request, None, &ctx) else {
        return;
    };
    let _ = PreparedEventForecast::count_coverage_candidate(&prepared, 0, &ctx);
    invariants::checked(PreparedEventForecast::count_interval(&prepared, r.count(1), &ctx));
    let identity = PreparedEventForecast::program_identity(&prepared);
    let _ = PreparedEventForecast::replay(&prepared, identity, &ctx);
    let _ = PreparedEventForecast::execute(&prepared, &ctx);
}

fn event_update(r: &mut Reader) {
    let ctx = ctx();
    let history = event_history(r);
    let source = history.source.clone();
    let start = history.window.end;
    let observed_end = start + 0.5 + r.unit();
    let n = r.count(4);
    let step = (observed_end - start) / (n as f64 + 1.0);
    let events: Vec<Arrival> = (0..n)
        .map(|i| Arrival { time: start + (i as f64 + 0.05 + 0.9 * r.unit()) * step, kind: 0 })
        .collect();
    let prior = EventBelief {
        history,
        hypotheses: vec![
            EventHypothesis { weight: 0.25, parameters: hawkes_parameters(r) },
            EventHypothesis { weight: 0.75, parameters: hawkes_parameters(r) },
        ],
    };
    let observation =
        EventObservation { window: EventWindow { start, end: observed_end }, source, events };
    let forecast = EventWindow { start: observed_end, end: observed_end + 0.5 + r.unit() };
    let seed = u64::from(r.byte());
    let Ok(prepared) =
        Study::prepare_event_update(prior, observation, forecast, 16, 64, seed, &ctx)
    else {
        return;
    };
    let _ = PreparedEventUpdate::execute(&prepared, &ctx);
    let _ = PreparedEventUpdate::execute_with_belief(&prepared, &ctx);
}

fn event_offspring(r: &mut Reader) {
    let ctx = ctx();
    let parameters = hawkes_parameters(r);
    let horizon = if r.byte().is_multiple_of(8) { r.wild() } else { 0.1 + 5.0 * r.unit() };
    let source = r.count(1);
    if let Ok(prepared) = Study::prepare_excitation_offspring(parameters, source, horizon, &ctx) {
        let _ = PreparedExcitationOffspring::execute(&prepared, &ctx);
    }
}

fn marked_fit(r: &mut Reader) {
    let ctx = ctx();
    let end = 1.0 + 3.0 * r.unit();
    let n = r.count(6);
    let step = end / (n as f64 + 1.0);
    let events: Vec<MarkedArrival> = (0..n)
        .map(|i| MarkedArrival { time: (i as f64 + 0.05 + 0.9 * r.unit()) * step, prototype: 0 })
        .collect();
    let history = MarkedHistory {
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "news".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end },
        left: vec![],
        events,
        prototypes: vec![MarkPrototype { source: vec![1.0], target: vec![1.0], mass: 1.0 }],
    };
    let spec = MarkedFitSpec {
        decay: vec![0.2 + 3.0 * r.unit()],
        reproduction_cap: 0.05 + 0.9 * r.unit(),
        iterations: 1 + r.count(40),
    };
    if let Ok(prepared) = Study::prepare_marked_fit(history, spec, &ctx) {
        let _ = PreparedMarkedFit::execute(&prepared, &ctx);
    }
}

// ---------------------------------------------------------------------------------------------
// evidence ledger and temporal interval
// ---------------------------------------------------------------------------------------------

fn ledger_pooled(r: &mut Reader) {
    let ctx = ctx();
    let mut session = EvidenceLedgerSession::default();
    let studies = 2 + r.count(2);
    let mut summaries = Vec::new();
    for study in 0..studies {
        let rows: Vec<ObservationId> = (0..4u64)
            .map(|i| {
                let key = (((study as u64) << 32) | i).to_le_bytes();
                ObservationId::from_key("study", &key)
            })
            .collect();
        let declaration =
            SourceDeclaration::new(format!("study_{study}"), SourceKind::ObservationSet)
                .with_observations(rows);
        let Ok(source) = session.add_source(declaration) else {
            return;
        };
        summaries.push(StudySummary {
            source,
            estimate: r.unit() * 2.0 - 1.0,
            variance: 0.01 + r.unit(),
        });
    }
    let request = PoolingRequest { label: "pooled".to_owned(), summaries, replaces: None };
    let outcome = match r.byte() % 3 {
        0 => session.pool_summaries(request, PoolingDeclaration::Independent, &ctx),
        1 => session.random_effects(request, BetweenStudy::DerSimonianLaird, &ctx),
        _ => session.pool_gaussian_studies(request, &ctx),
    };
    let Ok(outcome) = outcome else {
        return;
    };
    let _ = EvidenceLedgerSession::pooled_interval_candidate(&session, outcome.result);
}

fn temporal_interval_candidate(r: &mut Reader) {
    let ctx = ctx();
    let mut units = Vec::new();
    for unit in 0..r.count(6) {
        let mut histories = Vec::new();
        for time_id in 0..1 + r.count(3) {
            histories.push(SequenceHistory::two_step(
                time_id as u64,
                r.small(3),
                r.small(2),
                r.small(3),
                r.small(2),
                r.unit(),
            ));
        }
        units.push(UnitHistories { unit_id: unit as u64, histories });
    }
    let config = DependentIntervalConfig {
        replicates: 20 + r.count(20),
        seed: u64::from(r.byte()),
        level: 0.5 + 0.49 * r.unit(),
        method: IntervalMethod::Studentized,
        min_units: r.count(4),
        max_failed_fraction: r.unit(),
    };
    let sequence = [r.small(2), r.small(2)];
    let estimand = if r.flag() {
        IntervalEstimand::Observed
    } else {
        IntervalEstimand::FixedState(r.small(3))
    };
    let _ = antecedent::analysis::temporal_dependent_interval_candidate(
        "snapshot",
        Some(units),
        sequence,
        estimand,
        &config,
        &ctx,
    );
}

// ---------------------------------------------------------------------------------------------
// artifact formats
// ---------------------------------------------------------------------------------------------

fn temporal_refresh_decode(bytes: &[u8]) {
    let limits = TemporalInitialStateConsumeLimits::default();
    assert_eq!(
        TemporalRefreshArtifactWire::decode(bytes).is_ok(),
        TemporalRefreshArtifactWire::decode(bytes).is_ok()
    );
    let _ = TemporalRefreshArtifactWire::consume(bytes, &limits);
}

fn analysis_result_decode(bytes: &[u8]) {
    assert_eq!(
        decode_analysis_result_artifact(bytes).is_ok(),
        decode_analysis_result_artifact(bytes).is_ok()
    );
    let _ = read_and_migrate(bytes);
}

// ---------------------------------------------------------------------------------------------
// candidates
// ---------------------------------------------------------------------------------------------

fn categorical_candidate(r: &mut Reader) {
    let ctx = ctx();
    let level_count = 2 + r.count(1);
    let declared: Vec<String> = (0..level_count).map(|l| format!("level-{l}")).collect();
    let mut levels = Vec::new();
    let mut outcome = Vec::new();
    for label in &declared {
        for _ in 0..MIN_LEVEL_ROWS + r.count(4) {
            levels.push(label.clone());
            outcome.push(if r.byte().is_multiple_of(32) { r.wild() } else { r.unit() * 4.0 - 2.0 });
        }
    }
    let rows = outcome.len();
    let request = CategoricalPosteriorCandidateRequest {
        data: CategoricalTreatmentRequest {
            outcome,
            row_snapshot: "fuzz".into(),
            adjustment: vec![],
            levels,
            spec: CategoricalSpecWire {
                reference: declared[0].clone(),
                declared_levels: declared,
                scale: LevelScaleWire::Unordered,
                min_level_rows: u64::try_from(MIN_LEVEL_ROWS).unwrap_or(2),
                pairwise: vec![],
                monotonicity: None,
                covariance: CovarianceKindWire::ModelBased,
            },
        },
        posterior: CategoricalPosteriorDeclaration {
            level_precision: LEVEL_PRECISION,
            nuisance_precision: NUISANCE_PRECISION,
            variance_shape: VARIANCE_SHAPE,
            variance_scale: VARIANCE_SCALE,
            credible_level: CREDIBLE_LEVEL,
        },
        sampling: CategoricalSamplingPremise {
            design: SamplingDesign::IndependentSubjectTrajectories,
            subject_ids: (0..rows).map(|i| format!("subject-{i}")).collect(),
        },
    };
    let Ok(prepared) = categorical_posterior_candidate::prepare(request, &ctx) else {
        return;
    };
    invariants::checked(PreparedCategoricalPosteriorCandidate::interval(&prepared, &ctx));
    invariants::checked(PreparedCategoricalPosteriorCandidate::measured_interval(&prepared, &ctx));
}

fn mnar_interval(r: &mut Reader) {
    let ctx = ctx();
    let n = 8 + r.count(32);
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
    let Ok(source) = FixedShiftSource::new(
        "population".into(),
        0,
        1,
        SamplingPremise::IndependentRandomizedArms,
        shift,
        rows,
    ) else {
        return;
    };
    if let Ok(prepared) = Study::prepare_mnar_fixed_shift(source, &ctx) {
        invariants::checked(PreparedMnarFixedShift::measured_interval(&prepared, &ctx));
    }
}

fn adaptive_boundaries(r: &mut Reader) {
    let declaration = adaptive_declaration(r, false);
    if let Ok(contract) = AdaptiveDesignContract::new(declaration) {
        let _ = contract_boundaries(&contract);
    }
}

fn repair_obligations(r: &mut Reader) {
    let nodes = 3 + r.small(4);
    let mut dag = Dag::with_variables(nodes);
    for _ in 0..r.count(8) {
        let from = DenseNodeId::from_raw(r.small(nodes as u8));
        let to = DenseNodeId::from_raw(r.small(nodes as u8));
        let _ = dag.insert_directed(from, to);
    }
    let Ok(graph) = Admg::from_dag(&dag) else {
        return;
    };
    let treatment = r.small(nodes as u8);
    let outcome = (treatment + 1 + r.small(2)) % nodes;
    let failed = IdentificationResult::not_identified(
        CausalQuery::average_effect(AverageEffectQuery::binary_ate(
            VariableId::from_raw(treatment),
            VariableId::from_raw(outcome),
        )),
        DerivationTrace::default(),
        AssumptionSet::new(),
        IdentificationPerformanceRecord::default(),
    );
    let observed: Vec<VariableId> =
        (0..nodes).filter(|_| r.flag()).map(VariableId::from_raw).collect();
    let _ = repair::identification_failure_obligations(&failed, &graph, &observed, "pop", None);
}

/// Selecting the claim of a failed identification for any estimator: the identification lists no
/// estimand, so the selection is a typed refusal and publishes no claim.
fn select_claim_refusal(r: &mut Reader) {
    let treatment = r.small(4);
    let outcome = treatment + 1 + r.small(3);
    let failed = IdentificationResult::not_identified(
        CausalQuery::average_effect(AverageEffectQuery::binary_ate(
            VariableId::from_raw(treatment),
            VariableId::from_raw(outcome),
        )),
        DerivationTrace::default(),
        AssumptionSet::new(),
        IdentificationPerformanceRecord::default(),
    );
    let estimators = EstimatorId::ALL;
    let estimator = estimators[usize::from(r.byte()) % estimators.len()];
    let selected = antecedent::strategy_table::select_claim(failed, estimator);
    assert!(selected.is_err(), "a claim was selected from an identification with no estimand");
}

// ---------------------------------------------------------------------------------------------
// inverse queries
// ---------------------------------------------------------------------------------------------

fn inverse_outcome(r: &mut Reader) {
    let forward = ForwardEvaluation {
        outcome: "y".into(),
        population: "target".into(),
        claim_id: Some("claim-1".into()),
        program_id: None,
        data_snapshot_id: None,
        mean_response: !r.byte().is_multiple_of(8),
        point_identified: !r.byte().is_multiple_of(8),
        dimension: 1,
        points: vec![vec![0.0], vec![1.0], vec![2.0]],
        mean: vec![r.value(), r.value(), r.value()],
        support: vec![SupportStatus::Supported; 3],
        support_basis: SupportBasis::PerPoint,
        interval: None,
        assumptions: vec!["declared".into()],
    };
    let actions: Vec<ActionSpec> = ["low", "mid", "high"]
        .iter()
        .enumerate()
        .map(|(i, label)| ActionSpec {
            label: (*label).into(),
            point: vec![i as f64],
            cost: r.value(),
            constraints: vec![],
        })
        .collect();
    let query = OutcomeQuery::TargetMean {
        threshold: r.value(),
        direction: if r.flag() { TargetDirection::AtLeast } else { TargetDirection::AtMost },
    };
    let budget = if r.flag() { Some(r.value()) } else { None };
    let tolerance = f64::from(r.byte()) * 1e-3;
    let cancel = CancellationToken::new();
    let _ = antecedent::analysis::api::classify_inverse_outcome(
        &query, &forward, &actions, budget, tolerance, &cancel,
    );
}

/// The decision quantity the transported and functional entries share.
fn effect_quantity() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "effect".into(),
        variable_name: "effect".into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "clinic_b".into(),
        regime_id: "contrast:do(t=1)-do(t=0)".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

/// `treat` earns `4 x - 1.5`; `wait` earns `0 x`.
fn effect_contract() -> DecisionContract {
    let action = |id: &str, utility: UtilityExpr| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![effect_quantity()],
        utility,
    };
    DecisionContract {
        actions: vec![
            action(
                "treat",
                UtilityExpr::difference(
                    UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(4.0)),
                    UtilityExpr::Const(1.5),
                ),
            ),
            action("wait", UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.0))),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "clinic_b".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

/// A joint law over `columns`, `values.len() / columns.len()` draws, row-major.
fn joint_law(
    meaning: DistributionMeaningWire,
    columns: &[ScientificQuantity],
    values: &[f64],
) -> Option<DistributionArtifact> {
    let identity = DistributionIdentity::new(
        meaning,
        columns,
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
            shape: [values.len() / columns.len().max(1), columns.len()],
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

fn functional_value(r: &mut Reader) {
    let draws = 1 + r.count(8);
    let values: Vec<f64> = (0..draws).map(|_| r.value()).collect();
    let Some(law) =
        joint_law(DistributionMeaningWire::InterventionalPredictive, &[effect_quantity()], &values)
    else {
        return;
    };
    let functional = match r.byte() % 4 {
        0 => DecisionFunctional::Expectation,
        1 => DecisionFunctional::Variance,
        2 => DecisionFunctional::Quantile { p: r.unit() },
        _ => DecisionFunctional::ExpectedUtility,
    };
    let action = if r.flag() { "treat" } else { "wait" };
    let _ = antecedent::analysis::inverse_query::evaluate_functional(
        &effect_contract(),
        action,
        functional,
        &law,
    );
}

fn observational_inverse(r: &mut Reader) {
    let coordinate = |name: &str, role: QuantityRole| ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role,
        units: "category".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let outcome = coordinate("Y", QuantityRole::Outcome);
    let covariate = coordinate("X", QuantityRole::Covariate);
    let draws = 1 + r.count(8);
    let values: Vec<f64> = (0..2 * draws).map(|_| r.value()).collect();
    let Some(law) = joint_law(
        DistributionMeaningWire::PosteriorPredictive,
        &[outcome.clone(), covariate.clone()],
        &values,
    ) else {
        return;
    };
    let threshold = r.value();
    let query = ObservationalScenarioQuery {
        outcome,
        event: if r.flag() {
            OutcomeEvent::AtLeast(threshold)
        } else {
            OutcomeEvent::AtMost(threshold)
        },
        scenarios: vec![ScenarioCell {
            id: "scenario".into(),
            conditions: vec![ScenarioCondition {
                coordinate: covariate,
                lower: r.value(),
                upper: r.value(),
            }],
        }],
    };
    if let Ok(result) = inverse_sources::evaluate_observational(&query, &law) {
        let _ = inverse_sources::verify_observational(&result, &query, &law);
    }
}

fn transported_inverse(r: &mut Reader) {
    let declaration = TransportDeclaration {
        route: TransportedRoute::Declared,
        source_identity: "transport-1".into(),
        source_populations: vec!["trial".into()],
        target_population: "clinic_b".into(),
        transport_identities: vec!["diagram-1".into()],
        assumptions: vec!["selection acts on age only".into()],
        support: SupportStatus::Extrapolative,
        uncalibrated_standard_error: Some(0.3),
        provider_id: "transport-provider".into(),
        snapshot_id: "snapshot-1".into(),
        causal_contract_id: "contract-1".into(),
    };
    let Ok(response) =
        TransportedResponse::declared_point(vec![effect_quantity()], vec![r.value()], &declaration)
    else {
        return;
    };
    let Ok(source) =
        inverse_sources::transported_source(&response, TransportedInputPolicy::AcceptsTransported)
    else {
        return;
    };
    let query = InverseQuery {
        contract: effect_contract(),
        grid_order: vec!["treat".into(), "wait".into()],
        grid_scope: GridScope::FiniteEnumeration,
        constraints: vec![InverseConstraint::TargetMean {
            target: r.value(),
            comparison: Comparison::AtLeast,
        }],
        selection: SelectionRule::FirstInGridOrder,
        tolerance: f64::from(r.byte()) * 1e-6,
        max_evaluations: None,
    };
    let demand = InverseDemand { interval_region: r.flag() };
    let _ = inverse_sources::evaluate(&query, &source, demand);
    let _ = inverse_sources::seal(query.clone(), &source, demand);
    let _ = inverse_sources::seal_per_action(&query, &source, demand);
}

fn standalone_validation(r: &mut Reader<'_>) {
    let outcomes = [Some(r.unit()), (r.byte() % 2 == 0).then(|| r.unit()), Some(r.wild()), None];
    let assignment = [0, 0, 1, r.byte() % 3];
    if let Ok(bounds) = randomized_attrition_bounds(&assignment, &outcomes, [0.0, 1.0], None) {
        assert_eq!(bounds.arm_sizes.iter().sum::<usize>(), assignment.len());
        assert!(bounds.identified_set.lower <= bounds.identified_set.upper);
    }
    let summary = LinearAdjustmentSummary::new(r.wild(), 0.25, 16.0);
    if let Ok(summary) = summary {
        let treatment_grid = [0.0, r.unit()];
        let outcome_grid = [0.0, r.unit()];
        if let Ok(contour) = ovb_contour(&summary, &treatment_grid, &outcome_grid, 0.05) {
            assert_eq!(contour.points.len(), treatment_grid.len() * outcome_grid.len());
            for point in contour.points {
                assert!(point.lower <= point.adjusted_estimate);
                assert!(point.adjusted_estimate <= point.upper);
            }
        }
    }
}

fn sample_declared_law(r: &mut Reader<'_>) {
    let mean = r.wild();
    let variance = r.wild();
    let mut rng = CausalRng::from_seed(u64::from(r.byte()));
    let count = usize::from(r.byte() % 17);
    let ctx = ExecutionContext::production_default(0);
    if let Ok(gaussian) =
        GaussianLaw::new(vec![mean], &[variance], NormalityBasis::DeclaredModelLaw)
    {
        if let Ok(draws) = ResultLaw::sample(&ResultLaw::Gaussian(gaussian), count, &mut rng, &ctx)
        {
            assert_eq!(draws.len(), count);
            assert_eq!(draws.dimension(), 1);
            assert!(draws.values().iter().all(|draw| draw.is_finite()));
        }
    }
}

fn recalculate_effect(r: &mut Reader<'_>) {
    let rows = 32 + usize::from(r.byte() % 96);
    let effect = r.unit();
    let treatment: Vec<_> = (0..rows).map(|row| f64::from(row % 2 == 0)).collect();
    let covariate: Vec<_> = (0..rows).map(|row| (row % 13) as f64 / 12.0).collect();
    let outcome = treatment.iter().zip(&covariate).map(|(t, z)| effect * t + z).collect();
    let request = RecalcRequest {
        columns: vec![("t".into(), treatment), ("y".into(), outcome), ("z".into(), covariate)]
            .into(),
        edges: vec![(2, 0), (2, 1), (0, 1)],
        treatment: 0,
        outcome: 1,
        estimator: AipwAte::new().with_bootstrap_replicates(0),
        target: None,
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: r.wild() },
    };
    let ctx = ExecutionContext::production_default(u64::from(r.byte()));
    let mut session = RecalcSession::new();
    if r.byte() % 2 == 0 {
        ctx.cancellation.cancel();
    }
    if let Ok(result) = execute_with_receipt(&mut session, &request, &ctx) {
        assert!(session.is_live());
        let reused =
            execute_with_receipt(&mut session, &request, &ctx).expect("repeat the request");
        assert_eq!(result.law.ate.to_bits(), reused.law.ate.to_bits());
        assert_eq!(reused.receipt.totals().fold_fits, 0);
    } else {
        assert!(!session.is_live());
    }
}

fn reconcile_declared_law(r: &mut Reader<'_>) {
    let quantities: Vec<_> = ["total", "a", "b"]
        .into_iter()
        .map(|name| {
            ScientificQuantityWire::from(&ScientificQuantity {
                variable_id: name.into(),
                variable_name: name.into(),
                role: QuantityRole::Outcome,
                units: "units".into(),
                population_id: "population".into(),
                regime_id: "observational".into(),
                horizon: 0,
                functional_id: "outcome".into(),
                conditioning: Vec::new(),
                transform_id: "identity".into(),
            })
        })
        .collect();
    let variance = r.wild();
    let wire = serde_json::json!({
        "quantities": quantities, "mean": [r.unit(), r.unit(), r.unit()],
        "covariance": [variance, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "reading": "observational", "subject": "outcome", "basis": "predictive",
    });
    let plan = ReconciliationDeclaration {
        bottom: vec!["a".into(), if r.byte() % 3 == 0 { "absent" } else { "b" }.into()],
        aggregates: vec![StructureRow::sum_of("total", &["a", "b"])],
        covariance: ErrorCovarianceDeclaration::Identity,
        draws: 8,
        seed: u64::from(r.byte()),
    };
    if let Ok(result) =
        reconcile_gaussian(&wire.to_string(), &plan, &ExecutionContext::production_default(0))
    {
        assert_eq!(result.draws().len(), plan.draws);
        for row in result.draws().values().chunks_exact(3) {
            assert!(
                (row[0] - (row[1] + row[2])).abs()
                    < 1e-8 * (1.0 + row[0].abs() + row[1].abs() + row[2].abs())
            );
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };
    let mut r = Reader(rest);
    match selector % 26 {
        0 => adaptive_entries(&mut r),
        1 => choice_entries(&mut r),
        2 => choice_ranking_entries(&mut r),
        3 => compact_export_entries(&mut r),
        4 => event_forecast(&mut r),
        5 => event_update(&mut r),
        6 => event_offspring(&mut r),
        7 => marked_fit(&mut r),
        8 => ledger_pooled(&mut r),
        9 => temporal_interval_candidate(&mut r),
        10 => temporal_refresh_decode(rest),
        11 => analysis_result_decode(rest),
        12 => categorical_candidate(&mut r),
        13 => mnar_interval(&mut r),
        14 => adaptive_boundaries(&mut r),
        15 => repair_obligations(&mut r),
        16 => inverse_outcome(&mut r),
        17 => functional_value(&mut r),
        18 => observational_inverse(&mut r),
        19 => transported_inverse(&mut r),
        20 => select_claim_refusal(&mut r),
        21 => standalone_validation(&mut r),
        22 => sample_declared_law(&mut r),
        23 => {
            let _ = antecedent::analysis::conformal_interval::consume_conformal_interval_artifact(
                rest,
                None,
                &ExecutionContext::production_default(0),
            );
        }
        24 => recalculate_effect(&mut r),
        _ => reconcile_declared_law(&mut r),
    }
});
