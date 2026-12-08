//! Compiled interval programs and measured-interval handles refuse what their documentation
//! rules out and admit the control that differs only in that value.
//!
//! Each handle is built by a `Study::compile_*` or `prepare` entry and then executed or
//! measured: a nominal level outside `(0, 1)`, a look the design never declared, a source with a
//! repeated subject, a padded or resealed source, an identity other than the retained one, an
//! expectation that names other premises, and a compact model replayed against other rows or
//! another learner are refused with a typed error; a meaning-changing edit of a request changes
//! the lowered program identity. Expected values are closed-form truths derived in the comments.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    reason = "small fixtures with exact counts; bits and constants are compared exactly; index loops mirror the cell-table laws"
)]

#[allow(unused, reason = "shared fixture generator, each binary uses a subset")]
#[path = "../../../crates/antecedent/tests/common/sparse_scm.rs"]
mod sparse_scm;

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::adaptive_inference::{
    AdaptiveDesignDeclaration, AdaptiveInferenceSession, AdaptiveRequest, AssignmentFamily,
    DelayMechanism, InterimAnalysis, MonitoringStrategy, OutcomeAvailability, OutcomeStructure,
    PolicyEpoch, ProcedureCell, StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec,
};
use antecedent::analysis::categorical_posterior_candidate::{
    CategoricalPosteriorCandidateRequest, CategoricalSamplingPremise,
    PreparedCategoricalPosteriorCandidate, consume_source, prepare,
};
use antecedent::analysis::choice_inference::{
    ChoiceDesignDeclaration, ChoiceInferenceSession, ChoiceLook, ChoiceRequest, ChoiceRespondent,
};
use antecedent::analysis::cohort_decision::{
    CATE_FUNCTIONAL_ID, ContrastDeclaration, NativeCohortFit, fit_cohort_effect,
};
use antecedent::analysis::compiled_adaptive_interval::CompiledAdaptiveInterval;
use antecedent::analysis::compiled_choice_interval::CompiledChoiceInterval;
use antecedent::analysis::compiled_count_fitted_interval::CompiledCountFittedInterval;
use antecedent::analysis::compiled_discovered_temporal_transport::{
    CompiledDiscoveredTemporalClassTransport, DiscoveredTemporalClassStage,
    DiscoveredTemporalClassTransportRequest,
};
use antecedent::analysis::compiled_discovered_transport::{
    CompiledDiscoveredClassTransport, DiscoveredClassStage, DiscoveredClassTransportRequest,
};
use antecedent::analysis::compiled_dose_grid_bias_aware::{
    CompiledDoseGridBiasAware, DoseGridBiasAwareRequest,
};
use antecedent::analysis::compiled_temporal_interval::TemporalDependentIntervalRequest;
use antecedent::analysis::composition::{
    self, BundleBuilder, BundleError, BundleStage, CompiledCompactModelRefit, export_bundle,
};
use antecedent::analysis::count_fitted_observation::{CountFittedNodeWire, CountFittedObservation};
use antecedent::analysis::dose_grid_functional::{
    ClaimSet, DoseDesign, DoseFunctional, DoseGridRequest,
};
use antecedent::analysis::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent::analysis::kernel_programs::sampled_recovery::CompiledMeasuredSampledObservationRecovery;
use antecedent::analysis::kernel_programs::split_effect::{
    CompiledParentSetEffect, CompiledSplitEffect,
};
use antecedent::analysis::mnar_fixed_shift::PreparedMnarFixedShift;
use antecedent::analysis::sample_split_effect::estimate_effect_on_split;
use antecedent::analysis::sample_split_parent_set_effect::{
    ParentSetOptions, estimate_parent_set_effect,
};
use antecedent::{
    EvidenceLedgerSession, IntervalEstimand, PoolingDeclaration, PoolingRequest, SourceRevision,
    StudyBuilder, StudySummary,
};
use antecedent_contract::adaptive_design as contract_design;
use antecedent_core::mnar_fixed_shift::{
    FixedShiftSource, SamplingPremise, SourceError, SourceRow,
};
use antecedent_core::{
    CausalRng, ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    SemanticDigest, TransportQuery, VariableId, categorical_candidate_contract as cat_contract,
    sampling_design::SamplingDesign,
};
use antecedent_data::TabularData;
use antecedent_discovery::selective::{CiTestSpec, StaticAlgorithm, StaticDiscoveryContract};
use antecedent_estimate::cohort_linear_effect::FIT_PROCEDURE_ID;
use antecedent_estimate::temporal_dependent_interval::{
    DependentIntervalConfig, SequenceHistory, UnitHistories,
};
use antecedent_estimate::temporal_initial_state::{
    InitialStateLaw, InitialStatePopulation, InitialStateSpec,
};
use antecedent_estimate::{
    ObservationPattern, ObservationRow, SampledObservationInput, SampledRecoveryConfig,
    derive_sampled_recovery, estimate_sampled_recovery,
};
use antecedent_graph::{Admg, DenseNodeId, NodeRef};
use antecedent_identify::{RecoveredEffectQuery, RecoveryLimits};
use antecedent_io::IoError;
use antecedent_io::categorical_treatment_artifact::{
    CategoricalPosteriorDeclaration, CategoricalSpecWire, CategoricalTreatmentRequest,
    CovarianceKindWire, LevelScaleWire,
};
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_io::sampled_recovery_artifact::{
    SampledRecoveryArtifactInput, SampledRecoveryArtifactWire, SampledRecoveryConsumeLimits,
    SampledRecoveryExpectation,
};
use antecedent_io::temporal_interval_artifact::{
    TemporalIntervalArtifactWire, TemporalIntervalConsumeLimits,
};
use antecedent_stats::adaptive_inference::{BetaPosterior, best_arm_probabilities};
use antecedent_stats::{
    CiBatchRequest, CiBatchResult, CiResult, CiWorkspace, ConditionalIndependenceTest,
    PreparedCiTest, StatsError,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn close(actual: f64, expected: f64, what: &str) {
    assert!((actual - expected).abs() <= 1e-9, "{what}: expected {expected}, got {actual}");
}

/// Run `body` on a thread with a large stack: the structure-class enumeration recurses.
fn on_large_stack(body: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(32 * 1024 * 1024)
        .spawn(body)
        .expect("spawn")
        .join()
        .expect("the body panicked");
}

// -- compact model refit --------------------------------------------------------------------------

fn wire(id: &str, role: &str, functional: &str, regime: &str) -> ScientificQuantityWire {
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

/// A native OLS/HC3 fit of `y = 2 + x + t (1 + 0.5 x) +- noise` on `pairs` design points, each
/// observed twice with opposite noise.
fn native_fit(pairs: usize) -> NativeCohortFit {
    let mut state = 29_u64;
    let mut uniform = move || {
        state =
            state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0
    };
    let (mut x, mut t, mut y) = (vec![], vec![], vec![]);
    for i in 0..pairs {
        let xi = 4.0 * uniform() - 2.0;
        let ti = f64::from(u8::from(i % 2 == 0));
        let mean = 2.0 + xi + ti * (1.0 + 0.5 * xi);
        let noise = uniform() - 0.5;
        for sign in [1.0, -1.0] {
            x.push(xi);
            t.push(ti);
            y.push(mean + sign * noise);
        }
    }
    let response =
        wire("y", "outcome", CATE_FUNCTIONAL_ID, &ContrastDeclaration::regime_of("t", 1.0, 0.0));
    fit_cohort_effect(
        &y,
        &t,
        &[x.as_slice()],
        &response,
        &[wire("x", "covariate", "mean", "observed")],
    )
    .expect("the native fit")
}

/// A compact model replays its original fitting procedure only against the retained identity,
/// the original ordered training rows and the native learner; a compiled refit handle carries the
/// same checks at compile time and stops on a refused resource or a cancelled execution.
#[test]
fn a_compiled_compact_refit_binds_identity_rows_and_learner_and_stops_on_limits() {
    let context = ctx();
    let fit = native_fit(30);
    let model = fit.export();
    let bytes = model.to_bytes("retained-native-model").expect("model bytes");
    let rows = fit.rows().clone();

    // The control replays to the original model.
    let plan: CompiledCompactModelRefit = Study::compile_compact_model_refit(
        &bytes,
        model.identity(),
        rows.clone(),
        FIT_PROCEDURE_ID,
        &context,
    )
    .expect("the control compiles");
    let run = plan.execute(&context).expect("the control replays");
    assert_eq!(run.fit.export().body(), model.body());
    assert_eq!(run.lowered_program_identity, plan.lowered().identity());
    let checked = composition::refit_compact_model(
        &bytes,
        model.identity(),
        rows.clone(),
        FIT_PROCEDURE_ID,
        &context,
    )
    .expect("the free function replays the control");
    assert_eq!(checked.export().body(), model.body());

    // An identity other than the retained one is refused whatever the other arguments are.
    assert!(matches!(
        composition::refit_compact_model(
            &bytes,
            &"0".repeat(64),
            rows.clone(),
            FIT_PROCEDURE_ID,
            &context
        ),
        Err(BundleError::Refused { stage: BundleStage::SwappedEvidence, .. })
    ));
    // The training rows in another order are not the original snapshot.
    let mut revised = rows.clone();
    revised.outcome.swap(0, 3);
    assert!(matches!(
        composition::refit_compact_model(
            &bytes,
            model.identity(),
            revised.clone(),
            FIT_PROCEDURE_ID,
            &context
        ),
        Err(BundleError::Refused { stage: BundleStage::GraphOrSnapshotMismatch, .. })
    ));
    assert!(matches!(
        Study::compile_compact_model_refit(
            &bytes,
            model.identity(),
            revised,
            FIT_PROCEDURE_ID,
            &context
        ),
        Err(BundleError::Refused { stage: BundleStage::GraphOrSnapshotMismatch, .. })
    ));
    // A feature column shorter than the outcome is not the original snapshot either.
    let mut misaligned = rows.clone();
    misaligned.features[0].pop();
    assert!(
        composition::refit_compact_model(
            &bytes,
            model.identity(),
            misaligned,
            FIT_PROCEDURE_ID,
            &context
        )
        .is_err(),
        "a misaligned feature column"
    );
    // Another learner than the native one is refused.
    assert!(matches!(
        composition::refit_compact_model(
            &bytes,
            model.identity(),
            rows,
            "another_learner",
            &context
        ),
        Err(BundleError::Refused { stage: BundleStage::ProviderRequestChanged, .. })
    ));

    // A memory limit no working set fits and a cancelled context stop the compiled replay.
    let limited = ExecutionContext::for_tests(5).with_memory_limit(Some(1));
    assert!(matches!(
        plan.execute(&limited),
        Err(BundleError::Refused { stage: BundleStage::ResourceRefused, .. })
    ));
    let cancelled = ExecutionContext::for_tests(5);
    cancelled.cancellation.cancel();
    assert!(matches!(
        plan.execute(&cancelled),
        Err(BundleError::Refused { stage: BundleStage::ExecutionCancelled, .. })
    ));
}

/// A bundled compact model is resolved by the retained identity of the bundle and the name of its
/// node: another bundle identity or a node the bundle does not hold is refused.
#[test]
fn a_bundled_compact_model_refit_needs_the_retained_bundle_identity_and_node() {
    let context = ctx();
    let fit = native_fit(30);
    let model = fit.export();
    let bytes = model.to_bytes("retained-native-model").expect("model bytes");
    let rows = fit.rows().clone();
    let mut builder = BundleBuilder::new();
    builder.add_detected_artifact(Some("native-model"), &bytes).expect("an embedded model");
    let bundle = builder.build().expect("a bundle");
    let bundle_bytes = export_bundle(&bundle, "native-model-bundle").expect("bundle bytes");

    let replayed = composition::refit_compact_bundle_model(
        &bundle_bytes,
        bundle.identity(),
        "native-model",
        rows.clone(),
        FIT_PROCEDURE_ID,
        &context,
    )
    .expect("the bundled control replays");
    assert_eq!(replayed.export().body(), model.body());
    assert!(
        composition::refit_compact_bundle_model(
            &bundle_bytes,
            &"0".repeat(64),
            "native-model",
            rows.clone(),
            FIT_PROCEDURE_ID,
            &context,
        )
        .is_err(),
        "a bundle identity other than the retained one"
    );
    assert!(
        composition::refit_compact_bundle_model(
            &bundle_bytes,
            bundle.identity(),
            "another-model",
            rows.clone(),
            FIT_PROCEDURE_ID,
            &context,
        )
        .is_err(),
        "a node the bundle does not hold"
    );
    assert!(
        composition::refit_compact_bundle_model(
            &bundle_bytes,
            bundle.identity(),
            "native-model",
            rows,
            "another_learner",
            &context,
        )
        .is_err(),
        "another learner"
    );
}

// -- adaptive interval ----------------------------------------------------------------------------

/// A Beta-Bernoulli Thompson trial with uniform priors and two looks.
fn thompson_trial(
    truth: [f64; 2],
    total: usize,
    sizes: &[usize],
    seed: u64,
) -> AdaptiveDesignDeclaration {
    let mut rng = CausalRng::from_seed(seed);
    let mut counts = [[0_u64; 2]; 2];
    let (mut arms, mut rows, mut outcomes) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..total {
        let posteriors = [0, 1]
            .map(|a| BetaPosterior::from_counts(1.0, 1.0, counts[a][0], counts[a][1]).unwrap());
        let best = best_arm_probabilities(&posteriors, &|| false).unwrap();
        let sum = best[0] + best[1];
        let e = [best[0] / sum, best[1] / sum];
        let arm = usize::from(rng.next_f64() >= e[0]);
        let success = rng.next_f64() < truth[arm];
        counts[arm][usize::from(!success)] += 1;
        arms.push(u32::try_from(arm).unwrap());
        rows.push(e.to_vec());
        outcomes.push(vec![f64::from(u8::from(success))]);
    }
    let looks = sizes
        .iter()
        .map(|&n| InterimAnalysis {
            units_enrolled: u32::try_from(n).unwrap(),
            information_fraction: n as f64 / total as f64,
        })
        .collect();
    let available_at_look = (0..total)
        .map(|unit| Some(u32::try_from(sizes.iter().position(|&n| unit < n).unwrap()).unwrap()))
        .collect();
    AdaptiveDesignDeclaration {
        label: "thompson".to_owned(),
        cell: ProcedureCell {
            assignment: AssignmentFamily::ThompsonBetaBernoulli,
            outcome: OutcomeStructure::SingleOutcome,
            monitoring: MonitoringStrategy::FixedInterimLooks,
            stopping: StoppingRuleKind::Efficacy,
        },
        arm_labels: vec!["control".to_owned(), "treatment".to_owned()],
        assigned_arm: arms.clone(),
        policy_history: Some(vec![PolicyEpoch {
            first_unit: 0,
            policy_identity: SemanticDigest::from_bytes([8; 32]),
        }]),
        assignment_probabilities: Some(rows),
        exposure: Some(arms),
        availability: Some(OutcomeAvailability {
            available_at_look,
            delay: DelayMechanism::Immediate,
        }),
        outcomes,
        interim_analyses: Some(looks),
        stopping_rule: Some(StoppingRuleDeclaration {
            kind: StoppingRuleKind::Efficacy,
            spec: StoppingSpec::PosteriorProbabilityBest { threshold: 0.95 },
            ended_by_rule: false,
        }),
        probability_floor: 1e-6,
    }
}

fn posterior(look: u32, prior_alpha: f64) -> AdaptiveRequest {
    AdaptiveRequest::BayesianPosterior { look, prior_alpha, prior_beta: 1.0 }
}

/// The posterior of the second arm's success probability is a Beta law whose parameters are the
/// prior plus the recounted successes and failures of that arm over every unit available at the
/// last look; a look the design never declared is refused, and a changed prior is another
/// program.
#[test]
fn a_compiled_adaptive_interval_refuses_an_undeclared_look_and_binds_its_prior() {
    let declaration = thompson_trial([0.3, 0.5], 100, &[50, 100], 5);
    let (mut successes, mut failures) = (0_u32, 0_u32);
    for (arm, outcome) in declaration.assigned_arm.iter().zip(&declaration.outcomes) {
        if *arm == 1 {
            if outcome[0] > 0.5 {
                successes += 1;
            } else {
                failures += 1;
            }
        }
    }
    // Beta(1 + s, 1 + f) has mean (1 + s) / (2 + s + f).
    let mean = f64::from(1 + successes) / f64::from(2 + successes + failures);
    let session =
        AdaptiveInferenceSession::prepare(declaration).expect("the declaration is complete");

    let plan: CompiledAdaptiveInterval<'_> =
        Study::compile_adaptive_interval(&session, posterior(1, 1.0), "thompson")
            .expect("the control compiles");
    let run = plan.execute(&ctx()).expect("the last look reports");
    let scalar = &run.measured.report().scalars[0];
    assert_eq!(scalar.name, "treatment_success_probability");
    close(scalar.point, mean, "posterior mean of the second arm");
    assert!(scalar.lower < scalar.point && scalar.point < scalar.upper);

    // Only two looks are declared: look 9 is outside the design.
    let outside = Study::compile_adaptive_interval(&session, posterior(9, 1.0), "outside")
        .map_err(|error| error.to_string())
        .and_then(|plan| plan.execute(&ctx()).map_err(|refusal| refusal.message));
    assert!(outside.is_err(), "an undeclared look was reported");

    // Meaning-changing edits of the request or of the sealing id are other programs.
    let identity = |request: AdaptiveRequest, id: &str| {
        Study::compile_adaptive_interval(&session, request, id)
            .expect("compiles")
            .lowered()
            .identity()
    };
    assert_eq!(identity(posterior(1, 1.0), "thompson"), identity(posterior(1, 1.0), "thompson"));
    assert_ne!(identity(posterior(1, 1.0), "thompson"), identity(posterior(1, 2.0), "thompson"));
    assert_ne!(identity(posterior(1, 1.0), "thompson"), identity(posterior(1, 1.0), "other-id"));
}

// -- choice interval ------------------------------------------------------------------------------

fn choice_session() -> ChoiceInferenceSession {
    let picks = [0, 0, 0, 0, 1, 2];
    let declaration = ChoiceDesignDeclaration {
        label: "pricing".into(),
        cell: contract_design::ProcedureCell {
            assignment: contract_design::AssignmentFamily::FixedRandomization,
            outcome: contract_design::OutcomeStructure::CategoricalChoice,
            monitoring: contract_design::MonitoringStrategy::FinalAnalysisOnly,
            stopping: contract_design::StoppingRuleKind::NoStopping,
        },
        option_labels: ["a", "b", "c"].map(String::from).to_vec(),
        meaning: "chosen in the pricing task".into(),
        population: "customers".into(),
        respondents: picks
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut counts = vec![0, 0, 0];
                counts[*p] = 1;
                ChoiceRespondent { id: format!("r{i}"), counts }
            })
            .collect(),
        initial_prior: vec![1.0; 3],
        retained_sources: vec![],
        looks: Some(vec![ChoiceLook { respondents: 6 }]),
        stopping_rule: Some(contract_design::StoppingRuleDeclaration {
            kind: contract_design::StoppingRuleKind::NoStopping,
            spec: contract_design::StoppingSpec::NoStopping,
            ended_by_rule: false,
        }),
    };
    ChoiceInferenceSession::prepare(declaration).expect("a complete study")
}

/// Four of six respondents choose the first of three options: with a uniform Dirichlet(1, 1, 1)
/// prior the posterior is Dirichlet(5, 2, 2) and the first share is Beta(5, 4), mean 5/9. A look
/// the study never declared is refused, and the sealing id and the request enter the program.
#[test]
fn a_compiled_choice_interval_refuses_an_undeclared_look_and_binds_its_request() {
    let session = choice_session();
    let plan: CompiledChoiceInterval<'_> =
        Study::compile_choice_interval(&session, ChoiceRequest::Posterior { look: 0 }, "c")
            .expect("the control compiles");
    let run = plan.execute(&ctx()).expect("the declared look reports");
    let scalar = &run.measured.report().scalars[0];
    close(scalar.point, 5.0 / 9.0, "mean of Beta(5, 4)");
    assert!(scalar.lower < 5.0 / 9.0 && 5.0 / 9.0 < scalar.upper);

    let outside =
        Study::compile_choice_interval(&session, ChoiceRequest::Posterior { look: 7 }, "outside")
            .map_err(|error| error.to_string())
            .and_then(|plan| plan.execute(&ctx()).map_err(|refusal| refusal.message));
    assert!(outside.is_err(), "an undeclared look was reported");

    let identity = |request: ChoiceRequest, id: &str| {
        Study::compile_choice_interval(&session, request, id)
            .expect("compiles")
            .lowered()
            .identity()
    };
    let base = identity(ChoiceRequest::Posterior { look: 0 }, "c");
    assert_eq!(base, identity(ChoiceRequest::Posterior { look: 0 }, "c"));
    assert_ne!(base, identity(ChoiceRequest::Posterior { look: 0 }, "d"));
    assert_ne!(base, identity(ChoiceRequest::Stopping { look: 0 }, "c"));
}

// -- count-fitted interval ------------------------------------------------------------------------

fn count_fitted_observation() -> CountFittedObservation {
    let node = CountFittedNodeWire {
        name: "Y".into(),
        levels: vec!["0".into(), "1".into()],
        parents: vec![],
        counts: Some(vec![0, 39]),
        declared_bits: None,
    };
    CountFittedObservation::new(vec![node], 39, "Y", "1", &[], Some(11))
        .expect("a fitted node")
        .with_draws(20_000)
        .expect("a supported draw count")
}

/// A single fitted node with `0` and `39` counts has the posterior Beta(40, 1) for `P(Y = 1)`,
/// whose mean is 40/41 at level 0.95; a nominal level outside `(0, 1)` is refused, so is a zero
/// draw count, and the level enters the lowered program.
#[test]
fn a_compiled_count_fitted_interval_refuses_levels_outside_the_unit_interval() {
    let observation = count_fitted_observation();
    let plan: CompiledCountFittedInterval =
        Study::compile_count_fitted_interval(observation.clone(), 0.95)
            .expect("the control compiles");
    let run = plan.execute(&ctx()).expect("the control reports");
    let scalar = &run.measured.report().scalars[0];
    close(scalar.point, 40.0 / 41.0, "mean of Beta(40, 1)");
    assert!((scalar.level - 0.95).abs() < 1e-12);

    for level in [0.0, 1.0, 1.5, -0.2, f64::NAN, f64::INFINITY] {
        let result = Study::compile_count_fitted_interval(observation.clone(), level)
            .map_err(|error| error.to_string())
            .and_then(|plan| plan.execute(&ctx()).map_err(|refusal| refusal.to_string()));
        assert!(result.is_err(), "level {level} was reported");
    }
    assert!(observation.clone().with_draws(0).is_err(), "no draws");

    let identity = |level: f64| {
        Study::compile_count_fitted_interval(observation.clone(), level)
            .expect("compiles")
            .lowered()
            .identity()
    };
    assert_eq!(identity(0.95), identity(0.95));
    assert_ne!(identity(0.95), identity(0.9));
}

// -- bias-aware dose grid -------------------------------------------------------------------------

const GRID: [f64; 4] = [0.6, 1.2, 1.8, 2.4];

/// `m(d) = 2 + d + d^2 / 2` on `[0, 3]` with alternating noise `+- 0.05`.
fn dose_rows() -> (Vec<f64>, Vec<f64>) {
    let dose: Vec<f64> = (0..601).map(|i| 3.0 * f64::from(i) / 600.0).collect();
    let outcome = dose
        .iter()
        .enumerate()
        .map(|(i, &d)| 2.0 + d + 0.5 * d * d + if i % 2 == 0 { 0.05 } else { -0.05 })
        .collect();
    (dose, outcome)
}

fn dose_request<'a>(
    dose: &'a [f64],
    outcome: &'a [f64],
    design: DoseDesign,
) -> DoseGridRequest<'a> {
    DoseGridRequest {
        dose,
        outcome,
        grid: &GRID,
        bandwidth: 0.4,
        bandwidth_range: (0.1, 1.0),
        minimum_local_ess: 10.0,
        functional: DoseFunctional::Level,
        claims: ClaimSet { pointwise_level: true, derivative: false, simultaneous_band: false },
        design,
    }
}

/// With a curvature bound of 6 the quadratic mean (second derivative 1) satisfies the declared
/// smoothness, so every bias-aware interval contains the true level `m(g)`; a negative
/// curvature bound and an observational design are refused.
#[test]
fn a_compiled_bias_aware_dose_grid_refuses_a_negative_bound_and_an_observational_design() {
    let (dose, outcome) = dose_rows();
    let row = dose_request(&dose, &outcome, DoseDesign::RandomizedDose);
    let plan: CompiledDoseGridBiasAware =
        Study::compile_dose_grid_bias_aware(DoseGridBiasAwareRequest::new(&row, 6.0, 300))
            .expect("the control compiles");
    let run = plan.execute(&ctx()).expect("the control is reported");
    assert_eq!(run.fit.intervals.len(), GRID.len());
    for (interval, grid) in run.fit.intervals.iter().zip(GRID) {
        let truth = 2.0 + grid + 0.5 * grid * grid;
        assert!(
            interval.lower <= truth && truth <= interval.upper,
            "[{}, {}] misses m({grid}) = {truth}",
            interval.lower,
            interval.upper
        );
    }

    let negative =
        Study::compile_dose_grid_bias_aware(DoseGridBiasAwareRequest::new(&row, -1.0, 300))
            .map_err(|error| error.to_string())
            .and_then(|plan| plan.execute(&ctx()).map(|_| ()).map_err(|error| error.to_string()));
    let message = negative.expect_err("a negative curvature bound was reported");
    assert!(message.contains("curvature bound"), "{message}");
    let observational = dose_request(&dose, &outcome, DoseDesign::Observational);
    let refused = Study::compile_dose_grid_bias_aware(DoseGridBiasAwareRequest::new(
        &observational,
        6.0,
        300,
    ))
    .map_err(|error| error.to_string())
    .and_then(|plan| plan.execute(&ctx()).map(|_| ()).map_err(|error| error.to_string()));
    assert!(refused.is_err(), "an observational design was reported");

    // The curvature bound is part of the program.
    let identity = |bound: f64| {
        Study::compile_dose_grid_bias_aware(DoseGridBiasAwareRequest::new(&row, bound, 300))
            .expect("compiles")
            .lowered()
            .identity()
    };
    assert_ne!(identity(6.0), identity(7.0));
}

// -- discovered class transport -------------------------------------------------------------------

/// A d-separation oracle of the chain `0 -> 1 -> 2`: only `0` and `2` given `1` are separated.
struct ChainOracle;

impl ConditionalIndependenceTest for ChainOracle {
    fn test_batch(
        &self,
        prepared: &PreparedCiTest,
        request: &CiBatchRequest<'_>,
        _workspace: &mut CiWorkspace,
        _ctx: &ExecutionContext,
    ) -> Result<CiBatchResult, StatsError> {
        prepared.ensure_compatible(request)?;
        let results = request
            .queries
            .iter()
            .map(|q| {
                let z = &request.z_flat[q.z_start..q.z_start + q.z_len];
                let ends = (q.x == 0 && q.y == 2) || (q.x == 2 && q.y == 0);
                let separated = ends && z.contains(&1);
                CiResult {
                    statistic: if separated { 0.0 } else { 1.0 },
                    p_value: if separated { 1.0 } else { 0.0 },
                    df: 0.0,
                    ci: None,
                }
            })
            .collect();
        Ok(CiBatchResult { results })
    }
}

fn noise_table(rows: usize) -> TabularData {
    let mut state = 1_u64;
    let mut uniform = move || {
        state =
            state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (f64::from(u32::try_from(state >> 40).unwrap()) + 0.5) / f64::from(1u32 << 24)
    };
    let columns: Vec<(String, Vec<f64>)> = (0..3)
        .map(|i| {
            let column = (0..rows)
                .map(|_| {
                    let (u, w) = (uniform(), uniform());
                    (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * w).cos()
                })
                .collect();
            (format!("v{i}"), column)
        })
        .collect();
    TabularData::from_f64_columns(columns.iter().map(|(n, c)| (n.as_str(), c.as_slice())))
        .expect("a table")
}

/// Master seed the chain contract freezes; the program runs under a context built from it.
const CHAIN_SEED: u64 = 4_417;

fn chain_ctx() -> ExecutionContext {
    ExecutionContext::for_tests(CHAIN_SEED)
}

fn chain_contract() -> StaticDiscoveryContract {
    let mut contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        (0..3).map(v).collect(),
        CiTestSpec::declared("dsep:chain3", Arc::new(ChainOracle)),
        CHAIN_SEED,
    );
    contract.fdr = None;
    contract
}

/// `E[v2 | do(v0)]` from an experiment on `v0`, trial to clinic.
fn chain_query() -> TransportQuery {
    TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: v(2),
            treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
        }),
        "trial",
        "clinic",
        [v(0)],
    )
}

fn chain_request(targets: Vec<VariableId>, bound: usize) -> DiscoveredClassTransportRequest {
    DiscoveredClassTransportRequest::new(
        chain_contract(),
        noise_table(60),
        targets,
        chain_query(),
        DiscoveredClassStage::Envelope,
    )
    .with_member_bound(bound)
}

/// The class of the chain is enumerated within a member bound: a bound of zero and a selection
/// target outside the searched structure are refused with a typed transport refusal, while the
/// control is reported; the bound and the targets enter the lowered program, the targets as a set.
#[test]
fn a_compiled_discovered_transport_refuses_a_zero_bound_and_a_target_outside_the_structure() {
    on_large_stack(|| {
        let run_of = |request: DiscoveredClassTransportRequest| {
            let plan: CompiledDiscoveredClassTransport =
                Study::compile_discovered_class_transport(request, &chain_ctx()).expect("compiles");
            plan.execute(&chain_ctx()).expect("the program runs")
        };
        assert!(run_of(chain_request(vec![v(1)], 64)).transport.is_ok(), "the control");
        assert!(
            run_of(chain_request(vec![v(1)], 0)).transport.is_err(),
            "a zero member bound was reported"
        );
        assert!(
            run_of(chain_request(vec![v(7)], 64)).transport.is_err(),
            "a target outside the structure was reported"
        );

        let identity = |request: DiscoveredClassTransportRequest| {
            Study::compile_discovered_class_transport(request, &chain_ctx())
                .expect("compiles")
                .lowered()
                .identity()
        };
        let base = identity(chain_request(vec![v(1), v(2)], 64));
        // Selection targets are a set: order and repetition do not change the program.
        assert_eq!(base, identity(chain_request(vec![v(2), v(1), v(2)], 64)));
        assert_ne!(base, identity(chain_request(vec![v(1)], 64)));
        assert_ne!(base, identity(chain_request(vec![v(1), v(2)], 63)));
    });
}

// -- compiled discovered temporal transport ------------------------------------------------------

fn class_transport_series(steps: usize) -> antecedent_data::TimeSeriesData {
    let mut state = 17_u64;
    let mut next = move || {
        state =
            state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    let columns: Vec<Vec<f64>> =
        (0..3).map(|_| (0..steps).map(|_| f64::from(u8::from(next() < 0.5))).collect()).collect();
    antecedent_data::TimeSeriesData::from_f64_columns(
        [
            ("v0", columns[0].as_slice()),
            ("v1", columns[1].as_slice()),
            ("v2", columns[2].as_slice()),
        ],
        1_000_000_000,
    )
    .expect("a series")
}

fn class_transport_request(
    targets: Vec<VariableId>,
    bound: usize,
    horizon_steps: u32,
) -> DiscoveredTemporalClassTransportRequest {
    DiscoveredTemporalClassTransportRequest::new(
        antecedent_discovery::selective::TemporalDiscoveryContract::new(
            antecedent_discovery::selective::TemporalAlgorithm::PcmciPlus,
            (0..3).map(v).collect(),
            antecedent_discovery::selective::CiTestSpec::named("parcorr"),
            CHAIN_SEED,
        ),
        class_transport_series(300),
        antecedent::analysis::discovered_transport_temporal::TemporalHorizon {
            horizon_steps,
            history: None,
        },
        targets,
        chain_query(),
        DiscoveredTemporalClassStage::Envelope,
    )
    .with_member_bound(bound)
}

/// A zero member bound and a selection target outside the searched structure are refused with a
/// typed transport refusal that keeps the discovery, while the control is reported; the bound, the
/// horizon and the targets (as a set) enter the lowered program.
#[test]
fn a_compiled_discovered_temporal_transport_refuses_a_zero_bound_and_a_target_outside_the_structure()
 {
    on_large_stack(|| {
        let run_of = |request: DiscoveredTemporalClassTransportRequest| {
            let plan: CompiledDiscoveredTemporalClassTransport =
                Study::compile_discovered_temporal_class_transport(request, &chain_ctx())
                    .expect("compiles");
            plan.execute(&chain_ctx()).expect("the program runs")
        };
        let refused = run_of(class_transport_request(vec![v(2)], 0, 1));
        assert!(refused.transport.is_err(), "a zero member bound was reported");
        assert!(refused.discovery_program_identity.is_some(), "the discovery is kept");
        assert!(
            run_of(class_transport_request(vec![v(7)], 64, 1)).transport.is_err(),
            "a target outside the structure was reported"
        );

        let identity = |request: DiscoveredTemporalClassTransportRequest| {
            Study::compile_discovered_temporal_class_transport(request, &chain_ctx())
                .expect("compiles")
                .lowered()
                .identity()
        };
        let base = identity(class_transport_request(vec![v(1), v(2)], 64, 1));
        assert_eq!(base, identity(class_transport_request(vec![v(2), v(1), v(2)], 64, 1)));
        assert_ne!(base, identity(class_transport_request(vec![v(1)], 64, 1)));
        assert_ne!(base, identity(class_transport_request(vec![v(1), v(2)], 63, 1)));
        assert_ne!(base, identity(class_transport_request(vec![v(1), v(2)], 64, 2)));
    });
}

// -- categorical posterior candidate --------------------------------------------------------------

fn categorical_request(counts: [usize; 3]) -> CategoricalPosteriorCandidateRequest {
    let declared: Vec<String> = ["a", "b", "c"].iter().map(|s| (*s).to_owned()).collect();
    let (mut levels, mut outcome) = (Vec::new(), Vec::new());
    let mut taken = [0_usize; 3];
    let mut row = 0_u32;
    while taken.iter().zip(&counts).any(|(t, c)| t < c) {
        for (index, (t, c)) in taken.iter_mut().zip(&counts).enumerate() {
            if *t < *c {
                levels.push(declared[index].clone());
                let base = [1.0, 2.5, 4.0][index];
                outcome.push(base + 0.3 * f64::from((row * 7) % 11) - 1.4);
                *t += 1;
                row += 1;
            }
        }
    }
    let rows = levels.len();
    CategoricalPosteriorCandidateRequest {
        data: CategoricalTreatmentRequest {
            outcome,
            row_snapshot: "interval-handles".into(),
            adjustment: vec![],
            levels,
            spec: CategoricalSpecWire {
                reference: declared[0].clone(),
                declared_levels: declared,
                scale: LevelScaleWire::Unordered,
                min_level_rows: 2,
                pairwise: vec![],
                monotonicity: None,
                covariance: CovarianceKindWire::ModelBased,
            },
        },
        posterior: CategoricalPosteriorDeclaration {
            level_precision: cat_contract::LEVEL_PRECISION,
            nuisance_precision: cat_contract::NUISANCE_PRECISION,
            variance_shape: cat_contract::VARIANCE_SHAPE,
            variance_scale: cat_contract::VARIANCE_SCALE,
            credible_level: cat_contract::CREDIBLE_LEVEL,
        },
        sampling: CategoricalSamplingPremise {
            design: SamplingDesign::IndependentSubjectTrajectories,
            subject_ids: (0..rows).map(|i| format!("subject-{i}")).collect(),
        },
    }
}

/// The candidate compiles only the declared independent-subject model: a repeated subject, a
/// level with one row and a dependent design are refused. Its interval is the measured interval
/// (documented as the same route), reports one contrast per non-reference level, and a source
/// edited by one byte is refused against the retained receipt.
#[test]
fn a_categorical_posterior_candidate_refuses_repeated_subjects_and_a_resealed_source() {
    let context = ctx();
    let candidate: PreparedCategoricalPosteriorCandidate =
        prepare(categorical_request([6, 5, 7]), &context).expect("the control compiles");
    let measured = candidate.measured_interval(&context).expect("the interval is reported");
    let interval = candidate.interval(&context).expect("the interval is reported");
    let scalars = &measured.report().scalars;
    // Three declared levels against the first: two contrasts.
    assert_eq!(scalars.len(), 2);
    assert_eq!(scalars[0].name, "b_minus_a");
    assert_eq!(scalars[1].name, "c_minus_a");
    for scalar in scalars {
        assert!(scalar.lower < scalar.point && scalar.point < scalar.upper, "{}", scalar.name);
        assert!((scalar.level - cat_contract::CREDIBLE_LEVEL).abs() < 1e-15);
    }
    // The level means are 1, 2.5 and 4 plus a common offset: the contrasts are positive.
    assert!(scalars[0].point > 0.0 && scalars[1].point > scalars[0].point);
    for (a, b) in scalars.iter().zip(&interval.report().scalars) {
        assert_eq!(a.point.to_bits(), b.point.to_bits());
        assert_eq!(a.lower.to_bits(), b.lower.to_bits());
        assert_eq!(a.upper.to_bits(), b.upper.to_bits());
    }

    let mut repeated = categorical_request([6, 5, 7]);
    repeated.sampling.subject_ids[1] = repeated.sampling.subject_ids[0].clone();
    assert!(prepare(repeated, &context).is_err(), "a repeated subject");
    assert!(prepare(categorical_request([1, 5, 7]), &context).is_err(), "a level with one row");
    let mut dependent = categorical_request([6, 5, 7]);
    dependent.sampling.design = SamplingDesign::DependentTimeSeries;
    assert!(prepare(dependent, &context).is_err(), "a dependent design");

    let source = candidate.export_source();
    let receipt = candidate.receipt();
    assert!(consume_source(&source, receipt, &context).is_ok(), "the retained source");
    let mut altered = source;
    altered[20] ^= 1;
    assert!(consume_source(&altered, receipt, &context).is_err(), "an edited source");
}

// -- MNAR fixed shift -----------------------------------------------------------------------------

/// Control arm then treated arm, outcomes `((7 i) mod 11) / 3` plus one for the treated arm.
fn mnar_rows(control: (usize, usize), treated: (usize, usize)) -> Vec<SourceRow> {
    let arm = |first: u64, is_treated: bool, (assigned, observed): (usize, usize)| {
        (0..assigned)
            .map(move |i| SourceRow {
                subject_id: first + i as u64,
                treated: is_treated,
                outcome: (i < observed).then(|| {
                    f64::from(u32::try_from((i * 7) % 11).unwrap()) / 3.0
                        + f64::from(u8::from(is_treated))
                }),
            })
            .collect::<Vec<_>>()
    };
    let mut rows = arm(0, false, control);
    rows.extend(arm(100_000, true, treated));
    rows
}

fn mnar_source(shift: f64, rows: Vec<SourceRow>) -> Result<FixedShiftSource, SourceError> {
    FixedShiftSource::new(
        "interval_handles".into(),
        0,
        1,
        SamplingPremise::IndependentRandomizedArms,
        shift,
        rows,
    )
}

/// Each arm contributes its observed mean, moved by `(1 - pi) shift` for the treated arm (`pi` the
/// observed share), with variance `shift^2 pi (1 - pi) / n + s^2 / n_obs`; the interval is the
/// normal one at 1.959964 standard errors. A repeated subject, an arm with one observed outcome
/// and a non-finite shift are refused at the source, and a cancelled context at preparation.
#[test]
fn a_prepared_mnar_fixed_shift_reports_the_reference_interval_and_refuses_bad_sources() {
    let context = ctx();
    let rows = mnar_rows((15, 8), (35, 18));
    let shift = 1.5;
    let source = mnar_source(shift, rows.clone()).expect("the control source");
    let prepared: PreparedMnarFixedShift =
        Study::prepare_mnar_fixed_shift(source, &context).expect("the control compiles");
    let measured = prepared.measured_interval(&context).expect("the interval is reported");
    let scalar = &measured.report().scalars[0];

    let arm = |treated: bool, shift: f64| {
        let assigned = rows.iter().filter(|r| r.treated == treated).count() as f64;
        let y: Vec<f64> =
            rows.iter().filter(|r| r.treated == treated).filter_map(|r| r.outcome).collect();
        let n_obs = y.len() as f64;
        let mean = y.iter().sum::<f64>() / n_obs;
        let var = y.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (n_obs - 1.0);
        let pi = n_obs / assigned;
        (mean + (1.0 - pi) * shift, shift * shift * pi * (1.0 - pi) / assigned + var / n_obs)
    };
    let (t, tv) = arm(true, shift);
    let (c, cv) = arm(false, 0.0);
    let (point, se) = (t - c, (tv + cv).sqrt());
    let z = 1.959_963_984_540_054;
    close(scalar.point, point, "point");
    close(scalar.lower, point - z * se, "lower");
    close(scalar.upper, point + z * se, "upper");

    let mut repeated = rows.clone();
    repeated[1].subject_id = repeated[0].subject_id;
    assert_eq!(mnar_source(shift, repeated).err(), Some(SourceError::DuplicateSubject));
    assert_eq!(
        mnar_source(shift, mnar_rows((15, 1), (35, 18))).err(),
        Some(SourceError::InsufficientObservations)
    );
    assert_eq!(mnar_source(f64::NAN, rows.clone()).err(), Some(SourceError::InvalidShift));
    let cancelled = ExecutionContext::for_tests(5);
    cancelled.cancellation.cancel();
    let source = mnar_source(shift, rows).expect("the control source");
    assert!(Study::prepare_mnar_fixed_shift(source, &cancelled).is_err(), "a cancelled context");
}

// -- evidence ledger pooled interval --------------------------------------------------------------

fn observations(range: std::ops::Range<u32>) -> Vec<ObservationId> {
    range.map(|i| ObservationId::from_key("cohort", &i.to_le_bytes())).collect()
}

fn study_source(label: &str, range: std::ops::Range<u32>) -> SourceDeclaration {
    SourceDeclaration::new(label, SourceKind::ObservationSet).with_observations(observations(range))
}

/// Five studies `i = 0..5` of 100 observations with estimate `0.5 + 0.01 (i - 2)` and variance
/// `0.01 + 0.002 i`, pooled with a fixed effect.
fn pooled_session() -> (
    EvidenceLedgerSession,
    antecedent::analysis::evidence_ledger::ResultId,
    Vec<SourceId>,
    Vec<StudySummary>,
) {
    let mut session = StudyBuilder::evidence_ledger();
    let sources: Vec<SourceId> = (0..5)
        .map(|i| {
            session.add_source(study_source(&format!("study_{i}"), i * 100..(i + 1) * 100)).unwrap()
        })
        .collect();
    let summaries: Vec<StudySummary> = sources
        .iter()
        .enumerate()
        .map(|(i, source)| StudySummary {
            source: *source,
            estimate: 0.5 + 0.01 * (i as f64 - 2.0),
            variance: 0.01 + 0.002 * i as f64,
        })
        .collect();
    let result = session
        .pool_summaries(
            PoolingRequest { label: "fixed".into(), summaries: summaries.clone(), replaces: None },
            PoolingDeclaration::Independent,
            &ctx(),
        )
        .expect("pooled")
        .result;
    (session, result, sources, summaries)
}

/// The fixed-effect pooled interval is the inverse-variance mean plus or minus
/// `1.959964 / sqrt(sum of weights)`; a result the session does not hold and a result whose
/// source was withdrawn are refused with their registered reason and detail.
#[test]
fn a_pooled_interval_candidate_refuses_unknown_and_withdrawn_results() {
    let (mut session, result, sources, summaries) = pooled_session();
    let candidate: Result<_, _> =
        EvidenceLedgerSession::pooled_interval_candidate(&session, result);
    let candidate = candidate.expect("the control");
    let weights: Vec<f64> = summaries.iter().map(|s| 1.0 / s.variance).collect();
    let total: f64 = weights.iter().sum();
    let mean: f64 =
        weights.iter().zip(&summaries).map(|(w, s)| w * s.estimate).sum::<f64>() / total;
    close(candidate.estimate, mean, "inverse-variance mean");
    close(0.5 * (candidate.upper - candidate.lower), 1.959_963_984_540_054 / total.sqrt(), "half");
    assert_eq!(candidate.method, "wald_z");

    // A result of another session is not in this ledger.
    let (mut other, _, _, _) = pooled_session();
    let extra: Vec<SourceId> = (5..8)
        .map(|i| {
            other.add_source(study_source(&format!("extra_{i}"), i * 100..(i + 1) * 100)).unwrap()
        })
        .collect();
    let foreign = other
        .pool_summaries(
            PoolingRequest {
                label: "foreign".into(),
                summaries: extra
                    .iter()
                    .map(|source| StudySummary { source: *source, estimate: 0.1, variance: 0.04 })
                    .collect(),
                replaces: None,
            },
            PoolingDeclaration::Independent,
            &ctx(),
        )
        .expect("pooled")
        .result;
    let refusal = session.pooled_interval_candidate(foreign).expect_err("a foreign result");
    assert_eq!(refusal.code, antecedent_core::reason_code!("invalid_argument"));
    assert_eq!(refusal.detail, antecedent_core::reason_details::evidence_ledger::UNKNOWN_RESULT);

    // Withdrawing a source the result rests on makes the result stale.
    session
        .revise_source(SourceRevision::Withdraw {
            target: sources[0],
            reason: "consent withdrawn".into(),
        })
        .expect("withdrawn");
    let stale = session.pooled_interval_candidate(result).expect_err("a withdrawn result");
    assert_eq!(stale.code, "evidence_source_withdrawn");
    assert_eq!(stale.detail, antecedent_core::reason_details::evidence_ledger::RESULT_NOT_VALID);
}

// -- sample-split effect and parent-set effect ----------------------------------------------------

const XY: f64 = 1.2;

/// `SplitMix64` stream.
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (f64::from(u32::try_from(z >> 40).unwrap()) + 0.5) / f64::from(1u32 << 24)
    }

    fn normal(&mut self) -> f64 {
        let (u, w) = (self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * w).cos()
    }
}

/// `z1 -> x <- w`, `x -> y <- z3`, `w -> y`.
fn collider_table(seed: u64, rows: usize) -> TabularData {
    let mut rng = Lcg(seed);
    let (mut z1, mut w, mut x, mut y, mut z3) = (vec![], vec![], vec![], vec![], vec![]);
    for _ in 0..rows {
        let (a, b, c) = (rng.normal(), rng.normal(), rng.normal());
        let t = 0.8 * a - 0.6 * b + rng.normal();
        let o = XY * t + 1.4 * b + 0.8 * c + rng.normal();
        z1.push(a);
        w.push(b);
        x.push(t);
        y.push(o);
        z3.push(c);
    }
    TabularData::from_f64_columns([
        ("z1", z1.as_slice()),
        ("w", w.as_slice()),
        ("x", x.as_slice()),
        ("y", y.as_slice()),
        ("z3", z3.as_slice()),
    ])
    .expect("a table")
}

/// A split-effect source replays to a measured interval; the same bytes with an extra byte or cut
/// short are refused at the replay, and the source is the program's input: an edited value
/// compiles to another program.
#[test]
fn a_compiled_split_effect_measures_its_source_and_refuses_padded_or_cut_sources() {
    let context = ctx();
    let data = collider_table(4, 1_200);
    #[allow(deprecated, reason = "the source is exported by the estimating entry")]
    let estimate = estimate_effect_on_split(&data, v(2), v(3), 17, &context).expect("estimate");
    let source = estimate.source_artifact().to_vec();
    let plan: CompiledSplitEffect =
        Study::compile_split_effect_source(&source, &context).expect("the control compiles");
    assert_eq!(plan.source_artifact(), source.as_slice());
    let measured = plan.measure(&context).expect("the control replays");
    let scalar = &measured.report().scalars[0];
    assert!(scalar.lower < scalar.point && scalar.point < scalar.upper);

    let mut padded = source.clone();
    padded.push(0);
    let cut = source[..source.len() - 1].to_vec();
    let mut edited = source.clone();
    let last = edited.len() - 1;
    edited[last] ^= 1;
    for (what, bytes) in [("padded", padded), ("cut", cut)] {
        let handle: CompiledSplitEffect =
            Study::compile_split_effect_source(&bytes, &context).expect("compiling binds only");
        assert_ne!(handle.lowered().identity(), plan.lowered().identity(), "{what}");
        assert!(handle.measure(&context).is_err(), "a {what} source was measured");
    }
    // The source carries the data itself, so an edited value is another input: the program it
    // compiles to is another program.
    let handle: CompiledSplitEffect =
        Study::compile_split_effect_source(&edited, &context).expect("compiling binds only");
    assert_ne!(handle.lowered().identity(), plan.lowered().identity(), "edited");
}

/// A parent-set source replays to one measured interval; padded or cut bytes are refused, and the
/// source bytes are the whole input of the compiled program.
#[test]
fn a_compiled_parent_set_effect_measures_its_source_and_refuses_padded_or_cut_sources() {
    let context = ctx();
    let variables = 10;
    let scm = sparse_scm::Scm::new(
        sparse_scm::Topology::HubConfoundedMultiPath,
        variables,
        0x5EED_0011 + variables as u64,
    );
    let columns = scm.simulate(4_000, 0xDA7A_0022 + variables as u64);
    let data = TabularData::from_f64_columns(
        scm.names.iter().map(String::as_str).zip(columns.iter().map(Vec::as_slice)),
    )
    .expect("a table");
    let (x, y) = (u32::try_from(scm.treatment).unwrap(), u32::try_from(scm.outcome).unwrap());
    #[allow(deprecated, reason = "the source is exported by the estimating entry")]
    let estimate =
        estimate_parent_set_effect(&data, v(x), v(y), ParentSetOptions::linear(4), 19, &context)
            .expect("estimate");
    let source = estimate.source_artifact().to_vec();
    let plan: CompiledParentSetEffect =
        Study::compile_split_parent_set_effect_source(&source, &context)
            .expect("the control compiles");
    assert_eq!(plan.source_artifact(), source.as_slice());
    let measured = plan.measure(&context).expect("the control replays");
    assert!(!measured.report().scalars.is_empty());

    let mut padded = source.clone();
    padded.push(0);
    let cut = source[..source.len() - 1].to_vec();
    for (what, bytes) in [("padded", padded), ("cut", cut)] {
        let handle: CompiledParentSetEffect =
            Study::compile_split_parent_set_effect_source(&bytes, &context)
                .expect("compiling binds only");
        assert_ne!(handle.lowered().identity(), plan.lowered().identity(), "{what}");
        assert!(handle.measure(&context).is_err(), "a {what} source was measured");
    }
}

// -- sampled observation recovery -----------------------------------------------------------------

#[allow(unused, reason = "shared fixture, each binary uses a subset")]
#[path = "../../../crates/antecedent-estimate/tests/support/recovery_scm.rs"]
mod recovery_scm;

use recovery_scm::{MModel, Rng, SNAPSHOT};

const EDGES: [(u32, u32); 3] = [(0, 1), (2, 0), (2, 1)];
const P_O: f64 = 0.4;
const P_X0: [f64; 2] = [0.3, 0.7];
const P_X1: [f64; 4] = [0.2, 0.5, 0.6, 0.8];
const P_R0: [f64; 2] = [0.5, 0.8];
const P_R1: [f64; 2] = [0.6, 0.9];

fn bern(p1: f64, level: u8) -> f64 {
    if level == 1 { p1 } else { 1.0 - p1 }
}

fn recovery_model() -> MModel {
    let mut model = MModel::new(2, 1, &EDGES, &[vec![2], vec![0]], 5).unwrap();
    model.mechanisms.insert(2, vec![P_O]);
    model.mechanisms.insert(0, P_X0.to_vec());
    model.mechanisms.insert(1, P_X1.to_vec());
    model.mechanisms.insert(3, P_R0.to_vec());
    model.mechanisms.insert(4, P_R1.to_vec());
    model
}

fn pattern_probabilities() -> BTreeMap<ObservationPattern, f64> {
    let mut out = BTreeMap::new();
    for o in 0..2u8 {
        for x0 in 0..2u8 {
            for x1 in 0..2u8 {
                for r0 in 0..2u8 {
                    for r1 in 0..2u8 {
                        let p = bern(P_O, o)
                            * bern(P_X0[usize::from(o)], x0)
                            * bern(P_X1[usize::from(2 * x0 + o)], x1)
                            * bern(P_R0[usize::from(o)], r0)
                            * bern(P_R1[usize::from(x0)], r1);
                        let pattern = ObservationPattern {
                            responses: r0 | (r1 << 1),
                            proxies: (r0 & x0) | ((r1 & x1) << 1),
                            fully: o,
                        };
                        *out.entry(pattern).or_insert(0.0) += p;
                    }
                }
            }
        }
    }
    out
}

fn seeded_rows(n: usize, seed: u64) -> Vec<ObservationRow> {
    let table: Vec<(ObservationPattern, f64)> = pattern_probabilities().into_iter().collect();
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|i| {
            let u = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
            let mut acc = 0.0;
            let mut chosen = table[table.len() - 1].0;
            for (pattern, p) in &table {
                acc += p;
                if u < acc {
                    chosen = *pattern;
                    break;
                }
            }
            ObservationRow { id: i as u64, pattern: chosen }
        })
        .collect()
}

/// The exported source artifact of a sampled recovery, with the expectation naming its premises
/// and data.
fn sampled_recovery_source() -> (Vec<u8>, String, String) {
    let model = recovery_model();
    let catalog = model.catalog();
    let mut graph = Admg::empty();
    for n in 0..model.k + model.m {
        graph.add_node(NodeRef::Static(v(n))).unwrap();
    }
    for (a, b) in EDGES {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    let effect =
        RecoveredEffectQuery { graph, outcomes: Arc::from([v(1)]), treatments: Arc::from([v(0)]) };
    let derivation = derive_sampled_recovery(
        &model.graph,
        &model.query(),
        &catalog,
        &effect,
        RecoveryLimits::default(),
        &ctx(),
    )
    .unwrap();
    let data =
        SampledObservationInput { snapshot_id: SNAPSHOT.to_string(), rows: seeded_rows(600, 8123) };
    let config = SampledRecoveryConfig::bca(7142);
    let direct = estimate_sampled_recovery(&derivation, &data, &config, &ctx()).unwrap();
    let mut weighted = catalog.clone();
    Arc::make_mut(&mut weighted.bindings)[0].weights =
        Some(antecedent_core::SupportedWeights { snapshot_identity: Arc::from(SNAPSHOT) });
    let wire = SampledRecoveryArtifactWire::checked(&SampledRecoveryArtifactInput {
        graph: &model.graph,
        effect: &effect,
        derivation: &derivation,
        catalog: &weighted,
        input: &data,
        result: &direct,
        variable_names: &[],
    })
    .unwrap();
    (wire.export().unwrap(), wire.premises_digest.clone(), wire.data_digest.clone())
}

fn recovery_expectation(premises: &str, data: &str) -> SampledRecoveryExpectation {
    SampledRecoveryExpectation {
        premises_digest: Some(premises.to_owned()),
        data_digest: Some(data.to_owned()),
    }
}

/// A sampled-recovery source replays only against the premises and data digests the consumer
/// retained: other digests and an edited byte are refused, by the wire and by the compiled handle,
/// and the replay of the control reports the same envelope through both.
#[test]
fn a_measured_sampled_recovery_refuses_other_premises_data_and_edited_bytes() {
    let context = ctx();
    let (bytes, premises, data) = sampled_recovery_source();
    let limits = SampledRecoveryConsumeLimits::default;
    let other = "0".repeat(premises.len());

    let direct = SampledRecoveryArtifactWire::measure(
        &bytes,
        &recovery_expectation(&premises, &data),
        limits(),
        &context,
    )
    .expect("the control replays");
    let plan: CompiledMeasuredSampledObservationRecovery =
        Study::compile_measured_sampled_observation_recovery(
            &bytes,
            recovery_expectation(&premises, &data),
            limits(),
            &context,
        )
        .expect("the control compiles");
    assert_eq!(plan.source_artifact(), bytes.as_slice());
    let compiled = plan.measure(&context).expect("the control measures");
    assert_eq!(direct.export(), compiled.export());

    let mut edited = bytes.clone();
    let middle = edited.len() / 2;
    edited[middle] ^= 1;
    let cases: [(&str, &[u8], SampledRecoveryExpectation); 3] = [
        ("other premises", bytes.as_slice(), recovery_expectation(&other, &data)),
        ("other data", bytes.as_slice(), recovery_expectation(&premises, &other)),
        ("an edited byte", edited.as_slice(), recovery_expectation(&premises, &data)),
    ];
    for (what, source, expected) in cases {
        let wire_result = SampledRecoveryArtifactWire::measure(
            source,
            &SampledRecoveryExpectation {
                premises_digest: expected.premises_digest.clone(),
                data_digest: expected.data_digest.clone(),
            },
            limits(),
            &context,
        );
        assert!(wire_result.is_err(), "{what}: the wire measured it");
        let handle = Study::compile_measured_sampled_observation_recovery(
            source,
            expected,
            limits(),
            &context,
        )
        .expect("compiling binds only");
        assert_ne!(handle.lowered().identity(), plan.lowered().identity(), "{what}");
        assert!(handle.measure(&context).is_err(), "{what}: the handle measured it");
    }
}

// -- temporal dependent interval ------------------------------------------------------------------

/// `P(l = 1 | s0, a1)` in tenths, indexed `[s0][a1]`.
const P_L1: [[u64; 2]; 2] = [[3, 7], [2, 8]];
/// Outcome mean in tenths, indexed `[s0][a1][l][a2]`.
const M10: [[[[i64; 2]; 2]; 2]; 2] =
    [[[[3, 4], [4, 6]], [[3, 5], [5, 7]]], [[[4, 3], [7, 6]], [[6, 3], [5, 7]]]];

fn unit_rows(unit: usize) -> Vec<(u32, u32, u32, u32, f64)> {
    let shift: i64 = if unit.is_multiple_of(2) { 2 } else { -2 };
    let mut rows = Vec::new();
    for s0 in 0..2_usize {
        for a1 in 0..2_usize {
            let n_one = 20 * P_L1[s0][a1];
            for l in 0..2_usize {
                let n_l = if l == 1 { n_one } else { 200 - n_one };
                for a2 in 0..2_usize {
                    let n_cell = n_l / 2;
                    let ones = n_cell / 10 * (M10[s0][a1][l][a2] + shift) as u64;
                    for k in 0..n_cell {
                        let y = if k < ones { 1.0 } else { 0.0 };
                        rows.push((s0 as u32, a1 as u32, l as u32, a2 as u32, y));
                    }
                }
            }
        }
    }
    rows
}

fn unit_histories(count: usize) -> Vec<UnitHistories> {
    (0..count)
        .map(|unit| UnitHistories {
            unit_id: unit as u64,
            histories: unit_rows(unit)
                .into_iter()
                .enumerate()
                .map(|(t, r)| SequenceHistory::two_step(t as u64, r.0, r.1, r.2, r.3, r.4))
                .collect(),
        })
        .collect()
}

fn temporal_request() -> TemporalDependentIntervalRequest {
    let law = InitialStateLaw::new(
        InitialStatePopulation::Target,
        "target-state",
        vec![(0, 0.3), (1, 0.7)],
    )
    .unwrap();
    TemporalDependentIntervalRequest::new(
        "dynamic-scm-panel",
        Some(unit_histories(30)),
        [0, 0],
        IntervalEstimand::Marginalized(InitialStateSpec::Law(law)),
        DependentIntervalConfig { replicates: 200, seed: 7, ..DependentIntervalConfig::default() },
    )
}

/// The marginalized two-step response of the exact-count panel is `0.3 * 0.33 + 0.7 * 0.46 =
/// 0.421`. The artifact it measures from replays only against the seal the consumer retained: a
/// different seal and a resealed edit of the resampling seed are refused.
#[test]
fn a_temporal_interval_artifact_measures_only_against_its_retained_seal() {
    let context = ctx();
    let run = Study::compile_temporal_dependent_interval(temporal_request())
        .expect("compiles")
        .execute(&context)
        .expect("the control reports");
    let scalar = &run.measured.report().scalars[0];
    close(scalar.point, 0.421, "marginalized response");
    let bytes = run.measured.source_artifact().to_vec();
    let limits = TemporalIntervalConsumeLimits::default();
    let wire = TemporalIntervalArtifactWire::decode(&bytes).expect("the source decodes");

    let replayed = TemporalIntervalArtifactWire::measure(&bytes, &wire.seal, &limits, &context)
        .expect("the control replays");
    assert_eq!(
        replayed.report().scalars[0].point.to_bits(),
        scalar.point.to_bits(),
        "the replay reports the same point"
    );
    assert!(
        TemporalIntervalArtifactWire::measure(
            &bytes,
            &"0".repeat(wire.seal.len()),
            &limits,
            &context
        )
        .is_err(),
        "a seal other than the retained one"
    );

    let mut changed = wire.clone();
    changed.config.seed += 1;
    changed.seal = changed.compute_seal().expect("a seal");
    let refused = TemporalIntervalArtifactWire::measure(
        &changed.export().expect("bytes"),
        &changed.seal,
        &limits,
        &context,
    )
    .expect_err("a resealed edit of the seed must be refused");
    assert!(matches!(refused, IoError::Convert(_)), "{refused:?}");
}
