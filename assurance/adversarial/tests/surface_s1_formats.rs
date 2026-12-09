//! Result, bridge and transport entry points refuse what their stated rules refuse, and admit
//! the control that differs only in that value.
//!
//! Each case states its rule from the documentation of the entry it exercises: a paradigm the
//! procedure cell is not supported for, a choice route asked of the other outcome structure, a
//! request with no worlds or a duplicated mechanism identity, a nominal level outside the frozen
//! pair, a transport with no source trial or outside the measured input bounds, a joint table
//! with unpaired marginals or a draw outside the declared domain, a credible mass outside
//! `(0, 1)`, and a cross-fit with misaligned folds, a non-finite target, a non-binary treatment
//! or a negative weight. Expected values are closed forms derived in the comments, never an
//! earlier output.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::adaptive_inference::{
    AdaptiveDesignDeclaration, AdaptiveInferenceSession, AdaptiveRequest, AssignmentFamily,
    DelayMechanism, InterimAnalysis, MonitoringStrategy, OutcomeAvailability, OutcomeStructure,
    PolicyEpoch, ProcedureCell, StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec,
};
use antecedent::analysis::choice_inference::{
    ChoiceDesignDeclaration, ChoiceInferenceSession, ChoiceLook, ChoiceRequest, ChoiceRespondent,
};
use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, FixedBridgeDomain, QuantityClass, ValueInterval, ValueKind,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{CausalRng, ExecutionContext, SemanticDigest, VariableId};
use antecedent_estimate::joint_bayesian_transport::{
    DETAIL_MISSING_SOURCE, DETAIL_TOO_MANY_DRAWS, DataIdentity, GaussianPrior, JointPriors,
    JointTransportModel, JointTransportOptions, PriorProvenance, SourceData, SourceDependence,
    SourceSharing, TargetData, TransportGraphClass, VaryingBlock,
};
use antecedent_estimate::learned_joint_transport::{
    DETAIL_INVALID_BASIS, DETAIL_MISSING_SOURCE as LEARNED_MISSING_SOURCE, LearnedJointModel,
};
use antecedent_estimate::nested_markov_binary::{
    AdmgDeclaration, FitOptions, NestedMarkovInput, Regime, RegimeCounts,
};
use antecedent_identify::{
    PopulationFactor, TransportCertificate, TransportFormula, TransportIdentification,
};
use antecedent_io::IoError;
use antecedent_io::adaptive_inference_result_artifact::AdaptiveInferenceResultArtifact;
use antecedent_io::choice_inference_result_artifact::ChoiceInferenceResultArtifact;
use antecedent_io::cyclic_family_artifact::{CyclicFamilyAnswer, CyclicFamilyRequest};
use antecedent_io::cyclic_system_artifact::{CyclicArtifactError, CyclicExecutionRequest};
use antecedent_io::joint_bayesian_transport_artifact::JointBayesianArtifactWire;
use antecedent_io::learned_joint_transport_artifact::LearnedJointArtifactWire;
use antecedent_io::nested_markov_artifact::NestedFisherArtifact;
use antecedent_io_core::bridge_joint_outcomes::{
    JointOutcomeBridgeError, JointOutcomeMap, JointOutcomeTerm,
};
use antecedent_io_core::bridge_posterior_interval::PosteriorAffineBridge;
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
use antecedent_learn::LearnError;
use antecedent_learn::aipw_crossfit::{
    AipwCrossFitError, AipwLearners, ColumnMajorDesign, aipw_scores, cross_fit_aipw_nuisances,
};
use antecedent_learn::{LearnerSpec, LinearSpec, LogisticSpec};
use antecedent_model::nonlinear_equilibrium::{
    Activation, Clamp, Equation, EquilibriumError, EquilibriumModel, SolvePolicy,
};
use antecedent_prob::metropolis::MetropolisOptions;
use antecedent_stats::adaptive_inference::{BetaPosterior, best_arm_probabilities};

fn expect_err<T, E>(result: Result<T, E>, what: &str) -> E {
    match result {
        Ok(_) => panic!("{what}: the input was admitted"),
        Err(error) => error,
    }
}

fn expect_ok<T, E: std::fmt::Debug>(result: Result<T, E>, what: &str) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("{what}: the control was refused: {error:?}"),
    }
}

fn close(actual: f64, expected: f64, what: &str) {
    assert!((actual - expected).abs() <= 1e-9, "{what}: expected {expected}, got {actual}");
}

// -- cross-fitted AIPW nuisances ------------------------------------------------------------

fn crossfit_inputs(n: usize) -> (Vec<f64>, Vec<f64>, Vec<u16>) {
    let t: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i % 5 < 2))).collect();
    let y: Vec<f64> =
        (0..n).map(|i| ((i * i) % 7) as f64 + 2.0 * t[i] + 0.25 * (i % 3) as f64).collect();
    let ids: Vec<u16> = (0..n).map(|i| (i % 4) as u16).collect();
    (y, t, ids)
}

fn crossfit(
    y: &[f64],
    t: &[f64],
    folds: usize,
    ids: Vec<u16>,
    weights: Option<&[f64]>,
) -> Result<antecedent_learn::aipw_crossfit::AipwPredictions, AipwCrossFitError> {
    let ones = vec![1.0; y.len()];
    let learners = AipwLearners {
        outcome: LearnerSpec::Linear(LinearSpec {}),
        treatment: LearnerSpec::Logistic(LogisticSpec { ridge_lambda: 0.0 }),
    };
    cross_fit_aipw_nuisances(
        learners,
        ColumnMajorDesign { values: &ones, nrows: y.len(), ncols: 1 },
        y,
        t,
        (folds, ids),
        &ExecutionContext::for_tests(3),
        weights,
        false,
    )
}

/// The cross-fit refuses folds that do not cover the rows, a non-finite target, a treatment that
/// is not binary and a negative prior weight, each with the typed learner error; an
/// intercept-only design predicts the training-arm means, and the AIPW score of a row is
/// `(mu1 - mu0) + t (y - mu1) / e - (1 - t) (y - mu0) / (1 - e)`.
#[test]
fn s1_aipw_cross_fit_refuses_misaligned_folds_and_non_binary_treatment() {
    let n = 40;
    let (y, t, ids) = crossfit_inputs(n);

    // Control: an intercept-only linear outcome model is the mean of the training arm, and the
    // intercept-only logistic propensity is the training treated fraction.
    let (mu0, mu1, ehat, record) =
        expect_ok(crossfit(&y, &t, 4, ids.clone(), None), "a valid cross-fit");
    assert_eq!((mu0.len(), mu1.len(), ehat.len()), (n, n, n));
    assert_eq!(record.predictions, ehat);
    let train: Vec<usize> = (0..n).filter(|j| ids[*j] != ids[0]).collect();
    let arm_mean = |arm: f64| {
        let rows: Vec<f64> = train.iter().filter(|j| t[**j] == arm).map(|j| y[*j]).collect();
        rows.iter().sum::<f64>() / rows.len() as f64
    };
    close(mu0[0], arm_mean(0.0), "control-arm mean of the first row's fold");
    close(mu1[0], arm_mean(1.0), "treated-arm mean of the first row's fold");
    let treated = train.iter().filter(|j| t[**j] == 1.0).count() as f64;
    assert!((ehat[0] - treated / train.len() as f64).abs() <= 1e-6, "treated fraction");

    let shape = |error: AipwCrossFitError, what: &str| match error {
        AipwCrossFitError::Learner(LearnError::Shape { message }) => {
            assert_eq!(message, "misaligned AIPW cross-fit inputs", "{what}");
        }
        other => panic!("{what}: expected the shape refusal, got {other:?}"),
    };
    let mut short = ids.clone();
    short.pop();
    shape(expect_err(crossfit(&y, &t, 4, short, None), "short fold ids"), "short fold ids");
    shape(expect_err(crossfit(&y, &t, 1, vec![0; n], None), "one fold"), "one fold");
    let mut beyond = ids.clone();
    beyond[3] = 9;
    shape(expect_err(crossfit(&y, &t, 4, beyond, None), "a fold id beyond the count"), "beyond");

    let mut nan = y.clone();
    nan[5] = f64::NAN;
    match expect_err(crossfit(&nan, &t, 4, ids.clone(), None), "a NaN outcome") {
        AipwCrossFitError::Learner(LearnError::NonFinite { message }) => {
            assert_eq!(message, "AIPW targets must be finite");
        }
        other => panic!("expected the non-finite refusal, got {other:?}"),
    }
    let mut fractional = t.clone();
    fractional[2] = 0.5;
    match expect_err(crossfit(&y, &fractional, 4, ids.clone(), None), "a treatment of 0.5") {
        AipwCrossFitError::Learner(LearnError::Backend(message)) => {
            assert_eq!(message, "AIPW treatment must be binary");
        }
        other => panic!("expected the binary refusal, got {other:?}"),
    }
    let mut weights = vec![1.0; n];
    weights[7] = -1.0;
    match expect_err(crossfit(&y, &t, 4, ids, Some(weights.as_slice())), "a negative weight") {
        AipwCrossFitError::Learner(LearnError::Backend(message)) => {
            assert_eq!(message, "AIPW weights must be finite, nonnegative, and have positive mass");
        }
        other => panic!("expected the weight refusal, got {other:?}"),
    }

    // Row 0: t = 1, y = 3, e = 0.5, mu0 = 1, mu1 = 2: 1 + (3 - 2) / 0.5 = 3.
    // Row 1: t = 0, y = 1, e = 0.25, mu0 = 1, mu1 = 2: 1 - (1 - 1) / 0.75 = 1.
    let scores = aipw_scores(&[1.0, 0.0], &[3.0, 1.0], &[0.5, 0.25], &[1.0, 1.0], &[2.0, 2.0]);
    assert_eq!(scores, vec![3.0, 1.0]);
}

// -- adaptive inference ---------------------------------------------------------------------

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

/// Successes and failures of one arm over every unit of the trial.
fn arm_counts(declaration: &AdaptiveDesignDeclaration, arm: u32) -> (u32, u32) {
    let (mut successes, mut failures) = (0, 0);
    for (assigned, outcome) in declaration.assigned_arm.iter().zip(&declaration.outcomes) {
        if *assigned == arm {
            if outcome[0] > 0.5 {
                successes += 1;
            } else {
                failures += 1;
            }
        }
    }
    (successes, failures)
}

fn posterior(look: u32) -> AdaptiveRequest {
    AdaptiveRequest::BayesianPosterior { look, prior_alpha: 1.0, prior_beta: 1.0 }
}

fn stopping(look: u32) -> AdaptiveRequest {
    AdaptiveRequest::PosteriorStopping { look, prior_alpha: 1.0, prior_beta: 1.0 }
}

/// A Beta-Bernoulli posterior of an arm is Beta(1 + successes, 1 + failures) of the units
/// available at the look. A decision-theoretic stopping route is not supported for a cell whose
/// declared rule is a probability-best threshold, and a look the design never declared is not
/// an interim analysis of the contract.
#[test]
fn s1_adaptive_inference_refuses_an_unsupported_paradigm_and_an_undeclared_look() {
    use antecedent_core::reason_details::adaptive_inference::{
        INPUT_INVALID, PARADIGM_NOT_SUPPORTED_FOR_CELL,
    };
    let declaration = thompson_trial([0.3, 0.5], 100, &[50, 100], 5);
    let (successes, failures) = arm_counts(&declaration, 0);
    let session = expect_ok(AdaptiveInferenceSession::prepare(declaration), "a complete trial");
    let ctx = ExecutionContext::for_tests(3);

    // Control: look 1 holds every unit, so the first arm's posterior is Beta(1 + s, 1 + f).
    let outcome = expect_ok(session.analyse(&posterior(1), &ctx), "the posterior of the last look");
    close(outcome.result.values[0], f64::from(1 + successes), "alpha of the first arm");
    close(outcome.result.values[1], f64::from(1 + failures), "beta of the first arm");
    let bytes = expect_ok(session.export_result(&posterior(1), "adaptive-control", &ctx), "export");
    assert!(!bytes.is_empty());

    let refused = expect_err(session.analyse(&stopping(1), &ctx), "decision-theoretic stopping");
    assert_eq!(refused.code, "route_not_supported");
    assert_eq!(refused.detail, PARADIGM_NOT_SUPPORTED_FOR_CELL);
    let refused =
        expect_err(session.export_result(&stopping(1), "adaptive-refused", &ctx), "export");
    assert_eq!(refused.code, "route_not_supported");
    assert_eq!(refused.detail, PARADIGM_NOT_SUPPORTED_FOR_CELL);

    let contract = session.contract();
    let refused = expect_err(
        antecedent_io::adaptive_inference_result_artifact::compute_adaptive_result(
            contract,
            &stopping(1),
            &ctx,
        ),
        "stopping",
    );
    assert_eq!(refused.code, "route_not_supported");
    assert_eq!(refused.detail, PARADIGM_NOT_SUPPORTED_FOR_CELL);
    // Only two looks are declared; look 9 is outside the design.
    let refused = expect_err(
        antecedent_io::adaptive_inference_result_artifact::compute_adaptive_result(
            contract,
            &posterior(9),
            &ctx,
        ),
        "look 9",
    );
    assert_eq!(refused.code, "invalid_argument");
    assert_eq!(refused.detail, INPUT_INVALID);
    let computed = expect_ok(
        antecedent_io::adaptive_inference_result_artifact::compute_adaptive_result(
            contract,
            &posterior(1),
            &ctx,
        ),
        "look 1",
    );
    assert_eq!(computed.values[..4], outcome.result.values[..4]);
}

/// The live interval of an adaptive result is sealed and replayed from the contract: a paradigm
/// the cell is not supported for and an undeclared look are refused before any interval is
/// built, and the control reports the posterior of the second arm, a Beta law of mean
/// `(1 + s) / (2 + s + f)`.
#[test]
fn s1_adaptive_live_interval_refuses_an_unsupported_paradigm_and_an_undeclared_look() {
    use antecedent_core::reason_details::adaptive_inference::{
        INPUT_INVALID, PARADIGM_NOT_SUPPORTED_FOR_CELL,
    };
    let declaration = thompson_trial([0.3, 0.5], 100, &[50, 100], 5);
    let (successes, failures) = arm_counts(&declaration, 1);
    let mean = f64::from(1 + successes) / f64::from(2 + successes + failures);
    let session = expect_ok(AdaptiveInferenceSession::prepare(declaration), "a complete trial");
    let ctx = ExecutionContext::for_tests(5);
    let contract = session.contract();

    let measured = expect_ok(
        AdaptiveInferenceResultArtifact::measure_live_interval(
            contract,
            &posterior(1),
            "adaptive-live",
            &ctx,
        ),
        "the live interval of the last look",
    );
    let scalar = &measured.report().scalars[0];
    assert_eq!(scalar.name, "treatment_success_probability");
    close(scalar.point, mean, "posterior mean of the second arm");
    assert!(scalar.lower < scalar.point && scalar.point < scalar.upper);

    for (request, detail, what) in [
        (stopping(1), PARADIGM_NOT_SUPPORTED_FOR_CELL, "decision-theoretic stopping"),
        (posterior(9), INPUT_INVALID, "an undeclared look"),
    ] {
        let refused = expect_err(
            AdaptiveInferenceResultArtifact::measure_live_interval(
                contract,
                &request,
                "adaptive-live",
                &ctx,
            ),
            what,
        );
        match refused {
            IoError::Refused { message, .. } => {
                assert!(message.starts_with(detail), "{what}: {message}");
            }
            other => panic!("{what}: expected a refusal, got {other:?}"),
        }
    }
}

// -- choice inference -----------------------------------------------------------------------

fn choice_session() -> ChoiceInferenceSession {
    let picks = [0, 0, 0, 0, 1, 2];
    let declaration = ChoiceDesignDeclaration {
        label: "pricing".into(),
        cell: ProcedureCell {
            assignment: AssignmentFamily::FixedRandomization,
            outcome: OutcomeStructure::CategoricalChoice,
            monitoring: MonitoringStrategy::FinalAnalysisOnly,
            stopping: StoppingRuleKind::NoStopping,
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
        stopping_rule: Some(StoppingRuleDeclaration {
            kind: StoppingRuleKind::NoStopping,
            spec: StoppingSpec::NoStopping,
            ended_by_rule: false,
        }),
    };
    expect_ok(ChoiceInferenceSession::prepare(declaration), "a complete study")
}

fn hierarchical() -> ChoiceRequest {
    ChoiceRequest::Hierarchical {
        look: 0,
        shapes: vec![1.0; 3],
        log_concentration_mean: 0.0,
        log_concentration_sd: 1.0,
    }
}

/// Four of six respondents choose the first of three options: with a uniform Dirichlet(1, 1, 1)
/// prior the posterior is Dirichlet(5, 2, 2), whose first share has alpha 5 and mean 5/9. A
/// hierarchical posterior is the route of repeated choices, so a pooled study refuses it.
#[test]
fn s1_choice_inference_refuses_a_route_of_the_other_outcome_structure() {
    use antecedent_core::reason_details::choice_inference::ROUTE_OUTCOME_MISMATCH;
    let session = choice_session();
    let ctx = ExecutionContext::for_tests(3);

    let outcome = expect_ok(
        session.analyse(&ChoiceRequest::Posterior { look: 0 }, &ctx),
        "the pooled posterior",
    );
    close(outcome.result.values[0], 5.0, "alpha of the first option");
    close(outcome.result.values[1], 5.0 / 9.0, "mean of the first option");
    let bytes = expect_ok(
        session.export_result(&ChoiceRequest::Posterior { look: 0 }, "choice-control", &ctx),
        "export",
    );
    assert!(!bytes.is_empty());

    let refused = expect_err(session.analyse(&hierarchical(), &ctx), "a hierarchical request");
    assert_eq!(refused.code, "invalid_argument");
    assert_eq!(refused.detail, ROUTE_OUTCOME_MISMATCH);
    let refused =
        expect_err(session.export_result(&hierarchical(), "choice-refused", &ctx), "export");
    assert_eq!(refused.code, "invalid_argument");
    assert_eq!(refused.detail, ROUTE_OUTCOME_MISMATCH);

    let contract = session.contract();
    let refused = expect_err(
        antecedent_io::choice_inference_result_artifact::compute_choice_result(
            contract,
            &hierarchical(),
            &ctx,
        ),
        "hierarchical",
    );
    assert_eq!(refused.code, "invalid_argument");
    assert_eq!(refused.detail, ROUTE_OUTCOME_MISMATCH);
    let computed = expect_ok(
        antecedent_io::choice_inference_result_artifact::compute_choice_result(
            contract,
            &ChoiceRequest::Posterior { look: 0 },
            &ctx,
        ),
        "the pooled posterior",
    );
    assert_eq!(computed.values[..2], outcome.result.values[..2]);
}

/// The live interval of a choice result refuses a route of the other outcome structure before
/// any interval is built; the pooled posterior of the same study is the control.
#[test]
fn s1_choice_live_interval_refuses_a_route_of_the_other_outcome_structure() {
    use antecedent_core::reason_details::choice_inference::ROUTE_OUTCOME_MISMATCH;
    let session = choice_session();
    let ctx = ExecutionContext::for_tests(5);
    let contract = session.contract();

    let measured = expect_ok(
        ChoiceInferenceResultArtifact::measure_live_interval(
            contract,
            &ChoiceRequest::Posterior { look: 0 },
            "choice-live",
            &ctx,
        ),
        "the live interval of the pooled posterior",
    );
    close(measured.report().scalars[0].point, 5.0 / 9.0, "mean of Beta(5, 4)");

    let refused = expect_err(
        ChoiceInferenceResultArtifact::measure_live_interval(
            contract,
            &hierarchical(),
            "choice-live",
            &ctx,
        ),
        "a hierarchical request",
    );
    match refused {
        IoError::Refused { code, message } => {
            assert_eq!(code, "invalid_argument");
            assert!(message.starts_with(ROUTE_OUTCOME_MISMATCH), "{message}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

// -- cyclic systems -------------------------------------------------------------------------

fn equation(id: &str, weights: [f64; 2]) -> Equation {
    Equation {
        id: id.into(),
        intercept: 0.0,
        weights: weights.to_vec(),
        activation: Activation::Identity,
        expression: None,
        parameters: vec![],
    }
}

/// `a = 0.4 b + e_a` and `b = 0.5 a + e_b` with unit independent disturbances.
fn feedback_model() -> EquilibriumModel {
    EquilibriumModel {
        equations: vec![equation("a", [0.0, 0.4]), equation("b", [0.5, 0.0])],
        noise_covariance: vec![1.0, 0.0, 0.0, 1.0],
    }
}

fn feedback_request() -> CyclicExecutionRequest {
    CyclicExecutionRequest {
        model: feedback_model(),
        fit: None,
        worlds: vec![vec![], vec![Clamp { variable: 0, value: 2.0 }]],
        noise: vec![vec![1.0, 0.0]],
        initial: vec![0.0, 0.0],
        policy: SolvePolicy::default(),
        factual: None,
    }
}

/// The open equilibrium under the disturbance (1, 0) solves `a = 0.4 b + 1`, `b = 0.5 a`, so
/// `a = 1 / (1 - 0.2) = 1.25` and `b = 0.625`; clamping `a` at 2 leaves `b = 0.5 * 2 = 1`. A
/// request with no world, a disturbance row of another length or a non-finite entry, or a
/// duplicated mechanism identity is refused with a typed error.
#[test]
fn s1_cyclic_execution_request_refuses_malformed_requests() {
    let ctx = ExecutionContext::for_tests(1);
    let report = expect_ok(feedback_request().execute(&ctx), "the feedback system");
    assert_eq!(report.worlds.len(), 2);
    for (value, expected) in report.worlds[0][0].values.iter().zip([1.25, 0.625]) {
        close(*value, expected, "open equilibrium");
    }
    for (value, expected) in report.worlds[1][0].values.iter().zip([2.0, 1.0]) {
        close(*value, expected, "clamped equilibrium");
    }

    let shape =
        |request: CyclicExecutionRequest, what: &str| match expect_err(request.execute(&ctx), what)
        {
            CyclicArtifactError::Invalid(message) => {
                assert_eq!(message, "retained request shape or size limit", "{what}");
            }
            other => panic!("{what}: expected the shape refusal, got {other:?}"),
        };
    let mut no_worlds = feedback_request();
    no_worlds.worlds.clear();
    shape(no_worlds, "no worlds");
    let mut wrong_row = feedback_request();
    wrong_row.noise = vec![vec![1.0]];
    shape(wrong_row, "a disturbance row of another length");
    let mut not_finite = feedback_request();
    not_finite.noise = vec![vec![f64::NAN, 0.0]];
    shape(not_finite, "a non-finite disturbance");
    let mut wrong_start = feedback_request();
    wrong_start.initial = vec![0.0];
    shape(wrong_start, "an initial state of another length");

    let mut duplicated = feedback_request();
    duplicated.model.equations[1].id = "a".into();
    match expect_err(duplicated.execute(&ctx), "a duplicated mechanism identity") {
        CyclicArtifactError::Execution(EquilibriumError::Invalid(message)) => {
            assert_eq!(message, "duplicate mechanism identity");
        }
        other => panic!("expected the duplicate refusal, got {other:?}"),
    }
}

/// The single-system family answers the same equilibria through the family request and exports
/// them; a duplicated mechanism identity is refused at compilation, before any solve or
/// encoding, and the parameter posterior refuses a non-positive prior scale and an empty row set.
#[test]
fn s1_cyclic_family_request_refuses_a_duplicated_mechanism_and_an_invalid_prior() {
    let ctx = ExecutionContext::for_tests(1);
    let request = CyclicFamilyRequest::System { request: feedback_request() };
    let report = expect_ok(request.execute(&ctx), "the single-system family");
    let CyclicFamilyAnswer::System(answer) = &report.answer else { panic!("a system answer") };
    for (value, expected) in answer.worlds[0][0].values.iter().zip([1.25, 0.625]) {
        close(*value, expected, "open equilibrium");
    }
    let (exported, bytes) = expect_ok(request.export(&ctx), "the exported family");
    assert_eq!(exported.identity, report.identity);
    assert!(!bytes.is_empty());

    let mut duplicated = feedback_request();
    duplicated.model.equations[1].id = "a".into();
    let request = CyclicFamilyRequest::System { request: duplicated };
    let refusals = [
        expect_err(request.execute(&ctx), "a duplicated identity"),
        expect_err(request.export(&ctx), "a duplicated identity on export"),
    ];
    for refused in refusals {
        match refused {
            CyclicArtifactError::Execution(EquilibriumError::Invalid(message)) => {
                assert_eq!(message, "duplicate mechanism identity");
            }
            other => panic!("expected the duplicate refusal, got {other:?}"),
        }
    }

    let options = MetropolisOptions { chains: 2, warmup: 10, draws: 10, proposal_scale: 0.1 };
    for prior_sd in [0.0, -1.0, f64::NAN, f64::INFINITY, 1.0] {
        match expect_err(
            antecedent_estimate::cyclic_likelihood::sample_cyclic_posterior(
                &feedback_model(),
                &[],
                &[],
                prior_sd,
                options,
                &ctx,
            ),
            "no rows",
        ) {
            EquilibriumError::Invalid(message) => assert_eq!(message, "prior or rows"),
            other => panic!("expected the prior refusal, got {other:?}"),
        }
    }
}

// -- joint Bayesian and learned joint transport ---------------------------------------------

const FEATURE: u32 = 7;
const DRAWS: usize = 200;

fn joint_source(id: &str, offset: usize, effect: f64, quadratic: bool) -> SourceData {
    let n = 40;
    let (mut x, mut a, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let k = (i + offset) as f64;
        let xi = 1.5 * (0.37 * k).sin() + 0.2;
        let treated = i % 2 == 0;
        let t = if treated { 1.0 } else { 0.0 };
        let curve = if quadratic { 0.4 * xi * xi + t * 1.2 * xi * xi } else { 0.0 };
        x.push(xi);
        a.push(treated);
        y.push(1.0 + 0.5 * xi + curve + t * (effect + 1.5 * xi) + 0.3 * (1.3 * k).cos());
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

fn transport_identification() -> TransportIdentification {
    TransportIdentification::Transportable {
        formula: TransportFormula::Standardize {
            over: Arc::from([VariableId::from_raw(FEATURE)]),
            source_response: PopulationFactor {
                population: Arc::from("source"),
                regime: None,
                variables: Arc::from([VariableId::from_raw(100)]),
                conditioned_on: Arc::from([VariableId::from_raw(FEATURE)]),
                interventions: Arc::from([VariableId::from_raw(101)]),
            },
            target_law: PopulationFactor {
                population: Arc::from("target"),
                regime: None,
                variables: Arc::from([VariableId::from_raw(FEATURE)]),
                conditioned_on: Arc::from([]),
                interventions: Arc::from([]),
            },
        },
        certificate: TransportCertificate {
            rule: Arc::from("transport.sid.standardize"),
            selection_targets: Arc::from([VariableId::from_raw(FEATURE)]),
            premises: Arc::from([Arc::from("standardizers are pre-treatment")]),
        },
    }
}

fn joint_model() -> JointTransportModel {
    JointTransportModel {
        graph: TransportGraphClass::FixedDag,
        features: vec![FEATURE],
        varying: VaryingBlock::Intercept,
        sharing: SourceSharing::IndependentVaryingBlocks,
        dependence: SourceDependence::IndependentSamples,
        priors: JointPriors {
            invariant: GaussianPrior::isotropic(3, 0.0, 4.0, PriorProvenance::Declared),
            varying: GaussianPrior::isotropic(1, 0.0, 4.0, PriorProvenance::Declared),
        },
        max_unsupported_mass: 0.0,
        conflict_z_threshold: 3.0,
    }
}

fn learned_model(basis_degree: usize) -> LearnedJointModel {
    LearnedJointModel {
        graph: TransportGraphClass::FixedDag,
        features: vec![FEATURE],
        basis_degree,
        varying: VaryingBlock::Intercept,
        sharing: SourceSharing::IndependentVaryingBlocks,
        dependence: SourceDependence::IndependentSamples,
        priors: JointPriors {
            invariant: GaussianPrior::isotropic(5, 0.0, 4.0, PriorProvenance::Declared),
            varying: GaussianPrior::isotropic(1, 0.0, 4.0, PriorProvenance::Declared),
        },
        max_unsupported_mass: 0.0,
        conflict_z_threshold: 3.0,
    }
}

fn transport_target() -> TargetData {
    TargetData {
        identity: DataIdentity {
            snapshot_digest: "snap-target".into(),
            datum_ids: (0..30).map(|j| format!("t-{j}")).collect(),
        },
        rows: 30,
        covariates: vec![(0..30_i32).map(|j| 0.4 * (0.21 * f64::from(j)).cos() + 0.3).collect()],
    }
}

fn transport_options(draws: usize) -> JointTransportOptions {
    JointTransportOptions { draws, seed: 77 }
}

fn refused_with(error: IoError, what: &str) -> (&'static str, String) {
    match error {
        IoError::Refused { code, message } => (code, message),
        other => panic!("{what}: expected a refusal, got {other:?}"),
    }
}

/// A transport needs at least one source trial and a draw count of at least one: the engine's
/// refusal carries its reason code and `bayesian_transport.*` detail, and the control fits two
/// disjoint sources under the certified standardizer.
#[test]
fn s1_joint_bayesian_build_refuses_missing_sources_and_empty_draws() {
    let id = transport_identification();
    let ctx = ExecutionContext::for_tests(1);
    let sources = vec![joint_source("s1", 0, 2.0, false), joint_source("s2", 400, 2.0, false)];
    let target = transport_target();

    let (wire, _fit) = expect_ok(
        JointBayesianArtifactWire::build(
            &id,
            &joint_model(),
            &sources,
            &target,
            transport_options(DRAWS),
            &ctx,
        ),
        "two disjoint sources",
    );
    assert_eq!(wire.options.draws, DRAWS);
    assert_eq!(wire.sources.len(), 2);
    assert!(!wire.premises_digest.is_empty() && !wire.data_digest.is_empty());

    let none = JointBayesianArtifactWire::build(
        &id,
        &joint_model(),
        &[],
        &target,
        transport_options(DRAWS),
        &ctx,
    );
    let (code, message) = refused_with(expect_err(none, "no source trial"), "no source trial");
    assert_eq!(code, "transport_missing_evidence");
    assert!(message.starts_with(DETAIL_MISSING_SOURCE), "{message}");
    let empty = JointBayesianArtifactWire::build(
        &id,
        &joint_model(),
        &sources,
        &target,
        transport_options(0),
        &ctx,
    );
    let (_, message) = refused_with(expect_err(empty, "no draws"), "no draws");
    assert!(message.starts_with(DETAIL_TOO_MANY_DRAWS), "{message}");
}

/// The measured transport protocol admits at most two sources and a four-row target: three
/// sources, or the thirty-row target of the candidate fixture, are outside the declared input
/// bounds and refused before any fit.
#[test]
fn s1_joint_bayesian_build_measured_refuses_inputs_outside_the_measured_bounds() {
    let id = transport_identification();
    let ctx = ExecutionContext::for_tests(1);
    let two = vec![joint_source("s1", 0, 2.0, false), joint_source("s2", 400, 2.0, false)];
    let mut three = two.clone();
    three.push(joint_source("s3", 800, 2.0, false));

    for (sources, what) in [(&three, "three sources"), (&two, "a thirty-row target")] {
        let refused = JointBayesianArtifactWire::build_measured(
            &id,
            &joint_model(),
            sources,
            &transport_target(),
            transport_options(DRAWS),
            0.95,
            &ctx,
        );
        let (code, message) = refused_with(expect_err(refused, what), what);
        assert_eq!(code, "invalid_argument", "{what}");
        assert!(
            message.starts_with("measured_transport.input_bounds_exceeded"),
            "{what}: {message}"
        );
    }
}

/// The learned transport refuses an empty source set, a polynomial basis outside `1..=6` and the
/// measured protocol's input bounds with their typed details; the control fits two disjoint
/// sources.
#[test]
fn s1_learned_joint_build_refuses_missing_sources_and_a_basis_outside_the_degrees() {
    let id = transport_identification();
    let ctx = ExecutionContext::for_tests(1);
    let sources = vec![joint_source("s1", 0, 2.0, true), joint_source("s2", 400, 2.0, true)];
    let target = transport_target();

    let (wire, _fit) = expect_ok(
        LearnedJointArtifactWire::build(
            &id,
            &learned_model(2),
            &sources,
            &target,
            transport_options(DRAWS),
            &ctx,
        ),
        "two disjoint sources",
    );
    assert_eq!(wire.options.draws, DRAWS);
    assert_eq!(wire.sources.len(), 2);
    assert!(!wire.premises_digest.is_empty() && !wire.data_digest.is_empty());

    let none = LearnedJointArtifactWire::build(
        &id,
        &learned_model(2),
        &[],
        &target,
        transport_options(DRAWS),
        &ctx,
    );
    let (code, message) = refused_with(expect_err(none, "no source trial"), "no source trial");
    assert_eq!(code, "transport_missing_evidence");
    assert!(message.starts_with(LEARNED_MISSING_SOURCE), "{message}");
    for degree in [0, 7] {
        let refused = LearnedJointArtifactWire::build(
            &id,
            &learned_model(degree),
            &sources,
            &target,
            transport_options(DRAWS),
            &ctx,
        );
        let (_, message) = refused_with(expect_err(refused, "a basis degree"), "a basis degree");
        assert!(message.starts_with(DETAIL_INVALID_BASIS), "degree {degree}: {message}");
    }

    let refused = LearnedJointArtifactWire::build_measured(
        &id,
        &learned_model(2),
        &sources,
        &target,
        transport_options(DRAWS),
        0.95,
        &ctx,
    );
    let (code, message) = refused_with(expect_err(refused, "a thirty-row target"), "target rows");
    assert_eq!(code, "invalid_argument");
    assert!(message.starts_with("measured_transport.input_bounds_exceeded"), "{message}");
}

// -- nested Markov Fisher interval ----------------------------------------------------------

fn b(p: f64, level: usize) -> f64 {
    if level == 1 { p } else { 1.0 - p }
}

/// Observed law of the enumerated latent-variable model, summed over the latent variable.
fn nested_law(px1: f64) -> [f64; 16] {
    const PU: f64 = 0.3;
    let p2 = |x1: usize, u: usize| 0.2 + 0.3 * x1 as f64 + 0.4 * u as f64;
    let p3 = |x2: usize| 0.25 + 0.5 * x2 as f64;
    let p4 = |x3: usize, u: usize| 0.15 + 0.35 * x3 as f64 + 0.3 * u as f64;
    let mut law = [0.0; 16];
    for x1 in 0..2 {
        for x2 in 0..2 {
            for x3 in 0..2 {
                for x4 in 0..2 {
                    for u in 0..2 {
                        law[x1 * 8 + x2 * 4 + x3 * 2 + x4] += b(px1, x1)
                            * b(PU, u)
                            * b(p2(x1, u), x2)
                            * b(p3(x2), x3)
                            * b(p4(x3, u), x4);
                    }
                }
            }
        }
    }
    law
}

fn nested_input(counts: impl Fn(f64) -> f64) -> NestedMarkovInput {
    NestedMarkovInput {
        graph: AdmgDeclaration::selected(),
        regimes: vec![RegimeCounts {
            regime: Regime::Observational,
            levels: vec![2, 2, 2, 2],
            cells: nested_law(0.4).iter().map(|p| counts(*p)).collect(),
        }],
    }
}

/// The Fisher candidate accepts the frozen nominal levels 0.90 and 0.95 and positive integer
/// multinomial counts. The contrast `E[X4 | do(X2 = 1)] - E[X4 | do(X2 = 0)]` of the chain
/// `X2 -> X3 -> X4` is `(p3(1) - p3(0)) * 0.35 = 0.5 * 0.35 = 0.175`.
#[test]
fn s1_nested_fisher_refuses_an_unfrozen_level_and_fractional_counts() {
    use antecedent_core::reason_details::nested_markov::{
        FISHER_INVALID_LEVEL, FISHER_SAMPLING_DESIGN,
    };
    let ctx = ExecutionContext::for_tests(21);
    let options = FitOptions::default();
    let integers = nested_input(|p| (p * 1_000_000.0).round());

    let built =
        expect_ok(NestedFisherArtifact::build(&integers, &options, 0.95, &ctx), "level 0.95");
    assert_eq!(built.nominal_level, 0.95);
    close(built.point.receipt.contrast.model_contrast, 0.175, "contrast");
    expect_ok(NestedFisherArtifact::build(&integers, &options, 0.90, &ctx), "level 0.90");

    for level in [0.5, 0.99, 0.0, 1.0, f64::NAN] {
        let refused = NestedFisherArtifact::build(&integers, &options, level, &ctx);
        let (code, message) = refused_with(expect_err(refused, "a level"), "a level");
        assert_eq!(code, "invalid_argument", "level {level}");
        assert!(message.contains(FISHER_INVALID_LEVEL), "level {level}: {message}");
        let refused = NestedFisherArtifact::build_measured(&integers, &options, level, &ctx);
        let (code, message) = refused_with(expect_err(refused, "a level"), "a measured level");
        assert_eq!(code, "invalid_argument", "measured level {level}");
        assert!(message.contains(FISHER_INVALID_LEVEL), "measured level {level}: {message}");
    }

    let fractional = nested_input(|p| p * 1_000_000.0 + 0.5);
    let refused = NestedFisherArtifact::build(&fractional, &options, 0.95, &ctx);
    let (code, message) = refused_with(expect_err(refused, "fractional counts"), "fractional");
    assert_eq!(code, "invalid_argument");
    assert!(message.contains(FISHER_SAMPLING_DESIGN), "{message}");
}

// -- bridged joint tables -------------------------------------------------------------------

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

fn bridge_contract(mapping: BridgeMapping, value: ValueKind) -> BridgeContract {
    BridgeContract {
        kind: BridgeKind::SurrogateTerminalOutcome,
        source: BridgeEndpoint {
            quantity: bridge_quantity("trial:biomarker", "mmol_per_l"),
            class: QuantityClass::SurrogateEndpoint,
        },
        target: BridgeEndpoint {
            quantity: bridge_quantity("trial:survival", "log_hazard"),
            class: QuantityClass::TerminalOutcome,
        },
        source_value: value,
        target_value: value,
        evidence_scope: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
        mapping,
        assumptions: vec![BridgeAssumption {
            id: "validation".into(),
            kind: AssumptionKind::SurrogateValidation,
            statement: "the surrogate is validated at the trial level".into(),
            evidence: Some("meta-analysis:ckd-2024".into()),
        }],
        transport: None,
        mapping_uncertainty: None,
        source_dependence: None,
        estimand_bridge: None,
    }
}

fn bridge_table(
    semantic: DistributionMeaningWire,
    alignment: DrawAlignment,
    quantities: &[ScientificQuantity],
    weights: Option<Vec<f64>>,
    draws: Vec<f64>,
) -> DistributionArtifact {
    let identity = expect_ok(
        DistributionIdentity::new(
            semantic,
            quantities,
            alignment,
            DistributionProvenance {
                source_id: "study-1".into(),
                provider_id: "posterior.provider".into(),
                rng_id: "seed:11".into(),
                snapshot_id: "snapshot-1".into(),
                causal_contract_id: "contract-1".into(),
            },
        ),
        "a distribution identity",
    );
    let rows = draws.len() / quantities.len();
    expect_ok(
        DistributionArtifact::new(
            DistributionMetadata {
                version: 1,
                identity,
                axes: ["draw".into(), "quantity".into()],
                shape: [rows, quantities.len()],
                weights,
                supported: None,
                calibration: DistributionCalibration::NotMeasured,
                trust: DistributionTrust::Unverified,
                legacy_posterior: None,
                legacy_bindings: None,
            },
            draws,
        ),
        "a distribution table",
    )
}

fn contract_refusal(
    error: JointOutcomeBridgeError,
    what: &str,
) -> antecedent_contract::ExternalRefusal {
    match error {
        JointOutcomeBridgeError::Contract(refusal) => *refusal,
        other => panic!("{what}: expected a contract refusal, got {other:?}"),
    }
}

/// A joint outcome map sums each output's affine contributions row by row: with the biomarker
/// column `1, 2, 4` and the map `1 + 2 x` the output is `3, 5, 9`. Unpaired marginals are not a
/// joint law, a draw outside the declared input domain refuses the whole derived law, and a map
/// with no output is over the output bound.
#[test]
fn s1_joint_outcome_map_refuses_unpaired_marginals_and_draws_outside_the_domain() {
    use antecedent_core::reason_details::scientific_bridge::{
        DRAWS_NOT_ALIGNED, DRAWS_OUTSIDE_DOMAIN,
    };
    let quantities =
        [bridge_quantity("trial:biomarker", "mmol_per_l"), bridge_quantity("trial:cost", "usd")];
    let draws = vec![1.0, 3.0, 2.0, 2.0, 4.0, 1.0];
    let table = |alignment| {
        bridge_table(
            DistributionMeaningWire::EmpiricalOutcome,
            alignment,
            &quantities,
            None,
            draws.clone(),
        )
    };
    let map = |high: f64| {
        let mut declaration = bridge_contract(
            BridgeMapping::Affine { intercept: 1.0, slope: 2.0 },
            ValueKind::JointOutcomeLaw,
        );
        declaration.source.quantity = quantities[0].clone();
        declaration.target.quantity = bridge_quantity("total", "log_hazard");
        JointOutcomeMap {
            outputs: vec![vec![JointOutcomeTerm {
                contract: declaration,
                domain: FixedBridgeDomain(ValueInterval { low: 0.0, high }),
            }]],
        }
    };
    let ctx = ExecutionContext::for_tests(91);

    let image = expect_ok(map(5.0).apply(&table(DrawAlignment::Joint), &ctx), "the joint rows");
    assert_eq!(image.distribution.draws(), &[3.0, 5.0, 9.0]);

    let refused = expect_err(
        map(5.0).apply(&table(DrawAlignment::IndependentMarginals), &ctx),
        "unpaired marginals",
    );
    assert_eq!(contract_refusal(refused, "unpaired").detail, DRAWS_NOT_ALIGNED);
    // The largest biomarker draw is 4, above the declared upper bound 3.
    let refused = expect_err(map(3.0).apply(&table(DrawAlignment::Joint), &ctx), "a draw above");
    assert_eq!(contract_refusal(refused, "outside").detail, DRAWS_OUTSIDE_DOMAIN);
    let nothing = JointOutcomeMap { outputs: vec![] };
    match expect_err(nothing.apply(&table(DrawAlignment::Joint), &ctx), "no output") {
        JointOutcomeBridgeError::Artifact(error) => {
            assert!(matches!(error, IoError::TooLarge), "{error:?}");
        }
        other => panic!("expected the bound refusal, got {other:?}"),
    }
}

/// The credible interval of the mapped joint posterior is the equal-tailed interval of its
/// weighted atoms. The atoms of `(0 + a) + (1 + b) x` over the four rows are 0, 4, 0 and 12 with
/// weights 1, 2, 3, 2 out of 8, so the mass is 1/2 at 0, 1/4 at 4 and 1/4 at 12: the 50% interval
/// is `[0, 4]` with attained mass 3/4. A credible mass outside `(0, 1)` and unpaired marginals are
/// refused.
#[test]
fn s1_posterior_affine_bridge_refuses_an_invalid_credible_mass_and_unpaired_marginals() {
    use antecedent_core::reason_details::scientific_bridge::{DRAWS_NOT_ALIGNED, DRAWS_UNUSABLE};
    let contract =
        bridge_contract(BridgeMapping::Affine { intercept: 0.0, slope: 1.0 }, ValueKind::Posterior);
    let intercept_shift = bridge_quantity("intercept-shift", "log_hazard");
    let slope_shift = bridge_quantity("slope-shift", "log_hazard/mmol_per_l");
    let quantities =
        [contract.source.quantity.clone(), intercept_shift.clone(), slope_shift.clone()];
    let draws = vec![0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 0.0, -1.0, 3.0, 0.0, 3.0];
    let table = |alignment| {
        bridge_table(
            DistributionMeaningWire::CausalFunctionalPosterior,
            alignment,
            &quantities,
            Some(vec![1.0, 2.0, 3.0, 2.0]),
            draws.clone(),
        )
    };
    let bridge = PosteriorAffineBridge {
        contract,
        intercept_shift,
        slope_shift,
        domain: FixedBridgeDomain(ValueInterval { low: 0.0, high: 3.0 }),
    };
    let ctx = ExecutionContext::for_tests(87);
    let source = table(DrawAlignment::Joint);

    let interval = expect_ok(bridge.interval(&source, 0.5, &ctx), "the joint posterior");
    assert_eq!(interval.endpoints, [0.0, 4.0]);
    close(interval.attained_mass, 0.75, "attained mass");

    for level in [0.0, 1.0, -0.5, 1.5, f64::NAN] {
        let refused = expect_err(bridge.interval(&source, level, &ctx), "a credible mass");
        let refusal = contract_refusal(refused, "a credible mass");
        assert_eq!(refusal.detail, DRAWS_UNUSABLE, "level {level}");
        assert_eq!(refusal.offending.as_deref(), Some("credible mass"), "level {level}");
    }
    let refused = expect_err(
        bridge.interval(&table(DrawAlignment::IndependentMarginals), 0.5, &ctx),
        "unpaired marginals",
    );
    assert_eq!(contract_refusal(refused, "unpaired").detail, DRAWS_NOT_ALIGNED);
}
