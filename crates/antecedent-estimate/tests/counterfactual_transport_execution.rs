//! Exact execution of identified counterfactual transport derivations against
//! independent finite-SCM enumeration.
//!
//! Every expected number is enumerated by the oracle from the target
//! population's own structural model; the derivation only ever sees the
//! supplied regime laws. The fixtures live with the identifier's tests and are
//! included here by path so one oracle serves both layers.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "../../antecedent-identify/tests/support/counterfactual_transport_adapter.rs"]
mod counterfactual_transport_adapter;
#[path = "../../antecedent-identify/tests/support/counterfactual_transport_cases.rs"]
mod counterfactual_transport_cases;
#[path = "../../antecedent-identify/tests/support/finite_scm_oracle.rs"]
mod finite_scm_oracle;

use antecedent_core::ExecutionContext;
use antecedent_estimate::{
    EstimationError, evaluate_counterfactual_transport,
};
use antecedent_expr::{ExactEvaluationLimits, ExactTransportData};
use antecedent_identify::{
    COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS, CounterfactualTransportDecision,
    CounterfactualTransportDerivation, identify_counterfactual_transport,
};
use counterfactual_transport_adapter as adapter;
use counterfactual_transport_cases::{Case, ExpectedClass, Target, all_cases};

const TOLERANCE: f64 = 1e-12;

fn controllable_for(case: &Case) -> Vec<&'static str> {
    if case.name == "missing_interventional_evidence" {
        vec!["X"]
    } else {
        adapter::evidence_controllable(case)
    }
}

fn derive(case: &Case, target: &Target) -> CounterfactualTransportDerivation {
    let problem = adapter::problem(case);
    let catalog = adapter::catalog(case);
    let sources = adapter::sources(case, &controllable_for(case));
    let query = adapter::query(case, &target.query, sources);
    let ctx = ExecutionContext::for_tests(1);
    let decision = identify_counterfactual_transport(
        &problem,
        &query,
        &catalog.catalog,
        COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS,
        &ctx,
    )
    .expect("a fixture is a valid request");
    match decision {
        CounterfactualTransportDecision::Identified(derivation) => *derivation,
        other => panic!("{} / {}: expected a derivation, got {other:?}", case.name, target.label),
    }
}

fn evaluate(
    derivation: &CounterfactualTransportDerivation,
    data: &ExactTransportData,
) -> Result<f64, EstimationError> {
    let ctx = ExecutionContext::for_tests(1);
    evaluate_counterfactual_transport(derivation, data, ExactEvaluationLimits::default(), &ctx)
        .map(|point| point.probability)
}

fn case_named(name: &str) -> Case {
    all_cases().into_iter().find(|c| c.name == name).expect("fixture exists")
}

#[test]
fn identified_targets_equal_the_enumerated_truth() {
    let mut checked = 0;
    for case in all_cases() {
        let adapted = adapter::catalog(&case);
        let data = adapter::laws(&case, &adapted);
        for target in case.targets.iter().filter(|t| {
            t.class == ExpectedClass::Identified && t.query.population == case.target_population
        }) {
            let derivation = derive(&case, target);
            let point = evaluate_counterfactual_transport(
                &derivation,
                &data,
                ExactEvaluationLimits::default(),
                &ExecutionContext::for_tests(1),
            )
            .unwrap_or_else(|e| panic!("{} / {}: {e}", case.name, target.label));
            let truth = target.expected_value.expect("an identified target is defined");
            assert!(
                (point.probability - truth).abs() <= TOLERANCE,
                "{} / {}: derived {} against enumerated {truth}",
                case.name,
                target.label,
                point.probability
            );
            assert!(point.cells_read > 0, "{} / {}", case.name, target.label);
            assert!(point.conditioning_mass_checked);
            // The cited laws are the supplied ones, identified by population, regime
            // and snapshot.
            assert!(!point.evidence.is_empty());
            for evidence in &point.evidence {
                assert!(
                    derivation.cited.iter().any(|c| c.regime == evidence.regime
                        && c.population == evidence.population),
                    "{} / {}",
                    case.name,
                    target.label
                );
                assert!(evidence.snapshot_identity.starts_with(evidence.population.as_ref()));
            }
            checked += 1;
        }
    }
    assert!(checked >= 7, "the named positive queries were exercised ({checked})");
}

#[test]
fn natural_direct_and_indirect_effects_match_the_enumerated_contrasts() {
    let case = case_named("nonlinear_mediation_covariate_shift");
    let adapted = adapter::catalog(&case);
    let data = adapter::laws(&case, &adapted);
    let value = |label: &str| {
        let target = case.targets.iter().find(|t| t.label == label).unwrap();
        evaluate(&derive(&case, target), &data).unwrap()
    };
    let truth = |label: &str| {
        case.targets.iter().find(|t| t.label == label).unwrap().expected_value.unwrap()
    };
    let nde = value("Y_{x1,M_{x0}}") - value("Y_{x0,M_{x0}}");
    let nie = value("Y_{x0,M_{x1}}") - value("Y_{x0,M_{x0}}");
    let nde_truth = truth("Y_{x1,M_{x0}}") - truth("Y_{x0,M_{x0}}");
    let nie_truth = truth("Y_{x0,M_{x1}}") - truth("Y_{x0,M_{x0}}");
    assert!((nde - nde_truth).abs() <= TOLERANCE, "NDE {nde} vs {nde_truth}");
    assert!((nie - nie_truth).abs() <= TOLERANCE, "NIE {nie} vs {nie_truth}");
    // The fixture is not degenerate: effects are nonzero and the target law of Z
    // differs from the source's, so the shift matters.
    assert!(nde_truth.abs() > 1e-3 && nie_truth.abs() > 1e-3);
    let source_only = {
        let mut shifted = case.clone();
        shifted.target_population = "source";
        shifted
    };
    // Y_{x1,M_{x0}} is 1/2 in every covariate stratum, so it is the same in both
    // populations; Y_{x0,M_{x0}} depends on Z (1/2 at z=0, 5/16 at z=1).
    let source_value = shifted_truth(&source_only, "Y_{x0,M_{x0}}");
    assert!(
        (source_value - truth("Y_{x0,M_{x0}}")).abs() > 1e-3,
        "the source value differs from the target value"
    );
}

fn shifted_truth(case: &Case, label: &str) -> f64 {
    let target = case.targets.iter().find(|t| t.label == label).unwrap();
    let mut query = target.query.clone();
    case.target_population.clone_into(&mut query.population);
    query.value(&case.populations).unwrap()
}

#[test]
fn changed_evidence_moves_the_number_to_the_new_enumerated_truth() {
    let case = case_named("nonlinear_mediation_covariate_shift");
    // Y_{x0,M_{x0}} depends on Z (Y_{x1,M_{x0}} is 1/2 in every stratum).
    let target = &case.targets[1];
    assert_eq!(target.label, "Y_{x0,M_{x0}}");
    let derivation = derive(&case, target);
    // The target population's covariate law changes; the structure does not.
    let mut shifted = case.clone();
    let source = finite_scm_oracle::population(&case.populations, "source").clone();
    let new_target = finite_scm_oracle::population(&case.populations, "target")
        .with_exo_law("Uz", finite_scm_oracle::bern(0.5));
    shifted.populations = vec![
        finite_scm_oracle::Population::new("source", source),
        finite_scm_oracle::Population::new("target", new_target),
    ];
    let truth = target.query.value(&shifted.populations).unwrap();
    let before = target.expected_value.unwrap();
    assert!((truth - before).abs() > 1e-3, "the shift moves the target value");
    let adapted = adapter::catalog(&shifted);
    let data = adapter::laws(&shifted, &adapted);
    let value = evaluate(&derivation, &data).unwrap();
    assert!((value - truth).abs() <= TOLERANCE, "{value} vs {truth}");
}

