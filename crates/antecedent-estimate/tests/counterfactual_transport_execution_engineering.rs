//! Engineering tests of the surface `counterfactual_transport_execution.rs` covers. `counterfactual_transport_execution.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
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
    EstimationError, evaluate_counterfactual_transport, lower_counterfactual_transport_items,
};
use antecedent_expr::{ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData, ExprNode};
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

fn refusal_code(error: &EstimationError) -> &'static str {
    match error {
        EstimationError::Refused { code, .. } => code,
        other => panic!("expected a registered refusal, got {other:?}"),
    }
}

fn refusal_message(error: &EstimationError) -> String {
    match error {
        EstimationError::Refused { message, .. } => message.to_string(),
        other => panic!("expected a registered refusal, got {other:?}"),
    }
}

#[test]
fn zero_support_conditioning_is_a_typed_refusal_not_a_number() {
    let case = case_named("zero_support_conditioning_event");
    let adapted = adapter::catalog(&case);
    let data = adapter::laws(&case, &adapted);
    let target = &case.targets[1];
    assert_eq!(target.class, ExpectedClass::UndefinedZeroSupport);
    assert!(target.expected_value.is_none());
    let derivation = derive(&case, target);
    let error = evaluate(&derivation, &data).unwrap_err();
    assert_eq!(refusal_code(&error), "transport_support_failure");
    assert!(
        refusal_message(&error).contains(
            antecedent_core::reason_details::counterfactual_transport::ZERO_CONDITIONING_MASS
        ),
        "{error:?}"
    );
    // The same query is defined, and enumerated, in the source population.
    let mut in_source = case.clone();
    in_source.target_population = "source";
    let source_target = &case.targets[0];
    let derivation = derive(&in_source, source_target);
    let adapted = adapter::catalog(&in_source);
    let data = adapter::laws(&in_source, &adapted);
    let value = evaluate(&derivation, &data).unwrap();
    let truth = source_target.expected_value.unwrap();
    assert!((truth - 0.25).abs() <= TOLERANCE);
    assert!((value - truth).abs() <= TOLERANCE, "{value} vs {truth}");
}

fn rebuilt(law: &ExactDiscreteLaw, population: &str) -> ExactDiscreteLaw {
    ExactDiscreteLaw::try_new(
        population,
        law.regime(),
        law.interventions().to_vec(),
        law.axes().to_vec(),
        law.probabilities().to_vec(),
        law.snapshot_identity(),
        law.tolerance(),
    )
    .unwrap()
}

#[test]
fn absent_mislabelled_and_counted_laws_are_refused_before_a_number() {
    let case = case_named("joint_counterfactual_two_source_regimes");
    let adapted = adapter::catalog(&case);
    let data = adapter::laws(&case, &adapted);
    let derivation = derive(&case, &case.targets[0]);
    evaluate(&derivation, &data).unwrap();

    // The source experiment at one level is withheld: its factor has no law.
    let kept: Vec<ExactDiscreteLaw> = data
        .laws()
        .iter()
        .filter(|law| {
            !(law.population() == "source"
                && law.interventions().iter().any(|a| a.value.as_f64() == Some(1.0)))
        })
        .cloned()
        .collect();
    assert!(kept.len() < data.laws().len());
    let thin = ExactTransportData::try_new(kept, 1 << 16).unwrap();
    let error = evaluate(&derivation, &thin).unwrap_err();
    assert_eq!(refusal_code(&error), "transport_missing_provider");

    // A source law relabelled as the target's: the catalog does not bind that
    // population to that regime.
    let mut laws: Vec<ExactDiscreteLaw> = data.laws().to_vec();
    let first_source = laws.iter().position(|l| l.population() == "source").unwrap();
    laws[first_source] = rebuilt(&laws[first_source], "target");
    let swapped = ExactTransportData::try_new(laws, 1 << 16).unwrap();
    let error = evaluate(&derivation, &swapped).unwrap_err();
    assert!(matches!(error, EstimationError::Refused { .. }), "{error:?}");

    // An empirical plug-in is not supported: sampled inference is a separate route.
    let mut laws: Vec<ExactDiscreteLaw> = data.laws().to_vec();
    let law = &laws[0];
    laws[0] = ExactDiscreteLaw::try_empirical(
        law.population(),
        law.regime(),
        law.interventions().to_vec(),
        law.axes().to_vec(),
        law.probabilities().to_vec(),
        law.snapshot_identity(),
        law.tolerance(),
    )
    .unwrap();
    let empirical = ExactTransportData::try_new(laws, 1 << 16).unwrap();
    let error = evaluate(&derivation, &empirical).unwrap_err();
    assert_eq!(refusal_code(&error), "route_not_supported");
}

#[test]
fn evaluation_is_deterministic_and_invariant_to_provider_order() {
    let case = case_named("effect_of_treatment_on_treated_with_selection");
    let adapted = adapter::catalog(&case);
    let data = adapter::laws(&case, &adapted);
    let derivation = derive(&case, &case.targets[0]);
    let first = evaluate(&derivation, &data).unwrap();
    let again = evaluate(&derivation, &data).unwrap();
    assert_eq!(first.to_bits(), again.to_bits());
    let mut laws = data.laws().to_vec();
    laws.reverse();
    let reversed = ExactTransportData::try_new(laws, 1 << 16).unwrap();
    let permuted = evaluate(&derivation, &reversed).unwrap();
    assert_eq!(first.to_bits(), permuted.to_bits());
    let truth = case.targets[0].expected_value.unwrap();
    assert!((first - truth).abs() <= TOLERANCE, "{first} vs {truth}");
}

#[test]
fn lowering_tags_every_leaf_with_its_population_and_regime() {
    let case = case_named("transportable_latent_district");
    let derivation = derive(&case, &case.targets[0]);
    let lowered = lower_counterfactual_transport_items(&derivation);
    assert_eq!(lowered.len(), derivation.items.len());
    let mut leaves = 0;
    for item in &lowered {
        for index in 0..item.arena.len() {
            let id = antecedent_expr::ExprId::from_raw(u32::try_from(index).unwrap());
            if let ExprNode::Distribution { population, regime, .. } = item.arena.node(id) {
                leaves += 1;
                let name = item.arena.population(*population);
                let regime = regime.expect("a lowered leaf cites a regime");
                assert!(
                    derivation
                        .cited
                        .iter()
                        .any(|c| c.regime == regime && c.population.as_ref() == name),
                    "leaf of {name} regime {regime:?} is a cited regime"
                );
            }
        }
    }
    assert!(leaves >= 2, "the formula reads at least the source and target laws");
}
