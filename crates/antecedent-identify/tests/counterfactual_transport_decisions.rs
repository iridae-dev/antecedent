//! Decisions of general finite counterfactual transport on the named
//! finite-SCM fixtures.
//!
//! Every expected class comes from the independent oracle's fixtures
//! (`counterfactual_transport_cases`), whose derivations are written out by
//! hand. Obstructions are additionally confirmed by the fixtures' own
//! alternative model families through the oracle, so a witness the identifier
//! reports is never the only evidence for non-transportability.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "support/counterfactual_transport_adapter.rs"]
mod counterfactual_transport_adapter;
#[path = "support/counterfactual_transport_cases.rs"]
mod counterfactual_transport_cases;
#[path = "support/finite_scm_oracle.rs"]
mod finite_scm_oracle;

use std::sync::Arc;

use antecedent_core::{
    CounterfactualEvent, CounterfactualEventQuery, ExecutionContext, ExogenousCoupling,
    SearchLimits, SearchStop, VariableId, WorldId, WorldSpec,
};
use antecedent_identify::{
    COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS, CounterfactualFunctional,
    CounterfactualTransportDecision, CounterfactualTransportProblem, CounterfactualTransportQuery,
    CounterfactualTransportSource, counterfactual_transport_refusal,
    identify_counterfactual_transport,
};
use counterfactual_transport_adapter as adapter;
use counterfactual_transport_cases::{Case, ExpectedClass, Target, all_cases};

fn controllable_for(case: &Case) -> Vec<&'static str> {
    if case.name == "missing_interventional_evidence" {
        // The source can experiment on X; no such regime is supplied.
        vec!["X"]
    } else {
        adapter::evidence_controllable(case)
    }
}

fn decide_with(
    case: &Case,
    target: &Target,
    controllable: &[&str],
    limits: SearchLimits,
    ctx: &ExecutionContext,
) -> CounterfactualTransportDecision {
    let problem = adapter::problem(case);
    let catalog = adapter::catalog(case);
    let sources = adapter::sources(case, controllable);
    let query = adapter::query(case, &target.query, sources);
    identify_counterfactual_transport(&problem, &query, &catalog.catalog, limits, ctx)
        .expect("a fixture is a valid request")
}

fn decide(case: &Case, target: &Target) -> CounterfactualTransportDecision {
    decide_with(
        case,
        target,
        &controllable_for(case),
        COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS,
        &ExecutionContext::for_tests(1),
    )
}

/// The targets a fixture asks about in the *target* population (the zero-support
/// fixture also states one query about the source).
fn target_queries(case: &Case) -> Vec<&Target> {
    case.targets.iter().filter(|t| t.query.population == case.target_population).collect()
}

#[test]
fn named_cases_decide_as_the_theory_says() {
    for case in all_cases() {
        for target in target_queries(&case) {
            let decision = decide(&case, target);
            let label = format!("{} / {}", case.name, target.label);
            match target.class {
                ExpectedClass::Identified | ExpectedClass::UndefinedZeroSupport => {
                    let derivation = decision.derivation().unwrap_or_else(|| {
                        panic!("{label}: expected a derivation, got {decision:?}")
                    });
                    derivation
                        .replay_checked(&ExecutionContext::for_tests(1))
                        .unwrap_or_else(|e| panic!("{label}: replay failed: {e}"));
                }
                ExpectedClass::NotIdentifiable | ExpectedClass::NotTransportable => {
                    let CounterfactualTransportDecision::ProvenNonTransportable(obstruction) =
                        &decision
                    else {
                        panic!("{label}: expected an obstruction, got {decision:?}");
                    };
                    let check = obstruction
                        .verify(&ExecutionContext::for_tests(1))
                        .unwrap_or_else(|e| panic!("{label}: {e}"));
                    assert_ne!(check.first_value, check.second_value, "{label}");
                    assert_eq!(decision.reason_code(), Some("transport_proven_non_transportable"));
                }
                ExpectedClass::EvidenceInsufficient => {
                    let CounterfactualTransportDecision::MissingEvidence(missing) = &decision
                    else {
                        panic!("{label}: expected missing evidence, got {decision:?}");
                    };
                    assert_eq!(decision.reason_code(), Some("transport_missing_evidence"));
                    assert!(
                        missing.missing.iter().any(|m| m.population.as_ref() == "source"
                            && m.interventions == vec![adapter::variable_id(&case, "X")]),
                        "{label}: the missing regime is do(X) in the source: {missing:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn obstructions_agree_with_the_fixtures_own_alternative_models() {
    for case in all_cases() {
        let Some(alternative) = &case.alternative else { continue };
        let target = &case.targets[0];
        // The fixture's own pair of model families is a witness for the same query.
        let report = finite_scm_oracle::verify_non_identifiability_witness(
            &case.populations,
            alternative,
            &case.evidence,
            &target.query,
            1e-15,
            1e-6,
        )
        .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        assert!(report.gap > 1e-6, "{}", case.name);
        // The identifier does not claim an obstruction the fixture does not have:
        // it either proves one or reports missing evidence.
        let decision = decide(&case, target);
        // and the kind of verdict is the fixture's own declared class for that query.
        match target.class {
            ExpectedClass::NotIdentifiable | ExpectedClass::NotTransportable => assert!(
                matches!(decision, CounterfactualTransportDecision::ProvenNonTransportable(_)),
                "{}: {decision:?}",
                case.name
            ),
            ExpectedClass::EvidenceInsufficient => assert!(
                matches!(decision, CounterfactualTransportDecision::MissingEvidence(_)),
                "{}: {decision:?}",
                case.name
            ),
            other => {
                panic!("{}: a fixture with an alternative family cannot be {other:?}", case.name)
            }
        }
    }
}

#[test]
fn identified_derivations_cite_catalog_regimes_and_use_the_binary_complement() {
    let cases = all_cases();
    let case = cases
        .iter()
        .find(|c| c.name == "joint_counterfactual_two_source_regimes")
        .expect("fixture exists");
    let decision = decide(case, &case.targets[0]);
    let derivation = decision.derivation().expect("identified");
    // P(Y_1 = 1, X = 0) conflicts as one district (X is read at 0 and set to 1):
    // the binary consistency complement answers it.
    assert!(
        matches!(derivation.numerator, CounterfactualFunctional::Complement { .. }),
        "{:?}",
        derivation.numerator
    );
    let adapted = adapter::catalog(case);
    let source_experiment = adapted.regime_of
        [&adapter::RegimeKey { population: "source".to_owned(), intervened: vec!["X".to_owned()] }];
    let source_observational = adapted.regime_of
        [&adapter::RegimeKey { population: "source".to_owned(), intervened: vec![] }];
    let target_marginal = adapted.regime_of
        [&adapter::RegimeKey { population: "target".to_owned(), intervened: vec![] }];
    let cited: Vec<_> = derivation.cited.iter().map(|c| c.regime).collect();
    for regime in [source_experiment, source_observational, target_marginal] {
        assert!(cited.contains(&regime), "regime {regime:?} is cited: {cited:?}");
    }
    assert!(derivation.search.operations_consumed > 0);
    assert_eq!(
        derivation.search.stages.first().map(String::as_str),
        Some("stage:supplied_regimes")
    );
}

#[test]
fn conditional_reduction_moves_only_an_independent_conditioning_atom() {
    let all = all_cases();
    // (case, target index, whether the conditioning atom moves into the intervention).
    // zero_support_conditioning_event: Y_{x=0} does not depend on the factual X, so the
    // conditioning moves into do(X=1) and the original conditioning mass P(X = 1), derivable
    // from the target marginal, stays a positivity guard.
    // effect_of_treatment_on_treated_with_selection: X <-> Y makes the event Y_{x=1}
    // dependent on the factual X, so no atom moves.
    let rows = [
        ("zero_support_conditioning_event", 1usize, true),
        ("effect_of_treatment_on_treated_with_selection", 0, false),
    ];
    for (name, target_index, moves) in rows {
        let case = all.iter().find(|c| c.name == name).unwrap();
        let decision = decide(case, &case.targets[target_index]);
        let derivation = decision.derivation().expect("identified");
        assert_eq!(!derivation.moved.is_empty(), moves, "{name}: moved atoms");
        assert_eq!(derivation.positivity_guard.is_some(), moves, "{name}: positivity guard");
        assert!(derivation.conditioning_mass_checked, "{name}");
        if !moves {
            assert!(
                !matches!(derivation.denominator, CounterfactualFunctional::Zero),
                "{name}: {:?}",
                derivation.denominator
            );
        }
    }
}

#[test]
fn decisions_are_invariant_to_declaration_order() {
    let cases = all_cases();
    let case = cases.iter().find(|c| c.name == "joint_counterfactual_two_source_regimes").unwrap();
    let target = &case.targets[0];
    let ctx = ExecutionContext::for_tests(1);
    let straight = decide(case, target);
    // Variables declared in reverse, regimes and sources in reverse.
    let mut variables = adapter::declared_levels(case);
    variables.reverse();
    let directed: Vec<(VariableId, VariableId)> = case
        .graph
        .directed
        .iter()
        .rev()
        .map(|(a, b)| (adapter::variable_id(case, a), adapter::variable_id(case, b)))
        .collect();
    let bidirected: Vec<(VariableId, VariableId)> = case
        .graph
        .bidirected
        .iter()
        .map(|(a, b)| (adapter::variable_id(case, b), adapter::variable_id(case, a)))
        .collect();
    let problem = CounterfactualTransportProblem::new(&variables, &directed, &bidirected).unwrap();
    let adapted = adapter::catalog(case);
    let mut regimes = adapted.catalog.regimes.to_vec();
    regimes.reverse();
    let catalog = antecedent_core::EvidenceCatalog::try_new(
        Vec::<antecedent_core::Environment>::new(),
        regimes,
        Vec::<antecedent_core::RegimeBinding>::new(),
        None,
    )
    .unwrap();
    let mut sources = adapter::sources(case, &controllable_for(case));
    sources.reverse();
    let query = adapter::query(case, &target.query, sources);
    let reordered = identify_counterfactual_transport(
        &problem,
        &query,
        &catalog,
        COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS,
        &ctx,
    )
    .unwrap();
    let (a, b) = (straight.derivation().unwrap(), reordered.derivation().unwrap());
    assert_eq!(a.canonical_text(), b.canonical_text());
    assert_eq!(a.numerator, b.numerator);
}

#[test]
fn a_mutated_derivation_or_witness_does_not_replay() {
    let cases = all_cases();
    let ett =
        cases.iter().find(|c| c.name == "effect_of_treatment_on_treated_with_selection").unwrap();
    let decision = decide(ett, &ett.targets[0]);
    let derivation = decision.derivation().unwrap();
    let ctx = ExecutionContext::for_tests(1);
    derivation.replay_checked(&ctx).unwrap();
    let mut mutated = derivation.clone();
    mutated.numerator = CounterfactualFunctional::Zero;
    assert!(mutated.replay_checked(&ctx).is_err());
    let mut mutated = derivation.clone();
    mutated.populations = vec![Arc::from("other")];
    assert!(mutated.replay_checked(&ctx).is_err());

    let outcome = cases.iter().find(|c| c.name == "selection_on_outcome_mechanism").unwrap();
    let decision = decide(outcome, &outcome.targets[0]);
    let CounterfactualTransportDecision::ProvenNonTransportable(obstruction) = decision else {
        panic!("expected an obstruction");
    };
    obstruction.verify(&ctx).unwrap();
    // A witness whose law is changed no longer agrees on the declared family.
    let mut tampered = (*obstruction).clone();
    tampered.witness.second = tampered.witness.first.clone();
    assert!(tampered.verify(&ctx).is_err(), "two equal models do not separate the query");
    let mut tampered = (*obstruction).clone();
    tampered.witness.second_value = tampered.witness.first_value.clone();
    assert!(tampered.verify(&ctx).is_err(), "equal recorded values do not separate the query");
    let mut tampered = (*obstruction).clone();
    tampered.witness.clique.reverse();
    if tampered.witness.clique.len() > 1 {
        assert!(tampered.verify(&ctx).is_err());
    }
    let error = tampered_error_code(&obstruction, &ctx);
    assert_eq!(
        error,
        (
            "transport_not_certified",
            antecedent_core::reason_details::counterfactual_transport::INVALID_WITNESS
        )
    );
}

fn tampered_error_code(
    obstruction: &antecedent_identify::CounterfactualTransportObstruction,
    ctx: &ExecutionContext,
) -> (&'static str, &'static str) {
    let mut tampered = obstruction.clone();
    "not_a_baseline".clone_into(&mut tampered.witness.baseline);
    let error = tampered.verify(ctx).unwrap_err();
    counterfactual_transport_refusal(&error).expect("an owned refusal")
}

#[test]
fn a_stopped_witness_verification_is_a_budget_stop_never_an_invalid_witness() {
    let cases = all_cases();
    let case = cases.iter().find(|c| c.name == "selection_on_outcome_mechanism").unwrap();
    let decision = decide(case, &case.targets[0]);
    let CounterfactualTransportDecision::ProvenNonTransportable(obstruction) = decision else {
        panic!("expected an obstruction");
    };
    obstruction.verify(&ExecutionContext::for_tests(1)).unwrap();

    let cancelled = ExecutionContext::for_tests(1);
    cancelled.cancellation.cancel();
    let error = obstruction.verify(&cancelled).unwrap_err();
    assert!(error.is_budget_or_cancel(), "{error}");
    assert_eq!(
        counterfactual_transport_refusal(&error).map(|(code, _)| code),
        Some("transport_budget_cancel")
    );

    // A pool that cannot fund the verification's storage refuses it as a memory stop.
    let starved = ExecutionContext::for_tests(1).with_memory_limit(Some(1));
    let error = obstruction.verify(&starved).unwrap_err();
    assert!(error.is_budget_or_cancel(), "{error}");
}

#[test]
fn a_lowered_id_work_limit_does_not_fail_a_valid_witness() {
    let cases = all_cases();
    let case = cases.iter().find(|c| c.name == "selection_on_outcome_mechanism").unwrap();
    let decision = decide(case, &case.targets[0]);
    let CounterfactualTransportDecision::ProvenNonTransportable(obstruction) = decision else {
        panic!("expected an obstruction");
    };
    // Verifying a stored witness is bounded by the witness itself: the ID work limit funds the
    // verification but never below the contract maximum, so a lowered limit still verifies it.
    let lowered = ExecutionContext::for_tests(1).with_id_work_limit(1);
    obstruction.verify(&lowered).unwrap();
    // A raised limit verifies it too, and a pool too small to hold it still refuses as a
    // memory stop, never as an invalid witness.
    obstruction.verify(&ExecutionContext::for_tests(1).with_id_work_limit(1 << 40)).unwrap();
    let starved = lowered.with_memory_limit(Some(1));
    let error = obstruction.verify(&starved).unwrap_err();
    assert!(error.is_budget_or_cancel(), "{error}");
}

#[test]
fn selection_missing_factors_and_wrong_labels_never_identify() {
    let cases = all_cases();
    let case = cases.iter().find(|c| c.name == "joint_counterfactual_two_source_regimes").unwrap();
    let target = &case.targets[0];
    let ctx = ExecutionContext::for_tests(1);
    let limits = COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS;

    // Selection also on the outcome: the source experiment cannot be borrowed.
    let problem = adapter::problem(case);
    let adapted = adapter::catalog(case);
    let mut sources = adapter::sources(case, &controllable_for(case));
    sources[0] = CounterfactualTransportSource {
        selection_targets: vec![adapter::variable_id(case, "Z"), adapter::variable_id(case, "Y")]
            .into(),
        ..sources[0].clone()
    };
    let query = adapter::query(case, &target.query, sources);
    let decision =
        identify_counterfactual_transport(&problem, &query, &adapted.catalog, limits, &ctx)
            .unwrap();
    assert!(decision.derivation().is_none(), "{decision:?}");

    // The source observational law withheld: declared but absent.
    let specs: Vec<_> = case
        .evidence
        .iter()
        .filter(|s| !(s.population == "source" && s.regime.is_empty()))
        .cloned()
        .collect();
    let thin = adapter::catalog_of(case, &specs);
    let sources = adapter::sources(case, &controllable_for(case));
    let query = adapter::query(case, &target.query, sources);
    let decision =
        identify_counterfactual_transport(&problem, &query, &thin.catalog, limits, &ctx).unwrap();
    let CounterfactualTransportDecision::MissingEvidence(missing) = decision else {
        panic!("expected missing evidence, got {decision:?}");
    };
    // The declared observational law of either population supports the factor
    // P(X, Y | Z); the target has no selection target on {X, Y}, so the first
    // derivation found cites the target's full observational law. Both are
    // sound; what must be named is an observational regime, never a do(.) one.
    assert!(!missing.missing.is_empty());
    assert!(missing.missing.iter().all(|m| m.interventions.is_empty()), "{missing:?}");

    // A population label that is neither the target nor a declared source.
    let sources = adapter::sources(case, &controllable_for(case));
    let mut query = adapter::query(case, &target.query, sources);
    query.target = Arc::from("elsewhere");
    let error = identify_counterfactual_transport(&problem, &query, &adapted.catalog, limits, &ctx)
        .unwrap_err();
    assert_eq!(
        counterfactual_transport_refusal(&error),
        Some((
            "invalid_argument",
            antecedent_core::reason_details::counterfactual_transport::INVALID_CATALOG
        ))
    );

    // A coupling this contract does not model is out of scope, not an error.
    let abduced = CounterfactualEventQuery::new(
        vec![WorldSpec::new([], []).unwrap()],
        ExogenousCoupling::SharedAbducedExogenous,
        [CounterfactualEvent::new(WorldId::new(0), adapter::variable_id(case, "Y"), 1.0).unwrap()],
        [],
    )
    .unwrap();
    let query = CounterfactualTransportQuery {
        event: abduced,
        target: Arc::from("target"),
        sources: adapter::sources(case, &controllable_for(case)).into(),
    };
    let decision =
        identify_counterfactual_transport(&problem, &query, &adapted.catalog, limits, &ctx)
            .unwrap();
    assert!(matches!(decision, CounterfactualTransportDecision::UnsupportedScope(_)));
    assert_eq!(
        decision.detail_code(),
        Some(antecedent_core::reason_details::counterfactual_transport::COUPLING_UNSUPPORTED)
    );
}

#[test]
fn budget_cancellation_and_bounds_are_typed_stops_not_verdicts() {
    let cases = all_cases();
    let case = cases.iter().find(|c| c.name == "nonlinear_mediation_covariate_shift").unwrap();
    let target = &case.targets[0];
    let ctx = ExecutionContext::for_tests(1);
    // One operation cannot even close the evidence.
    let starved = decide_with(
        case,
        target,
        &controllable_for(case),
        SearchLimits { operations: 1, depth: 8 },
        &ctx,
    );
    let CounterfactualTransportDecision::Exhausted(receipt) = &starved else {
        panic!("expected an exhausted budget, got {starved:?}");
    };
    assert_eq!(receipt.stop, SearchStop::Operations);
    assert_eq!(starved.reason_code(), Some("transport_budget_cancel"));
    assert_eq!(
        starved.detail_code(),
        Some(antecedent_core::reason_details::counterfactual_transport::BUDGET)
    );
    // Cancellation before the search is a stop with a receipt.
    let cancelled_ctx = ExecutionContext::for_tests(1);
    cancelled_ctx.cancellation.cancel();
    let cancelled = decide_with(
        case,
        target,
        &controllable_for(case),
        COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS,
        &cancelled_ctx,
    );
    let CounterfactualTransportDecision::Exhausted(receipt) = &cancelled else {
        panic!("expected a cancelled search, got {cancelled:?}");
    };
    assert_eq!(receipt.stop, SearchStop::Cancelled);
    // A declaration above the old operation ceiling is the caller's limit.
    let problem = adapter::problem(case);
    let adapted = adapter::catalog(case);
    let query = adapter::query(case, &target.query, adapter::sources(case, &[]));
    identify_counterfactual_transport(
        &problem,
        &query,
        &adapted.catalog,
        SearchLimits { operations: usize::MAX, depth: 8 },
        &ctx,
    )
    .expect("operations above the old ceiling are admitted");
    // Nine variables and five levels are declarable: the search budget, not a count, pays for them.
    let nine: Vec<(VariableId, Vec<f64>)> =
        (0..9).map(|i| (VariableId::from_raw(i), vec![0.0, 1.0, 2.0, 3.0, 4.0])).collect();
    assert!(CounterfactualTransportProblem::new(&nine, &[], &[]).is_ok());
    // Past the width of the variable sets the problem cannot be represented.
    let wide: Vec<(VariableId, Vec<f64>)> =
        (0..32).map(|i| (VariableId::from_raw(i), vec![0.0, 1.0])).collect();
    let error = CounterfactualTransportProblem::new(&wide, &[], &[]).unwrap_err();
    assert_eq!(
        counterfactual_transport_refusal(&error),
        Some((
            "route_not_supported",
            antecedent_core::reason_details::counterfactual_transport::BOUNDS_EXCEEDED
        ))
    );
    // A directed cycle is outside the acyclic contract.
    let two: Vec<(VariableId, Vec<f64>)> =
        (0..2).map(|i| (VariableId::from_raw(i), vec![0.0, 1.0])).collect();
    let (a, b) = (VariableId::from_raw(0), VariableId::from_raw(1));
    let error = CounterfactualTransportProblem::new(&two, &[(a, b), (b, a)], &[]).unwrap_err();
    assert_eq!(
        counterfactual_transport_refusal(&error),
        Some((
            "route_not_supported",
            antecedent_core::reason_details::counterfactual_transport::GRAPH_OUTSIDE_CONTRACT
        ))
    );
    let text = error.to_string();
    assert!(text.contains("condensation"), "{text}");
    assert!(text.contains("sigma_separates"), "{text}");
    assert!(text.contains("no cyclic identification evidence"), "{text}");
    let chain = CounterfactualTransportProblem::new(&two, &[(a, b)], &[]).unwrap();
    assert_eq!(chain.topological_order(), &[0, 1]);
}
