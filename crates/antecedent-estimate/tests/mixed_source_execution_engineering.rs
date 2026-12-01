//! Engineering tests of the surface `mixed_source_execution.rs` covers. `mixed_source_execution.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

mod common;
#[path = "common/mixed_fixture.rs"]
mod mixed_fixture;

use std::sync::Arc;

use antecedent_core::{ExecutionContext, Value};
use antecedent_estimate::{evaluate_exact_mixed_source, prepare_exact_mixed_source};
use antecedent_expr::{Assignment, ExactEvaluationLimits, ExactTransportData};
use antecedent_identify::{
    BoundMixedSourceFunctional, MIXED_SOURCE_DEFAULT_LIMITS, MixedSourceDecision, MixedSourceQuery,
    bind_mixed_source_catalog, decide_mixed_source,
};
use common::z_scm::{risk_of, vid};
use mixed_fixture::{
    X, Y, Z, build, chain_scm, graph, query,
    request, study,
};

fn bound(
    g: &antecedent_graph::Admg,
    q: &MixedSourceQuery,
    catalog: &antecedent_core::EvidenceCatalog,
) -> BoundMixedSourceFunctional {
    let ctx = ExecutionContext::for_tests(3);
    let MixedSourceDecision::Identified { derivation, .. } =
        decide_mixed_source(g, q, catalog, MIXED_SOURCE_DEFAULT_LIMITS, &ctx).unwrap()
    else {
        panic!("the catalog identifies the query");
    };
    bind_mixed_source_catalog(g, &derivation, catalog).unwrap()
}

fn point(
    functional: &BoundMixedSourceFunctional,
    data: &ExactTransportData,
    treatment: usize,
    level: bool,
) -> f64 {
    risk_of(
        &evaluate_exact_mixed_source(
            functional,
            data.clone(),
            request(treatment, level),
            ExactEvaluationLimits::default(),
            &ExecutionContext::for_tests(3),
        )
        .unwrap(),
    )
}

#[test]
fn the_plan_is_compiled_once_and_evaluated_without_searching() {
    let scm = chain_scm();
    let g = graph(3, &[(0, 1), (1, 2)], &[]);
    let (catalog, data) =
        build(&scm, &[study("study-1", &[], &[X, Z]), study("study-2", &[], &[Z, Y])]);
    let functional = bound(&g, &query(Y, X), &catalog);
    let ctx = ExecutionContext::for_tests(3);
    let plan = prepare_exact_mixed_source(
        &functional,
        data,
        request(X, true),
        ExactEvaluationLimits::default(),
        &ctx,
    )
    .unwrap();
    let first = plan.evaluate(&ctx).unwrap();
    let second = plan.evaluate(&ctx).unwrap();
    assert_eq!(
        first.probabilities.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
        second.probabilities.iter().map(|p| p.to_bits()).collect::<Vec<_>>()
    );
    assert!((risk_of(&first) - scm.risk(&[(X, 1)], Y)).abs() < 1e-12);
}

#[test]
fn every_alternative_derivation_computes_the_same_number() {
    let scm = chain_scm();
    let g = graph(3, &[(0, 1), (1, 2)], &[]);
    // Two trials of do(X) measuring {Y} both supply the target itself.
    let (catalog, data) =
        build(&scm, &[study("trial-a", &[X], &[Y]), study("trial-b", &[X], &[Y])]);
    let ctx = ExecutionContext::for_tests(3);
    let MixedSourceDecision::Identified { derivation, alternatives, .. } =
        decide_mixed_source(&g, &query(Y, X), &catalog, MIXED_SOURCE_DEFAULT_LIMITS, &ctx).unwrap()
    else {
        panic!("identified");
    };
    assert_eq!(alternatives.len(), 1);
    for candidate in std::iter::once(&*derivation).chain(&alternatives) {
        let functional = bind_mixed_source_catalog(&g, candidate, &catalog).unwrap();
        for x in [false, true] {
            let p = point(&functional, &data, X, x);
            assert!((p - scm.risk(&[(X, u8::from(x))], Y)).abs() < 1e-12);
        }
    }
}

#[test]
fn execution_reads_only_the_regimes_the_proof_cites_and_refuses_bad_requests() {
    let scm = chain_scm();
    let g = graph(3, &[(0, 1), (1, 2)], &[]);
    let studies = [study("study-1", &[], &[X, Z]), study("study-2", &[], &[Z, Y])];
    let (catalog, data) = build(&scm, &studies);
    let functional = bound(&g, &query(Y, X), &catalog);
    let ctx = ExecutionContext::for_tests(3);
    let limits = ExactEvaluationLimits::default();
    let evaluate = |data: ExactTransportData, request: Assignment| {
        evaluate_exact_mixed_source(&functional, data, request, limits, &ctx)
    };
    // A request must bind exactly the certified treatments.
    let refused = evaluate(data.clone(), Assignment::from_pairs([])).unwrap_err().to_string();
    assert!(
        refused.contains("exact request must bind precisely the certified treatment coordinates"),
        "{refused}"
    );
    let refused = evaluate(
        data.clone(),
        Assignment::from_pairs([(vid(X), Value::Bool(true)), (vid(Z), Value::Bool(true))]),
    )
    .unwrap_err()
    .to_string();
    assert!(
        refused.contains("exact request must bind precisely the certified treatment coordinates"),
        "{refused}"
    );
    // A law of a cited regime is required.
    let without_second = ExactTransportData::try_new(
        data.laws().iter().filter(|law| law.regime().raw() != 2).cloned().collect::<Vec<_>>(),
        4096,
    )
    .unwrap();
    let refused = evaluate(without_second, request(X, true)).unwrap_err().to_string();
    assert!(refused.contains("empty support for V2"), "{refused}");
    // A law that disagrees with its regime is refused before evaluation.
    let mut other = chain_scm();
    other.exo_p[0] = 0.9;
    let (_, shifted) = build(&other, &studies);
    let (_, mismatched) =
        build(&scm, &[study("study-1", &[], &[X]), study("study-2", &[], &[Z, Y])]);
    let refused = evaluate(mismatched, request(X, true)).unwrap_err().to_string();
    assert!(refused.contains("missing_exact_provider in population target regime"), "{refused}");
    // A different population's numbers evaluate (same snapshot names) to a different point:
    // the frozen catalog binds identity, not values.
    let moved = point(&functional, &shifted, X, true);
    assert!(
        (moved - scm.risk(&[(X, 1)], Y)).abs() < 1e-12,
        "the formula reads the chain's own margins"
    );
}

/// A trial of `do(X = true)` only supplies one level. The symbolic search states its
/// identification for every level, so it never cites such a regime; a proof made from
/// the unrestricted family refuses to bind against a catalog that restricts the
/// regime, and the plan reads no level the family did not supply.
#[test]
fn a_value_restricted_trial_is_neither_searched_nor_bound_nor_executed() {
    use antecedent_core::{EvidenceCatalog, InterventionAssignment};
    use antecedent_expr::ExactTransportData as Data;
    let scm = chain_scm();
    let g = graph(3, &[(0, 1), (1, 2)], &[]);
    let (catalog, data) = build(&scm, &[study("trial", &[X], &[Y])]);
    let ctx = ExecutionContext::for_tests(3);
    let MixedSourceDecision::Identified { derivation, .. } =
        decide_mixed_source(&g, &query(Y, X), &catalog, MIXED_SOURCE_DEFAULT_LIMITS, &ctx).unwrap()
    else {
        panic!("the family trial supplies the target");
    };
    let functional = bind_mixed_source_catalog(&g, &derivation, &catalog).unwrap();
    // The same trial restricted to the level X = true.
    let mut regimes = catalog.regimes.to_vec();
    regimes[0].intervention_values =
        Arc::from([InterventionAssignment { variable: vid(X), value: Value::Bool(true) }]);
    let restricted = EvidenceCatalog::try_new(
        catalog.environments.to_vec(),
        regimes,
        catalog.bindings.to_vec(),
        None,
    )
    .unwrap();
    let decision =
        decide_mixed_source(&g, &query(Y, X), &restricted, MIXED_SOURCE_DEFAULT_LIMITS, &ctx)
            .unwrap();
    let MixedSourceDecision::NotCertified(inspection) = decision else {
        panic!("a restricted trial identifies nothing symbolically: {decision:?}");
    };
    assert_eq!(inspection.exclusions[0].reason, "restricted_levels");
    // A proof from the family refuses to bind to the restricted catalog.
    let refused = bind_mixed_source_catalog(&g, &derivation, &restricted).unwrap_err().to_string();
    assert!(
        refused.contains(antecedent_core::reason_details::mixed_search::INVALID_DERIVATION),
        "{refused}"
    );
    // Executing the family's plan on the restricted level's law alone evaluates that
    // level and refuses the level that was never measured.
    let only_true = Data::try_new(
        data.laws()
            .iter()
            .filter(|law| {
                law.interventions().iter().all(|a| a.value == antecedent_core::Value::Bool(true))
            })
            .cloned()
            .collect::<Vec<_>>(),
        4096,
    )
    .unwrap();
    let evaluate = |level: bool| {
        evaluate_exact_mixed_source(
            &functional,
            only_true.clone(),
            request(X, level),
            ExactEvaluationLimits::default(),
            &ctx,
        )
    };
    assert!(evaluate(true).is_ok());
    let refused = evaluate(false).unwrap_err().to_string();
    assert!(refused.contains("missing_exact_provider in population target regime"), "{refused}");
    assert!(refused.contains("Bool(false)"), "the not_measured level is named: {refused}");
}

