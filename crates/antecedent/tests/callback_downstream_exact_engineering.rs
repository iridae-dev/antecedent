//! Engineering tests of the surface `callback_downstream_exact.rs` covers. `callback_downstream_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use antecedent::analysis::provider_callbacks::{
    CallbackContext, CallbackDeclaration, CallbackDependency, CallbackExecutionPolicy,
    CallbackFailure, CallbackInput, CallbackKind, CallbackOperation, CallbackOutcome,
    CallbackOutput, CallbackQuery, CallbackRequest, CallbackSession, CallbackTrust,
    DependencyDeclaration, DependencyKind, FnCallback, InputSupplier, ReplayContract,
    ValidatedOutput, check_claim_to_callback, consume_callback_result, export_callback_result,
    forecast_law_from_sample,
};
use antecedent_contract::evidence_ledger::SourceId;
use antecedent_contract::interface_contract::{
    CalibrationStatus, ContractOperation, EvidenceBasis, InterfaceContract, ProducedPort,
    SupportDomain,
};
use antecedent_contract::{
    DistributionMeaning, ProviderObjectIdentity, QuantityRole, ScientificQuantity,
};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_validate::predictive_assessment::{
    EnsembleCrpsForm, ForecastLaw, Outcome, ScoreKind, score_case,
};

fn near(actual: f64, expected: f64, what: &str) {
    assert!((actual - expected).abs() <= 1e-12, "{what}: {actual} vs {expected}");
}

fn quantity(population: &str, regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "schema:count".into(),
        variable_name: "count".into(),
        role: QuantityRole::Outcome,
        units: "events".into(),
        population_id: population.into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn identity(version: &str) -> ProviderObjectIdentity {
    ProviderObjectIdentity {
        provider_id: "lab".into(),
        object_id: "counts".into(),
        version_id: version.into(),
        snapshot_id: "snap-1".into(),
        request_id: "req-1".into(),
    }
}

fn declaration(
    replay: ReplayContract,
    operations: &[CallbackOperation],
    dependencies: DependencyDeclaration,
    trust: CallbackTrust,
) -> CallbackDeclaration {
    CallbackDeclaration {
        component: "count_law".into(),
        kind: CallbackKind::Law,
        identity: identity("1.0"),
        quantity: quantity("trial", "do(a=1)"),
        semantic_identity: "estimand:count_law".into(),
        meaning: DistributionMeaning::InterventionalPredictive,
        support: SupportDomain::Real,
        operations: operations.iter().copied().collect(),
        update: None,
        inputs: Vec::new(),
        dependencies,
        replay,
        trust,
        evidence: EvidenceBasis::Declared(BTreeSet::new()),
    }
}

fn complete() -> DependencyDeclaration {
    DependencyDeclaration::Complete(vec![CallbackDependency::new(
        DependencyKind::Model,
        "table",
        "counts-v1",
    )])
}

fn attested() -> CallbackTrust {
    CallbackTrust::ExternallyAttested { attestor: "lab".into() }
}

fn sampler() -> CallbackDeclaration {
    declaration(
        ReplayContract::SeededStochastic { stream_id: "counts".into() },
        &[CallbackOperation::Mean, CallbackOperation::Sample],
        complete(),
        attested(),
    )
}

/// A provider whose sample is always `fixed`, whatever the stream.
fn fixed_provider(
    version: &str,
    fixed: &'static [f64],
    calls: Rc<Cell<u64>>,
) -> FnCallback<
    impl FnMut(&CallbackQuery, &mut CallbackContext<'_>) -> Result<CallbackOutput, CallbackFailure>,
> {
    FnCallback::new(identity(version), move |query, _| {
        calls.set(calls.get() + 1);
        match query {
            CallbackQuery::Sample { draws } => {
                Ok(CallbackOutput::Sample { draws: fixed[..*draws as usize].to_vec() })
            }
            _ => Err(CallbackFailure::new("sample only")),
        }
    })
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(42)
}

fn no_inputs() -> BTreeMap<String, ValidatedOutput> {
    BTreeMap::new()
}

fn crps(law: &ForecastLaw, y: f64, form: EnsembleCrpsForm) -> f64 {
    score_case(ScoreKind::Crps, form, law, &Outcome::Real(y)).expect("scores")
}

fn law_of(outcome: &CallbackOutcome) -> ForecastLaw {
    let CallbackOutcome::Computed { output, .. } = outcome else { panic!("a computed result") };
    forecast_law_from_sample(output).expect("a sample")
}

/// Two providers answered the same sample request, one with {0, 1, 1, 4} and one with
/// {2, 2, 2, 2}. Observing y = 2, the constant sample has CRPS 0 (all mass at the outcome), and
/// the spread one 3/4, so after export and consumption the constant provider ranks first; at
/// y = 5 the constant sample scores |2 - 5| = 3 against 11/4 and the ranking reverses.
#[test]
fn consumed_results_rank_providers_by_their_hand_scores() {
    const SPREAD: &[f64] = &[0.0, 1.0, 1.0, 4.0];
    const CONSTANT: &[f64] = &[2.0, 2.0, 2.0, 2.0];
    let mut laws = Vec::new();
    for (fixed, version) in [(SPREAD, "1.0"), (CONSTANT, "2.0")] {
        let mut declaration = sampler();
        declaration.identity = identity(version);
        let mut provider = fixed_provider(version, fixed, Rc::new(Cell::new(0)));
        let mut session = CallbackSession::new();
        session
            .execute(
                &mut provider,
                &declaration,
                &CallbackRequest::new(CallbackQuery::Sample { draws: 4 }, 1),
                &no_inputs(),
                &CallbackExecutionPolicy::default(),
                &ctx(),
            )
            .expect("executes");
        let bytes = export_callback_result(&session.history()[0], "result").expect("export");
        let artifact = consume_callback_result(&bytes, None).expect("consumes");
        laws.push(law_of(&artifact.record().outcome));
    }
    let score = |law: &ForecastLaw, y| crps(law, y, EnsembleCrpsForm::EmpiricalLaw);
    near(score(&laws[0], 2.0), 0.75, "spread at 2");
    near(score(&laws[1], 2.0), 0.0, "constant at 2");
    near(score(&laws[0], 5.0), 2.75, "spread at 5");
    near(score(&laws[1], 5.0), 3.0, "constant at 5");
    assert!(score(&laws[1], 2.0) < score(&laws[0], 2.0));
    assert!(score(&laws[0], 5.0) < score(&laws[1], 5.0));
}

fn transport_consumer(population: &str) -> InterfaceContract {
    use antecedent_contract::interface_contract::ConsumedPort;
    InterfaceContract {
        component: "transport_source".into(),
        produces: vec![],
        consumes: vec![
            ConsumedPort::new(
                "source_law",
                quantity(population, "do(a=1)"),
                "estimand:count_law",
                SupportDomain::Real,
                [ContractOperation::Draws],
            )
            .with_uncertainty(DistributionMeaning::InterventionalPredictive),
        ],
    }
}

/// A callback connected to a consumer produces a sample that the assessment scores as its
/// empirical law. Draws {2, 2, 3, 5} scored at y = 3: `(1+1+0+2)/4 - 20/32 = 1 - 5/8 = 3/8`
/// (ordered pairs: 2 * (0+1+3+1+3+2) = 20). The integral of `(F(t) - 1{t >= 3})^2` agrees: F is
/// 1/2 on [2,3), contributing 1/4, and 3/4 on [3,5) against the step, contributing 2 * 1/16.
#[test]
fn an_executed_consumer_route_yields_the_hand_scored_empirical_law() {
    const DRAWS: &[f64] = &[2.0, 2.0, 3.0, 5.0];
    let calls = Rc::new(Cell::new(0));
    let mut provider = fixed_provider("1.0", DRAWS, Rc::clone(&calls));
    let mut session = CallbackSession::new();
    let (connection, execution) = session
        .execute_for_consumer(
            &mut provider,
            &sampler(),
            &transport_consumer("trial"),
            "source_law",
            &CallbackRequest::new(CallbackQuery::Sample { draws: 4 }, 1),
            &no_inputs(),
            &CallbackExecutionPolicy::default(),
            &ctx(),
        )
        .expect("connected and executed");
    assert_eq!(
        connection.operations,
        [ContractOperation::Draws].into_iter().collect::<BTreeSet<_>>()
    );
    let law = forecast_law_from_sample(&execution.output).expect("a sample");
    near(crps(&law, 3.0, EnsembleCrpsForm::EmpiricalLaw), 0.375, "crps at 3");
    // The consumer for another population is refused and the provider is not entered again.
    let before = calls.get();
    assert!(
        session
            .execute_for_consumer(
                &mut provider,
                &sampler(),
                &transport_consumer("target"),
                "source_law",
                &CallbackRequest::new(CallbackQuery::Sample { draws: 4 }, 2),
                &no_inputs(),
                &CallbackExecutionPolicy::default(),
                &ctx(),
            )
            .is_err()
    );
    assert_eq!(calls.get(), before);
}

fn consuming_callback() -> CallbackDeclaration {
    let mut consumer = declaration(
        ReplayContract::DeterministicPure,
        &[CallbackOperation::Mean],
        complete(),
        attested(),
    );
    consumer.component = "external_consumer".into();
    consumer.inputs = vec![CallbackInput {
        name: "effect".into(),
        quantity: quantity("target", "do(a=1)"),
        semantic_identity: "estimand:effect".into(),
        support: SupportDomain::Real,
        operation: CallbackOperation::Mean,
        uncertainty: None,
        supplier: InputSupplier::External,
    }];
    consumer
}

fn claim(
    change: impl FnOnce(&mut ScientificQuantity, &mut String, &mut Vec<ContractOperation>),
    evidence: Option<usize>,
) -> InterfaceContract {
    let mut quantity = quantity("target", "do(a=1)");
    let mut semantic = "estimand:effect".to_owned();
    let mut operations = vec![ContractOperation::Mean];
    change(&mut quantity, &mut semantic, &mut operations);
    let mut port = ProducedPort::new("effect", quantity, semantic, SupportDomain::Real, operations)
        .with_calibration(CalibrationStatus::PointOnly);
    if let Some(count) = evidence {
        let sources = (0..count).map(|k| {
            SourceId::from_digest(SemanticDigest::from_bytes(
                [u8::try_from(k).expect("evidence count fits u8") + 1; 32],
            ))
        });
        port = port.with_evidence(sources);
    }
    InterfaceContract { component: "claim".into(), produces: vec![port], consumes: vec![] }
}

fn claim_details(producer: &InterfaceContract) -> Result<(), Vec<String>> {
    check_claim_to_callback(producer, "effect", &consuming_callback(), "effect")
        .map(|_| ())
        .map_err(|refusals| refusals.into_iter().map(|r| r.detail).collect())
}

/// A claim reaches a callback input exactly when the claim's port is the input's quantity,
/// offers its operation and declares its evidence. One field is changed at a time; the expected
/// refusal is the single matching detail, and a claim offering more operations or a narrower
/// support still connects.
#[test]
fn a_claim_reaches_a_callback_input_only_as_the_quantity_it_declares_with_evidence() {
    assert_eq!(claim_details(&claim(|_, _, _| {}, Some(1))), Ok(()));
    let cases: Vec<(&str, InterfaceContract, Vec<&str>)> = vec![
        (
            "population",
            claim(|q, _, _| q.population_id = "trial".into(), Some(1)),
            vec!["population_mismatch"],
        ),
        (
            "regime",
            claim(|q, _, _| q.regime_id = "do(a=0)".into(), Some(1)),
            vec!["regime_mismatch"],
        ),
        ("units", claim(|q, _, _| q.units = "kPa".into(), Some(1)), vec!["units_mismatch"]),
        (
            "semantic identity",
            claim(|_, s, _| *s = "estimand:other".into(), Some(1)),
            vec!["semantic_identity_mismatch"],
        ),
        (
            "operation",
            claim(|_, _, o| *o = vec![ContractOperation::Point], Some(1)),
            vec!["operation_unavailable"],
        ),
        ("undeclared evidence", claim(|_, _, _| {}, None), vec!["dependence_unknown"]),
        ("empty evidence", claim(|_, _, _| {}, Some(0)), vec!["dependence_unknown"]),
        (
            "two defects",
            claim(
                |q, _, _| {
                    q.population_id = "trial".into();
                    q.units = "kPa".into();
                },
                Some(1),
            ),
            vec!["units_mismatch", "population_mismatch"],
        ),
    ];
    for (label, producer, expected) in cases {
        let expected: Vec<String> =
            expected.into_iter().map(|d| format!("interface_contract.{d}")).collect();
        assert_eq!(claim_details(&producer), Err(expected), "{label}");
    }
    // More than needed is not a defect: extra operations, and two evidence sources.
    let richer =
        claim(|_, _, o| *o = vec![ContractOperation::Mean, ContractOperation::Point], Some(2));
    assert_eq!(claim_details(&richer), Ok(()));
}
