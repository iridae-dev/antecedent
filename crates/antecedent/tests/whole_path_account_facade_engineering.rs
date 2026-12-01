//! Engineering tests of the surface `whole_path_account_facade.rs` covers. `whole_path_account_facade.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    reason = "the released direct seal is the path under test beside the compiled CrossWorldFiniteExecution route"
)]

use antecedent::analysis::cross_world_execution::{
    CrossWorldExecution, ExogenousInference, ExogenousVariable, FactualUnit,
    FiniteExecutionRequest, FiniteQuantity, FiniteScm, FiniteVariable, FiniteWorld, NoiseCoupling,
    UnitSampling, WorldAtom,
};
use antecedent_contract::RequestedReading;
use antecedent_core::ExecutionContext;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(11)
}

fn scm() -> FiniteScm {
    FiniteScm {
        population: "pop-a".to_owned(),
        history: "regime-1".to_owned(),
        exogenous: vec![
            ExogenousVariable { name: "u_x".to_owned(), pmf: vec![0.6, 0.4] },
            ExogenousVariable { name: "u_y".to_owned(), pmf: vec![0.2, 0.5, 0.1, 0.2] },
        ],
        variables: vec![
            FiniteVariable {
                name: "x".to_owned(),
                levels: 2,
                parents: vec![],
                exogenous: 0,
                table: vec![0, 1],
            },
            FiniteVariable {
                name: "y".to_owned(),
                levels: 2,
                parents: vec![0],
                exogenous: 1,
                table: vec![0, 0, 0, 1, 1, 0, 1, 1],
            },
        ],
    }
}

fn unit(id: &str, observed: &[(usize, u8)]) -> FactualUnit {
    FactualUnit { unit: id.to_owned(), observed: observed.to_vec() }
}

fn do_x(name: &str, level: u8) -> FiniteWorld {
    FiniteWorld { name: name.to_owned(), interventions: vec![(0, level)], routes: vec![] }
}

fn request(units: Vec<FactualUnit>) -> FiniteExecutionRequest {
    let scm = scm();
    FiniteExecutionRequest {
        evidence_history: scm.history.clone(),
        scm,
        units,
        worlds: vec![do_x("x0", 0), do_x("x1", 1)],
        quantity: FiniteQuantity::Probability(WorldAtom { world: 0, variable: 1, level: 0 }),
        coupling: NoiseCoupling::SharedAbducedExogenous,
        exogenous: ExogenousInference::ExactEnumeration,
        target_population: None,
        reading: RequestedReading::Point,
    }
}

fn three_units() -> FiniteExecutionRequest {
    request(vec![
        unit("case", &[(0, 1), (1, 1)]),
        unit("clean", &[(0, 0), (1, 0)]),
        unit("open", &[]),
    ])
}

#[test]
fn a_fresh_consumer_derives_the_same_account_from_the_artifact() {
    let sealed = CrossWorldExecution::seal(&three_units(), &ctx()).unwrap();
    let account = sealed.whole_path_uncertainty(UnitSampling::FixedUnits, &ctx()).unwrap();
    assert_eq!(account.uncertainty().unit_mean_sampling_variance, None);

    let bytes = sealed.to_bytes("whole-path").unwrap();
    let consumed = CrossWorldExecution::consume(&bytes, Some(sealed.identity()), &ctx()).unwrap();
    let rederived = consumed.whole_path_uncertainty(UnitSampling::FixedUnits, &ctx()).unwrap();
    assert_eq!(rederived, account);
    account.verify_against(&consumed, &ctx()).unwrap();

    // The declared unit sampling is part of the account: another declaration is another
    // account, not a relabelled one.
    let sampled = consumed.whole_path_uncertainty(UnitSampling::IndependentSample, &ctx()).unwrap();
    assert_ne!(sampled.uncertainty().identity, account.uncertainty().identity);
}

#[test]
fn an_account_of_other_units_is_refused_rather_than_annotated() {
    let sealed = CrossWorldExecution::seal(&three_units(), &ctx()).unwrap();
    let account = sealed.whole_path_uncertainty(UnitSampling::IndependentSample, &ctx()).unwrap();
    // New factual evidence is new units and a new execution: the earlier account does
    // not describe it.
    let other = CrossWorldExecution::seal(
        &request(vec![unit("case", &[(0, 1), (1, 1)]), unit("clean", &[(0, 0), (1, 0)])]),
        &ctx(),
    )
    .unwrap();
    let error = account.verify_against(&other, &ctx()).unwrap_err();
    let refusal = error.refusal().unwrap();
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::cross_world_uncertainty::ACCOUNT_MISMATCH
    );
    assert_eq!(refusal.code, "invalid_argument");
    assert!(refusal.remedy.is_some());
}

#[test]
fn undeclared_unit_sampling_is_refused_with_its_remedy() {
    let sealed = CrossWorldExecution::seal(&three_units(), &ctx()).unwrap();
    let error = sealed.whole_path_uncertainty(UnitSampling::Undeclared, &ctx()).unwrap_err();
    let refusal = error.refusal().unwrap();
    assert_eq!(refusal.code, "sampling_dependence_unknown");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::cross_world_uncertainty::UNIT_SAMPLING_UNDECLARED
    );
    assert!(refusal.remedy.is_some());
}
