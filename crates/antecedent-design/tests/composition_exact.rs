//! Composition-boundary support policy on mean grids whose affine-utility values are computed
//! by hand: the utility is 2x - 1 of the mean x of each action's coordinate.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{ExternalTrustState, QuantityRole, ScientificQuantity};
use antecedent_core::SupportStatus;
use antecedent_design::composition_boundary::{
    ActionStatus, DecisionInput, SupportPolicy, SupportedVerdict, TrustEvidence,
    TrustRequirement, evaluate_with_support,
};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::{MeanEstimate, MeanSource, Verdict};

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12
}

fn q(regime: &str, functional: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn attested() -> TrustEvidence {
    TrustEvidence::External(ExternalTrustState::ExternallyAttested { attestor: "lab".into() })
}

fn mean_input(id: &str, coordinates: &[(&str, f64)], statuses: &[SupportStatus]) -> DecisionInput {
    DecisionInput::from_mean_source(
        id,
        MeanSource {
            coordinates: coordinates.iter().map(|(regime, _)| q(regime, "mean")).collect(),
            means: coordinates.iter().map(|(_, mean)| *mean).collect(),
            provider_id: "lab".into(),
            snapshot_id: format!("snap-{id}"),
            causal_contract_id: "checked-contract".into(),
            rng_id: "none:mean_grid".into(),
            estimate: MeanEstimate::Frequentist,
        },
        statuses,
        &attested(),
        TrustRequirement::Unrestricted,
    )
    .unwrap()
}

/// `2 * x0 - 1`.
fn affine() -> UtilityExpr {
    UtilityExpr::difference(
        UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(2.0)),
        UtilityExpr::Const(1.0),
    )
}

fn contract() -> DecisionContract {
    let action = |id: &str, regime: &str| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![q(regime, "mean")],
        utility: affine(),
    };
    DecisionContract {
        actions: vec![
            action("wait", "do(a=0)"),
            action("treat", "do(a=1)"),
            action("extend", "do(a=2)"),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

const STATUSES: [SupportStatus; 3] =
    [SupportStatus::Supported, SupportStatus::WeakOverlap, SupportStatus::Supported];

/// Means 1, 3 and 4 give the utilities 1, 5 and 7. With weak overlap not admitted the middle
/// action is left out and the comparison is between 1 and 7; admitting weak overlap scores all
/// three. Either way the best action is extend, with the hand utility 7.
#[test]
fn the_support_policy_decides_which_hand_utilities_are_compared() {
    let grid =
        || mean_input("grid", &[("do(a=0)", 1.0), ("do(a=1)", 3.0), ("do(a=2)", 4.0)], &STATUSES);

    let strict =
        evaluate_with_support(&contract(), &[grid()], &SupportPolicy::compare_supported()).unwrap();
    assert_eq!(strict.outcomes.len(), 2);
    assert!(near(strict.outcomes[0].expected_utility, 1.0));
    assert!(near(strict.outcomes[1].expected_utility, 7.0));
    assert_eq!(
        strict.verdict,
        SupportedVerdict::Compared(Verdict::UniquelyOptimal("extend".into()))
    );
    assert!(matches!(strict.dispositions[1].status, ActionStatus::Unsupported { .. }));

    let mut policy = SupportPolicy::compare_supported();
    policy.weakest_support = SupportStatus::WeakOverlap;
    let lenient = evaluate_with_support(&contract(), &[grid()], &policy).unwrap();
    assert_eq!(lenient.outcomes.len(), 3);
    let utilities: Vec<f64> = lenient.outcomes.iter().map(|o| o.expected_utility).collect();
    for (got, want) in utilities.iter().zip([1.0, 5.0, 7.0]) {
        assert!(near(*got, want), "{got} vs {want}");
    }
    assert_eq!(
        lenient.verdict,
        SupportedVerdict::Compared(Verdict::UniquelyOptimal("extend".into()))
    );
}

