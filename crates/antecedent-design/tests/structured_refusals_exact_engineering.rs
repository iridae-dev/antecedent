//! Engineering tests of the surface `structured_refusals_exact.rs` covers. `structured_refusals_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{ExternalTrustState, QuantityRole, ScientificQuantity};
use antecedent_core::SupportStatus;
use antecedent_design::composition_boundary::{
    BoundaryError, DecisionInput, SupportPolicy,
    TrustEvidence, TrustRequirement, evaluate_with_support,
};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::{MeanEstimate, MeanSource};

fn q(regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn grid() -> DecisionInput {
    let coordinates = [("do(a=0)", 1.0), ("do(a=1)", 3.0), ("do(a=2)", 4.0)];
    DecisionInput::from_mean_source(
        "grid",
        MeanSource {
            coordinates: coordinates.iter().map(|(r, _)| q(r)).collect(),
            means: coordinates.iter().map(|(_, m)| *m).collect(),
            provider_id: "lab".into(),
            snapshot_id: "snap-grid".into(),
            causal_contract_id: "checked-contract".into(),
            rng_id: "none:mean_grid".into(),
            estimate: MeanEstimate::Frequentist,
        },
        &[
            SupportStatus::Supported,
            SupportStatus::OutsideEmpiricalSupport,
            SupportStatus::Supported,
        ],
        &TrustEvidence::External(ExternalTrustState::ExternallyAttested { attestor: "lab".into() }),
        TrustRequirement::Unrestricted,
    )
    .unwrap()
}

fn affine() -> UtilityExpr {
    UtilityExpr::difference(
        UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(2.0)),
        UtilityExpr::Const(1.0),
    )
}

fn contract() -> DecisionContract {
    let action = |id: &str, regime: &str, utility: UtilityExpr| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![q(regime)],
        utility,
    };
    DecisionContract {
        actions: vec![
            action("wait", "do(a=0)", affine()),
            action("treat", "do(a=1)", affine()),
            action("extend", "do(a=2)", affine()),
            action("ghost", "do(a=9)", affine()),
            action(
                "square",
                "do(a=2)",
                UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(0)),
            ),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

#[test]
fn requiring_every_action_refuses_with_exactly_the_three_unscored_actions_named() {
    let error =
        evaluate_with_support(&contract(), &[grid()], &SupportPolicy::require_all()).unwrap_err();
    assert_eq!(
        error,
        BoundaryError::UnsupportedActions {
            actions: vec!["treat".into(), "ghost".into(), "square".into()]
        }
    );
    let refusal = error.to_refusal();
    assert_eq!(refusal.stage, "compose");
    assert_eq!(refusal.code, "decision_contract_unsatisfied");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::composition_boundary::UNSUPPORTED_ACTION_NOT_COMPARABLE
    );
    assert_eq!(refusal.offending.as_deref(), Some("treat,ghost,square"));
    assert!(refusal.remedy.is_some());
    assert_eq!(refusal.validate(), Ok(()));
}
