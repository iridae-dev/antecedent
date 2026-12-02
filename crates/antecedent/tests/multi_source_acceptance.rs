//! The multi-source acceptance story through the Rust facades.
//!
//! This is the Rust half of `python/tests/test_multi_source_acceptance.py`, with the same hand
//! derivation, so both surfaces assert the same numbers. Program: outcome `y` (mmHg) under
//! `do(a = d)` for `d` in `{0, 1, 2}` mg in the `target` population. Sources: a native mean
//! response `N`, an attested point-mean study `E1` and a second study `E2` that is bound as
//! point means and carries two equally likely aligned joint draws.
//!
//! Mean grids `(m0, m1, m2)`: `N = (2, 4, 6)` with dose 2 outside empirical support (withheld),
//! `E1 = (1, 3, 5.5)`, `E2 = (2, 3.5, 5)` (the means of its two joint rows). Actions: `wait` is
//! worth `m0`, `treat` is `m1 - 1` and `extend` is `m2 - 3`.
//!
//! * `N` alone: wait 2, treat `4 - 1 = 3`, extend unsupported (no coordinate), so treat.
//! * `N` then `E1`: wait 2 (N), treat 3 (N), extend `5.5 - 3 = 2.5` (E1): treat is uniquely
//!   optimal at 3 and no regret or EVPI exists across sources.
//!
//! `E2` rows `(y0, y1, y2, theta)`: `(2, 6, 3, 1/4)` and `(2, 1, 7, 3/4)`, so the per-row
//! utilities are `(2, 5, 0)` and `(2, 0, 4)`. `E[U] = (2, 2.5, 2)`, `E[max U] = (5 + 4) / 2 = 4.5`
//! and `EVPI = 4.5 - 2.5 = 2`. Expected regrets: wait `(3 + 2) / 2 = 2.5`, treat
//! `(0 + 4) / 2 = 2`, extend `(5 + 0) / 2 = 2.5`. `P(U_treat >= 5) = 1/2`; the 3/4-quantile of
//! `U_treat` over `{0, 5}` is 5 (`F(0) = 1/2 < 3/4`). With dose 2 masked unsupported only wait and
//! treat are scored: `E[max(2, U_treat)] = (5 + 2) / 2 = 3.5`, `EVPI = 3.5 - 2.5 = 1`.
//!
//! Study ranking. The follow-up decision bets on the response rate `theta` (the law's state
//! column, prior draws `{1/4, 3/4}`): abstain pays 0 and bet pays `theta - 1/2`, both worth 0
//! now, and `EVPI = E[max(0, theta - 1/2)] = (0 + 1/4) / 2 = 1/8`. Two Bernoulli trials give
//! `P(k) = (10, 12, 10) / 32` and `E[theta | k] = (0.3, 0.5, 0.7)`; only `k = 2` makes the bet
//! worth taking, so `EVSI = 10/32 * 0.2 = 1/16`. A native binomial signal and an equivalent
//! attested posterior share it; with study costs 0.02 and 0.05 the net values are `0.0425` and
//! `0.0125`.
//!
//! This component-level Rust fixture exercises semantic binding of a supplied native response.
//! The Python half additionally executes the original checked fit and retains its actual issued
//! authority. Combined recalculation acceptance separately counts real native and provider work.

use antecedent_contract::{ExternalTrustState, QuantityRole, ScientificQuantity};
use antecedent_core::SupportStatus;
use antecedent_design::composition_boundary::{
    ActionStatus, CoordinateIssue, DecisionInput, SupportPolicy, SupportedDecision, TrustEvidence,
    TrustRequirement, UnsupportedReason, evaluate_with_support,
};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::{Verdict, evaluate_contract};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

const CONTRACT: &str = "contract:c";
const LAW_ROWS: [[f64; 4]; 2] = [[2.0, 6.0, 3.0, 0.25], [2.0, 1.0, 7.0, 0.75]];

fn close(left: f64, right: f64) {
    assert!((left - right).abs() < 1e-9, "{left} != {right}");
}

// ---------------------------------------------------------------------- coordinates

fn quantity(dose: u32, functional: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: QuantityRole::Outcome,
        units: "mmHg".into(),
        population_id: "target".into(),
        regime_id: format!("do(a={dose})"),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn state_quantity() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "response_rate".into(),
        variable_name: "response_rate".into(),
        role: QuantityRole::Outcome,
        units: "dimensionless".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "state".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

// ------------------------------------------------------------------------- contracts

fn action(id: &str, dose: u32, functional: &str, utility: UtilityExpr) -> DecisionAction {
    DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![quantity(dose, functional)],
        utility,
    }
}

fn contract_of(actions: Vec<DecisionAction>, units: &str) -> DecisionContract {
    DecisionContract {
        actions,
        utility_units: units.into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

/// wait: `x0`; treat: `x0 - 1`; extend: `x0 - 3`, over `functional` coordinates.
fn contract(functional: &str) -> DecisionContract {
    let minus = |c: f64| UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(c));
    contract_of(
        vec![
            action("wait", 0, functional, UtilityExpr::Input(0)),
            action("treat", 1, functional, minus(1.0)),
            action("extend", 2, functional, minus(3.0)),
        ],
        "util",
    )
}

// ----------------------------------------------------------------------- native claim

fn attested(attestor: &str) -> TrustEvidence {
    TrustEvidence::External(ExternalTrustState::ExternallyAttested { attestor: attestor.into() })
}

// -------------------------------------------------------------------------- the law

fn law_columns() -> Vec<ScientificQuantity> {
    vec![quantity(0, "outcome"), quantity(1, "outcome"), quantity(2, "outcome"), state_quantity()]
}

fn law(provider: &str, snapshot: &str, mask: Option<Vec<bool>>) -> DistributionArtifact {
    let columns = law_columns();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: format!("study-{snapshot}"),
            provider_id: provider.into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: snapshot.into(),
            causal_contract_id: CONTRACT.into(),
        },
    )
    .unwrap();
    let draws: Vec<f64> = LAW_ROWS.iter().flatten().copied().collect();
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [2, 4],
            weights: None,
            supported: mask,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .unwrap()
}

/// The lab's stated support: every column of its law is supported. A lab law that states no
/// mask states no support, and is missing evidence on every coordinate.
fn stated() -> Vec<bool> {
    vec![true; 4]
}

fn lab_two_law_input(mask: Option<Vec<bool>>) -> DecisionInput {
    DecisionInput::from_distribution_artifact(
        "e2law",
        &law("lab-2", "snap-e2", mask),
        &attested("lab-2"),
        TrustRequirement::Unrestricted,
    )
    .unwrap()
}

fn law_contract() -> DecisionContract {
    contract("outcome")
}

fn compare(contract: &DecisionContract, inputs: &[DecisionInput]) -> SupportedDecision {
    evaluate_with_support(contract, inputs, &SupportPolicy::compare_supported()).unwrap()
}

// ----------------------------------------------------------- tests: the native claim

// ------------------------------------------------- tests: per-action support

// ----------------------------------------------- tests: the joint-law decision

#[test]
fn acceptance_the_joint_law_decision_matches_the_hand_derived_values() {
    antecedent::evidence_unit!("capability", "composition.multi_source");
    let artifact = law("lab-2", "snap-e2", None);
    let result = evaluate_contract(&law_contract(), &artifact).unwrap();
    close(result.actions[0].expected_utility, 2.0);
    close(result.actions[1].expected_utility, f64::midpoint(5.0, 0.0));
    close(result.actions[2].expected_utility, f64::midpoint(0.0, 4.0));
    assert_eq!(result.verdict, Verdict::UniquelyOptimal("treat".into()));
    close(result.evpi.unwrap(), 4.5 - 2.5);
    close(result.actions[0].expected_regret.unwrap(), 2.5);
    close(result.actions[1].expected_regret.unwrap(), 2.0);
    close(result.actions[2].expected_regret.unwrap(), 2.5);

    let composed = compare(&law_contract(), &[lab_two_law_input(Some(stated()))]);
    close(composed.evpi.unwrap(), 2.0);
    assert_eq!(composed.results.len(), 1);

    // With dose 2 masked unsupported only wait and treat are scored: E[max] = 3.5.
    let masked =
        compare(&law_contract(), &[lab_two_law_input(Some(vec![true, true, false, true]))]);
    assert_eq!(
        masked.dispositions[2].status,
        ActionStatus::Unsupported {
            reasons: vec![UnsupportedReason {
                input_id: "e2law".into(),
                coordinate: 0,
                issue: CoordinateIssue::BelowSupport(SupportStatus::OutsideEmpiricalSupport),
            }],
        }
    );
    close(masked.evpi.unwrap(), 3.5 - 2.5);

    // A law that states no mask, from a lab that only attests it, states no support: every
    // action rests on missing evidence and none is scored as supported.
    let unstated = compare(&law_contract(), &[lab_two_law_input(None)]);
    for disposition in &unstated.dispositions {
        let ActionStatus::Unsupported { reasons } = &disposition.status else {
            panic!("an unstated coordinate is never supported: {:?}", disposition.status);
        };
        assert!(
            reasons.iter().all(|reason| reason.issue
                == CoordinateIssue::BelowSupport(SupportStatus::MissingEvidence))
        );
    }
}

// ----------------------------------------------------- tests: overlapping evidence

// ------------------------------------------------------------------ study ranking

// ------------------------------------------------------------------ the bundle
