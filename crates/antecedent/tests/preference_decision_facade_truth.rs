//! The certified preference decision through the facade's compiled trade-off program, against
//! the hand margins of `antecedent-design/tests/preference_certified.rs`.
//!
//! Two joint draws of (`a_gain`, `a_cost`, `b_gain`, `b_cost`): (9, 3, 6, 0) and (11, 5, 6, 2),
//! so `E[a_gain] = 10`, `E[a_cost] = 4`, `E[b_gain] = 6`, `E[b_cost] = 1`.
//!
//! * `value = x0 - w^2 x1` on `w in [0, 1]`: `w` is a shape parameter, so every policy compiles
//!   to the certified family. A's value is `10 - 4 w^2 in [6, 10]`, B's `6 - w^2 in [5, 6]`, and
//!   A beats B by `4 - 3 w^2 >= 1`, so A is necessarily best, the maximin and minimax-regret
//!   choice, and B's worst-case regret is 4.
//! * `value = x0 - w x1` with the expected-regret criterion and a maximin policy (the worst case
//!   of an expected regret, which only the certified route answers): per draw A is never behind
//!   (`A - B = 3 - 3 w` and `5 - 3 w`), so A's expected regret is 0 and B's `4 - 3 w in [1, 4]`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::claim_decision_programs::ContractSource;
use antecedent::analysis::tradeoff_decision_programs::{
    CompiledTradeoffDecision, compile_tradeoff_decision,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_contract::{ActionKind, DecisionCriterion, StructuralPolicy};
use antecedent_design::preference_certified::{
    CertifiedOptions, CertifiedPreferenceResult, CertifiedVerdict,
};
use antecedent_design::preference_contract::{
    ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
};
use antecedent_design::preference_evaluation::{
    PreferenceEvaluation, PreferenceEvaluationOptions, PreferenceRoute,
};
use antecedent_design::preference_model::{
    Attribute, PreferenceExpr as P, PreferenceParameter, PreferenceSet, ValueModel,
};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;

const UNITS: &str = "u";

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn quantity(name: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: UNITS.into(),
        population_id: "target".into(),
        regime_id: format!("do({name}=1)"),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

/// The exact two-draw joint law of the four action inputs.
fn affine_law() -> DistributionArtifact {
    let names = ["a_gain", "a_cost", "b_gain", "b_cost"];
    let rows: [[f64; 4]; 2] = [[9.0, 3.0, 6.0, 0.0], [11.0, 5.0, 6.0, 2.0]];
    let columns: Vec<ScientificQuantity> = names.iter().map(|name| quantity(name)).collect();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "enumerated".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration-1".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .expect("an identity");
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows.len(), names.len()],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        rows.iter().flatten().copied().collect(),
    )
    .expect("a law")
}

fn contract(
    value: P,
    criterion: DecisionCriterion,
    policy: PreferencePolicy,
) -> PreferenceContract {
    let action = |id: &str, gain: &str, cost: &str| PreferenceAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![ActionInput::Quantity(quantity(gain)), ActionInput::Quantity(quantity(cost))],
    };
    PreferenceContract {
        model: ValueModel {
            attributes: (0..2)
                .map(|k| Attribute { id: format!("x{k}"), units: UNITS.into() })
                .collect(),
            preferences: PreferenceSet::new(
                vec![PreferenceParameter {
                    id: "w".into(),
                    units: "u/u".into(),
                    lower: 0.0,
                    upper: 1.0,
                    assumption_id: "w-judgment".into(),
                }],
                vec![],
            ),
            value,
            utility_units: UNITS.into(),
        },
        actions: vec![action("A", "a_gain", "a_cost"), action("B", "b_gain", "b_cost")],
        criterion,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
        preference_policy: policy,
    }
}

fn certified(contract: PreferenceContract) -> CertifiedPreferenceResult {
    let options = PreferenceEvaluationOptions {
        certified: CertifiedOptions { max_boxes: 64, min_width_fraction: 0.0, tie_tolerance: 1e-9 },
        ..PreferenceEvaluationOptions::default()
    };
    let compiled = compile_tradeoff_decision(
        contract,
        None,
        options,
        ContractSource::Law(affine_law()),
        &ctx(),
    )
    .expect("the decision compiles");
    assert!(matches!(compiled, CompiledTradeoffDecision::Certified(_)));
    assert_eq!(compiled.route(), PreferenceRoute::Certified);
    let support = compiled.plan_view().unit_support().expect("bound to its capability record");
    assert_eq!(support.unit(), "preference_decision.certified");
    match compiled.execute(&ctx()).expect("the decision is published") {
        PreferenceEvaluation::Certified(result) => *result,
        PreferenceEvaluation::Exact(_) => panic!("the exact route answered"),
    }
}

/// Encloses `[lo, hi]` and is within `slack` of it.
fn tight(bounds: Option<(f64, f64)>, lo: f64, hi: f64, slack: f64) -> bool {
    bounds.is_some_and(|(l, h)| l <= lo && h >= hi && lo - l <= slack && h - hi <= slack)
}

fn bounds(result: &CertifiedPreferenceResult, id: &str) -> Option<(f64, f64)> {
    result.actions.iter().find(|a| a.id == id).and_then(|a| a.value_bounds)
}

#[test]
fn the_compiled_certified_decision_encloses_the_hand_margins_under_every_policy() {
    let squared = || {
        P::difference(
            P::Attribute(0),
            P::product(P::product(P::Parameter(0), P::Parameter(0)), P::Attribute(1)),
        )
    };
    let utility = DecisionCriterion::PosteriorExpectedUtility;
    let invariant =
        certified(contract(squared(), utility, PreferencePolicy::RequireInvariantBestAction));
    assert_eq!(invariant.verdict, CertifiedVerdict::NecessarilyBest("A".into()));
    assert!(tight(bounds(&invariant, "A"), 6.0, 10.0, 1e-9), "{:?}", bounds(&invariant, "A"));
    assert!(tight(bounds(&invariant, "B"), 5.0, 6.0, 1e-9), "{:?}", bounds(&invariant, "B"));
    let b_regret =
        invariant.actions.iter().find(|a| a.id == "B").and_then(|a| a.worst_case_regret_bounds);
    // B's regret is `4 - 3 w^2 in [1, 4]`, worst case 4 at `w = 0`. `w^2` enters both actions'
    // values, and the margin is enclosed on the symbolic difference of the two values, so the
    // shared term cancels: the declared box is decided at once and its margin enclosure tops out
    // at 4. The lower end is the margin at the box's corner `w = 0`, an attained regret. Both
    // ends equal the hand margin up to outward rounding.
    assert!(tight(b_regret, 4.0, 4.0, 1e-9), "{b_regret:?}");
    let maximin = certified(contract(squared(), utility, PreferencePolicy::Maximin));
    assert_eq!(maximin.verdict, CertifiedVerdict::WorstCaseChoice("A".into()));
    let regret = certified(contract(squared(), utility, PreferencePolicy::MinimaxRegret));
    assert_eq!(regret.verdict, CertifiedVerdict::MinimaxRegretChoice("A".into()));
}

#[test]
fn the_compiled_worst_case_of_expected_regret_has_the_hand_regret_margins() {
    let affine = P::difference(P::Attribute(0), P::product(P::Parameter(0), P::Attribute(1)));
    let result =
        certified(contract(affine, DecisionCriterion::ExpectedRegret, PreferencePolicy::Maximin));
    assert!(tight(bounds(&result, "A"), 0.0, 0.0, 1e-9), "{:?}", bounds(&result, "A"));
    assert!(tight(bounds(&result, "B"), 1.0, 4.0, 1e-9), "{:?}", bounds(&result, "B"));
    assert_eq!(result.verdict, CertifiedVerdict::WorstCaseChoice("A".into()));
}
