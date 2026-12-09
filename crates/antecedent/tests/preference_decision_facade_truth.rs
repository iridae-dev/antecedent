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
use antecedent::analysis::claim_decision_programs::SuppliedClaimSet;
use antecedent::analysis::tradeoff_decision_programs::compile_tradeoff_structural_decision;
use antecedent::analysis::tradeoff_decision_programs::{
    CompiledTradeoffDecision, compile_tradeoff_decision,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_adapters::{ClaimProbability, SuppliedClaim};
use antecedent_design::decision_contract::{ActionKind, DecisionCriterion, StructuralPolicy};
use antecedent_design::decision_robustness::AtomSupport;
use antecedent_design::decision_structural::AtomEvidence;
use antecedent_design::preference_certified::{
    CertifiedOptions, CertifiedPreferenceResult, CertifiedVerdict,
};
use antecedent_design::preference_contract::{
    ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
};
use antecedent_design::preference_decision::{PreferenceVerdict, StructuralPreferenceVerdict};
use antecedent_design::preference_evaluation::StructuralPreferenceEvaluation;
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
    affine_law_scaled(1.0)
}

/// [`affine_law`] with `A`'s gain draws multiplied by `gain_scale`.
fn affine_law_scaled(gain_scale: f64) -> DistributionArtifact {
    let names = ["a_gain", "a_cost", "b_gain", "b_cost"];
    let rows: [[f64; 4]; 2] =
        [[9.0 * gain_scale, 3.0, 6.0, 0.0], [11.0 * gain_scale, 5.0, 6.0, 2.0]];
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
        certified: CertifiedOptions {
            max_boxes: Some(64),
            min_width_fraction: 0.0,
            tie_tolerance: 1e-9,
        },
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
    assert_eq!(support.unit(), "propagation_chain.tradeoff_certified_law_decision");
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
    antecedent::evidence_unit!("capability", "propagation_chain.tradeoff_certified_law_decision");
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

/// `value = x0 - w x1` on `w in [0, upper]`: the expectation is affine in `w`, so the exact
/// route answers.
fn linear_contract(upper: f64) -> PreferenceContract {
    let mut declared = contract(
        P::difference(P::Attribute(0), P::product(P::Parameter(0), P::Attribute(1))),
        DecisionCriterion::PosteriorExpectedUtility,
        PreferencePolicy::RequireInvariantBestAction,
    );
    declared.model.preferences = PreferenceSet::new(
        vec![PreferenceParameter {
            id: "w".into(),
            units: "u/u".into(),
            lower: 0.0,
            upper,
            assumption_id: "w-judgment".into(),
        }],
        vec![],
    );
    declared
}

/// Against the exact enumerated law of `affine_law`: `E[A] = (10, 4)` and `E[B] = (6, 1)`, so
/// `v_A - v_B = 4 - 3 w`. On `w in [0, 1]` the margin is at least 1 and A is necessarily best;
/// on `w in [0, 2]` it ranges over `[-2, 4]`, changes sign at `w = 4/3` and the choice depends on
/// the preference. Across two structures whose A-gain draws are scaled by 1 and 0.95 the margins
/// are `4 - 3 w` and `3.5 - 3 w`, both positive on `[0, 1]`, so A is best in the combination.
#[test]
fn the_compiled_exact_decision_publishes_the_hand_margin_switch_and_verdict() {
    antecedent::evidence_unit!("capability", "propagation_chain.tradeoff_law_decision");
    antecedent::evidence_unit!("capability", "propagation_chain.tradeoff_structural_decision");
    let options = PreferenceEvaluationOptions::default;
    let invariant = compile_tradeoff_decision(
        linear_contract(1.0),
        None,
        options(),
        ContractSource::Law(affine_law()),
        &ctx(),
    )
    .expect("the decision compiles");
    assert_eq!(invariant.route(), PreferenceRoute::Exact);
    assert_eq!(invariant.lowered().route(), "TradeoffLawDecision");
    let support = invariant.plan_view().unit_support().expect("bound to its capability record");
    assert_eq!(support.unit(), "propagation_chain.tradeoff_law_decision");
    let evaluation = invariant.execute(&ctx()).expect("the decision is published");
    let exact = evaluation.exact().expect("the exact route answered");
    assert_eq!(exact.verdict, PreferenceVerdict::NecessarilyBest("A".into()));

    let switching = compile_tradeoff_decision(
        linear_contract(2.0),
        None,
        options(),
        ContractSource::Law(affine_law()),
        &ctx(),
    )
    .expect("the decision compiles")
    .execute(&ctx())
    .expect("the decision is published");
    let exact = switching.exact().expect("the exact route answered");
    assert_eq!(
        exact.verdict,
        PreferenceVerdict::PreferenceDependent { possibly_best: vec!["A".into(), "B".into()] }
    );
    let switch = exact
        .switches
        .iter()
        .find(|s| s.first == "A" && s.second == "B")
        .expect("the switch between A and B");
    for (got, want) in switch.margin_coefficients.iter().zip([4.0, -3.0]) {
        assert!((got - want).abs() < 1e-9, "{:?}", switch.margin_coefficients);
    }
    assert!(
        (switch.margin_range.0 + 2.0).abs() < 1e-9 && (switch.margin_range.1 - 4.0).abs() < 1e-9
    );
    let threshold = switch.threshold.as_ref().expect("a single-parameter switch");
    assert!((threshold.value - 4.0 / 3.0).abs() < 1e-9, "{}", threshold.value);

    // Across structures.
    let structure = |id: &str, scale: f64| SuppliedClaim {
        id: id.into(),
        probability: ClaimProbability::Unspecified,
        evidence: AtomEvidence::Evaluated(Box::new(affine_law_scaled(scale))),
        support: AtomSupport::supported(),
    };
    let mut declared = linear_contract(1.0);
    declared.structural_policy = StructuralPolicy::RequireInvariantBestAction;
    let program = compile_tradeoff_structural_decision(
        declared,
        None,
        options(),
        SuppliedClaimSet::GraphDependent(vec![structure("g1", 1.0), structure("g2", 0.95)]),
        &ctx(),
    )
    .expect("the structural decision compiles");
    assert_eq!(program.lowered().route(), "TradeoffStructuralDecision");
    let StructuralPreferenceEvaluation::Exact(result) =
        program.execute(&ctx()).expect("the structural decision is published")
    else {
        panic!("the exact route answered");
    };
    assert_eq!(
        result.verdict,
        StructuralPreferenceVerdict::Combined(PreferenceVerdict::NecessarilyBest("A".into()))
    );
}
