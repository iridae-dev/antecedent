//! Engineering tests of the surface `preference_decision_facade_truth.rs` covers. `preference_decision_facade_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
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
fn the_compiled_worst_case_of_expected_regret_has_the_hand_regret_margins() {
    let affine = P::difference(P::Attribute(0), P::product(P::Parameter(0), P::Attribute(1)));
    let result =
        certified(contract(affine, DecisionCriterion::ExpectedRegret, PreferencePolicy::Maximin));
    assert!(tight(bounds(&result, "A"), 0.0, 0.0, 1e-9), "{:?}", bounds(&result, "A"));
    assert!(tight(bounds(&result, "B"), 1.0, 4.0, 1e-9), "{:?}", bounds(&result, "B"));
    assert_eq!(result.verdict, CertifiedVerdict::WorstCaseChoice("A".into()));
}
