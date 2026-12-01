//! Exact verdicts across a preference set: hand-derived switch points, every preference
//! policy, measures, hard constraints, mean sources, degenerate sets and refusals.
//!
//! The standard law has `E[benefit, cost] = (10, 4)` under `A` and `(5.5, 1)` under `B`, and
//! the value is `benefit - w * cost`, so `v_A = 10 - 4w`, `v_B = 5.5 - w` and the switch point is
//! `w* = (c_B0 - c_A0) / (c_A1 - c_B1) = (5.5 - 10) / (-4 + 1) = 1.5`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ScientificQuantity;
use antecedent_design::decision_contract::{
    ActionKind, DecisionCriterion, StructuralPolicy,
};
use antecedent_design::preference_contract::{
    ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
};
use antecedent_design::preference_decision::{
    PreferenceDecisionError as E, PreferenceDecisionOptions,
    PreferenceDecisionResult, PreferenceMeasure, PreferenceVerdict, evaluate_preference_contract,
};
use antecedent_design::preference_model::{
    Attribute, PreferenceExpr as P, PreferenceParameter, PreferenceSet, ValueModel, shape,
};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;

mod common;

fn quantity(variable: &str, regime: &str, units: &str, functional: &str) -> ScientificQuantity {
    ScientificQuantity {
        units: units.into(),
        regime_id: regime.into(),
        functional_id: functional.into(),
        ..common::quantity(variable)
    }
}

fn regime(action: usize) -> String {
    format!("do(a={action})")
}

fn parameter(id: &str, lower: f64, upper: f64) -> PreferenceParameter {
    PreferenceParameter {
        id: id.into(),
        units: "events/usd".into(),
        lower,
        upper,
        assumption_id: format!("{id}-judgment"),
    }
}

fn attributes() -> Vec<Attribute> {
    vec![
        Attribute { id: "benefit".into(), units: "events".into() },
        Attribute { id: "cost".into(), units: "usd".into() },
    ]
}

fn model_with(parameters: Vec<PreferenceParameter>, value: P) -> ValueModel {
    ValueModel {
        attributes: attributes(),
        preferences: PreferenceSet::new(parameters, vec![]),
        value,
        utility_units: "events".into(),
    }
}

/// `benefit - w * cost`, `w` in `[lower, upper]`.
fn model(lower: f64, upper: f64) -> ValueModel {
    model_with(
        vec![parameter("w", lower, upper)],
        P::difference(shape::rate(0), P::product(P::Parameter(0), shape::rate(1))),
    )
}

/// Actions in the order given; action `a` reads every attribute under regime `do(a=a)`.
fn contract_for(
    model: ValueModel,
    ids: &[&str],
    functional: &str,
    policy: PreferencePolicy,
) -> PreferenceContract {
    let actions: Vec<PreferenceAction> = ids
        .iter()
        .enumerate()
        .map(|(a, id)| PreferenceAction {
            id: (*id).into(),
            kind: ActionKind::Intervention,
            inputs: model
                .attributes
                .iter()
                .map(|attribute| {
                    ActionInput::Quantity(quantity(
                        &attribute.id,
                        &regime(a),
                        &attribute.units,
                        functional,
                    ))
                })
                .collect(),
        })
        .collect();
    PreferenceContract {
        model,
        actions,
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
        preference_policy: policy,
    }
}

/// Joint draws: `arms[a][k]` holds the draws of attribute `k` under action `a`.
fn law(
    model: &ValueModel,
    arms: &[Vec<Vec<f64>>],
    weights: Option<Vec<f64>>,
) -> DistributionArtifact {
    let mut columns = Vec::new();
    for a in 0..arms.len() {
        for attribute in &model.attributes {
            columns.push(quantity(&attribute.id, &regime(a), &attribute.units, "outcome"));
        }
    }
    let n = arms[0][0].len();
    let mut draws = Vec::new();
    for i in 0..n {
        for arm in arms {
            for attribute in arm {
                draws.push(attribute[i]);
            }
        }
    }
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
    .unwrap();
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [n, columns.len()],
            weights,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .unwrap()
}

/// `A` and `B` on three weighted draws; `E[benefit, cost]` is `(10, 4)` and `(5.5, 1)`.
fn two_arms() -> Vec<Vec<Vec<f64>>> {
    vec![
        vec![vec![8.0, 12.0, 10.0], vec![3.0, 5.0, 4.0]],
        vec![vec![9.0, 5.0, 4.0], vec![1.0, 1.0, 1.0]],
    ]
}

fn weights() -> Vec<f64> {
    vec![1.0, 1.0, 2.0]
}

fn options() -> PreferenceDecisionOptions {
    PreferenceDecisionOptions::default()
}

fn evaluate(
    contract: &PreferenceContract,
    arms: &[Vec<Vec<f64>>],
    measure: Option<&PreferenceMeasure>,
) -> Result<PreferenceDecisionResult, E> {
    let source = law(&contract.model, arms, Some(weights()));
    evaluate_preference_contract(contract, &source, measure, options())
}

fn run(lower: f64, upper: f64, policy: PreferencePolicy) -> PreferenceDecisionResult {
    evaluate(&contract_for(model(lower, upper), &["A", "B"], "outcome", policy), &two_arms(), None)
        .unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
}

fn close_pair(got: Option<(f64, f64)>, want: (f64, f64)) -> bool {
    got.is_some_and(|(lo, hi)| close(lo, want.0) && close(hi, want.1))
}

#[test]
fn around_the_switch_point_the_choice_depends_on_the_preference() {
    let result = run(0.0, 3.0, PreferencePolicy::RequireInvariantBestAction);
    assert_eq!(
        result.verdict,
        PreferenceVerdict::PreferenceDependent { possibly_best: vec!["A".into(), "B".into()] }
    );
    assert_eq!(result.switches.len(), 1);
    let switch = &result.switches[0];
    assert_eq!((switch.first.as_str(), switch.second.as_str()), ("A", "B"));
    assert!(close(switch.margin_coefficients[0], 4.5));
    assert!(close(switch.margin_coefficients[1], -3.0));
    assert!(close(switch.margin_range.0, -4.5) && close(switch.margin_range.1, 4.5));
    // Witnesses lie on the right sides of w* = 1.5.
    assert!(switch.favours_first_at[0] < 1.5 && close(switch.favours_first_at[0], 0.0));
    assert!(switch.favours_second_at[0] > 1.5 && close(switch.favours_second_at[0], 3.0));
    assert!(result.actions.iter().all(|o| !o.necessarily_best));
    assert!(result.actions.iter().all(|o| o.dominated_by.is_empty()));
    assert_eq!(result.draw_share_best_everywhere, None);
    // The margin 4.5 - 3w depends on w alone and is zero at w = 1.5; A leads below it.
    let threshold = switch.threshold.as_ref().unwrap();
    assert_eq!(threshold.parameter_id, "w");
    assert!(close(threshold.value, 1.5));
    assert!(!threshold.first_leads_above);
    assert_eq!(result.parameter_ranges.len(), 1);
    assert!(close_pair(Some(result.parameter_ranges[0]), (0.0, 3.0)));
    assert_eq!(
        result.statement(),
        "The preferred action depends on the declared trade-offs: A leads when w is below 1.5 \
         and B leads above it; the admissible range of w is 0 to 3."
    );
}

#[test]
fn maximin_and_minimax_regret_match_hand_values() {
    // On [0, 2]: A in [2, 10], B in [3.5, 5.5]; regret of A is 3w - 4.5 at w = 2 (1.5),
    // regret of B is 4.5 - 3w at w = 0 (4.5).
    let maximin = run(0.0, 2.0, PreferencePolicy::Maximin);
    assert_eq!(maximin.verdict, PreferenceVerdict::WorstCaseChoice("B".into()));
    assert!(close_pair(maximin.actions[0].value_range, (2.0, 10.0)));
    assert!(close_pair(maximin.actions[1].value_range, (3.5, 5.5)));
    let regret = run(0.0, 2.0, PreferencePolicy::MinimaxRegret);
    assert_eq!(regret.verdict, PreferenceVerdict::MinimaxRegretChoice("A".into()));
    assert!(close(regret.actions[0].worst_case_regret.unwrap(), 1.5));
    assert!(close(regret.actions[1].worst_case_regret.unwrap(), 4.5));
    assert_eq!(
        maximin.statement(),
        "Action B has the best worst-case value over the admissible values of the declared \
         trade-offs."
    );
    assert_eq!(
        regret.statement(),
        "Action A has the smallest worst-case regret over the admissible values of the declared \
         trade-offs."
    );
    let report = run(0.0, 2.0, PreferencePolicy::ReportOnly);
    assert_eq!(report.verdict, PreferenceVerdict::ReportOnly);
    assert_eq!(
        report.statement(),
        "No action is chosen: the comparison across the declared trade-offs is reported only."
    );
    assert_eq!(report.switches, regret.switches);
    assert_eq!(report.actions, regret.actions);
}

