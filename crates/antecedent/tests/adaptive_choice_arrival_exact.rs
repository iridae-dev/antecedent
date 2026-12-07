//! The posterior of an adaptive choice experiment, derived by hand on a three-point grid.
//!
//! Two profiles are compared in a single task. The weight of the first profile is one of 1/4,
//! 2/4 and 3/4 with flat prior mass. Three respondents choose the first profile, the first
//! profile and the second profile. The likelihood of the first profile's weight w is
//! w * w * (1 - w), which is 3/64, 1/8 and 9/64 at the three points. These sum to 5/16, so the
//! posterior masses are 0.15, 0.4 and 0.45 and the posterior mean weights are 0.575 and 0.425.
//! The selection rule has one admissible task at every step, so it adds no weight-dependent
//! factor.
//!
//! A second derivation uses three profiles, three tasks and a randomized contested-first rule
//! with recorded selection probabilities; a third checks that a stopping rule that fires at the
//! first look is honoured.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::adaptive_choice_arrival::{
    AdaptiveChoicePlan, ChoiceGridPrior, ChoiceProfile, ChoiceSelectionKind, ChoiceSelectionRule,
    ChoiceStopping, adaptive_choice_posterior,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_io::RetainedArtifactIdentity;
use antecedent_io::quantity_wire::ScientificQuantityWire;
use serde_json::json;

fn quantity(profile: &str) -> ScientificQuantityWire {
    ScientificQuantityWire::from(&ScientificQuantity {
        variable_id: "choice_weight".into(),
        variable_name: "choice_weight".into(),
        role: QuantityRole::Outcome,
        units: "probability".into(),
        population_id: "respondents".into(),
        regime_id: format!("profile:{profile}"),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    })
}

fn plan() -> AdaptiveChoicePlan {
    AdaptiveChoicePlan {
        label: "pricing".into(),
        population: "respondents".into(),
        participant_namespace: "responses".into(),
        attributes: vec!["price".into()],
        profiles: vec![
            ChoiceProfile { id: "a".into(), levels: vec!["low".into()] },
            ChoiceProfile { id: "b".into(), levels: vec!["high".into()] },
        ],
        tasks: vec![vec![0, 1]],
        tasks_per_participant: 1,
        selection: ChoiceSelectionRule { kind: ChoiceSelectionKind::Balanced, exploration: 0.0 },
        stopping: ChoiceStopping { looks: vec![3], leader_margin: None },
        prior: ChoiceGridPrior { resolution: 4, concentration: vec![1.0, 1.0] },
        quantities: vec![quantity("a"), quantity("b")],
    }
}

fn log(chosen: [u32; 3]) -> Vec<u8> {
    let rows: Vec<_> = chosen
        .iter()
        .enumerate()
        .map(
            |(i, c)| json!({"participant": format!("p{i}"), "position": 0, "task": 0, "chosen": c}),
        )
        .collect();
    serde_json::to_vec(&json!({"participants": ["p0", "p1", "p2"], "rows": rows})).unwrap()
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn grid_posterior_matches_the_hand_enumeration() {
    antecedent::evidence_unit!("capability", "design_based.adaptive_choice_arrival");
    let bytes = log([0, 0, 1]);
    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    let posterior =
        adaptive_choice_posterior(&bytes, &retained, &plan(), &ExecutionContext::for_tests(3))
            .unwrap();
    assert_eq!(posterior.participants, 3);
    let weights = [0.15, 0.4, 0.45];
    assert_eq!(posterior.weights.len(), 3);
    for (got, want) in posterior.weights.iter().zip(weights) {
        assert!((got - want).abs() < 1e-12, "{:?}", posterior.weights);
    }
    let points = [0.25, 0.75, 0.5, 0.5, 0.75, 0.25];
    for (got, want) in posterior.points.iter().zip(points) {
        assert!((got - want).abs() < 1e-12, "{:?}", posterior.points);
    }
    assert!((posterior.means[0] - 0.575).abs() < 1e-12);
    assert!((posterior.means[1] - 0.425).abs() < 1e-12);
}

/// Three profiles in the tasks {0, 1}, {1, 2} and {0, 2}; one task per participant; the rule
/// picks the task whose profiles have the closest smoothed win rates with probability 0.7 and a
/// uniform task with probability 0.3. The three participants are shown task {1, 2} (profile 2
/// chosen), task {0, 2} (profile 0 chosen) and task {1, 2} (profile 1 chosen).
fn three_profile_plan() -> AdaptiveChoicePlan {
    AdaptiveChoicePlan {
        label: "pricing".into(),
        population: "respondents".into(),
        participant_namespace: "responses".into(),
        attributes: vec!["price".into()],
        profiles: vec![
            ChoiceProfile { id: "a".into(), levels: vec!["low".into()] },
            ChoiceProfile { id: "b".into(), levels: vec!["mid".into()] },
            ChoiceProfile { id: "c".into(), levels: vec!["high".into()] },
        ],
        tasks: vec![vec![0, 1], vec![1, 2], vec![0, 2]],
        tasks_per_participant: 1,
        selection: ChoiceSelectionRule {
            kind: ChoiceSelectionKind::ContestedFirst,
            exploration: 0.3,
        },
        stopping: ChoiceStopping { looks: vec![3], leader_margin: None },
        prior: ChoiceGridPrior { resolution: 4, concentration: vec![1.0; 3] },
        quantities: vec![quantity("a"), quantity("b"), quantity("c")],
    }
}

/// The recorded selection probabilities over the three tasks, greedy task first in probability.
fn selection(greedy: usize) -> serde_json::Value {
    let probability = |task: usize| if task == greedy { 0.8 } else { 0.1 };
    json!(
        (0..3)
            .map(|task| json!({"task": task, "probability": probability(task)}))
            .collect::<Vec<_>>()
    )
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn randomized_selection_terms_cancel_in_the_posterior() {
    antecedent::evidence_unit!("capability", "design_based.adaptive_choice_arrival");
    // Participant 0 sees no history, so every task is tied at spread zero and the lowest index
    // is the greedy task. After profile 2 wins {1, 2} the smoothed rates are 1/2, 1/3 and 2/3,
    // so task {0, 1} and task {0, 2} both have spread 1/6 and the lowest index stays greedy.
    // After profile 0 wins {0, 2} the rates are 2/3, 1/3 and 1/2, so task {1, 2} (1/6) is
    // strictly the closest and is the greedy task for participant 2.
    let rows = json!([
        {"participant": "p0", "position": 0, "task": 1, "chosen": 2, "selection": selection(0)},
        {"participant": "p1", "position": 0, "task": 2, "chosen": 0, "selection": selection(0)},
        {"participant": "p2", "position": 0, "task": 1, "chosen": 1, "selection": selection(1)},
    ]);
    let bytes =
        serde_json::to_vec(&json!({"participants": ["p0", "p1", "p2"], "rows": rows})).unwrap();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    let plan = three_profile_plan();
    let posterior =
        adaptive_choice_posterior(&bytes, &retained, &plan, &ExecutionContext::for_tests(3))
            .unwrap();
    assert_eq!(posterior.participants, 3);
    // Independent enumeration of the realized path. The weight grid is the three positive
    // compositions of four into three parts; each path probability carries the probability that
    // the recorded selection assigned to the shown task, which does not depend on the weights.
    let grid =
        [[1.0, 1.0, 2.0], [1.0, 2.0, 1.0], [2.0, 1.0, 1.0]].map(|k: [f64; 3]| k.map(|v| v / 4.0));
    let path = |w: &[f64; 3]| {
        let first = 0.1 * w[2] / (w[1] + w[2]);
        let second = 0.1 * w[0] / (w[0] + w[2]);
        let third = 0.8 * w[1] / (w[1] + w[2]);
        first * second * third
    };
    let total: f64 = grid.iter().map(path).sum();
    assert_eq!(posterior.weights.len(), 3);
    for (got, w) in posterior.weights.iter().zip(&grid) {
        assert!((got - path(w) / total).abs() < 1e-12, "{:?}", posterior.weights);
    }
    for (row, w) in posterior.points.chunks(3).zip(&grid) {
        for (got, want) in row.iter().zip(w) {
            assert!((got - want).abs() < 1e-12, "{:?}", posterior.points);
        }
    }
    for profile in 0..3 {
        let mean: f64 = grid.iter().map(|w| path(w) / total * w[profile]).sum();
        assert!((posterior.means[profile] - mean).abs() < 1e-12, "{:?}", posterior.means);
    }
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_stopping_rule_that_fires_at_the_first_look_is_honoured() {
    antecedent::evidence_unit!("capability", "design_based.adaptive_choice_arrival");
    // One participant answers the only task and chooses profile 0, so the smoothed win rates
    // are 2/3 and 1/3 and their difference 1/3 reaches the declared margin of 1/10 at the
    // first look. The posterior over weights k/4 is proportional to w0 / (w0 + w1) = w0.
    let plan = AdaptiveChoicePlan {
        stopping: ChoiceStopping { looks: vec![1, 3], leader_margin: Some(0.1) },
        ..plan()
    };
    let rows = json!([{"participant": "p0", "position": 0, "task": 0, "chosen": 0}]);
    let bytes = serde_json::to_vec(&json!({"participants": ["p0"], "rows": rows})).unwrap();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    let posterior =
        adaptive_choice_posterior(&bytes, &retained, &plan, &ExecutionContext::for_tests(3))
            .unwrap();
    assert_eq!(posterior.participants, 1);
    let grid = [0.25, 0.5, 0.75];
    let total: f64 = grid.iter().sum();
    for (got, w) in posterior.weights.iter().zip(grid) {
        assert!((got - w / total).abs() < 1e-12, "{:?}", posterior.weights);
    }
    let mean: f64 = grid.iter().map(|w| w * w / total).sum();
    assert!((posterior.means[0] - mean).abs() < 1e-12);
    // Enrolling past the firing look is refused.
    let rows = json!([
        {"participant": "p0", "position": 0, "task": 0, "chosen": 0},
        {"participant": "p1", "position": 0, "task": 0, "chosen": 0},
        {"participant": "p2", "position": 0, "task": 0, "chosen": 0},
    ]);
    let long =
        serde_json::to_vec(&json!({"participants": ["p0", "p1", "p2"], "rows": rows})).unwrap();
    let retained = RetainedArtifactIdentity::of_bytes(&long);
    let refused =
        adaptive_choice_posterior(&long, &retained, &plan, &ExecutionContext::for_tests(3))
            .unwrap_err();
    assert_eq!(refused.detail(), antecedent_core::reason_details::adaptive_choice::LATE_STOP);
}
