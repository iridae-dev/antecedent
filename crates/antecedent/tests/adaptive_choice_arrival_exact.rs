//! The posterior of an adaptive choice experiment, derived by hand on a three-point grid.
//!
//! Two profiles are compared in a single task. The weight of the first profile is one of 1/4,
//! 2/4 and 3/4 with flat prior mass. Three respondents choose the first profile, the first
//! profile and the second profile. The likelihood of the first profile's weight w is
//! w * w * (1 - w), which is 3/64, 1/8 and 9/64 at the three points. These sum to 5/16, so the
//! posterior masses are 0.15, 0.4 and 0.45 and the posterior mean weights are 0.575 and 0.425.
//! The selection rule has one admissible task at every step, so it adds no weight-dependent
//! factor.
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

fn plan() -> AdaptiveChoicePlan {
    let quantity = |profile: &str| {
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
    };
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
