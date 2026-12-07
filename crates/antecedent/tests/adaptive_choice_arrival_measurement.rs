//! Adaptive choice experiment posterior.
//!
//! Two profiles, one task and responses (first, first, second) on the grid 1/4, 2/4, 3/4 give
//! posterior masses 0.15, 0.4 and 0.45 and mean weights 0.575 and 0.425.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::adaptive_choice_arrival::{
    AdaptiveChoicePlan, ChoiceGridPrior, ChoiceProfile, ChoiceSelectionKind, ChoiceSelectionRule,
    ChoiceStopping, adaptive_choice_posterior,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_io::RetainedArtifactIdentity;
use antecedent_io::quantity_wire::ScientificQuantityWire;
use serde_json::json;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;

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

fn returned() -> Vec<f64> {
    let rows: Vec<_> = [0, 0, 1]
        .iter()
        .enumerate()
        .map(
            |(i, c)| json!({"participant": format!("p{i}"), "position": 0, "task": 0, "chosen": c}),
        )
        .collect();
    let bytes =
        serde_json::to_vec(&json!({"participants": ["p0", "p1", "p2"], "rows": rows})).unwrap();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    let posterior =
        adaptive_choice_posterior(&bytes, &retained, &plan(), &ExecutionContext::for_tests(3))
            .unwrap();
    let mut values = posterior.weights;
    values.extend(posterior.means);
    values
}

#[doc = "antecedent-measurement-group 2699 once"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_choice_arrival adaptive_choice_arrival.1 cov.adaptive_choice_arrival.not_applicable.bayesian.none.l95.posterior_matches_hand_enumeration.v2_validation_not_applicable.profile_weights"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn posterior_matches_hand_enumeration() {
    let test = "posterior_matches_hand_enumeration";
    let unit = "design_based.adaptive_choice_arrival";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "three_respondent_two_profile_grid", interval: "none" },
        LEVEL,
    )
    .labelled("profile_weights")
    .measures("capability", unit)
    .for_product("adaptive_choice_arrival.1");
    let construction = Construction {
        query: "AdaptiveChoiceArrival".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Bayesian".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: "luce_grid_enumeration_v1".into(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: 3,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for values in map_replicates(1, |_| returned()) {
        let expected = [0.15, 0.4, 0.45, 0.575, 0.425];
        let matched = values.len() == expected.len()
            && values.iter().zip(expected).all(|(got, want)| (got - want).abs() <= 1e-12);
        assert!(matched, "profile weights: {values:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&values, matched);
    }
    tally.assert_exact_fixture("within_1e-12_of_the_profile_weights");
}
