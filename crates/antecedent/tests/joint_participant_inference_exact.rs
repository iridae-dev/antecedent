//! Joint participant inference derived by hand on supports small enough to sum exactly.
//!
//! A Gaussian score with standard deviation 1 / sqrt(2 pi) has density exactly 1 at its mean and
//! exp(-pi) one mean-separation away, so every likelihood below is a closed form in 1/2, 3/4 and
//! exp(-pi). Supports A and B give the latent state probability 1/2 and 3/4. State and score
//! means are 0 and 1.
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::analysis::joint_participant_inference::{
    Field, Hierarchy, Observed, ParameterPoint, Projection, Request, Source, SourceRow, evaluate,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_io::quantity_wire::ScientificQuantityWire;

fn quantity() -> ScientificQuantityWire {
    ScientificQuantityWire::from(&ScientificQuantity {
        variable_id: "state".into(),
        variable_name: "State".into(),
        role: QuantityRole::Outcome,
        units: "probability".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "probability=1".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    })
}

fn sd() -> f64 {
    1.0 / (2.0 * std::f64::consts::PI).sqrt()
}

fn point(p_state: f64, scored: bool) -> ParameterPoint {
    ParameterPoint {
        parameters: vec![],
        cells: vec![1.0 - p_state, p_state],
        gaussians: if scored { vec![vec![[0.0, sd()], [1.0, sd()]]] } else { vec![] },
    }
}

fn request(scored: bool, sources: Vec<Source>, composition: &str) -> Request {
    let mut fields = vec![Field {
        id: "state".into(),
        role: "outcome".into(),
        kind: "categorical".into(),
        levels: vec!["0".into(), "1".into()],
        units: None,
    }];
    if scored {
        fields.push(Field {
            id: "score".into(),
            role: "outcome".into(),
            kind: "gaussian".into(),
            levels: vec![],
            units: Some("points".into()),
        });
    }
    Request {
        target_population: "target".into(),
        iid_assumption: "independent participants".into(),
        missingness_assumption: "the collection design fixes the recorded fields".into(),
        composition: composition.into(),
        disjoint_assumption: None,
        parameters: vec![],
        fields,
        sources,
        support: vec![point(0.5, scored), point(0.75, scored)],
        prior: vec![0.5, 0.5],
        hierarchy: None,
        projections: vec![Projection::Level { field: 0, level: 1, quantity: quantity() }],
    }
}

fn source(id: &str, family: &str, fields: Vec<usize>, rows: Vec<SourceRow>) -> Source {
    Source { id: id.into(), family: family.into(), namespace: "people".into(), fields, rows }
}

fn row(key: &str, group: Option<&str>, values: Vec<Option<Observed>>) -> SourceRow {
    SourceRow { key: key.into(), group: group.map(str::to_owned), values }
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn shared_participant_contributes_once_and_mixed_fields_match_the_closed_form() {
    antecedent::evidence_unit!("capability", "structural.joint_participant_inference_decision");
    let ctx = ExecutionContext::for_tests(0);
    // One person measured by a survey (score 0) and a behaviour log (state 1): the single joint
    // term is cell mass times exp(-pi), so the weights are 0.5 : 0.75 = 0.4 : 0.6.
    let shared = request(
        true,
        vec![
            source(
                "survey",
                "measurement_survey",
                vec![1],
                vec![row("p", None, vec![Some(Observed::Measure(0.0))])],
            ),
            source(
                "log",
                "behavioural_log",
                vec![0],
                vec![row("p", None, vec![Some(Observed::Level(1))])],
            ),
        ],
        "joint_participants",
    );
    let got = evaluate(&shared, &ctx).unwrap();
    assert_eq!(got.composition.participants, 1);
    assert_eq!(got.composition.contributions, 2);
    assert_eq!(got.composition.overlaps.len(), 1);
    assert_eq!(got.composition.overlaps[0].shared, 1);
    let weights = got.law.metadata().weights.as_ref().unwrap();
    assert!((weights[0] - 0.4).abs() < 1e-12 && (weights[1] - 0.6).abs() < 1e-12, "{weights:?}");
    assert!((got.law.draws()[0] - 0.5).abs() < 1e-12 && (got.law.draws()[1] - 0.75).abs() < 1e-12);
    // Counting the person once per source would give (0.5 + 0.5e) (0.5) : (0.25 + 0.75e) (0.75).
    let independent = request(true, shared.sources.clone(), "independent_sources");
    assert_eq!(
        evaluate(&independent, &ctx).unwrap_err().detail,
        antecedent_core::reason_details::joint_participant::INDEPENDENT_POOLING
    );
    // One participant with only the score: L = 1/2 + e/2 and 1/4 + 3e/4, normalised.
    let e = (-std::f64::consts::PI).exp();
    let scored = request(
        true,
        vec![source(
            "survey",
            "measurement_survey",
            vec![1],
            vec![row("q", None, vec![Some(Observed::Measure(0.0))])],
        )],
        "joint_participants",
    );
    let weights = evaluate(&scored, &ctx).unwrap().law.metadata().weights.clone().unwrap();
    let (a, b) = (0.5 + 0.5 * e, 0.25 + 0.75 * e);
    assert!((weights[0] - a / (a + b)).abs() < 1e-12 && (weights[1] - b / (a + b)).abs() < 1e-12);
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn hierarchy_integrates_group_parameters_to_the_hand_values() {
    antecedent::evidence_unit!("capability", "structural.joint_participant_inference_decision");
    let ctx = ExecutionContext::for_tests(0);
    // East observes state 1, west observes state 0. Population laws [1/2, 1/2] and [0, 1] give
    // group masses 0.625 x 0.375 and 0.75 x 0.25, so the hyperparameters weigh 5/9 and 4/9. The
    // east parameter then weighs 2/9 and 1/3 under the first and 4/9 under the second.
    let mut grouped = request(
        false,
        vec![source(
            "log",
            "behavioural_log",
            vec![0],
            vec![
                row("e", Some("east"), vec![Some(Observed::Level(1))]),
                row("w", Some("west"), vec![Some(Observed::Level(0))]),
            ],
        )],
        "joint_participants",
    );
    grouped.hierarchy = Some(Hierarchy {
        exchangeability_assumption: "regions are exchangeable draws from one population".into(),
        groups: vec!["east".into(), "west".into()],
        target_group: Some("east".into()),
        population: vec![vec![0.5, 0.5], vec![0.0, 1.0]],
    });
    let weights = evaluate(&grouped, &ctx).unwrap().law.metadata().weights.clone().unwrap();
    let expected = [2.0 / 9.0, 1.0 / 3.0, 0.0, 4.0 / 9.0];
    assert_eq!(weights.len(), 4);
    for (got, want) in weights.iter().zip(expected) {
        assert!((got - want).abs() < 1e-12, "{weights:?}");
    }
    // A new group is drawn from the population: 5/9 x [1/2, 1/2] and 4/9 x [0, 1].
    grouped.hierarchy.as_mut().unwrap().target_group = None;
    let fresh = evaluate(&grouped, &ctx).unwrap().law.metadata().weights.clone().unwrap();
    for (got, want) in fresh.iter().zip([5.0 / 18.0, 5.0 / 18.0, 0.0, 4.0 / 9.0]) {
        assert!((got - want).abs() < 1e-12, "{fresh:?}");
    }
}
