//! Fixed chain-decision fixtures.
//!
//! Predictive rows 1, 2, 3, 4. Promote squares them and hold leaves them, so
//! the finite-law means are 7.5 and 2.5. The robust chain adds a shift in
//! `[0, 1]` to traffic rows 1, 2, 3: publish stays in `[2, 3]` and wait, which
//! subtracts 10, stays in `[-8, -7]`, so publish dominates.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::{
    PropagationChain, compile_chain_decision, compile_chain_robust_decision,
};
use antecedent_contract::propagation_chain::{
    ChainReading, LawMeaning, StageKind, TableConstruction,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, HardConstraint,
    StructuralPolicy, UtilityExpr,
};
use antecedent_io::propagation_chain_record::{
    ChainCoefficientWire, ChainOpWire, ChainSourceWire, ChainStageWire,
};
use antecedent_io::quantity_wire::ScientificQuantityWire;
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn outcome(variable_id: &str, variable: &str, functional: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable_id.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: "count".into(),
        population_id: "game-a".into(),
        regime_id: "declared-traffic".into(),
        horizon: 7,
        functional_id: functional.into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
fn score(
    test: &'static str,
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[(f64, f64)],
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, LEVEL)
        .labelled(label)
        .measures("capability", unit)
        .for_product(product);
    let construction = Construction {
        query: query.into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    {
        let returned = compute();
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
}

#[doc = "antecedent-measurement-group 2015 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.chain_decision composition.chain_decision.product.1 cov.chain_decision.not_applicable.frequentist.none.l95.chain_decision_matches_the_fixture.v2_validation_not_applicable.finite_sum"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn chain_decision_matches_the_fixture() {
    let truth = [(7.5, 1e-12), (2.5, 1e-12)];
    score(
        "chain_decision_matches_the_fixture",
        "finite_sum",
        "propagation_chain.chain_decision",
        "composition.chain_decision.product.1",
        "predictive_rows_1_2_3_4",
        "ChainDecision",
        4,
        || {
            let quantity = outcome("steam:wishlists", "wishlists", "outcome");
            let draft = PropagationChain::draft(
                TableConstruction::JointDraws,
                ChainReading::Predictive,
                "wishlists",
                vec![ChainSourceWire::draws(
                    "incoming",
                    LawMeaning::Predictive,
                    "joint:game-a",
                    &[1.0, 2.0, 3.0, 4.0],
                )],
                vec![ChainStageWire::new(
                    "wishlists",
                    StageKind::DerivedQuantity,
                    &["incoming"],
                    ChainOpWire::affine(
                        ChainCoefficientWire::fixed(1.0),
                        ChainCoefficientWire::fixed(0.0),
                    ),
                )],
            )
            .with_output_quantity(ScientificQuantityWire::from(&quantity));
            let contract = DecisionContract {
                actions: vec![
                    DecisionAction {
                        id: "promote".into(),
                        kind: ActionKind::External,
                        inputs: vec![quantity.clone()],
                        utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(0)),
                    },
                    DecisionAction {
                        id: "hold".into(),
                        kind: ActionKind::External,
                        inputs: vec![quantity],
                        utility: UtilityExpr::Input(0),
                    },
                ],
                utility_units: "score".into(),
                criterion: DecisionCriterion::PosteriorExpectedUtility,
                constraints: Vec::new(),
                target_population: "game-a".into(),
                horizon: 7,
                structural_policy: StructuralPolicy::RequireInvariantBestAction,
            };
            let ctx = ExecutionContext::for_tests(13);
            let result =
                compile_chain_decision(draft, contract, &ctx).unwrap().execute(&ctx).unwrap();
            vec![
                result.decision.actions[0].expected_utility,
                result.decision.actions[1].expected_utility,
            ]
        },
        &truth,
    );
}

#[doc = "antecedent-measurement-group 2016 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.chain_robust_decision composition.chain_robust_decision.product.1 cov.chain_robust.not_applicable.frequentist.none.l95.chain_robust_matches_the_fixture.v2_validation_not_applicable.dominance"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn chain_robust_matches_the_fixture() {
    let truth = [(2.0, 1e-12), (3.0, 1e-12), (-8.0, 1e-12), (-7.0, 1e-12), (1.0, 0.0), (1.0, 0.0)];
    score(
        "chain_robust_matches_the_fixture",
        "dominance",
        "propagation_chain.chain_robust_decision",
        "composition.chain_robust_decision.product.1",
        "bounded_shift_on_three_traffic_rows",
        "ChainRobust",
        3,
        || {
            let quantity = outcome("game:wishlists", "wishlists", "mean");
            let draft = PropagationChain::draft(
                TableConstruction::JointDraws,
                ChainReading::AssumptionEnvelope,
                "wishlists",
                vec![
                    ChainSourceWire::draws(
                        "traffic",
                        LawMeaning::Sampling,
                        "aligned",
                        &[1.0, 2.0, 3.0],
                    ),
                    ChainSourceWire::interval("algorithm", 0.0, 1.0),
                ],
                vec![ChainStageWire::new(
                    "wishlists",
                    StageKind::DerivedQuantity,
                    &["traffic", "algorithm"],
                    ChainOpWire::binary("sum"),
                )],
            )
            .with_output_quantity(ScientificQuantityWire::from(&quantity));
            let contract = DecisionContract {
                actions: vec![
                    DecisionAction {
                        id: "publish".into(),
                        kind: ActionKind::External,
                        inputs: vec![quantity.clone()],
                        utility: UtilityExpr::Input(0),
                    },
                    DecisionAction {
                        id: "wait".into(),
                        kind: ActionKind::External,
                        inputs: vec![quantity.clone()],
                        utility: UtilityExpr::difference(
                            UtilityExpr::Input(0),
                            UtilityExpr::Const(10.0),
                        ),
                    },
                ],
                utility_units: "score".into(),
                criterion: DecisionCriterion::MaximinOverStructures,
                constraints: vec![HardConstraint {
                    id: "capacity".into(),
                    expr: UtilityExpr::Input(0),
                    bound: 5.0,
                    min_probability: 1.0,
                    units: "count".into(),
                    applies_to: Vec::new(),
                }],
                target_population: "game-a".into(),
                horizon: 7,
                structural_policy: StructuralPolicy::RequireInvariantBestAction,
            };
            let ctx = ExecutionContext::for_tests(19);
            let result = compile_chain_robust_decision(draft, contract, &ctx)
                .unwrap()
                .execute(&ctx)
                .unwrap();
            let publish = &result.actions[0];
            let wait = &result.actions[1];
            vec![
                publish.utility_lower,
                publish.utility_upper,
                wait.utility_lower,
                wait.utility_upper,
                f64::from(u8::from(result.dominant_action.as_deref() == Some("publish"))),
                f64::from(u8::from(
                    result.actions.iter().all(|action| action.certainly_admissible),
                )),
            ]
        },
        &truth,
    );
}
