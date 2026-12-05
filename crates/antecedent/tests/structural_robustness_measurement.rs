//! Identified-set arithmetic matches the hand intervals.
//!
//! `A` in `[2, 8]` and `B` in `[4, 6]` have maximum regrets `6 - 2` and `8 - 4`.
//! Benefit in `[1, 2]` and cost in `[3, 4]` enclose the product minus one as `[2, 7]`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::claim_decision_programs::{
    IdentifiedAction, IdentifiedSetCarrier, compile_identified_set_decision,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{ExecutionContext, IdentifiedSet};
use antecedent_design::decision_adapters::IdentifiedUtility;
use antecedent_design::decision_contract::{
    ActionKind, AdmissibilityRules, AdmissibleDecisionContract, DecisionAction, DecisionContract,
    DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_robustness::AtomSupport;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn quantity(variable: &str, regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn action(id: &str, inputs: Vec<ScientificQuantity>, utility: UtilityExpr) -> DecisionAction {
    DecisionAction { id: id.into(), kind: ActionKind::Intervention, inputs, utility }
}

fn contract(actions: Vec<DecisionAction>, policy: StructuralPolicy) -> AdmissibleDecisionContract {
    AdmissibleDecisionContract {
        contract: DecisionContract {
            actions,
            utility_units: "units".into(),
            criterion: DecisionCriterion::PosteriorExpectedUtility,
            constraints: vec![],
            target_population: "target".into(),
            horizon: 0,
            structural_policy: policy,
        },
        rules: AdmissibilityRules::default(),
    }
}

fn interval(id: &str, lower: f64, upper: f64) -> IdentifiedUtility {
    IdentifiedUtility {
        action_id: id.into(),
        utility: IdentifiedSet::try_new(lower, upper).unwrap(),
        hard_exclusions: vec![],
        support: AtomSupport::supported(),
    }
}

#[doc = "antecedent-measurement-group 2136 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.identified_set_decision structural_robustness_and_adapters.1 cov.identified_set.not_applicable.frequentist.none.l95.identified_set_matches_the_interval_arithmetic.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn identified_set_matches_the_interval_arithmetic() {
    let ctx = ExecutionContext::for_tests(7);
    let pair = contract(
        vec![
            action("A", vec![quantity("a", "do(a=1)")], UtilityExpr::Input(0)),
            action("B", vec![quantity("b", "do(a=0)")], UtilityExpr::Input(0)),
        ],
        StructuralPolicy::RequireInvariantBestAction,
    );
    let decided = compile_identified_set_decision(
        pair,
        IdentifiedSetCarrier::from_utilities(vec![
            interval("A", 2.0, 8.0),
            interval("B", 4.0, 6.0),
        ]),
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let regrets = [decided.actions[0].max_regret.unwrap(), decided.actions[1].max_regret.unwrap()];
    let enclosed = contract(
        vec![
            action(
                "T",
                vec![quantity("benefit", "do(a=1)"), quantity("cost", "do(a=1)")],
                UtilityExpr::difference(
                    UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(1)),
                    UtilityExpr::Const(1.0),
                ),
            ),
            action("W", vec![quantity("benefit", "do(a=0)")], UtilityExpr::Input(0)),
        ],
        StructuralPolicy::RequireInvariantBestAction,
    );
    let set = |lower, upper| IdentifiedSet::try_new(lower, upper).unwrap();
    let utilities = compile_identified_set_decision(
        enclosed,
        IdentifiedSetCarrier::new(vec![IdentifiedAction::Inputs {
            action_id: "T".into(),
            inputs: vec![set(1.0, 2.0), set(3.0, 4.0)],
            hard_exclusions: vec![],
            support: AtomSupport::supported(),
        }]),
        &ctx,
    )
    .unwrap()
    .utilities(&ctx)
    .unwrap();
    let got = vec![regrets[0], regrets[1], utilities[0].utility.lower, utilities[0].utility.upper];
    let want = [4.0, 4.0, 2.0, 7.0];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?}");
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "identified_set_matches_the_interval_arithmetic",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "propagation_chain.identified_set_decision")
    .for_product("structural_robustness_and_adapters.1");
    tally.bind_validation(
        &Construction {
            query: "IdentifiedSet".into(),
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
            unit: Some("capability\tpropagation_chain.identified_set_decision".into()),
        },
        ScopeFacts {
            row_count: got.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
