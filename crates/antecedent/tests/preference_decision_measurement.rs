//! Exact preference decision against the linear programs of an affine value.
//!
//! Means are `(benefit, cost) = (10, 4)` under `A` and `(5.5, 1)` under `B`, and the
//! value is `benefit - w * cost`. Then `v_A = 10 - 4w` and `v_B = 5.5 - w`. On `[0, 2]`
//! the ranges are `[2, 10]` and `[3.5, 5.5]`, the worst-case regrets are `1.5` and `4.5`,
//! and the actions cross at `w = 1.5`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::claim_decision_programs::ContractSource;
use antecedent::analysis::tradeoff_decision_programs::compile_tradeoff_decision;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_contract::{ActionKind, DecisionCriterion, StructuralPolicy};
use antecedent_design::decision_eval::{MeanEstimate, MeanSource};
use antecedent_design::preference_contract::{
    ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
};
use antecedent_design::preference_decision::PreferenceVerdict;
use antecedent_design::preference_evaluation::PreferenceEvaluationOptions;
use antecedent_design::preference_model::{
    Attribute, PreferenceExpr, PreferenceParameter, PreferenceSet, ValueModel, shape,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn quantity(variable: &str, regime: &str, units: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn model(lower: f64, upper: f64) -> ValueModel {
    ValueModel {
        attributes: vec![
            Attribute { id: "benefit".into(), units: "events".into() },
            Attribute { id: "cost".into(), units: "usd".into() },
        ],
        preferences: PreferenceSet::new(
            vec![PreferenceParameter {
                id: "w".into(),
                units: "events/usd".into(),
                lower,
                upper,
                assumption_id: "w-judgment".into(),
            }],
            vec![],
        ),
        value: PreferenceExpr::difference(
            shape::rate(0),
            PreferenceExpr::product(PreferenceExpr::Parameter(0), shape::rate(1)),
        ),
        utility_units: "events".into(),
    }
}

fn contract(lower: f64, upper: f64, policy: PreferencePolicy) -> PreferenceContract {
    let model = model(lower, upper);
    let actions = ["A", "B"]
        .iter()
        .enumerate()
        .map(|(action, id)| PreferenceAction {
            id: (*id).into(),
            kind: ActionKind::Intervention,
            inputs: model
                .attributes
                .iter()
                .map(|attribute| {
                    ActionInput::Quantity(quantity(
                        &attribute.id,
                        &format!("do(a={action})"),
                        &attribute.units,
                    ))
                })
                .collect(),
        })
        .collect();
    PreferenceContract {
        actions,
        model,
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
        preference_policy: policy,
    }
}

fn means() -> MeanSource {
    let mut coordinates = Vec::new();
    for action in 0..2 {
        for (id, units) in [("benefit", "events"), ("cost", "usd")] {
            coordinates.push(quantity(id, &format!("do(a={action})"), units));
        }
    }
    MeanSource {
        coordinates,
        means: vec![10.0, 4.0, 5.5, 1.0],
        estimate: MeanEstimate::Posterior,
        provider_id: "lab".into(),
        snapshot_id: "snap-1".into(),
        causal_contract_id: "checked-contract".into(),
        rng_id: "none:mean_grid".into(),
    }
}

fn near(got: f64, want: f64) -> bool {
    (got - want).abs() <= 1e-9
}

#[doc = "antecedent-measurement-group 2103 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.tradeoff_law_decision preference_decision.exact.values.1 cov.preference_decision.not_applicable.frequentist.none.l95.preference_decision_matches_the_linear_program.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn preference_decision_matches_the_linear_program() {
    let unit = "propagation_chain.tradeoff_law_decision";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "preference_decision_matches_the_linear_program",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", unit)
    .for_product("preference_decision.exact.values.1");
    let ctx = ExecutionContext::for_tests(7);
    let source = means();
    let run = |lower: f64, upper: f64, policy: PreferencePolicy| {
        compile_tradeoff_decision(
            contract(lower, upper, policy),
            None,
            PreferenceEvaluationOptions::default(),
            ContractSource::Means(source.clone()),
            &ctx,
        )
        .expect("program")
        .execute(&ctx)
        .expect("decision")
        .exact()
        .expect("exact route")
        .clone()
    };
    let maximin = run(0.0, 2.0, PreferencePolicy::Maximin);
    let regret = run(0.0, 2.0, PreferencePolicy::MinimaxRegret);
    let switched = run(0.0, 3.0, PreferencePolicy::RequireInvariantBestAction);
    let range = |result: &antecedent_design::preference_decision::PreferenceDecisionResult,
                 action: usize| result.actions[action].value_range.expect("range");
    let (a_lo, a_hi) = range(&maximin, 0);
    let (b_lo, b_hi) = range(&maximin, 1);
    let regret_a = regret.actions[0].worst_case_regret.expect("regret");
    let regret_b = regret.actions[1].worst_case_regret.expect("regret");
    let switch = switched.switches[0].threshold.as_ref().expect("switch").value;
    let values = vec![a_lo, a_hi, b_lo, b_hi, regret_a, regret_b, switch];
    // v_A = 10 - 4w, v_B = 5.5 - w. On [0, 2] the endpoints are the range, the
    // regret of each action is the largest lead of the other, and they cross at 1.5.
    let matched = near(a_lo, 2.0)
        && near(a_hi, 10.0)
        && near(b_lo, 3.5)
        && near(b_hi, 5.5)
        && near(regret_a, 1.5)
        && near(regret_b, 4.5)
        && near(switch, 1.5)
        && maximin.verdict == PreferenceVerdict::WorstCaseChoice("B".into())
        && regret.verdict == PreferenceVerdict::MinimaxRegretChoice("A".into())
        && matches!(switched.verdict, PreferenceVerdict::PreferenceDependent { .. });
    assert!(matched, "{values:?}");
    tally.bind_validation(
        &Construction {
            query: "PreferenceDecision".into(),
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
        },
        ScopeFacts {
            row_count: 4,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
