//! The decision routes attached to a response study, against hand values on a noiseless dose
//! table.
//!
//! The table `y = 0.5 + 1.5 t` on 240 doses in `[0, 2]` has the exact mean response
//! `m(0.5) = 1.25` and `m(1.5) = 2.75`. The actions `low` and `high` read one dose's mean each
//! at a known cost of 0.5 and 1.5.
//!
//! * Ordinary contract: the utilities are `m - cost`, `0.75` and `1.25`, so `high` is uniquely
//!   optimal.
//! * Preference set: the value `m - price * cost` has `v_high - v_low = 1.5 - price`; over a
//!   price in `[0.2, 1.2]` the ranges are `[0.65, 1.15]` and `[0.95, 2.45]` and `high` is
//!   necessarily best; over `[0.75, 2.25]` the choice depends on the price and switches at the
//!   gain `1.5`.
//! * Certified route: on the noisy table `y = 0.5 + 1.5 t + 0.8 sin(1.7 i)` a kinked value with a
//!   shortfall floor at the low dose mean and a tenth-percentile criterion has the planted
//!   optimum `high` at every price in `[0.2, 1.2]`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(clippy::float_cmp, reason = "the hand values are compared to a tight band")]

mod common;

use std::sync::Arc;

use antecedent::analysis::native_claims::NativeDecisionSource;
use antecedent::analysis::preference_decision::{
    AcceptedPreferences, ActionInput, ActionKind, Attribute, DecisionCriterion, PreferenceAction,
    PreferenceContract, PreferenceContractParts, PreferenceEvaluationOptions, PreferenceExpr,
    PreferenceParameter, PreferencePolicy, PreferenceRoute, PreferenceSet, PreferenceVerdict,
    StructuralPolicy, ValueModel, shape,
};
use antecedent::{BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_design::decision_contract::{
    ActionKind as OrdinaryActionKind, DecisionAction, DecisionContract,
    StructuralPolicy as OrdinaryPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::Verdict;
use antecedent_graph::{Dag, DenseNodeId};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(unit: &str, test: &'static str, product_name: &'static str, query: &str, values: &[f64]) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product_name);
    tally.bind_validation(
        &Construction {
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
        },
        ScopeFacts {
            row_count: values.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

const LOW_DOSE: f64 = 0.5;
const HIGH_DOSE: f64 = 1.5;

fn options() -> PreferenceEvaluationOptions {
    PreferenceEvaluationOptions::default()
}

fn doses() -> Vec<f64> {
    let n = 240_u32;
    (0..n).map(|i| 2.0 * f64::from(i) / f64::from(n - 1)).collect()
}

/// `y = 0.5 + 1.5 t`, exactly.
fn noiseless_table() -> TabularData {
    let t = doses();
    let y: Vec<f64> = t.iter().map(|dose| 0.5 + 1.5 * dose).collect();
    TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice())]).unwrap()
}

/// `y = 0.5 + 1.5 t + 0.8 sin(1.7 i)`.
fn noisy_table() -> TabularData {
    let t = doses();
    let y: Vec<f64> = t
        .iter()
        .enumerate()
        .map(|(i, dose)| {
            0.5 + 1.5 * dose + 0.8 * (f64::from(u32::try_from(i).unwrap()) * 1.7).sin()
        })
        .collect();
    TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice())]).unwrap()
}

fn study(data: &TabularData, inference: InferenceMode) -> Study {
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    Study::tabular(data.clone())
        .graph(graph)
        .query(CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([LOW_DOSE, HIGH_DOSE])),
            ),
        })))
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64))
}

fn dose_quantity(dose: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: QuantityRole::Outcome,
        units: "points".into(),
        population_id: "target".into(),
        regime_id: format!("do(t={dose})"),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn ordinary_action(id: &str, read: ScientificQuantity, cost: f64) -> DecisionAction {
    DecisionAction {
        id: id.into(),
        kind: OrdinaryActionKind::Intervention,
        inputs: vec![read],
        utility: UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(cost)),
    }
}

fn ordinary_contract() -> DecisionContract {
    DecisionContract {
        actions: vec![
            ordinary_action("low", dose_quantity("0.5"), 0.5),
            ordinary_action("high", dose_quantity("1.5"), 1.5),
        ],
        utility_units: "points".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "target".into(),
        horizon: 0,
        structural_policy: OrdinaryPolicy::ReportOnly,
    }
}

/// `benefit - price * cost`.
fn priced(lower: f64, upper: f64) -> ValueModel {
    ValueModel {
        attributes: vec![
            Attribute { id: "benefit".into(), units: "points".into() },
            Attribute { id: "cost".into(), units: "usd".into() },
        ],
        preferences: PreferenceSet::new(
            vec![PreferenceParameter {
                id: "price".into(),
                units: "points/usd".into(),
                lower,
                upper,
                assumption_id: "assumption.price_of_benefit".into(),
            }],
            vec![],
        ),
        value: PreferenceExpr::difference(
            PreferenceExpr::Attribute(0),
            PreferenceExpr::product(PreferenceExpr::Parameter(0), PreferenceExpr::Attribute(1)),
        ),
        utility_units: "points".into(),
    }
}

/// `benefit - price * cost - weight * max(floor - benefit, 0)`.
fn kinked(floor: f64, price_range: (f64, f64)) -> ValueModel {
    let mut model = priced(price_range.0, price_range.1);
    model.preferences.parameters.push(PreferenceParameter {
        id: "shortfall_weight".into(),
        units: "points/points".into(),
        lower: 0.0,
        upper: 2.0,
        assumption_id: "assumption.weight_of_shortfall".into(),
    });
    model.value = PreferenceExpr::difference(
        model.value,
        PreferenceExpr::product(PreferenceExpr::Parameter(1), shape::shortfall(0, floor)),
    );
    model
}

fn preference_actions() -> Vec<PreferenceAction> {
    let action = |id: &str, quantity: ScientificQuantity, cost: f64| PreferenceAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![
            ActionInput::Quantity(quantity),
            ActionInput::Fixed { value: cost, units: "usd".into() },
        ],
    };
    vec![action("low", dose_quantity("0.5"), 0.5), action("high", dose_quantity("1.5"), 1.5)]
}

fn preference_contract(model: ValueModel, criterion: DecisionCriterion) -> PreferenceContract {
    AcceptedPreferences::declared(model).unwrap().contract(PreferenceContractParts {
        actions: preference_actions(),
        criterion,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
        preference_policy: PreferencePolicy::RequireInvariantBestAction,
    })
}

fn close(got: f64, want: f64) -> bool {
    (got - want).abs() <= 1e-6
}

#[doc = "antecedent-measurement-group 2537 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.contract_attached_decision chain_measurement.contract_attached_decision.1 cov.contract_attached_decision.not_applicable.frequentist.none.l95.contract_attached_decision_matches_the_hand_utilities.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn contract_attached_decision_matches_the_hand_utilities() {
    antecedent::evidence_unit!("capability", "propagation_chain.contract_attached_decision");
    let ctx = ExecutionContext::for_tests(11);
    let declared = ordinary_contract();
    let compiled = study(&noiseless_table(), InferenceMode::Frequentist)
        .compile_for_contract_decision(&declared, &ctx)
        .unwrap();
    let executed = compiled.execute(None, options(), &ctx).unwrap();
    let result = executed.evaluation.ordinary().expect("the contract's own evaluation");
    // The means 0.5 + 1.5 * (0.5, 1.5) = (1.25, 2.75) less the costs 0.5 and 1.5.
    let Some(NativeDecisionSource::Mean(means)) = executed.source.as_ref() else {
        panic!("the contract is answered by means");
    };
    assert!(
        close(means.means[0], 1.25) && close(means.means[1], 2.75),
        "the published means {:?}",
        means.means
    );
    let hand = [0.75, 1.25];
    for (action, want) in result.actions.iter().zip(hand) {
        assert!(close(action.expected_utility, want), "{}: {}", action.id, action.expected_utility);
    }
    assert_eq!(result.verdict, Verdict::UniquelyOptimal("high".into()));
    let mut values = means.means.to_vec();
    values.extend(result.actions.iter().map(|action| action.expected_utility));
    score(
        "propagation_chain.contract_attached_decision",
        "contract_attached_decision_matches_the_hand_utilities",
        "chain_measurement.contract_attached_decision.1",
        "ContractAttachedDecision",
        &values,
    );
}

#[doc = "antecedent-measurement-group 2548 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.preference_attached_decision chain_measurement.preference_attached_decision.1 cov.preference_attached_decision.not_applicable.frequentist.none.l95.preference_attached_decision_matches_the_hand_value_ranges.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn preference_attached_decision_matches_the_hand_value_ranges() {
    antecedent::evidence_unit!("capability", "propagation_chain.preference_attached_decision");
    let ctx = ExecutionContext::for_tests(11);
    let study = study(&noiseless_table(), InferenceMode::Frequentist);
    let mut values = Vec::new();

    // Price in [0.2, 1.2]: low is 1.25 - 0.5 p in [0.65, 1.15], high is 2.75 - 1.5 p in
    // [0.95, 2.45], and high leads by 1.5 - p >= 0.3.
    let decided =
        preference_contract(priced(0.2, 1.2), DecisionCriterion::PosteriorExpectedUtility);
    let executed = study
        .compile_for_preference_decision(&decided, &ctx)
        .unwrap()
        .execute(None, options(), &ctx)
        .unwrap();
    let exact = executed.evaluation.single().expect("one source").exact().expect("exact route");
    assert_eq!(exact.verdict, PreferenceVerdict::NecessarilyBest("high".into()));
    for (action, (low, high)) in exact.actions.iter().zip([(0.65, 1.15), (0.95, 2.45)]) {
        let (got_low, got_high) = action.value_range.unwrap();
        assert!(
            close(got_low, low) && close(got_high, high),
            "{}: ({got_low}, {got_high}) against ({low}, {high})",
            action.id
        );
        values.extend([got_low, got_high]);
    }

    // Price in [0.75, 2.25]: the choice depends on the price and switches where
    // 1.5 - p = 0, at the gain 1.5.
    let decided =
        preference_contract(priced(0.75, 2.25), DecisionCriterion::PosteriorExpectedUtility);
    let executed = study
        .compile_for_preference_decision(&decided, &ctx)
        .unwrap()
        .execute(None, options(), &ctx)
        .unwrap();
    let exact = executed.evaluation.single().expect("one source").exact().expect("exact route");
    assert_eq!(
        exact.verdict,
        PreferenceVerdict::PreferenceDependent { possibly_best: vec!["low".into(), "high".into()] }
    );
    let switch = exact
        .switches
        .iter()
        .find(|s| s.first == "low" && s.second == "high")
        .expect("the switch between low and high");
    let threshold = switch.threshold.as_ref().expect("a single-parameter switch");
    assert!(close(threshold.value, 1.5), "{}", threshold.value);
    values.push(threshold.value);
    score(
        "propagation_chain.preference_attached_decision",
        "preference_attached_decision_matches_the_hand_value_ranges",
        "chain_measurement.preference_attached_decision.1",
        "PreferenceAttachedDecision",
        &values,
    );
}

#[doc = "antecedent-measurement-group 2534 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.certified_preference_attached_decision chain_measurement.certified_preference_attached_decision.1 cov.certified_preference_attached_decision.not_applicable.frequentist.none.l95.certified_preference_attached_decision_chooses_the_planted_optimum.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn certified_preference_attached_decision_chooses_the_planted_optimum() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.certified_preference_attached_decision"
    );
    let ctx = ExecutionContext::for_tests(23);
    let study = study(&noisy_table(), bayes());
    // The planted means are 1.25 and 2.75. With the floor at the low mean and a price in
    // [0.2, 1.2], `high` is ahead of `low` by `1.5 - price >= 0.3` and has no shortfall, so
    // `high` is the planted optimum at every admissible price and weight.
    let mut values = Vec::new();
    for criterion in
        [DecisionCriterion::PosteriorExpectedUtility, DecisionCriterion::Quantile { p: 0.1 }]
    {
        let decided = preference_contract(kinked(1.25, (0.2, 1.2)), criterion);
        let executed = study
            .compile_for_preference_decision(&decided, &ctx)
            .unwrap()
            .execute(None, options(), &ctx)
            .unwrap();
        let evaluation = executed.evaluation.single().expect("one source");
        assert_eq!(evaluation.chosen_action(), Some("high"));
        let want_route = if criterion == DecisionCriterion::PosteriorExpectedUtility {
            PreferenceRoute::Exact
        } else {
            PreferenceRoute::Certified
        };
        assert_eq!(evaluation.route(), want_route);
        values.push(f64::from(u8::from(evaluation.chosen_action() == Some("high"))));
    }
    score(
        "propagation_chain.certified_preference_attached_decision",
        "certified_preference_attached_decision_chooses_the_planted_optimum",
        "chain_measurement.certified_preference_attached_decision.1",
        "CertifiedPreferenceAttachedDecision",
        &values,
    );
}
