//! Engineering tests of the surface `preference_decision_compiled_joint_law.rs` covers. `preference_decision_compiled_joint_law.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::native_claims::NativeDecisionSource;
use antecedent::analysis::preference_decision::{
    AcceptedPreferences, ActionInput, ActionKind, Attribute,
    DecisionCriterion, OutcomeDependence, PreferenceAction, PreferenceContract,
    PreferenceContractParts, PreferenceEvaluationOptions, PreferenceExpr, PreferenceParameter,
    PreferencePolicy, PreferenceSet, RowProvenance, StructuralPolicy, ValueModel,
    compile_preference_decision_across_studies,
    shape,
};
use antecedent::{BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_contract::propagation_chain::StageKind;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_io::distribution_artifact::DistributionArtifact;

#[allow(dead_code, reason = "each test file uses only some of the hand computations")]
#[path = "common/preference_kernels.rs"]
mod kernels;

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "actual={actual}, expected={expected}"
    );
}

fn options() -> PreferenceEvaluationOptions {
    PreferenceEvaluationOptions::default()
}

fn wobble(i: u32, rate: f64) -> f64 {
    (f64::from(i) * rate).sin()
}

fn quantity(variable: &str, units: &str, dose: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: "patients".into(),
        regime_id: format!("do(t={dose})"),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

/// `benefit - harm_rate * harm - excess_weight * max(harm - cap, 0)`.
fn kinked(cap: f64) -> ValueModel {
    ValueModel {
        attributes: vec![
            Attribute { id: "benefit".into(), units: "points".into() },
            Attribute { id: "harm".into(), units: "events".into() },
        ],
        preferences: PreferenceSet::new(
            vec![
                PreferenceParameter {
                    id: "harm_rate".into(),
                    units: "points/events".into(),
                    lower: 0.1,
                    upper: 0.3,
                    assumption_id: "assumption.price_of_harm".into(),
                },
                PreferenceParameter {
                    id: "excess_weight".into(),
                    units: "points/events".into(),
                    lower: 0.0,
                    upper: 2.0,
                    assumption_id: "assumption.weight_of_excess_harm".into(),
                },
            ],
            vec![],
        ),
        value: PreferenceExpr::difference(
            PreferenceExpr::difference(
                PreferenceExpr::Attribute(0),
                PreferenceExpr::product(PreferenceExpr::Parameter(0), PreferenceExpr::Attribute(1)),
            ),
            PreferenceExpr::product(PreferenceExpr::Parameter(1), shape::excess(1, cap)),
        ),
        utility_units: "points".into(),
    }
}

fn contract(cap: f64) -> PreferenceContract {
    let action = |id: &str, dose: &str| PreferenceAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![
            ActionInput::Quantity(quantity("b", "points", dose)),
            ActionInput::Quantity(quantity("h", "events", dose)),
        ],
    };
    AcceptedPreferences::declared(kinked(cap)).unwrap().contract(PreferenceContractParts {
        actions: vec![action("high", "1.5"), action("low", "0.5")],
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "patients".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
        preference_policy: PreferencePolicy::RequireInvariantBestAction,
    })
}

fn dose_table(outcome: &str, rows: u32, (intercept, slope): (f64, f64), rate: f64) -> TabularData {
    let t: Vec<f64> = (0..rows).map(|i| 2.0 * f64::from(i) / f64::from(rows - 1)).collect();
    let y: Vec<f64> = (0..rows)
        .zip(&t)
        .map(|(i, dose)| intercept + slope * dose + 0.6 * wobble(i, rate))
        .collect();
    TabularData::from_f64_columns([("t", t.as_slice()), (outcome, y.as_slice())]).unwrap()
}

fn dose_study(data: &TabularData, variables: u32, outcome: u32, inference: InferenceMode) -> Study {
    let mut graph = Dag::with_variables(variables);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(outcome)).unwrap();
    Study::tabular(data.clone())
        .graph(graph)
        .query(CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(outcome),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([0.5, 1.5])),
            ),
        })))
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        // A study of a whole table declares that table as its rows' source.
        .row_provenance(RowProvenance::of_table(data).unwrap())
        .build()
        .unwrap()
}

fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64))
}

fn column(law: &DistributionArtifact, j: usize) -> Vec<f64> {
    let [n, width] = law.shape();
    (0..n).map(|draw| law.draws()[draw * width + j]).collect()
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / f64::from(u32::try_from(values.len()).unwrap())
}

#[test]
fn the_chain_that_joins_separate_studies_is_declared_and_checked_at_compile() {
    let ctx = ExecutionContext::for_tests(53);
    let benefit = dose_study(&dose_table("b", 220, (2.0, 1.2), 1.7), 2, 1, bayes());
    let harm = dose_study(&dose_table("h", 260, (0.5, 0.5), 2.9), 2, 1, bayes());
    let distinct = OutcomeDependence::DistinctEvidence { draws: 2000, seed: 7 };
    let compiled = compile_preference_decision_across_studies(
        &[&benefit, &harm],
        &contract(1.2),
        distinct,
        &ctx,
    )
    .unwrap();

    // Before fitting: the chain's inputs, dependence, outputs and the rule's stage plans.
    let joint = compiled.joint_law().expect("a declared joint law");
    let fact = joint.fact();
    assert_eq!(fact.dependence(), "distinct_evidence");
    assert_eq!((fact.draws(), fact.seed()), (2000, 7));
    assert_eq!(fact.reading(), "posterior");
    let declared: Vec<String> = fact.inputs().iter().map(|i| i.quantity().to_owned()).collect();
    let expected: Vec<String> = [
        quantity("b", "points", "0.5"),
        quantity("b", "points", "1.5"),
        quantity("h", "events", "0.5"),
        quantity("h", "events", "1.5"),
    ]
    .iter()
    .map(ScientificQuantity::canonical_identity)
    .collect();
    assert_eq!(declared, expected);
    assert_eq!(fact.inputs()[2].study(), 1);
    assert_ne!(fact.inputs()[0].factor(), fact.inputs()[2].factor(), "distinct tables");
    assert_eq!(joint.plan().stages.len(), 4);
    assert!(joint.plan().stages.iter().all(|stage| stage.kind == StageKind::DerivedQuantity));
    for view in compiled.plan_views() {
        let json = view.to_json();
        let stated = &json["evidence"]["decision"]["preference"]["joint_law"];
        assert_eq!(stated["dependence"], "distinct_evidence");
        assert_eq!(stated["inputs"].as_array().unwrap().len(), 4);
        assert_eq!(stated["outputs"][3]["quantity"], expected[3].as_str());
        assert_eq!(stated["declaration"], fact.declaration());
    }

    // Another seed is another declaration, so another program.
    let reseeded = compile_preference_decision_across_studies(
        &[&benefit, &harm],
        &contract(1.2),
        OutcomeDependence::DistinctEvidence { draws: 2000, seed: 8 },
        &ctx,
    )
    .unwrap();
    assert_ne!(reseeded.plan_views()[0].identity(), compiled.plan_views()[0].identity());

    // The execution draws the declared outputs, with each study's own moments.
    let executed = compiled.execute(None, options(), &ctx).unwrap();
    let Some(NativeDecisionSource::JointLaw(law)) = &executed.source else {
        panic!("one aligned law");
    };
    assert_eq!(law.shape(), [2000, 4]);
    for j in 0..4 {
        let NativeDecisionSource::JointLaw(own) = &executed.inputs[j / 2].source else {
            panic!("each study's own posterior draws");
        };
        close(mean(&column(law, j)), mean(&column(own, j % 2)), 1e-9);
    }
    let by_hand =
        kernels::decide(&contract(1.2), executed.source.as_ref().unwrap(), None, options())
            .unwrap();
    assert_eq!(executed.evaluation.single(), Some(&by_hand));

    // Refused at compile: no declared dependence, and a study whose law is not a posterior.
    let refused = compile_preference_decision_across_studies(
        &[&benefit, &harm],
        &contract(1.2),
        OutcomeDependence::Undeclared,
        &ctx,
    )
    .unwrap_err();
    let refusal = refused.refusal().expect("a compile refusal");
    assert_eq!((refusal.code, refusal.stage), ("joint_law_required", "compile"));
    let frequentist =
        dose_study(&dose_table("h", 260, (0.5, 0.5), 2.9), 2, 1, InferenceMode::Frequentist);
    let refused = compile_preference_decision_across_studies(
        &[&benefit, &frequentist],
        &contract(1.2),
        distinct,
        &ctx,
    )
    .unwrap_err();
    assert!(refused.compiler().is_some(), "the carrier refusal of the compiler: {refused}");
}

