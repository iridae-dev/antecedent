//! The chain that joins separately estimated outcomes is compiled before anything is fitted.
//!
//! Everything about the chain except the posterior moments is known at compile: its sources,
//! stages, factors, alignment, rows, seed and declared cross-study blocks. The compile lowers
//! the chain with its family table deferred, so the plan carries the chain's program identity
//! and the table's work budget is checked before any study is fitted; execution binds each
//! study's posterior moments to the table, draws it and runs the compiled program.
//!
//! * The program the receipt names is the one compiled; the fitted draws never reach it, and
//!   another seed or draw count is another program.
//! * The law drawn through the bound table is, bit for bit, the law the family table draws for
//!   the same moments and declaration when the chain is compiled only after fitting.
//! * A deferred program is never executed, sealed or exported as it is; a binding of the wrong
//!   shape or one the table cannot draw is refused; cancellation is honoured.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::native_claims::NativeDecisionSource;
use antecedent::analysis::preference_decision::chain_joint_law;
use antecedent::analysis::preference_decision::{
    AcceptedPreferences, ActionInput, ActionKind, Attribute, CompiledPreferenceDecision,
    CrossStudyCovariance, DecisionCriterion, OutcomeDependence, PreferenceAction,
    PreferenceContract, PreferenceContractParts, PreferenceDecisionExecution,
    PreferenceEvaluationOptions, PreferenceExpr, PreferenceParameter, PreferencePolicy,
    PreferenceSet, RowProvenance, SharedEvidence, StructuralPolicy, ValueModel,
    compile_preference_decision_across_studies, compile_preference_decision_with_shared_evidence,
    shape,
};
use antecedent::analysis::propagation_chain::{
    ChainCoefficientWire, ChainOpWire, ChainReading, ChainStageWire, FamilyDependence,
    FamilyEstimate, LawMeaning, SharedFactorKind, StageKind, compile_propagation_chain,
    family_table,
};
use antecedent::{BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_io::distribution_artifact::DistributionArtifact;
use antecedent_io::propagation_chain_record::ChainJointOutputWire;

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

fn shared_table() -> TabularData {
    let rows = 200_u32;
    let t: Vec<f64> = (0..rows).map(|i| 2.0 * f64::from(i) / f64::from(rows - 1)).collect();
    let b: Vec<f64> =
        (0..rows).zip(&t).map(|(i, t)| 2.0 + 1.2 * t + 0.6 * wobble(i, 1.7)).collect();
    let h: Vec<f64> =
        (0..rows).zip(&t).map(|(i, t)| 0.5 + 0.5 * t + 0.6 * wobble(i, 2.9)).collect();
    TabularData::from_f64_columns([("t", t.as_slice()), ("b", b.as_slice()), ("h", h.as_slice())])
        .unwrap()
}

fn dose_study(data: &TabularData, variables: u32, outcome: u32) -> Study {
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
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        // A study of a whole table declares that table as its rows' source.
        .row_provenance(RowProvenance::of_table(data).unwrap())
        .build()
        .unwrap()
}

fn separate_studies() -> [Study; 2] {
    [
        dose_study(&dose_table("b", 220, (2.0, 1.2), 1.7), 2, 1),
        dose_study(&dose_table("h", 260, (0.5, 0.5), 2.9), 2, 1),
    ]
}

fn distinct(draws: usize, seed: u64) -> OutcomeDependence {
    OutcomeDependence::DistinctEvidence { draws, seed }
}

fn column(law: &DistributionArtifact, j: usize) -> Vec<f64> {
    let [n, width] = law.shape();
    (0..n).map(|draw| law.draws()[draw * width + j]).collect()
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / f64::from(u32::try_from(values.len()).unwrap())
}

/// Sample covariance (divisor `n - 1`) of two aligned columns of draws: the convention the
/// binding of a study's posterior moments reads.
fn covariance(x: &[f64], y: &[f64]) -> f64 {
    let (mx, my) = (mean(x), mean(y));
    x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum::<f64>()
        / f64::from(u32::try_from(x.len() - 1).unwrap())
}

/// The law the chain draws when it is declared and compiled only once the studies are fitted:
/// a family table matched to each study's posterior moments and the declared cross blocks,
/// drafted, compiled and executed after fitting.
fn compiled_after_fitting(
    compiled: &CompiledPreferenceDecision,
    executed: &PreferenceDecisionExecution,
    ctx: &ExecutionContext,
) -> DistributionArtifact {
    let fact = compiled.joint_law().expect("a declared joint law").fact();
    let mut estimates = Vec::new();
    let mut columns: Vec<(usize, Vec<f64>)> = Vec::new();
    let mut offsets = Vec::new();
    let mut outputs = Vec::new();
    for (study, input) in executed.inputs.iter().enumerate() {
        let NativeDecisionSource::JointLaw(law) = &input.source else {
            panic!("each study's posterior draws");
        };
        offsets.push(columns.len());
        for j in 0..law.shape()[1] {
            let values = column(law, j);
            let stage = format!("study_{study}_column_{j}");
            let factor = fact.inputs()[columns.len()].factor();
            estimates.push(
                FamilyEstimate::new(
                    &format!("{stage}_source"),
                    mean(&values),
                    covariance(&values, &values).sqrt(),
                    LawMeaning::Posterior,
                )
                .with_factor(SharedFactorKind::Row, factor),
            );
            outputs.push(ChainJointOutputWire { stage, quantity: law.quantities()[j].clone() });
            columns.push((study, values));
        }
    }
    let k = columns.len();
    let mut declared = vec![0.0; k * k];
    for (i, (left, x)) in columns.iter().enumerate() {
        for (j, (right, y)) in columns.iter().enumerate() {
            if left == right {
                declared[i * k + j] = covariance(x, y);
            }
        }
    }
    for block in compiled.cross_study_covariance() {
        let (first, second) = (offsets[block.first], offsets[block.second]);
        let rows = columns.iter().filter(|(study, _)| *study == block.first).count();
        let cols = columns.iter().filter(|(study, _)| *study == block.second).count();
        for p in 0..rows {
            for q in 0..cols {
                let term = block.covariance[p * cols + q];
                declared[(first + p) * k + second + q] = term;
                declared[(second + q) * k + first + p] = term;
            }
        }
    }
    let table = family_table(
        compiled.bound_identity(),
        &estimates,
        &FamilyDependence::Covariance(declared),
        None,
        fact.draws(),
        fact.seed(),
    )
    .expect("the family table");
    let stages = outputs
        .iter()
        .map(|output| {
            ChainStageWire::new(
                &output.stage,
                StageKind::DerivedQuantity,
                &[format!("{}_source", output.stage).as_str()],
                ChainOpWire::affine(
                    ChainCoefficientWire::fixed(1.0),
                    ChainCoefficientWire::fixed(0.0),
                ),
            )
        })
        .collect();
    let (output, primary) = (outputs[0].stage.clone(), outputs[0].quantity.clone());
    let draft = table
        .draft(ChainReading::Posterior, &output, stages)
        .with_output_quantity(primary)
        .with_joint_outputs(outputs);
    let chain = compile_propagation_chain(draft, ctx)
        .and_then(|plan| plan.execute(ctx))
        .expect("the chain compiled after fitting");
    chain_joint_law(&chain).expect("a joint law")
}

#[test]
fn the_bound_table_draws_the_law_the_chain_compiled_after_fitting_draws() {
    antecedent::evidence_unit!("capability", "propagation_chain.preference_attached_decision");
    let ctx = ExecutionContext::for_tests(61);
    let [benefit, harm] = separate_studies();
    let compiled = compile_preference_decision_across_studies(
        &[&benefit, &harm],
        &contract(1.2),
        distinct(2000, 7),
        &ctx,
    )
    .unwrap();
    let executed = compiled.execute(None, options(), &ctx).unwrap();
    let Some(NativeDecisionSource::JointLaw(law)) = &executed.source else {
        panic!("one aligned law");
    };
    assert_eq!(law.as_ref(), &compiled_after_fitting(&compiled, &executed, &ctx));

    // Under shared evidence, with the declared cross block in the table.
    let table = shared_table();
    let shared_benefit = dose_study(&table, 3, 1);
    let shared_harm = dose_study(&table, 3, 2);
    let shared = SharedEvidence {
        draws: 3000,
        seed: 11,
        cross: vec![CrossStudyCovariance { first: 0, second: 1, covariance: vec![1e-4; 4] }],
    };
    let compiled = compile_preference_decision_with_shared_evidence(
        &[&shared_benefit, &shared_harm],
        &contract(1.2),
        &shared,
        &ctx,
    )
    .unwrap();
    let executed = compiled.execute(None, options(), &ctx).unwrap();
    let Some(NativeDecisionSource::JointLaw(law)) = &executed.source else {
        panic!("one aligned law");
    };
    assert_eq!(law.as_ref(), &compiled_after_fitting(&compiled, &executed, &ctx));
}
