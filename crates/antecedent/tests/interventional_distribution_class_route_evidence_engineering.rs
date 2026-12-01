//! Engineering tests of the surface `interventional_distribution_class_route_evidence.rs` covers. `interventional_distribution_class_route_evidence.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::{
    BayesianConfig, EstimatorId, IdentifierId, InferenceMode, RefuteSuite, Study,
};
use antecedent_core::{
    CausalQuery, ExecutionContext, Intervention, InterventionalDistributionQuery, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Cpdag, DenseNodeId};
use serde_json::Value as Json;

fn pin() -> Json {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/interventional_distribution_classes/expected.json"
    ))
    .unwrap()
}

fn expand(case: &Json) -> TabularData {
    let columns: Vec<&str> =
        case["columns"].as_array().unwrap().iter().map(|column| column.as_str().unwrap()).collect();
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); columns.len()];
    for cell in case["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap()).unwrap();
        for (index, name) in columns.iter().enumerate() {
            values[index].extend(std::iter::repeat_n(cell[name].as_f64().unwrap(), count));
        }
    }
    let pairs: Vec<(&str, &[f64])> =
        columns.iter().zip(&values).map(|(name, values)| (*name, values.as_slice())).collect();
    TabularData::from_f64_columns(pairs).unwrap()
}

fn node(case: &Json, name: &str) -> u32 {
    let index = case["columns"]
        .as_array()
        .unwrap()
        .iter()
        .position(|column| column.as_str() == Some(name))
        .unwrap();
    u32::try_from(index).unwrap()
}

fn query(case: &Json, pin: &Json) -> InterventionalDistributionQuery {
    InterventionalDistributionQuery::new(
        VariableId::from_raw(node(case, pin["query"]["outcome"].as_str().unwrap())),
        [Intervention::set(
            VariableId::from_raw(node(case, "t")),
            Value::f64(pin["query"]["do"]["t"].as_f64().unwrap()),
        )],
    )
}

fn edges(case: &Json, list: &Json) -> Vec<(DenseNodeId, DenseNodeId)> {
    list.as_array()
        .map(|list| {
            list.iter()
                .map(|edge| {
                    (
                        DenseNodeId::from_raw(node(case, edge[0].as_str().unwrap())),
                        DenseNodeId::from_raw(node(case, edge[1].as_str().unwrap())),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

fn variable_count(case: &Json) -> u32 {
    u32::try_from(case["columns"].as_array().unwrap().len()).unwrap()
}

fn disagreeing_cpdag(case: &Json) -> Cpdag {
    let mut cpdag = Cpdag::with_variables(variable_count(case));
    for (from, to) in edges(case, &case["cpdag"]["directed_edges"]) {
        cpdag.insert_directed(from, to).unwrap();
    }
    for (left, right) in edges(case, &case["cpdag"]["undirected_edges"]) {
        cpdag.insert_undirected(left, right).unwrap();
    }
    cpdag
}

fn study(
    data: &TabularData,
    query: &InterventionalDistributionQuery,
    bayesian: bool,
) -> antecedent::analysis::StudyBuilder {
    Study::tabular(data.clone())
        .query(CausalQuery::Distribution(query.clone()))
        .identifier(IdentifierId::GeneralId)
        .estimator(EstimatorId::FunctionalDistribution)
        .inference(if bayesian {
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(256))
        } else {
            InferenceMode::Frequentist
        })
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
}

fn field(diagnostic: &antecedent_core::Diagnostic, name: &str) -> f64 {
    diagnostic
        .fields
        .iter()
        .find(|(key, _)| key.as_ref() == name)
        .unwrap_or_else(|| panic!("envelope field {name}"))
        .1
        .parse()
        .unwrap()
}

/// A class whose completions disagree publishes, atom by atom, the lowest and highest
/// probability the generator derives for the two completions, with their equal-weight mean.
#[test]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the bounded reference fixture preserves its exact calculations and local structure"
)]
fn a_cpdag_whose_completions_disagree_publishes_the_enumerated_envelope() {
    let fixture = pin();
    let case = &fixture["class_disagree"];
    let data = expand(case);
    let query = query(case, &fixture);
    let result = study(&data, &query, false)
        .graph(disagreeing_cpdag(case))
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(2_128))
        .unwrap();
    let envelope = result
        .diagnostics
        .iter()
        .find(|d| d.code.as_ref() == "estimate.distribution.class_envelope")
        .expect("the partially identified distribution discloses its envelope");
    assert_eq!(field(envelope, "members") as usize, case["completions"].as_u64().unwrap() as usize);
    assert!(field(envelope, "unidentified_mass").abs() < 1e-12);
    let truth = &case["truth"];
    let mut lowers = Vec::new();
    let mut uppers = Vec::new();
    let mut means = Vec::new();
    for index in 0..2 {
        lowers.push(field(envelope, &format!("atom_{index}_lower")));
        uppers.push(field(envelope, &format!("atom_{index}_upper")));
        means.push(field(envelope, &format!("atom_{index}_mean")));
    }
    for values in [&mut lowers, &mut uppers, &mut means] {
        values.sort_by(f64::total_cmp);
    }
    let expected = |statistic: &str| {
        let mut values: Vec<f64> =
            ["y0", "y1"].iter().map(|key| truth[key][statistic].as_f64().unwrap()).collect();
        values.sort_by(f64::total_cmp);
        values
    };
    for (got, want) in
        [(lowers, expected("lower")), (uppers, expected("upper")), (means, expected("mean"))]
    {
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-9, "{got:?} vs {want:?}");
        }
    }
    // The published atoms are the enumeration-weighted means, never a probability over members.
    let distribution = result.distribution().unwrap();
    let published = distribution
        .atoms
        .iter()
        .find(|atom| atom.outcomes.iter().any(|(_, value)| *value == Value::f64(1.0)))
        .unwrap()
        .probability;
    assert!((published - truth["y1"]["mean"].as_f64().unwrap()).abs() < 1e-9, "{published}");
}
