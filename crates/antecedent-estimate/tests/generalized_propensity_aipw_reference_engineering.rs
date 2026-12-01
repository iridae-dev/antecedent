//! Engineering tests of the surface `generalized_propensity_aipw_reference.rs` covers. `generalized_propensity_aipw_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "oracle_data/table_support.rs"]
mod table_support;

use std::sync::Arc;

use antecedent_core::{AssumptionSet, AverageEffectQuery, ExecutionContext, RoleHint};
use antecedent_estimate::{MultiLevelAipw, OverlapPolicy};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use serde_json::Value;
use table_support::{id, table};

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn data_for(cat: &[f64], y: &[f64], z: &[Vec<f64>]) -> antecedent_data::TabularData {
    let mut columns = vec![
        ("t", RoleHint::TreatmentCandidate, cat.to_vec()),
        ("y", RoleHint::OutcomeCandidate, y.to_vec()),
    ];
    for j in 0..z[0].len() {
        columns.push(("z", RoleHint::Context, z.iter().map(|r| r[j]).collect()));
    }
    table(&columns)
}

fn estimand(p: usize) -> IdentifiedEstimand {
    let adjustment: Vec<_> = (0..p).map(|k| id(2 + u32::try_from(k).unwrap())).collect();
    IdentifiedEstimand::backdoor("backdoor.adjustment", Arc::from(adjustment), ExprId::from_raw(0))
}

#[test]
fn an_undeclared_level_is_refused_and_a_trim_is_refused() {
    let doc: Value = serde_json::from_str(include_str!(
        "oracle_data/generalized_propensity_aipw_reference.json"
    ))
    .unwrap();
    let case = &doc["cases"][0];
    let cat = floats(&case["cat"]);
    let y = floats(&case["y"]);
    let z: Vec<Vec<f64>> = case["z"].as_array().unwrap().iter().map(floats).collect();
    let data = data_for(&cat, &y, &z);
    let ctx = ExecutionContext::for_tests(11);
    let query = AverageEffectQuery::with_levels(id(0), id(1), 0.0, 1.0);
    // Level 2 is observed but not declared: the population would silently change.
    let narrow = MultiLevelAipw::full_population(vec![0.0, 1.0]);
    assert!(
        format!("{:?}", narrow.fit(&data, &estimand(2), &query, &ctx, AssumptionSet::new()).err())
            .contains("treatment_level_undeclared"),
        "treatment_level_undeclared"
    );
    let trimmed = MultiLevelAipw::full_population(vec![0.0, 1.0, 2.0])
        .with_overlap(OverlapPolicy::RequireDiagnostics { clip: Some(0.05), trim: Some(0.1) });
    assert!(
        format!("{:?}", trimmed.fit(&data, &estimand(2), &query, &ctx, AssumptionSet::new()).err())
            .contains("generalized-propensity estimators do not trim"),
        "generalized-propensity estimators do not trim"
    );
}
