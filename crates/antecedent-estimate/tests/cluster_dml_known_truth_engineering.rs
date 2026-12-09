//! Engineering tests of the surface `cluster_dml_known_truth.rs` covers. `cluster_dml_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "test fixtures index small literals and convert replicate counts for fractions"
)]

use std::sync::Arc;

use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, MeasurementSpec,
    RoleHint, SmallRoleSet, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
};
use antecedent_estimate::{AipwAte, AipwWorkspace, ClusterDml};
use antecedent_expr::{ExprId, IdentifiedEstimand};

const GROUPS: usize = 40;
const TRUTH: f64 = 2.0;

struct Raw {
    t: Vec<f64>,
    y: Vec<f64>,
    z0: Vec<f64>,
    z1: Vec<f64>,
    cluster: Vec<u32>,
}

fn build(raw: &Raw) -> (TabularData, IdentifiedEstimand, AverageEffectQuery) {
    let n = raw.t.len();
    let mut builder = CausalSchemaBuilder::new();
    for (name, hint) in [
        ("t", RoleHint::TreatmentCandidate),
        ("y", RoleHint::OutcomeCandidate),
        ("z0", RoleHint::Context),
        ("z1", RoleHint::Context),
    ] {
        builder
            .add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(hint),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let schema = builder.build().unwrap();
    let columns = [&raw.t, &raw.y, &raw.z0, &raw.z1]
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(u32::try_from(i).unwrap()),
                    Arc::from(v.clone()),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            )
        })
        .collect();
    let storage = OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap();
    let estimand = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::from([VariableId::from_raw(2), VariableId::from_raw(3)]),
        ExprId::from_raw(0),
    );
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    (TabularData::new(storage), estimand, query)
}

#[test]
fn balanced_cluster_effects_have_exact_cross_fitted_scores_and_sampling_variance() {
    const ROWS_PER_CLUSTER: usize = 8;
    let effects: [f64; GROUPS] =
        std::array::from_fn(|g| TRUTH + 0.07 * (g as f64 - (GROUPS - 1) as f64 / 2.0));
    let mut raw =
        Raw { t: Vec::new(), y: Vec::new(), z0: Vec::new(), z1: Vec::new(), cluster: Vec::new() };
    // Every group contains the same complete covariate-by-arm grid. On any
    // set of training groups, e=.5 and both arm slopes are exactly the planted slopes.
    for (g, effect) in effects.iter().enumerate() {
        for z0 in [-1.0, 1.0] {
            for z1 in [-1.0, 1.0] {
                for t in [0.0, 1.0] {
                    raw.t.push(t);
                    raw.y.push(0.7 * z0 - 0.4 * z1 + effect * t);
                    raw.z0.push(z0);
                    raw.z1.push(z1);
                    raw.cluster.push(u32::try_from(g).unwrap());
                }
            }
        }
    }
    let (data, estimand, query) = build(&raw);
    let spec = ClusterDml::new(20).unwrap();
    let est = AipwAte { cluster_dml: Some(spec), ..AipwAte::new() }
        .with_bootstrap_replicates(0)
        .with_cluster_ids(raw.cluster.clone());
    let fitted = est
        .fit_kernel(
            &est.prepare(&data, &estimand, &query).unwrap(),
            &mut AipwWorkspace::default(),
            &ExecutionContext::for_tests(72),
            AssumptionSet::new(),
        )
        .unwrap();
    let table = fitted.scores.table.as_ref().unwrap();
    let folds: Vec<_> = table.fold_ids.chunks_exact(ROWS_PER_CLUSTER).map(|rows| rows[0]).collect();
    assert_eq!(folds.len(), GROUPS);
    assert_eq!(table.n_rows, raw.t.len());
    for g in 0..GROUPS {
        let mut training_sum = 0.0;
        let mut training_count = 0;
        for (h, effect) in effects.iter().enumerate() {
            if folds[h] != folds[g] {
                training_sum += effect;
                training_count += 1;
            }
        }
        let treated_intercept = training_sum / f64::from(training_count);
        for i in g * ROWS_PER_CLUSTER..(g + 1) * ROWS_PER_CLUSTER {
            assert_eq!(table.fold_ids[i], folds[g]);
            let expected = treated_intercept + 2.0 * raw.t[i] * (effects[g] - treated_intercept);
            let score = table.scores[table.n_rows + i] - table.scores[i];
            assert!((score - expected).abs() < 1e-9, "row {i}: {score} vs {expected}");
        }
    }
    // The two scores in each balanced arm pair sum to 2*tau_g, regardless
    // of the held-out fold. CR1 then reduces to variance of the group means.
    let g = GROUPS as f64;
    let expected_se =
        (effects.iter().map(|tau| (tau - TRUTH).powi(2)).sum::<f64>() / (g * (g - 1.0))).sqrt();
    assert!((fitted.ate - TRUTH).abs() < 1e-10);
    assert!((fitted.se_analytic() - expected_se).abs() < 1e-10);
    assert_eq!(fitted.uncertainty.analytic.reference_df, Some(g - 1.0));
}
