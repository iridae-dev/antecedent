//! Feature relevance against closed-form Shapley values of known linear structural models.
//!
//! The value of a coalition `S` is `E[Y | do(X_i = mean_i + delta for i in S)]`. On a linear
//! model with an exactly fitted outcome mechanism that value is an affine function of the
//! intervened levels, so each Shapley value follows from the definition by hand:
//!
//! * additive game, `y = a x + b z` with independent roots: `phi_x = a delta`, `phi_z = b delta`;
//! * mediated game, `m = x`, `y = c m`: setting `m` severs `x`, so `x` matters only when `m` is
//!   free; the test works out `phi_x = phi_m`.
//!
//! The tolerances cover the Monte Carlo error of the sampled root means, which common random
//! numbers keep identical across coalitions but do not remove.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_attribution::{FeatureRelevanceOptions, feature_relevance};
use antecedent_core::{
    CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
    VariableId,
};
use antecedent_data::column::{Float64Column, ValidityBitmap};
use antecedent_data::{OwnedColumn, OwnedColumnarStorage, TableView, TabularData};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_model::{CompiledCausalModel, MechanismRegistry, SelectionPolicy};

#[allow(
    clippy::cast_possible_truncation,
    reason = "the fixture uses bounded nonnegative graph dimensions"
)]
fn build(
    columns: Vec<(&str, Vec<f64>)>,
    edges: &[(u32, u32)],
) -> (CompiledCausalModel, TabularData) {
    let n = columns[0].1.len();
    let mut b = CausalSchemaBuilder::new();
    for (name, _) in &columns {
        b.add_variable(
            *name,
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let validity = ValidityBitmap::all_valid(n);
    let cols = columns
        .into_iter()
        .enumerate()
        .map(|(i, (_, values))| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(i as u32),
                    Arc::from(values),
                    validity.clone(),
                )
                .unwrap(),
            )
        })
        .collect();
    let data = TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
    let mut g = Dag::with_variables(data.schema().len() as u32);
    for &(a, b) in edges {
        g.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    let compiled = CompiledCausalModel::compile(g).unwrap();
    let (store, _) = MechanismRegistry::standard()
        .assign_and_fit(&compiled, &data, SelectionPolicy::BestScore)
        .unwrap();
    (compiled.with_mechanisms(store), data)
}

/// Deterministic, roughly standard-normal-scaled, uncorrelated series.
fn series(n: usize, freq: f64, phase: f64) -> Vec<f64> {
    (0..n).map(|i| 2.0 * ((i as f64) * freq + phase).sin()).collect()
}

fn scores(
    model: &CompiledCausalModel,
    data: &TabularData,
    outcome: u32,
    features: &[u32],
    delta: f64,
) -> Vec<(u32, f64)> {
    let ids: Vec<_> = features.iter().map(|&f| VariableId::from_raw(f)).collect();
    feature_relevance(
        model,
        data,
        VariableId::from_raw(outcome),
        &ids,
        &FeatureRelevanceOptions { delta, n_samples: 40_000, max_features: 8 },
        &ExecutionContext::for_tests(11),
    )
    .unwrap()
    .into_iter()
    .map(|r| (r.feature.raw(), r.score))
    .collect()
}

fn score_of(scores: &[(u32, f64)], feature: u32) -> f64 {
    scores.iter().find(|(f, _)| *f == feature).unwrap().1
}

#[test]
fn an_additive_linear_game_gives_each_feature_its_own_coefficient_times_the_shift() {
    let n = 400;
    let x = series(n, 0.37, 0.1);
    let z = series(n, 1.13, 0.7);
    let y: Vec<f64> = x.iter().zip(&z).map(|(a, b)| 2.0 * a - 3.0 * b).collect();
    let (model, data) = build(vec![("x", x), ("z", z), ("y", y)], &[(0, 2), (1, 2)]);
    for delta in [1.0, 2.5] {
        let s = scores(&model, &data, 2, &[0, 1], delta);
        assert!((score_of(&s, 0) - 2.0 * delta).abs() < 0.03, "{s:?}");
        // The score is the absolute Shapley value: the negative coefficient is reported positive.
        assert!((score_of(&s, 1) - 3.0 * delta).abs() < 0.03, "{s:?}");
        assert_eq!(s[0].0, 1, "ranked by score, largest first");
    }
}

