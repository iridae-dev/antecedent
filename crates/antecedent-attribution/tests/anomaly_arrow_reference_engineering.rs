//! Engineering tests of the surface `anomaly_arrow_reference.rs` covers. `anomaly_arrow_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_attribution::score_anomalies;
use antecedent_core::{
    AnomalyAttributionQuery, AnomalyReference, CausalSchemaBuilder, MeasurementSpec, RoleHint,
    SmallRoleSet, ValueType, VariableId,
};
use antecedent_data::column::{Float64Column, ValidityBitmap};
use antecedent_data::{OwnedColumn, OwnedColumnarStorage, TabularData};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_model::{CompiledCausalModel, CompiledMechanismStore, MechanismSlot};
use serde_json::Value;

fn reference() -> Value {
    serde_json::from_str(include_str!("oracle_data/anomaly_arrow_reference.json"))
        .expect("frozen reference")
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the fixture uses bounded nonnegative graph dimensions"
)]
fn data_for(columns: &[Vec<f64>]) -> TabularData {
    let n = columns[0].len();
    let mut b = CausalSchemaBuilder::new();
    for k in 0..columns.len() {
        b.add_variable(
            format!("v{k}"),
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
        .iter()
        .enumerate()
        .map(|(k, v)| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(k as u32),
                    Arc::from(v.clone()),
                    validity.clone(),
                )
                .unwrap(),
            )
        })
        .collect();
    TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap())
}

fn linear(intercept: f64, coeffs: &[f64], sigma: f64) -> MechanismSlot {
    MechanismSlot::LinearGaussian { intercept, coeffs: Arc::from(coeffs), sigma }
}

fn f(value: &Value) -> f64 {
    value.as_f64().expect("number")
}

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!((got - want).abs() <= tol * (1.0 + want.abs()), "{what}: {got} vs {want}");
}

/// x -> y -> z with the chord x -> z, mechanisms from the reference's model block.
fn chain(reference: &Value) -> (CompiledCausalModel, TabularData) {
    let m = &reference["model"];
    let rows = reference["rows"].as_array().expect("rows");
    let col = |k: usize| rows.iter().map(|r| f(&r[k])).collect::<Vec<_>>();
    let data = data_for(&[col(0), col(1), col(2)]);
    let mut g = Dag::with_variables(3);
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        g.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    let store = CompiledMechanismStore {
        slots: Arc::from([
            linear(f(&m["a0"]), &[], 1.0),
            linear(f(&m["a1"]), &[f(&m["b1"])], 1.0),
            linear(f(&m["a2"]), &[f(&m["b2"]), f(&m["c2"])], 1.0),
        ]),
    };
    (CompiledCausalModel::compile(g).unwrap().with_mechanisms(store), data)
}

fn check_case(reference: &Value, case: &Value, query_reference: AnomalyReference) {
    let (model, data) = chain(reference);
    let q = AnomalyAttributionQuery::new([VariableId::from_raw(2)], 100)
        .with_reference(query_reference);
    let scores = &antecedent_attribution::score_anomalies(&model, &data, &q).unwrap()[0];
    assert_eq!(scores.noise_components.len(), 3);
    for (i, want) in case["rows"].as_array().unwrap().iter().enumerate() {
        close(scores.scores[i], f(&want["score"]), 1e-11, &format!("row {i} score"));
        close(scores.baseline_scores[i], f(&want["baseline"]), 1e-11, &format!("row {i} baseline"));
        let mut sum = 0.0;
        for (j, phi) in want["phi"].as_array().unwrap().iter().enumerate() {
            let got = scores.noise_contributions[i * 3 + j];
            close(got, f(phi), 1e-10, &format!("row {i} phi {j}"));
            sum += got;
        }
        // Efficiency of the exact game, from the product's published numbers.
        close(sum, scores.scores[i] - scores.baseline_scores[i], 1e-10, "efficiency");
    }
}

#[test]
fn empirical_reference_uses_the_median_and_scaled_mad_of_the_target_column() {
    let r = reference();
    let case = &r["empirical"];
    // The reference scores against its own recomputed (center, scale): a Fixed query at the
    // reference's median / 1.4826 MAD must agree with the Empirical query to the last bits.
    check_case(&r, case, AnomalyReference::Empirical);
    let (model, data) = chain(&r);
    let q = AnomalyAttributionQuery::new([VariableId::from_raw(2)], 100);
    let emp = &score_anomalies(&model, &data, &q).unwrap()[0];
    let fixed = &score_anomalies(
        &model,
        &data,
        &q.clone().with_reference(AnomalyReference::fixed(f(&case["center"]), f(&case["scale"]))),
    )
    .unwrap()[0];
    for i in 0..emp.scores.len() {
        close(emp.scores[i], fixed.scores[i], 1e-12, "empirical vs fixed at the reference values");
    }
}

#[test]
#[allow(clippy::float_cmp, reason = "the fixture checks exact values")]
fn degenerate_bulk_falls_back_to_the_mean_absolute_deviation_then_to_one() {
    let r = reference();
    let d = &r["degenerate"];
    let z: Vec<f64> = d["z"].as_array().unwrap().iter().map(f).collect();
    // A single-node model so that the target column is exactly the sample under test.
    let data = data_for(std::slice::from_ref(&z));
    let model = CompiledCausalModel::compile(Dag::with_variables(1))
        .unwrap()
        .with_mechanisms(CompiledMechanismStore { slots: Arc::from([linear(0.0, &[], 1.0)]) });
    let q = AnomalyAttributionQuery::new([VariableId::from_raw(0)], 100);
    let emp = &score_anomalies(&model, &data, &q).unwrap()[0];
    let fixed_q =
        q.clone().with_reference(AnomalyReference::fixed(f(&d["center"]), f(&d["scale"])));
    let fixed = &score_anomalies(&model, &data, &fixed_q).unwrap()[0];
    for i in 0..z.len() {
        close(emp.scores[i], fixed.scores[i], 1e-12, "mean-absolute-deviation fallback");
    }
    // Every value identical: scale 1 and centre at the value, so every score is exactly zero.
    let same = data_for(&[vec![5.0; 6]]);
    let out = &score_anomalies(&model, &same, &q).unwrap()[0];
    assert!(out.scores.iter().all(|s| *s == 0.0), "{:?}", out.scores);
    assert_eq!(f(&d["all_same_scale"]), 1.0);
}

#[test]
fn far_tail_scores_follow_the_exact_tail_across_the_asymptotic_switch() {
    let r = reference();
    let data = data_for(&[vec![0.0, 1.0, -1.0]]);
    let model = CompiledCausalModel::compile(Dag::with_variables(1))
        .unwrap()
        .with_mechanisms(CompiledMechanismStore { slots: Arc::from([linear(0.0, &[], 1.0)]) });
    for point in r["tail"].as_array().unwrap() {
        let z = f(&point["z"]);
        // A one-row table whose value sits z scales from a unit-scale centre.
        let one = data_for(&[vec![z]]);
        let q = AnomalyAttributionQuery::new([VariableId::from_raw(0)], 10)
            .with_reference(AnomalyReference::fixed(0.0, 1.0));
        let got = score_anomalies(&model, &one, &q).unwrap()[0].scores[0];
        close(got, f(&point["score"]), 1e-9, &format!("z={z}"));
    }
    let _ = data;
    // A deviation of 1e200 scales overflows `z^2`: refused rather than scored as infinite.
    let huge = data_for(&[vec![1e200]]);
    let q = AnomalyAttributionQuery::new([VariableId::from_raw(0)], 10)
        .with_reference(AnomalyReference::fixed(0.0, 1.0));
    assert!(score_anomalies(&model, &huge, &q).is_err());
}

