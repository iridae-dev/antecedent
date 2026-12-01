//! Engineering tests of the surface `gcm_sampling_reference.rs` covers. `gcm_sampling_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint,
    SmallRoleSet, ValueType, VariableId,
};
use antecedent_data::column::{Float64Column, ValidityBitmap};
use antecedent_data::{OwnedColumn, OwnedColumnarStorage, TabularData};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_model::{
    CompiledCausalModel, CompiledMechanismStore, DoSampleResult, KdeDoSampler,
    MechanismSlot, WeightingDoSampler,
};
use serde_json::Value as Json;

fn reference() -> Json {
    serde_json::from_str(include_str!("oracle_data/gcm_sampling_reference.json")).unwrap()
}

fn floats(v: &Json) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn near(got: f64, want: f64, rel: f64, what: &str) {
    assert!((got - want).abs() <= rel * want.abs().max(1e-300), "{what}: {got} vs {want}");
}

fn linear(intercept: f64, coeffs: &[f64], sigma: f64) -> MechanismSlot {
    MechanismSlot::LinearGaussian { intercept, coeffs: Arc::from(coeffs.to_vec()), sigma }
}

fn table(columns: &[(&str, &[f64])]) -> TabularData {
    let mut b = CausalSchemaBuilder::new();
    for (name, _) in columns {
        b.add_variable(
            *name,
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let n = columns[0].1.len();
    let validity = ValidityBitmap::all_valid(n);
    let cols = columns
        .iter()
        .enumerate()
        .map(|(i, (_, v))| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(u32::try_from(i).unwrap()),
                    Arc::from(v.to_vec()),
                    validity.clone(),
                )
                .unwrap(),
            )
        })
        .collect();
    TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap())
}

fn model(edges: &[(u32, u32)], n: u32, slots: Vec<MechanismSlot>) -> CompiledCausalModel {
    let mut g = Dag::with_variables(n);
    for &(a, b) in edges {
        g.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    CompiledCausalModel::compile(g)
        .unwrap()
        .with_mechanisms(CompiledMechanismStore { slots: Arc::from(slots) })
}

#[test]
fn the_weighting_sampler_honours_cancellation_and_the_memory_limit() {
    use antecedent_model::ModelError;
    let (z, t, y) = ([0.0, 1.0, 2.0, 3.0], [0.1, 0.9, 2.2, 2.8], [1.0, 2.0, 3.0, 4.0]);
    let m = model(
        &[(0, 1), (0, 2), (1, 2)],
        3,
        vec![linear(0.0, &[], 1.0), linear(0.0, &[1.0], 1.0), linear(0.0, &[0.0, 0.0], 1.0)],
    );
    let data = table(&[("z", &z), ("t", &t), ("y", &y)]);
    let sampler = WeightingDoSampler::new(VariableId::from_raw(1), VariableId::from_raw(2));
    assert!(sampler.estimate(&m, &data, 1.0, &ExecutionContext::for_tests(1)).is_ok());

    let cancelled = ExecutionContext::for_tests(1);
    cancelled.cancellation.cancel();
    let err = sampler.estimate(&m, &data, 1.0, &cancelled).unwrap_err();
    assert!(matches!(err, ModelError::Cancelled), "{err:?}");

    let tight = ExecutionContext::for_tests(1).with_memory_limit(Some(8));
    let err = sampler.estimate(&m, &data, 1.0, &tight).unwrap_err();
    assert!(matches!(err, ModelError::ResourceLimit { .. }), "{err:?}");

    // The root branch is bound by the same account.
    let root = model(&[(0, 1)], 2, vec![linear(0.0, &[], 1.0), linear(0.0, &[0.0], 1.0)]);
    let rdata = table(&[("t", &t), ("y", &y)]);
    let rs = WeightingDoSampler::new(VariableId::from_raw(0), VariableId::from_raw(1));
    let err = rs.estimate(&root, &rdata, 0.1, &cancelled).unwrap_err();
    assert!(matches!(err, ModelError::Cancelled), "{err:?}");
    let err = rs.estimate(&root, &rdata, 0.1, &tight).unwrap_err();
    assert!(matches!(err, ModelError::ResourceLimit { .. }), "{err:?}");
}

#[test]
#[allow(clippy::float_cmp, reason = "the fixture checks exact values")]
fn the_root_matching_window_selects_exactly_the_units_the_definition_selects() {
    let ctx = ExecutionContext::for_tests(1);
    for case in reference()["root"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (t, y) = (floats(&case["t"]), floats(&case["y"]));
        let m = model(&[(0, 1)], 2, vec![linear(0.0, &[], 1.0), linear(0.0, &[0.0], 1.0)]);
        let data = table(&[("t", &t), ("y", &y)]);
        let sampler = WeightingDoSampler::new(VariableId::from_raw(0), VariableId::from_raw(1))
            .with_root_match_tolerance(case["tolerance"].as_f64().unwrap());
        let want = floats(&case["selected"]);
        let got = sampler.estimate(&m, &data, case["t0"].as_f64().unwrap(), &ctx);
        if want.is_empty() {
            assert!(got.is_err(), "{name}: no unit in the window is a refusal");
            continue;
        }
        let got = got.unwrap();
        assert_eq!(got.values.to_vec(), want, "{name}");
        assert!(got.weights.iter().all(|w| *w == 1.0), "{name}: unit weights");
    }
    // A negative or non-finite window is refused, not treated as exact matching.
    let data = table(&[("t", &[0.0, 1.0]), ("y", &[1.0, 2.0])]);
    let m = model(&[(0, 1)], 2, vec![linear(0.0, &[], 1.0), linear(0.0, &[0.0], 1.0)]);
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        let sampler = WeightingDoSampler::new(VariableId::from_raw(0), VariableId::from_raw(1))
            .with_root_match_tolerance(bad);
        assert!(sampler.estimate(&m, &data, 1.0, &ExecutionContext::for_tests(1)).is_err());
    }
}

#[test]
fn the_kernel_density_matches_the_definition_including_the_bandwidth_floor() {
    for case in reference()["density"].as_array().unwrap() {
        let result = DoSampleResult {
            values: Arc::from(floats(&case["values"])),
            weights: Arc::from([]),
            method: Arc::from("kde"),
            notes: Vec::new(),
            accept_rate: None,
            bandwidth: case["bandwidth"].as_f64(),
            ess: None,
        };
        for (x, want) in floats(&case["points"]).into_iter().zip(floats(&case["density"])) {
            let got = KdeDoSampler::density(&result, x);
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1e-300) + 1e-300,
                "bandwidth {:?} at {x}: {got} vs {want}",
                case["bandwidth"]
            );
        }
    }
}

#[test]
fn the_silverman_bandwidth_reference_agrees_on_the_frozen_samples() {
    // The weighting sampler reports the shared rule floored at 1e-8; the frozen samples cover a
    // 1e6 offset (where the variance is computed from centred sums) and a wide range.
    let ctx = ExecutionContext::for_tests(1);
    let m = model(
        &[(0, 1), (0, 2), (1, 2)],
        3,
        vec![linear(0.0, &[], 1.0), linear(0.0, &[0.0], 1.0), linear(0.0, &[0.0, 0.0], 1.0)],
    );
    for case in reference()["bandwidth_samples"].as_array().unwrap() {
        let t = floats(&case["x"]);
        let z = vec![0.0; t.len()];
        let data = table(&[("z", &z), ("t", &t), ("y", &z)]);
        let sampler = WeightingDoSampler::new(VariableId::from_raw(1), VariableId::from_raw(2));
        let got = sampler.estimate(&m, &data, t[0], &ctx).unwrap();
        near(got.bandwidth.unwrap(), case["h"].as_f64().unwrap().max(1e-8), 1e-9, "bandwidth");
    }
}

