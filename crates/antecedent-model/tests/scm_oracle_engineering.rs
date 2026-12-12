//! Engineering tests of the surface `scm_oracle.rs` covers. `scm_oracle.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use std::sync::Arc;

use antecedent_core::{
    CausalSchemaBuilder, MeasurementSpec, RoleHint, SmallRoleSet, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_model::{
    CompiledCausalModel, MechanismFamily, MechanismRegistry, MechanismSlot, SelectionPolicy,
    kalman_filter, rts_smooth,
};
use serde_json::Value as JsonValue;

fn idx_f64(i: usize) -> f64 {
    f64::from(u32::try_from(i).expect("test index fits u32"))
}

fn json_usize(value: &JsonValue, label: &str) -> usize {
    usize::try_from(value.as_u64().expect(label)).expect("fits usize")
}

fn fixture(path: &str) -> JsonValue {
    let raw = match path {
        "mechanisms" => {
            include_str!(
                "../../../assurance/verification/conformance/gcm/discrete_hierarchical_glm/expected.json"
            )
        }
        "bvar" => include_str!(
            "../../../assurance/verification/conformance/gcm/minnesota_bvar/expected.json"
        ),
        "lgssm" => {
            include_str!("../../../assurance/verification/conformance/gcm/lgssm/expected.json")
        }
        "gp" => include_str!(
            "../../../assurance/verification/conformance/gcm/gaussian_process/expected.json"
        ),
        "do" => include_str!(
            "../../../assurance/verification/conformance/gcm/do_sampling_grid/expected.json"
        ),
        _ => panic!("unknown fixture"),
    };
    serde_json::from_str(raw).expect("fixture JSON")
}

fn table(names: &[&str], columns: Vec<Vec<f64>>) -> TabularData {
    let n = columns[0].len();
    let mut builder = CausalSchemaBuilder::new();
    for name in names {
        builder
            .add_variable(
                *name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let schema = builder.build().unwrap();
    let columns = columns
        .into_iter()
        .enumerate()
        .map(|(index, values)| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(u32::try_from(index).expect("fit")),
                    Arc::from(values),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            )
        })
        .collect();
    TabularData::new(OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap())
}

#[test]
fn minnesota_bvar_matches_independent_standardized_ridge_solve() {
    let expected = fixture("bvar");
    let n = json_usize(&expected["data"]["n"], "n");
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for index in 0..n {
        let i = idx_f64(index);
        let first = (0.13 * i).sin();
        let second = (0.07 * i).cos();
        x1.push(first);
        x2.push(second);
        y.push(1.1 + 0.75 * first - 0.35 * second + 0.12 * (0.41 * i).sin());
    }
    let data = table(&["x1", "x2", "y"], vec![x1, x2, y]);
    let mut graph = Dag::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    let compiled = CompiledCausalModel::compile(graph).unwrap();
    let (store, _) = MechanismRegistry::with_bayesian_families()
        .assign_and_fit_kernel(
            &compiled,
            &data,
            SelectionPolicy::RequireFamily(MechanismFamily::Bvar),
        )
        .unwrap();
    let MechanismSlot::Bvar { intercept, coeffs, sigma } = store.get(DenseNodeId::from_raw(2))
    else {
        panic!("BVAR slot");
    };
    let tolerance = expected["acceptance"]["atol"].as_f64().unwrap();
    assert!((*intercept - expected["reference"]["intercept"].as_f64().unwrap()).abs() <= tolerance);
    let targets = expected["reference"]["coefficients"].as_array().unwrap();
    assert_eq!(coeffs.len(), targets.len(), "one slope per parent");
    for (actual, target) in coeffs.iter().zip(targets) {
        assert!((*actual - target.as_f64().unwrap()).abs() <= tolerance);
    }
    assert!(
        (*sigma - expected["reference"]["data_residual_sigma"].as_f64().unwrap()).abs()
            <= tolerance
    );
}

#[test]
fn kalman_filter_and_rts_smoother_match_clean_room_recursion() {
    let expected = fixture("lgssm");
    let p = &expected["parameters"];
    let observations: Vec<f64> = serde_json::from_value(expected["observations"].clone()).unwrap();
    let (filtered_mean, filtered_variance, predicted_mean, predicted_variance) = kalman_filter(
        &observations,
        p["a"].as_f64().unwrap(),
        p["process_variance"].as_f64().unwrap(),
        p["observation_variance"].as_f64().unwrap(),
        p["initial_mean"].as_f64().unwrap(),
        p["initial_variance"].as_f64().unwrap(),
    );
    let (smoothed_mean, smoothed_variance, lag_one_covariance) = rts_smooth(
        &observations,
        p["a"].as_f64().unwrap(),
        p["process_variance"].as_f64().unwrap(),
        p["observation_variance"].as_f64().unwrap(),
        p["initial_mean"].as_f64().unwrap(),
        p["initial_variance"].as_f64().unwrap(),
    );
    let tolerance = expected["acceptance"]["atol"].as_f64().unwrap();
    for (name, actual) in [
        ("filtered_mean", filtered_mean),
        ("filtered_variance", filtered_variance),
        ("predicted_mean", predicted_mean),
        ("predicted_variance", predicted_variance),
        ("smoothed_mean", smoothed_mean),
        ("smoothed_variance", smoothed_variance),
        ("lag_one_covariance", lag_one_covariance),
    ] {
        let target = expected["reference"][name].as_array().unwrap();
        for (actual, target) in actual.iter().zip(target) {
            assert!((*actual - target.as_f64().unwrap()).abs() <= tolerance, "{name}");
        }
    }
}
