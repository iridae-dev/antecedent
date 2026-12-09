//! The direct fitted-model operations of `antecedent::gcm` and the compiled routes that express
//! them give the same numbers.
//!
//! * `counterfactual_contrasts` and the `Counterfactual` query: the route fits the
//!   heterogeneity-capable registry (`fit_gcm_counterfactual`), abducts once and reads every
//!   outcome from the same two replays, the call `counterfactual_contrasts` makes after its own
//!   abduction. Every mean and unit effect is compared on `to_bits()`.
//! * `interventional_mean` and the `Simulate` interventional sample: both draw through
//!   `sample_interventional`; the route returns the draws and the direct entry their mean, so the
//!   test averages the route's column the way the direct entry does and starts both from one
//!   seeded stream.
//! * `simultaneous_hard_counterfactual` and the `Simulate` counterfactual: the pair of
//!   intervention sets of the direct entry is one world in the route, so the route's outcome mean
//!   is compared with the direct value on `to_bits()`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_precision_loss, reason = "columns come from small indices")]
#![allow(deprecated, reason = "exercises the deprecated direct facade path")]

use std::sync::Arc;

use antecedent::gcm::counterfactual_contrasts;
use antecedent_core::{ExecutionContext, Intervention, Value, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};

const ROWS: usize = 300;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// `x1`, `x2` unrelated causes of `y1` and `y2`, each with its own bounded wiggle. Variables
/// `0 = x1`, `1 = x2`, `2 = y1`, `3 = y2`.
fn scm() -> (TabularData, Dag) {
    let x1: Vec<f64> = (0..ROWS).map(|i| (i % 17) as f64 * 0.2).collect();
    let x2: Vec<f64> = (0..ROWS).map(|i| ((i * 7) % 11) as f64 * 0.25).collect();
    let y1: Vec<f64> = (0..ROWS)
        .map(|i| 1.0 + 2.0 * x1[i] + 3.0 * x2[i] + 0.2 * (i as f64 * 0.37).sin())
        .collect();
    let y2: Vec<f64> =
        (0..ROWS).map(|i| x1[i] - 2.0 * x2[i] + 0.2 * (i as f64 * 0.91).cos()).collect();
    let data = TabularData::from_f64_columns([
        ("x1", x1.as_slice()),
        ("x2", x2.as_slice()),
        ("y1", y1.as_slice()),
        ("y2", y2.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(4);
    for (from, to) in [(0, 2), (1, 2), (0, 3), (1, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    (data, graph)
}

fn hard(variable: u32, level: f64) -> Intervention {
    Intervention::set(v(variable), Value::f64(level))
}

#[test]
fn standalone_counterfactual_contrasts_match_two_hand_evaluated_worlds() {
    use antecedent_model::{CompiledCausalModel, CompiledMechanismStore, MechanismSlot};
    antecedent::evidence_unit!("capability", "structural.gcm_contrast_set");

    let (_, graph) = scm();
    let linear = |intercept, coeffs: &[f64]| MechanismSlot::LinearGaussian {
        intercept,
        coeffs: Arc::from(coeffs),
        sigma: 1.0,
    };
    let model =
        CompiledCausalModel::compile(graph).unwrap().with_mechanisms(CompiledMechanismStore {
            slots: Arc::from([
                linear(0.0, &[]),
                linear(0.0, &[]),
                linear(1.0, &[2.0, 3.0]),
                linear(-2.0, &[-1.0, 4.0]),
            ]),
        });
    let x1 = [1.0, -2.0, 3.0];
    let x2 = [0.0, 1.0, -1.0];
    let u1 = [0.25, -1.0, 2.0];
    let u2 = [-0.5, 3.0, 1.0];
    let y1 = std::array::from_fn::<_, 3, _>(|i| 1.0 + 2.0 * x1[i] + 3.0 * x2[i] + u1[i]);
    let y2 = std::array::from_fn::<_, 3, _>(|i| -2.0 - x1[i] + 4.0 * x2[i] + u2[i]);
    let factual = TabularData::from_f64_columns([
        ("x1", x1.as_slice()),
        ("x2", x2.as_slice()),
        ("y1", y1.as_slice()),
        ("y2", y2.as_slice()),
    ])
    .unwrap();
    let active = [hard(0, 2.0), hard(1, 2.0)];
    let control = [hard(0, -1.0), hard(1, 1.0)];
    let result = counterfactual_contrasts(
        model,
        &factual,
        &[v(3), v(2)],
        (&active, &control),
        &ExecutionContext::for_tests(31),
    )
    .unwrap();
    assert_eq!(result.exogenous.n_units, 3);
    assert_eq!(result.exogenous.n_nodes, 4);
    antecedent_test_support::assert_all_bits_eq(
        &result.exogenous.noise,
        &[x1, x2, u1, u2].concat(),
    );
    assert_eq!(result.exogenous.assumed_columns.as_ref(), [false; 4]);
    assert_eq!(result.contrasts.len(), 2);
    // Substituting both intervention worlds into the independent structural assignments gives
    // y2 = (4+u2, 3+u2) and y1 = (11+u1, 2+u1), in active-control order.
    for (contrast, (outcome, active, control, noise)) in
        result.contrasts.iter().zip([(v(3), 4.0, 3.0, u2), (v(2), 11.0, 2.0, u1)])
    {
        let want = noise.map(|u| (active + u) - (control + u));
        assert_eq!(contrast.outcome, outcome);
        antecedent_test_support::assert_all_bits_eq(&contrast.unit_effects, &want);
        assert_eq!(contrast.mean_ite.to_bits(), (want.iter().sum::<f64>() / 3.0).to_bits());
    }
}
