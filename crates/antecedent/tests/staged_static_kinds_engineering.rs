//! Engineering tests of the surface `staged_static_kinds.rs` covers. `staged_static_kinds.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::{AcceptedGraph, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, CounterfactualQuery, ExecutionContext, Intervention, MediationContrast,
    MediationQuery, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use std::sync::Arc;

fn naive_ols_slope(a: &[f64], y: &[f64]) -> f64 {
    let n = a.len() as f64;
    let mean_a = a.iter().sum::<f64>() / n;
    let mean_y = y.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for (ai, yi) in a.iter().zip(y) {
        let da = ai - mean_a;
        num += da * (yi - mean_y);
        den += da * da;
    }
    num / den
}

fn naive_parent_contrasts(a: &[f64], m: &[f64], y: &[f64], delta: f64) -> (f64, f64) {
    let mut xtx = [[0.0; 3]; 3];
    let mut xty = [0.0; 3];
    for i in 0..a.len() {
        let row = [1.0, a[i], m[i]];
        for r in 0..3 {
            xty[r] += row[r] * y[i];
            for c in 0..3 {
                xtx[r][c] += row[r] * row[c];
            }
        }
    }
    let mut aug = [
        [xtx[0][0], xtx[0][1], xtx[0][2], xty[0]],
        [xtx[1][0], xtx[1][1], xtx[1][2], xty[1]],
        [xtx[2][0], xtx[2][1], xtx[2][2], xty[2]],
    ];
    for col in 0..3 {
        let mut pivot = col;
        for r in (col + 1)..3 {
            if aug[r][col].abs() > aug[pivot][col].abs() {
                pivot = r;
            }
        }
        aug.swap(col, pivot);
        let diag = aug[col][col];
        for c in col..4 {
            aug[col][c] /= diag;
        }
        for r in 0..3 {
            if r == col {
                continue;
            }
            let f = aug[r][col];
            for c in col..4 {
                aug[r][c] -= f * aug[col][c];
            }
        }
    }
    (aug[1][3] * delta, aug[2][3] * 2.0 * delta)
}

/// Least-squares coefficients of `y` on an intercept and `columns`, by the normal equations
/// solved with partial-pivoting Gauss-Jordan elimination: `[intercept, b_1, ..., b_k]`.
fn ols_coefficients(columns: &[&[f64]], y: &[f64]) -> Vec<f64> {
    let k = columns.len() + 1;
    let row = |i: usize| -> Vec<f64> {
        std::iter::once(1.0).chain(columns.iter().map(|column| column[i])).collect()
    };
    let mut aug = vec![vec![0.0; k + 1]; k];
    for i in 0..y.len() {
        let x = row(i);
        for r in 0..k {
            aug[r][k] += x[r] * y[i];
            for c in 0..k {
                aug[r][c] += x[r] * x[c];
            }
        }
    }
    for col in 0..k {
        let pivot =
            (col..k).max_by(|&a, &b| aug[a][col].abs().total_cmp(&aug[b][col].abs())).unwrap();
        aug.swap(col, pivot);
        let diag = aug[col][col];
        for c in col..=k {
            aug[col][c] /= diag;
        }
        for r in 0..k {
            if r != col {
                let f = aug[r][col];
                for c in col..=k {
                    aug[r][c] -= f * aug[col][c];
                }
            }
        }
    }
    aug.iter().map(|r| r[k]).collect()
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[test]
fn confounded_static_kinds_are_not_the_observational_association() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/staged_static_kinds/confounded.json"
    ))
    .unwrap();
    let z: Vec<_> = (0..500).map(|i| (f64::from(i) * 0.41).cos()).collect();
    let a: Vec<_> =
        (0..500).map(|i| (f64::from(i) * 0.71).sin() + 0.4 * (f64::from(i) * 0.41).cos()).collect();
    let m: Vec<_> = a
        .iter()
        .zip(&z)
        .enumerate()
        .map(|(i, (a, z))| 2.0 * a + 0.5 * z + (i as f64 * 1.13).cos())
        .collect();
    let y: Vec<_> = a
        .iter()
        .zip(&m)
        .zip(&z)
        .enumerate()
        .map(|(i, ((a, m), z))| 3.0 * a + 4.0 * m + 5.0 * z + 0.1 * (i as f64 * 0.31).sin())
        .collect();
    let control = pin["control"].as_f64().unwrap();
    let active = pin["active"].as_f64().unwrap();
    let delta = active - control;
    let (naive_nde, naive_nie) = naive_parent_contrasts(&a, &m, &y, delta);
    let naive_ite = naive_ols_slope(&a, &y) * delta;
    assert!(
        (naive_nde - pin["direct"].as_f64().unwrap()).abs() > pin["tolerance"].as_f64().unwrap()
    );
    assert!(
        (naive_nie - pin["indirect"].as_f64().unwrap()).abs() > pin["tolerance"].as_f64().unwrap()
    );
    assert!(
        (naive_ite - pin["counterfactual_mean"].as_f64().unwrap()).abs()
            > pin["tolerance"].as_f64().unwrap()
    );
    let data = TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let mut dag = Dag::with_variables(4);
    for (s, t) in [(0, 1), (0, 2), (1, 2), (3, 0), (3, 1), (3, 2)] {
        dag.insert_directed(DenseNodeId::from_raw(s), DenseNodeId::from_raw(t)).unwrap();
    }
    // The mediation route regresses every node on its graph parents by least squares, and the
    // natural effects are path sums of those coefficients: direct `delta b_a`, total
    // `delta (b_a + b_m g_a)`, indirect total minus direct, for `y ~ 1 + a + m + z` and
    // `m ~ 1 + a + z`. These are the closed forms on these exact rows; recovery of the structural
    // truth by that estimator is measured over repeated samples by
    // `mediation_nde_frequentist_nominal_90_coverage` and
    // `mediation_nie_frequentist_nominal_90_coverage` in `static_measurement.rs`.
    let outcome_fit = ols_coefficients(&[&a, &m, &z], &y);
    let mediator_fit = ols_coefficients(&[&a, &z], &m);
    let direct = delta * outcome_fit[1];
    let total = delta * (outcome_fit[1] + outcome_fit[2] * mediator_fit[1]);
    let exact: std::collections::HashMap<&str, f64> =
        [("direct", direct), ("indirect", total - direct), ("total", total)].into();
    let ctx = ExecutionContext::for_tests(13);
    for (key, contrast) in [
        ("direct", MediationContrast::NaturalDirect),
        ("indirect", MediationContrast::NaturalIndirect),
        ("total", MediationContrast::Total),
    ] {
        let mut query = MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            Arc::from([VariableId::from_raw(1)]),
            contrast,
        );
        query.control = Intervention::set(query.treatment, Value::f64(control));
        query.active = Intervention::set(query.treatment, Value::f64(active));
        let result = Study::tabular(data.clone())
            .graph(dag.clone())
            .query(CausalQuery::Mediation(query))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .prepare(&ctx)
            .unwrap()
            .estimate(&data, &ctx)
            .unwrap();
        assert!(
            (result.estimate().as_effect().unwrap().ate - exact[key]).abs() < 1e-7,
            "{key}: {:?} vs exact {}",
            result.estimate(),
            exact[key]
        );
    }
    let query = CounterfactualQuery::new(
        VariableId::from_raw(2),
        Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(active))]),
    )
    .with_control_level(control);
    let result = Study::tabular(data.clone())
        .graph(dag)
        .query(CausalQuery::Counterfactual(query))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap()
        .estimate(&data, &ctx)
        .unwrap();
    let cf = result.counterfactual().unwrap();
    // That the counterfactual mean recovers the structural 6.6 is measured over repeated
    // samples by `counterfactual_dag_given_confounded_frequentist_point` in
    // `grid_functional_effect_measurement.rs`.
    assert!(cf.mean_ite.is_finite());
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("gcm.fit"));
    assert!((cf.mean_ite - naive_ite).abs() > pin["tolerance"].as_f64().unwrap());
}

#[test]
fn accepted_counterfactual_matches_explicit() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/staged_static_kinds/expected.json"
    ))
    .unwrap();
    let a: Vec<_> = (0..500).map(|i| (f64::from(i) * 0.71).sin()).collect();
    let m: Vec<_> = a.iter().enumerate().map(|(i, a)| 2.0 * a + (i as f64 * 1.13).cos()).collect();
    let y: Vec<_> = a
        .iter()
        .zip(&m)
        .enumerate()
        .map(|(i, (a, m))| 3.0 * a + 4.0 * m + 0.1 * (i as f64 * 0.31).sin())
        .collect();
    let data = TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let mut dag = Dag::with_variables(3);
    for (s, t) in [(0, 1), (0, 2), (1, 2)] {
        dag.insert_directed(DenseNodeId::from_raw(s), DenseNodeId::from_raw(t)).unwrap();
    }
    let query = CounterfactualQuery::new(
        VariableId::from_raw(2),
        Arc::from([Intervention::set(
            VariableId::from_raw(0),
            Value::f64(pin["active"].as_f64().unwrap()),
        )]),
    )
    .with_control_level(pin["control"].as_f64().unwrap());
    let ctx = ExecutionContext::for_tests(13);
    let explicit = Study::tabular(data.clone())
        .graph(dag.clone())
        .query(CausalQuery::Counterfactual(query.clone()))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap()
        .estimate(&data, &ctx)
        .unwrap();
    let accepted = Study::tabular(data.clone())
        .graph(AcceptedGraph::from(dag))
        .query(CausalQuery::Counterfactual(query))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap()
        .estimate(&data, &ctx)
        .unwrap();
    assert_eq!(accepted.structure_source, antecedent::StructureSource::Accepted);
    assert_eq!(explicit.structure_source, antecedent::StructureSource::Explicit);
    assert_eq!(accepted.logical_plan.estimator.as_deref(), Some("gcm.fit"));
    let explicit_cf = explicit.counterfactual().unwrap();
    let accepted_cf = accepted.counterfactual().unwrap();
    assert!((accepted_cf.mean_ite - explicit_cf.mean_ite).abs() < 1e-12);
    assert_eq!(accepted_cf.unit_effects, explicit_cf.unit_effects);
    assert!(accepted.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
}

#[test]
fn permitting_nested_interventions_preserves_flat_effects() {
    let a = [0.0, 1.0, 2.0];
    let data = TabularData::from_f64_columns([("a", a.as_slice()), ("y", a.as_slice())]).unwrap();
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let context = ExecutionContext::for_tests(1);
    let estimate = |allow_nested| {
        let mut query = CounterfactualQuery::new(
            VariableId::from_raw(1),
            [Intervention::set(VariableId::from_raw(0), Value::f64(1.0))],
        );
        query.allow_nested = allow_nested;
        Study::tabular(data.clone())
            .graph(graph.clone())
            .query(CausalQuery::Counterfactual(query))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .prepare(&context)
            .unwrap()
            .estimate_retained(&context)
            .unwrap()
    };
    let plain = estimate(false);
    let permitted = estimate(true);
    let plain = plain.counterfactual().unwrap();
    let contrasts = permitted.counterfactual_contrasts().unwrap();
    assert_eq!(contrasts.contrasts.len(), 1);
    let permitted = contrasts.primary();
    assert_eq!(permitted.unit_effects.len(), a.len());
    assert!((plain.mean_ite - 1.0).abs() < 1e-8);
    assert!((permitted.mean_ite - plain.mean_ite).abs() < 1e-12);
    assert!(
        permitted
            .unit_effects
            .iter()
            .zip(plain.unit_effects.iter())
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
}
