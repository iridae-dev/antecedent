//! Frozen structural truth through the supported staged handle.
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::estimate::validate_static_pair;
use antecedent::{AcceptedGraph, EstimatorId, IdentifierId, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, CounterfactualQuery, ExecutionContext, Intervention, MediationContrast,
    MediationQuery, NestedCounterfactualQuery, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use std::sync::Arc;

#[test]
fn static_kinds_known_truth() {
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
    let control = pin["control"].as_f64().unwrap();
    let active = pin["active"].as_f64().unwrap();
    let ctx = ExecutionContext::for_tests(13);
    for (key, contrast) in [
        ("direct", MediationContrast::NaturalDirect),
        ("indirect", MediationContrast::NaturalIndirect),
        ("total", MediationContrast::Total),
    ] {
        for accepted in [false, true] {
            for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
                let mut query = MediationQuery::binary(
                    VariableId::from_raw(0),
                    VariableId::from_raw(2),
                    Arc::from([VariableId::from_raw(1)]),
                    contrast,
                );
                query.control = Intervention::set(query.treatment, Value::f64(control));
                query.active = Intervention::set(query.treatment, Value::f64(active));
                let builder = if accepted {
                    Study::tabular(data.clone()).graph(AcceptedGraph::from(dag.clone()))
                } else {
                    Study::tabular(data.clone()).graph(dag.clone())
                };
                let study = builder
                    .query(CausalQuery::Mediation(query))
                    .refute(suite)
                    .bootstrap_replicates(0)
                    .build()
                    .unwrap();
                let prepared = study.prepare(&ctx).unwrap();
                let result = prepared.estimate(&data, &ctx).unwrap();
                // The direct effect is estimated to 5e-4 here; the pinned band governs the
                // indirect and total effects, which carry the mediator's sampling error (0.018).
                let band = if key == "direct" { 3e-3 } else { pin["tolerance"].as_f64().unwrap() };
                assert!(
                    (result.estimate().as_effect().unwrap().ate - pin[key].as_f64().unwrap()).abs()
                        < band,
                    "{key}: {:?}",
                    result.estimate()
                );
                assert!(
                    result.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached")
                );
                assert_eq!(
                    result.refutations.len(),
                    match suite {
                        RefuteSuite::None => 0,
                        RefuteSuite::Cheap => 2,
                        _ => 3,
                    }
                );
            }
        }
    }
    let query = CounterfactualQuery::new(
        VariableId::from_raw(2),
        Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(active))]),
    )
    .with_control_level(control);
    let study = Study::tabular(data.clone())
        .graph(dag)
        .query(CausalQuery::Counterfactual(query))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let prepared = study.prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    let cf = result.counterfactual().unwrap();
    assert!((cf.mean_ite - pin["counterfactual_mean"].as_f64().unwrap()).abs() < 0.03);
    assert_eq!(cf.unit_effects.len(), 500);
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("gcm.fit"));
    assert!(result.physical_plan.kernels.iter().any(|(name, _)| name.as_ref() == "gcm.aap"));
    assert!(validate_static_pair(IdentifierId::BackdoorAdjustment, EstimatorId::GcmFit).is_err());
    assert!(result.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
}

#[test]
fn fixed_dag_nested_natural_direct_effect_executes_and_refuses_other_graphs() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/nested_counterfactual/expected.json"
    ))
    .unwrap();
    let a: Vec<_> = (0..300).map(|i| (f64::from(i) * 0.37).sin()).collect();
    let m: Vec<_> = a.iter().enumerate().map(|(i, x)| 0.8 * x + (i as f64 * 0.91).cos()).collect();
    let y: Vec<_> = a
        .iter()
        .zip(&m)
        .enumerate()
        .map(|(i, (x, m))| 1.7 * x + 4.0 * m + (i as f64 * 0.23).sin() * 0.01)
        .collect();
    let data = TabularData::from_f64_columns([
        ("x", a.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let mut dag = Dag::with_variables(3);
    for (s, t) in [(0, 1), (0, 2), (1, 2)] {
        dag.insert_directed(DenseNodeId::from_raw(s), DenseNodeId::from_raw(t)).unwrap();
    }
    let query = NestedCounterfactualQuery::with_levels(
        VariableId::from_raw(0),
        VariableId::from_raw(1),
        VariableId::from_raw(2),
        -1.0,
        2.0,
    )
    .unwrap();
    let ctx = ExecutionContext::for_tests(41);
    let study = Study::tabular(data.clone())
        .graph(dag.clone())
        .query(CausalQuery::NestedCounterfactual(query))
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    assert_eq!(study.support_status(), Some(antecedent::support::CellStatus::Supported));
    let mut prepared = study.prepare(&ctx).unwrap();
    let result = prepared.estimate_retained(&ctx).unwrap();
    let expected = pin["reference"]["natural_direct_effect"].as_f64().unwrap();
    assert!(
        (result.estimate().as_effect().unwrap().ate - expected).abs() < 1e-3,
        "{:?}",
        result.estimate()
    );
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("mediation.linear"));
    assert!(result.interval().is_none(), "this route is point-only until separately calibrated");

    // The retained typed operation survives the builder and data refresh. A fresh
    // retained estimate repeats the refreshed result without reconstructing worlds
    // from a Study builder.
    let refreshed_y: Vec<_> = y
        .iter()
        .enumerate()
        .map(|(index, value)| value + if index % 2 == 0 { 0.25 } else { -0.25 })
        .collect();
    let refreshed_data = TabularData::from_f64_columns([
        ("x", a.as_slice()),
        ("m", m.as_slice()),
        ("y", refreshed_y.as_slice()),
    ])
    .unwrap();
    let refreshed = rebind_estimate(&mut prepared, refreshed_data, &ctx).unwrap();
    assert!(refreshed.estimate().as_effect().unwrap().ate.is_finite());
    let retained = prepared.estimate_retained(&ctx).unwrap();
    assert_eq!(
        retained.estimate().as_effect().unwrap().ate.to_bits(),
        refreshed.estimate().as_effect().unwrap().ate.to_bits()
    );

    // A well-formed but incompatible DAG is refused with the stable cross-world reason.
    let mut incompatible = Dag::with_variables(4);
    for (s, t) in [(0, 1), (0, 2), (1, 2)] {
        incompatible.insert_directed(DenseNodeId::from_raw(s), DenseNodeId::from_raw(t)).unwrap();
    }
    let extra_data = TabularData::from_f64_columns([
        ("x", a.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
        ("z", a.as_slice()),
    ])
    .unwrap();
    let err = Study::tabular(extra_data.clone())
        .graph(incompatible)
        .query(CausalQuery::NestedCounterfactual(query))
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap_err();
    let antecedent::CausalError::Unsupported { message } = err else {
        panic!("expected typed cross-world refusal, got {err:?}");
    };
    let (code, detail) = antecedent_core::reason_code::split_prefix(message)
        .expect("registered reason-coded refusal");
    assert_eq!(code, "cross_world_not_identified");
    assert!(antecedent_core::reason_code::is_runtime_refusal(code));
    assert!(detail.contains("exactly X -> M"), "{detail}");
}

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
        let band = if key == "direct" { 3e-3 } else { pin["tolerance"].as_f64().unwrap() };
        assert!(
            (result.estimate().as_effect().unwrap().ate - pin[key].as_f64().unwrap()).abs() < band,
            "{key}: {:?}",
            result.estimate()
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
    assert!((cf.mean_ite - pin["counterfactual_mean"].as_f64().unwrap()).abs() < 0.03);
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

/// Bind `data` on a new branch, materialize and estimate it, then adopt the branch as the handle.
/// A failure leaves the handle unchanged, as the immutable lifecycle does.
fn rebind_estimate(
    prepared: &mut antecedent::PreparedStudy,
    data: antecedent_data::TabularData,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<antecedent::StudyResult, antecedent::CausalError> {
    let branch = prepared.rebind_data(data, ctx)?.materialize(ctx)?;
    let result = branch.estimate_retained(ctx)?;
    *prepared = branch;
    Ok(result)
}
