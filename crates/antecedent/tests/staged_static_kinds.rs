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

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
/// Independent check previously cited by the claim of matrix
/// Counterfactual/Dag/explicit/Frequentist/none, matrix
/// `MediationEffect/Dag/accepted/Frequentist/cheap`, matrix
/// `MediationEffect/Dag/accepted/Frequentist/full`, matrix
/// `MediationEffect/Dag/accepted/Frequentist/none`, matrix
/// `MediationEffect/Dag/explicit/Frequentist/cheap`, matrix
/// `MediationEffect/Dag/explicit/Frequentist/full` and 1 more; kept a scientific row after the
/// per-unit citation fields were removed.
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
                if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                    antecedent::evidence_unit!("matrix", &unit.record_id());
                }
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
    if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
        antecedent::evidence_unit!("matrix", &unit.record_id());
    }
    assert_eq!(cf.unit_effects.len(), 500);
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("gcm.fit"));
    assert!(result.physical_plan.kernels.iter().any(|(name, _)| name.as_ref() == "gcm.aap"));
    assert!(validate_static_pair(IdentifierId::BackdoorAdjustment, EstimatorId::GcmFit).is_err());
    assert!(result.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
}

/// Independent check previously cited by the claim of matrix
/// `NestedCounterfactualEffect/Dag/explicit/Frequentist/none`; kept a scientific row after the
/// per-unit citation fields were removed.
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
