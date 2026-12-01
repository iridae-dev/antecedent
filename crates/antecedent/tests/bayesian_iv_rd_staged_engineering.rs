//! Engineering tests of the surface `bayesian_iv_rd_staged.rs` covers. `bayesian_iv_rd_staged.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{BayesianConfig, EstimatorId, IdentifierId, InferenceMode, Study};
use antecedent_core::{
    AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint,
    SmallRoleSet, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
};
use antecedent_graph::{Dag, DenseNodeId};

fn table(vars: &[(&str, RoleHint, Vec<f64>)]) -> TabularData {
    let n = vars[0].2.len();
    let mut b = CausalSchemaBuilder::new();
    for (name, role, _) in vars {
        b.add_variable(
            *name,
            ValueType::Continuous,
            SmallRoleSet::from_hint(*role),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let cols = vars
        .iter()
        .enumerate()
        .map(|(i, (_, _, values))| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(
                        u32::try_from(i).expect("fixture variable index fits u32"),
                    ),
                    Arc::from(values.clone()),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            )
        })
        .collect();
    TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap())
}
fn rd_graph() -> Dag {
    let mut g = Dag::with_variables(3);
    g.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    g.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    g
}

#[test]
fn bayesian_iv_joint_fixed_loading_executes_staged_with_known_truth() {
    let expected: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/bayesian_iv/expected.json"
    ))
    .unwrap();
    let truth = expected["true_structural_effect"].as_f64().unwrap();
    let n = 1200;
    let z: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
    let u: Vec<f64> = (0..n).map(|i| ((i % 17) as f64 - 8.0) / 5.0).collect();
    let t: Vec<f64> = (0..n).map(|i| 0.6 * z[i] + u[i]).collect();
    let y: Vec<f64> = (0..n).map(|i| 2.0 * t[i] + u[i]).collect();
    let data = table(&[
        ("t", RoleHint::TreatmentCandidate, t),
        ("y", RoleHint::OutcomeCandidate, y),
        ("z", RoleHint::Context, z),
    ]);
    let mut graph = Dag::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let refused = Study::tabular(data.clone())
        .graph(graph.clone())
        .query(AverageEffectQuery::with_levels(
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            0.0,
            1.0,
        ))
        .identifier(IdentifierId::Iv)
        .estimator(EstimatorId::BayesianIvJointLinear)
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(512)))
        .refute(antecedent::RefuteSuite::Cheap)
        .build();
    assert!(refused.is_err(), "IV cheap validation has no support");
    let study = Study::tabular(data.clone())
        .graph(graph)
        .query(AverageEffectQuery::with_levels(
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            0.0,
            1.0,
        ))
        .identifier(IdentifierId::Iv)
        .estimator(EstimatorId::BayesianIvJointLinear)
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(512)))
        .refute(antecedent::RefuteSuite::None)
        .build()
        .unwrap();
    let ctx = ExecutionContext::for_tests(81);
    let prepared = study.prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    assert_eq!(result.support_status(), Some(antecedent::CellStatus::Supported));
    // The exact sample instrumental-variable ratio of this 1200-row design is 2.00277 (the
    // reference script, exact rationals); the confounded OLS slope is 2.914. A posterior mean
    // within 0.02 of the structural effect separates the two.
    assert!(
        (result.estimate().as_effect().unwrap().ate - truth).abs() < 0.02,
        "{}",
        result.estimate().as_effect().unwrap().ate
    );
    let posterior = result.posterior.as_ref().unwrap();
    assert_eq!(posterior.draws.n_draws, 512);
    assert!(posterior.summaries.q025[0] < truth && posterior.summaries.q975[0] > truth);
    let bytes = prepared.encode_contracted_result(&result, "iv-joint-stage", &ctx).unwrap();
    let (_, _, artifact) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    let posterior_bytes = artifact.posterior_artifact.unwrap();
    let (wire, consumed) = antecedent_io::decode_causal_posterior_bytes(&posterior_bytes).unwrap();
    assert_eq!(wire.n_draws, 512);
    assert_eq!(consumed.as_slice(), posterior.draws.values.as_ref());
}

#[test]
fn bayesian_rd_executes_staged_and_checks_bandwidth_conditioning() {
    let expected: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/bayesian_rd/expected.json"
    ))
    .unwrap();
    let truth = expected["true_jump"].as_f64().unwrap();
    let bandwidth = expected["fixed_bandwidth"].as_f64().unwrap();
    let n = 400;
    let r: Vec<f64> = (0..n).map(|i| (i as f64 - 200.0) / 100.0).collect();
    let t: Vec<f64> = r.iter().map(|x| f64::from(*x >= 0.0)).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.5 * t[i] + 0.8 * r[i] + 1.2 * t[i] * r[i] + ((i % 5) as f64 - 2.0) * 0.01)
        .collect();
    let data = table(&[
        ("t", RoleHint::TreatmentCandidate, t),
        ("y", RoleHint::OutcomeCandidate, y),
        ("r", RoleHint::Context, r),
    ]);
    let study = Study::tabular(data.clone())
        .graph(rd_graph())
        .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
        .identifier(IdentifierId::RdSharp)
        .estimator(EstimatorId::BayesianRdLocalLinear)
        .rd_config(VariableId::from_raw(2), 0.0, bandwidth)
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(512)))
        .refute(antecedent::RefuteSuite::None)
        .build()
        .unwrap();
    let ctx = ExecutionContext::for_tests(9);
    let prepared = study.prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    assert!(
        (result.estimate().as_effect().unwrap().ate - truth).abs() < 0.02,
        "{}",
        result.estimate().as_effect().unwrap().ate
    );
    let post = result.posterior.as_ref().unwrap();
    assert_eq!(post.draws.n_draws, 512);
    assert!(post.diagnostics.notes.iter().any(|n| n.contains("fixed_bandwidth=0.8")));
    let bytes = prepared.encode_contracted_result(&result, "rd-local-stage", &ctx).unwrap();
    let (_, _, artifact) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    let posterior_bytes = artifact.posterior_artifact.unwrap();
    let (wire, consumed) = antecedent_io::decode_causal_posterior_bytes(&posterior_bytes).unwrap();
    assert_eq!(wire.n_draws, 512);
    assert_eq!(consumed.as_slice(), post.draws.values.as_ref());
}

