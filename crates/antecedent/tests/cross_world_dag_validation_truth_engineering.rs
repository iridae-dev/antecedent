//! Engineering tests of the surface `cross_world_dag_validation_truth.rs` covers. `cross_world_dag_validation_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "test fixtures: small exact indices and one coordinate walk per test"
)]

use std::sync::Arc;

use antecedent::analysis::RetainedOperation;
use antecedent::{
    AcceptedGraph, BayesianConfig, CellStatus, InferenceMode, RefuteSuite, Study, StudyResult,
};
use antecedent_core::{
    CausalQuery, CounterfactualQuery, ExecutionContext, Intervention, NestedCounterfactualQuery,
    Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};

/// Seeded standard-normal stream (xorshift64* uniforms, Box-Muller).
struct Normals(u64);

impl Normals {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        (bits as f64 + 0.5) / (1_u64 << 53) as f64
    }

    fn next(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn inference(bayesian: bool) -> InferenceMode {
    if bayesian {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64))
    } else {
        InferenceMode::Frequentist
    }
}

fn dag(edges: &[(u32, u32)]) -> Dag {
    let mut graph = Dag::with_variables(3);
    for &(source, target) in edges {
        graph
            .insert_directed(DenseNodeId::from_raw(source), DenseNodeId::from_raw(target))
            .unwrap();
    }
    graph
}

/// Columns `z, t, y` with `y = 1 + slope t + z` and a small deterministic wiggle.
fn outcome_table(slope: f64) -> TabularData {
    let n = 240_u32;
    let z: Vec<f64> = (0..n).map(|i| (f64::from(i) * 1.37).sin()).collect();
    let t: Vec<f64> = (0..n).zip(&z).map(|(i, z)| 0.6 * z + (f64::from(i) * 0.91).cos()).collect();
    let mut noise = Normals(20_241_029);
    let y: Vec<f64> =
        t.iter().zip(&z).map(|(t, z)| 1.0 + slope * t + z + 0.4 * noise.next()).collect();
    TabularData::from_f64_columns([("z", z.as_slice()), ("t", t.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

fn counterfactual_builder(
    data: TabularData,
    accepted: bool,
    bayesian: bool,
    suite: RefuteSuite,
    active: f64,
    control: f64,
) -> antecedent::analysis::StudyBuilder {
    let graph = dag(&[(0, 1), (0, 2), (1, 2)]);
    let query =
        CounterfactualQuery::new(v(2), Arc::from([Intervention::set(v(1), Value::f64(active))]))
            .with_control_level(control);
    let base = Study::tabular(data);
    let base = if accepted { base.graph(AcceptedGraph::from(graph)) } else { base.graph(graph) };
    base.query(CausalQuery::Counterfactual(query))
        .inference(inference(bayesian))
        .refute(suite)
        .bootstrap_replicates(0)
}

/// Orthonormal centred columns (unit RMS), orthogonal to the centred `t` and to each other.
fn orthogonal_noise(n: usize, t: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let center = |v: &mut Vec<f64>| {
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        for x in v.iter_mut() {
            *x -= mean;
        }
    };
    let mut tc = t.to_vec();
    center(&mut tc);
    let mut gaussian = Normals(7_654_321);
    let mut a: Vec<f64> = (0..n).map(|_| gaussian.next()).collect();
    center(&mut a);
    let k = dot(&a, &tc) / dot(&tc, &tc);
    a.iter_mut().zip(&tc).for_each(|(x, y)| *x -= k * y);
    let mut b: Vec<f64> = (0..n).map(|_| gaussian.next()).collect();
    center(&mut b);
    let kt = dot(&b, &tc) / dot(&tc, &tc);
    let ka = dot(&b, &a) / dot(&a, &a);
    for i in 0..n {
        b[i] -= kt * tc[i] + ka * a[i];
    }
    let unit = |v: &mut Vec<f64>| {
        let rms = (dot(v, v) / v.len() as f64).sqrt();
        for x in v.iter_mut() {
            *x /= rms;
        }
    };
    unit(&mut a);
    unit(&mut b);
    (a, b)
}

/// Columns `t, m, y`: `m = 0.8 t + 0.5 a`, `y = 0.3 t + 1.2 m + 0.5 (c a + sqrt(1 - c^2) b)`.
fn mediation_table(coupling: f64) -> TabularData {
    let n = 600;
    let t: Vec<f64> = (0..n).map(|i| (i % 2) as f64 + 0.3 * (i as f64 * 0.91).sin()).collect();
    let (a, b) = orthogonal_noise(n, &t);
    let m: Vec<f64> = t.iter().zip(&a).map(|(t, a)| 0.8 * t + 0.5 * a).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            0.3 * t[i]
                + 1.2 * m[i]
                + 0.5 * (coupling * a[i] + (1.0_f64 - coupling * coupling).sqrt() * b[i])
        })
        .collect();
    TabularData::from_f64_columns([("t", t.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

fn nested_builder(
    data: TabularData,
    accepted: bool,
    bayesian: bool,
    suite: RefuteSuite,
) -> antecedent::analysis::StudyBuilder {
    let graph = dag(&[(0, 1), (0, 2), (1, 2)]);
    let base = Study::tabular(data);
    let base = if accepted { base.graph(AcceptedGraph::from(graph)) } else { base.graph(graph) };
    base.query(CausalQuery::NestedCounterfactual(
        NestedCounterfactualQuery::new(v(0), v(1), v(2)).unwrap(),
    ))
    .inference(inference(bayesian))
    .refute(suite)
    .bootstrap_replicates(0)
}

fn nde(result: &StudyResult) -> f64 {
    result.estimate().as_effect().unwrap().ate
}

#[test]
fn counterfactual_dag_validation_executes_from_the_retained_plan_without_the_builder() {
    let ctx = ExecutionContext::for_tests(61);
    let data = outcome_table(2.0);
    for accepted in [false, true] {
        for bayesian in [false, true] {
            for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
                let coordinate = format!("accepted={accepted} bayesian={bayesian} {suite:?}");
                let builder =
                    counterfactual_builder(data.clone(), accepted, bayesian, suite, 1.5, 0.0);
                let study = builder.clone().build().unwrap();
                let prepared = study.prepare(&ctx).unwrap();
                drop(builder);
                drop(study);
                let RetainedOperation::Counterfactual(plan) = prepared.retained_operation() else {
                    panic!("{coordinate}: retained checked counterfactual plan")
                };
                assert_eq!(plan.graph().node_count(), 3, "{coordinate}");
                let result = prepared.estimate(&data, &ctx).unwrap();
                assert_eq!(result.support_status(), Some(CellStatus::Supported), "{coordinate}");
                // The unit effect's closeness to the closed form (3.0) is asserted at every
                // coordinate against the pinned truth in `cross_world_dag_validation_truth.rs`.
                assert!(result.counterfactual().unwrap().mean_ite.is_finite(), "{coordinate}");
                assert!(
                    result
                        .refutations
                        .iter()
                        .any(|r| r.refuter.as_ref() == "target.placebo_treatment"),
                    "{coordinate}"
                );
            }
        }
    }
}

#[test]
fn nested_dag_validation_executes_from_the_retained_plan_without_the_builder() {
    let ctx = ExecutionContext::for_tests(62);
    let data = mediation_table(0.0);
    for accepted in [false, true] {
        for bayesian in [false, true] {
            for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
                let coordinate = format!("accepted={accepted} bayesian={bayesian} {suite:?}");
                let builder = nested_builder(data.clone(), accepted, bayesian, suite);
                let study = builder.clone().build().unwrap();
                let prepared = study.prepare(&ctx).unwrap();
                drop(builder);
                drop(study);
                let RetainedOperation::NestedCounterfactual(plan) = prepared.retained_operation()
                else {
                    panic!("{coordinate}: retained checked nested counterfactual plan")
                };
                assert_eq!(plan.graph().node_count(), 3, "{coordinate}");
                let result = prepared.estimate(&data, &ctx).unwrap();
                assert_eq!(result.support_status(), Some(CellStatus::Supported), "{coordinate}");
                assert!((nde(&result) - 0.3).abs() < 0.02, "{coordinate}: {}", nde(&result));
                assert_eq!(
                    result
                        .refutations
                        .iter()
                        .any(|r| r.refuter.as_ref() == "target.placebo_treatment"),
                    suite != RefuteSuite::None,
                    "{coordinate}"
                );
            }
        }
    }
}
