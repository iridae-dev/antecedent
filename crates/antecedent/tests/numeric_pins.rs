//! Numeric pins: retarget, exceedance, cell AIPW, tier envelopes, joint IF.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::sync::Arc;

use antecedent::{
    EstimatorId, RefuteSuite, Study,
};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ExecutionContext, Intervention, ResponseFunctional, ResponseQuery, StreamDomain, Value,
    VariableId,
};
use antecedent_data::{TableView, TabularData};
use antecedent_graph::{
    Cpdag, Dag, DenseNodeId, Pag,
};
use antecedent_kernels::standard_normal;

fn cols(pairs: &[(&str, Vec<f64>)]) -> TabularData {
    let borrowed: Vec<(&str, &[f64])> = pairs.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    TabularData::from_f64_columns(borrowed).unwrap()
}

fn confounded_hetero(n: usize, seed: u64) -> (TabularData, Dag, AverageEffectQuery, Vec<f64>, f64) {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0x15);
    let mut z = vec![0.0; n];
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut w = vec![0.0; n];
    for i in 0..n {
        let zi = standard_normal(&mut rng);
        z[i] = zi;
        let p = 1.0 / (1.0 + (-(-0.3 + 0.9 * zi)).exp());
        t[i] = f64::from(rng.next_f64() < p);
        y[i] = (1.0 + zi) * t[i] + 0.4 * zi + 0.35 * standard_normal(&mut rng);
        w[i] = (-0.5 * ((zi - 0.6) / 0.7).powi(2)).exp();
    }
    let mass: f64 = w.iter().sum();
    let truth: f64 = w.iter().zip(z.iter()).map(|(wi, zi)| wi * (1.0 + zi)).sum::<f64>() / mass;
    let data = cols(&[("t", t), ("y", y), ("z", z)]);
    let mut graph = Dag::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    (data, graph, query, w, truth)
}

fn ate_study(
    data: TabularData,
    graph: Dag,
    query: AverageEffectQuery,
    estimator: EstimatorId,
) -> Study {
    Study::tabular(data)
        .graph(graph)
        .query(query)
        .estimator(estimator)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

fn retarget_distinct_lever_loop(n: usize, n_levers: u32, seed: u64, max_secs: f64) {
    let (data, graph, query, _, _) = confounded_hetero(n, seed);
    let z = VariableId::from_raw(2);
    let z_col = data.float64_slice(z).unwrap().to_vec();
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = ate_study(data, graph, query, EstimatorId::Aipw).prepare(&ctx).unwrap();
    let denom = f64::from(n_levers.saturating_sub(1).max(1));
    let levers: Vec<Vec<f64>> = (0..n_levers)
        .map(|k| {
            let center = -2.0 + 4.0 * f64::from(k) / denom;
            z_col.iter().map(|&zi| (-0.5 * ((zi - center) / 0.7).powi(2)).exp()).collect()
        })
        .collect();
    let started = std::time::Instant::now();
    for weights in &levers {
        let out = prepared.retarget(weights, &[z], &ctx).unwrap();
        assert!(out.estimate().as_effect().unwrap().ate.is_finite());
    }
    let elapsed = started.elapsed();
    assert!(
        elapsed.as_secs_f64() < max_secs,
        "retarget {n}×{n_levers} distinct levers took {elapsed:?}"
    );
}

#[test]
#[ignore = "ADR 0011 10k×500 timed harness; allocation contract is retarget_alloc_count"]
fn retarget_hot_path_10k_by_500_is_bounded() {
    retarget_distinct_lever_loop(10_000, 500, 26, 8.0);
}

#[test]
fn kernel_target_population_coverage_over_seed_grid() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/retarget_kernel/expected.json"
    ))
    .unwrap();
    let truth = pin["true_effect"].as_f64().unwrap();
    assert!((truth - (1.0 + 0.6 / (1.0 + 0.7_f64.powi(2)))).abs() < 1e-9);
    assert_eq!(pin["estimator"], "aipw");
    let mut covered = 0;
    for seed in 100..180 {
        let (data, graph, q, weights, _) = confounded_hetero(900, seed);
        let ctx = ExecutionContext::for_tests(seed);
        let plan = ate_study(data, graph, q, EstimatorId::Aipw).prepare(&ctx).unwrap();
        let result = plan.retarget(&weights, &[VariableId::from_raw(2)], &ctx).unwrap();
        covered += usize::from(
            (result.estimate().as_effect().unwrap().ate - truth).abs()
                <= 1.96 * result.estimate().as_effect().unwrap().se_analytic(),
        );
    }
    // For 80 repetitions, 68 is a conservative Monte Carlo lower guard for nominal 95% coverage.
    assert!(covered >= 68, "kernel-target coverage {covered}/80");
}

#[test]
fn cpdag_shared_row_aggregate_coverage_over_seed_grid() {
    let mut covered = 0;
    for seed in 200..280 {
        let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 15);
        let n = 500;
        let mut z = Vec::new();
        let mut t = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let zi = standard_normal(&mut rng);
            let ti = zi + standard_normal(&mut rng);
            z.push(zi);
            t.push(ti);
            y.push(2.0 * ti + zi + standard_normal(&mut rng));
        }
        let data = cols(&[("t", t), ("y", y), ("z", z)]);
        let mut g = Cpdag::with_variables(3);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        g.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
        g.insert_undirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
        let q = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let result = Study::tabular(data)
            .graph(g)
            .query(q)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(seed))
            .unwrap();
        // Two equally weighted observational functionals: adjusted beta_T=2,
        // unadjusted beta_T=2+Cov(T,Z)/Var(T)=2.5. Not a posterior over causal truths.
        covered += usize::from(
            (result.estimate().as_effect().unwrap().ate - 2.25).abs()
                <= 1.96 * result.estimate().as_effect().unwrap().se_analytic(),
        );
    }
    assert!(covered >= 68, "CPDAG frozen-functional coverage {covered}/80");
}

#[test]
fn plugin_set_intervals_include_model_fit_uncertainty() {
    let mut covered = 0;
    for seed in 300..340 {
        let n = 300;
        let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0x302);
        let t: Vec<_> = (0..n).map(|_| standard_normal(&mut rng)).collect();
        let y: Vec<_> = (0..n).map(|_| 1.5 + standard_normal(&mut rng)).collect();
        let data = cols(&[("t", t), ("y", y)]);
        let estimator = antecedent_estimate::ContinuousResponseEstimator::new(Arc::from([]));
        let q = ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: VariableId::from_raw(1),
            interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(0.0))]),
        });
        let response = estimator
            .estimate_identified(
                &data,
                &q,
                antecedent_core::IdentificationStatus::NonparametricallyIdentified,
                antecedent_core::AssumptionSet::default(),
            )
            .unwrap();
        let antecedent_core::ResponseUncertainty::Scalar { standard_error, lower, upper, .. } =
            response.uncertainty
        else {
            panic!("missing response interval")
        };
        assert!(
            standard_error > 0.02,
            "constant counterfactual design must retain outcome-model uncertainty"
        );
        covered += usize::from(lower <= 1.5 && upper >= 1.5);
    }
    assert!(covered >= 33, "covered {covered}/40 population response means");
}

#[test]
fn pag_two_atom_response_coverage_preserves_shared_row_dependence() {
    let mut covered = 0;
    for seed in 400..440 {
        let n = 800;
        let ctx = ExecutionContext::for_tests(seed);
        let mut rng = ctx.rng.stream_for(StreamDomain::Test, 0xD4);
        let mut r = Vec::new();
        let mut z = Vec::new();
        let mut t = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let ri = standard_normal(&mut rng);
            let zi = standard_normal(&mut rng);
            let ti = f64::from(rng.next_f64() < 1.0 / (1.0 + (-(0.8 * ri + 0.5 * zi)).exp()));
            r.push(ri);
            z.push(zi);
            t.push(ti);
            y.push(1.6 * ti + 0.7 * zi + 0.35 * standard_normal(&mut rng));
        }
        let data = cols(&[("t", t), ("y", y), ("z", z), ("r", r)]);
        let mut pag = Pag::with_variables(4);
        let mut dag = Dag::with_variables(4);
        for (a, b) in [(3, 0), (2, 1), (0, 1)] {
            pag.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
            dag.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
        }
        pag.insert_circle_arrow(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
        dag.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
        let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: VariableId::from_raw(1),
            interventions: [Intervention::set(VariableId::from_raw(0), Value::f64(1.0))].into(),
        });
        let mixed = Study::tabular(data.clone())
            .graph(pag)
            .query(CausalQuery::Response(query.clone()))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ctx)
            .unwrap();
        let single = Study::tabular(data)
            .graph(dag)
            .query(CausalQuery::Response(query))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ctx)
            .unwrap();
        assert!(
            mixed.diagnostics.iter().any(
                |d| d.code.as_ref() == "identify.pag.envelope" && d.message.contains("cases=2")
            )
        );
        // Both completions identify the same observational functional using Z.
        // Their perfectly correlated scores must not be combined as independent.
        assert!(
            (mixed.estimate().as_effect().unwrap().se_analytic()
                - single.estimate().as_effect().unwrap().se_analytic())
            .abs()
                < 1e-10
        );
        covered += usize::from(
            (mixed.estimate().as_effect().unwrap().ate - 1.6).abs()
                <= 1.96 * mixed.estimate().as_effect().unwrap().se_analytic(),
        );
    }
    assert!(covered >= 33, "two-atom response coverage {covered}/40");
}

