//! Release benchmark and regression fixtures for the experimental grouped forest.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::{hint::black_box, time::Instant};

use super::*;

fn bit_pattern(report: &GroupedCate) -> Vec<(Option<u64>, usize, Option<[u64; 3]>)> {
    report
        .points
        .iter()
        .map(|point| {
            (
                point.estimate.map(f64::to_bits),
                point.complete_groups,
                point.variance.map(|v| {
                    [
                        v.between_group_variance.to_bits(),
                        v.within_group_noise.to_bits(),
                        v.sampling_variance.to_bits(),
                    ]
                }),
            )
        })
        .collect()
}

fn query() -> AverageEffectQuery {
    AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
}

#[test]
fn grouped_mean_speedup_preserves_bits_with_ties_and_single_arm_branches() {
    let x = [-3.0, -2.0, 1.0, 2.0];
    let data = ForestData {
        x: &x,
        n: 4,
        p: 1,
        y: &[2.0, 3.0, -4.0, 1.0],
        t: &[1.0, 1.0, 0.0, 1.0],
        clusters: None,
    };
    let mut reference_tree = Node::Split {
        feature: 0,
        threshold: 0.0,
        left: Box::new(Node::Split {
            feature: 0,
            threshold: -2.5,
            left: Box::new(Node::leaf(None)),
            right: Box::new(Node::leaf(None)),
        }),
        right: Box::new(Node::leaf(None)),
    };
    let mut faster_tree = reference_tree.clone();
    fill_cate(&mut reference_tree, &[0, 1, 2, 3], &data, None);
    fill_honest::<false>(&mut faster_tree, &[0, 1, 2, 3], &data, None);
    assert!(
        matches!(&faster_tree, Node::Split { left, .. } if matches!(**left, Node::Leaf { .. }))
    );
    for x in x {
        let cate = |tree: &Node| tree.predict_leaf(&[x], 1, 1, 0).unwrap().cate.to_bits();
        assert_eq!(cate(&reference_tree), cate(&faster_tree));
    }

    let (data, estimand, z) = interaction_scm(129, 36);
    let estimator = CausalForest::new().with_n_trees(80).with_max_depth(6);
    let mut prepared = estimator.prepare(&data, &estimand, &query()).unwrap();
    prepared.covariates =
        Arc::from([Arc::from(z.iter().map(|value| (value * 4.0).round()).collect::<Vec<_>>())]);
    prepared.set_treatment(
        z.iter().enumerate().map(|(i, &x)| f64::from((x > 0.0) ^ (i % 11 == 0))).collect(),
    );
    let profiles: &[&[f64]] = &[&[-9.0], &[-1.0], &[0.0], &[1.0], &[9.0]];
    for seed in 0..4 {
        let ctx = ExecutionContext::for_tests(seed);
        let reference = estimator.grouped_cate_inner::<true>(&prepared, profiles, 4, &ctx).unwrap();
        let faster = estimator.grouped_cate(&prepared, profiles, 4, &ctx).unwrap();
        assert_eq!(bit_pattern(&reference), bit_pattern(&faster));
    }
}

#[test]
fn grouped_local_linear_score_reproduces_linear_effect_from_clean_partialling_out() {
    let (data, estimand, z) = interaction_scm(512, 38);
    let estimator = CausalForest::new().with_n_trees(48).with_max_depth(4);
    let mut prepared = estimator.prepare(&data, &estimand, &query()).unwrap();
    // Opposite assignments at identical x make both held-out nuisance regressions exact.
    let x = z.iter().take(256).flat_map(|&x| [x, x]).collect::<Vec<_>>();
    let n = x.len();
    let t = (0..n).map(|i| (i % 2) as f64).collect::<Vec<_>>();
    prepared.outcome = x.iter().zip(&t).map(|(&x, &t)| 0.4 * x + (t - 0.5) * (1.0 + x)).collect();
    prepared.set_treatment(t.into());
    prepared.design_matrix = std::iter::repeat_n(1.0, n).chain(x.iter().copied()).collect();
    prepared.fold_assignment = Some((0..n).map(|i| ((i / 2) % 4) as u32).collect());
    prepared.covariates = Arc::from([x.into()]);
    let ctx = ExecutionContext::for_tests(90);
    let profiles: &[&[f64]] = &[&[-0.8], &[0.0], &[0.8], &[10.0]];
    let opts = LocalLinearForestOptions { folds: 4, slope_ridge: 0.0, ..Default::default() };
    let run = |ctx| estimator.grouped_local_linear_cate(&prepared, profiles, 4, opts, ctx).unwrap();
    let fit = run(&ctx);
    let mut parallel = ExecutionContext::for_tests(90)
        .with_admission(antecedent_core::execution::AdmissionPool::fixed(4, u64::MAX));
    parallel.parallelism =
        antecedent_core::Parallelism::bounded(std::num::NonZeroU32::new(4).unwrap());
    assert_eq!(bit_pattern(&fit), bit_pattern(&run(&parallel)));
    for (point, truth) in fit.points[..3].iter().zip([0.2, 1.0, 1.8]) {
        assert!((point.estimate.unwrap() - truth).abs() < 1e-10);
        assert_eq!(point.complete_groups, 12);
    }
    assert!(fit.points[3].estimate.is_none() && fit.points[3].variance.is_none());
}

#[derive(Clone, Copy, Default)]
struct Metrics {
    estimated: usize,
    offered: usize,
    covered: usize,
    signed: f64,
    squared: f64,
}

impl Metrics {
    fn push(&mut self, point: GroupedCatePoint, truth: f64) {
        if let Some(estimate) = point.estimate {
            let error = estimate - truth;
            self.estimated += 1;
            self.signed += error;
            self.squared += error * error;
            if let Some(se) = point
                .variance
                .and_then(super::super::grouped::GroupedCateVariance::candidate_standard_error)
            {
                self.offered += 1;
                self.covered += usize::from(error.abs() <= 1.959_963_984_540_054 * se);
            }
        }
    }
}

fn effect(x: f64, scenario: &str) -> f64 {
    match scenario {
        "constant" => 1.0,
        "curved" => 1.0 + 0.7 * (1.8 * x).sin(),
        _ => 1.0 + x,
    }
}

fn simulation(
    estimator: &CausalForest,
    n: usize,
    seed: u64,
    scenario: &str,
) -> PreparedPropensityProblem {
    let (data, estimand, _) = interaction_scm(n, seed);
    let mut prepared = estimator.prepare(&data, &estimand, &query()).unwrap();
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0x51);
    let mut t = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let z = standard_normal(&mut rng);
        let strong = scenario == "strong";
        let e = antecedent_kernels::sigmoid(-0.3 + if strong { 1.1 } else { 0.6 } * z);
        let w = f64::from(rng.next_f64() < e);
        let m0 = 0.4 * z + if strong { 0.6 * z * z } else { 0.0 };
        t.push(w);
        y.push(effect(z, scenario) * w + m0 + 0.4 * standard_normal(&mut rng));
    }
    prepared.set_treatment(t.into());
    prepared.outcome = y.into();
    prepared
}

#[test]
#[ignore = "measurement: release comparison of grouped CATE point and experimental interval quality"]
fn grouped_local_linear_coverage_benchmark() {
    let estimator = CausalForest::new().with_n_trees(200).with_max_depth(6);
    let x = [-1.5, 0.0, 1.5];
    let x_rows = x.map(|value| [value]);
    let profiles = x_rows.each_ref().map(<[f64; 1]>::as_slice);
    for (n, repetitions, scenarios) in
        [(800, 192, &["constant", "linear", "curved", "strong"][..]), (2000, 128, &["strong"][..])]
    {
        for &scenario in scenarios {
            let mut measures = [[Metrics::default(); 3]; 2];
            for index in 0..repetitions {
                let problem = simulation(&estimator, n, 91_000 + n as u64 + index, scenario);
                let ctx = ExecutionContext::for_tests(710_000 + n as u64 + index);
                let reference =
                    estimator.grouped_cate_inner::<true>(&problem, &profiles, 4, &ctx).unwrap();
                let grouped = estimator.grouped_cate(&problem, &profiles, 4, &ctx).unwrap();
                assert_eq!(bit_pattern(&reference), bit_pattern(&grouped));
                let local = estimator
                    .grouped_local_linear_cate(
                        &problem,
                        &profiles,
                        4,
                        LocalLinearForestOptions::default(),
                        &ctx,
                    )
                    .unwrap();
                for (metrics, report) in measures.iter_mut().zip([grouped, local]) {
                    for ((metric, point), z) in metrics.iter_mut().zip(report.points).zip(x) {
                        metric.push(point, effect(z, scenario));
                    }
                }
            }
            for (method, metrics) in ["mean", "local"].into_iter().zip(measures) {
                for (z, m) in x.into_iter().zip(metrics) {
                    let count = m.estimated as f64;
                    println!(
                        "CATE {scenario} {n} {z:+.2} {method} {repetitions} {} {} {} {:+.5} {:.5}",
                        m.estimated,
                        m.offered,
                        m.covered,
                        m.signed / count,
                        (m.squared / count).sqrt(),
                    );
                }
            }
        }
    }
}

fn add_noise_columns(input: &mut PreparedPropensityProblem, p: usize) {
    let n = input.nrows;
    let mut rng = ExecutionContext::for_tests(451).rng.stream_for(StreamDomain::Estimate, 0x52);
    let mut columns = input.covariates.to_vec();
    for _ in columns.len()..p {
        let column: Vec<_> = (0..n).map(|_| standard_normal(&mut rng)).collect();
        columns.push(column.into());
    }
    input.design_ncols = p + 1;
    input.design_names = None;
    input.design_matrix = std::iter::repeat_n(1.0, n)
        .chain(columns.iter().flat_map(|column| column.iter().copied()))
        .collect();
    input.adjustment_set = (2..2 + p).map(|i| VariableId::from_raw(i as u32)).collect();
    input.covariates = columns.into();
}

#[test]
#[ignore = "timing harness for grouped CATE wall time and exact output parity in release builds"]
fn grouped_local_linear_runtime_benchmark() {
    let estimator = CausalForest::new().with_n_trees(200).with_max_depth(6);
    for (n, p) in [(800, 1), (4_000, 1), (20_000, 8)] {
        let mut input = simulation(&estimator, n, 81_011 + n as u64, "strong");
        add_noise_columns(&mut input, p);
        let x_rows = [-1.5, 0.0, 1.5].map(|x| {
            let mut row = vec![0.0; p];
            row[0] = x;
            row
        });
        let profiles = x_rows.each_ref().map(Vec::as_slice);
        let ctx = ExecutionContext::for_tests(81_012);
        let run = |method| match method {
            0 => estimator.grouped_cate_inner::<true>(&input, &profiles, 4, &ctx).unwrap(),
            1 => estimator.grouped_cate(&input, &profiles, 4, &ctx).unwrap(),
            _ => estimator
                .grouped_local_linear_cate(
                    &input,
                    &profiles,
                    4,
                    LocalLinearForestOptions::default(),
                    &ctx,
                )
                .unwrap(),
        };
        let expected = bit_pattern(&run(0));
        black_box(run(1));
        black_box(run(2));
        for round in 0..9 {
            for i in 0..3 {
                let method = (i + round) % 3;
                let start = Instant::now();
                let result = black_box(run(method));
                let elapsed = start.elapsed().as_nanos();
                if method < 2 {
                    assert_eq!(bit_pattern(&result), expected);
                }
                println!(
                    "CATE_TIME {n} {p} {} {round} {elapsed}",
                    ["reference", "mean", "local"][method]
                );
            }
        }
    }
}
