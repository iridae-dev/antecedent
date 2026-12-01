//! Known-truth tests of a weighted target population through the study API.
//!
//! The planted effect is heterogeneous, `tau(z) = 1 + z`, so the effect for a population is the
//! weighted mean of `tau` over that population's row weights. Every expected value is that
//! closed form on the planted rows (and the hand-computed Kish quantities of the weights), never
//! a call into the estimator under test. The target is declared on the study as a kernel over
//! each row's distance to the target centre, the way a Python caller declares it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares identical computations and indexes with small literals"
)]

use antecedent::inference::{KernelFamily, TransportKernel};
use antecedent::{
    EstimatorId, RefuteSuite, Study, StudyResult, WeightedTargetDeclaration,
};
use antecedent_core::{
    AverageEffectQuery, ExecutionContext, StreamDomain, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::standard_normal;

const Z: u32 = 2;

struct Fixture {
    data: TabularData,
    graph: Dag,
    query: AverageEffectQuery,
    z: Vec<f64>,
}

fn fixture(n: usize, seed: u64) -> Fixture {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0x31);
    let mut z = vec![0.0; n];
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    for i in 0..n {
        let zi = standard_normal(&mut rng);
        z[i] = zi;
        let p = 1.0 / (1.0 + (-(0.9 * zi)).exp());
        t[i] = f64::from(rng.next_f64() < p);
        y[i] = (1.0 + zi) * t[i] + zi + 0.3 * standard_normal(&mut rng);
    }
    let pairs = [("t", t), ("y", y), ("z", z.clone())];
    let borrowed: Vec<(&str, &[f64])> = pairs.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let data = TabularData::from_f64_columns(borrowed).unwrap();
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(2, 0), (2, 1), (0, 1)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    Fixture { data, graph, query, z }
}

fn kernel(family: KernelFamily, bandwidth: f64) -> TransportKernel {
    TransportKernel::new(family, bandwidth).unwrap()
}

/// The declared kernel target of `z` around `centre`.
fn declaration(family: KernelFamily, bandwidth: f64, centre: f64) -> WeightedTargetDeclaration {
    WeightedTargetDeclaration::kernel(
        kernel(family, bandwidth),
        vec![VariableId::from_raw(Z)],
        vec![centre],
        None,
    )
    .unwrap()
}

/// The kernel weights of `z`, computed here by hand from the rows' distances to `centre`.
fn kernel_weights(z: &[f64], family: KernelFamily, bandwidth: f64, centre: f64) -> Vec<f64> {
    let distances: Vec<f64> = z.iter().map(|zi| (zi - centre).abs()).collect();
    kernel(family, bandwidth).weights(&distances).unwrap()
}

/// Closed-form effect of the weighted target: the weighted mean of `tau(z) = 1 + z`.
fn closed_form(z: &[f64], weights: &[f64]) -> f64 {
    let mass: f64 = weights.iter().sum();
    weights.iter().zip(z).map(|(w, zi)| w * (1.0 + zi)).sum::<f64>() / mass
}

fn builder(fx: &Fixture) -> antecedent::StudyBuilder {
    Study::tabular(fx.data.clone())
        .graph(fx.graph.clone())
        .estimator(EstimatorId::Aipw)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
}

fn run(
    fx: &Fixture,
    target: Option<WeightedTargetDeclaration>,
    seed: u64,
) -> Result<StudyResult, antecedent::CausalError> {
    let mut builder = builder(fx);
    if let Some(target) = target {
        builder = builder.weighted_target(target);
    }
    builder.query(fx.query.clone()).build()?.run(&ExecutionContext::for_tests(seed))
}

fn ate_and_se(result: &StudyResult) -> (f64, f64) {
    let effect = result.estimate().as_effect().unwrap();
    (effect.ate, effect.se_analytic())
}

#[cfg(all(feature = "development", feature = "evidence-trace"))]
#[test]
fn compiled_weighted_target_returns_its_unit_in_fresh_and_prepared_execution() {
    const OWNER: &str = "estimate.weighted_target_effect";
    let publications = || {
        let path = std::env::var_os("ANTECEDENT_EVIDENCE_TRACE")?;
        let origin = std::thread::current();
        let name = origin.name().unwrap();
        Some(
            std::fs::read_to_string(path)
                .unwrap_or_default()
                .lines()
                .filter(|line| {
                    let fields: Vec<_> = line.split('\t').take(6).collect();
                    matches!(fields.as_slice(), ["route", _, test, _, "capability", OWNER] if *test == name)
                })
                .count(),
        )
    };
    let fx = fixture(2_000, 53);
    let study = builder(&fx)
        .weighted_target(declaration(KernelFamily::Gaussian, 0.5, 1.0))
        .query(fx.query.clone())
        .build()
        .unwrap();
    let ctx = ExecutionContext::for_tests(53);
    let before = publications();
    let fresh = study.run(&ctx).unwrap();
    assert_eq!(fresh.unit().unwrap().record_id(), OWNER);
    let after_fresh = publications();
    if let (Some(before), Some(after)) = (before, after_fresh) {
        assert!(after > before, "fresh execution did not publish its exact owner");
    }
    let prepared = study.prepare(&ctx).unwrap();
    let clicked = prepared.estimate(&fx.data, &ctx).unwrap();
    assert_eq!(clicked.unit().unwrap().record_id(), OWNER);
    assert_eq!(ate_and_se(&fresh), ate_and_se(&clicked));
    if let (Some(before), Some(after)) = (after_fresh, publications()) {
        assert!(after > before, "prepared execution did not publish its exact owner");
    }
}

#[test]
fn a_kernel_neighbourhood_effect_equals_the_closed_form_weighted_effect() {
    let fx = fixture(3_000, 21);
    let weights = kernel_weights(&fx.z, KernelFamily::Gaussian, 0.5, 1.0);
    let truth = closed_form(&fx.z, &weights);
    let result = run(&fx, Some(declaration(KernelFamily::Gaussian, 0.5, 1.0)), 21).unwrap();
    let (ate, se) = ate_and_se(&result);
    assert!((ate - truth).abs() < 4.0 * se, "ate {ate} se {se} truth {truth}");
    // The whole-population effect is another number: the target moved the answer.
    let everyone = run(&fx, None, 21).unwrap();
    assert!((ate_and_se(&everyone).0 - ate).abs() > 0.5);
    // The unweighted run is the plain AverageEffect cell: its truth is the sample mean of
    // tau(z) = 1 + z over every row.
    let (all_ate, all_se) = ate_and_se(&everyone);
    let all_truth = closed_form(&fx.z, &vec![1.0; fx.z.len()]);
    assert!((all_ate - all_truth).abs() < 4.0 * all_se, "ate {all_ate} truth {all_truth}");
}

#[test]
fn the_effect_tracks_the_closed_form_across_bandwidths_and_families() {
    let fx = fixture(4_000, 22);
    for (family, bandwidth) in [
        (KernelFamily::Gaussian, 0.4),
        (KernelFamily::Gaussian, 1.2),
        (KernelFamily::Epanechnikov, 1.5),
        (KernelFamily::Tricube, 2.0),
    ] {
        let weights = kernel_weights(&fx.z, family, bandwidth, 0.5);
        let truth = closed_form(&fx.z, &weights);
        let result = run(&fx, Some(declaration(family, bandwidth, 0.5)), 22).unwrap();
        let (ate, se) = ate_and_se(&result);
        assert!((ate - truth).abs() < 4.0 * se, "{family:?} h={bandwidth}: {ate} vs {truth}");
    }
    // The unweighted AverageEffect cell on the same rows: the sample mean of tau(z) = 1 + z.
    let (all_ate, all_se) = ate_and_se(&run(&fx, None, 22).unwrap());
    let all_truth = closed_form(&fx.z, &vec![1.0; fx.z.len()]);
    assert!((all_ate - all_truth).abs() < 4.0 * all_se, "ate {all_ate} truth {all_truth}");
}

