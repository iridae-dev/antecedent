//! The batch (`analyze_many`) routes: shared cross-fitted AIPW nuisances, and
//! the typed boundary of what a batch covers.
//!
//! A batch shares cross-fitted AIPW nuisance fits between queries that would
//! fit the identical nuisance (same rows, treatment coding, adjustment design,
//! fold plan and learner options), and every shared result is bit-identical to
//! the per-query fit. A batch covers average effects (`estimate_many`,
//! `prepare`) and discrete joint `InterventionResponse` cells (`prepare_cells`);
//! any other query is refused with `route_not_supported`, naming `analyze`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "sharing a nuisance fit must not move a single bit of the estimate"
)]

use antecedent::{BatchStudy, EstimatorId, RefuteSuite};
use antecedent_core::{AverageEffectQuery, ExecutionContext, StreamDomain, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::standard_normal;

const T1: u32 = 0;
const T2: u32 = 1;
const Y1: u32 = 2;
const Y2: u32 = 3;
const Z: u32 = 4;

/// Two binary treatments and two outcomes, all confounded by one `z`.
fn two_by_two(n: usize, seed: u64) -> (TabularData, Dag) {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0xB5);
    let (mut t1, mut t2, mut y1, mut y2, mut z) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let zi = standard_normal(&mut rng);
        z[i] = zi;
        let p1 = 1.0 / (1.0 + (-(-0.2 + 0.8 * zi)).exp());
        let p2 = 1.0 / (1.0 + (-(0.1 - 0.6 * zi)).exp());
        t1[i] = f64::from(rng.next_f64() < p1);
        t2[i] = f64::from(rng.next_f64() < p2);
        y1[i] = 2.0 * t1[i] + 0.5 * t2[i] + zi + 0.3 * standard_normal(&mut rng);
        y2[i] = -t1[i] + 1.5 * t2[i] - 0.5 * zi + 0.3 * standard_normal(&mut rng);
    }
    let pairs = [("t1", t1), ("t2", t2), ("y1", y1), ("y2", y2), ("z", z)];
    let borrowed: Vec<(&str, &[f64])> = pairs.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let data = TabularData::from_f64_columns(borrowed).unwrap();
    let mut graph = Dag::with_variables(5);
    for (from, to) in [(Z, T1), (Z, T2), (Z, Y1), (Z, Y2), (T1, Y1), (T1, Y2), (T2, Y1), (T2, Y2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    (data, graph)
}

fn ate(treatment: u32, outcome: u32) -> AverageEffectQuery {
    AverageEffectQuery::binary_ate(VariableId::from_raw(treatment), VariableId::from_raw(outcome))
}

fn deferred_batch(
    data: &TabularData,
    graph: &Dag,
    queries: &[AverageEffectQuery],
    ctx: &ExecutionContext,
) -> antecedent::PreparedBatch {
    BatchStudy::new(data.clone(), graph.clone())
        .estimator(EstimatorId::Aipw)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .prepare_deferred(queries, ctx)
        .unwrap()
}

#[test]
fn batch_joint_publication_matches_covariance_gaussian_band_and_adjustment_references() {
    use antecedent_kernels::{norm_cdf, norm_pdf, norm_sf};
    antecedent::evidence_unit!("capability", "design_based.batch_joint_family_inference");

    let n = 160;
    let (data, graph) = two_by_two(n, 73);
    let ctx = ExecutionContext::for_tests(73);
    let queries = [ate(T1, Y1), ate(T1, Y2)];
    let completed = deferred_batch(&data, &graph, &queries, &ctx).execute_retained(&ctx).unwrap();
    let effect = |i: usize| completed.results()[i].estimate().as_effect().unwrap();
    let influences =
        [effect(0), effect(1)].map(|effect| effect.scores.influence.as_deref().unwrap());
    assert!(influences.iter().all(|values| values.len() == n));
    let n = f64::from(u32::try_from(n).unwrap());
    let means = influences.map(|column| column.iter().sum::<f64>() / n);
    let covariance = |i: usize, j: usize| {
        influences[i]
            .iter()
            .zip(influences[j])
            .map(|(x, y)| (x - means[i]) * (y - means[j]))
            .sum::<f64>()
            / (n * (n - 1.0))
    };
    let standard_errors = [covariance(0, 0).sqrt(), covariance(1, 1).sqrt()];
    let rho = covariance(0, 1) / (standard_errors[0] * standard_errors[1]);
    assert!(rho.abs() > 0.01 && rho.abs() < 0.99, "fixture has a nondegenerate correlation");
    let residual_sd = (1.0 - rho * rho).sqrt();
    let raw_pvalues = [0, 1].map(|i| 2.0 * norm_sf(effect(i).ate.abs() / standard_errors[i]));
    let low_p = usize::from(raw_pvalues[1] < raw_pvalues[0]);
    let high_p = 1 - low_p;
    let low_bh = (2.0 * raw_pvalues[low_p]).min(raw_pvalues[high_p]);

    for i in 0..2 {
        let effect = effect(i);
        assert_eq!(
            effect.family.publication.unwrap().0,
            "design_based.batch_joint_family_inference"
        );
        let reported = effect.joint.covariance.as_ref().unwrap();
        assert_eq!(reported.dim, 2);
        for j in 0..2 {
            assert!((reported.get(i, j) - covariance(i, j)).abs() < 1e-12);
        }
        let (lower, upper, level) = effect.family.simultaneous_interval.unwrap();
        assert_eq!(level, 0.95);
        assert!((effect.ate - lower - (upper - effect.ate)).abs() < 1e-12);
        let critical = (upper - lower) / (2.0 * standard_errors[i]);
        // Integrate P(-c < Y < c | X=x) over -c < X < c. The product uses a
        // finite seeded simulation, so compare its cutoff by probability mass.
        let step = 2.0 * critical / 4096.0;
        let probability = (0..4096)
            .map(|k| {
                let x = -critical + (f64::from(k) + 0.5) * step;
                let conditional = norm_cdf((critical - rho * x) / residual_sd)
                    - norm_cdf((-critical - rho * x) / residual_sd);
                norm_pdf(x) * conditional
            })
            .sum::<f64>()
            * step;
        assert!((probability - 0.95).abs() < 0.015, "{probability}");
        let (bh, by) = effect.family.adjusted_p_values.unwrap();
        let expected_bh = if i == low_p { low_bh } else { raw_pvalues[high_p] };
        let expected_by = (1.5 * expected_bh).min(1.0);
        assert!(expected_bh > 0.0);
        assert!((bh / expected_bh - 1.0).abs() < 1e-10, "{bh} vs {expected_bh}");
        assert!((by / expected_by - 1.0).abs() < 1e-10, "{by} vs {expected_by}");
    }
}
