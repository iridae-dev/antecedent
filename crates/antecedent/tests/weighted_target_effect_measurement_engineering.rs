//! Engineering tests of the surface `weighted_target_effect_measurement.rs` covers. `weighted_target_effect_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::inference::{KernelFamily, TransportKernel};
use antecedent::{EstimatorId, RefuteSuite, Study, WeightedTargetDeclaration};
use antecedent_core::{AverageEffectQuery, ExecutionContext, StreamDomain, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::standard_normal;
use common::measurement::grid_seed;

const Z95: f64 = 1.959_963_984_540_054;
const BASE_ROWS: usize = 1500;
const SEED_BASE: u64 = 0x5E1D_7A4C;

/// One replicate: the analytic interval of the kernel-weighted effect, or `None` when the
/// weighted-overlap check refuses the target.
fn interval(centre: f64, bandwidth: f64, n: usize, seed: u64) -> Option<(f64, f64)> {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0x32);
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
    let pairs = [("t", t), ("y", y), ("z", z)];
    let borrowed: Vec<(&str, &[f64])> = pairs.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let data = TabularData::from_f64_columns(borrowed).ok()?;
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(2, 0), (2, 1), (0, 1)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).ok()?;
    }
    let declaration = WeightedTargetDeclaration::kernel(
        TransportKernel::new(KernelFamily::Gaussian, bandwidth).ok()?,
        vec![VariableId::from_raw(2)],
        vec![centre],
        None,
    )
    .ok()?;
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    let result = Study::tabular(data)
        .graph(graph)
        .query(query)
        .weighted_target(declaration)
        .estimator(EstimatorId::Aipw)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .ok()?
        .run(&ExecutionContext::for_tests(seed))
        .ok()?;
    let effect = result.estimate().as_effect()?;
    let half = Z95 * effect.se_analytic();
    Some((effect.ate - half, effect.ate + half))
}

#[test]
fn a_target_far_from_the_rows_is_refused_on_every_replicate() {
    // The kernel at centre 6 with bandwidth 0.3 leaves no arm with effective rows.
    let n = BASE_ROWS / 2;
    for rep in 0..20 {
        assert!(interval(6.0, 0.3, n, grid_seed(SEED_BASE + rep)).is_none());
    }
}
