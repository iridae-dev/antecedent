//! Engineering tests of the surface `weighted_target_transport_calibration.rs` covers. `weighted_target_transport_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::sync::Arc;

use antecedent::inference::{KernelFamily, TransportKernel};
use antecedent::{RefuteSuite, Study, TransportTrialSpec, WeightedTargetDeclaration};
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    StreamDomain, TransportQuery, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::standard_normal;
use common::calibration::grid_seed;

const Z95: f64 = 1.959_963_984_540_054;
const BASE_ROWS: usize = 3000;
const SEED_BASE: u64 = 0x7B1A_C0DE;

/// One replicate: the Wald interval the compiled transport query publishes for the weighted
/// target, or `None` when the overlap gates refuse the target at build.
fn interval(centre: f64, bandwidth: f64, n: usize, seed: u64) -> Option<(f64, f64)> {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0x42);
    let (mut z, mut y) = (vec![0.0; n], vec![0.0; n]);
    let (mut treatment, mut trial) = (vec![0.0; n], vec![0.0; n]);
    let mut selection = vec![0.0; n];
    for i in 0..n {
        let in_trial = i % 2 == 0;
        trial[i] = f64::from(in_trial);
        let zi = standard_normal(&mut rng) + if in_trial { 0.0 } else { 1.0 };
        z[i] = zi;
        selection[i] = 1.0 / (1.0 + (zi - 0.5).exp());
        let a = rng.next_f64() < 0.5;
        treatment[i] = f64::from(a);
        y[i] = (1.0 + zi) * f64::from(a) + zi + 0.3 * standard_normal(&mut rng);
    }
    let pairs = [
        ("a", treatment),
        ("y", y),
        ("trial", trial),
        ("s", selection),
        ("e", vec![0.5; n]),
        ("z", z),
    ];
    let borrowed: Vec<(&str, &[f64])> = pairs.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let data = TabularData::from_f64_columns(borrowed).ok()?;
    let declaration = WeightedTargetDeclaration::kernel(
        TransportKernel::new(KernelFamily::Gaussian, bandwidth).ok()?,
        vec![VariableId::from_raw(5)],
        vec![centre],
        None,
    )
    .ok()?;
    let mut dag = Dag::with_variables(6);
    dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).ok()?;
    let response = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(Arc::from([0.0, 1.0])),
        ),
    });
    let query = TransportQuery::new(response, "trial", "target", [VariableId::from_raw(0)]);
    let result = Study::tabular(data)
        .graph(dag)
        .query(CausalQuery::Transport(query))
        .selection_targets(Arc::<[VariableId]>::from(Vec::new()))
        .transport_trial(TransportTrialSpec {
            trial: VariableId::from_raw(2),
            selection_probability: VariableId::from_raw(3),
            treatment_probability: VariableId::from_raw(4),
        })
        .weighted_target(declaration)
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
fn a_target_far_from_the_target_rows_is_refused_on_every_replicate() {
    let n = BASE_ROWS / 2;
    for rep in 0..20 {
        assert!(interval(8.0, 0.2, n, grid_seed(SEED_BASE + rep)).is_none());
    }
}
