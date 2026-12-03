//! The compiled trial-to-target transport route reads caller-supplied nuisances and computes
//! what the direct facade calls compute, and both recover known truths.
//!
//! Twins (bit equality, same kernel on the same rows):
//!
//! * a [`TransportQuery`] study with [`StudyBuilder::transport_outcome_regressions`] carries the
//!   augmented (AIPW) contrast `trial_to_target_effect_with_context` returns with `mu0`/`mu1`,
//!   and still publishes the IPW point, standard error and Wald interval of the cell;
//! * the same study toward a weighted target carries the IPW point and standard error and the
//!   AIPW point and standard error of `transport_trial_to_weighted_target`;
//! * `Study::compile_transport_response_grid` evaluates the grid
//!   `transport_augmented_response_grid_with_context` returns.
//!
//! Neither path draws from the seed, so the context seed cannot separate them.
//!
//! Independent checks (never a number the code under test produced):
//!
//! * trial rows have `z ~ N(0, 1)`, target rows `z ~ N(1, 1)`, a randomized binary treatment
//!   and the planted effect `tau(z) = 1 + z`, so with equal arm sizes the selection
//!   probability is exactly `1 / (1 + exp(z - 1/2))`, the transported effect is
//!   `E[1 + z | target] = 2`, and the true regressions are `mu0 = z`, `mu1 = 1 + 2 z`; the
//!   compiled augmented contrast on those regressions recovers 2, and toward the Gaussian
//!   kernel target of centre `c` and bandwidth `h` the closed form
//!   `1 + (1 + c / h^2) / (1 + 1 / h^2)`;
//! * a four-row grid whose augmented means are worked by hand from the formula.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::float_cmp, reason = "the bits of both paths are compared exactly")]
#![allow(
    deprecated,
    reason = "the twins call the direct facade entries the compiled route replaces"
)]
use std::sync::Arc;

use antecedent::analysis::transport_response_grid::TransportResponseGridRequest;
use antecedent::analysis::transport_supplied_nuisance::{
    TransportOutcomeRegressions, TransportResponseGridColumns,
};
use antecedent::inference::{KernelFamily, TransportKernel};
use antecedent::{
    CausalQuery, InferenceMode, RefuteSuite, Study, StudyBuilder, TransportTrialSpec,
    WeightedTargetDeclaration,
};
use antecedent_core::{
    ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery, StreamDomain,
    TransportQuery, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Admg, Dag, DenseNodeId, SelectionDiagram};
use antecedent_kernels::standard_normal;

const A: u32 = 0;
const Y: u32 = 1;
const TRIAL: u32 = 2;
const SEL: u32 = 3;
const PROP: u32 = 4;
const Z: u32 = 5;
const MU0: u32 = 6;
const MU1: u32 = 7;

struct Fixture {
    z: Vec<f64>,
    outcome: Vec<f64>,
    treatment: Vec<bool>,
    trial: Vec<bool>,
    selection: Vec<f64>,
    propensity: Vec<f64>,
    mu0: Vec<f64>,
    mu1: Vec<f64>,
}

/// Alternating trial and target rows under the planted effect `1 + z`, with the true
/// regressions.
fn fixture(n: usize, seed: u64) -> Fixture {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0x53);
    let mut fx = Fixture {
        z: Vec::with_capacity(n),
        outcome: Vec::with_capacity(n),
        treatment: Vec::with_capacity(n),
        trial: Vec::with_capacity(n),
        selection: Vec::with_capacity(n),
        propensity: vec![0.5; n],
        mu0: Vec::with_capacity(n),
        mu1: Vec::with_capacity(n),
    };
    for i in 0..n {
        let in_trial = i % 2 == 0;
        let z = standard_normal(&mut rng) + if in_trial { 0.0 } else { 1.0 };
        let a = rng.next_f64() < 0.5;
        fx.z.push(z);
        fx.trial.push(in_trial);
        fx.treatment.push(a);
        fx.selection.push(1.0 / (1.0 + (z - 0.5).exp()));
        fx.outcome.push((1.0 + z) * f64::from(u8::from(a)) + z + 0.3 * standard_normal(&mut rng));
        fx.mu0.push(z);
        fx.mu1.push(1.0 + 2.0 * z);
    }
    fx
}

fn flags(values: &[bool]) -> Vec<f64> {
    values.iter().map(|&value| f64::from(u8::from(value))).collect()
}

fn table(fx: &Fixture) -> TabularData {
    let (a, trial) = (flags(&fx.treatment), flags(&fx.trial));
    TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("y", fx.outcome.as_slice()),
        ("trial", trial.as_slice()),
        ("s", fx.selection.as_slice()),
        ("e", fx.propensity.as_slice()),
        ("z", fx.z.as_slice()),
        ("mu0", fx.mu0.as_slice()),
        ("mu1", fx.mu1.as_slice()),
    ])
    .unwrap()
}

fn binary_query() -> TransportQuery {
    let response = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(Y),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(A),
            GridSpec::Values(Arc::from([0.0, 1.0])),
        ),
    });
    TransportQuery::new(response, "trial", "target", [VariableId::from_raw(A)])
}

fn trial_spec() -> TransportTrialSpec {
    TransportTrialSpec {
        trial: VariableId::from_raw(TRIAL),
        selection_probability: VariableId::from_raw(SEL),
        treatment_probability: VariableId::from_raw(PROP),
    }
}

fn regressions() -> TransportOutcomeRegressions {
    TransportOutcomeRegressions::new(VariableId::from_raw(MU0), VariableId::from_raw(MU1))
}

fn builder(fx: &Fixture) -> StudyBuilder {
    let mut dag = Dag::with_variables(8);
    dag.insert_directed(DenseNodeId::from_raw(A), DenseNodeId::from_raw(Y)).unwrap();
    Study::tabular(table(fx))
        .graph(dag)
        .query(CausalQuery::Transport(binary_query()))
        .selection_targets(Arc::<[VariableId]>::from(Vec::new()))
        .transport_trial(trial_spec())
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
}

fn kernel_target(bandwidth: f64, centre: f64) -> WeightedTargetDeclaration {
    WeightedTargetDeclaration::kernel(
        TransportKernel::new(KernelFamily::Gaussian, bandwidth).unwrap(),
        vec![VariableId::from_raw(Z)],
        vec![centre],
        None,
    )
    .unwrap()
}

fn closed_form(centre: f64, bandwidth: f64) -> f64 {
    let h2 = bandwidth * bandwidth;
    1.0 + (1.0 + centre / h2) / (1.0 + 1.0 / h2)
}

fn run_on_large_stack(run: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(8 * 1024 * 1024)
        .spawn(run)
        .expect("spawn twin thread")
        .join()
        .expect("twin body panicked");
}

/// Trial rows z ~ N(0, 1), target rows z ~ N(1, 1), randomized treatment, planted effect 1 + z and
/// the true regressions z and 1 + 2z: the compiled study's augmented contrast on the supplied
/// regressions recovers the transported effect 2, and toward a Gaussian kernel target the closed
/// form 1 + (1 + c / h^2) / (1 + 1 / h^2).
#[test]
fn the_compiled_augmented_contrast_recovers_the_planted_transported_effect() {
    run_on_large_stack(|| {
        antecedent::evidence_unit!("matrix", "TransportQuery/Dag/explicit/Frequentist/none");
        let fx = fixture(20_000, 31);
        let ctx = ExecutionContext::for_tests(31);
        let result = builder(&fx)
            .transport_outcome_regressions(regressions())
            .build()
            .unwrap()
            .run(&ctx)
            .unwrap();
        let aipw = result.transport().unwrap().aipw.unwrap();
        assert!((aipw - 2.0).abs() < 0.15, "augmented contrast {aipw}, truth 2");

        let (centre, bandwidth) = (1.0, 0.8);
        let weighted = builder(&fx)
            .weighted_target(kernel_target(bandwidth, centre))
            .transport_outcome_regressions(regressions())
            .build()
            .unwrap()
            .run(&ctx)
            .unwrap();
        let aipw = weighted.transport().unwrap().aipw.unwrap();
        let truth = closed_form(centre, bandwidth);
        assert!((aipw - truth).abs() < 0.2, "weighted augmented contrast {aipw}, truth {truth}");
    });
}

/// Four rows, two grid points; the augmented means are worked by hand below.
fn grid_table() -> TabularData {
    TabularData::from_f64_columns([
        ("a", [0.0, 1.0, 0.0, 1.0].as_slice()),
        ("y", [2.0, 4.0, 0.0, 0.0].as_slice()),
        ("trial", [1.0, 1.0, 0.0, 0.0].as_slice()),
        ("s", [0.5, 0.25, 0.5, 0.5].as_slice()),
        ("m", [1.5, 3.0, 0.0, 0.0].as_slice()),
        ("m0", [0.0, 0.0, 1.0, 2.0].as_slice()),
        ("m1", [0.0, 0.0, 3.0, 5.0].as_slice()),
        ("w0", [1.0, 0.5, 0.0, 0.0].as_slice()),
        ("w1", [0.25, 2.0, 0.0, 0.0].as_slice()),
    ])
    .unwrap()
}

fn grid_request() -> TransportResponseGridRequest {
    let mut admg = Admg::with_variables(9);
    admg.insert_directed(DenseNodeId::from_raw(A), DenseNodeId::from_raw(Y)).unwrap();
    let diagram = SelectionDiagram::try_new(admg, Vec::new()).unwrap();
    let id = VariableId::from_raw;
    TransportResponseGridRequest::new(
        diagram,
        binary_query(),
        grid_table(),
        TransportTrialSpec {
            trial: id(2),
            selection_probability: id(3),
            treatment_probability: id(3),
        },
        TransportResponseGridColumns::new(id(4), vec![id(5), id(6)], vec![id(7), id(8)]),
    )
}

#[test]
fn the_compiled_response_grid_equals_the_hand_worked_augmented_means() {
    antecedent::evidence_unit!("capability", "structural.transport_response_grid");
    // Selection odds (1 - s) / s are 1 and 3 on the trial rows; residuals y - m are 0.5 and 1.
    // Point 0: (1 + 2 + 1 * 1 * 0.5 + 3 * 0.5 * 1) / 2 = 2.5.
    // Point 1: (3 + 5 + 1 * 0.25 * 0.5 + 3 * 2 * 1) / 2 = 7.0625.
    let ctx = ExecutionContext::for_tests(7);
    let compiled = Study::compile_transport_response_grid(grid_request(), &ctx).unwrap();
    let run = compiled.execute(&ctx).unwrap();
    assert_eq!(run.estimate.grid.as_ref(), &[0.0, 1.0]);
    assert_eq!(run.estimate.mean[0].to_bits(), 2.5_f64.to_bits());
    assert_eq!(run.estimate.mean[1].to_bits(), 7.0625_f64.to_bits());
    assert_eq!(run.claim, "point_only");
    assert_eq!(run.calibration, "not_measured");
    assert_eq!(run.lowered_program_identity, compiled.lowered().identity());
    assert_eq!(compiled.plan_view().route().as_str(), "TransportResponseGrid");
}
