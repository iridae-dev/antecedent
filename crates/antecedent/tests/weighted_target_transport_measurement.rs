//! Coverage of the trial-to-target IPW interval for a kernel-weighted target population.
//!
//! Trial rows have `z ~ N(0, 1)`, target rows `z ~ N(1, 1)`, treatment is randomized in the
//! trial and the effect is `tau(z) = 1 + z`. The target is the Gaussian kernel neighbourhood of
//! centre `c` and bandwidth `h` within the target population, whose effect has the closed form
//! `1 + (1 + c / h^2) / (1 + 1 / h^2)`. Each replicate transports the trial contrast with the
//! true selection and treatment probabilities and scores the delta-method interval
//! `ate ± z·se` the compiled transport query publishes against that closed form.
//!
//! One test per overlap regime. The moderate regime keeps the Kish ESS fraction of the target
//! weights well above the floor; the thin regime sits 1.5 standard deviations into the tail of
//! the target, as narrow as the overlap gate admits on every replicate (at bandwidth 0.5 the
//! target falls below the 5% ESS floor and the gate refuses it; at 0.6 it refuses a few percent
//! of replicates, more than the skip cap allows). A replicate the gate refuses is skipped
//! rather than scored.
//!
//! Ignored tests run via `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::sync::Arc;

use antecedent::inference::{KernelFamily, TransportKernel};
use antecedent::{
    BayesianConfig, InferenceMode, RefuteSuite, Study, StudyResult, TransportTrialSpec,
    WeightedTargetDeclaration,
};
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    StreamDomain, TransportQuery, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::standard_normal;
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n, grid_seed,
    map_replicates, n_sim,
};

const INTERVAL: &str = "analytic_wald";
const DGP: &str = "planted_effect_modification_trial_to_kernel_target_closed_form";
const Z95: f64 = 1.959_963_984_540_054;
const BASE_ROWS: usize = 3000;
const SEED_BASE: u64 = 0x7B1A_C0DE;

/// One replicate's study result for the weighted target (frequentist, or the Laplace
/// posterior when `bayesian`), or `None` when the overlap gates refuse the target at build.
fn weighted_result(
    centre: f64,
    bandwidth: f64,
    n: usize,
    seed: u64,
    bayesian: bool,
) -> Option<StudyResult> {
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
    let mut builder = Study::tabular(data)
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
        .bootstrap_replicates(0);
    if bayesian {
        builder =
            builder.inference(InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(2_000)));
    }
    builder.build().ok()?.run(&ExecutionContext::for_tests(seed)).ok()
}

/// One replicate: the Wald interval the compiled transport query publishes for the weighted
/// target, or `None` when the overlap gates refuse the target at build.
fn interval(centre: f64, bandwidth: f64, n: usize, seed: u64) -> Option<(f64, f64)> {
    let result = weighted_result(centre, bandwidth, n, seed, false)?;
    let effect = result.estimate().as_effect()?;
    let half = Z95 * effect.se_analytic();
    Some((effect.ate - half, effect.ate + half))
}

fn construction() -> Construction {
    Construction {
        query: "TransportQuery".into(),
        graph_class: "Admg".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "transport.trial_ipw".into(),
        interval_method: INTERVAL.into(),
        se_kind: "iid".into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: "weighted_target_transported.mean".into(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: None,
    }
}

fn assert_coverage_over(test: &'static str, centre: f64, bandwidths: &[f64]) {
    let n = grid_n(BASE_ROWS);
    for &bandwidth in bandwidths {
        let h2 = bandwidth * bandwidth;
        let truth = 1.0 + (1.0 + centre / h2) / (1.0 + 1.0 / h2);
        let runs = map_replicates(n_sim(), |rep| {
            interval(centre, bandwidth, n, grid_seed(SEED_BASE + rep))
        });
        let mut tally = CoverageTally::for_record(
            RecordKey { test, dgp: DGP, interval: INTERVAL },
            REPORTED_LEVEL,
        )
        .labelled(format!("centre {centre} bandwidth {bandwidth}"));
        for run in runs {
            let Some(band) = run else {
                tally.skip();
                continue;
            };
            tally.bind_validation(
                &construction(),
                ScopeFacts {
                    row_count: n as u64,
                    replicates_ok: None,
                    posterior_draws: None,
                    unidentified_mass: 0.0,
                },
                "not_applicable",
            );
            tally.record(Some(band), truth);
        }
        tally.assert();
    }
}

#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn weighted_target_transport_interval_covers_across_bandwidths() {
    assert_coverage_over(
        "weighted_target_transport_interval_covers_across_bandwidths",
        1.0,
        &[0.6, 1.0, 1.6],
    );
}

#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn weighted_target_transport_interval_covers_under_thin_overlap() {
    assert_coverage_over(
        "weighted_target_transport_interval_covers_under_thin_overlap",
        2.5,
        &[0.8, 1.0],
    );
}

/// The Laplace posterior of the weighted-target contrast on the moderate-overlap design
/// (centre 1, bandwidth 0.8; closed-form truth 2). A replicate succeeds when the posterior mean
/// sits within `z_0.975` posterior standard deviations of the closed form; the success rate is
/// then held to the nominal `0.95`, so a posterior mean that missed the truth by more than its
/// own spread would fail the criterion. The tolerance is the nominal Wald half-width of the
/// published spread, derived from the posterior itself and never read off an output.
// Record key: the point-accuracy record of the weighted-target transport capability
// (interval method `none`, Bayesian laplace); the assay line is declared with the coordinator's
// numbering.
#[doc = "antecedent-measurement-group 2606 grid"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn bayesian_weighted_target_transport_posterior_mean_within_posterior_spread() {
    let test = "bayesian_weighted_target_transport_posterior_mean_within_posterior_spread";
    let (centre, bandwidth) = (1.0, 0.8);
    let h2 = bandwidth * bandwidth;
    let truth = 1.0 + (1.0 + centre / h2) / (1.0 + 1.0 / h2);
    let n = grid_n(BASE_ROWS);
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: DGP, interval: "none" },
        REPORTED_LEVEL,
    )
    .labelled(format!("centre {centre} bandwidth {bandwidth} laplace"));
    let runs = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(SEED_BASE + 0x100 + rep);
        let result = weighted_result(centre, bandwidth, n, seed, true)?;
        result.posterior.as_ref()?;
        let effect = result.estimate().as_effect()?;
        Some((effect.ate, effect.se_analytic()))
    });
    for run in runs {
        let Some((mean, sd)) = run else {
            tally.skip();
            continue;
        };
        let mut bound = construction();
        bound.inference = "Bayesian".into();
        bound.interval_method = "none".into();
        tally.bind_validation(
            &bound,
            ScopeFacts {
                row_count: n as u64,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        let success = sd.is_finite() && sd > 0.0 && (mean - truth).abs() <= Z95 * sd;
        tally.record_performance(&vec![mean, sd], success);
    }
    tally.assert_performance("posterior_mean_within_z975_posterior_standard_deviations");
}
