//! Repeated-sampling coverage for the remaining static cells.
//!
//! Static responses (Kennedy-DR curve bands, the g-computation intervention
//! level, the `cell.aipw` joint cell mean, and the CPDAG class-aware joint-IF
//! band; disagreeing completions publish an unbanded identified set, pinned
//! here), static mediation (NDE/NIE,
//! Frequentist bootstrap and the Bayesian product-of-Gaussians posterior),
//! path-specific effects, interventional distributions near 0 and 1, and the
//! Bayesian counterfactual mean ITE. Each DGP is inside the cell's stated
//! assumptions; the truth is derived next to each generator. Probes outside a
//! cell's assumptions (the `bayesian.gcomp` misspecification, the
//! Bayesian response scored against the population rather than the
//! sample-covariate target, a mediator–outcome-confounded mediation law)
//! print their measured coverage with `CoverageTally::report`-style lines and
//! are not gated.
//!
//! Ignored tests run via `assurance/measurement.sh` (release build).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use std::sync::Arc;

use antecedent::{
    AcceptedGraph, BatchStudy, BayesianConfig, CellFamilyContrast, EstimatorId, InferenceMode,
    RefuteSuite, Study, StudyBuilder, StudyResult,
};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ConditionalEffectQuery, ContinuousDomain, CounterfactualQuery,
    ExecutionContext, GridSpec, Intervention, InterventionalDistributionQuery, MediationContrast,
    MediationQuery, OutcomeFunctional, PathSpecificEffectQuery, ResponseFunctional,
    ResponseIdentification, ResponseQuery, ResponseUncertainty, ResponseValue, Value, VariableId,
};
use antecedent_data::{TableView, TabularData};
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::{Cpdag, Dag, DenseNodeId, Pag, TieredBackground, WithinTier};

use common::measurement::{
    CoverageTally, GRID_POINTS, REPORTED_LEVEL, RecordKey, Z90, Z95, gaussian, grid_n,
    map_replicates, n_sim, normal_interval, quantile_interval,
};
use common::measurement_bind::{bind, bind_all};
// The laws this suite shares with the `calibration_*` suites live in one owner, so the
// two measurements of a cell cannot silently diverge.
use common::static_dgp::{
    bernoulli, counterfactual_data, distribution_data, path_data, sigmoid, table, two_path_data,
    uniform,
};

const LEVEL: f64 = 0.9;
const DRAWS: usize = 400;

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn dag(n: u32, edges: &[(u32, u32)]) -> Dag {
    let mut g = Dag::with_variables(n);
    for &(a, b) in edges {
        g.insert_directed(d(a), d(b)).unwrap();
    }
    g
}

fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(DRAWS).prior_scale(10.0))
}

/// Posterior equal-tailed interval of the effect column.
fn posterior_interval(result: &StudyResult) -> Option<(f64, f64)> {
    posterior_interval_at(result, LEVEL)
}

/// Posterior equal-tailed interval of the effect column at `level`.
fn posterior_interval_at(result: &StudyResult, level: f64) -> Option<(f64, f64)> {
    let posterior = result.posterior.as_ref()?;
    let col = posterior.effect_column()?;
    quantile_interval(posterior.draws.column(col).ok()?, level)
}

/// Print a probe's measured coverage without gating.
fn report_probe(name: &str, covered: u32, scored: u32, extra: &str) {
    eprintln!(
        "calibration {name} (probe, not gated): nominal={LEVEL:.2} coverage={:.3} ({covered}/{scored}) {extra}",
        f64::from(covered) / f64::from(scored.max(1))
    );
}

fn mean_sd(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let sd = (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt();
    (mean, sd)
}

// ======================================================================
// Static responses on a Dag
// ======================================================================

/// Continuous-treatment response law (columns `t, y, z`):
/// `z ~ N(0,1)`, `t = ρ z + √(1−ρ²) e` (Var t = 1), `y = 1 + 2t + 0.8z + e`.
///
/// The dose–response `m(a) = E[Y | do(T=a)] = 1 + 2a` is linear, so the
/// Kennedy local-quadratic smoother is unbiased at every bandwidth, the
/// additive-GAM outcome and Gaussian treatment-law nuisances are correctly
/// specified, and the Bayesian linear-additive model is the true model.
/// The gated tests use [`RHO`] = 0.3; the Kennedy overlap probe uses 0.6, where
/// the density ratio `f(t)/f(t|z)` is heavy-tailed at the grid ends.
/// Returns the sample mean of `z` for the sample-covariate target.
fn response_data_rho(n: usize, rho: f64, seed: u64) -> (TabularData, f64) {
    let mut g = gaussian(seed);
    let (mut t, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let sd = (1.0 - rho * rho).sqrt();
    for i in 0..n {
        z[i] = g();
        t[i] = rho * z[i] + sd * g();
        y[i] = 1.0 + 2.0 * t[i] + 0.8 * z[i] + g();
    }
    let z_bar = z.iter().sum::<f64>() / n as f64;
    (table(&[("t", &t), ("y", &y), ("z", &z)]), z_bar)
}

/// Confounding strength of the gated response DGP.
const RHO: f64 = 0.3;

fn response_data(n: usize, seed: u64) -> (TabularData, f64) {
    response_data_rho(n, RHO, seed)
}

fn response_dag() -> Dag {
    dag(3, &[(2, 0), (2, 1), (0, 1)])
}

const GRID: [f64; 5] = [-1.0, -0.5, 0.0, 0.5, 1.0];

fn curve_query() -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: v(1),
        treatment: ContinuousDomain::new(v(0), GridSpec::Values(GRID.to_vec().into())),
    })
}

fn level_query(level: f64) -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: v(1),
        interventions: Arc::from([Intervention::set(v(0), Value::f64(level))]),
    })
}

fn response_options(simultaneous: Option<u32>) -> ContinuousResponseOptions {
    response_options_at(LEVEL, simultaneous)
}

fn response_options_at(level: f64, simultaneous: Option<u32>) -> ContinuousResponseOptions {
    ContinuousResponseOptions {
        bandwidth: Some(0.5),
        confidence_level: level,
        simultaneous_replicates: simultaneous,
        ..ContinuousResponseOptions::default()
    }
}

fn run_response_study(
    data: TabularData,
    graph: impl antecedent::IntoGraphInput,
    query: ResponseQuery,
    inference: InferenceMode,
    options: Option<ContinuousResponseOptions>,
    estimator: Option<EstimatorId>,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let mut builder = Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::Response(query))
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0);
    if let Some(options) = options {
        builder = builder.response_options(options);
    }
    if let Some(estimator) = estimator {
        builder = builder.estimator(estimator);
    }
    let study = builder.build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

fn run_response(
    data: TabularData,
    graph: impl antecedent::IntoGraphInput,
    query: ResponseQuery,
    inference: InferenceMode,
    options: Option<ContinuousResponseOptions>,
    estimator: Option<EstimatorId>,
    seed: u64,
) -> Option<StudyResult> {
    run_response_study(data, graph, query, inference, options, estimator, seed)
        .map(|(_, result)| result)
}

/// One replicate fitted at the gated level and again at the level the runtime
/// reports by default, on one simulated dataset.
///
/// The two fits differ only in `confidence_level`: the response estimator draws
/// its nuisance fit, influence functions and multiplier replicates from the
/// data and the seed, and takes the level only for the interval quantile, so
/// each level's interval is a function of the same draw and is valid evidence
/// at its own level.
struct LevelPair {
    gated: (Study, StudyResult),
    reported: (Study, StudyResult),
}

/// Fit `query` at [`LEVEL`] and at [`REPORTED_LEVEL`] on the same data and seed.
fn run_response_pair(
    data: &TabularData,
    graph: &(impl antecedent::IntoGraphInput + Clone),
    query: &ResponseQuery,
    inference: impl Fn() -> InferenceMode,
    simultaneous: Option<u32>,
    seed: u64,
) -> Option<LevelPair> {
    let fit = |level| {
        run_response_study(
            data.clone(),
            graph.clone(),
            query.clone(),
            inference(),
            Some(response_options_at(level, simultaneous)),
            None,
            seed,
        )
    };
    Some(LevelPair { gated: fit(LEVEL)?, reported: fit(REPORTED_LEVEL)? })
}

/// One record-keyed tally per grid coordinate of a response band.
fn grid_tallies(key: RecordKey) -> Vec<CoverageTally> {
    GRID.iter().map(|a| CoverageTally::for_record(key, LEVEL).labelled(format!("a={a}"))).collect()
}

/// [`grid_tallies`] at the runtime's reported level, emitted without a gate.
fn reported_grid_tallies(key: RecordKey) -> Vec<CoverageTally> {
    GRID.iter()
        .map(|a| {
            CoverageTally::for_record(key, REPORTED_LEVEL).labelled(format!("a={a}")).unasserted()
        })
        .collect()
}

/// `(mean, lower, upper)` per grid coordinate of a pointwise or simultaneous band.
fn band(result: &StudyResult) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let response = result.response()?;
    let ResponseIdentification::PointIdentified(ResponseValue::Surface { mean, .. }) =
        &response.estimate
    else {
        return None;
    };
    let (ResponseUncertainty::PointwiseBand { lower, upper, .. }
    | ResponseUncertainty::SimultaneousBand { lower, upper, .. }) = &response.uncertainty
    else {
        return None;
    };
    Some((mean.to_vec(), lower.to_vec(), upper.to_vec()))
}

fn scalar_interval(result: &StudyResult) -> Option<(f64, f64)> {
    match result.response()?.uncertainty {
        ResponseUncertainty::Scalar { lower, upper, .. } => Some((lower, upper)),
        _ => None,
    }
}

/// Score a pair's pointwise bands per grid coordinate against `truth(j)`; a pair
/// without both bands skips every tally.
fn score_band_pair(
    gated: &mut [CoverageTally],
    reported: &mut [CoverageTally],
    pair: Option<&LevelPair>,
    truth: impl Fn(usize) -> f64,
) {
    let bands = pair.and_then(|p| Some((band(&p.gated.1)?, band(&p.reported.1)?)));
    let (Some(pair), Some((at_gated, at_reported))) = (pair, bands) else {
        gated.iter_mut().chain(reported.iter_mut()).for_each(CoverageTally::skip);
        return;
    };
    bind_all(&mut gated.iter_mut().collect::<Vec<_>>(), &pair.gated.0, &pair.gated.1);
    bind_all(&mut reported.iter_mut().collect::<Vec<_>>(), &pair.reported.0, &pair.reported.1);
    for (tallies, (_, lower, upper)) in [(gated, at_gated), (reported, at_reported)] {
        for (j, tally) in tallies.iter_mut().enumerate() {
            tally.record(Some((lower[j], upper[j])), truth(j));
        }
    }
}

/// Score a pair's scalar intervals against `truth`; a failed pair skips both.
fn score_scalar_pair(
    gated: &mut CoverageTally,
    reported: &mut CoverageTally,
    pair: Option<&LevelPair>,
    truth: f64,
) {
    let Some(pair) = pair else {
        gated.skip();
        reported.skip();
        return;
    };
    bind(gated, &pair.gated.0, &pair.gated.1);
    bind(reported, &pair.reported.0, &pair.reported.1);
    gated.record(scalar_interval(&pair.gated.1), truth);
    reported.record(scalar_interval(&pair.reported.1), truth);
}

/// Kennedy-DR pointwise band: nominal 90% at each of the five grid points,
/// scored against `m(a) = 1 + 2a`.
#[doc = "antecedent-measurement-group 419 grid"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l90.response_curve_dag_frequentist_pointwise_nominal_90_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l90.response_curve_dag_frequentist_pointwise_nominal_90_coverage.v2_validation_none.a_0_5"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l90.response_curve_dag_frequentist_pointwise_nominal_90_coverage.v2_validation_none.a_1"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l90.response_curve_dag_frequentist_pointwise_nominal_90_coverage.v2_validation_none.a__0_5"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l90.response_curve_dag_frequentist_pointwise_nominal_90_coverage.v2_validation_none.a__1"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_frequentist_pointwise_nominal_90_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_frequentist_pointwise_nominal_90_coverage.v2_validation_none.a_0_5"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_frequentist_pointwise_nominal_90_coverage.v2_validation_none.a_1"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_frequentist_pointwise_nominal_90_coverage.v2_validation_none.a__0_5"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_frequentist_pointwise_nominal_90_coverage.v2_validation_none.a__1"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn response_curve_dag_frequentist_pointwise_nominal_90_coverage() {
    // Gated at 90%; the runtime's default 95% band is fitted on the same data
    // and recorded beside it.
    let key = RecordKey {
        test: "response_curve_dag_frequentist_pointwise_nominal_90_coverage",
        dgp: "response_data",
        interval: "analytic_se",
    };
    let mut tallies = grid_tallies(key);
    let mut reported = reported_grid_tallies(key);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 21_000 + rep;
        let (data, _) = response_data(grid_n(500), seed);
        run_response_pair(
            &data,
            &response_dag(),
            &curve_query(),
            || InferenceMode::Frequentist,
            None,
            seed,
        )
    });
    for run in &runs {
        score_band_pair(&mut tallies, &mut reported, run.as_ref(), |j| 1.0 + 2.0 * GRID[j]);
    }
    // Grid point 0: a=1 measured 0.885 at 2000 replicates, under the floor.
    for (j, tally) in tallies.iter().enumerate() {
        if j + 1 == GRID.len() {
            tally.assert_boundary_at([Some(0.885), None, None]);
        } else {
            tally.assert();
        }
    }
    reported.iter().for_each(CoverageTally::emit);
}

/// Overlap-stress probe (ρ = 0.6): same law and band, measured coverage only.
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn response_curve_dag_frequentist_weak_overlap_probe() {
    let mut covered = [0u32; 5];
    let mut scored = 0u32;
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 21_500 + rep;
        let (data, _) = response_data_rho(500, 0.6, seed);
        run_response(
            data,
            response_dag(),
            curve_query(),
            InferenceMode::Frequentist,
            Some(response_options(None)),
            None,
            seed,
        )
    });
    for result in &runs {
        if let Some((_, lower, upper)) = result.as_ref().and_then(band) {
            scored += 1;
            for (j, a) in GRID.iter().enumerate() {
                let truth = 1.0 + 2.0 * a;
                covered[j] += u32::from(lower[j] <= truth && truth <= upper[j]);
            }
        }
    }
    for (j, a) in GRID.iter().enumerate() {
        report_probe(
            &format!("response_curve_dag_frequentist_weak_overlap_a={a}"),
            covered[j],
            scored,
            "t = 0.6 z + 0.8 e (heavy-tailed density ratio)",
        );
    }
}

/// Kennedy-DR simultaneous (sup-t multiplier) band: the joint event "all five
/// grid truths inside the band" at nominal 90%. Scored as in the Unknown-cell
/// test: the unit interval against 0.5 (covered) or 2.0 (missed).
#[doc = "antecedent-measurement-group 420 grid"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.simultaneous_band.l90.response_curve_dag_frequentist_simultaneous_nominal_90_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.simultaneous_band.l95.response_curve_dag_frequentist_simultaneous_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn response_curve_dag_frequentist_simultaneous_nominal_90_coverage() {
    // Gated at 90%; the runtime's default 95% band is fitted on the same data
    // and recorded beside it.
    let key = RecordKey {
        test: "response_curve_dag_frequentist_simultaneous_nominal_90_coverage",
        dgp: "response_data",
        interval: "simultaneous_band",
    };
    let mut tally = CoverageTally::for_record(key, LEVEL);
    let mut reported = CoverageTally::for_record(key, REPORTED_LEVEL).unasserted();
    let mut half_widths = Vec::new();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 22_000 + rep;
        let (data, _) = response_data(grid_n(500), seed);
        run_response_pair(
            &data,
            &response_dag(),
            &curve_query(),
            || InferenceMode::Frequentist,
            Some(1_000),
            seed,
        )
    });
    for scored in &runs {
        let Some(pair) = scored else {
            tally.skip();
            reported.skip();
            continue;
        };
        for (at, (study, result)) in [(&mut tally, &pair.gated), (&mut reported, &pair.reported)] {
            assert!(
                matches!(
                    result.response().map(|r| &r.uncertainty),
                    Some(ResponseUncertainty::SimultaneousBand { .. })
                ),
                "simultaneous replicates must publish a SimultaneousBand"
            );
            bind(at, study, result);
            let Some((mean, lower, upper)) = band(result) else {
                at.record(None, 0.5);
                continue;
            };
            let covered = GRID
                .iter()
                .enumerate()
                .all(|(j, a)| lower[j] <= 1.0 + 2.0 * a && 1.0 + 2.0 * a <= upper[j]);
            debug_assert_eq!(mean.len(), GRID.len());
            at.record(Some((0.0, 1.0)), if covered { 0.5 } else { 2.0 });
        }
        if let Some((_, lower, upper)) = band(&pair.gated.1) {
            half_widths.push((upper[2] - lower[2]) / 2.0);
        }
    }
    let (w, _) = mean_sd(&half_widths);
    eprintln!(
        "calibration response_curve_dag_frequentist_simultaneous: mean half-width at a=0 {w:.4}"
    );
    tally.assert_boundary_at([Some(0.873), None, None]);
    reported.emit();
}

/// Bayesian linear-additive response curve. The credible band holds the
/// empirical covariate distribution fixed (its stated assumption), so its
/// target is the sample-covariate curve `1 + 2a + 0.8·z̄`. The same band
/// scored against the population curve `1 + 2a` is printed as a probe.
#[doc = "antecedent-measurement-group 421 grid"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l90.response_curve_dag_bayesian_pointwise_nominal_90_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l90.response_curve_dag_bayesian_pointwise_nominal_90_coverage.v2_validation_none.a_0_5"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l90.response_curve_dag_bayesian_pointwise_nominal_90_coverage.v2_validation_none.a_1"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l90.response_curve_dag_bayesian_pointwise_nominal_90_coverage.v2_validation_none.a__0_5"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l90.response_curve_dag_bayesian_pointwise_nominal_90_coverage.v2_validation_none.a__1"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l95.response_curve_dag_bayesian_pointwise_nominal_90_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l95.response_curve_dag_bayesian_pointwise_nominal_90_coverage.v2_validation_none.a_0_5"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l95.response_curve_dag_bayesian_pointwise_nominal_90_coverage.v2_validation_none.a_1"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l95.response_curve_dag_bayesian_pointwise_nominal_90_coverage.v2_validation_none.a__0_5"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l95.response_curve_dag_bayesian_pointwise_nominal_90_coverage.v2_validation_none.a__1"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn response_curve_dag_bayesian_pointwise_nominal_90_coverage() {
    // Gated at 90%; the runtime's default 95% band is fitted on the same data
    // and recorded beside it.
    let key = RecordKey {
        test: "response_curve_dag_bayesian_pointwise_nominal_90_coverage",
        dgp: "response_data",
        interval: "posterior_quantile",
    };
    let mut tallies = grid_tallies(key);
    let mut reported = reported_grid_tallies(key);
    let mut population = [0u32; 5];
    let mut scored = 0u32;
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 23_000 + rep;
        let (data, z_bar) = response_data(grid_n(500), seed);
        let pair = run_response_pair(&data, &response_dag(), &curve_query(), bayes, None, seed);
        (pair, z_bar)
    });
    for (pair, z_bar) in &runs {
        score_band_pair(&mut tallies, &mut reported, pair.as_ref(), |j| {
            1.0 + 2.0 * GRID[j] + 0.8 * z_bar
        });
        if let Some((_, lower, upper)) = pair.as_ref().and_then(|p| band(&p.gated.1)) {
            scored += 1;
            for (j, covered) in population.iter_mut().enumerate() {
                let truth = 1.0 + 2.0 * GRID[j];
                *covered += u32::from(lower[j] <= truth && truth <= upper[j]);
            }
        }
    }
    for (j, a) in GRID.iter().enumerate() {
        report_probe(
            &format!("response_curve_dag_bayesian_population_target_a={a}"),
            population[j],
            scored,
            "target 1 + 2a (population covariate law)",
        );
    }
    for tally in &tallies {
        tally.assert();
    }
    reported.iter().for_each(CoverageTally::emit);
}

/// Additive-GAM g-computation level `E[Y | do(T = 1)] = 3`; its SE includes the
/// covariate-average influence, so the target is the population level.
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn intervention_response_dag_frequentist_nominal_90_coverage() {
    // Gated at 90%; the runtime's default 95% interval is fitted on the same
    // data and recorded beside it.
    let key = RecordKey {
        test: "intervention_response_dag_frequentist_nominal_90_coverage",
        dgp: "response_data",
        interval: "analytic_se",
    };
    let mut tally = CoverageTally::for_record(key, LEVEL);
    let mut reported = CoverageTally::for_record(key, REPORTED_LEVEL).unasserted();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 24_000 + rep;
        let (data, _) = response_data(grid_n(500), seed);
        run_response_pair(
            &data,
            &response_dag(),
            &level_query(1.0),
            || InferenceMode::Frequentist,
            None,
            seed,
        )
    });
    for pair in &runs {
        score_scalar_pair(&mut tally, &mut reported, pair.as_ref(), 3.0);
    }
    tally.assert();
    reported.emit();
}

/// Bayesian level at `do(T = 1)`: sample-covariate target `3 + 0.8·z̄` (gated),
/// population target `3` (probe).
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn intervention_response_dag_bayesian_nominal_90_coverage() {
    // Gated at 90%; the runtime's default 95% interval is fitted on the same
    // data and recorded beside it.
    let key = RecordKey {
        test: "intervention_response_dag_bayesian_nominal_90_coverage",
        dgp: "response_data",
        interval: "posterior_quantile",
    };
    let mut tally = CoverageTally::for_record(key, LEVEL);
    let mut reported = CoverageTally::for_record(key, REPORTED_LEVEL).unasserted();
    let (mut population, mut scored) = (0u32, 0u32);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 25_000 + rep;
        let (data, z_bar) = response_data(grid_n(500), seed);
        let pair = run_response_pair(&data, &response_dag(), &level_query(1.0), bayes, None, seed);
        (pair, z_bar)
    });
    for (pair, z_bar) in &runs {
        score_scalar_pair(&mut tally, &mut reported, pair.as_ref(), 3.0 + 0.8 * z_bar);
        if let Some((lo, hi)) = pair.as_ref().and_then(|p| scalar_interval(&p.gated.1)) {
            scored += 1;
            population += u32::from(lo <= 3.0 && 3.0 <= hi);
        }
    }
    report_probe(
        "intervention_response_dag_bayesian_population_target",
        population,
        scored,
        "target 3 (population covariate law)",
    );
    tally.assert();
    reported.emit();
}

// ------------------------------------------------------------ cell.aipw

/// Joint binary treatments drawn from a multinomial logit, so the `cell.aipw`
/// four-cell assignment model is correctly specified (columns `t1, t2, y, z`):
/// `z ~ N(0,1)`, `P(cell = c | z) ∝ exp(α_c + β_c z)` over `(t1,t2) ∈ {00,01,10,11}`
/// with `α = (0, −0.2, 0.1, −0.3)`, `β = (0, 0.5, −0.4, 0.8)`;
/// `y = 1 + t1 + 0.5 t2 + 0.7 t1·t2 + z + 0.2 z·t1 + e`. The per-cell outcome
/// regressions are linear in `z`, and `E[Y | do(t1=1, t2=1)] = 3.2`.
fn cell_data(n: usize, seed: u64) -> TabularData {
    const ALPHA: [f64; 4] = [0.0, -0.2, 0.1, -0.3];
    const BETA: [f64; 4] = [0.0, 0.5, -0.4, 0.8];
    let mut g = gaussian(seed);
    let mut u = uniform(seed);
    let (mut t1, mut t2, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = g();
        let weights: Vec<f64> = (0..4).map(|c| (ALPHA[c] + BETA[c] * z[i]).exp()).collect();
        let total: f64 = weights.iter().sum();
        let draw = u() * total;
        let mut acc = 0.0;
        let mut cell = 3;
        for (c, w) in weights.iter().enumerate() {
            acc += w;
            if draw < acc {
                cell = c;
                break;
            }
        }
        // cell index = 2·t1 + t2
        t1[i] = f64::from(u8::from(cell >= 2));
        t2[i] = f64::from(u8::from(cell % 2 == 1));
        y[i] = 1.0 + t1[i] + 0.5 * t2[i] + 0.7 * t1[i] * t2[i] + z[i] + 0.2 * z[i] * t1[i] + g();
    }
    table(&[("t1", &t1), ("t2", &t2), ("y", &y), ("z", &z)])
}

/// `cell.aipw` publishes a 95% normal interval for the requested cell mean.
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn intervention_response_cell_aipw_nominal_95_coverage() {
    let graph = dag(4, &[(3, 0), (3, 1), (3, 2), (0, 1), (0, 2), (1, 2)]);
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: v(2),
        interventions: Arc::from([
            Intervention::set(v(0), Value::f64(1.0)),
            Intervention::set(v(1), Value::f64(1.0)),
        ]),
    });
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "intervention_response_cell_aipw_nominal_95_coverage",
            dgp: "cell_data",
            interval: "analytic_se",
        },
        0.95,
    );
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 26_000 + rep;
        let result = run_response_study(
            cell_data(grid_n(800), seed),
            graph.clone(),
            query.clone(),
            InferenceMode::Frequentist,
            None,
            Some(EstimatorId::CellAipw),
            seed,
        );
        if rep == 0
            && let Some((_, result)) = &result
        {
            assert_eq!(result.logical_plan.estimator.as_deref(), Some("cell.aipw"));
        }
        result
    });
    for result in &runs {
        match result {
            Some((study, result)) => {
                bind(&mut tally, study, result);
                tally.record(scalar_interval(result), 3.2);
            }
            None => tally.skip(),
        }
    }
    tally.assert();
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
fn unit_weights(data: TabularData, n: usize) -> TabularData {
    data.with_weights(Arc::from(vec![1.0; n])).expect("unit observation weights")
}

fn cell_query() -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: v(2),
        interventions: Arc::from([
            Intervention::set(v(0), Value::f64(1.0)),
            Intervention::set(v(1), Value::f64(1.0)),
        ]),
    })
}

const WEIGHTED_CELL_VARIANTS: [(bool, RefuteSuite); 6] = [
    (false, RefuteSuite::None),
    (true, RefuteSuite::None),
    (false, RefuteSuite::Cheap),
    (true, RefuteSuite::Cheap),
    (false, RefuteSuite::Full),
    (true, RefuteSuite::Full),
];

/// `cell.aipw` with unit observation weights, so the fit is the weighted construction. The
/// weights are constant, so the interventional mean stays 3.2.
fn weighted_cell_aipw(test: &'static str) {
    let graph = dag(4, &[(3, 0), (3, 1), (3, 2), (0, 1), (0, 2), (1, 2)]);
    let query = cell_query();
    // One name per variant: the name keys a tally's extension state and decision.
    let mut tallies: Vec<CoverageTally> = (0..WEIGHTED_CELL_VARIANTS.len())
        .map(|variant| {
            let tally = CoverageTally::for_record(
                RecordKey { test, dgp: "cell_data", interval: "analytic_se" },
                0.95,
            );
            if variant > 0 { tally.named(format!("{test}#v{variant}")) } else { tally }
        })
        .collect();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 27_000 + rep;
        let n = grid_n(800);
        let data = unit_weights(cell_data(n, seed), n);
        WEIGHTED_CELL_VARIANTS
            .iter()
            .map(|(accepted, suite)| {
                let supplied = if *accepted {
                    Study::tabular(data.clone()).graph(AcceptedGraph::from(graph.clone()))
                } else {
                    Study::tabular(data.clone()).graph(graph.clone())
                };
                let study = supplied
                    .query(CausalQuery::Response(query.clone()))
                    .inference(InferenceMode::Frequentist)
                    .estimator(EstimatorId::CellAipw)
                    .refute(*suite)
                    .bootstrap_replicates(0)
                    .build()
                    .ok()?;
                let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
                Some((study, result))
            })
            .collect::<Vec<_>>()
    });
    for replicate in &runs {
        for (tally, outcome) in tallies.iter_mut().zip(replicate) {
            match outcome {
                Some((study, result)) => {
                    bind(tally, study, result);
                    tally.record(scalar_interval(result), 3.2);
                }
                None => tally.skip(),
            }
        }
    }
    for tally in &tallies {
        tally.assert();
    }
}

#[doc = "antecedent-measurement-group 2176 grid"]
#[doc = "antecedent-measurement-assay construction:InterventionResponse/Dag/explicit/Frequentist/none#weighted_or_dependent_cell_aipw_interval ~all_observed.mean.complete%2Bweights%3Dsampling cov.intervention_response.dag.frequentist.analytic_se.l95.intervention_response_weighted_cell_aipw_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay construction:InterventionResponse/Dag/explicit/Frequentist/cheap#weighted_or_dependent_cell_aipw_interval ~all_observed.mean.complete%2Bweights%3Dsampling cov.intervention_response.dag.frequentist.analytic_se.l95.intervention_response_weighted_cell_aipw_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay construction:InterventionResponse/Dag/explicit/Frequentist/full#weighted_or_dependent_cell_aipw_interval ~all_observed.mean.complete%2Bweights%3Dsampling cov.intervention_response.dag.frequentist.analytic_se.l95.intervention_response_weighted_cell_aipw_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay construction:InterventionResponse/Dag/accepted/Frequentist/none#weighted_or_dependent_cell_aipw_interval ~all_observed.mean.complete%2Bweights%3Dsampling cov.intervention_response.dag.frequentist.analytic_se.l95.intervention_response_weighted_cell_aipw_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay construction:InterventionResponse/Dag/accepted/Frequentist/cheap#weighted_or_dependent_cell_aipw_interval ~all_observed.mean.complete%2Bweights%3Dsampling cov.intervention_response.dag.frequentist.analytic_se.l95.intervention_response_weighted_cell_aipw_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay construction:InterventionResponse/Dag/accepted/Frequentist/full#weighted_or_dependent_cell_aipw_interval ~all_observed.mean.complete%2Bweights%3Dsampling cov.intervention_response.dag.frequentist.analytic_se.l95.intervention_response_weighted_cell_aipw_coverage.v2_validation_full.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn intervention_response_weighted_cell_aipw_coverage() {
    weighted_cell_aipw("intervention_response_weighted_cell_aipw_coverage");
}

#[doc = "antecedent-measurement-group 2177 grid"]
#[doc = "antecedent-measurement-assay construction:InterventionResponse/CoDetermined/explicit/Frequentist/none#weighted_or_dependent_cell_aipw_interval ~all_observed.mean.complete%2Bweights%3Dsampling cov.intervention_response.co_determined.frequentist.analytic_se.l95.intervention_response_codetermined_weighted_cell_aipw_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay construction:InterventionResponse/CoDetermined/explicit/Frequentist/cheap#weighted_or_dependent_cell_aipw_interval ~all_observed.mean.complete%2Bweights%3Dsampling cov.intervention_response.co_determined.frequentist.analytic_se.l95.intervention_response_codetermined_weighted_cell_aipw_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay construction:InterventionResponse/CoDetermined/explicit/Frequentist/full#weighted_or_dependent_cell_aipw_interval ~all_observed.mean.complete%2Bweights%3Dsampling cov.intervention_response.co_determined.frequentist.analytic_se.l95.intervention_response_codetermined_weighted_cell_aipw_coverage.v2_validation_full"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn intervention_response_codetermined_weighted_cell_aipw_coverage() {
    for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
        let test = "intervention_response_codetermined_weighted_cell_aipw_coverage";
        let query = cell_query();
        let mut tally = CoverageTally::for_record(
            RecordKey { test, dgp: "cell_data", interval: "analytic_se" },
            0.95,
        );
        let runs = map_replicates(n_sim(), |rep| {
            let seed = 28_000 + rep;
            let n = grid_n(800);
            let data = unit_weights(cell_data(n, seed), n);
            let background = TieredBackground::from_named(
                TableView::schema(&data),
                &[vec!["z"], vec!["t1", "t2"], vec!["y"]],
                WithinTier::CoDetermined,
            )
            .unwrap();
            let study = Study::tabular(data)
                .tiered_background(background)
                .unwrap()
                .query(CausalQuery::Response(query.clone()))
                .estimator(EstimatorId::CellAipw)
                .inference(InferenceMode::Frequentist)
                .refute(suite)
                .bootstrap_replicates(0)
                .build()
                .ok()?;
            let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
            Some((study, result))
        });
        for outcome in &runs {
            match outcome {
                Some((study, result)) => {
                    bind(&mut tally, study, result);
                    tally.record(scalar_interval(result), 3.2);
                }
                None => tally.skip(),
            }
        }
        tally.assert();
    }
}

// ------------------------------------------------ CPDAG class-aware response

/// `z — t`, `z -> y`, `t -> y`; data from `z -> t`: `z ~ N(0,1)`,
/// `t = 0.8 z + e`, `y = t + z + e` (columns `t, y, z`, plus an independent
/// `w ~ N(0,1)` column for the agreeing-completion graph).
///
/// Completion `z -> t` adjusts `{z}`: `E[Y | do(t=a)] = a`. Completion
/// `t -> z` adjusts nothing: its estimator's probability limit is
/// `E[Y | t = a] = (1 + κ) a` with `κ = 0.8 / 1.64`.
fn class_response_data(n: usize, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let (mut t, mut y, mut z, mut w) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = g();
        w[i] = g();
        t[i] = 0.8 * z[i] + g();
        y[i] = t[i] + z[i] + g();
    }
    table(&[("t", &t), ("y", &y), ("z", &z), ("w", &w)])
}

/// `z -> t`, `z -> y`, `t -> y`, `w — z`: both orientations of `w — z` are
/// completions and both adjust `{z}`, so they agree and the class response is
/// point identified at `E[Y | do(t = a)] = a`, published with the joint
/// influence-function band over the two completions.
fn agreeing_cpdag() -> Cpdag {
    let mut g = Cpdag::with_variables(4);
    g.insert_directed(d(2), d(0)).unwrap();
    g.insert_directed(d(2), d(1)).unwrap();
    g.insert_directed(d(0), d(1)).unwrap();
    g.insert_undirected(d(3), d(2)).unwrap();
    g
}

/// Joint-IF scalar interval of the class-aware level `E[Y | do(t = 1)] = 1`
/// over two agreeing completions.
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn class_response_cpdag_intervention_joint_if_nominal_90_coverage() {
    // Gated at 90%; the runtime's default 95% interval is fitted on the same
    // data and recorded beside it.
    let key = RecordKey {
        test: "class_response_cpdag_intervention_joint_if_nominal_90_coverage",
        dgp: "class_response_data",
        interval: "analytic_se",
    };
    let mut tally = CoverageTally::for_record(key, LEVEL);
    let mut reported = CoverageTally::for_record(key, REPORTED_LEVEL).unasserted();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 27_000 + rep;
        let pair = run_response_pair(
            &class_response_data(grid_n(500), seed),
            &agreeing_cpdag(),
            &level_query(1.0),
            || InferenceMode::Frequentist,
            None,
            seed,
        )?;
        if rep == 0 {
            let mixture = pair.gated.1.structural_response.as_ref().expect("structural response");
            assert_eq!(
                mixture.atoms.iter().filter(|atom| atom.value.is_some()).count(),
                2,
                "two identified completions must contribute"
            );
        }
        Some(pair)
    });
    for pair in &runs {
        score_scalar_pair(&mut tally, &mut reported, pair.as_ref(), 1.0);
    }
    tally.assert();
    reported.emit();
}

/// Joint-IF pointwise band of the class-aware Kennedy curve `m(a) = a` over two
/// agreeing completions.
#[doc = "antecedent-measurement-group 426 grid"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l90.class_response_cpdag_curve_joint_if_pointwise_nominal_90_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l90.class_response_cpdag_curve_joint_if_pointwise_nominal_90_coverage.v2_validation_none.a_0_5"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l90.class_response_cpdag_curve_joint_if_pointwise_nominal_90_coverage.v2_validation_none.a_1"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l90.class_response_cpdag_curve_joint_if_pointwise_nominal_90_coverage.v2_validation_none.a__0_5"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l90.class_response_cpdag_curve_joint_if_pointwise_nominal_90_coverage.v2_validation_none.a__1"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.class_response_cpdag_curve_joint_if_pointwise_nominal_90_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.class_response_cpdag_curve_joint_if_pointwise_nominal_90_coverage.v2_validation_none.a_0_5"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.class_response_cpdag_curve_joint_if_pointwise_nominal_90_coverage.v2_validation_none.a_1"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.class_response_cpdag_curve_joint_if_pointwise_nominal_90_coverage.v2_validation_none.a__0_5"]
#[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.class_response_cpdag_curve_joint_if_pointwise_nominal_90_coverage.v2_validation_none.a__1"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn class_response_cpdag_curve_joint_if_pointwise_nominal_90_coverage() {
    // Grid point 0's `a = -1` cell measures 0.883 at 2000 replicates (1767/2000),
    // below the precision floor 0.887; grid point 2's `a = 1` cell measures 0.886
    // (1773/2000), also below the floor: named boundaries, not band failures.
    // GRID is [-1, -0.5, 0, 0.5, 1], matching `tallies`' order one for one.
    const MEASURED: [[Option<f64>; GRID_POINTS]; 5] = [
        [Some(0.883), None, None],
        [None, None, None],
        [None, None, None],
        [None, None, None],
        [Some(0.879), None, Some(0.886)],
    ];
    // Gated at 90%; the runtime's default 95% band is fitted on the same data
    // and recorded beside it.
    let key = RecordKey {
        test: "class_response_cpdag_curve_joint_if_pointwise_nominal_90_coverage",
        dgp: "class_response_data",
        interval: "analytic_se",
    };
    let mut tallies = grid_tallies(key);
    let mut reported = reported_grid_tallies(key);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 28_000 + rep;
        run_response_pair(
            &class_response_data(grid_n(500), seed),
            &agreeing_cpdag(),
            &curve_query(),
            || InferenceMode::Frequentist,
            None,
            seed,
        )
    });
    for run in &runs {
        score_band_pair(&mut tallies, &mut reported, run.as_ref(), |j| GRID[j]);
    }
    let failures: Vec<String> = tallies
        .iter()
        .zip(MEASURED)
        .filter_map(|(tally, measured)| {
            std::panic::catch_unwind(|| tally.assert_boundary_at(measured)).err().map(|e| {
                e.downcast_ref::<String>().cloned().unwrap_or_else(|| "coverage failure".into())
            })
        })
        .collect();
    reported.iter().for_each(CoverageTally::emit);
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

// ======================================================================
// Static mediation
// ======================================================================

/// Columns `t, m, y, x`: `x ~ N(0,1)`, `t = 0.5x + e`, `m = 0.6t + γ·x + 0.8e`,
/// `y = 0.4t + 0.5m + 0.5x + e`. The graph has `x -> t`, `x -> y`, `t -> m`,
/// `t -> y`, `m -> y`, plus `x -> m` when `γ ≠ 0` (a mediator–outcome
/// confounder that is not in the treatment's back-door set). NDE = 0.4,
/// NIE = 0.6·0.5 = 0.3 for a unit contrast.
fn mediation_data(n: usize, gamma: f64, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let (mut t, mut m, mut y, mut x) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        x[i] = g();
        t[i] = 0.5 * x[i] + g();
        m[i] = 0.6 * t[i] + gamma * x[i] + 0.8 * g();
        y[i] = 0.4 * t[i] + 0.5 * m[i] + 0.5 * x[i] + g();
    }
    table(&[("t", &t), ("m", &m), ("y", &y), ("x", &x)])
}

fn mediation_graph(confounded: bool) -> Dag {
    let mut edges = vec![(3, 0), (3, 2), (0, 1), (0, 2), (1, 2)];
    if confounded {
        edges.push((3, 1));
    }
    dag(4, &edges)
}

fn mediation_query(contrast: MediationContrast) -> CausalQuery {
    CausalQuery::Mediation(MediationQuery::binary(v(0), v(2), Arc::from([v(1)]), contrast))
}

fn run_mediation_study(
    gamma: f64,
    contrast: MediationContrast,
    inference: InferenceMode,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    run_mediation_study_on(
        mediation_data(grid_n(400), gamma, seed),
        gamma,
        contrast,
        inference,
        seed,
    )
}

/// [`run_mediation_study`] on a dataset the caller drew, so several contrasts of
/// one replicate can be executed on the same draw.
fn run_mediation_study_on(
    data: TabularData,
    gamma: f64,
    contrast: MediationContrast,
    inference: InferenceMode,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let bayesian = matches!(inference, InferenceMode::Bayesian(_));
    let study = Study::tabular(data)
        .graph(mediation_graph(gamma != 0.0))
        .query(mediation_query(contrast))
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(if bayesian { 0 } else { StudyBuilder::OMITTED_BOOTSTRAP })
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

fn run_mediation(
    gamma: f64,
    contrast: MediationContrast,
    inference: InferenceMode,
    seed: u64,
) -> Option<StudyResult> {
    run_mediation_study(gamma, contrast, inference, seed).map(|(_, result)| result)
}

fn mediation_interval_at(result: &StudyResult, bayesian: bool, level: f64) -> Option<(f64, f64)> {
    if bayesian {
        posterior_interval_at(result, level)
    } else {
        let z = if (level - LEVEL).abs() < 1e-12 { Z90 } else { Z95 };
        normal_interval(
            result.estimate().as_effect().unwrap().ate,
            result.estimate().as_effect().unwrap().se_bootstrap(),
            z,
        )
    }
}

fn mediation_interval(result: &StudyResult, bayesian: bool) -> Option<(f64, f64)> {
    mediation_interval_at(result, bayesian, LEVEL)
}

/// Gated at 90% by a record-less tally: that interval is rebuilt beside the
/// product, which publishes only its 95% interval. The published 95% interval is
/// scored on the same replicates and is the unit's record.
fn mediation_coverage(
    test: &'static str,
    name: &str,
    contrast: MediationContrast,
    bayesian: bool,
    truth: f64,
    seed: u64,
    measured: [Option<f64>; 3],
) {
    let key = RecordKey {
        test,
        dgp: "mediation_data",
        interval: if bayesian { "posterior_quantile" } else { "bootstrap_se" },
    };
    let mut tally = CoverageTally::new(format!("{}::l90_gate", key.test), LEVEL);
    let mut reported = CoverageTally::for_record(key, REPORTED_LEVEL).unasserted();
    let mut points = Vec::new();
    let runs = map_replicates(n_sim(), |rep| {
        let inference = if bayesian { bayes() } else { InferenceMode::Frequentist };
        let (study, result) = run_mediation_study(0.0, contrast, inference, seed + rep)?;
        if !bayesian && rep == 0 {
            assert_eq!(
                result.estimate().as_effect().unwrap().uncertainty.bootstrap.replicates_ok,
                Some(StudyBuilder::OMITTED_BOOTSTRAP)
            );
            assert_eq!(
                result.estimate().as_effect().unwrap().uncertainty.bootstrap.replicates_failed,
                Some(0)
            );
        }
        Some((study, result))
    });
    for scored in &runs {
        let Some((study, result)) = scored else {
            tally.skip();
            reported.skip();
            continue;
        };
        // The 90% gate scores an interval rebuilt beside the product; only the
        // published 95% interval is bound to the unit and recorded.
        bind_all(&mut [&mut reported], study, result);
        points.push(result.estimate().as_effect().unwrap().ate);
        tally.record(mediation_interval(result, bayesian), truth);
        reported.record(mediation_interval_at(result, bayesian, REPORTED_LEVEL), truth);
    }
    let (mean, sd) = mean_sd(&points);
    eprintln!("calibration {name}: mean point={mean:.4} truth={truth} empirical_sd={sd:.4}");
    tally.assert_boundary_at(measured);
    reported.emit();
}

#[doc = "antecedent-measurement-group 427 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Dag/explicit/Frequentist/none natural_direct.all_observed cov.mediation_effect.dag.frequentist.bootstrap_se.l95.mediation_nde_frequentist_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_nde_frequentist_nominal_90_coverage() {
    mediation_coverage(
        "mediation_nde_frequentist_nominal_90_coverage",
        "mediation_nde_frequentist",
        MediationContrast::NaturalDirect,
        false,
        0.4,
        29_000,
        [None, None, None],
    );
}

#[doc = "antecedent-measurement-group 428 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Dag/explicit/Frequentist/none natural_indirect.all_observed cov.mediation_effect.dag.frequentist.bootstrap_se.l95.mediation_nie_frequentist_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_nie_frequentist_nominal_90_coverage() {
    mediation_coverage(
        "mediation_nie_frequentist_nominal_90_coverage",
        "mediation_nie_frequentist",
        MediationContrast::NaturalIndirect,
        false,
        0.3,
        29_500,
        [None, None, None],
    );
}

#[doc = "antecedent-measurement-group 429 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Dag/explicit/Bayesian/none natural_direct.all_observed cov.mediation_effect.dag.bayesian.posterior_quantile.l95.mediation_nde_bayesian_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_nde_bayesian_nominal_90_coverage() {
    mediation_coverage(
        "mediation_nde_bayesian_nominal_90_coverage",
        "mediation_nde_bayesian",
        MediationContrast::NaturalDirect,
        true,
        0.4,
        30_000,
        [Some(0.880), None, None],
    );
}

/// Product-of-Gaussians posterior `a·b` (the highest-risk Bayesian mediation cell).
#[doc = "antecedent-measurement-group 430 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Dag/explicit/Bayesian/none natural_indirect.all_observed cov.mediation_effect.dag.bayesian.posterior_quantile.l95.mediation_nie_bayesian_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_nie_bayesian_nominal_90_coverage() {
    mediation_coverage(
        "mediation_nie_bayesian_nominal_90_coverage",
        "mediation_nie_bayesian",
        MediationContrast::NaturalIndirect,
        true,
        0.3,
        30_500,
        [None, None, None],
    );
}

/// Total, Direct and Mediated contrasts of the static mediation law, each its own
/// query and its own record at the level the runtime reports (95%).
///
/// The three contrasts of a replicate are executed separately on one simulated
/// dataset. Sharing it is valid because each tally scores a distinct functional
/// (total `0.7`, direct `0.4`, mediated `0.3`) of the same draw and is judged on
/// its own marginal coverage; the tallies are never combined into a joint claim,
/// so a pass of one contrast says nothing about another and none is adjusted.
fn mediation_contrasts_coverage(test: &'static str, bayesian: bool, base_rows: usize, seed: u64) {
    let contrasts = [
        ("total", MediationContrast::Total, 0.7),
        ("direct", MediationContrast::Direct, 0.4),
        ("mediated", MediationContrast::Mediated, 0.3),
    ];
    let key = RecordKey {
        test,
        dgp: "mediation_data",
        interval: if bayesian { "posterior_quantile" } else { "bootstrap_se" },
    };
    let mut tallies: Vec<CoverageTally> = contrasts
        .iter()
        .map(|(label, _, _)| CoverageTally::for_record(key, REPORTED_LEVEL).labelled(*label))
        .collect();
    let runs = map_replicates(n_sim(), |rep| {
        let data = mediation_data(grid_n(base_rows), 0.0, seed + rep);
        contrasts.map(|(_, contrast, _)| {
            let inference = if bayesian { bayes() } else { InferenceMode::Frequentist };
            run_mediation_study_on(data.clone(), 0.0, contrast, inference, seed + rep)
        })
    });
    for replicate in &runs {
        for ((_, _, truth), (scored, tally)) in
            contrasts.iter().zip(replicate.iter().zip(&mut tallies))
        {
            let Some((study, result)) = scored else {
                tally.skip();
                continue;
            };
            bind(tally, study, result);
            tally.record(mediation_interval_at(result, bayesian, REPORTED_LEVEL), *truth);
        }
    }
    let failures: Vec<String> = tallies
        .iter()
        .filter_map(|tally| {
            std::panic::catch_unwind(|| tally.assert()).err().map(|e| {
                e.downcast_ref::<String>().cloned().unwrap_or_else(|| "coverage failure".into())
            })
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

#[doc = "antecedent-measurement-group 431 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Dag/explicit/Frequentist/none direct.all_observed cov.mediation_effect.dag.frequentist.bootstrap_se.l95.mediation_contrasts_frequentist_nominal_95_coverage.v2_validation_none.direct"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Dag/explicit/Frequentist/none mediated.all_observed cov.mediation_effect.dag.frequentist.bootstrap_se.l95.mediation_contrasts_frequentist_nominal_95_coverage.v2_validation_none.mediated"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Dag/explicit/Frequentist/none total.all_observed cov.mediation_effect.dag.frequentist.bootstrap_se.l95.mediation_contrasts_frequentist_nominal_95_coverage.v2_validation_none.total"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_contrasts_frequentist_nominal_95_coverage() {
    mediation_contrasts_coverage(
        "mediation_contrasts_frequentist_nominal_95_coverage",
        false,
        1_000,
        37_000,
    );
}

#[doc = "antecedent-measurement-group 432 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Dag/explicit/Bayesian/none direct.all_observed cov.mediation_effect.dag.bayesian.posterior_quantile.l95.mediation_contrasts_bayesian_nominal_95_coverage.v2_validation_none.direct"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Dag/explicit/Bayesian/none mediated.all_observed cov.mediation_effect.dag.bayesian.posterior_quantile.l95.mediation_contrasts_bayesian_nominal_95_coverage.v2_validation_none.mediated"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Dag/explicit/Bayesian/none total.all_observed cov.mediation_effect.dag.bayesian.posterior_quantile.l95.mediation_contrasts_bayesian_nominal_95_coverage.v2_validation_none.total"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_contrasts_bayesian_nominal_95_coverage() {
    mediation_contrasts_coverage(
        "mediation_contrasts_bayesian_nominal_95_coverage",
        true,
        400,
        37_500,
    );
}

/// Mediator–outcome confounder `x -> m` (γ = 0.7) that is in the graph but not
/// in the treatment's back-door set. The static linear estimator regresses every
/// node on its graph parents, so `y` is adjusted for `x`; this probe records the
/// point bias and coverage on that law.
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_confounded_mediator_probe() {
    for (contrast, truth, label) in [
        (MediationContrast::NaturalDirect, 0.4, "nde"),
        (MediationContrast::NaturalIndirect, 0.3, "nie"),
    ] {
        for bayesian in [false, true] {
            let (mut covered, mut scored) = (0u32, 0u32);
            let mut points = Vec::new();
            let runs = map_replicates(n_sim(), |rep| {
                let inference = if bayesian { bayes() } else { InferenceMode::Frequentist };
                run_mediation(0.7, contrast, inference, 31_000 + rep)
            });
            for result in runs.iter().flatten() {
                points.push(result.estimate().as_effect().unwrap().ate);
                scored += 1;
                if let Some((lo, hi)) = mediation_interval(result, bayesian) {
                    covered += u32::from(lo <= truth && truth <= hi);
                }
            }
            let (mean, sd) = mean_sd(&points);
            report_probe(
                &format!(
                    "mediation_confounded_mediator_{label}_{}",
                    if bayesian { "bayesian" } else { "frequentist" }
                ),
                covered,
                scored,
                &format!("mean point={mean:.4} truth={truth} bias={:.4} sd={sd:.4}", mean - truth),
            );
        }
    }
}

// ======================================================================
// Path-specific effect (discrete functional.effect)
// ======================================================================

fn run_path(
    data: TabularData,
    graph: Dag,
    inference: InferenceMode,
    seed: u64,
) -> Result<(Study, StudyResult), String> {
    let bayesian = matches!(inference, InferenceMode::Bayesian(_));
    let query = PathSpecificEffectQuery::binary(v(0), v(2)).with_path_nodes([v(1)]);
    let study = Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::PathSpecific(query))
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(if bayesian { 0 } else { StudyBuilder::OMITTED_BOOTSTRAP })
        .build()
        .map_err(|e| e.to_string())?;
    let result = study.run(&ExecutionContext::for_tests(seed)).map_err(|e| e.to_string())?;
    Ok((study, result))
}

fn two_path_graph() -> Dag {
    dag(4, &[(3, 0), (3, 1), (3, 2), (0, 1), (0, 2), (1, 2)])
}

/// Gated at 90% by a record-less tally: that interval is rebuilt beside the
/// product, which publishes only its 95% interval. The published 95% interval is
/// scored on the same replicates and is the unit's record.
fn path_coverage(
    test: &'static str,
    dgp: &'static str,
    bayesian: bool,
    seed: u64,
    truth: f64,
    sample: impl Fn(u64) -> (TabularData, Dag) + Sync,
) {
    let key = RecordKey {
        test,
        dgp,
        interval: if bayesian { "posterior_quantile" } else { "bootstrap_se" },
    };
    let mut tally = CoverageTally::new(format!("{}::l90_gate", key.test), LEVEL);
    let mut reported = CoverageTally::for_record(key, REPORTED_LEVEL).unasserted();
    let runs = map_replicates(n_sim(), |rep| {
        let inference = if bayesian { bayes() } else { InferenceMode::Frequentist };
        let (data, graph) = sample(seed + rep);
        run_path(data, graph, inference, seed + rep)
    });
    for scored in &runs {
        let Ok((study, result)) = scored else {
            tally.skip();
            reported.skip();
            continue;
        };
        let (interval, interval_95) = if bayesian {
            (posterior_interval(result), posterior_interval_at(result, REPORTED_LEVEL))
        } else {
            (
                normal_interval(
                    result.estimate().as_effect().unwrap().ate,
                    result.estimate().as_effect().unwrap().se_bootstrap(),
                    Z90,
                ),
                normal_interval(
                    result.estimate().as_effect().unwrap().ate,
                    result.estimate().as_effect().unwrap().se_bootstrap(),
                    Z95,
                ),
            )
        };
        // The 90% gate scores an interval rebuilt beside the product; only the
        // published 95% interval is bound to the unit and recorded.
        bind_all(&mut [&mut reported], study, result);
        tally.record(interval, truth);
        reported.record(interval_95, truth);
    }
    tally.assert();
    reported.emit();
}

fn chain_sample(seed: u64) -> (TabularData, Dag) {
    (path_data(grid_n(500), seed), dag(3, &[(0, 1), (1, 2)]))
}

fn two_path_sample(seed: u64) -> (TabularData, Dag) {
    (two_path_data(grid_n(1_000), seed), two_path_graph())
}

#[doc = "antecedent-measurement-group 433 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/explicit/Frequentist/none all_observed cov.path_specific_effect.dag.frequentist.bootstrap_se.l95.path_specific_frequentist_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_frequentist_nominal_90_coverage() {
    path_coverage(
        "path_specific_frequentist_nominal_90_coverage",
        "path_data",
        false,
        32_000,
        0.2,
        chain_sample,
    );
}

#[doc = "antecedent-measurement-group 434 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/explicit/Bayesian/none all_observed cov.path_specific_effect.dag.bayesian.posterior_quantile.l95.path_specific_bayesian_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_bayesian_nominal_90_coverage() {
    path_coverage(
        "path_specific_bayesian_nominal_90_coverage",
        "path_data",
        true,
        32_500,
        0.2,
        chain_sample,
    );
}

/// Edge g-formula: a direct `t -> y` path competes with the path through `m`.
#[doc = "antecedent-measurement-group 435 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/explicit/Frequentist/none all_observed cov.path_specific_effect.dag.frequentist.bootstrap_se.l95.path_specific_two_path_frequentist_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_two_path_frequentist_nominal_90_coverage() {
    path_coverage(
        "path_specific_two_path_frequentist_nominal_90_coverage",
        "two_path_data",
        false,
        33_000,
        0.12,
        two_path_sample,
    );
}

#[doc = "antecedent-measurement-group 436 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/explicit/Bayesian/none all_observed cov.path_specific_effect.dag.bayesian.posterior_quantile.l95.path_specific_two_path_bayesian_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_two_path_bayesian_nominal_90_coverage() {
    path_coverage(
        "path_specific_two_path_bayesian_nominal_90_coverage",
        "two_path_data",
        true,
        33_500,
        0.12,
        two_path_sample,
    );
}

// ======================================================================
// Interventional distribution near 0 and 1
// ======================================================================

fn run_distribution(
    data: TabularData,
    inference: InferenceMode,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let bayesian = matches!(inference, InferenceMode::Bayesian(_));
    let query =
        InterventionalDistributionQuery::new(v(1), [Intervention::set(v(0), Value::f64(1.0))]);
    let study = Study::tabular(data)
        .graph(dag(3, &[(2, 0), (2, 1), (0, 1)]))
        .query(CausalQuery::Distribution(query))
        .inference(inference)
        .refute(RefuteSuite::None)
        // The Study default, so the gate calibrates the interval users get.
        .bootstrap_replicates(if bayesian { 0 } else { 199 })
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

/// Bayesian `P(Y = 1 | do(t = 1))` credible interval from the atom draws.
///
/// With a binary outcome the reported posterior mean column is the `Y = 1`
/// atom's probability draw for draw, so the atom interval is the runtime's
/// `posterior_quantile` interval. Gated at 90% (a record-less tally: the product
/// publishes only its 95% interval) unless `measured` names the cell's own
/// boundary coverage; the published 95% interval is scored on the same
/// replicates and is the unit's record.
fn distribution_bayesian(
    test: &'static str,
    base: f64,
    seed: u64,
    measured: Option<[f64; GRID_POINTS]>,
) {
    let truth = base + 0.015;
    let key = RecordKey { test, dgp: "distribution_data", interval: "posterior_quantile" };
    let mut tally = CoverageTally::new(format!("{}::l90_gate", key.test), LEVEL);
    let mut reported = CoverageTally::for_record(key, REPORTED_LEVEL).unasserted();
    let runs = map_replicates(n_sim(), |rep| {
        run_distribution(distribution_data(grid_n(600), base, seed + rep), bayes(), seed + rep)
    });
    for scored in &runs {
        let Some((study, result)) = scored else {
            tally.skip();
            reported.skip();
            continue;
        };
        let dist = result.distribution().expect("distribution payload");
        let posterior = result.posterior.as_ref().expect("posterior");
        let offset = usize::from(posterior.effect_column().is_some());
        let atom = dist
            .atoms
            .iter()
            .position(|a| a.outcomes[0].1.as_f64() == Some(1.0))
            .expect("Y = 1 atom");
        let column = offset + atom;
        let draws = posterior.draws.column(column).unwrap();
        if !draws.iter().all(|p| (0.0..=1.0).contains(p)) {
            tally.skip();
            reported.skip();
            continue;
        }
        // The 90% gate scores an interval rebuilt beside the product; only the
        // published 95% interval is bound to the unit and recorded.
        bind_all(&mut [&mut reported], study, result);
        tally.record(quantile_interval(draws, LEVEL), truth);
        // The returned bounds use interpolated quantiles, unlike the diagnostic above.
        reported.record(
            Some((posterior.summaries.q025[column], posterior.summaries.q975[column])),
            truth,
        );
    }
    match measured {
        Some(measured) => tally.assert_boundary_at(measured.map(Some)),
        None => tally.assert(),
    }
    reported.emit();
}

/// Measured 90% coverage at 2000 replicates: 0.851 (1702/2000). Near `p = 1`
/// the atom posterior is bounded at one and left-skewed, so the equal-tailed
/// quantile interval under-covers the sampling distribution of the atom.
#[doc = "antecedent-measurement-group 437 grid"]
#[doc = "antecedent-measurement-assay matrix:InterventionalDistribution/Dag/explicit/Bayesian/none all_observed cov.interventional_distribution.dag.bayesian.posterior_quantile.l95.interventional_distribution_bayesian_near_one_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn interventional_distribution_bayesian_near_one_nominal_90_coverage() {
    distribution_bayesian(
        "interventional_distribution_bayesian_near_one_nominal_90_coverage",
        0.95,
        33_000,
        Some([0.868, 0.861, 0.888]),
    );
}

/// Measured coverage of the near-zero atom's 90% credible interval at 2000
/// replicates: 0.875 (1750/2000), below the precision floor 0.887. Near `p = 0`
/// the conjugate atom posterior is bounded at zero and right-skewed, so its
/// equal-tailed quantile interval (mean length 0.033) sits asymmetrically
/// around the sampling distribution of the atom estimate; the near-one cell on
/// the same DGP and the same path covers 0.887 with mean length 0.039.
#[doc = "antecedent-measurement-group 438 grid"]
#[doc = "antecedent-measurement-assay matrix:InterventionalDistribution/Dag/explicit/Bayesian/none all_observed cov.interventional_distribution.dag.bayesian.posterior_quantile.l95.interventional_distribution_bayesian_near_zero_boundary_within_band.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn interventional_distribution_bayesian_near_zero_boundary_within_band() {
    distribution_bayesian(
        "interventional_distribution_bayesian_near_zero_boundary_within_band",
        0.02,
        33_500,
        Some(NEAR_ZERO_MEASURED),
    );
}

/// 90% coverage of the near-zero atom at each sample-size grid point; the base
/// point (index 1) is the 2000-replicate figure above, the others the 400-replicate
/// gate measurement.
const NEAR_ZERO_MEASURED: [f64; GRID_POINTS] = [0.835, 0.875, 0.868];

/// Frequentist published interval for `P(Y = 1 | do(t = 1))`: the logit-scale
/// delta-method interval from the per-atom bootstrap SE, at the estimator's
/// published level (95%). Every published atom bound must lie in `[0, 1]`, the
/// headline mean interval must be the `Y = 1` atom's interval, and the atom SE
/// of `Y = 1` must reproduce the scalar bootstrap SE of the mean.
fn distribution_frequentist(test: &'static str, base: f64, seed: u64) {
    const PUBLISHED_LEVEL: f64 = 0.95;
    let truth = base + 0.015;
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "distribution_data", interval: "bootstrap_se" },
        PUBLISHED_LEVEL,
    );
    let runs = map_replicates(n_sim(), |rep| {
        run_distribution(
            distribution_data(grid_n(600), base, seed + rep),
            InferenceMode::Frequentist,
            seed + rep,
        )
    });
    for scored in &runs {
        let Some((study, result)) = scored else {
            tally.skip();
            continue;
        };
        let dist = result.distribution().expect("distribution payload");
        assert_eq!(dist.atom_uncertainty.len(), dist.atoms.len(), "one interval per atom");
        for (atom, u) in dist.atoms.iter().zip(dist.atom_uncertainty.iter()) {
            if let Some((lo, hi)) = u.interval.bounds() {
                assert!(
                    (0.0..=1.0).contains(&lo) && (0.0..=1.0).contains(&hi) && lo <= hi,
                    "published bounds [{lo}, {hi}] must lie in [0, 1]"
                );
                assert!(lo <= atom.probability && atom.probability <= hi, "p̂ inside its interval");
            }
        }
        let one = dist
            .atoms
            .iter()
            .position(|a| a.outcomes[0].1.as_f64() == Some(1.0))
            .expect("Y = 1 atom");
        let atom_interval = dist.atom_uncertainty[one].interval;
        assert_eq!(dist.mean_interval, Some(atom_interval), "binary mean uses the Y = 1 atom");
        if let (Some(atom_se), Some(mean_se)) = (
            dist.atom_uncertainty[one].se_bootstrap,
            result.estimate().as_effect().unwrap().se_bootstrap(),
        ) {
            assert!((atom_se - mean_se).abs() <= 1e-12 * mean_se.max(1.0), "same replicates");
        }
        if result
            .estimate()
            .as_effect()
            .unwrap()
            .se_bootstrap()
            .as_ref()
            .is_none_or(|s| !(s.is_finite() && *s > 0.0))
        {
            tally.skip();
            continue;
        }
        bind(&mut tally, study, result);
        tally.record(atom_interval.bounds(), truth);
    }
    tally.assert();
}

#[doc = "antecedent-measurement-group 439 grid"]
#[doc = "antecedent-measurement-assay matrix:InterventionalDistribution/Dag/explicit/Frequentist/none all_observed cov.interventional_distribution.dag.frequentist.bootstrap_se.l95.interventional_distribution_frequentist_near_one_nominal_95_coverage.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn interventional_distribution_frequentist_near_one_nominal_95_coverage() {
    distribution_frequentist(
        "interventional_distribution_frequentist_near_one_nominal_95_coverage",
        0.95,
        34_000,
    );
}

#[doc = "antecedent-measurement-group 440 grid"]
#[doc = "antecedent-measurement-assay matrix:InterventionalDistribution/Dag/explicit/Frequentist/none all_observed cov.interventional_distribution.dag.frequentist.bootstrap_se.l95.interventional_distribution_frequentist_near_zero_nominal_95_coverage.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn interventional_distribution_frequentist_near_zero_nominal_95_coverage() {
    distribution_frequentist(
        "interventional_distribution_frequentist_near_zero_nominal_95_coverage",
        0.02,
        34_500,
    );
}

#[doc = "antecedent-measurement-group 441 grid"]
#[doc = "antecedent-measurement-assay matrix:InterventionalDistribution/Dag/explicit/Frequentist/none all_observed cov.interventional_distribution.dag.frequentist.bootstrap_se.l95.interventional_distribution_frequentist_interior_nominal_95_coverage.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn interventional_distribution_frequentist_interior_nominal_95_coverage() {
    distribution_frequentist(
        "interventional_distribution_frequentist_interior_nominal_95_coverage",
        0.45,
        35_500,
    );
}

// ======================================================================
// Counterfactual (Bayesian mechanism-refit posterior of the mean ITE)
// ======================================================================

/// 90% coverage of the mean-ITE credible interval at each sample-size grid point: the
/// base point (index 1) at 2000 replicates, the others at the gate's 400.
const MEAN_ITE_MEASURED: [f64; GRID_POINTS] = [0.900, 0.884, 0.885];

/// Measured coverage of the mean-ITE 90% credible interval at 2000 replicates:
/// 0.884 (1768/2000), below the precision floor 0.887. The mean ITE is the
/// path product `3 + 4·2`, so its posterior is the posterior of a product of
/// two mechanism coefficients; the equal-tailed quantile interval of that
/// skewed posterior (mean length 0.761) is slightly narrower than the sampling
/// distribution of the plug-in contrast at n = 300. The same interval at the
/// reported 95% level covers 0.930 on these replicates and is recorded.
#[doc = "antecedent-measurement-group 442 grid"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/explicit/Bayesian/none counterfactual.mean_ite cov.counterfactual.dag.bayesian.posterior_quantile.l95.counterfactual_bayesian_mean_ite_boundary_within_band.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_bayesian_mean_ite_boundary_within_band() {
    let key = RecordKey {
        test: "counterfactual_bayesian_mean_ite_boundary_within_band",
        dgp: "counterfactual_data",
        interval: "posterior_quantile",
    };
    let mut tally = CoverageTally::new(format!("{}::l90_gate", key.test), LEVEL);
    let mut reported = CoverageTally::for_record(key, REPORTED_LEVEL).unasserted();
    let graph = dag(3, &[(0, 1), (0, 2), (1, 2)]);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 35_000 + rep;
        let query =
            CounterfactualQuery::new(v(2), Arc::from([Intervention::set(v(0), Value::f64(1.0))]))
                .with_control_level(0.0);
        let (study, result) = Study::tabular(counterfactual_data(grid_n(300), seed))
            .graph(graph.clone())
            .query(CausalQuery::Counterfactual(query))
            .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(200)))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .ok()
            .and_then(|s| s.run(&ExecutionContext::for_tests(seed)).ok().map(|r| (s, r)))?;
        if rep == 0 {
            assert!(
                result.diagnostics.iter().any(|d| d.code.as_ref() == "gcm.counterfactual.bayesian"
                    && d.message.contains("mean_ite")),
                "the Bayesian counterfactual must say which quantity its interval covers"
            );
        }
        Some((study, result))
    });
    for scored in &runs {
        let Some((study, result)) = scored else {
            tally.skip();
            reported.skip();
            continue;
        };
        // The 90% gate scores an interval rebuilt beside the product; only the
        // published 95% interval is bound to the unit and recorded.
        bind_all(&mut [&mut reported], study, result);
        tally.record(posterior_interval(result), 11.0);
        reported.record(posterior_interval_at(result, REPORTED_LEVEL), 11.0);
    }
    tally.assert_boundary_at(MEAN_ITE_MEASURED.map(Some));
    reported.emit();
}

// ======================================================================
// Bayesian.gcomp AverageEffect under a misspecified outcome
// ======================================================================

/// Columns `t, y, z`: `z ~ N(0,1)`, `t ~ Bern(σ(−0.8 + z))`,
/// `y = 2t + z + q·z² + h·t·z + e`. `ATE = 2 + h·E[z] = 2`. The fitted model is
/// `y ~ 1 + t + z` (linear Gaussian), misspecified whenever `q` or `h` ≠ 0.
fn misspecified_data(n: usize, q: f64, h: f64, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let mut u = uniform(seed);
    let (mut t, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = g();
        t[i] = bernoulli(&mut u, sigmoid(-0.8 + z[i]));
        y[i] = 2.0 * t[i] + z[i] + q * z[i] * z[i] + h * t[i] * z[i] + g();
    }
    table(&[("t", &t), ("y", &y), ("z", &z)])
}

/// Measured coverage of the Bayesian gcomp credible interval on the correctly
/// specified law (gated) and on quadratic / interaction outcomes (probes).
#[doc = "antecedent-measurement-group 443 grid"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/explicit/Bayesian/none all_observed.mean cov.average_effect.dag.bayesian.posterior_quantile.l95.bayesian_gcomp_misspecification_probe.v2_validation_none.linear_outcome"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn bayesian_gcomp_misspecification_probe() {
    let graph = dag(3, &[(2, 0), (2, 1), (0, 1)]);
    let query = AverageEffectQuery::binary_ate(v(0), v(1));
    let key = RecordKey {
        test: "bayesian_gcomp_misspecification_probe",
        dgp: "misspecified_data",
        interval: "posterior_quantile",
    };
    let mut gated = CoverageTally::new(format!("{}::linear_outcome::l90_gate", key.test), LEVEL);
    let mut gated_reported =
        CoverageTally::for_record(key, REPORTED_LEVEL).labelled("linear_outcome").unasserted();
    for (q, h, label) in [(0.0, 0.0, "linear"), (0.6, 0.0, "quadratic"), (0.0, 1.0, "interaction")]
    {
        let (mut covered, mut scored) = (0u32, 0u32);
        let mut points = Vec::new();
        let runs = map_replicates(n_sim(), |rep| {
            let seed = 36_000 + rep;
            let study = Study::tabular(misspecified_data(grid_n(500), q, h, seed))
                .graph(graph.clone())
                .query(query.clone())
                .inference(bayes())
                .refute(RefuteSuite::None)
                .bootstrap_replicates(0)
                .build()
                .unwrap();
            let result = study.run(&ExecutionContext::for_tests(seed)).unwrap();
            if rep == 0 {
                assert!(
                    result
                        .estimate()
                        .as_effect()
                        .unwrap()
                        .provenance
                        .assumptions
                        .entries
                        .iter()
                        .any(|a| matches!(
                            &a.assumption,
                            antecedent_core::Assumption::ParametricRestriction(p)
                                if p.id.as_ref() == "bayesian.gcomp.linear_gaussian_outcome"
                        )),
                    "bayesian.gcomp must declare its linear-Gaussian outcome model"
                );
            }
            (study, result)
        });
        for (study, result) in &runs {
            let interval = posterior_interval(result);
            points.push(result.estimate().as_effect().unwrap().ate);
            scored += 1;
            if let Some((lo, hi)) = interval {
                covered += u32::from(lo <= 2.0 && 2.0 <= hi);
            }
            if label == "linear" {
                bind_all(&mut [&mut gated_reported], study, result);
                gated.record(interval, 2.0);
                gated_reported.record(posterior_interval_at(result, REPORTED_LEVEL), 2.0);
            }
        }
        let (mean, sd) = mean_sd(&points);
        report_probe(
            &format!("bayesian_gcomp_ate_{label}_outcome"),
            covered,
            scored,
            &format!("mean point={mean:.4} truth=2 bias={:.4} sd={sd:.4}", mean - 2.0),
        );
    }
    gated.assert();
    gated_reported.emit();
}

// ======================================================================
// Estimator accuracy on seeded samples, as coverage of the published analytic interval
// ======================================================================
//
// Each design below is a repeated-sampling form of a claim that single seeded runs used to
// assert as "the estimate lands within a tolerance of the truth". The truth is the closed
// form of the generating equations (derived next to each generator) and the level is the
// nominal 0.95 of the published `ate ± 1.96 se_analytic` interval, so no tolerance is read
// off an observed output. A replicate whose fit refuses or publishes no standard error is a
// skip and a miss, like the sibling cells.

/// Fit `query` with `estimator` (the facade default when `None`) on `data` under `graph`.
fn run_effect(
    data: TabularData,
    graph: impl antecedent::IntoGraphInput,
    query: CausalQuery,
    estimator: Option<EstimatorId>,
    seed: u64,
) -> Option<StudyResult> {
    let mut builder = Study::tabular(data)
        .graph(graph)
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0);
    if let Some(estimator) = estimator {
        builder = builder.estimator(estimator);
    }
    builder.build().ok()?.run(&ExecutionContext::for_tests(seed)).ok()
}

/// Score `truths[k]` against the analytic interval of the `k`-th result of each replicate.
fn wald_coverage(
    test: &'static str,
    truths: &[f64],
    run: impl Fn(u64) -> Option<Vec<StudyResult>> + Sync,
) {
    let mut tallies: Vec<CoverageTally> = truths
        .iter()
        .enumerate()
        .map(|(k, _)| CoverageTally::new(format!("{test}::target{k}::l95_gate"), 0.95))
        .collect();
    let runs = map_replicates(n_sim(), run);
    for replicate in &runs {
        for (k, tally) in tallies.iter_mut().enumerate() {
            match replicate.as_ref().and_then(|results| results.get(k)) {
                Some(result) => {
                    let fit = result.estimate().as_effect().unwrap();
                    tally.record(normal_interval(fit.ate, Some(fit.se_analytic()), Z95), truths[k]);
                }
                None => tally.skip(),
            }
        }
    }
    for tally in &tallies {
        tally.assert();
    }
}

fn bernoulli_half(u: &mut impl FnMut() -> f64) -> f64 {
    bernoulli(u, 0.5)
}

fn median_query(modifiers: bool) -> CausalQuery {
    let effect = AverageEffectQuery::binary_ate(v(0), v(1))
        .with_outcome_functional(OutcomeFunctional::quantile(0.5));
    if modifiers {
        CausalQuery::ConditionalEffect(
            ConditionalEffectQuery::try_new(effect.with_effect_modifiers([v(2)])).unwrap(),
        )
    } else {
        CausalQuery::AverageEffect(effect)
    }
}

/// Columns `t, y, z`: `z ~ N(0,1)`, `t ~ Bern(1/2)`, `y = 2t + 0.3z + sigma e`. The median
/// effect of `t` is the location shift 2 (Gaussian noise, symmetric about its mean).
fn location_shift_data(n: usize, sigma: f64, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let mut u = uniform(seed);
    let (mut t, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = g();
        t[i] = bernoulli_half(&mut u);
        y[i] = 2.0 * t[i] + 0.3 * z[i] + sigma * g();
    }
    table(&[("t", &t), ("y", &y), ("z", &z)])
}

/// The AIPW median treatment effect of a location shift, retargeted or not.
#[doc = "antecedent-measurement-group 2593 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn aipw_median_effect_nominal_95_coverage() {
    // Design: `sigma = 0.4`, `n = grid_n(1200)`; truth 2 (the location shift).
    let graph = dag(3, &[(2, 0), (2, 1), (0, 1)]);
    wald_coverage("aipw_median_effect_nominal_95_coverage", &[2.0], |rep| {
        let seed = 61_000 + rep;
        let data = location_shift_data(grid_n(1_200), 0.4, seed);
        Some(vec![run_effect(
            data,
            graph.clone(),
            median_query(false),
            Some(EstimatorId::Aipw),
            seed,
        )?])
    });
}

/// The modifier-conditional median effect on the same location-shift law.
#[doc = "antecedent-measurement-group 2594 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn conditional_median_effect_nominal_95_coverage() {
    // Design: `sigma = 0.5`, `n = grid_n(1200)`; the effect does not vary with the modifier
    // `z`, so the modifier-averaged median effect is 2.
    let graph = dag(3, &[(2, 0), (2, 1), (0, 1)]);
    wald_coverage("conditional_median_effect_nominal_95_coverage", &[2.0], |rep| {
        let seed = 62_000 + rep;
        let data = location_shift_data(grid_n(1_200), 0.5, seed);
        Some(vec![run_effect(data, graph.clone(), median_query(true), None, seed)?])
    });
}

/// A heavy-tailed outcome whose arms share the median 1 and differ in the mean: the median
/// effect is 0 while the mean effect is `exp(.5) - exp(.02)`, so a route that returned the mean
/// effect would miss.
#[doc = "antecedent-measurement-group 2595 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn conditional_median_effect_of_a_lognormal_outcome_nominal_95_coverage() {
    // Design: `y = exp((0.2 + 0.8 t) e)` with `e ~ N(0,1)`: each arm's median is `exp(0) = 1`.
    let graph = dag(3, &[(2, 0), (2, 1), (0, 1)]);
    wald_coverage(
        "conditional_median_effect_of_a_lognormal_outcome_nominal_95_coverage",
        &[0.0],
        |rep| {
            let seed = 63_000 + rep;
            let n = grid_n(1_600);
            let mut g = gaussian(seed);
            let mut u = uniform(seed);
            let (mut t, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            for i in 0..n {
                t[i] = bernoulli_half(&mut u);
                z[i] = g();
                y[i] = ((0.2 + 0.8 * t[i]) * g()).exp();
            }
            let data = table(&[("t", &t), ("y", &y), ("z", &z)]);
            Some(vec![run_effect(data, graph.clone(), median_query(true), None, seed)?])
        },
    );
}

/// The `cell.aipw` median of a requested joint cell.
#[doc = "antecedent-measurement-group 2596 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn cell_aipw_joint_median_nominal_95_coverage() {
    // Design: columns `t1, t2, y, z`; `z ~ N(0,1)`, independent fair coins `t1, t2`,
    // `y = 1.2 t1 + 0.8 t2 + 1.5 t1 t2 + 0.3 z + 0.8 e`. The cell `(t1, t2 = 1)` has the
    // symmetric law `N(0.8 + 2.7 t1, .)`, so its median is 0.8 at `t1 = 0` and 3.5 at `t1 = 1`.
    let graph = dag(4, &[(3, 0), (3, 1), (3, 2), (0, 2), (1, 2)]);
    wald_coverage("cell_aipw_joint_median_nominal_95_coverage", &[0.8, 3.5], |rep| {
        let seed = 64_000 + rep;
        let n = grid_n(1_600);
        let mut g = gaussian(seed);
        let mut u = uniform(seed);
        let (mut t1, mut t2, mut y, mut z) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            z[i] = g();
            t1[i] = bernoulli_half(&mut u);
            t2[i] = bernoulli_half(&mut u);
            y[i] = 1.2 * t1[i] + 0.8 * t2[i] + 1.5 * t1[i] * t2[i] + 0.3 * z[i] + 0.8 * g();
        }
        let data = table(&[("t1", &t1), ("t2", &t2), ("y", &y), ("z", &z)]);
        [0.0, 1.0]
            .into_iter()
            .map(|level| {
                let mut query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
                    outcome: v(2),
                    interventions: Arc::from([
                        Intervention::set(v(0), Value::f64(level)),
                        Intervention::set(v(1), Value::f64(1.0)),
                    ]),
                });
                query.outcome_functional = OutcomeFunctional::quantile(0.5);
                run_effect(
                    data.clone(),
                    graph.clone(),
                    CausalQuery::Response(query),
                    Some(EstimatorId::CellAipw),
                    seed,
                )
            })
            .collect()
    });
}

/// The mean path misses a variance-only shift and the exceedance functional recovers it.
#[doc = "antecedent-measurement-group 2597 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn exceedance_variance_shift_nominal_95_coverage() {
    // Design: columns `t, y`; `t ~ Bern(1/2)`, `y = (1 + 0.4 t) e`, so the mean effect is 0 and
    // the exceedance effect at the standard-normal 90% quantile `q` is
    // `P(Y1 > q) - P(Y0 > q)`, read from the pinned reference.
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/exceedance_variance/expected.json"
    ))
    .unwrap();
    let delta = pin["exceedance_delta"].as_f64().unwrap();
    let q90 = 1.281_551_565_544_600_4;
    let graph = dag(2, &[(0, 1)]);
    wald_coverage("exceedance_variance_shift_nominal_95_coverage", &[0.0, delta], |rep| {
        let seed = 65_000 + rep;
        let n = grid_n(3_000);
        let mut g = gaussian(seed);
        let mut u = uniform(seed);
        let (mut t, mut y) = (vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            t[i] = bernoulli_half(&mut u);
            y[i] = g() * (1.0 + 0.4 * t[i]);
        }
        let data = table(&[("t", &t), ("y", &y)]);
        let mean = AverageEffectQuery::binary_ate(v(0), v(1));
        let exceedance = mean.clone().with_outcome_functional(OutcomeFunctional::exceedance(q90));
        Some(vec![
            run_effect(
                data.clone(),
                graph.clone(),
                CausalQuery::AverageEffect(mean),
                Some(EstimatorId::Aipw),
                seed,
            )?,
            run_effect(
                data,
                graph.clone(),
                CausalQuery::AverageEffect(exceedance),
                Some(EstimatorId::Aipw),
                seed,
            )?,
        ])
    });
}

/// Standard-normal CDF by Abramowitz-Stegun 7.1.26 (absolute error below `1.5e-7`).
fn normal_cdf(x: f64) -> f64 {
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf = 1.0 - poly * (-z * z).exp();
    if x >= 0.0 { 0.5 * (1.0 + erf) } else { 0.5 * (1.0 - erf) }
}

/// The per-arm exceedance CDF of an exceedance grid, scored entry by entry.
#[doc = "antecedent-measurement-group 2598 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn exceedance_grid_cdf_nominal_95_coverage() {
    // Design: columns `t, y, z`; `z ~ N(0,1)`, `t ~ Bern(sigma(-0.3 + 0.9 z))`,
    // `y = (1 + z) t + 0.4 z + 0.35 e`. Then `Y(0) = 0.4 z + 0.35 e ~ N(0, 0.16 + 0.1225)` and
    // `Y(1) = 1 + 1.4 z + 0.35 e ~ N(1, 1.96 + 0.1225)`, so `F_a(c)` is the normal CDF. Entries
    // are `(arm 0, c), (arm 1, c)` per threshold, scored against `cdf ± 1.96 se` with `se` from
    // the joint influence-function covariance of the same entries.
    const THRESHOLDS: [f64; 3] = [0.0, 0.5, 1.0];
    let graph = dag(3, &[(2, 0), (2, 1), (0, 1)]);
    let (sd0, sd1) = ((0.16_f64 + 0.1225).sqrt(), (1.96_f64 + 0.1225).sqrt());
    let truths: Vec<f64> = THRESHOLDS
        .iter()
        .flat_map(|c| [normal_cdf(c / sd0), normal_cdf((c - 1.0) / sd1)])
        .collect();
    let test = "exceedance_grid_cdf_nominal_95_coverage";
    let mut tally = CoverageTally::new(format!("{test}::l95_gate"), 0.95);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 66_000 + rep;
        let n = grid_n(1_200);
        let mut g = gaussian(seed);
        let mut u = uniform(seed);
        let (mut t, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            z[i] = g();
            t[i] = bernoulli(&mut u, sigmoid(-0.3 + 0.9 * z[i]));
            y[i] = (1.0 + z[i]) * t[i] + 0.4 * z[i] + 0.35 * g();
        }
        let query = AverageEffectQuery::binary_ate(v(0), v(1))
            .with_outcome_functional(OutcomeFunctional::exceedance_grid(THRESHOLDS));
        run_effect(
            table(&[("t", &t), ("y", &y), ("z", &z)]),
            graph.clone(),
            CausalQuery::AverageEffect(query),
            Some(EstimatorId::Aipw),
            seed,
        )
    });
    for result in &runs {
        let published = result.as_ref().and_then(|result| {
            let joint = &result.estimate().as_effect()?.joint;
            Some((joint.exceedance_cdf.clone()?, joint.covariance.clone()?))
        });
        let Some((cdf, covariance)) = published else {
            tally.skip();
            continue;
        };
        for (i, truth) in truths.iter().enumerate() {
            tally.record(normal_interval(cdf[i], Some(covariance.se(i)), Z95), *truth);
        }
    }
    tally.assert();
}

/// `cell.aipw` on a joint cell of three binary interventions.
#[doc = "antecedent-measurement-group 2599 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn cell_aipw_three_interventions_nominal_95_coverage() {
    // Design: columns `a, b, c, y, z`; independent fair coins, `z ~ N(0,1)`,
    // `y = 0.9 a b c + 0.2 z + 0.25 e`; `E[Y | do(a = b = c = 1)] = 0.9`.
    let graph = dag(5, &[(4, 0), (4, 1), (4, 2), (4, 3), (0, 3), (1, 3), (2, 3)]);
    let query =
        CausalQuery::Response(ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: v(3),
            interventions: Arc::from([
                Intervention::set(v(0), Value::f64(1.0)),
                Intervention::set(v(1), Value::f64(1.0)),
                Intervention::set(v(2), Value::f64(1.0)),
            ]),
        }));
    wald_coverage("cell_aipw_three_interventions_nominal_95_coverage", &[0.9], |rep| {
        let seed = 67_000 + rep;
        let n = grid_n(1_600);
        let mut g = gaussian(seed);
        let mut u = uniform(seed);
        let cols = (0..5).map(|_| vec![0.0; n]).collect::<Vec<_>>();
        let [mut a, mut b, mut c, mut y, mut z] = <[Vec<f64>; 5]>::try_from(cols).unwrap();
        for i in 0..n {
            z[i] = g();
            a[i] = bernoulli_half(&mut u);
            b[i] = bernoulli_half(&mut u);
            c[i] = bernoulli_half(&mut u);
            y[i] = 0.9 * a[i] * b[i] * c[i] + 0.2 * z[i] + 0.25 * g();
        }
        let data = table(&[("a", &a), ("b", &b), ("c", &c), ("y", &y), ("z", &z)]);
        Some(vec![run_effect(
            data,
            graph.clone(),
            query.clone(),
            Some(EstimatorId::CellAipw),
            seed,
        )?])
    });
}

/// `cell.aipw` on the cells of a pure two-way interaction.
#[doc = "antecedent-measurement-group 2600 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn cell_aipw_interaction_design_nominal_95_coverage() {
    // Design: columns `a, d, y, z`; fair coins `a, d`, `z ~ N(0,1)`,
    // `y = 1.5 a d + 0.25 z + 0.3 e`: the cell `(1, 1)` has mean 1.5 and `(0, 0)` has mean 0.
    let graph = dag(4, &[(3, 0), (3, 1), (3, 2), (0, 2), (1, 2)]);
    let cell = |a: f64, d: f64| {
        CausalQuery::Response(ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: v(2),
            interventions: Arc::from([
                Intervention::set(v(0), Value::f64(a)),
                Intervention::set(v(1), Value::f64(d)),
            ]),
        }))
    };
    wald_coverage("cell_aipw_interaction_design_nominal_95_coverage", &[1.5, 0.0], |rep| {
        let seed = 68_000 + rep;
        let n = grid_n(2_000);
        let mut g = gaussian(seed);
        let mut u = uniform(seed);
        let (mut a, mut d, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            z[i] = g();
            a[i] = bernoulli_half(&mut u);
            d[i] = bernoulli_half(&mut u);
            y[i] = 1.5 * a[i] * d[i] + 0.25 * z[i] + 0.3 * g();
        }
        let data = table(&[("a", &a), ("d", &d), ("y", &y), ("z", &z)]);
        Some(vec![
            run_effect(
                data.clone(),
                graph.clone(),
                cell(1.0, 1.0),
                Some(EstimatorId::CellAipw),
                seed,
            )?,
            run_effect(data, graph.clone(), cell(0.0, 0.0), Some(EstimatorId::CellAipw), seed)?,
        ])
    });
}

/// The staged PAG intervention level is a single-arm mean, not the effect contrast.
#[doc = "antecedent-measurement-group 2601 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn pag_adjustment_response_means_nominal_95_coverage() {
    // Design: columns `t, y, z, r`; `r, z ~ N(0,1)`, `t ~ Bern(sigma(-0.2 + 0.8 r + 0.9 z))`,
    // `y = 0.3 + 0.6 t + 0.4 z + 0.15 e`. `r -> t` witnesses the visibility of `t -> y` and `z`
    // is the backdoor, so `E[Y | do(t = 0)] = 0.3` and `E[Y | do(t = 1)] = 0.9` (not the 0.6
    // contrast).
    let mut pag = Pag::with_variables(4);
    for (from, to) in [(3, 0), (2, 0), (2, 1), (0, 1)] {
        pag.insert_directed(d(from), d(to)).unwrap();
    }
    let level = |level: f64| {
        CausalQuery::Response(ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: v(1),
            interventions: Arc::from([Intervention::set(v(0), Value::f64(level))]),
        }))
    };
    wald_coverage("pag_adjustment_response_means_nominal_95_coverage", &[0.3, 0.9], |rep| {
        let seed = 69_000 + rep;
        let n = grid_n(2_000);
        let mut g = gaussian(seed);
        let mut u = uniform(seed);
        let (mut r, mut z, mut t, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            r[i] = g();
            z[i] = g();
            t[i] = bernoulli(&mut u, sigmoid(-0.2 + 0.8 * r[i] + 0.9 * z[i]));
            y[i] = 0.3 + 0.6 * t[i] + 0.4 * z[i] + 0.15 * g();
        }
        let data = table(&[("t", &t), ("y", &y), ("z", &z), ("r", &r)]);
        Some(vec![
            run_effect(data.clone(), pag.clone(), level(0.0), None, seed)?,
            run_effect(data, pag.clone(), level(1.0), None, seed)?,
        ])
    });
}

/// The conditional median effect on a PAG whose class has two completions.
#[doc = "antecedent-measurement-group 2602 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn pag_two_atom_conditional_median_effect_nominal_95_coverage() {
    // Design: columns `t, y, z, r`; `r, z ~ N(0,1)`, `t ~ Bern(sigma(0.5 r + 0.4 z))`,
    // `y = 1.6 t + 0.4 z + 0.5 e`; the effect does not vary with the modifier, so the
    // conditional median effect is 1.6.
    let mut pag = Pag::with_variables(4);
    for (from, to) in [(3, 0), (2, 1), (0, 1)] {
        pag.insert_directed(d(from), d(to)).unwrap();
    }
    pag.insert_circle_arrow(d(2), d(0)).unwrap();
    wald_coverage("pag_two_atom_conditional_median_effect_nominal_95_coverage", &[1.6], |rep| {
        let seed = 70_000 + rep;
        let n = grid_n(2_000);
        let mut g = gaussian(seed);
        let mut u = uniform(seed);
        let (mut r, mut z, mut t, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            r[i] = g();
            z[i] = g();
            t[i] = bernoulli(&mut u, sigmoid(0.5 * r[i] + 0.4 * z[i]));
            y[i] = 1.6 * t[i] + 0.4 * z[i] + 0.5 * g();
        }
        let data = table(&[("t", &t), ("y", &y), ("z", &z), ("r", &r)]);
        Some(vec![run_effect(data, pag.clone(), median_query(true), None, seed)?])
    });
}

/// `cell.aipw` of a joint cell under a co-determined tier whose same-tier treatments share a
/// latent cause.
#[doc = "antecedent-measurement-group 2603 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn tiered_cell_aipw_joint_cell_nominal_95_coverage() {
    // Design: columns `z, t1, t2, y`; `z, w ~ N(0,1)` with `w` unobserved,
    // `t1 ~ Bern(sigma(-0.2 + 0.9 z + 0.7 w))`, `t2 ~ Bern(sigma(-0.1 + 0.8 z + 0.65 w))`,
    // `y = 1.2 t1 + 0.8 t2 + 1.5 t1 t2 + 0.55 z + 0.3 e`. The latent confounds only the two
    // treatments, so `E[Y | do(t1 = 1, t2 = 1)] = 1.2 + 0.8 + 1.5 + 0.55 E[z] = 3.5`.
    let query =
        CausalQuery::Response(ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: v(3),
            interventions: Arc::from([
                Intervention::set(v(1), Value::f64(1.0)),
                Intervention::set(v(2), Value::f64(1.0)),
            ]),
        }));
    wald_coverage("tiered_cell_aipw_joint_cell_nominal_95_coverage", &[3.5], |rep| {
        let seed = 71_000 + rep;
        let n = grid_n(2_000);
        let mut g = gaussian(seed);
        let mut u = uniform(seed);
        let (mut z, mut t1, mut t2, mut y) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            z[i] = g();
            let latent = g();
            t1[i] = bernoulli(&mut u, sigmoid(-0.2 + 0.9 * z[i] + 0.7 * latent));
            t2[i] = bernoulli(&mut u, sigmoid(-0.1 + 0.8 * z[i] + 0.65 * latent));
            y[i] = 1.2 * t1[i] + 0.8 * t2[i] + 1.5 * t1[i] * t2[i] + 0.55 * z[i] + 0.3 * g();
        }
        let data = table(&[("z", &z), ("t1", &t1), ("t2", &t2), ("y", &y)]);
        let background = TieredBackground::from_named(
            data.schema(),
            &[vec!["z"], vec!["t1", "t2"], vec!["y"]],
            WithinTier::CoDetermined,
        )
        .ok()?;
        let study = Study::tabular(data)
            .tiered_background(background)
            .ok()?
            .query(query.clone())
            .estimator(EstimatorId::CellAipw)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .ok()?;
        Some(vec![study.run(&ExecutionContext::for_tests(seed)).ok()?])
    });
}

// ======================================================================
// Batch family contrast: type-I error under a true null
// ======================================================================

/// Whether the batch family rejects any member at the nominal 5% level (some member's
/// Benjamini-Hochberg or Benjamini-Yekutieli adjusted p-value is at most 0.05), and whether
/// every member's published cell level sits well away from zero (`|level| > 1` and
/// `|level| / se > 8`), the precondition that makes the null contrast test non-trivial: a
/// test of the levels themselves would reject. `None` when the family is refused or publishes
/// no adjusted p-values.
fn family_outcome(results: &[StudyResult]) -> Option<(bool, bool)> {
    let (mut rejected, mut levels_away) = (false, true);
    for result in results {
        let effect = result.estimate().as_effect()?;
        let (bh, by) = effect.family.adjusted_p_values?;
        if !bh.is_finite() || !by.is_finite() {
            return None;
        }
        rejected |= bh <= 0.05 || by <= 0.05;
        levels_away &= effect.ate.abs() > 1.0 && effect.ate.abs() / effect.se_analytic() > 8.0;
    }
    Some((rejected, levels_away))
}

/// Two binary treatments `a, d` and an outcome `y` that depends on neither: `z ~ N(0,1)`,
/// `a ~ Bern(sigma(-0.2 + 0.8 z))`, `d ~ Bern(sigma(-0.1 + 0.7 z))`, `y = 2 + 0.4 z + 0.3 e`.
/// Every cell mean is `E[Y | do(a, d)] = 2`, so the cell-minus-control and the interaction
/// contrasts of every member are exactly 0. Columns `a, d, y, z`.
fn zero_effect_pair_data(n: usize, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let mut u = uniform(seed);
    let (mut a, mut dd, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = g();
        a[i] = bernoulli(&mut u, sigmoid(-0.2 + 0.8 * z[i]));
        dd[i] = bernoulli(&mut u, sigmoid(-0.1 + 0.7 * z[i]));
        y[i] = 2.0 + 0.4 * z[i] + 0.3 * g();
    }
    table(&[("a", &a), ("d", &dd), ("y", &y), ("z", &z)])
}

/// Three binary co-determined treatments `t1, t2, t3` in one tier and an outcome that depends
/// on none of them: `z ~ N(0,1)`, `t_k ~ Bern(sigma(c_k + b_k z))` for
/// `(c, b) = (-0.2, 0.8), (-0.1, 0.7), (-0.15, 0.75)`, `y = 2 + 0.4 z + 0.3 e`. Columns
/// `z, t1, t2, t3, y`; every pair cell mean is 2, so every member contrast is 0.
fn zero_effect_three_pair_data(n: usize, seed: u64) -> TabularData {
    const LAW: [(f64, f64); 3] = [(-0.2, 0.8), (-0.1, 0.7), (-0.15, 0.75)];
    let mut g = gaussian(seed);
    let mut u = uniform(seed);
    let mut z = vec![0.0; n];
    let mut t = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut y = vec![0.0; n];
    for i in 0..n {
        z[i] = g();
        for (k, (c, b)) in LAW.into_iter().enumerate() {
            t[k][i] = bernoulli(&mut u, sigmoid(c + b * z[i]));
        }
        y[i] = 2.0 + 0.4 * z[i] + 0.3 * g();
    }
    table(&[("z", &z), ("t1", &t[0]), ("t2", &t[1]), ("t3", &t[2]), ("y", &y)])
}

fn joint_pair(
    outcome: u32,
    first: u32,
    second: u32,
    first_level: f64,
    second_level: f64,
) -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: v(outcome),
        interventions: Arc::from([
            Intervention::set(v(first), Value::f64(first_level)),
            Intervention::set(v(second), Value::f64(second_level)),
        ]),
    })
}

/// The batch family's adjusted p-values reject a true null no more often than the nominal 5%.
///
/// Design: three families, each on data whose outcome is independent of every treatment, so
/// the contrast of every member (cell minus the all-zero control, or the 2x2 interaction) is
/// exactly 0 and the family is under its global null: the two-treatment pair
/// `{(a, d) = (1, 1), (1, 0)}` with the default cell-minus-control contrast, the same pair
/// with the interaction contrast, and the three co-determined pairs `{t1t2, t1t3, t2t3}` of
/// one tier. Under a global null every Benjamini-Hochberg or Benjamini-Yekutieli rejection
/// is a false discovery, and the false discovery rate equals the family-wise rate
/// `P(any adjusted p <= 0.05)`; BY holds this at most 0.05 under any dependence and BH under
/// positive dependence (the members share one control or one interaction score, so their
/// Wald statistics are non-negatively correlated). The nominal level is therefore the target:
/// a replicate succeeds when no member is rejected, and the success rate must be at least
/// 0.95 (a floor only: BY is conservative, so over-success never fails). The p-values are
/// the family's own two-sided normal Wald p-values from the shared-row influence covariance.
/// A replicate that is refused or publishes no p-values is a skip and a miss.
#[doc = "antecedent-measurement-group 2622 grid"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn batch_family_contrast_type_i_error_under_null() {
    const TEST: &str = "batch_family_contrast_type_i_error_under_null";
    let pair_graph = dag(4, &[(3, 0), (3, 1), (3, 2), (0, 2), (1, 2)]);
    let pair_queries = [joint_pair(2, 0, 1, 1.0, 1.0), joint_pair(2, 0, 1, 1.0, 0.0)];
    let pair = |data: &TabularData,
                contrast: Option<CellFamilyContrast>,
                ctx: &ExecutionContext|
     -> Option<(bool, bool)> {
        let mut batch = BatchStudy::new(data.clone(), pair_graph.clone())
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0);
        if contrast.is_some() {
            batch = batch.family_contrast(contrast);
        }
        let results = batch.prepare_cells(&pair_queries, ctx).ok()?.estimate(data, ctx).ok()?;
        family_outcome(&results)
    };
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 90_000 + rep;
        let ctx = ExecutionContext::for_tests(seed);
        let data = zero_effect_pair_data(grid_n(1_200), seed);
        let default_contrast = pair(&data, None, &ctx);
        let interaction = pair(&data, Some(CellFamilyContrast::Interaction), &ctx);
        let tiered = (|| {
            let data = zero_effect_three_pair_data(grid_n(1_200), seed);
            let background = TieredBackground::from_named(
                data.schema(),
                &[vec!["z"], vec!["t1", "t2", "t3"], vec!["y"]],
                WithinTier::CoDetermined,
            )
            .ok()?;
            let queries = [
                joint_pair(4, 1, 2, 1.0, 1.0),
                joint_pair(4, 1, 3, 1.0, 1.0),
                joint_pair(4, 2, 3, 1.0, 1.0),
            ];
            let results = BatchStudy::tiered(data.clone(), background)
                .refute(RefuteSuite::None)
                .bootstrap_replicates(0)
                .prepare_cells(&queries, &ctx)
                .ok()?
                .estimate(&data, &ctx)
                .ok()?;
            family_outcome(&results)
        })();
        [default_contrast, interaction, tiered]
    });
    for (k, label) in
        ["cell_minus_control", "interaction", "codetermined_three_pairs"].into_iter().enumerate()
    {
        let mut tally = CoverageTally::new(format!("{TEST}::{label}"), 0.95);
        for run in &runs {
            match run[k] {
                // Not rejected: scored as the covered 0.5 in the unit interval.
                Some((rejected, _)) => {
                    tally.record(Some((0.0, 1.0)), if rejected { 2.0 } else { 0.5 });
                }
                None => tally.skip(),
            }
        }
        tally.assert_at_least();
    }
    // The precondition of the null test: every member's cell level is far from zero, so a test of
    // the levels themselves would reject. Each cell mean is 2, and the standard error of a cell
    // mean is `sqrt(V / n)` with influence variance `V = Var(2 + 0.4 z) + 0.09 E[1 / pi(z)]`,
    // `pi` the cell propensity: `E[1 / pi] ~ 7` for these logistic propensities, so `V ~ 0.8` and
    // `se ~ 0.04` at the smallest grid size (`n = 600`). Then `|level| / se ~ 50` against 8 and
    // `|level| > 1` is a 25 standard error margin; the floor is 0.99.
    let mut away = CoverageTally::new(format!("{TEST}::levels_away_from_zero"), 0.99);
    for run in &runs {
        if run.iter().any(Option::is_none) {
            away.skip();
            continue;
        }
        let all_away = run.iter().flatten().all(|(_, levels_away)| *levels_away);
        away.record(Some((0.0, 1.0)), if all_away { 0.5 } else { 2.0 });
    }
    away.assert_at_least();
}

// ======================================================================
// Unknown within-tier order: scenario effects straddle zero
// ======================================================================

/// An unknown within-tier order publishes scenario effects of both signs.
///
/// Design: columns `era, t, m, y`; `era ~ N(0,1)`, `t ~ Bern(sigma(era))`,
/// `m = t + 0.2 era + 0.2 e1`, `y = -t + 2 m + 0.2 era + 0.3 e2`, with `t` and `m` in one tier
/// of unknown order. If `t` precedes `m` the effect of `t` on `y` is `-1 + 2 = +1`; if `m`
/// precedes `t` the effect adjusting for `m` is the direct `-1`. The scenario effects are
/// those two, so a replicate succeeds when one is negative and the other positive. A miss needs
/// an estimation error of 1, the full magnitude of a scenario: the design standard errors are
/// `sd / sqrt(n Var_resid(t))` with `Var(t | era) = E[sigma(1 - sigma)] ~ 0.2`, giving about
/// `0.5 / sqrt(0.2 n) = 0.025` for the total effect (residual sd of `y` given `t, era` is
/// `sqrt(0.16 + 0.09) = 0.5`) and about `0.3 / sqrt(0.033 n) = 0.037` for the direct effect
/// (`Var(t | m, era) <= 0.04 * 0.2 / 0.24`), so the sign claim holds with more than 25 design
/// standard errors to spare. The target is the 0.95 floor, a one-sided at-least rate; a
/// replicate that is refused or publishes no scenarios is a skip and a miss.
#[doc = "antecedent-measurement-group 2623 grid"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn unknown_tier_scenarios_straddle_zero_rate() {
    let query = AverageEffectQuery::binary_ate(v(1), v(3));
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 91_000 + rep;
        let n = grid_n(2_000);
        let mut g = gaussian(seed);
        let mut u = uniform(seed);
        let (mut era, mut t, mut m, mut y) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            era[i] = g();
            t[i] = bernoulli(&mut u, sigmoid(era[i]));
            m[i] = t[i] + 0.2 * era[i] + 0.2 * g();
            y[i] = -t[i] + 2.0 * m[i] + 0.2 * era[i] + 0.3 * g();
        }
        let data = table(&[("era", &era), ("t", &t), ("m", &m), ("y", &y)]);
        let background = TieredBackground::from_named(
            data.schema(),
            &[vec!["era"], vec!["t", "m"], vec!["y"]],
            WithinTier::Unknown,
        )
        .ok()?;
        let result = Study::tabular(data)
            .tiered_background(background)
            .ok()?
            .query(query.clone())
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .ok()?
            .run(&ExecutionContext::for_tests(seed))
            .ok()?;
        let effects = result.estimate().as_effect()?.scenarios.effects.as_ref()?.to_vec();
        Some(effects.iter().any(|e| *e < 0.0) && effects.iter().any(|e| *e > 0.0))
    });
    let mut tally = CoverageTally::new("unknown_tier_scenarios_straddle_zero_rate", 0.95);
    for run in &runs {
        match run {
            Some(straddles) => tally.record(Some((0.0, 1.0)), if *straddles { 0.5 } else { 2.0 }),
            None => tally.skip(),
        }
    }
    tally.assert_at_least();
}

// ======================================================================
// Counterfactual unit effects of heterogeneity-capable mechanisms
// ======================================================================

/// `do(treatment = 1)` against `do(treatment = 0)` on `outcome` as a counterfactual query.
fn unit_effect_query(treatment: u32, outcome: u32) -> CausalQuery {
    CausalQuery::Counterfactual(
        CounterfactualQuery::new(
            v(outcome),
            Arc::from([Intervention::set(v(treatment), Value::f64(1.0))]),
        )
        .with_control_level(0.0),
    )
}

/// A fitted counterfactual's per-unit effects under the explicit graph, `None` on a refusal.
fn unit_effects(
    data: TabularData,
    graph: Dag,
    query: CausalQuery,
    inference: InferenceMode,
    seed: u64,
) -> Option<Vec<f64>> {
    let result = Study::tabular(data)
        .graph(graph)
        .query(query)
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .ok()?
        .run(&ExecutionContext::for_tests(seed))
        .ok()?;
    Some(result.counterfactual()?.unit_effects.to_vec())
}

/// Subgroup mean unit effects of the interaction outcome track their structural values.
///
/// Design: columns `z, a, b, y`; `z = sin(2 pi u)` (variance 1/2), `a ~ Bern(sigma(1.5 z))`,
/// `b ~ Bern(1/2)`, `y = 0.8 a + 0.5 b + 0.6 a b + z + e`, `e ~ N(0, 0.02)` (the mean square of
/// the fixture's `0.2 sin(0.29 i)` jitter). A unit's two-world contrast is `0.8 + 0.6 b`
/// exactly (the disturbance cancels), so the subgroup mean effect of `b = 0` is 0.8 and of
/// `b = 1` is 1.4. The fitted contrast's subgroup mean is the coefficient `b_a + b_ab b` of an
/// outcome regression that contains `1, z, a, b, a b` (plus products with `z`, whose
/// contribution `b_za * mean(z | b)` is a product of two small terms), so its standard error is
/// `sigma sqrt(vif (1 / N_1b + 1 / N_0b))` with `N_ab` the realized cell counts and
/// `vif = 1 / (1 - corr(a, z)^2)`, `corr(a, z) = E[z sigma(1.5 z)] / (0.5 * 0.707) = 0.46`, so
/// `vif = 1.26`, declared 1.3. A replicate is accurate when both subgroup means are within
/// three of those standard errors of their structural values. Both inference modes are
/// scored: the Frequentist point and the Bayesian posterior mean (64 draws, prior scale 1000).
#[doc = "antecedent-measurement-group 2624 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_interaction_subgroup_unit_effects_point_accuracy() {
    const NOISE_SD: f64 = 0.141_421_356_237_309_5;
    const VIF: f64 = 1.3;
    let graph = dag(4, &[(0, 1), (0, 3), (1, 3), (2, 3)]);
    let modes = [
        ("frequentist", InferenceMode::Frequentist),
        (
            "bayesian",
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64).prior_scale(1_000.0)),
        ),
    ];
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 92_000 + rep;
        let n = grid_n(800);
        let mut g = gaussian(seed);
        let mut u = uniform(seed);
        let (mut z, mut a, mut b, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            z[i] = (std::f64::consts::TAU * u()).sin();
            a[i] = bernoulli(&mut u, sigmoid(1.5 * z[i]));
            b[i] = bernoulli(&mut u, 0.5);
            y[i] = 0.8 * a[i] + 0.5 * b[i] + 0.6 * a[i] * b[i] + z[i] + NOISE_SD * g();
        }
        let mut counts = [[0.0_f64; 2]; 2];
        for i in 0..n {
            counts[b[i] as usize][a[i] as usize] += 1.0;
        }
        let data = table(&[("z", &z), ("a", &a), ("b", &b), ("y", &y)]);
        modes
            .iter()
            .map(|(_, mode)| {
                let effects = unit_effects(
                    data.clone(),
                    graph.clone(),
                    unit_effect_query(1, 3),
                    mode.clone(),
                    seed,
                )?;
                let mut sums = [(0.0_f64, 0.0_f64); 2];
                for (effect, group) in effects.iter().zip(&b) {
                    let cell = &mut sums[*group as usize];
                    cell.0 += effect;
                    cell.1 += 1.0;
                }
                (sums.iter().all(|cell| cell.1 > 0.0)).then(|| {
                    (0..2).all(|group| {
                        let truth = 0.8 + 0.6 * group as f64;
                        let se = NOISE_SD
                            * (VIF
                                * (1.0 / counts[group][1].max(1.0)
                                    + 1.0 / counts[group][0].max(1.0)))
                            .sqrt();
                        (sums[group].0 / sums[group].1 - truth).abs() <= 3.0 * se
                    })
                })
            })
            .collect::<Vec<Option<bool>>>()
    });
    for (k, (label, _)) in modes.iter().enumerate() {
        let mut tally = CoverageTally::new(
            format!("counterfactual_interaction_subgroup_unit_effects_point_accuracy::{label}"),
            0.95,
        );
        for run in &runs {
            match run[k] {
                // An accurate replicate is scored as the covered 0.5 in the unit interval.
                Some(accurate) => tally.record(Some((0.0, 1.0)), if accurate { 0.5 } else { 2.0 }),
                None => tally.skip(),
            }
        }
        tally.assert_at_least();
    }
}

/// Unit effects of an exponential modifier rise with the modifier and have the right level at
/// the modifier's centre.
///
/// Design: columns `z, a, y`; `z = 1.2 sin(2 pi u)`, `a ~ Bern(sigma(0.5 z))`,
/// `y = a exp(z) + z + e`, `e ~ N(0, 0.045)` (the mean square of the fixture's
/// `0.3 sin(0.29 i)` jitter, `sd = 0.212`). A unit's contrast is `exp(z)`, with
/// `sd(exp z) = sqrt(I_0(2.4) - I_0(1.2)^2) = 1.05` over the arcsine law of `z`.
/// Rise: a fitted contrast `exp(z) + delta` with `delta` roughly uncorrelated with the truth
/// has Pearson correlation `1 / sqrt(1 + (sd(delta) / 1.05)^2)` with it, and the rank
/// correlation of a monotone truth tracks that value, so 0.95 needs only `sd(delta) <= 0.33 *
/// 1.05 = 0.35`, far above the spline fit's error at `n >= 1000`; a replicate rises when the
/// Spearman correlation of its unit effects with `z` is above 0.95. Level: the mean unit effect
/// over the units with `|z| < 0.1` is scored against the mean of `exp(z)` over those same
/// units, within three standard errors of the window benchmark, the difference of mean outcomes
/// between the two arms inside the window (the contrast's local-average estimator, with error
/// `sigma sqrt(1 / N_1 + 1 / N_0)`, which the pooled spline fit does not exceed), `N_a` the
/// realized window counts per arm; the within-window trend of `z` is the same on both arms
/// to first order and cancels in the contrast. Each claim has the floor 0.95. A replicate that
/// is refused or has an empty arm in the window is a skip and a miss.
#[doc = "antecedent-measurement-group 2625 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_exp_modifier_unit_effects_rise_and_centre_point_accuracy() {
    const NOISE_SD: f64 = 0.212_132_034_355_964_26;
    let graph = dag(3, &[(0, 1), (0, 2), (1, 2)]);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 93_000 + rep;
        let n = grid_n(2_000);
        let mut g = gaussian(seed);
        let mut u = uniform(seed);
        let (mut z, mut a, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            z[i] = 1.2 * (std::f64::consts::TAU * u()).sin();
            a[i] = bernoulli(&mut u, sigmoid(0.5 * z[i]));
            y[i] = a[i] * z[i].exp() + z[i] + NOISE_SD * g();
        }
        let data = table(&[("z", &z), ("a", &a), ("y", &y)]);
        let effects = unit_effects(
            data,
            graph.clone(),
            unit_effect_query(1, 2),
            InferenceMode::Frequentist,
            seed,
        )?;
        let rank = |values: &[f64]| {
            let mut order: Vec<usize> = (0..values.len()).collect();
            order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
            let mut ranks = vec![0.0; values.len()];
            for (r, i) in order.into_iter().enumerate() {
                ranks[i] = r as f64;
            }
            ranks
        };
        let (rz, re) = (rank(&z), rank(&effects));
        let mid = (n as f64 - 1.0) / 2.0;
        let cov: f64 = rz.iter().zip(&re).map(|(x, y)| (x - mid) * (y - mid)).sum();
        let var: f64 = rz.iter().map(|x| (x - mid).powi(2)).sum();
        let rises = cov / var > 0.95;
        let (mut est, mut truth, mut count) = (0.0, 0.0, 0.0);
        let mut arm = [0.0_f64; 2];
        for i in 0..n {
            if z[i].abs() < 0.1 {
                est += effects[i];
                truth += z[i].exp();
                count += 1.0;
                arm[a[i] as usize] += 1.0;
            }
        }
        (arm[0] > 0.0 && arm[1] > 0.0)
            .then(|| {
                let se = NOISE_SD * (1.0 / arm[0] + 1.0 / arm[1]).sqrt();
                ((est - truth) / count).abs() <= 3.0 * se
            })
            .map(|centred| (rises, centred))
    });
    for (k, label) in ["rises_with_the_modifier", "level_at_the_centre"].into_iter().enumerate() {
        let mut tally = CoverageTally::new(
            format!("counterfactual_exp_modifier_unit_effects_point_accuracy::{label}"),
            0.95,
        );
        for run in &runs {
            match run {
                Some((rises, centred)) => {
                    let ok = if k == 0 { *rises } else { *centred };
                    tally.record(Some((0.0, 1.0)), if ok { 0.5 } else { 2.0 });
                }
                None => tally.skip(),
            }
        }
        tally.assert_at_least();
    }
}

// ======================================================================
// Tiered certified adjustment set on a 200-variable background
// ======================================================================

/// `LinearAdjustmentAte` under a tier-certified adjustment set covers the structural effect.
///
/// Design: 200 variables `v0..v199` in 20 tiers of ten (co-determined within a tier), `n` rows.
/// Twenty latent normals `l_0..l_19` load `0.3` on the ten variables of their block,
/// `v_i = 0.3 l_{floor(i / 10)} + e_i` with `e_i ~ N(0, 1)`; the treatment `v50` also takes
/// `0.4 v0`; the outcome `v199 = 1.8 v50 + 0.4 v0 + 0.2 v51 + e`. The tier closure of
/// `(v50, v199)` is a valid adjustment set (it m-separates them in the backdoor graph), so the
/// coefficient of `v50` in the adjusted regression is unbiased for `E[Y | do(v50 = 1)] -
/// E[Y | do(v50 = 0)] = 1.8`, and the nominal 95% interval is `ate +- 1.96 se_analytic`, the
/// published analytic interval of the least-squares coefficient.
#[doc = "antecedent-measurement-group 2626 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn tiered_certified_set_linear_adjustment_nominal_95_coverage() {
    const NODES: usize = 200;
    wald_coverage("tiered_certified_set_linear_adjustment_nominal_95_coverage", &[1.8], |rep| {
        let seed = 94_000 + rep;
        let n = grid_n(800);
        let mut g = gaussian(seed);
        let latent: Vec<Vec<f64>> = (0..20).map(|_| (0..n).map(|_| g()).collect()).collect();
        let names: Vec<String> = (0..NODES).map(|i| format!("v{i}")).collect();
        let mut columns: Vec<Vec<f64>> = Vec::with_capacity(NODES);
        for i in 0..NODES {
            let mut col: Vec<f64> = (0..n).map(|r| 0.3 * latent[i / 10][r] + g()).collect();
            if i == 50 {
                for (r, value) in col.iter_mut().enumerate() {
                    *value += 0.4 * columns[0][r];
                }
            }
            if i == 199 {
                for (r, value) in col.iter_mut().enumerate() {
                    *value =
                        1.8 * columns[50][r] + 0.4 * columns[0][r] + 0.2 * columns[51][r] + g();
                }
            }
            columns.push(col);
        }
        let named: Vec<(&str, &[f64])> =
            names.iter().map(String::as_str).zip(columns.iter().map(Vec::as_slice)).collect();
        let data = table(&named);
        let tiers: Vec<Vec<&str>> =
            names.chunks(10).map(|chunk| chunk.iter().map(String::as_str).collect()).collect();
        let background =
            TieredBackground::from_named(data.schema(), &tiers, WithinTier::CoDetermined).ok()?;
        let schema = data.schema().clone();
        let query =
            AverageEffectQuery::binary_ate(schema.id_of("v50").ok()?, schema.id_of("v199").ok()?);
        let study = Study::tabular(data)
            .tiered_background(background)
            .ok()?
            .query(query)
            .estimator(EstimatorId::LinearAdjustmentAte)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .ok()?;
        Some(vec![study.run(&ExecutionContext::for_tests(seed)).ok()?])
    });
}
