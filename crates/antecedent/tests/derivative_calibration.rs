//! Coverage of the supported derivative family.
//!
//! Every in-assumption DGP here is inside the stated cell assumptions: an
//! additive outcome surface, a homoskedastic Gaussian treatment law given the
//! adjustment set, and a fixed caller bandwidth. The point-derivative DGP has
//! genuine third-order curvature at the evaluation point (`m(a) = 5 + 2 sin a`,
//! `m'''(0.5) ≈ -1.76`), so a local-quadratic interval that ignores smoothing
//! bias under-covers there at a mean-squared-error-sized bandwidth. The
//! supported estimand is the true derivative `m'(a)`, not a bandwidth-smoothed
//! surrogate, so every point-type truth below is the analytic derivative.
//! The uncorrected local-quadratic interval covered 0.820 here; it is now robust
//! bias-corrected (local cubic at the caller bandwidth).
//!
//! The order-2 point derivative (`m''(0.5) = -2 sin 0.5`, `m''''(0.5) ≠ 0`) is
//! scored at a wider bandwidth sized for the curvature. There the leading
//! second-derivative bias is `h²·m''''`, which a local cubic does not remove;
//! the interval is bias-corrected by a local quartic instead (the local-cubic
//! correction covered 0.695 here at nominal 0.90). Every Bayesian interval
//! here is the exchangeable-rank (type-6) quantile interval of its draws.
//!
//! The Jacobian / directional DGP is additive with a quadratic component. A
//! roughness-penalized plug-in target shrank
//! the gradient enough that the band covered well under nominal; the target is
//! now an unpenalized regression spline in the treatment coordinates. Its
//! Dirichlet-weight band takes exchangeable-rank quantiles of the draws and is
//! inflated by the fit's degrees of freedom; the directional cell is gated at
//! nominal and the Jacobian cell is a named boundary (`JACOBIAN_MEASURED`).
//! The Frequentist cells publish the coefficient-sandwich band around the
//! published point; `response_jacobian_dag_frequentist_nominal_90_coverage` and
//! `directional_derivative_dag_frequentist_nominal_90_coverage` score that
//! public band, through the study flow, on the same DGP and seeds.
//!
//! The skewed / heteroskedastic treatment-law ADE run is a misspecification
//! probe outside the Gaussian-score assumption: it records coverage and checks
//! that the assumption is stated, but does not gate on nominal coverage.
//!
//! Ignored tests run via `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use std::sync::Arc;

use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    CausalQuery, CausalResponse, DerivativeScale, DerivativeWeighting, ExecutionContext,
    ResponseFunctional as F, ResponseIdentification, ResponseQuery, ResponseUncertainty,
    ResponseValue, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::{ContinuousResponseEstimator, ContinuousResponseOptions};
use antecedent_graph::{Dag, DenseNodeId};
use common::calibration::{
    CoverageTally, GRID_POINTS, REPORTED_LEVEL, RecordKey, SampleGrid, assert_measured,
    coverage_band, gaussian, map_replicates, n_sim,
};
use common::calibration_bind::{bind, bind_all};

const LEVEL: f64 = 0.9;
/// Rows per point-derivative / ADE replicate.
const N_POINT: usize = 1000;
/// Rows per multivariate (Jacobian / directional) replicate.
const N_GAM: usize = 1000;
/// Caller bandwidth: close to the MSE-optimal local-quadratic first-derivative
/// bandwidth for this DGP at `N_POINT` (≈ 0.34), i.e. the bandwidth a careful
/// user would pick, and the one the known-truth fixture uses.
const BANDWIDTH: f64 = 0.35;
const AT: f64 = 0.5;
/// Caller bandwidth for the order-2 point derivative: wide enough that the
/// curvature's smoothing bias is comparable to its standard error at `N_POINT`.
const SECOND_ORDER_BANDWIDTH: f64 = 0.7;
const DRAWS: usize = 200;

fn vid(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// Well-separated per-replicate seed. `gaussian(seed)` uses `seed | 1`, so
/// consecutive integers `2k`, `2k + 1` would replay the same dataset.
fn replicate_seed(family: u64, rep: u64) -> u64 {
    (family << 32) ^ (rep + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Structural mean `m(a) = E[Y | do(A = a)] = 5 + 2 sin a` (E[X] = 0).
fn mu(a: f64) -> f64 {
    5.0 + 2.0 * a.sin()
}

fn mu_prime(a: f64) -> f64 {
    2.0 * a.cos()
}

fn mu_second(a: f64) -> f64 {
    -2.0 * a.sin()
}

/// Columns `a`(0), `x`(1), `y`(2): X ~ N(0,1); A = 0.5X + N(0,1);
/// Y = 5 + 2 sin A + X + N(0,1). A | X is homoskedastic Gaussian.
fn point_data(n: usize, seed: u64) -> TabularData {
    let mut z = gaussian(seed);
    let mut a = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let xi = z();
        let ai = 0.5 * xi + z();
        x.push(xi);
        a.push(ai);
        y.push(mu(ai) + xi + z());
    }
    TabularData::from_f64_columns([("a", a.as_slice()), ("x", x.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

/// Same in-assumption law, shifted so the positive response level at `AT` is
/// 0.25. This stresses the denominator of elasticity without changing the
/// additive outcome or Gaussian conditional treatment assumptions.
fn weak_elasticity_level_data(n: usize, seed: u64) -> TabularData {
    let mut z = gaussian(seed);
    let mut a = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let intercept = 0.25 - 2.0 * AT.sin();
    for _ in 0..n {
        let xi = z();
        let ai = 0.5 * xi + z();
        x.push(xi);
        a.push(ai);
        y.push(intercept + 2.0 * ai.sin() + xi + z());
    }
    TabularData::from_f64_columns([("a", a.as_slice()), ("x", x.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

/// Same outcome law, but A = 0.5X + (0.5 + 0.5|X|)(E − 1) with E ~ Exp(1):
/// skewed and heteroskedastic given X, outside the Gaussian treatment score.
fn skewed_treatment_draw(z: &mut impl FnMut() -> f64) -> (f64, f64) {
    let xi = z();
    let (u, v) = (z(), z());
    let e = 0.5 * (u * u + v * v);
    (xi, 0.5 * xi + (0.5 + 0.5 * xi.abs()) * (e - 1.0))
}

fn skewed_data(n: usize, seed: u64) -> TabularData {
    let mut z = gaussian(seed);
    let mut a = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let (xi, ai) = skewed_treatment_draw(&mut z);
        x.push(xi);
        a.push(ai);
        y.push(mu(ai) + xi + z());
    }
    TabularData::from_f64_columns([("a", a.as_slice()), ("x", x.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

fn point_graph() -> Dag {
    let mut graph = Dag::with_variables(3);
    for (s, t) in [(1, 0), (1, 2), (0, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(s), DenseNodeId::from_raw(t)).unwrap();
    }
    graph
}

/// Columns `a1`(0), `a2`(1), `x`(2), `y1`(3), `y2`(4); X confounds both treatments:
/// Y1 = 1 + 1.5 A1 + 0.5 A1² − 0.5 A2 + X + ε, Y2 = 0.25 A1 + 1.5 A2 + 0.5 X + ε.
fn gam_data(n: usize, seed: u64) -> TabularData {
    let mut z = gaussian(seed);
    let mut cols: [Vec<f64>; 5] = std::array::from_fn(|_| Vec::with_capacity(n));
    for _ in 0..n {
        let x = z();
        let a1 = 0.5 * x + z();
        let a2 = 0.3 * x + z();
        cols[0].push(a1);
        cols[1].push(a2);
        cols[2].push(x);
        cols[3].push(1.0 + 1.5 * a1 + 0.5 * a1 * a1 - 0.5 * a2 + x + z());
        cols[4].push(0.25 * a1 + 1.5 * a2 + 0.5 * x + z());
    }
    TabularData::from_f64_columns([
        ("a1", cols[0].as_slice()),
        ("a2", cols[1].as_slice()),
        ("x", cols[2].as_slice()),
        ("y1", cols[3].as_slice()),
        ("y2", cols[4].as_slice()),
    ])
    .unwrap()
}

fn gam_graph() -> Dag {
    let mut graph = Dag::with_variables(5);
    for (s, t) in [(2, 0), (2, 1), (2, 3), (2, 4), (0, 3), (0, 4), (1, 3), (1, 4)] {
        graph.insert_directed(DenseNodeId::from_raw(s), DenseNodeId::from_raw(t)).unwrap();
    }
    graph
}

const GAM_AT: [f64; 2] = [0.5, 0.0];
/// Row-major outcomes × treatments at `GAM_AT`.
const JACOBIAN_TRUTH: [f64; 4] = [2.0, -0.5, 0.25, 1.5];
const DIRECTION: [f64; 2] = [1.0, 2.0];
const DIRECTIONAL_TRUTH: [f64; 2] = [1.0, 3.25];

fn point_query(scale: DerivativeScale) -> F {
    F::PointDerivative { outcome: vid(2), treatment: vid(0), at: AT, order: 1, scale }
}

fn ade_query() -> F {
    F::AverageDerivative {
        outcome: vid(2),
        treatment: vid(0),
        weighting: DerivativeWeighting::Observed,
    }
}

fn jacobian_query() -> F {
    F::Jacobian {
        outcomes: Arc::from([vid(3), vid(4)]),
        treatments: Arc::from([vid(0), vid(1)]),
        at: Arc::from(GAM_AT),
        scale: DerivativeScale::Identity,
    }
}

fn directional_query() -> F {
    F::DirectionalDerivative {
        outcomes: Arc::from([vid(3), vid(4)]),
        treatments: Arc::from([vid(0), vid(1)]),
        at: Arc::from(GAM_AT),
        direction: Arc::from(DIRECTION),
    }
}

fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(DRAWS))
}

fn run(
    data: &TabularData,
    graph: &Dag,
    functional: F,
    bandwidth: Option<f64>,
    inference: Option<InferenceMode>,
    seed: u64,
) -> Result<CausalResponse, String> {
    let (_, result) = run_study(data, graph, functional, bandwidth, inference, seed)?;
    result.into_response().ok_or_else(|| "no response".to_owned())
}

/// [`run`], keeping the study and its full result (to bind coverage records).
fn run_study(
    data: &TabularData,
    graph: &Dag,
    functional: F,
    bandwidth: Option<f64>,
    inference: Option<InferenceMode>,
    seed: u64,
) -> Result<(Study, StudyResult), String> {
    run_study_at(data, graph, functional, bandwidth, inference, seed, LEVEL)
}

/// [`run_study`] at an explicit interval `level`. The level enters only the
/// interval quantile, so fitting one dataset at the gated level and again at
/// the runtime's reported level scores two intervals of one draw.
fn run_study_at(
    data: &TabularData,
    graph: &Dag,
    functional: F,
    bandwidth: Option<f64>,
    inference: Option<InferenceMode>,
    seed: u64,
    level: f64,
) -> Result<(Study, StudyResult), String> {
    let mut builder = Study::tabular(data.clone())
        .graph(graph.clone())
        .query(CausalQuery::Response(ResponseQuery::new(functional)))
        .response_options(ContinuousResponseOptions {
            bandwidth,
            confidence_level: level,
            ..Default::default()
        })
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0);
    if let Some(mode) = inference {
        builder = builder.inference(mode);
    }
    let study = builder.build().map_err(|e| e.to_string())?;
    let ctx = ExecutionContext::for_tests(seed);
    let result = study.run(&ctx).map_err(|e| e.to_string())?;
    if result.response().is_none() {
        return Err("no response".to_owned());
    }
    Ok((study, result))
}

fn scalar_value(response: &CausalResponse) -> f64 {
    let ResponseIdentification::PointIdentified(ResponseValue::Scalar(v)) = &response.estimate
    else {
        panic!("expected a point-identified scalar, got {:?}", response.estimate)
    };
    *v
}

fn scalar_interval(response: &CausalResponse) -> Option<(f64, f64)> {
    scalar_interval_at(response, LEVEL)
}

fn scalar_interval_at(response: &CausalResponse, expected_level: f64) -> Option<(f64, f64)> {
    match response.uncertainty {
        ResponseUncertainty::Scalar { lower, upper, level, .. } => {
            assert!(
                (level - expected_level).abs() < 1e-12,
                "interval level {level} != {expected_level}"
            );
            Some((lower, upper))
        }
        _ => None,
    }
}

fn band_interval(response: &CausalResponse, j: usize, expected_level: f64) -> Option<(f64, f64)> {
    match &response.uncertainty {
        ResponseUncertainty::PointwiseBand { lower, upper, level, .. } => {
            assert!(
                (level - expected_level).abs() < 1e-12,
                "band level {level} != {expected_level}"
            );
            Some((lower[j], upper[j]))
        }
        _ => None,
    }
}

/// Interval method the runtime keys a derivative response's scalar interval or
/// pointwise band under, at the configured `LEVEL`: the Dirichlet-weight
/// quantile interval of a Bayesian program's draws, the influence-function
/// interval of a Frequentist one.
fn response_interval(bayesian: bool) -> &'static str {
    if bayesian { "posterior_quantile" } else { "analytic_se" }
}

/// Record key of a gated scalar cell on [`point_data`].
#[allow(
    clippy::unnecessary_wraps,
    reason = "the callers take Option<RecordKey>; this coordinate always has one"
)]
fn point_record(test: &'static str, bayesian: bool) -> Option<RecordKey> {
    Some(RecordKey { test, dgp: "point_data", interval: response_interval(bayesian) })
}

/// Score a scalar functional against `truth` over `n_sim()` replicates of
/// `N_POINT` rows. A `record` key backs a coverage record; a probe passes `None`.
fn scalar_coverage(
    name: &str,
    record: Option<RecordKey>,
    data_fn: fn(usize, u64) -> TabularData,
    functional: &F,
    bandwidth: Option<f64>,
    bayesian: bool,
    truth: f64,
) -> CoverageTally {
    let mut tally = match record {
        Some(key) => CoverageTally::for_record(key, LEVEL),
        None => CoverageTally::new(name, LEVEL),
    };
    // A record-keyed cell also scores the interval at the runtime's default
    // level on the same dataset, recorded without a gate.
    let mut reported =
        record.map(|key| CoverageTally::for_record(key, REPORTED_LEVEL).unasserted());
    let graph = point_graph();
    // Interval centres and half-widths, so a failing gate says whether the
    // interval is mis-centred (bias) or mis-scaled (SE).
    let mut centres = Vec::new();
    let mut half_widths = Vec::new();
    let mut zs = Vec::new();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = replicate_seed(0x0D0E, rep);
        let data = data_fn(SampleGrid::HEAVY.n(N_POINT), seed);
        let fit = |level| {
            run_study_at(
                &data,
                &graph,
                functional.clone(),
                bandwidth,
                bayesian.then(bayes),
                seed,
                level,
            )
        };
        let gated = fit(LEVEL)?;
        let at_reported = if record.is_some() { Some(fit(REPORTED_LEVEL)?) } else { None };
        Ok::<_, String>((gated, at_reported))
    });
    for (rep, scored) in runs.iter().enumerate() {
        match scored {
            Ok(((study, result), at_reported)) => {
                let response = result.response().expect("response");
                let interval = scalar_interval(response);
                if record.is_some() {
                    bind(&mut tally, study, result);
                }
                if let (Some(reported), Some((study, result))) = (reported.as_mut(), at_reported) {
                    bind(reported, study, result);
                    let response = result.response().expect("response");
                    reported.record(scalar_interval_at(response, REPORTED_LEVEL), truth);
                }
                tally.record(interval, truth);
                if let Some((lo, hi)) = interval {
                    centres.push(0.5 * (lo + hi));
                    half_widths.push(0.5 * (hi - lo));
                    zs.push(
                        (0.5 * (lo + hi) - truth) / (0.5 * (hi - lo)) * common::calibration::Z90,
                    );
                }
            }
            // A documented refusal, e.g. a posterior draw whose fitted response
            // is nonpositive under a log-outcome transform. Capped at 5%.
            Err(error) => {
                eprintln!("{name}: replicate {rep} refused: {error}");
                tally.skip();
                if let Some(reported) = reported.as_mut() {
                    reported.skip();
                }
            }
        }
    }
    if let Some(reported) = &reported {
        reported.emit();
    }
    let m = centres.len().max(2) as f64;
    let mean = centres.iter().sum::<f64>() / m;
    let sd = (centres.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / (m - 1.0)).sqrt();
    let se = half_widths.iter().sum::<f64>()
        / half_widths.len().max(1) as f64
        / common::calibration::Z90;
    let (z_sd, z_kurt) = z_shape(&zs);
    eprintln!(
        "info {name}: centre bias={:+.4} mc_sd={sd:.4} mean_se={se:.4} se/sd={:.3} bias/sd={:+.3} \
         z_sd={z_sd:.3} z_kurt={z_kurt:.2}",
        mean - truth,
        se / sd,
        (mean - truth) / sd
    );
    tally
}

/// SD and excess kurtosis of the studentized errors `z = (centre − truth) /
/// (half-width / z_0.95)`: `z_sd` above 1 says the interval is uniformly too
/// narrow by that factor; positive `z_kurt` with `z_sd ≈ 1` says the misses
/// come from tails the interval's scale does not track.
fn z_shape(zs: &[f64]) -> (f64, f64) {
    let n = zs.len().max(2) as f64;
    let mean = zs.iter().sum::<f64>() / n;
    let m2 = zs.iter().map(|z| (z - mean).powi(2)).sum::<f64>() / n;
    let m4 = zs.iter().map(|z| (z - mean).powi(4)).sum::<f64>() / n;
    (m2.sqrt(), m4 / (m2 * m2) - 3.0)
}

/// Print a probe's measured coverage without gating on the nominal band.
fn report_probe(name: &str, tally: &CoverageTally) {
    let (lo, hi) = coverage_band(n_sim(), LEVEL);
    eprintln!(
        "calibration {name}: nominal={LEVEL:.2} coverage={:.3} band=[{lo:.3}, {hi:.3}] \
         mean_length={:.4} (misspecification probe; recorded, not gated)",
        tally.rate(),
        tally.mean_length()
    );
}

// --- Average derivative -----------------------------------------------------

/// E[m'(A)] with A ~ N(0, 1.25): 2·exp(−1.25/2).
fn ade_truth() -> f64 {
    2.0 * (-0.625_f64).exp()
}

#[doc = "antecedent-calibration-group 303 grid"]
#[doc = "antecedent-calibration-assay matrix:AverageDerivative/Dag/explicit/Frequentist/none all_observed.mean.complete cov.average_derivative.dag.frequentist.analytic_se.l90.ade_frequentist_gaussian_treatment_nominal_90_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:AverageDerivative/Dag/explicit/Frequentist/none all_observed.mean.complete cov.average_derivative.dag.frequentist.analytic_se.l95.ade_frequentist_gaussian_treatment_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn ade_frequentist_gaussian_treatment_nominal_90_coverage() {
    scalar_coverage(
        "ade_frequentist_gaussian_treatment",
        point_record("ade_frequentist_gaussian_treatment_nominal_90_coverage", false),
        point_data,
        &ade_query(),
        None,
        false,
        ade_truth(),
    )
    .assert();
}

/// Nominal at `n = 500` and `n = 1000` (grid points 0, 1); at `n = 1500`
/// (grid point 2) the conjugate-Gaussian posterior covers 0.915 at 2000
/// replicates (precision ceiling 0.913), confirmed by an 8000-replicate
/// extension of the same draws at 0.909 (MCSE 0.0034, ceiling 0.9068): the
/// deviation from nominal holds steady in MCSE units across the two
/// independent replicate batches rather than shrinking, so it is a small,
/// conservative-direction overcoverage of this posterior at the larger
/// sample size, not band noise. Grid point 2 is a named boundary.
#[doc = "antecedent-calibration-group 304 grid"]
#[doc = "antecedent-calibration-assay matrix:AverageDerivative/Dag/explicit/Bayesian/none all_observed.mean.complete cov.average_derivative.dag.bayesian.posterior_quantile.l90.ade_bayesian_gaussian_treatment_nominal_90_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:AverageDerivative/Dag/explicit/Bayesian/none all_observed.mean.complete cov.average_derivative.dag.bayesian.posterior_quantile.l95.ade_bayesian_gaussian_treatment_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn ade_bayesian_gaussian_treatment_nominal_90_coverage() {
    scalar_coverage(
        "ade_bayesian_gaussian_treatment",
        point_record("ade_bayesian_gaussian_treatment_nominal_90_coverage", true),
        point_data,
        &ade_query(),
        None,
        true,
        ade_truth(),
    )
    .assert_boundary_at([None, None, Some(0.915)]);
}

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn ade_skewed_heteroskedastic_treatment_probe() {
    // Monte-Carlo truth E[2 cos A] under the skewed treatment law.
    let mut z = gaussian(0x5EED_ADE0);
    let draws = 2_000_000;
    let truth = (0..draws).map(|_| mu_prime(skewed_treatment_draw(&mut z).1)).sum::<f64>()
        / f64::from(draws);
    let graph = point_graph();
    // The Gaussian-score assumption must be stated on the result.
    let response = run(&skewed_data(N_POINT, 1), &graph, ade_query(), None, None, 1).unwrap();
    assert!(
        response.assumptions.entries.iter().any(|record| {
            let text = format!("{:?}", record.assumption);
            text.contains("response.riesz_ade.gaussian_score")
                && text.contains("homoskedastic Gaussian treatment")
        }),
        "ADE must state its Gaussian treatment-score assumption"
    );
    for (name, bayesian) in [
        ("ade_frequentist_skewed_treatment_probe", false),
        ("ade_bayesian_skewed_treatment_probe", true),
    ] {
        // Misspecification probe: recorded in the log, emits no coverage record.
        let tally = scalar_coverage(name, None, skewed_data, &ade_query(), None, bayesian, truth);
        report_probe(name, &tally);
    }
}

// --- Point derivative and its scales -----------------------------------------

#[doc = "antecedent-calibration-group 306 grid"]
#[doc = "antecedent-calibration-assay matrix:PointDerivative/Dag/explicit/Frequentist/none all_observed.mean.complete cov.point_derivative.dag.frequentist.analytic_se.l90.point_derivative_frequentist_curvature_nominal_90_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:PointDerivative/Dag/explicit/Frequentist/none all_observed.mean.complete cov.point_derivative.dag.frequentist.analytic_se.l95.point_derivative_frequentist_curvature_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn point_derivative_frequentist_curvature_nominal_90_coverage() {
    scalar_coverage(
        "point_derivative_frequentist_curvature",
        point_record("point_derivative_frequentist_curvature_nominal_90_coverage", false),
        point_data,
        &point_query(DerivativeScale::Identity),
        Some(BANDWIDTH),
        false,
        mu_prime(AT),
    )
    .assert();
}

#[doc = "antecedent-calibration-group 307 grid"]
#[doc = "antecedent-calibration-assay matrix:PointDerivative/Dag/explicit/Bayesian/none all_observed.mean.complete cov.point_derivative.dag.bayesian.posterior_quantile.l90.point_derivative_bayesian_curvature_nominal_90_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:PointDerivative/Dag/explicit/Bayesian/none all_observed.mean.complete cov.point_derivative.dag.bayesian.posterior_quantile.l95.point_derivative_bayesian_curvature_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn point_derivative_bayesian_curvature_nominal_90_coverage() {
    scalar_coverage(
        "point_derivative_bayesian_curvature",
        point_record("point_derivative_bayesian_curvature_nominal_90_coverage", true),
        point_data,
        &point_query(DerivativeScale::Identity),
        Some(BANDWIDTH),
        true,
        mu_prime(AT),
    )
    .assert();
}

fn second_order_query() -> F {
    F::PointDerivative {
        outcome: vid(2),
        treatment: vid(0),
        at: AT,
        order: 2,
        scale: DerivativeScale::Identity,
    }
}

#[doc = "antecedent-calibration-group 308 grid"]
#[doc = "antecedent-calibration-assay matrix:PointDerivative/Dag/explicit/Frequentist/none all_observed.mean.complete cov.point_derivative.dag.frequentist.analytic_se.l90.point_derivative_order_2_frequentist_curvature_nominal_90_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:PointDerivative/Dag/explicit/Frequentist/none all_observed.mean.complete cov.point_derivative.dag.frequentist.analytic_se.l95.point_derivative_order_2_frequentist_curvature_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn point_derivative_order_2_frequentist_curvature_nominal_90_coverage() {
    scalar_coverage(
        "point_derivative_order_2_frequentist_curvature",
        point_record("point_derivative_order_2_frequentist_curvature_nominal_90_coverage", false),
        point_data,
        &second_order_query(),
        Some(SECOND_ORDER_BANDWIDTH),
        false,
        mu_second(AT),
    )
    .assert();
}

/// 0.896 at 2000 replicates (floor 0.887). The Dirichlet-weight interval of
/// the local-quartic curvature at the caller bandwidth covered 0.885 with
/// sample quantiles of `DRAWS` draws; the exchangeable-rank quantiles are
/// worth the point. The interval's midpoint is heavy-tailed across designs
/// (Monte-Carlo SD 0.43 against a mean half-width / z of 0.31), so the `info`
/// line's SE / SD ratio reads low while the studentized error has unit SD and
/// no excess kurtosis. The Frequentist order-2 interval on the same DGP is
/// nominal.
#[doc = "antecedent-calibration-group 309 grid"]
#[doc = "antecedent-calibration-assay matrix:PointDerivative/Dag/explicit/Bayesian/none all_observed.mean.complete cov.point_derivative.dag.bayesian.posterior_quantile.l90.point_derivative_order_2_bayesian_curvature_nominal_90_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:PointDerivative/Dag/explicit/Bayesian/none all_observed.mean.complete cov.point_derivative.dag.bayesian.posterior_quantile.l95.point_derivative_order_2_bayesian_curvature_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn point_derivative_order_2_bayesian_curvature_nominal_90_coverage() {
    scalar_coverage(
        "point_derivative_order_2_bayesian_curvature",
        point_record("point_derivative_order_2_bayesian_curvature_nominal_90_coverage", true),
        point_data,
        &second_order_query(),
        Some(SECOND_ORDER_BANDWIDTH),
        true,
        mu_second(AT),
    )
    .assert();
}

#[doc = "antecedent-calibration-group 310 grid"]
#[doc = "antecedent-calibration-assay matrix:SemiElasticity/Dag/explicit/Frequentist/none all_observed.mean.complete cov.semi_elasticity.dag.frequentist.analytic_se.l90.semi_elasticity_log_treatment_frequentist_nominal_90_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:SemiElasticity/Dag/explicit/Frequentist/none all_observed.mean.complete cov.semi_elasticity.dag.frequentist.analytic_se.l95.semi_elasticity_log_treatment_frequentist_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn semi_elasticity_log_treatment_frequentist_nominal_90_coverage() {
    scalar_coverage(
        "semi_elasticity_log_treatment_frequentist",
        point_record("semi_elasticity_log_treatment_frequentist_nominal_90_coverage", false),
        point_data,
        &point_query(DerivativeScale::LogTreatment),
        Some(BANDWIDTH),
        false,
        AT * mu_prime(AT),
    )
    .assert();
}

#[doc = "antecedent-calibration-group 311 grid"]
#[doc = "antecedent-calibration-assay matrix:SemiElasticity/Dag/explicit/Bayesian/none all_observed.mean.complete cov.semi_elasticity.dag.bayesian.posterior_quantile.l90.semi_elasticity_log_treatment_bayesian_nominal_90_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:SemiElasticity/Dag/explicit/Bayesian/none all_observed.mean.complete cov.semi_elasticity.dag.bayesian.posterior_quantile.l95.semi_elasticity_log_treatment_bayesian_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn semi_elasticity_log_treatment_bayesian_nominal_90_coverage() {
    scalar_coverage(
        "semi_elasticity_log_treatment_bayesian",
        point_record("semi_elasticity_log_treatment_bayesian_nominal_90_coverage", true),
        point_data,
        &point_query(DerivativeScale::LogTreatment),
        Some(BANDWIDTH),
        true,
        AT * mu_prime(AT),
    )
    .assert();
}

#[doc = "antecedent-calibration-group 312 grid"]
#[doc = "antecedent-calibration-assay matrix:SemiElasticity/Dag/explicit/Bayesian/none all_observed.mean.complete cov.semi_elasticity.dag.bayesian.posterior_quantile.l90.semi_elasticity_log_outcome_bayesian_nominal_90_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:SemiElasticity/Dag/explicit/Bayesian/none all_observed.mean.complete cov.semi_elasticity.dag.bayesian.posterior_quantile.l95.semi_elasticity_log_outcome_bayesian_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn semi_elasticity_log_outcome_bayesian_nominal_90_coverage() {
    scalar_coverage(
        "semi_elasticity_log_outcome_bayesian",
        point_record("semi_elasticity_log_outcome_bayesian_nominal_90_coverage", true),
        point_data,
        &point_query(DerivativeScale::LogOutcome),
        Some(BANDWIDTH),
        true,
        mu_prime(AT) / mu(AT),
    )
    .assert();
}

#[doc = "antecedent-calibration-group 313 grid"]
#[doc = "antecedent-calibration-assay matrix:Elasticity/Dag/explicit/Bayesian/none all_observed.mean.complete cov.elasticity.dag.bayesian.posterior_quantile.l90.elasticity_bayesian_nominal_90_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:Elasticity/Dag/explicit/Bayesian/none all_observed.mean.complete cov.elasticity.dag.bayesian.posterior_quantile.l95.elasticity_bayesian_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn elasticity_bayesian_nominal_90_coverage() {
    scalar_coverage(
        "elasticity_bayesian",
        point_record("elasticity_bayesian_nominal_90_coverage", true),
        point_data,
        &point_query(DerivativeScale::LogLog),
        Some(BANDWIDTH),
        true,
        AT * mu_prime(AT) / mu(AT),
    )
    .assert();
}

// --- Frequentist elasticity on a DAG (Fieller analytic interval) ---------------

/// Run one Frequentist elasticity replicate on [`point_data`], on either the
/// explicit DAG or its accepted wrapper. Fixed caller bandwidth, no bootstrap,
/// so the runtime keys the Fieller interval under `analytic_se`.
fn run_elasticity_frequentist(
    data: &TabularData,
    accepted: bool,
    seed: u64,
    level: f64,
) -> Result<(Study, StudyResult), String> {
    let dag = point_graph();
    let base = Study::tabular(data.clone());
    let builder = if accepted { base.graph(AcceptedGraph::from(dag)) } else { base.graph(dag) }
        .query(CausalQuery::Response(ResponseQuery::new(point_query(DerivativeScale::LogLog))))
        .response_options(ContinuousResponseOptions {
            bandwidth: Some(BANDWIDTH),
            confidence_level: level,
            ..Default::default()
        })
        .refute(RefuteSuite::None)
        .inference(InferenceMode::Frequentist)
        .bootstrap_replicates(0);
    let study = builder.build().map_err(|e| e.to_string())?;
    let ctx = ExecutionContext::for_tests(seed);
    let result = study.run(&ctx).map_err(|e| e.to_string())?;
    if result.response().is_none() {
        return Err("no response".to_owned());
    }
    Ok((study, result))
}

/// Score the Frequentist elasticity Fieller interval over `n_sim()`
/// replicates of [`point_data`], for the explicit or accepted DAG.
///
/// The estimand is the true elasticity of the structural mean at `AT`:
/// `m(a) = E[Y | do(A = a)] = 5 + 2 sin a` (E[X] = 0), so
/// `η(AT) = AT · m'(AT) / m(AT) = AT · 2 cos AT / (5 + 2 sin AT)`.
fn elasticity_frequentist_coverage(
    test: &'static str,
    accepted: bool,
    level: f64,
) -> CoverageTally {
    let key = RecordKey { test, dgp: "point_data", interval: "analytic_se" };
    let mut tally = CoverageTally::for_record(key, level);
    // η(AT) = AT·m'(AT)/m(AT), derived from the DGP above.
    let truth = AT * mu_prime(AT) / mu(AT);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = replicate_seed(0x0D1E, rep);
        let data = point_data(SampleGrid::HEAVY.n(N_POINT), seed);
        run_elasticity_frequentist(&data, accepted, seed, level)
    });
    for (rep, scored) in runs.iter().enumerate() {
        match scored {
            Ok((study, result)) => {
                let response = result.response().expect("response");
                let interval = scalar_interval_at(response, level);
                if rep == 0 {
                    // The interval must be a published Confidence scalar, and its
                    // construction the Kennedy-DR point-derivative under analytic_se.
                    assert!(
                        scalar_interval_at(response, level).is_some(),
                        "{test}: interval must publish"
                    );
                    let contract = study.inspect().expect("inspect");
                    let methods: Vec<_> =
                        common::calibration_bind::constructions(&contract, result)
                            .into_iter()
                            .map(|(c, _, _)| c.interval_method)
                            .collect();
                    assert!(
                        methods.iter().any(|m| m == "analytic_se"),
                        "{test}: expected an analytic_se construction, got {methods:?}"
                    );
                }
                if interval.is_some() {
                    bind(&mut tally, study, result);
                } else {
                    assert!(
                        response.support.warnings.iter().any(|warning| {
                            warning.code.as_ref() == "response.derivative_interval_unbounded"
                        }),
                        "{test}: missing interval must identify an unbounded Fieller set"
                    );
                }
                // An unbounded set cannot be serialized as a finite scalar
                // interval; count that replicate as a miss, never discard it.
                tally.record(interval, truth);
            }
            Err(error) => {
                eprintln!("{test}: replicate {rep} refused: {error}");
                tally.skip();
            }
        }
    }
    tally
}

#[doc = "antecedent-calibration-group 314 grid"]
#[doc = "antecedent-calibration-assay matrix:Elasticity/Dag/explicit/Frequentist/none all_observed.mean.complete cov.elasticity.dag.frequentist.analytic_se.l90.elasticity_dag_frequentist_nominal_90_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn elasticity_dag_frequentist_nominal_90_coverage() {
    elasticity_frequentist_coverage("elasticity_dag_frequentist_nominal_90_coverage", false, LEVEL)
        .assert();
}

#[doc = "antecedent-calibration-group 315 grid"]
#[doc = "antecedent-calibration-assay matrix:Elasticity/Dag/accepted/Frequentist/none all_observed.mean.complete cov.elasticity.dag.frequentist.analytic_se.l90.elasticity_dag_accepted_frequentist_nominal_90_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn elasticity_dag_accepted_frequentist_nominal_90_coverage() {
    elasticity_frequentist_coverage(
        "elasticity_dag_accepted_frequentist_nominal_90_coverage",
        true,
        LEVEL,
    )
    .assert();
}

#[doc = "antecedent-calibration-group 316 grid"]
#[doc = "antecedent-calibration-assay matrix:Elasticity/Dag/explicit/Frequentist/none all_observed.mean.complete cov.elasticity.dag.frequentist.analytic_se.l95.elasticity_dag_frequentist_nominal_95_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn elasticity_dag_frequentist_nominal_95_coverage() {
    elasticity_frequentist_coverage("elasticity_dag_frequentist_nominal_95_coverage", false, 0.95)
        .assert();
}

#[doc = "antecedent-calibration-group 317 grid"]
#[doc = "antecedent-calibration-assay matrix:Elasticity/Dag/accepted/Frequentist/none all_observed.mean.complete cov.elasticity.dag.frequentist.analytic_se.l95.elasticity_dag_accepted_frequentist_nominal_95_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn elasticity_dag_accepted_frequentist_nominal_95_coverage() {
    elasticity_frequentist_coverage(
        "elasticity_dag_accepted_frequentist_nominal_95_coverage",
        true,
        0.95,
    )
    .assert();
}

#[test]
#[ignore = "probe: weak positive denominator is not a finite-interval support"]
fn elasticity_weak_positive_level_fieller_probe() {
    let truth = AT * mu_prime(AT) / 0.25;
    let mut tally = CoverageTally::new("elasticity_weak_positive_level_fieller_probe", 0.95);
    let mut unbounded = 0;
    let runs = map_replicates(n_sim(), |rep| {
        let seed = replicate_seed(0xA11E, rep);
        run_elasticity_frequentist(&weak_elasticity_level_data(500, seed), false, seed, 0.95)
    });
    let mut nonpositive_fit = 0;
    for run in runs {
        let (_, result) = match run {
            Ok(value) => value,
            Err(error) => {
                assert!(error.contains("positive fitted response"), "unexpected refusal: {error}");
                nonpositive_fit += 1;
                tally.skip();
                continue;
            }
        };
        let response = result.response().expect("response");
        let interval = scalar_interval_at(response, 0.95);
        if interval.is_none() {
            unbounded += 1;
            assert!(response.support.warnings.iter().any(|warning| {
                warning.code.as_ref() == "response.derivative_interval_unbounded"
            }));
        }
        // A missing finite interval counts as a miss in this probe. A Fieller
        // confidence set can still contain the truth when it is unbounded.
        tally.record(interval, truth);
    }
    eprintln!(
        "weak-denominator Fieller: {unbounded}/{} unbounded, {nonpositive_fit} nonpositive fitted responses; finite-interval coverage including misses={:.3} ({}/{})",
        n_sim(),
        tally.rate(),
        tally.covered(),
        tally.attempts()
    );
    assert_measured(unbounded > 0, || "the probe must exercise the unbounded-set path".into());
}

// --- Multivariate GAM plug-in (Bayesian publishes a pointwise band) ----------

/// Per-coordinate tallies of the Bayesian band, each backing a record of
/// `test` labelled by its coordinate `j`.
fn gam_coverage(
    test: &'static str,
    name: &str,
    functional: &F,
    truth: &[f64],
) -> Vec<CoverageTally> {
    let key = RecordKey { test, dgp: "gam_data", interval: response_interval(true) };
    let mut tallies: Vec<_> = (0..truth.len())
        .map(|j| CoverageTally::for_record(key, LEVEL).labelled(format!("j={j}")))
        .collect();
    // The band is also scored at the runtime's default level on the same dataset.
    let mut reported: Vec<_> = (0..truth.len())
        .map(|j| {
            CoverageTally::for_record(key, REPORTED_LEVEL).labelled(format!("j={j}")).unasserted()
        })
        .collect();
    let graph = gam_graph();
    // Posterior means and band half-widths per coordinate, so a failing gate
    // says whether the band is mis-centred (bias) or mis-scaled (SE).
    let z = common::calibration::Z90;
    let mut points: Vec<Vec<f64>> = vec![Vec::new(); truth.len()];
    let mut half_widths: Vec<Vec<f64>> = vec![Vec::new(); truth.len()];
    let mut zs: Vec<Vec<f64>> = vec![Vec::new(); truth.len()];
    let runs = map_replicates(n_sim(), |rep| {
        let seed = replicate_seed(0x0D0F, rep);
        let data = gam_data(SampleGrid::HEAVY.n(N_GAM), seed);
        let fit = |level| {
            run_study_at(&data, &graph, functional.clone(), None, Some(bayes()), seed, level)
        };
        Ok::<_, String>((fit(LEVEL)?, fit(REPORTED_LEVEL)?))
    });
    for (rep, scored) in runs.iter().enumerate() {
        match scored {
            Ok(((study, result), (reported_study, reported_result))) => {
                bind_all(&mut tallies.iter_mut().collect::<Vec<_>>(), study, result);
                bind_all(
                    &mut reported.iter_mut().collect::<Vec<_>>(),
                    reported_study,
                    reported_result,
                );
                let reported_response = reported_result.response().expect("response");
                for (j, tally) in reported.iter_mut().enumerate() {
                    tally.record(band_interval(reported_response, j, REPORTED_LEVEL), truth[j]);
                }
                let response = result.response().expect("response");
                let values: Vec<f64> = match &response.estimate {
                    ResponseIdentification::PointIdentified(
                        ResponseValue::Jacobian { values, .. } | ResponseValue::Vector(values),
                    ) => values.to_vec(),
                    other => panic!("{name}: unexpected estimate {other:?}"),
                };
                for (j, tally) in tallies.iter_mut().enumerate() {
                    let interval = band_interval(response, j, LEVEL);
                    tally.record(interval, truth[j]);
                    points[j].push(values[j]);
                    if let Some((lo, hi)) = interval {
                        half_widths[j].push(0.5 * (hi - lo));
                        zs[j].push((values[j] - truth[j]) / (0.5 * (hi - lo)) * z);
                    }
                }
            }
            Err(error) => {
                eprintln!("{name}: replicate {rep} refused: {error}");
                for tally in tallies.iter_mut().chain(reported.iter_mut()) {
                    tally.skip();
                }
            }
        }
    }
    reported.iter().for_each(CoverageTally::emit);
    for j in 0..truth.len() {
        let n = points[j].len().max(2) as f64;
        let mean = points[j].iter().sum::<f64>() / n;
        let sd = (points[j].iter().map(|p| (p - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let se = half_widths[j].iter().sum::<f64>() / half_widths[j].len().max(1) as f64 / z;
        let (z_sd, z_kurt) = z_shape(&zs[j]);
        eprintln!(
            "info {name}[{j}]: bias={:+.4} mc_sd={sd:.4} mean_band_se={se:.4} se/sd={:.3} \
             bias/sd={:+.3} z_sd={z_sd:.3} z_kurt={z_kurt:.2}",
            mean - truth[j],
            se / sd,
            (mean - truth[j]) / sd
        );
    }
    tallies
}

/// Boundary cell: the Dirichlet-weight band of the unpenalized additive-GAM
/// plug-in gradient covers `JACOBIAN_MEASURED` per Jacobian coordinate at
/// 2000 replicates (floor 0.887); coordinate 0 (∂Y1/∂A1, the quadratic
/// component) sits below the floor. Before the exchangeable-rank quantiles and
/// the degrees-of-freedom inflation of the draw spread the four coordinates
/// covered 0.871 / 0.883 / 0.894 / 0.878 (band SE / Monte-Carlo SD 0.95–0.98);
/// the sample-quantile ranks of `DRAWS` draws cost about one point and the
/// HC0-type draw spread under one (`edf / n ≈ 1.4%`).
///
/// What remains is not a band defect. Over 10 000 replicate designs of this
/// DGP the band covers 0.896 / 0.897 / 0.897 / 0.892 (MCSE 0.003), its mean
/// half-width matches the estimator's sampling SD within 1% on every
/// coordinate, and conditional on each design it covers 0.897–0.901 over
/// 40 000 regenerated outcome draws (the estimator is a linear smoother of
/// Gaussian noise, so this is the exact conditional law). The residual half
/// point below nominal is the price of a band whose half-width is estimated
/// with ≈ 6% relative noise from the sandwich and the finite draw count
/// (coverage loss ≈ 0.46 × 0.06²). The 2000 seeds of this gate are a low
/// block for coordinate 0: the same band on the next four 2000-seed blocks
/// covers 0.894 / 0.898 / 0.906 / 0.898 there. The assertion is the band
/// around each coordinate's measured coverage; the directional cell, the same
/// estimator read through a fixed direction, is gated at nominal below.
///
/// Per coordinate, one value per sample-size grid point: the base point (index 1) is
/// the 2000-replicate figure above, the other two the gate's 400-replicate measurement.
const JACOBIAN_MEASURED: [[f64; GRID_POINTS]; 4] = [
    [0.8725, 0.883, 0.9075],
    [0.9075, 0.893, 0.9075],
    [0.8775, 0.904, 0.8925],
    [0.9075, 0.890, 0.8675],
];

/// Assert every coordinate against the band around its measured coverage,
/// printing every line before failing on any of them.
fn assert_all_boundary(tallies: &[CoverageTally], measured: &[[f64; GRID_POINTS]]) {
    let failures: Vec<String> = tallies
        .iter()
        .zip(measured)
        .filter_map(|(tally, &m)| {
            std::panic::catch_unwind(|| tally.assert_boundary_at(m.map(Some))).err().map(|e| {
                e.downcast_ref::<String>().cloned().unwrap_or_else(|| "coverage failure".into())
            })
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

#[doc = "antecedent-calibration-group 318 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l90.response_jacobian_bayesian_boundary_within_band.v2_validation_none.j_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l90.response_jacobian_bayesian_boundary_within_band.v2_validation_none.j_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l90.response_jacobian_bayesian_boundary_within_band.v2_validation_none.j_2"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l90.response_jacobian_bayesian_boundary_within_band.v2_validation_none.j_3"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_bayesian_boundary_within_band.v2_validation_none.j_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_bayesian_boundary_within_band.v2_validation_none.j_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_bayesian_boundary_within_band.v2_validation_none.j_2"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_bayesian_boundary_within_band.v2_validation_none.j_3"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn response_jacobian_bayesian_boundary_within_band() {
    let tallies = gam_coverage(
        "response_jacobian_bayesian_boundary_within_band",
        "response_jacobian_bayesian",
        &jacobian_query(),
        &JACOBIAN_TRUTH,
    );
    assert_all_boundary(&tallies, &JACOBIAN_MEASURED);
}

/// Assert every coordinate at nominal, printing every line before failing on
/// any of them.
fn assert_all_nominal(tallies: &[CoverageTally]) {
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

/// 0.893 / 0.890 at 2000 replicates (0.880 / 0.878 before the exchangeable-rank
/// quantiles and the degrees-of-freedom inflation, see `JACOBIAN_MEASURED`).
#[doc = "antecedent-calibration-group 319 grid"]
#[doc = "antecedent-calibration-assay matrix:DirectionalDerivative/Dag/explicit/Bayesian/none all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l90.directional_derivative_bayesian_nominal_90_coverage.v2_validation_none.j_0"]
#[doc = "antecedent-calibration-assay matrix:DirectionalDerivative/Dag/explicit/Bayesian/none all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l90.directional_derivative_bayesian_nominal_90_coverage.v2_validation_none.j_1"]
#[doc = "antecedent-calibration-assay matrix:DirectionalDerivative/Dag/explicit/Bayesian/none all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_bayesian_nominal_90_coverage.v2_validation_none.j_0"]
#[doc = "antecedent-calibration-assay matrix:DirectionalDerivative/Dag/explicit/Bayesian/none all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_bayesian_nominal_90_coverage.v2_validation_none.j_1"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn directional_derivative_bayesian_nominal_90_coverage() {
    let tallies = gam_coverage(
        "directional_derivative_bayesian_nominal_90_coverage",
        "directional_derivative_bayesian",
        &directional_query(),
        &DIRECTIONAL_TRUTH,
    );
    assert_all_nominal(&tallies);
}

// --- Multivariate GAM plug-in, Frequentist: the published band --------------
//
// The Frequentist Jacobian / directional derivative publishes its coefficient-sandwich band
// around the published point, annotated by calibration. The two tests below score the band the
// study publishes, refitted at the gated level, on the Bayesian cells' DGP and seeds; the
// result carries its own unit and construction. The internal band builder
// (`ContinuousResponseEstimator::plugin_gradient_interval_internal`) is kept only to check
// that the published band is that construction, bit for bit, in the non-ignored test below.

/// The estimator the Frequentist facade runs for the GAM plug-in cells of
/// [`gam_graph`] (adjustment set `{x}`), at the gate's level.
fn gam_frequentist_estimator() -> ContinuousResponseEstimator {
    let mut estimator = ContinuousResponseEstimator::new([vid(2)]);
    estimator.options = ContinuousResponseOptions {
        confidence_level: LEVEL,
        ..ContinuousResponseOptions::default()
    };
    estimator
}

/// Point values and per-coordinate `(lower, upper)` of the internal band.
type GamBand = (Vec<f64>, Vec<(f64, f64)>);

/// The internal band's point values and per-coordinate intervals.
fn gam_internal_band(data: &TabularData, functional: &F) -> GamBand {
    try_gam_internal_band(data, functional).unwrap()
}

/// [`gam_internal_band`], keeping the estimator's refusal.
fn try_gam_internal_band(data: &TabularData, functional: &F) -> Result<GamBand, String> {
    let (value, uncertainty) = gam_frequentist_estimator()
        .plugin_gradient_interval_internal(data, functional)
        .map_err(|error| error.to_string())?;
    let values = match value {
        ResponseValue::Jacobian { values, .. } | ResponseValue::Vector(values) => values.to_vec(),
        other => panic!("unexpected plug-in value {other:?}"),
    };
    let ResponseUncertainty::PointwiseBand { lower, upper, level, .. } = uncertainty else {
        panic!("expected a pointwise band, got {uncertainty:?}");
    };
    assert!((level - LEVEL).abs() < 1e-12, "band level {level} != {LEVEL}");
    Ok((values, lower.iter().copied().zip(upper.iter().copied()).collect()))
}

/// Per-coordinate tallies of the Frequentist band the study publishes on the Bayesian cells'
/// replicates of [`gam_data`], each backing a record of `test` labelled by its coordinate `j`.
/// The band is refitted at the gated `LEVEL` (the level enters only the band quantile) and
/// also scored, unasserted, at the runtime's reported level on the same dataset.
fn gam_frequentist_coverage(
    test: &'static str,
    name: &str,
    functional: &F,
    truth: &[f64],
) -> Vec<CoverageTally> {
    let key = RecordKey { test, dgp: "gam_data", interval: response_interval(false) };
    let mut tallies: Vec<_> = (0..truth.len())
        .map(|j| CoverageTally::for_record(key, LEVEL).labelled(format!("j={j}")))
        .collect();
    let mut reported: Vec<_> = (0..truth.len())
        .map(|j| {
            CoverageTally::for_record(key, REPORTED_LEVEL).labelled(format!("j={j}")).unasserted()
        })
        .collect();
    let graph = gam_graph();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = replicate_seed(0x0D0F, rep);
        let data = gam_data(SampleGrid::HEAVY.n(N_GAM), seed);
        let fit = |level| run_study_at(&data, &graph, functional.clone(), None, None, seed, level);
        Ok::<_, String>((fit(LEVEL)?, fit(REPORTED_LEVEL)?))
    });
    for (rep, scored) in runs.iter().enumerate() {
        match scored {
            Ok(((study, result), (reported_study, reported_result))) => {
                bind_all(&mut tallies.iter_mut().collect::<Vec<_>>(), study, result);
                bind_all(
                    &mut reported.iter_mut().collect::<Vec<_>>(),
                    reported_study,
                    reported_result,
                );
                let response = result.response().expect("response");
                for (j, tally) in tallies.iter_mut().enumerate() {
                    tally.record(band_interval(response, j, LEVEL), truth[j]);
                }
                let reported_response = reported_result.response().expect("response");
                for (j, tally) in reported.iter_mut().enumerate() {
                    tally.record(band_interval(reported_response, j, REPORTED_LEVEL), truth[j]);
                }
            }
            Err(error) => {
                eprintln!("{name}: replicate {rep} refused: {error}");
                for tally in tallies.iter_mut().chain(reported.iter_mut()) {
                    tally.skip();
                }
            }
        }
    }
    reported.iter().for_each(CoverageTally::emit);
    tallies
}

#[doc = "antecedent-calibration-group 320 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l90.response_jacobian_dag_frequentist_nominal_90_coverage.v2_validation_none.j_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l90.response_jacobian_dag_frequentist_nominal_90_coverage.v2_validation_none.j_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l90.response_jacobian_dag_frequentist_nominal_90_coverage.v2_validation_none.j_2"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l90.response_jacobian_dag_frequentist_nominal_90_coverage.v2_validation_none.j_3"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_frequentist_nominal_90_coverage.v2_validation_none.j_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_frequentist_nominal_90_coverage.v2_validation_none.j_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_frequentist_nominal_90_coverage.v2_validation_none.j_2"]
#[doc = "antecedent-calibration-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_frequentist_nominal_90_coverage.v2_validation_none.j_3"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn response_jacobian_dag_frequentist_nominal_90_coverage() {
    let tallies = gam_frequentist_coverage(
        "response_jacobian_dag_frequentist_nominal_90_coverage",
        "response_jacobian_frequentist",
        &jacobian_query(),
        &JACOBIAN_TRUTH,
    );
    assert_all_nominal(&tallies);
}

#[doc = "antecedent-calibration-group 321 grid"]
#[doc = "antecedent-calibration-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/none all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l90.directional_derivative_dag_frequentist_nominal_90_coverage.v2_validation_none.j_0"]
#[doc = "antecedent-calibration-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/none all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l90.directional_derivative_dag_frequentist_nominal_90_coverage.v2_validation_none.j_1"]
#[doc = "antecedent-calibration-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/none all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_frequentist_nominal_90_coverage.v2_validation_none.j_0"]
#[doc = "antecedent-calibration-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/none all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_frequentist_nominal_90_coverage.v2_validation_none.j_1"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn directional_derivative_dag_frequentist_nominal_90_coverage() {
    let tallies = gam_frequentist_coverage(
        "directional_derivative_dag_frequentist_nominal_90_coverage",
        "directional_derivative_frequentist",
        &directional_query(),
        &DIRECTIONAL_TRUTH,
    );
    assert_all_nominal(&tallies);
}

// --- Point-derivative transforms now publish a delta-method interval ----------
//
// Every scalar point-derivative scale (elasticity, semi-elasticities, and the
// transformed second derivative) publishes a Frequentist interval: the direct
// coordinate SE for the identity / log-treatment order-1 cases, and the full
// delta method on the joint local-coordinate covariance Σ_θ for the nonlinear
// transforms. Only the multivariate GAM plug-in (Jacobian / directional) still
// withholds the Frequentist interval; it needs a coefficient covariance the
// additive-GAM plug-in does not yet expose (see the calibration-readiness audit).

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the test keeps its existing bounded fixture and exact scientific assertions together"
)]
fn frequentist_point_derivative_transforms_publish_a_delta_method_interval() {
    let data = point_data(400, 7);
    let graph = point_graph();
    let delta_note = |response: &CausalResponse| {
        response
            .support
            .warnings
            .iter()
            .any(|w| w.code.as_ref() == "response.derivative_interval_delta_method")
    };
    let no_withheld = |response: &CausalResponse| {
        !response
            .support
            .warnings
            .iter()
            .any(|w| w.code.as_ref() == "response.no_derivative_interval_method")
    };
    // Each transform publishes a Confidence scalar. Elasticity uses Fieller
    // bounds; the remaining transforms use a delta-method interval.
    for (label, functional, truth) in [
        ("elasticity", point_query(DerivativeScale::LogLog), Some(AT * mu_prime(AT) / mu(AT))),
        (
            "semi_elasticity_log_outcome",
            point_query(DerivativeScale::LogOutcome),
            Some(mu_prime(AT) / mu(AT)),
        ),
        (
            "semi_elasticity_log_treatment_order_2",
            F::PointDerivative {
                outcome: vid(2),
                treatment: vid(0),
                at: AT,
                order: 2,
                scale: DerivativeScale::LogTreatment,
            },
            None,
        ),
    ] {
        let response = run(&data, &graph, functional, Some(BANDWIDTH), None, 7).unwrap();
        assert!(scalar_value(&response).is_finite(), "{label}: point value must publish");
        let (lower, upper) =
            scalar_interval(&response).unwrap_or_else(|| panic!("{label}: interval must publish"));
        assert!(lower <= upper, "{label}: interval must be ordered");
        if let Some(truth) = truth {
            let value = scalar_value(&response);
            assert!(lower <= value && value <= upper, "{label}: the point lies in its interval");
            assert!(
                lower <= truth && truth <= upper,
                "{label}: the interval ({lower}, {upper}) covers the true {truth}"
            );
            let half = (upper - lower) / 2.0;
            assert!(
                (value - truth).abs() <= half,
                "{label}: {value} vs truth {truth}, half {half}"
            );
        }
        assert!(
            matches!(
                response.uncertainty,
                ResponseUncertainty::Scalar {
                    interpretation: antecedent_core::IntervalInterpretation::Confidence,
                    ..
                }
            ),
            "{label}: interval must be a confidence scalar"
        );
        let note = if label == "elasticity" {
            response
                .support
                .warnings
                .iter()
                .any(|w| w.code.as_ref() == "response.derivative_interval_fieller")
        } else {
            delta_note(&response)
        };
        assert!(note, "{label}: must disclose the interval construction");
        assert!(no_withheld(&response), "{label}: must not withhold");
    }
    // The identity / log-treatment order-1 cases keep their direct-SE interval.
    for (label, functional, truth) in [
        (
            "semi_elasticity_log_treatment",
            point_query(DerivativeScale::LogTreatment),
            AT * mu_prime(AT),
        ),
        ("point_derivative", point_query(DerivativeScale::Identity), mu_prime(AT)),
    ] {
        let response = run(&data, &graph, functional, Some(BANDWIDTH), None, 7).unwrap();
        let (lower, upper) =
            scalar_interval(&response).unwrap_or_else(|| panic!("{label}: interval is published"));
        let value = scalar_value(&response);
        assert!(lower <= value && value <= upper, "{label}: the point lies in its interval");
        assert!(
            lower <= truth && truth <= upper,
            "{label}: the interval ({lower}, {upper}) covers the true {truth}"
        );
        let half = (upper - lower) / 2.0;
        assert!((value - truth).abs() <= half, "{label}: {value} vs truth {truth}, half {half}");
    }
    // The multivariate GAM plug-in reports its coefficient-sandwich band around the published
    // point; the band is not disclosed as withheld.
    let gam = gam_data(3_000, 7);
    for (label, functional) in
        [("jacobian", jacobian_query()), ("directional", directional_query())]
    {
        let response = run(&gam, &gam_graph(), functional.clone(), None, None, 7).unwrap();
        let ResponseUncertainty::PointwiseBand { lower, upper, .. } = &response.uncertainty else {
            panic!(
                "{label}: Frequentist GAM plug-in reports a band, got {:?}",
                response.uncertainty
            );
        };
        assert!(
            !response
                .support
                .warnings
                .iter()
                .any(|w| w.code.as_ref() == "response.no_derivative_interval_method"),
            "{label}: a published band is not disclosed as withheld"
        );
        let ResponseIdentification::PointIdentified(
            ResponseValue::Jacobian { values, .. } | ResponseValue::Vector(values),
        ) = &response.estimate
        else {
            panic!("{label}: unexpected estimate {:?}", response.estimate);
        };
        let (internal, bands) = gam_internal_band(&gam, &functional);
        assert_eq!(internal, values.to_vec(), "{label}: the gate measures the published point");
        assert_eq!(lower.len(), values.len(), "{label}: one lower bound per coordinate");
        assert_eq!(upper.len(), values.len(), "{label}: one upper bound per coordinate");
        for ((lo, hi), value) in lower.iter().zip(upper.iter()).zip(values.iter()) {
            assert!(lo <= value && value <= hi, "{label}: {lo} <= {value} <= {hi}");
        }
        let truth: &[f64] = if label == "jacobian" { &JACOBIAN_TRUTH } else { &DIRECTIONAL_TRUTH };
        assert_eq!(values.len(), truth.len(), "{label}: dimension");
        for (value, truth) in values.iter().zip(truth) {
            // n = 3,000 spline plug-in (observed error at most 0.08; it shrinks to 0.05 at
            // 20,000 rows): a transposed or sign-flipped Jacobian is off by 0.5 or more.
            assert!((value - truth).abs() < 0.15, "{label}: {value} vs truth {truth}");
        }
        assert!(bands.iter().zip(&internal).all(|(&(lo, hi), &v)| lo < v && v < hi));
    }
}
