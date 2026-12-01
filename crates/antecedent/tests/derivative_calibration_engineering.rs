//! Engineering tests of the surface `derivative_calibration.rs` covers. `derivative_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use std::sync::Arc;

use antecedent::{InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    CausalQuery, CausalResponse, DerivativeScale, ExecutionContext,
    ResponseFunctional as F, ResponseIdentification, ResponseQuery, ResponseUncertainty,
    ResponseValue, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::{ContinuousResponseEstimator, ContinuousResponseOptions};
use antecedent_graph::{Dag, DenseNodeId};
use common::calibration::gaussian;

const LEVEL: f64 = 0.9;
/// Caller bandwidth: close to the MSE-optimal local-quadratic first-derivative
/// bandwidth for this DGP at `N_POINT` (≈ 0.34), i.e. the bandwidth a careful
/// user would pick, and the one the known-truth fixture uses.
const BANDWIDTH: f64 = 0.35;
const AT: f64 = 0.5;

fn vid(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// Structural mean `m(a) = E[Y | do(A = a)] = 5 + 2 sin a` (E[X] = 0).
fn mu(a: f64) -> f64 {
    5.0 + 2.0 * a.sin()
}

fn mu_prime(a: f64) -> f64 {
    2.0 * a.cos()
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

// --- Average derivative -----------------------------------------------------

// --- Point derivative and its scales -----------------------------------------

// --- Frequentist elasticity on a DAG (Fieller analytic interval) ---------------

// --- Multivariate GAM plug-in (Bayesian publishes a pointwise band) ----------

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
