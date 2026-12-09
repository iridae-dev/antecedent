//! Known-truth evidence for derivatives over a graph posterior of Cpdag, Pag and latent-confounded
//! Admg atoms, at validation none, cheap and full.
//!
//! The data are the confounded linear law of
//! `assurance/verification/conformance/response/class_derivative_states/expected.json`: the observed confounder `z` of
//! the treatment `a` and the outcomes makes the structural derivative the coefficient of `a` in the
//! regression on `(1, a, z)`, which the fixture's reference solves in exact rational arithmetic.
//! Every derivative coordinate is built under both structure routes, both inference modes and the
//! three validation suites; each run executes from the prepared study with the builder dropped.
//! The published value is compared with the fixture (not the confounded slope), the refuter states
//! (support, the finite difference of the identified levels, whole-procedure resampling stability,
//! Bayesian predictive checks and prior sensitivity) are checked against it, and the planted
//! violation the fixture declares (an evaluation point beyond the observed treatment range) must
//! be detected.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "test scaffolding builds small fixtures and one scenario is kept in one body"
)]

use std::sync::Arc;

use antecedent::support::CellStatus;
use antecedent::{BayesianConfig, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    CausalQuery, DerivativeScale, DerivativeWeighting, ExecutionContext, ResponseFunctional as F,
    ResponseIdentification, ResponseQuery, ResponseValue, VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::{
    GraphPosterior, GraphPosteriorAtomKind, SamplingSummary, adjacency_mask_from_admg, set_edge,
};
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::{Admg, DenseNodeId};
use antecedent_prob::InferenceDiagnostics;
use serde_json::Value;

/// Whether `error` is the thin-window refusal of a local response fit: an off-support point
/// whose kernel window holds too little weight for the residual scale to be estimable.
fn is_thin_local_window(error: &antecedent::CausalError) -> bool {
    use antecedent::CausalError;
    use antecedent_validate::ValidationError;
    match error.peeled() {
        CausalError::Estimate(inner)
        | CausalError::Validate(ValidationError::Estimation(inner)) => matches!(
            inner,
            antecedent_estimate::EstimationError::Stats(
                antecedent_stats::StatsError::InsufficientLocalWeight { .. }
            )
        ),
        _ => false,
    }
}

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/class_derivative_states/expected.json"
    ))
    .expect("class_derivative_states fixture parses")
}

fn number(document: &Value, key: &str) -> f64 {
    document[key].as_f64().unwrap_or_else(|| panic!("fixture lacks number `{key}`"))
}

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

const N: usize = 800;

/// Columns `a, z, y, r, v, w` (indices 0..=5).
///
/// `r` is an exogenous cause of `a`; `w` is exogenous to `z`; a latent `l` moves both `w` and
/// `y`. `z = cos(.41 i) + .5 w`, `a = 2 + .6 z + .5 r + sin(.71 i) + .2 cos(.13 i)`,
/// `y = 5 + 2 a + 3 z + .7 l + e`, `v = 1 + .25 a - 1.5 z + e`.
struct Fixture {
    a: Vec<f64>,
    z: Vec<f64>,
    y: Vec<f64>,
    r: Vec<f64>,
    v: Vec<f64>,
    w: Vec<f64>,
}

impl Fixture {
    /// The fixture's noise: twelve uniforms of one 64-bit LCG stream minus six, drawn for `y`
    /// then `v` on each row.
    fn new() -> Self {
        let mut state = 20_240_607_u64;
        let mut gauss = || {
            let mut sum = 0.0;
            for _ in 0..12 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                sum += (state >> 11) as f64 / 9_007_199_254_740_992.0;
            }
            sum - 6.0
        };
        let mut f = Self {
            a: Vec::new(),
            z: Vec::new(),
            y: Vec::new(),
            r: Vec::new(),
            v: Vec::new(),
            w: Vec::new(),
        };
        for i in 0..N {
            let t = i as f64;
            let latent = (t * 0.77 + 2.0).cos();
            let w = (t * 1.7 + 0.3).sin() + 0.8 * latent;
            let r = (t * 0.29 + 1.0).sin();
            let z = (t * 0.41).cos() + 0.5 * w;
            let a = 2.0 + 0.6 * z + 0.5 * r + (t * 0.71).sin() + 0.2 * (t * 0.13).cos();
            let y = 5.0 + 2.0 * a + 3.0 * z + 0.7 * latent + 0.5 * gauss();
            let v = 1.0 + 0.25 * a - 1.5 * z + 0.5 * gauss();
            f.a.push(a);
            f.z.push(z);
            f.y.push(y);
            f.r.push(r);
            f.v.push(v);
            f.w.push(w);
        }
        f
    }

    fn data(&self) -> TabularData {
        TabularData::from_f64_columns([
            ("a", self.a.as_slice()),
            ("z", self.z.as_slice()),
            ("y", self.y.as_slice()),
            ("r", self.r.as_slice()),
            ("v", self.v.as_slice()),
            ("w", self.w.as_slice()),
        ])
        .unwrap()
    }
}

/// Which structure carries the query.
#[derive(Clone, Copy, Debug)]
enum Structure {
    Cpdag,
    Pag,
    Admg,
    TemporalAdmg,
}

/// Edges of the class `r -> a <- z`, `a -> y`, `z -> y`, `a -> v`, `z -> v` over the columns
/// `a, z, y, r, v, w` (a v-structure, so every edge is compelled and the class has one completion).
const CLASS_EDGES: [(usize, usize); 6] = [(3, 0), (1, 0), (0, 2), (1, 2), (0, 4), (1, 4)];

/// The same edges plus `w -> z` and a latent common cause of `w` and `y` (`w <-> y`).
#[allow(
    clippy::cast_sign_loss,
    reason = "the test keeps its existing bounded fixture and exact scientific assertions together"
)]
fn admg() -> Admg {
    let mut g = Admg::with_variables(6);
    for (from, to) in [(3, 0), (1, 0), (0, 2), (1, 2), (0, 4), (1, 4), (5, 1)] {
        g.insert_directed(d(from as u32), d(to as u32)).unwrap();
    }
    g.insert_bidirected(d(5), d(2)).unwrap();
    g
}

fn posterior(structure: Structure) -> GraphPosterior {
    let class_mask =
        CLASS_EDGES.iter().fold(0_u64, |mask, &(from, to)| set_edge(mask, 6, from, to, true));
    let (mask, kind) = match structure {
        Structure::Cpdag => (class_mask, GraphPosteriorAtomKind::Cpdag),
        Structure::Pag => (class_mask, GraphPosteriorAtomKind::Pag),
        Structure::Admg => {
            (adjacency_mask_from_admg(&admg()).unwrap(), GraphPosteriorAtomKind::Admg)
        }
        Structure::TemporalAdmg => {
            (adjacency_mask_from_admg(&admg()).unwrap(), GraphPosteriorAtomKind::TemporalAdmg)
        }
    };
    GraphPosterior::from_atoms(
        6,
        vec![1.0],
        vec![mask],
        vec![0.0; 36],
        vec![0.0; 36],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("class_graph_posterior_derivative"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(kind)
}

fn study(
    data: &TabularData,
    structure: Structure,
    functional: &F,
    inference: InferenceMode,
    suite: RefuteSuite,
) -> antecedent::StudyBuilder {
    Study::tabular(data.clone())
        .graph_posterior(posterior(structure))
        .query(CausalQuery::Response(ResponseQuery::new(functional.clone())))
        .response_options(ContinuousResponseOptions {
            bandwidth: Some(0.35),
            ..ContinuousResponseOptions::default()
        })
        .inference(inference)
        .refute(suite)
        .bootstrap_replicates(12)
}

fn published(result: &StudyResult, label: &str) -> Vec<f64> {
    let ResponseIdentification::PointIdentified(value) = &result.response().unwrap().estimate
    else {
        panic!("{label}: the response is not point identified");
    };
    match value {
        ResponseValue::Scalar(x) => vec![*x],
        ResponseValue::Jacobian { values, .. } | ResponseValue::Vector(values) => values.to_vec(),
        other => panic!("{label}: unexpected payload {other:?}"),
    }
}

fn expected_estimator(key: &str) -> &'static str {
    match key {
        "average" => "response.riesz_ade",
        "jacobian" | "directional" => "response.gam_derivative",
        _ => "response.kennedy_dr",
    }
}

fn report<'a>(
    result: &'a StudyResult,
    name: &str,
) -> Option<&'a antecedent_validate::RefutationReport> {
    result.refutations.iter().find(|report| report.refuter.as_ref() == name)
}

fn point(scale: DerivativeScale, at: f64) -> F {
    F::PointDerivative { outcome: v(2), treatment: v(0), at, order: 1, scale }
}

fn ids(xs: &[u32]) -> Arc<[VariableId]> {
    xs.iter().map(|&x| v(x)).collect()
}

/// Every functional with the reference values the fixture implies, and whether the unit-step
/// difference of the identified levels applies (an identity-scale or observed-weight first
/// derivative).
fn cases(pin: &Value, at: f64) -> Vec<(&'static str, F, Vec<f64>, bool)> {
    let slope = number(pin, "slope_y");
    vec![
        ("point", point(DerivativeScale::Identity, at), vec![slope], true),
        ("elasticity", point(DerivativeScale::LogLog, at), vec![number(pin, "elasticity")], true),
        (
            "semi_treatment",
            point(DerivativeScale::LogTreatment, at),
            vec![number(pin, "semi_treatment")],
            true,
        ),
        (
            "semi_outcome",
            point(DerivativeScale::LogOutcome, at),
            vec![number(pin, "semi_outcome")],
            true,
        ),
        (
            "average",
            F::AverageDerivative {
                outcome: v(2),
                treatment: v(0),
                weighting: DerivativeWeighting::Observed,
            },
            vec![slope],
            true,
        ),
        (
            "jacobian",
            F::Jacobian {
                outcomes: ids(&[2, 4]),
                treatments: ids(&[0]),
                at: Arc::from([at]),
                scale: DerivativeScale::Identity,
            },
            vec![slope, number(pin, "slope_v")],
            false,
        ),
        (
            "directional",
            F::DirectionalDerivative {
                outcomes: ids(&[2, 4]),
                treatments: ids(&[0]),
                at: Arc::from([at]),
                direction: Arc::from([1.0]),
            },
            vec![slope, number(pin, "slope_v")],
            false,
        ),
    ]
}

/// Independent check previously cited by the claim of matrix
/// `AverageDerivative/Admg/graph_posterior/Bayesian/cheap`, matrix
/// `AverageDerivative/Admg/graph_posterior/Bayesian/full`, matrix
/// `AverageDerivative/Admg/graph_posterior/Bayesian/none`, matrix
/// `AverageDerivative/Admg/graph_posterior/Frequentist/cheap`, matrix
/// `AverageDerivative/Admg/graph_posterior/Frequentist/full`, matrix
/// `AverageDerivative/Admg/graph_posterior/Frequentist/none` and 138 more; kept a scientific row
/// after the per-unit citation fields were removed.
#[test]
fn class_graph_posterior_derivative_routes_and_refuter_states_known_truth() {
    let pin = fixture();
    let data = Fixture::new().data();
    let band = number(&pin, "value_relative_tolerance");
    let confounded = number(&pin, "naive_y");
    for structure in [Structure::Cpdag, Structure::Pag, Structure::Admg, Structure::TemporalAdmg] {
        for (key, functional, truths, has_difference) in cases(&pin, number(&pin, "at")) {
            for bayesian in [false, true] {
                for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
                    let label = format!("{structure:?} {key} bayesian={bayesian} {suite:?}");
                    let inference = if bayesian {
                        InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(99))
                    } else {
                        InferenceMode::Frequentist
                    };
                    let builder = study(&data, structure, &functional, inference, suite)
                        .build()
                        .unwrap_or_else(|e| panic!("{label}: {e}"));
                    assert_eq!(builder.support_status(), Some(CellStatus::Supported), "{label}");
                    let context = ExecutionContext::for_tests(824);
                    let prepared =
                        builder.prepare(&context).unwrap_or_else(|e| panic!("{label}: {e:?}"));
                    assert!(
                        !prepared.retained_operation().name().is_empty(),
                        "{label}: the prepared study retains no operation"
                    );
                    drop(builder);
                    let result = prepared
                        .estimate(&data, &context)
                        .unwrap_or_else(|e| panic!("{label}: {e:?}"));
                    assert_eq!(result.support_status(), Some(CellStatus::Supported), "{label}");
                    assert_eq!(
                        result.logical_plan.estimator.as_deref(),
                        Some(expected_estimator(key)),
                        "{label}"
                    );
                    let values = published(&result, &label);
                    assert_eq!(values.len(), truths.len(), "{label}");
                    for (value, truth) in values.iter().zip(&truths) {
                        assert!(
                            (value - truth).abs() <= (band * truth.abs()).max(0.15),
                            "{label}: published {value} vs fixture {truth}"
                        );
                    }
                    if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                        antecedent::evidence_unit!("matrix", &unit.record_id());
                    }
                    if key == "point" || key == "average" {
                        assert!((values[0] - confounded).abs() > 0.3, "{label}");
                    }
                    if suite == RefuteSuite::None {
                        assert!(result.refutations.is_empty(), "{label}");
                        continue;
                    }
                    assert!(
                        report(&result, "derivative.support").is_some_and(|r| r.passed),
                        "{label}"
                    );
                    let difference = report(&result, "derivative.finite_difference");
                    assert_eq!(difference.is_some(), has_difference, "{label}");
                    if let Some(difference) = difference {
                        assert!(difference.passed, "{label}: {:?}", difference.failure_condition);
                        assert!(
                            (difference.refuted_ate - truths[0]).abs()
                                <= number(&pin, "finite_difference_relative_tolerance")
                                    * truths[0].abs(),
                            "{label}: finite difference {} vs fixture {}",
                            difference.refuted_ate,
                            truths[0]
                        );
                    }
                    let stability = report(&result, "derivative.bootstrap_stability");
                    assert_eq!(stability.is_some(), suite == RefuteSuite::Full, "{label}");
                    if let Some(stability) = stability {
                        assert!(stability.passed && stability.replicates >= 2, "{label}");
                    }
                    if bayesian {
                        let posterior = report(&result, "posterior_predictive")
                            .unwrap_or_else(|| panic!("{label}: no posterior predictive check"));
                        assert!(posterior.passed, "{label}: {:?}", posterior.failure_condition);
                        // The prior predictive check may only fail by reporting that the weakly
                        // informative default prior is diffuse relative to the data, which its own
                        // message calls a statement about the prior.
                        let prior = report(&result, "prior_predictive")
                            .unwrap_or_else(|| panic!("{label}: no prior predictive check"));
                        // Each atom's own prior check may fail only by its dispersion, and only
                        // with the prior spread above the observed spread (a statement about the
                        // prior); a mixed verdict fails when any atom's does.
                        let prior_checks: Vec<_> = result
                            .predictive_checks
                            .iter()
                            .filter(|check| {
                                check.kind == antecedent::validate::PredictiveCheckKind::Prior
                            })
                            .collect();
                        assert!(!prior_checks.is_empty(), "{label}: no prior predictive summary");
                        for check in prior_checks {
                            assert!(
                                check.p_value >= 0.05
                                    && (check.dispersion_p_value >= 0.05
                                        || check.dispersion_tails[0] <= check.dispersion_tails[1]),
                                "{label}: {:?}",
                                prior.failure_condition
                            );
                        }
                        // A derivative's posterior is a Rubin Bayesian bootstrap that reads no prior: no
                        // prior-sensitivity refit runs, and a full suite reports the check not applicable.
                        assert!(report(&result, "prior_sensitivity").is_none(), "{label}");
                        assert_eq!(
                            prior_sensitivity_not_applicable(&result),
                            suite == RefuteSuite::Full,
                            "{label}"
                        );
                    }
                }
            }
        }
    }
}

/// Class graph-posterior derivative: clean fixture passes and a planted off-support point is
/// detected.
#[test]
fn class_graph_posterior_derivative_planted_off_support_point_is_detected() {
    let pin = fixture();
    let data = Fixture::new().data();
    let clean = cases(&pin, number(&pin, "at")).remove(0).1;
    let planted = cases(&pin, number(&pin, "off_support_at")).remove(0).1;
    for structure in [Structure::Cpdag, Structure::Pag, Structure::Admg, Structure::TemporalAdmg] {
        for bayesian in [false, true] {
            for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
                let label = format!("{structure:?} bayesian={bayesian} {suite:?}");
                let run = |functional: &F| {
                    let inference = if bayesian {
                        InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(24))
                    } else {
                        InferenceMode::Frequentist
                    };
                    study(&data, structure, functional, inference, suite)
                        .build()
                        .unwrap()
                        .run(&ExecutionContext::for_tests(825))
                };
                let clean_result = run(&clean).unwrap_or_else(|e| panic!("{label}: {e}"));
                assert!(
                    report(&clean_result, "derivative.support").is_some_and(|r| r.passed),
                    "{label}"
                );
                if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = clean_result.unit() {
                    antecedent::evidence_unit!("matrix", &unit.record_id());
                }
                match run(&planted) {
                    Ok(result) => {
                        let support =
                            report(&result, "derivative.support").expect("support report");
                        assert!(!support.passed, "{label}: off-support point not detected");
                    }
                    Err(error) => assert!(
                        is_thin_local_window(&error)
                            || matches!(
                                error.peeled(),
                                antecedent::CausalError::NotIdentified { .. }
                            ),
                        "{label}: {error}"
                    ),
                }
            }
        }
    }
}

/// Whether the run reported prior sensitivity not applicable because the posterior reads no
/// prior.
fn prior_sensitivity_not_applicable(result: &antecedent::StudyResult) -> bool {
    result.diagnostics.iter().any(|d| {
        d.code.as_ref() == "refute.validator.not_applicable"
            && d.fields
                .iter()
                .any(|(k, v)| k.as_ref() == "reason" && v.as_ref() == "estimator_reads_no_prior")
    })
}
