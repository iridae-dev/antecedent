//! Engineering tests of the surface `static_measurement.rs` covers. `static_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use std::sync::Arc;

use antecedent::{
    BayesianConfig, EstimatorId, InferenceMode, RefuteSuite, Study, StudyBuilder, StudyResult,
};
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, Intervention, MediationContrast,
    MediationQuery, ResponseFunctional, ResponseIdentification, ResponseQuery, ResponseUncertainty,
    ResponseValue, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::{Cpdag, Dag, DenseNodeId};

use common::measurement::{
    CoverageTally, REPORTED_LEVEL, RecordKey, Z90, Z95, gaussian, grid_n, normal_interval,
    quantile_interval,
};
use common::measurement_bind::{bind, constructions};
// The laws this suite shares with the `calibration_*` suites live in one owner, so the
// two measurements of a cell cannot silently diverge.
use common::static_dgp::{counterfactual_data, distribution_data, path_data, table, two_path_data};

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

/// Posterior equal-tailed interval of the effect column at `level`.
fn posterior_interval_at(result: &StudyResult, level: f64) -> Option<(f64, f64)> {
    let posterior = result.posterior.as_ref()?;
    let col = posterior.effect_column()?;
    quantile_interval(posterior.draws.column(col).ok()?, level)
}

// ======================================================================
// Static responses on a Dag
// ======================================================================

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

// ------------------------------------------------------------ cell.aipw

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

/// Two identified completions that disagree (see [`class_response_data`]).
fn disagreeing_cpdag() -> Cpdag {
    let mut g = Cpdag::with_variables(4);
    g.insert_directed(d(2), d(1)).unwrap();
    g.insert_directed(d(0), d(1)).unwrap();
    g.insert_undirected(d(2), d(0)).unwrap();
    g
}

/// Disagreeing completions publish the completion identified set `[a, (1+κ)a]`
/// with no band, and no stray scalar SE for an unreported mixture.
#[test]
fn class_response_cpdag_disagreeing_completions_publish_unbanded_identified_set() {
    for query in [level_query(1.0), curve_query()] {
        let result = run_response(
            class_response_data(grid_n(500), 7),
            disagreeing_cpdag(),
            query,
            InferenceMode::Frequentist,
            Some(response_options(None)),
            None,
            7,
        )
        .expect("class response runs");
        let response = result.response().unwrap();
        assert!(
            matches!(
                response.estimate,
                ResponseIdentification::PartiallyIdentified(ResponseValue::Envelope(_))
            ),
            "{:?}",
            response.estimate
        );
        assert!(matches!(response.uncertainty, ResponseUncertainty::None));
        assert!(!result.estimate().as_effect().unwrap().ate.is_finite());
        assert!(
            !result.estimate().as_effect().unwrap().se_analytic().is_finite(),
            "no SE may be attached to an unreported mixture: se={}",
            result.estimate().as_effect().unwrap().se_analytic()
        );
        assert!(result.estimate().as_effect().unwrap().joint.covariance.is_none());
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.code.as_ref() == "estimate.envelope.response_identified_set_unbanded")
        );
        let mixture = result.structural_response.as_ref().unwrap();
        assert_eq!(mixture.atoms.iter().filter(|atom| atom.value.is_some()).count(), 2);
    }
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

/// One replicate of the contrast design: the Total, Direct and Mediated queries
/// execute separately on one dataset (one content digest), report the interval
/// the design scores, and bind to three distinct records at the reported level.
#[test]
fn mediation_contrasts_bind_separate_records_on_one_dataset() {
    let seed = 41;
    let data = mediation_data(grid_n(400), 0.0, seed);
    let digest = data.storage().content_digest();
    assert_eq!(
        digest,
        mediation_data(grid_n(400), 0.0, seed).storage().content_digest(),
        "the generator is deterministic in its seed, so a re-draw is the same dataset"
    );
    for bayesian in [false, true] {
        let key = RecordKey {
            test: "mediation_contrasts_fixture",
            dgp: "mediation_data",
            interval: if bayesian { "posterior_quantile" } else { "bootstrap_se" },
        };
        let mut ids = Vec::new();
        for (label, contrast) in [
            ("total", MediationContrast::Total),
            ("direct", MediationContrast::Direct),
            ("mediated", MediationContrast::Mediated),
        ] {
            let inference = if bayesian { bayes() } else { InferenceMode::Frequentist };
            let (study, result) =
                run_mediation_study_on(data.clone(), 0.0, contrast, inference, seed)
                    .expect("the contrast executes");
            let (construction, _, _) = constructions(&study.inspect().expect("inspect"), &result)
                .into_iter()
                .find(|(construction, _, _)| construction.interval_method == key.interval)
                .expect("the contrast reports the scored interval");
            assert!(
                construction.functional.starts_with(label),
                "{label}: bound under {}",
                construction.functional
            );
            assert!((construction.reported_level - REPORTED_LEVEL).abs() < 1e-12);
            let interval = mediation_interval_at(&result, bayesian, REPORTED_LEVEL)
                .expect("the contrast reports an interval");
            // Coverage of these intervals over repeated samples is measured by the mediation
            // coverage tests of `static_measurement.rs` (`mediation_nde_*`, `mediation_nie_*`).
            assert!(interval.0.is_finite() && interval.0 < interval.1);
            let mut tally = CoverageTally::for_record(key, REPORTED_LEVEL).labelled(label);
            bind(&mut tally, &study, &result);
            ids.push(tally.record_id().expect("a bound tally has an id"));
        }
        let distinct: std::collections::HashSet<_> = ids.iter().collect();
        assert_eq!(distinct.len(), 3, "three contrasts, three records: {ids:?}");
        assert!(ids.iter().all(|id| id.contains(".l95.")), "{ids:?}");
    }
}

// ======================================================================
// Path-specific effect (discrete functional.effect)
// ======================================================================

// ======================================================================
// Interventional distribution near 0 and 1
// ======================================================================

// ======================================================================
// Counterfactual (Bayesian mechanism-refit posterior of the mean ITE)
// ======================================================================

// ======================================================================
// Bayesian.gcomp AverageEffect under a misspecified outcome
// ======================================================================

/// Drift pin on every law this suite shares with the `calibration_*` suites.
///
/// These digests were measured on the data these generators produce, and the
/// `assurance/measurement/records.toml` rows that cite these DGPs were measured on
/// the same data. An edit to one of the laws in `common::static_dgp` — a
/// coefficient, the draw order, the column order — moves every one of those
/// rows, so it has to be a deliberate change that re-measures them rather than
/// a passing tidy-up. Not `#[ignore]`: it generates 64 rows and runs on every
/// PR, unlike the gated tests it protects.
#[test]
fn shared_laws_generate_the_data_the_records_were_measured_on() {
    use common::static_dgp::digest;
    const SEED: u64 = 0x19A0_0000;
    let measured = [
        digest(&path_data(64, SEED)),
        digest(&two_path_data(64, SEED)),
        digest(&distribution_data(64, 0.9, SEED)),
        digest(&counterfactual_data(64, SEED)),
        digest(&common::static_dgp::response_data(64, SEED)),
    ];
    assert_eq!(
        measured,
        [
            7_285_740_247_627_977_253,
            3_628_430_532_996_216_613,
            18_261_012_539_529_876_005,
            5_756_928_795_141_031_193,
            4_860_295_311_701_183_034,
        ],
        "a shared DGP changed; re-measure every coverage record citing it"
    );
}
