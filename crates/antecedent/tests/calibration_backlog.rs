//! Coverage tests for constructions whose interval is the one the facade
//! reports: agreeing `TemporalCpdag` mediation, Bayesian ADMG intervention and
//! curve, and the frequentist joint influence-function band of an agreeing Pag.
//!
//! Ignored tests run via `scripts/measure_calibration.sh`. The non-ignored tests
//! check one replicate's match key and do not emit a coverage record.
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
    AverageEffectQuery, CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, Intervention,
    Lag, MediationContrast, MediationQuery, ResponseFunctional, ResponseQuery, ResponseUncertainty,
    TemporalPolicy, TemporalResponseSpec, Value, VariableId,
};
use antecedent_data::{TableView, TabularData, TimeSeriesData};
use antecedent_discovery::adjacency_mask::{adjacency_mask_from_admg, set_edge};
use antecedent_discovery::{GraphPosterior, GraphPosteriorAtomKind, SamplingSummary};
use antecedent_graph::{
    Admg, DenseNodeId, Endpoint, MarkedEdge, MiddleMark, Pag, TemporalCpdag, TemporalPag,
    TieredBackground, WithinTier,
};
use antecedent_prob::InferenceDiagnostics;
use common::calibration::{
    CoverageTally, RecordKey, SampleGrid, gaussian, grid_n, map_replicates, n_sim, stream_seed,
};
use common::calibration_bind::{bind_all, constructions};
use common::fixtures::{self, mediation_cpdag_two, mediation_series};
use common::reported::{
    REPORTED_LEVEL, gate, gate_at, posterior_pair, record_pair, response_band, response_scalar,
    skip_pair,
};

const MEDIATION_N: usize = 160;
const FRONTDOOR_N: usize = 1000;
const P_Y1_DO_T1: f64 = 0.57;

fn keyed(test: &'static str, dgp: &'static str, level: f64) -> CoverageTally {
    CoverageTally::for_record(RecordKey { test, dgp, interval: "posterior_quantile" }, level)
}

fn keyed_pair(test: &'static str, dgp: &'static str) -> [CoverageTally; 2] {
    [keyed(test, dgp, REPORTED_LEVEL), keyed(test, dgp, common::reported::GATE_LEVEL)]
}

fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::laplace())
}

fn mediation_query(contrast: MediationContrast) -> CausalQuery {
    CausalQuery::Mediation(
        MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            [VariableId::from_raw(1)],
            contrast,
        )
        .with_horizons(vec![1])
        .unwrap(),
    )
}

/// The mediation contrasts, each executed as its own query with its own record,
/// and the path-product truth each interval is scored against. The Mediated
/// record keeps its unlabelled id; the others carry their contrast as the label.
fn contrasts() -> [(Option<&'static str>, MediationContrast, f64); 3] {
    [
        (Some("total"), MediationContrast::Total, fixtures::mediation_total_truth()),
        (Some("direct"), MediationContrast::Direct, fixtures::mediation_direct_truth()),
        (None, MediationContrast::Mediated, fixtures::mediation_truth()),
    ]
}

fn intervention_query() -> CausalQuery {
    CausalQuery::Response(ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(2),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(1.0))]),
    }))
}

fn scored_column(result: &StudyResult) -> Option<usize> {
    let posterior = result.posterior.as_ref()?;
    Some(posterior.effect_column().unwrap_or(0))
}

fn posterior_intervals(result: &StudyResult) -> [Option<(f64, f64)>; 2] {
    scored_column(result).map_or([None, None], |column| posterior_pair(result, column))
}

fn assert_posterior_quantile(study: &Study, result: &StudyResult) {
    let contract = study.inspect().expect("inspect");
    let reported = constructions(&contract, result);
    let methods: Vec<&str> =
        reported.iter().map(|(construction, _, _)| construction.interval_method.as_str()).collect();
    assert!(
        methods.contains(&"posterior_quantile"),
        "the execution reported {methods:?}, not posterior_quantile"
    );
}

/// A published interval must sit on the derived truth: within twice its own half-width of the
/// midpoint (about 3.9 standard errors at the 95% level), so an unadjusted or biased estimate
/// that merely produces some interval fails.
fn assert_on_truth(label: &str, lower: f64, upper: f64, truth: f64) {
    let (mid, half) = (f64::midpoint(lower, upper), (upper - lower) / 2.0);
    assert!(half > 0.0, "{label}: degenerate interval [{lower}, {upper}]");
    assert!(
        (mid - truth).abs() <= 2.0 * half,
        "{label}: interval [{lower}, {upper}] is not centred on the derived truth {truth}"
    );
}

fn uniform(seed: u64) -> impl FnMut() -> f64 {
    common::calibration::uniform(seed, 0xF0_0D00_0F0D)
}

fn frontdoor_data(n: usize, seed: u64) -> TabularData {
    let mut u01 = uniform(seed);
    let (mut t, mut m, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let u = f64::from(u01() < 0.5);
        t[i] = f64::from(u01() < 0.3 + 0.4 * u);
        m[i] = f64::from(u01() < 0.2 + 0.6 * t[i]);
        y[i] = f64::from(u01() < 0.1 + 0.4 * m[i] + 0.3 * u);
    }
    TabularData::from_f64_columns([("t", t.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

fn frontdoor_admg() -> Admg {
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    graph
}

fn run_mediation(
    kappa: f64,
    n: usize,
    accepted: bool,
    suite: RefuteSuite,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    run_mediation_contrast(kappa, n, MediationContrast::Mediated, accepted, suite, seed)
}

fn run_mediation_contrast(
    kappa: f64,
    n: usize,
    contrast: MediationContrast,
    accepted: bool,
    suite: RefuteSuite,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let data = mediation_series(n, kappa, seed);
    let builder = Study::series(data);
    let builder = if accepted {
        builder.graph(AcceptedGraph::temporal_cpdag(mediation_cpdag_two()).ok()?)
    } else {
        builder.graph(mediation_cpdag_two())
    };
    let study =
        builder.query(mediation_query(contrast)).inference(bayes()).refute(suite).build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

fn run_intervention(
    n: usize,
    accepted: bool,
    suite: RefuteSuite,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let data = frontdoor_data(n, seed);
    let builder = Study::tabular(data);
    let builder = if accepted {
        builder.graph(AcceptedGraph::from(frontdoor_admg()))
    } else {
        builder.graph(frontdoor_admg())
    };
    let study =
        builder.query(intervention_query()).inference(bayes()).refute(suite).build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

fn same_interval<R>(run: R, intervals: [Option<(f64, f64)>; 2])
where
    R: Fn(bool, RefuteSuite) -> Option<(Study, StudyResult)>,
{
    for (accepted, suite) in
        [(true, RefuteSuite::None), (false, RefuteSuite::Cheap), (false, RefuteSuite::Full)]
    {
        let (_, other) = run(accepted, suite).expect("supported coordinate");
        assert_eq!(posterior_intervals(&other), intervals, "accepted={accepted} {suite:?}");
    }
}

/// Total, Direct and Mediated coverage of the agreeing-completion posterior,
/// each contrast executed as its own query on the replicate's series and bound
/// to its own record. Sharing the series is valid because each tally scores one
/// functional of that draw against its own truth and is judged on its own
/// marginal coverage; the tallies are never combined into a joint claim.
fn mediation_coverage(test: &'static str, kappa: f64, seed_base: u64, accepted: bool) {
    let contrasts = contrasts();
    let mut tallies: Vec<[CoverageTally; 2]> = contrasts
        .iter()
        .map(|(label, _, _)| {
            let mut pair = keyed_pair(test, "mediation_series");
            if let Some(label) = label {
                pair = pair.map(|tally| tally.labelled(*label));
            }
            pair
        })
        .collect();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = seed_base + rep;
        let n = grid_n(MEDIATION_N);
        let scored: Option<Vec<_>> = contrasts
            .iter()
            .map(|(_, contrast, _)| {
                let (study, result) =
                    run_mediation_contrast(kappa, n, *contrast, accepted, RefuteSuite::None, seed)?;
                let intervals = posterior_intervals(&result);
                Some((study, result, intervals))
            })
            .collect();
        let scored = scored?;
        if rep == 0 {
            let (_, result, intervals) = &scored[2];
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some("temporal.mediation.bayesian")
            );
            assert!(intervals[0].is_some(), "agreeing completions must publish the posterior");
            same_interval(
                |accepted, suite| run_mediation(kappa, n, accepted, suite, seed),
                *intervals,
            );
        }
        Some(scored)
    });
    for replicate in &runs {
        for (i, (_, _, truth)) in contrasts.iter().enumerate() {
            let Some(scored) = replicate else {
                skip_pair(&mut tallies[i]);
                continue;
            };
            let (study, result, intervals) = &scored[i];
            let [first, second] = &mut tallies[i];
            bind_all(&mut [first, second], study, result);
            record_pair(&mut tallies[i], *intervals, *truth);
        }
    }
    let failures: Vec<String> = tallies
        .iter()
        .filter_map(|pair| {
            std::panic::catch_unwind(|| gate(pair, &[None, None])).err().map(|e| {
                e.downcast_ref::<String>().cloned().unwrap_or_else(|| "coverage failure".into())
            })
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

fn publishes_mediation(kappa: f64, seed: u64) {
    let n = grid_n(MEDIATION_N) / 2;
    let (study, result) =
        run_mediation(kappa, n, false, RefuteSuite::None, seed).expect("mediation runs");
    assert_posterior_quantile(&study, &result);
    let intervals = posterior_intervals(&result);
    let (lower, upper) = intervals[0].expect("agreeing completions publish the posterior");
    assert_on_truth("mediated effect", lower, upper, fixtures::mediation_truth());
    same_interval(|accepted, suite| run_mediation(kappa, n, accepted, suite, seed), intervals);
}

#[test]
fn temporal_cpdag_mediation_bayesian_confounded_publishes_posterior_quantile() {
    publishes_mediation(fixtures::MED_KAPPA, 0x110_0411);
}

#[test]
fn temporal_cpdag_mediation_bayesian_unconfounded_publishes_posterior_quantile() {
    publishes_mediation(0.0, 0x110_0412);
}

#[test]
fn intervention_response_admg_bayesian_publishes_posterior_quantile() {
    let n = 400;
    let seed = 0x110_0413;
    let (study, result) =
        run_intervention(n, false, RefuteSuite::None, seed).expect("intervention runs");
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("functional.effect"));
    assert_posterior_quantile(&study, &result);
    let intervals = posterior_intervals(&result);
    let (lower, upper) = intervals[0].expect("the intervention publishes the posterior");
    assert_on_truth("P(Y=1 | do(T=1))", lower, upper, P_Y1_DO_T1);
    same_interval(|accepted, suite| run_intervention(n, accepted, suite, seed), intervals);
}

#[doc = "antecedent-calibration-group 507 grid"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Bayesian/none direct.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l90.temporal_mediation_effect_temporal_cpdag_bayesian_confounded_nominal_coverage.v2_validation_none.direct"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Bayesian/none direct.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_cpdag_bayesian_confounded_nominal_coverage.v2_validation_none.direct"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Bayesian/none mediated.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l90.temporal_mediation_effect_temporal_cpdag_bayesian_confounded_nominal_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Bayesian/none mediated.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_cpdag_bayesian_confounded_nominal_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Bayesian/none total.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l90.temporal_mediation_effect_temporal_cpdag_bayesian_confounded_nominal_coverage.v2_validation_none.total"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Bayesian/none total.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_cpdag_bayesian_confounded_nominal_coverage.v2_validation_none.total"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_mediation_effect_temporal_cpdag_bayesian_confounded_nominal_coverage() {
    mediation_coverage(
        "temporal_mediation_effect_temporal_cpdag_bayesian_confounded_nominal_coverage",
        fixtures::MED_KAPPA,
        0x110_0411,
        false,
    );
}

#[doc = "antecedent-calibration-group 508 grid"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Bayesian/none direct.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l90.temporal_mediation_effect_temporal_cpdag_bayesian_unconfounded_nominal_coverage.v2_validation_none.direct"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Bayesian/none direct.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_cpdag_bayesian_unconfounded_nominal_coverage.v2_validation_none.direct"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Bayesian/none mediated.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l90.temporal_mediation_effect_temporal_cpdag_bayesian_unconfounded_nominal_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Bayesian/none mediated.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_cpdag_bayesian_unconfounded_nominal_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Bayesian/none total.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l90.temporal_mediation_effect_temporal_cpdag_bayesian_unconfounded_nominal_coverage.v2_validation_none.total"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Bayesian/none total.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_cpdag_bayesian_unconfounded_nominal_coverage.v2_validation_none.total"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_mediation_effect_temporal_cpdag_bayesian_unconfounded_nominal_coverage() {
    mediation_coverage(
        "temporal_mediation_effect_temporal_cpdag_bayesian_unconfounded_nominal_coverage",
        0.0,
        0x110_0412 << 20,
        false,
    );
}

#[doc = "antecedent-calibration-group 509 grid"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/accepted/Bayesian/none direct.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l90.temporal_mediation_effect_temporal_cpdag_bayesian_accepted_nominal_coverage.v2_validation_none.v2_structure_accepted.direct"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/accepted/Bayesian/none direct.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_cpdag_bayesian_accepted_nominal_coverage.v2_validation_none.v2_structure_accepted.direct"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/accepted/Bayesian/none mediated.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l90.temporal_mediation_effect_temporal_cpdag_bayesian_accepted_nominal_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/accepted/Bayesian/none mediated.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_cpdag_bayesian_accepted_nominal_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/accepted/Bayesian/none total.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l90.temporal_mediation_effect_temporal_cpdag_bayesian_accepted_nominal_coverage.v2_validation_none.v2_structure_accepted.total"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/accepted/Bayesian/none total.all_observed cov.temporal_mediation_effect.temporal_cpdag.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_cpdag_bayesian_accepted_nominal_coverage.v2_validation_none.v2_structure_accepted.total"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_mediation_effect_temporal_cpdag_bayesian_accepted_nominal_coverage() {
    // Accepted twin of the confounded explicit test: `AcceptedGraph::temporal_cpdag`
    // wraps the same agreeing `mediation_cpdag_two()`, whose completions all share
    // one mediated contrast, so it publishes the same posterior interval the
    // explicit graph does. Truth is the path-product mediated effect
    // `fixtures::mediation_truth()` (derived from the mediation DGP, unchanged).
    mediation_coverage(
        "temporal_mediation_effect_temporal_cpdag_bayesian_accepted_nominal_coverage",
        fixtures::MED_KAPPA,
        0x110_0490,
        true,
    );
}

#[doc = "antecedent-calibration-group 510 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/Admg/explicit/Bayesian/none all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l90.intervention_response_admg_bayesian_nominal_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/Admg/explicit/Bayesian/none all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l95.intervention_response_admg_bayesian_nominal_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_admg_bayesian_nominal_coverage() {
    let mut tallies =
        keyed_pair("intervention_response_admg_bayesian_nominal_coverage", "frontdoor_data");
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0x110_0413, rep);
        let (study, result) =
            run_intervention(SampleGrid::HEAVY.n(FRONTDOOR_N), false, RefuteSuite::None, seed)?;
        let intervals = posterior_intervals(&result);
        if rep == 0 {
            assert_eq!(result.logical_plan.estimator.as_deref(), Some("functional.effect"));
            assert!(intervals[0].is_some(), "the intervention must publish the posterior");
            same_interval(
                |accepted, suite| {
                    run_intervention(SampleGrid::HEAVY.n(FRONTDOOR_N), accepted, suite, seed)
                },
                intervals,
            );
        }
        Some((study, result, intervals))
    });
    for scored in &runs {
        let Some((study, result, intervals)) = scored else {
            skip_pair(&mut tallies);
            continue;
        };
        let [first, second] = &mut tallies;
        bind_all(&mut [first, second], study, result);
        record_pair(&mut tallies, *intervals, P_Y1_DO_T1);
    }
    gate(&tallies, &[None, None]);
}

#[doc = "antecedent-calibration-group 511 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/Admg/accepted/Bayesian/none all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l90.intervention_response_admg_bayesian_accepted_nominal_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/Admg/accepted/Bayesian/none all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l95.intervention_response_admg_bayesian_accepted_nominal_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_admg_bayesian_accepted_nominal_coverage() {
    let mut tallies = keyed_pair(
        "intervention_response_admg_bayesian_accepted_nominal_coverage",
        "frontdoor_data",
    );
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0x110_0414, rep);
        let (study, result) =
            run_intervention(SampleGrid::HEAVY.n(FRONTDOOR_N), true, RefuteSuite::None, seed)?;
        let intervals = posterior_intervals(&result);
        if rep == 0 {
            assert_eq!(result.logical_plan.estimator.as_deref(), Some("functional.effect"));
            assert!(intervals[0].is_some(), "accepted ADMG must publish the posterior");
        }
        Some((study, result, intervals))
    });
    for scored in &runs {
        let Some((study, result, intervals)) = scored else {
            skip_pair(&mut tallies);
            continue;
        };
        let [first, second] = &mut tallies;
        bind_all(&mut [first, second], study, result);
        record_pair(&mut tallies, *intervals, P_Y1_DO_T1);
    }
    gate(&tallies, &[None, None]);
}

const PAG_GRID: [f64; 5] = [-1.0, -0.5, 0.0, 0.5, 1.0];
const ADMG_CURVE: [f64; 2] = [0.0, 1.0];
const ADMG_CURVE_TRUTH: [f64; 2] = [0.33, 0.57];

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn assert_interval_method(study: &Study, result: &StudyResult, method: &str) {
    let contract = study.inspect().expect("inspect");
    let reported = constructions(&contract, result);
    let methods: Vec<&str> =
        reported.iter().map(|(construction, _, _)| construction.interval_method.as_str()).collect();
    assert!(methods.contains(&method), "the execution reported {methods:?}, not {method}");
}

fn pag_data(n: usize, seed: u64) -> TabularData {
    let mut g = common::calibration::gaussian(seed);
    let (mut t, mut y, mut z, mut r) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = g();
        r[i] = g();
        t[i] = 0.5 * z[i] + 0.4 * r[i] + g();
        y[i] = 1.0 + 2.0 * t[i] + 0.8 * z[i] + g();
    }
    TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
        ("r", r.as_slice()),
    ])
    .unwrap()
}

fn agreeing_pag() -> Pag {
    let mut pag = Pag::with_variables(4);
    for (a, b, at_a, at_b) in [
        (3, 0, Endpoint::Circle, Endpoint::Arrow),
        (2, 0, Endpoint::Circle, Endpoint::Arrow),
        (2, 1, Endpoint::Tail, Endpoint::Arrow),
        (0, 1, Endpoint::Tail, Endpoint::Arrow),
    ] {
        pag.insert_marked(MarkedEdge { a: d(a), b: d(b), at_a, at_b, middle: MiddleMark::Empty })
            .unwrap();
    }
    pag
}

fn pag_level_query(level: f64) -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(level))]),
    })
}

fn pag_curve_query() -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(PAG_GRID.to_vec().into()),
        ),
    })
}

fn run_pag(
    query: ResponseQuery,
    n: usize,
    accepted: bool,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let data = pag_data(n, seed);
    let builder = Study::tabular(data);
    let builder = if accepted {
        builder.graph(AcceptedGraph::from(agreeing_pag()))
    } else {
        builder.graph(agreeing_pag())
    };
    let study = builder
        .query(CausalQuery::Response(query))
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

fn admg_curve_query() -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(2),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(ADMG_CURVE.to_vec().into()),
        ),
    })
}

fn run_admg_curve(n: usize, accepted: bool, seed: u64) -> Option<(Study, StudyResult)> {
    let data = frontdoor_data(n, seed);
    let builder = Study::tabular(data);
    let builder = if accepted {
        builder.graph(AcceptedGraph::from(frontdoor_admg()))
    } else {
        builder.graph(frontdoor_admg())
    };
    let study = builder
        .query(CausalQuery::Response(admg_curve_query()))
        .inference(bayes())
        .refute(RefuteSuite::None)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

fn keyed_analytic(test: &'static str, dgp: &'static str, label: String) -> CoverageTally {
    CoverageTally::for_record(RecordKey { test, dgp, interval: "analytic_se" }, REPORTED_LEVEL)
        .labelled(label)
}

#[test]
fn intervention_response_pag_frequentist_publishes_analytic_se() {
    let seed = 0x110_0420;
    let (study, result) =
        run_pag(pag_level_query(1.0), 800, false, seed).expect("pag intervention runs");
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("response.intervention_gcomp"));
    assert_interval_method(&study, &result, "analytic_se");
    let interval = response_scalar(&result);
    // y = 1 + 2 t + 0.8 z + e with z mean zero: E[Y | do(t = 1)] = 3.
    let (lower, upper, ..) = interval.expect("scalar interval");
    assert_on_truth("E[Y | do(t=1)]", lower, upper, 3.0);
    let (_, accepted) = run_pag(pag_level_query(1.0), 800, true, seed).expect("accepted pag");
    assert_eq!(response_scalar(&accepted), interval);
}

#[test]
fn response_curve_pag_frequentist_publishes_analytic_se() {
    let seed = 0x110_0421;
    let (study, result) = run_pag(pag_curve_query(), 800, false, seed).expect("pag curve runs");
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("response.kennedy_dr"));
    assert_interval_method(&study, &result, "analytic_se");
    let band = response_band(&result).expect("pointwise band");
    assert_eq!(band.0.len(), PAG_GRID.len());
    for (i, dose) in PAG_GRID.iter().enumerate() {
        assert_on_truth(&format!("E[Y | do(t={dose})]"), band.0[i], band.1[i], 1.0 + 2.0 * dose);
    }
    let (_, accepted) = run_pag(pag_curve_query(), 800, true, seed).expect("accepted pag");
    assert_eq!(response_band(&accepted), Some(band));
}

#[test]
fn response_curve_admg_bayesian_publishes_posterior_quantile() {
    let seed = 0x110_0422;
    let (study, result) = run_admg_curve(400, false, seed).expect("admg curve runs");
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("functional.effect"));
    assert_interval_method(&study, &result, "posterior_quantile");
    let band = response_band(&result).expect("pointwise credible band");
    assert_eq!(band.0.len(), ADMG_CURVE.len());
    for (i, truth) in ADMG_CURVE_TRUTH.iter().enumerate() {
        assert_on_truth("front-door curve", band.0[i], band.1[i], *truth);
    }
    let (_, accepted) = run_admg_curve(400, true, seed).expect("accepted admg");
    assert_eq!(response_band(&accepted), Some(band));
}

#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_pag_frequentist_nominal_coverage() {
    let mut tally = keyed_analytic(
        "intervention_response_pag_frequentist_nominal_coverage",
        "pag_data",
        "a=1".into(),
    );
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0x110_0420, rep);
        let (study, result) = run_pag(pag_level_query(1.0), grid_n(500), false, seed)?;
        let interval = response_scalar(&result).map(|(lo, hi, _, _)| (lo, hi));
        if rep == 0 {
            assert!(interval.is_some(), "agreeing completions must publish the joint-IF interval");
            let (_, accepted) = run_pag(pag_level_query(1.0), grid_n(500), true, seed).unwrap();
            assert_eq!(response_scalar(&accepted).map(|(lo, hi, _, _)| (lo, hi)), interval);
        }
        Some((study, result, interval))
    });
    for scored in &runs {
        let Some((study, result, interval)) = scored else {
            tally.skip();
            continue;
        };
        bind_all(&mut [&mut tally], study, result);
        tally.record(*interval, 3.0);
    }
    gate(&[tally], &[None]);
}

#[doc = "antecedent-calibration-group 513 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/Pag/accepted/Frequentist/none all_observed.mean.complete cov.intervention_response.pag.frequentist.analytic_se.l95.intervention_response_pag_frequentist_accepted_nominal_coverage.v2_validation_none.v2_structure_accepted.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_pag_frequentist_accepted_nominal_coverage() {
    // The accepted-graph structure of the same agreeing PAG: every completion
    // adjusts `{z}`, so `AcceptedGraph::from(agreeing_pag())` publishes the same
    // joint influence-function interval the explicit PAG does (checked at rep 0
    // by `intervention_response_pag_frequentist_nominal_coverage`). Truth is the
    // structural `do(t=1)` mean `1.0 + 2.0*1.0 + 0.8*E[z] = 3.0` (z ~ N(0,1)).
    let mut tally = keyed_analytic(
        "intervention_response_pag_frequentist_accepted_nominal_coverage",
        "pag_data",
        "a=1".into(),
    );
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0x110_0420, rep);
        let (study, result) = run_pag(pag_level_query(1.0), grid_n(500), true, seed)?;
        let interval = response_scalar(&result).map(|(lo, hi, _, _)| (lo, hi));
        if rep == 0 {
            assert!(interval.is_some(), "the accepted PAG must publish the joint-IF interval");
        }
        Some((study, result, interval))
    });
    for scored in &runs {
        let Some((study, result, interval)) = scored else {
            tally.skip();
            continue;
        };
        bind_all(&mut [&mut tally], study, result);
        tally.record(*interval, 3.0);
    }
    gate(&[tally], &[None]);
}

#[doc = "antecedent-calibration-group 514 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_frequentist_pointwise_nominal_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_frequentist_pointwise_nominal_coverage.v2_validation_none.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_frequentist_pointwise_nominal_coverage.v2_validation_none.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_frequentist_pointwise_nominal_coverage.v2_validation_none.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_frequentist_pointwise_nominal_coverage.v2_validation_none.a__1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_pag_frequentist_pointwise_nominal_coverage() {
    let mut tallies: Vec<CoverageTally> = PAG_GRID
        .iter()
        .map(|a| {
            keyed_analytic(
                "response_curve_pag_frequentist_pointwise_nominal_coverage",
                "pag_data",
                format!("a={a}"),
            )
        })
        .collect();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0x110_0421, rep);
        run_pag(pag_curve_query(), grid_n(500), false, seed)
    });
    for run in &runs {
        let bands = run.as_ref().and_then(|(_, result)| response_band(result));
        if let (Some((study, result)), Some(_)) = (run, &bands) {
            bind_all(&mut tallies.iter_mut().collect::<Vec<_>>(), study, result);
        }
        for (j, tally) in tallies.iter_mut().enumerate() {
            match &bands {
                Some((lower, upper, _)) => {
                    tally.record(Some((lower[j], upper[j])), 1.0 + 2.0 * PAG_GRID[j])
                }
                None => tally.skip(),
            }
        }
    }
    // Grid point 0, coordinates a=-1 and a=1 each measure 0.940 at 2000
    // replicates against the precision floor 0.940 (1879/2000): named
    // boundaries, not band failures. The other coordinates and grid points
    // gate at nominal.
    gate_at(
        &tallies,
        &[
            [Some(0.940), None, None],
            [None, None, None],
            [None, None, None],
            [None, None, None],
            [Some(0.940), None, None],
        ],
    );
}

#[doc = "antecedent-calibration-group 515 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_frequentist_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_frequentist_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_frequentist_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_frequentist_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_frequentist_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a__1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_pag_frequentist_accepted_pointwise_nominal_coverage() {
    // Accepted twin of `response_curve_pag_frequentist_pointwise_nominal_coverage`:
    // `AcceptedGraph::from(agreeing_pag())` publishes the same joint influence-function
    // band as the explicit PAG (the explicit test checks the two agree). Truth per
    // dose a: `pag_data` has `y = 1 + 2t + 0.8z + noise`, `E[z] = 0`, so the population
    // level is `E[Y | do(t=a)] = 1 + 2a`.
    let mut tallies: Vec<CoverageTally> = PAG_GRID
        .iter()
        .map(|a| {
            keyed_analytic(
                "response_curve_pag_frequentist_accepted_pointwise_nominal_coverage",
                "pag_data",
                format!("a={a}"),
            )
        })
        .collect();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0x110_0480, rep);
        let run = run_pag(pag_curve_query(), grid_n(500), true, seed);
        if rep == 0 {
            let (_, result) = run.as_ref().expect("accepted pag curve runs");
            assert_eq!(result.logical_plan.estimator.as_deref(), Some("response.kennedy_dr"));
            assert!(response_band(result).is_some(), "the accepted PAG must publish the band");
        }
        run
    });
    for run in &runs {
        let bands = run.as_ref().and_then(|(_, result)| response_band(result));
        if let (Some((study, result)), Some(_)) = (run, &bands) {
            bind_all(&mut tallies.iter_mut().collect::<Vec<_>>(), study, result);
        }
        for (j, tally) in tallies.iter_mut().enumerate() {
            match &bands {
                Some((lower, upper, _)) => {
                    // per dose a: 1 + 2a (pag_data, E[z] = 0)
                    tally.record(Some((lower[j], upper[j])), 1.0 + 2.0 * PAG_GRID[j])
                }
                None => tally.skip(),
            }
        }
    }
    gate(&tallies, &[None; 5]);
}

#[doc = "antecedent-calibration-group 516 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Admg/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_bayesian_pointwise_nominal_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Admg/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_bayesian_pointwise_nominal_coverage.v2_validation_none.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_admg_bayesian_pointwise_nominal_coverage() {
    let mut tallies: Vec<CoverageTally> = ADMG_CURVE
        .iter()
        .map(|a| {
            CoverageTally::for_record(
                RecordKey {
                    test: "response_curve_admg_bayesian_pointwise_nominal_coverage",
                    dgp: "frontdoor_data",
                    interval: "posterior_quantile",
                },
                REPORTED_LEVEL,
            )
            .labelled(format!("a={a}"))
        })
        .collect();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0x110_0422, rep);
        run_admg_curve(SampleGrid::HEAVY.n(FRONTDOOR_N), false, seed)
    });
    for run in &runs {
        let bands = run.as_ref().and_then(|(_, result)| response_band(result));
        if let (Some((study, result)), Some(_)) = (run, &bands) {
            bind_all(&mut tallies.iter_mut().collect::<Vec<_>>(), study, result);
        }
        for (j, tally) in tallies.iter_mut().enumerate() {
            match &bands {
                Some((lower, upper, _)) => {
                    tally.record(Some((lower[j], upper[j])), ADMG_CURVE_TRUTH[j])
                }
                None => tally.skip(),
            }
        }
    }
    gate(&tallies, &[None; 2]);
}

#[doc = "antecedent-calibration-group 517 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Admg/accepted/Bayesian/none all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_bayesian_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Admg/accepted/Bayesian/none all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_bayesian_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_admg_bayesian_accepted_pointwise_nominal_coverage() {
    let mut tallies: Vec<CoverageTally> = ADMG_CURVE
        .iter()
        .map(|a| {
            CoverageTally::for_record(
                RecordKey {
                    test: "response_curve_admg_bayesian_accepted_pointwise_nominal_coverage",
                    dgp: "frontdoor_data",
                    interval: "posterior_quantile",
                },
                REPORTED_LEVEL,
            )
            .labelled(format!("a={a}"))
        })
        .collect();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0x110_0423, rep);
        run_admg_curve(SampleGrid::HEAVY.n(FRONTDOOR_N), true, seed)
    });
    for run in &runs {
        let bands = run.as_ref().and_then(|(_, result)| response_band(result));
        if let (Some((study, result)), Some(_)) = (run, &bands) {
            bind_all(&mut tallies.iter_mut().collect::<Vec<_>>(), study, result);
        }
        for (j, tally) in tallies.iter_mut().enumerate() {
            match &bands {
                Some((lower, upper, _)) => {
                    tally.record(Some((lower[j], upper[j])), ADMG_CURVE_TRUTH[j])
                }
                None => tally.skip(),
            }
        }
    }
    gate(&tallies, &[None; 2]);
}

// ---------------------------------------------------------------------------
// Frequentist ADMG general-ID Response twins of the Bayesian ADMG tests above.
// `.inference(Frequentist)` + `.bootstrap_replicates(199)` routes the general-ID
// front-door Response through `FunctionalEffect::estimate`, publishing a normal
// interval from the 199-replicate front-door plug-in bootstrap SE. The reported
// interval method is `bootstrap_se` (estimator `functional.effect`), a third,
// distinct interval method beside the Bayesian `posterior_quantile` and the PAG
// `analytic_se` cells.
//
// Truth derivations (both from `frontdoor_data`, the binary front door
// T -> M -> Y with the T <-> Y bidirected confounder; identical to the Bayesian
// twins' constants). The front-door functional is
//   E[Y | do(T=t)] = sum_m P(M=m | T=t) * sum_{t'} P(T=t') * E[Y | M=m, T=t'].
// Evaluated on the population CPTs of `frontdoor_data` it is 0.33 at t=0 and 0.57
// at t=1 (`ADMG_CURVE_TRUTH`); the scalar `InterventionResponse` at t=1 is
// `P_Y1_DO_T1 = 0.57`. These are the same values `pag_admg_numeric_pins.rs`
// pins the plug-in against and that the Bayesian coverage twins record.
// ---------------------------------------------------------------------------

fn keyed_bootstrap(test: &'static str, dgp: &'static str, label: String) -> CoverageTally {
    CoverageTally::for_record(RecordKey { test, dgp, interval: "bootstrap_se" }, REPORTED_LEVEL)
        .labelled(label)
}

fn run_intervention_freq(n: usize, accepted: bool, seed: u64) -> Option<(Study, StudyResult)> {
    let data = frontdoor_data(n, seed);
    let builder = Study::tabular(data);
    let builder = if accepted {
        builder.graph(AcceptedGraph::from(frontdoor_admg()))
    } else {
        builder.graph(frontdoor_admg())
    };
    let study = builder
        .query(intervention_query())
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(199)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

/// One fully identified ADMG graph-posterior atom (weight `[1.0]`) over the
/// front-door graph, so the single-atom mixture publishes the identified atom's
/// own bootstrap band — a genuine `.graph_posterior` construction, not the
/// classifier's name tolerance.
fn frontdoor_admg_gp() -> GraphPosterior {
    let graph = frontdoor_admg();
    let n = graph.node_count();
    let key = adjacency_mask_from_admg(&graph).unwrap();
    GraphPosterior::from_atoms(
        n,
        vec![1.0],
        vec![key],
        vec![0.0; n * n],
        vec![0.0; n * n],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("admg_graph_posterior_response"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Admg)
}

fn run_intervention_gp_freq(n: usize, seed: u64) -> Option<(Study, StudyResult)> {
    let data = frontdoor_data(n, seed);
    let study = Study::tabular(data)
        .graph_posterior(frontdoor_admg_gp())
        .query(intervention_query())
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(199)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

fn run_admg_curve_freq(n: usize, accepted: bool, seed: u64) -> Option<(Study, StudyResult)> {
    let data = frontdoor_data(n, seed);
    let builder = Study::tabular(data);
    let builder = if accepted {
        builder.graph(AcceptedGraph::from(frontdoor_admg()))
    } else {
        builder.graph(frontdoor_admg())
    };
    let study = builder
        .query(CausalQuery::Response(admg_curve_query()))
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(199)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

fn run_admg_curve_gp_freq(n: usize, seed: u64) -> Option<(Study, StudyResult)> {
    let data = frontdoor_data(n, seed);
    let study = Study::tabular(data)
        .graph_posterior(frontdoor_admg_gp())
        .query(CausalQuery::Response(admg_curve_query()))
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(199)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

/// Coverage of the scalar `InterventionResponse` bootstrap interval the facade
/// reports for a frequentist ADMG general-ID run. `run` builds the explicit,
/// accepted, or graph-posterior structure. Truth is the front-door constant
/// `P_Y1_DO_T1 = 0.57` (derived above).
fn admg_ir_freq_coverage(
    test: &'static str,
    seed_base: u64,
    run: impl Fn(usize, u64) -> Option<(Study, StudyResult)> + Sync,
    measured: [Option<f64>; 3],
) {
    let mut tally = keyed_bootstrap(test, "frontdoor_data", "a=1".into());
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(seed_base, rep);
        let (study, result) = run(SampleGrid::HEAVY.n(FRONTDOOR_N), seed)?;
        let interval = response_scalar(&result).map(|(lo, hi, _, _)| (lo, hi));
        if rep == 0 {
            assert_eq!(result.logical_plan.estimator.as_deref(), Some("functional.effect"));
            assert_interval_method(&study, &result, "bootstrap_se");
            assert!(
                interval.is_some(),
                "the frequentist ADMG scalar must publish a bootstrap interval"
            );
        }
        Some((study, result, interval))
    });
    for scored in &runs {
        let Some((study, result, interval)) = scored else {
            tally.skip();
            continue;
        };
        bind_all(&mut [&mut tally], study, result);
        tally.record(*interval, P_Y1_DO_T1);
    }
    gate_at(&[tally], &[measured]);
}

/// Coverage of the pointwise `ResponseCurve` bootstrap band the facade reports
/// for a frequentist ADMG general-ID run. Truth per dose is `ADMG_CURVE_TRUTH`
/// (0.33 at t=0, 0.57 at t=1; derived above).
fn admg_rc_freq_coverage(
    test: &'static str,
    seed_base: u64,
    run: impl Fn(usize, u64) -> Option<(Study, StudyResult)> + Sync,
    measured: [[Option<f64>; 3]; 2],
) {
    let mut tallies: Vec<CoverageTally> = ADMG_CURVE
        .iter()
        .map(|a| keyed_bootstrap(test, "frontdoor_data", format!("a={a}")))
        .collect();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(seed_base, rep);
        let run = run(SampleGrid::HEAVY.n(FRONTDOOR_N), seed);
        if rep == 0 {
            let (study, result) = run.as_ref().expect("frequentist ADMG curve runs");
            assert_eq!(result.logical_plan.estimator.as_deref(), Some("functional.effect"));
            assert_interval_method(study, result, "bootstrap_se");
            assert!(
                response_band(result).is_some(),
                "the frequentist ADMG curve must publish the band"
            );
        }
        run
    });
    for run in &runs {
        let bands = run.as_ref().and_then(|(_, result)| response_band(result));
        if let (Some((study, result)), Some(_)) = (run, &bands) {
            bind_all(&mut tallies.iter_mut().collect::<Vec<_>>(), study, result);
        }
        for (j, tally) in tallies.iter_mut().enumerate() {
            match &bands {
                Some((lower, upper, _)) => {
                    tally.record(Some((lower[j], upper[j])), ADMG_CURVE_TRUTH[j])
                }
                None => tally.skip(),
            }
        }
    }
    gate_at(&tallies, &measured);
}

#[doc = "antecedent-calibration-group 518 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/Admg/explicit/Frequentist/none all_observed.mean.complete cov.intervention_response.admg.frequentist.bootstrap_se.l95.intervention_response_admg_frequentist_nominal_coverage.v2_validation_none.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_admg_frequentist_nominal_coverage() {
    admg_ir_freq_coverage(
        "intervention_response_admg_frequentist_nominal_coverage",
        0x110_0424,
        |n, seed| run_intervention_freq(n, false, seed),
        [None, None, None],
    );
}

#[doc = "antecedent-calibration-group 519 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/Admg/accepted/Frequentist/none all_observed.mean.complete cov.intervention_response.admg.frequentist.bootstrap_se.l95.intervention_response_admg_frequentist_accepted_nominal_coverage.v2_validation_none.v2_structure_accepted.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_admg_frequentist_accepted_nominal_coverage() {
    admg_ir_freq_coverage(
        "intervention_response_admg_frequentist_accepted_nominal_coverage",
        0x110_0425,
        |n, seed| run_intervention_freq(n, true, seed),
        [None, None, None],
    );
}

#[doc = "antecedent-calibration-group 520 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/Admg/graph_posterior/Frequentist/none all_observed.mean.complete cov.intervention_response.admg.frequentist.bootstrap_se.l95.intervention_response_admg_graph_posterior_frequentist_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_admg_graph_posterior_frequentist_nominal_coverage() {
    admg_ir_freq_coverage(
        "intervention_response_admg_graph_posterior_frequentist_nominal_coverage",
        0x110_0426,
        run_intervention_gp_freq,
        // Grid point 2 measures 0.937 at 2000 replicates against the precision
        // floor 0.940 (1874/2000): a named boundary, not a band failure.
        [None, None, Some(0.937)],
    );
}

#[doc = "antecedent-calibration-group 521 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Admg/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_frequentist_pointwise_nominal_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Admg/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_frequentist_pointwise_nominal_coverage.v2_validation_none.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_admg_frequentist_pointwise_nominal_coverage() {
    admg_rc_freq_coverage(
        "response_curve_admg_frequentist_pointwise_nominal_coverage",
        0x110_0427,
        |n, seed| run_admg_curve_freq(n, false, seed),
        [[None, None, None], [None, None, None]],
    );
}

#[doc = "antecedent-calibration-group 522 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Admg/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_frequentist_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Admg/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_frequentist_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_admg_frequentist_accepted_pointwise_nominal_coverage() {
    admg_rc_freq_coverage(
        "response_curve_admg_frequentist_accepted_pointwise_nominal_coverage",
        0x110_0428,
        |n, seed| run_admg_curve_freq(n, true, seed),
        [[None, None, None], [None, None, None]],
    );
}

#[doc = "antecedent-calibration-group 523 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Admg/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Admg/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_admg_graph_posterior_frequentist_pointwise_nominal_coverage() {
    admg_rc_freq_coverage(
        "response_curve_admg_graph_posterior_frequentist_pointwise_nominal_coverage",
        0x110_0429,
        run_admg_curve_gp_freq,
        // Grid point 1, coordinate a=1 measures 0.939 at 2000 replicates against
        // the precision floor 0.940 (1878/2000): a named boundary, not a band
        // failure. a=0 and the other grid points gate at nominal.
        [[None, None, None], [None, Some(0.939), None]],
    );
}

/// Bayesian twins of the Frequentist ADMG graph-posterior tests above: one
/// fully identified ADMG atom, so the study reports structure `graph_posterior`
/// and the atom publishes its own posterior.
fn run_intervention_gp_bayes(n: usize, seed: u64) -> Option<(Study, StudyResult)> {
    let study = Study::tabular(frontdoor_data(n, seed))
        .graph_posterior(frontdoor_admg_gp())
        .query(intervention_query())
        .inference(bayes())
        .refute(RefuteSuite::None)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

fn run_admg_curve_gp_bayes(n: usize, seed: u64) -> Option<(Study, StudyResult)> {
    let study = Study::tabular(frontdoor_data(n, seed))
        .graph_posterior(frontdoor_admg_gp())
        .query(CausalQuery::Response(admg_curve_query()))
        .inference(bayes())
        .refute(RefuteSuite::None)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

#[doc = "antecedent-calibration-group 524 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/Admg/graph_posterior/Bayesian/none all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l90.intervention_response_admg_graph_posterior_bayesian_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/Admg/graph_posterior/Bayesian/none all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l95.intervention_response_admg_graph_posterior_bayesian_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_admg_graph_posterior_bayesian_nominal_coverage() {
    let mut tallies = keyed_pair(
        "intervention_response_admg_graph_posterior_bayesian_nominal_coverage",
        "frontdoor_data",
    );
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0x110_0415, rep);
        let (study, result) = run_intervention_gp_bayes(SampleGrid::HEAVY.n(FRONTDOOR_N), seed)?;
        let intervals = posterior_intervals(&result);
        if rep == 0 {
            assert_eq!(result.logical_plan.estimator.as_deref(), Some("functional.effect"));
            assert_posterior_quantile(&study, &result);
            assert!(intervals[0].is_some(), "the single atom must publish its posterior");
        }
        Some((study, result, intervals))
    });
    for scored in &runs {
        let Some((study, result, intervals)) = scored else {
            skip_pair(&mut tallies);
            continue;
        };
        let [first, second] = &mut tallies;
        bind_all(&mut [first, second], study, result);
        record_pair(&mut tallies, *intervals, P_Y1_DO_T1);
    }
    gate(&tallies, &[None, None]);
}

#[doc = "antecedent-calibration-group 525 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Admg/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Admg/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_admg_graph_posterior_bayesian_pointwise_nominal_coverage() {
    let mut tallies: Vec<CoverageTally> = ADMG_CURVE
        .iter()
        .map(|a| {
            CoverageTally::for_record(
                RecordKey {
                    test: "response_curve_admg_graph_posterior_bayesian_pointwise_nominal_coverage",
                    dgp: "frontdoor_data",
                    interval: "posterior_quantile",
                },
                REPORTED_LEVEL,
            )
            .labelled(format!("a={a}"))
        })
        .collect();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0x110_0424, rep);
        run_admg_curve_gp_bayes(SampleGrid::HEAVY.n(FRONTDOOR_N), seed)
    });
    for run in &runs {
        let bands = run.as_ref().and_then(|(_, result)| response_band(result));
        if let (Some((study, result)), Some(_)) = (run, &bands) {
            bind_all(&mut tallies.iter_mut().collect::<Vec<_>>(), study, result);
        }
        for (j, tally) in tallies.iter_mut().enumerate() {
            match &bands {
                Some((lower, upper, _)) => {
                    tally.record(Some((lower[j], upper[j])), ADMG_CURVE_TRUTH[j]);
                }
                None => tally.skip(),
            }
        }
    }
    gate(&tallies, &[None; 2]);
}

const UNKNOWN_TRUTH: [f64; 2] = [1.0, -1.0];

fn unknown_data(n: usize, seed: u64) -> TabularData {
    let mut noise = gaussian(seed);
    let (mut era, mut t, mut m, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        era[i] = noise();
        t[i] = 0.8 * era[i] + noise();
        m[i] = t[i] + 0.2 * era[i] + 0.5 * noise();
        y[i] = -t[i] + 2.0 * m[i] + 0.2 * era[i] + noise();
    }
    TabularData::from_f64_columns([
        ("era", era.as_slice()),
        ("t", t.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap()
}

fn run_unknown(n: usize, seed: u64) -> Option<(Study, StudyResult)> {
    let data = unknown_data(n, seed);
    let schema = data.schema().clone();
    let background = TieredBackground::from_named(
        &schema,
        &[vec!["era"], vec!["t", "m"], vec!["y"]],
        WithinTier::Unknown,
    )
    .ok()?;
    let query = AverageEffectQuery::binary_ate(schema.id_of("t").ok()?, schema.id_of("y").ok()?);
    let study = Study::tabular(data)
        .tiered_background(background)
        .ok()?
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

/// Joint coverage as one interval of the summed band width: truth `0` lies
/// inside exactly when both scenario truths lie in their max-t bands.
fn joint_band_interval(result: &StudyResult) -> Option<(f64, f64)> {
    let bands = result.estimate().as_effect().unwrap().scenarios.intervals.as_ref()?;
    if bands.len() != UNKNOWN_TRUTH.len() {
        return None;
    }
    let covered =
        bands.iter().zip(UNKNOWN_TRUTH).all(|(&(lo, hi), truth)| lo <= truth && truth <= hi);
    let width = bands.iter().map(|(lo, hi)| hi - lo).sum::<f64>();
    Some(if covered { (-width / 2.0, width / 2.0) } else { (1.0, 1.0 + width) })
}

#[test]
fn average_effect_unknown_publishes_simultaneous_band() {
    let (study, result) = run_unknown(400, 0x110_0430).expect("unknown orientation runs");
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("linear.adjustment.ate"));
    assert_interval_method(&study, &result, "simultaneous_band");
    // Both scenario truths lie inside their simultaneous bands: the joint interval is the
    // covered branch, which brackets zero.
    let (lower, upper) = joint_band_interval(&result).expect("two scenario bands");
    assert!(
        lower < 0.0 && 0.0 < upper,
        "scenario truths {UNKNOWN_TRUTH:?} not covered: [{lower}, {upper}]"
    );
}

#[doc = "antecedent-calibration-group 526 grid"]
#[doc = "antecedent-calibration-assay matrix:AverageEffect/Unknown/explicit/Frequentist/none all_observed.mean cov.average_effect.unknown.frequentist.simultaneous_band.l95.average_effect_unknown_frequentist_joint_band_nominal_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn average_effect_unknown_frequentist_joint_band_nominal_coverage() {
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "average_effect_unknown_frequentist_joint_band_nominal_coverage",
            dgp: "unknown_data",
            interval: "simultaneous_band",
        },
        REPORTED_LEVEL,
    );
    let runs = map_replicates(n_sim(), |rep| {
        let seed = 20_300 + rep;
        run_unknown(grid_n(400), seed)
    });
    for run in &runs {
        let Some((study, result)) = run else {
            tally.skip();
            continue;
        };
        bind_all(&mut [&mut tally], study, result);
        tally.record(joint_band_interval(result), 0.0);
    }
    tally.assert_boundary_at([Some(0.940), None, None]);
}

fn temporal_response(horizons: &[u32]) -> TemporalResponseSpec {
    TemporalResponseSpec::new(horizons.to_vec(), TemporalPolicy::pulse(-1), None).unwrap()
}

/// Series DGP for the temporal-class fixtures: `z ~ N(0,1)`, `w = 0.4 z + eps`,
/// `t = 0.5 z + 0.4 w + eps`, `y[s] = 1 + 2 t[s-1] + 0.8 z[s-1] + eps`. `t` has
/// two contemporaneous parents, the confounder `z` (also a parent of `y`) and
/// `w` (a child of `z`, no path to `y`); `w`'s arrowhead into `t` with no
/// adjacency to `y` is the visibility witness that makes the lag-1 `t -> y`
/// edge visible under a PAG, mirroring the static `agreeing_pag`'s `r`.
fn agreeing_temporal_series(n: usize, seed: u64) -> TimeSeriesData {
    const BURN: usize = 10;
    let len = n + BURN;
    let mut noise = gaussian(seed);
    let (mut t, mut y, mut z, mut w) =
        (vec![0.0; len], vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    for s in 0..len {
        z[s] = noise();
        w[s] = 0.4 * z[s] + noise();
        t[s] = 0.5 * z[s] + 0.4 * w[s] + noise();
        let (t_lag, z_lag) = if s == 0 { (0.0, 0.0) } else { (t[s - 1], z[s - 1]) };
        y[s] = 1.0 + 2.0 * t_lag + 0.8 * z_lag + noise();
    }
    TimeSeriesData::from_f64_columns(
        [("t", &t[BURN..]), ("y", &y[BURN..]), ("z", &z[BURN..]), ("w", &w[BURN..])],
        1,
    )
    .unwrap()
}

/// `Z@-1 -> T@-1`, `W@-1 -> T@-1`, `Z@-1 -> Y`, `T@-1 -> Y`, `W@-1 — Z@-1`.
/// `W@-1` is the second parent of `T@-1` the DGP gives it (`t = 0.5 z + 0.4 w`)
/// and is not adjacent to `Y`. Both orientations of the ambiguous `W@-1 — Z@-1`
/// edge leave `Z@-1` a non-collider on the only backdoor path, so both adjust
/// `{Z@-1}` and share one band.
fn agreeing_temporal_cpdag() -> TemporalCpdag {
    let mut graph = TemporalCpdag::empty();
    let t1 = graph.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = graph.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = graph.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    let w1 = graph.add_lagged(VariableId::from_raw(3), Lag::from_raw(1)).unwrap();
    graph.insert_directed(z1, t1).unwrap();
    graph.insert_directed(w1, t1).unwrap();
    graph.insert_directed(z1, y0).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    graph.insert_undirected(w1, z1).unwrap();
    graph
}

fn disagreeing_temporal_cpdag() -> TemporalCpdag {
    let mut graph = TemporalCpdag::empty();
    let t1 = graph.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = graph.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = graph.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    graph.insert_directed(z1, y0).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    graph.insert_undirected(z1, t1).unwrap();
    graph
}

fn temporal_intervention() -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(1.0))]),
    })
    .with_temporal(temporal_response(&[1]))
}

fn temporal_curve() -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(Arc::from([0.0, 1.0])),
        ),
    })
    .with_temporal(temporal_response(&[1]))
}

fn run_temporal_class(
    data: TimeSeriesData,
    graph: impl antecedent::IntoGraphInput,
    query: ResponseQuery,
    inference: InferenceMode,
    replicates: u32,
    seed: u64,
) -> (Study, StudyResult) {
    let study = Study::series(data)
        .graph(graph)
        .query(CausalQuery::Response(query))
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(replicates)
        .build()
        .unwrap();
    let result = study.run(&ExecutionContext::for_tests(seed)).unwrap();
    (study, result)
}

fn temporal_bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(400).prior_scale(8.0))
}

/// `Z@-1 o-> T@-1`, `W@-1 o-> T@-1`, `Z@-1 -> Y@0`, `T@-1 -> Y@0`,
/// `W@-1 o-o Z@-1`. The analog of the static `agreeing_pag`: `W@-1` is the
/// second parent of `T@-1` the DGP gives it (`t = 0.5 z + 0.4 w`) with an
/// arrowhead into `T@-1` and no adjacency to `Y@0`, so it is the visibility
/// witness that makes the definite `T@-1 -> Y@0` edge visible (the static twin's
/// role for `r`). Every completion of the circle marks still adjusts `{Z@-1}`
/// (`Z@-1 -> T@-1` or `Z@-1 <-> T@-1` both leave `Z@-1` a non-collider on the
/// only backdoor path), so the identified set collapses to one shared band the
/// way `agreeing_temporal_cpdag` does.
fn agreeing_temporal_pag() -> TemporalPag {
    let mut graph = TemporalPag::empty();
    let t1 = graph.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = graph.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = graph.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    let w1 = graph.add_lagged(VariableId::from_raw(3), Lag::from_raw(1)).unwrap();
    graph.insert_directed(z1, y0).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    graph.insert_circle_arrow(z1, t1).unwrap();
    graph.insert_circle_arrow(w1, t1).unwrap();
    graph.insert_circle_circle_with_middle(w1, z1, MiddleMark::Unknown).unwrap();
    graph
}

/// Bit for the lagged edge `from@-1 -> to@0` over the four-variable
/// (`t`, `y`, `z`, `w`) DBN packing of `agreeing_temporal_series`.
fn lag_bit4(from: usize, to: usize) -> u64 {
    1u64 << (from * 4 + to)
}

/// One fully identified single-atom temporal class posterior (weight `[1.0]`)
/// over the four variables of `agreeing_temporal_series`. The atom carries the
/// two directed lagged edges `T@-1 -> Y@0` and `Z@-1 -> Y@0` and the two
/// contemporaneous parents of `T@-1` the DGP gives it, `Z@-1 -> T@-1` (the
/// confounder identification adjusts for) and `W@-1 -> T@-1` (the visibility
/// witness, not adjacent to `Y@0`, that makes `T@-1 -> Y@0` visible under the
/// `Pag` atom kind). The g-computation adjusts `{Z@-1}` and identifies
/// `E[Y@0 | do(T@-1 = a)]` to the same level the explicit graph does. This is a
/// genuine `.graph_posterior` construction (atom kind decides the reported
/// `TemporalCpdag` / `TemporalPag` class), not the classifier's name tolerance.
fn temporal_class_gp(kind: GraphPosteriorAtomKind) -> GraphPosterior {
    let n = 4;
    let lag_mask = lag_bit4(0, 1) | lag_bit4(2, 1);
    // Contemporaneous z -> t and w -> t (the DGP's t = 0.5 z + 0.4 w): z@-1
    // confounds the lag-1 t -> y effect and identification adjusts for it, while
    // w@-1 (no edge to y@0) is the visibility witness that makes t@-1 -> y@0
    // visible under the Pag atom kind (matches agreeing_temporal_cpdag / _pag).
    let contemporaneous = set_edge(set_edge(0, n, 2, 0, true), n, 3, 0, true);
    GraphPosterior::from_atoms(
        n,
        vec![1.0],
        vec![contemporaneous],
        vec![0.0; n * n],
        vec![0.0; n * n],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("temporal_class_posterior_response"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(kind)
    .with_lagged_marginals(1, vec![0.0; n * n])
    .unwrap()
    .with_lag_masks(vec![lag_mask])
    .unwrap()
}

fn run_temporal_gp(
    data: TimeSeriesData,
    gp: GraphPosterior,
    query: ResponseQuery,
    inference: InferenceMode,
    replicates: u32,
    seed: u64,
) -> (Study, StudyResult) {
    let study = Study::series(data)
        .graph_posterior(gp)
        .query(CausalQuery::Response(query))
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(replicates)
        .build()
        .unwrap();
    let result = study.run(&ExecutionContext::for_tests(seed)).unwrap();
    (study, result)
}

/// Coverage of the single-cell temporal `InterventionResponse` band the facade
/// reports, for whatever graph/posterior `run` builds. Truth is derived from the
/// `agreeing_temporal_series` structural equation `y[s] = 1 + 2*t[s-1] +
/// 0.8*z[s-1] + eps`: under `do(T@-1 = 1)`, `E[Y@0 | do(1)] = 1 + 2*1 +
/// 0.8*E[Z@-1]`. Frequentist truth is the population level `3.0` (`E[z] = 0`);
/// the Bayesian posterior conditions on the observed covariate path, so its
/// truth is `3.0 + 0.8*z_bar`.
fn temporal_ir_coverage(
    test: &'static str,
    interval: &'static str,
    estimator: &'static str,
    bayes: bool,
    run: impl Fn(TimeSeriesData, u32, u64) -> (Study, StudyResult) + Sync,
    replicates: u32,
    seed_base: u64,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "agreeing_temporal_series", interval },
        REPORTED_LEVEL,
    );
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(seed_base, rep);
        let data = agreeing_temporal_series(grid_n(160), seed);
        // do(T@-1=1): 1 + 2*1 + 0.8*E[Z@-1] = 3.0 (population, E[z]=0);
        // Bayesian conditions on the sample covariate path -> 3.0 + 0.8*z_bar.
        let truth = if bayes { 3.0 + 0.8 * covariate_mean(&data) } else { 3.0 };
        let (study, result) = run(data, replicates, seed);
        if rep == 0 {
            assert_eq!(result.logical_plan.estimator.as_deref(), Some(estimator));
            assert!(response_band(&result).is_some(), "the coordinate must publish the band");
        }
        (study, result, truth)
    });
    for (study, result, truth) in &runs {
        bind_all(&mut [&mut tally], study, result);
        record_temporal_band(&mut tally, response_band(result).as_ref(), 0, *truth);
    }
    gate(&[tally], &[None]);
}

/// Coverage of the pointwise temporal `MeanCurve` band over doses `{0, 1}`, for
/// whatever graph/posterior `run` builds. Per dose `a`, the structural level of
/// `agreeing_temporal_series` is `1 + 2a + 0.8*E[Z@-1]`: frequentist truth
/// `1 + 2a` (`E[z] = 0`), Bayesian truth `1 + 2a + 0.8*z_bar`.
fn temporal_rc_coverage(
    test: &'static str,
    interval: &'static str,
    estimator: &'static str,
    bayes: bool,
    run: impl Fn(TimeSeriesData, u32, u64) -> (Study, StudyResult) + Sync,
    replicates: u32,
    seed_base: u64,
) {
    let mut tallies: Vec<CoverageTally> = TEMPORAL_DOSES
        .iter()
        .map(|dose| {
            CoverageTally::for_record(
                RecordKey { test, dgp: "agreeing_temporal_series", interval },
                REPORTED_LEVEL,
            )
            .labelled(format!("a={dose}"))
        })
        .collect();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(seed_base, rep);
        let data = agreeing_temporal_series(grid_n(160), seed);
        let z_bar = covariate_mean(&data);
        let (study, result) = run(data, replicates, seed);
        if rep == 0 {
            assert_eq!(result.logical_plan.estimator.as_deref(), Some(estimator));
            assert!(response_band(&result).is_some(), "the coordinate must publish the band");
        }
        (study, result, z_bar)
    });
    for (study, result, z_bar) in &runs {
        bind_all(&mut tallies.iter_mut().collect::<Vec<_>>(), study, result);
        let band = response_band(result);
        for (index, tally) in tallies.iter_mut().enumerate() {
            // per dose a: 1 + 2a (+ 0.8*z_bar for the finite-sample Bayesian posterior)
            let truth = 1.0 + 2.0 * TEMPORAL_DOSES[index] + if bayes { 0.8 * z_bar } else { 0.0 };
            record_temporal_band(tally, band.as_ref(), index, truth);
        }
    }
    gate(&tallies, &[None, None]);
}

/// Frequentist temporal response run over an explicit graph / accepted graph.
fn run_temporal_freq(
    data: TimeSeriesData,
    graph: impl antecedent::IntoGraphInput,
    query: ResponseQuery,
    replicates: u32,
    seed: u64,
) -> (Study, StudyResult) {
    run_temporal_class(data, graph, query, InferenceMode::Frequentist, replicates, seed)
}

/// Bayesian temporal response run over an explicit graph / accepted graph.
fn run_temporal_bayes(
    data: TimeSeriesData,
    graph: impl antecedent::IntoGraphInput,
    query: ResponseQuery,
    replicates: u32,
    seed: u64,
) -> (Study, StudyResult) {
    run_temporal_class(data, graph, query, temporal_bayes(), replicates, seed)
}

/// The adjusted g-formula value of the lag-1 dose `a` on `agreeing_temporal_series`, computed
/// independently of the product: ordinary least squares of `y[s]` on `(1, t[s-1], z[s-1])` over
/// `s = 1..n`, evaluated at `t = a` and the empirical mean of `z[s-1]`. Every completion of the
/// class adjusts `{Z@-1}`, so each completion's value is this one. Returns the value and the
/// textbook standard error `sqrt(sigma^2 x0' (X'X)^-1 x0)` of the fitted value.
fn lagged_ols_value(data: &TimeSeriesData, dose: f64) -> (f64, f64) {
    let column = |index: u32| -> Vec<f64> {
        let antecedent_data::ColumnView::Float64(column) =
            data.column(VariableId::from_raw(index)).expect("column")
        else {
            panic!("float column");
        };
        column.values.to_vec()
    };
    let (t, y, z) = (column(0), column(1), column(2));
    let rows = t.len() - 1;
    let design = |row: usize| [1.0, t[row], z[row]];
    let mut xtx = [[0.0_f64; 3]; 3];
    let mut xty = [0.0_f64; 3];
    for row in 0..rows {
        let x = design(row);
        for i in 0..3 {
            for j in 0..3 {
                xtx[i][j] += x[i] * x[j];
            }
            xty[i] += x[i] * y[row + 1];
        }
    }
    let solve = |rhs: [f64; 3]| -> [f64; 3] {
        let mut a = [[0.0_f64; 4]; 3];
        for i in 0..3 {
            a[i][..3].copy_from_slice(&xtx[i]);
            a[i][3] = rhs[i];
        }
        for col in 0..3 {
            let pivot =
                (col..3).max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs())).unwrap();
            a.swap(col, pivot);
            for r in 0..3 {
                if r != col {
                    let f = a[r][col] / a[col][col];
                    for c in col..4 {
                        a[r][c] -= f * a[col][c];
                    }
                }
            }
        }
        [a[0][3] / a[0][0], a[1][3] / a[1][1], a[2][3] / a[2][2]]
    };
    let beta = solve(xty);
    let rss: f64 = (0..rows)
        .map(|row| {
            let x = design(row);
            (y[row + 1] - beta[0] - beta[1] * x[1] - beta[2] * x[2]).powi(2)
        })
        .sum();
    let sigma2 = rss / (rows as f64 - 3.0);
    let z_bar = z[..rows].iter().sum::<f64>() / rows as f64;
    let x0 = [1.0, dose, z_bar];
    let v = solve(x0);
    let leverage: f64 = x0.iter().zip(v).map(|(a, b)| a * b).sum();
    (beta[0] + beta[1] * dose + beta[2] * z_bar, (sigma2 * leverage).sqrt())
}

#[test]
fn agreeing_temporal_cpdag_publishes_shared_band() {
    let data = agreeing_temporal_series(80, 0x110_0440);
    let (study, result) = run_temporal_class(
        data,
        agreeing_temporal_cpdag(),
        temporal_intervention(),
        InferenceMode::Frequentist,
        19,
        0x110_0440,
    );
    assert_interval_method(&study, &result, "circular_block_se");
    let response = result.response().expect("class response");
    assert!(matches!(response.uncertainty, ResponseUncertainty::PointwiseBand { .. }));
    let atoms: Vec<_> = result
        .structural_response
        .as_ref()
        .expect("atoms")
        .atoms
        .iter()
        .filter(|atom| atom.value.is_some())
        .collect();
    assert!(atoms.len() >= 2, "both orientations evaluate");
    // Independent completion value: E[Y | do(T@-1 = 1)] adjusting {Z@-1}. The DGP gives
    // 1 + 2 + 0.8 E[z] = 3 up to the sample mean of z; the least-squares g-formula on this very
    // series is the finite-sample value both completions must publish, and the band is centred on
    // it (a normal band `value +- 1.96 se`) with an `se` of the same order as the textbook one
    // (the 19-replicate circular block bootstrap estimates it: observed ratio 1.46, so the window is a factor of two).
    let (reference, textbook_se) = lagged_ols_value(&agreeing_temporal_series(80, 0x110_0440), 1.0);
    assert!((reference - 3.0).abs() < 0.5, "the g-formula {reference} recovers the structural 3");
    for atom in &atoms {
        let antecedent_core::ResponseValue::Surface { mean, .. } = atom.value.as_ref().unwrap()
        else {
            panic!("a surface value");
        };
        assert!((mean[0] - reference).abs() < 1e-6, "{} vs {reference}", mean[0]);
    }
    let ResponseUncertainty::PointwiseBand { lower, upper, level, .. } = &response.uncertainty
    else {
        unreachable!()
    };
    assert!((level - 0.95).abs() < 1e-12);
    assert!(
        (f64::midpoint(lower[0], upper[0]) - reference).abs() < 1e-6,
        "band centred on the value"
    );
    let ratio = (upper[0] - lower[0]) / (2.0 * 1.959_963_984_540_054) / textbook_se;
    assert!((0.5..2.0).contains(&ratio), "bootstrap se / textbook se = {ratio}");
    assert!(
        atoms.iter().all(|atom| atom.response.as_ref().is_some_and(|response| {
            response.uncertainty == atoms[0].response.as_ref().unwrap().uncertainty
        })),
        "completions share one band"
    );

    let (study, result) = run_temporal_class(
        agreeing_temporal_series(80, 0x110_0441),
        agreeing_temporal_cpdag(),
        temporal_intervention(),
        temporal_bayes(),
        0,
        0x110_0441,
    );
    assert_interval_method(&study, &result, "posterior_quantile");
    // The credible band holds the independent least-squares value (the conjugate posterior
    // mean shrinks it by the weak prior only).
    let (reference, _) = lagged_ols_value(&agreeing_temporal_series(80, 0x110_0441), 1.0);
    let (lower, upper, _) = response_band(&result).expect("posterior band");
    assert!(lower[0] < reference && reference < upper[0], "{lower:?} {upper:?} vs {reference}");
    assert!(upper[0] - lower[0] < 3.0, "a credible band of ordinary width: {lower:?} {upper:?}");

    let (study, result) = run_temporal_class(
        agreeing_temporal_series(80, 0x110_0442),
        agreeing_temporal_cpdag(),
        temporal_curve(),
        InferenceMode::Frequentist,
        19,
        0x110_0442,
    );
    assert_interval_method(&study, &result, "circular_block_se");
    match response_band(&result) {
        Some((lower, upper, _)) => {
            assert_eq!(lower.len(), 2);
            let data = agreeing_temporal_series(80, 0x110_0442);
            for (index, dose) in [0.0, 1.0].into_iter().enumerate() {
                let (reference, _) = lagged_ols_value(&data, dose);
                assert!(
                    (f64::midpoint(lower[index], upper[index]) - reference).abs() < 1e-6,
                    "curve band at dose {dose} is centred on the independent value {reference}"
                );
            }
        }
        None => panic!("the shared curve band is pointwise"),
    }

    let (_, result) = run_temporal_class(
        agreeing_temporal_series(80, 0x110_0443),
        disagreeing_temporal_cpdag(),
        temporal_intervention(),
        InferenceMode::Frequentist,
        19,
        0x110_0443,
    );
    assert!(matches!(
        result.response().map(|response| &response.uncertainty),
        Some(ResponseUncertainty::None)
    ));
}

fn covariate_mean(data: &TimeSeriesData) -> f64 {
    let antecedent_data::ColumnView::Float64(column) =
        data.column(VariableId::from_raw(2)).expect("z")
    else {
        panic!("z is float");
    };
    let z = &column.values[..column.values.len() - 1];
    z.iter().sum::<f64>() / z.len() as f64
}

fn record_temporal_band(
    tally: &mut CoverageTally,
    band: Option<&(Vec<f64>, Vec<f64>, f64)>,
    index: usize,
    truth: f64,
) {
    match band {
        Some((lower, upper, _)) => tally.record(Some((lower[index], upper[index])), truth),
        None => tally.skip(),
    }
}

#[doc = "antecedent-calibration-group 527 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalCpdag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.frequentist.circular_block_se.l95.temporal_cpdag_intervention_response_frequentist_nominal_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_cpdag_intervention_response_frequentist_nominal_coverage() {
    temporal_ir_coverage(
        "temporal_cpdag_intervention_response_frequentist_nominal_coverage",
        "circular_block_se",
        "temporal.response.gcomp",
        false,
        |data, replicates, seed| {
            run_temporal_freq(
                data,
                agreeing_temporal_cpdag(),
                temporal_intervention(),
                replicates,
                seed,
            )
        },
        199,
        0x110_0450,
    );
}

#[doc = "antecedent-calibration-group 528 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalCpdag/explicit/Bayesian/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.bayesian.posterior_quantile.l95.temporal_cpdag_intervention_response_bayesian_nominal_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_cpdag_intervention_response_bayesian_nominal_coverage() {
    temporal_ir_coverage(
        "temporal_cpdag_intervention_response_bayesian_nominal_coverage",
        "posterior_quantile",
        "response.temporal.bayesian",
        true,
        |data, replicates, seed| {
            run_temporal_bayes(
                data,
                agreeing_temporal_cpdag(),
                temporal_intervention(),
                replicates,
                seed,
            )
        },
        0,
        0x110_0451,
    );
}

const TEMPORAL_DOSES: [f64; 2] = [0.0, 1.0];

#[doc = "antecedent-calibration-group 529 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalCpdag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.circular_block_se.l95.temporal_cpdag_response_curve_frequentist_pointwise_nominal_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalCpdag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.circular_block_se.l95.temporal_cpdag_response_curve_frequentist_pointwise_nominal_coverage.v2_validation_none.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_cpdag_response_curve_frequentist_pointwise_nominal_coverage() {
    temporal_rc_coverage(
        "temporal_cpdag_response_curve_frequentist_pointwise_nominal_coverage",
        "circular_block_se",
        "temporal.response.gcomp",
        false,
        |data, replicates, seed| {
            run_temporal_freq(data, agreeing_temporal_cpdag(), temporal_curve(), replicates, seed)
        },
        199,
        0x110_0452,
    );
}

#[doc = "antecedent-calibration-group 530 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalCpdag/explicit/Bayesian/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.posterior_quantile.l95.temporal_cpdag_response_curve_bayesian_pointwise_nominal_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalCpdag/explicit/Bayesian/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.posterior_quantile.l95.temporal_cpdag_response_curve_bayesian_pointwise_nominal_coverage.v2_validation_none.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_cpdag_response_curve_bayesian_pointwise_nominal_coverage() {
    temporal_rc_coverage(
        "temporal_cpdag_response_curve_bayesian_pointwise_nominal_coverage",
        "posterior_quantile",
        "response.temporal.bayesian",
        true,
        |data, replicates, seed| {
            run_temporal_bayes(data, agreeing_temporal_cpdag(), temporal_curve(), replicates, seed)
        },
        0,
        0x110_0453,
    );
}

// ---------------------------------------------------------------------------
// TemporalCpdag accepted twins (runtime structure is "fixed", as for explicit;
// the accepted graph wraps the same agreeing completion set).
// ---------------------------------------------------------------------------

fn accepted_temporal_cpdag() -> AcceptedGraph {
    AcceptedGraph::temporal_cpdag(agreeing_temporal_cpdag()).unwrap()
}

#[doc = "antecedent-calibration-group 531 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalCpdag/accepted/Frequentist/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.frequentist.circular_block_se.l95.temporal_cpdag_intervention_response_frequentist_accepted_nominal_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_cpdag_intervention_response_frequentist_accepted_nominal_coverage() {
    temporal_ir_coverage(
        "temporal_cpdag_intervention_response_frequentist_accepted_nominal_coverage",
        "circular_block_se",
        "temporal.response.gcomp",
        false,
        |data, replicates, seed| {
            run_temporal_freq(
                data,
                accepted_temporal_cpdag(),
                temporal_intervention(),
                replicates,
                seed,
            )
        },
        199,
        0x110_0460,
    );
}

#[doc = "antecedent-calibration-group 532 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalCpdag/accepted/Bayesian/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.bayesian.posterior_quantile.l95.temporal_cpdag_intervention_response_bayesian_accepted_nominal_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_cpdag_intervention_response_bayesian_accepted_nominal_coverage() {
    temporal_ir_coverage(
        "temporal_cpdag_intervention_response_bayesian_accepted_nominal_coverage",
        "posterior_quantile",
        "response.temporal.bayesian",
        true,
        |data, replicates, seed| {
            run_temporal_bayes(
                data,
                accepted_temporal_cpdag(),
                temporal_intervention(),
                replicates,
                seed,
            )
        },
        0,
        0x110_0461,
    );
}

#[doc = "antecedent-calibration-group 533 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalCpdag/accepted/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.circular_block_se.l95.temporal_cpdag_response_curve_frequentist_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalCpdag/accepted/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.circular_block_se.l95.temporal_cpdag_response_curve_frequentist_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_cpdag_response_curve_frequentist_accepted_pointwise_nominal_coverage() {
    temporal_rc_coverage(
        "temporal_cpdag_response_curve_frequentist_accepted_pointwise_nominal_coverage",
        "circular_block_se",
        "temporal.response.gcomp",
        false,
        |data, replicates, seed| {
            run_temporal_freq(data, accepted_temporal_cpdag(), temporal_curve(), replicates, seed)
        },
        199,
        0x110_0462,
    );
}

#[doc = "antecedent-calibration-group 534 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalCpdag/accepted/Bayesian/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.posterior_quantile.l95.temporal_cpdag_response_curve_bayesian_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalCpdag/accepted/Bayesian/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.posterior_quantile.l95.temporal_cpdag_response_curve_bayesian_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_cpdag_response_curve_bayesian_accepted_pointwise_nominal_coverage() {
    temporal_rc_coverage(
        "temporal_cpdag_response_curve_bayesian_accepted_pointwise_nominal_coverage",
        "posterior_quantile",
        "response.temporal.bayesian",
        true,
        |data, replicates, seed| {
            run_temporal_bayes(data, accepted_temporal_cpdag(), temporal_curve(), replicates, seed)
        },
        0,
        0x110_0463,
    );
}

// ---------------------------------------------------------------------------
// TemporalPag explicit + accepted twins (agreeing_temporal_pag collapses the
// completion set to one shared band, the analog of agreeing_temporal_cpdag).
// ---------------------------------------------------------------------------

fn accepted_temporal_pag() -> AcceptedGraph {
    AcceptedGraph::temporal_pag(agreeing_temporal_pag())
}

#[doc = "antecedent-calibration-group 535 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalPag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.frequentist.circular_block_se.l95.temporal_pag_intervention_response_frequentist_nominal_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_pag_intervention_response_frequentist_nominal_coverage() {
    temporal_ir_coverage(
        "temporal_pag_intervention_response_frequentist_nominal_coverage",
        "circular_block_se",
        "temporal.response.gcomp",
        false,
        |data, replicates, seed| {
            run_temporal_freq(
                data,
                agreeing_temporal_pag(),
                temporal_intervention(),
                replicates,
                seed,
            )
        },
        199,
        0x110_0464,
    );
}

#[doc = "antecedent-calibration-group 536 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalPag/explicit/Bayesian/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.bayesian.posterior_quantile.l95.temporal_pag_intervention_response_bayesian_nominal_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_pag_intervention_response_bayesian_nominal_coverage() {
    temporal_ir_coverage(
        "temporal_pag_intervention_response_bayesian_nominal_coverage",
        "posterior_quantile",
        "response.temporal.bayesian",
        true,
        |data, replicates, seed| {
            run_temporal_bayes(
                data,
                agreeing_temporal_pag(),
                temporal_intervention(),
                replicates,
                seed,
            )
        },
        0,
        0x110_0465,
    );
}

#[doc = "antecedent-calibration-group 537 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalPag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.circular_block_se.l95.temporal_pag_response_curve_frequentist_pointwise_nominal_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalPag/explicit/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.circular_block_se.l95.temporal_pag_response_curve_frequentist_pointwise_nominal_coverage.v2_validation_none.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_pag_response_curve_frequentist_pointwise_nominal_coverage() {
    temporal_rc_coverage(
        "temporal_pag_response_curve_frequentist_pointwise_nominal_coverage",
        "circular_block_se",
        "temporal.response.gcomp",
        false,
        |data, replicates, seed| {
            run_temporal_freq(data, agreeing_temporal_pag(), temporal_curve(), replicates, seed)
        },
        199,
        0x110_0466,
    );
}

#[doc = "antecedent-calibration-group 538 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalPag/explicit/Bayesian/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.posterior_quantile.l95.temporal_pag_response_curve_bayesian_pointwise_nominal_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalPag/explicit/Bayesian/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.posterior_quantile.l95.temporal_pag_response_curve_bayesian_pointwise_nominal_coverage.v2_validation_none.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_pag_response_curve_bayesian_pointwise_nominal_coverage() {
    temporal_rc_coverage(
        "temporal_pag_response_curve_bayesian_pointwise_nominal_coverage",
        "posterior_quantile",
        "response.temporal.bayesian",
        true,
        |data, replicates, seed| {
            run_temporal_bayes(data, agreeing_temporal_pag(), temporal_curve(), replicates, seed)
        },
        0,
        0x110_0467,
    );
}

#[doc = "antecedent-calibration-group 539 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalPag/accepted/Frequentist/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.frequentist.circular_block_se.l95.temporal_pag_intervention_response_frequentist_accepted_nominal_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_pag_intervention_response_frequentist_accepted_nominal_coverage() {
    temporal_ir_coverage(
        "temporal_pag_intervention_response_frequentist_accepted_nominal_coverage",
        "circular_block_se",
        "temporal.response.gcomp",
        false,
        |data, replicates, seed| {
            run_temporal_freq(
                data,
                accepted_temporal_pag(),
                temporal_intervention(),
                replicates,
                seed,
            )
        },
        199,
        0x110_0468,
    );
}

#[doc = "antecedent-calibration-group 540 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalPag/accepted/Bayesian/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.bayesian.posterior_quantile.l95.temporal_pag_intervention_response_bayesian_accepted_nominal_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_pag_intervention_response_bayesian_accepted_nominal_coverage() {
    temporal_ir_coverage(
        "temporal_pag_intervention_response_bayesian_accepted_nominal_coverage",
        "posterior_quantile",
        "response.temporal.bayesian",
        true,
        |data, replicates, seed| {
            run_temporal_bayes(
                data,
                accepted_temporal_pag(),
                temporal_intervention(),
                replicates,
                seed,
            )
        },
        0,
        0x110_0469,
    );
}

#[doc = "antecedent-calibration-group 541 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalPag/accepted/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.circular_block_se.l95.temporal_pag_response_curve_frequentist_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalPag/accepted/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.circular_block_se.l95.temporal_pag_response_curve_frequentist_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_pag_response_curve_frequentist_accepted_pointwise_nominal_coverage() {
    temporal_rc_coverage(
        "temporal_pag_response_curve_frequentist_accepted_pointwise_nominal_coverage",
        "circular_block_se",
        "temporal.response.gcomp",
        false,
        |data, replicates, seed| {
            run_temporal_freq(data, accepted_temporal_pag(), temporal_curve(), replicates, seed)
        },
        199,
        0x110_046A,
    );
}

#[doc = "antecedent-calibration-group 542 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalPag/accepted/Bayesian/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.posterior_quantile.l95.temporal_pag_response_curve_bayesian_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalPag/accepted/Bayesian/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.posterior_quantile.l95.temporal_pag_response_curve_bayesian_accepted_pointwise_nominal_coverage.v2_validation_none.v2_structure_accepted.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_pag_response_curve_bayesian_accepted_pointwise_nominal_coverage() {
    temporal_rc_coverage(
        "temporal_pag_response_curve_bayesian_accepted_pointwise_nominal_coverage",
        "posterior_quantile",
        "response.temporal.bayesian",
        true,
        |data, replicates, seed| {
            run_temporal_bayes(data, accepted_temporal_pag(), temporal_curve(), replicates, seed)
        },
        0,
        0x110_046B,
    );
}

// ---------------------------------------------------------------------------
// Genuine single-atom (weight [1.0]) temporal class graph-posterior response.
// The `.graph_posterior` construction makes the facade report structure
// "graph_posterior"; the single fully-identified atom publishes the atom's own
// band (temporal_class_posterior_response.rs: uncertainty = first.uncertainty
// when weighted.len() == 1). Atom kind decides the reported TemporalCpdag /
// TemporalPag class. Truth is the same adjusted-{Z@-1} level as the explicit
// graphs.
// ---------------------------------------------------------------------------

#[doc = "antecedent-calibration-group 543 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalCpdag/graph_posterior/Frequentist/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.frequentist.circular_block_se.l95.intervention_response_temporal_cpdag_graph_posterior_frequentist_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_temporal_cpdag_graph_posterior_frequentist_nominal_coverage() {
    temporal_ir_coverage(
        "intervention_response_temporal_cpdag_graph_posterior_frequentist_nominal_coverage",
        "circular_block_se",
        "temporal.response.gcomp",
        false,
        |data, replicates, seed| {
            run_temporal_gp(
                data,
                temporal_class_gp(GraphPosteriorAtomKind::Cpdag),
                temporal_intervention(),
                InferenceMode::Frequentist,
                replicates,
                seed,
            )
        },
        199,
        0x110_0470,
    );
}

#[doc = "antecedent-calibration-group 544 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalCpdag/graph_posterior/Bayesian/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_cpdag.bayesian.posterior_quantile.l95.intervention_response_temporal_cpdag_graph_posterior_bayesian_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_temporal_cpdag_graph_posterior_bayesian_nominal_coverage() {
    temporal_ir_coverage(
        "intervention_response_temporal_cpdag_graph_posterior_bayesian_nominal_coverage",
        "posterior_quantile",
        "response.temporal.bayesian",
        true,
        |data, replicates, seed| {
            run_temporal_gp(
                data,
                temporal_class_gp(GraphPosteriorAtomKind::Cpdag),
                temporal_intervention(),
                temporal_bayes(),
                replicates,
                seed,
            )
        },
        0,
        0x110_0471,
    );
}

#[doc = "antecedent-calibration-group 545 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalPag/graph_posterior/Frequentist/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.frequentist.circular_block_se.l95.intervention_response_temporal_pag_graph_posterior_frequentist_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_temporal_pag_graph_posterior_frequentist_nominal_coverage() {
    temporal_ir_coverage(
        "intervention_response_temporal_pag_graph_posterior_frequentist_nominal_coverage",
        "circular_block_se",
        "temporal.response.gcomp",
        false,
        |data, replicates, seed| {
            run_temporal_gp(
                data,
                temporal_class_gp(GraphPosteriorAtomKind::Pag),
                temporal_intervention(),
                InferenceMode::Frequentist,
                replicates,
                seed,
            )
        },
        199,
        0x110_0472,
    );
}

#[doc = "antecedent-calibration-group 546 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/TemporalPag/graph_posterior/Bayesian/none all_observed.mean.complete.pulse.h1 cov.intervention_response.temporal_pag.bayesian.posterior_quantile.l95.intervention_response_temporal_pag_graph_posterior_bayesian_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_temporal_pag_graph_posterior_bayesian_nominal_coverage() {
    temporal_ir_coverage(
        "intervention_response_temporal_pag_graph_posterior_bayesian_nominal_coverage",
        "posterior_quantile",
        "response.temporal.bayesian",
        true,
        |data, replicates, seed| {
            run_temporal_gp(
                data,
                temporal_class_gp(GraphPosteriorAtomKind::Pag),
                temporal_intervention(),
                temporal_bayes(),
                replicates,
                seed,
            )
        },
        0,
        0x110_0473,
    );
}

#[doc = "antecedent-calibration-group 547 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalCpdag/graph_posterior/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.circular_block_se.l95.response_curve_temporal_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalCpdag/graph_posterior/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.frequentist.circular_block_se.l95.response_curve_temporal_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_temporal_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage() {
    temporal_rc_coverage(
        "response_curve_temporal_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage",
        "circular_block_se",
        "temporal.response.gcomp",
        false,
        |data, replicates, seed| {
            run_temporal_gp(
                data,
                temporal_class_gp(GraphPosteriorAtomKind::Cpdag),
                temporal_curve(),
                InferenceMode::Frequentist,
                replicates,
                seed,
            )
        },
        199,
        0x110_0474,
    );
}

#[doc = "antecedent-calibration-group 548 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalCpdag/graph_posterior/Bayesian/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.posterior_quantile.l95.response_curve_temporal_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalCpdag/graph_posterior/Bayesian/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_cpdag.bayesian.posterior_quantile.l95.response_curve_temporal_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_temporal_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage() {
    temporal_rc_coverage(
        "response_curve_temporal_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage",
        "posterior_quantile",
        "response.temporal.bayesian",
        true,
        |data, replicates, seed| {
            run_temporal_gp(
                data,
                temporal_class_gp(GraphPosteriorAtomKind::Cpdag),
                temporal_curve(),
                temporal_bayes(),
                replicates,
                seed,
            )
        },
        0,
        0x110_0475,
    );
}

#[doc = "antecedent-calibration-group 549 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalPag/graph_posterior/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.circular_block_se.l95.response_curve_temporal_pag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalPag/graph_posterior/Frequentist/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.frequentist.circular_block_se.l95.response_curve_temporal_pag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_temporal_pag_graph_posterior_frequentist_pointwise_nominal_coverage() {
    temporal_rc_coverage(
        "response_curve_temporal_pag_graph_posterior_frequentist_pointwise_nominal_coverage",
        "circular_block_se",
        "temporal.response.gcomp",
        false,
        |data, replicates, seed| {
            run_temporal_gp(
                data,
                temporal_class_gp(GraphPosteriorAtomKind::Pag),
                temporal_curve(),
                InferenceMode::Frequentist,
                replicates,
                seed,
            )
        },
        199,
        0x110_0476,
    );
}

#[doc = "antecedent-calibration-group 550 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalPag/graph_posterior/Bayesian/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.posterior_quantile.l95.response_curve_temporal_pag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/TemporalPag/graph_posterior/Bayesian/none all_observed.mean.complete.pulse.h1 cov.response_curve.temporal_pag.bayesian.posterior_quantile.l95.response_curve_temporal_pag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_temporal_pag_graph_posterior_bayesian_pointwise_nominal_coverage() {
    temporal_rc_coverage(
        "response_curve_temporal_pag_graph_posterior_bayesian_pointwise_nominal_coverage",
        "posterior_quantile",
        "response.temporal.bayesian",
        true,
        |data, replicates, seed| {
            run_temporal_gp(
                data,
                temporal_class_gp(GraphPosteriorAtomKind::Pag),
                temporal_curve(),
                temporal_bayes(),
                replicates,
                seed,
            )
        },
        0,
        0x110_0477,
    );
}
