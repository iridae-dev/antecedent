//! Anomaly and change attribution under every structure class the compiler lowers.
//!
//! A mixed-graph class, a CPDAG, a PAG and their one-lag temporal forms, and every graph
//! posterior, are held to `assurance/verification/conformance/estimate/class_attribution_truth`
//! (a least-squares mechanism per node, the abducted residuals as noise, the exact Shapley value
//! over the members' players, the mean-level mechanism-swap game for a change, and a Dirichlet
//! row-weight posterior in closed form) and, under cheap and full validation, to
//! `class_attribution_refuter_states`. A supplied or accepted DAG and `TemporalDag` are held to
//! `staged_attribution` (a planted outlier whose information-theoretic scores are evaluated with
//! the Gaussian tail outside the engine, and a planted y-only intercept shift whose Shapley
//! contribution is exact) and, under validation, to `attribution_refuter_states` (a clean chain
//! and the same chain with one planted high-leverage row). Factored from
//! `class_attribution_known_truth.rs`, `attribution_refuter_known_truth.rs`,
//! `staged_attribution_transport_interference.rs` and `temporal_attribution_route_evidence.rs`.
//!
//! An accepted structure is attributed as a supplied one (the accepted record is the structure's
//! provenance, not a different graph), so every explicit design serves the accepted coordinate.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::support::{SupportGraphClass as G, SupportQuery as Q};
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, InferenceMode, RefuteSuite, StructuralWeightBasis,
    Study, StudyBuilder, StudyResult,
};
use antecedent_core::{
    AllocationMethod, AnomalyAttributionQuery, CausalQuery, ChangeAttributionQuery,
    ExecutionContext, IntervalMethod, Lag, PopulationSelector, ShapleyConfig, VariableId,
};
use antecedent_data::{TabularData, TimeSeriesData};
use antecedent_graph::{Dag, DenseNodeId, TemporalDag, ensure_lagged};
use serde_json::Value;

use super::attribution_pin::{
    Truth, builder_for, close, families, fixture, refutation, refuter_fixture, refuter_truth,
    verify_class_posterior, verify_payload,
};
use crate::matrix_harness::{Case, Run};

/// The execution seed of the pinned class designs and the staged chains.
const SEED: u64 = 13;
/// The execution seed of the DAG and `TemporalDag` refuter-state designs.
const REFUTER_SEED: u64 = 31;

fn inference_of(bayesian: bool, draws: usize) -> InferenceMode {
    if bayesian {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws))
    } else {
        InferenceMode::Frequentist
    }
}

/// The snake-case name of a class in the pin's case and family names.
fn class_name(class: G) -> Option<&'static str> {
    Some(match class {
        G::Dag => "dag",
        G::Admg => "admg",
        G::Cpdag => "cpdag",
        G::Pag => "pag",
        G::TemporalDag => "temporal_dag",
        G::TemporalCpdag => "temporal_cpdag",
        G::TemporalPag => "temporal_pag",
        G::TemporalAdmg => "temporal_admg",
        _ => return None,
    })
}

/// The attribution cases of a query and graph class.
pub fn prepare(case: &Case) -> Result<Run, String> {
    let anomaly = match case.query() {
        Q::AnomalyAttribution => true,
        Q::ChangeAttribution => false,
        _ => return Err(case.no_design()),
    };
    let served = match (anomaly, case.bayesian()) {
        (_, false) => EstimatorId::GcmFit,
        (true, true) => EstimatorId::GcmFitBayesian,
        (false, true) => EstimatorId::GcmAttributionBayesian,
    };
    if case.estimator != served {
        return Err(case.no_design());
    }
    // The pinned designs have a refuter-state table for an anomaly only.
    if !anomaly && case.suite() != RefuteSuite::None {
        return Err(case.no_design());
    }
    if matches!(case.graph_class(), G::Dag | G::TemporalDag) && !case.graph_posterior() {
        chain(case, anomaly)
    } else {
        pinned(case, anomaly)
    }
}

// ---------------------------------------------------------------------------------------------
// The pinned class and graph-posterior designs.

fn pinned(case: &Case, anomaly: bool) -> Result<Run, String> {
    let class = class_name(case.graph_class()).ok_or_else(|| case.no_design())?;
    let (accepted, bayesian) = (case.accepted(), case.bayesian());
    let posterior = case.graph_posterior();
    if case.suite() == RefuteSuite::None {
        let kind = if anomaly { "anomaly" } else { "change" };
        let name = if posterior {
            format!("posterior_{class}_{kind}")
        } else {
            match case.graph_class() {
                G::Cpdag => format!("cpdag_pair_{kind}"),
                G::Pag => format!("pag_circle_arrow_{kind}"),
                G::Admg => format!("admg_collider_{kind}"),
                G::TemporalCpdag | G::TemporalPag | G::TemporalAdmg => format!("{class}_{kind}"),
                _ => return Err(case.no_design()),
            }
        };
        let document = fixture();
        if document["cases"][name.as_str()].is_null() {
            return Err(case.no_design());
        }
        let truth = Truth::of(&document, &name);
        let draws = if anomaly { 400 } else { 150 };
        let builder = builder_for(&truth, accepted, &inference_of(bayesian, draws));
        return Ok(Run::new(builder, SEED, move |case, result| {
            verify_payload(&truth, result);
            if case.graph_posterior() && !case.bayesian() {
                // The weights of the atoms are the posterior probabilities, a class atom's shared.
                let mixture = result.structural_response.as_ref().unwrap();
                assert_eq!(mixture.weight_basis, StructuralWeightBasis::PosteriorProbability);
                for (atom, member) in mixture.atoms.iter().zip(truth.members()) {
                    close(atom.weight, member["weight"].as_f64().unwrap(), 1e-12, "atom weight");
                }
            }
            if case.bayesian() {
                // The Bayesian-bootstrap draws move the posterior, not the point attribution.
                verify_class_posterior(&truth, result, draws);
            }
        }));
    }
    // Cheap and full validation: the whole attribution vector refitted on subsets of the rows and
    // on resamples of the clean table; the planted table must fail subset stability.
    let tables = refuter_fixture();
    let verdicts = &tables["expected_verdicts"];
    let clean_static_passes = verdicts["clean_static_refuters_pass"].as_bool().unwrap();
    let planted_subset_passes = verdicts["planted_subset_stability_passes"].as_bool().unwrap();
    let wanted = if posterior { format!("posterior_{class}") } else { class.to_owned() };
    let family = families()
        .into_iter()
        .find(|family| family.name == wanted)
        .ok_or_else(|| case.no_design())?;
    let series = family.series;
    let draws = if series { 8 } else { 24 };
    let clean = refuter_truth(&tables, &family, false);
    let planted = refuter_truth(&tables, &family, true);
    let builder = builder_for(&clean, accepted, &inference_of(bayesian, draws));
    Ok(Run::new(builder, SEED, move |case, result| {
        assert!(clean_static_passes && !planted_subset_passes);
        let full = case.suite() == RefuteSuite::Full;
        let tag = format!(
            "{} accepted={} bayesian={} full={full}",
            clean.name,
            case.accepted(),
            case.bayesian()
        );
        if series {
            // A complete-window subset can have a nonzero diagnostic discrepancy even on the
            // clean series. Check the reported tail and verdict rather than requiring a
            // particular tail outcome on one deterministic sample.
            let subset = refutation(result, "target.subset_stability");
            assert!(subset.informative && (0.0..=1.0).contains(&subset.comparison), "{tag}");
            assert_eq!(subset.passed, subset.comparison >= 0.05, "{tag}");
        } else {
            assert!(
                result.refutations.iter().all(|report| report.passed),
                "clean table passes every refuter, {tag}: {:?}",
                result.refutations
            );
        }
        let planted_result =
            builder_for(&planted, case.accepted(), &inference_of(case.bayesian(), draws))
                .refute(case.suite())
                .build()
                .unwrap_or_else(|e| panic!("planted build: {e}"))
                .run(&ExecutionContext::for_tests(SEED))
                .unwrap_or_else(|e| panic!("planted run: {e}"));
        let planted_subset = refutation(&planted_result, "target.subset_stability");
        assert!(
            !planted_subset.passed,
            "planted table fails subset stability, {tag}: tail {}, original {}, replicate mean {}",
            planted_subset.comparison, planted_subset.original_ate, planted_subset.refuted_ate
        );
        assert_eq!(
            result
                .refutations
                .iter()
                .any(|report| report.refuter.as_ref() == "target.bootstrap_stability"),
            full,
            "{tag}"
        );
    }))
}

// ---------------------------------------------------------------------------------------------
// The supplied or accepted DAG and TemporalDag designs.

fn staged_pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/staged_attribution/expected.json"
    ))
    .unwrap()
}

fn distribution_change_grid() -> Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/attribution/distribution_change_grid/expected.json"
    ))
    .unwrap()
}

fn refuter_pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/attribution_refuter_states/expected.json"
    ))
    .expect("attribution_refuter_states fixture parses")
}

fn chain_dag() -> Dag {
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph
}

fn temporal_chain() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let parent = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let child = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(parent, child).unwrap();
    graph
}

fn dag_builder(data: TabularData, accepted: bool) -> StudyBuilder {
    let builder = Study::tabular(data);
    if accepted {
        builder.graph(AcceptedGraph::from(chain_dag()))
    } else {
        builder.graph(chain_dag())
    }
}

fn temporal_builder(data: TimeSeriesData, accepted: bool) -> StudyBuilder {
    let builder = Study::series(data);
    if accepted {
        builder.graph(AcceptedGraph::from(temporal_chain()))
    } else {
        builder.graph(temporal_chain())
    }
}

fn anomaly_query() -> CausalQuery {
    CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new([VariableId::from_raw(1)], 100))
}

fn change_query() -> ChangeAttributionQuery {
    ChangeAttributionQuery::new(
        VariableId::from_raw(1),
        PopulationSelector::TimeRange { start: 0, end: 40 },
        PopulationSelector::TimeRange { start: 40, end: 80 },
    )
}

/// 20 rows with `y = 2 x` and the last row an outlier.
fn outlier_chain() -> TabularData {
    let n = 20usize;
    let xv: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let yv: Vec<f64> = (0..n).map(|i| if i + 1 == n { 200.0 } else { 2.0 * i as f64 }).collect();
    TabularData::from_f64_columns([("x", xv.as_slice()), ("y", yv.as_slice())]).unwrap()
}

/// Two periods of `y = a + 2 x` whose intercept moves by 5 in the second.
fn two_period_chain() -> TabularData {
    let n = 80usize;
    let xv: Vec<f64> = (0..n).map(|i| (i % 40) as f64 * 0.1).collect();
    let yv: Vec<f64> = (0..n)
        .map(|i| {
            let x = (i % 40) as f64 * 0.1;
            if i < 40 { 1.0 + 2.0 * x } else { 6.0 + 2.0 * x }
        })
        .collect();
    TabularData::from_f64_columns([("x", xv.as_slice()), ("y", yv.as_slice())]).unwrap()
}

fn series(x: &[f64], y: &[f64]) -> TimeSeriesData {
    TimeSeriesData::from_f64_columns([("x", x), ("y", y)], 1).unwrap()
}

fn anomaly_series(outlier: f64) -> TimeSeriesData {
    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let y: Vec<f64> = (0..20).map(|i| if i == 19 { outlier } else { 2.0 * f64::from(i) }).collect();
    series(&x, &y)
}

fn change_series(second_shift: f64) -> TimeSeriesData {
    let x: Vec<f64> = (0..80).map(|i| f64::from(i % 40) * 0.1).collect();
    let y: Vec<f64> = (0..80)
        .map(|i| {
            let x = f64::from(i % 40) * 0.1;
            if i < 40 { 1.0 + 2.0 * x } else { 6.0 + second_shift + 2.0 * x }
        })
        .collect();
    series(&x, &y)
}

// The query names original ticks [0, 40) and [40, 80). A lag-one graph excludes only tick 0, so
// the means use 39 and 40 observations respectively. The DGP is 1 + 2*x before tick 40 and
// 6 + second_shift + 2*x afterwards; its original x ramp restarts at tick 40. The resulting
// finite-window mean difference is computed directly, independently of the fitted attribution.
fn complete_window_mean_shift(second_shift: f64) -> f64 {
    let x = |tick: u32| f64::from(tick % 40) * 0.1;
    let mean_baseline_x = (1..40).map(x).sum::<f64>() / 39.0;
    let mean_comparison_x = (40..80).map(x).sum::<f64>() / 40.0;
    5.0 + second_shift + 2.0 * (mean_comparison_x - mean_baseline_x)
}

/// The information-theoretic anomaly score of every row of [`outlier_chain`]'s `y`, from its
/// definition: `-ln P(|Z| >= |y - median| / (1.4826 * MAD))` for a standard normal `Z`, with
/// the median and MAD of the observed `y` (1.482602218505602 = 1 / Phi^-1(3/4)). `y` is 0, 2,
/// ..., 36 and 200: median 19, MAD 10, scale 14.82602218505602, so the outlier sits at
/// z = 12.2083 and scores 77.2554. Evaluated with Python's `math.erfc`, never the code under
/// test.
const OUTLIER_CHAIN_IT_SCORES: [f64; 20] = [
    1.609_400_987_467_032_3,
    1.380_179_068_235_069,
    1.165_826_529_565_166_6,
    0.966_071_077_937_436_9,
    0.780_614_381_563_460_6,
    0.609_129_885_207_573_8,
    0.451_260_627_324_454_4,
    0.306_617_132_947_303_64,
    0.174_775_478_926_320_87,
    0.055_275_653_992_695_54,
    0.055_275_653_992_695_54,
    0.174_775_478_926_320_87,
    0.306_617_132_947_303_64,
    0.451_260_627_324_454_4,
    0.609_129_885_207_573_8,
    0.780_614_381_563_460_6,
    0.966_071_077_937_436_9,
    1.165_826_529_565_166_6,
    1.380_179_068_235_069,
    77.255_365_823_311_12,
];

/// The same score of every lag-aligned tick of `anomaly_series(200.0)`: a lag-one graph scores
/// ticks 1..20, whose `y` is 2, 4, ..., 36 and 200: median 20, MAD 10, so the outlier at tick
/// 19 sits at z = 12.1409 and scores 76.4287. Index `tick - 1`.
const LAG_ONE_IT_SCORES: [f64; 19] = [
    1.492_915_295_173_389_7,
    1.271_160_559_766_433_3,
    1.064_142_177_867_212,
    0.871_575_107_810_935_6,
    std::f64::consts::LN_2,
    0.528_516_907_824_258_3,
    0.377_311_326_521_408_14,
    0.239_123_964_199_094_54,
    0.113_513_034_685_681_15,
    0.0,
    0.113_513_034_685_681_15,
    0.239_123_964_199_094_54,
    0.377_311_326_521_408_14,
    0.528_516_907_824_258_3,
    std::f64::consts::LN_2,
    0.871_575_107_810_935_6,
    1.064_142_177_867_212,
    1.271_160_559_766_433_3,
    76.428_737_753_109_52,
];

/// The top-scored row and every row's score against the definition value `table[row - first]`.
/// A double-precision Gaussian tail at z near 12 is accurate to a relative 1e-10 or better,
/// which enters `-ln` as an absolute error of the same size; 1e-8 leaves room for the rounding.
fn assert_scores(result: &StudyResult, pin: &Value, table: &[f64], first: usize) {
    let scores = result.anomaly().expect("anomaly scores");
    let y = scores.iter().find(|s| s.target == VariableId::from_raw(1)).expect("y target");
    let (top_i, top) = y.scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
    assert_eq!(
        y.rows[top_i],
        usize::try_from(pin["anomaly"]["top_row"].as_u64().unwrap()).unwrap(),
        "the injected outlier is the top anomaly"
    );
    assert!(*top >= pin["anomaly"]["score_min"].as_f64().unwrap(), "top score {top} below pin");
    assert_eq!(y.rows.len(), table.len(), "every row is scored");
    for (row, score) in y.rows.iter().zip(y.scores.iter()) {
        let want = table[*row - first];
        assert!((score - want).abs() <= 1e-8, "row {row}: IT score {score} vs {want}");
    }
}

/// The Bayesian anomaly posterior is the Bayesian bootstrap of the mean IT score: each draw is
/// `sum_i w_i s_i` with `w ~ Dirichlet(1, ..., 1)`, whose mean is the plain mean of the scores
/// above and whose variance is `sum_i (s_i - mean)^2 / (n (n + 1))`. The mean of `draws`
/// posterior draws is within four Monte Carlo standard errors of it.
fn assert_bootstrap_mean_score(posterior_mean: f64, draws: usize) {
    let n = OUTLIER_CHAIN_IT_SCORES.len() as f64;
    let mean = OUTLIER_CHAIN_IT_SCORES.iter().sum::<f64>() / n;
    let spread = OUTLIER_CHAIN_IT_SCORES.iter().map(|s| (s - mean).powi(2)).sum::<f64>();
    let mcse = (spread / (n * (n + 1.0)) / draws as f64).sqrt();
    assert!(
        (posterior_mean - mean).abs() <= 4.0 * mcse,
        "posterior mean score {posterior_mean} vs bootstrap mean {mean} (4 MCSE = {})",
        4.0 * mcse
    );
}

fn has_diagnostic(result: &StudyResult, code: &str) -> bool {
    result.diagnostics.iter().any(|d| d.code.as_ref() == code)
}

fn interval_method(result: &StudyResult) -> Option<IntervalMethod> {
    result.interval().as_ref().map(|binding| binding.method)
}

fn chain(case: &Case, anomaly: bool) -> Result<Run, String> {
    let temporal = case.graph_class() == G::TemporalDag;
    let (accepted, bayesian) = (case.accepted(), case.bayesian());
    if case.suite() != RefuteSuite::None {
        return Ok(chain_refuters(case, temporal));
    }
    Ok(match (temporal, anomaly) {
        (false, true) => dag_anomaly(accepted, bayesian),
        (false, false) => dag_change(accepted, bayesian),
        (true, true) => temporal_anomaly(accepted, bayesian),
        (true, false) => temporal_change(accepted, bayesian),
    })
}

fn dag_anomaly(accepted: bool, bayesian: bool) -> Run {
    let builder = dag_builder(outlier_chain(), accepted)
        .query(anomaly_query())
        .inference(inference_of(bayesian, 24));
    let pin = staged_pin();
    Run::new(builder, SEED, move |_, result| {
        assert_scores(result, &pin, &OUTLIER_CHAIN_IT_SCORES, 0);
        assert_eq!(result.posterior.is_some(), bayesian);
        if let Some(posterior) = result.posterior.as_ref() {
            assert_eq!(posterior.draws.n_draws, 24);
            assert_eq!(posterior.draws.schema.n_quantities(), 1);
            assert!(posterior.summaries.mean[0] > 0.0);
            assert_bootstrap_mean_score(posterior.summaries.mean[0], 24);
            assert!(has_diagnostic(result, "gcm.attribution.bayesian"));
        }
    })
}

#[allow(
    clippy::if_not_else,
    reason = "The order follows the independent fixture cases, with their matching oracle first."
)]
fn dag_change(accepted: bool, bayesian: bool) -> Run {
    let query = if bayesian {
        change_query()
            .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() })
    } else {
        change_query()
    };
    let builder = dag_builder(two_period_chain(), accepted)
        .query(CausalQuery::ChangeAttribution(query))
        .inference(inference_of(bayesian, 24));
    let pin = staged_pin();
    Run::new(builder, SEED, move |_, result| {
        let expected = pin["change"]["total_change"].as_f64().unwrap();
        let change = result.change_attribution().expect("change attribution");
        if !bayesian {
            // Mean-difference allocation of an exact planted shift: observed deviation 1.6e-10.
            let tol = pin["change"]["tolerance"].as_f64().unwrap().min(1e-6);
            assert!(
                (change.total_change - expected).abs() <= tol,
                "total_change={} pin={expected}+-{tol}",
                change.total_change
            );
            assert!(change.total_change >= pin["change"]["total_change_min"].as_f64().unwrap());
            // Exact mechanism Shapley of the planted y-only intercept shift: the whole change
            // belongs to y and none to the unchanged x.
            let grid = distribution_change_grid();
            let planted = grid["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|case| case["id"] == "y_intercept_plus_five")
                .unwrap();
            let grid_tol =
                grid["comparison"]["sampled_absolute_tolerance"].as_f64().unwrap().min(1e-6);
            let contribution = |variable: u32| {
                change
                    .contributions
                    .iter()
                    .find(|c| c.component.variable() == VariableId::from_raw(variable))
                    .map_or(0.0, |c| c.contribution)
            };
            for (name, variable) in [("x", 0), ("y", 1)] {
                let truth = planted["component_contributions"][name].as_f64().unwrap();
                assert!(
                    (contribution(variable) - truth).abs() <= grid_tol,
                    "{name} contribution {} vs exact Shapley {truth}",
                    contribution(variable)
                );
            }
            assert!(result.posterior.is_none());
        } else {
            let posterior = result.posterior.as_ref().expect("Bayesian change attribution draws");
            assert_eq!(posterior.draws.n_draws, 24);
            // Observed: total 4.984 (prior shrinkage), carrying component 5.0 + 1e-10.
            let tolerance = pin["change"]["tolerance"].as_f64().unwrap().min(0.05);
            assert!((posterior.summaries.mean[0] - expected).abs() < tolerance);
            let component_means: f64 = posterior.summaries.mean[1..].iter().sum();
            assert!((component_means - posterior.summaries.mean[0]).abs() < 1e-6);
            // Planted y-only intercept shift: one component carries the whole change.
            let mut components = posterior.summaries.mean[1..].to_vec();
            components.sort_by(f64::total_cmp);
            let (last, rest) = components.split_last().unwrap();
            assert!((last - expected).abs() < 1e-6, "carrying component {last}");
            assert!(rest.iter().all(|c| c.abs() < tolerance), "uncarrying components {rest:?}");
            assert!(has_diagnostic(result, "gcm.attribution.bayesian"));
        }
    })
}

fn temporal_anomaly(accepted: bool, bayesian: bool) -> Run {
    let builder = temporal_builder(anomaly_series(200.0), accepted)
        .query(anomaly_query())
        .inference(inference_of(bayesian, 4));
    let pin = staged_pin();
    Run::new(builder, SEED, move |_, result| {
        assert_scores(result, &pin, &LAG_ONE_IT_SCORES, 1);
        assert_eq!(result.posterior.is_some(), bayesian);
        if bayesian {
            // The block Bayesian bootstrap publishes its posterior and credible interval.
            assert!(result.effect().is_finite());
            assert_eq!(interval_method(result), Some(IntervalMethod::PosteriorQuantile));
            assert!(has_diagnostic(result, "gcm.attribution.block_bayesian_bootstrap"));
        } else {
            assert_eq!(interval_method(result), Some(IntervalMethod::None));
            assert!(has_diagnostic(result, "gcm.attribution.lag_aligned"));
        }
    })
}

#[allow(clippy::float_cmp, reason = "the pinned shift is an exact planted value")]
fn temporal_change(accepted: bool, bayesian: bool) -> Run {
    let builder = temporal_builder(change_series(0.0), accepted)
        .query(CausalQuery::ChangeAttribution(change_query()))
        .inference(inference_of(bayesian, 4));
    let pin = staged_pin();
    Run::new(builder, SEED, move |_, result| {
        assert_eq!(pin["change"]["total_change"].as_f64().unwrap(), 5.0);
        let expected = complete_window_mean_shift(0.0);
        assert!((expected - 4.9).abs() < 1e-12);
        // The original 0.1 model-sampling band around the complete-window truth.
        let tolerance = pin["change"]["tolerance"].as_f64().unwrap().min(0.1);
        let total = result.change_attribution().expect("change attribution").total_change;
        assert!((total - expected).abs() < tolerance, "known population mean shift: {total}");
        assert_eq!(result.posterior.is_some(), bayesian);
        if bayesian {
            // The band of the four-draw estimate; its center is the DGP mean difference.
            assert!(result.effect().is_finite());
            assert!(
                (result.effect() - expected).abs() < 0.5,
                "posterior mean {} stays near the shift {expected}",
                result.effect()
            );
            assert_eq!(interval_method(result), Some(IntervalMethod::PosteriorQuantile));
            assert!(has_diagnostic(result, "gcm.attribution.block_bayesian_bootstrap"));
        } else {
            assert_eq!(interval_method(result), Some(IntervalMethod::None));
        }
    })
}

// ---------------------------------------------------------------------------------------------
// Refuter states of the DAG and TemporalDag designs.

/// The fixture's table: `planted` moves the declared row to the declared extreme.
fn refuter_table(truth: &Value, planted: bool) -> TabularData {
    let dgp = &truth["dgp"];
    let rows = usize::try_from(dgp["rows"].as_u64().unwrap()).unwrap();
    let row = usize::try_from(dgp["planted_row"].as_u64().unwrap()).unwrap();
    let mut x: Vec<f64> =
        (0..rows).map(|i| (1.37 * i as f64).sin() + 0.5 * (0.91 * i as f64).cos()).collect();
    if planted {
        x[row] = dgp["planted_x"].as_f64().unwrap();
    }
    let mut y: Vec<f64> =
        (0..rows).map(|i| 1.0 + 2.0 * x[i] + 0.3 * (2.17 * i as f64).sin()).collect();
    if planted {
        y[row] += dgp["lift"].as_f64().unwrap();
    }
    TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap()
}

/// The fixture's series: `planted` moves one period of `x` to the declared extreme and lifts the
/// next period's outcome.
fn refuter_series(truth: &Value, planted: bool) -> TimeSeriesData {
    let d = &truth["series"];
    let rows = usize::try_from(d["rows"].as_u64().unwrap()).unwrap();
    let at = usize::try_from(d["planted_position"].as_u64().unwrap()).unwrap();
    let mut x: Vec<f64> =
        (0..rows).map(|t| (0.37 * t as f64).sin() + 0.5 * (1.1 * t as f64).cos()).collect();
    if planted {
        x[at] = d["planted_x"].as_f64().unwrap();
    }
    let y: Vec<f64> = (0..rows)
        .map(|t| {
            let lag = if t > 0 { x[t - 1] } else { 0.0 };
            let base = 1.0 + 2.0 * lag + 0.3 * (2.17 * t as f64).sin();
            if planted && t == at + 1 { base + d["lift"].as_f64().unwrap() } else { base }
        })
        .collect();
    TimeSeriesData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())], 1).unwrap()
}

#[allow(
    clippy::fn_params_excessive_bools,
    reason = "Each flag selects an independent validation factor in this fixture."
)]
fn refuter_builder(
    truth: &Value,
    temporal: bool,
    planted: bool,
    accepted: bool,
    bayesian: bool,
) -> StudyBuilder {
    let inference = inference_of(bayesian, if temporal { 8 } else { 24 });
    let builder = if temporal {
        temporal_builder(refuter_series(truth, planted), accepted)
    } else {
        dag_builder(refuter_table(truth, planted), accepted)
    };
    builder.query(anomaly_query()).inference(inference)
}

fn chain_refuters(case: &Case, temporal: bool) -> Run {
    let (accepted, bayesian) = (case.accepted(), case.bayesian());
    let truth = refuter_pin();
    let builder = refuter_builder(&truth, temporal, false, accepted, bayesian);
    Run::new(builder, REFUTER_SEED, move |case, clean| {
        let verdicts = &truth["expected_verdicts"];
        let clean_passes = verdicts["clean_subset_stability_passes"].as_bool().unwrap();
        let planted_passes = verdicts["planted_subset_stability_passes"].as_bool().unwrap();
        assert!(clean_passes && !planted_passes);
        let full = case.suite() == RefuteSuite::Full;
        let planted = refuter_builder(&truth, temporal, true, case.accepted(), case.bayesian())
            .refute(case.suite())
            .build()
            .unwrap_or_else(|e| panic!("planted build: {e}"))
            .run(&ExecutionContext::for_tests(REFUTER_SEED))
            .unwrap_or_else(|e| panic!("planted run: {e}"));
        let tag = format!("accepted={}, full={full}", case.accepted());
        assert_eq!(
            refutation(clean, "target.subset_stability").passed,
            clean_passes,
            "clean, {tag}"
        );
        if temporal {
            // Dropping the planted period refits a different mechanism. Compare its tail to the
            // clean series, without assuming a particular clean tail: complete-window refits
            // omit anchors without observed history and change the replicate spread.
            let tail =
                |result: &StudyResult| refutation(result, "target.subset_stability").comparison;
            assert!(
                tail(&planted) < 0.2 && tail(&planted) < tail(clean),
                "{tag}: planted {}, clean {}",
                tail(&planted),
                tail(clean)
            );
            if !full {
                assert_eq!(
                    refutation(&planted, "target.subset_stability").passed,
                    planted_passes,
                    "planted, {tag}"
                );
            }
        } else {
            assert_eq!(
                refutation(&planted, "target.subset_stability").passed,
                planted_passes,
                "planted, {tag}"
            );
        }
        if full {
            let bootstrap = refutation(clean, "target.bootstrap_stability");
            assert!(bootstrap.passed, "{tag}");
            if temporal {
                // The block resample is gathered, so it moves the vector at all.
                assert!(
                    (bootstrap.refuted_ate - bootstrap.original_ate).abs() > 1e-6,
                    "the block bootstrap must resample the series"
                );
            }
        } else {
            let bootstrap = |r: &antecedent_validate::RefutationReport| {
                r.refuter.as_ref() == "target.bootstrap_stability"
            };
            assert!(!clean.refutations.iter().any(bootstrap), "{tag}");
        }
    })
}
