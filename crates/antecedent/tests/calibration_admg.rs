//! Repeated-sampling coverage of the ADMG front-door coordinates at the
//! facade level: the Frequentist and Bayesian `functional.effect` average
//! effect and the Bayesian `functional.distribution` interventional
//! distribution, on explicit and accepted structure.
//!
//! Binary front-door law with a latent `u` confounding `t` and `y`
//! (columns `t, m, y`; ADMG `t -> m -> y`, `t <-> y`):
//! `u ~ Bern(1/2)`, `t | u ~ Bern(0.3 + 0.4u)`, `m | t ~ Bern(0.2 + 0.6t)`,
//! `y | m, u ~ Bern(0.1 + 0.4m + 0.3u)`. Then `E[Y | do(M = m)] = 0.25 + 0.4m`,
//! `P(Y = 1 | do(T = t)) = 0.25 + 0.4·(0.2 + 0.6t)`, so
//! `P(Y = 1 | do(T = 1)) = 0.57` and the ATE is `0.24`.
//!
//! Every test scores exactly the interval the study reports by default (the
//! Study's default bootstrap for the Frequentist effect, the facade's default
//! Bayesian configuration) at 0.95, and the same construction at 0.90 from the
//! same replicates (`common::reported`). Replicate 0 checks that accepted
//! structure and the cheap / full validation suites report the identical
//! interval, so one measurement covers every supported structure × validation
//! coordinate. Every tally is keyed through [`keyed`], this file's one
//! emission point: the key states only the emitting test, the DGP and the
//! scored interval method, and the construction each record describes is read
//! from the runtime by binding every scored execution
//! (`common::calibration_bind`).
//!
//! Ignored tests run via `scripts/measure_calibration.sh` (release build).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use antecedent::discovery::{GraphPosterior, SamplingSummary};
use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ExecutionContext, Intervention,
    InterventionalDistributionQuery, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::GraphPosteriorAtomKind;
use antecedent_discovery::adjacency_mask::adjacency_mask_from_admg;
use antecedent_graph::{Admg, DenseNodeId};
use antecedent_prob::InferenceDiagnostics;
use common::calibration::{
    CoverageTally, RecordKey, SampleGrid, map_replicates, n_sim, stream_seed,
};
use common::calibration_bind::bind_all;
use common::reported::{
    GATE_LEVEL, REPORTED_LEVEL, gate, gate_at, posterior_pair, record_pair, scalar_normal_pair,
    scalar_reported_se, skip_pair,
};

// ---------------------------------------------------------------- emission

/// The coordinate a test measures: what it asserts about the plan, and which
/// reported interval its records score. The construction itself is never
/// declared here — it is bound from each execution.
#[derive(Clone, Copy)]
struct Cell {
    query: &'static str,
    estimator: &'static str,
    interval_method: &'static str,
}

const N: usize = 1000;
const DGP: &str = "frontdoor_data";

/// This file's single coverage-record emission point: `test` is the emitting
/// `#[test] fn`'s own name, and the record's construction is read from the
/// runtime when the scored executions are bound.
fn keyed(test: &'static str, cell: Cell, level: f64) -> CoverageTally {
    CoverageTally::for_record(RecordKey { test, dgp: DGP, interval: cell.interval_method }, level)
}

fn keyed_pair(test: &'static str, cell: Cell) -> [CoverageTally; 2] {
    [keyed(test, cell, REPORTED_LEVEL), keyed(test, cell, GATE_LEVEL)]
}

// ---------------------------------------------------------------- DGP

const ATE_TRUTH: f64 = 0.24;
const P_Y1_DO_T1: f64 = 0.57;

/// This suite's uniform stream. The tag names the stream; the body is the
/// harness's one LCG, so the draws are unchanged.
fn uniform(seed: u64) -> impl FnMut() -> f64 {
    common::calibration::uniform(seed, 0xF0_0D00_0F0D)
}

fn frontdoor_data(n: usize, seed: u64) -> TabularData {
    let (t, m, y) = frontdoor_columns(n, seed);
    TabularData::from_f64_columns([("t", t.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

/// The plug-in front-door `P(Y = 1 | do(T = t))`, by counting the rows:
/// `sum_m P(m | t) sum_t' P(Y = 1 | t', m) P(t')`.
fn counted_frontdoor(cols: &(Vec<f64>, Vec<f64>, Vec<f64>), t_level: f64) -> f64 {
    let (t, m, y) = cols;
    let n = t.len() as f64;
    let count = |tv: Option<f64>, mv: Option<f64>, yv: Option<f64>| -> f64 {
        (0..t.len())
            .filter(|&i| {
                tv.is_none_or(|v| t[i] == v)
                    && mv.is_none_or(|v| m[i] == v)
                    && yv.is_none_or(|v| y[i] == v)
            })
            .count() as f64
    };
    [0.0, 1.0]
        .into_iter()
        .map(|mv| {
            let p_m = count(Some(t_level), Some(mv), None) / count(Some(t_level), None, None);
            let inner: f64 = [0.0, 1.0]
                .into_iter()
                .map(|tp| {
                    count(Some(tp), Some(mv), Some(1.0)) / count(Some(tp), Some(mv), None)
                        * count(Some(tp), None, None)
                        / n
                })
                .sum();
            p_m * inner
        })
        .sum()
}

fn frontdoor_columns(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut u01 = uniform(seed);
    let (mut t, mut m, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let u = f64::from(u01() < 0.5);
        t[i] = f64::from(u01() < 0.3 + 0.4 * u);
        m[i] = f64::from(u01() < 0.2 + 0.6 * t[i]);
        y[i] = f64::from(u01() < 0.1 + 0.4 * m[i] + 0.3 * u);
    }
    (t, m, y)
}

fn frontdoor_admg() -> Admg {
    let mut g = Admg::with_variables(3);
    g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    g.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    g.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    g
}

/// One fully identified ADMG graph-posterior atom (weight 1) over the
/// front-door graph: the study reports structure `graph_posterior` and the
/// single atom publishes its own interval.
fn frontdoor_admg_gp() -> GraphPosterior {
    let graph = frontdoor_admg();
    let n = graph.node_count();
    GraphPosterior::from_atoms(
        n,
        vec![1.0],
        vec![adjacency_mask_from_admg(&graph).unwrap()],
        vec![0.0; n * n],
        vec![0.0; n * n],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("admg_graph_posterior_average_effect"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Admg)
}

/// The facade's default Bayesian configuration (Python `Bayesian()`).
fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::laplace())
}

/// How the front-door structure reaches the study.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Structure {
    Explicit,
    Accepted,
    /// One identified atom, so the study reports structure `graph_posterior`.
    GraphPosterior,
}

/// Build and run the study, returning it beside its result so the scored
/// execution can be bound to a record-keyed tally.
fn run(
    data: &TabularData,
    query: CausalQuery,
    inference: InferenceMode,
    structure: Structure,
    suite: RefuteSuite,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let builder = Study::tabular(data.clone());
    let builder = match structure {
        Structure::Explicit => builder.graph(frontdoor_admg()),
        Structure::Accepted => builder.graph(AcceptedGraph::from(frontdoor_admg())),
        Structure::GraphPosterior => builder.graph_posterior(frontdoor_admg_gp()),
    };
    let study = builder.query(query).inference(inference).refute(suite).build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

fn ate_query() -> CausalQuery {
    CausalQuery::AverageEffect(AverageEffectQuery::with_levels(
        VariableId::from_raw(0),
        VariableId::from_raw(2),
        0.0,
        1.0,
    ))
}

fn distribution_query() -> CausalQuery {
    CausalQuery::Distribution(InterventionalDistributionQuery::new(
        VariableId::from_raw(2),
        [Intervention::set(VariableId::from_raw(0), Value::f64(1.0))],
    ))
}

type Extract = fn(&StudyResult) -> [Option<(f64, f64)>; 2];

/// Score `extract(result)` against `truth`; replicate 0 checks the supported
/// structure × validation coordinates report the same interval.
#[allow(
    clippy::too_many_arguments,
    reason = "one calibration cell per call: test, cell, query, inference, suites, extractor, truth and seed family are the cell coordinates, written out at the call so the table of cells reads literally"
)]
fn coverage(
    test: &'static str,
    cell: Cell,
    query: fn() -> CausalQuery,
    inference: fn() -> InferenceMode,
    suites: &[RefuteSuite],
    extract: Extract,
    truth: f64,
    family: u64,
) -> [CoverageTally; 2] {
    coverage_on(test, cell, Structure::Explicit, query, inference, suites, extract, truth, family)
}

/// [`coverage`] for the study built on `structure`; replicate 0 checks the
/// validation suites on that structure (and accepted structure, which is
/// supported beside the explicit one only).
#[allow(
    clippy::too_many_arguments,
    reason = "one calibration cell per call: test, cell, structure, query, inference, suites, extractor, truth and seed family are the cell coordinates"
)]
fn coverage_on(
    test: &'static str,
    cell: Cell,
    structure: Structure,
    query: fn() -> CausalQuery,
    inference: fn() -> InferenceMode,
    suites: &[RefuteSuite],
    extract: Extract,
    truth: f64,
    family: u64,
) -> [CoverageTally; 2] {
    let mut tallies = keyed_pair(test, cell);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(family, rep);
        let data = frontdoor_data(SampleGrid::HEAVY.n(N), seed);
        let (study, result) = run(&data, query(), inference(), structure, RefuteSuite::None, seed)?;
        let pair = extract(&result);
        if rep == 0 {
            assert_eq!(result.logical_plan.estimator.as_deref(), Some(cell.estimator));
            assert!(pair[0].is_some(), "{}: the default run must report an interval", cell.query);
            let accepted = (structure == Structure::Explicit)
                .then_some((Structure::Accepted, RefuteSuite::None));
            for (other_structure, suite) in
                accepted.into_iter().chain(suites.iter().map(|&s| (structure, s)))
            {
                let (_, other) = run(&data, query(), inference(), other_structure, suite, seed)
                    .expect("supported coordinate runs");
                assert_eq!(extract(&other), pair, "{other_structure:?} {suite:?}");
            }
        }
        Some((study, result, pair))
    });
    for scored in &runs {
        let Some((study, result, pair)) = scored else {
            skip_pair(&mut tallies);
            continue;
        };
        let [reported, gated] = &mut tallies;
        bind_all(&mut [reported, gated], study, result);
        record_pair(&mut tallies, *pair, truth);
    }
    tallies
}

/// The Frequentist `functional.effect` result carries only the bootstrap SE
/// (its analytic SE is NaN), so the reported interval is `ate ± z·se_boot`
/// at the Study's default 199 replicates.
#[doc = "antecedent-calibration-group 500 grid"]
#[doc = "antecedent-calibration-assay matrix:AverageEffect/Admg/explicit/Frequentist/none all_observed.mean cov.average_effect.admg.frequentist.bootstrap_se.l90.average_effect_admg_frontdoor_frequentist_nominal_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:AverageEffect/Admg/explicit/Frequentist/none all_observed.mean cov.average_effect.admg.frequentist.bootstrap_se.l95.average_effect_admg_frontdoor_frequentist_nominal_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn average_effect_admg_frontdoor_frequentist_nominal_coverage() {
    let cell = Cell {
        query: "AverageEffect",
        estimator: "functional.effect",
        interval_method: "bootstrap_se",
    };
    let tallies = coverage(
        "average_effect_admg_frontdoor_frequentist_nominal_coverage",
        cell,
        ate_query,
        || InferenceMode::Frequentist,
        &[RefuteSuite::Cheap, RefuteSuite::Full],
        |result| {
            assert_eq!(scalar_reported_se(result).1, "bootstrap_se", "bootstrap SE reported");
            scalar_normal_pair(result)
        },
        ATE_TRUTH,
        0x110_0101,
    );
    gate(&tallies, &[None, None]);
}

/// Bayesian `functional.effect` posterior (Bayesian-bootstrap Dirichlet row
/// law over the identified CPT factors): the published `q025` / `q975`.
#[doc = "antecedent-calibration-group 501 grid"]
#[doc = "antecedent-calibration-assay matrix:AverageEffect/Admg/explicit/Bayesian/none all_observed.mean cov.average_effect.admg.bayesian.posterior_quantile.l90.average_effect_admg_frontdoor_bayesian_nominal_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:AverageEffect/Admg/explicit/Bayesian/none all_observed.mean cov.average_effect.admg.bayesian.posterior_quantile.l95.average_effect_admg_frontdoor_bayesian_nominal_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn average_effect_admg_frontdoor_bayesian_nominal_coverage() {
    let cell = Cell {
        query: "AverageEffect",
        estimator: "functional.effect",
        interval_method: "posterior_quantile",
    };
    let tallies = coverage(
        "average_effect_admg_frontdoor_bayesian_nominal_coverage",
        cell,
        ate_query,
        bayes,
        &[RefuteSuite::Cheap, RefuteSuite::Full],
        |result| {
            let col =
                result.posterior.as_ref().and_then(antecedent::CausalPosterior::effect_column);
            col.map_or([None, None], |col| posterior_pair(result, col))
        },
        ATE_TRUTH,
        0x110_0102,
    );
    gate_at(&tallies, &[[Some(0.936), None, None], [Some(0.878), None, None]]);
}

/// Bayesian `functional.distribution` `P(Y = 1 | do(T = 1))`: the effect
/// column is the binary mean, the `Y = 1` atom (checked in replicate 0 of the
/// shape test).
#[doc = "antecedent-calibration-group 504 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionalDistribution/Admg/explicit/Bayesian/none all_observed cov.interventional_distribution.admg.bayesian.posterior_quantile.l90.interventional_distribution_admg_frontdoor_bayesian_nominal_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:InterventionalDistribution/Admg/explicit/Bayesian/none all_observed cov.interventional_distribution.admg.bayesian.posterior_quantile.l95.interventional_distribution_admg_frontdoor_bayesian_nominal_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn interventional_distribution_admg_frontdoor_bayesian_nominal_coverage() {
    let cell = Cell {
        query: "InterventionalDistribution",
        estimator: "functional.distribution",
        interval_method: "posterior_quantile",
    };
    let tallies = coverage(
        "interventional_distribution_admg_frontdoor_bayesian_nominal_coverage",
        cell,
        distribution_query,
        bayes,
        &[],
        |result| {
            let col =
                result.posterior.as_ref().and_then(antecedent::CausalPosterior::effect_column);
            col.map_or([None, None], |col| posterior_pair(result, col))
        },
        P_Y1_DO_T1,
        0x110_0103,
    );
    // Grid point 1's first pass draws 0.912 (0.95) / 0.873 (0.90) at 400
    // replicates; the recheck re-measures at 2000 to 0.941 (floor 0.940) and
    // 0.890 (floor 0.887), both above the precision floor, so the cell gates at
    // nominal — the recheck, not a named boundary, carries it.
    gate(&tallies, &[None, None]);
}

/// The same Frequentist `functional.effect` average effect under a graph
/// posterior whose single atom is the front-door ADMG.
#[doc = "antecedent-calibration-group 502 grid"]
#[doc = "antecedent-calibration-assay matrix:AverageEffect/Admg/graph_posterior/Frequentist/none all_observed.mean cov.average_effect.admg.frequentist.bootstrap_se.l90.average_effect_admg_graph_posterior_frequentist_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:AverageEffect/Admg/graph_posterior/Frequentist/none all_observed.mean cov.average_effect.admg.frequentist.bootstrap_se.l95.average_effect_admg_graph_posterior_frequentist_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn average_effect_admg_graph_posterior_frequentist_nominal_coverage() {
    let cell = Cell {
        query: "AverageEffect",
        estimator: "functional.effect",
        interval_method: "bootstrap_se",
    };
    let tallies = coverage_on(
        "average_effect_admg_graph_posterior_frequentist_nominal_coverage",
        cell,
        Structure::GraphPosterior,
        ate_query,
        || InferenceMode::Frequentist,
        &[RefuteSuite::Cheap, RefuteSuite::Full],
        |result| {
            assert_eq!(scalar_reported_se(result).1, "bootstrap_se", "bootstrap SE reported");
            scalar_normal_pair(result)
        },
        ATE_TRUTH,
        0x110_0111,
    );
    gate(&tallies, &[None, None]);
}

/// The same Bayesian `functional.effect` posterior under a graph posterior
/// whose single atom is the front-door ADMG.
#[doc = "antecedent-calibration-group 503 grid"]
#[doc = "antecedent-calibration-assay matrix:AverageEffect/Admg/graph_posterior/Bayesian/none all_observed.mean cov.average_effect.admg.bayesian.posterior_quantile.l90.average_effect_admg_graph_posterior_bayesian_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:AverageEffect/Admg/graph_posterior/Bayesian/none all_observed.mean cov.average_effect.admg.bayesian.posterior_quantile.l95.average_effect_admg_graph_posterior_bayesian_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn average_effect_admg_graph_posterior_bayesian_nominal_coverage() {
    let cell = Cell {
        query: "AverageEffect",
        estimator: "functional.effect",
        interval_method: "posterior_quantile",
    };
    let tallies = coverage_on(
        "average_effect_admg_graph_posterior_bayesian_nominal_coverage",
        cell,
        Structure::GraphPosterior,
        ate_query,
        bayes,
        &[RefuteSuite::Cheap, RefuteSuite::Full],
        |result| {
            let col =
                result.posterior.as_ref().and_then(antecedent::CausalPosterior::effect_column);
            col.map_or([None, None], |col| posterior_pair(result, col))
        },
        ATE_TRUTH,
        0x110_0112,
    );
    gate(&tallies, &[None, None]);
}

/// Each coordinate publishes the interval its coverage test scores.
#[test]
fn admg_frontdoor_coordinates_publish_the_scored_interval() {
    let data = frontdoor_data(600, 3);
    let cols = frontdoor_columns(600, 3);
    let plug_in_do1 = counted_frontdoor(&cols, 1.0);
    let plug_in_ate = plug_in_do1 - counted_frontdoor(&cols, 0.0);
    // The sample is large enough that the plug-in sits near the generating 0.24, so a
    // wrong adjustment (the confounded contrast is far from it) cannot pass either check.
    assert!((plug_in_ate - ATE_TRUTH).abs() < 0.1, "{plug_in_ate}");
    let (_, freq) = run(
        &data,
        ate_query(),
        InferenceMode::Frequentist,
        Structure::Explicit,
        RefuteSuite::None,
        3,
    )
    .expect("the Frequentist coordinate runs");
    assert!(
        freq.estimate().as_effect().unwrap().se_analytic().is_nan(),
        "functional.effect has no analytic SE"
    );
    assert_eq!(
        freq.estimate().as_effect().unwrap().uncertainty.bootstrap.replicates_ok,
        Some(199),
        "Study default bootstrap"
    );
    assert!(scalar_normal_pair(&freq)[0].is_some());
    let ate = freq.estimate().as_effect().unwrap().ate;
    assert!((ate - plug_in_ate).abs() < 1e-12, "functional ate {ate} vs counted {plug_in_ate}");
    let (_, dist) =
        run(&data, distribution_query(), bayes(), Structure::Explicit, RefuteSuite::None, 3)
            .expect("the Bayesian distribution coordinate runs");
    let posterior = dist.posterior.as_ref().unwrap();
    let col = posterior.effect_column().unwrap();
    let atoms = &dist.distribution().unwrap().atoms;
    let one = atoms.iter().position(|a| a.outcomes[0].1.as_f64() == Some(1.0)).unwrap();
    assert_eq!(
        posterior.draws.column(col).unwrap(),
        posterior.draws.column(col + 1 + one).unwrap(),
        "the effect column is the P(Y = 1) atom"
    );
    // The reported atom mass is the Dirichlet posterior mean of the front-door mass, which is
    // centred on the counted plug-in (the row-law prior shifts it by O(1/n)).
    assert!(
        (atoms[one].probability - plug_in_do1).abs() < 0.02,
        "atom {} vs counted {plug_in_do1}",
        atoms[one].probability
    );
    assert!(posterior_pair(&dist, col)[0].is_some());
}
