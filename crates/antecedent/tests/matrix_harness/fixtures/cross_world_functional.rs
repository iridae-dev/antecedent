//! An interventional distribution, a path-restricted natural effect and a mediation decomposition
//! on a static graph class: a DAG, an ADMG, a temporal ADMG, a CPDAG and a PAG, supplied,
//! accepted or as a graph posterior, on both inference sides and under every validation suite.
//!
//! * A supplied or accepted DAG is held to the frozen tables and closed forms of
//!   `assurance/verification/conformance/estimate/functional_validation` (the discrete chain
//!   `t -> m -> y` with path effect 0.3 and the confounded binary table with intervention mean
//!   0.7) and to `assurance/verification/conformance/estimate/staged_static_kinds` (the linear
//!   mediation with natural direct effect 1.8), with the report counts of each suite.
//! * An ADMG, a temporal ADMG, a CPDAG and a PAG are held to the enumerated truths of
//!   `admg_frontdoor_distribution` and `interventional_distribution_classes` (the law of the
//!   outcome under `do(t = 1)`), `path_specific_mixed_graphs` and `mediation_mixed_graphs`: an
//!   independent generator enumerates the noise cells of the structural models and evaluates the
//!   cross-world assignment on each, with no identification formula involved, and the retained
//!   tables are the exact observed law. The validation states resample the table, so they run on
//!   the same law at more rows.
//! * A graph posterior is held to the posterior-weighted mean of each atom's own identified
//!   functional (`functional_graph_posterior_mixtures`): an atom the identifier refuses is
//!   unidentified posterior mass, never redistributed.
//!
//! Factored from `distribution_validation_route_evidence.rs`,
//! `interventional_distribution_class_route_evidence.rs`,
//! `path_specific_mixed_graph_route_evidence.rs`, `mediation_mixed_graph_route_evidence.rs`,
//! `functional_graph_posterior_mixture_truth.rs`, `supported_static_cells.rs`,
//! `bayesian_functional_routes.rs`, `prepared_analysis.rs` and `staged_static_kinds.rs`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::support::{SupportGraphClass as G, SupportQuery as Q};
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, IdentifierId, InferenceMode, IntoGraphInput,
    RefuteSuite, Study, StudyBuilder, StudyResult,
};
use antecedent_core::{
    CausalQuery, IdentificationStatus, Intervention, InterventionalDistributionQuery,
    MediationContrast, MediationQuery, PathSpecificEffectQuery, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::{
    GraphPosterior, GraphPosteriorAtomKind, SamplingSummary, adjacency_mask_from_admg,
    adjacency_mask_from_cpdag, set_edge,
};
use antecedent_graph::{Admg, Cpdag, Dag, DenseNodeId, Pag, TemporalAdmg};
use antecedent_prob::InferenceDiagnostics;
use serde_json::Value as Json;

use crate::matrix_harness::{Case, Run};

fn json(text: &str) -> Json {
    serde_json::from_str(text).unwrap()
}

fn front_door_pin() -> Json {
    json(include_str!(
        "../../../../../assurance/verification/conformance/estimate/admg_frontdoor_distribution/expected.json"
    ))
}

fn class_pin() -> Json {
    json(include_str!(
        "../../../../../assurance/verification/conformance/estimate/interventional_distribution_classes/expected.json"
    ))
}

fn path_pin() -> Json {
    json(include_str!(
        "../../../../../assurance/verification/conformance/estimate/path_specific_mixed_graphs/expected.json"
    ))
}

fn mediation_pin() -> Json {
    json(include_str!(
        "../../../../../assurance/verification/conformance/estimate/mediation_mixed_graphs/expected.json"
    ))
}

fn staged_pin() -> Json {
    json(include_str!(
        "../../../../../assurance/verification/conformance/estimate/staged_static_kinds/expected.json"
    ))
}

fn validation_pin() -> Json {
    json(include_str!(
        "../../../../../assurance/verification/conformance/estimate/functional_validation/expected.json"
    ))
}

fn mixture_pin() -> Json {
    json(include_str!(
        "../../../../../assurance/verification/conformance/estimate/functional_graph_posterior_mixtures/expected.json"
    ))
}

// ---------------------------------------------------------------------------------------------
// Shared helpers.
// ---------------------------------------------------------------------------------------------

fn attach(
    builder: StudyBuilder,
    graph: impl IntoGraphInput + Into<AcceptedGraph>,
    accepted: bool,
) -> StudyBuilder {
    if accepted { builder.graph(graph.into()) } else { builder.graph(graph) }
}

fn dag_of(n: u32, edges: &[(u32, u32)]) -> Dag {
    let mut dag = Dag::with_variables(n);
    for &(s, t) in edges {
        dag.insert_directed(DenseNodeId::from_raw(s), DenseNodeId::from_raw(t)).unwrap();
    }
    dag
}

fn columns_of(case: &Json) -> Vec<&str> {
    case["columns"].as_array().unwrap().iter().map(|column| column.as_str().unwrap()).collect()
}

/// The table's rows with every count multiplied by `scale`; `interleave` reads them in a fixed
/// interleaved order, so that consecutive rows (the blocks a `TemporalAdmg` draw weights
/// together) do not follow the sorted cells of the table.
fn expand(case: &Json, scale: u64, interleave: bool) -> TabularData {
    let columns = columns_of(case);
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); columns.len()];
    for cell in case["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap() * scale).unwrap();
        for (index, name) in columns.iter().enumerate() {
            values[index].extend(std::iter::repeat_n(cell[*name].as_f64().unwrap(), count));
        }
    }
    if interleave {
        let rows = values[0].len();
        let order: Vec<usize> = (0..rows).map(|row| (row * 97) % rows).collect();
        assert_eq!(order.iter().collect::<std::collections::BTreeSet<_>>().len(), rows);
        values =
            values.iter().map(|column| order.iter().map(|&row| column[row]).collect()).collect();
    }
    let pairs: Vec<(&str, &[f64])> =
        columns.iter().zip(&values).map(|(name, values)| (*name, values.as_slice())).collect();
    TabularData::from_f64_columns(pairs).unwrap()
}

fn node(case: &Json, name: &str) -> u32 {
    let index = columns_of(case).iter().position(|column| *column == name).unwrap();
    u32::try_from(index).unwrap()
}

fn variable(case: &Json, name: &str) -> VariableId {
    VariableId::from_raw(node(case, name))
}

fn edges(case: &Json, key: &str) -> Vec<(DenseNodeId, DenseNodeId)> {
    case["graph"][key]
        .as_array()
        .map(|list| {
            list.iter()
                .map(|edge| {
                    (
                        DenseNodeId::from_raw(node(case, edge[0].as_str().unwrap())),
                        DenseNodeId::from_raw(node(case, edge[1].as_str().unwrap())),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

fn variable_count(case: &Json) -> u32 {
    u32::try_from(columns_of(case).len()).unwrap()
}

fn admg(case: &Json) -> Admg {
    let mut admg = Admg::with_variables(variable_count(case));
    for (from, to) in edges(case, "directed_edges") {
        admg.insert_directed(from, to).unwrap();
    }
    for (left, right) in edges(case, "bidirected_edges") {
        admg.insert_bidirected(left, right).unwrap();
    }
    admg
}

/// The Markovian graph with every edge oriented: a class with a single completion.
fn compelled_cpdag(case: &Json) -> Cpdag {
    let mut cpdag = Cpdag::with_variables(variable_count(case));
    for (from, to) in edges(case, "directed_edges") {
        cpdag.insert_directed(from, to).unwrap();
    }
    cpdag
}

/// The Markovian graph with every mark decided: each edge out of the treatment and into the
/// outcome is visible because of the root that points into the treatment.
fn decided_pag(case: &Json) -> Pag {
    let mut pag = Pag::with_variables(variable_count(case));
    for (from, to) in edges(case, "directed_edges") {
        pag.insert_directed(from, to).unwrap();
    }
    pag
}

/// The structure of a mixed-graph or class design, supplied or accepted.
fn bind_class(
    builder: StudyBuilder,
    class: G,
    accepted: bool,
    case: &Json,
) -> Result<StudyBuilder, String> {
    Ok(match class {
        G::Admg => attach(builder, admg(case), accepted),
        G::TemporalAdmg => attach(
            builder,
            TemporalAdmg::from_static_contemporaneous(&admg(case)).unwrap(),
            accepted,
        ),
        G::Cpdag => attach(builder, compelled_cpdag(case), accepted),
        G::Pag => attach(builder, decided_pag(case), accepted),
        other => return Err(format!("no mixed-graph design for {other:?}")),
    })
}

fn is_mixed(class: G) -> bool {
    matches!(class, G::Admg | G::TemporalAdmg | G::Cpdag | G::Pag)
}

fn refuter_names(result: &StudyResult) -> Vec<&str> {
    result.refutations.iter().map(|r| r.refuter.as_ref()).collect()
}

fn probability_of(result: &StudyResult, level: f64) -> f64 {
    result
        .distribution()
        .expect("distribution result")
        .atoms
        .iter()
        .find(|atom| atom.outcomes.iter().any(|(_, value)| *value == Value::f64(level)))
        .unwrap_or_else(|| panic!("no atom at {level}"))
        .probability
}

// ---------------------------------------------------------------------------------------------
// An interventional distribution.
// ---------------------------------------------------------------------------------------------

/// Distance of a refit replicate centre from its expected value.
const REFIT_TOLERANCE: f64 = 2.0e-2;

/// The share of rows with `y = 1`, counted from the contingency table.
fn observed_share(case: &Json, outcome: &str) -> f64 {
    let (mut ones, mut total) = (0.0, 0.0);
    for cell in case["contingency_table"].as_array().unwrap() {
        let count = cell["count"].as_f64().unwrap();
        total += count;
        if cell[outcome].as_f64().unwrap() > 0.5 {
            ones += count;
        }
    }
    ones / total
}

/// The refuter states of an interventional law against values derived from the table: the
/// placebo centre is the observed marginal share of the outcome counted from the rows, and the
/// stability refuters stay at the enumerated law.
fn assert_distribution_refuter_state(
    label: &str,
    result: &StudyResult,
    truth_one: f64,
    observed_one: f64,
    case: &Case,
) {
    let distribution = result.distribution().expect("distribution result");
    // The refuted vector lists the atoms by outcome value, so its first coordinate is the lowest
    // level the table carries.
    let lowest = distribution
        .atoms
        .iter()
        .map(|atom| atom.outcomes[0].1.as_f64().unwrap())
        .fold(f64::INFINITY, f64::min);
    let first_is_one = lowest > 0.5;
    let of_first = |one: f64| if first_is_one { one } else { 1.0 - one };
    let names = refuter_names(result);
    // An interventional law has no treatment-keyed null contrast.
    assert!(!names.contains(&"target.placebo_treatment"), "{label}: {names:?}");
    assert!(names.contains(&"target.distribution_placebo"), "{label}: {names:?}");
    assert!(
        names.iter().any(|n| n.ends_with("subset_stability")) || prior_not_applicable(result),
        "{label}: {names:?}"
    );
    if case.suite() == RefuteSuite::Full && !case.bayesian() {
        assert!(names.contains(&"target.bootstrap_stability"), "{label}: {names:?}");
    }
    // The intervened law is far from the observed marginal, so the placebo is informative.
    assert!((truth_one - observed_one).abs() > 0.05, "{label}: {truth_one} vs {observed_one}");
    for report in &result.refutations {
        let name = report.refuter.as_ref();
        if name == "target.distribution_placebo" {
            assert!(report.passed, "{label}: {name} {:?}", report.failure_condition);
            let expected = of_first(observed_one);
            assert!(
                (report.refuted_ate - expected).abs() < REFIT_TOLERANCE,
                "{label}: {name} {} vs marginal {expected}",
                report.refuted_ate
            );
        } else if name.ends_with("stability") {
            assert!(report.passed, "{label}: {name} {:?}", report.failure_condition);
            let expected = of_first(truth_one);
            assert!(
                (report.refuted_ate - expected).abs() < REFIT_TOLERANCE,
                "{label}: {name} {} vs {expected} (original {}, {} replicates, first atom is \
                 one: {first_is_one})",
                report.refuted_ate,
                report.original_ate,
                report.replicates,
            );
        }
    }
}

/// A distribution on an ADMG, a temporal ADMG, a CPDAG or a PAG: the front-door table of the
/// ADMG pin for the mixed graphs and the class point of the class pin for the classes.
fn mixed_distribution(case: &Case) -> Result<Run, String> {
    let class = case.graph_class();
    let front_door = matches!(class, G::Admg | G::TemporalAdmg);
    let fixture = if front_door { front_door_pin() } else { class_pin() };
    let design = if front_door { fixture.clone() } else { fixture["class_point"].clone() };
    let truth_one = if front_door {
        fixture["truth"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["t"].as_f64() == Some(1.0))
            .unwrap()["p_y1"]
            .as_f64()
            .unwrap()
    } else {
        design["truth"]["y1"].as_f64().unwrap()
    };
    let suite = case.suite();
    // The validation states resample the table, so they run on the exact law at more rows: 5
    // times the 800 rows of the front-door table, 40 times the 128 rows of the class table.
    let scale = match (suite, front_door) {
        (RefuteSuite::None, _) => 1,
        (_, true) => 5,
        (_, false) => 40,
    };
    let data = expand(&design, scale, false);
    let outcome =
        if front_door { "y" } else { fixture["query"]["outcome"].as_str().unwrap_or("y") };
    let query = InterventionalDistributionQuery::new(
        variable(&design, outcome),
        [Intervention::set(variable(&design, "t"), Value::f64(1.0))],
    );
    let bayesian = case.bayesian();
    let base = Study::tabular(data)
        .query(CausalQuery::Distribution(query))
        .identifier(IdentifierId::GeneralId)
        .estimator(EstimatorId::FunctionalDistribution)
        .inference(if bayesian {
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(256))
        } else {
            InferenceMode::Frequentist
        })
        .refute(suite)
        .bootstrap_replicates(0);
    let builder = bind_class(base, class, case.accepted(), &design)?;
    // Dirichlet-posterior-mean tolerance around the enumerated truth.
    let bayesian_tolerance =
        if !front_door && suite == RefuteSuite::None { 3.0e-2 } else { 2.0e-2 };
    let observed = observed_share(&design, "y");
    Ok(Run::new(builder, 2_130, move |case, result| {
        let label = case.label();
        let tolerance = if bayesian { bayesian_tolerance } else { 1e-9 };
        let got = probability_of(result, 1.0);
        assert!((got - truth_one).abs() < tolerance, "{label}: P(Y=1) {got} vs {truth_one}");
        assert!(
            (probability_of(result, 0.0) - (1.0 - truth_one)).abs() < tolerance,
            "{label}: P(Y=0)"
        );
        if bayesian {
            assert!(result.posterior.is_some(), "{label}: posterior missing");
        }
        if !front_door {
            // One completion (or one functional over the PAG's candidates) is a point, not an
            // envelope.
            assert!(
                result
                    .diagnostics
                    .iter()
                    .all(|d| d.code.as_ref() != "estimate.distribution.class_envelope"),
                "{label}: a point distribution published an envelope"
            );
            if !bayesian {
                assert!(result.posterior.is_none(), "{label}: unexpected posterior");
            }
        }
        if case.suite() == RefuteSuite::None {
            assert!(result.refutations.is_empty(), "{label}");
        } else {
            assert_distribution_refuter_state(&label, result, truth_one, observed, case);
        }
    }))
}

/// Confounded `z -> t -> y <- z` binary count table of `functional_validation`:
/// `P(y = 1 | do(t = 1)) = 0.7`.
fn distribution_table() -> TabularData {
    let mut t = Vec::new();
    let mut y = Vec::new();
    let mut z = Vec::new();
    for (zv, tv, yv, count) in [
        (0.0, 0.0, 0.0, 21),
        (0.0, 0.0, 1.0, 9),
        (0.0, 1.0, 0.0, 4),
        (0.0, 1.0, 1.0, 16),
        (1.0, 0.0, 0.0, 12),
        (1.0, 0.0, 1.0, 3),
        (1.0, 1.0, 0.0, 14),
        (1.0, 1.0, 1.0, 21),
    ] {
        t.extend(std::iter::repeat_n(tv, count));
        y.extend(std::iter::repeat_n(yv, count));
        z.extend(std::iter::repeat_n(zv, count));
    }
    TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())])
        .unwrap()
}

/// The report count each suite publishes on the frozen functional tables, and its family prefix.
fn expected_reports(pin: &Json, family: &str, suite: RefuteSuite) -> u64 {
    match suite {
        RefuteSuite::None => 0,
        RefuteSuite::Cheap => pin[format!("cheap_{family}_reports")].as_u64().unwrap(),
        _ => pin[format!("full_{family}_reports")].as_u64().unwrap(),
    }
}

fn dag_distribution(case: &Case) -> Run {
    let (accepted, bayesian, suite) = (case.accepted(), case.bayesian(), case.suite());
    let graph = dag_of(3, &[(2, 0), (0, 1), (2, 1)]);
    let query = InterventionalDistributionQuery::new(
        VariableId::from_raw(1),
        [Intervention::set(VariableId::from_raw(0), Value::f64(1.0))],
    );
    let builder = attach(Study::tabular(distribution_table()), graph, accepted)
        .query(CausalQuery::Distribution(query))
        .inference(if bayesian {
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(128).prior_scale(1_000.0))
        } else {
            InferenceMode::Frequentist
        })
        .refute(suite);
    Run::new(builder, 18, move |case, result| {
        let label = case.label();
        let pin = validation_pin();
        let truth = pin["distribution_mean"].as_f64().unwrap();
        let dist = result.distribution().unwrap();
        let tolerance = if bayesian { 0.01 } else { pin["tolerance"].as_f64().unwrap() };
        assert!((dist.mean - truth).abs() < tolerance, "{label}: mean {}", dist.mean);
        let mass: f64 = dist.atoms.iter().map(|a| a.probability).sum();
        assert!((mass - 1.0).abs() < 1e-9, "{label}: atoms must be a law, mass={mass}");
        if bayesian {
            assert!(result.posterior.is_some(), "{label}: Bayesian atoms carry draws");
        }
        assert_eq!(
            result.refutations.len() as u64,
            expected_reports(&pin, "distribution", suite),
            "{label}"
        );
        assert!(
            result.refutations.iter().all(|r| r.refuter.starts_with("distribution.")),
            "{label}: {:?}",
            refuter_names(result)
        );
        if !bayesian {
            assert!(result.refutations.iter().all(|r| r.passed), "{label}");
        }
    })
}

// ---------------------------------------------------------------------------------------------
// A path-restricted natural effect.
// ---------------------------------------------------------------------------------------------

/// The discrete chain `t -> m -> y` (no direct edge), all-path natural effect 0.3.
fn path_chain() -> (TabularData, Dag, PathSpecificEffectQuery) {
    let (mut t, mut m, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for (tv, mv, yv, count) in [
        (0.0, 0.0, 0.0, 40),
        (0.0, 0.0, 1.0, 10),
        (0.0, 1.0, 0.0, 10),
        (0.0, 1.0, 1.0, 40),
        (1.0, 0.0, 0.0, 10),
        (1.0, 0.0, 1.0, 10),
        (1.0, 1.0, 0.0, 10),
        (1.0, 1.0, 1.0, 70),
    ] {
        t.extend(std::iter::repeat_n(tv, count));
        m.extend(std::iter::repeat_n(mv, count));
        y.extend(std::iter::repeat_n(yv, count));
    }
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let query = PathSpecificEffectQuery::binary(VariableId::from_raw(0), VariableId::from_raw(2))
        .with_path_nodes([VariableId::from_raw(1)]);
    (data, dag_of(3, &[(0, 1), (1, 2)]), query)
}

fn dag_path(case: &Case) -> Run {
    let (accepted, bayesian, suite) = (case.accepted(), case.bayesian(), case.suite());
    let (data, dag, query) = path_chain();
    let builder = attach(Study::tabular(data), dag, accepted)
        .query(CausalQuery::PathSpecific(query))
        .inference(if bayesian {
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(128).prior_scale(1_000.0))
        } else {
            InferenceMode::Frequentist
        })
        .refute(suite);
    Run::new(builder, 18, move |case, result| {
        let label = case.label();
        let pin = validation_pin();
        let truth = pin["path_effect"].as_f64().unwrap();
        let ate = result.estimate().as_effect().unwrap().ate;
        // Closed-form 0.3; the Dirichlet posterior mean sits 0.002 away on this table, so a band
        // of 0.01 still passes honest runs and fails a 0.05 bias.
        let tolerance = if bayesian { 0.01 } else { pin["tolerance"].as_f64().unwrap() };
        assert!((ate - truth).abs() < tolerance, "{label}: ate={ate} expected={truth}");
        assert_eq!(
            result.refutations.len() as u64,
            expected_reports(&pin, "path", suite),
            "{label}: the suite must run the path subset-stability suite"
        );
        assert!(result.refutations.iter().all(|r| r.refuter.starts_with("path.")), "{label}");
        if bayesian {
            let posterior = result.posterior.as_ref().expect("a Bayesian posterior");
            let backend = posterior.diagnostics.backend_id.as_ref();
            assert_eq!(backend, "functional.dirichlet", "{label}");
            // Subsample refits are centred on the full-sample estimate by construction and
            // judged against single-replicate spread, so they cannot fail: not evidence.
            assert!(
                result.refutations.iter().all(|r| !r.informative),
                "{label}: path subset stability must not be reported as informative"
            );
        } else {
            assert!(result.refutations.iter().all(|r| r.passed), "{label}");
        }
    })
}

/// The refuter states of a path-specific suite against the enumerated truth: the placebos give
/// the null value and the stability refuters give the effect (the sensitivity grid is a
/// diagnostic the reference does not assert).
fn assert_path_validation_states(label: &str, result: &StudyResult, truth: f64, full: bool) {
    let names = refuter_names(result);
    assert!(names.contains(&"target.placebo_treatment"), "{label}: {names:?}");
    assert!(
        names.iter().any(|n| n.ends_with("subset_stability")) || prior_not_applicable(result),
        "{label}: {names:?}"
    );
    if full {
        assert!(names.contains(&"target.placebo_outcome"), "{label}: {names:?}");
    }
    for report in &result.refutations {
        let name = report.refuter.as_ref();
        if name.contains("cross_world_sensitivity") {
            continue;
        }
        assert!(report.passed, "{label}: {name} {:?}", report.failure_condition);
        let expected = if name.contains("placebo") { 0.0 } else { truth };
        assert!(
            (report.refuted_ate - expected).abs() < 0.02,
            "{label}: {name} {} vs {expected}",
            report.refuted_ate
        );
    }
}

fn mixed_path(case: &Case) -> Result<Run, String> {
    let class = case.graph_class();
    let fixture = path_pin();
    let design = match class {
        G::Admg | G::TemporalAdmg => fixture["district_admg"].clone(),
        G::Cpdag | G::Pag => fixture["routed_markov"].clone(),
        _ => return Err(case.no_design()),
    };
    let suite = case.suite();
    // The validation states resample the table, so they run on the same law at 40 times the rows.
    let scale = if suite == RefuteSuite::None { 1 } else { 40 };
    let data = expand(&design, scale, true);
    let query = &design["query"];
    let query = PathSpecificEffectQuery::binary(
        variable(&design, query["treatment"].as_str().unwrap()),
        variable(&design, query["outcome"].as_str().unwrap()),
    )
    .with_path_nodes(
        query["path_nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| variable(&design, name.as_str().unwrap()))
            .collect::<Vec<_>>(),
    )
    .with_max_len(4);
    let bayesian = case.bayesian();
    let base = Study::tabular(data)
        .query(CausalQuery::PathSpecific(query))
        .inference(if bayesian {
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(100).prior_scale(10.0))
        } else {
            InferenceMode::Frequentist
        })
        .refute(suite)
        .bootstrap_replicates(0);
    let builder = bind_class(base, class, case.accepted(), &design)?;
    let truth = design["truth"]["path_specific_effect"].as_f64().unwrap();
    let total = design["truth"]["total_effect"].as_f64().unwrap();
    let tolerance = if bayesian {
        fixture["bayesian"]["posterior_mean_tolerance"].as_f64().unwrap().min(2.0e-2)
    } else {
        fixture["frequentist"]["absolute_tolerance"].as_f64().unwrap()
    };
    Ok(Run::new(builder, 2_124, move |case, result| {
        let label = case.label();
        assert!(
            (result.effect() - truth).abs() < tolerance,
            "{label}: {} vs {truth}",
            result.effect()
        );
        if case.suite() == RefuteSuite::None {
            assert!(result.refutations.is_empty(), "{label}");
        } else {
            let full = case.suite() == RefuteSuite::Full;
            assert_path_validation_states(&label, result, truth, full);
        }
        // A discriminator: neither the total effect nor the unselected-path effect is the answer.
        assert!((result.effect() - total).abs() > 0.05, "{label}: read the total effect");
    }))
}

// ---------------------------------------------------------------------------------------------
// A mediation decomposition.
// ---------------------------------------------------------------------------------------------

/// `A = sin(.71 i)`, `M = 2A + cos(1.13 i)`, `Y = 3A + 4M + .1 sin(.31 i)` (`staged_static_kinds`).
#[allow(clippy::cast_precision_loss, reason = "small exact row indices")]
fn mediation_scm() -> (TabularData, Dag) {
    let a: Vec<_> = (0..500).map(|i| (f64::from(i) * 0.71).sin()).collect();
    let m: Vec<_> = a.iter().enumerate().map(|(i, a)| 2.0 * a + (i as f64 * 1.13).cos()).collect();
    let y: Vec<_> = a
        .iter()
        .zip(&m)
        .enumerate()
        .map(|(i, (a, m))| 3.0 * a + 4.0 * m + 0.1 * (i as f64 * 0.31).sin())
        .collect();
    let data = TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    (data, dag_of(3, &[(0, 1), (0, 2), (1, 2)]))
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "the rounded quantile position (len-1)*q with q in [0, 1] is a non-negative index"
)]
fn dag_mediation(case: &Case) -> Run {
    let (accepted, bayesian, suite) = (case.accepted(), case.bayesian(), case.suite());
    let pin = staged_pin();
    let (data, graph) = mediation_scm();
    let mut query = MediationQuery::binary(
        VariableId::from_raw(0),
        VariableId::from_raw(2),
        Arc::from([VariableId::from_raw(1)]),
        MediationContrast::NaturalDirect,
    );
    let level = |key: &str| Value::f64(pin[key].as_f64().unwrap());
    query.control = Intervention::set(query.treatment, level("control"));
    query.active = Intervention::set(query.treatment, level("active"));
    let builder = attach(Study::tabular(data), graph, accepted)
        .query(CausalQuery::Mediation(query))
        .inference(if bayesian {
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(256).prior_scale(1_000.0))
        } else {
            InferenceMode::Frequentist
        })
        .refute(suite)
        .bootstrap_replicates(0);
    Run::new(builder, 13, move |case, result| {
        let label = case.label();
        let truth = pin["direct"].as_f64().unwrap();
        let ate = result.estimate().as_effect().unwrap().ate;
        // The direct effect is estimated to 5e-4 on this table; the Bayesian posterior mean sits
        // within the fixture band, and its 90% credible interval contains the truth.
        let band = pin["tolerance"].as_f64().unwrap();
        let tolerance = if bayesian { band.min(0.01) } else { 3e-3 };
        assert!((ate - truth).abs() < tolerance, "{label}: {ate} vs {truth}");
        if bayesian {
            let posterior = result.posterior.as_ref().expect("Bayesian mediation posterior");
            let mut draws =
                posterior.draws.column(posterior.effect_column().unwrap()).unwrap().to_vec();
            draws.sort_by(f64::total_cmp);
            let at = |q: f64| draws[((draws.len() - 1) as f64 * q).round() as usize];
            assert!(at(0.05) <= truth && truth <= at(0.95), "{label}: 90% interval");
        }
        assert_eq!(
            result.refutations.len(),
            match suite {
                RefuteSuite::None => 0,
                RefuteSuite::Cheap => 2,
                _ => 3,
            },
            "{label}"
        );
    })
}

/// The mediation-native refuter states against the enumerated components: the mediator placebo
/// leaves the total effect in both the total and the direct component and removes the indirect
/// one, and every subset or bootstrap refit of a component returns that component. The
/// sequential-ignorability grid is a diagnostic the reference does not assert.
fn assert_mediation_validation_states(label: &str, result: &StudyResult, truth: &Json) {
    // A class whose members imply different decompositions retains a separate report for each
    // member. Strip only a numeric member suffix when checking its kind.
    fn report_kind(name: &str) -> &str {
        name.rsplit_once(".case").map_or(name, |(kind, index)| {
            if !index.is_empty() && index.bytes().all(|byte| byte.is_ascii_digit()) {
                kind
            } else {
                name
            }
        })
    }
    let total = truth["total_effect"].as_f64().unwrap();
    let direct = truth["natural_direct_effect"].as_f64().unwrap();
    let indirect = truth["natural_indirect_effect"].as_f64().unwrap();
    let names = refuter_names(result);
    for required in [
        "mediation.placebo_mediator_total",
        "mediation.placebo_mediator_indirect",
        "mediation.subset_direct",
        "mediation.joint_stability_subset",
    ] {
        assert!(
            names.iter().any(|name| report_kind(name) == required),
            "{label}: {required} missing from {names:?}"
        );
    }
    for report in &result.refutations {
        let name = report_kind(report.refuter.as_ref());
        if name.contains("sequential_ignorability") {
            continue;
        }
        assert!(report.passed, "{label}: {name} {:?}", report.failure_condition);
        let expected = if name.contains("placebo_mediator") {
            if name.ends_with("indirect") { 0.0 } else { total }
        } else if name.ends_with("indirect") {
            indirect
        } else if name.ends_with("total") {
            total
        } else if name.ends_with("direct") || name.contains("joint") {
            direct
        } else {
            panic!("{label}: no enumerated value for refuter {name}")
        };
        assert!(
            (report.refuted_ate - expected).abs() < 0.03,
            "{label}: {name} {} vs {expected}",
            report.refuted_ate
        );
    }
}

fn mixed_mediation(case: &Case) -> Result<Run, String> {
    let class = case.graph_class();
    let fixture = mediation_pin();
    let design = match class {
        G::Admg | G::TemporalAdmg => fixture["covariate_latent"].clone(),
        G::Cpdag | G::Pag => fixture["markov_parents"].clone(),
        _ => return Err(case.no_design()),
    };
    let suite = case.suite();
    // The validation states resample the table, so they run on the same law at 40 times the rows.
    let scale = if suite == RefuteSuite::None { 1 } else { 40 };
    let data = expand(&design, scale, true);
    let spec = &fixture["query"];
    let query = MediationQuery::binary(
        variable(&design, spec["treatment"].as_str().unwrap()),
        variable(&design, spec["outcome"].as_str().unwrap()),
        spec["mediators"]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| variable(&design, name.as_str().unwrap()))
            .collect::<Vec<_>>(),
        MediationContrast::NaturalDirect,
    );
    let bayesian = case.bayesian();
    let base = Study::tabular(data)
        .query(CausalQuery::Mediation(query))
        .inference(if bayesian {
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(200).prior_scale(10.0))
        } else {
            InferenceMode::Frequentist
        })
        .refute(suite)
        .bootstrap_replicates(0);
    let builder = bind_class(base, class, case.accepted(), &design)?;
    let tolerance = if bayesian {
        fixture["bayesian"]["posterior_mean_tolerance"].as_f64().unwrap().min(3.0e-2)
    } else {
        fixture["frequentist"]["absolute_tolerance"].as_f64().unwrap()
    };
    let truth = design["truth"].clone();
    Ok(Run::new(builder, 2_129, move |case, result| {
        let label = case.label();
        let direct = truth["natural_direct_effect"].as_f64().unwrap();
        assert!(
            (result.effect() - direct).abs() < tolerance,
            "{label}: requested contrast {} vs {direct}",
            result.effect()
        );
        let components = result.payload().mediation().expect("the decomposition");
        for (name, got, want) in [
            ("total", components.total, truth["total_effect"].as_f64().unwrap()),
            ("direct", components.direct, direct),
            ("indirect", components.mediated, truth["natural_indirect_effect"].as_f64().unwrap()),
        ] {
            let got = got.unwrap_or_else(|| panic!("{label}: component {name} absent"));
            assert!((got - want).abs() < tolerance, "{label}: {name} {got} vs {want}");
        }
        // The pure natural indirect effect is not the total effect minus the direct effect.
        let imputed = truth["total_effect"].as_f64().unwrap() - direct;
        let indirect = components.mediated.unwrap();
        assert!((indirect - imputed).abs() > 0.02, "{label}: indirect imputed as total - direct");
        if case.suite() == RefuteSuite::None {
            assert!(result.refutations.is_empty(), "{label}");
        } else {
            assert_mediation_validation_states(&label, result, &truth);
        }
        if case.bayesian() && case.graph_class() != G::Pag {
            assert!(result.posterior.is_some(), "{label}: posterior missing");
        } else if !case.bayesian() {
            assert!(result.posterior.is_none(), "{label}: unexpected posterior");
        }
    }))
}

// ---------------------------------------------------------------------------------------------
// A graph posterior.
// ---------------------------------------------------------------------------------------------

fn sampling() -> SamplingSummary {
    SamplingSummary {
        ess: 1.0,
        diagnostics: InferenceDiagnostics::analytic("x"),
        rejected_invalid: 0,
    }
}

fn atom_kind(class: G) -> Result<GraphPosteriorAtomKind, String> {
    Ok(match class {
        G::Dag => GraphPosteriorAtomKind::Dag,
        G::Admg => GraphPosteriorAtomKind::Admg,
        G::TemporalAdmg => GraphPosteriorAtomKind::TemporalAdmg,
        G::Cpdag => GraphPosteriorAtomKind::Cpdag,
        G::Pag => GraphPosteriorAtomKind::Pag,
        other => return Err(format!("no atom kind for {other:?}")),
    })
}

fn edge_pairs(names: &[String], list: &Json) -> Vec<(u32, u32)> {
    let index_of =
        |name: &str| u32::try_from(names.iter().position(|n| n == name).unwrap()).unwrap();
    list.as_array()
        .map(|list| {
            list.iter()
                .map(|e| (index_of(e[0].as_str().unwrap()), index_of(e[1].as_str().unwrap())))
                .collect()
        })
        .unwrap_or_default()
}

fn weight(atom: &Json) -> f64 {
    let text = atom["weight"].as_str().unwrap();
    let (n, d) = text.split_once('/').unwrap();
    n.parse::<f64>().unwrap() / d.parse::<f64>().unwrap()
}

fn mask(class: G, names: &[String], graph: &Json) -> u64 {
    let n = names.len();
    let nodes = u32::try_from(n).unwrap();
    let node = DenseNodeId::from_raw;
    match class {
        G::Dag | G::Pag => edge_pairs(names, &graph["directed"])
            .iter()
            .fold(0_u64, |m, &(a, b)| set_edge(m, n, a as usize, b as usize, true)),
        G::Admg | G::TemporalAdmg => {
            let mut g = Admg::with_variables(nodes);
            for (a, b) in edge_pairs(names, &graph["directed"]) {
                g.insert_directed(node(a), node(b)).unwrap();
            }
            for (a, b) in edge_pairs(names, &graph["bidirected"]) {
                g.insert_bidirected(node(a), node(b)).unwrap();
            }
            adjacency_mask_from_admg(&g).unwrap()
        }
        _ => {
            let mut g = Cpdag::with_variables(nodes);
            for (a, b) in edge_pairs(names, &graph["directed"]) {
                g.insert_directed(node(a), node(b)).unwrap();
            }
            for (a, b) in edge_pairs(names, &graph["undirected"]) {
                g.insert_undirected(node(a), node(b)).unwrap();
            }
            adjacency_mask_from_cpdag(&g).unwrap()
        }
    }
}

fn graph_posterior(class: G, names: &[String], atoms: &[Json]) -> Result<GraphPosterior, String> {
    let n = names.len();
    let masks: Vec<u64> = atoms.iter().map(|a| mask(class, names, &a["graph"])).collect();
    let weights: Vec<f64> = atoms.iter().map(weight).collect();
    let kind = atom_kind(class)?;
    let mut g = GraphPosterior::new(
        n,
        weights,
        masks.clone(),
        vec![0.0; n * n],
        vec![0.0; n * n],
        sampling(),
    )
    .unwrap()
    .with_atom_kind(kind);
    if kind == GraphPosteriorAtomKind::Pag {
        g = g.with_mark_masks(vec![0; masks.len()]).unwrap();
    }
    Ok(g)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    PathSpecific,
    Distribution,
    Mediation,
}

impl Family {
    fn key(self) -> &'static str {
        match self {
            Self::PathSpecific => "path_specific",
            Self::Distribution => "distribution",
            Self::Mediation => "mediation",
        }
    }
}

/// What the fixture says one posterior's mixture is, per component: `effect` for a path-specific
/// effect, `y0` and `y1` for a distribution, `total`, `direct` and `indirect` for a mediation.
struct Expected {
    components: Vec<(String, f64)>,
    unidentified: f64,
    set: (f64, f64),
}

fn expected_of(family: Family, entry: &Json) -> Expected {
    let mixture = &entry["mixture"];
    let (components, unidentified, set) = match family {
        Family::PathSpecific => (
            vec![("effect".to_owned(), mixture["value"].as_f64().unwrap())],
            mixture["unidentified_mass"].as_f64().unwrap(),
            (mixture["set"][0].as_f64().unwrap(), mixture["set"][1].as_f64().unwrap()),
        ),
        Family::Distribution | Family::Mediation => {
            let keys: &[&str] = if family == Family::Distribution {
                &["y0", "y1"]
            } else {
                &["total", "direct", "indirect"]
            };
            let pick = if family == Family::Distribution { "y1" } else { "direct" };
            (
                keys.iter()
                    .map(|k| ((*k).to_owned(), mixture[*k]["value"].as_f64().unwrap()))
                    .collect(),
                mixture[pick]["unidentified_mass"].as_f64().unwrap(),
                (
                    mixture[pick]["set"][0].as_f64().unwrap(),
                    mixture[pick]["set"][1].as_f64().unwrap(),
                ),
            )
        }
    };
    Expected { components, unidentified, set }
}

fn query_for(family: Family, names: &[String], pin: &Json) -> CausalQuery {
    let v = |name: &str| {
        VariableId::from_raw(u32::try_from(names.iter().position(|n| n == name).unwrap()).unwrap())
    };
    let q = &pin["queries"][family.key()];
    match family {
        Family::PathSpecific => CausalQuery::PathSpecific(
            PathSpecificEffectQuery::binary(
                v(q["treatment"].as_str().unwrap()),
                v(q["outcome"].as_str().unwrap()),
            )
            .with_path_nodes(
                q["path_nodes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|n| v(n.as_str().unwrap()))
                    .collect::<Vec<_>>(),
            )
            .with_max_len(4),
        ),
        Family::Distribution => CausalQuery::Distribution(InterventionalDistributionQuery::new(
            v(q["outcome"].as_str().unwrap()),
            [Intervention::set(v("t"), Value::f64(q["do"]["t"].as_f64().unwrap()))],
        )),
        Family::Mediation => CausalQuery::Mediation(MediationQuery::binary(
            v(q["treatment"].as_str().unwrap()),
            v(q["outcome"].as_str().unwrap()),
            q["mediators"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| v(n.as_str().unwrap()))
                .collect::<Vec<_>>(),
            MediationContrast::NaturalDirect,
        )),
    }
}

/// The mixed value of one component, read from the result.
fn component(family: Family, class: G, result: &StudyResult, name: &str) -> f64 {
    match family {
        Family::PathSpecific => result.effect(),
        Family::Distribution => {
            let level = if name == "y1" { 1.0 } else { 0.0 };
            result
                .distribution()
                .expect("the mixed distribution")
                .atoms
                .iter()
                .find(|atom| atom.outcomes.iter().any(|(_, value)| *value == Value::f64(level)))
                .map_or(0.0, |atom| atom.probability)
        }
        Family::Mediation => {
            let parts = result.payload().mediation().expect("the mixed decomposition");
            match name {
                "total" => parts.total,
                "direct" => parts.direct,
                _ => parts.mediated,
            }
            .unwrap_or_else(|| panic!("{class:?} component {name} absent"))
        }
    }
}

fn posterior_run(case: &Case) -> Result<Run, String> {
    let family = match case.query() {
        Q::PathSpecificEffect => Family::PathSpecific,
        Q::InterventionalDistribution => Family::Distribution,
        Q::MediationEffect => Family::Mediation,
        _ => return Err(case.no_design()),
    };
    let class = case.graph_class();
    let pin = mixture_pin();
    let fixture_class = match class {
        G::Dag => "dag",
        G::Admg | G::TemporalAdmg => "admg",
        G::Cpdag => "cpdag",
        G::Pag => "pag",
        _ => return Err(case.no_design()),
    };
    let entry = &pin["posteriors"][family.key()][fixture_class];
    let table = &pin["tables"][entry["table"].as_str().unwrap()];
    let names: Vec<String> = columns_of(table).iter().map(|c| (*c).to_owned()).collect();
    let atoms = entry["atoms"].as_array().unwrap();
    let linear = entry["table"] == "linear_mediation";
    // The validation states resample the table, so they run on the same law at 40 times the rows
    // (the linear table is exact at its own size).
    let suite = case.suite();
    let scale = if suite == RefuteSuite::None || linear { 1 } else { 40 };
    let data = expand(table, scale, true);
    let graphs = graph_posterior(class, &names, atoms)?;
    let query = query_for(family, &names, &pin);
    let expected = expected_of(family, entry);
    // The conjugate posterior mean band of the declared estimator.
    let band = if linear {
        pin["bayesian"]["linear_mean_tolerance"].as_f64().unwrap()
    } else {
        pin["bayesian"]["posterior_mean_tolerance"].as_f64().unwrap()
    };
    let bayesian = case.bayesian();
    let builder = Study::tabular(data)
        .graph_posterior(graphs)
        .query(query)
        .inference(if bayesian {
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(200).prior_scale(10.0))
        } else {
            InferenceMode::Frequentist
        })
        .refute(suite)
        .bootstrap_replicates(0);
    Ok(Run::new(builder, 3, move |case, result| {
        let label = case.label();
        let tolerance = if bayesian { band } else { 1e-9 };
        for (name, want) in &expected.components {
            let got = component(family, class, result, name);
            assert!((got - want).abs() <= tolerance, "{label}: {name} {got} vs {want}");
        }
        let mixture =
            result.structural_response.as_ref().unwrap_or_else(|| panic!("{label}: no mixture"));
        assert!(
            (mixture.unidentified_mass + mixture.unevaluable_mass - expected.unidentified).abs()
                < 1e-9,
            "{label}: unidentified {} unevaluable {} vs {}",
            mixture.unidentified_mass,
            mixture.unevaluable_mass,
            expected.unidentified
        );
        if expected.unidentified > 0.0 {
            let status = result.identification.status;
            assert_eq!(status, IdentificationStatus::GraphDependent, "{label}");
        }
        if let Some(set) = mixture.identified_set.as_ref() {
            if family != Family::Distribution {
                let (low, high) = expected.set;
                assert!((set.lower[0] - low).abs() <= tolerance, "{label}: {:?}", set.lower);
                assert!((set.upper[0] - high).abs() <= tolerance, "{label}: {:?}", set.upper);
            }
        } else {
            assert!(class != G::Cpdag, "{label}: a class posterior publishes its identified set");
        }
        if case.suite() == RefuteSuite::None {
            assert!(result.refutations.is_empty(), "{label}");
        } else {
            assert!(!result.refutations.is_empty(), "{label}: no refuter ran");
        }
    }))
}

/// The functional cases of a query and a static graph class.
pub fn prepare(case: &Case) -> Result<Run, String> {
    if case.graph_posterior() {
        return posterior_run(case);
    }
    let class = case.graph_class();
    match (case.query(), class) {
        (Q::InterventionalDistribution, G::Dag) => Ok(dag_distribution(case)),
        (Q::PathSpecificEffect, G::Dag) => Ok(dag_path(case)),
        (Q::MediationEffect, G::Dag) => Ok(dag_mediation(case)),
        (Q::InterventionalDistribution, c) if is_mixed(c) => mixed_distribution(case),
        (Q::PathSpecificEffect, c) if is_mixed(c) => mixed_path(case),
        (Q::MediationEffect, c) if is_mixed(c) => mixed_mediation(case),
        _ => Err(case.no_design()),
    }
}

/// Whether the run reported prior sensitivity not applicable because the posterior reads no
/// prior (the Rubin Bayesian bootstrap of the functional-effect estimator).
fn prior_not_applicable(result: &antecedent::StudyResult) -> bool {
    result.diagnostics.iter().any(|d| {
        d.code.as_ref() == "refute.validator.not_applicable"
            && d.fields
                .iter()
                .any(|(k, v)| k.as_ref() == "reason" && v.as_ref() == "estimator_reads_no_prior")
    })
}
