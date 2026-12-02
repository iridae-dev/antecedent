//! Known-truth checks for the four partial-interference exposure-contrast estimators, each
//! explicitly selected on every supported `InterferenceQuery` coordinate: the cluster Neyman
//! total effect, the exact two-stage saturation contrast, the supplied-propensity observational
//! contrast and the cluster Bayesian bootstrap.
//!
//! The assignment design is a property of the query, not of the coordinate, and the supplied
//! structure only binds the unit schema, so each estimator runs on the one design it models and
//! the test walks the whole coordinate grid: the five static graph classes explicit and accepted,
//! the five posterior atom kinds, and the `none`, `cheap` and `full` validation suites.
//!
//! Every expected value is computed in the test from the definition of the contrast on small
//! hand-counted fixtures, never by calling a production estimator or the library's default
//! estimator:
//!
//! * cluster Neyman: six clusters of 2, 3, 2, 3, 2, 2 units with totals 7, 7, 14, 14, 21, 7;
//!   scaling by `K / n = 3 / 7` gives treated totals 3, 6, 9 and control totals 3, 6, 3, so the
//!   contrast is `6 - 4 = 2`, the variance is `9 / 3 + 3 / 3 = 4` and the Hajek contrast is
//!   `7 - 3.5 = 3.5`;
//! * cluster Bayesian bootstrap: with fifty clusters per arm the posterior of the cluster
//!   contrast is the difference of two independent Dirichlet(1, ..., 1) weighted means of the
//!   arm totals, so its mean is the contrast and its variance is
//!   `(Sum x^2 / m - mean^2) / (m + 1)` per arm; the draws are a Monte Carlo sample of that
//!   posterior and are held to six standard errors of the mean. With the Neyman fixture
//!   replicated three times (nine clusters per arm, treated totals 3, 6, 9 and control totals
//!   3, 6, 3 each thrice) the posterior is the Student-t reference law of few clusters,
//!   centred at 2 with scale `sqrt(6.75 / 9 + 2.25 / 9) = 1` and Welch-Satterthwaite degrees
//!   of freedom `1^2 / (0.75^2 / 8 + 0.25^2 / 8) = 12.8`; the draws are that law's quantile
//!   grid, so their mean is 2 and their central 95% interval is `2 -+ t(0.975; 12.8)`;
//! * saturation: outcomes are a deterministic function `1 + 2 own + 3 f + 4 own f` of the
//!   exposure `(own, f)`, so the Hajek contrast is the difference of that function at the two
//!   levels, and the Horvitz-Thompson contrast is rebuilt from the exact level probabilities
//!   averaged over the high and low saturation;
//! * observational: the inverse-probability sums, the Hajek ratio and the cluster-robust
//!   variance of five two-unit clusters are written out by hand.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "test fixtures: small exact indices and one coordinate walk per test"
)]

#[path = "retained_run/mod.rs"]
mod retained;

use retained::run_retained;

use std::sync::Arc;

use antecedent::support::UnitRef;
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, InferenceMode, InterferenceSpec, RefuteSuite,
    Study, StudyBuilder, StudyResult,
};
use antecedent_core::{
    AssignmentDesign, CausalQuery, ExecutionContext, ExposureLevel, ExposureMapping,
    IdentificationStatus, InterferenceFunctional, InterferenceQuery, ResponseValue, VariableId,
};
use antecedent_data::{NetworkData, NetworkEdge, TabularData};
use antecedent_discovery::{GraphPosterior, GraphPosteriorAtomKind, SamplingSummary, set_edge};
use antecedent_graph::{Admg, Cpdag, Dag, Pag, TemporalAdmg};
use antecedent_prob::InferenceDiagnostics;
use antecedent_validate::RefutationReport;

const SUITES: [RefuteSuite; 3] = [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full];

/// Class and posterior estimation recurses deeply; run each body on a large stack.
fn on_large_stack(body: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(64 * 1024 * 1024)
        .spawn(body)
        .expect("spawn evidence thread")
        .join()
        .expect("evidence body panicked");
}

// ---------------------------------------------------------------------------------------------
// Structures: every graph class explicit and accepted, and every posterior atom kind.
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum Structure {
    Explicit(&'static str),
    Accepted(&'static str),
    Posterior(GraphPosteriorAtomKind),
}

const CLASSES: [&str; 5] = ["dag", "admg", "temporal_admg", "cpdag", "pag"];

fn structures() -> Vec<Structure> {
    let mut all = Vec::new();
    for class in CLASSES {
        all.push(Structure::Explicit(class));
        all.push(Structure::Accepted(class));
    }
    for kind in [
        GraphPosteriorAtomKind::Dag,
        GraphPosteriorAtomKind::Admg,
        GraphPosteriorAtomKind::TemporalAdmg,
        GraphPosteriorAtomKind::Cpdag,
        GraphPosteriorAtomKind::Pag,
    ] {
        all.push(Structure::Posterior(kind));
    }
    all
}

fn bind(builder: StudyBuilder, class: &str, accepted: bool) -> StudyBuilder {
    match (class, accepted) {
        ("dag", false) => builder.graph(Dag::with_variables(1)),
        ("dag", true) => builder.graph(AcceptedGraph::from(Dag::with_variables(1))),
        ("admg", false) => builder.graph(Admg::with_variables(1)),
        ("admg", true) => builder.graph(AcceptedGraph::from(Admg::with_variables(1))),
        ("temporal_admg", false) => builder.graph(temporal_admg()),
        ("temporal_admg", true) => builder.graph(AcceptedGraph::from(temporal_admg())),
        ("cpdag", false) => builder.graph(Cpdag::with_variables(1)),
        ("cpdag", true) => builder.graph(AcceptedGraph::from(Cpdag::with_variables(1))),
        ("pag", false) => builder.graph(Pag::with_variables(1)),
        ("pag", true) => builder.graph(AcceptedGraph::from(Pag::with_variables(1))),
        other => panic!("unknown class {other:?}"),
    }
}

fn temporal_admg() -> TemporalAdmg {
    TemporalAdmg::from_static_contemporaneous(&Admg::with_variables(1)).unwrap()
}

fn sampling() -> SamplingSummary {
    SamplingSummary {
        ess: 1.0,
        diagnostics: InferenceDiagnostics::analytic("interference_estimators_known_truth"),
        rejected_invalid: 0,
    }
}

/// Atoms over `[y, z, w]`: `y -> z`, the empty graph, `z -> y`, and the directed cycle
/// `y -> z -> w -> y`, which is no DAG, ADMG, CPDAG or PAG (weights 0.4, 0.3, 0.1, 0.2).
fn exposure_posterior(kind: GraphPosteriorAtomKind) -> GraphPosterior {
    let cycle = set_edge(set_edge(set_edge(0, 3, 0, 1, true), 3, 1, 2, true), 3, 2, 0, true);
    GraphPosterior::new(
        3,
        vec![0.4, 0.3, 0.1, 0.2],
        vec![set_edge(0, 3, 0, 1, true), 0, set_edge(0, 3, 1, 0, true), cycle],
        vec![0.0; 9],
        vec![0.0; 9],
        sampling(),
    )
    .unwrap()
    .with_atom_kind(kind)
}

/// The unit table with two covariate columns the posterior's atoms are drawn over.
fn with_covariates(outcomes: &[f64]) -> TabularData {
    let z: Vec<f64> = (0..outcomes.len()).map(|row| (row % 2) as f64).collect();
    let w: Vec<f64> = (0..outcomes.len()).map(|row| ((row / 2) % 2) as f64).collect();
    TabularData::from_f64_columns([("y", outcomes), ("z", z.as_slice()), ("w", w.as_slice())])
        .unwrap()
}

// ---------------------------------------------------------------------------------------------
// Designs and the coordinate walk.
// ---------------------------------------------------------------------------------------------

struct Design {
    outcomes: Vec<f64>,
    data: TabularData,
    spec: InterferenceSpec,
    query: InterferenceQuery,
}

impl Design {
    fn new(
        outcomes: Vec<f64>,
        edges: &[(u64, u64)],
        assignment: Vec<bool>,
        query: InterferenceQuery,
    ) -> Self {
        let data = TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
        let network = NetworkData::try_new(
            data.clone(),
            edges.iter().map(|&(from, to)| NetworkEdge::new(from, to, 1.0)).collect::<Vec<_>>(),
        )
        .unwrap();
        Self {
            outcomes,
            data,
            spec: InterferenceSpec { network, assignment: Arc::from(assignment) },
            query,
        }
    }

    fn study(
        &self,
        structure: Structure,
        inference: InferenceMode,
        estimator: EstimatorId,
        suite: RefuteSuite,
    ) -> StudyBuilder {
        let builder = match structure {
            Structure::Explicit(class) => bind(Study::tabular(self.data.clone()), class, false),
            Structure::Accepted(class) => bind(Study::tabular(self.data.clone()), class, true),
            Structure::Posterior(kind) => Study::tabular(with_covariates(&self.outcomes))
                .graph_posterior(exposure_posterior(kind)),
        };
        builder
            .query(CausalQuery::Interference(self.query.clone()))
            .interference(self.spec.clone())
            .inference(inference)
            .estimator(estimator)
            .refute(suite)
    }
}

fn ids(result: &StudyResult) -> Vec<String> {
    let mut found: Vec<String> =
        result.refutations.iter().map(|report| report.refuter.to_string()).collect();
    found.sort();
    found
}

fn report<'a>(result: &'a StudyResult, id: &str) -> &'a RefutationReport {
    result
        .refutations
        .iter()
        .find(|report| report.refuter.as_ref() == id)
        .unwrap_or_else(|| panic!("no report {id} in {:?}", ids(result)))
}

fn near(got: f64, want: f64, tolerance: f64, label: &str) {
    assert!((got - want).abs() < tolerance, "{label}: {got} vs {want}");
}

/// Run `estimator` explicitly selected on all 45 coordinates of the design (15 structures x 3
/// validation suites). `point` is the value every atom and the published estimate must show,
/// to within `tolerance`.
fn walk(
    design: &Design,
    inference: &InferenceMode,
    estimator: EstimatorId,
    point: f64,
    tolerance: f64,
    seed: u64,
    check: &dyn Fn(&StudyResult, RefuteSuite, &str),
) {
    let ctx = ExecutionContext::for_tests(seed);
    for structure in structures() {
        for suite in SUITES {
            let label = format!("{estimator:?} {structure:?} {suite:?}");
            let result = run_retained(
                design.study(structure, inference.clone(), estimator, suite),
                &label,
                &ctx,
            );
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some(estimator.as_str()),
                "{label}"
            );
            near(result.estimate().as_effect().unwrap().ate, point, tolerance, &label);
            check(&result, suite, &label);
            if matches!(structure, Structure::Posterior(_)) {
                // Three atoms are members of the posterior's graph class and carry the one
                // design identification; the directed cycle is no member and is unidentified
                // mass.
                let mixture = result.structural_response.as_ref().expect("a structural mixture");
                near(mixture.identified_mass, 0.8, 1e-9, &label);
                near(mixture.unidentified_mass, 0.2, 1e-9, &label);
                assert!(mixture.unevaluable_mass.abs() < 1e-12, "{label}");
                assert_eq!(mixture.atoms.len(), 4, "{label}");
                assert_eq!(result.identification.status, IdentificationStatus::GraphDependent);
                for atom in mixture.atoms.iter().filter(|atom| atom.value.is_some()) {
                    match atom.value {
                        Some(ResponseValue::Scalar(value)) => near(value, point, tolerance, &label),
                        ref other => panic!("{label}: an atom value is a scalar: {other:?}"),
                    }
                }
            }
        }
    }
}

fn contrast_query(
    assignment: AssignmentDesign,
    exposure: ExposureMapping,
    from: (f64, f64),
    to: (f64, f64),
) -> InterferenceQuery {
    InterferenceQuery::new(
        assignment,
        exposure,
        InterferenceFunctional::ExposureContrast {
            outcome: VariableId::from_raw(0),
            from: ExposureLevel { own: from.0, neighbors: from.1 },
            to: ExposureLevel { own: to.0, neighbors: to.1 },
        },
    )
}

/// Directed edges both ways between every pair of units inside each cluster.
fn within_cluster_edges(clusters: &[u32]) -> Vec<(u64, u64)> {
    let mut edges = Vec::new();
    for (i, a) in clusters.iter().enumerate() {
        for (j, b) in clusters.iter().enumerate() {
            if i != j && a == b {
                edges.push((i as u64, j as u64));
            }
        }
    }
    edges
}

// ---------------------------------------------------------------------------------------------
// The cluster fixture shared by the Neyman and the Bayesian-bootstrap tests.
// ---------------------------------------------------------------------------------------------

const CLUSTER_IDS: [u32; 14] = [0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5];
const CLUSTER_Y: [f64; 14] = [3., 4., 2., 2., 3., 6., 8., 4., 5., 5., 10., 11., 3., 4.];
/// Clusters 0, 2 and 4 are treated.
const CLUSTER_TREATED: [bool; 6] = [true, false, true, false, true, false];

fn sample_variance(values: &[f64]) -> f64 {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64
}

/// The realized allocation treats the declared number of clusters.
fn assert_treated_cluster_calibration(result: &StudyResult, treated_clusters: f64, label: &str) {
    let calibration = report(result, "interference.assignment_calibration");
    near(calibration.original_ate, treated_clusters, 1e-12, label);
    near(calibration.refuted_ate, treated_clusters, 1e-12, label);
    near(calibration.comparison, 1.0, 1e-12, label);
    assert!(calibration.passed, "{label}: {calibration:?}");
}

/// Copies of the Neyman fixture in the few-cluster reference design: nine clusters per arm, at
/// the reference posterior row's floor and below the fifty of the Dirichlet law.
const REFERENCE_REPLICAS: usize = 3;

const REFERENCE_ROW: &str = "interference:cluster_randomization_total:\
                             cluster_student_reference_posterior:\
                             exposure_contrast_pointwise_95_posterior_quantiles";

fn reference_cluster_ids() -> Vec<u32> {
    (0..REFERENCE_REPLICAS)
        .flat_map(|replica| CLUSTER_IDS.iter().map(move |&cluster| cluster + 6 * replica as u32))
        .collect()
}

fn reference_cluster_outcomes() -> Vec<f64> {
    (0..REFERENCE_REPLICAS).flat_map(|_| CLUSTER_Y).collect()
}

fn reference_cluster_design() -> Design {
    let ids = reference_cluster_ids();
    let assignment: Vec<bool> =
        ids.iter().map(|&cluster| CLUSTER_TREATED[cluster as usize % 6]).collect();
    Design::new(
        reference_cluster_outcomes(),
        &within_cluster_edges(&ids),
        assignment,
        contrast_query(
            AssignmentDesign::ClusterRandomization {
                clusters: Arc::from(ids),
                treated_clusters: 3 * REFERENCE_REPLICAS,
            },
            ExposureMapping::NeighborFraction,
            (0.0, 0.0),
            (1.0, 1.0),
        ),
    )
}

/// `(contrast, conservative variance, Welch-Satterthwaite degrees of freedom)` of the replicated
/// fixture from their definitions: scaled cluster totals `total * K / n`, the difference of arm
/// means, the sum of the two `s^2 / m` terms, and `(v_1 + v_0)^2 / (v_1^2 / (m - 1) + v_0^2 /
/// (m - 1))`.
fn reference_cluster_truth() -> (f64, f64, f64) {
    let (ids, outcomes) = (reference_cluster_ids(), reference_cluster_outcomes());
    let k = 6 * REFERENCE_REPLICAS;
    let mut totals = vec![0.0_f64; k];
    for (unit, &cluster) in ids.iter().enumerate() {
        totals[cluster as usize] += outcomes[unit];
    }
    let scale = k as f64 / ids.len() as f64;
    let scaled = |treated: bool| -> Vec<f64> {
        (0..k).filter(|&c| CLUSTER_TREATED[c % 6] == treated).map(|c| totals[c] * scale).collect()
    };
    let (treated, control) = (scaled(true), scaled(false));
    assert_eq!((treated.len(), control.len()), (9, 9));
    for (got, want) in treated.iter().zip([3.0_f64, 6.0, 9.0].repeat(REFERENCE_REPLICAS)) {
        assert!((got - want).abs() < 1e-12);
    }
    for (got, want) in control.iter().zip([3.0_f64, 6.0, 3.0].repeat(REFERENCE_REPLICAS)) {
        assert!((got - want).abs() < 1e-12);
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let horvitz_thompson = mean(&treated) - mean(&control);
    let arm = |totals: &[f64]| sample_variance(totals) / totals.len() as f64;
    let (treated_variance, control_variance) = (arm(&treated), arm(&control));
    let variance = treated_variance + control_variance;
    let df = variance.powi(2)
        / (treated_variance.powi(2) / (treated.len() - 1) as f64
            + control_variance.powi(2) / (control.len() - 1) as f64);
    // The hand-counted values stated in the module documentation.
    assert!((horvitz_thompson - 2.0).abs() < 1e-12);
    assert!((treated_variance - 0.75).abs() < 1e-12);
    assert!((control_variance - 0.25).abs() < 1e-12);
    assert!((df - 12.8).abs() < 1e-12);
    (horvitz_thompson, variance, df)
}

/// Independent check previously cited by the claim of graphless
/// `interference:cluster_randomization_total:cluster_student_reference_posterior:exposure_contrast_pointwise_95_posterior_quantiles`;
/// kept a scientific row after the per-unit citation fields were removed.
#[test]
fn cluster_bayesian_bootstrap_of_few_clusters_is_the_student_reference_law_on_every_coordinate() {
    on_large_stack(|| {
        const DRAWS: usize = 20_000;
        // Nine clusters per arm is below the fifty at which the Dirichlet weights carry the
        // spread of an arm mean, so the posterior is the Student-t reference law: centred at the
        // design-based contrast, scale the cluster Neyman standard error, Welch-Satterthwaite
        // degrees of freedom.
        let (horvitz_thompson, variance, df) = reference_cluster_truth();
        let design = reference_cluster_design();
        let scale = variance.sqrt();
        let critical = antecedent_stats::student_t_ppf(0.975, df);
        // The library's quantile is the one the route uses; anchor it to an external value:
        // t_{0.975} at 12.8 degrees of freedom by Simpson integration of the Student density
        // (Python, math.lgamma) and bisection.
        assert!((critical - 2.163_805_053_567_804).abs() < 1e-8, "t quantile {critical}");
        let half = scale * critical;
        // The draws are the law's symmetric quantile grid, so their mean is its centre; draws
        // resampled across structures are held to six standard errors of the mean.
        let mean_tolerance = 6.0 * scale * (df / (df - 2.0)).sqrt() / (DRAWS as f64).sqrt();
        walk(
            &design,
            &InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(DRAWS)),
            EstimatorId::InterferenceClusterBayesianBootstrap,
            horvitz_thompson,
            mean_tolerance,
            9_102,
            &|result: &StudyResult, suite: RefuteSuite, label: &str| {
                let posterior = result.posterior.as_ref().expect("a contrast posterior");
                assert_eq!(posterior.draws.n_draws, DRAWS, "{label}");
                let column = posterior.effect_column().unwrap();
                near(posterior.summaries.mean[column], horvitz_thompson, mean_tolerance, label);
                // The central 95% interval is the design-based contrast plus and minus the
                // Student-t critical value times the standard error, to within 1%.
                near(posterior.summaries.q025[column], horvitz_thompson - half, 0.01 * half, label);
                near(posterior.summaries.q975[column], horvitz_thompson + half, 0.01 * half, label);
                assert!(
                    result.diagnostics.iter().any(|diagnostic| {
                        diagnostic.code.as_ref()
                            == antecedent_io::graphless_support::DESIGN_POSTERIOR_ROW_CODE
                    }),
                    "{label}: the fit states its support row"
                );
                assert_eq!(
                    result.unit().map(UnitRef::record_id).as_deref(),
                    Some(REFERENCE_ROW),
                    "{label}"
                );
                let found = ids(result);
                if suite == RefuteSuite::None {
                    assert!(found.is_empty(), "{label}: {found:?}");
                } else {
                    // The model-based route reports no design-based estimate, so only the
                    // realized cluster allocation is checked.
                    assert_eq!(found, ["interference.assignment_calibration"], "{label}");
                    assert_treated_cluster_calibration(
                        result,
                        (3 * REFERENCE_REPLICAS) as f64,
                        label,
                    );
                }
            },
        );
    });
}

// ---------------------------------------------------------------------------------------------
// Exact two-stage saturation.
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Supplied-propensity observational exposure.
// ---------------------------------------------------------------------------------------------
