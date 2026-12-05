//! Average effect of a binary treatment on the tabular graph classes `Dag`, `Cpdag`, `Pag`,
//! `CoDetermined` and `Unknown`.
//!
//! Three designs, each with a truth derived without the engine:
//!
//! * Frequentist adjustment estimators on the balanced confounded table of the shared
//!   known-truth module (`static_adjustment_known_truth.rs`): `y = 2 t + z` with
//!   `P(t = 1 | z)` equal to 1/3 and 2/3, so the naive contrast is `2 + 2/3` and the
//!   `z`-stratified contrast, which every adjustment estimator reproduces exactly, is 2. The
//!   causal forest runs on the constant-arm outcome `y = 2 t` its ridge fit reproduces. The
//!   `Unknown` tier design has the two tier-order scenario effects 1 and 1. A `Dag` runs its
//!   linear adjustment on the `linear_gaussian_ate` pin (`dag_routes`).
//! * Bayesian g-computation on a `Cpdag` or `Pag` supplied or accepted structure
//!   (`class_explicit_known_truth.rs`): `y = 2 t + 2 z +/- 0.2` with counts 6/2/2/6 whose
//!   two-completion CPDAG publishes the mean 2.5 of the completion effects 3 and 2, and a
//!   visible PAG on the `z`-independent design publishes 2; on the tier classes
//!   (`tiered_average_effect_closed_form.rs`) the closure functional 2 of the noise-free
//!   additive law and the two scenario effects 1 and -1.
//! * Graph posteriors over `Dag`, `Cpdag` and `Pag` atoms
//!   (`class_posterior_known_truth.rs`, pin `bayesian/known_truth_mixtures`): the direct atom
//!   publishes the confounded contrast 3, the `z`-adjusted atom the coefficient 2, the
//!   reverse-causal atom stays unidentified with mass 0.2. The `Dag` posterior reuses the same
//!   three atoms as its sibling classes, as the source's own comment states.
//!
//! The estimators that fix their own design (front door, instrument, regression discontinuity,
//! quantile, functional and Bayesian estimators of a `Dag`) are in `average_effect_dag_routes`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::support::{SupportGraphClass as G, SupportStructure};
use antecedent::{AcceptedGraph, BayesianConfig, EstimatorId, EstimatorSpec, InferenceMode, Study};
use antecedent_core::{AverageEffectQuery, CausalQuery, VariableId};
use antecedent_data::{TableView, TabularData};
use antecedent_discovery::adjacency_mask::{
    adjacency_mask_from_cpdag, adjacency_masks_from_pag, set_edge,
};
use antecedent_discovery::{GraphPosterior, GraphPosteriorAtomKind, SamplingSummary};
use antecedent_estimate::{
    CausalForest, DmlAte, DrLearner, GlmAdjustmentAte, PropensityStratification,
};
use antecedent_graph::{Cpdag, Dag, DenseNodeId, Pag, TieredBackground, WithinTier};
use antecedent_learn::{LearnerSpec, LinearSpec};
use antecedent_prob::InferenceDiagnostics;
use antecedent_stats::GlmFamily;

use crate::matrix_harness::{Case, Run};

#[allow(
    clippy::duplicate_mod,
    reason = "The two fixture families use the same known-truth cells in separate namespaces."
)]
#[path = "../../known_truth_cells/mod.rs"]
mod cells;
#[path = "average_effect_dag_routes.rs"]
mod dag_routes;

/// Exact designs: floating-point round-off of a handful of solves.
const EXACT: f64 = 1e-9;
/// Estimators whose propensity comes from an iterative logistic fit stopped at the library's
/// convergence tolerance.
const ITERATIVE: f64 = 1e-6;

/// The coordinate of a case in the shared module's vocabulary.
pub(super) fn coordinate(case: &Case) -> Result<cells::Coordinate, String> {
    let graph = match case.graph_class() {
        G::Dag => cells::GraphKind::Dag,
        G::Cpdag => cells::GraphKind::Cpdag,
        G::Pag => cells::GraphKind::Pag,
        G::Admg => cells::GraphKind::Admg,
        G::Unknown => cells::GraphKind::Unknown,
        G::CoDetermined => cells::GraphKind::CoDetermined,
        _ => return Err(case.no_design()),
    };
    let structure = match case.structure() {
        SupportStructure::Explicit => cells::Structure::Explicit,
        SupportStructure::Accepted => cells::Structure::Accepted,
        SupportStructure::GraphPosterior => cells::Structure::GraphPosterior,
        _ => return Err(case.no_design()),
    };
    Ok(cells::Coordinate {
        text: case.unit_id(),
        query: case.query().as_str().to_owned(),
        graph,
        structure,
        bayesian: case.bayesian(),
        suite: case.suite(),
        suite_label: case.cell.validation.as_str().to_owned(),
    })
}

/// Every graph class and structure of the average-effect fixture that this file serves.
pub fn prepare(case: &Case) -> Result<Run, String> {
    if case.graph_posterior() {
        return graph_posterior(case);
    }
    match (case.graph_class(), case.bayesian()) {
        // The `Dag` linear adjustment runs on its own pin, with its refuter bands.
        (G::Dag, bayesian) => match adjustment_spec(case.estimator) {
            Some(spec) if !bayesian && case.estimator != EstimatorId::LinearAdjustmentAte => {
                adjustment(case, spec)
            }
            _ => dag_routes::prepare(case),
        },
        (G::Cpdag | G::Pag | G::CoDetermined | G::Unknown, false) => {
            match adjustment_spec(case.estimator) {
                Some(spec) => adjustment(case, spec),
                None => Err(case.no_design()),
            }
        }
        (G::Cpdag | G::Pag, true) if case.estimator == EstimatorId::BayesianGcomp => {
            class_bayesian(case)
        }
        (G::CoDetermined, true) if case.estimator == EstimatorId::BayesianGcomp => {
            codetermined_bayesian()
        }
        (G::Unknown, true) if case.estimator == EstimatorId::BayesianGcomp => unknown_bayesian(),
        _ => Err(case.no_design()),
    }
}

// ------------------------------------------------------------------ adjustment estimators

fn linear() -> LearnerSpec {
    LearnerSpec::Linear(LinearSpec::default())
}

fn constant_arm(t: f64, _z: f64) -> f64 {
    2.0 * t
}

fn constant_arm_unknown(_era: f64, t: f64) -> f64 {
    t
}

/// One adjustment estimator of the shared design: its spec, its tolerance, and whether it runs
/// on the constant-arm outcome.
struct Adjustment {
    spec: EstimatorSpec,
    tolerance: f64,
    constant_arm: bool,
}

fn adjustment_spec(id: EstimatorId) -> Option<Adjustment> {
    let (spec, tolerance, constant_arm) = match id {
        EstimatorId::Aipw => (EstimatorSpec::Default(EstimatorId::Aipw), EXACT, false),
        EstimatorId::Dml => (
            EstimatorSpec::Dml(Box::new(DmlAte::new().with_outcome(linear()).with_folds(4))),
            EXACT,
            false,
        ),
        EstimatorId::DrLearner => (
            EstimatorSpec::DrLearner(Box::new(
                DrLearner::new().with_outcome(linear()).with_folds(4),
            )),
            EXACT,
            false,
        ),
        EstimatorId::CausalForest => (
            EstimatorSpec::CausalForest(Box::new(CausalForest::new().with_n_trees(100))),
            EXACT,
            true,
        ),
        // The identity-link member of the GLM family on a noise-free linear law is exact.
        EstimatorId::GlmAdjustment => (
            EstimatorSpec::GlmAdjustment(Box::new(
                GlmAdjustmentAte::new()
                    .with_family(GlmFamily::GaussianIdentity)
                    .with_bootstrap_replicates(0),
            )),
            EXACT,
            false,
        ),
        EstimatorId::PropensityWeighting => {
            (EstimatorSpec::Default(EstimatorId::PropensityWeighting), ITERATIVE, false)
        }
        EstimatorId::PropensityMatching => {
            (EstimatorSpec::Default(EstimatorId::PropensityMatching), ITERATIVE, false)
        }
        // Two strata cut the fitted scores between the two `z` cells (each holds half the rows).
        EstimatorId::PropensityStratification => (
            EstimatorSpec::PropensityStratification(Box::new(
                PropensityStratification::new().with_n_strata(2).with_bootstrap_replicates(0),
            )),
            EXACT,
            false,
        ),
        EstimatorId::DistanceMatching => {
            (EstimatorSpec::Default(EstimatorId::DistanceMatching), EXACT, false)
        }
        EstimatorId::LinearAdjustmentAte => {
            (EstimatorSpec::Default(EstimatorId::LinearAdjustmentAte), EXACT, false)
        }
        _ => return None,
    };
    Some(Adjustment { spec, tolerance, constant_arm })
}

/// A Frequentist adjustment estimator on the balanced confounded design, read under the case's
/// graph class and structure source.
fn adjustment(case: &Case, adjustment: Adjustment) -> Result<Run, String> {
    let Adjustment { spec, tolerance, constant_arm: constant } = adjustment;
    let coordinate = coordinate(case)?;
    let (design, truth) = if constant {
        let truth = cells::stratified_truth_with(constant_arm);
        assert!((truth - 2.0).abs() < 1e-12, "forest design truth {truth}");
        let design = cells::Design {
            main: cells::table_with(constant_arm),
            unknown: cells::unknown_table_with(constant_arm_unknown),
            ..cells::Design::confounded()
        };
        (design, truth)
    } else {
        (cells::Design::confounded(), cells::confounded_truth())
    };
    let query = CausalQuery::AverageEffect(cells::binary_query(&coordinate, &design));
    let mut builder = cells::study_for(&coordinate, &design)
        .query(query)
        .estimator(spec.clone())
        .inference(InferenceMode::Frequentist);
    if matches!(spec, EstimatorSpec::Default(_)) {
        builder = builder.bootstrap_replicates(0);
    }
    let estimator = case.estimator.as_str().to_owned();
    Ok(Run::new(builder, 31, move |_case, result| {
        cells::assert_coordinate(
            &coordinate,
            &estimator,
            result,
            truth,
            &cells::UNKNOWN_TRUTH,
            tolerance,
        );
    }))
}

// ------------------------------------------------------------------ class pins

fn pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/bayesian/known_truth_mixtures/expected.json"
    ))
    .unwrap()
}

fn floats(value: &serde_json::Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

/// Confounded `(z, t)` design of the fixture: `Y = 2T + 2Z +/- 0.2`, counts 6/2/2/6.
fn confounded_data(n: usize) -> TabularData {
    let (mut treatment, mut outcome, mut confounder) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..(n / 16) {
        for (z, t, count) in [(0.0, 0.0, 6), (0.0, 1.0, 2), (1.0, 0.0, 2), (1.0, 1.0, 6)] {
            for row in 0..count {
                let epsilon = if row % 2 == 0 { -0.2 } else { 0.2 };
                treatment.push(t);
                confounder.push(z);
                outcome.push(2.0 * t + 2.0 * z + epsilon);
            }
        }
    }
    TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("z", confounder.as_slice()),
    ])
    .unwrap()
}

/// `Z` independent of `T` (equal cell counts), `Y = 2T + 2Z +/- 0.2`: the structural
/// coefficient 2 is the effect under every adjustment set.
fn balanced_data(n: usize) -> TabularData {
    let (mut treatment, mut outcome, mut covariate) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..(n / 8) {
        for (z, t) in [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)] {
            for row in 0..2 {
                let epsilon = if row % 2 == 0 { -0.2 } else { 0.2 };
                treatment.push(t);
                covariate.push(z);
                outcome.push(2.0 * t + 2.0 * z + epsilon);
            }
        }
    }
    TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("z", covariate.as_slice()),
    ])
    .unwrap()
}

fn average_effect_query() -> CausalQuery {
    CausalQuery::AverageEffect(AverageEffectQuery::binary_ate(
        VariableId::from_raw(0),
        VariableId::from_raw(1),
    ))
}

/// `z - t` undirected with `z -> y`, `t -> y`: completions `z -> t` (effect 2) and `t -> z` (3).
fn two_completion_cpdag() -> Cpdag {
    let mut g = Cpdag::with_variables(3);
    g.insert_directed(d(2), d(1)).unwrap();
    g.insert_directed(d(0), d(1)).unwrap();
    g.insert_undirected(d(2), d(0)).unwrap();
    g
}

/// `z -> t -> y` with `z` not adjacent to `y`: a visible edge, one completion.
fn visible_pag() -> Pag {
    let mut g = Pag::with_variables(3);
    g.insert_directed(d(2), d(0)).unwrap();
    g.insert_directed(d(0), d(1)).unwrap();
    g
}

/// Bayesian g-computation on a supplied or accepted `Cpdag` or `Pag`.
fn class_bayesian(case: &Case) -> Result<Run, String> {
    let pin = pin();
    let ate = &pin["static_average_effect"];
    let n = usize::try_from(ate["n"].as_u64().unwrap()).unwrap();
    let effects = floats(&ate["identified_atom_effects"]);
    let band = ate["effect_abs_tolerance"].as_f64().unwrap();
    let accepted = case.accepted();
    let (builder, truth) = match case.graph_class() {
        G::Cpdag => {
            let builder = Study::tabular(confounded_data(n));
            let graph = two_completion_cpdag();
            let builder = if accepted {
                builder.graph(AcceptedGraph::from(graph))
            } else {
                builder.graph(graph)
            };
            (builder, f64::midpoint(effects[0], effects[1]))
        }
        G::Pag => {
            let builder = Study::tabular(balanced_data(n));
            let graph = visible_pag();
            let builder = if accepted {
                builder.graph(AcceptedGraph::from(graph))
            } else {
                builder.graph(graph)
            };
            (builder, effects[1])
        }
        _ => return Err(case.no_design()),
    };
    let builder = builder
        .query(average_effect_query())
        .estimator(EstimatorId::BayesianGcomp)
        .inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(1024).prior_scale(1_000_000.0),
        ))
        .bootstrap_replicates(0);
    let tolerance = 1.3 * band;
    Ok(Run::new(builder, 3, move |_case, result| {
        let ate = result.estimate().as_effect().unwrap().ate;
        assert!((ate - truth).abs() < tolerance, "ate {ate} vs closed form {truth}");
    }))
}

// ------------------------------------------------------------------ graph posteriors

fn sampling(weights: &[f64]) -> SamplingSummary {
    SamplingSummary {
        ess: 1.0 / weights.iter().map(|w| w * w).sum::<f64>(),
        diagnostics: InferenceDiagnostics::analytic("average_effect_static"),
        rejected_invalid: 0,
    }
}

fn dag_cpdag(edges: &[(u32, u32)]) -> Cpdag {
    let mut g = Dag::with_variables(3);
    for &(a, b) in edges {
        g.insert_directed(d(a), d(b)).unwrap();
    }
    Cpdag::from_dag(&g)
}

fn cpdag_posterior(weights: &[f64], graphs: &[Cpdag]) -> GraphPosterior {
    let masks: Vec<_> = graphs.iter().map(|g| adjacency_mask_from_cpdag(g).unwrap()).collect();
    GraphPosterior::from_atoms(
        3,
        weights.to_vec(),
        masks,
        vec![0.0; 9],
        vec![0.0; 9],
        sampling(weights),
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Cpdag)
}

fn pag_of(edges: &[(u32, u32)]) -> Pag {
    let mut g = Pag::with_variables(3);
    for &(a, b) in edges {
        g.insert_directed(d(a), d(b)).unwrap();
    }
    g
}

fn pag_posterior(weights: &[f64], graphs: &[Pag]) -> GraphPosterior {
    let (mut masks, mut marks) = (Vec::new(), Vec::new());
    for graph in graphs {
        let (adj, mark) = adjacency_masks_from_pag(graph).unwrap();
        masks.push(adj);
        marks.push(mark);
    }
    GraphPosterior::from_atoms(
        3,
        weights.to_vec(),
        masks,
        vec![0.0; 9],
        vec![0.0; 9],
        sampling(weights),
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Pag)
    .with_mark_atoms(marks)
    .unwrap()
}

/// The fixture's three disagreeing atoms: `T -> Y` (direct), `Z -> T, Z -> Y, T -> Y`
/// (adjusted) and the reverse-causal `Y -> T` (unidentified), as CPDAG atoms.
fn cpdag_atoms(weights: &[f64]) -> GraphPosterior {
    cpdag_posterior(
        weights,
        &[dag_cpdag(&[(0, 1)]), dag_cpdag(&[(0, 1), (2, 0), (2, 1)]), dag_cpdag(&[(1, 0)])],
    )
}

/// One identified PAG atom (`Z -> T -> Y`, `Z` not adjacent to `Y`) and the unidentified
/// reverse-causal `Y -> T`.
fn pag_atoms(weights: &[f64]) -> GraphPosterior {
    pag_posterior(weights, &[pag_of(&[(2, 0), (0, 1)]), pag_of(&[(1, 0)])])
}

/// The same three atoms as DAG atoms.
fn dag_atoms(weights: &[f64]) -> GraphPosterior {
    let direct = set_edge(0, 3, 0, 1, true);
    let adjusted = set_edge(set_edge(set_edge(0, 3, 0, 1, true), 3, 2, 0, true), 3, 2, 1, true);
    let unidentified = set_edge(0, 3, 1, 0, true);
    GraphPosterior::from_atoms(
        3,
        weights.to_vec(),
        vec![direct, adjusted, unidentified],
        vec![0.0; 9],
        vec![0.0; 9],
        sampling(weights),
    )
    .unwrap()
}

fn assert_matches_some_atom(atoms: &[Vec<f64>], truth: f64, tolerance: f64) {
    assert!(
        atoms.iter().any(|atom| atom.len() == 1 && (atom[0] - truth).abs() < tolerance),
        "no atom matches the closed form {truth}; atoms {atoms:?}"
    );
}

/// `AverageEffect` over a graph posterior of `Dag`, `Cpdag` or `Pag` atoms: the confounded
/// atoms publish the closed-form effects 3 (direct) and 2 (`z`-adjusted); the `Pag` atom on a
/// `z`-independent design publishes the structural coefficient 2; the reverse-causal atom's
/// mass stays unidentified at the fixture's 0.2. The `Dag` posterior has the three atoms of
/// the `Cpdag` one on the same confounded table, so the same closed forms apply to it.
fn graph_posterior(case: &Case) -> Result<Run, String> {
    let pin = pin();
    let ate = &pin["static_average_effect"];
    let n = usize::try_from(ate["n"].as_u64().unwrap()).unwrap();
    let weights = floats(&ate["posterior_weights"]);
    let effects = floats(&ate["identified_atom_effects"]);
    let (direct, adjusted) = (effects[0], effects[1]);
    let unidentified = ate["expected_unidentified_mass"].as_f64().unwrap();
    let pag_weights = [weights[0] + weights[1], weights[2]];
    let (data, posterior, expected) = match case.graph_class() {
        G::Cpdag => (confounded_data(n), cpdag_atoms(&weights), vec![direct, adjusted]),
        G::Dag => (confounded_data(n), dag_atoms(&weights), vec![direct, adjusted]),
        G::Pag => (balanced_data(n), pag_atoms(&pag_weights), vec![adjusted]),
        _ => return Err(case.no_design()),
    };
    let (inference, tolerance) = if case.bayesian() {
        (
            InferenceMode::Bayesian(
                BayesianConfig::conjugate().n_draws(256).prior_scale(1_000_000.0),
            ),
            ate["effect_abs_tolerance"].as_f64().unwrap(),
        )
    } else {
        (InferenceMode::Frequentist, 1e-6)
    };
    let builder = Study::tabular(data)
        .graph_posterior(posterior)
        .query(average_effect_query())
        .inference(inference)
        .bootstrap_replicates(0);
    Ok(Run::new(builder, 11, move |_case, result| {
        let atoms = cells::identified_atoms(result);
        assert_eq!(atoms.len(), expected.len(), "identified atoms {atoms:?}");
        for truth in &expected {
            assert_matches_some_atom(&atoms, *truth, tolerance);
        }
        let mass = cells::unidentified_mass(result);
        assert!((mass - unidentified).abs() < 1e-9, "unidentified mass {mass} vs {unidentified}");
    }))
}

// ------------------------------------------------------------------ tier classes

/// Posterior draws requested from the Bayesian tier cells.
const DRAWS: usize = 20_000;

/// Tolerance of a mean of posterior draws about an analytically known posterior mean: six
/// standard errors of the Monte Carlo mean (using a conservative 2 000 retained draws) plus
/// the prior-shrinkage bound.
fn draw_mean_tolerance(posterior_sd: f64) -> f64 {
    6.0 * posterior_sd / 2_000f64.sqrt() + 1e-6
}

fn tier_truths() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/tiered_average_effect_truth/expected.json"
    ))
    .unwrap()
}

fn tier_bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(DRAWS).prior_scale(1_000.0))
}

fn tier_query(data: &TabularData) -> AverageEffectQuery {
    let schema = data.schema();
    AverageEffectQuery::binary_ate(schema.id_of("t").unwrap(), schema.id_of("y").unwrap())
}

const REPLICATES: usize = 10;

/// The noise-free law `y = 2 t + z - 0.5 u`.
fn codetermined_law(t: f64, z: f64, u: f64) -> f64 {
    2.0 * t + z - 0.5 * u
}

/// Rows `(z, u, t)`: `z` and `u` range over `{-1, 0, 1}`; every cell holds `2 R` controls and
/// `(z + 2) R` treated rows, so `P(t = 1 | z)` is 1/3, 1/2, 3/5. The rows are permuted by a
/// stride coprime to their count (360).
fn codetermined_rows() -> Vec<(f64, f64, f64)> {
    let mut rows = Vec::new();
    for u in [-1.0, 0.0, 1.0] {
        for (index, z) in [-1.0, 0.0, 1.0].into_iter().enumerate() {
            for _ in 0..2 * REPLICATES {
                rows.push((z, u, 0.0));
            }
            for _ in 0..(index + 1) * REPLICATES {
                rows.push((z, u, 1.0));
            }
        }
    }
    let n = rows.len();
    assert_eq!(n, 360);
    (0..n).map(|i| rows[(i * 7) % n]).collect()
}

fn codetermined_data() -> TabularData {
    let rows = codetermined_rows();
    let z: Vec<f64> = rows.iter().map(|r| r.0).collect();
    let u: Vec<f64> = rows.iter().map(|r| r.1).collect();
    let t: Vec<f64> = rows.iter().map(|r| r.2).collect();
    let y: Vec<f64> = rows.iter().map(|r| codetermined_law(r.2, r.0, r.1)).collect();
    TabularData::from_f64_columns([
        ("z", z.as_slice()),
        ("u", u.as_slice()),
        ("t", t.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap()
}

/// The closure functional on the empirical law of `(z, u)`: the row average of
/// `mu(1, z, u) - mu(0, z, u)`, enumerated by hand.
fn codetermined_closure_functional() -> f64 {
    let rows = codetermined_rows();
    rows.iter()
        .map(|&(z, u, _)| codetermined_law(1.0, z, u) - codetermined_law(0.0, z, u))
        .sum::<f64>()
        / rows.len() as f64
}

/// Amplitude of the `e_m` column in `m = t + 0.2 era + 0.5 e_m`.
const EM: f64 = 0.5;

/// `{era} | {t, m} | {y}` with binary `t`: cells `(era, t)` weighted 3:1:1:3, each crossed with
/// `(e_m, e_y)` in `{-1, 1}^2`, replicated four times (128 rows); `m = t + 0.2 era + 0.5 e_m`,
/// `y = -t + 2 m + 0.2 era + e_y`. OLS recovers each stated coefficient exactly.
fn unknown_data() -> TabularData {
    let (mut era, mut t, mut m, mut y) = (vec![], vec![], vec![], vec![]);
    for _ in 0..4 {
        for a in [-1.0, 1.0] {
            for t_i in [0.0, 1.0] {
                let weight = if (a < 0.0) == (t_i < 0.5) { 3 } else { 1 };
                for _ in 0..weight {
                    for e_m in [-1.0, 1.0] {
                        for e_y in [-1.0, 1.0] {
                            let m_i = t_i + 0.2 * a + EM * e_m;
                            era.push(a);
                            t.push(t_i);
                            m.push(m_i);
                            y.push(-t_i + 2.0 * m_i + 0.2 * a + e_y);
                        }
                    }
                }
            }
        }
    }
    TabularData::from_f64_columns([
        ("era", era.as_slice()),
        ("t", t.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap()
}

fn tiered(data: &TabularData, tiers: &[Vec<&str>], within: WithinTier) -> TieredBackground {
    TieredBackground::from_named(data.schema(), tiers, within).unwrap()
}

/// `AverageEffect x CoDetermined x explicit x Bayesian`: the law is additive in `t`, so the
/// closure functional (the row average of the contrast) is the coefficient 2.
fn codetermined_bayesian() -> Result<Run, String> {
    let truth = tier_truths()["codetermined"]["closure_effect"].as_f64().unwrap();
    let enumerated = codetermined_closure_functional();
    assert!((enumerated - truth).abs() < 1e-12, "enumerated {enumerated} vs fixture {truth}");
    let data = codetermined_data();
    let builder = Study::tabular(data.clone())
        .tiered_background(tiered(
            &data,
            &[vec!["z", "u"], vec!["t"], vec!["y"]],
            WithinTier::CoDetermined,
        ))
        .unwrap()
        .query(tier_query(&data))
        .estimator(EstimatorId::BayesianGcomp)
        .inference(tier_bayes());
    Ok(Run::new(builder, 19, move |_case, result| {
        let posterior = result.posterior.as_ref().expect("a posterior of the closure functional");
        let column = posterior.effect_column().unwrap();
        let (mean, sd) = (posterior.summaries.mean[column], posterior.summaries.sd[column]);
        // The posterior concentrates, so a draw-mean error far above this tolerance is a wrong
        // posterior, not noise.
        assert!(sd < 1e-2, "posterior sd {sd}");
        assert!(
            (mean - truth).abs() <= draw_mean_tolerance(sd),
            "posterior mean {mean} sd {sd} vs {truth}"
        );
    }))
}

/// `AverageEffect x Unknown x explicit x Bayesian`: one value per tier-order scenario, the
/// pretreatment total effect 1 and the closure direct effect -1; no scalar. `y = t + 0.6 era +
/// e_m + e_y` with `m` adjusted away: the `t`-coefficient is `-1 + 2 * 1` without `m` and the
/// structural `-1` with it.
fn unknown_bayesian() -> Result<Run, String> {
    let doc = tier_truths();
    let truth: Vec<f64> = doc["unknown"]["scenario_effects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(truth, vec![-1.0 + 2.0 * 1.0, -1.0]);
    let data = unknown_data();
    let builder = Study::tabular(data.clone())
        .tiered_background(tiered(
            &data,
            &[vec!["era"], vec!["t", "m"], vec!["y"]],
            WithinTier::Unknown,
        ))
        .unwrap()
        .query(tier_query(&data))
        .estimator(EstimatorId::BayesianGcomp)
        .inference(tier_bayes());
    Ok(Run::new(builder, 23, move |_case, result| {
        let effect = result.estimate().as_effect().unwrap();
        assert!(effect.ate.is_nan(), "no scenario is the effect");
        let values = effect.scenarios.effects.as_ref().expect("scenario posterior means");
        let intervals = effect.scenarios.intervals.as_ref().expect("scenario credible intervals");
        assert_eq!(values.len(), truth.len());
        for ((value, (lo, hi)), want) in values.iter().zip(intervals.iter()).zip(&truth) {
            // A credible interval of level at least 0.9 spans at least 3.2 posterior sd, so
            // width / 3.2 bounds the posterior sd from above.
            let sd_bound = (hi - lo) / 3.2;
            assert!(sd_bound < 0.5, "scenario posterior is not concentrated: width {}", hi - lo);
            assert!(
                (value - want).abs() <= draw_mean_tolerance(sd_bound),
                "{value} vs {want} (interval [{lo}, {hi}])"
            );
            assert!(*lo <= *want && *want <= *hi, "[{lo}, {hi}] vs {want}");
        }
    }))
}
