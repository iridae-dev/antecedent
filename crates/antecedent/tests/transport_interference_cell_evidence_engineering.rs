//! Engineering tests of the surface `transport_interference_cell_evidence.rs` covers. `transport_interference_cell_evidence.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::RetainedOperation;
use antecedent::{
    AcceptedGraph, BayesianConfig, CellStatus, InferenceMode, InterferenceSpec, RefuteSuite, Study,
    StudyBuilder, StudyResult, TransportTrialSpec,
};
use antecedent_core::{
    AssignmentDesign, CausalQuery, ContinuousDomain, DeclaredSamplingDesign, ExecutionContext,
    ExposureLevel, ExposureMapping, GridSpec, IdentificationStatus, InterferenceFunctional,
    InterferenceQuery, ResponseFunctional, ResponseQuery, TransportQuery, VariableId,
};
use antecedent_data::{NetworkData, NetworkEdge, TabularData};
use antecedent_discovery::{
    GraphPosterior, GraphPosteriorAtomKind, SamplingSummary, adjacency_mask_from_admg,
    adjacency_mask_from_cpdag, adjacency_masks_from_pag, set_edge,
};
use antecedent_estimate::ScoreDependence;
use antecedent_graph::{Admg, Cpdag, Dag, DenseNodeId, Pag, TemporalAdmg};
use antecedent_prob::InferenceDiagnostics;

/// Class and posterior estimation recurses deeply; run each body on a large stack.
fn on_large_stack(body: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(64 * 1024 * 1024)
        .spawn(body)
        .expect("spawn evidence thread")
        .join()
        .expect("evidence body panicked");
}

fn sampling(label: &str) -> SamplingSummary {
    SamplingSummary {
        ess: 1.0,
        diagnostics: InferenceDiagnostics::analytic(label),
        rejected_invalid: 0,
    }
}

fn node(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

fn ids(result: &StudyResult) -> Vec<String> {
    result.refutations.iter().map(|report| report.refuter.to_string()).collect()
}

// ---------------------------------------------------------------------------
// Transport.
// ---------------------------------------------------------------------------

const A: u32 = 0;
const Y: u32 = 1;
const TRIAL: u32 = 2;
const SEL: u32 = 3;
const PROP: u32 = 4;
const Z: u32 = 5;
const NODES: u32 = 6;

/// The pinned two-trial-row fixture with a covariate column. `selection` is the selection
/// probability the caller supplies on every row.
fn transport_data(selection: f64) -> TabularData {
    TabularData::from_f64_columns([
        ("a", &[1.0, 0.0, 0.0, 0.0][..]),
        ("y", &[3.0, 1.0, 0.0, 0.0][..]),
        ("trial", &[1.0, 1.0, 0.0, 0.0][..]),
        ("s", &[selection; 4][..]),
        ("e", &[0.5, 0.5, 0.5, 0.5][..]),
        ("z", &[0.0, 1.0, 0.0, 1.0][..]),
    ])
    .unwrap()
}

fn transport_query() -> TransportQuery {
    let response = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(Y),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(A),
            GridSpec::Values(Arc::from([0.0, 1.0])),
        ),
    });
    TransportQuery::new(response, "trial", "target", [VariableId::from_raw(A)])
}

fn trial_spec() -> TransportTrialSpec {
    TransportTrialSpec {
        trial: VariableId::from_raw(TRIAL),
        selection_probability: VariableId::from_raw(SEL),
        treatment_probability: VariableId::from_raw(PROP),
    }
}

fn targets(raw: &[u32]) -> Arc<[VariableId]> {
    Arc::from(raw.iter().map(|id| VariableId::from_raw(*id)).collect::<Vec<_>>())
}

fn transport_inference(bayesian: bool) -> InferenceMode {
    if bayesian {
        InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(2_000))
    } else {
        InferenceMode::Frequentist
    }
}

/// The closed-form values the transport cells are checked against.
#[allow(
    dead_code,
    reason = "a shape shared with transport_interference_cell_evidence.rs, whose tests use the rest"
)]
struct TransportPins {
    ipw: f64,
    ipw_tolerance: f64,
    mean: f64,
    mean_tolerance: f64,
    variance: f64,
    variance_tolerance: f64,
}

fn transport_pins() -> TransportPins {
    let ipw: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/staged_transport/expected.json"
    ))
    .unwrap();
    let posterior: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/bayesian_trial_transport/expected.json"
    ))
    .unwrap();
    TransportPins {
        ipw: ipw["ipw"].as_f64().unwrap(),
        ipw_tolerance: ipw["tolerance"].as_f64().unwrap(),
        mean: posterior["expected_mean"].as_f64().unwrap(),
        mean_tolerance: posterior["mean_tolerance"].as_f64().unwrap(),
        variance: posterior["expected_variance"].as_f64().unwrap(),
        variance_tolerance: posterior["variance_tolerance"].as_f64().unwrap(),
    }
}

/// A selection diagram, or a class of them, as the caller supplies it.
enum Graph {
    Dag(Dag),
    Admg(Admg),
    TemporalAdmg(TemporalAdmg),
    Cpdag(Cpdag),
    Pag(Pag),
}

/// How the structure reaches the study: declared outright or accepted from discovery.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Supplied {
    Explicit,
    Accepted,
}

fn bind(builder: StudyBuilder, graph: Graph, supplied: Supplied) -> StudyBuilder {
    match (graph, supplied) {
        (Graph::Dag(g), Supplied::Explicit) => builder.graph(g),
        (Graph::Dag(g), Supplied::Accepted) => builder.graph(AcceptedGraph::from(g)),
        (Graph::Admg(g), Supplied::Explicit) => builder.graph(g),
        (Graph::Admg(g), Supplied::Accepted) => builder.graph(AcceptedGraph::from(g)),
        (Graph::TemporalAdmg(g), Supplied::Explicit) => builder.graph(g),
        (Graph::TemporalAdmg(g), Supplied::Accepted) => builder.graph(AcceptedGraph::from(g)),
        (Graph::Cpdag(g), Supplied::Explicit) => builder.graph(g),
        (Graph::Cpdag(g), Supplied::Accepted) => builder.graph(AcceptedGraph::from(g)),
        (Graph::Pag(g), Supplied::Explicit) => builder.graph(g),
        (Graph::Pag(g), Supplied::Accepted) => builder.graph(AcceptedGraph::from(g)),
    }
}

fn finish(
    builder: StudyBuilder,
    selection_targets: &[u32],
    bayesian: bool,
    suite: RefuteSuite,
) -> Study {
    builder
        .query(CausalQuery::Transport(transport_query()))
        .selection_targets(targets(selection_targets))
        .transport_trial(trial_spec())
        .inference(transport_inference(bayesian))
        .refute(suite)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

fn transport_study(
    graph: Graph,
    supplied: Supplied,
    selection_targets: &[u32],
    bayesian: bool,
    suite: RefuteSuite,
    selection: f64,
) -> Study {
    let temporal = matches!(graph, Graph::TemporalAdmg(_));
    finish(
        declared_series(bind(Study::tabular(transport_data(selection)), graph, supplied), temporal),
        selection_targets,
        bayesian,
        suite,
    )
}

/// A temporal structure reads the four fixture rows as one series. The fixture declares that
/// series with a Newey-West lag of two, so the closed-form pins hold: the Bartlett error of
/// [`newey_west_se`] and blocks of two rows in the Bayesian draws. Without the declaration the
/// route sizes the series on the contrast's influence and reports the equal-weighted cosine
/// error, which the series-transport calibration measures; four rows have no closed form for it.
fn declared_series(builder: StudyBuilder, temporal: bool) -> StudyBuilder {
    if temporal {
        builder
            .sampling_design(DeclaredSamplingDesign::DependentTimeSeries)
            .score_dependence(ScoreDependence::NeweyWest { lag: 2 })
    } else {
        builder
    }
}

fn transport_posterior_study(
    posterior: GraphPosterior,
    temporal: bool,
    selection_targets: &[u32],
    bayesian: bool,
    suite: RefuteSuite,
    selection: f64,
) -> Study {
    finish(
        declared_series(
            Study::tabular(transport_data(selection)).graph_posterior(posterior),
            temporal,
        ),
        selection_targets,
        bayesian,
        suite,
    )
}

/// `a -> y`: the selection diagram of a model with no latent confounding.
fn direct_dag() -> Dag {
    let mut dag = Dag::with_variables(NODES);
    dag.insert_directed(node(A), node(Y)).unwrap();
    dag
}

fn directed_admg(directed: &[(u32, u32)], bidirected: &[(u32, u32)]) -> Admg {
    let mut graph = Admg::with_variables(NODES);
    for &(from, to) in directed {
        graph.insert_directed(node(from), node(to)).unwrap();
    }
    for &(left, right) in bidirected {
        graph.insert_bidirected(node(left), node(right)).unwrap();
    }
    graph
}

/// `a - y - z`: no collider, so three DAG completions (`a -> y -> z`, `a <- y -> z` and
/// `a <- y <- z`). With the covariate `z` as the selection target the first two certify the
/// direct formula (`z` is not an ancestor of `y`) and the third standardizes over `z`.
fn open_chain() -> Cpdag {
    let mut graph = Cpdag::with_variables(NODES);
    graph.insert_undirected(node(A), node(Y)).unwrap();
    graph.insert_undirected(node(Z), node(Y)).unwrap();
    graph
}

/// `a -> y <- z` as a Cpdag: the collider is compelled, so the class is the single DAG, and with
/// the covariate `z` as the selection target sID standardizes over it.
fn collider_cpdag() -> Cpdag {
    let mut dag = Dag::with_variables(NODES);
    dag.insert_directed(node(A), node(Y)).unwrap();
    dag.insert_directed(node(Z), node(Y)).unwrap();
    Cpdag::from_dag(&dag)
}

/// `a o-o y`: every completion and every ADMG sharing its m-separation model certifies the
/// direct formula when the selection target is not an ancestor of the outcome.
fn open_pag() -> Pag {
    let mut pag = Pag::with_variables(NODES);
    pag.insert_circle_circle(node(A), node(Y)).unwrap();
    pag
}

/// `a -> y` as a Pag: its MAG completion is itself.
fn direct_pag() -> Pag {
    let mut pag = Pag::with_variables(NODES);
    pag.insert_directed(node(A), node(Y)).unwrap();
    pag
}

/// `a -> z -> y` with `trial <-> s`: the non-singleton c-component leaves sID without a
/// certificate.
fn uncertified_pag() -> Pag {
    let mut pag = Pag::with_variables(NODES);
    pag.insert_directed(node(A), node(Z)).unwrap();
    pag.insert_directed(node(Z), node(Y)).unwrap();
    pag.insert_bidirected(node(TRIAL), node(SEL)).unwrap();
    pag
}

/// The selection diagram as the cell's graph class reads it, with the empty selection target set
/// (so the formula is the direct one on every class and member).
fn point_graph(class: &str) -> Graph {
    match class {
        "dag" => Graph::Dag(direct_dag()),
        "admg" => Graph::Admg(directed_admg(&[(A, Y)], &[])),
        "temporal_admg" => Graph::TemporalAdmg(
            TemporalAdmg::from_static_contemporaneous(&directed_admg(&[(A, Y)], &[])).unwrap(),
        ),
        "cpdag" => Graph::Cpdag(open_chain()),
        "pag" => Graph::Pag(open_pag()),
        other => panic!("unknown class {other}"),
    }
}

// ---------------------------------------------------------------------------
// Transport over a graph posterior.
// ---------------------------------------------------------------------------

/// The atoms of the Dag, Admg and `TemporalAdmg` posteriors, with the covariate `z` as the
/// selection target:
///
/// * `direct`: `a -> y`; no population-varying mechanism is an ancestor of `y`.
/// * `standardized`: `a -> y <- z`; `z` is a parentless pre-treatment covariate.
/// * `recursive`: `a -> z -> y`; sID certifies a recursive factorization the weighting cannot
///   evaluate.
/// * `uncertified`: `a -> z -> y` with `trial <-> s`: the non-singleton c-component leaves sID
///   without a certificate (an ADMG only).
fn posterior_atoms() -> [Admg; 4] {
    [
        directed_admg(&[(A, Y)], &[]),
        directed_admg(&[(A, Y), (Z, Y)], &[]),
        directed_admg(&[(A, Z), (Z, Y)], &[]),
        directed_admg(&[(A, Z), (Z, Y)], &[(TRIAL, SEL)]),
    ]
}

fn mask_posterior(
    kind: GraphPosteriorAtomKind,
    weights: &[f64],
    graphs: &[Admg],
    label: &str,
) -> GraphPosterior {
    let n = NODES as usize;
    let masks: Vec<_> = graphs.iter().map(|g| adjacency_mask_from_admg(g).unwrap()).collect();
    GraphPosterior::new(
        n,
        weights.to_vec(),
        masks,
        vec![0.0; n * n],
        vec![0.0; n * n],
        sampling(label),
    )
    .unwrap()
    .with_atom_kind(kind)
}

fn cpdag_posterior(weights: &[f64], graphs: &[Cpdag]) -> GraphPosterior {
    let n = NODES as usize;
    let masks: Vec<_> =
        graphs.iter().map(|graph| adjacency_mask_from_cpdag(graph).unwrap()).collect();
    GraphPosterior::new(
        n,
        weights.to_vec(),
        masks,
        vec![0.0; n * n],
        vec![0.0; n * n],
        sampling("graph_posterior_transport_cpdag"),
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Cpdag)
}

fn pag_posterior(weights: &[f64], graphs: &[Pag]) -> GraphPosterior {
    let n = NODES as usize;
    let mut masks = Vec::new();
    let mut marks = Vec::new();
    for graph in graphs {
        let (mask, mark) = adjacency_masks_from_pag(graph).unwrap();
        masks.push(mask);
        marks.push(mark);
    }
    GraphPosterior::new(
        n,
        weights.to_vec(),
        masks,
        vec![0.0; n * n],
        vec![0.0; n * n],
        sampling("graph_posterior_transport_pag"),
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Pag)
    .with_mark_atoms(marks)
    .unwrap()
}

/// The posterior of one atom kind and the mass each lost axis holds, decided atom by atom by sID
/// on its own selection diagram.
#[allow(
    dead_code,
    reason = "a shape shared with transport_interference_cell_evidence.rs, whose tests use the rest"
)]
struct PosteriorCase {
    posterior: GraphPosterior,
    identified: f64,
    unidentified: f64,
    unevaluable: f64,
    status: IdentificationStatus,
}

fn posterior_case(kind: &str) -> PosteriorCase {
    let atoms = posterior_atoms();
    match kind {
        // direct, standardized and recursive.
        "dag" | "temporal_admg" => PosteriorCase {
            posterior: mask_posterior(
                if kind == "dag" {
                    GraphPosteriorAtomKind::Dag
                } else {
                    GraphPosteriorAtomKind::TemporalAdmg
                },
                &[0.5, 0.3, 0.2],
                &atoms[..3],
                "graph_posterior_transport_dag",
            ),
            identified: 0.8,
            unidentified: 0.0,
            unevaluable: 0.2,
            status: IdentificationStatus::GraphDependent,
        },
        // direct, standardized, recursive and uncertified.
        "admg" => PosteriorCase {
            posterior: mask_posterior(
                GraphPosteriorAtomKind::Admg,
                &[0.35, 0.25, 0.2, 0.2],
                &atoms,
                "graph_posterior_transport_admg",
            ),
            identified: 0.6,
            unidentified: 0.2,
            unevaluable: 0.2,
            status: IdentificationStatus::GraphDependent,
        },
        // The open chain (two direct completions, one standardizing) and the compelled collider.
        "cpdag" => PosteriorCase {
            posterior: cpdag_posterior(&[0.7, 0.3], &[open_chain(), collider_cpdag()]),
            identified: 1.0,
            unidentified: 0.0,
            unevaluable: 0.0,
            status: IdentificationStatus::PartiallyIdentified,
        },
        // `a o-o y`, `a -> z -> y` with `trial <-> s`, and `a -> y`.
        "pag" => PosteriorCase {
            posterior: pag_posterior(
                &[0.5, 0.25, 0.25],
                &[open_pag(), uncertified_pag(), direct_pag()],
            ),
            identified: 0.75,
            unidentified: 0.25,
            unevaluable: 0.0,
            status: IdentificationStatus::GraphDependent,
        },
        other => panic!("unknown atom kind {other}"),
    }
}

/// Every transport structure the cells name executes from its retained operation once the
/// builder is gone, and returns the pinned contrast on the data it is handed.
#[test]
fn transport_cells_execute_from_the_retained_operation_after_builder_drop() {
    on_large_stack(|| {
        let ctx = ExecutionContext::for_tests(8_301);
        let pins = transport_pins();
        let data = transport_data(0.5);
        for bayesian in [false, true] {
            let mut cases: Vec<(String, Study)> = Vec::new();
            for class in ["dag", "admg", "temporal_admg", "cpdag", "pag"] {
                for supplied in [Supplied::Explicit, Supplied::Accepted] {
                    cases.push((
                        format!("{class} {supplied:?}"),
                        transport_study(
                            point_graph(class),
                            supplied,
                            &[],
                            bayesian,
                            RefuteSuite::Cheap,
                            0.5,
                        ),
                    ));
                }
            }
            for kind in ["dag", "admg", "temporal_admg", "cpdag", "pag"] {
                cases.push((
                    format!("{kind} posterior"),
                    transport_posterior_study(
                        posterior_case(kind).posterior,
                        kind == "temporal_admg",
                        &[Z],
                        bayesian,
                        RefuteSuite::Cheap,
                        0.5,
                    ),
                ));
            }
            for (label, builder) in cases {
                let mut prepared =
                    builder.prepare(&ctx).unwrap_or_else(|e| panic!("{label}: prepare {e}"));
                drop(builder);
                assert!(
                    matches!(
                        prepared.retained_operation(),
                        RetainedOperation::TransportTrial(_) | RetainedOperation::EstimatorRoute
                    ),
                    "{label}: the retained operation is a transport plan"
                );
                assert!(prepared.plan().lowered().is_some(), "{label}: a lowered program");
                let result = prepared
                    .estimate(&data, &ctx)
                    .unwrap_or_else(|e| panic!("{label}: estimate {e}"));
                assert!(
                    result
                        .diagnostics
                        .iter()
                        .any(|item| item.code.as_ref() == "exec.identify.cached"),
                    "{label}: the retained proof is reused"
                );
                let ate = result.estimate().as_effect().unwrap().ate;
                if bayesian {
                    assert!((ate - pins.mean).abs() < pins.mean_tolerance, "{label}: {ate}");
                } else {
                    assert!((ate - pins.ipw).abs() <= pins.ipw_tolerance, "{label}: {ate}");
                }
                assert_eq!(result.support_status(), Some(CellStatus::Supported), "{label}");
                assert!(
                    ids(&result).len() == 4,
                    "{label}: the cheap suite ran on the retained plan"
                );
                // A refreshed branch on the same schema keeps the retained operation.
                let again = prepared.estimate(&data, &ctx).unwrap();
                assert!(
                    (again.estimate().as_effect().unwrap().ate - ate).abs() < 1e-12 || bayesian
                );
                let _ = &mut prepared;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Interference.
// ---------------------------------------------------------------------------

fn bernoulli_query() -> InterferenceQuery {
    InterferenceQuery::new(
        AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) },
        ExposureMapping::NeighborCount,
        InterferenceFunctional::ExposureContrast {
            outcome: VariableId::from_raw(0),
            from: ExposureLevel { own: 0.0, neighbors: 1.0 },
            to: ExposureLevel { own: 1.0, neighbors: 0.0 },
        },
    )
}

fn unit_network(data: &TabularData, edges: &[(u64, u64)]) -> NetworkData {
    NetworkData::try_new(
        data.clone(),
        edges.iter().map(|&(from, to)| NetworkEdge::new(from, to, 1.0)).collect::<Vec<_>>(),
    )
    .unwrap()
}

/// The enumerated two-unit Bernoulli design of `assurance/verification/conformance/response/randomized_interference`.
#[allow(
    dead_code,
    reason = "a shape shared with transport_interference_cell_evidence.rs, whose tests use the rest"
)]
struct BernoulliPin {
    outcomes: Vec<f64>,
    data: TabularData,
    spec: InterferenceSpec,
    horvitz_thompson: f64,
    hajek: f64,
    variance: f64,
    minimum_probability: f64,
    atol: f64,
}

fn bernoulli_pin() -> BernoulliPin {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/randomized_interference/expected.json"
    ))
    .unwrap();
    let outcomes: Vec<f64> =
        pin["outcomes"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let assignment: Vec<bool> =
        pin["assignment"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
    let data = TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
    let edges: Vec<(u64, u64)> = pin["directed_edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|edge| (edge[0].as_u64().unwrap(), edge[1].as_u64().unwrap()))
        .collect();
    let expected = &pin["expected"];
    BernoulliPin {
        spec: InterferenceSpec {
            network: unit_network(&data, &edges),
            assignment: Arc::from(assignment),
        },
        outcomes,
        data,
        horvitz_thompson: expected["horvitz_thompson_contrast"].as_f64().unwrap(),
        hajek: expected["hajek_contrast"].as_f64().unwrap(),
        variance: expected["conservative_variance"].as_f64().unwrap(),
        minimum_probability: expected["minimum_exposure_probability"].as_f64().unwrap(),
        atol: pin["tolerance"]["atol"].as_f64().unwrap(),
    }
}

/// The stated Gaussian exposure model of `assurance/verification/conformance/estimate/bayesian_interference`:
/// `y = 2 + 3 own + 4 treated neighbors`, so (own 0, one treated neighbor) -> (own 1, none) is -1.
struct GaussianPin {
    outcomes: Vec<f64>,
    data: TabularData,
    spec: InterferenceSpec,
    contrast: f64,
    tolerance: f64,
}

fn gaussian_pin() -> GaussianPin {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/bayesian_interference/expected.json"
    ))
    .unwrap();
    let outcomes: Vec<f64> =
        fixture["outcomes"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let assignment: Vec<bool> =
        fixture["assignment"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
    let edges: Vec<(u64, u64)> = fixture["edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|edge| (edge[0].as_u64().unwrap(), edge[1].as_u64().unwrap()))
        .collect();
    let data = TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
    GaussianPin {
        spec: InterferenceSpec {
            network: unit_network(&data, &edges),
            assignment: Arc::from(assignment),
        },
        outcomes,
        data,
        contrast: fixture["expected_contrast"].as_f64().unwrap(),
        tolerance: fixture["tolerance"].as_f64().unwrap(),
    }
}

fn interference_graph(class: &str) -> Graph {
    match class {
        "dag" => Graph::Dag(Dag::with_variables(1)),
        "admg" => Graph::Admg(Admg::with_variables(1)),
        "temporal_admg" => Graph::TemporalAdmg(
            TemporalAdmg::from_static_contemporaneous(&Admg::with_variables(1)).unwrap(),
        ),
        "cpdag" => Graph::Cpdag(Cpdag::with_variables(1)),
        "pag" => Graph::Pag(Pag::with_variables(1)),
        other => panic!("unknown class {other}"),
    }
}

fn interference_inference(bayesian: bool) -> InferenceMode {
    if bayesian {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(20_000))
    } else {
        InferenceMode::Frequentist
    }
}

fn interference_study(
    class: &str,
    supplied: Supplied,
    (data, spec): (&TabularData, &InterferenceSpec),
    bayesian: bool,
    suite: RefuteSuite,
) -> Study {
    bind(Study::tabular(data.clone()), interference_graph(class), supplied)
        .query(CausalQuery::Interference(bernoulli_query()))
        .interference(spec.clone())
        .inference(interference_inference(bayesian))
        .refute(suite)
        .build()
        .unwrap()
}

/// Atoms over `[y, z, w]`: `y -> z`, the empty graph, `z -> y`, and the directed cycle
/// `y -> z -> w -> y`, which is no DAG, ADMG, Cpdag or Pag (weights 0.4, 0.3, 0.1, 0.2).
fn exposure_posterior(kind: GraphPosteriorAtomKind, weights: [f64; 4]) -> GraphPosterior {
    let cycle = set_edge(set_edge(set_edge(0, 3, 0, 1, true), 3, 1, 2, true), 3, 2, 0, true);
    GraphPosterior::new(
        3,
        weights.to_vec(),
        vec![set_edge(0, 3, 0, 1, true), 0, set_edge(0, 3, 1, 0, true), cycle],
        vec![0.0; 9],
        vec![0.0; 9],
        sampling("graph_posterior_interference"),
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

/// The pinned contrast on the pinned design.
fn assert_interference_point(result: &StudyResult, bayesian: bool, label: &str) {
    assert_eq!(result.support_status(), Some(CellStatus::Supported), "{label}");
    let effect = result.estimate().as_effect().unwrap();
    if bayesian {
        let pin = gaussian_pin();
        assert!((effect.ate - pin.contrast).abs() < pin.tolerance, "{label}: {}", effect.ate);
        assert_eq!(
            result.logical_plan.estimator.as_deref(),
            Some("interference.bayesian_gaussian"),
            "{label}"
        );
        assert!(result.posterior.is_some(), "{label}");
    } else {
        let pin = bernoulli_pin();
        let estimated = result.interference().expect("design-based contrast");
        assert!((estimated.contrast.horvitz_thompson - pin.horvitz_thompson).abs() < pin.atol);
        assert!((estimated.contrast.hajek - pin.hajek).abs() < pin.atol, "{label}");
        assert!((estimated.contrast.conservative_variance - pin.variance).abs() < 1e-9);
        assert!((effect.ate - pin.horvitz_thompson).abs() < pin.atol, "{label}");
        assert_eq!(
            result.logical_plan.estimator.as_deref(),
            Some("interference.ht_hajek"),
            "{label}"
        );
    }
}

/// A posterior over other variables than the unit table's is refused, not silently read.
#[test]
fn interference_posterior_over_other_variables_than_the_unit_table_is_refused() {
    on_large_stack(|| {
        let pin = bernoulli_pin();
        let wide = GraphPosterior::new(
            3,
            vec![1.0],
            vec![0],
            vec![0.0; 9],
            vec![0.0; 9],
            sampling("graph_posterior_interference_wide"),
        )
        .unwrap();
        let error = Study::tabular(pin.data.clone())
            .graph_posterior(wide)
            .query(CausalQuery::Interference(bernoulli_query()))
            .interference(pin.spec.clone())
            .refute(RefuteSuite::None)
            .build()
            .and_then(|study| study.run(&ExecutionContext::for_tests(8_411)))
            .err()
            .expect("the run must be refused");
        assert_eq!(error.reason_code(), Some("route_not_supported"), "{error}");
        assert_eq!(
            error.detail(),
            Some(antecedent_core::reason_details::interference_posterior::UNIT_SCHEMA_MISMATCH),
            "{error}"
        );
    });
}

/// Every interference structure the cells name executes from its retained operation once the
/// builder is gone, and returns the enumerated contrast on the data it is handed.
#[test]
fn interference_cells_execute_from_the_retained_operation_after_builder_drop() {
    on_large_stack(|| {
        let ctx = ExecutionContext::for_tests(8_412);
        let (bernoulli, gaussian) = (bernoulli_pin(), gaussian_pin());
        for bayesian in [false, true] {
            let mut cases: Vec<(String, Study, TabularData)> = Vec::new();
            let (data, spec) = if bayesian {
                (&gaussian.data, &gaussian.spec)
            } else {
                (&bernoulli.data, &bernoulli.spec)
            };
            for class in ["dag", "admg", "temporal_admg", "cpdag", "pag"] {
                for supplied in [Supplied::Explicit, Supplied::Accepted] {
                    cases.push((
                        format!("{class} {supplied:?}"),
                        interference_study(
                            class,
                            supplied,
                            (data, spec),
                            bayesian,
                            RefuteSuite::Cheap,
                        ),
                        data.clone(),
                    ));
                }
            }
            let outcomes = if bayesian { &gaussian.outcomes } else { &bernoulli.outcomes };
            for kind in [
                GraphPosteriorAtomKind::Dag,
                GraphPosteriorAtomKind::Admg,
                GraphPosteriorAtomKind::TemporalAdmg,
                GraphPosteriorAtomKind::Cpdag,
                GraphPosteriorAtomKind::Pag,
            ] {
                let table = with_covariates(outcomes);
                cases.push((
                    format!("{kind:?} posterior"),
                    Study::tabular(table.clone())
                        .graph_posterior(exposure_posterior(kind, [0.4, 0.3, 0.1, 0.2]))
                        .query(CausalQuery::Interference(bernoulli_query()))
                        .interference(spec.clone())
                        .inference(interference_inference(bayesian))
                        .refute(RefuteSuite::Cheap)
                        .build()
                        .unwrap(),
                    table,
                ));
            }
            for (label, builder, table) in cases {
                let prepared =
                    builder.prepare(&ctx).unwrap_or_else(|e| panic!("{label}: prepare {e}"));
                drop(builder);
                assert!(
                    matches!(
                        prepared.retained_operation(),
                        RetainedOperation::Interference(_) | RetainedOperation::EstimatorRoute
                    ),
                    "{label}: the retained operation is the interference plan"
                );
                assert!(prepared.plan().lowered().is_some(), "{label}: a lowered program");
                let result = prepared
                    .estimate(&table, &ctx)
                    .unwrap_or_else(|e| panic!("{label}: estimate {e}"));
                assert_interference_point(&result, bayesian, &label);
                assert!(
                    !ids(&result).is_empty(),
                    "{label}: the cheap suite ran on the retained plan"
                );
            }
        }
    });
}
