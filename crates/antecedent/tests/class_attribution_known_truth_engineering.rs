//! Engineering tests of the surface `class_attribution_known_truth.rs` covers. `class_attribution_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::RetainedOperation;
use antecedent::{
    AcceptedGraph, BayesianConfig, CausalError, CellStatus, InferenceMode, IntoGraphInput,
    RefuteSuite, Study, StudyResult,
};
use antecedent_core::{
    AnomalyAttributionQuery, AnomalyReference, CausalQuery, ChangeAttributionQuery, ComponentId,
    ExecutionContext, IdentificationStatus, IntervalMethod, Lag, OrderedFloatBits,
    PopulationSelector, VariableId,
};
use antecedent_data::{TabularData, TimeSeriesData};
use antecedent_discovery::{
    GraphPosterior, GraphPosteriorAtomKind, LagMask, SamplingSummary, adjacency_mask_from_cpdag,
    set_edge, with_lagged_edge,
};
use antecedent_graph::{
    Admg, Cpdag, DenseNodeId, Endpoint, MarkedEdge, MiddleMark, Pag, TemporalAdmg, TemporalCpdag,
    TemporalPag,
};
use antecedent_prob::InferenceDiagnostics;
use serde_json::Value;

fn on_large_stack(body: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(64 * 1024 * 1024)
        .spawn(body)
        .expect("spawn evidence thread")
        .join()
        .expect("evidence body panicked");
}

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/class_attribution_truth/expected.json"
    ))
    .expect("class_attribution_truth fixture parses")
}

fn variable(index: u32) -> VariableId {
    VariableId::from_raw(index)
}

fn component(index: u64) -> ComponentId {
    ComponentId::from_variable(variable(u32::try_from(index).unwrap()))
}

fn floats(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

fn close(got: f64, want: f64, tolerance: f64, label: &str) {
    assert!((got - want).abs() <= tolerance, "{label}: {got} vs {want} (tolerance {tolerance})");
}

/// One fixture case.
struct Case<'a> {
    name: &'a str,
    value: &'a Value,
}

impl<'a> Case<'a> {
    fn of(document: &'a Value, name: &'a str) -> Self {
        Self { name, value: &document["cases"][name] }
    }

    fn is_series(&self) -> bool {
        self.value["series"].as_bool().unwrap_or(false)
    }

    fn is_anomaly(&self) -> bool {
        self.value["kind"] == "anomaly"
    }

    fn columns(&self) -> Vec<(String, Vec<f64>)> {
        self.value["column_order"]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| {
                let name = name.as_str().unwrap();
                (name.to_owned(), floats(&self.value["columns"][name]))
            })
            .collect()
    }

    fn target_index(&self) -> u32 {
        let target = self.value["target"].as_str().unwrap();
        let position =
            self.value["column_order"].as_array().unwrap().iter().position(|c| c == target);
        u32::try_from(position.expect("the target is a column")).unwrap()
    }

    fn query(&self) -> CausalQuery {
        let target = variable(self.target_index());
        if self.is_anomaly() {
            let reference = &self.value["reference"];
            let query = AnomalyAttributionQuery::new([target], 1000);
            return CausalQuery::AnomalyAttribution(if reference["kind"] == "fixed" {
                query.with_reference(AnomalyReference::Fixed {
                    center: OrderedFloatBits::from_f64(reference["center"].as_f64().unwrap()),
                    scale: OrderedFloatBits::from_f64(reference["scale"].as_f64().unwrap()),
                })
            } else {
                query
            });
        }
        let range = |index: usize| {
            let bounds = &self.value["populations"][index];
            PopulationSelector::TimeRange {
                start: usize::try_from(bounds[0].as_u64().unwrap()).unwrap(),
                end: usize::try_from(bounds[1].as_u64().unwrap()).unwrap(),
            }
        };
        CausalQuery::ChangeAttribution(ChangeAttributionQuery::new(target, range(0), range(1)))
    }

    fn rows(&self) -> usize {
        self.value["columns"][self.value["column_order"][0].as_str().unwrap()]
            .as_array()
            .unwrap()
            .len()
    }

    fn derived(&self) -> &Value {
        &self.value["derived"]
    }

    fn merged(&self) -> &Value {
        &self.value["derived"]["merged"]
    }

    fn members(&self) -> &Vec<Value> {
        self.value["members"].as_array().unwrap()
    }

    fn hedged(&self) -> usize {
        self.members().iter().filter(|m| m["status"] == "hedged").count()
    }

    fn component_id(&self, name: &Value) -> u64 {
        self.value["component_ids"][name.as_str().unwrap()].as_u64().unwrap()
    }
}

/// The data the case's study reads.
enum Data {
    Table(TabularData),
    Series(TimeSeriesData),
}

fn data_of(case: &Case<'_>) -> Data {
    let columns = case.columns();
    let named: Vec<(&str, &[f64])> =
        columns.iter().map(|(name, values)| (name.as_str(), values.as_slice())).collect();
    if case.is_series() {
        Data::Series(TimeSeriesData::from_f64_columns(named, 1).unwrap())
    } else {
        Data::Table(TabularData::from_f64_columns(named).unwrap())
    }
}

fn node(index: u64) -> DenseNodeId {
    DenseNodeId::from_raw(u32::try_from(index).unwrap())
}

fn endpoint(mark: &Value) -> Endpoint {
    match mark.as_str().unwrap() {
        "tail" => Endpoint::Tail,
        "arrow" => Endpoint::Arrow,
        "circle" => Endpoint::Circle,
        other => panic!("unknown mark {other}"),
    }
}

fn marked(edge: &Value) -> MarkedEdge {
    MarkedEdge {
        a: node(edge[0].as_u64().unwrap()),
        b: node(edge[1].as_u64().unwrap()),
        at_a: endpoint(&edge[2]),
        at_b: endpoint(&edge[3]),
        middle: MiddleMark::Empty,
    }
}

fn lag(value: &Value) -> Lag {
    match value.as_u64().unwrap() {
        0 => Lag::CONTEMPORANEOUS,
        lag => Lag::from_raw(u32::try_from(lag).unwrap()),
    }
}

/// The case's structure, in the class that carries it.
enum Structure {
    Cpdag(Cpdag),
    Pag(Pag),
    Admg(Admg),
    TemporalCpdag(TemporalCpdag),
    TemporalAdmg(TemporalAdmg),
    TemporalPag(TemporalPag),
}

fn pairs<'a>(graph: &'a Value, key: &str) -> impl Iterator<Item = (u64, u64)> + 'a {
    graph[key]
        .as_array()
        .into_iter()
        .flatten()
        .map(|edge| (edge[0].as_u64().unwrap(), edge[1].as_u64().unwrap()))
}

#[allow(clippy::too_many_lines, reason = "the fixture covers each native graph representation")]
fn structure_of(case: &Case<'_>) -> Structure {
    let graph = &case.value["graph"];
    let count = || u32::try_from(graph["nodes"].as_u64().unwrap()).unwrap();
    match graph["class"].as_str().unwrap() {
        "cpdag" => {
            let mut g = Cpdag::with_variables(count());
            for (a, b) in pairs(graph, "directed") {
                g.insert_directed(node(a), node(b)).unwrap();
            }
            for (a, b) in pairs(graph, "undirected") {
                g.insert_undirected(node(a), node(b)).unwrap();
            }
            Structure::Cpdag(g)
        }
        "pag" => {
            let mut g = Pag::with_variables(count());
            for edge in graph["marked"].as_array().unwrap() {
                g.insert_marked(marked(edge)).unwrap();
            }
            Structure::Pag(g)
        }
        "admg" => {
            let mut g = Admg::with_variables(count());
            for (a, b) in pairs(graph, "directed") {
                g.insert_directed(node(a), node(b)).unwrap();
            }
            for (a, b) in pairs(graph, "bidirected") {
                g.insert_bidirected(node(a), node(b)).unwrap();
            }
            Structure::Admg(g)
        }
        "temporal_cpdag" => {
            let mut g = TemporalCpdag::empty();
            let ids: Vec<_> = graph["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| {
                    g.add_lagged(
                        variable(u32::try_from(n[0].as_u64().unwrap()).unwrap()),
                        lag(&n[1]),
                    )
                    .unwrap()
                })
                .collect();
            for (a, b) in pairs(graph, "directed") {
                g.insert_directed(
                    ids[usize::try_from(a).unwrap()],
                    ids[usize::try_from(b).unwrap()],
                )
                .unwrap();
            }
            for (a, b) in pairs(graph, "undirected") {
                g.insert_undirected(
                    ids[usize::try_from(a).unwrap()],
                    ids[usize::try_from(b).unwrap()],
                )
                .unwrap();
            }
            Structure::TemporalCpdag(g)
        }
        "temporal_admg" => {
            let mut g = TemporalAdmg::empty();
            let ids: Vec<_> = graph["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| {
                    g.add_lagged(
                        variable(u32::try_from(n[0].as_u64().unwrap()).unwrap()),
                        lag(&n[1]),
                    )
                    .unwrap()
                })
                .collect();
            for (a, b) in pairs(graph, "directed") {
                g.insert_directed(
                    ids[usize::try_from(a).unwrap()],
                    ids[usize::try_from(b).unwrap()],
                )
                .unwrap();
            }
            for (a, b) in pairs(graph, "bidirected") {
                g.insert_bidirected(
                    ids[usize::try_from(a).unwrap()],
                    ids[usize::try_from(b).unwrap()],
                )
                .unwrap();
            }
            Structure::TemporalAdmg(g)
        }
        "temporal_pag" => {
            let mut g = TemporalPag::empty();
            let ids: Vec<_> = graph["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| {
                    g.add_lagged(
                        variable(u32::try_from(n[0].as_u64().unwrap()).unwrap()),
                        lag(&n[1]),
                    )
                    .unwrap()
                })
                .collect();
            for edge in graph["marked"].as_array().unwrap() {
                let mut edge = marked(edge);
                edge.a = ids[edge.a.as_usize()];
                edge.b = ids[edge.b.as_usize()];
                g.insert_marked(edge).unwrap();
            }
            Structure::TemporalPag(g)
        }
        other => panic!("unknown structure class {other}"),
    }
}

fn assemble(
    data: Data,
    graph: impl IntoGraphInput,
    query: CausalQuery,
    inference: &InferenceMode,
    suite: RefuteSuite,
) -> Result<Study, CausalError> {
    let builder = match data {
        Data::Table(table) => Study::tabular(table).graph(graph),
        Data::Series(series) => Study::series(series).graph(graph),
    };
    builder.query(query).inference(inference.clone()).refute(suite).build()
}

/// The study of `case` under a supplied (`accepted = false`) or accepted structure.
fn study_of(
    case: &Case<'_>,
    accepted: bool,
    inference: &InferenceMode,
    suite: RefuteSuite,
) -> Study {
    try_study_of(case, accepted, inference, suite).unwrap()
}

/// As [`study_of`], keeping the refusal of a build.
fn try_study_of(
    case: &Case<'_>,
    accepted: bool,
    inference: &InferenceMode,
    suite: RefuteSuite,
) -> Result<Study, CausalError> {
    let (data, query) = (data_of(case), case.query());
    if !case.value["posterior"].is_null() {
        let builder = match data {
            Data::Table(table) => Study::tabular(table).graph_posterior(posterior_of(case)),
            Data::Series(series) => Study::series(series).graph_posterior(posterior_of(case)),
        };
        return builder.query(query).inference(inference.clone()).refute(suite).build();
    }
    macro_rules! with {
        ($graph:expr) => {
            if accepted {
                assemble(data, AcceptedGraph::from($graph), query, inference, suite)
            } else {
                assemble(data, $graph, query, inference, suite)
            }
        };
    }
    match structure_of(case) {
        Structure::Cpdag(g) => with!(g),
        Structure::Pag(g) => with!(g),
        Structure::Admg(g) => with!(g),
        Structure::TemporalCpdag(g) => with!(g),
        Structure::TemporalAdmg(g) => with!(g),
        Structure::TemporalPag(g) => with!(g),
    }
}

/// The graph posterior of a case: its atoms with their probabilities, and a mask that is no
/// structure of the posterior's kind as the last atom where the case declares outside mass.
#[allow(
    clippy::too_many_lines,
    reason = "the scientific fixture keeps its complete reference procedure together"
)]
fn posterior_of(case: &Case<'_>) -> GraphPosterior {
    let spec = &case.value["posterior"];
    let n = u32::try_from(case.columns().len()).unwrap() as usize;
    let weights = floats(&spec["weights"]);
    let (kind, masks): (GraphPosteriorAtomKind, Vec<u64>) = match spec["kind"].as_str().unwrap() {
        kind @ ("dag" | "admg") => {
            let masks = spec["edges"]
                .as_array()
                .unwrap()
                .iter()
                .map(|edges| {
                    edges.as_array().unwrap().iter().fold(0_u64, |mask, edge| {
                        set_edge(
                            mask,
                            n,
                            usize::try_from(edge[0].as_u64().unwrap()).unwrap(),
                            usize::try_from(edge[1].as_u64().unwrap()).unwrap(),
                            true,
                        )
                    })
                })
                .collect();
            (
                if kind == "dag" {
                    GraphPosteriorAtomKind::Dag
                } else {
                    GraphPosteriorAtomKind::Admg
                },
                masks,
            )
        }
        "cpdag" => {
            let masks = spec["atoms"]
                .as_array()
                .unwrap()
                .iter()
                .map(|atom| {
                    let mut cpdag = Cpdag::with_variables(u32::try_from(n).unwrap());
                    for (a, b) in pairs(atom, "directed") {
                        cpdag.insert_directed(node(a), node(b)).unwrap();
                    }
                    for (a, b) in pairs(atom, "undirected") {
                        cpdag.insert_undirected(node(a), node(b)).unwrap();
                    }
                    adjacency_mask_from_cpdag(&cpdag).unwrap()
                })
                .collect();
            (GraphPosteriorAtomKind::Cpdag, masks)
        }
        "pag" => {
            let edges = |atom: &Value, key: &str| {
                pairs(atom, key).fold(0_u64, |mask, (a, b)| {
                    set_edge(
                        mask,
                        n,
                        usize::try_from(a).unwrap(),
                        usize::try_from(b).unwrap(),
                        true,
                    )
                })
            };
            let atoms = spec["atoms"].as_array().unwrap();
            let adjacency: Vec<u64> = atoms.iter().map(|atom| edges(atom, "edges")).collect();
            let circles: Vec<u64> = atoms.iter().map(|atom| edges(atom, "circles")).collect();
            return finish_posterior(
                case,
                n,
                weights,
                adjacency,
                GraphPosteriorAtomKind::Pag,
                None,
                Some(circles),
            );
        }
        "temporal_pag" => {
            let atoms = spec["atoms"].as_array().unwrap();
            let edges = |atom: &Value, key: &str| {
                pairs(atom, key).fold(0_u64, |mask, (a, b)| {
                    set_edge(
                        mask,
                        n,
                        usize::try_from(a).unwrap(),
                        usize::try_from(b).unwrap(),
                        true,
                    )
                })
            };
            let lag_edges: Vec<u64> = atoms
                .iter()
                .map(|atom| {
                    pairs(atom, "lag_edges").fold(0_u64, |mask, (a, b)| {
                        mask | (1_u64
                            << (usize::try_from(a).unwrap() * n + usize::try_from(b).unwrap()))
                    })
                })
                .collect();
            let adjacency: Vec<u64> = atoms.iter().map(|atom| edges(atom, "edges")).collect();
            let circles: Vec<u64> = atoms.iter().map(|atom| edges(atom, "circles")).collect();
            return finish_posterior(
                case,
                n,
                weights,
                adjacency,
                GraphPosteriorAtomKind::Pag,
                Some(lag_edges),
                Some(circles),
            );
        }
        kind @ ("temporal_dag" | "temporal_cpdag") => {
            let atoms = spec["atoms"].as_array().unwrap();
            let lag_edges: Vec<u64> = atoms
                .iter()
                .map(|atom| {
                    pairs(atom, "lag_edges").fold(0_u64, |mask, (a, b)| {
                        mask | (1_u64
                            << (usize::try_from(a).unwrap() * n + usize::try_from(b).unwrap()))
                    })
                })
                .collect();
            let adjacency: Vec<u64> = atoms
                .iter()
                .map(|atom| {
                    let mut cpdag = Cpdag::with_variables(u32::try_from(n).unwrap());
                    for (a, b) in pairs(atom, "directed") {
                        cpdag.insert_directed(node(a), node(b)).unwrap();
                    }
                    for (a, b) in pairs(atom, "undirected") {
                        cpdag.insert_undirected(node(a), node(b)).unwrap();
                    }
                    adjacency_mask_from_cpdag(&cpdag).unwrap()
                })
                .collect();
            let atom_kind = if kind == "temporal_dag" {
                GraphPosteriorAtomKind::Dag
            } else {
                GraphPosteriorAtomKind::Cpdag
            };
            return finish_posterior(case, n, weights, adjacency, atom_kind, Some(lag_edges), None);
        }
        "temporal_admg" => {
            let atoms = spec["atoms"].as_array().unwrap();
            let lagged = |atom: &Value, key: &str| -> LagMask {
                pairs(atom, key).fold(LagMask::EMPTY, |mask, (a, b)| {
                    with_lagged_edge(
                        mask,
                        n,
                        1,
                        usize::try_from(a).unwrap(),
                        usize::try_from(b).unwrap(),
                        true,
                    )
                    .unwrap()
                })
            };
            let adjacency: Vec<u64> = atoms
                .iter()
                .map(|atom| {
                    pairs(atom, "directed").fold(0_u64, |mask, (a, b)| {
                        set_edge(
                            mask,
                            n,
                            usize::try_from(a).unwrap(),
                            usize::try_from(b).unwrap(),
                            true,
                        )
                    })
                })
                .collect();
            let lag_edges: Vec<LagMask> =
                atoms.iter().map(|atom| lagged(atom, "lag_edges")).collect();
            let latent: Vec<LagMask> =
                atoms.iter().map(|atom| lagged(atom, "lag_latent")).collect();
            let sampling = SamplingSummary {
                ess: 1.0,
                diagnostics: InferenceDiagnostics::analytic("class_attribution_known_truth"),
                rejected_invalid: 0,
            };
            return GraphPosterior::new(
                n,
                weights,
                adjacency,
                vec![0.0; n * n],
                vec![0.0; n * n],
                sampling,
            )
            .unwrap()
            .with_atom_kind(GraphPosteriorAtomKind::TemporalAdmg)
            .with_lagged_marginals(1, vec![0.0; n * n])
            .unwrap()
            .with_lag_masks(lag_edges)
            .unwrap()
            .with_lag_bidirected_masks(latent)
            .unwrap();
        }
        other => panic!("unknown posterior kind {other}"),
    };
    finish_posterior(case, n, weights, masks, kind, None, None)
}

fn finish_posterior(
    case: &Case<'_>,
    n: usize,
    weights: Vec<f64>,
    adjacency: Vec<u64>,
    kind: GraphPosteriorAtomKind,
    lag_edges: Option<Vec<u64>>,
    circles: Option<Vec<u64>>,
) -> GraphPosterior {
    let _ = case;
    let sampling = SamplingSummary {
        ess: 1.0,
        diagnostics: InferenceDiagnostics::analytic("class_attribution_known_truth"),
        rejected_invalid: 0,
    };
    let mut posterior =
        GraphPosterior::new(n, weights, adjacency, vec![0.0; n * n], vec![0.0; n * n], sampling)
            .unwrap()
            .with_atom_kind(kind);
    if let Some(circles) = circles {
        posterior = posterior.with_mark_masks(circles).unwrap();
    }
    if let Some(lag_edges) = lag_edges {
        posterior = posterior
            .with_lagged_marginals(1, vec![0.0; n * n])
            .unwrap()
            .with_lag_masks(lag_edges)
            .unwrap();
    }
    posterior
}

fn frequentist() -> InferenceMode {
    InferenceMode::Frequentist
}

fn bayesian(draws: usize) -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws))
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(13)
}

/// The numbers of a payload against the derivation.
fn verify_payload(case: &Case<'_>, result: &StudyResult) {
    if case.is_anomaly() {
        verify_anomaly(case, result);
    } else {
        verify_change(case, result);
    }
    verify_mixture(case, result);
}

fn verify_anomaly(case: &Case<'_>, result: &StudyResult) {
    let merged = case.merged();
    let scores = &result.anomaly().expect("anomaly scores")[0];
    let history = if case.is_series() {
        case.value["lags"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|lag| usize::try_from(lag[1].as_u64().unwrap()).unwrap())
            .max()
            .unwrap_or(0)
    } else {
        0
    };
    let source_rows: Vec<_> = (history..case.rows()).collect();
    assert_eq!(
        scores.rows.as_ref(),
        source_rows.as_slice(),
        "{}: complete-window source rows",
        case.name
    );
    let rows = source_rows.len();
    let first = case.derived()["members"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| !m.is_null())
        .expect("an identified member");
    let want_scores = floats(&first["scores"]);
    let want_components: Vec<ComponentId> = merged["components"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| component(case.component_id(c)))
        .collect();
    let mut held: Vec<ComponentId> = scores.noise_components.to_vec();
    held.sort();
    let mut wanted = want_components.clone();
    wanted.sort();
    assert_eq!(held, wanted, "{}: the union of the members' players", case.name);
    let width = scores.noise_components.len();
    let baselines = floats(&merged["baseline"]);
    for row in 0..rows {
        close(scores.scores[row], want_scores[row], 1e-9, &format!("{} score {row}", case.name));
        close(scores.baseline_scores[row], baselines[row], 1e-9, "baseline");
        let mut total = 0.0;
        for (column, id) in scores.noise_components.iter().enumerate() {
            let position = want_components.iter().position(|c| c == id).unwrap();
            let want = merged["contributions"][row][position].as_f64().unwrap();
            let got = scores.noise_contributions[row * width + column];
            close(got, want, 1e-9, &format!("{} row {row} component {id:?}", case.name));
            total += got;
        }
        close(total, scores.scores[row] - scores.baseline_scores[row], 1e-9, "efficiency");
    }
}

fn verify_change(case: &Case<'_>, result: &StudyResult) {
    let merged = case.merged();
    let change = result.change_attribution().expect("change attribution");
    close(
        change.total_change,
        merged["total"].as_f64().unwrap(),
        merged["total_tolerance"].as_f64().unwrap(),
        &format!("{} total", case.name),
    );
    if let Some(observed) = change.observed_change {
        close(observed, merged["observed"].as_f64().unwrap(), 1e-9, "observed change");
    }
    let components: Vec<ComponentId> = merged["components"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| component(case.component_id(c)))
        .collect();
    let mut held: Vec<ComponentId> = change.contributions.iter().map(|c| c.component).collect();
    held.sort();
    let mut wanted = components.clone();
    wanted.sort();
    assert_eq!(held, wanted, "{}: the union of the members' players", case.name);
    for (position, id) in components.iter().enumerate() {
        let got = change.contributions.iter().find(|c| c.component == *id).unwrap().contribution;
        close(
            got,
            merged["contributions"][position].as_f64().unwrap(),
            merged["tolerance"][position].as_f64().unwrap(),
            &format!("{} component {id:?}", case.name),
        );
    }
    close(change.contribution_sum(), change.total_change, 1e-6, "efficiency");
    // The graph sensitivity is the standard deviation of the identified members' contributions.
    let member_values = merged["member_contributions"].as_array().unwrap();
    if let Some(spread) = change.graph_sensitivity.as_ref() {
        assert_eq!(spread.len(), change.contributions.len());
        for (column, contribution) in change.contributions.iter().enumerate() {
            let position = components.iter().position(|c| *c == contribution.component).unwrap();
            let values: Vec<f64> =
                member_values.iter().map(|m| m[position].as_f64().unwrap()).collect();
            let weights: Vec<f64> = case
                .members()
                .iter()
                .filter(|m| m["status"] == "identified")
                .map(|m| m["weight"].as_f64().unwrap())
                .collect();
            let total: f64 = weights.iter().sum();
            let mean = values.iter().zip(&weights).map(|(v, w)| v * w / total).sum::<f64>();
            let sd = values
                .iter()
                .zip(&weights)
                .map(|(v, w)| w / total * (v - mean).powi(2))
                .sum::<f64>()
                .sqrt();
            close(
                spread[column],
                sd,
                2.0 * merged["tolerance"][position].as_f64().unwrap(),
                &format!("{} graph sensitivity", case.name),
            );
        }
    } else {
        assert_eq!(member_values.len(), 1, "{}: members that differ state their spread", case.name);
    }
}

/// The completion envelope, the identified set and the masses of a class.
#[allow(
    clippy::too_many_lines,
    reason = "the scientific fixture keeps its complete reference procedure together"
)]
fn verify_mixture(case: &Case<'_>, result: &StudyResult) {
    let merged = case.merged();
    let members = case.members();
    let Some(mixture) = result.structural_response.as_ref() else {
        assert_eq!(
            members.len(),
            1,
            "{}: a class of several members publishes its mixture",
            case.name
        );
        return;
    };
    let outside = usize::from(case.value["outside_weight"].as_f64().unwrap_or(0.0) > 0.0);
    assert_eq!(mixture.atoms.len(), members.len() + outside, "{}: one atom per member", case.name);
    close(
        mixture.identified_mass,
        merged["identified_mass"].as_f64().unwrap(),
        1e-12,
        "identified mass",
    );
    close(
        mixture.unidentified_mass,
        merged["unidentified_mass"].as_f64().unwrap(),
        1e-12,
        "unidentified mass",
    );
    close(
        mixture.unevaluable_mass,
        merged["unevaluable_mass"].as_f64().unwrap(),
        1e-12,
        "unevaluable mass",
    );
    let failed = case.members().iter().filter(|m| m["status"] == "failed").count();
    assert_eq!(
        mixture.atoms.iter().filter(|a| a.status == IdentificationStatus::NotIdentified).count(),
        case.hedged() + outside,
        "{}: the hedged members are the unidentified atoms",
        case.name
    );
    let want_status = if case.hedged() + outside + failed == 0 {
        IdentificationStatus::IdentifiedUnderParametricRestrictions
    } else if case.value["posterior"].is_null() {
        IdentificationStatus::PartiallyIdentified
    } else {
        IdentificationStatus::GraphDependent
    };
    assert_eq!(result.identification.status, want_status, "{}", case.name);
    let set = mixture.identified_set.as_ref().expect("the identified set");
    let tolerance = |position: usize| {
        if case.is_anomaly() {
            1e-9
        } else {
            let slack = merged["tolerance"][position].as_f64().unwrap();
            2.0 * slack
        }
    };
    for (position, name) in merged["components"].as_array().unwrap().iter().enumerate() {
        let id = f64::from(u32::try_from(case.component_id(name)).unwrap());
        let column = set
            .grid
            .iter()
            .position(|g| (*g - id).abs() < 1e-12)
            .unwrap_or_else(|| panic!("{}: no identified set for {name}", case.name));
        close(
            set.lower[column],
            merged["lower"][position].as_f64().unwrap(),
            tolerance(position),
            "lower",
        );
        close(
            set.upper[column],
            merged["upper"][position].as_f64().unwrap(),
            tolerance(position),
            "upper",
        );
    }
    let envelope = result
        .diagnostics
        .iter()
        .find(|d| d.code.as_ref() == "attribution.class.envelope")
        .expect("the completion envelope diagnostic");
    let field = |key: &str| -> f64 {
        envelope
            .fields
            .iter()
            .find(|(name, _)| name.as_ref() == key)
            .unwrap_or_else(|| panic!("envelope field {key}"))
            .1
            .parse()
            .unwrap()
    };
    close(
        field("identified_mass"),
        merged["identified_mass"].as_f64().unwrap(),
        1e-12,
        "envelope mass",
    );
    close(
        field("unidentified_mass"),
        merged["unidentified_mass"].as_f64().unwrap(),
        1e-12,
        "envelope mass",
    );
    assert!(
        result.diagnostics.iter().any(|d| d.code.as_ref() == "attribution.class.identified_set"),
        "{}: the identified set is stated",
        case.name
    );
}

fn assert_supported(status: Option<CellStatus>, name: &str) {
    assert_eq!(status, Some(CellStatus::Supported), "{name}");
}

const ANOMALY_CASES: [&str; 9] = [
    "cpdag_pair_anomaly",
    "cpdag_chain_anomaly",
    "cpdag_agreeing_anomaly",
    "pag_circle_arrow_anomaly",
    "pag_circle_circle_anomaly",
    "admg_collider_anomaly",
    "temporal_cpdag_anomaly",
    "temporal_admg_anomaly",
    "temporal_pag_anomaly",
];

const POSTERIOR_CASES: [&str; 18] = [
    "posterior_dag_anomaly",
    "posterior_admg_anomaly",
    "posterior_cpdag_anomaly",
    "posterior_dag_change",
    "posterior_admg_change",
    "posterior_cpdag_change",
    "posterior_dag_unevaluable_anomaly",
    "posterior_dag_unevaluable_change",
    "posterior_pag_anomaly",
    "posterior_pag_change",
    "posterior_temporal_dag_anomaly",
    "posterior_temporal_dag_change",
    "posterior_temporal_cpdag_anomaly",
    "posterior_temporal_cpdag_change",
    "posterior_temporal_pag_anomaly",
    "posterior_temporal_pag_change",
    "posterior_temporal_admg_anomaly",
    "posterior_temporal_admg_change",
];

const CHANGE_CASES: [&str; 7] = [
    "cpdag_pair_change",
    "cpdag_agreeing_change",
    "pag_circle_arrow_change",
    "admg_collider_change",
    "temporal_cpdag_change",
    "temporal_pag_change",
    "temporal_admg_change",
];

/// Run the retained plan with the builder gone.
fn retained_run(case: &Case<'_>, accepted: bool, inference: &InferenceMode) -> StudyResult {
    let builder = study_of(case, accepted, inference, RefuteSuite::None);
    let prepared = builder.prepare(&ctx()).unwrap();
    assert!(
        matches!(prepared.retained_operation(), RetainedOperation::ClassAttribution),
        "{}: a sealed class attribution",
        case.name
    );
    drop(builder);
    match data_of(case) {
        Data::Table(table) => prepared.estimate(&table, &ctx()).unwrap(),
        Data::Series(series) => prepared.estimate_series(&series, &ctx()).unwrap(),
    }
}

#[test]
fn class_attribution_executes_from_retained_plan_after_builder_is_dropped() {
    on_large_stack(|| {
        let document = fixture();
        for name in ANOMALY_CASES.iter().chain(CHANGE_CASES.iter()) {
            let case = Case::of(&document, name);
            for accepted in [false, true] {
                let result = retained_run(&case, accepted, &frequentist());
                assert_supported(result.support_status(), name);
                verify_payload(&case, &result);
            }
            let result = retained_run(&case, false, &bayesian(24));
            assert_supported(result.support_status(), name);
            verify_payload(&case, &result);
            // A frequentist class attribution is a point value: it reports no interval.
            let point = retained_run(&case, false, &frequentist());
            assert_eq!(
                point.interval().as_ref().map(|binding| binding.method),
                Some(IntervalMethod::None),
                "{name}"
            );
        }
    });
}

/// A graph posterior run from the retained plan with the builder gone.
fn retained_posterior_run(case: &Case<'_>, inference: &InferenceMode) -> StudyResult {
    let builder = study_of(case, false, inference, RefuteSuite::None);
    let prepared = builder.prepare(&ctx()).unwrap();
    // The plan carries the lowered program of the posterior attribution.
    let program = prepared.plan().lowered_program_identity();
    drop(builder);
    let result = match data_of(case) {
        Data::Table(table) => prepared.estimate(&table, &ctx()).unwrap(),
        Data::Series(series) => prepared.estimate_series(&series, &ctx()).unwrap(),
    };
    assert_eq!(result.lowered_program_identity(), program, "{}", case.name);
    result
}

#[test]
fn class_graph_posterior_attribution_executes_from_retained_plan_after_builder_is_dropped() {
    on_large_stack(|| {
        let document = fixture();
        for name in POSTERIOR_CASES {
            let case = Case::of(&document, name);
            let result = retained_posterior_run(&case, &frequentist());
            assert_supported(result.support_status(), name);
            verify_payload(&case, &result);
            let result = retained_posterior_run(&case, &bayesian(24));
            assert_supported(result.support_status(), name);
            verify_payload(&case, &result);
        }
    });
}

#[test]
fn a_hedged_class_attribution_is_refused_with_the_witness_and_the_masses_are_stated() {
    on_large_stack(|| {
        let document = fixture();
        // A latent common cause of a mechanism and its parent: no regression identifies it.
        let data = Case::of(&document, "cpdag_pair_anomaly");
        let columns = data.columns();
        let named: Vec<(&str, &[f64])> =
            columns.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect();
        let table = TabularData::from_f64_columns(named).unwrap();
        let mut hedge = Admg::with_variables(2);
        hedge.insert_directed(node(0), node(1)).unwrap();
        hedge.insert_bidirected(node(0), node(1)).unwrap();
        let queries = [
            data.query(),
            CausalQuery::ChangeAttribution(ChangeAttributionQuery::new(
                variable(1),
                PopulationSelector::TimeRange { start: 0, end: 20 },
                PopulationSelector::TimeRange { start: 20, end: 40 },
            )),
        ];
        for query in queries {
            let study = Study::tabular(table.clone())
                .graph(hedge.clone())
                .query(query)
                .refute(RefuteSuite::None)
                .build()
                .unwrap();
            assert_supported(study.support_status(), "hedge");
            let error = study.run(&ctx()).unwrap_err();
            assert!(matches!(error, CausalError::NotIdentified { .. }), "{error}");
            assert!(error.is_identification_refusal(), "{error}");
            assert_eq!(error.reason_code(), Some("effect_not_identified"), "{error}");
        }
        // A PAG whose only completion is the invisible directed edge x -> y (read as possibly
        // confounded) has no identified member: the class is refused, not published empty.
        let mut pag = Pag::with_variables(2);
        pag.insert_marked(MarkedEdge {
            a: node(0),
            b: node(1),
            at_a: Endpoint::Tail,
            at_b: Endpoint::Arrow,
            middle: MiddleMark::Empty,
        })
        .unwrap();
        let study = Study::tabular(table)
            .graph(pag)
            .query(data.query())
            .refute(RefuteSuite::None)
            .build()
            .unwrap();
        let error = study.run(&ctx()).unwrap_err();
        assert!(matches!(error, CausalError::NotIdentified { .. }), "{error}");
        assert!(error.is_identification_refusal(), "{error}");
        assert_eq!(error.reason_code(), Some("effect_not_identified"), "{error}");
        // The temporal analogue: a lagged cause and its effect sharing a latent cause.
        let series = Case::of(&document, "temporal_cpdag_anomaly");
        let columns = series.columns();
        let named: Vec<(&str, &[f64])> =
            columns.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect();
        let series_data = TimeSeriesData::from_f64_columns(named, 1).unwrap();
        let mut template = TemporalAdmg::empty();
        let cause = template.add_lagged(variable(0), Lag::from_raw(1)).unwrap();
        let effect = template.add_lagged(variable(1), Lag::CONTEMPORANEOUS).unwrap();
        template.insert_directed(cause, effect).unwrap();
        template.insert_bidirected(cause, effect).unwrap();
        let study = Study::series(series_data)
            .graph(template)
            .query(series.query())
            .refute(RefuteSuite::None)
            .build()
            .unwrap();
        let error = study.run(&ctx()).unwrap_err();
        assert!(matches!(error, CausalError::NotIdentified { .. }), "{error}");
        assert!(error.is_identification_refusal(), "{error}");
        assert_eq!(error.reason_code(), Some("effect_not_identified"), "{error}");
    });
}

// ---------------------------------------------------------------------------------------------
// Refuter states: the whole attribution vector refitted on subsets of the rows and on resamples.

#[test]
fn a_change_attribution_validation_is_refused_for_classes_and_posteriors() {
    on_large_stack(|| {
        let document = fixture();
        for name in [
            "cpdag_pair_change",
            "pag_circle_arrow_change",
            "admg_collider_change",
            "temporal_cpdag_change",
            "temporal_pag_change",
            "temporal_admg_change",
            "posterior_dag_change",
            "posterior_temporal_dag_change",
        ] {
            let case = Case::of(&document, name);
            for accepted in [false, true] {
                for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
                    let refusal = match try_study_of(&case, accepted, &frequentist(), suite) {
                        Err(error) => error,
                        Ok(study) => {
                            // A development build admits the validation instead of refusing it.
                            if cfg!(feature = "development") {
                                continue;
                            }
                            study.run(&ctx()).unwrap_err()
                        }
                    };
                    assert!(
                        matches!(
                            refusal.peeled(),
                            CausalError::Support {
                                id: antecedent::SupportRefusal::NotSupported,
                                ..
                            }
                        ),
                        "{name}: {refusal}"
                    );
                    assert_eq!(refusal.reason_code(), Some("not_supported"), "{name}: {refusal}");
                }
            }
        }
    });
}
