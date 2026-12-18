//! Every supported support-matrix cell is first-class on inspect and completes
//! inspect → preview → execute → claim → consume.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_possible_truncation, reason = "test scaffolding indexes with small literals")]

use std::fmt::Write as _;
use std::sync::Arc;

use antecedent::{
    AcceptedGraph, BayesianConfig, CellStatus, EstimatorId, IdentifierId, InferenceMode,
    InterferenceSpec, RefuteSuite, Study, StudyBuilder, TransportTrialSpec, cell_coordinate,
    supported_cells,
};
use antecedent_contract::{SlotAvailability, TransformIntent};
use antecedent_core::{
    AnomalyAttributionQuery, AssignmentDesign, AverageEffectQuery, CausalQuery,
    ChangeAttributionQuery, ConditionalEffectQuery, ContinuousDomain, CounterfactualQuery,
    DeclaredSamplingDesign, DerivativeScale, DerivativeWeighting, ExecutionContext, ExposureLevel,
    ExposureMapping, GridSpec, InterferenceFunctional, InterferenceQuery, Intervention,
    InterventionalDistributionQuery, Lag, MediationContrast, MediationQuery,
    NestedCounterfactualQuery, PathSpecificEffectQuery, PopulationSelector, ResponseFunctional,
    ResponseQuery, TemporalEffectQuery, TemporalPolicy, TemporalResponseSpec, TransportQuery,
    Value, VariableId,
};
use antecedent_data::{
    NetworkData, NetworkEdge, SamplingRegularity, TableView, TabularData, TimeIndex, TimeSeriesData,
};
use antecedent_discovery::adjacency_mask::{adjacency_mask_from_admg, set_edge};
use antecedent_discovery::{
    AdjacencyMask, GraphPosterior, GraphPosteriorAtomKind, LagMask, SamplingSummary,
    with_lagged_edge,
};
use antecedent_estimate::{ContinuousResponseOptions, ScoreDependence};
use antecedent_graph::{
    Admg, Cpdag, Dag, DenseNodeId, Endpoint, MarkedEdge, MiddleMark, Pag, TemporalAdmg,
    TemporalCpdag, TemporalDag, TemporalPag, TieredBackground, WithinTier, ensure_lagged,
};
use antecedent_io::replay_analysis_result;
use antecedent_prob::InferenceDiagnostics;

#[path = "fixtures_common/mod.rs"]
mod common;

// The pinned temporal-PAG law and structure, in one owner.
use common::fixtures::{pinned_pag as identified_pag, pinned_pag_series as identified_pag_series};

/// Whether the prepared handle's plan view names the retained sealed operation `name`.
fn retains(prepared: &antecedent::PreparedStudy, name: &str) -> bool {
    prepared.plan_view().is_ok_and(|view| view.operation() == Some(name))
}

fn vid(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn nid(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

fn refute_of(validation: &str) -> RefuteSuite {
    match validation {
        "none" => RefuteSuite::None,
        "cheap" => RefuteSuite::Cheap,
        "full" => RefuteSuite::Full,
        other => panic!("unexpected validation axis {other}"),
    }
}

fn inference_of(axis: &str) -> InferenceMode {
    match axis {
        "Frequentist" => InferenceMode::Frequentist,
        "Bayesian" => InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(8)),
        other => panic!("unexpected inference axis {other}"),
    }
}

fn binary_treatment_table(cols: &[(&str, usize)]) -> TabularData {
    let n = 48usize;
    let owned: Vec<(String, Vec<f64>)> = cols
        .iter()
        .enumerate()
        .map(|(j, (name, _))| {
            let values: Vec<f64> = (0..n)
                .map(|i| {
                    if j == 0 {
                        (i % 2) as f64
                    } else if *name == "y" {
                        0.3 + 0.8 * (i % 2) as f64 + 0.2 * ((i + 5) as f64 * 0.13).sin()
                    } else {
                        ((i / 2 + 3 * j) % 5) as f64 * 0.25 + 0.1 * ((i + j) as f64 * 0.2).sin()
                    }
                })
                .collect();
            ((*name).to_string(), values)
        })
        .collect();
    let refs: Vec<(&str, &[f64])> = owned.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect();
    TabularData::from_f64_columns(refs).unwrap()
}

fn discrete_joint_table(names: &[&str]) -> TabularData {
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); names.len()];
    for bits in 0..(1 << names.len()) {
        let count = 8 + (bits % 5);
        for _ in 0..count {
            for (j, column) in columns.iter_mut().enumerate() {
                column.push(f64::from((bits >> j) & 1));
            }
        }
    }
    let refs: Vec<(&str, &[f64])> =
        names.iter().zip(columns.iter()).map(|(n, v)| (*n, v.as_slice())).collect();
    TabularData::from_f64_columns(refs).unwrap()
}

/// [`discrete_joint_table`] with the second column following the first, so a permuted first
/// column changes the table.
fn dependent_joint_table(names: &[&str]) -> TabularData {
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); names.len()];
    for bits in 0..(1 << names.len()) {
        let agree = names.len() < 2 || (bits & 1) == ((bits >> 1) & 1);
        let count = 6 + if agree { 9 } else { 0 } + (bits % 3);
        for _ in 0..count {
            for (j, column) in columns.iter_mut().enumerate() {
                column.push(f64::from((bits >> j) & 1));
            }
        }
    }
    let refs: Vec<(&str, &[f64])> =
        names.iter().zip(columns.iter()).map(|(n, v)| (*n, v.as_slice())).collect();
    TabularData::from_f64_columns(refs).unwrap()
}

fn static_table(cols: &[(&str, usize)]) -> TabularData {
    let n = 48usize;
    let owned: Vec<(String, Vec<f64>)> = cols
        .iter()
        .enumerate()
        .map(|(j, (name, _))| {
            let values: Vec<f64> =
                (0..n).map(|i| ((i + 3 * j) as f64 * 0.17).sin() + 0.25 * (i % 4) as f64).collect();
            ((*name).to_string(), values)
        })
        .collect();
    let refs: Vec<(&str, &[f64])> = owned.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect();
    TabularData::from_f64_columns(refs).unwrap()
}

fn series_from(names: &[&str]) -> TimeSeriesData {
    let n = 48usize;
    let owned: Vec<(String, Vec<f64>)> = names
        .iter()
        .enumerate()
        .map(|(j, name)| {
            let mut values = vec![0.0; n];
            for t in 1..n {
                values[t] = 0.4 * values[t - 1] + 0.2 * ((t + 5 * j) as f64 * 0.11).sin();
            }
            ((*name).to_string(), values)
        })
        .collect();
    let refs: Vec<(&str, &[f64])> = owned.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect();
    let data = TabularData::from_f64_columns(refs).unwrap();
    TimeSeriesData::try_new(
        data.storage().clone(),
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap()
}

#[allow(
    clippy::needless_range_loop,
    reason = "each step reads t[i - 1] and m[i] alongside the index-dependent signal term"
)]
fn temporal_mediation_series() -> TimeSeriesData {
    let n = 320usize;
    let mut t = vec![0.0; n];
    let mut m = vec![0.0; n];
    let mut y = vec![0.0; n];
    for i in 0..n {
        t[i] = (0.071 * i as f64).sin() + 0.35 * (0.137 * i as f64).cos();
    }
    for i in 1..n {
        m[i] = 0.8 * t[i - 1] + 0.12 * (0.43 * i as f64).sin();
        y[i] = 0.25 * t[i - 1] + 0.55 * m[i] + 0.09 * (0.29 * i as f64).cos();
    }
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    TimeSeriesData::try_new(
        data.storage().clone(),
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap()
}

fn chain_dag(n: u32) -> Dag {
    let mut g = Dag::with_variables(n);
    for i in 0..n.saturating_sub(1) {
        g.insert_directed(nid(i), nid(i + 1)).unwrap();
    }
    g
}

fn mediation_dag() -> Dag {
    let mut g = Dag::with_variables(3);
    g.insert_directed(nid(0), nid(1)).unwrap();
    g.insert_directed(nid(1), nid(2)).unwrap();
    g.insert_directed(nid(0), nid(2)).unwrap();
    g
}

fn dag_for(cell: antecedent::SupportCell, n: u32) -> Dag {
    match cell.query.as_str() {
        "MediationEffect" | "PathSpecificEffect" | "NestedCounterfactualEffect" => mediation_dag(),
        "AverageDerivative"
        | "PointDerivative"
        | "Elasticity"
        | "SemiElasticity"
        | "DirectionalDerivative"
        | "ResponseJacobian" => {
            let mut g = Dag::with_variables(n);
            if n >= 3 {
                g.insert_directed(nid(0), nid(2)).unwrap();
            }
            if n >= 4 {
                g.insert_directed(nid(1), nid(3)).unwrap();
            }
            g
        }
        "ConditionalEffect"
        | "AverageEffect"
        | "ResponseCurve"
        | "InterventionResponse"
        | "InterventionalDistribution"
        | "AnomalyAttribution"
        | "ChangeAttribution" => {
            if n >= 3 {
                let mut g = Dag::with_variables(n);
                g.insert_directed(nid(2), nid(0)).unwrap();
                g.insert_directed(nid(2), nid(1)).unwrap();
                g.insert_directed(nid(0), nid(1)).unwrap();
                g
            } else {
                chain_dag(n)
            }
        }
        "SustainedEffect"
        | "PulseEffect"
        | "TemporalConditionalPulse"
        | "TemporalConditionalSustained"
        | "TemporalMediationEffect" => chain_dag(n),
        "Counterfactual" => chain_dag(n.max(3)),
        "TransportQuery" => {
            let mut g = Dag::with_variables(n.max(5));
            g.insert_directed(nid(0), nid(1)).unwrap();
            g
        }
        "InterferenceQuery" => chain_dag(n.max(2)),
        other => panic!("unprofiled supported query {other}"),
    }
}

/// Four-variable ADMG of the derivative queries: both treatments cause both outcomes and a latent
/// common cause of the two outcomes stays in the graph, so the back-door set is empty.
fn derivative_admg() -> Admg {
    let mut g = Admg::with_variables(4);
    for (from, to) in [(0, 2), (1, 2), (0, 3), (1, 3)] {
        g.insert_directed(nid(from), nid(to)).unwrap();
    }
    g.insert_bidirected(nid(2), nid(3)).unwrap();
    g
}

/// Five-variable PAG of the derivative queries: `r -> a`, `r -> b`, and both treatments cause both
/// outcomes. `r` is a parent of each treatment and not adjacent to an outcome, so every
/// treatment-to-outcome edge is visible and the back-door set is empty.
fn derivative_pag() -> Pag {
    let mut g = Pag::with_variables(5);
    for (from, to) in [(4, 0), (4, 1), (0, 2), (1, 2), (0, 3), (1, 3)] {
        g.insert_directed(nid(from), nid(to)).unwrap();
    }
    g
}

fn confounder_admg() -> Admg {
    let mut g = Admg::with_variables(3);
    g.insert_directed(nid(0), nid(1)).unwrap();
    g.insert_bidirected(nid(0), nid(2)).unwrap();
    g
}

/// `t -> m -> y` and `t -> y`, no latent cause: every component of the mediation is identified.
fn mediation_admg() -> Admg {
    let mut g = Admg::with_variables(3);
    for (from, to) in [(0, 1), (0, 2), (1, 2)] {
        g.insert_directed(nid(from), nid(to)).unwrap();
    }
    g
}

/// Columns `t, m, y, c, w`: `c -> t` and `w -> m` make every edge out of `t` and into `y` visible.
fn visible_mediation_static_pag() -> Pag {
    let mut g = Pag::with_variables(5);
    for (from, to) in [(3, 0), (4, 1), (0, 1), (0, 2), (1, 2)] {
        g.insert_directed(nid(from), nid(to)).unwrap();
    }
    g
}

fn is_attribution(cell: antecedent::SupportCell) -> bool {
    matches!(cell.query.as_str(), "AnomalyAttribution" | "ChangeAttribution")
}

/// `0 o-> 1` among `n` variables: one MAG completion makes the target a root, which identifies
/// its attribution, and the other is the invisible directed edge whose mechanism a hedge leaves
/// unidentified, so the class attribution is partly identified.
fn attribution_pag(n: u32) -> Pag {
    let mut g = Pag::with_variables(n);
    g.insert_circle_arrow(nid(0), nid(1)).unwrap();
    g
}

/// `x(t-1) o-> y(t)`: the same two completions on a one-lag template.
fn attribution_temporal_pag() -> TemporalPag {
    let mut g = TemporalPag::empty();
    let cause = g.add_lagged(vid(0), Lag::from_raw(1)).unwrap();
    let effect = g.add_lagged(vid(1), Lag::CONTEMPORANEOUS).unwrap();
    g.insert_circle_arrow(cause, effect).unwrap();
    g
}

/// A lag-template posterior whose single atom is `x o-> y` with the lagged edge `x(t-1) -> y(t)`.
fn attribution_temporal_pag_gp(n_vars: usize) -> GraphPosterior {
    let adjacency = set_edge(0, n_vars, 0, 1, true);
    GraphPosterior::from_atoms(
        n_vars,
        vec![1.0],
        vec![adjacency.clone()],
        vec![0.0; n_vars * n_vars],
        vec![0.0; n_vars * n_vars],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("supported-compiler-attribution-pag-gp"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_mark_atoms(vec![adjacency])
    .unwrap()
    .with_lagged_marginals(1, vec![0.0; n_vars * n_vars])
    .unwrap()
    .with_lag_masks(vec![1_u64 << 1])
    .unwrap()
}

fn pag_envelope_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/pag_ate_envelope_identified/expected.json"
    ))
    .unwrap()
}

fn pag_envelope_fixture() -> (TabularData, Pag) {
    let pin = pag_envelope_pin();
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|value| value.as_str().unwrap()).collect();
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); columns.len()];
    for cell in pin["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap()).unwrap();
        for (index, name) in columns.iter().enumerate() {
            values[index].extend(std::iter::repeat_n(cell[*name].as_f64().unwrap(), count));
        }
    }
    let pairs: Vec<(&str, &[f64])> =
        columns.iter().zip(values.iter()).map(|(name, col)| (*name, col.as_slice())).collect();
    let data = TabularData::from_f64_columns(pairs).unwrap();
    let index = |name: &str| {
        u32::try_from(columns.iter().position(|column| *column == name).unwrap()).unwrap()
    };
    let endpoint = |mark: &str| match mark {
        "tail" => Endpoint::Tail,
        "arrow" => Endpoint::Arrow,
        "circle" => Endpoint::Circle,
        other => panic!("unknown endpoint {other}"),
    };
    let mut pag = Pag::with_variables(u32::try_from(columns.len()).unwrap());
    for edge in pin["graph"]["marked_edges"].as_array().unwrap() {
        pag.insert_marked(MarkedEdge {
            a: DenseNodeId::from_raw(index(edge[0].as_str().unwrap())),
            b: DenseNodeId::from_raw(index(edge[1].as_str().unwrap())),
            at_a: endpoint(edge[2].as_str().unwrap()),
            at_b: endpoint(edge[3].as_str().unwrap()),
            middle: MiddleMark::Empty,
        })
        .unwrap();
    }
    (data, pag)
}

fn uses_pag_envelope(cell: antecedent::SupportCell) -> bool {
    cell.graph_class.as_str() == "Pag"
        && matches!(cell.query.as_str(), "AverageEffect" | "ConditionalEffect")
        && cell.structure.as_str() != "graph_posterior"
}

fn uses_identified_temporal_pag(cell: antecedent::SupportCell) -> bool {
    cell.graph_class.as_str() == "TemporalPag"
        && cell.structure.as_str() != "graph_posterior"
        && !is_attribution(cell)
        && !matches!(
            cell.query.as_str(),
            "TemporalConditionalPulse"
                | "TemporalConditionalSustained"
                | "AverageDerivative"
                | "PointDerivative"
                | "Elasticity"
                | "SemiElasticity"
                | "DirectionalDerivative"
                | "ResponseJacobian"
                | "Counterfactual"
                | "InterventionalDistribution"
                | "NestedCounterfactualEffect"
                | "PathSpecificEffect"
        )
}

/// Directed mediation PAG with a lag-1 parent of treatment, so `t → y` is visible
/// and the back-door set of the supported point queries stays empty.
fn visible_mediation_pag() -> TemporalPag {
    let mut g = TemporalPag::empty();
    let t1 = g.add_lagged(vid(0), Lag::from_raw(1)).unwrap();
    let m0 = g.add_lagged(vid(1), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = g.add_lagged(vid(2), Lag::CONTEMPORANEOUS).unwrap();
    let r1 = g.add_lagged(vid(3), Lag::from_raw(1)).unwrap();
    g.insert_directed(r1, t1).unwrap();
    g.insert_directed(t1, m0).unwrap();
    g.insert_directed(t1, y0).unwrap();
    g.insert_directed(m0, y0).unwrap();
    g
}

fn identified_pag_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/temporal_class_envelope/identified_pag.json"
    ))
    .unwrap()
}

// A confounder triangle read as a MAG leaves `t -> y` invisible (nothing points
// into `t` from outside `y`'s neighbourhood), so PAG responses are refused on
// it; these cells need the fixture whose treatment edge has a visibility witness.
fn uses_pag_response_curve(cell: antecedent::SupportCell) -> bool {
    cell.graph_class.as_str() == "Pag"
        && matches!(cell.query.as_str(), "ResponseCurve" | "InterventionResponse")
}

fn pag_response_curve_fixture() -> (TabularData, Pag) {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/class_aware_envelope/pag_identified.json"
    ))
    .unwrap();
    let spec = &pin["curve"];
    let n = usize::try_from(spec["law"]["n"].as_u64().unwrap()).unwrap();
    let wave = |i: usize, freq: f64| (i as f64 * freq).sin();
    let z: Vec<f64> = (0..n).map(|i| wave(i, 0.37)).collect();
    let r: Vec<f64> = (0..n).map(|i| wave(i, 0.53)).collect();
    let t: Vec<f64> = (0..n).map(|i| 0.5 + 0.5 * z[i] + 0.4 * r[i] + 0.5 * wave(i, 0.61)).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            0.1 + spec["true_contrast"].as_f64().unwrap() * t[i] + 0.2 * z[i] + 0.02 * wave(i, 0.29)
        })
        .collect();
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
        ("r", r.as_slice()),
    ])
    .unwrap();
    let columns = ["t", "y", "z", "r"];
    let mut pag = Pag::with_variables(4);
    let node = |name: &str| {
        DenseNodeId::from_raw(
            u32::try_from(columns.iter().position(|c| *c == name).unwrap()).unwrap(),
        )
    };
    for edge in spec["graph"]["marked_edges"].as_array().unwrap() {
        pag.insert_marked(MarkedEdge {
            a: node(edge[0].as_str().unwrap()),
            b: node(edge[1].as_str().unwrap()),
            at_a: match edge[2].as_str().unwrap() {
                "tail" => Endpoint::Tail,
                "arrow" => Endpoint::Arrow,
                "circle" => Endpoint::Circle,
                other => panic!("unknown endpoint {other}"),
            },
            at_b: match edge[3].as_str().unwrap() {
                "tail" => Endpoint::Tail,
                "arrow" => Endpoint::Arrow,
                "circle" => Endpoint::Circle,
                other => panic!("unknown endpoint {other}"),
            },
            middle: MiddleMark::Empty,
        })
        .unwrap();
    }
    (data, pag)
}

fn pag_from_dag(dag: &Dag) -> Pag {
    let mut g = Pag::with_variables(u32::try_from(dag.node_count()).unwrap());
    for edge in dag.edges() {
        if edge.at_b == antecedent_graph::Endpoint::Arrow {
            g.insert_directed(edge.a, edge.b).unwrap();
        }
    }
    g
}

fn transport_admg() -> Admg {
    let mut g = Admg::with_variables(5);
    g.insert_directed(nid(0), nid(1)).unwrap();
    g
}

fn temporal_dag(n_vars: u32) -> TemporalDag {
    let mut g = TemporalDag::empty();
    if n_vars >= 3 {
        let t1 = ensure_lagged(&mut g, vid(0), Lag::from_raw(1)).unwrap();
        let m0 = ensure_lagged(&mut g, vid(1), Lag::CONTEMPORANEOUS).unwrap();
        let y0 = ensure_lagged(&mut g, vid(2), Lag::CONTEMPORANEOUS).unwrap();
        g.insert_directed(t1, m0).unwrap();
        g.insert_directed(t1, y0).unwrap();
        g.insert_directed(m0, y0).unwrap();
        return g;
    }
    if n_vars >= 2 {
        let x1 = ensure_lagged(&mut g, vid(0), Lag::from_raw(1)).unwrap();
        let y0 = ensure_lagged(&mut g, vid(1), Lag::CONTEMPORANEOUS).unwrap();
        g.insert_directed(x1, y0).unwrap();
    }
    g
}

fn static_gp(n_vars: usize) -> GraphPosterior {
    let cell = n_vars * n_vars;
    let mut contemporaneous = vec![0.0; cell];
    if n_vars >= 2 {
        contemporaneous[1] = 1.0;
    }
    if n_vars >= 3 {
        contemporaneous[2 * n_vars] = 1.0;
        contemporaneous[2 * n_vars + 1] = 1.0;
    }
    GraphPosterior::from_atoms(
        n_vars,
        vec![1.0],
        vec![0_u64],
        contemporaneous.clone(),
        contemporaneous,
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("supported-compiler-static-gp"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
}

fn temporal_gp(n_vars: usize) -> GraphPosterior {
    let cell = n_vars * n_vars;
    if n_vars >= 3 {
        let mut lagged = vec![0.0; cell];
        lagged[1] = 1.0;
        lagged[2] = 1.0;
        return GraphPosterior::from_atoms(
            n_vars,
            vec![1.0],
            vec![8_u64],
            vec![0.0; cell],
            vec![0.0; cell],
            SamplingSummary {
                ess: 1.0,
                diagnostics: InferenceDiagnostics::analytic(
                    "supported-compiler-temporal-mediation-gp",
                ),
                rejected_invalid: 0,
            },
        )
        .unwrap()
        .with_lagged_marginals(1, lagged)
        .unwrap()
        .with_lag_masks(vec![6_u64])
        .unwrap();
    }
    let mut lagged = vec![0.0; cell];
    if n_vars >= 2 {
        lagged[1] = 1.0;
    }
    static_gp(n_vars).with_lagged_marginals(1, lagged).unwrap().with_lag_masks(vec![2_u64]).unwrap()
}

/// Reconstructible TemporalCpdag/Pag atom.
///
/// `TemporalPag` MAG adjustment needs a contemporaneous arrowhead into the
/// treatment so the unfolded `t_{t-1} → y_t` edge is visible. `2→0` and `2→1`
/// plus lag `0→1` is that backdoor template.
/// Masks of [`temporal_dag`], plus a contemporaneous witness into treatment
/// for a `TemporalPag` atom. That witness is what makes the lagged treatment
/// edge visible without putting a confounder on the outcome.
fn point_family_gp(n_vars: usize, pag: bool) -> GraphPosterior {
    let cell = n_vars * n_vars;
    let mut lag_mask = 0u64;
    let mut adjacency = AdjacencyMask::EMPTY;
    if n_vars >= 2 {
        lag_mask |= 1u64 << 1;
    }
    if n_vars >= 3 {
        lag_mask |= 1u64 << 2;
        adjacency = set_edge(0, n_vars, 1, 2, true);
    }
    if pag && n_vars >= 4 {
        adjacency = set_edge(adjacency, n_vars, 3, 0, true);
    }
    GraphPosterior::from_atoms(
        n_vars,
        vec![1.0],
        vec![adjacency],
        vec![0.0; cell],
        vec![0.0; cell],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("supported-compiler-temporal-class-point"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_lagged_marginals(1, vec![0.0; cell])
    .unwrap()
    .with_lag_masks(vec![lag_mask])
    .unwrap()
}

/// One latent-confounded atom `z -> t -> y`, `z <-> y` (no bow, so an ADMG posterior can encode
/// it): conditioning on the modifier `z` closes `t <- z <-> y`, so the conditional effect is
/// identified by IDC on the atom.
fn conditional_admg_gp() -> GraphPosterior {
    let mut g = Admg::with_variables(3);
    g.insert_directed(nid(2), nid(0)).unwrap();
    g.insert_directed(nid(0), nid(1)).unwrap();
    g.insert_bidirected(nid(2), nid(1)).unwrap();
    GraphPosterior::from_atoms(
        3,
        vec![1.0],
        vec![adjacency_mask_from_admg(&g).unwrap()],
        vec![0.0; 9],
        vec![0.0; 9],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("supported-compiler-conditional-admg-gp"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
}

/// One front-door atom `t -> y -> z`, `t <-> z` over `(t, y, z)`: the curve of `t` on `z` is
/// identified through the mediator `y` and its placebo (a permuted treatment) has spread.
fn frontdoor_curve_gp() -> GraphPosterior {
    let mut g = Admg::with_variables(3);
    g.insert_directed(nid(0), nid(1)).unwrap();
    g.insert_directed(nid(1), nid(2)).unwrap();
    g.insert_bidirected(nid(0), nid(2)).unwrap();
    GraphPosterior::from_atoms(
        3,
        vec![1.0],
        vec![adjacency_mask_from_admg(&g).unwrap()],
        vec![0.0; 9],
        vec![0.0; 9],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("supported-compiler-frontdoor-curve-gp"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
}

fn temporal_class_gp(n_vars: usize) -> GraphPosterior {
    let cell = n_vars * n_vars;
    let mut lagged = vec![0.0; cell];
    let mut adjacency = AdjacencyMask::EMPTY;
    let mut lag_mask = 0u64;
    if n_vars >= 2 {
        lagged[1] = 1.0;
        lag_mask |= 1u64 << 1;
    }
    if n_vars >= 3 {
        lagged[2 * n_vars + 1] = 1.0;
        adjacency = set_edge(set_edge(0, n_vars, 2, 0, true), n_vars, 2, 1, true);
    }
    GraphPosterior::from_atoms(
        n_vars,
        vec![1.0],
        vec![adjacency],
        vec![0.0; cell],
        vec![0.0; cell],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("supported-compiler-temporal-class-gp"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_lagged_marginals(1, lagged)
    .unwrap()
    .with_lag_masks(vec![lag_mask])
    .unwrap()
}

fn temporal_spec() -> TemporalResponseSpec {
    TemporalResponseSpec::new([1], TemporalPolicy::pulse(-1), Some(1)).unwrap()
}

fn temporalize(query: ResponseQuery, temporal: bool) -> CausalQuery {
    CausalQuery::Response(if temporal { query.with_temporal(temporal_spec()) } else { query })
}

fn mean_curve(treatment: u32, outcome: u32, temporal: bool) -> CausalQuery {
    let q = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: vid(outcome),
        treatment: ContinuousDomain::new(vid(treatment), GridSpec::Values(Arc::from([0.0, 1.0]))),
    });
    CausalQuery::Response(if temporal { q.with_temporal(temporal_spec()) } else { q })
}

fn intervention_response(treatments: &[u32], outcome: u32, temporal: bool) -> CausalQuery {
    let interventions: Arc<[Intervention]> =
        treatments.iter().map(|&t| Intervention::set(vid(t), Value::f64(1.0))).collect();
    let q = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: vid(outcome),
        interventions,
    });
    CausalQuery::Response(if temporal { q.with_temporal(temporal_spec()) } else { q })
}

#[allow(
    clippy::too_many_lines,
    reason = "one arm per support-matrix cell maps the cell to its literal query"
)]
fn query_for(cell: antecedent::SupportCell) -> CausalQuery {
    let temporal_graph =
        matches!(cell.graph_class.as_str(), "TemporalDag" | "TemporalCpdag" | "TemporalPag");
    match cell.query.as_str() {
        "AverageEffect" => {
            CausalQuery::AverageEffect(AverageEffectQuery::binary_ate(vid(0), vid(1)))
        }
        "ConditionalEffect" => {
            let modifier = if cell.graph_class.as_str() == "Pag"
                && cell.structure.as_str() != "graph_posterior"
            {
                vid(5)
            } else {
                vid(2)
            };
            CausalQuery::ConditionalEffect(
                ConditionalEffectQuery::try_new(
                    AverageEffectQuery::binary_ate(vid(0), vid(1))
                        .with_effect_modifiers([modifier]),
                )
                .unwrap(),
            )
        }
        "Counterfactual" => CausalQuery::Counterfactual(
            CounterfactualQuery::new(
                vid(1),
                Arc::from([Intervention::set(vid(0), Value::f64(1.0))]),
            )
            .with_control_level(0.0),
        ),
        "NestedCounterfactualEffect" => CausalQuery::NestedCounterfactual(
            NestedCounterfactualQuery::new(vid(0), vid(1), vid(2)).unwrap(),
        ),
        "InterventionalDistribution" => {
            CausalQuery::Distribution(InterventionalDistributionQuery::new(
                vid(1),
                [Intervention::set(vid(0), Value::f64(1.0))],
            ))
        }
        "MediationEffect" | "TemporalMediationEffect" => {
            let contrast = if cell.query.as_str() == "TemporalMediationEffect" {
                MediationContrast::Mediated
            } else {
                MediationContrast::NaturalDirect
            };
            CausalQuery::Mediation(MediationQuery::binary(
                vid(0),
                vid(2),
                Arc::from([vid(1)]),
                contrast,
            ))
        }
        "PathSpecificEffect" => CausalQuery::PathSpecific(
            PathSpecificEffectQuery::binary(vid(0), vid(2)).with_path_nodes([vid(1)]),
        ),
        "PulseEffect" => CausalQuery::TemporalEffect(
            TemporalEffectQuery::pulse(vid(0), vid(1), 1.0)
                .with_policy(TemporalPolicy::pulse(-1))
                .with_horizon_steps(1)
                .with_max_history_lag(Some(1)),
        ),
        "SustainedEffect" => CausalQuery::TemporalEffect(
            TemporalEffectQuery::pulse(vid(0), vid(1), 1.0)
                .with_policy(TemporalPolicy::sustained(-1, -1))
                .with_horizon_steps(1)
                .with_max_history_lag(Some(1)),
        ),
        "TemporalConditionalPulse" => CausalQuery::TemporalEffect(
            TemporalEffectQuery::pulse(vid(0), vid(1), 1.0)
                .with_policy(TemporalPolicy::pulse(-1))
                .with_horizon_steps(1)
                .with_max_history_lag(Some(1))
                .with_effect_modifiers([vid(2)]),
        ),
        "TemporalConditionalSustained" => CausalQuery::TemporalEffect(
            TemporalEffectQuery::pulse(vid(0), vid(1), 1.0)
                .with_policy(TemporalPolicy::sustained(-1, -1))
                .with_horizon_steps(1)
                .with_max_history_lag(Some(1))
                .with_effect_modifiers([vid(2)]),
        ),
        // The refuters of a graph-posterior curve over mixed atoms permute the treatment; a curve
        // whose outcome is a child of the treatment alone has a placebo with no spread, so the
        // validated cells read the front-door outcome `z` through the mediator `y`.
        "ResponseCurve"
            if cell.structure.as_str() == "graph_posterior"
                && matches!(cell.graph_class.as_str(), "Admg" | "TemporalAdmg")
                && cell.validation.as_str() != "none" =>
        {
            mean_curve(0, 2, temporal_graph)
        }
        "ResponseCurve" => mean_curve(0, 1, temporal_graph),
        "InterventionResponse" if cell.graph_class.as_str() == "CoDetermined" => {
            intervention_response(&[1, 2], 3, false)
        }
        "InterventionResponse" => intervention_response(&[0], 1, temporal_graph),
        "AverageDerivative" => temporalize(
            ResponseQuery::new(ResponseFunctional::AverageDerivative {
                outcome: vid(2),
                treatment: vid(0),
                weighting: DerivativeWeighting::Observed,
            }),
            temporal_graph,
        ),
        "PointDerivative" => temporalize(
            ResponseQuery::new(ResponseFunctional::PointDerivative {
                outcome: vid(2),
                treatment: vid(0),
                at: if temporal_graph { 2.0 } else { 0.5 },
                order: 1,
                scale: DerivativeScale::Identity,
            }),
            temporal_graph,
        ),
        "Elasticity" => temporalize(
            ResponseQuery::new(ResponseFunctional::PointDerivative {
                outcome: vid(2),
                treatment: vid(0),
                at: if temporal_graph { 2.0 } else { 0.5 },
                order: 1,
                scale: DerivativeScale::LogLog,
            }),
            temporal_graph,
        ),
        "SemiElasticity" => temporalize(
            ResponseQuery::new(ResponseFunctional::PointDerivative {
                outcome: vid(2),
                treatment: vid(0),
                at: if temporal_graph { 2.0 } else { 0.5 },
                order: 1,
                scale: DerivativeScale::LogTreatment,
            }),
            temporal_graph,
        ),
        "DirectionalDerivative" => temporalize(
            ResponseQuery::new(ResponseFunctional::DirectionalDerivative {
                outcomes: Arc::from([vid(2), vid(3)]),
                treatments: Arc::from([vid(0), vid(1)]),
                at: if temporal_graph { Arc::from([2.0, 1.0]) } else { Arc::from([0.5, 0.0]) },
                direction: Arc::from([1.0, 1.0]),
            }),
            temporal_graph,
        ),
        "ResponseJacobian" => temporalize(
            ResponseQuery::new(ResponseFunctional::Jacobian {
                outcomes: Arc::from([vid(2), vid(3)]),
                treatments: Arc::from([vid(0), vid(1)]),
                at: if temporal_graph { Arc::from([2.0, 1.0]) } else { Arc::from([0.5, 0.0]) },
                scale: DerivativeScale::Identity,
            }),
            temporal_graph,
        ),
        "TransportQuery" => CausalQuery::Transport(TransportQuery::new(
            ResponseQuery::new(ResponseFunctional::MeanCurve {
                outcome: vid(1),
                treatment: ContinuousDomain::new(vid(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
            }),
            "trial",
            "target",
            [vid(0)],
        )),
        "InterferenceQuery" => CausalQuery::Interference(InterferenceQuery::new(
            AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) },
            ExposureMapping::NeighborCount,
            InterferenceFunctional::ExposureContrast {
                outcome: vid(0),
                from: ExposureLevel { own: 0.0, neighbors: 1.0 },
                to: ExposureLevel { own: 1.0, neighbors: 0.0 },
            },
        )),
        "AnomalyAttribution" => {
            CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new([vid(1)], 48))
        }
        "ChangeAttribution" => {
            let query = ChangeAttributionQuery::new(
                vid(1),
                PopulationSelector::TimeRange { start: 0, end: 24 },
                PopulationSelector::TimeRange { start: 24, end: 48 },
            );
            let query = if cell.validation.as_str() == "none" {
                query
            } else {
                query.with_allocation(antecedent_core::AllocationMethod::Shapley {
                    approximation: antecedent_core::ShapleyConfig::exact(),
                })
            };
            CausalQuery::ChangeAttribution(query)
        }
        other => panic!("unhandled supported query {other}"),
    }
}

fn needs_series(cell: antecedent::SupportCell) -> bool {
    matches!(cell.query.as_str(), "PulseEffect" | "SustainedEffect" | "TemporalMediationEffect")
        || matches!(cell.graph_class.as_str(), "TemporalDag" | "TemporalCpdag" | "TemporalPag")
        // An attribution on a supplied or accepted TemporalAdmg reads the noise blocks of the
        // template unrolled over its window; on a table it is the projection's (Admg) unit.
        || (cell.graph_class.as_str() == "TemporalAdmg"
            && matches!(cell.structure.as_str(), "explicit" | "accepted")
            && matches!(cell.query.as_str(), "AnomalyAttribution" | "ChangeAttribution"))
}

fn point_family_query(cell: antecedent::SupportCell) -> bool {
    matches!(
        cell.query.as_str(),
        "TemporalConditionalPulse"
            | "TemporalConditionalSustained"
            | "AverageDerivative"
            | "PointDerivative"
            | "Elasticity"
            | "SemiElasticity"
            | "DirectionalDerivative"
            | "ResponseJacobian"
            | "Counterfactual"
            | "InterventionalDistribution"
            | "NestedCounterfactualEffect"
            | "PathSpecificEffect"
    )
}

#[allow(
    clippy::match_same_arms,
    reason = "one arm per support-matrix query kind, in matrix order, so each reads against the row it mirrors"
)]
fn n_vars(cell: antecedent::SupportCell) -> u32 {
    if cell.graph_class.as_str() == "TemporalPag"
        && cell.structure.as_str() == "graph_posterior"
        && point_family_query(cell)
    {
        // A fourth variable is the visibility witness into treatment. The
        // query still names the first three columns.
        return 4;
    }
    match cell.query.as_str() {
        "PathSpecificEffect"
        | "MediationEffect"
        | "TemporalMediationEffect"
        | "NestedCounterfactualEffect" => 3,
        "AverageDerivative"
        | "PointDerivative"
        | "Elasticity"
        | "SemiElasticity"
        | "DirectionalDerivative"
        | "ResponseJacobian" => 4,
        "TransportQuery" => 5,
        "InterferenceQuery" => 2,
        "InterventionResponse" if cell.graph_class.as_str() == "CoDetermined" => 4,
        "AverageEffect" if matches!(cell.graph_class.as_str(), "CoDetermined" | "Unknown") => 4,
        "ConditionalEffect" | "TemporalConditionalPulse" | "TemporalConditionalSustained" => 3,
        _ if needs_series(cell) && cell.query.as_str() == "TemporalMediationEffect" => 3,
        _ if needs_series(cell) && cell.graph_class.as_str() == "TemporalPag" => 3,
        _ if needs_series(cell) && cell.graph_class.as_str() == "TemporalAdmg" => 3,
        _ if needs_series(cell) => 2,
        _ => 3,
    }
}

pub(crate) enum CellData {
    Tabular(TabularData),
    Series(TimeSeriesData),
}

pub(crate) struct CellSetup {
    pub(crate) expected: String,
    pub(crate) builder: StudyBuilder,
    pub(crate) data: CellData,
}

/// The path-specific, interventional-distribution and mediation cells over a graph posterior read
/// the identified atoms of the mixture fixture: each class has atoms the identifier decides, on
/// the count table the fixture enumerates, so the mixture is the posterior-weighted mean of
/// identified functionals.
#[allow(
    clippy::too_many_lines,
    reason = "the bounded reference fixture preserves its exact calculations and local structure"
)]
fn mixture_setup(cell: antecedent::SupportCell) -> Option<Result<CellSetup, String>> {
    let family = match cell.query.as_str() {
        "PathSpecificEffect" => "path_specific",
        "InterventionalDistribution" => "distribution",
        "MediationEffect" => "mediation",
        _ => return None,
    };
    if cell.structure.as_str() != "graph_posterior" {
        return None;
    }
    let class = match cell.graph_class.as_str() {
        "Dag" => "dag",
        "Admg" => "admg",
        "TemporalAdmg" => "temporal_admg",
        "Cpdag" => "cpdag",
        "Pag" => "pag",
        _ => return None,
    };
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/functional_graph_posterior_mixtures/expected.json"
    ))
    .expect("mixture fixture");
    let fixture_class = if class == "temporal_admg" { "admg" } else { class };
    let entry = &pin["posteriors"][family][fixture_class];
    let table = &pin["tables"][entry["table"].as_str().unwrap()];
    let names: Vec<String> = table["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap().to_owned())
        .collect();
    let index_of =
        |name: &str| u32::try_from(names.iter().position(|n| n == name).unwrap()).unwrap();
    let scale: u64 = if entry["table"] == "linear_mediation" || cell.validation.as_str() == "none" {
        1
    } else {
        40
    };
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); names.len()];
    for row in table["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(row["count"].as_u64().unwrap() * scale).unwrap();
        for (j, name) in names.iter().enumerate() {
            values[j].extend(std::iter::repeat_n(row[name.as_str()].as_f64().unwrap(), count));
        }
    }
    let rows = values[0].len();
    let order: Vec<usize> = (0..rows).map(|row| (row * 97) % rows).collect();
    let shuffled: Vec<Vec<f64>> =
        values.iter().map(|column| order.iter().map(|&row| column[row]).collect()).collect();
    let data = TabularData::from_f64_columns(
        names.iter().zip(&shuffled).map(|(n, v)| (n.as_str(), v.as_slice())),
    )
    .unwrap();
    let edges = |list: &serde_json::Value| -> Vec<(u32, u32)> {
        list.as_array()
            .map(|list| {
                list.iter()
                    .map(|e| (index_of(e[0].as_str().unwrap()), index_of(e[1].as_str().unwrap())))
                    .collect()
            })
            .unwrap_or_default()
    };
    let n = names.len();
    let atoms = entry["atoms"].as_array().unwrap();
    let masks: Vec<u64> = atoms
        .iter()
        .map(|atom| {
            let graph = &atom["graph"];
            match class {
                "dag" | "pag" => edges(&graph["directed"]).iter().fold(0_u64, |m, &(a, b)| {
                    antecedent_discovery::set_edge(m, n, a as usize, b as usize, true)
                }),
                "admg" | "temporal_admg" => {
                    let mut g = Admg::with_variables(n as u32);
                    for (a, b) in edges(&graph["directed"]) {
                        g.insert_directed(nid(a), nid(b)).unwrap();
                    }
                    for (a, b) in edges(&graph["bidirected"]) {
                        g.insert_bidirected(nid(a), nid(b)).unwrap();
                    }
                    antecedent_discovery::adjacency_mask_from_admg(&g).unwrap()
                }
                _ => {
                    let mut g = Cpdag::with_variables(n as u32);
                    for (a, b) in edges(&graph["directed"]) {
                        g.insert_directed(nid(a), nid(b)).unwrap();
                    }
                    for (a, b) in edges(&graph["undirected"]) {
                        g.insert_undirected(nid(a), nid(b)).unwrap();
                    }
                    antecedent_discovery::adjacency_mask_from_cpdag(&g).unwrap()
                }
            }
        })
        .collect();
    let weights: Vec<f64> = atoms
        .iter()
        .map(|atom| {
            let (num, den) = atom["weight"].as_str().unwrap().split_once('/').unwrap();
            num.parse::<f64>().unwrap() / den.parse::<f64>().unwrap()
        })
        .collect();
    let kind = match class {
        "dag" => GraphPosteriorAtomKind::Dag,
        "admg" => GraphPosteriorAtomKind::Admg,
        "temporal_admg" => GraphPosteriorAtomKind::TemporalAdmg,
        "cpdag" => GraphPosteriorAtomKind::Cpdag,
        _ => GraphPosteriorAtomKind::Pag,
    };
    let mut posterior = GraphPosterior::new(
        n,
        weights,
        masks.clone(),
        vec![0.0; n * n],
        vec![0.0; n * n],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("supported-compiler-mixture"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(kind);
    if kind == GraphPosteriorAtomKind::Pag {
        posterior = posterior.with_mark_masks(vec![0; masks.len()]).unwrap();
    }
    let v = |name: &str| vid(index_of(name));
    let q = &pin["queries"][family];
    let query = match family {
        "path_specific" => CausalQuery::PathSpecific(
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
        "distribution" => CausalQuery::Distribution(InterventionalDistributionQuery::new(
            v(q["outcome"].as_str().unwrap()),
            [Intervention::set(v("t"), Value::f64(q["do"]["t"].as_f64().unwrap()))],
        )),
        _ => CausalQuery::Mediation(MediationQuery::binary(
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
    };
    let builder = Study::tabular(data.clone())
        .graph_posterior(posterior)
        .query(query)
        .inference(inference_of(cell.inference.as_str()))
        .refute(refute_of(cell.validation.as_str()))
        .bootstrap_replicates(0);
    Some(Ok(CellSetup { expected: cell_coordinate(cell), builder, data: CellData::Tabular(data) }))
}

/// The counterfactual and nested-effect cells on mixed, class and graph-posterior structures read
/// the enumerated count tables of their conformance fixtures: a table with few levels, and a
/// graph that describes exactly its columns.
#[allow(
    clippy::too_many_lines,
    reason = "the bounded reference fixture preserves its exact calculations and local structure"
)]
fn cross_world_setup(cell: antecedent::SupportCell) -> Option<Result<CellSetup, String>> {
    let class = cell.graph_class.as_str();
    let counterfactual = cell.query.as_str() == "Counterfactual"
        && (matches!(class, "Admg" | "TemporalAdmg" | "Pag")
            && cell.structure.as_str() != "graph_posterior"
            || cell.structure.as_str() == "graph_posterior"
                && matches!(class, "Admg" | "TemporalAdmg" | "Pag" | "Cpdag" | "Dag"));
    let nested = cell.query.as_str() == "NestedCounterfactualEffect"
        && (matches!(class, "Admg" | "TemporalAdmg" | "Pag" | "Cpdag")
            || (cell.structure.as_str() == "graph_posterior" && class == "Dag"));
    if !(counterfactual || nested) {
        return None;
    }
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/cross_world_class_truth/expected.json"
    ))
    .expect("class fixture");
    let table = |name: &str| {
        let spec = &pin["tables"][name];
        let names: Vec<String> = spec["columns"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_str().unwrap().to_owned())
            .collect();
        let mut data: Vec<Vec<f64>> = vec![Vec::new(); names.len()];
        for cell in spec["counts"].as_array().unwrap() {
            let levels: Vec<f64> =
                cell["levels"].as_array().unwrap().iter().map(|l| l.as_f64().unwrap()).collect();
            for _ in 0..cell["count"].as_u64().unwrap() {
                for (column, level) in data.iter_mut().zip(&levels) {
                    column.push(*level);
                }
            }
        }
        TabularData::from_f64_columns(
            names.iter().zip(&data).map(|(n, c)| (n.as_str(), c.as_slice())),
        )
        .unwrap()
    };
    let expected = cell_coordinate(cell);
    let inference = inference_of(cell.inference.as_str());
    let refute = refute_of(cell.validation.as_str());
    let accepted = cell.structure.as_str() == "accepted";
    let admg = |directed: &[(u32, u32)], bidirected: &[(u32, u32)]| {
        let mut g = Admg::with_variables(3);
        for &(a, b) in directed {
            g.insert_directed(nid(a), nid(b)).unwrap();
        }
        for &(a, b) in bidirected {
            g.insert_bidirected(nid(a), nid(b)).unwrap();
        }
        g
    };
    let counterfactual_query = |treatment: u32, outcome: u32| {
        CausalQuery::Counterfactual(CounterfactualQuery::new(
            vid(outcome),
            [Intervention::set(vid(treatment), Value::f64(1.0))],
        ))
    };
    let nested_query = |t: u32, m: u32, y: u32| {
        CausalQuery::NestedCounterfactual(
            NestedCounterfactualQuery::new(vid(t), vid(m), vid(y)).unwrap(),
        )
    };
    let static_pag = |n: u32, directed: &[(u32, u32)]| {
        let mut g = Pag::with_variables(n);
        for &(a, b) in directed {
            g.insert_directed(nid(a), nid(b)).unwrap();
        }
        g
    };
    let line_data = || {
        let x: Vec<f64> = (0..80).map(|i| f64::from(i) / 20.0 - 2.0).collect();
        let y: Vec<f64> = x.iter().map(|x| 1.0 + 2.0 * x).collect();
        TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap()
    };
    let gaussian_data = || {
        let z: Vec<f64> = (0..240_u32).map(|i| (f64::from(i) * 1.37).sin()).collect();
        let t: Vec<f64> =
            (0..240_u32).zip(&z).map(|(i, z)| 0.6 * z + (f64::from(i) * 0.91).cos()).collect();
        let y: Vec<f64> = (0..240_u32)
            .zip(t.iter().zip(&z))
            .map(|(i, (t, z))| 1.0 + 2.0 * t + z + 0.4 * (f64::from(i) * 2.3).sin())
            .collect();
        TabularData::from_f64_columns([
            ("z", z.as_slice()),
            ("t", t.as_slice()),
            ("y", y.as_slice()),
        ])
        .unwrap()
    };
    let (data, query) = match (cell.query.as_str(), class, cell.structure.as_str()) {
        ("Counterfactual", "Cpdag", "graph_posterior") => (line_data(), counterfactual_query(0, 1)),
        ("Counterfactual", "Dag", "graph_posterior") => (
            gaussian_data(),
            CausalQuery::Counterfactual(
                CounterfactualQuery::new(vid(2), [Intervention::set(vid(1), Value::f64(1.5))])
                    .with_control_level(0.0),
            ),
        ),
        ("Counterfactual", "Pag", _) => (table("side_path_chain"), counterfactual_query(1, 3)),
        ("Counterfactual", _, _) => (table("front_door"), counterfactual_query(0, 2)),
        ("NestedCounterfactualEffect", "Pag", _) => {
            (table("mediated_two_parents"), nested_query(2, 3, 4))
        }
        ("NestedCounterfactualEffect", "Cpdag", "graph_posterior") => {
            (table("front_door"), nested_query(0, 1, 2))
        }
        ("NestedCounterfactualEffect", "Cpdag", _) => {
            (table("two_mediators"), nested_query(0, 1, 3))
        }
        _ => (table("front_door"), nested_query(0, 1, 2)),
    };
    let builder = Study::tabular(data.clone())
        .query(query)
        .refute(refute)
        .inference(inference)
        .bootstrap_replicates(0);
    let a = [(0, 1), (0, 2), (1, 2)];
    let b = [(0, 2), (1, 2)];
    let builder = if cell.structure.as_str() == "graph_posterior" {
        let kind = match class {
            "Dag" => GraphPosteriorAtomKind::Dag,
            "Admg" => GraphPosteriorAtomKind::Admg,
            "TemporalAdmg" => GraphPosteriorAtomKind::TemporalAdmg,
            "Cpdag" => GraphPosteriorAtomKind::Cpdag,
            _ => GraphPosteriorAtomKind::Pag,
        };
        let edge_mask = |n: usize, edges: &[(usize, usize)]| {
            edges.iter().fold(0_u64, |m, &(x, z)| antecedent_discovery::set_edge(m, n, x, z, true))
        };
        let is_counterfactual = cell.query.as_str() == "Counterfactual";
        let (n, weights, masks): (usize, Vec<f64>, Vec<u64>) = match class {
            "Pag" if is_counterfactual => (
                4,
                vec![0.8, 0.2],
                vec![
                    edge_mask(4, &[(0, 1), (0, 2), (2, 3), (1, 3)]),
                    edge_mask(4, &[(1, 0), (0, 2), (2, 3), (1, 3)]),
                ],
            ),
            "Admg" | "TemporalAdmg" if is_counterfactual => (
                3,
                vec![0.5, 0.3, 0.2],
                vec![
                    antecedent_discovery::adjacency_mask_from_admg(&admg(
                        &[(0, 1), (1, 2)],
                        &[(0, 2)],
                    ))
                    .unwrap(),
                    antecedent_discovery::adjacency_mask_from_admg(&admg(&a, &[])).unwrap(),
                    edge_mask(3, &[(0, 1), (1, 2), (2, 0)]),
                ],
            ),
            "Cpdag" if is_counterfactual => {
                let mut line = Cpdag::with_variables(2);
                line.insert_undirected(nid(0), nid(1)).unwrap();
                (
                    2,
                    vec![1.0],
                    vec![antecedent_discovery::adjacency_mask_from_cpdag(&line).unwrap()],
                )
            }
            "Dag" if is_counterfactual => (
                3,
                vec![0.5, 0.3, 0.2],
                vec![
                    edge_mask(3, &a.map(|(x, z)| (x as usize, z as usize))),
                    edge_mask(3, &b.map(|(x, z)| (x as usize, z as usize))),
                    edge_mask(3, &[(0, 1), (1, 2), (2, 0)]),
                ],
            ),
            "Pag" => (
                5,
                vec![0.8, 0.2],
                vec![
                    edge_mask(5, &[(0, 2), (1, 3), (2, 3), (2, 4), (3, 4)]),
                    edge_mask(5, &[(2, 0), (1, 3), (2, 3), (2, 4), (3, 4)]),
                ],
            ),
            "Admg" | "TemporalAdmg" => (
                3,
                vec![0.5, 0.3, 0.2],
                vec![
                    antecedent_discovery::adjacency_mask_from_admg(&admg(&a, &[])).unwrap(),
                    antecedent_discovery::adjacency_mask_from_admg(&admg(&b, &[])).unwrap(),
                    edge_mask(3, &[(0, 1), (1, 2), (2, 0)]),
                ],
            ),
            "Cpdag" => {
                let mut da = Dag::with_variables(3);
                for (x, z) in a {
                    da.insert_directed(nid(x), nid(z)).unwrap();
                }
                let mut db = Dag::with_variables(3);
                for (x, z) in b {
                    db.insert_directed(nid(x), nid(z)).unwrap();
                }
                (
                    3,
                    vec![0.5, 0.3, 0.2],
                    vec![
                        antecedent_discovery::adjacency_mask_from_cpdag(&Cpdag::from_dag(&da))
                            .unwrap(),
                        antecedent_discovery::adjacency_mask_from_cpdag(&Cpdag::from_dag(&db))
                            .unwrap(),
                        edge_mask(3, &[(0, 1), (1, 2), (2, 0)]),
                    ],
                )
            }
            _ => (
                3,
                vec![0.5, 0.3, 0.2],
                vec![
                    edge_mask(3, &a.map(|(x, z)| (x as usize, z as usize))),
                    edge_mask(3, &b.map(|(x, z)| (x as usize, z as usize))),
                    edge_mask(3, &[(0, 1), (1, 2), (2, 0)]),
                ],
            ),
        };
        let gp = GraphPosterior::new(
            n,
            weights,
            masks,
            vec![0.0; n * n],
            vec![0.0; n * n],
            SamplingSummary {
                ess: 1.0,
                diagnostics: InferenceDiagnostics::analytic("cross_world_compiler"),
                rejected_invalid: 0,
            },
        )
        .unwrap()
        .with_atom_kind(kind);
        let gp = if class == "Pag" {
            let atoms = gp.n_graphs();
            gp.with_mark_masks(vec![0; atoms]).unwrap()
        } else {
            gp
        };
        builder.graph_posterior(gp)
    } else {
        match (class, cell.query.as_str()) {
            ("Admg", "Counterfactual") => {
                bind_graph(builder, admg(&[(0, 1), (1, 2)], &[(0, 2)]), accepted)
            }
            ("Admg", _) => bind_graph(builder, admg(&a, &[]), accepted),
            ("TemporalAdmg", "Counterfactual") => bind_graph(
                builder,
                TemporalAdmg::from_static_contemporaneous(&admg(&[(0, 1), (1, 2)], &[(0, 2)]))
                    .unwrap(),
                accepted,
            ),
            ("TemporalAdmg", _) => bind_graph(
                builder,
                TemporalAdmg::from_static_contemporaneous(&admg(&a, &[])).unwrap(),
                accepted,
            ),
            ("Pag", "Counterfactual") => {
                bind_graph(builder, static_pag(4, &[(0, 1), (0, 2), (2, 3), (1, 3)]), accepted)
            }
            ("Pag", _) => bind_graph(
                builder,
                static_pag(5, &[(0, 2), (1, 3), (2, 3), (2, 4), (3, 4)]),
                accepted,
            ),
            ("Cpdag", _) => {
                let mut g = Cpdag::with_variables(4);
                for (x, z) in [(0, 1), (0, 2), (1, 3), (2, 3)] {
                    g.insert_directed(nid(x), nid(z)).unwrap();
                }
                bind_graph(builder, g, accepted)
            }
            _ => bind_graph(
                builder,
                {
                    let mut d = Dag::with_variables(3);
                    for (x, z) in a {
                        d.insert_directed(nid(x), nid(z)).unwrap();
                    }
                    d
                },
                accepted,
            ),
        }
    };
    Some(Ok(CellSetup { expected, builder, data: CellData::Tabular(data) }))
}

fn bind_graph<G>(builder: StudyBuilder, graph: G, accepted: bool) -> StudyBuilder
where
    G: antecedent::IntoGraphInput + Into<AcceptedGraph>,
{
    if accepted { builder.graph(graph.into()) } else { builder.graph(graph) }
}

/// Cells that read the unrolled window of a stationary template (the temporal ADMG contrasts and
/// mediation, and the temporal PAG mediation) run on the exact-law series of the temporal window
/// fixture: the same series, templates and atoms the known-truth tests use.
#[allow(
    clippy::too_many_lines,
    reason = "one setup builds the series, the template or the posterior of every window cell"
)]
fn temporal_window_setup(cell: antecedent::SupportCell) -> Option<Result<CellSetup, String>> {
    use antecedent_discovery::{LagMask, TemporalAdmgAtom, with_lagged_edge};
    let class = cell.graph_class.as_str();
    let name = cell.query.as_str();
    let contrast = class == "TemporalAdmg"
        && matches!(
            name,
            "PulseEffect"
                | "SustainedEffect"
                | "TemporalConditionalPulse"
                | "TemporalConditionalSustained"
        );
    let mediation =
        name == "TemporalMediationEffect" && matches!(class, "TemporalAdmg" | "TemporalPag");
    if !(contrast || mediation) {
        return None;
    }
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/temporal_window_truth/expected.json"
    ))
    .expect("temporal window fixture");
    let expected = cell_coordinate(cell);
    let series = |section: &str, names: &[&str]| -> TimeSeriesData {
        let states: Vec<u32> = pin[section]["series"]
            .as_str()
            .unwrap()
            .chars()
            .map(|c| "0123456789abcdefghijklmnopqrstuv".find(c).unwrap() as u32)
            .collect();
        let columns: Vec<Vec<f64>> = (0..names.len())
            .map(|bit| states.iter().map(|state| f64::from((state >> bit) & 1)).collect())
            .collect();
        TimeSeriesData::from_f64_columns(
            names.iter().zip(&columns).map(|(n, c)| (*n, c.as_slice())),
            1,
        )
        .unwrap()
    };
    let lag = Lag::from_raw(1);
    let now = Lag::CONTEMPORANEOUS;
    let lagged = |entries: &[(usize, usize)], n: usize| {
        entries.iter().fold(LagMask::EMPTY, |word, &(from, to)| {
            with_lagged_edge(word, n, 1, from, to, true).unwrap()
        })
    };
    let contemporaneous = |edges: &[(usize, usize)], n: usize| {
        edges
            .iter()
            .fold(AdjacencyMask::EMPTY, |mask, &(from, to)| set_edge(mask, n, from, to, true))
    };
    let posterior = |weights: Vec<f64>,
                     atoms: Vec<TemporalAdmgAtom>,
                     n: usize,
                     kind: GraphPosteriorAtomKind| {
        let gp = GraphPosterior::from_atoms(
            n,
            weights,
            atoms.iter().map(|atom| atom.contemporaneous.clone()),
            vec![0.0; n * n],
            vec![0.0; n * n],
            SamplingSummary {
                ess: 1.0,
                diagnostics: InferenceDiagnostics::analytic("supported-compiler-temporal-window"),
                rejected_invalid: 0,
            },
        )
        .unwrap()
        .with_atom_kind(kind)
        .with_lagged_marginals(1, vec![0.0; n * n])
        .unwrap()
        .with_lag_masks(atoms.iter().map(|atom| atom.lagged_directed.clone()).collect::<Vec<_>>())
        .unwrap();
        if matches!(kind, GraphPosteriorAtomKind::TemporalAdmg) {
            gp.with_lag_bidirected_masks(
                atoms.iter().map(|atom| atom.lagged_bidirected.clone()).collect::<Vec<_>>(),
            )
            .unwrap()
        } else {
            gp
        }
    };
    let (data, causal_query) = if contrast {
        let base = TemporalEffectQuery::pulse(vid(0), vid(1), 1.0).with_horizon_steps(2);
        let query = match name {
            "PulseEffect" => base,
            "SustainedEffect" => base.with_policy(TemporalPolicy::sustained(0, 1)),
            "TemporalConditionalPulse" => base.with_effect_modifiers([vid(2)]),
            _ => base.with_policy(TemporalPolicy::sustained(0, 1)).with_effect_modifiers([vid(2)]),
        };
        (series("contrast", &["x", "y", "w"]), CausalQuery::TemporalEffect(query))
    } else {
        (
            series("mediation", &["c", "x", "w", "m", "y"]),
            CausalQuery::Mediation(MediationQuery::binary(
                vid(1),
                vid(4),
                [vid(3)],
                MediationContrast::NaturalIndirect,
            )),
        )
    };
    let builder = Study::series(data.clone())
        .query(causal_query)
        .refute(refute_of(cell.validation.as_str()))
        .inference(inference_of(cell.inference.as_str()))
        .bootstrap_replicates(0);
    let accepted = cell.structure.as_str() == "accepted";
    let builder = match cell.structure.as_str() {
        "graph_posterior" => {
            let gp = if contrast {
                let generating = TemporalAdmgAtom {
                    contemporaneous: contemporaneous(&[(0, 1), (2, 1)], 3),
                    lagged_directed: lagged(&[(1, 1)], 3),
                    lagged_bidirected: LagMask::EMPTY,
                };
                let no_effect = TemporalAdmgAtom {
                    contemporaneous: contemporaneous(&[(2, 1)], 3),
                    lagged_directed: lagged(&[(1, 1)], 3),
                    lagged_bidirected: LagMask::EMPTY,
                };
                let bow = TemporalAdmgAtom {
                    contemporaneous: contemporaneous(&[(0, 1), (2, 1)], 3),
                    lagged_directed: lagged(&[(1, 1), (0, 1)], 3),
                    lagged_bidirected: lagged(&[(0, 1)], 3),
                };
                posterior(
                    vec![0.5, 0.3, 0.2],
                    vec![generating, no_effect, bow],
                    3,
                    GraphPosteriorAtomKind::TemporalAdmg,
                )
            } else if class == "TemporalPag" {
                let edges = [(1, 3), (2, 3), (3, 4), (1, 4)];
                let visible = TemporalAdmgAtom {
                    contemporaneous: contemporaneous(&edges, 5),
                    lagged_directed: lagged(&[(0, 1)], 5),
                    lagged_bidirected: LagMask::EMPTY,
                };
                let invisible = TemporalAdmgAtom {
                    contemporaneous: contemporaneous(&edges, 5),
                    lagged_directed: LagMask::EMPTY,
                    lagged_bidirected: LagMask::EMPTY,
                };
                posterior(vec![0.7, 0.3], vec![visible, invisible], 5, GraphPosteriorAtomKind::Pag)
            } else {
                let edges = [(1, 3), (2, 3), (3, 4), (1, 4)];
                let generating = TemporalAdmgAtom {
                    contemporaneous: contemporaneous(&edges, 5),
                    lagged_directed: lagged(&[(0, 1)], 5),
                    lagged_bidirected: LagMask::EMPTY,
                };
                let inert = TemporalAdmgAtom {
                    contemporaneous: contemporaneous(&[(1, 3), (2, 3), (1, 4)], 5),
                    lagged_directed: lagged(&[(0, 1)], 5),
                    lagged_bidirected: LagMask::EMPTY,
                };
                let latent = TemporalAdmgAtom {
                    lagged_bidirected: lagged(&[(2, 3), (2, 4)], 5),
                    ..generating.clone()
                };
                posterior(
                    vec![0.5, 0.3, 0.2],
                    vec![generating, inert, latent],
                    5,
                    GraphPosteriorAtomKind::TemporalAdmg,
                )
            };
            builder.graph_posterior(gp)
        }
        "explicit" | "accepted" => {
            if contrast {
                let mut g = TemporalAdmg::empty();
                let y1 = g.add_lagged(vid(1), lag).unwrap();
                let x0 = g.add_lagged(vid(0), now).unwrap();
                let w0 = g.add_lagged(vid(2), now).unwrap();
                let y0 = g.add_lagged(vid(1), now).unwrap();
                for (from, to) in [(y1, y0), (w0, y0), (x0, y0)] {
                    g.insert_directed(from, to).unwrap();
                }
                bind_graph(builder, g, accepted)
            } else if class == "TemporalAdmg" {
                let mut g = TemporalAdmg::empty();
                let c1 = g.add_lagged(vid(0), lag).unwrap();
                let x0 = g.add_lagged(vid(1), now).unwrap();
                let w0 = g.add_lagged(vid(2), now).unwrap();
                let m0 = g.add_lagged(vid(3), now).unwrap();
                let y0 = g.add_lagged(vid(4), now).unwrap();
                for (from, to) in [(c1, x0), (x0, m0), (w0, m0), (m0, y0), (x0, y0)] {
                    g.insert_directed(from, to).unwrap();
                }
                bind_graph(builder, g, accepted)
            } else {
                let mut g = TemporalPag::empty();
                let c1 = g.add_lagged(vid(0), lag).unwrap();
                let x0 = g.add_lagged(vid(1), now).unwrap();
                let w0 = g.add_lagged(vid(2), now).unwrap();
                let m0 = g.add_lagged(vid(3), now).unwrap();
                let y0 = g.add_lagged(vid(4), now).unwrap();
                for (from, to) in [(c1, x0), (x0, m0), (w0, m0), (m0, y0), (x0, y0)] {
                    g.insert_directed(from, to).unwrap();
                }
                bind_graph(builder, g, accepted)
            }
        }
        other => return Some(Err(format!("{expected}: unhandled structure {other}"))),
    };
    Some(Ok(CellSetup { expected, builder, data: CellData::Series(data) }))
}

/// Newly admitted temporal transport and interference use aligned unit tables.
/// The temporal graph describes the selection diagram or the causal context of a fixed design.
fn temporal_design_setup(cell: antecedent::SupportCell) -> Option<CellSetup> {
    let class = cell.graph_class.as_str();
    let kind = match class {
        "TemporalDag" => GraphPosteriorAtomKind::Dag,
        "TemporalCpdag" => GraphPosteriorAtomKind::Cpdag,
        "TemporalPag" => GraphPosteriorAtomKind::Pag,
        _ => return None,
    };
    let transport = match cell.query.as_str() {
        "TransportQuery" => true,
        "InterferenceQuery" => false,
        _ => return None,
    };
    let data = if transport {
        TabularData::from_f64_columns([
            ("a", &[1.0, 0.0, 0.0, 0.0][..]),
            ("y", &[3.0, 1.0, 0.0, 0.0][..]),
            ("trial", &[1.0, 1.0, 0.0, 0.0][..]),
            ("s", &[0.5; 4][..]),
            ("e", &[0.5; 4][..]),
        ])
        .unwrap()
    } else if cell.structure.as_str() == "graph_posterior" {
        static_table(&[("y", 0), ("x", 1)])
    } else {
        static_table(&[("y", 0)])
    };
    let builder = Study::tabular(data.clone())
        .query(query_for(cell))
        .inference(inference_of(cell.inference.as_str()))
        .refute(refute_of(cell.validation.as_str()))
        .bootstrap_replicates(0);
    let n = data.schema().len();
    let endpoint = usize::from(transport);
    let builder = if cell.structure.as_str() == "graph_posterior" {
        let lag = with_lagged_edge(LagMask::EMPTY, n, 1, 0, endpoint, true).unwrap();
        let posterior = GraphPosterior::new(
            n,
            vec![1.0],
            vec![0_u64],
            vec![0.0; n * n],
            vec![0.0; n * n],
            SamplingSummary {
                ess: 1.0,
                diagnostics: InferenceDiagnostics::analytic("supported-compiler-temporal-design"),
                rejected_invalid: 0,
            },
        )
        .unwrap()
        .with_atom_kind(kind)
        .with_lagged_marginals(1, vec![0.0; n * n])
        .unwrap()
        .with_lag_masks([lag])
        .unwrap();
        builder.graph_posterior(posterior)
    } else {
        let accepted = cell.structure.as_str() == "accepted";
        macro_rules! diagram {
            ($graph:ty) => {{
                let mut graph = <$graph>::empty();
                let from = graph.add_lagged(vid(0), Lag::from_raw(1)).unwrap();
                if transport {
                    for column in 1..n {
                        graph.add_lagged(vid(column as u32), Lag::CONTEMPORANEOUS).unwrap();
                    }
                } else {
                    graph.add_lagged(vid(0), Lag::CONTEMPORANEOUS).unwrap();
                }
                graph.insert_directed(from, nid(1)).unwrap();
                bind_graph(builder, graph, accepted)
            }};
        }
        match class {
            "TemporalDag" => diagram!(TemporalDag),
            "TemporalCpdag" => diagram!(TemporalCpdag),
            "TemporalPag" => diagram!(TemporalPag),
            _ => unreachable!("checked above"),
        }
    };
    let builder = if transport {
        builder
            .selection_targets(Arc::from([]))
            .transport_trial(TransportTrialSpec {
                trial: vid(2),
                selection_probability: vid(3),
                treatment_probability: vid(4),
            })
            .sampling_design(DeclaredSamplingDesign::DependentTimeSeries)
            .score_dependence(ScoreDependence::NeweyWest { lag: 2 })
    } else {
        builder.interference(compiler_interference())
    };
    Some(CellSetup { expected: cell_coordinate(cell), builder, data: CellData::Tabular(data) })
}

fn compiler_interference() -> InterferenceSpec {
    let units = static_table(&[("y", 0)]);
    let n_units = 48usize;
    let edges: Vec<NetworkEdge> =
        (0..n_units).map(|i| NetworkEdge::new(i as u64, ((i + 1) % n_units) as u64, 1.0)).collect();
    let network = NetworkData::try_new(units, edges).expect("compiler fixture network");
    // The repeated 1100 pattern gives each own/neighbor pair positive support.
    let assignment: Arc<[bool]> = (0..n_units).map(|i| i % 4 < 2).collect();
    InterferenceSpec { network, assignment }
}

fn joint_validation_table() -> TabularData {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/codetermined_joint_level/expected.json"
    ))
    .unwrap();
    let mut columns = [vec![], vec![], vec![], vec![]];
    for cell in fixture["design"]["cells"].as_array().unwrap() {
        let at = |name| cell[name].as_f64().unwrap();
        let (z, t1, t2) = (at("z"), at("t1"), at("t2"));
        for _ in 0..cell["count"].as_u64().unwrap() {
            let y =
                0.2 + 0.4 * t1 + 0.3 * t2 + 0.2 * z + 0.01 * (0.31 * columns[0].len() as f64).sin();
            for (column, value) in columns.iter_mut().zip([z, t1, t2, y]) {
                column.push(value);
            }
        }
    }
    TabularData::from_f64_columns(
        ["z", "t1", "t2", "y"].into_iter().zip(columns.iter().map(Vec::as_slice)),
    )
    .unwrap()
}

#[allow(
    clippy::if_not_else,
    reason = "The order follows the independent fixture cases, with their matching oracle first."
)]
#[allow(
    clippy::too_many_lines,
    reason = "one arm per support-matrix cell maps the cell to its builder setup"
)]
pub(crate) fn cell_setup(cell: antecedent::SupportCell) -> Result<CellSetup, String> {
    if let Some(setup) = temporal_design_setup(cell) {
        return Ok(setup);
    }
    if cell.graph_class.as_str() == "TemporalAdmg"
        && matches!(cell.structure.as_str(), "explicit" | "accepted")
    {
        let case = match cell.query.as_str() {
            "PointDerivative" => Some("point"),
            "Elasticity" => Some("elasticity"),
            "SemiElasticity" => Some("semi_treatment"),
            "AverageDerivative" => Some("average"),
            "DirectionalDerivative" => Some("directional"),
            "ResponseJacobian" => Some("jacobian"),
            _ => None,
        };
        if let Some(case) = case {
            let pin = temporal_admg_compiler_fixture::fixture();
            let at = temporal_admg_compiler_fixture::number(&pin, "at");
            let functional = temporal_admg_compiler_fixture::cases(&pin, at)
                .into_iter()
                .find(|(name, _, _)| *name == case)
                .expect("known temporal derivative fixture")
                .1;
            let data = temporal_admg_compiler_fixture::series();
            let builder = temporal_admg_compiler_fixture::study(
                &data,
                &functional,
                cell.structure.as_str() == "accepted",
                inference_of(cell.inference.as_str()),
                refute_of(cell.validation.as_str()),
            );
            return Ok(CellSetup {
                expected: cell_coordinate(cell),
                builder,
                data: CellData::Series(data),
            });
        }
    }
    if let Some(setup) = mixture_setup(cell) {
        return setup;
    }
    if let Some(setup) = cross_world_setup(cell) {
        return setup;
    }
    if let Some(setup) = temporal_window_setup(cell) {
        return setup;
    }
    let expected = cell_coordinate(cell);
    let query = query_for(cell);
    let n = n_vars(cell);
    let series = needs_series(cell);
    let inference = if cell.inference.as_str() == "Bayesian"
        && matches!(
            cell.query.as_str(),
            "AverageDerivative"
                | "PointDerivative"
                | "Elasticity"
                | "SemiElasticity"
                | "DirectionalDerivative"
                | "ResponseJacobian"
        ) {
        InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(8))
    } else {
        inference_of(cell.inference.as_str())
    };
    let refute = refute_of(cell.validation.as_str());

    let (mut builder, data) = if uses_identified_temporal_pag(cell) {
        let pin = identified_pag_pin();
        let series = identified_pag_series(&pin);
        (Study::series(series.clone()), CellData::Series(series))
    } else if series {
        let names: Vec<&str> = if cell.graph_class.as_str() == "TemporalPag"
            && cell.structure.as_str() != "graph_posterior"
            && !uses_identified_temporal_pag(cell)
        {
            vec!["t", "m", "y", "r"]
        } else {
            match n {
                2 => vec!["x", "y"],
                3 => vec!["t", "m", "y"],
                _ => vec!["x", "y", "z", "w"][..n as usize].to_vec(),
            }
        };
        let series = if cell.query.as_str() == "TemporalMediationEffect" {
            temporal_mediation_series()
        } else {
            series_from(&names)
        };
        (Study::series(series.clone()), CellData::Series(series))
    } else {
        let table = if cell.query.as_str() == "NestedCounterfactualEffect" {
            let x: Vec<f64> = (0..300).map(|i| (f64::from(i) * 0.37).sin()).collect();
            let m: Vec<f64> =
                x.iter().enumerate().map(|(i, x)| 0.8 * x + (i as f64 * 0.91).cos()).collect();
            let y: Vec<f64> = x
                .iter()
                .zip(&m)
                .enumerate()
                .map(|(i, (x, m))| 1.7 * x + 4.0 * m + (i as f64 * 0.23).sin() * 0.01)
                .collect();
            TabularData::from_f64_columns([
                ("x", x.as_slice()),
                ("m", m.as_slice()),
                ("y", y.as_slice()),
            ])
            .unwrap()
        } else if uses_pag_response_curve(cell) {
            pag_response_curve_fixture().0
        } else if uses_pag_envelope(cell) {
            pag_envelope_fixture().0
        } else if cell.graph_class.as_str() == "CoDetermined"
            && cell.query.as_str() == "InterventionResponse"
        {
            if cell.validation.as_str() != "none" {
                joint_validation_table()
            } else {
                let n = 48usize;
                let z: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
                let t1: Vec<f64> = (0..n).map(|i| (i / 2 % 2) as f64).collect();
                let t2: Vec<f64> = (0..n).map(|i| (i / 4 % 2) as f64).collect();
                let y: Vec<f64> = (0..n)
                    .map(|i| 0.4 * t1[i] + 0.3 * t2[i] + 0.2 * z[i] + 0.05 * (i as f64 * 0.1).sin())
                    .collect();
                TabularData::from_f64_columns([
                    ("z", z.as_slice()),
                    ("t1", t1.as_slice()),
                    ("t2", t2.as_slice()),
                    ("y", y.as_slice()),
                ])
                .unwrap()
            }
        } else if cell.graph_class.as_str() == "CoDetermined" {
            binary_treatment_table(&[("t", 0), ("y", 1), ("z", 2), ("u", 3)])
        } else if cell.graph_class.as_str() == "Unknown" {
            binary_treatment_table(&[("t", 0), ("y", 1), ("era", 2), ("m", 3)])
        } else if cell.query.as_str() == "TransportQuery" {
            let n = 48usize;
            let a: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
            let trial: Vec<f64> = (0..n).map(|i| if i < n / 2 { 1.0 } else { 0.0 }).collect();
            let s: Vec<f64> = (0..n).map(|_| 0.4).collect();
            let e: Vec<f64> = (0..n).map(|_| 0.5).collect();
            let y: Vec<f64> = (0..n).map(|i| 0.2 + 0.8 * a[i] + 0.1 * trial[i]).collect();
            TabularData::from_f64_columns([
                ("a", a.as_slice()),
                ("y", y.as_slice()),
                ("trial", trial.as_slice()),
                ("s", s.as_slice()),
                ("e", e.as_slice()),
            ])
            .unwrap()
        } else if cell.query.as_str() == "InterferenceQuery" {
            static_table(&[("y", 0), ("x", 1)])
        } else if matches!(
            cell.query.as_str(),
            "MediationEffect" | "PathSpecificEffect" | "InterventionalDistribution"
        ) && cell.graph_class.as_str() == "Pag"
            && cell.structure.as_str() != "graph_posterior"
        {
            // The treatment and the mediator each need a parent for their edges to be visible.
            discrete_joint_table(&["t", "m", "y", "c", "w"])
        } else if cell.query.as_str() == "InterventionalDistribution"
            || (matches!(
                cell.query.as_str(),
                "AverageEffect" | "ResponseCurve" | "InterventionResponse"
            ) && matches!(cell.graph_class.as_str(), "Admg" | "TemporalAdmg"))
            || (cell.query.as_str() == "ConditionalEffect"
                && matches!(cell.graph_class.as_str(), "Admg" | "TemporalAdmg"))
        {
            if cell.query.as_str() == "ResponseCurve"
                && cell.structure.as_str() == "graph_posterior"
            {
                // A treatment independent of the outcome in every cell leaves a permuted
                // treatment's refit identical to the data: the placebo has no spread.
                dependent_joint_table(&["t", "y", "z"][..n.min(3) as usize])
            } else {
                discrete_joint_table(&["t", "y", "z"][..n.min(3) as usize])
            }
        } else if matches!(
            cell.query.as_str(),
            "AverageDerivative"
                | "PointDerivative"
                | "Elasticity"
                | "SemiElasticity"
                | "DirectionalDerivative"
                | "ResponseJacobian"
        ) {
            if cell.graph_class.as_str() == "Pag" && cell.structure.as_str() != "graph_posterior" {
                static_table(&[("a", 0), ("b", 1), ("y", 2), ("v", 3), ("r", 4)])
            } else {
                static_table(&[("a", 0), ("b", 1), ("y", 2), ("v", 3)])
            }
        } else if cell.query.as_str() == "MediationEffect"
            && cell.graph_class.as_str() == "Pag"
            && cell.structure.as_str() != "graph_posterior"
        {
            // The treatment and the mediator each need a parent for their edges to be visible.
            discrete_joint_table(&["t", "m", "y", "c", "w"])
        } else if matches!(cell.query.as_str(), "MediationEffect" | "PathSpecificEffect") {
            discrete_joint_table(&["t", "m", "y"])
        } else if matches!(
            cell.query.as_str(),
            "AverageEffect" | "ConditionalEffect" | "MediationEffect"
        ) {
            binary_treatment_table(&[("t", 0), ("y", 1), ("z", 2)])
        } else {
            static_table(&[("t", 0), ("y", 1), ("z", 2)])
        };
        (Study::tabular(table.clone()), CellData::Tabular(table))
    };

    builder = builder.query(query).refute(refute).inference(inference).bootstrap_replicates(0);

    builder = match cell.structure.as_str() {
        "graph_posterior" => {
            let gp = if series {
                if cell.query.as_str() == "TemporalMediationEffect"
                    && matches!(cell.graph_class.as_str(), "TemporalCpdag" | "TemporalPag")
                {
                    temporal_gp(n as usize)
                } else if cell.graph_class.as_str() == "TemporalPag" && is_attribution(cell) {
                    attribution_temporal_pag_gp(n as usize)
                } else if matches!(cell.graph_class.as_str(), "TemporalCpdag" | "TemporalPag") {
                    if point_family_query(cell) {
                        point_family_gp(n as usize, cell.graph_class.as_str() == "TemporalPag")
                    } else {
                        temporal_class_gp(n as usize)
                    }
                } else if cell.graph_class.as_str() == "TemporalDag"
                    && matches!(
                        cell.query.as_str(),
                        "AverageDerivative"
                            | "PointDerivative"
                            | "Elasticity"
                            | "SemiElasticity"
                            | "DirectionalDerivative"
                            | "ResponseJacobian"
                    )
                {
                    point_family_gp(n as usize, false)
                } else {
                    temporal_gp(n as usize)
                }
            } else if cell.query.as_str() == "ConditionalEffect"
                && matches!(cell.graph_class.as_str(), "Admg" | "TemporalAdmg")
            {
                conditional_admg_gp()
            } else if cell.query.as_str() == "ResponseCurve"
                && matches!(cell.graph_class.as_str(), "Admg" | "TemporalAdmg")
                && cell.validation.as_str() != "none"
            {
                frontdoor_curve_gp()
            } else {
                static_gp(n as usize)
            };
            let gp = match cell.graph_class.as_str() {
                "Cpdag" | "TemporalCpdag" => gp.with_atom_kind(GraphPosteriorAtomKind::Cpdag),
                "Pag" | "TemporalPag" => gp.with_atom_kind(GraphPosteriorAtomKind::Pag),
                "Admg" => gp.with_atom_kind(GraphPosteriorAtomKind::Admg),
                "TemporalAdmg" => gp.with_atom_kind(GraphPosteriorAtomKind::TemporalAdmg),
                _ => gp,
            };
            builder.graph_posterior(gp)
        }
        "explicit" | "accepted" => {
            let accepted = cell.structure.as_str() == "accepted";
            match cell.graph_class.as_str() {
                "Dag" => {
                    let g = dag_for(cell, n);
                    if accepted { builder.graph(AcceptedGraph::from(g)) } else { builder.graph(g) }
                }
                "Admg" => {
                    let g = match cell.query.as_str() {
                        "TransportQuery" => transport_admg(),
                        "InterferenceQuery" => Admg::with_variables(2),
                        "MediationEffect" | "PathSpecificEffect" | "InterventionalDistribution" => {
                            mediation_admg()
                        }
                        _ if point_family_query(cell) => derivative_admg(),
                        _ => confounder_admg(),
                    };
                    if accepted { builder.graph(AcceptedGraph::from(g)) } else { builder.graph(g) }
                }
                "TemporalAdmg" => {
                    let g = TemporalAdmg::from_static_contemporaneous(&match cell.query.as_str() {
                        "TransportQuery" => transport_admg(),
                        "InterferenceQuery" => Admg::with_variables(2),
                        "MediationEffect" | "PathSpecificEffect" | "InterventionalDistribution" => {
                            mediation_admg()
                        }
                        "AverageDerivative"
                        | "PointDerivative"
                        | "Elasticity"
                        | "SemiElasticity"
                        | "DirectionalDerivative"
                        | "ResponseJacobian" => derivative_admg(),
                        _ => confounder_admg(),
                    })
                    .map_err(|e| format!("{expected}: {e}"))?;
                    if accepted { builder.graph(AcceptedGraph::from(g)) } else { builder.graph(g) }
                }
                "Cpdag" => {
                    let g = Cpdag::from_dag(&dag_for(cell, n));
                    if accepted { builder.graph(AcceptedGraph::from(g)) } else { builder.graph(g) }
                }
                "Pag" => {
                    let g = if matches!(
                        cell.query.as_str(),
                        "MediationEffect" | "PathSpecificEffect" | "InterventionalDistribution"
                    ) && cell.structure.as_str() != "graph_posterior"
                    {
                        visible_mediation_static_pag()
                    } else if uses_pag_response_curve(cell) {
                        pag_response_curve_fixture().1
                    } else if uses_pag_envelope(cell) {
                        pag_envelope_fixture().1
                    } else if cell.structure.as_str() != "graph_posterior"
                        && matches!(
                            cell.query.as_str(),
                            "AverageDerivative"
                                | "PointDerivative"
                                | "Elasticity"
                                | "SemiElasticity"
                                | "DirectionalDerivative"
                                | "ResponseJacobian"
                        )
                    {
                        derivative_pag()
                    } else if is_attribution(cell) && cell.structure.as_str() != "graph_posterior" {
                        attribution_pag(n)
                    } else {
                        pag_from_dag(&dag_for(cell, n))
                    };
                    if accepted { builder.graph(AcceptedGraph::from(g)) } else { builder.graph(g) }
                }
                "TemporalDag" => {
                    let g = temporal_dag(n);
                    if accepted { builder.graph(AcceptedGraph::from(g)) } else { builder.graph(g) }
                }
                "TemporalCpdag" => {
                    let g = TemporalCpdag::from_temporal_dag(&temporal_dag(n));
                    if accepted { builder.graph(AcceptedGraph::from(g)) } else { builder.graph(g) }
                }
                "TemporalPag" => {
                    let g = if is_attribution(cell) {
                        attribution_temporal_pag()
                    } else if uses_identified_temporal_pag(cell) {
                        identified_pag(&identified_pag_pin())
                    } else {
                        visible_mediation_pag()
                    };
                    if accepted { builder.graph(AcceptedGraph::from(g)) } else { builder.graph(g) }
                }
                "CoDetermined" => {
                    let background = if cell.query.as_str() == "InterventionResponse" {
                        TieredBackground::from_named(
                            static_table(&[("z", 0), ("t1", 1), ("t2", 2), ("y", 3)]).schema(),
                            &[vec!["z"], vec!["t1", "t2"], vec!["y"]],
                            WithinTier::CoDetermined,
                        )
                    } else {
                        TieredBackground::from_named(
                            static_table(&[("t", 0), ("y", 1), ("z", 2), ("u", 3)]).schema(),
                            &[vec!["z", "u"], vec!["t"], vec!["y"]],
                            WithinTier::CoDetermined,
                        )
                    }
                    .map_err(|e| format!("{expected}: {e}"))?;
                    builder.tiered_background(background).map_err(|e| format!("{expected}: {e}"))?
                }
                "Unknown" => {
                    let background = TieredBackground::from_named(
                        static_table(&[("t", 0), ("y", 1), ("era", 2), ("m", 3)]).schema(),
                        &[vec!["era"], vec!["t", "m"], vec!["y"]],
                        WithinTier::Unknown,
                    )
                    .map_err(|e| format!("{expected}: {e}"))?;
                    builder.tiered_background(background).map_err(|e| format!("{expected}: {e}"))?
                }
                other => return Err(format!("{expected}: unhandled graph class {other}")),
            }
        }
        other => return Err(format!("{expected}: unhandled structure {other}")),
    };

    if cell.query.as_str() == "PathSpecificEffect"
        && !matches!(cell.graph_class.as_str(), "TemporalDag" | "TemporalCpdag" | "TemporalPag")
    {
        builder = builder
            .identifier(IdentifierId::PathSpecificNatural)
            .estimator(EstimatorId::FunctionalEffect);
    }
    if cell.query.as_str() == "InterventionalDistribution"
        && !matches!(cell.graph_class.as_str(), "TemporalDag" | "TemporalCpdag" | "TemporalPag")
    {
        builder = builder
            .identifier(IdentifierId::GeneralId)
            .estimator(EstimatorId::FunctionalDistribution);
    }
    if (matches!(cell.query.as_str(), "AverageEffect" | "ResponseCurve" | "InterventionResponse")
        && matches!(cell.graph_class.as_str(), "Admg" | "TemporalAdmg"))
        || (cell.query.as_str() == "ConditionalEffect" && cell.graph_class.as_str() == "Admg")
    {
        builder =
            builder.identifier(IdentifierId::GeneralId).estimator(EstimatorId::FunctionalEffect);
    }
    if matches!(
        cell.query.as_str(),
        "PointDerivative"
            | "Elasticity"
            | "SemiElasticity"
            | "DirectionalDerivative"
            | "ResponseJacobian"
            | "AverageDerivative"
    ) {
        builder = builder.response_options(ContinuousResponseOptions {
            bandwidth: Some(0.35),
            ..ContinuousResponseOptions::default()
        });
    }

    if cell.query.as_str() == "TransportQuery" {
        builder = builder.selection_targets(Arc::from([])).transport_trial(TransportTrialSpec {
            trial: vid(2),
            selection_probability: vid(3),
            treatment_probability: vid(4),
        });
        if cell.graph_class.as_str() == "TemporalAdmg" {
            builder = builder.estimator(if cell.inference.as_str() == "Bayesian" {
                EstimatorId::TransportTrialBayesianBootstrap
            } else {
                EstimatorId::TransportTrialIpw
            });
        }
    }
    if cell.query.as_str() == "InterferenceQuery" {
        builder = builder.interference(compiler_interference());
    }
    // Generate the first route entry with the same estimator as its unvalidated tier cell.
    // Once the entry exists, the ordinary public defaults select that estimator.
    if cell.query.as_str() == "AverageEffect"
        && cell.inference.as_str() == "Frequentist"
        && cell.validation.as_str() != "none"
        && antecedent::support::supported_route_estimator(cell).is_none()
    {
        let estimator = match cell.graph_class.as_str() {
            "CoDetermined" => Some(EstimatorId::Aipw),
            "Unknown" => Some(EstimatorId::LinearAdjustmentAte),
            _ => None,
        };
        if let Some(estimator) = estimator {
            builder = builder.estimator(estimator);
        }
    }

    Ok(CellSetup { expected, builder, data })
}

fn inspect_setup(setup: &CellSetup) -> Result<antecedent::CausalContract, String> {
    let expected = &setup.expected;
    let inspected =
        setup.builder.clone().inspect().map_err(|e| format!("{expected}: inspect {e}"))?;
    if inspected.support_status != Some(CellStatus::Supported) {
        return Err(format!("{expected}: support_status={:?}", inspected.support_status));
    }
    match &inspected.reasoning.identification {
        SlotAvailability::Unavailable { .. } => {}
        other => return Err(format!("{expected}: identification was {other:?}")),
    }
    match &inspected.reasoning.support {
        SlotAvailability::Available(slot) => {
            let got = slot.matrix_coordinate.as_deref().unwrap_or("");
            if got != expected {
                return Err(format!("{expected}: inspect published {got}"));
            }
        }
        other => return Err(format!("{expected}: support slot {other:?}")),
    }
    Ok(inspected)
}

/// The identifier and estimator a supported cell's execution ran, as recorded on its
/// logical plan (`-` when the plan names none).
struct Route {
    coordinate: String,
    identifier: String,
    estimator: String,
    lowering: String,
}

#[allow(
    clippy::nonminimal_bool,
    clippy::too_many_lines,
    reason = "the bounded reference fixture preserves its exact calculations and local structure"
)]
fn consume_setup(setup: CellSetup) -> Result<Route, String> {
    let expected = setup.expected.clone();
    inspect_setup(&setup)?;
    let ctx = ExecutionContext::for_tests(1);
    let built = setup.builder.build().map_err(|e| format!("{expected}: build {e}"))?;
    let prepared = built.prepare(&ctx).map_err(|e| format!("{expected}: prepare {e}"))?;
    let lowered = prepared
        .plan()
        .lowered()
        .ok_or_else(|| format!("{expected}: compile attached no lowered program"))?;
    let lowering = lowered.route().to_owned();
    // Only a graph posterior may defer, and only the named per-atom operations of an atom
    // answered by the executor of its own structure.
    let deferred = lowered.depth().deferred_operations();
    if lowered.depth() != antecedent::planner::lowered::LoweringDepth::Complete
        && !(lowering.starts_with("GraphPosterior") && deferred.is_some_and(|ops| !ops.is_empty()))
    {
        return Err(format!("{expected}: {lowering} did not lower every layer"));
    }
    let lowered_identity = lowered.identity();
    let view = prepared.plan_view().map_err(|e| format!("{expected}: plan view {e}"))?;
    if view.identity() != lowered_identity || view.route().as_str() != lowering {
        return Err(format!("{expected}: the plan view does not read the lowered program"));
    }
    if view.stage() != antecedent::planner::PlanStage::Prepared || view.operation().is_none() {
        return Err(format!("{expected}: the prepared plan view names no retained operation"));
    }
    let contract = prepared.contract().map_err(|e| format!("{expected}: contract {e}"))?;
    let preview = prepared
        .preview_transform(TransformIntent::CompatibleDataReplace)
        .map_err(|e| format!("{expected}: preview {e}"))?;
    if preview.refused {
        return Err(format!("{expected}: compatible-data preview refused"));
    }
    if !contract.identities.program.is_some_and(|program| preview.binds_program(program)) {
        return Err(format!("{expected}: preview unbound from program"));
    }
    let result = match &setup.data {
        CellData::Tabular(data) => prepared.estimate(data, &ctx),
        CellData::Series(data) => prepared.estimate_series(data, &ctx),
    }
    .map_err(|e| format!("{expected}: execute {e}"))?;
    if result.lowered_program_identity() != Some(lowered_identity) {
        return Err(format!("{expected}: execution did not dispatch the plan's lowered program"));
    }
    let claim = result.claim(&contract, &ctx).map_err(|e| format!("{expected}: claim {e}"))?;
    if claim.identities.program != contract.identities.program
        || claim.identities.target != contract.identities.target
    {
        return Err(format!("{expected}: claim identities drifted"));
    }
    if Some(claim.claim_id) == contract.identities.program {
        return Err(format!("{expected}: claim identity collapsed onto program identity"));
    }
    // A partially identified answer must carry its bounds. `mixture` is the
    // kind a claim takes when it withholds the scalar and publishes no
    // identified set, which leaves a consumer with neither.
    if claim.kind == antecedent_contract::ClaimKind::Mixture {
        return Err(format!("{expected}: partial claim carries no identified set"));
    }
    let bytes = prepared
        .encode_contracted_result(&result, &expected, &ctx)
        .map_err(|e| format!("{expected}: encode {e}"))?;
    let consumed =
        replay_analysis_result(&bytes).map_err(|e| format!("{expected}: consume {e}"))?;
    // Compact exports do not carry the source needed to independently replay
    // refutations. Check that limitation separately without upgrading the
    // original consumer's acceptance or ignoring any other dependency.
    let mut without_refutation_replay = consumed.clone();
    let other_dependencies: Vec<_> = consumed
        .acceptance
        .unresolved
        .iter()
        .filter(|reason| {
            !matches!(
                reason.as_ref(),
                "dependencies.refutation_replay" | "dependencies.scoped_refutation_replay"
            )
        })
        .cloned()
        .collect();
    let has_refutation_replay = other_dependencies.len() != consumed.acceptance.unresolved.len();
    if has_refutation_replay
        && (consumed.body.refutations.is_empty()
            || consumed.acceptance.accepts_as_replayed_program()
            || !consumed.acceptance.recognized
            || !consumed.acceptance.claim_present
            || consumed.contract.is_none())
    {
        return Err(format!("{expected}: inconsistent refutation replay dependency"));
    }
    // The estimand-criterion check covers the marginal average effect on a DAG only; any
    // other target or graph class leaves it unevaluated by a consumer holding the bytes. The
    // source evidence resolves it by re-running the original estimation, so it never stands
    // alone as the reason a contract is not a replayed program. Every other dependency is
    // still checked below.
    let had_criterion_dependency = other_dependencies
        .iter()
        .any(|reason| reason.as_ref() == "dependencies.identification_estimand_criterion")
        && consumed.acceptance.recognized
        && consumed.contract.is_some();
    without_refutation_replay.acceptance.unresolved = other_dependencies
        .into_iter()
        .filter(|reason| reason.as_ref() != "dependencies.identification_estimand_criterion")
        .collect();
    let other_dependencies_resolved = without_refutation_replay.acceptance.unresolved.is_empty();
    if !consumed.acceptance.accepts_as_replayed_program()
        && !((has_refutation_replay || had_criterion_dependency) && other_dependencies_resolved)
        && !sealed_checked_operation_dependency_only(&without_refutation_replay)
        && !functional_effect_replay_dependency_only(&without_refutation_replay)
        && !linear_replay_dependency_only(&without_refutation_replay)
        && !bayesian_distribution_replay_dependency_only(&without_refutation_replay)
        && !class_distribution_replay_dependency_only(&without_refutation_replay)
        && !graph_posterior_distribution_replay_dependency_only(&without_refutation_replay)
        && !combined_checked_and_family_replay_dependencies(&without_refutation_replay)
    {
        return Err(format!(
            "{expected}: consume did not accept a verified program: {:?}",
            consumed.acceptance.unresolved
        ));
    }
    let plan = &result.logical_plan;
    Ok(Route {
        coordinate: expected,
        identifier: plan.identifier.as_deref().unwrap_or("-").to_owned(),
        estimator: plan.estimator.as_deref().unwrap_or("-").to_owned(),
        lowering,
    })
}

const ROUTES: &str = "assurance/support/supported_routes.toml";

/// `assurance/support/supported_routes.toml` as the executions produce it.
fn render_routes(routes: &[Route]) -> String {
    let mut out = String::from(concat!(
        "# Generated by crates/antecedent/tests/supported_compiler.rs\n",
        "# (regenerate_supported_routes): the identifier and estimator each supported\n",
        "# cell's execution recorded on its logical plan, and the route cell its lowered\n",
        "# program was compiled for. Each route's compiler_path_* test fails when its cells\n",
        "# run another route; regenerate with\n",
        "#   cargo test -p antecedent --test supported_compiler -- --ignored --exact \\\n",
        "#     regenerate_supported_routes\n",
        "# then python3 scripts/generate_supported_route_tests.py.\n",
        "# scripts/generate_support_matrix_docs.py joins these component ids to the parity\n",
        "# rows whose external oracles exercise them.\n",
    ));
    for route in routes {
        let _ = write!(
            out,
            "\n[[route]]\ncoordinate = \"{}\"\nidentifier = \"{}\"\nestimator = \"{}\"\nlowering = \"{}\"\n",
            route.coordinate, route.identifier, route.estimator, route.lowering
        );
    }
    out
}

/// `cases.iter().map(run)` on scoped threads, one per available core, results in input order.
/// The first panic is re-raised with its original payload.
pub(crate) fn parallel_map<T: Sync, R: Send>(cases: &[T], run: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<R>>> =
        cases.iter().map(|_| std::sync::Mutex::new(None)).collect();
    let workers = std::thread::available_parallelism().map_or(1, usize::from).min(cases.len());
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                antecedent::support::caller_thread()
                    .spawn_scoped(scope, || {
                        loop {
                            let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(case) = cases.get(index) else { break };
                            *slots[index].lock().unwrap() = Some(run(case));
                        }
                    })
                    .unwrap()
            })
            .collect();
        let mut first = None;
        for handle in handles {
            if let Err(payload) = handle.join() {
                first.get_or_insert(payload);
            }
        }
        if let Some(payload) = first {
            std::panic::resume_unwind(payload);
        }
    });
    slots.into_iter().map(|slot| slot.into_inner().unwrap().expect("every case ran")).collect()
}

/// The committed route file as `(coordinate, identifier, estimator, lowering)` rows.
fn committed_routes() -> Vec<Route> {
    let path = std::path::PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../..")
    .join(ROUTES);
    let text = std::fs::read_to_string(&path).expect("read the committed supported routes");
    let field = |line: &str, key: &str| {
        line.strip_prefix(key)
            .and_then(|rest| rest.strip_prefix(" = \""))
            .and_then(|rest| rest.strip_suffix('"'))
            .map(str::to_owned)
    };
    let mut routes = Vec::new();
    for block in text.split("[[route]]").skip(1) {
        let mut route = Route {
            coordinate: String::new(),
            identifier: String::new(),
            estimator: String::new(),
            lowering: String::new(),
        };
        for line in block.lines() {
            if let Some(v) = field(line, "coordinate") {
                route.coordinate = v;
            } else if let Some(v) = field(line, "identifier") {
                route.identifier = v;
            } else if let Some(v) = field(line, "estimator") {
                route.estimator = v;
            } else if let Some(v) = field(line, "lowering") {
                route.lowering = v;
            }
        }
        routes.push(route);
    }
    routes
}

/// The supported cells the committed route file assigns to one route, in inventory order.
fn route_cells(identifier: &str, estimator: &str, lowering: &str) -> Vec<antecedent::SupportCell> {
    let wanted: std::collections::BTreeSet<String> = committed_routes()
        .into_iter()
        .filter(|r| {
            r.identifier == identifier && r.estimator == estimator && r.lowering == lowering
        })
        .map(|r| r.coordinate)
        .collect();
    let cells: Vec<_> =
        supported_cells().filter(|cell| wanted.contains(&cell_coordinate(*cell))).collect();
    assert!(
        !cells.is_empty(),
        "{ROUTES} assigns no supported cell to {identifier} / {estimator} / {lowering}"
    );
    assert_eq!(
        cells.len(),
        wanted.len(),
        "{ROUTES} names cells of this route that are not supported"
    );
    cells
}

/// Every supported cell of one route completes inspect→preview→execute→claim→consume and runs
/// the identifier, estimator and lowering the committed route file records for it.
fn route_completes_the_compiler_path(identifier: &str, estimator: &str, lowering: &str) {
    let cells = route_cells(identifier, estimator, lowering);
    let mut failures = Vec::new();
    for (cell, outcome) in
        cells.iter().zip(parallel_map(&cells, |&cell| cell_setup(cell).and_then(consume_setup)))
    {
        match outcome {
            Ok(route)
                if route.identifier == identifier
                    && route.estimator == estimator
                    && route.lowering == lowering =>
            {
                antecedent::evidence_unit!(
                    "matrix",
                    &antecedent::support::UnitRef::Matrix(*cell).record_id()
                );
            }
            Ok(route) => failures.push(format!(
                "{}: ran {} / {} / {}; {ROUTES} records {identifier} / {estimator} / {lowering} \
                 (regenerate_supported_routes rewrites it)",
                route.coordinate, route.identifier, route.estimator, route.lowering
            )),
            Err(err) => failures.push(err),
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} cells did not finish inspect→preview→execute→claim→consume:\n{}",
        failures.len(),
        cells.len(),
        failures.join("\n")
    );
}

/// Every supported cell completes the compiler path: each one is assigned to exactly one route
/// in the committed route file, and every route of that file has its own `compiler_path_*`
/// test below, which executes its cells. A route's record then binds only the code its own
/// cells run, so a change to one route re-owes that route's tests alone.
#[test]
fn every_supported_cell_completes_the_compiler_path() {
    let supported: std::collections::BTreeSet<String> =
        supported_cells().map(cell_coordinate).collect();
    let routes = committed_routes();
    let assigned: std::collections::BTreeSet<String> =
        routes.iter().map(|r| r.coordinate.clone()).collect();
    assert_eq!(assigned.len(), routes.len(), "{ROUTES} assigns a cell more than once");
    assert!(
        supported.is_subset(&assigned),
        "{ROUTES} does not assign every published supported cell; run \
         regenerate_supported_routes, then scripts/generate_supported_route_tests.py"
    );
    let committed: std::collections::BTreeSet<(&str, &str, &str)> = routes
        .iter()
        .map(|r| (r.identifier.as_str(), r.estimator.as_str(), r.lowering.as_str()))
        .collect();
    let tested: std::collections::BTreeSet<(&str, &str, &str)> =
        ROUTE_TESTS.iter().copied().collect();
    assert_eq!(tested.len(), ROUTE_TESTS.len(), "a route has two generated tests");
    assert!(
        committed == tested,
        "the generated route tests do not match {ROUTES}; run \
         scripts/generate_supported_route_tests.py"
    );
}

/// Executes every supported cell and rewrites the committed route file from what each ran.
/// To refresh selected cells, set `ANTECEDENT_ROUTE_COORDINATES` to a file with one coordinate
/// per line. A selected run records its successful cells even if others fail, so a retry only
/// needs the remaining cells. This also accepts compile recipes awaiting release evidence.
#[test]
#[ignore = "writes assurance/support/supported_routes.toml from every supported cell's execution; run explicitly with --ignored --exact"]
fn regenerate_supported_routes() {
    let selection = std::env::var_os("ANTECEDENT_ROUTE_COORDINATES").map(|path| {
        let text = std::fs::read_to_string(path).expect("read selected route coordinates");
        let cells: Vec<_> = text
            .lines()
            .map(|coordinate| {
                antecedent::support::support_cell_from_coordinate(coordinate)
                    .unwrap_or_else(|| panic!("unknown route coordinate {coordinate}"))
            })
            .collect();
        assert!(!cells.is_empty(), "select at least one route coordinate");
        cells
    });
    let targeted = selection.is_some();
    let mut routes = if targeted { committed_routes() } else { Vec::new() };
    let cells: Vec<_> = selection.unwrap_or_else(|| supported_cells().collect());
    let mut failures = Vec::new();
    for outcome in parallel_map(&cells, |&cell| cell_setup(cell).and_then(consume_setup)) {
        match outcome {
            Ok(route) => {
                if let Some(previous) =
                    routes.iter_mut().find(|previous| previous.coordinate == route.coordinate)
                {
                    *previous = route;
                } else {
                    routes.push(route);
                }
            }
            Err(err) => failures.push(err),
        }
    }
    if targeted || failures.is_empty() {
        let path = std::path::PathBuf::from(
            std::env::var("CARGO_MANIFEST_DIR")
                .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
                .leak() as &'static str,
        )
        .join("../..")
        .join(ROUTES);
        std::fs::write(&path, render_routes(&routes)).expect("write supported routes");
    }
    assert!(
        failures.is_empty(),
        "{} supported cells failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Diagnostic sweep for retained checked execution after every source owner is
/// dropped. This stays opt-in because the full 669-cell execution is expensive.
#[test]
#[ignore = "opt-in registry closure diagnostic; run with --ignored --exact"]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for diagnostic registry closure after builder and study drop"
)]
fn diagnostic_registry_closure_after_builder_and_study_drop() {
    let mut count = 0usize;
    let mut plan_gaps = Vec::new();
    let mut lifecycle_gaps = Vec::new();
    let mut not_inspectable = Vec::new();
    let mut dependency_refusals = Vec::new();

    for cell in supported_cells() {
        count += 1;
        let coordinate = cell_coordinate(cell);
        let probe = (|| -> Result<(String, String), String> {
            let setup = cell_setup(cell)?;
            let CellSetup { expected: _, builder, data } = setup;
            let ctx = ExecutionContext::for_tests(1);
            let study = builder.clone().build().map_err(|e| format!("build: {e}"))?;
            let mut prepared = study.prepare(&ctx).map_err(|e| format!("prepare: {e}"))?;
            let estimator =
                prepared.plan().logical.record.estimator.as_deref().unwrap_or("-").to_owned();
            let checked_status = match estimator.as_str() {
                "functional.distribution" => {
                    Some(("distribution", retains(&prepared, "distribution")))
                }
                "linear.adjustment.ate" => {
                    Some(("linear_adjustment", retains(&prepared, "linear_adjustment")))
                }
                "aipw" => Some(("aipw", retains(&prepared, "aipw"))),
                "bayesian.gcomp" => Some(("bayesian_gcomp", retains(&prepared, "bayesian_gcomp"))),
                _ => None,
            };
            if let Some((inspector, present)) = checked_status {
                if !present {
                    plan_gaps
                        .push(format!("{coordinate}: {inspector} absent (estimator={estimator})"));
                }
            } else {
                not_inspectable.push(format!(
                    "{coordinate}: no retained checked operation (estimator={estimator})"
                ));
            }

            drop(builder);
            drop(study);

            let result = match &data {
                CellData::Tabular(table) => prepared.estimate(table, &ctx),
                CellData::Series(series) => prepared.estimate_series(series, &ctx),
            }
            .map_err(|e| format!("execute after drop: {e}"))?;
            let refreshed = match &data {
                CellData::Tabular(table) => rebind_estimate(&mut prepared, table.clone(), &ctx),
                CellData::Series(series) => prepared.refresh_series(series.clone(), &ctx),
            }
            .map_err(|e| format!("compatible refresh after drop: {e}"))?;
            let bytes = prepared
                .encode_contracted_result(&refreshed, &format!("closure-{coordinate}"), &ctx)
                .map_err(|e| format!("export after refresh: {e}"))?;
            let consumed = replay_analysis_result(&bytes).map_err(|e| format!("consume: {e}"))?;
            let missing_distribution_laws = consumed
                .acceptance
                .unresolved
                .iter()
                .any(|item| item.as_ref() == "dependencies.distribution_factor_laws");
            if estimator == "functional.distribution" && missing_distribution_laws {
                dependency_refusals
                    .push(format!("{coordinate}: dependencies.distribution_factor_laws"));
            } else if sealed_checked_operation_dependency_only(&consumed)
                || functional_effect_replay_dependency_only(&consumed)
            {
                dependency_refusals
                    .push(format!("{coordinate}: {:?}", consumed.acceptance.unresolved));
            } else if linear_replay_dependency_only(&consumed) {
                dependency_refusals
                    .push(format!("{coordinate}: dependencies.linear_fit_sufficient_statistics"));
            } else if bayesian_distribution_replay_dependency_only(&consumed) {
                dependency_refusals.push(format!(
                    "{coordinate}: dependencies.distribution_posterior_factor_draws"
                ));
            } else if !consumed.acceptance.accepts_as_replayed_program() {
                return Err(format!(
                    "consumer refused verified program: {:?}",
                    consumed.acceptance.unresolved
                ));
            }
            let _ = result;
            Ok((estimator, "execute/refresh/export/consume passed".into()))
        })();

        if let Err(error) = probe {
            lifecycle_gaps.push(format!("{coordinate}: {error}"));
        }
    }

    println!("registry closure diagnostic inspected {count} support cells");
    println!("checked-plan gaps ({}):\n{}", plan_gaps.len(), plan_gaps.join("\n"));
    println!("lifecycle gaps ({}):\n{}", lifecycle_gaps.len(), lifecycle_gaps.join("\n"));
    println!(
        "known distribution dependency refusals ({}):\n{}",
        dependency_refusals.len(),
        dependency_refusals.join("\n")
    );
    println!(
        "coordinates without public checked-plan inspectors ({}):\n{}",
        not_inspectable.len(),
        not_inspectable.join("\n")
    );
    assert_eq!(count, 2776, "supported support inventory drifted");
}

/// The sealed outcome. Every supported route executes on a retained checked
/// operation; a consumer that holds only the exported bytes cannot resolve that
/// operation, so it names it as `dependencies.checked_<family>_operation` (the
/// counterfactual GCM route names its fitted mechanisms) and withholds
/// verified-program acceptance while it still recognizes the contract section
/// and reads the body. Any other unresolved reason, or an unrecognized or
/// unreadable contract, is a genuine refusal.
fn sealed_checked_operation_dependency_only(
    consumed: &antecedent_io::AnalysisResultConsumption,
) -> bool {
    let acceptance = &consumed.acceptance;
    acceptance.recognized
        && consumed.contract.is_some()
        && !acceptance.unresolved.is_empty()
        && acceptance.unresolved.iter().all(|reason| {
            reason.as_ref() == "dependencies.fitted_counterfactual_mechanisms"
                || reason
                    .as_ref()
                    .strip_prefix("dependencies.checked_")
                    .is_some_and(|family| family.ends_with("_operation"))
        })
}

/// Independent compact-export limitations can occur together. Check each
/// subset using the same family-specific predicates as a single limitation.
fn combined_checked_and_family_replay_dependencies(
    consumed: &antecedent_io::AnalysisResultConsumption,
) -> bool {
    let (checked, family): (Vec<_>, Vec<_>) =
        consumed.acceptance.unresolved.iter().cloned().partition(|reason| {
            reason
                .as_ref()
                .strip_prefix("dependencies.checked_")
                .is_some_and(|name| name.ends_with("_operation"))
        });
    if checked.is_empty() || family.is_empty() {
        return false;
    }
    let mut checked_result = consumed.clone();
    checked_result.acceptance.unresolved = checked.into();
    let mut family_result = consumed.clone();
    family_result.acceptance.unresolved = family.into();
    sealed_checked_operation_dependency_only(&checked_result)
        && (functional_effect_replay_dependency_only(&family_result)
            || class_distribution_replay_dependency_only(&family_result)
            || graph_posterior_distribution_replay_dependency_only(&family_result))
}

/// The functional-effect programs export a readable claim without the replay
/// input an independent consumer would need: posterior row weights for a
/// Bayesian scalar or response, or a response grid for a frequentist ADMG
/// intervention response. The route evidence pins each key as the outcome.
fn functional_effect_replay_dependency_only(
    consumed: &antecedent_io::AnalysisResultConsumption,
) -> bool {
    let Some(contract) = consumed.contract.as_ref() else {
        return false;
    };
    let functional_effect = contract.estimator.as_deref() == Some("functional.effect")
        || contract.program.as_ref().is_some_and(|program| {
            program.commitments.resolved_estimator.as_deref() == Some("functional.effect")
        });
    let bayesian = contract
        .inference_binding
        .as_ref()
        .is_some_and(|binding| binding.inference == "bayesian" && binding.bayesian.is_some());
    consumed.acceptance.recognized
        && functional_effect
        && consumed.acceptance.unresolved.len() == 1
        && match consumed.acceptance.unresolved[0].as_ref() {
            "dependencies.functional_effect_posterior_draws"
            | "dependencies.functional_effect_response_posterior_draws" => bayesian,
            "program.functional_effect_response_grid" => {
                !bayesian
                    && matches!(contract.graph_class.as_str(), "Admg" | "TemporalAdmg")
                    && matches!(contract.target.query, antecedent_io::CausalQueryWire::Response(_))
            }
            _ => false,
        }
}

fn linear_replay_dependency_only(consumed: &antecedent_io::AnalysisResultConsumption) -> bool {
    consumed.acceptance.unresolved.len() == 1
        && consumed.acceptance.unresolved[0].as_ref()
            == "dependencies.linear_fit_sufficient_statistics"
        && consumed.contract.as_ref().is_some_and(|contract| {
            (contract.estimator.as_deref() == Some("linear.adjustment.ate")
                || contract.program.as_ref().is_some_and(|program| {
                    program.commitments.resolved_estimator.as_deref()
                        == Some("linear.adjustment.ate")
                }))
                && contract
                    .program
                    .as_ref()
                    .is_some_and(|program| program.checked_linear_adjustment_lowering.is_some())
        })
}

/// A distribution over the completions of a CPDAG or the ADMGs of a PAG publishes the class
/// envelope, not one member's factor laws, so an independent replay lacks those laws (and, under
/// the Bayesian bootstrap, the posterior factor draws); the program itself is verified.
fn class_distribution_replay_dependency_only(
    consumed: &antecedent_io::AnalysisResultConsumption,
) -> bool {
    !consumed.acceptance.unresolved.is_empty()
        && consumed.acceptance.unresolved.iter().all(|item| {
            matches!(
                item.as_ref(),
                "dependencies.distribution_factor_laws"
                    | "dependencies.distribution_posterior_factor_draws"
            )
        })
        && consumed.contract.as_ref().is_some_and(|contract| {
            contract.estimator.as_deref() == Some("functional.distribution")
                && matches!(contract.graph_class.as_str(), "Cpdag" | "Pag")
                && matches!(contract.target.query, antecedent_io::CausalQueryWire::Distribution(_))
        })
}

/// A distribution over the atoms of a graph posterior is a posterior-weighted mixture: the
/// contract carries one sealed program per atom, verified against the mixture, but no single
/// fitted factor-law set an independent replay could rebuild the mixture from (and, under the
/// Bayesian bootstrap, no posterior factor draws).
fn graph_posterior_distribution_replay_dependency_only(
    consumed: &antecedent_io::AnalysisResultConsumption,
) -> bool {
    !consumed.acceptance.unresolved.is_empty()
        && consumed.acceptance.unresolved.iter().all(|item| {
            matches!(
                item.as_ref(),
                "dependencies.distribution_factor_laws"
                    | "dependencies.distribution_posterior_factor_draws"
            )
        })
        && consumed.contract.as_ref().is_some_and(|contract| {
            (contract.estimator.as_deref() == Some("functional.distribution")
                || contract.program.as_ref().is_some_and(|program| {
                    program.commitments.resolved_estimator.as_deref()
                        == Some("functional.distribution")
                }))
                && contract.structure_source == "graph_posterior"
                && matches!(contract.target.query, antecedent_io::CausalQueryWire::Distribution(_))
                && contract
                    .program
                    .as_ref()
                    .is_some_and(|program| program.graph_posterior_programs.is_some())
        })
}

fn bayesian_distribution_replay_dependency_only(
    consumed: &antecedent_io::AnalysisResultConsumption,
) -> bool {
    consumed.acceptance.unresolved.len() == 1
        && consumed.acceptance.unresolved[0].as_ref()
            == "dependencies.distribution_posterior_factor_draws"
        && consumed.contract.as_ref().is_some_and(|contract| {
            contract.estimator.as_deref() == Some("functional.distribution")
                && matches!(contract.target.query, antecedent_io::CausalQueryWire::Distribution(_))
                && contract.inference_binding.as_ref().is_some_and(|binding| {
                    binding.inference == "bayesian" && binding.bayesian.is_some()
                })
                && contract.identification_product.is_some()
                && contract
                    .data_snapshot
                    .as_ref()
                    .is_some_and(|snapshot| snapshot.distribution_factor_laws.is_some())
        })
}

// ---------------------------------------------------------------------------
// Independent numerical and uncertainty acceptance, and replay.
//
// The sweep above proves that every supported cell completes the compiler path.
// These tests prove that the numbers a compiled route publishes are the numbers
// an independent computation gives on the same data: the point value and the
// published analytic standard error are recomputed here from the raw columns
// by ordinary least squares and instrumental-variable algebra that shares no
// code with the estimators.
// ---------------------------------------------------------------------------

/// What one full compiler path published and what a consumer read back.
struct Replayed {
    effect: f64,
    wire_estimate: Option<f64>,
    scalar_effect: bool,
    lowered: Option<antecedent_core::SemanticDigest>,
}

fn replay_cell(cell: antecedent::SupportCell) -> Result<Replayed, String> {
    let setup = cell_setup(cell)?;
    let expected = setup.expected.clone();
    let ctx = ExecutionContext::for_tests(1);
    let built = setup.builder.build().map_err(|e| format!("{expected}: build {e}"))?;
    let prepared = built.prepare(&ctx).map_err(|e| format!("{expected}: prepare {e}"))?;
    let result = match &setup.data {
        CellData::Tabular(data) => prepared.estimate(data, &ctx),
        CellData::Series(data) => prepared.estimate_series(data, &ctx),
    }
    .map_err(|e| format!("{expected}: execute {e}"))?;
    let bytes = prepared
        .encode_contracted_result(&result, &expected, &ctx)
        .map_err(|e| format!("{expected}: encode {e}"))?;
    let consumed =
        replay_analysis_result(&bytes).map_err(|e| format!("{expected}: consume {e}"))?;
    Ok(Replayed {
        effect: result.effect(),
        wire_estimate: consumed.body.estimate,
        scalar_effect: result.estimate().as_effect().is_some(),
        lowered: result.lowered_program_identity(),
    })
}

/// A consumer that reads only the exported bytes recovers the number one route published,
/// and an independent rebuild and execution of the same cell reproduces it bit for bit under
/// the same lowered program. Every ninth cell of the route is replayed, its first cell always.
fn route_replays_to_the_published_number(identifier: &str, estimator: &str, lowering: &str) {
    let cells: Vec<_> =
        route_cells(identifier, estimator, lowering).into_iter().step_by(9).collect();
    let mut failures = Vec::new();
    for (cell, outcome) in
        cells.iter().zip(parallel_map(&cells, |&cell| (replay_cell(cell), replay_cell(cell))))
    {
        let coordinate = cell_coordinate(*cell);
        let (first, second) = match outcome {
            (Ok(first), Ok(second)) => (first, second),
            (Err(error), _) | (_, Err(error)) => {
                failures.push(error);
                continue;
            }
        };
        antecedent::evidence_unit!(
            "matrix",
            &antecedent::support::UnitRef::Matrix(*cell).record_id()
        );
        if first.effect.to_bits() != second.effect.to_bits() {
            failures
                .push(format!("{coordinate}: reruns differ {} vs {}", first.effect, second.effect));
        }
        if first.lowered.is_none() || first.lowered != second.lowered {
            failures.push(format!("{coordinate}: the lowered program identity did not replay"));
        }
        if let Some(wire) = first.wire_estimate
            && first.scalar_effect
            && first.effect.is_finite()
        {
            let allowed = 1e-9 * first.effect.abs().max(1.0);
            if (wire - first.effect).abs() > allowed {
                failures.push(format!(
                    "{coordinate}: consumer read {wire}, route published {}",
                    first.effect
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{} replay failures:\n{}", failures.len(), failures.join("\n"));
}

// BEGIN generated route tests (scripts/generate_supported_route_tests.py)

/// Every route of the committed route file, one generated test pair each.
const ROUTE_TESTS: &[(&str, &str, &str)] = &[
    ("path_specific.natural", "mediation.linear", "StaticMediationDag"),
    ("temporal.backdoor.unfolded", "temporal.linear.adjustment", "TemporalEffectDag"),
    ("response.backdoor", "response.kennedy_dr", "GraphPosteriorStaticResponse"),
    ("temporal.backdoor.unfolded", "temporal.linear.adjustment", "GraphPosteriorTemporalEffect"),
    ("temporal.backdoor.unfolded", "bayesian.temporal.gcomp", "GraphPosteriorTemporalEffect"),
    ("generalized.adjustment", "temporal.mediation", "TemporalMediationCpdag"),
    ("generalized.adjustment", "temporal.response.gcomp", "TemporalResponseClass"),
    ("temporal.backdoor.unfolded", "temporal.response.gcomp", "GraphPosteriorTemporalResponse"),
    ("temporal.backdoor.unfolded", "response.temporal.bayesian", "GraphPosteriorTemporalResponse"),
    ("generalized.adjustment", "temporal.response.gcomp", "GraphPosteriorTemporalResponse"),
    ("generalized.adjustment", "response.temporal.bayesian", "GraphPosteriorTemporalResponse"),
    ("response.backdoor", "response.bayesian", "GraphPosteriorStaticResponse"),
    ("response.backdoor", "response.intervention_gcomp", "GraphPosteriorStaticResponse"),
    ("backdoor.adjustment", "linear.adjustment.ate", "StaticAteDag"),
    ("response.backdoor", "response.kennedy_dr", "StaticResponseDag"),
    ("temporal.backdoor.unfolded", "temporal.response.gcomp", "TemporalResponseDag"),
    ("backdoor.adjustment", "bayesian.gcomp", "StaticAteDag"),
    ("general.id", "functional.effect", "ConditionalMixed"),
    ("backdoor.adjustment", "conditional.linear.adjustment", "ConditionalDag"),
    ("path_specific.natural", "functional.effect", "PathSpecificDag"),
    ("response.backdoor", "response.intervention_gcomp", "StaticResponseDag"),
    ("temporal.backdoor.unfolded", "bayesian.temporal.gcomp", "TemporalEffectDag"),
    ("general.id", "functional.distribution", "DistributionDag"),
    ("temporal.mediation", "temporal.mediation", "TemporalMediationDag"),
    ("generalized.adjustment", "linear.adjustment.ate", "StaticAtePag"),
    ("generalized.adjustment", "bayesian.gcomp", "StaticAtePag"),
    ("generalized.adjustment", "linear.adjustment.ate", "StaticAteCpdag"),
    ("interference.design", "interference.bayesian_gaussian", "InterferenceDag"),
    ("generalized.adjustment", "bayesian.gcomp", "StaticAteCpdag"),
    ("generalized.adjustment", "response.kennedy_dr", "StaticResponseCpdag"),
    ("generalized.adjustment", "response.kennedy_dr", "StaticResponsePag"),
    ("generalized.adjustment", "response.intervention_gcomp", "StaticResponseCpdag"),
    ("generalized.adjustment", "response.intervention_gcomp", "StaticResponsePag"),
    ("generalized.adjustment", "response.bayesian", "StaticResponseCpdag"),
    ("generalized.adjustment", "response.bayesian", "StaticResponsePag"),
    ("generalized.adjustment", "temporal.linear.adjustment", "TemporalEffectClass"),
    ("general.id", "functional.effect", "StaticAteMixed"),
    ("backdoor.adjustment", "linear.adjustment.ate", "GraphPosteriorAverageEffect"),
    ("backdoor.adjustment", "bayesian.gcomp", "GraphPosteriorAverageEffect"),
    ("generalized.adjustment", "linear.adjustment.ate", "GraphPosteriorAverageEffect"),
    ("generalized.adjustment", "bayesian.gcomp", "GraphPosteriorAverageEffect"),
    ("general.id", "functional.effect", "GraphPosteriorAverageEffect"),
    ("general.id", "functional.effect", "GraphPosteriorStaticResponse"),
    ("temporal.mediation", "temporal.mediation.bayesian", "GraphPosteriorTemporalMediation"),
    ("backdoor.adjustment", "conditional.bayesian", "ConditionalDag"),
    ("generalized.adjustment", "conditional.linear.adjustment", "ConditionalCpdag"),
    ("generalized.adjustment", "conditional.bayesian", "ConditionalCpdag"),
    ("generalized.adjustment", "conditional.linear.adjustment", "ConditionalPag"),
    ("generalized.adjustment", "conditional.bayesian", "ConditionalPag"),
    ("temporal.mediation", "temporal.mediation.bayesian", "TemporalMediationDag"),
    ("response.backdoor", "response.bayesian", "StaticResponseDag"),
    ("temporal.backdoor.unfolded", "response.temporal.bayesian", "TemporalResponseDag"),
    ("response.backdoor", "response.riesz_ade", "StaticResponseDag"),
    ("response.backdoor", "response.gam_derivative", "StaticResponseDag"),
    ("gcm.parametric", "gcm.fit", "GcmDag"),
    ("generalized.adjustment", "cell.aipw", "CodeterminedJoint"),
    ("generalized.adjustment", "aipw", "StaticAteMixed"),
    ("generalized.adjustment", "bayesian.gcomp", "StaticAteMixed"),
    ("generalized.adjustment", "bayesian.temporal.gcomp", "TemporalEffectClass"),
    ("generalized.adjustment", "response.temporal.bayesian", "TemporalResponseClass"),
    ("generalized.adjustment", "temporal.mediation.bayesian", "TemporalMediationCpdag"),
    ("backdoor.adjustment", "conditional.linear.adjustment", "GraphPosteriorConditionalEffect"),
    ("backdoor.adjustment", "conditional.bayesian", "GraphPosteriorConditionalEffect"),
    ("general.id", "functional.distribution", "DistributionMixed"),
    ("general.id", "functional.effect", "MixedAdmgResponse"),
    ("temporal.mediation", "temporal.mediation", "GraphPosteriorTemporalMediation"),
    ("gcm.parametric", "gcm.fit.bayesian", "GcmDag"),
    ("gcm.parametric", "gcm.attribution.bayesian", "GcmDag"),
    ("gcm.parametric", "gcm.fit", "GcmTemporal"),
    ("gcm.parametric", "gcm.fit.bayesian", "GcmTemporal"),
    ("gcm.parametric", "gcm.attribution.bayesian", "GcmTemporal"),
    ("gcm.parametric", "gcm.fit", "GcmClass"),
    ("gcm.parametric", "gcm.fit.bayesian", "GcmClass"),
    ("gcm.parametric", "gcm.attribution.bayesian", "GcmClass"),
    ("gcm.parametric", "gcm.fit", "GcmTemporalClass"),
    ("gcm.parametric", "gcm.fit.bayesian", "GcmTemporalClass"),
    ("gcm.parametric", "gcm.attribution.bayesian", "GcmTemporalClass"),
    ("gcm.parametric", "gcm.fit", "GraphPosteriorCrossWorld"),
    ("gcm.parametric", "gcm.fit.bayesian", "GraphPosteriorCrossWorld"),
    ("gcm.parametric", "gcm.attribution.bayesian", "GraphPosteriorCrossWorld"),
    ("transport.sid", "transport.trial_ipw", "TransportMixed"),
    ("transport.sid", "transport.trial_bayesian_bootstrap", "TransportMixed"),
    ("interference.design", "interference.ht_hajek", "InterferenceDag"),
    ("generalized.adjustment", "conditional.linear.adjustment", "GraphPosteriorConditionalEffect"),
    ("generalized.adjustment", "conditional.bayesian", "GraphPosteriorConditionalEffect"),
    ("generalized.adjustment", "response.kennedy_dr", "GraphPosteriorStaticResponse"),
    ("generalized.adjustment", "response.bayesian", "GraphPosteriorStaticResponse"),
    ("generalized.adjustment", "response.intervention_gcomp", "GraphPosteriorStaticResponse"),
    ("temporal.backdoor.unfolded", "temporal.linear.adjustment", "TemporalCrossWorldDag"),
    ("temporal.backdoor.unfolded", "bayesian.temporal.gcomp", "TemporalCrossWorldDag"),
    ("generalized.adjustment", "temporal.linear.adjustment", "TemporalCrossWorldClass"),
    ("generalized.adjustment", "temporal.linear.adjustment", "GraphPosteriorTemporalEffect"),
    ("generalized.adjustment", "temporal.linear.adjustment", "GraphPosteriorCrossWorld"),
    ("path_specific.natural", "functional.effect", "PathSpecificMixed"),
    ("path_specific.natural", "functional.effect", "PathSpecificCpdag"),
    ("path_specific.natural", "functional.effect", "PathSpecificPag"),
    ("generalized.adjustment", "response.bayesian", "CodeterminedJoint"),
    ("general.id", "functional.effect", "GraphPosteriorConditionalEffect"),
    ("general.id", "functional.effect", "GraphPosteriorCrossWorld"),
    ("generalized.adjustment", "response.riesz_ade", "GraphPosteriorStaticResponse"),
    ("response.backdoor", "response.riesz_ade", "GraphPosteriorStaticResponse"),
    ("generalized.adjustment", "response.gam_derivative", "GraphPosteriorStaticResponse"),
    ("response.backdoor", "response.gam_derivative", "GraphPosteriorStaticResponse"),
    ("generalized.adjustment", "temporal.response.gcomp", "TemporalResponseAdmg"),
    ("generalized.adjustment", "response.temporal.bayesian", "TemporalResponseAdmg"),
    ("generalized.adjustment", "response.kennedy_dr", "MixedAdmgResponse"),
    ("generalized.adjustment", "response.riesz_ade", "StaticResponseCpdag"),
    ("generalized.adjustment", "response.riesz_ade", "StaticResponsePag"),
    ("generalized.adjustment", "response.riesz_ade", "MixedAdmgResponse"),
    ("generalized.adjustment", "response.gam_derivative", "StaticResponseCpdag"),
    ("generalized.adjustment", "response.gam_derivative", "StaticResponsePag"),
    ("generalized.adjustment", "response.gam_derivative", "MixedAdmgResponse"),
    ("transport.sid", "transport.trial_ipw", "GraphPosteriorTransport"),
    ("transport.sid", "transport.trial_bayesian_bootstrap", "GraphPosteriorTransport"),
    ("interference.design", "interference.ht_hajek", "GraphPosteriorInterference"),
    ("interference.design", "interference.bayesian_gaussian", "GraphPosteriorInterference"),
    ("general.id", "functional.effect", "CounterfactualClass"),
    ("gcm.parametric", "gcm.fit", "CounterfactualClass"),
    ("path_specific.natural", "functional.effect", "GraphPosteriorCrossWorld"),
    ("temporal.backdoor.unfolded", "temporal.linear.adjustment", "GraphPosteriorCrossWorld"),
    ("general.id", "functional.effect", "TemporalEffectAdmg"),
    ("general.id", "functional.effect", "GraphPosteriorTemporalEffect"),
    ("path_specific.natural", "functional.effect", "TemporalMediationAdmg"),
    ("path_specific.natural", "functional.effect", "GraphPosteriorTemporalMediation"),
    ("path_specific.natural", "functional.effect", "TemporalMediationPag"),
    ("general.id", "functional.distribution", "GraphPosteriorCrossWorld"),
    ("path_specific.natural", "mediation.linear", "GraphPosteriorCrossWorld"),
];

/// The 24 supported cells of `path_specific.natural` / `mediation.linear` / `StaticMediationDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_mediation_linear_path_specific_natural_static_mediation_dag() {
    route_completes_the_compiler_path(
        "path_specific.natural",
        "mediation.linear",
        "StaticMediationDag",
    );
}

/// Every ninth supported cell of `path_specific.natural` / `mediation.linear` / `StaticMediationDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_mediation_linear_path_specific_natural_static_mediation_dag() {
    route_replays_to_the_published_number(
        "path_specific.natural",
        "mediation.linear",
        "StaticMediationDag",
    );
}

/// The 42 supported cells of `temporal.backdoor.unfolded` / `temporal.linear.adjustment` / `TemporalEffectDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_linear_adjustment_temporal_backdoor_unfolded_temporal_effect_dag() {
    route_completes_the_compiler_path(
        "temporal.backdoor.unfolded",
        "temporal.linear.adjustment",
        "TemporalEffectDag",
    );
}

/// Every ninth supported cell of `temporal.backdoor.unfolded` / `temporal.linear.adjustment` / `TemporalEffectDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_linear_adjustment_temporal_backdoor_unfolded_temporal_effect_dag() {
    route_replays_to_the_published_number(
        "temporal.backdoor.unfolded",
        "temporal.linear.adjustment",
        "TemporalEffectDag",
    );
}

/// The 57 supported cells of `response.backdoor` / `response.kennedy_dr` / `GraphPosteriorStaticResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_kennedy_dr_response_backdoor_graph_posterior_static_response() {
    route_completes_the_compiler_path(
        "response.backdoor",
        "response.kennedy_dr",
        "GraphPosteriorStaticResponse",
    );
}

/// Every ninth supported cell of `response.backdoor` / `response.kennedy_dr` / `GraphPosteriorStaticResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_kennedy_dr_response_backdoor_graph_posterior_static_response() {
    route_replays_to_the_published_number(
        "response.backdoor",
        "response.kennedy_dr",
        "GraphPosteriorStaticResponse",
    );
}

/// The 39 supported cells of `temporal.backdoor.unfolded` / `temporal.linear.adjustment` / `GraphPosteriorTemporalEffect` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_linear_adjustment_temporal_backdoor_unfolded_graph_posterior_temporal_effect()
 {
    route_completes_the_compiler_path(
        "temporal.backdoor.unfolded",
        "temporal.linear.adjustment",
        "GraphPosteriorTemporalEffect",
    );
}

/// Every ninth supported cell of `temporal.backdoor.unfolded` / `temporal.linear.adjustment` / `GraphPosteriorTemporalEffect`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_linear_adjustment_temporal_backdoor_unfolded_graph_posterior_temporal_effect() {
    route_replays_to_the_published_number(
        "temporal.backdoor.unfolded",
        "temporal.linear.adjustment",
        "GraphPosteriorTemporalEffect",
    );
}

/// The 27 supported cells of `temporal.backdoor.unfolded` / `bayesian.temporal.gcomp` / `GraphPosteriorTemporalEffect` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_bayesian_temporal_gcomp_temporal_backdoor_unfolded_graph_posterior_temporal_effect()
 {
    route_completes_the_compiler_path(
        "temporal.backdoor.unfolded",
        "bayesian.temporal.gcomp",
        "GraphPosteriorTemporalEffect",
    );
}

/// Every ninth supported cell of `temporal.backdoor.unfolded` / `bayesian.temporal.gcomp` / `GraphPosteriorTemporalEffect`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_bayesian_temporal_gcomp_temporal_backdoor_unfolded_graph_posterior_temporal_effect() {
    route_replays_to_the_published_number(
        "temporal.backdoor.unfolded",
        "bayesian.temporal.gcomp",
        "GraphPosteriorTemporalEffect",
    );
}

/// The 6 supported cells of `generalized.adjustment` / `temporal.mediation` / `TemporalMediationCpdag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_mediation_generalized_adjustment_temporal_mediation_cpdag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "temporal.mediation",
        "TemporalMediationCpdag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `temporal.mediation` / `TemporalMediationCpdag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_mediation_generalized_adjustment_temporal_mediation_cpdag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "temporal.mediation",
        "TemporalMediationCpdag",
    );
}

/// The 96 supported cells of `generalized.adjustment` / `temporal.response.gcomp` / `TemporalResponseClass` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_response_gcomp_generalized_adjustment_temporal_response_class() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "temporal.response.gcomp",
        "TemporalResponseClass",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `temporal.response.gcomp` / `TemporalResponseClass`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_response_gcomp_generalized_adjustment_temporal_response_class() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "temporal.response.gcomp",
        "TemporalResponseClass",
    );
}

/// The 24 supported cells of `temporal.backdoor.unfolded` / `temporal.response.gcomp` / `GraphPosteriorTemporalResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_response_gcomp_temporal_backdoor_unfolded_graph_posterior_temporal_response()
 {
    route_completes_the_compiler_path(
        "temporal.backdoor.unfolded",
        "temporal.response.gcomp",
        "GraphPosteriorTemporalResponse",
    );
}

/// Every ninth supported cell of `temporal.backdoor.unfolded` / `temporal.response.gcomp` / `GraphPosteriorTemporalResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_response_gcomp_temporal_backdoor_unfolded_graph_posterior_temporal_response() {
    route_replays_to_the_published_number(
        "temporal.backdoor.unfolded",
        "temporal.response.gcomp",
        "GraphPosteriorTemporalResponse",
    );
}

/// The 24 supported cells of `temporal.backdoor.unfolded` / `response.temporal.bayesian` / `GraphPosteriorTemporalResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_temporal_bayesian_temporal_backdoor_unfolded_graph_posterior_temporal_response()
 {
    route_completes_the_compiler_path(
        "temporal.backdoor.unfolded",
        "response.temporal.bayesian",
        "GraphPosteriorTemporalResponse",
    );
}

/// Every ninth supported cell of `temporal.backdoor.unfolded` / `response.temporal.bayesian` / `GraphPosteriorTemporalResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_temporal_bayesian_temporal_backdoor_unfolded_graph_posterior_temporal_response()
{
    route_replays_to_the_published_number(
        "temporal.backdoor.unfolded",
        "response.temporal.bayesian",
        "GraphPosteriorTemporalResponse",
    );
}

/// The 48 supported cells of `generalized.adjustment` / `temporal.response.gcomp` / `GraphPosteriorTemporalResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_response_gcomp_generalized_adjustment_graph_posterior_temporal_response()
{
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "temporal.response.gcomp",
        "GraphPosteriorTemporalResponse",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `temporal.response.gcomp` / `GraphPosteriorTemporalResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_response_gcomp_generalized_adjustment_graph_posterior_temporal_response() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "temporal.response.gcomp",
        "GraphPosteriorTemporalResponse",
    );
}

/// The 48 supported cells of `generalized.adjustment` / `response.temporal.bayesian` / `GraphPosteriorTemporalResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_temporal_bayesian_generalized_adjustment_graph_posterior_temporal_response()
 {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.temporal.bayesian",
        "GraphPosteriorTemporalResponse",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.temporal.bayesian` / `GraphPosteriorTemporalResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_temporal_bayesian_generalized_adjustment_graph_posterior_temporal_response() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.temporal.bayesian",
        "GraphPosteriorTemporalResponse",
    );
}

/// The 6 supported cells of `response.backdoor` / `response.bayesian` / `GraphPosteriorStaticResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_bayesian_response_backdoor_graph_posterior_static_response() {
    route_completes_the_compiler_path(
        "response.backdoor",
        "response.bayesian",
        "GraphPosteriorStaticResponse",
    );
}

/// Every ninth supported cell of `response.backdoor` / `response.bayesian` / `GraphPosteriorStaticResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_bayesian_response_backdoor_graph_posterior_static_response() {
    route_replays_to_the_published_number(
        "response.backdoor",
        "response.bayesian",
        "GraphPosteriorStaticResponse",
    );
}

/// The 3 supported cells of `response.backdoor` / `response.intervention_gcomp` / `GraphPosteriorStaticResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_intervention_gcomp_response_backdoor_graph_posterior_static_response() {
    route_completes_the_compiler_path(
        "response.backdoor",
        "response.intervention_gcomp",
        "GraphPosteriorStaticResponse",
    );
}

/// Every ninth supported cell of `response.backdoor` / `response.intervention_gcomp` / `GraphPosteriorStaticResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_intervention_gcomp_response_backdoor_graph_posterior_static_response() {
    route_replays_to_the_published_number(
        "response.backdoor",
        "response.intervention_gcomp",
        "GraphPosteriorStaticResponse",
    );
}

/// The 6 supported cells of `backdoor.adjustment` / `linear.adjustment.ate` / `StaticAteDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_linear_adjustment_ate_backdoor_adjustment_static_ate_dag() {
    route_completes_the_compiler_path(
        "backdoor.adjustment",
        "linear.adjustment.ate",
        "StaticAteDag",
    );
}

/// Every ninth supported cell of `backdoor.adjustment` / `linear.adjustment.ate` / `StaticAteDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_linear_adjustment_ate_backdoor_adjustment_static_ate_dag() {
    route_replays_to_the_published_number(
        "backdoor.adjustment",
        "linear.adjustment.ate",
        "StaticAteDag",
    );
}

/// The 42 supported cells of `response.backdoor` / `response.kennedy_dr` / `StaticResponseDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_kennedy_dr_response_backdoor_static_response_dag() {
    route_completes_the_compiler_path(
        "response.backdoor",
        "response.kennedy_dr",
        "StaticResponseDag",
    );
}

/// Every ninth supported cell of `response.backdoor` / `response.kennedy_dr` / `StaticResponseDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_kennedy_dr_response_backdoor_static_response_dag() {
    route_replays_to_the_published_number(
        "response.backdoor",
        "response.kennedy_dr",
        "StaticResponseDag",
    );
}

/// The 48 supported cells of `temporal.backdoor.unfolded` / `temporal.response.gcomp` / `TemporalResponseDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_response_gcomp_temporal_backdoor_unfolded_temporal_response_dag() {
    route_completes_the_compiler_path(
        "temporal.backdoor.unfolded",
        "temporal.response.gcomp",
        "TemporalResponseDag",
    );
}

/// Every ninth supported cell of `temporal.backdoor.unfolded` / `temporal.response.gcomp` / `TemporalResponseDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_response_gcomp_temporal_backdoor_unfolded_temporal_response_dag() {
    route_replays_to_the_published_number(
        "temporal.backdoor.unfolded",
        "temporal.response.gcomp",
        "TemporalResponseDag",
    );
}

/// The 6 supported cells of `backdoor.adjustment` / `bayesian.gcomp` / `StaticAteDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_bayesian_gcomp_backdoor_adjustment_static_ate_dag() {
    route_completes_the_compiler_path("backdoor.adjustment", "bayesian.gcomp", "StaticAteDag");
}

/// Every ninth supported cell of `backdoor.adjustment` / `bayesian.gcomp` / `StaticAteDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_bayesian_gcomp_backdoor_adjustment_static_ate_dag() {
    route_replays_to_the_published_number("backdoor.adjustment", "bayesian.gcomp", "StaticAteDag");
}

/// The 24 supported cells of `general.id` / `functional.effect` / `ConditionalMixed` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_general_id_conditional_mixed() {
    route_completes_the_compiler_path("general.id", "functional.effect", "ConditionalMixed");
}

/// Every ninth supported cell of `general.id` / `functional.effect` / `ConditionalMixed`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_general_id_conditional_mixed() {
    route_replays_to_the_published_number("general.id", "functional.effect", "ConditionalMixed");
}

/// The 6 supported cells of `backdoor.adjustment` / `conditional.linear.adjustment` / `ConditionalDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_conditional_linear_adjustment_backdoor_adjustment_conditional_dag() {
    route_completes_the_compiler_path(
        "backdoor.adjustment",
        "conditional.linear.adjustment",
        "ConditionalDag",
    );
}

/// Every ninth supported cell of `backdoor.adjustment` / `conditional.linear.adjustment` / `ConditionalDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_conditional_linear_adjustment_backdoor_adjustment_conditional_dag() {
    route_replays_to_the_published_number(
        "backdoor.adjustment",
        "conditional.linear.adjustment",
        "ConditionalDag",
    );
}

/// The 12 supported cells of `path_specific.natural` / `functional.effect` / `PathSpecificDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_path_specific_natural_path_specific_dag() {
    route_completes_the_compiler_path(
        "path_specific.natural",
        "functional.effect",
        "PathSpecificDag",
    );
}

/// Every ninth supported cell of `path_specific.natural` / `functional.effect` / `PathSpecificDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_path_specific_natural_path_specific_dag() {
    route_replays_to_the_published_number(
        "path_specific.natural",
        "functional.effect",
        "PathSpecificDag",
    );
}

/// The 6 supported cells of `response.backdoor` / `response.intervention_gcomp` / `StaticResponseDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_intervention_gcomp_response_backdoor_static_response_dag() {
    route_completes_the_compiler_path(
        "response.backdoor",
        "response.intervention_gcomp",
        "StaticResponseDag",
    );
}

/// Every ninth supported cell of `response.backdoor` / `response.intervention_gcomp` / `StaticResponseDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_intervention_gcomp_response_backdoor_static_response_dag() {
    route_replays_to_the_published_number(
        "response.backdoor",
        "response.intervention_gcomp",
        "StaticResponseDag",
    );
}

/// The 18 supported cells of `temporal.backdoor.unfolded` / `bayesian.temporal.gcomp` / `TemporalEffectDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_bayesian_temporal_gcomp_temporal_backdoor_unfolded_temporal_effect_dag() {
    route_completes_the_compiler_path(
        "temporal.backdoor.unfolded",
        "bayesian.temporal.gcomp",
        "TemporalEffectDag",
    );
}

/// Every ninth supported cell of `temporal.backdoor.unfolded` / `bayesian.temporal.gcomp` / `TemporalEffectDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_bayesian_temporal_gcomp_temporal_backdoor_unfolded_temporal_effect_dag() {
    route_replays_to_the_published_number(
        "temporal.backdoor.unfolded",
        "bayesian.temporal.gcomp",
        "TemporalEffectDag",
    );
}

/// The 12 supported cells of `general.id` / `functional.distribution` / `DistributionDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_distribution_general_id_distribution_dag() {
    route_completes_the_compiler_path("general.id", "functional.distribution", "DistributionDag");
}

/// Every ninth supported cell of `general.id` / `functional.distribution` / `DistributionDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_distribution_general_id_distribution_dag() {
    route_replays_to_the_published_number(
        "general.id",
        "functional.distribution",
        "DistributionDag",
    );
}

/// The 6 supported cells of `temporal.mediation` / `temporal.mediation` / `TemporalMediationDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_mediation_temporal_mediation_temporal_mediation_dag() {
    route_completes_the_compiler_path(
        "temporal.mediation",
        "temporal.mediation",
        "TemporalMediationDag",
    );
}

/// Every ninth supported cell of `temporal.mediation` / `temporal.mediation` / `TemporalMediationDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_mediation_temporal_mediation_temporal_mediation_dag() {
    route_replays_to_the_published_number(
        "temporal.mediation",
        "temporal.mediation",
        "TemporalMediationDag",
    );
}

/// The 9 supported cells of `generalized.adjustment` / `linear.adjustment.ate` / `StaticAtePag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_linear_adjustment_ate_generalized_adjustment_static_ate_pag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "linear.adjustment.ate",
        "StaticAtePag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `linear.adjustment.ate` / `StaticAtePag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_linear_adjustment_ate_generalized_adjustment_static_ate_pag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "linear.adjustment.ate",
        "StaticAtePag",
    );
}

/// The 9 supported cells of `generalized.adjustment` / `bayesian.gcomp` / `StaticAtePag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_bayesian_gcomp_generalized_adjustment_static_ate_pag() {
    route_completes_the_compiler_path("generalized.adjustment", "bayesian.gcomp", "StaticAtePag");
}

/// Every ninth supported cell of `generalized.adjustment` / `bayesian.gcomp` / `StaticAtePag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_bayesian_gcomp_generalized_adjustment_static_ate_pag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "bayesian.gcomp",
        "StaticAtePag",
    );
}

/// The 6 supported cells of `generalized.adjustment` / `linear.adjustment.ate` / `StaticAteCpdag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_linear_adjustment_ate_generalized_adjustment_static_ate_cpdag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "linear.adjustment.ate",
        "StaticAteCpdag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `linear.adjustment.ate` / `StaticAteCpdag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_linear_adjustment_ate_generalized_adjustment_static_ate_cpdag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "linear.adjustment.ate",
        "StaticAteCpdag",
    );
}

/// The 48 supported cells of `interference.design` / `interference.bayesian_gaussian` / `InterferenceDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_interference_bayesian_gaussian_interference_design_interference_dag() {
    route_completes_the_compiler_path(
        "interference.design",
        "interference.bayesian_gaussian",
        "InterferenceDag",
    );
}

/// Every ninth supported cell of `interference.design` / `interference.bayesian_gaussian` / `InterferenceDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_interference_bayesian_gaussian_interference_design_interference_dag() {
    route_replays_to_the_published_number(
        "interference.design",
        "interference.bayesian_gaussian",
        "InterferenceDag",
    );
}

/// The 6 supported cells of `generalized.adjustment` / `bayesian.gcomp` / `StaticAteCpdag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_bayesian_gcomp_generalized_adjustment_static_ate_cpdag() {
    route_completes_the_compiler_path("generalized.adjustment", "bayesian.gcomp", "StaticAteCpdag");
}

/// Every ninth supported cell of `generalized.adjustment` / `bayesian.gcomp` / `StaticAteCpdag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_bayesian_gcomp_generalized_adjustment_static_ate_cpdag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "bayesian.gcomp",
        "StaticAteCpdag",
    );
}

/// The 42 supported cells of `generalized.adjustment` / `response.kennedy_dr` / `StaticResponseCpdag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_kennedy_dr_generalized_adjustment_static_response_cpdag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.kennedy_dr",
        "StaticResponseCpdag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.kennedy_dr` / `StaticResponseCpdag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_kennedy_dr_generalized_adjustment_static_response_cpdag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.kennedy_dr",
        "StaticResponseCpdag",
    );
}

/// The 42 supported cells of `generalized.adjustment` / `response.kennedy_dr` / `StaticResponsePag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_kennedy_dr_generalized_adjustment_static_response_pag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.kennedy_dr",
        "StaticResponsePag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.kennedy_dr` / `StaticResponsePag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_kennedy_dr_generalized_adjustment_static_response_pag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.kennedy_dr",
        "StaticResponsePag",
    );
}

/// The 6 supported cells of `generalized.adjustment` / `response.intervention_gcomp` / `StaticResponseCpdag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_intervention_gcomp_generalized_adjustment_static_response_cpdag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.intervention_gcomp",
        "StaticResponseCpdag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.intervention_gcomp` / `StaticResponseCpdag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_intervention_gcomp_generalized_adjustment_static_response_cpdag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.intervention_gcomp",
        "StaticResponseCpdag",
    );
}

/// The 6 supported cells of `generalized.adjustment` / `response.intervention_gcomp` / `StaticResponsePag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_intervention_gcomp_generalized_adjustment_static_response_pag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.intervention_gcomp",
        "StaticResponsePag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.intervention_gcomp` / `StaticResponsePag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_intervention_gcomp_generalized_adjustment_static_response_pag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.intervention_gcomp",
        "StaticResponsePag",
    );
}

/// The 12 supported cells of `generalized.adjustment` / `response.bayesian` / `StaticResponseCpdag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_bayesian_generalized_adjustment_static_response_cpdag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.bayesian",
        "StaticResponseCpdag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.bayesian` / `StaticResponseCpdag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_bayesian_generalized_adjustment_static_response_cpdag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.bayesian",
        "StaticResponseCpdag",
    );
}

/// The 12 supported cells of `generalized.adjustment` / `response.bayesian` / `StaticResponsePag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_bayesian_generalized_adjustment_static_response_pag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.bayesian",
        "StaticResponsePag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.bayesian` / `StaticResponsePag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_bayesian_generalized_adjustment_static_response_pag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.bayesian",
        "StaticResponsePag",
    );
}

/// The 84 supported cells of `generalized.adjustment` / `temporal.linear.adjustment` / `TemporalEffectClass` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_linear_adjustment_generalized_adjustment_temporal_effect_class() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "temporal.linear.adjustment",
        "TemporalEffectClass",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `temporal.linear.adjustment` / `TemporalEffectClass`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_linear_adjustment_generalized_adjustment_temporal_effect_class() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "temporal.linear.adjustment",
        "TemporalEffectClass",
    );
}

/// The 24 supported cells of `general.id` / `functional.effect` / `StaticAteMixed` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_general_id_static_ate_mixed() {
    route_completes_the_compiler_path("general.id", "functional.effect", "StaticAteMixed");
}

/// Every ninth supported cell of `general.id` / `functional.effect` / `StaticAteMixed`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_general_id_static_ate_mixed() {
    route_replays_to_the_published_number("general.id", "functional.effect", "StaticAteMixed");
}

/// The 3 supported cells of `backdoor.adjustment` / `linear.adjustment.ate` / `GraphPosteriorAverageEffect` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_linear_adjustment_ate_backdoor_adjustment_graph_posterior_average_effect() {
    route_completes_the_compiler_path(
        "backdoor.adjustment",
        "linear.adjustment.ate",
        "GraphPosteriorAverageEffect",
    );
}

/// Every ninth supported cell of `backdoor.adjustment` / `linear.adjustment.ate` / `GraphPosteriorAverageEffect`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_linear_adjustment_ate_backdoor_adjustment_graph_posterior_average_effect() {
    route_replays_to_the_published_number(
        "backdoor.adjustment",
        "linear.adjustment.ate",
        "GraphPosteriorAverageEffect",
    );
}

/// The 3 supported cells of `backdoor.adjustment` / `bayesian.gcomp` / `GraphPosteriorAverageEffect` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_bayesian_gcomp_backdoor_adjustment_graph_posterior_average_effect() {
    route_completes_the_compiler_path(
        "backdoor.adjustment",
        "bayesian.gcomp",
        "GraphPosteriorAverageEffect",
    );
}

/// Every ninth supported cell of `backdoor.adjustment` / `bayesian.gcomp` / `GraphPosteriorAverageEffect`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_bayesian_gcomp_backdoor_adjustment_graph_posterior_average_effect() {
    route_replays_to_the_published_number(
        "backdoor.adjustment",
        "bayesian.gcomp",
        "GraphPosteriorAverageEffect",
    );
}

/// The 6 supported cells of `generalized.adjustment` / `linear.adjustment.ate` / `GraphPosteriorAverageEffect` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_linear_adjustment_ate_generalized_adjustment_graph_posterior_average_effect() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "linear.adjustment.ate",
        "GraphPosteriorAverageEffect",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `linear.adjustment.ate` / `GraphPosteriorAverageEffect`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_linear_adjustment_ate_generalized_adjustment_graph_posterior_average_effect() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "linear.adjustment.ate",
        "GraphPosteriorAverageEffect",
    );
}

/// The 6 supported cells of `generalized.adjustment` / `bayesian.gcomp` / `GraphPosteriorAverageEffect` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_bayesian_gcomp_generalized_adjustment_graph_posterior_average_effect() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "bayesian.gcomp",
        "GraphPosteriorAverageEffect",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `bayesian.gcomp` / `GraphPosteriorAverageEffect`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_bayesian_gcomp_generalized_adjustment_graph_posterior_average_effect() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "bayesian.gcomp",
        "GraphPosteriorAverageEffect",
    );
}

/// The 12 supported cells of `general.id` / `functional.effect` / `GraphPosteriorAverageEffect` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_general_id_graph_posterior_average_effect() {
    route_completes_the_compiler_path(
        "general.id",
        "functional.effect",
        "GraphPosteriorAverageEffect",
    );
}

/// Every ninth supported cell of `general.id` / `functional.effect` / `GraphPosteriorAverageEffect`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_general_id_graph_posterior_average_effect() {
    route_replays_to_the_published_number(
        "general.id",
        "functional.effect",
        "GraphPosteriorAverageEffect",
    );
}

/// The 24 supported cells of `general.id` / `functional.effect` / `GraphPosteriorStaticResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_general_id_graph_posterior_static_response() {
    route_completes_the_compiler_path(
        "general.id",
        "functional.effect",
        "GraphPosteriorStaticResponse",
    );
}

/// Every ninth supported cell of `general.id` / `functional.effect` / `GraphPosteriorStaticResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_general_id_graph_posterior_static_response() {
    route_replays_to_the_published_number(
        "general.id",
        "functional.effect",
        "GraphPosteriorStaticResponse",
    );
}

/// The 6 supported cells of `temporal.mediation` / `temporal.mediation.bayesian` / `GraphPosteriorTemporalMediation` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_mediation_bayesian_temporal_mediation_graph_posterior_temporal_mediation()
{
    route_completes_the_compiler_path(
        "temporal.mediation",
        "temporal.mediation.bayesian",
        "GraphPosteriorTemporalMediation",
    );
}

/// Every ninth supported cell of `temporal.mediation` / `temporal.mediation.bayesian` / `GraphPosteriorTemporalMediation`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_mediation_bayesian_temporal_mediation_graph_posterior_temporal_mediation() {
    route_replays_to_the_published_number(
        "temporal.mediation",
        "temporal.mediation.bayesian",
        "GraphPosteriorTemporalMediation",
    );
}

/// The 6 supported cells of `backdoor.adjustment` / `conditional.bayesian` / `ConditionalDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_conditional_bayesian_backdoor_adjustment_conditional_dag() {
    route_completes_the_compiler_path(
        "backdoor.adjustment",
        "conditional.bayesian",
        "ConditionalDag",
    );
}

/// Every ninth supported cell of `backdoor.adjustment` / `conditional.bayesian` / `ConditionalDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_conditional_bayesian_backdoor_adjustment_conditional_dag() {
    route_replays_to_the_published_number(
        "backdoor.adjustment",
        "conditional.bayesian",
        "ConditionalDag",
    );
}

/// The 6 supported cells of `generalized.adjustment` / `conditional.linear.adjustment` / `ConditionalCpdag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_conditional_linear_adjustment_generalized_adjustment_conditional_cpdag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "conditional.linear.adjustment",
        "ConditionalCpdag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `conditional.linear.adjustment` / `ConditionalCpdag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_conditional_linear_adjustment_generalized_adjustment_conditional_cpdag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "conditional.linear.adjustment",
        "ConditionalCpdag",
    );
}

/// The 6 supported cells of `generalized.adjustment` / `conditional.bayesian` / `ConditionalCpdag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_conditional_bayesian_generalized_adjustment_conditional_cpdag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "conditional.bayesian",
        "ConditionalCpdag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `conditional.bayesian` / `ConditionalCpdag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_conditional_bayesian_generalized_adjustment_conditional_cpdag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "conditional.bayesian",
        "ConditionalCpdag",
    );
}

/// The 6 supported cells of `generalized.adjustment` / `conditional.linear.adjustment` / `ConditionalPag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_conditional_linear_adjustment_generalized_adjustment_conditional_pag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "conditional.linear.adjustment",
        "ConditionalPag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `conditional.linear.adjustment` / `ConditionalPag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_conditional_linear_adjustment_generalized_adjustment_conditional_pag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "conditional.linear.adjustment",
        "ConditionalPag",
    );
}

/// The 6 supported cells of `generalized.adjustment` / `conditional.bayesian` / `ConditionalPag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_conditional_bayesian_generalized_adjustment_conditional_pag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "conditional.bayesian",
        "ConditionalPag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `conditional.bayesian` / `ConditionalPag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_conditional_bayesian_generalized_adjustment_conditional_pag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "conditional.bayesian",
        "ConditionalPag",
    );
}

/// The 6 supported cells of `temporal.mediation` / `temporal.mediation.bayesian` / `TemporalMediationDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_mediation_bayesian_temporal_mediation_temporal_mediation_dag() {
    route_completes_the_compiler_path(
        "temporal.mediation",
        "temporal.mediation.bayesian",
        "TemporalMediationDag",
    );
}

/// Every ninth supported cell of `temporal.mediation` / `temporal.mediation.bayesian` / `TemporalMediationDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_mediation_bayesian_temporal_mediation_temporal_mediation_dag() {
    route_replays_to_the_published_number(
        "temporal.mediation",
        "temporal.mediation.bayesian",
        "TemporalMediationDag",
    );
}

/// The 12 supported cells of `response.backdoor` / `response.bayesian` / `StaticResponseDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_bayesian_response_backdoor_static_response_dag() {
    route_completes_the_compiler_path(
        "response.backdoor",
        "response.bayesian",
        "StaticResponseDag",
    );
}

/// Every ninth supported cell of `response.backdoor` / `response.bayesian` / `StaticResponseDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_bayesian_response_backdoor_static_response_dag() {
    route_replays_to_the_published_number(
        "response.backdoor",
        "response.bayesian",
        "StaticResponseDag",
    );
}

/// The 48 supported cells of `temporal.backdoor.unfolded` / `response.temporal.bayesian` / `TemporalResponseDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_temporal_bayesian_temporal_backdoor_unfolded_temporal_response_dag() {
    route_completes_the_compiler_path(
        "temporal.backdoor.unfolded",
        "response.temporal.bayesian",
        "TemporalResponseDag",
    );
}

/// Every ninth supported cell of `temporal.backdoor.unfolded` / `response.temporal.bayesian` / `TemporalResponseDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_temporal_bayesian_temporal_backdoor_unfolded_temporal_response_dag() {
    route_replays_to_the_published_number(
        "temporal.backdoor.unfolded",
        "response.temporal.bayesian",
        "TemporalResponseDag",
    );
}

/// The 12 supported cells of `response.backdoor` / `response.riesz_ade` / `StaticResponseDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_riesz_ade_response_backdoor_static_response_dag() {
    route_completes_the_compiler_path(
        "response.backdoor",
        "response.riesz_ade",
        "StaticResponseDag",
    );
}

/// Every ninth supported cell of `response.backdoor` / `response.riesz_ade` / `StaticResponseDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_riesz_ade_response_backdoor_static_response_dag() {
    route_replays_to_the_published_number(
        "response.backdoor",
        "response.riesz_ade",
        "StaticResponseDag",
    );
}

/// The 24 supported cells of `response.backdoor` / `response.gam_derivative` / `StaticResponseDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_gam_derivative_response_backdoor_static_response_dag() {
    route_completes_the_compiler_path(
        "response.backdoor",
        "response.gam_derivative",
        "StaticResponseDag",
    );
}

/// Every ninth supported cell of `response.backdoor` / `response.gam_derivative` / `StaticResponseDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_gam_derivative_response_backdoor_static_response_dag() {
    route_replays_to_the_published_number(
        "response.backdoor",
        "response.gam_derivative",
        "StaticResponseDag",
    );
}

/// The 24 supported cells of `gcm.parametric` / `gcm.fit` / `GcmDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_fit_gcm_parametric_gcm_dag() {
    route_completes_the_compiler_path("gcm.parametric", "gcm.fit", "GcmDag");
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.fit` / `GcmDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_fit_gcm_parametric_gcm_dag() {
    route_replays_to_the_published_number("gcm.parametric", "gcm.fit", "GcmDag");
}

/// The 3 supported cells of `generalized.adjustment` / `cell.aipw` / `CodeterminedJoint` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_cell_aipw_generalized_adjustment_codetermined_joint() {
    route_completes_the_compiler_path("generalized.adjustment", "cell.aipw", "CodeterminedJoint");
}

/// Every ninth supported cell of `generalized.adjustment` / `cell.aipw` / `CodeterminedJoint`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_cell_aipw_generalized_adjustment_codetermined_joint() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "cell.aipw",
        "CodeterminedJoint",
    );
}

/// The 3 supported cells of `generalized.adjustment` / `aipw` / `StaticAteMixed` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_aipw_generalized_adjustment_static_ate_mixed() {
    route_completes_the_compiler_path("generalized.adjustment", "aipw", "StaticAteMixed");
}

/// Every ninth supported cell of `generalized.adjustment` / `aipw` / `StaticAteMixed`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_aipw_generalized_adjustment_static_ate_mixed() {
    route_replays_to_the_published_number("generalized.adjustment", "aipw", "StaticAteMixed");
}

/// The 3 supported cells of `generalized.adjustment` / `bayesian.gcomp` / `StaticAteMixed` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_bayesian_gcomp_generalized_adjustment_static_ate_mixed() {
    route_completes_the_compiler_path("generalized.adjustment", "bayesian.gcomp", "StaticAteMixed");
}

/// Every ninth supported cell of `generalized.adjustment` / `bayesian.gcomp` / `StaticAteMixed`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_bayesian_gcomp_generalized_adjustment_static_ate_mixed() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "bayesian.gcomp",
        "StaticAteMixed",
    );
}

/// The 36 supported cells of `generalized.adjustment` / `bayesian.temporal.gcomp` / `TemporalEffectClass` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_bayesian_temporal_gcomp_generalized_adjustment_temporal_effect_class() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "bayesian.temporal.gcomp",
        "TemporalEffectClass",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `bayesian.temporal.gcomp` / `TemporalEffectClass`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_bayesian_temporal_gcomp_generalized_adjustment_temporal_effect_class() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "bayesian.temporal.gcomp",
        "TemporalEffectClass",
    );
}

/// The 96 supported cells of `generalized.adjustment` / `response.temporal.bayesian` / `TemporalResponseClass` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_temporal_bayesian_generalized_adjustment_temporal_response_class() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.temporal.bayesian",
        "TemporalResponseClass",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.temporal.bayesian` / `TemporalResponseClass`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_temporal_bayesian_generalized_adjustment_temporal_response_class() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.temporal.bayesian",
        "TemporalResponseClass",
    );
}

/// The 6 supported cells of `generalized.adjustment` / `temporal.mediation.bayesian` / `TemporalMediationCpdag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_mediation_bayesian_generalized_adjustment_temporal_mediation_cpdag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "temporal.mediation.bayesian",
        "TemporalMediationCpdag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `temporal.mediation.bayesian` / `TemporalMediationCpdag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_mediation_bayesian_generalized_adjustment_temporal_mediation_cpdag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "temporal.mediation.bayesian",
        "TemporalMediationCpdag",
    );
}

/// The 3 supported cells of `backdoor.adjustment` / `conditional.linear.adjustment` / `GraphPosteriorConditionalEffect` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_conditional_linear_adjustment_backdoor_adjustment_graph_posterior_conditional_effect()
 {
    route_completes_the_compiler_path(
        "backdoor.adjustment",
        "conditional.linear.adjustment",
        "GraphPosteriorConditionalEffect",
    );
}

/// Every ninth supported cell of `backdoor.adjustment` / `conditional.linear.adjustment` / `GraphPosteriorConditionalEffect`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_conditional_linear_adjustment_backdoor_adjustment_graph_posterior_conditional_effect() {
    route_replays_to_the_published_number(
        "backdoor.adjustment",
        "conditional.linear.adjustment",
        "GraphPosteriorConditionalEffect",
    );
}

/// The 3 supported cells of `backdoor.adjustment` / `conditional.bayesian` / `GraphPosteriorConditionalEffect` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_conditional_bayesian_backdoor_adjustment_graph_posterior_conditional_effect() {
    route_completes_the_compiler_path(
        "backdoor.adjustment",
        "conditional.bayesian",
        "GraphPosteriorConditionalEffect",
    );
}

/// Every ninth supported cell of `backdoor.adjustment` / `conditional.bayesian` / `GraphPosteriorConditionalEffect`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_conditional_bayesian_backdoor_adjustment_graph_posterior_conditional_effect() {
    route_replays_to_the_published_number(
        "backdoor.adjustment",
        "conditional.bayesian",
        "GraphPosteriorConditionalEffect",
    );
}

/// The 48 supported cells of `general.id` / `functional.distribution` / `DistributionMixed` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_distribution_general_id_distribution_mixed() {
    route_completes_the_compiler_path("general.id", "functional.distribution", "DistributionMixed");
}

/// Every ninth supported cell of `general.id` / `functional.distribution` / `DistributionMixed`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_distribution_general_id_distribution_mixed() {
    route_replays_to_the_published_number(
        "general.id",
        "functional.distribution",
        "DistributionMixed",
    );
}

/// The 48 supported cells of `general.id` / `functional.effect` / `MixedAdmgResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_general_id_mixed_admg_response() {
    route_completes_the_compiler_path("general.id", "functional.effect", "MixedAdmgResponse");
}

/// Every ninth supported cell of `general.id` / `functional.effect` / `MixedAdmgResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_general_id_mixed_admg_response() {
    route_replays_to_the_published_number("general.id", "functional.effect", "MixedAdmgResponse");
}

/// The 6 supported cells of `temporal.mediation` / `temporal.mediation` / `GraphPosteriorTemporalMediation` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_mediation_temporal_mediation_graph_posterior_temporal_mediation() {
    route_completes_the_compiler_path(
        "temporal.mediation",
        "temporal.mediation",
        "GraphPosteriorTemporalMediation",
    );
}

/// Every ninth supported cell of `temporal.mediation` / `temporal.mediation` / `GraphPosteriorTemporalMediation`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_mediation_temporal_mediation_graph_posterior_temporal_mediation() {
    route_replays_to_the_published_number(
        "temporal.mediation",
        "temporal.mediation",
        "GraphPosteriorTemporalMediation",
    );
}

/// The 6 supported cells of `gcm.parametric` / `gcm.fit.bayesian` / `GcmDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_fit_bayesian_gcm_parametric_gcm_dag() {
    route_completes_the_compiler_path("gcm.parametric", "gcm.fit.bayesian", "GcmDag");
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.fit.bayesian` / `GcmDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_fit_bayesian_gcm_parametric_gcm_dag() {
    route_replays_to_the_published_number("gcm.parametric", "gcm.fit.bayesian", "GcmDag");
}

/// The 6 supported cells of `gcm.parametric` / `gcm.attribution.bayesian` / `GcmDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_attribution_bayesian_gcm_parametric_gcm_dag() {
    route_completes_the_compiler_path("gcm.parametric", "gcm.attribution.bayesian", "GcmDag");
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.attribution.bayesian` / `GcmDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_attribution_bayesian_gcm_parametric_gcm_dag() {
    route_replays_to_the_published_number("gcm.parametric", "gcm.attribution.bayesian", "GcmDag");
}

/// The 12 supported cells of `gcm.parametric` / `gcm.fit` / `GcmTemporal` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_fit_gcm_parametric_gcm_temporal() {
    route_completes_the_compiler_path("gcm.parametric", "gcm.fit", "GcmTemporal");
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.fit` / `GcmTemporal`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_fit_gcm_parametric_gcm_temporal() {
    route_replays_to_the_published_number("gcm.parametric", "gcm.fit", "GcmTemporal");
}

/// The 6 supported cells of `gcm.parametric` / `gcm.fit.bayesian` / `GcmTemporal` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_fit_bayesian_gcm_parametric_gcm_temporal() {
    route_completes_the_compiler_path("gcm.parametric", "gcm.fit.bayesian", "GcmTemporal");
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.fit.bayesian` / `GcmTemporal`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_fit_bayesian_gcm_parametric_gcm_temporal() {
    route_replays_to_the_published_number("gcm.parametric", "gcm.fit.bayesian", "GcmTemporal");
}

/// The 6 supported cells of `gcm.parametric` / `gcm.attribution.bayesian` / `GcmTemporal` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_attribution_bayesian_gcm_parametric_gcm_temporal() {
    route_completes_the_compiler_path("gcm.parametric", "gcm.attribution.bayesian", "GcmTemporal");
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.attribution.bayesian` / `GcmTemporal`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_attribution_bayesian_gcm_parametric_gcm_temporal() {
    route_replays_to_the_published_number(
        "gcm.parametric",
        "gcm.attribution.bayesian",
        "GcmTemporal",
    );
}

/// The 36 supported cells of `gcm.parametric` / `gcm.fit` / `GcmClass` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_fit_gcm_parametric_gcm_class() {
    route_completes_the_compiler_path("gcm.parametric", "gcm.fit", "GcmClass");
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.fit` / `GcmClass`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_fit_gcm_parametric_gcm_class() {
    route_replays_to_the_published_number("gcm.parametric", "gcm.fit", "GcmClass");
}

/// The 18 supported cells of `gcm.parametric` / `gcm.fit.bayesian` / `GcmClass` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_fit_bayesian_gcm_parametric_gcm_class() {
    route_completes_the_compiler_path("gcm.parametric", "gcm.fit.bayesian", "GcmClass");
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.fit.bayesian` / `GcmClass`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_fit_bayesian_gcm_parametric_gcm_class() {
    route_replays_to_the_published_number("gcm.parametric", "gcm.fit.bayesian", "GcmClass");
}

/// The 18 supported cells of `gcm.parametric` / `gcm.attribution.bayesian` / `GcmClass` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_attribution_bayesian_gcm_parametric_gcm_class() {
    route_completes_the_compiler_path("gcm.parametric", "gcm.attribution.bayesian", "GcmClass");
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.attribution.bayesian` / `GcmClass`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_attribution_bayesian_gcm_parametric_gcm_class() {
    route_replays_to_the_published_number("gcm.parametric", "gcm.attribution.bayesian", "GcmClass");
}

/// The 36 supported cells of `gcm.parametric` / `gcm.fit` / `GcmTemporalClass` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_fit_gcm_parametric_gcm_temporal_class() {
    route_completes_the_compiler_path("gcm.parametric", "gcm.fit", "GcmTemporalClass");
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.fit` / `GcmTemporalClass`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_fit_gcm_parametric_gcm_temporal_class() {
    route_replays_to_the_published_number("gcm.parametric", "gcm.fit", "GcmTemporalClass");
}

/// The 18 supported cells of `gcm.parametric` / `gcm.fit.bayesian` / `GcmTemporalClass` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_fit_bayesian_gcm_parametric_gcm_temporal_class() {
    route_completes_the_compiler_path("gcm.parametric", "gcm.fit.bayesian", "GcmTemporalClass");
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.fit.bayesian` / `GcmTemporalClass`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_fit_bayesian_gcm_parametric_gcm_temporal_class() {
    route_replays_to_the_published_number("gcm.parametric", "gcm.fit.bayesian", "GcmTemporalClass");
}

/// The 18 supported cells of `gcm.parametric` / `gcm.attribution.bayesian` / `GcmTemporalClass` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_attribution_bayesian_gcm_parametric_gcm_temporal_class() {
    route_completes_the_compiler_path(
        "gcm.parametric",
        "gcm.attribution.bayesian",
        "GcmTemporalClass",
    );
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.attribution.bayesian` / `GcmTemporalClass`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_attribution_bayesian_gcm_parametric_gcm_temporal_class() {
    route_replays_to_the_published_number(
        "gcm.parametric",
        "gcm.attribution.bayesian",
        "GcmTemporalClass",
    );
}

/// The 60 supported cells of `gcm.parametric` / `gcm.fit` / `GraphPosteriorCrossWorld` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_fit_gcm_parametric_graph_posterior_cross_world() {
    route_completes_the_compiler_path("gcm.parametric", "gcm.fit", "GraphPosteriorCrossWorld");
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.fit` / `GraphPosteriorCrossWorld`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_fit_gcm_parametric_graph_posterior_cross_world() {
    route_replays_to_the_published_number("gcm.parametric", "gcm.fit", "GraphPosteriorCrossWorld");
}

/// The 24 supported cells of `gcm.parametric` / `gcm.fit.bayesian` / `GraphPosteriorCrossWorld` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_fit_bayesian_gcm_parametric_graph_posterior_cross_world() {
    route_completes_the_compiler_path(
        "gcm.parametric",
        "gcm.fit.bayesian",
        "GraphPosteriorCrossWorld",
    );
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.fit.bayesian` / `GraphPosteriorCrossWorld`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_fit_bayesian_gcm_parametric_graph_posterior_cross_world() {
    route_replays_to_the_published_number(
        "gcm.parametric",
        "gcm.fit.bayesian",
        "GraphPosteriorCrossWorld",
    );
}

/// The 24 supported cells of `gcm.parametric` / `gcm.attribution.bayesian` / `GraphPosteriorCrossWorld` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_attribution_bayesian_gcm_parametric_graph_posterior_cross_world() {
    route_completes_the_compiler_path(
        "gcm.parametric",
        "gcm.attribution.bayesian",
        "GraphPosteriorCrossWorld",
    );
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.attribution.bayesian` / `GraphPosteriorCrossWorld`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_attribution_bayesian_gcm_parametric_graph_posterior_cross_world() {
    route_replays_to_the_published_number(
        "gcm.parametric",
        "gcm.attribution.bayesian",
        "GraphPosteriorCrossWorld",
    );
}

/// The 48 supported cells of `transport.sid` / `transport.trial_ipw` / `TransportMixed` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_transport_trial_ipw_transport_sid_transport_mixed() {
    route_completes_the_compiler_path("transport.sid", "transport.trial_ipw", "TransportMixed");
}

/// Every ninth supported cell of `transport.sid` / `transport.trial_ipw` / `TransportMixed`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_transport_trial_ipw_transport_sid_transport_mixed() {
    route_replays_to_the_published_number("transport.sid", "transport.trial_ipw", "TransportMixed");
}

/// The 48 supported cells of `transport.sid` / `transport.trial_bayesian_bootstrap` / `TransportMixed` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_transport_trial_bayesian_bootstrap_transport_sid_transport_mixed() {
    route_completes_the_compiler_path(
        "transport.sid",
        "transport.trial_bayesian_bootstrap",
        "TransportMixed",
    );
}

/// Every ninth supported cell of `transport.sid` / `transport.trial_bayesian_bootstrap` / `TransportMixed`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_transport_trial_bayesian_bootstrap_transport_sid_transport_mixed() {
    route_replays_to_the_published_number(
        "transport.sid",
        "transport.trial_bayesian_bootstrap",
        "TransportMixed",
    );
}

/// The 48 supported cells of `interference.design` / `interference.ht_hajek` / `InterferenceDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_interference_ht_hajek_interference_design_interference_dag() {
    route_completes_the_compiler_path(
        "interference.design",
        "interference.ht_hajek",
        "InterferenceDag",
    );
}

/// Every ninth supported cell of `interference.design` / `interference.ht_hajek` / `InterferenceDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_interference_ht_hajek_interference_design_interference_dag() {
    route_replays_to_the_published_number(
        "interference.design",
        "interference.ht_hajek",
        "InterferenceDag",
    );
}

/// The 6 supported cells of `generalized.adjustment` / `conditional.linear.adjustment` / `GraphPosteriorConditionalEffect` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_conditional_linear_adjustment_generalized_adjustment_graph_posterior_conditional_effect()
 {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "conditional.linear.adjustment",
        "GraphPosteriorConditionalEffect",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `conditional.linear.adjustment` / `GraphPosteriorConditionalEffect`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_conditional_linear_adjustment_generalized_adjustment_graph_posterior_conditional_effect()
{
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "conditional.linear.adjustment",
        "GraphPosteriorConditionalEffect",
    );
}

/// The 6 supported cells of `generalized.adjustment` / `conditional.bayesian` / `GraphPosteriorConditionalEffect` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_conditional_bayesian_generalized_adjustment_graph_posterior_conditional_effect() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "conditional.bayesian",
        "GraphPosteriorConditionalEffect",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `conditional.bayesian` / `GraphPosteriorConditionalEffect`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_conditional_bayesian_generalized_adjustment_graph_posterior_conditional_effect() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "conditional.bayesian",
        "GraphPosteriorConditionalEffect",
    );
}

/// The 42 supported cells of `generalized.adjustment` / `response.kennedy_dr` / `GraphPosteriorStaticResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_kennedy_dr_generalized_adjustment_graph_posterior_static_response() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.kennedy_dr",
        "GraphPosteriorStaticResponse",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.kennedy_dr` / `GraphPosteriorStaticResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_kennedy_dr_generalized_adjustment_graph_posterior_static_response() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.kennedy_dr",
        "GraphPosteriorStaticResponse",
    );
}

/// The 12 supported cells of `generalized.adjustment` / `response.bayesian` / `GraphPosteriorStaticResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_bayesian_generalized_adjustment_graph_posterior_static_response() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.bayesian",
        "GraphPosteriorStaticResponse",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.bayesian` / `GraphPosteriorStaticResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_bayesian_generalized_adjustment_graph_posterior_static_response() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.bayesian",
        "GraphPosteriorStaticResponse",
    );
}

/// The 6 supported cells of `generalized.adjustment` / `response.intervention_gcomp` / `GraphPosteriorStaticResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_intervention_gcomp_generalized_adjustment_graph_posterior_static_response()
 {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.intervention_gcomp",
        "GraphPosteriorStaticResponse",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.intervention_gcomp` / `GraphPosteriorStaticResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_intervention_gcomp_generalized_adjustment_graph_posterior_static_response() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.intervention_gcomp",
        "GraphPosteriorStaticResponse",
    );
}

/// The 42 supported cells of `temporal.backdoor.unfolded` / `temporal.linear.adjustment` / `TemporalCrossWorldDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_linear_adjustment_temporal_backdoor_unfolded_temporal_cross_world_dag() {
    route_completes_the_compiler_path(
        "temporal.backdoor.unfolded",
        "temporal.linear.adjustment",
        "TemporalCrossWorldDag",
    );
}

/// Every ninth supported cell of `temporal.backdoor.unfolded` / `temporal.linear.adjustment` / `TemporalCrossWorldDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_linear_adjustment_temporal_backdoor_unfolded_temporal_cross_world_dag() {
    route_replays_to_the_published_number(
        "temporal.backdoor.unfolded",
        "temporal.linear.adjustment",
        "TemporalCrossWorldDag",
    );
}

/// The 6 supported cells of `temporal.backdoor.unfolded` / `bayesian.temporal.gcomp` / `TemporalCrossWorldDag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_bayesian_temporal_gcomp_temporal_backdoor_unfolded_temporal_cross_world_dag() {
    route_completes_the_compiler_path(
        "temporal.backdoor.unfolded",
        "bayesian.temporal.gcomp",
        "TemporalCrossWorldDag",
    );
}

/// Every ninth supported cell of `temporal.backdoor.unfolded` / `bayesian.temporal.gcomp` / `TemporalCrossWorldDag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_bayesian_temporal_gcomp_temporal_backdoor_unfolded_temporal_cross_world_dag() {
    route_replays_to_the_published_number(
        "temporal.backdoor.unfolded",
        "bayesian.temporal.gcomp",
        "TemporalCrossWorldDag",
    );
}

/// The 96 supported cells of `generalized.adjustment` / `temporal.linear.adjustment` / `TemporalCrossWorldClass` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_linear_adjustment_generalized_adjustment_temporal_cross_world_class() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "temporal.linear.adjustment",
        "TemporalCrossWorldClass",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `temporal.linear.adjustment` / `TemporalCrossWorldClass`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_linear_adjustment_generalized_adjustment_temporal_cross_world_class() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "temporal.linear.adjustment",
        "TemporalCrossWorldClass",
    );
}

/// The 24 supported cells of `generalized.adjustment` / `temporal.linear.adjustment` / `GraphPosteriorTemporalEffect` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_linear_adjustment_generalized_adjustment_graph_posterior_temporal_effect()
{
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "temporal.linear.adjustment",
        "GraphPosteriorTemporalEffect",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `temporal.linear.adjustment` / `GraphPosteriorTemporalEffect`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_linear_adjustment_generalized_adjustment_graph_posterior_temporal_effect() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "temporal.linear.adjustment",
        "GraphPosteriorTemporalEffect",
    );
}

/// The 48 supported cells of `generalized.adjustment` / `temporal.linear.adjustment` / `GraphPosteriorCrossWorld` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_linear_adjustment_generalized_adjustment_graph_posterior_cross_world() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "temporal.linear.adjustment",
        "GraphPosteriorCrossWorld",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `temporal.linear.adjustment` / `GraphPosteriorCrossWorld`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_linear_adjustment_generalized_adjustment_graph_posterior_cross_world() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "temporal.linear.adjustment",
        "GraphPosteriorCrossWorld",
    );
}

/// The 72 supported cells of `path_specific.natural` / `functional.effect` / `PathSpecificMixed` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_path_specific_natural_path_specific_mixed() {
    route_completes_the_compiler_path(
        "path_specific.natural",
        "functional.effect",
        "PathSpecificMixed",
    );
}

/// Every ninth supported cell of `path_specific.natural` / `functional.effect` / `PathSpecificMixed`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_path_specific_natural_path_specific_mixed() {
    route_replays_to_the_published_number(
        "path_specific.natural",
        "functional.effect",
        "PathSpecificMixed",
    );
}

/// The 36 supported cells of `path_specific.natural` / `functional.effect` / `PathSpecificCpdag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_path_specific_natural_path_specific_cpdag() {
    route_completes_the_compiler_path(
        "path_specific.natural",
        "functional.effect",
        "PathSpecificCpdag",
    );
}

/// Every ninth supported cell of `path_specific.natural` / `functional.effect` / `PathSpecificCpdag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_path_specific_natural_path_specific_cpdag() {
    route_replays_to_the_published_number(
        "path_specific.natural",
        "functional.effect",
        "PathSpecificCpdag",
    );
}

/// The 36 supported cells of `path_specific.natural` / `functional.effect` / `PathSpecificPag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_path_specific_natural_path_specific_pag() {
    route_completes_the_compiler_path(
        "path_specific.natural",
        "functional.effect",
        "PathSpecificPag",
    );
}

/// Every ninth supported cell of `path_specific.natural` / `functional.effect` / `PathSpecificPag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_path_specific_natural_path_specific_pag() {
    route_replays_to_the_published_number(
        "path_specific.natural",
        "functional.effect",
        "PathSpecificPag",
    );
}

/// The 3 supported cells of `generalized.adjustment` / `response.bayesian` / `CodeterminedJoint` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_bayesian_generalized_adjustment_codetermined_joint() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.bayesian",
        "CodeterminedJoint",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.bayesian` / `CodeterminedJoint`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_bayesian_generalized_adjustment_codetermined_joint() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.bayesian",
        "CodeterminedJoint",
    );
}

/// The 12 supported cells of `general.id` / `functional.effect` / `GraphPosteriorConditionalEffect` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_general_id_graph_posterior_conditional_effect() {
    route_completes_the_compiler_path(
        "general.id",
        "functional.effect",
        "GraphPosteriorConditionalEffect",
    );
}

/// Every ninth supported cell of `general.id` / `functional.effect` / `GraphPosteriorConditionalEffect`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_general_id_graph_posterior_conditional_effect() {
    route_replays_to_the_published_number(
        "general.id",
        "functional.effect",
        "GraphPosteriorConditionalEffect",
    );
}

/// The 18 supported cells of `general.id` / `functional.effect` / `GraphPosteriorCrossWorld` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_general_id_graph_posterior_cross_world() {
    route_completes_the_compiler_path(
        "general.id",
        "functional.effect",
        "GraphPosteriorCrossWorld",
    );
}

/// Every ninth supported cell of `general.id` / `functional.effect` / `GraphPosteriorCrossWorld`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_general_id_graph_posterior_cross_world() {
    route_replays_to_the_published_number(
        "general.id",
        "functional.effect",
        "GraphPosteriorCrossWorld",
    );
}

/// The 12 supported cells of `generalized.adjustment` / `response.riesz_ade` / `GraphPosteriorStaticResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_riesz_ade_generalized_adjustment_graph_posterior_static_response() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.riesz_ade",
        "GraphPosteriorStaticResponse",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.riesz_ade` / `GraphPosteriorStaticResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_riesz_ade_generalized_adjustment_graph_posterior_static_response() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.riesz_ade",
        "GraphPosteriorStaticResponse",
    );
}

/// The 18 supported cells of `response.backdoor` / `response.riesz_ade` / `GraphPosteriorStaticResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_riesz_ade_response_backdoor_graph_posterior_static_response() {
    route_completes_the_compiler_path(
        "response.backdoor",
        "response.riesz_ade",
        "GraphPosteriorStaticResponse",
    );
}

/// Every ninth supported cell of `response.backdoor` / `response.riesz_ade` / `GraphPosteriorStaticResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_riesz_ade_response_backdoor_graph_posterior_static_response() {
    route_replays_to_the_published_number(
        "response.backdoor",
        "response.riesz_ade",
        "GraphPosteriorStaticResponse",
    );
}

/// The 24 supported cells of `generalized.adjustment` / `response.gam_derivative` / `GraphPosteriorStaticResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_gam_derivative_generalized_adjustment_graph_posterior_static_response() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.gam_derivative",
        "GraphPosteriorStaticResponse",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.gam_derivative` / `GraphPosteriorStaticResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_gam_derivative_generalized_adjustment_graph_posterior_static_response() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.gam_derivative",
        "GraphPosteriorStaticResponse",
    );
}

/// The 36 supported cells of `response.backdoor` / `response.gam_derivative` / `GraphPosteriorStaticResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_gam_derivative_response_backdoor_graph_posterior_static_response() {
    route_completes_the_compiler_path(
        "response.backdoor",
        "response.gam_derivative",
        "GraphPosteriorStaticResponse",
    );
}

/// Every ninth supported cell of `response.backdoor` / `response.gam_derivative` / `GraphPosteriorStaticResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_gam_derivative_response_backdoor_graph_posterior_static_response() {
    route_replays_to_the_published_number(
        "response.backdoor",
        "response.gam_derivative",
        "GraphPosteriorStaticResponse",
    );
}

/// The 36 supported cells of `generalized.adjustment` / `temporal.response.gcomp` / `TemporalResponseAdmg` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_response_gcomp_generalized_adjustment_temporal_response_admg() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "temporal.response.gcomp",
        "TemporalResponseAdmg",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `temporal.response.gcomp` / `TemporalResponseAdmg`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_response_gcomp_generalized_adjustment_temporal_response_admg() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "temporal.response.gcomp",
        "TemporalResponseAdmg",
    );
}

/// The 36 supported cells of `generalized.adjustment` / `response.temporal.bayesian` / `TemporalResponseAdmg` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_temporal_bayesian_generalized_adjustment_temporal_response_admg() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.temporal.bayesian",
        "TemporalResponseAdmg",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.temporal.bayesian` / `TemporalResponseAdmg`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_temporal_bayesian_generalized_adjustment_temporal_response_admg() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.temporal.bayesian",
        "TemporalResponseAdmg",
    );
}

/// The 36 supported cells of `generalized.adjustment` / `response.kennedy_dr` / `MixedAdmgResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_kennedy_dr_generalized_adjustment_mixed_admg_response() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.kennedy_dr",
        "MixedAdmgResponse",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.kennedy_dr` / `MixedAdmgResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_kennedy_dr_generalized_adjustment_mixed_admg_response() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.kennedy_dr",
        "MixedAdmgResponse",
    );
}

/// The 12 supported cells of `generalized.adjustment` / `response.riesz_ade` / `StaticResponseCpdag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_riesz_ade_generalized_adjustment_static_response_cpdag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.riesz_ade",
        "StaticResponseCpdag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.riesz_ade` / `StaticResponseCpdag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_riesz_ade_generalized_adjustment_static_response_cpdag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.riesz_ade",
        "StaticResponseCpdag",
    );
}

/// The 12 supported cells of `generalized.adjustment` / `response.riesz_ade` / `StaticResponsePag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_riesz_ade_generalized_adjustment_static_response_pag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.riesz_ade",
        "StaticResponsePag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.riesz_ade` / `StaticResponsePag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_riesz_ade_generalized_adjustment_static_response_pag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.riesz_ade",
        "StaticResponsePag",
    );
}

/// The 12 supported cells of `generalized.adjustment` / `response.riesz_ade` / `MixedAdmgResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_riesz_ade_generalized_adjustment_mixed_admg_response() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.riesz_ade",
        "MixedAdmgResponse",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.riesz_ade` / `MixedAdmgResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_riesz_ade_generalized_adjustment_mixed_admg_response() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.riesz_ade",
        "MixedAdmgResponse",
    );
}

/// The 24 supported cells of `generalized.adjustment` / `response.gam_derivative` / `StaticResponseCpdag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_gam_derivative_generalized_adjustment_static_response_cpdag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.gam_derivative",
        "StaticResponseCpdag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.gam_derivative` / `StaticResponseCpdag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_gam_derivative_generalized_adjustment_static_response_cpdag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.gam_derivative",
        "StaticResponseCpdag",
    );
}

/// The 24 supported cells of `generalized.adjustment` / `response.gam_derivative` / `StaticResponsePag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_gam_derivative_generalized_adjustment_static_response_pag() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.gam_derivative",
        "StaticResponsePag",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.gam_derivative` / `StaticResponsePag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_gam_derivative_generalized_adjustment_static_response_pag() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.gam_derivative",
        "StaticResponsePag",
    );
}

/// The 24 supported cells of `generalized.adjustment` / `response.gam_derivative` / `MixedAdmgResponse` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_response_gam_derivative_generalized_adjustment_mixed_admg_response() {
    route_completes_the_compiler_path(
        "generalized.adjustment",
        "response.gam_derivative",
        "MixedAdmgResponse",
    );
}

/// Every ninth supported cell of `generalized.adjustment` / `response.gam_derivative` / `MixedAdmgResponse`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_response_gam_derivative_generalized_adjustment_mixed_admg_response() {
    route_replays_to_the_published_number(
        "generalized.adjustment",
        "response.gam_derivative",
        "MixedAdmgResponse",
    );
}

/// The 24 supported cells of `transport.sid` / `transport.trial_ipw` / `GraphPosteriorTransport` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_transport_trial_ipw_transport_sid_graph_posterior_transport() {
    route_completes_the_compiler_path(
        "transport.sid",
        "transport.trial_ipw",
        "GraphPosteriorTransport",
    );
}

/// Every ninth supported cell of `transport.sid` / `transport.trial_ipw` / `GraphPosteriorTransport`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_transport_trial_ipw_transport_sid_graph_posterior_transport() {
    route_replays_to_the_published_number(
        "transport.sid",
        "transport.trial_ipw",
        "GraphPosteriorTransport",
    );
}

/// The 24 supported cells of `transport.sid` / `transport.trial_bayesian_bootstrap` / `GraphPosteriorTransport` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_transport_trial_bayesian_bootstrap_transport_sid_graph_posterior_transport() {
    route_completes_the_compiler_path(
        "transport.sid",
        "transport.trial_bayesian_bootstrap",
        "GraphPosteriorTransport",
    );
}

/// Every ninth supported cell of `transport.sid` / `transport.trial_bayesian_bootstrap` / `GraphPosteriorTransport`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_transport_trial_bayesian_bootstrap_transport_sid_graph_posterior_transport() {
    route_replays_to_the_published_number(
        "transport.sid",
        "transport.trial_bayesian_bootstrap",
        "GraphPosteriorTransport",
    );
}

/// The 24 supported cells of `interference.design` / `interference.ht_hajek` / `GraphPosteriorInterference` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_interference_ht_hajek_interference_design_graph_posterior_interference() {
    route_completes_the_compiler_path(
        "interference.design",
        "interference.ht_hajek",
        "GraphPosteriorInterference",
    );
}

/// Every ninth supported cell of `interference.design` / `interference.ht_hajek` / `GraphPosteriorInterference`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_interference_ht_hajek_interference_design_graph_posterior_interference() {
    route_replays_to_the_published_number(
        "interference.design",
        "interference.ht_hajek",
        "GraphPosteriorInterference",
    );
}

/// The 24 supported cells of `interference.design` / `interference.bayesian_gaussian` / `GraphPosteriorInterference` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_interference_bayesian_gaussian_interference_design_graph_posterior_interference() {
    route_completes_the_compiler_path(
        "interference.design",
        "interference.bayesian_gaussian",
        "GraphPosteriorInterference",
    );
}

/// Every ninth supported cell of `interference.design` / `interference.bayesian_gaussian` / `GraphPosteriorInterference`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_interference_bayesian_gaussian_interference_design_graph_posterior_interference() {
    route_replays_to_the_published_number(
        "interference.design",
        "interference.bayesian_gaussian",
        "GraphPosteriorInterference",
    );
}

/// The 36 supported cells of `general.id` / `functional.effect` / `CounterfactualClass` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_general_id_counterfactual_class() {
    route_completes_the_compiler_path("general.id", "functional.effect", "CounterfactualClass");
}

/// Every ninth supported cell of `general.id` / `functional.effect` / `CounterfactualClass`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_general_id_counterfactual_class() {
    route_replays_to_the_published_number("general.id", "functional.effect", "CounterfactualClass");
}

/// The 12 supported cells of `gcm.parametric` / `gcm.fit` / `CounterfactualClass` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_gcm_fit_gcm_parametric_counterfactual_class() {
    route_completes_the_compiler_path("gcm.parametric", "gcm.fit", "CounterfactualClass");
}

/// Every ninth supported cell of `gcm.parametric` / `gcm.fit` / `CounterfactualClass`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_gcm_fit_gcm_parametric_counterfactual_class() {
    route_replays_to_the_published_number("gcm.parametric", "gcm.fit", "CounterfactualClass");
}

/// The 84 supported cells of `path_specific.natural` / `functional.effect` / `GraphPosteriorCrossWorld` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_path_specific_natural_graph_posterior_cross_world() {
    route_completes_the_compiler_path(
        "path_specific.natural",
        "functional.effect",
        "GraphPosteriorCrossWorld",
    );
}

/// Every ninth supported cell of `path_specific.natural` / `functional.effect` / `GraphPosteriorCrossWorld`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_path_specific_natural_graph_posterior_cross_world() {
    route_replays_to_the_published_number(
        "path_specific.natural",
        "functional.effect",
        "GraphPosteriorCrossWorld",
    );
}

/// The 24 supported cells of `temporal.backdoor.unfolded` / `temporal.linear.adjustment` / `GraphPosteriorCrossWorld` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_temporal_linear_adjustment_temporal_backdoor_unfolded_graph_posterior_cross_world()
{
    route_completes_the_compiler_path(
        "temporal.backdoor.unfolded",
        "temporal.linear.adjustment",
        "GraphPosteriorCrossWorld",
    );
}

/// Every ninth supported cell of `temporal.backdoor.unfolded` / `temporal.linear.adjustment` / `GraphPosteriorCrossWorld`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_temporal_linear_adjustment_temporal_backdoor_unfolded_graph_posterior_cross_world() {
    route_replays_to_the_published_number(
        "temporal.backdoor.unfolded",
        "temporal.linear.adjustment",
        "GraphPosteriorCrossWorld",
    );
}

/// The 48 supported cells of `general.id` / `functional.effect` / `TemporalEffectAdmg` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_general_id_temporal_effect_admg() {
    route_completes_the_compiler_path("general.id", "functional.effect", "TemporalEffectAdmg");
}

/// Every ninth supported cell of `general.id` / `functional.effect` / `TemporalEffectAdmg`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_general_id_temporal_effect_admg() {
    route_replays_to_the_published_number("general.id", "functional.effect", "TemporalEffectAdmg");
}

/// The 24 supported cells of `general.id` / `functional.effect` / `GraphPosteriorTemporalEffect` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_general_id_graph_posterior_temporal_effect() {
    route_completes_the_compiler_path(
        "general.id",
        "functional.effect",
        "GraphPosteriorTemporalEffect",
    );
}

/// Every ninth supported cell of `general.id` / `functional.effect` / `GraphPosteriorTemporalEffect`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_general_id_graph_posterior_temporal_effect() {
    route_replays_to_the_published_number(
        "general.id",
        "functional.effect",
        "GraphPosteriorTemporalEffect",
    );
}

/// The 12 supported cells of `path_specific.natural` / `functional.effect` / `TemporalMediationAdmg` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_path_specific_natural_temporal_mediation_admg() {
    route_completes_the_compiler_path(
        "path_specific.natural",
        "functional.effect",
        "TemporalMediationAdmg",
    );
}

/// Every ninth supported cell of `path_specific.natural` / `functional.effect` / `TemporalMediationAdmg`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_path_specific_natural_temporal_mediation_admg() {
    route_replays_to_the_published_number(
        "path_specific.natural",
        "functional.effect",
        "TemporalMediationAdmg",
    );
}

/// The 12 supported cells of `path_specific.natural` / `functional.effect` / `GraphPosteriorTemporalMediation` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_path_specific_natural_graph_posterior_temporal_mediation() {
    route_completes_the_compiler_path(
        "path_specific.natural",
        "functional.effect",
        "GraphPosteriorTemporalMediation",
    );
}

/// Every ninth supported cell of `path_specific.natural` / `functional.effect` / `GraphPosteriorTemporalMediation`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_path_specific_natural_graph_posterior_temporal_mediation() {
    route_replays_to_the_published_number(
        "path_specific.natural",
        "functional.effect",
        "GraphPosteriorTemporalMediation",
    );
}

/// The 12 supported cells of `path_specific.natural` / `functional.effect` / `TemporalMediationPag` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_effect_path_specific_natural_temporal_mediation_pag() {
    route_completes_the_compiler_path(
        "path_specific.natural",
        "functional.effect",
        "TemporalMediationPag",
    );
}

/// Every ninth supported cell of `path_specific.natural` / `functional.effect` / `TemporalMediationPag`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_effect_path_specific_natural_temporal_mediation_pag() {
    route_replays_to_the_published_number(
        "path_specific.natural",
        "functional.effect",
        "TemporalMediationPag",
    );
}

/// The 30 supported cells of `general.id` / `functional.distribution` / `GraphPosteriorCrossWorld` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_functional_distribution_general_id_graph_posterior_cross_world() {
    route_completes_the_compiler_path(
        "general.id",
        "functional.distribution",
        "GraphPosteriorCrossWorld",
    );
}

/// Every ninth supported cell of `general.id` / `functional.distribution` / `GraphPosteriorCrossWorld`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_functional_distribution_general_id_graph_posterior_cross_world() {
    route_replays_to_the_published_number(
        "general.id",
        "functional.distribution",
        "GraphPosteriorCrossWorld",
    );
}

/// The 6 supported cells of `path_specific.natural` / `mediation.linear` / `GraphPosteriorCrossWorld` run the
/// compiler path with real estimators and the route the committed route file records.
#[test]
fn compiler_path_mediation_linear_path_specific_natural_graph_posterior_cross_world() {
    route_completes_the_compiler_path(
        "path_specific.natural",
        "mediation.linear",
        "GraphPosteriorCrossWorld",
    );
}

/// Every ninth supported cell of `path_specific.natural` / `mediation.linear` / `GraphPosteriorCrossWorld`, its first
/// always, replays bit for bit; a fresh consumer reads back the number the route published.
#[test]
fn replay_mediation_linear_path_specific_natural_graph_posterior_cross_world() {
    route_replays_to_the_published_number(
        "path_specific.natural",
        "mediation.linear",
        "GraphPosteriorCrossWorld",
    );
}
// END generated route tests

/// Bind `data` on a new branch, materialize and estimate it, then adopt the branch as the handle.
/// A failure leaves the handle unchanged, as the immutable lifecycle does.
fn rebind_estimate(
    prepared: &mut antecedent::PreparedStudy,
    data: antecedent_data::TabularData,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<antecedent::StudyResult, antecedent::CausalError> {
    let branch = prepared.rebind_data(data, ctx)?.materialize(ctx)?;
    let result = branch.estimate_retained(ctx)?;
    *prepared = branch;
    Ok(result)
}

#[allow(
    clippy::mixed_attributes_style,
    reason = "the fixture retains its existing module-level lint configuration"
)]
mod temporal_admg_compiler_fixture {
    //! Setup for the temporal-ADMG derivative cells of the compiler matrix: the series, functional
    //! and study for a supplied or accepted temporal ADMG at one horizon.
    //!
    //! The series is the confounded lag-one law of
    //! `assurance/verification/conformance/response/temporal_admg_derivative_states/expected.json`: the observed confounder
    //! `z(t-1)` separates the treatment `x(t-1)` from the latent cause of `w(t-1)` and `y(t)`. The
    //! comparison of published values and refuter states with that fixture is
    //! `tests/temporal_admg_derivative_known_truth.rs`.
    //!
    // SPDX-License-Identifier: MIT OR Apache-2.0

    #![allow(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        reason = "test scaffolding builds small fixtures and one scenario is kept in one body"
    )]

    use antecedent::{AcceptedGraph, InferenceMode, RefuteSuite, Study};
    use antecedent_core::{
        CausalQuery, DerivativeScale, DerivativeWeighting, Lag, ResponseFunctional as F,
        ResponseQuery, TemporalPolicy, TemporalResponseSpec, VariableId,
    };
    use antecedent_data::TimeSeriesData;
    use antecedent_graph::TemporalAdmg;
    use serde_json::Value;
    use std::sync::Arc;

    const N: usize = 600;
    const X: u32 = 0;
    const Y: u32 = 1;
    const Z: u32 = 2;
    const W: u32 = 3;

    pub(super) fn fixture() -> Value {
        serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/response/temporal_admg_derivative_states/expected.json"
        ))
        .expect("temporal_admg_derivative_states fixture parses")
    }

    pub(super) fn number(document: &Value, key: &str) -> f64 {
        document[key].as_f64().unwrap_or_else(|| panic!("fixture lacks number `{key}`"))
    }

    fn v(i: u32) -> VariableId {
        VariableId::from_raw(i)
    }

    /// `w = sin(1.7 t + .3) + .8 l`, `z = cos(.41 t) + .5 w`, `x = 2 + .6 z + sin(.71 t) + .2 cos(.13
    /// t)`, `y(t) = 5 + 2 x(t-1) + 3 z(t-1) + .7 l(t-1) + .5 e` with the latent `l = cos(.77 t + 2)`
    /// and `e` the sum of twelve uniforms of one 64-bit LCG stream minus six, one draw per `t >= 1`.
    /// Returns the columns `x, y, z, w` as a series.
    pub(super) fn series() -> TimeSeriesData {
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
        let mut x = vec![0.0; N];
        let mut y = vec![0.0; N];
        let mut z = vec![0.0; N];
        let mut w = vec![0.0; N];
        let mut latent = vec![0.0; N];
        for t in 0..N {
            let clock = t as f64;
            latent[t] = (clock * 0.77 + 2.0).cos();
            w[t] = (clock * 1.7 + 0.3).sin() + 0.8 * latent[t];
            z[t] = (clock * 0.41).cos() + 0.5 * w[t];
            x[t] = 2.0 + 0.6 * z[t] + (clock * 0.71).sin() + 0.2 * (clock * 0.13).cos();
        }
        for t in 1..N {
            y[t] = 5.0 + 2.0 * x[t - 1] + 3.0 * z[t - 1] + 0.7 * latent[t - 1] + 0.5 * gauss();
        }
        TimeSeriesData::from_f64_columns(
            [("x", x.as_slice()), ("y", y.as_slice()), ("z", z.as_slice()), ("w", w.as_slice())],
            1,
        )
        .unwrap()
    }

    /// `z(t-1) -> x(t-1)`, `z(t-1) -> y(t)`, `x(t-1) -> y(t)`, `w(t-1) -> z(t-1)` and a latent common
    /// cause of `w(t-1)` and `y(t)`.
    fn template() -> TemporalAdmg {
        let mut graph = TemporalAdmg::empty();
        let x1 = graph.add_lagged(v(X), Lag::from_raw(1)).unwrap();
        let z1 = graph.add_lagged(v(Z), Lag::from_raw(1)).unwrap();
        let w1 = graph.add_lagged(v(W), Lag::from_raw(1)).unwrap();
        let y0 = graph.add_lagged(v(Y), Lag::CONTEMPORANEOUS).unwrap();
        graph.insert_directed(z1, x1).unwrap();
        graph.insert_directed(z1, y0).unwrap();
        graph.insert_directed(x1, y0).unwrap();
        graph.insert_directed(w1, z1).unwrap();
        graph.insert_bidirected(w1, y0).unwrap();
        graph
    }

    fn point(scale: DerivativeScale, at: f64) -> F {
        F::PointDerivative { outcome: v(Y), treatment: v(X), at, order: 1, scale }
    }

    pub(super) fn study(
        data: &TimeSeriesData,
        functional: &F,
        accepted: bool,
        inference: InferenceMode,
        suite: RefuteSuite,
    ) -> antecedent::StudyBuilder {
        let query = ResponseQuery::new(functional.clone()).with_temporal(
            TemporalResponseSpec::new(vec![1_u32], TemporalPolicy::pulse(-1), None).unwrap(),
        );
        let builder = Study::series(data.clone()).query(CausalQuery::Response(query));
        let builder = if accepted {
            builder.graph(AcceptedGraph::from(template()))
        } else {
            builder.graph(template())
        };
        builder.inference(inference).refute(suite).bootstrap_replicates(12)
    }

    /// Every functional with the reference values the fixture implies.
    pub(super) fn cases(pin: &Value, at: f64) -> Vec<(&'static str, F, Vec<f64>)> {
        let slope = number(pin, "slope_y");
        vec![
            ("point", point(DerivativeScale::Identity, at), vec![slope]),
            ("elasticity", point(DerivativeScale::LogLog, at), vec![number(pin, "elasticity")]),
            (
                "semi_treatment",
                point(DerivativeScale::LogTreatment, at),
                vec![number(pin, "semi_treatment")],
            ),
            (
                "semi_outcome",
                point(DerivativeScale::LogOutcome, at),
                vec![number(pin, "semi_outcome")],
            ),
            (
                "average",
                F::AverageDerivative {
                    outcome: v(Y),
                    treatment: v(X),
                    weighting: DerivativeWeighting::Observed,
                },
                vec![slope],
            ),
            (
                "jacobian",
                F::Jacobian {
                    outcomes: Arc::from([v(Y)]),
                    treatments: Arc::from([v(X)]),
                    at: Arc::from([at]),
                    scale: DerivativeScale::Identity,
                },
                vec![slope],
            ),
            (
                "directional",
                F::DirectionalDerivative {
                    outcomes: Arc::from([v(Y)]),
                    treatments: Arc::from([v(X)]),
                    at: Arc::from([at]),
                    direction: Arc::from([1.0]),
                },
                vec![slope],
            ),
        ]
    }
}
