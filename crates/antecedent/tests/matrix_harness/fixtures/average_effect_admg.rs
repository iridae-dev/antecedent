//! Average effect under an acyclic directed mixed graph and its temporal form: the front-door
//! functional of an ADMG whose latent confounder of treatment and outcome is a bidirected edge.
//!
//! The design is the enumerated binary table of
//! `assurance/verification/conformance/estimate/admg_frontdoor_functional` (treatment, mediator
//! and outcome with `t -> m -> y` and `t <-> y`). The truth is the front-door formula
//! `E[Y | do(t)] = sum_m P(m | t) sum_t' P(t') P(Y = 1 | t', m)` evaluated here from the counts
//! alone, whose contrast is the fixture's 0.282 (the observational contrast is 0.62). The
//! `TemporalAdmg` places each variable once at lag 0, so its functional is the static one.
//!
//! Sources: `pag_admg_numeric_pins.rs` (Frequentist, supplied and accepted),
//! `bayesian_functional_routes.rs` (Bayesian, supplied and accepted: posterior mean within 0.02
//! and the 90% interval holds the truth), `admg_frontdoor_validation_known_truth.rs` and
//! `admg_posterior_ate.rs` (graph posterior: the identified atom publishes 0.282, the directed
//! 3-cycle atom is no ADMG and keeps its mass 0.2), `temporal_admg_route_evidence.rs`
//! (`TemporalAdmg`, all structures).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::support::SupportGraphClass as G;
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, IdentifierId, InferenceMode, StructuralWeightBasis,
    Study,
};
use antecedent_core::{AverageEffectQuery, IdentificationStatus, VariableId};
use antecedent_data::TabularData;
use antecedent_discovery::adjacency_mask::{adjacency_mask_from_admg, set_edge};
use antecedent_discovery::{
    AdjacencyMask, GraphPosterior, GraphPosteriorAtomKind, SamplingSummary,
};
use antecedent_graph::{Admg, DenseNodeId, TemporalAdmg};
use antecedent_prob::InferenceDiagnostics;

use crate::matrix_harness::{Case, Run};

fn pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/admg_frontdoor_functional/expected.json"
    ))
    .unwrap()
}

fn columns(pin: &serde_json::Value) -> Vec<&str> {
    pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect()
}

fn expand_contingency(pin: &serde_json::Value) -> TabularData {
    let columns = columns(pin);
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); columns.len()];
    for cell in pin["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap()).unwrap();
        for (i, name) in columns.iter().enumerate() {
            values[i].extend(std::iter::repeat_n(cell[*name].as_f64().unwrap(), count));
        }
    }
    let pairs: Vec<(&str, &[f64])> =
        columns.iter().zip(values.iter()).map(|(name, col)| (*name, col.as_slice())).collect();
    TabularData::from_f64_columns(pairs).unwrap()
}

fn node(columns: &[&str], name: &str) -> DenseNodeId {
    DenseNodeId::from_raw(u32::try_from(columns.iter().position(|c| *c == name).unwrap()).unwrap())
}

fn admg_from_pin(pin: &serde_json::Value) -> Admg {
    let columns = columns(pin);
    let mut admg = Admg::with_variables(u32::try_from(columns.len()).unwrap());
    for edge in pin["graph"]["directed_edges"].as_array().unwrap() {
        admg.insert_directed(
            node(&columns, edge[0].as_str().unwrap()),
            node(&columns, edge[1].as_str().unwrap()),
        )
        .unwrap();
    }
    for edge in pin["graph"]["bidirected_edges"].as_array().unwrap() {
        admg.insert_bidirected(
            node(&columns, edge[0].as_str().unwrap()),
            node(&columns, edge[1].as_str().unwrap()),
        )
        .unwrap();
    }
    admg
}

fn query_from_pin(pin: &serde_json::Value) -> AverageEffectQuery {
    let columns = columns(pin);
    AverageEffectQuery::with_levels(
        VariableId::from_raw(node(&columns, pin["query"]["treatment"].as_str().unwrap()).raw()),
        VariableId::from_raw(node(&columns, pin["query"]["outcome"].as_str().unwrap()).raw()),
        pin["query"]["control_level"].as_f64().unwrap(),
        pin["query"]["active_level"].as_f64().unwrap(),
    )
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "The reference indexes and counts are bounded by the generated fixture."
)]
#[allow(
    clippy::cast_sign_loss,
    reason = "The reference indexes and counts are nonnegative in the generated fixture."
)]
/// `E[Y | do(t)] = sum_m P(m | t) sum_t' P(t') P(Y = 1 | t', m)` over the fixture counts.
fn frontdoor_interventional_mean(pin: &serde_json::Value, level: f64) -> f64 {
    let mut count = std::collections::BTreeMap::<(u8, u8, u8), f64>::new();
    for cell in pin["contingency_table"].as_array().unwrap() {
        let key = |name: &str| u8::try_from(cell[name].as_f64().unwrap().round() as u64).unwrap();
        *count.entry((key("t"), key("m"), key("y"))).or_default() +=
            cell["count"].as_u64().unwrap() as f64;
    }
    let c = |t: u8, m: u8, y: u8| count.get(&(t, m, y)).copied().unwrap_or(0.0);
    let total: f64 = count.values().sum();
    let t_total = |t: u8| {
        (0..2).flat_map(|m| (0..2).map(move |y| (m, y))).map(|(m, y)| c(t, m, y)).sum::<f64>()
    };
    let tm = |t: u8, m: u8| c(t, m, 0) + c(t, m, 1);
    let level = level.round() as u8;
    (0..2u8)
        .map(|m| {
            let p_m = tm(level, m) / t_total(level);
            let inner: f64 = (0..2u8).map(|t| (t_total(t) / total) * (c(t, m, 1) / tm(t, m))).sum();
            p_m * inner
        })
        .sum()
}

/// A directed 3-cycle: not an ADMG, so its posterior mass stays unidentified.
fn cyclic_mask(n: usize) -> AdjacencyMask {
    let mut mask = set_edge(AdjacencyMask::EMPTY, n, 0, 1, true);
    mask = set_edge(mask, n, 1, 2, true);
    set_edge(mask, n, 2, 0, true)
}

/// Atoms `[identified, cycle]` with the weights 0.8 and 0.2.
fn posterior(graph: &Admg, kind: GraphPosteriorAtomKind) -> GraphPosterior {
    let n = graph.node_count();
    GraphPosterior::from_atoms(
        n,
        vec![0.8, 0.2],
        vec![adjacency_mask_from_admg(graph).unwrap(), cyclic_mask(n)],
        vec![0.0; n * n],
        vec![0.0; n * n],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("average_effect_admg"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(kind)
}

/// Posterior draws of the graph-posterior Bayesian cells of the static class.
const DRAWS: usize = 1_024;

/// Monte-Carlo plus prior tolerance of a Bayesian posterior mean of a functional of binary
/// proportions on `N` table rows. A difference of two proportions from `N/2` rows each has sd
/// at most `1/sqrt(N)`, and the front-door composition at most doubles it, so `sd <= 2/sqrt(N)`.
/// The posterior mean of `DRAWS` independent draws then lies within `5 sd / sqrt(DRAWS)` of the
/// posterior mean, which differs from the plug-in truth by at most the nonlinearity bias
/// `sd^2` (the prior scale is made negligible with `prior_scale = 1e6`).
fn bayesian_tolerance(pin: &serde_json::Value) -> f64 {
    let cells = pin["contingency_table"].as_array().unwrap();
    let rows: u64 = cells.iter().map(|c| c["count"].as_u64().unwrap()).sum();
    let sd = 2.0 / (rows as f64).sqrt();
    5.0 * sd / (DRAWS as f64).sqrt() + sd * sd
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
/// The front-door functional of the ADMG on `Admg` and `TemporalAdmg`, under every structure.
pub fn prepare(case: &Case) -> Result<Run, String> {
    if case.estimator != EstimatorId::FunctionalEffect {
        return Err(case.no_design());
    }
    let pin = pin();
    let data = expand_contingency(&pin);
    let admg = admg_from_pin(&pin);
    let query = query_from_pin(&pin);
    let truth = frontdoor_interventional_mean(&pin, 1.0) - frontdoor_interventional_mean(&pin, 0.0);
    assert!(
        (truth - pin["frequentist"]["expected_ate"].as_f64().unwrap()).abs() < 1e-12,
        "the hand formula reproduces the fixture's enumerated oracle"
    );
    let temporal = case.graph_class() == G::TemporalAdmg;
    if !temporal && case.graph_class() != G::Admg {
        return Err(case.no_design());
    }
    let builder = Study::tabular(data);
    if case.graph_posterior() {
        let kind = if temporal {
            GraphPosteriorAtomKind::TemporalAdmg
        } else {
            GraphPosteriorAtomKind::Admg
        };
        let (inference, tolerance, seed) = match (temporal, case.bayesian()) {
            (_, false) => (InferenceMode::Frequentist, 1e-9, 1),
            (false, true) => (
                InferenceMode::Bayesian(
                    BayesianConfig::conjugate().n_draws(DRAWS).prior_scale(1_000_000.0),
                ),
                bayesian_tolerance(&pin),
                1,
            ),
            // The fixed 1000-row table, a fixed seed: the Monte Carlo error of the mean over 32
            // draws is a few thousandths.
            (true, true) => {
                (InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(32)), 0.02, 11_012)
            }
        };
        let builder = builder
            .graph_posterior(posterior(&admg, kind))
            .query(query)
            .inference(inference)
            .bootstrap_replicates(0);
        return Ok(Run::new(builder, seed, move |_case, result| {
            let ate = result.estimate().as_effect().unwrap().ate;
            assert!((ate - truth).abs() < tolerance, "ate {ate} vs front-door {truth}");
            let mixture = result.structural_response.as_ref().expect("ADMG posterior mixture");
            assert!((mixture.identified_mass - 0.8).abs() < 1e-12, "identified mass");
            assert!((mixture.unidentified_mass - 0.2).abs() < 1e-12, "unidentified mass");
            assert_eq!(mixture.weight_basis, StructuralWeightBasis::PosteriorProbability);
            assert_eq!(mixture.atoms.len(), 2);
            let weight = |identified: bool| {
                mixture
                    .atoms
                    .iter()
                    .find(|atom| atom.value.is_some() == identified)
                    .map(|atom| atom.weight)
                    .unwrap()
            };
            // The outer atoms keep their posterior weights, not completion mass.
            assert!((weight(true) - 0.8).abs() < 1e-12 && (weight(false) - 0.2).abs() < 1e-12);
            assert_eq!(result.identification.status, IdentificationStatus::GraphDependent);
            // The conditional atom posterior must not describe the unidentified mass.
            assert!(result.posterior.is_none(), "an atom posterior over unidentified mass");
        }));
    }
    let builder = builder
        .query(query)
        .identifier(IdentifierId::GeneralId)
        .estimator(EstimatorId::FunctionalEffect);
    let builder = match (temporal, case.accepted()) {
        (false, false) => builder.graph(admg),
        (false, true) => builder.graph(AcceptedGraph::from(admg)),
        (true, false) => builder.graph(TemporalAdmg::from_static_contemporaneous(&admg).unwrap()),
        (true, true) => builder
            .graph(AcceptedGraph::from(TemporalAdmg::from_static_contemporaneous(&admg).unwrap())),
    };
    let tolerance = pin["frequentist"]["absolute_tolerance"].as_f64().unwrap();
    let status = pin["identification"]["status"].as_str().unwrap().to_owned();
    if case.bayesian() {
        // A supplied or accepted `Admg`: 128 draws under a weak prior; a `TemporalAdmg`: 256
        // draws; both hold the posterior mean to 0.02 of the front-door truth.
        let (config, seed) = if temporal {
            (BayesianConfig::conjugate().n_draws(256), 11_011)
        } else {
            (BayesianConfig::conjugate().n_draws(128).prior_scale(1_000.0), 18)
        };
        let builder = builder.inference(InferenceMode::Bayesian(config));
        Ok(Run::new(builder, seed, move |_case, result| {
            let posterior = result.posterior.as_ref().expect("Bayesian ADMG posterior");
            let ate = result.estimate().as_effect().unwrap().ate;
            assert!((ate - truth).abs() < 0.02, "posterior mean {ate} vs front-door truth {truth}");
            let column = posterior.effect_column().expect("effect draws");
            let mut draws = posterior.draws.column(column).unwrap().to_vec();
            draws.sort_by(f64::total_cmp);
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "the rounded quantile position (len-1)*q with q in [0, 1] is below len"
            )]
            let at = |q: f64| draws[((draws.len() - 1) as f64 * q).round() as usize];
            assert!(at(0.05) <= truth && truth <= at(0.95), "90% interval holds the truth");
        }))
    } else {
        let builder = builder.inference(InferenceMode::Frequentist).bootstrap_replicates(0);
        let seed = if temporal { 11_011 } else { 1 };
        Ok(Run::new(builder, seed, move |_case, result| {
            let ate = result.estimate().as_effect().unwrap().ate;
            assert!(
                (ate - truth).abs() < if temporal { 1e-9 } else { tolerance },
                "ate {ate} vs front-door {truth}"
            );
            assert!(result.posterior.is_none(), "Frequentist publishes no posterior");
            if !temporal {
                assert_eq!(format!("{:?}", result.identification.status), status);
            }
        }))
    }
}
