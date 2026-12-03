//! Discovery on a row split followed by an effect adjusted for the treatment's parent set,
//! through the facade, on sparse connected models of ten to twenty variables.
//!
//! Oracles: the truth of every study is computed from the structural coefficients alone (the
//! sum over directed paths from the treatment to the outcome), never from the simulated rows;
//! the reported effect is the least-squares coefficient of the treatment given the true parent
//! set on the analysis rows, solved by a routine written here; the unresolved edges the result
//! lists are exactly the nuisance-chain edges the equivalence class cannot orient; and an
//! undirected edge at the treatment is refused with that edge named, never completed.

#![allow(clippy::float_cmp, reason = "the declared level and replayed values are compared exactly")]
#![allow(deprecated, reason = "exercises the deprecated direct facade path")]
use antecedent::analysis::sample_split_analysis::{SplitRule, split_rows};
use antecedent::analysis::sample_split_parent_set_effect::{
    DISCOVERY_FRACTION, LINEAR_ESTIMATOR, LOG_LINEAR_ESTIMATOR, PARENT_SET_STRUCTURE,
    ParentSetEffect, ParentSetOptions, estimate_parent_set_effect,
};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::{TableView, TabularData};
use std::collections::BTreeSet;

#[path = "common/sparse_scm.rs"]
mod sparse_scm;

use sparse_scm::{Scm, Topology, invert};

const SEED: u64 = 4_242;
// This deterministic fixture admits both the historical half split and the version-two
// three-quarter discovery split; calibration keeps its separate, fixed seed schedule.
const SPLIT_SEED: u64 = 19;
const ROWS: usize = 4_000;
const WEIGHT_SEED: u64 = 0x5EED_0011;
const DATA_SEED: u64 = 0xDA7A_0022;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(SEED)
}

fn v(index: usize) -> VariableId {
    VariableId::from_raw(u32::try_from(index).expect("small index"))
}

fn table(scm: &Scm, columns: &[Vec<f64>]) -> TabularData {
    TabularData::from_f64_columns(
        scm.names.iter().map(String::as_str).zip(columns.iter().map(Vec::as_slice)),
    )
    .expect("table")
}

struct Study {
    scm: Scm,
    data: TabularData,
}

fn study(topology: Topology, variables: usize, log: bool, rows: usize) -> Study {
    let scm = Scm::new(topology, variables, WEIGHT_SEED + variables as u64);
    // The fixture is a member of the published family: its strong-faithfulness margin holds.
    assert!(scm.margin() >= sparse_scm::MIN_MARGIN, "margin {}", scm.margin());
    let seed = DATA_SEED + variables as u64;
    let columns = if log { scm.simulate_log_linear(rows, seed) } else { scm.simulate(rows, seed) };
    let data = table(&scm, &columns);
    Study { scm, data }
}

fn estimate(study: &Study, options: ParentSetOptions) -> ParentSetEffect {
    let (x, y) = (study.scm.treatment, study.scm.outcome);
    estimate_parent_set_effect(&study.data, v(x), v(y), options, SPLIT_SEED, &ctx()).unwrap()
}

/// Least squares of `y` on an intercept, `x` and `adjustment`, by the normal equations:
/// `(coefficient of x, its standard error)`.
fn least_squares(table: &TabularData, x: usize, y: usize, adjustment: &[usize]) -> (f64, f64) {
    let column = |index: usize| table.float64_values(v(index)).unwrap();
    let (xs, ys) = (column(x), column(y));
    let covariates: Vec<Vec<f64>> = adjustment.iter().map(|&i| column(i)).collect();
    let n = ys.len();
    let k = 2 + covariates.len();
    let row = |i: usize| -> Vec<f64> {
        let mut r = vec![1.0, xs[i]];
        r.extend(covariates.iter().map(|c| c[i]));
        r
    };
    let mut gram = vec![vec![0.0; k]; k];
    let mut moment = vec![0.0; k];
    for i in 0..n {
        let r = row(i);
        for a in 0..k {
            moment[a] += r[a] * ys[i];
            for b in 0..k {
                gram[a][b] += r[a] * r[b];
            }
        }
    }
    let inverse = invert(&gram);
    let beta: Vec<f64> = (0..k).map(|a| (0..k).map(|b| inverse[a][b] * moment[b]).sum()).collect();
    let rss: f64 = (0..n)
        .map(|i| {
            let fitted: f64 = row(i).iter().zip(&beta).map(|(a, b)| a * b).sum();
            (ys[i] - fitted).powi(2)
        })
        .sum();
    (beta[1], (rss / (n - k) as f64 * inverse[1][1]).sqrt())
}

/// The analysis rows of the construction's split of the (declared-scale) table.
fn analysis_rows(study: &Study, log: bool) -> TabularData {
    let columns: Vec<Vec<f64>> = (0..study.scm.variables())
        .map(|i| {
            let raw = study.data.float64_values(v(i)).unwrap();
            if log { raw.iter().map(|value| value.ln()).collect() } else { raw }
        })
        .collect();
    let scaled = table(&study.scm, &columns);
    let variables: Vec<VariableId> = (0..study.scm.variables()).map(v).collect();
    split_rows(
        &scaled,
        &variables,
        SplitRule::SeededPermutation { seed: SPLIT_SEED, discovery_fraction: DISCOVERY_FRACTION },
    )
    .unwrap()
    .analysis
}

fn unordered(a: usize, b: usize) -> (u32, u32) {
    (u32::try_from(a.min(b)).unwrap(), u32::try_from(a.max(b)).unwrap())
}

/// The nuisance-chain edges the class cannot orient: those that hang off a node with no
/// incoming edge. The chain rooted at the mediator that follows the treatment is oriented away
/// from it.
fn undirected_chain_edges(scm: &Scm) -> BTreeSet<(u32, u32)> {
    let oriented_root = match scm.topology {
        Topology::HubConfoundedMultiPath | Topology::ConfoundedDirectAndMediated => scm.index("m"),
        Topology::LayeredMultiMediatorNuisance => scm.index("m2"),
    };
    let mut edges = BTreeSet::new();
    for (child, name) in scm.names.iter().enumerate() {
        if !name.starts_with('n') {
            continue;
        }
        let (parent, _) = scm.parents[child][0];
        let mut root = parent;
        while scm.names[root].starts_with('n') {
            root = scm.parents[root][0].0;
        }
        if root != oriented_root {
            edges.insert(unordered(parent, child));
        }
    }
    edges
}

/// The truth by independent intervention simulation (never the path product).
fn simulated_truth(scm: &Scm, log: bool, shift: f64) -> f64 {
    if log {
        scm.simulated_mean_ratio(shift, 4_000, 99)
    } else {
        scm.simulated_total_effect(4_000, 99)
    }
}

#[test]
fn the_mean_ratio_is_the_exponential_of_the_log_scale_coefficient_and_its_interval() {
    antecedent::evidence_unit!("capability", "structural.sample_split_parent_set_effect");
    let study = study(Topology::HubConfoundedMultiPath, 15, true, ROWS);
    let scm = &study.scm;
    let shift = 0.5;
    let result = estimate(&study, ParentSetOptions::log_linear(4, shift));
    let rows = analysis_rows(&study, true);
    let (coefficient, se) =
        least_squares(&rows, scm.treatment, scm.outcome, &scm.treatment_parents());
    let reported = result.reported();
    let ratio = (shift * coefficient).exp();
    assert!((reported.point - ratio).abs() < 1e-9 * ratio, "{} vs {ratio}", reported.point);
    // The interval is the exponential image of the Student interval on the log scale, and the
    // standard error is the delta-method image of the coefficient's.
    let quantile = (reported.upper.ln() - reported.lower.ln()) / (2.0 * shift * se);
    assert!((quantile - 1.961).abs() < 5e-3, "{quantile}");
    assert!(((reported.upper * reported.lower).sqrt() / ratio - 1.0).abs() < 1e-9);
    assert!((reported.standard_error - ratio * shift * se).abs() < 1e-9 * ratio);
    assert!(reported.lower > 0.0);
    assert_eq!(&*result.keyed_basis().estimator, LOG_LINEAR_ESTIMATOR);
}

#[test]
fn unambiguous_treatment_parents_are_accepted_with_unrelated_edges_unresolved() {
    antecedent::evidence_unit!("capability", "structural.sample_split_parent_set_effect");
    let study = study(Topology::HubConfoundedMultiPath, 15, false, ROWS);
    let scm = &study.scm;
    let result = estimate(&study, ParentSetOptions::linear(4));
    let listed: BTreeSet<(u32, u32)> =
        result.unresolved_edges().iter().map(|e| (e.a, e.b)).collect();
    // Eight nuisance-chain edges hang off the roots h and p; the chain off the mediator is
    // oriented away from the treatment.
    assert!(listed.len() >= 3);
    assert_eq!(listed, undirected_chain_edges(scm));
    assert!(
        result.unresolved_edges().iter().all(|e| e.reason == "undirected_in_equivalence_class")
    );
    // The class is a partially directed graph, not a completed single graph, and the effect is
    // reported from it.
    let truth_effect = simulated_truth(scm, false, 1.0);
    let reported = result.reported();
    assert!(
        (reported.point - truth_effect).abs() <= 4.0 * reported.standard_error,
        "estimate {} vs truth {truth_effect} (se {})",
        reported.point,
        reported.standard_error
    );
    assert_eq!(result.edge_count(), scm.edges().len());
    // Every listed edge is a true edge: nothing is invented.
    let truth: BTreeSet<(u32, u32)> = scm.edges().iter().map(|&(a, b)| unordered(a, b)).collect();
    assert!(listed.is_subset(&truth));
}

#[test]
fn the_basis_is_keyed_under_its_own_structure_estimator_and_variable_count() {
    antecedent::evidence_unit!("capability", "structural.sample_split_parent_set_effect");
    let study = study(Topology::HubConfoundedMultiPath, 10, false, ROWS);
    let basis = estimate(&study, ParentSetOptions::linear(4)).keyed_basis();
    assert_eq!(&*basis.structure, PARENT_SET_STRUCTURE);
    assert_eq!(&*basis.estimator, LINEAR_ESTIMATOR);
    assert_eq!(&*basis.dependence, "disjoint_rows");
    assert_eq!(
        &*basis.functional,
        "total_effect.variables_10.max_degree_4.discovery_fraction_0_75.topology_hub_confounded_multi_path"
    );
    // A table does not announce its topology: attestation needs every topology's record.
    let bases = estimate(&study, ParentSetOptions::linear(4)).keyed_bases();
    let functionals: Vec<&str> = bases.iter().map(|b| &*b.functional).collect();
    assert_eq!(
        functionals,
        [
            "total_effect.variables_10.max_degree_4.discovery_fraction_0_75.topology_hub_confounded_multi_path",
            "total_effect.variables_10.max_degree_4.discovery_fraction_0_75.topology_layered_multi_mediator_nuisance",
            "total_effect.variables_10.max_degree_4.discovery_fraction_0_75.topology_confounded_direct_and_mediated",
        ]
    );
    assert_eq!(basis.row_count, (ROWS / 4) as u64);
    // Never the keys of the fully directed construction or of a declared graph.
    assert_ne!(&*basis.structure, "discovered_sample_split");
    assert_ne!(&*basis.estimator, "sample_split.pc_parcorr.linear_adjustment");
    assert_ne!(&*basis.structure, "fixed");
}
