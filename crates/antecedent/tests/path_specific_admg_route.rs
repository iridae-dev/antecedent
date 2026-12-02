//! Path-restricted natural effects and the natural direct effect on a supplied ADMG, run
//! through the compiled route and checked against the effect computed directly from the
//! structural model that generated the table (latent cause included).
//!
//! The reference sums the structural equations over the latent cause with the treatment read
//! at one level along the selected edges and at the control level along the others. The
//! route never sees those equations: it identifies the effect from the graph (the district
//! formula, since the latent cause reaches the outcome's ancestors) and plugs the observed
//! table into the identified functional.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "test fixtures: small exact indices, levels and enumerated probabilities"
)]

use antecedent::{BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_core::{CausalQuery, ExecutionContext, PathSpecificEffectQuery, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Cpdag, DenseNodeId};

const ROWS: f64 = 100_000.0;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn d(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

fn bernoulli(p: f64, level: usize) -> f64 {
    if level == 1 { p } else { 1.0 - p }
}

/// Columns from the cells of a joint over four binary variables, `ROWS` rows in all.
fn table_from_joint(names: [&str; 4], joint: impl Fn([usize; 4]) -> f64) -> TabularData {
    let mut columns: [Vec<f64>; 4] = Default::default();
    for cell in 0..16_usize {
        let levels = [(cell >> 3) & 1, (cell >> 2) & 1, (cell >> 1) & 1, cell & 1];
        let count = (ROWS * joint(levels)).round() as usize;
        for (column, level) in columns.iter_mut().zip(levels) {
            column.extend(std::iter::repeat_n(level as f64, count));
        }
    }
    TabularData::from_f64_columns([
        (names[0], columns[0].as_slice()),
        (names[1], columns[1].as_slice()),
        (names[2], columns[2].as_slice()),
        (names[3], columns[3].as_slice()),
    ])
    .unwrap()
}

/// `U -> W`, `U -> Y`; `W -> T`; `W, T -> M`; `W, T, M, U -> Y`.
mod covariate_confounded {}

/// `U -> A`, `U -> Y`; `T -> A`, `T -> B`; `A, B -> Y`: columns `t, a, b, y`.
mod routed_through_a {}

/// `T -> A`, `T -> B`, `A -> Y`, `B -> Y` without a latent cause: columns `t, a, b, y`.
mod markovian_routed {
    use super::bernoulli;

    pub fn p_t(t: usize) -> f64 {
        bernoulli(0.5, t)
    }
    pub fn p_a(a: usize, t: usize) -> f64 {
        bernoulli(0.15 + 0.4 * t as f64, a)
    }
    pub fn p_b(b: usize, t: usize) -> f64 {
        bernoulli(0.2 + 0.5 * t as f64, b)
    }
    pub fn p_y(y: usize, a: usize, b: usize) -> f64 {
        bernoulli(0.05 + 0.3 * a as f64 + 0.2 * b as f64 + 0.25 * (a * b) as f64, y)
    }

    /// Observational law of `(t, a, b, y)`.
    pub fn joint(levels: [usize; 4]) -> f64 {
        let [t, a, b, y] = levels;
        p_t(t) * p_a(a, t) * p_b(b, t) * p_y(y, a, b)
    }

    /// `E[Y(t = 1 into A, t = 0 into B)] - E[Y(t = 0)]`, from the equations.
    pub fn effect_through_a() -> f64 {
        let mut total = 0.0;
        for a in 0..2 {
            for b in 0..2 {
                total += p_b(b, 0) * (p_a(a, 1) - p_a(a, 0)) * p_y(1, a, b);
            }
        }
        total
    }
}

fn markovian_data() -> TabularData {
    table_from_joint(["t", "a", "b", "y"], markovian_routed::joint)
}

/// `A -> Y <- B` is a v-structure; `T - A` and `T - B` are undirected: three completions.
fn collider_cpdag() -> Cpdag {
    let mut graph = Cpdag::with_variables(4);
    graph.insert_directed(d(1), d(3)).unwrap();
    graph.insert_directed(d(2), d(3)).unwrap();
    graph.insert_undirected(d(0), d(1)).unwrap();
    graph.insert_undirected(d(0), d(2)).unwrap();
    graph
}

fn path_through_a() -> CausalQuery {
    CausalQuery::PathSpecific(
        PathSpecificEffectQuery::binary(v(0), v(3)).with_path_nodes([v(1)]).with_max_len(4),
    )
}

/// Bayesian class band covers the identified-set truth of the effect through A.
#[test]
fn the_class_band_covers_the_identified_set_bayesian() {
    let truth = markovian_routed::effect_through_a();
    let study = Study::tabular(markovian_data())
        .graph(collider_cpdag())
        .query(path_through_a())
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(200)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let result = study.run(&ExecutionContext::for_tests(22)).unwrap();
    let mixture = result.structural_response.as_ref().expect("a partially identified class");
    let set = mixture.identified_set.as_ref().expect("identified set");
    // The hand-derived set of `completions_that_disagree_publish_the_identified_set`: the
    // structurally zero completion and the adjusted completion 0.165 (to within the Monte Carlo
    // error of 200 posterior draws on 100000 rows, should the set be read from the draws).
    assert!(set.lower[0].abs() < 1e-9, "lower {} against the structural zero", set.lower[0]);
    assert!((set.upper[0] - 0.165).abs() < 0.01, "upper {} against 0.165", set.upper[0]);
    let interval = mixture.identified_set_interval.as_ref().expect("posterior band");
    assert!(
        interval.lower <= set.lower[0] + 1e-9 && interval.upper >= set.upper[0] - 1e-9,
        "{interval:?} does not cover the identified set [{}, {}]",
        set.lower[0],
        set.upper[0]
    );
    assert!(interval.lower <= truth && truth <= interval.upper, "{interval:?} vs {truth}");
    // With 100000 rows the posterior of each endpoint is narrow: a band reaching far past the
    // set is not a band of this set.
    assert!(
        interval.lower > -0.05 && interval.upper < 0.165 + 0.05,
        "{interval:?} is far wider than the identified set [0, 0.165]"
    );
}
