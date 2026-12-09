//! Engineering tests of the surface `distribution_validation_route_evidence.rs` covers. `distribution_validation_route_evidence.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::too_many_lines, reason = "one function walks a coordinate's full lifecycle")]

use antecedent::{BayesianConfig, EstimatorId, IdentifierId, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, ExecutionContext, Intervention, InterventionalDistributionQuery, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Admg, DenseNodeId};

fn inference_of(bayesian: bool) -> InferenceMode {
    if bayesian {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(256))
    } else {
        InferenceMode::Frequentist
    }
}

fn study_of(
    data: &TabularData,
    query: &InterventionalDistributionQuery,
    bayesian: bool,
    suite: RefuteSuite,
) -> antecedent::analysis::StudyBuilder {
    Study::tabular(data.clone())
        .query(CausalQuery::Distribution(query.clone()))
        .identifier(IdentifierId::GeneralId)
        .estimator(EstimatorId::FunctionalDistribution)
        .inference(inference_of(bayesian))
        .refute(suite)
        .bootstrap_replicates(0)
}

fn probability_of(result: &antecedent::StudyResult, level: f64) -> f64 {
    result
        .distribution()
        .expect("distribution result")
        .atoms
        .iter()
        .find(|atom| atom.outcomes.iter().any(|(_, value)| *value == Value::f64(level)))
        .unwrap_or_else(|| panic!("no atom at {level}"))
        .probability
}

/// Twelve rows of the front-door design (`t -> m -> y`, `t <-> y`) with one row carrying the only
/// `m = 0` under `t = 1` and the only `y = 0` under `m = 1`: dropping or duplicating it moves the
/// identified law a long way, which is the planted violation of a stable estimate.
fn leverage_table() -> TabularData {
    let t = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let m = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0];
    let y = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0];
    TabularData::from_f64_columns([("t", &t[..]), ("m", &m[..]), ("y", &y[..])]).unwrap()
}

/// `P(Y=1 | do(T=1))` by the front-door formula, computed by hand from the twelve rows.
fn leverage_truth() -> f64 {
    use antecedent_test_support::bits_eq;
    let rows: Vec<(f64, f64, f64)> = vec![
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 1.0),
        (1.0, 1.0, 1.0),
        (1.0, 1.0, 1.0),
        (1.0, 1.0, 1.0),
        (1.0, 1.0, 1.0),
        (1.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
    ];
    let n = rows.len() as f64;
    let share =
        |keep: &dyn Fn(&(f64, f64, f64)) -> bool| rows.iter().filter(|r| keep(r)).count() as f64;
    let mut total = 0.0;
    for m in [0.0, 1.0] {
        let p_m = share(&|r| bits_eq(r.0, 1.0) && bits_eq(r.1, m)) / share(&|r| bits_eq(r.0, 1.0));
        let mut inner = 0.0;
        for t in [0.0, 1.0] {
            let p_t = share(&|r| bits_eq(r.0, t)) / n;
            let cell = share(&|r| bits_eq(r.0, t) && bits_eq(r.1, m));
            let p_y = if cell > 0.0 {
                share(&|r| bits_eq(r.0, t) && bits_eq(r.1, m) && bits_eq(r.2, 1.0)) / cell
            } else {
                0.0
            };
            inner += p_t * p_y;
        }
        total += p_m * inner;
    }
    total
}

/// A high-leverage table is either flagged by a refuter that can speak or, where a resample empties
/// a cell the functional reads, the refuter says in a typed diagnostic that it did not run; the
/// identified value itself is the hand-computed front-door law either way.
#[test]
fn a_high_leverage_table_is_flagged_or_the_refuter_says_it_did_not_run() {
    let truth = leverage_truth();
    let graph = {
        let mut graph = Admg::with_variables(3);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
        graph
    };
    let data = leverage_table();
    let query = InterventionalDistributionQuery::new(
        VariableId::from_raw(2),
        [Intervention::set(VariableId::from_raw(0), Value::f64(1.0))],
    );
    let ctx = ExecutionContext::for_tests(2_131);
    for bayesian in [false, true] {
        let plain = study_of(&data, &query, bayesian, RefuteSuite::None)
            .graph(graph.clone())
            .build()
            .unwrap()
            .run(&ctx)
            .unwrap_or_else(|error| panic!("unvalidated bayesian={bayesian}: {error}"));
        assert!(plain.refutations.is_empty());
        let got = probability_of(&plain, 1.0);
        if bayesian {
            // That the posterior mean lands near the front-door law of this table is a
            // repeated-sampling claim, measured by `distribution_admg_bayesian_given` (group
            // 1226) in `grid_static_measurement.rs`.
            assert!((0.0..=1.0).contains(&got), "bayesian={bayesian}: {got}");
        } else {
            assert!((got - truth).abs() < 1e-9, "bayesian={bayesian}: {got} vs {truth}");
        }
        let validated = study_of(&data, &query, bayesian, RefuteSuite::Full)
            .graph(graph.clone())
            .build()
            .unwrap()
            .run(&ctx);
        match validated {
            // Every refuter of the suite refits on resamples that empty a cell the functional
            // reads: the run says so in a typed refusal naming the refuter, never a verdict.
            Err(error) => {
                assert_eq!(
                    error.reason_code(),
                    Some("refutation_not_applicable"),
                    "bayesian={bayesian}: {error}"
                );
                assert_eq!(
                    error.detail(),
                    Some(antecedent_core::reason_details::refutation::NO_REFUTER_RAN),
                    "bayesian={bayesian}: {error}"
                );
            }
            Ok(result) => {
                let flagged = result.refutations.iter().any(|r| !r.passed);
                let refused = result
                    .diagnostics
                    .iter()
                    .any(|d| d.code.as_ref() == "refute.functional.refuter_refused");
                assert!(flagged || refused, "bayesian={bayesian}: neither flagged nor refused");
            }
        }
    }
}
