//! Known-truth evidence for the refuter states of a static-DAG anomaly attribution.
//!
//! The tables follow `assurance/verification/conformance/estimate/attribution_refuter_states/expected.json`: a clean
//! 24-row chain and the same chain with one planted high-leverage row, whose fit decides the
//! mechanism of the outcome. The subset-stability refuter of the whole attribution vector must
//! pass the clean table and detect the planted one, under a supplied and an accepted structure,
//! both inference modes and both suites. A masked table must also be attributed as the table of
//! its visible rows, which is what lets a subset refit differ from the full fit at all.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::{
    AcceptedGraph, BayesianConfig, CellStatus, InferenceMode, RefuteSuite, Study, StudyResult,
};
use antecedent_core::{AnomalyAttributionQuery, CausalQuery, ExecutionContext, Lag, VariableId};
use antecedent_data::{TabularData, TimeSeriesData};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_graph::{TemporalDag, ensure_lagged};
use serde_json::Value;

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/attribution_refuter_states/expected.json"
    ))
    .expect("attribution_refuter_states fixture parses")
}

/// The fixture's table: `planted` moves the declared row to the declared extreme.
fn table(truth: &Value, planted: bool) -> TabularData {
    let dgp = &truth["dgp"];
    let rows = usize::try_from(dgp["rows"].as_u64().unwrap()).unwrap();
    let row = usize::try_from(dgp["planted_row"].as_u64().unwrap()).unwrap();
    let mut x: Vec<f64> =
        (0..rows).map(|i| (1.37 * i as f64).sin() + 0.5 * (0.91 * i as f64).cos()).collect();
    if planted {
        x[row] = dgp["planted_x"].as_f64().unwrap();
    }
    let mut y: Vec<f64> =
        (0..rows).map(|i| 1.0 + 2.0 * x[i] + 0.3 * (2.17 * i as f64).sin()).collect();
    if planted {
        y[row] += dgp["lift"].as_f64().unwrap();
    }
    TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap()
}

fn dag() -> Dag {
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph
}

fn query() -> CausalQuery {
    CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new([VariableId::from_raw(1)], 100))
}

fn report<'a>(result: &'a StudyResult, refuter: &str) -> &'a antecedent_validate::RefutationReport {
    result
        .refutations
        .iter()
        .find(|report| report.refuter.as_ref() == refuter)
        .unwrap_or_else(|| panic!("no `{refuter}` in {:?}", result.refutations))
}

fn on_large_stack(body: fn()) {
    antecedent::support::caller_thread()
        .stack_size(64 * 1024 * 1024)
        .spawn(body)
        .expect("spawn evidence thread")
        .join()
        .expect("evidence body panicked");
}

/// Independent check previously cited by the claim of matrix
/// `AnomalyAttribution/Dag/accepted/Bayesian/cheap`, matrix
/// `AnomalyAttribution/Dag/accepted/Bayesian/full`, matrix
/// `AnomalyAttribution/Dag/accepted/Frequentist/cheap`, matrix
/// `AnomalyAttribution/Dag/accepted/Frequentist/full`, matrix
/// `AnomalyAttribution/Dag/explicit/Bayesian/cheap`, matrix
/// `AnomalyAttribution/Dag/explicit/Bayesian/full` and 2 more; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn anomaly_attribution_refuter_states_known_truth() {
    on_large_stack(states_body);
}

fn states_body() {
    let truth = fixture();
    let expected = &truth["expected_verdicts"];
    let clean_passes = expected["clean_subset_stability_passes"].as_bool().unwrap();
    let planted_passes = expected["planted_subset_stability_passes"].as_bool().unwrap();
    assert!(clean_passes && !planted_passes);
    for accepted in [false, true] {
        for inference in [
            InferenceMode::Frequentist,
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(24)),
        ] {
            for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
                let full = matches!(suite, RefuteSuite::Full);
                let run = |planted: bool| {
                    let builder = Study::tabular(table(&truth, planted));
                    let builder = if accepted {
                        builder.graph(AcceptedGraph::from(dag()))
                    } else {
                        builder.graph(dag())
                    };
                    let study = builder
                        .query(query())
                        .inference(inference.clone())
                        .refute(suite)
                        .build()
                        .unwrap();
                    assert_eq!(study.support_status(), Some(CellStatus::Supported));
                    study.run(&ExecutionContext::for_tests(31)).unwrap()
                };
                let clean = run(false);
                let planted = run(true);
                assert_eq!(
                    report(&clean, "target.subset_stability").passed,
                    clean_passes,
                    "clean table, accepted={accepted}, full={full}"
                );
                if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = clean.unit() {
                    antecedent::evidence_unit!("matrix", &unit.record_id());
                }
                assert_eq!(
                    report(&planted, "target.subset_stability").passed,
                    planted_passes,
                    "planted table, accepted={accepted}, full={full}"
                );
                if full {
                    assert!(report(&clean, "target.bootstrap_stability").passed);
                } else {
                    assert!(
                        clean
                            .refutations
                            .iter()
                            .all(|r| r.refuter.as_ref() != "target.bootstrap_stability")
                    );
                }
            }
        }
    }
}

/// The fixture's series: `planted` moves one period of `x` to the declared extreme and lifts the
/// next period's outcome.
fn series(truth: &Value, planted: bool) -> TimeSeriesData {
    let d = &truth["series"];
    let rows = usize::try_from(d["rows"].as_u64().unwrap()).unwrap();
    let at = usize::try_from(d["planted_position"].as_u64().unwrap()).unwrap();
    let mut x: Vec<f64> =
        (0..rows).map(|t| (0.37 * t as f64).sin() + 0.5 * (1.1 * t as f64).cos()).collect();
    if planted {
        x[at] = d["planted_x"].as_f64().unwrap();
    }
    let y: Vec<f64> = (0..rows)
        .map(|t| {
            let lag = if t > 0 { x[t - 1] } else { 0.0 };
            let base = 1.0 + 2.0 * lag + 0.3 * (2.17 * t as f64).sin();
            if planted && t == at + 1 { base + d["lift"].as_f64().unwrap() } else { base }
        })
        .collect();
    TimeSeriesData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())], 1).unwrap()
}

fn temporal_dag() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let parent = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let child = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(parent, child).unwrap();
    graph
}

/// Independent check previously cited by the claim of matrix
/// `AnomalyAttribution/TemporalDag/accepted/Bayesian/cheap`, matrix
/// `AnomalyAttribution/TemporalDag/accepted/Bayesian/full`, matrix
/// `AnomalyAttribution/TemporalDag/accepted/Frequentist/cheap`, matrix
/// `AnomalyAttribution/TemporalDag/accepted/Frequentist/full`, matrix
/// `AnomalyAttribution/TemporalDag/explicit/Bayesian/cheap`, matrix
/// `AnomalyAttribution/TemporalDag/explicit/Bayesian/full` and 2 more; kept a scientific row after
/// the per-unit citation fields were removed.
#[test]
fn temporal_anomaly_attribution_refuter_states_known_truth() {
    on_large_stack(temporal_states_body);
}

fn temporal_states_body() {
    let truth = fixture();
    let expected = &truth["expected_verdicts"];
    let clean_passes = expected["clean_subset_stability_passes"].as_bool().unwrap();
    let planted_passes = expected["planted_subset_stability_passes"].as_bool().unwrap();
    for accepted in [false, true] {
        for inference in [
            InferenceMode::Frequentist,
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(8)),
        ] {
            for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
                let full = matches!(suite, RefuteSuite::Full);
                let run = |planted: bool| {
                    let builder = Study::series(series(&truth, planted));
                    let builder = if accepted {
                        builder.graph(AcceptedGraph::from(temporal_dag()))
                    } else {
                        builder.graph(temporal_dag())
                    };
                    let study = builder
                        .query(query())
                        .inference(inference.clone())
                        .refute(suite)
                        .build()
                        .unwrap();
                    assert_eq!(study.support_status(), Some(CellStatus::Supported));
                    study.run(&ExecutionContext::for_tests(31)).unwrap()
                };
                let clean = run(false);
                let planted = run(true);
                // The clean series passes: a circular window includes every period equally
                // often, so the replicate mean is the original.
                assert_eq!(
                    report(&clean, "target.subset_stability").passed,
                    clean_passes,
                    "clean series, accepted={accepted}, full={full}"
                );
                if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = clean.unit() {
                    antecedent::evidence_unit!("matrix", &unit.record_id());
                }
                // Dropping the planted period refits a different mechanism. Compare its tail to
                // the clean series, without assuming a particular clean tail: complete-window
                // refits omit anchors without observed history and change the replicate spread.
                let tail =
                    |result: &StudyResult| report(result, "target.subset_stability").comparison;
                assert!(
                    tail(&planted) < 0.2 && tail(&planted) < tail(&clean),
                    "accepted={accepted}, full={full}: planted {}, clean {}",
                    tail(&planted),
                    tail(&clean)
                );
                if !full {
                    assert_eq!(
                        report(&planted, "target.subset_stability").passed,
                        planted_passes,
                        "planted series, accepted={accepted}"
                    );
                }
                if full {
                    // The block resample is gathered, so it moves the vector at all.
                    let bootstrap = report(&clean, "target.bootstrap_stability");
                    assert!(bootstrap.passed);
                    assert!(
                        (bootstrap.refuted_ate - bootstrap.original_ate).abs() > 1e-6,
                        "the block bootstrap must resample the series"
                    );
                }
            }
        }
    }
}
