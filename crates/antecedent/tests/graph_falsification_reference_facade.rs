//! Graph permutation falsification through its published route against the exact reference.
//!
//! The twelve designs of `oracle_data/graph_falsification_reference.py` in the model crate
//! (frozen in the JSON beside it: partial correlations and Student-t tail probabilities at 60
//! digits with mpmath, the local Markov implications enumerated by their definition, violation
//! counts for the graph and every non-identity node relabelling, the add-one p-value, the
//! Markov-equivalent relabellings and the verdict) are run through the publisher of
//! `structural.graph_falsification`: a study prepared on the design's DAG and table whose
//! `PreparedStudy::falsify_graph` runs the `GraphFalsification` program under its unit. The
//! study's query (the effect along the design's first edge) only completes the declaration; the
//! operation tests the study's DAG against the table it retained. Every count, the p-value, the
//! statistic and p-value of every implication and the verdict must equal the reference, as in
//! the kernel's own reference test.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    reason = "the fixture checks exact values; design dimensions are small"
)]

use std::sync::Arc;

use antecedent::gcm::{
    GraphFalsificationConfig, GraphFalsificationOutcome, GraphFalsificationReport,
    GraphUninformativeReason,
};
use antecedent::{RefuteSuite, Study};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ExecutionContext, Intervention, TargetPopulation, Value,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use serde_json::Value as Json;

fn floats(v: &Json) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

/// Falsify `graph` through the published route on `data`.
fn falsified(
    graph: Dag,
    data: &TabularData,
    effect: (u32, u32),
    config: &GraphFalsificationConfig,
    ctx: &ExecutionContext,
) -> GraphFalsificationReport {
    let (t, y) = (VariableId::from_raw(effect.0), VariableId::from_raw(effect.1));
    let query = AverageEffectQuery::new(
        t,
        y,
        Arc::<[VariableId]>::from([]),
        Intervention::set(t, Value::f64(0.0)),
        Intervention::set(t, Value::f64(1.0)),
        TargetPopulation::AllObserved,
    );
    let compiled = Study::tabular(data.clone())
        .graph(graph)
        .query(CausalQuery::AverageEffect(query))
        .refute(RefuteSuite::None)
        .build()
        .expect("falsification study")
        .prepare(ctx)
        .expect("prepared study")
        .falsify_graph(config, ctx)
        .expect("falsification");
    assert_eq!(compiled.lowered().route(), "GraphFalsification");
    compiled.into_report()
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[test]
fn published_falsification_matches_the_exact_reference() {
    antecedent::evidence_unit!("capability", "structural.graph_falsification");
    let designs: Json = serde_json::from_str(include_str!(
        "../../antecedent-model/tests/oracle_data/graph_falsification_reference.json"
    ))
    .unwrap();
    let ctx = ExecutionContext::for_tests(3);
    let mut verdicts = std::collections::BTreeSet::new();
    for d in designs.as_array().unwrap() {
        let name = d["name"].as_str().unwrap();
        let n = d["n"].as_u64().unwrap() as u32;
        let mut dag = Dag::with_variables(n);
        let edges: Vec<(u32, u32)> = d["edges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| (e[0].as_u64().unwrap() as u32, e[1].as_u64().unwrap() as u32))
            .collect();
        for &(from, to) in &edges {
            dag.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        let columns: Vec<Vec<f64>> = d["columns"].as_array().unwrap().iter().map(floats).collect();
        let names: Vec<String> = (0..columns.len()).map(|i| format!("v{i}")).collect();
        let data = TabularData::from_f64_columns(
            names.iter().map(String::as_str).zip(columns.iter().map(Vec::as_slice)),
        )
        .unwrap();
        let config = GraphFalsificationConfig {
            max_equivalent_share: d["max_equivalent_share"].as_f64(),
            seed: Some(17),
            ..GraphFalsificationConfig::default()
        };
        let report = falsified(dag, &data, edges[0], &config, &ctx);
        assert_eq!(report.n_implications as u64, d["n_implications"].as_u64().unwrap(), "{name}");
        let outcome = d["outcome"].as_str().unwrap();
        verdicts.insert(outcome.to_owned());
        if outcome == "uninformative" {
            assert_eq!(report.outcome, GraphFalsificationOutcome::Uninformative, "{name}");
            let reason = match d["reason"].as_str().unwrap() {
                "no_testable_implication" => GraphUninformativeReason::NoTestableImplication,
                _ => GraphUninformativeReason::EquivalenceClassShare,
            };
            assert_eq!(report.uninformative_reason, Some(reason), "{name}");
            if let Some(share) = d["share"].as_f64() {
                assert!((report.equivalent_share - share).abs() < 1e-15, "{name}");
            }
            continue;
        }
        let want = if outcome == "rejected" {
            GraphFalsificationOutcome::Rejected
        } else {
            GraphFalsificationOutcome::NotRejected
        };
        assert_eq!(report.outcome, want, "{name}");
        assert!(report.exhaustive, "{name}");
        assert_eq!(
            report.permutations_completed as u64,
            d["permutations"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            report.equivalent_permutations as u64,
            d["equivalent"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            report.n_violations.unwrap() as u64,
            d["observed_violations"].as_u64().unwrap(),
            "{name}"
        );
        let mut got: Vec<u32> = report.permutation_violations.to_vec();
        got.sort_unstable();
        let want_counts: Vec<u32> = d["permutation_violations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(got, want_counts, "{name}");
        assert_eq!(report.p_value.unwrap(), d["p_value"].as_f64().unwrap(), "{name}");
        let wanted = d["evidence"].as_array().unwrap();
        assert_eq!(report.evidence.len(), wanted.len(), "{name}");
        for (ev, want) in report.evidence.iter().zip(wanted) {
            assert_eq!(u64::from(ev.node.raw()), want["node"].as_u64().unwrap(), "{name}");
            assert_eq!(u64::from(ev.other.raw()), want["other"].as_u64().unwrap(), "{name}");
            let z: Vec<u64> = ev.conditioning.iter().map(|c| u64::from(c.raw())).collect();
            let wz: Vec<u64> = want["conditioning"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c.as_u64().unwrap())
                .collect();
            assert_eq!(z, wz, "{name}");
            // The reference p-values are 60-digit values; the product's Student-t tail is
            // double precision, so a relative 1e-6 (and an absolute floor for underflow) is
            // the agreement of two correct evaluations, as in the kernel's reference test.
            let wp = want["p_value"].as_f64().unwrap();
            assert!(
                (ev.p_value - wp).abs() <= 1e-6 * wp + 1e-300,
                "{name}: p {} vs {wp}",
                ev.p_value
            );
            let ws = want["statistic"].as_f64().unwrap();
            assert!((ev.statistic - ws).abs() <= 1e-8, "{name}: r {} vs {ws}", ev.statistic);
            assert_eq!(ev.violated, wp < 0.05, "{name}");
        }
    }
    assert_eq!(verdicts.len(), 3, "{verdicts:?}");
}
