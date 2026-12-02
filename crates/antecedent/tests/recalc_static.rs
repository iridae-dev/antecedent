//! Actual-work and independent finite-law oracles for static recalculation.
// SPDX-License-Identifier: MIT OR Apache-2.0
#[path = "../../antecedent-estimate/tests/common/mod.rs"]
mod common;
use antecedent::analysis::recalc_receipt::UtilitySpec;
use antecedent::analysis::recalc_static::{
    StaticResponseRequest, StaticResponseSession, execute_static_response_with_receipt,
};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_graph::{Admg, DenseNodeId};
use antecedent_io::replay_analysis_result;

fn static_oracle() -> serde_json::Value {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assurance/verification/conformance/recalculation/checked_static_design/expected.json"
    )))
    .unwrap()
}
fn utility() -> UtilitySpec {
    UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 }
}
#[test]
fn verma_checked_scalar_functionals_match_enumerated_latent_scm() {
    antecedent::evidence_unit!("capability", "recalculation.static_response");
    let mut columns: Vec<(String, Vec<f64>)> =
        (1..=4).map(|i| (format!("x{i}"), Vec::new())).collect();
    for u in 0..=1 {
        for x1 in 0..=1 {
            for x2 in 0..=1 {
                for x3 in 0..=1 {
                    for x4 in 0..=1 {
                        let probabilities = [
                            0.3,
                            0.5,
                            0.1 + 0.2 * f64::from(x1) + 0.4 * f64::from(u),
                            0.25 + 0.5 * f64::from(x2),
                            0.15 + 0.35 * f64::from(x3) + 0.3 * f64::from(u),
                        ];
                        let bits = [u, x1, x2, x3, x4];
                        let p = probabilities
                            .iter()
                            .zip(bits)
                            .map(|(&p, b)| if b == 1 { p } else { 1.0 - p })
                            .product::<f64>();
                        let count = format!("{:.0}", p * 16_000.0).parse::<usize>().unwrap();
                        for ((_, column), value) in columns.iter_mut().zip([x1, x2, x3, x4]) {
                            column.extend(std::iter::repeat_n(f64::from(value), count));
                        }
                    }
                }
            }
        }
    }
    assert_eq!(columns[0].1.len(), 16_000);
    let mut graph = Admg::with_variables(4);
    for (a, b) in [(0, 1), (1, 2), (2, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    graph.insert_bidirected(DenseNodeId::from_raw(1), DenseNodeId::from_raw(3)).unwrap();
    let request = StaticResponseRequest {
        columns: columns.into(),
        graph,
        treatment: VariableId::from_raw(1),
        outcome: VariableId::from_raw(3),
        support: vec![0.0, 1.0],
        actions: vec![0.0, 1.0],
        baseline: 0,
        active: 1,
        utility: utility(),
    };
    let ctx = ExecutionContext::for_tests(11);
    let mut session = StaticResponseSession::new();
    let result = execute_static_response_with_receipt(&mut session, &request, &ctx).unwrap();
    assert!(
        (result.means[0] - static_oracle()["verma_do_means"][0].as_f64().unwrap()).abs() < 1e-12
    );
    assert!(
        (result.means[1] - static_oracle()["verma_do_means"][1].as_f64().unwrap()).abs() < 1e-12
    );
    assert!((result.contrast - static_oracle()["verma_contrast"].as_f64().unwrap()).abs() < 1e-12);
    replay_analysis_result(&session.export_result(&ctx).unwrap()).unwrap();
}
