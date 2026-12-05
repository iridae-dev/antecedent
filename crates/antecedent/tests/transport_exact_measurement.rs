//! Point accuracy of the exact target law under a fixed invariant binary SCM.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

#[allow(dead_code, reason = "the example supplies the retained binary transport fixture")]
#[path = "../../../examples/rust/transport_exact.rs"]
mod binary_transport;

use antecedent_core::{ExecutionContext, Value, VariableId};
use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim, stream_seed,
};

const TEST: &str = "exact_transport_binary_law_accuracy";
const LEVEL: f64 = 0.99;

#[doc = "antecedent-measurement-group 1845 once"]
#[doc = "antecedent-measurement-assay capability:structural.exact_law_transport target_probability_mass cov.exact_transport.dag.exact.none.l99.exact_transport_binary_law_accuracy.v2_validation_none"]
#[test]
#[ignore = "performance: measure with assurance/measurement.sh"]
fn exact_transport_binary_law_accuracy() {
    let mut tally = CoverageTally::for_record(
        RecordKey { test: TEST, dgp: "invariant_binary_threshold_scm", interval: "none" },
        LEVEL,
    );
    for observed in map_replicates(n_sim(), |replicate| {
        // Y_x = [U < p_x], with U uniform and independent of the intervention.
        // Equal mechanisms in both populations make the target law analytic.
        let ctx = ExecutionContext::for_tests(stream_seed(replicate, 0x88bf_9521));
        let mut rng = ctx.rng.stream(1);
        let probability = [0, 1].map(|_| 0.05 + 0.9 * rng.next_f64());
        let expected = probability.map(|p| [1.0 - p, p]);
        let (diagram, functional) = binary_transport::identify().expect("invariant binary law");
        let mut output = [[0.0; 2]; 2];
        for (arm, x) in [0, 1].into_iter().enumerate() {
            let plan = binary_transport::prepare(
                functional.clone(),
                diagram.clone(),
                "synthetic",
                expected[0],
                expected[1],
                x,
            )
            .ok()?;
            let result = plan.estimate_retained(&ctx).ok()?;
            let distribution = result.distribution();
            assert_eq!(distribution.outcomes.as_ref(), &[VariableId::from_raw(1)]);
            assert_eq!(distribution.atoms.len(), 2);
            assert_eq!(distribution.probabilities.len(), 2);
            for (state, (atom, mass)) in
                distribution.atoms.iter().zip(distribution.probabilities.iter()).enumerate()
            {
                assert_eq!(atom.as_ref(), &[Value::Int64(i64::try_from(state).unwrap())]);
                output[arm][state] = *mass;
            }
            assert_eq!(result.publication_unit(), Some("structural.exact_law_transport"));
        }
        let success = output
            .iter()
            .flatten()
            .zip(expected.iter().flatten())
            .all(|(a, b)| (a - b).abs() <= 1e-12);
        Some((output, success))
    }) {
        let Some((output, success)) = observed else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &Construction {
                query: "ExactTransport".into(),
                graph_class: "Dag".into(),
                structure: "fixed".into(),
                modality: "exact_law".into(),
                inference: "Exact".into(),
                estimator: "classical_transport".into(),
                interval_method: "none".into(),
                se_kind: String::new(),
                dependence: String::new(),
                posterior: String::new(),
                functional: "target_probability_mass".into(),
                identification: "point".into(),
                reported_level: LEVEL,
                unit: Some("capability\tstructural.exact_law_transport".into()),
            },
            ScopeFacts {
                row_count: 2,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "none",
        );
        let [control, treated] = output;
        tally.record_performance(&[control[0], control[1], treated[0], treated[1]][..], success);
    }
    tally.assert_performance("complete_target_mass_absolute_error_at_most_1e-12");
}

/// invariant binary SCM, target law (1-p,p) by hand
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_exact_transport_publishes_the_analytic_target_law() {
    antecedent::evidence_unit!("capability", "structural.exact_law_transport");
    // Y_x = [U < p_x] with U uniform and equal mechanisms in both populations, so the target
    // law at do(X = x) is (1 - p_x, p_x) by hand.
    let ctx = ExecutionContext::for_tests(0);
    let expected = [0.3_f64, 0.8].map(|p| [1.0 - p, p]);
    let (diagram, functional) = binary_transport::identify().expect("invariant binary law");
    for (arm, x) in [0, 1].into_iter().enumerate() {
        let plan = binary_transport::prepare(
            functional.clone(),
            diagram.clone(),
            "synthetic",
            expected[0],
            expected[1],
            x,
        )
        .expect("the exact transport prepares");
        let result = plan.estimate_retained(&ctx).expect("the exact transport estimates");
        let distribution = result.distribution();
        assert_eq!(distribution.outcomes.as_ref(), &[VariableId::from_raw(1)]);
        assert_eq!(distribution.probabilities.len(), 2);
        for (state, (atom, mass)) in
            distribution.atoms.iter().zip(distribution.probabilities.iter()).enumerate()
        {
            assert_eq!(atom.as_ref(), &[Value::Int64(i64::try_from(state).unwrap())]);
            assert!((mass - expected[arm][state]).abs() <= 1e-12, "{mass} vs {expected:?}");
        }
        assert_eq!(result.publication_unit(), Some("structural.exact_law_transport"));
    }
}
