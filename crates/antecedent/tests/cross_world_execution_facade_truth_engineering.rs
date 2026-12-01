//! Engineering tests of the surface `cross_world_execution_facade_truth.rs` covers. `cross_world_execution_facade_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// The selective temporal executor through its publishing facade function, on the closed-form
/// two-slice linear SCM
/// `L0 = 1 + u0`, `L1 = 0.5 + 0.8 L0 + 1.5 A0 + u1`,
/// `Y = -1 + 0.5 L0 + 0.7 A0 + 2 L1 + 1.2 A1 + u2`: replaying each unit's own noise under
/// always-treat and never-treat gives the per-unit contrast `0.7 + 2 * 1.5 + 1.2 = 4.9`.
mod temporal_selective {
    use antecedent::analysis::cross_world_execution::TemporalExecutor;
    use antecedent::analysis::temporal_counterfactual::{
        ActionHistoryWire, FactualUnitWire, FitWire, TemporalCounterfactual,
        TemporalCounterfactualRequestWire, execute_selective,
    };
    use antecedent_core::ExecutionContext;
    use antecedent_io::temporal_counterfactual_artifact::{
        CounterfactualTemporalGraphWire, TemporalCounterfactualMechanismWire,
    };

    fn simulate(noise: [f64; 3], a: [f64; 2]) -> [f64; 5] {
        let l0 = 1.0 + noise[0];
        let l1 = 0.5 + 0.8 * l0 + 1.5 * a[0] + noise[1];
        let y = -1.0 + 0.5 * l0 + 0.7 * a[0] + 2.0 * l1 + 1.2 * a[1] + noise[2];
        [l0, a[0], l1, a[1], y]
    }

    const NOISE: [[f64; 3]; 4] =
        [[0.3, -0.2, 0.5], [-0.4, 0.6, -0.1], [0.0, 0.1, 0.9], [1.1, -0.7, -0.3]];
    const FACTUAL_ACTIONS: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    const PLUS: [f64; 2] = [1.0, 1.0];
    const MINUS: [f64; 2] = [0.0, 0.0];

    fn mechanism(
        node: &str,
        intercept: f64,
        parents: &[(&str, f64)],
    ) -> TemporalCounterfactualMechanismWire {
        TemporalCounterfactualMechanismWire {
            node: node.into(),
            intercept,
            parent_coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
            noise_halfwidth: None,
        }
    }

    fn request() -> TemporalCounterfactualRequestWire {
        let units: Vec<String> = (0..4).map(|i| format!("unit-{i}")).collect();
        let edges = [
            ("covariate_0", "covariate_1"),
            ("action_0", "covariate_1"),
            ("covariate_0", "outcome"),
            ("action_0", "outcome"),
            ("covariate_1", "outcome"),
            ("action_1", "outcome"),
        ]
        .iter()
        .map(|(p, c)| ((*p).to_owned(), (*c).to_owned()))
        .collect();
        TemporalCounterfactualRequestWire {
            graph: CounterfactualTemporalGraphWire { horizon: 2, edges, latent_confounding: false },
            fit: FitWire {
                fit_id: "fit-known-coefficients".into(),
                mechanisms: vec![
                    mechanism("covariate_0", 1.0, &[]),
                    mechanism("covariate_1", 0.5, &[("covariate_0", 0.8), ("action_0", 1.5)]),
                    mechanism(
                        "outcome",
                        -1.0,
                        &[
                            ("covariate_0", 0.5),
                            ("action_0", 0.7),
                            ("covariate_1", 2.0),
                            ("action_1", 1.2),
                        ],
                    ),
                ],
            },
            snapshot: "snapshot-1".into(),
            factual: (0..4)
                .map(|i| FactualUnitWire {
                    unit: units[i].clone(),
                    history: format!("hist-{i}"),
                    times: [0, 1],
                    values: simulate(NOISE[i], FACTUAL_ACTIONS[i]),
                })
                .collect(),
            plus: ActionHistoryWire {
                name: "always_treat".into(),
                times: [0, 1],
                actions: PLUS,
                units: units.clone(),
            },
            minus: ActionHistoryWire {
                name: "never_treat".into(),
                times: [0, 1],
                actions: MINUS,
                units,
            },
        }
    }

    #[test]
    fn the_selective_executor_replays_each_units_noise_in_both_histories() {
        antecedent::evidence_unit!("capability", "cross_world_execution.temporal_selective");
        let ctx = ExecutionContext::for_tests(7);
        let mut executor = TemporalExecutor::new();
        let first = execute_selective(&mut executor, &request(), &ctx).expect("first execution");
        let second = execute_selective(&mut executor, &request(), &ctx).expect("reused execution");
        assert!(second.execution.work.abductions_reused > 0, "the second run reuses abduction");
        for done in [&first, &second] {
            let report = &done.report;
            assert_eq!(report.units.len(), NOISE.len());
            let (mut plus_sum, mut minus_sum) = (0.0, 0.0);
            for ((row, noise), factual) in report.units.iter().zip(NOISE).zip(FACTUAL_ACTIONS) {
                assert!((row.factual_outcome - simulate(noise, factual)[4]).abs() < 1e-9);
                assert!((row.plus_outcome - simulate(noise, PLUS)[4]).abs() < 1e-9);
                assert!((row.minus_outcome - simulate(noise, MINUS)[4]).abs() < 1e-9);
                plus_sum += simulate(noise, PLUS)[4];
                minus_sum += simulate(noise, MINUS)[4];
            }
            assert!((report.mean_plus - plus_sum / 4.0).abs() < 1e-9);
            assert!((report.mean_minus - minus_sum / 4.0).abs() < 1e-9);
            assert!((report.mean_contrast - 4.9).abs() < 1e-9);
        }
        // The staged answer is the one-shot evaluator's, bit for bit.
        let one_shot = TemporalCounterfactual::evaluate(&request(), &ctx).expect("one-shot");
        assert_eq!(one_shot.report().units, second.report.units);
        assert_eq!(
            one_shot.report().mean_contrast.to_bits(),
            second.report.mean_contrast.to_bits()
        );
    }
}
