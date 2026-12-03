//! Independent numerical oracles for direct public artifact publishers.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() <= tolerance, "{actual} vs {expected}");
}

mod vector {
    use super::{ExecutionContext, close};
    use antecedent::analysis::vector_treatment::{
        ContrastWire, TreatmentRequest, VectorTreatment, VectorTreatmentRequest,
    };

    const X1: [f64; 6] = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    const X2: [f64; 6] = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    const Y: [f64; 6] = [3.0, 2.0, 5.0, 1.0, 0.0, 4.0];
    const S: f64 = 3.25 / 36.0;

    fn treatment(name: &str, values: &[f64], adjustment: &[&str]) -> TreatmentRequest {
        TreatmentRequest {
            name: name.into(),
            values: values.to_vec(),
            adjustment_set: adjustment.iter().map(|a| (*a).to_string()).collect(),
            row_snapshot: "snap".into(),
        }
    }

    fn contrasts() -> Vec<ContrastWire> {
        vec![
            ContrastWire {
                name: "diff".into(),
                weights: vec![("t1".into(), 1.0), ("t2".into(), -1.0)],
            },
            ContrastWire {
                name: "sum".into(),
                weights: vec![("t1".into(), 1.0), ("t2".into(), 1.0)],
            },
        ]
    }

    fn request() -> VectorTreatmentRequest {
        VectorTreatmentRequest {
            outcome: Y.to_vec(),
            row_snapshot: "snap".into(),
            adjustment: vec![],
            treatments: vec![treatment("t1", &X1, &[]), treatment("t2", &X2, &[])],
            covariance: "model_based".into(),
            contrasts: contrasts(),
        }
    }

    #[test]
    #[ignore = "verification assertion"]
    fn joint_vector_matches_hand_solved_ols() {
        antecedent::evidence_unit!("capability", "design_based.vector_treatment_fit");
        let report = VectorTreatment::evaluate_with(&request(), &ExecutionContext::for_tests(0))
            .unwrap()
            .report();
        assert_eq!(report.calibration, "not_measured");
        let result = report.result;
        close(result.coefficients[0].estimate, 2.75, 1e-9);
        close(result.coefficients[1].estimate, 0.75, 1e-9);
        assert_eq!(result.covariance.len(), 4);
        for (got, want) in result.covariance.iter().zip([9.0 * S, -3.0 * S, -3.0 * S, 9.0 * S]) {
            close(*got, want, 1e-9);
        }
        close(result.contrasts[0].estimate, 2.0, 1e-9);
        close(result.contrasts[0].standard_error.powi(2), 24.0 * S, 1e-9);
        close(result.joint_wald.statistic, 85.5 / 6.5, 1e-9);
    }
}

mod latent {
    use super::{ExecutionContext, close};
    use antecedent::analysis::latent_class_effects::{
        LatentClassConfigWire, LatentClassDataWire, LatentClassEffects, LatentClassRequestWire,
    };

    const NOISE: [f64; 4] = [0.5, -0.5, 0.25, -0.25];

    struct Built {
        data: LatentClassDataWire,
    }

    fn push(built: &mut Built, a: f64, x: f64, mean: f64) {
        for e in NOISE {
            built.data.outcome.push(mean + e);
            built.data.treatment.push(a);
            built.data.covariates[0].push(x);
        }
    }

    fn build() -> Built {
        let mut built = Built {
            data: LatentClassDataWire {
                outcome: vec![],
                treatment: vec![],
                covariate_names: vec!["x".into()],
                covariates: vec![vec![]],
            },
        };
        for a in [0.0, 1.0] {
            for x in [-1.0, 0.0, 1.0] {
                push(&mut built, a, x, a + 0.5 * x);
            }
        }
        for a in [0.0, 1.0] {
            for x in [-1.0, 1.0] {
                push(&mut built, a, x, 20.0 - 2.0 * a - 0.5 * x);
            }
        }
        built
    }

    fn config(seed: u64, bootstrap: u32) -> LatentClassConfigWire {
        LatentClassConfigWire {
            classes: 2,
            seed,
            restarts: 10,
            max_iterations: 500,
            tolerance: 1e-10,
            min_class_weight: 0.05,
            min_separation: 0.7,
            variance_floor: 1e-8,
            bootstrap_replicates: bootstrap,
            initial_labels: None,
            assume_conditional_randomization: true,
        }
    }

    fn request(seed: u64, bootstrap: u32) -> LatentClassRequestWire {
        LatentClassRequestWire { config: config(seed, bootstrap), data: build().data }
    }

    #[test]
    #[ignore = "verification assertion"]
    fn latent_effects_match_the_separated_two_class_truth() {
        antecedent::evidence_unit!("capability", "design_based.latent_class_effects");
        let fit =
            LatentClassEffects::fit_with(&request(11, 0), &ExecutionContext::for_tests(0)).unwrap();
        let report = fit.report().meta;
        assert_eq!(report.classes.len(), 2);
        let q = &report.classes[0];
        let p = &report.classes[1];
        close(q.effect, -2.0, 1e-8);
        close(q.weight, 0.4, 1e-12);
        close(q.intercept, 20.0, 1e-8);
        close(q.covariate_coefficients[0], -0.5, 1e-8);
        close(q.residual_variance, 0.15625, 1e-8);
        close(q.effective_n, 16.0, 1e-8);
        close(p.effect, 1.0, 1e-8);
        close(p.weight, 0.6, 1e-12);
        close(p.intercept, 0.0, 1e-8);
        close(p.covariate_coefficients[0], 0.5, 1e-8);
        close(p.residual_variance, 0.15625, 1e-8);
        close(p.effective_n, 24.0, 1e-8);
        close(report.mixture_average_effect, -0.2, 1e-8);
        close(report.min_effect_gap, 3.0, 1e-8);
        close(report.responsibilities.separation, 1.0, 1e-12);
        assert!(q.effect_se.is_none() && report.mixture_average_se.is_none());
    }
}

mod mediation {
    use super::{ExecutionContext, close};
    use antecedent::analysis::nonlinear_mediation::{
        MediationConfigWire, MediationDataWire, MediationPremisesWire, NonlinearMediation,
        NonlinearMediationRequestWire,
    };

    const XS: [f64; 5] = [-1.0, 0.0, 1.0, 2.0, 3.0];
    const EX: f64 = 1.0;
    const ALPHA: f64 = 0.5;
    const GAMMA: f64 = 0.5;
    const SIGMA2: f64 = 0.64;
    const B0: f64 = 1.0;
    const B1: f64 = 0.8;
    const C1: f64 = 0.6;
    const C2: f64 = 0.4;
    const DELTA: f64 = 0.3;
    const BX: f64 = 0.7;

    fn data() -> MediationDataWire {
        let rows = 2.0 * 5.0 * 4.0;
        let v = SIGMA2 * (rows - 3.0) / rows;
        let lo = 0.4_f64;
        let hi = (2.0 * v - lo * lo).sqrt();
        let levels = [-hi, -lo, lo, hi];
        let mut d = MediationDataWire {
            treatment: vec![],
            mediator: vec![],
            outcome: vec![],
            covariate_names: vec!["x".into()],
            covariates: vec![vec![]],
        };
        for a in [0.0, 1.0] {
            for x in XS {
                for e in levels {
                    let m = ALPHA * a + GAMMA * x + e;
                    let y = B0 + B1 * a + C1 * m + C2 * m * m + DELTA * a * m + BX * x;
                    d.treatment.push(a);
                    d.mediator.push(m);
                    d.outcome.push(y);
                    d.covariates[0].push(x);
                }
            }
        }
        d
    }

    fn ignorable() -> MediationPremisesWire {
        MediationPremisesWire {
            unmeasured_treatment_outcome_confounding: false,
            unmeasured_treatment_mediator_confounding: false,
            unmeasured_mediator_outcome_confounding: false,
            treatment_induced_mediator_outcome_confounders: vec![],
            cross_world_independence: true,
        }
    }

    fn config(replicates: u32) -> MediationConfigWire {
        MediationConfigWire {
            estimand: "natural_effects".into(),
            outcome_degree: 2,
            quadrature_nodes: 8,
            integration_tolerance: 1e-6,
            min_arm_count: 10,
            max_support_violation: 0.25,
            bootstrap_replicates: replicates,
            seed: 7,
        }
    }

    fn request(replicates: u32) -> NonlinearMediationRequestWire {
        NonlinearMediationRequestWire {
            premises: ignorable(),
            config: config(replicates),
            data: data(),
        }
    }

    fn truth() -> (f64, f64, f64) {
        let nde = B1 + DELTA * GAMMA * EX;
        let nie = (C1 + DELTA) * ALPHA + C2 * (ALPHA * ALPHA + 2.0 * ALPHA * GAMMA * EX);
        (nde, nie, nde + nie)
    }

    #[test]
    #[ignore = "verification assertion"]
    fn natural_effects_match_the_polynomial_structural_equations() {
        antecedent::evidence_unit!("capability", "structural.nonlinear_mediation_estimate");
        let output =
            NonlinearMediation::estimate_with(&request(0), &ExecutionContext::for_tests(0))
                .unwrap();
        let (direct, indirect, total) = truth();
        close(output.result().natural_direct, direct, 1e-8);
        close(output.result().natural_indirect, indirect, 1e-8);
        close(output.result().total, total, 1e-8);
        close(output.result().mediator.residual_variance, SIGMA2, 1e-9);
        close(output.result().mediator.coefficients[1], ALPHA, 1e-9);
        assert!(output.result().integration_error < 1e-10);
        assert!(output.result().total_interval.is_none());
    }
}

mod temporal {
    use super::{ExecutionContext, close};
    use antecedent::analysis::temporal_counterfactual::{
        ActionHistoryWire, FactualUnitWire, FitWire, TemporalCounterfactual,
        TemporalCounterfactualRequestWire,
    };
    use antecedent_io::temporal_counterfactual_artifact::{
        CounterfactualTemporalGraphWire, TemporalCounterfactualMechanismWire,
    };

    // Known closed-form two-slice SCM:
    //   L0 = 1.0 + u0
    //   L1 = 0.5 + 0.8 L0 + 1.5 A0 + u1
    //   Y  = -1.0 + 0.5 L0 + 0.7 A0 + 2.0 L1 + 1.2 A1 + u2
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

    fn edges() -> Vec<(String, String)> {
        [
            ("covariate_0", "covariate_1"),
            ("action_0", "covariate_1"),
            ("covariate_0", "outcome"),
            ("action_0", "outcome"),
            ("covariate_1", "outcome"),
            ("action_1", "outcome"),
        ]
        .iter()
        .map(|(p, c)| ((*p).to_owned(), (*c).to_owned()))
        .collect()
    }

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

    fn fit() -> FitWire {
        FitWire {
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
        }
    }

    fn request() -> TemporalCounterfactualRequestWire {
        let units: Vec<String> = (0..4).map(|i| format!("unit-{i}")).collect();
        TemporalCounterfactualRequestWire {
            graph: CounterfactualTemporalGraphWire {
                horizon: 2,
                edges: edges(),
                latent_confounding: false,
            },
            fit: fit(),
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
    #[ignore = "verification assertion"]
    fn paired_counterfactuals_replay_the_same_exogenous_noise() {
        antecedent::evidence_unit!("capability", "counterfactual.temporal_fixed_population");
        let output =
            TemporalCounterfactual::evaluate(&request(), &ExecutionContext::for_tests(7)).unwrap();
        let report = output.report();
        assert_eq!(report.units.len(), NOISE.len());
        let (mut plus_sum, mut minus_sum) = (0.0, 0.0);
        for ((row, noise), factual) in report.units.iter().zip(NOISE).zip(FACTUAL_ACTIONS) {
            close(row.factual_outcome, simulate(noise, factual)[4], 1e-9);
            close(row.plus_outcome, simulate(noise, PLUS)[4], 1e-9);
            close(row.minus_outcome, simulate(noise, MINUS)[4], 1e-9);
            close(row.plus_outcome - row.minus_outcome, 4.9, 1e-9);
            plus_sum += simulate(noise, PLUS)[4];
            minus_sum += simulate(noise, MINUS)[4];
        }
        close(report.mean_plus, plus_sum / 4.0, 1e-9);
        close(report.mean_minus, minus_sum / 4.0, 1e-9);
        close(report.mean_contrast, 4.9, 1e-9);
        assert!(report.receipt.shared_by_both_worlds);
    }
}

mod dose {
    use super::{ExecutionContext, close};
    use antecedent::analysis::dose_grid_functional::{
        DoseClaimsWire, DoseFunctionalWire, DoseGridFunctional, DoseGridRequestWire,
    };

    #[test]
    #[ignore = "verification assertion"]
    fn plain_local_quadratic_reproduces_its_known_level() {
        antecedent::evidence_unit!("capability", "design_based.dose_grid_functional_estimate");
        let dose: Vec<f64> = (0..201).map(|i| f64::from(i) / 50.0).collect();
        let outcome: Vec<f64> = dose.iter().map(|d| 1.0 + 0.5 * d + 0.25 * d * d).collect();
        let grid = vec![0.5, 1.0, 2.0, 3.5];
        let request = DoseGridRequestWire {
            design: "randomized_dose".into(),
            quadratic_mean: false,
            functional: DoseFunctionalWire { kind: "level".into(), from: None, to: None },
            grid,
            bandwidth: 0.4,
            bandwidth_range: (0.1, 1.0),
            minimum_local_ess: 10.0,
            claims: DoseClaimsWire {
                pointwise_level: true,
                derivative: false,
                simultaneous_band: false,
            },
            dose,
            outcome,
            bias_aware: None,
            sampling_weights: None,
            cluster: None,
            serial_lag: None,
        };
        let output =
            DoseGridFunctional::evaluate_with_context(request, &ExecutionContext::for_tests(0))
                .unwrap();
        let result = output.result();
        assert!(result.bias_aware.is_none());
        assert_eq!(result.levels.len(), 4);
        for (point, (dose, expected)) in
            result.levels.iter().zip([(0.5, 1.3125), (1.0, 1.75), (2.0, 3.0), (3.5, 5.8125)])
        {
            close(point.dose, dose, 1e-12);
            close(point.value, expected, 1e-7);
            assert_eq!(point.support, "supported");
        }
    }
}
