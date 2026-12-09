use super::*;
use crate::mechanism_expr::MechanismExpression as E;

fn c(value: f64) -> E {
    E::Constant { value }
}
fn var(variable: usize) -> E {
    E::Variable { variable }
}
fn par(parameter: usize) -> E {
    E::Parameter { parameter }
}
fn add(terms: Vec<E>) -> E {
    E::Add { terms }
}
fn mul(factors: Vec<E>) -> E {
    E::Multiply { factors }
}
fn neg(e: E) -> E {
    mul(vec![c(-1.0), e])
}
fn sqrt_of(expression: E) -> SdeDiffusion {
    SdeDiffusion { expression, square_root: true }
}
fn plain(expression: E) -> SdeDiffusion {
    SdeDiffusion { expression, square_root: false }
}
fn named(name: &str, value: f64) -> SdeParameter {
    SdeParameter { name: name.into(), value }
}
fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

/// The documented SIR system: nonlinear transmission `beta (1 + a u(t)) S I / N`, a seasonal
/// input, sqrt-type state-dependent noise and reflecting bounds on `[0, N]`.
fn epidemic() -> SdeSystem {
    let flux =
        mul(vec![par(0), add(vec![c(1.0), mul(vec![par(1), var(3)])]), var(0), var(1), c(0.001)]);
    let recovery = mul(vec![par(2), var(1)]);
    SdeSystem {
        variables: vec!["S".into(), "I".into(), "R".into()],
        inputs: vec![SdeInput {
            name: "season".into(),
            interpolation: SdeInterpolation::Linear,
            times: vec![0.0, 5.0, 10.0, 15.0, 20.0],
            values: vec![-1.0, 0.0, 1.0, 0.0, -1.0],
            envelope: Some([-1.0, 1.0]),
        }],
        parameters: vec![named("beta", 0.6), named("amplitude", 0.3), named("gamma", 0.25)],
        drift: vec![
            neg(flux.clone()),
            add(vec![flux.clone(), neg(recovery.clone())]),
            recovery.clone(),
        ],
        diffusion: vec![
            sqrt_of(flux.clone()),
            sqrt_of(add(vec![flux, recovery.clone()])),
            sqrt_of(recovery),
        ],
        boundaries: vec![
            SdeBoundary {
                lower: Some(0.0),
                upper: Some(1000.0),
                rule: SdeBoundaryRule::Reflect
            };
            3
        ],
    }
}

fn epidemic_policy() -> SdeSimulationPolicy {
    SdeSimulationPolicy {
        start: 0.0,
        step: 0.05,
        steps: 400,
        output_every: 80,
        scheme: SdeScheme::EulerMaruyama,
        paths: 200,
        seed: 20_260_101,
        weak_tolerance: 0.05,
        check_step: true,
        retain_final_samples: false,
    }
}

fn lockdown() -> SdeWorld {
    SdeWorld {
        id: "lockdown".into(),
        actions: vec![],
        inputs: vec![SdeInput {
            name: "season".into(),
            interpolation: SdeInterpolation::PiecewiseConstant,
            times: vec![0.0],
            values: vec![-1.0],
            envelope: Some([-1.0, 1.0]),
        }],
    }
}

fn suppress() -> SdeWorld {
    SdeWorld {
        id: "suppress".into(),
        actions: vec![SdeAction { variable: 1, times: vec![5.0], values: vec![20.0] }],
        inputs: vec![],
    }
}

fn reference() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../assurance/verification/conformance/gcm/nonlinear_sde_ensemble/expected.json"
    ))
    .unwrap()
}

fn grid(value: &serde_json::Value) -> Vec<Vec<f64>> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect())
        .collect()
}

fn numbers(value: &serde_json::Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

fn assert_grid(actual: &[Vec<f64>], expected: &[Vec<f64>], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} rows");
    for (t, (a, e)) in actual.iter().zip(expected).enumerate() {
        for (i, (x, y)) in a.iter().zip(e).enumerate() {
            assert!((x - y).abs() <= 1e-8 * (1.0 + y.abs()), "{label}[{t}][{i}]: {x} vs {y}");
        }
    }
}

#[test]
fn counter_normals_match_the_independent_generator() {
    let document = reference();
    for case in document["rng"]["cases"].as_array().unwrap() {
        let value = counter_normal(
            case["seed"].as_u64().unwrap(),
            case["path"].as_u64().unwrap(),
            case["step"].as_u64().unwrap(),
            case["component"].as_u64().unwrap(),
        );
        assert!((value - case["value"].as_f64().unwrap()).abs() < 1e-12, "{case}");
    }
}

#[test]
fn boundaries_reflect_and_clamp_and_inputs_interpolate() {
    let reflect =
        SdeBoundary { lower: Some(0.0), upper: Some(10.0), rule: SdeBoundaryRule::Reflect };
    assert_eq!(reflect.apply(-3.0).to_bits(), 3.0_f64.to_bits());
    assert_eq!(reflect.apply(12.0).to_bits(), 8.0_f64.to_bits());
    assert_eq!(reflect.apply(23.0).to_bits(), 3.0_f64.to_bits());
    let clamp = SdeBoundary { lower: Some(0.0), upper: None, rule: SdeBoundaryRule::Clamp };
    assert_eq!(clamp.apply(-3.0).abs().to_bits(), 0.0_f64.to_bits());
    assert_eq!(clamp.apply(4.0).to_bits(), 4.0_f64.to_bits());
    let one_sided = SdeBoundary { lower: Some(1.0), upper: None, rule: SdeBoundaryRule::Reflect };
    assert_eq!(one_sided.apply(-1.0).to_bits(), 3.0_f64.to_bits());
    let system = epidemic();
    let linear = &system.inputs[0];
    assert_eq!(linear.value_at(-5.0).to_bits(), (-1.0_f64).to_bits());
    assert!((linear.value_at(2.5) + 0.5).abs() < 1e-15);
    assert_eq!(linear.value_at(99.0).to_bits(), (-1.0_f64).to_bits());
    let steps = SdeInput {
        name: "u".into(),
        interpolation: SdeInterpolation::PiecewiseConstant,
        times: vec![0.0, 1.0],
        values: vec![3.0, 4.0],
        envelope: None,
    };
    assert_eq!(steps.value_at(0.999).to_bits(), 3.0_f64.to_bits());
    assert_eq!(steps.value_at(1.0).to_bits(), 4.0_f64.to_bits());
}

#[test]
fn the_epidemic_system_is_certified_with_a_degenerate_square_root_diffusion() {
    let compiled = epidemic().compile().unwrap();
    let certificate = compiled.certificate();
    // Row sums of |d drift / d state| over S, I in [0, N]: 0.78 + 0.78 for the S row.
    assert!(
        certificate.drift_lipschitz > 1.55 && certificate.drift_lipschitz < 1.6,
        "{}",
        certificate.drift_lipschitz
    );
    assert_eq!(certificate.diffusion_lipschitz, None);
    assert_eq!(certificate.square_root_degenerate, vec![0, 1, 2]);
    assert!(!certificate.diagonal_milstein_admissible);
}

#[test]
fn unbounded_nonlinear_growth_is_refused_with_a_typed_reason() {
    let system = SdeSystem {
        variables: vec!["x".into()],
        inputs: vec![],
        parameters: vec![named("s", 0.1)],
        drift: vec![mul(vec![var(0), var(0)])],
        diffusion: vec![plain(par(0))],
        boundaries: vec![],
    };
    match system.compile() {
        Err(SdeError::Unsupported { code, .. }) => {
            assert_eq!(code, antecedent_core::reason_details::sde::UNBOUNDED_GROWTH);
        }
        other => panic!("{other:?}"),
    }
    // The same nonlinearity on a declared box is certified.
    let mut boxed = system;
    boxed.boundaries =
        vec![SdeBoundary { lower: Some(-2.0), upper: Some(2.0), rule: SdeBoundaryRule::Reflect }];
    let certificate = boxed.compile().unwrap().certificate().clone();
    assert!(certificate.drift_lipschitz >= 4.0 && certificate.drift_lipschitz < 4.01);
}

#[test]
fn direct_held_value_uses_inclusive_declared_boundaries() {
    let plan = WorldPlan {
        id: "hold".into(),
        actions: vec![SdeAction {
            variable: 1,
            times: vec![1_000_000_000.0, 1_000_000_001.0],
            values: vec![20.0, 30.0],
        }],
        inputs: vec![],
    };
    assert_eq!(plan.held_value(1, 999_999_999.5), None);
    assert_eq!(plan.held_value(1, 1_000_000_000.0), Some(20.0));
    assert_eq!(plan.held_value(1, 1_000_000_000.5), Some(20.0));
    assert_eq!(plan.held_value(1, 1_000_000_001.0), Some(30.0));
    assert_eq!(plan.held_value(1, f64::NAN), None);
    assert_eq!(plan.held_value(1, f64::INFINITY), None);
}

#[test]
fn milstein_is_refused_when_a_diffusion_depends_on_another_state() {
    let compiled = epidemic().compile().unwrap();
    let mut policy = epidemic_policy();
    policy.scheme = SdeScheme::Milstein;
    match simulate_sde(&compiled, None, &[950.0, 50.0, 0.0], &policy, &[], &[], &ctx()) {
        Err(SdeError::Unsupported { code, .. }) => {
            assert_eq!(code, antecedent_core::reason_details::sde::MILSTEIN_NONCOMMUTATIVE);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn continuous_world_planning_keeps_validation_without_a_simulation_grid() {
    let system = epidemic();
    let mut world = SdeWorld {
        id: "hold".into(),
        actions: vec![SdeAction { variable: 1, times: vec![0.07], values: vec![20.0] }],
        inputs: vec![],
    };
    let plan = system.plan_world_continuous(&world, 0.0).unwrap();
    assert_eq!(plan.held_value(1, 0.07), Some(20.0));
    assert!(system.plan_world(&world, 0.0, 0.05).is_err());
    assert!(system.plan_world_continuous(&world, f64::INFINITY).is_err());
    world.actions[0].values[0] = -1.0;
    assert!(system.plan_world_continuous(&world, 0.0).is_err());
    world.actions[0].values[0] = 20.0;
    world.actions.push(world.actions[0].clone());
    assert!(system.plan_world_continuous(&world, 0.0).is_err());
}

#[test]
fn declarations_outside_the_certified_envelope_the_grid_or_the_state_bounds_are_refused() {
    // Case: forged input envelopes refuse outside values in base and world.
    {
        let mut base = epidemic();
        base.inputs[0].values[0] = 5.0;
        assert!(matches!(
            base.compile(),
            Err(SdeError::Unsupported {
                code: antecedent_core::reason_details::sde::INPUT_OUTSIDE_CERTIFIED_ENVELOPE,
                ..
            })
        ));

        let compiled = epidemic().compile().unwrap();
        let mut world = lockdown();
        world.inputs[0].values[0] = 10.0;
        world.inputs[0].envelope = Some([-1.0, 1.0]);
        assert!(matches!(
            simulate_sde(
                &compiled,
                None,
                &[950.0, 50.0, 0.0],
                &epidemic_policy(),
                &[world],
                &[],
                &ctx()
            ),
            Err(SdeError::Unsupported {
                code: antecedent_core::reason_details::sde::INPUT_OUTSIDE_CERTIFIED_ENVELOPE,
                ..
            })
        ));
        // Values exactly at the declared closed endpoints remain valid.
        assert!(epidemic().compile().is_ok());
    }

    // Case: input and action declarations are checked against the certificate and the grid.
    {
        let compiled = epidemic().compile().unwrap();
        let initial = [950.0, 50.0, 0.0];
        let mut wide = lockdown();
        wide.inputs[0].values = vec![2.0];
        wide.inputs[0].envelope = Some([-1.0, 2.0]);
        match simulate_sde(&compiled, None, &initial, &epidemic_policy(), &[wide], &[], &ctx()) {
            Err(SdeError::Unsupported { code, .. }) => {
                assert_eq!(
                    code,
                    antecedent_core::reason_details::sde::INPUT_OUTSIDE_CERTIFIED_ENVELOPE
                );
            }
            other => panic!("{other:?}"),
        }
        let mut off_grid = suppress();
        off_grid.actions[0].times = vec![5.013];
        match simulate_sde(&compiled, None, &initial, &epidemic_policy(), &[off_grid], &[], &ctx())
        {
            Err(SdeError::Unsupported { code, .. }) => {
                assert_eq!(code, antecedent_core::reason_details::sde::ACTION_TIME_OFF_GRID);
            }
            other => panic!("{other:?}"),
        }
        let mut outside = suppress();
        outside.actions[0].values = vec![5000.0];
        assert!(matches!(
            simulate_sde(&compiled, None, &initial, &epidemic_policy(), &[outside], &[], &ctx()),
            Err(SdeError::Invalid(_))
        ));
        assert!(matches!(
            simulate_sde(
                &compiled,
                None,
                &[2000.0, 50.0, 0.0],
                &epidemic_policy(),
                &[],
                &[],
                &ctx()
            ),
            Err(SdeError::Invalid(_))
        ));
    }
}

#[test]
fn the_epidemic_ensemble_replays_the_independent_numpy_reference() {
    let document = reference();
    let compiled = epidemic().compile().unwrap();
    let contrasts = [
        SdeContrast {
            id: "lockdown_vs_baseline".into(),
            treated: "lockdown".into(),
            control: "baseline".into(),
        },
        SdeContrast {
            id: "suppress_vs_baseline".into(),
            treated: "suppress".into(),
            control: "baseline".into(),
        },
    ];
    let report = simulate_sde(
        &compiled,
        None,
        &[950.0, 50.0, 0.0],
        &epidemic_policy(),
        &[lockdown(), suppress()],
        &contrasts,
        &ctx(),
    )
    .unwrap();
    assert_eq!(report.times, vec![0.0, 4.0, 8.0, 12.0, 16.0, 20.0]);
    for world in &report.worlds {
        let expected = &document["epidemic"]["worlds"][world.id.as_str()];
        assert_grid(&world.mean, &grid(&expected["mean"]), &format!("{} mean", world.id));
        assert_grid(
            &world.variance,
            &grid(&expected["variance"]),
            &format!("{} variance", world.id),
        );
        let numerical = world.numerical.as_ref().unwrap();
        assert_grid(
            &numerical.weak_difference,
            &grid(&expected["weak_difference"]),
            &format!("{} weak difference", world.id),
        );
    }
    for contrast in &report.contrasts {
        let expected = &document["epidemic"]["contrasts"][contrast.id.as_str()];
        assert_grid(
            &contrast.mean_difference,
            &grid(&expected["mean_difference"]),
            &format!("{} contrast", contrast.id),
        );
        assert_grid(
            &contrast.monte_carlo_standard_error,
            &grid(&expected["standard_error"]),
            &format!("{} contrast standard error", contrast.id),
        );
    }
    // Scientific content of the interventions: a lockdown lowers the final recovered count
    // and a held low prevalence leaves more susceptibles, each by many standard errors.
    let last = report.times.len() - 1;
    let lock = &report.contrasts[0];
    assert!(
        lock.mean_difference[last][2] < -50.0 * lock.monte_carlo_standard_error[last][2].max(1.0)
    );
    let held = &report.contrasts[1];
    assert!(held.mean_difference[last][0] > 100.0);
}

#[test]
fn held_components_are_exact_and_share_noise_with_the_baseline_until_the_action() {
    let compiled = epidemic().compile().unwrap();
    let report = simulate_sde(
        &compiled,
        None,
        &[950.0, 50.0, 0.0],
        &epidemic_policy(),
        &[suppress()],
        &[],
        &ctx(),
    )
    .unwrap();
    let (base, held) = (&report.worlds[0], &report.worlds[1]);
    // Output times 0 and 4 precede the action at 5: identical bit for bit.
    assert_eq!(base.mean[1], held.mean[1]);
    assert_eq!(base.mean[0], held.mean[0]);
    for t in 2..report.times.len() {
        assert_eq!(held.mean[t][1].to_bits(), 20.0_f64.to_bits());
        assert_eq!(held.variance[t][1].abs().to_bits(), 0.0_f64.to_bits());
    }
}

#[test]
fn simulation_replays_exactly_and_the_seed_changes_the_ensemble() {
    let compiled = epidemic().compile().unwrap();
    let run = |seed: u64| {
        let mut policy = epidemic_policy();
        policy.seed = seed;
        policy.paths = 40;
        simulate_sde(&compiled, None, &[950.0, 50.0, 0.0], &policy, &[lockdown()], &[], &ctx())
            .unwrap()
    };
    assert_eq!(run(11), run(11));
    assert_ne!(run(11).worlds[0].mean, run(12).worlds[0].mean);
}

fn cir_system() -> SdeSystem {
    SdeSystem {
        variables: vec!["x".into()],
        inputs: vec![SdeInput {
            name: "forcing".into(),
            interpolation: SdeInterpolation::PiecewiseConstant,
            times: vec![0.0, 5.0],
            values: vec![1.0, 2.0],
            envelope: None,
        }],
        parameters: vec![named("a", 1.5), named("b", 0.5), named("sigma", 0.5)],
        drift: vec![add(vec![mul(vec![par(0), var(1)]), neg(mul(vec![par(1), var(0)]))])],
        diffusion: vec![sqrt_of(mul(vec![par(2), par(2), var(0)]))],
        boundaries: vec![SdeBoundary {
            lower: Some(0.0),
            upper: None,
            rule: SdeBoundaryRule::Reflect,
        }],
    }
}

/// Exact mean and variance of the Euler-Maruyama scheme itself: the drift is linear and the
/// noise variance is linear in the state, so both obey closed recursions.
fn em_moments(dt: f64, steps: usize, every: usize) -> (Vec<f64>, Vec<f64>) {
    let (a, b, sigma) = (1.5, 0.5, 0.5);
    let (mut m, mut v) = (10.0, 0.0);
    let (mut means, mut variances) = (vec![m], vec![v]);
    for n in 0..steps {
        let t = n as f64 * dt;
        let u = if t >= 5.0 { 2.0 } else { 1.0 };
        let next_v = (1.0 - b * dt) * (1.0 - b * dt) * v + sigma * sigma * m * dt;
        m += (a * u - b * m) * dt;
        v = next_v;
        if (n + 1) % every == 0 {
            means.push(m);
            variances.push(v);
        }
    }
    (means, variances)
}

#[test]
fn action_cells_are_stable_at_large_time_origins() {
    let compiled = cir_system().compile().unwrap();
    let action = SdeWorld {
        id: "hold".into(),
        inputs: vec![],
        actions: vec![SdeAction { variable: 0, times: vec![1_000_005.3], values: vec![20.0] }],
    };
    let policy = SdeSimulationPolicy {
        start: 1_000_000.0,
        step: 0.1,
        steps: 60,
        output_every: 1,
        scheme: SdeScheme::EulerMaruyama,
        paths: 2,
        seed: 7,
        weak_tolerance: 0.05,
        check_step: true,
        retain_final_samples: false,
    };
    let report = simulate_sde(&compiled, None, &[10.0], &policy, &[action], &[], &ctx()).unwrap();
    let held = &report.worlds[1].mean;
    assert_ne!(held[52][0].to_bits(), 20.0_f64.to_bits());
    assert_eq!(held[53][0].to_bits(), 20.0_f64.to_bits());
    assert_eq!(held[54][0].to_bits(), 20.0_f64.to_bits());
    let prestart = SdeWorld {
        id: "prior".into(),
        inputs: vec![],
        actions: vec![SdeAction {
            variable: 0,
            times: vec![999_999.0, 999_999.5],
            values: vec![15.0, 17.0],
        }],
    };
    let report = simulate_sde(&compiled, None, &[10.0], &policy, &[prestart], &[], &ctx()).unwrap();
    assert_eq!(report.worlds[1].mean[0][0].to_bits(), 17.0_f64.to_bits());
    let mut invalid = policy;
    invalid.start = 1e20;
    assert!(invalid.validate().is_err());
}

#[test]
fn square_root_diffusion_matches_the_exact_moment_odes_with_monte_carlo_tolerance() {
    let document = reference();
    let exact_mean = numbers(&document["cir"]["exact_mean"]);
    let compiled = cir_system().compile().unwrap();
    assert_eq!(compiled.certificate().square_root_degenerate, vec![0]);
    assert_eq!(compiled.certificate().diffusion_lipschitz, None);
    let policy = SdeSimulationPolicy {
        start: 0.0,
        step: 0.05,
        steps: 200,
        output_every: 40,
        scheme: SdeScheme::EulerMaruyama,
        paths: 4000,
        seed: 7,
        weak_tolerance: 0.05,
        check_step: true,
        retain_final_samples: false,
    };
    let report = simulate_sde(&compiled, None, &[10.0], &policy, &[], &[], &ctx()).unwrap();
    let world = &report.worlds[0];
    let (coarse_mean, coarse_var) = em_moments(0.05, 200, 40);
    let (fine_mean, _) = em_moments(0.025, 400, 80);
    let numerical = world.numerical.as_ref().unwrap();
    assert_eq!(numerical.refined_step.to_bits(), 0.025_f64.to_bits());
    for t in 0..exact_mean.len() {
        let se = world.monte_carlo_standard_error[t][0];
        // The ensemble reproduces the scheme's own mean within Monte Carlo error ...
        assert!((world.mean[t][0] - coarse_mean[t]).abs() <= 4.5 * se + 1e-12, "mean {t}");
        // ... which is within a small, step-controlled distance of the exact mean-path ODE,
        assert!((coarse_mean[t] - exact_mean[t]).abs() < 0.06, "scheme bias {t}");
        // and halving the step reduces that distance.
        assert!(
            (fine_mean[t] - exact_mean[t]).abs() <= (coarse_mean[t] - exact_mean[t]).abs() + 1e-12,
            "halving {t}"
        );
        let expected_difference = coarse_mean[t] - fine_mean[t];
        let spread = numerical.weak_difference_standard_error[t][0];
        assert!(
            (numerical.weak_difference[t][0] - expected_difference).abs() <= 4.5 * spread + 1e-12,
            "weak difference {t}"
        );
        if t > 0 {
            let tolerance = 6.0 * coarse_var[t] * (2.0 / (policy.paths as f64 - 1.0)).sqrt();
            assert!((world.variance[t][0] - coarse_var[t]).abs() <= tolerance, "variance {t}");
        }
    }
    // Monte Carlo error is reported and is far smaller than the process spread.
    assert!(world.monte_carlo_standard_error[5][0] < 0.1 * world.variance[5][0].sqrt());
    let disabled = SdeSimulationPolicy { check_step: false, ..policy };
    let plain = simulate_sde(&compiled, None, &[10.0], &disabled, &[], &[], &ctx()).unwrap();
    assert!(plain.worlds[0].numerical.is_none());
    assert_eq!(plain.worlds[0].mean, world.mean);
}

#[test]
fn report_admission_includes_reports_and_keeps_path_only_route() {
    let compiled = cir_system().compile().unwrap();
    let policy = SdeSimulationPolicy {
        start: 0.0,
        step: 0.1,
        steps: 2,
        output_every: 1,
        scheme: SdeScheme::EulerMaruyama,
        paths: 2,
        seed: 0,
        weak_tolerance: 0.05,
        check_step: false,
        retain_final_samples: false,
    };
    let limited = ctx().with_memory_limit(Some(4300));
    let path_lease = admit(&compiled, &policy, 1, 0, false, 0, &limited).unwrap();
    drop(path_lease);
    assert!(admit(&compiled, &policy, 1, 1, true, 0, &limited).is_err());
    let unlimited = ctx();
    assert!(admit(&compiled, &policy, 64, 4096, true, 0, &unlimited).is_ok());
    let huge = SdeSimulationPolicy { steps: 65_536, output_every: 1, ..policy.clone() };
    // The work of the huge run is charged to the context's fit work limit.
    let tight_work = ctx().with_fit_work_limit(1_000_000);
    assert!(admit(&compiled, &huge, 64, 4096, true, 0, &tight_work).is_err());
    // A run past the old fixed path and step-evaluation caps is admitted at the default limits.
    let wide = SdeSimulationPolicy { paths: 2_000_000, ..policy.clone() };
    assert!(admit(&compiled, &wide, 1, 0, false, 0, &unlimited).is_ok());
    // And the retained bytes are refused by the memory limit alone.
    assert!(admit(&compiled, &wide, 1, 0, false, 0, &limited).is_err());
    let cancelled = ctx();
    cancelled.cancellation.cancel();
    assert!(numerical_error(|_, _, _| 0.0, |_, _, _| 0.0, 2, 1, 1, 0.1, 0.05, &cancelled).is_err());
}

#[test]
fn parameter_overrides_recertify_both_sde_execution_routes() {
    let compiled = cir_system().compile().unwrap();
    let policy = SdeSimulationPolicy {
        start: 0.0,
        step: 0.01,
        steps: 2,
        output_every: 1,
        scheme: SdeScheme::EulerMaruyama,
        paths: 2,
        seed: 9,
        weak_tolerance: 0.05,
        check_step: false,
        retain_final_samples: false,
    };
    let theta = [1.5, 5.0, 0.5];
    let report = simulate_sde(&compiled, Some(&theta), &[10.0], &policy, &[], &[], &ctx()).unwrap();
    assert_eq!(report.parameters, theta);
    assert!(report.certificate.drift_lipschitz > 9.0 * compiled.certificate().drift_lipschitz);
    let mut unbounded = cir_system();
    unbounded.parameters[0].value = 0.0;
    unbounded.drift[0] = mul(vec![par(0), var(0), var(0)]);
    let compiled = unbounded.compile().unwrap();
    let bad_theta = [1.0, 0.5, 0.5];
    assert!(simulate_sde(&compiled, Some(&bad_theta), &[10.0], &policy, &[], &[], &ctx()).is_err());
    let world = SdeWorld { id: "observational".into(), actions: vec![], inputs: vec![] };
    assert!(
        sample_sde_paths(&compiled, Some(&bad_theta), &[10.0], &policy, &world, &ctx()).is_err()
    );
}

#[test]
fn paired_contrasts_have_a_smaller_standard_error_than_independent_arms() {
    let compiled = cir_system().compile().unwrap();
    let boost = SdeWorld {
        id: "boost".into(),
        actions: vec![],
        inputs: vec![SdeInput {
            name: "forcing".into(),
            interpolation: SdeInterpolation::PiecewiseConstant,
            times: vec![0.0],
            values: vec![2.0],
            envelope: Some([1.0, 2.0]),
        }],
    };
    let policy = SdeSimulationPolicy {
        start: 0.0,
        step: 0.05,
        steps: 200,
        output_every: 200,
        scheme: SdeScheme::EulerMaruyama,
        paths: 1000,
        seed: 41,
        weak_tolerance: 0.05,
        check_step: false,
        retain_final_samples: true,
    };
    let contrast =
        SdeContrast { id: "effect".into(), treated: "boost".into(), control: "baseline".into() };
    let report =
        simulate_sde(&compiled, None, &[10.0], &policy, &[boost], &[contrast], &ctx()).unwrap();
    let paired = report.contrasts[0].monte_carlo_standard_error[1][0];
    let independent = (report.worlds[0].monte_carlo_standard_error[1][0].powi(2)
        + report.worlds[1].monte_carlo_standard_error[1][0].powi(2))
    .sqrt();
    assert!(paired < 0.8 * independent, "paired {paired} vs independent {independent}");
    // The joint response law is retained path by path, in the same order in both worlds.
    let samples = report.worlds[1].final_samples.as_ref().unwrap();
    assert_eq!(samples.len(), 1000);
    let mean: f64 = samples.iter().map(|s| s[0]).sum::<f64>() / 1000.0;
    assert!((mean - report.worlds[1].mean[1][0]).abs() < 1e-9);
}

#[test]
fn milstein_has_lower_strong_error_than_euler_on_geometric_brownian_motion() {
    let (mu, sigma, x0) = (0.1, 0.8, 1.0);
    let system = SdeSystem {
        variables: vec!["x".into()],
        inputs: vec![],
        parameters: vec![named("mu", mu), named("sigma", sigma)],
        drift: vec![mul(vec![par(0), var(0)])],
        diffusion: vec![plain(mul(vec![par(1), var(0)]))],
        boundaries: vec![],
    };
    let compiled = system.compile().unwrap();
    assert!(compiled.certificate().diagonal_milstein_admissible);
    let steps = 50;
    let mut policy = SdeSimulationPolicy {
        start: 0.0,
        step: 0.02,
        steps,
        output_every: steps,
        scheme: SdeScheme::EulerMaruyama,
        paths: 400,
        seed: 3,
        weak_tolerance: 0.05,
        check_step: false,
        retain_final_samples: false,
    };
    let world = SdeWorld { id: "w".into(), ..SdeWorld::default() };
    let mut errors = Vec::new();
    for scheme in [SdeScheme::EulerMaruyama, SdeScheme::Milstein] {
        policy.scheme = scheme;
        let paths = sample_sde_paths(&compiled, None, &[x0], &policy, &world, &ctx()).unwrap();
        let mut squared = 0.0;
        for p in 0..policy.paths {
            // The coarse increment is the sum of the two half-step normals, scaled.
            let w: f64 = (0..steps)
                .map(|n| {
                    (policy.step / 2.0).sqrt()
                        * (counter_normal(policy.seed, p as u64, 2 * n as u64, 0)
                            + counter_normal(policy.seed, p as u64, 2 * n as u64 + 1, 0))
                })
                .sum();
            let exact = x0 * ((mu - 0.5 * sigma * sigma) * 1.0 + sigma * w).exp();
            let simulated = paths.states[p * 2 + 1];
            squared += (simulated - exact).powi(2);
        }
        errors.push((squared / policy.paths as f64).sqrt());
    }
    assert!(errors[1] < 0.4 * errors[0], "euler {} milstein {}", errors[0], errors[1]);
}

#[test]
fn work_and_memory_budgets_are_refused_before_simulating() {
    let compiled = cir_system().compile().unwrap();
    let mut policy = epidemic_policy();
    policy.steps = 1 << 19;
    policy.output_every = 1 << 19;
    policy.paths = 4000;
    assert!(matches!(
        simulate_sde(
            &compiled,
            None,
            &[10.0],
            &policy,
            &[],
            &[],
            &ctx().with_fit_work_limit(1 << 24)
        ),
        Err(SdeError::Resource(_))
    ));
}

fn small_policy() -> SdeSimulationPolicy {
    SdeSimulationPolicy {
        start: 0.0,
        step: 0.01,
        steps: 20,
        output_every: 5,
        scheme: SdeScheme::EulerMaruyama,
        paths: 64,
        seed: 3,
        weak_tolerance: 0.05,
        check_step: true,
        retain_final_samples: true,
    }
}

fn pooled(bytes: u64) -> ExecutionContext {
    ExecutionContext::for_tests(5)
        .with_admission(antecedent_core::execution::AdmissionPool::fixed(1, bytes))
}

/// The least pool, in bytes, under which `run` succeeds.
fn least_pool<T>(run: impl Fn(&ExecutionContext) -> Result<T, SdeError>) -> u64 {
    let (mut low, mut high) = (0_u64, 1_u64 << 40);
    while low + 1 < high {
        let middle = low + (high - low) / 2;
        if run(&pooled(middle)).is_ok() {
            high = middle;
        } else {
            low = middle;
        }
    }
    high
}

#[test]
fn simulation_results_keep_their_bytes_in_the_pool_until_the_last_holder_drops() {
    // Case: a report stays leased until its last clone drops.
    {
        let compiled = cir_system().compile().unwrap();
        let policy = small_policy();
        let run =
            |ctx: &ExecutionContext| simulate_sde(&compiled, None, &[10.0], &policy, &[], &[], ctx);
        let peak = least_pool(run);
        let measured = run(&pooled(peak)).unwrap();
        let retained = measured.retained_admitted_bytes();
        assert!(retained > 0 && retained < peak);
        drop(measured);

        let pool = pooled(peak + retained / 2);
        let held = run(&pool).expect("one run fits");
        assert_eq!(held.retained_admitted_bytes(), retained);
        assert!(run(&pool).is_err(), "the held report leaves no room for a second run");
        let copy = held.clone();
        drop(held);
        assert!(run(&pool).is_err(), "a clone still holds the lease");
        assert_eq!(copy, run(&ctx()).unwrap(), "retention does not take part in equality");
        drop(copy);
        run(&pool).expect("room returns with the last clone");
    }

    // Case: sampled paths stay leased until dropped.
    {
        let compiled = cir_system().compile().unwrap();
        let policy = SdeSimulationPolicy { check_step: false, ..small_policy() };
        let world = SdeWorld { id: "observational".into(), actions: vec![], inputs: vec![] };
        let run = |ctx: &ExecutionContext| {
            sample_sde_paths(&compiled, None, &[10.0], &policy, &world, ctx)
        };
        let peak = least_pool(run);
        let paths = run(&pooled(peak)).unwrap();
        let held = paths.retained_admitted_bytes();
        assert!(held >= (policy.paths * (policy.steps / policy.output_every + 1) * 8) as u64);
        drop(paths);
        let pool = pooled(peak + held / 2);
        let paths = run(&pool).expect("one run fits");
        assert!(run(&pool).is_err());
        drop(paths);
        run(&pool).expect("room returns when the paths drop");
    }
}

#[test]
fn world_plans_are_admitted_before_they_are_built() {
    const WIDE_KNOTS: usize = 4096;
    let compiled = cir_system().compile().unwrap();
    let mut wide = SdeWorld { id: "wide".into(), actions: vec![], inputs: vec![] };
    wide.actions = vec![SdeAction {
        variable: 0,
        times: (0..WIDE_KNOTS).map(|k| k as f64 * 0.01).collect(),
        values: vec![10.0; WIDE_KNOTS],
    }];
    let bytes = compiled.system().world_plan_bytes(&wide);
    assert!(bytes >= (WIDE_KNOTS * 16) as u64);
    let bare = SdeWorld { id: "bare".into(), actions: vec![], inputs: vec![] };
    assert!(compiled.system().world_plan_bytes(&bare) < bytes);

    let policy = SdeSimulationPolicy { check_step: false, steps: 40, ..small_policy() };
    let tight = pooled(bytes / 2);
    assert!(matches!(
        simulate_sde(&compiled, None, &[10.0], &policy, &[wide.clone()], &[], &tight),
        Err(SdeError::Resource(_))
    ));
    assert!(matches!(
        sample_sde_paths(&compiled, None, &[10.0], &policy, &wide, &tight),
        Err(SdeError::Resource(_))
    ));
}

#[test]
fn recertifying_at_other_parameters_is_admitted_and_cancellable() {
    let compiled = cir_system().compile().unwrap();
    let policy = small_policy();
    let theta = [1.5, 5.0, 0.5];
    let recertify = |ctx: &ExecutionContext| {
        simulate_sde(&compiled, Some(&theta), &[10.0], &policy, &[], &[], ctx)
    };
    assert!(matches!(recertify(&pooled(1)), Err(SdeError::Resource(_))));
    let cancelled = ctx();
    cancelled.cancellation.cancel();
    assert!(
        matches!(recertify(&cancelled), Err(SdeError::Resource(reason)) if reason == "cancelled")
    );
    recertify(&ctx()).expect("admitted and run");
}

#[test]
fn long_reductions_and_path_loops_observe_cancellation() {
    let cancelled = ctx();
    cancelled.cancellation.cancel();
    let values = || (0..10).map(f64::from);
    assert!(mean_and_se(values(), 10, &cancelled).is_err());
    assert!(sum_polled(values(), &cancelled).is_err());
    let live = ctx();
    let (mean, _, _) = mean_and_se(values(), 10, &live).unwrap();
    assert!((mean - 4.5).abs() < 1e-12);
    assert!((sum_polled(values(), &live).unwrap() - 45.0).abs() < 1e-12);

    let compiled = cir_system().compile().unwrap();
    let policy = SdeSimulationPolicy { paths: 1, steps: 8, output_every: 8, ..small_policy() };
    let plan = compiled
        .system()
        .plan_world(&SdeWorld { id: "w".into(), actions: vec![], inputs: vec![] }, 0.0, 0.01)
        .unwrap();
    let mut out = vec![0.0; 2];
    let theta = compiled.system().parameter_values();
    assert!(
        run_path(&compiled, &theta, &plan, &policy, &[10.0], 0, false, &mut out, &cancelled)
            .is_err()
    );
}
