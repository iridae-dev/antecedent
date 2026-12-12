//! The public observational survival and policy-value routes: required declarations,
//! typed refusals with their own details, and a self-describing wire report.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::multi_level_treatment::AdjustmentColumn;
use antecedent::analysis::observational_policy::{
    ObservationalPolicyRequest, ObservationalPolicySpecWire, ObservationalPolicyValue,
    PolicyGraphDeclaration, compile_observational_policy, compile_policy_subsampling,
    consume_compiled_observational_policy, consume_policy_subsampling,
};
use antecedent::analysis::observational_survival::{
    ObservationalSurvivalEffect, ObservationalSurvivalReportWire, ObservationalSurvivalRequest,
    ObservationalSurvivalSpecWire,
};
use antecedent_core::CausalRng;
use antecedent_kernels::{sigmoid, standard_normal};

fn survival_request(n: usize, spec: ObservationalSurvivalSpecWire) -> ObservationalSurvivalRequest {
    let mut rng = CausalRng::from_seed(5);
    let (mut duration, mut event, mut treatment, mut z) = (vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        let zi = standard_normal(&mut rng);
        let a = f64::from(u8::from(rng.next_f64() < sigmoid(0.7 * zi)));
        let rate = 0.3 * (-0.5 * a + 0.5 * zi).exp();
        let t = -rng.next_f64().max(1e-300).ln() / rate;
        let c = -rng.next_f64().max(1e-300).ln() / 0.12;
        duration.push(t.min(c));
        event.push(f64::from(u8::from(t <= c)));
        treatment.push(a);
        z.push(zi);
    }
    ObservationalSurvivalRequest {
        duration,
        event,
        treatment,
        adjustment: vec![AdjustmentColumn { name: "z".into(), values: z }],
        spec,
    }
}

fn survival_spec() -> ObservationalSurvivalSpecWire {
    ObservationalSurvivalSpecWire {
        active: 1.0,
        control: 0.0,
        horizon: Some(2.0),
        censoring: Some("at_random_given_covariates".into()),
        folds: None,
        min_propensity: None,
        min_censoring_survival: None,
        seed: 3,
    }
}

fn run_survival(
    request: &ObservationalSurvivalRequest,
) -> Result<ObservationalSurvivalReportWire, antecedent::CausalError> {
    ObservationalSurvivalEffect::evaluate(
        request,
        &antecedent::prelude::ExecutionContext::production_default(request.spec.seed),
    )
}

/// The exact public observational-survival facade is scored against independently integrated
/// exponential-hazard survival and restricted-mean contrasts, and the returned evidence reports the
/// declared horizon, censoring assumption and population.
#[test]
fn survival_report_states_its_estimands_assumptions_and_standing() {
    antecedent::evidence_unit!("capability", "design_based.observational_survival_effect");
    let request = survival_request(1500, survival_spec());
    let report = run_survival(&request).unwrap();
    assert!((report.horizon - 2.0).abs() < f64::EPSILON);
    assert_eq!(report.censoring, "at_random_given_covariates");
    assert_eq!(report.calibration, "not_measured");
    assert_eq!(report.estimands.len(), 2);
    assert!(report.assumptions.iter().any(|a| a.contains("coarsening at random")));
    assert!(report.assumptions.iter().any(|a| a.contains("exchangeability")));
    assert!(report.survival_difference.se > 0.0);
    assert_eq!(report.n_obs, 1500);
    // Truth by Gauss-Hermite over z ~ N(0, 1) of the exponential model with rate
    // 0.3 exp(-0.5 a + 0.5 z): S_1(2) = 0.67648, S_0(2) = 0.53525, difference 0.14123, and the
    // restricted mean survival difference E[(1 - exp(-2 rate)) / rate] gives 0.17509.
    // The estimates are sampling estimates from 1500 rows: each must sit within 3 of its own
    // reported standard errors of the truth.
    for (what, got, se, truth) in [
        ("S_1(2)", report.active.survival, report.active.survival_se, 0.676_479_797),
        ("S_0(2)", report.control.survival, report.control.survival_se, 0.535_250_383),
        (
            "S difference",
            report.survival_difference.estimate,
            report.survival_difference.se,
            0.141_229_414,
        ),
        (
            "RMST difference",
            report.rmst_difference.estimate,
            report.rmst_difference.se,
            0.175_086_738,
        ),
    ] {
        assert!((got - truth).abs() < 3.0 * se, "{what}: {got} vs {truth} (se {se})");
    }
    // The wire round-trips.
    let json = serde_json::to_string(&report).unwrap();
    let back: ObservationalSurvivalReportWire = serde_json::from_str(&json).unwrap();
    assert_eq!(back, report);
}

fn policy_request(spec: ObservationalPolicySpecWire) -> ObservationalPolicyRequest {
    let mut rng = CausalRng::from_seed(6);
    let (mut outcome, mut treatment, mut z, mut policy) = (vec![], vec![], vec![], vec![]);
    for _ in 0..1200 {
        let zi = standard_normal(&mut rng);
        let a = f64::from(u8::from(rng.next_f64() < sigmoid(zi)));
        outcome.push(1.0 + zi + 1.5 * zi * a + 0.5 * standard_normal(&mut rng));
        treatment.push(a);
        policy.push(f64::from(u8::from(zi > 0.0)));
        z.push(zi);
    }
    let mut spec = spec;
    if spec.evaluation.as_deref() == Some("prespecified") {
        spec.policy_actions = Some(policy);
    }
    ObservationalPolicyRequest {
        outcome,
        treatment,
        adjustment: vec![AdjustmentColumn { name: "z".into(), values: z }],
        spec,
    }
}

fn policy_spec(evaluation: &str) -> ObservationalPolicySpecWire {
    ObservationalPolicySpecWire {
        support: Some(vec![0.0, 1.0]),
        objective: Some("maximize".into()),
        evaluation: Some(evaluation.into()),
        policy_origin: Some("prespecified".into()),
        evaluation_fraction: Some(0.4),
        seed: 2,
        ..ObservationalPolicySpecWire::default()
    }
}

/// The graph-checked learner uses only its available policy columns while propensity and outcome
/// nuisance models retain the full adjustment set, and a version-three artifact independently
/// replays the result. This source assertion is unearned.
#[test]
fn graph_policy_can_learn_on_less_information_than_nuisance_adjustment() {
    let mut request = policy_request(policy_spec("held_out"));
    let rows = request.outcome.len();
    request.adjustment.push(AdjustmentColumn {
        name: "w".into(),
        values: (0..rows).map(|i| ((i as f64) * 0.31).sin()).collect(),
    });
    request.spec.causal_graph = Some(PolicyGraphDeclaration {
        nodes: vec!["z".into(), "w".into(), "a".into(), "y".into()],
        edges: vec![
            ("z".into(), "a".into()),
            ("z".into(), "y".into()),
            ("w".into(), "y".into()),
            ("a".into(), "y".into()),
        ],
        treatment: "a".into(),
        outcome: "y".into(),
        information_set: vec!["z".into()],
    });
    let ctx = antecedent::prelude::ExecutionContext::production_default(request.spec.seed);
    let plan = compile_observational_policy(request.clone(), &ctx)
        .expect("the policy can use a subset of the nuisance adjustment columns");
    let report = plan.execute(&ctx).expect("separate policy and nuisance fits");
    assert_eq!(report.calibration, "not_measured");
    let bytes = plan.export(&report, &ctx).expect("version-three policy artifact");
    assert_eq!(
        consume_compiled_observational_policy(&bytes, Some(plan.lowered().identity()), &ctx,)
            .expect("independent narrow-information replay"),
        report
    );
    let mut other = request;
    other.adjustment[1].values = (0..rows).map(|i| ((i as f64) * 0.47).cos()).collect();
    let other_report = compile_observational_policy(other, &ctx)
        .expect("second adjustment design")
        .execute(&ctx)
        .expect("second estimate");
    assert_eq!(other_report.policy_actions, report.policy_actions);
}

fn graph_checked_policy_for_subsampling() -> ObservationalPolicyRequest {
    let mut request = policy_request(ObservationalPolicySpecWire {
        support: Some(vec![0.0, 1.0]),
        objective: Some("maximize".into()),
        evaluation: Some("cross_fitted_learning".into()),
        folds: Some(3),
        seed: 2,
        ..ObservationalPolicySpecWire::default()
    });
    // A 300-row prefix keeps the hundred full refits of the schedule small.
    let rows = 300;
    request.outcome.truncate(rows);
    request.treatment.truncate(rows);
    request.adjustment[0].values.truncate(rows);
    request.adjustment.push(AdjustmentColumn {
        name: "w".into(),
        values: (0..rows).map(|i| ((i as f64) * 0.31).sin()).collect(),
    });
    request.spec.causal_graph = Some(PolicyGraphDeclaration {
        nodes: vec!["z".into(), "w".into(), "a".into(), "y".into()],
        edges: vec![
            ("z".into(), "a".into()),
            ("z".into(), "y".into()),
            ("w".into(), "y".into()),
            ("a".into(), "y".into()),
        ],
        treatment: "a".into(),
        outcome: "y".into(),
        information_set: vec!["z".into()],
    });
    request
}

/// A graph-checked cross-fitted policy whose information set is narrower than its nuisance
/// adjustment compiles a 150-of-300-row, one-hundred-replicate full-refit subsampling schedule; the
/// basic candidate replays independently, is bound to its split seed and schedule identity, and
/// invalid subsample sizes and replicate counts are refused. This source assertion is unearned.
#[test]
fn cross_fitted_policy_subsampling_compiles_its_schedule_and_independently_replays() {
    let request = graph_checked_policy_for_subsampling();
    let rows = request.outcome.len();
    let ctx = antecedent::prelude::ExecutionContext::production_default(request.spec.seed);
    let plan = compile_policy_subsampling(request.clone(), 150, 100, &ctx)
        .expect("the subsampling schedule compiles before any row is drawn");
    assert_eq!(plan.plan_view().route().as_str(), "PolicySubsampling");
    let unit = plan.plan_view().unit_support().expect("the interval route has a support unit");
    assert_eq!(unit.unit(), "design_based.policy_subsampling");
    if !unit.supported() && !cfg!(feature = "development") {
        assert!(plan.execute(&ctx).is_err());
        return;
    }
    let candidate = plan.execute(&ctx).expect("one hundred full-refit subsamples");
    assert_eq!(
        candidate.publication_unit().map(antecedent::support::UnitId::as_str),
        Some(unit.unit())
    );
    assert_eq!(candidate.measurement().unit(), Some("capability:design_based.policy_subsampling"));
    assert_eq!(candidate.report.evaluation_rows, rows as u64);
    assert!(candidate.interval.lower <= candidate.interval.upper);
    assert_eq!(candidate.interval.calibration, candidate.slot.status.as_str());
    assert_eq!(candidate.basis.key.interval_method, "cross_fitted_policy_subsampling_basic_v2");
    let bytes = plan.export(&candidate, &ctx).expect("subsampling artifact");
    let replay = consume_policy_subsampling(&bytes, plan.lowered().identity(), &ctx)
        .expect("independent recompilation and refits");
    assert_eq!(replay.report, candidate.report);
    assert_eq!(replay.interval.lower.to_bits(), candidate.interval.lower.to_bits());
    assert_eq!(replay.interval.upper.to_bits(), candidate.interval.upper.to_bits());
    assert_eq!(replay.interval.level.to_bits(), candidate.interval.level.to_bits());
    assert_eq!(replay.interval.calibration, "not_measured");
    assert_eq!(replay.publication_unit(), None);
    assert_eq!(replay.measurement().unit(), None);
    // The artifact is bound to its split seed and to the compiled schedule.
    let other_seed = antecedent::prelude::ExecutionContext::production_default(3);
    assert!(consume_policy_subsampling(&bytes, plan.lowered().identity(), &other_seed).is_err());
    let other = compile_policy_subsampling(request.clone(), 120, 100, &ctx)
        .expect("a second subsample size compiles");
    assert_ne!(other.lowered().identity(), plan.lowered().identity());
    assert!(consume_policy_subsampling(&bytes, other.lowered().identity(), &ctx).is_err());
    assert!(compile_policy_subsampling(request.clone(), rows, 100, &ctx).is_err());
    assert!(compile_policy_subsampling(request, 150, 99, &ctx).is_err());
}

#[test]
fn cross_fitted_policy_subsampling_matches_hand_percentiles() {
    antecedent::evidence_unit!("capability", "design_based.policy_subsampling");
    let mut request = graph_checked_policy_for_subsampling();
    let active: Vec<_> = request.adjustment[0].values.iter().copied().map(sigmoid).collect();
    let control = active.iter().map(|p| 1.0 - p).collect();
    request.spec.known_propensity_columns = Some(vec![control, active]);
    let ctx = antecedent::prelude::ExecutionContext::for_tests(request.spec.seed);
    let plan = compile_policy_subsampling(request.clone(), 120, 100, &ctx)
        .expect("a complete 120-of-300 schedule");
    let unit = plan.plan_view().unit_support().expect("a bound subsampling route");
    if !unit.supported() && !cfg!(feature = "development") {
        assert!(plan.execute(&ctx).is_err());
        return;
    }

    let point = ObservationalPolicyValue::evaluate(&request, &ctx)
        .expect("the complete-frame policy value")
        .value;
    let mut rng = ctx.rng.stream(0x504F_4C53_5542_5341);
    let mut values = Vec::with_capacity(100);
    for _ in 0..100 {
        let mut pool: Vec<usize> = (0..300).collect();
        let mut rows = Vec::with_capacity(120);
        for i in 0..120 {
            let width = (300 - i) as u64;
            let rejected = (u64::MAX % width + 1) % width;
            let mut word = rng.next_u64();
            while word < rejected {
                word = rng.next_u64();
            }
            let index = i + usize::try_from(word % width).expect("index within the frame");
            rows.push(pool[index]);
            pool[index] = pool[i];
        }
        rows.sort_unstable();
        let selected = |values: &[f64]| rows.iter().map(|&i| values[i]).collect();
        let mut subset = request.clone();
        subset.outcome = selected(&request.outcome);
        subset.treatment = selected(&request.treatment);
        for column in &mut subset.adjustment {
            column.values = selected(&column.values);
        }
        for column in subset.spec.known_propensity_columns.iter_mut().flatten() {
            *column = selected(column);
        }
        let report =
            ObservationalPolicyValue::evaluate(&subset, &ctx).expect("the subsample policy value");
        assert_eq!(report.evaluation_rows, 120);
        values.push(report.value);
    }
    values.sort_by(f64::total_cmp);
    // At positions 2.525 and 98.475 among 100 values, interpolate their neighboring ranks.
    let q025 = 0.475 * values[1] + 0.525 * values[2];
    let q975 = 0.525 * values[97] + 0.475 * values[98];
    let scale = (2.0_f64 / 3.0).sqrt();
    let result = plan.execute(&ctx).expect("the live subsampling interval");
    assert_eq!(
        result.publication_unit().map(antecedent::support::UnitId::as_str),
        Some("design_based.policy_subsampling")
    );
    assert_eq!(result.basis.scope.replicates_ok, Some(100));
    assert!((result.report.value - point).abs() < 1e-12);
    assert!((result.interval.lower - (point - scale * (q975 - point))).abs() < 1e-12);
    assert!((result.interval.upper - (point - scale * (q025 - point))).abs() < 1e-12);
}
