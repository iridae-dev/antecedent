//! Facade truth for the complier-effect graphless rows: the published Wald ratio of
//! Bernoulli encouragement (two-sided and one-sided noncompliance) and its Bayesian-bootstrap
//! posterior, each reached through the public study facade and checked against the
//! independent truth its kernel check uses.
//!
//! * Wald ratio: the delta-method variance written from the sample moments of the two
//!   Horvitz-Thompson score columns, on the kernel checks' 400-row published-interval designs.
//! * Posterior: the exact Dirichlet-weighted score laws frozen in
//!   `antecedent-estimate/tests/oracle_data/score_posterior_reference.json`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(clippy::cast_precision_loss, reason = "row indices are small")]

use std::sync::Arc;

use antecedent::prelude::ExecutionContext;
use antecedent::support::UnitRef;
use antecedent::{BayesianConfig, InferenceMode, RandomizedEffectQuery, Study, StudyResult};
use antecedent_core::VariableId;
use antecedent_data::TabularData;
use serde_json::Value;

const Z975: f64 = 1.959_963_984_540_054;

fn units(n: usize) -> Vec<Arc<str>> {
    (0..n).map(|i| Arc::<str>::from(format!("unit-{i}"))).collect()
}

fn run(
    outcomes: &[f64],
    query: RandomizedEffectQuery,
    inference: Option<InferenceMode>,
) -> StudyResult {
    let data = TabularData::from_f64_columns([("outcome", outcomes)]).unwrap();
    let ctx = ExecutionContext::for_tests(0xC0FF_EE42);
    let study = match inference {
        Some(mode) => Study::tabular(data.clone()).query(query).inference(mode).build(),
        None => Study::tabular(data.clone()).query(query).build(),
    }
    .unwrap();
    study.prepare(&ctx).unwrap().estimate(&data, &ctx).unwrap()
}

fn spread(key: u64) -> f64 {
    let mut z = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// The Wald ratio and its delta-method variance from the Horvitz-Thompson score columns of
/// outcome and receipt at the common assignment probability `p`.
fn wald_truth(
    outcomes: &[f64],
    assignment: &[bool],
    received: &[bool],
    p: f64,
) -> (f64, f64, f64, f64) {
    let m = outcomes.len() as f64;
    let ys: Vec<f64> = (0..outcomes.len())
        .map(|i| if assignment[i] { outcomes[i] / p } else { -outcomes[i] / (1.0 - p) })
        .collect();
    let ds: Vec<f64> = (0..outcomes.len())
        .map(|i| {
            let r = f64::from(u8::from(received[i]));
            if assignment[i] { r / p } else { -r / (1.0 - p) }
        })
        .collect();
    let (itt, stage) = (ys.iter().sum::<f64>() / m, ds.iter().sum::<f64>() / m);
    let effect = itt / stage;
    let moment = |a: &[f64], b: &[f64]| {
        let (ma, mb) = (a.iter().sum::<f64>() / m, b.iter().sum::<f64>() / m);
        a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum::<f64>() / (m - 1.0)
    };
    let variance = (moment(&ys, &ys) - 2.0 * effect * moment(&ys, &ds)
        + effect * effect * moment(&ds, &ds))
        / (m * stage * stage);
    (effect, variance, itt, stage)
}

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!((got - want).abs() <= tol * (1.0 + want.abs()), "{what}: got {got}, want {want}");
}

/// Assert the published Wald ratio, its components, standard error and normal interval
/// against the score-moment delta method, and that the result names `design`'s row.
fn assert_published_wald(result: &StudyResult, truth: (f64, f64, f64, f64), design: &str) {
    let (effect, variance, itt, stage) = truth;
    let fit = result.randomized_effect().expect("a randomized payload");
    close(fit.effect, effect, 1e-11, "published wald");
    close(fit.intention_to_treat_effect.unwrap(), itt, 1e-11, "intention to treat");
    close(fit.first_stage_effect.unwrap(), stage, 1e-11, "first stage");
    let se = fit.standard_error.expect("a published standard error");
    close(se * se, variance, 1e-10, "published delta-method variance");
    let [lower, upper] = fit.interval_95.expect("400 rows, 200 per arm and a strong first stage");
    close(lower, effect - Z975 * variance.sqrt(), 1e-10, "wald interval lower");
    close(upper, effect + Z975 * variance.sqrt(), 1e-10, "wald interval upper");
    assert_eq!(
        result.unit().map(UnitRef::record_id),
        Some(format!("complier_effect:{design}:wald_ratio_influence:pointwise_95_normal_interval"))
    );
}

/// 400 rows at probability one half, 200 per arm, compliers in rows 0 and 1 mod 4, never-takers
/// in rows 2 mod 4 and always-takers (receiving in the control arm) in rows 3 mod 4.
#[test]
fn the_two_sided_complier_effect_publishes_the_score_delta_method_interval() {
    antecedent::evidence_unit!(
        "graphless",
        "complier_effect:bernoulli:wald_ratio_influence:pointwise_95_normal_interval"
    );
    let m = 400;
    let assignment: Vec<bool> = (0..m).map(|i| i % 10 < 5).collect();
    let received: Vec<bool> = (0..m)
        .map(|i| match i % 4 {
            0 | 1 => assignment[i],
            2 => false,
            _ => true,
        })
        .collect();
    let outcomes: Vec<f64> = (0..m)
        .map(|i| {
            1.0 + 0.6 * (spread(1_100 + i as u64) - 0.5) + 1.5 * f64::from(u8::from(received[i]))
        })
        .collect();
    let truth = wald_truth(&outcomes, &assignment, &received, 0.5);
    let query = RandomizedEffectQuery::bernoulli_itt(
        VariableId::from_raw(0),
        assignment,
        vec![0.5; m],
        units(m),
        units(m),
        ("control", "treated"),
    )
    .with_received_treatment(received);
    assert_published_wald(&run(&outcomes, query, None), truth, "bernoulli");
}

/// The same design with one-sided noncompliance (rows 3 mod 4 are compliers, so no
/// control-assigned row receives), published as the effect on the treated.
#[test]
fn the_one_sided_complier_effect_publishes_the_score_delta_method_interval() {
    antecedent::evidence_unit!(
        "graphless",
        "complier_effect:bernoulli_one_sided:wald_ratio_influence:pointwise_95_normal_interval"
    );
    let m = 400;
    let assignment: Vec<bool> = (0..m).map(|i| i % 10 < 5).collect();
    let received: Vec<bool> = (0..m)
        .map(|i| match i % 4 {
            0 | 1 | 3 => assignment[i],
            _ => false,
        })
        .collect();
    let outcomes: Vec<f64> = (0..m)
        .map(|i| 1.0 + 0.3 * (0.41 * i as f64).sin() + 1.5 * f64::from(u8::from(received[i])))
        .collect();
    let truth = wald_truth(&outcomes, &assignment, &received, 0.5);
    let query = RandomizedEffectQuery::bernoulli_itt(
        VariableId::from_raw(0),
        assignment,
        vec![0.5; m],
        units(m),
        units(m),
        ("control", "treated"),
    )
    .with_treatment_on_treated(received);
    assert_published_wald(&run(&outcomes, query, None), truth, "bernoulli_one_sided");
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
/// The facade's Bayesian-bootstrap complier posterior on the frozen ten-row cases (a known and
/// a row-varying assignment probability): the ratio and intention-to-treat draws follow the
/// exact Dirichlet-weighted distribution functions, the frozen 2.5% and 97.5% ratio points
/// hold their mass, and the first-stage and intention-to-treat draws average to their plug-in
/// score means (a flat Dirichlet weight has mean `1/n`), at the kernel check's tolerances.
/// Ten rows are below the row's 300, so the result names no unit; the route decides the row.
#[test]
fn the_complier_posterior_follows_the_exact_dirichlet_score_laws() {
    antecedent::evidence_unit!(
        "graphless",
        "complier_effect:bernoulli:bayesian_bootstrap_wald_ratio:pointwise_95_posterior_quantiles"
    );
    const DRAWS: usize = 200_000;
    let floats = |v: &Value| -> Vec<f64> {
        v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
    };
    let bools = |v: &Value| -> Vec<bool> {
        v.as_array().unwrap().iter().map(|x| x.as_bool().unwrap()).collect()
    };
    let within = |got: f64, want: f64, what: &str| {
        let se = (want * (1.0 - want) / DRAWS as f64).sqrt();
        assert!((got - want).abs() < 5.0 * se + 1e-9, "{what}: {got} vs {want}");
    };
    let empirical = |draws: &[f64], x: f64| {
        draws.iter().filter(|d| **d <= x).count() as f64 / draws.len() as f64
    };
    let cases: Vec<Value> = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/score_posterior_reference.json"
    ))
    .unwrap();
    for case in &cases {
        let name = case["name"].as_str().unwrap();
        let (outcomes, assigned, received) =
            (floats(&case["y"]), bools(&case["assigned"]), bools(&case["received"]));
        let n = outcomes.len();
        let query = RandomizedEffectQuery::bernoulli_itt(
            VariableId::from_raw(0),
            assigned,
            floats(&case["probabilities"]),
            units(n),
            units(n),
            ("control", "encouraged"),
        )
        .with_received_treatment(received);
        let config = BayesianConfig::conjugate().n_draws(DRAWS);
        let result = run(&outcomes, query, Some(InferenceMode::Bayesian(config)));
        let posterior = result.posterior.as_ref().expect("a posterior");
        // Columns: the complier effect, the intention-to-treat effect, the first stage.
        let ratio = posterior.draws.column(posterior.effect_column().unwrap()).unwrap();
        let itt = posterior.draws.column(1).unwrap();
        let first = posterior.draws.column(2).unwrap();
        for (r, f) in floats(&case["ratio_grid"]).into_iter().zip(floats(&case["ratio_cdf"])) {
            within(empirical(ratio, r), f, &format!("{name} ratio cdf at {r}"));
        }
        for (x, f) in floats(&case["itt_grid"]).into_iter().zip(floats(&case["itt_cdf"])) {
            within(empirical(itt, x), f, &format!("{name} itt cdf at {x}"));
        }
        within(empirical(ratio, case["ratio_q025"].as_f64().unwrap()), 0.025, name);
        within(empirical(ratio, case["ratio_q975"].as_f64().unwrap()), 0.975, name);
        for (draws, key) in [(itt, "itt_mean"), (first, "first_stage_mean")] {
            let count = draws.len() as f64;
            let mean = draws.iter().sum::<f64>() / count;
            let sd = (draws.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (count - 1.0)).sqrt();
            let want = case[key].as_f64().unwrap();
            assert!(
                (mean - want).abs() < 5.0 * sd / count.sqrt(),
                "{name} {key}: {mean} vs {want}"
            );
        }
        if let Some(unit) = result.unit() {
            assert_eq!(
                unit.record_id(),
                "complier_effect:bernoulli:bayesian_bootstrap_wald_ratio:\
                 pointwise_95_posterior_quantiles"
            );
        }
    }
}
