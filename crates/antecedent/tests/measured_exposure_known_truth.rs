//! A measured exposure declared on the study's treatment recovers the planted effect.
//!
//! Each test plants a causal effect of an exposure that is then recorded with error (shared and
//! outcome-specific misclassification, per-unit probabilities, covariate-dependent detection,
//! repeat codings), declares the measurement, and reads the effect through the facade:
//! `StudyBuilder::measured_exposure` imputes the exposure draws, the ordinary frequentist
//! average-effect study runs on every completed table and the effects are pooled by Rubin's
//! rules. The planted effect must lie within four pooled standard errors and inside the pooled
//! interval; where the recorded column exists, taking it at face value must miss the planted
//! effect. The pooled values are also checked against Rubin's rules written out here.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    reason = "integration test with planted truths and a hand-written reference"
)]

mod common;

use antecedent::analysis::kernel_programs::measured_exposure_effect::ImputationColumns;
use antecedent::measured_exposure::PreparedMeasuredExposure;
use antecedent::{Study, StudyBuilder};
use antecedent_core::ExecutionContext;
use antecedent_estimate::measurement::ExposureMeasurement;
use common::measured_exposure_dgp::{Planted, Scenario, analyse, plant, request};

const DRAWS: usize = 16;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(0x4D45_0001)
}

/// Run `body` on a thread with the stack a prepared study result needs in a debug build.
fn on_large_stack(body: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(16 * 1024 * 1024)
        .spawn(body)
        .unwrap()
        .join()
        .unwrap();
}

fn prepared(planted: &Planted, seed: u64) -> PreparedMeasuredExposure {
    StudyBuilder::measured_exposure(
        &planted.declaration,
        planted.columns.clone(),
        request(DRAWS, seed),
        &ctx(),
    )
    .unwrap()
}

/// Rubin's rules, written out.
fn rubin(points: &[f64], variances: &[f64]) -> (f64, f64, f64, f64) {
    let m = points.len() as f64;
    let mean = points.iter().sum::<f64>() / m;
    let within = variances.iter().sum::<f64>() / m;
    let between = points.iter().map(|q| (q - mean).powi(2)).sum::<f64>() / (m - 1.0);
    (mean, within, between, within + (1.0 + 1.0 / m) * between)
}

fn recovers(scenario: Scenario, n: usize, seed: u64, naive_gap: Option<f64>) {
    let planted = plant(scenario, n, seed);
    let study = prepared(&planted, seed ^ 0xA5);
    let estimate = study.estimate(|table| analyse(&planted, table, &ctx())).unwrap();
    #[cfg(feature = "evidence-trace")]
    if let Some(path) = std::env::var_os("ANTECEDENT_EVIDENCE_TRACE") {
        let origin = std::thread::current();
        let name = origin.name().unwrap();
        let trace = std::fs::read_to_string(path).unwrap();
        assert!(trace.lines().any(|line| {
            let fields: Vec<_> = line.split('\t').take(6).collect();
            matches!(fields.as_slice(), ["route", _, test, "MeasuredExposurePooling", "capability",
                "propagation_chain.measured_exposure_pooling"] if *test == name)
        }));
    }
    let effect = &estimate.effect;
    let se = effect.standard_error();
    assert!(
        (effect.pooled.point - planted.truth).abs() < 4.0 * se + 0.03,
        "{scenario:?}: pooled {} against planted {} (se {se})",
        effect.pooled.point,
        planted.truth
    );
    let (lower, upper) = effect.interval(0.95);
    assert!(lower <= planted.truth && planted.truth <= upper, "{scenario:?}: [{lower}, {upper}]");
    // The pooling is Rubin's rules over the per-draw effects the study reported.
    let (mean, within, between, total) = rubin(&effect.points, &effect.variances);
    assert!((effect.pooled.point - mean).abs() < 1e-12);
    assert!((effect.pooled.within - within).abs() < 1e-12);
    assert!((effect.pooled.between - between).abs() < 1e-12);
    assert!((effect.pooled.total - total).abs() < 1e-12);
    match (naive_gap, effect.naive) {
        (Some(gap), Some(naive)) => assert!(
            (naive - planted.truth).abs() > gap,
            "{scenario:?}: the recorded column gives {naive}, near the planted {}",
            planted.truth
        ),
        (None, None) => {}
        (gap, naive) => panic!("{scenario:?}: naive {naive:?} against expected gap {gap:?}"),
    }
}

#[test]
fn shared_misclassification_recovers_the_planted_effect() {
    antecedent::evidence_unit!("capability", "design_based.measured_exposure_effect");
    // `recovers` asserts the pooled effect is Rubin's rules over the per-draw effects.
    antecedent::evidence_unit!("capability", "propagation_chain.measured_exposure_pooling");
    on_large_stack(|| recovers(Scenario::Shared, 3000, 11, Some(0.3)));
}

#[test]
fn outcome_differential_misclassification_recovers_the_planted_risk_difference() {
    antecedent::evidence_unit!("capability", "design_based.exposure_misclassification_draws");
    on_large_stack(|| {
        let planted = plant(Scenario::Differential, 6000, 21);
        let study = prepared(&planted, 77);
        let estimate = study.estimate(|table| analyse(&planted, table, &ctx())).unwrap();
        let effect = &estimate.effect;
        assert!(
            (effect.pooled.point - planted.truth).abs() < 4.0 * effect.standard_error() + 0.03,
            "pooled {} against planted {}",
            effect.pooled.point,
            planted.truth
        );
        let (lower, upper) = effect.interval(0.95);
        assert!(lower <= planted.truth && planted.truth <= upper);
    });
}

#[test]
fn per_unit_exposure_probabilities_recover_the_planted_effect() {
    antecedent::evidence_unit!("capability", "design_based.soft_exposure_draws");
    on_large_stack(|| recovers(Scenario::Soft, 3000, 41, None));
}

#[test]
fn covariate_dependent_detection_recovers_the_planted_effect() {
    antecedent::evidence_unit!("capability", "design_based.detection_dependent_prevalence_draws");
    on_large_stack(|| recovers(Scenario::Detected, 3000, 51, Some(0.3)));
}

#[test]
fn repeat_codings_recover_the_planted_effect_of_the_latent_facet() {
    antecedent::evidence_unit!("capability", "design_based.repeat_coded_exposure_draws");
    on_large_stack(|| recovers(Scenario::Repeat, 3000, 61, None));
}

/// The compiled exposure imputation on a planted fixture whose exposure the data determine: 38
/// units declare their planted exposure with probability 0 or 1, two declare 0.5 and sit exactly on
/// the planted outcome mean of their level (outcome 1 + 2 x + 0.5 z, every other unit off it by at
/// most 0.05). Every unit's posterior probability is its planted exposure to 1e-12 and every one of
/// the eight draws reproduces the planted exposure column exactly. The truth is the planted column:
/// the wrong level carries a declared prior of 1e-9 (or 1/2 for the two undeclared units) times an
/// outcome density ratio below exp(-20) at the fitted residual variance (about 1e-3), so its
/// posterior mass is below 1e-17.
#[test]
fn compiled_imputation_returns_the_planted_exposure_when_the_data_determine_it() {
    let n = 40_u32;
    let exposure: Vec<f64> = (0..n).map(|i| f64::from(i % 2)).collect();
    let covariate: Vec<f64> = (0..n).map(|i| 2.0 * (0.37 * f64::from(i)).sin()).collect();
    let undeclared = |i: u32| i >= 38;
    let outcome: Vec<f64> = (0..n)
        .map(|i| {
            let k = i as usize;
            let noise =
                if undeclared(i) { 0.0 } else { 0.05 * (f64::from((i * 7) % 11) - 5.0) / 5.0 };
            1.0 + 2.0 * exposure[k] + 0.5 * covariate[k] + noise
        })
        .collect();
    let probability: Vec<f64> =
        (0..n).map(|i| if undeclared(i) { 0.5 } else { exposure[i as usize] }).collect();
    let ctx = ctx();
    let compiled = Study::compile_exposure_imputation(
        ExposureMeasurement::Soft { probability },
        ImputationColumns { outcome, covariates: covariate, covariate_count: 1 },
        8,
        11,
        &ctx,
    )
    .unwrap();
    let draws = compiled.impute(&ctx).unwrap();
    antecedent::evidence_unit!("capability", "propagation_chain.measured_exposure_imputation");
    assert_eq!((draws.levels, draws.rows, draws.draw_count), (2, 40, 8));
    for (i, (p, x)) in draws.probability.iter().zip(&exposure).enumerate() {
        assert!((p - x).abs() < 1e-12, "unit {i}: posterior {p} against planted {x}");
    }
    for k in 0..draws.draw_count {
        assert_eq!(draws.column(k), exposure.as_slice(), "draw {k}");
    }
}
