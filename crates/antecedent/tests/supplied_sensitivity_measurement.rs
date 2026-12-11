//! Five source-fixed closed forms of supplied-evidence sensitivity ranges.
//!
//! The robustness value of a supplied linear-adjustment summary is `(sqrt(f^4 + 4 f^2) - f^2) / 2`
//! with `f = t / sqrt(dof)`. A supplied mediation coordinate has no indirect effect at its own
//! correlation `rho_tilde`. A prior alternative shifted by 3 against baseline draws of variance
//! 2.5 is `3 / sqrt(2.5)` baseline standard deviations. Predictive replicates at -1, -0.5, 0.5
//! and 1 against an observed residual of 1 give the tail fraction 1 / 2. A weighted simple
//! regression has the slope, robust error and robustness value written out here.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::supplied_sensitivity_programs::{
    SuppliedMediation, SuppliedMediationOutcome, SuppliedMsmParameters, SuppliedOvb,
    SuppliedOvbOutcome, SuppliedPosteriorPredictive, SuppliedPriorSensitivity,
    compile_supplied_mediation_sensitivity, compile_supplied_msm_parameter_sensitivity,
    compile_supplied_omitted_variable_bias, compile_supplied_posterior_predictive_target,
    compile_supplied_prior_sensitivity_target,
};
use antecedent_core::ExecutionContext;
use antecedent_validate::MediationSensitivitySummary;
use antecedent_validate::target_native::{RefutationTarget, TargetFamily, TargetQuadrant};
use antecedent_validate::{LinearAdjustmentSummary, MediationComponent, MediationComponents};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(
    unit: &str,
    test: &'static str,
    product_name: &'static str,
    query: &str,
    inference: &str,
    values: &[f64],
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product_name);
    tally.bind_validation(
        &Construction {
            query: query.into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: inference.into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: values.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

fn target(family: TargetFamily, quadrant: TargetQuadrant, labels: &[&str]) -> RefutationTarget {
    RefutationTarget::new(family, quadrant, labels.iter().copied(), [7_u8; 32]).unwrap()
}

#[doc = "antecedent-measurement-group 2734 once"]
#[doc = "antecedent-measurement-assay capability:design_based.supplied_omitted_variable_bias sensitivity.supplied_omitted_variable_bias.values.1 cov.omitted_variable_bias.not_applicable.frequentist.none.l95.supplied_summary_matches_the_robustness_value.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn supplied_summary_matches_the_robustness_value() {
    let ctx = ExecutionContext::for_tests(0);
    let given = LinearAdjustmentSummary::new(0.097_315_82, 0.023_256_54, 783.0).unwrap();
    let SuppliedOvbOutcome::Scalar { range, .. } = compile_supplied_omitted_variable_bias(
        SuppliedOvb::Scalar {
            target: target(
                TargetFamily::ScalarAverageEffect,
                TargetQuadrant::STATIC_FREQUENTIST,
                &["effect"],
            ),
            summary: given,
            q: 1.0,
            alpha: 0.05,
            r2yz_extreme: 1.0,
            benchmarks: vec![],
            kd: 1.0,
            ky: None,
        },
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap() else {
        panic!("a scalar outcome");
    };
    let f = given.estimate / given.standard_error / given.dof.sqrt();
    let want = 0.5 * ((f.powi(4) + 4.0 * f * f).sqrt() - f * f);
    let got = [range.break_even.unwrap()];
    assert!(close(got[0], want), "{got:?} {want}");
    score(
        "design_based.supplied_omitted_variable_bias",
        "supplied_summary_matches_the_robustness_value",
        "sensitivity.supplied_omitted_variable_bias.values.1",
        "OmittedVariableBias",
        "Frequentist",
        &got,
    );
}

#[doc = "antecedent-measurement-group 2735 once"]
#[doc = "antecedent-measurement-assay capability:design_based.supplied_mediation_sensitivity sensitivity.supplied_mediation_sensitivity.values.1 cov.mediation_sensitivity.not_applicable.frequentist.none.l95.supplied_mediation_breaks_even_at_its_own_correlation.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn supplied_mediation_breaks_even_at_its_own_correlation() {
    let ctx = ExecutionContext::for_tests(0);
    // The indirect effect of a coordinate is zero at its own `rho_tilde`; the smaller in
    // magnitude of 0.1 and -0.2 is the break-even.
    let coordinate = |beta: f64, rho_tilde: f64, total: f64| {
        MediationComponents::new(
            MediationSensitivitySummary {
                beta_mediator: beta,
                sigma_total: 1.2,
                sigma_mediator: 0.9,
                rho_tilde,
            },
            total,
        )
        .unwrap()
    };
    let SuppliedMediationOutcome::Components { range, .. } =
        compile_supplied_mediation_sensitivity(
            SuppliedMediation::Components {
                target: target(
                    TargetFamily::Mediation,
                    TargetQuadrant::STATIC_FREQUENTIST,
                    &["near", "far"],
                ),
                coordinates: vec![coordinate(0.6, 0.1, 0.9), coordinate(0.4, -0.2, 0.7)],
                component: MediationComponent::Indirect,
            },
            &ctx,
        )
        .unwrap()
        .execute(&ctx)
        .unwrap()
    else {
        panic!("a components outcome");
    };
    let got = [range.break_even.unwrap()];
    assert!(close(got[0], 0.1), "{got:?}");
    score(
        "design_based.supplied_mediation_sensitivity",
        "supplied_mediation_breaks_even_at_its_own_correlation",
        "sensitivity.supplied_mediation_sensitivity.values.1",
        "MediationSensitivity",
        "Frequentist",
        &got,
    );
}

#[doc = "antecedent-measurement-group 2736 once"]
#[doc = "antecedent-measurement-assay capability:design_based.supplied_prior_sensitivity_target sensitivity.supplied_prior_sensitivity_target.values.1 cov.prior_sensitivity.not_applicable.bayesian.none.l95.supplied_prior_shift_is_the_standardised_mean_shift.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn supplied_prior_shift_is_the_standardised_mean_shift() {
    let ctx = ExecutionContext::for_tests(0);
    // Baseline draws 0..4 have mean 2 and sample variance 2.5; the largest alternative mean is
    // 5, a shift of 3 / sqrt(2.5) baseline standard deviations.
    let report = compile_supplied_prior_sensitivity_target(
        SuppliedPriorSensitivity::new(
            target(TargetFamily::WorldValued, TargetQuadrant::STATIC_BAYESIAN, &["a"]),
            vec![0.0, 1.0, 2.0, 3.0, 4.0],
            vec![
                ("near".into(), vec![1.0, 2.0, 3.0, 4.0, 5.0]),
                ("far".into(), vec![3.0, 4.0, 5.0, 6.0, 7.0]),
            ],
            2.0,
        ),
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let got = [report.statistic.value];
    assert!(close(got[0], 3.0 / 2.5_f64.sqrt()), "{got:?}");
    score(
        "design_based.supplied_prior_sensitivity_target",
        "supplied_prior_shift_is_the_standardised_mean_shift",
        "sensitivity.supplied_prior_sensitivity_target.values.1",
        "PriorSensitivity",
        "Bayesian",
        &got,
    );
}

#[doc = "antecedent-measurement-group 2737 once"]
#[doc = "antecedent-measurement-assay capability:design_based.supplied_posterior_predictive_target sensitivity.supplied_posterior_predictive_target.values.1 cov.posterior_predictive.not_applicable.bayesian.none.l95.supplied_predictive_tail_is_the_replicate_fraction.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn supplied_predictive_tail_is_the_replicate_fraction() {
    let ctx = ExecutionContext::for_tests(0);
    // Every draw is zero, so the residual variance is (1 + .25 + .25 + 1) / 3, the observed
    // discrepancy is 1 / variance = 1.2, and two of the four replicates are as far: 2 / 4.
    let report = compile_supplied_posterior_predictive_target(
        SuppliedPosteriorPredictive::new(
            target(TargetFamily::WorldValued, TargetQuadrant::STATIC_BAYESIAN, &["a"]),
            vec![1.0],
            vec![0.0; 4],
            vec![-1.0, -0.5, 0.5, 1.0],
            0.5,
        ),
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let got = [report.statistic.value, report.statistic.p_value.unwrap()];
    assert!(close(got[0], 1.2) && close(got[1], 0.5), "{got:?}");
    score(
        "design_based.supplied_posterior_predictive_target",
        "supplied_predictive_tail_is_the_replicate_fraction",
        "sensitivity.supplied_posterior_predictive_target.values.1",
        "PosteriorPredictive",
        "Bayesian",
        &got,
    );
}

#[doc = "antecedent-measurement-group 2738 once"]
#[doc = "antecedent-measurement-assay capability:design_based.supplied_msm_parameter_sensitivity sensitivity.supplied_msm_parameter_sensitivity.values.1 cov.msm_parameter_sensitivity.not_applicable.frequentist.none.l95.weighted_regression_matches_the_closed_form_slope_and_robustness_value.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn weighted_regression_matches_the_closed_form_slope_and_robustness_value() {
    let ctx = ExecutionContext::for_tests(0);
    let x: Vec<f64> = (0..12).map(|i| f64::from(i % 4)).collect();
    let y = vec![1.2, 1.9, 3.4, 3.8, 0.7, 2.6, 2.9, 4.4, 1.5, 2.2, 2.7, 4.9];
    let w: Vec<f64> = (0..12).map(|i| 0.5 + 0.5 * f64::from(i % 4)).collect();
    let n = 12.0;
    let total: f64 = w.iter().sum();
    let xbar = w.iter().zip(&x).map(|(w, x)| w * x).sum::<f64>() / total;
    let ybar = w.iter().zip(&y).map(|(w, y)| w * y).sum::<f64>() / total;
    let sxx: f64 = w.iter().zip(&x).map(|(w, x)| w * (x - xbar).powi(2)).sum();
    let sxy: f64 = (0..12).map(|i| w[i] * (x[i] - xbar) * (y[i] - ybar)).sum();
    let slope = sxy / sxx;
    let intercept = ybar - slope * xbar;
    let meat: f64 =
        (0..12).map(|i| (w[i] * (y[i] - intercept - slope * x[i]) * (x[i] - xbar)).powi(2)).sum();
    let standard_error = (meat / (sxx * sxx) * n / (n - 2.0)).sqrt();
    let dof = total * total / w.iter().map(|w| w * w).sum::<f64>() - 2.0;
    let f = (slope / standard_error / dof.sqrt()).abs();
    let robustness = ((f.powi(4) + 4.0 * f * f).sqrt() - f * f) / 2.0;
    let outcome = compile_supplied_msm_parameter_sensitivity(
        SuppliedMsmParameters::new(
            target(
                TargetFamily::ScalarAverageEffect,
                TargetQuadrant::STATIC_FREQUENTIST,
                &["effect"],
            ),
            y,
            vec![x],
            w,
            1.0,
            0.05,
            1.0,
        ),
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let summary = &outcome.summaries[0];
    let got = [summary.estimate, summary.standard_error, outcome.range.break_even.unwrap()];
    let want = [slope, standard_error, robustness];
    assert!(got.iter().zip(want).all(|(a, b)| close(*a, b)), "{got:?} {want:?}");
    score(
        "design_based.supplied_msm_parameter_sensitivity",
        "weighted_regression_matches_the_closed_form_slope_and_robustness_value",
        "sensitivity.supplied_msm_parameter_sensitivity.values.1",
        "MsmParameterSensitivity",
        "Frequentist",
        &got,
    );
}
