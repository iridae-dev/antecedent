//! Retained fuzzy RD and regression-kink route evidence.
#![allow(
    clippy::collapsible_else_if,
    clippy::if_not_else,
    reason = "fixture branching mirrors the design layout"
)]

use antecedent::prelude::ExecutionContext;
use antecedent::{LocalPolynomialRatioQuery, Study};
use antecedent_core::{IntervalMethod, VariableId};
use antecedent_data::{TableView, TabularData};
use antecedent_estimate::local_polynomial_ratio::fit_local_polynomial_ratio;

#[path = "common/retained_graphless.rs"]
mod retained_graphless;

fn fixture(kink: bool) -> (TabularData, LocalPolynomialRatioQuery) {
    let mut x = Vec::new();
    let mut treatment = Vec::new();
    let mut outcome = Vec::new();
    for step in 1..80 {
        for sign in [-1.0, 1.0] {
            let score = sign * f64::from(step) / 80.0;
            for replicate in 0..4 {
                let dose = if kink {
                    1.0 + 0.2 * score + 0.8 * score.max(0.0)
                } else if sign < 0.0 {
                    if replicate == 0 { 1.0 } else { 0.0 }
                } else {
                    if replicate != 3 { 1.0 } else { 0.0 }
                };
                x.push(score);
                treatment.push(dose);
                outcome.push(
                    1.0 + 2.0 * score
                        + 0.5 * score * score
                        + 3.0 * dose
                        + if kink { 0.0 } else { [-0.02, -0.01, 0.01, 0.02][replicate] },
                );
            }
        }
    }
    let data = TabularData::from_f64_columns([
        ("x", x.as_slice()),
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
    ])
    .unwrap();
    let query = LocalPolynomialRatioQuery {
        outcome: VariableId::from_raw(2),
        treatment: VariableId::from_raw(1),
        running: VariableId::from_raw(0),
        cutoff: 0.0,
        bandwidth: 1.0,
        kink,
        options: None,
    };
    (data, query)
}

#[test]
fn retained_fuzzy_rd_recovers_truth_and_round_trips_calibrated_interval() {
    let (data, query) = fixture(false);
    let ctx = ExecutionContext::for_tests(41);
    let prepared =
        Study::tabular(data.clone()).query(query.clone()).build().unwrap().prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    retained_graphless::assert_retained_graphless_program(
        "retained_fuzzy_rd_recovers_truth_and_rou",
        &prepared,
        &result,
        &ctx,
    );
    assert_eq!(
        prepared.estimate(&data, &ctx).unwrap().local_polynomial_ratio(),
        result.local_polynomial_ratio()
    );
    let fit = result.local_polynomial_ratio().unwrap();
    assert!((fit.effect - 3.0).abs() < 1e-8);
    assert_eq!((fit.n_left, fit.n_right), (316, 316));
    let direct = fit_local_polynomial_ratio(
        match data.column(query.running).unwrap() {
            antecedent_data::ColumnView::Float64(c) => &c.values,
            _ => unreachable!(),
        },
        match data.column(query.outcome).unwrap() {
            antecedent_data::ColumnView::Float64(c) => &c.values,
            _ => unreachable!(),
        },
        match data.column(query.treatment).unwrap() {
            antecedent_data::ColumnView::Float64(c) => &c.values,
            _ => unreachable!(),
        },
        query.cutoff,
        query.bandwidth,
        query.kink,
    )
    .unwrap();
    antecedent_test_support::assert_bits_eq(fit.standard_error, direct.standard_error);
    antecedent_test_support::assert_bits_eq(
        fit.reduced_form_standard_error,
        direct.reduced_form_standard_error,
    );
    antecedent_test_support::assert_bits_eq(
        fit.first_stage_standard_error,
        direct.first_stage_standard_error,
    );
    antecedent_test_support::assert_bits_eq(fit.cutoff, query.cutoff);
    antecedent_test_support::assert_bits_eq(fit.bandwidth, query.bandwidth);
    assert_eq!(fit.kink, query.kink);
    assert_eq!(fit.uncertainty.as_ref(), "rbc_hc0_delta_normal_fixed_bandwidth");
    assert_eq!(result.interval().as_ref().unwrap().method, IntervalMethod::AnalyticSe);
    antecedent_test_support::assert_bits_eq(
        result.estimate().as_effect().unwrap().se_analytic(),
        fit.standard_error,
    );
    assert!(
        result.identification.required_assumptions.entries.iter().any(|record| format!(
            "{:?}",
            record.assumption
        )
        .contains("local_continuity"))
    );
    let bytes = prepared.encode_contracted_result(&result, "fuzzy-rd", &ctx).unwrap();
    let (_, header, body) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    antecedent_test_support::assert_bits_eq(
        body.local_polynomial_ratio.as_ref().unwrap().effect,
        fit.effect,
    );
    antecedent_test_support::assert_bits_eq(
        body.local_polynomial_ratio.as_ref().unwrap().first_stage_standard_error,
        direct.first_stage_standard_error,
    );
    assert_eq!(body.standard_error.map(f64::to_bits), Some(fit.standard_error.to_bits()));
    assert!(body.local_polynomial_ratio.as_ref().unwrap().ci_lower.unwrap() < fit.effect);
    assert!(body.local_polynomial_ratio.as_ref().unwrap().ci_upper.unwrap() > fit.effect);
    assert_eq!(
        body.local_polynomial_ratio.as_ref().unwrap().graphless_support_status.as_deref(),
        Some("supported")
    );
    let mut fabricated = body.clone();
    fabricated.local_polynomial_ratio.as_mut().unwrap().ci_lower = Some(2.0);
    let refused = antecedent_io::encode_analysis_result_artifact(
        &fabricated,
        header.variable_names.clone(),
        "fabricated",
    )
    .unwrap_err();
    assert!(matches!(refused, antecedent_io::IoError::Convert(_)), "{refused}");
    assert_eq!(
        refused.reason_detail(),
        Some(antecedent_core::reason_details::analysis_result::LOCAL_RATIO_SUPPORT_INVALID),
        "{refused}"
    );
    let mut mismatched = body.clone();
    mismatched.local_polynomial_ratio.as_mut().unwrap().bandwidth = 0.5;
    let refused = antecedent_io::encode_analysis_result_artifact(
        &mismatched,
        header.variable_names.clone(),
        "mismatched",
    )
    .unwrap_err();
    assert!(matches!(refused, antecedent_io::IoError::Convert(_)), "{refused}");
    assert_eq!(
        refused.reason_detail(),
        Some(antecedent_core::reason_details::analysis_result::LOCAL_RATIO_SUPPORT_INVALID),
        "{refused}"
    );
    let mut forged_support = body.clone();
    forged_support.local_polynomial_ratio.as_mut().unwrap().graphless_support_status =
        Some("not_supported".into());
    let refused = antecedent_io::encode_analysis_result_artifact(
        &forged_support,
        header.variable_names,
        "forged-support",
    )
    .unwrap_err();
    assert!(matches!(refused, antecedent_io::IoError::Convert(_)), "{refused}");
    assert_eq!(
        refused.reason_detail(),
        Some(antecedent_core::reason_details::analysis_result::LOCAL_RATIO_SUPPORT_INVALID),
        "{refused}"
    );
}

#[test]
fn retained_regression_kink_recovers_truth_and_round_trips_calibrated_interval() {
    let (data, query) = fixture(true);
    let ctx = ExecutionContext::for_tests(43);
    let prepared =
        Study::tabular(data.clone()).query(query.clone()).build().unwrap().prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    retained_graphless::assert_retained_graphless_program(
        "retained_regression_kink_recovers_truth_",
        &prepared,
        &result,
        &ctx,
    );
    let fit = result.local_polynomial_ratio().unwrap();
    assert!((fit.effect - 3.0).abs() < 1e-7);
    assert!(fit.kink);
    assert_eq!(fit.uncertainty.as_ref(), "rbc_hc0_delta_normal_fixed_bandwidth");
    let bytes = prepared.encode_contracted_result(&result, "regression-kink", &ctx).unwrap();
    let (_, header, body) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    let wire = body.local_polynomial_ratio.as_ref().unwrap();
    antecedent_test_support::assert_bits_eq(wire.effect, fit.effect);
    assert!(wire.ci_lower.unwrap() < fit.effect && wire.ci_upper.unwrap() > fit.effect);
    assert_eq!(wire.graphless_support_status.as_deref(), Some("supported"));
    let mut forged_support = body.clone();
    forged_support.local_polynomial_ratio.as_mut().unwrap().graphless_support_status =
        Some("supported_but_wrong".into());
    let refused = antecedent_io::encode_analysis_result_artifact(
        &forged_support,
        header.variable_names.clone(),
        "forged-kink-support",
    )
    .unwrap_err();
    assert!(matches!(refused, antecedent_io::IoError::Convert(_)), "{refused}");
    assert_eq!(
        refused.reason_detail(),
        Some(antecedent_core::reason_details::analysis_result::LOCAL_RATIO_SUPPORT_INVALID),
        "{refused}"
    );
    let mut fabricated = body.clone();
    fabricated.local_polynomial_ratio.as_mut().unwrap().ci_upper = Some(fit.effect + 50.0);
    let refused = antecedent_io::encode_analysis_result_artifact(
        &fabricated,
        header.variable_names,
        "fabricated-kink",
    )
    .unwrap_err();
    assert!(matches!(refused, antecedent_io::IoError::Convert(_)), "{refused}");
    assert_eq!(
        refused.reason_detail(),
        Some(antecedent_core::reason_details::analysis_result::LOCAL_RATIO_SUPPORT_INVALID),
        "{refused}"
    );
    let (mut data, query) = fixture(false);
    let y = match data.column(VariableId::from_raw(2)).unwrap() {
        antecedent_data::ColumnView::Float64(column) => column.values.clone(),
        _ => unreachable!(),
    };
    let x = match data.column(VariableId::from_raw(0)).unwrap() {
        antecedent_data::ColumnView::Float64(column) => column.values.clone(),
        _ => unreachable!(),
    };
    let zero = vec![0.0; x.len()];
    data = TabularData::from_f64_columns([
        ("x", x.as_slice()),
        ("t", zero.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let refused = Study::tabular(data).query(query).build().unwrap().run(&ctx).unwrap_err();
    assert!(matches!(refused, antecedent::CausalError::Compile { .. }), "{refused}");
    assert_eq!(
        refused.detail(),
        Some(
            antecedent_core::reason_details::local_polynomial_ratio::TREATMENT_DISCONTINUITY_TOO_SMALL
        ),
        "{refused}"
    );
}
