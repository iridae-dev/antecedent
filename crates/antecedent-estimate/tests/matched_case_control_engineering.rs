//! Engineering tests of the surface `matched_case_control.rs` covers. `matched_case_control.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

#![allow(clippy::float_cmp, reason = "rows are coded exactly 0.0 or 1.0")]

use antecedent_core::ExecutionContext;
use antecedent_estimate::{
    EstimationError, MATCHED_ESTIMAND, MATCHED_SAMPLING, conditional_odds_ratio,
    parse_matched_estimand, parse_matched_sampling,
};

#[path = "common/checks.rs"]
mod checks;

/// `(case, exposed)` members of one matched set.
type Set = Vec<(f64, f64)>;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

/// Flatten labelled sets into the parallel rows the estimator takes.
fn rows(sets: &[Set]) -> (Vec<String>, Vec<f64>, Vec<f64>) {
    let mut stratum = Vec::new();
    let (mut case, mut exposed) = (Vec::new(), Vec::new());
    for (i, set) in sets.iter().enumerate() {
        for &(y, x) in set {
            stratum.push(format!("set{i}"));
            case.push(y);
            exposed.push(x);
        }
    }
    (stratum, case, exposed)
}

fn fit(sets: &[Set]) -> Result<antecedent_estimate::ConditionalOddsRatio, EstimationError> {
    let (stratum, case, exposed) = rows(sets);
    conditional_odds_ratio(&stratum, &case, &exposed, &ctx())
}

fn repeat(set: &[(f64, f64)], times: usize) -> Vec<Set> {
    vec![set.to_vec(); times]
}

fn refused(error: EstimationError) -> (&'static str, String) {
    checks::coded_refusal(error)
}

#[test]
fn concordant_and_degenerate_sets_leave_the_estimate_unchanged() {
    let mut base = repeat(&[(1.0, 1.0), (0.0, 0.0), (0.0, 0.0)], 3);
    base.extend(repeat(&[(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)], 2));
    let plain = fit(&base).unwrap();
    let mut padded = base.clone();
    padded.extend(repeat(&[(1.0, 1.0), (0.0, 1.0), (0.0, 1.0)], 50));
    padded.extend(repeat(&[(1.0, 0.0), (0.0, 0.0), (0.0, 0.0)], 50));
    padded.extend(repeat(&[(0.0, 1.0), (0.0, 0.0)], 20));
    padded.extend(repeat(&[(1.0, 1.0)], 10));
    let with_padding = fit(&padded).unwrap();
    assert_eq!(plain.log_odds_ratio.to_bits(), with_padding.log_odds_ratio.to_bits());
    assert_eq!(plain.counts.informative, with_padding.counts.informative);
    assert_eq!(with_padding.counts.exposure_concordant, 100);
    assert_eq!(with_padding.counts.outcome_degenerate, 30);
    assert_eq!(with_padding.counts.singleton, 10);
}

#[test]
fn a_set_order_or_label_change_does_not_move_the_estimate() {
    let sets = vec![
        vec![(1.0, 1.0), (0.0, 0.0)],
        vec![(1.0, 1.0), (0.0, 0.0)],
        vec![(1.0, 0.0), (0.0, 1.0)],
    ];
    let (stratum, case, exposed) = rows(&sets);
    let forward = conditional_odds_ratio(&stratum, &case, &exposed, &ctx()).unwrap();
    let reversed_strata: Vec<String> = stratum.iter().rev().map(|s| format!("z-{s}")).collect();
    let reversed_case: Vec<f64> = case.iter().rev().copied().collect();
    let reversed_exposed: Vec<f64> = exposed.iter().rev().copied().collect();
    let backward =
        conditional_odds_ratio(&reversed_strata, &reversed_case, &reversed_exposed, &ctx())
            .unwrap();
    assert!((forward.odds_ratio - 2.0).abs() < 1e-9);
    assert_eq!(forward.log_odds_ratio.to_bits(), backward.log_odds_ratio.to_bits());
}

#[test]
fn matched_case_control_fit_refusals_carry_their_code_and_detail() {
    use antecedent_core::reason_details::matched_case_control as detail;
    // `(label, stratum, case, exposed, code, detail, text the refusal must also name)`.
    type Case =
        (&'static str, Vec<String>, Vec<f64>, Vec<f64>, &'static str, &'static str, &'static str);
    let mut cases: Vec<Case> = Vec::new();

    // No informative set: the refusal names the number of sets it counted.
    let mut sets = repeat(&[(1.0, 1.0), (0.0, 1.0)], 3);
    sets.extend(repeat(&[(1.0, 0.0), (0.0, 0.0)], 2));
    sets.push(vec![(1.0, 1.0)]);
    let (stratum, case, exposed) = rows(&sets);
    cases.push((
        "no informative set",
        stratum,
        case,
        exposed,
        "effect_not_identified",
        detail::NO_INFORMATIVE_SETS,
        "6 matched sets",
    ));

    // Only case-exposed discordant pairs: the odds ratio diverges; only control-exposed: zero.
    for (label, set) in [
        ("monotone likelihood, case exposed", [(1.0, 1.0), (0.0, 0.0)]),
        ("monotone likelihood, control exposed", [(1.0, 0.0), (0.0, 1.0)]),
    ] {
        let (stratum, case, exposed) = rows(&repeat(&set, 4));
        cases.push((
            label,
            stratum,
            case,
            exposed,
            "route_not_supported",
            detail::ESTIMATE_NOT_FINITE,
            "",
        ));
    }

    // Malformed rows.
    let two = || vec!["a".to_string(), "a".to_string()];
    for (label, stratum, case, exposed) in [
        ("exposure shorter than the rows", two(), vec![1.0, 0.0], vec![1.0]),
        ("case indicator outside {0, 1}", two(), vec![1.0, 2.0], vec![1.0, 0.0]),
        ("non-finite exposure", two(), vec![1.0, 0.0], vec![f64::NAN, 0.0]),
        ("fractional case indicator", two(), vec![1.0, 0.5], vec![1.0, 0.0]),
        ("no rows", vec![], vec![], vec![]),
    ] {
        cases.push((label, stratum, case, exposed, "invalid_argument", detail::INVALID_DATA, ""));
    }

    for (label, stratum, case, exposed, code, expected, text) in cases {
        let error = conditional_odds_ratio(&stratum, &case, &exposed, &ctx())
            .expect_err(&format!("{label}: the fit was not refused"));
        let (got_code, message) = refused(error);
        assert_eq!(got_code, code, "{label}: {message}");
        assert!(message.contains(expected), "{label}: {message}");
        assert!(message.contains(text), "{label}: {message}");
    }
}

#[test]
fn risk_scale_estimands_are_refused_without_prevalence() {
    assert!(parse_matched_estimand(MATCHED_ESTIMAND).is_ok());
    for name in ["population_risk", "absolute_risk", "risk_difference", "risk_ratio"] {
        let (code, message) = refused(parse_matched_estimand(name).unwrap_err());
        assert_eq!(code, "effect_not_identified", "{name}");
        assert!(
            message.contains(
                antecedent_core::reason_details::matched_case_control::ABSOLUTE_RISK_NOT_IDENTIFIED
            ),
            "{message}"
        );
    }
    let (code, message) = refused(parse_matched_estimand("hazard_ratio").unwrap_err());
    assert_eq!(code, "route_not_supported");
    assert!(
        message.contains(
            antecedent_core::reason_details::matched_case_control::ESTIMAND_NOT_SUPPORTED
        ),
        "{message}"
    );
}

#[test]
fn only_the_declared_sampling_design_is_accepted() {
    assert!(parse_matched_sampling(MATCHED_SAMPLING).is_ok());
    for name in ["cohort", "unmatched_case_control", ""] {
        let (code, message) = refused(parse_matched_sampling(name).unwrap_err());
        assert_eq!(code, "invalid_argument");
        assert!(
            message
                .contains(antecedent_core::reason_details::matched_case_control::SAMPLING_DESIGN),
            "{message}"
        );
    }
}

#[test]
fn the_wald_interval_equals_the_one_to_one_closed_form() {
    // 1:1 matching with b = 12 pairs whose case is exposed and c = 4 whose control is: the
    // estimate is theta = b / c and the information is b c / (b + c), so the log-scale
    // variance is 1/b + 1/c and the 95% interval is ln(b/c) -/+ 1.959963984540054 sqrt(1/b + 1/c).
    let (b, c) = (12.0_f64, 4.0_f64);
    let mut sets = repeat(&[(1.0, 1.0), (0.0, 0.0)], 12);
    sets.extend(repeat(&[(1.0, 0.0), (0.0, 1.0)], 4));
    let (stratum, case, exposed) = rows(&sets);
    let fit = conditional_odds_ratio(&stratum, &case, &exposed, &ctx()).unwrap();
    let z = 1.959_963_984_540_054;
    let half = z * (1.0 / b + 1.0 / c).sqrt();
    assert!((fit.information - b * c / (b + c)).abs() < 1e-6, "{}", fit.information);
    let (lo, hi) = fit.log_odds_ratio_interval(0.95).unwrap();
    assert!((lo - ((b / c).ln() - half)).abs() < 1e-6, "lower {lo}");
    assert!((hi - ((b / c).ln() + half)).abs() < 1e-6, "upper {hi}");
    let (olo, ohi) = fit.odds_ratio_interval(0.95).unwrap();
    assert!((olo - (b / c) * (-half).exp()).abs() < 1e-5);
    assert!((ohi - (b / c) * half.exp()).abs() < 1e-5);
    assert!(fit.odds_ratio_interval(1.0).is_none());
}

#[test]
fn a_cancelled_solve_is_a_budget_stop_never_a_verdict() {
    let mut sets = repeat(&[(1.0, 1.0), (0.0, 0.0)], 7);
    sets.extend(repeat(&[(1.0, 0.0), (0.0, 1.0)], 3));
    let (stratum, case, exposed) = rows(&sets);
    let cancelled = ctx();
    cancelled.cancellation.cancel();
    let (code, message) =
        refused(conditional_odds_ratio(&stratum, &case, &exposed, &cancelled).unwrap_err());
    assert_eq!(code, "transport_budget_cancel");
    assert!(
        message.contains(antecedent_core::reason_details::matched_case_control::BUDGET),
        "{message}"
    );
    // The same rows then solve under a live context.
    assert!(conditional_odds_ratio(&stratum, &case, &exposed, &ctx()).is_ok());
}

#[test]
fn no_informative_set_is_refused_with_the_counts() {
    let mut sets = repeat(&[(1.0, 1.0), (0.0, 1.0)], 3);
    sets.extend(repeat(&[(1.0, 0.0), (0.0, 0.0)], 2));
    sets.push(vec![(1.0, 1.0)]);
    let (code, message) = refused(fit(&sets).unwrap_err());
    assert_eq!(code, "effect_not_identified");
    assert!(
        message
            .contains(antecedent_core::reason_details::matched_case_control::NO_INFORMATIVE_SETS),
        "{message}"
    );
    assert!(message.contains("6 matched sets"), "{message}");
}

#[test]
fn malformed_rows_are_refused() {
    let two = || vec!["a".to_string(), "a".to_string()];
    let cases: Vec<(Vec<String>, Vec<f64>, Vec<f64>)> = vec![
        (two(), vec![1.0, 0.0], vec![1.0]),
        (two(), vec![1.0, 2.0], vec![1.0, 0.0]),
        (two(), vec![1.0, 0.0], vec![f64::NAN, 0.0]),
        (two(), vec![1.0, 0.5], vec![1.0, 0.0]),
        (vec![], vec![], vec![]),
    ];
    for (stratum, case, exposed) in cases {
        let (code, message) =
            refused(conditional_odds_ratio(&stratum, &case, &exposed, &ctx()).unwrap_err());
        assert_eq!(code, "invalid_argument");
        assert!(
            message.contains(antecedent_core::reason_details::matched_case_control::INVALID_DATA),
            "{message}"
        );
    }
}

#[test]
fn a_monotone_likelihood_has_no_finite_estimate() {
    // Only case-exposed discordant pairs: the odds ratio diverges; only control-exposed: zero.
    let up = fit(&repeat(&[(1.0, 1.0), (0.0, 0.0)], 4)).unwrap_err();
    let down = fit(&repeat(&[(1.0, 0.0), (0.0, 1.0)], 4)).unwrap_err();
    for error in [up, down] {
        let (code, message) = refused(error);
        assert_eq!(code, "route_not_supported");
        assert!(
            message.contains(
                antecedent_core::reason_details::matched_case_control::ESTIMATE_NOT_FINITE
            ),
            "{message}"
        );
    }
}
