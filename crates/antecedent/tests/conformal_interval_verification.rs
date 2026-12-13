//! Pinned-oracle verification of the five conformal interval units: the split, rolling, weighted,
//! adaptive and conformalized-quantile intervals the compiled route publishes are compared with
//! `assurance/verification/conformance/validate/conformal_intervals/expected.json`, which a pinned
//! MAPIE 1.6.0 and puncc 0.9.3 reference computes (`reference.py` beside it, with its lock).
//!
//! Every case fixes the predictions the laws supply, so the comparison concerns the conformal step
//! and never a regression fit: the reference hands the libraries a lookup predictor that returns
//! exactly the predictions given here, and the route reads the same predictions as the declared
//! means (or, for conformalized quantiles, the declared quantiles) of Gaussian predictive laws. The
//! scores, weights and levels are exact in binary arithmetic, so the widths agree to floating-point
//! rounding; the quantile variant reads Gaussian quantiles asked at a bracket tolerance of 1e-9.
//!
//! What each reference supplies:
//!
//! * split and conformalized quantile: MAPIE `SplitConformalRegressor` and
//!   `ConformalizedQuantileRegressor` (prefit, symmetric correction);
//! * rolling: MAPIE on the last `window` rows (weights one inside the window and zero outside make
//!   the weighted rule the split rule on the window), and puncc `SplitCP` with 0/1 weights;
//! * weighted: puncc `SplitCP(weight_func)`, the declared-weights rule with test weight one, with an
//!   exact rational derivation asserted equal by the generator. MAPIE has no weighted calibration;
//! * adaptive: MAPIE's recursion runs over a fixed set with a clipped level, so the reference is an
//!   explicit loop of `alpha_{t+1} = alpha_t + gamma (alpha - err_t)` whose window quantiles come
//!   from MAPIE where it accepts the window and from the exact rational rank otherwise. The first
//!   steps of one sequence are derived by hand below.
//!
//! The coverage gap of declared distances has no library counterpart and is asserted from its
//! formula `sum(w_i d_i) / (sum(w) + 1)`, derived by hand in its test.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::cast_precision_loss,
    reason = "step counts of a few dozen are exactly representable"
)]

use antecedent::analysis::conformal_interval::{
    ConformalIntervalSpec, ConformalMethod, ConformalPremise, ConformalVariant, CoverageBound,
    DeclaredLaw, FitDeclaration, IntervalAnnotations, IntervalBounds, IntervalShape,
    PredictiveTarget, PreparedConformalInterval, declared_laws_of_predictor,
};
use antecedent::analysis::evidence_ledger::{ObservationId, SourceDeclaration, SourceKind};
use antecedent::analysis::predictive_assessment::{
    ForecastLaw, Horizon, LawSource, PredictorLaws, observation_keys_from_ledger,
};
use antecedent_contract::evidence_ledger::EvidenceLedger;
use antecedent_core::ExecutionContext;
use serde_json::Value;

/// The pinned oracle: the inputs of every case and the intervals MAPIE and puncc give on them.
const ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../assurance/verification/conformance/validate/conformal_intervals/expected.json"
));

/// Absolute tolerance of the exact variants. Every score, weight and level is a dyadic rational,
/// so each width is a difference of two doubles of at most a few units: any disagreement beyond one
/// unit in the last place of a value below 16 (about 3.6e-15) is a different rank or quantile.
const EXACT: f64 = 1e-12;

/// Absolute tolerance of the quantile variant. The route asks each Gaussian quantile at a bracket
/// tolerance of 1e-9 and takes the midpoint, so a quantile is within 1e-9 of the exact one (the
/// reference reads `scipy.stats.norm.ppf`); an interval end is a test quantile less a correction
/// that is itself a calibration quantile less an outcome, so it is within 2e-9. 1e-8 leaves a
/// factor of five and is far below the gaps between calibration scores, which the generator
/// asserts exceed 1e-6.
const QUANTILE: f64 = 1e-8;

fn oracle() -> Value {
    serde_json::from_str(ORACLE).expect("the conformal oracle parses")
}

fn number(value: &Value) -> f64 {
    value.as_f64().expect("the oracle value is a number")
}

fn numbers(value: &Value) -> Vec<f64> {
    value.as_array().expect("the oracle value is a list").iter().map(number).collect()
}

fn text(value: &Value) -> &str {
    value.as_str().expect("the oracle value is a string")
}

fn cases<'a>(oracle: &'a Value, family: &str) -> &'a [Value] {
    oracle[family].as_array().unwrap_or_else(|| panic!("the oracle has no {family} cases"))
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual} vs {expected} +- {tolerance}"
    );
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn target() -> PredictiveTarget {
    PredictiveTarget::new("outcome", Horizon::Contemporaneous, "cohort", "units")
}

/// The declared laws of one predictor of Gaussian forecasts with the given parameters.
fn gaussian_laws(parameters: &[(f64, f64)]) -> Vec<DeclaredLaw> {
    let predictor = PredictorLaws {
        name: "m".to_owned(),
        source: LawSource::Native { model: "m".to_owned() },
        target: target(),
        laws: parameters.iter().map(|&(mean, sd)| ForecastLaw::gaussian(mean, sd)).collect(),
        fit: FitDeclaration::NotFitted,
    };
    declared_laws_of_predictor(&predictor).expect("Gaussian forecasts are declared laws")
}

/// One interval request: calibration laws with their outcomes, test laws and the method.
fn request(
    calibration: &[(f64, f64)],
    outcomes: &[f64],
    test: &[(f64, f64)],
    method: ConformalMethod,
    alpha: f64,
) -> PreparedConformalInterval {
    let mut ledger = EvidenceLedger::new();
    let observations: Vec<ObservationId> = (0..calibration.len())
        .map(|i| ObservationId::from_key("cohort", &u32::try_from(100 + i).unwrap().to_le_bytes()))
        .collect();
    let source = ledger
        .add_source(
            SourceDeclaration::new("calibration", SourceKind::ObservationSet)
                .with_observations(observations),
        )
        .unwrap();
    let spec = ConformalIntervalSpec {
        target: target(),
        calibration: gaussian_laws(calibration),
        calibration_keys: observation_keys_from_ledger(&ledger, source).unwrap(),
        outcomes: outcomes.to_vec(),
        fit: FitDeclaration::NotFitted,
        test: gaussian_laws(test),
        method,
        alpha,
    };
    PreparedConformalInterval::calibrate(&spec, &IntervalAnnotations::default(), &ctx())
        .expect("the request is admitted and calibrates")
}

/// Unit-sd Gaussian laws whose declared means are `means`: the mean-based variants read nothing
/// else of a law.
fn unit_sd(means: &[f64]) -> Vec<(f64, f64)> {
    means.iter().map(|&mean| (mean, 1.0)).collect()
}

/// One published interval against an oracle entry `[lower, upper]`, with `null` ends for the whole
/// line.
fn assert_interval(published: IntervalBounds, expected: &Value, tolerance: f64, what: &str) {
    let ends = expected.as_array().expect("an interval is a pair");
    if ends[0].is_null() {
        assert_eq!(published.shape, IntervalShape::WholeLine, "{what}: shape");
        assert!(published.lower == f64::NEG_INFINITY && published.upper == f64::INFINITY, "{what}");
    } else {
        assert_eq!(published.shape, IntervalShape::Finite, "{what}: shape");
        close(published.lower, number(&ends[0]), tolerance, &format!("{what}: lower"));
        close(published.upper, number(&ends[1]), tolerance, &format!("{what}: upper"));
    }
}

fn whole_line(width: f64) -> bool {
    #[allow(clippy::float_cmp, reason = "a whole-line interval has width exactly +infinity")]
    {
        width == f64::INFINITY
    }
}

/// The half-width of an oracle case: `null` is the whole line.
fn assert_width(published: f64, expected: &Value, what: &str) {
    if expected.is_null() {
        assert!(whole_line(published), "{what}: whole line");
    } else {
        close(published, number(expected), EXACT, &format!("{what}: width"));
    }
}

#[test]
fn split_conformal_intervals_equal_the_mapie_split_regressor() {
    // The claim: for fixed predictions and absolute-residual scores s_i = |y_i - m_i|, the split
    // interval about a test prediction is m +- the k-th smallest score with
    // k = ceil((n + 1)(1 - alpha)), and the whole line when k > n. MAPIE's prefit
    // `SplitConformalRegressor` computes the same width on the same lookup predictor; the cases
    // include an integer product (n = 9, alpha = 0.2, k = 8, where a floating-point `ceil` of
    // 0.8 * 10 is the hazard), k = n (n = 19, alpha = 0.05) and the whole line (n = 4, alpha =
    // 0.1: MAPIE 1.6.0 refuses the calibration set instead of returning an infinite interval, which
    // the oracle records, so the rank k = 5 > 4 decides it). The coverage lower bound is 1 - alpha.
    antecedent::evidence_unit!("capability", "propagation_chain.conformal_split_interval");
    let oracle = oracle();
    for case in cases(&oracle, "split") {
        let name = text(&case["name"]);
        let predictions = numbers(&case["predictions"]);
        let tests = numbers(&case["test_predictions"]);
        let alpha = number(&case["alpha"]);
        let prepared = request(
            &unit_sd(&predictions),
            &numbers(&case["outcomes"]),
            &unit_sd(&tests),
            ConformalMethod::Split,
            alpha,
        );
        assert_eq!(prepared.unit(), "propagation_chain.conformal_split_interval", "{name}");
        let report = prepared.report();
        assert_eq!(report.outcome.variant, ConformalVariant::Split, "{name}");
        assert_eq!(
            report.outcome.rank,
            Some(usize::try_from(case["rank"].as_u64().unwrap()).unwrap()),
            "{name}: rank"
        );
        assert_eq!(report.outcome.calibration_count, predictions.len(), "{name}");
        if case["whole_line"].as_bool().unwrap() {
            assert!(whole_line(report.outcome.width), "{name}");
            assert!(case["mapie_refuses_the_whole_line"].as_bool().unwrap(), "{name}");
        } else {
            assert_width(report.outcome.width, &case["width"], name);
            for width in cases_of(&case["mapie_widths"]) {
                assert_width(report.outcome.width, width, name);
            }
        }
        for (published, expected) in
            report.intervals().iter().zip(case["intervals"].as_array().unwrap())
        {
            assert_interval(*published, expected, EXACT, name);
        }
        assert_eq!(report.outcome.premise, ConformalPremise::ExchangeableFixedPredictor, "{name}");
        assert_eq!(
            report.outcome.coverage_lower_bound,
            CoverageBound::Computed(number(&case["coverage_lower_bound"])),
            "{name}: marginal coverage lower bound 1 - alpha"
        );
    }
}

fn cases_of(value: &Value) -> impl Iterator<Item = &Value> {
    value.as_array().expect("a list").iter()
}

#[test]
fn rolling_conformal_intervals_equal_mapie_on_the_window() {
    // The claim: a rolling window gives the latest `window` calibration rows weight one and the
    // others weight zero, and the weighted rule with these weights (mass 1 / (window + 1) on each
    // windowed score and on +infinity) is exactly the split rule on the window. So the interval is
    // MAPIE's `SplitConformalRegressor` interval calibrated on the last `window` rows (a window
    // longer than the rows uses every row), and puncc's `SplitCP` with 0/1 weights agrees away from
    // an exact tie of its float cumulative mass with 1 - alpha. No distances are declared, so no
    // coverage gap is computed.
    antecedent::evidence_unit!("capability", "propagation_chain.conformal_rolling_interval");
    let oracle = oracle();
    for case in cases(&oracle, "rolling") {
        let name = text(&case["name"]);
        let predictions = numbers(&case["predictions"]);
        let tests = numbers(&case["test_predictions"]);
        let window = usize::try_from(case["window"].as_u64().unwrap()).unwrap();
        let prepared = request(
            &unit_sd(&predictions),
            &numbers(&case["outcomes"]),
            &unit_sd(&tests),
            ConformalMethod::Rolling { window, distances: None },
            number(&case["alpha"]),
        );
        assert_eq!(prepared.unit(), "propagation_chain.conformal_rolling_interval", "{name}");
        let report = prepared.report();
        assert_eq!(report.outcome.variant, ConformalVariant::Rolling, "{name}");
        assert_eq!(
            report.outcome.effective_rows,
            usize::try_from(case["effective_rows"].as_u64().unwrap()).unwrap(),
            "{name}: rows in the window"
        );
        if case["whole_line"].as_bool().unwrap() {
            assert!(whole_line(report.outcome.width), "{name}");
        } else {
            assert_width(report.outcome.width, &case["width"], name);
            for width in cases_of(&case["mapie_window_widths"]) {
                assert_width(report.outcome.width, width, name);
            }
        }
        for (published, expected) in
            report.intervals().iter().zip(case["intervals"].as_array().unwrap())
        {
            assert_interval(*published, expected, EXACT, name);
        }
        assert_eq!(
            report.outcome.premise,
            ConformalPremise::DeclaredWeights { distances_declared: false },
            "{name}"
        );
        assert_eq!(report.outcome.coverage_gap, CoverageBound::NotComputed, "{name}");
    }
}

#[test]
fn weighted_conformal_intervals_equal_the_puncc_declared_weight_rule() {
    // The claim: with declared weights w_i the calibration scores carry mass w_i / (sum w + 1), the
    // test point carries 1 / (sum w + 1) at +infinity, and the half-width is the smallest score
    // (ordered by score) whose cumulative mass reaches 1 - alpha. puncc's `SplitCP(weight_func)`
    // computes this on the same lookup predictor; the generator also asserts an exact rational
    // derivation equal. Cases: unequal weights, zero-weight rows (excluded from the effective rows),
    // a total weight too small to reach 1 - alpha (the whole line), and unit weights, which equal
    // the MAPIE split interval.
    antecedent::evidence_unit!("capability", "propagation_chain.conformal_weighted_interval");
    let oracle = oracle();
    for case in cases(&oracle, "weighted") {
        let name = text(&case["name"]);
        let predictions = numbers(&case["predictions"]);
        let tests = numbers(&case["test_predictions"]);
        let distances = case["distances"].as_array().map(|_| numbers(&case["distances"]));
        let prepared = request(
            &unit_sd(&predictions),
            &numbers(&case["outcomes"]),
            &unit_sd(&tests),
            ConformalMethod::Weighted { weights: numbers(&case["weights"]), distances },
            number(&case["alpha"]),
        );
        assert_eq!(prepared.unit(), "propagation_chain.conformal_weighted_interval", "{name}");
        let report = prepared.report();
        assert_eq!(report.outcome.variant, ConformalVariant::Weighted, "{name}");
        if case["whole_line"].as_bool() == Some(true) {
            assert!(whole_line(report.outcome.width), "{name}");
        } else {
            assert_width(report.outcome.width, &case["width"], name);
        }
        for (published, expected) in
            report.intervals().iter().zip(case["intervals"].as_array().unwrap())
        {
            assert_interval(*published, expected, EXACT, name);
        }
        if let Some(rows) = case["effective_rows"].as_u64() {
            assert_eq!(report.outcome.effective_rows, usize::try_from(rows).unwrap(), "{name}");
        }
    }
}

#[test]
fn declared_distances_give_the_coverage_gap_and_lower_bound_by_hand() {
    // The claim: with declared total-variation distances d_i the guarantee is
    // 1 - alpha - sum(w_i d_i) / (sum(w) + 1) (the weighted quantile of the nonexchangeable split
    // method with its coverage gap), and the premise records that distances were declared.
    // Hand derivation on six rows, predictions m_i = 0.25 ((3 i) mod 7) so the scores are
    // |y_i - m_i| = 1.625, 3.5, 1.25, 3.125, 0.875, 2.75 and the weights
    // 1, 2, 0.5, 1.5, 1, 0.25 (sum 6.25):
    //   * the test mass is 1 / 7.25; the target mass is (1 - 0.25) * 7.25 = 5.4375;
    //   * by score the cumulative weights are 0.875: 1, 1.25: 1.5, 1.625: 2.5, 2.75: 2.75,
    //     3.125: 4.25, 3.5: 6.25, and the first to reach 5.4375 is 3.5, the half-width;
    //   * with distances 0, 0.25, 0.5, 0.125, 0.25, 0.5 the weighted sum is
    //     0 + 0.5 + 0.25 + 0.1875 + 0.25 + 0.125 = 1.3125, so the gap is 1.3125 / 7.25
    //     = 0.18103448275862069 and the lower bound 0.75 - gap = 0.5689655172413793.
    // The same case is in the oracle (the half-width 3.5 from puncc); the gap and the bound are
    // asserted from the formula, to rounding of the sum and quotient (3e-16).
    antecedent::evidence_unit!("capability", "propagation_chain.conformal_weighted_interval");
    let oracle = oracle();
    let case = cases(&oracle, "weighted")
        .iter()
        .find(|case| case["distances"].is_array())
        .expect("a case declares distances");
    let predictions = numbers(&case["predictions"]);
    let prepared = request(
        &unit_sd(&predictions),
        &numbers(&case["outcomes"]),
        &unit_sd(&[0.0]),
        ConformalMethod::Weighted {
            weights: numbers(&case["weights"]),
            distances: Some(numbers(&case["distances"])),
        },
        0.25,
    );
    let outcome = &prepared.report().outcome;
    close(outcome.width, 3.5, EXACT, "half-width by hand");
    let CoverageBound::Computed(gap) = outcome.coverage_gap else { panic!("the gap is computed") };
    let CoverageBound::Computed(bound) = outcome.coverage_lower_bound else {
        panic!("the lower bound is computed")
    };
    close(gap, 1.3125 / 7.25, 1e-15, "coverage gap by hand");
    close(bound, 0.75 - 1.3125 / 7.25, 1e-15, "coverage lower bound by hand");
    close(gap, number(&case["coverage_gap"]), 1e-15, "coverage gap against the oracle derivation");
    assert_eq!(outcome.premise, ConformalPremise::DeclaredWeights { distances_declared: true });
}

#[test]
fn adaptive_conformal_intervals_follow_the_level_recursion_over_a_sliding_window() {
    // The claim: at step t the interval is the conformal quantile, at the current level alpha_t, of
    // the residuals of the last `window` earlier steps (the whole line when alpha_t <= 0 or when the
    // rank ceil((m + 1)(1 - alpha_t)) of the m windowed residuals exceeds m, empty when alpha_t >= 1);
    // the step is a miss when the residual exceeds the half-width; and
    // alpha_{t+1} = alpha_t + gamma (alpha - err_t) with err_t = 1 on a miss. The oracle is an
    // explicit loop with the window quantile read from MAPIE (or the exact rank where MAPIE refuses
    // the window); each prefix of two sequences is one request, so every intermediate level, the
    // miss count and the final interval are compared. The second sequence reaches the empty and the
    // whole-line levels.
    //
    // Hand derivation of the first five steps of the first sequence (alpha = 0.25, gamma = 0.125,
    // window 6, predictions 0, 0.75, 1.5, 0.5, 1.25, outcomes 0.25, -0.75, 2.5, 0, 3, so the
    // residuals are 0.25, 1.5, 1, 0.5, 1.75):
    //   step 1: empty window, rank ceil(1 * 0.75) = 1 > 0, whole line, hit; level 0.28125
    //   step 2: window {0.25}, rank ceil(2 * 0.71875) = 2 > 1, whole line, hit; level 0.3125
    //   step 3: window {0.25, 1.5}, rank ceil(3 * 0.6875) = 3 > 2, whole line, hit; level 0.34375
    //   step 4: window {0.25, 1, 1.5}, rank ceil(4 * 0.65625) = 3, half-width 1.5; residual 0.5 hits;
    //           level 0.375
    //   step 5: window {0.25, 0.5, 1, 1.5}, rank ceil(5 * 0.625) = 4, half-width 1.5; residual 1.75
    //           misses; level 0.375 + 0.125 (0.25 - 1) = 0.28125
    // so after five steps one miss, level 0.28125, and the interval uses the window of the last five
    // residuals {0.25, 0.5, 1, 1.5, 1.75} at that level: rank ceil(6 * 0.71875) = 5, half-width 1.75.
    // The long-run bound (max(alpha_1, 1 - alpha_1) + gamma) / (gamma T) is checked at every prefix.
    antecedent::evidence_unit!("capability", "propagation_chain.conformal_adaptive_interval");
    let oracle = oracle();
    for case in cases(&oracle, "adaptive") {
        let name = text(&case["name"]);
        let alpha = number(&case["alpha"]);
        let gamma = number(&case["gamma"]);
        let window = usize::try_from(case["window"].as_u64().unwrap()).unwrap();
        let initial = case["initial_alpha"].as_f64();
        let predictions = numbers(&case["predictions"]);
        let outcomes = numbers(&case["outcomes"]);
        let test = number(&case["test_prediction"]);
        for prefix in case["prefixes"].as_array().unwrap() {
            let steps = usize::try_from(prefix["steps"].as_u64().unwrap()).unwrap();
            let what = format!("{name}, {steps} steps");
            let prepared = request(
                &unit_sd(&predictions[..steps]),
                &outcomes[..steps],
                &unit_sd(&[test]),
                ConformalMethod::Adaptive { gamma, window, initial_alpha: initial },
                alpha,
            );
            assert_eq!(prepared.unit(), "propagation_chain.conformal_adaptive_interval", "{what}");
            let report = prepared.report();
            let summary = report.outcome.adaptive.expect("the adaptive recursion is reported");
            assert_eq!(summary.steps, u64::try_from(steps).unwrap(), "{what}");
            assert_eq!(summary.misses, prefix["misses"].as_u64().unwrap(), "{what}: misses");
            close(summary.final_alpha, number(&prefix["final_alpha"]), EXACT, &what);
            let interval = report.intervals()[0];
            match text(&prefix["shape"]) {
                "finite" => {
                    assert_eq!(interval.shape, IntervalShape::Finite, "{what}");
                    close(interval.lower, test - number(&prefix["width"]), EXACT, &what);
                    close(interval.upper, test + number(&prefix["width"]), EXACT, &what);
                }
                "whole_line" => assert_eq!(interval.shape, IntervalShape::WholeLine, "{what}"),
                "empty" => assert_eq!(interval.shape, IntervalShape::Empty, "{what}"),
                other => panic!("unknown shape {other}"),
            }
            assert_eq!(
                report.outcome.rank,
                prefix["rank"].as_u64().map(|k| usize::try_from(k).unwrap()),
                "{what}: rank"
            );
            // The premise is a long-run frequency, never a marginal coverage bound.
            assert_eq!(report.outcome.premise, ConformalPremise::BoundedStepLongRunFrequency);
            assert_eq!(report.outcome.coverage_lower_bound, CoverageBound::NotComputed);
            let first = initial.unwrap_or(alpha);
            let bound = (first.max(1.0 - first) + gamma) / (gamma * steps as f64);
            close(summary.long_run_bound, bound, 1e-12, &format!("{what}: long-run bound"));
        }
    }
}

#[test]
fn conformalized_quantile_intervals_equal_the_mapie_quantile_regressor() {
    // The claim (Romano, Patterson and Candes): with fixed lower and upper quantile predictions
    // q_lo_i, q_hi_i the score is max(q_lo_i - y_i, y_i - q_hi_i) (negative inside the band), the
    // correction Q is its k-th smallest with k = ceil((n + 1)(1 - alpha)), and the interval at a test
    // row is [q_lo - Q, q_hi + Q]; Q may be negative and the bounds may then cross, which is flagged.
    // MAPIE's `ConformalizedQuantileRegressor` (prefit lookup quantile predictors, symmetric
    // correction) gives the same interval from the same quantile predictions; here the quantiles
    // are those of Gaussian laws at levels alpha / 2 and 1 - alpha / 2, which the oracle takes from
    // `scipy.stats.norm.ppf`. MAPIE refuses a calibration set smaller than 1 / alpha, which the
    // oracle records for the whole-line case (rank 7 > 6).
    antecedent::evidence_unit!("capability", "propagation_chain.conformalized_quantile_interval");
    let oracle = oracle();
    for case in cases(&oracle, "conformalized_quantile") {
        let name = text(&case["name"]);
        let means = numbers(&case["means"]);
        let sds = numbers(&case["sds"]);
        let calibration: Vec<(f64, f64)> = means.iter().copied().zip(sds).collect();
        let test: Vec<(f64, f64)> = case["test_means_sds"]
            .as_array()
            .unwrap()
            .iter()
            .map(|pair| {
                let pair = numbers(pair);
                (pair[0], pair[1])
            })
            .collect();
        let prepared = request(
            &calibration,
            &numbers(&case["outcomes"]),
            &test,
            ConformalMethod::ConformalizedQuantile {
                lower_level: number(&case["lower_level"]),
                upper_level: number(&case["upper_level"]),
                tolerance: 1e-9,
            },
            number(&case["alpha"]),
        );
        assert_eq!(prepared.unit(), "propagation_chain.conformalized_quantile_interval", "{name}");
        let report = prepared.report();
        assert_eq!(report.outcome.variant, ConformalVariant::ConformalizedQuantile, "{name}");
        assert_eq!(
            report.outcome.rank,
            Some(usize::try_from(case["rank"].as_u64().unwrap()).unwrap()),
            "{name}: rank"
        );
        if case["whole_line"].as_bool().unwrap() {
            assert!(whole_line(report.outcome.width), "{name}");
            assert!(case["mapie_refuses_the_whole_line"].as_bool().unwrap(), "{name}");
        } else {
            close(report.outcome.width, number(&case["correction"]), QUANTILE, name);
        }
        for ((published, expected), crossed) in report
            .intervals()
            .iter()
            .zip(case["mapie_intervals"].as_array().unwrap())
            .zip(case["crossed"].as_array().unwrap())
        {
            assert_interval(*published, expected, QUANTILE, name);
            assert_eq!(published.crossed, crossed.as_bool().unwrap(), "{name}: crossed bounds");
        }
        assert_eq!(report.outcome.premise, ConformalPremise::ExchangeableFixedPredictor, "{name}");
        assert!(report.assumption().contains("exchangeable"), "{name}");
    }
}
