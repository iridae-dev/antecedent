//! Verification of the nowcast: the Kalman filter, the fixed-interval smoother and the Gaussian
//! predictive law of a declared linear-Gaussian state-space model with missing observations.
//!
//! The claim checked is that, for a model whose parameters are declared and not estimated, the
//! route publishes exactly the conditional law of the declared model given the observed
//! values:
//!
//! * the filtered means `E[alpha_t | y_{<=t}]` and the smoothed means `E[alpha_t | y]`,
//! * the joint mean and covariance of the target functionals given the data, including
//!   functionals of the latent path whose window is only partly observed, and
//! * the log-likelihood of the observed values.
//!
//! A value that is not observed (a missing value or the ragged edge) is skipped, never imputed.
//!
//! Two independent references:
//!
//! * `nowcast_kalman_reference_agrees_with_pinned_statsmodels` compares the route with the
//!   committed output of `statsmodels` 0.14.4 `KalmanSmoother`, run on the same supplied system
//!   matrices with NaN for missing observations
//!   (`assurance/verification/conformance/state/nowcast_kalman/reference.py`); the generator
//!   also refuses to write the fixture unless a one-shot Gaussian conditioning of the whole
//!   latent path agrees with statsmodels.
//! * `nowcast_matches_the_hand_derived_local_level_conditioning` is a worked example in the
//!   comment, checkable line by line.
//!
//! What is not covered: estimation of the model's parameters (the route has none), any
//! calibration of the nowcast against realised outcomes, and the reconciliation that a nowcast
//! plan can also declare (a separate unit).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::Study;
use antecedent::analysis::nowcast::{
    LatentSeries, NowcastDeclaration, NowcastResult, NowcastScope, NowcastTarget, ObservedSeries,
    StateSpaceDeclaration, TargetTerm, WindowKind,
};
use antecedent_core::ExecutionContext;
use serde_json::Value;

/// Tolerance: relative to `max(1, |reference|)`.
///
/// The reference (statsmodels, the dense multivariate update on a stacked-lag state of up to 12
/// coordinates) and the route (a sequential scalar update in Joseph form on an accumulator
/// state) perform different floating-point operations in a different order over 11 to 16
/// updates of covariances of order one to ten. The generator measured the disagreement of two
/// independent double-precision computations of the same quantities (statsmodels against a
/// dense Gaussian conditioning) at 1.7e-12 and 2.5e-12 in absolute value over the stored
/// outputs. A tolerance of 1e-9 leaves more than two orders of magnitude over that rounding
/// level, and any modelling error (a wrong window weight, lag, covariance or missing-value
/// treatment) moves these quantities by 1e-3 or more.
const TOLERANCE: f64 = 1e-9;

fn context() -> ExecutionContext {
    ExecutionContext::for_tests(51)
}

fn close(got: f64, want: f64, what: &str) {
    let bound = TOLERANCE * want.abs().max(1.0);
    assert!((got - want).abs() <= bound, "{what}: got {got}, reference {want}, bound {bound}");
}

fn reals(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|entry| entry.as_f64().unwrap()).collect()
}

/// The entries of a nested array, row after row.
fn rows(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().flat_map(reals).collect()
}

fn window_kind(text: &str) -> WindowKind {
    match text {
        "sum" => WindowKind::Sum,
        "mean" => WindowKind::Mean,
        "end_of_window" => WindowKind::EndOfWindow,
        other => panic!("unknown window kind {other}"),
    }
}

fn count(value: &Value) -> usize {
    usize::try_from(value.as_u64().unwrap()).unwrap()
}

fn declaration_of(document: &Value) -> NowcastDeclaration {
    let model = &document["model"];
    let observed = document["observed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|series| ObservedSeries {
            name: series["name"].as_str().unwrap().to_owned(),
            latent: series["latent"].as_str().unwrap().to_owned(),
            kind: window_kind(series["kind"].as_str().unwrap()),
            length: count(&series["length"]),
            stride: count(&series["stride"]),
            offset: count(&series["offset"]),
            allow_incomplete_trailing: series["allow_incomplete_trailing"].as_bool().unwrap(),
            variance: series["variance"].as_f64().unwrap(),
            values: series["values"].as_array().unwrap().iter().map(Value::as_f64).collect(),
        })
        .collect();
    let targets = document["targets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|target| {
            let name = target["name"].as_str().unwrap().to_owned();
            if target["kind"] == "weighted" {
                NowcastTarget::Weighted {
                    name,
                    terms: target["terms"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|term| TargetTerm {
                            latent: term["latent"].as_str().unwrap().to_owned(),
                            period: count(&term["period"]),
                            weight: term["weight"].as_f64().unwrap(),
                        })
                        .collect(),
                }
            } else {
                NowcastTarget::Window {
                    name,
                    latent: target["latent"].as_str().unwrap().to_owned(),
                    kind: window_kind(target["window"].as_str().unwrap()),
                    start: count(&target["start"]),
                    length: count(&target["length"]),
                }
            }
        })
        .collect();
    let scope = &document["scope"];
    NowcastDeclaration {
        model: StateSpaceDeclaration {
            n_states: count(&model["n_states"]),
            n_shocks: count(&model["n_shocks"]),
            transition: reals(&model["transition"]),
            disturbance_loading: reals(&model["disturbance_loading"]),
            state_cov: reals(&model["state_cov"]),
            initial_mean: reals(&model["initial_mean"]),
            initial_cov: reals(&model["initial_cov"]),
            state_input: reals(&model["state_input"]),
        },
        clock: count(&document["clock"]),
        latent: document["latent"]
            .as_array()
            .unwrap()
            .iter()
            .map(|series| LatentSeries {
                name: series["name"].as_str().unwrap().to_owned(),
                loading: reals(&series["loading"]),
            })
            .collect(),
        observed,
        targets,
        scope: NowcastScope {
            population: scope["population"].as_str().unwrap().to_owned(),
            regime: scope["regime"].as_str().unwrap().to_owned(),
            units: scope["units"].as_str().unwrap().to_owned(),
            intervention: scope["intervention"].as_str().unwrap().to_owned(),
            evidence: vec![],
        },
        smooth: true,
        reconciliation: None,
    }
}

fn run(declaration: &NowcastDeclaration) -> NowcastResult {
    let ctx = context();
    let prepared = match Study::prepare_nowcast(declaration, &ctx) {
        Ok(prepared) => prepared,
        Err(refusal) => panic!("the declaration was refused: {refusal}"),
    };
    match prepared.execute(&ctx) {
        Ok(result) => result,
        Err(refusal) => panic!("the run was refused: {refusal}"),
    }
}

/// The route publishes the filtered and smoothed state means, the joint predictive law of the
/// targets and the log-likelihood that statsmodels' Kalman smoother computes for the same
/// declared model and data.
///
/// Case one is a trend-and-slope model with correlated state shocks, a deterministic input, a
/// non-diagonal initial covariance, a quarterly sum and a monthly indicator, a missing value
/// inside the sample and a ragged edge, with targets that are a sum over a window nobody has
/// observed yet, a last value, a mean over six months half observed and a weighted
/// combination. Case two has a quarterly mean and a quarterly sum with a window that runs past
/// the clock and a wholly missing quarter.
#[test]
fn nowcast_kalman_reference_agrees_with_pinned_statsmodels() {
    antecedent::evidence_unit!("capability", "temporal.nowcast");

    let document: Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/state/nowcast_kalman/expected.json"
    ))
    .unwrap();
    let cases = document["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    for case in cases {
        let label = case["case"].as_str().unwrap();
        let result = run(&declaration_of(&case["declaration"]));
        let expected = &case["expected"];

        let horizon = result.horizon();
        let states = result.n_states();
        let filtered = rows(&expected["filtered_means"]);
        let smoothed = rows(&expected["smoothed_means"]);
        assert_eq!(filtered.len(), horizon * states, "{label}: filtered shape");
        assert_eq!(result.filtered_means().len(), horizon * states, "{label}: filtered shape");
        for (index, (got, want)) in result.filtered_means().iter().zip(&filtered).enumerate() {
            close(*got, *want, &format!("{label}: filtered mean {index}"));
        }
        let published = result.smoothed_means().expect("smoothing was declared");
        assert_eq!(published.len(), smoothed.len(), "{label}: smoothed shape");
        for (index, (got, want)) in published.iter().zip(&smoothed).enumerate() {
            close(*got, *want, &format!("{label}: smoothed mean {index}"));
        }

        let names: Vec<String> = expected["target_names"]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| name.as_str().unwrap().to_owned())
            .collect();
        assert_eq!(result.names(), names.as_slice(), "{label}: target names");
        let mean = reals(&expected["target_mean"]);
        for (index, (got, want)) in result.mean().iter().zip(&mean).enumerate() {
            close(*got, *want, &format!("{label}: target mean {index}"));
        }
        let dimension = names.len();
        assert_eq!(result.covariance().len(), dimension * dimension);
        for (row, line) in expected["target_cov"].as_array().unwrap().iter().enumerate() {
            for (column, want) in reals(line).iter().enumerate() {
                close(
                    result.covariance()[row * dimension + column],
                    *want,
                    &format!("{label}: target covariance ({row}, {column})"),
                );
            }
        }
        close(
            result.log_likelihood(),
            expected["log_likelihood"].as_f64().unwrap(),
            &format!("{label}: log-likelihood"),
        );
        assert_eq!(result.n_used(), count(&expected["n_used"]), "{label}: scalars used");
        assert_eq!(result.n_inconsistent(), 0, "{label}: no scalar contradicts the model");
    }
}

fn local_level() -> NowcastDeclaration {
    let series =
        |name: &str, kind: WindowKind, length: usize, stride: usize, values| ObservedSeries {
            name: name.into(),
            latent: "x".into(),
            kind,
            length,
            stride,
            offset: 0,
            allow_incomplete_trailing: false,
            variance: 1.0,
            values,
        };
    NowcastDeclaration {
        model: StateSpaceDeclaration {
            n_states: 1,
            n_shocks: 1,
            transition: vec![1.0],
            disturbance_loading: vec![1.0],
            state_cov: vec![1.0],
            initial_mean: vec![0.0],
            initial_cov: vec![1.0],
            state_input: vec![],
        },
        clock: 3,
        latent: vec![LatentSeries::selecting("x", 1, 0)],
        // The monthly indicator is observed at periods 0 and 1 (values 1 and 2); period 2 is
        // the ragged edge. The quarterly sum is not yet released.
        observed: vec![
            series("ind", WindowKind::EndOfWindow, 1, 1, vec![Some(1.0), Some(2.0), None]),
            series("gdp", WindowKind::Sum, 3, 3, vec![None]),
        ],
        targets: vec![
            NowcastTarget::Window {
                name: "q_sum".into(),
                latent: "x".into(),
                kind: WindowKind::Sum,
                start: 0,
                length: 3,
            },
            NowcastTarget::Window {
                name: "last_month".into(),
                latent: "x".into(),
                kind: WindowKind::EndOfWindow,
                start: 2,
                length: 1,
            },
        ],
        scope: NowcastScope {
            population: "population".into(),
            regime: "observed".into(),
            units: "units".into(),
            intervention: "none".into(),
            evidence: vec![],
        },
        smooth: true,
        reconciliation: None,
    }
}

/// A local level, worked by hand.
///
/// Model: `x_0 ~ N(0, 1)`, `x_{t+1} = x_t + e_t` with `Var e_t = 1`, three periods. Then
/// `Cov(x_s, x_t) = Var(x_{min(s, t)}) = min(s, t) + 1`, that is
///
/// ```text
///     [1 1 1]
///     [1 2 2]
///     [1 2 3]
/// ```
///
/// The indicator is `y_t = x_t + n_t` with `Var n_t = 1`, observed at `t = 0, 1` with values 1
/// and 2. Then `Cov(y) = [[1, 1], [1, 2]] + I = [[2, 1], [1, 3]]`, with determinant 5 and
/// inverse `[[3, -1], [-1, 2]] / 5`.
///
/// The quarterly target is `S = x_0 + x_1 + x_2`, so `Var S` is the sum of the nine entries,
/// 14, and `Cov(S, x_0) = 3`, `Cov(S, x_1) = 5`, `Cov(S, x_2) = 6`. The covariances with the
/// observations are `Cov(S, y) = (3, 5)` and `Cov(x_2, y) = (1, 2)`.
///
/// * Weights of `S`: `(3, 5) [[3, -1], [-1, 2]] / 5 = ((9 - 5) / 5, (-3 + 10) / 5) = (0.8, 1.4)`.
///   Mean `0.8 * 1 + 1.4 * 2 = 3.6`. Variance `14 - (0.8 * 3 + 1.4 * 5) = 14 - 9.4 = 4.6`.
/// * Weights of `x_2`: `(1, 2) [[3, -1], [-1, 2]] / 5 = (0.2, 0.6)`. Mean `0.2 + 1.2 = 1.4`.
///   Variance `3 - (0.2 * 1 + 0.6 * 2) = 3 - 1.4 = 1.6`.
/// * `Cov(S, x_2 | y) = 6 - (0.8 * 1 + 1.4 * 2) = 6 - 3.6 = 2.4`.
/// * Filtered means: at `t = 0`, `Cov(x_0, y_0) / Var y_0 * 1 = 0.5`; at `t = 1` the weights of
///   `x_1` on `(y_0, y_1)` are `(1, 2) inv = (0.2, 0.6)`, so 1.4; at `t = 2` nothing new is
///   observed, so the filtered mean is the prediction `E[x_2 | y_0, y_1] = 1.4`.
/// * Smoothed means: `Cov(x_0, y) = (1, 1)`, weights `(3 - 1, -1 + 2) / 5 = (0.4, 0.2)`, mean
///   `0.4 + 0.4 = 0.8`; `x_1` and `x_2` are 1.4 as above.
/// * Log-likelihood of `y ~ N(0, [[2, 1], [1, 3]])`: the quadratic form is
///   `(3 * 1 - 2 * 1 * 2 + 2 * 4) / 5 = 7 / 5 = 1.4`, so
///   `-0.5 (2 ln(2 pi) + ln 5 + 1.4) = -ln(2 pi) - 0.5 ln 5 - 0.7`.
#[test]
fn nowcast_matches_the_hand_derived_local_level_conditioning() {
    antecedent::evidence_unit!("capability", "temporal.nowcast");

    let result = run(&local_level());
    assert_eq!(result.names(), ["q_sum".to_owned(), "last_month".to_owned()]);
    close(result.mean()[0], 3.6, "mean of the quarterly sum");
    close(result.mean()[1], 1.4, "mean of the last month");
    close(result.covariance()[0], 4.6, "variance of the quarterly sum");
    close(result.covariance()[1], 2.4, "covariance of the sum and the last month");
    close(result.covariance()[2], 2.4, "covariance, symmetric entry");
    close(result.covariance()[3], 1.6, "variance of the last month");
    for (got, want) in result.filtered_means().iter().zip([0.5, 1.4, 1.4]) {
        close(*got, want, "filtered mean");
    }
    let smoothed = result.smoothed_means().expect("smoothing was declared");
    for (got, want) in smoothed.iter().zip([0.8, 1.4, 1.4]) {
        close(*got, want, "smoothed mean");
    }
    let log_likelihood = -(2.0 * std::f64::consts::PI).ln() - 0.5 * 5.0_f64.ln() - 0.7;
    close(result.log_likelihood(), log_likelihood, "log-likelihood");
    // Two indicator values entered; the third indicator row and the quarterly row are missing,
    // and are skipped, not imputed.
    assert_eq!(result.n_used(), 2);
    assert_eq!(result.n_missing(), 2);
}
