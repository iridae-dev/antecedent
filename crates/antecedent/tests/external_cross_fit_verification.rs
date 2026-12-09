//! The cross-fitted AIPW, DML (doubly robust and partially linear) and DR-learner routes against
//! outputs recorded once from DoubleML and EconML.
//!
//! `assurance/verification/conformance/estimate/doubleml_cross_fit_ate/expected.json` holds the
//! fit, standard error and confidence interval of `DoubleMLIRM(score="ATE")` and
//! `DoubleMLPLR(score="partialling out")` on small fixed tables with the fold of every row passed
//! through DoubleML's external sample splitting, ordinary least squares and an unpenalised
//! logistic regression as the nuisances. `.../econml_dr_pointwise/expected.json` holds the CATE,
//! HC0 standard error and pointwise intervals of `LinearDRLearner` at levels 0.9, 0.95 and 0.99
//! on the same fold rule. The libraries are never run here and are not dependencies; each
//! generator is retained beside its fixture with a locked environment.
//!
//! DoubleML divides the sum of squared centred scores by n where the product divides by n - 1, so
//! the reference standard error and half-width are multiplied by sqrt(n / (n - 1)) before the
//! comparison. The product publishes an interval at one level (0.95) for these routes; the
//! 0.9 interval is the published estimate and standard error with the same normal quantile
//! routine at that level. The product's logistic iteration stops at a score norm of about 1e-8,
//! which is why the point estimates agree to 1e-6 and the standard errors to 1e-5 relative.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated, reason = "the direct estimator routes are the paths under comparison")]

#[path = "../../antecedent-estimate/tests/oracle_data/table_support.rs"]
mod table_support;

use std::sync::Arc;

use antecedent::PublishedScalarUncertainty;
use antecedent_core::{AssumptionSet, AverageEffectQuery, ExecutionContext, RoleHint};
use antecedent_estimate::{
    AipwAte, AipwWorkspace, CateProfile, DmlAte, DmlScore, DrLearner, EffectEstimate, OverlapPolicy,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_learn::{LearnerSpec, LinearSpec, LogisticSpec};
use serde_json::Value;
use table_support::{id, table};

const DOUBLEML: &str = include_str!(
    "../../../assurance/verification/conformance/estimate/doubleml_cross_fit_ate/expected.json"
);
const ECONML: &str = include_str!(
    "../../../assurance/verification/conformance/estimate/econml_dr_pointwise/expected.json"
);

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn folds(case: &Value) -> Vec<u32> {
    case["folds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap()).expect("fixture value fits"))
        .collect()
}

fn close(got: f64, want: f64, rel: f64, what: &str) {
    assert!((got - want).abs() <= rel * want.abs().max(1e-9), "{what}: got {got} want {want}");
}

type Prepared = (antecedent_estimate::PreparedPropensityProblem, IdentifiedEstimand);

/// The table, estimand and query of `case`, prepared by `prepare` with the recorded folds.
fn problem(
    case: &Value,
    prepare: impl FnOnce(
        &antecedent_data::TabularData,
        &IdentifiedEstimand,
        &AverageEffectQuery,
    ) -> antecedent_estimate::PreparedPropensityProblem,
) -> Prepared {
    let (t, y) = (floats(&case["t"]), floats(&case["y"]));
    let x: Vec<Vec<f64>> = case["x"].as_array().unwrap().iter().map(floats).collect();
    let p = x[0].len();
    let mut columns =
        vec![("t", RoleHint::TreatmentCandidate, t), ("y", RoleHint::OutcomeCandidate, y)];
    for k in 0..p {
        columns.push(("x", RoleHint::Context, x.iter().map(|row| row[k]).collect()));
    }
    let data = table(&columns);
    let adjustment: Vec<_> = (0..p).map(|k| id(2 + u32::try_from(k).unwrap())).collect();
    let estimand = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::from(adjustment),
        ExprId::from_raw(0),
    );
    let query = AverageEffectQuery::binary_ate(id(0), id(1));
    let mut prepared = prepare(&data, &estimand, &query);
    prepared.fold_assignment = Some(Arc::from(folds(case)));
    (prepared, estimand)
}

/// The published 95 percent interval and the 0.9 interval of `got`, against the reference
/// `[lower, upper]` at each level once its half-width carries the product's n - 1 divisor.
fn assert_interval(got: &EffectEstimate, reference: &Value, n: f64, what: &str) {
    let factor = (n / (n - 1.0)).sqrt();
    let published = PublishedScalarUncertainty::select(got);
    let (lower, upper) = published.interval(got).expect("a published interval");
    for (level, (got_lower, got_upper)) in [
        ("0.95", (lower, upper)),
        ("0.9", {
            let z = antecedent_stats::normal_ppf(0.95);
            (got.ate - z * got.se_analytic(), got.ate + z * got.se_analytic())
        }),
    ] {
        let bounds = floats(&reference[level]);
        let (centre, half) =
            ((bounds[0] + bounds[1]) / 2.0, (bounds[1] - bounds[0]) / 2.0 * factor);
        close(got_lower, centre - half, 1e-5, &format!("{what} lower at {level}"));
        close(got_upper, centre + half, 1e-5, &format!("{what} upper at {level}"));
    }
}

fn assert_against_doubleml(got: &EffectEstimate, want: &Value, n: f64, what: &str) {
    let factor = (n / (n - 1.0)).sqrt();
    close(got.ate, want["coef"].as_f64().unwrap(), 1e-6, &format!("{what} coefficient"));
    close(got.se_analytic(), want["se"].as_f64().unwrap() * factor, 1e-5, &format!("{what} se"));
    assert_interval(got, &want["confint"], n, what);
}

fn overlap(case: &Value) -> OverlapPolicy {
    OverlapPolicy::RequireDiagnostics { clip: case["clip"].as_f64(), trim: case["trim"].as_f64() }
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_cross_fitted_aipw_route_matches_doubleml_irm() {
    antecedent::evidence_unit!("matrix", "AverageEffect/Dag/explicit/Frequentist/none");
    let document: Value = serde_json::from_str(DOUBLEML).unwrap();
    let mut compared = 0;
    for case in document["cases"].as_array().unwrap() {
        // The estimator cross-fits over five folds.
        if case["k"].as_u64() != Some(5) {
            continue;
        }
        compared += 1;
        let name = case["name"].as_str().unwrap();
        let estimator = AipwAte::new().with_bootstrap_replicates(0).with_overlap(
            OverlapPolicy::RequireDiagnostics { clip: case["clip"].as_f64(), trim: None },
        );
        let (prepared, _) = problem(case, |data, estimand, query| {
            estimator.prepare(data, estimand, query).unwrap()
        });
        let got = estimator
            .fit_kernel(
                &prepared,
                &mut AipwWorkspace::default(),
                &ExecutionContext::for_tests(3),
                AssumptionSet::new(),
            )
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_against_doubleml(&got, &case["irm"], case["n"].as_f64().unwrap(), name);
    }
    assert_eq!(compared, 2);
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_dml_routes_match_doubleml_irm_and_plr() {
    antecedent::evidence_unit!("matrix", "AverageEffect/Dag/explicit/Frequentist/none");
    antecedent::evidence_unit!("capability", "propagation_chain.recalculation_doubly_robust");
    let document: Value = serde_json::from_str(DOUBLEML).unwrap();
    for case in document["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        for (score, key) in [(DmlScore::Aipw, "irm"), (DmlScore::PartiallyLinear, "plr")] {
            let mut estimator = DmlAte::new();
            estimator.folds = usize::try_from(case["k"].as_u64().unwrap()).unwrap();
            estimator.outcome = LearnerSpec::Linear(LinearSpec::default());
            estimator.treatment = LearnerSpec::Logistic(LogisticSpec { ridge_lambda: 0.0 });
            estimator.score = score;
            estimator.overlap = overlap(case);
            let (prepared, _) = problem(case, |data, estimand, query| {
                estimator.prepare(data, estimand, query).unwrap()
            });
            let got = estimator
                .fit_kernel(&prepared, &ExecutionContext::for_tests(3), AssumptionSet::new())
                .unwrap_or_else(|e| panic!("{name} {key}: {e:?}"));
            assert_against_doubleml(
                &got,
                &case[key],
                case["n"].as_f64().unwrap(),
                &format!("{name} {key}"),
            );
        }
    }
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_dr_learner_matches_econml_cate_standard_errors_and_pointwise_intervals() {
    antecedent::evidence_unit!("matrix", "AverageEffect/Dag/explicit/Frequentist/none");
    antecedent::evidence_unit!("capability", "propagation_chain.recalculation_doubly_robust");
    let document: Value = serde_json::from_str(ECONML).unwrap();
    for case in document["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut estimator = DrLearner::new();
        estimator.folds = usize::try_from(case["k"].as_u64().unwrap()).unwrap();
        estimator.outcome = LearnerSpec::Linear(LinearSpec::default());
        estimator.treatment = LearnerSpec::Logistic(LogisticSpec { ridge_lambda: 0.0 });
        estimator.final_learner = LearnerSpec::Linear(LinearSpec::default());
        estimator.overlap = overlap(case);
        let (prepared, _) = problem(case, |data, estimand, query| {
            estimator.prepare(data, estimand, query).unwrap()
        });
        let ctx = ExecutionContext::for_tests(3);
        let got = estimator
            .fit_kernel(&prepared, &ctx, AssumptionSet::new())
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));

        let cate = got.heterogeneity.cate.as_ref().expect("cate");
        let cate_se = got.heterogeneity.cate_se.as_ref().expect("cate se");
        let (want_cate, want_se) = (floats(&case["cate"]), floats(&case["stderr"]));
        let scale = want_cate.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        assert_eq!(cate.len(), want_cate.len());
        for i in 0..cate.len() {
            assert!((cate[i] - want_cate[i]).abs() <= 1e-5 * scale, "{name} cate[{i}]");
            close(cate_se[i], want_se[i], 1e-4, &format!("{name} cate_se[{i}]"));
            // The normal interval of the fitted CATE and its HC0 standard error at each level.
            for level in ["0.9", "0.95", "0.99"] {
                let z = antecedent_stats::normal_ppf(0.5 + level.parse::<f64>().unwrap() / 2.0);
                let (lo, hi) = (cate[i] - z * cate_se[i], cate[i] + z * cate_se[i]);
                let interval = &case["intervals"][level];
                let (want_lo, want_hi) = (
                    interval["lower"][i].as_f64().unwrap(),
                    interval["upper"][i].as_f64().unwrap(),
                );
                assert!((lo - want_lo).abs() <= 1e-4 * scale, "{name} lower[{i}] at {level}");
                assert!((hi - want_hi).abs() <= 1e-4 * scale, "{name} upper[{i}] at {level}");
            }
        }
        // The marginal effect is the mean pseudo-outcome of the retained rows, which is the mean
        // of EconML's fitted CATE over all rows only when no row is trimmed.
        if case["trim"].is_null() {
            close(got.ate, case["ate"].as_f64().unwrap(), 1e-6, &format!("{name} ate"));
        }

        // Exact-support profiles publish the interval at the declared level.
        if name == "discrete_covariate_profiles" {
            let x: Vec<f64> = case["x"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row.as_array().unwrap()[0].as_f64().unwrap())
                .collect();
            let profiles: Vec<CateProfile> =
                [0.0, 1.0, 2.0].iter().map(|&v| CateProfile { values: Arc::from([v]) }).collect();
            for level in ["0.9", "0.95", "0.99"] {
                let value: f64 = level.parse().unwrap();
                let (_, results) = estimator
                    .clone()
                    .with_interval_level(value)
                    .fit_pointwise_profiles(&prepared, &profiles, &ctx, AssumptionSet::new())
                    .unwrap();
                for (profile, result) in profiles.iter().zip(results.iter()) {
                    let row = x.iter().position(|v| *v == profile.values[0]).unwrap();
                    let interval = &case["intervals"][level];
                    let (want_lo, want_hi) = (
                        interval["lower"][row].as_f64().unwrap(),
                        interval["upper"][row].as_f64().unwrap(),
                    );
                    assert!((result.level - value).abs() < 1e-15, "{name} level {level}");
                    assert!((result.lower - want_lo).abs() <= 1e-4 * scale, "{name} {level} lower");
                    assert!((result.upper - want_hi).abs() <= 1e-4 * scale, "{name} {level} upper");
                }
            }
        }
    }
}
