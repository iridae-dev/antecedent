//! The cross-fitted AIPW, DML (doubly robust and partially linear) and DR-learner routes, run
//! through the study entry, against outputs recorded once from `DoubleML` and `EconML`.
//!
//! `assurance/verification/conformance/estimate/doubleml_cross_fit_ate/expected.json` holds the
//! fit, standard error and confidence interval of `DoubleMLIRM(score="ATE")` and
//! `DoubleMLPLR(score="partialling out")` on small fixed tables with the fold of every row passed
//! through `DoubleML`'s external sample splitting, ordinary least squares and an unpenalised
//! logistic regression as the nuisances. `.../econml_dr_pointwise/expected.json` holds the CATE,
//! HC0 standard error and pointwise intervals of `LinearDRLearner` at levels 0.9, 0.95 and 0.99.
//! The libraries are never run here and are not dependencies; each generator is retained beside
//! its fixture with a locked environment.
//!
//! The study entry assigns the cross-fitting folds itself, from the execution seed and the
//! documented seeded, arm-stratified fold rule. The fixtures record the folds that rule gives at
//! the recorded seed (the generators reproduce the rule), the library was given exactly those
//! folds, and every test first asserts that the folds the entry reports (the score table's fold
//! ids, or the recorded fold assignment of the partially linear score) equal the recorded ones.
//!
//! `DoubleML` divides the sum of squared centred scores by n where the product divides by n - 1, so
//! the reference standard error and half-width are multiplied by sqrt(n / (n - 1)) before the
//! comparison. The product publishes an interval at one level (0.95) for these routes; the
//! 0.9 interval is the published estimate and standard error with the same normal quantile
//! routine at that level. The product's logistic iteration stops at a score norm of about 1e-8,
//! which is why the point estimates agree to 1e-6 and the standard errors to 1e-5 relative.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::{Dag, PublishedScalarUncertainty, RefuteSuite, Study};
use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::{
    AipwAte, CateProfile, DmlAte, DmlScore, DrLearner, EffectEstimate, OverlapPolicy,
};
use antecedent_graph::DenseNodeId;
use antecedent_learn::{LearnerSpec, LinearSpec, LogisticSpec};
use serde_json::Value;
use std::sync::Arc;

const DOUBLEML: &str = include_str!(
    "../../../assurance/verification/conformance/estimate/doubleml_cross_fit_ate/expected.json"
);
const ECONML: &str = include_str!(
    "../../../assurance/verification/conformance/estimate/econml_dr_pointwise/expected.json"
);

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn close(got: f64, want: f64, rel: f64, what: &str) {
    assert!((got - want).abs() <= rel * want.abs().max(1e-9), "{what}: got {got} want {want}");
}

/// The case run through the study entry with `estimator`, at the recorded execution seed.
///
/// The estimate is returned after its cross-fitting folds have been checked against the folds
/// recorded in the fixture (and given to the reference library).
fn through_the_entry(
    case: &Value,
    estimator: impl Into<antecedent::EstimatorSpec>,
) -> EffectEstimate {
    let (t, y) = (floats(&case["t"]), floats(&case["y"]));
    let x: Vec<Vec<f64>> = case["x"].as_array().unwrap().iter().map(floats).collect();
    let p = x[0].len();
    let covariates: Vec<Vec<f64>> = (0..p).map(|k| x.iter().map(|row| row[k]).collect()).collect();
    let names: Vec<String> = (0..p).map(|k| format!("x{k}")).collect();
    let mut columns: Vec<(&str, &[f64])> = vec![("t", t.as_slice()), ("y", y.as_slice())];
    for (name, values) in names.iter().zip(&covariates) {
        columns.push((name.as_str(), values.as_slice()));
    }
    let data = TabularData::from_f64_columns(columns).unwrap();
    let mut graph = Dag::with_variables(u32::try_from(2 + p).unwrap());
    let node = |i: usize| DenseNodeId::from_raw(u32::try_from(i).unwrap());
    graph.insert_directed(node(0), node(1)).unwrap();
    for k in 0..p {
        graph.insert_directed(node(2 + k), node(0)).unwrap();
        graph.insert_directed(node(2 + k), node(1)).unwrap();
    }
    let seed = case["fold_seed"].as_u64().unwrap();
    let result = Study::tabular(data)
        .graph(graph)
        .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
        .estimator(estimator)
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(seed))
        .unwrap_or_else(|e| panic!("{}: {e:?}", case["name"]));
    let effect = result.estimate().as_effect().expect("an effect estimate").clone();
    assert_eq!(entry_folds(&effect, t.len()), folds(case), "{} folds", case["name"]);
    effect
}

fn folds(case: &Value) -> Vec<u32> {
    case["folds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap()).expect("fixture value fits"))
        .collect()
}

/// The fold of every data row as the entry reports it: the score table's fold ids placed by the
/// row each score belongs to, or the recorded fold assignment of a route without a table.
fn entry_folds(effect: &EffectEstimate, rows: usize) -> Vec<u32> {
    if let Some(table) = &effect.scores.table {
        let mut out = vec![u32::MAX; rows];
        for (position, row) in table.row_index.iter().enumerate() {
            out[usize::try_from(row.get()).unwrap()] = table.fold_ids[position];
        }
        return out;
    }
    effect.crossfit.fold_assignment.as_ref().expect("the entry reports its folds").to_vec()
}

fn overlap(case: &Value) -> OverlapPolicy {
    OverlapPolicy::RequireDiagnostics { clip: case["clip"].as_f64(), trim: case["trim"].as_f64() }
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
            (bounds[0].midpoint(bounds[1]), (bounds[1] - bounds[0]) / 2.0 * factor);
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
        let estimator = AipwAte::new().with_bootstrap_replicates(0).with_overlap(
            OverlapPolicy::RequireDiagnostics { clip: case["clip"].as_f64(), trim: None },
        );
        let got = through_the_entry(case, estimator);
        assert_against_doubleml(
            &got,
            &case["irm"],
            case["n"].as_f64().unwrap(),
            case["name"].as_str().unwrap(),
        );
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
            let got = through_the_entry(case, estimator);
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
        let got = through_the_entry(case, estimator.clone());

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
                let declared = estimator
                    .clone()
                    .with_pointwise_profiles(profiles.clone())
                    .with_interval_level(value);
                let effect = through_the_entry(case, declared);
                let results = effect.heterogeneity.pointwise.as_ref().expect("pointwise profiles");
                for (profile, result) in profiles.iter().zip(results.iter()) {
                    let row =
                        x.iter().position(|v| v.total_cmp(&profile.values[0]).is_eq()).unwrap();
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
