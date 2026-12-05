//! Closed-form publishers against formulas written in the test.
//!
//! The logistic contrast is the two-by-two risk difference. The lag prediction is the
//! generating line. Root-cause scores are the absolute contributions in stable order.
//! The rank-drop estimate is the treatment coefficient of the reduced normal equations.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::recipe_glm::{logistic_provider, logistic_standardized_effect};
use antecedent::analysis::temporal_linear_prediction::{
    TemporalPredictionRequest, compile_temporal_prediction,
};
use antecedent::{
    ColumnPriority, EstimatorId, PreflightInput, RankDropPolicy, estimate_with_rank_drop,
};
use antecedent_attribution::{
    CacheStats, ChangeAttributionResult, ComponentContribution, ComputeBudget,
};
use antecedent_core::{ComponentId, ExecutionContext, KernelPolicy, Lag, StreamDomain, VariableId};
use antecedent_data::{LaggedColumn, TableView, TabularData, TimeSeriesData};
use antecedent_kernels::standard_normal;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(unit: &str, test: &'static str, product_name: &'static str, query: &str, values: &[f64]) {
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
            inference: "Frequentist".into(),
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

#[doc = "antecedent-measurement-group 2112 once"]
#[doc = "antecedent-measurement-assay capability:design_based.recipe_logistic_standardization estimate.recipe_logistic_standardization.point.1 cov.recipe_logistic.not_applicable.frequentist.none.l95.recipe_logistic_matches_the_two_by_two.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn recipe_logistic_matches_the_two_by_two() {
    let treatment: Vec<f64> = (0..200).map(|i| f64::from(i >= 100)).collect();
    let response: Vec<f64> =
        (0..200).map(|i| f64::from((i % 100) < if i < 100 { 30 } else { 60 })).collect();
    let data =
        TabularData::from_f64_columns([("t", &treatment[..]), ("y", &response[..])]).unwrap();
    let ctx = ExecutionContext::for_tests(1);
    let provider = logistic_provider(1, "logistic").unwrap();
    let fit = logistic_standardized_effect(
        &data,
        VariableId::from_raw(0),
        VariableId::from_raw(1),
        &[],
        &provider,
        &ctx,
    )
    .unwrap();
    let logit = |p: f64| (p / (1.0 - p)).ln();
    let want = [
        0.3,
        0.6,
        0.3,
        logit(0.3),
        logit(0.6) - logit(0.3),
        1.0 / (100.0 * 0.6 * 0.4) + 1.0 / (100.0 * 0.3 * 0.7),
    ];
    let got = [
        fit.effect,
        fit.treated_mean,
        fit.control_mean,
        fit.coefficients[0],
        fit.coefficients[1],
        fit.covariance[3],
    ];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6), "{got:?} vs {want:?}");
    score(
        "design_based.recipe_logistic_standardization",
        "recipe_logistic_matches_the_two_by_two",
        "estimate.recipe_logistic_standardization.point.1",
        "RecipeLogistic",
        &got,
    );
}

#[doc = "antecedent-measurement-group 2113 once"]
#[doc = "antecedent-measurement-assay capability:associational.temporal_linear_prediction estimate.temporal_linear_prediction.values.1 cov.temporal_linear.not_applicable.frequentist.none.l95.temporal_prediction_matches_the_lag_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn temporal_prediction_matches_the_lag_law() {
    let n = 60;
    let x: Vec<f64> = (0..n).map(|t| ((t * 7) % 11) as f64).collect();
    let z: Vec<f64> = (0..n).map(|t| 0.3 * ((t * 5) % 13) as f64).collect();
    let y: Vec<f64> =
        (0..n).map(|t| if t < 2 { 0.0 } else { 1.5 + 2.0 * x[t - 1] - 0.5 * z[t - 2] }).collect();
    let data = TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("z", z.as_slice()), ("y", y.as_slice())],
        1,
    )
    .unwrap();
    let level = 3.25;
    let parents = Arc::from([
        LaggedColumn { variable: VariableId::from_raw(0), lag: Lag::from_raw(1) },
        LaggedColumn { variable: VariableId::from_raw(1), lag: Lag::from_raw(2) },
    ]);
    let request = TemporalPredictionRequest::predict_conditional(
        data,
        VariableId::from_raw(2),
        parents,
        VariableId::from_raw(0),
        level,
        KernelPolicy::default_policy(),
    );
    let ctx = ExecutionContext::for_tests(41);
    let outcome = compile_temporal_prediction(request, &ctx).unwrap().run(&ctx).unwrap();
    let coefficients = outcome.predictor().coefficients.clone();
    let predictions = outcome.predictions().expect("predictions");
    let mean = predictions.iter().sum::<f64>() / predictions.len() as f64;
    let truth_mean =
        (2..n).map(|t| 1.5 + 2.0 * level - 0.5 * z[t - 2]).sum::<f64>() / (n - 2) as f64;
    let got = [coefficients[0], coefficients[1], coefficients[2], mean];
    let want = [1.5, 2.0, -0.5, truth_mean];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-9), "{got:?} vs {want:?}");
    score(
        "associational.temporal_linear_prediction",
        "temporal_prediction_matches_the_lag_law",
        "estimate.temporal_linear_prediction.values.1",
        "TemporalLinear",
        &got,
    );
}

#[doc = "antecedent-measurement-group 2114 once"]
#[doc = "antecedent-measurement-assay capability:structural.root_cause_ranking gcm.root_cause_ranking.values.1 cov.root_cause_ranking.not_applicable.frequentist.none.l95.root_cause_ranking_matches_the_absolute_scores.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn root_cause_ranking_matches_the_absolute_scores() {
    let contributions = [(3_u32, -4.0), (1, 1.0), (2, 4.0), (0, -0.0)];
    let attribution = ChangeAttributionResult {
        outcome: VariableId::from_raw(0),
        total_change: 1.0,
        observed_change: None,
        contributions: contributions
            .map(|(component, contribution)| ComponentContribution {
                component: ComponentId::from_raw(component),
                contribution,
                stderr: None,
                ci_low: None,
                ci_high: None,
            })
            .into(),
        interactions: Arc::from([]),
        path_breakdown: Arc::from([]),
        unidentified: Arc::from([]),
        graph_sensitivity: None,
        budget: ComputeBudget::default(),
        monte_carlo_stderr: None,
        component_mc_stderr: None,
        cache_stats: CacheStats::default(),
        fit_uncertainty: None,
    };
    let ranks =
        antecedent::gcm::rank_root_causes(&attribution, &ExecutionContext::for_tests(1)).unwrap();
    let got: Vec<f64> = ranks.iter().map(|rank| rank.score).collect();
    let want = [4.0_f64, 4.0, 1.0, 0.0];
    let order = [3_u32, 2, 1, 0];
    assert_eq!(ranks.len(), 4);
    for (rank, component) in ranks.iter().zip(order) {
        assert_eq!(rank.component, ComponentId::from_raw(component));
    }
    assert!(got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()), "{got:?}");
    score(
        "structural.root_cause_ranking",
        "root_cause_ranking_matches_the_absolute_scores",
        "gcm.root_cause_ranking.values.1",
        "RootCauseRanking",
        &got,
    );
}

fn ols_treatment(t: &[f64], y: &[f64], covariates: &[&[f64]]) -> f64 {
    let n = t.len();
    let k = 2 + covariates.len();
    let column = |j: usize, i: usize| match j {
        0 => 1.0,
        1 => t[i],
        _ => covariates[j - 2][i],
    };
    let mut m = vec![vec![0.0; k + 1]; k];
    for r in 0..k {
        for s in 0..k {
            m[r][s] = (0..n).map(|i| column(r, i) * column(s, i)).sum();
        }
        m[r][k] = (0..n).map(|i| column(r, i) * y[i]).sum();
    }
    for p in 0..k {
        let pivot = (p..k).max_by(|&u, &v| m[u][p].abs().total_cmp(&m[v][p].abs())).unwrap();
        m.swap(p, pivot);
        for r in (p + 1)..k {
            let factor = m[r][p] / m[p][p];
            for s in p..=k {
                m[r][s] -= factor * m[p][s];
            }
        }
    }
    let mut beta = vec![0.0; k];
    for r in (0..k).rev() {
        let tail: f64 = ((r + 1)..k).map(|s| m[r][s] * beta[s]).sum();
        beta[r] = (m[r][k] - tail) / m[r][r];
    }
    beta[1]
}

#[doc = "antecedent-measurement-group 2115 once"]
#[doc = "antecedent-measurement-assay capability:static_effect.rank_drop_estimate estimate.preflight_rank_drop.point.1 cov.rank_drop.not_applicable.frequentist.none.l95.rank_drop_matches_the_normal_equations.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn rank_drop_matches_the_normal_equations() {
    const N: usize = 600;
    let mut rng = ExecutionContext::for_tests(1).rng.stream_for(StreamDomain::Test, 1);
    let a: Vec<f64> = (0..N).map(|_| standard_normal(&mut rng)).collect();
    let b: Vec<f64> = (0..N).map(|_| standard_normal(&mut rng)).collect();
    let c: Vec<f64> = a.iter().zip(&b).map(|(x, z)| 2.0 * x - 3.0 * z + 1.0).collect();
    let t: Vec<f64> =
        a.iter().map(|x| f64::from(rng.next_f64() < 1.0 / (1.0 + (-0.8 * x).exp()))).collect();
    let y: Vec<f64> =
        (0..N).map(|i| 1.5 * t[i] + a[i] + 0.5 * b[i] + 0.3 * standard_normal(&mut rng)).collect();
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("a", a.as_slice()),
        ("b", b.as_slice()),
        ("c", c.as_slice()),
    ])
    .unwrap();
    let id = |name: &str| data.schema().id_of(name).unwrap();
    let input = PreflightInput::binary_effect(
        &data,
        id("t"),
        id("y"),
        &[id("a"), id("b"), id("c")],
        0.0,
        1.0,
    );
    let result = estimate_with_rank_drop(
        &input,
        &RankDropPolicy { priority: ColumnPriority::AdjustmentOrder },
        EstimatorId::LinearAdjustmentAte,
        &ExecutionContext::for_tests(3),
    )
    .unwrap();
    let oracle = ols_treatment(&t, &y, &[a.as_slice(), b.as_slice()]);
    assert!((result.ate - oracle).abs() < 1e-8, "{} vs {oracle}", result.ate);
    score(
        "static_effect.rank_drop_estimate",
        "rank_drop_matches_the_normal_equations",
        "estimate.preflight_rank_drop.point.1",
        "RankDrop",
        &[result.ate],
    );
}
