//! Fixed generalized-propensity contrast.
//!
//! The three-level, two-covariate table is the first case of the fixed-fold
//! reference. Five folds and seed 11 recover that case's full-population
//! effects and level means.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::multi_level_treatment::{
    AdjustmentColumn, MultiLevelSpecWire, MultiLevelTargetWire, MultiLevelTreatment,
    MultiLevelTreatmentRequest,
};
use antecedent::{
    ColumnPriority, EstimatorId, PreflightInput, RankDropPolicy, estimate_with_rank_drop,
};
use antecedent_core::{CausalRng, ExecutionContext, StreamDomain, VariableId};
use antecedent_data::{TableView, TabularData};
use antecedent_kernels::standard_normal;
use serde_json::Value;

use common::measurement;
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;
const REFERENCE: &str = include_str!(
    "../../antecedent-estimate/tests/oracle_data/generalized_propensity_aipw_reference.json"
);

fn floats(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|item| item.as_f64().unwrap()).collect()
}

#[doc = "antecedent-measurement-group 2027 once"]
#[doc = "antecedent-measurement-assay capability:design_based.generalized_propensity_aipw estimate.generalized_propensity_aipw.point.1 cov.multi_level_contrast.not_applicable.frequentist.none.l95.three_level_contrast_matches_the_fixture.v2_validation_not_applicable.fixed_fold"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn three_level_contrast_matches_the_fixture() {
    let doc: Value = serde_json::from_str(REFERENCE).unwrap();
    let case = &doc["cases"][0];
    let treatment = floats(&case["cat"]);
    let outcome = floats(&case["y"]);
    let covariates: Vec<Vec<f64>> = case["z"].as_array().unwrap().iter().map(floats).collect();
    let width = covariates[0].len();
    let mut adjustment = Vec::new();
    for column in 0..width {
        adjustment.push(AdjustmentColumn {
            name: format!("z{column}"),
            values: covariates.iter().map(|row| row[column]).collect(),
        });
    }
    let effects: Vec<f64> = case["contrasts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|contrast| contrast["effect"].as_f64().unwrap())
        .collect();
    let means = floats(&case["means"]);
    let folds = usize::try_from(case["k"].as_u64().unwrap()).unwrap();
    let levels: Vec<f64> = (0..case["K"].as_u64().unwrap()).map(|level| level as f64).collect();
    let test = "three_level_contrast_matches_the_fixture";
    let unit = "design_based.generalized_propensity_aipw";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "three_levels_two_covariates", interval: "none" },
        LEVEL,
    )
    .labelled("fixed_fold")
    .measures("capability", unit)
    .for_product("estimate.generalized_propensity_aipw.point.1");
    let construction = Construction {
        query: "MultiLevelContrast".into(),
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
    };
    let scope = ScopeFacts {
        row_count: u64::try_from(outcome.len()).unwrap(),
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let pairs: Vec<(f64, f64)> = case["contrasts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|contrast| {
            (contrast["active"].as_f64().unwrap(), contrast["control"].as_f64().unwrap())
        })
        .collect();
    for returned in map_replicates(1, |_| -> Vec<f64> {
        let mut values = Vec::new();
        for (active, control) in &pairs {
            let report = MultiLevelTreatment::evaluate(
                &MultiLevelTreatmentRequest {
                    outcome: outcome.clone(),
                    treatment: treatment.clone(),
                    adjustment: adjustment.clone(),
                    spec: MultiLevelSpecWire {
                        target: MultiLevelTargetWire::FullPopulation,
                        active: *active,
                        control: *control,
                        levels: Some(levels.clone()),
                        folds: Some(folds),
                        seed: 11,
                    },
                },
                &ExecutionContext::for_tests(11),
            )
            .unwrap();
            if values.is_empty() {
                values.extend(report.level_means.iter().map(|mean| mean.mean));
            }
            values.push(report.effect);
        }
        values
    }) {
        let expected: Vec<f64> = means.iter().copied().chain(effects.iter().copied()).collect();
        let matched = returned.len() == expected.len()
            && returned
                .iter()
                .zip(&expected)
                .all(|(got, want)| (got - want).abs() <= 1e-6 * want.abs().max(1e-9));
        assert!(matched, "fixed fold: {returned:?} vs {expected:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("within_the_fixed_fold_tolerance");
}

#[doc = "antecedent-measurement-group 2241 once"]
#[doc = "antecedent-measurement-assay capability:design_based.generalized_propensity_aipw estimate.generalized_propensity_aipw.se.2 cov.multi_level_contrast.not_applicable.frequentist.none.l95.three_level_contrast_se_matches_the_fixture.v2_validation_not_applicable.fixed_fold"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn three_level_contrast_se_matches_the_fixture() {
    // The same fixed-fold case. The reference standard error of each contrast is
    // sqrt(sum (d_i - mean d)^2 / (n - 1) / n) for d = phi_active - phi_control, computed
    // in 80-digit arithmetic by the oracle script beside the fixture.
    let doc: Value = serde_json::from_str(REFERENCE).unwrap();
    let case = &doc["cases"][0];
    let treatment = floats(&case["cat"]);
    let outcome = floats(&case["y"]);
    let covariates: Vec<Vec<f64>> = case["z"].as_array().unwrap().iter().map(floats).collect();
    let width = covariates[0].len();
    let adjustment: Vec<AdjustmentColumn> = (0..width)
        .map(|column| AdjustmentColumn {
            name: format!("z{column}"),
            values: covariates.iter().map(|row| row[column]).collect(),
        })
        .collect();
    let contrasts: Vec<(f64, f64, f64)> = case["contrasts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|contrast| {
            (
                contrast["active"].as_f64().unwrap(),
                contrast["control"].as_f64().unwrap(),
                contrast["se"].as_f64().unwrap(),
            )
        })
        .collect();
    let folds = usize::try_from(case["k"].as_u64().unwrap()).unwrap();
    let levels: Vec<f64> = (0..case["K"].as_u64().unwrap()).map(|level| level as f64).collect();
    let test = "three_level_contrast_se_matches_the_fixture";
    let unit = "design_based.generalized_propensity_aipw";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "three_levels_two_covariates", interval: "none" },
        LEVEL,
    )
    .labelled("fixed_fold")
    .measures("capability", unit)
    .for_product("estimate.generalized_propensity_aipw.se.2");
    let construction = Construction {
        query: "MultiLevelContrast".into(),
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
    };
    let scope = ScopeFacts {
        row_count: u64::try_from(outcome.len()).unwrap(),
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(1, |_| -> Vec<f64> {
        contrasts
            .iter()
            .map(|(active, control, _)| {
                MultiLevelTreatment::evaluate(
                    &MultiLevelTreatmentRequest {
                        outcome: outcome.clone(),
                        treatment: treatment.clone(),
                        adjustment: adjustment.clone(),
                        spec: MultiLevelSpecWire {
                            target: MultiLevelTargetWire::FullPopulation,
                            active: *active,
                            control: *control,
                            levels: Some(levels.clone()),
                            folds: Some(folds),
                            seed: 11,
                        },
                    },
                    &ExecutionContext::for_tests(11),
                )
                .unwrap()
                .se_analytic
            })
            .collect()
    }) {
        let expected: Vec<f64> = contrasts.iter().map(|(_, _, se)| *se).collect();
        let matched = returned.len() == expected.len()
            && returned
                .iter()
                .zip(&expected)
                .all(|(got, want)| (got - want).abs() <= 1e-5 * want.abs().max(1e-9));
        assert!(matched, "fixed fold standard errors: {returned:?} vs {expected:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("within_1e-5_relative_of_the_fixed_fold_influence_se");
}

const N: usize = 600;

fn stream(seed: u64) -> CausalRng {
    ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 1)
}

fn named(columns: &[(&str, &Vec<f64>)]) -> TabularData {
    let borrowed: Vec<(&str, &[f64])> =
        columns.iter().map(|(name, values)| (*name, values.as_slice())).collect();
    TabularData::from_f64_columns(borrowed).unwrap()
}

fn id(data: &TabularData, name: &str) -> VariableId {
    data.schema().id_of(name).unwrap()
}

struct Fixture {
    t: Vec<f64>,
    y: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    /// Exact combination `2a - 3b + 1` of the others.
    c: Vec<f64>,
}

/// Binary treatment driven by `a`, outcome linear in `t`, `a`, `b` plus noise; `c` is an exact
/// linear function of `a` and `b`.
fn fixture(seed: u64) -> Fixture {
    let mut rng = stream(seed);
    let a: Vec<f64> = (0..N).map(|_| standard_normal(&mut rng)).collect();
    let b: Vec<f64> = (0..N).map(|_| standard_normal(&mut rng)).collect();
    let c: Vec<f64> = a.iter().zip(&b).map(|(x, z)| 2.0 * x - 3.0 * z + 1.0).collect();
    let t: Vec<f64> = a
        .iter()
        .map(|x| {
            let p = 1.0 / (1.0 + (-0.8 * x).exp());
            f64::from(rng.next_f64() < p)
        })
        .collect();
    let y: Vec<f64> =
        (0..N).map(|i| 1.5 * t[i] + a[i] + 0.5 * b[i] + 0.3 * standard_normal(&mut rng)).collect();
    Fixture { t, y, a, b, c }
}

fn policy(order: ColumnPriority) -> RankDropPolicy {
    RankDropPolicy { priority: order }
}

/// Coverage of the effect `1.5` by the cross-fitted AIPW estimate on the reduced adjustment set.
///
/// Design: the [`fixture`] law at `N = 600` rows (`t` is Bernoulli with logit `0.8 a`, `y = 1.5 t
/// + a + 0.5 b + 0.3 e`), reduced from `{a, b, c}` to `{a, b}` by the default priority. The
/// effect is constant and the outcome mean is linear in the kept columns, so the estimator's
/// asymptotic variance is the semiparametric efficiency bound
/// `sigma^2 E[1 / (e (1 - e))] / N` with `sigma = 0.3` and propensity `e = logistic(0.8 a)`;
/// `1 / (e (1 - e)) = 2 + exp(0.8 a) + exp(-0.8 a)` with `E exp(+-0.8 a) = exp(0.32)` for
/// `a ~ N(0, 1)`. The band `estimate +- 1.96 * se_design` is scored against `1.5` at level `0.95`.
#[doc = "antecedent-measurement-group 2585 once"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn aipw_on_the_reduced_adjustment_set_covers_the_effect_l95() {
    let rows = f64::from(u32::try_from(N).expect("small row count"));
    let design_se = 0.3 * ((2.0 + 2.0 * 0.32_f64.exp()) / rows).sqrt();
    let mut tally = measurement::CoverageTally::new(
        "aipw_on_the_reduced_adjustment_set_covers_the_effect_l95",
        0.95,
    );
    let bands = measurement::map_replicates(measurement::n_sim(), |rep| {
        let f = fixture(measurement::grid_seed(0x4A_0000 + rep));
        let data = named(&[("t", &f.t), ("y", &f.y), ("a", &f.a), ("b", &f.b), ("c", &f.c)]);
        let (ia, ib, ic) = (id(&data, "a"), id(&data, "b"), id(&data, "c"));
        let input = PreflightInput::binary_effect(
            &data,
            id(&data, "t"),
            id(&data, "y"),
            &[ia, ib, ic],
            0.0,
            1.0,
        );
        let result = estimate_with_rank_drop(
            &input,
            &policy(ColumnPriority::AdjustmentOrder),
            EstimatorId::Aipw,
            &ExecutionContext::for_tests(3),
        )
        .ok()?;
        measurement::normal_interval(result.ate, Some(design_se), measurement::Z95)
    });
    for band in bands {
        match band {
            Some(_) => tally.record(band, 1.5),
            None => tally.skip(),
        }
    }
    tally.assert();
}
