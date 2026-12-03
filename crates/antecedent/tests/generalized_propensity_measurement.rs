//! Fixed generalized-propensity contrast.
//!
//! The three-level, two-covariate table is the first case of the fixed-fold
//! reference. Five folds and seed 11 recover that case's full-population
//! effects and level means.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::analysis::multi_level_treatment::{
    AdjustmentColumn, MultiLevelSpecWire, MultiLevelTargetWire, MultiLevelTreatment,
    MultiLevelTreatmentRequest,
};
use antecedent_core::ExecutionContext;
use serde_json::Value;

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
