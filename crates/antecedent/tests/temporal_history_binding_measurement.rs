//! Repeated-sampling coverage of the retention-weighted inverse-probability regime value
//! through a prepared temporal panel table.
//!
//! Each replicate draws independent subjects with a fair binary baseline `L`, a fair-coin
//! decision `A`, declared retention 0.9 when `L = 1` and 0.3 when `L = 0` (retention is drawn
//! at exactly those probabilities) and a terminal outcome `1 + 2A + 3L` plus standard normal
//! noise, recorded only for retained subjects. The events are prepared as a temporal panel,
//! bound to the longitudinal query, and the compiled always-treat value's pointwise 95%
//! interval is scored against `E[Y(1)] = 1 + 2 + 3 / 2 = 4.5`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::temporal_panel::{
    bind_projection, longitudinal_histories, projection_columns,
};
use antecedent::{PreparedStudy, Study, StudyResult};
use antecedent_core::{
    CausalQuery, ExecutionContext, LongitudinalRegimeMethod, LongitudinalRegimeQuery, VariableId,
};
use antecedent_data::TabularData;
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, gaussian, grid_n, map_replicates,
    n_sim, uniform,
};
use common::measurement_bind::{constructions, graphless_publisher};
use serde_json::{Value, json};

const TRUTH: f64 = 4.5;

fn column(columns: &Value, name: &str) -> Vec<f64> {
    columns["columns"].as_array().unwrap().iter().find(|c| c[0] == name).unwrap()[1]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

/// The prepared events of one replicate: one decision per subject at time 10, its declared
/// retention at the decision, and the outcome at 20 or a censor event at 15.
fn draw(subjects: usize, seed: u64) -> Value {
    let mut coin = uniform(seed, 151);
    let mut retention_draw = uniform(seed, 152);
    let mut noise = gaussian(seed ^ 0x4917_0001);
    let mut opportunities = Vec::with_capacity(subjects);
    let mut events = Vec::with_capacity(subjects * 3);
    for i in 0..subjects {
        let unit = format!("s{i:05}");
        let level = coin() < 0.5;
        let action = coin() < 0.5;
        let retention = if level { 0.9 } else { 0.3 };
        let retained = retention_draw() < retention;
        let y = 1.0 + 2.0 * f64::from(action) + 3.0 * f64::from(level) + noise();
        opportunities.push(json!({"unit_id":unit,"period":0,"decision_time":10,"outcome_end":20,"eligible":true,"alternatives":[0,1]}));
        events.push(json!({"event_id":format!("{unit}-a"),"unit_id":unit,"period":0,"time":10,"kind":"assignment","value":u8::from(action),"name":"","probability_one":0.5}));
        events.push(json!({"event_id":format!("{unit}-r"),"unit_id":unit,"period":0,"time":10,"kind":"retention","value":retention,"name":""}));
        if retained {
            events.push(json!({"event_id":format!("{unit}-y"),"unit_id":unit,"period":0,"time":20,"kind":"outcome","value":y,"name":"y"}));
        } else {
            events.push(json!({"event_id":format!("{unit}-c"),"unit_id":unit,"period":0,"time":15,"kind":"censor","value":true,"name":""}));
        }
    }
    json!({"source_snapshot":"cohort","time_origin":0,"cutoff":20,"opportunities":opportunities,"events":events})
}

/// The bound table and the always-treat inverse-probability query over the prepared histories.
fn study(raw: &Value) -> (TabularData, LongitudinalRegimeQuery) {
    let spec = json!({"kind":"longitudinal","period":0,"outcome":"y","covariates":[]});
    let columns = projection_columns(raw, &spec).unwrap();
    let assignment = column(&columns, "assignment");
    let outcome = column(&columns, "y");
    let table = TabularData::from_f64_columns([
        ("assignment", assignment.as_slice()),
        ("y", outcome.as_slice()),
    ])
    .unwrap();
    let lineage = bind_projection(raw, &spec, &table).unwrap();
    let data = table.with_preparation_lineage(lineage);
    let histories = longitudinal_histories(raw, "y").unwrap();
    let flags = |key: &str| -> Arc<[bool]> {
        histories[key].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect()
    };
    let numbers = |key: &str| -> Arc<[f64]> {
        histories[key].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
    };
    let subject_ids: Arc<[Arc<str>]> = histories["subject_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| Arc::from(v.as_str().unwrap()))
        .collect();
    let n = subject_ids.len();
    let query = LongitudinalRegimeQuery {
        calibration_design: None,
        outcome: VariableId::from_raw(1),
        method: LongitudinalRegimeMethod::Ipw,
        period_outcome_predictions: None,
        known_fixed_outcome_predictions: false,
        stabilizing_numerator_probabilities: None,
        q_predictions: None,
        observation_history: None,
        prediction_fold_ids: None,
        periods: 1,
        treatment_history: flags("actions"),
        regime_actions: vec![true; n].into(),
        treatment_probabilities: numbers("probabilities"),
        censoring_probabilities: numbers("censoring_probabilities"),
        outcome_observed: flags("outcome_observed"),
        subject_ids,
        fold_ids: vec![0; n].into(),
        excluded_fold_predictions: false,
        probabilities_known_by_design: true,
        minimum_probability: 0.01,
        rule_id: None,
        rule_version: None,
        rule_provenance: None,
    };
    (data, query)
}

fn run(
    data: &TabularData,
    query: LongitudinalRegimeQuery,
    seed: u64,
) -> (PreparedStudy, StudyResult) {
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(data.clone())
        .query(CausalQuery::LongitudinalRegime(query))
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    let result = prepared.estimate(data, &ctx).unwrap();
    (prepared, result)
}

/// The section interval has a named 95% construction and a returned graphless unit; the
/// generic claim basis leaves its interval fields empty.
fn section_construction(
    mut construction: Construction,
    result: &StudyResult,
) -> Option<Construction> {
    assert_eq!(result.longitudinal_regime()?.uncertainty.as_ref(), "pointwise_subject_score_95");
    construction.unit = Some(graphless_publisher(result)?);
    construction.query = "LongitudinalRegime".into();
    construction.structure = "design".into();
    construction.interval_method = "analytic_se".into();
    construction.se_kind = "subject_score".into();
    construction.reported_level = REPORTED_LEVEL;
    Some(construction)
}

#[doc = "antecedent-measurement-group 2704 grid"]
#[doc = "antecedent-measurement-assay graphless:longitudinal_regime:known_sequential_randomized_declared_retention:retention_weighted_sequential_ipw_scores:pointwise_95_normal_interval ~ cov.longitudinal_regime.randomized_trial.frequentist.analytic_se.l95.retention_weighted_ipw_coverage.v2_validation_not_applicable.declared_retention"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retention_weighted_ipw_coverage() {
    // The interval publishes from 500 subjects, so the base puts the smallest grid point there.
    let subjects = grid_n(1_000);
    let runs = map_replicates(n_sim(), |seed| {
        let seed = seed ^ 0x4917_0000;
        let raw = draw(subjects, seed);
        let (data, query) = study(&raw);
        let (prepared, result) = run(&data, query, seed);
        let bounds = result.longitudinal_regime()?.value_interval_95?;
        let contract = prepared.contract_for_result(&result).ok()?;
        let (construction, scope, _) = constructions(&contract, &result).into_iter().next()?;
        let construction = section_construction(construction, &result)?;
        Some((bounds, construction, scope))
    });
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "retention_weighted_ipw_coverage",
            dgp: "fair_coin_decision_baseline_dependent_declared_retention_additive_gaussian",
            interval: "analytic_se",
        },
        REPORTED_LEVEL,
    )
    .labelled("declared_retention");
    for run in runs {
        if let Some(([lo, hi], construction, scope)) = run {
            tally.bind_validation(&construction, scope, "not_applicable");
            tally.record(Some((lo, hi)), TRUTH);
        } else {
            tally.skip();
        }
    }
    tally.assert();
}
