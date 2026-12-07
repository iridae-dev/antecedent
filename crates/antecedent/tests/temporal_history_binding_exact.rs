//! Prepared timestamped histories against hand-computed values: retention-weighted regime
//! value, survival follow-up columns and the compiler's refusal of altered observation processes.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(clippy::float_cmp, reason = "hand values are exact in binary floating point")]

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::temporal_panel::{
    bind_projection, longitudinal_histories, projection_columns,
};
use antecedent_core::{
    CausalQuery, ExecutionContext, LongitudinalRegimeMethod, LongitudinalRegimeQuery, VariableId,
};
use antecedent_data::TabularData;
use serde_json::{Value, json};

/// Four units, one period, assignment probability 0.5 and declared retention 0.5;
/// u3 is censored, u4 is not treated.
fn small_panel() -> Value {
    let mut opportunities = Vec::new();
    let mut events = Vec::new();
    for (unit, action, outcome, censor) in [
        ("u1", 1, Some(4.0), None),
        ("u2", 1, Some(2.0), None),
        ("u3", 1, None, Some(15)),
        ("u4", 0, Some(10.0), None),
    ] {
        opportunities.push(json!({"unit_id":unit,"period":0,"decision_time":10,"outcome_end":20,"eligible":true,"alternatives":[0,1]}));
        events.push(json!({"event_id":format!("{unit}-a"),"unit_id":unit,"period":0,"time":10,"kind":"assignment","value":action,"name":"","probability_one":0.5}));
        events.push(json!({"event_id":format!("{unit}-r"),"unit_id":unit,"period":0,"time":10,"kind":"retention","value":0.5,"name":""}));
        if let Some(y) = outcome {
            events.push(json!({"event_id":format!("{unit}-y"),"unit_id":unit,"period":0,"time":20,"kind":"outcome","value":y,"name":"y"}));
        }
        if let Some(time) = censor {
            events.push(json!({"event_id":format!("{unit}-c"),"unit_id":unit,"period":0,"time":time,"kind":"censor","value":true,"name":""}));
        }
    }
    json!({"source_snapshot":"cohort","time_origin":0,"cutoff":20,"opportunities":opportunities,"events":events})
}

fn column(columns: &Value, name: &str) -> Vec<f64> {
    columns["columns"].as_array().unwrap().iter().find(|c| c[0] == name).unwrap()[1]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

fn regime_query(observed: [bool; 4], censoring: f64) -> LongitudinalRegimeQuery {
    LongitudinalRegimeQuery {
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
        treatment_history: Arc::from([true, true, true, false]),
        regime_actions: Arc::from([true; 4]),
        treatment_probabilities: Arc::from([0.5; 4]),
        censoring_probabilities: Arc::from([censoring; 4]),
        outcome_observed: Arc::from(observed),
        subject_ids: Arc::from(["u1", "u2", "u3", "u4"].map(Arc::<str>::from)),
        fold_ids: Arc::from([0; 4]),
        excluded_fold_predictions: false,
        probabilities_known_by_design: true,
        minimum_probability: 0.01,
        rule_id: None,
        rule_version: None,
        rule_provenance: None,
    }
}

fn bound_table(raw: &Value, spec: &Value) -> TabularData {
    let columns = projection_columns(raw, spec).unwrap();
    let assignment = column(&columns, "assignment");
    let outcome = column(&columns, "y");
    let table = TabularData::from_f64_columns([
        ("assignment", assignment.as_slice()),
        ("y", outcome.as_slice()),
    ])
    .unwrap();
    let lineage = bind_projection(raw, spec, &table).unwrap();
    table.with_preparation_lineage(lineage)
}

#[test]
fn retention_weighted_regime_value_equals_the_hand_value_and_refuses_altered_observation() {
    let raw = small_panel();
    let histories = longitudinal_histories(&raw, "y").unwrap();
    assert_eq!(
        histories["outcome_status"],
        json!(["observed", "observed", "censored", "observed"])
    );
    assert_eq!(histories["censoring_probabilities"], json!([0.5, 0.5, 0.5, 0.5]));
    let spec = json!({"kind":"longitudinal","period":0,"outcome":"y","covariates":[]});
    let data = bound_table(&raw, &spec);
    let ctx = ExecutionContext::for_tests(11);
    let observed = [true, true, false, true];
    let result = Study::tabular(data.clone())
        .query(CausalQuery::LongitudinalRegime(regime_query(observed, 0.5)))
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap()
        .estimate(&data, &ctx)
        .unwrap();
    // u1 and u2 follow the regime and are observed, each weighted 1 / (0.5 * 0.5):
    // (4 + 2) * 4 / 4 units = 6.
    assert_eq!(result.longitudinal_regime().unwrap().value, 6.0);

    for altered in [regime_query([true; 4], 0.5), regime_query(observed, 1.0)] {
        let error = Study::tabular(data.clone())
            .query(CausalQuery::LongitudinalRegime(altered))
            .build()
            .unwrap()
            .prepare(&ctx)
            .err()
            .expect("an altered observation process must refuse");
        assert!(error.to_string().contains("do not match"), "{error}");
    }
}

#[test]
fn exact_cell_retention_recovers_the_known_truth_where_complete_cases_are_biased() {
    // y = 1 + 2A + 3L with symmetric noise; retention 0.9 for L = 1 and 0.3 for L = 0, in cells of
    // 100 units that keep exactly 90 and 30. Truth E[Y(1)] = 4.5.
    let mut opportunities = Vec::new();
    let mut events = Vec::new();
    for level in [1_u32, 0] {
        for action in [0_u32, 1] {
            for index in 0..100_u32 {
                let unit = format!("L{level}A{action}-{index:03}");
                let retained = index < if level == 1 { 90 } else { 30 };
                opportunities.push(json!({"unit_id":unit,"period":0,"decision_time":10,"outcome_end":20,"eligible":true,"alternatives":[0,1]}));
                events.push(json!({"event_id":format!("{unit}-a"),"unit_id":unit,"period":0,"time":10,"kind":"assignment","value":action,"name":"","probability_one":0.5}));
                events.push(json!({"event_id":format!("{unit}-r"),"unit_id":unit,"period":0,"time":10,"kind":"retention","value":if level == 1 {0.9} else {0.3},"name":""}));
                if retained {
                    let noise = if index % 2 == 1 { 0.5 } else { -0.5 };
                    let y = 1.0 + 2.0 * f64::from(action) + 3.0 * f64::from(level) + noise;
                    events.push(json!({"event_id":format!("{unit}-y"),"unit_id":unit,"period":0,"time":20,"kind":"outcome","value":y,"name":"y"}));
                } else {
                    events.push(json!({"event_id":format!("{unit}-c"),"unit_id":unit,"period":0,"time":15,"kind":"censor","value":true,"name":""}));
                }
            }
        }
    }
    let raw = json!({"source_snapshot":"cohort","time_origin":0,"cutoff":20,"opportunities":opportunities,"events":events});
    let histories = longitudinal_histories(&raw, "y").unwrap();
    let ids: Vec<Arc<str>> = histories["subject_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| Arc::from(v.as_str().unwrap()))
        .collect();
    let flags = |key: &str| -> Vec<bool> {
        histories[key].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect()
    };
    let numbers = |key: &str| -> Vec<f64> {
        histories[key].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
    };
    let n = ids.len();
    let spec = json!({"kind":"longitudinal","period":0,"outcome":"y","covariates":[]});
    let data = bound_table(&raw, &spec);
    let mut q = regime_query([true; 4], 0.5);
    q.treatment_history = flags("actions").into();
    q.regime_actions = vec![true; n].into();
    q.treatment_probabilities = numbers("probabilities").into();
    q.censoring_probabilities = numbers("censoring_probabilities").into();
    q.outcome_observed = flags("outcome_observed").into();
    q.subject_ids = ids.into();
    q.fold_ids = vec![0; n].into();
    let ctx = ExecutionContext::for_tests(12);
    let result = Study::tabular(data.clone())
        .query(CausalQuery::LongitudinalRegime(q.clone()))
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap()
        .estimate(&data, &ctx)
        .unwrap();
    let weighted = result.longitudinal_regime().unwrap().value;
    assert!((weighted - 4.5).abs() < 1e-9, "{weighted}");
    // Complete-case mean of the observed treated outcomes: (90 * 6 + 30 * 3) / 120.
    let outcomes = numbers("outcomes");
    let treated: Vec<f64> = (0..n)
        .filter(|&i| q.treatment_history[i] && q.outcome_observed[i])
        .map(|i| outcomes[i])
        .collect();
    let complete_case = treated.iter().sum::<f64>() / treated.len() as f64;
    assert!((complete_case - 5.25).abs() < 1e-9 && (complete_case - 4.5).abs() > 0.5);
}

#[test]
fn survival_projection_columns_are_the_hand_follow_up_times() {
    // Control (1,event) (2,censored); treated (2,event) (4,event-free through the window end 14).
    let mut opportunities = Vec::new();
    let mut events = Vec::new();
    for (unit, arm, stop, kind) in [
        ("c0", 0, Some(11), "outcome"),
        ("c1", 0, Some(12), "censor"),
        ("t0", 1, Some(12), "outcome"),
        ("t1", 1, None, ""),
    ] {
        opportunities.push(json!({"unit_id":unit,"period":0,"decision_time":10,"outcome_end":14,"eligible":true,"alternatives":[0,1]}));
        events.push(json!({"event_id":format!("{unit}-a"),"unit_id":unit,"period":0,"time":10,"kind":"assignment","value":arm,"name":""}));
        if let Some(time) = stop {
            let (value, name) =
                if kind == "outcome" { (json!(1), "death") } else { (json!(true), "") };
            events.push(json!({"event_id":format!("{unit}-e"),"unit_id":unit,"period":0,"time":time,"kind":kind,"value":value,"name":name}));
        }
    }
    let raw = json!({"source_snapshot":"trial","time_origin":0,"cutoff":14,"opportunities":opportunities,"events":events});
    let columns =
        projection_columns(&raw, &json!({"kind":"survival","period":0,"event":"death"})).unwrap();
    assert_eq!(column(&columns, "assignment"), [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(column(&columns, "duration"), [1.0, 2.0, 2.0, 4.0]);
    assert_eq!(column(&columns, "event"), [1.0, 0.0, 1.0, 0.0]);
}
