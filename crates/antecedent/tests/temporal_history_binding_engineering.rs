//! Prepared timestamped histories: the survival projection's columns against hand follow-up
//! times. Column construction only; the compiled survival route is checked end to end by the
//! Python temporal-history tests.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(clippy::float_cmp, reason = "hand values are exact in binary floating point")]

use antecedent::analysis::temporal_panel::{bind_projection, projection_columns};
use antecedent_data::TabularData;
use serde_json::{Value, json};

fn column(columns: &Value, name: &str) -> Vec<f64> {
    columns["columns"].as_array().unwrap().iter().find(|c| c[0] == name).unwrap()[1]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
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
    let raw = json!({"source_snapshot":"trial","time_origin":0,"cutoff":16,"opportunities":opportunities,"events":events});
    let spec = json!({"kind":"survival","period":0,"event":"death"});
    let columns = projection_columns(&raw, &spec).unwrap();
    let (assignment, duration, event) =
        (column(&columns, "assignment"), column(&columns, "duration"), column(&columns, "event"));
    assert_eq!(assignment, [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(duration, [1.0, 2.0, 2.0, 4.0]);
    assert_eq!(event, [1.0, 0.0, 1.0, 0.0]);
    // The horizon a survival query may bind is the longest recorded follow-up (t1, event
    // free through its window end 14: 4), not the distance from the decision to the cutoff 16.
    let table = TabularData::from_f64_columns([
        ("assignment", assignment.as_slice()),
        ("duration", duration.as_slice()),
        ("event", event.as_slice()),
    ])
    .unwrap();
    let lineage = bind_projection(&raw, &spec, &table).unwrap();
    let declaration: Value = serde_json::from_str(lineage.declaration.as_deref().unwrap()).unwrap();
    assert_eq!(declaration["survival"]["max_follow_up"], json!(4));
}
