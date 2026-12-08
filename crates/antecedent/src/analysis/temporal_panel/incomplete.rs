//! Incomplete longitudinal histories and further native projections of a checked
//! event preparation: survival follow-up and two-decision contrasts.
//!
//! Preparation semantics only: nothing here estimates an effect or grants support.
// SPDX-License-Identifier: MIT OR Apache-2.0
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Subject-major histories derived from a checked preparation.
///
/// Periods after a subject is censored carry placeholder actions, probabilities and
/// retention that no estimator reads, because that subject's outcome is unobserved.
pub(super) struct Histories {
    pub(super) periods: usize,
    pub(super) subjects: Vec<String>,
    pub(super) actions: Vec<bool>,
    pub(super) probabilities: Vec<f64>,
    pub(super) retention: Vec<f64>,
    pub(super) observation: Vec<bool>,
    pub(super) observed: Vec<bool>,
    pub(super) outcomes: Vec<f64>,
    pub(super) outcome_status: Vec<&'static str>,
    pub(super) action_status: Vec<&'static str>,
    pub(super) excluded: Vec<(String, &'static str)>,
}

fn exact(value: i64) -> Result<f64, String> {
    if value.unsigned_abs() > (1_u64 << 53) {
        return Err("time cannot be represented exactly".into());
    }
    #[allow(clippy::cast_precision_loss, reason = "the magnitude is checked above")]
    Ok(value as f64)
}

/// Derive complete or incomplete subject histories for the terminal `outcome`.
///
/// Eligibility must be fixed by baseline information, irregular times need a declared
/// grid, and a subject censored or missing its terminal outcome needs a declared
/// retention probability at every decision it was at risk of being lost.
#[allow(
    clippy::too_many_lines,
    reason = "One sequential per-unit history construction that shares its output buffers across every status rule."
)]
pub(super) fn histories(
    prepared: &Value,
    outcome: &str,
    known_probabilities: bool,
) -> Result<Histories, String> {
    let rows = prepared["rows"].as_array().ok_or("invalid prepared rows")?;
    let mut by_unit: BTreeMap<&str, Vec<&Value>> = BTreeMap::new();
    for row in rows {
        let unit = row["opportunity"]["unit_id"].as_str().ok_or("invalid prepared unit")?;
        by_unit.entry(unit).or_default().push(row);
    }
    let last_eligible = rows
        .iter()
        .filter(|row| row["opportunity"]["eligible"] == true)
        .filter_map(|row| row["opportunity"]["period"].as_u64())
        .max()
        .ok_or("no eligible units")?;
    let periods = usize::try_from(last_eligible).map_err(|_| "invalid period")? + 1;
    let declared = rows.iter().any(|row| !row["retention"].is_null());
    let grid = prepared["period_grid"].is_object();
    let mut out = Histories {
        periods,
        subjects: Vec::new(),
        actions: Vec::new(),
        probabilities: Vec::new(),
        retention: Vec::new(),
        observation: Vec::new(),
        observed: Vec::new(),
        outcomes: Vec::new(),
        outcome_status: Vec::new(),
        action_status: Vec::new(),
        excluded: Vec::new(),
    };
    let mut irregular = false;
    let mut nominal: Vec<Option<(i64, i64)>> = vec![None; periods];
    for (unit, unit_rows) in &by_unit {
        let eligible = |row: &&Value| row["opportunity"]["eligible"] == true;
        if !unit_rows.iter().any(eligible) {
            out.excluded.push(((*unit).to_owned(), "ineligible at every period"));
            continue;
        }
        if !unit_rows.iter().all(eligible) {
            let first = unit_rows[0]["opportunity"]["decision_time"]
                .as_i64()
                .ok_or("invalid prepared decision")?;
            let baseline = unit_rows.iter().filter(|row| !eligible(row)).all(|row| {
                row["opportunity"]["eligibility_determined_at"]
                    .as_i64()
                    .is_some_and(|time| time <= first)
            });
            if !baseline {
                return Err("eligibility changes over time use post-baseline information: \
                            declare eligibility_determined_at no later than the unit's first \
                            decision, or keep eligibility fixed"
                    .into());
            }
            out.excluded.push((
                (*unit).to_owned(),
                "eligibility fixed by baseline information excludes the unit from the target \
                 population",
            ));
            continue;
        }
        if unit_rows.len() != periods
            || unit_rows
                .iter()
                .enumerate()
                .any(|(t, row)| row["opportunity"]["period"].as_u64() != u64::try_from(t).ok())
        {
            return Err("eligible histories must share contiguous periods from zero".into());
        }
        for (t, row) in unit_rows.iter().enumerate() {
            let times = (
                row["opportunity"]["decision_time"].as_i64().ok_or("invalid prepared decision")?,
                row["opportunity"]["outcome_end"].as_i64().ok_or("invalid prepared window")?,
            );
            match nominal[t] {
                None => nominal[t] = Some(times),
                Some(first) if first != times => irregular = true,
                Some(_) => {}
            }
        }
        let censor_at = unit_rows.iter().position(|row| row["censored"] == true);
        if let Some(at) = censor_at {
            for later in &unit_rows[at + 1..] {
                if !later["assignment"].is_null()
                    || !later["delivery"].is_null()
                    || !later["retention"].is_null()
                    || later["censored"] == true
                    || later["outcomes"].as_array().is_some_and(|values| !values.is_empty())
                {
                    return Err("events are recorded after censoring".into());
                }
            }
        }
        let last = unit_rows[periods - 1];
        let terminal = last["outcomes"]
            .as_array()
            .and_then(|values| values.iter().find(|value| value[0].as_str() == Some(outcome)))
            .and_then(|value| value[1].as_f64());
        let status = if terminal.is_some() {
            "observed"
        } else if censor_at.is_some() {
            "censored"
        } else if last["window_complete"] != true {
            return Err("terminal outcome is pending: its window extends past the cutoff".into());
        } else {
            "unobserved"
        };
        if status != "observed" && !declared {
            return Err("terminal outcome is unobserved or censored: informative censoring \
                        requires a declared retention model at every decision"
                .into());
        }
        let through = censor_at.unwrap_or(periods - 1);
        for (t, row) in unit_rows.iter().enumerate() {
            if t > through {
                out.actions.push(false);
                out.probabilities.push(0.5);
                out.retention.push(1.0);
                out.observation.push(false);
                out.action_status.push("after_censoring");
                continue;
            }
            let assigned = &row["assignment"];
            let action = match assigned.as_i64() {
                Some(0) => false,
                Some(1) => true,
                _ if assigned.is_null() => {
                    return Err("complete assignments and known probabilities are required: an \
                                eligible opportunity before censoring has no recorded action \
                                (declare no action as assignment 0)"
                        .into());
                }
                _ => return Err("longitudinal inputs require binary integer assignments".into()),
            };
            let probability = match row["probability_one"].as_f64().filter(|p| p.is_finite()) {
                Some(p) => p,
                None if known_probabilities => {
                    return Err("complete assignments and known probabilities are required".into());
                }
                None => 0.5,
            };
            let retention = if declared {
                row["retention"].as_f64().ok_or(
                    "the censoring model must declare retention at every decision before censoring",
                )?
            } else {
                1.0
            };
            out.actions.push(action);
            out.probabilities.push(probability);
            out.retention.push(retention);
            out.observation.push(true);
            out.action_status.push(if action {
                match row["delivery"].as_bool() {
                    Some(true) => "delivered",
                    Some(false) => "failed_delivery",
                    None => "delivery_unrecorded",
                }
            } else {
                "no_action"
            });
        }
        out.subjects.push((*unit).to_owned());
        out.observed.push(terminal.is_some());
        out.outcomes.push(terminal.unwrap_or(0.0));
        out.outcome_status.push(status);
    }
    if out.subjects.is_empty() {
        return Err("no eligible units".into());
    }
    // Complete histories never depend on timing. A grid is required only where censoring,
    // retention, unobserved outcomes or changing eligibility make the timing matter.
    let incomplete = declared
        || !out.excluded.is_empty()
        || out.outcome_status.iter().any(|status| *status != "observed");
    if irregular && incomplete && !grid {
        return Err("irregular observation times require a declared period_grid".into());
    }
    Ok(out)
}

impl Histories {
    /// Digests of the realized histories and of the declared observation process.
    pub(super) fn binding(&self) -> Result<Value, String> {
        let history = antecedent_io::longitudinal_history_digest(
            self.periods,
            &self.subjects,
            &self.actions,
            &self.probabilities,
        )
        .map_err(|e| e.to_string())?;
        let observation = antecedent_io::longitudinal_observation_digest(
            self.periods,
            &self.subjects,
            &self.retention,
            &self.observed,
            None,
        )
        .map_err(|e| e.to_string())?;
        let observation_history = antecedent_io::longitudinal_observation_digest(
            self.periods,
            &self.subjects,
            &self.retention,
            &self.observed,
            Some(&self.observation),
        )
        .map_err(|e| e.to_string())?;
        Ok(
            json!({"periods":self.periods,"history_digest":history,"observation_digest":observation,"observation_history_digest":observation_history}),
        )
    }

    /// The arrays a longitudinal query reads, with per-history statuses.
    pub(super) fn to_value(&self) -> Value {
        json!({
            "periods": self.periods,
            "subject_ids": self.subjects,
            "actions": self.actions,
            "probabilities": self.probabilities,
            "censoring_probabilities": self.retention,
            "observation_history": self.observation,
            "outcome_observed": self.observed,
            "outcomes": self.outcomes,
            "outcome_status": self.outcome_status,
            "action_status": self.action_status,
            "excluded_units": self.excluded.iter().map(|(unit, reason)| json!({"unit_id":unit,"reason":reason})).collect::<Vec<_>>(),
        })
    }
}

/// Subject-major histories of a checked preparation, as a JSON value.
/// # Errors
/// Irregular times without a grid, post-baseline eligibility, undeclared censoring,
/// pending outcomes, missing actions or probabilities.
pub fn longitudinal_histories(request: &Value, outcome: &str) -> Result<Value, String> {
    let prepared = super::prepare(request)?;
    Ok(histories(&prepared, outcome, true)?.to_value())
}

struct Projection {
    columns: Vec<(String, Vec<f64>)>,
    declaration: Value,
}

fn names(value: &Value) -> Result<Vec<String>, String> {
    value
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .map(|name| name.as_str().map(str::to_owned).ok_or_else(|| "names must be strings".into()))
        .collect()
}

fn number(row: &Value, section: &str, name: &str) -> Option<f64> {
    row[section]
        .as_array()
        .and_then(|values| values.iter().find(|value| value[0].as_str() == Some(name)))
        .and_then(|value| value[1].as_f64())
}

/// Event times keyed by unit, time, kind and detail.
type EventTimes = BTreeMap<(String, i64, String, String), i64>;

fn times(prepared: &Value) -> Result<EventTimes, String> {
    let mut found = BTreeMap::new();
    for event in prepared["events"].as_array().ok_or("invalid prepared events")? {
        found.insert(
            (
                event["unit_id"].as_str().ok_or("invalid event unit")?.to_owned(),
                event["period"].as_i64().ok_or("invalid event period")?,
                event["kind"].as_str().ok_or("invalid event kind")?.to_owned(),
                event["name"].as_str().ok_or("invalid event name")?.to_owned(),
            ),
            event["time"].as_i64().ok_or("invalid event time")?,
        );
    }
    Ok(found)
}

fn distinct(columns: &[&str]) -> Result<(), String> {
    let unique: std::collections::BTreeSet<_> = columns.iter().collect();
    if unique.len() != columns.len() || columns.iter().any(|name| name.trim().is_empty()) {
        return Err("projected column names must be distinct and non-empty".into());
    }
    Ok(())
}

fn longitudinal(raw: &Value, prepared: &Value, spec: &Value) -> Result<Projection, String> {
    let last = spec["period"].as_i64().ok_or("projection period must be an integer")?;
    let outcome = spec["outcome"].as_str().ok_or("projection outcome must be a string")?;
    let covariates = names(&spec["covariates"])?;
    let mut all = vec!["assignment", outcome];
    all.extend(covariates.iter().map(String::as_str));
    distinct(&all)?;
    let periods = usize::try_from(last.checked_add(1).ok_or("period overflow")?)
        .map_err(|_| "invalid period")?;
    let h = histories(prepared, outcome, true)?;
    if h.periods != periods {
        return Err("longitudinal histories do not span the requested periods".into());
    }
    let rows = prepared["rows"].as_array().ok_or("invalid prepared rows")?;
    let mut selected = Vec::with_capacity(h.subjects.len());
    for unit in &h.subjects {
        selected.push(
            rows.iter()
                .find(|row| {
                    row["opportunity"]["unit_id"].as_str() == Some(unit.as_str())
                        && row["opportunity"]["period"].as_i64() == Some(last)
                })
                .ok_or("prepared projection row mismatch")?,
        );
    }
    let mut columns: Vec<(String, Vec<f64>)> =
        all.iter().map(|name| ((*name).to_owned(), Vec::new())).collect();
    for (i, row) in selected.iter().enumerate() {
        let cell = i * periods + periods - 1;
        columns[0].1.push(if h.action_status[cell] == "after_censoring" {
            0.0
        } else {
            f64::from(u8::from(h.actions[cell]))
        });
        columns[1].1.push(h.outcomes[i]);
        for (k, name) in covariates.iter().enumerate() {
            columns[2 + k].1.push(
                number(row, "covariates", name)
                    .ok_or("covariates must be observed for every projected unit")?,
            );
        }
    }
    let baseline = super::baseline_before_first_decision(prepared, &selected, &covariates, last)?;
    let count = |status: &str| h.outcome_status.iter().filter(|s| **s == status).count();
    let declaration = json!({
        "kind":"temporal_panel.v1","time_origin":raw["time_origin"],"cutoff":raw["cutoff"],
        "period":last,"outcome":outcome,"covariates":covariates,
        "baseline_before_first_decision":baseline,"longitudinal":h.binding()?,
        "history_status":{"observed":count("observed"),"censored":count("censored"),"unobserved":count("unobserved"),"excluded_units":h.excluded.len()},
    });
    Ok(Projection { columns, declaration })
}

fn survival(raw: &Value, prepared: &Value, spec: &Value) -> Result<Projection, String> {
    let period = spec["period"].as_i64().ok_or("projection period must be an integer")?;
    let event = spec["event"].as_str().ok_or("projection event must be a string")?;
    if event.trim().is_empty() {
        return Err("projection event must be a non-empty name".into());
    }
    let cutoff = raw["cutoff"].as_i64().ok_or("cutoff must be an integer")?;
    let moments = times(prepared)?;
    let rows = prepared["rows"].as_array().ok_or("invalid prepared rows")?;
    let (mut treatment, mut duration, mut cause) = (Vec::new(), Vec::new(), Vec::new());
    let mut limit = i64::MIN;
    for row in rows.iter().filter(|row| {
        row["opportunity"]["eligible"] == true
            && row["opportunity"]["period"].as_i64() == Some(period)
    }) {
        let unit = row["opportunity"]["unit_id"].as_str().ok_or("invalid prepared unit")?;
        let decision = row["opportunity"]["decision_time"].as_i64().ok_or("invalid decision")?;
        let end = row["opportunity"]["outcome_end"].as_i64().ok_or("invalid window")?;
        treatment.push(match row["assignment"].as_i64() {
            Some(0) => 0.0,
            Some(1) => 1.0,
            _ => return Err("survival studies require a recorded binary integer assignment".into()),
        });
        let key =
            |kind: &str, name: &str| (unit.to_owned(), period, kind.to_owned(), name.to_owned());
        let (stop, code) = if let Some(time) = moments.get(&key("outcome", event)) {
            let code = number(row, "outcomes", event).ok_or("invalid event outcome")?;
            if code.fract() != 0.0 || code < 1.0 {
                return Err("the event outcome must be a positive integer cause code".into());
            }
            (*time, code)
        } else if let Some(time) = moments.get(&key("censor", "")) {
            (*time, 0.0)
        } else {
            // No event and no censoring record: follow-up is event free through the
            // end of the window or, for a window open at the cutoff, through the cutoff.
            (end.min(cutoff), 0.0)
        };
        if stop <= decision {
            return Err(
                "every unit needs follow-up after its decision and before the cutoff".into()
            );
        }
        let follow_up =
            stop.checked_sub(decision).ok_or("follow-up time cannot be represented exactly")?;
        duration.push(exact(follow_up)?);
        cause.push(code);
        // The longest follow-up actually recorded, never the distance to the cutoff: a
        // horizon past every unit's stop time has no observed risk set.
        limit = limit.max(follow_up);
    }
    if treatment.is_empty() {
        return Err("no eligible units at the requested period".into());
    }
    let declaration = json!({
        "kind":"temporal_panel.v1","time_origin":raw["time_origin"],"cutoff":cutoff,
        "period":period,"outcome":event,"covariates":[],"baseline_before_first_decision":[],
        "survival":{"period":period,"event_name":event,"treatment_column":"assignment","duration_column":"duration","event_column":"event","max_follow_up":limit},
    });
    Ok(Projection {
        columns: vec![
            ("assignment".into(), treatment),
            ("duration".into(), duration),
            ("event".into(), cause),
        ],
        declaration,
    })
}

fn sequential(raw: &Value, prepared: &Value, spec: &Value) -> Result<Projection, String> {
    let outcome = spec["outcome"].as_str().ok_or("projection outcome must be a string")?;
    let baseline = names(&spec["baseline"])?;
    let intermediate = names(&spec["intermediate"])?;
    let mut all = vec!["first_assignment", "second_assignment", outcome];
    all.extend(baseline.iter().map(String::as_str));
    all.extend(intermediate.iter().map(String::as_str));
    distinct(&all)?;
    let h = histories(prepared, outcome, false)?;
    if h.periods != 2 {
        return Err("a sequential contrast needs exactly two decisions per unit".into());
    }
    if h.outcome_status.iter().any(|status| *status != "observed") {
        return Err("a sequential contrast requires complete uncensored histories".into());
    }
    let moments = times(prepared)?;
    let rows = prepared["rows"].as_array().ok_or("invalid prepared rows")?;
    let mut columns: Vec<(String, Vec<f64>)> =
        all.iter().map(|name| ((*name).to_owned(), Vec::new())).collect();
    for (i, unit) in h.subjects.iter().enumerate() {
        let row = |period: i64| {
            rows.iter()
                .find(|row| {
                    row["opportunity"]["unit_id"].as_str() == Some(unit.as_str())
                        && row["opportunity"]["period"].as_i64() == Some(period)
                })
                .ok_or("prepared projection row mismatch")
        };
        let (first_row, second_row) = (row(0)?, row(1)?);
        let first_decision =
            first_row["opportunity"]["decision_time"].as_i64().ok_or("invalid decision")?;
        columns[0].1.push(f64::from(u8::from(h.actions[2 * i])));
        columns[1].1.push(f64::from(u8::from(h.actions[2 * i + 1])));
        columns[2].1.push(h.outcomes[i]);
        for (k, name) in baseline.iter().enumerate() {
            let value = number(first_row, "covariates", name)
                .ok_or("baseline covariates must be observed before the first decision")?;
            columns[3 + k].1.push(value);
        }
        for (k, name) in intermediate.iter().enumerate() {
            let at = moments.get(&(unit.clone(), 1, "covariate".into(), name.clone()));
            if at.is_none_or(|time| *time <= first_decision) {
                return Err("intermediate covariates must be observed after the first decision \
                            and before the second"
                    .into());
            }
            let value = number(second_row, "covariates", name)
                .ok_or("intermediate covariates must be observed for every unit")?;
            columns[3 + baseline.len() + k].1.push(value);
        }
    }
    let mut covariates = baseline.clone();
    covariates.extend(intermediate.iter().cloned());
    let declaration = json!({
        "kind":"temporal_panel.v1","time_origin":raw["time_origin"],"cutoff":raw["cutoff"],
        "period":1,"outcome":outcome,"covariates":covariates,
        "baseline_before_first_decision":baseline,
        "sequential":{"first_column":"first_assignment","second_column":"second_assignment","baseline":baseline,"intermediate":intermediate},
    });
    Ok(Projection { columns, declaration })
}

fn project(raw: &Value, prepared: &Value, spec: &Value) -> Result<Projection, String> {
    match spec["kind"].as_str() {
        Some("longitudinal") => longitudinal(raw, prepared, spec),
        Some("survival") => survival(raw, prepared, spec),
        Some("sequential") => sequential(raw, prepared, spec),
        _ => Err("unknown temporal projection kind".into()),
    }
}

/// The numeric columns a checked preparation projects for `spec`, in table order.
/// # Errors
/// Invalid preparation or a projection that its histories cannot support.
pub fn projection_columns(raw: &Value, spec: &Value) -> Result<Value, String> {
    let prepared = super::prepare(raw)?;
    let projection = project(raw, &prepared, spec)?;
    Ok(
        json!({"columns": projection.columns.iter().map(|(name, values)| json!([name, values])).collect::<Vec<_>>()}),
    )
}

/// Bind a checked preparation to exactly the projected table, retaining its source
/// snapshot and declaration in the table's identity.
/// # Errors
/// The table's schema or any cell differs from the preparation's projection.
pub fn bind_projection(
    raw: &Value,
    spec: &Value,
    data: &antecedent_data::TabularData,
) -> Result<antecedent_data::preparation_lineage::PreparationLineage, String> {
    use antecedent_core::VariableId;
    use antecedent_data::TableView;
    let prepared = super::prepare(raw)?;
    let projection = project(raw, &prepared, spec)?;
    let rows = projection.columns.first().map_or(0, |(_, values)| values.len());
    if rows == 0 || rows != data.row_count() {
        return Err("prepared projection row mismatch".into());
    }
    if data
        .schema()
        .variables()
        .iter()
        .map(|v| v.name.as_ref())
        .ne(projection.columns.iter().map(|(name, _)| name.as_str()))
    {
        return Err("prepared projection schema mismatch".into());
    }
    for (index, (_, expected)) in projection.columns.iter().enumerate() {
        let id = VariableId::from_raw(u32::try_from(index).map_err(|_| "projection too wide")?);
        if data.float64_values(id).map_err(|e| e.to_string())? != *expected {
            return Err("prepared projection values mismatch".into());
        }
    }
    super::lineage(raw, &prepared, &projection.declaration)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(units: &[(&str, bool)]) -> Value {
        // Two independent units a, b; unit c optionally lost to censoring in period 0.
        let mut opportunities = Vec::new();
        let mut events = Vec::new();
        for (unit, kept) in units {
            opportunities.push(json!({"unit_id":unit,"period":0,"decision_time":10,"outcome_end":20,"eligible":true,"alternatives":[0,1]}));
            events.push(json!({"event_id":format!("{unit}-a"),"unit_id":unit,"period":0,"time":10,"kind":"assignment","value":1,"name":"","probability_one":0.5}));
            events.push(json!({"event_id":format!("{unit}-r"),"unit_id":unit,"period":0,"time":10,"kind":"retention","value":0.5,"name":""}));
            if *kept {
                events.push(json!({"event_id":format!("{unit}-y"),"unit_id":unit,"period":0,"time":20,"kind":"outcome","value":4.0,"name":"y"}));
            } else {
                events.push(json!({"event_id":format!("{unit}-c"),"unit_id":unit,"period":0,"time":15,"kind":"censor","value":true,"name":""}));
            }
        }
        json!({"source_snapshot":"s","time_origin":0,"cutoff":20,"opportunities":opportunities,"events":events})
    }

    #[test]
    fn censored_and_observed_subjects_carry_statuses_and_retention() {
        let prepared = super::super::prepare(&raw(&[("a", true), ("b", false)])).unwrap();
        let h = histories(&prepared, "y", true).unwrap();
        assert_eq!(h.subjects, ["a", "b"]);
        assert_eq!(h.observed, [true, false]);
        assert_eq!(h.outcome_status, ["observed", "censored"]);
        assert_eq!(h.retention, [0.5, 0.5]);
        assert_eq!(h.outcomes, [4.0, 0.0]);
        assert_eq!(h.action_status, ["delivery_unrecorded", "delivery_unrecorded"]);
    }

    #[test]
    fn missing_outcome_without_a_declared_model_is_refused() {
        let mut request = raw(&[("a", true), ("b", false)]);
        let events = request["events"].as_array_mut().unwrap();
        events.retain(|event| event["kind"] != "retention");
        let prepared = super::super::prepare(&request).unwrap();
        let error = histories(&prepared, "y", true).err().unwrap();
        assert!(error.contains("declared retention model"), "{error}");
    }

    #[test]
    fn irregular_times_need_a_declared_grid() {
        let mut request = raw(&[("a", true), ("b", true)]);
        request["opportunities"][1]["decision_time"] = json!(12);
        request["events"].as_array_mut().unwrap().iter_mut().for_each(|event| {
            if event["unit_id"] == "b" && event["kind"] != "outcome" {
                event["time"] = json!(12);
            }
        });
        let prepared = super::super::prepare(&request).unwrap();
        let error = histories(&prepared, "y", true).err().unwrap();
        assert!(error.contains("period_grid"), "{error}");
        request["period_grid"] = json!({"decision_times":[10],"outcome_ends":[20],"tolerance":2});
        let prepared = super::super::prepare(&request).unwrap();
        assert!(histories(&prepared, "y", true).is_ok());
        request["period_grid"]["tolerance"] = json!(1);
        assert!(super::super::prepare(&request).is_err());
    }

    #[test]
    fn eligibility_must_not_change_with_post_baseline_information() {
        let mut request = raw(&[("a", true), ("b", true)]);
        request["opportunities"].as_array_mut().unwrap().push(json!({"unit_id":"a","period":1,"decision_time":30,"outcome_end":40,"eligible":false,"alternatives":[0,1]}));
        request["opportunities"].as_array_mut().unwrap().push(json!({"unit_id":"b","period":1,"decision_time":30,"outcome_end":40,"eligible":true,"alternatives":[0,1]}));
        request["cutoff"] = json!(40);
        let prepared = super::super::prepare(&request).unwrap();
        let error = histories(&prepared, "y", true).err().unwrap();
        assert!(error.contains("post-baseline"), "{error}");
        request["opportunities"][2]["eligibility_determined_at"] = json!(9);
        let prepared = super::super::prepare(&request).unwrap();
        // Unit b still lacks a period-one action, so only the eligibility rule is satisfied.
        let error = histories(&prepared, "y", true).err().unwrap();
        assert!(!error.contains("post-baseline"), "{error}");
        request["opportunities"][2]["eligibility_determined_at"] = json!(31);
        assert!(super::super::prepare(&request).is_err());
    }

    #[test]
    fn survival_projection_follows_events_censoring_and_the_cutoff() {
        let request = json!({"source_snapshot":"s","time_origin":0,"cutoff":30,
            "opportunities":[
                {"unit_id":"a","period":0,"decision_time":10,"outcome_end":40,"eligible":true,"alternatives":[0,1]},
                {"unit_id":"b","period":0,"decision_time":10,"outcome_end":40,"eligible":true,"alternatives":[0,1]},
                {"unit_id":"c","period":0,"decision_time":10,"outcome_end":25,"eligible":true,"alternatives":[0,1]}],
            "events":[
                {"event_id":"1","unit_id":"a","period":0,"time":10,"kind":"assignment","value":1,"name":""},
                {"event_id":"2","unit_id":"a","period":0,"time":14,"kind":"outcome","value":1,"name":"death"},
                {"event_id":"3","unit_id":"b","period":0,"time":10,"kind":"assignment","value":0,"name":""},
                {"event_id":"4","unit_id":"b","period":0,"time":18,"kind":"censor","value":true,"name":""},
                {"event_id":"5","unit_id":"c","period":0,"time":10,"kind":"assignment","value":1,"name":""}]});
        let spec = json!({"kind":"survival","period":0,"event":"death"});
        let columns = projection_columns(&request, &spec).unwrap();
        let by_name = |name: &str| {
            columns["columns"].as_array().unwrap().iter().find(|c| c[0] == name).unwrap()[1].clone()
        };
        assert_eq!(by_name("assignment"), json!([1.0, 0.0, 1.0]));
        // a: event at 14; b: censored at 18; c: event free through its window end 25.
        assert_eq!(by_name("duration"), json!([4.0, 8.0, 15.0]));
        assert_eq!(by_name("event"), json!([1.0, 0.0, 0.0]));
        let prepared = super::super::prepare(&request).unwrap();
        let declaration = survival(&request, &prepared, &spec).unwrap().declaration;
        // The longest recorded follow-up (unit c, 15), not the distance from the decision to
        // the cutoff: a horizon past every stop time has no observed risk set.
        assert_eq!(declaration["survival"]["max_follow_up"], 15);
    }

    #[test]
    fn sequential_projection_orders_baseline_and_intermediate_covariates() {
        let mut opportunities = Vec::new();
        let mut events = Vec::new();
        for (unit, first, second) in [("a", 1, 0), ("b", 0, 1)] {
            for (period, decision, action) in [(0, 10, first), (1, 20, second)] {
                opportunities.push(json!({"unit_id":unit,"period":period,"decision_time":decision,"outcome_end":decision+9,"eligible":true,"alternatives":[0,1]}));
                events.push(json!({"event_id":format!("{unit}-a{period}"),"unit_id":unit,"period":period,"time":decision,"kind":"assignment","value":action,"name":""}));
            }
            events.push(json!({"event_id":format!("{unit}-x"),"unit_id":unit,"period":0,"time":9,"kind":"covariate","value":2.0,"name":"age"}));
            events.push(json!({"event_id":format!("{unit}-m"),"unit_id":unit,"period":1,"time":15,"kind":"covariate","value":3.0,"name":"lab"}));
            events.push(json!({"event_id":format!("{unit}-y"),"unit_id":unit,"period":1,"time":29,"kind":"outcome","value":7.0,"name":"y"}));
        }
        let mut request = json!({"source_snapshot":"s","time_origin":0,"cutoff":30,"opportunities":opportunities,"events":events});
        let spec =
            json!({"kind":"sequential","outcome":"y","baseline":["age"],"intermediate":["lab"]});
        let columns = projection_columns(&request, &spec).unwrap();
        let names: Vec<_> = columns["columns"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c[0].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(names, ["first_assignment", "second_assignment", "y", "age", "lab"]);
        assert_eq!(columns["columns"][0][1], json!([1.0, 0.0]));
        assert_eq!(columns["columns"][1][1], json!([0.0, 1.0]));
        // A covariate observed before the first decision is not an intermediate one.
        request["events"].as_array_mut().unwrap().iter_mut().for_each(|event| {
            if event["kind"] == "covariate" && event["name"] == "lab" {
                event["time"] = json!(8);
            }
        });
        let error = projection_columns(&request, &spec).err().unwrap();
        assert!(error.contains("after the first decision"), "{error}");
    }
}
