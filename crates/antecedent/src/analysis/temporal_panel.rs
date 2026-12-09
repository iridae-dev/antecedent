//! Bounded native validation of declared event-to-panel inputs.
//! This is data preparation, not an inference or support claim.
// SPDX-License-Identifier: MIT OR Apache-2.0
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

mod incomplete;
pub use incomplete::{bind_projection, longitudinal_histories, projection_columns};

fn text<'a>(v: &'a Value, field: &str) -> Result<&'a str, String> {
    v.get(field)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty() && s.len() <= 1024)
        .ok_or_else(|| format!("{field} must be a non-empty bounded string"))
}
fn integer(v: &Value, field: &str) -> Result<i64, String> {
    v.get(field)
        .and_then(Value::as_i64)
        .ok_or_else(|| format!("{field} must be a signed 64-bit integer"))
}
fn action(v: &Value) -> bool {
    v.as_i64().is_some() || v.as_str().is_some_and(|s| !s.trim().is_empty() && s.len() <= 1024)
}
fn finite(v: &Value) -> bool {
    v.as_f64().is_some_and(f64::is_finite)
}

/// A declared nominal grid for irregular decision times and outcome windows.
type PeriodGrid = (Vec<i64>, Vec<i64>, u64);

fn period_grid(grid: &Value) -> Result<PeriodGrid, String> {
    let list = |field: &str| -> Result<Vec<i64>, String> {
        grid.get(field)
            .and_then(Value::as_array)
            .ok_or_else(|| format!("period_grid {field} must be a list"))?
            .iter()
            .map(|v| v.as_i64().ok_or_else(|| format!("period_grid {field} must hold integers")))
            .collect()
    };
    let decisions = list("decision_times")?;
    let ends = list("outcome_ends")?;
    let tolerance = u64::try_from(integer(grid, "tolerance")?)
        .map_err(|_| "period_grid tolerance must be nonnegative".to_owned())?;
    if decisions.is_empty()
        || decisions.len() > 128
        || decisions.len() != ends.len()
        || decisions.windows(2).any(|pair| pair[0] >= pair[1])
        || decisions.iter().zip(&ends).any(|(decision, end)| end <= decision)
    {
        return Err(
            "period_grid must give increasing decision times with later outcome ends".into()
        );
    }
    Ok((decisions, ends, tolerance))
}

/// Check and canonically arrange a finite event declaration. The returned identity is
/// derived from the complete checked declaration; no scientific inference is performed.
/// # Errors
/// Invalid input, timing, duplicate, assignment, or bounds violation.
///
/// # Panics
/// Does not panic: the indexing and `unwrap` calls on a decision's alternatives follow the
/// check that every declared decision carries a non-empty array of distinct actions.
#[allow(
    clippy::too_many_lines,
    reason = "One sequential declaration check and canonical arrangement that shares its locals."
)]
pub fn prepare(request: &Value) -> Result<Value, String> {
    let source = text(request, "source_snapshot")?;
    let origin = integer(request, "time_origin")?;
    let cutoff = integer(request, "cutoff")?;
    if cutoff < origin {
        return Err("cutoff must not precede time_origin".into());
    }
    let grid_declaration = request.get("period_grid").filter(|grid| !grid.is_null());
    let grid = grid_declaration.map(period_grid).transpose()?;
    let opportunities =
        request.get("opportunities").and_then(Value::as_array).ok_or("invalid opportunities")?;
    let events = request.get("events").and_then(Value::as_array).ok_or("invalid events")?;
    // The declaration is already held by the caller and is processed in linear and sorted
    // passes, so its size is bounded by the caller's own memory admission, not a literal.
    if opportunities.is_empty() {
        return Err("panel needs at least one opportunity".into());
    }
    let mut keys = BTreeMap::<(String, i64), Value>::new();
    let mut action_kind: Option<bool> = None;
    for input in opportunities {
        let unit = text(input, "unit_id")?.to_owned();
        let period = integer(input, "period")?;
        let decision = integer(input, "decision_time")?;
        let end = integer(input, "outcome_end")?;
        let eligible = input
            .get("eligible")
            .and_then(Value::as_bool)
            .ok_or("invalid opportunity period, eligibility or window")?;
        if !(0..128).contains(&period) || decision < origin || decision > cutoff || end <= decision
        {
            return Err("invalid opportunity period, eligibility or window".into());
        }
        if let Some((decisions, ends, tolerance)) = &grid {
            let index = usize::try_from(period).map_err(|_| "invalid period")?;
            if !decisions.get(index).zip(ends.get(index)).is_some_and(|(nominal, nominal_end)| {
                decision.abs_diff(*nominal) <= *tolerance
                    && end.abs_diff(*nominal_end) <= *tolerance
            }) {
                return Err("opportunity lies outside the declared period_grid".into());
            }
        }
        let determined = match input.get("eligibility_determined_at").filter(|v| !v.is_null()) {
            None => None,
            Some(value) => {
                let time = value
                    .as_i64()
                    .ok_or("eligibility_determined_at must be a signed 64-bit integer")?;
                if time < origin || time > decision {
                    return Err(
                        "eligibility must be determined within the declared origin and no later than decision_time"
                            .into(),
                    );
                }
                Some(time)
            }
        };
        let alternatives =
            input.get("alternatives").and_then(Value::as_array).ok_or("invalid alternatives")?;
        if alternatives.is_empty()
            || alternatives.len() > 256
            || alternatives.iter().any(|a| !action(a))
        {
            return Err(
                "alternatives must be distinct bounded integer or string actions of one type"
                    .into(),
            );
        }
        let string = alternatives[0].is_string();
        if alternatives.iter().any(|a| a.is_string() != string) {
            return Err(
                "alternatives must be distinct bounded integer or string actions of one type"
                    .into(),
            );
        }
        if action_kind.is_some_and(|kind| kind != string) {
            return Err("all opportunities must use the same action type".into());
        }
        action_kind = Some(string);
        let mut choices = alternatives.clone();
        if string {
            choices.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
        } else {
            choices.sort_by_key(Value::as_i64);
        }
        if choices.windows(2).any(|p| p[0] == p[1]) {
            return Err(
                "alternatives must be distinct bounded integer or string actions of one type"
                    .into(),
            );
        }
        let mut opportunity = json!({"unit_id":unit,"period":period,"decision_time":decision,"outcome_end":end,"eligible":eligible,"alternatives":choices});
        if let Some(time) = determined {
            opportunity["eligibility_determined_at"] = json!(time);
        }
        if keys.insert((unit.clone(), period), opportunity).is_some() {
            return Err("duplicate unit-period opportunity".into());
        }
    }
    let mut last = BTreeMap::<String, i64>::new();
    for ((unit, _), o) in &keys {
        let time = integer(o, "decision_time")?;
        if last.insert(unit.clone(), time).is_some_and(|old| old >= time) {
            return Err("decision times must increase with period".into());
        }
    }
    let mut ids = BTreeSet::new();
    let mut cells = BTreeMap::<(String, i64, String, String), Value>::new();
    for e in events {
        let id = text(e, "event_id")?;
        let unit = text(e, "unit_id")?;
        let period = integer(e, "period")?;
        let time = integer(e, "time")?;
        let kind = text(e, "kind")?;
        let name = e.get("name").and_then(Value::as_str).ok_or("event name must be a string")?;
        if !ids.insert(id.to_owned()) {
            return Err("duplicate event identity".into());
        }
        let o = keys
            .get(&(unit.to_owned(), period))
            .ok_or("event names an unknown opportunity or kind")?;
        if !o["eligible"].as_bool().unwrap_or(false) {
            return Err("events for an ineligible opportunity are not supported".into());
        }
        if time < origin || time > cutoff {
            return Err("event outside the declared time cutoff".into());
        }
        let decision = integer(o, "decision_time")?;
        let end = integer(o, "outcome_end")?;
        let value = e.get("value").ok_or("event value missing")?;
        let p = e.get("probability_one").filter(|p| !p.is_null());
        match kind {
            "assignment" => {
                if !name.is_empty()
                    || time != decision
                    || !action(value)
                    || !o["alternatives"].as_array().unwrap().contains(value)
                {
                    return Err("assignment must be an available action at decision_time".into());
                }
                if let Some(p) = p {
                    let alternatives = o["alternatives"].as_array().unwrap();
                    if value.as_i64().is_none()
                        || alternatives.iter().any(|a| !matches!(a.as_i64(), Some(0 | 1)))
                    {
                        return Err("probability_one requires binary integer alternatives".into());
                    }
                    let p = p
                        .as_f64()
                        .filter(|x| x.is_finite() && (0.0..=1.0).contains(x))
                        .ok_or("probability_one must be finite and between zero and one")?;
                    #[allow(
                        clippy::float_cmp,
                        reason = "A probability of exactly 0 or 1 is the declared degenerate assignment; any other value is a different law."
                    )]
                    let conflicts = (value.as_i64() == Some(1) && p == 0.0)
                        || (value.as_i64() == Some(0) && p == 1.0)
                        || (alternatives.len() == 1
                            && ((value.as_i64() == Some(0) && p != 0.0)
                                || (value.as_i64() == Some(1) && p != 1.0)));
                    if conflicts {
                        return Err("assignment probability conflicts with the available or observed action".into());
                    }
                }
            }
            "covariate" => {
                if name.trim().is_empty()
                    || name.len() > 1024
                    || time >= decision
                    || p.is_some()
                    || !finite(value)
                {
                    return Err("covariate must be finite and observed before decision_time".into());
                }
            }
            "retention" => {
                if !name.is_empty()
                    || time != decision
                    || p.is_some()
                    || !value.as_f64().is_some_and(|v| v.is_finite() && v > 0.0 && v <= 1.0)
                {
                    return Err(
                        "retention must be a probability in (0, 1] declared at decision_time"
                            .into(),
                    );
                }
            }
            "delivery" | "outcome" | "censor" => {
                if time <= decision || time > end || p.is_some() {
                    return Err("event is outside its observation window".into());
                }
                match kind {
                    "delivery" if !name.is_empty() || !value.is_boolean() => {
                        return Err("delivery must be an unnamed bool".into());
                    }
                    "censor" if !name.is_empty() || value.as_bool() != Some(true) => {
                        return Err("censor must be an unnamed True event".into());
                    }
                    "outcome" if name.trim().is_empty() || name.len() > 1024 || !finite(value) => {
                        return Err("outcome must be finite numeric".into());
                    }
                    _ => {}
                }
            }
            _ => return Err("event names an unknown opportunity or kind".into()),
        }
        if cells
            .insert((unit.to_owned(), period, kind.to_owned(), name.to_owned()), e.clone())
            .is_some()
        {
            return Err("duplicate events of the same kind for an opportunity".into());
        }
    }
    let mut measurements = BTreeMap::<(String, i64, String), Vec<(String, Value, i64)>>::new();
    for ((unit, period, kind, name), e) in &cells {
        if kind == "outcome" || kind == "covariate" {
            measurements.entry((unit.clone(), *period, kind.clone())).or_default().push((
                name.clone(),
                e["value"].clone(),
                integer(e, "time")?,
            ));
        }
    }
    let mut rows = Vec::with_capacity(keys.len());
    for ((unit, period), o) in &keys {
        let lookup =
            |kind: &str| cells.get(&(unit.clone(), *period, kind.to_owned(), String::new()));
        let assignment = lookup("assignment");
        let delivery = lookup("delivery");
        let censor = lookup("censor");
        let retention = lookup("retention");
        if delivery.is_some() && assignment.is_none() {
            return Err("delivery requires a prior assignment".into());
        }
        let outcomes = measurements
            .get(&(unit.clone(), *period, "outcome".into()))
            .cloned()
            .unwrap_or_default();
        if let Some(d) = delivery {
            let t = integer(d, "time")?;
            if outcomes.iter().any(|(_, _, ot)| *ot == t) {
                return Err("delivery and outcome cannot tie".into());
            }
        }
        if let Some(c) = censor {
            let t = integer(c, "time")?;
            if outcomes.iter().any(|(_, _, ot)| *ot >= t) {
                return Err("an outcome cannot occur at or after censoring".into());
            }
        }
        let covariates = measurements
            .get(&(unit.clone(), *period, "covariate".into()))
            .cloned()
            .unwrap_or_default();
        rows.push(json!({"opportunity":o,"assignment":assignment.map(|e|e["value"].clone()),"probability_one":assignment.and_then(|e|e.get("probability_one")).cloned(),"delivery":delivery.map(|e|e["value"].clone()),"outcomes":outcomes.iter().map(|(n,v,_)|(n,v)).collect::<Vec<_>>(),"covariates":covariates.iter().map(|(n,v,_)|(n,v)).collect::<Vec<_>>(),"censored":censor.is_some(),"window_complete":integer(o,"outcome_end")? <= cutoff,"retention":retention.map(|e|e["value"].clone())}));
    }
    let mut canonical = json!({"version":1,"source_snapshot":source,"time_origin":origin,"cutoff":cutoff,"opportunities":keys.values().collect::<Vec<_>>(),"events":cells.values().collect::<Vec<_>>()});
    if let Some(grid) = grid_declaration {
        canonical["period_grid"] = grid.clone();
    }
    let identity =
        antecedent_core::blake3_hex(&serde_json::to_vec(&canonical).map_err(|e| e.to_string())?);
    Ok(
        json!({"identity":identity,"rows":rows,"events":cells.values().collect::<Vec<_>>(),"period_grid":grid_declaration.cloned()}),
    )
}

/// Derive the subject-major history binding of a checked prepared panel, inferring
/// the terminal outcome name from the last period's single recorded outcome.
/// # Errors
/// Unbalanced, irregular, undeclared-censoring or nonbinary histories.
pub fn longitudinal_binding(prepared: &Value, last_period: i64) -> Result<Value, String> {
    let mut names = BTreeSet::new();
    for row in prepared["rows"].as_array().ok_or("invalid prepared rows")? {
        if row["opportunity"]["period"].as_i64() == Some(last_period) {
            for value in row["outcomes"].as_array().into_iter().flatten() {
                if let Some(name) = value[0].as_str() {
                    names.insert(name.to_owned());
                }
            }
        }
    }
    match names.iter().collect::<Vec<_>>().as_slice() {
        [name] => longitudinal_binding_for(prepared, last_period, name),
        _ => Err("longitudinal binding needs exactly one terminal outcome".into()),
    }
}

/// Derive the subject-major history binding for a named terminal outcome: digests of
/// the realized actions and probabilities and of the declared observation process.
/// # Errors
/// Unbalanced, irregular, undeclared-censoring or nonbinary histories.
pub(crate) fn longitudinal_binding_for(
    prepared: &Value,
    last_period: i64,
    outcome: &str,
) -> Result<Value, String> {
    let periods = usize::try_from(last_period.checked_add(1).ok_or("period overflow")?)
        .map_err(|_| "invalid period")?;
    let histories = incomplete::histories(prepared, outcome, true)?;
    if histories.periods != periods {
        return Err("longitudinal histories do not span the requested periods".into());
    }
    histories.binding()
}

/// Covariates, among `covariates`, observed before the first decision of every
/// selected unit. The first decision spans all of a unit's eligible periods.
fn baseline_before_first_decision(
    prepared: &Value,
    selected: &[&Value],
    covariates: &[String],
    period: i64,
) -> Result<Vec<String>, String> {
    let rows = prepared["rows"].as_array().ok_or("invalid prepared rows")?;
    let mut first_decisions = BTreeMap::<String, i64>::new();
    for row in rows.iter().filter(|row| row["opportunity"]["eligible"] == true) {
        let unit = row["opportunity"]["unit_id"].as_str().ok_or("invalid prepared unit")?;
        let time =
            row["opportunity"]["decision_time"].as_i64().ok_or("invalid prepared decision")?;
        first_decisions
            .entry(unit.to_owned())
            .and_modify(|first| *first = (*first).min(time))
            .or_insert(time);
    }
    let mut covariate_times = BTreeMap::<(String, String), i64>::new();
    for event in prepared["events"].as_array().ok_or("invalid prepared events")? {
        if event["kind"] == "covariate" && event["period"].as_i64() == Some(period) {
            let unit = event["unit_id"].as_str().ok_or("invalid event unit")?;
            let name = event["name"].as_str().ok_or("invalid event name")?;
            let time = event["time"].as_i64().ok_or("invalid event time")?;
            covariate_times.insert((unit.to_owned(), name.to_owned()), time);
        }
    }
    Ok(covariates
        .iter()
        .filter(|name| {
            selected.iter().all(|row| {
                row["opportunity"]["unit_id"].as_str().is_some_and(|unit| {
                    first_decisions
                        .get(unit)
                        .zip(covariate_times.get(&(unit.to_owned(), (*name).clone())))
                        .is_some_and(|(first, observed)| observed < first)
                })
            })
        })
        .cloned()
        .collect())
}

/// Bind a native checked event preparation to exactly the selected numeric table.
/// The result carries declared source provenance, not a causal or support claim.
/// # Errors
/// Invalid events, altered projection cells, or inconsistent schema.
pub fn bind_numeric_projection(
    raw: &Value,
    period: i64,
    outcome: &str,
    covariates: &[String],
    data: &antecedent_data::TabularData,
) -> Result<antecedent_data::preparation_lineage::PreparationLineage, String> {
    use antecedent_core::VariableId;
    use antecedent_data::TableView;
    let prepared = prepare(raw)?;
    let rows = prepared["rows"].as_array().ok_or("invalid prepared rows")?;
    let selected: Vec<_> = rows
        .iter()
        .filter(|r| {
            r["opportunity"]["eligible"] == true
                && r["opportunity"]["period"].as_i64() == Some(period)
        })
        .collect();
    if selected.is_empty() || selected.len() != data.row_count() {
        return Err("prepared projection row mismatch".into());
    }
    let mut names = vec!["assignment".to_owned(), outcome.to_owned()];
    names.extend_from_slice(covariates);
    if data
        .schema()
        .variables()
        .iter()
        .map(|v| v.name.as_ref())
        .ne(names.iter().map(String::as_str))
    {
        return Err("prepared projection schema mismatch".into());
    }
    for (index, name) in names.iter().enumerate() {
        let id = VariableId::from_raw(u32::try_from(index).map_err(|_| "projection too wide")?);
        let actual = data.float64_values(id).map_err(|e| e.to_string())?;
        for (row, value) in selected.iter().zip(actual) {
            let expected = if index == 0 {
                if row["assignment"].as_i64().is_some_and(|x| x.unsigned_abs() > (1_u64 << 53)) {
                    return Err("numeric assignment cannot be represented exactly".into());
                }
                row["assignment"].as_f64()
            } else {
                let section = if index == 1 { "outcomes" } else { "covariates" };
                row[section]
                    .as_array()
                    .and_then(|values| values.iter().find(|v| v[0].as_str() == Some(name)))
                    .and_then(|v| v[1].as_f64())
            };
            if expected != Some(value) {
                return Err("prepared projection values mismatch".into());
            }
        }
    }
    let longitudinal = longitudinal_binding_for(&prepared, period, outcome).ok();
    // Baselines must precede the first decision of each subject, not just the
    // decision for the projected period.
    let baseline_safe = baseline_before_first_decision(&prepared, &selected, covariates, period)?;
    let declaration = json!({"kind":"temporal_panel.v1", "time_origin":raw["time_origin"], "cutoff":raw["cutoff"], "period":period, "outcome":outcome, "covariates":covariates, "baseline_before_first_decision":baseline_safe, "longitudinal":longitudinal});
    lineage(raw, &prepared, &declaration)
}

/// The retained source and preparation identity of a checked declaration.
fn lineage(
    raw: &Value,
    prepared: &Value,
    declaration: &Value,
) -> Result<antecedent_data::preparation_lineage::PreparationLineage, String> {
    Ok(antecedent_data::preparation_lineage::PreparationLineage {
        source_snapshot: raw["source_snapshot"].as_str().ok_or("source snapshot missing")?.into(),
        declaration: Some(declaration.to_string().into()),
        preparation_identity: prepared["identity"]
            .as_str()
            .ok_or("preparation identity missing")?
            .into(),
    })
}
