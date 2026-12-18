//! Python entry for a relational fold view.
//!
//! The view, the refusals and the receipt are the ones `antecedent-learn` builds. This module
//! only reads the request and writes the result.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::LearnError;
use antecedent::relational::{
    ColumnRef, EntityCutoff, FoldPath, RelationalDeclaration, RelationalFold, RelationalInput,
    Relationship, fold_on_path,
};
use pyo3::prelude::*;
use serde_json::{Value as Json, json};

type Refused<T> = (Option<T>, Option<String>);

fn text<'a>(value: &'a Json, key: &str) -> PyResult<&'a str> {
    value
        .get(key)
        .and_then(Json::as_str)
        .ok_or_else(|| crate::value_err(format!("{key} must be a string")))
}

fn strings(value: &Json, key: &str) -> PyResult<Vec<String>> {
    value
        .get(key)
        .and_then(Json::as_array)
        .ok_or_else(|| crate::value_err(format!("{key} must be a list")))?
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| crate::value_err(format!("a {key} entry must be a string")))
        })
        .collect()
}

fn column(value: &Json) -> PyResult<ColumnRef> {
    Ok(ColumnRef::new(text(value, "table")?, text(value, "name")?))
}

fn input_of(item: &Json) -> PyResult<RelationalInput> {
    let value = item
        .get("value")
        .and_then(Json::as_f64)
        .ok_or_else(|| crate::value_err("an input value must be a number"))?;
    let entity = match item.get("entity") {
        None => None,
        Some(entity) => Some(
            entity.as_str().ok_or_else(|| crate::value_err("entity must be a string"))?.to_owned(),
        ),
    };
    let time = match item.get("time") {
        None => None,
        Some(time) => Some(
            time.as_u64().ok_or_else(|| crate::value_err("time must be a non-negative integer"))?,
        ),
    };
    Ok(RelationalInput { column: column(item)?, entity, time, value })
}

fn declaration_of(value: &Json) -> PyResult<RelationalDeclaration> {
    let relationships = value
        .get("relationships")
        .and_then(Json::as_array)
        .ok_or_else(|| crate::value_err("relationships must be a list"))?
        .iter()
        .map(|item| {
            Ok(Relationship {
                parent_table: text(item, "parent_table")?.to_owned(),
                parent_key: text(item, "parent_key")?.to_owned(),
                child_table: text(item, "child_table")?.to_owned(),
                child_key: text(item, "child_key")?.to_owned(),
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let cutoffs = value
        .get("cutoffs")
        .and_then(Json::as_array)
        .ok_or_else(|| crate::value_err("cutoffs must be a list"))?
        .iter()
        .map(|item| {
            let cutoff = item
                .get("cutoff")
                .and_then(Json::as_u64)
                .ok_or_else(|| crate::value_err("cutoff must be a non-negative integer"))?;
            Ok(EntityCutoff { entity: text(item, "entity")?.to_owned(), cutoff })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let inputs = value
        .get("inputs")
        .and_then(Json::as_array)
        .ok_or_else(|| crate::value_err("inputs must be a list"))?
        .iter()
        .map(input_of)
        .collect::<PyResult<Vec<_>>>()?;
    let label = value.get("label").ok_or_else(|| crate::value_err("label is required"))?;
    Ok(RelationalDeclaration {
        tables: strings(value, "tables")?,
        relationships,
        cutoffs,
        inputs,
        label: column(label)?,
    })
}

fn path_of(name: &str) -> PyResult<FoldPath> {
    Ok(match name {
        "cross_fit" => FoldPath::CrossFit,
        "assigned" => FoldPath::Assigned,
        "weighted" => FoldPath::Weighted,
        "selected" => FoldPath::Selected,
        other => {
            return Err(crate::value_err(format!(
                "path must be cross_fit, assigned, weighted or selected, got {other}"
            )));
        }
    })
}

fn reason_of(error: &LearnError) -> &'static str {
    match error {
        LearnError::Unsupported { message } => message,
        LearnError::Cancelled => "relational_learner.cancelled",
        _ => "relational_learner.refused",
    }
}

fn refusal(error: &LearnError) -> String {
    json!({ "reason": reason_of(error), "message": error.to_string() }).to_string()
}

fn names(columns: &[ColumnRef]) -> Vec<Json> {
    columns.iter().map(|column| json!({"table": column.table, "name": column.name})).collect()
}

fn result_json(fold: &RelationalFold, value: Option<f64>, reason: Option<&str>) -> String {
    let scope = &fold.receipt().scope;
    json!({
        "snapshot": fold.receipt().snapshot,
        "path": match fold.receipt().path {
            FoldPath::CrossFit => "cross_fit",
            FoldPath::Assigned => "assigned",
            FoldPath::Weighted => "weighted",
            FoldPath::Selected => "selected",
        },
        "tables": scope.tables,
        "readable": names(&scope.readable),
        "excluded": names(&scope.excluded),
        "value": value,
        "reason": reason,
    })
    .to_string()
}

/// Open one fold of a relational learner and optionally read one column.
///
/// The JSON names the declaration, the snapshot, the fold path and, when present, the column
/// to read. A held-out label or a post-cutoff column comes back as a refusal whose `reason` is
/// the typed code. The result JSON carries the snapshot and the information scope either way.
#[pyfunction]
fn relational_fold_read(request_json: &str) -> PyResult<Refused<String>> {
    let request: Json = crate::bridge::from_str_bounded(crate::bridge::admit_text(request_json)?)
        .map_err(|error| crate::value_err(error.to_string()))?;
    let declaration = declaration_of(&request)?;
    let path = path_of(text(&request, "path")?)?;
    let snapshot = text(&request, "snapshot")?;
    let ctx = antecedent::prelude::ExecutionContext::production_default(0);
    let fold = match fold_on_path(&declaration, snapshot, path, &ctx) {
        Ok(fold) => fold,
        Err(error) => return Ok((None, Some(refusal(&error)))),
    };
    let Some(read) = request.get("read") else {
        return Ok((Some(result_json(&fold, None, None)), None));
    };
    let wanted = column(read)?;
    match fold.column(&wanted.table, &wanted.name) {
        Ok(value) => Ok((Some(result_json(&fold, Some(value), None)), None)),
        Err(error) => {
            Ok((Some(result_json(&fold, None, Some(reason_of(&error)))), Some(refusal(&error))))
        }
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(relational_fold_read, module)?)?;
    Ok(())
}
