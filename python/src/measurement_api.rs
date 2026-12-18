//! Python bridge for result measurement.
//!
//! What the measurement records say about a unit's products is Rust's
//! (`antecedent::Measurement`); Python receives JSON and builds one `Measurement` object.

use antecedent::{
    ComposedError, DesignMembership, ErrorBound, ErrorTreatment, Measurement, ProductMeasurement,
    TrailEntry,
};
use pyo3::prelude::*;
use serde_json::{Value, json};

/// The measurement as the JSON the Python `Measurement` reads: the terminal entry's records at
/// the top level (what a single-operation result has always carried), the trail under
/// `entries`, and the composed error under `composed_error`.
pub(crate) fn measurement_value(measurement: &Measurement) -> Value {
    json!({
        "unit": measurement.unit(),
        "reason": measurement.not_measured_reason().map(antecedent::NotMeasuredReason::as_str),
        "products": measurement.products().iter().map(product_value).collect::<Vec<_>>(),
        "entries": measurement.entries().iter().map(entry_value).collect::<Vec<_>>(),
        "composed_error": measurement.composed_error().map(composed_error_value),
    })
}

fn bound_value(bound: &ErrorBound) -> Value {
    json!({
        "error": bound.error(),
        "exceedance": bound.exceedance(),
        "confidence": bound.confidence(),
    })
}

fn entry_value(entry: &TrailEntry) -> Value {
    let design = entry.design().map(|design| match design {
        DesignMembership::Outside { observable } => {
            json!({"membership": design.as_str(), "observable": observable})
        }
        _ => json!({"membership": design.as_str()}),
    });
    let treatment = match entry.treatment() {
        ErrorTreatment::Amplifying { factor, quantities } => {
            json!({"kind": "amplifying", "factor": factor, "quantities": quantities})
        }
        other => json!({"kind": other.as_str()}),
    };
    json!({
        "operation": entry.operation(),
        "unit": entry.unit(),
        "reason": entry.not_measured_reason().map(antecedent::NotMeasuredReason::as_str),
        "products": entry.products().iter().map(product_value).collect::<Vec<_>>(),
        "design": design,
        "incoming_error": treatment,
        "running_bound": entry.running_bound().as_ref().map(bound_value),
    })
}

fn composed_error_value(composed: &ComposedError) -> Value {
    match composed {
        ComposedError::Bound(bound) => json!({"bound": bound_value(bound)}),
        ComposedError::NotReturned { reason, operation, quantity } => json!({
            "reason": reason.as_str(),
            "operation": operation,
            "quantity": quantity,
        }),
        _ => Value::Null,
    }
}

/// [`measurement_value`] as text.
pub(crate) fn measurement_json(measurement: &Measurement) -> String {
    measurement_value(measurement).to_string()
}

fn product_value(row: &ProductMeasurement) -> Value {
    json!({
        "product": row.product(),
        "record_id": row.record_id(),
        "currency": row.currency().as_str(),
        "kind": row.kind().map(antecedent::MeasurementKind::as_str),
        "target": row.target(),
        "measured": row.measured(),
        "monte_carlo_error": row.monte_carlo_error(),
        "replicates": row.replicates(),
        "measured_rows": row.measured_rows().map(|(min, max)| [min, max]),
        "dependence": row.dependence(),
        "below_target": row.below_target(),
        "measured_at": row.measured_at(),
        "grid": row.grid().iter().map(|point| json!({
            "rows": [point.n_min, point.n_max],
            "measured": point.observed,
            "monte_carlo_error": point.mcse,
            "replicates": point.replicates,
            "below_target": point.boundary,
        })).collect::<Vec<_>>(),
    })
}

/// The measurement of the unit `unit` (`<kind>:<record id>`), as JSON.
#[pyfunction]
fn unit_measurement_json(unit: &str) -> PyResult<String> {
    let (kind, id) = unit
        .split_once(':')
        .ok_or_else(|| crate::value_err(format!("a unit is `<kind>:<record id>`, not {unit:?}")))?;
    Ok(measurement_json(&Measurement::of_unit(kind, id)))
}

/// The measurement of the unit that publishes the native measured route `route`, as JSON.
#[pyfunction]
fn route_measurement_json(route: &str) -> String {
    measurement_json(&antecedent::io::measured_inference::route_measurement(route))
}

/// The measurement of a result decided under no evidence unit, as JSON.
#[pyfunction]
fn no_unit_measurement_json() -> String {
    measurement_json(&Measurement::without_unit())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(unit_measurement_json, m)?)?;
    m.add_function(wrap_pyfunction!(route_measurement_json, m)?)?;
    m.add_function(wrap_pyfunction!(no_unit_measurement_json, m)?)
}
