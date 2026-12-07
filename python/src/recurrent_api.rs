//! Checked native recurrent-trajectory reduction to a sealed ordinary-study table.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_data::TabularData;
use antecedent_data::preparation_lineage::PreparationLineage;
use antecedent_data::recurrent::{RecurrentEstimand, RecurrentInput, prepare_recurrent};
use pyo3::prelude::*;
use pyo3::types::PyString;

use crate::data_snapshot::TableSnapshot;

fn estimand_name(estimand: RecurrentEstimand) -> &'static str {
    match estimand {
        RecurrentEstimand::Count => "count",
        RecurrentEstimand::FirstEvent => "first_event",
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn recurrent_table(
    py: Python<'_>,
    names: Bound<'_, PyAny>,
    columns: Bound<'_, PyAny>,
    units: Bound<'_, PyAny>,
    boundaries: Bound<'_, PyAny>,
    counts: Bound<'_, PyAny>,
    at_risk: Bound<'_, PyAny>,
    observed: Bound<'_, PyAny>,
    independent_units: bool,
    risk_is_outcome: bool,
    within_unit_dependence: &str,
    estimand: &str,
    outcome_name: &str,
    source_snapshot: &str,
) -> PyResult<(TableSnapshot, String, usize, usize, f64, f64)> {
    crate::catch_ffi(|| {
        if source_snapshot.trim().is_empty()
            || source_snapshot.len() > 1024
            || outcome_name.trim().is_empty()
            || outcome_name.len() > 1024
        {
            return Err(crate::value_err(
                "source snapshot and outcome name must be nonempty and bounded",
            ));
        }
        let mut ctx = antecedent::prelude::ExecutionContext::production_default(1);
        crate::execution_api::apply(&mut ctx);
        if ctx.cancellation.is_cancelled() {
            return Err(crate::py_err(antecedent::CausalError::Cancelled {
                stage: "recurrent preparation",
            }));
        }
        let n_columns = names.len()?;
        if n_columns != columns.len()? || n_columns > 1024 {
            return Err(crate::value_err("base column names and values must agree and be bounded"));
        }
        for index in 0..n_columns {
            let name = names.get_item(index)?;
            let name = name.cast::<PyString>()?.to_str()?;
            if name.trim().is_empty() || name.len() > 1024 || name == outcome_name {
                return Err(crate::value_err(
                    "base names must be nonempty, bounded and exclude the outcome",
                ));
            }
        }
        if within_unit_dependence != "arbitrary" {
            return Err(crate::value_err("within_unit_dependence must be arbitrary"));
        }
        let n = units.len()?;
        let p = boundaries.len()?.saturating_sub(1);
        let cells = n.checked_mul(p).ok_or_else(|| crate::value_err("trajectory size overflow"))?;
        let table_cells = n
            .checked_mul(n_columns.saturating_add(1))
            .ok_or_else(|| crate::value_err("baseline table size overflow"))?;
        if n == 0
            || n > 1_000_000
            || p == 0
            || p > 4096
            || cells > 10_000_000
            || n_columns > 1024
            || table_cells > 10_000_000
        {
            return Err(crate::value_err("recurrent input exceeds its bounded size"));
        }
        for index in 0..n_columns {
            if columns.get_item(index)?.len()? != n {
                return Err(crate::value_err("baseline column length differs from units"));
            }
        }
        for matrix in [&counts, &at_risk, &observed] {
            if matrix.len()? != n {
                return Err(crate::value_err("trajectory unit count differs"));
            }
            for index in 0..n {
                if matrix.get_item(index)?.len()? != p {
                    return Err(crate::value_err("each unit must have every declared period"));
                }
            }
        }
        let mut unit_bytes = 0_usize;
        for index in 0..n {
            let unit = units.get_item(index)?;
            let text = unit.cast::<PyString>()?.to_str()?;
            unit_bytes = unit_bytes
                .checked_add(text.len())
                .ok_or_else(|| crate::value_err("unit identity size overflow"))?;
            if text.len() > 1024 || unit_bytes > 16_000_000 {
                return Err(crate::value_err("unit identities exceed their bounded size"));
            }
        }
        let copied_bytes = u64::try_from(table_cells)
            .ok()
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| crate::value_err("baseline table byte size overflow"))?;
        // Cover input vectors, flattened copies, unit strings and the ordered duplicate check;
        // the retained table is charged separately. This precedes every bulk Rust extraction.
        let temporary_bytes = n
            .checked_mul(n_columns)
            .and_then(|x| x.checked_mul(8))
            .and_then(|x| cells.checked_mul(16).and_then(|v| x.checked_add(v)))
            .and_then(|x| n.checked_mul(192).and_then(|v| x.checked_add(v)))
            .and_then(|x| unit_bytes.checked_mul(2).and_then(|v| x.checked_add(v)))
            .and_then(|x| p.checked_mul(16).and_then(|v| x.checked_add(v)))
            .and_then(|x| n_columns.checked_mul(2048).and_then(|v| x.checked_add(v)))
            .and_then(|x| u64::try_from(x).ok())
            .ok_or_else(|| crate::value_err("recurrent preparation byte size overflow"))?;
        let admit = |bytes| {
            antecedent::execution::retain_bounded(&ctx, bytes, std::time::Duration::ZERO).map_err(
                |error| match error {
                    antecedent::execution::AdmissionRefusal::Cancelled => {
                        crate::py_err(antecedent::CausalError::Cancelled {
                            stage: "recurrent preparation",
                        })
                    }
                    error @ antecedent::execution::AdmissionRefusal::Refused(_) => {
                        crate::CausalResourceError::new_err(error.to_string())
                    }
                },
            )
        };
        let _temporary = admit(temporary_bytes)?;
        let retention = admit(copied_bytes)?;
        let mut name_values = Vec::with_capacity(n_columns);
        let mut column_values = Vec::with_capacity(n_columns);
        for col in 0..n_columns {
            let name_object = names.get_item(col)?;
            let name = name_object.cast::<PyString>()?.to_str()?;
            if name.trim().is_empty() || name.len() > 1024 || name == outcome_name {
                return Err(crate::value_err("base name changed during preparation"));
            }
            name_values.push(name.to_owned());
            let column = columns.get_item(col)?;
            if column.len()? != n {
                return Err(crate::value_err("baseline length changed during preparation"));
            }
            let mut values = Vec::with_capacity(n);
            for row in 0..n {
                values.push(column.get_item(row)?.extract::<f64>()?);
            }
            column_values.push(values);
        }
        let mut unit_values = Vec::with_capacity(n);
        let mut copied_unit_bytes = 0_usize;
        for row in 0..n {
            let unit_object = units.get_item(row)?;
            let unit = unit_object.cast::<PyString>()?.to_str()?;
            copied_unit_bytes = copied_unit_bytes
                .checked_add(unit.len())
                .ok_or_else(|| crate::value_err("unit identity size overflow"))?;
            if unit.len() > 1024 || copied_unit_bytes > unit_bytes {
                return Err(crate::value_err("unit identities changed during preparation"));
            }
            unit_values.push(unit.to_owned());
        }
        let mut boundary_values = Vec::with_capacity(p + 1);
        for index in 0..=p {
            boundary_values.push(boundaries.get_item(index)?.extract::<f64>()?);
        }
        let mut count_values = Vec::with_capacity(cells);
        let mut risk_values = Vec::with_capacity(cells);
        let mut observed_values = Vec::with_capacity(cells);
        for row in 0..n {
            let count_row = counts.get_item(row)?;
            let risk_row = at_risk.get_item(row)?;
            let observed_row = observed.get_item(row)?;
            if count_row.len()? != p || risk_row.len()? != p || observed_row.len()? != p {
                return Err(crate::value_err("trajectory shape changed during preparation"));
            }
            for period in 0..p {
                count_values.push(count_row.get_item(period)?.extract::<u32>()?);
                risk_values.push(risk_row.get_item(period)?.extract::<bool>()?);
                observed_values.push(observed_row.get_item(period)?.extract::<bool>()?);
            }
        }
        let estimand = match estimand {
            "count" => RecurrentEstimand::Count,
            "first_event" => RecurrentEstimand::FirstEvent,
            _ => return Err(crate::value_err("estimand must be count or first_event")),
        };
        let declaration = serde_json::json!({
            "version": 1,
            "kind": "fully_observed_recurrent_outcome",
            "boundaries": boundary_values,
            "estimand": estimand_name(estimand),
            "independent_units": independent_units,
            "within_unit_dependence": "arbitrary",
            "observed_followup": "complete",
            "off_risk": "observed_ineligible",
            "risk_is_part_of_outcome": risk_is_outcome,
            "count_per_period_max": u32::MAX,
            "unit_count": n,
        })
        .to_string();
        if declaration.len() > 65_536 {
            return Err(crate::value_err("the risk window declaration exceeds its byte limit"));
        }
        let input = RecurrentInput {
            units: unit_values,
            boundaries: boundary_values,
            counts: count_values,
            at_risk: risk_values,
            observed: observed_values,
            independent_units,
            risk_is_outcome,
            estimand,
        };
        let prepared = py
            .detach(|| prepare_recurrent(&input))
            .map_err(|error| crate::value_err(error.to_string()))?;
        if ctx.cancellation.is_cancelled() {
            return Err(crate::py_err(antecedent::CausalError::Cancelled {
                stage: "recurrent preparation",
            }));
        }
        let identity = prepared.identity().to_owned();
        let n = prepared.units();
        let p = prepared.periods();
        let (start, end) = (prepared.start(), prepared.end());
        let mut table_columns: Vec<(&str, &[f64])> = name_values
            .iter()
            .map(String::as_str)
            .zip(column_values.iter().map(Vec::as_slice))
            .collect();
        table_columns.push((outcome_name, prepared.outcome()));
        let table = TabularData::from_f64_columns(table_columns)
            .map_err(crate::py_err)?
            .with_preparation_lineage(PreparationLineage {
                source_snapshot: Arc::from(source_snapshot),
                preparation_identity: Arc::from(identity.as_str()),
                declaration: Some(Arc::from(declaration)),
            });
        let table = antecedent::data::with_retention(table, &retention);
        Ok((TableSnapshot::from_native_copied(table, copied_bytes), identity, n, p, start, end))
    })
}

pub(crate) fn register(module: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(recurrent_table, module)?)
}
