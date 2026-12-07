//! Checked native recurrent-trajectory reduction to a sealed ordinary-study table.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_data::TabularData;
use antecedent_data::preparation_lineage::PreparationLineage;
use antecedent_data::recurrent::{RecurrentEstimand, RecurrentInput, prepare_recurrent};
use pyo3::prelude::*;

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
    names: Vec<String>,
    columns: Vec<Vec<f64>>,
    units: Vec<String>,
    boundaries: Vec<f64>,
    counts: Vec<Vec<u32>>,
    at_risk: Vec<Vec<bool>>,
    observed: Vec<Vec<bool>>,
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
        {
            return Err(crate::value_err("source snapshot and outcome name must be nonempty"));
        }
        if names.len() != columns.len() || names.iter().any(|name| name == outcome_name) {
            return Err(crate::value_err(
                "base columns and names must agree and exclude the outcome",
            ));
        }
        if within_unit_dependence != "arbitrary" {
            return Err(crate::value_err("within_unit_dependence must be arbitrary"));
        }
        let n = units.len();
        let p = boundaries.len().saturating_sub(1);
        if n == 0 || p == 0 || p > 4096 || n.checked_mul(p).is_none_or(|cells| cells > 10_000_000) {
            return Err(crate::value_err(
                "the number of units and periods must be positive and bounded",
            ));
        }
        if columns.iter().any(|column| column.len() != n)
            || counts.len() != n
            || at_risk.len() != n
            || observed.len() != n
            || counts.iter().any(|row| row.len() != p)
            || at_risk.iter().any(|row| row.len() != p)
            || observed.iter().any(|row| row.len() != p)
        {
            return Err(crate::value_err(
                "each unit must have one base row and every declared period",
            ));
        }
        let estimand = match estimand {
            "count" => RecurrentEstimand::Count,
            "first_event" => RecurrentEstimand::FirstEvent,
            _ => return Err(crate::value_err("estimand must be count or first_event")),
        };
        let declaration = serde_json::json!({
            "version": 1,
            "kind": "fully_observed_recurrent_outcome",
            "boundaries": boundaries,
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
        let prepared = prepare_recurrent(&RecurrentInput {
            units,
            boundaries,
            counts: counts.into_iter().flatten().collect(),
            at_risk: at_risk.into_iter().flatten().collect(),
            observed: observed.into_iter().flatten().collect(),
            independent_units,
            risk_is_outcome,
            estimand,
        })
        .map_err(|error| crate::value_err(error.to_string()))?;
        let identity = prepared.identity().to_owned();
        let n = prepared.units();
        let p = prepared.periods();
        let (start, end) = (prepared.start(), prepared.end());
        let mut table_columns: Vec<(&str, &[f64])> =
            names.iter().map(String::as_str).zip(columns.iter().map(Vec::as_slice)).collect();
        table_columns.push((outcome_name, prepared.outcome()));
        let table = TabularData::from_f64_columns(table_columns)
            .map_err(crate::py_err)?
            .with_preparation_lineage(PreparationLineage {
                source_snapshot: Arc::from(source_snapshot),
                preparation_identity: Arc::from(identity.as_str()),
                declaration: Some(Arc::from(declaration)),
            });
        Ok((TableSnapshot::from_native(table), identity, n, p, start, end))
    })
}

pub(crate) fn register(module: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(recurrent_table, module)?)
}
