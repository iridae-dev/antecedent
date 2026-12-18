//! Python binding for the read-only winning-design projection.
//!
//! The caller supplies the candidate id, rank and sample size a ranking already stored.
//! This module does not rank and does not call `design.consume`.

use antecedent::analysis::winning_design::{StoredDesignRow, project_stored_winner};
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{value_err, value_err_display};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RowsWire {
    rows: Vec<RowWire>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RowWire {
    candidate_id: String,
    rank: u64,
    n: u64,
}

#[derive(Debug, Serialize)]
struct DeclarationWire {
    candidate_id: String,
    n: u64,
}

/// Copy the rank-0 candidate id and sample size from stored ranking rows.
#[pyfunction]
fn project_winning_design(rows_json: &str) -> PyResult<String> {
    crate::bridge::check_declared_len(rows_json.len(), "winning design rows")?;
    let wire: RowsWire = crate::bridge::from_str_bounded(crate::bridge::admit_text(rows_json)?)
        .map_err(|_| value_err("winning design rows are not the stored ranking"))?;
    let declaration = project_stored_winner(wire.rows.iter().map(|row| StoredDesignRow {
        candidate_id: row.candidate_id.as_str(),
        rank: row.rank,
        n: row.n,
    }))
    .map_err(value_err_display)?;
    serde_json::to_string(&DeclarationWire {
        candidate_id: declaration.candidate_id,
        n: declaration.n,
    })
    .map_err(|_| value_err("winning design rows are not the stored ranking"))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(project_winning_design, m)?)
}
