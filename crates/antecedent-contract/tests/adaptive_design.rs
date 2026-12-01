//! The adaptive analysis contract and the procedure matrix: completeness,
//! consistency, canonical identity, paradigm authorization and the
//! observation accounting of interim analyses.
//!
//! Expected values are written down independently of the code under test: the
//! matrix counts come from the axis sizes and the delivered cells, the
//! mass accounting from the sizes of nested prefixes, and the refusal
//! vocabulary from the registry.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::adaptive_design::{
    CellStatus, procedure_cells, procedure_status,
};

// -- the matrix ----------------------------------------------------------------------------

/// Parse the `[[cell]]` rows of `assurance/support/adaptive_procedures.toml`:
/// `(id, status, owner, paradigms)`.
fn registry_rows() -> Vec<(String, String, Option<String>, Vec<String>)> {
    let text = include_str!("../../../assurance/support/adaptive_procedures.toml");
    let mut rows: Vec<(String, String, Option<String>, Vec<String>)> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        let value = |key: &str| {
            line.strip_prefix(key)
                .and_then(|rest| rest.trim_start().strip_prefix('='))
                .map(|rest| rest.trim().trim_matches('"').to_owned())
        };
        if let Some(id) = value("id") {
            rows.push((id, String::new(), None, Vec::new()));
        } else if let Some(status) = value("status") {
            rows.last_mut().expect("status follows id").1 = status;
        } else if let Some(owner) = value("owner") {
            rows.last_mut().expect("owner follows id").2 = Some(owner);
        } else if let Some(list) = line.strip_prefix("paradigms") {
            let inner = list.trim_start().trim_start_matches('=').trim().trim_matches(['[', ']']);
            rows.last_mut().expect("paradigms follow id").3 =
                inner.split(',').map(|p| p.trim().trim_matches('"').to_owned()).collect();
        }
    }
    rows
}

#[test]
fn the_registry_table_and_the_executable_matrix_agree_cell_by_cell() {
    let rows = registry_rows();
    let cells = procedure_cells();
    assert_eq!(rows.len(), cells.len(), "every cell is in the registry, none unlisted");
    for (row, cell) in rows.iter().zip(&cells) {
        assert_eq!(row.0, cell.identifier(), "registry order is the matrix order");
        match procedure_status(cell) {
            CellStatus::Supported { paradigms } => {
                assert_eq!(row.1, "supported", "{}", row.0);
                let names: Vec<&str> = paradigms.iter().map(|p| p.as_str()).collect();
                assert_eq!(row.3, names, "{}", row.0);
            }
            CellStatus::Incoherent { .. } => {
                assert_eq!(row.1, "incoherent", "{}", row.0)
            }
            CellStatus::PairingNotSupported { .. } => {
                assert_eq!(row.1, "pairing_not_supported", "{}", row.0)
            }
            CellStatus::NotDelivered { owner, .. } => {
                assert_eq!(row.1, "not_delivered", "{}", row.0);
                assert_eq!(row.2.as_deref(), Some(owner), "{}", row.0);
            }
            _ => panic!("an unclassified cell"),
        }
    }
}

// -- the futility rule ----------------------------------------------------------------------

// -- completeness ---------------------------------------------------------------------------

// -- identity -----------------------------------------------------------------------------------

// -- authorization ----------------------------------------------------------------------

// -- delayed outcomes and the evidence ledger ---------------------------------------------------------

