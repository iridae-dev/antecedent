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

use antecedent_contract::adaptive_design::{CellStatus, procedure_cells, procedure_status};

// -- the matrix ----------------------------------------------------------------------------

#[test]
fn the_executable_matrix_lists_every_cell_once_and_classifies_each() {
    let cells = procedure_cells();
    assert_eq!(cells.len(), 600, "every combination of the four axes");
    let mut ids: Vec<String> = cells.iter().map(|cell| cell.identifier()).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), cells.len(), "no cell is listed twice");
    let (mut supported, mut incoherent, mut pairing, mut delivered) = (0, 0, 0, 0);
    for cell in &cells {
        match procedure_status(cell) {
            CellStatus::Supported { paradigms } => {
                assert!(!paradigms.is_empty(), "{}", cell.identifier());
                supported += 1;
            }
            CellStatus::Incoherent { .. } => incoherent += 1,
            CellStatus::PairingNotSupported { .. } => pairing += 1,
            CellStatus::NotDelivered { owner, .. } => {
                assert!(!owner.is_empty(), "{}", cell.identifier());
                delivered += 1;
            }
            _ => panic!("an unclassified cell"),
        }
    }
    assert_eq!((supported, incoherent, pairing, delivered), (12, 360, 20, 208));
}

// -- the futility rule ----------------------------------------------------------------------

// -- completeness ---------------------------------------------------------------------------

// -- identity -----------------------------------------------------------------------------------

// -- authorization ----------------------------------------------------------------------

// -- delayed outcomes and the evidence ledger ---------------------------------------------------------
