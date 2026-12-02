//! Allocation-free admission using the generated matrix and a sorted index.

use super::SupportedCell;

struct MatrixRow {
    cell: SupportedCell,
    #[cfg_attr(not(test), allow(dead_code, reason = "read by the recipe currency test"))]
    candidate: bool,
}

struct MatrixStanding {
    /// An admitted compile recipe covers the cell and its records are current: a release build
    /// admits it.
    admitted: bool,
    /// An admitted compile recipe covers the cell, whatever the currency of its records: a
    /// development build admits it.
    development: bool,
    /// The evidence a release build lacks for the cell.
    missing: &'static [&'static str],
}

impl MatrixStanding {
    const fn admitted(&self) -> bool {
        if cfg!(feature = "development") { self.development } else { self.admitted }
    }
}

include!("../../../data/matrix_admission.rs");

pub(in crate::support) const fn supported() -> &'static [SupportedCell] {
    PUBLISHED
}

fn coordinate(row: &SupportedCell) -> [&'static str; 5] {
    [row.query, row.graph_class, row.structure, row.inference, row.validation]
}

fn row_index(key: [&str; 5]) -> Option<usize> {
    COORDINATE_ORDER
        .binary_search_by(|&i| coordinate(&MATRIX_ROWS[i].cell).cmp(&key))
        .ok()
        .map(|i| COORDINATE_ORDER[i])
}

pub(in crate::support) fn supported_cell(key: [&str; 5]) -> Option<&'static SupportedCell> {
    let index = row_index(key)?;
    STANDING[index].admitted().then_some(&MATRIX_ROWS[index].cell)
}

/// Whether the generated rows list the coordinate as a recipe: the generated data is current
/// when this agrees with `support::recipe` (checked in the support tests).
#[cfg(test)]
pub(in crate::support) fn is_candidate(key: [&str; 5]) -> bool {
    row_index(key).is_some_and(|index| MATRIX_ROWS[index].candidate)
}

/// The evidence a release build lacks for the cell: empty when a release build admits it. A
/// development build can admit a cell that still lists evidence here.
pub(in crate::support) fn missing_evidence(key: [&str; 5]) -> &'static [&'static str] {
    row_index(key)
        .map(|index| &STANDING[index])
        .filter(|standing| !standing.admitted)
        .map_or(&[], |standing| standing.missing)
}
