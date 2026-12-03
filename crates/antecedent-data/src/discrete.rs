//! Discrete column reader: one column as level codes.
//!
//! Every estimator that treats a column as a finite-domain variable (empirical
//! transport tables, the functional-distribution estimator) reads it through this
//! one function, so they agree on which rows are missing: a row is missing when its
//! cell is invalid **or** the row lies outside the storage analysis mask.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;

use antecedent_core::{Value, VariableId};

use crate::column::ColumnView;
use crate::dataset::TabularData;
use crate::error::DataError;
use crate::table::TableView;

/// A discrete column as level codes.
#[derive(Clone, Debug, PartialEq)]
pub struct DiscreteColumn {
    /// Per row, the index into [`Self::levels`], or [`Self::MISSING`] for a row whose cell
    /// is invalid or outside the analysis mask.
    pub codes: Vec<u32>,
    /// Distinct observed values in order of first appearance (missing rows contribute
    /// none); `codes` index into it.
    pub levels: Vec<Value>,
}

impl DiscreteColumn {
    /// Code of a missing (invalid or masked-out) row.
    pub const MISSING: u32 = u32::MAX;

    /// Value of row `row`, or `None` when it is missing.
    #[must_use]
    pub fn value(&self, row: usize) -> Option<&Value> {
        match self.codes.get(row).copied() {
            Some(code) if code != Self::MISSING => self.levels.get(code as usize),
            _ => None,
        }
    }
}

/// Most levels found by a scan of the levels seen so far before a hash index is built.
const SCANNED_LEVELS: usize = 16;

/// Distinct values in order of first appearance, with the code of each.
///
/// A column of few levels is coded by comparing each cell with the levels seen so far, which
/// is cheaper than hashing it; past [`SCANNED_LEVELS`] levels a hash index takes over. Both
/// compare values as [`Value`]'s equality does, so the codes and levels are the same.
#[derive(Default)]
struct LevelIndex {
    levels: Vec<Value>,
    index: Option<HashMap<Value, u32>>,
}

impl LevelIndex {
    fn code(&mut self, value: Value) -> Result<u32, DataError> {
        let found = match &self.index {
            None => self
                .levels
                .iter()
                .position(|level| *level == value)
                .and_then(|at| u32::try_from(at).ok()),
            Some(index) => index.get(&value).copied(),
        };
        if let Some(code) = found {
            return Ok(code);
        }
        let code = u32::try_from(self.levels.len())
            .ok()
            .filter(|&c| c != DiscreteColumn::MISSING)
            .ok_or(DataError::overflow("discrete column level count as u32 codes"))?;
        if let Some(index) = &mut self.index {
            index.insert(value.clone(), code);
        } else if self.levels.len() == SCANNED_LEVELS {
            self.index =
                Some(self.levels.iter().cloned().zip(0..).chain([(value.clone(), code)]).collect());
        }
        self.levels.push(value);
        Ok(code)
    }
}

impl TabularData {
    /// Read column `id` as a discrete variable: float64, int64 or categorical cells become
    /// level codes; rows that are invalid or outside the analysis mask are
    /// [`DiscreteColumn::MISSING`].
    ///
    /// # Errors
    ///
    /// Unknown variable, a column type that is not float64 / int64 / categorical, or more
    /// distinct values than a `u32` code can index.
    pub fn discrete_column(&self, id: VariableId) -> Result<DiscreteColumn, DataError> {
        let view = self.column(id)?;
        let n = view.len();
        let validity = view.validity();
        let mask = self.storage().analysis_mask();
        let analyzed = |i: usize| validity.is_valid(i) && mask.is_none_or(|m| m.is_valid(i));
        let mut levels = LevelIndex::default();
        let mut codes = Vec::with_capacity(n);
        let mut push = |value: Value| levels.code(value);
        match view {
            ColumnView::Float64(c) => {
                for i in 0..n {
                    codes.push(if analyzed(i) {
                        push(Value::f64(c.values[i]))?
                    } else {
                        DiscreteColumn::MISSING
                    });
                }
            }
            ColumnView::Int64(c) => {
                for i in 0..n {
                    codes.push(if analyzed(i) {
                        push(Value::Int64(c.values[i]))?
                    } else {
                        DiscreteColumn::MISSING
                    });
                }
            }
            ColumnView::Categorical(c) => {
                for i in 0..n {
                    codes.push(if analyzed(i) {
                        push(Value::Category(c.codes[i].raw()))?
                    } else {
                        DiscreteColumn::MISSING
                    });
                }
            }
            _ => {
                return Err(DataError::TypeMismatch {
                    id,
                    expected: "float64, int64 or categorical",
                });
            }
        }
        Ok(DiscreteColumn { codes, levels: levels.levels })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_follow_first_appearance_and_mark_masked_rows() {
        let data = TabularData::from_f64_columns([("x", &[5.0, 2.0, 9.0, 5.0, 2.0][..])]).unwrap();
        // Row 2 (the only 9.0) and row 3 are outside the analysis mask.
        let mask = crate::column::ValidityBitmap::from_bytes(vec![0b1_0011_u8], 5).unwrap();
        let masked = data.with_analysis_mask(mask).unwrap();
        let col = masked.discrete_column(VariableId::from_raw(0)).unwrap();
        // Masked rows are missing and contribute no level: 9.0 is not a level, and 5.0
        // and 2.0 keep their first-seen codes.
        assert_eq!(col.codes, vec![0, 1, DiscreteColumn::MISSING, DiscreteColumn::MISSING, 1]);
        assert_eq!(col.levels, vec![Value::f64(5.0), Value::f64(2.0)]);
        assert_eq!(col.value(4), Some(&Value::f64(2.0)));
        assert_eq!(col.value(2), None);
        assert_eq!(col.value(99), None);
        // Unmasked, every row has a level and 9.0 is one of them.
        let full = data.discrete_column(VariableId::from_raw(0)).unwrap();
        assert_eq!(full.levels, vec![Value::f64(5.0), Value::f64(2.0), Value::f64(9.0)]);
        assert_eq!(full.codes, vec![0, 1, 2, 0, 1]);
    }

    /// Past the scanned levels the hash index codes the same values the same way: levels in
    /// order of first appearance, `-0.0` and `0.0` distinct as `Value` compares them.
    #[test]
    fn many_levels_code_as_first_appearance() {
        let cells: Vec<f64> =
            (0..200).map(|i| f64::from((i * 7) % 41) - 20.0).chain([-0.0, 0.0]).collect();
        let data = TabularData::from_f64_columns([("x", cells.as_slice())]).unwrap();
        let col = data.discrete_column(VariableId::from_raw(0)).unwrap();
        let mut levels: Vec<Value> = Vec::new();
        let mut codes = Vec::new();
        for &x in &cells {
            let value = Value::f64(x);
            let at = levels.iter().position(|l| *l == value).unwrap_or_else(|| {
                levels.push(value);
                levels.len() - 1
            });
            codes.push(u32::try_from(at).unwrap());
        }
        assert!(levels.len() > SCANNED_LEVELS);
        assert_eq!(col.levels, levels);
        assert_eq!(col.codes, codes);
    }

    #[test]
    fn codes_are_first_appearance_past_the_scanned_level_count() {
        // Levels arrive in descending order and repeat, crossing from the scanned list to the
        // index: every row's code is its value's first-appearance rank either way.
        let levels = 2 * SCANNED_LEVELS + 3;
        let values: Vec<f64> = (0..3 * levels).map(|i| -((i % levels) as f64)).collect();
        let data = TabularData::from_f64_columns([("x", values.as_slice())]).unwrap();
        let col = data.discrete_column(VariableId::from_raw(0)).unwrap();
        let expected: Vec<u32> =
            (0..3 * levels).map(|i| u32::try_from(i % levels).unwrap()).collect();
        assert_eq!(col.codes, expected);
        assert_eq!(col.levels.len(), levels);
    }
}
