//! Row selection and column transform helpers shared by estimators / refuters.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::execution_attempt::{PhysicalEvent, record_physical};
use std::sync::Arc;

use antecedent_core::{
    CausalSchemaBuilder, MeasurementSpec, RoleHint, SmallRoleSet, ValueType, VariableId,
};

use crate::column::{ColumnView, Float64Column, OwnedColumn, ValidityBitmap};
use crate::dataset::TabularData;
use crate::error::DataError;
use crate::table::TableView;

impl TabularData {
    /// Row mask: analysis mask ∩ validity of every listed column.
    ///
    /// # Errors
    ///
    /// Unknown variables, or no remaining complete cases.
    pub fn complete_case_mask(&self, ids: &[VariableId]) -> Result<Vec<bool>, DataError> {
        let mut keep = Vec::new();
        self.complete_case_mask_into(ids, &mut keep)?;
        Ok(keep)
    }

    /// [`Self::complete_case_mask`] into a caller-owned buffer (cleared and refilled), so
    /// repeated refute-path calls can reuse one allocation.
    ///
    /// # Errors
    ///
    /// Unknown variables, or no remaining complete cases.
    pub fn complete_case_mask_into(
        &self,
        ids: &[VariableId],
        out: &mut Vec<bool>,
    ) -> Result<(), DataError> {
        let n = self.row_count();
        let mut parts = Vec::new();
        if let Some(mask) = self.storage().analysis_mask().filter(|mask| !mask.is_all_valid()) {
            record_physical(PhysicalEvent::Scan, 1);
            parts.push(mask);
        }
        let columns = ids.iter().try_for_each(|&id| {
            let validity = self.column(id)?.validity();
            if !validity.is_all_valid() {
                record_physical(PhysicalEvent::Scan, 1);
                parts.push(validity);
            }
            Ok::<_, DataError>(())
        });

        out.clear();
        let combined;
        let keep = match parts.as_slice() {
            [] => None,
            [only] => Some(*only),
            _ => {
                combined = ValidityBitmap::intersection(n, &parts)?;
                Some(&combined)
            }
        };
        out.resize(n, true);
        if let Some(keep) = keep {
            for row in keep.iter_invalid() {
                out[row] = false;
            }
        }
        // Expose the intersection up through the first failing column, as before.
        columns?;
        if !out.iter().any(|k| *k) {
            return Err(DataError::EmptySelection {
                context: "complete-case mask after validity/analysis filtering",
            });
        }
        Ok(())
    }

    /// Extract float64 values for rows where `keep[i]` is true.
    ///
    /// # Errors
    ///
    /// Unknown / non-float64 column, or keep length mismatch.
    pub fn float64_masked(&self, id: VariableId, keep: &[bool]) -> Result<Vec<f64>, DataError> {
        if keep.len() != self.row_count() {
            return Err(DataError::LengthMismatch {
                expected: self.row_count(),
                actual: keep.len(),
                context: "complete-case keep mask",
            });
        }
        let ColumnView::Float64(c) = self.column(id)? else {
            return Err(DataError::TypeMismatch { id, expected: "float64" });
        };
        let mut out = Vec::with_capacity(keep.iter().filter(|k| **k).count());
        for (i, &k) in keep.iter().enumerate() {
            if k {
                out.push(c.values[i]);
            }
        }
        Ok(out)
    }

    /// Replace one float64 column; preserve other columns, analysis mask, and weights.
    ///
    /// The replacement column is valid everywhere except its `NaN` rows.
    ///
    /// # Errors
    ///
    /// Unknown id, length mismatch, or non-float target.
    pub fn with_replaced_float(
        &self,
        id: VariableId,
        values: Arc<[f64]>,
    ) -> Result<Self, DataError> {
        self.with_replaced_floats(&[(id, values)])
    }

    /// Replace several float64 columns in **one** storage rebuild; preserve other columns,
    /// analysis mask, and weights (each copied once, not once per replaced column — this is
    /// the bulk form bootstrap resampling should use instead of chaining
    /// [`Self::with_replaced_float`]).
    ///
    /// Replacements apply in order against the same column set (ids are expected to be
    /// distinct; a repeated id keeps the last entry). Each replacement column is valid
    /// everywhere except its `NaN` rows.
    ///
    /// # Errors
    ///
    /// Unknown id, length mismatch, or non-float target.
    pub fn with_replaced_floats(
        &self,
        replacements: &[(VariableId, Arc<[f64]>)],
    ) -> Result<Self, DataError> {
        let n = self.row_count();
        let storage = self.storage();
        let mut cols: Vec<OwnedColumn> = storage.columns().to_vec();
        for (id, values) in replacements {
            let id = *id;
            if values.len() != n {
                return Err(DataError::LengthMismatch {
                    expected: n,
                    actual: values.len(),
                    context: "replacement float column",
                });
            }
            let idx = id.as_usize();
            if idx >= cols.len() {
                return Err(DataError::UnknownVariable { id });
            }
            if !matches!(cols[idx], OwnedColumn::Float64(_)) {
                return Err(DataError::TypeMismatch { id, expected: "float64" });
            }
            cols[idx] = OwnedColumn::Float64(Float64Column::new(
                id,
                Arc::clone(values),
                ValidityBitmap::all_valid(n),
            )?);
        }
        let storage = storage.derive(
            storage.schema().clone(),
            cols,
            storage.analysis_mask().cloned(),
            storage.weights_arc().cloned(),
        )?;
        Ok(Self::new(storage))
    }

    /// Restrict analysis to rows where `mask` is valid, intersected (AND) with any existing
    /// analysis mask; preserves columns, validity, and weights.
    ///
    /// # Errors
    ///
    /// Mask length mismatch.
    pub fn with_analysis_mask(&self, mask: ValidityBitmap) -> Result<Self, DataError> {
        let storage = self.storage();
        let n = storage.row_count();
        if mask.len() != n {
            return Err(DataError::LengthMismatch {
                expected: n,
                actual: mask.len(),
                context: "analysis mask",
            });
        }
        let combined = match storage.analysis_mask() {
            Some(existing) => {
                let mut bytes = vec![0u8; n.div_ceil(8)];
                for i in 0..n {
                    if existing.is_valid(i) && mask.is_valid(i) {
                        bytes[i / 8] |= 1 << (i % 8);
                    }
                }
                ValidityBitmap::from_bytes(bytes, n)?
            }
            None => mask,
        };
        let new_storage = storage.derive(
            storage.schema().clone(),
            storage.columns().to_vec(),
            Some(combined),
            storage.weights_arc().cloned(),
        )?;
        Ok(Self::new(new_storage))
    }

    /// Attach observation weights (one per row), replacing any existing ones; preserves
    /// columns, validity and the analysis mask. The weights enter the table's content
    /// identity, so a table with other weights is another table.
    ///
    /// # Errors
    ///
    /// A weight count that is not the row count, or weights that are not finite and
    /// non-negative with positive total over the analysis rows
    /// ([`DataError::InvalidWeights`] names the first offending row).
    pub fn with_weights(&self, weights: Arc<[f64]>) -> Result<Self, DataError> {
        let storage = self.storage();
        if weights.len() != storage.row_count() {
            return Err(DataError::LengthMismatch {
                expected: storage.row_count(),
                actual: weights.len(),
                context: "observation weights",
            });
        }
        let new_storage = storage.derive(
            storage.schema().clone(),
            storage.columns().to_vec(),
            storage.analysis_mask().cloned(),
            Some(weights),
        )?;
        Ok(Self::new(new_storage))
    }

    /// Append a continuous float64 covariate; preserve existing columns/mask/weights.
    ///
    /// # Errors
    ///
    /// Length mismatch or schema construction failure.
    pub fn with_appended_float(
        &self,
        name: &str,
        values: Arc<[f64]>,
    ) -> Result<(Self, VariableId), DataError> {
        let n = self.row_count();
        if values.len() != n {
            return Err(DataError::LengthMismatch {
                expected: n,
                actual: values.len(),
                context: "appended float column",
            });
        }
        let storage = self.storage();
        let mut builder = CausalSchemaBuilder::new();
        for v in storage.schema().variables() {
            builder
                .add_variable(
                    Arc::clone(&v.name),
                    v.value_type.clone(),
                    v.role_hints,
                    v.unit.clone(),
                    v.category_domain,
                    v.measurement.clone(),
                )
                .map_err(DataError::from)?;
        }
        builder
            .add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .map_err(DataError::from)?;
        let schema = builder.build().map_err(DataError::from)?;
        let new_id = VariableId::from_raw(
            u32::try_from(schema.len() - 1)
                .map_err(|_| DataError::overflow("schema variable count as VariableId"))?,
        );
        let mut cols: Vec<OwnedColumn> = storage.columns().to_vec();
        cols.push(OwnedColumn::Float64(Float64Column::new(
            new_id,
            values,
            ValidityBitmap::all_valid(n),
        )?));
        let storage = storage.derive(
            schema,
            cols,
            storage.analysis_mask().cloned(),
            storage.weights_arc().cloned(),
        )?;
        Ok((Self::new(storage), new_id))
    }
}
