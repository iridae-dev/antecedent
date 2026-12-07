//! Immutable Python table snapshots. Numeric buffers cross the ownership boundary once.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::data::{F64Buffer, OwnedColumn, OwnedColumnarStorage, TableView};
use antecedent::prelude::{TabularData, VariableId};
use pyo3::prelude::*;

/// Owned nanosecond indices, shared with event preparation without another input copy.
#[pyclass(name = "_IndexSnapshot", frozen)]
pub(crate) struct IndexSnapshot {
    pub(crate) values: Arc<[i64]>,
    pub(crate) retention: Arc<antecedent::execution::Retention>,
}

#[pymethods]
impl IndexSnapshot {
    #[new]
    fn new(values: &Bound<'_, PyAny>) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let len = values.len()?;
            let bytes = u64::try_from(len)
                .ok()
                .and_then(|len| len.checked_mul(8))
                .ok_or_else(|| crate::value_err("event index size overflow"))?;
            let mut ctx = antecedent::prelude::ExecutionContext::production_default(1);
            crate::execution_api::apply(&mut ctx);
            let retention = Arc::new(
                antecedent::execution::retain_bounded(&ctx, bytes, std::time::Duration::ZERO)
                    .map_err(|error| match error {
                        antecedent::execution::AdmissionRefusal::Cancelled => {
                            crate::py_err(antecedent::CausalError::Cancelled { stage: "ingest" })
                        }
                        error @ antecedent::execution::AdmissionRefusal::Refused(_) => {
                            crate::CausalResourceError::new_err(error.to_string())
                        }
                    })?,
            );
            let values = if let Ok(array) = values.extract::<numpy::PyReadonlyArray1<'_, i64>>() {
                match array.as_slice() {
                    Ok(slice) => Arc::from(slice),
                    Err(_) => array.as_array().iter().copied().collect(),
                }
            } else {
                Arc::from(values.extract::<Vec<i64>>()?)
            };
            Ok(Self { values, retention })
        })
    }

    fn __len__(&self) -> usize {
        self.values.len()
    }
}

/// A column view pins its original table. The buffer protocol is read-only in ffi.rs.
#[pyclass(name = "_SnapshotColumn", frozen)]
pub(crate) struct SnapshotColumn {
    pub(crate) table: Arc<TabularData>,
    pub(crate) id: VariableId,
}

impl SnapshotColumn {
    pub(crate) fn buffer(&self) -> PyResult<F64Buffer> {
        match self.table.storage().columns().get(self.id.as_usize()) {
            Some(OwnedColumn::Float64(column)) => Ok(column.values.clone()),
            _ => Err(crate::value_err("snapshot column is not numeric")),
        }
    }

    pub(crate) fn values(&self) -> PyResult<&[f64]> {
        match self.table.storage().columns().get(self.id.as_usize()) {
            Some(OwnedColumn::Float64(column)) => Ok(column.values.as_slice()),
            _ => Err(crate::value_err("snapshot column is not a numeric column")),
        }
    }
}

#[pymethods]
impl SnapshotColumn {
    fn __len__(&self) -> usize {
        self.table.row_count()
    }

    fn __getitem__(&self, index: isize) -> PyResult<f64> {
        crate::catch_ffi(|| {
            let len = isize::try_from(self.table.row_count())
                .map_err(|_| crate::value_err("snapshot row count exceeds Python index range"))?;
            let index = if index < 0 { index.checked_add(len) } else { Some(index) };
            let values = self.values()?;
            let value = index.and_then(|i| usize::try_from(i).ok()).and_then(|i| values.get(i));
            value
                .copied()
                .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("snapshot row out of range"))
        })
    }

    #[getter]
    fn name(&self) -> PyResult<String> {
        self.table.schema().get(self.id).map(|v| v.name.to_string()).map_err(crate::py_err)
    }
}

#[pyclass(name = "_TableSnapshot", frozen)]
pub(crate) struct TableSnapshot {
    data: Arc<TabularData>,
    copied_bytes: u64,
    borrowed_bytes: u64,
}

impl TableSnapshot {
    /// Expose an already owned native binding; cloning its columns copies no observations.
    pub(crate) fn from_native(data: TabularData) -> Self {
        Self { data: Arc::new(data), copied_bytes: 0, borrowed_bytes: 0 }
    }

    /// A native producer that allocated these numeric columns during preparation.
    pub(crate) fn from_native_copied(data: TabularData, copied_bytes: u64) -> Self {
        Self { data: Arc::new(data), copied_bytes, borrowed_bytes: 0 }
    }
}

#[pymethods]
impl TableSnapshot {
    #[new]
    #[pyo3(signature = (names, columns, *, borrow=false))]
    fn new(names: Vec<String>, columns: Vec<Bound<'_, PyAny>>, borrow: bool) -> PyResult<Self> {
        crate::catch_ffi(|| {
            if let Some(data) = from_columns(&names, &columns)? {
                return Ok(Self { data: Arc::new(data), copied_bytes: 0, borrowed_bytes: 0 });
            }
            if names.len() != columns.len() || columns.is_empty() {
                return Err(crate::value_err("snapshot needs one nonempty column per name"));
            }
            let rows = columns[0].len()?;
            let mut arrow = true;
            for column in &columns {
                if column.len()? != rows {
                    return Err(crate::value_err("snapshot columns must have equal lengths"));
                }
                arrow &= column.hasattr("__arrow_c_array__")?;
            }
            let numeric = if arrow {
                None
            } else {
                Some(
                    columns
                        .iter()
                        .map(crate::NumericColumn::from_object)
                        .collect::<PyResult<Vec<_>>>()?,
                )
            };
            let shared = numeric
                .as_ref()
                .map(|columns| {
                    columns
                        .iter()
                        .map(|column| match column {
                            crate::NumericColumn::F64(array) => {
                                numpy_buffer(array).map(|buffer| buffer.is_some())
                            }
                            _ => Ok(false),
                        })
                        .collect::<PyResult<Vec<_>>>()
                })
                .transpose()?
                .unwrap_or_else(|| vec![false; columns.len()]);
            let allocated = shared.iter().filter(|shared| !**shared).count();
            let bytes_to_retain = rows
                .checked_mul(allocated)
                .and_then(|count| count.checked_mul(8))
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or_else(|| crate::value_err("snapshot size overflow"))?;
            let mut ctx = antecedent::prelude::ExecutionContext::production_default(1);
            crate::execution_api::apply(&mut ctx);
            let retention = Arc::new(
                antecedent::execution::retain_bounded(
                    &ctx,
                    bytes_to_retain,
                    std::time::Duration::ZERO,
                )
                .map_err(|error| match error {
                    antecedent::execution::AdmissionRefusal::Cancelled => {
                        crate::py_err(antecedent::CausalError::Cancelled { stage: "ingest" })
                    }
                    error @ antecedent::execution::AdmissionRefusal::Refused(_) => {
                        crate::CausalResourceError::new_err(error.to_string())
                    }
                })?,
            );
            // Arrow can alias writable NumPy arrays. Default snapshots therefore take
            // ownership too; only the explicit borrow constructor accepts that contract.
            let (mut data, borrowed, copied_bytes) = if let Some(numeric) = numeric {
                let loaded = crate::numeric_columns_to_batch(&names, &numeric)?.loaded()?;
                (loaded.data, None, loaded.receipt.bytes_copied)
            } else if borrow {
                let (data, borrowed) = crate::borrowing_tabular_from_py_columns(names, columns)?;
                (data, borrowed, bytes_to_retain.saturating_sub(borrowed.unwrap_or(0)))
            } else {
                (crate::funded_tabular_from_py_columns(names, columns)?, None, bytes_to_retain)
            };
            let storage = data.storage();
            let columns = storage
                .columns()
                .iter()
                .cloned()
                .enumerate()
                .map(|(index, column)| match column {
                    OwnedColumn::Float64(mut column) => {
                        if !shared[index] {
                            column.values =
                                antecedent::data::buffer_with_retention(column.values, &retention);
                        }
                        OwnedColumn::Float64(column)
                    }
                    column => column,
                })
                .collect();
            data = TabularData::new(
                OwnedColumnarStorage::try_new(
                    storage.schema().clone(),
                    columns,
                    storage.analysis_mask().cloned(),
                    storage.weights().map(Arc::from),
                )
                .map_err(crate::py_err)?,
            );
            // The columns hold the lease where a view can outlive the table; the table holds it
            // whatever its column types.
            let data = antecedent::data::with_retention(data, &retention);
            let borrowed_bytes = if borrow { borrowed.unwrap_or(0) } else { 0 };
            Ok(Self { data: Arc::new(data), copied_bytes, borrowed_bytes })
        })
    }

    #[getter]
    fn column_names(&self) -> Vec<String> {
        self.data.schema().variables().iter().map(|v| v.name.to_string()).collect()
    }

    #[getter]
    fn row_count(&self) -> usize {
        self.data.row_count()
    }

    #[getter]
    fn bytes_copied(&self) -> u64 {
        self.copied_bytes
    }

    #[getter]
    fn bytes_borrowed(&self) -> u64 {
        self.borrowed_bytes
    }

    /// Bind checked event preparation to exactly the numeric projection provided here.
    fn with_temporal_preparation(
        &self,
        request: &str,
        period: i64,
        outcome: &str,
        covariates: Vec<String>,
    ) -> PyResult<Self> {
        let raw: serde_json::Value =
            serde_json::from_str(request).map_err(|e| crate::value_err(e.to_string()))?;
        let prepared =
            antecedent::analysis::temporal_panel::prepare(&raw).map_err(crate::value_err)?;
        let rows =
            prepared["rows"].as_array().ok_or_else(|| crate::value_err("invalid prepared rows"))?;
        let selected: Vec<_> = rows
            .iter()
            .filter(|r| {
                r["opportunity"]["eligible"] == true
                    && r["opportunity"]["period"].as_i64() == Some(period)
            })
            .collect();
        if selected.is_empty() || selected.len() != self.data.row_count() {
            return Err(crate::value_err("prepared projection row mismatch"));
        }
        let mut names = vec!["assignment".to_owned(), outcome.to_owned()];
        names.extend(covariates.iter().cloned());
        if self
            .data
            .schema()
            .variables()
            .iter()
            .map(|v| v.name.as_ref())
            .ne(names.iter().map(String::as_str))
        {
            return Err(crate::value_err("prepared projection schema mismatch"));
        }
        for (index, name) in names.iter().enumerate() {
            let id = VariableId::from_raw(
                u32::try_from(index).map_err(|_| crate::value_err("projection too wide"))?,
            );
            let actual = self.data.float64_values(id).map_err(crate::py_err)?;
            for (row, value) in selected.iter().zip(actual) {
                let expected = if index == 0 {
                    if row["assignment"].as_i64().is_some_and(|x| x.unsigned_abs() > (1_u64 << 53))
                    {
                        return Err(crate::value_err(
                            "numeric assignment cannot be represented exactly",
                        ));
                    }
                    row["assignment"].as_f64()
                } else {
                    let section = if index == 1 { "outcomes" } else { "covariates" };
                    row[section]
                        .as_array()
                        .and_then(|values| values.iter().find(|v| v[0].as_str() == Some(name)))
                        .and_then(|v| v[1].as_f64())
                };
                if expected != Some(value) {
                    return Err(crate::value_err("prepared projection values mismatch"));
                }
            }
        }
        let lineage = antecedent::data::PreparationLineage {
            source_snapshot: raw["source_snapshot"]
                .as_str()
                .ok_or_else(|| crate::value_err("source snapshot missing"))?
                .into(),
            declaration: Some(serde_json::json!({"kind":"temporal_panel.v1", "time_origin":raw["time_origin"], "cutoff":raw["cutoff"], "period":period, "outcome":outcome, "covariates":covariates}).to_string().into()),
            preparation_identity: prepared["identity"]
                .as_str()
                .ok_or_else(|| crate::value_err("preparation identity missing"))?
                .into(),
        };
        Ok(Self {
            data: Arc::new((*self.data).clone().with_preparation_lineage(lineage)),
            copied_bytes: self.copied_bytes,
            borrowed_bytes: self.borrowed_bytes,
        })
    }

    fn column(&self, name: &str) -> PyResult<SnapshotColumn> {
        crate::catch_ffi(|| {
            let id = self
                .data
                .schema()
                .variables()
                .iter()
                .position(|v| &*v.name == name)
                .and_then(|i| u32::try_from(i).ok())
                .map(VariableId::from_raw)
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(name.to_owned()))?;
            Ok(SnapshotColumn { table: Arc::clone(&self.data), id })
        })
    }
}

/// Recover a snapshot column only when its complete numeric view is unchanged.
/// Owning the same allocation is insufficient: a slice or reordered view is new data.
fn snapshot_column(column: &Bound<'_, PyAny>) -> PyResult<Option<(Arc<TabularData>, VariableId)>> {
    if let Ok(snapshot) = column.extract::<PyRef<'_, SnapshotColumn>>() {
        return Ok(Some((Arc::clone(&snapshot.table), snapshot.id)));
    }
    let Ok(array) = column.extract::<numpy::PyReadonlyArray1<'_, f64>>() else {
        return Ok(None);
    };
    let view = array.as_array();
    if !view.is_standard_layout() {
        return Ok(None);
    }
    let mut owner = column.clone();
    for _ in 0..8 {
        if let Ok(snapshot) = owner.extract::<PyRef<'_, SnapshotColumn>>() {
            let buffer = snapshot.buffer()?;
            return Ok((buffer.len() == view.len() && buffer.as_ptr() == view.as_ptr())
                .then(|| (Arc::clone(&snapshot.table), snapshot.id)));
        }
        let next = if owner.is_instance_of::<pyo3::types::PyMemoryView>() {
            owner.getattr("obj")?
        } else if owner.is_instance_of::<numpy::PyArray1<f64>>() {
            owner.getattr("base")?
        } else {
            return Ok(None);
        };
        if next.is_none() {
            return Ok(None);
        }
        owner = next;
    }
    Ok(None)
}

/// Recognize complete native columns, including their unchanged NumPy views.
/// Preserve analysis masks, validity and weights with the table, not only its buffers.
/// Projection shares immutable storage; transformed or mixed inputs follow ordinary ingest.
pub(crate) fn from_columns(
    names: &[String],
    columns: &[Bound<'_, PyAny>],
) -> PyResult<Option<TabularData>> {
    if names.len() != columns.len() {
        return Err(crate::value_err("names and columns must have the same length"));
    }
    let Some(first) = columns.first() else { return Ok(None) };
    let Some((table, _)) = snapshot_column(first)? else { return Ok(None) };
    let mut ids = Vec::with_capacity(columns.len());
    for (name, column) in names.iter().zip(columns) {
        let Some((owner, id)) = snapshot_column(column)? else { return Ok(None) };
        if !Arc::ptr_eq(&table, &owner)
            || table.schema().get(id).map_err(crate::py_err)?.name.as_ref() != name.as_str()
        {
            // Sharing numeric allocations does not establish one scientific table
            // when names or owners differ. No mask/weights may be inferred then.
            return Ok(None);
        }
        ids.push(id);
    }
    let complete = ids.len() == table.schema().len()
        && ids.iter().enumerate().all(|(i, id)| id.as_usize() == i);
    Ok(Some(if complete {
        (*table).clone()
    } else {
        table.project(&ids).map_err(crate::py_err)?.0
    }))
}

pub(crate) fn register(module: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
    module.add_class::<IndexSnapshot>()?;
    module.add_class::<TableSnapshot>()?;
    module.add_class::<SnapshotColumn>()
}

/// A NumPy view over a complete snapshot column shares its proven native buffer.
/// Slices and arbitrary foreign arrays continue through the explicit ownership copy.
pub(crate) fn numpy_buffer(
    column: &numpy::PyReadonlyArray1<'_, f64>,
) -> PyResult<Option<F64Buffer>> {
    let Some((table, id)) = snapshot_column(column.as_any())? else { return Ok(None) };
    match table.storage().columns().get(id.as_usize()) {
        Some(OwnedColumn::Float64(column)) => Ok(Some(column.values.clone())),
        _ => Ok(None),
    }
}
