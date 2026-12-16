// SPDX-License-Identifier: MIT OR Apache-2.0
//! Snapshot plain float64 ndarrays without round-tripping through Python scalars.
//! Keep PyO3's sequence conversion for subclasses (which can override indexing),
//! other dtypes and buffers we cannot safely borrow. No borrow survives extraction.
use numpy::{PyArray1, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyList;

pub(crate) fn values(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(array) = obj.cast_exact::<PyArray1<f64>>()
        && array.is_aligned()
        && let Ok(read) = array.try_readonly()
    {
        if let Ok(slice) = read.as_slice() {
            return Ok(slice.to_vec());
        }
        // Follow logical order for stepped, reversed and broadcast views.
        return Ok(read.as_array().iter().copied().collect());
    }
    obj.extract()
}

pub(crate) fn optional_values(obj: &Bound<'_, PyAny>) -> PyResult<Option<Vec<f64>>> {
    if obj.is_none() { Ok(None) } else { values(obj).map(Some) }
}

pub(crate) fn columns(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    if let Ok(list) = obj.cast_exact::<PyList>() {
        return list.iter().map(|column| values(&column)).collect();
    }
    obj.extract()
}
