// SPDX-License-Identifier: MIT OR Apache-2.0
//! Snapshot plain float64 ndarrays without round-tripping through Python scalars.
//! Keep PyO3's sequence conversion for subclasses (which can override indexing),
//! other dtypes and buffers we cannot safely borrow. No borrow survives extraction.
use numpy::{
    Element, PyArray1, PyArrayMethods, PyReadonlyArray, PyUntypedArrayMethods, ndarray::Dimension,
};
use pyo3::prelude::*;
use pyo3::types::PyList;
use std::borrow::Cow;

/// Borrow only in logical row-major order. NumPy's as_slice alone also
/// accepts Fortran-contiguous storage. Take ownership before detaching.
pub(crate) fn logical<'a, T: Element + Copy, D: Dimension>(
    array: &'a PyReadonlyArray<'_, T, D>,
) -> Cow<'a, [T]> {
    if array.is_c_contiguous()
        && let Ok(slice) = array.as_slice()
    {
        Cow::Borrowed(slice)
    } else {
        Cow::Owned(array.as_array().iter().copied().collect())
    }
}

pub(crate) fn values(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(array) = obj.cast_exact::<PyArray1<f64>>()
        && array.is_aligned()
        && let Ok(read) = array.try_readonly()
    {
        return Ok(logical(&read).into_owned());
    }
    obj.extract()
}

pub(crate) fn optional_values(obj: &Bound<'_, PyAny>) -> PyResult<Option<Vec<f64>>> {
    if obj.is_none() { Ok(None) } else { values(obj).map(Some) }
}

pub(crate) fn columns(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    if let Ok(list) = obj.cast_exact::<PyList>() {
        // Every element is leased, aliases included, before any is copied.
        let mut bytes = 0_u64;
        for column in list.iter() {
            let rows = column
                .cast_exact::<PyArray1<f64>>()
                .map_or_else(|_| column.len(), |array| Ok(array.len()))?;
            bytes = bytes.saturating_add(crate::ingest::f64_copy_bytes(&[rows]));
        }
        let ctx = crate::execution_api::context(0);
        let _lease = crate::ingest::retain_copy_bytes(&ctx, bytes)?;
        return list.iter().map(|column| values(&column)).collect();
    }
    obj.extract()
}
