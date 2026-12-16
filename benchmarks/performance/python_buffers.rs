// SPDX-License-Identifier: MIT OR Apache-2.0
//! Isolate extraction from statistical work. Build as a development cdylib.
#[path = "../../python/src/float_buffers.rs"]
mod float_buffers;

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use std::hint::black_box;

#[pyfunction]
fn baseline<'py>(py: Python<'py>, x: Vec<f64>) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_vec(py, x)
}

#[pyfunction]
fn snapshot<'py>(
    py: Python<'py>,
    #[pyo3(from_py_with = float_buffers::values)] x: Vec<f64>,
) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_vec(py, x)
}

#[pyfunction]
fn native(x: PyReadonlyArray1<'_, f64>, repeats: usize) -> PyResult<f64> {
    let source = x.as_slice()?;
    let start = std::time::Instant::now();
    for _ in 0..repeats {
        black_box(black_box(source).to_vec());
    }
    Ok(start.elapsed().as_secs_f64() / repeats as f64)
}

#[pyfunction]
fn nested(
    #[pyo3(from_py_with = float_buffers::columns)] x: Vec<Vec<f64>>,
    #[pyo3(from_py_with = float_buffers::optional_values)] y: Option<Vec<f64>>,
) -> (Vec<Vec<f64>>, Option<Vec<f64>>) {
    (x, y)
}

#[pymodule]
fn python_buffers(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(baseline, m)?)?;
    m.add_function(wrap_pyfunction!(snapshot, m)?)?;
    m.add_function(wrap_pyfunction!(native, m)?)?;
    m.add_function(wrap_pyfunction!(nested, m)?)?;
    Ok(())
}
