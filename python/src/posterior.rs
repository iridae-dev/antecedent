//! The decoded posterior artifact handed to Python consumers.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[allow(clippy::wildcard_imports, reason = "the binding uses the shared FFI prelude")]
use crate::*;

/// Decoded posterior artifact for Python consumers.
#[pyclass(frozen)]
pub(crate) struct PosteriorArtifact {
    #[pyo3(get)]
    pub(crate) n_draws: usize,
    #[pyo3(get)]
    pub(crate) mean: Vec<f64>,
    #[pyo3(get)]
    pub(crate) sd: Vec<f64>,
    #[pyo3(get)]
    pub(crate) q025: Vec<f64>,
    #[pyo3(get)]
    pub(crate) q975: Vec<f64>,
    pub(crate) draws: Vec<f64>,
    #[pyo3(get)]
    pub(crate) backend_id: String,
    #[pyo3(get)]
    pub(crate) identification: String,
    #[pyo3(get)]
    pub(crate) unidentified_mass: f64,
    /// Unevaluable mass; absent on historical artifacts that did not record it.
    #[pyo3(get)]
    pub(crate) unevaluable_mass: Option<f64>,
    /// Identified graph mass a latency tier left out of the envelope subsample.
    #[pyo3(get)]
    pub(crate) subsampled_out_mass: f64,
    #[pyo3(get)]
    pub(crate) converged: bool,
    #[pyo3(get)]
    pub(crate) hessian_condition: f64,
    #[pyo3(get)]
    pub(crate) quantity_names: Vec<String>,
    /// Source active minus control contrast for effect-to-slope hydration.
    #[pyo3(get)]
    pub(crate) treatment_contrast: Option<f64>,
    // Preserve roles, indices, and names across decode/encode. Python getters
    // return copies, so the decoded schema cannot drift from quantity_names.
    pub(crate) quantity_schema: Option<Vec<PosteriorQuantityWire>>,
}

// A single coordinate must not materialize every Python list in a wide posterior.
fn coordinate<T>(values: &[T], index: isize) -> PyResult<&T> {
    let i = if index < 0 {
        values.len().checked_add_signed(index)
    } else {
        usize::try_from(index).ok()
    };
    i.and_then(|i| values.get(i))
        .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("list index out of range"))
}

#[pymethods]
impl PosteriorArtifact {
    fn _name_at(&self, index: isize) -> PyResult<&str> {
        coordinate(&self.quantity_names, index).map(String::as_str)
    }

    fn _mean_at(&self, index: isize) -> PyResult<f64> {
        coordinate(&self.mean, index).copied()
    }

    fn _sd_at(&self, index: isize) -> PyResult<f64> {
        coordinate(&self.sd, index).copied()
    }

    fn _q025_at(&self, index: isize) -> PyResult<f64> {
        coordinate(&self.q025, index).copied()
    }

    fn _q975_at(&self, index: isize) -> PyResult<f64> {
        coordinate(&self.q975, index).copied()
    }

    fn _quantity_count(&self) -> usize {
        self.quantity_names.len()
    }

    fn _quantity_index(&self, name: &str) -> Option<usize> {
        let mut matches =
            self.quantity_names.iter().enumerate().filter(|(_, s)| s.as_str() == name);
        let (index, _) = matches.next()?;
        matches.next().is_none().then_some(index)
    }

    /// Posterior draws as a float64 array (one memcpy, no boxed floats). `numpy.asarray(artifact)`
    /// views the same storage through the buffer protocol without copying at all.
    #[getter]
    fn draws<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.draws)
    }

    /// Read-only float64 array over this artifact's own draw storage: no copy, and the array keeps
    /// the artifact alive. `draws` returns an independent writable copy instead.
    fn draws_view<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.py().import("numpy")?.call_method1("asarray", (slf,))
    }

    #[new]
    #[pyo3(signature = (
        n_draws,
        mean,
        sd,
        q025,
        q975,
        draws,
        backend_id,
        identification,
        quantity_names,
        unidentified_mass=0.0,
        converged=true,
        hessian_condition=f64::NAN,
        treatment_contrast=None,
        subsampled_out_mass=0.0,
        unevaluable_mass=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_draws: usize,
        #[pyo3(from_py_with = crate::float_buffers::values)] mean: Vec<f64>,
        #[pyo3(from_py_with = crate::float_buffers::values)] sd: Vec<f64>,
        #[pyo3(from_py_with = crate::float_buffers::values)] q025: Vec<f64>,
        #[pyo3(from_py_with = crate::float_buffers::values)] q975: Vec<f64>,
        #[pyo3(from_py_with = crate::float_buffers::values)] draws: Vec<f64>,
        backend_id: String,
        identification: String,
        quantity_names: Vec<String>,
        unidentified_mass: f64,
        converged: bool,
        hessian_condition: f64,
        treatment_contrast: Option<f64>,
        subsampled_out_mass: f64,
        unevaluable_mass: Option<f64>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let count =
                u32::try_from(n_draws).map_err(|_| crate::value_err("n_draws exceeds u32"))?;
            // Empty draws use the existing summary-only encoding, including when
            // supplied to the direct constructor.
            let draws_encoding = if draws.is_empty() { "none" } else { "f64_le_colmajor" };
            let meta = CausalPosteriorWire {
                quantities: quantity_names
                    .iter()
                    .map(|name| PosteriorQuantityWire::Effect { name: name.clone() })
                    .collect(),
                n_draws: count,
                mean,
                sd,
                q025,
                q975,
                identification,
                unidentified_mass,
                unevaluable_mass,
                subsampled_out_mass,
                backend_id,
                converged,
                hessian_condition,
                draws_encoding: draws_encoding.into(),
                treatment_contrast,
                preparation: None,
            };
            antecedent::io::posterior::validate_posterior_meta(&meta, Some(&draws))
                .map_err(|error| crate::value_err(error.to_string()))?;
            Ok(Self {
                n_draws,
                mean: meta.mean,
                sd: meta.sd,
                q025: meta.q025,
                q975: meta.q975,
                draws,
                backend_id: meta.backend_id,
                identification: meta.identification,
                unidentified_mass: meta.unidentified_mass,
                unevaluable_mass: meta.unevaluable_mass,
                subsampled_out_mass: meta.subsampled_out_mass,
                converged: meta.converged,
                hessian_condition: meta.hessian_condition,
                quantity_names,
                treatment_contrast: meta.treatment_contrast,
                quantity_schema: None,
            })
        })
    }

    /// Build a summary-only artifact (mean / SD / quantiles, no draws).
    ///
    /// For callers who only hold posterior moments (e.g. from a conjugate update
    /// computed elsewhere) and would otherwise have to fabricate a fake draws array
    /// just to construct an artifact. `n_draws` records the draw count the moments
    /// were computed from; no samples are stored. `encode_posterior_artifact` emits
    /// `draws_encoding = "none"` for artifacts built this way, and
    /// `decode_posterior_artifact` round-trips them back with an empty `draws`.
    /// Invalid summary shapes or values are refused at construction using the
    /// same checks as posterior encoding. Zero SD and the default NaN Hessian
    /// condition remain valid.
    /// Supply `treatment_contrast` (source active minus control) for an ATE
    /// summary that will be mapped onto a target regression slope.
    #[staticmethod]
    #[pyo3(signature = (
        n_draws,
        mean,
        sd,
        q025,
        q975,
        backend_id,
        identification,
        quantity_names,
        unidentified_mass=0.0,
        converged=true,
        hessian_condition=f64::NAN,
        treatment_contrast=None,
        subsampled_out_mass=0.0,
        unevaluable_mass=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_moments(
        n_draws: usize,
        #[pyo3(from_py_with = crate::float_buffers::values)] mean: Vec<f64>,
        #[pyo3(from_py_with = crate::float_buffers::values)] sd: Vec<f64>,
        #[pyo3(from_py_with = crate::float_buffers::values)] q025: Vec<f64>,
        #[pyo3(from_py_with = crate::float_buffers::values)] q975: Vec<f64>,
        backend_id: String,
        identification: String,
        quantity_names: Vec<String>,
        unidentified_mass: f64,
        converged: bool,
        hessian_condition: f64,
        treatment_contrast: Option<f64>,
        subsampled_out_mass: f64,
        unevaluable_mass: Option<f64>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let count =
                u32::try_from(n_draws).map_err(|_| crate::value_err("n_draws exceeds u32"))?;
            let meta = CausalPosteriorWire {
                quantities: quantity_names
                    .iter()
                    .map(|name| PosteriorQuantityWire::Effect { name: name.clone() })
                    .collect(),
                n_draws: count,
                mean,
                sd,
                q025,
                q975,
                identification,
                unidentified_mass,
                unevaluable_mass,
                subsampled_out_mass,
                backend_id,
                converged,
                hessian_condition,
                draws_encoding: "none".into(),
                treatment_contrast,
                preparation: None,
            };
            antecedent::io::posterior::validate_posterior_meta(&meta, None)
                .map_err(|error| crate::value_err(error.to_string()))?;
            Ok(Self {
                n_draws,
                mean: meta.mean,
                sd: meta.sd,
                q025: meta.q025,
                q975: meta.q975,
                draws: Vec::new(),
                backend_id: meta.backend_id,
                identification: meta.identification,
                unidentified_mass: meta.unidentified_mass,
                unevaluable_mass: meta.unevaluable_mass,
                subsampled_out_mass: meta.subsampled_out_mass,
                converged: meta.converged,
                hessian_condition: meta.hessian_condition,
                quantity_names,
                treatment_contrast: meta.treatment_contrast,
                quantity_schema: None,
            })
        })
    }

    /// Number of posterior draws (``n_draws``, independent of whether `draws` is populated).
    fn __len__(&self) -> usize {
        self.n_draws
    }

    /// NumPy array protocol — ``np.asarray(artifact)`` returns the flat posterior draws
    /// directly, without needing ``np.asarray(artifact.draws)``.
    ///
    /// `dtype` and `copy` match the NumPy 2 calling convention.
    /// Default / ``copy=False`` wraps the live `draws` buffer (no extra `Vec` clone).
    /// ``copy=True`` copies into a fresh NumPy-owned array.
    /// ``copy=None`` (default) copies only when a dtype cast requires it.
    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        dtype: Option<Bound<'py, PyAny>>,
        copy: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::catch_ffi(|| {
            // Tri-state: None = copy-if-needed, Some(false) = never, Some(true) = always.
            let force_copy = match &copy {
                Some(c) => Some(c.is_truthy()?),
                None => None,
            };
            let np = py.import("numpy")?;
            let float64 = np.getattr("float64")?;
            let arr = if force_copy == Some(true) {
                let draws = &slf.borrow().draws;
                PyArray1::from_slice(py, draws).into_any()
            } else {
                let mv = py.import("builtins")?.call_method1("memoryview", (slf,))?;
                np.getattr("asarray")?.call((mv, &float64), None)?
            };
            match dtype {
                None => Ok(arr),
                Some(dt) => match force_copy {
                    // copy=None → NumPy default (copy only if the cast requires it).
                    None => Ok(np.getattr("asarray")?.call((arr, dt), None)?),
                    Some(force) => {
                        // NumPy 2: forward explicit copy= so False cannot silently allocate.
                        // NumPy 1.x lacks copy=; fall back to an explicit same-dtype check.
                        let kwargs = PyDict::new(py);
                        kwargs.set_item("copy", force)?;
                        match np.getattr("asarray")?.call((&arr, &dt), Some(&kwargs)) {
                            Ok(out) => Ok(out),
                            Err(err) if !force => {
                                let msg = err.to_string();
                                if msg.contains("unexpected keyword argument")
                                    || msg.contains("copy")
                                {
                                    let cur = arr.getattr("dtype")?;
                                    if cur.eq(dt)? {
                                        Ok(arr)
                                    } else {
                                        Err(crate::value_err(
                                            "Unable to avoid a copy while casting PosteriorArtifact \
                                         dtype; pass copy=True to allow a conversion",
                                        ))
                                    }
                                } else {
                                    Err(err)
                                }
                            }
                            Err(err) => Err(err),
                        }
                    }
                },
            }
        })
    }
}
