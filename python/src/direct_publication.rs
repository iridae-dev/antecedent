//! Provenance of deprecated raw Rust bindings, scoped to the actual native call.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;

use antecedent::support::{
    RawNativeEvidence,
    raw_native::{RawNativeError, RawNativeResult},
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

type Publisher = (
    &'static str,
    &'static str,
    bool,
    &'static str,
    &'static str,
    Vec<&'static str>,
    std::collections::BTreeMap<String, &'static str>,
);

enum Capture {
    Inactive,
    Empty,
    One(RawNativeEvidence),
    Ambiguous,
}

thread_local! {
    static PUBLISHED: RefCell<Capture> = const { RefCell::new(Capture::Inactive) };
}

/// Retain evidence already stamped by the native Rust producer.
pub(crate) fn capture<T>((value, evidence): RawNativeResult<T>) -> T {
    PUBLISHED.with(|capture| {
        let mut capture = capture.borrow_mut();
        *capture = match *capture {
            Capture::Inactive => Capture::Inactive,
            Capture::Empty => Capture::One(evidence),
            Capture::One(_) | Capture::Ambiguous => Capture::Ambiguous,
        };
    });
    value
}

/// Preserve the native support refusal and the binding's existing evaluation error mapping.
pub(crate) fn map_error<E>(
    evaluation: impl FnOnce(E) -> PyErr,
) -> impl FnOnce(RawNativeError<E>) -> PyErr {
    |error| match error {
        RawNativeError::Support(error) => crate::py_err(antecedent::CausalError::from(error)),
        RawNativeError::Evaluation(error) => evaluation(error),
    }
}

struct CaptureGuard(Capture);

impl CaptureGuard {
    fn begin() -> Self {
        Self(PUBLISHED.with(|capture| capture.replace(Capture::Empty)))
    }

    #[allow(
        clippy::unused_self,
        reason = "A live capture guard is required to read its publisher."
    )]
    fn publisher(&self) -> Option<Publisher> {
        PUBLISHED.with(|capture| match capture.replace(Capture::Empty) {
            Capture::One(evidence) => {
                let assays = evidence
                    .assays()
                    .into_iter()
                    .flatten()
                    .map(|(id, state)| (id.clone(), state.as_str()))
                    .collect();
                Some((
                    evidence.id.strip_prefix("raw_native.")?,
                    evidence.id,
                    evidence.supported,
                    evidence.interval,
                    evidence.performance().as_str(),
                    evidence.missing,
                    assays,
                ))
            }

            _ => None,
        })
    }
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        PUBLISHED
            .with(|capture| capture.replace(std::mem::replace(&mut self.0, Capture::Inactive)));
    }
}

#[pyfunction]
#[pyo3(signature = (factory, args, kwargs=None))]
fn capture_direct_publication<'py>(
    factory: &Bound<'py, PyAny>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<(Py<PyAny>, Option<Publisher>)> {
    let guard = CaptureGuard::begin();
    let result = factory.call(args, kwargs)?.unbind();
    Ok((result, guard.publisher()))
}

/// `(interval calibration, performance standing, missing evidence)` of a direct result that
/// no native product published evidence for.
#[pyfunction]
fn unpublished_direct_standing() -> (&'static str, &'static str, Vec<&'static str>) {
    RawNativeEvidence::unpublished_standing()
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(unpublished_direct_standing, module)?)?;
    module.add_function(wrap_pyfunction!(capture_direct_publication, module)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capture_test_evidence(id: &'static str) {
        capture((
            (),
            RawNativeEvidence {
                id,
                supported: false,
                missing: Vec::new(),
                interval: "no_interval_reported",
            },
        ));
    }

    #[test]
    fn publication_scope_discards_siblings_and_restores_a_nested_caller() {
        capture_test_evidence("raw_native.outside");
        let outer = CaptureGuard::begin();
        assert_eq!(outer.publisher(), None);
        capture_test_evidence("raw_native.outer");
        {
            let inner = CaptureGuard::begin();
            assert_eq!(inner.publisher(), None);
            capture_test_evidence("raw_native.sibling_a");
            capture_test_evidence("raw_native.sibling_b");
            assert_eq!(inner.publisher(), None);
        }
        assert_eq!(outer.publisher().unwrap().1, "raw_native.outer");
    }
}
