//! Provenance of deprecated raw Rust bindings, scoped to the actual native call.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;

use antecedent::support::{RawNativeEvidence, RawNativeProduct};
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

/// Record the binding that successfully returned a raw result and its concrete Rust operation.
pub(crate) fn publish(product: RawNativeProduct) {
    let evidence = product.returned();
    PUBLISHED.with(|capture| {
        let mut capture = capture.borrow_mut();
        *capture = match *capture {
            Capture::Inactive => Capture::Inactive,
            Capture::Empty => Capture::One(evidence),
            Capture::One(_) | Capture::Ambiguous => Capture::Ambiguous,
        };
    });
}

struct CaptureGuard(Capture);

impl CaptureGuard {
    fn begin() -> Self {
        Self(PUBLISHED.with(|capture| capture.replace(Capture::Empty)))
    }

    fn publisher(&self) -> Option<Publisher> {
        PUBLISHED.with(|capture| match capture.replace(Capture::Empty) {
            Capture::One(evidence) => Some((
                evidence.id.strip_prefix("raw_native.")?,
                evidence.id,
                evidence.supported,
                evidence.interval,
                evidence.performance.as_str(),
                evidence.missing,
                evidence
                    .assays
                    .into_iter()
                    .flatten()
                    .map(|(id, state)| (id.clone(), state.as_str()))
                    .collect(),
            )),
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

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(capture_direct_publication, module)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publication_scope_discards_siblings_and_restores_a_nested_caller() {
        publish(RawNativeProduct::DifferenceInDifferences);
        let outer = CaptureGuard::begin();
        assert_eq!(outer.publisher(), None);
        publish(RawNativeProduct::Cuped);
        {
            let inner = CaptureGuard::begin();
            assert_eq!(inner.publisher(), None);
            publish(RawNativeProduct::Ancova);
            publish(RawNativeProduct::Switchback);
            assert_eq!(inner.publisher(), None);
        }
        assert_eq!(outer.publisher().unwrap().1, "raw_native.estimate_cuped_effect");
    }
}
