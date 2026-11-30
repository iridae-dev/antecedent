//! Borrow generated support rules and cells for ordinary lookups.
//!
//! The support generator emits the compiled rows and the JSON documentation snapshot
//! from the same matrix. Only the trace runner parses its substituted JSON snapshot.

#![allow(missing_docs)]

use std::ops::Deref;

#[cfg(not(antecedent_trace_attribution))]
mod compiled;
#[cfg(any(test, antecedent_trace_attribution))]
mod snapshot;

#[cfg(not(antecedent_trace_attribution))]
use compiled as backend;
#[cfg(antecedent_trace_attribution)]
use snapshot as backend;

use backend::{closed_rules, na_rules, supported};
pub(super) use backend::{is_candidate, missing_evidence, supported_cell};

/// Copy handle for a borrowed static slice.
///
/// `iter` and `IntoIterator` return `'static` items.
#[derive(Clone, Copy, Debug)]
pub struct StaticTable<T: 'static> {
    load: fn() -> &'static [T],
}

impl<T: 'static> StaticTable<T> {
    /// `'static` iterator. Prefer this over the [`Deref`] to `[T]`, whose items
    /// are bound to the borrow of the handle.
    #[must_use = "iterate the table or use the returned rows"]
    pub fn iter(&self) -> std::slice::Iter<'static, T> {
        (self.load)().iter()
    }
}

impl<T: 'static> Deref for StaticTable<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        (self.load)()
    }
}

impl<T: 'static> IntoIterator for StaticTable<T> {
    type Item = &'static T;
    type IntoIter = std::slice::Iter<'static, T>;

    fn into_iter(self) -> Self::IntoIter {
        (self.load)().iter()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NaRule {
    pub queries: Option<&'static [&'static str]>,
    pub graph_classes: Option<&'static [&'static str]>,
    pub structures: Option<&'static [&'static str]>,
    pub inferences: Option<&'static [&'static str]>,
    pub validations: Option<&'static [&'static str]>,
    pub reason: &'static str,
}

#[derive(Clone, Copy, Debug)]
pub struct SupportedCell {
    pub query: &'static str,
    pub graph_class: &'static str,
    pub structure: &'static str,
    pub inference: &'static str,
    pub validation: &'static str,
    /// Compiler-plan estimator from `assurance/support/supported_routes.toml`, when present.
    pub route_estimator: Option<&'static str>,
    /// Estimators admitted by the compiled route and source claim.
    pub estimators: &'static [&'static str],
}

const fn table<T: 'static>(load: fn() -> &'static [T]) -> StaticTable<T> {
    StaticTable { load }
}

pub static NA_RULES: StaticTable<NaRule> = table(na_rules);
pub static CLOSED_RULES: StaticTable<NaRule> = table(closed_rules);
pub static SUPPORTED: StaticTable<SupportedCell> = table(supported);
