//! Development-only instrumentation of the collection primitives.
//!
//! Compiled only into this crate's own tests and into builds that enable `test-support`
//! (every workspace test binary and the mutation schemata build); a published crate, a release
//! build and the Python wheel contain none of it. Every `CanonicalWriter` collection primitive
//! and every `canonical_order` declaration calls [`observe`] with its class and its call site
//! (`#[track_caller]`), and two environment variables switch the probe on:
//!
//! - `ANTECEDENT_COLLECTION_TRACE` names a file. Each distinct call is appended once as
//!   `file:line:column<TAB>class<TAB>primitive<TAB>len`. A repeat of an identical line in the
//!   same process is not written again, so a hot loop costs one set lookup and no write.
//! - `ANTECEDENT_COLLECTION_MUTANT` holds `file:line:column:operator`. A primitive called from
//!   exactly that location, with an operator that applies to its class, writes a different but
//!   well-formed collection instead; `ANTECEDENT_MUTANT_HIT` names a file created with the
//!   mutant text on the first such call.
//!
//! The operators and the classes they apply to:
//!
//! | operator     | ordered | set | multiset | effect                                             |
//! |--------------|---------|-----|----------|----------------------------------------------------|
//! | `as_ordered` |         | yes | yes      | input order, no normalization                      |
//! | `as_multiset`|         | yes |          | sorted, repeats kept                               |
//! | `as_set`     |         |     | yes      | sorted, repeats removed                            |
//! | `drop_last`  | yes     | yes | yes      | last element omitted after normalization           |
//! | `reverse`    | yes     |     |          | list reversed                                      |
//!
//! `by_unique_key` is a set whose repeated keys are refused, so only `as_ordered` and
//! `drop_last` apply to it: a mutant that merely tolerated a repeat would change nothing for
//! the unique keys it is called with.
//!
//! The mutated collection is framed as an ordered list with its true length, so the framing
//! stays well formed and the identity is simply a different valid one.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use core::panic::Location;
use std::collections::HashSet;
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Environment variable naming the trace file.
pub const TRACE_ENV: &str = "ANTECEDENT_COLLECTION_TRACE";
/// Environment variable holding `file:line:column:operator`.
pub const MUTANT_ENV: &str = "ANTECEDENT_COLLECTION_MUTANT";
/// Environment variable naming the file created on the first mutant hit.
pub const HIT_ENV: &str = "ANTECEDENT_MUTANT_HIT";

/// The collection class a primitive declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Order is part of the meaning; repeats are kept.
    Ordered,
    /// Order and repeats do not matter.
    Set,
    /// Order does not matter; repeats do.
    Multiset,
    /// A set whose repeated keys are refused: it is a set to the trace, and only the
    /// operators that change what a refusal-free list holds apply.
    Keyed,
}

impl Class {
    /// The class as written in a trace line.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ordered => "ordered",
            Self::Set => "set",
            Self::Multiset => "multiset",
            Self::Keyed => "set",
        }
    }
}

/// A change to how a primitive writes its collection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operator {
    /// Written in input order, with no normalization.
    AsOrdered,
    /// Sorted, repeats kept.
    AsMultiset,
    /// Sorted, repeats removed.
    AsSet,
    /// The last element omitted after normalization.
    DropLast,
    /// The list reversed.
    Reverse,
}

impl Operator {
    /// The operator named `name`.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "as_ordered" => Self::AsOrdered,
            "as_multiset" => Self::AsMultiset,
            "as_set" => Self::AsSet,
            "drop_last" => Self::DropLast,
            "reverse" => Self::Reverse,
            _ => return None,
        })
    }

    /// The operator as written in `ANTECEDENT_COLLECTION_MUTANT`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::AsOrdered => "as_ordered",
            Self::AsMultiset => "as_multiset",
            Self::AsSet => "as_set",
            Self::DropLast => "drop_last",
            Self::Reverse => "reverse",
        }
    }

    /// Whether the operator changes a collection of `class`; one that does not never matches.
    #[must_use]
    pub const fn applies_to(self, class: Class) -> bool {
        match (self, class) {
            (Self::AsOrdered, Class::Set | Class::Multiset | Class::Keyed)
            | (Self::AsMultiset, Class::Set)
            | (Self::AsSet, Class::Multiset)
            | (Self::DropLast, _)
            | (Self::Reverse, Class::Ordered) => true,
            _ => false,
        }
    }
}

struct Trace {
    file: File,
    seen: HashSet<String>,
}

struct Mutant {
    location: String,
    operator: Operator,
    text: String,
    hit: OnceLock<()>,
}

/// What the probe is switched to: a trace file, a mutant, a hit file.
pub struct Probe {
    trace: Option<Mutex<Trace>>,
    mutant: Option<Mutant>,
    hit_path: Option<PathBuf>,
}

impl Probe {
    /// A probe that traces to `trace`, mutates as `mutant` (`file:line:column:operator`) and
    /// records the first hit in `hit`. An unreadable trace path or a malformed mutant is off.
    #[must_use]
    pub fn new(trace: Option<&Path>, mutant: Option<&str>, hit: Option<&Path>) -> Self {
        let trace = trace
            .and_then(|path| OpenOptions::new().create(true).append(true).open(path).ok())
            .map(|file| Mutex::new(Trace { file, seen: HashSet::new() }));
        let mutant = mutant.and_then(|text| {
            let (location, operator) = text.rsplit_once(':')?;
            Some(Mutant {
                location: location.to_owned(),
                operator: Operator::parse(operator)?,
                text: text.to_owned(),
                hit: OnceLock::new(),
            })
        });
        Self { trace, mutant, hit_path: hit.map(Path::to_path_buf) }
    }

    fn from_environment() -> Self {
        let mutant =
            std::env::var_os(MUTANT_ENV).and_then(|text: OsString| text.into_string().ok());
        Self::new(
            std::env::var_os(TRACE_ENV).as_deref().map(Path::new),
            mutant.as_deref(),
            std::env::var_os(HIT_ENV).as_deref().map(Path::new),
        )
    }

    fn observe(
        &self,
        class: Class,
        primitive: &str,
        len: usize,
        at: &Location<'_>,
    ) -> Option<Operator> {
        if self.trace.is_none() && self.mutant.is_none() {
            return None;
        }
        let location = format!("{}:{}:{}", at.file(), at.line(), at.column());
        if let Some(trace) = &self.trace {
            let line = format!("{location}\t{}\t{primitive}\t{len}\n", class.name());
            if let Ok(mut trace) = trace.lock() {
                if !trace.seen.contains(&line) {
                    let _ = trace.file.write_all(line.as_bytes());
                    trace.seen.insert(line);
                }
            }
        }
        let mutant = self.mutant.as_ref()?;
        if mutant.location != location || !mutant.operator.applies_to(class) {
            return None;
        }
        mutant.hit.get_or_init(|| {
            if let Some(path) = &self.hit_path {
                if let Ok(mut file) = OpenOptions::new().create_new(true).write(true).open(path) {
                    let _ = file.write_all(mutant.text.as_bytes());
                }
            }
        });
        Some(mutant.operator)
    }
}

fn environment() -> &'static Probe {
    static PROBE: OnceLock<Probe> = OnceLock::new();
    PROBE.get_or_init(Probe::from_environment)
}

#[cfg(test)]
thread_local! {
    static SCOPED: std::cell::RefCell<Option<std::rc::Rc<Probe>>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs `body` on this thread with `probe` in place of the environment's.
#[cfg(test)]
pub(crate) fn scoped<R>(probe: Probe, body: impl FnOnce() -> R) -> R {
    let previous = SCOPED.with(|slot| slot.replace(Some(std::rc::Rc::new(probe))));
    let result = body();
    SCOPED.with(|slot| *slot.borrow_mut() = previous);
    result
}

/// Records a call of `primitive` of `class` from `at` over `len` items, and returns the
/// operator to apply when the mutant switch names this location.
pub(crate) fn observe(
    class: Class,
    primitive: &str,
    len: usize,
    at: &Location<'_>,
) -> Option<Operator> {
    #[cfg(test)]
    if let Some(probe) = SCOPED.with(|slot| slot.borrow().clone()) {
        return probe.observe(class, primitive, len, at);
    }
    environment().observe(class, primitive, len, at)
}

/// The positions of an ordered list of `len` items that `operator` writes, in order.
pub(crate) fn ordered_positions(operator: Operator, len: usize) -> Vec<usize> {
    let mut positions: Vec<usize> = (0..len).collect();
    match operator {
        Operator::Reverse => positions.reverse(),
        Operator::DropLast => {
            positions.pop();
        }
        Operator::AsOrdered | Operator::AsMultiset | Operator::AsSet => {}
    }
    positions
}

/// An ordered list with `operator` applied.
pub(crate) fn apply_ordered<T>(operator: Operator, items: Vec<T>) -> Vec<T> {
    let mut items = items;
    match operator {
        Operator::Reverse => items.reverse(),
        Operator::DropLast => {
            items.pop();
        }
        Operator::AsOrdered | Operator::AsMultiset | Operator::AsSet => {}
    }
    items
}

/// A set or multiset with `operator` applied: the items in the order and multiplicity the
/// operator writes them.
pub(crate) fn apply<T: Ord>(operator: Operator, class: Class, items: Vec<T>) -> Vec<T> {
    use crate::canonical_order::{plain_multiset, plain_set};
    match operator {
        Operator::AsOrdered | Operator::Reverse => apply_ordered(operator, items),
        Operator::AsMultiset => plain_multiset(items),
        Operator::AsSet => plain_set(items),
        Operator::DropLast => {
            let mut normal = match class {
                Class::Set | Class::Keyed => plain_set(items),
                Class::Multiset => plain_multiset(items),
                Class::Ordered => items,
            };
            normal.pop();
            normal
        }
    }
}
