//! Small text predicates shared by the validators of every crate.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Whether `text` is empty or only whitespace.
///
/// The one definition of "blank" a declaration's identifier, label or
/// justification is checked with, so no two validators disagree on it.
#[must_use]
pub fn is_blank(text: &str) -> bool {
    text.trim().is_empty()
}
