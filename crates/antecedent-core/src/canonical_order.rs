//! The canonical order of an unordered collection before it is framed or serialized.
//!
//! An identity writer or identity wire that treats a collection as a set or a multiset
//! takes its canonical order from these functions (or from the matching
//! [`crate::CanonicalWriter`] primitives), never from its own sort or deduplication. The
//! order is by the element's full `Ord`, so the element type must compare exactly the
//! content that reaches the identity: a key that ignores written content lets the caller's
//! input order reach the bytes through ties.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// The set of `items`: ascending, with equal items removed.
#[must_use]
pub fn set<T: Ord>(mut items: Vec<T>) -> Vec<T> {
    items.sort_unstable();
    items.dedup();
    items
}

/// The multiset of `items`: ascending, with equal items kept.
#[must_use]
pub fn multiset<T: Ord>(mut items: Vec<T>) -> Vec<T> {
    items.sort_unstable();
    items
}

/// Whether `items` is already in canonical set order: strictly ascending.
#[must_use]
pub fn is_set<T: Ord>(items: &[T]) -> bool {
    items.windows(2).all(|pair| pair[0] < pair[1])
}

/// Whether `items` is already in canonical multiset order: non-decreasing.
#[must_use]
pub fn is_multiset<T: Ord>(items: &[T]) -> bool {
    items.windows(2).all(|pair| pair[0] <= pair[1])
}
