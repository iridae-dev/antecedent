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

/// A real ordered by [`f64::total_cmp`], so a collection of reals (or of tuples holding
/// reals) has a canonical order. Two values compare equal exactly when their bit patterns
/// are equal: `-0.0` and `0.0` differ, and NaNs with different payloads differ.
#[derive(Clone, Copy, Debug)]
pub struct TotalReal(pub f64);

impl PartialEq for TotalReal {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for TotalReal {}

impl PartialOrd for TotalReal {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TotalReal {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Two items of a keyed collection shared a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DuplicateKey;

/// A keyed collection in canonical order: ascending by `key`, which must be unique.
///
/// For collections whose elements are identified by a key (a variable, a name) and whose
/// values need not be `Ord`. A repeated key is refused rather than ordered by input
/// position, so the caller's listing order can never reach an identity through a tie.
///
/// # Errors
/// [`DuplicateKey`] when two items share a key.
pub fn by_unique_key<T, K: Ord>(
    mut items: Vec<T>,
    key: impl Fn(&T) -> K,
) -> Result<Vec<T>, DuplicateKey> {
    items.sort_by(|a, b| key(a).cmp(&key(b)));
    if items.windows(2).any(|pair| key(&pair[0]) == key(&pair[1])) {
        return Err(DuplicateKey);
    }
    Ok(items)
}
