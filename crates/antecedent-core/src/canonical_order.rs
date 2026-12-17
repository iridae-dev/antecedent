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
///
/// Every call is a collection declaration: the call site names the class (set) to the
/// development probe (see the `canonical_probe` module), which is compiled only into test builds.
#[must_use]
#[track_caller]
pub fn set<T: Ord>(items: Vec<T>) -> Vec<T> {
    #[cfg(any(test, feature = "test-support"))]
    let items = match crate::canonical_probe::observe(
        crate::canonical_probe::Class::Set,
        "set",
        items.len(),
        core::panic::Location::caller(),
    ) {
        Some(operator) => {
            return crate::canonical_probe::apply(
                operator,
                crate::canonical_probe::Class::Set,
                items,
            );
        }
        None => items,
    };
    plain_set(items)
}

/// The multiset of `items`: ascending, with equal items kept.
///
/// Every call is a collection declaration of the multiset class, as for [`set`].
#[must_use]
#[track_caller]
pub fn multiset<T: Ord>(items: Vec<T>) -> Vec<T> {
    #[cfg(any(test, feature = "test-support"))]
    let items = match crate::canonical_probe::observe(
        crate::canonical_probe::Class::Multiset,
        "multiset",
        items.len(),
        core::panic::Location::caller(),
    ) {
        Some(operator) => {
            return crate::canonical_probe::apply(
                operator,
                crate::canonical_probe::Class::Multiset,
                items,
            );
        }
        None => items,
    };
    plain_multiset(items)
}

/// The multiset of `items` by `key`: ascending by key, with equal keys kept.
///
/// For items that carry a payload which is not `Ord`. The contract is on the caller: the key
/// determines every byte the caller later writes for the item, so items with equal keys write
/// identical bytes and their relative order cannot reach the identity. Where two items could
/// share a key and still write different bytes, put the difference in the key or use
/// [`by_unique_key`], which refuses a repeat.
///
/// Every call is a collection declaration of the multiset class, as for [`multiset`].
#[must_use]
#[track_caller]
pub fn multiset_by_key<T, K: Ord>(mut items: Vec<T>, key: impl Fn(&T) -> K) -> Vec<T> {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(operator) = crate::canonical_probe::observe(
        crate::canonical_probe::Class::Multiset,
        "multiset_by_key",
        items.len(),
        core::panic::Location::caller(),
    ) {
        use crate::canonical_probe::Operator;
        if operator == Operator::AsOrdered {
            return items;
        }
        sort_ascending_by_key(&mut items, &key);
        match operator {
            Operator::AsSet => items.dedup_by(|a, b| key(a) == key(b)),
            Operator::DropLast => {
                items.pop();
            }
            _ => {}
        }
        return items;
    }
    sort_ascending_by_key(&mut items, &key);
    items
}

/// `items` in the order given, unchanged.
///
/// For a list whose order is part of its meaning and which is encoded afterwards (for
/// example into CBOR) rather than written through an ordered `CanonicalWriter` primitive.
/// The function changes nothing; it is the declaration that the list is ordered, so the
/// call site carries the class like every set and multiset does.
#[must_use]
#[track_caller]
pub fn ordered<T>(items: Vec<T>) -> Vec<T> {
    #[cfg(any(test, feature = "test-support"))]
    let items = match crate::canonical_probe::observe(
        crate::canonical_probe::Class::Ordered,
        "ordered",
        items.len(),
        core::panic::Location::caller(),
    ) {
        Some(operator) => return crate::canonical_probe::apply_ordered(operator, items),
        None => items,
    };
    items
}

/// The ascending sort every canonical order uses.
///
/// One function, so a bounded proof can take the sort as given (it is the standard
/// library's) and check the order and multiplicity policy built on it.
#[doc(hidden)]
#[inline]
pub fn sort_ascending<T: Ord>(items: &mut [T]) {
    items.sort_unstable();
}

/// [`sort_ascending`] by a key; equal keys keep their relative order.
#[doc(hidden)]
#[inline]
pub fn sort_ascending_by_key<T, K: Ord, F: FnMut(&T) -> K>(items: &mut [T], key: F) {
    items.sort_by_key(key);
}

/// [`set`] without the declaration, for the primitives that already carry their own.
pub(crate) fn plain_set<T: Ord>(mut items: Vec<T>) -> Vec<T> {
    sort_ascending(&mut items);
    items.dedup();
    items
}

/// [`multiset`] without the declaration, for the primitives that already carry their own.
pub(crate) fn plain_multiset<T: Ord>(mut items: Vec<T>) -> Vec<T> {
    sort_ascending(&mut items);
    items
}

/// Whether `items` is already in canonical set order: strictly ascending.
#[must_use]
#[track_caller]
pub fn is_set<T: Ord>(items: &[T]) -> bool {
    items.windows(2).all(|pair| pair[0] < pair[1])
}

/// Whether `items` is already in canonical multiset order: non-decreasing.
#[must_use]
#[track_caller]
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
#[track_caller]
pub fn by_unique_key<T, K: Ord>(
    mut items: Vec<T>,
    key: impl Fn(&T) -> K,
) -> Result<Vec<T>, DuplicateKey> {
    #[cfg(any(test, feature = "test-support"))]
    let operator = crate::canonical_probe::observe(
        crate::canonical_probe::Class::Keyed,
        "by_unique_key",
        items.len(),
        core::panic::Location::caller(),
    );
    #[cfg(any(test, feature = "test-support"))]
    if operator == Some(crate::canonical_probe::Operator::AsOrdered) {
        return Ok(items);
    }
    sort_ascending_by_key(&mut items, &key);
    if items.windows(2).any(|pair| key(&pair[0]) == key(&pair[1])) {
        return Err(DuplicateKey);
    }
    #[cfg(any(test, feature = "test-support"))]
    if operator == Some(crate::canonical_probe::Operator::DropLast) {
        items.pop();
    }
    Ok(items)
}
