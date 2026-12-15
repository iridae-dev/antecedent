//! Adapters over `antecedent_core::identity_collection_laws` for design-crate sites.
//!
//! The comparator builds independent keys from fixture positions. A set key sorts and
//! de-duplicates those positions, a multiset key sorts them, and an ordered key keeps
//! them. Production is reached only through the `identity` closure.

use antecedent_core::identity_collection_laws::{
    compare_equal_variants, compare_restricted_variants,
};
use std::fmt::Debug;

fn accepted<I>(value: Option<I>, what: &str) -> I {
    value.unwrap_or_else(|| panic!("production refused the {what} input of a site law"))
}

fn reorderings<T: Clone>(items: &[T]) -> Vec<Vec<T>> {
    let mut out = Vec::new();
    for shift in 1..items.len() {
        let mut rotated = items.to_vec();
        rotated.rotate_left(shift);
        out.push(rotated);
    }
    let mut reversed = items.to_vec();
    reversed.reverse();
    out.push(reversed);
    out
}

/// Set law.
///
/// Reordering is admitted. A repeated element keeps the identity or is refused.
/// Dropping an element changes the identity or is refused. The shared comparator checks
/// both directions on permutations, single repetitions and single deletions.
pub fn set_laws<T: Clone + Debug + PartialEq, I: PartialEq + Debug>(
    items: &[T],
    identity: impl Fn(&[T]) -> Option<I>,
) {
    set_laws_inner(items, identity, false);
}

/// Equivalence of admitted reorderings when generated repetitions or deletions are refused.
/// The caller checks a separate valid input that must not share the identity.
pub fn set_laws_restricted<T: Clone + Debug + PartialEq, I: PartialEq + Debug>(
    items: &[T],
    identity: impl Fn(&[T]) -> Option<I>,
) {
    set_laws_inner(items, identity, true);
}

fn set_laws_inner<T: Clone + Debug + PartialEq, I: PartialEq + Debug>(
    items: &[T],
    identity: impl Fn(&[T]) -> Option<I>,
    restricted: bool,
) {
    assert!(items.len() >= 2, "a set law needs at least two elements");
    let base = accepted(identity(items), "base");
    for reordered in reorderings(items) {
        assert_eq!(base, accepted(identity(&reordered), "reordered"), "a reordering changed a set");
    }
    let mut repeated = items.to_vec();
    repeated.push(items[0].clone());
    if let Some(with_repeat) = identity(&repeated) {
        assert_eq!(base, with_repeat, "a repeated element changed a set");
    }
    if let Some(smaller) = identity(&items[1..]) {
        assert_ne!(base, smaller, "dropping an element left a set unchanged");
    }
    let normalize = |key: &mut Vec<usize>| {
        key.sort_unstable();
        key.dedup();
    };
    if restricted {
        assert!(
            items.iter().enumerate().all(|(i, item)| !items[..i].contains(item)),
            "restricted fixtures must be distinct"
        );
        compare_restricted_variants(items, &identity, normalize);
    } else {
        compare_equal_variants(items, &identity, normalize);
    }
}

/// Multiset law. Reordering and, when admitted, one repetition are checked in both directions.
pub fn multiset_laws<T: Clone + Debug + PartialEq, I: PartialEq + Debug>(
    items: &[T],
    identity: impl Fn(&[T]) -> Option<I>,
) {
    assert!(items.len() >= 2, "a multiset law needs at least two elements");
    let base = accepted(identity(items), "base");
    for reordered in reorderings(items) {
        assert_eq!(
            base,
            accepted(identity(&reordered), "reordered"),
            "a reordering changed a multiset"
        );
    }
    let mut repeated = items.to_vec();
    repeated.push(items[0].clone());
    if let Some(with_repeat) = identity(&repeated) {
        assert_ne!(base, with_repeat, "a repeated element left a multiset unchanged");
    }
    compare_equal_variants(items, &identity, |key| key.sort_unstable());
}

/// Ordered law. An admitted swap of unequal elements changes the identity, and the shared
/// comparator checks every permutation, repetition and deletion against position keys.
pub fn ordered_laws<T: Clone + Debug + PartialEq, I: PartialEq + Debug>(
    items: &[T],
    identity: impl Fn(&[T]) -> Option<I>,
) {
    ordered_swaps_laws(items, &identity);
    compare_equal_variants(items, &identity, |_| {});
}

/// Ordered swaps for a collection larger than the comparator's five-element enumeration.
fn ordered_swaps_laws<T: Clone + Debug + PartialEq, I: PartialEq + Debug>(
    items: &[T],
    identity: &impl Fn(&[T]) -> Option<I>,
) {
    assert!(items.len() >= 2, "an ordered law needs at least two elements");
    let base = accepted(identity(items), "base");
    let mut admitted_swaps = 0;
    for i in 0..items.len() {
        for j in i + 1..items.len() {
            if items[i] == items[j] {
                continue;
            }
            let mut swapped = items.to_vec();
            swapped.swap(i, j);
            if let Some(reordered) = identity(&swapped) {
                admitted_swaps += 1;
                assert_ne!(base, reordered, "swapping {i} and {j} left an ordered list unchanged");
            }
        }
    }
    assert!(admitted_swaps > 0, "an ordered law needs an admitted unequal swap");
}

/// Two admitted inputs share an identity exactly when `key` says they mean the same thing.
pub fn injective<P: Debug, K: PartialEq, I: PartialEq + Debug>(
    parts: &[P],
    key: impl Fn(&P) -> K,
    identity: impl Fn(&P) -> Option<I>,
) {
    let identities: Vec<I> = parts.iter().map(|part| accepted(identity(part), "framing")).collect();
    for (i, left) in parts.iter().enumerate() {
        for (j, right) in parts.iter().enumerate().skip(i + 1) {
            assert_eq!(
                key(left) == key(right),
                identities[i] == identities[j],
                "{left:?} vs {right:?}"
            );
        }
    }
}
