//! Category laws for the in-crate identity-site tests (`assurance/identity/identity_sites.toml`): every
//! permutation of a small list, a repeated element and a dropped element, checked against the
//! site's classification. `identity` builds the production input from the list and returns the
//! identity the site computes, or `None` when production refuses the input.
//!
//! * `set`: every permutation keeps the identity; a repeat is refused or keeps it; dropping an
//!   element changes it.
//! * `multiset`: every permutation keeps the identity; a repeat changes it.
//! * `ordered`: swapping two different elements changes the identity.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::identity_collection_laws::{compare_restricted_variants, compare_variants};
use std::fmt::Debug;

pub(crate) use antecedent_core::identity_collection_laws::permutations;

/// Set laws over distinct `items`.
pub(crate) fn set_laws<T: Clone + Debug, I: PartialEq + Debug>(
    items: &[T],
    identity: impl Fn(&[T]) -> Option<I>,
) {
    set_laws_inner(items, identity, false);
}

/// Equivalence-only for declarations whose cross-field constraints refuse changes.
pub(crate) fn set_laws_restricted<T: Clone + Debug, I: PartialEq + Debug>(
    items: &[T],
    identity: impl Fn(&[T]) -> Option<I>,
) {
    set_laws_inner(items, identity, true);
}

fn set_laws_inner<T: Clone + Debug, I: PartialEq + Debug>(
    items: &[T],
    identity: impl Fn(&[T]) -> Option<I>,
    restricted: bool,
) {
    let base = identity(items).expect("the base input is admitted");
    for permuted in permutations(items) {
        assert_eq!(
            identity(&permuted).as_ref(),
            Some(&base),
            "reordering {permuted:?} changed a set"
        );
    }
    let mut repeated = items.to_vec();
    repeated.push(items[0].clone());
    if let Some(with_repeat) = identity(&repeated) {
        assert_eq!(with_repeat, base, "a repeated element changed a set");
    }
    if let Some(smaller) = identity(&items[1..]) {
        assert_ne!(smaller, base, "dropping an element left a set unchanged");
    }
    let normalize = |key: &mut Vec<usize>| {
        key.sort_unstable();
        key.dedup();
    };
    if restricted {
        compare_restricted_variants(items, &identity, normalize);
    } else {
        compare_variants(items, &identity, normalize);
    }
}

/// Multiset laws over `items`.
pub(crate) fn multiset_laws<T: Clone + Debug, I: PartialEq + Debug>(
    items: &[T],
    identity: impl Fn(&[T]) -> Option<I>,
) {
    let base = identity(items).expect("the base input is admitted");
    for permuted in permutations(items) {
        assert_eq!(
            identity(&permuted).as_ref(),
            Some(&base),
            "reordering {permuted:?} changed a multiset"
        );
    }
    let mut repeated = items.to_vec();
    repeated.push(items[0].clone());
    let with_repeat = identity(&repeated).expect("a repeat is admitted in a multiset");
    assert_ne!(with_repeat, base, "a repeated element left a multiset unchanged");
    compare_variants(items, &identity, |key| key.sort_unstable());
}

/// Ordered-list law over `items` whose first two elements differ.
pub(crate) fn ordered_laws<T: Clone + Debug, I: PartialEq + Debug>(
    items: &[T],
    identity: impl Fn(&[T]) -> Option<I>,
) {
    let base = identity(items).expect("the base input is admitted");
    let mut swapped = items.to_vec();
    swapped.swap(0, 1);
    if let Some(reordered) = identity(&swapped) {
        assert_ne!(reordered, base, "reordering an ordered list left it unchanged");
    }
    compare_variants(items, &identity, |_| {});
}
