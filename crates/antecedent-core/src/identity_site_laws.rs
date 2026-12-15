//! Category laws for the identity sites of `assurance/identity/identity_sites.toml`, checked
//! exhaustively over small lists inside the crate (the sites' types are built from the
//! crate's own test fixtures).
//!
//! Each law takes the elements of one collection and an adapter that builds the production
//! value with that collection and returns its canonical digest (`None` when production
//! refuses the input). Every permutation, every single repeat, every single drop and every
//! swap of two different elements is tried:
//!
//! * set: every permutation and every repeat keep the digest; every drop changes it;
//! * multiset: every permutation keeps it; every repeat changes it;
//! * ordered: every swap of two different elements changes it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::canonical_encode::CanonicalEncode;
use crate::identity::CanonicalWriter;
use crate::identity_collection_laws::{
    compare_equal_variants, compare_restricted_variants, compare_variants, permutations,
};

/// The canonical digest of `value` under a fixed test tag.
pub(crate) fn digest<T: CanonicalEncode>(value: &T) -> [u8; 32] {
    let mut writer = CanonicalWriter::new("identity_site");
    value.encode(&mut writer);
    writer.finish()
}

fn base<T, I>(items: &[T], identity: &impl Fn(&[T]) -> Option<I>) -> I {
    identity(items).expect("production accepts the base input of an identity-site law")
}

fn repeated<T: Clone>(items: &[T], index: usize) -> Vec<T> {
    let mut out = items.to_vec();
    out.insert(index + 1, items[index].clone());
    out
}

fn dropped<T: Clone>(items: &[T], index: usize) -> Vec<T> {
    let mut out = items.to_vec();
    out.remove(index);
    out
}

/// Set law over distinct `items`.
pub(crate) fn set_law<T: Clone, I: PartialEq + std::fmt::Debug>(
    items: &[T],
    identity: impl Fn(&[T]) -> Option<I>,
) {
    set_law_inner(items, identity, false);
}

/// Equivalence-only for constrained collections; the caller checks a distinct valid input.
pub(crate) fn set_law_restricted<T: Clone, I: PartialEq + std::fmt::Debug>(
    items: &[T],
    identity: impl Fn(&[T]) -> Option<I>,
) {
    set_law_inner(items, identity, true);
}

fn set_law_inner<T: Clone, I: PartialEq + std::fmt::Debug>(
    items: &[T],
    identity: impl Fn(&[T]) -> Option<I>,
    restricted: bool,
) {
    let base = base(items, &identity);
    let normalize = |key: &mut Vec<usize>| {
        key.sort_unstable();
        key.dedup();
    };
    if restricted {
        compare_restricted_variants(items, &identity, normalize);
    } else {
        compare_variants(items, &identity, normalize);
    }
    for permutation in permutations(items) {
        if let Some(digest) = identity(&permutation) {
            assert_eq!(digest, base, "a reordering changed a set");
        }
    }
    for index in 0..items.len() {
        if let Some(digest) = identity(&repeated(items, index)) {
            assert_eq!(digest, base, "a repeated element changed a set");
        }
        if let Some(digest) = identity(&dropped(items, index)) {
            assert_ne!(digest, base, "dropping an element left a set unchanged");
        }
    }
}

/// Multiset law over `items`.
pub(crate) fn multiset_law<T: Clone, I: PartialEq + std::fmt::Debug>(
    items: &[T],
    identity: impl Fn(&[T]) -> Option<I>,
) {
    let base = base(items, &identity);
    compare_variants(items, &identity, |key| key.sort_unstable());
    for permutation in permutations(items) {
        if let Some(digest) = identity(&permutation) {
            assert_eq!(digest, base, "a reordering changed a multiset");
        }
    }
    for index in 0..items.len() {
        if let Some(digest) = identity(&repeated(items, index)) {
            assert_ne!(digest, base, "a repeated element left a multiset unchanged");
        }
        if let Some(digest) = identity(&dropped(items, index)) {
            assert_ne!(digest, base, "dropping an element left a multiset unchanged");
        }
    }
}

/// Ordered law over `items`: every swap of two different elements changes the digest.
pub(crate) fn ordered_law<T: Clone + PartialEq, I: PartialEq + std::fmt::Debug>(
    items: &[T],
    identity: impl Fn(&[T]) -> Option<I>,
) {
    let base = base(items, &identity);
    compare_equal_variants(items, &identity, |_| {});
    for i in 0..items.len() {
        for j in i + 1..items.len() {
            if items[i] == items[j] {
                continue;
            }
            let mut swapped = items.to_vec();
            swapped.swap(i, j);
            if let Some(digest) = identity(&swapped) {
                assert_ne!(digest, base, "reordering an ordered list left it unchanged");
            }
        }
    }
    for index in 0..items.len() {
        if let Some(digest) = identity(&dropped(items, index)) {
            assert_ne!(digest, base, "dropping an element left an ordered list unchanged");
        }
    }
}

/// Injectivity over a family of inputs: two inputs share a digest exactly when their
/// canonical keys agree.
pub(crate) fn injective<P, K: PartialEq + std::fmt::Debug, I: PartialEq>(
    inputs: &[P],
    key: impl Fn(&P) -> K,
    identity: impl Fn(&P) -> Option<I>,
) {
    let digests: Vec<Option<I>> = inputs.iter().map(&identity).collect();
    for (i, left) in inputs.iter().enumerate() {
        for (j, right) in inputs.iter().enumerate().skip(i + 1) {
            if let (Some(a), Some(b)) = (&digests[i], &digests[j]) {
                assert_eq!(
                    key(left) == key(right),
                    a == b,
                    "inputs {i} ({:?}) and {j} ({:?})",
                    key(left),
                    key(right)
                );
            }
        }
    }
}

#[test]
fn the_laws_enumerate_every_permutation() {
    assert_eq!(permutations(&[1, 2, 3, 4]).len(), 24);
    let mut all = permutations(&[1, 2, 3]);
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), 6);
}

#[test]
fn independent_collection_keys_reject_self_comparison_and_wrong_categories() {
    fn fails(f: impl FnOnce() + std::panic::UnwindSafe) {
        assert!(std::panic::catch_unwind(f).is_err());
    }
    // An adapter that only admits the base cannot supply a distinguishing pair.
    fails(|| {
        compare_variants(&[1, 2, 3], &|xs: &[i32]| (xs == [1, 2, 3]).then_some(0), |key| {
            key.sort_unstable();
        });
    });
    // A comparator accidentally using the same identity on both sides accepts
    // everything; independent keys expose it as a constant encoder.
    fails(|| {
        compare_variants(&[1, 2, 3], &|_| Some(0), |key| {
            key.sort_unstable();
            key.dedup();
        });
    });
    fails(|| {
        compare_variants(
            &[1, 2, 3],
            &|xs: &[i32]| {
                let mut key = xs.to_vec();
                key.sort_unstable();
                key.dedup();
                Some(key)
            },
            |key| key.sort_unstable(),
        );
    });
    fails(|| {
        compare_variants(
            &[1, 2, 3],
            &|xs: &[i32]| {
                let mut key = xs.to_vec();
                key.sort_unstable();
                Some(key)
            },
            |_| {},
        );
    });
    compare_equal_variants(
        &[1, 2, 2],
        &|xs: &[i32]| {
            let mut key = xs.to_vec();
            key.sort_unstable();
            Some(key)
        },
        |key| key.sort_unstable(),
    );
    fails(|| {
        compare_equal_variants(
            &[1, 2, 2],
            &|xs: &[i32]| {
                let mut key = xs.to_vec();
                key.sort_unstable();
                key.dedup();
                Some(key)
            },
            |key| key.sort_unstable(),
        );
    });
    let paired = [vec![(1, 10), (2, 20)], vec![(1, 20), (2, 10)]];
    fails(|| {
        injective(&paired, Clone::clone, |pairs| {
            let mut keys: Vec<_> = pairs.iter().map(|p| p.0).collect();
            let mut values: Vec<_> = pairs.iter().map(|p| p.1).collect();
            keys.sort_unstable();
            values.sort_unstable();
            Some((keys, values))
        });
    });
    let roles = [(vec![1], vec![2]), (vec![2], vec![1])];
    fails(|| {
        injective(&roles, Clone::clone, |(left, right)| {
            let mut combined = left.clone();
            combined.extend(right);
            combined.sort_unstable();
            Some(combined)
        });
    });
}
