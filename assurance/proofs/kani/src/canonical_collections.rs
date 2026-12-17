//! The canonical order the collection primitives of `CanonicalWriter` write from.
//!
//! `sorted_set`, `sorted_multiset`, `text_set` and `text_multiset` frame the items of
//! `canonical_order::set` and `canonical_order::multiset`, so the order and multiplicity
//! policy of those four is the policy of these two functions. The harnesses check it over
//! every symbolic input of the bounded sizes, without the hash.

use antecedent_core::canonical_order::{is_multiset, is_set, multiset, set};

const BOUND: usize = 3;

fn any_values() -> ([u8; BOUND], usize) {
    let values: [u8; BOUND] = kani::any();
    let len: usize = kani::any();
    kani::assume(len <= BOUND);
    (values, len)
}

/// A second arrangement of the first `len` values: a swap of two positions.
fn swapped(values: [u8; BOUND], len: usize) -> Vec<u8> {
    let mut out = values[..len].to_vec();
    let (i, j): (usize, usize) = (kani::any(), kani::any());
    kani::assume(i < len && j < len);
    out.swap(i, j);
    out
}

#[kani::proof]
#[kani::unwind(6)]
fn sorted_set_ignores_input_order() {
    let (values, len) = any_values();
    assert_eq!(set(values[..len].to_vec()), set(swapped(values, len)));
}

#[kani::proof]
#[kani::unwind(6)]
fn sorted_set_ignores_a_repeat() {
    let (values, len) = any_values();
    kani::assume(len >= 1);
    let at: usize = kani::any();
    kani::assume(at < len);
    let mut repeated = values[..len].to_vec();
    repeated.insert(at, values[at]);
    assert_eq!(set(values[..len].to_vec()), set(repeated));
}

#[kani::proof]
#[kani::unwind(6)]
fn sorted_set_is_strictly_ascending_and_keeps_membership() {
    let (values, len) = any_values();
    let out = set(values[..len].to_vec());
    assert!(is_set(&out));
    for value in &values[..len] {
        assert!(out.contains(value));
    }
    for value in &out {
        assert!(values[..len].contains(value));
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn sorted_multiset_ignores_input_order() {
    let (values, len) = any_values();
    assert_eq!(multiset(values[..len].to_vec()), multiset(swapped(values, len)));
}

#[kani::proof]
#[kani::unwind(6)]
fn sorted_multiset_counts_a_repeat() {
    let (values, len) = any_values();
    kani::assume(len >= 1 && len < BOUND);
    let at: usize = kani::any();
    kani::assume(at < len);
    let mut repeated = values[..len].to_vec();
    repeated.insert(at, values[at]);
    let before = multiset(values[..len].to_vec());
    let after = multiset(repeated);
    assert!(is_multiset(&after));
    assert_eq!(after.len(), before.len() + 1);
    let count = |list: &[u8]| list.iter().filter(|&&v| v == values[at]).count();
    assert_eq!(count(&after), count(&before) + 1);
}

/// Two-byte texts: the canonical text order is the order of their UTF-8 bytes, ignoring
/// the order the texts were listed in and any repeat.
#[kani::proof]
#[kani::unwind(6)]
fn text_set_orders_by_bytes_and_ignores_input_order_and_repeats() {
    let raw: [[u8; 2]; BOUND] = kani::any();
    let mut texts: Vec<&str> = Vec::new();
    for bytes in &raw {
        match std::str::from_utf8(bytes) {
            Ok(text) => texts.push(text),
            Err(_) => kani::assume(false),
        }
    }
    let canonical = set(texts.clone());
    assert!(canonical.windows(2).all(|pair| pair[0].as_bytes() < pair[1].as_bytes()));
    let mut shuffled = texts.clone();
    shuffled.reverse();
    shuffled.push(texts[0]);
    assert_eq!(canonical, set(shuffled));
}
