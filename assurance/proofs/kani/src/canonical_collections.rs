//! The canonical order the collection primitives of `CanonicalWriter` write from.
//!
//! `sorted_set`, `sorted_multiset`, `text_set` and `text_multiset` frame the items of
//! `canonical_order::set` and `canonical_order::multiset`, so the order and multiplicity
//! policy of those four is the policy of these two functions. The harnesses check it over
//! every symbolic input of the bounded sizes, without the hash.
//!
//! The sort itself is the standard library's and is trusted, as the hash is: each harness
//! replaces `sort_ascending` and `sort_ascending_by_key` with an insertion sort, so the solver
//! checks the order, repeat and refusal policy built on the sort instead of re-deriving the
//! standard library's adaptive sort at every bounded size.

use antecedent_core::canonical_order::{
    DuplicateKey, TotalReal, by_unique_key, is_multiset, is_set, multiset, multiset_by_key, set,
};

/// Ascending insertion sort: the trusted sort's contract, small enough to check exhaustively.
fn insertion_sort<T: Ord>(items: &mut [T]) {
    for i in 1..items.len() {
        let mut j = i;
        while j > 0 && items[j - 1] > items[j] {
            items.swap(j - 1, j);
            j -= 1;
        }
    }
}

/// [`insertion_sort`] by a key; equal keys keep their order, as the trusted stable sort does.
fn insertion_sort_by_key<T, K: Ord, F: FnMut(&T) -> K>(items: &mut [T], mut key: F) {
    for i in 1..items.len() {
        let mut j = i;
        while j > 0 && key(&items[j - 1]) > key(&items[j]) {
            items.swap(j - 1, j);
            j -= 1;
        }
    }
}

const BOUND: usize = 3;

/// Every list length up to [`BOUND`], each checked at its own concrete length: a symbolic
/// length makes every vector operation branch on it and is far slower to solve.
macro_rules! at_every_length {
    ($check:ident) => {
        $check::<0>();
        $check::<1>();
        $check::<2>();
        $check::<3>();
    };
}

/// The same values with two positions exchanged; any arrangement is a sequence of these.
fn swapped<const N: usize>(values: [u8; N]) -> [u8; N] {
    let (i, j): (usize, usize) = (kani::any(), kani::any());
    kani::assume(i < N && j < N);
    let mut out = values;
    out.swap(i, j);
    out
}

/// The values with one of them listed again at the end; with the arrangement checks this
/// covers a repeat at any position.
fn with_a_repeat<const N: usize>(values: [u8; N]) -> (Vec<u8>, u8) {
    let at: usize = kani::any();
    kani::assume(at < N);
    let mut out = values.to_vec();
    out.push(values[at]);
    (out, values[at])
}

fn set_ignores_order<const N: usize>() {
    let values: [u8; N] = kani::any();
    assert_eq!(set(values.to_vec()), set(swapped(values).to_vec()));
}

fn set_ignores_a_repeat<const N: usize>() {
    if N == 0 {
        return;
    }
    let values: [u8; N] = kani::any();
    assert_eq!(set(values.to_vec()), set(with_a_repeat(values).0));
}

fn set_is_ascending_and_keeps_membership<const N: usize>() {
    let values: [u8; N] = kani::any();
    let out = set(values.to_vec());
    assert!(is_set(&out));
    for value in &values {
        assert!(out.contains(value));
    }
    for value in &out {
        assert!(values.contains(value));
    }
}

fn multiset_ignores_order<const N: usize>() {
    let values: [u8; N] = kani::any();
    assert_eq!(multiset(values.to_vec()), multiset(swapped(values).to_vec()));
}

fn multiset_counts_a_repeat<const N: usize>() {
    if N == 0 {
        return;
    }
    let values: [u8; N] = kani::any();
    let (repeated, value) = with_a_repeat(values);
    let before = multiset(values.to_vec());
    let after = multiset(repeated);
    assert!(is_multiset(&after));
    assert_eq!(after.len(), before.len() + 1);
    let count = |list: &[u8]| list.iter().filter(|&&v| v == value).count();
    assert_eq!(count(&after), count(&before) + 1);
}

#[kani::proof]
#[kani::stub(antecedent_core::canonical_order::sort_ascending, insertion_sort)]
#[kani::stub(antecedent_core::canonical_order::sort_ascending_by_key, insertion_sort_by_key)]
#[kani::unwind(5)]
fn sorted_set_ignores_input_order() {
    at_every_length!(set_ignores_order);
}

#[kani::proof]
#[kani::stub(antecedent_core::canonical_order::sort_ascending, insertion_sort)]
#[kani::stub(antecedent_core::canonical_order::sort_ascending_by_key, insertion_sort_by_key)]
#[kani::unwind(5)]
fn sorted_set_ignores_a_repeat() {
    at_every_length!(set_ignores_a_repeat);
}

#[kani::proof]
#[kani::stub(antecedent_core::canonical_order::sort_ascending, insertion_sort)]
#[kani::stub(antecedent_core::canonical_order::sort_ascending_by_key, insertion_sort_by_key)]
#[kani::unwind(5)]
fn sorted_set_is_strictly_ascending_and_keeps_membership() {
    at_every_length!(set_is_ascending_and_keeps_membership);
}

#[kani::proof]
#[kani::stub(antecedent_core::canonical_order::sort_ascending, insertion_sort)]
#[kani::stub(antecedent_core::canonical_order::sort_ascending_by_key, insertion_sort_by_key)]
#[kani::unwind(5)]
fn sorted_multiset_ignores_input_order() {
    at_every_length!(multiset_ignores_order);
}

#[kani::proof]
#[kani::stub(antecedent_core::canonical_order::sort_ascending, insertion_sort)]
#[kani::stub(antecedent_core::canonical_order::sort_ascending_by_key, insertion_sort_by_key)]
#[kani::unwind(5)]
fn sorted_multiset_counts_a_repeat() {
    at_every_length!(multiset_counts_a_repeat);
}

/// Two-byte texts: the canonical text order is the order of their UTF-8 bytes, ignoring
/// the order the texts were listed in and any repeat.
#[kani::proof]
#[kani::stub(antecedent_core::canonical_order::sort_ascending, insertion_sort)]
#[kani::stub(antecedent_core::canonical_order::sort_ascending_by_key, insertion_sort_by_key)]
#[kani::unwind(5)]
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

/// A value with no order of its own: only its key orders it.
#[derive(Clone, Debug, PartialEq)]
struct Item {
    key: u8,
    tag: u8,
}

fn items_with_keys(keys: [u8; BOUND]) -> Vec<Item> {
    keys.iter().enumerate().map(|(i, &key)| Item { key, tag: i as u8 }).collect()
}

#[kani::proof]
#[kani::stub(antecedent_core::canonical_order::sort_ascending, insertion_sort)]
#[kani::stub(antecedent_core::canonical_order::sort_ascending_by_key, insertion_sort_by_key)]
#[kani::unwind(5)]
fn by_unique_key_orders_distinct_keys_whatever_the_arrangement() {
    let keys: [u8; BOUND] = kani::any();
    kani::assume(keys[0] != keys[1] && keys[0] != keys[2] && keys[1] != keys[2]);
    let items = items_with_keys(keys);
    let mut shuffled = items.clone();
    let (i, j): (usize, usize) = (kani::any(), kani::any());
    kani::assume(i < BOUND && j < BOUND);
    shuffled.swap(i, j);
    let first = by_unique_key(items, |item| item.key).unwrap();
    let second = by_unique_key(shuffled, |item| item.key).unwrap();
    assert_eq!(first, second);
    assert!(first.windows(2).all(|pair| pair[0].key < pair[1].key));
}

#[kani::proof]
#[kani::stub(antecedent_core::canonical_order::sort_ascending, insertion_sort)]
#[kani::stub(antecedent_core::canonical_order::sort_ascending_by_key, insertion_sort_by_key)]
#[kani::unwind(5)]
fn by_unique_key_refuses_a_repeated_key() {
    let keys: [u8; BOUND] = kani::any();
    kani::assume(keys[0] == keys[1] || keys[0] == keys[2] || keys[1] == keys[2]);
    let mut items = items_with_keys(keys);
    let (i, j): (usize, usize) = (kani::any(), kani::any());
    kani::assume(i < BOUND && j < BOUND);
    items.swap(i, j);
    assert_eq!(by_unique_key(items, |item| item.key), Err(DuplicateKey));
}

/// Items with equal keys write identical bytes by contract, so the check compares the keys
/// of the output: ascending, the same multiset of keys whatever the arrangement, no item lost.
#[kani::proof]
#[kani::stub(antecedent_core::canonical_order::sort_ascending, insertion_sort)]
#[kani::stub(antecedent_core::canonical_order::sort_ascending_by_key, insertion_sort_by_key)]
#[kani::unwind(5)]
fn multiset_by_key_orders_by_key_keeps_every_item_and_ignores_arrangement() {
    let keys: [u8; BOUND] = kani::any();
    let items = items_with_keys(keys);
    let mut shuffled = items.clone();
    let (i, j): (usize, usize) = (kani::any(), kani::any());
    kani::assume(i < BOUND && j < BOUND);
    shuffled.swap(i, j);
    let first = multiset_by_key(items, |item| item.key);
    let second = multiset_by_key(shuffled, |item| item.key);
    assert_eq!(first.len(), BOUND);
    assert!(first.windows(2).all(|pair| pair[0].key <= pair[1].key));
    let keys_of = |list: &[Item]| list.iter().map(|item| item.key).collect::<Vec<u8>>();
    assert_eq!(keys_of(&first), keys_of(&second));
    for key in keys {
        assert!(first.iter().any(|item| item.key == key));
    }
}

#[kani::proof]
#[kani::stub(antecedent_core::canonical_order::sort_ascending, insertion_sort)]
#[kani::stub(antecedent_core::canonical_order::sort_ascending_by_key, insertion_sort_by_key)]
fn total_real_equality_is_bit_equality_and_order_is_consistent_with_it() {
    let (a, b): (u64, u64) = (kani::any(), kani::any());
    let (x, y) = (TotalReal(f64::from_bits(a)), TotalReal(f64::from_bits(b)));
    assert_eq!(x == y, a == b);
    assert_eq!(x.cmp(&y) == core::cmp::Ordering::Equal, a == b);
    assert_eq!(x.cmp(&y), y.cmp(&x).reverse());
    assert_eq!(x.partial_cmp(&y), Some(x.cmp(&y)));
    // The IEEE total order, from the standard: negatives reverse, positives follow them.
    let position = |bits: u64| if bits >> 63 == 1 { !bits } else { bits | (1 << 63) };
    assert_eq!(x.cmp(&y), position(a).cmp(&position(b)));
}
