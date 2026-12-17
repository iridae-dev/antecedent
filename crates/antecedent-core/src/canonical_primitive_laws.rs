//! Laws of the canonical collection primitives, checked once so every writer that calls a
//! primitive inherits them.
//!
//! Each primitive is compared, over every permutation, single repeat and single deletion of a
//! small fixture, against two independent oracles: a collection key built from fixture
//! positions, and a byte stream spelled out by hand from the framing table (the count as a
//! word, then each frame), hashed with BLAKE3 directly. Neither oracle calls a primitive.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::canonical_encode::{CanonicalEncode, encode_set};
use crate::canonical_order::{
    DuplicateKey, TotalReal, by_unique_key, is_multiset, is_set, multiset, multiset_by_key,
    ordered, set,
};
use crate::identity::{CanonicalWriter, SET_ITEM_TAG};
use crate::identity_collection_laws::{compare_variants, permutations};
use crate::ids::VariableId;

const TAG: &str = "primitive_law";

#[derive(Clone, Copy, PartialEq)]
enum Class {
    Ordered,
    Set,
    Multiset,
}

// ---- the independent byte construction -------------------------------------------------

fn put_word(buf: &mut Vec<u8>, word: u64) {
    buf.extend_from_slice(&word.to_le_bytes());
}

fn put_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    put_word(buf, bytes.len() as u64);
    buf.extend_from_slice(bytes);
}

/// The digest of `tag` as text followed by the hand-built `body`.
fn hashed(tag: &str, body: impl FnOnce(&mut Vec<u8>)) -> [u8; 32] {
    let mut buf = Vec::new();
    put_bytes(&mut buf, tag.as_bytes());
    body(&mut buf);
    *blake3::hash(&buf).as_bytes()
}

fn written(write: impl FnOnce(&mut CanonicalWriter)) -> [u8; 32] {
    let mut writer = CanonicalWriter::new(TAG);
    write(&mut writer);
    writer.finish()
}

fn word_list(buf: &mut Vec<u8>, words: &[u64]) {
    put_word(buf, words.len() as u64);
    for word in words {
        put_word(buf, *word);
    }
}

fn digest_list(buf: &mut Vec<u8>, digests: &[[u8; 32]]) {
    put_word(buf, digests.len() as u64);
    for digest in digests {
        put_bytes(buf, digest);
    }
}

fn text_list(buf: &mut Vec<u8>, texts: &[&str]) {
    put_word(buf, texts.len() as u64);
    for text in texts {
        put_bytes(buf, text.as_bytes());
    }
}

fn sorted_distinct<T: Ord + Clone>(items: &[T]) -> Vec<T> {
    items.iter().cloned().collect::<BTreeSet<_>>().into_iter().collect()
}

fn sorted_all<T: Ord + Clone>(items: &[T]) -> Vec<T> {
    let mut out = items.to_vec();
    out.sort();
    out
}

// ---- the generated variants and the collection key --------------------------------------

/// Every permutation, single repeat and single deletion of fixture positions.
fn variants(len: usize) -> Vec<Vec<usize>> {
    let base: Vec<usize> = (0..len).collect();
    let mut all = permutations(&base);
    for at in 0..len {
        let mut repeated = base.clone();
        repeated.insert(at + 1, at);
        all.extend(permutations(&repeated));
        let mut dropped = base.clone();
        dropped.remove(at);
        all.extend(permutations(&dropped));
    }
    all.sort();
    all.dedup();
    all
}

fn class_key(class: Class, key: &mut Vec<usize>) {
    match class {
        Class::Ordered => {}
        Class::Set => {
            key.sort_unstable();
            key.dedup();
        }
        Class::Multiset => key.sort_unstable(),
    }
}

/// Run the bytes oracle on every variant (and on empty and all-equal input), then the
/// position-key comparator over the same variants.
fn law<T: Clone + std::fmt::Debug>(
    label: &str,
    class: Class,
    items: &[T],
    identity: impl Fn(&[T]) -> [u8; 32],
    expected: impl Fn(&[T]) -> [u8; 32],
) {
    for indices in variants(items.len()) {
        let values: Vec<T> = indices.iter().map(|&i| items[i].clone()).collect();
        assert_eq!(
            identity(&values),
            expected(&values),
            "{label}: bytes differ from the hand-built stream for {values:?}"
        );
    }
    assert_eq!(identity(&[]), expected(&[]), "{label}: empty input differs from the hand stream");
    let equal = vec![items[0].clone(); 3];
    assert_eq!(
        identity(&equal),
        expected(&equal),
        "{label}: all-equal input differs from the hand stream"
    );
    compare_variants(items, &|values| Some(identity(values)), |key| class_key(class, key));
}

// ---- words and u32 values ---------------------------------------------------------------

/// Words that carry real bits: signed zero, NaN payloads, the extremes.
fn real_bit_words() -> [u64; 5] {
    [
        0.0_f64.to_bits(),
        (-0.0_f64).to_bits(),
        0x7ff8_0000_0000_0011,
        0x7ff8_0000_0000_0012,
        u64::MAX,
    ]
}

#[test]
fn word_set_ignores_order_and_repeats_and_frames_as_a_sorted_list() {
    let a = written(|w| {
        w.word_set(vec![3, 1, 2]);
    });
    let b = written(|w| {
        w.word_set(vec![1, 2, 2, 3, 3, 3]);
    });
    assert_eq!(a, b, "word set multiplicity: a repeat changed the digest");
    let dropped = written(|w| {
        w.word_set(vec![1, 2]);
    });
    assert_ne!(a, dropped, "word set membership: a dropped word kept the digest");
    for items in [vec![5, 1, 9, 2, 7], real_bit_words().to_vec()] {
        law(
            "word set",
            Class::Set,
            &items,
            |v| {
                written(|w| {
                    w.word_set(v.to_vec());
                })
            },
            |v| hashed(TAG, |buf| word_list(buf, &sorted_distinct(v))),
        );
    }
}

#[test]
fn word_multiset_ignores_order_keeps_repeats_and_frames_as_a_sorted_list() {
    let a = written(|w| {
        w.word_multiset(vec![3, 1, 2]);
    });
    let b = written(|w| {
        w.word_multiset(vec![1, 2, 3]);
    });
    assert_eq!(a, b, "word multiset order: a permutation changed the digest");
    let repeated = written(|w| {
        w.word_multiset(vec![1, 2, 2, 3]);
    });
    assert_ne!(a, repeated, "word multiset multiplicity: a repeat kept the digest");
    for items in [vec![5, 1, 9, 2, 7], real_bit_words().to_vec()] {
        law(
            "word multiset",
            Class::Multiset,
            &items,
            |v| {
                written(|w| {
                    w.word_multiset(v.to_vec());
                })
            },
            |v| hashed(TAG, |buf| word_list(buf, &sorted_all(v))),
        );
    }
}

#[test]
fn signed_zero_and_nan_payload_words_stay_distinct_and_in_word_order() {
    let [zero, negative_zero, nan_a, nan_b, _] = real_bit_words();
    let digest = |values: Vec<u64>| {
        written(|w| {
            w.word_set(values);
        })
    };
    assert_ne!(digest(vec![zero]), digest(vec![negative_zero]), "signed zero merged");
    assert_ne!(digest(vec![nan_a]), digest(vec![nan_b]), "NaN payloads merged");
    assert_eq!(
        digest(vec![negative_zero, nan_b, zero, nan_a]),
        hashed(TAG, |buf| word_list(buf, &[zero, nan_a, nan_b, negative_zero])),
        "set order is the unsigned order of the bit patterns"
    );
}

#[test]
fn u32_set_ignores_order_and_repeats_and_frames_as_widened_words() {
    let a = written(|w| {
        w.u32_set(vec![3, 1, 2]);
    });
    let b = written(|w| {
        w.u32_set(vec![2, 1, 3, 3, 1]);
    });
    assert_eq!(a, b, "u32 set multiplicity: a repeat or permutation changed the digest");
    law(
        "u32 set",
        Class::Set,
        &[7_u32, 1, 0, u32::MAX, 300],
        |v| {
            written(|w| {
                w.u32_set(v.to_vec());
            })
        },
        |v| {
            let words: Vec<u64> = sorted_distinct(v).into_iter().map(u64::from).collect();
            hashed(TAG, |buf| word_list(buf, &words))
        },
    );
}

#[test]
fn u32_multiset_ignores_order_and_keeps_repeats() {
    law(
        "u32 multiset",
        Class::Multiset,
        &[7_u32, 1, 0, u32::MAX, 300],
        |v| {
            written(|w| {
                w.u32_multiset(v.to_vec());
            })
        },
        |v| {
            let words: Vec<u64> = sorted_all(v).into_iter().map(u64::from).collect();
            hashed(TAG, |buf| word_list(buf, &words))
        },
    );
}

// ---- digests and texts ------------------------------------------------------------------

fn fixture_digests() -> [[u8; 32]; 5] {
    [0_u8, 1, 2, 3, 4].map(|n| *blake3::hash(&[n]).as_bytes())
}

#[test]
fn digest_sets_and_multisets_frame_sorted_byte_strings() {
    let items = fixture_digests();
    law(
        "digest set",
        Class::Set,
        &items,
        |v| {
            written(|w| {
                w.digest_set(v.to_vec());
            })
        },
        |v| hashed(TAG, |buf| digest_list(buf, &sorted_distinct(v))),
    );
    law(
        "digest multiset",
        Class::Multiset,
        &items,
        |v| {
            written(|w| {
                w.digest_multiset(v.to_vec());
            })
        },
        |v| hashed(TAG, |buf| digest_list(buf, &sorted_all(v))),
    );
}

/// Texts that share prefixes, including the empty text.
const PREFIXED: [&str; 5] = ["a", "ab", "abc", "", "b"];

/// Texts whose UTF-8 byte order is not the order of their lengths or of their UTF-16 units.
const MULTI_BYTE: [&str; 5] = ["z", "\u{e9}", "\u{ff5e}", "\u{1f600}", "ab"];

fn by_bytes(texts: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = texts.iter().map(|t| (*t).to_owned()).collect();
    out.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    out
}

fn by_bytes_distinct(texts: &[&str]) -> Vec<String> {
    let mut out = by_bytes(texts);
    out.dedup();
    out
}

fn as_strs(texts: &[String]) -> Vec<&str> {
    texts.iter().map(String::as_str).collect()
}

#[test]
fn text_multiset_orders_by_utf8_bytes_and_keeps_repeats() {
    let once = written(|w| {
        w.text_multiset(&["a"]);
    });
    let twice = written(|w| {
        w.text_multiset(&["a", "a"]);
    });
    assert_ne!(once, twice, "text multiset multiplicity: a repeated text kept the digest");
    for fixture in [PREFIXED, MULTI_BYTE] {
        law(
            "text multiset",
            Class::Multiset,
            &fixture,
            |v| {
                written(|w| {
                    w.text_multiset(v);
                })
            },
            |v| hashed(TAG, |buf| text_list(buf, &as_strs(&by_bytes(v)))),
        );
    }
}

#[test]
fn text_set_equals_sorted_deduplicated_texts() {
    for fixture in [PREFIXED, MULTI_BYTE] {
        law(
            "text set",
            Class::Set,
            &fixture,
            |v| {
                written(|w| {
                    w.text_set(v);
                })
            },
            |v| hashed(TAG, |buf| text_list(buf, &as_strs(&by_bytes_distinct(v)))),
        );
        for indices in variants(fixture.len()) {
            let values: Vec<&str> = indices.iter().map(|&i| fixture[i]).collect();
            let sorted = by_bytes_distinct(&values);
            assert_eq!(
                written(|w| {
                    w.text_set(&values);
                }),
                written(|w| {
                    w.texts(&sorted);
                }),
                "text set equals sort, dedup and texts for {values:?}"
            );
        }
    }
    // Byte order, not length order or code point count: written out by hand.
    assert_eq!(by_bytes(&MULTI_BYTE), ["ab", "z", "\u{e9}", "\u{ff5e}", "\u{1f600}"]);
    // Length prefixes keep a split of the same letters distinct.
    let split = |parts: &[&str]| {
        written(|w| {
            w.text_set(parts);
        })
    };
    assert_ne!(split(&["a", "bc"]), split(&["ab", "c"]), "text set framing: splits merged");
}

// ---- content-ordered sets ---------------------------------------------------------------

type Entry = (u64, &'static str);

fn write_entry(writer: &mut CanonicalWriter, entry: &Entry) {
    writer.word(entry.0).text(entry.1);
}

fn entries() -> [Entry; 5] {
    [(2, "b"), (1, "z"), (2, "a"), (0, ""), (1, "a")]
}

fn entry_stream(buf: &mut Vec<u8>, items: &[Entry]) {
    put_word(buf, items.len() as u64);
    for (word, text) in items {
        put_word(buf, *word);
        put_bytes(buf, text.as_bytes());
    }
}

#[test]
fn sorted_set_frames_the_count_then_each_item_in_ascending_order() {
    let sorted = written(|w| {
        w.sorted_set(vec![3_u64, 1, 2], |w, v| {
            w.word(*v);
        });
    });
    assert_eq!(
        sorted,
        hashed(TAG, |buf| word_list(buf, &[1, 2, 3])),
        "sorted set stream: the items are not the ascending count-prefixed frame"
    );
    law(
        "sorted set",
        Class::Set,
        &entries(),
        |v| {
            written(|w| {
                w.sorted_set(v.to_vec(), write_entry);
            })
        },
        |v| hashed(TAG, |buf| entry_stream(buf, &sorted_distinct(v))),
    );
}

#[test]
fn sorted_multiset_frames_the_count_then_each_item_in_ascending_order() {
    law(
        "sorted multiset",
        Class::Multiset,
        &entries(),
        |v| {
            written(|w| {
                w.sorted_multiset(v.to_vec(), write_entry);
            })
        },
        |v| hashed(TAG, |buf| entry_stream(buf, &sorted_all(v))),
    );
}

#[test]
fn sorted_set_over_digests_equals_digest_set_and_multiset_equals_digest_multiset() {
    let items = fixture_digests();
    for indices in variants(items.len()) {
        let values: Vec<[u8; 32]> = indices.iter().map(|&i| items[i]).collect();
        assert_eq!(
            written(|w| {
                w.sorted_set(values.clone(), |w, d| {
                    w.bytes(d);
                });
            }),
            written(|w| {
                w.digest_set(values.clone());
            }),
            "sorted set over digests equals digest set for {indices:?}"
        );
        assert_eq!(
            written(|w| {
                w.sorted_multiset(values.clone(), |w, d| {
                    w.bytes(d);
                });
            }),
            written(|w| {
                w.digest_multiset(values.clone());
            }),
            "sorted multiset over digests equals digest multiset for {indices:?}"
        );
    }
}

/// A key whose order ignores the label it writes: the hazard `sorted_set` documents.
#[derive(Clone, Copy, Debug)]
struct Tied {
    key: u8,
    label: u8,
}
impl PartialEq for Tied {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}
impl Eq for Tied {}
impl PartialOrd for Tied {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Tied {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key.cmp(&other.key)
    }
}

#[test]
fn an_ord_that_ignores_written_content_lets_input_order_reach_the_bytes() {
    let first = Tied { key: 1, label: 10 };
    let second = Tied { key: 1, label: 20 };
    let digest = |items: Vec<Tied>| {
        written(|w| {
            w.sorted_set(items, |w, t| {
                w.word(u64::from(t.key)).word(u64::from(t.label));
            });
        })
    };
    // The documented hazard, executed: items equal under Ord but distinct in what they write.
    assert_ne!(
        digest(vec![first, second]),
        digest(vec![second, first]),
        "documented hazard: tied items did not expose the input order"
    );
    // The same items under an Ord over everything written are order-free.
    let full = |items: Vec<(u8, u8)>| {
        written(|w| {
            w.sorted_set(items, |w, (key, label)| {
                w.word(u64::from(*key)).word(u64::from(*label));
            });
        })
    };
    assert_eq!(full(vec![(1, 10), (1, 20)]), full(vec![(1, 20), (1, 10)]));
}

// ---- encoded items ----------------------------------------------------------------------

fn item_digest(body: impl FnOnce(&mut Vec<u8>)) -> [u8; 32] {
    hashed(SET_ITEM_TAG, body)
}

fn pair_items() -> [(u64, u64); 4] {
    [(1, 2), (2, 1), (0, 0), (7, 7)]
}

fn write_pair(writer: &mut CanonicalWriter, pair: &(u64, u64)) {
    writer.word(pair.0).word(pair.1);
}

fn pair_digests(items: &[(u64, u64)]) -> Vec<[u8; 32]> {
    items
        .iter()
        .map(|(a, b)| {
            item_digest(|buf| {
                put_word(buf, *a);
                put_word(buf, *b);
            })
        })
        .collect()
}

#[test]
fn encoded_set_and_multiset_digest_each_item_then_frame_the_sorted_digests() {
    let items = pair_items();
    law(
        "encoded set",
        Class::Set,
        &items,
        |v| {
            written(|w| {
                w.encoded_set(v, write_pair);
            })
        },
        |v| hashed(TAG, |buf| digest_list(buf, &sorted_distinct(&pair_digests(v)))),
    );
    law(
        "encoded multiset",
        Class::Multiset,
        &items,
        |v| {
            written(|w| {
                w.encoded_multiset(v, write_pair);
            })
        },
        |v| hashed(TAG, |buf| digest_list(buf, &sorted_all(&pair_digests(v)))),
    );
}

#[test]
fn keyed_multiset_orders_by_key_then_item_digest_and_keeps_every_repeat() {
    const ITEM_TAG: &str = "law.keyed_item";
    let items = [(1_u64, 2_u64), (1, 1), (0, 9), (7, 7)];
    law(
        "keyed multiset",
        Class::Multiset,
        &items,
        |v| {
            written(|w| {
                w.keyed_multiset(v, ITEM_TAG, |pair| pair.0, write_pair);
            })
        },
        |v| {
            let mut keyed: Vec<(u64, [u8; 32], (u64, u64))> = v
                .iter()
                .map(|&(a, b)| {
                    let digest = hashed(ITEM_TAG, |buf| {
                        put_word(buf, a);
                        put_word(buf, b);
                    });
                    (a, digest, (a, b))
                })
                .collect();
            keyed.sort_by(|x, y| (x.0, x.1).cmp(&(y.0, y.1)));
            hashed(TAG, |buf| {
                put_word(buf, keyed.len() as u64);
                for (_, _, (a, b)) in &keyed {
                    put_word(buf, *a);
                    put_word(buf, *b);
                }
            })
        },
    );
}

#[test]
fn encode_set_is_the_encoded_multiset_with_the_item_encoder() {
    let ids = [3_u32, 1, 4, 1, 5].map(VariableId::from_raw);
    for indices in variants(ids.len()) {
        let values: Vec<VariableId> = indices.iter().map(|&i| ids[i]).collect();
        assert_eq!(
            written(|w| encode_set(w, &values)),
            written(|w| {
                w.encoded_multiset(&values, |item_writer, item| item.encode(item_writer));
            }),
            "encode_set differs from encoded_multiset for {indices:?}"
        );
    }
}

// ---- ordered items ----------------------------------------------------------------------

#[test]
fn ordered_items_frame_the_count_then_each_item_in_the_order_given() {
    let ordered = written(|w| {
        w.ordered_items(&[3_u64, 1, 2], |w, v| {
            w.word(*v);
        });
    });
    assert_eq!(
        ordered,
        hashed(TAG, |buf| word_list(buf, &[3, 1, 2])),
        "ordered items stream: the items are not the count-prefixed frame in the given order"
    );
    law(
        "ordered items",
        Class::Ordered,
        &entries(),
        |v| {
            written(|w| {
                w.ordered_items(v, write_entry);
            })
        },
        |v| hashed(TAG, |buf| entry_stream(buf, v)),
    );
}

#[test]
fn uncounted_items_are_the_items_in_order_with_no_count_word() {
    let uncounted = written(|w| {
        w.ordered_items_uncounted(&[3_u64, 1, 2], |w, v| {
            w.word(*v);
        });
    });
    assert_eq!(
        uncounted,
        hashed(TAG, |buf| {
            for word in [3, 1, 2] {
                put_word(buf, word);
            }
        }),
        "uncounted items stream: the items are not the bare words in the given order"
    );
}

#[test]
fn ordered_stream_writes_the_count_then_each_item_like_the_slice_primitive() {
    let items = [3_u64, 1, 2];
    let streamed = written(|w| {
        w.ordered_stream(items.len(), items.iter().copied(), |w, v| {
            w.word(v);
        });
    });
    assert_eq!(streamed, hashed(TAG, |buf| word_list(buf, &[3, 1, 2])));
    let sliced = written(|w| {
        w.ordered_items(&items, |w, v| {
            w.word(*v);
        });
    });
    assert_eq!(streamed, sliced, "stream and slice forms write the same bytes");
}

#[test]
fn an_ordered_stream_whose_length_differs_from_its_count_is_refused_in_debug() {
    if !cfg!(debug_assertions) {
        return;
    }
    for count in [2_usize, 4] {
        let refused = catch_unwind(AssertUnwindSafe(|| {
            written(|w| {
                w.ordered_stream(count, [3_u64, 1, 2], |w, v| {
                    w.word(v);
                });
            })
        }));
        assert!(refused.is_err(), "count {count} over three items must be refused");
    }
}

// ---- the data-level order ---------------------------------------------------------------

#[test]
fn canonical_order_functions_match_an_independent_set_and_multiset() {
    let items = [4_u32, 9, 1, 6, 2];
    for indices in variants(items.len()) {
        let values: Vec<u32> = indices.iter().map(|&i| items[i]).collect();
        let distinct: Vec<u32> = sorted_distinct(&values);
        let all: Vec<u32> = sorted_all(&values);
        assert_eq!(set(values.clone()), distinct, "set of {values:?}");
        assert_eq!(multiset(values.clone()), all, "multiset of {values:?}");
        let strictly =
            values.iter().enumerate().all(|(i, a)| values[i + 1..].iter().all(|b| a < b));
        let weakly = values.iter().enumerate().all(|(i, a)| values[i + 1..].iter().all(|b| a <= b));
        assert_eq!(is_set(&values), strictly, "is_set of {values:?}");
        assert_eq!(is_multiset(&values), weakly, "is_multiset of {values:?}");
        assert!(is_set(&set(values.clone())) && is_multiset(&multiset(values)));
    }
    let empty: [u32; 0] = [];
    assert!(is_set(&empty) && is_multiset(&empty));
    assert!(!is_set(&[1, 1]) && is_multiset(&[1, 1]));
}

// ---- the comparator itself --------------------------------------------------------------

#[test]
fn law_comparator_accepts_correct_identities_and_rejects_wrong_ones() {
    let normalize = |key: &mut Vec<usize>| {
        key.sort_unstable();
        key.dedup();
    };
    let correct = |values: &[u64]| {
        let mut key = values.to_vec();
        key.sort_unstable();
        key.dedup();
        Some(key)
    };
    let accepted =
        catch_unwind(AssertUnwindSafe(|| compare_variants(&[1_u64, 2, 3], &correct, normalize)));
    assert!(accepted.is_ok(), "comparator false alarm: a correct set identity was rejected");
    let order_sensitive = |values: &[u64]| Some(values.to_vec());
    let rejected = catch_unwind(AssertUnwindSafe(|| {
        compare_variants(&[1_u64, 2, 3], &order_sensitive, normalize);
    }));
    assert!(rejected.is_err(), "comparator vacuity: an order-sensitive identity was accepted");
}

// ---- reals ------------------------------------------------------------------------------

/// Bit patterns that separate signed zero, NaN payloads of both signs and the infinities.
const REAL_BITS_A: [u64; 5] = [
    0.0_f64.to_bits(),
    (-0.0_f64).to_bits(),
    0x7ff8_0000_0000_0011,
    0xfff8_0000_0000_0012,
    f64::INFINITY.to_bits(),
];
const REAL_BITS_B: [u64; 5] = [
    f64::NEG_INFINITY.to_bits(),
    1.0_f64.to_bits(),
    (-1.0_f64).to_bits(),
    0x7ff8_0000_0000_0013,
    (-0.0_f64).to_bits(),
];

/// The position of a bit pattern in the IEEE-754 total order, spelled out from the standard:
/// negatives reverse, positives follow them.
fn total_position(bits: u64) -> u64 {
    if bits >> 63 == 1 { !bits } else { bits | (1 << 63) }
}

fn reals_of(bits: &[u64]) -> Vec<f64> {
    bits.iter().map(|b| f64::from_bits(*b)).collect()
}

fn bits_of(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn in_total_order(values: &[f64]) -> Vec<u64> {
    let mut bits = bits_of(values);
    bits.sort_by_key(|b| total_position(*b));
    bits
}

#[test]
fn total_real_equality_is_exactly_bit_equality() {
    let all: Vec<u64> = REAL_BITS_A.iter().chain(&REAL_BITS_B).copied().collect();
    for a in &all {
        for b in &all {
            assert_eq!(
                TotalReal(f64::from_bits(*a)) == TotalReal(f64::from_bits(*b)),
                a == b,
                "total real equality: {a:#x} and {b:#x} differ from bit equality"
            );
        }
    }
}

#[test]
fn total_real_order_is_total_cmp() {
    let all: Vec<u64> = REAL_BITS_A.iter().chain(&REAL_BITS_B).copied().collect();
    for a in &all {
        for b in &all {
            let (x, y) = (f64::from_bits(*a), f64::from_bits(*b));
            let expected = total_position(*a).cmp(&total_position(*b));
            assert_eq!(
                TotalReal(x).cmp(&TotalReal(y)),
                expected,
                "total real order: {a:#x} against {b:#x} is not the IEEE total order"
            );
            assert_eq!(TotalReal(x).cmp(&TotalReal(y)), x.total_cmp(&y), "total_cmp agreement");
            assert_eq!(TotalReal(x).partial_cmp(&TotalReal(y)), Some(expected));
        }
    }
}

fn expected_real_stream(values: &[f64], class: Class) -> [u8; 32] {
    let mut bits = in_total_order(values);
    if class == Class::Set {
        bits.dedup();
    }
    hashed(TAG, |buf| word_list(buf, &bits))
}

#[test]
fn real_set_ignores_order_and_bit_identical_repeats_and_frames_bit_words() {
    for fixture in [REAL_BITS_A, REAL_BITS_B] {
        law(
            "real set",
            Class::Set,
            &reals_of(&fixture),
            |v| {
                written(|w| {
                    w.real_set(v);
                })
            },
            |v| expected_real_stream(v, Class::Set),
        );
    }
    let digest = |v: &[f64]| {
        written(|w| {
            w.real_set(v);
        })
    };
    assert_ne!(digest(&[0.0]), digest(&[-0.0]), "real set representation: signed zero merged");
}

#[test]
fn real_multiset_ignores_order_and_keeps_repeats_and_frames_bit_words() {
    let digest = |v: &[f64]| {
        written(|w| {
            w.real_multiset(v);
        })
    };
    assert_ne!(
        digest(&[1.0, 2.0]),
        digest(&[1.0, 1.0, 2.0]),
        "real multiset multiplicity: a repeated real kept the digest"
    );
    for fixture in [REAL_BITS_A, REAL_BITS_B] {
        law(
            "real multiset",
            Class::Multiset,
            &reals_of(&fixture),
            |v| {
                written(|w| {
                    w.real_multiset(v);
                })
            },
            |v| expected_real_stream(v, Class::Multiset),
        );
    }
}

// ---- keys -------------------------------------------------------------------------------

/// A value with no `Ord`: only its key orders it.
#[derive(Clone, Debug, PartialEq)]
struct Keyed {
    key: u32,
    weight: f64,
}

fn keyed_fixture() -> Vec<Keyed> {
    [(40, 0.5), (10, f64::NAN), (30, -0.0), (20, 2.0), (50, 1.0)]
        .iter()
        .map(|&(key, weight)| Keyed { key, weight })
        .collect()
}

#[test]
fn by_unique_key_refuses_every_repeated_key_pair() {
    let base = keyed_fixture();
    for i in 0..base.len() {
        for j in 0..base.len() {
            if i == j {
                continue;
            }
            let mut repeated = base.clone();
            repeated[j].key = base[i].key;
            for arrangement in permutations(&repeated) {
                assert_eq!(
                    by_unique_key(arrangement.clone(), |k| k.key),
                    Err(DuplicateKey),
                    "by_unique_key admission: a repeated key was admitted for positions {i} and {j}"
                );
            }
        }
    }
    // A whole item listed twice repeats its key too.
    let mut doubled = base.clone();
    doubled.push(base[2].clone());
    assert_eq!(
        by_unique_key(doubled, |k| k.key),
        Err(DuplicateKey),
        "by_unique_key admission: a repeated item was admitted"
    );
}

#[test]
fn by_unique_key_orders_values_without_ord_by_key_alone() {
    let base = keyed_fixture();
    let expected_keys = [10, 20, 30, 40, 50];
    let mut expected = base.clone();
    expected.sort_by_key(|k| k.key);
    assert_eq!(expected.iter().map(|k| k.key).collect::<Vec<_>>(), expected_keys);
    for arrangement in permutations(&base) {
        let ordered = by_unique_key(arrangement.clone(), |k| k.key).expect("unique keys");
        assert_eq!(
            ordered.iter().map(|k| k.key).collect::<Vec<_>>(),
            expected_keys,
            "by_unique_key order for {arrangement:?}"
        );
        // The weights follow their keys; NaN compares unequal, so compare bits.
        let weights: Vec<u64> = ordered.iter().map(|k| k.weight.to_bits()).collect();
        let want: Vec<u64> = expected.iter().map(|k| k.weight.to_bits()).collect();
        assert_eq!(weights, want, "by_unique_key kept each value with its key");
    }
    assert_eq!(by_unique_key(Vec::<Keyed>::new(), |k| k.key), Ok(Vec::new()));
}

#[test]
fn multiset_by_key_orders_by_key_and_keeps_every_repeat() {
    let base = keyed_fixture();
    let mut expected = base.clone();
    expected.sort_by_key(|k| k.key);
    let want: Vec<(u32, u64)> = expected.iter().map(|k| (k.key, k.weight.to_bits())).collect();
    for arrangement in permutations(&base) {
        let got = multiset_by_key(arrangement, |k| k.key);
        let got: Vec<(u32, u64)> = got.iter().map(|k| (k.key, k.weight.to_bits())).collect();
        assert_eq!(got, want, "multiset_by_key order");
    }
    // A repeated key keeps both items: items with equal keys are interchangeable by contract.
    let mut repeated = base.clone();
    repeated.push(Keyed { key: 20, weight: 2.0 });
    for arrangement in permutations(&repeated) {
        let got = multiset_by_key(arrangement, |k| k.key);
        assert_eq!(got.len(), 6, "multiset_by_key dropped a repeat");
        let keys: Vec<u32> = got.iter().map(|k| k.key).collect();
        assert_eq!(keys, [10, 20, 20, 30, 40, 50]);
    }
    assert!(multiset_by_key(Vec::<Keyed>::new(), |k| k.key).is_empty());
}

// ---- the development probe -----------------------------------------------------------------

mod probe {
    use std::fmt::Debug;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::canonical_probe::{Operator, Probe, scoped};

    const SOURCE: &str = include_str!("canonical_primitive_laws.rs");
    const OPERATORS: [Operator; 5] = [
        Operator::AsOrdered,
        Operator::AsMultiset,
        Operator::AsSet,
        Operator::DropLast,
        Operator::Reverse,
    ];

    fn scratch(tag: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "antecedent_probe_{}_{}_{tag}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_file(&path);
        path
    }

    #[allow(
        clippy::trivially_copy_pass_by_ref,
        reason = "the item writer of a collection primitive borrows its item"
    )]
    fn put(writer: &mut CanonicalWriter, value: &u64) {
        writer.word(*value);
    }

    /// Every collection primitive of the writer once, each call on its own line, over a
    /// fixture that is unsorted, repeats one element and has more than one distinct element.
    fn write_all(writer: &mut CanonicalWriter) {
        let digests = [[3u8; 32], [1u8; 32], [1u8; 32], [2u8; 32]];
        writer.words(&[5, 3, 3, 9]);
        writer.u32s(&[5, 3, 3, 9]);
        writer.reals(&[2.0, 1.0, 1.0, 3.0]);
        writer.digests(&digests);
        writer.texts(&["b", "a", "a", "c"]);
        writer.ordered_items(&[5u64, 3, 3, 9], put);
        writer.ordered_items_uncounted(&[5u64, 3, 3, 9], put);
        writer.ordered_stream(4, [5u64, 3, 3, 9], |w, v| {
            w.word(v);
        });
        writer.word_set(vec![5, 3, 3, 9]);
        writer.u32_set(vec![5, 3, 3, 9]);
        writer.digest_set(digests.to_vec());
        writer.text_set(&["b", "a", "a", "c"]);
        writer.real_set(&[2.0, 1.0, 1.0, 3.0]);
        writer.sorted_set(vec![5u64, 3, 3, 9], put);
        writer.encoded_set(&[(5u64, 1u64), (3, 2), (9, 4), (3, 2)], write_pair);
        writer.word_multiset(vec![5, 3, 3, 9]);
        writer.u32_multiset(vec![5, 3, 3, 9]);
        writer.digest_multiset(digests.to_vec());
        writer.text_multiset(&["b", "a", "a", "c"]);
        writer.real_multiset(&[2.0, 1.0, 1.0, 3.0]);
        writer.sorted_multiset(vec![5u64, 3, 3, 9], put);
        writer.encoded_multiset(&[(5u64, 1u64), (3, 2), (9, 4), (3, 2)], write_pair);
        writer.keyed_multiset(
            &[(5u64, 1u64), (3, 2), (9, 4), (3, 2)],
            "law.keyed",
            |p| p.0,
            write_pair,
        );
    }

    fn write_all_digest() -> [u8; 32] {
        written(write_all)
    }

    /// `(primitive, class, length)` of `write_all`, in call order.
    const WRITER_CALLS: [(&str, &str, usize); 23] = [
        ("words", "ordered", 4),
        ("u32s", "ordered", 4),
        ("reals", "ordered", 4),
        ("digests", "ordered", 4),
        ("texts", "ordered", 4),
        ("ordered_items", "ordered", 4),
        ("ordered_items_uncounted", "ordered", 4),
        ("ordered_stream", "ordered", 4),
        ("word_set", "set", 4),
        ("u32_set", "set", 4),
        ("digest_set", "set", 4),
        ("text_set", "set", 4),
        ("real_set", "set", 4),
        ("sorted_set", "set", 4),
        ("encoded_set", "set", 4),
        ("word_multiset", "multiset", 4),
        ("u32_multiset", "multiset", 4),
        ("digest_multiset", "multiset", 4),
        ("text_multiset", "multiset", 4),
        ("real_multiset", "multiset", 4),
        ("sorted_multiset", "multiset", 4),
        ("encoded_multiset", "multiset", 4),
        ("keyed_multiset", "multiset", 4),
    ];

    /// The data-level declarations once, each call on its own line.
    fn data_all() -> Vec<u64> {
        let mut out = Vec::new();
        out.extend(set(vec![5u64, 3, 3, 9]));
        out.push(0);
        out.extend(multiset(vec![5u64, 3, 3, 9]));
        out.push(0);
        out.extend(ordered(vec![5u64, 3, 3, 9]));
        out.push(0);
        let keyed = by_unique_key(vec![(5u64, 1u64), (3, 2), (9, 3)], |pair| pair.0);
        out.extend(keyed.unwrap_or_default().iter().map(|pair| pair.0 * 100 + pair.1));
        out.push(0);
        let by_key = multiset_by_key(vec![(5u64, 1u64), (3, 2), (3, 3), (9, 4)], |pair| pair.0);
        out.extend(by_key.iter().map(|pair| pair.0 * 100 + pair.1));
        out
    }

    const DATA_CALLS: [(&str, &str, usize); 5] = [
        ("set", "set", 4),
        ("multiset", "multiset", 4),
        ("ordered", "ordered", 4),
        ("by_unique_key", "set", 3),
        ("multiset_by_key", "multiset", 4),
    ];

    struct Line {
        location: String,
        class: String,
        primitive: String,
        len: usize,
    }

    fn traced<T>(run: &dyn Fn() -> T) -> (T, Vec<Line>) {
        let path = scratch("trace");
        let result = scoped(Probe::new(Some(&path), None, None), run);
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let _ = std::fs::remove_file(&path);
        let lines = text
            .lines()
            .map(|line| {
                let fields: Vec<&str> = line.split('\t').collect();
                assert_eq!(fields.len(), 4, "trace line {line:?}");
                Line {
                    location: fields[0].to_owned(),
                    class: fields[1].to_owned(),
                    primitive: fields[2].to_owned(),
                    len: fields[3].parse().expect("length"),
                }
            })
            .collect();
        (result, lines)
    }

    /// The outcome with `mutant` set, and the text of the hit file when it was created.
    fn mutated<T>(run: &dyn Fn() -> T, mutant: &str) -> (T, Option<String>) {
        let hit = scratch("hit");
        let result = scoped(Probe::new(None, Some(mutant), Some(&hit)), run);
        let text = std::fs::read_to_string(&hit).ok();
        let _ = std::fs::remove_file(&hit);
        (result, text)
    }

    fn applies(operator: Operator, primitive: &str, class: &str) -> bool {
        match operator {
            Operator::DropLast => true,
            Operator::Reverse => class == "ordered",
            Operator::AsOrdered => class == "set" || class == "multiset",
            Operator::AsMultiset => class == "set" && primitive != "by_unique_key",
            Operator::AsSet => class == "multiset",
        }
    }

    fn check_calls(lines: &[Line], expected: &[(&str, &str, usize)]) {
        assert_eq!(lines.len(), expected.len(), "one trace line per distinct call");
        let own_file = file!();
        for (line, (primitive, class, len)) in lines.iter().zip(expected) {
            assert_eq!(line.primitive, *primitive);
            assert_eq!(line.class, *class, "{primitive}");
            assert_eq!(line.len, *len, "{primitive}");
            let mut parts = line.location.rsplitn(3, ':');
            let column: usize = parts.next().and_then(|c| c.parse().ok()).expect("column");
            let number: usize = parts.next().and_then(|n| n.parse().ok()).expect("line");
            assert_eq!(parts.next(), Some(own_file), "{primitive} is called from this file");
            let text = SOURCE.lines().nth(number - 1).expect("source line");
            let at: String = text.chars().skip(column - 1).collect();
            assert!(
                at.starts_with(&format!("{primitive}(")),
                "{primitive}: {} names the call, found {at:?}",
                line.location
            );
        }
    }

    fn check_every_operator<T: PartialEq + Debug>(
        run: &dyn Fn() -> T,
        expected: &[(&str, &str, usize)],
    ) {
        let (baseline, lines) = traced(run);
        check_calls(&lines, expected);
        let mut applied = 0;
        for line in &lines {
            for operator in OPERATORS {
                let mutant = format!("{}:{}", line.location, operator.name());
                let (outcome, hit) = mutated(run, &mutant);
                if line.primitive == "ordered_stream" && operator == Operator::Reverse {
                    // A stream is consumed in order: reversing it does not apply.
                    assert_eq!(outcome, baseline, "{mutant} (stream) must not change anything");
                } else if applies(operator, &line.primitive, &line.class) {
                    applied += 1;
                    assert_ne!(outcome, baseline, "{mutant} ({}) changed nothing", line.primitive);
                    assert_eq!(hit.as_deref(), Some(mutant.as_str()), "{mutant} hit record");
                } else {
                    assert_eq!(outcome, baseline, "{mutant} ({}) must not apply", line.primitive);
                    assert_eq!(hit, None, "{mutant} ({}) must not record a hit", line.primitive);
                }
            }
        }
        assert!(applied >= lines.len() * 2, "every call has at least two applicable operators");
    }

    #[test]
    fn the_trace_names_each_writer_call_site_with_its_class_primitive_and_length() {
        let (_, lines) = traced(&write_all_digest);
        check_calls(&lines, &WRITER_CALLS);
    }

    #[test]
    fn the_trace_names_each_data_level_declaration_with_its_class_and_length() {
        let (_, lines) = traced(&data_all);
        check_calls(&lines, &DATA_CALLS);
    }

    #[test]
    fn a_repeated_call_site_is_traced_once() {
        let path = scratch("repeat");
        scoped(Probe::new(Some(&path), None, None), || {
            for _ in 0..50 {
                written(|writer| {
                    writer.word_set(vec![2, 1]);
                });
            }
        });
        let text = std::fs::read_to_string(&path).expect("trace file");
        let _ = std::fs::remove_file(&path);
        assert_eq!(text.lines().count(), 1);
    }

    #[test]
    fn each_operator_changes_the_identity_where_it_applies_and_is_inert_elsewhere() {
        check_every_operator(&write_all_digest, &WRITER_CALLS);
    }

    #[test]
    fn each_operator_changes_the_data_where_it_applies_and_is_inert_elsewhere() {
        check_every_operator(&data_all, &DATA_CALLS);
    }

    #[test]
    fn a_mutant_names_exactly_one_location() {
        let (baseline, lines) = traced(&write_all_digest);
        let first = &lines[6];
        let parts: Vec<&str> = first.location.rsplitn(3, ':').collect();
        let (column, number, file) = (parts[0], parts[1], parts[2]);
        let column: usize = column.parse().expect("column");
        let number: usize = number.parse().expect("line");
        for location in [
            format!("{file}:{number}:{}", column + 1),
            format!("{file}:{}:{column}", number + 1000),
            format!("{file}x:{number}:{column}"),
        ] {
            let (outcome, hit) = mutated(&write_all_digest, &format!("{location}:drop_last"));
            assert_eq!(outcome, baseline, "{location}");
            assert_eq!(hit, None, "{location}");
        }
    }

    #[test]
    fn a_malformed_mutant_or_an_unknown_operator_is_off() {
        let baseline = write_all_digest();
        let location = traced(&write_all_digest).1[6].location.clone();
        let malformed = [
            String::new(),
            "word_set".to_owned(),
            format!("{location}:sideways"),
            format!("{location}:"),
        ];
        for mutant in &malformed {
            let (outcome, hit) = mutated(&write_all_digest, mutant);
            assert_eq!(outcome, baseline, "{mutant:?}");
            assert_eq!(hit, None, "{mutant:?}");
        }
    }

    #[test]
    fn identities_are_the_same_with_the_probe_off_tracing_or_pointed_elsewhere() {
        let off = scoped(Probe::new(None, None, None), write_all_digest);
        let (tracing, _) = traced(&write_all_digest);
        let (elsewhere, hit) = mutated(&write_all_digest, "nowhere.rs:1:1:reverse");
        assert_eq!(tracing, off);
        assert_eq!(elsewhere, off);
        assert_eq!(hit, None);
    }

    #[test]
    fn a_hit_is_recorded_once_and_the_first_record_stands() {
        let (_, lines) = traced(&write_all_digest);
        let mutant = format!("{}:drop_last", lines[6].location);
        let hit = scratch("once");
        scoped(Probe::new(None, Some(&mutant), Some(&hit)), || {
            write_all_digest();
            write_all_digest();
        });
        assert_eq!(std::fs::read_to_string(&hit).ok().as_deref(), Some(mutant.as_str()));
        let _ = std::fs::remove_file(&hit);
    }

    /// The mutant keeps the framing well formed: the digest is exactly what the hand-built
    /// stream of the changed list is, with its true length.
    #[test]
    fn mutants_frame_the_changed_list_with_its_true_count() {
        fn at(primitive: &str, lines: &[Line]) -> String {
            lines.iter().find(|l| l.primitive == primitive).expect("call").location.clone()
        }
        fn isolated(write: impl Fn(&mut CanonicalWriter)) -> ([u8; 32], Vec<Line>) {
            traced(&|| written(&write))
        }
        let words = |writer: &mut CanonicalWriter| {
            writer.words(&[5, 3, 3, 9]);
        };
        let word_set = |writer: &mut CanonicalWriter| {
            writer.word_set(vec![5, 3, 3, 9]);
        };
        let word_multiset = |writer: &mut CanonicalWriter| {
            writer.word_multiset(vec![5, 3, 3, 9]);
        };
        let hand = |list: &[u64]| hashed(TAG, |buf| word_list(buf, list));
        let (_, lines) = isolated(words);
        let run = |mutant: &str| mutated(&|| written(words), mutant).0;
        assert_eq!(run(&format!("{}:reverse", at("words", &lines))), hand(&[9, 3, 3, 5]));
        assert_eq!(run(&format!("{}:drop_last", at("words", &lines))), hand(&[5, 3, 3]));
        let (_, lines) = isolated(word_set);
        let run = |mutant: &str| mutated(&|| written(word_set), mutant).0;
        let site = at("word_set", &lines);
        assert_eq!(run(&format!("{site}:as_ordered")), hand(&[5, 3, 3, 9]));
        assert_eq!(run(&format!("{site}:as_multiset")), hand(&[3, 3, 5, 9]));
        assert_eq!(run(&format!("{site}:drop_last")), hand(&[3, 5]));
        let (_, lines) = isolated(word_multiset);
        let run = |mutant: &str| mutated(&|| written(word_multiset), mutant).0;
        let site = at("word_multiset", &lines);
        assert_eq!(run(&format!("{site}:as_ordered")), hand(&[5, 3, 3, 9]));
        assert_eq!(run(&format!("{site}:as_set")), hand(&[3, 5, 9]));
        assert_eq!(run(&format!("{site}:drop_last")), hand(&[3, 3, 5]));
    }
}
