//! Shared bounded comparisons for identity-site tests.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Every permutation of `items` (Heap's algorithm).
pub fn permutations<T: Clone>(items: &[T]) -> Vec<Vec<T>> {
    fn heap<T: Clone>(k: usize, items: &mut Vec<T>, out: &mut Vec<Vec<T>>) {
        if k <= 1 {
            out.push(items.clone());
            return;
        }
        for i in 0..k {
            heap(k - 1, items, out);
            if k.is_multiple_of(2) {
                items.swap(i, k - 1);
            } else {
                items.swap(0, k - 1);
            }
        }
    }
    let mut work = items.to_vec();
    let mut out = Vec::new();
    heap(work.len(), &mut work, &mut out);
    out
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

/// Compare every admitted generated variant against a collection key built from
/// fixture positions, independently of the encoder. Fixture positions must denote
/// distinct scientific elements. Refused variants do not assert an admission rule.
pub fn compare_variants<T: Clone, I: PartialEq + std::fmt::Debug>(
    items: &[T],
    identity: &impl Fn(&[T]) -> Option<I>,
    normalize: impl Fn(&mut Vec<usize>),
) {
    let labels: Vec<_> = (0..items.len()).collect();
    compare_labeled_variants(items, &labels, identity, normalize, true);
}

/// As `compare_variants`, but equal fixture values share an independent label.
pub fn compare_equal_variants<T: Clone + PartialEq, I: PartialEq + std::fmt::Debug>(
    items: &[T],
    identity: &impl Fn(&[T]) -> Option<I>,
    normalize: impl Fn(&mut Vec<usize>),
) {
    let labels: Vec<_> = items
        .iter()
        .enumerate()
        .map(|(i, item)| items[..i].iter().position(|earlier| earlier == item).unwrap_or(i))
        .collect();
    compare_labeled_variants(items, &labels, identity, normalize, true);
}

/// Compare equivalent variants when admission constraints exclude all generated
/// changes in meaning. Callers must separately test a valid distinguishing input.
pub fn compare_restricted_variants<T: Clone, I: PartialEq + std::fmt::Debug>(
    items: &[T],
    identity: &impl Fn(&[T]) -> Option<I>,
    normalize: impl Fn(&mut Vec<usize>),
) {
    let labels: Vec<_> = (0..items.len()).collect();
    compare_labeled_variants(items, &labels, identity, normalize, false);
}

/// Compare explicit scientific keys and refusal categories with a production path.
/// The caller constructs the bounded cases and their independent expected outcomes.
/// Include both a refusal and two distinct admitted keys, so a comparator
/// that always returns the same identity cannot satisfy the contract.
pub fn compare_admission_cases<T, K, R, I>(
    cases: &[(T, Result<K, R>)],
    evaluate: impl Fn(&T) -> Result<I, R>,
) where
    K: PartialEq + std::fmt::Debug,
    R: PartialEq + std::fmt::Debug,
    I: PartialEq + std::fmt::Debug,
{
    let mut admitted = Vec::new();
    for (index, (input, expected)) in cases.iter().enumerate() {
        let actual = evaluate(input);
        assert_eq!(
            actual.as_ref().err(),
            expected.as_ref().err(),
            "admission mismatch: case {index}"
        );
        if let (Ok(key), Ok(identity)) = (expected, actual) {
            admitted.push((key, identity));
        }
    }
    assert!(admitted.len() < cases.len(), "comparison needs a refused case");
    compare_admitted(&admitted, true);
}

fn compare_admitted<K: PartialEq + std::fmt::Debug, I: PartialEq + std::fmt::Debug>(
    admitted: &[(K, I)],
    require_distinct: bool,
) {
    assert!(admitted.len() >= 2, "collection comparison needs two admitted variants");
    assert!(
        !require_distinct || admitted.iter().skip(1).any(|(key, _)| key != &admitted[0].0),
        "collection comparison needs two admitted scientific keys"
    );
    for (i, (left_key, left_identity)) in admitted.iter().enumerate() {
        for (right_key, right_identity) in admitted.iter().skip(i + 1) {
            assert_eq!(
                left_key == right_key,
                left_identity == right_identity,
                "independent keys {left_key:?} and {right_key:?} disagree with identities"
            );
        }
    }
}

fn compare_labeled_variants<T: Clone, I: PartialEq + std::fmt::Debug>(
    items: &[T],
    labels: &[usize],
    identity: &impl Fn(&[T]) -> Option<I>,
    normalize: impl Fn(&mut Vec<usize>),
    require_distinct: bool,
) {
    assert!(items.len() <= 5, "collection comparison supports at most five fixture elements");
    let positions: Vec<_> = (0..items.len()).collect();
    let mut variants = permutations(&positions);
    for index in 0..items.len() {
        variants.extend(permutations(&repeated(&positions, index)));
        variants.extend(permutations(&dropped(&positions, index)));
    }
    variants.sort_unstable();
    variants.dedup();
    let admitted: Vec<_> = variants
        .into_iter()
        .filter_map(|indices| {
            let values: Vec<_> = indices.iter().map(|&i| items[i].clone()).collect();
            identity(&values).map(|result| {
                let mut key: Vec<_> = indices.iter().map(|&i| labels[i]).collect();
                normalize(&mut key);
                (key, result)
            })
        })
        .collect();
    compare_admitted(&admitted, require_distinct);
}

#[cfg(test)]
mod comparator_controls {
    use super::compare_admitted;

    #[test]
    fn comparator_rejects_equal_keys_with_distinct_identities() {
        // Equivalent inputs have one independent key but different identities.
        // Restricted comparisons permit this key set and must still compare the identities.
        let cases = [(0u8, 10u8), (0, 11)];
        let rejected = std::panic::catch_unwind(|| compare_admitted(&cases, false));
        let diagnostic = rejected.err().and_then(|panic| panic.downcast::<String>().ok());
        assert_eq!(
            diagnostic.as_deref().map(
                |message| message.contains("independent keys 0 and 0 disagree with identities")
            ),
            Some(true),
            "comparator self comparison: inconsistent identity accepted"
        );
    }
}
