// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::identity_collection_laws::{compare_variants, permutations};

#[test]
fn generated_permutations_match_independent_enumeration() {
    for n in 0..=5 {
        let input: Vec<_> = (0..n).collect();
        let actual = permutations(&input);
        let mut expected = Vec::new();
        fn enumerate(prefix: &mut Vec<usize>, remaining: &[usize], out: &mut Vec<Vec<usize>>) {
            if remaining.is_empty() {
                out.push(prefix.clone());
            }
            for i in 0..remaining.len() {
                prefix.push(remaining[i]);
                let mut rest = remaining.to_vec();
                rest.remove(i);
                enumerate(prefix, &rest, out);
                prefix.pop();
            }
        }
        enumerate(&mut Vec::new(), &input, &mut expected);
        let mut sorted = actual.clone();
        sorted.sort();
        expected.sort();
        assert_eq!(sorted, expected, "size {n}");
    }
}

#[test]
#[should_panic(expected = "disagree with identities")]
fn collection_comparator_detects_lost_multiplicity() {
    compare_variants(
        &[1, 2, 3],
        &|xs| {
            let mut key = xs.to_vec();
            key.sort();
            key.dedup();
            Some(key)
        },
        |key| key.sort(),
    );
}

#[test]
#[should_panic(expected = "disagree with identities")]
fn collection_comparator_detects_order_dependence_for_sets() {
    compare_variants(&[1, 2, 3], &|xs| Some(xs.to_vec()), |key| {
        key.sort();
        key.dedup();
    });
}
