// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::identity_collection_laws::{compare_admission_cases, compare_variants, permutations};

#[test]
fn explicit_cases_detect_vacuity_bad_identities_and_refusals() {
    let cases = [(0, Ok(0)), (1, Ok(1)), (2, Err("invalid"))];
    compare_admission_cases(&cases, |x| if *x == 2 { Err("invalid") } else { Ok(*x) });
    let fails =
        |f: &dyn Fn()| assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err());
    fails(&|| compare_admission_cases(&cases, |x| if *x == 2 { Err("invalid") } else { Ok(0) }));
    fails(&|| compare_admission_cases(&cases, |_| Err::<i32, _>("invalid")));
    fails(&|| compare_admission_cases(&cases, |x| if *x == 2 { Err("wrong") } else { Ok(*x) }));
    fails(&|| compare_admission_cases(&cases, |x| Ok::<_, &str>(*x)));
    fails(&|| compare_admission_cases::<i32, i32, &str, i32>(&[], |x| Ok(*x)));
    fails(&|| compare_admission_cases(&cases[..2], |x| Ok(*x)));
    let repeated = [(0, Ok(0)), (1, Ok(0)), (2, Err("invalid"))];
    fails(&|| compare_admission_cases(&repeated, |x| if *x == 2 { Err("invalid") } else { Ok(0) }));
    let equivalent = [(0, Ok(0)), (1, Ok(0)), (2, Err("invalid")), (3, Ok(3))];
    fails(&|| {
        compare_admission_cases(&equivalent, |x| if *x == 2 { Err("invalid") } else { Ok(*x) });
    });
}

#[test]
fn generated_permutations_match_independent_enumeration() {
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
    for n in 0..=5 {
        let input: Vec<_> = (0..n).collect();
        let mut sorted = permutations(&input);
        let mut expected = Vec::new();
        enumerate(&mut Vec::new(), &input, &mut expected);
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
            key.sort_unstable();
            key.dedup();
            Some(key)
        },
        |key| key.sort_unstable(),
    );
}

#[test]
#[should_panic(expected = "disagree with identities")]
fn collection_comparator_detects_order_dependence_for_sets() {
    compare_variants(&[1, 2, 3], &|xs| Some(xs.to_vec()), |key| {
        key.sort_unstable();
        key.dedup();
    });
}

#[test]
fn real_sequences_match_independent_wire_bytes_through_two_buffers() {
    // The oracle spells the format directly. Neither the word nor the scalar
    // writer can mask a shared framing defect in the bulk path.
    fn check(bits: &[u64]) {
        let values: Vec<_> = bits.iter().copied().map(f64::from_bits).collect();
        let mut writer = crate::identity::CanonicalWriter::new("x");
        writer.reals(&values).text("end");

        let mut expected = Vec::from(1_u64.to_le_bytes());
        expected.push(b'x');
        expected.extend_from_slice(&u64::try_from(bits.len()).unwrap().to_le_bytes());
        for word in bits {
            expected.extend_from_slice(&word.to_le_bytes());
        }
        expected.extend_from_slice(&3_u64.to_le_bytes());
        expected.extend_from_slice(b"end");
        assert_eq!(writer.finish(), *blake3::hash(&expected).as_bytes(), "length {}", bits.len());
    }

    // Distinct position tags expose dropped, duplicated and transposed blocks.
    let mut bits: Vec<u64> =
        (0_u64..=2049).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();
    for length in 0..=bits.len() {
        check(&bits[..length]);
    }
    for start in [0, 30, 1022, 2046] {
        bits[start..start + 4].copy_from_slice(&[
            0,
            (-0.0_f64).to_bits(),
            0x7ff8_0000_0000_0011,
            0x7ff8_0000_0000_0012,
        ]);
        check(&bits);
        bits.swap(start, start + 1);
        bits.swap(start + 2, start + 3);
        check(&bits);
    }
}
