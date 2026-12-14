//! Decoded set-valued wires must have precisely the constructor's canonical key order.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use crate::{
    ClassPriorIdentityWire, ObservationIdentityWire, SchemaWire, TransportIdentityWire, from_cbor,
    to_cbor,
};

#[test]
fn decoded_identity_keys_match_set_iteration_through_length_five() {
    // All 364 sequences of up to five keys over 0, 1, 2 include empty and singleton
    // inputs, all permutations of the full set and adjacent and separated duplicates.
    for length in 0..=5 {
        for mut number in 0..3_u32.pow(length) {
            let keys: Vec<u32> = (0..length)
                .map(|_| {
                    let key = number % 3;
                    number /= 3;
                    key
                })
                .collect();
            let set: BTreeSet<_> = keys.iter().copied().collect();
            let expected = set.into_iter().eq(keys.iter().copied());
            let transport = TransportIdentityWire {
                selection_graph: None,
                selection_nodes: None,
                selection_targets: keys.clone(),
                trial: None,
                selection_probability: None,
                treatment_probability: None,
            };
            let decoded: TransportIdentityWire = from_cbor(&to_cbor(&transport).unwrap()).unwrap();
            assert_eq!(decoded.is_canonical(), expected, "selection targets {keys:?}");

            let observation = ObservationIdentityWire {
                format: 1,
                schema: SchemaWire { variables: vec![] },
                observation: keys.iter().map(|k| format!("tag{k}")).collect(),
            };
            let decoded: ObservationIdentityWire =
                from_cbor(&to_cbor(&observation).unwrap()).unwrap();
            assert_eq!(decoded.is_canonical(), expected, "observation tags {keys:?}");

            // Give duplicate keys different masses. The key alone determines uniqueness.
            let prior = ClassPriorIdentityWire::Pairs(
                keys.iter().zip(0_u64..).map(|(&key, mass)| (u64::from(key), mass)).collect(),
            );
            let decoded: ClassPriorIdentityWire = from_cbor(&to_cbor(&prior).unwrap()).unwrap();
            assert_eq!(decoded.is_canonical(), expected, "keyed prior {keys:?}");
            let ordered =
                ClassPriorIdentityWire::Ordered(keys.iter().copied().map(u64::from).collect());
            let decoded: ClassPriorIdentityWire = from_cbor(&to_cbor(&ordered).unwrap()).unwrap();
            assert!(decoded.is_canonical(), "ordered masses {keys:?}");
        }
    }
}
