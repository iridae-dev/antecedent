//! Identity sites of the shared canonical encoders and the small value types
//! (`assurance/identity/identity_sites.toml`, `core.canonical_encode.*`, `core.callback.*`,
//! `core.intervention.*`, `core.value.*`, `core.value_expr.*`), checked with the category
//! laws of [`crate::identity_site_laws`].
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use crate::callback::CallbackOutput;
use crate::canonical_encode::{encode_list, encode_set, encode_variable_set, encode_variables};
use crate::identity::CanonicalWriter;
use crate::identity_site_laws::{digest, injective, multiset_law, ordered_law, set_law};
use crate::ids::{DynamicRuleId, VariableId};
use crate::intervention::TemporalPolicy;
use crate::value::Value;
use crate::value_expr::PolicyReads;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn trio() -> [VariableId; 3] {
    [v(5), v(6), v(7)]
}

fn written(write: impl FnOnce(&mut CanonicalWriter)) -> [u8; 32] {
    let mut writer = CanonicalWriter::new("identity_site");
    write(&mut writer);
    writer.finish()
}

fn values() -> [Value; 3] {
    [Value::Int64(1), Value::Float64(0.5), Value::Label(Arc::from("a"))]
}

#[test]
fn site_encode_variables_is_ordered() {
    ordered_law(&trio(), |items| Some(written(|w| encode_variables(w, items))));
}

#[test]
fn site_encode_list_is_ordered() {
    ordered_law(&values(), |items| Some(written(|w| encode_list(w, items))));
}

#[test]
fn site_encode_variable_set_is_a_multiset() {
    multiset_law(&trio(), |items| Some(written(|w| encode_variable_set(w, items))));
}

#[test]
fn site_encode_set_is_a_multiset() {
    multiset_law(&values(), |items| Some(written(|w| encode_set(w, items))));
}

/// Two adjacent framed collections cannot trade elements: an element moved from the first to
/// the second changes the bytes.
#[test]
fn site_encode_set_framing() {
    let pairs: Vec<(Vec<u32>, Vec<u32>)> = vec![
        (vec![5, 6], vec![7]),
        (vec![5], vec![6, 7]),
        (vec![], vec![5, 6, 7]),
        (vec![5, 6, 7], vec![]),
        (vec![6, 5], vec![7]),
    ];
    injective(
        &pairs,
        |(left, right)| {
            let (mut left, mut right) = (left.clone(), right.clone());
            left.sort_unstable();
            right.sort_unstable();
            (left, right)
        },
        |(left, right)| {
            let ids = |raw: &[u32]| raw.iter().map(|&r| v(r)).collect::<Vec<_>>();
            Some(written(|w| {
                encode_variable_set(w, &ids(left));
                encode_variable_set(w, &ids(right));
            }))
        },
    );
}

/// Callback validation compares levels numerically, so both zero spellings share an identity.
#[test]
fn site_callback_output_levels() {
    set_law(&[0.0, 1.0, 2.5], |items| Some(digest(&CallbackOutput::levels(items.iter().copied()))));
    let zero = digest(&CallbackOutput::levels([0.0]));
    assert_eq!(digest(&CallbackOutput::levels([0.0, -0.0])), zero);
    assert_eq!(digest(&CallbackOutput::Levels([-0.0, 0.0, 0.0].into())), zero);
    assert_ne!(digest(&CallbackOutput::ReleasedLevels([-0.0].into())), zero);
}

/// A dynamic schedule's active offsets are a set (sorted and deduplicated by the
/// constructor, which `is_active_at`'s binary search relies on).
#[test]
fn site_temporal_policy_dynamic() {
    set_law(&[0, 2, 5], |items| {
        let policy = TemporalPolicy::dynamic(DynamicRuleId::from_raw(1), items.to_vec());
        Some(digest(&policy))
    });
    let rule = DynamicRuleId::from_raw(1);
    let direct = TemporalPolicy::Dynamic { rule, active_at: [5, 0, 2, 5].into() };
    let canonical = TemporalPolicy::dynamic(rule, [0, 2, 5]);
    assert!(direct.validate().is_err());
    assert_eq!(digest(&direct), digest(&canonical));
}

/// Values are bit-exact and variant-tagged: two values share bytes only when they are equal
/// (bitwise for reals, so `-0.0` / `0.0` and NaN payloads differ).
#[test]
fn site_value_encoding() {
    let family = [
        Value::Float64(0.0),
        Value::Float64(-0.0),
        Value::Float64(1.0),
        Value::Float64(f64::NAN),
        Value::Float64(f64::from_bits(f64::NAN.to_bits() ^ 1)),
        Value::Int64(0),
        Value::Int64(1),
        Value::Bool(false),
        Value::Bool(true),
        Value::Category(0),
        Value::Category(1),
        Value::Label(Arc::from("")),
        Value::Label(Arc::from("1")),
        Value::symbolic_intervention(),
    ];
    injective(&family, Clone::clone, |value| Some(digest(value)));
}

/// Declared reads are sets: `PolicyReads::new` sorts and deduplicates both lists.
#[test]
fn site_policy_reads() {
    set_law(&trio(), |items| Some(digest(&PolicyReads::new(items.iter().copied(), []))));
    set_law(&[(v(5), 1_u32), (v(5), 2), (v(6), 1)], |items| {
        Some(digest(&PolicyReads::new([], items.iter().copied())))
    });
    let direct = PolicyReads {
        current: [v(6), v(5), v(6)].into(),
        history: [(v(6), 1), (v(5), 2), (v(6), 1)].into(),
    };
    let canonical = PolicyReads::new([v(5), v(6)], [(v(5), 2), (v(6), 1)]);
    assert_eq!(digest(&direct), digest(&canonical));
}

/// The direct public fields are independently normalized at the identity boundary.
#[test]
fn site_policy_reads_direct_field_role_associations() {
    let choices = [(5_u32, 1_u32), (5, 2), (6, 1)];
    let mut cases = Vec::new();
    for mask in 0..8 {
        let history: Vec<_> = choices
            .iter()
            .enumerate()
            .filter_map(|(i, item)| ((mask & (1 << i)) != 0).then_some(*item))
            .collect();
        for current in [vec![], vec![5], vec![6], vec![5, 6]] {
            cases.push((current.clone(), history.clone()));
            let mut repeated = history.clone();
            if let Some(first) = repeated.first().copied() {
                repeated.push(first);
            }
            repeated.reverse();
            let mut reversed = current;
            reversed.reverse();
            cases.push((reversed, repeated));
        }
    }
    injective(
        &cases,
        |(current, history)| {
            let mut current = current.clone();
            current.sort_unstable();
            current.dedup();
            let mut history = history.clone();
            history.sort_unstable();
            history.dedup();
            (current, history)
        },
        |(current, history)| {
            Some(digest(&PolicyReads {
                current: current.iter().map(|&raw| v(raw)).collect::<Vec<_>>().into(),
                history: history.iter().map(|&(raw, lag)| (v(raw), lag)).collect::<Vec<_>>().into(),
            }))
        },
    );
}

#[test]
fn site_measurement_data_named_blocks_and_bits() {
    use crate::measurement_model::measurement_data_digest;
    let blocks = [
        ("a", 0_u64),
        ("a", 1.0_f64.to_bits()),
        ("b", 0),
        ("b", 1.0_f64.to_bits()),
        ("a", (-0.0_f64).to_bits()),
    ];
    let cases: Vec<_> = (0..blocks.len())
        .flat_map(|i| (0..blocks.len()).map(move |j| vec![blocks[i], blocks[j]]))
        .collect();
    injective(&cases, Clone::clone, |items| {
        let values: Vec<[f64; 1]> = items.iter().map(|(_, bits)| [f64::from_bits(*bits)]).collect();
        let parts: Vec<_> =
            items.iter().zip(&values).map(|((name, _), v)| (*name, v.as_slice())).collect();
        Some(measurement_data_digest(&parts))
    });
    let empty: &[(&str, &[f64])] = &[];
    assert_ne!(measurement_data_digest(empty), measurement_data_digest(&[("a", &[])]));
}

#[test]
fn site_mnar_source_rows_retain_id_arm_and_outcome_associations() {
    use crate::mnar_fixed_shift::{FixedShiftSource, SamplingPremise, SourceRow};
    let rows = [(0_u64, false, 1_i32), (1, false, 2), (2, true, 3), (3, true, 4)];
    let mut cases = crate::identity_collection_laws::permutations(&rows);
    let mut reassociated = rows;
    reassociated[0].2 = 2;
    reassociated[1].2 = 1;
    cases.extend(crate::identity_collection_laws::permutations(&reassociated));
    let build = |items: &[(u64, bool, i32)]| {
        FixedShiftSource::new(
            "population".into(),
            1,
            2,
            SamplingPremise::IndependentRandomizedArms,
            0.0,
            items
                .iter()
                .map(|&(subject_id, treated, value)| SourceRow {
                    subject_id,
                    treated,
                    outcome: Some(f64::from(value)),
                })
                .collect(),
        )
    };
    injective(&cases, Clone::clone, |items| {
        Some(build(items).expect("valid two-arm sample").source_digest())
    });
    let mut duplicate = rows;
    duplicate[1].0 = duplicate[0].0;
    assert!(build(&duplicate).is_err());
    let with_missing = |missing: bool| {
        let mut records: Vec<_> = rows
            .iter()
            .map(|&(subject_id, treated, value)| SourceRow {
                subject_id,
                treated,
                outcome: Some(f64::from(value)),
            })
            .collect();
        records.push(SourceRow {
            subject_id: 4,
            treated: false,
            outcome: if missing { None } else { Some(5.0) },
        });
        FixedShiftSource::new(
            "population".into(),
            1,
            2,
            SamplingPremise::IndependentRandomizedArms,
            0.0,
            records,
        )
        .unwrap()
        .source_digest()
    };
    assert_ne!(with_missing(true), with_missing(false));
}

#[test]
fn site_intervention_sequence_pairs_and_tags() {
    use crate::intervention::{Intervention, InterventionSequence, SequencedIntervention};
    let atoms = [(0_u32, 0_i32), (0, 1), (1, 0), (1, 1)];
    let cases: Vec<_> = (0..atoms.len())
        .flat_map(|i| (0..atoms.len()).map(move |j| vec![atoms[i], atoms[j]]))
        .collect();
    injective(&cases, Clone::clone, |pairs| {
        Some(digest(&Intervention::Sequence(InterventionSequence::new(
            pairs
                .iter()
                .map(|&(variable, at)| {
                    SequencedIntervention::new(
                        Intervention::set(v(variable), Value::Int64(1)),
                        TemporalPolicy::pulse(at),
                    )
                })
                .collect::<Vec<_>>(),
        ))))
    });
    let set = Intervention::set(v(0), Value::Int64(1));
    let shift = Intervention::Shift { variable: v(0), delta: Value::Int64(1) };
    assert_ne!(digest(&set), digest(&shift));
    let step = SequencedIntervention::new(set, TemporalPolicy::pulse(0));
    let once = Intervention::Sequence(InterventionSequence::new(vec![step.clone()]));
    let twice = Intervention::Sequence(InterventionSequence::new(vec![step.clone(), step]));
    assert_ne!(digest(&once), digest(&twice));
    assert!(once.validate().is_ok());
    assert!(twice.validate().is_ok());
}
