//! Retained unit-checkpoint state refuses hostile bytes with the typed refusal its contract names.
//!
//! Each test edits one thing about a retained checkpoint and asserts the registered detail the
//! decoder states, then feeds the unedited control and asserts it is accepted. Expected details
//! come from the contract's rules, not from an earlier output.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::execution::{
    CheckpointBinding, DETAIL_BINDING_MISMATCH, DETAIL_CONFLICTING_DELIVERY, DETAIL_MALFORMED,
    UNIT_CHECKPOINT_TAG, UnitCheckpoint,
};
use antecedent_core::{CanonicalWriter, ExecutionContext};
use antecedent_learn::nested_markov_bayesian::{
    BayesianRefusal, ChainDraws, OUTPUTS, Options, assemble,
};

fn binding(total: u64) -> CheckpointBinding {
    CheckpointBinding::new("adversarial", &[1; 32], &[2; 32], &[3; 32], "per-unit", total)
}

fn held() -> UnitCheckpoint {
    let mut checkpoint = UnitCheckpoint::new(binding(4));
    checkpoint.record(0, vec![7; 3]).unwrap();
    checkpoint.record(2, vec![9; 3]).unwrap();
    checkpoint
}

#[test]
fn s9_unit_checkpoint_refuses_state_that_is_not_the_retained_state() {
    let (bytes, identity) = held().encode();
    assert!(UnitCheckpoint::decode(&bytes, &identity, binding(4), 64).is_ok());
    let mut edited = bytes.clone();
    *edited.last_mut().unwrap() ^= 1;
    assert_eq!(
        UnitCheckpoint::decode(&edited, &identity, binding(4), 64).unwrap_err().detail,
        DETAIL_BINDING_MISMATCH
    );
    assert_eq!(
        UnitCheckpoint::decode(&bytes, &identity, binding(5), 64).unwrap_err().detail,
        DETAIL_BINDING_MISMATCH
    );
}

#[test]
fn s9_unit_checkpoint_refuses_truncated_and_oversized_state() {
    let (bytes, _) = held().encode();
    for (length, detail) in [
        (0, DETAIL_BINDING_MISMATCH),
        (8, DETAIL_BINDING_MISMATCH),
        (47, DETAIL_MALFORMED),
        (bytes.len() - 1, DETAIL_MALFORMED),
    ] {
        let cut = &bytes[..length];
        let identity = CanonicalWriter::digest_bytes_hex(UNIT_CHECKPOINT_TAG, cut);
        assert_eq!(
            UnitCheckpoint::decode(cut, &identity, binding(4), 64).unwrap_err().detail,
            detail
        );
    }
    let (bytes, identity) = held().encode();
    assert_eq!(
        UnitCheckpoint::decode(&bytes, &identity, binding(4), 2).unwrap_err().detail,
        DETAIL_MALFORMED
    );
}

#[test]
fn s9_unit_checkpoint_refuses_two_payloads_for_one_unit() {
    let mut checkpoint = held();
    assert!(checkpoint.record(0, vec![7; 3]).is_ok());
    assert_eq!(checkpoint.record(0, vec![8; 3]).unwrap_err().detail, DETAIL_CONFLICTING_DELIVERY);
    assert_eq!(checkpoint.record(4, vec![1]).unwrap_err().detail, DETAIL_MALFORMED);
}

#[test]
fn s9_posterior_assembly_refuses_proposal_counts_that_overflow_or_exceed_the_limit() {
    let options = Options::default();
    let ctx = ExecutionContext::production(1, 1);
    for proposals in [usize::MAX, options.max_proposals + 1] {
        let chains = (0..options.chains)
            .map(|_| ChainDraws { rows: vec![[0.5; OUTPUTS]; options.draws], proposals })
            .collect();
        assert_eq!(
            assemble(chains, &options, &ctx).unwrap_err(),
            BayesianRefusal::Budget("proposal limit")
        );
    }
}
