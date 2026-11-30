//! Tests for the oracle test.
#![allow(unused_imports)]

use super::*;
use crate::ci::types::{
    CiBatchRequest, CiQuery, CiWorkspace, ConfidenceMethod, SignificanceMethod,
};
use crate::test_util::centered_uniform as lcg_noise;
use antecedent_core::derive_stream;

#[test]
fn oracle_marks_dependence() {
    let oracle = OracleCi::new([(0usize, 1usize)]);
    let x = [1.0, 2.0, 3.0];
    let y = [1.0, 2.0, 3.0];
    let w = [3.0, 1.0, 2.0];
    let cols: [&[f64]; 3] = [&x, &y, &w];
    let queries = [
        // Listed pair, unconditional.
        CiQuery { x: 0, y: 1, z_start: 0, z_len: 0 },
        // Listed pair in the reversed orientation.
        CiQuery { x: 1, y: 0, z_start: 0, z_len: 0 },
        // Pair that is not listed.
        CiQuery { x: 0, y: 2, z_start: 0, z_len: 0 },
        // Listed pair conditioned on a third column: the oracle ignores the conditioning set.
        CiQuery { x: 0, y: 1, z_start: 0, z_len: 1 },
        // Unlisted pair conditioned on a third column.
        CiQuery { x: 0, y: 2, z_start: 1, z_len: 1 },
    ];
    let z_flat = [2usize, 1usize];
    let req = CiBatchRequest {
        columns: &cols,
        queries: &queries,
        z_flat: &z_flat,
        significance: SignificanceMethod::Analytic,
        confidence: ConfidenceMethod::default(),
    };
    let mut ws = CiWorkspace::default();
    let ctx = ExecutionContext::for_tests(1);
    let out = oracle.test_batch_adhoc(&req, &mut ws, &ctx).unwrap();
    let expected_p = [0.0, 0.0, 1.0, 0.0, 1.0];
    assert_eq!(out.results.len(), expected_p.len());
    for (i, (result, want)) in out.results.iter().zip(expected_p).enumerate() {
        assert!(
            (result.p_value - want).abs() < f64::EPSILON,
            "query {i}: p={} expected {want}",
            result.p_value
        );
    }
}
