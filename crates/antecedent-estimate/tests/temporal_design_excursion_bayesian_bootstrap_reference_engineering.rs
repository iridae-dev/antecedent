//! Engineering tests of the surface `temporal_design_excursion_bayesian_bootstrap_reference.rs` covers. `temporal_design_excursion_bayesian_bootstrap_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_estimate::temporal_design::{ClusterScores, bayesian_bootstrap};

#[test]
fn draws_are_reproducible_and_depend_on_the_seed() {
    let scores =
        ClusterScores { coordinates: 1, sums: vec![3.0, 1.0, 2.0], counts: vec![4.0, 2.0, 3.0] };
    let a = bayesian_bootstrap(&scores, 64, &ExecutionContext::for_tests(5)).unwrap();
    let b = bayesian_bootstrap(&scores, 64, &ExecutionContext::for_tests(5)).unwrap();
    let c = bayesian_bootstrap(&scores, 64, &ExecutionContext::for_tests(6)).unwrap();
    assert_eq!(a, b);
    assert_ne!(a.draws, c.draws);
    // One draw, one cluster and no coordinates are refused, not summarised.
    let one_draw = bayesian_bootstrap(&scores, 1, &ExecutionContext::for_tests(5))
        .expect_err("one draw is refused")
        .to_string();
    assert!(
        one_draw.contains("a posterior needs two draws, two clusters and a coordinate"),
        "{one_draw}"
    );
    let single = ClusterScores { coordinates: 1, sums: vec![1.0], counts: vec![1.0] };
    let one_cluster = bayesian_bootstrap(&single, 64, &ExecutionContext::for_tests(5))
        .expect_err("one cluster is refused")
        .to_string();
    assert!(
        one_cluster.contains("a posterior needs two draws, two clusters and a coordinate"),
        "{one_cluster}"
    );
}
