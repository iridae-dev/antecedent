//! Engineering tests of the surface `nested_markov_uncertainty.rs` covers. `nested_markov_uncertainty.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_core::ExecutionContext;
use antecedent_estimate::nested_markov_binary::{
    AdmgDeclaration, FitOptions, NestedMarkovInput, Regime, RegimeCounts,
};
use antecedent_estimate::nested_markov_uncertainty::nested_markov_fisher_internal;

fn input(n: f64) -> NestedMarkovInput {
    // Independent generating model: X1 and X2 are fair; P(M=0|X2)=.75/.25;
    // P(Y=0|M)=.8/.4. Sum/product the structural factors directly, not via pilot.
    let mut cells = Vec::new();
    for _x1 in 0..2 {
        for x2 in 0..2 {
            for m in 0..2 {
                for y in 0..2 {
                    let p_m0 = if x2 == 0 { 0.75 } else { 0.25 };
                    let p_y0 = if m == 0 { 0.8 } else { 0.4 };
                    let p_m = if m == 0 { p_m0 } else { 1. - p_m0 };
                    let p_y = if y == 0 { p_y0 } else { 1. - p_y0 };
                    cells.push((n * 0.25 * p_m * p_y).round());
                }
            }
        }
    }
    NestedMarkovInput {
        graph: AdmgDeclaration::selected(),
        regimes: vec![RegimeCounts { regime: Regime::Observational, levels: vec![2; 4], cells }],
    }
}

#[test]
fn nested_fisher_refuses_pseudocounts_sparse_cells_invalid_scope_and_cancellation() {
    let ctx = ExecutionContext::for_tests(19);
    let mut fractional = input(16_000.);
    fractional.regimes[0].cells[0] += 0.5;
    let err =
        nested_markov_fisher_internal(&fractional, &FitOptions::default(), 0.95, &ctx).unwrap_err();
    assert!(
        err.to_string()
            .contains(antecedent_core::reason_details::nested_markov::FISHER_SAMPLING_DESIGN)
    );
    let mut sparse = input(16_000.);
    sparse.regimes[0].cells[0] = 0.;
    let sparse_err =
        nested_markov_fisher_internal(&sparse, &FitOptions::default(), 0.95, &ctx).unwrap_err();
    assert!(
        sparse_err
            .to_string()
            .contains(antecedent_core::reason_details::nested_markov::FISHER_SAMPLING_DESIGN),
        "{sparse_err}"
    );
    for level in [0., 1., 0.80, 0.99, f64::NAN] {
        assert!(
            nested_markov_fisher_internal(&input(16_000.), &FitOptions::default(), level, &ctx)
                .unwrap_err()
                .to_string()
                .contains("invalid_level")
        );
    }
    let mut graph = input(16_000.);
    graph.graph.bidirected.clear();
    assert!(
        nested_markov_fisher_internal(&graph, &FitOptions::default(), 0.95, &ctx)
            .unwrap_err()
            .to_string()
            .contains("outside_binary_scope")
    );
    ctx.cancellation.cancel();
    assert!(
        nested_markov_fisher_internal(&input(16_000.), &FitOptions::default(), 0.95, &ctx)
            .unwrap_err()
            .to_string()
            .contains("cancelled")
    );
}
