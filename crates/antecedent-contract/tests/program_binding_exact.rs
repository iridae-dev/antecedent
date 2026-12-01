//! Program binding: coordinates and regimes derived by hand from a declared dose grid.
//!
//! A program with the grid {1e-5, 1e-4, 0.125, 2.5, 100000, 1234567, 1e7} mg requests one
//! coordinate per dose. Each regime is `do(schema:dose=<g>)` where `<g>` is the six-significant-
//! digit `%g` rendering, derived here by hand: 1e-05, 0.0001, 0.125, 2.5, 100000, 1.23457e+06,
//! 1e+07. A grid entry differing from another only below the sixth digit still names the same
//! regime label but is a different point: its exact bits differ, so a claim for one is refused
//! against the other with `dose_grid_changed`, and the durable identities differ.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{
    ExternalProgramClaim, ProgramBinding, QuantityRole,
    check_external_against_program, dose_label,
};

fn program(grid: Vec<f64>) -> ProgramBinding {
    ProgramBinding {
        graph_id: "graph:g1".into(),
        contract_id: "contract:c1".into(),
        treatment_id: "schema:dose".into(),
        outcome_id: "schema:y".into(),
        population_id: "target".into(),
        intervention_kind: "do".into(),
        horizon: 0,
        dose_grid: grid,
        dose_units: "mg".into(),
        outcome_units: "mmHg".into(),
        functional_id: "mean".into(),
        transform_id: "identity".into(),
    }
}

#[test]
fn the_requested_coordinates_are_the_hand_derived_g_format_regimes_in_grid_order() {
    let grid = vec![1e-5, 1e-4, 0.125, 2.5, 100_000.0, 1_234_567.0, 1e7];
    let p = program(grid);
    let want = [
        "do(schema:dose=1e-05)",
        "do(schema:dose=0.0001)",
        "do(schema:dose=0.125)",
        "do(schema:dose=2.5)",
        "do(schema:dose=100000)",
        "do(schema:dose=1.23457e+06)",
        "do(schema:dose=1e+07)",
    ];
    let quantities = p.expected_quantities();
    assert_eq!(quantities.len(), want.len());
    for (q, regime) in quantities.iter().zip(want) {
        assert_eq!(q.regime_id, regime);
        assert_eq!(q.variable_id, "schema:y");
        assert_eq!(q.role, QuantityRole::Outcome);
        assert_eq!(q.units, "mmHg");
        assert_eq!(q.population_id, "target");
        assert_eq!(q.horizon, 0);
        assert_eq!(q.functional_id, "mean");
        assert_eq!(q.transform_id, "identity");
    }
    // The faithful claim passes with exactly seven coordinates.
    let claim = ExternalProgramClaim::declared_by(&p);
    assert_eq!(check_external_against_program(&p, &claim).unwrap().coordinates, 7);
    assert_eq!(dose_label(-0.75), "-0.75");
    assert_eq!(dose_label(0.0), "0");
}

