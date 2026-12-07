//! Exact fixtures for the design-ranking routes over a retained joint prior and over a design
//! engine's posterior rows.
//!
//! Each test calls the public ranking producer and scores the decision value the record names
//! against a value derived beside the fixture: the enumerated four-row joint prior, the
//! trapezoid quadrature of the constrained Gaussian-mean signal, and the enumerated engine
//! posteriors. The constrained Gaussian-mean value is a Monte Carlo estimate, so its reported
//! standard error is scored as a 0.95 normal interval for coverage of the quadrature.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::design_ranking::evaluate;
use antecedent_core::ExecutionContext;
use antecedent_io::quantity_wire::ScientificQuantityWire;
use common::design_composition_assay::{
    MASSES, N, STATES, candidate, constrained_fixture, engine_provider, gaussian_provider,
    product_fixture, quadrature_evsi, quantity, request,
};
use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, Z95, grid_seed, map_replicates, n_sim,
};
use serde_json::json;

const LEVEL: f64 = 0.95;
const INTERVAL: &str = "monte_carlo_wald_normal";

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
fn score(
    test: &'static str,
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    compute: impl Fn() -> Vec<f64>,
    truth: &[(f64, f64)],
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, LEVEL)
        .labelled(label)
        .measures("capability", unit)
        .for_product(product);
    let construction = Construction {
        query: query.into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let returned = compute();
    let matched = returned.len() == truth.len()
        && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
    assert!(matched, "{label}: {returned:?} vs {truth:?}");
    tally.bind_validation(&construction, scope, "not_applicable");
    tally.record_exact_fixture(&returned, matched);
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
}

#[doc = "antecedent-measurement-group 2796 once"]
#[doc = "antecedent-measurement-assay capability:planning.aligned_posterior_decisions aligned_posterior_decisions.1 cov.aligned_posterior_decisions.not_applicable.frequentist.none.l95.signal_on_one_coordinate_keeps_the_joint_row_utilities.v2_validation_not_applicable.decision_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn signal_on_one_coordinate_keeps_the_joint_row_utilities() {
    // Rows (response, benefit) = (1/4, -8), (1/4, 0), (3/4, 4), (3/4, 0), equally weighted;
    // act = response * benefit pays -2, 0, 3, 0, hold pays 0. The prior value is 1/4, one
    // binomial draw leaves 7/16 after a success and 0 after a failure, perfect information 3/4.
    let truth = [(0.25, 1e-12), (3.0 / 16.0, 1e-12), (0.5, 1e-12)];
    score(
        "signal_on_one_coordinate_keeps_the_joint_row_utilities",
        "decision_value",
        "planning.aligned_posterior_decisions",
        "aligned_posterior_decisions.1",
        "four_row_response_and_benefit_prior",
        "AlignedPosteriorDecisions",
        4,
        || {
            let fixture = product_fixture();
            let wire = request(
                &fixture,
                vec![candidate(&fixture, "study", 1, json!({"kind": "binomial"}))],
                8,
            );
            let evaluated = evaluate(wire, &ctx()).unwrap();
            let report = evaluated.report();
            let row = &report.candidates[0];
            vec![report.prior_expected_utility, row.evsi, row.evpi]
        },
        &truth,
    );
}

/// One replicate: the constrained value of the Gaussian-mean signal as a Monte Carlo estimate
/// under its own seed, as the normal interval its reported standard error states.
fn gaussian_signal_interval(seed: u64) -> Option<(f64, f64)> {
    let fixture = constrained_fixture();
    let mut wire =
        request(&fixture, vec![candidate(&fixture, "gauss", N, gaussian_provider())], 2_000);
    wire.rng_seed = seed;
    let evaluated = evaluate(wire, &ctx()).ok()?;
    let row = &evaluated.report().candidates[0];
    let half = Z95 * row.integration.stderr;
    Some((row.evsi - half, row.evsi + half))
}

#[doc = "antecedent-measurement-group 2797 once"]
#[doc = "antecedent-measurement-assay capability:planning.design_constrained_continuous_signal design_constrained_continuous_signal.1 cov.design_constrained_continuous_signal.not_applicable.frequentist.monte_carlo_wald_normal.l95.gaussian_signal_value_interval_covers_the_quadrature_of_the_constrained_posterior.v2_validation_not_applicable.constrained_evsi"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn gaussian_signal_value_interval_covers_the_quadrature_of_the_constrained_posterior() {
    // The truth is the trapezoid quadrature of the predictive density times the best feasible
    // posterior value, written beside the fixture and independent of the library path. The
    // scored interval is the published value plus or minus its own reported standard error,
    // scored for coverage of that truth over independent seeds.
    let unit = "planning.design_constrained_continuous_signal";
    let truth = quadrature_evsi(true);
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "gaussian_signal_value_interval_covers_the_quadrature_of_the_constrained_posterior",
            dgp: "three_row_prior_with_a_chance_constraint",
            interval: INTERVAL,
        },
        LEVEL,
    )
    .labelled("constrained_evsi")
    .measures("capability", unit)
    .for_product("design_constrained_continuous_signal.1");
    let construction = Construction {
        query: "DesignConstrainedContinuousSignal".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: INTERVAL.into(),
        se_kind: "monte_carlo".into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: 3,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for run in map_replicates(n_sim(), |rep| gaussian_signal_interval(grid_seed(97_000 + rep))) {
        let Some(interval) = run else {
            tally.skip();
            continue;
        };
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record(Some(interval), truth);
    }
    tally.assert();
}

#[doc = "antecedent-measurement-group 2798 once"]
#[doc = "antecedent-measurement-assay capability:planning.design_external_posterior_rows design_external_posterior_rows.1 cov.design_external_posterior_rows.not_applicable.frequentist.none.l95.engine_posterior_rows_are_valued_by_enumeration.v2_validation_not_applicable.decision_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn engine_posterior_rows_are_valued_by_enumeration() {
    // The equally weighted two-state guess with posteriors 3/4 and 1/4 is worth EVSI 1/4 and
    // EVPI 1/2; the engine branches (4/5: 3/8, 5/8, 0) and (1/5: 0, 0, 1) of the constrained
    // decision are worth 0 - 9/40 = -9/40.
    let truth = [(0.25, 1e-12), (0.5, 1e-12), (-0.225, 1e-12)];
    score(
        "engine_posterior_rows_are_valued_by_enumeration",
        "decision_value",
        "planning.design_external_posterior_rows",
        "design_external_posterior_rows.1",
        "enumerated_engine_posteriors",
        "DesignExternalPosteriorRows",
        3,
        || {
            let state =
                serde_json::to_value(ScientificQuantityWire::from(&quantity("state", "points")))
                    .unwrap();
            let signal =
                serde_json::to_value(ScientificQuantityWire::from(&quantity("signal", "points")))
                    .unwrap();
            let guess = serde_json::from_value(json!({
                "decision": {
                    "contract_identity": "contract-1",
                    "utility_unit": "utility",
                    "action_ids": ["guess0", "guess1"],
                    "intercepts": [1.0, 0.0],
                    "slopes": [-1.0, 1.0],
                    "prior": {"kind": "draws", "states": [0.0, 1.0]},
                },
                "candidates": [{
                    "semantic_id": "engine",
                    "sample_size": 1,
                    "cost": {"amount": 0.0, "unit": "utility"},
                    "signal": {
                        "prior_id": "prior-1",
                        "state_quantity": state,
                        "observation_quantity": signal,
                        "rng_seed": 7,
                        "evidence_lineage": ["snapshot:a"],
                        "conditional_independence": "iid_given_state",
                    },
                    "provider": engine_provider("rows", json!({
                        "mode": "posterior_rows",
                        "states": [0.0, 1.0],
                        "weights": [0.5, 0.5],
                        "statistics": [0.0, 1.0],
                        "branch_masses": [0.5, 0.5],
                        "posterior": [[0.75, 0.25], [0.25, 0.75]],
                    })),
                }],
                "prior_observation_ids": ["obs-prior"],
                "source_digests": ["digest-a"],
                "rng_seed": 5,
            }))
            .unwrap();
            let evaluated = evaluate(guess, &ctx()).unwrap();
            let row = &evaluated.report().candidates[0];
            let (guess_evsi, guess_evpi) = (row.evsi, row.evpi);
            let fixture = constrained_fixture();
            let law = json!({
                "mode": "posterior_rows",
                "states": STATES,
                "weights": MASSES,
                "statistics": [0.0, 1.0],
                "branch_masses": [0.8, 0.2],
                "posterior": [[0.375, 0.625, 0.0], [0.0, 0.0, 1.0]],
            });
            let wire = request(
                &fixture,
                vec![candidate(&fixture, "engine", N, engine_provider("constrained", law))],
                8,
            );
            let constrained = evaluate(wire, &ctx()).unwrap();
            vec![guess_evsi, guess_evpi, constrained.report().candidates[0].evsi]
        },
        &truth,
    );
}
