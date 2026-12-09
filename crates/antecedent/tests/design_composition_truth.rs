//! Design ranking over a retained joint prior and over a design engine's own posteriors,
//! against hand values written beside each fixture.
//!
//! * A study signal that sees one coordinate of a four-row joint prior keeps the row index, so
//!   the terminal utilities of the unseen coordinate are replayed on every posterior row.
//!   Rows `(1/4, -8), (1/4, 0), (3/4, 4), (3/4, 0)` of (response, benefit) give act utilities
//!   `-2, 0, 3, 0`, so the prior value is `1/4`; one binomial draw with success probability
//!   equal to the response leaves `7/16` after a success and `0` after a failure, so
//!   `EVSI = 7/16 - 1/4 = 3/16`, and perfect information is worth `3/4 - 1/4 = 1/2`.
//! * A constrained decision over rows `-1, 1/2, 2` with masses `3/10, 1/2, 1/5` keeps its safety
//!   constraint on every posterior; a Gaussian-mean signal over those rows is valued against a
//!   trapezoid quadrature of the predictive density times the best feasible posterior value.
//! * A design engine that supplies posterior rows is valued by enumeration (branch masses
//!   `4/5` and `1/5` give `0 - 9/40 = -9/40`, because the engine's second branch makes `act`
//!   infeasible) and, for simulated draws, by averaging the best feasible value of each posterior.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::analysis::design_ranking::{DesignRankingError, evaluate};
use antecedent_core::ExecutionContext;
use antecedent_design::evsi::IntegrationMethod;
use antecedent_design::signal::{SignalTrustLabel, SignalUpdateMode};
use common::design_composition::{
    MASSES, N, NOISE, STATES, best_value, candidate, constrained_fixture, engine_provider,
    finite_signal_evsi, finite_signal_provider, gaussian_provider, product_fixture,
    quadrature_evsi, request,
};
use serde_json::json;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!((actual - expected).abs() <= tolerance, "{what}: {actual} vs {expected}");
}

#[test]
fn a_signal_on_one_coordinate_replays_the_joint_utility_on_every_posterior_row() {
    antecedent::evidence_unit!("capability", "planning.aligned_posterior_decisions");
    let fixture = product_fixture();
    let wire =
        request(&fixture, vec![candidate(&fixture, "study", 1, json!({"kind": "binomial"}))], 8);
    let evaluated = evaluate(wire, &ctx()).unwrap();
    let report = evaluated.report();
    close(report.prior_expected_utility, 0.25, 1e-12, "prior expected utility");
    let row = &report.candidates[0];
    close(row.evsi, 3.0 / 16.0, 1e-12, "EVSI");
    close(row.evpi, 0.5, 1e-12, "EVPI");
    assert_eq!(row.integration.method, IntegrationMethod::Exact);
    assert_eq!(row.provider_trust, SignalTrustLabel::NativeSupported);
    // A signal that does not name the retained prior refuses.
    let mut foreign = candidate(&fixture, "study", 1, json!({"kind": "binomial"}));
    foreign["signal"]["prior_id"] = json!("another-prior");
    let refused = evaluate(request(&fixture, vec![foreign], 8), &ctx()).expect_err("refused");
    assert!(matches!(&refused, DesignRankingError::SignalBeliefMismatch(_)), "{refused:?}");
    let refusal = refused.refusal().expect("a typed refusal");
    assert_eq!(refusal.code, "invalid_argument");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::design_ranking::SIGNAL_BELIEF_MISMATCH
    );
}

#[test]
fn a_finite_signal_over_weighted_rows_keeps_the_terminal_constraint_on_each_posterior() {
    antecedent::evidence_unit!("capability", "planning.aligned_posterior_decisions");
    let fixture = constrained_fixture();
    let evaluate_with = |chance: [f64; 3]| {
        let wire = request(
            &fixture,
            vec![candidate(&fixture, "finite", N, finite_signal_provider(chance))],
            8,
        );
        evaluate(wire, &ctx()).unwrap()
    };
    // Rows -1, 1/2, 2 with masses 3/10, 1/2, 1/5: `act` pays 0, -3/4, 3, so it is worth
    // 1/2 * -3/4 + 1/5 * 3 = 9/40 now and is feasible because 4/5 of the belief is safe.

    // P(y = 1 | row) = 1/2, 1/10, 1/2. After y = 1 (mass 3/10) the joint masses are
    // 3/20, 1/20, 1/10, so the posterior is 1/2, 1/6, 1/3: 2/3 of it is safe, `act` is
    // feasible and worth -1/8 + 1 = 7/8. After y = 0 (mass 7/10) the posterior is
    // 3/14, 9/14, 1/7, where `act` is worth -27/56 + 3/7 < 0, so `hold` wins with 0. Then
    // EVSI = 3/10 * 7/8 - 9/40 = 3/80.
    let evaluated = evaluate_with([0.5, 0.1, 0.5]);
    let row = &evaluated.report().candidates[0];
    close(evaluated.report().prior_expected_utility, 0.225, 1e-12, "prior expected utility");
    close(row.evsi, 3.0 / 80.0, 1e-12, "feasible finite-signal EVSI");
    close(row.evsi, finite_signal_evsi([0.5, 0.1, 0.5], true), 1e-12, "enumerated EVSI");
    assert_eq!(row.integration.method, IntegrationMethod::Exact);
    assert_eq!(row.update_mode, SignalUpdateMode::NativeUpdate);
    assert_eq!(row.provider_trust, SignalTrustLabel::ExternallyAttested);

    // P(y = 1 | row) = 2/5, 1/10, 4/5. After y = 1 (mass 33/100) the joint masses are
    // 12/100, 5/100, 16/100, so only 17/33 of the posterior is safe: below 65%, `act` is
    // infeasible and `hold` is worth 0, although `act` alone would be worth 59/44 there.
    // After y = 0 (mass 67/100) `act` is worth -87/268 < 0, so `hold` again. The constrained
    // gain is the signed value 0 - 9/40 = -9/40; ignoring the constraint it would be
    // 0.4425 - 0.225 = 87/400.
    let evaluated = evaluate_with([0.4, 0.1, 0.8]);
    let row = &evaluated.report().candidates[0];
    close(row.evsi, -0.225, 1e-12, "infeasible finite-signal EVSI");
    close(row.evsi, finite_signal_evsi([0.4, 0.1, 0.8], true), 1e-12, "enumerated EVSI");
    close(finite_signal_evsi([0.4, 0.1, 0.8], false), 0.2175, 1e-12, "unconstrained EVSI");
    assert_eq!(row.integration.method, IntegrationMethod::Exact);
    // A signal that does not name the retained prior refuses.
    let mut foreign = candidate(&fixture, "finite", N, finite_signal_provider([0.4, 0.1, 0.8]));
    foreign["signal"]["prior_id"] = json!("another-prior");
    let refused = evaluate(request(&fixture, vec![foreign], 8), &ctx()).expect_err("refused");
    assert!(matches!(&refused, DesignRankingError::SignalBeliefMismatch(_)), "{refused:?}");
    let refusal = refused.refusal().expect("a typed refusal");
    assert_eq!(refusal.code, "invalid_argument");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::design_ranking::SIGNAL_BELIEF_MISMATCH
    );
}

#[test]
fn a_continuous_signal_keeps_the_terminal_constraint_on_every_posterior() {
    antecedent::evidence_unit!("capability", "planning.design_constrained_continuous_signal");
    let fixture = constrained_fixture();
    let wire = request(&fixture, vec![candidate(&fixture, "gauss", N, gaussian_provider())], 2_000);
    let evaluated = evaluate(wire, &ctx()).unwrap();
    let row = &evaluated.report().candidates[0];
    let oracle = quadrature_evsi(true);
    // The constraint changes the value: without it the same utilities are worth more.
    assert!((oracle - quadrature_evsi(false)).abs() > 0.01);
    assert_eq!(row.integration.method, IntegrationMethod::MonteCarlo);
    assert_eq!(row.integration.replicates, 8_000);
    close(row.evsi, oracle, 4.5 * row.integration.stderr, "constrained EVSI against quadrature");
    assert_eq!(row.provider_trust, SignalTrustLabel::NativeSupported);
    // The prior belief keeps 4/5 of its mass on safe rows, so `act` is worth 9/40 now.
    close(evaluated.report().prior_expected_utility, 0.225, 1e-12, "prior expected utility");
}

#[test]
fn engine_posteriors_enumerated_over_the_prior_rows_are_valued_exactly() {
    antecedent::evidence_unit!("capability", "planning.design_external_posterior_rows");
    // Equally weighted two-state guessing decision: the engine's two outcomes leave posteriors
    // 3/4 and 1/4, so EVSI = 1/4 and EVPI = 1/2.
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
                "state_quantity": serde_json::to_value(
                    antecedent_io::quantity_wire::ScientificQuantityWire::from(
                        &common::design_composition::quantity("state", "points"))).unwrap(),
                "observation_quantity": serde_json::to_value(
                    antecedent_io::quantity_wire::ScientificQuantityWire::from(
                        &common::design_composition::quantity("signal", "points"))).unwrap(),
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
    close(row.evsi, 0.25, 1e-12, "engine EVSI");
    close(row.evpi, 0.5, 1e-12, "engine EVPI");
    assert_eq!(row.integration.method, IntegrationMethod::Exact);
    assert_eq!(row.provider_trust, SignalTrustLabel::ExternallyAttested);
    assert_eq!(row.update_mode, SignalUpdateMode::ExternalPosterior);

    // The same engine form under the retained constrained decision: the low branch (mass 4/5,
    // posterior 3/8, 5/8, 0) leaves `act` worth -15/32 and `hold` wins with 0; the high branch
    // (mass 1/5, posterior 0, 0, 1) holds 0 of its belief on safe rows, so `act` is infeasible
    // and `hold` is worth 0. Against the prior value 9/40 the study is worth -9/40.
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
    let row = evaluate(wire, &ctx()).unwrap().report().candidates[0].clone();
    close(row.evsi, -0.225, 1e-12, "constrained engine EVSI");
    assert_eq!(row.integration.method, IntegrationMethod::Exact);
    assert_eq!(row.update_mode, SignalUpdateMode::ExternalPosterior);
}

/// Simulated engine posteriors: row draws and signals from a fixed generator, Bayes posteriors.
fn engine_posteriors(replicates: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut uniform = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let sd = (NOISE / N as f64).sqrt();
    let mut signals = Vec::with_capacity(replicates);
    let mut posteriors = Vec::with_capacity(replicates);
    for _ in 0..replicates {
        let pick = uniform();
        let row = if pick < MASSES[0] {
            0
        } else if pick < MASSES[0] + MASSES[1] {
            1
        } else {
            2
        };
        let (u1, u2) = (uniform(), uniform());
        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        let y = STATES[row] + sd * z;
        let joint: Vec<f64> = (0..3)
            .map(|k| MASSES[k] * (-0.5 * (y - STATES[k]).powi(2) * N as f64 / NOISE).exp())
            .collect();
        let total: f64 = joint.iter().sum();
        signals.push(y);
        posteriors.push(joint.iter().map(|w| w / total).collect());
    }
    (signals, posteriors)
}

#[test]
fn simulated_engine_posteriors_are_averaged_over_their_best_feasible_values() {
    antecedent::evidence_unit!("capability", "planning.design_external_posterior_rows");
    let replicates = 3_000;
    let (signals, posteriors) = engine_posteriors(replicates);
    let fixture = constrained_fixture();
    let law = json!({
        "mode": "posterior_rows",
        "states": STATES,
        "weights": MASSES,
        "statistics": signals,
        "posterior": posteriors,
    });
    let wire = request(
        &fixture,
        vec![candidate(&fixture, "engine", N, engine_provider("simulated", law))],
        8,
    );
    let evaluated = evaluate(wire, &ctx()).unwrap();
    let row = &evaluated.report().candidates[0];
    let values: Vec<f64> = posteriors.iter().map(|q| best_value(&[q[0], q[1], q[2]])).collect();
    let mean = values.iter().sum::<f64>() / replicates as f64;
    close(row.evsi, mean - best_value(&MASSES), 1e-9, "average of the best feasible values");
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (replicates - 1) as f64;
    assert_eq!(row.integration.method, IntegrationMethod::MonteCarlo);
    assert_eq!(row.integration.replicates, replicates as u64);
    close(row.integration.stderr, (variance / replicates as f64).sqrt(), 1e-9, "stderr");
    // The engine's simulation agrees with the quadrature of the same constrained value.
    close(row.evsi, quadrature_evsi(true), 6.0 * row.integration.stderr, "quadrature");
    assert_eq!(row.provider_trust, SignalTrustLabel::ExternallyAttested);
}
