//! Sealed replay of the design-ranking routes over a retained constrained joint prior and over
//! a design engine's posterior rows, against hand values written beside each fixture.
//!
//! * A Gaussian-mean signal valued under the retained safety constraint is sealed with its seed
//!   and replicate count; the consumer re-simulates the same replicates and reproduces the
//!   sealed value and standard error, and refuses an artifact whose value, standard error or
//!   replicate count was altered. The value itself is the trapezoid quadrature of the
//!   predictive density times the best feasible posterior value.
//! * An engine that enumerates two outcomes (branch masses `4/5` and `1/5`) is worth
//!   `0 - 9/40 = -9/40` under the constraint, because its second branch makes `act` infeasible;
//!   the consumer recomputes that sum from the retained posteriors and refuses retained rows
//!   or posteriors that were altered.
//! * An engine that simulates posteriors is replayed as the mean and standard error of the best
//!   feasible value of each retained posterior, which the test writes out directly.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::analysis::design_ranking::{
    ConsumeExpectation, DesignRankingArtifactError, DesignRankingArtifactWire, ReplayKind,
    SignalTrustLabel, SignalUpdateMode, consume_wire, evaluate,
};
use antecedent_core::ExecutionContext;
use antecedent_design::design_ranking_artifact::LawWire;
use common::design_composition::{
    MASSES, N, NOISE, STATES, best_value, candidate, constrained_fixture, engine_provider,
    gaussian_provider, quadrature_evsi, request,
};
use serde_json::json;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!((actual - expected).abs() <= tolerance, "{what}: {actual} vs {expected}");
}

/// An artifact altered after sealing and sealed again, as a hostile producer would deliver it.
fn altered(
    wire: &DesignRankingArtifactWire,
    edit: impl FnOnce(&mut DesignRankingArtifactWire),
) -> DesignRankingArtifactWire {
    let mut copy = wire.clone();
    edit(&mut copy);
    copy.reseal().expect("the altered artifact reseals");
    copy
}

fn refused(wire: &DesignRankingArtifactWire, what: &str) {
    let error = consume_wire(wire, &ConsumeExpectation::default())
        .err()
        .unwrap_or_else(|| panic!("{what} must be refused"));
    assert!(
        matches!(
            error,
            DesignRankingArtifactError::ReplayMismatch { .. }
                | DesignRankingArtifactError::SignalInconsistent { .. }
        ),
        "{what}: refused for another reason: {error:?}"
    );
}

#[test]
fn a_constrained_continuous_value_is_re_simulated_from_its_seed_and_replicate_count() {
    antecedent::evidence_unit!("capability", "planning.design_constrained_continuous_signal");
    let fixture = constrained_fixture();
    let wire = request(&fixture, vec![candidate(&fixture, "gauss", N, gaussian_provider())], 2_000);
    let evaluated = evaluate(wire, &ctx()).unwrap();
    let sealed = evaluated.artifact();
    let stored = &sealed.candidates[0];
    let oracle = quadrature_evsi(true);
    assert_eq!(stored.replicates, 8_000);
    close(stored.evsi, oracle, 4.5 * stored.stderr, "sealed value against the quadrature");

    let consumed = consume_wire(sealed, &ConsumeExpectation::default()).unwrap();
    assert_eq!(consumed.candidates[0].replay, ReplayKind::MonteCarloRecomputed);
    assert!(consumed.candidates[0].natively_replayed());
    assert_eq!(consumed.candidates[0].trust, SignalTrustLabel::NativeSupported);
    // The sealed value is the one the ranking reported.
    close(evaluated.report().candidates[0].evsi, stored.evsi, 0.0, "reported and sealed value");
    close(evaluated.report().candidates[0].integration.stderr, stored.stderr, 0.0, "stderr");

    refused(&altered(sealed, |w| w.candidates[0].evsi += 0.01), "an altered value");
    refused(&altered(sealed, |w| w.candidates[0].stderr *= 2.0), "an altered standard error");
    refused(&altered(sealed, |w| w.candidates[0].replicates += 1), "an altered replicate count");
    refused(&altered(sealed, |w| w.rng_seed ^= 1), "an altered seed");

    // A replicate count too large to replay within the consumer's bounds is bound but not
    // re-simulated, and is never reported as recomputed.
    // The producer states that count and seals the ranking identity over it, so the artifact is
    // internally consistent and only the replay bound decides what the consumer does.
    let mut huge = sealed.clone();
    huge.candidates[0].replicates = 1 << 40;
    huge.reseal_ranking().expect("the ranking identity reseals over the stated count");
    let consumed = consume_wire(&huge, &ConsumeExpectation::default()).unwrap();
    assert_eq!(consumed.candidates[0].replay, ReplayKind::MonteCarloNotReplayed);
}

#[test]
fn enumerated_engine_posteriors_are_recomputed_from_the_retained_rows() {
    antecedent::evidence_unit!("capability", "planning.design_external_posterior_rows");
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
    let evaluated = evaluate(wire, &ctx()).unwrap();
    let sealed = evaluated.artifact();
    close(sealed.candidates[0].evsi, -0.225, 1e-12, "sealed constrained engine value");
    assert_eq!(sealed.candidates[0].replicates, 0);
    assert!(sealed.candidates[0].stderr.abs() < f64::EPSILON);

    let consumed = consume_wire(sealed, &ConsumeExpectation::default()).unwrap();
    assert_eq!(consumed.candidates[0].replay, ReplayKind::AttestedLawArithmetic);
    assert!(!consumed.candidates[0].natively_replayed());
    assert_eq!(consumed.candidates[0].update_mode, SignalUpdateMode::ExternalPosterior);
    assert_eq!(consumed.candidates[0].trust, SignalTrustLabel::ExternallyAttested);

    refused(&altered(sealed, |w| w.candidates[0].evsi = 0.0), "an altered value");
    refused(
        &altered(sealed, |w| {
            let LawWire::PosteriorRows { posterior, .. } = &mut w.candidates[0].law else {
                panic!("the engine rows are retained");
            };
            posterior.swap(0, 1);
        }),
        "swapped retained posteriors",
    );
    refused(
        &altered(sealed, |w| {
            let LawWire::PosteriorRows { branch_masses, .. } = &mut w.candidates[0].law else {
                panic!("the engine rows are retained");
            };
            *branch_masses = Some(vec![0.5, 0.5]);
        }),
        "altered branch masses",
    );
    refused(
        &altered(sealed, |w| {
            let LawWire::PosteriorRows { states, .. } = &mut w.candidates[0].law else {
                panic!("the engine rows are retained");
            };
            states.swap(0, 1);
        }),
        "retained rows in another order",
    );
}

/// Simulated engine posteriors: row draws and signals from a fixed generator, Bayes posteriors.
fn simulated_posteriors(replicates: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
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
fn simulated_engine_posteriors_replay_to_the_same_mean_and_standard_error() {
    antecedent::evidence_unit!("capability", "planning.design_external_posterior_rows");
    let replicates = 3_000;
    let (signals, posteriors) = simulated_posteriors(replicates);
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
    let sealed = evaluated.artifact();
    let values: Vec<f64> = posteriors.iter().map(|q| best_value(&[q[0], q[1], q[2]])).collect();
    let mean = values.iter().sum::<f64>() / replicates as f64;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (replicates - 1) as f64;
    let stored = &sealed.candidates[0];
    close(stored.evsi, mean - best_value(&MASSES), 1e-9, "sealed average of the best values");
    close(stored.stderr, (variance / replicates as f64).sqrt(), 1e-9, "sealed standard error");
    assert_eq!(stored.replicates, replicates as u64);

    let consumed = consume_wire(sealed, &ConsumeExpectation::default()).unwrap();
    assert_eq!(consumed.candidates[0].replay, ReplayKind::AttestedLawArithmetic);
    assert_eq!(consumed.candidates[0].trust, SignalTrustLabel::ExternallyAttested);

    refused(&altered(sealed, |w| w.candidates[0].replicates -= 1), "an altered replicate count");
    refused(&altered(sealed, |w| w.candidates[0].stderr *= 1.5), "an altered standard error");
    refused(&altered(sealed, |w| w.candidates[0].evsi += 0.01), "an altered value");
    refused(
        &altered(sealed, |w| {
            let LawWire::PosteriorRows { posterior, statistics, .. } = &mut w.candidates[0].law
            else {
                panic!("the engine rows are retained");
            };
            posterior.pop();
            statistics.pop();
        }),
        "a dropped retained posterior",
    );
}
