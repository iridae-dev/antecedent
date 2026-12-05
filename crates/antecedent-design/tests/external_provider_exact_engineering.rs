//! Engineering tests of the surface `external_provider_exact.rs` covers. `external_provider_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{
    CheckedCausalContract, DistributionMeaning, ExternalCapability, ExternalResponse,
    ExternalResult, ExternalResultHeader, ExternalScientificObject, ExternalTrustState,
    ExternalUncertaintyMeaning, LawProviderContract, ProviderObjectIdentity, QuantityRole,
    ScientificQuantity, bind_external_result,
};
use antecedent_core::{CausalRng, IdentificationStatus, SupportStatus};
use antecedent_design::composition_verifiers::mean_source_of;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, DecisionFunctional,
    StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::{
    DecisionEvalError, evaluate_contract_on_means, evaluate_functional,
};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::external_claim_artifact::ExternalClaimArtifact;
use antecedent_io_core::quantity_wire::DistributionMeaningWire;

mod common;

// ---------------------------------------------------------------------------------------------
// Response binding
// ---------------------------------------------------------------------------------------------

fn risk(dose: u32) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "schema:y".into(),
        variable_name: "Y".into(),
        role: QuantityRole::Outcome,
        units: "probability".into(),
        population_id: "target".into(),
        regime_id: format!("do(a={dose})"),
        horizon: 0,
        functional_id: "risk".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

/// Bind the risk grid `values` on doses 0, 1, 2 and return the claim.
fn bound_grid(values: [f64; 3]) -> ExternalClaimArtifact {
    let quantities: Vec<ScientificQuantity> = (0..3).map(risk).collect();
    let identity = ProviderObjectIdentity {
        provider_id: "lab".into(),
        object_id: "risk-grid".into(),
        version_id: "v1".into(),
        snapshot_id: "snap-1".into(),
        request_id: "req-1".into(),
    };
    let object = ExternalScientificObject::Law(LawProviderContract {
        identity,
        quantities: quantities.clone(),
        meaning: DistributionMeaning::InterventionalPredictive,
        capabilities: vec![ExternalCapability::Mean],
    });
    let contract = CheckedCausalContract {
        graph_id: "graph:binary".into(),
        identification: IdentificationStatus::NonparametricallyIdentified,
        estimand: quantities.clone(),
        accepted_meanings: vec![DistributionMeaning::InterventionalPredictive],
        required_evidence_ids: vec![],
        required_assumption_ids: vec![],
        equivalences: vec![],
    };
    let response = ExternalResponse {
        header: ExternalResultHeader {
            object,
            graph_id: "graph:binary".into(),
            quantities,
            evidence_ids: vec![],
            assumption_ids: vec![],
            trust: ExternalTrustState::ExternallyAttested { attestor: "lab".into() },
        },
        values: values.to_vec(),
        uncertainty: ExternalUncertaintyMeaning::None,
        point_support: Some(vec![SupportStatus::Supported; 3]),
    };
    let bound = bind_external_result(&contract, &ExternalResult::Response(response)).unwrap();
    ExternalClaimArtifact::from_bound_claim(&bound, "binary-contract").unwrap()
}

fn action(id: &str, inputs: Vec<ScientificQuantity>, utility: UtilityExpr) -> DecisionAction {
    DecisionAction { id: id.into(), kind: ActionKind::Intervention, inputs, utility }
}

/// `scale * x - cost` of the action's first input.
fn linear(scale: f64, cost: f64) -> UtilityExpr {
    UtilityExpr::difference(
        UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(scale)),
        UtilityExpr::Const(cost),
    )
}

fn grid_decision() -> DecisionContract {
    DecisionContract {
        actions: vec![
            action("none", vec![risk(0)], linear(80.0, 10.0)),
            action("full", vec![risk(1)], linear(80.0, 30.0)),
            action("half", vec![risk(2)], linear(80.0, 12.0)),
            // 100 * (risk under do(a=1) - risk under do(a=0)) - 5: a contrast of two bound doses.
            action(
                "switch",
                vec![risk(1), risk(0)],
                UtilityExpr::difference(
                    UtilityExpr::product(
                        UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Input(1)),
                        UtilityExpr::Const(100.0),
                    ),
                    UtilityExpr::Const(5.0),
                ),
            ),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

/// A dose the grid did not bind has no value: an action reading do(a=3) is refused naming the
/// action and the input, never answered by extending or interpolating the bound doses.
#[test]
fn a_dose_outside_the_bound_grid_is_not_answered() {
    let source = mean_source_of(&bound_grid([0.25, 0.75, 0.5])).unwrap();
    let mut contract = grid_decision();
    contract.actions[2] = action("extrapolate", vec![risk(3)], linear(80.0, 12.0));
    let error = evaluate_contract_on_means(&contract, &source).unwrap_err();
    assert!(matches!(
        error,
        DecisionEvalError::QuantityNotFound { ref action, input: 0 } if action == "extrapolate"
    ));
}

// ---------------------------------------------------------------------------------------------
// Scientific providers
// ---------------------------------------------------------------------------------------------

fn provider_identity() -> ProviderObjectIdentity {
    ProviderObjectIdentity {
        provider_id: "lab".into(),
        object_id: "bernoulli".into(),
        version_id: "v1".into(),
        snapshot_id: "enumeration".into(),
        request_id: "req-1".into(),
    }
}

fn outcome() -> ScientificQuantity {
    ScientificQuantity { regime_id: "do(a=1)".into(), ..common::quantity("y") }
}

fn bernoulli_artifact(
    weights: Option<Vec<f64>>,
    draws: Vec<f64>,
    calibration: DistributionCalibration,
) -> DistributionArtifact {
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &[outcome()],
        DrawAlignment::Joint,
        DistributionProvenance::from_provider(
            &provider_identity(),
            "study",
            "deterministic_exact",
            "checked",
        ),
    )
    .unwrap();
    let rows = draws.len();
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows, 1],
            weights,
            supported: None,
            calibration,
            trust: DistributionTrust::ExternalAttested,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .unwrap()
}

/// Action A pays `4y - 1`, action B pays `1 - y`.
fn payoff() -> DecisionContract {
    DecisionContract {
        actions: vec![
            action("A", vec![outcome()], linear(4.0, 1.0)),
            action(
                "B",
                vec![outcome()],
                UtilityExpr::difference(UtilityExpr::Const(1.0), UtilityExpr::Input(0)),
            ),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

/// The fixture generator of the provider's seeded sample: draw `i` is `1` when the `i`-th uniform
/// of the seeded stream is at least `3/4` and `0` otherwise (a Bernoulli(1/4) law).
fn provider_draws(seed: u64, n: usize) -> Vec<f64> {
    let mut rng = CausalRng::from_seed(seed);
    (0..n).map(|_| f64::from(u8::from(rng.next_f64() >= 0.75))).collect()
}

/// The generator's construction, checked exactly and with no statistical claim: each draw equals
/// the threshold transform of the `i`-th uniform of an independently re-seeded stream, so the
/// draws are `0/1` and their count of ones is the count of those uniforms at or above `3/4`, and
/// the same seed replays the same sample.
#[test]
fn the_provider_fixture_generator_is_the_threshold_transform_of_the_seeded_stream() {
    let n = 1_000_usize;
    let draws = provider_draws(11, n);
    let mut stream = CausalRng::from_seed(11);
    let uniforms: Vec<f64> = (0..n).map(|_| stream.next_f64()).collect();
    assert_eq!(draws.len(), n);
    for (draw, u) in draws.iter().zip(&uniforms) {
        let expected: f64 = if *u >= 0.75 { 1.0 } else { 0.0 };
        assert_eq!(draw.to_bits(), expected.to_bits());
    }
    let ones = draws.iter().filter(|y| y.to_bits() == 1.0_f64.to_bits()).count();
    assert_eq!(ones, uniforms.iter().filter(|u| **u >= 0.75).count());
    assert_eq!(draws, provider_draws(11, n));
    assert_ne!(draws, provider_draws(12, n));
}

/// The provider's seeded sample (the declared `sample` operation) is consumed as an equally
/// weighted law: its mean, `P(Y > 0)` and expected utility of A (utility `4y - 1`) equal the
/// empirical values of the very draws handed over, exactly. Closeness of a seeded sample to the
/// hand values 1/4, 1/4 and 0 is a property of the generator, not of the consumer, so it is not
/// asserted here.
#[test]
fn a_seeded_sample_from_the_provider_is_consumed_as_an_equally_weighted_law() {
    let n = 20_000_usize;
    let draws = provider_draws(11, n);
    let empirical_mean = draws.iter().sum::<f64>() / n as f64;
    let empirical_above = draws.iter().filter(|y| **y > 0.0).count() as f64 / n as f64;
    let sample = bernoulli_artifact(None, draws, DistributionCalibration::NotMeasured);
    let mean = sample.mean(0).unwrap();
    assert!((mean - empirical_mean).abs() <= 1e-12, "sample mean {mean}");
    let above = sample.interventional_probability_above(0, 0.0).unwrap();
    assert!((above - empirical_above).abs() <= 1e-12, "P(Y>0) {above}");
    let expectation =
        evaluate_functional(&payoff(), "A", DecisionFunctional::Expectation, &sample).unwrap();
    let want = 4.0 * empirical_mean - 1.0;
    assert!((expectation.value - want).abs() <= 1e-9, "E[U_A] {}", expectation.value);
    assert_eq!(expectation.standard_error, None);
    // Another seed is another stream.
    assert_ne!(sample.draws(), provider_draws(12, n).as_slice());
}
