//! Fixtures for a terminal decision whose rows, utilities and constraints are retained in a
//! joint prior, ranked against a study signal, with the hand values each route is scored by.
//!
//! The retained prior is a joint law over one decision state with rows `-1, 1/2, 2` and masses
//! `3/10, 1/2, 1/5`. The action `act` pays `state^2 - 1` (`0, -3/4, 3` on the rows), the action
//! `hold` pays 0, and `act` must keep at least 65% of the belief on rows with `state <= 1`.
//!
//! The second fixture is a four-row joint law of a response and a benefit whose utility is their
//! product, so a signal that sees only the response keeps the row index.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(dead_code, reason = "Each test binary uses the part of the fixture its assertions need.")]

use antecedent::analysis::design_ranking::DesignRankingRequestWire;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, HardConstraint,
    StructuralPolicy, UtilityExpr,
};
use antecedent_design::design_ranking_artifact::AlignedDecisionPriorWire;
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
use antecedent_io_core::retained_artifact::RetainedArtifactIdentity;
use serde_json::json;

pub const STATES: [f64; 3] = [-1.0, 0.5, 2.0];
pub const MASSES: [f64; 3] = [0.3, 0.5, 0.2];
pub const MIN_SAFE: f64 = 0.65;
pub const NOISE: f64 = 1.0;
pub const N: u64 = 4;

pub fn quantity(id: &str, units: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: id.into(),
        variable_name: id.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: "target".into(),
        regime_id: "active".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn action(id: &str, inputs: Vec<ScientificQuantity>, utility: UtilityExpr) -> DecisionAction {
    DecisionAction { id: id.into(), kind: ActionKind::Intervention, inputs, utility }
}

fn mul(a: UtilityExpr, b: UtilityExpr) -> UtilityExpr {
    UtilityExpr::Mul(Box::new(a), Box::new(b))
}

/// The retained prior and the terminal contract, as the request's aligned declaration.
fn aligned(
    contract: &DecisionContract,
    columns: &[ScientificQuantity],
    draws: Vec<f64>,
    rows: usize,
    weights: Option<Vec<f64>>,
) -> AlignedDecisionPriorWire {
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::CausalFunctionalPosterior,
        columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "risk".into(),
            provider_id: "fixture".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "risk-v1".into(),
            causal_contract_id: "risk-contract".into(),
        },
    )
    .unwrap();
    let artifact = DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity: identity.clone(),
            axes: ["draw".into(), "quantity".into()],
            shape: [rows, columns.len()],
            weights,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::NativeSupported,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .unwrap();
    let bytes = artifact.to_bytes("design-ranking-prior").unwrap();
    AlignedDecisionPriorWire {
        contract: antecedent_design::decision_artifact::contract_to_json(contract).unwrap(),
        retained_identity: RetainedArtifactIdentity::of_bytes(&bytes).to_hex(),
        artifact: bytes,
        identity,
    }
}

/// The terminal decision with the safety constraint on `act`.
pub fn constrained_contract() -> DecisionContract {
    let risk = quantity("risk", "points");
    DecisionContract {
        actions: vec![
            action("hold", vec![risk.clone()], mul(UtilityExpr::Input(0), UtilityExpr::Const(0.0))),
            action(
                "act",
                vec![risk],
                UtilityExpr::Sub(
                    Box::new(mul(UtilityExpr::Input(0), UtilityExpr::Input(0))),
                    Box::new(UtilityExpr::Const(1.0)),
                ),
            ),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![HardConstraint {
            id: "safe".into(),
            expr: UtilityExpr::Input(0),
            bound: 1.0,
            min_probability: MIN_SAFE,
            units: "points".into(),
            applies_to: vec!["act".into()],
        }],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

/// The request's decision declaration, the signal's state quantity and its prior identity.
pub struct Fixture {
    pub decision: serde_json::Value,
    pub state: serde_json::Value,
    pub prior_id: String,
}

pub fn constrained_fixture() -> Fixture {
    let contract = constrained_contract();
    let risk = quantity("risk", "points");
    let wire =
        aligned(&contract, std::slice::from_ref(&risk), STATES.to_vec(), 3, Some(MASSES.to_vec()));
    let state = serde_json::to_value(ScientificQuantityWire::from(&risk)).unwrap();
    Fixture {
        decision: json!({
            "contract_identity": contract.identity().unwrap(),
            "state_quantity": state,
            "utility_unit": "utility",
            "action_ids": ["hold", "act"],
            "aligned_prior": serde_json::to_value(&wire).unwrap(),
            "prior": {"kind": "draws", "states": STATES},
        }),
        state,
        prior_id: wire.retained_identity,
    }
}

/// Response and benefit rows `(1/4, -8), (1/4, 0), (3/4, 4), (3/4, 0)`, equally weighted, with
/// `act = response * benefit` (`-2, 0, 3, 0`) and `hold = 0`.
pub fn product_fixture() -> Fixture {
    let response = quantity("response", "probability");
    let benefit = quantity("benefit", "points");
    let contract = DecisionContract {
        actions: vec![
            action(
                "hold",
                vec![response.clone()],
                mul(UtilityExpr::Input(0), UtilityExpr::Const(0.0)),
            ),
            action(
                "act",
                vec![response.clone(), benefit.clone()],
                mul(UtilityExpr::Input(0), UtilityExpr::Input(1)),
            ),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    };
    let draws = vec![0.25, -8.0, 0.25, 0.0, 0.75, 4.0, 0.75, 0.0];
    let wire = aligned(&contract, &[response.clone(), benefit], draws, 4, None);
    let state = serde_json::to_value(ScientificQuantityWire::from(&response)).unwrap();
    Fixture {
        decision: json!({
            "contract_identity": contract.identity().unwrap(),
            "state_quantity": state,
            "utility_unit": "utility",
            "action_ids": ["hold", "act"],
            "aligned_prior": serde_json::to_value(&wire).unwrap(),
            "prior": {"kind": "draws", "states": [0.25, 0.25, 0.75, 0.75]},
        }),
        state,
        prior_id: wire.retained_identity,
    }
}

/// One candidate of sample size `n` over the fixture's state, with `provider` as its signal.
#[allow(
    clippy::needless_pass_by_value,
    reason = "Test builders take the inline json value or vector their callers construct for the call."
)]
pub fn candidate(
    fixture: &Fixture,
    id: &str,
    n: u64,
    provider: serde_json::Value,
) -> serde_json::Value {
    json!({
        "semantic_id": id,
        "sample_size": n,
        "cost": {"amount": 0.0, "unit": "utility"},
        "signal": {
            "prior_id": fixture.prior_id,
            "state_quantity": fixture.state,
            "observation_quantity": fixture.state,
            "rng_seed": 7,
            "evidence_lineage": ["follow-up"],
            "conditional_independence": "iid_given_state",
        },
        "provider": provider,
    })
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "Test builders take the inline json value or vector their callers construct for the call."
)]
pub fn request(
    fixture: &Fixture,
    candidates: Vec<serde_json::Value>,
    batch_size: u32,
) -> DesignRankingRequestWire {
    serde_json::from_value(json!({
        "decision": fixture.decision,
        "candidates": candidates,
        "cost_map": {"cost_unit": "utility", "utility_unit": "utility", "utility_per_cost": 1.0},
        "prior_observation_ids": ["obs-prior"],
        "source_digests": ["digest-a"],
        "rng_seed": 5,
        "monte_carlo": {
            "min_batches": 4,
            "max_batches": 4,
            "batch_size": batch_size,
            "rank_uncertainty_threshold": 0.0,
        },
    }))
    .unwrap()
}

pub fn gaussian_provider() -> serde_json::Value {
    json!({"kind": "gaussian_mean", "noise_variance": NOISE})
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "Test builders take the inline json value or vector their callers construct for the call."
)]
pub fn engine_provider(object: &str, law: serde_json::Value) -> serde_json::Value {
    json!({
        "kind": "external",
        "provider_id": "design-engine",
        "object_id": object,
        "version_id": "v1",
        "snapshot_id": "snapshot",
        "attestor": "lab-qa",
        "law": law,
    })
}

/// The value of the best feasible action on a belief over the three rows, written out
/// directly: `act` is worth `E[state^2 - 1]` and feasible only with at least `MIN_SAFE` of
/// the belief on the rows with `state <= 1`; `hold` is worth 0 and always feasible.
pub fn best_value(belief: &[f64; 3]) -> f64 {
    let act: f64 = (0..3).map(|k| belief[k] * (STATES[k] * STATES[k] - 1.0)).sum();
    let safe: f64 = (0..3).filter(|&k| STATES[k] <= 1.0).map(|k| belief[k]).sum();
    if safe >= MIN_SAFE { act.max(0.0) } else { 0.0 }
}

/// Constrained EVSI of a Gaussian-mean signal of `N` observations with noise variance `NOISE`,
/// by trapezoid quadrature of the predictive density times the best feasible posterior value.
pub fn quadrature_evsi(constrained: bool) -> f64 {
    let value = |belief: &[f64; 3]| {
        if constrained {
            best_value(belief)
        } else {
            let act: f64 = (0..3).map(|k| belief[k] * (STATES[k] * STATES[k] - 1.0)).sum();
            act.max(0.0)
        }
    };
    let sd = (NOISE / N as f64).sqrt();
    let (lo, hi, steps) = (-7.0_f64, 8.0_f64, 60_000_usize);
    let h = (hi - lo) / steps as f64;
    let integrand = |y: f64| {
        let joint: [f64; 3] = std::array::from_fn(|k| {
            let z = (y - STATES[k]) / sd;
            MASSES[k] * (-0.5 * z * z).exp() / (sd * std::f64::consts::TAU.sqrt())
        });
        let predictive: f64 = joint.iter().sum();
        let posterior: [f64; 3] = std::array::from_fn(|k| joint[k] / predictive);
        predictive * value(&posterior)
    };
    let mut total = 0.5 * (integrand(lo) + integrand(hi));
    for i in 1..steps {
        total += integrand(lo + h * i as f64);
    }
    total * h - value(&MASSES)
}

/// A two-valued finite signal about the three rows: the provider attests `P(y = 1 | row)` as
/// `chance[row]` and `P(y = 0 | row)` as its complement, so Antecedent updates the retained
/// masses natively over the enumerated observations.
pub fn finite_signal_provider(chance: [f64; 3]) -> serde_json::Value {
    engine_provider(
        "finite-likelihood",
        json!({
            "mode": "likelihood",
            "states": STATES,
            "statistics": [0.0, 1.0],
            "probabilities": [
                chance.iter().map(|c| 1.0 - c).collect::<Vec<f64>>(),
                chance.to_vec(),
            ],
        }),
    )
}

/// EVSI of the two-valued finite signal with `P(y = 1 | row) = chance[row]`, by enumerating the
/// two observations with the row masses reweighted by hand. With `constrained` set, `act` is
/// feasible only while at least `MIN_SAFE` of the posterior sits on rows with `state <= 1`.
pub fn finite_signal_evsi(chance: [f64; 3], constrained: bool) -> f64 {
    let value = |joint: [f64; 3]| {
        let predictive: f64 = joint.iter().sum();
        let act: f64 = (0..3).map(|k| joint[k] * (STATES[k] * STATES[k] - 1.0)).sum();
        let safe: f64 = (0..3).filter(|&k| STATES[k] <= 1.0).map(|k| joint[k]).sum();
        // Unnormalised: the best feasible action's value times the predictive mass.
        if !constrained || safe >= MIN_SAFE * predictive { act.max(0.0) } else { 0.0 }
    };
    let high: [f64; 3] = std::array::from_fn(|k| MASSES[k] * chance[k]);
    let low: [f64; 3] = std::array::from_fn(|k| MASSES[k] * (1.0 - chance[k]));
    value(high) + value(low) - value(MASSES)
}
