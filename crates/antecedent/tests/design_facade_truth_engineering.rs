//! Engineering tests of the surface `design_facade_truth.rs` covers. `design_facade_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::design_ranking::{DesignRankingRequestWire, evaluate};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_io::quantity_wire::ScientificQuantityWire;
use serde_json::json;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn quantity(id: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: id.into(),
        variable_name: id.into(),
        role: QuantityRole::Outcome,
        units: "dimensionless".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "state".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn quantity_json(id: &str) -> serde_json::Value {
    serde_json::to_value(ScientificQuantityWire::from(&quantity(id))).unwrap()
}

fn monte_carlo() -> serde_json::Value {
    json!({"min_batches": 4, "max_batches": 4, "batch_size": 4, "rank_uncertainty_threshold": 0.0})
}

// ------------------------------------------------------------------ evidence obligations

// ------------------------------------------------------------------ identification repair

// ------------------------------------------------------------------ repair search receipt

// ------------------------------------------------------------------ evsi

// ------------------------------------------------------------------ ranking artifact

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
fn external_candidate(id: &str, law: serde_json::Value, cost: f64) -> serde_json::Value {
    json!({
        "semantic_id": id,
        "sample_size": 1,
        "cost": {"amount": cost, "unit": "utility"},
        "reused_observation_ids": ["obs-future"],
        "signal": {
            "prior_id": "prior-1",
            "state_quantity": quantity_json("schema:state"),
            "observation_quantity": quantity_json("schema:signal"),
            "rng_seed": 3,
            "evidence_lineage": ["snapshot:a"],
            "conditional_independence": "iid_given_state",
        },
        "provider": {
            "kind": "external",
            "provider_id": "lab",
            "object_id": format!("signal-{id}"),
            "version_id": "v1",
            "snapshot_id": "snap",
            "attestor": "lab-qa",
            "law": law,
        },
    })
}

// ------------------------------------------------------------------ evidence plan

// ------------------------------------------------------------------ prior signal planning

// ------------------------------------------------------------------ external signal

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
fn guess_ranking_wire(candidate: serde_json::Value) -> DesignRankingRequestWire {
    serde_json::from_value(json!({
        "decision": {
            "contract_identity": "contract-1",
            "utility_unit": "utility",
            "action_ids": ["guess0", "guess1"],
            "intercepts": [1.0, 0.0],
            "slopes": [-1.0, 1.0],
            "prior": {"kind": "draws", "states": [0.0, 1.0]},
        },
        "candidates": [candidate],
        "prior_observation_ids": ["obs-prior"],
        "source_digests": ["digest-a"],
        "rng_seed": 5,
        "monte_carlo": monte_carlo(),
    }))
    .unwrap()
}

#[test]
fn external_posterior_that_does_not_average_back_to_the_prior_refuses() {
    // Predictive [1/2, 1/2] and posteriors [0.9, 0.1] and [0.25, 0.75] average to
    // [0.575, 0.425], not the prior [1/2, 1/2].
    let incoherent = json!({
        "mode": "posterior",
        "states": [0.0, 1.0],
        "statistics": [0.0, 1.0],
        "predictive": [0.5, 0.5],
        "posterior": [[0.9, 0.1], [0.25, 0.75]],
    });
    let refused =
        evaluate(guess_ranking_wire(external_candidate("study", incoherent, 0.0)), &ctx());
    assert!(refused.is_err(), "an incoherent update must not be ranked");
}

// ------------------------------------------------------------------ durable study candidate

// ------------------------------------------------------------------ proposal receipt
