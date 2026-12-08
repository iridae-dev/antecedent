//! The decision over a pooled joint law of two parameters, written for the design ranking entry:
//! `hold` pays 0 and `act` pays the product of the two parameters, and the law's rows are the
//! retained aligned belief.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(dead_code, reason = "Each test binary uses the part of the fixture its assertions need.")]

use antecedent::analysis::design_ranking::DesignRankingRequestWire;
use antecedent_contract::ScientificQuantity;
use antecedent_design::decision_artifact::contract_to_json;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::design_ranking_artifact::AlignedDecisionPriorWire;
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_io_core::distribution_artifact::DistributionArtifact;
use antecedent_io_core::retained_artifact::RetainedArtifactIdentity;
use serde_json::json;

/// The decision contract (hold: 0, act: x_a x_b) over the first member's two pooled parameters,
/// the pooled joint law as its retained belief, and the ranking request that names them.
pub struct DecisionOverLaw {
    pub decision: serde_json::Value,
    pub state: serde_json::Value,
    pub prior_id: String,
    pub rows: Vec<[f64; 2]>,
}

pub fn decision_over(law: &DistributionArtifact) -> DecisionOverLaw {
    let columns: Vec<ScientificQuantity> = law
        .quantities()
        .iter()
        .cloned()
        .map(|q| ScientificQuantity::try_from(q).unwrap())
        .collect();
    let action = |id: &str, inputs: Vec<ScientificQuantity>, utility: UtilityExpr| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs,
        utility,
    };
    let product =
        UtilityExpr::Mul(Box::new(UtilityExpr::Input(0)), Box::new(UtilityExpr::Input(1)));
    let contract = DecisionContract {
        actions: vec![
            action(
                "hold",
                vec![columns[0].clone()],
                UtilityExpr::Mul(
                    Box::new(UtilityExpr::Input(0)),
                    Box::new(UtilityExpr::Const(0.0)),
                ),
            ),
            action("act", columns.clone(), product),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: columns[0].population_id.clone(),
        horizon: columns[0].horizon,
        structural_policy: StructuralPolicy::ReportOnly,
    };
    let bytes = law.to_bytes("design-ranking-prior").unwrap();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes).to_hex();
    let aligned = AlignedDecisionPriorWire {
        contract: contract_to_json(&contract).unwrap(),
        retained_identity: retained.clone(),
        artifact: bytes,
        identity: law.metadata().identity.clone(),
    };
    let state = serde_json::to_value(ScientificQuantityWire::from(&columns[0])).unwrap();
    let rows: Vec<[f64; 2]> = law.draws().chunks_exact(2).map(|r| [r[0], r[1]]).collect();
    let states: Vec<f64> = rows.iter().map(|r| r[0]).collect();
    DecisionOverLaw {
        decision: json!({
            "contract_identity": contract.identity().unwrap(),
            "state_quantity": state,
            "utility_unit": "utility",
            "action_ids": ["hold", "act"],
            "aligned_prior": serde_json::to_value(&aligned).unwrap(),
            "prior": {"kind": "draws", "states": states},
        }),
        state,
        prior_id: retained,
        rows,
    }
}

pub fn ranking_request(over: &DecisionOverLaw, batch_size: u32) -> DesignRankingRequestWire {
    serde_json::from_value(json!({
        "decision": over.decision,
        "candidates": [{
            "semantic_id": "study",
            "sample_size": 4,
            "cost": {"amount": 0.0, "unit": "utility"},
            "signal": {
                "prior_id": over.prior_id,
                "state_quantity": over.state,
                "observation_quantity": over.state,
                "rng_seed": 7,
                "evidence_lineage": ["follow-up"],
                "conditional_independence": "iid_given_state",
            },
            "provider": {"kind": "gaussian_mean", "noise_variance": 1.0},
        }],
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

/// The value of acting on a belief over the rows, written out directly: `hold` pays 0 and `act`
/// pays `x_a x_b`, so the best action is worth `max(0, sum_k w_k a_k b_k)`.
pub fn best_of(weights: &[f64], rows: &[[f64; 2]]) -> f64 {
    weights.iter().zip(rows).map(|(w, r)| w * r[0] * r[1]).sum::<f64>().max(0.0)
}

/// EVSI of a Gaussian-mean signal of four observations of `x_a` with noise variance 1, by
/// trapezoid quadrature of the predictive density times the best posterior value.
pub fn quadrature_evsi_over(rows: &[[f64; 2]]) -> f64 {
    let n = rows.len() as f64;
    let sd = (1.0_f64 / 4.0).sqrt();
    let (lo, hi, steps) = (-9.0_f64, 10.0_f64, 40_000_usize);
    let h = (hi - lo) / steps as f64;
    let integrand = |y: f64| {
        let joint: Vec<f64> = rows
            .iter()
            .map(|r| {
                let z = (y - r[0]) / sd;
                (-0.5 * z * z).exp() / (sd * std::f64::consts::TAU.sqrt()) / n
            })
            .collect();
        let predictive: f64 = joint.iter().sum();
        let posterior: Vec<f64> = joint.iter().map(|j| j / predictive).collect();
        predictive * best_of(&posterior, rows)
    };
    let mut total = 0.5 * (integrand(lo) + integrand(hi));
    for i in 1..steps {
        total += integrand(lo + h * i as f64);
    }
    total * h - best_of(&vec![1.0 / n; rows.len()], rows)
}
