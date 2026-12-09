//! A sealed and replayed ranking over a weighted finite prior and over a stacked belief against
//! the exact-rational reference of `decision_exact_reference.py`.
//!
//! The reference draws unequal dyadic masses summing to one and, for the stacked belief, a
//! stacking weight per structure with the same number of draws under each (structure-major, row
//! mass `w_k / m`), and computes the Bayes action, the expected regret and the binomial expected
//! value of sample information at 1 to 60 trials with `fractions.Fraction`. Each sealed value is
//! compared with it, each artifact must replay as natively recomputed, and a stack whose weights
//! were edited after sealing no longer carries the identity its candidates name.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::design_ranking::{DesignRankingRequestWire, evaluate};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::design_ranking_artifact::{
    ConsumeExpectation, PREDICTIVE_STACKING_PRIOR_ASSUMPTION, PriorWire, ReplayKind, consume,
    stacked_structures_identity,
};
use antecedent_io::quantity_wire::ScientificQuantityWire;
use serde_json::{Value, json};

const FIXTURE: &str =
    include_str!("../../antecedent-design/tests/oracle_data/decision_exact_reference.json");

fn quantity(id: &str) -> Value {
    let quantity = ScientificQuantity {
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
    };
    serde_json::to_value(ScientificQuantityWire::from(&quantity)).expect("quantity wire")
}

/// One binomial study of `n` observations whose signal names the belief `prior_id`.
fn candidate(id: &str, n: u64, prior_id: &str) -> Value {
    json!({
        "semantic_id": id,
        "sample_size": n,
        "cost": {"amount": 0.0, "unit": "utility"},
        "reused_observation_ids": ["obs-future"],
        "signal": {
            "prior_id": prior_id,
            "state_quantity": quantity("schema:state"),
            "observation_quantity": quantity("schema:signal"),
            "rng_seed": 3,
            "evidence_lineage": ["snapshot:a"],
            "conditional_independence": "iid_given_state",
        },
        "provider": {"kind": "binomial"},
    })
}

fn floats(value: &Value) -> Vec<f64> {
    value.as_array().expect("array").iter().map(|v| v.as_f64().expect("number")).collect()
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-9 + 1e-9 * want.abs(),
        "{what}: sealed {got}, reference {want}"
    );
}

type Wire = antecedent_design::design_ranking_artifact::DesignRankingArtifactWire;

/// Evaluate and seal the ranking of `case` over the declared `prior` through the product's
/// ranking entry, with every signal naming `prior_id`.
fn sealed(case: &Value, prior: &Value, prior_id: &str) -> Wire {
    let intercepts = floats(&case["intercepts"]);
    let names: Vec<String> = (0..intercepts.len()).map(|a| format!("a{a}")).collect();
    let candidates: Vec<Value> = case["ns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| candidate(&format!("n{:03}", n.as_u64().unwrap()), n.as_u64().unwrap(), prior_id))
        .collect();
    let request: DesignRankingRequestWire = serde_json::from_value(json!({
        "decision": {
            "contract_identity": "contract-1",
            "utility_unit": "utility",
            "action_ids": names,
            "intercepts": intercepts,
            "slopes": floats(&case["slopes"]),
            "prior": prior,
        },
        "candidates": candidates,
        "prior_observation_ids": ["obs-prior"],
        "source_digests": ["digest-a"],
        "rng_seed": 5,
        "mc_error_tolerance": 1e-3,
        "tie_tolerance": 1e-12,
        "max_candidates": 16,
        "monte_carlo": {
            "min_batches": 4,
            "max_batches": 4,
            "batch_size": 4,
            "rank_uncertainty_threshold": 0.0,
        },
    }))
    .expect("a declared ranking request");
    evaluate(request, &ExecutionContext::for_tests(1)).expect("evsi").artifact().clone()
}

fn replay(wire: &Wire) -> antecedent_design::design_ranking_artifact::ConsumedDesignRanking {
    consume(&wire.to_bytes("replay").expect("bytes"), &ConsumeExpectation::default())
        .unwrap_or_else(|e| panic!("an honest artifact replays: {e:?}"))
}

fn compare(wire: &Wire, case: &Value, label: &str) {
    for entry in &replay(wire).candidates {
        assert_eq!(
            entry.replay,
            ReplayKind::NativeExactRecomputed,
            "{label} {}",
            entry.semantic_id
        );
    }
    let want = &case["expect"];
    for row in &wire.candidates {
        let n = row.sample_size.to_string();
        close(row.evsi, want["evsi"][&n].as_f64().unwrap(), &format!("{label} evsi({n})"));
        close(row.evpi, want["evpi"].as_f64().unwrap(), &format!("{label} evpi"));
    }
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_sealed_weighted_prior_replays_to_the_exact_rational_value_of_information() {
    antecedent::evidence_unit!("capability", "planning.design_ranking_evaluation");
    let root: Value = serde_json::from_str(FIXTURE).expect("frozen reference");
    let cases = root["weighted"].as_array().unwrap();
    assert_eq!(cases.len(), 12);
    for (index, case) in cases.iter().enumerate() {
        let prior = json!({
            "kind": "weighted_draws",
            "states": floats(&case["thetas"]),
            "weights": floats(&case["masses"]),
        });
        let wire = sealed(case, &prior, "prior-weighted");
        assert!(matches!(wire.decision.prior, PriorWire::WeightedDraws { .. }));
        compare(&wire, case, &format!("weighted {index}"));
    }
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_sealed_stacked_belief_replays_to_the_exact_rational_value_of_information() {
    antecedent::evidence_unit!("capability", "planning.design_ranking_evaluation");
    let root: Value = serde_json::from_str(FIXTURE).expect("frozen reference");
    let cases = root["stacked"].as_array().unwrap();
    assert_eq!(cases.len(), 12);
    for (index, case) in cases.iter().enumerate() {
        let labels: Vec<String> = case["labels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l.as_str().unwrap().to_owned())
            .collect();
        let weights = floats(&case["weights"]);
        let m = case["draws_per_structure"].as_u64().unwrap();
        let states = floats(&case["states"]);
        assert!(
            (weights.iter().sum::<f64>() - 1.0).abs() < 1e-15,
            "stacking weights are a simplex"
        );
        // The belief is declared as the stack it is: the engine rebuilds the row masses
        // w_k / m, structure-major, and names the belief by the identity recomputed here.
        let per_structure = usize::try_from(m).unwrap();
        let identity = stacked_structures_identity(&labels, &weights, m, &states);
        let prior = json!({
            "kind": "stacked_structures",
            "labels": labels,
            "weights": weights,
            "draws_per_structure": per_structure,
            "states": states,
        });
        let wire = sealed(case, &prior, &identity);
        assert!(matches!(wire.decision.prior, PriorWire::StackedStructures { .. }));
        for row in &wire.candidates {
            assert!(row.assumptions.iter().any(|a| a == PREDICTIVE_STACKING_PRIOR_ASSUMPTION));
            assert!(!row.assumptions.iter().any(|a| a == "prior:weighted_draws"));
        }
        compare(&wire, case, &format!("stacked {index}"));

        // Weights moved to another point of the simplex after sealing no longer carry the
        // identity the candidates name.
        let mut moved = weights.clone();
        let (first, last) = (0, moved.len() - 1);
        let shift = moved[first] / 2.0;
        moved[first] -= shift;
        moved[last] += shift;
        let mut edited = wire.clone();
        edited.decision.prior =
            PriorWire::StackedStructures { labels, weights: moved, draws_per_structure: m, states };
        edited.reseal().expect("reseal");
        assert!(
            consume(&edited.to_bytes("replay").expect("bytes"), &ConsumeExpectation::default())
                .is_err(),
            "stacked {index}: edited weights must be refused"
        );
    }
}
