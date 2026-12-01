//! Engineering tests of the surface `program_binding_exact.rs` covers. `program_binding_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{
    CheckedCausalContract, DistributionMeaning, ExternalCapability, ExternalProgramClaim,
    ExternalResponse, ExternalResult, ExternalResultHeader, ExternalScientificObject,
    ExternalTrustState, ExternalUncertaintyMeaning, LawProviderContract, ProgramBinding,
    ProviderObjectIdentity, bind_external_result_to_program,
    check_external_against_program, dose_label,
};
use antecedent_core::IdentificationStatus;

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
fn a_dose_one_ulp_off_shares_the_label_but_is_a_different_program() {
    let near = 0.1 + 0.2; // 0.30000000000000004
    let a = program(vec![near]);
    let b = program(vec![0.3]);
    // Six significant digits cannot tell them apart.
    assert_eq!(dose_label(near), "0.3");
    assert_eq!(a.expected_quantities()[0].regime_id, b.expected_quantities()[0].regime_id);
    assert_eq!(a.expected_quantities()[0].regime_id, "do(schema:dose=0.3)");
    // The exact bits are what the program and its identity cover.
    assert_ne!(a.identity(), b.identity());
    let claim_for_a = ExternalProgramClaim::declared_by(&a);
    let refusal = check_external_against_program(&b, &claim_for_a).unwrap_err();
    assert_eq!(refusal.detail, antecedent_core::reason_details::program_binding::DOSE_GRID_CHANGED);
    assert_eq!(refusal.offending.as_deref(), Some("doses"));
    assert_eq!(refusal.expected.as_deref(), Some("0.3"));
    assert_eq!(refusal.supplied.as_deref(), Some("0.3"));
}

fn contract_for(p: &ProgramBinding) -> CheckedCausalContract {
    CheckedCausalContract {
        graph_id: p.graph_id.clone(),
        identification: IdentificationStatus::NonparametricallyIdentified,
        estimand: p.expected_quantities(),
        accepted_meanings: vec![DistributionMeaning::InterventionalPredictive],
        required_evidence_ids: vec![],
        required_assumption_ids: vec![],
        equivalences: vec![],
    }
}

fn response_for(p: &ProgramBinding, values: Vec<f64>) -> ExternalResult {
    let quantities = p.expected_quantities();
    ExternalResult::Response(ExternalResponse {
        header: ExternalResultHeader {
            object: ExternalScientificObject::Law(LawProviderContract {
                identity: ProviderObjectIdentity {
                    provider_id: "lab".into(),
                    object_id: "curve".into(),
                    version_id: "v1".into(),
                    snapshot_id: "snap".into(),
                    request_id: "req".into(),
                },
                quantities: quantities.clone(),
                meaning: DistributionMeaning::InterventionalPredictive,
                capabilities: vec![ExternalCapability::Sample, ExternalCapability::Mean],
            }),
            graph_id: p.graph_id.clone(),
            quantities,
            evidence_ids: vec![],
            assumption_ids: vec![],
            trust: ExternalTrustState::ExternallyAttested { attestor: "lab".into() },
        },
        values,
        uncertainty: ExternalUncertaintyMeaning::None,
        point_support: None,
    })
}

/// A result bound to the program keeps one value per coordinate in grid order: the value at
/// dose 2.5 is the fourth entry, so the response `[8, 6, 4, 2]` over `{0.5, 1, 1.5, 2.5}`
/// reads 2 at the largest dose.
#[test]
fn a_bound_result_carries_one_value_per_hand_listed_coordinate() {
    let p = program(vec![0.5, 1.0, 1.5, 2.5]);
    let claim = ExternalProgramClaim::declared_by(&p);
    let bound = bind_external_result_to_program(
        &p,
        &claim,
        &contract_for(&p),
        &response_for(&p, vec![8.0, 6.0, 4.0, 2.0]),
    )
    .unwrap();
    let values = bound.claim().values().unwrap();
    let regimes: Vec<String> = p.expected_quantities().into_iter().map(|q| q.regime_id).collect();
    assert_eq!(
        regimes,
        ["do(schema:dose=0.5)", "do(schema:dose=1)", "do(schema:dose=1.5)", "do(schema:dose=2.5)"]
    );
    let at = |regime: &str| values[regimes.iter().position(|r| r == regime).unwrap()];
    assert_eq!(at("do(schema:dose=2.5)").to_bits(), 2.0_f64.to_bits());
    assert_eq!(at("do(schema:dose=0.5)").to_bits(), 8.0_f64.to_bits());
    assert!(!bound.claim().is_native_estimation());
}
