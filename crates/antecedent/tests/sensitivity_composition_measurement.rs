//! The sensitivity switch matches the linear crossing.
//!
//! `A = 2 - gamma` and `B = 1` change order between `0.5` and `1.5`.
//! The linear crossing is `gamma = 1`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::input_decision_programs::compile_sensitivity_decision;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_contract::StructuralPolicy;
use antecedent_design::sensitivity_decision::{
    ActionUtility, AssumptionCoordinate, AssumptionRangeStatement, PointSupport, SamplingStatus,
    SensitivityArtifact, SensitivityDecisionSpec, SensitivityOutcome, SensitivityParts,
    SensitivityProvenance, SurfaceQuantity, UncertaintyRelationship, UtilityTerm,
    contract_from_artifact,
};
use antecedent_io_core::quantity_wire::ScientificQuantityWire;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn surface(name: &str, values: &[f64]) -> SurfaceQuantity {
    let scientific = ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: "utils".into(),
        population_id: "target".into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "sensitivity_surface".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    SurfaceQuantity {
        quantity: ScientificQuantityWire::from(&scientific),
        lower: values.to_vec(),
        upper: values.to_vec(),
    }
}

#[doc = "antecedent-measurement-group 2140 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.sensitivity_decision sensitivity_decision_composition.1 cov.sensitivity_switch.not_applicable.frequentist.none.l95.sensitivity_switch_matches_the_linear_crossing.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn sensitivity_switch_matches_the_linear_crossing() {
    let grid = [0.0, 0.5, 1.5, 2.0];
    let artifact = SensitivityArtifact::new(SensitivityParts {
        coordinate: AssumptionCoordinate {
            id: "gamma".into(),
            scale: "sensitivity_parameter".into(),
            units: "dimensionless".into(),
            minimum: 0.0,
            maximum: 2.0,
        },
        grid: grid.to_vec(),
        support: vec![PointSupport::Supported; 4],
        quantities: vec![
            surface("ua", &[2.0, 1.5, 0.5, 0.0]),
            surface("ub", &[1.0, 1.0, 1.0, 1.0]),
        ],
        actions: vec![
            ActionUtility { id: "A".into(), utility: UtilityTerm::quantity("ua") },
            ActionUtility { id: "B".into(), utility: UtilityTerm::quantity("ub") },
        ],
        uncertainty: UncertaintyRelationship {
            assumption_range: AssumptionRangeStatement {
                kind: "assumption_range".into(),
                interpretation: "assumption range; not a probability".into(),
            },
            identified_bound: None,
            sampling: SamplingStatus::Withheld {
                reason_code: "uncertainty_representation_insufficient".into(),
                detail: antecedent_core::reason_details::joint_sensitivity::NO_INTERVAL_METHOD
                    .into(),
            },
        },
        provenance: SensitivityProvenance {
            source_kind: "supplied_surface".into(),
            query_binding: "sensitivity-test".into(),
            provider_snapshot: "snapshot-1".into(),
            source_regime: "regime:1".into(),
            method: "hand-derived surface".into(),
            causal_contract_id: "checked-contract".into(),
            decision_threshold: None,
            source_tipping: vec![],
        },
    })
    .unwrap();
    let ctx = ExecutionContext::for_tests(7);
    let contract =
        contract_from_artifact(&artifact, StructuralPolicy::RequireInvariantBestAction).unwrap();
    let decided =
        compile_sensitivity_decision(contract, artifact, SensitivityDecisionSpec::default(), &ctx)
            .unwrap()
            .execute(&ctx)
            .unwrap();
    let SensitivityOutcome::AssumptionDependent { switch } = decided.outcome else {
        panic!("expected a switch, got {:?}", decided.outcome);
    };
    let got = vec![switch.lower, switch.upper, switch.interpolated.unwrap()];
    let want = [0.5, 1.5, 1.0];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?}");
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "sensitivity_switch_matches_the_linear_crossing",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "propagation_chain.sensitivity_decision")
    .for_product("sensitivity_decision_composition.1");
    tally.bind_validation(
        &Construction {
            query: "SensitivitySwitch".into(),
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
            unit: Some("capability\tpropagation_chain.sensitivity_decision".into()),
        },
        ScopeFacts {
            row_count: got.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
