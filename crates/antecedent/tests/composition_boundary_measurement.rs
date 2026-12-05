//! The supported input decision matches the four-draw law.
//!
//! `x0 = [1, 2, 3, 2]` has mean 2 and `x1 = [4, 0, 2, 6]` has mean 3.
//! The expected maximum is `(4 + 2 + 3 + 6) / 4 = 3.75`, so the value of
//! perfect information is `3.75 - 3 = 0.75`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::input_decision_programs::compile_supported_input_decision;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::composition_boundary::{
    DecisionInput, NativeExecutionRecord, SupportPolicy, TrustEvidence, TrustRequirement,
};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn q(regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn law(columns: &[(ScientificQuantity, Vec<f64>)], supported: Vec<bool>) -> DistributionArtifact {
    let quantities: Vec<ScientificQuantity> = columns.iter().map(|(q, _)| q.clone()).collect();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &quantities,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "study-snap-n".into(),
            provider_id: "engine".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "snap-n".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .unwrap();
    let rows = columns[0].1.len();
    let mut draws = Vec::with_capacity(rows * columns.len());
    for row in 0..rows {
        for (_, values) in columns {
            draws.push(values[row]);
        }
    }
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows, columns.len()],
            weights: None,
            supported: Some(supported),
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::NativeSupported,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .unwrap()
}

fn action(id: &str, regime: &str) -> DecisionAction {
    DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![q(regime)],
        utility: UtilityExpr::Input(0),
    }
}

#[doc = "antecedent-measurement-group 2137 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.supported_input_decision composition_boundary.1 cov.boundary.not_applicable.frequentist.none.l95.boundary_matches_the_four_draw_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn boundary_matches_the_four_draw_law() {
    let declared = law(
        &[
            (q("do(a=0)"), vec![1.0, 2.0, 3.0, 2.0]),
            (q("do(a=1)"), vec![4.0, 0.0, 2.0, 6.0]),
            (q("do(a=2)"), vec![0.0; 4]),
        ],
        vec![true, true, false],
    );
    let input = DecisionInput::from_distribution_artifact(
        "native",
        &declared,
        &TrustEvidence::NativeExecution(NativeExecutionRecord {
            execution_id: "exec-1".into(),
            provider_id: "engine".into(),
            snapshot_id: "snap-n".into(),
        }),
        TrustRequirement::Native,
    )
    .unwrap();
    let contract = DecisionContract {
        actions: vec![
            action("wait", "do(a=0)"),
            action("treat", "do(a=1)"),
            action("extend", "do(a=2)"),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    };
    let ctx = ExecutionContext::for_tests(7);
    let decided = compile_supported_input_decision(
        contract,
        vec![input],
        SupportPolicy::compare_supported(),
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let got = vec![
        decided.outcomes[0].expected_utility,
        decided.outcomes[1].expected_utility,
        decided.evpi.unwrap(),
    ];
    let want = [2.0, 3.0, 0.75];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?}");
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "boundary_matches_the_four_draw_law",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "propagation_chain.supported_input_decision")
    .for_product("composition_boundary.1");
    tally.bind_validation(
        &Construction {
            query: "Boundary".into(),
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
            unit: Some("capability\tpropagation_chain.supported_input_decision".into()),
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
