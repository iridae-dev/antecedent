//! Facade truth for the composition boundary, bundle verifiers and language-parity units.
//!
//! * `propagation_chain.supported_input_decision`: the compiled supported-input decision over mean grids, with the
//!   affine utility `2x - 1`. Means 1, 3, 4 give utilities 1, 5, 7; weak overlap not admitted
//!   leaves the middle action out and extend wins at 7, admitting it scores all three; actions
//!   answered by two grids compare by the hand values 3, 2, 0 and are attributed to their grid.
//! * `propagation_chain.composition_verifiers`: a bundle of four equally likely joint draws is consumed
//!   independently and reads `risky = E[p q] = 2`, `safe = max(3, 0) = 3`, mean of `p` over the
//!   four rows `(1 + 3 + 2 + 0) / 4`; an external mean claim `E[Y | do(a)] = 1 + 2a` exported
//!   through `mean_decision_bytes` reads `wait = 1`, `treat = 9`.
//! * `propagation_chain.loaded_joint_moments`: the Python-built enumerated law of aligned draws (0, 0) and
//!   (1, 2), read under an identity written from constants, reports means (1/2, 1), covariance
//!   1/2 and `E[XY] = 1`, and refuses a changed semantic ID or distribution meaning.
//!
//! These routes return plain data without a unit id, so each test declares the unit it
//! executes and asserts about.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::composition::{
    BundleBuilder, ClaimLabel, FACT_LAW, LAW_JOINT, SuppliedSources, consume, export_bundle,
    mean_decision_bytes_in,
};
use antecedent::analysis::input_decision_programs::compile_supported_input_decision;
use antecedent::analysis::joint_law_propagation::published_loaded_joint_moments;
use antecedent::design::composition_boundary::{
    ActionStatus, CoordinateIssue, DecisionInput, SupportPolicy, SupportedVerdict, TrustEvidence,
    TrustRequirement,
};
use antecedent_contract::{
    CheckedCausalContract, DistributionMeaning, ExternalCapability, ExternalResponse,
    ExternalResult, ExternalResultHeader, ExternalScientificObject, ExternalTrustState,
    ExternalUncertaintyMeaning, LawProviderContract, ProviderObjectIdentity, QuantityRole,
    ScientificQuantity, bind_external_result,
};
use antecedent_core::{ExecutionContext, IdentificationStatus, SupportStatus};
use antecedent_design::composition_boundary::UnsupportedReason;
use antecedent_design::decision_artifact::{DecisionContractArtifact, DecisionResultArtifact};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::{MeanEstimate, MeanSource, Verdict, evaluate_contract};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::external_claim_artifact::ExternalClaimArtifact;
use antecedent_io::quantity_wire::DistributionMeaningWire;
use antecedent_test_support::{conformance_dir, read_fixture_bytes};

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-12, "{a} vs {b}");
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(31)
}

// ------------------------------------------------------------------ propagation_chain.supported_input_decision

fn q(regime: &str, functional: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn mean_input(id: &str, coordinates: &[(&str, f64)], statuses: &[SupportStatus]) -> DecisionInput {
    DecisionInput::from_mean_source(
        id,
        MeanSource {
            coordinates: coordinates.iter().map(|(regime, _)| q(regime, "mean")).collect(),
            means: coordinates.iter().map(|(_, mean)| *mean).collect(),
            provider_id: "lab".into(),
            snapshot_id: format!("snap-{id}"),
            causal_contract_id: "checked-contract".into(),
            rng_id: "none:mean_grid".into(),
            estimate: MeanEstimate::Frequentist,
        },
        statuses,
        &TrustEvidence::External(ExternalTrustState::ExternallyAttested { attestor: "lab".into() }),
        TrustRequirement::Unrestricted,
    )
    .unwrap()
}

/// `2 * x0 - 1`.
fn affine() -> UtilityExpr {
    UtilityExpr::difference(
        UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(2.0)),
        UtilityExpr::Const(1.0),
    )
}

fn boundary_contract() -> DecisionContract {
    let action = |id: &str, regime: &str| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![q(regime, "mean")],
        utility: affine(),
    };
    DecisionContract {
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
    }
}

fn decide(
    inputs: Vec<DecisionInput>,
    policy: SupportPolicy,
) -> antecedent::design::composition_boundary::SupportedDecision {
    compile_supported_input_decision(boundary_contract(), inputs, policy, &ctx())
        .unwrap()
        .execute(&ctx())
        .unwrap()
}

#[test]
fn facade_support_policy_decides_which_hand_utilities_are_compared() {
    antecedent::evidence_unit!("capability", "propagation_chain.supported_input_decision");
    let statuses = [SupportStatus::Supported, SupportStatus::WeakOverlap, SupportStatus::Supported];
    let grid =
        || mean_input("grid", &[("do(a=0)", 1.0), ("do(a=1)", 3.0), ("do(a=2)", 4.0)], &statuses);

    let strict = decide(vec![grid()], SupportPolicy::compare_supported());
    assert_eq!(strict.outcomes.len(), 2);
    near(strict.outcomes[0].expected_utility, 1.0);
    near(strict.outcomes[1].expected_utility, 7.0);
    assert_eq!(
        strict.verdict,
        SupportedVerdict::Compared(Verdict::UniquelyOptimal("extend".into()))
    );
    assert!(matches!(strict.dispositions[1].status, ActionStatus::Unsupported { .. }));

    let mut policy = SupportPolicy::compare_supported();
    policy.weakest_support = SupportStatus::WeakOverlap;
    let lenient = decide(vec![grid()], policy);
    assert_eq!(lenient.outcomes.len(), 3);
    for (got, want) in lenient.outcomes.iter().zip([1.0, 5.0, 7.0]) {
        near(got.expected_utility, want);
    }
    assert_eq!(
        lenient.verdict,
        SupportedVerdict::Compared(Verdict::UniquelyOptimal("extend".into()))
    );
}

#[test]
fn facade_actions_answered_by_different_grids_compare_by_their_hand_values() {
    antecedent::evidence_unit!("capability", "propagation_chain.composition_multi_source");
    antecedent::evidence_unit!("capability", "propagation_chain.supported_input_decision");
    let first = mean_input(
        "first",
        &[("do(a=0)", 2.0), ("do(a=2)", 0.5)],
        &[SupportStatus::Supported, SupportStatus::Supported],
    );
    let second = mean_input("second", &[("do(a=1)", 1.5)], &[SupportStatus::Supported]);
    let decision = decide(vec![first.clone(), second], SupportPolicy::compare_supported());
    assert_eq!(
        decision.verdict,
        SupportedVerdict::Compared(Verdict::UniquelyOptimal("wait".into()))
    );
    for (got, want) in decision.outcomes.iter().zip([3.0, 2.0, 0.0]) {
        near(got.expected_utility, want);
    }
    assert_eq!(decision.dispositions[0].input_id.as_deref(), Some("first"));
    assert_eq!(decision.dispositions[1].input_id.as_deref(), Some("second"));
    assert_eq!(decision.dispositions[2].input_id.as_deref(), Some("first"));

    // Without the second grid the treat coordinate is missing: that action alone is unsupported.
    let alone = decide(vec![first], SupportPolicy::compare_supported());
    assert_eq!(alone.outcomes.len(), 2);
    assert_eq!(
        alone.dispositions[1].status,
        ActionStatus::Unsupported {
            reasons: vec![UnsupportedReason {
                input_id: "first".into(),
                coordinate: 0,
                issue: CoordinateIssue::NotInSource,
            }],
        }
    );
    assert_eq!(alone.verdict, SupportedVerdict::Compared(Verdict::UniquelyOptimal("wait".into())));
}

// ----------------------------------------------------------------- propagation_chain.composition_verifiers

fn outcome(variable: &str, regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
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

fn joint_columns() -> Vec<ScientificQuantity> {
    vec![outcome("p", "do(a=1)"), outcome("q", "do(a=1)"), outcome("safe", "do(a=0)")]
}

fn joint_source() -> DistributionArtifact {
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &joint_columns(),
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "enumerated".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration-1".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .unwrap();
    let p = [1.0, 3.0, 2.0, 0.0];
    let qs = [4.0, 0.0, 2.0, 6.0];
    let mut draws = Vec::new();
    for i in 0..4 {
        draws.extend([p[i], qs[i], 3.0]);
    }
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [4, 3],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .unwrap()
}

fn joint_contract() -> DecisionContract {
    let cols = joint_columns();
    DecisionContract {
        actions: vec![
            DecisionAction {
                id: "risky".into(),
                kind: ActionKind::Intervention,
                inputs: vec![cols[0].clone(), cols[1].clone()],
                utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(1)),
            },
            DecisionAction {
                id: "safe".into(),
                kind: ActionKind::Policy,
                inputs: vec![cols[2].clone()],
                utility: UtilityExpr::maximum(UtilityExpr::Input(0), UtilityExpr::Const(0.0)),
            },
        ],
        utility_units: "units".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

fn claim_quantity(dose: u32) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "schema:y".into(),
        variable_name: "Y".into(),
        role: QuantityRole::Outcome,
        units: "mmHg".into(),
        population_id: "target".into(),
        regime_id: format!("do(a={dose})"),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn claim() -> ExternalClaimArtifact {
    let quantities: Vec<ScientificQuantity> = (0..3).map(claim_quantity).collect();
    let object = ExternalScientificObject::Law(LawProviderContract {
        identity: ProviderObjectIdentity {
            provider_id: "lab".into(),
            object_id: "curve".into(),
            version_id: "v3".into(),
            snapshot_id: "snap-9".into(),
            request_id: "req-1".into(),
        },
        quantities: quantities.clone(),
        meaning: DistributionMeaning::InterventionalPredictive,
        capabilities: vec![ExternalCapability::Mean],
    });
    let contract = CheckedCausalContract {
        graph_id: "graph-1".into(),
        identification: IdentificationStatus::NonparametricallyIdentified,
        estimand: quantities.clone(),
        accepted_meanings: vec![DistributionMeaning::InterventionalPredictive],
        required_evidence_ids: vec!["factor:z".into()],
        required_assumption_ids: vec!["ignorability".into()],
        equivalences: vec![],
    };
    let response = ExternalResponse {
        header: ExternalResultHeader {
            object,
            graph_id: "graph-1".into(),
            quantities,
            evidence_ids: vec!["factor:z".into()],
            assumption_ids: vec!["ignorability".into()],
            trust: ExternalTrustState::ExternallyAttested { attestor: "lab".into() },
        },
        values: vec![1.0, 3.0, 5.0],
        uncertainty: ExternalUncertaintyMeaning::None,
        point_support: Some(vec![
            SupportStatus::Supported,
            SupportStatus::Supported,
            SupportStatus::Supported,
        ]),
    };
    let bound = bind_external_result(&contract, &ExternalResult::Response(response)).unwrap();
    ExternalClaimArtifact::from_bound_claim(&bound, "checked-contract").unwrap()
}

fn mean_contract() -> DecisionContract {
    let action = |id: &str, dose: u32| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![claim_quantity(dose)],
        utility: affine(),
    };
    DecisionContract {
        actions: vec![action("wait", 0), action("treat", 2)],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

#[test]
fn facade_bundle_verifiers_read_the_hand_computed_joint_and_mean_decisions() {
    antecedent::evidence_unit!("capability", "propagation_chain.composition_verifiers");
    // Joint decision: every node verifies from its decoded artifact.
    let source = joint_source();
    let result = evaluate_contract(&joint_contract(), &source).unwrap();
    let mut builder = BundleBuilder::new();
    builder
        .add_detected_artifact(
            Some("contract"),
            &DecisionContractArtifact::new(joint_contract()).unwrap().to_bytes("contract").unwrap(),
        )
        .unwrap();
    builder
        .add_detected_artifact(Some("distribution"), &source.to_bytes("distribution").unwrap())
        .unwrap();
    builder
        .add_detected_artifact(
            Some("result"),
            &DecisionResultArtifact::new(result, &source).to_bytes("result").unwrap(),
        )
        .unwrap();
    builder.connect("distribution", "result").unwrap();
    builder.connect("contract", "result").unwrap();
    let bundle = builder.build().unwrap();
    let bytes = export_bundle(&bundle, "composed").unwrap();
    let consumed = consume(&bytes, bundle.identity(), &SuppliedSources::default()).unwrap();
    consumed.require_verified().unwrap();
    near(consumed.value("result", "risky.expected_utility").unwrap(), 2.0);
    near(consumed.value("result", "safe.expected_utility").unwrap(), 3.0);
    near(consumed.value("distribution", "n_draws").unwrap(), 4.0);
    // The mean of p over the four rows: (1 + 3 + 2 + 0) / 4.
    near(consumed.value("distribution", "mean.0").unwrap(), 1.5);
    assert_eq!(consumed.node("result").unwrap().claim_label, Some(ClaimLabel::JointDraw));
    assert_eq!(
        consumed.node("distribution").unwrap().facts.get(FACT_LAW).map(String::as_str),
        Some(LAW_JOINT)
    );

    // External mean decision exported through the facade helper: E[Y | do(a)] = 1 + 2a gives
    // wait = 2 * 1 - 1 = 1 and treat = 2 * 5 - 1 = 9.
    let attested = claim();
    let result_bytes = mean_decision_bytes_in(
        &mean_contract(),
        &attested.to_bytes("claim").unwrap(),
        "mean-result",
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap();
    let mut mean_builder = BundleBuilder::new();
    mean_builder
        .add_detected_artifact(Some("claim"), &attested.to_bytes("claim").unwrap())
        .unwrap();
    mean_builder
        .add_detected_artifact(
            Some("contract"),
            &DecisionContractArtifact::new(mean_contract()).unwrap().to_bytes("c").unwrap(),
        )
        .unwrap();
    mean_builder.add_detected_artifact(Some("result"), &result_bytes).unwrap();
    mean_builder.connect("claim", "result").unwrap();
    mean_builder.connect("contract", "result").unwrap();
    let mean_bundle = mean_builder.build().unwrap();
    let mean_bytes = export_bundle(&mean_bundle, "mean").unwrap();
    let mean = consume(&mean_bytes, mean_bundle.identity(), &SuppliedSources::default()).unwrap();
    mean.require_verified().unwrap();
    near(mean.value("result", "wait.expected_utility").unwrap(), 1.0);
    near(mean.value("result", "treat.expected_utility").unwrap(), 9.0);
    assert_eq!(mean.node("result").unwrap().claim_label, Some(ClaimLabel::PointOnlyAttested));
}

// ------------------------------------------------------------ propagation_chain.loaded_joint_moments

fn parity_identity(
    meaning: DistributionMeaningWire,
    alignment: DrawAlignment,
    second: &str,
) -> DistributionIdentity {
    let quantities: Vec<ScientificQuantity> = ["x", second]
        .iter()
        .map(|name| ScientificQuantity {
            variable_id: (*name).into(),
            variable_name: (*name).into(),
            role: QuantityRole::Outcome,
            units: "units".into(),
            population_id: "target".into(),
            regime_id: "do(a=1)".into(),
            horizon: 0,
            functional_id: "outcome".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        })
        .collect();
    DistributionIdentity::new(
        meaning,
        &quantities,
        alignment,
        DistributionProvenance {
            source_id: "enumerated-law".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "law-snapshot".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .unwrap()
}

fn expected_identity() -> DistributionIdentity {
    parity_identity(DistributionMeaningWire::InterventionalPredictive, DrawAlignment::Joint, "y")
}

fn rust_built_law() -> DistributionArtifact {
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity: expected_identity(),
            axes: ["draw".into(), "quantity".into()],
            shape: [2, 2],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        vec![0.0, 0.0, 1.0, 2.0],
    )
    .unwrap()
}

#[test]
fn facade_python_built_joint_law_reports_the_enumerated_moments_and_refuses_a_changed_identity() {
    antecedent::evidence_unit!("capability", "propagation_chain.loaded_joint_moments");
    let python = read_fixture_bytes(
        &conformance_dir("cross_surface"),
        "py_joint_law.bin",
        "run `python python/tests/generate_cross_surface_fixtures.py` from the repo root",
    );
    // Means (1/2, 1), covariance 1/2 and E[XY] = 1 of the two equally weighted draws.
    let python_moments =
        published_loaded_joint_moments(&python, &expected_identity(), &ctx()).unwrap();
    for (got, want) in python_moments.iter().zip([0.5, 1.0, 0.5, 1.0]) {
        near(*got, want);
    }
    // The Rust-built twin reports the same moments under the same identity.
    let rust = rust_built_law().to_bytes("joint-law").unwrap();
    let rust_moments = published_loaded_joint_moments(&rust, &expected_identity(), &ctx()).unwrap();
    assert_eq!(rust_moments.map(f64::to_bits), python_moments.map(f64::to_bits));

    // A changed semantic ID or a wrong distribution meaning refuses with the shared detail.
    for changed in [
        parity_identity(
            DistributionMeaningWire::InterventionalPredictive,
            DrawAlignment::Joint,
            "z",
        ),
        parity_identity(DistributionMeaningWire::Bootstrap, DrawAlignment::Joint, "y"),
    ] {
        let error = published_loaded_joint_moments(&python, &changed, &ctx()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains(antecedent_core::reason_details::aligned_joint_draws::IDENTITY_EXPECTED),
            "{error}"
        );
    }
}
