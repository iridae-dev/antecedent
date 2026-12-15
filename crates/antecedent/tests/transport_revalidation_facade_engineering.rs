//! Engineering tests of the surface `transport_revalidation_facade.rs` covers. `transport_revalidation_facade.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent::analysis::composition_verification::{
    CalibrationDeclaration, CalibrationState, Revalidation, SupportStanding, TrustStanding,
    consume_composition_verification_artifact,
};
use antecedent::analysis::transport_revalidation::{
    DETAIL_DUPLICATE_CLAIM, DETAIL_SOURCE_UNDECLARED, DETAIL_TARGET_MISMATCH, SceneCalibration,
    SceneClaim, SceneClaimKind, SceneTarget, TransportClaimState, TransportReason, TransportScene,
    TransportSceneBuilder, claim_node_key, revalidate, transported_claim_standing,
};
use antecedent::analysis::{TransportDeclaration, TransportedResponse, TransportedRoute};
use antecedent_contract::ProviderTrust;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{SemanticDigest, SupportStatus};

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn quantity(variable: &str, population: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: population.into(),
        regime_id: "contrast".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn response(variable: &str, source: &str, target: &str, value: f64) -> TransportedResponse {
    let declaration = transport_declaration(variable, source, target);
    TransportedResponse::declared_point(vec![quantity(variable, target)], vec![value], &declaration)
        .unwrap()
}

fn transport_declaration(variable: &str, source: &str, target: &str) -> TransportDeclaration {
    TransportDeclaration {
        route: TransportedRoute::Declared,
        source_identity: format!("transport:{variable}:{source}"),
        source_populations: vec![source.into()],
        target_population: target.into(),
        transport_identities: vec!["diagram-1".into()],
        assumptions: vec!["selection acts on age only".into()],
        support: SupportStatus::Extrapolative,
        uncalibrated_standard_error: None,
        provider_id: "transport-provider".into(),
        snapshot_id: format!("snapshot:{variable}"),
        causal_contract_id: "contract-1".into(),
    }
}

#[test]
fn fa7_revalidation_separates_coordinate_and_value() {
    use antecedent::analysis::transport_revalidation::response_coordinate;
    let mut cases = Vec::new();
    for bits in 0..8 {
        let target = if bits & 1 == 0 { "clinic_b" } else { "clinic_c" };
        let mut q = vec![quantity("x", target), quantity("y", target)];
        let mut values = vec![0.25, 0.75];
        if bits & 2 != 0 {
            q.reverse();
        }
        if bits & 4 != 0 {
            values.reverse();
        }
        let r = TransportedResponse::declared_point(
            q,
            values,
            &transport_declaration("x", "trial", target),
        )
        .unwrap();
        let scene = TransportSceneBuilder::new(target, digest(1))
            .source("trial", digest(2))
            .transported("x", &r, SceneCalibration::PointOnly, TrustStanding::NotApplicable)
            .build()
            .unwrap();
        cases.push((bits, response_coordinate(&r).unwrap(), scene.claims[0].identity));
    }
    for (a, x, u) in &cases {
        for (b, y, v) in &cases {
            assert_eq!(a & 3 == b & 3, x == y);
            assert_eq!(a == b, u == v);
        }
    }
}

/// Two transported claims (one per source population) and a decision resting on both.
fn scene(
    target_data: u8,
    trial_evidence: u8,
    calibration_at: Option<SemanticDigest>,
) -> TransportScene {
    let builder = TransportSceneBuilder::new("clinic_b", digest(target_data))
        .source("trial", digest(trial_evidence))
        .source("registry", digest(20));
    let held = calibration_at.map_or(SceneCalibration::PointOnly, |established_at_target| {
        SceneCalibration::Held { record: digest(77), established_at_target }
    });
    builder
        .transported(
            "effect_trial",
            &response("effect", "trial", "clinic_b", 2.0),
            held,
            TrustStanding::NotApplicable,
        )
        .transported(
            "effect_registry",
            &response("effect_r", "registry", "clinic_b", 1.5),
            SceneCalibration::PointOnly,
            TrustStanding::NotApplicable,
        )
        .decision("treat_or_wait", digest(40), digest(41), &["effect_trial", "effect_registry"])
        .build()
        .unwrap()
}

fn class(
    report: &antecedent::analysis::transport_revalidation::TransportRevalidationReport,
    key: &str,
) -> Revalidation {
    report.claim(key).unwrap().class
}

#[test]
fn an_unchanged_scene_is_still_valid_and_its_classification_replays_from_bytes() {
    let first = scene(1, 10, None);
    let report = revalidate(Some(&first), &scene(1, 10, None), &BTreeMap::new()).unwrap();
    for key in ["effect_trial", "effect_registry", "treat_or_wait"] {
        assert_eq!(class(&report, key), Revalidation::StillValid, "{key}");
        assert!(report.claim(key).unwrap().reasons.is_empty());
        assert!(report.require_valid(key).is_ok());
    }
    let inspection = report.inspect();
    assert_eq!(inspection.claims.len(), 3);
    assert!(inspection.claims.iter().all(|c| c.class == "still_valid" && c.reasons.is_empty()));
    assert!(inspection.removed.is_empty());

    // The same graphs sealed as `composition_verification_v1`: a fresh consumer replays.
    let bytes = report.export("transport-revalidation").unwrap();
    let consumed =
        consume_composition_verification_artifact(&bytes, Some(report.verification().identity()))
            .unwrap();
    assert_eq!(
        consumed.revalidation().claim(&claim_node_key("effect_trial")).unwrap().class,
        Revalidation::StillValid
    );
    // A first observation (nothing earlier) classifies the same scene the same way.
    let first_report = revalidate(None, &first, &BTreeMap::new()).unwrap();
    assert_eq!(class(&first_report, "treat_or_wait"), Revalidation::StillValid);
}

#[test]
fn a_calibration_record_is_never_inherited_by_another_target() {
    let trial = response("effect", "trial", "clinic_b", 2.0);
    let own_standing = transported_claim_standing(
        &trial,
        CalibrationDeclaration::PointOnly,
        Some(ProviderTrust::ExactRequestVerified),
    )
    .unwrap();
    assert_eq!(own_standing.calibration, CalibrationDeclaration::PointOnly);
    assert_eq!(own_standing.trust, TrustStanding::Held);
    assert_ne!(own_standing.calibration, CalibrationDeclaration::Required);
    // A record established at the target of the earlier scene.
    let builder_before = TransportSceneBuilder::new("clinic_b", digest(1));
    let own_target = builder_before.target_identity();
    let before = scene(1, 10, Some(own_target));
    let held =
        revalidate(Some(&before), &scene(1, 10, Some(own_target)), &BTreeMap::new()).unwrap();
    assert_eq!(class(&held, "effect_trial"), Revalidation::StillValid);
    assert!(!held.claim("effect_trial").unwrap().calibration_withdrawn());

    // The target's data changed: the claim now answers another target, and the record
    // still names the earlier one.
    let after = scene(2, 10, Some(own_target));
    let report = revalidate(Some(&before), &after, &BTreeMap::new()).unwrap();
    let claim = report.claim("effect_trial").unwrap();
    assert_eq!(claim.class, Revalidation::Withdrawn);
    assert!(claim.reasons.contains(&TransportReason::CalibrationFromAnotherTarget));
    assert!(claim.calibration_withdrawn());
    // The lost record is carried as a withdrawn calibration, which never refuses by itself;
    // the claim is refused only because the target data changed and it must be recomputed.
    let refusal = report.require_valid("effect_trial").unwrap_err();
    assert_eq!(refusal.code, "claim_revalidation_required");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::composition_verification::RECOMPUTE_REQUIRED
    );
    // A point-only claim of the same scene is recomputed, not withdrawn: it states no
    // guarantee to lose.
    assert_eq!(class(&report, "effect_registry"), Revalidation::Recompute);

    let inspection = report.inspect();
    let effect = inspection.claims.iter().find(|c| c.key == "effect_trial").unwrap();
    assert!(effect.calibration_withdrawn);
    assert!(effect.reasons.contains(&"calibration_from_another_target"));
    assert_eq!(claim.calibration, CalibrationState::Lost);
    assert_eq!(
        report.claim("effect_registry").unwrap().calibration,
        CalibrationState::NotApplicable
    );
    assert_eq!(report.claim("treat_or_wait").unwrap().calibration, CalibrationState::NotApplicable);
    let bytes = report.export("moved-calibration").unwrap();
    let consumed =
        consume_composition_verification_artifact(&bytes, Some(report.verification().identity()))
            .unwrap();
    let replayed = consumed.revalidation().claim(&claim_node_key("effect_trial")).unwrap();
    assert_eq!(replayed.class, Revalidation::Withdrawn);
    assert_eq!(replayed.calibration.state, CalibrationState::Lost);
    assert_ne!(replayed.calibration.state, CalibrationState::Held);
}

#[test]
fn an_unsupported_target_withdraws_every_transported_claim() {
    let before = scene(1, 10, None);
    let builder = TransportSceneBuilder::new("clinic_b", digest(1))
        .target_support(SupportStanding::Unsupported { coordinates: vec!["age".into()] })
        .source("trial", digest(10))
        .source("registry", digest(20))
        .transported(
            "effect_trial",
            &response("effect", "trial", "clinic_b", 2.0),
            SceneCalibration::PointOnly,
            TrustStanding::NotApplicable,
        );
    let after = builder.build().unwrap();
    let report = revalidate(Some(&before), &after, &BTreeMap::new()).unwrap();
    let claim = report.claim("effect_trial").unwrap();
    assert_eq!(claim.class, Revalidation::Withdrawn);
    assert!(claim.reasons.iter().any(|r| matches!(r, TransportReason::TargetUnsupported { .. })));
    // The claims the later scene dropped are reported as removed.
    assert_eq!(
        report.revalidation().removed(),
        &["effect_registry".to_owned(), "treat_or_wait".to_owned()]
    );
    assert_ne!(claim.calibration, CalibrationState::Held);
    let bytes = report.export("unsupported-target").unwrap();
    let consumed =
        consume_composition_verification_artifact(&bytes, Some(report.verification().identity()))
            .unwrap();
    assert_eq!(
        consumed.revalidation().claim(&claim_node_key("effect_trial")).unwrap().class,
        Revalidation::Withdrawn
    );
}

#[test]
fn a_refused_observation_leaves_the_state_unchanged() {
    let mut state = TransportClaimState::new();
    let first = scene(1, 10, None);
    state.observe(first.clone(), &BTreeMap::new()).unwrap();
    assert_eq!(state.scene(), Some(&first));

    // A scene whose decision rests on a claim it does not declare does not build.
    let mut broken = scene(1, 11, None);
    let mut ghost =
        SceneClaim::new("ghost_decision", SceneClaimKind::Decision, digest(5), digest(6));
    ghost.rests_on = vec!["not_declared".into()];
    broken.claims.push(ghost);
    let error = state.observe(broken, &BTreeMap::new()).unwrap_err();
    assert_eq!(
        error.detail,
        antecedent_core::reason_details::transport_revalidation::SCENE_INVALID
    );
    assert_eq!(state.scene(), Some(&first));

    // A good scene advances the state.
    let next = scene(1, 11, None);
    let report = state.observe(next.clone(), &BTreeMap::new()).unwrap();
    assert_eq!(class(&report, "effect_trial"), Revalidation::Recompute);
    assert_eq!(state.scene(), Some(&next));
}

#[test]
fn the_builder_refuses_what_a_scene_cannot_state() {
    // A claim about another target is not revalidated against this one.
    let error = TransportSceneBuilder::new("clinic_b", digest(1))
        .source("trial", digest(10))
        .transported(
            "elsewhere",
            &response("effect", "trial", "clinic_c", 2.0),
            SceneCalibration::PointOnly,
            TrustStanding::NotApplicable,
        )
        .build()
        .unwrap_err();
    assert_eq!(error.detail, DETAIL_TARGET_MISMATCH);
    assert_eq!(error.code, "quantity_semantics_mismatch");

    // A claim counting a source population the scene does not declare.
    let error = TransportSceneBuilder::new("clinic_b", digest(1))
        .transported(
            "orphan",
            &response("effect", "trial", "clinic_b", 2.0),
            SceneCalibration::PointOnly,
            TrustStanding::NotApplicable,
        )
        .build()
        .unwrap_err();
    assert_eq!(error.detail, DETAIL_SOURCE_UNDECLARED);

    // A repeated key.
    let error = TransportSceneBuilder::new("clinic_b", digest(1))
        .source("trial", digest(10))
        .transported(
            "effect",
            &response("effect", "trial", "clinic_b", 2.0),
            SceneCalibration::PointOnly,
            TrustStanding::NotApplicable,
        )
        .transported(
            "effect",
            &response("effect", "trial", "clinic_b", 3.0),
            SceneCalibration::PointOnly,
            TrustStanding::NotApplicable,
        )
        .build()
        .unwrap_err();
    assert_eq!(error.detail, DETAIL_DUPLICATE_CLAIM);
}

#[test]
fn the_scene_identity_follows_the_response_value_at_an_unchanged_shape() {
    let build = |value: f64| {
        TransportSceneBuilder::new("clinic_b", digest(1))
            .source("trial", digest(10))
            .transported(
                "effect",
                &response("effect", "trial", "clinic_b", value),
                SceneCalibration::PointOnly,
                TrustStanding::NotApplicable,
            )
            .build()
            .unwrap()
    };
    let a = build(2.0);
    let b = build(2.5);
    assert_ne!(a.claims[0].identity, b.claims[0].identity);
    // Target, quantity and structure are unchanged: only the claim's own numbers moved.
    assert_eq!(a.claims[0].quantity, b.claims[0].quantity);
    assert_eq!(a.claims[0].structure, b.claims[0].structure);
    let report = revalidate(Some(&a), &b, &BTreeMap::new()).unwrap();
    assert_eq!(class(&report, "effect"), Revalidation::Recompute);
    let target: &SceneTarget = &a.target;
    assert_eq!(target.identity, b.target.identity);
}
