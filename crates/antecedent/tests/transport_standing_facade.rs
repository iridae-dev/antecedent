//! Transported claims carry the standing their provenance states into the composition graph.
//!
//! A transported response is a point (or a transported law) carried under a declared premise.
//! Its node states support (the receipt's label), provider trust (the route's provenance) and an
//! uncertainty guarantee (a point unless a record established at exactly this target and
//! quantity is declared). A moved standing is a change the verification sees even when the
//! claim's numbers are untouched.
//!
//! Oracles (hand-classified):
//!
//! - a library route has no provider (trust not applicable); a declared route holds the trust
//!   level its provider was verified at, and states none as undeclared, which is not support;
//! - nothing moved: every claim is `still_valid`;
//! - one claim's trust held then withdrawn: that claim is `withdrawn` for provider trust, its
//!   sibling stays `still_valid`;
//! - one claim's calibration record replaced at the same target: that claim `recompute`s, its
//!   sibling stays `still_valid`;
//! - a record established at the earlier target while the claim now answers another target:
//!   `withdrawn` for calibration, the point value untouched, and a heir of that record is
//!   refused the record it inherited.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use std::sync::Arc;

use antecedent::analysis::composition_verification::{
    CalibrationDeclaration, CalibrationState, CompositionGraph, CompositionVerification, NodeKind,
    Revalidation, SupportStanding, TrustStanding, WithdrawalKind,
    consume_composition_verification_artifact,
};
use antecedent::analysis::transport_revalidation::{
    DETAIL_TRUST_NOT_APPLICABLE, SceneCalibration, TransportReason, TransportSceneBuilder,
    provenance_trust, response_coordinate, response_support, revalidate, transported_claim_node,
    transported_claim_standing,
};
use antecedent::analysis::transported_measurement::{
    ErrorParameter, InvarianceDeclaration, PopulationErrorStructure,
    TransportedMeasurementEstimate, transport_measurement_estimate, verify_measurement_transport,
};
use antecedent::analysis::transported_mechanism::{
    DETAIL_SELECTION_INTO_MECHANISM, MechanismTransportDeclaration, verify_mechanism_transport,
};
use antecedent::analysis::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismRefit, MechanismSource,
    StudyBuilder, TransportDeclaration, TransportedRefusal, TransportedResponse, TransportedRoute,
};
use antecedent::{MeasurementAnalysisBinding, MeasurementInput};
use antecedent_contract::{
    ExternalCapability, ExternalPosteriorKind, ExternalScientificObject, ExternalTrustState,
    MechanismDeclaration, MechanismOriginKind, PosteriorProviderContract, ProviderObjectIdentity,
    ProviderTrust, QuantityRole, ScientificQuantity,
};
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, PosteriorReference, RepresentationVersion,
};
use antecedent_core::{CausalRng, ExecutionContext, SemanticDigest, SupportStatus};
use antecedent_model::compile::MechanismSlot;
use antecedent_model::compose::{
    ContrastArm, Domain, MeanContrast, MechanismUncertainty, ParameterTerm,
    SelectionNodeDeclaration, UncertaintyMeaning,
};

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

fn declared_response(
    route: TransportedRoute,
    support: SupportStatus,
    points: &[(&str, f64)],
    source: &str,
    target: &str,
) -> Result<TransportedResponse, TransportedRefusal> {
    let declaration = TransportDeclaration {
        route,
        source_identity: format!("transport:{}:{source}", points[0].0),
        source_populations: vec![source.into()],
        target_population: target.into(),
        transport_identities: vec!["diagram-1".into()],
        assumptions: vec!["selection acts on age only".into()],
        support,
        uncalibrated_standard_error: None,
        provider_id: "transport-provider".into(),
        snapshot_id: format!("snapshot:{}", points[0].0),
        causal_contract_id: "contract-1".into(),
    };
    let coordinates = points.iter().map(|(variable, _)| quantity(variable, target)).collect();
    let means = points.iter().map(|(_, value)| *value).collect();
    TransportedResponse::declared_point(coordinates, means, &declaration)
}

fn response(variable: &str, source: &str, target: &str, value: f64) -> TransportedResponse {
    declared_response(
        TransportedRoute::Declared,
        SupportStatus::Extrapolative,
        &[(variable, value)],
        source,
        target,
    )
    .unwrap()
}

fn response_labelled(support: SupportStatus, variables: &[&str]) -> TransportedResponse {
    let points: Vec<(&str, f64)> =
        variables.iter().copied().map(|variable| (variable, 1.0)).collect();
    declared_response(TransportedRoute::Declared, support, &points, "trial", "clinic_b").unwrap()
}

fn labelled_refusal(support: SupportStatus) -> TransportedRefusal {
    declared_response(TransportedRoute::Declared, support, &[("effect", 1.0)], "trial", "clinic_b")
        .unwrap_err()
}

const VERIFIED: Option<ProviderTrust> = Some(ProviderTrust::ExactRequestVerified);

#[test]
fn provenance_states_trust_and_never_assumes_it() {
    // A library route has no provider whose trust could hold or be withdrawn.
    assert_eq!(
        provenance_trust(TransportedRoute::Policy, None).unwrap(),
        TrustStanding::NotApplicable
    );
    assert_eq!(
        provenance_trust(TransportedRoute::CohortEffect, None).unwrap(),
        TrustStanding::NotApplicable
    );
    // A declared route holds the level its provider was verified at.
    assert_eq!(
        provenance_trust(TransportedRoute::Declared, VERIFIED).unwrap(),
        TrustStanding::Held
    );
    assert_eq!(
        provenance_trust(TransportedRoute::Declared, Some(ProviderTrust::Unverified)).unwrap(),
        TrustStanding::Withdrawn
    );
    // A declared route that states no level is not trusted by default.
    assert_eq!(
        provenance_trust(TransportedRoute::Declared, None).unwrap(),
        TrustStanding::Undeclared
    );

    // A provider level for a library route is refused: nothing it could describe.
    let refusal = provenance_trust(TransportedRoute::Policy, VERIFIED).unwrap_err();
    assert_eq!(refusal.code, "invalid_argument");
    assert_eq!(refusal.detail, DETAIL_TRUST_NOT_APPLICABLE);
    assert!(refusal.remedy.is_some());
}

#[test]
fn a_response_node_states_its_support_trust_and_calibration() {
    let carried = response("effect", "trial", "clinic_b", 2.0);
    let standing =
        transported_claim_standing(&carried, CalibrationDeclaration::PointOnly, VERIFIED).unwrap();
    assert_eq!(standing.support, SupportStanding::Supported);
    assert_eq!(standing.trust, TrustStanding::Held);
    assert_eq!(standing.calibration, CalibrationDeclaration::PointOnly);
    assert_eq!(response_support(&carried), SupportStanding::Supported);

    let node =
        transported_claim_node("effect", &carried, CalibrationDeclaration::PointOnly, VERIFIED)
            .unwrap();
    assert_eq!(node.kind, NodeKind::TransportedResult);
    assert_eq!(node.standing(), standing);
    assert_eq!(node.coordinate, response_coordinate(&carried).unwrap());
    // An extrapolative response is supported only under its transport premise, and the node
    // states that premise beside the receipt's assumptions: the graph never presents it as
    // supported outright.
    assert_eq!(
        node.assumptions,
        vec!["selection acts on age only".to_owned(), "support_label:extrapolative".to_owned()]
    );
    // The identity moves with the value and is stable otherwise.
    let same =
        transported_claim_node("effect", &carried, CalibrationDeclaration::PointOnly, VERIFIED)
            .unwrap();
    assert_eq!(node.identity, same.identity);
    let moved = transported_claim_node(
        "effect",
        &response("effect", "trial", "clinic_b", 2.5),
        CalibrationDeclaration::PointOnly,
        VERIFIED,
    )
    .unwrap();
    assert_ne!(node.identity, moved.identity);
    // The coordinate is the target and the quantity, not the value: a record established for
    // this response at this target holds at the same coordinate for a re-estimated value.
    assert_eq!(node.coordinate, moved.coordinate);
    let other_target = response("effect", "trial", "clinic_c", 2.0);
    assert_ne!(node.coordinate, response_coordinate(&other_target).unwrap());
    let cohort = TransportDeclaration {
        route: TransportedRoute::CohortEffect,
        source_identity: "transport:effect:trial".into(),
        source_populations: vec!["trial".into()],
        target_population: "clinic_b".into(),
        transport_identities: vec!["a".repeat(64)],
        assumptions: vec!["selection acts on age only".into()],
        support: SupportStatus::Extrapolative,
        uncalibrated_standard_error: None,
        provider_id: "transport-provider".into(),
        snapshot_id: "snapshot:effect".into(),
        causal_contract_id: "contract-1".into(),
    };
    let library = TransportedResponse::declared_point(
        vec![quantity("effect", "clinic_b")],
        vec![2.0],
        &cohort,
    )
    .unwrap();
    let library_standing =
        transported_claim_standing(&library, CalibrationDeclaration::PointOnly, None).unwrap();
    assert_eq!(library_standing.trust, TrustStanding::NotApplicable);
    assert_eq!(library_standing.calibration, CalibrationDeclaration::PointOnly);
    assert!(
        transported_claim_standing(&library, CalibrationDeclaration::PointOnly, VERIFIED).is_err()
    );
    let mut declared = cohort;
    declared.route = TransportedRoute::Declared;
    let undeclared = TransportedResponse::declared_point(
        vec![quantity("effect", "clinic_b")],
        vec![2.0],
        &declared,
    )
    .unwrap();
    let undeclared_standing =
        transported_claim_standing(&undeclared, CalibrationDeclaration::PointOnly, None).unwrap();
    assert_eq!(undeclared_standing.trust, TrustStanding::Undeclared);
    assert_ne!(undeclared_standing.trust, TrustStanding::Held);
    let node = transported_claim_node("library", &library, CalibrationDeclaration::PointOnly, None)
        .unwrap();
    assert_eq!(node.standing().trust, TrustStanding::NotApplicable);
    assert_ne!(node.standing().calibration, CalibrationDeclaration::Required);
    // A re-estimated value keeps the standing the receipt and the provider state.
    let reestimated = transported_claim_standing(
        &response("effect", "trial", "clinic_b", 2.5),
        CalibrationDeclaration::PointOnly,
        VERIFIED,
    )
    .unwrap();
    assert_eq!(reestimated.support, SupportStanding::Supported);
    assert_eq!(reestimated.trust, TrustStanding::Held);
    assert_eq!(reestimated.calibration, CalibrationDeclaration::PointOnly);
    // Unverified provider trust reduces the claim; it does not stay held.
    let reduced = transported_claim_standing(
        &carried,
        CalibrationDeclaration::PointOnly,
        Some(ProviderTrust::Unverified),
    )
    .unwrap();
    assert_eq!(reduced.trust, TrustStanding::Withdrawn);
    assert_eq!(reduced.calibration, CalibrationDeclaration::PointOnly);
    assert_ne!(reduced.trust, TrustStanding::Held);
    a_label_past_extrapolative_is_not_supported();
}

fn a_label_past_extrapolative_is_not_supported() {
    // A label past extrapolative names the coordinates and is not supported.
    let outside = response_labelled(SupportStatus::OutsideEmpiricalSupport, &["zeta", "alpha"]);
    let outside_standing =
        transported_claim_standing(&outside, CalibrationDeclaration::PointOnly, VERIFIED).unwrap();
    assert_eq!(
        outside_standing.support,
        SupportStanding::Unsupported { coordinates: vec!["alpha".into(), "zeta".into()] }
    );
    let missing = response_labelled(SupportStatus::MissingEvidence, &["effect"]);
    let missing_node =
        transported_claim_node("missing", &missing, CalibrationDeclaration::PointOnly, VERIFIED)
            .unwrap();
    assert_eq!(
        missing_node.standing().support,
        SupportStanding::Unsupported { coordinates: vec!["effect".into()] }
    );
    // A label stronger than extrapolative is refused rather than stored as support.
    for inflated in [SupportStatus::Supported, SupportStatus::WeakOverlap] {
        let error = labelled_refusal(inflated);
        assert!(matches!(error, TransportedRefusal::SupportLabelInflated(_)), "{inflated:?}");
    }
}

fn graph_of(trust_a: Option<ProviderTrust>, record_a: u8) -> CompositionGraph {
    let a = response("effect_a", "trial", "clinic_b", 2.0);
    let b = response("effect_b", "registry", "clinic_b", 1.5);
    let coordinate_a = response_coordinate(&a).unwrap();
    let mut graph = CompositionGraph::new();
    graph
        .add_node(
            transported_claim_node(
                "effect_a",
                &a,
                CalibrationDeclaration::Held { record: digest(record_a), coordinate: coordinate_a },
                trust_a,
            )
            .unwrap(),
        )
        .unwrap();
    graph
        .add_node(
            transported_claim_node("effect_b", &b, CalibrationDeclaration::PointOnly, VERIFIED)
                .unwrap(),
        )
        .unwrap();
    graph
}

fn class_of(verification: &CompositionVerification, key: &str) -> Revalidation {
    verification.classify(key).unwrap().class
}

#[test]
fn a_moved_standing_changes_the_classification_and_leaves_the_sibling_valid() {
    let none = BTreeMap::new();
    let before = graph_of(VERIFIED, 70);

    // Nothing moved: every claim is still valid.
    let same = CompositionVerification::verify(Some(&before), &graph_of(VERIFIED, 70), &none, None)
        .unwrap();
    assert_eq!(class_of(&same, "effect_a"), Revalidation::StillValid);
    assert_eq!(class_of(&same, "effect_b"), Revalidation::StillValid);

    // The provider's trust held, then no longer: the claim is withdrawn for provider trust.
    let lost = CompositionVerification::verify(
        Some(&before),
        &graph_of(Some(ProviderTrust::Unverified), 70),
        &none,
        None,
    )
    .unwrap();
    assert_eq!(class_of(&lost, "effect_a"), Revalidation::Withdrawn);
    assert!(lost.classify("effect_a").unwrap().withdrawn_for(WithdrawalKind::ProviderTrust));
    assert_eq!(class_of(&lost, "effect_b"), Revalidation::StillValid);
    let refused = lost.require_valid("effect_a").unwrap_err();
    assert!(
        format!("{refused:?}").contains(
            antecedent_core::reason_details::composition_verification::PROVIDER_TRUST_WITHDRAWN
        ),
        "{refused:?}"
    );
    assert!(lost.require_valid("effect_b").is_ok(), "the sibling stays valid");

    // The record behind the claim's uncertainty statement was replaced at the same target:
    // the claim recomputes; its sibling is untouched.
    let replaced =
        CompositionVerification::verify(Some(&before), &graph_of(VERIFIED, 71), &none, None)
            .unwrap();
    assert_eq!(class_of(&replaced, "effect_a"), Revalidation::Recompute);
    assert_eq!(class_of(&replaced, "effect_b"), Revalidation::StillValid);
    // The sibling's point-only standing is not replaced by the record effect_a holds.
    assert_eq!(
        replaced.classify("effect_b").unwrap().calibration.state,
        CalibrationState::NotApplicable
    );
    assert_ne!(replaced.classify("effect_b").unwrap().calibration.state, CalibrationState::Held);

    let native = measurement_established_at_target(520);
    let native_standing = native.claim_standing();
    assert_eq!(native_standing.calibration, CalibrationDeclaration::PointOnly);
    assert_eq!(native_standing.trust, TrustStanding::NotApplicable);
    assert_eq!(native_standing.support, SupportStanding::Supported);
    let carried_measurement = measurement_carried(520);
    let carried_standing = carried_measurement.claim_standing();
    assert_eq!(carried_standing, native_standing);
    assert!(
        carried_measurement
            .composition_node("carried")
            .assumptions
            .iter()
            .any(|premise| { premise == "support_label:extrapolative" })
    );
    assert!(
        !native
            .composition_node("native")
            .assumptions
            .iter()
            .any(|premise| premise.starts_with("support_label:"))
    );
}

/// Claim `effect_trial` (a record held at `held_at`) with `effect_heir` inheriting it, at a
/// target whose data identity is `target_data`.
fn scene_with_record(
    target_data: u8,
    held_at: Option<SemanticDigest>,
    record: u8,
    heir_record: u8,
) -> antecedent::analysis::transport_revalidation::TransportScene {
    let builder = TransportSceneBuilder::new("clinic_b", digest(target_data))
        .source("trial", digest(10))
        .source("registry", digest(20));
    let own_target = held_at.unwrap_or_else(|| builder.target_identity());
    builder
        .transported_claim(
            "effect_trial",
            &response("effect", "trial", "clinic_b", 2.0),
            SceneCalibration::Held { record: digest(record), established_at_target: own_target },
            VERIFIED,
        )
        .transported_claim(
            "effect_heir",
            &response("effect", "trial", "clinic_b", 2.0),
            SceneCalibration::Inherited {
                from: "effect_trial".into(),
                record: digest(heir_record),
                established_at_target: own_target,
            },
            VERIFIED,
        )
        .transported_claim(
            "effect_registry",
            &response("effect_r", "registry", "clinic_b", 1.5),
            SceneCalibration::PointOnly,
            VERIFIED,
        )
        .build()
        .unwrap()
}

#[test]
fn a_record_from_another_target_is_withdrawn_and_its_heir_is_refused_the_record() {
    let earlier_target = TransportSceneBuilder::new("clinic_b", digest(1)).target_identity();
    let before = scene_with_record(1, Some(earlier_target), 77, 77);
    let none = BTreeMap::new();

    // At the same target the record holds, and so does the heir's claim to it.
    let held =
        revalidate(Some(&before), &scene_with_record(1, Some(earlier_target), 77, 77), &none)
            .unwrap();
    for key in ["effect_trial", "effect_heir", "effect_registry"] {
        assert_eq!(held.claim(key).unwrap().class, Revalidation::StillValid, "{key}");
    }

    // The target's data changed while the record names the earlier target: the claim is
    // withdrawn for calibration with its point value untouched; a claim that carries no
    // guarantee only recomputes.
    let after = scene_with_record(2, Some(earlier_target), 77, 77);
    let moved = revalidate(Some(&before), &after, &none).unwrap();
    let trial = moved.claim("effect_trial").unwrap();
    assert_eq!(trial.class, Revalidation::Withdrawn);
    assert!(trial.calibration_withdrawn());
    assert!(trial.reasons.contains(&TransportReason::CalibrationFromAnotherTarget));
    assert_eq!(moved.claim("effect_registry").unwrap().class, Revalidation::Recompute);
    assert!(!moved.claim("effect_registry").unwrap().calibration_withdrawn());

    // A replaced record at the same target recomputes its owner and refuses the heir the
    // record it inherited.
    let replaced =
        revalidate(Some(&before), &scene_with_record(1, Some(earlier_target), 78, 77), &none)
            .unwrap();
    assert_eq!(replaced.claim("effect_trial").unwrap().class, Revalidation::Recompute);
    let heir = replaced.claim("effect_heir").unwrap();
    assert_eq!(heir.class, Revalidation::Withdrawn);
    assert!(heir.calibration_withdrawn());
    assert_eq!(replaced.claim("effect_registry").unwrap().class, Revalidation::StillValid);
}

#[test]
fn a_declared_claim_with_no_stated_trust_is_not_a_support_in_a_scene() {
    let scene = TransportSceneBuilder::new("clinic_b", digest(1))
        .source("trial", digest(10))
        .transported_claim(
            "effect",
            &response("effect", "trial", "clinic_b", 2.0),
            SceneCalibration::PointOnly,
            None,
        )
        .build()
        .unwrap();
    assert_eq!(scene.claims[0].trust, TrustStanding::Undeclared);
    let report = revalidate(None, &scene, &BTreeMap::new()).unwrap();
    assert_eq!(report.claim("effect").unwrap().class, Revalidation::Withdrawn);
    let refused = report.require_valid("effect").unwrap_err();
    assert!(
        format!("{refused:?}").contains(
            antecedent_core::reason_details::composition_verification::PROVIDER_TRUST_WITHDRAWN
        ),
        "{refused:?}"
    );

    // Stating the level makes the same claim usable.
    let stated = TransportSceneBuilder::new("clinic_b", digest(1))
        .source("trial", digest(10))
        .transported_claim(
            "effect",
            &response("effect", "trial", "clinic_b", 2.0),
            SceneCalibration::PointOnly,
            VERIFIED,
        )
        .build()
        .unwrap();
    assert_eq!(stated.claims[0].trust, TrustStanding::Held);
    let report = revalidate(None, &stated, &BTreeMap::new()).unwrap();
    assert_eq!(report.claim("effect").unwrap().class, Revalidation::StillValid);

    let carried = mechanism_transport(false);
    let standing = carried.claim_standing();
    assert_eq!(standing.trust, TrustStanding::NotApplicable);
    assert_ne!(standing.trust, TrustStanding::Held);
    assert_eq!(standing.calibration, CalibrationDeclaration::PointOnly);
    assert_eq!(standing.support, SupportStanding::Supported);
    assert_eq!(carried.composition_node("mechanism").standing(), standing);
    assert!(
        carried
            .composition_node("mechanism")
            .assumptions
            .iter()
            .any(|premise| premise == "support_label:extrapolative")
    );
}

fn point_only_beside_a_record(
    node_key: &str,
    node: antecedent::analysis::composition_verification::CompositionNode,
) {
    let record = digest(9);
    let sibling = antecedent::analysis::composition_verification::CompositionNode::new(
        "record_sibling",
        NodeKind::CohortSource,
        digest(8),
    )
    .with_coordinate(record)
    .with_trust(TrustStanding::Held)
    .with_calibration(CalibrationDeclaration::Held { record, coordinate: record });
    let mut graph = CompositionGraph::new();
    graph.add_node(node).unwrap();
    graph.add_node(sibling).unwrap();
    let verified = CompositionVerification::verify(None, &graph, &BTreeMap::new(), None).unwrap();
    let claim = verified.classify(node_key).unwrap();
    assert_eq!(claim.calibration.state, CalibrationState::NotApplicable);
    assert_ne!(claim.calibration.state, CalibrationState::Held);
    assert_ne!(claim.calibration.state, CalibrationState::Inherited);
    assert_eq!(
        verified.classify("record_sibling").unwrap().calibration.state,
        CalibrationState::Held
    );
    let bytes = verified.export("standing").unwrap();
    let consumed =
        consume_composition_verification_artifact(&bytes, Some(verified.identity())).unwrap();
    assert_eq!(
        consumed.revalidation().claim(node_key).unwrap().calibration.state,
        CalibrationState::NotApplicable
    );
    assert_eq!(consumed.revalidation().claim(node_key).unwrap().class, claim.class);
}

#[test]
fn a_transported_claim_does_not_acquire_calibration_or_trust_by_composition() {
    let carried = response("effect", "trial", "clinic_b", 2.0);
    let coordinate = response_coordinate(&carried).unwrap();
    let standing =
        transported_claim_standing(&carried, CalibrationDeclaration::PointOnly, VERIFIED).unwrap();
    assert_eq!(standing.support, SupportStanding::Supported);
    assert_eq!(standing.trust, TrustStanding::Held);
    assert_eq!(standing.calibration, CalibrationDeclaration::PointOnly);
    let node =
        transported_claim_node("effect", &carried, CalibrationDeclaration::PointOnly, VERIFIED)
            .unwrap();
    assert_eq!(node.standing(), standing);
    point_only_beside_a_record("effect", node);

    let elsewhere = digest(3);
    let mismatched = transported_claim_node(
        "effect",
        &carried,
        CalibrationDeclaration::Held { record: digest(4), coordinate: elsewhere },
        VERIFIED,
    )
    .unwrap();
    assert_ne!(mismatched.coordinate, elsewhere);
    let mut graph = CompositionGraph::new();
    graph.add_node(mismatched).unwrap();
    let lost = CompositionVerification::verify(None, &graph, &BTreeMap::new(), None).unwrap();
    assert_eq!(class_of(&lost, "effect"), Revalidation::Withdrawn);
    assert_eq!(lost.classify("effect").unwrap().calibration.state, CalibrationState::Lost);

    let matched = transported_claim_node(
        "effect",
        &carried,
        CalibrationDeclaration::Held { record: digest(4), coordinate },
        VERIFIED,
    )
    .unwrap();
    let mut graph = CompositionGraph::new();
    graph.add_node(matched).unwrap();
    let held = CompositionVerification::verify(None, &graph, &BTreeMap::new(), None).unwrap();
    assert_eq!(class_of(&held, "effect"), Revalidation::StillValid);
    assert_eq!(held.classify("effect").unwrap().calibration.state, CalibrationState::Held);

    let outside = response_labelled(SupportStatus::OutsideEmpiricalSupport, &["effect"]);
    let outside_node =
        transported_claim_node("outside", &outside, CalibrationDeclaration::PointOnly, VERIFIED)
            .unwrap();
    let sibling =
        transported_claim_node("sibling", &carried, CalibrationDeclaration::PointOnly, VERIFIED)
            .unwrap();
    let mut graph = CompositionGraph::new();
    graph.add_node(outside_node).unwrap();
    graph.add_node(sibling).unwrap();
    let mixed = CompositionVerification::verify(None, &graph, &BTreeMap::new(), None).unwrap();
    assert_eq!(class_of(&mixed, "outside"), Revalidation::Withdrawn);
    assert_eq!(class_of(&mixed, "sibling"), Revalidation::StillValid);
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(3)
}

fn scalar() -> RepresentationVersion {
    RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 }
}

fn binary_model(population: &str, sensitivity: f64, specificity: f64) -> MeasurementModel {
    MeasurementModel {
        model_id: format!("screen-{population}"),
        route: MeasurementRoute::BinaryMisclassification,
        indicator: MeasurementVariable {
            id: "schema:flag".into(),
            kind: MeasurementKind::NoisyMisclassified,
            units: "binary".into(),
        },
        construct: MeasurementVariable {
            id: "construct:disease".into(),
            kind: MeasurementKind::LatentScientific,
            units: "binary".into(),
        },
        binding: MeasurementBinding {
            population_id: population.into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity,
                specificity,
                sensitivity_variance: 1e-4,
                specificity_variance: 4e-4,
            }],
            min_youden: 0.1,
        },
        representation: scalar(),
        evidence: ParameterEvidence::ValidationSample {
            sample_id: format!("val-{population}"),
            units: 500,
        },
    }
}

fn measurement_binding(population: &str) -> MeasurementAnalysisBinding {
    MeasurementAnalysisBinding {
        construct_id: "construct:disease".into(),
        population_id: population.into(),
        regime_id: "observational".into(),
        arm_id: None,
        representation: scalar(),
        representation_mapping: None,
        assumed_structure: ErrorStructure::NonDifferential,
    }
}

fn prevalence(events: u64) -> MeasurementInput {
    MeasurementInput::BinaryPrevalence { events, total: 1000 }
}

fn measurement_established_at_target(events: u64) -> TransportedMeasurementEstimate {
    transport_measurement_estimate(
        &[binary_model("clinic_b", 0.7, 0.95)],
        None,
        measurement_binding("clinic_b"),
        prevalence(events),
        None,
        &ctx(),
    )
    .unwrap()
}

fn measurement_carried(events: u64) -> TransportedMeasurementEstimate {
    let premise = PopulationErrorStructure::Invariant(InvarianceDeclaration::new(
        "clinic_a",
        "clinic_b",
        "analyst",
        &[ErrorParameter::Sensitivity, ErrorParameter::Specificity],
    ));
    transport_measurement_estimate(
        &[binary_model("clinic_a", 0.9, 0.8)],
        Some(&premise),
        measurement_binding("clinic_b"),
        prevalence(events),
        None,
        &ctx(),
    )
    .unwrap()
}

fn standard_normal(rng: &mut CausalRng) -> f64 {
    let u1 = (1.0 - rng.next_f64()).max(1e-300);
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[test]
fn a_measured_claim_does_not_acquire_calibration_or_verified_trust() {
    let native = measurement_established_at_target(520);
    assert!(!native.carried());
    let standing = native.claim_standing();
    assert_eq!(standing.support, SupportStanding::Supported);
    assert_eq!(standing.trust, TrustStanding::NotApplicable);
    assert_eq!(standing.calibration, CalibrationDeclaration::PointOnly);
    let _ = native.interval(0.95).unwrap();
    assert_eq!(native.claim_standing(), standing);
    let retained = measurement_established_at_target(530);
    assert_ne!(retained.point().to_bits(), native.point().to_bits());
    assert_eq!(retained.claim_standing(), standing);
    point_only_beside_a_record("native", native.composition_node("native"));

    let carried = measurement_carried(520);
    assert!(carried.carried());
    let carried_standing = carried.claim_standing();
    assert_eq!(carried_standing, standing);
    let carried_node = carried.composition_node("carried");
    assert_eq!(carried_node.standing(), carried_standing);
    assert!(
        carried_node.assumptions.iter().any(|premise| premise == "support_label:extrapolative")
    );
    point_only_beside_a_record("carried", carried.composition_node("carried"));
    let models = [binary_model("clinic_a", 0.9, 0.8)];
    let premise = PopulationErrorStructure::Invariant(InvarianceDeclaration::new(
        "clinic_a",
        "clinic_b",
        "analyst",
        &[ErrorParameter::Sensitivity, ErrorParameter::Specificity],
    ));
    let binding = measurement_binding("clinic_b");
    assert_eq!(
        verify_measurement_transport(&models, Some(&premise), &binding, &carried.identity_hex())
            .unwrap()
            .identity
            .to_hex(),
        carried.identity_hex()
    );
    let mismatch = verify_measurement_transport(&models, Some(&premise), &binding, &"0".repeat(64));
    assert!(mismatch.is_err());
    let missing =
        transport_measurement_estimate(&models, None, binding, prevalence(520), None, &ctx())
            .unwrap_err();
    assert_eq!(
        missing.detail,
        antecedent_core::reason_details::measurement_model::INVARIANCE_PREMISE_REQUIRED
    );

    let posterior = posterior_established();
    let posterior_standing = posterior.claim_standing();
    assert_eq!(posterior_standing.trust, TrustStanding::Held);
    assert_eq!(posterior_standing.calibration, CalibrationDeclaration::PointOnly);
    assert_ne!(posterior_standing.calibration, CalibrationDeclaration::Required);
    assert!(!posterior.carried());
    point_only_beside_a_record("posterior", posterior.composition_node("posterior"));
    let carried_posterior = transport_measurement_estimate(
        &[posterior_model()],
        Some(&PopulationErrorStructure::Invariant(InvarianceDeclaration::new(
            "cohort",
            "clinic_b",
            "analyst",
            &[],
        ))),
        measurement_binding_population("clinic_b", "construct:latent"),
        posterior_input(),
        Some((&provider_object(), &attested_provider())),
        &ctx(),
    )
    .unwrap_err();
    assert_eq!(
        carried_posterior.detail,
        antecedent_core::reason_details::measurement_model::POSTERIOR_BOUND_TO_SNAPSHOT
    );
    let unstated = transport_measurement_estimate(
        &[posterior_model()],
        None,
        measurement_binding_population("cohort", "construct:latent"),
        posterior_input(),
        None,
        &ctx(),
    )
    .unwrap_err();
    assert_eq!(unstated.code, "measurement_posterior_not_trusted");
    let native_stamp = transport_measurement_estimate(
        &[posterior_model()],
        None,
        measurement_binding_population("cohort", "construct:latent"),
        posterior_input(),
        Some((&provider_object(), &ExternalTrustState::NativeSupported)),
        &ctx(),
    )
    .unwrap_err();
    assert_eq!(
        native_stamp.detail,
        antecedent_core::reason_details::measurement_model::POSTERIOR_NATIVE_TRUST
    );
}

fn measurement_binding_population(population: &str, construct: &str) -> MeasurementAnalysisBinding {
    MeasurementAnalysisBinding {
        construct_id: construct.into(),
        population_id: population.into(),
        regime_id: "observational".into(),
        arm_id: None,
        representation: scalar(),
        representation_mapping: None,
        assumed_structure: ErrorStructure::NonDifferential,
    }
}

fn posterior_model() -> MeasurementModel {
    MeasurementModel {
        model_id: "latent-posterior".into(),
        route: MeasurementRoute::ExternalLatentPosterior,
        indicator: MeasurementVariable {
            id: "schema:indicator".into(),
            kind: MeasurementKind::LearnedVectorRepresentation,
            units: "unit".into(),
        },
        construct: MeasurementVariable {
            id: "construct:latent".into(),
            kind: MeasurementKind::LatentScientific,
            units: "unit".into(),
        },
        binding: MeasurementBinding {
            population_id: "cohort".into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::ExternalPosterior {
            reference: PosteriorReference {
                provider_id: "vendor".into(),
                object_id: "latent-1".into(),
                version_id: "v3".into(),
                snapshot_id: "snap".into(),
                request_id: "req-1".into(),
            },
            conditioned_on_outcome: false,
            min_draws: 20,
        },
        representation: scalar(),
        evidence: ParameterEvidence::Declared { declarer: "analyst".into() },
    }
}

fn provider_object() -> ExternalScientificObject {
    ExternalScientificObject::Posterior(PosteriorProviderContract {
        identity: ProviderObjectIdentity {
            provider_id: "vendor".into(),
            object_id: "latent-1".into(),
            version_id: "v3".into(),
            snapshot_id: "snap".into(),
            request_id: "req-1".into(),
        },
        kind: ExternalPosteriorKind::Parameter,
        quantities: vec![ScientificQuantity {
            variable_id: "construct:latent".into(),
            variable_name: "latent".into(),
            role: QuantityRole::Covariate,
            units: "unit".into(),
            population_id: "cohort".into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: "value".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }],
        capabilities: vec![ExternalCapability::Sample, ExternalCapability::Mean],
    })
}

fn attested_provider() -> ExternalTrustState {
    ExternalTrustState::attest(&provider_object(), "vendor").unwrap()
}

fn posterior_input() -> MeasurementInput {
    let mut rng = CausalRng::from_seed(31);
    let n = 40;
    let draws = 20;
    let mut outcome = Vec::with_capacity(n);
    let mut observed = Vec::with_capacity(n);
    for _ in 0..n {
        let x = standard_normal(&mut rng);
        observed.push(x + standard_normal(&mut rng));
        outcome.push(1.0 + 2.0 * x + standard_normal(&mut rng));
    }
    let mut imputed = vec![0.0; n * draws];
    for draw in 0..draws {
        for unit in 0..n {
            imputed[draw * n + unit] =
                observed[unit] / 2.0 + 0.5_f64.sqrt() * standard_normal(&mut rng);
        }
    }
    MeasurementInput::LatentPosterior {
        outcome,
        draws: imputed,
        draw_count: draws,
        covariates: vec![],
        covariate_count: 0,
    }
}

fn posterior_established() -> TransportedMeasurementEstimate {
    let object = provider_object();
    let trust = attested_provider();
    transport_measurement_estimate(
        &[posterior_model()],
        None,
        measurement_binding_population("cohort", "construct:latent"),
        posterior_input(),
        Some((&object, &trust)),
        &ctx(),
    )
    .unwrap()
}

fn mechanism_quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: match variable {
            "X" => QuantityRole::Treatment,
            "Y" => QuantityRole::Outcome,
            _ => QuantityRole::Covariate,
        },
        units: "u".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn marginal_uncertainty(parents: &[&str]) -> MechanismUncertainty {
    let mut parameters = vec![ParameterTerm::Intercept];
    parameters
        .extend(parents.iter().map(|parent| ParameterTerm::Coefficient((*parent).to_owned())));
    let width = parameters.len();
    let mut covariance = vec![0.0; width * width];
    for index in 0..width {
        covariance[index * width + index] = 0.01;
    }
    MechanismUncertainty {
        meaning: UncertaintyMeaning::SamplingDistribution,
        parameters,
        covariance,
    }
}

fn linear_mechanism(variable: &str, intercept: f64, parents: &[(&str, f64)]) -> MechanismInput {
    let names: Vec<&str> = parents.iter().map(|(parent, _)| *parent).collect();
    let slot = MechanismSlot::LinearGaussian {
        intercept,
        coeffs: Arc::from(parents.iter().map(|(_, coefficient)| *coefficient).collect::<Vec<_>>()),
        sigma: 1.0,
    };
    MechanismInput {
        declaration: MechanismDeclaration {
            output: mechanism_quantity(variable),
            parents: names.iter().copied().map(mechanism_quantity).collect(),
            conditioning_variable_ids: names.iter().copied().map(str::to_owned).collect(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: format!("fit:{variable}"),
            evidence_id: format!("data:{variable}"),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::from_fitted_slot(&slot, &names).unwrap(),
        output_support: Domain::Real,
        parent_domains: names.iter().copied().map(|name| (name.to_owned(), Domain::Real)).collect(),
        uncertainty: Some(marginal_uncertainty(&names)),
        latent_loadings: Vec::new(),
    }
}

fn mechanism_transport(
    refit_outcome: bool,
) -> antecedent::analysis::transported_mechanism::TransportedMechanismComposition {
    let mechanisms =
        vec![linear_mechanism("X", 1.0, &[]), linear_mechanism("Y", 0.5, &[("X", 2.0)])];
    let mut edges = Vec::new();
    for mechanism in &mechanisms {
        for parent in &mechanism.declaration.parents {
            edges.push((
                parent.variable_id.clone(),
                mechanism.declaration.output.variable_id.clone(),
            ));
        }
    }
    let source = StudyBuilder::mechanism_composition(
        MechanismCompositionRequest {
            target_population_id: "pop".into(),
            target_regime_id: "observational".into(),
            mechanisms,
            edges,
            admissions: Vec::new(),
            dependence: DependenceInput::IndependentByDesign {
                justification: "separately generated fits".into(),
            },
            admit_declared_mechanisms: false,
        },
        &ctx(),
    )
    .unwrap();
    let mut points_into = vec!["X".to_owned()];
    let mut target_refits = vec![MechanismRefit {
        variable_id: "X".into(),
        source: MechanismSource::FittedLinear { intercept: 3.0, sigma: 1.0, coefficients: vec![] },
        artifact_id: "fit:X:target".into(),
        evidence_id: "data:X:target".into(),
        uncertainty: Some(marginal_uncertainty(&[])),
    }];
    if refit_outcome {
        points_into.push("Y".to_owned());
        target_refits.push(MechanismRefit {
            variable_id: "Y".into(),
            source: MechanismSource::FittedLinear {
                intercept: 0.5,
                sigma: 1.0,
                coefficients: vec![("X".into(), 2.0)],
            },
            artifact_id: "fit:Y:target".into(),
            evidence_id: "data:Y:target".into(),
            uncertainty: Some(marginal_uncertainty(&["X"])),
        });
    }
    let declaration = MechanismTransportDeclaration {
        target_population_id: "clinic_b".into(),
        target_regime_id: "observational".into(),
        selection_nodes: vec![SelectionNodeDeclaration { name: "S".into(), points_into }],
        target_refits,
        invariances: Vec::new(),
        dependence: DependenceInput::IndependentByDesign {
            justification: "separately generated fits".into(),
        },
    };
    source.transport_compiled(&declaration, &ctx()).unwrap()
}

#[test]
fn a_mechanism_claim_does_not_acquire_calibration_or_verified_trust() {
    let carried = mechanism_transport(false);
    let standing = carried.claim_standing();
    assert_eq!(standing.trust, TrustStanding::NotApplicable);
    assert_eq!(standing.calibration, CalibrationDeclaration::PointOnly);
    assert_eq!(standing.support, SupportStanding::Supported);
    assert_eq!(carried.receipt().support, "extrapolative");
    assert_eq!(carried.receipt().inference, "point_only");
    let contrast = MeanContrast {
        outcome: "Y".into(),
        arms: vec![
            ContrastArm { weight: 1.0, interventions: vec![("X".into(), 1.0)] },
            ContrastArm { weight: -1.0, interventions: vec![("X".into(), 0.0)] },
        ],
    };
    let interval = carried.interval(&contrast, 0.95).unwrap();
    assert_eq!(interval.calibration.status.as_str(), "not_measured");
    assert!(interval.calibration.record_id.is_none());
    assert_eq!(carried.claim_standing(), standing);
    let node = carried.composition_node("mechanism");
    assert_eq!(node.standing(), standing);
    assert!(node.assumptions.iter().any(|premise| premise == "support_label:extrapolative"));
    point_only_beside_a_record("mechanism", node);

    let refitted = mechanism_transport(true);
    let refitted_standing = refitted.claim_standing();
    assert_eq!(refitted_standing, standing);
    assert_ne!(refitted.identity_hex(), carried.identity_hex());
    assert!(
        refitted
            .composition_node("refitted")
            .assumptions
            .iter()
            .any(|premise| premise == "support_label:extrapolative")
    );

    let mechanisms =
        vec![linear_mechanism("X", 1.0, &[]), linear_mechanism("Y", 0.5, &[("X", 2.0)])];
    let mut edges = Vec::new();
    for mechanism in &mechanisms {
        for parent in &mechanism.declaration.parents {
            edges.push((
                parent.variable_id.clone(),
                mechanism.declaration.output.variable_id.clone(),
            ));
        }
    }
    let source = StudyBuilder::mechanism_composition(
        MechanismCompositionRequest {
            target_population_id: "pop".into(),
            target_regime_id: "observational".into(),
            mechanisms,
            edges,
            admissions: Vec::new(),
            dependence: DependenceInput::IndependentByDesign {
                justification: "separately generated fits".into(),
            },
            admit_declared_mechanisms: false,
        },
        &ctx(),
    )
    .unwrap();
    let refused = MechanismTransportDeclaration {
        target_population_id: "clinic_b".into(),
        target_regime_id: "observational".into(),
        selection_nodes: vec![SelectionNodeDeclaration {
            name: "S".into(),
            points_into: vec!["Y".into()],
        }],
        target_refits: Vec::new(),
        invariances: Vec::new(),
        dependence: DependenceInput::IndependentByDesign {
            justification: "separately generated fits".into(),
        },
    };
    let error = source.transport_compiled(&refused, &ctx()).unwrap_err();
    assert_eq!(error.details(), vec![DETAIL_SELECTION_INTO_MECHANISM]);
    a_selection_into_a_parent_restores_the_standing(&source, &standing, &carried.identity_hex());
}

fn a_selection_into_a_parent_restores_the_standing(
    source: &antecedent::analysis::mechanism_composition::PreparedMechanismComposition,
    standing: &antecedent::analysis::composition_verification::ClaimStanding,
    identity: &str,
) {
    let declaration = MechanismTransportDeclaration {
        target_population_id: "clinic_b".into(),
        target_regime_id: "observational".into(),
        selection_nodes: vec![SelectionNodeDeclaration {
            name: "S".into(),
            points_into: vec!["X".into()],
        }],
        target_refits: vec![MechanismRefit {
            variable_id: "X".into(),
            source: MechanismSource::FittedLinear {
                intercept: 3.0,
                sigma: 1.0,
                coefficients: vec![],
            },
            artifact_id: "fit:X:target".into(),
            evidence_id: "data:X:target".into(),
            uncertainty: Some(marginal_uncertainty(&[])),
        }],
        invariances: Vec::new(),
        dependence: DependenceInput::IndependentByDesign {
            justification: "separately generated fits".into(),
        },
    };
    let restored =
        verify_mechanism_transport(&source, &declaration, identity, &ctx()).unwrap();
    assert_eq!(&restored.claim_standing(), standing);
    let wrong =
        verify_mechanism_transport(&source, &declaration, &"0".repeat(64), &ctx()).unwrap_err();
    assert!(!wrong.details().is_empty());
}
