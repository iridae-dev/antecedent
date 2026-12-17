//! Transported claims are revalidated through the facade when a source, the target or
//! the support changes, so the rule that a calibration record is never inherited by
//! another target runs in the product path and its classification surfaces through
//! `inspect` and the exported composition verification.
//!
//! Oracles (hand-classified):
//!
//! - nothing changed: every claim and the decision resting on it is `still_valid`;
//! - one source's evidence changed: the claims counting it and the decision resting on
//!   them `recompute`; the claim of another source is untouched;
//! - the target's identity changed while a record was established at the earlier target:
//!   the claim is `withdrawn` for calibration with its point value left as it was;
//! - the target outside its support: every transported claim is `withdrawn`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent::analysis::composition_verification::{
    CalibrationDeclaration, CalibrationState, PriorAuthority, Revalidation, TrustStanding,
};
use antecedent::analysis::transport_revalidation::{
    SceneCalibration, TransportReason, TransportScene, TransportSceneBuilder, claim_node_key,
    revalidate,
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
    let declaration = TransportDeclaration {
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
    };
    TransportedResponse::declared_point(vec![quantity(variable, target)], vec![value], &declaration)
        .unwrap()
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
fn a_changed_source_recomputes_only_the_claims_that_count_it() {
    let before = scene(1, 10, None);
    let after = scene(1, 11, None);
    let report = revalidate(Some(&before), &after, &BTreeMap::new()).unwrap();
    assert_eq!(class(&report, "effect_trial"), Revalidation::Recompute);
    assert_eq!(class(&report, "effect_registry"), Revalidation::StillValid);
    assert_eq!(class(&report, "treat_or_wait"), Revalidation::Recompute);
    let reasons = &report.claim("effect_trial").unwrap().reasons;
    assert!(
        reasons.contains(&TransportReason::SourceEvidenceChanged { source: "trial".into() }),
        "{reasons:?}"
    );
    // The earlier fit and uncertainty carry no authority and a refusal names the remedy.
    let refusal = report.require_valid("effect_trial").unwrap_err();
    assert!(refusal.remedy.is_some());
    let inspection = report.inspect();
    let effect = inspection.claims.iter().find(|c| c.key == "effect_trial").unwrap();
    assert_eq!(effect.class, "recompute");
    assert_eq!(effect.prior_authority, "not_retained");
    assert!(effect.reasons.contains(&"source_evidence_changed"));
    assert_eq!(report.claim("effect_trial").unwrap().authority, PriorAuthority::NotRetained);
    assert_eq!(report.claim("effect_registry").unwrap().authority, PriorAuthority::Retained);
    assert_eq!(
        report.claim("effect_registry").unwrap().calibration,
        CalibrationState::NotApplicable
    );
    assert_eq!(report.claim("treat_or_wait").unwrap().calibration, CalibrationState::NotApplicable);

    // A first classification establishes the scene; an unchanged scene retains it.
    let established = revalidate(None, &before, &BTreeMap::new()).unwrap();
    assert_eq!(class(&established, "treat_or_wait"), Revalidation::StillValid);
    assert_eq!(established.claim("effect_trial").unwrap().authority, PriorAuthority::Retained);
    let retained = revalidate(Some(&before), &before, &BTreeMap::new()).unwrap();
    assert_eq!(class(&retained, "effect_trial"), Revalidation::StillValid);
    assert_eq!(retained.claim("treat_or_wait").unwrap().authority, PriorAuthority::Retained);

    // A record and a held provider trust on one claim do not move onto its sibling or the decision.
    let own = TransportSceneBuilder::new("clinic_b", digest(1)).target_identity();
    let held = scene(1, 10, Some(own));
    let held_report = revalidate(None, &held, &BTreeMap::new()).unwrap();
    assert_eq!(held_report.claim("effect_trial").unwrap().calibration, CalibrationState::Held);
    assert_eq!(
        held_report.claim("effect_registry").unwrap().calibration,
        CalibrationState::NotApplicable
    );
    assert_eq!(
        held_report.claim("treat_or_wait").unwrap().calibration,
        CalibrationState::NotApplicable
    );
    let trusted = TransportSceneBuilder::new("clinic_b", digest(1))
        .source("trial", digest(10))
        .transported_claim(
            "effect",
            &response("effect", "trial", "clinic_b", 2.0),
            SceneCalibration::PointOnly,
            Some(ProviderTrust::ExactRequestVerified),
        )
        .decision("treat", digest(40), digest(41), &["effect"])
        .build()
        .unwrap();
    assert_eq!(trusted.claims[0].trust, TrustStanding::Held);
    let graph = trusted.graph().unwrap();
    let decision = graph.node(&claim_node_key("treat")).unwrap();
    assert_eq!(decision.trust, TrustStanding::NotApplicable);
    assert_eq!(decision.calibration, CalibrationDeclaration::PointOnly);
    let trusted_report = revalidate(None, &trusted, &BTreeMap::new()).unwrap();
    assert_eq!(trusted_report.claim("effect").unwrap().class, Revalidation::StillValid);
    assert_eq!(trusted_report.claim("treat").unwrap().calibration, CalibrationState::NotApplicable);
    assert_eq!(
        trusted_report.claim("effect").unwrap().calibration,
        CalibrationState::NotApplicable
    );
}

#[test]
fn transported_diagram_sets_survive_node_and_scene_construction() {
    use antecedent::analysis::transport_revalidation::{
        DETAIL_TARGET_MISMATCH, transported_claim_node,
    };
    let make = |mask: u8, reverse: bool, repeated: bool, variable: &str| {
        let mut diagrams: Vec<String> =
            (0..2).filter(|i| mask & (1 << i) != 0).map(|i| format!("diagram-{i}")).collect();
        if reverse {
            diagrams.reverse();
        }
        if repeated {
            diagrams.push(diagrams[0].clone());
        }
        let declaration = TransportDeclaration {
            route: TransportedRoute::Declared,
            source_identity: format!("source-{variable}"),
            source_populations: vec!["trial".into()],
            target_population: "clinic_b".into(),
            transport_identities: diagrams,
            assumptions: vec!["invariance".into()],
            support: SupportStatus::Extrapolative,
            uncalibrated_standard_error: None,
            provider_id: "provider".into(),
            snapshot_id: "snapshot".into(),
            causal_contract_id: "contract".into(),
        };
        TransportedResponse::declared_point(
            vec![quantity(variable, "clinic_b")],
            vec![2.0],
            &declaration,
        )
        .unwrap()
    };
    let mut cases = Vec::new();
    for first in 1_u8..4 {
        for second in 1_u8..4 {
            for reverse in [false, true] {
                for repeated in [false, true] {
                    for wrong_target in [false, true] {
                        let a = make(first, reverse, repeated, "a");
                        let b = make(second, !reverse, repeated, "b");
                        let expected = if wrong_target {
                            Err(DETAIL_TARGET_MISMATCH.to_owned())
                        } else {
                            Ok((first, second))
                        };
                        cases.push(((a, b, reverse, wrong_target, first | second), expected));
                    }
                }
            }
        }
    }
    let unions = std::cell::RefCell::new(Vec::new());
    antecedent_core::identity_collection_laws::compare_admission_cases(
        &cases,
        |(a, b, reverse, wrong_target, union_key)| {
            let node_a =
                transported_claim_node("a", a, CalibrationDeclaration::PointOnly, None).unwrap();
            let node_b =
                transported_claim_node("b", b, CalibrationDeclaration::PointOnly, None).unwrap();
            let target = if *wrong_target { "elsewhere" } else { "clinic_b" };
            let builder = TransportSceneBuilder::new(target, digest(1)).source("trial", digest(2));
            let add = |builder: TransportSceneBuilder, key, response: &TransportedResponse| {
                builder.transported(
                    key,
                    response,
                    SceneCalibration::PointOnly,
                    TrustStanding::NotApplicable,
                )
            };
            let builder = if *reverse {
                add(add(builder, "b", b), "a", a)
            } else {
                add(add(builder, "a", a), "b", b)
            };
            let scene = builder.build().map_err(|error| error.detail)?;
            let claim = |key: &str| scene.claims.iter().find(|claim| claim.key == key).unwrap();
            assert_eq!(claim("a").structure, node_a.structure);
            assert_eq!(claim("b").structure, node_b.structure);
            assert_eq!(claim("a").sources, vec!["trial".to_owned()]);
            assert_eq!(claim("b").sources, vec!["trial".to_owned()]);
            unions.borrow_mut().push((*union_key, scene.selection_diagram));
            Ok((node_a.structure, node_b.structure, scene.selection_diagram))
        },
    );
    let unions = unions.into_inner();
    for (key, actual) in &unions {
        for (other_key, other) in &unions {
            assert_eq!(actual == other, key == other_key);
        }
    }
}
