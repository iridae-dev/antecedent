//! Unit tests of the mechanism revision lifecycle.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent_core::SemanticDigest;
use antecedent_core::reason_details::mechanism_revision as detail;

use super::*;
use crate::composition_verification::SupportStanding;
use crate::evidence_ledger::{
    EvidenceLedger, ObservationId, Revalidation, SourceDeclaration, SourceId, SourceKind,
};
use crate::mechanism_composition::{
    AdmissionBasis, AdmissionCoordinate, DependenceDeclaration, LatentCauseDeclaration,
    MECHANISM_VALUE_FUNCTIONAL, MechanismCompositionDeclaration, MechanismDeclaration,
    MechanismOriginKind, TransportAdmission, check_mechanism_composition,
};
use crate::quantity::{QuantityRole, ScientificQuantity};
use crate::transform::{SemanticLayer, TransformEffect, TransformIntent, intent_effects};

fn quantity(
    variable: &str,
    role: QuantityRole,
    population: &str,
    regime: &str,
) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: format!("label of {variable}"),
        role,
        units: "kg".into(),
        population_id: population.into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: MECHANISM_VALUE_FUNCTIONAL.into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn mech_in(
    variable: &str,
    parents: &[&str],
    population: &str,
    regime: &str,
    artifact: &str,
    evidence: &str,
) -> MechanismDeclaration {
    MechanismDeclaration {
        output: quantity(variable, QuantityRole::Outcome, population, regime),
        parents: parents
            .iter()
            .map(|p| quantity(p, QuantityRole::Outcome, population, regime))
            .collect(),
        conditioning_variable_ids: parents.iter().map(|p| (*p).to_owned()).collect(),
        origin: MechanismOriginKind::Fitted,
        artifact_id: artifact.into(),
        evidence_id: evidence.into(),
        latent_causes: Vec::new(),
    }
}

fn mech(variable: &str, artifact: &str, evidence: &str) -> MechanismDeclaration {
    mech_in(variable, &[], "pop", "obs", artifact, evidence)
}

fn observations(range: std::ops::Range<u32>) -> Vec<ObservationId> {
    range.map(|i| ObservationId::from_key("unit", &i.to_le_bytes())).collect()
}

fn add(ledger: &mut EvidenceLedger, label: &str, rows: std::ops::Range<u32>) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new(label, SourceKind::ObservationSet)
                .with_observations(observations(rows)),
        )
        .unwrap()
}

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn only_detail(
    result: Result<impl std::fmt::Debug, Vec<MechanismRevisionRefusal>>,
) -> Vec<&'static str> {
    let refusals = result.unwrap_err();
    for refusal in &refusals {
        refusal.to_external().validate().expect("a well formed registered refusal");
    }
    refusals.iter().map(|r| r.detail).collect()
}

// ---- classification ------------------------------------------------------------------

#[test]
fn a_new_fit_under_the_same_coordinate_is_a_statistical_realization() {
    let previous = mech("y", "fit:1", "data:1");
    let mut next = mech("y", "fit:2", "data:2");
    next.output.variable_name = "renamed".into();
    let class = classify_revision(&previous, &next);
    assert_eq!(class.classes(), [RevisionClass::StatisticalRealization]);
    assert!(class.is_statistical_realization_only());
    assert!(!class.requires_reidentification());
    assert_eq!(class.effects(), [TransformEffect::RequiresReestimation]);
}

#[test]
fn each_coordinate_axis_is_its_own_class() {
    let previous = mech("y", "fit:1", "data:1");
    let mut regime = previous.clone();
    regime.output.regime_id = "do(x=1)".into();
    let mut population = previous.clone();
    population.output.population_id = "other".into();
    let mut horizon = previous.clone();
    horizon.output.horizon = 2;
    let mut units = previous.clone();
    units.output.units = "g".into();
    let mut structure = previous.clone();
    structure.parents.push(quantity("z", QuantityRole::Outcome, "pop", "obs"));
    structure.conditioning_variable_ids.push("z".into());
    let mut latent = previous.clone();
    latent.latent_causes.push(LatentCauseDeclaration {
        latent_id: "u".into(),
        shared_with_variable_ids: vec!["w".into()],
    });
    let cases = [
        (regime, RevisionClass::Intervention),
        (population, RevisionClass::Population),
        (horizon, RevisionClass::Horizon),
        (units, RevisionClass::Context),
        (structure, RevisionClass::Structure),
        (latent, RevisionClass::Structure),
    ];
    for (next, expected) in cases {
        let class = classify_revision(&previous, &next);
        assert_eq!(class.classes(), [expected], "{expected:?}");
        assert!(class.requires_reidentification());
        assert_eq!(class.effects(), [TransformEffect::RequiresReidentification]);
    }
}

#[test]
fn several_classes_apply_at_once_and_a_moved_parent_counts() {
    let previous = mech_in("y", &["x"], "pop", "obs", "fit:1", "data:1");
    let mut next = previous.clone();
    next.output.population_id = "other".into();
    next.parents[0].horizon = 1;
    let class = classify_revision(&previous, &next);
    assert_eq!(class.classes(), [RevisionClass::Population, RevisionClass::Horizon]);
    assert!(class.has(RevisionClass::Population));
    assert!(!class.is_statistical_realization_only());
}

#[test]
fn a_retirement_invalidates() {
    let class = classify_retirement();
    assert!(class.is_retirement());
    assert_eq!(class.effects(), [TransformEffect::Invalidates]);
}

#[test]
fn intents_follow_the_operation_and_the_classification() {
    let previous = mech("y", "fit:1", "data:1");
    let same = classify_revision(&previous, &mech("y", "fit:2", "data:2"));
    let mut moved = previous.clone();
    moved.output.horizon = 3;
    let moved = classify_revision(&previous, &moved);
    let mut restructured = previous.clone();
    restructured.parents.push(quantity("z", QuantityRole::Outcome, "pop", "obs"));
    let restructured = classify_revision(&previous, &restructured);
    assert_eq!(revision_intent(&RevisionOperation::Refit, &same), TransformIntent::RefitMechanism);
    assert_eq!(
        revision_intent(&RevisionOperation::Refit, &moved),
        TransformIntent::SpecializeMechanism
    );
    assert_eq!(
        revision_intent(&RevisionOperation::Refit, &restructured),
        TransformIntent::ReviseMechanismStructure
    );
    assert_eq!(
        revision_intent(&RevisionOperation::Retire, &classify_retirement()),
        TransformIntent::RetireMechanism
    );
    assert_eq!(
        revision_intent(
            &RevisionOperation::Supersede { by: MechanismVersionId::from_digest(digest(1)) },
            &same
        ),
        TransformIntent::SupersedeMechanism
    );
}

#[test]
fn the_new_intents_have_consistent_layer_effects() {
    let refit = intent_effects(TransformIntent::RefitMechanism);
    let identification = refit.iter().find(|l| l.layer == SemanticLayer::Identification).unwrap();
    assert_eq!(&*identification.effects, [TransformEffect::Preserves]);
    for intent in [
        TransformIntent::SpecializeMechanism,
        TransformIntent::ReviseMechanismStructure,
        TransformIntent::SupersedeMechanism,
    ] {
        let layers = intent_effects(intent);
        let identification =
            layers.iter().find(|l| l.layer == SemanticLayer::Identification).unwrap();
        assert!(identification.effects.contains(&TransformEffect::RequiresReidentification));
    }
    let retired = intent_effects(TransformIntent::RetireMechanism);
    assert!(retired.iter().all(|l| !l.effects.contains(&TransformEffect::Refused)));
    assert_eq!(TransformIntent::RetireMechanism.as_str(), "retire_mechanism");
}

// ---- version identity and lineage -----------------------------------------------------

#[test]
fn a_version_identity_ignores_labels_and_set_order() {
    let mut a = mech_in("y", &["x", "z"], "pop", "obs", "fit:1", "data:1");
    let mut b = a.clone();
    b.parents.reverse();
    b.conditioning_variable_ids.reverse();
    b.output.variable_name = "another label".into();
    let first = mechanism_version_id(&a, &[], &RevisionOperation::Introduce);
    assert_eq!(first, mechanism_version_id(&b, &[], &RevisionOperation::Introduce));
    a.artifact_id = "fit:2".into();
    assert_ne!(first, mechanism_version_id(&a, &[], &RevisionOperation::Introduce));
    assert_ne!(first, mechanism_version_id(&b, &[], &RevisionOperation::Refit));
    let parent = MechanismVersionId::from_digest(digest(9));
    assert_ne!(first, mechanism_version_id(&b, &[parent], &RevisionOperation::Introduce));
    assert_eq!(
        mechanism_version_id(&b, &[parent, parent], &RevisionOperation::Refit),
        mechanism_version_id(&b, &[parent], &RevisionOperation::Refit)
    );
    assert_eq!(MechanismVersionId::from_hex(&first.to_hex()), Some(first));
}

#[test]
fn refit_supersedes_and_keeps_one_live_version() {
    let mut lineage = MechanismLineage::new();
    let v1 = lineage.apply(MechanismRevision::introduce(mech("y", "fit:1", "data:1"))).unwrap();
    let v2 = lineage.apply(MechanismRevision::refit(v1, mech("y", "fit:2", "data:2"))).unwrap();
    assert_eq!(lineage.version(v1).unwrap().status, VersionStatus::Superseded { by: v2 });
    assert_eq!(lineage.live().map(|v| v.id).collect::<Vec<_>>(), [v2]);
    assert_eq!(lineage.version(v2).unwrap().parents, [v1]);
    // The superseded version cannot be revised again.
    let again = lineage.apply(MechanismRevision::refit(v1, mech("y", "fit:3", "data:3")));
    assert_eq!(again.unwrap_err().detail, detail::LINEAGE_NOT_LIVE);
    // A refused revision leaves the lineage unchanged.
    assert_eq!(lineage.len(), 2);
}

#[test]
fn a_refit_cannot_change_the_variable_or_the_context() {
    let mut lineage = MechanismLineage::new();
    let v1 = lineage.apply(MechanismRevision::introduce(mech("y", "fit:1", "data:1"))).unwrap();
    let elsewhere = mech_in("y", &[], "other", "obs", "fit:2", "data:2");
    let err = lineage.apply(MechanismRevision::refit(v1, elsewhere)).unwrap_err();
    assert_eq!(err.detail, detail::LINEAGE_REFIT_SLOT_CHANGED);
    let other_variable = mech("w", "fit:2", "data:2");
    let err = lineage.apply(MechanismRevision::refit(v1, other_variable)).unwrap_err();
    assert_eq!(err.detail, detail::LINEAGE_REFIT_SLOT_CHANGED);
}

#[test]
fn a_specialization_keeps_its_parent_live_in_another_context() {
    let mut lineage = MechanismLineage::new();
    let base = lineage.apply(MechanismRevision::introduce(mech("y", "fit:1", "data:1"))).unwrap();
    let child_decl = mech_in("y", &[], "site_a", "obs", "fit:a", "data:a");
    let context = RevisionContext::of(&child_decl.output);
    let child = lineage
        .apply(MechanismRevision::specialize(base, context.clone(), child_decl.clone()))
        .unwrap();
    assert_eq!(lineage.live().count(), 2);
    assert_eq!(lineage.version(child).unwrap().parents, [base]);
    assert_eq!(lineage.live_in_slot("y", &context).len(), 1);
    // Declaring another context than the output's, or the parent's own context, is refused.
    let wrong = RevisionContext { population_id: "site_b".into(), regime_id: "obs".into() };
    let err = lineage.apply(MechanismRevision::specialize(base, wrong, child_decl)).unwrap_err();
    assert_eq!(err.detail, detail::LINEAGE_SPECIALIZE_CONTEXT_MISMATCH);
    let same = RevisionContext { population_id: "pop".into(), regime_id: "obs".into() };
    let err = lineage
        .apply(MechanismRevision::specialize(base, same, mech("y", "fit:z", "data:z")))
        .unwrap_err();
    assert_eq!(err.detail, detail::LINEAGE_SPECIALIZE_CONTEXT_MISMATCH);
}

#[test]
fn two_live_versions_of_a_slot_need_an_explicit_alternative() {
    let mut lineage = MechanismLineage::new();
    lineage.apply(MechanismRevision::introduce(mech("y", "fit:1", "data:1"))).unwrap();
    let err =
        lineage.apply(MechanismRevision::introduce(mech("y", "fit:2", "data:2"))).unwrap_err();
    assert_eq!(err.detail, detail::LINEAGE_LIVE_SLOT_CONFLICT);
    let base = lineage.live().next().unwrap().id;
    let alt = lineage
        .apply(MechanismRevision::add_alternative(base, mech("y", "fit:alt", "data:alt")))
        .unwrap();
    assert_eq!(lineage.live().count(), 2);
    assert_eq!(lineage.version(alt).unwrap().operation, RevisionOperation::AddAlternative);
}

#[test]
fn merge_supersedes_parents_that_share_one_output_coordinate() {
    let mut lineage = MechanismLineage::new();
    let base = lineage.apply(MechanismRevision::introduce(mech("y", "fit:1", "data:1"))).unwrap();
    let alt = lineage
        .apply(MechanismRevision::add_alternative(base, mech("y", "fit:alt", "data:alt")))
        .unwrap();
    let merged = lineage
        .apply(MechanismRevision::merge(vec![alt, base], mech("y", "fit:m", "data:m")))
        .unwrap();
    assert_eq!(lineage.live().map(|v| v.id).collect::<Vec<_>>(), [merged]);
    assert_eq!(lineage.version(base).unwrap().status, VersionStatus::Superseded { by: merged });

    // One parent is not a merge; another coordinate is refused.
    let err = lineage
        .apply(MechanismRevision::merge(vec![merged], mech("y", "fit:n", "data:n")))
        .unwrap_err();
    assert_eq!(err.detail, detail::LINEAGE_MERGE_ARITY);
    let mut lineage = MechanismLineage::new();
    let a = lineage.apply(MechanismRevision::introduce(mech("y", "fit:1", "data:1"))).unwrap();
    let b = lineage
        .apply(MechanismRevision::introduce(mech_in("y", &[], "site", "obs", "fit:2", "data:2")))
        .unwrap();
    let err = lineage
        .apply(MechanismRevision::merge(vec![a, b], mech("y", "fit:m", "data:m")))
        .unwrap_err();
    assert_eq!(err.detail, detail::LINEAGE_MERGE_COORDINATE_MISMATCH);
}

#[test]
fn supersede_and_retire_need_live_targets_and_a_retired_version_is_never_a_parent() {
    let mut lineage = MechanismLineage::new();
    let base = lineage.apply(MechanismRevision::introduce(mech("y", "fit:1", "data:1"))).unwrap();
    let alt = lineage
        .apply(MechanismRevision::add_alternative(base, mech("y", "fit:alt", "data:alt")))
        .unwrap();
    lineage.apply(MechanismRevision::supersede(base, alt)).unwrap();
    assert_eq!(lineage.version(base).unwrap().status, VersionStatus::Superseded { by: alt });
    // A superseded version cannot be retired or superseded again.
    assert_eq!(
        lineage.apply(MechanismRevision::retire(base)).unwrap_err().detail,
        detail::LINEAGE_NOT_LIVE
    );
    // Superseding by itself or by another variable is refused.
    assert_eq!(
        lineage.apply(MechanismRevision::supersede(alt, alt)).unwrap_err().detail,
        detail::LINEAGE_SUPERSEDE_TARGET_MISMATCH
    );
    let w = lineage.apply(MechanismRevision::introduce(mech("w", "fit:w", "data:w"))).unwrap();
    assert_eq!(
        lineage.apply(MechanismRevision::supersede(alt, w)).unwrap_err().detail,
        detail::LINEAGE_SUPERSEDE_TARGET_MISMATCH
    );
    // An unknown version is refused.
    let unknown = MechanismVersionId::from_digest(digest(7));
    assert_eq!(
        lineage.apply(MechanismRevision::retire(unknown)).unwrap_err().detail,
        detail::LINEAGE_UNKNOWN_VERSION
    );
    lineage.apply(MechanismRevision::retire(alt)).unwrap();
    let err =
        lineage.apply(MechanismRevision::refit(alt, mech("y", "fit:3", "data:3"))).unwrap_err();
    assert_eq!(err.detail, detail::LINEAGE_RETIRED_PARENT);
    err.to_external().validate().unwrap();
}

#[test]
fn an_operation_without_what_it_needs_is_refused() {
    let mut lineage = MechanismLineage::new();
    let base = lineage.apply(MechanismRevision::introduce(mech("y", "fit:1", "data:1"))).unwrap();
    let mut shapeless = MechanismRevision::retire(base);
    shapeless.operation = RevisionOperation::Refit;
    assert_eq!(lineage.apply(shapeless).unwrap_err().detail, detail::LINEAGE_OPERATION_SHAPE);
    let blank = mech("w", " ", "data:w");
    assert_eq!(
        lineage.apply(MechanismRevision::introduce(blank)).unwrap_err().detail,
        detail::LINEAGE_DECLARATION_INVALID
    );
    let mut summary = mech("w", "fit:w", "data:w");
    summary.output.functional_id = "mean".into();
    assert_eq!(
        lineage.apply(MechanismRevision::introduce(summary)).unwrap_err().detail,
        detail::LINEAGE_DECLARATION_INVALID
    );
}

#[test]
fn a_stored_lineage_is_rebuilt_and_a_tampered_version_is_refused() {
    let mut lineage = MechanismLineage::new();
    let v1 = lineage.apply(MechanismRevision::introduce(mech("y", "fit:1", "data:1"))).unwrap();
    lineage.apply(MechanismRevision::refit(v1, mech("y", "fit:2", "data:2"))).unwrap();
    let stored: Vec<MechanismVersion> = lineage.versions().cloned().collect();
    let rebuilt = MechanismLineage::from_versions(stored.clone()).unwrap();
    assert_eq!(rebuilt, lineage);
    assert_eq!(rebuilt.identity(), lineage.identity());

    let mut tampered = stored.clone();
    tampered[0].declaration.artifact_id = "fit:forged".into();
    assert!(
        only_detail(MechanismLineage::from_versions(tampered))
            .contains(&detail::LINEAGE_VERSION_ID_MISMATCH)
    );

    let mut repeated = stored.clone();
    repeated.push(stored[0].clone());
    assert_eq!(
        only_detail(MechanismLineage::from_versions(repeated)),
        [detail::LINEAGE_DUPLICATE_VERSION]
    );

    let orphan: Vec<MechanismVersion> =
        stored.into_iter().filter(|v| v.operation == RevisionOperation::Refit).collect();
    assert!(
        only_detail(MechanismLineage::from_versions(orphan))
            .contains(&detail::LINEAGE_UNKNOWN_VERSION)
    );

    // Two live versions of a slot built by hand are a conflict.
    let mut one = MechanismLineage::new();
    let a = one.apply(MechanismRevision::introduce(mech("y", "fit:1", "data:1"))).unwrap();
    let a = one.version(a).unwrap().clone();
    let decl = mech("y", "fit:2", "data:2");
    let id = mechanism_version_id(&decl, &[], &RevisionOperation::Introduce);
    let b = MechanismVersion {
        id,
        declaration: decl,
        parents: Vec::new(),
        operation: RevisionOperation::Introduce,
        status: VersionStatus::Live,
    };
    assert_eq!(
        only_detail(MechanismLineage::from_versions(vec![a, b])),
        [detail::LINEAGE_LIVE_SLOT_CONFLICT]
    );
}

#[test]
fn the_lineage_identity_is_stable_across_construction_order_and_binds_model_routes_only() {
    let build = |order: &[&str]| {
        let mut lineage = MechanismLineage::new();
        for variable in order {
            lineage
                .apply(MechanismRevision::introduce(mech(
                    variable,
                    &format!("fit:{variable}"),
                    &format!("data:{variable}"),
                )))
                .unwrap();
        }
        lineage
    };
    let forward = build(&["x", "y", "z"]);
    let backward = build(&["z", "y", "x"]);
    assert_eq!(forward.identity(), backward.identity());
    assert_ne!(forward.identity(), build(&["x", "y"]).identity());

    let mut moved = forward.clone();
    let y = moved.live().find(|v| v.declaration.output.variable_id == "y").unwrap().id;
    moved.apply(MechanismRevision::retire(y)).unwrap();
    assert_ne!(moved.identity(), forward.identity());

    assert_eq!(forward.lineage_binding(RevisionRoute::ModelConditional), Some(forward.identity()));
    assert_eq!(forward.lineage_binding(RevisionRoute::GraphIdentified), None);
    assert_eq!(moved.lineage_binding(RevisionRoute::GraphIdentified), None);
}

// ---- memberships ---------------------------------------------------------------------

struct Sources {
    ledger: EvidenceLedger,
    proposal: SourceId,
    fit: SourceId,
    selection: SourceId,
    validation: SourceId,
}

fn sources() -> Sources {
    let mut ledger = EvidenceLedger::new();
    let proposal = add(&mut ledger, "proposal", 0..10);
    let fit = add(&mut ledger, "fit", 10..20);
    let selection = add(&mut ledger, "selection", 20..30);
    let validation = add(&mut ledger, "validation", 30..40);
    Sources { ledger, proposal, fit, selection, validation }
}

fn memberships(s: &Sources) -> Vec<EvidenceMembership> {
    vec![
        EvidenceMembership::new(EvidenceRole::Proposal, [s.proposal]),
        EvidenceMembership::new(EvidenceRole::Fit, [s.fit]),
        EvidenceMembership::new(EvidenceRole::Selection, [s.selection]),
        EvidenceMembership::new(EvidenceRole::Validation, [s.validation]),
    ]
}

#[test]
fn disjoint_roles_pass_and_report_nothing() {
    let s = sources();
    let report = check_stacking_memberships(&s.ledger, &memberships(&s)).unwrap();
    assert!(report.declared_reuse().is_empty());
    assert!(report.retired_sources().is_empty());
    assert!(report.unresolved().is_empty());
}

#[test]
fn validation_that_overlaps_fit_selection_or_proposal_is_refused_even_when_declared() {
    let mut s = sources();
    let overlapping_fit = add(&mut s.ledger, "validation overlapping fit", 15..35);
    let overlapping_selection = add(&mut s.ledger, "validation overlapping selection", 25..45);
    let overlapping_proposal = add(&mut s.ledger, "validation overlapping proposal", 5..45);
    let cases = [
        (overlapping_fit, detail::MEMBERSHIP_VALIDATION_OVERLAPS_FIT),
        (overlapping_selection, detail::MEMBERSHIP_VALIDATION_OVERLAPS_SELECTION),
    ];
    for (validation, expected) in cases {
        let mut members = memberships(&s);
        members[3] =
            EvidenceMembership::new(EvidenceRole::Validation, [validation]).with_declared_reuse();
        let found = only_detail(check_memberships(&s.ledger, &members));
        assert!(found.contains(&expected), "{found:?}");
    }
    let mut members = vec![
        EvidenceMembership::new(EvidenceRole::Proposal, [s.proposal]),
        EvidenceMembership::new(EvidenceRole::Validation, [overlapping_proposal]),
    ];
    members[0] = members[0].clone().with_declared_reuse();
    let found = only_detail(check_memberships(&s.ledger, &members));
    assert!(found.contains(&detail::MEMBERSHIP_VALIDATION_OVERLAPS_PROPOSAL));

    // The same source in two roles is shared by construction.
    let same = vec![
        EvidenceMembership::new(EvidenceRole::Fit, [s.fit]),
        EvidenceMembership::new(EvidenceRole::Validation, [s.fit]),
    ];
    assert_eq!(
        only_detail(check_memberships(&s.ledger, &same)),
        [detail::MEMBERSHIP_VALIDATION_OVERLAPS_FIT]
    );
}

#[test]
fn validation_whose_overlap_cannot_be_computed_is_refused() {
    let mut s = sources();
    let undeclared = s
        .ledger
        .add_source(SourceDeclaration::new("undeclared rows", SourceKind::ObservationSet))
        .unwrap();
    let members = vec![
        EvidenceMembership::new(EvidenceRole::Fit, [s.fit]),
        EvidenceMembership::new(EvidenceRole::Validation, [undeclared]),
    ];
    assert_eq!(
        only_detail(check_memberships(&s.ledger, &members)),
        [detail::MEMBERSHIP_VALIDATION_OVERLAP_UNKNOWN]
    );
}

#[test]
fn a_missing_validation_role_is_refused_for_stacking() {
    let s = sources();
    let members = vec![EvidenceMembership::new(EvidenceRole::Fit, [s.fit])];
    assert_eq!(
        only_detail(check_stacking_memberships(&s.ledger, &members)),
        [detail::MEMBERSHIP_VALIDATION_MISSING]
    );
    assert!(check_memberships(&s.ledger, &members).is_ok());
}

#[test]
fn proposal_and_fit_reuse_is_refused_unless_declared_and_then_surfaced() {
    let mut s = sources();
    let reused = add(&mut s.ledger, "proposal rows reused in the fit", 5..15);
    let undeclared = vec![
        EvidenceMembership::new(EvidenceRole::Proposal, [s.proposal]),
        EvidenceMembership::new(EvidenceRole::Fit, [reused]),
    ];
    assert_eq!(
        only_detail(check_memberships(&s.ledger, &undeclared)),
        [detail::MEMBERSHIP_UNDECLARED_REUSE]
    );
    let declared = vec![
        EvidenceMembership::new(EvidenceRole::Proposal, [s.proposal]),
        EvidenceMembership::new(EvidenceRole::Fit, [reused]).with_declared_reuse(),
    ];
    let report = check_memberships(&s.ledger, &declared).unwrap();
    assert_eq!(report.declared_reuse().len(), 1);
    let record = &report.declared_reuse()[0];
    assert_eq!((record.first, record.second), (EvidenceRole::Proposal, EvidenceRole::Fit));
    assert_eq!(record.shared, Some(5));
}

#[test]
fn undecidable_overlap_outside_validation_stays_an_unresolved_issue() {
    let mut s = sources();
    let undeclared = s
        .ledger
        .add_source(SourceDeclaration::new("undeclared rows", SourceKind::ObservationSet))
        .unwrap();
    let members = vec![
        EvidenceMembership::new(EvidenceRole::Proposal, [undeclared]),
        EvidenceMembership::new(EvidenceRole::Fit, [s.fit]),
    ];
    let report = check_memberships(&s.ledger, &members).unwrap();
    assert!(matches!(
        report.unresolved(),
        [UnresolvedRevisionIssue::EvidenceOverlap {
            first: EvidenceRole::Proposal,
            second: EvidenceRole::Fit,
            ..
        }]
    ));
}

#[test]
fn retired_and_unknown_sources_are_surfaced_or_refused() {
    let mut s = sources();
    s.ledger.withdraw_source(s.fit, "bad extract").unwrap();
    let report = check_memberships(&s.ledger, &memberships(&s)).unwrap();
    assert_eq!(report.retired_sources().len(), 1);
    assert_eq!(report.retired_sources()[0].standing, "withdrawn");
    assert_eq!(report.retired_sources()[0].role, EvidenceRole::Fit);

    let stranger = SourceId::from_digest(digest(3));
    let members = vec![EvidenceMembership::new(EvidenceRole::Fit, [stranger])];
    assert_eq!(
        only_detail(check_memberships(&s.ledger, &members)),
        [detail::MEMBERSHIP_SOURCE_UNKNOWN]
    );
    let repeated = vec![
        EvidenceMembership::new(EvidenceRole::Fit, [s.fit]),
        EvidenceMembership::new(EvidenceRole::Fit, [s.selection]),
        EvidenceMembership::new(EvidenceRole::Selection, Vec::new()),
    ];
    let found = only_detail(check_memberships(&s.ledger, &repeated));
    assert!(found.contains(&detail::MEMBERSHIP_ROLE_REPEATED));
    assert!(found.contains(&detail::MEMBERSHIP_SOURCES_EMPTY));
}

// ---- identification reuse ------------------------------------------------------------

fn plan(
    mechanisms: Vec<MechanismDeclaration>,
    edges: &[(&str, &str)],
    admissions: Vec<TransportAdmission>,
    target_population: &str,
) -> crate::mechanism_composition::MechanismCompositionPlan {
    check_mechanism_composition(&MechanismCompositionDeclaration {
        target_population_id: target_population.into(),
        target_regime_id: "obs".into(),
        mechanisms,
        edges: edges.iter().map(|(p, c)| ((*p).to_owned(), (*c).to_owned())).collect(),
        admissions,
        dependence: DependenceDeclaration::Unknown,
        admit_declared_mechanisms: false,
    })
    .unwrap()
}

fn invariance(variable: &str, assumption: &str) -> TransportAdmission {
    TransportAdmission {
        variable_id: variable.into(),
        coordinate: AdmissionCoordinate::Population,
        source_id: "site".into(),
        target_id: "pop".into(),
        basis: AdmissionBasis::DeclaredInvariance { assumption_id: assumption.into() },
    }
}

fn base_plan(
    artifact: &str,
    evidence: &str,
) -> crate::mechanism_composition::MechanismCompositionPlan {
    plan(
        vec![
            mech_in("x", &[], "pop", "obs", "fit:x", "data:x"),
            mech_in("y", &["x"], "pop", "obs", artifact, evidence),
        ],
        &[("x", "y")],
        Vec::new(),
        "pop",
    )
}

#[test]
fn a_derivation_is_reused_only_while_target_and_premises_hold() {
    let target = *digest(1).as_bytes();
    let premises = MechanismPremises::from_plan(&base_plan("fit:y1", "data:y1"));
    let refit = MechanismPremises::from_plan(&base_plan("fit:y2", "data:y2"));
    // A refit that changes only the fit and its evidence leaves the premises unchanged.
    assert_eq!(premises.digest(), refit.digest());
    assert!(
        check_identification_reuse(&target, premises.digest(), &target, refit.digest())
            .is_reusable()
    );
    let reuse = IdentificationBasis::new(target, premises.clone())
        .reuse_against(&IdentificationBasis::new(target, refit));
    assert_eq!(reuse, IdentificationReuse::Reusable);
    assert!(reuse.require_reusable().is_ok());

    // A changed target is named.
    let other_target = *digest(2).as_bytes();
    let changed =
        check_identification_reuse(&target, premises.digest(), &other_target, premises.digest());
    assert_eq!(changed.obligations(), [IdentificationObligation::TargetChanged]);
    assert_eq!(only_detail(changed.require_reusable()), [detail::REUSE_TARGET_CHANGED]);

    // Changed premises are named from the digest alone, and in detail from the premises.
    let narrower = MechanismPremises::from_plan(&plan(
        vec![
            mech_in("x", &[], "pop", "obs", "fit:x", "data:x"),
            mech_in("y", &[], "pop", "obs", "fit:y", "data:y"),
        ],
        &[],
        Vec::new(),
        "pop",
    ));
    let digest_only =
        check_identification_reuse(&target, premises.digest(), &target, narrower.digest());
    assert_eq!(digest_only.obligations(), [IdentificationObligation::PremisesChanged]);
    let detailed = IdentificationBasis::new(target, premises.clone())
        .reuse_against(&IdentificationBasis::new(target, narrower));
    assert_eq!(
        detailed.obligations(),
        [IdentificationObligation::MechanismParentsChanged { variable_id: "y".into() }]
    );
    assert_eq!(only_detail(detailed.require_reusable()), [detail::REUSE_MECHANISM_PARENTS_CHANGED]);
}

#[test]
fn a_changed_admission_or_context_or_mechanism_set_is_a_named_obligation() {
    let target = *digest(1).as_bytes();
    let admitted = |assumption: &str| {
        MechanismPremises::from_plan(&plan(
            vec![
                mech_in("x", &[], "pop", "obs", "fit:x", "data:x"),
                mech_in("y", &["x"], "site", "obs", "fit:y", "data:y"),
            ],
            &[("x", "y")],
            vec![invariance("y", assumption)],
            "pop",
        ))
    };
    let first = admitted("assumption:a");
    let second = admitted("assumption:b");
    let reuse = IdentificationBasis::new(target, first.clone())
        .reuse_against(&IdentificationBasis::new(target, second));
    assert_eq!(
        reuse.obligations(),
        [IdentificationObligation::InvarianceAdmissionChanged { variable_id: "y".into() }]
    );
    let in_target = MechanismPremises::from_plan(&base_plan("fit:y", "data:y"));
    let reuse = IdentificationBasis::new(target, first)
        .reuse_against(&IdentificationBasis::new(target, in_target.clone()));
    assert!(
        reuse.obligations().contains(&IdentificationObligation::MechanismContextChanged {
            variable_id: "y".into()
        })
    );
    let fewer = MechanismPremises::from_plan(&plan(
        vec![mech_in("x", &[], "pop", "obs", "fit:x", "data:x")],
        &[],
        Vec::new(),
        "pop",
    ));
    let reuse = IdentificationBasis::new(target, in_target)
        .reuse_against(&IdentificationBasis::new(target, fewer));
    assert!(
        reuse
            .obligations()
            .contains(&IdentificationObligation::MechanismSetChanged { variable_id: "y".into() })
    );
    for refusal in reuse.refusals() {
        refusal.to_external().validate().unwrap();
    }
}

// ---- outcome -------------------------------------------------------------------------

#[test]
fn the_outcome_keeps_unresolved_issues_as_typed_data() {
    let previous = mech("y", "fit:1", "data:1");
    let mut next = previous.clone();
    next.output.horizon = 2;
    let target = *digest(1).as_bytes();
    let reuse = check_identification_reuse(&target, digest(1), &target, digest(2));
    let outcome = assess_revision(None, &previous, &next, reuse, None);
    assert!(!outcome.is_settled());
    assert!(matches!(
        outcome.unresolved.as_slice(),
        [UnresolvedRevisionIssue::OpenIdentification { obligations }]
            if obligations == &[IdentificationObligation::PremisesChanged]
    ));
    let outcome = outcome
        .with_issue(UnresolvedRevisionIssue::Confounding {
            variable_id: "y".into(),
            detail: "shared cause with x".into(),
        })
        .with_issue(UnresolvedRevisionIssue::UnsupportedSpecialization {
            context: RevisionContext { population_id: "site".into(), regime_id: "obs".into() },
            reason: "no admission".into(),
        })
        .with_issue(UnresolvedRevisionIssue::IncompatibleJointLaw {
            detail: "law:a vs law:b".into(),
        });
    let names: Vec<&str> = outcome.unresolved.iter().map(UnresolvedRevisionIssue::as_str).collect();
    assert_eq!(names.len(), 4);
    assert!(names.contains(&"open_identification") && names.contains(&"incompatible_joint_law"));
    for refusal in outcome.refusals() {
        refusal.to_external().validate().unwrap();
    }

    // A refit that changes nothing and keeps its premises leaves nothing open.
    let same = assess_revision(
        None,
        &previous,
        &mech("y", "fit:2", "data:2"),
        IdentificationReuse::Reusable,
        None,
    );
    assert!(same.is_settled());
    assert!(same.classification.is_statistical_realization_only());
}

#[test]
fn an_undecided_overlap_is_carried_into_the_outcome() {
    let mut s = sources();
    let undeclared = s
        .ledger
        .add_source(SourceDeclaration::new("undeclared rows", SourceKind::ObservationSet))
        .unwrap();
    let report = check_memberships(
        &s.ledger,
        &[
            EvidenceMembership::new(EvidenceRole::Proposal, [undeclared]),
            EvidenceMembership::new(EvidenceRole::Fit, [s.fit]),
        ],
    )
    .unwrap();
    let previous = mech("y", "fit:1", "data:1");
    let outcome = assess_revision(
        None,
        &previous,
        &mech("y", "fit:2", "data:2"),
        IdentificationReuse::Reusable,
        Some(report),
    );
    assert!(matches!(
        outcome.unresolved.as_slice(),
        [UnresolvedRevisionIssue::EvidenceOverlap { .. }]
    ));
}

// ---- pooling -------------------------------------------------------------------------

fn member(byte: u8, population: &str, evidence: &[SourceId]) -> PoolingMember {
    PoolingMember {
        version: MechanismVersionId::from_digest(digest(byte)),
        output: quantity("y", QuantityRole::Outcome, population, "obs"),
        evidence: evidence.to_vec(),
    }
}

fn declared() -> Exchangeability {
    Exchangeability::Declared { assumption_id: "assumption:sites_exchangeable".into() }
}

#[test]
fn pooling_is_admitted_for_declared_exchangeability_over_disjoint_evidence() {
    let mut ledger = EvidenceLedger::new();
    let parent_rows = add(&mut ledger, "parent", 0..10);
    let a = add(&mut ledger, "site a", 10..20);
    let b = add(&mut ledger, "site b", 20..30);
    let parent = member(1, "all", &[parent_rows]);
    let children = [member(3, "site_b", &[b]), member(2, "site_a", &[a])];
    let before = ledger.state_digest();
    let admitted = check_pooling_admission(&ledger, &parent, &children, &declared()).unwrap();
    assert_eq!(ledger.state_digest(), before, "the gate never changes the ledger");
    assert_eq!(admitted.children, [children[1].version, children[0].version]);
    assert_eq!(admitted.evidence.len(), 3);
    let reversed = [children[1].clone(), children[0].clone()];
    let again = check_pooling_admission(&ledger, &parent, &reversed, &declared()).unwrap();
    assert_eq!(admitted.identity(), again.identity());
}

#[test]
fn pooling_refuses_undeclared_exchangeability_and_malformed_members() {
    let mut ledger = EvidenceLedger::new();
    let parent_rows = add(&mut ledger, "parent", 0..10);
    let a = add(&mut ledger, "site a", 10..20);
    let parent = member(1, "all", &[parent_rows]);
    let child = member(2, "site_a", &[a]);
    for exchangeability in
        [Exchangeability::Undeclared, Exchangeability::Declared { assumption_id: "  ".into() }]
    {
        assert_eq!(
            only_detail(check_pooling_admission(
                &ledger,
                &parent,
                std::slice::from_ref(&child),
                &exchangeability
            )),
            [detail::POOLING_EXCHANGEABILITY_UNDECLARED]
        );
    }
    assert_eq!(
        only_detail(check_pooling_admission(&ledger, &parent, &[], &declared())),
        [detail::POOLING_NO_CHILDREN]
    );
    assert_eq!(
        only_detail(check_pooling_admission(
            &ledger,
            &parent,
            &[child.clone(), child.clone()],
            &declared()
        )),
        [detail::POOLING_MEMBER_REPEATED]
    );
    let mut other_units = child;
    other_units.output.units = "g".into();
    assert_eq!(
        only_detail(check_pooling_admission(&ledger, &parent, &[other_units], &declared())),
        [detail::POOLING_COORDINATE_MISMATCH]
    );
}

#[test]
fn pooling_refuses_what_the_ledger_refuses() {
    let mut ledger = EvidenceLedger::new();
    let parent_rows = add(&mut ledger, "parent", 0..10);
    let overlapping = add(&mut ledger, "overlaps the parent", 5..15);
    let undeclared = ledger
        .add_source(SourceDeclaration::new("undeclared rows", SourceKind::ObservationSet))
        .unwrap();
    let retired = add(&mut ledger, "retired", 40..50);
    ledger.withdraw_source(retired, "retracted").unwrap();
    let parent = member(1, "all", &[parent_rows]);
    let cases = [
        (overlapping, detail::POOLING_EVIDENCE_DOUBLE_COUNTED),
        (undeclared, detail::POOLING_EVIDENCE_OVERLAP_UNKNOWN),
        (retired, detail::POOLING_SOURCE_RETIRED),
    ];
    for (source, expected) in cases {
        let child = member(2, "site_a", &[source]);
        assert_eq!(
            only_detail(check_pooling_admission(&ledger, &parent, &[child], &declared())),
            [expected]
        );
    }
    // One source alone is not a pooling the ledger can make.
    let alone = member(1, "all", &[parent_rows]);
    let child = member(2, "site_a", &[]);
    assert_eq!(
        only_detail(check_pooling_admission(&ledger, &alone, &[child], &declared())),
        [detail::POOLING_LEDGER_REFUSED]
    );
}

// ---- revalidation --------------------------------------------------------------------

struct World {
    ledger: EvidenceLedger,
    lineage: MechanismLineage,
    y1: MechanismVersionId,
    s1: SourceId,
}

fn world() -> World {
    let mut ledger = EvidenceLedger::new();
    let s1 = add(&mut ledger, "fit rows", 0..10);
    let mut lineage = MechanismLineage::new();
    let y1 = lineage.apply(MechanismRevision::introduce(mech("y", "fit:1", &s1.to_hex()))).unwrap();
    World { ledger, lineage, y1, s1 }
}

fn claims(versions: &[MechanismVersionId], derivation: u8) -> Vec<RevisionClaim> {
    let mut effect = RevisionClaim::new(
        "effect",
        RevisionClaimKind::Result,
        digest(10),
        digest(20),
        RevisionRoute::ModelConditional,
    );
    effect.versions = versions.to_vec();
    effect.derivation = Some(digest(derivation));
    let mut decision = RevisionClaim::new(
        "decision",
        RevisionClaimKind::Decision,
        digest(11),
        digest(21),
        RevisionRoute::ModelConditional,
    );
    decision.versions = versions.to_vec();
    decision.rests_on = vec!["effect".into()];
    let graph_only = RevisionClaim::new(
        "graph_only",
        RevisionClaimKind::Result,
        digest(12),
        digest(22),
        RevisionRoute::GraphIdentified,
    );
    vec![effect, decision, graph_only]
}

fn scene(
    lineage: &MechanismLineage,
    versions: &[MechanismVersionId],
    derivation: u8,
) -> MechanismRevisionScene {
    MechanismRevisionScene {
        lineage: lineage.clone(),
        claims: claims(versions, derivation),
        evidence: std::collections::BTreeMap::new(),
        structure: None,
    }
}

fn classify_all(
    w: &World,
    previous: &MechanismRevisionScene,
    current: &MechanismRevisionScene,
) -> MechanismRevisionRevalidation {
    revalidate_mechanism_revision(previous, current, &w.ledger, &BTreeMap::new()).unwrap()
}

#[test]
fn nothing_changed_leaves_every_claim_valid() {
    let w = world();
    let before = scene(&w.lineage, &[w.y1], 1);
    let result = classify_all(&w, &before, &before.clone());
    assert!(result.claims().all(|c| c.class == Revalidation::StillValid && c.reasons.is_empty()));
    assert_eq!(result.keys_of(Revalidation::StillValid), ["decision", "effect", "graph_only"]);
}

#[test]
fn a_refit_recomputes_and_never_touches_a_graph_identified_claim() {
    let mut w = world();
    let before = scene(&w.lineage, &[w.y1], 1);
    let s2 = add(&mut w.ledger, "refit rows", 10..30);
    let y2 =
        w.lineage.apply(MechanismRevision::refit(w.y1, mech("y", "fit:2", &s2.to_hex()))).unwrap();
    let after = scene(&w.lineage, &[y2], 1);
    let result = classify_all(&w, &before, &after);
    assert_eq!(result.claim("effect").unwrap().class, Revalidation::Recompute);
    assert_eq!(result.claim("decision").unwrap().class, Revalidation::Recompute);
    assert_eq!(result.claim("graph_only").unwrap().class, Revalidation::StillValid);
    assert!(result.claim("effect").unwrap().reasons.iter().all(|r| !r.is_withdrawal()));
    // The graph-identified digest carries no lineage; the model-conditional one does.
    assert_eq!(w.lineage.lineage_binding(RevisionRoute::GraphIdentified), None);
    assert_ne!(
        w.lineage.lineage_binding(RevisionRoute::ModelConditional),
        MechanismLineage::new().lineage_binding(RevisionRoute::ModelConditional)
    );
    let outcomes = result.outcomes();
    assert_eq!(outcomes.len(), 3);
    assert_eq!(result.identity(), classify_all(&w, &before, &after).identity());
}

#[test]
fn a_claim_left_on_a_superseded_version_is_recomputed() {
    let mut w = world();
    let before = scene(&w.lineage, &[w.y1], 1);
    let s2 = add(&mut w.ledger, "refit rows", 10..30);
    w.lineage.apply(MechanismRevision::refit(w.y1, mech("y", "fit:2", &s2.to_hex()))).unwrap();
    let after = scene(&w.lineage, &[w.y1], 1);
    let result = classify_all(&w, &before, &after);
    let effect = result.claim("effect").unwrap();
    assert_eq!(effect.class, Revalidation::Recompute);
    assert!(effect.reasons.contains(&RevisionReason::MechanismSuperseded { version: w.y1 }));
}

#[test]
fn a_revision_that_needs_reidentification_withdraws_a_claim_that_kept_its_derivation() {
    let mut w = world();
    let before = scene(&w.lineage, &[w.y1], 1);
    let s2 = add(&mut w.ledger, "refit rows", 10..30);
    let mut longer = mech("y", "fit:2", &s2.to_hex());
    longer.output.horizon = 3;
    let y2 = w.lineage.apply(MechanismRevision::refit(w.y1, longer)).unwrap();

    let kept = classify_all(&w, &before, &scene(&w.lineage, &[y2], 1));
    let effect = kept.claim("effect").unwrap();
    assert_eq!(effect.class, Revalidation::Withdrawn);
    assert!(effect.reasons.iter().any(|r| matches!(
        r,
        RevisionReason::RequiresReidentification { classes, .. } if classes == "horizon"
    )));
    assert_eq!(kept.claim("decision").unwrap().class, Revalidation::Withdrawn);
    assert_eq!(kept.claim("graph_only").unwrap().class, Revalidation::StillValid);

    // Re-identified: a new derivation, so the claim is recomputed, not withdrawn.
    let renewed = classify_all(&w, &before, &scene(&w.lineage, &[y2], 2));
    assert_eq!(renewed.claim("effect").unwrap().class, Revalidation::Recompute);
}

#[test]
fn a_specialization_leaves_the_claims_on_its_parent_valid() {
    let mut w = world();
    let before = scene(&w.lineage, &[w.y1], 1);
    let site = add(&mut w.ledger, "site rows", 10..30);
    let child = mech_in("y", &[], "site_a", "obs", "fit:a", &site.to_hex());
    let context = RevisionContext::of(&child.output);
    w.lineage.apply(MechanismRevision::specialize(w.y1, context, child)).unwrap();
    let result = classify_all(&w, &before, &scene(&w.lineage, &[w.y1], 1));
    assert!(result.claims().all(|c| c.class == Revalidation::StillValid));
}

#[test]
fn a_claim_that_moves_to_a_specialization_is_withdrawn_for_reidentification() {
    let mut w = world();
    let before = scene(&w.lineage, &[w.y1], 1);
    let site = add(&mut w.ledger, "site rows", 10..30);
    let child = mech_in("y", &[], "site_a", "obs", "fit:a", &site.to_hex());
    let context = RevisionContext::of(&child.output);
    let id = w.lineage.apply(MechanismRevision::specialize(w.y1, context, child)).unwrap();
    let result = classify_all(&w, &before, &scene(&w.lineage, &[id], 1));
    let effect = result.claim("effect").unwrap();
    assert_eq!(effect.class, Revalidation::Withdrawn);
    assert!(effect.reasons.iter().any(|r| matches!(
        r,
        RevisionReason::RequiresReidentification { classes, .. } if classes == "population"
    )));
}

#[test]
fn retiring_a_version_withdraws_what_rests_on_it() {
    let mut w = world();
    let before = scene(&w.lineage, &[w.y1], 1);
    w.lineage.apply(MechanismRevision::retire(w.y1)).unwrap();
    let result = classify_all(&w, &before, &scene(&w.lineage, &[w.y1], 1));
    for key in ["effect", "decision"] {
        let claim = result.claim(key).unwrap();
        assert_eq!(claim.class, Revalidation::Withdrawn);
        assert!(claim.reasons.contains(&RevisionReason::MechanismRetired { version: w.y1 }));
    }
    assert_eq!(result.claim("graph_only").unwrap().class, Revalidation::StillValid);
}

#[test]
fn a_withdrawn_ledger_source_withdraws_the_claims_on_its_versions() {
    let mut w = world();
    let before = scene(&w.lineage, &[w.y1], 1);
    w.ledger.withdraw_source(w.s1, "retracted").unwrap();
    let result = classify_all(&w, &before, &before.clone());
    let effect = result.claim("effect").unwrap();
    assert_eq!(effect.class, Revalidation::Withdrawn);
    assert!(
        effect.reasons.contains(&RevisionReason::EvidenceSourceRetired { source: w.s1.to_hex() })
    );
    assert_eq!(result.claim("graph_only").unwrap().class, Revalidation::StillValid);
}

#[test]
fn an_updated_source_asks_for_recomputation_and_unsupported_claims_are_withdrawn() {
    let mut w = world();
    let before = scene(&w.lineage, &[w.y1], 1);
    w.ledger
        .update_source(
            w.s1,
            SourceDeclaration::new("fit rows", SourceKind::ObservationSet)
                .with_observations(observations(0..20)),
        )
        .unwrap();
    let result = classify_all(&w, &before, &before.clone());
    assert_eq!(result.claim("effect").unwrap().class, Revalidation::Recompute);

    let w = world();
    let mut unsupported = scene(&w.lineage, &[w.y1], 1);
    unsupported.claims[0].support =
        SupportStanding::Unsupported { coordinates: vec!["site_z".into()] };
    let result = classify_all(&w, &scene(&w.lineage, &[w.y1], 1), &unsupported);
    assert_eq!(result.claim("effect").unwrap().class, Revalidation::Withdrawn);
}

#[test]
fn a_scene_that_names_an_unknown_version_does_not_build() {
    let w = world();
    let stranger = MechanismVersionId::from_digest(digest(5));
    let bad = scene(&w.lineage, &[stranger], 1);
    let err = bad.graph().unwrap_err();
    revision_graph_refusal(&err).to_external().validate().unwrap();
}

#[test]
fn names_are_stable() {
    assert_eq!(RevisionClass::StatisticalRealization.as_str(), "statistical_realization");
    assert_eq!(RevisionOperation::Introduce.as_str(), "introduce");
    assert_eq!(VersionStatus::Live.as_str(), "live");
    assert_eq!(EvidenceRole::Validation.as_str(), "validation");
    assert_eq!(MECHANISM_REVISION_STAGE, "revise");
}

// ---- discovery proposals ----------------------------------------------------------------

fn live_of(spec: &[(&str, &[&str])]) -> Vec<LiveMechanism> {
    spec.iter()
        .enumerate()
        .map(|(i, (variable, parents))| LiveMechanism {
            version: MechanismVersionId::from_digest(digest(u8::try_from(i + 1).unwrap())),
            declaration: mech_in(variable, parents, "pop", "obs", "fit:1", "data:1"),
        })
        .collect()
}

fn found(a: &str, b: &str, at_a: DiscoveredMark, at_b: DiscoveredMark) -> DiscoveredEdge {
    let end = |variable: &str, mark| DiscoveredEndpoint {
        variable_id: variable.to_owned(),
        lag: 0,
        mark,
    };
    DiscoveredEdge { a: end(a, at_a), b: end(b, at_b), settled: true }
}

fn arrow(from: &str, to: &str) -> DiscoveredEdge {
    found(from, to, DiscoveredMark::Tail, DiscoveredMark::Arrow)
}

fn view_of(variables: &[&str], edges: Vec<DiscoveredEdge>) -> DiscoveredStructureView {
    DiscoveredStructureView {
        variables: variables.iter().map(|v| (*v).to_owned()).collect(),
        edges,
        ..DiscoveredStructureView::default()
    }
}

fn propose(
    live: &[LiveMechanism],
    structure: &DiscoveredStructureView,
    sources: &[SourceId],
) -> Result<ProposalReport, Vec<MechanismRevisionRefusal>> {
    propose_revisions(&ProposalInput { structure, live, sources, prior_discovery_passes: 0 })
}

fn two_sources() -> (EvidenceLedger, Vec<SourceId>) {
    let mut ledger = EvidenceLedger::new();
    let a = add(&mut ledger, "discovery rows", 0..10);
    (ledger, vec![a])
}

#[test]
fn a_collider_against_a_live_single_parent_proposes_the_added_parent_only() {
    let (_, sources) = two_sources();
    let live = live_of(&[("x", &[]), ("z", &[]), ("m", &["x"])]);
    let structure = view_of(&["x", "z", "m"], vec![arrow("x", "m"), arrow("z", "m")]);
    let report = propose(&live, &structure, &sources).unwrap();
    assert_eq!(report.proposals().len(), 1);
    let proposal = &report.proposals()[0];
    assert_eq!(proposal.kind(), ProposalKind::AddedParent);
    assert_eq!(proposal.changes().len(), 1);
    let change = &proposal.changes()[0];
    assert_eq!(change.variable_id, "m");
    assert_eq!(change.from, live[2].version);
    assert_eq!(change.classification.classes(), [RevisionClass::Structure]);
    assert_eq!(
        change.obligations,
        [IdentificationObligation::MechanismParentsChanged { variable_id: "m".into() }]
    );
    let parents: Vec<&str> =
        change.proposed.parents.iter().map(|p| p.variable_id.as_str()).collect();
    assert_eq!(parents, ["x", "z"]);
    assert_eq!(change.proposed.conditioning_variable_ids, ["x", "z"]);
    assert_eq!(report.unchanged(), ["x"]);
    assert!(report.unresolved().is_empty() && report.not_searched().is_empty());
    assert_eq!(proposal.sources(), sources);
    assert!(proposal.equivalent().is_empty());
}

#[test]
fn a_rediscovered_live_structure_proposes_nothing() {
    let (_, sources) = two_sources();
    let live = live_of(&[("x", &[]), ("y", &["x"])]);
    let structure = view_of(&["x", "y"], vec![arrow("x", "y")]);
    let report = propose(&live, &structure, &sources).unwrap();
    assert!(report.proposals().is_empty() && report.unresolved().is_empty());
    assert_eq!(report.unchanged(), ["x", "y"]);
}

#[test]
fn a_missing_live_parent_edge_proposes_its_removal_unless_the_search_was_incomplete() {
    let (_, sources) = two_sources();
    let live = live_of(&[("x", &[]), ("y", &["x"])]);
    let mut structure = view_of(&["x", "y"], Vec::new());
    let report = propose(&live, &structure, &sources).unwrap();
    assert_eq!(report.proposals().len(), 1);
    let proposal = &report.proposals()[0];
    assert_eq!(proposal.kind(), ProposalKind::RemovedParent);
    assert!(proposal.changes()[0].proposed.parents.is_empty());
    structure.search_incomplete = true;
    let report = propose(&live, &structure, &sources).unwrap();
    assert!(report.proposals().is_empty());
    assert_eq!(
        report.unresolved(),
        [UnresolvedRevisionIssue::UnresolvedStructure {
            edges: vec!["x--y".into()],
            reason: "search_incomplete".into()
        }]
    );
}

#[test]
fn a_reversed_edge_changes_both_endpoints() {
    let (_, sources) = two_sources();
    let live = live_of(&[("x", &[]), ("y", &["x"])]);
    let structure = view_of(&["x", "y"], vec![arrow("y", "x")]);
    let report = propose(&live, &structure, &sources).unwrap();
    assert_eq!(report.proposals().len(), 1);
    let proposal = &report.proposals()[0];
    assert_eq!(proposal.kind(), ProposalKind::ReversedOrientation);
    let variables: Vec<&str> = proposal.changes().iter().map(|c| c.variable_id.as_str()).collect();
    assert_eq!(variables, ["x", "y"]);
    assert_eq!(proposal.changes()[0].proposed.parents.len(), 1);
    assert!(proposal.changes()[1].proposed.parents.is_empty());
    assert_eq!(proposal.obligations().len(), 2);
}

#[test]
fn an_undirected_live_edge_keeps_the_live_orientation_and_proposes_the_reverse() {
    let (_, sources) = two_sources();
    let live = live_of(&[("x", &[]), ("y", &["x"])]);
    let structure =
        view_of(&["x", "y"], vec![found("x", "y", DiscoveredMark::Tail, DiscoveredMark::Tail)]);
    let report = propose(&live, &structure, &sources).unwrap();
    assert_eq!(report.proposals().len(), 1);
    assert_eq!(report.proposals()[0].kind(), ProposalKind::ReversedOrientation);
    assert!(report.proposals()[0].equivalent().is_empty());
}

#[test]
fn an_undirected_edge_without_a_live_edge_proposes_each_orientation_as_one_class() {
    let (_, sources) = two_sources();
    let live = live_of(&[("x", &[]), ("y", &[])]);
    let structure =
        view_of(&["x", "y"], vec![found("x", "y", DiscoveredMark::Tail, DiscoveredMark::Tail)]);
    let report = propose(&live, &structure, &sources).unwrap();
    assert_eq!(report.proposals().len(), 2);
    let [first, second] = [&report.proposals()[0], &report.proposals()[1]];
    assert_eq!(first.equivalent(), [second.id()]);
    assert_eq!(second.equivalent(), [first.id()]);
    assert_ne!(first.id(), second.id());
}

#[test]
fn a_bidirected_edge_proposes_a_shared_latent_cause_and_reports_the_confounding() {
    let (_, sources) = two_sources();
    let live = live_of(&[("x", &[]), ("y", &[])]);
    let structure =
        view_of(&["x", "y"], vec![found("x", "y", DiscoveredMark::Arrow, DiscoveredMark::Arrow)]);
    let report = propose(&live, &structure, &sources).unwrap();
    assert_eq!(report.proposals().len(), 1);
    let proposal = &report.proposals()[0];
    assert_eq!(proposal.kind(), ProposalKind::LatentCause);
    for change in proposal.changes() {
        assert_eq!(change.proposed.latent_causes.len(), 1);
        assert_eq!(change.proposed.latent_causes[0].latent_id, "latent:x|y");
        assert!(change.proposed.parents.is_empty());
        assert_eq!(
            change.obligations,
            [IdentificationObligation::LatentCausesChanged {
                variable_id: change.variable_id.clone()
            }]
        );
    }
    assert!(matches!(
        report.unresolved(),
        [UnresolvedRevisionIssue::Confounding { variable_id, .. }] if variable_id == "x"
    ));
}

#[test]
fn unsettled_edges_propose_nothing_and_are_reported() {
    let (_, sources) = two_sources();
    let live = live_of(&[("x", &[]), ("y", &[]), ("z", &[])]);
    let mut open = found("x", "y", DiscoveredMark::Circle, DiscoveredMark::Arrow);
    let mut conflict = found("y", "z", DiscoveredMark::Conflict, DiscoveredMark::Tail);
    let structure = view_of(&["x", "y", "z"], vec![open.clone(), conflict.clone()]);
    let report = propose(&live, &structure, &sources).unwrap();
    assert!(report.proposals().is_empty());
    let reasons: Vec<&str> = report
        .unresolved()
        .iter()
        .map(|i| match i {
            UnresolvedRevisionIssue::UnresolvedStructure { reason, .. } => reason.as_str(),
            _ => "other",
        })
        .collect();
    assert_eq!(reasons, ["circle_endpoint", "orientation_conflict"]);
    open.settled = false;
    conflict = arrow("y", "z");
    conflict.settled = false;
    let structure = view_of(&["x", "y", "z"], vec![open, conflict]);
    let report = propose(&live, &structure, &sources).unwrap();
    assert!(report.proposals().is_empty() && report.unresolved().len() == 2);
}

#[test]
fn an_orientation_conflict_leaves_a_reversal_unresolved() {
    let (_, sources) = two_sources();
    let live = live_of(&[("x", &[]), ("y", &["x"])]);
    let mut structure = view_of(&["x", "y"], vec![arrow("y", "x")]);
    structure.orientation_conflict = true;
    let report = propose(&live, &structure, &sources).unwrap();
    assert!(report.proposals().is_empty());
    assert_eq!(report.unresolved().len(), 1);
}

#[test]
fn an_orientation_conflict_leaves_an_added_directed_edge_unresolved() {
    let (_, sources) = two_sources();
    let live = live_of(&[("x", &[]), ("y", &[])]);
    let mut structure = view_of(&["x", "y"], vec![arrow("x", "y")]);
    structure.orientation_conflict = true;
    let report = propose(&live, &structure, &sources).unwrap();
    assert!(report.proposals().is_empty());
    assert_eq!(report.unresolved().len(), 1);
    assert!(report.unchanged().is_empty());
    assert!(matches!(
        &report.unresolved()[0],
        UnresolvedRevisionIssue::UnresolvedStructure { reason, .. } if reason == "orientation_conflict"
    ));
    let clear = view_of(&["x", "y"], vec![arrow("x", "y")]);
    assert_eq!(propose(&live, &clear, &sources).unwrap().proposals().len(), 1);
}

#[test]
fn live_variables_the_search_did_not_cover_are_not_searched() {
    let (_, sources) = two_sources();
    let live = live_of(&[("x", &[]), ("y", &["x"]), ("w", &[])]);
    let structure = view_of(&["x", "y"], vec![arrow("x", "y")]);
    let report = propose(&live, &structure, &sources).unwrap();
    assert_eq!(report.not_searched(), ["w"]);
    assert_eq!(report.unchanged(), ["x", "y"]);
}

#[test]
fn the_identities_do_not_depend_on_variable_edge_or_source_order() {
    let mut ledger = EvidenceLedger::new();
    let a = add(&mut ledger, "a", 0..10);
    let b = add(&mut ledger, "b", 10..20);
    let live = live_of(&[("x", &[]), ("z", &[]), ("m", &["x"])]);
    let forward = view_of(&["x", "z", "m"], vec![arrow("x", "m"), arrow("z", "m")]);
    let reversed = view_of(&["m", "z", "x"], vec![arrow("z", "m"), arrow("x", "m")]);
    let one = propose(&live, &forward, &[a, b]).unwrap();
    let two = propose(&live, &reversed, &[b, a, a]).unwrap();
    assert_eq!(one.identity(), two.identity());
    assert_eq!(one.proposals()[0].id(), two.proposals()[0].id());
    let other = propose(&live, &forward, &[a]).unwrap();
    assert_ne!(one.proposals()[0].id(), other.proposals()[0].id());
    assert_ne!(one.identity(), other.identity());
}

#[test]
fn a_structure_in_another_population_proposes_specializations_to_that_population() {
    let (_, sources) = two_sources();
    let live = live_of(&[("x", &[]), ("y", &[])]);
    let mut structure = view_of(&["x", "y"], vec![arrow("x", "y")]);
    structure.population_id = Some("other".into());
    let report = propose(&live, &structure, &sources).unwrap();
    assert_eq!(report.proposals().len(), 1);
    let proposal = &report.proposals()[0];
    assert_eq!(
        proposal.context(),
        Some(&RevisionContext { population_id: "other".into(), regime_id: "obs".into() })
    );
    let change = &proposal.changes()[0];
    assert!(change.classification.has(RevisionClass::Population));
    assert!(change.classification.has(RevisionClass::Structure));
    assert!(change.proposed.parents.iter().all(|p| p.population_id == "other"));
}

#[test]
fn a_proposal_matches_only_the_declaration_with_its_coordinates() {
    let (_, sources) = two_sources();
    let live = live_of(&[("x", &[]), ("z", &[]), ("m", &["x"])]);
    let structure = view_of(&["x", "z", "m"], vec![arrow("x", "m"), arrow("z", "m")]);
    let report = propose(&live, &structure, &sources).unwrap();
    let change = &report.proposals()[0].changes()[0];
    let right = mech_in("m", &["z", "x"], "pop", "obs", "fit:9", "data:9");
    let wrong = mech_in("m", &["x"], "pop", "obs", "fit:9", "data:9");
    let other_population = mech_in("m", &["x", "z"], "elsewhere", "obs", "fit:9", "data:9");
    assert!(change.proposed.matches(&right));
    assert!(!change.proposed.matches(&wrong));
    assert!(!change.proposed.matches(&other_population));
}

#[test]
fn lagged_unknown_and_unsourced_structures_are_refused_by_name() {
    let (_, sources) = two_sources();
    let live = live_of(&[("x", &[]), ("y", &["x"])]);
    let mut lagged = arrow("x", "y");
    lagged.a.lag = 1;
    let details = only_detail(propose(&live, &view_of(&["x", "y"], vec![lagged]), &sources));
    assert_eq!(details, [detail::PROPOSAL_UNSUPPORTED_LAG]);
    let details =
        only_detail(propose(&live, &view_of(&["x", "q"], vec![arrow("x", "q")]), &sources));
    assert_eq!(details, [detail::PROPOSAL_UNKNOWN_VARIABLE]);
    let details = only_detail(propose(&live, &view_of(&["x", "y"], Vec::new()), &[]));
    assert_eq!(details, [detail::PROPOSAL_SOURCE_UNKNOWN]);
}

#[test]
fn later_validation_never_reuses_an_observation_of_any_earlier_role() {
    let mut ledger = EvidenceLedger::new();
    let proposal_rows = add(&mut ledger, "proposal rows", 0..10);
    let validation_rows = add(&mut ledger, "validation rows", 10..20);
    let overlapping = add(&mut ledger, "rows 5 to 14", 5..15);
    let fresh = add(&mut ledger, "rows 20 to 29", 20..30);
    let history = [LineageStep::new([
        EvidenceMembership::new(EvidenceRole::Proposal, [proposal_rows]),
        EvidenceMembership::new(EvidenceRole::Validation, [validation_rows]),
    ])];
    let validate = |source: SourceId| {
        check_lineage_memberships(
            &ledger,
            &history,
            &[EvidenceMembership::new(EvidenceRole::Validation, [source])],
        )
    };
    let details = only_detail(validate(overlapping));
    assert_eq!(details, [detail::PROPOSAL_LINEAGE_OVERLAP, detail::PROPOSAL_LINEAGE_OVERLAP]);
    assert!(validate(fresh).is_ok());
    assert!(validate(validation_rows).is_err(), "validation rows never validate twice");
    // Fit evidence of a later step may reuse earlier rows; the burn rule is about validation.
    assert!(
        check_lineage_memberships(
            &ledger,
            &history,
            &[EvidenceMembership::new(EvidenceRole::Fit, [validation_rows])]
        )
        .is_ok()
    );
}

#[test]
fn an_overlap_the_ledger_cannot_compute_is_refused_across_steps() {
    let mut ledger = EvidenceLedger::new();
    let proposal_rows = add(&mut ledger, "proposal rows", 0..10);
    let unknown = ledger
        .add_source(SourceDeclaration::new("no observations", SourceKind::ObservationSet))
        .unwrap();
    let history =
        [LineageStep::new([EvidenceMembership::new(EvidenceRole::Proposal, [proposal_rows])])];
    let details = only_detail(check_lineage_memberships(
        &ledger,
        &history,
        &[EvidenceMembership::new(EvidenceRole::Validation, [unknown])],
    ));
    assert_eq!(details, [detail::MEMBERSHIP_VALIDATION_OVERLAP_UNKNOWN]);
}

#[test]
fn revision_needs_fresh_identification_and_current_support() {
    for changes_horizon in [false, true] {
        let mut w = world();
        let mut before = scene(&w.lineage, &[w.y1], 1);
        // Only the effect depends on the version directly. The decision must
        // inherit any withdrawal solely through its dependency on the effect.
        before.claims[1].versions.clear();
        let s2 = add(&mut w.ledger, "refit rows", 10..30);
        let mut next = mech("y", "fit:2", &s2.to_hex());
        if changes_horizon {
            next.output.horizon = 3;
        }
        let y2 = w.lineage.apply(MechanismRevision::refit(w.y1, next)).unwrap();
        for previous in [None, Some(digest(1))] {
            before.claims[0].derivation = previous;
            for current in [None, Some(digest(1)), Some(digest(2))] {
                for support in 0..4 {
                    let mut after = scene(&w.lineage, &[y2], 1);
                    after.claims[0].derivation = current;
                    after.claims[1].versions.clear();
                    for i in 0..2 {
                        if support & (1 << i) != 0 {
                            after.claims[i].support =
                                SupportStanding::Unsupported { coordinates: vec!["site_z".into()] };
                        }
                    }
                    let result = classify_all(&w, &before, &after);
                    let renewed = current.is_some() && current != previous;
                    let invalid = changes_horizon && !renewed;
                    for (key, unsupported) in
                        [("effect", support & 1 != 0), ("decision", support != 0)]
                    {
                        let expected = if invalid || unsupported {
                            Revalidation::Withdrawn
                        } else {
                            Revalidation::Recompute
                        };
                        assert_eq!(
                            result.claim(key).unwrap().class,
                            expected,
                            "revision standing mismatch: {key}, horizon change {changes_horizon}, previous {previous:?}, current {current:?}, support mask {support}"
                        );
                    }
                    assert_eq!(result.claim("graph_only").unwrap().class, Revalidation::StillValid);
                }
            }
        }
    }
}
