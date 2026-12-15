//! Durable admissible contracts and robust decision results: canonical identity,
//! round trip, resealed-mutation refusal, replay by recomputation, bounded decode
//! and external-callback receipts that never read as native verification.
//! Expected values are the hand-set payoffs of each structure.

#[path = "../src/identity_laws.rs"]
#[allow(dead_code, reason = "each fixture uses a subset of the shared laws")]
mod identity_laws;

use antecedent_contract::{CompositionStage, ScientificQuantity};
use antecedent_core::SupportStatus;
use antecedent_design::decision_artifact::{
    DecisionContractArtifact, MAX_DECISION_ARTIFACT_BYTES, contract_to_json,
};
use antecedent_design::decision_contract::{
    ActionKind, AdmissibilityRules, AdmissibleDecisionContract, DecisionAction, DecisionContract,
    DecisionCriterion, DeclaredExclusion, StructuralPolicy, SupportRule, UncertaintyKind,
    UncertaintyRequirement, UtilityExpr,
};
use antecedent_design::decision_robust_artifact::{
    AdmissibleContractArtifact, ExternalCallbackReceipt, ExternalTrustLimit, RobustResultArtifact,
    admissible_contract_from_json_refusal, admissible_contract_to_json, atom_digests_of,
};
use antecedent_design::decision_robustness::{
    AtomSupport, ClaimProfile, RobustDecisionResult, RobustVerdict, evaluate_robust,
};
use antecedent_design::decision_structural::{AtomEvidence, StructuralAtom};
use antecedent_io_core::container::{
    ArtifactManifest, EncodedArtifact, SectionBytes, section_descriptor,
};
use antecedent_io_core::convert::{from_cbor, to_cbor};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::error::IoError;
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
use antecedent_io_core::reader::ArtifactReader;
use antecedent_io_core::wire::{ArtifactKind, ProvenanceWire, SemanticVersion};

type ContractEdit = Box<dyn Fn(&mut AdmissibleDecisionContract)>;
type ReceiptEdit = Box<dyn Fn(&mut ExternalCallbackReceipt)>;

// ---------------------------------------------------------------------------
// Fixtures: two actions, each reading one quantity; a structure is the exact
// law of the payoffs of A and B on two equally likely rows.
// ---------------------------------------------------------------------------

mod common;

fn quantity(variable: &str, regime: &str) -> ScientificQuantity {
    ScientificQuantity { regime_id: regime.into(), ..common::quantity(variable) }
}

fn law(a: f64, b: f64) -> Box<DistributionArtifact> {
    let columns = [quantity("a", "do(a=1)"), quantity("b", "do(a=0)")];
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "structure".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration".into(),
            causal_contract_id: "checked".into(),
        },
    )
    .unwrap();
    Box::new(
        DistributionArtifact::new(
            DistributionMetadata {
                version: 1,
                identity,
                axes: ["draw".into(), "quantity".into()],
                shape: [2, 2],
                weights: None,
                supported: None,
                calibration: DistributionCalibration::Exact,
                trust: DistributionTrust::Unverified,
                legacy_posterior: None,
                legacy_bindings: None,
            },
            vec![a, b, a, b],
        )
        .unwrap(),
    )
}

fn evaluated(id: &str, p: Option<f64>, a: f64, b: f64) -> StructuralAtom {
    StructuralAtom { id: id.into(), probability: p, evidence: AtomEvidence::Evaluated(law(a, b)) }
}

fn base(policy: StructuralPolicy) -> DecisionContract {
    let action = |id: &str, variable: &str, regime: &str| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![quantity(variable, regime)],
        utility: UtilityExpr::Input(0),
    };
    DecisionContract {
        actions: vec![action("A", "a", "do(a=1)"), action("B", "b", "do(a=0)")],
        utility_units: "units".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: policy,
    }
}

fn admissible(policy: StructuralPolicy, rules: AdmissibilityRules) -> AdmissibleDecisionContract {
    AdmissibleDecisionContract { contract: base(policy), rules }
}

fn rich_rules() -> AdmissibilityRules {
    AdmissibilityRules {
        default_weakest_support: Some(SupportStatus::WeakOverlap),
        support_rules: vec![
            SupportRule {
                action_id: "A".into(),
                input: 0,
                weakest_allowed: SupportStatus::Supported,
            },
            SupportRule {
                action_id: "B".into(),
                input: 0,
                weakest_allowed: SupportStatus::Extrapolative,
            },
        ],
        declared_exclusions: vec![
            DeclaredExclusion { action_id: "A".into(), reason: "legal".into() },
            DeclaredExclusion { action_id: "B".into(), reason: "not supported".into() },
        ],
        uncertainty: UncertaintyRequirement::StructuralEnvelope,
    }
}

fn require_supported() -> AdmissibilityRules {
    AdmissibilityRules {
        default_weakest_support: Some(SupportStatus::Supported),
        ..AdmissibilityRules::default()
    }
}

fn profile(entries: Vec<(&str, AtomSupport)>) -> ClaimProfile {
    ClaimProfile {
        uncertainty: UncertaintyKind::StructuralEnvelope,
        support: entries.into_iter().map(|(id, s)| (id.to_owned(), s)).collect(),
    }
}

fn supported_profile() -> ClaimProfile {
    profile(vec![("s1", AtomSupport::supported()), ("s2", AtomSupport::supported())])
}

fn two_atoms() -> [StructuralAtom; 2] {
    [evaluated("s1", None, 5.0, 3.0), evaluated("s2", None, 6.0, 2.0)]
}

fn assess(
    c: &AdmissibleDecisionContract,
    atoms: &[StructuralAtom],
    claims: &ClaimProfile,
) -> RobustDecisionResult {
    evaluate_robust(c, atoms, claims).unwrap().1
}

fn message(error: &IoError) -> String {
    match error {
        IoError::Refused { message, .. } => message.clone(),
        other => format!("{other:?}"),
    }
}

fn external(atom: &str, trust: ExternalTrustLimit) -> ExternalCallbackReceipt {
    ExternalCallbackReceipt {
        atom_id: atom.into(),
        provider_id: "lab-model".into(),
        snapshot_id: "snap-9".into(),
        request_fingerprint: "d5a1c0ffee".repeat(6) + "d5a1",
        attested_value: 4.25,
        trust,
    }
}

fn attested() -> ExternalTrustLimit {
    ExternalTrustLimit::ExternallyAttested { attestor: "outside-lab".into() }
}

/// An artifact over the two-structure invariant decision, with `receipts`.
fn sealed(receipts: Vec<ExternalCallbackReceipt>) -> RobustResultArtifact {
    let c = admissible(StructuralPolicy::RequireInvariantBestAction, require_supported());
    let atoms = two_atoms();
    let claims = supported_profile();
    let result = assess(&c, &atoms, &claims);
    RobustResultArtifact::new(&c, result, &claims, &atoms, receipts).unwrap()
}

const ROBUST_KIND: &str = "robust_decision_result_v1";
const BODY: &str = "decision.body";

/// Edit the stored body and re-wrap it in a fresh, valid container: a mutation a
/// checksum alone cannot detect.
fn reseal(bytes: &[u8], kind: &str, edit: impl FnOnce(&mut serde_json::Value)) -> Vec<u8> {
    let mut reader = ArtifactReader::open_seek(std::io::Cursor::new(bytes)).unwrap();
    let section = reader.load_section(BODY).unwrap();
    let mut value: serde_json::Value = from_cbor(section.as_bytes()).unwrap();
    edit(&mut value);
    let body = to_cbor(&value).unwrap();
    let encoded = EncodedArtifact {
        manifest: ArtifactManifest {
            format_version: antecedent_io_core::migrate::STABLE_FORMAT,
            minimum_reader_version: antecedent_io_core::migrate::STABLE_FORMAT,
            artifact_kind: ArtifactKind::Other(kind.into()),
            library_version: SemanticVersion::from_crate_version(env!("CARGO_PKG_VERSION"))
                .unwrap(),
            artifact_id: "resealed".into(),
            sections: vec![section_descriptor(BODY, "application/cbor", &body)],
            provenance: ProvenanceWire { note: "resealed".into() },
        },
        sections: vec![SectionBytes::new(BODY, body)],
    };
    let mut out = Vec::new();
    encoded.write_to(&mut out).unwrap();
    out
}

// ---------------------------------------------------------------------------
// The admissible contract artifact
// ---------------------------------------------------------------------------

#[test]
fn admissible_contract_round_trips_with_canonical_identity() {
    let c = admissible(StructuralPolicy::RequireInvariantBestAction, rich_rules());
    let artifact = AdmissibleContractArtifact::new(c.clone()).unwrap();
    assert_eq!(artifact.identity(), c.identity().unwrap());
    let bytes = artifact.to_bytes("contract").unwrap();
    // Deterministic: the same contract writes the same bytes.
    assert_eq!(bytes, artifact.to_bytes("contract").unwrap());
    let loaded = AdmissibleContractArtifact::from_bytes(&bytes, artifact.identity()).unwrap();
    assert_eq!(loaded.contract(), &c);
    assert_eq!(loaded.contract().rules.uncertainty, UncertaintyRequirement::StructuralEnvelope);
    assert_eq!(loaded.contract().rules.default_weakest_support, Some(SupportStatus::WeakOverlap));
    assert_eq!(loaded.identity(), artifact.identity());
    // The JSON declaration a host language builds recovers the same contract.
    let json = admissible_contract_to_json(&c).unwrap();
    assert_eq!(admissible_contract_from_json_refusal(&json).unwrap(), c);
    // Rules are part of the identity: the base contract alone has another one.
    assert_ne!(artifact.identity(), c.contract.identity().unwrap());
}

#[test]
fn admissible_identity_ignores_declaration_order_but_not_semantics() {
    let c = admissible(StructuralPolicy::RequireInvariantBestAction, rich_rules());
    let id = c.identity().unwrap();

    let mut reordered = c.clone();
    reordered.contract.actions.reverse();
    reordered.rules.support_rules.reverse();
    reordered.rules.declared_exclusions.reverse();
    assert_eq!(reordered.identity().unwrap(), id);
    let a = AdmissibleContractArtifact::new(c.clone()).unwrap();
    let b = AdmissibleContractArtifact::new(reordered).unwrap();
    assert_eq!(a.identity(), b.identity());

    let edits: Vec<ContractEdit> = vec![
        Box::new(|c| c.rules.support_rules[0].weakest_allowed = SupportStatus::WeakOverlap),
        Box::new(|c| c.rules.default_weakest_support = None),
        Box::new(|c| c.rules.declared_exclusions[0].reason = "another reason".into()),
        Box::new(|c| {
            c.rules.declared_exclusions.pop();
        }),
        Box::new(|c| c.rules.uncertainty = UncertaintyRequirement::Credible),
        Box::new(|c| c.contract.structural_policy = StructuralPolicy::Maximin),
    ];
    for edit in edits {
        let mut changed = c.clone();
        edit(&mut changed);
        assert_ne!(changed.identity().unwrap(), id);
    }
}

#[test]
fn resealed_rule_edit_is_refused_under_the_retained_identity() {
    let c = admissible(StructuralPolicy::RequireInvariantBestAction, rich_rules());
    let original = AdmissibleContractArtifact::new(c.clone()).unwrap();
    let retained = original.identity().to_owned();

    // A self-consistent artifact of an edited rule set (its own identity matches
    // its own contents) is still not the contract the consumer retained.
    let mut edited = c;
    edited.rules.support_rules[0].weakest_allowed = SupportStatus::Extrapolative;
    let forged = AdmissibleContractArtifact::new(edited).unwrap().to_bytes("contract").unwrap();
    let error = AdmissibleContractArtifact::from_bytes(&forged, &retained).unwrap_err();
    assert!(message(&error).contains("identity_expected"), "{error:?}");

    // Editing the stored rules while keeping the stored identity refuses even
    // under the identity the stored bytes claim.
    let bytes = original.to_bytes("contract").unwrap();
    let resealed = reseal(&bytes, "admissible_decision_contract_v1", |body| {
        body["rules"]["uncertainty"] = serde_json::json!("credible");
    });
    let error = AdmissibleContractArtifact::from_bytes(&resealed, &retained).unwrap_err();
    assert!(message(&error).contains("identity_expected"), "{error:?}");

    // A flipped byte is a container error.
    let mut corrupt = bytes;
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0x55;
    assert!(matches!(
        AdmissibleContractArtifact::from_bytes(&corrupt, &retained).unwrap_err(),
        IoError::ChecksumMismatch { .. }
    ));
}

#[test]
fn contract_without_rules_keeps_original_bytes_and_kinds_do_not_cross() {
    let plain = base(StructuralPolicy::ReportOnly);
    let plain_artifact = DecisionContractArtifact::new(plain.clone()).unwrap();
    let original_bytes = plain_artifact.to_bytes("contract").unwrap();
    // The path without rules is untouched: same kind, deterministic bytes, no rules field.
    assert_eq!(
        original_bytes,
        DecisionContractArtifact::new(plain.clone()).unwrap().to_bytes("contract").unwrap()
    );
    let reader = ArtifactReader::open_seek(std::io::Cursor::new(&original_bytes[..])).unwrap();
    assert_eq!(reader.manifest().artifact_kind, ArtifactKind::Other("decision_contract_v1".into()));
    let json = contract_to_json(&plain).unwrap();
    assert!(!json.contains("rules") && !json.contains("admissib"));
    let loaded =
        DecisionContractArtifact::from_bytes(&original_bytes, plain_artifact.identity()).unwrap();
    assert_eq!(loaded.contract(), &plain);

    // Rules write a different artifact kind, so neither loader reads the other's
    // bytes and rules are never silently dropped.
    let c = AdmissibleDecisionContract { contract: plain, rules: rich_rules() };
    let rules_bytes =
        AdmissibleContractArtifact::new(c.clone()).unwrap().to_bytes("contract").unwrap();
    let error = DecisionContractArtifact::from_bytes(&rules_bytes, &c.contract.identity().unwrap())
        .unwrap_err();
    assert!(message(&error).contains("unsupported decision artifact layout"), "{error:?}");
    let error = AdmissibleContractArtifact::from_bytes(&original_bytes, &c.identity().unwrap())
        .unwrap_err();
    assert!(message(&error).contains("unsupported decision artifact layout"), "{error:?}");
}

#[test]
fn invalid_rules_refuse_with_structured_detail() {
    let c = admissible(StructuralPolicy::RequireInvariantBestAction, rich_rules());
    let json = admissible_contract_to_json(&c).unwrap();
    let ghost = "\"action_id\":\"A\",\"input\":0";
    assert!(json.contains(ghost), "{json}");
    let unknown = json.replacen(ghost, "\"action_id\":\"ghost\",\"input\":0", 1);
    let refusal = admissible_contract_from_json_refusal(&unknown).unwrap_err();
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::decision_admissibility::UNKNOWN_ACTION
    );
    assert_eq!(refusal.offending.as_deref(), Some("ghost"));

    let wrong_input = json.replacen(ghost, "\"action_id\":\"A\",\"input\":7", 1);
    let refusal = admissible_contract_from_json_refusal(&wrong_input).unwrap_err();
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::decision_admissibility::UNKNOWN_INPUT
    );
    assert_eq!(refusal.offending.as_deref(), Some("A[7]"));

    let malformed = admissible_contract_from_json_refusal("{").unwrap_err();
    assert_eq!(
        malformed.detail,
        antecedent_core::reason_details::decision_contract::INVALID_DECLARATION
    );
    let unknown_field = json.replacen("\"rules\":{", "\"rules\":{\"bonus\":1,", 1);
    assert_eq!(
        admissible_contract_from_json_refusal(&unknown_field).unwrap_err().detail,
        antecedent_core::reason_details::decision_contract::INVALID_DECLARATION
    );
    let bad_label = json.replace("\"weak_overlap\"", "\"mostly_fine\"");
    assert_eq!(
        admissible_contract_from_json_refusal(&bad_label).unwrap_err().detail,
        antecedent_core::reason_details::decision_contract::INVALID_DECLARATION
    );

    let mut duplicate = c.clone();
    duplicate.rules.support_rules.push(duplicate.rules.support_rules[0].clone());
    let error = AdmissibleContractArtifact::new(duplicate).unwrap_err();
    assert!(
        message(&error).contains("DuplicateRule") && message(&error).contains("A[0]"),
        "{error:?}"
    );
    let mut blank = c;
    blank.rules.declared_exclusions[0].reason = " ".into();
    let error = AdmissibleContractArtifact::new(blank).unwrap_err();
    assert!(message(&error).contains("an exclusion states its reason"), "{error:?}");
}

#[test]
fn decode_is_bounded_before_any_allocation() {
    let huge = vec![0_u8; MAX_DECISION_ARTIFACT_BYTES + 1];
    assert!(matches!(
        AdmissibleContractArtifact::from_bytes(&huge, "x").unwrap_err(),
        IoError::TooLarge
    ));
    assert!(matches!(
        RobustResultArtifact::from_bytes(&huge, "x", &[]).unwrap_err(),
        IoError::TooLarge
    ));
    let declaration = " ".repeat(MAX_DECISION_ARTIFACT_BYTES + 1);
    assert_eq!(
        admissible_contract_from_json_refusal(&declaration).unwrap_err().detail,
        antecedent_core::reason_details::decision_contract::INVALID_DECLARATION
    );
    assert!(matches!(
        AdmissibleContractArtifact::from_bytes(b"not an artifact", "x").unwrap_err(),
        IoError::BadMagic
    ));
}

// ---------------------------------------------------------------------------
// The robust result artifact
// ---------------------------------------------------------------------------

#[test]
fn robust_result_round_trips_and_replays_by_recomputation() {
    let c = admissible(StructuralPolicy::RequireInvariantBestAction, require_supported());
    let atoms = two_atoms();
    let claims = supported_profile();
    let result = assess(&c, &atoms, &claims);
    assert_eq!(result.verdict, RobustVerdict::StructurallyRobust("A".into()));
    let artifact = RobustResultArtifact::new(&c, result.clone(), &claims, &atoms, vec![]).unwrap();
    assert!(artifact.native_verified());
    let bytes = artifact.to_bytes("robust").unwrap();

    let identity = c.identity().unwrap();
    let digests = atom_digests_of(&atoms);
    assert!(digests.iter().all(|(_, digest)| digest.is_some()));
    let loaded = RobustResultArtifact::from_bytes(&bytes, &identity, &digests).unwrap();
    assert_eq!(loaded.result(), &result);
    assert_eq!(loaded.profile(), &claims);
    assert!(loaded.native_verified() && loaded.receipts().is_empty());
    assert_eq!(loaded.atom_digests(), digests);

    // Replay recomputes the whole assessment from the consumer's own inputs.
    let receipt = loaded.replay(&c, &atoms, &claims).unwrap();
    assert!(receipt.recomputed && receipt.native_verified && receipt.external_atoms.is_empty());

    // The derivation names the contract and each structure's draws.
    let chain = loaded.provenance_chain().unwrap();
    chain
        .require_stages(
            RobustResultArtifact::CLAIM_LINK_ID,
            &[
                CompositionStage::DecisionContract,
                CompositionStage::DistributionArtifact,
                CompositionStage::Claim,
            ],
        )
        .unwrap();
    let missing = chain
        .require_stages(RobustResultArtifact::CLAIM_LINK_ID, &[CompositionStage::ExternalProvider])
        .unwrap_err();
    assert_eq!(format!("{missing:?}"), "MissingStage(ExternalProvider)");
}

#[test]
#[allow(clippy::match_same_arms, reason = "the arms name distinct adversarial artifact cases")]
#[allow(clippy::too_many_lines, reason = "the fixture keeps its scenario and assertions together")]
fn every_robust_verdict_state_round_trips() {
    type Case = (StructuralPolicy, AdmissibilityRules, Vec<StructuralAtom>, ClaimProfile);
    let invariant = StructuralPolicy::RequireInvariantBestAction;
    let supported_both = supported_profile();
    let weak = profile(vec![
        ("s1", AtomSupport::supported()),
        ("s2", AtomSupport::uniform(SupportStatus::Extrapolative)),
    ]);
    let outside = profile(vec![
        ("s1", AtomSupport::uniform(SupportStatus::Extrapolative)),
        ("s2", AtomSupport::uniform(SupportStatus::OutsideEmpiricalSupport)),
    ]);
    let disagree = [evaluated("s1", None, 5.0, 3.0), evaluated("s2", None, 1.0, 4.0)];
    let weighted = [evaluated("s1", Some(0.5), 5.0, 3.0), evaluated("s2", Some(0.5), 1.0, 4.0)];
    let unresolved = [
        evaluated("s1", None, 5.0, 3.0),
        StructuralAtom {
            id: "s2".into(),
            probability: None,
            evidence: AtomEvidence::Unevaluated("budget".into()),
        },
    ];
    let both_removed = AdmissibilityRules {
        declared_exclusions: vec![
            DeclaredExclusion { action_id: "A".into(), reason: "legal".into() },
            DeclaredExclusion { action_id: "B".into(), reason: "ethics".into() },
        ],
        ..AdmissibilityRules::default()
    };
    let cases: Vec<(&str, Case)> = vec![
        (
            "structurally_robust",
            (invariant, require_supported(), two_atoms().to_vec(), supported_both.clone()),
        ),
        ("support_robust", (invariant, require_supported(), two_atoms().to_vec(), weak)),
        (
            "graph_dependent",
            (invariant, AdmissibilityRules::default(), disagree.to_vec(), profile(vec![])),
        ),
        ("unsupported", (invariant, require_supported(), two_atoms().to_vec(), outside)),
        (
            "insufficient",
            (invariant, AdmissibilityRules::default(), unresolved.to_vec(), profile(vec![])),
        ),
        ("none_admissible", (invariant, both_removed, two_atoms().to_vec(), profile(vec![]))),
        (
            "worst_case",
            (
                StructuralPolicy::Maximin,
                AdmissibilityRules::default(),
                disagree.to_vec(),
                profile(vec![]),
            ),
        ),
        (
            "bayes",
            (
                StructuralPolicy::BayesOverStructures,
                AdmissibilityRules::default(),
                weighted.to_vec(),
                profile(vec![]),
            ),
        ),
        (
            "report_only",
            (
                StructuralPolicy::ReportOnly,
                AdmissibilityRules::default(),
                two_atoms().to_vec(),
                profile(vec![]),
            ),
        ),
    ];
    for (name, (policy, rules, atoms, claims)) in cases {
        let c = admissible(policy, rules);
        let result = assess(&c, &atoms, &claims);
        let artifact =
            RobustResultArtifact::new(&c, result.clone(), &claims, &atoms, vec![]).unwrap();
        let bytes = artifact.to_bytes("robust").unwrap();
        let loaded = RobustResultArtifact::from_bytes(
            &bytes,
            &c.identity().unwrap(),
            &atom_digests_of(&atoms),
        )
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        // The assessment is checked against the hand-set payoffs before it is round-tripped:
        // A pays 5/6 (or 5/1) and B pays 3/2 (or 3/4) in the two structures.
        let expected_kind = match (&result.verdict, name) {
            (RobustVerdict::StructurallyRobust(a), "structurally_robust") if a == "A" => true,
            (RobustVerdict::SupportRobust(a), "support_robust") if a == "A" => true,
            (RobustVerdict::GraphDependentChoice(_), "graph_dependent") => true,
            (RobustVerdict::UnsupportedExtrapolation, "unsupported") => true,
            (RobustVerdict::InsufficientClaims(_), "insufficient") => true,
            (RobustVerdict::NoAdmissibleAction, "none_admissible") => true,
            // Worst cases: A min(5, 1) = 1 against B min(3, 4) = 3.
            (RobustVerdict::WorstCaseChoice(b), "worst_case") if b == "B" => true,
            // Bayes: A 0.5 * 5 + 0.5 * 1 = 3 against B 0.5 * 3 + 0.5 * 4 = 3.5.
            (RobustVerdict::BayesChoice { action, evaluated_mass }, "bayes")
                if action == "B" && (evaluated_mass - 1.0).abs() < 1e-12 =>
            {
                true
            }
            (RobustVerdict::ReportOnly, "report_only") => true,
            _ => false,
        };
        assert!(expected_kind, "{name}: unexpected verdict {:?}", result.verdict);
        assert_eq!(loaded.result().verdict, result.verdict, "{name}");
        assert_eq!(loaded.result().unsupported_atoms, result.unsupported_atoms, "{name}");
        assert_eq!(loaded.result().shortfalls.len(), result.shortfalls.len(), "{name}");
        loaded.replay(&c, &atoms, &claims).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }
}

#[test]
fn robust_bytes_are_invariant_to_action_order() {
    let rules = require_supported();
    let c = admissible(StructuralPolicy::RequireInvariantBestAction, rules);
    let mut reordered = c.clone();
    reordered.contract.actions.reverse();
    assert_eq!(c.identity().unwrap(), reordered.identity().unwrap());
    let atoms = two_atoms();
    let claims = supported_profile();
    let write = |contract: &AdmissibleDecisionContract| {
        let result = assess(contract, &atoms, &claims);
        RobustResultArtifact::new(contract, result, &claims, &atoms, vec![])
            .unwrap()
            .to_bytes("robust")
            .unwrap()
    };
    assert_eq!(write(&c), write(&reordered));
    // The artifact written under one order replays under the other.
    let loaded = RobustResultArtifact::from_bytes(
        &write(&c),
        &reordered.identity().unwrap(),
        &atom_digests_of(&atoms),
    )
    .unwrap();
    loaded.replay(&reordered, &atoms, &claims).unwrap();
    let result = assess(&c, &atoms, &claims);
    let unsupported = ["g1".to_owned(), "g2".to_owned(), "g3".to_owned()];
    identity_laws::set_laws(&unsupported, |items| {
        let mut edited = result.clone();
        edited.unsupported_atoms = items.to_vec();
        Some(antecedent_design::decision_robust_artifact::result_wire(&edited))
    });
}

#[test]
fn resealed_robust_mutations_are_refused() {
    let c = admissible(StructuralPolicy::RequireInvariantBestAction, require_supported());
    let atoms = two_atoms();
    let claims = supported_profile();
    let identity = c.identity().unwrap();
    let digests = atom_digests_of(&atoms);
    let with_receipt = sealed(vec![external("s1", attested())]);
    let plain = sealed(vec![]);
    let receipt_bytes = with_receipt.to_bytes("robust").unwrap();
    let plain_bytes = plain.to_bytes("robust").unwrap();
    let load = |bytes: &[u8]| RobustResultArtifact::from_bytes(bytes, &identity, &digests);
    assert!(load(&receipt_bytes).is_ok() && load(&plain_bytes).is_ok());

    // Hiding the external origin by flipping the label.
    let relabelled = reseal(&receipt_bytes, ROBUST_KIND, |body| {
        body["native_verified"] = serde_json::json!(true);
    });
    assert!(message(&load(&relabelled).unwrap_err()).contains("native_label"));

    // Hiding it by dropping the receipt altogether: the lineage no longer matches.
    let stripped = reseal(&receipt_bytes, ROBUST_KIND, |body| {
        body["native_verified"] = serde_json::json!(true);
        body["external_receipts"] = serde_json::json!([]);
    });
    assert!(message(&load(&stripped).unwrap_err()).contains("lineage"));

    // Upgrading the trust label to native.
    for label in ["native_supported", "native", "verified"] {
        let upgraded = reseal(&receipt_bytes, ROBUST_KIND, |body| {
            body["external_receipts"][0]["trust"]["label"] = serde_json::json!(label);
        });
        assert!(message(&load(&upgraded).unwrap_err()).contains("receipt_trust"), "{label}");
    }

    // Changing the attested value or the request fingerprint breaks the derivation.
    let value = reseal(&receipt_bytes, ROBUST_KIND, |body| {
        body["external_receipts"][0]["attested_value"] = serde_json::json!(9.5);
    });
    assert!(message(&load(&value).unwrap_err()).contains("lineage"));
    let request = reseal(&receipt_bytes, ROBUST_KIND, |body| {
        body["external_receipts"][0]["request_fingerprint"] = serde_json::json!("another-request");
    });
    assert!(message(&load(&request).unwrap_err()).contains("lineage"));

    // A deleted derivation is not accepted.
    let no_lineage = reseal(&plain_bytes, ROBUST_KIND, |body| {
        body["lineage"] = serde_json::json!([]);
    });
    assert!(message(&load(&no_lineage).unwrap_err()).contains("lineage_missing"));

    // A resealed verdict is internally consistent, so it loads, but replay by
    // recomputation does not reproduce it.
    let verdict = reseal(&plain_bytes, ROBUST_KIND, |body| {
        body["result"]["verdict"] = serde_json::json!({"structurally_robust": "B"});
    });
    let forged = load(&verdict).unwrap();
    assert_eq!(forged.result().verdict, RobustVerdict::StructurallyRobust("B".into()));
    let error = forged.replay(&c, &atoms, &claims).unwrap_err();
    assert!(message(&error).contains("replay_mismatch"), "{error:?}");

    // A resealed number in a per-action range fails the same way.
    let range = reseal(&plain_bytes, ROBUST_KIND, |body| {
        body["result"]["actions"][0]["range"] = serde_json::json!([50.0, 60.0]);
    });
    let error = load(&range).unwrap().replay(&c, &atoms, &claims).unwrap_err();
    assert!(message(&error).contains("replay_mismatch"), "{error:?}");
}

#[test]
fn load_and_replay_refuse_other_contracts_structures_and_profiles() {
    let c = admissible(StructuralPolicy::RequireInvariantBestAction, require_supported());
    let atoms = two_atoms();
    let claims = supported_profile();
    let artifact = sealed(vec![]);
    let bytes = artifact.to_bytes("robust").unwrap();
    let identity = c.identity().unwrap();
    let digests = atom_digests_of(&atoms);

    let other = admissible(StructuralPolicy::Maximin, require_supported());
    let error =
        RobustResultArtifact::from_bytes(&bytes, &other.identity().unwrap(), &digests).unwrap_err();
    assert!(message(&error).contains("contract_expected"));
    let shifted = [evaluated("s1", None, 5.5, 3.0), evaluated("s2", None, 6.0, 2.0)];
    let error = RobustResultArtifact::from_bytes(&bytes, &identity, &atom_digests_of(&shifted))
        .unwrap_err();
    assert!(message(&error).contains("atoms_expected"));
    let renamed = [evaluated("t1", None, 5.0, 3.0), evaluated("s2", None, 6.0, 2.0)];
    let error = RobustResultArtifact::from_bytes(&bytes, &identity, &atom_digests_of(&renamed))
        .unwrap_err();
    assert!(message(&error).contains("atoms_expected"), "{error:?}");

    let loaded = RobustResultArtifact::from_bytes(&bytes, &identity, &digests).unwrap();
    let error = loaded.replay(&other, &atoms, &claims).unwrap_err();
    assert!(message(&error).contains("replay_contract"));
    let error = loaded.replay(&c, &shifted, &claims).unwrap_err();
    assert!(message(&error).contains("replay_atoms"));
    let weaker = profile(vec![
        ("s1", AtomSupport::supported()),
        ("s2", AtomSupport::uniform(SupportStatus::WeakOverlap)),
    ]);
    let error = loaded.replay(&c, &atoms, &weaker).unwrap_err();
    assert!(message(&error).contains("replay_profile"));

    // Binding a result to another contract's identity is refused at construction.
    let result = assess(&other, &atoms, &claims);
    let error = RobustResultArtifact::new(&c, result, &claims, &atoms, vec![]).unwrap_err();
    assert!(message(&error).contains("result_contract"), "{error:?}");
}

// ---------------------------------------------------------------------------
// External-callback receipts
// ---------------------------------------------------------------------------

#[test]
fn external_callback_receipt_is_retained_and_never_native() {
    let c = admissible(StructuralPolicy::RequireInvariantBestAction, require_supported());
    let atoms = two_atoms();
    let claims = supported_profile();
    for trust in [attested(), ExternalTrustLimit::VerifiedExtension] {
        assert!(!trust.is_native());
        let receipt = external("s1", trust.clone());
        let artifact = sealed(vec![receipt.clone()]);
        assert!(!artifact.native_verified());
        let bytes = artifact.to_bytes("robust").unwrap();
        let loaded = RobustResultArtifact::from_bytes(
            &bytes,
            &c.identity().unwrap(),
            &atom_digests_of(&atoms),
        )
        .unwrap();
        // The attested value, exact request fingerprint and trust limit survive.
        assert_eq!(loaded.receipts(), &[receipt.clone()]);
        assert_eq!(loaded.receipts()[0].attested_value.to_bits(), 4.25_f64.to_bits());
        assert_eq!(loaded.receipts()[0].request_fingerprint, receipt.request_fingerprint);
        assert_eq!(loaded.receipts()[0].trust, trust);
        assert!(!loaded.native_verified());
        let json = loaded.to_json().unwrap();
        assert!(json.contains("\"native_verified\":false"), "{json}");
        assert!(json.contains(trust.label()), "{json}");

        // Replay recomputes over the draws but does not certify the callback.
        let replayed = loaded.replay(&c, &atoms, &claims).unwrap();
        assert!(replayed.recomputed);
        assert!(!replayed.native_verified);
        assert_eq!(replayed.external_atoms, vec!["s1".to_owned()]);

        // The external provider stands behind the reported decision.
        loaded
            .provenance_chain()
            .unwrap()
            .require_stages(
                RobustResultArtifact::CLAIM_LINK_ID,
                &[
                    CompositionStage::ExternalProvider,
                    CompositionStage::DistributionArtifact,
                    CompositionStage::DecisionContract,
                    CompositionStage::Claim,
                ],
            )
            .unwrap();
    }
    assert_eq!(attested().label(), "externally_attested");
    assert_eq!(ExternalTrustLimit::VerifiedExtension.label(), "verified_extension");
}

#[test]
fn changing_any_receipt_field_changes_the_derivation() {
    let digest = |receipt: ExternalCallbackReceipt| {
        sealed(vec![receipt])
            .provenance_chain()
            .unwrap()
            .digest_of(RobustResultArtifact::CLAIM_LINK_ID)
            .unwrap()
            .to_owned()
    };
    let baseline = digest(external("s1", attested()));
    assert_eq!(baseline, digest(external("s1", attested())));
    let none = sealed(vec![])
        .provenance_chain()
        .unwrap()
        .digest_of(RobustResultArtifact::CLAIM_LINK_ID)
        .unwrap()
        .to_owned();
    assert_ne!(baseline, none);
    let variants: Vec<ReceiptEdit> = vec![
        Box::new(|r| r.request_fingerprint = "a different request".into()),
        Box::new(|r| r.attested_value = 4.5),
        Box::new(|r| r.provider_id = "other-model".into()),
        Box::new(|r| r.snapshot_id = "snap-10".into()),
        Box::new(|r| r.trust = ExternalTrustLimit::VerifiedExtension),
        Box::new(|r| {
            r.trust = ExternalTrustLimit::ExternallyAttested { attestor: "someone-else".into() };
        }),
        Box::new(|r| r.atom_id = "s2".into()),
    ];
    for edit in variants {
        let mut changed = external("s1", attested());
        edit(&mut changed);
        assert_ne!(digest(changed), baseline);
    }
}

#[test]
fn invalid_external_receipts_refuse() {
    let c = admissible(StructuralPolicy::RequireInvariantBestAction, require_supported());
    let claims = supported_profile();
    let atoms = [
        evaluated("s1", None, 5.0, 3.0),
        StructuralAtom { id: "s2".into(), probability: None, evidence: AtomEvidence::Unidentified },
    ];
    let result = assess(&c, &atoms, &claims);
    let new = |receipts: Vec<ExternalCallbackReceipt>| {
        RobustResultArtifact::new(&c, result.clone(), &claims, &atoms, receipts)
    };
    assert!(new(vec![external("s1", attested())]).is_ok());
    // A receipt must name a structure that has draws.
    assert!(message(&new(vec![external("s2", attested())]).unwrap_err()).contains("receipt_atom"));
    assert!(
        message(&new(vec![external("ghost", attested())]).unwrap_err()).contains("receipt_atom")
    );
    // One receipt per structure.
    let twice = vec![external("s1", attested()), external("s1", attested())];
    assert!(message(&new(twice).unwrap_err()).contains("receipt_duplicate"));
    // Every receipt field is required and the value is finite.
    let mut blank = external("s1", attested());
    blank.request_fingerprint = " ".into();
    assert!(message(&new(vec![blank]).unwrap_err()).contains("receipt_invalid"));
    let mut nan = external("s1", attested());
    nan.attested_value = f64::NAN;
    assert!(message(&new(vec![nan]).unwrap_err()).contains("receipt_invalid"));
    let nobody = external("s1", ExternalTrustLimit::ExternallyAttested { attestor: " ".into() });
    assert!(message(&new(vec![nobody]).unwrap_err()).contains("receipt_invalid"));
}

// ---------------------------------------------------------------------------
// Identity sites (assurance/identity/identity_sites.toml)
// ---------------------------------------------------------------------------

/// `RobustResultArtifact::new`: receipts are a set keyed by structure (a second receipt for
/// one structure is refused), stored in structure order, so the bytes do not depend on the
/// order receipts were passed; the structures themselves are an ordered list the consumer
/// retains its digests against, so their order is kept.
#[test]
fn identity_site_robust_receipts_are_a_set_and_structures_keep_their_order() {
    let listed = sealed(vec![external("s1", attested()), external("s2", attested())]);
    let reversed = sealed(vec![external("s2", attested()), external("s1", attested())]);
    assert_eq!(listed.to_bytes("robust").unwrap(), reversed.to_bytes("robust").unwrap());
    assert_eq!(listed.receipts()[0].atom_id, "s1");
    let c = admissible(StructuralPolicy::RequireInvariantBestAction, require_supported());
    let atoms = two_atoms();
    let claims = supported_profile();
    let result = assess(&c, &atoms, &claims);
    assert!(
        RobustResultArtifact::new(
            &c,
            result.clone(),
            &claims,
            &atoms,
            vec![external("s1", attested()), external("s1", attested())],
        )
        .is_err()
    );
    let mut swapped = two_atoms();
    swapped.swap(0, 1);
    let ids: Vec<String> = listed.atom_digests().into_iter().map(|(id, _)| id).collect();
    let swapped_result = assess(&c, &swapped, &claims);
    let reordered =
        RobustResultArtifact::new(&c, swapped_result, &claims, &swapped, vec![]).unwrap();
    let swapped_ids: Vec<String> = reordered.atom_digests().into_iter().map(|(id, _)| id).collect();
    assert_eq!(ids, vec!["s1".to_owned(), "s2".to_owned()]);
    assert_eq!(swapped_ids, vec!["s2".to_owned(), "s1".to_owned()]);
    let receipts = [external("s1", attested()), external("s2", attested())];
    identity_laws::set_laws(&receipts, |items| {
        if items
            .iter()
            .enumerate()
            .any(|(i, item)| items[..i].iter().any(|earlier| earlier.atom_id == item.atom_id))
        {
            return None;
        }
        RobustResultArtifact::new(&c, result.clone(), &claims, &atoms, items.to_vec())
            .ok()
            .and_then(|artifact| artifact.to_bytes("robust").ok())
    });
}
