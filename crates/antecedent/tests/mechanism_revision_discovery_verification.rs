//! Hand-enumerated oracles for the revision proposals of a discovered structure.
//!
//! The lineage holds three variables `X`, `Z` and `M`, with `M` fitted on the parent `X`. Every
//! expected proposal below is enumerated from the structure by hand: a definite arrow into `M`
//! from a variable that is not a live parent adds that parent, an undirected edge is an
//! equivalence class of orientations, a bidirected edge is a shared latent cause, an edge with
//! a circle endpoint settles nothing. A proposal has no standing; it becomes a version only when
//! mechanisms fitted for it are accepted, and later validation rows must share no observation
//! with any role of any earlier step of the lineage.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::mechanism_revision::{
    DiscoveredEdge, DiscoveredEndpoint, DiscoveredMark, DiscoveredStructureView,
    EvidenceMembership, EvidenceRole, ProposalKind, ProposalReport,
};
use antecedent::{
    DependenceInput, EvidenceLedgerSession, MechanismCompositionRequest, MechanismInput,
    MechanismRevisionSession, MechanismSource, RevisionOptions, StudyBuilder,
};
use antecedent_contract::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_contract::mechanism_revision::{IdentificationObligation, UnresolvedRevisionIssue};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_core::reason_details::mechanism_revision as reason;
use antecedent_model::compose::Domain;

const REASON: &str = "verification: earn through assurance/verification/verification_records.py";

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: if variable == "X" { QuantityRole::Treatment } else { QuantityRole::Outcome },
        units: "u".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn mechanism(
    variable: &str,
    parents: &[(&str, f64)],
    evidence: SourceId,
    tag: &str,
) -> MechanismInput {
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity(variable),
            parents: parents.iter().map(|(p, _)| quantity(p)).collect(),
            conditioning_variable_ids: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: format!("fit:{tag}"),
            evidence_id: evidence.to_hex(),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::FittedLinear {
            intercept: 0.0,
            sigma: 1.0,
            coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        },
        output_support: Domain::Real,
        parent_domains: parents.iter().map(|(p, _)| ((*p).to_owned(), Domain::Real)).collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

struct Fixture {
    ledger: EvidenceLedgerSession,
    /// Rows 0..100: the data the discovery read.
    discovery: SourceId,
    /// Rows 100..200: the data the live mechanisms were fitted on.
    fit: SourceId,
    /// Rows 200..300.
    validation: SourceId,
    /// Rows 250..350: shares fifty rows with `validation`.
    validation_shifted: SourceId,
    /// Rows 50..150: shares rows with `discovery` and with `fit`.
    discovery_overlap: SourceId,
    /// Rows 400..500: shares nothing.
    fresh: SourceId,
    /// A source whose rows were never listed.
    undeclared: SourceId,
}

fn add(ledger: &mut EvidenceLedgerSession, label: &str, rows: std::ops::Range<u64>) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new(label, SourceKind::ObservationSet)
                .with_observations(rows.map(|i| ObservationId::from_key("unit", &i.to_le_bytes()))),
        )
        .unwrap()
}

fn fixture() -> Fixture {
    let mut ledger = StudyBuilder::evidence_ledger();
    let discovery = add(&mut ledger, "discovery rows", 0..100);
    let fit = add(&mut ledger, "fit rows", 100..200);
    let validation = add(&mut ledger, "validation rows", 200..300);
    let validation_shifted = add(&mut ledger, "shifted validation rows", 250..350);
    let discovery_overlap = add(&mut ledger, "rows shared with discovery", 50..150);
    let fresh = add(&mut ledger, "fresh rows", 400..500);
    let undeclared = ledger
        .add_source(SourceDeclaration::new("rows never listed", SourceKind::ObservationSet))
        .unwrap();
    Fixture {
        ledger,
        discovery,
        fit,
        validation,
        validation_shifted,
        discovery_overlap,
        fresh,
        undeclared,
    }
}

fn session(fx: &Fixture) -> MechanismRevisionSession {
    let mechanisms = vec![
        mechanism("X", &[], fx.fit, "X"),
        mechanism("Z", &[], fx.fit, "Z"),
        mechanism("M", &[("X", 0.5)], fx.fit, "M"),
    ];
    let request = MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        edges: vec![("X".into(), "M".into())],
        mechanisms,
        admissions: Vec::new(),
        dependence: DependenceInput::IndependentByDesign {
            justification: "estimated from disjoint evidence".into(),
        },
        admit_declared_mechanisms: false,
    };
    let composition = StudyBuilder::mechanism_composition(request, &ctx()).unwrap();
    MechanismRevisionSession::introduce(composition).unwrap()
}

fn end(variable: &str, lag: u32, mark: DiscoveredMark) -> DiscoveredEndpoint {
    DiscoveredEndpoint { variable_id: variable.to_owned(), lag, mark }
}

fn edge(a: &str, b: &str, at_a: DiscoveredMark, at_b: DiscoveredMark) -> DiscoveredEdge {
    DiscoveredEdge { a: end(a, 0, at_a), b: end(b, 0, at_b), settled: true }
}

fn arrow(from: &str, to: &str) -> DiscoveredEdge {
    edge(from, to, DiscoveredMark::Tail, DiscoveredMark::Arrow)
}

fn view(variables: &[&str], edges: Vec<DiscoveredEdge>) -> DiscoveredStructureView {
    DiscoveredStructureView {
        variables: variables.iter().map(|v| (*v).to_owned()).collect(),
        edges,
        ..DiscoveredStructureView::default()
    }
}

fn propose(
    session: &MechanismRevisionSession,
    fx: &Fixture,
    structure: &DiscoveredStructureView,
) -> ProposalReport {
    session
        .propose_from_discovery(structure, &[fx.discovery], 0, &fx.ledger, &ctx())
        .expect("a structure over the lineage's variables proposes")
}

fn parents_of(proposal: &antecedent::analysis::mechanism_revision::RevisionProposal) -> Vec<&str> {
    proposal.changes()[0].proposed.parents.iter().map(|p| p.variable_id.as_str()).collect()
}

fn refused_with(
    result: Result<impl std::fmt::Debug, antecedent::MechanismCompositionRefusal>,
    detail: &str,
) {
    let refusal = result.expect_err("the step is refused");
    assert!(refusal.details().contains(&detail), "{:?} lacks {detail}", refusal.details());
}

fn validation_options<'a>(fx: &'a Fixture, source: SourceId) -> RevisionOptions<'a> {
    RevisionOptions {
        memberships: vec![EvidenceMembership::new(EvidenceRole::Validation, [source])],
        ledger: Some(&fx.ledger),
        ..RevisionOptions::default()
    }
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_collider_class_proposes_the_added_parent_with_its_obligation() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let _ = REASON;
    let fx = fixture();
    let session = session(&fx);
    // X -> M <- Z against the live X -> M: exactly one parent is added, to M.
    let report =
        propose(&session, &fx, &view(&["X", "Z", "M"], vec![arrow("X", "M"), arrow("Z", "M")]));
    assert_eq!(report.proposals().len(), 1);
    let proposal = &report.proposals()[0];
    assert_eq!(proposal.kind(), ProposalKind::AddedParent);
    assert_eq!(proposal.changes().len(), 1);
    assert_eq!(proposal.changes()[0].variable_id, "M");
    assert_eq!(parents_of(proposal), ["X", "Z"]);
    assert_eq!(
        proposal.changes()[0].obligations,
        [IdentificationObligation::MechanismParentsChanged { variable_id: "M".into() }]
    );
    assert_eq!(proposal.changes()[0].from, session.version_of("M").unwrap());
    assert_eq!(proposal.sources(), [fx.discovery]);
    assert!(report.unresolved().is_empty());
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn an_undirected_edge_keeps_the_current_orientation_and_proposes_the_reverse() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let session = session(&fx);
    let structure =
        view(&["X", "Z", "M"], vec![edge("X", "M", DiscoveredMark::Tail, DiscoveredMark::Tail)]);
    let report = propose(&session, &fx, &structure);
    // The live X -> M is one member of the class; the other orientation is the proposal.
    assert_eq!(report.proposals().len(), 1);
    let proposal = &report.proposals()[0];
    assert_eq!(proposal.kind(), ProposalKind::ReversedOrientation);
    let variables: Vec<&str> = proposal.changes().iter().map(|c| c.variable_id.as_str()).collect();
    assert_eq!(variables, ["M", "X"]);
    assert!(proposal.equivalent().is_empty());
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_bidirected_edge_proposes_a_latent_cause_and_reports_the_confounding() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let session = session(&fx);
    let structure = view(
        &["X", "Z", "M"],
        vec![arrow("X", "M"), edge("Z", "M", DiscoveredMark::Arrow, DiscoveredMark::Arrow)],
    );
    let report = propose(&session, &fx, &structure);
    assert_eq!(report.proposals().len(), 1);
    let proposal = &report.proposals()[0];
    assert_eq!(proposal.kind(), ProposalKind::LatentCause);
    let variables: Vec<&str> = proposal.changes().iter().map(|c| c.variable_id.as_str()).collect();
    assert_eq!(variables, ["M", "Z"]);
    for change in proposal.changes() {
        assert_eq!(change.proposed.latent_causes.len(), 1);
        assert_eq!(change.proposed.latent_causes[0].latent_id, "latent:M|Z");
        assert_eq!(
            change.obligations,
            [IdentificationObligation::LatentCausesChanged {
                variable_id: change.variable_id.clone()
            }]
        );
    }
    assert!(matches!(report.unresolved(), [UnresolvedRevisionIssue::Confounding { .. }]));
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn an_unresolved_edge_proposes_nothing_and_is_reported() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let session = session(&fx);
    // Z o-> M has a circle endpoint: no orientation is read from it.
    let structure = view(
        &["X", "Z", "M"],
        vec![arrow("X", "M"), edge("Z", "M", DiscoveredMark::Circle, DiscoveredMark::Arrow)],
    );
    let report = propose(&session, &fx, &structure);
    assert!(report.proposals().is_empty());
    assert_eq!(report.unresolved().len(), 1);
    assert_eq!(
        report.refusals().iter().map(|r| r.to_external().detail).collect::<Vec<_>>(),
        [reason::UNRESOLVED_STRUCTURE]
    );
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn an_unchanged_structure_proposes_nothing() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let session = session(&fx);
    let report = propose(&session, &fx, &view(&["X", "Z", "M"], vec![arrow("X", "M")]));
    assert!(report.proposals().is_empty() && report.unresolved().is_empty());
    assert_eq!(report.unchanged(), ["M", "X", "Z"]);
    assert!(report.not_searched().is_empty());
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_proposal_identity_does_not_depend_on_variable_or_edge_order() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let session = session(&fx);
    let forward = view(&["X", "Z", "M"], vec![arrow("X", "M"), arrow("Z", "M")]);
    let backward = view(&["M", "Z", "X"], vec![arrow("Z", "M"), arrow("X", "M")]);
    let first = propose(&session, &fx, &forward);
    let second = propose(&session, &fx, &backward);
    // The second pass reads observations the first read, so the passes differ and the identity
    // of the proposal (what it changes) does not.
    assert_eq!(first.proposals()[0].id(), second.proposals()[0].id());
    assert_eq!(first.proposals()[0].prior_discovery_passes(), 0);
    assert_eq!(second.proposals()[0].prior_discovery_passes(), 1);
    // A fresh session reads both orders as first passes: identical reports.
    let fresh = self::session(&fx);
    assert_eq!(first.identity(), propose(&fresh, &fx, &backward).identity());
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_lagged_structure_is_refused_by_name() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let session = session(&fx);
    let lagged = DiscoveredEdge {
        a: end("X", 1, DiscoveredMark::Tail),
        b: end("M", 0, DiscoveredMark::Arrow),
        settled: true,
    };
    refused_with(
        session.propose_from_discovery(
            &view(&["X", "Z", "M"], vec![lagged]),
            &[fx.discovery],
            0,
            &fx.ledger,
            &ctx(),
        ),
        reason::PROPOSAL_UNSUPPORTED_LAG,
    );
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn later_validation_never_reuses_earlier_rows_of_any_role() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let mut session = session(&fx);
    let structure = view(&["X", "Z", "M"], vec![arrow("X", "M"), arrow("Z", "M")]);
    let _ = propose(&session, &fx, &structure);
    let alternative = || mechanism("M", &[("X", 0.4), ("Z", 0.1)], fx.fit, "M2");
    // Rows the discovery read (proposal role of an earlier step) cannot validate.
    refused_with(
        session.add_alternative("M", alternative(), &validation_options(&fx, fx.discovery_overlap)),
        reason::PROPOSAL_LINEAGE_OVERLAP,
    );
    // Rows whose observations were never listed cannot be shown independent.
    refused_with(
        session.add_alternative("M", alternative(), &validation_options(&fx, fx.undeclared)),
        reason::MEMBERSHIP_VALIDATION_OVERLAP_UNKNOWN,
    );
    // Disjoint rows validate, and then burn: a later step may not validate on any of them.
    session
        .add_alternative("M", alternative(), &validation_options(&fx, fx.validation))
        .expect("rows no earlier step used validate");
    refused_with(
        session.add_alternative(
            "M",
            mechanism("M", &[("Z", 0.3)], fx.fit, "M3"),
            &validation_options(&fx, fx.validation_shifted),
        ),
        reason::PROPOSAL_LINEAGE_OVERLAP,
    );
    session
        .add_alternative(
            "M",
            mechanism("M", &[("Z", 0.3)], fx.fit, "M3"),
            &validation_options(&fx, fx.fresh),
        )
        .expect("fresh rows validate");
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn an_accepted_proposal_adds_the_alternative_and_needs_reidentification() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let mut session = session(&fx);
    let live = session.version_of("M").unwrap();
    let report =
        propose(&session, &fx, &view(&["X", "Z", "M"], vec![arrow("X", "M"), arrow("Z", "M")]));
    let proposal = &report.proposals()[0];
    let options = RevisionOptions { ledger: Some(&fx.ledger), ..RevisionOptions::default() };
    // Numbers that do not have the proposed coordinates are refused and change nothing.
    let versions_before = session.lineage().len();
    refused_with(
        session.accept_proposal(
            proposal,
            vec![mechanism("M", &[("X", 0.5)], fx.fit, "M2")],
            &options,
            &ctx(),
        ),
        reason::PROPOSAL_MISMATCH,
    );
    assert_eq!(session.lineage().len(), versions_before);
    let accepted = session
        .accept_proposal(
            proposal,
            vec![mechanism("M", &[("X", 0.4), ("Z", 0.1)], fx.fit, "M2")],
            &options,
            &ctx(),
        )
        .expect("fitted numbers with the proposed coordinates are accepted");
    assert_eq!(accepted.versions().len(), 1);
    assert!(accepted.outcomes()[0].classification.requires_reidentification());
    assert!(!accepted.derivation_reusable());
    // An alternative is live beside the current version, which still stands.
    assert_eq!(session.version_of("M"), Some(live));
    assert_eq!(session.lineage().len(), versions_before + 1);
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn an_alternative_identical_to_a_live_version_is_refused() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let mut session = session(&fx);
    let versions_before = session.lineage().len();
    let options = RevisionOptions { ledger: Some(&fx.ledger), ..RevisionOptions::default() };
    // The same declaration as the live mechanism of M adds no alternative to compare.
    refused_with(
        session.add_alternative("M", mechanism("M", &[("X", 0.5)], fx.fit, "M"), &options),
        reason::LINEAGE_ALTERNATIVE_IDENTICAL,
    );
    assert_eq!(session.lineage().len(), versions_before);
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_structural_identity_ignores_the_fit_and_follows_the_parents() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let refit = mechanism("M", &[("X", 0.9)], fx.fresh, "M-refit").declaration;
    let live = mechanism("M", &[("X", 0.5)], fx.fit, "M").declaration;
    let wider = mechanism("M", &[("X", 0.4), ("Z", 0.1)], fx.fit, "M").declaration;
    assert_eq!(
        antecedent_contract::mechanism_revision::mechanism_structure_identity(&live),
        antecedent_contract::mechanism_revision::mechanism_structure_identity(&refit),
    );
    assert_ne!(
        antecedent_contract::mechanism_revision::mechanism_structure_identity(&live),
        antecedent_contract::mechanism_revision::mechanism_structure_identity(&wider),
    );
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_study_binding_follows_the_structure_of_the_live_mechanisms() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let mut session = session(&fx);
    let before = session.study_binding_hex();
    let report =
        propose(&session, &fx, &view(&["X", "Z", "M"], vec![arrow("X", "M"), arrow("Z", "M")]));
    let options = RevisionOptions { ledger: Some(&fx.ledger), ..RevisionOptions::default() };
    session
        .accept_proposal(
            &report.proposals()[0],
            vec![mechanism("M", &[("X", 0.4), ("Z", 0.1)], fx.fit, "M2")],
            &options,
            &ctx(),
        )
        .unwrap();
    // An alternative beside the live version leaves the study's structure as it was.
    assert_eq!(session.study_binding_hex(), before);
}
