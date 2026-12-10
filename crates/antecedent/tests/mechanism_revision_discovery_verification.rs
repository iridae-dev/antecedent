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
    ClassVerdict, DecisionArm, MechanismPoolingRequest, PoolingMemberSpec, RevisionContext,
};
use antecedent::analysis::mechanism_revision::{
    DiscoveredEdge, DiscoveredEndpoint, DiscoveredMark, DiscoveredStructureView,
    EvidenceMembership, EvidenceRole, ProposalKind, ProposalReport,
};
use antecedent::{
    DependenceInput, EvidenceLedgerSession, MechanismCompositionRequest, MechanismInput,
    MechanismRevisionSession, MechanismSource, RevisionOptions, SourceRevision, StackCandidate,
    StackValidation, StackingConfig, StudyBuilder,
};
use antecedent_contract::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_contract::mechanism_revision::{IdentificationObligation, UnresolvedRevisionIssue};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_core::SemanticDigest;
use antecedent_core::reason_details::mechanism_revision as reason;
use antecedent_design::decision_structural::StructuralVerdict;
use antecedent_design::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_model::compose::pooling::{ContinuityHandling, Exchangeability, TauTreatment};
use antecedent_model::compose::{
    CrossCovarianceBlock, Domain, MechanismUncertainty, ParameterTerm, SampleTable,
    UncertaintyMeaning,
};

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
    /// Rows 100..200: the data the live mechanism of `M` was fitted on.
    fit: SourceId,
    /// Rows 500..600: the data the live mechanism of `X` was fitted on.
    fit_x: SourceId,
    /// Rows 600..700: the data the live mechanism of `Z` was fitted on.
    fit_z: SourceId,
    /// Rows 700..800: the data a reversed mechanism of `X` is fitted on.
    fit_x_reversed: SourceId,
    /// Rows 200..300.
    validation: SourceId,
    /// Rows 250..350: shares fifty rows with `validation`.
    validation_shifted: SourceId,
    /// Rows 50..100: shares rows with `discovery` only, so the fit evidence a revision declares
    /// does not refuse it before the lineage does.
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
    let discovery_overlap = add(&mut ledger, "rows shared with discovery", 50..100);
    let fresh = add(&mut ledger, "fresh rows", 400..500);
    let fit_x = add(&mut ledger, "fit rows of X", 500..600);
    let fit_z = add(&mut ledger, "fit rows of Z", 600..700);
    let fit_x_reversed = add(&mut ledger, "fit rows of the reversed X", 700..800);
    let undeclared = ledger
        .add_source(SourceDeclaration::new("rows never listed", SourceKind::ObservationSet))
        .unwrap();
    Fixture {
        ledger,
        discovery,
        fit,
        fit_x,
        fit_z,
        fit_x_reversed,
        validation,
        validation_shifted,
        discovery_overlap,
        fresh,
        undeclared,
    }
}

fn session(fx: &Fixture) -> MechanismRevisionSession {
    let mechanisms = vec![
        mechanism("X", &[], fx.fit_x, "X"),
        mechanism("Z", &[], fx.fit_z, "Z"),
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

fn validation_options(fx: &Fixture, source: SourceId) -> RevisionOptions<'_> {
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
    // Discovery that agrees with the live structure proposes nothing to revise.
    let agreed = propose(&session, &fx, &view(&["X", "Z", "M"], vec![arrow("X", "M")]));
    assert!(agreed.proposals().is_empty() && agreed.unresolved().is_empty());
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
    // The alternative accepted for a discovered added parent has the structure of the wider
    // declaration whatever its fit, and not the live structure.
    let mut lineage = session(&fx);
    let report =
        propose(&lineage, &fx, &view(&["X", "Z", "M"], vec![arrow("X", "M"), arrow("Z", "M")]));
    let options = RevisionOptions { ledger: Some(&fx.ledger), ..RevisionOptions::default() };
    let accepted = lineage
        .accept_proposal(
            &report.proposals()[0],
            vec![mechanism("M", &[("X", 0.2), ("Z", 0.3)], fx.fresh, "M-discovered")],
            &options,
            &ctx(),
        )
        .unwrap()
        .versions()[0];
    let discovered = &lineage.input_of(accepted).unwrap().declaration;
    assert_eq!(
        antecedent_contract::mechanism_revision::mechanism_structure_identity(discovered),
        antecedent_contract::mechanism_revision::mechanism_structure_identity(&wider),
    );
    assert_ne!(
        antecedent_contract::mechanism_revision::mechanism_structure_identity(discovered),
        antecedent_contract::mechanism_revision::mechanism_structure_identity(&live),
    );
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

/// Validation rows of `X`, `Z` and `M` with `M = 0.4 X + 0.1 Z` and a deterministic residual.
fn validation_rows() -> SampleTable {
    let n = 60;
    let x: Vec<f64> = (0..n).map(|i| (f64::from(i) * 0.37).sin() * 2.0).collect();
    let z: Vec<f64> = (0..n).map(|i| (f64::from(i) * 0.91).cos() * 2.0).collect();
    let m: Vec<f64> = x
        .iter()
        .zip(&z)
        .zip(0..n)
        .map(|((x, z), i)| 0.4 * x + 0.1 * z + 0.3 * (f64::from(i) * 1.7).sin())
        .collect();
    SampleTable { variables: vec!["X".into(), "Z".into(), "M".into()], columns: vec![x, z, m] }
}

fn decision() -> DecisionContract {
    let action = |id: &str, regime: &str| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![ScientificQuantity { regime_id: regime.into(), ..quantity("M") }],
        utility: UtilityExpr::Input(0),
    };
    DecisionContract {
        actions: vec![action("A", "do(X=1)"), action("B", "do(X=0)")],
        utility_units: "u".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "pop".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::BayesOverStructures,
    }
}

fn arms() -> Vec<DecisionArm> {
    vec![
        DecisionArm { regime_id: "do(X=1)".into(), interventions: vec![("X".into(), 1.0)] },
        DecisionArm { regime_id: "do(X=0)".into(), interventions: vec![("X".into(), 0.0)] },
    ]
}

/// Discover `structure`, accept the one proposal with `fitted` numbers, compose the accepted
/// versions, stack them against the live composition and decide over the stack.
fn through_the_stack(
    fx: &Fixture,
    structure: &DiscoveredStructureView,
    fitted: Vec<MechanismInput>,
) -> (antecedent::StackedMechanismComposition, MechanismRevisionSession) {
    let mut session = session(fx);
    let report = propose(&session, fx, structure);
    let live_m = session.version_of("M").unwrap();
    let options = RevisionOptions { ledger: Some(&fx.ledger), ..RevisionOptions::default() };
    let accepted = session
        .accept_proposal(&report.proposals()[0], fitted, &options, &ctx())
        .expect("the fitted numbers are accepted");
    let composed = session.composition_with(&accepted.versions(), &ctx()).unwrap();
    let stacked = session
        .stack(
            vec![
                StackCandidate {
                    label: "live".into(),
                    composition: session.composition().unwrap().clone(),
                    version: Some(live_m),
                },
                StackCandidate {
                    label: "discovered".into(),
                    composition: composed,
                    version: Some(accepted.versions()[0]),
                },
            ],
            StackValidation::Gaussian(validation_rows()),
            vec![
                EvidenceMembership::new(EvidenceRole::Fit, [fx.fit]),
                EvidenceMembership::new(EvidenceRole::Validation, [fx.fresh]),
            ],
            &fx.ledger,
            StackingConfig::new(0, 7),
            &ctx(),
        )
        .expect("the stack is fitted on fresh validation rows");
    (stacked, session)
}

fn decide_over(stacked: &antecedent::StackedMechanismComposition) {
    // The candidates are two different structures, identified by their structure and
    // composition and not by their labels.
    assert_ne!(stacked.candidate_identity(0), stacked.candidate_identity(1));
    stacked.declared_structure().expect("the stack's structures are declared graphs");
    let result = stacked
        .decide_over_arms(&decision(), &quantity("M"), &arms(), 64, &ctx())
        .expect("evidence drawn from each candidate's own composition decides");
    assert_eq!(result.actions.len(), 2);
    assert!(matches!(result.verdict, StructuralVerdict::BayesChoice { .. }));
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_discovered_added_parent_composes_stacks_and_decides() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let (stacked, _) = through_the_stack(
        &fx,
        &view(&["X", "Z", "M"], vec![arrow("X", "M"), arrow("Z", "M")]),
        vec![mechanism("M", &[("X", 0.4), ("Z", 0.1)], fx.fit, "M2")],
    );
    decide_over(&stacked);
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_discovered_reversal_composes_stacks_and_decides() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let (stacked, _) = through_the_stack(
        &fx,
        &view(&["X", "Z", "M"], vec![arrow("M", "X")]),
        vec![
            mechanism("M", &[], fx.fit, "M2"),
            mechanism("X", &[("M", 0.5)], fx.fit_x_reversed, "X2"),
        ],
    );
    decide_over(&stacked);
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_new_collider_is_not_a_member_of_the_discovered_class() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let session = session(&fx);
    // X - M - Z with both edges undirected: M -> X and M -> Z are members; X -> M <- Z is a new
    // collider and is not.
    let structure = view(
        &["X", "Z", "M"],
        vec![
            edge("X", "M", DiscoveredMark::Tail, DiscoveredMark::Tail),
            edge("Z", "M", DiscoveredMark::Tail, DiscoveredMark::Tail),
        ],
    );
    let report = propose(&session, &fx, &structure);
    // Each difference from the live X -> M is proposed alone: the other orientation of X - M
    // (M -> X) and the two orientations of the new edge Z - M (M -> Z, and Z -> M which makes
    // the collider X -> M <- Z). The reversal and M -> Z are members; the collider is not.
    assert_eq!(report.proposals().len(), 3);
    let (mut members, mut outside) = (0, 0);
    for proposal in report.proposals() {
        let verdict = proposal.class_verdict().expect("every proposal reads the class");
        if parents_of(proposal) == ["X", "Z"] {
            assert_eq!(verdict, ClassVerdict::Outside);
            outside += 1;
        } else {
            assert_eq!(verdict, ClassVerdict::Member);
            members += 1;
        }
    }
    assert_eq!((members, outside), (2, 1));
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_live_parent_the_structure_lacks_proposes_its_removal() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let session = session(&fx);
    // The search covers X, Z and M and finds no edge at all: the live X -> M is the only
    // difference, so exactly one proposal removes X from M's parents.
    let report = propose(&session, &fx, &view(&["X", "Z", "M"], Vec::new()));
    assert_eq!(report.proposals().len(), 1);
    let proposal = &report.proposals()[0];
    assert_eq!(proposal.kind(), ProposalKind::RemovedParent);
    assert_eq!(proposal.changes().len(), 1);
    assert_eq!(proposal.changes()[0].variable_id, "M");
    assert!(parents_of(proposal).is_empty());
    assert!(report.unresolved().is_empty());
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn an_orientation_conflict_leaves_an_added_directed_edge_unresolved() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let session = session(&fx);
    // Z -> M has no live edge: which variable gets the parent is an orientation read, so under
    // a conflict nothing is proposed and the pair is reported as unresolved structure.
    let mut structure = view(&["X", "Z", "M"], vec![arrow("X", "M"), arrow("Z", "M")]);
    structure.orientation_conflict = true;
    let report = propose(&session, &fx, &structure);
    assert!(report.proposals().is_empty());
    assert_eq!(report.unresolved().len(), 1);
    assert_eq!(
        report.refusals().iter().map(|r| r.to_external().detail).collect::<Vec<_>>(),
        [reason::UNRESOLVED_STRUCTURE]
    );
    assert!(matches!(
        report.unresolved(),
        [UnresolvedRevisionIssue::UnresolvedStructure { reason, .. }] if reason == "orientation_conflict"
    ));
}

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn retiring_a_version_shared_by_every_candidate_withdraws_the_stacked_claim() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let (stacked, mut session) = through_the_stack(
        &fx,
        &view(&["X", "Z", "M"], vec![arrow("X", "M"), arrow("Z", "M")]),
        vec![mechanism("M", &[("X", 0.4), ("Z", 0.1)], fx.fit, "M2")],
    );
    // The claim rests on every version the candidates compose, the shared `X` and `Z` included.
    let claim = stacked.claim("stacked", digest(1));
    let shared = session.version_of("X").unwrap();
    assert!(claim.versions.contains(&shared));
    let previous = session.scene(vec![claim.clone()]);
    let unchanged = session.revalidate(&previous, vec![claim.clone()], &fx.ledger).unwrap();
    assert_eq!(unchanged.classify("stacked").unwrap().class.as_str(), "still_valid");
    session.retire(shared, &RevisionOptions::default()).unwrap();
    let after = session.revalidate(&previous, vec![claim], &fx.ledger).unwrap();
    assert_eq!(after.classify("stacked").unwrap().class.as_str(), "withdrawn");
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_structurally_different_successor_withdraws_what_rests_on_the_superseded_version() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let mut session = session(&fx);
    let live = session.version_of("M").unwrap();
    let claim = |session: &MechanismRevisionSession| {
        session.model_conditional_claim("effect", digest(1), digest(2), vec![live])
    };
    let previous = session.scene(vec![claim(&session)]);
    let report =
        propose(&session, &fx, &view(&["X", "Z", "M"], vec![arrow("X", "M"), arrow("Z", "M")]));
    let options = RevisionOptions { ledger: Some(&fx.ledger), ..RevisionOptions::default() };
    let alternative = session
        .accept_proposal(
            &report.proposals()[0],
            vec![mechanism("M", &[("X", 0.4), ("Z", 0.1)], fx.fit, "M2")],
            &options,
            &ctx(),
        )
        .unwrap()
        .versions()[0];
    session.supersede(live, alternative, &options, &ctx()).unwrap();
    let after = session.revalidate(&previous, vec![claim(&session)], &fx.ledger).unwrap();
    assert_eq!(after.classify("effect").unwrap().class.as_str(), "withdrawn");
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn withdrawing_the_rows_a_derived_fit_source_came_from_withdraws_the_claim() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let mut fx = fixture();
    let mut derive = |label: &str| {
        fx.ledger
            .add_source(
                antecedent_contract::evidence_ledger::SourceDeclaration::new(
                    label,
                    SourceKind::FittedModel,
                )
                .with_lineage(
                    antecedent_contract::evidence_ledger::Lineage::DerivedFromUsedData {
                        inputs: vec![fx.fit],
                    },
                ),
            )
            .unwrap()
    };
    let derived_x = derive("fit of X derived from the fit rows");
    let derived_z = derive("fit of Z derived from the fit rows");
    let derived = derive("fit of M derived from the fit rows");
    let mechanisms = vec![
        mechanism("X", &[], derived_x, "X"),
        mechanism("Z", &[], derived_z, "Z"),
        mechanism("M", &[("X", 0.5)], derived, "M"),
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
    let session = MechanismRevisionSession::introduce(
        StudyBuilder::mechanism_composition(request, &ctx()).unwrap(),
    )
    .unwrap();
    let version = session.version_of("M").unwrap();
    // The discovered added parent revises the very version the claim rests on.
    let report =
        propose(&session, &fx, &view(&["X", "Z", "M"], vec![arrow("X", "M"), arrow("Z", "M")]));
    assert_eq!(report.proposals().len(), 1);
    assert_eq!(report.proposals()[0].changes()[0].from, version);
    let claim = || session.model_conditional_claim("effect", digest(1), digest(2), vec![version]);
    let previous = session.scene(vec![claim()]);
    let mut withdrawn = fx.ledger.clone();
    withdrawn
        .revise_source(SourceRevision::Withdraw { target: fx.fit, reason: "retracted".into() })
        .unwrap();
    let after = session.revalidate(&previous, vec![claim()], &withdrawn).unwrap();
    assert_eq!(after.classify("effect").unwrap().class.as_str(), "withdrawn");
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_decision_under_a_non_bayes_policy_keeps_the_declared_policy_and_no_probabilities() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let (stacked, _) = through_the_stack(
        &fx,
        &view(&["X", "Z", "M"], vec![arrow("X", "M"), arrow("Z", "M")]),
        vec![mechanism("M", &[("X", 0.4), ("Z", 0.1)], fx.fit, "M2")],
    );
    let mut contract = decision();
    contract.structural_policy = StructuralPolicy::Maximin;
    let result = stacked
        .decide_over_arms(&contract, &quantity("M"), &arms(), 64, &ctx())
        .expect("the declared policy is evaluated as declared");
    assert!(!matches!(result.verdict, StructuralVerdict::BayesChoice { .. }));
}

fn uncertain(variable: &str, parents: &[(&str, f64)], evidence: SourceId) -> MechanismInput {
    let tag = format!("{variable}:u{}", parents.iter().map(|p| p.1).sum::<f64>());
    let mut input = mechanism(variable, parents, evidence, &tag);
    let mut terms = vec![ParameterTerm::Intercept];
    terms.extend(parents.iter().map(|(p, _)| ParameterTerm::Coefficient((*p).to_owned())));
    let k = terms.len();
    let covariance =
        (0..k * k).map(|i| if i / k == i % k { 0.01 } else { 0.0 }).collect::<Vec<f64>>();
    input.uncertainty = Some(MechanismUncertainty {
        meaning: UncertaintyMeaning::SamplingDistribution,
        parameters: terms,
        covariance,
    });
    input
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn swapping_merging_or_superseding_estimates_under_a_joint_law_is_refused() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let m_terms = vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())];
    let request = MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        edges: vec![("X".into(), "M".into())],
        mechanisms: vec![uncertain("X", &[], fx.fit), uncertain("M", &[("X", 0.5)], fx.fit)],
        admissions: Vec::new(),
        dependence: DependenceInput::CrossCovariance {
            blocks: vec![CrossCovarianceBlock {
                first: "M".into(),
                second: "X".into(),
                first_parameters: m_terms,
                second_parameters: vec![ParameterTerm::Intercept],
                values: vec![0.0, 0.0],
            }],
        },
        admit_declared_mechanisms: false,
    };
    let mut session = MechanismRevisionSession::introduce(
        StudyBuilder::mechanism_composition(request, &ctx()).unwrap(),
    )
    .unwrap();
    let live = session.version_of("M").unwrap();
    // Discovery that agrees with the live structure proposes nothing to swap in.
    let agreed = propose(&session, &fx, &view(&["X", "M"], vec![arrow("X", "M")]));
    assert!(agreed.proposals().is_empty() && agreed.unresolved().is_empty());
    let options = RevisionOptions::default();
    let other = session
        .add_alternative("M", uncertain("M", &[("X", 0.7)], fx.fit), &options)
        .unwrap()
        .versions()[0];
    // The cross-covariance describes the estimates it was declared for, not their replacements.
    let swapped = session.composition_with(&[other], &ctx()).unwrap_err();
    assert_eq!(swapped.code(), "joint_law_required");
    let superseded = session.supersede(live, other, &options, &ctx()).unwrap_err();
    assert_eq!(superseded.code(), "joint_law_required");
    let merged = session
        .merge(vec![live, other], uncertain("M", &[("X", 0.6)], fx.fit), &options, &ctx())
        .unwrap_err();
    assert_eq!(merged.code(), "joint_law_required");
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_specialization_with_another_parent_set_is_not_poolable_with_its_parent() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_discovery_proposals");
    let fx = fixture();
    let mut session = session(&fx);
    let parent = session.version_of("M").unwrap();
    // The child's parent set is the one discovery proposes for M, which the live parent lacks.
    let report =
        propose(&session, &fx, &view(&["X", "Z", "M"], vec![arrow("X", "M"), arrow("Z", "M")]));
    assert_eq!(parents_of(&report.proposals()[0]), ["X", "Z"]);
    let in_b = |mut input: MechanismInput| {
        input.declaration.output.population_id = "pop_b".into();
        for quantity in &mut input.declaration.parents {
            quantity.population_id = "pop_b".into();
        }
        input
    };
    let child = session
        .specialize(
            "M",
            RevisionContext { population_id: "pop_b".into(), regime_id: "observational".into() },
            in_b(mechanism("M", &[("X", 0.4), ("Z", 0.1)], fx.validation, "M:pop_b")),
            &RevisionOptions::default(),
        )
        .unwrap()
        .versions()[0];
    let member = |version, evidence| PoolingMemberSpec {
        version,
        evidence: vec![evidence],
        row_counts: Vec::new(),
        log_sigma_standard_error: None,
    };
    let refusal = session
        .pool(
            &MechanismPoolingRequest {
                parent: member(parent, fx.fit),
                children: vec![member(child, fx.validation)],
                exchangeability: Exchangeability::ParentAndChildren,
                assumption_id: Some("exchangeable".into()),
                tau: TauTreatment::Fixed(0.04),
                continuity: ContinuityHandling::Refuse,
                joint: None,
            },
            &fx.ledger,
            &ctx(),
        )
        .unwrap_err();
    assert!(refusal.details().contains(&reason::POOLING_MEMBERS_NOT_COMPARABLE));
}
