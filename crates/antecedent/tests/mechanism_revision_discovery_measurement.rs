//! Measurement of the revision proposals of a discovered structure against a planted truth.
//!
//! A lineage fitted on `M` given `X` is set beside a structure in which `Z` was planted as a
//! second cause of `M`. The truth is the proposal set enumerated by hand from the planted
//! change: one added parent, on `M`, with the parent coordinates `(X, Z)`, one identification
//! obligation, nothing left unresolved. The assay scores the set the facade proposes against
//! that enumeration, exactly; no tolerance band and no sampling design applies.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    clippy::too_many_arguments,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::mechanism_revision::{
    DiscoveredEdge, DiscoveredEndpoint, DiscoveredMark, DiscoveredStructureView, ProposalKind,
};
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismRevisionSession,
    MechanismSource, StudyBuilder,
};
use antecedent_contract::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_model::compose::Domain;
use common::measurement::{Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts};

fn planted_quantity(variable: &str) -> ScientificQuantity {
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

fn planted_mechanism(
    variable: &str,
    parents: &[(&str, f64)],
    evidence: SourceId,
) -> MechanismInput {
    MechanismInput {
        declaration: MechanismDeclaration {
            output: planted_quantity(variable),
            parents: parents.iter().map(|(p, _)| planted_quantity(p)).collect(),
            conditioning_variable_ids: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: format!("fit:{variable}"),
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

fn planted_edge(from: &str, to: &str) -> DiscoveredEdge {
    let end = |variable: &str, mark| DiscoveredEndpoint {
        variable_id: variable.to_owned(),
        lag: 0,
        mark,
    };
    DiscoveredEdge {
        a: end(from, DiscoveredMark::Tail),
        b: end(to, DiscoveredMark::Arrow),
        settled: true,
    }
}

/// The proposal set of the planted change, as the numbers the truth enumerates.
fn proposed_set() -> Vec<f64> {
    let ctx = ExecutionContext::for_tests(5);
    let mut ledger = StudyBuilder::evidence_ledger();
    let rows = |range: std::ops::Range<u64>| {
        range.map(|i| ObservationId::from_key("unit", &i.to_le_bytes()))
    };
    let discovery = ledger
        .add_source(
            SourceDeclaration::new("discovery rows", SourceKind::ObservationSet)
                .with_observations(rows(0..100)),
        )
        .unwrap();
    let fit = ledger
        .add_source(
            SourceDeclaration::new("fit rows", SourceKind::ObservationSet)
                .with_observations(rows(100..200)),
        )
        .unwrap();
    let request = MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        edges: vec![("X".into(), "M".into())],
        mechanisms: vec![
            planted_mechanism("X", &[], fit),
            planted_mechanism("Z", &[], fit),
            planted_mechanism("M", &[("X", 0.5)], fit),
        ],
        admissions: Vec::new(),
        dependence: DependenceInput::IndependentByDesign {
            justification: "estimated from disjoint evidence".into(),
        },
        admit_declared_mechanisms: false,
    };
    let composition = StudyBuilder::mechanism_composition(request, &ctx).unwrap();
    let session = MechanismRevisionSession::introduce(composition).unwrap();
    let structure = DiscoveredStructureView {
        variables: vec!["M".into(), "X".into(), "Z".into()],
        edges: vec![planted_edge("X", "M"), planted_edge("Z", "M")],
        ..DiscoveredStructureView::default()
    };
    let report = session
        .propose_from_discovery(&structure, &[discovery], 0, &ledger, &ctx)
        .expect("the planted structure proposes");
    let proposal = report.proposals().first().expect("one proposal");
    let kind = match proposal.kind() {
        ProposalKind::AddedParent => 0.0,
        _ => 1.0,
    };
    #[allow(clippy::cast_precision_loss, reason = "counts of a handful of items")]
    let values = vec![
        report.proposals().len() as f64,
        kind,
        proposal.changes()[0].proposed.parents.len() as f64,
        proposal.obligations().len() as f64,
        report.unresolved().len() as f64,
    ];
    values
}

#[doc = "antecedent-measurement-group 2719 once"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_revision_discovery_proposals mechanism_revision.discovery_proposals.point.1 cov.mechanism_revision_discovery_proposals.not_applicable.frequentist.none.l95.proposals_of_a_planted_structure_change_are_the_hand_set.v2_validation_not_applicable.point"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn proposals_of_a_planted_structure_change_are_the_hand_set() {
    let truth = [(1.0, 0.0), (0.0, 0.0), (2.0, 0.0), (1.0, 0.0), (0.0, 0.0)];
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "proposals_of_a_planted_structure_change_are_the_hand_set",
            dgp: "planted_added_parent_on_a_three_variable_lineage",
            interval: "none",
        },
        REPORTED_LEVEL,
    )
    .labelled("point")
    .measures("capability", "structural.mechanism_revision_discovery_proposals")
    .for_product("MechanismRevisionDiscoveryProposals");
    let construction = Construction {
        query: "mechanism_revision.discovery_proposals.point.1".into(),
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
        reported_level: REPORTED_LEVEL,
        unit: Some("capability\tstructural.mechanism_revision_discovery_proposals".into()),
    };
    let scope = ScopeFacts {
        row_count: 100,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let returned = proposed_set();
    let matched = returned.len() == truth.len()
        && returned.iter().zip(&truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
    assert!(matched, "{returned:?} vs {truth:?}");
    tally.bind_validation(&construction, scope, "not_applicable");
    tally.record_exact_fixture(&returned, matched);
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
}
