//! The saved-study container: sections beside the invariant, embedded per-family artifacts
//! verified by their own consumer, statements outside the identity but inside the container
//! digest, the refusal of the earlier container, and byte bounds taken from the context.

use std::collections::BTreeMap;

use antecedent_core::ExecutionContext;
use antecedent_core::recalc::{RetargetSupport, Stage, StageIdentities, StageIdentity};
use antecedent_estimate::{ScoreColumn, ScoreTableWire};
use antecedent_io::compiled_study::{
    NodeConsumer, SealWire, StatementWire, StoredNode, StudyBody, StudyExtras, StudyInvariant,
    StudyNode, StudyParts, StudySource, node_digests, open_expecting_in, write_study,
};
use antecedent_io::container::CompressPolicy;
use antecedent_io::frozen_scores_artifact::{FrozenScoreParts, FrozenScoreTable};
use antecedent_io::study_node::{NodeEdge, ProviderOrData};
use antecedent_io::{
    ArtifactKind, ArtifactManifest, EncodedArtifact, FormatVersion, IoError, ProvenanceWire,
    RetainedArtifactIdentity, SemanticVersion, artifact_identity, pack_section,
};

const ROWS: usize = 12;
const FROZEN_KIND: &str = "frozen_scores_v1";

fn none(_: &str) -> Option<Vec<u8>> {
    None
}

fn digest(label: &str, text: &str) -> StageIdentity {
    StageIdentity::of(label, &[text.as_bytes()])
}

fn declared() -> StageIdentities {
    let mut ids = StageIdentities::new();
    for stage in [
        Stage::Graph,
        Stage::Query,
        Stage::Regime,
        Stage::Evidence,
        Stage::SourcePopulation,
        Stage::TargetPopulation,
        Stage::DataSnapshot,
        Stage::RowDesign,
        Stage::TreatmentGrid,
        Stage::Utility,
    ] {
        ids.set(stage, digest(&stage.label(), "v1"));
    }
    ids.set(Stage::LearnerFoldsRng, digest("learner", "seed"));
    for stage in [Stage::Identification, Stage::ScoreArtifact, Stage::Law, Stage::Decision] {
        ids.set(stage, digest(&stage.label(), "derived"));
    }
    ids
}

fn f(i: usize) -> f64 {
    f64::from(u32::try_from(i).unwrap())
}

fn frozen() -> FrozenScoreTable {
    let declared = declared();
    let fit =
        declared.effective(RetargetSupport::Supported).get(&Stage::ScoreArtifact).copied().unwrap();
    FrozenScoreTable::seal(FrozenScoreParts {
        estimator: "test.scores.v1".to_owned(),
        fit_identity: fit,
        declared,
        input_rows: 30,
        table: ScoreTableWire {
            observed_arm: (0..ROWS).map(|i| u32::try_from(i % 2).unwrap()).collect(),
            propensities: vec![0.5; 2 * ROWS],
            observed_outcome: (0..ROWS).map(|i| f(i) * 0.25).collect(),
            n_rows: ROWS as u64,
            row_index: (0..ROWS).map(|i| u64::try_from(2 * i).unwrap()).collect(),
            fold_ids: (0..ROWS).map(|i| u32::try_from(i % 2).unwrap()).collect(),
            n_folds: 2,
            scores: (0..2 * ROWS).map(|i| f(i).sin()).collect(),
            columns: vec![
                ScoreColumn { arm: 0, threshold: None },
                ScoreColumn { arm: 1, threshold: None },
            ],
            adjustment_set: vec![2],
            nuisance_provenance: "test.scores.v1".to_owned(),
            propensity_clip: Some(0.01),
            treatment: 0,
            intervened: Vec::new(),
        },
    })
    .unwrap()
}

/// The family's own reader: it recomputes the identity from the bytes and binds the declared one.
fn consumers(kind: &str, declared: &str, bytes: &[u8]) -> Option<Result<String, IoError>> {
    (kind == FROZEN_KIND).then(|| {
        FrozenScoreTable::from_bytes(bytes, Some(declared))
            .map(|table| table.identity().to_owned())
            .map_err(|error| IoError::Convert(error.to_string()))
    })
}

fn invariant() -> Vec<u8> {
    StudyInvariant {
        program: [1; 32],
        data_snapshot: [2; 32],
        continuation: Vec::new(),
        plan_schema: 1,
    }
    .encode()
    .unwrap()
}

struct Fixture {
    nodes: Vec<StudyNode>,
    edges: Vec<NodeEdge>,
    seals: Vec<SealWire>,
    statements: Vec<StatementWire>,
}

fn fixture(standing: &str) -> Fixture {
    let table = frozen();
    let scores = StudyNode::embedded(
        "scores",
        FROZEN_KIND.to_owned(),
        table.identity(),
        table.to_bytes("frozen-scores-test").unwrap(),
    );
    let decision = StudyNode::reference(
        "decision",
        "decision_result".to_owned(),
        "decision-1",
        ProviderOrData::Data { snapshot_id: "ledger".into(), digest: "ab".repeat(32) },
    );
    let digests = node_digests(&[scores.clone(), decision.clone()], &[]).unwrap();
    let edges = vec![NodeEdge {
        from: "scores".into(),
        to: "decision".into(),
        upstream_digest: digests["scores"].clone(),
    }];
    Fixture {
        nodes: vec![scores, decision],
        edges,
        seals: vec![SealWire {
            node: "scores".into(),
            law_identity: "law-1".into(),
            content_digest: "content-1".into(),
            terminal: false,
        }],
        statements: vec![StatementWire {
            node: "scores".into(),
            standing: standing.into(),
            text: "scores are frozen".into(),
        }],
    }
}

fn written(fixture: &Fixture, plan: &[u8]) -> antecedent_io::compiled_study::WrittenStudy {
    let invariant = invariant();
    let values = [StoredNode { id: "scores".into(), bytes: b"values".to_vec() }];
    let source = StudySource {
        id: "ledger".into(),
        body: StudyBody {
            role: antecedent_io::catalog_role::PROVIDER_PAYLOAD.into(),
            bytes: b"provider receipt".to_vec(),
            external_uri: None,
            required: true,
            summary_only: false,
            names: Vec::new(),
        },
    };
    let sources = [source];
    write_study(
        StudyParts { invariant: &invariant, bodies: &[], claim: None },
        StudyExtras {
            plan: Some(plan),
            seals: &fixture.seals,
            statements: &fixture.statements,
            nodes: &fixture.nodes,
            edges: &fixture.edges,
            values: &values,
            sources: &sources,
            digest_scheme: None,
        },
    )
    .unwrap()
}

fn open(
    bytes: &[u8],
    identity: &str,
    ctx: &ExecutionContext,
    consumers: &NodeConsumer<'_>,
) -> Result<antecedent_io::compiled_study::OpenedStudy, IoError> {
    let retained = RetainedArtifactIdentity::from_hex(identity).unwrap();
    open_expecting_in(bytes, &retained, &none, false, ctx, consumers)
}

#[test]
fn a_study_with_an_embedded_family_artifact_round_trips_and_is_verified_by_its_consumer() {
    let fixture = fixture("current");
    let study = written(&fixture, b"canonical plan");
    let ctx = ExecutionContext::production_default(0);
    let opened = open(&study.bytes, &study.expected_identity, &ctx, &consumers).unwrap();
    assert_eq!(opened.plan.as_deref(), Some(b"canonical plan".as_slice()));
    assert_eq!(opened.nodes, fixture.nodes);
    assert_eq!(opened.edges, fixture.edges);
    assert_eq!(opened.seals, fixture.seals);
    assert_eq!(opened.statements, fixture.statements);
    assert_eq!(opened.node_values.get("scores"), Some(&b"values".to_vec()));
    assert_eq!(opened.sources.get("ledger"), Some(&b"provider receipt".to_vec()));
    let stored: BTreeMap<_, _> =
        opened.nodes.iter().map(|node| (node.id.as_str(), node.kind.as_str())).collect();
    assert_eq!(stored["scores"], FROZEN_KIND);
    // Replay of an opaque plan is refused, never silently skipped.
    let refusal = opened.replay_plan().unwrap_err();
    assert_eq!(refusal.reason_detail(), Some("compiled_study.plan_replay_unavailable"));
}

#[test]
fn an_embedded_node_the_consumer_cannot_verify_is_refused() {
    let mut fixture = fixture("current");
    fixture.nodes[0].identity = "another-identity".into();
    let digests = node_digests(&fixture.nodes, &[]).unwrap();
    fixture.edges[0].upstream_digest = digests["scores"].clone();
    let study = written(&fixture, b"plan");
    let ctx = ExecutionContext::production_default(0);
    assert!(open(&study.bytes, &study.expected_identity, &ctx, &consumers).is_err());
    // A kind with no registered consumer is refused rather than trusted.
    let fixture = self::fixture("current");
    let study = written(&fixture, b"plan");
    let no_consumer: &NodeConsumer<'_> = &|_, _, _| None;
    assert!(open(&study.bytes, &study.expected_identity, &ctx, no_consumer).is_err());
}

#[test]
fn an_edge_that_does_not_carry_its_upstream_digest_is_refused_on_write() {
    let mut fixture = fixture("current");
    fixture.edges[0].upstream_digest = "0".repeat(64);
    let invariant = invariant();
    let refused = write_study(
        StudyParts { invariant: &invariant, bodies: &[], claim: None },
        StudyExtras { nodes: &fixture.nodes, edges: &fixture.edges, ..StudyExtras::default() },
    );
    assert!(refused.is_err());
}

#[test]
fn a_mismatched_expectation_is_refused_before_anything_else_is_read() {
    let study = written(&fixture("current"), b"plan");
    let ctx = ExecutionContext::production_default(0);
    let other = RetainedArtifactIdentity::of_bytes(b"another invariant").to_hex();
    let error = open(&study.bytes, &other, &ctx, &consumers).unwrap_err();
    assert!(error.to_string().contains("expected identity does not match"), "{error}");
}

#[test]
fn statements_are_outside_the_identity_and_inside_the_container_digest() {
    let current = written(&fixture("current"), b"plan");
    let withdrawn = written(&fixture("withdrawn"), b"plan");
    assert_eq!(current.expected_identity, withdrawn.expected_identity);
    assert_ne!(artifact_identity(&current.bytes), artifact_identity(&withdrawn.bytes));
    let ctx = ExecutionContext::production_default(0);
    let opened = open(&withdrawn.bytes, &withdrawn.expected_identity, &ctx, &consumers).unwrap();
    assert_eq!(opened.statements[0].standing, "withdrawn");
}

fn legacy_container() -> (Vec<u8>, String) {
    let invariant = b"legacy-writer-output".to_vec();
    let (descriptor, stored) = pack_section(
        "program.invariant",
        "application/octet-stream",
        invariant.clone(),
        CompressPolicy::Never,
    );
    let format = FormatVersion { major: 0, minor: 6 };
    let artifact = EncodedArtifact {
        manifest: ArtifactManifest {
            format_version: format,
            minimum_reader_version: format,
            artifact_kind: ArtifactKind::Other("compiled_study_v1".into()),
            library_version: SemanticVersion::from_crate_version(env!("CARGO_PKG_VERSION"))
                .unwrap(),
            artifact_id: "compiled-study".into(),
            sections: vec![descriptor],
            provenance: ProvenanceWire { note: "compiled_study_v1".into() },
        },
        sections: vec![stored],
    };
    let mut bytes = Vec::new();
    artifact.write_to(&mut bytes).unwrap();
    (bytes, artifact_identity(&invariant).to_hex())
}

#[test]
fn a_compiled_study_v1_container_is_refused_with_the_conversion() {
    let (bytes, identity) = legacy_container();
    let ctx = ExecutionContext::production_default(0);
    let error = open(&bytes, &identity, &ctx, &consumers).unwrap_err();
    assert_eq!(error.reason_detail(), Some("compiled_study.retired_format"));
    assert!(error.to_string().contains("export the prepared study again"), "{error}");
    let direct = antecedent_io::compiled_study::open(&bytes, &identity, &none, false).unwrap_err();
    assert_eq!(direct.reason_detail(), Some("compiled_study.retired_format"));
}

#[test]
fn the_byte_bounds_come_from_the_execution_context() {
    let study = written(&fixture("current"), b"plan");
    let tight = ExecutionContext::production(1, 1)
        .with_memory_limit(Some(u64::try_from(study.bytes.len() / 4).unwrap()));
    let error = open(&study.bytes, &study.expected_identity, &tight, &consumers).unwrap_err();
    assert!(!error.to_string().is_empty());
    let roomy = ExecutionContext::production(1, 1)
        .with_memory_limit(Some(u64::try_from(study.bytes.len() * 4).unwrap()));
    assert!(open(&study.bytes, &study.expected_identity, &roomy, &consumers).is_ok());
}
