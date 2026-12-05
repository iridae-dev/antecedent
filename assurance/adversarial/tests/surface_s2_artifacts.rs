//! Sealed artifact formats and replayed entry points refuse crafted hostile input with their
//! stated typed refusal, and admit the control that differs only in that input.
//!
//! Each case states its rule from the documentation of the entry it exercises: a stored derived
//! value that does not replay is refused, a retained identity the bytes do not carry is refused, a
//! container of another kind is never read, another version is refused before the payload is
//! interpreted, a table with no rows or ragged unit lists is refused, and a cancelled run is the
//! registered cancellation refusal. Expected values are closed forms stated in the comments, never
//! an earlier output.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent_contract::adaptive_design::{
    AdaptiveDesignContract, AdaptiveDesignDeclaration, AssignmentFamily, BoundarySidedness,
    DelayMechanism, InferenceParadigm, InterimAnalysis, MonitoringStrategy, OutcomeAvailability,
    OutcomeStructure, PolicyEpoch, ProcedureCell, SpendingKind, StoppingRuleDeclaration,
    StoppingRuleKind, StoppingSpec,
};
use antecedent_contract::composition_verification::{
    CalibrationDeclaration, CompositionGraph, CompositionNode, DependencyKind, NodeKind,
};
use antecedent_contract::evidence_ledger::{
    EvidenceLedger, ObservationId, SourceDeclaration, SourceKind,
};
use antecedent_contract::interface_contract::{
    CalibrationStatus, ConsumedPort, ContractOperation, DependenceRequirement, InterfaceContract,
    ProducedPort, SupportDomain,
};
use antecedent_contract::{DistributionMeaning, QuantityRole, ScientificQuantity};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_io::IoError;
use antecedent_io::scenario_covariance_artifact::{
    CovarianceMethodWire, CovarianceScenarioWire, CovarianceSpec, FunctionalWire, RowTableWire,
    ScenarioCovarianceConsumeLimits, ScoreTermWire,
};
use antecedent_io_core::artifact_codec::{
    ArtifactContainer, CONTENT_CBOR, OutSection, encode_container,
};

/// A container of the given kind holding one CBOR section, as a foreign or mislaid artifact.
fn container(kind: &str, section: &str, payload: &[u8]) -> Vec<u8> {
    let header = ArtifactContainer {
        kind,
        note: "adversarial",
        max_bytes: 1 << 20,
        artifact_id: "s2-artifact",
        library_version: env!("CARGO_PKG_VERSION"),
    };
    let sections = [OutSection { id: section, content_type: CONTENT_CBOR, bytes: payload }];
    match encode_container(&header, &sections) {
        Ok(bytes) => bytes,
        Err(error) => panic!("a container encodes: {error:?}"),
    }
}

/// One CBOR map holding only a format version, the field every versioned decoder reads first.
fn version_only(version: u32) -> Vec<u8> {
    match antecedent_io::to_cbor(&BTreeMap::from([("version", version)])) {
        Ok(bytes) => bytes,
        Err(error) => panic!("a map encodes: {error:?}"),
    }
}

// ---------------------------------------------------------------------------------------------
// Adaptive monitoring contract.
// ---------------------------------------------------------------------------------------------

/// Twelve units, two arms, two interim looks at information 1/2 and 1, O'Brien-Fleming-type
/// alpha spending of 0.05 two-sided.
fn group_sequential() -> AdaptiveDesignDeclaration {
    let cell = ProcedureCell {
        assignment: AssignmentFamily::FixedRandomization,
        outcome: OutcomeStructure::SingleOutcome,
        monitoring: MonitoringStrategy::GroupSequential,
        stopping: StoppingRuleKind::Efficacy,
    };
    let assigned_arm: Vec<u32> = (0..12).map(|unit| unit % 2).collect();
    AdaptiveDesignDeclaration {
        label: "group_sequential_trial".to_owned(),
        cell,
        arm_labels: vec!["control".to_owned(), "treatment".to_owned()],
        assigned_arm: assigned_arm.clone(),
        policy_history: Some(vec![PolicyEpoch {
            first_unit: 0,
            policy_identity: SemanticDigest::from_bytes([7; 32]),
        }]),
        assignment_probabilities: Some(vec![vec![0.5, 0.5]; 12]),
        exposure: Some(assigned_arm),
        availability: Some(OutcomeAvailability {
            available_at_look: (0..12).map(|unit| Some(u32::from(unit >= 6))).collect(),
            delay: DelayMechanism::Immediate,
        }),
        outcomes: (0..12).map(|unit| vec![f64::from(unit % 5) * 0.5]).collect(),
        interim_analyses: Some(vec![
            InterimAnalysis { units_enrolled: 6, information_fraction: 0.5 },
            InterimAnalysis { units_enrolled: 12, information_fraction: 1.0 },
        ]),
        stopping_rule: Some(StoppingRuleDeclaration {
            kind: StoppingRuleKind::Efficacy,
            spec: StoppingSpec::AlphaSpending {
                spending: SpendingKind::OBrienFlemingType,
                total_alpha: 0.05,
                sidedness: BoundarySidedness::TwoSidedSymmetric,
            },
            ended_by_rule: false,
        }),
        probability_floor: 0.05,
    }
}

/// Thompson allocation with a posterior stopping rule: a rule that spends no alpha.
fn thompson() -> AdaptiveDesignDeclaration {
    let mut declaration = group_sequential();
    declaration.cell = ProcedureCell {
        assignment: AssignmentFamily::ThompsonBetaBernoulli,
        outcome: OutcomeStructure::SingleOutcome,
        monitoring: MonitoringStrategy::FixedInterimLooks,
        stopping: StoppingRuleKind::Efficacy,
    };
    declaration.outcomes = (0..12).map(|unit| vec![f64::from(unit % 2)]).collect();
    declaration.stopping_rule = Some(StoppingRuleDeclaration {
        kind: StoppingRuleKind::Efficacy,
        spec: StoppingSpec::PosteriorProbabilityBest { threshold: 0.95 },
        ended_by_rule: true,
    });
    declaration
}

fn contract(declaration: AdaptiveDesignDeclaration) -> AdaptiveDesignContract {
    AdaptiveDesignContract::new(declaration).expect("complete contract")
}

/// The boundaries an alpha-spending rule spends over the looks are the independent grid
/// recursion's values (2.771807648699362 and 1.979311378353442 at information 1/2 and 1); a
/// posterior rule spends nothing; a paradigm the cell is not supported for is refused before any
/// boundary is stored.
#[test]
fn s2_contract_boundaries_follow_the_declared_rule() {
    use antecedent_io_core::adaptive_monitoring_contract_artifact::{
        AdaptiveMonitoringContractArtifact as Artifact, AdaptiveMonitoringContractError as Error,
        contract_boundaries,
    };
    let spending = contract(group_sequential());
    let Ok(Some(boundaries)) = contract_boundaries(&spending) else {
        panic!("an alpha-spending rule has boundaries")
    };
    assert_eq!(boundaries.critical.len(), 2);
    assert!((boundaries.critical[0] - 2.771_807_648_7).abs() < 5e-5);
    assert!((boundaries.critical[1] - 1.979_311_378_4).abs() < 5e-5);
    // A posterior rule spends no alpha and stores no boundary.
    assert!(matches!(contract_boundaries(&contract(thompson())), Ok(None)));
    // Fixed-sample inference of an adaptive design is refused when sealing.
    assert!(matches!(
        Artifact::seal(&spending, InferenceParadigm::FrequentistFixedSample),
        Err(Error::Refused { code, detail, .. })
            if code == "adaptive_design_ignored"
                && detail == antecedent_core::reason_details::adaptive_inference::FIXED_SAMPLE_ON_ADAPTIVE_DATA
    ));
    // A posterior paradigm is not supported for a group-sequential cell.
    assert!(matches!(
        Artifact::seal(&spending, InferenceParadigm::BayesianPosterior),
        Err(Error::Refused { code, detail, .. })
            if code == "route_not_supported"
                && detail == antecedent_core::reason_details::adaptive_inference::PARADIGM_NOT_SUPPORTED_FOR_CELL
    ));
    // The paradigm the cell supports seals.
    assert!(Artifact::seal(&spending, InferenceParadigm::FrequentistGroupSequential).is_ok());
}

/// A stored boundary that does not replay is refused after the identity is resealed, a retained
/// identity the bytes do not carry is refused, and a container of another kind is not read.
#[test]
fn s2_monitoring_contract_refuses_a_resealed_boundary_and_a_foreign_container() {
    use antecedent_io_core::adaptive_monitoring_contract_artifact::{
        AdaptiveMonitoringContractArtifact as Artifact, AdaptiveMonitoringContractError as Error,
    };
    let source = contract(group_sequential());
    let paradigm = InferenceParadigm::FrequentistGroupSequential;
    let encoded =
        Artifact::to_bytes(&source, paradigm, "adaptive_monitoring_contract_v1").expect("encodes");
    // The control is consumed, and its own identity is the retained one that is accepted.
    let consumed = Artifact::from_bytes(&encoded, None).expect("consumes");
    assert!(Artifact::from_bytes(&encoded, Some(consumed.identity())).is_ok());

    // A first boundary of 2.5 is not what the spending rule gives at information 1/2.
    let mut meta = Artifact::decode_unchecked(&encoded).expect("decodes");
    meta.boundaries.as_mut().expect("boundaries are stored").critical_bits[0] = 2.5_f64.to_bits();
    Artifact::reseal_identity(&mut meta);
    assert_eq!(Artifact::from_meta(&meta, None).unwrap_err(), Error::ReplayMismatch("boundaries"));

    // Another identity retained independently refuses these bytes.
    let wrong = "0".repeat(64);
    assert!(matches!(
        Artifact::from_bytes(&encoded, Some(&wrong)),
        Err(Error::IdentityMismatch { field: "retained_identity" })
    ));

    // A valid payload under another kind is not read as this artifact.
    let foreign = container("foreign_artifact_kind", "adaptive_monitoring_contract_meta", &encoded);
    assert!(matches!(
        Artifact::from_bytes(&foreign, None),
        Err(Error::Malformed(message)) if message == "unsupported container layout"
    ));
}

/// A participant-level procedure section describes Thompson allocation of participants with
/// repeated binary responses; attached to a group-sequential contract it is refused with the rule
/// mismatch detail, and the same contract without the section is consumed.
#[test]
fn s2_participant_procedure_section_on_another_cell_is_refused() {
    use antecedent_io_core::adaptive_monitoring_contract_artifact::{
        AdaptiveMonitoringContractArtifact as Artifact, AdaptiveMonitoringContractError as Error,
        PROCEDURE_KIND, ProcedureWire,
    };
    let source = contract(group_sequential());
    let encoded =
        Artifact::to_bytes(&source, InferenceParadigm::FrequentistGroupSequential, "beta-binomial")
            .expect("encodes");
    let control = Artifact::decode_unchecked(&encoded).expect("decodes");
    assert!(Artifact::from_meta(&control, None).is_ok());

    let mut meta = control;
    meta.participant_procedure = Some(ProcedureWire {
        kind: PROCEDURE_KIND.to_owned(),
        responses: 1,
        correlation_bits: 0.0_f64.to_bits(),
        correlation_prior_bits: None,
        arms: Vec::new(),
        enrolment: vec![6, 6],
        lag_looks: 0,
        min_exploration_bits: 0.05_f64.to_bits(),
        loss_threshold_bits: 0.01_f64.to_bits(),
        futility: None,
        participant_cap: None,
        anytime_alpha_bits: 0.05_f64.to_bits(),
        anytime_tuning_bits: 10.0_f64.to_bits(),
        anytime_sequence: None,
        procedure_identity: "0".repeat(64),
        looks: Vec::new(),
    });
    Artifact::reseal_identity(&mut meta);
    assert!(matches!(
        Artifact::from_meta(&meta, None),
        Err(Error::Refused { detail, .. })
            if detail == antecedent_core::reason_details::adaptive_inference::RULE_MISMATCH
    ));
}

// ---------------------------------------------------------------------------------------------
// Composition verification.
// ---------------------------------------------------------------------------------------------

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

/// `cohort` feeds `model`, `fit` reads both, `claim` reads `fit` and inherits its record.
fn composition_graph() -> CompositionGraph {
    let mut g = CompositionGraph::new();
    let node = |key: &str, kind, id| CompositionNode::new(key, kind, digest(id));
    g.add_node(node("cohort", NodeKind::CohortSource, 1)).expect("node");
    g.add_node(node("model", NodeKind::MeasurementModel, 2).with_structure(digest(3)))
        .expect("node");
    g.add_node(
        node("fit", NodeKind::LedgerResult, 4)
            .with_structure(digest(5))
            .with_coordinate(digest(100))
            .with_calibration(CalibrationDeclaration::Held {
                record: digest(90),
                coordinate: digest(100),
            }),
    )
    .expect("node");
    g.add_node(node("claim", NodeKind::Claim, 6).with_coordinate(digest(100)).with_calibration(
        CalibrationDeclaration::Inherited {
            from: "fit".to_owned(),
            record: digest(90),
            coordinate: digest(100),
        },
    ))
    .expect("node");
    g.add_edge("model", "cohort", DependencyKind::Data).expect("edge");
    g.add_edge("fit", "model", DependencyKind::StructuralDerivation).expect("edge");
    g.add_edge("fit", "cohort", DependencyKind::Data).expect("edge");
    g.add_edge("claim", "fit", DependencyKind::Data).expect("edge");
    g.add_edge("claim", "fit", DependencyKind::Calibration).expect("edge");
    g
}

/// A dependency kind the format does not define is refused after the identity is resealed, a
/// version other than the supported one is refused first, and the unedited metadata is consumed.
#[test]
fn s2_composition_verification_refuses_an_unknown_dependency_kind() {
    use antecedent_io_core::composition_verification_artifact::{
        CompositionVerificationArtifact as Artifact, CompositionVerificationArtifactError as Error,
    };
    let graph = composition_graph();
    let (artifact, meta) =
        Artifact::seal(None, &graph, &BTreeMap::new(), &[], None).expect("a graph seals");
    assert_eq!(meta.feature, "composition_verification_v1");
    assert!(Artifact::from_meta(&meta, Some(artifact.identity())).is_ok());

    let mut edited = meta.clone();
    edited.current.edges[0].kind = "teleport".to_owned();
    Artifact::reseal_identity(&mut edited);
    assert!(matches!(
        Artifact::from_meta(&edited, None),
        Err(Error::UnsupportedSemantics("dependency kind"))
    ));

    let mut newer = meta;
    newer.version = 2;
    Artifact::reseal_identity(&mut newer);
    assert!(matches!(
        Artifact::from_meta(&newer, None),
        Err(Error::UnsupportedVersion { version: 2 })
    ));
}

// ---------------------------------------------------------------------------------------------
// Evidence ledger.
// ---------------------------------------------------------------------------------------------

fn one_study_ledger() -> EvidenceLedger {
    let rows: Vec<ObservationId> =
        (0..4_u32).map(|i| ObservationId::from_key("cohort", &i.to_le_bytes())).collect();
    let mut ledger = EvidenceLedger::new();
    ledger
        .add_source(
            SourceDeclaration::new("study_1", SourceKind::ObservationSet).with_observations(rows),
        )
        .expect("a source is added");
    ledger
}

/// A stored head that the replayed ledger does not reach is refused, as is another version, a
/// retained identity the bytes do not carry, and a container of another kind.
#[test]
fn s2_evidence_ledger_refuses_a_tampered_head_and_a_foreign_container() {
    use antecedent_io_core::evidence_ledger_artifact::{
        EvidenceLedgerArtifact as Artifact, EvidenceLedgerArtifactError as Error,
    };
    let ledger = one_study_ledger();
    let (artifact, meta) = Artifact::seal(&ledger, &[]).expect("a ledger seals");
    assert_eq!(meta.feature, "evidence_ledger_v1");
    assert!(Artifact::from_meta(&meta, Some(artifact.identity())).is_ok());

    let mut head = meta.clone();
    head.head = "0".repeat(64);
    assert!(matches!(
        Artifact::from_meta(&head, None),
        Err(Error::ReplayMismatch("head identity"))
    ));

    let mut newer = meta;
    newer.version = 2;
    Artifact::reseal_identity(&mut newer);
    assert!(matches!(
        Artifact::from_meta(&newer, None),
        Err(Error::UnsupportedVersion { version: 2 })
    ));

    let bytes = Artifact::to_bytes(&ledger, &[], "evidence-ledger-1").expect("exports");
    assert!(Artifact::from_bytes(&bytes, None).is_ok());
    assert!(matches!(
        Artifact::from_bytes(&bytes, Some(&"0".repeat(64))),
        Err(Error::IdentityMismatch { field: "retained_identity" })
    ));
    let foreign = container("foreign_artifact_kind", "evidence_ledger_meta", &bytes);
    assert!(matches!(
        Artifact::from_bytes(&foreign, None),
        Err(Error::Malformed(message)) if message == "unsupported container layout"
    ));
}

// ---------------------------------------------------------------------------------------------
// External response claim.
// ---------------------------------------------------------------------------------------------

/// An artifact over the size bound is refused as oversized, a container of the claim kind whose
/// metadata is not a claim is refused as swapped evidence, and bytes that are no container have
/// no node kind; a container of the claim kind is recognised as one.
#[test]
fn s2_external_claim_artifact_refuses_oversized_and_unreadable_bytes() {
    use antecedent_design::composition_bundle::{BundleStage, NodeKind};
    use antecedent_design::composition_verifiers::{describe_artifact, detect_node_kind};
    use antecedent_io_core::external_claim_artifact::MAX_EXTERNAL_CLAIM_ARTIFACT_BYTES;

    let payload = antecedent_io::to_cbor(&7_u32).expect("an integer encodes");
    let claim_shaped = container("external_response_claim_v1", "external_claim_meta", &payload);
    assert!(matches!(detect_node_kind(&claim_shaped), Some(NodeKind::ExternalClaim)));
    assert!(detect_node_kind(b"not an artifact").is_none());

    // An integer is not claim metadata.
    let failure = describe_artifact(NodeKind::ExternalClaim, &claim_shaped)
        .err()
        .expect("metadata that is not a claim is refused");
    assert_eq!(failure.stage, BundleStage::SwappedEvidence);

    // One byte over the bound is refused before it is read.
    let oversized = vec![0_u8; MAX_EXTERNAL_CLAIM_ARTIFACT_BYTES + 1];
    let failure = describe_artifact(NodeKind::ExternalClaim, &oversized)
        .err()
        .expect("an oversized artifact is refused");
    assert_eq!(failure.stage, BundleStage::Oversized);
}

// ---------------------------------------------------------------------------------------------
// Interface contract.
// ---------------------------------------------------------------------------------------------

fn quantity(units: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "schema:systolic".into(),
        variable_name: "systolic".into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: "adults".into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn interface_contract() -> InterfaceContract {
    InterfaceContract {
        component: "estimator".into(),
        consumes: vec![
            ConsumedPort::new(
                "data",
                quantity("mmHg"),
                "estimand:ate",
                SupportDomain::interval(0.0, 300.0),
                [ContractOperation::Mean],
            )
            .with_dependence(DependenceRequirement::DeclaredEvidence),
        ],
        produces: vec![
            ProducedPort::new(
                "effect",
                quantity("mmHg"),
                "estimand:ate",
                SupportDomain::Real,
                [ContractOperation::Mean, ContractOperation::Interval],
            )
            .with_uncertainty(DistributionMeaning::EstimatorSampling)
            .with_calibration(CalibrationStatus::Measured { record_id: "cal-0001".into() }),
            ProducedPort::new(
                "arm",
                quantity("mmHg"),
                "estimand:arm_mean",
                SupportDomain::Categorical { levels: vec!["a".into(), "b".into()] },
                [ContractOperation::Point],
            )
            .with_calibration(CalibrationStatus::PointOnly),
        ],
    }
}

/// A declaration edited without resealing, another version, a retained identity the bytes do not
/// carry and a container of another kind are each refused; the sealed bytes are consumed.
#[test]
fn s2_interface_contract_refuses_edits_versions_and_foreign_containers() {
    use antecedent_io_core::interface_contract_artifact::{
        InterfaceContractArtifact as Artifact, InterfaceContractArtifactError as Error,
    };
    let declared = interface_contract();
    let bytes = Artifact::to_bytes(&declared, "contract-0001").expect("seals");
    assert_eq!(
        antecedent_io_core::container_kind(&bytes).as_deref(),
        Some("interface_contract_v1")
    );
    let consumed = Artifact::from_bytes(&bytes, None).expect("consumes");
    assert_eq!(consumed.contract_identity(), declared.canonical_identity().to_hex());

    // Another unit on a produced port, stored without recomputing the contract identity.
    let mut edited = Artifact::seal(&declared).expect("seals").1;
    edited.contract.produces[1].quantity.units = "lb".into();
    let edited_bytes = Artifact::meta_to_bytes(&edited, "contract-0001").expect("encodes");
    assert_eq!(
        Artifact::from_bytes(&edited_bytes, None).unwrap_err(),
        Error::IdentityMismatch { field: "contract_identity" }
    );

    let mut newer = Artifact::seal(&declared).expect("seals").1;
    newer.version = 2;
    let newer_bytes = Artifact::meta_to_bytes(&newer, "contract-0001").expect("encodes");
    assert_eq!(
        Artifact::from_bytes(&newer_bytes, None).unwrap_err(),
        Error::UnsupportedVersion { version: 2 }
    );

    assert_eq!(
        Artifact::from_bytes(&bytes, Some(&"0".repeat(64))).unwrap_err(),
        Error::IdentityMismatch { field: "retained_identity" }
    );

    let foreign = container("foreign_artifact_kind", "interface_contract_meta", &bytes);
    assert!(matches!(
        Artifact::from_bytes(&foreign, None),
        Err(Error::Malformed(message)) if message == "unsupported container layout"
    ));
}

// ---------------------------------------------------------------------------------------------
// Inverse functional query.
// ---------------------------------------------------------------------------------------------

/// A container of another kind is refused with the kind mismatch detail naming both kinds, a
/// container of this kind with another layout is refused as an unsupported layout, and bytes that
/// are no artifact are refused without a recognised kind.
#[test]
fn s2_inverse_query_refuses_a_foreign_kind_and_a_foreign_layout() {
    use antecedent_design::inverse_query_artifact::{
        InverseQueryArtifact, decode_parts, recognised_artifact_kind,
    };
    let payload = antecedent_io::to_cbor(&7_u32).expect("an integer encodes");

    let foreign = container("decision_reliability_v1", "inverse_query.meta", &payload);
    assert_eq!(recognised_artifact_kind(&foreign).as_deref(), Some("decision_reliability_v1"));
    let expected = format!(
        "{}: expected inverse_functional_query_v1, supplied decision_reliability_v1",
        antecedent_core::reason_details::functional_inverse_query::ARTIFACT_KIND_MISMATCH
    );
    match InverseQueryArtifact::from_bytes(&foreign, None).err() {
        Some(IoError::Refused { code, message }) => {
            assert_eq!(code, antecedent_core::reason_code!("invalid_argument"));
            assert_eq!(message, expected);
        }
        other => panic!("a foreign kind is refused with the kind mismatch: {other:?}"),
    }

    // Of this kind, but one section where three are laid out.
    let own = container("inverse_functional_query_v1", "inverse_query.meta", &payload);
    assert_eq!(recognised_artifact_kind(&own).as_deref(), Some("inverse_functional_query_v1"));
    assert!(matches!(
        decode_parts(&own).err(),
        Some(IoError::Convert(message)) if message == "unsupported inverse query artifact layout"
    ));

    // Bytes that are no artifact have no recognised kind and do not decode.
    assert!(recognised_artifact_kind(b"garbage").is_none());
    assert!(decode_parts(b"garbage").is_err());
}

// ---------------------------------------------------------------------------------------------
// Temporal new-period refresh.
// ---------------------------------------------------------------------------------------------

/// Another format version is refused as unsupported before the payload is interpreted; the
/// supported version passes that gate and fails later, on the payload; empty bytes do not decode.
#[test]
fn s2_temporal_refresh_artifact_refuses_another_version() {
    use antecedent_io::temporal_refresh_artifact::{
        TEMPORAL_REFRESH_ARTIFACT_VERSION, TemporalRefreshArtifactWire,
    };
    assert!(matches!(
        TemporalRefreshArtifactWire::decode(&version_only(2)).err(),
        Some(IoError::UnsupportedVersion { version: 2 })
    ));
    // The control carries the supported version: the version gate admits it, so the refusal that
    // follows (a payload with no fields) is not an unsupported version.
    let admitted =
        TemporalRefreshArtifactWire::decode(&version_only(TEMPORAL_REFRESH_ARTIFACT_VERSION));
    assert!(
        matches!(
            admitted.err(),
            Some(IoError::Cbor(failure)) if failure.message().contains("missing field `required_features`")
        ),
        "the supported version is refused on its payload"
    );
    assert!(matches!(
        TemporalRefreshArtifactWire::decode(&[]).err(),
        Some(IoError::Cbor(failure)) if failure.message().contains("UnexpectedEof")
    ));
}

// ---------------------------------------------------------------------------------------------
// Transport grid.
// ---------------------------------------------------------------------------------------------

/// Bytes that are not a transport container are refused with the container refusal, and a run
/// whose token is already cancelled is refused with the budget and cancellation refusal before
/// any byte is read.
#[test]
fn s2_transport_grid_refuses_unreadable_bytes_and_a_cancelled_run() {
    use antecedent::PreparedStudy;
    use antecedent::analysis::TransportGridState;
    use antecedent_expr::ExactEvaluationLimits;

    let kind = "transport_grid";
    let limits = ExactEvaluationLimits::default();
    let ctx = ExecutionContext::for_tests(0);
    // Fewer bytes than a container header, and a header-sized run that is not the container magic.
    for bytes in [b"short".to_vec(), vec![0_u8; 64]] {
        assert!(
            matches!(
                PreparedStudy::<TransportGridState>::consume(&bytes, limits, &ctx).err(),
                Some(IoError::Convert(message)) if message == "invalid transport container/cancellation"
            ),
            "{kind}: {} bytes are not a container",
            bytes.len()
        );
    }
    // A token that is already cancelled stops the run before the bytes are inspected.
    let cancelled = ExecutionContext::for_tests(0);
    cancelled.cancellation.cancel();
    assert!(
        matches!(
            PreparedStudy::<TransportGridState>::consume(b"short", limits, &cancelled).err(),
            Some(IoError::Convert(message)) if message == "transport grid budget/cancellation"
        ),
        "{kind}: a cancelled run is refused"
    );
}

// ---------------------------------------------------------------------------------------------
// Sampled counterfactual transport interval.
// ---------------------------------------------------------------------------------------------

/// Another artifact version is refused at the version slot with the invalid artifact detail
/// before any replay; the supported version passes that gate and is refused on its payload.
#[test]
fn s2_sampled_transport_interval_refuses_another_artifact_version() {
    use antecedent_io::sampled_counterfactual_transport_artifact::{
        SAMPLED_COUNTERFACTUAL_TRANSPORT_ARTIFACT_VERSION,
        SampledCounterfactualTransportArtifactError as Error,
        SampledCounterfactualTransportArtifactWire as Wire,
        SampledCounterfactualTransportConsumeLimits as Limits,
        SampledCounterfactualTransportExpectedIdentity as Expected,
    };
    let ctx = ExecutionContext::for_tests(0);
    let detail =
        antecedent_core::reason_details::counterfactual_transport_sampled::INVALID_ARTIFACT;
    match Wire::measure(&version_only(2), &Expected::default(), Limits::default(), &ctx).err() {
        Some(IoError::Refused { code, message }) => {
            assert_eq!(code, antecedent_core::reason_code!("invalid_argument"));
            assert_eq!(message, format!("{detail}: version: unsupported artifact version 2"));
        }
        other => panic!("another version is refused at the version slot: {other:?}"),
    }
    // The control carries the supported version, so it is not refused as another version.
    let admitted = version_only(SAMPLED_COUNTERFACTUAL_TRANSPORT_ARTIFACT_VERSION);
    assert!(matches!(Wire::decode(&admitted).err(), Some(Error::Decode(_))));
    match Wire::measure(&admitted, &Expected::default(), Limits::default(), &ctx).err() {
        Some(IoError::Refused { message, .. }) => {
            assert!(message.starts_with(&format!("{detail}: artifact:")), "{message}");
        }
        other => panic!("a payload with no fields is refused: {other:?}"),
    }
}

// ---------------------------------------------------------------------------------------------
// Shared scenario covariance.
// ---------------------------------------------------------------------------------------------

/// A one-column table of the given codes whose single scenario scores the rows with code 1.
fn scenario_spec(codes: &[i64], unit_ids: Vec<String>) -> CovarianceSpec {
    CovarianceSpec {
        table: RowTableWire {
            columns: vec!["x".to_owned()],
            unit_ids,
            rows: codes.iter().map(|code| vec![*code]).collect(),
        },
        scenarios: vec![CovarianceScenarioWire {
            id: "share".to_owned(),
            snapshot: "snapshot-1".to_owned(),
            dependence: "shared_rows".to_owned(),
            unit_ids: None,
            functional: FunctionalWire::LinearScore {
                terms: vec![ScoreTermWire { coefficient: 1.0, pattern: vec![("x".to_owned(), 1)] }],
            },
        }],
        method: CovarianceMethodWire::ExactEnumeration {
            max_compositions: 1_000,
            max_failure_mass: 0.0,
        },
    }
}

fn ids(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| (*name).to_owned()).collect()
}

/// A table with no rows is refused as an invalid row table, a scenario that declares a unit list
/// of another length than the table is refused as an unknown dependence, and a table over the
/// consumer's row bound is refused as a resource limit. The control, three rows with codes 0, 1,
/// 1, scores 2/3 of the rows, which is the mean of the share over the multinomial resampling of
/// the rows (each row is drawn once in expectation).
#[test]
fn s2_scenario_covariance_refuses_an_empty_table_and_ragged_unit_lists() {
    let ctx = ExecutionContext::for_tests(0);

    let control = scenario_spec(&[0, 1, 1], ids(&["a", "b", "c"]));
    let Ok(result) = control.compute(&ctx) else { panic!("a three-row table is computed") };
    assert_eq!(result.means.len(), 1);
    assert!((result.means[0] - 2.0 / 3.0).abs() < 1e-9, "{}", result.means[0]);
    assert!(result.covariance[0].is_finite() && result.covariance[0] > 0.0);

    match scenario_spec(&[], Vec::new()).compute(&ctx).err() {
        Some(IoError::Refused { code, message }) => {
            assert_eq!(code, antecedent_core::reason_code!("invalid_argument"));
            assert!(
                message.contains(
                    antecedent_core::reason_details::scenario_covariance::INVALID_ROW_TABLE
                ),
                "{message}"
            );
        }
        other => panic!("an empty table is refused: {other:?}"),
    }

    let mut ragged = scenario_spec(&[0, 1, 1], ids(&["a", "b", "c"]));
    ragged.scenarios[0].unit_ids = Some(ids(&["a", "b"]));
    match ragged.compute(&ctx).err() {
        Some(IoError::Refused { code, message }) => {
            assert_eq!(code, antecedent_core::reason_code!("route_not_supported"));
            assert!(message.starts_with("scenario_covariance.unknown_dependence:"), "{message}");
        }
        other => panic!("a ragged unit list is refused: {other:?}"),
    }

    let bound = ScenarioCovarianceConsumeLimits { max_rows: 2, ..Default::default() };
    match control.compute_within(&ctx, &bound).err() {
        Some(IoError::Refused { code, message }) => {
            assert_eq!(code, antecedent_core::reason_code!("execution_resource_limit"));
            assert!(message.starts_with("scenario_covariance.table_too_large:"), "{message}");
        }
        other => panic!("a table over the row bound is refused: {other:?}"),
    }
}

// ---------------------------------------------------------------------------------------------
// Trade-off decision across a preference set.
// ---------------------------------------------------------------------------------------------

fn outcome_quantity(name: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: "u".into(),
        population_id: "target".into(),
        regime_id: format!("do({name}=1)"),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

/// An exact finite law over `soon_next` and `late_later`; row `i` is draw `i`.
fn two_action_law() -> antecedent_io_core::distribution_artifact::DistributionArtifact {
    use antecedent_io_core::distribution_artifact::{
        DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
        DistributionProvenance, DistributionTrust, DrawAlignment,
    };
    use antecedent_io_core::quantity_wire::DistributionMeaningWire;
    let columns = vec![outcome_quantity("soon_next"), outcome_quantity("late_later")];
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "enumerated".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration-1".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .expect("an identity");
    let draws = vec![8.0, 12.0, 12.0, 16.0];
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
        draws,
    )
    .expect("a law")
}

/// Value `x0 + d x1 + d^2 x2` over a discount factor `d` in `[0.5, 1]`: not affine, so the
/// certified route answers.
fn discounting_contract() -> antecedent_design::preference_contract::PreferenceContract {
    use antecedent_design::decision_contract::{ActionKind, DecisionCriterion, StructuralPolicy};
    use antecedent_design::preference_contract::{
        ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
    };
    use antecedent_design::preference_model::{
        Attribute, PreferenceExpr as P, PreferenceParameter, PreferenceSet, ValueModel,
    };
    let value = P::sum(
        P::sum(P::Attribute(0), P::product(P::Parameter(0), P::Attribute(1))),
        P::product(P::product(P::Parameter(0), P::Parameter(0)), P::Attribute(2)),
    );
    let model = ValueModel {
        attributes: (0..3).map(|k| Attribute { id: format!("x{k}"), units: "u".into() }).collect(),
        preferences: PreferenceSet::new(
            vec![PreferenceParameter {
                id: "d".into(),
                units: "u/u".into(),
                lower: 0.5,
                upper: 1.0,
                assumption_id: "d-judgment".into(),
            }],
            vec![],
        ),
        value,
        utility_units: "u".into(),
    };
    let fixed = |value| ActionInput::Fixed { value, units: "u".into() };
    let action = |id: &str, inputs| PreferenceAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs,
    };
    PreferenceContract {
        model,
        actions: vec![
            action(
                "soon",
                vec![fixed(0.0), ActionInput::Quantity(outcome_quantity("soon_next")), fixed(0.0)],
            ),
            action(
                "late",
                vec![fixed(0.0), fixed(0.0), ActionInput::Quantity(outcome_quantity("late_later"))],
            ),
        ],
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
        preference_policy: PreferencePolicy::RequireInvariantBestAction,
    }
}

/// A run whose token is already cancelled is the registered cancellation refusal, never a
/// verdict; the same contract and draws under a live token are decided.
#[test]
fn s2_tradeoff_decision_artifact_refuses_a_cancelled_context() {
    use antecedent_design::preference_artifact::{
        PreferenceArtifactError, PreferenceDecisionArtifact,
    };
    use antecedent_design::preference_evaluation::PreferenceEvaluationOptions;
    let source = two_action_law();
    let options = PreferenceEvaluationOptions::default();

    let live = ExecutionContext::for_tests(0);
    let decided = PreferenceDecisionArtifact::evaluate_with_context(
        discounting_contract(),
        &source,
        None,
        options,
        &live,
    );
    assert!(decided.is_ok(), "a live token decides");

    let cancelled = ExecutionContext::for_tests(0);
    cancelled.cancellation.cancel();
    let refused = PreferenceDecisionArtifact::evaluate_with_context(
        discounting_contract(),
        &source,
        None,
        options,
        &cancelled,
    )
    .err()
    .expect("a cancelled token is refused");
    assert!(matches!(refused, PreferenceArtifactError::Evaluation(_)), "{refused:?}");
    assert_eq!(refused.to_refusal().code, "cancelled_no_claim");
}
