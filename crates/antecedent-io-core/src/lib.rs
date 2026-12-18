//! Versioned artifact container, wire types and digests for Antecedent, below
//! the estimators.
//!
//! This crate holds everything that needs no estimator: the container and its
//! reader, the CBOR and Arrow section codecs, the graph, query, response and
//! identification wires, the canonical digests, the shared sectioned-artifact
//! codec, and the artifacts that replay without an estimator. The estimator
//! bound artifacts live in `antecedent-io`, which re-exports this crate at its
//! own root so every path stays valid.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![deny(unsafe_code)]
#![deny(missing_docs)]

pub mod adaptive_monitoring_contract_artifact;
pub mod analysis_result_artifact;
pub mod analysis_wire;
pub mod artifact_admission;
pub mod artifact_codec;
mod artifact_kinds;
pub mod bayesian_prior_recalc_artifact;
pub mod bound_identity;
pub mod bridge_artifact;
pub mod bridge_distribution;
pub mod bridge_image_artifact;
pub mod bridge_interval_decision;
pub mod bridge_joint_outcomes;
pub mod bridge_posterior_interval;
pub mod bridge_trial_interval;
pub mod byte_cursor;
pub mod calibration;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod calibration_test_support;
pub mod callback_result_artifact;
pub mod canonical_json;
pub mod capacity_account;
pub mod catalog_role;
pub mod causal_artifact;
mod claim_identity;
pub mod cohort_decision;
pub mod compact_export;
pub mod compiled_study;
pub mod composition_verification_artifact;
pub mod container;
mod contract_reason;
pub mod contract_section;
pub mod contract_wire;
pub mod contrast_wire;
pub mod convert;
pub mod counterfactual_id_artifact;
pub mod counterfactual_transport_wire;
pub mod coverage_records_data;
pub mod cross_world_artifact;
pub mod cross_world_execution_artifact;
pub mod dependency_key;
pub mod discovery_wire;
pub mod distribution_artifact;
pub mod distribution_replay;
pub mod error;
pub mod evidence_ledger_artifact;
pub mod exact_law_wire;
pub mod expr_wire;
pub mod external_binding_wire;
pub mod external_callback_artifact;
pub mod external_claim_artifact;
pub mod external_column_claim_artifact;
pub mod external_estimate;
pub mod feature_version;
pub mod frozen_scores_artifact;
pub mod graph_dot;
pub mod graph_gml;
pub mod graph_json;
pub mod graph_mixed;
pub mod graph_networkx;
pub mod graphless_support;
pub mod identity;
#[cfg(test)]
mod identity_site_laws;
pub mod interface_contract_artifact;
pub mod joint_law_propagation_artifact;
pub mod measurement_model_wire;
pub mod mechanism_composition_artifact;
pub mod mechanism_revision_artifact;
pub mod mechanism_wire;
pub mod method_provenance;
pub mod migrate;
/// `Mmap::map` lives here. [`crate::reader::MappedArtifactReader`] has the
/// mapped constructors (`open_path_mapped`, `from_mmap`) under the same
/// file-immutability contract.
///
// SPDX-License-Identifier: MIT OR Apache-2.0
#[allow(
    unsafe_code,
    reason = "memory-mapped reader; the caller guarantees the file is not mutated while mapped"
)]
pub mod mmap_file;
pub mod model_operation_wire;
pub mod nowcast_artifact;
pub mod observation_query_artifact;
pub mod pag_identification;
mod panel_calibration_design;
pub mod patient_surrogate;
pub mod plan_wire;
pub mod policy_program_artifact;
pub mod posterior;
pub mod prior_bank;
pub mod propagation_chain_record;
pub mod provenance_wire;
pub mod provider_envelope;
pub mod provider_replay;
pub mod provider_verification_artifact;
pub mod quantity_wire;
pub mod query_wire;
pub mod randomized_ipow_wire;
pub mod reader;
pub mod recalc_receipt_artifact;
pub mod replay_tolerance;
pub mod response_wire;
pub mod retained_artifact;
pub mod rollout_query_wire;
pub mod scientific_refusal_artifact;
pub mod scientific_target_wire;
pub mod score_wire;
pub mod selective_discovery_artifact;
pub mod sensitivity_artifact;
pub mod source_witness;
pub mod staleness_artifact;
pub mod structure_query_wire;
pub mod study_node;
pub mod temporal_design_query_wire;
pub mod temporal_recalc_artifact;
pub mod trace;
pub mod transport_catalog_wire;
pub mod transport_certificate;
pub mod transport_point_wire;
pub mod transport_proof;
pub mod transport_query_wire;
pub mod wire;
pub use analysis_result_artifact::{
    ASSOCIATION_ANALYSES, ASSOCIATION_ANALYTIC_UNCERTAINTY, ASSOCIATION_NO_UNCERTAINTY,
    ASSOCIATION_POSTERIOR_UNCERTAINTY, ASSOCIATION_RESAMPLING_UNCERTAINTY,
    AssociationConjugateWire, AssociationPosteriorWire, AssociationPredictionWire,
    AssociationResamplingWire, AssociationTermWire, AssociationWire,
};
pub use analysis_result_artifact::{
    AnalysisResultHeader, AnalysisResultWire, CounterfactualContrastsWire, DistributionAtomWire,
    HistoryMatchWire, IV_BOUNDS_BAYESIAN_METHOD, IV_BOUNDS_FREQUENTIST_METHOD,
    IV_BOUNDS_POINT_UNCERTAINTY, IdentifiedSetIntervalMethodWire, IdentifiedSetIntervalWire,
    InterferenceInferenceWire, InterferencePointwiseIntervalWire, InterventionalDistributionWire,
    IvBoundsIntervalWire, IvBoundsPosteriorWire, IvBoundsWire, LocalPolynomialRatioWire,
    LongitudinalRegimeWire, MediationPosteriorSummaryWire, OutcomeContrastWire,
    POSTERIOR_ROW_UNCERTAINTY, PanelDidWire, PolicyValueWire, PosteriorRowWire,
    RandomizedEffectWire, SequentialContrastWire, StructuralResponseAtomWire,
    StructuralResponseMixtureWire, StructuralWeightBasisWire, SurvivalDifferenceBandWire,
    SurvivalWire, SyntheticControlWire, SyntheticDidWire, TemporalIdentificationWire,
    TemporalMediationGridWire, TemporalMediationSliceWire, TemporalMediationUncertaintyWire,
    UnitEffectIntervalsWire, UnitEffectsWire, UpliftBinWire, decode_analysis_result_artifact,
    decode_analysis_result_artifact_expecting, decode_source_witness_section,
    encode_analysis_result_artifact, encode_analysis_result_artifact_with_contract,
    encode_analysis_result_artifact_with_contract_and_source,
    encode_analysis_result_artifact_with_provenance, encode_analysis_result_artifact_with_unit,
    identified_set_interval_from_wire, identified_set_interval_to_wire, posterior_row_calibration,
};
pub use analysis_wire::{
    DiagnosticWire, HedgeCertificateWire, IdentificationResultWire, IdentifiedEstimandWire,
    JointCovarianceWire, RdDesignWire, RefutationReportWire, diagnostic_from_wire,
    diagnostic_to_wire, identification_from_wire, identification_to_wire,
    identification_to_wire_with_registry,
};
pub use artifact_codec::{
    ArtifactCheckError, ArtifactContainer, CONTENT_BYTES, CONTENT_CBOR, CodecError, ConsumeLimits,
    OutSection, ReplayBreach, container_kind, context_replay_bound, context_replay_breach,
    decode_container, decode_with_version, digest_hex, encode_container, peek_version,
    require_digest, search_bounds, stored_law_bounds,
};
pub use causal_artifact::{
    CausalPayloadHeader, CausalPayloadKind, CausalPayloadWire, StaticResultWire,
    decode_causal_payload_artifact, decode_causal_payload_artifact_expecting,
    encode_causal_payload_artifact,
};
pub use claim_identity::{ClaimIdentityWire, claim_digest};
pub use container::{
    AUTO_COMPRESS_MAX_RATIO, AUTO_COMPRESS_MIN_BYTES, ArtifactManifest, COMPRESSION_ZSTD,
    CONTAINER_VERSION, CompressPolicy, ContainerLimits, EncodedArtifact, MAGIC, SectionBytes,
    pack_section, pack_section_shared, section_descriptor, section_descriptor_with_policy,
};
pub use contract_section::TargetWeightsSectionWire;
#[allow(deprecated, reason = "re-exported for 3.0 callers until 4.0")]
pub use contract_section::accept_claim;
pub use contract_section::{
    AnalysisResultConsumption, AnalysisResultContractWire, AnalysisResultLoad, AssumptionSlotWire,
    AttestedEvidenceWire, BOOTSTRAP_LIMITED_DIAGNOSTIC, CHECKED_DR_LOWERING_FORMAT,
    CHECKED_DR_PROCEDURE, CONTRACT_SECTION, CONTRACT_SECTION_FORMAT, CalibrationSlotWire,
    CalibrationStatus, CheckedAipwLoweringWire, CheckedAipwRowsWire, CheckedDrLoweringWire,
    CheckedIvLoweringWire, CheckedLearnerWire, ClaimDomainsWire, ClaimHostProjection,
    ClaimSectionWire, ContractIdentitiesWire, ContractReason, IdentificationSlotWire,
    MCMC_LIMITED_DIAGNOSTIC, OVERLAP_LIMITED_DIAGNOSTIC, ObligationSectionWire,
    ReasoningSectionWire, ReplayOptions, ReplayReport, RetainedClaimIdentity, SlotSectionWire,
    SupportSlotWire, UncertaintyComponentWire, UncertaintySlotWire, accept_claim_expecting,
    bind_retained_claim, checked_aipw_rows_digest, claim_domain_statuses,
    claim_domain_statuses_of_section, claim_domains, claim_domains_of_section, claim_kind,
    claim_kind_name, claim_kind_name_of_section, claim_kind_of_section, contract_seal,
    decode_analysis_result_contract, identification_not_claimed, load_analysis_result,
    load_analysis_result_expecting, project_claim_host, project_lossy_scalar,
    replay_analysis_result, replay_analysis_result_expecting, replay_analysis_result_with_source,
    replay_analysis_result_with_source_expecting, replay_analysis_result_within,
    replay_analysis_result_within_expecting, result_digest, support_empirical,
    validate_contract_section, validate_mixture_masses, verify_checked_dr_replay,
    verify_contract_against_body, verify_contract_against_body_with_source,
    verify_contract_against_body_within, weight_basis_name,
};
pub use contract_section::{DrReplayRefusal, SourceReplayBounds};
pub use contrast_wire::{ContrastBundleWire, RecordedContrastWire};
pub use convert::{
    admg_from_wire, admg_to_wire, cpdag_from_wire, cpdag_to_wire, dag_from_wire, dag_to_wire,
    from_cbor, pag_from_wire, pag_to_wire, schema_from_wire, schema_to_wire, schema_wire_from_v01,
    to_cbor,
};
pub use discovery_wire::{
    DiscoveryHeaderWire, EdgeEvidenceWire, LaggedLinkWire, TemporalGraphWire, TemporalNodeKeyWire,
    temporal_dag_from_wire, temporal_dag_to_wire,
};
pub use error::{CborFailure, CborFault, IoError, IoFailure};
pub use expr_wire::{
    ExprArenaWire, ExprNodeWire, FunctionalProgramWire, expr_arena_from_wire,
    expr_arena_from_wire_with_limits, expr_arena_to_wire, functional_program_from_wire,
    functional_program_to_wire,
};
pub use external_estimate::{
    ExternalEstimateAttach, attested_external_estimate, decode_external_estimate_claim,
    decode_external_estimate_claim_expecting, encode_external_estimate_claim, parse_digest_hex,
};
pub use graph_dot::{dag_from_dot, dag_to_dot, dag_wire_from_dot, dag_wire_to_dot};
pub use graph_gml::{dag_from_gml, dag_to_gml, dag_wire_from_gml, dag_wire_to_gml};
pub use graph_json::{DagJson, dag_from_json, dag_json_from_str, dag_to_json};
pub use graph_mixed::{
    AdmgJson, CpdagJson, PagJson, admg_from_dot, admg_from_gml, admg_from_json,
    admg_from_networkx_node_link, admg_to_dot, admg_to_gml, admg_to_json,
    admg_to_networkx_node_link, cpdag_from_dot, cpdag_from_gml, cpdag_from_json,
    cpdag_from_networkx_node_link, cpdag_to_dot, cpdag_to_gml, cpdag_to_json,
    cpdag_to_networkx_node_link, pag_from_dot, pag_from_gml, pag_from_json,
    pag_from_networkx_node_link, pag_to_dot, pag_to_gml, pag_to_json, pag_to_networkx_node_link,
};
pub use graph_networkx::{
    NetworkXAdjacency, NetworkXNodeLink, dag_from_networkx_adjacency, dag_from_networkx_node_link,
    dag_to_networkx_adjacency, dag_to_networkx_node_link,
};
pub use identity::{
    AdaptiveBudgetWire, AdjustedFitReuseIdentityWire, BayesianBindingWire, CROSS_PRODUCT_INTERCEPT,
    CheckedFrontDoorLoweringWire, CheckedFunctionalResponseGridWire,
    CheckedFunctionalResponseMemberWire, CheckedLinearAdjustmentLoweringWire,
    CheckedNestedCounterfactualWire, ClassPriorIdentityWire, CrossProductMomentsWire,
    DataPartitionIdentityWire, DataSnapshotIdentityWire, DistributionFactorDomainWire,
    DistributionFactorKeyWire, DistributionFactorLawsWire, DistributionFactorRowWire,
    DistributionFactorTableWire, EstimatorConfigWire, EstimatorSpecWire, ExecutionIdentityWire,
    ExternalComposeIdentityWire, ExternalPriorSourceIdentityWire, GRAPH_POSTERIOR_MIXING_RULE,
    GlmOptionsWire, GraphIdentityWire, GraphPosteriorAtomProgramWire, GraphPosteriorProgramsWire,
    IdentificationEnvelopeWire, IdentificationIdentityWire, IdentificationProductWire,
    ImputationSpecWire, InferenceBindingWire, InferentialCommitmentsWire, InterferenceSnapshotWire,
    KernelPolicyWire, LabeledMarkedGraphIdentityWire, LabeledStaticGraphIdentityWire,
    LinearFitMomentsWire, MissingPolicyWire, NestedCounterfactualFitWire, ObservationIdentityWire,
    ObservationOptionsWire, OverlapPolicyWire, ParticipantBindingWire, PayloadDigestWire,
    PosteriorAtomGraphWire, PosteriorAtomIdentityWire, PreparationLineageWire,
    PriorMappingIdentityWire, PriorSetIdentityWire, PriorSpecIdentityWire, ProgramIdentityWire,
    ROW_WEIGHTS_PAYLOAD, RdConfigWire, ResponseOptionsWire, ScoreReuseIdentityWire, ScoreTableKey,
    SplitIdentityWire, TargetIdentityWire, TargetWeightsIdentityWire, TemporalAttributionRowsWire,
    TemporalClassIdentityWire, TransportIdentityWire, adjusted_fit_reuse_digest, admg_identity,
    canonical_dag_wire, canonical_temporal_dag_wire, cpdag_identity, dag_identity,
    data_snapshot_digest, digest_canonical, digest_wire, executed_functional_labels,
    execution_digest, execution_identity_from_context, external_compose_identity,
    graph_posterior_atom_identities, identification_digest, identification_product_digest,
    identification_product_digest_wire, identification_product_wire, inference_binding_digest,
    longitudinal_history_digest, longitudinal_observation_digest, observation_identity_wire,
    pag_identity, payload_digest, prior_set_identity, program_digest, score_reuse_digest,
    target_weights_digest, temporal_admg_identity, temporal_cpdag_identity, temporal_dag_identity,
    temporal_observation_binding_matches, temporal_pag_identity,
    temporal_sequential_binding_matches, temporal_survival_binding_matches, transport_identity,
};
pub use joint_law_propagation_artifact::{
    BoundsWire, ConsumedJointLawPropagation, EnvelopeQuantityWire, EnvelopeQueryWire,
    JOINT_LAW_PROPAGATION_ARTIFACT_FEATURE, JOINT_LAW_PROPAGATION_ARTIFACT_VERSION,
    JOINT_LAW_PROPAGATION_LEGACY_ARTIFACT_VERSION, JOINT_LAW_PROPAGATION_MAX_INPUTS,
    JointLawPropagationArtifactError, JointLawPropagationArtifactWire, MarginalWire,
    PropagationInputWire, PropagationRequestWire, PropagationResultWire, PropagationRuleWire,
    VerdictWire, float_bits, joint_law_propagation_identity,
};
pub use mechanism_composition_artifact::{
    CompositionQueryWire, CompositionResultWire, ConsumedMechanismComposition,
    MECHANISM_COMPOSITION_ARTIFACT_FEATURE, MECHANISM_COMPOSITION_ARTIFACT_VERSION,
    MechanismCompositionArtifactError, MechanismCompositionArtifactWire,
    MechanismCompositionPremisesWire, MechanismNumbers, evaluate_composition_query, lower_plan,
    mechanism_composition_identity, refusals_for_findings,
};
pub use mechanism_revision_artifact::{
    ConsumedMechanismRevision, ConsumedRevisionPayload, EvidenceMembershipWire,
    MECHANISM_REVISION_ARTIFACT_FEATURE, MECHANISM_REVISION_ARTIFACT_VERSION,
    MechanismRevisionArtifactError, MechanismRevisionArtifactWire, MechanismVersionWire,
    PoolingPremisesWire, PoolingResultWire, PoolingUnitWire, RevisionPayloadWire,
    StackedCandidateInput, StackedCandidateWire, StackedPremisesWire, StackedQueryWire,
    StackedResultWire, mechanism_revision_identity, mechanism_revision_identity_with_history,
};
pub use mechanism_wire::{
    MechanismSlotWire, MechanismStoreWire, ModelKindWire, mechanisms_from_wire, mechanisms_to_wire,
};
pub use method_provenance::{
    CaveatKind, CaveatWire, CitationWire, CitedForWire, METHOD_PROVENANCE_FORMAT,
    METHOD_PROVENANCE_SECTION, MethodProvenanceWire, ProvenanceRecordWire, ProvenanceRole,
    SourceWire, bibliography, capability_provenance, decode_method_provenance_section,
    method_provenance,
};
pub use migrate::{
    STABLE_FORMAT, SUPPORTED_SOURCE_FORMATS, is_supported_source, migrate_artifact,
    read_and_migrate,
};
pub use model_operation_wire::ModelOperationWire;
pub use observation_query_artifact::{
    ConsumedObservationQuery, MeasuredSlotWire, OBSERVATION_QUERY_ARTIFACT_FEATURE,
    OBSERVATION_QUERY_ARTIFACT_VERSION, OBSERVATION_QUERY_GENERAL_ARTIFACT_VERSION,
    OBSERVATION_QUERY_GENERAL_FEATURE, OBSERVATION_QUERY_JOINT_MEASURED_FEATURE,
    OBSERVATION_QUERY_JOINT_MEASURED_VERSION, ObservationQueryArtifactError,
    ObservationQueryArtifactWire, ObservationQueryWire, ObservationResultWire,
    PARAMETER_DRAWS_READING, RedrawPriorWire, RedrawTargetWire, RetainedMechanismWire,
    evaluate_observation_query, inference_basis_of, observation_query_identity,
    query_error_refusals,
};
pub use plan_wire::{
    ExecutionPerformanceWire, LogicalAnalysisPlanWire, PhysicalExecutionPlanWire,
    logical_plan_from_wire, logical_plan_to_wire, performance_from_wire, performance_to_wire,
    physical_plan_from_wire, physical_plan_to_wire,
};
pub use posterior::{
    CausalPosteriorWire, PosteriorPreparationWire, PosteriorQuantityWire,
    decode_causal_posterior_bytes, decode_causal_posterior_bytes_expecting,
    decode_posterior_artifact, decode_posterior_meta_from_bytes,
    decode_posterior_meta_from_bytes_expecting, decode_posterior_meta_from_path,
    decode_posterior_meta_from_path_expecting, decode_posterior_meta_from_seek,
    decode_posterior_meta_from_seek_expecting, encode_posterior_artifact,
};
pub use prior_bank::{
    CompatibilityRejectReason, CompatibilityReport, DesignVariableRole, DesignVariableSummary,
    EstimandFingerprint, PRIOR_SOURCE_META_SECTION, PriorArtifactBody, PriorCatalog, PriorMapping,
    PriorSourceMeta, PriorSourceRef, TargetDesign, TemporalCoordinates, attach_prior_source_meta,
    decode_prior_source_meta, decode_prior_source_meta_expecting, encode_prior_source_meta,
    extract_prior_source_meta, posterior_has_named_effect,
};
pub use propagation_chain_record::{
    ChainChangeWire, ChainCoefficientWire, ChainExprTermWire, ChainFactorWire, ChainOpWire,
    ChainSourceWire, ChainStageResultWire, ChainStageWire, ChainUnaryWire,
    ConsumedPropagationChain, PROPAGATION_CHAIN_FEATURE, PROPAGATION_CHAIN_SECTION,
    PROPAGATION_CHAIN_VERSION, PropagationChainError, PropagationChainRecordWire, chain_float_bits,
    propagation_chain_identity,
};
pub use provenance_wire::{
    ProvenanceGraphWire, ProvenanceNodeWire, provenance_from_wire, provenance_to_wire,
};
pub use query_wire::{
    AssignmentDesignWire, CausalQueryWire, ExposureLevelWire, ExposureMappingWire,
    InterferenceFunctionalWire, InterferenceQueryWire, InterventionWire,
    InterventionalDistributionQueryWire, IvBoundsQueryWire, PathSpecificEffectQueryWire,
    RandomizationDesignWire, RandomizedEffectQueryWire, RandomizedEstimandWire,
    SetInterventionWire, TargetKernelWire, TargetPopulationWire, TemporalPolicyWire,
    TransportQueryWire, ValueWire, WeightedTargetWire, causal_query_from_wire,
    causal_query_from_wire_with_registry, causal_query_to_wire, causal_query_to_wire_with_registry,
    interference_query_from_wire, interference_query_to_wire,
    interventional_distribution_from_wire, interventional_distribution_to_wire,
    path_specific_from_wire, path_specific_to_wire, transport_query_from_wire,
    transport_query_to_wire,
};
pub use query_wire::{
    AssociationFunctionalWire, AssociationQueryWire, association_query_from_wire,
    association_query_to_wire,
};
pub use reader::{
    ArtifactReader, MappedArtifactReader, MappedSection, SectionAccess, SectionIndexEntry,
    SectionLoadStats,
};
pub use response_wire::{
    CausalResponseWire, ContinuousDomainWire, DerivativeScaleWire, DerivativeWeightingWire,
    FeedbackDeclarationWire, GridSpecWire, HorizonAdjustmentNodeWire, IdentificationStatusWire,
    IntervalInterpretationWire, ObservationAssumptionWire, ObservationSpecWire,
    ResponseEnvelopeWire, ResponseFunctionalWire, ResponseIdentificationWire, ResponseQueryWire,
    ResponseUncertaintyWire, ResponseValueWire, SupportDiagnosticWire, SupportRegionWire,
    SupportReportWire, SupportStatusWire, TemporalResponseSpecWire, causal_response_from_wire,
    causal_response_to_wire, response_query_from_wire, response_query_to_wire,
    response_value_from_wire, response_value_to_wire,
};
pub use retained_artifact::{
    RetainedArtifactIdentity, artifact_identity, bind_retained_artifact, load_expecting,
};
pub use source_witness::{
    SOURCE_WITNESS_FORMAT, SOURCE_WITNESS_SECTION, SourceColumnWire, SourceWitnessError,
    SourceWitnessLimits, SourceWitnessWire, verify_source_witness, verify_source_witness_schema,
};
pub use structure_query_wire::{
    AttributeQueryWire, AttributeTargetWire, ChangeEstimatorWire, DiscoverQueryWire,
    DiscoveryMethodWire, SimulateQueryWire, SimulationTargetWire,
};
pub use temporal_design_query_wire::{
    TemporalAssignmentWire, TemporalDesignQueryWire, TemporalDoseTargetWire,
};
pub use trace::{
    AnalysisTraceWire, AssumptionRecordWire, AssumptionTagWire, DerivationStepWire,
    assumptions_to_wire,
};
pub use transport_interference_wire::{
    ExposureProbabilityMethodWire, InterferenceEstimateWire, NotCertifiedCertificateWire,
    PopulationFactorWire, RandomizationContrastWire, TransportEffectEstimateWire,
    TransportFormulaWire, TransportIdentificationWire, TransportOverlapDiagnosticWire,
    transport_identification_from_wire, transport_identification_to_wire,
};
pub use transport_proof::{TransportFactorView, TransportProofStepView, TransportProofView};
pub use wire::{
    AdmgWire, ArtifactKind, CpdagWire, DagWire, EndpointWire, FormatVersion, MarkedEdgeWire,
    MeasurementSpecWire, PagWire, ProvenanceWire, SchemaWire, SchemaWireV01, SectionDescriptor,
    SemanticVersion, ValueTypeWire, VariableSchemaWire,
};

pub mod temporal_counterfactual_artifact;
pub mod temporal_counterfactual_general_artifact;
pub mod transport_errors;
pub mod transport_handoff_artifact;
pub mod transport_interference_wire;
pub mod transport_revalidation_artifact;
pub mod transported_counterfactual_artifact;

/// Versioned observations from native execution.
pub mod native_execution_wire;

/// Complete target-bound compiled identification proof interchange.
pub mod compiled_identification_wire;

/// Exact admitted JSON encoding for borrowed native read models.
pub mod admitted_json;

/// The calibration state of each evidence unit, embedded from its coverage records.
pub mod unit_calibration;

/// The unit an exported analysis result ran under, read back as its measurement.
pub mod measurement_unit_section;
/// What the measurement records say about the products of each evidence unit.
pub mod unit_measurement;
pub use measurement_unit_section::{MEASUREMENT_UNIT_SECTION, carried_measurement};

#[doc(hidden)]
pub mod unit_support;

/// Measurement and surface standing generated into the build.
mod release_standing;
