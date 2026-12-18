//! One compiler program for a predictive bridge, transport premise and utility.
//!
//! The bridge's target coordinate and transport premise are checked before
//! mapping draws. Execution derives the terminal-outcome law, lowers that
//! stage through the chain compiler, and evaluates nonlinear utility on the
//! retained rows. Its decision is conditional on the bridge's explicitly
//! declared transport premise; this route does not estimate that premise or
//! acquire coverage from the source.

use std::sync::Arc;

use antecedent_contract::bridge::{BridgeContract, ValueKind};
use antecedent_contract::dependence::SharedFactorKind;
use antecedent_contract::propagation_chain::{
    ChainReading, LawMeaning, StageKind, TableConstruction,
};
use antecedent_contract::{ClaimKind, DataClassification, DistributionMeaning};
use antecedent_core::{
    ByteEstimates, CanonicalWriter, ExecutionContext, PhysicalEffect, PhysicalOperator,
    SemanticDigest,
};
use antecedent_design::decision_artifact::DecisionContractArtifact;
use antecedent_design::decision_contract::{
    DecisionContract, DecisionContractError, DecisionCriterion,
};
use antecedent_io::IoError;
use antecedent_io::distribution_artifact::DistributionArtifact;
use antecedent_io::propagation_chain_record::{
    ChainChangeWire, ChainExprTermWire, ChainOpWire, ChainSourceWire, ChainStageWire,
    PropagationChainRecordWire,
};
use antecedent_io::quantity_wire::{DistributionMeaningWire, ScientificQuantityWire};
use serde::{Deserialize, Serialize};

use super::bridge_transport_premise_assessment::{
    BridgeTransportPremiseAssessmentError, BridgeTransportPremiseAssessmentResult,
    CompiledBridgeTransportPremiseAssessment, recompile_bridge_transport_premise_assessment,
};
use super::family_container;
use super::program_handle::{CompiledProgramHandle, gate_program};
use super::propagation_chain::PropagationChain;
use super::propagation_chain_decision::{
    ChainDecisionError, ChainDecisionPlan, ChainDecisionResult,
    compile_chain_decision_within_program, consume_chain_decision_within_program,
};
use super::propagation_chain_robust_decision::{
    ChainRobustDecisionPlan, ChainRobustDecisionResult,
    compile_chain_robust_decision_within_program, consume_chain_robust_decision_within_program,
};
use super::scientific_bridge::{
    PreparedScientificBridgeDistribution, ScientificBridgeDistributionResult,
    ScientificBridgeRefusal, consume_scientific_bridge_distribution_artifact,
};
use crate::planner::PlanView;
use crate::planner::lowered::{
    CarrierDemand, ClaimDemand, Composition, DecisionProgram, EvidenceDecisionProgram,
    EvidenceRole, EvidenceSourceRef, FunctionalKind, IdentificationLayer, LoweredProgram,
    NonGraphicalIdentification, PhysicalLayer, ProblemTarget, ProgramCell, ProgramIdentityScope,
    ScientificProblem, StandaloneCompositionLoweredParts, UncertaintyReading,
};
use crate::planner::statistical::{
    ModelRole, ModelSlot, NestedFitLaw, PosteriorAlgorithm, PosteriorPlan, Realization,
    StatisticalProgram,
};

const FEATURE: &str = "bridge_transport_decision_v1";
const ASSESSED_FEATURE: &str = "assessed_bridge_transport_decision_v1";
const ASSESSED_POSTERIOR_FEATURE: &str = "assessed_bridge_target_posterior_decision_v1";

#[derive(Clone, Copy)]
enum BridgeReadout {
    Live,
    Replay,
}

impl BridgeReadout {
    fn calibration(self, plan: &impl CompiledProgramHandle) -> &'static str {
        match self {
            Self::Live => plan.unit_calibration(),
            Self::Replay => crate::support::NOT_MEASURED,
        }
    }
}

/// Refusal of a bridge, coordinate, decision or independent artifact replay.
#[derive(Debug, thiserror::Error)]
pub enum BridgeTransportDecisionError {
    /// A required predictive or transport declaration is absent or mismatched.
    #[error("bridge transport decision: {0}")]
    Invalid(&'static str),
    /// Bridge preparation, derivation or replay refused.
    #[error("bridge transport decision bridge: {0}")]
    Bridge(#[from] ScientificBridgeRefusal),
    /// Decision contract refused.
    #[error("bridge transport decision contract: {0}")]
    Contract(#[from] DecisionContractError),
    /// Chain or utility compiler refused.
    #[error("bridge transport decision chain: {0}")]
    Chain(#[from] ChainDecisionError),
    /// Artifact encoding or decoding refused.
    #[error("bridge transport decision artifact: {0}")]
    Io(#[from] IoError),
}

/// Checked declaration, aligned source law and retained six-layer program.
#[derive(Clone, Debug)]
pub struct CompiledBridgeTransportDecision {
    bridge: PreparedScientificBridgeDistribution,
    source: DistributionArtifact,
    seed: u64,
    decision: DecisionContract,
    lowered: Arc<LoweredProgram>,
}

/// Mapped terminal-outcome law and decision on the exact target coordinate.
#[derive(Clone, Debug)]
pub struct BridgeTransportDecisionResult {
    /// Replayed bridge mapping and transported law.
    pub bridge: ScientificBridgeDistributionResult,
    /// Compiler-retained output law and nonlinear decision.
    pub decision: ChainDecisionResult,
    /// Identity of the complete bridge-to-utility program.
    pub lowered_program_identity: SemanticDigest,
}

impl BridgeTransportDecisionResult {
    /// What the measurement records say about the products of the unit the route runs under,
    /// `structural.bridge_transport_decision`.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::STRUCTURAL_BRIDGE_TRANSPORT_DECISION,
        )
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct BridgeTransportDecisionWire {
    version: u32,
    required_feature: String,
    program_identity: [u8; 32],
    bridge_identity: String,
    bridge_artifact: Vec<u8>,
    decision_identity: String,
    decision_artifact: Vec<u8>,
    chain_artifact: Vec<u8>,
}

/// Compile this bridge operation for callers using the original function.
///
/// # Errors
/// As [`CompiledBridgeTransportDecision::compile`].
#[deprecated(
    since = "3.2.0",
    note = "Use CompiledBridgeTransportDecision::compile. Scheduled for removal in 4.0."
)]
pub fn compile_bridge_transport_decision(
    contract: BridgeContract,
    source: DistributionArtifact,
    seed: u64,
    decision: DecisionContract,
) -> Result<CompiledBridgeTransportDecision, BridgeTransportDecisionError> {
    CompiledBridgeTransportDecision::compile(contract, source, seed, decision)
}

impl CompiledBridgeTransportDecision {
    /// Compile a validated predictive source law, scientific bridge with an
    /// explicit transport premise, and a nonlinear decision as one program.
    /// The actions must read precisely the bridge's terminal-outcome quantity.
    /// The bridge mapping is executed later, under this retained program.
    ///
    /// # Errors
    /// An unsupported law kind, absent transport premise, mismatched coordinate,
    /// invalid contract or physical lowering refusal.
    #[allow(clippy::too_many_lines, reason = "the steps read in order in one place")]
    pub fn compile(
        contract: BridgeContract,
        source: DistributionArtifact,
        seed: u64,
        decision: DecisionContract,
    ) -> Result<CompiledBridgeTransportDecision, BridgeTransportDecisionError> {
        decision.validate()?;
        if contract.transport.is_none()
            || contract.source_value != ValueKind::PredictiveLaw
            || contract.target_value != ValueKind::PredictiveLaw
            || !matches!(
                source.semantic(),
                DistributionMeaningWire::PosteriorPredictive
                    | DistributionMeaningWire::InterventionalPredictive
                    | DistributionMeaningWire::EmpiricalOutcome
            )
            || !source
                .quantities()
                .contains(&ScientificQuantityWire::from(&contract.source.quantity))
            || source.n_draws() < 2
            || contract.target.quantity.population_id != decision.target_population
            || contract.target.quantity.horizon != decision.horizon
            || decision.actions.is_empty()
            || decision.actions.iter().any(|action| {
                action.inputs.len() != 1
                    || action.inputs[0].require_same_coordinate(&contract.target.quantity).is_err()
            })
        {
            return Err(BridgeTransportDecisionError::Invalid(
                "a predictive terminal bridge, transport premise and exact decision coordinate are required",
            ));
        }
        if !DistributionMeaning::from(source.semantic()).answers_interventional_outcome_threshold()
            && decision
                .actions
                .iter()
                .any(|action| action.inputs.iter().any(|input| input.functional_id == "outcome"))
        {
            return Err(BridgeTransportDecisionError::Invalid(
                "outcome risk requires an interventional predictive law; a source law of another meaning is insufficient",
            ));
        }
        let bridge = PreparedScientificBridgeDistribution::prepare(contract)?;
        let decision_identity = decision.identity()?;
        let source_bytes = source.to_bytes("bridge-transport-source")?;
        let source_digest = CanonicalWriter::digest_bytes(
            "antecedent.bridge_transport_decision.source.v1",
            &source_bytes,
        );
        let mut writer = CanonicalWriter::new("antecedent.bridge_transport_decision.question.v1");
        writer
            .bytes(&source_digest)
            .bytes(bridge.contract_identity().as_bytes())
            .text(&decision_identity)
            .word(seed);
        let query = writer.finish();
        let design = crate::planner::lowered::DesignShape::quoted(source.n_draws() as u64, 1, true);
        let scientific = ScientificProblem {
            runtime_query: None,
            identity_scope: ProgramIdentityScope::Semantic,
            target: ProblemTarget::QueryFunctional {
                kind: FunctionalKind::PolicyValue,
                outcome: None,
                query,
            },
            plan_id: Arc::from("bridge_transport_decision.v1"),
            data: DataClassification::Tabular,
            graph_class: "declared_transportable_bridge",
            query_variables: Arc::from(Vec::new()),
            source_digest: Some(source_digest),
            support_coordinate: None,
            supported: false,
            support_status: None,
        };
        let identification = IdentificationLayer::NonGraphical(Arc::new(
            NonGraphicalIdentification::SharedEvidenceContract { contract: query },
        ));
        let statistical = StatisticalProgram {
            identifier: None,
            estimator: None,
            realization: Realization::DeclaredPredictive {
                evaluator: Arc::from("declared_bridge.predictive_transport"),
            },
            models: Arc::from([]),
            folds: None,
            resampling: None,
            posterior: None,
            design,
            operators: Arc::from([]),
        };
        let evidence = EvidenceDecisionProgram {
            sources: Arc::from([EvidenceSourceRef {
                role: EvidenceRole::TransportSource,
                digest: Some(source_digest),
            }]),
            composition: Composition::Chained { stages: 3 },
            decision: Some(DecisionProgram {
                carrier: CarrierDemand::PredictiveLaw,
                utility: DecisionProgram::utility_form(None),
                actions: decision.actions.len(),
                constraints: decision.constraints.len(),
                chance_threshold: decision
                    .constraints
                    .iter()
                    .map(|constraint| constraint.min_probability)
                    .fold(0.0_f64, f64::max),
                utility_unit: Some(Arc::from(decision.utility_units.as_str())),
                contract_identity: Some(Arc::from(decision_identity.as_str())),
                information_value: None,
                scenario_source: Some(Arc::from("transported_bridge_joint_draws_v1")),
            }),
            planning: None,
            chain: None,
        };
        let physical = PhysicalLayer {
            operators: Arc::from([
                PhysicalOperator::declare(PhysicalEffect::Read)
                    .estimates(ByteEstimates::absent().with_output(source_bytes.len() as u64))
                    .build()
                    .map_err(|_| {
                        BridgeTransportDecisionError::Invalid(
                            "bridge source intake cannot be lowered",
                        )
                    })?,
                PhysicalOperator::declare(PhysicalEffect::Transport)
                    .estimates(
                        ByteEstimates::absent()
                            .with_output((source.n_draws() as u64).saturating_mul(8)),
                    )
                    .build()
                    .map_err(|_| {
                        BridgeTransportDecisionError::Invalid("bridge transport cannot be lowered")
                    })?,
            ]),
            design,
        };
        let lowered = Arc::new(
            StandaloneCompositionLoweredParts {
                cell: ProgramCell::BridgeTransportDecision,
                scientific,
                identification,
                statistical,
                evidence,
                physical,
                claim: ClaimDemand {
                    uncertainty: UncertaintyReading::Predictive,
                    kind: Some(ClaimKind::PolicyValue),
                },
            }
            .finish(),
        );
        Ok(CompiledBridgeTransportDecision { bridge, source, seed, decision, lowered })
    }
}

impl CompiledProgramHandle for CompiledBridgeTransportDecision {
    fn program(&self) -> &Arc<LoweredProgram> {
        &self.lowered
    }
}

impl CompiledBridgeTransportDecision {
    /// All compiler layers of the bridge, premise and utility.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        &self.lowered
    }

    /// Inspect the retained program without mapping or scoring draws.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        CompiledProgramHandle::plan_view(self)
    }

    fn chain_draft(
        result: &ScientificBridgeDistributionResult,
    ) -> Result<PropagationChainRecordWire, BridgeTransportDecisionError> {
        result.require_value_kind(ValueKind::PredictiveLaw)?;
        let (parts, log_weights) = result.weighted_chain_stage("bridged.outcome")?;
        let output = parts.stage.id.clone();
        let source = parts.sources.first().map(|source| source.id.clone());
        let mut draft = PropagationChainRecordWire::draft(
            TableConstruction::JointDraws,
            parts.reading,
            &output,
            parts.sources,
            vec![parts.stage],
        )
        .with_output_quantity(parts.output_quantity);
        if let (Some(source), Some(log_weights)) = (source, log_weights) {
            draft.changes.push(ChainChangeWire::reweight(&source, &log_weights));
        }
        Ok(draft)
    }

    /// Derive the transported terminal-outcome law and score its utility.
    /// The reported spread stays uncalibrated and the transport premise stays
    /// a declared assumption.
    ///
    /// # Errors
    /// A bridge mapping, chain or decision refusal.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<BridgeTransportDecisionResult, BridgeTransportDecisionError> {
        let publication = gate_program(ctx, self)
            .map_err(|refusal| BridgeTransportDecisionError::Invalid(refusal.message()))?;
        publication.finish(self.evaluate(ctx, BridgeReadout::Live).map(|(result, _)| result))
    }

    fn evaluate(
        &self,
        ctx: &ExecutionContext,
        readout: BridgeReadout,
    ) -> Result<(BridgeTransportDecisionResult, ChainDecisionPlan), BridgeTransportDecisionError>
    {
        let bridge =
            self.bridge.derive_cancellable(&self.source, None, self.seed, &ctx.cancellation)?;
        let draft = Self::chain_draft(&bridge)?;
        let chain = compile_chain_decision_within_program(draft, self.decision.clone(), ctx)?;
        let mut decision = match readout {
            BridgeReadout::Live => chain.execute_for_composition(ctx)?,
            BridgeReadout::Replay => chain.execute_within_program(ctx)?,
        };
        self.stamp_decision_unit(&mut decision.decision);
        Ok((
            BridgeTransportDecisionResult {
                bridge,
                decision,
                lowered_program_identity: self.lowered.identity(),
            },
            chain,
        ))
    }

    /// Export the independently replayable bridge and chain decision after a
    /// fresh execution matches this result.
    ///
    /// # Errors
    /// Changed derivation, decision or artifact encoding failure.
    pub fn export(
        &self,
        result: &BridgeTransportDecisionResult,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, BridgeTransportDecisionError> {
        let _admission = gate_program(ctx, self)
            .map_err(|refusal| BridgeTransportDecisionError::Invalid(refusal.message()))?;
        let family = self.export_inside_program(result, artifact_id, ctx)?;
        Ok(antecedent_io_core::compiled_study::export_family_artifact(
            FEATURE,
            &[&self.lowered.identity().to_hex()],
            family,
        )?)
    }

    fn export_inside_program(
        &self,
        result: &BridgeTransportDecisionResult,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, BridgeTransportDecisionError> {
        if result.lowered_program_identity != self.lowered.identity() {
            return Err(BridgeTransportDecisionError::Invalid(
                "bridge decision belongs to another program",
            ));
        }
        let (replay, chain) = self.evaluate(ctx, BridgeReadout::Replay)?;
        if !bridge_decisions_match(result, &replay) {
            return Err(BridgeTransportDecisionError::Invalid("bridge decision differs on replay"));
        }
        let bridge = replay.bridge.export(artifact_id)?;
        let contract = DecisionContractArtifact::new(self.decision.clone())?;
        let wire = BridgeTransportDecisionWire {
            version: 1,
            required_feature: FEATURE.into(),
            program_identity: *self.lowered.identity().as_bytes(),
            bridge_identity: bridge.identity,
            bridge_artifact: bridge.bytes,
            decision_identity: contract.identity().into(),
            decision_artifact: contract.to_bytes(artifact_id)?,
            chain_artifact: chain.export(&replay.decision, artifact_id)?,
        };
        let bytes = antecedent_io::to_cbor(&wire)?;
        if bytes.len() > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) {
            return Err(BridgeTransportDecisionError::Invalid(
                "combined artifact exceeds its bound",
            ));
        }
        Ok(bytes)
    }
}

fn bridge_decisions_match(
    left: &BridgeTransportDecisionResult,
    right: &BridgeTransportDecisionResult,
) -> bool {
    left.lowered_program_identity == right.lowered_program_identity
        && left.bridge.inspect() == right.bridge.inspect()
        && left.decision.lowered_program_identity == right.decision.lowered_program_identity
        && left.decision.chain.identity() == right.decision.chain.identity()
        && left.decision.decision == right.decision.decision
}

/// Independently replay the bridge mapping, transport premise and utility
/// from their embedded artifacts under an externally retained program id.
///
/// # Errors
/// A changed bridge, contract, law, decision or program identity.
pub fn consume_bridge_transport_decision(
    bytes: &[u8],
    expected_program: SemanticDigest,
    ctx: &ExecutionContext,
) -> Result<BridgeTransportDecisionResult, BridgeTransportDecisionError> {
    let family = family_container::unseal_io(bytes, FEATURE)?;
    Ok(recompile_bridge_transport_decision(&family, expected_program, ctx)?.1)
}

fn recompile_bridge_transport_decision(
    bytes: &[u8],
    expected_program: SemanticDigest,
    ctx: &ExecutionContext,
) -> Result<
    (CompiledBridgeTransportDecision, BridgeTransportDecisionResult),
    BridgeTransportDecisionError,
> {
    if bytes.len() > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) {
        return Err(BridgeTransportDecisionError::Invalid("combined artifact exceeds its bound"));
    }
    let wire: BridgeTransportDecisionWire = antecedent_io::from_cbor(bytes)?;
    if wire.version != 1
        || wire.required_feature != FEATURE
        || wire.program_identity != *expected_program.as_bytes()
    {
        return Err(BridgeTransportDecisionError::Invalid("combined feature or identity differs"));
    }
    let bridge = consume_scientific_bridge_distribution_artifact(
        &wire.bridge_artifact,
        Some(&wire.bridge_identity),
    )?;
    let contract =
        DecisionContractArtifact::from_bytes(&wire.decision_artifact, &wire.decision_identity)?;
    let plan = CompiledBridgeTransportDecision::compile(
        bridge.bridged.claim().contract.clone(),
        bridge.bridged.source().clone(),
        bridge.bridged.claim().stream,
        contract.contract().clone(),
    )?;
    if plan.lowered.identity() != expected_program {
        return Err(BridgeTransportDecisionError::Invalid("recompiled bridge decision differs"));
    }
    let scoped = ctx.enter_lowered_dispatch(expected_program);
    let (live, _) = plan.evaluate(&scoped, BridgeReadout::Replay)?;
    if live.bridge.inspect().claim_id != bridge.bridged.claim().claim.claim_id.to_hex() {
        return Err(BridgeTransportDecisionError::Invalid("mapped bridge law changed on replay"));
    }
    let inner = consume_chain_decision_within_program(
        &wire.chain_artifact,
        live.decision.lowered_program_identity,
        &scoped,
    )?;
    if inner.chain.identity() != live.decision.chain.identity()
        || inner.decision != live.decision.decision
    {
        return Err(BridgeTransportDecisionError::Invalid("utility changed on replay"));
    }
    Ok((plan, live))
}

/// One compiler program retaining independent target validation and the
/// conditional predictive bridge decision. The assessment is diagnostic;
/// its screen does not establish transport or calibrate decision risk.
#[derive(Clone, Debug)]
pub struct CompiledAssessedBridgeTransportDecision {
    assessment: CompiledBridgeTransportPremiseAssessment,
    bridge: CompiledBridgeTransportDecision,
    lowered: Arc<LoweredProgram>,
}

/// The matched premise diagnostic and conditional target decision.
#[derive(Clone, Debug)]
pub struct AssessedBridgeTransportDecisionResult {
    /// Independent source-target trial mapping assessment.
    pub assessment: BridgeTransportPremiseAssessmentResult,
    /// Predictive decision conditional on the declared transport premise.
    pub bridge: BridgeTransportDecisionResult,
    /// Identity of the combined compiler schedule.
    pub lowered_program_identity: SemanticDigest,
}

impl AssessedBridgeTransportDecisionResult {
    /// What the measurement records say about the products of the unit the route runs under,
    /// `structural.assessed_bridge_transport_decision`.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::STRUCTURAL_ASSESSED_BRIDGE_TRANSPORT_DECISION,
        )
    }
}

/// Refusal of the combined assessment, bridge, lowering or portable replay.
#[derive(Debug, thiserror::Error)]
pub enum AssessedBridgeTransportDecisionError {
    /// The assessment and bridge do not name identical scientific premises.
    #[error("assessed bridge decision: {0}")]
    Invalid(&'static str),
    /// The downstream decision contract refused identity construction.
    #[error("assessed bridge decision contract: {0}")]
    Contract(#[from] DecisionContractError),
    /// Validation fitting or its independent replay refused.
    #[error("assessed bridge decision assessment: {0}")]
    Assessment(#[from] BridgeTransportPremiseAssessmentError),
    /// Predictive bridge or utility refused.
    #[error("assessed bridge decision bridge: {0}")]
    Bridge(#[from] BridgeTransportDecisionError),
    /// Artifact encoding or decoding refused.
    #[error("assessed bridge decision artifact: {0}")]
    Io(#[from] IoError),
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct AssessedBridgeDecisionWire {
    version: u32,
    required_feature: String,
    program_identity: [u8; 32],
    assessment_identity: [u8; 32],
    assessment_artifact: Vec<u8>,
    bridge_identity: [u8; 32],
    bridge_artifact: Vec<u8>,
}

/// Compile this bridge operation for callers using the original function.
///
/// # Errors
/// As [`CompiledAssessedBridgeTransportDecision::compile`].
#[deprecated(
    since = "3.2.0",
    note = "Use CompiledAssessedBridgeTransportDecision::compile. Scheduled for removal in 4.0."
)]
pub fn compile_assessed_bridge_transport_decision(
    assessment: CompiledBridgeTransportPremiseAssessment,
    bridge: CompiledBridgeTransportDecision,
) -> Result<CompiledAssessedBridgeTransportDecision, AssessedBridgeTransportDecisionError> {
    CompiledAssessedBridgeTransportDecision::compile(assessment, bridge)
}

impl CompiledAssessedBridgeTransportDecision {
    /// Bind source and target validation evidence to precisely the bridge premise,
    /// source trial mapping and predictive utility under a new six-layer program.
    ///
    /// # Errors
    /// The assessment does not match the bridge or physical lowering refuses.
    #[allow(clippy::too_many_lines, reason = "the steps read in order in one place")]
    pub fn compile(
        assessment: CompiledBridgeTransportPremiseAssessment,
        bridge: CompiledBridgeTransportDecision,
    ) -> Result<CompiledAssessedBridgeTransportDecision, AssessedBridgeTransportDecisionError> {
        if !assessment.matches_bridge(bridge.bridge.contract()) {
            return Err(AssessedBridgeTransportDecisionError::Invalid(
                "assessment must match the exact source mapping and transport premise",
            ));
        }
        let assessment_id = assessment.lowered().identity();
        let bridge_id = bridge.lowered().identity();
        let mut writer =
            CanonicalWriter::new("antecedent.assessed_bridge_transport_decision.question.v1");
        writer.bytes(assessment_id.as_bytes()).bytes(bridge_id.as_bytes());
        let query = writer.finish();
        let design =
            crate::planner::lowered::DesignShape::quoted(bridge.source.n_draws() as u64, 2, true);
        let scientific = ScientificProblem {
            runtime_query: None,
            identity_scope: ProgramIdentityScope::Semantic,
            target: ProblemTarget::QueryFunctional {
                kind: FunctionalKind::PolicyValue,
                outcome: None,
                query,
            },
            plan_id: Arc::from("assessed_bridge_transport_decision.v1"),
            data: DataClassification::Tabular,
            graph_class: "assessed_declared_transportable_bridge",
            query_variables: Arc::from(Vec::new()),
            source_digest: Some(*assessment_id.as_bytes()),
            support_coordinate: None,
            supported: false,
            support_status: None,
        };
        let identification = IdentificationLayer::NonGraphical(Arc::new(
            NonGraphicalIdentification::SharedEvidenceContract { contract: query },
        ));
        let statistical = StatisticalProgram {
            identifier: None,
            estimator: None,
            realization: Realization::DeclaredPredictive {
                evaluator: Arc::from("assessed_bridge.predictive_transport"),
            },
            models: Arc::from([]),
            folds: None,
            resampling: None,
            posterior: None,
            design,
            operators: Arc::from([]),
        };
        let evidence = EvidenceDecisionProgram {
            sources: Arc::from([
                EvidenceSourceRef {
                    role: EvidenceRole::Observations,
                    digest: Some(*assessment_id.as_bytes()),
                },
                EvidenceSourceRef {
                    role: EvidenceRole::TransportSource,
                    digest: Some(*bridge_id.as_bytes()),
                },
            ]),
            composition: Composition::Chained { stages: 2 },
            decision: Some(DecisionProgram {
                carrier: CarrierDemand::PredictiveLaw,
                utility: DecisionProgram::utility_form(None),
                actions: bridge.decision.actions.len(),
                constraints: bridge.decision.constraints.len(),
                chance_threshold: bridge
                    .decision
                    .constraints
                    .iter()
                    .map(|constraint| constraint.min_probability)
                    .fold(0.0_f64, f64::max),
                utility_unit: Some(Arc::from(bridge.decision.utility_units.as_str())),
                contract_identity: Some(Arc::from(bridge.decision.identity()?.as_str())),
                information_value: None,
                scenario_source: Some(Arc::from("assessed_bridge_joint_draws_v1")),
            }),
            planning: None,
            chain: None,
        };
        let physical = PhysicalLayer {
            operators: Arc::from([
                PhysicalOperator::declare(PhysicalEffect::Read).build().map_err(|_| {
                    AssessedBridgeTransportDecisionError::Invalid(
                        "assessment intake cannot be lowered",
                    )
                })?,
                PhysicalOperator::declare(PhysicalEffect::Transport)
                    .estimates(
                        ByteEstimates::absent()
                            .with_output((bridge.source.n_draws() as u64).saturating_mul(8)),
                    )
                    .build()
                    .map_err(|_| {
                        AssessedBridgeTransportDecisionError::Invalid(
                            "assessed bridge transport cannot be lowered",
                        )
                    })?,
            ]),
            design,
        };
        let lowered = Arc::new(
            StandaloneCompositionLoweredParts {
                cell: ProgramCell::AssessedBridgeTransportDecision,
                scientific,
                identification,
                statistical,
                evidence,
                physical,
                claim: ClaimDemand {
                    uncertainty: UncertaintyReading::Predictive,
                    kind: Some(ClaimKind::PolicyValue),
                },
            }
            .finish(),
        );
        Ok(CompiledAssessedBridgeTransportDecision { assessment, bridge, lowered })
    }
}

impl CompiledProgramHandle for CompiledAssessedBridgeTransportDecision {
    fn program(&self) -> &Arc<LoweredProgram> {
        &self.lowered
    }
}

impl CompiledAssessedBridgeTransportDecision {
    /// All compiler layers of the matched validation and decision schedule.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        &self.lowered
    }

    /// Inspect the combined schedule before fitting or mapping.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        CompiledProgramHandle::plan_view(self)
    }

    /// Refit both validation scopes, then derive and score the conditional law.
    /// A failed equivalence screen remains visible and does not silently change
    /// or discharge the premise used by the decision.
    ///
    /// # Errors
    /// Validation, bridge or decision execution refused.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<AssessedBridgeTransportDecisionResult, AssessedBridgeTransportDecisionError> {
        let publication = gate_program(ctx, self)
            .map_err(|refusal| AssessedBridgeTransportDecisionError::Invalid(refusal.message()))?;
        self.admit_inputs(ctx)?;
        publication.finish(self.evaluate(ctx, BridgeReadout::Live))
    }

    fn admit_inputs(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<(), AssessedBridgeTransportDecisionError> {
        let _assessment = gate_program(ctx, &self.assessment)
            .map_err(|refusal| AssessedBridgeTransportDecisionError::Invalid(refusal.message()))?;
        let _bridge = gate_program(ctx, &self.bridge)
            .map_err(|refusal| AssessedBridgeTransportDecisionError::Invalid(refusal.message()))?;
        Ok(())
    }

    fn admit_as_input(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<(), AssessedBridgeTransportDecisionError> {
        let _admission = gate_program(ctx, self)
            .map_err(|refusal| AssessedBridgeTransportDecisionError::Invalid(refusal.message()))?;
        self.admit_inputs(ctx)
    }

    fn evaluate(
        &self,
        ctx: &ExecutionContext,
        readout: BridgeReadout,
    ) -> Result<AssessedBridgeTransportDecisionResult, AssessedBridgeTransportDecisionError> {
        let mut assessment = self.assessment.evaluate_within_program(ctx)?;
        assessment.calibration = readout.calibration(&self.assessment);
        let (bridge, _) = self.bridge.evaluate(ctx, readout)?;
        Ok(self.assemble(assessment, bridge))
    }

    fn assemble(
        &self,
        assessment: BridgeTransportPremiseAssessmentResult,
        bridge: BridgeTransportDecisionResult,
    ) -> AssessedBridgeTransportDecisionResult {
        AssessedBridgeTransportDecisionResult {
            assessment,
            bridge,
            lowered_program_identity: self.lowered.identity(),
        }
    }

    /// Export both independently replayable child receipts after a fresh match.
    ///
    /// # Errors
    /// A child changed or artifact encoding refused.
    pub fn export(
        &self,
        result: &AssessedBridgeTransportDecisionResult,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, AssessedBridgeTransportDecisionError> {
        let _admission = gate_program(ctx, self)
            .map_err(|refusal| AssessedBridgeTransportDecisionError::Invalid(refusal.message()))?;
        self.admit_inputs(ctx)?;
        let family = self.export_inside_program(result, artifact_id, ctx)?;
        Ok(antecedent_io_core::compiled_study::export_family_artifact(
            ASSESSED_FEATURE,
            &[&self.lowered.identity().to_hex()],
            family,
        )?)
    }

    fn export_inside_program(
        &self,
        result: &AssessedBridgeTransportDecisionResult,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, AssessedBridgeTransportDecisionError> {
        if result.lowered_program_identity != self.lowered.identity() {
            return Err(AssessedBridgeTransportDecisionError::Invalid(
                "combined result belongs to another program",
            ));
        }
        let wire = AssessedBridgeDecisionWire {
            version: 1,
            required_feature: ASSESSED_FEATURE.into(),
            program_identity: *self.lowered.identity().as_bytes(),
            assessment_identity: *self.assessment.lowered().identity().as_bytes(),
            assessment_artifact: self.assessment.export_within_program(&result.assessment, ctx)?,
            bridge_identity: *self.bridge.lowered().identity().as_bytes(),
            bridge_artifact: self.bridge.export_inside_program(&result.bridge, artifact_id, ctx)?,
        };
        let bytes = antecedent_io::to_cbor(&wire)?;
        if bytes.len() > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) {
            return Err(AssessedBridgeTransportDecisionError::Invalid(
                "combined artifact exceeds its byte bound",
            ));
        }
        Ok(bytes)
    }
}

/// Recompile the two child receipts, check their shared premise again and
/// execute the outer program under an independently retained identity.
///
/// # Errors
/// A foreign feature, changed child, premise or combined result.
pub fn consume_assessed_bridge_transport_decision(
    bytes: &[u8],
    expected_program: SemanticDigest,
    ctx: &ExecutionContext,
) -> Result<AssessedBridgeTransportDecisionResult, AssessedBridgeTransportDecisionError> {
    let family = family_container::unseal_io(bytes, ASSESSED_FEATURE)?;
    Ok(recompile_assessed_bridge_transport_decision(&family, expected_program, ctx)?.1)
}

fn recompile_assessed_bridge_transport_decision(
    bytes: &[u8],
    expected_program: SemanticDigest,
    ctx: &ExecutionContext,
) -> Result<
    (CompiledAssessedBridgeTransportDecision, AssessedBridgeTransportDecisionResult),
    AssessedBridgeTransportDecisionError,
> {
    if bytes.len() > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) {
        return Err(AssessedBridgeTransportDecisionError::Invalid(
            "combined artifact exceeds its byte bound",
        ));
    }
    let wire: AssessedBridgeDecisionWire = antecedent_io::from_cbor(bytes)?;
    if wire.version != 1
        || wire.required_feature != ASSESSED_FEATURE
        || wire.program_identity != *expected_program.as_bytes()
    {
        return Err(AssessedBridgeTransportDecisionError::Invalid(
            "combined feature or program identity differs",
        ));
    }
    let (assessment, assessed) = recompile_bridge_transport_premise_assessment(
        &wire.assessment_artifact,
        SemanticDigest::from_bytes(wire.assessment_identity),
        ctx,
    )?;
    let (bridge, bridged) = recompile_bridge_transport_decision(
        &wire.bridge_artifact,
        SemanticDigest::from_bytes(wire.bridge_identity),
        ctx,
    )?;
    let plan = CompiledAssessedBridgeTransportDecision::compile(assessment, bridge)?;
    if plan.lowered.identity() != expected_program {
        return Err(AssessedBridgeTransportDecisionError::Invalid(
            "recompiled combined program differs",
        ));
    }
    let result = plan.assemble(assessed, bridged);
    Ok((plan, result))
}

fn assessed_decisions_match(
    left: &AssessedBridgeTransportDecisionResult,
    right: &AssessedBridgeTransportDecisionResult,
) -> bool {
    left.lowered_program_identity == right.lowered_program_identity
        && left.assessment == right.assessment
        && bridge_decisions_match(&left.bridge, &right.bridge)
}

const ASSESSED_ROBUST_FEATURE: &str = "assessed_bridge_discrepancy_robust_decision_v1";

/// A separate conservative decision that carries the assessed target-minus-
/// source mapping discrepancy into every predictive bridge row. The
/// assessment band is an unmeasured candidate, so this is an assumption
/// envelope, not a confidence or posterior decision.
#[derive(Clone, Debug)]
pub struct CompiledAssessedBridgeRobustDecision {
    assessed: CompiledAssessedBridgeTransportDecision,
    contract: DecisionContract,
    lowered: Arc<LoweredProgram>,
}

/// The source-target assessment, conditional bridge and robust utility bounds.
#[derive(Clone, Debug)]
pub struct AssessedBridgeRobustDecisionResult {
    /// Both prerequisite compiler results.
    pub assessed: AssessedBridgeTransportDecisionResult,
    /// Conservative utility and feasibility bounds over the shift envelope.
    pub robust: ChainRobustDecisionResult,
    /// Outer six-layer identity binding validation, bridge and robust utility.
    pub lowered_program_identity: SemanticDigest,
    /// No complete-route reliability or coverage record has been earned.
    pub calibration: &'static str,
}

impl AssessedBridgeRobustDecisionResult {
    /// What the measurement records say about the products of the unit the route runs under,
    /// `structural.assessed_bridge_robust_decision`.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::STRUCTURAL_ASSESSED_BRIDGE_ROBUST_DECISION,
        )
    }
}

/// Refusal of the discrepancy envelope, robust utility or portable replay.
#[derive(Debug, thiserror::Error)]
pub enum AssessedBridgeRobustDecisionError {
    /// A source draw leaves assessed support or a binding differs.
    #[error("assessed bridge robust decision: {0}")]
    Invalid(&'static str),
    /// The assessment or conditional bridge refused.
    #[error("assessed bridge robust prerequisite: {0}")]
    Assessed(#[from] AssessedBridgeTransportDecisionError),
    /// The robust decision contract refused.
    #[error("assessed bridge robust contract: {0}")]
    Contract(#[from] DecisionContractError),
    /// The assumption-envelope chain or utility refused.
    #[error("assessed bridge robust chain: {0}")]
    Chain(#[from] ChainDecisionError),
    /// Artifact encoding or independent replay refused.
    #[error("assessed bridge robust artifact: {0}")]
    Io(#[from] IoError),
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct AssessedBridgeRobustWire {
    version: u32,
    required_feature: String,
    program_identity: [u8; 32],
    assessment_identity: [u8; 32],
    assessment_artifact: Vec<u8>,
    bridge_identity: [u8; 32],
    bridge_artifact: Vec<u8>,
    robust_contract_identity: String,
    robust_contract_artifact: Vec<u8>,
    robust_identity: [u8; 32],
    robust_artifact: Vec<u8>,
}

/// Compile this bridge operation for callers using the original function.
///
/// # Errors
/// As [`CompiledAssessedBridgeRobustDecision::compile`].
#[deprecated(
    since = "3.2.0",
    note = "Use CompiledAssessedBridgeRobustDecision::compile. Scheduled for removal in 4.0."
)]
pub fn compile_assessed_bridge_robust_decision(
    assessed: CompiledAssessedBridgeTransportDecision,
    contract: DecisionContract,
) -> Result<CompiledAssessedBridgeRobustDecision, AssessedBridgeRobustDecisionError> {
    CompiledAssessedBridgeRobustDecision::compile(assessed, contract)
}

impl CompiledAssessedBridgeRobustDecision {
    /// Compile a matched assessment and predictive bridge with a separate
    /// maximin contract over the bridge's exact target outcome coordinate.
    ///
    /// # Errors
    /// A nonmatching coordinate, nonrobust criterion or lowering refusal.
    #[allow(clippy::too_many_lines, reason = "the steps read in order in one place")]
    pub fn compile(
        assessed: CompiledAssessedBridgeTransportDecision,
        contract: DecisionContract,
    ) -> Result<CompiledAssessedBridgeRobustDecision, AssessedBridgeRobustDecisionError> {
        contract.validate()?;
        let target = &assessed.bridge.bridge.contract().target.quantity;
        if !matches!(contract.criterion, DecisionCriterion::MaximinOverStructures)
            || contract.target_population != target.population_id
            || contract.horizon != target.horizon
            || contract.actions.iter().any(|action| {
                action.inputs.iter().any(|input| input.require_same_coordinate(target).is_err())
            })
        {
            return Err(AssessedBridgeRobustDecisionError::Invalid(
                "robust actions must read the assessed bridge target and use maximin",
            ));
        }
        let contract_id = contract.identity()?;
        let child_id = assessed.lowered.identity();
        let mut writer = CanonicalWriter::new("antecedent.assessed_bridge_robust.question.v1");
        writer
            .bytes(child_id.as_bytes())
            .text(&contract_id)
            .text("global_overlap_grid_discrepancy_envelope_v1");
        let query = writer.finish();
        let design = crate::planner::lowered::DesignShape::quoted(
            assessed.bridge.source.n_draws() as u64,
            2,
            true,
        );
        let scientific = ScientificProblem {
            runtime_query: None,
            identity_scope: ProgramIdentityScope::Semantic,
            target: ProblemTarget::QueryFunctional {
                kind: FunctionalKind::PolicyValue,
                outcome: None,
                query,
            },
            plan_id: Arc::from("assessed_bridge_discrepancy_robust.v1"),
            data: DataClassification::Tabular,
            graph_class: "assessed_bridge_discrepancy_envelope",
            query_variables: Arc::from(Vec::new()),
            source_digest: Some(*child_id.as_bytes()),
            support_coordinate: None,
            supported: false,
            support_status: None,
        };
        let evidence = EvidenceDecisionProgram {
            sources: Arc::from([EvidenceSourceRef {
                role: EvidenceRole::TransportSource,
                digest: Some(*child_id.as_bytes()),
            }]),
            composition: Composition::Chained { stages: 3 },
            decision: Some(DecisionProgram {
                carrier: CarrierDemand::IdentifiedSet,
                utility: DecisionProgram::utility_form(None),
                actions: contract.actions.len(),
                constraints: contract.constraints.len(),
                chance_threshold: contract
                    .constraints
                    .iter()
                    .map(|constraint| constraint.min_probability)
                    .fold(0.0_f64, f64::max),
                utility_unit: Some(Arc::from(contract.utility_units.as_str())),
                contract_identity: Some(Arc::from(contract_id.as_str())),
                information_value: None,
                scenario_source: Some(Arc::from("unmeasured_global_discrepancy_envelope_v1")),
            }),
            planning: None,
            chain: None,
        };
        let physical =
            PhysicalLayer {
                operators: Arc::from([
                    PhysicalOperator::declare(PhysicalEffect::Read).build().map_err(|_| {
                        AssessedBridgeRobustDecisionError::Invalid(
                            "robust bridge assessment read cannot be lowered",
                        )
                    })?,
                    PhysicalOperator::declare(PhysicalEffect::Transport)
                        .estimates(ByteEstimates::absent().with_output(
                            (assessed.bridge.source.n_draws() as u64).saturating_mul(16),
                        ))
                        .build()
                        .map_err(|_| {
                            AssessedBridgeRobustDecisionError::Invalid(
                                "robust bridge shift cannot be lowered",
                            )
                        })?,
                ]),
                design,
            };
        let lowered = Arc::new(
            StandaloneCompositionLoweredParts {
                cell: ProgramCell::AssessedBridgeRobustDecision,
                scientific,
                identification: IdentificationLayer::NonGraphical(Arc::new(
                    NonGraphicalIdentification::SharedEvidenceContract { contract: query },
                )),
                statistical: StatisticalProgram {
                    identifier: None,
                    estimator: None,
                    realization: Realization::DeclaredAssumptionEnvelope {
                        evaluator: Arc::from("assessed_bridge.global_discrepancy_envelope"),
                        draw_meaning: LawMeaning::Predictive,
                    },
                    models: Arc::from([]),
                    folds: None,
                    resampling: None,
                    posterior: None,
                    design,
                    operators: Arc::from([]),
                },
                evidence,
                physical,
                claim: ClaimDemand {
                    uncertainty: UncertaintyReading::AssumptionEnvelope,
                    kind: Some(ClaimKind::PolicyValue),
                },
            }
            .finish(),
        );
        Ok(CompiledAssessedBridgeRobustDecision { assessed, contract, lowered })
    }
}

fn discrepancy_robust_plan(
    assessed: &AssessedBridgeTransportDecisionResult,
    contract: &DecisionContract,
    ctx: &ExecutionContext,
) -> Result<ChainRobustDecisionPlan, AssessedBridgeRobustDecisionError> {
    let grid = &assessed.assessment.grid;
    let (Some(first), Some(last)) = (grid.first(), grid.last()) else {
        return Err(AssessedBridgeRobustDecisionError::Invalid("assessment grid is empty"));
    };
    let lower = grid.iter().map(|point| point.lower).fold(f64::INFINITY, f64::min);
    let upper = grid.iter().map(|point| point.upper).fold(f64::NEG_INFINITY, f64::max);
    if !lower.is_finite() || !upper.is_finite() || lower > upper {
        return Err(AssessedBridgeRobustDecisionError::Invalid(
            "assessed discrepancy envelope is invalid",
        ));
    }
    let bridged = assessed.bridge.bridge.bridged();
    let source = bridged.source();
    let mapped = bridged.distribution();
    let column = bridged.column();
    let width = source.quantities().len();
    if width == 0
        || column >= width
        || mapped.quantities().len() != width
        || source.n_draws() != mapped.n_draws()
    {
        return Err(AssessedBridgeRobustDecisionError::Invalid(
            "source and mapped bridge rows are not aligned",
        ));
    }
    let mut values = Vec::with_capacity(source.n_draws());
    for row in 0..source.n_draws() {
        let offset = row * width + column;
        let x = source.draws()[offset];
        let y = mapped.draws()[offset];
        if !x.is_finite()
            || !y.is_finite()
            || x < first.surrogate_effect
            || x > last.surrogate_effect
        {
            return Err(AssessedBridgeRobustDecisionError::Invalid(
                "a source draw leaves the assessed surrogate overlap grid",
            ));
        }
        values.push(y);
    }
    let target = &assessed.bridge.bridge.claim().contract.target.quantity;
    let draft = PropagationChain::draft(
        TableConstruction::JointDraws,
        ChainReading::AssumptionEnvelope,
        "target_terminal",
        vec![
            ChainSourceWire::draws(
                "source_mapped",
                LawMeaning::Predictive,
                bridged.alignment_identity(),
                &values,
            ),
            ChainSourceWire::interval("target_minus_source", lower, upper),
        ],
        vec![ChainStageWire::new(
            "target_terminal",
            StageKind::DerivedQuantity,
            &["source_mapped", "target_minus_source"],
            ChainOpWire::binary("sum"),
        )],
    )
    .with_output_quantity(ScientificQuantityWire::from(target));
    Ok(compile_chain_robust_decision_within_program(draft, contract.clone(), ctx)?)
}

impl CompiledProgramHandle for CompiledAssessedBridgeRobustDecision {
    fn program(&self) -> &Arc<LoweredProgram> {
        &self.lowered
    }
}

impl CompiledAssessedBridgeRobustDecision {
    /// Complete compiler program of the assessed discrepancy decision.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        &self.lowered
    }

    /// Inspect the bound graph, validation, mapping and utility before execution.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        CompiledProgramHandle::plan_view(self)
    }

    /// Refit validation, derive the predictive bridge, enclose every mapped
    /// row under the unmeasured discrepancy band and score robust utility.
    ///
    /// # Errors
    /// A child, support, chain or utility refusal.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<AssessedBridgeRobustDecisionResult, AssessedBridgeRobustDecisionError> {
        let publication = gate_program(ctx, self)
            .map_err(|refusal| AssessedBridgeRobustDecisionError::Invalid(refusal.message()))?;
        self.assessed.admit_as_input(ctx)?;
        let assessed = self.assessed.evaluate(ctx, BridgeReadout::Live)?;
        publication.finish_without_interval(
            self.evaluate(assessed, ctx, BridgeReadout::Live).map(|(result, _)| result),
        )
    }

    fn evaluate(
        &self,
        assessed: AssessedBridgeTransportDecisionResult,
        ctx: &ExecutionContext,
        readout: BridgeReadout,
    ) -> Result<
        (AssessedBridgeRobustDecisionResult, ChainRobustDecisionPlan),
        AssessedBridgeRobustDecisionError,
    > {
        let chain = discrepancy_robust_plan(&assessed, &self.contract, ctx)?;
        let robust = match readout {
            BridgeReadout::Live => chain.execute_for_composition(ctx)?,
            BridgeReadout::Replay => chain.execute_within_program(ctx)?,
        };
        Ok((
            AssessedBridgeRobustDecisionResult {
                assessed,
                robust,
                lowered_program_identity: self.lowered.identity(),
                calibration: readout.calibration(self),
            },
            chain,
        ))
    }

    /// Seal the child evidence and the independently replayable robust chain.
    ///
    /// # Errors
    /// Changed result, child or artifact encoding refusal.
    pub fn export(
        &self,
        result: &AssessedBridgeRobustDecisionResult,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, AssessedBridgeRobustDecisionError> {
        let _admission = gate_program(ctx, self)
            .map_err(|refusal| AssessedBridgeRobustDecisionError::Invalid(refusal.message()))?;
        self.assessed.admit_as_input(ctx)?;
        if result.lowered_program_identity != self.lowered.identity()
            || result.calibration != self.unit_calibration()
        {
            return Err(AssessedBridgeRobustDecisionError::Invalid(
                "assessed robust decision belongs to another program or standing",
            ));
        }
        let assessed = self.assessed.evaluate(ctx, BridgeReadout::Live)?;
        let (live, robust_plan) = self.evaluate(assessed, ctx, BridgeReadout::Live)?;
        if !assessed_decisions_match(&result.assessed, &live.assessed)
            || result.robust != live.robust
        {
            return Err(AssessedBridgeRobustDecisionError::Invalid(
                "assessed robust decision differs on replay",
            ));
        }
        let contract = DecisionContractArtifact::new(self.contract.clone())?;
        let wire = AssessedBridgeRobustWire {
            version: 1,
            required_feature: ASSESSED_ROBUST_FEATURE.into(),
            program_identity: *self.lowered.identity().as_bytes(),
            assessment_identity: *self.assessed.assessment.lowered().identity().as_bytes(),
            assessment_artifact: self
                .assessed
                .assessment
                .export_within_program(&live.assessed.assessment, ctx)
                .map_err(AssessedBridgeTransportDecisionError::from)?,
            bridge_identity: *self.assessed.bridge.lowered().identity().as_bytes(),
            bridge_artifact: self
                .assessed
                .bridge
                .export_inside_program(&live.assessed.bridge, artifact_id, ctx)
                .map_err(AssessedBridgeTransportDecisionError::from)?,
            robust_contract_identity: contract.identity().into(),
            robust_contract_artifact: contract.to_bytes(artifact_id)?,
            robust_identity: *robust_plan.lowered().identity().as_bytes(),
            robust_artifact: robust_plan.export(&live.robust, artifact_id)?,
        };
        let bytes = antecedent_io::to_cbor(&wire)?;
        if bytes.len() > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) {
            return Err(AssessedBridgeRobustDecisionError::Invalid(
                "assessed robust artifact exceeds its bound",
            ));
        }
        Ok(antecedent_io_core::compiled_study::export_family_artifact(
            ASSESSED_ROBUST_FEATURE,
            &[&self.lowered.identity().to_hex()],
            bytes,
        )?)
    }
}

/// Recompile the validation and bridge children, regenerate the discrepancy
/// envelope and independently replay robust utility under a retained identity.
///
/// # Errors
/// A foreign feature, changed child, support domain, contract or result.
pub fn consume_assessed_bridge_robust_decision(
    bytes: &[u8],
    expected_program: SemanticDigest,
    ctx: &ExecutionContext,
) -> Result<AssessedBridgeRobustDecisionResult, AssessedBridgeRobustDecisionError> {
    let family = family_container::unseal_io(bytes, ASSESSED_ROBUST_FEATURE)?;
    let bytes = family.as_slice();
    if bytes.len() > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) {
        return Err(AssessedBridgeRobustDecisionError::Invalid(
            "assessed robust artifact exceeds its bound",
        ));
    }
    let wire: AssessedBridgeRobustWire = antecedent_io::from_cbor(bytes)?;
    if wire.version != 1
        || wire.required_feature != ASSESSED_ROBUST_FEATURE
        || wire.program_identity != *expected_program.as_bytes()
    {
        return Err(AssessedBridgeRobustDecisionError::Invalid(
            "assessed robust feature or identity differs",
        ));
    }
    let (assessment, assessed) = recompile_bridge_transport_premise_assessment(
        &wire.assessment_artifact,
        SemanticDigest::from_bytes(wire.assessment_identity),
        ctx,
    )
    .map_err(AssessedBridgeTransportDecisionError::from)?;
    let (bridge, bridged) = recompile_bridge_transport_decision(
        &wire.bridge_artifact,
        SemanticDigest::from_bytes(wire.bridge_identity),
        ctx,
    )
    .map_err(AssessedBridgeTransportDecisionError::from)?;
    let contract = DecisionContractArtifact::from_bytes(
        &wire.robust_contract_artifact,
        &wire.robust_contract_identity,
    )?;
    let child = CompiledAssessedBridgeTransportDecision::compile(assessment, bridge)?;
    let assessed = child.assemble(assessed, bridged);
    let plan = CompiledAssessedBridgeRobustDecision::compile(child, contract.contract().clone())?;
    if plan.lowered().identity() != expected_program {
        return Err(AssessedBridgeRobustDecisionError::Invalid("assessed robust compiler changed"));
    }
    let scoped = ctx.enter_lowered_dispatch(expected_program);
    let (live, _) = plan.evaluate(assessed, &scoped, BridgeReadout::Replay)?;
    if live.robust.lowered_program_identity != SemanticDigest::from_bytes(wire.robust_identity) {
        return Err(AssessedBridgeRobustDecisionError::Invalid(
            "assessed robust child result changed",
        ));
    }
    let replay = consume_chain_robust_decision_within_program(
        &wire.robust_artifact,
        live.robust.lowered_program_identity,
        &scoped,
    )?;
    if replay != live.robust {
        return Err(AssessedBridgeRobustDecisionError::Invalid(
            "assessed robust utility changed on replay",
        ));
    }
    Ok(live)
}

/// Scientific premises for the independent target-line posterior predictive route.
/// Target trial outcomes follow a linear normal model with independent,
/// homoscedastic residuals conditional on the observed surrogate effects. The
/// target coefficients and variance use the reference prior proportional to
/// inverse variance; a singular or zero-residual fit is refused.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BridgeTargetPosteriorPremises {
    /// Identity of the independently collected target validation design.
    pub validation_design: String,
    /// Target trial pairs are independent of the entire source predictive schedule.
    pub target_validation_independent: bool,
    /// The original source predictive innovation and its source-row dependence
    /// transfer to the target population, independently of the target line fit.
    pub source_innovation_transfers: bool,
}

/// Compiled target-line posterior predictive bridge and expected-regret decision.
#[derive(Clone, Debug)]
pub struct CompiledAssessedBridgePosteriorDecision {
    assessed: CompiledAssessedBridgeTransportDecision,
    premises: BridgeTargetPosteriorPremises,
    seed: u64,
    lowered: Arc<LoweredProgram>,
}

/// Joint target-posterior predictive law and decision; reliability is unmeasured.
#[derive(Clone, Debug)]
pub struct AssessedBridgePosteriorDecisionResult {
    /// Original assessment and bridge, including the retained source innovation.
    pub assessed: AssessedBridgeTransportDecisionResult,
    /// Predictive chain and nonlinear expected-regret decision.
    pub decision: ChainDecisionResult,
    /// Full outer program identity.
    pub lowered_program_identity: SemanticDigest,
    /// Calibration state of the route's evidence unit.
    pub calibration: &'static str,
}

impl AssessedBridgePosteriorDecisionResult {
    /// What the measurement records say about the products of the unit the route runs under,
    /// `structural.assessed_bridge_posterior_decision`.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::STRUCTURAL_ASSESSED_BRIDGE_POSTERIOR_DECISION,
        )
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct AssessedBridgePosteriorWire {
    version: u32,
    feature: String,
    program_identity: [u8; 32],
    seed: u64,
    premises: BridgeTargetPosteriorPremises,
    assessed_identity: [u8; 32],
    assessed_artifact: Vec<u8>,
    chain_identity: [u8; 32],
    chain_artifact: Vec<u8>,
}

/// Compile this bridge operation for callers using the original function.
///
/// # Errors
/// As [`CompiledAssessedBridgePosteriorDecision::compile`].
#[deprecated(
    since = "3.2.0",
    note = "Use CompiledAssessedBridgePosteriorDecision::compile. Scheduled for removal in 4.0."
)]
pub fn compile_assessed_bridge_posterior_decision(
    assessed: CompiledAssessedBridgeTransportDecision,
    premises: BridgeTargetPosteriorPremises,
    ctx: &ExecutionContext,
) -> Result<CompiledAssessedBridgePosteriorDecision, AssessedBridgeRobustDecisionError> {
    CompiledAssessedBridgePosteriorDecision::compile(assessed, premises, ctx)
}

impl CompiledAssessedBridgePosteriorDecision {
    /// Compile a matched bridge with an independent normal target-line posterior.
    /// Expected regret is evaluated under the posterior predictive distribution;
    /// no sampling distribution is promoted to a posterior or outcome law.
    ///
    /// # Errors
    /// Missing premises, incompatible criterion, or lowering refusal.
    #[allow(
        clippy::too_many_lines,
        reason = "keeps the identifying premises with the posterior program they authorize"
    )]
    pub fn compile(
        assessed: CompiledAssessedBridgeTransportDecision,
        premises: BridgeTargetPosteriorPremises,
        ctx: &ExecutionContext,
    ) -> Result<CompiledAssessedBridgePosteriorDecision, AssessedBridgeRobustDecisionError> {
        if premises.validation_design.trim().is_empty()
            || !premises.target_validation_independent
            || !premises.source_innovation_transfers
            || !matches!(assessed.bridge.decision.criterion, DecisionCriterion::ExpectedRegret)
        {
            return Err(AssessedBridgeRobustDecisionError::Invalid(
                "independent target validation, transferred innovation and expected-regret criterion are required",
            ));
        }
        let seed = ctx.rng.master_seed();
        let child = assessed.lowered.identity();
        let mut writer =
            CanonicalWriter::new("antecedent.assessed_bridge.target_posterior.question.v1");
        writer
            .bytes(child.as_bytes())
            .bytes(&antecedent_io::to_cbor(&premises)?)
            .word(seed)
            .text("normal_line_reference_prior_variance_inverse_v1");
        let query = writer.finish();
        let mut scientific = assessed.lowered.scientific().clone();
        scientific.target = ProblemTarget::QueryFunctional {
            kind: FunctionalKind::PolicyValue,
            outcome: None,
            query,
        };
        scientific.plan_id = Arc::from("assessed_bridge_target_posterior_decision.v1");
        scientific.graph_class = "independent_target_normal_trial_posterior";
        let identification = IdentificationLayer::NonGraphical(Arc::new(
            NonGraphicalIdentification::SharedEvidenceContract { contract: query },
        ));
        let mut evidence = assessed.lowered.evidence().clone();
        let mut sources = evidence.sources.to_vec();
        sources.push(EvidenceSourceRef {
            role: EvidenceRole::ChainSource,
            digest: Some(*child.as_bytes()),
        });
        evidence.sources = Arc::from(sources);
        let mut operators = assessed.lowered.physical().operators().to_vec();
        operators.push(PhysicalOperator::declare(PhysicalEffect::Fit).build().map_err(|_| {
            AssessedBridgeRobustDecisionError::Invalid("target posterior cannot be lowered")
        })?);
        let mut statistical = assessed.lowered.statistical().clone();
        statistical.realization = Realization::NestedFit {
            producer_program: child,
            method: Arc::from(
                "independent_target_normal_reference_posterior_retained_source_innovation_v1",
            ),
            law: NestedFitLaw::Predictive,
        };
        let mut models = statistical.models.to_vec();
        models.push(ModelSlot {
            role: ModelRole::Outcome,
            family: Arc::from("target_normal_linear_fixed_design_reference_variance_inverse"),
            inputs: Arc::from([]),
            output: None,
        });
        statistical.models = Arc::from(models);
        let prior = antecedent_core::Prior::new("target_line_reference_prior_inverse_variance")
            .map_err(|_| {
                AssessedBridgeRobustDecisionError::Invalid(
                    "target posterior prior identity is invalid",
                )
            })?;
        let active_draws = assessed
            .bridge
            .source
            .metadata()
            .weights
            .as_ref()
            .map_or(assessed.bridge.source.n_draws(), |weights| {
                weights.iter().filter(|weight| **weight > 0.0).count()
            });
        if active_draws < 2 {
            return Err(AssessedBridgeRobustDecisionError::Invalid(
                "target posterior needs at least two positive-mass source rows",
            ));
        }
        statistical.posterior = Some(PosteriorPlan {
            algorithm: PosteriorAlgorithm::Conjugate,
            draws: active_draws,
            prior,
        });
        let lowered = Arc::new(
            StandaloneCompositionLoweredParts {
                cell: ProgramCell::AssessedBridgePosteriorDecision,
                scientific,
                identification,
                statistical,
                evidence,
                physical: PhysicalLayer {
                    operators: Arc::from(operators),
                    design: assessed.lowered.physical().design(),
                },
                claim: ClaimDemand {
                    uncertainty: UncertaintyReading::Posterior,
                    kind: Some(ClaimKind::PolicyValue),
                },
            }
            .finish(),
        );
        Ok(CompiledAssessedBridgePosteriorDecision { assessed, premises, seed, lowered })
    }
}

impl CompiledProgramHandle for CompiledAssessedBridgePosteriorDecision {
    fn program(&self) -> &Arc<LoweredProgram> {
        &self.lowered
    }
}

impl CompiledAssessedBridgePosteriorDecision {
    /// Outer compiler identity, including posterior prior and dependence premises.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        &self.lowered
    }
    /// Inspect all retained layers before posterior sampling.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        CompiledProgramHandle::plan_view(self)
    }

    #[allow(clippy::too_many_lines, reason = "the steps read in order in one place")]
    fn posterior_plan(
        &self,
        result: &AssessedBridgeTransportDecisionResult,
        ctx: &ExecutionContext,
    ) -> Result<
        super::propagation_chain_decision::ChainDecisionPlan,
        AssessedBridgeRobustDecisionError,
    > {
        let bridged = result.bridge.bridge.bridged();
        let all_source = bridged.source_column();
        let all_residuals = bridged
            .affine_columns()
            .and_then(|columns| columns.residuals.as_ref())
            .ok_or(AssessedBridgeRobustDecisionError::Invalid(
                "source predictive innovation is absent",
            ))?;
        if all_source.len() != all_residuals.len() {
            return Err(AssessedBridgeRobustDecisionError::Invalid(
                "source rows and innovations differ",
            ));
        }
        let source_weights = bridged.source().metadata().weights.as_ref();
        if source_weights.is_some_and(|weights| weights.len() != all_source.len()) {
            return Err(AssessedBridgeRobustDecisionError::Invalid(
                "source weights and rows differ",
            ));
        }
        let mut source = Vec::with_capacity(all_source.len());
        let mut residuals = Vec::with_capacity(all_residuals.len());
        let mut log_weights = Vec::new();
        for (index, (&value, &innovation)) in all_source.iter().zip(all_residuals).enumerate() {
            let weight = source_weights.map_or(1.0, |weights| weights[index]);
            if !weight.is_finite() || weight < 0.0 {
                return Err(AssessedBridgeRobustDecisionError::Invalid(
                    "source weights are invalid",
                ));
            }
            if weight > 0.0 {
                source.push(value);
                residuals.push(innovation);
                if source_weights.is_some() {
                    log_weights.push(weight.ln());
                }
            }
        }
        if source.len() < 2 {
            return Err(AssessedBridgeRobustDecisionError::Invalid(
                "target posterior needs at least two positive-mass source rows",
            ));
        }
        let first = result
            .assessment
            .grid
            .first()
            .ok_or(AssessedBridgeRobustDecisionError::Invalid("validation grid absent"))?
            .surrogate_effect;
        let last = result
            .assessment
            .grid
            .last()
            .ok_or(AssessedBridgeRobustDecisionError::Invalid("validation grid absent"))?
            .surrogate_effect;
        if source.iter().any(|x| !x.is_finite() || *x < first || *x > last) {
            return Err(AssessedBridgeRobustDecisionError::Invalid(
                "source draws leave validation overlap",
            ));
        }
        let mut writer =
            CanonicalWriter::new("antecedent.assessed_bridge.target_posterior.seed.v1");
        writer.bytes(self.lowered.identity().as_bytes()).word(self.seed);
        let digest = writer.finish();
        let mut seed_bytes = [0u8; 8];
        seed_bytes.copy_from_slice(&digest[..8]);
        let target = self
            .assessed
            .assessment
            .target_line_posterior(source.len(), u64::from_le_bytes(seed_bytes), ctx)
            .map_err(AssessedBridgeTransportDecisionError::from)?;
        let intercept: Vec<_> = target.iter().map(|draw| draw.intercept).collect();
        let slope: Vec<_> = target.iter().map(|draw| draw.slope).collect();
        let alignment = format!("target-posterior:{}", self.lowered.identity().to_hex());
        let mut draft = PropagationChain::draft(
            TableConstruction::JointDraws,
            ChainReading::Predictive,
            "target_terminal",
            vec![
                ChainSourceWire::draws("source", LawMeaning::Predictive, &alignment, &source)
                    .with_factor(SharedFactorKind::Model, "retained_source_predictive_pair"),
                ChainSourceWire::draws("target_slope", LawMeaning::Posterior, &alignment, &slope)
                    .with_factor(SharedFactorKind::Parameter, "independent_target_line_posterior"),
                ChainSourceWire::draws(
                    "target_intercept",
                    LawMeaning::Posterior,
                    &alignment,
                    &intercept,
                )
                .with_factor(SharedFactorKind::Parameter, "independent_target_line_posterior"),
                ChainSourceWire::draws(
                    "source_innovation",
                    LawMeaning::Innovation,
                    &alignment,
                    &residuals,
                )
                .with_factor(SharedFactorKind::Model, "retained_source_predictive_pair"),
            ],
            vec![ChainStageWire::new(
                "target_terminal",
                StageKind::PredictiveMapping,
                &["source", "target_slope", "target_intercept", "source_innovation"],
                ChainOpWire::expression(vec![
                    ChainExprTermWire::input(0),
                    ChainExprTermWire::input(1),
                    ChainExprTermWire::Multiply,
                    ChainExprTermWire::input(2),
                    ChainExprTermWire::Add,
                    ChainExprTermWire::input(3),
                    ChainExprTermWire::Add,
                ]),
            )],
        )
        .with_output_quantity(ScientificQuantityWire::from(
            &self.assessed.bridge.bridge.contract().target.quantity,
        ));
        if source_weights.is_some() {
            draft.changes.push(ChainChangeWire::reweight("source", &log_weights));
        }
        Ok(compile_chain_decision_within_program(
            draft,
            self.assessed.bridge.decision.clone(),
            ctx,
        )?)
    }

    /// Fit target posterior and evaluate nonlinear utility on aligned predictive rows.
    ///
    /// # Errors
    /// Changed seed, improper posterior, unsupported overlap or nested refusal.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<AssessedBridgePosteriorDecisionResult, AssessedBridgeRobustDecisionError> {
        let publication = gate_program(ctx, self)
            .map_err(|refusal| AssessedBridgeRobustDecisionError::Invalid(refusal.message()))?;
        publication.finish(self.evaluate_live(ctx).map(|(result, _)| result))
    }

    fn evaluate_live(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<
        (AssessedBridgePosteriorDecisionResult, ChainDecisionPlan),
        AssessedBridgeRobustDecisionError,
    > {
        if ctx.rng.master_seed() != self.seed {
            return Err(AssessedBridgeRobustDecisionError::Invalid(
                "target posterior seed changed",
            ));
        }
        self.assessed.admit_as_input(ctx)?;
        let assessed = self.assessed.evaluate(ctx, BridgeReadout::Live)?;
        self.evaluate(assessed, ctx, BridgeReadout::Live)
    }

    fn evaluate(
        &self,
        assessed: AssessedBridgeTransportDecisionResult,
        ctx: &ExecutionContext,
        readout: BridgeReadout,
    ) -> Result<
        (AssessedBridgePosteriorDecisionResult, ChainDecisionPlan),
        AssessedBridgeRobustDecisionError,
    > {
        let chain = self.posterior_plan(&assessed, ctx)?;
        let mut decision = match readout {
            BridgeReadout::Live => chain.execute_for_composition(ctx)?,
            BridgeReadout::Replay => chain.execute_within_program(ctx)?,
        };
        self.stamp_decision_unit(&mut decision.decision);
        Ok((
            AssessedBridgePosteriorDecisionResult {
                assessed,
                decision,
                lowered_program_identity: self.lowered.identity(),
                calibration: readout.calibration(self),
            },
            chain,
        ))
    }

    /// Seal source-bound child artifacts and the posterior predictive decision.
    ///
    /// # Errors
    /// Changed result, failed replay or oversized artifact.
    pub fn export(
        &self,
        result: &AssessedBridgePosteriorDecisionResult,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, AssessedBridgeRobustDecisionError> {
        let _admission = gate_program(ctx, self)
            .map_err(|refusal| AssessedBridgeRobustDecisionError::Invalid(refusal.message()))?;
        if result.lowered_program_identity != self.lowered.identity()
            || result.calibration != self.unit_calibration()
        {
            return Err(AssessedBridgeRobustDecisionError::Invalid(
                "target posterior decision belongs to another program or standing",
            ));
        }
        let (live, chain) = self.evaluate_live(ctx)?;
        if !assessed_decisions_match(&result.assessed, &live.assessed)
            || result.decision.lowered_program_identity != live.decision.lowered_program_identity
            || result.decision.chain.identity() != live.decision.chain.identity()
            || result.decision.decision != live.decision.decision
        {
            return Err(AssessedBridgeRobustDecisionError::Invalid(
                "target posterior decision differs on replay",
            ));
        }
        let bytes = antecedent_io::to_cbor(&AssessedBridgePosteriorWire {
            version: 1,
            feature: ASSESSED_POSTERIOR_FEATURE.into(),
            seed: self.seed,
            program_identity: *self.lowered.identity().as_bytes(),
            premises: self.premises.clone(),
            assessed_identity: *self.assessed.lowered.identity().as_bytes(),
            assessed_artifact: self.assessed.export_inside_program(
                &live.assessed,
                artifact_id,
                ctx,
            )?,
            chain_identity: *chain.lowered().identity().as_bytes(),
            chain_artifact: chain.export(&live.decision, artifact_id)?,
        })?;
        if bytes.len() > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) {
            return Err(AssessedBridgeRobustDecisionError::Invalid(
                "target posterior artifact exceeds its bound",
            ));
        }
        Ok(antecedent_io_core::compiled_study::export_family_artifact(
            ASSESSED_POSTERIOR_FEATURE,
            &[&self.lowered.identity().to_hex()],
            bytes,
        )?)
    }
}

/// Independently recompile the raw validation and bridge children, then refit
/// the target posterior and replay the complete predictive decision.
///
/// # Errors
/// Changed feature, seed, child, compiled identity, posterior or decision.
pub fn consume_assessed_bridge_posterior_decision(
    bytes: &[u8],
    expected: SemanticDigest,
    ctx: &ExecutionContext,
) -> Result<AssessedBridgePosteriorDecisionResult, AssessedBridgeRobustDecisionError> {
    let family = family_container::unseal_io(bytes, ASSESSED_POSTERIOR_FEATURE)?;
    let bytes = family.as_slice();
    if bytes.len() > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) {
        return Err(AssessedBridgeRobustDecisionError::Invalid(
            "target posterior artifact exceeds its bound",
        ));
    }
    let wire: AssessedBridgePosteriorWire = antecedent_io::from_cbor(bytes)?;
    if wire.version != 1
        || wire.feature != ASSESSED_POSTERIOR_FEATURE
        || wire.program_identity != *expected.as_bytes()
        || wire.seed != ctx.rng.master_seed()
    {
        return Err(AssessedBridgeRobustDecisionError::Invalid(
            "target posterior feature, seed or identity differs",
        ));
    }
    let (assessed, original) = recompile_assessed_bridge_transport_decision(
        &wire.assessed_artifact,
        SemanticDigest::from_bytes(wire.assessed_identity),
        ctx,
    )?;
    let plan = CompiledAssessedBridgePosteriorDecision::compile(assessed, wire.premises, ctx)?;
    if plan.lowered.identity() != expected {
        return Err(AssessedBridgeRobustDecisionError::Invalid(
            "target posterior compiler differs",
        ));
    }
    let scoped = ctx.enter_lowered_dispatch(expected);
    let (live, _) = plan.evaluate(original, &scoped, BridgeReadout::Replay)?;
    if live.decision.lowered_program_identity != SemanticDigest::from_bytes(wire.chain_identity) {
        return Err(AssessedBridgeRobustDecisionError::Invalid("target posterior children differ"));
    }
    let replay = consume_chain_decision_within_program(
        &wire.chain_artifact,
        live.decision.lowered_program_identity,
        &scoped,
    )?;
    if replay.chain.identity() != live.decision.chain.identity()
        || replay.decision != live.decision.decision
    {
        return Err(AssessedBridgeRobustDecisionError::Invalid("target posterior utility differs"));
    }
    Ok(live)
}

/// A prospective exact full-route calibration coordinate, not an earned record.
pub struct AssessedBridgePosteriorCalibrationCandidate {
    /// Complete posterior predictive decision execution.
    pub result: AssessedBridgePosteriorDecisionResult,
    /// Source-bound method and validation-premise coordinate.
    pub basis: antecedent_core::CalibrationBasis,
}

impl CompiledAssessedBridgePosteriorDecision {
    /// Form a prospective unmeasured reliability candidate.
    ///
    /// # Errors
    /// Full-route execution failure.
    pub fn calibration_candidate(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<AssessedBridgePosteriorCalibrationCandidate, AssessedBridgeRobustDecisionError>
    {
        let publication = gate_program(ctx, self)
            .map_err(|refusal| AssessedBridgeRobustDecisionError::Invalid(refusal.message()))?;
        let (result, _) = self.evaluate_live(ctx)?;
        let active_draws =
            self.lowered.statistical().posterior.as_ref().map_or(0, PosteriorPlan::draws);
        // The assessed program identity also binds the trials, so the key takes
        // only the assessment's construction and the decision contract; the
        // target trial count is the record's scope.
        let mut construction = CanonicalWriter::new(
            "antecedent.assessed_bridge_posterior_decision.calibration_construction.v1",
        );
        construction
            .bytes(self.assessed.assessment.calibration_construction().as_bytes())
            .text(&self.assessed.bridge.decision.identity()?);
        let functional = format!(
            "predictive_expected_regret:construction={}:design={}:source_draws={}:active_draws={}",
            SemanticDigest::from_bytes(construction.finish()).to_hex(),
            self.premises.validation_design,
            self.assessed.bridge.source.n_draws(),
            active_draws,
        );
        let basis = antecedent_core::CalibrationBasis::new(
            [
                "PolicyValue",
                "independent_target_validation",
                "fixed",
                "tabular",
                "Bayesian",
                "assessed_bridge_target_posterior_decision_v1",
                "none",
                "joint_normal_line_reference_posterior",
                "independent_target_transferred_source_innovation",
                "reference_variance_inverse",
                functional.as_str(),
            ]
            .map(Arc::from),
            0.95,
            Arc::from("point"),
            self.assessed.assessment.target_trial_count() as u64,
            None,
            None,
            0.0,
        )
        .with_validation("none");
        publication.finish(Ok(AssessedBridgePosteriorCalibrationCandidate { result, basis }))
    }
}

#[cfg(test)]
mod reference_tests {
    //! The bridge transport decisions against numbers written from the definitions: the known
    //! map of the source draws, the least-squares lines and Wald bands of the validation trials
    //! (hand-written ordinary least squares, never the route's fit), and a planted shift.
    use super::*;
    use antecedent_contract::bridge::{
        AssumptionKind, BridgeAssumption, BridgeEndpoint, BridgeKind, BridgeMapping, BridgeScope,
        QuantityClass, SourceMappingDependence, TransportabilityPremise, TrialEffectPair,
        TrialLevelValidation,
    };
    use antecedent_contract::{QuantityRole, ScientificQuantity};
    use antecedent_design::decision_contract::{
        ActionKind, DecisionAction, StructuralPolicy, UtilityExpr,
    };
    use antecedent_design::decision_eval::Verdict;
    use antecedent_io::distribution_artifact::{
        DistributionCalibration, DistributionIdentity, DistributionMetadata,
        DistributionProvenance, DistributionTrust, DrawAlignment,
    };
    use antecedent_stats::normal_ppf;
    use antecedent_stats::result_law::LawEvidence;

    use super::super::bridge_transport_premise_assessment::BridgeTransportPremiseAssessmentRequest;

    const ROWS: usize = 64;

    #[cfg(feature = "evidence-trace")]
    fn successful_publications() -> Option<Vec<String>> {
        let path = std::env::var_os(crate::support::TRACE_ENV)?;
        let thread = std::thread::current();
        let test = thread.name().expect("named Rust test");
        Some(
            std::fs::read_to_string(path)
                .unwrap_or_default()
                .lines()
                .filter_map(|line| {
                    let mut fields = line.split('\t');
                    let kind = fields.next()?;
                    if fields.nth(1)? != test {
                        return None;
                    }
                    match kind {
                        "route" => fields.next().map(str::to_owned),
                        "unit-return" => fields.nth(1).map(str::to_owned),
                        _ => None,
                    }
                })
                .collect(),
        )
    }

    fn quantity(variable: &str, units: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: variable.into(),
            variable_name: variable.into(),
            role: QuantityRole::Outcome,
            units: units.into(),
            population_id: "adults".into(),
            regime_id: "do(t=1)".into(),
            horizon: 0,
            functional_id: "average_effect".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }
    }

    /// Aligned predictive draws of a biomarker (returned as well, as the oracle's input) and a
    /// cost.
    fn draws(mean: f64, sd: f64) -> (DistributionArtifact, Vec<f64>) {
        let quantities = [quantity("trial:biomarker", "mmol_per_l"), quantity("trial:cost", "usd")];
        let identity = DistributionIdentity::new(
            DistributionMeaningWire::PosteriorPredictive,
            &quantities,
            DrawAlignment::Joint,
            DistributionProvenance {
                source_id: "study-1".into(),
                provider_id: "posterior.provider".into(),
                rng_id: "seed:11".into(),
                snapshot_id: "snapshot-1".into(),
                causal_contract_id: "contract-1".into(),
            },
        )
        .unwrap();
        let source: Vec<f64> =
            (0..ROWS).map(|i| mean + sd * normal_ppf((i as f64 + 0.5) / ROWS as f64)).collect();
        let mut table = Vec::with_capacity(2 * ROWS);
        for (i, x) in source.iter().enumerate() {
            table.push(*x);
            table.push(
                0.2 + 0.3 * normal_ppf(((i * 487) % ROWS) as f64 / ROWS as f64 + 0.5 / ROWS as f64),
            );
        }
        // A declared quantile grid. It was not fitted on a ledger row.
        let artifact = DistributionArtifact::new(
            DistributionMetadata {
                version: 1,
                identity,
                axes: ["draw".into(), "quantity".into()],
                shape: [ROWS, 2],
                weights: None,
                supported: None,
                calibration: DistributionCalibration::NotMeasured,
                trust: DistributionTrust::Unverified,
                legacy_posterior: None,
                legacy_bindings: None,
            },
            table,
        )
        .unwrap()
        .with_evidence(LawEvidence::none());
        assert_eq!(artifact.evidence(), &LawEvidence::none());
        (artifact, source)
    }

    fn premise() -> TransportabilityPremise {
        TransportabilityPremise {
            id: "validation-to-target".into(),
            statement: "the trial-level surrogate relation holds in the target population".into(),
            established_in: BridgeScope {
                population_id: "validation-adults".into(),
                regime_id: "do(t=1)".into(),
            },
            applies_to: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
            evidence: Some("independent-target-validation".into()),
        }
    }

    fn bridge(
        mapping: BridgeMapping,
        dependence: Option<SourceMappingDependence>,
        transport: Option<TransportabilityPremise>,
    ) -> BridgeContract {
        let scope = transport.as_ref().map_or_else(
            || BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
            |declared| declared.established_in.clone(),
        );
        BridgeContract {
            kind: BridgeKind::SurrogateTerminalOutcome,
            source: BridgeEndpoint {
                quantity: quantity("trial:biomarker", "mmol_per_l"),
                class: QuantityClass::SurrogateEndpoint,
            },
            target: BridgeEndpoint {
                quantity: quantity("trial:survival", "log_hazard"),
                class: QuantityClass::TerminalOutcome,
            },
            source_value: ValueKind::PredictiveLaw,
            target_value: ValueKind::PredictiveLaw,
            evidence_scope: scope,
            mapping,
            assumptions: vec![BridgeAssumption {
                id: "validation".into(),
                kind: AssumptionKind::SurrogateValidation,
                statement: "the surrogate is validated at the trial level".into(),
                evidence: Some("meta-analysis:ckd-2024".into()),
            }],
            transport,
            mapping_uncertainty: None,
            source_dependence: dependence,
            estimand_bridge: None,
        }
    }

    fn choice(criterion: DecisionCriterion) -> DecisionContract {
        let outcome = quantity("trial:survival", "log_hazard");
        DecisionContract {
            actions: vec![
                DecisionAction {
                    id: "use-bridge".into(),
                    kind: ActionKind::External,
                    inputs: vec![outcome.clone()],
                    utility: UtilityExpr::Input(0),
                },
                DecisionAction {
                    id: "risk-sensitive".into(),
                    kind: ActionKind::External,
                    inputs: vec![outcome],
                    utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(0)),
                },
            ],
            utility_units: "score".into(),
            criterion,
            constraints: Vec::new(),
            target_population: "adults".into(),
            horizon: 0,
            structural_policy: StructuralPolicy::RequireInvariantBestAction,
        }
    }

    fn trial_pairs(offset: f64) -> Vec<(f64, f64)> {
        (0..20)
            .map(|i| {
                let x = -1.0 + 2.0 * f64::from(i) / 19.0;
                (x, 0.5 + 2.0 * x + offset + if i % 2 == 0 { 0.01 } else { -0.01 })
            })
            .collect()
    }

    fn validation(offset: f64) -> TrialLevelValidation {
        TrialLevelValidation {
            trials: trial_pairs(offset)
                .into_iter()
                .map(|(surrogate_effect, terminal_effect)| TrialEffectPair {
                    surrogate_effect,
                    terminal_effect,
                })
                .collect(),
            min_trials: 3,
            min_r_squared: 0.0,
        }
    }

    /// Ordinary least squares by the textbook formulas: intercept, slope, mean of x, `Sxx` and
    /// the residual variance `rss / (n - 2)`.
    fn ols(pairs: &[(f64, f64)]) -> (f64, f64, f64, f64, f64) {
        let n = pairs.len() as f64;
        let mx = pairs.iter().map(|p| p.0).sum::<f64>() / n;
        let my = pairs.iter().map(|p| p.1).sum::<f64>() / n;
        let sxx = pairs.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
        let sxy = pairs.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>();
        let slope = sxy / sxx;
        let intercept = my - slope * mx;
        let rss = pairs.iter().map(|p| (p.1 - intercept - slope * p.0).powi(2)).sum::<f64>();
        (intercept, slope, mx, sxx, rss / (n - 2.0))
    }

    /// `(x, difference, standard error, lower, upper)` of the Bonferroni Wald bands of the
    /// target line minus the source line at each grid point.
    fn bands(source: f64, target: f64, grid: &[f64]) -> Vec<(f64, f64, f64, f64, f64)> {
        let (source, target) = (ols(&trial_pairs(source)), ols(&trial_pairs(target)));
        let z = normal_ppf(1.0 - 0.05 / (2.0 * grid.len() as f64));
        let variance = |fit: &(f64, f64, f64, f64, f64), x: f64| {
            fit.4 * (1.0 / 20.0 + (x - fit.2).powi(2) / fit.3)
        };
        grid.iter()
            .map(|&x| {
                let difference = (target.0 + target.1 * x) - (source.0 + source.1 * x);
                let se = (variance(&source, x) + variance(&target, x)).sqrt();
                (x, difference, se, difference - z * se, difference + z * se)
            })
            .collect()
    }

    fn assessment_request(
        source_offset: f64,
        target_offset: f64,
    ) -> BridgeTransportPremiseAssessmentRequest {
        BridgeTransportPremiseAssessmentRequest {
            premise: premise(),
            source: validation(source_offset),
            target: validation(target_offset),
            source_trial_ids: (0..20).map(|i| format!("source-trial-{i}")).collect(),
            target_trial_ids: (0..20).map(|i| format!("target-trial-{i}")).collect(),
            surrogate_grid: vec![-0.8, 0.0, 0.8],
            equivalence_margin: 0.2,
        }
    }

    fn mean(values: &[f64]) -> f64 {
        values.iter().sum::<f64>() / values.len() as f64
    }

    /// A 0.5 + 2x affine bridge maps 64 known source draws; the linear and squared utilities equal
    /// the mean and second moment of the known mapped column computed in the test, and the sealed
    /// decision replays.
    #[test]
    fn an_affine_bridge_decision_scores_the_known_map_of_the_source_draws() {
        let (source, x) = draws(1.0, 0.3);
        let mapped: Vec<f64> = x.iter().map(|v| 0.5 + 2.0 * v).collect();
        let declaration =
            bridge(BridgeMapping::Affine { intercept: 0.5, slope: 2.0 }, None, Some(premise()));
        let ctx = ExecutionContext::for_tests(31);
        let plan = CompiledBridgeTransportDecision::compile(
            declaration,
            source,
            9,
            choice(DecisionCriterion::PosteriorExpectedUtility),
        )
        .unwrap();
        #[cfg(feature = "evidence-trace")]
        let before = successful_publications();
        let result = plan.execute(&ctx).unwrap();
        #[cfg(feature = "evidence-trace")]
        let after = successful_publications();
        #[cfg(feature = "evidence-trace")]
        if let (Some(before), Some(after)) = (&before, &after) {
            assert_eq!(&after[before.len()..], &["BridgeTransportDecision"]);
        }
        let actions = &result.decision.decision.actions;
        let utility = |id: &str| actions.iter().find(|a| a.id == id).unwrap().expected_utility;
        // A linear utility scores the mean of the mapped draws, a squared utility their second
        // moment (never the square of the mean); both follow from the declared map alone.
        let second_moment = mapped.iter().map(|m| m * m).sum::<f64>() / ROWS as f64;
        assert!((utility("use-bridge") - mean(&mapped)).abs() < 1e-9);
        assert!((utility("risk-sensitive") - second_moment).abs() < 1e-9);
        let spread = x.iter().map(|v| (v - mean(&x)).powi(2)).sum::<f64>() / ROWS as f64;
        assert!((second_moment - mean(&mapped).powi(2) - 4.0 * spread).abs() < 1e-9);
        assert_eq!(
            result.decision.decision.verdict,
            Verdict::UniquelyOptimal("risk-sensitive".into())
        );
        assert!((result.bridge.inspect().mean - mean(&mapped)).abs() < 1e-9);
        assert_eq!(result.bridge.distribution().evidence(), &LawEvidence::none());
        // The independent consumer reproduces the decision from the sealed bytes.
        let bytes = plan.export(&result, "bridge-reference", &ctx).unwrap();
        let replay =
            consume_bridge_transport_decision(&bytes, plan.lowered().identity(), &ctx).unwrap();
        assert_eq!(replay.decision.decision, result.decision.decision);
        let family = family_container::unseal_io(&bytes, FEATURE).unwrap();
        let mut tampered: BridgeTransportDecisionWire = antecedent_io::from_cbor(&family).unwrap();
        tampered.chain_artifact.truncate(1);
        assert!(
            consume_bridge_transport_decision(
                &family_container::reseal(FEATURE, &antecedent_io::to_cbor(&tampered).unwrap())
                    .unwrap(),
                plan.lowered().identity(),
                &ctx,
            )
            .is_err()
        );
        let mut altered = result;
        altered.decision.lowered_program_identity = SemanticDigest::from_bytes([1; 32]);
        assert!(plan.export(&altered, "foreign-decision", &ctx).is_err());
        #[cfg(feature = "evidence-trace")]
        assert_eq!(successful_publications(), after);
    }

    #[test]
    fn an_observational_source_law_does_not_answer_an_outcome_input() {
        let (source, _) = draws(1.0, 0.3);
        let mut declaration =
            bridge(BridgeMapping::Affine { intercept: 0.5, slope: 2.0 }, None, Some(premise()));
        declaration.target.quantity.functional_id = "outcome".into();
        let mut contract = choice(DecisionCriterion::PosteriorExpectedUtility);
        for action in &mut contract.actions {
            action.inputs[0].functional_id = "outcome".into();
        }
        match CompiledBridgeTransportDecision::compile(declaration, source, 9, contract) {
            Err(refused) => assert!(
                refused.to_string().contains("outcome risk requires an interventional predictive")
            ),
            Ok(_) => panic!("a posterior predictive source is not the outcome under the action"),
        }
    }

    #[test]
    fn a_bridge_without_a_declared_premise_does_not_compile() {
        let (source, _) = draws(1.0, 0.3);
        let declaration = bridge(BridgeMapping::Affine { intercept: 0.5, slope: 2.0 }, None, None);
        assert!(
            CompiledBridgeTransportDecision::compile(
                declaration,
                source,
                9,
                choice(DecisionCriterion::PosteriorExpectedUtility)
            )
            .is_err()
        );
    }

    #[test]
    fn an_assessment_of_another_mapping_is_not_the_assessment_of_the_bridge() {
        let independent = SourceMappingDependence::Independent {
            evidence: "study-1 is not among the source validation trials".into(),
        };
        let (source, _) = draws(0.4, 0.2);
        let declaration = bridge(
            BridgeMapping::TrialLevelLinear(validation(0.0)),
            Some(independent),
            Some(premise()),
        );
        let decision = CompiledBridgeTransportDecision::compile(
            declaration,
            source,
            11,
            choice(DecisionCriterion::PosteriorExpectedUtility),
        )
        .unwrap();
        let other =
            crate::analysis::bridge_transport_premise_assessment::CompiledBridgeTransportPremiseAssessment::compile(assessment_request(0.3, 0.35)).unwrap();
        assert!(CompiledAssessedBridgeTransportDecision::compile(other, decision).is_err());
    }

    /// The source and target lines, standard errors, Bonferroni Wald bounds and equivalence screen
    /// equal a hand-written least-squares construction for planted target shifts 0.05 and 0.5.
    #[test]
    fn the_premise_assessment_bands_equal_the_hand_written_wald_construction() {
        let ctx = ExecutionContext::for_tests(73);
        for shift in [0.05, 0.5] {
            let plan = crate::analysis::bridge_transport_premise_assessment::CompiledBridgeTransportPremiseAssessment::compile(assessment_request(0.0, shift))
                .unwrap();
            let result = plan.execute(&ctx).unwrap();
            let (intercept, slope, ..) = ols(&trial_pairs(0.0));
            assert!((result.source_fit.intercept - intercept).abs() < 1e-9);
            assert!((result.source_fit.slope - slope).abs() < 1e-9);
            let expected = bands(0.0, shift, &[-0.8, 0.0, 0.8]);
            assert_eq!(result.grid.len(), expected.len());
            for (point, (x, difference, se, lower, upper)) in result.grid.iter().zip(&expected) {
                assert!((point.surrogate_effect - x).abs() < 1e-12);
                // The planted shift is the known discrepancy at every grid point.
                assert!((point.difference - shift).abs() < 1e-9);
                assert!((point.difference - difference).abs() < 1e-9);
                assert!((point.standard_error - se).abs() < 1e-9 * se.max(1.0));
                assert!((point.lower - lower).abs() < 1e-9);
                assert!((point.upper - upper).abs() < 1e-9);
            }
            // The 0.2 equivalence screen passes the 0.05 shift and fails the 0.5 shift.
            assert_eq!(result.equivalence_screen_passed, shift < 0.2);
            assert_eq!(result.calibration, "not_measured");
        }
    }

    /// Each result names the unit of the program cell that produced it.
    #[test]
    fn each_result_names_the_unit_of_its_program_cell() {
        use crate::analysis::supplied_terminal::family_unit;
        use crate::support::units_generated as units;
        for (cell, unit) in [
            (ProgramCell::BridgeTransportDecision, units::STRUCTURAL_BRIDGE_TRANSPORT_DECISION),
            (
                ProgramCell::AssessedBridgeTransportDecision,
                units::STRUCTURAL_ASSESSED_BRIDGE_TRANSPORT_DECISION,
            ),
            (
                ProgramCell::AssessedBridgeRobustDecision,
                units::STRUCTURAL_ASSESSED_BRIDGE_ROBUST_DECISION,
            ),
            (
                ProgramCell::AssessedBridgePosteriorDecision,
                units::STRUCTURAL_ASSESSED_BRIDGE_POSTERIOR_DECISION,
            ),
            (
                ProgramCell::BridgeTransportPremiseAssessment,
                units::STRUCTURAL_BRIDGE_TRANSPORT_PREMISE_ASSESSMENT,
            ),
        ] {
            assert_eq!(family_unit(cell).as_str(), unit.as_str());
        }
    }

    /// A trial-level bridge's bridged mean equals the hand-written least-squares line at the draws,
    /// and the linear robust bounds equal that mean shifted by the widest hand-written Bonferroni
    /// Wald band.
    #[test]
    #[allow(clippy::too_many_lines, reason = "the steps read in order in one place")]
    fn the_robust_bounds_shift_the_fitted_line_mean_by_the_hand_written_bands() {
        crate::evidence_unit!("capability", "structural.assessed_bridge_robust_decision");
        let independent = SourceMappingDependence::Independent {
            evidence: "study-1 is not among the source validation trials".into(),
        };
        let (source, x) = draws(0.0, 0.1);
        let declaration = bridge(
            BridgeMapping::TrialLevelLinear(validation(0.0)),
            Some(independent),
            Some(premise()),
        );
        let bridge_plan = CompiledBridgeTransportDecision::compile(
            declaration,
            source,
            11,
            choice(DecisionCriterion::PosteriorExpectedUtility),
        )
        .unwrap();
        let assessment =
            crate::analysis::bridge_transport_premise_assessment::CompiledBridgeTransportPremiseAssessment::compile(assessment_request(0.0, 0.05)).unwrap();
        let assessed =
            CompiledAssessedBridgeTransportDecision::compile(assessment, bridge_plan).unwrap();
        let robust = CompiledAssessedBridgeRobustDecision::compile(
            assessed,
            choice(DecisionCriterion::MaximinOverStructures),
        )
        .unwrap();
        let ctx = ExecutionContext::for_tests(43);
        assert_eq!(
            robust.plan_view().unit_support().unwrap().unit(),
            "structural.assessed_bridge_robust_decision",
        );
        #[cfg(feature = "evidence-trace")]
        let before = successful_publications();
        let bounds = robust.execute(&ctx).unwrap();
        #[cfg(feature = "evidence-trace")]
        let after = successful_publications();
        #[cfg(feature = "evidence-trace")]
        if let (Some(before), Some(after)) = (&before, &after) {
            assert_eq!(&after[before.len()..], &["AssessedBridgeRobustDecision"]);
        }
        assert_eq!(bounds.calibration, robust.unit_calibration());

        // The trial-level bridge maps each draw through the fitted line, with coefficient
        // draws that average out over the rows: the bridged mean is the line at the draws.
        let (intercept, slope, ..) = ols(&trial_pairs(0.0));
        let line_mean = mean(&x.iter().map(|v| intercept + slope * v).collect::<Vec<_>>());
        let bridged = bounds.assessed.bridge.bridge.inspect().mean;
        assert!((bridged - line_mean).abs() < 0.01, "{bridged} vs {line_mean}");

        // The linear action's bounds are that mean shifted by the widest hand-written band.
        let expected = bands(0.0, 0.05, &[-0.8, 0.0, 0.8]);
        let lowest = expected.iter().map(|b| b.3).fold(f64::MAX, f64::min);
        let highest = expected.iter().map(|b| b.4).fold(f64::MIN, f64::max);
        let linear = bounds.robust.actions.iter().find(|a| a.id == "use-bridge").unwrap();
        assert!((linear.utility_lower - (bridged + lowest)).abs() < 1e-9);
        assert!((linear.utility_upper - (bridged + highest)).abs() < 1e-9);
        let portable = robust.export(&bounds, "bridge-reference-robust", &ctx).unwrap();
        let replayed =
            consume_assessed_bridge_robust_decision(&portable, robust.lowered().identity(), &ctx)
                .unwrap();
        assert_eq!(replayed.robust, bounds.robust);
        assert_eq!(replayed.calibration, crate::support::NOT_MEASURED);
        assert_eq!(replayed.assessed.assessment.calibration, crate::support::NOT_MEASURED);
        #[cfg(feature = "evidence-trace")]
        assert_eq!(successful_publications(), after);
    }

    #[test]
    fn the_routes_report_and_consult_the_support_unit_of_their_records() {
        let (source, _) = draws(1.0, 0.3);
        let plan = CompiledBridgeTransportDecision::compile(
            bridge(BridgeMapping::Affine { intercept: 0.5, slope: 2.0 }, None, Some(premise())),
            source,
            9,
            choice(DecisionCriterion::PosteriorExpectedUtility),
        )
        .unwrap();
        let ctx = ExecutionContext::for_tests(31);
        plan.execute(&ctx).unwrap();
        let view = plan.plan_view().unit_support().expect("bound to its capability record");
        assert_eq!(view.unit(), "structural.bridge_transport_decision");
        assert_eq!(view.supported(), view.missing_evidence().is_empty());
        let refused = ctx.would_refuse();
        assert!(refused.iter().all(|entry| entry.code == "not_supported"));
        assert!(
            !view.supported()
                || !release_lacks("structural.bridge_transport_decision")
                || !refused.is_empty()
        );
        // The plan's log also carries the entries of the other units its route reaches, so a
        // unit that lacks nothing is checked at its own gate: it records nothing there.
        if view.supported() {
            use crate::support::unit::{SupportKey, UnitId, decide, require_decided};
            let own = ExecutionContext::for_tests(31);
            let decision =
                decide(&SupportKey::Unit(UnitId::new("structural.bridge_transport_decision")));
            require_decided(&own, &decision, "BridgeTransportDecision").unwrap();
            assert_eq!(
                own.would_refuse().is_empty(),
                !release_lacks("structural.bridge_transport_decision")
            );
        }

        let assessment =
            crate::analysis::bridge_transport_premise_assessment::CompiledBridgeTransportPremiseAssessment::compile(assessment_request(0.0, 0.05)).unwrap();
        let ctx = ExecutionContext::for_tests(73);
        assessment.execute(&ctx).unwrap();
        let view = assessment.plan_view().unit_support().expect("bound to its capability record");
        assert_eq!(view.unit(), "structural.bridge_transport_premise_assessment");
        assert_eq!(view.supported(), view.missing_evidence().is_empty());
        assert!(
            !view.supported()
                || release_lacks("structural.bridge_transport_premise_assessment")
                || ctx.would_refuse().is_empty()
        );
    }

    /// Whether a release build lacks evidence for `unit`, or its measurement or surface records:
    /// a development build supports such a unit on its admitted compile recipe and records the
    /// would-refuse entry.
    fn release_lacks(unit: &'static str) -> bool {
        use crate::support::unit::{SupportKey, UnitId, decide, release_record_refusals};
        let decision = decide(&SupportKey::Unit(UnitId::new(unit)));
        !decision.missing_evidence.is_empty() || !release_record_refusals(&decision.unit).is_empty()
    }

    fn query_of(lowered: &LoweredProgram) -> [u8; 32] {
        match lowered.scientific().target() {
            ProblemTarget::QueryFunctional { query, .. } => *query,
            _ => panic!("the program target is a query functional"),
        }
    }

    fn trial_bridge(seed: u64, decision: DecisionContract) -> CompiledBridgeTransportDecision {
        let independent = SourceMappingDependence::Independent {
            evidence: "study-1 is not among the source validation trials".into(),
        };
        let (source, _) = draws(0.0, 0.1);
        CompiledBridgeTransportDecision::compile(
            bridge(
                BridgeMapping::TrialLevelLinear(validation(0.0)),
                Some(independent),
                Some(premise()),
            ),
            source,
            seed,
            decision,
        )
        .expect("a trial-level predictive bridge")
    }

    fn assessed(
        target_shift: f64,
        seed: u64,
        criterion: DecisionCriterion,
    ) -> CompiledAssessedBridgeTransportDecision {
        let assessment =
            crate::analysis::bridge_transport_premise_assessment::CompiledBridgeTransportPremiseAssessment::compile(assessment_request(0.0, target_shift))
                .expect("a matching premise assessment");
        CompiledAssessedBridgeTransportDecision::compile(
            assessment,
            trial_bridge(seed, choice(criterion)),
        )
        .expect("an assessed bridge decision")
    }

    #[test]
    fn site_bridge_transport_decision_question_binds_source_bridge_decision_and_seed() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Key {
            mean: u64,
            slope: u64,
            seed: u64,
            points: bool,
        }

        let compile = |mean: f64, slope: f64, seed: u64, decision: DecisionContract| {
            let (source, _) = draws(mean, 0.3);
            CompiledBridgeTransportDecision::compile(
                bridge(BridgeMapping::Affine { intercept: 0.5, slope }, None, Some(premise())),
                source,
                seed,
                decision,
            )
            .map(|plan| query_of(plan.lowered()))
            .expect("each varied decision must compile")
        };
        let cases = [
            Key { mean: 1.0_f64.to_bits(), slope: 2.0_f64.to_bits(), seed: 9, points: false },
            Key { mean: 1.0_f64.to_bits(), slope: 2.0_f64.to_bits(), seed: 9, points: false },
            Key { mean: 1.1_f64.to_bits(), slope: 2.0_f64.to_bits(), seed: 9, points: false },
            Key { mean: 1.0_f64.to_bits(), slope: 2.1_f64.to_bits(), seed: 9, points: false },
            Key { mean: 1.0_f64.to_bits(), slope: 2.0_f64.to_bits(), seed: 10, points: false },
            Key { mean: 1.0_f64.to_bits(), slope: 2.0_f64.to_bits(), seed: 9, points: true },
        ];
        crate::identity_laws::injective(
            &cases,
            |key| *key,
            |key| {
                let mut decision = choice(DecisionCriterion::PosteriorExpectedUtility);
                if key.points {
                    decision.utility_units = "points".into();
                }
                Some(compile(
                    f64::from_bits(key.mean),
                    f64::from_bits(key.slope),
                    key.seed,
                    decision,
                ))
            },
        );
    }

    #[test]
    fn site_assessed_bridge_transport_decision_question_binds_both_programs() {
        let utility = DecisionCriterion::PosteriorExpectedUtility;
        let cases = [
            (0.05_f64.to_bits(), 11_u64),
            (0.05_f64.to_bits(), 11),
            (0.06_f64.to_bits(), 11),
            (0.05_f64.to_bits(), 12),
        ];
        crate::identity_laws::injective(
            &cases,
            |key| *key,
            |key| Some(query_of(assessed(f64::from_bits(key.0), key.1, utility).lowered())),
        );
    }

    #[test]
    fn site_assessed_bridge_robust_decision_question_binds_child_and_contract() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Key {
            shift: u64,
            points: bool,
        }

        let robust = |target_shift: f64, contract: DecisionContract| {
            let child = assessed(target_shift, 11, DecisionCriterion::PosteriorExpectedUtility);
            let plan = CompiledAssessedBridgeRobustDecision::compile(child, contract)
                .expect("a maximin contract on the bridge target");
            query_of(plan.lowered())
        };
        let cases = [
            Key { shift: 0.05_f64.to_bits(), points: false },
            Key { shift: 0.05_f64.to_bits(), points: false },
            Key { shift: 0.06_f64.to_bits(), points: false },
            Key { shift: 0.05_f64.to_bits(), points: true },
        ];
        crate::identity_laws::injective(
            &cases,
            |key| *key,
            |key| {
                let mut contract = choice(DecisionCriterion::MaximinOverStructures);
                if key.points {
                    contract.utility_units = "points".into();
                }
                Some(robust(f64::from_bits(key.shift), contract))
            },
        );
    }

    #[test]
    fn site_assessed_bridge_posterior_decision_question_binds_child_premises_and_seed() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Key {
            shift: u64,
            design: &'static str,
            seed: u64,
        }

        let posterior = |target_shift: f64, design: &str, seed: u64| {
            let child = assessed(target_shift, 11, DecisionCriterion::ExpectedRegret);
            let premises = BridgeTargetPosteriorPremises {
                validation_design: design.into(),
                target_validation_independent: true,
                source_innovation_transfers: true,
            };
            let plan = CompiledAssessedBridgePosteriorDecision::compile(
                child,
                premises,
                &ExecutionContext::for_tests(seed),
            )
            .expect("an independent target-line posterior");
            query_of(plan.lowered())
        };
        let cases = [
            Key { shift: 0.05_f64.to_bits(), design: "target-validation", seed: 43 },
            Key { shift: 0.05_f64.to_bits(), design: "target-validation", seed: 43 },
            Key { shift: 0.06_f64.to_bits(), design: "target-validation", seed: 43 },
            Key { shift: 0.05_f64.to_bits(), design: "another-validation", seed: 43 },
            Key { shift: 0.05_f64.to_bits(), design: "target-validation", seed: 44 },
        ];
        crate::identity_laws::injective(
            &cases,
            |key| *key,
            |key| Some(posterior(f64::from_bits(key.shift), key.design, key.seed)),
        );
    }
}
