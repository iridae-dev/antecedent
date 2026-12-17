//! Versioned evidence and topologically replayed terminal for the integrated decision.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent_core::{CanonicalWriter, ExecutionContext, blake3_hex, to_hex};
use antecedent_io_core::artifact_codec::{
    ArtifactContainer, decode_sectioned_io_versioned, encode_sectioned_io,
};
use antecedent_io_core::{IoError, RetainedArtifactIdentity, from_cbor, load_expecting, to_cbor};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::{
    IntegratedScheduleDecision, PreparedIntegratedScheduleDecision, ScheduleDecisionDeclaration,
    ScheduleDecisionError, ScheduleSourceFit, ScheduleSourceSubject, ScheduleTargetCohort,
};
use crate::composition_bundle::{
    BundleConsumer, BundleError, BundleLimits, BundleNode, BundleStage, CompositionBundle,
    NodeFailure, NodeKind, NodeSource, NodeVerifier, SuppliedSources, UpstreamNode, VerifiedNode,
};

pub(crate) const EVIDENCE_KIND: &str = "integrated_schedule_evidence_v1";
pub(crate) const DECISION_KIND: &str = "integrated_schedule_decision_v1";
const VERSION: u16 = 1;
/// Largest embedded artifact a context-free reader admits; readers with an `ExecutionContext`
/// admit what its memory limit allows ([`read_max`]).
const MAX_BYTES: usize = 32 * 1024 * 1024;
const SECTION: &str = "integrated_schedule.body";
const LAYOUT: &str = "integrated schedule artifact layout";
const FACT: &str = "integrated_schedule_evidence";
const ROLES: [&str; 3] = ["source", "target", "declaration"];
const TERMINAL: &str = "decision";
const CHILD_PROGRAM: &str = "schedule_child_program";
const CHECKED_CHILD: &str = "checked_schedule_child";
const BINARY_OBSERVED_ENDPOINTS: &str = "schedule_binary_observed_endpoints";

/// One independently retained input to the schedule decision.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScheduleEvidence {
    /// Complete independent source subject trajectories.
    Source {
        /// Subject rows, each retaining its treatment and censoring history.
        rows: Vec<ScheduleSourceSubject>,
    },
    /// Separate independent target sample of the transported baseline.
    Target {
        /// Binary predecision baseline marker for each target subject.
        baseline: Vec<bool>,
    },
    /// Finite schedule, structural and preference states.
    Declaration {
        /// Declarations fixed independently of the samples.
        problem: ScheduleDecisionDeclaration,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case", deny_unknown_fields)]
enum EvidenceProduct {
    Source { fit: ScheduleSourceFit },
    Target { cohort: ScheduleTargetCohort },
    Declaration { problem: ScheduleDecisionDeclaration },
}

/// One checked child program, compiled over its complete input and the route's premises.
pub struct CompiledScheduleEvidence {
    evidence: ScheduleEvidence,
    snapshot: [u8; 32],
    program: [u8; 32],
    operation: &'static str,
}

impl CompiledScheduleEvidence {
    /// Bind one source fit, independent target fit or fixed joint preference declaration.
    ///
    /// # Errors
    /// The declared evidence is absent or outside the bounded design.
    pub fn compile(evidence: ScheduleEvidence) -> Result<Self, ScheduleDecisionError> {
        let mut raw = CanonicalWriter::new("antecedent.integrated_schedule.evidence.v1");
        let (operation, premises) = match &evidence {
            ScheduleEvidence::Source { rows } => {
                if rows.is_empty() {
                    return Err(ScheduleDecisionError::MissingJointEvidence);
                }
                raw.text("source").word(rows.len() as u64);
                for row in rows {
                    raw.word(u64::from(row.baseline))
                        .word(u64::from(row.actions[0]))
                        .word(u64::from(row.actions[1]))
                        .word(u64::from(row.endpoint.is_some()));
                    if let Some(value) = row.endpoint {
                        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                            return Err(ScheduleDecisionError::InvalidDeclaration);
                        }
                        raw.real(value);
                    }
                }
                (
                    "joint_assignment_observation_endpoint_cells",
                    "iid_source_trajectory;consistency;conditional_exchangeability_by_declared_structure;conditional_observation_exchangeability;positive_support",
                )
            }
            ScheduleEvidence::Target { baseline } => {
                if baseline.is_empty() {
                    return Err(ScheduleDecisionError::MissingJointEvidence);
                }
                raw.text("target").word(baseline.len() as u64);
                for &marker in baseline {
                    raw.word(u64::from(marker));
                }
                (
                    "independent_target_baseline_standardization_weights",
                    "iid_target_baseline;independent_source_and_target;transport_conditional_schedule_value_within_baseline_and_structure",
                )
            }
            ScheduleEvidence::Declaration { problem } => {
                problem.check()?;
                raw.text("joint_preferences_and_structures").word(problem.schedules.len() as u64);
                for &code in &problem.schedules {
                    raw.word(u64::from(code));
                }
                raw.word(problem.structures.len() as u64);
                for structure in &problem.structures {
                    raw.text(match structure {
                        super::ScheduleStructure::BothActionsCausal => "both_actions_causal",
                        super::ScheduleStructure::FirstActionOnly => "first_action_only",
                    });
                }
                raw.word(problem.preference_costs.len() as u64);
                for costs in &problem.preference_costs {
                    raw.reals(costs);
                }
                raw.text(match problem.calibration_design {
                    Some(super::ScheduleCalibrationDesign::ExampleUniqueOptima) => {
                        "example_unique_optima"
                    }
                    Some(super::ScheduleCalibrationDesign::ExampleTiedOptima) => {
                        "example_tied_optima"
                    }
                    None => "no_source_fixed_calibration_design",
                });
                (
                    "prespecified_structure_preference_worlds",
                    "finite_unweighted_worlds;known_schedule_costs;fixed_before_sampling;retain_all_tied_maximizers",
                )
            }
        };
        let snapshot = raw.finish();
        let mut program = CanonicalWriter::new("antecedent.integrated_schedule.child_program.v1");
        program.text(operation).text(premises).bytes(&snapshot);
        Ok(Self { evidence, snapshot, program: program.finish(), operation })
    }

    /// Identity of the full child operation, premises and source.
    #[must_use]
    pub const fn program_identity(&self) -> [u8; 32] {
        self.program
    }

    /// Identity of the independently retained raw evidence.
    #[must_use]
    pub const fn snapshot_identity(&self) -> [u8; 32] {
        self.snapshot
    }

    fn execute(&self) -> Result<EvidenceBinding, ScheduleDecisionError> {
        let result = match &self.evidence {
            ScheduleEvidence::Source { rows } => {
                EvidenceProduct::Source { fit: ScheduleSourceFit::fit(rows)? }
            }
            ScheduleEvidence::Target { baseline } => {
                EvidenceProduct::Target { cohort: ScheduleTargetCohort::fit(baseline)? }
            }
            ScheduleEvidence::Declaration { problem } => {
                EvidenceProduct::Declaration { problem: problem.clone() }
            }
        };
        Ok(EvidenceBinding {
            snapshot: self.snapshot,
            program: self.program,
            operation: self.operation.into(),
            result,
        })
    }
}

impl EvidenceProduct {
    fn role(&self) -> usize {
        match self {
            Self::Source { .. } => 0,
            Self::Target { .. } => 1,
            Self::Declaration { .. } => 2,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvidenceWire<Evidence> {
    version: u16,
    program_identity: [u8; 32],
    evidence: Evidence,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvidenceBinding {
    snapshot: [u8; 32],
    program: [u8; 32],
    operation: String,
    result: EvidenceProduct,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TerminalWire {
    version: u16,
    parents: [String; 3],
    program_identity: [u8; 32],
    result: IntegratedScheduleDecision,
}

/// Result of running the sealed decision through its typed evidence children.
pub struct IntegratedScheduleBundle {
    /// Portable bundle containing the evidence routes and terminal result.
    pub bundle: CompositionBundle,
    /// Decision with an explicit joint coverage scope.
    pub decision: IntegratedScheduleDecision,
    /// Semantic identity of the compiled decision program.
    pub program_identity: [u8; 32],
    /// Program identities of the source, target and declared finite worlds, in that order.
    pub child_program_identities: [[u8; 32]; 3],
}

/// Failure to compile, serialize or consume a schedule decision bundle.
#[derive(Debug, Error)]
pub enum ScheduleBundleError {
    /// A scientific declaration or support failure.
    #[error(transparent)]
    Procedure(#[from] ScheduleDecisionError),
    /// Artifact read or write failure.
    #[error(transparent)]
    Io(#[from] IoError),
    /// Bundle identity, graph or dependency failure.
    #[error(transparent)]
    Bundle(#[from] BundleError),
    /// An expected role is absent or supplied as an unresolved reference.
    #[error(
        "embed the verified source trajectories, independent target baseline sample, and joint structural/preference declaration as the three decision parents"
    )]
    MissingParent,
    /// The bundle's program disagrees with independent compilation of its evidence.
    #[error("the retained schedule decision program differs from the recompiled program")]
    ChangedProgram,
    /// The causal compiler declined execution at the support boundary.
    #[error("integrated schedule decision support refused: {0}")]
    Unsupported(String),
    /// The caller's resource limit prevented execution.
    #[error("the integrated decision exceeded the execution admission budget: {0}")]
    Resource(String),
}

/// The embedded-artifact bound `ctx` admits: its memory limit, or the shared untrusted ceiling.
fn read_max(ctx: &ExecutionContext) -> usize {
    crate::error::read_budget(ctx)
}

fn decode<T: serde::de::DeserializeOwned>(kind: &str, bytes: &[u8]) -> Result<T, IoError> {
    decode_bounded(kind, bytes, MAX_BYTES)
}

fn decode_bounded<T: serde::de::DeserializeOwned>(
    kind: &str,
    bytes: &[u8],
    max: usize,
) -> Result<T, IoError> {
    decode_sectioned_io_versioned(kind, max, SECTION, &[], LAYOUT, VERSION, bytes)
        .map(|(value, _)| value)
}

fn encode<T: Serialize>(kind: &str, artifact_id: &str, value: &T) -> Result<Vec<u8>, IoError> {
    let header = ArtifactContainer {
        kind,
        note: "integrated intervention schedule decision",
        // Writing what was computed is always allowed; readers admit.
        max_bytes: None,
        artifact_id,
        library_version: env!("CARGO_PKG_VERSION"),
    };
    encode_sectioned_io(&header, SECTION, value, &[], LAYOUT)
}

fn digest<T: Serialize>(value: &T) -> Result<String, IoError> {
    Ok(blake3_hex(&to_cbor(value)?))
}

fn decode_binding(fact: &str) -> Option<EvidenceBinding> {
    if fact.len() > 16_384 || !fact.len().is_multiple_of(2) {
        return None;
    }
    let bytes = fact
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            let high = (pair[0] as char).to_digit(16)?;
            let low = (pair[1] as char).to_digit(16)?;
            u8::try_from(high * 16 + low).ok()
        })
        .collect::<Option<Vec<_>>>()?;
    from_cbor(&bytes).ok()
}

fn verified_evidence(binding: &EvidenceBinding) -> Result<VerifiedNode, IoError> {
    let mut facts = BTreeMap::from([
        (FACT.into(), to_hex(&to_cbor(binding)?)),
        (CHILD_PROGRAM.into(), to_hex(&binding.program)),
        ("schedule_child_operation".into(), binding.operation.clone()),
    ]);
    if let EvidenceProduct::Source { fit } = &binding.result {
        facts.insert(BINARY_OBSERVED_ENDPOINTS.into(), fit.binary_observed_endpoints.to_string());
    }
    Ok(VerifiedNode {
        identity: digest(binding)?,
        facts,
        values: vec![(CHECKED_CHILD.into(), 1.0)],
    })
}

fn verified_terminal(terminal: &TerminalWire) -> Result<VerifiedNode, IoError> {
    let optimum =
        terminal.result.optimum_set.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    let mut values = vec![("minimum_coverage".into(), terminal.result.minimum_coverage)];
    for (index, scenario) in terminal.result.scenarios.iter().enumerate() {
        values.extend(scenario.point_utilities.iter().map(|&(schedule, value)| {
            (format!("scenario.{index}.schedule.{schedule}.utility"), value)
        }));
    }
    Ok(VerifiedNode {
        identity: digest(terminal)?,
        facts: BTreeMap::from([
            ("optimum_set".into(), optimum),
            ("coverage_scope".into(), terminal.result.coverage_scope.clone()),
            (
                "calibration_status".into(),
                terminal.result.calibration_slot().status.as_str().into(),
            ),
        ]),
        values,
    })
}

/// Compile all retained evidence children, run them, and seal the resulting terminal in a bundle.
pub fn compile_program_schedule_bundle(
    children: &[CompiledScheduleEvidence; 3],
    program_identity: [u8; 32],
    ctx: &ExecutionContext,
) -> Result<IntegratedScheduleBundle, ScheduleBundleError> {
    let charge = children.iter().fold(0_u64, |bytes, child| {
        bytes.saturating_add(match &child.evidence {
            ScheduleEvidence::Source { rows } => (rows.len() as u64).saturating_mul(128),
            ScheduleEvidence::Target { baseline } => (baseline.len() as u64).saturating_mul(4),
            ScheduleEvidence::Declaration { .. } => 16_384,
        })
    });
    let _lease = ctx
        .acquire_serial_numerical_admission(charge)
        .map_err(|error| ScheduleBundleError::Resource(error.to_string()))?;
    let child_program_identities =
        children.each_ref().map(CompiledScheduleEvidence::program_identity);
    let mut nodes = Vec::with_capacity(4);
    let mut products = Vec::with_capacity(3);
    let mut parents = Vec::with_capacity(3);
    for (index, (role, child)) in ROLES.iter().zip(children).enumerate() {
        if ctx.cancellation.is_cancelled() {
            return Err(ScheduleDecisionError::Cancelled.into());
        }
        let binding = child.execute()?;
        if binding.result.role() != index {
            return Err(ScheduleBundleError::MissingParent);
        }
        let identity = digest(&binding)?;
        let bytes = encode(
            EVIDENCE_KIND,
            role,
            &EvidenceWire {
                version: VERSION,
                program_identity: child.program,
                evidence: &child.evidence,
            },
        )?;
        nodes.push(BundleNode::embedded(
            role,
            NodeKind::IntegratedScheduleEvidence,
            &identity,
            bytes,
        ));
        parents.push(identity);
        products.push(binding.result);
    }
    let result = run(products, ctx)?;
    let terminal = TerminalWire {
        version: VERSION,
        program_identity,
        parents: parents.try_into().map_err(|_| ScheduleBundleError::MissingParent)?,
        result: result.clone(),
    };
    let identity = digest(&terminal)?;
    nodes.push(BundleNode::embedded(
        TERMINAL,
        NodeKind::IntegratedScheduleDecision,
        &identity,
        encode(DECISION_KIND, TERMINAL, &terminal)?,
    ));
    let edges = ROLES.map(|role| (role.to_owned(), TERMINAL.to_owned()));
    let bundle = CompositionBundle::new(nodes, &edges, &BundleLimits::within(ctx))?;
    Ok(IntegratedScheduleBundle {
        bundle,
        decision: result,
        program_identity,
        child_program_identities,
    })
}

/// Raw retained evidence and the semantic program identity required by the terminal.
pub struct ScheduleReplayInputs {
    /// Full source trajectories in their original order.
    pub source: Vec<ScheduleSourceSubject>,
    /// Separately sampled target baseline rows.
    pub target: Vec<bool>,
    /// Prespecified structural alternatives and utility preferences.
    pub problem: ScheduleDecisionDeclaration,
    /// Semantic program identity recorded by the terminal.
    pub program_identity: [u8; 32],
}

fn require_node<'a>(
    bundle: &'a CompositionBundle,
    id: &str,
    kind: NodeKind,
) -> Result<&'a [u8], ScheduleBundleError> {
    let node = bundle
        .nodes()
        .iter()
        .find(|node| node.id == id && node.kind == kind)
        .ok_or(ScheduleBundleError::MissingParent)?;
    let NodeSource::Embedded { bytes } = &node.source else {
        return Err(ScheduleBundleError::MissingParent);
    };
    Ok(bytes)
}

/// Read the bounded inputs an independent compiler needs before replay.
///
/// # Errors
/// The expected bundle differs, an evidence role is absent, or its payload does not decode.
pub fn inspect_program_schedule_bundle(
    bytes: &[u8],
    expected_identity: &str,
) -> Result<ScheduleReplayInputs, ScheduleBundleError> {
    inspect_bounded(bytes, expected_identity, &BundleLimits::default(), MAX_BYTES)
}

/// [`inspect_program_schedule_bundle`] admitting the sizes `ctx`'s memory limit allows instead of
/// the untrusted-input [`BundleLimits`] defaults.
///
/// # Errors
/// As [`inspect_program_schedule_bundle`].
pub fn inspect_program_schedule_bundle_within(
    bytes: &[u8],
    expected_identity: &str,
    ctx: &ExecutionContext,
) -> Result<ScheduleReplayInputs, ScheduleBundleError> {
    inspect_bounded(bytes, expected_identity, &BundleLimits::within(ctx), read_max(ctx))
}

/// [`inspect_program_schedule_bundle_within`], admitting only the artifact the consumer retained: the bytes bind to
/// `retained` before they are read.
///
/// # Errors
/// As [`inspect_program_schedule_bundle_within`], and `external_binding_mismatch` when the bytes are not the retained
/// artifact.
pub fn inspect_program_schedule_bundle_expecting_within(
    bytes: &[u8],
    expected_identity: &str,
    retained: &RetainedArtifactIdentity,
    ctx: &ExecutionContext,
) -> Result<ScheduleReplayInputs, ScheduleBundleError> {
    load_expecting(bytes, retained, |bytes| {
        inspect_program_schedule_bundle_within(bytes, expected_identity, ctx)
    })
}

fn inspect_bounded(
    bytes: &[u8],
    expected_identity: &str,
    limits: &BundleLimits,
    max: usize,
) -> Result<ScheduleReplayInputs, ScheduleBundleError> {
    let bundle = CompositionBundle::from_bytes(bytes, expected_identity, limits)?;
    let [source, target, declaration] =
        ROLES.map(|role| require_node(&bundle, role, NodeKind::IntegratedScheduleEvidence));
    let source: EvidenceWire<ScheduleEvidence> = decode_bounded(EVIDENCE_KIND, source?, max)?;
    let target: EvidenceWire<ScheduleEvidence> = decode_bounded(EVIDENCE_KIND, target?, max)?;
    let declaration: EvidenceWire<ScheduleEvidence> =
        decode_bounded(EVIDENCE_KIND, declaration?, max)?;
    let TerminalWire { program_identity, .. } = decode_bounded(
        DECISION_KIND,
        require_node(&bundle, TERMINAL, NodeKind::IntegratedScheduleDecision)?,
        max,
    )?;
    let (
        ScheduleEvidence::Source { rows: source },
        ScheduleEvidence::Target { baseline: target },
        ScheduleEvidence::Declaration { problem },
    ) = (source.evidence, target.evidence, declaration.evidence)
    else {
        return Err(ScheduleBundleError::MissingParent);
    };
    Ok(ScheduleReplayInputs { source, target, problem, program_identity })
}

/// Verify the retained byte identity before calling [`inspect_program_schedule_bundle`].
///
/// # Errors
///
/// Returns the binding refusal on a digest mismatch or the underlying reader error.
pub fn inspect_program_schedule_bundle_expecting(
    bytes: &[u8],
    expected_identity: &str,
    retained: &RetainedArtifactIdentity,
) -> Result<ScheduleReplayInputs, ScheduleBundleError> {
    load_expecting(bytes, retained, |bytes| {
        inspect_program_schedule_bundle(bytes, expected_identity)
    })
}

/// Independently replay a retained integrated schedule bundle from its embedded evidence.
///
/// # Errors
/// The expected bundle differs, a scientific input is absent, or a child fails to replay.
pub fn consume_program_schedule_bundle(
    bytes: &[u8],
    expected_identity: &str,
    program_identity: [u8; 32],
    ctx: &ExecutionContext,
) -> Result<IntegratedScheduleDecision, ScheduleBundleError> {
    let _lease = ctx
        .acquire_serial_numerical_admission(
            antecedent_io_core::artifact_admission::admission_bytes(bytes),
        )
        .map_err(|error| ScheduleBundleError::Resource(error.to_string()))?;
    let limits = BundleLimits::within(ctx);
    let bundle = CompositionBundle::from_bytes(bytes, expected_identity, &limits)?;
    let max = read_max(ctx);
    let terminal: TerminalWire = decode_bounded(
        DECISION_KIND,
        require_node(&bundle, TERMINAL, NodeKind::IntegratedScheduleDecision)?,
        max,
    )?;
    if terminal.program_identity != program_identity {
        return Err(ScheduleBundleError::ChangedProgram);
    }
    let verified = BundleConsumer::new()
        .register(Box::new(EvidenceVerifier(max)))
        .register(Box::new(DecisionVerifier(ctx.clone(), max)))
        .consume(bytes, &limits, expected_identity, &SuppliedSources::default())?;
    verified.require_verified()?;
    if !verified.all_replayed() {
        return Err(ScheduleBundleError::MissingParent);
    }
    Ok(terminal.result)
}

/// Verify the retained byte identity before calling [`consume_program_schedule_bundle`].
///
/// # Errors
///
/// Returns the binding refusal on a digest mismatch or the underlying reader error.
pub fn consume_program_schedule_bundle_expecting(
    bytes: &[u8],
    expected_identity: &str,
    program_identity: [u8; 32],
    ctx: &ExecutionContext,
    retained: &RetainedArtifactIdentity,
) -> Result<IntegratedScheduleDecision, ScheduleBundleError> {
    load_expecting(bytes, retained, |bytes| {
        consume_program_schedule_bundle(bytes, expected_identity, program_identity, ctx)
    })
}

fn run(
    products: Vec<EvidenceProduct>,
    ctx: &ExecutionContext,
) -> Result<IntegratedScheduleDecision, ScheduleBundleError> {
    let [
        EvidenceProduct::Source { fit },
        EvidenceProduct::Target { cohort },
        EvidenceProduct::Declaration { problem },
    ]: [EvidenceProduct; 3] =
        products.try_into().map_err(|_| ScheduleBundleError::MissingParent)?
    else {
        return Err(ScheduleBundleError::MissingParent);
    };
    Ok(PreparedIntegratedScheduleDecision::compile(fit, cohort, problem)?.execute_kernel(ctx)?)
}

fn failure(stage: BundleStage, reason: &(impl ToString + ?Sized)) -> NodeFailure {
    NodeFailure { stage, reason: reason.to_string() }
}

pub(crate) fn inspect_evidence(bytes: &[u8]) -> Result<VerifiedNode, NodeFailure> {
    inspect_evidence_bounded(bytes, MAX_BYTES)
}

fn inspect_evidence_bounded(bytes: &[u8], max: usize) -> Result<VerifiedNode, NodeFailure> {
    let artifact: EvidenceWire<ScheduleEvidence> = decode_bounded(EVIDENCE_KIND, bytes, max)
        .map_err(|error| failure(BundleStage::SwappedEvidence, &error))?;
    let child = CompiledScheduleEvidence::compile(artifact.evidence)
        .map_err(|error| failure(BundleStage::SwappedEvidence, &error))?;
    if artifact.program_identity != child.program_identity() {
        return Err(failure(
            BundleStage::SwappedEvidence,
            "integrated schedule evidence differs from its compiled child program",
        ));
    }
    let binding = child.execute().map_err(|error| failure(BundleStage::SwappedEvidence, &error))?;
    verified_evidence(&binding).map_err(|error| failure(BundleStage::SwappedEvidence, &error))
}

pub(crate) fn inspect_terminal(bytes: &[u8]) -> Result<VerifiedNode, NodeFailure> {
    let artifact: TerminalWire = decode(DECISION_KIND, bytes)
        .map_err(|error| failure(BundleStage::TamperedQuantity, &error))?;
    verified_terminal(&artifact).map_err(|error| failure(BundleStage::TamperedQuantity, &error))
}

/// Verifies one evidence node, reading it up to the carried byte bound.
pub(crate) struct EvidenceVerifier(pub(crate) usize);

impl EvidenceVerifier {
    /// The untrusted-input default bound.
    pub(crate) const UNTRUSTED: Self = Self(MAX_BYTES);
}

impl NodeVerifier for EvidenceVerifier {
    fn kind(&self) -> NodeKind {
        NodeKind::IntegratedScheduleEvidence
    }

    fn verify(
        &self,
        _id: &str,
        bytes: &[u8],
        _upstream: &[UpstreamNode<'_>],
    ) -> Result<VerifiedNode, NodeFailure> {
        inspect_evidence_bounded(bytes, self.0)
    }
}

/// Verifies the terminal node under a context, reading it up to the carried byte bound.
pub(crate) struct DecisionVerifier(pub(crate) ExecutionContext, pub(crate) usize);

impl DecisionVerifier {
    /// The untrusted-input default bound.
    pub(crate) fn untrusted(ctx: ExecutionContext) -> Self {
        Self(ctx, MAX_BYTES)
    }
}

impl NodeVerifier for DecisionVerifier {
    fn kind(&self) -> NodeKind {
        NodeKind::IntegratedScheduleDecision
    }

    fn verify(
        &self,
        _id: &str,
        bytes: &[u8],
        upstream: &[UpstreamNode<'_>],
    ) -> Result<VerifiedNode, NodeFailure> {
        let terminal: TerminalWire = decode_bounded(DECISION_KIND, bytes, self.1)
            .map_err(|error| failure(BundleStage::TamperedQuantity, &error))?;
        if upstream.len() != ROLES.len()
            || upstream.iter().any(|node| node.kind != NodeKind::IntegratedScheduleEvidence)
        {
            return Err(failure(
                BundleStage::CallbackUnavailable,
                &ScheduleBundleError::MissingParent,
            ));
        }
        let mut inputs: [Option<EvidenceProduct>; 3] = [None, None, None];
        for parent in upstream {
            if !parent.values.iter().any(|(name, _)| name == CHECKED_CHILD) {
                return Err(failure(
                    BundleStage::CallbackUnavailable,
                    &ScheduleBundleError::MissingParent,
                ));
            }
            let mut binding: EvidenceBinding =
                parent.facts.get(FACT).and_then(|fact| decode_binding(fact)).ok_or_else(|| {
                    failure(BundleStage::CallbackUnavailable, &ScheduleBundleError::MissingParent)
                })?;
            let role = binding.result.role();
            let identity =
                digest(&binding).map_err(|error| failure(BundleStage::SwappedEvidence, &error))?;
            if parent.identity != identity
                || terminal.parents[role] != identity
                || inputs[role].is_some()
                || parent.facts.get(CHILD_PROGRAM) != Some(&to_hex(&binding.program))
            {
                return Err(failure(
                    BundleStage::SwappedEvidence,
                    "schedule decision parent identity changed",
                ));
            }
            if let EvidenceProduct::Source { fit } = &mut binding.result {
                fit.binary_observed_endpoints = parent
                    .facts
                    .get(BINARY_OBSERVED_ENDPOINTS)
                    .is_some_and(|status| status == "true");
            }
            inputs[role] = Some(binding.result);
        }
        if inputs.iter().any(Option::is_none) {
            return Err(failure(
                BundleStage::CallbackUnavailable,
                &ScheduleBundleError::MissingParent,
            ));
        }
        let replayed = run(inputs.into_iter().flatten().collect(), &self.0)
            .map_err(|error| failure(BundleStage::TamperedQuantity, &error))?;
        if replayed != terminal.result {
            return Err(failure(
                BundleStage::TamperedQuantity,
                "joint schedule optimum set differs on replay",
            ));
        }
        verified_terminal(&terminal).map_err(|error| failure(BundleStage::TamperedQuantity, &error))
    }
}

#[cfg(test)]
mod retained_context_tests {
    use super::inspect_program_schedule_bundle_expecting_within;
    use crate::retained_test_support::{other_artifact, refused_as_not_retained};

    #[test]
    fn schedule_bundle_inspection_within_refuses_other_bytes() {
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        refused_as_not_retained(&inspect_program_schedule_bundle_expecting_within(
            b"not an artifact",
            "bundle",
            &other_artifact(),
            &ctx,
        ));
    }
}

#[cfg(test)]
mod schedule_evidence_sequence_review {
    use super::*;

    #[test]
    fn declaration_identity_binds_preference_rows_to_schedule_columns() {
        use super::super::ScheduleStructure::{BothActionsCausal, FirstActionOnly};
        let mut cases = Vec::new();
        for mask in 0u8..8 {
            let mut problem = ScheduleDecisionDeclaration {
                schedules: vec![0, 1, 2, 3],
                structures: vec![BothActionsCausal, FirstActionOnly],
                preference_costs: vec![[0., 0.25, 0.5, 1.], [1., 0.75, 0.25, 0.]],
                calibration_design: None,
            };
            if mask & 1 != 0 {
                problem.preference_costs.reverse();
            }
            if mask & 2 != 0 {
                problem.preference_costs[0].swap(1, 2);
            }
            if mask & 4 != 0 {
                problem.structures.reverse();
            }
            cases.push((mask, problem));
        }
        let compile = |problem| {
            CompiledScheduleEvidence::compile(ScheduleEvidence::Declaration { problem }).unwrap()
        };
        crate::identity_laws::injective(
            &cases,
            |(key, _)| *key,
            |(_, problem)| Some(compile(problem.clone()).snapshot_identity()),
        );
        crate::identity_laws::injective(
            &cases,
            |(key, _)| *key,
            |(_, problem)| Some(compile(problem.clone()).program_identity()),
        );
        let mut invalid = cases[0].1.clone();
        invalid.preference_costs[1][2] = f64::NAN;
        assert!(matches!(
            CompiledScheduleEvidence::compile(ScheduleEvidence::Declaration { problem: invalid }),
            Err(ScheduleDecisionError::InvalidDeclaration)
        ));
    }

    #[test]
    fn schedule_evidence_keeps_order_and_row_associations() {
        let mut cases = Vec::new();
        for values in
            [vec![false], vec![true], vec![false, true], vec![true, false], vec![false, false]]
        {
            let key = (0u8, values.iter().map(|value| u64::from(*value)).collect::<Vec<_>>());
            let compiled =
                CompiledScheduleEvidence::compile(ScheduleEvidence::Target { baseline: values })
                    .unwrap();
            cases.push((key, compiled.snapshot_identity(), compiled.program_identity()));
        }
        for reverse in [false, true] {
            for endpoint in [None, Some(0.25), Some(0.75)] {
                let a = ScheduleSourceSubject { baseline: false, actions: [false, true], endpoint };
                let b = ScheduleSourceSubject {
                    baseline: true,
                    actions: [true, false],
                    endpoint: Some(0.5),
                };
                let rows = if reverse { vec![b, a] } else { vec![a, b] };
                let encode = |row: &ScheduleSourceSubject| {
                    vec![
                        u64::from(row.baseline),
                        u64::from(row.actions[0]),
                        u64::from(row.actions[1]),
                        u64::from(row.endpoint.is_some()),
                        row.endpoint.unwrap_or(0.0).to_bits(),
                    ]
                };
                let key = (1u8, rows.iter().flat_map(encode).collect::<Vec<_>>());
                let compiled =
                    CompiledScheduleEvidence::compile(ScheduleEvidence::Source { rows }).unwrap();
                cases.push((key, compiled.snapshot_identity(), compiled.program_identity()));
            }
        }
        for (left_key, left_snapshot, left_program) in &cases {
            for (right_key, right_snapshot, right_program) in &cases {
                assert_eq!(
                    left_key == right_key,
                    left_snapshot == right_snapshot,
                    "schedule snapshot association"
                );
                assert_eq!(
                    left_key == right_key,
                    left_program == right_program,
                    "schedule program association"
                );
            }
        }
        assert!(
            CompiledScheduleEvidence::compile(ScheduleEvidence::Target { baseline: vec![] })
                .is_err()
        );
        assert!(
            CompiledScheduleEvidence::compile(ScheduleEvidence::Source { rows: vec![] }).is_err()
        );
    }
}
