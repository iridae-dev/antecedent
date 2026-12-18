//! Feedback between independently declared scalar components.
//!
//! Each interface describes one scalar component's outward value and the
//! inputs its equation reads. Pairwise port checking occurs before the
//! equations are joined; the joined system is then prepared by the existing
//! six-layer cyclic compiler. Its contraction requirement certifies a unique
//! equilibrium for the complete connected system, including feedback that
//! crosses component boundaries. No output inherits an observational or
//! calibrated causal claim from the interface declarations.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use antecedent_contract::evidence_ledger::{EvidenceLedger, Overlap};
use antecedent_contract::interface_contract::{
    CalibrationStatus, ComponentConnection, DependenceRequirement, EvidenceBasis,
    InterfaceContract, InterfaceRefusal, check_connection,
};
use antecedent_core::{CalibrationBasis, CanonicalWriter, ExecutionContext, SemanticDigest};
use antecedent_io::cyclic_system_artifact::{CyclicArtifactError, CyclicExecutionRequest};
use antecedent_model::nonlinear_equilibrium::{
    Activation, Clamp, Equation, EquilibriumModel, SolvePolicy,
};

use super::{PreparedStudy, Study};
use crate::analysis::cyclic::CyclicPreparedState;
use crate::analysis::program_handle::CompiledProgramHandle as _;
use crate::analysis::program_handle::gate_program;
use crate::planner::PlanView;
use crate::planner::lowered::{
    EvidenceRole, EvidenceSourceRef, FunctionalKind, IdentificationLayer, LoweredProgram,
    NonGraphicalIdentification, PhysicalLayer, ProblemTarget, ProgramCell,
    StandaloneCompositionLoweredParts,
};

/// Composition identity: the component count, the ledger digest after a presence word, then each
/// component and connection in name order.
const COMPOSITION_TAG: &str = "antecedent.cyclic_component_composition.v2";
/// The released composition identity: the ledger digest without a presence word. Reproduced only
/// to verify a handoff exported under it.
const COMPOSITION_TAG_V1: &str = "antecedent.cyclic_component_composition.v1";
/// Component wire digests: the wire with its components, outputs, consumed ports and connections
/// in canonical order, since the compiler reads each as a set keyed by name.
const JOINT_COMPONENT_WIRE_TAG: &str = "antecedent.joint_component_posterior.component_wire.v2";
const JOINT_COMPONENT_WIRE_TAG_V1: &str = "antecedent.joint_component_posterior.component_wire.v1";
const JOINT_VECTOR_COMPONENT_WIRE_TAG: &str =
    "antecedent.joint_vector_component_posterior.component_wire.v2";
const JOINT_VECTOR_COMPONENT_WIRE_TAG_V1: &str =
    "antecedent.joint_vector_component_posterior.component_wire.v1";

/// Which encoding of the composition and component wire identities a compile writes. Compiles
/// write [`Self::Current`]; a consumer whose recompilation differs from the stored program
/// identity recompiles under [`Self::V1`], the released encoding, so handoffs exported before the
/// canonical encodings still verify.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IdentityEncoding {
    /// Ledger presence word; component wires in canonical order.
    Current,
    /// The released encoding: no ledger presence word; component wires in declared order.
    V1,
}

fn activation_tag(activation: Activation) -> u64 {
    match activation {
        Activation::Identity => 1,
        Activation::Tanh => 2,
        Activation::Sin => 3,
        Activation::Relu => 4,
    }
}

/// One scalar structural mechanism with a checked scientific interface.
/// The local equation reads its own value through its sole weight; incoming
/// component weights are supplied by [`FeedbackConnection`].
#[derive(Clone, Debug)]
pub struct ScalarFeedbackComponent {
    /// Exactly one produced port names this component's endogenous value.
    pub interface: InterfaceContract,
    /// Local scalar equation, before cross-component connections are added.
    pub equation: Equation,
}

/// A checked producer-to-consumer port and its structural coefficient.
#[derive(Clone, Debug)]
pub struct FeedbackConnection {
    /// The scientific port declaration to be checked.
    pub ports: ComponentConnection,
    /// Coefficient in the consumer's structural equation for the producer.
    pub coefficient: f64,
}

/// Hard-clamp interventions named by component, rather than by dense index.
#[derive(Clone, Debug)]
pub struct ComponentFeedbackWorld {
    /// Each component is clamped at most once in this intervention world.
    pub clamps: Vec<(String, f64)>,
}

/// A complete model-conditional request for a connected equilibrium.
#[derive(Clone, Debug)]
pub struct ComponentFeedbackRequest {
    /// Scalar mechanisms with their scientific ports.
    pub components: Vec<ScalarFeedbackComponent>,
    /// Structural coefficients between components.
    pub connections: Vec<FeedbackConnection>,
    /// Full row-major covariance of joint disturbances in sorted component-name order.
    pub noise_covariance: Vec<f64>,
    /// Explicit aligned disturbance realizations in that order, shared across worlds.
    pub noise: Vec<Vec<f64>>,
    /// Numerical starting state in sorted component-name order.
    pub initial: Vec<f64>,
    /// Interventions, each a set of hard clamps.
    pub worlds: Vec<ComponentFeedbackWorld>,
    /// A complete-system solve policy. Global contraction is required.
    pub policy: SolvePolicy,
    /// Optional factual state for a shared-noise counterfactual.
    pub factual: Option<Vec<f64>>,
}

/// One output equation of a component with several produced ports. Each
/// consumed port may be read by several outputs, with a separate coefficient
/// for each output equation.
#[derive(Clone, Debug)]
pub struct VectorFeedbackOutput {
    /// Name of the produced scientific port.
    pub produced_port: String,
    /// Local scalar equation, with one self coefficient before connections.
    pub equation: Equation,
    /// Consumed port names read by this output equation.
    pub consumed_ports: Vec<String>,
}

/// A group of output equations sharing one scientific component interface.
#[derive(Clone, Debug)]
pub struct VectorFeedbackComponent {
    /// Every produced and consumed port of this component.
    pub interface: InterfaceContract,
    /// Exactly one output equation per produced port.
    pub outputs: Vec<VectorFeedbackOutput>,
}

/// A port connection aimed at one named output equation of a multi-output
/// consumer. The same consumed port may feed several outputs with different
/// coefficients.
#[derive(Clone, Debug)]
pub struct VectorFeedbackConnection {
    /// Producer, produced port, consumer and consumed port declarations.
    pub ports: ComponentConnection,
    /// Produced port of the consumer whose equation reads this connection.
    pub consumer_output: String,
    /// Coefficient in that output equation.
    pub coefficient: f64,
}

/// A connected multi-output system. Disturbance covariance, aligned noise,
/// initial and factual states use sorted `component::produced_port` order.
/// World clamps name those complete output identities.
#[derive(Clone, Debug)]
pub struct VectorFeedbackRequest {
    /// Components with one or more produced outputs.
    pub components: Vec<VectorFeedbackComponent>,
    /// Connections between their declared ports.
    pub connections: Vec<VectorFeedbackConnection>,
    /// Full row-major covariance in sorted output order.
    pub noise_covariance: Vec<f64>,
    /// Joint disturbance draws in sorted output order.
    pub noise: Vec<Vec<f64>>,
    /// Initial equilibrium state in sorted output order.
    pub initial: Vec<f64>,
    /// Named hard-clamp worlds.
    pub worlds: Vec<ComponentFeedbackWorld>,
    /// Complete-system solve policy; global contraction remains required.
    pub policy: SolvePolicy,
    /// Optional factual state in sorted output order.
    pub factual: Option<Vec<f64>>,
}

/// Compile several output equations per component into one connected cyclic
/// program. The expansion preserves scientific port checks and gives each
/// output a distinct structural coordinate. It does not promote component
/// evidence or calibration to the whole equilibrium.
///
/// # Errors
/// A missing or repeated output, invalid connection or any
/// refusal of [`prepare_component_feedback`].
pub fn prepare_vector_component_feedback(
    request: VectorFeedbackRequest,
    ctx: &ExecutionContext,
) -> Result<PreparedComponentFeedback, ComponentFeedbackError> {
    prepare_vector_component_feedback_inner(request, None, IdentityEncoding::Current, ctx)
}

/// Compile multi-output feedback with a ledger check over the original
/// component's inputs, including inputs read by different output equations.
/// The ledger state is bound into the central cyclic program identity.
///
/// # Errors
/// A ledger refusal on the component inputs, or any refusal of
/// [`prepare_vector_component_feedback`].
pub fn prepare_vector_component_feedback_with_ledger(
    request: VectorFeedbackRequest,
    ledger: &EvidenceLedger,
    ctx: &ExecutionContext,
) -> Result<PreparedComponentFeedback, ComponentFeedbackError> {
    prepare_vector_component_feedback_inner(request, Some(ledger), IdentityEncoding::Current, ctx)
}

#[allow(
    clippy::too_many_lines,
    reason = "one expansion from output declarations to the connected cyclic program"
)]
fn prepare_vector_component_feedback_inner(
    request: VectorFeedbackRequest,
    ledger: Option<&EvidenceLedger>,
    encoding: IdentityEncoding,
    ctx: &ExecutionContext,
) -> Result<PreparedComponentFeedback, ComponentFeedbackError> {
    check_aggregate_evidence(
        &request.components.iter().map(|component| &component.interface).collect::<Vec<_>>(),
        &request.connections.iter().map(|connection| &connection.ports).collect::<Vec<_>>(),
        ledger,
    )?;
    let mut produced = BTreeMap::<(String, String), String>::new();
    let mut consumed = BTreeMap::<(String, String, String), String>::new();
    let mut scalar = Vec::new();
    for component in request.components {
        component
            .interface
            .validate()
            .map_err(|refusal| ComponentFeedbackError::Interface(vec![refusal]))?;
        if component.outputs.len() != component.interface.produces.len() {
            return Err(ComponentFeedbackError::Invalid(
                "each produced port needs exactly one output equation",
            ));
        }
        let name = component.interface.component.clone();
        let mut seen_outputs = BTreeSet::new();
        for output in component.outputs {
            if !seen_outputs.insert(output.produced_port.clone()) {
                return Err(ComponentFeedbackError::Invalid("an output equation is repeated"));
            }
            let port = component
                .interface
                .produces
                .iter()
                .find(|port| port.name == output.produced_port)
                .ok_or(ComponentFeedbackError::Invalid(
                    "an output equation names no produced port",
                ))?;
            let full = format!("{name}::{}", port.name);
            if produced.insert((name.clone(), port.name.clone()), full.clone()).is_some() {
                return Err(ComponentFeedbackError::Invalid("a produced port is repeated"));
            }
            let mut inputs = Vec::new();
            for input_name in &output.consumed_ports {
                let input = component
                    .interface
                    .consumes
                    .iter()
                    .find(|input| input.name == *input_name)
                    .ok_or(ComponentFeedbackError::Invalid(
                        "an output reads an undeclared consumed port",
                    ))?;
                if consumed
                    .insert((name.clone(), port.name.clone(), input.name.clone()), full.clone())
                    .is_some()
                {
                    return Err(ComponentFeedbackError::Invalid(
                        "a consumed port is repeated within one output equation",
                    ));
                }
                inputs.push(input.clone());
            }
            scalar.push(ScalarFeedbackComponent {
                interface: InterfaceContract {
                    component: full,
                    produces: vec![port.clone()],
                    consumes: inputs,
                },
                equation: output.equation,
            });
        }
        if component.interface.consumes.iter().any(|port| {
            !consumed.keys().any(|(component, _, input)| component == &name && input == &port.name)
        }) {
            return Err(ComponentFeedbackError::Invalid(
                "every consumed port needs one output equation",
            ));
        }
    }
    let mut connections = Vec::with_capacity(request.connections.len());
    for connection in request.connections {
        let source = produced
            .get(&(connection.ports.producer.clone(), connection.ports.produced_port.clone()))
            .ok_or(ComponentFeedbackError::Invalid("a connection names no produced output"))?;
        let target = consumed
            .get(&(
                connection.ports.consumer.clone(),
                connection.consumer_output.clone(),
                connection.ports.consumed_port.clone(),
            ))
            .ok_or(ComponentFeedbackError::Invalid("a connection names no consumed output"))?;
        connections.push(FeedbackConnection {
            ports: ComponentConnection::new(
                source.clone(),
                connection.ports.produced_port.clone(),
                target.clone(),
                connection.ports.consumed_port.clone(),
            ),
            coefficient: connection.coefficient,
        });
    }
    prepare_component_feedback_inner(
        ComponentFeedbackRequest {
            components: scalar,
            connections,
            noise_covariance: request.noise_covariance,
            noise: request.noise,
            initial: request.initial,
            worlds: request.worlds,
            policy: request.policy,
            factual: request.factual,
        },
        ledger,
        encoding,
        ctx,
    )
}

fn check_aggregate_evidence(
    components: &[&InterfaceContract],
    connections: &[&ComponentConnection],
    ledger: Option<&EvidenceLedger>,
) -> Result<(), ComponentFeedbackError> {
    let by_name: BTreeMap<&str, &InterfaceContract> =
        components.iter().map(|contract| (contract.component.as_str(), *contract)).collect();
    for consumer in components {
        let inputs: Vec<_> = consumer
            .consumes
            .iter()
            .filter(|port| port.dependence == DependenceRequirement::DisjointEvidence)
            .collect();
        for (index, first) in inputs.iter().enumerate() {
            for second in &inputs[index + 1..] {
                let sources = |port_name: &str| -> Result<_, ComponentFeedbackError> {
                    let mut incoming = connections.iter().filter(|connection| {
                        connection.consumer == consumer.component
                            && connection.consumed_port == port_name
                    });
                    let connection = incoming.next().ok_or(ComponentFeedbackError::Invalid(
                        "a disjoint-evidence input has no producer",
                    ))?;
                    if incoming.next().is_some() {
                        return Err(ComponentFeedbackError::Invalid(
                            "a disjoint-evidence input is multiply fed",
                        ));
                    }
                    let producer = by_name.get(connection.producer.as_str()).ok_or(
                        ComponentFeedbackError::Invalid("an evidence producer is unknown"),
                    )?;
                    let output = producer
                        .produces
                        .iter()
                        .find(|port| port.name == connection.produced_port)
                        .ok_or(ComponentFeedbackError::Invalid("an evidence output is unknown"))?;
                    match &output.evidence {
                        EvidenceBasis::Declared(sources) if !sources.is_empty() => {
                            Ok(sources.clone())
                        }
                        _ => Err(ComponentFeedbackError::Invalid(
                            "disjoint-evidence inputs need declared producer sources",
                        )),
                    }
                };
                let (left, right) = (sources(&first.name)?, sources(&second.name)?);
                let ledger = ledger.ok_or(ComponentFeedbackError::Invalid(
                    "multiple disjoint-evidence inputs require an evidence ledger",
                ))?;
                for &a in &left {
                    for &b in &right {
                        if a == b
                            || !ledger.source(a).is_some_and(|source| source.status.is_active())
                            || !ledger.source(b).is_some_and(|source| source.status.is_active())
                            || !matches!(ledger.overlap(a, b), Ok(Overlap::Independent))
                        {
                            return Err(ComponentFeedbackError::Invalid(
                                "the aggregate ledger does not prove input evidence disjoint",
                            ));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// The interface check or central cyclic compiler refused the system.
#[derive(Debug, thiserror::Error)]
pub enum ComponentFeedbackError {
    /// A malformed component declaration or coupling.
    #[error("cyclic_component.invalid_request: {0}")]
    Invalid(&'static str),
    /// Scientific port compatibility failed.
    #[error("cyclic component interface: {0:?}")]
    Interface(Vec<InterfaceRefusal>),
    /// The central cyclic compiler or solver refused the connected system.
    #[error("cyclic component compiler: {0}")]
    Cyclic(#[from] CyclicArtifactError),
}

impl ComponentFeedbackError {
    /// Stable refusal detail, when the refusal originated in this route rather than in a
    /// wrapped model, contract, chain or artifact refusal.
    #[must_use]
    pub fn detail(&self) -> Option<&'static str> {
        match self {
            Self::Invalid(_) => {
                Some(antecedent_core::reason_details::cyclic_component::INVALID_REQUEST)
            }
            _ => None,
        }
    }

    /// Stable top-level refusal code of [`Self::detail`].
    #[must_use]
    pub fn reason_code(&self) -> Option<&'static str> {
        match self {
            Self::Invalid(_) => Some(antecedent_core::reason_code!("invalid_argument")),
            _ => None,
        }
    }
}

/// A connected system prepared through the central cyclic compiler.
pub struct PreparedComponentFeedback {
    prepared: PreparedStudy<CyclicPreparedState>,
    order: Vec<String>,
    composition_identity: SemanticDigest,
}

impl PreparedComponentFeedback {
    /// Retained six-layer cyclic handle. Execution and export use this handle's
    /// normal compiler-routed methods and independent artifact consumer.
    #[must_use]
    pub const fn prepared(&self) -> &PreparedStudy<CyclicPreparedState> {
        &self.prepared
    }

    /// Dense variable order of the complete system.
    #[must_use]
    pub fn component_order(&self) -> &[String] {
        &self.order
    }

    /// Identity of the scientific interfaces and structural couplings.
    #[must_use]
    pub const fn composition_identity(&self) -> SemanticDigest {
        self.composition_identity
    }
}

/// Compile scalar components as one connected cyclic system. Interface
/// compatibility and the complete-system contraction requirement are checked
/// before any result is reported. Cross-component cycles are solved as cycles;
/// no feed-forward order or finite unrolling is used.
///
/// # Errors
/// A missing or multiply fed port, malformed equation or intervention, failed
/// scientific interface check, or refusal of the central cyclic compiler.
pub fn prepare_component_feedback(
    request: ComponentFeedbackRequest,
    ctx: &ExecutionContext,
) -> Result<PreparedComponentFeedback, ComponentFeedbackError> {
    prepare_component_feedback_inner(request, None, IdentityEncoding::Current, ctx)
}

/// Compile scalar feedback with a checked aggregate evidence ledger. The
/// ledger's state digest enters the six-layer cyclic program through the
/// structural equation identities.
///
/// # Errors
/// A ledger refusal on the component inputs, or any refusal of
/// [`prepare_component_feedback`].
pub fn prepare_component_feedback_with_ledger(
    request: ComponentFeedbackRequest,
    ledger: &EvidenceLedger,
    ctx: &ExecutionContext,
) -> Result<PreparedComponentFeedback, ComponentFeedbackError> {
    prepare_component_feedback_inner(request, Some(ledger), IdentityEncoding::Current, ctx)
}

#[allow(
    clippy::too_many_lines,
    reason = "one construction from port checks to the connected cyclic program"
)]
fn prepare_component_feedback_inner(
    mut request: ComponentFeedbackRequest,
    ledger: Option<&EvidenceLedger>,
    encoding: IdentityEncoding,
    ctx: &ExecutionContext,
) -> Result<PreparedComponentFeedback, ComponentFeedbackError> {
    check_aggregate_evidence(
        &request.components.iter().map(|component| &component.interface).collect::<Vec<_>>(),
        &request.connections.iter().map(|connection| &connection.ports).collect::<Vec<_>>(),
        ledger,
    )?;
    if request.components.is_empty() || !request.policy.require_contraction {
        return Err(ComponentFeedbackError::Invalid(
            "at least one component and a global contraction certificate are required",
        ));
    }
    // A repeated component name is refused before anything is encoded, so the listed order can
    // never reach the identity through a tie.
    request.components = antecedent_core::canonical_order::by_unique_key(
        std::mem::take(&mut request.components),
        |component| component.interface.component.clone(),
    )
    .map_err(|_| {
        ComponentFeedbackError::Invalid(
            "component identities, disturbance covariance, initial state or factual state have an invalid shape",
        )
    })?;
    let order: Vec<String> =
        request.components.iter().map(|component| component.interface.component.clone()).collect();
    if order.iter().any(|name| name.trim().is_empty())
        || request.initial.len() != order.len()
        || request.noise_covariance.len() != order.len().saturating_mul(order.len())
        || request.factual.as_ref().is_some_and(|factual| factual.len() != order.len())
        || request.noise.iter().any(|row| row.len() != order.len())
    {
        return Err(ComponentFeedbackError::Invalid(
            "component identities, disturbance covariance, initial state or factual state have an invalid shape",
        ));
    }
    // The components are unique and in name order, so a name's position is its index.
    let position_of = |name: &str| order.iter().position(|candidate| candidate == name);
    let mut writer = CanonicalWriter::new(match encoding {
        IdentityEncoding::Current => COMPOSITION_TAG,
        IdentityEncoding::V1 => COMPOSITION_TAG_V1,
    });
    writer.word(order.len() as u64);
    write_ledger(&mut writer, encoding, ledger.map(EvidenceLedger::state_digest).as_ref());
    for component in &request.components {
        component
            .interface
            .validate()
            .map_err(|refusal| ComponentFeedbackError::Interface(vec![refusal]))?;
        if component.interface.produces.len() != 1
            || component.equation.weights.len() != 1
            || component.equation.expression.is_some()
            || !component.equation.parameters.is_empty()
        {
            return Err(ComponentFeedbackError::Invalid(
                "each component needs one produced port and one scalar local equation",
            ));
        }
        component
            .equation
            .validate(1)
            .map_err(|_| ComponentFeedbackError::Invalid("a local scalar equation is invalid"))?;
        if component.interface.produces.iter().any(|port| {
            matches!(
                &port.calibration,
                CalibrationStatus::Measured { .. } | CalibrationStatus::Inherited { .. }
            )
        }) {
            return Err(ComponentFeedbackError::Invalid(
                "a measured or inherited component calibration does not cover the connected equilibrium",
            ));
        }
    }
    // The component count is framed above, so the records follow it without a count of their own.
    writer.ordered_items_uncounted(&request.components, |writer, component| {
        writer
            .text(&component.interface.component)
            .text(&component.interface.canonical_identity().to_hex())
            .text(&component.equation.id)
            .word(component.equation.intercept.to_bits())
            .word(component.equation.weights[0].to_bits())
            .word(activation_tag(component.equation.activation));
    });
    // A repeated input port or coefficient slot is refused, so the listed order of the
    // connections can never reach the identity through a tie.
    request.connections = antecedent_core::canonical_order::by_unique_key(
        std::mem::take(&mut request.connections),
        |connection| {
            (
                connection.ports.consumer.clone(),
                connection.ports.consumed_port.clone(),
                connection.ports.producer.clone(),
                connection.ports.produced_port.clone(),
            )
        },
    )
    .map_err(|_| {
        ComponentFeedbackError::Invalid(
            "a cross-component input must be distinct, nonzero and occupy one structural coefficient",
        )
    })?;
    let mut fed: Vec<(usize, &str)> = Vec::new();
    let mut matrix_edges: Vec<(usize, usize)> = Vec::new();
    let mut couplings = Vec::with_capacity(request.connections.len());
    let mut connection_records = Vec::with_capacity(request.connections.len());
    for connection in &request.connections {
        let ports = &connection.ports;
        let Some(producer) = position_of(ports.producer.as_str()) else {
            return Err(ComponentFeedbackError::Invalid("a connection names an unknown producer"));
        };
        let Some(consumer) = position_of(ports.consumer.as_str()) else {
            return Err(ComponentFeedbackError::Invalid("a connection names an unknown consumer"));
        };
        if producer == consumer
            || !connection.coefficient.is_finite()
            || connection.coefficient == 0.0
            || fed.contains(&(consumer, ports.consumed_port.as_str()))
            || matrix_edges.contains(&(consumer, producer))
        {
            return Err(ComponentFeedbackError::Invalid(
                "a cross-component input must be distinct, nonzero and occupy one structural coefficient",
            ));
        }
        fed.push((consumer, ports.consumed_port.as_str()));
        matrix_edges.push((consumer, producer));
        let checked = check_connection(
            &request.components[producer].interface,
            &ports.produced_port,
            &request.components[consumer].interface,
            &ports.consumed_port,
        )
        .map_err(ComponentFeedbackError::Interface)?;
        connection_records.push((checked.identity.to_hex(), connection.coefficient));
        couplings.push((consumer, producer, connection.coefficient));
    }
    // The connections end this stream, so no count follows them.
    writer.ordered_items_uncounted(&connection_records, |writer, (identity, coefficient)| {
        writer.text(identity).word(coefficient.to_bits());
    });
    for (index, component) in request.components.iter().enumerate() {
        if component
            .interface
            .consumes
            .iter()
            .any(|port| !fed.contains(&(index, port.name.as_str())))
        {
            return Err(ComponentFeedbackError::Invalid(
                "every declared consumed port needs one structural connection",
            ));
        }
    }
    let composition_identity = SemanticDigest::from_bytes(writer.finish());
    let n = order.len();
    let mut equations: Vec<Equation> = request
        .components
        .into_iter()
        .enumerate()
        .map(|(index, component)| {
            let mut equation = component.equation;
            let self_weight = equation.weights[0];
            equation.id = format!("component.{index}.{}", composition_identity.to_hex());
            equation.weights = vec![0.0; n];
            equation.weights[index] = self_weight;
            equation
        })
        .collect();
    for (consumer, producer, coefficient) in couplings {
        equations[consumer].weights[producer] = coefficient;
    }
    let worlds = request
        .worlds
        .into_iter()
        .map(|world| {
            let mut seen: Vec<usize> = Vec::new();
            world
                .clamps
                .into_iter()
                .map(|(name, value)| {
                    let variable = position_of(name.as_str()).ok_or(
                        ComponentFeedbackError::Invalid("a clamp names an unknown component"),
                    )?;
                    if !value.is_finite() || seen.contains(&variable) {
                        return Err(ComponentFeedbackError::Invalid(
                            "a world clamps each component at most once to a finite value",
                        ));
                    }
                    seen.push(variable);
                    Ok(Clamp { variable, value })
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let prepared = Study::prepare_cyclic(
        CyclicExecutionRequest {
            model: EquilibriumModel { equations, noise_covariance: request.noise_covariance },
            fit: None,
            worlds,
            noise: request.noise,
            initial: request.initial,
            policy: request.policy,
            factual: request.factual,
        },
        ctx,
    )?;
    Ok(PreparedComponentFeedback { prepared, order, composition_identity })
}

/// Shared raw evidence and sampler schedule for one connected-model fit.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentJointPosteriorSchedule {
    /// Jointly fitted coordinates in sorted component order.
    pub parameters: Vec<antecedent_estimate::cyclic_likelihood::CyclicParameter>,
    /// Common intervention-labelled rows for the complete system.
    pub training: Vec<antecedent_model::nonlinear_equilibrium::RegimeRow>,
    /// Shared independent normal parameter prior scale.
    pub prior_sd: f64,
    /// Independent MCMC chains.
    pub chains: usize,
    /// Discarded draws per chain.
    pub warmup: usize,
    /// Retained draws per chain.
    pub draws_per_chain: usize,
    /// Starting random-walk step and per-chain start spread. Warmup tunes the step and
    /// proposal covariance, then freezes them for the retained draws.
    pub proposal_scale: f64,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ComponentConnectionWire {
    producer: String,
    produced_port: String,
    consumer: String,
    consumed_port: String,
    coefficient: f64,
}

/// The ledger digest of a composition identity. The current encoding writes a presence word
/// first, so a composition with a ledger never shares a stream with one without; the released
/// encoding wrote the digest alone.
fn write_ledger(
    writer: &mut CanonicalWriter,
    encoding: IdentityEncoding,
    ledger: Option<&SemanticDigest>,
) {
    match (encoding, ledger) {
        (IdentityEncoding::Current, Some(digest)) => {
            writer.word(1).bytes(digest.as_bytes());
        }
        (IdentityEncoding::Current, None) => {
            writer.word(0);
        }
        (IdentityEncoding::V1, Some(digest)) => {
            writer.bytes(digest.as_bytes());
        }
        (IdentityEncoding::V1, None) => {}
    }
}

/// A connection's sort key; the coefficient's bits break a tie between repeated ports, which the
/// compiler refuses.
fn owned_connection_key(
    connection: &ComponentConnectionWire,
) -> (String, String, String, String, u64) {
    (
        connection.consumer.clone(),
        connection.consumed_port.clone(),
        connection.producer.clone(),
        connection.produced_port.clone(),
        connection.coefficient.to_bits(),
    )
}

/// The refusal of a wire whose keyed list repeats a key.
fn repeated_key(_: antecedent_core::canonical_order::DuplicateKey) -> antecedent_io::IoError {
    antecedent_io::IoError::Convert("a component wire repeats a key".to_owned())
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ComponentWorldWire {
    clamps: Vec<(String, f64)>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ComponentFeedbackWire {
    components: Vec<(antecedent_io::interface_contract_artifact::ContractWire, Equation)>,
    connections: Vec<ComponentConnectionWire>,
    noise_covariance: Vec<f64>,
    noise: Vec<Vec<f64>>,
    initial: Vec<f64>,
    worlds: Vec<ComponentWorldWire>,
    policy: SolvePolicy,
}

impl ComponentFeedbackWire {
    fn from_request(request: &ComponentFeedbackRequest) -> Self {
        Self {
            components: request
                .components
                .iter()
                .map(|component| {
                    (
                        antecedent_io::interface_contract_artifact::contract_to_wire(
                            &component.interface,
                        ),
                        component.equation.clone(),
                    )
                })
                .collect(),
            connections: request
                .connections
                .iter()
                .map(|connection| ComponentConnectionWire {
                    producer: connection.ports.producer.clone(),
                    produced_port: connection.ports.produced_port.clone(),
                    consumer: connection.ports.consumer.clone(),
                    consumed_port: connection.ports.consumed_port.clone(),
                    coefficient: connection.coefficient,
                })
                .collect(),
            noise_covariance: request.noise_covariance.clone(),
            noise: request.noise.clone(),
            initial: request.initial.clone(),
            worlds: request
                .worlds
                .iter()
                .map(|world| ComponentWorldWire { clamps: world.clamps.clone() })
                .collect(),
            policy: request.policy,
        }
    }

    /// The wire in the order the compiler reads it: components by name, connections by
    /// (consumer, consumed port, producer, produced port). Worlds stay in order.
    ///
    /// A repeated component name or connection is refused (the compiler refuses it too), so the
    /// listed order never reaches the digest through a tie.
    fn digest(&self, encoding: IdentityEncoding) -> Result<[u8; 32], antecedent_io::IoError> {
        Ok(match encoding {
            IdentityEncoding::Current => {
                let mut wire = self.clone();
                wire.components = antecedent_core::canonical_order::by_unique_key(
                    wire.components,
                    |(component, _)| component.component.clone(),
                )
                .map_err(repeated_key)?;
                wire.connections = antecedent_core::canonical_order::by_unique_key(
                    wire.connections,
                    owned_connection_key,
                )
                .map_err(repeated_key)?;
                CanonicalWriter::digest_bytes(
                    JOINT_COMPONENT_WIRE_TAG,
                    &antecedent_io::to_cbor(&wire)?,
                )
            }
            IdentityEncoding::V1 => CanonicalWriter::digest_bytes(
                JOINT_COMPONENT_WIRE_TAG_V1,
                &antecedent_io::to_cbor(self)?,
            ),
        })
    }

    fn to_request(&self) -> Result<ComponentFeedbackRequest, JointComponentPosteriorError> {
        let components = self
            .components
            .iter()
            .map(|(wire, equation)| {
                let interface = antecedent_io::interface_contract_artifact::contract_from_wire(
                    wire,
                )
                .map_err(|_| {
                    JointComponentPosteriorError::Invalid("invalid component interface wire")
                })?;
                Ok(ScalarFeedbackComponent { interface, equation: equation.clone() })
            })
            .collect::<Result<Vec<_>, JointComponentPosteriorError>>()?;
        Ok(ComponentFeedbackRequest {
            components,
            connections: self
                .connections
                .iter()
                .map(|connection| FeedbackConnection {
                    ports: ComponentConnection::new(
                        connection.producer.as_str(),
                        connection.produced_port.as_str(),
                        connection.consumer.as_str(),
                        connection.consumed_port.as_str(),
                    ),
                    coefficient: connection.coefficient,
                })
                .collect(),
            noise_covariance: self.noise_covariance.clone(),
            noise: self.noise.clone(),
            initial: self.initial.clone(),
            worlds: self
                .worlds
                .iter()
                .map(|world| ComponentFeedbackWorld { clamps: world.clamps.clone() })
                .collect(),
            policy: self.policy,
            factual: None,
        })
    }
}

/// Refusal of a checked connected-component posterior handoff.
#[derive(Debug, thiserror::Error)]
pub enum JointComponentPosteriorError {
    /// Component interfaces, connections or cyclic preparation refused.
    #[error("connected component posterior: {0}")]
    Component(#[from] ComponentFeedbackError),
    /// The jointly fitted posterior or its decision refused.
    #[error("connected component posterior: {0}")]
    Posterior(#[from] super::cyclic_posterior_action_decision::CyclicPosteriorDecisionError),
    /// Portable encoding or decoding failed.
    #[error("connected component posterior artifact: {0}")]
    Io(#[from] antecedent_io::IoError),
    /// An unsupported or inconsistent binding was supplied.
    ///
    /// A support-gate refusal of the route's unit (`gate_program`) carries
    /// the gate's `reason=not_supported: …` message here and keeps that class: it displays
    /// and reports the `cyclic_component.not_supported` detail and the `not_supported` code.
    #[error("{}: {}", crate::analysis::cyclic::component_detail(.0), .0)]
    Invalid(&'static str),
}

impl JointComponentPosteriorError {
    /// Stable refusal detail, when the refusal originated in this route rather than in a
    /// wrapped model, contract, chain or artifact refusal.
    #[must_use]
    pub fn detail(&self) -> Option<&'static str> {
        match self {
            Self::Invalid(message) => Some(crate::analysis::cyclic::component_detail(message)),
            _ => None,
        }
    }

    /// Stable top-level refusal code of [`Self::detail`].
    #[must_use]
    pub fn reason_code(&self) -> Option<&'static str> {
        match self {
            Self::Invalid(message) => Some(crate::analysis::cyclic::invalid_code(message)),
            _ => None,
        }
    }
}

/// Checked component graph and its shared-data, jointly fitted action program.
#[derive(Clone, Debug)]
pub struct CompiledJointComponentPosteriorDecision {
    component_wire: ComponentFeedbackWire,
    schedule: ComponentJointPosteriorSchedule,
    outputs: Vec<super::cyclic_action_world_decision::CyclicDecisionOutput>,
    contract: antecedent_design::decision_contract::DecisionContract,
    posterior: super::cyclic_posterior_action_decision::CompiledCyclicPosteriorDecision,
    lowered: Arc<LoweredProgram>,
}

/// Candidate of a component posterior decision for a prospective coverage experiment.
#[derive(Clone, Debug)]
pub struct JointComponentCalibrationCandidate {
    /// Complete fit and paired decision of the executed route.
    pub result: JointComponentPosteriorDecisionResult,
    /// Executed route, fixed pre-fit scope and posterior schedule of a future record.
    pub basis: CalibrationBasis,
}

/// Candidate of a bounded component posterior decision for a prospective coverage experiment.
pub struct BoundedComponentCalibrationCandidate {
    /// Complete fit, logistic transform and paired decision of the executed route.
    pub result: BoundedComponentPosteriorDecisionResult,
    /// Executed route, fixed pre-fit scope and posterior schedule of a future record.
    pub basis: CalibrationBasis,
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the training row count is a usize that fits u64"
)]
fn component_basis(
    query: &str,
    scope: &SemanticDigest,
    schedule: &ComponentJointPosteriorSchedule,
    level: f64,
) -> CalibrationBasis {
    let functional = format!("paired_action_world_change:scope={}", scope.to_hex());
    CalibrationBasis::new(
        [
            query,
            "Cyclic",
            "fixed",
            "tabular",
            "Bayesian",
            "cyclic_likelihood_posterior",
            "posterior_quantile",
            "",
            "iid",
            "cyclic_conditional_structure",
            functional.as_str(),
        ]
        .map(Arc::from),
        level,
        Arc::from("point"),
        schedule.training.len() as u64,
        None,
        schedule
            .chains
            .checked_mul(schedule.draws_per_chain)
            .and_then(|draws| u32::try_from(draws).ok()),
        0.0,
    )
    .with_validation("not_applicable")
}

fn check_level(level: f64) -> Result<(), JointComponentPosteriorError> {
    if level.is_finite() && level > 0.0 && level < 1.0 {
        Ok(())
    } else {
        Err(JointComponentPosteriorError::Invalid("calibration level must be in (0, 1)"))
    }
}

/// A fitted child decision and the complete component compiler identity.
#[derive(Clone, Debug)]
pub struct JointComponentPosteriorDecisionResult {
    /// The fitted posterior and decision produced by the child program.
    pub child: super::cyclic_posterior_action_decision::CyclicPosteriorDecisionResult,
    /// Identity of the outer program binding the component wire and child.
    pub lowered_program_identity: SemanticDigest,
}

impl JointComponentPosteriorDecisionResult {
    /// What the measurement records say about the products of the unit the route runs under,
    /// `propagation_chain.joint_component_posterior_decision`.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::PROPAGATION_CHAIN_JOINT_COMPONENT_POSTERIOR_DECISION,
        )
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct JointComponentPosteriorWire {
    version: u32,
    required_feature: String,
    components: ComponentFeedbackWire,
    schedule: ComponentJointPosteriorSchedule,
    outputs: Vec<super::cyclic_action_world_decision::CyclicDecisionOutput>,
    contract_artifact: Vec<u8>,
    contract_identity: String,
    program_identity: [u8; 32],
    posterior_artifact: Vec<u8>,
}

const BOUNDED_COMPONENT_FEATURE: &str = "bounded_joint_component_posterior_decision_v1";
const JOINT_COMPONENT_POSTERIOR_FEATURE: &str = "joint_component_posterior_decision_v1";

/// Compile checked connected components, one common raw evidence schedule,
/// the joint covariance and action worlds through the cyclic posterior route.
/// The component-preparation noise must be one zero placeholder row; all
/// predictive disturbances are instead generated jointly from its covariance.
///
/// # Errors
/// Invalid component ports, coordinate bindings, evidence or posterior schedule.
#[allow(
    clippy::too_many_lines,
    reason = "one compilation from component fits through the joint posterior program"
)]
pub fn compile_joint_component_posterior_decision(
    request: ComponentFeedbackRequest,
    schedule: ComponentJointPosteriorSchedule,
    outputs: Vec<super::cyclic_action_world_decision::CyclicDecisionOutput>,
    contract: antecedent_design::decision_contract::DecisionContract,
    ctx: &ExecutionContext,
) -> Result<CompiledJointComponentPosteriorDecision, JointComponentPosteriorError> {
    compile_joint_component_posterior_decision_encoded(
        request,
        schedule,
        outputs,
        contract,
        IdentityEncoding::Current,
        ctx,
    )
}

#[allow(
    clippy::too_many_lines,
    reason = "one compilation from component fits through the joint posterior program"
)]
fn compile_joint_component_posterior_decision_encoded(
    request: ComponentFeedbackRequest,
    schedule: ComponentJointPosteriorSchedule,
    outputs: Vec<super::cyclic_action_world_decision::CyclicDecisionOutput>,
    contract: antecedent_design::decision_contract::DecisionContract,
    encoding: IdentityEncoding,
    ctx: &ExecutionContext,
) -> Result<CompiledJointComponentPosteriorDecision, JointComponentPosteriorError> {
    if request.factual.is_some()
        || request.noise.len() != 1
        || request.noise[0].iter().any(|value| *value != 0.0)
    {
        return Err(JointComponentPosteriorError::Invalid(
            "posterior handoff requires one zero placeholder noise row and no factual state",
        ));
    }
    if request.components.iter().any(|component| {
        component.interface.produces.iter().any(|port| {
            !matches!(port.support, antecedent_contract::interface_contract::SupportDomain::Real)
        }) || component.interface.consumes.iter().any(|port| {
            !matches!(port.support, antecedent_contract::interface_contract::SupportDomain::Real)
        })
    }) {
        return Err(JointComponentPosteriorError::Invalid(
            "joint posterior handoff requires finite real component ports",
        ));
    }
    let wire = ComponentFeedbackWire::from_request(&request);
    let declarations = request.components.clone();
    let prepared = prepare_component_feedback_inner(request, None, encoding, ctx)?;
    for output in &outputs {
        let name = prepared
            .order
            .get(output.equation)
            .ok_or(JointComponentPosteriorError::Invalid("output component is absent"))?;
        let component = declarations
            .iter()
            .find(|component| &component.interface.component == name)
            .ok_or(JointComponentPosteriorError::Invalid("output component interface is absent"))?;
        let port = component
            .interface
            .produces
            .first()
            .ok_or(JointComponentPosteriorError::Invalid("output port is absent"))?;
        let quantity: antecedent_contract::ScientificQuantity =
            output.quantity.clone().try_into().map_err(|_| {
                JointComponentPosteriorError::Invalid("output coordinate is invalid")
            })?;
        let mut declared = port.quantity.clone();
        // Each action world changes regime; all other scientific coordinate
        // fields, including variable identity, come from the checked port.
        declared.regime_id.clone_from(&quantity.regime_id);
        declared.require_same_coordinate(&quantity).map_err(|_| {
            JointComponentPosteriorError::Invalid("output coordinate differs from component port")
        })?;
    }
    let cyclic = prepared.prepared.request();
    let posterior_request =
        super::cyclic_posterior_action_decision::CyclicPosteriorDecisionRequest {
            model: cyclic.model.clone(),
            parameters: schedule.parameters.clone(),
            training: schedule.training.clone(),
            prior_sd: schedule.prior_sd,
            chains: schedule.chains,
            warmup: schedule.warmup,
            draws_per_chain: schedule.draws_per_chain,
            proposal_scale: schedule.proposal_scale,
            worlds: cyclic.worlds.clone(),
            initial: cyclic.initial.clone(),
            solve_policy: cyclic.policy,
        };
    let posterior =
        super::cyclic_posterior_action_decision::compile_cyclic_component_posterior_decision(
            posterior_request,
            outputs.clone(),
            contract.clone(),
            ctx,
        )?;
    let component_bytes = antecedent_io::to_cbor(&wire)?;
    let component_digest = wire.digest(encoding)?;
    let mut writer = CanonicalWriter::new("antecedent.joint_component_posterior.question.v1");
    writer
        .text(JOINT_COMPONENT_POSTERIOR_FEATURE)
        .bytes(&component_digest)
        .bytes(posterior.lowered().identity().as_bytes())
        .bytes(&antecedent_io::to_cbor(&outputs)?);
    let query = writer.finish();
    let mut scientific = posterior.lowered().scientific().clone();
    scientific.target = ProblemTarget::QueryFunctional {
        kind: FunctionalKind::PropagatedChain,
        outcome: None,
        query,
    };
    scientific.plan_id = Arc::from("joint_component_posterior_decision.v1");
    scientific.source_digest = Some(component_digest);
    let identification = IdentificationLayer::NonGraphical(Arc::new(
        NonGraphicalIdentification::SharedEvidenceContract { contract: query },
    ));
    let mut evidence = posterior.lowered().evidence().clone();
    let mut sources = evidence.sources.to_vec();
    sources.push(EvidenceSourceRef {
        role: EvidenceRole::ChainSource,
        digest: Some(component_digest),
    });
    evidence.sources = Arc::from(sources);
    let mut operators = posterior.lowered().physical().operators().to_vec();
    operators.push(
        antecedent_core::PhysicalOperator::declare(antecedent_core::PhysicalEffect::Read)
            .estimates(
                antecedent_core::ByteEstimates::absent().with_output(component_bytes.len() as u64),
            )
            .build()
            .map_err(|_| {
                JointComponentPosteriorError::Invalid("component wire read cannot be lowered")
            })?,
    );
    let physical = PhysicalLayer {
        operators: Arc::from(operators),
        design: posterior.lowered().physical().design(),
    };
    let lowered = Arc::new(
        StandaloneCompositionLoweredParts {
            cell: ProgramCell::JointComponentPosteriorDecision,
            scientific,
            identification,
            statistical: posterior.lowered().statistical().clone(),
            evidence,
            physical,
            claim: *posterior.lowered().claim(),
        }
        .finish(),
    );
    let plan = CompiledJointComponentPosteriorDecision {
        component_wire: wire,
        schedule,
        outputs,
        contract,
        posterior,
        lowered,
    };
    let _admission = gate_program(ctx, &plan)
        .map_err(|refusal| JointComponentPosteriorError::Invalid(refusal.message()))?;
    Ok(plan)
}

impl crate::analysis::program_handle::CompiledProgramHandle
    for CompiledJointComponentPosteriorDecision
{
    fn program(&self) -> &Arc<LoweredProgram> {
        &self.lowered
    }
}

impl CompiledJointComponentPosteriorDecision {
    /// Outer six-layer program binding the full checked component declaration.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        &self.lowered
    }

    /// Inspect the whole compiled route without fitting.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        crate::analysis::program_handle::CompiledProgramHandle::plan_view(self)
    }

    /// Refit the common evidence schedule and solve all paired action worlds.
    /// Connected calibration is unmeasured.
    ///
    /// # Errors
    /// Fit, posterior diagnostics, equilibrium or decision refusal.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<JointComponentPosteriorDecisionResult, JointComponentPosteriorError> {
        let publication = gate_program(ctx, self)
            .map_err(|refusal| JointComponentPosteriorError::Invalid(refusal.message()))?;
        // The child compiles its fitted chain, which a lowered dispatch refuses as reentry, so
        // it runs under the caller's context.
        let child = self.posterior.execute(ctx)?;
        publication.finish(Ok(JointComponentPosteriorDecisionResult {
            child,
            lowered_program_identity: self.lowered.identity(),
        }))
    }

    /// Execute the route and expose its basis for a prospective coverage experiment at the
    /// nominal interval `level` of the published paired draws. The event to score is
    /// containment of the planted paired change; this earns no claim.
    ///
    /// # Errors
    /// A level outside `(0, 1)` or any refusal of the fit or decision.
    pub fn calibration_candidate(
        &self,
        level: f64,
        ctx: &ExecutionContext,
    ) -> Result<JointComponentCalibrationCandidate, JointComponentPosteriorError> {
        check_level(level)?;
        let scope = self.posterior.decision_reliability_scope()?;
        let result = self.execute(ctx)?;
        let basis =
            component_basis("JointComponentPosteriorDecision", &scope, &self.schedule, level);
        Ok(JointComponentCalibrationCandidate { result, basis })
    }

    /// Reexecute and seal both the checked component declarations and joint fit.
    ///
    /// # Errors
    /// A changed result or oversized portable artifact.
    pub fn export(
        &self,
        result: &JointComponentPosteriorDecisionResult,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, JointComponentPosteriorError> {
        if result.lowered_program_identity != self.lowered.identity() {
            return Err(JointComponentPosteriorError::Invalid(
                "component execution program differs",
            ));
        }
        let contract = antecedent_design::decision_artifact::DecisionContractArtifact::new(
            self.contract.clone(),
        )
        .map_err(super::cyclic_posterior_action_decision::CyclicPosteriorDecisionError::from)?;
        let bytes = antecedent_io::to_cbor(&JointComponentPosteriorWire {
            version: 1,
            required_feature: JOINT_COMPONENT_POSTERIOR_FEATURE.into(),
            components: self.component_wire.clone(),
            schedule: self.schedule.clone(),
            outputs: self.outputs.clone(),
            contract_identity: contract.identity().into(),
            contract_artifact: contract.to_bytes("joint-component-contract")?,
            program_identity: *self.lowered().identity().as_bytes(),
            posterior_artifact: self.posterior.export(
                &result.child,
                "joint-component-posterior",
                ctx,
            )?,
        })?;
        if bytes.len() > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) {
            return Err(JointComponentPosteriorError::Invalid(
                crate::analysis::cyclic::ARTIFACT_CEILING_MESSAGE,
            ));
        }
        Ok(antecedent_io_core::compiled_study::export_family_artifact(
            JOINT_COMPONENT_POSTERIOR_FEATURE,
            &[&self.lowered.identity().to_hex()],
            bytes,
        )?)
    }
}

/// Recheck the component interfaces and coupling, recompile the joint posterior,
/// refit shared raw evidence and independently verify the portable result.
///
/// # Errors
/// Changed feature, component binding, compiler identity, fit or decision.
pub fn consume_joint_component_posterior_decision(
    bytes: &[u8],
    expected_program: SemanticDigest,
    ctx: &ExecutionContext,
) -> Result<JointComponentPosteriorDecisionResult, JointComponentPosteriorError> {
    let family = super::family_container::unseal_io(bytes, JOINT_COMPONENT_POSTERIOR_FEATURE)?;
    let bytes = family.as_slice();
    if bytes.len() > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) {
        return Err(JointComponentPosteriorError::Invalid(
            crate::analysis::cyclic::ARTIFACT_CEILING_MESSAGE,
        ));
    }
    let wire: JointComponentPosteriorWire = antecedent_io::from_cbor(bytes)?;
    if wire.version != 1
        || wire.required_feature != JOINT_COMPONENT_POSTERIOR_FEATURE
        || wire.program_identity != *expected_program.as_bytes()
    {
        return Err(JointComponentPosteriorError::Invalid(
            "component posterior feature or program differs",
        ));
    }
    let contract = antecedent_design::decision_artifact::DecisionContractArtifact::from_bytes(
        &wire.contract_artifact,
        &wire.contract_identity,
    )?;
    // A handoff exported under the released identity encoding recompiles under it.
    let compile = |encoding| {
        compile_joint_component_posterior_decision_encoded(
            wire.components.to_request()?,
            wire.schedule.clone(),
            wire.outputs.clone(),
            contract.contract().clone(),
            encoding,
            ctx,
        )
    };
    let mut plan = compile(IdentityEncoding::Current)?;
    if plan.lowered().identity() != expected_program {
        plan = compile(IdentityEncoding::V1)?;
    }
    if plan.lowered().identity() != expected_program {
        return Err(JointComponentPosteriorError::Invalid(
            "recompiled component posterior differs",
        ));
    }
    let child =
        super::cyclic_posterior_action_decision::consume_cyclic_component_posterior_decision(
            &wire.posterior_artifact,
            plan.posterior.lowered().identity(),
            ctx,
        )?;
    Ok(JointComponentPosteriorDecisionResult {
        child,
        lowered_program_identity: plan.lowered.identity(),
    })
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct VectorComponentOutputWire {
    produced_port: String,
    equation: Equation,
    consumed_ports: Vec<String>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct VectorComponentWire {
    interface: antecedent_io::interface_contract_artifact::ContractWire,
    outputs: Vec<VectorComponentOutputWire>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct VectorComponentConnectionWire {
    ports: ComponentConnectionWire,
    consumer_output: String,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct VectorComponentFeedbackWire {
    components: Vec<VectorComponentWire>,
    connections: Vec<VectorComponentConnectionWire>,
    noise_covariance: Vec<f64>,
    noise: Vec<Vec<f64>>,
    initial: Vec<f64>,
    worlds: Vec<ComponentWorldWire>,
    policy: SolvePolicy,
}

impl VectorComponentFeedbackWire {
    fn from_request(request: &VectorFeedbackRequest) -> Self {
        Self {
            components: request
                .components
                .iter()
                .map(|component| VectorComponentWire {
                    interface: antecedent_io::interface_contract_artifact::contract_to_wire(
                        &component.interface,
                    ),
                    outputs: component
                        .outputs
                        .iter()
                        .map(|output| VectorComponentOutputWire {
                            produced_port: output.produced_port.clone(),
                            equation: output.equation.clone(),
                            consumed_ports: output.consumed_ports.clone(),
                        })
                        .collect(),
                })
                .collect(),
            connections: request
                .connections
                .iter()
                .map(|connection| VectorComponentConnectionWire {
                    ports: ComponentConnectionWire {
                        producer: connection.ports.producer.clone(),
                        produced_port: connection.ports.produced_port.clone(),
                        consumer: connection.ports.consumer.clone(),
                        consumed_port: connection.ports.consumed_port.clone(),
                        coefficient: connection.coefficient,
                    },
                    consumer_output: connection.consumer_output.clone(),
                })
                .collect(),
            noise_covariance: request.noise_covariance.clone(),
            noise: request.noise.clone(),
            initial: request.initial.clone(),
            worlds: request
                .worlds
                .iter()
                .map(|world| ComponentWorldWire { clamps: world.clamps.clone() })
                .collect(),
            policy: request.policy,
        }
    }

    /// The wire in the order the compiler reads it: components by name, each component's
    /// outputs by produced port and their consumed ports by name, connections by their ports and
    /// consumer output. Worlds stay in order.
    ///
    /// A repeated component, output, consumed port or connection is refused (the compiler
    /// refuses it too), so the listed order never reaches the digest through a tie.
    fn digest(&self, encoding: IdentityEncoding) -> Result<[u8; 32], antecedent_io::IoError> {
        Ok(match encoding {
            IdentityEncoding::Current => {
                let mut wire = self.clone();
                for component in &mut wire.components {
                    for output in &mut component.outputs {
                        output.consumed_ports = antecedent_core::canonical_order::by_unique_key(
                            std::mem::take(&mut output.consumed_ports),
                            Clone::clone,
                        )
                        .map_err(repeated_key)?;
                    }
                    component.outputs = antecedent_core::canonical_order::by_unique_key(
                        std::mem::take(&mut component.outputs),
                        |output| output.produced_port.clone(),
                    )
                    .map_err(repeated_key)?;
                }
                wire.components =
                    antecedent_core::canonical_order::by_unique_key(wire.components, |component| {
                        component.interface.component.clone()
                    })
                    .map_err(repeated_key)?;
                wire.connections = antecedent_core::canonical_order::by_unique_key(
                    wire.connections,
                    |connection| {
                        (
                            owned_connection_key(&connection.ports),
                            connection.consumer_output.clone(),
                        )
                    },
                )
                .map_err(repeated_key)?;
                CanonicalWriter::digest_bytes(
                    JOINT_VECTOR_COMPONENT_WIRE_TAG,
                    &antecedent_io::to_cbor(&wire)?,
                )
            }
            IdentityEncoding::V1 => CanonicalWriter::digest_bytes(
                JOINT_VECTOR_COMPONENT_WIRE_TAG_V1,
                &antecedent_io::to_cbor(self)?,
            ),
        })
    }

    fn to_request(&self) -> Result<VectorFeedbackRequest, JointComponentPosteriorError> {
        let components = self
            .components
            .iter()
            .map(|component| {
                let interface = antecedent_io::interface_contract_artifact::contract_from_wire(
                    &component.interface,
                )
                .map_err(|_| {
                    JointComponentPosteriorError::Invalid("invalid vector component interface wire")
                })?;
                Ok(VectorFeedbackComponent {
                    interface,
                    outputs: component
                        .outputs
                        .iter()
                        .map(|output| VectorFeedbackOutput {
                            produced_port: output.produced_port.clone(),
                            equation: output.equation.clone(),
                            consumed_ports: output.consumed_ports.clone(),
                        })
                        .collect(),
                })
            })
            .collect::<Result<Vec<_>, JointComponentPosteriorError>>()?;
        Ok(VectorFeedbackRequest {
            components,
            connections: self
                .connections
                .iter()
                .map(|connection| VectorFeedbackConnection {
                    ports: ComponentConnection::new(
                        connection.ports.producer.as_str(),
                        connection.ports.produced_port.as_str(),
                        connection.ports.consumer.as_str(),
                        connection.ports.consumed_port.as_str(),
                    ),
                    consumer_output: connection.consumer_output.clone(),
                    coefficient: connection.ports.coefficient,
                })
                .collect(),
            noise_covariance: self.noise_covariance.clone(),
            noise: self.noise.clone(),
            initial: self.initial.clone(),
            worlds: self
                .worlds
                .iter()
                .map(|world| ComponentFeedbackWorld { clamps: world.clamps.clone() })
                .collect(),
            policy: self.policy,
            factual: None,
        })
    }
}

/// Checked multi-output component graph and its shared-data joint action program.
#[derive(Clone, Debug)]
pub struct CompiledJointVectorComponentPosteriorDecision {
    component_wire: VectorComponentFeedbackWire,
    schedule: ComponentJointPosteriorSchedule,
    outputs: Vec<super::cyclic_action_world_decision::CyclicDecisionOutput>,
    contract: antecedent_design::decision_contract::DecisionContract,
    posterior: super::cyclic_posterior_action_decision::CompiledCyclicPosteriorDecision,
    lowered: Arc<LoweredProgram>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct JointVectorComponentPosteriorWire {
    version: u32,
    required_feature: String,
    components: VectorComponentFeedbackWire,
    schedule: ComponentJointPosteriorSchedule,
    outputs: Vec<super::cyclic_action_world_decision::CyclicDecisionOutput>,
    contract_artifact: Vec<u8>,
    contract_identity: String,
    program_identity: [u8; 32],
    posterior_artifact: Vec<u8>,
}

const JOINT_VECTOR_COMPONENT_POSTERIOR_FEATURE: &str =
    "joint_vector_component_posterior_decision_v1";

/// Compile checked connected components, one common raw evidence schedule,
/// the joint covariance and action worlds through the cyclic posterior route.
/// The component-preparation noise must be one zero placeholder row; all
/// predictive disturbances are instead generated jointly from its covariance.
///
/// # Errors
/// Invalid component ports, coordinate bindings, evidence or posterior schedule.
#[allow(
    clippy::too_many_lines,
    reason = "one compilation from component fits through the joint posterior program"
)]
pub fn compile_joint_vector_component_posterior_decision(
    request: VectorFeedbackRequest,
    schedule: ComponentJointPosteriorSchedule,
    outputs: Vec<super::cyclic_action_world_decision::CyclicDecisionOutput>,
    contract: antecedent_design::decision_contract::DecisionContract,
    ctx: &ExecutionContext,
) -> Result<CompiledJointVectorComponentPosteriorDecision, JointComponentPosteriorError> {
    compile_joint_vector_component_posterior_decision_encoded(
        request,
        schedule,
        outputs,
        contract,
        IdentityEncoding::Current,
        ctx,
    )
}

#[allow(
    clippy::too_many_lines,
    reason = "one compilation from component fits through the joint posterior program"
)]
fn compile_joint_vector_component_posterior_decision_encoded(
    request: VectorFeedbackRequest,
    schedule: ComponentJointPosteriorSchedule,
    outputs: Vec<super::cyclic_action_world_decision::CyclicDecisionOutput>,
    contract: antecedent_design::decision_contract::DecisionContract,
    encoding: IdentityEncoding,
    ctx: &ExecutionContext,
) -> Result<CompiledJointVectorComponentPosteriorDecision, JointComponentPosteriorError> {
    if request.factual.is_some()
        || request.noise.len() != 1
        || request.noise[0].iter().any(|value| *value != 0.0)
    {
        return Err(JointComponentPosteriorError::Invalid(
            "posterior handoff requires one zero placeholder noise row and no factual state",
        ));
    }
    if request.components.iter().any(|component| {
        component.interface.produces.iter().any(|port| {
            !matches!(port.support, antecedent_contract::interface_contract::SupportDomain::Real)
        }) || component.interface.consumes.iter().any(|port| {
            !matches!(port.support, antecedent_contract::interface_contract::SupportDomain::Real)
        })
    }) {
        return Err(JointComponentPosteriorError::Invalid(
            "joint posterior handoff requires finite real component ports",
        ));
    }
    let wire = VectorComponentFeedbackWire::from_request(&request);
    let declarations = request.components.clone();
    let prepared = prepare_vector_component_feedback_inner(request, None, encoding, ctx)?;
    for output in &outputs {
        let name = prepared
            .order
            .get(output.equation)
            .ok_or(JointComponentPosteriorError::Invalid("output component port is absent"))?;
        let port = declarations
            .iter()
            .find_map(|component| {
                component.interface.produces.iter().find(|port| {
                    format!("{}::{}", component.interface.component, port.name) == *name
                })
            })
            .ok_or(JointComponentPosteriorError::Invalid(
                "output component port interface is absent",
            ))?;
        let quantity: antecedent_contract::ScientificQuantity =
            output.quantity.clone().try_into().map_err(|_| {
                JointComponentPosteriorError::Invalid("output coordinate is invalid")
            })?;
        let mut declared = port.quantity.clone();
        declared.regime_id.clone_from(&quantity.regime_id);
        declared.require_same_coordinate(&quantity).map_err(|_| {
            JointComponentPosteriorError::Invalid("output coordinate differs from component port")
        })?;
    }
    let cyclic = prepared.prepared.request();
    let posterior_request =
        super::cyclic_posterior_action_decision::CyclicPosteriorDecisionRequest {
            model: cyclic.model.clone(),
            parameters: schedule.parameters.clone(),
            training: schedule.training.clone(),
            prior_sd: schedule.prior_sd,
            chains: schedule.chains,
            warmup: schedule.warmup,
            draws_per_chain: schedule.draws_per_chain,
            proposal_scale: schedule.proposal_scale,
            worlds: cyclic.worlds.clone(),
            initial: cyclic.initial.clone(),
            solve_policy: cyclic.policy,
        };
    let posterior =
        super::cyclic_posterior_action_decision::compile_cyclic_component_posterior_decision(
            posterior_request,
            outputs.clone(),
            contract.clone(),
            ctx,
        )?;
    let component_bytes = antecedent_io::to_cbor(&wire)?;
    let component_digest = wire.digest(encoding)?;
    let mut writer =
        CanonicalWriter::new("antecedent.joint_vector_component_posterior.question.v1");
    writer
        .text(JOINT_VECTOR_COMPONENT_POSTERIOR_FEATURE)
        .bytes(&component_digest)
        .bytes(posterior.lowered().identity().as_bytes())
        .bytes(&antecedent_io::to_cbor(&outputs)?);
    let query = writer.finish();
    let mut scientific = posterior.lowered().scientific().clone();
    scientific.target = ProblemTarget::QueryFunctional {
        kind: FunctionalKind::PropagatedChain,
        outcome: None,
        query,
    };
    scientific.plan_id = Arc::from("joint_vector_component_posterior_decision.v1");
    scientific.source_digest = Some(component_digest);
    let identification = IdentificationLayer::NonGraphical(Arc::new(
        NonGraphicalIdentification::SharedEvidenceContract { contract: query },
    ));
    let mut evidence = posterior.lowered().evidence().clone();
    let mut sources = evidence.sources.to_vec();
    sources.push(EvidenceSourceRef {
        role: EvidenceRole::ChainSource,
        digest: Some(component_digest),
    });
    evidence.sources = Arc::from(sources);
    let mut operators = posterior.lowered().physical().operators().to_vec();
    operators.push(
        antecedent_core::PhysicalOperator::declare(antecedent_core::PhysicalEffect::Read)
            .estimates(
                antecedent_core::ByteEstimates::absent().with_output(component_bytes.len() as u64),
            )
            .build()
            .map_err(|_| {
                JointComponentPosteriorError::Invalid("component wire read cannot be lowered")
            })?,
    );
    let physical = PhysicalLayer {
        operators: Arc::from(operators),
        design: posterior.lowered().physical().design(),
    };
    let lowered = Arc::new(
        StandaloneCompositionLoweredParts {
            cell: ProgramCell::JointComponentPosteriorDecision,
            scientific,
            identification,
            statistical: posterior.lowered().statistical().clone(),
            evidence,
            physical,
            claim: *posterior.lowered().claim(),
        }
        .finish(),
    );
    let plan = CompiledJointVectorComponentPosteriorDecision {
        component_wire: wire,
        schedule,
        outputs,
        contract,
        posterior,
        lowered,
    };
    let _admission = gate_program(ctx, &plan)
        .map_err(|refusal| JointComponentPosteriorError::Invalid(refusal.message()))?;
    Ok(plan)
}

impl crate::analysis::program_handle::CompiledProgramHandle
    for CompiledJointVectorComponentPosteriorDecision
{
    fn program(&self) -> &Arc<LoweredProgram> {
        &self.lowered
    }
}

impl CompiledJointVectorComponentPosteriorDecision {
    /// Outer six-layer program binding the full checked component declaration.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        &self.lowered
    }

    /// Inspect the whole compiled route without fitting.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        crate::analysis::program_handle::CompiledProgramHandle::plan_view(self)
    }

    /// Refit the common evidence schedule and solve all paired action worlds.
    /// Connected calibration is unmeasured.
    ///
    /// # Errors
    /// Fit, posterior diagnostics, equilibrium or decision refusal.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<JointComponentPosteriorDecisionResult, JointComponentPosteriorError> {
        let publication = gate_program(ctx, self)
            .map_err(|refusal| JointComponentPosteriorError::Invalid(refusal.message()))?;
        let child = self.posterior.execute(ctx)?;
        publication.finish(Ok(JointComponentPosteriorDecisionResult {
            child,
            lowered_program_identity: self.lowered.identity(),
        }))
    }

    /// Reexecute and seal both the checked component declarations and joint fit.
    ///
    /// # Errors
    /// A changed result or oversized portable artifact.
    pub fn export(
        &self,
        result: &JointComponentPosteriorDecisionResult,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, JointComponentPosteriorError> {
        if result.lowered_program_identity != self.lowered.identity() {
            return Err(JointComponentPosteriorError::Invalid(
                "component execution program differs",
            ));
        }
        let contract = antecedent_design::decision_artifact::DecisionContractArtifact::new(
            self.contract.clone(),
        )
        .map_err(super::cyclic_posterior_action_decision::CyclicPosteriorDecisionError::from)?;
        let bytes = antecedent_io::to_cbor(&JointVectorComponentPosteriorWire {
            version: 1,
            required_feature: JOINT_VECTOR_COMPONENT_POSTERIOR_FEATURE.into(),
            components: self.component_wire.clone(),
            schedule: self.schedule.clone(),
            outputs: self.outputs.clone(),
            contract_identity: contract.identity().into(),
            contract_artifact: contract.to_bytes("joint-component-contract")?,
            program_identity: *self.lowered().identity().as_bytes(),
            posterior_artifact: self.posterior.export(
                &result.child,
                "joint-component-posterior",
                ctx,
            )?,
        })?;
        if bytes.len() > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) {
            return Err(JointComponentPosteriorError::Invalid(
                crate::analysis::cyclic::ARTIFACT_CEILING_MESSAGE,
            ));
        }
        Ok(antecedent_io_core::compiled_study::export_family_artifact(
            JOINT_VECTOR_COMPONENT_POSTERIOR_FEATURE,
            &[&self.lowered.identity().to_hex()],
            bytes,
        )?)
    }
}

/// Recheck the component interfaces and coupling, recompile the joint posterior,
/// refit shared raw evidence and independently verify the portable result.
///
/// # Errors
/// Changed feature, component binding, compiler identity, fit or decision.
pub fn consume_joint_vector_component_posterior_decision(
    bytes: &[u8],
    expected_program: SemanticDigest,
    ctx: &ExecutionContext,
) -> Result<JointComponentPosteriorDecisionResult, JointComponentPosteriorError> {
    let family =
        super::family_container::unseal_io(bytes, JOINT_VECTOR_COMPONENT_POSTERIOR_FEATURE)?;
    let bytes = family.as_slice();
    if bytes.len() > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) {
        return Err(JointComponentPosteriorError::Invalid(
            crate::analysis::cyclic::ARTIFACT_CEILING_MESSAGE,
        ));
    }
    let wire: JointVectorComponentPosteriorWire = antecedent_io::from_cbor(bytes)?;
    if wire.version != 1
        || wire.required_feature != JOINT_VECTOR_COMPONENT_POSTERIOR_FEATURE
        || wire.program_identity != *expected_program.as_bytes()
    {
        return Err(JointComponentPosteriorError::Invalid(
            "component posterior feature or program differs",
        ));
    }
    let contract = antecedent_design::decision_artifact::DecisionContractArtifact::from_bytes(
        &wire.contract_artifact,
        &wire.contract_identity,
    )?;
    // A handoff exported under the released identity encoding recompiles under it.
    let compile = |encoding| {
        compile_joint_vector_component_posterior_decision_encoded(
            wire.components.to_request()?,
            wire.schedule.clone(),
            wire.outputs.clone(),
            contract.contract().clone(),
            encoding,
            ctx,
        )
    };
    let mut plan = compile(IdentityEncoding::Current)?;
    if plan.lowered().identity() != expected_program {
        plan = compile(IdentityEncoding::V1)?;
    }
    if plan.lowered().identity() != expected_program {
        return Err(JointComponentPosteriorError::Invalid(
            "recompiled component posterior differs",
        ));
    }
    let child =
        super::cyclic_posterior_action_decision::consume_cyclic_component_posterior_decision(
            &wire.posterior_artifact,
            plan.posterior.lowered().identity(),
            ctx,
        )?;
    Ok(JointComponentPosteriorDecisionResult {
        child,
        lowered_program_identity: plan.lowered.identity(),
    })
}

/// A bounded logistic transform of each real-valued fitted action-world output.
/// This transforms predictive outputs after fitting; the structural ports and
/// Gaussian disturbances remain real-valued and are never claimed bounded.
#[derive(Clone, Debug)]
pub struct CompiledBoundedComponentPosteriorDecision {
    inner: CompiledJointVectorComponentPosteriorDecision,
    quantities: Vec<antecedent_contract::ScientificQuantity>,
    contract: antecedent_design::decision_contract::DecisionContract,
    lowered: Arc<LoweredProgram>,
}

/// Complete fitted producer and bounded predictive action decision.
pub struct BoundedComponentPosteriorDecisionResult {
    /// Original real-valued predictive component fit and paired worlds.
    pub inner: JointComponentPosteriorDecisionResult,
    /// Logistic-transformed paired predictive law and utility.
    pub decision: super::propagation_chain_decision::ChainDecisionResult,
    /// Full compiler identity.
    pub lowered_program_identity: SemanticDigest,
    /// Always unmeasured.
    pub calibration: &'static str,
}

impl BoundedComponentPosteriorDecisionResult {
    /// What the measurement records say about the products of the unit the route runs under,
    /// `propagation_chain.bounded_component_posterior_decision`.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::PROPAGATION_CHAIN_BOUNDED_COMPONENT_POSTERIOR_DECISION,
        )
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct BoundedComponentPosteriorWire {
    version: u32,
    feature: String,
    program_identity: [u8; 32],
    inner_identity: [u8; 32],
    inner_artifact: Vec<u8>,
    quantities: Vec<antecedent_io::quantity_wire::ScientificQuantityWire>,
    contract_identity: String,
    contract_artifact: Vec<u8>,
    chain_identity: [u8; 32],
    chain_artifact: Vec<u8>,
}

/// Compile logistic bounded outputs after the real-valued joint component fit.
/// Each output retains the source variable, regime, population and functional;
/// its units must be dimensionless and transform identity `logistic`.
///
/// # Errors
/// Wrong output coordinates, action contract, or unsupported lowering.
pub fn compile_bounded_component_posterior_decision(
    inner: CompiledJointVectorComponentPosteriorDecision,
    quantities: Vec<antecedent_contract::ScientificQuantity>,
    contract: antecedent_design::decision_contract::DecisionContract,
) -> Result<CompiledBoundedComponentPosteriorDecision, JointComponentPosteriorError> {
    contract
        .validate()
        .map_err(super::cyclic_posterior_action_decision::CyclicPosteriorDecisionError::from)?;
    if quantities.len() != inner.outputs.len() || quantities.len() < 2 {
        return Err(JointComponentPosteriorError::Invalid(
            "bounded outputs must cover every paired component world",
        ));
    }
    for (quantity, output) in quantities.iter().zip(&inner.outputs) {
        let raw: antecedent_contract::ScientificQuantity =
            output.quantity.clone().try_into().map_err(|_| {
                JointComponentPosteriorError::Invalid("invalid raw component quantity")
            })?;
        let mut expected = raw.clone();
        expected.units = "dimensionless".into();
        expected.transform_id = "logistic".into();
        if expected.require_same_coordinate(quantity).is_err()
            || quantity.population_id != contract.target_population
            || quantity.horizon != contract.horizon
        {
            return Err(JointComponentPosteriorError::Invalid(
                "bounded output must be the logistic transform of its exact real port",
            ));
        }
    }
    if contract.actions.len() != quantities.len()
        || contract.actions.iter().any(|action| {
            action.inputs.len() != 1
                || !quantities
                    .iter()
                    .any(|quantity| action.inputs[0].require_same_coordinate(quantity).is_ok())
        })
    {
        return Err(JointComponentPosteriorError::Invalid(
            "bounded actions must each name an output world",
        ));
    }
    let quantity_wires: Vec<_> =
        quantities.iter().map(antecedent_io::quantity_wire::ScientificQuantityWire::from).collect();
    let mut writer = CanonicalWriter::new("antecedent.bounded_component_posterior.question.v1");
    writer
        .bytes(inner.lowered.identity().as_bytes())
        .bytes(&antecedent_io::to_cbor(&quantity_wires)?)
        .text(
            &contract.identity().map_err(
                super::cyclic_posterior_action_decision::CyclicPosteriorDecisionError::from,
            )?,
        )
        .text("logistic_after_joint_predictive_fit_v1");
    let query = writer.finish();
    let mut scientific = inner.lowered.scientific().clone();
    scientific.target =
        ProblemTarget::QueryFunctional { kind: FunctionalKind::PolicyValue, outcome: None, query };
    scientific.plan_id = Arc::from("bounded_joint_component_posterior_decision.v1");
    scientific.graph_class = "real_fitted_component_logistic_predictive_output";
    let identification = IdentificationLayer::NonGraphical(Arc::new(
        NonGraphicalIdentification::SharedEvidenceContract { contract: query },
    ));
    let mut statistical = inner.lowered.statistical().clone();
    statistical.realization = crate::planner::statistical::Realization::NestedFit {
        producer_program: inner.lowered.identity(),
        method: Arc::from("joint_component_posterior_logistic_predictive_v1"),
        law: crate::planner::statistical::NestedFitLaw::Predictive,
    };
    let mut evidence = inner.lowered.evidence().clone();
    let mut sources = evidence.sources.to_vec();
    sources.push(EvidenceSourceRef {
        role: EvidenceRole::ChainSource,
        digest: Some(*inner.lowered.identity().as_bytes()),
    });
    evidence.sources = Arc::from(sources);
    let mut operators = inner.lowered.physical().operators().to_vec();
    operators.push(
        antecedent_core::PhysicalOperator::declare(antecedent_core::PhysicalEffect::Condition)
            .build()
            .map_err(|_| {
                JointComponentPosteriorError::Invalid("bounded transform cannot be lowered")
            })?,
    );
    let lowered = Arc::new(
        StandaloneCompositionLoweredParts {
            cell: ProgramCell::BoundedComponentPosteriorDecision,
            scientific,
            identification,
            statistical,
            evidence,
            physical: PhysicalLayer {
                operators: Arc::from(operators),
                design: inner.lowered.physical().design(),
            },
            claim: *inner.lowered.claim(),
        }
        .finish(),
    );
    Ok(CompiledBoundedComponentPosteriorDecision { inner, quantities, contract, lowered })
}

impl crate::analysis::program_handle::CompiledProgramHandle
    for CompiledBoundedComponentPosteriorDecision
{
    fn program(&self) -> &Arc<LoweredProgram> {
        &self.lowered
    }
}

impl CompiledBoundedComponentPosteriorDecision {
    /// Full component, fit, transform and decision compiler program.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        &self.lowered
    }
    /// Inspect the retained program before fitting.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        crate::analysis::program_handle::CompiledProgramHandle::plan_view(self)
    }

    fn chain(
        &self,
        inner: &JointComponentPosteriorDecisionResult,
        ctx: &ExecutionContext,
    ) -> Result<super::propagation_chain_decision::ChainDecisionPlan, JointComponentPosteriorError>
    {
        use antecedent_contract::dependence::SharedFactorKind;
        use antecedent_contract::propagation_chain::{
            ChainReading, LawMeaning, StageKind, TableConstruction,
        };
        use antecedent_io::propagation_chain_record::{
            ChainJointOutputWire, ChainOpWire, ChainSourceWire, ChainStageWire, ChainUnaryWire,
            PropagationChainRecordWire,
        };
        let (columns, weights) =
            inner.child.decision.chain.joint_output_law().ok_or(
                JointComponentPosteriorError::Invalid("real fitted worlds have no joint law"),
            )?;
        if columns.len() != self.quantities.len() || weights.is_some() {
            return Err(JointComponentPosteriorError::Invalid(
                "bounded route requires unweighted aligned fitted worlds",
            ));
        }
        let alignment = inner.child.decision.chain.identity();
        let mut sources = Vec::new();
        let mut stages = Vec::new();
        let mut outputs = Vec::new();
        for (i, (column, quantity)) in columns.iter().zip(&self.quantities).enumerate() {
            let source = format!("real.world.{i}");
            let stage = format!("bounded.world.{i}");
            let values: Vec<_> = column.iter().copied().map(f64::from_bits).collect();
            sources.push(
                ChainSourceWire::draws(&source, LawMeaning::Predictive, alignment, &values)
                    .with_factor(SharedFactorKind::Model, alignment),
            );
            stages.push(ChainStageWire::new(
                &stage,
                StageKind::DerivedQuantity,
                &[&source],
                ChainOpWire::unary(ChainUnaryWire::Logistic),
            ));
            outputs.push(ChainJointOutputWire {
                stage,
                quantity: antecedent_io::quantity_wire::ScientificQuantityWire::from(quantity),
            });
        }
        let draft = PropagationChainRecordWire::draft(
            TableConstruction::JointDraws,
            ChainReading::Predictive,
            &outputs[0].stage,
            sources,
            stages,
        )
        .with_output_quantity(outputs[0].quantity.clone())
        .with_joint_outputs(outputs);
        super::propagation_chain_decision::ChainDecisionPlan::compile_action_worlds(
            draft,
            self.contract.clone(),
            ctx,
        )
        .map_err(super::cyclic_posterior_action_decision::CyclicPosteriorDecisionError::from)
        .map_err(Into::into)
    }

    /// Refit all components and evaluate logistic outputs under their shared worlds.
    ///
    /// # Errors
    /// A fit, diagnostics, equilibrium, transform or decision refusal.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<BoundedComponentPosteriorDecisionResult, JointComponentPosteriorError> {
        let publication = gate_program(ctx, self)
            .map_err(|refusal| JointComponentPosteriorError::Invalid(refusal.message()))?;
        let inner = self.inner.execute(ctx)?;
        let decision = self
            .chain(&inner, ctx)?
            .execute(ctx)
            .map_err(super::cyclic_posterior_action_decision::CyclicPosteriorDecisionError::from)?;
        publication.finish(Ok(BoundedComponentPosteriorDecisionResult {
            inner,
            decision,
            lowered_program_identity: self.lowered.identity(),
            calibration: self.unit_calibration(),
        }))
    }

    /// Execute the route and expose its basis for a prospective coverage experiment at the
    /// nominal interval `level` of the published bounded paired draws. The event to score is
    /// containment of the planted paired change on the bounded scale; this earns no claim.
    ///
    /// # Errors
    /// A level outside `(0, 1)` or any refusal of the fit, transform or decision.
    pub fn calibration_candidate(
        &self,
        level: f64,
        ctx: &ExecutionContext,
    ) -> Result<BoundedComponentCalibrationCandidate, JointComponentPosteriorError> {
        check_level(level)?;
        let scope = self.reliability_scope()?;
        let result = self.execute(ctx)?;
        let basis = component_basis(
            "BoundedComponentPosteriorDecision",
            &scope,
            &self.inner.schedule,
            level,
        );
        Ok(BoundedComponentCalibrationCandidate { result, basis })
    }

    /// Seal a fresh complete fit and transformed decision for replay.
    ///
    /// # Errors
    /// Changed fit/decision or oversized artifact.
    pub fn export(
        &self,
        result: &BoundedComponentPosteriorDecisionResult,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, JointComponentPosteriorError> {
        let live = self.execute(ctx)?;
        if result.lowered_program_identity != self.lowered.identity()
            || result.calibration != self.unit_calibration()
            || result.inner.lowered_program_identity != live.inner.lowered_program_identity
            || result.inner.child.lowered_program_identity
                != live.inner.child.lowered_program_identity
            || result.inner.child.posterior != live.inner.child.posterior
            || result.inner.child.decision.decision != live.inner.child.decision.decision
            || result.inner.child.decision.chain.identity()
                != live.inner.child.decision.chain.identity()
            || result.decision.chain.identity() != live.decision.chain.identity()
            || result.decision.decision != live.decision.decision
        {
            return Err(JointComponentPosteriorError::Invalid(
                "bounded component result differs on replay",
            ));
        }
        let contract = antecedent_design::decision_artifact::DecisionContractArtifact::new(
            self.contract.clone(),
        )
        .map_err(super::cyclic_posterior_action_decision::CyclicPosteriorDecisionError::from)?;
        let chain = self.chain(&live.inner, ctx)?;
        let bytes = antecedent_io::to_cbor(&BoundedComponentPosteriorWire {
            version: 1,
            feature: BOUNDED_COMPONENT_FEATURE.into(),
            program_identity: *self.lowered.identity().as_bytes(),
            inner_identity: *self.inner.lowered.identity().as_bytes(),
            inner_artifact: self.inner.export(&live.inner, ctx)?,
            quantities: self
                .quantities
                .iter()
                .map(antecedent_io::quantity_wire::ScientificQuantityWire::from)
                .collect(),
            contract_identity: contract.identity().into(),
            contract_artifact: contract.to_bytes("bounded-component-contract")?,
            chain_identity: *chain.lowered().identity().as_bytes(),
            chain_artifact: chain
                .export(&live.decision, "bounded-component-chain")
                .map_err(|error| JointComponentPosteriorError::Posterior(error.into()))?,
        })?;
        if bytes.len() > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) {
            return Err(JointComponentPosteriorError::Invalid(
                crate::analysis::cyclic::ARTIFACT_CEILING_MESSAGE,
            ));
        }
        Ok(antecedent_io_core::compiled_study::export_family_artifact(
            BOUNDED_COMPONENT_FEATURE,
            &[&self.lowered.identity().to_hex()],
            bytes,
        )?)
    }
}

/// Independently recompile the vector component source, refit and replay the
/// logistic action-world chain under an externally retained program identity.
///
/// # Errors
/// Changed source, fit, transform, contract or decision.
pub fn consume_bounded_component_posterior_decision(
    bytes: &[u8],
    expected: SemanticDigest,
    ctx: &ExecutionContext,
) -> Result<BoundedComponentPosteriorDecisionResult, JointComponentPosteriorError> {
    let family = super::family_container::unseal_io(bytes, BOUNDED_COMPONENT_FEATURE)?;
    let bytes = family.as_slice();
    if bytes.len() > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) {
        return Err(JointComponentPosteriorError::Invalid(
            crate::analysis::cyclic::ARTIFACT_CEILING_MESSAGE,
        ));
    }
    let wire: BoundedComponentPosteriorWire = antecedent_io::from_cbor(bytes)?;
    if wire.version != 1
        || wire.feature != BOUNDED_COMPONENT_FEATURE
        || wire.program_identity != *expected.as_bytes()
    {
        return Err(JointComponentPosteriorError::Invalid(
            "bounded component feature or identity differs",
        ));
    }
    let retained = consume_joint_vector_component_posterior_decision(
        &wire.inner_artifact,
        SemanticDigest::from_bytes(wire.inner_identity),
        ctx,
    )?;
    let inner_family = super::family_container::unseal_io(
        &wire.inner_artifact,
        JOINT_VECTOR_COMPONENT_POSTERIOR_FEATURE,
    )?;
    let inner_wire: JointVectorComponentPosteriorWire = antecedent_io::from_cbor(&inner_family)?;
    let inner_contract =
        antecedent_design::decision_artifact::DecisionContractArtifact::from_bytes(
            &inner_wire.contract_artifact,
            &inner_wire.contract_identity,
        )?;
    // An inner handoff exported under the released identity encoding recompiles under it.
    let compile_inner = |encoding| {
        compile_joint_vector_component_posterior_decision_encoded(
            inner_wire.components.to_request()?,
            inner_wire.schedule.clone(),
            inner_wire.outputs.clone(),
            inner_contract.contract().clone(),
            encoding,
            ctx,
        )
    };
    let mut inner = compile_inner(IdentityEncoding::Current)?;
    if *inner.lowered().identity().as_bytes() != wire.inner_identity {
        inner = compile_inner(IdentityEncoding::V1)?;
    }
    let contract = antecedent_design::decision_artifact::DecisionContractArtifact::from_bytes(
        &wire.contract_artifact,
        &wire.contract_identity,
    )?;
    let quantities = wire
        .quantities
        .into_iter()
        .map(|q| {
            q.try_into().map_err(|_| {
                JointComponentPosteriorError::Invalid("bounded output coordinate is invalid")
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let plan = compile_bounded_component_posterior_decision(
        inner,
        quantities,
        contract.contract().clone(),
    )?;
    if plan.lowered.identity() != expected {
        return Err(JointComponentPosteriorError::Invalid("bounded component compiler differs"));
    }
    let live = plan.execute(ctx)?;
    if live.inner.lowered_program_identity != retained.lowered_program_identity
        || live.inner.child.lowered_program_identity != retained.child.lowered_program_identity
        || live.inner.child.posterior != retained.child.posterior
        || live.inner.child.decision.chain.identity() != retained.child.decision.chain.identity()
        || live.inner.child.decision.decision != retained.child.decision.decision
        || live.decision.lowered_program_identity != SemanticDigest::from_bytes(wire.chain_identity)
    {
        return Err(JointComponentPosteriorError::Invalid(
            "bounded component inner result differs",
        ));
    }
    let replay = super::propagation_chain_decision::consume_chain_decision(
        &wire.chain_artifact,
        Some(live.decision.lowered_program_identity),
        ctx,
    )
    .map_err(super::cyclic_posterior_action_decision::CyclicPosteriorDecisionError::from)?;
    if replay.chain.identity() != live.decision.chain.identity()
        || replay.decision != live.decision.decision
    {
        return Err(JointComponentPosteriorError::Invalid("bounded component decision differs"));
    }
    Ok(live)
}

/// Prospective reliability scope for the full bounded-output decision.
pub struct BoundedComponentReliabilityCandidate {
    /// Complete fitted and transformed decision.
    pub result: BoundedComponentPosteriorDecisionResult,
    /// Exact source-bound design identity for a future reliability record.
    pub scope: SemanticDigest,
    /// Always `not_measured`.
    pub calibration: &'static str,
}

impl CompiledBoundedComponentPosteriorDecision {
    /// Fixed, pre-fit reliability scope excluding observed training values and seed.
    ///
    /// # Errors
    /// Either inner or outer criterion is not eligible, constraints are present,
    /// or the fixed declaration cannot be encoded.
    pub fn reliability_scope(&self) -> Result<SemanticDigest, JointComponentPosteriorError> {
        use antecedent_design::decision_contract::DecisionCriterion;
        if !matches!(
            self.contract.criterion,
            DecisionCriterion::PosteriorExpectedUtility | DecisionCriterion::ExpectedRegret
        ) || !self.contract.constraints.is_empty()
        {
            return Err(JointComponentPosteriorError::Invalid(
                "bounded reliability needs unconstrained expected utility or expected regret",
            ));
        }
        let inner_scope = self.inner.posterior.decision_reliability_scope()?;
        let component_bytes = antecedent_io::to_cbor(&self.inner.component_wire)?;
        let component_digest = CanonicalWriter::digest_bytes(
            "antecedent.bounded_component.reliability_component.v1",
            &component_bytes,
        );
        let quantities: Vec<_> = self
            .quantities
            .iter()
            .map(antecedent_io::quantity_wire::ScientificQuantityWire::from)
            .collect();
        let mut writer = CanonicalWriter::new("antecedent.bounded_component.reliability_scope.v1");
        writer
            .bytes(inner_scope.as_bytes())
            .bytes(&component_digest)
            .bytes(&antecedent_io::to_cbor(&quantities)?)
            .text(&self.contract.identity().map_err(
                super::cyclic_posterior_action_decision::CyclicPosteriorDecisionError::from,
            )?)
            .text("logistic_after_joint_predictive_fit_v1");
        Ok(SemanticDigest::from_bytes(writer.finish()))
    }

    /// Execute the full route and expose its pre-fit, unmeasured reliability scope.
    ///
    /// # Errors
    /// Ineligible scope or any nested fit or decision refusal.
    pub fn reliability_candidate(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<BoundedComponentReliabilityCandidate, JointComponentPosteriorError> {
        let scope = self.reliability_scope()?;
        let result = self.execute(ctx)?;
        Ok(BoundedComponentReliabilityCandidate {
            result,
            scope,
            calibration: self.unit_calibration(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn family_of(container: &[u8], feature: &str) -> Vec<u8> {
        crate::analysis::family_container::unseal_io(container, feature).unwrap()
    }

    fn sealed_as(feature: &str, family: &[u8]) -> Vec<u8> {
        crate::analysis::family_container::reseal(feature, family).unwrap()
    }
    use crate::analysis::supplied_terminal::family_unit;
    use crate::planner::lowered::ProgramCell;
    use crate::support::units_generated as units;
    use antecedent_contract::evidence_ledger::{ObservationId, SourceDeclaration, SourceKind};

    /// Each cyclic decision result names the unit of the program cell that produces it.
    #[test]
    fn each_cyclic_decision_result_names_the_unit_of_its_program_cell() {
        for (cell, unit) in [
            (ProgramCell::CyclicActionWorldDecision, units::CYCLIC_CYCLIC_ACTION_WORLD_DECISION),
            (
                ProgramCell::CyclicPosteriorActionDecision,
                units::CYCLIC_CYCLIC_POSTERIOR_ACTION_DECISION,
            ),
            (
                ProgramCell::CyclicTargetFeedbackDecision,
                units::CYCLIC_CYCLIC_TARGET_FEEDBACK_DECISION,
            ),
            (
                ProgramCell::JointComponentPosteriorDecision,
                units::PROPAGATION_CHAIN_JOINT_COMPONENT_POSTERIOR_DECISION,
            ),
            (
                ProgramCell::BoundedComponentPosteriorDecision,
                units::PROPAGATION_CHAIN_BOUNDED_COMPONENT_POSTERIOR_DECISION,
            ),
        ] {
            assert_eq!(family_unit(cell).as_str(), unit.as_str());
        }
    }
    use antecedent_contract::interface_contract::{
        ConsumedPort, ContractOperation, ProducedPort, SupportDomain,
    };
    use antecedent_contract::{QuantityRole, ScientificQuantity};
    use antecedent_model::nonlinear_equilibrium::Activation;

    fn quantity() -> ScientificQuantity {
        ScientificQuantity {
            variable_id: "game:wishlists".into(),
            variable_name: "wishlists".into(),
            role: QuantityRole::Outcome,
            units: "count".into(),
            population_id: "game-a".into(),
            regime_id: "specified-equilibrium".into(),
            horizon: 1,
            functional_id: "equilibrium_value".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }
    }

    fn component(name: &str, self_weight: f64) -> ScalarFeedbackComponent {
        ScalarFeedbackComponent {
            interface: InterfaceContract {
                component: name.into(),
                produces: vec![ProducedPort::new(
                    "out",
                    quantity(),
                    "model:specified",
                    SupportDomain::Real,
                    [ContractOperation::Mean],
                )],
                consumes: vec![ConsumedPort::new(
                    "in",
                    quantity(),
                    "model:specified",
                    SupportDomain::Real,
                    [ContractOperation::Mean],
                )],
            },
            equation: Equation {
                id: format!("{name}.mechanism"),
                intercept: 1.0,
                weights: vec![self_weight],
                activation: Activation::Identity,
                expression: None,
                parameters: Vec::new(),
            },
        }
    }

    fn request() -> ComponentFeedbackRequest {
        ComponentFeedbackRequest {
            components: vec![component("wishlists", 0.2), component("traffic", 0.1)],
            connections: vec![
                FeedbackConnection {
                    ports: ComponentConnection::new("traffic", "out", "wishlists", "in"),
                    coefficient: 0.3,
                },
                FeedbackConnection {
                    ports: ComponentConnection::new("wishlists", "out", "traffic", "in"),
                    coefficient: 0.2,
                },
            ],
            noise_covariance: vec![1.0, 0.0, 0.0, 1.0],
            noise: vec![vec![0.0, 0.0]],
            initial: vec![0.0, 0.0],
            worlds: vec![ComponentFeedbackWorld { clamps: Vec::new() }],
            policy: SolvePolicy::default(),
            factual: None,
        }
    }

    /// Independent closed form for the connected feedback fixtures: with traffic clamped at 0 and
    /// at 1 the shared disturbances cancel and the wishlists change is b / 0.8 for the sampled
    /// coupling b of that draw (wishlists = 1 + b traffic + 0.2 wishlists + e). The planted
    /// coupling is 0.3.
    fn assert_planted_component_effect(result: &JointComponentPosteriorDecisionResult) {
        let columns = &result.child.decision.chain.record().sources;
        assert_eq!(columns.len(), 2);
        let mut mean_weight = 0.0;
        for ((left, right), parameters) in
            columns[0].values.iter().zip(&columns[1].values).zip(&result.child.posterior.samples)
        {
            let effect = f64::from_bits(*right) - f64::from_bits(*left);
            assert!((effect - parameters[0] / 0.8).abs() < 1e-7);
            mean_weight += parameters[0];
        }
        mean_weight /= result.child.posterior.samples.len() as f64;
        assert!((mean_weight - 0.3).abs() < 0.1, "posterior mean coupling {mean_weight}");
        assert!(matches!(
            &result.child.decision.decision.verdict,
            antecedent_design::decision_eval::Verdict::UniquelyOptimal(action)
                if action == "promoted"
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines, reason = "one scenario walked from fit through replay")]
    fn common_training_rows_refit_and_replay_the_connected_action_decision() {
        use super::super::cyclic_action_world_decision::CyclicDecisionOutput;
        use antecedent_design::decision_contract::{
            ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy,
            UtilityExpr,
        };
        use antecedent_estimate::cyclic_likelihood::CyclicParameter;
        use antecedent_io::quantity_wire::ScientificQuantityWire;
        use antecedent_model::nonlinear_equilibrium::RegimeRow;
        crate::evidence_unit!("capability", "propagation_chain.joint_component_posterior_decision");
        let mut components = request();
        components.noise_covariance = vec![0.04, 0.0, 0.0, 0.04];
        components.worlds = vec![
            ComponentFeedbackWorld { clamps: vec![("traffic".into(), 0.0)] },
            ComponentFeedbackWorld { clamps: vec![("traffic".into(), 1.0)] },
        ];
        let training = (0..260)
            .map(|i| {
                let traffic = f64::from(i % 5) * 0.4;
                let disturbance = (f64::from(i) * 0.19).sin() * 0.2;
                RegimeRow {
                    values: vec![traffic, (1.0 + 0.3 * traffic + disturbance) / 0.8],
                    clamps: vec![Clamp { variable: 0, value: traffic }],
                }
            })
            .collect();
        let schedule = ComponentJointPosteriorSchedule {
            parameters: vec![CyclicParameter::Weight { equation: 1, parent: 0 }],
            training,
            prior_sd: 1.0,
            // The random-walk step is about 2.4 posterior standard deviations (0.0125 here);
            // four chains of 1500 draws meet the R-hat and ESS gate.
            chains: 4,
            warmup: 500,
            draws_per_chain: 1500,
            proposal_scale: 0.03,
        };
        let quantities: Vec<_> = ["ordinary", "promoted"]
            .iter()
            .map(|regime| {
                let mut q = quantity();
                q.regime_id = (*regime).into();
                q
            })
            .collect();
        let outputs = quantities
            .iter()
            .enumerate()
            .map(|(world, quantity)| CyclicDecisionOutput {
                world,
                equation: 1,
                quantity: ScientificQuantityWire::from(quantity),
            })
            .collect();
        let contract = DecisionContract {
            actions: quantities
                .iter()
                .enumerate()
                .map(|(i, q)| DecisionAction {
                    id: ["ordinary", "promoted"][i].into(),
                    kind: ActionKind::Intervention,
                    inputs: vec![q.clone()],
                    utility: UtilityExpr::Input(0),
                })
                .collect(),
            utility_units: "count".into(),
            criterion: DecisionCriterion::ExpectedRegret,
            constraints: vec![],
            target_population: quantities[0].population_id.clone(),
            horizon: quantities[0].horizon,
            structural_policy: StructuralPolicy::RequireInvariantBestAction,
        };
        let ctx = ExecutionContext::for_tests(47);
        let plan = compile_joint_component_posterior_decision(
            components, schedule, outputs, contract, &ctx,
        )
        .expect("compile checked components and common fit");
        let result = plan.execute(&ctx).expect("joint posterior and action worlds");
        assert_planted_component_effect(&result);
        let bytes = plan.export(&result, &ctx).expect("portable handoff");
        let replay =
            consume_joint_component_posterior_decision(&bytes, plan.lowered().identity(), &ctx)
                .expect("independent component and fit replay");
        assert_eq!(replay.child.decision.decision, result.child.decision.decision);
        assert_eq!(replay.lowered_program_identity, plan.lowered().identity());
        assert_eq!(plan.plan_view().route().as_str(), "JointComponentPosteriorDecision");
        let mut reordered: JointComponentPosteriorWire =
            antecedent_io::from_cbor(&family_of(&bytes, JOINT_COMPONENT_POSTERIOR_FEATURE))
                .unwrap();
        reordered.components.components.reverse();
        let changed_plan = compile_joint_component_posterior_decision(
            reordered.components.to_request().unwrap(),
            reordered.schedule.clone(),
            reordered.outputs.clone(),
            plan.contract.clone(),
            &ctx,
        )
        .unwrap();
        assert_eq!(
            changed_plan.posterior.lowered().identity(),
            plan.posterior.lowered().identity()
        );
        // The compiler reads the components as a set keyed by name (it sorts them before solving),
        // so declaring them in another order is the same program: the component wire digest is
        // taken over the canonical wire. Under the released encoding (component_wire.v1) this
        // reordering split the identity; that split was the defect, not the meaning.
        assert_eq!(changed_plan.lowered().identity(), plan.lowered().identity());
        let changed = sealed_as(
            JOINT_COMPONENT_POSTERIOR_FEATURE,
            &antecedent_io::to_cbor(&reordered).unwrap(),
        );
        consume_joint_component_posterior_decision(&changed, plan.lowered().identity(), &ctx)
            .expect("a reordered declaration replays as the same program");
        // A handoff exported under the released identity encoding (declared component order, no
        // ledger presence word) still verifies: the consumer recompiles under that encoding.
        let original: JointComponentPosteriorWire =
            antecedent_io::from_cbor(&family_of(&bytes, JOINT_COMPONENT_POSTERIOR_FEATURE))
                .unwrap();
        let released = compile_joint_component_posterior_decision_encoded(
            original.components.to_request().unwrap(),
            original.schedule.clone(),
            original.outputs.clone(),
            plan.contract.clone(),
            IdentityEncoding::V1,
            &ctx,
        )
        .expect("compiles under the released encoding");
        assert_ne!(released.lowered().identity(), plan.lowered().identity());
        let released_result = released.execute(&ctx).expect("released program executes");
        let released_bytes = released.export(&released_result, &ctx).expect("released handoff");
        let replayed = consume_joint_component_posterior_decision(
            &released_bytes,
            released.lowered().identity(),
            &ctx,
        )
        .expect("a released handoff still verifies");
        assert_eq!(replayed.lowered_program_identity, released.lowered().identity());
        let mut wire: JointComponentPosteriorWire =
            antecedent_io::from_cbor(&family_of(&bytes, JOINT_COMPONENT_POSTERIOR_FEATURE))
                .unwrap();
        wire.outputs[0].quantity.variable_id = "different-port".into();
        let changed =
            sealed_as(JOINT_COMPONENT_POSTERIOR_FEATURE, &antecedent_io::to_cbor(&wire).unwrap());
        assert!(
            consume_joint_component_posterior_decision(&changed, plan.lowered().identity(), &ctx,)
                .is_err()
        );
    }

    #[test]
    fn cross_component_cycle_is_one_compiler_program() {
        let ctx = ExecutionContext::for_tests(37);
        let prepared = prepare_component_feedback(request(), &ctx).expect("connected compiler");
        assert_eq!(prepared.component_order(), &["traffic".to_owned(), "wishlists".to_owned()]);
        let equations = &prepared.prepared().request().model.equations;
        assert_eq!(equations[0].weights, [0.1, 0.2]);
        assert_eq!(equations[1].weights, [0.3, 0.2]);
        assert!(prepared.prepared().lowered().identity().as_bytes().iter().any(|b| *b != 0));
    }

    #[test]
    fn feedback_requires_global_contraction_semantics() {
        let ctx = ExecutionContext::for_tests(37);
        let mut draft = request();
        draft.policy.require_contraction = false;
        assert!(prepare_component_feedback(draft, &ctx).is_err());
    }

    #[test]
    fn aggregate_ledger_checks_disjoint_inputs_and_binds_compiler_identity() {
        let ctx = ExecutionContext::for_tests(37);
        let mut ledger = EvidenceLedger::new();
        let first = ledger
            .add_source(
                SourceDeclaration::new("ads", SourceKind::ObservationSet)
                    .with_observations([ObservationId::from_key("campaign", b"ads")]),
            )
            .expect("first source");
        let second = ledger
            .add_source(
                SourceDeclaration::new("community", SourceKind::ObservationSet)
                    .with_observations([ObservationId::from_key("campaign", b"community")]),
            )
            .expect("second source");
        let mut draft = request();
        draft.components.push(component("community", 0.1));
        draft.components[0].interface.consumes.push(
            ConsumedPort::new(
                "community_in",
                quantity(),
                "model:specified",
                SupportDomain::Real,
                [ContractOperation::Mean],
            )
            .with_dependence(DependenceRequirement::DisjointEvidence),
        );
        draft.components[0].interface.consumes[0].dependence =
            DependenceRequirement::DisjointEvidence;
        draft.components[1].interface.produces[0].evidence =
            EvidenceBasis::Declared([first].into());
        draft.components[2].interface.produces[0].evidence =
            EvidenceBasis::Declared([second].into());
        draft.connections.push(FeedbackConnection {
            ports: ComponentConnection::new("community", "out", "wishlists", "community_in"),
            coefficient: 0.1,
        });
        draft.connections.push(FeedbackConnection {
            ports: ComponentConnection::new("wishlists", "out", "community", "in"),
            coefficient: 0.1,
        });
        draft.noise_covariance = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        draft.noise = vec![vec![0.0; 3]];
        draft.initial = vec![0.0; 3];
        assert!(prepare_component_feedback(draft.clone(), &ctx).is_err());
        let prepared = prepare_component_feedback_with_ledger(draft.clone(), &ledger, &ctx)
            .expect("known disjoint evidence");
        assert_eq!(prepared.component_order().len(), 3);
        let mut changed_ledger = ledger.clone();
        changed_ledger
            .add_source(
                SourceDeclaration::new("later", SourceKind::ObservationSet)
                    .with_observations([ObservationId::from_key("campaign", b"later")]),
            )
            .expect("later source");
        let changed = prepare_component_feedback_with_ledger(draft.clone(), &changed_ledger, &ctx)
            .expect("changed ledger still proves disjointness");
        assert_ne!(
            prepared.prepared().lowered().identity(),
            changed.prepared().lowered().identity()
        );
        draft.components[2].interface.produces[0].evidence =
            EvidenceBasis::Declared([first].into());
        assert!(prepare_component_feedback_with_ledger(draft, &ledger, &ctx).is_err());
    }

    #[test]
    fn multi_output_component_lowers_one_connected_cyclic_program() {
        let original = request();
        let mut traffic = original.components[1].clone();
        traffic.interface.produces[0].name = "traffic".into();
        traffic.interface.produces[0].quantity.variable_id = "game:traffic".into();
        traffic.interface.produces[0].quantity.variable_name = "traffic".into();
        traffic.interface.consumes[0].name = "from_wishlists".into();
        let mut wishlists = original.components[0].clone();
        wishlists.interface.produces[0].name = "wishlists".into();
        wishlists.interface.consumes[0].name = "from_traffic".into();
        wishlists.interface.consumes[0].quantity.variable_id = "game:traffic".into();
        wishlists.interface.consumes[0].quantity.variable_name = "traffic".into();
        let vector = VectorFeedbackRequest {
            components: vec![VectorFeedbackComponent {
                interface: InterfaceContract {
                    component: "game".into(),
                    produces: vec![
                        traffic.interface.produces[0].clone(),
                        wishlists.interface.produces[0].clone(),
                    ],
                    consumes: vec![
                        traffic.interface.consumes[0].clone(),
                        wishlists.interface.consumes[0].clone(),
                    ],
                },
                outputs: vec![
                    VectorFeedbackOutput {
                        produced_port: "traffic".into(),
                        equation: traffic.equation,
                        consumed_ports: vec!["from_wishlists".into()],
                    },
                    VectorFeedbackOutput {
                        produced_port: "wishlists".into(),
                        equation: wishlists.equation,
                        consumed_ports: vec!["from_traffic".into()],
                    },
                ],
            }],
            connections: vec![
                VectorFeedbackConnection {
                    ports: ComponentConnection::new("game", "traffic", "game", "from_traffic"),
                    consumer_output: "wishlists".into(),
                    coefficient: 0.3,
                },
                VectorFeedbackConnection {
                    ports: ComponentConnection::new("game", "wishlists", "game", "from_wishlists"),
                    consumer_output: "traffic".into(),
                    coefficient: 0.2,
                },
            ],
            noise_covariance: original.noise_covariance,
            noise: original.noise,
            initial: original.initial,
            worlds: original.worlds,
            policy: original.policy,
            factual: original.factual,
        };
        let ctx = ExecutionContext::for_tests(37);
        let prepared =
            prepare_vector_component_feedback(vector, &ctx).expect("multi-output cyclic compiler");
        assert_eq!(
            prepared.component_order(),
            &["game::traffic".to_owned(), "game::wishlists".to_owned(),]
        );
        let equations = &prepared.prepared().request().model.equations;
        assert_eq!(equations[0].weights, [0.1, 0.2]);
        assert_eq!(equations[1].weights, [0.3, 0.2]);
    }
    #[test]
    #[allow(clippy::too_many_lines, reason = "one scenario walked from fit through replay")]
    fn vector_components_fit_joint_worlds_and_replay() {
        use super::super::cyclic_action_world_decision::CyclicDecisionOutput;
        use antecedent_design::decision_contract::{
            ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy,
            UtilityExpr,
        };
        use antecedent_estimate::cyclic_likelihood::CyclicParameter;
        use antecedent_io::quantity_wire::ScientificQuantityWire;
        use antecedent_model::nonlinear_equilibrium::RegimeRow;
        crate::evidence_unit!("capability", "propagation_chain.joint_component_posterior_decision");
        let original = request();
        let mut traffic = original.components[1].clone();
        traffic.interface.produces[0].name = "traffic".into();
        traffic.interface.produces[0].quantity.variable_id = "game:traffic".into();
        traffic.interface.produces[0].quantity.variable_name = "traffic".into();
        traffic.interface.consumes[0].name = "from_wishlists".into();
        let mut wishlists = original.components[0].clone();
        wishlists.interface.produces[0].name = "wishlists".into();
        wishlists.interface.consumes[0].name = "from_traffic".into();
        wishlists.interface.consumes[0].quantity.variable_id = "game:traffic".into();
        wishlists.interface.consumes[0].quantity.variable_name = "traffic".into();
        let mut vector = VectorFeedbackRequest {
            components: vec![VectorFeedbackComponent {
                interface: InterfaceContract {
                    component: "game".into(),
                    produces: vec![
                        traffic.interface.produces[0].clone(),
                        wishlists.interface.produces[0].clone(),
                    ],
                    consumes: vec![
                        traffic.interface.consumes[0].clone(),
                        wishlists.interface.consumes[0].clone(),
                    ],
                },
                outputs: vec![
                    VectorFeedbackOutput {
                        produced_port: "traffic".into(),
                        equation: traffic.equation,
                        consumed_ports: vec!["from_wishlists".into()],
                    },
                    VectorFeedbackOutput {
                        produced_port: "wishlists".into(),
                        equation: wishlists.equation,
                        consumed_ports: vec!["from_traffic".into()],
                    },
                ],
            }],
            connections: vec![
                VectorFeedbackConnection {
                    ports: ComponentConnection::new("game", "traffic", "game", "from_traffic"),
                    consumer_output: "wishlists".into(),
                    coefficient: 0.3,
                },
                VectorFeedbackConnection {
                    ports: ComponentConnection::new("game", "wishlists", "game", "from_wishlists"),
                    consumer_output: "traffic".into(),
                    coefficient: 0.2,
                },
            ],
            noise_covariance: original.noise_covariance,
            noise: original.noise,
            initial: original.initial,
            worlds: original.worlds,
            policy: original.policy,
            factual: original.factual,
        };
        vector.noise_covariance = vec![0.04, 0.0, 0.0, 0.04];
        vector.worlds = vec![
            ComponentFeedbackWorld { clamps: vec![("game::traffic".into(), 0.0)] },
            ComponentFeedbackWorld { clamps: vec![("game::traffic".into(), 1.0)] },
        ];
        let training = (0..260)
            .map(|i| {
                let traffic = f64::from(i % 5) * 0.4;
                let disturbance = (f64::from(i) * 0.19).sin() * 0.2;
                RegimeRow {
                    values: vec![traffic, (1.0 + 0.3 * traffic + disturbance) / 0.8],
                    clamps: vec![Clamp { variable: 0, value: traffic }],
                }
            })
            .collect();
        let schedule = ComponentJointPosteriorSchedule {
            parameters: vec![CyclicParameter::Weight { equation: 1, parent: 0 }],
            training,
            prior_sd: 1.0,
            // The random-walk step is about 2.4 posterior standard deviations (0.0125 here);
            // four chains of 1500 draws meet the R-hat and ESS gate.
            chains: 4,
            warmup: 500,
            draws_per_chain: 1500,
            proposal_scale: 0.03,
        };
        let quantities: Vec<_> = ["ordinary", "promoted"]
            .iter()
            .map(|regime| {
                let mut q = quantity();
                q.regime_id = (*regime).into();
                q
            })
            .collect();
        let outputs: Vec<_> = quantities
            .iter()
            .enumerate()
            .map(|(world, quantity)| CyclicDecisionOutput {
                world,
                equation: 1,
                quantity: ScientificQuantityWire::from(quantity),
            })
            .collect();
        let contract = DecisionContract {
            actions: quantities
                .iter()
                .enumerate()
                .map(|(i, q)| DecisionAction {
                    id: ["ordinary", "promoted"][i].into(),
                    kind: ActionKind::Intervention,
                    inputs: vec![q.clone()],
                    utility: UtilityExpr::Input(0),
                })
                .collect(),
            utility_units: "count".into(),
            criterion: DecisionCriterion::ExpectedRegret,
            constraints: vec![],
            target_population: quantities[0].population_id.clone(),
            horizon: quantities[0].horizon,
            structural_policy: StructuralPolicy::RequireInvariantBestAction,
        };
        let ctx = ExecutionContext::for_tests(47);
        let plan = compile_joint_vector_component_posterior_decision(
            vector.clone(),
            schedule.clone(),
            outputs.clone(),
            contract.clone(),
            &ctx,
        )
        .unwrap();
        let result = plan.execute(&ctx).unwrap();
        assert_planted_component_effect(&result);
        let artifact = plan.export(&result, &ctx).unwrap();
        let replay = consume_joint_vector_component_posterior_decision(
            &artifact,
            plan.lowered().identity(),
            &ctx,
        )
        .unwrap();
        assert_eq!(replay.child.decision.decision, result.child.decision.decision);
        let mut invalid = vector.clone();
        invalid.connections[0].consumer_output = "missing".into();
        assert!(
            compile_joint_vector_component_posterior_decision(
                invalid,
                schedule.clone(),
                outputs.clone(),
                contract.clone(),
                &ctx
            )
            .is_err()
        );
        let mut invalid = vector;
        invalid.components[0].interface.produces[0].support = SupportDomain::Binary;
        assert!(
            compile_joint_vector_component_posterior_decision(
                invalid, schedule, outputs, contract, &ctx
            )
            .is_err()
        );
        let mut wire: JointVectorComponentPosteriorWire = antecedent_io::from_cbor(&family_of(
            &artifact,
            JOINT_VECTOR_COMPONENT_POSTERIOR_FEATURE,
        ))
        .unwrap();
        wire.components.connections[0].consumer_output = "missing".into();
        let changed = sealed_as(
            JOINT_VECTOR_COMPONENT_POSTERIOR_FEATURE,
            &antecedent_io::to_cbor(&wire).unwrap(),
        );
        assert!(
            consume_joint_vector_component_posterior_decision(
                &changed,
                plan.lowered().identity(),
                &ctx
            )
            .is_err()
        );
    }

    /// The joint vector fit, its bounded decision and the inputs they were compiled from, for the
    /// scenarios that execute the bounded decision and replay its artifact.
    struct BoundedFixture {
        ctx: ExecutionContext,
        vector: VectorFeedbackRequest,
        schedule: ComponentJointPosteriorSchedule,
        outputs: Vec<super::super::cyclic_action_world_decision::CyclicDecisionOutput>,
        contract: antecedent_design::decision_contract::DecisionContract,
        bounded_quantities: Vec<ScientificQuantity>,
        bounded_contract: antecedent_design::decision_contract::DecisionContract,
        bounded: CompiledBoundedComponentPosteriorDecision,
    }

    #[allow(clippy::too_many_lines, reason = "one scenario walked from fit to the bounded program")]
    fn bounded_fixture() -> BoundedFixture {
        use super::super::cyclic_action_world_decision::CyclicDecisionOutput;
        use antecedent_design::decision_contract::{
            ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy,
            UtilityExpr,
        };
        use antecedent_estimate::cyclic_likelihood::CyclicParameter;
        use antecedent_io::quantity_wire::ScientificQuantityWire;
        use antecedent_model::nonlinear_equilibrium::RegimeRow;
        let original = request();
        let mut traffic = original.components[1].clone();
        traffic.interface.produces[0].name = "traffic".into();
        traffic.interface.produces[0].quantity.variable_id = "game:traffic".into();
        traffic.interface.produces[0].quantity.variable_name = "traffic".into();
        traffic.interface.consumes[0].name = "from_wishlists".into();
        let mut wishlists = original.components[0].clone();
        wishlists.interface.produces[0].name = "wishlists".into();
        wishlists.interface.consumes[0].name = "from_traffic".into();
        wishlists.interface.consumes[0].quantity.variable_id = "game:traffic".into();
        wishlists.interface.consumes[0].quantity.variable_name = "traffic".into();
        let mut vector = VectorFeedbackRequest {
            components: vec![VectorFeedbackComponent {
                interface: InterfaceContract {
                    component: "game".into(),
                    produces: vec![
                        traffic.interface.produces[0].clone(),
                        wishlists.interface.produces[0].clone(),
                    ],
                    consumes: vec![
                        traffic.interface.consumes[0].clone(),
                        wishlists.interface.consumes[0].clone(),
                    ],
                },
                outputs: vec![
                    VectorFeedbackOutput {
                        produced_port: "traffic".into(),
                        equation: traffic.equation,
                        consumed_ports: vec!["from_wishlists".into()],
                    },
                    VectorFeedbackOutput {
                        produced_port: "wishlists".into(),
                        equation: wishlists.equation,
                        consumed_ports: vec!["from_traffic".into()],
                    },
                ],
            }],
            connections: vec![
                VectorFeedbackConnection {
                    ports: ComponentConnection::new("game", "traffic", "game", "from_traffic"),
                    consumer_output: "wishlists".into(),
                    coefficient: 0.3,
                },
                VectorFeedbackConnection {
                    ports: ComponentConnection::new("game", "wishlists", "game", "from_wishlists"),
                    consumer_output: "traffic".into(),
                    coefficient: 0.2,
                },
            ],
            noise_covariance: original.noise_covariance,
            noise: original.noise,
            initial: original.initial,
            worlds: original.worlds,
            policy: original.policy,
            factual: original.factual,
        };
        vector.noise_covariance = vec![0.04, 0.0, 0.0, 0.04];
        vector.worlds = vec![
            ComponentFeedbackWorld { clamps: vec![("game::traffic".into(), 0.0)] },
            ComponentFeedbackWorld { clamps: vec![("game::traffic".into(), 1.0)] },
        ];
        let training = (0..260)
            .map(|i| {
                let traffic = f64::from(i % 5) * 0.4;
                let disturbance = (f64::from(i) * 0.19).sin() * 0.2;
                RegimeRow {
                    values: vec![traffic, (1.0 + 0.3 * traffic + disturbance) / 0.8],
                    clamps: vec![Clamp { variable: 0, value: traffic }],
                }
            })
            .collect();
        let schedule = ComponentJointPosteriorSchedule {
            parameters: vec![CyclicParameter::Weight { equation: 1, parent: 0 }],
            training,
            prior_sd: 1.0,
            // The random-walk step is about 2.4 posterior standard deviations (0.0125 here);
            // four chains of 1500 draws meet the R-hat and ESS gate.
            chains: 4,
            warmup: 500,
            draws_per_chain: 1500,
            proposal_scale: 0.03,
        };
        let quantities: Vec<_> = ["ordinary", "promoted"]
            .iter()
            .map(|regime| {
                let mut q = quantity();
                q.regime_id = (*regime).into();
                q
            })
            .collect();
        let outputs: Vec<_> = quantities
            .iter()
            .enumerate()
            .map(|(world, quantity)| CyclicDecisionOutput {
                world,
                equation: 1,
                quantity: ScientificQuantityWire::from(quantity),
            })
            .collect();
        let contract = DecisionContract {
            actions: quantities
                .iter()
                .enumerate()
                .map(|(i, q)| DecisionAction {
                    id: ["ordinary", "promoted"][i].into(),
                    kind: ActionKind::Intervention,
                    inputs: vec![q.clone()],
                    utility: UtilityExpr::Input(0),
                })
                .collect(),
            utility_units: "count".into(),
            criterion: DecisionCriterion::ExpectedRegret,
            constraints: vec![],
            target_population: quantities[0].population_id.clone(),
            horizon: quantities[0].horizon,
            structural_policy: StructuralPolicy::RequireInvariantBestAction,
        };
        let ctx = ExecutionContext::for_tests(47);
        let plan = compile_joint_vector_component_posterior_decision(
            vector.clone(),
            schedule.clone(),
            outputs.clone(),
            contract.clone(),
            &ctx,
        )
        .unwrap();
        let bounded_quantities: Vec<_> = quantities
            .iter()
            .map(|q| {
                let mut bounded = q.clone();
                bounded.units = "dimensionless".into();
                bounded.transform_id = "logistic".into();
                bounded
            })
            .collect();
        let bounded_contract = DecisionContract {
            actions: bounded_quantities
                .iter()
                .enumerate()
                .map(|(i, q)| DecisionAction {
                    id: ["ordinary", "promoted"][i].into(),
                    kind: ActionKind::Intervention,
                    inputs: vec![q.clone()],
                    utility: UtilityExpr::Input(0),
                })
                .collect(),
            utility_units: "dimensionless".into(),
            criterion: DecisionCriterion::ExpectedRegret,
            constraints: vec![],
            target_population: bounded_quantities[0].population_id.clone(),
            horizon: bounded_quantities[0].horizon,
            structural_policy: StructuralPolicy::RequireInvariantBestAction,
        };
        let bounded = compile_bounded_component_posterior_decision(
            plan,
            bounded_quantities.clone(),
            bounded_contract.clone(),
        )
        .unwrap();
        BoundedFixture {
            ctx,
            vector,
            schedule,
            outputs,
            contract,
            bounded_quantities,
            bounded_contract,
            bounded,
        }
    }

    #[test]
    #[allow(clippy::too_many_lines, reason = "one scenario walked from fit through execution")]
    fn bounded_component_worlds_replay_after_joint_fit() {
        crate::evidence_unit!(
            "capability",
            "propagation_chain.bounded_component_posterior_decision"
        );
        let BoundedFixture {
            ctx,
            vector,
            schedule,
            outputs,
            contract,
            bounded_quantities,
            bounded_contract,
            bounded,
        } = bounded_fixture();
        assert_eq!(bounded.plan_view().route().as_str(), "BoundedComponentPosteriorDecision");
        let scope = bounded.reliability_scope().unwrap();
        let mut alternate_schedule = schedule;
        alternate_schedule.training[0].values[1] += 0.01;
        let alternate_ctx = ExecutionContext::for_tests(48);
        let alternate_inner = compile_joint_vector_component_posterior_decision(
            vector,
            alternate_schedule,
            outputs,
            contract,
            &alternate_ctx,
        )
        .unwrap();
        let alternate = compile_bounded_component_posterior_decision(
            alternate_inner,
            bounded_quantities,
            bounded_contract,
        )
        .unwrap();
        assert_eq!(scope, alternate.reliability_scope().unwrap());
        assert_ne!(bounded.lowered().identity(), alternate.lowered().identity());
        let result = bounded.execute(&ctx).unwrap();
        let (columns, _) = result.decision.chain.joint_output_law().unwrap();
        assert!(columns.iter().flatten().all(|bits| (0.0..=1.0).contains(&f64::from_bits(*bits))));
        // Each bounded draw is the logistic of the real-valued fitted draw in the same row.
        let raw = &result.inner.child.decision.chain.record().sources;
        assert_eq!(columns.len(), raw.len());
        for (bounded_column, raw_column) in columns.iter().zip(raw) {
            assert_eq!(bounded_column.len(), raw_column.values.len());
            for (bounded, real) in bounded_column.iter().zip(&raw_column.values) {
                let truth = 1.0 / (1.0 + (-f64::from_bits(*real)).exp());
                assert!((f64::from_bits(*bounded) - truth).abs() < 1e-12);
            }
        }
        assert_planted_component_effect(&result.inner);
        assert_eq!(result.calibration, "not_measured");
    }

    #[test]
    fn the_bounded_component_artifact_replays_and_refuses_what_changed() {
        crate::evidence_unit!(
            "capability",
            "propagation_chain.bounded_component_posterior_decision"
        );
        let fixture = bounded_fixture();
        let (ctx, bounded) = (fixture.ctx, fixture.bounded);
        let mut result = bounded.execute(&ctx).unwrap();
        let artifact = bounded.export(&result, &ctx).unwrap();
        let replay = consume_bounded_component_posterior_decision(
            &artifact,
            bounded.lowered().identity(),
            &ctx,
        )
        .unwrap();
        assert_eq!(result.decision.decision, replay.decision.decision);
        let mut wire: BoundedComponentPosteriorWire =
            antecedent_io::from_cbor(&family_of(&artifact, BOUNDED_COMPONENT_FEATURE)).unwrap();
        wire.quantities[0].transform_id = "identity".into();
        let changed = sealed_as(BOUNDED_COMPONENT_FEATURE, &antecedent_io::to_cbor(&wire).unwrap());
        assert!(
            consume_bounded_component_posterior_decision(
                &changed,
                bounded.lowered().identity(),
                &ctx
            )
            .is_err()
        );
        result.inner.child.posterior.samples[0][0] += 1.0;
        assert!(bounded.export(&result, &ctx).is_err());
    }

    /// The common fit schedule, the two output worlds and the action contract of the joint
    /// posterior fixtures above, with `units` and `transform` on every output coordinate.
    fn site_fit_inputs(
        units: &str,
        transform: &str,
    ) -> (
        ComponentJointPosteriorSchedule,
        Vec<super::super::cyclic_action_world_decision::CyclicDecisionOutput>,
        antecedent_design::decision_contract::DecisionContract,
        Vec<ScientificQuantity>,
    ) {
        use super::super::cyclic_action_world_decision::CyclicDecisionOutput;
        use antecedent_design::decision_contract::{
            ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy,
            UtilityExpr,
        };
        use antecedent_estimate::cyclic_likelihood::CyclicParameter;
        use antecedent_io::quantity_wire::ScientificQuantityWire;
        use antecedent_model::nonlinear_equilibrium::RegimeRow;
        let training = (0..260)
            .map(|i| {
                let traffic = f64::from(i % 5) * 0.4;
                let disturbance = (f64::from(i) * 0.19).sin() * 0.2;
                RegimeRow {
                    values: vec![traffic, (1.0 + 0.3 * traffic + disturbance) / 0.8],
                    clamps: vec![Clamp { variable: 0, value: traffic }],
                }
            })
            .collect();
        let schedule = ComponentJointPosteriorSchedule {
            parameters: vec![CyclicParameter::Weight { equation: 1, parent: 0 }],
            training,
            prior_sd: 1.0,
            chains: 4,
            warmup: 500,
            draws_per_chain: 1500,
            proposal_scale: 0.03,
        };
        let raw: Vec<_> = ["ordinary", "promoted"]
            .iter()
            .map(|regime| {
                let mut q = quantity();
                q.regime_id = (*regime).into();
                q
            })
            .collect();
        let outputs = raw
            .iter()
            .enumerate()
            .map(|(world, quantity)| CyclicDecisionOutput {
                world,
                equation: 1,
                quantity: ScientificQuantityWire::from(quantity),
            })
            .collect();
        let quantities: Vec<_> = raw
            .iter()
            .map(|q| {
                let mut declared = q.clone();
                declared.units = units.into();
                declared.transform_id = transform.into();
                declared
            })
            .collect();
        let contract = DecisionContract {
            actions: quantities
                .iter()
                .enumerate()
                .map(|(i, q)| DecisionAction {
                    id: ["ordinary", "promoted"][i].into(),
                    kind: ActionKind::Intervention,
                    inputs: vec![q.clone()],
                    utility: UtilityExpr::Input(0),
                })
                .collect(),
            utility_units: units.into(),
            criterion: DecisionCriterion::ExpectedRegret,
            constraints: vec![],
            target_population: quantities[0].population_id.clone(),
            horizon: quantities[0].horizon,
            structural_policy: StructuralPolicy::RequireInvariantBestAction,
        };
        (schedule, outputs, contract, quantities)
    }

    /// The single multi-output component of the vector fixtures above.
    fn site_vector_request() -> VectorFeedbackRequest {
        let original = request();
        let mut traffic = original.components[1].clone();
        traffic.interface.produces[0].name = "traffic".into();
        traffic.interface.produces[0].quantity.variable_id = "game:traffic".into();
        traffic.interface.produces[0].quantity.variable_name = "traffic".into();
        traffic.interface.consumes[0].name = "from_wishlists".into();
        let mut wishlists = original.components[0].clone();
        wishlists.interface.produces[0].name = "wishlists".into();
        wishlists.interface.consumes[0].name = "from_traffic".into();
        wishlists.interface.consumes[0].quantity.variable_id = "game:traffic".into();
        wishlists.interface.consumes[0].quantity.variable_name = "traffic".into();
        VectorFeedbackRequest {
            components: vec![VectorFeedbackComponent {
                interface: InterfaceContract {
                    component: "game".into(),
                    produces: vec![
                        traffic.interface.produces[0].clone(),
                        wishlists.interface.produces[0].clone(),
                    ],
                    consumes: vec![
                        traffic.interface.consumes[0].clone(),
                        wishlists.interface.consumes[0].clone(),
                    ],
                },
                outputs: vec![
                    VectorFeedbackOutput {
                        produced_port: "traffic".into(),
                        equation: traffic.equation,
                        consumed_ports: vec!["from_wishlists".into()],
                    },
                    VectorFeedbackOutput {
                        produced_port: "wishlists".into(),
                        equation: wishlists.equation,
                        consumed_ports: vec!["from_traffic".into()],
                    },
                ],
            }],
            connections: vec![
                VectorFeedbackConnection {
                    ports: ComponentConnection::new("game", "traffic", "game", "from_traffic"),
                    consumer_output: "wishlists".into(),
                    coefficient: 0.3,
                },
                VectorFeedbackConnection {
                    ports: ComponentConnection::new("game", "wishlists", "game", "from_wishlists"),
                    consumer_output: "traffic".into(),
                    coefficient: 0.2,
                },
            ],
            noise_covariance: vec![0.04, 0.0, 0.0, 0.04],
            noise: original.noise,
            initial: original.initial,
            worlds: vec![
                ComponentFeedbackWorld { clamps: vec![("game::traffic".into(), 0.0)] },
                ComponentFeedbackWorld { clamps: vec![("game::traffic".into(), 1.0)] },
            ],
            policy: original.policy,
            factual: original.factual,
        }
    }

    #[test]
    fn site_cyclic_component_composition_identity_is_a_set_of_components_and_connections() {
        use crate::identity_laws::{bit_exact, set_laws_restricted};
        let ctx = ExecutionContext::for_tests(37);
        let identity = |draft: ComponentFeedbackRequest| {
            prepare_component_feedback(draft, &ctx)
                .ok()
                .map(|prepared| prepared.composition_identity())
        };
        let base = request();
        set_laws_restricted(&[0_usize, 1], |picked| {
            let mut draft = request();
            draft.components = picked.iter().map(|&i| base.components[i].clone()).collect();
            identity(draft)
        });
        set_laws_restricted(&[0_usize, 1], |picked| {
            let mut draft = request();
            draft.connections = picked.iter().map(|&i| base.connections[i].clone()).collect();
            identity(draft)
        });
        bit_exact(|intercept| {
            let mut draft = request();
            draft.components[0].equation.intercept = intercept;
            identity(draft)
        });
        let mut changed_component = base.clone();
        changed_component.components[0].equation.intercept += 0.25;
        let mut changed_connection = base.clone();
        changed_connection.connections[0].coefficient += 0.25;
        assert_ne!(identity(base.clone()).unwrap(), identity(changed_component).unwrap());
        assert_ne!(identity(base).unwrap(), identity(changed_connection).unwrap());
    }

    #[test]
    fn site_cyclic_component_joint_posterior_question_binds_components_fit_and_seed() {
        use crate::identity_laws::all_distinct;
        let ctx = ExecutionContext::for_tests(47);
        let (schedule, outputs, contract, _) = site_fit_inputs("count", "identity");
        let components = || {
            let mut draft = request();
            draft.noise_covariance = vec![0.04, 0.0, 0.0, 0.04];
            draft.worlds = vec![
                ComponentFeedbackWorld { clamps: vec![("traffic".into(), 0.0)] },
                ComponentFeedbackWorld { clamps: vec![("traffic".into(), 1.0)] },
            ];
            draft
        };
        let identity = |draft: ComponentFeedbackRequest,
                        schedule: ComponentJointPosteriorSchedule,
                        ctx: &ExecutionContext| {
            compile_joint_component_posterior_decision(
                draft,
                schedule,
                outputs.clone(),
                contract.clone(),
                ctx,
            )
            .expect("compiles")
            .lowered()
            .identity()
        };
        let mut coupled = components();
        coupled.connections[0].coefficient = 0.25;
        let mut prior = schedule.clone();
        prior.prior_sd = 2.0;
        all_distinct(&[
            identity(components(), schedule.clone(), &ctx),
            identity(coupled, schedule.clone(), &ctx),
            identity(components(), prior, &ctx),
            identity(components(), schedule, &ExecutionContext::for_tests(48)),
        ]);
    }

    #[test]
    fn site_cyclic_component_vector_and_bounded_questions_bind_their_parts() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Key {
            Base,
            Prior,
            Units,
        }

        use crate::identity_laws::all_distinct;
        let ctx = ExecutionContext::for_tests(47);
        let (schedule, outputs, contract, _) = site_fit_inputs("count", "identity");
        let (_, _, bounded_contract, bounded_quantities) =
            site_fit_inputs("dimensionless", "logistic");
        let inner = |draft: VectorFeedbackRequest, schedule: ComponentJointPosteriorSchedule| {
            compile_joint_vector_component_posterior_decision(
                draft,
                schedule,
                outputs.clone(),
                contract.clone(),
                &ctx,
            )
            .expect("compiles")
        };
        let mut coupled = site_vector_request();
        coupled.connections[0].coefficient = 0.25;
        let mut prior = schedule.clone();
        prior.prior_sd = 2.0;
        all_distinct(&[
            inner(site_vector_request(), schedule.clone()).lowered().identity(),
            inner(coupled, schedule.clone()).lowered().identity(),
            inner(site_vector_request(), prior.clone()).lowered().identity(),
        ]);
        let bounded =
            |plan: CompiledJointVectorComponentPosteriorDecision,
             contract: antecedent_design::decision_contract::DecisionContract| {
                compile_bounded_component_posterior_decision(
                    plan,
                    bounded_quantities.clone(),
                    contract,
                )
                .expect("compiles")
                .lowered()
                .identity()
            };
        let mut units = bounded_contract.clone();
        units.utility_units = "probability".into();
        let cases = [Key::Base, Key::Base, Key::Prior, Key::Units];
        crate::identity_laws::injective(
            &cases,
            |key| *key,
            |key| {
                let plan = match key {
                    Key::Base | Key::Units => inner(site_vector_request(), schedule.clone()),
                    Key::Prior => inner(site_vector_request(), prior.clone()),
                };
                let contract = match key {
                    Key::Units => units.clone(),
                    Key::Base | Key::Prior => bounded_contract.clone(),
                };
                Some(bounded(plan, contract))
            },
        );
    }

    #[test]
    fn site_cyclic_component_composition_ledger_has_a_presence_word() {
        // A ledger digest whose bytes spell a component name: without a presence word the
        // released stream of "ledger, then name x" is the stream of "no ledger, then that name,
        // then x".
        let digest = SemanticDigest::from_bytes([b'a'; 32]);
        let name = "a".repeat(32);
        let stream = |encoding, ledger: Option<&SemanticDigest>, names: &[&str]| {
            let mut writer = CanonicalWriter::new(COMPOSITION_TAG);
            write_ledger(&mut writer, encoding, ledger);
            for component in names {
                writer.text(component);
            }
            writer.finish()
        };
        assert_eq!(
            stream(IdentityEncoding::V1, Some(&digest), &["x"]),
            stream(IdentityEncoding::V1, None, &[name.as_str(), "x"]),
            "the released encoding is the defect this test guards against"
        );
        assert_ne!(
            stream(IdentityEncoding::Current, Some(&digest), &["x"]),
            stream(IdentityEncoding::Current, None, &[name.as_str(), "x"]),
        );
        // The production composition identity is versioned: the released encoding is reproduced
        // only for a recompilation that verifies a released handoff.
        let ctx = ExecutionContext::for_tests(37);
        let identity = |encoding| {
            prepare_component_feedback_inner(request(), None, encoding, &ctx)
                .expect("connected compiler")
                .composition_identity()
        };
        assert_ne!(identity(IdentityEncoding::Current), identity(IdentityEncoding::V1));
    }

    #[test]
    fn site_cyclic_component_wire_digest_is_a_set_of_components_and_connections() {
        use crate::identity_laws::{ordered_laws, set_laws};
        let base = ComponentFeedbackWire::from_request(&request());
        // The compiler refuses a repeated component name or port pair, so a repeat is no input.
        let distinct =
            |picked: &[usize]| picked.iter().collect::<BTreeSet<_>>().len() == picked.len();
        let components = |encoding: IdentityEncoding, picked: &[usize]| {
            let mut wire = base.clone();
            wire.components = picked.iter().map(|&i| base.components[i].clone()).collect();
            distinct(picked).then(|| wire.digest(encoding).expect("encodes"))
        };
        let connections = |encoding: IdentityEncoding, picked: &[usize]| {
            let mut wire = base.clone();
            wire.connections = picked.iter().map(|&i| base.connections[i].clone()).collect();
            distinct(picked).then(|| wire.digest(encoding).expect("encodes"))
        };
        set_laws(&[0_usize, 1], |picked| components(IdentityEncoding::Current, picked));
        set_laws(&[0_usize, 1], |picked| connections(IdentityEncoding::Current, picked));
        // The released digest kept the declared order; a recompilation of a released handoff
        // reproduces it from the stored wire.
        ordered_laws(&[0_usize, 1], |picked| components(IdentityEncoding::V1, picked));
        ordered_laws(&[0_usize, 1], |picked| connections(IdentityEncoding::V1, picked));
        assert_ne!(
            components(IdentityEncoding::Current, &[0, 1]),
            components(IdentityEncoding::V1, &[0, 1])
        );
    }

    #[test]
    fn site_cyclic_component_vector_wire_digest_is_a_set_of_outputs_ports_and_connections() {
        use crate::identity_laws::set_laws;
        let base = VectorComponentFeedbackWire::from_request(&site_vector_request());
        let distinct =
            |picked: &[usize]| picked.iter().collect::<BTreeSet<_>>().len() == picked.len();
        set_laws(&[0_usize, 1], |picked| {
            let mut wire = base.clone();
            wire.components[0].outputs =
                picked.iter().map(|&i| base.components[0].outputs[i].clone()).collect();
            distinct(picked).then(|| wire.digest(IdentityEncoding::Current).expect("encodes"))
        });
        set_laws(&[0_usize, 1], |picked| {
            let mut wire = base.clone();
            wire.connections = picked.iter().map(|&i| base.connections[i].clone()).collect();
            distinct(picked).then(|| wire.digest(IdentityEncoding::Current).expect("encodes"))
        });
        let ports = ["from_wishlists".to_owned(), "from_traffic".to_owned()];
        set_laws(&[0_usize, 1], |picked| {
            let mut wire = base.clone();
            wire.components[0].outputs[0].consumed_ports =
                picked.iter().map(|&i| ports[i].clone()).collect();
            distinct(picked).then(|| wire.digest(IdentityEncoding::Current).expect("encodes"))
        });
    }
}
