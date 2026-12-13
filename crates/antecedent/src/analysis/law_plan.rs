//! Declared-law plans compiled from ordered operation graphs.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent_contract::ExternalRefusal;
use antecedent_core::execution::AdmissionLease;
use antecedent_core::physical_operator::PhysicalEffect;
pub use antecedent_core::recalc::{NodeRecalcEntry, NodeRecalcStatus};
use antecedent_core::recalc::{NodeStage, RecalcPlan, StageIdentity};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_io::RetainedArtifactIdentity;
use antecedent_io::nowcast_artifact::{CompiledNowcast, CompiledReconciliation};
use antecedent_io::propagation_chain_record::GraphSlots;
use antecedent_io_core::artifact_admission::{admit_artifact_bytes, artifact_byte_ceiling};
use antecedent_stats::result_law::{
    Coordinates, DeclaredLaw, Operation, OperationOrigin, TableOperation, admit,
};
use serde::{Deserialize, Serialize};

use super::nowcast::{NowcastDeclaration, NowcastRefusal, ReconciliationDeclaration, details};
use super::supplied_identity::{Declaration, Wire};
use super::supplied_terminal::{compiled_terminal, family_unit, lower_family_graph, nested_family};
use crate::planner::lowered::ProgramCell;

const VERSION: u32 = 5;
const FEATURE: &str = "propagation_chain_declared_law_v5";
const TAG: &str = "antecedent.declared_law_plan.v1";
const EVALUATOR: &str = "law_plan::execute";

/// A declared operation with its inputs named by node ID.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum LawPlanOperation {
    /// Form the joint predictive law of the declared nowcast targets.
    Nowcast {
        /// The model, observation design, data, and targets.
        declaration: Box<NowcastDeclaration>,
    },
    /// Apply minimum-trace reconciliation under the declared aggregation structure.
    Reconcile {
        /// ID of the input law node.
        input: String,
        /// The structure, error covariance, and sampling parameters.
        declaration: ReconciliationDeclaration,
    },
}

impl LawPlanOperation {
    fn inputs(&self) -> &[String] {
        match self {
            Self::Nowcast { .. } => &[],
            Self::Reconcile { input, .. } => std::slice::from_ref(input),
        }
    }

    fn input_identity(&self) -> StageIdentity {
        StageIdentity::from_bytes(
            Declaration::new("antecedent.law_plan.node_inputs.v1")
                .field("operation", &Wire(self))
                .finish(),
        )
    }
}

/// A named operation in a declared-law plan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LawPlanNode {
    /// Stable name used as a graph reference.
    pub id: String,
    /// The operation and its declared inputs.
    pub operation: LawPlanOperation,
}

/// An ordered graph of operations, with sources and dependencies before their consumers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LawPlan {
    /// Operations in execution order.
    pub nodes: Vec<LawPlanNode>,
    /// The ID of the output law node.
    pub output: String,
}

enum Step {
    Nowcast(Box<CompiledNowcast>),
    Reconcile { parent: usize, operation: CompiledReconciliation },
}

impl Step {
    fn cell(&self) -> ProgramCell {
        match self {
            Self::Nowcast(_) => ProgramCell::Nowcast,
            Self::Reconcile { .. } => ProgramCell::LawReconciliation,
        }
    }

    fn effect(&self) -> PhysicalEffect {
        match self {
            Self::Nowcast(_) => PhysicalEffect::Scan,
            Self::Reconcile { .. } => PhysicalEffect::Condition,
        }
    }

    fn names(&self) -> &[String] {
        match self {
            Self::Nowcast(nowcast) => nowcast.target_names(),
            Self::Reconcile { operation, .. } => operation.row_names(),
        }
    }

    fn execute(
        &self,
        results: &[LawPlanNodeResult],
        ctx: &ExecutionContext,
    ) -> Result<DeclaredLaw, NowcastRefusal> {
        let (law, declaration) = match self {
            Self::Nowcast(nowcast) => {
                let result = nowcast.execute(ctx)?;
                (result.law(), result.declaration().clone())
            }
            Self::Reconcile { parent, operation } => {
                let parent = &results[*parent];
                let base = parent.law();
                admit(TableOperation::Reconcile, base).map_err(|unmet| {
                    let reasons = unmet.iter().map(ToString::to_string).collect::<Vec<_>>();
                    refusal(
                        antecedent_core::reason_code!("uncertainty_representation_insufficient"),
                        details::OPERATION_UNDECLARED,
                        reasons.join(", "),
                    )
                })?;
                if base.law().as_draws().is_none() {
                    base.requires(Operation::Sample).map_err(|error| {
                        refusal(
                            antecedent_core::reason_code!(
                                "uncertainty_representation_insufficient"
                            ),
                            details::OPERATION_UNDECLARED,
                            error.to_string(),
                        )
                    })?;
                }
                let result =
                    operation.execute_law(base.law(), base.declaration(), parent.names(), ctx)?;
                let mut declaration = result.declaration().clone();
                if self.names() != parent.names() {
                    let columns = self
                        .names()
                        .iter()
                        .map(|name| {
                            parent
                                .names()
                                .iter()
                                .position(|candidate| candidate == name)
                                .and_then(|index| base.declaration().coordinates().column(index))
                                .cloned()
                                .ok_or_else(|| invalid(format!("missing law coordinate {name}")))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    declaration = declaration
                        .with_coordinates(
                            Coordinates::per_column(columns)
                                .map_err(|error| invalid(error.to_string()))?,
                        )
                        .map_err(|error| invalid(error.to_string()))?;
                }
                (result.law(), declaration)
            }
        };
        DeclaredLaw::new(law, declaration, OperationOrigin::Form)
            .map_err(|error| invalid(error.to_string()))
    }
}

fn refusal(code: &'static str, detail: &'static str, message: impl Into<String>) -> NowcastRefusal {
    NowcastRefusal {
        refusals: vec![
            ExternalRefusal::new(code, "law_plan", detail).with_offending(message.into()),
        ],
    }
}

fn invalid(message: impl Into<String>) -> NowcastRefusal {
    refusal(antecedent_core::reason_code!("invalid_argument"), details::PARAMETER_INVALID, message)
}

fn artifact_refusal(message: impl Into<String>) -> NowcastRefusal {
    refusal(antecedent_core::reason_code!("invalid_argument"), details::ARTIFACT_REFUSED, message)
}

compiled_terminal! {
    /// A compiled declared-law graph. Its identity covers the graph's declaration.
    CompiledLawPlan {
        plan: LawPlan,
        steps: Vec<Step>,
        node_inputs: Vec<StageIdentity>,
        output: usize,
        retained_bytes: u64,
    }
}

impl LawPlan {
    /// Resolve the graph, validate its node declarations and lower it as one program.
    ///
    /// # Errors
    /// Invalid nodes, unknown or forward references, nested nowcast reconciliation, or a
    /// refusal from a node's compiler.
    pub fn compile(&self, ctx: &ExecutionContext) -> Result<CompiledLawPlan, NowcastRefusal> {
        super::lowering::refuse_reentry(ctx).map_err(|error| invalid(error.to_string()))?;
        if self.nodes.len() as u64 > ctx.composition_work_limit() {
            return Err(refusal(
                antecedent_core::reason_code!("execution_resource_limit"),
                details::RESOURCE_LIMIT,
                "the graph exceeds the composition work limit",
            ));
        }
        let slots = GraphSlots::new(self.nodes.iter().map(|node| node.id.as_str()))
            .map_err(|name| invalid(format!("duplicate or empty node id {name:?}")))?;
        let output = slots.get(&self.output).ok_or_else(|| invalid("unknown graph output"))?;
        let mut steps: Vec<Step> = Vec::with_capacity(self.nodes.len());
        let mut draw_counts: Vec<Option<u64>> = Vec::with_capacity(self.nodes.len());
        let mut node_inputs = Vec::with_capacity(self.nodes.len());
        let mut retained_bytes = 0u64;
        for (index, node) in self.nodes.iter().enumerate() {
            if ctx.cancellation.is_cancelled() {
                return Err(refusal(
                    antecedent_core::reason_code!("cancelled_no_claim"),
                    details::CANCELLED,
                    "law plan compilation cancelled",
                ));
            }
            let (step, draws) = match &node.operation {
                LawPlanOperation::Nowcast { declaration } => {
                    if declaration.reconciliation.is_some() {
                        return Err(invalid("declare reconciliation as its own graph node"));
                    }
                    let compiled = antecedent_io::nowcast_artifact::compile(declaration, ctx)?;
                    (Step::Nowcast(Box::new(compiled)), None)
                }
                LawPlanOperation::Reconcile { input, declaration } => {
                    let parent =
                        slots.get(input).filter(|parent| *parent < index).ok_or_else(|| {
                            invalid(format!("node {} needs an earlier input {input}", node.id))
                        })?;
                    let compiled =
                        CompiledReconciliation::for_law(declaration, steps[parent].names())?;
                    (
                        Step::Reconcile { parent, operation: compiled },
                        Some(draw_counts[parent].unwrap_or(declaration.draws as u64)),
                    )
                }
            };
            let width = step.names().len() as u64;
            retained_bytes = retained_bytes.saturating_add(
                width.saturating_mul(draws.unwrap_or(width).saturating_add(1)).saturating_mul(8),
            );
            draw_counts.push(draws);
            node_inputs.push(node.operation.input_identity());
            steps.push(step);
        }
        let question = Declaration::new(TAG).field("graph", &Wire(self)).finish();
        let lowered = lower_family_graph(
            steps[output].cell(),
            EVALUATOR,
            question,
            steps.iter().map(Step::effect).collect(),
        )
        .map_err(|error| invalid(error.to_string()))?;
        Ok(CompiledLawPlan {
            lowered,
            plan: self.clone(),
            steps,
            node_inputs,
            output,
            retained_bytes,
        })
    }
}

/// One published node of a declared-law graph.
#[derive(Clone)]
pub struct LawPlanNodeResult {
    id: String,
    names: Vec<String>,
    law: DeclaredLaw,
    unit: &'static str,
    inputs: StageIdentity,
}

impl LawPlanNodeResult {
    /// The node's stable identifier.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The coordinates in numerical column order.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The node's declared law.
    #[must_use]
    pub const fn law(&self) -> &DeclaredLaw {
        &self.law
    }

    /// The compiled operation's support unit.
    #[must_use]
    pub const fn unit(&self) -> &'static str {
        self.unit
    }
}

/// The declared laws returned by a single graph execution.
pub struct LawPlanResult {
    plan: LawPlan,
    identity: SemanticDigest,
    nodes: Vec<LawPlanNodeResult>,
    output: usize,
    recalculation: Option<Vec<NodeRecalcEntry>>,
    _lease: AdmissionLease,
}

impl CompiledLawPlan {
    /// Run all nodes under the graph identity. Publish the node results only after every
    /// operation succeeds.
    ///
    /// # Errors
    /// Any unit's support refusal, a resource limit, or a refusal of an operation.
    pub fn execute(&self, ctx: &ExecutionContext) -> Result<LawPlanResult, NowcastRefusal> {
        self.run(ctx, None, &[])
    }

    /// Run this graph using the node laws still held by `previous`. Only nodes whose inputs or
    /// upstream operations changed are evaluated. The returned receipt identifies the deciding
    /// change for each recomputed node. Result artifacts use the same format as a fresh run.
    ///
    /// # Errors
    /// Any unit's support refusal, a resource limit, or a refusal of an operation.
    pub fn recalculate(
        &self,
        previous: &LawPlanResult,
        ctx: &ExecutionContext,
    ) -> Result<LawPlanResult, NowcastRefusal> {
        let retained: BTreeMap<_, _> =
            previous.nodes.iter().map(|node| (node.id(), node)).collect();
        let identities = retained.iter().map(|(&id, node)| (id, node.inputs)).collect();
        let requested = self.plan.nodes.iter().zip(&self.node_inputs).map(|(node, &own)| {
            NodeStage { id: &node.id, own, dependencies: node.operation.inputs() }
        });
        let receipt = RecalcPlan::plan_nodes(&identities, requested)
            .map_err(|id| invalid(format!("invalid recalculation dependency {id:?}")))?;
        let reuse: Vec<_> = receipt
            .iter()
            .map(|entry| {
                if entry.status == NodeRecalcStatus::Reused {
                    Some(retained[entry.id.as_str()])
                } else {
                    None
                }
            })
            .collect();
        let mut result = self.run(ctx, None, &reuse)?;
        result.recalculation = Some(receipt);
        Ok(result)
    }

    fn run(
        &self,
        ctx: &ExecutionContext,
        expected: Option<&[NodeSeal]>,
        reuse: &[Option<&LawPlanNodeResult>],
    ) -> Result<LawPlanResult, NowcastRefusal> {
        let scoped = ctx.enter_lowered_dispatch(self.identity());
        let lease =
            scoped.acquire_admission(0, self.retained_bytes).map_err(|error| match error {
                antecedent_core::execution::AdmissionError::Cancelled => refusal(
                    antecedent_core::reason_code!("cancelled_no_claim"),
                    details::CANCELLED,
                    error.to_string(),
                ),
                _ => refusal(
                    antecedent_core::reason_code!("execution_resource_limit"),
                    details::RESOURCE_LIMIT,
                    error.to_string(),
                ),
            })?;
        let publications = self
            .steps
            .iter()
            .map(|step| {
                nested_family(Some(&scoped), step.cell()).map_err(|error| {
                    refusal(
                        antecedent_core::reason_code!("not_supported"),
                        match step {
                            Step::Nowcast(_) => {
                                antecedent_core::reason_details::nowcast::UNIT_NOT_SUPPORTED
                            }
                            Step::Reconcile { .. } => {
                                antecedent_core::reason_details::reconciliation::UNIT_NOT_SUPPORTED
                            }
                        },
                        error.to_string(),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut nodes = Vec::with_capacity(self.steps.len());
        for (index, (node, step)) in self.plan.nodes.iter().zip(&self.steps).enumerate() {
            if let Some(retained) = reuse.get(index).copied().flatten() {
                nodes.push(retained.clone());
                continue;
            }
            let law = step.execute(&nodes, &scoped)?;
            nodes.push(LawPlanNodeResult {
                id: node.id.clone(),
                names: step.names().to_vec(),
                law,
                unit: family_unit(step.cell()).as_str(),
                inputs: self.node_inputs[index],
            });
        }
        let result = LawPlanResult {
            plan: self.plan.clone(),
            identity: self.identity(),
            nodes,
            output: self.output,
            recalculation: None,
            _lease: lease,
        };
        if expected.is_some_and(|seals| result.seals() != seals) {
            return Err(artifact_refusal(
                "law plan replay differs from the stored node commitments",
            ));
        }
        for (index, publication) in publications.into_iter().enumerate() {
            if reuse.get(index).is_none_or(Option::is_none) {
                publication.finish(Ok::<_, NowcastRefusal>(()))?;
            }
        }
        Ok(result)
    }
}

#[derive(Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NodeSeal {
    identity: String,
    content: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanWire {
    version: u32,
    required_features: [String; 1],
    plan: LawPlan,
    identity: String,
    results: Vec<NodeSeal>,
}

impl LawPlanResult {
    /// The graph's compiled identity.
    #[must_use]
    pub const fn identity(&self) -> SemanticDigest {
        self.identity
    }

    /// The declared output node.
    #[must_use]
    pub fn output(&self) -> &LawPlanNodeResult {
        &self.nodes[self.output]
    }

    /// The laws in graph execution order.
    #[must_use]
    pub fn nodes(&self) -> &[LawPlanNodeResult] {
        &self.nodes
    }

    /// The work performed by a selective recalculation, in graph order.
    /// Fresh runs and artifact replays have no recalculation receipt.
    #[must_use]
    pub fn recalculation(&self) -> Option<&[NodeRecalcEntry]> {
        self.recalculation.as_deref()
    }

    fn seals(&self) -> Vec<NodeSeal> {
        self.nodes
            .iter()
            .map(|node| NodeSeal {
                identity: node.law.identity().to_hex(),
                content: node.law.content_digest().to_hex(),
            })
            .collect()
    }

    /// Export the graph, identity, and every node's law and content commitment in one artifact.
    /// Replay regenerates the values from the declarations and seeds.
    ///
    /// # Errors
    /// The graph cannot be encoded.
    pub fn export(&self) -> Result<Vec<u8>, NowcastRefusal> {
        antecedent_io::to_cbor(&PlanWire {
            version: VERSION,
            required_features: [FEATURE.to_owned()],
            plan: self.plan.clone(),
            identity: self.identity.to_hex(),
            results: self.seals(),
        })
        .map_err(NowcastRefusal::from)
    }
}

/// Recompile and replay a declared-law graph from one artifact.
///
/// # Errors
/// Invalid bytes, a mismatched graph or node identity, a mismatched content commitment,
/// or a refusal of a graph operation.
pub fn consume_law_plan_artifact(
    bytes: &[u8],
    expected_identity: Option<SemanticDigest>,
    ctx: &ExecutionContext,
) -> Result<LawPlanResult, NowcastRefusal> {
    if bytes.len() > artifact_byte_ceiling(ctx) {
        return Err(refusal(
            antecedent_core::reason_code!("execution_resource_limit"),
            details::RESOURCE_LIMIT,
            "law plan artifact exceeds the byte limit",
        ));
    }
    let _lease = admit_artifact_bytes(ctx, bytes.len()).map_err(NowcastRefusal::from)?;
    let wire: PlanWire = antecedent_io::from_cbor(bytes).map_err(NowcastRefusal::from)?;
    if wire.version != VERSION || wire.required_features != [FEATURE] {
        return Err(artifact_refusal("unsupported law plan artifact version or feature"));
    }
    let prepared = wire.plan.compile(ctx)?;
    if prepared.identity().to_hex() != wire.identity
        || expected_identity.is_some_and(|expected| prepared.identity() != expected)
    {
        return Err(artifact_refusal("law plan identity differs from the expected graph"));
    }
    prepared.run(ctx, Some(&wire.results), &[])
}

/// Replay an artifact whose original bytes were bound independently by the caller.
///
/// # Errors
/// As [`consume_law_plan_artifact`], or a retained byte identity mismatch.
pub fn consume_law_plan_artifact_expecting(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    expected_identity: Option<SemanticDigest>,
    ctx: &ExecutionContext,
) -> Result<LawPlanResult, NowcastRefusal> {
    antecedent_io::load_expecting(bytes, retained, |bytes| {
        consume_law_plan_artifact(bytes, expected_identity, ctx)
    })
}
