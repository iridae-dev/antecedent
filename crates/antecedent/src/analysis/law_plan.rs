//! Declared-law plans compiled from ordered operation graphs.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

mod aggregate;
mod attribute;
mod decision;
mod gaussian;
mod interval;
mod roll_forward;
mod stack;

pub use self::attribute::{AttributionDeclaration, AttributionLayer};
pub use self::decision::{DecisionLawBinding, LawDecisionDeclaration};
pub use self::interval::{ModelIntervalBounds, ModelIntervalDeclaration};
pub use self::roll_forward::RollForwardDeclaration;
pub use self::stack::{StackDeclaration, StackFitDependence, StackValidationRow};

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent_attribution::variance_budget::VarianceBudget;
use antecedent_contract::ExternalRefusal;
use antecedent_core::execution::AdmissionLease;
use antecedent_core::physical_operator::PhysicalEffect;
pub use antecedent_core::recalc::{NodeRecalcEntry, NodeRecalcStatus};
use antecedent_core::recalc::{NodeStage, RecalcPlan, StageIdentity};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_design::decision_eval::DecisionResult;
use antecedent_io::RetainedArtifactIdentity;
use antecedent_io::nowcast_artifact::{CompiledNowcast, CompiledReconciliation};
use antecedent_io::propagation_chain_record::GraphSlots;
use antecedent_io_core::MechanismCompositionPremisesWire;
use antecedent_io_core::artifact_admission::{admit_artifact_bytes, artifact_byte_ceiling};
use antecedent_model::aggregate::AggregateOperator;
use antecedent_model::compose::ComposedModelSpec;
use antecedent_stats::result_law::{
    Coordinates, DeclaredLaw, LawDeclaration, Operation, OperationOrigin, TableOperation, admit,
};
use serde::{Deserialize, Serialize};

use self::attribute::CompiledAttribution;
use self::decision::CompiledDecision;
use self::gaussian::GaussianModel;
use self::interval::CompiledModelInterval;
use super::nowcast::{
    NowcastDeclaration, NowcastRefusal, ReconciliationDeclaration, StructureRow, details,
};
use super::supplied_identity::{Declaration, Wire};
use super::supplied_terminal::{compiled_terminal, family_unit, lower_family_graph, nested_family};
use crate::planner::lowered::ProgramCell;

const VERSION: u32 = 5;
const FEATURE: &str = "propagation_chain_declared_law_v5";
const REPORT_FEATURE: &str = "declared_law_plan_aggregate_interval_v1";
const MULTI_INPUT_FEATURE: &str = "declared_law_plan_stacking_attribution_v1";
const GAUSSIAN_FEATURE: &str = "declared_law_plan_fitted_gaussian_v1";
const TAG: &str = "antecedent.declared_law_plan.v1";
const EVALUATOR: &str = "law_plan::execute";

/// A declared operation with its inputs named by node ID.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum LawPlanOperation {
    /// Evaluate a native fitted linear-Gaussian composition in its observed regime.
    FittedGaussian {
        /// The retained fitted mechanisms and their composition.
        declaration: Box<MechanismCompositionPremisesWire>,
    },
    /// Carry fitted mechanisms under the selection diagram and evaluate the target law.
    Transport {
        /// ID of a fitted model law.
        input: String,
        /// One selection diagram, the target context and any target-fitted replacements.
        /// The input graph supplies the edges.
        declaration: Box<MechanismCompositionPremisesWire>,
    },
    /// Form the joint predictive law of the declared nowcast targets.
    Nowcast {
        /// The model, observation design, data, and targets.
        declaration: Box<NowcastDeclaration>,
    },
    /// Compute the conditional law of the unobserved variables given point observations.
    Condition {
        /// ID of the input model law.
        input: String,
        /// Observed values by variable name.
        evidence: Vec<(String, f64)>,
    },
    /// Evaluate a model under a hard intervention.
    Intervene {
        /// ID of the input model law.
        input: String,
        /// Set or replace the intervention assignments by variable name.
        values: Vec<(String, f64)>,
    },
    /// Propagate a Gaussian state law through a declared linear transition and schedule.
    RollForward {
        /// ID of the initial law node.
        input: String,
        /// Transition and horizon.
        declaration: RollForwardDeclaration,
    },
    /// Fit a predictive mixture or carry the weights of a retained source mixture.
    Stack {
        /// Candidate laws in their declared order. For weight transfer the source
        /// stack is first, followed by its corresponding target candidates.
        inputs: Vec<String>,
        /// Evidence or assumption for the weight calculation.
        declaration: Box<StackDeclaration>,
    },
    /// Draw a predictive stack under explicit, replayable sampling settings.
    SampledStack {
        /// Candidate node IDs, preceded by the source stack for transfer.
        inputs: Vec<String>,
        /// Evidence or assumption for the weight calculation.
        declaration: Box<StackDeclaration>,
        /// Number of joint draws to retain.
        draws: usize,
        /// Seed for candidate selection and sampling.
        seed: u64,
    },
    /// Report a terminal variance budget over selected columns of aligned draws.
    Attribute {
        /// ID of the joint draw law.
        input: String,
        /// Outcome and layer columns.
        declaration: AttributionDeclaration,
    },
    /// Compute explicit linear aggregates of columns from one law.
    Aggregate {
        /// ID of the input law.
        input: String,
        /// Named weighted rows of input columns.
        rows: Vec<StructureRow>,
    },
    /// Report a model-conditional equal-tailed interval without a coverage claim.
    ModelInterval {
        /// ID of the input law.
        input: String,
        /// Column and level of the terminal interval.
        declaration: ModelIntervalDeclaration,
    },
    /// Score a decision contract against the named input laws.
    Decide {
        /// IDs of the law inputs, matching the declared binding order.
        inputs: Vec<String>,
        /// The retained contract, bindings and draw plan.
        declaration: Box<LawDecisionDeclaration>,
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
            Self::Nowcast { .. } | Self::FittedGaussian { .. } => &[],
            Self::Stack { inputs, .. }
            | Self::SampledStack { inputs, .. }
            | Self::Decide { inputs, .. } => inputs,
            Self::Reconcile { input, .. }
            | Self::Transport { input, .. }
            | Self::RollForward { input, .. }
            | Self::Attribute { input, .. }
            | Self::Aggregate { input, .. }
            | Self::ModelInterval { input, .. }
            | Self::Condition { input, .. }
            | Self::Intervene { input, .. } => std::slice::from_ref(input),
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
    /// The ID of the output law or terminal report node.
    pub output: String,
}

enum Step {
    FittedGaussian {
        spec: Box<ComposedModelSpec>,
        names: Vec<String>,
    },
    Transport {
        parent: usize,
        target: Box<ComposedModelSpec>,
        names: Vec<String>,
    },
    Condition {
        parent: usize,
        evidence: Vec<(String, f64)>,
        names: Vec<String>,
    },
    Intervene {
        parent: usize,
        values: Vec<(String, f64)>,
        names: Vec<String>,
    },
    Nowcast(Box<CompiledNowcast>),
    Stack {
        parents: Vec<usize>,
        declaration: Box<StackDeclaration>,
        names: Vec<String>,
        order: Vec<usize>,
        sampling: Option<(usize, u64)>,
    },
    Terminal {
        parents: Vec<usize>,
        operation: TerminalOperation,
    },
    Aggregate {
        parent: usize,
        operator: AggregateOperator,
    },
    RollForward {
        parent: usize,
        declaration: RollForwardDeclaration,
    },
    Reconcile {
        parent: usize,
        operation: CompiledReconciliation,
    },
}

// Retain the operation-specific input needed downstream, even when the
// published form (a finite table or draws) no longer encodes the weights.
#[derive(Clone)]
enum Backing {
    Gaussian(Arc<GaussianModel>),
    Stack(Arc<[f64]>),
    None,
}

type NodeValue = (DeclaredLaw, Backing);

impl Step {
    fn cell(&self) -> ProgramCell {
        match self {
            Self::Nowcast(_) | Self::RollForward { .. } => ProgramCell::Nowcast,
            Self::FittedGaussian { .. } | Self::Intervene { .. } => {
                ProgramCell::FittedMechanismQuery
            }
            Self::Transport { .. } => ProgramCell::FittedMechanismTransport,
            Self::Condition { .. } => ProgramCell::AggregateObservation,
            Self::Stack { .. } => ProgramCell::DeclaredLawStacking,
            Self::Terminal { operation, .. } => operation.cell(),
            Self::Aggregate { .. } => ProgramCell::DeclaredLawAggregate,
            Self::Reconcile { .. } => ProgramCell::LawReconciliation,
        }
    }

    fn effect(&self) -> PhysicalEffect {
        match self {
            Self::Nowcast(_) | Self::RollForward { .. } => PhysicalEffect::Scan,
            Self::FittedGaussian { .. } => PhysicalEffect::ReuseFrozenFit,
            Self::Transport { .. } => PhysicalEffect::Transport,
            Self::Condition { .. } | Self::Reconcile { .. } => PhysicalEffect::Condition,
            Self::Intervene { .. } => PhysicalEffect::Intervene,
            Self::Stack { declaration, .. } => match declaration.as_ref() {
                StackDeclaration::Fit { .. } => PhysicalEffect::Fit,
                StackDeclaration::Transfer { .. } | StackDeclaration::MappedTransfer { .. } => {
                    PhysicalEffect::Transport
                }
            },
            Self::Terminal { .. } => PhysicalEffect::Solve,
            Self::Aggregate { .. } => PhysicalEffect::Read,
        }
    }

    fn names(&self) -> &[String] {
        match self {
            Self::Nowcast(nowcast) => nowcast.target_names(),
            Self::RollForward { declaration, .. } => &declaration.state_columns,
            Self::FittedGaussian { names, .. }
            | Self::Transport { names, .. }
            | Self::Condition { names, .. }
            | Self::Intervene { names, .. }
            | Self::Stack { names, .. } => names,
            Self::Terminal { .. } => &[],
            Self::Aggregate { operator, .. } => operator.names(),
            Self::Reconcile { operation, .. } => operation.row_names(),
        }
    }

    fn execute(
        &self,
        results: &[LawPlanNodeResult],
        ctx: &ExecutionContext,
    ) -> Result<NodeValue, NowcastRefusal> {
        let (law, declaration) = match self {
            Self::FittedGaussian { spec, .. } => {
                let (law, model) = gaussian::source(spec, ctx)?;
                return Ok((law, Backing::Gaussian(Arc::new(model))));
            }
            Self::Transport { parent, target, .. } => {
                let parent = &results[*parent];
                let model = parent.model().ok_or_else(|| {
                    refusal(
                        antecedent_core::reason_code!("route_not_supported"),
                        antecedent_core::reason_details::mechanism_transport::ORIGIN_NOT_FITTED,
                        "transport requires the input law's fitted mechanisms",
                    )
                })?;
                let (law, model) = gaussian::transport(model, parent.law(), target, ctx)?;
                return Ok((law, Backing::Gaussian(Arc::new(model))));
            }
            Self::Condition { parent, evidence, .. } => {
                let parent = &results[*parent];
                admit_operation(TableOperation::Condition, parent.law())?;
                let model = parent.model().ok_or_else(|| invalid("missing conditional model"))?;
                return Ok((
                    gaussian::condition(parent.law(), model, evidence, ctx)?,
                    Backing::None,
                ));
            }
            Self::Intervene { parent, values, .. } => {
                let parent = &results[*parent];
                admit_operation(TableOperation::Intervene, parent.law())?;
                let model = parent.model().ok_or_else(|| invalid("missing intervention model"))?;
                let (law, model) = gaussian::intervene(parent.law(), model, values, ctx)?;
                return Ok((law, Backing::Gaussian(Arc::new(model))));
            }
            Self::Nowcast(nowcast) => {
                let result = nowcast.execute(ctx)?;
                (result.law(), result.declaration().clone())
            }
            Self::RollForward { parent, declaration } => {
                return Ok((declaration.execute(results[*parent].law(), ctx)?, Backing::None));
            }
            Self::Stack { parents, declaration, order, sampling, .. } => {
                let inputs =
                    parents.iter().map(|&parent| results[parent].law()).collect::<Vec<_>>();
                let transfer = match &results[parents[0]].backing {
                    Backing::Stack(weights) => Some((weights.as_ref(), order.as_slice())),
                    _ => None,
                };
                let (law, weights) = declaration.execute(&inputs, transfer, *sampling, ctx)?;
                return Ok((law, Backing::Stack(weights.into())));
            }
            Self::Aggregate { parent, operator } => {
                return Ok((
                    aggregate::execute(operator, results[*parent].law(), ctx)?,
                    Backing::None,
                ));
            }
            Self::Terminal { .. } => {
                return Err(invalid("the operation publishes a terminal report"));
            }
            Self::Reconcile { parent, operation } => {
                let parent = &results[*parent];
                let base = parent.law();
                admit_operation(TableOperation::Reconcile, base)?;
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
                let declaration =
                    reconcile_declaration(self.names(), parent, base, result.declaration())?;
                (result.law(), declaration)
            }
        };
        DeclaredLaw::new(law, declaration, OperationOrigin::Form)
            .map(|law| (law, Backing::None))
            .map_err(|error| invalid(error.to_string()))
    }
}

fn reconcile_declaration(
    names: &[String],
    parent: &LawPlanNodeResult,
    base: &DeclaredLaw,
    declaration: &LawDeclaration,
) -> Result<LawDeclaration, NowcastRefusal> {
    let mut declaration = declaration.clone();
    if names != parent.names() {
        let columns = names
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
                Coordinates::per_column(columns).map_err(|error| invalid(error.to_string()))?,
            )
            .map_err(|error| invalid(error.to_string()))?;
    }
    Ok(declaration)
}

fn admit_operation(operation: TableOperation, law: &DeclaredLaw) -> Result<(), NowcastRefusal> {
    admit(operation, law).map_err(|unmet| {
        let reasons = unmet.iter().map(ToString::to_string).collect::<Vec<_>>();
        refusal(
            antecedent_core::reason_code!("uncertainty_representation_insufficient"),
            details::OPERATION_UNDECLARED,
            reasons.join(", "),
        )
    })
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
    fn required_features(&self) -> Vec<String> {
        let mut features = vec![FEATURE.to_owned()];
        if self.nodes.iter().any(|node| {
            matches!(
                node.operation,
                LawPlanOperation::FittedGaussian { .. }
                    | LawPlanOperation::Transport { .. }
                    | LawPlanOperation::RollForward { .. }
                    | LawPlanOperation::Condition { .. }
                    | LawPlanOperation::Intervene { .. }
            )
        }) {
            features.push(GAUSSIAN_FEATURE.to_owned());
        }
        if self.nodes.iter().any(|node| {
            matches!(
                node.operation,
                LawPlanOperation::Stack { .. }
                    | LawPlanOperation::SampledStack { .. }
                    | LawPlanOperation::Attribute { .. }
            )
        }) {
            features.push(MULTI_INPUT_FEATURE.to_owned());
        }
        if self.nodes.iter().any(|node| {
            matches!(
                node.operation,
                LawPlanOperation::Aggregate { .. }
                    | LawPlanOperation::ModelInterval { .. }
                    | LawPlanOperation::Decide { .. }
            )
        }) {
            features.push(REPORT_FEATURE.to_owned());
        }
        features
    }

    /// Resolve the graph, validate its node declarations and lower it as one program.
    ///
    /// # Errors
    /// Invalid nodes, unknown or forward references, nested nowcast reconciliation, or a
    /// refusal from a node's compiler.
    #[allow(
        clippy::too_many_lines,
        reason = "dispatches the law-plan declarations and binds their dependencies in node order"
    )]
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
            let earlier = |input: &str| {
                slots.get(input).filter(|parent| *parent < index).ok_or_else(|| {
                    invalid(format!("node {} needs an earlier input {input}", node.id))
                })
            };
            let (step, draws) = match &node.operation {
                LawPlanOperation::FittedGaussian { declaration } => {
                    let spec = gaussian::spec(declaration)?.canonical();
                    let names = spec.mechanisms.iter().map(|m| m.variable.clone()).collect();
                    (Step::FittedGaussian { spec: Box::new(spec), names }, None)
                }
                LawPlanOperation::Transport { input, declaration } => {
                    let parent = earlier(input)?;
                    let target = gaussian::spec(declaration)?.canonical();
                    let names = steps[parent].names().to_vec();
                    gaussian::check_target(&target, &names)?;
                    (Step::Transport { parent, target: Box::new(target), names }, None)
                }
                LawPlanOperation::Nowcast { declaration } => {
                    if declaration.reconciliation.is_some() {
                        return Err(invalid("declare reconciliation as its own graph node"));
                    }
                    let compiled = antecedent_io::nowcast_artifact::compile(declaration, ctx)?;
                    (Step::Nowcast(Box::new(compiled)), None)
                }
                LawPlanOperation::Condition { input, evidence } => {
                    let parent = earlier(input)?;
                    let evidence = gaussian::assignments(steps[parent].names(), evidence)?;
                    let names: Vec<_> = steps[parent]
                        .names()
                        .iter()
                        .filter(|name| !evidence.iter().any(|(observed, _)| observed == *name))
                        .cloned()
                        .collect();
                    if names.is_empty() {
                        return Err(invalid("condition leaves no unobserved variables"));
                    }
                    (Step::Condition { parent, evidence, names }, None)
                }
                LawPlanOperation::Intervene { input, values } => {
                    let parent = earlier(input)?;
                    let names = steps[parent].names().to_vec();
                    let values = gaussian::assignments(&names, values)?;
                    (Step::Intervene { parent, values, names }, None)
                }
                LawPlanOperation::RollForward { input, declaration } => {
                    let parent = earlier(input)?;
                    declaration.check(steps[parent].names())?;
                    (Step::RollForward { parent, declaration: declaration.clone() }, None)
                }
                LawPlanOperation::Stack { inputs, declaration }
                | LawPlanOperation::SampledStack { inputs, declaration, .. } => {
                    let sampling = match &node.operation {
                        LawPlanOperation::SampledStack { draws: 0, .. } => {
                            return Err(invalid("a sampled stack needs positive draws"));
                        }
                        LawPlanOperation::SampledStack { draws, seed, .. } => Some((*draws, *seed)),
                        _ => None,
                    };
                    let parents =
                        inputs.iter().map(|input| earlier(input)).collect::<Result<Vec<_>, _>>()?;
                    let candidates = declaration.candidates(&parents);
                    if candidates.len() < 2
                        || parents.iter().collect::<std::collections::BTreeSet<_>>().len()
                            != parents.len()
                    {
                        return Err(invalid(
                            "stack requires at least two distinct candidate nodes",
                        ));
                    }
                    let names = steps[candidates[0]].names().to_vec();
                    if parents.iter().any(|&parent| steps[parent].names() != names) {
                        return Err(refusal(
                            antecedent_core::reason_code!("quantity_semantics_mismatch"),
                            antecedent_core::reason_details::law_plan::COORDINATES_OR_READING,
                            "stack requires identical candidate column names and order",
                        ));
                    }
                    let width = names.len() as u64;
                    retained_bytes = retained_bytes.saturating_add(
                        width
                            .saturating_mul(width.saturating_add(1))
                            .saturating_mul(candidates.len() as u64)
                            .saturating_mul(8),
                    );
                    let order = if matches!(declaration.as_ref(), StackDeclaration::Fit { .. }) {
                        Vec::new()
                    } else {
                        let Step::Stack { parents: source_inputs, declaration: source, .. } =
                            &steps[parents[0]]
                        else {
                            return Err(invalid("weight transfer requires a source stack node"));
                        };
                        let sources = source
                            .candidates(source_inputs)
                            .iter()
                            .map(|&i| self.nodes[i].id.as_str())
                            .collect::<Vec<_>>();
                        let targets = candidates
                            .iter()
                            .map(|&i| {
                                let parent = match &steps[i] {
                                    Step::Transport { parent, .. } => {
                                        Some(self.nodes[*parent].id.as_str())
                                    }
                                    _ => None,
                                };
                                (self.nodes[i].id.as_str(), parent)
                            })
                            .collect::<Vec<_>>();
                        declaration.source_order(&sources, &targets)?
                    };
                    retained_bytes =
                        retained_bytes.saturating_add((candidates.len() as u64).saturating_mul(8));
                    (
                        Step::Stack {
                            parents,
                            declaration: declaration.clone(),
                            names,
                            order,
                            sampling,
                        },
                        sampling.map(|(draws, _)| draws as u64),
                    )
                }
                LawPlanOperation::Attribute { input, declaration } => {
                    if output != index || index + 1 != self.nodes.len() {
                        return Err(invalid("attribution must be the final node and graph output"));
                    }
                    let parent = earlier(input)?;
                    let operation = declaration.compile(steps[parent].names())?;
                    (
                        Step::Terminal {
                            parents: vec![parent],
                            operation: TerminalOperation::Attribute(operation),
                        },
                        None,
                    )
                }
                LawPlanOperation::Aggregate { input, rows } => {
                    let parent = earlier(input)?;
                    let operator = aggregate::compile(steps[parent].names(), rows)?;
                    (Step::Aggregate { parent, operator }, draw_counts[parent])
                }
                LawPlanOperation::ModelInterval { input, declaration } => {
                    if output != index || index + 1 != self.nodes.len() {
                        return Err(invalid(
                            "a model interval must be the final node and graph output",
                        ));
                    }
                    let parent = earlier(input)?;
                    let operation = declaration.compile(steps[parent].names())?;
                    (
                        Step::Terminal {
                            parents: vec![parent],
                            operation: TerminalOperation::ModelInterval(operation),
                        },
                        None,
                    )
                }
                LawPlanOperation::Decide { inputs, declaration } => {
                    if output != index || index + 1 != self.nodes.len() {
                        return Err(invalid("a decision must be the final node and graph output"));
                    }
                    let parents =
                        inputs.iter().map(|input| earlier(input)).collect::<Result<Vec<_>, _>>()?;
                    let names =
                        parents.iter().map(|&parent| steps[parent].names()).collect::<Vec<_>>();
                    let operation = declaration.compile(&names, ctx)?;
                    (
                        Step::Terminal { parents, operation: TerminalOperation::Decide(operation) },
                        None,
                    )
                }
                LawPlanOperation::Reconcile { input, declaration } => {
                    let parent = earlier(input)?;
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
    backing: Backing,
    unit: &'static str,
    inputs: StageIdentity,
}

impl LawPlanNodeResult {
    fn model(&self) -> Option<&GaussianModel> {
        match &self.backing {
            Backing::Gaussian(model) => Some(model),
            _ => None,
        }
    }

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

/// A published terminal variance budget bound to the law it attributes.
#[derive(Clone)]
pub struct LawPlanAttribution {
    id: String,
    law_identity: SemanticDigest,
    input_identity: StageIdentity,
    budget: VarianceBudget,
}

impl LawPlanAttribution {
    /// The terminal node ID.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The input law whose variance is attributed.
    #[must_use]
    pub const fn law_identity(&self) -> SemanticDigest {
        self.law_identity
    }

    /// Variance shares and closure of the budget.
    #[must_use]
    pub const fn budget(&self) -> &VarianceBudget {
        &self.budget
    }
}

/// A terminal model interval bound to its input law.
#[derive(Clone)]
pub struct LawPlanModelInterval {
    id: String,
    law_identity: SemanticDigest,
    input_identity: StageIdentity,
    bounds: ModelIntervalBounds,
}

impl LawPlanModelInterval {
    /// The terminal node ID.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The identity of the law whose quantiles were evaluated.
    #[must_use]
    pub const fn law_identity(&self) -> SemanticDigest {
        self.law_identity
    }

    /// The two quantile brackets.
    #[must_use]
    pub const fn bounds(&self) -> &ModelIntervalBounds {
        &self.bounds
    }
}

/// A terminal decision result and its bound source laws.
#[derive(Clone)]
pub struct LawPlanDecision {
    id: String,
    source_identity: SemanticDigest,
    input_identity: StageIdentity,
    result: Box<DecisionResult>,
    content: String,
}

impl LawPlanDecision {
    /// The terminal node ID.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The ordered input laws' commitment.
    #[must_use]
    pub const fn source_identity(&self) -> SemanticDigest {
        self.source_identity
    }

    /// The evaluated decision, including its obligations.
    #[must_use]
    pub fn result(&self) -> &DecisionResult {
        &self.result
    }
}

enum TerminalOperation {
    Attribute(CompiledAttribution),
    ModelInterval(CompiledModelInterval),
    Decide(CompiledDecision),
}

impl TerminalOperation {
    fn cell(&self) -> ProgramCell {
        match self {
            Self::Attribute(_) => ProgramCell::DeclaredLawAttribution,
            Self::ModelInterval(_) => ProgramCell::DeclaredLawModelInterval,
            Self::Decide(_) => ProgramCell::DeclaredLawDecision,
        }
    }

    fn execute(
        &self,
        id: &str,
        input_identity: StageIdentity,
        parents: &[usize],
        nodes: &[LawPlanNodeResult],
        ctx: &ExecutionContext,
    ) -> Result<TerminalReport, NowcastRefusal> {
        let law = nodes[parents[0]].law();
        let law_identity = law.identity();
        let id = id.to_owned();
        Ok(match self {
            Self::Attribute(operation) => TerminalReport::Attribution(LawPlanAttribution {
                id,
                law_identity,
                input_identity,
                budget: operation.execute(law, ctx)?,
            }),
            Self::ModelInterval(operation) => TerminalReport::ModelInterval(LawPlanModelInterval {
                id,
                law_identity,
                input_identity,
                bounds: operation.execute(law, ctx)?,
            }),
            Self::Decide(operation) => {
                let (mut result, source_identity, content) =
                    operation.execute(parents, nodes, ctx)?;
                result.set_measurement_unit(Some((
                    "capability",
                    family_unit(ProgramCell::DeclaredLawDecision).as_str(),
                )));
                TerminalReport::Decision(LawPlanDecision {
                    id,
                    source_identity,
                    input_identity,
                    result: Box::new(result),
                    content,
                })
            }
        })
    }
}

#[derive(Clone)]
enum TerminalReport {
    Attribution(LawPlanAttribution),
    ModelInterval(LawPlanModelInterval),
    Decision(LawPlanDecision),
}

impl TerminalReport {
    fn node(&self) -> (&str, StageIdentity) {
        match self {
            Self::Attribution(report) => (report.id(), report.input_identity),
            Self::ModelInterval(report) => (report.id(), report.input_identity),
            Self::Decision(report) => (report.id(), report.input_identity),
        }
    }

    fn seal(&self) -> NodeSeal {
        match self {
            Self::Attribution(report) => NodeSeal {
                identity: report.law_identity.to_hex(),
                content: attribute::content(&report.budget).to_hex(),
            },
            Self::ModelInterval(report) => NodeSeal {
                identity: report.law_identity.to_hex(),
                content: report.bounds.content().to_hex(),
            },
            Self::Decision(report) => NodeSeal {
                identity: report.source_identity.to_hex(),
                content: report.content.clone(),
            },
        }
    }
}

/// The declared laws and optional terminal report returned by a graph.
pub struct LawPlanResult {
    plan: LawPlan,
    identity: SemanticDigest,
    nodes: Vec<LawPlanNodeResult>,
    output: usize,
    terminal: Option<TerminalReport>,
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
        self.run(ctx, None, &[], None)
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
        let identities = retained
            .iter()
            .map(|(&id, node)| (id, node.inputs))
            .chain(previous.terminal.iter().map(TerminalReport::node))
            .collect();
        let requested = self.plan.nodes.iter().zip(&self.node_inputs).map(|(node, &own)| {
            NodeStage { id: &node.id, own, dependencies: node.operation.inputs() }
        });
        let receipt = RecalcPlan::plan_nodes(&identities, requested)
            .map_err(|id| invalid(format!("invalid recalculation dependency {id:?}")))?;
        let reuse: Vec<_> = receipt
            .iter()
            .map(|entry| {
                if entry.status == NodeRecalcStatus::Reused {
                    retained.get(entry.id.as_str()).copied()
                } else {
                    None
                }
            })
            .collect();
        let terminal = previous.terminal.as_ref().filter(|report| {
            receipt.iter().any(|entry| {
                entry.id == report.node().0 && entry.status == NodeRecalcStatus::Reused
            })
        });
        let mut result = self.run(ctx, None, &reuse, terminal)?;
        result.recalculation = Some(receipt);
        Ok(result)
    }

    fn run(
        &self,
        ctx: &ExecutionContext,
        expected: Option<&[NodeSeal]>,
        reuse: &[Option<&LawPlanNodeResult>],
        retained_terminal: Option<&TerminalReport>,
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
                        error.code(),
                        match step {
                            Step::Nowcast(_) | Step::RollForward { .. } => {
                                antecedent_core::reason_details::nowcast::UNIT_NOT_SUPPORTED
                            }
                            Step::FittedGaussian { .. }
                            | Step::Transport { .. }
                            | Step::Condition { .. }
                            | Step::Intervene { .. }
                            | Step::Stack { .. }
                            | Step::Terminal { .. }
                            | Step::Aggregate { .. } => error.detail,
                            Step::Reconcile { .. } => {
                                antecedent_core::reason_details::reconciliation::UNIT_NOT_SUPPORTED
                            }
                        },
                        error.to_string(),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut nodes = Vec::<LawPlanNodeResult>::with_capacity(self.steps.len());
        let mut output = self.output;
        let mut terminal = None;
        for (index, (node, step)) in self.plan.nodes.iter().zip(&self.steps).enumerate() {
            if let Step::Terminal { parents, operation } = step {
                output = parents[0];
                terminal = Some(if let Some(retained) = retained_terminal {
                    retained.clone()
                } else {
                    operation.execute(
                        &node.id,
                        self.node_inputs[index],
                        parents,
                        &nodes,
                        &scoped,
                    )?
                });
                continue;
            }
            if let Some(retained) = reuse.get(index).copied().flatten() {
                nodes.push(retained.clone());
                continue;
            }
            let (law, backing) = step.execute(&nodes, &scoped)?;
            nodes.push(LawPlanNodeResult {
                id: node.id.clone(),
                names: step.names().to_vec(),
                law,
                backing,
                unit: family_unit(step.cell()).as_str(),
                inputs: self.node_inputs[index],
            });
        }
        let result = LawPlanResult {
            plan: self.plan.clone(),
            identity: self.identity(),
            nodes,
            output,
            terminal,
            recalculation: None,
            _lease: lease,
        };
        if expected.is_some_and(|seals| result.seals() != seals) {
            return Err(artifact_refusal(
                "law plan replay differs from the stored node commitments",
            ));
        }
        for (index, publication) in publications.into_iter().enumerate() {
            let reused_terminal = index == self.output && retained_terminal.is_some();
            if !reused_terminal && reuse.get(index).is_none_or(Option::is_none) {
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
    required_features: Vec<String>,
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

    /// The output law. For a terminal report this is the law the report describes.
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

    /// The terminal attribution report, if the graph requested one.
    #[must_use]
    pub const fn attribution(&self) -> Option<&LawPlanAttribution> {
        match &self.terminal {
            Some(TerminalReport::Attribution(report)) => Some(report),
            _ => None,
        }
    }

    /// The terminal model-based interval, if the graph requested one.
    #[must_use]
    pub const fn model_interval(&self) -> Option<&LawPlanModelInterval> {
        match &self.terminal {
            Some(TerminalReport::ModelInterval(report)) => Some(report),
            _ => None,
        }
    }

    /// The terminal decision, if the graph requested one.
    #[must_use]
    pub const fn decision(&self) -> Option<&LawPlanDecision> {
        match &self.terminal {
            Some(TerminalReport::Decision(report)) => Some(report),
            _ => None,
        }
    }

    fn seals(&self) -> Vec<NodeSeal> {
        self.nodes
            .iter()
            .map(|node| NodeSeal {
                identity: node.law.identity().to_hex(),
                content: node.law.content_digest().to_hex(),
            })
            .chain(self.terminal.iter().map(TerminalReport::seal))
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
            required_features: self.plan.required_features(),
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
    if wire.version != VERSION || wire.required_features != wire.plan.required_features() {
        return Err(artifact_refusal("unsupported law plan artifact version or feature"));
    }
    let prepared = wire.plan.compile(ctx)?;
    if prepared.identity().to_hex() != wire.identity
        || expected_identity.is_some_and(|expected| prepared.identity() != expected)
    {
        return Err(artifact_refusal("law plan identity differs from the expected graph"));
    }
    prepared.run(ctx, Some(&wire.results), &[], None)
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
