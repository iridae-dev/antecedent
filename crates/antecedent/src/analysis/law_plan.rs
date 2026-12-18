//! Declared-law plans compiled from ordered operation graphs.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

mod aggregate;
mod attribute;
mod decision;
mod gaussian;
mod interval;
mod roll_forward;
mod runner;
#[cfg(test)]
mod runner_tests;
mod stack;
pub(crate) mod standalone;

pub use self::attribute::{AttributionDeclaration, AttributionLayer};
pub use self::decision::{DecisionLawBinding, LawDecisionDeclaration};
pub use self::interval::{ModelIntervalBounds, ModelIntervalDeclaration};
pub use self::roll_forward::RollForwardDeclaration;
pub use self::stack::{StackDeclaration, StackFitDependence, StackValidationRow};

use std::sync::Arc;

use antecedent_attribution::variance_budget::VarianceBudget;
use antecedent_contract::ExternalRefusal;
use antecedent_core::execution::AdmissionLease;
use antecedent_core::physical_operator::PhysicalEffect;
use antecedent_core::recalc::StageIdentity;
pub use antecedent_core::recalc::{NodeRecalcEntry, NodeRecalcStatus};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_design::decision_eval::DecisionResult;
use antecedent_io::RetainedArtifactIdentity;
use antecedent_io::nowcast_artifact::{CompiledNowcast, CompiledReconciliation};
use antecedent_io::propagation_chain_record::GraphSlots;
use antecedent_io_core::MechanismCompositionPremisesWire;
use antecedent_io_core::artifact_admission::{admit_artifact_bytes, artifact_byte_ceiling};
use antecedent_io_core::compiled_study::{
    self, SealWire, StatementWire, StudyExtras, StudyInvariant, StudyParts,
};
use antecedent_model::aggregate::AggregateOperator;
use antecedent_model::compose::ComposedModelSpec;
use antecedent_stats::result_law::{
    Coordinates, DeclaredLaw, LawDeclaration, Operation, TableOperation,
};
use serde::{Deserialize, Serialize};

use self::attribute::CompiledAttribution;
use self::decision::CompiledDecision;
use self::gaussian::GaussianModel;
use self::interval::CompiledModelInterval;
use self::runner::{
    Inputs, PlanOperation, admit_operation, derive_law, ensure_active, ensure_work,
    finish_publications, node_bytes, open_publications, plan_recalculation, reserve_plan,
    run_operation, stack_bytes, stamp_terminal, unit_of,
};
use super::nowcast::{
    NowcastDeclaration, NowcastRefusal, NowcastResult, Reconciliation, ReconciliationDeclaration,
    StructureRow, details,
};
use super::supplied_identity::{Declaration, Wire};
use super::supplied_terminal::{compiled_terminal, lower_family_graph};
use crate::planner::lowered::ProgramCell;

const VERSION: u32 = 5;
const FEATURE: &str = "propagation_chain_declared_law_v5";
const REPORT_FEATURE: &str = "declared_law_plan_aggregate_interval_v1";
const MULTI_INPUT_FEATURE: &str = "declared_law_plan_stacking_attribution_v1";
const GAUSSIAN_FEATURE: &str = "declared_law_plan_fitted_gaussian_v1";
const TAG: &str = "antecedent.declared_law_plan.v1";
const EVALUATOR: &str = "law_plan::execute";
/// The magic every study container opens with.
const CONTAINER_MAGIC: &[u8] = b"CAUSAL\0\0";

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
        // The draws the reconciliation works over: the input's own, or the declared count.
        draws: u64,
    },
}

// Retain the operation-specific input needed downstream, even when the
// published form (a finite table or draws) no longer encodes the weights.
#[derive(Clone)]
enum Backing {
    Gaussian(Arc<GaussianModel>),
    Stack(Arc<[f64]>),
    // The filtered states and checks of a nowcast beside its published law.
    Nowcast(Arc<NowcastResult>),
    // A reconciliation a standalone route returns beside its published law.
    Reconciliation(Arc<Reconciliation>),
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

    // The family detail a step's unsupported unit is refused under. Steps that publish under
    // the nowcast and reconciliation families keep those families' details.
    fn unit_detail(&self, gate_detail: &'static str) -> &'static str {
        match self {
            Self::Nowcast(_) | Self::RollForward { .. } => {
                antecedent_core::reason_details::nowcast::UNIT_NOT_SUPPORTED
            }
            Self::Reconcile { .. } => {
                antecedent_core::reason_details::reconciliation::UNIT_NOT_SUPPORTED
            }
            Self::FittedGaussian { .. }
            | Self::Transport { .. }
            | Self::Condition { .. }
            | Self::Intervene { .. }
            | Self::Stack { .. }
            | Self::Terminal { .. }
            | Self::Aggregate { .. } => gate_detail,
        }
    }
}

impl PlanOperation for Step {
    fn parents(&self) -> &[usize] {
        match self {
            Self::FittedGaussian { .. } | Self::Nowcast(_) => &[],
            Self::Transport { parent, .. }
            | Self::Condition { parent, .. }
            | Self::Intervene { parent, .. }
            | Self::Aggregate { parent, .. }
            | Self::RollForward { parent, .. }
            | Self::Reconcile { parent, .. } => std::slice::from_ref(parent),
            Self::Stack { parents, .. } | Self::Terminal { parents, .. } => parents,
        }
    }

    fn admission(&self) -> Option<TableOperation> {
        match self {
            Self::RollForward { .. } => Some(TableOperation::RollForward),
            Self::Stack { .. } => Some(TableOperation::Stack),
            Self::Transport { .. } => Some(TableOperation::Transport),
            Self::Condition { .. } => Some(TableOperation::Condition),
            Self::Intervene { .. } => Some(TableOperation::Intervene),
            Self::Aggregate { .. } => Some(TableOperation::Aggregate),
            Self::Reconcile { .. } => Some(TableOperation::Reconcile),
            Self::FittedGaussian { .. } | Self::Nowcast(_) | Self::Terminal { .. } => None,
        }
    }

    // A weight transfer's first input is the source stack, not a candidate.
    fn admitted_slots(&self) -> std::ops::Range<usize> {
        match self {
            Self::Stack { parents, declaration, .. } => {
                let first = parents.len() - declaration.candidates(parents).len();
                first..parents.len()
            }
            _ => 0..self.parents().len(),
        }
    }

    fn resolve(&self, inputs: &Inputs<'_>) -> Result<(), NowcastRefusal> {
        match self {
            Self::Transport { .. } if inputs.model(0).is_none() => Err(refusal(
                antecedent_core::reason_code!("route_not_supported"),
                antecedent_core::reason_details::mechanism_transport::ORIGIN_NOT_FITTED,
                "transport requires the input law's fitted mechanisms",
            )),
            _ => Ok(()),
        }
    }

    fn compute(
        &self,
        inputs: &Inputs<'_>,
        ctx: &ExecutionContext,
    ) -> Result<NodeValue, NowcastRefusal> {
        match self {
            Self::FittedGaussian { spec, .. } => {
                let (law, model) = gaussian::source(spec, ctx)?;
                Ok((law, Backing::Gaussian(Arc::new(model))))
            }
            Self::Transport { target, .. } => {
                let model = inputs.model(0).ok_or_else(|| invalid("missing transport model"))?;
                let (law, model) = gaussian::transport(model, inputs.law(0), target, ctx)?;
                Ok((law, Backing::Gaussian(Arc::new(model))))
            }
            Self::Condition { evidence, .. } => {
                let model = inputs.model(0).ok_or_else(|| invalid("missing conditional model"))?;
                Ok((gaussian::condition(inputs.law(0), model, evidence, ctx)?, Backing::None))
            }
            Self::Intervene { values, .. } => {
                let model = inputs.model(0).ok_or_else(|| invalid("missing intervention model"))?;
                let (law, model) = gaussian::intervene(inputs.law(0), model, values, ctx)?;
                Ok((law, Backing::Gaussian(Arc::new(model))))
            }
            Self::Nowcast(nowcast) => {
                let result = nowcast.execute(ctx)?;
                let law = derive_law(result.law(), result.declaration().clone())?;
                Ok((law, Backing::Nowcast(Arc::new(result))))
            }
            Self::RollForward { declaration, .. } => {
                Ok((declaration.execute(inputs.law(0), ctx)?, Backing::None))
            }
            Self::Stack { declaration, order, sampling, .. } => {
                let laws = inputs.laws();
                let transfer = match inputs.backing(0) {
                    Backing::Stack(weights) => Some((weights.as_ref(), order.as_slice())),
                    _ => None,
                };
                let (law, weights) = declaration.execute(&laws, transfer, *sampling, ctx)?;
                Ok((law, Backing::Stack(weights.into())))
            }
            Self::Aggregate { operator, .. } => {
                Ok((aggregate::execute(operator, inputs.law(0), ctx)?, Backing::None))
            }
            Self::Terminal { .. } => Err(invalid("the operation publishes a terminal report")),
            Self::Reconcile { operation, .. } => {
                let (law, _) = reconcile_node(operation, inputs.node(0), ctx)?;
                Ok((law, Backing::None))
            }
        }
    }

    fn quoted_work(&self) -> u64 {
        match self {
            Self::Reconcile { operation, draws, .. } => {
                let width = operation.row_names().len() as u64;
                draws.saturating_mul(width).saturating_mul(width)
            }
            _ => 0,
        }
    }
}

/// Reconcile the law of `parent`: sample it unless it holds draws, apply the structure and
/// publish the reconciled law under the input's coordinates in the structure's order. The
/// reconciliation itself is returned for a standalone route to hand back whole.
fn reconcile_node(
    operation: &CompiledReconciliation,
    parent: &LawPlanNodeResult,
    ctx: &ExecutionContext,
) -> Result<(DeclaredLaw, Reconciliation), NowcastRefusal> {
    let base = parent.law();
    require_sampling(base)?;
    let result = operation.execute_law(base.law(), base.declaration(), parent.names(), ctx)?;
    let declaration =
        reconcile_declaration(operation.row_names(), parent, base, result.declaration())?;
    Ok((derive_law(result.law(), declaration)?, result))
}

// A law of retained draws is reconciled as it is. Any other law must declare sampling.
fn require_sampling(base: &DeclaredLaw) -> Result<(), NowcastRefusal> {
    if base.law().as_draws().is_none() {
        base.requires(Operation::Sample).map_err(|error| {
            refusal(
                antecedent_core::reason_code!("uncertainty_representation_insufficient"),
                details::OPERATION_UNDECLARED,
                error.to_string(),
            )
        })?;
    }
    Ok(())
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
    pub fn compile(&self, ctx: &ExecutionContext) -> Result<CompiledLawPlan, NowcastRefusal> {
        self.compile_with(ctx, false)
    }

    // A standalone nowcast keeps the reconciliation its declaration carries inside its one node;
    // a graph declares reconciliation as its own node.
    #[allow(
        clippy::too_many_lines,
        reason = "dispatches the law-plan declarations and binds their dependencies in node order"
    )]
    fn compile_with(
        &self,
        ctx: &ExecutionContext,
        standalone: bool,
    ) -> Result<CompiledLawPlan, NowcastRefusal> {
        super::lowering::refuse_reentry(ctx).map_err(|error| invalid(error.to_string()))?;
        ensure_work(ctx, self.nodes.len() as u64, "the graph exceeds the composition work limit")?;
        let slots = GraphSlots::new(self.nodes.iter().map(|node| node.id.as_str()))
            .map_err(|name| invalid(format!("duplicate or empty node id {name:?}")))?;
        let output = slots.get(&self.output).ok_or_else(|| invalid("unknown graph output"))?;
        let mut steps: Vec<Step> = Vec::with_capacity(self.nodes.len());
        let mut draw_counts: Vec<Option<u64>> = Vec::with_capacity(self.nodes.len());
        let mut node_inputs = Vec::with_capacity(self.nodes.len());
        let mut retained_bytes = 0u64;
        for (index, node) in self.nodes.iter().enumerate() {
            ensure_active(ctx, "law plan compilation cancelled")?;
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
                    if declaration.reconciliation.is_some() && !standalone {
                        return Err(invalid("declare reconciliation as its own graph node"));
                    }
                    let draws = declaration.reconciliation.as_ref().map(|plan| plan.draws as u64);
                    let compiled = antecedent_io::nowcast_artifact::compile(declaration, ctx)?;
                    (Step::Nowcast(Box::new(compiled)), draws)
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
                    retained_bytes = retained_bytes
                        .saturating_add(stack_bytes(names.len() as u64, candidates.len() as u64));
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
                    let draws = draw_counts[parent].unwrap_or(declaration.draws as u64);
                    (Step::Reconcile { parent, operation: compiled, draws }, Some(draws))
                }
            };
            let width = step.names().len() as u64;
            retained_bytes = retained_bytes.saturating_add(node_bytes(width, draws));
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
            Self::Attribute(operation) => {
                admit_operation(TableOperation::Attribute, law)?;
                TerminalReport::Attribution(LawPlanAttribution {
                    id,
                    law_identity,
                    input_identity,
                    budget: operation.execute(law, ctx)?,
                })
            }
            Self::ModelInterval(operation) => TerminalReport::ModelInterval(LawPlanModelInterval {
                id,
                law_identity,
                input_identity,
                bounds: operation.execute(law, ctx)?,
            }),
            Self::Decide(operation) => {
                let (result, source_identity, content) = operation.execute(parents, nodes, ctx)?;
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
    /// The compiled nowcast of a standalone nowcast plan.
    pub(crate) fn nowcast(&self) -> Option<&antecedent_io::nowcast_artifact::CompiledNowcast> {
        self.steps.iter().find_map(|step| match step {
            Step::Nowcast(nowcast) => Some(nowcast.as_ref()),
            _ => None,
        })
    }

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
        let recalculation = plan_recalculation(&self.plan, &self.node_inputs, previous)?;
        let mut result = self.run(ctx, None, &recalculation.reuse, recalculation.terminal)?;
        result.recalculation = Some(recalculation.receipt);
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
        let lease = reserve_plan(&scoped, self.retained_bytes)?;
        let publications = open_publications(&self.steps, &scoped)?;
        let mut nodes = Vec::<LawPlanNodeResult>::with_capacity(self.steps.len());
        let mut output = self.output;
        let mut terminal = None;
        for (index, (node, step)) in self.plan.nodes.iter().zip(&self.steps).enumerate() {
            if let Step::Terminal { parents, operation } = step {
                output = parents[0];
                terminal = Some(if let Some(retained) = retained_terminal {
                    retained.clone()
                } else {
                    let mut report = operation.execute(
                        &node.id,
                        self.node_inputs[index],
                        parents,
                        &nodes,
                        &scoped,
                    )?;
                    stamp_terminal(&mut report, step.cell());
                    report
                });
                continue;
            }
            if let Some(retained) = reuse.get(index).copied().flatten() {
                nodes.push(retained.clone());
                continue;
            }
            let (law, backing) = run_operation(step, &nodes, &scoped)?;
            nodes.push(LawPlanNodeResult {
                id: node.id.clone(),
                names: step.names().to_vec(),
                law,
                backing,
                unit: unit_of(step.cell()),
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
        finish_publications(publications, self.output, reuse, retained_terminal.is_some())?;
        Ok(result)
    }
}

/// A node's law identity and content digest, as the study container's seals carry them.
#[derive(Eq, PartialEq)]
struct NodeSeal {
    identity: String,
    content: String,
}

/// The canonical payload of the study container's plan section: the graph and the identity it
/// compiles to. The node seals travel in the container's own seal section.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanWire {
    version: u32,
    required_features: Vec<String>,
    plan: LawPlan,
    identity: String,
}

/// What the container's invariant records beside the program identity.
const CONTINUATION: &[u8] = b"declared_law_plan";

/// The invariant of the study container of a plan: its program identity is the plan's.
fn plan_invariant(identity: SemanticDigest) -> Result<Vec<u8>, NowcastRefusal> {
    StudyInvariant {
        program: *identity.as_bytes(),
        data_snapshot: [0; 32],
        continuation: CONTINUATION.to_vec(),
        plan_schema: u16::try_from(VERSION).unwrap_or(u16::MAX),
    }
    .encode()
    .map_err(NowcastRefusal::from)
}

impl LawPlanResult {
    /// The nowcast of a standalone nowcast plan, stamped with the unit its node published under.
    pub(crate) fn into_nowcast(self) -> Option<NowcastResult> {
        let node = self.nodes.into_iter().next()?;
        let unit = node.unit;
        match node.backing {
            Backing::Nowcast(result) => {
                let mut result = Arc::unwrap_or_clone(result);
                result.set_measurement_unit(Some(("capability", unit)));
                Some(result)
            }
            _ => None,
        }
    }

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

    // The same seals, named by node, for the container's seal section.
    fn seal_wires(&self) -> Vec<SealWire> {
        let nodes = self.nodes.iter().map(|node| (node.id.as_str(), false));
        let terminal = self.terminal.iter().map(|report| (report.node().0, true));
        nodes
            .chain(terminal)
            .zip(self.seals())
            .map(|((id, terminal), seal)| SealWire {
                node: id.to_owned(),
                law_identity: seal.identity,
                content_digest: seal.content,
                terminal,
            })
            .collect()
    }

    // What each node states about itself, outside the identity: the unit it published under,
    // whose standing is evaluated when the study is used.
    fn statements(&self) -> Vec<StatementWire> {
        self.nodes
            .iter()
            .map(|node| StatementWire {
                node: node.id.clone(),
                standing: "unevaluated".to_owned(),
                text: format!("published under unit {}", node.unit),
            })
            .collect()
    }

    /// Export the graph as a study container: the graph is its plan section, every node's law
    /// and content commitment its seals, the node statements stay outside the identity, and the
    /// program invariant carries the plan identity the caller retains apart from the bytes.
    /// Replay regenerates the values from the declarations and seeds.
    ///
    /// # Errors
    /// The graph cannot be encoded.
    pub fn export(&self) -> Result<Vec<u8>, NowcastRefusal> {
        let payload = antecedent_io::to_cbor(&PlanWire {
            version: VERSION,
            required_features: self.plan.required_features(),
            plan: self.plan.clone(),
            identity: self.identity.to_hex(),
        })
        .map_err(NowcastRefusal::from)?;
        let invariant = plan_invariant(self.identity)?;
        let seals = self.seal_wires();
        let statements = self.statements();
        compiled_study::write_study(
            StudyParts { invariant: &invariant, bodies: &[], claim: None },
            StudyExtras {
                plan: Some(&payload),
                seals: &seals,
                statements: &statements,
                ..StudyExtras::default()
            },
        )
        .map(|written| written.bytes)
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
    if !bytes.starts_with(CONTAINER_MAGIC) {
        return Err(artifact_refusal(
            "a bare law plan payload is no longer read: a plan is saved as a study container; \
             run the plan again and export it",
        ));
    }
    let retained = match expected_identity {
        Some(identity) => RetainedArtifactIdentity::of_bytes(&plan_invariant(identity)?),
        None => compiled_study::unbound_invariant_identity(bytes).map_err(NowcastRefusal::from)?,
    };
    let opened =
        compiled_study::open_expecting_in(bytes, &retained, &|_| None, false, ctx, &|_, _, _| None)
            .map_err(NowcastRefusal::from)?;
    let payload =
        opened.plan.as_deref().ok_or_else(|| artifact_refusal("the study holds no law plan"))?;
    let wire: PlanWire = antecedent_io::from_cbor(payload).map_err(NowcastRefusal::from)?;
    if wire.version != VERSION || wire.required_features != wire.plan.required_features() {
        return Err(artifact_refusal("unsupported law plan artifact version or feature"));
    }
    let invariant = StudyInvariant::decode(&opened.invariant)
        .map_err(NowcastRefusal::from)?
        .ok_or_else(|| artifact_refusal("the study holds no plan invariant"))?;
    let prepared = wire.plan.compile(ctx)?;
    if prepared.identity().to_hex() != wire.identity
        || prepared.identity().as_bytes() != &invariant.program
    {
        return Err(artifact_refusal("law plan identity differs from the expected graph"));
    }
    let seals: Vec<NodeSeal> = opened
        .seals
        .iter()
        .map(|seal| NodeSeal {
            identity: seal.law_identity.clone(),
            content: seal.content_digest.clone(),
        })
        .collect();
    prepared.run(ctx, Some(&seals), &[], None)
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
