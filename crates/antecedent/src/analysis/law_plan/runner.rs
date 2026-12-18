//! The one executor of declared-law plan nodes.
//!
//! An operation supplies only its science: the table operation its inputs must admit, the
//! premises of its input representation, and a pure computation from resolved input laws to a
//! node value. This module resolves the inputs, calls the pure admission, maps every resource
//! and cancellation refusal one way, derives the published law, opens and closes the family
//! publications, and plans the selective recalculation. A new combination of existing
//! operations therefore needs no executor of its own.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent_core::ExecutionContext;
use antecedent_core::execution::{AdmissionError, AdmissionLease};
use antecedent_core::recalc::{
    NodeRecalcEntry, NodeRecalcStatus, NodeStage, RecalcPlan, StageIdentity,
};
use antecedent_stats::result_law::{
    DeclaredLaw, LawDeclaration, OperationOrigin, ResultLaw, TableOperation, admit,
};

use super::{
    Backing, GaussianModel, LawPlan, LawPlanNodeResult, LawPlanResult, NodeValue, NowcastRefusal,
    Step, TerminalReport, details, invalid, refusal,
};
use crate::analysis::supplied_terminal::{FamilyPublication, family_unit, nested_family};
use crate::planner::lowered::ProgramCell;

/// Refuse because the run was cancelled. No claim is made.
pub(super) fn cancelled(message: impl Into<String>) -> NowcastRefusal {
    refusal(antecedent_core::reason_code!("cancelled_no_claim"), details::CANCELLED, message)
}

/// Refuse because a declared size exceeds the context's budget.
pub(super) fn resource_limit(message: impl Into<String>) -> NowcastRefusal {
    refusal(
        antecedent_core::reason_code!("execution_resource_limit"),
        details::RESOURCE_LIMIT,
        message,
    )
}

/// The refusal for an admission the context did not grant.
pub(super) fn admission_refusal(error: AdmissionError) -> NowcastRefusal {
    match error {
        AdmissionError::Cancelled => cancelled(error.to_string()),
        _ => resource_limit(error.to_string()),
    }
}

/// Poll cancellation once.
pub(super) fn ensure_active(
    ctx: &ExecutionContext,
    message: &'static str,
) -> Result<(), NowcastRefusal> {
    if ctx.cancellation.is_cancelled() { Err(cancelled(message)) } else { Ok(()) }
}

/// Quote `work` against the context's composition limit.
pub(super) fn ensure_work(
    ctx: &ExecutionContext,
    work: u64,
    message: &'static str,
) -> Result<(), NowcastRefusal> {
    if work > ctx.composition_work_limit() { Err(resource_limit(message)) } else { Ok(()) }
}

/// Reserve `cells` values of `bytes` each under the context's memory limit.
pub(super) fn reserve_cells(
    ctx: &ExecutionContext,
    cells: u64,
    bytes: u64,
) -> Result<AdmissionLease, NowcastRefusal> {
    ctx.acquire_admission_product(0, cells, bytes).map_err(admission_refusal)
}

/// Reserve the bytes a whole plan retains for its lifetime.
pub(super) fn reserve_plan(
    scoped: &ExecutionContext,
    retained_bytes: u64,
) -> Result<AdmissionLease, NowcastRefusal> {
    scoped.acquire_admission(0, retained_bytes).map_err(admission_refusal)
}

/// The bytes a node of `width` columns retains: its table, or `draws` rows, plus one row.
pub(super) const fn node_bytes(width: u64, draws: Option<u64>) -> u64 {
    let rows = match draws {
        Some(draws) => draws,
        None => width,
    };
    width.saturating_mul(rows.saturating_add(1)).saturating_mul(8)
}

/// The bytes a stack of `candidates` laws over `width` columns retains besides its node.
pub(super) const fn stack_bytes(width: u64, candidates: u64) -> u64 {
    width
        .saturating_mul(width.saturating_add(1))
        .saturating_mul(candidates)
        .saturating_mul(8)
        .saturating_add(candidates.saturating_mul(8))
}

/// The single admission of a law to a table operation.
pub(super) fn admit_operation(
    operation: TableOperation,
    law: &DeclaredLaw,
) -> Result<(), NowcastRefusal> {
    admit(operation, law).map_err(|unmet| {
        let reasons = unmet.iter().map(ToString::to_string).collect::<Vec<_>>();
        refusal(
            antecedent_core::reason_code!("uncertainty_representation_insufficient"),
            details::OPERATION_UNDECLARED,
            reasons.join(", "),
        )
    })
}

/// Declare a computed law as the published result of a plan operation.
pub(super) fn derive_law(
    law: ResultLaw,
    declaration: LawDeclaration,
) -> Result<DeclaredLaw, NowcastRefusal> {
    DeclaredLaw::new(law, declaration, OperationOrigin::Form)
        .map_err(|error| invalid(error.to_string()))
}

/// A node's input laws, resolved from the nodes already published.
pub(super) struct Inputs<'a> {
    results: &'a [LawPlanNodeResult],
    parents: &'a [usize],
}

impl<'a> Inputs<'a> {
    pub(super) const fn new(results: &'a [LawPlanNodeResult], parents: &'a [usize]) -> Self {
        Self { results, parents }
    }

    /// The published node feeding input slot `slot`.
    pub(super) fn node(&self, slot: usize) -> &'a LawPlanNodeResult {
        &self.results[self.parents[slot]]
    }

    /// The declared law feeding input slot `slot`.
    pub(super) fn law(&self, slot: usize) -> &'a DeclaredLaw {
        self.node(slot).law()
    }

    /// Every input law, in input order.
    pub(super) fn laws(&self) -> Vec<&'a DeclaredLaw> {
        (0..self.parents.len()).map(|slot| self.law(slot)).collect()
    }

    /// The fitted model retained with input slot `slot`, when it has one.
    pub(super) fn model(&self, slot: usize) -> Option<&'a GaussianModel> {
        self.node(slot).model()
    }

    /// The operation-specific input retained with input slot `slot`.
    pub(super) fn backing(&self, slot: usize) -> &'a Backing {
        &self.node(slot).backing
    }
}

/// What a plan operation contributes. Everything else is the runner's.
pub(super) trait PlanOperation {
    /// The node slots this operation reads, in input order.
    fn parents(&self) -> &[usize];

    /// The table operation the input laws must admit, read from its specification.
    fn admission(&self) -> Option<TableOperation> {
        None
    }

    /// The input slots the admission applies to. By default every input; an operation whose
    /// leading input is a source of another kind (a stack's source weights) names the rest.
    fn admitted_slots(&self) -> std::ops::Range<usize> {
        0..self.parents().len()
    }

    /// Premises of the input representation checked before admission.
    ///
    /// # Errors
    /// The refusal for a representation the operation cannot read.
    fn resolve(&self, _inputs: &Inputs<'_>) -> Result<(), NowcastRefusal> {
        Ok(())
    }

    /// The work the operation quotes against the context's composition limit before it runs.
    fn quoted_work(&self) -> u64 {
        0
    }

    /// The science: resolved input laws to a node value.
    ///
    /// # Errors
    /// A refusal of the computation.
    fn compute(
        &self,
        inputs: &Inputs<'_>,
        ctx: &ExecutionContext,
    ) -> Result<NodeValue, NowcastRefusal>;
}

/// Run one operation: resolve its inputs, admit them, then compute.
pub(super) fn run_operation<O: PlanOperation + ?Sized>(
    operation: &O,
    results: &[LawPlanNodeResult],
    ctx: &ExecutionContext,
) -> Result<NodeValue, NowcastRefusal> {
    ensure_active(ctx, "law plan cancelled")?;
    ensure_work(ctx, operation.quoted_work(), "the operation exceeds the composition work limit")?;
    let inputs = Inputs::new(results, operation.parents());
    operation.resolve(&inputs)?;
    if let Some(table) = operation.admission() {
        for slot in operation.admitted_slots() {
            admit_operation(table, inputs.law(slot))?;
        }
    }
    operation.compute(&inputs, ctx)
}

/// The support unit a step's program cell publishes under.
pub(super) fn unit_of(cell: ProgramCell) -> &'static str {
    family_unit(cell).as_str()
}

/// Stamp a terminal report with the unit of the step that produced it. Only a decision's result
/// carries a measurement; the other reports are bound to their input law alone.
pub(super) fn stamp_terminal(report: &mut TerminalReport, cell: ProgramCell) {
    if let TerminalReport::Decision(decision) = report {
        decision.result.set_measurement_unit(Some(("capability", unit_of(cell))));
    }
}

/// The program a standalone route runs as a single-node plan.
pub(super) struct SingleNode {
    /// The identity of the lowered program the context is scoped to.
    pub(super) program: antecedent_core::SemanticDigest,
    /// The cell the node publishes under.
    pub(super) cell: ProgramCell,
    /// The detail a unit that is not supported is refused under.
    pub(super) unit_detail: &'static str,
    /// The bytes the node retains.
    pub(super) retained_bytes: u64,
}

/// Run one operation as a single-node plan over the laws `inputs` already published: scope the
/// context to the program, reserve what the plan retains, open the node's publication, run the
/// operation through [`run_operation`] and close the publication.
pub(super) fn run_single<O: PlanOperation + ?Sized>(
    single: &SingleNode,
    operation: &O,
    inputs: &[LawPlanNodeResult],
    ctx: &ExecutionContext,
) -> Result<NodeValue, NowcastRefusal> {
    let scoped = ctx.enter_lowered_dispatch(single.program);
    let _lease = reserve_plan(&scoped, single.retained_bytes)?;
    let publication = nested_family(Some(&scoped), single.cell)
        .map_err(|error| refusal(error.code(), single.unit_detail, error.to_string()))?;
    let value = run_operation(operation, inputs, &scoped)?;
    publication.finish(Ok::<_, NowcastRefusal>(()))?;
    Ok(value)
}

/// Open one nested publication per step, refusing when a step's unit is not supported.
pub(super) fn open_publications(
    steps: &[Step],
    scoped: &ExecutionContext,
) -> Result<Vec<FamilyPublication>, NowcastRefusal> {
    steps
        .iter()
        .map(|step| {
            nested_family(Some(scoped), step.cell()).map_err(|error| {
                refusal(error.code(), step.unit_detail(error.detail), error.to_string())
            })
        })
        .collect()
}

/// Close the publications of the steps that ran. A reused node or terminal publishes nothing.
pub(super) fn finish_publications(
    publications: Vec<FamilyPublication>,
    output: usize,
    reused: &[Option<&LawPlanNodeResult>],
    reused_terminal: bool,
) -> Result<(), NowcastRefusal> {
    for (index, publication) in publications.into_iter().enumerate() {
        let terminal_reused = index == output && reused_terminal;
        if !terminal_reused && reused.get(index).is_none_or(Option::is_none) {
            publication.finish(Ok::<_, NowcastRefusal>(()))?;
        }
    }
    Ok(())
}

/// What a selective recalculation keeps from an earlier result.
pub(super) struct Recalculation<'a> {
    pub(super) receipt: Vec<NodeRecalcEntry>,
    pub(super) reuse: Vec<Option<&'a LawPlanNodeResult>>,
    pub(super) terminal: Option<&'a TerminalReport>,
}

/// Plan which nodes of `plan` an earlier result still answers, through the shared stage tracker.
pub(super) fn plan_recalculation<'a>(
    plan: &LawPlan,
    node_inputs: &[StageIdentity],
    previous: &'a LawPlanResult,
) -> Result<Recalculation<'a>, NowcastRefusal> {
    let retained: BTreeMap<&str, &LawPlanNodeResult> =
        previous.nodes.iter().map(|node| (node.id(), node)).collect();
    let identities: BTreeMap<&str, StageIdentity> = retained
        .iter()
        .map(|(&id, node)| (id, node.inputs))
        .chain(previous.terminal.iter().map(TerminalReport::node))
        .collect();
    let requested = plan.nodes.iter().zip(node_inputs).map(|(node, &own)| NodeStage {
        id: &node.id,
        own,
        dependencies: node.operation.inputs(),
    });
    let receipt = RecalcPlan::plan_nodes(&identities, requested)
        .map_err(|id| invalid(format!("invalid recalculation dependency {id:?}")))?;
    let reuse = receipt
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
        receipt
            .iter()
            .any(|entry| entry.id == report.node().0 && entry.status == NodeRecalcStatus::Reused)
    });
    Ok(Recalculation { receipt, reuse, terminal })
}
