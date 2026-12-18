//! The standalone nowcast and law-reconciliation routes as single-node plans.
//!
//! Each route is a plan of one node run by the shared runner: the nowcast compiles and runs as
//! a one-node [`LawPlan`]; a reconciliation over a law the caller supplies (a bare law or the
//! predictive law of a nowcast result) is one node over that law, and the supplied law enters
//! the program's identity beside the plan. The program identity, the work and memory quotes and
//! the refusal shape are therefore the plan's, and the node's input is admitted to the
//! reconciliation exactly as it is inside a graph.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::evidence_ledger::{EvidenceLedger, SourceId};
use antecedent_core::ExecutionContext;
use antecedent_core::physical_operator::PhysicalEffect;
use antecedent_core::recalc::StageIdentity;
use antecedent_io::nowcast_artifact::CompiledReconciliation;
use antecedent_stats::result_law::{
    DeclaredLaw, LawDeclaration, OperationOrigin, ResultLaw, TableOperation,
};

use super::runner::{
    Inputs, PlanOperation, SingleNode, derive_law, ensure_active, node_bytes, run_single, unit_of,
};
use super::{
    Backing, CompiledLawPlan, EVALUATOR, LawPlan, LawPlanNode, LawPlanNodeResult, LawPlanOperation,
    NodeValue, NowcastDeclaration, NowcastRefusal, NowcastResult, Reconciliation,
    ReconciliationDeclaration, TAG, details, invalid, reconcile_node, refusal,
};
use crate::analysis::supplied_identity::{Declaration, Wire};
use crate::analysis::supplied_terminal::lower_family_graph;
use crate::planner::lowered::ProgramCell;

/// The node of a standalone nowcast plan.
const NOWCAST_NODE: &str = "nowcast";
/// The node of a standalone reconciliation plan.
const RECONCILIATION_NODE: &str = "reconciliation";

/// Compile a nowcast declaration as a plan of one node. The declaration may carry its own
/// reconciliation, which the node computes from the same draws as the law.
pub(crate) fn compile_nowcast(
    declaration: &NowcastDeclaration,
    ctx: &ExecutionContext,
) -> Result<CompiledLawPlan, NowcastRefusal> {
    LawPlan {
        nodes: vec![LawPlanNode {
            id: NOWCAST_NODE.to_owned(),
            operation: LawPlanOperation::Nowcast { declaration: Box::new(declaration.clone()) },
        }],
        output: NOWCAST_NODE.to_owned(),
    }
    .compile_with(ctx, true)
}

/// A law published to the one node of a reconciliation plan.
fn supplied_node(id: &str, names: &[String], law: DeclaredLaw) -> LawPlanNodeResult {
    let inputs = StageIdentity::from_bytes(
        Declaration::new("antecedent.law_plan.supplied_input.v1")
            .field("law", &law.identity())
            .field("content", &law.content_digest())
            .finish(),
    );
    LawPlanNodeResult {
        id: id.to_owned(),
        names: names.to_vec(),
        law,
        backing: Backing::None,
        unit: unit_of(ProgramCell::LawReconciliation),
        inputs,
    }
}

/// The single-node plan of a reconciliation and the program it runs as. `input` names the
/// supplied law the node reads; `declared` carries what identifies that law.
fn reconciliation_program(
    input: &str,
    plan: &ReconciliationDeclaration,
    declared: &LawPlanNodeResult,
    source: Option<&antecedent_core::SemanticDigest>,
    retained_bytes: u64,
) -> Result<SingleNode, NowcastRefusal> {
    let graph = LawPlan {
        nodes: vec![LawPlanNode {
            id: RECONCILIATION_NODE.to_owned(),
            operation: LawPlanOperation::Reconcile {
                input: input.to_owned(),
                declaration: plan.clone(),
            },
        }],
        output: RECONCILIATION_NODE.to_owned(),
    };
    let mut question = Declaration::new(TAG);
    question
        .field("graph", &Wire(&graph))
        .field("input", input)
        .field("law", &declared.law.identity())
        .field("content", &declared.law.content_digest())
        .field("names", declared.names.as_slice());
    if let Some(source) = source {
        question.field("rolling_error_source", source);
    }
    let lowered = lower_family_graph(
        ProgramCell::LawReconciliation,
        EVALUATOR,
        question.finish(),
        vec![PhysicalEffect::Condition],
    )
    .map_err(|error| invalid(error.to_string()))?;
    Ok(SingleNode {
        program: lowered.identity(),
        cell: ProgramCell::LawReconciliation,
        unit_detail: antecedent_core::reason_details::reconciliation::UNIT_NOT_SUPPORTED,
        retained_bytes,
    })
}

/// A reconciliation of the published input law, with the structure compiled against its names.
struct ReconcileSupplied<'a> {
    operation: &'a CompiledReconciliation,
    draws: u64,
}

impl PlanOperation for ReconcileSupplied<'_> {
    fn parents(&self) -> &[usize] {
        &[0]
    }

    fn admission(&self) -> Option<TableOperation> {
        Some(TableOperation::Reconcile)
    }

    fn quoted_work(&self) -> u64 {
        let width = self.operation.row_names().len() as u64;
        self.draws.saturating_mul(width).saturating_mul(width)
    }

    fn compute(
        &self,
        inputs: &Inputs<'_>,
        ctx: &ExecutionContext,
    ) -> Result<NodeValue, NowcastRefusal> {
        let (law, reconciliation) = reconcile_node(self.operation, inputs.node(0), ctx)?;
        Ok((law, Backing::Reconciliation(Arc::new(reconciliation))))
    }
}

/// A reconciliation of the predictive law of a nowcast result, over the draws the nowcast's own
/// declared reconciliation would take.
struct ReconcileNowcast<'a> {
    result: &'a NowcastResult,
    plan: &'a ReconciliationDeclaration,
    errors: Option<(&'a EvidenceLedger, SourceId)>,
    width: u64,
    draws: u64,
}

impl PlanOperation for ReconcileNowcast<'_> {
    fn parents(&self) -> &[usize] {
        &[0]
    }

    fn admission(&self) -> Option<TableOperation> {
        Some(TableOperation::Reconcile)
    }

    fn quoted_work(&self) -> u64 {
        self.draws.saturating_mul(self.width).saturating_mul(self.width)
    }

    fn compute(
        &self,
        _inputs: &Inputs<'_>,
        ctx: &ExecutionContext,
    ) -> Result<NodeValue, NowcastRefusal> {
        let reconciliation = match self.errors {
            Some((ledger, source)) => {
                self.result.reconcile_rolling(self.plan, ledger, source, ctx)?
            }
            None => self.result.reconcile(self.plan, ctx)?,
        };
        let law = derive_law(reconciliation.law(), reconciliation.declaration().clone())?;
        Ok((law, Backing::Reconciliation(Arc::new(reconciliation))))
    }
}

fn reconciliation_of(value: NodeValue) -> Result<Reconciliation, NowcastRefusal> {
    match value.1 {
        Backing::Reconciliation(reconciliation) => {
            let mut reconciliation = Arc::unwrap_or_clone(reconciliation);
            reconciliation.set_measurement_unit(Some((
                "capability",
                unit_of(ProgramCell::LawReconciliation),
            )));
            Ok(reconciliation)
        }
        _ => Err(invalid("the reconciliation published no result")),
    }
}

/// Reconcile a law with named coordinates over a declared aggregation structure as a plan of
/// one node. A law of retained joint draws is reconciled as it is; any other law is sampled
/// when it declares sampling, and refused when it does not.
pub(crate) fn reconcile_law(
    law: &ResultLaw,
    declaration: &LawDeclaration,
    names: &[String],
    plan: &ReconciliationDeclaration,
    ctx: &ExecutionContext,
) -> Result<Reconciliation, NowcastRefusal> {
    ensure_active(ctx, "reconciliation cancelled")?;
    if names.len() != law.dimension() {
        return Err(refusal(
            antecedent_core::reason_code!("invalid_argument"),
            details::SERIES_MISMATCH,
            format!("{} names for a law of {} coordinates", names.len(), law.dimension()),
        ));
    }
    let declared = DeclaredLaw::new(law.clone(), declaration.clone(), OperationOrigin::Form)
        .map_err(|error| invalid(error.to_string()))?;
    let operation = CompiledReconciliation::for_law(plan, names)?;
    let draws = declared.law().as_draws().map_or(plan.draws as u64, |draws| draws.len() as u64);
    let retained = node_bytes(operation.row_names().len() as u64, Some(draws));
    let input = supplied_node("law", names, declared);
    let single = reconciliation_program("law", plan, &input, None, retained)?;
    let value =
        run_single(&single, &ReconcileSupplied { operation: &operation, draws }, &[input], ctx)?;
    reconciliation_of(value)
}

/// Reconcile the predictive law of a nowcast result as a plan of one node, with the registered
/// rolling error rows when a ledger source is supplied.
pub(crate) fn reconcile_nowcast(
    result: &NowcastResult,
    plan: &ReconciliationDeclaration,
    errors: Option<(&EvidenceLedger, SourceId)>,
    ctx: &ExecutionContext,
) -> Result<Reconciliation, NowcastRefusal> {
    ensure_active(ctx, "reconciliation cancelled")?;
    let declared =
        DeclaredLaw::new(result.law(), result.declaration().clone(), OperationOrigin::Form)
            .map_err(|error| invalid(error.to_string()))?;
    let operation = CompiledReconciliation::for_law(plan, result.names())?;
    let width = operation.row_names().len() as u64;
    let draws = plan.draws as u64;
    let retained = node_bytes(width, Some(draws));
    let input = supplied_node("nowcast", result.names(), declared);
    let source = errors.map(|(_, source)| source.digest());
    let single = reconciliation_program("nowcast", plan, &input, source.as_ref(), retained)?;
    let value = run_single(
        &single,
        &ReconcileNowcast { result, plan, errors, width, draws },
        &[input],
        ctx,
    )?;
    reconciliation_of(value)
}
