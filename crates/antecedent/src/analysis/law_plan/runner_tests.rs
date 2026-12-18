//! Engineering tests of the shared plan-node runner: operations of different science run
//! through one resolution, admission and refusal path; cancellation and changed inputs are
//! handled once; replay is deterministic.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;

use antecedent_core::ExecutionContext;
use antecedent_core::recalc::StageIdentity;
use antecedent_stats::result_law::TableOperation;

use super::runner::{PlanOperation, admit_operation, run_operation};
use super::{
    Backing, Inputs, LawPlan, LawPlanNode, LawPlanOperation, LawPlanResult, NodeRecalcStatus,
    NodeValue, NowcastRefusal, consume_law_plan_artifact, details,
};
use crate::analysis::nowcast::{
    ErrorCovarianceDeclaration, LatentSeries, NowcastDeclaration, NowcastScope, NowcastTarget,
    ObservedSeries, ReconciliationDeclaration, StateSpaceDeclaration, StructureRow, WindowKind,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn forecast() -> NowcastDeclaration {
    let window = |name: &str, kind, start, length| NowcastTarget::Window {
        name: name.into(),
        latent: "x".into(),
        kind,
        start,
        length,
    };
    NowcastDeclaration {
        model: StateSpaceDeclaration {
            n_states: 1,
            n_shocks: 1,
            transition: vec![1.0],
            disturbance_loading: vec![1.0],
            state_cov: vec![1.0],
            initial_mean: vec![0.0],
            initial_cov: vec![1.0],
            state_input: vec![],
        },
        clock: 3,
        latent: vec![LatentSeries::selecting("x", 1, 0)],
        observed: vec![ObservedSeries {
            name: "ind".into(),
            latent: "x".into(),
            kind: WindowKind::EndOfWindow,
            length: 1,
            stride: 1,
            offset: 0,
            allow_incomplete_trailing: false,
            variance: 1.0,
            values: vec![Some(1.0), Some(2.0), None],
        }],
        targets: vec![
            window("q_sum", WindowKind::Sum, 0, 3),
            window("last_month", WindowKind::EndOfWindow, 2, 1),
            window("first_two_months", WindowKind::Sum, 0, 2),
        ],
        scope: NowcastScope {
            population: "population".into(),
            regime: "regime".into(),
            units: "units".into(),
            intervention: "none".into(),
            evidence: vec![],
        },
        smooth: false,
        reconciliation: None,
    }
}

fn plan(seed: u64) -> LawPlan {
    let reconciliation = ReconciliationDeclaration {
        bottom: vec!["first_two_months".into(), "last_month".into()],
        aggregates: vec![StructureRow::sum_of("q_sum", &["first_two_months", "last_month"])],
        covariance: ErrorCovarianceDeclaration::Identity,
        draws: 16,
        seed,
    };
    LawPlan {
        nodes: vec![
            LawPlanNode {
                id: "forecast".into(),
                operation: LawPlanOperation::Nowcast { declaration: Box::new(forecast()) },
            },
            LawPlanNode {
                id: "coherent".into(),
                operation: LawPlanOperation::Reconcile {
                    input: "forecast".into(),
                    declaration: reconciliation,
                },
            },
        ],
        output: "coherent".into(),
    }
}

fn run(plan: &LawPlan) -> LawPlanResult {
    let ctx = ctx();
    match plan.compile(&ctx).and_then(|compiled| compiled.execute(&ctx)) {
        Ok(result) => result,
        Err(refusal) => panic!("the plan was refused: {refusal:?}"),
    }
}

fn refused<T>(result: Result<T, NowcastRefusal>) -> NowcastRefusal {
    match result {
        Ok(_) => panic!("the run was not refused"),
        Err(refusal) => refusal,
    }
}

// An operation with no science of its own: it publishes one of its resolved input laws.
struct Forward {
    parents: Vec<usize>,
    slot: usize,
    admission: Option<TableOperation>,
    computed: Cell<u32>,
}

impl PlanOperation for Forward {
    fn parents(&self) -> &[usize] {
        &self.parents
    }

    fn admission(&self) -> Option<TableOperation> {
        self.admission
    }

    fn compute(
        &self,
        inputs: &Inputs<'_>,
        _ctx: &ExecutionContext,
    ) -> Result<NodeValue, NowcastRefusal> {
        self.computed.set(self.computed.get() + 1);
        Ok((inputs.law(self.slot).clone(), Backing::None))
    }
}

fn forward(parents: &[usize], slot: usize, admission: Option<TableOperation>) -> Forward {
    Forward { parents: parents.to_vec(), slot, admission, computed: Cell::new(0) }
}

#[test]
fn two_operations_of_different_arity_share_one_runner() {
    let result = run(&plan(9));
    let published = result.nodes();
    let first = forward(&[1], 0, None);
    let second = forward(&[1, 0], 1, None);
    let (law_first, _) = run_operation(&first, published, &ctx()).unwrap();
    let (law_second, _) = run_operation(&second, published, &ctx()).unwrap();
    assert_eq!(law_first.identity(), published[1].law().identity());
    assert_eq!(law_second.identity(), published[0].law().identity());
    assert_ne!(law_first.identity(), law_second.identity());
}

#[test]
fn admission_is_one_pure_call_before_any_science_runs() {
    let result = run(&plan(9));
    let published = result.nodes();
    for table in [TableOperation::Aggregate, TableOperation::Reconcile, TableOperation::Condition] {
        let operation = forward(&[0], 0, Some(table));
        let direct = admit_operation(table, published[0].law());
        let outcome = run_operation(&operation, published, &ctx());
        match direct {
            Ok(()) => {
                assert!(outcome.is_ok());
                assert_eq!(operation.computed.get(), 1);
            }
            Err(expected) => {
                assert_eq!(refused(outcome), expected);
                assert_eq!(operation.computed.get(), 0, "refused before the science ran");
            }
        }
    }
}

#[test]
fn replay_is_deterministic_through_the_artifact() {
    let first = run(&plan(9));
    let second = run(&plan(9));
    assert_eq!(first.identity(), second.identity());
    let bytes = first.export().unwrap();
    assert_eq!(bytes, second.export().unwrap());
    let replay = consume_law_plan_artifact(&bytes, Some(first.identity()), &ctx()).unwrap();
    assert_eq!(replay.export().unwrap(), bytes);
}

#[test]
fn a_changed_input_recomputes_its_node_once_and_reuses_the_rest() {
    let previous = run(&plan(9));
    let ctx = ctx();

    let same = plan(9).compile(&ctx).unwrap().recalculate(&previous, &ctx).unwrap();
    assert!(
        same.recalculation().unwrap().iter().all(|entry| entry.status == NodeRecalcStatus::Reused)
    );
    assert_eq!(same.export().unwrap(), previous.export().unwrap());

    let changed = plan(10);
    let recalculated = changed.compile(&ctx).unwrap().recalculate(&previous, &ctx).unwrap();
    let receipt = recalculated.recalculation().unwrap();
    let status = |id: &str| &receipt.iter().find(|entry| entry.id == id).unwrap().status;
    assert_eq!(status("forecast"), &NodeRecalcStatus::Reused);
    assert!(matches!(status("coherent"), NodeRecalcStatus::Recomputed { .. }));
    assert_eq!(
        receipt
            .iter()
            .filter(|entry| matches!(entry.status, NodeRecalcStatus::Recomputed { .. }))
            .count(),
        1
    );
    assert_eq!(recalculated.export().unwrap(), run(&changed).export().unwrap());
}

#[test]
fn cancellation_and_budgets_refuse_under_one_mapping() {
    let compiled = plan(9).compile(&ctx()).unwrap();

    let cancelled = ExecutionContext::for_tests(1);
    cancelled.cancellation.cancel();
    let refusal = refused(compiled.execute(&cancelled));
    assert_eq!(refusal.code(), "cancelled_no_claim");
    assert_eq!(refusal.details(), [details::CANCELLED]);

    let refusal = refused(plan(9).compile(&cancelled));
    assert_eq!(refusal.code(), "cancelled_no_claim");

    let small = ExecutionContext::for_tests(1).with_composition_work_limit(1);
    let refusal = refused(plan(9).compile(&small));
    assert_eq!(refusal.code(), "execution_resource_limit");
    assert_eq!(refusal.details(), [details::RESOURCE_LIMIT]);
}

#[test]
fn node_identities_are_stable_stage_inputs() {
    let first = plan(9);
    let second = plan(9);
    let ids = |plan: &LawPlan| {
        plan.nodes
            .iter()
            .map(|node| node.operation.input_identity())
            .collect::<Vec<StageIdentity>>()
    };
    assert_eq!(ids(&first), ids(&second));
    assert_ne!(ids(&first), ids(&plan(10)));
}
