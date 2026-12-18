//! Engineering tests of the standalone nowcast and law-reconciliation routes as single-node
//! plans on the shared runner, and of the plan's study container.
//!
//! The nowcast and the reconciliation after the fact run as plans of one node, so a graph that
//! declares the same node returns the same law; a law the reconciliation does not admit is
//! refused as it is inside a graph; and a plan is saved as a study container that loads under
//! the plan identity and replays, while a bare plan payload is no longer read.

use antecedent::Study;
use antecedent::analysis::law_plan::{
    LawPlan, LawPlanNode, LawPlanOperation, consume_law_plan_artifact,
};
use antecedent::analysis::nowcast::{
    ErrorCovarianceDeclaration, LatentSeries, NowcastDeclaration, NowcastScope, NowcastTarget,
    ObservedSeries, ReconciliationDeclaration, StateSpaceDeclaration, StructureRow, TargetTerm,
    WindowKind, details, reconcile_law,
};
use antecedent_core::ExecutionContext;
use antecedent_io::compiled_study;
use antecedent_stats::result_law::{MomentsLaw, ResultLaw};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn observed(name: &str, latent: &str, value: f64) -> ObservedSeries {
    ObservedSeries {
        name: name.into(),
        latent: latent.into(),
        kind: WindowKind::EndOfWindow,
        length: 1,
        stride: 1,
        offset: 0,
        allow_incomplete_trailing: false,
        variance: 1.0,
        values: vec![Some(value)],
    }
}

fn target(name: &str, terms: &[(&str, f64)]) -> NowcastTarget {
    NowcastTarget::Weighted {
        name: name.into(),
        terms: terms
            .iter()
            .map(|(latent, weight)| TargetTerm {
                latent: (*latent).into(),
                period: 0,
                weight: *weight,
            })
            .collect(),
    }
}

fn plan(covariance: ErrorCovarianceDeclaration) -> ReconciliationDeclaration {
    ReconciliationDeclaration {
        bottom: vec!["a".into(), "b".into()],
        aggregates: vec![StructureRow::sum_of("total", &["a", "b"])],
        covariance,
        draws: 64,
        seed: 11,
    }
}

fn declaration(reconciliation: Option<ReconciliationDeclaration>) -> NowcastDeclaration {
    NowcastDeclaration {
        model: StateSpaceDeclaration {
            n_states: 2,
            n_shocks: 2,
            transition: vec![1.0, 0.0, 0.0, 1.0],
            disturbance_loading: vec![1.0, 0.0, 0.0, 1.0],
            state_cov: vec![1.0, 0.0, 0.0, 1.0],
            initial_mean: vec![0.0, 0.0],
            initial_cov: vec![1.0, 0.0, 0.0, 1.0],
            state_input: vec![],
        },
        clock: 1,
        latent: vec![LatentSeries::selecting("a", 2, 0), LatentSeries::selecting("b", 2, 1)],
        observed: vec![observed("oa", "a", 1.0), observed("ob", "b", 3.0)],
        targets: vec![
            target("total", &[("a", 1.0), ("b", 1.0)]),
            target("a", &[("a", 1.0)]),
            target("b", &[("b", 1.0)]),
        ],
        scope: NowcastScope {
            population: "population".into(),
            regime: "regime".into(),
            units: "units".into(),
            intervention: "none".into(),
            evidence: vec![],
        },
        smooth: false,
        reconciliation,
    }
}

fn nowcast_node(declared: NowcastDeclaration) -> LawPlanNode {
    LawPlanNode {
        id: "forecast".into(),
        operation: LawPlanOperation::Nowcast { declaration: Box::new(declared) },
    }
}

fn graph(reconciled: bool) -> LawPlan {
    let mut nodes = vec![nowcast_node(declaration(None))];
    let mut output = "forecast".to_owned();
    if reconciled {
        nodes.push(LawPlanNode {
            id: "coherent".into(),
            operation: LawPlanOperation::Reconcile {
                input: "forecast".into(),
                declaration: plan(ErrorCovarianceDeclaration::Identity),
            },
        });
        "coherent".clone_into(&mut output);
    }
    LawPlan { nodes, output }
}

#[test]
fn a_standalone_nowcast_is_the_plan_of_one_nowcast_node() {
    let declared = declaration(None);
    let prepared = Study::prepare_nowcast(&declared, &ctx()).unwrap();
    // The standalone route names its one node `nowcast`; a graph of that node under that name is
    // the same plan.
    let single = LawPlan {
        nodes: vec![LawPlanNode {
            id: "nowcast".into(),
            operation: LawPlanOperation::Nowcast { declaration: Box::new(declaration(None)) },
        }],
        output: "nowcast".to_owned(),
    }
    .compile(&ctx())
    .unwrap();
    // One program: the standalone route compiles the plan a graph of that node compiles.
    assert_eq!(prepared.identity(), single.identity());
    assert_ne!(prepared.identity(), prepared.plan_identity());

    let result = prepared.execute(&ctx()).unwrap();
    let planned = single.execute(&ctx()).unwrap();
    assert_eq!(result.law_identity(), planned.output().law().identity());
    assert_eq!(result.law().content_digest(), planned.output().law().content_digest());
    assert_eq!(planned.output().unit(), "temporal.nowcast");
    assert_eq!(result.measurement().unit(), Some("capability:temporal.nowcast"));
    // The plan's own run of the prepared nowcast is the same result.
    let through_plan = prepared.plan().execute(&ctx()).unwrap();
    assert_eq!(through_plan.identity(), planned.identity());
    assert_eq!(through_plan.export().unwrap(), planned.export().unwrap());
}

#[test]
fn a_reconciliation_after_the_fact_equals_the_node_of_a_graph() {
    let base = Study::prepare_nowcast(&declaration(None), &ctx()).unwrap().execute(&ctx()).unwrap();
    let structure = plan(ErrorCovarianceDeclaration::Identity);
    let after =
        reconcile_law(&base.law(), base.declaration(), base.names(), &structure, &ctx()).unwrap();
    let planned = graph(true).compile(&ctx()).unwrap().execute(&ctx()).unwrap();
    let node = planned.output().law().law().as_draws().unwrap();
    assert_eq!(after.draws().values(), node.values());
    assert_eq!(after.measurement().unit(), Some("capability:propagation_chain.law_reconciliation"));
}

#[test]
fn a_law_the_reconciliation_does_not_admit_is_refused_as_inside_a_graph() {
    let base = Study::prepare_nowcast(&declaration(None), &ctx()).unwrap().execute(&ctx()).unwrap();
    let moments = ResultLaw::Moments(
        MomentsLaw::new(vec![0.0; 3], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).unwrap(),
    );
    let names: Vec<String> = ["total", "a", "b"].iter().map(|name| (*name).to_owned()).collect();
    let structure = plan(ErrorCovarianceDeclaration::Identity);
    let refusal =
        reconcile_law(&moments, base.declaration(), &names, &structure, &ctx()).err().unwrap();
    assert_eq!(refusal.code(), "uncertainty_representation_insufficient");
    assert_eq!(refusal.details(), [details::OPERATION_UNDECLARED]);

    // Names that do not cover the law's coordinates are a series mismatch, not an admission.
    let short = &names[..2];
    let refusal =
        reconcile_law(&base.law(), base.declaration(), short, &structure, &ctx()).err().unwrap();
    assert_eq!(refusal.details(), [details::SERIES_MISMATCH]);
}

#[test]
fn a_cancelled_reconciliation_reports_no_claim() {
    let base = Study::prepare_nowcast(&declaration(None), &ctx()).unwrap().execute(&ctx()).unwrap();
    let cancelled = ExecutionContext::for_tests(1);
    cancelled.cancellation.cancel();
    let structure = plan(ErrorCovarianceDeclaration::Identity);
    let refusal =
        reconcile_law(&base.law(), base.declaration(), base.names(), &structure, &cancelled)
            .err()
            .unwrap();
    assert_eq!(refusal.code(), "cancelled_no_claim");
    assert_eq!(refusal.details(), [details::CANCELLED]);
}

#[test]
fn a_plan_is_saved_as_a_study_container_and_replays_from_it() {
    let context = ctx();
    let compiled = graph(true).compile(&context).unwrap();
    let result = compiled.execute(&context).unwrap();
    let bytes = result.export().unwrap();
    assert!(bytes.starts_with(b"CAUSAL\0\0"));

    let retained = compiled_study::unbound_invariant_identity(&bytes).unwrap();
    let opened = compiled_study::open_expecting_in(
        &bytes,
        &retained,
        &|_| None,
        false,
        &context,
        &|_, _, _| None,
    )
    .unwrap();
    assert!(opened.plan.is_some());
    let sealed: Vec<_> = opened.seals.iter().map(|seal| seal.node.as_str()).collect();
    assert_eq!(sealed, ["forecast", "coherent"]);
    assert!(opened.statements.iter().all(|statement| statement.standing == "unevaluated"));

    // The container loads under the plan identity retained apart from its bytes.
    let replayed = consume_law_plan_artifact(&bytes, Some(result.identity()), &context).unwrap();
    assert_eq!(replayed.export().unwrap(), bytes);
    let unbound = consume_law_plan_artifact(&bytes, None, &context).unwrap();
    assert_eq!(unbound.identity(), result.identity());

    // Another expected identity is refused before the plan is read.
    let other = graph(false).compile(&context).unwrap();
    assert!(consume_law_plan_artifact(&bytes, Some(other.identity()), &context).is_err());
}

#[test]
fn a_bare_plan_payload_is_no_longer_read() {
    let context = ctx();
    let bare = antecedent_io::to_cbor(&graph(true)).unwrap();
    let refusal = consume_law_plan_artifact(&bare, None, &context).err().unwrap();
    assert_eq!(refusal.details(), [details::ARTIFACT_REFUSED]);
    assert!(refusal.to_string().contains("no longer read"), "{refusal}");
}
