//! Engineering tests of the surface `pag_direct_identification.rs` covers. `pag_direct_identification.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "finite-law references compare exact dyadic values and floor exact nonnegative cell counts"
)]

use std::sync::Arc;

use antecedent::analysis::composition::{
    BundleBuilder, SuppliedSources, consume, export_bundle,
};
use antecedent::analysis::pag_identification::{
    PagIdError, PagIdentificationProblem, PagIdentificationProof, PagReplayError,
    compile_pag_identification, consume_pag_identification,
};
use antecedent_core::{ExecutionContext, RegimeId, Value, VariableId};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, LawTolerance,
};
use antecedent_graph::{DenseNodeId, Endpoint, MarkedEdge, MiddleMark, Pag};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    names: Vec<String>,
    edges: Vec<(u32, u32, String, String)>,
    actions: Vec<u32>,
    outcomes: Vec<u32>,
    given: Vec<u32>,
}

fn fixture(case: &str) -> PagIdentificationProblem {
    let fixtures: std::collections::BTreeMap<String, Fixture> = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/pag_direct_reference.json"
    ))
    .unwrap();
    let Fixture { names, edges, actions, outcomes, given } =
        fixtures.into_iter().find(|(name, _)| name == case).unwrap().1;
    let endpoint = |mark: &str| match mark {
        "arrow" => Endpoint::Arrow,
        "tail" => Endpoint::Tail,
        "circle" => Endpoint::Circle,
        _ => panic!("unexpected mark"),
    };
    let mut graph = Pag::with_variables(u32::try_from(names.len()).unwrap());
    for (a, b, at_a, at_b) in edges {
        graph
            .insert_marked(MarkedEdge {
                a: DenseNodeId::from_raw(a),
                b: DenseNodeId::from_raw(b),
                at_a: endpoint(&at_a),
                at_b: endpoint(&at_b),
                middle: MiddleMark::Empty,
            })
            .unwrap();
    }
    PagIdentificationProblem {
        graph: antecedent_io::pag_to_wire(&graph).unwrap(),
        names,
        actions,
        outcomes,
        given,
        population: "observed".into(),
    }
}

fn atom(mask: usize, size: usize) -> Vec<usize> {
    (0..size).map(|i| (mask >> (size - i - 1)) & 1).collect()
}

fn binary_mass(bit: usize, p: f64) -> f64 {
    [1.0 - p, p][bit]
}

fn law(width: u32, mass: impl Fn(&[usize]) -> f64) -> ExactDiscreteLaw {
    let axes: Arc<[_]> = (0..width)
        .map(|id| DiscreteAxis {
            variable: VariableId::from_raw(id),
            values: Arc::from([Value::Int64(0), Value::Int64(1)]),
        })
        .collect::<Vec<_>>()
        .into();
    let probabilities: Arc<[_]> =
        (0..(1usize << width)).map(|i| mass(&atom(i, width as usize))).collect::<Vec<_>>().into();
    ExactDiscreteLaw::try_new(
        "observed",
        RegimeId::from_raw(0),
        [],
        axes,
        probabilities,
        "published-reference",
        LawTolerance::default(),
    )
    .unwrap()
}

fn assign(entries: &[(u32, i64)]) -> Assignment {
    Assignment::from_pairs(
        entries
            .iter()
            .map(|&(variable, level)| (VariableId::from_raw(variable), Value::Int64(level))),
    )
}

#[test]
fn shared_budget_preserves_persisted_work_and_result_identities() {
    // Captured through the public Python compiler before migrating the v1 search meter.
    let cases = [
        (
            "marginal_beyond_adjustment",
            1_000_000,
            769,
            "2effb400c0b6e0419564ba2179bf93ec4c6dc8d0729fac6500641c93398278da",
        ),
        (
            "conditional_exchange",
            1_000_000,
            131,
            "88f2d4d191ec8ad11bdd8e7cfbba7319f08bc5c7823cfbd27527b3fd692538bb",
        ),
        (
            "conditional_obstruction",
            1_000_000,
            92,
            "35e07943512b69bc67caa6db695a3c156d08d4ca2c2659d82a1e8b590b05648e",
        ),
        (
            "conditional_obstruction",
            2,
            2,
            "bf4019ba8457f762e79e382ea6f9406489532be4a3573c7ed24fd0ac4bbd9fea",
        ),
    ];
    for (case, limit, expected_work, retained_identity) in cases {
        let ctx = ExecutionContext::for_tests(1).with_id_work_limit(limit);
        let plan =
            compile_pag_identification(fixture(case), &ExecutionContext::for_tests(0)).unwrap();
        let result = plan.execute_retaining_stop(&ctx).unwrap();
        assert_eq!(result.work(), expected_work, "{case} with limit {limit}");
        assert_eq!(result.identity(), retained_identity, "{case} with limit {limit}");
        let bytes = result.to_bytes().unwrap();
        let replay =
            consume_pag_identification(&bytes, retained_identity, plan.lowered().identity(), &ctx)
                .unwrap();
        assert_eq!(replay.proof(), result.proof());
    }
}

#[test]
fn published_conditional_exchange_and_obstruction_are_distinct_from_resource_stop() {
    let ctx = ExecutionContext::for_tests(9);
    let problem = fixture("conditional_exchange");
    let plan =
        compile_pag_identification(problem.clone(), &ExecutionContext::for_tests(0)).unwrap();
    let artifact = plan.execute(&ctx).unwrap();
    let obs = law(4, |a| {
        binary_mass(a[0], 0.35)
            * binary_mass(a[3], 0.5)
            * binary_mass(a[1], 0.1 + [0.0, 0.3][a[0]] + [0.0, 0.2][a[3]])
            * binary_mass(a[2], 0.1 + [0.0, 0.2][a[1]] + [0.0, 0.4][a[3]])
    });
    let answer = artifact
        .evaluate(obs, &assign(&[(0, 0), (1, 1), (3, 1)]), ExactEvaluationLimits::default(), &ctx)
        .unwrap();
    assert!((answer.probabilities[1] - 0.7).abs() < 1e-12);
    let mut marginal = problem;
    marginal.outcomes = vec![1, 2, 3];
    marginal.given.clear();
    assert!(matches!(
        compile_pag_identification(marginal, &ExecutionContext::for_tests(0))
            .unwrap()
            .execute(&ctx)
            .unwrap()
            .proof(),
        PagIdentificationProof::MarginalObstruction { .. }
    ));
    let reverse = compile_pag_identification(
        fixture("conditional_reverse_exchange"),
        &ExecutionContext::for_tests(0),
    )
    .unwrap();
    assert!(matches!(
        reverse.execute(&ctx).unwrap().proof(),
        PagIdentificationProof::Identified { .. }
    ));
    let failed = compile_pag_identification(
        fixture("conditional_obstruction"),
        &ExecutionContext::for_tests(0),
    )
    .unwrap();
    let evidence = failed.execute(&ctx).unwrap();
    assert!(
        matches!(evidence.proof(), PagIdentificationProof::ConditionalObstruction { path, .. } if path == &[0, 3, 2])
    );
    assert!(matches!(
        failed.execute(&ctx.with_id_work_limit(2)),
        Err(PagReplayError::Identification(PagIdError::Budget(2)))
    ));
    let bytes = evidence.to_bytes().unwrap();
    let replay =
        consume_pag_identification(&bytes, evidence.identity(), failed.lowered().identity(), &ctx)
            .unwrap();
    assert_eq!(replay.proof(), evidence.proof());
}

#[test]
fn all_two_vertex_pag_classes_match_the_semantic_definition() {
    let ctx = ExecutionContext::for_tests(9);
    for adjacency in [false, true] {
        let mut graph = Pag::with_variables(2);
        if adjacency {
            graph
                .insert_marked(MarkedEdge {
                    a: DenseNodeId::from_raw(0),
                    b: DenseNodeId::from_raw(1),
                    at_a: Endpoint::Circle,
                    at_b: Endpoint::Circle,
                    middle: MiddleMark::Empty,
                })
                .unwrap();
        }
        for action in [0, 1] {
            let problem = PagIdentificationProblem {
                graph: antecedent_io::pag_to_wire(&graph).unwrap(),
                names: vec!["X".into(), "Y".into()],
                actions: vec![action],
                outcomes: vec![1 - action],
                given: vec![],
                population: "observed".into(),
            };
            let artifact = compile_pag_identification(problem, &ExecutionContext::for_tests(0))
                .unwrap()
                .execute(&ctx)
                .unwrap();
            if adjacency {
                // X -> Y with uniform X and independent 0.1 flip and its reverse
                // both give table [0.45, 0.05, 0.05, 0.45]. Their P(Y=1 | do(X=1))
                // are 0.9 and 0.5, respectively. The same witness works in reverse.
                assert!(matches!(
                    artifact.proof(),
                    PagIdentificationProof::MarginalObstruction { .. }
                ));
            } else {
                let product = law(2, |a| binary_mass(a[0], 0.25) * binary_mass(a[1], 0.6));
                let result = artifact
                    .evaluate(
                        product,
                        &assign(&[(action, 1)]),
                        ExactEvaluationLimits::default(),
                        &ctx,
                    )
                    .unwrap();
                assert!((result.probabilities[1] - [0.6, 0.25][action as usize]).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn direct_and_completion_values_agree_on_their_shared_identified_scope() {
    use antecedent::Study;
    use antecedent_core::{CausalQuery, Intervention, ResponseFunctional, ResponseQuery};
    use antecedent_data::TabularData;

    let graph = Pag::with_variables(2);
    let direct = compile_pag_identification(
        PagIdentificationProblem {
            graph: antecedent_io::pag_to_wire(&graph).unwrap(),
            names: vec!["X".into(), "Y".into()],
            actions: vec![0],
            outcomes: vec![1],
            given: vec![],
            population: "observed".into(),
        },
        &ExecutionContext::for_tests(0),
    )
    .unwrap();
    let ctx = ExecutionContext::for_tests(2913);
    let joint = |atom: &[usize]| binary_mass(atom[0], 0.5) * binary_mass(atom[1], 0.625);
    let answer = direct
        .execute(&ctx)
        .unwrap()
        .evaluate(law(2, joint), &assign(&[(0, 1)]), ExactEvaluationLimits::default(), &ctx)
        .unwrap();
    let mut x = Vec::new();
    let mut y = Vec::new();
    for a in 0..4 {
        let cell = atom(a, 2);
        let count = if cell[1] == 0 { 96 } else { 160 };
        x.extend(std::iter::repeat_n(f64::from(cell[0] == 1), count));
        y.extend(std::iter::repeat_n(f64::from(cell[1] == 1), count));
    }
    let observations =
        TabularData::from_f64_columns([("X", x.as_slice()), ("Y", y.as_slice())]).unwrap();
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(1.0))]),
    });
    let completion = Study::tabular(observations)
        .graph(graph)
        .query(CausalQuery::Response(query))
        .refute(antecedent::RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap();
    assert!((answer.probabilities[1] - 0.625).abs() < 1e-12);
    assert!((completion.effect() - answer.probabilities[1]).abs() < 1e-10);
}

#[test]
fn retained_search_stop_replays_under_its_original_budget() {
    use antecedent::analysis::pag_identification::PagResourceStop;
    use antecedent_core::{SearchBudget, SearchLimits, SearchStop};
    let plan = compile_pag_identification(
        fixture("conditional_obstruction"),
        &ExecutionContext::for_tests(0),
    )
    .unwrap();
    let ctx = ExecutionContext::for_tests(90);
    let short = ctx.clone().with_id_work_limit(2);
    let stopped = plan.execute_retaining_stop(&short).unwrap();
    let limits = SearchLimits { operations: 2, depth: 1 };
    let mut reference = SearchBudget::new(limits, &short).unwrap();
    reference.charge(0, 0).unwrap();
    reference.charge(0, 0).unwrap();
    let stop = reference.charge(0, 0).unwrap_err();
    assert_eq!(stop, SearchStop::Operations);
    let receipt = reference.receipt(stop, Vec::new(), Vec::new());
    assert!(matches!(
        stopped.proof(),
        PagIdentificationProof::ResourceStop {
            limit: PagResourceStop::Work,
            work,
            work_limit,
            depth_limit: None,
        } if usize::try_from(*work).ok() == receipt.operations_consumed
            && usize::try_from(*work_limit) == Ok(receipt.operations_limit)
    ));
    let problem = stopped.problem();
    let mass = 0.5_f64.powi(i32::try_from(problem.graph.node_count).unwrap());
    let observational = law(problem.graph.node_count, |_| mass);
    let bindings =
        problem.actions.iter().chain(&problem.given).map(|&id| (id, 0)).collect::<Vec<_>>();
    assert!(matches!(
        stopped.evaluate(observational, &assign(&bindings), ExactEvaluationLimits::default(), &ctx),
        Err(PagReplayError::Invalid("PAG result is not identified"))
    ));
    let bytes = stopped.to_bytes().unwrap();
    let replayed =
        consume_pag_identification(&bytes, stopped.identity(), plan.lowered().identity(), &ctx)
            .unwrap();
    assert_eq!(replayed.proof(), stopped.proof());
    assert!(
        consume_pag_identification(
            &bytes,
            stopped.identity(),
            plan.lowered().identity(),
            &ctx.clone().with_id_work_limit(1)
        )
        .is_err()
    );
    let completed = plan.execute_retaining_stop(&ctx).unwrap();
    assert!(matches!(completed.proof(), PagIdentificationProof::ConditionalObstruction { .. }));
    assert_ne!(completed.identity(), stopped.identity());
    let mut builder = BundleBuilder::new();
    builder.add_detected_artifact(Some("stopped"), &bytes).unwrap();
    let bundle = builder.build().unwrap();
    let encoded = export_bundle(&bundle, "retained-PAG-stop").unwrap();
    assert!(
        consume(&encoded, bundle.identity(), &SuppliedSources::default()).unwrap().all_replayed()
    );
}

#[test]
fn portable_intake_honors_cancellation_and_memory_before_symbolic_search() {
    let plan = compile_pag_identification(
        fixture("marginal_beyond_adjustment"),
        &ExecutionContext::for_tests(0),
    )
    .unwrap();
    let ctx = ExecutionContext::for_tests(8);
    let result = plan.execute(&ctx).unwrap();
    let bytes = result.to_bytes().unwrap();
    let replay = |ctx: &ExecutionContext| {
        consume_pag_identification(&bytes, result.identity(), plan.lowered().identity(), ctx)
    };

    // Zero symbolic work would normally produce a retained budget stop.
    let tight = ExecutionContext::for_tests(8).with_memory_limit(Some(1)).with_id_work_limit(0);
    assert!(matches!(
        plan.execute_retaining_stop(&tight),
        Err(PagReplayError::Identification(PagIdError::Admission(_)))
    ));
    assert!(matches!(
        replay(&tight),
        Err(PagReplayError::Identification(PagIdError::Admission(_)))
    ));

    let cancelled = ExecutionContext::for_tests(8);
    cancelled.cancellation.cancel();
    assert!(matches!(
        plan.execute_retaining_stop(&cancelled),
        Err(PagReplayError::Identification(PagIdError::Cancelled))
    ));
    assert!(matches!(
        replay(&cancelled),
        Err(PagReplayError::Identification(PagIdError::Cancelled))
    ));
}

#[test]
fn retained_depth_stop_is_distinct_from_the_work_budget_and_replays() {
    use antecedent::analysis::pag_identification::PagResourceStop;
    use antecedent_expr::ProgramLimits;

    // Removing singleton buckets reaches the expression-depth ceiling first.
    let depth_limit = ProgramLimits::default().max_depth;
    let count = u32::try_from(depth_limit + 2).unwrap();
    let graph = Pag::with_variables(count);
    let ctx = ExecutionContext::for_tests(8).with_id_work_limit(1_048_576);
    let plan = compile_pag_identification(
        PagIdentificationProblem {
            graph: antecedent_io::pag_to_wire(&graph).unwrap(),
            names: (0..count).map(|id| format!("variable-{id}")).collect(),
            actions: vec![0],
            outcomes: vec![count - 1],
            given: vec![],
            population: "observed".into(),
        },
        &ExecutionContext::for_tests(0),
    )
    .unwrap();
    let stopped = plan.execute_retaining_stop(&ctx).unwrap();
    assert!(matches!(stopped.proof(), PagIdentificationProof::ResourceStop {
        limit: PagResourceStop::Depth, depth_limit: Some(limit), work, work_limit,
    } if *limit == depth_limit && *work < *work_limit));
    let replay = consume_pag_identification(
        &stopped.to_bytes().unwrap(),
        stopped.identity(),
        plan.lowered().identity(),
        &ctx,
    )
    .unwrap();
    assert_eq!(replay.proof(), stopped.proof());
}

#[test]
fn compile_refuses_reentry_and_cancellation_without_changing_a_successful_program() {
    use antecedent_core::identity::SemanticDigest;

    let problem = fixture("marginal_beyond_adjustment");
    let open = ExecutionContext::for_tests(0);
    let compiled = compile_pag_identification(problem.clone(), &open).unwrap();
    let again = compile_pag_identification(problem.clone(), &open).unwrap();
    assert_eq!(compiled.lowered().identity(), again.lowered().identity());

    let scoped = open.enter_lowered_dispatch(SemanticDigest::from_bytes([1; 32]));
    assert!(matches!(
        compile_pag_identification(problem.clone(), &scoped),
        Err(PagReplayError::Invalid(_))
    ));

    open.cancellation.cancel();
    assert!(matches!(
        compile_pag_identification(problem, &open),
        Err(PagReplayError::Identification(PagIdError::Cancelled))
    ));
}
